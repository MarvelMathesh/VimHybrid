"""VimHybrid training pipeline.

Trains the VimHybrid model on the multi-class military/civilian vehicle dataset
and saves the optimal checkpoint (evaluated via Exponential Moving Average) to
`vimhybrid_runs/vimhybrid_best.pt`.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import time
from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score, f1_score, balanced_accuracy_score, classification_report,
)
from tqdm.auto import tqdm

from vimhybrid import (
    VimHybrid, VimHybridConfig, ModelEMA,
)
from vimhybrid.data import build_dataloaders
from vimhybrid.losses import HierarchicalFocalLoss, MixupTransform
from vimhybrid.efficiency import EfficiencyTracker
from vimhybrid.evaluate import evaluate

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_BF16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="VimHybrid training")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--work_dir", type=str, default="./vimhybrid_runs")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--no_amp", action="store_true",
                   help="Disable bf16 autocast")
    return p.parse_args()


# ------------------------------------------------------------------
# Optimizer parameter groups (decoupled weight decay)
# ------------------------------------------------------------------
def make_param_groups(model, weight_decay: float):
    decay, nodecay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if (
            p.ndim == 1
            or n.endswith("bias")
            or getattr(p, "_no_weight_decay", False)
            or "pos_embed" in n
            or n.endswith(".cls")
        ):
            nodecay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": nodecay, "weight_decay": 0.0},
    ]


# ------------------------------------------------------------------
# One-epoch helpers
# ------------------------------------------------------------------
def train_one_epoch(
    model, loader, optimizer, scheduler, ema, epoch, total_epochs,
    criterion, mixup, device, amp_ctx,
):
    model.train()
    pbar = tqdm(loader, desc=f"[train ep{epoch+1}/{total_epochs}]")
    n_seen, n_correct = 0, 0
    loss_sum, loss_n = 0.0, 0
    for x, y_bin, y_sub in pbar:
        x = x.to(device, non_blocking=True)
        y_bin = y_bin.to(device, non_blocking=True)
        y_sub = y_sub.to(device, non_blocking=True)

        do_mix = (mixup is not None) and (np.random.rand() < 0.2)
        if do_mix:
            x_in, y_soft_sub = mixup(x, y_sub)
        else:
            x_in = x
            y_soft_sub = criterion.make_soft_targets(y_sub)

        optimizer.zero_grad(set_to_none=True)
        with amp_ctx():
            out = model(x_in, return_heads=True, epoch=epoch)
            loss = criterion(
                out["sub_logits"], out["binary_logits"],
                y_soft_sub, y_bin,
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        ema.update(model)

        with torch.no_grad():
            preds = out["sub_logits"].argmax(dim=-1)
            if not do_mix:
                n_correct += (preds == y_sub).sum().item()
                n_seen += y_sub.size(0)
            loss_sum += float(loss.item()) * y_sub.size(0)
            loss_n += y_sub.size(0)
        pbar.set_postfix(
            loss=f"{float(loss):.4f}",
            acc=f"{n_correct / max(1, n_seen):.3f}",
            lr=f"{optimizer.param_groups[0]['lr']:.2e}",
        )
    return loss_sum / max(1, loss_n), n_correct / max(1, n_seen)


@torch.no_grad()
def evaluate_val(model, loader, cfg, device, amp_ctx):
    model.eval()
    pbar = tqdm(loader, desc="[val]")
    all_probs, y_bin_all, y_sub_all = [], [], []
    all_logits = []
    criterion = HierarchicalFocalLoss(
        num_classes=cfg.model.num_classes,
        num_binary=cfg.model.num_binary_classes,
        focal_gamma=cfg.model.focal_gamma,
        binary_focal_gamma=cfg.model.binary_focal_gamma,
        consistency_weight=cfg.model.consistency_weight,
        binary_aux_weight=cfg.model.binary_aux_weight,
        label_smoothing=cfg.model.label_smoothing,
    )
    loss_sum, n = 0.0, 0
    for x, y_bin, y_sub in pbar:
        x = x.to(device, non_blocking=True)
        y_bin = y_bin.to(device, non_blocking=True)
        y_sub = y_sub.to(device, non_blocking=True)
        with amp_ctx():
            out = model(x, return_heads=True)
        sub_logits = out["sub_logits"]
        y_soft = criterion.make_soft_targets(y_sub)
        loss = criterion(sub_logits, out["binary_logits"], y_soft, y_bin)
        loss_sum += float(loss.item()) * y_sub.size(0)
        n += y_sub.size(0)
        all_probs.append(F.softmax(sub_logits.float(), dim=-1).cpu())
        all_logits.append(sub_logits.float().cpu())
        y_bin_all.append(y_bin.cpu())
        y_sub_all.append(y_sub.cpu())

    probs = torch.cat(all_probs).numpy()
    y_sub = torch.cat(y_sub_all).numpy()
    y_bin = torch.cat(y_bin_all).numpy()
    logits = torch.cat(all_logits).numpy()
    preds_sub = probs.argmax(axis=-1)
    s2b = cfg.subclass_to_binary
    preds_bin = np.array([s2b[int(p)] for p in preds_sub])
    y_bin_from_sub = np.array([s2b[int(p)] for p in y_sub])

    return {
        "loss": loss_sum / max(1, n),
        "acc_sub": float(accuracy_score(y_sub, preds_sub)),
        "f1_sub": float(f1_score(y_sub, preds_sub, average="macro")),
        "acc_bin": float(accuracy_score(y_bin_from_sub, preds_bin)),
        "bacc_bin": float(balanced_accuracy_score(y_bin_from_sub, preds_bin)),
        "f1_bin": float(f1_score(y_bin_from_sub, preds_bin, average="macro")),
        "preds_sub": preds_sub,
        "y_sub": y_sub,
        "logits": logits,
    }


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main():
    args = parse_args()
    cfg = VimHybridConfig()
    cfg.train.epochs = args.epochs
    cfg.data.batch_size = args.batch_size
    cfg.data.random_seed = args.seed
    if args.lr is not None:
        cfg.train.lr_peak = args.lr
    cfg.train.work_dir = args.work_dir
    cfg.train.best_ckpt = os.path.join(args.work_dir, "vimhybrid_best.pt")
    cfg.train.last_ckpt = os.path.join(args.work_dir, "vimhybrid_last.pt")
    cfg.validate()
    cfg.data.eval_batch_size = args.batch_size

    use_bf16 = (not args.no_amp) and USE_BF16 and cfg.train.use_bf16
    amp_ctx = (
        lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if use_bf16 else contextlib.nullcontext
    )

    seed_everything(cfg.data.random_seed)
    os.makedirs(cfg.train.work_dir, exist_ok=True)
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()

    print(f"Device: {DEVICE}")
    print(f"Model initialization successful | BF16: {use_bf16} | Seed: {cfg.data.random_seed}")
    print(f"Work dir: {cfg.train.work_dir}")

    # ----------- Data -----------
    data = build_dataloaders(cfg)
    print(
        f"Train: {len(data['df_tr'])} | Val: {len(data['df_va'])} | "
        f"Cal: {len(data['df_cal'])} | Test: {len(data['df_te'])}"
    )

    # ----------- Model -----------
    model = VimHybrid(model_cfg=cfg.model).to(DEVICE)
    print()
    print(model.parameter_summary())
    print()

    # ----------- Loss + augmentations -----------
    criterion = HierarchicalFocalLoss(
        num_classes=cfg.model.num_classes,
        num_binary=cfg.model.num_binary_classes,
        focal_gamma=cfg.model.focal_gamma,
        binary_focal_gamma=cfg.model.binary_focal_gamma,
        consistency_weight=cfg.model.consistency_weight,
        binary_aux_weight=cfg.model.binary_aux_weight,
        label_smoothing=cfg.model.label_smoothing,
    )
    mixup = MixupTransform(
        alpha=cfg.model.mixup_alpha,
        num_classes=cfg.model.num_classes,
        label_smoothing=cfg.model.label_smoothing,
    )

    # ----------- Optimizer -----------
    param_groups = make_param_groups(model, weight_decay=cfg.train.weight_decay)
    optimizer = torch.optim.AdamW(param_groups, lr=cfg.train.lr_peak, betas=(0.9, 0.999))

    n_steps_per_ep = len(data["train_loader"])
    total_steps = n_steps_per_ep * cfg.train.epochs
    warmup_steps = n_steps_per_ep * cfg.train.warmup_epochs

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        ratio = cfg.train.lr_min / cfg.train.lr_peak
        return ratio + 0.5 * (1 - ratio) * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ema = ModelEMA(model, decay=cfg.train.ema_decay)

    # ----------- Optional resume -----------
    best_f1 = -1.0
    start_epoch = 0
    if args.resume and os.path.exists(cfg.train.last_ckpt):
        try:
            ck = torch.load(cfg.train.last_ckpt, map_location=DEVICE, weights_only=False)
            model.load_state_dict(ck["model"])
            optimizer.load_state_dict(ck["optimizer"])
            scheduler.load_state_dict(ck["scheduler"])
            ema.module.load_state_dict(ck["ema"])
            best_f1 = ck["best_f1"]
            start_epoch = ck["epoch"] + 1
            print(f"Resumed from epoch {start_epoch + 1} (best F1_sub={best_f1:.4f})")
        except Exception as e:
            print(f"Resume failed: {e}; starting fresh")

    history = OrderedDict([
        ("epoch", []), ("train_loss", []), ("train_acc", []),
        ("val_loss", []), ("val_acc_sub", []), ("val_f1_sub", []),
        ("val_acc_bin", []), ("val_f1_bin", []),
        ("ema_val_loss", []), ("ema_val_acc_sub", []),
        ("ema_val_acc_bin", []), ("ema_val_f1_sub", []),
        ("lr", []),
    ])

    # ----------- Training loop -----------
    t0 = time.time()
    for epoch in range(start_epoch, cfg.train.epochs):
        tl, ta = train_one_epoch(
            model, data["train_loader"], optimizer, scheduler,
            ema, epoch, cfg.train.epochs,
            criterion, mixup, DEVICE, amp_ctx,
        )
        # Validate on the EMA model (lighter load, 64 batch)
        cfg.data.batch_size = max(64, args.batch_size)
        ema_eval = evaluate_val(ema.module, data["val_loader"], cfg, DEVICE, amp_ctx)
        cfg.data.batch_size = args.batch_size

        history["epoch"].append(epoch + 1)
        history["train_loss"].append(tl)
        history["train_acc"].append(ta)
        history["ema_val_loss"].append(ema_eval["loss"])
        history["ema_val_acc_sub"].append(ema_eval["acc_sub"])
        history["ema_val_acc_bin"].append(ema_eval["acc_bin"])
        history["ema_val_f1_sub"].append(ema_eval["f1_sub"])
        history["lr"].append(optimizer.param_groups[0]["lr"])

        print(
            f"ep{epoch+1:02d}/{cfg.train.epochs} | "
            f"trn {tl:.4f}/{ta:.3f} | "
            f"EMA val sub={ema_eval['acc_sub']:.3f}/f1 {ema_eval['f1_sub']:.3f} | "
            f"bin={ema_eval['acc_bin']:.3f}/f1 {ema_eval['f1_bin']:.3f} | "
            f"lr={history['lr'][-1]:.2e} dt={time.time()-t0:.0f}s"
        )

        # Save every epoch (last.pt) and the best EMA so far (best.pt)
        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "ema": ema.module.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_f1": best_f1,
                "history": history,
            },
            cfg.train.last_ckpt,
        )
        if ema_eval["f1_sub"] > best_f1:
            best_f1 = ema_eval["f1_sub"]
            torch.save(
                {
                    "epoch": epoch,
                    "model": ema.module.state_dict(),
                    "best_f1_sub": best_f1,
                    "config_overrides": {
                        "description": f"trained with seed {cfg.data.random_seed}, {cfg.train.epochs}ep",
                        "data": {"random_seed": cfg.data.random_seed},
                        "train": {"epochs": cfg.train.epochs},
                    },
                },
                cfg.train.best_ckpt,
            )
            print(f"  -> new best EMA F1_sub={best_f1:.4f} at ep{epoch+1}")

    print(f"\nDone in {time.time()-t0:.0f}s. Best EMA F1_sub = {best_f1:.4f}")

    # ----------- Final evaluation + report -----------
    print("\n=== Final held-out test evaluation ===")
    summary = evaluate(cfg.train.best_ckpt, cfg.train.work_dir, "vimhybrid-final")
    _write_report(cfg, history, summary, best_f1)


def _write_report(cfg, history, summary, best_f1):
    out = os.path.join(cfg.train.work_dir, "evaluation_report.md")
    per_class = summary["per_class"]
    per_class_md = "\n".join(
        f"| {name} | {v['precision']:.4f} | {v['recall']:.4f} | "
        f"{v['f1-score']:.4f} | {v['support']:.0f} |"
        for name, v in per_class.items()
        if name not in ("accuracy", "macro avg", "weighted avg")
    )
    macro = per_class["macro avg"]

    content = f"""# VimHybrid Evaluation Report

## 1. Model Configuration and Identification

* Checkpoint: `vimhybrid_runs/vimhybrid_best.pt`
* Architecture: CNN-SSM Hybrid (configured via `vimhybrid/ModelConfig`)
* Total parameters: **{summary['params_m']:.3f}M**
* FLOPs: {summary['flops_m']:.1f}M (per single forward pass)
* Peak VRAM inference: {summary['peak_vram_mib']:.0f} MiB
* Throughput inference: {summary['throughput_imgs_per_s']:.0f} img/s

## 2. Test Set Metrics

* Binary Accuracy          = {summary['test_acc_bin']:.4f}
* Binary Balanced Accuracy = {summary['test_bacc_bin']:.4f}
* Binary F1 (macro)        = {summary['test_f1_bin']:.4f}
* **Subclass Accuracy      = {summary['test_acc_sub']:.4f}**
* **Subclass F1 (macro)    = {summary['test_f1_sub']:.4f}**

## 3. Per-class Subclass Performance (held-out test)

| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
{per_class_md}

## 4. Training History (Best Validation Subclass F1: {best_f1:.4f})

| Epoch | Train Loss | Train Acc | Val Sub Acc | Val Sub F1 |
|---|---|---|---|---|
"""
    for i, ep in enumerate(history["epoch"]):
        content += (
            f"| {ep} | {history['train_loss'][i]:.4f} | "
            f"{history['train_acc'][i]:.3f} | "
            f"{history['ema_val_acc_sub'][i]:.3f} | "
            f"{history['ema_val_f1_sub'][i]:.3f} |\n"
        )

    content += f"""

## 5. Architectural Specification

The optimized `VimHybridConfig` defaults define the following architecture:

```yaml
Stem:        (3 -> 32 -> 64 channels), stride 4x downsampling
Stage 1:      112 channels, 2 MBConv blocks (4x expand + SE + drop_path 0.025)
Stage 2:      160 channels, 2 MBConv blocks (4x expand + SE + drop_path 0.05)
FPN Skip:    Stage 1 features projected and downsampled, added to Stage 2 features
Pos Embed:   Learned 2D positional embeddings (14x14 grid)
SSM Stack:   3x VimHybridSSMBlock (Mamba-3 SISO, dim=192, d_state=32,
             head_dim=32, expand=2, 2-directional scan row-major, learned gate)
Pooling:     Generalized Mean (GeM) pooling (learnable parameter p)
Classifier:  Dual-head projections: subclass_logits[6] + binary_logits[2]
Loss Function: HierarchicalFocalLoss (subclass CE + auxiliary binary CE)
Optimization: AdamW (lr=3e-4, wd=0.05, Cosine Annealing, 5-epoch warmup)
```

## 6. Inference and Deployment

Inference can be performed via the optimized `infer.py` script:

```bash
# Single image
python infer.py path/to/img.jpg --ckpt vimhybrid_runs/vimhybrid_best.pt

# Batch evaluation via CSV
python infer.py --csv path/to/labels.csv --img_dir path/to/images --ckpt vimhybrid_runs/vimhybrid_best.pt
```
"""
    with open(out, "w") as f:
        f.write(content)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
