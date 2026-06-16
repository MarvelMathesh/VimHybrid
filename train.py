"""VimHybrid training script.

Usage:
    python train.py
    python train.py --resume
    python train.py --epochs 60 --work_dir ./custom_runs
"""
import os
import math
import time
import random
import argparse
import contextlib
from collections import OrderedDict

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, balanced_accuracy_score,
)

from vimhybrid import (
    VimHybridConfig, VimHybrid,
    HierarchicalFocalLoss, HierarchyConsistencyLoss, MixupTransform,
    VirtualOutlierSynthesis,
    KNNScorer, MahalanobisScorer,
    calibrate_threshold, predict_hierarchical, ModelEMA, compute_energy,
)
from vimhybrid.data import build_dataloaders, VimHybridDataset

import warnings
warnings.filterwarnings("ignore")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_BF16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()


def seed_everything(seed: int = 42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def parse_args():
    p = argparse.ArgumentParser(description="VimHybrid training")
    p.add_argument("--resume", action="store_true", help="Resume from last checkpoint")
    p.add_argument("--epochs", type=int, default=None, help="Override epochs")
    p.add_argument("--batch_size", type=int, default=None, help="Override batch size")
    p.add_argument("--work_dir", type=str, default="./vimhybrid_runs")
    return p.parse_args()


def build_config(args) -> VimHybridConfig:
    cfg = VimHybridConfig()
    if args.epochs is not None:
        cfg.train.epochs = args.epochs
    if args.batch_size is not None:
        cfg.data.batch_size = args.batch_size
    cfg.train.work_dir = args.work_dir
    cfg.train.best_ckpt = os.path.join(args.work_dir, "vimhybrid_best.pt")
    cfg.train.last_ckpt = os.path.join(args.work_dir, "vimhybrid_last.pt")
    return cfg


def make_param_groups(model, weight_decay=0.05):
    decay, nodecay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if (p.ndim == 1 or n.endswith("bias")
                or getattr(p, "_no_weight_decay", False)
                or "pos_embed" in n):
            nodecay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": nodecay, "weight_decay": 0.0},
    ]


def train_one_epoch(model, loader, optimizer, scheduler, ema, epoch, total_epochs,
                    criterion, consistency_loss_fn, mixup, vos, cfg, device, amp_ctx):
    model.train()
    pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{total_epochs} [train]")
    n_seen, n_correct_bin, loss_sum, loss_n = 0, 0, 0.0, 0
    vos_active = vos is not None and epoch >= cfg.model.vos_start_epoch

    for step, (x, y_bin, y_sub) in enumerate(pbar):
        x = x.to(device, non_blocking=True)
        y_bin = y_bin.to(device, non_blocking=True)
        y_sub = y_sub.to(device, non_blocking=True)

        do_mix = np.random.rand() < cfg.model.mixup_p
        if do_mix:
            x_in, y_soft_sub = mixup(x, y_sub)
        else:
            x_in = x
            y_soft_sub = criterion.make_soft_targets(y_sub)

        optimizer.zero_grad(set_to_none=True)
        with amp_ctx():
            # Get features first (needed for VOS queue)
            model.return_features = True
            features = model(x_in)
            model.return_features = False
            logits = model.head(model.dropout(features))

            loss = criterion(logits, y_soft_sub, y_bin)
            if consistency_loss_fn is not None:
                loss = loss + cfg.model.consistency_weight * consistency_loss_fn(logits)

            # VOS: update queue with real (non-mixup) features, compute energy reg loss
            if vos is not None:
                if not do_mix:
                    vos.update_queue(features.detach(), y_sub)
                if vos_active:
                    vos_loss = vos.compute_vos_loss(logits, model.head, model.dropout)
                    loss = loss + vos_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
        optimizer.step()
        scheduler.step()
        ema.update(model)

        with torch.no_grad():
            probs = F.softmax(logits, dim=-1)
            p_mil = probs[:, 2:].sum(dim=-1)
            preds_bin = (p_mil >= 0.5).long()
            loss_sum += loss.item() * y_bin.size(0)
            loss_n += y_bin.size(0)
            if not do_mix:
                n_correct_bin += (preds_bin == y_bin).sum().item()
                n_seen += y_bin.size(0)

        pbar.set_postfix(loss=f"{loss.item():.4f}",
                         acc_bin=f"{n_correct_bin/max(1, n_seen):.3f}",
                         lr=f"{optimizer.param_groups[0]['lr']:.2e}")
    return loss_sum / max(1, loss_n), n_correct_bin / max(1, n_seen)


@torch.no_grad()
def validate(model, loader, use_ema, ema, tag, calibrated_theta, cfg, device, amp_ctx):
    target_model = ema.module if use_ema else model
    target_model.eval()
    pbar = tqdm(loader, desc=f"[{tag}{' EMA' if use_ema else ''}]")
    loss_sum, n_seen = 0.0, 0
    all_probs, all_bin, all_sub = [], [], []

    criterion = HierarchicalFocalLoss(
        num_classes=cfg.model.num_classes, gamma=cfg.model.focal_gamma,
        beta=cfg.model.focal_beta, label_smoothing=cfg.model.label_smoothing)

    for x, y_bin, y_sub in pbar:
        x = x.to(device, non_blocking=True)
        y_bin = y_bin.to(device, non_blocking=True)
        y_sub = y_sub.to(device, non_blocking=True)
        with amp_ctx():
            logits = target_model(x)
            y_soft = criterion.make_soft_targets(y_sub)
            loss = criterion(logits, y_soft, y_bin)
        probs = F.softmax(logits, dim=-1)
        loss_sum += loss.item() * y_bin.size(0)
        n_seen += y_bin.size(0)
        all_probs.append(probs.float().cpu())
        all_bin.append(y_bin.cpu())
        all_sub.append(y_sub.cpu())

    probs_all = torch.cat(all_probs).numpy()
    y_bin_all = torch.cat(all_bin).numpy()
    y_sub_all = torch.cat(all_sub).numpy()

    p_mil_all = probs_all[:, 2:].sum(axis=-1)
    best_theta, _ = calibrate_threshold(y_bin_all, p_mil_all)
    eval_theta = calibrated_theta if tag in ("test", "best-val") else best_theta
    preds_bin, preds_sub = predict_hierarchical(probs_all, eval_theta)

    acc_bin = accuracy_score(y_bin_all, preds_bin)
    acc_sub = accuracy_score(y_sub_all, preds_sub)
    bacc_bin = balanced_accuracy_score(y_bin_all, preds_bin)
    f1_bin = f1_score(y_bin_all, preds_bin, average="macro")
    f1_sub = f1_score(y_sub_all, preds_sub, average="macro")
    try:
        auc_bin = roc_auc_score(y_bin_all, p_mil_all)
    except Exception:
        auc_bin = float("nan")

    return (loss_sum / max(1, n_seen), acc_bin, acc_sub, bacc_bin,
            f1_bin, f1_sub, auc_bin, y_bin_all, y_sub_all,
            p_mil_all, probs_all, best_theta)


def main():
    args = parse_args()
    cfg = build_config(args)

    print(f"Device: {DEVICE}", end="")
    if torch.cuda.is_available():
        print(f" ({torch.cuda.get_device_name(0)})")
    else:
        print()
    print(f"Mamba3: OK | BF16: {USE_BF16}")

    seed_everything(cfg.data.random_seed)
    os.makedirs(cfg.train.work_dir, exist_ok=True)

    # Data
    data = build_dataloaders(cfg)
    train_loader = data["train_loader"]
    val_loader = data["val_loader"]
    cal_loader = data["cal_loader"]
    print(f"Train: {len(data['df_tr'])} | Val: {len(data['df_va'])} | "
          f"Cal: {len(data['df_cal'])} | Test: {len(data['df_te'])}")

    # Model
    model = VimHybrid(
        num_classes=cfg.model.num_classes, dim=cfg.model.dim,
        d_state=cfg.model.d_state, expand=cfg.model.expand,
        headdim=cfg.model.headdim, drop_path=cfg.model.drop_path,
        num_scan_directions=cfg.model.num_scan_directions,
        gem_p=cfg.model.gem_p,
    ).to(DEVICE)
    print(f"\n{model.parameter_summary()}")

    model.eval()
    with torch.no_grad():
        dummy = torch.randn(2, 3, cfg.data.img_size, cfg.data.img_size, device=DEVICE)
        print(f"Forward OK -> {tuple(model(dummy).shape)}")

    # Losses
    criterion = HierarchicalFocalLoss(
        num_classes=cfg.model.num_classes, gamma=cfg.model.focal_gamma,
        beta=cfg.model.focal_beta, label_smoothing=cfg.model.label_smoothing)
    consistency_loss_fn = HierarchyConsistencyLoss(temperature=0.5)
    mixup = MixupTransform(alpha=cfg.model.mixup_alpha,
                           num_classes=cfg.model.num_classes,
                           label_smoothing=cfg.model.label_smoothing)

    # VOS (Virtual Outlier Synthesis)
    vos = None
    if cfg.model.use_vos:
        vos = VirtualOutlierSynthesis(
            num_classes=cfg.model.num_classes, feat_dim=cfg.model.dim,
            queue_size=cfg.model.vos_queue_size,
            start_epoch=cfg.model.vos_start_epoch,
            sample_from=cfg.model.vos_sample_from,
            num_select=cfg.model.vos_num_select,
            loss_weight=cfg.model.vos_loss_weight,
        ).to(DEVICE)
        print(f"VOS: enabled (start_epoch={cfg.model.vos_start_epoch}, "
              f"queue={cfg.model.vos_queue_size}/class, weight={cfg.model.vos_loss_weight})")

    # Optimizer + scheduler
    param_groups = make_param_groups(model, weight_decay=cfg.train.weight_decay)
    if vos is not None:
        param_groups.append({"params": vos.get_params(), "weight_decay": 0.0})
    optimizer = torch.optim.AdamW(param_groups, lr=cfg.train.lr_peak, betas=(0.9, 0.999))

    total_steps = len(train_loader) * cfg.train.epochs
    warmup_steps = len(train_loader) * cfg.train.warmup_epochs

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        ratio = cfg.train.lr_min / cfg.train.lr_peak
        return ratio + 0.5 * (1 - ratio) * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ema = ModelEMA(model, decay=cfg.train.ema_decay)

    amp_ctx = (lambda: torch.amp.autocast('cuda', dtype=torch.bfloat16)
               if USE_BF16 and cfg.train.use_bf16 else contextlib.nullcontext)

    # History
    history = {k: [] for k in [
        "train_loss", "train_acc_bin", "val_loss", "val_acc_bin", "val_acc_sub",
        "val_f1_bin", "val_f1_sub", "val_auc",
        "ema_val_loss", "ema_val_acc_bin", "ema_val_acc_sub",
        "ema_val_f1_bin", "ema_val_f1_sub", "ema_val_auc",
        "lr", "theta",
    ]}

    best_f1 = -1.0
    patience_left = cfg.train.patience
    epoch_start = 0

    if args.resume and os.path.exists(cfg.train.last_ckpt):
        try:
            ck = torch.load(cfg.train.last_ckpt, map_location=DEVICE, weights_only=False)
            model.load_state_dict(ck["model"])
            optimizer.load_state_dict(ck["optimizer"])
            scheduler.load_state_dict(ck["scheduler"])
            ema.module.load_state_dict(ck["ema"])
            best_f1 = ck["best_f1"]
            patience_left = ck["patience_left"]
            history = ck["history"]
            epoch_start = ck["epoch"] + 1
            print(f"Resumed from epoch {epoch_start + 1} (best F1={best_f1:.4f})")
        except Exception as e:
            print(f"Resume failed: {e}. Starting fresh.")

    # Training loop
    t0 = time.time()
    for ep in range(epoch_start, cfg.train.epochs):
        tl, ta = train_one_epoch(
            model, train_loader, optimizer, scheduler, ema, ep, cfg.train.epochs,
            criterion, consistency_loss_fn, mixup, vos, cfg, DEVICE, amp_ctx)

        vl, va_bin, va_sub, _, vf1_bin, vf1_sub, vauc, _, _, _, _, v_theta = \
            validate(model, val_loader, False, ema, "val", 0.5, cfg, DEVICE, amp_ctx)
        el, ea_bin, ea_sub, _, ef1_bin, ef1_sub, eauc, _, _, _, _, e_theta = \
            validate(model, val_loader, True, ema, "val", 0.5, cfg, DEVICE, amp_ctx)

        history["train_loss"].append(tl); history["train_acc_bin"].append(ta)
        history["val_loss"].append(vl); history["val_acc_bin"].append(va_bin)
        history["val_acc_sub"].append(va_sub)
        history["val_f1_bin"].append(vf1_bin); history["val_f1_sub"].append(vf1_sub)
        history["val_auc"].append(vauc)
        history["ema_val_loss"].append(el); history["ema_val_acc_bin"].append(ea_bin)
        history["ema_val_acc_sub"].append(ea_sub)
        history["ema_val_f1_bin"].append(ef1_bin); history["ema_val_f1_sub"].append(ef1_sub)
        history["ema_val_auc"].append(eauc)
        history["lr"].append(optimizer.param_groups[0]["lr"])
        history["theta"].append(e_theta)

        print(f"Epoch {ep+1:02d}/{cfg.train.epochs}  |  "
              f"train {tl:.4f}/{ta:.3f}  |  "
              f"val {vl:.4f}/f1_sub {vf1_sub:.3f}  |  "
              f"EMA {ea_bin:.3f}/f1_sub {ef1_sub:.3f} θ{e_theta:.2f}  |  "
              f"lr {history['lr'][-1]:.2e}  |  {time.time()-t0:.1f}s")

        torch.save({"epoch": ep, "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "ema": ema.module.state_dict(), "best_f1": best_f1,
                    "patience_left": patience_left, "history": history},
                   cfg.train.last_ckpt)

        if ef1_bin > best_f1:
            best_f1 = ef1_bin
            patience_left = cfg.train.patience
            torch.save({"epoch": ep, "model": ema.module.state_dict(),
                        "best_f1": best_f1, "history": history,
                        "best_theta": e_theta}, cfg.train.best_ckpt)
            print(f"  -> new best (EMA F1 {best_f1:.4f})")
        else:
            patience_left -= 1
            if patience_left <= 0:
                print(f"Early stopping at epoch {ep+1}")
                break

    print(f"\nDone in {time.time()-t0:.1f}s. Best EMA F1 = {best_f1:.4f}")

    # Evaluation
    evaluate_best(cfg, data, DEVICE, amp_ctx, history)


def evaluate_best(cfg, data, device, amp_ctx, history):
    print("\n=== Evaluating best checkpoint ===")
    ck = torch.load(cfg.train.best_ckpt, weights_only=False)

    model_best = VimHybrid(
        num_classes=cfg.model.num_classes, dim=cfg.model.dim,
        d_state=cfg.model.d_state, expand=cfg.model.expand,
        headdim=cfg.model.headdim, drop_path=0.0,
        num_scan_directions=cfg.model.num_scan_directions,
        gem_p=cfg.model.gem_p,
    ).to(device)
    model_best.load_state_dict(ck["model"])
    model_best.eval()

    # Calibrate theta
    _, _, _, _, _, _, _, y_bin_cal, _, _, _, calibrated_theta = \
        validate(model_best, data["cal_loader"], False, None, "cal",
                 0.5, cfg, device, amp_ctx)
    print(f"Calibrated theta: {calibrated_theta:.2f}")

    # Extract multi-layer features for OOD calibration
    train_ds = VimHybridDataset(
        data["df_tr"], cfg.data.img_dir, cfg.raw_to_subclass, cfg.subclass_to_binary,
        out_size=cfg.data.img_size, transform=data["val_aug"])
    train_eval_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=cfg.data.batch_size, shuffle=False,
        num_workers=cfg.data.num_workers)

    train_feats, train_ood_feats, train_labels = [], [], []
    with torch.no_grad():
        for bx, _, by in tqdm(train_eval_loader, desc="Train features"):
            with amp_ctx():
                ood_dict = model_best.extract_ood_features(bx.to(device))
            train_feats.append(ood_dict["pooled"].float().cpu())
            train_ood_feats.append(ood_dict["ood_vector"].float().cpu())
            train_labels.append(by)
    train_feats = torch.cat(train_feats).numpy()
    train_ood_feats = torch.cat(train_ood_feats).numpy()
    train_labels = torch.cat(train_labels).numpy()
    print(f"Train features: pooled={train_feats.shape}, ood_vector={train_ood_feats.shape}")

    cal_feats, cal_ood_feats, cal_logits = [], [], []
    with torch.no_grad():
        for bx, _, _ in tqdm(data["cal_loader"], desc="Cal features"):
            with amp_ctx():
                ood_dict = model_best.extract_ood_features(bx.to(device))
            cal_feats.append(ood_dict["pooled"].float().cpu())
            cal_ood_feats.append(ood_dict["ood_vector"].float().cpu())
            cal_logits.append(ood_dict["logits"].float().cpu())
    cal_feats = torch.cat(cal_feats).numpy()
    cal_ood_feats = torch.cat(cal_ood_feats).numpy()
    cal_logits = torch.cat(cal_logits)

    # Fit OOD scorers — KNN on rich multi-layer ood_vector, Mahalanobis on pooled
    knn = KNNScorer(k=cfg.ood.knn_k)
    knn.fit(train_ood_feats)
    tau_knn = knn.calibrate(cal_ood_feats, percentile=cfg.ood.knn_percentile)
    print(f"KNN tau (ood_vector): {tau_knn:.4f}")

    maha = MahalanobisScorer(num_classes=cfg.model.num_classes)
    maha.fit(train_feats, train_labels)
    tau_maha = maha.calibrate(cal_feats, percentile=cfg.ood.knn_percentile)
    print(f"Mahalanobis tau (pooled): {tau_maha:.4f}")

    # Energy threshold: 95th percentile of calibration energy scores
    cal_energy = compute_energy(cal_logits).numpy()
    tau_energy = float(np.percentile(cal_energy, cfg.ood.knn_percentile))
    print(f"Energy tau: {tau_energy:.4f}")

    # Final evaluation on TEST set (val is for model selection only)
    tel, te_bin, te_sub, te_bacc, te_f1_bin, te_f1_sub, te_auc, y_bin, y_sub, _, probs, _ = \
        validate(model_best, data["test_loader"], False, None, "test",
                 calibrated_theta, cfg, device, amp_ctx)
    preds_bin, preds_sub = predict_hierarchical(probs, calibrated_theta)

    # Save enriched checkpoint
    torch.save({
        "epoch": ck.get("epoch", cfg.train.epochs - 1),
        "model": ck["model"], "best_f1": ck["best_f1"],
        "best_theta": calibrated_theta,
        "train_features": train_feats, "train_labels": train_labels,
        "train_ood_features": train_ood_feats,
        "best_tau_knn": tau_knn, "best_tau_maha": tau_maha,
        "best_tau_energy": tau_energy,
        "test_acc_bin": te_bin, "test_acc_sub": te_sub,
    }, cfg.train.best_ckpt)

    # Print results
    print(f"\n=== Test Set Results ===")
    print(f"  Binary Acc     = {te_bin:.4f}")
    print(f"  Binary Bal Acc = {te_bacc:.4f}")
    print(f"  Binary F1      = {te_f1_bin:.4f}")
    print(f"  Binary AUC     = {te_auc:.4f}")
    print(f"  Subclass Acc   = {te_sub:.4f}")
    print(f"  Subclass F1    = {te_f1_sub:.4f}")
    print(f"\n{classification_report(y_bin, preds_bin, target_names=cfg.binary_names, digits=4)}")
    print(classification_report(y_sub, preds_sub, target_names=cfg.subclass_names, digits=4))

    # Plots
    _generate_plots(cfg, history, y_bin, y_sub, preds_bin, preds_sub)
    _write_report(cfg, calibrated_theta, tau_knn, tau_maha, tau_energy,
                  train_feats.shape[0], te_bin, te_sub, te_bacc, te_f1_bin,
                  te_f1_sub, te_auc,
                  y_bin, y_sub, preds_bin, preds_sub)


def _generate_plots(cfg, history, y_bin, y_sub, preds_bin, preds_sub):
    wd = cfg.train.work_dir

    # Binary confusion matrix
    cm = confusion_matrix(y_bin, preds_bin)
    cm_n = cm.astype(np.float32) / np.maximum(1, cm.sum(axis=1, keepdims=True))
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=cfg.binary_names, yticklabels=cfg.binary_names, ax=ax[0])
    ax[0].set_title("Binary CM (counts)")
    sns.heatmap(cm_n, annot=True, fmt=".2%", cmap="Blues",
                xticklabels=cfg.binary_names, yticklabels=cfg.binary_names, ax=ax[1])
    ax[1].set_title("Binary CM (row-%)")
    plt.tight_layout()
    plt.savefig(os.path.join(wd, "confusion_matrix_binary.png"), dpi=130)
    plt.close()

    # Subclass confusion matrix
    cm = confusion_matrix(y_sub, preds_sub)
    cm_n = cm.astype(np.float32) / np.maximum(1, cm.sum(axis=1, keepdims=True))
    fig, ax = plt.subplots(1, 2, figsize=(18, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=cfg.subclass_names, yticklabels=cfg.subclass_names, ax=ax[0])
    ax[0].set_title("Subclass CM (counts)")
    plt.setp(ax[0].get_xticklabels(), rotation=45, ha="right")
    sns.heatmap(cm_n, annot=True, fmt=".2%", cmap="Blues",
                xticklabels=cfg.subclass_names, yticklabels=cfg.subclass_names, ax=ax[1])
    ax[1].set_title("Subclass CM (row-%)")
    plt.setp(ax[1].get_xticklabels(), rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(wd, "confusion_matrix_subclass.png"), dpi=130)
    plt.close()

    # Curves
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    axes[0].plot(history["train_loss"], label="train", lw=2)
    axes[0].plot(history["val_loss"], label="val", lw=2)
    axes[0].plot(history["ema_val_loss"], label="EMA val", ls="--", lw=2)
    axes[0].set_title("Loss"); axes[0].legend(); axes[0].grid(True, alpha=0.3)
    axes[1].plot(history["train_acc_bin"], label="train bin", lw=2)
    axes[1].plot(history["ema_val_acc_bin"], label="EMA val bin", ls="--", lw=2)
    axes[1].plot(history["ema_val_acc_sub"], label="EMA val sub", ls=":", lw=2)
    axes[1].set_title("Accuracy"); axes[1].legend(); axes[1].grid(True, alpha=0.3)
    axes[2].plot(history["ema_val_f1_bin"], label="EMA F1 bin", lw=2)
    axes[2].plot(history["ema_val_f1_sub"], label="EMA F1 sub", ls="--", lw=2)
    axes[2].set_title("F1"); axes[2].legend(); axes[2].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(wd, "curves.png"), dpi=130)
    plt.close()
    print("Plots saved.")


def _write_report(cfg, theta, knn_tau, maha_tau, energy_tau, n_feats,
                  te_bin, te_sub, te_bacc, te_f1_bin, te_f1_sub, te_auc,
                  y_bin, y_sub, preds_bin, preds_sub):
    path = os.path.join(cfg.train.work_dir, "evaluation_report.md")
    bin_rep = classification_report(y_bin, preds_bin, target_names=cfg.binary_names, digits=4)
    sub_rep = classification_report(y_sub, preds_sub, target_names=cfg.subclass_names, digits=4)

    content = f"""# VimHybrid Evaluation Report

## 1. Threshold Calibration
*   Classifier Boundary ($\\theta$): {theta:.4f}
*   KNN-OOD Threshold ($\\tau_{{\\text{{KNN}}}}$): {knn_tau:.4f}
*   Mahalanobis Threshold ($\\tau_{{\\text{{Maha}}}}$): {maha_tau:.4f}
*   Energy Threshold ($\\tau_{{\\text{{Energy}}}}$): {energy_tau:.4f}
*   Reference Database: {n_feats} samples

## 2. Test Set Metrics
*   Binary Accuracy          = {te_bin:.4f}
*   Binary Balanced Accuracy = {te_bacc:.4f}
*   Binary F1 (macro)        = {te_f1_bin:.4f}
*   Binary ROC AUC           = {te_auc:.4f}
*   Subclass Accuracy        = {te_sub:.4f}
*   Subclass F1 (macro)      = {te_f1_sub:.4f}

## 3. Classification Reports

### Binary
```
{bin_rep}
```

### Subclass
```
{sub_rep}
```
"""
    with open(path, "w") as f:
        f.write(content)
    print(f"Report written to {path}")


if __name__ == "__main__":
    main()
