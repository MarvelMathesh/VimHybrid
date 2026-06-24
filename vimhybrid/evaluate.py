"""Model evaluation pipeline.

Loads a trained checkpoint, evaluates the test set, and produces:
- Classification metrics (per-class precision, recall, F1, and balanced accuracy).
- Domain and subclass prediction confusion matrices.
- Resource efficiency profiles (FLOPs, peak memory, throughput).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score, f1_score, balanced_accuracy_score,
    confusion_matrix, classification_report,
)
from tqdm.auto import tqdm

from vimhybrid import (
    VimHybrid, VimHybridConfig,
)
from vimhybrid.efficiency import EfficiencyTracker, estimate_flops
from vimhybrid.data import build_dataloaders


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--out_dir", type=str, default="./vimhybrid_runs")
    p.add_argument("--id_tag", type=str, default="parsed-eval")
    return p.parse_args()


def _load_cfg_from_ckpt(ckpt: dict) -> VimHybridConfig:
    """Rebuild VimHybridConfig from a checkpoint's stored overrides.

    Falls back to defaults if `config_overrides` is absent (legacy ckpts).
    """
    cfg = VimHybridConfig()
    overrides = ckpt.get("config_overrides", {}) or {}
    model_over = overrides.get("model", {})
    train_over = overrides.get("train", {})
    data_over = overrides.get("data", {})
    for k, v in model_over.items():
        if hasattr(cfg.model, k):
            setattr(cfg.model, k, v)
    for k, v in train_over.items():
        if hasattr(cfg.train, k):
            setattr(cfg.train, k, v)
    for k, v in data_over.items():
        if hasattr(cfg.data, k):
            setattr(cfg.data, k, v)
    cfg.validate()
    return cfg


def evaluate(ckpt_path: str, out_dir: str, id_tag: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_ctx = (lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16)
               if use_bf16 else contextlib.nullcontext())

    print(f"[eval] loading {ckpt_path}")
    ckpt = torch.load(ckpt_path, weights_only=False, map_location="cpu")
    sd = ckpt.get("model", ckpt)
    sd = {k.replace("module.", ""): v for k, v in sd.items()}

    cfg = _load_cfg_from_ckpt(ckpt)
    model = VimHybrid(model_cfg=cfg.model).to(device)
    model.load_state_dict(sd, strict=False)
    model.eval()
    print(f"[eval] {model.parameter_summary()}")

    # Build dataloaders using the same config (to ensure consistent splits)
    cfg.data.batch_size = 32
    data = build_dataloaders(cfg)
    test_loader = data["test_loader"]
    print(f"[eval] test set size: {len(data['df_te'])}")

    # Efficiency snapshot
    eff = EfficiencyTracker()
    eff.params_m = sum(p.numel() for p in model.parameters()) / 1e6
    try:
        eff.flops_m = estimate_flops(model)
    except Exception:
        eff.flops_m = float("nan")
    if device.type == "cuda":
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        with amp_ctx():
            dummy = next(iter(test_loader))[0][:32].to(device)
            for _ in range(3):
                _ = model(dummy)
        eff.peak_vram_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
        import time
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with amp_ctx():
            for _ in range(10):
                _ = model(dummy)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        eff.throughput_imgs_per_s = (dummy.size(0) * 10) / max(dt, 1e-6)
    print(f"[eval] efficiency: {eff.as_dict()}")

    # Metric computation
    all_logits, all_bin, all_sub, all_logits_bin = [], [], [], []
    for x, y_bin, y_sub in tqdm(test_loader, desc="[eval] test"):
        x = x.to(device, non_blocking=True)
        y_bin = y_bin.to(device, non_blocking=True)
        y_sub = y_sub.to(device, non_blocking=True)
        with torch.no_grad(), amp_ctx():
            out = model(x, return_heads=True)
        sub_logits = out["sub_logits"].float().cpu()
        all_logits.append(sub_logits)
        all_logits_bin.append(out["binary_logits"].float().cpu())
        all_bin.append(y_bin.cpu())
        all_sub.append(y_sub.cpu())
    sub_logits_all = torch.cat(all_logits).numpy()
    bin_logits_all = torch.cat(all_logits_bin).numpy()
    y_bin_all = torch.cat(all_bin).numpy()
    y_sub_all = torch.cat(all_sub).numpy()

    probs = F.softmax(torch.from_numpy(sub_logits_all), dim=-1).numpy()
    preds_sub = probs.argmax(axis=-1)
    preds_bin = (preds_sub >= 2).astype(int)
    acc_sub = float(accuracy_score(y_sub_all, preds_sub))
    acc_bin = float(accuracy_score(y_bin_all, preds_bin))
    bacc_bin = float(balanced_accuracy_score(y_bin_all, preds_bin))
    f1_sub = float(f1_score(y_sub_all, preds_sub, average="macro"))
    f1_bin = float(f1_score(y_bin_all, preds_bin, average="macro"))

    per_class = classification_report(
        y_sub_all, preds_sub, target_names=cfg.subclass_names, output_dict=True
    )

    os.makedirs(out_dir, exist_ok=True)
    summary = OrderedDict()
    summary["id"] = id_tag
    summary["ckpt"] = ckpt_path
    summary["params_m"] = eff.params_m
    summary["flops_m"] = eff.flops_m
    summary["peak_vram_mib"] = eff.peak_vram_mib
    summary["throughput_imgs_per_s"] = eff.throughput_imgs_per_s
    summary["test_acc_sub"] = acc_sub
    summary["test_acc_bin"] = acc_bin
    summary["test_bacc_bin"] = bacc_bin
    summary["test_f1_sub"] = f1_sub
    summary["test_f1_bin"] = f1_bin
    summary["per_class"] = per_class

    out_path = os.path.join(out_dir, f"{id_tag}_eval.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[eval] summary → {out_path}")
    print(f"[eval] sub_acc={acc_sub:.4f} sub_f1={f1_sub:.4f} "
          f"bin_acc={acc_bin:.4f} bin_f1={f1_bin:.4f} bacc_bin={bacc_bin:.4f}")
    return summary


if __name__ == "__main__":
    args = parse_args()
    evaluate(args.ckpt, args.out_dir, args.id_tag)
