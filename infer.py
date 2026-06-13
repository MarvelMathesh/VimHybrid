"""VimHybrid inference — hierarchical classification + OOD rejection.

Usage:
    python infer.py img1.jpg img2.png ...
    python infer.py --csv <test_labels.csv>
    python infer.py --csv <test_labels.csv> --img_dir ./Images --verbose
"""
import os
import sys
import math
import time
import argparse
import contextlib

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2

from vimhybrid import (
    VimHybrid,
    KNNScorer, MahalanobisScorer,
    compute_energy,
)

SUBCLASS_NAMES = [
    "civilian car", "civilian aircraft",
    "military truck", "military tank", "military aircraft", "military helicopter",
]


# Preprocessing
IMG_SIZE = 224
RESIZE = int(IMG_SIZE * 1.1428)
_preproc = A.Compose([
    A.LongestMaxSize(max_size=RESIZE),
    A.PadIfNeeded(min_height=RESIZE, min_width=RESIZE, border_mode=0, fill=0),
    A.CenterCrop(height=IMG_SIZE, width=IMG_SIZE),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2(),
])


def clamp_bbox(xmin, ymin, xmax, ymax, W, H, pad_frac=0.10):
    bw, bh = xmax - xmin, ymax - ymin
    pw, ph = int(round(bw * pad_frac)), int(round(bh * pad_frac))
    x1 = max(0, int(xmin) - pw)
    y1 = max(0, int(ymin) - ph)
    x2 = min(W, int(xmax) + pw)
    y2 = min(H, int(ymax) + ph)
    return x1, y1, x2, y2


def load_and_preprocess(paths, bboxes=None):
    tensors = []
    for idx, p in enumerate(paths):
        img = Image.open(p).convert("RGB")
        W, H = img.size
        if bboxes is not None and bboxes[idx] is not None:
            xmin, ymin, xmax, ymax = bboxes[idx]
            if not any(math.isnan(v) for v in (xmin, ymin, xmax, ymax)):
                img = img.crop(clamp_bbox(xmin, ymin, xmax, ymax, W, H))
        img_resized = img.resize((RESIZE, RESIZE), Image.BILINEAR)
        tensors.append(_preproc(image=np.asarray(img_resized))["image"])
    return torch.stack(tensors)


def build_model(ckpt_path, device):
    print(f"[load] {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("model", ckpt)
    if any(k.startswith("module.") for k in sd):
        sd = {k.replace("module.", ""): v for k, v in sd.items()}

    mdl = VimHybrid(num_classes=6, dim=192, d_state=32, expand=2,
                    headdim=32, drop_path=0.1,
                    num_scan_directions=2, gem_p=3.0)
    mdl.load_state_dict(sd, strict=False)
    n = sum(p.numel() for p in mdl.parameters())
    print(f"[load] {n/1e6:.3f}M params | F1={ckpt.get('best_f1', float('nan')):.4f} "
          f"| theta={ckpt.get('best_theta', 0.5):.2f}")

    has_ood_feats = ckpt.get("train_ood_features") is not None
    if has_ood_feats:
        print(f"[load] Multi-layer OOD features: {ckpt['train_ood_features'].shape}")

    return (mdl.to(device).eval(),
            ckpt.get("best_theta", 0.5),
            ckpt.get("train_features"),
            ckpt.get("train_ood_features"),
            ckpt.get("train_labels"),
            ckpt.get("best_tau_knn"),
            ckpt.get("best_tau_maha"),
            ckpt.get("best_tau_energy"))


def run_inference(paths, bboxes, model, theta, train_features, train_ood_features,
                  train_labels, tau_knn, tau_maha, tau_energy, device,
                  batch_size=64, verbose=True):
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_ctx = (torch.amp.autocast("cuda", dtype=torch.bfloat16)
               if use_bf16 else contextlib.nullcontext())

    # OOD scorers — KNN on multi-layer ood_vector, Mahalanobis on pooled
    knn = None
    maha = None
    use_multi_layer = train_ood_features is not None and tau_knn is not None
    if use_multi_layer:
        knn = KNNScorer(k=5)
        knn.fit(train_ood_features)
        knn.threshold = tau_knn
    elif train_features is not None and tau_knn is not None:
        knn = KNNScorer(k=5)
        knn.fit(train_features)
        knn.threshold = tau_knn
    if train_features is not None and tau_maha is not None and train_labels is not None:
        maha = MahalanobisScorer(num_classes=6)
        maha.fit(train_features, train_labels)
        maha.threshold = tau_maha

    t0 = time.perf_counter()
    probs_list, p_mil_list, pooled_list, ood_vec_list, energies_list = [], [], [], [], []

    for start in range(0, len(paths), batch_size):
        bp = paths[start:start + batch_size]
        bb = bboxes[start:start + batch_size] if bboxes else None
        x = load_and_preprocess(bp, bb).to(device)
        with torch.inference_mode(), amp_ctx:
            ood_dict = model.extract_ood_features(x)
        logits_cpu = ood_dict["logits"].float().cpu()
        probs_list.append(F.softmax(logits_cpu, dim=-1).numpy())
        lse_mil = torch.logsumexp(logits_cpu[:, 2:], dim=-1)
        lse_civ = torch.logsumexp(logits_cpu[:, :2], dim=-1)
        p_mil_list.append(torch.sigmoid(lse_mil - lse_civ).numpy())
        pooled_list.append(ood_dict["pooled"].float().cpu().numpy())
        ood_vec_list.append(ood_dict["ood_vector"].float().cpu().numpy())
        energies_list.append(compute_energy(logits_cpu).numpy())

    probs_all = np.concatenate(probs_list)
    p_mil = np.concatenate(p_mil_list)
    pooled_all = np.concatenate(pooled_list)
    ood_vec_all = np.concatenate(ood_vec_list)
    energies = np.concatenate(energies_list)

    # KNN on multi-layer ood_vector (or fallback to pooled)
    knn_dists = knn.score(ood_vec_all) if (knn and use_multi_layer) else \
                knn.score(pooled_all) if knn else None
    maha_dists = maha.score(pooled_all) if maha else None

    dt = (time.perf_counter() - t0) * 1000
    n_rejected = 0

    for i, p in enumerate(paths):
        fname = os.path.basename(p)
        pm = float(p_mil[i])

        # OOD rejection
        is_ood = False
        reason = ""
        if knn_dists is not None:
            d = float(knn_dists[i])
            if d > tau_knn:
                is_ood = True
                reason = f"knn={d:.4f}(tau={tau_knn:.4f})"
        if tau_energy is not None:
            e = float(energies[i])
            if e > tau_energy:
                is_ood = True
                reason += f" energy={e:.4f}(tau={tau_energy:.4f})"
        if maha_dists is not None:
            reason += f" maha={float(maha_dists[i]):.4f}"

        if is_ood:
            n_rejected += 1
            if verbose:
                print(f"  REJECT -> OOD  {reason}  | {fname}")
            continue

        # Classification
        dist_str = f"knn={float(knn_dists[i]):.4f}" if knn_dists is not None else ""
        if maha_dists is not None:
            dist_str += f" maha={float(maha_dists[i]):.4f}"

        if pm >= theta:
            sub_idx = 2 + int(np.argmax(probs_all[i, 2:]))
            cls_str = f"MIL -> {SUBCLASS_NAMES[sub_idx]:<25}"
            color, p_bin = "\033[91m", pm
        else:
            sub_idx = int(np.argmax(probs_all[i, :2]))
            cls_str = f"CIV -> {SUBCLASS_NAMES[sub_idx]:<25}"
            color, p_bin = "\033[92m", 1.0 - pm

        p_sub = float(probs_all[i, sub_idx])

        if verbose:
            print(f"{color}{cls_str}\033[0m P={p_bin:.4f}/{p_sub:.4f} "
                  f"{dist_str}  | {fname}")

    n = sum(1 for p in paths if os.path.exists(p))
    print(f"\n{n} images in {dt:.0f}ms ({n/max(dt/1000, 0.001):.1f} img/s)")
    print(f"  Accepted: {n - n_rejected}  |  Rejected (OOD): {n_rejected}")


def main():
    parser = argparse.ArgumentParser(description="VimHybrid inference")
    parser.add_argument("images", nargs="*")
    parser.add_argument("--csv", type=str, default=None)
    parser.add_argument("--img_dir", type=str,
                        default="./Military and Civilian Vehicles Classification/Images")
    parser.add_argument("--ckpt", type=str, default="./vimhybrid_runs/vimhybrid_best.pt")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--no_crop", action="store_true")
    args = parser.parse_args()

    bboxes = None
    if args.csv:
        import pandas as pd
        df = pd.read_csv(args.csv).drop_duplicates(subset="filename", keep="first")
        paths, bboxes = [], []
        has_bb = all(c in df.columns for c in ["xmin", "ymin", "xmax", "ymax"]) and not args.no_crop
        for _, row in df.iterrows():
            p = os.path.join(args.img_dir, row["filename"])
            if os.path.exists(p):
                paths.append(p)
                bboxes.append(
                    (float(row["xmin"]), float(row["ymin"]), float(row["xmax"]), float(row["ymax"]))
                    if has_bb else None)
        if not paths:
            print("No images found."); sys.exit(1)
        print(f"Loaded {len(paths)} images")
        if not has_bb:
            bboxes = None
    else:
        paths = args.images
        if not paths:
            print("Usage: infer.py <img1> ... or --csv <file>"); sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, theta, train_features, train_ood_features, train_labels, \
        tau_knn, tau_maha, tau_energy = build_model(args.ckpt, device)

    run_inference(paths, bboxes, model, theta, train_features, train_ood_features,
                  train_labels, tau_knn, tau_maha, tau_energy, device,
                  verbose=args.verbose or len(paths) <= 30)


if __name__ == "__main__":
    main()
