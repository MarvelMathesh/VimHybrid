"""VimHybrid inference pipeline.

Executes hierarchical domain-specific vehicle classification.
Optimized for high-performance and low-latency inference.
"""
from __future__ import annotations

import argparse
import contextlib
import math
import os
import sys
import time
import concurrent.futures

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

try:
    import cv2
    OPENCV_AVAILABLE = True
except ImportError:
    OPENCV_AVAILABLE = False

import albumentations as A
from albumentations.pytorch import ToTensorV2

from vimhybrid import VimHybrid, VimHybridConfig


SUBCLASS_NAMES = [
    "civilian car", "civilian aircraft",
    "military truck", "military tank",
    "military aircraft", "military helicopter",
]


def make_preprocess(img_size: int = 224):
    resize = int(img_size * 1.1428)
    return A.Compose([
        A.LongestMaxSize(max_size=resize),
        A.PadIfNeeded(min_height=resize, min_width=resize, border_mode=0, fill=0),
        A.CenterCrop(height=img_size, width=img_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


_PREPROC = make_preprocess(224)


def clamp_bbox(xmin, ymin, xmax, ymax, W, H, pad_frac=0.10):
    bw, bh = xmax - xmin, ymax - ymin
    pw, ph = int(round(bw * pad_frac)), int(round(bh * pad_frac))
    x1 = max(0, int(xmin) - pw)
    y1 = max(0, int(ymin) - ph)
    x2 = min(W, int(xmax) + pw)
    y2 = min(H, int(ymax) + ph)
    return x1, y1, x2, y2


def load_and_preprocess_single_cv2(p, bbox=None, img_size=224):
    img = cv2.imread(p)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {p}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    H, W, _ = img.shape
    if bbox is not None:
        xmin, ymin, xmax, ymax = bbox
        if not any(math.isnan(v) for v in (xmin, ymin, xmax, ymax)):
            x1, y1, x2, y2 = clamp_bbox(xmin, ymin, xmax, ymax, W, H)
            img = img[y1:y2, x1:x2]
    
    resize = int(img_size * 1.1428) # 256
    # Direct square resize matching PIL's behaviour in dataloader
    img_resized = cv2.resize(img, (resize, resize), interpolation=cv2.INTER_LINEAR)
    
    start_y = (resize - img_size) // 2
    start_x = (resize - img_size) // 2
    crop = img_resized[start_y:start_y + img_size, start_x:start_x + img_size]
    
    crop = crop.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    crop = (crop - mean) / std
    
    tensor = torch.from_numpy(crop.transpose(2, 0, 1))
    return tensor


def load_and_preprocess_single_pil(p, bbox=None, img_size=224):
    img = Image.open(p).convert("RGB")
    W, H = img.size
    if bbox is not None:
        xmin, ymin, xmax, ymax = bbox
        if not any(math.isnan(v) for v in (xmin, ymin, xmax, ymax)):
            img = img.crop(clamp_bbox(xmin, ymin, xmax, ymax, W, H))
    
    resize = int(img_size * 1.1428)
    img_resized = img.resize((resize, resize), Image.BILINEAR)
    tensor = _PREPROC(image=np.asarray(img_resized))["image"]
    return tensor


def load_and_preprocess_batch(paths, bboxes=None, img_size=224):
    if len(paths) == 1:
        bbox = bboxes[0] if bboxes is not None else None
        if OPENCV_AVAILABLE:
            try:
                return load_and_preprocess_single_cv2(paths[0], bbox, img_size).unsqueeze(0)
            except Exception:
                return load_and_preprocess_single_pil(paths[0], bbox, img_size).unsqueeze(0)
        else:
            return load_and_preprocess_single_pil(paths[0], bbox, img_size).unsqueeze(0)

    tensors = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(paths), 4)) as executor:
        futures = []
        for idx, p in enumerate(paths):
            bbox = bboxes[idx] if bboxes is not None else None
            if OPENCV_AVAILABLE:
                futures.append(executor.submit(
                    lambda path=p, box=bbox: load_and_preprocess_single_cv2(path, box, img_size)
                ))
            else:
                futures.append(executor.submit(
                    lambda path=p, box=bbox: load_and_preprocess_single_pil(path, box, img_size)
                ))
        
        for idx, f in enumerate(futures):
            try:
                tensors.append(f.result())
            except Exception:
                p = paths[idx]
                bbox = bboxes[idx] if bboxes is not None else None
                tensors.append(load_and_preprocess_single_pil(p, bbox, img_size))
                
    return torch.stack(tensors)


def build_model(ckpt_path, device):
    print(f"[load] {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("model", ckpt)
    if any(k.startswith("module.") for k in sd):
        sd = {k.replace("module.", ""): v for k, v in sd.items()}

    cfg = VimHybridConfig()
    overrides = ckpt.get("config_overrides", {}) or {}
    model_over = overrides.get("model", {})
    for k, v in model_over.items():
        if hasattr(cfg.model, k):
            try:
                setattr(cfg.model, k, v)
            except Exception:
                pass
    cfg.validate()

    model = VimHybrid(model_cfg=cfg.model).to(device)
    model.load_state_dict(sd, strict=False)
    model.eval()
    
    n = sum(p.numel() for p in model.parameters())
    print(f"[load] {n/1e6:.3f}M params")
    
    # Model Warmup (crucial for < 50ms latency validation)
    print("[load] Warming up model...")
    dummy = torch.randn(1, 3, 224, 224, device=device)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()
    with torch.inference_mode(), amp_ctx:
        for _ in range(3):
            _ = model(dummy, return_heads=True)
    print("[load] Warmup complete.")
    
    return model, cfg


def run_inference(
    paths,
    bboxes,
    model,
    cfg,
    device,
    batch_size=64,
    verbose=True,
):
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()

    t0 = time.perf_counter()
    logits_list = []
    
    for start in range(0, len(paths), batch_size):
        bp = paths[start:start + batch_size]
        bb = bboxes[start:start + batch_size] if bboxes is not None else None
        
        # Load and preprocess batch (utilizes fast OpenCV + ThreadPoolExecutor)
        x = load_and_preprocess_batch(bp, bb).to(device, non_blocking=True)
        
        with torch.inference_mode(), amp_ctx:
            out = model(x, return_heads=True)
            
        sub_logits = out["sub_logits"].float().cpu()
        logits_list.append(sub_logits)

    logits_all = torch.cat(logits_list)
    probs_all = F.softmax(logits_all, dim=-1).numpy()

    # Binary-first hierarchical domain classification
    p_mil = probs_all[:, 2:].sum(axis=-1)
    preds_sub = np.zeros(len(probs_all), dtype=int)
    for i in range(len(probs_all)):
        if p_mil[i] >= 0.5:
            preds_sub[i] = int(np.argmax(probs_all[i, 2:])) + 2
        else:
            preds_sub[i] = int(np.argmax(probs_all[i, :2]))

    dt = (time.perf_counter() - t0) * 1000

    if verbose:
        print(f"\n=== Inference Classification | {len(paths)} images in {dt:.1f}ms ===\n")

    for i, p in enumerate(paths):
        fname = os.path.basename(p)
        sub_idx = int(preds_sub[i])
        cls_str = f"{SUBCLASS_NAMES[sub_idx]:<25}"
        color = "\033[92m" if sub_idx < 2 else "\033[91m"
        prob = float(probs_all[i, sub_idx])

        if verbose:
            print(f"{color}{cls_str}\033[0m P={prob:.3f} | {fname}")

    print(f"\nProcessed {len(paths)} images in {dt:.1f}ms "
          f"({len(paths)/max(dt/1000, 0.001):.1f} img/s) | "
          f"latency_per_img={dt/len(paths):.2f}ms")


def main():
    parser = argparse.ArgumentParser(description="VimHybrid optimized inference")
    parser.add_argument("images", nargs="*")
    parser.add_argument("--csv", type=str, default=None)
    parser.add_argument("--img_dir", type=str,
                        default="./Military and Civilian Vehicles Classification/Images")
    parser.add_argument("--ckpt", type=str, default="./vimhybrid_runs/vimhybrid_best.pt")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--no_crop", action="store_true")
    parser.add_argument("--bbox", type=float, nargs=4, default=None,
                        help="Bounding box coordinates (xmin ymin xmax ymax) for single image inference")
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
                    (float(row["xmin"]), float(row["ymin"]),
                     float(row["xmax"]), float(row["ymax"]))
                    if has_bb else None
                )
        if not paths:
            print("No images found."); sys.exit(1)
        print(f"Loaded {len(paths)} images")
    else:
        paths = args.images
        if not paths:
            print("Usage: infer.py <img1> ... or --csv <file>"); sys.exit(1)
        if args.bbox:
            if len(paths) != 1:
                print("Error: --bbox can only be specified for a single input image.")
                sys.exit(1)
            bboxes = [args.bbox]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = build_model(args.ckpt, device)
    run_inference(paths, bboxes, model, cfg, device,
                  verbose=args.verbose or len(paths) <= 30)


if __name__ == "__main__":
    main()
