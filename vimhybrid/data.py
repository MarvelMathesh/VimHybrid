"""Dataset, data augmentation, and data loader configurations.

Provides:
- VimHybridDataset: Image dataset class supporting bounding-box crops.
- Custom Albumentations pipelines for training and validation.
- Stratified shuffle splitting for training, validation, calibration, and test data.
- Weighted random sampling to address class imbalance.
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFile
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

ImageFile.LOAD_TRUNCATED_IMAGES = True

import albumentations as A
from albumentations.pytorch import ToTensorV2

from .config import DataConfig, VimHybridConfig


# ---------------------------------------------------------------------------
# Bounding box utility
# ---------------------------------------------------------------------------
def clamp_bbox(
    xmin: float, ymin: float, xmax: float, ymax: float,
    W: int, H: int, pad_frac: float = 0.10,
) -> Optional[tuple]:
    """Expand and clamp a bounding box within image boundaries.

    Args:
        xmin, ymin, xmax, ymax: Raw bounding box coordinates.
        W, H: Image width and height.
        pad_frac: Fraction of box size to add as padding.

    Returns:
        (x1, y1, x2, y2) or None if the box is degenerate.
    """
    bw, bh = xmax - xmin, ymax - ymin
    pad_w = int(round(bw * pad_frac))
    pad_h = int(round(bh * pad_frac))
    x1 = max(0, int(xmin) - pad_w)
    y1 = max(0, int(ymin) - pad_h)
    x2 = min(W - 1, int(xmax) + pad_w)
    y2 = min(H - 1, int(ymax) + pad_h)
    if x2 <= x1 + 1 or y2 <= y1 + 1:
        return None
    return x1, y1, x2, y2


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class VimHybridDataset(Dataset):
    """Dataset for VimHybrid training and evaluation.

    Loads images, applies bounding-box cropping with padding, resizes to
    a slightly larger resolution (1.1428x), and applies augmentations.

    Args:
        df: DataFrame with columns [filename, class, xmin, ymin, xmax, ymax].
        img_dir: Directory containing images.
        raw_to_subclass: Mapping from raw class string to integer subclass.
        subclass_to_binary: Mapping from subclass int to binary int.
        out_size: Target crop size (before augmentation).
        transform: Albumentations transform pipeline.
        bbox_pad_frac: Bounding box padding fraction.
        return_label: If True, return (image, bin_label, sub_label).
                      If False, return (image, filename).
    """

    def __init__(
        self,
        df: pd.DataFrame,
        img_dir: str,
        raw_to_subclass: dict,
        subclass_to_binary: dict,
        out_size: int = 224,
        transform=None,
        bbox_pad_frac: float = 0.10,
        return_label: bool = True,
    ):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.raw_to_subclass = raw_to_subclass
        self.subclass_to_binary = subclass_to_binary
        self.out_size = out_size
        self.transform = transform
        self.bbox_pad_frac = bbox_pad_frac
        self.return_label = return_label

        # Pre-filter to valid indices (files that exist)
        self._valid_idx = []
        for i in range(len(self.df)):
            if os.path.exists(os.path.join(img_dir, self.df.iloc[i]["filename"])):
                self._valid_idx.append(i)

    def __len__(self) -> int:
        return len(self._valid_idx)

    def __getitem__(self, k: int):
        i = self._valid_idx[k]
        row = self.df.iloc[i]
        img = Image.open(os.path.join(self.img_dir, row["filename"])).convert("RGB")
        W, H = img.size

        # Bounding box crop
        box = clamp_bbox(
            row["xmin"], row["ymin"], row["xmax"], row["ymax"],
            W, H, pad_frac=self.bbox_pad_frac,
        )
        if box is not None:
            img_crop = img.crop(box)
        else:
            img_crop = img

        # Resize to slightly larger than target (for random/center crop in aug)
        scale = 1.1428
        new_size = int(self.out_size * scale)
        img_crop = img_crop.resize((new_size, new_size), Image.BILINEAR)
        img_arr = np.asarray(img_crop)

        if self.transform is not None:
            img_arr = self.transform(image=img_arr)["image"]

        if self.return_label:
            sub_label = self.raw_to_subclass[row["class"]]
            bin_label = self.subclass_to_binary[sub_label]
            return img_arr, bin_label, sub_label

        return img_arr, row["filename"]


# ---------------------------------------------------------------------------
# Augmentation pipelines
# ---------------------------------------------------------------------------
def build_augmentations(
    img_size: int,
    img_mean: list,
    img_std: list,
    is_train: bool = True,
) -> A.Compose:
    """Build albumentations transform pipeline.

    Args:
        img_size: Target image size.
        img_mean: Normalization mean [R, G, B].
        img_std: Normalization std [R, G, B].
        is_train: If True, apply training augmentations; else validation.

    Returns:
        Albumentations Compose pipeline.
    """
    resize = int(img_size * 1.1428)

    if is_train:
        return A.Compose([
            A.LongestMaxSize(max_size=resize),
            A.PadIfNeeded(min_height=resize, min_width=resize, border_mode=0, fill=0),
            A.RandomResizedCrop(
                size=(img_size, img_size), scale=(0.70, 1.00), ratio=(0.85, 1.15),
            ),
            A.HorizontalFlip(p=0.5),
            A.Affine(
                translate_percent=0.05, scale=(0.9, 1.1),
                rotate=(-10, 10), shear=(-5, 5), p=0.4, fill=0,
            ),
            A.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02, p=0.6,
            ),
            A.OneOf([
                A.MotionBlur(blur_limit=5),
                A.GaussianBlur(blur_limit=5),
                A.GaussNoise(std_range=(0.02, 0.10)),
            ], p=0.3),
            A.CoarseDropout(
                num_holes_range=(1, 3), hole_height_range=(8, 24),
                hole_width_range=(8, 24), p=0.25,
            ),
            A.Normalize(mean=img_mean, std=img_std),
            ToTensorV2(),
        ])
    else:
        return A.Compose([
            A.LongestMaxSize(max_size=resize),
            A.PadIfNeeded(
                min_height=resize, min_width=resize, border_mode=0, fill=0,
            ),
            A.CenterCrop(height=img_size, width=img_size),
            A.Normalize(mean=img_mean, std=img_std),
            ToTensorV2(),
        ])


# ---------------------------------------------------------------------------
# Data loading pipeline
# ---------------------------------------------------------------------------
def build_dataloaders(
    cfg: VimHybridConfig,
) -> dict:
    """Build train/val/cal/test DataLoaders with stratified splits.

    Args:
        cfg: Full VimHybrid configuration.

    Returns:
        Dictionary with keys:
            "train_loader", "val_loader", "cal_loader", "test_loader",
            "df_tr", "df_va", "df_cal", "df_te",
            "train_aug", "val_aug".
    """
    dc = cfg.data
    raw_to_sub = cfg.raw_to_subclass
    sub_to_bin = cfg.subclass_to_binary

    # Load CSVs
    train_df = pd.read_csv(dc.train_csv)
    test_df = pd.read_csv(dc.test_csv)
    train_df = train_df.drop_duplicates(subset="filename", keep="first").reset_index(drop=True)
    test_df = test_df.drop_duplicates(subset="filename", keep="first").reset_index(drop=True)

    # Add binary labels
    train_df["label"] = train_df["class"].map(raw_to_sub).map(sub_to_bin)
    test_df["label"] = test_df["class"].map(raw_to_sub).map(sub_to_bin)

    # Filter missing files
    mask_tr = train_df["filename"].apply(lambda fn: os.path.exists(os.path.join(dc.img_dir, fn)))
    mask_te = test_df["filename"].apply(lambda fn: os.path.exists(os.path.join(dc.img_dir, fn)))
    train_df = train_df[mask_tr].reset_index(drop=True)
    test_df = test_df[mask_te].reset_index(drop=True)

    # Stratified split: 85% train, 10% val, 5% calibration
    sss_temp = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=dc.random_seed)
    idx_tr, idx_temp = next(sss_temp.split(train_df.index, train_df["label"]))
    df_tr = train_df.iloc[idx_tr].reset_index(drop=True)
    df_temp = train_df.iloc[idx_temp].reset_index(drop=True)

    cal_frac = dc.cal_fraction / (dc.val_fraction + dc.cal_fraction)
    sss_val_cal = StratifiedShuffleSplit(n_splits=1, test_size=cal_frac, random_state=dc.random_seed)
    idx_val, idx_cal = next(sss_val_cal.split(df_temp.index, df_temp["label"]))
    df_va = df_temp.iloc[idx_val].reset_index(drop=True)
    df_cal = df_temp.iloc[idx_cal].reset_index(drop=True)
    df_te = test_df.reset_index(drop=True)

    # Build augmentations
    train_aug = build_augmentations(dc.img_size, dc.img_mean, dc.img_std, is_train=True)
    val_aug = build_augmentations(dc.img_size, dc.img_mean, dc.img_std, is_train=False)

    # Build datasets
    train_ds = VimHybridDataset(
        df_tr, dc.img_dir, raw_to_sub, sub_to_bin,
        out_size=dc.img_size, transform=train_aug, bbox_pad_frac=dc.bbox_pad_frac,
    )
    val_ds = VimHybridDataset(
        df_va, dc.img_dir, raw_to_sub, sub_to_bin,
        out_size=dc.img_size, transform=val_aug, bbox_pad_frac=dc.bbox_pad_frac,
    )
    cal_ds = VimHybridDataset(
        df_cal, dc.img_dir, raw_to_sub, sub_to_bin,
        out_size=dc.img_size, transform=val_aug, bbox_pad_frac=dc.bbox_pad_frac,
    )
    test_ds = VimHybridDataset(
        df_te, dc.img_dir, raw_to_sub, sub_to_bin,
        out_size=dc.img_size, transform=val_aug, bbox_pad_frac=dc.bbox_pad_frac,
        return_label=True,
    )

    # Weighted random sampler for class balance
    labels_arr = np.array([
        raw_to_sub[r] for r in train_ds.df.iloc[train_ds._valid_idx]["class"]
    ])
    class_freq = np.bincount(labels_arr, minlength=6).astype(np.float64)
    sample_w = 1.0 / np.maximum(class_freq[labels_arr], 1.0)
    sampler = WeightedRandomSampler(
        weights=torch.from_numpy(sample_w).double(),
        num_samples=len(sample_w),
        replacement=True,
    )

    bs = dc.batch_size
    nw = dc.num_workers
    pm = dc.pin_memory
    pw = nw > 0

    train_loader = DataLoader(
        train_ds, batch_size=bs, sampler=sampler,
        num_workers=nw, pin_memory=pm, persistent_workers=pw, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=bs, shuffle=False,
        num_workers=nw, pin_memory=pm, persistent_workers=pw,
    )
    cal_loader = DataLoader(
        cal_ds, batch_size=bs, shuffle=False,
        num_workers=nw, pin_memory=pm, persistent_workers=pw,
    )
    test_loader = DataLoader(
        test_ds, batch_size=bs, shuffle=False,
        num_workers=nw, pin_memory=pm, persistent_workers=pw,
    )

    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "cal_loader": cal_loader,
        "test_loader": test_loader,
        "df_tr": df_tr,
        "df_va": df_va,
        "df_cal": df_cal,
        "df_te": df_te,
        "train_aug": train_aug,
        "val_aug": val_aug,
    }
