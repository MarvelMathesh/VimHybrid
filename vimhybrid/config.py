"""VimHybrid configuration.

This configuration specifies architectural, data, and training hyperparameters
for the model. All configurable settings are exposed as fields on the
dataclasses to facilitate model customization.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Literal, Optional


# ---------------------------------------------------------------------------
# Architectural Hyperparameters
# ---------------------------------------------------------------------------
SerialMode = Literal["row_major", "serpentine", "z_order", "hilbert"]
PoolMode = Literal["gem", "mean", "max", "attention", "cls_gem"]
BackboneKind = Literal["mbconv", "convnext_tiny", "inverted_residual_v2"]
HeadKind = Literal["two_head_shared_backbone", "single_6class"]


@dataclass
class ModelConfig:
    """Configuration class for the model architecture.

    `_validate()` enforces Mamba-3 architectural constraints and grid-shape consistency.
    """

    # Output
    num_classes: int = 6
    num_binary_classes: int = 2

    # --- A. Stem ---
    stem_strides: tuple = (2, 2)
    stem_channels: tuple = (32, 64)  # matches len(stem_strides)
    stem_kernel: int = 3

    # --- B. Backbone ---
    backbone: BackboneKind = "mbconv"
    stage1_blocks: int = 2
    stage2_blocks: int = 2
    stage1_dims: tuple = (112,)     # was 128
    stage2_dims: tuple = (160,)     # Stage 2 feature channels
    use_se: bool = True
    se_reduction: int = 4
    expand_ratio: int = 4
    final_grid: int = 14  # H x W = final_grid x final_grid tokens

    # --- C. Serialization ---
    serialization: SerialMode = "row_major"
    num_scan_directions: int = 2  # 2 or 4

    # --- D. SSM ---
    ssm_backend: str = "mamba3_siso"  # locked to SISO only
    num_ssm_blocks: int = 3
    dim: int = 192
    d_state: int = 32
    head_dim: int = 32
    expand: int = 2
    rope_fraction: float = 0.5  # must be 0.5 or 1.0
    use_gate: bool = True
    gate_init: Literal["zeros", "uniform"] = "zeros"
    gate_warmup_epochs: int = 0  # 0 = always on

    # Local window attention pre-SSM
    pre_ssm_window_attn: bool = False
    pre_ssm_window: int = 3  # 3 or 5

    # --- E. Neck / FPN ---
    fpn: bool = True

    # --- F. Positional encoding ---
    use_learned_pe: bool = True

    # --- G. Pooling ---
    pool: PoolMode = "gem"
    gem_p_init: float = 3.0
    gem_p_learnable: bool = True

    # --- H. Heads ---
    head: HeadKind = "two_head_shared_backbone"
    binary_hidden: int = 0  # 0 = direct linear
    subclass_hidden: int = 0  # 0 = direct linear

    # --- I. Normalisation & regularisation ---
    drop_path: float = 0.10
    dropout: float = 0.20
    norm_kind: Literal["pre_ln", "post_ln", "sandwich_ln"] = "pre_ln"
    use_outproj_norm: bool = True  # Mamba3 is_outproj_norm

    # --- K. Loss ---
    focal_gamma: float = 0.0  # 0 = plain CE+LS; 1.5 = focal
    binary_focal_gamma: float = 1.0
    binary_aux_weight: float = 0.5  # weight on auxiliary binary CE when single 6-class head
    consistency_weight: float = 0.0  # KL binary teacher-student
    label_smoothing: float = 0.05
    mixup_alpha: float = 0.2
    mixup_p: float = 0.2

    # --- L. Sampling / training ---
    sampler: Literal["weighted_random", "balanced_loss"] = "weighted_random"
    cls_loss_beta: float = 0.999  # effective-number weighting if balanced_loss

    # --- M. Augmentations ---
    augmentation: Literal["default", "rand_augment", "default_with_cutmix"] = "default"
    cutmix_p: float = 0.0
    randaug_n: int = 2
    randaug_m: int = 7

    # ----------------------------------------------------------------------
    # Validation
    # ----------------------------------------------------------------------
    def _validate(self) -> None:
        if self.ssm_backend != "mamba3_siso":
            raise ValueError(
                f"ssm_backend={self.ssm_backend!r} unsupported; only 'mamba3_siso' is supported"
            )
        if self.rope_fraction not in (0.5, 1.0):
            raise ValueError(
                f"rope_fraction={self.rope_fraction} not in (0.5, 1.0)"
            )
        if (self.dim * self.expand) % self.head_dim != 0:
            raise ValueError(
                f"Mamba3 constraint: (dim * expand) % head_dim == 0; "
                f"got ({self.dim}*{self.expand}) % {self.head_dim} = "
                f"{(self.dim * self.expand) % self.head_dim}"
            )
        if self.num_scan_directions not in (2, 4):
            raise ValueError(f"num_scan_directions={self.num_scan_directions}; must be 2 or 4")
        if self.num_ssm_blocks < 1:
            raise ValueError("num_ssm_blocks must be >= 1")
        if self.final_grid < 4:
            raise ValueError("final_grid must be >= 4")
        if self.gem_p_init <= 0:
            raise ValueError("gem_p_init must be > 0")
        if self.head not in ("two_head_shared_backbone", "single_6class"):
            raise ValueError(f"Unknown head: {self.head}")
        if self.backbone not in ("mbconv", "convnext_tiny", "inverted_residual_v2"):
            raise ValueError(f"Unknown backbone: {self.backbone}")
        total_tokens = self.final_grid * self.final_grid
        if total_tokens > 4096:
            raise ValueError(
                f"final_grid={self.final_grid} → {total_tokens} tokens exceeds 4096 cap"
            )

    def token_count(self) -> int:
        return self.final_grid * self.final_grid


# ---------------------------------------------------------------------------
# Data config (kept identical to prior baseline for fair comparison)
# ---------------------------------------------------------------------------
@dataclass
class DataConfig:
    data_root: str = "./Military and Civilian Vehicles Classification"
    img_dir: str = "./Military and Civilian Vehicles Classification/Images"
    train_csv: str = "./Military and Civilian Vehicles Classification/Labels/CSV Format/train_labels.csv"
    test_csv: str = "./Military and Civilian Vehicles Classification/Labels/CSV Format/test_labels.csv"

    img_size: int = 224
    img_mean: List[float] = field(default_factory=lambda: [0.485, 0.456, 0.406])
    img_std: List[float] = field(default_factory=lambda: [0.229, 0.224, 0.225])

    val_fraction: float = 0.10
    cal_fraction: float = 0.05
    random_seed: int = 42

    batch_size: int = 32  # Batch size for training
    eval_batch_size: int = 64
    num_workers: int = 2
    pin_memory: bool = True

    bbox_pad_frac: float = 0.10


# ---------------------------------------------------------------------------
# Training config
# ---------------------------------------------------------------------------
@dataclass
class TrainConfig:
    epochs: int = 40
    screen_epochs: int = 5  # for ablations
    full_epochs: int = 40
    warmup_epochs: int = 5
    lr_peak: float = 3e-4
    lr_min: float = 1e-6
    weight_decay: float = 0.05
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    patience: int = 8

    work_dir: str = "./vimhybrid_runs"
    best_ckpt: str = "./vimhybrid_runs/vimhybrid_best.pt"
    last_ckpt: str = "./vimhybrid_runs/vimhybrid_last.pt"

    use_bf16: bool = True

    # Screening vs confirmation
    screen_work_subdir: str = "screens"
    confirm_work_subdir: str = "confirm"


# ---------------------------------------------------------------------------
# Top-level aggregator (configurable end-to-end)
# ---------------------------------------------------------------------------
@dataclass
class VimHybridConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    subclass_names: List[str] = field(default_factory=lambda: [
        "civilian car", "civilian aircraft",
        "military truck", "military tank",
        "military aircraft", "military helicopter",
    ])
    binary_names: List[str] = field(default_factory=lambda: ["civilian", "military"])
    raw_to_subclass: dict = field(default_factory=lambda: {
        "civilian car": 0,
        "civilian aircraft": 1,
        "military truck": 2,
        "military tank": 3,
        "military aircraft": 4,
        "military helicopter": 5,
    })
    subclass_to_binary: dict = field(default_factory=lambda: {
        0: 0, 1: 0,
        2: 1, 3: 1, 4: 1, 5: 1,
    })

    def validate(self) -> None:
        self.model._validate()

    def token_count(self) -> int:
        return self.model.token_count()
