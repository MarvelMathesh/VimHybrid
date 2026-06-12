"""VimHybrid configuration.

Centralized hyperparameters for the final best-performing architecture:
  - Cross-Directional SSM Fusion (2-directional gated scan)
  - GeM pooling (learnable p=3.0)
  - 2-level FPN skip (stage1 -> SSM stage)
  - Hierarchy consistency loss (weight=0.1)
  - KNN + Mahalanobis OOD scoring
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class ModelConfig:
    """Architecture hyperparameters."""

    num_classes: int = 6
    dim: int = 192
    d_state: int = 32
    expand: int = 2
    headdim: int = 32
    drop_path: float = 0.10
    use_mamba3: bool = True
    num_scan_directions: int = 2

    # GeM pooling
    gem_p: float = 3.0

    # Hierarchy consistency loss
    consistency_weight: float = 0.1

    # Virtual Outlier Synthesis (VOS)
    use_vos: bool = True
    vos_queue_size: int = 1000
    vos_start_epoch: int = 20
    vos_sample_from: int = 10000
    vos_num_select: int = 10
    vos_loss_weight: float = 0.1

    # Focal loss
    focal_gamma: float = 1.5
    focal_beta: float = 1.0
    label_smoothing: float = 0.05
    mixup_alpha: float = 0.2
    mixup_p: float = 0.2

    @property
    def num_binary_classes(self) -> int:
        return 2


@dataclass
class DataConfig:
    """Dataset and augmentation configuration."""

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

    batch_size: int = 64
    num_workers: int = 2
    pin_memory: bool = True

    bbox_pad_frac: float = 0.10


@dataclass
class TrainConfig:
    """Training loop configuration."""

    epochs: int = 40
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


@dataclass
class OODConfig:
    """Out-of-distribution detection configuration."""

    knn_k: int = 5
    knn_percentile: float = 95.0
    mahalanobis_weight: float = 0.5
    knn_weight: float = 0.5


@dataclass
class VimHybridConfig:
    """Top-level configuration aggregating all sub-configs."""

    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    ood: OODConfig = field(default_factory=OODConfig)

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
