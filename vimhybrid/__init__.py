"""VimHybrid: CNN-SSM hybrid for fine-grained vehicle classification.

CNN-SSM architecture for military/civilian vehicle
classification tasks. Exposes configuration, models, and evaluation utilities.
"""
from .config import VimHybridConfig, ModelConfig, DataConfig, TrainConfig
from .models import VimHybrid
from .calibration import ModelEMA, predict_hierarchical, calibrate_threshold

__version__ = "2.0.0"

__all__ = [
    "VimHybridConfig", "ModelConfig", "DataConfig", "TrainConfig",
    "VimHybrid",
    "ModelEMA", "predict_hierarchical", "calibrate_threshold",
]
