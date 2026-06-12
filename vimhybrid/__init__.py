"""VimHybrid: CNN-SSM hybrid for hierarchical open-set vehicle recognition.

Final architecture: CDSF (2-dir) + GeM + 2-level FPN + consistency loss +
VOS training regularization + KNN/Mahalanobis/Energy OOD scoring.
"""
from .config import VimHybridConfig, ModelConfig, DataConfig, TrainConfig, OODConfig
from .models import VimHybrid, MAMBA3_OK
from .losses import HierarchicalFocalLoss, HierarchyConsistencyLoss, MixupTransform, VirtualOutlierSynthesis
from .ood import KNNScorer, MahalanobisScorer, EnsembleOODScorer
from .calibration import (
    calibrate_threshold, predict_hierarchical, ModelEMA, compute_energy,
)

__version__ = "1.0.0"

__all__ = [
    "VimHybridConfig", "ModelConfig", "DataConfig", "TrainConfig", "OODConfig",
    "VimHybrid", "MAMBA3_OK",
    "HierarchicalFocalLoss", "HierarchyConsistencyLoss", "MixupTransform",
    "VirtualOutlierSynthesis",
    "KNNScorer", "MahalanobisScorer", "EnsembleOODScorer",
    "calibrate_threshold", "predict_hierarchical", "ModelEMA", "compute_energy",
]
