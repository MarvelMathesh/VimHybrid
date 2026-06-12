"""Out-of-Distribution detection scorers: KNN and Mahalanobis distance.

Provides two non-parametric OOD scoring methods that operate on the
pooled feature space of VimHybrid:

1. KNNScorer: k-nearest neighbor distance in L2-normalized feature space.
   Based on Sun et al., ICML 2022 ("Out-of-Distribution Detection with
   Deep Nearest Neighbors").

2. MahalanobisScorer: Mahalanobis distance using class-conditional Gaussian
   estimates. Based on Lee et al., NeurIPS 2018 ("A Simple Unified Framework
   for Detecting Out-of-Distribution Samples and Adversarial Attacks").

Both scorers support threshold calibration on a held-out calibration set
and can be ensembled via weighted averaging.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


class KNNScorer:
    """K-Nearest Neighbor OOD scorer.

    Computes the distance to the k-th nearest training sample in
    L2-normalized feature space using fast matrix multiplication.
    Higher distance indicates OOD.

    Args:
        k: Number of neighbors (default 5).
    """

    def __init__(self, k: int = 5):
        self.k = k
        self._train_norm: Optional[np.ndarray] = None  # [N, D] L2-normalized
        self._threshold: Optional[float] = None

    def fit(self, train_features: np.ndarray) -> "KNNScorer":
        """Store L2-normalized training features for fast scoring.

        Args:
            train_features: [N, D] raw (unnormalized) training features.

        Returns:
            self
        """
        self._train_norm = self._l2_normalize(train_features).astype(np.float32)
        return self

    def score(self, query_features: np.ndarray) -> np.ndarray:
        """Compute KNN distance via matrix multiply.

        For L2-normalized vectors: ||q - t||^2 = 2 - 2*q.t
        This is O(M*N*D) but uses BLAS gemm which is very fast.

        Args:
            query_features: [M, D] raw (unnormalized) query features.

        Returns:
            [M] distances to k-th nearest neighbor.
        """
        assert self._train_norm is not None, "Must call fit() before score()"
        q = self._l2_normalize(query_features).astype(np.float32)
        # Cosine similarity -> L2 distance for unit vectors
        sims = q @ self._train_norm.T  # [M, N]
        dists_sq = np.maximum(2.0 - 2.0 * sims, 0.0)
        # Partial sort to find k-th smallest distance
        idx = min(self.k, dists_sq.shape[1])
        dists_k = np.partition(dists_sq, idx - 1, axis=1)[:, idx - 1]
        return np.sqrt(dists_k)

    def calibrate(
        self, cal_features: np.ndarray, percentile: float = 95.0,
    ) -> float:
        """Calibrate the OOD rejection threshold on a calibration set.

        Args:
            cal_features: [C, D] calibration (in-distribution) features.
            percentile: Percentile of calibration distances to use as
                threshold (default 95.0 = 95% TPR on ID data).

        Returns:
            Calibrated threshold tau_knn.
        """
        distances = self.score(cal_features)
        self._threshold = float(np.percentile(distances, percentile))
        return self._threshold

    @property
    def threshold(self) -> Optional[float]:
        return self._threshold

    @threshold.setter
    def threshold(self, value: float):
        self._threshold = value

    def predict(self, query_features: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Predict OOD status for query samples.

        Returns:
            (is_ood, distances): boolean mask and raw distances.
        """
        assert self._threshold is not None, "Must calibrate threshold first"
        distances = self.score(query_features)
        is_ood = distances > self._threshold
        return is_ood, distances

    @staticmethod
    def _l2_normalize(x: np.ndarray, eps: float = 1e-9) -> np.ndarray:
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        return x / np.maximum(norms, eps)


class MahalanobisScorer:
    """Mahalanobis distance OOD scorer with class-conditional Gaussians.

    Fits a Gaussian distribution per class in the feature space and computes
    the minimum Mahalanobis distance across classes as the OOD score.

    Lower distance indicates the sample is closer to some known class.
    For OOD detection, we use **negative** distance as the score so that
    higher = more likely OOD (consistent with KNNScorer).

    Args:
        num_classes: Number of in-distribution classes.
    """

    def __init__(self, num_classes: int = 6):
        self.num_classes = num_classes
        self._class_means: Optional[np.ndarray] = None  # [C, D]
        self._precision: Optional[np.ndarray] = None    # [D, D]
        self._threshold: Optional[float] = None

    def fit(
        self, train_features: np.ndarray, train_labels: np.ndarray,
    ) -> "MahalanobisScorer":
        """Fit class-conditional Gaussians.

        Uses a shared (tied) covariance matrix estimated from all classes.

        Args:
            train_features: [N, D] training features.
            train_labels: [N] integer class labels.

        Returns:
            self
        """
        D = train_features.shape[1]
        self._class_means = np.zeros((self.num_classes, D), dtype=np.float64)

        # Compute per-class means
        for c in range(self.num_classes):
            mask = train_labels == c
            if mask.sum() > 0:
                self._class_means[c] = train_features[mask].mean(axis=0)

        # Compute tied covariance with regularization
        cov = np.zeros((D, D), dtype=np.float64)
        for c in range(self.num_classes):
            mask = train_labels == c
            if mask.sum() > 1:
                diff = train_features[mask] - self._class_means[c]
                cov += diff.T @ diff
        cov /= max(train_features.shape[0] - self.num_classes, 1)

        # Regularize for numerical stability
        cov += np.eye(D) * 1e-4

        self._precision = np.linalg.inv(cov)
        return self

    def score(self, query_features: np.ndarray) -> np.ndarray:
        """Compute minimum Mahalanobis distance across classes.

        Args:
            query_features: [M, D] query features.

        Returns:
            [M] minimum Mahalanobis distance (lower = more ID).
        """
        assert self._class_means is not None, "Must call fit() before score()"
        M = query_features.shape[0]
        min_dists = np.full(M, np.inf)

        for c in range(self.num_classes):
            diff = query_features - self._class_means[c]  # [M, D]
            # Mahalanobis: sqrt((x-mu)^T Sigma^{-1} (x-mu))
            dists = np.sqrt(
                np.maximum(
                    np.einsum("ij,jk,ik->i", diff, self._precision, diff),
                    0.0,
                )
            )
            min_dists = np.minimum(min_dists, dists)

        return min_dists

    def calibrate(
        self, cal_features: np.ndarray, percentile: float = 95.0,
    ) -> float:
        """Calibrate threshold on calibration set.

        Args:
            cal_features: [C, D] calibration features.
            percentile: Percentile for threshold (default 95%).

        Returns:
            Calibrated threshold tau_maha.
        """
        distances = self.score(cal_features)
        self._threshold = float(np.percentile(distances, percentile))
        return self._threshold

    @property
    def threshold(self) -> Optional[float]:
        return self._threshold

    @threshold.setter
    def threshold(self, value: float):
        self._threshold = value

    def predict(self, query_features: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Predict OOD status for query samples.

        Returns:
            (is_ood, distances): boolean mask and raw distances.
        """
        assert self._threshold is not None, "Must calibrate threshold first"
        distances = self.score(query_features)
        is_ood = distances > self._threshold
        return is_ood, distances


class EnsembleOODScorer:
    """Ensemble of KNN and Mahalanobis OOD scorers.

    Combines scores via weighted sum after min-max normalization:
        score = w_knn * normalize(knn_dist) + w_maha * normalize(maha_dist)

    Args:
        knn_scorer: Fitted KNNScorer.
        maha_scorer: Fitted MahalanobisScorer (or None).
        knn_weight: Weight for KNN score.
        maha_weight: Weight for Mahalanobis score.
    """

    def __init__(
        self,
        knn_scorer: KNNScorer,
        maha_scorer: Optional[MahalanobisScorer] = None,
        knn_weight: float = 0.5,
        maha_weight: float = 0.5,
    ):
        self.knn = knn_scorer
        self.maha = maha_scorer
        self.knn_w = knn_weight
        self.maha_w = maha_weight
        self._threshold: Optional[float] = None

        # Normalization stats (set during calibrate)
        self._knn_min = 0.0
        self._knn_max = 1.0
        self._maha_min = 0.0
        self._maha_max = 1.0

    def calibrate(
        self,
        cal_features: np.ndarray,
        knn_percentile: float = 95.0,
    ) -> float:
        """Calibrate individual scorers and ensemble threshold.

        Args:
            cal_features: [C, D] calibration features.
            knn_percentile: Percentile for KNN threshold.

        Returns:
            Calibrated ensemble threshold.
        """
        # Calibrate individual scorers
        knn_dists = self.knn.score(cal_features)
        self.knn.threshold = float(np.percentile(knn_dists, knn_percentile))

        # Compute normalization stats from calibration set
        self._knn_min = float(knn_dists.min())
        self._knn_max = float(knn_dists.max()) + 1e-9

        if self.maha is not None:
            maha_dists = self.maha.score(cal_features)
            self.maha.threshold = float(np.percentile(maha_dists, knn_percentile))
            self._maha_min = float(maha_dists.min())
            self._maha_max = float(maha_dists.max()) + 1e-9

        # Compute ensemble scores on calibration set
        ens_scores = self._compute_ensemble(cal_features)
        self._threshold = float(np.percentile(ens_scores, knn_percentile))
        return self._threshold

    def _normalize(self, x: float, mn: float, mx: float) -> float:
        return (x - mn) / max(mx - mn, 1e-9)

    def _compute_ensemble(self, features: np.ndarray) -> np.ndarray:
        knn_dists = self.knn.score(features)
        knn_norm = (knn_dists - self._knn_min) / max(self._knn_max - self._knn_min, 1e-9)

        if self.maha is not None:
            maha_dists = self.maha.score(features)
            maha_norm = (maha_dists - self._maha_min) / max(self._maha_max - self._maha_min, 1e-9)
            return self.knn_w * knn_norm + self.maha_w * maha_norm
        return knn_norm

    def score(self, features: np.ndarray) -> np.ndarray:
        """Compute ensemble OOD score.

        Returns:
            [M] ensemble scores (higher = more likely OOD).
        """
        return self._compute_ensemble(features)

    def predict(self, features: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Predict OOD status.

        Returns:
            (is_ood, scores): boolean mask and raw ensemble scores.
        """
        assert self._threshold is not None, "Must calibrate first"
        scores = self.score(features)
        is_ood = scores > self._threshold
        return is_ood, scores

    @property
    def threshold(self) -> Optional[float]:
        return self._threshold

    @threshold.setter
    def threshold(self, value: float):
        self._threshold = value
