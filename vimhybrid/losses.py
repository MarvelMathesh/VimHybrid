"""Loss function formulations for VimHybrid.

Provides:
- HierarchicalFocalLoss: Subclass and auxiliary binary cross-entropy or focal loss components.
- MixupTransform: Data mixup transform for regularizing model training.
- ClassBalancedLossWeights: Effective-number based weighting for loss scaling.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class HierarchicalFocalLoss(nn.Module):
    """L = L_subclass + beta * focal_weight(binary) * L_binary
       + cls_weight * consistency_kl + aux_weight * aux_binary_ce

    Args:
        num_classes: number of subclasses (default 6).
        gamma: focal exponent on binary loss (default 1.0).
        beta: weight on focal-weighted binary term (default 1.0).
        binary_focal_gamma: separate γ if `focal_gamma=0` (default 1.0).
        consistency_weight: KL(teacher||student) over binary probability
            (default 0.0).
        binary_aux_weight: weight on auxiliary binary CE applied to the
            subclass logits' binary aggregation (default 0.5).
        label_smoothing: subclass target smoothing.
    """

    def __init__(
        self,
        num_classes: int = 6,
        num_binary: int = 2,
        focal_gamma: float = 0.0,
        beta: float = 1.0,
        binary_focal_gamma: float = 1.0,
        consistency_weight: float = 0.0,
        binary_aux_weight: float = 0.5,
        label_smoothing: float = 0.05,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_binary = num_binary
        self.focal_gamma = focal_gamma
        self.binary_focal_gamma = binary_focal_gamma
        self.beta = beta
        self.consistency_weight = consistency_weight
        self.binary_aux_weight = binary_aux_weight
        self.label_smoothing = label_smoothing
        self._civ_idx = [0, 1]
        self._mil_idx = [2, 3, 4, 5]

    def forward(
        self,
        sub_logits: torch.Tensor,
        bin_logits: torch.Tensor,
        y_soft_sub: torch.Tensor,
        y_bin_hard: torch.Tensor,
    ) -> torch.Tensor:
        """All losses in one tensor; the subclass CE is the dominant term."""
        log_probs_sub = F.log_softmax(sub_logits, dim=-1)
        loss_sub = -(y_soft_sub * log_probs_sub).sum(dim=-1).mean()

        probs_sub = F.softmax(sub_logits, dim=-1)
        p_civ = probs_sub[:, self._civ_idx].sum(dim=-1)
        p_mil = probs_sub[:, self._mil_idx].sum(dim=-1)
        p_bin = torch.stack([p_civ, p_mil], dim=-1).clamp(1e-7, 1 - 1e-7)
        log_p_bin = torch.log(p_bin)
        y_soft_bin = torch.stack([
            y_soft_sub[:, self._civ_idx].sum(dim=-1),
            y_soft_sub[:, self._mil_idx].sum(dim=-1),
        ], dim=-1)

        # auxiliary binary CE on `bin_logits` (separate head)
        aux_loss = F.cross_entropy(bin_logits, y_bin_hard)

        # binary CE from aggregated subclass probabilities
        bin_sub_loss = -(y_soft_bin * log_p_bin).sum(dim=-1)
        if self.binary_focal_gamma > 0:
            p_t = p_bin[torch.arange(y_bin_hard.size(0)), y_bin_hard]
            focal_w = (1 - p_t).pow(self.binary_focal_gamma)
            bin_sub_loss = focal_w * bin_sub_loss
        bin_sub_loss = bin_sub_loss.mean()

        # consistency KL: teacher = sharpened aggregator, student = soft aggregator
        cons = sub_logits.new_tensor(0.0)
        if self.consistency_weight > 0:
            logit_civ = sub_logits[:, self._civ_idx].logsumexp(dim=-1)
            logit_mil = sub_logits[:, self._mil_idx].logsumexp(dim=-1)
            t_logits = torch.stack([logit_civ, logit_mil], dim=-1) / 0.5
            teacher = F.softmax(t_logits, dim=-1)
            cons = F.kl_div(log_p_bin, teacher, reduction="batchmean")

        total = (
            loss_sub
            + self.beta * bin_sub_loss
            + self.binary_aux_weight * aux_loss
            + self.consistency_weight * cons
        )
        return total

    def make_soft_targets(
        self, y_sub: torch.Tensor, device: torch.device = None,
    ) -> torch.Tensor:
        y_oh = F.one_hot(y_sub, self.num_classes).float()
        ls = self.label_smoothing
        return y_oh * (1 - ls) + ls / self.num_classes


class MixupTransform:
    """α-mixup on the input + soft subclass targets + hierarchical binary."""

    def __init__(
        self,
        alpha: float = 0.2,
        num_classes: int = 6,
        label_smoothing: float = 0.05,
    ):
        self.alpha = alpha
        self.num_classes = num_classes
        self.label_smoothing = label_smoothing

    def __call__(
        self, x: torch.Tensor, y_sub: torch.Tensor,
    ):
        if self.alpha <= 0:
            y_oh = F.one_hot(y_sub, self.num_classes).float()
            ls = self.label_smoothing
            return x, y_oh * (1 - ls) + ls / self.num_classes
        lam = np.random.beta(self.alpha, self.alpha)
        perm = torch.randperm(x.size(0), device=x.device)
        x_m = lam * x + (1 - lam) * x[perm]
        y_oh = F.one_hot(y_sub, self.num_classes).float()
        yp = F.one_hot(y_sub[perm], self.num_classes).float()
        y_m = lam * y_oh + (1 - lam) * yp
        ls = self.label_smoothing
        return x_m, y_m * (1 - ls) + ls / self.num_classes


class ClassBalancedLossWeights:
    """Effective-number class-balanced weights (Cui et al., 2019)."""

    def __init__(self, class_counts: np.ndarray, beta: float = 0.999):
        self.beta = beta
        eff = 1.0 - np.power(self.beta, class_counts.astype(np.float64))
        w = (1.0 - self.beta) / eff
        w = w / w.sum() * len(class_counts)
        self.weights = torch.from_numpy(w.astype(np.float32))

    def get(self, device):
        return self.weights.to(device)
