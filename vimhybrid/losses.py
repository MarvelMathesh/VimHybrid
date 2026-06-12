"""Loss functions for VimHybrid hierarchical open-set classification.

Provides:
  1. HierarchicalFocalLoss: Joint subclass + binary focal cross-entropy.
  2. HierarchyConsistencyLoss: KL divergence for hierarchy consistency.
  3. VirtualOutlierSynthesis: VOS energy regularization for OOD detection.
  4. MixupTransform: Mixup augmentation with soft targets.

The binary decision is derived from subclass probabilities by summing
over the civilian (indices 0,1) and military (indices 2,3,4,5) subclasses.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class HierarchicalFocalLoss(nn.Module):
    """Joint hierarchical focal loss for subclass + binary classification.

    Computes:
        L = L_subclass + beta * focal_weight(binary) * L_binary

    where:
        L_subclass = -sum(y_soft_sub * log_softmax(logits))
        L_binary   = -sum(y_soft_bin * log(p_bin))
        focal_weight = (1 - p_t)^gamma   (applied only to binary term)

    The binary targets are derived from subclass soft targets by aggregation.

    Args:
        num_classes: Number of subclasses (default 6).
        gamma: Focal loss exponent for binary term (default 1.5).
        beta: Weight for the binary focal loss term (default 1.0).
        label_smoothing: Label smoothing factor (default 0.05).
    """

    def __init__(
        self,
        num_classes: int = 6,
        gamma: float = 1.5,
        beta: float = 1.0,
        label_smoothing: float = 0.05,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.gamma = gamma
        self.beta = beta
        self.label_smoothing = label_smoothing

        # Civilian subclass indices
        self._civ_idx = [0, 1]
        # Military subclass indices
        self._mil_idx = [2, 3, 4, 5]

    def forward(
        self,
        logits: torch.Tensor,
        y_soft_sub: torch.Tensor,
        y_bin_hard: torch.Tensor,
    ) -> torch.Tensor:
        """Compute hierarchical focal loss.

        Args:
            logits: [B, num_classes] raw model output.
            y_soft_sub: [B, num_classes] soft subclass targets (from mixup/smoothing).
            y_bin_hard: [B] hard binary labels (0=civilian, 1=military).

        Returns:
            Scalar loss.
        """
        probs_sub = F.softmax(logits, dim=-1)
        logprobs_sub = F.log_softmax(logits, dim=-1)

        # Aggregate subclass probs to binary
        p_civ = probs_sub[:, self._civ_idx].sum(dim=-1)
        p_mil = probs_sub[:, self._mil_idx].sum(dim=-1)
        probs_bin = torch.stack([p_civ, p_mil], dim=-1)
        probs_bin = probs_bin.clamp(min=1e-7, max=1.0 - 1e-7)
        logprobs_bin = torch.log(probs_bin)

        # Binary soft targets (from subclass soft targets)
        y_soft_bin = torch.stack([
            y_soft_sub[:, self._civ_idx].sum(dim=-1),
            y_soft_sub[:, self._mil_idx].sum(dim=-1),
        ], dim=-1)

        # Subclass cross-entropy
        loss_sub = -(y_soft_sub * logprobs_sub).sum(dim=-1)

        # Binary cross-entropy
        loss_bin = -(y_soft_bin * logprobs_bin).sum(dim=-1)

        # Focal weight on binary term
        p_t_bin = probs_bin[torch.arange(y_bin_hard.size(0)), y_bin_hard]
        focal_weight = (1.0 - p_t_bin).pow(self.gamma)

        total_loss = loss_sub + self.beta * focal_weight * loss_bin
        return total_loss.mean()

    def make_soft_targets(
        self, y_sub: torch.Tensor, device: torch.device = None,
    ) -> torch.Tensor:
        """Create smoothed one-hot subclass targets.

        Args:
            y_sub: [B] integer subclass labels.

        Returns:
            [B, num_classes] soft targets with label smoothing.
        """
        y_oh = F.one_hot(y_sub, self.num_classes).float()
        ls = self.label_smoothing
        return y_oh * (1 - ls) + ls / self.num_classes


class MixupTransform:
    """Mixup augmentation for subclass labels with hierarchical consistency.

    Applies mixup in the input space and produces corresponding soft targets.
    """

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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply mixup.

        Args:
            x: [B, C, H, W] input images.
            y_sub: [B] integer subclass labels.

        Returns:
            (x_mixed, y_soft_sub) with mixup applied.
        """
        if self.alpha <= 0:
            y_oh = F.one_hot(y_sub, self.num_classes).float()
            ls = self.label_smoothing
            y_oh = y_oh * (1 - ls) + ls / self.num_classes
            return x, y_oh

        lam = np.random.beta(self.alpha, self.alpha)
        perm = torch.randperm(x.size(0), device=x.device)
        x_m = lam * x + (1 - lam) * x[perm]

        y_oh = F.one_hot(y_sub, self.num_classes).float()
        yp = F.one_hot(y_sub[perm], self.num_classes).float()
        y_m = lam * y_oh + (1 - lam) * yp

        ls = self.label_smoothing
        y_m = y_m * (1 - ls) + ls / self.num_classes
        return x_m, y_m


class HierarchyConsistencyLoss(nn.Module):
    """Hierarchy-aware consistency loss.

    Enforces that the model's binary-level prediction (obtained by aggregating
    subclass probabilities) is consistent with a temperature-sharpened version
    of itself. This encourages the model to make confident binary decisions
    even when subclass predictions are uncertain.

    The loss is a KL divergence:
        L_consistency = KL(teacher_binary || student_binary)

    where:
        teacher_binary = softmax(aggregated_subclass_logits / T)
        student_binary = aggregated_subclass_probs (detached target)

    Args:
        temperature: Sharpening temperature for teacher (default 0.5).
    """

    def __init__(self, temperature: float = 0.5):
        super().__init__()
        self.temperature = temperature
        self._civ_idx = [0, 1]
        self._mil_idx = [2, 3, 4, 5]

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """Compute consistency loss.

        Args:
            logits: [B, num_classes] raw model output.

        Returns:
            Scalar consistency loss.
        """
        # Aggregated binary probs (student, soft)
        probs_sub = F.softmax(logits, dim=-1)
        p_civ = probs_sub[:, self._civ_idx].sum(dim=-1)
        p_mil = probs_sub[:, self._mil_idx].sum(dim=-1)
        p_bin = torch.stack([p_civ, p_mil], dim=-1)  # [B, 2]
        p_bin = p_bin.clamp(min=1e-7, max=1.0 - 1e-7)

        # Teacher: aggregate logits then sharpen with temperature
        logit_civ = logits[:, self._civ_idx].logsumexp(dim=-1)
        logit_mil = logits[:, self._mil_idx].logsumexp(dim=-1)
        teacher_logits = torch.stack([logit_civ, logit_mil], dim=-1) / self.temperature
        teacher_bin = F.softmax(teacher_logits, dim=-1)

        # KL(teacher || student)
        kl = F.kl_div(
            torch.log(p_bin), teacher_bin,
            reduction="batchmean", log_target=False,
        )
        return kl


class VirtualOutlierSynthesis(nn.Module):
    """Virtual Outlier Synthesis (VOS) for OOD detection (Du et al., ICLR 2023).

    During training, maintains a per-class feature queue and synthesizes virtual
    outliers from low-density regions of fitted class-conditional Gaussians.
    An energy regularization loss trains the model to assign low confidence
    (high energy) to these virtual outliers, shaping tighter decision boundaries.

    Args:
        num_classes: Number of classes.
        feat_dim: Feature dimension (from GeM pooling).
        queue_size: Number of features to store per class.
        start_epoch: Epoch to begin VOS regularization (queue must be full).
        sample_from: Number of virtual samples to draw per class.
        num_select: Number of low-density samples to keep per class.
        loss_weight: Weight for the energy regularization loss.
    """

    def __init__(self, num_classes: int = 6, feat_dim: int = 192,
                 queue_size: int = 1000, start_epoch: int = 20,
                 sample_from: int = 10000, num_select: int = 10,
                 loss_weight: float = 0.1):
        super().__init__()
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        self.queue_size = queue_size
        self.start_epoch = start_epoch
        self.sample_from = sample_from
        self.num_select = num_select
        self.loss_weight = loss_weight

        # Per-class feature queue (ring buffer)
        self.register_buffer(
            "data_dict", torch.zeros(num_classes, queue_size, feat_dim)
        )
        self.register_buffer(
            "number_dict", torch.zeros(num_classes, dtype=torch.long)
        )
        self.register_buffer(
            "eye_matrix", torch.eye(feat_dim) * 1e-4
        )

        # Logistic regression for ID/OOD energy separation
        self.logistic_regression = nn.Linear(1, 2)

    @torch.no_grad()
    def update_queue(self, features: torch.Tensor, labels: torch.Tensor):
        """Update per-class feature queues with new training features.

        Args:
            features: [B, feat_dim] pooled features from current batch.
            labels: [B] integer class labels.
        """
        for i in range(len(labels)):
            cls = labels[i].item()
            if cls >= self.num_classes:
                continue
            ptr = self.number_dict[cls].item()
            if ptr < self.queue_size:
                self.data_dict[cls, ptr] = features[i].detach()
                self.number_dict[cls] = ptr + 1
            else:
                # Ring buffer: shift and append
                self.data_dict[cls] = torch.cat(
                    (self.data_dict[cls][1:], features[i].detach().unsqueeze(0)), 0
                )

    def _queue_full(self) -> bool:
        return (self.number_dict >= self.queue_size).all().item()

    def compute_vos_loss(self, logits: torch.Tensor,
                         head: nn.Module, dropout: nn.Module) -> torch.Tensor:
        """Compute VOS energy regularization loss.

        Args:
            logits: [B, num_classes] model logits for current batch.
            head: Classification head (nn.Linear) to map features -> logits.
            dropout: Dropout layer applied before head.

        Returns:
            Scalar VOS loss, or 0.0 if queue is not full.
        """
        if not self._queue_full():
            return torch.tensor(0.0, device=logits.device)

        # Fit class-conditional Gaussians from feature queue
        all_centered = []
        means = []
        for c in range(self.num_classes):
            class_feats = self.data_dict[c]
            mean_c = class_feats.mean(dim=0)
            means.append(mean_c)
            all_centered.append(class_feats - mean_c)

        means = torch.stack(means)  # [C, feat_dim]
        X = torch.cat(all_centered, dim=0)  # [C*queue_size, feat_dim]
        cov = X.t() @ X / len(X) + self.eye_matrix  # shared covariance

        # Sample virtual outliers from low-density regions
        ood_samples = []
        for c in range(self.num_classes):
            dist = torch.distributions.MultivariateNormal(
                means[c], covariance_matrix=cov
            )
            samples = dist.rsample((self.sample_from,))
            log_prob = dist.log_prob(samples)
            _, topk_idx = torch.topk(-log_prob, self.num_select)
            ood_samples.append(samples[topk_idx])

        ood_samples = torch.cat(ood_samples, dim=0)  # [C*num_select, feat_dim]

        # Compute energy scores
        # ID energy: weighted logsumexp of current batch logits
        energy_id = self._weighted_logsumexp(logits)

        # OOD energy: pass virtual outlier features through head to get logits
        ood_logits = head(dropout(ood_samples))  # [N_ood, num_classes]
        energy_ood = self._weighted_logsumexp(ood_logits)

        # Binary classification: ID energy vs OOD energy
        input_for_lr = torch.cat([energy_id, energy_ood], dim=0).unsqueeze(-1)
        labels_for_lr = torch.cat([
            torch.zeros(len(energy_id), device=logits.device),
            torch.ones(len(energy_ood), device=logits.device),
        ]).long()

        lr_logits = self.logistic_regression(input_for_lr)
        vos_loss = F.cross_entropy(lr_logits, labels_for_lr)

        return self.loss_weight * vos_loss

    def _weighted_logsumexp(self, logits: torch.Tensor) -> torch.Tensor:
        """Energy score: logsumexp of logits."""
        return torch.logsumexp(logits, dim=-1)

    def get_params(self):
        """Return learnable VOS parameters for optimizer."""
        return list(self.logistic_regression.parameters())
