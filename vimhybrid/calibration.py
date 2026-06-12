"""Threshold calibration and prediction utilities.

Provides functions for:
  - Calibrating the binary classification decision boundary (theta).
  - Hierarchical prediction: binary gate -> subclass argmax.
  - ModelEMA for exponential moving average of model weights.
"""
from __future__ import annotations

import copy
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score


def calibrate_threshold(
    y_true_bin: np.ndarray,
    p_mil: np.ndarray,
    search_range: Tuple[float, float] = (0.1, 0.9),
    step: float = 0.01,
) -> Tuple[float, float]:
    """Calibrate the binary classification threshold theta.

    Searches over theta values to maximize macro F1 score on the binary task.

    Args:
        y_true_bin: [N] ground truth binary labels (0=civilian, 1=military).
        p_mil: [N] predicted probability of military class.
        search_range: (min_theta, max_theta) search bounds.
        step: Search step size.

    Returns:
        (best_theta, best_f1): Optimal threshold and corresponding F1 score.
    """
    best_theta = 0.5
    best_f1 = -1.0
    for theta in np.arange(search_range[0], search_range[1], step):
        preds = (p_mil >= theta).astype(int)
        score = f1_score(y_true_bin, preds, average="macro")
        if score > best_f1:
            best_f1 = score
            best_theta = theta
    return best_theta, best_f1


def predict_hierarchical(
    probs_sub: np.ndarray,
    theta: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Hierarchical prediction: binary gate then subclass argmax.

    For each sample:
      1. Compute p_military = sum(probs_sub[:, 2:6])
      2. If p_military >= theta -> predict military, subclass = argmax(probs[2:6]) + 2
      3. Else -> predict civilian, subclass = argmax(probs[0:2])

    Args:
        probs_sub: [N, 6] subclass probability matrix.
        theta: Binary decision threshold.

    Returns:
        (preds_bin, preds_sub): [N] binary and [N] subclass predictions.
    """
    p_mil = probs_sub[:, 2:].sum(axis=-1)
    preds_bin = (p_mil >= theta).astype(int)
    preds_sub = np.zeros(len(probs_sub), dtype=int)
    for i in range(len(probs_sub)):
        if preds_bin[i] == 1:
            preds_sub[i] = int(np.argmax(probs_sub[i, 2:])) + 2
        else:
            preds_sub[i] = int(np.argmax(probs_sub[i, :2]))
    return preds_bin, preds_sub


class ModelEMA:
    """Exponential Moving Average of model parameters.

    Maintains a shadow copy of the model with parameters updated as:
        ema_param = decay * ema_param + (1 - decay) * model_param

    Buffers (e.g., BatchNorm running stats) are copied directly.

    Args:
        model: The model to track.
        decay: EMA decay rate (default 0.999).
    """

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        d = self.decay
        for ema_p, model_p in zip(self.module.parameters(), model.parameters()):
            ema_p.mul_(d).add_(model_p.detach(), alpha=1 - d)
        for ema_b, model_b in zip(self.module.buffers(), model.buffers()):
            ema_b.copy_(model_b)


def compute_energy(logits: torch.Tensor, T: float = 1.0) -> torch.Tensor:
    """Compute free energy score for OOD detection.

    E(x) = -T * logsumexp(logits / T)

    Lower energy indicates higher confidence (in-distribution).

    Args:
        logits: [B, C] raw model output.
        T: Temperature parameter.

    Returns:
        [B] energy scores.
    """
    return -T * torch.logsumexp(logits / T, dim=-1)
