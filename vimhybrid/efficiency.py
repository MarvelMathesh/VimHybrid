"""Efficiency metrics tracking utilities.

Provides functionality for:
- Computing resource usage parameters (VRAM, parameter counts, throughput, and FLOP estimations).
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Efficiency tracker
# ---------------------------------------------------------------------------
@dataclass
class EfficiencyTracker:
    peak_vram_mib: float = 0.0
    throughput_imgs_per_s: float = 0.0
    params_m: float = 0.0
    flops_m: float = 0.0
    notes: dict = field(default_factory=dict)

    @staticmethod
    def count_params_m(model: nn.Module) -> float:
        return sum(p.numel() for p in model.parameters()) / 1e6

    @staticmethod
    def reset_vram(device: torch.device) -> None:
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

    @staticmethod
    def peak_vram_mib(device: torch.device) -> float:
        if device.type == "cuda":
            return torch.cuda.max_memory_allocated() / (1024 ** 2)
        return 0.0

    def record_step(
        self, model: nn.Module, x: torch.Tensor, n_warm: int = 3, n_step: int = 10,
    ) -> None:
        device = x.device
        self.params_m = self.count_params_m(model)
        # Warm up
        model.eval()
        with torch.no_grad():
            for _ in range(n_warm):
                _ = model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            self.reset_vram(device)
            t0 = time.perf_counter()
            for _ in range(n_step):
                _ = model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
        self.peak_vram_mib = self.peak_vram_mib(device)
        self.throughput_imgs_per_s = (x.size(0) * n_step) / max(dt, 1e-6)

    def as_dict(self) -> dict:
        return {
            "params_m": round(self.params_m, 4),
            "peak_vram_mib": round(self.peak_vram_mib, 1),
            "throughput_imgs_per_s": round(self.throughput_imgs_per_s, 1),
            "notes": self.notes,
        }


# ---------------------------------------------------------------------------
# FLOPs estimator (manual; fvcore not always installed)
# ---------------------------------------------------------------------------
def estimate_flops(model: nn.Module, input_shape=(1, 3, 224, 224)) -> float:
    """Return FLOPs in millions. Crude but consistent for ablations.
    Counted as 2 * macs (mul+add).
    """
    total = 0
    hooks = []

    def _conv(m, inp, out):
        nonlocal total
        out_h, out_w = out.shape[-2], out.shape[-1]
        kh, kw = m.kernel_size
        total += 2 * out.numel() * (m.in_channels // m.groups) * kh * kw

    def _linear(m, inp, out):
        nonlocal total
        total += 2 * out.numel() * inp[0].numel() / out.shape[0]  # mul per token

    for mod in model.modules():
        if isinstance(mod, nn.Conv2d):
            hooks.append(mod.register_forward_hook(_conv))
        elif isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_hook(_linear))
    try:
        with torch.no_grad():
            dummy = torch.zeros(input_shape, device=next(model.parameters()).device)
            _ = model(dummy)
    finally:
        for h in hooks:
            h.remove()
    return total / 1e6



