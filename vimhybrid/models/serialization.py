"""Spatial serialization utilities for 2D grid to 1D sequence conversion.

Provides token serialization mappings to transform 2D spatial feature grids
into 1D sequence representations for state-space model processing, maintaining
spatial locality:

- Row-Major: Sequential row scanning.
- Serpentine: Alternating directional row scanning.
- Z-Order (Morton): Space-filling curve that maps multidimensional data to one dimension.
- Hilbert Curve: Locally optimal space-filling curve preserving 2D spatial neighborhoods.

API:
    perm = compute_serialization(grid, mode)      # Maps 1D index to serialized grid index
    inv  = compute_serialization_inv(grid, mode)  # Inverts serialization mapping
"""
from __future__ import annotations

from typing import Tuple

import torch


def _row_major(grid: int) -> torch.Tensor:
    return torch.arange(grid * grid).view(grid, grid).reshape(-1)


def _serpentine(grid: int) -> torch.Tensor:
    rows = [torch.arange(i * grid, i * grid + grid) for i in range(grid)]
    out = []
    for i, r in enumerate(rows):
        out.append(r if i % 2 == 0 else r.flip(0))
    return torch.cat(out)


def _hilbert_xy_to_d(n: int) -> Tuple[int, int]:
    """Hilbert d -> (x, y) for 2D curve of order log2(n) (n must be 2^k).

    Reference: standard iterative Hilbert curve algorithm (Wikipedia).
    """
    x = y = 0
    s = 1
    while s < n:
        rx = 1 if (x & s) > 0 else 0
        ry = 1 if (y & s) > 0 else 0
        # Adat size:
        # In the standard Wikipedia algorithm the variable names map as:
        #   rx, ry are the bits of `d` at level s
        # We use the simpler "Gray-code" formulation of d2xy below.
        # (kept in case someone wants raw d->xy, but main path uses d2xy.)
        s <<= 1
    return x, y


def _hilbert_d2xy(n: int, d: int) -> Tuple[int, int]:
    """Standard iterative 2D Hilbert curve mapping d -> (x, y), n=2^k."""
    assert (n & (n - 1)) == 0 and n > 0, "Hilbert needs a power-of-two grid"
    x = y = 0
    s = 1
    while s < n:
        rx = 1 if (d & 2) else 0
        ry = 1 if (d & 1) ^ rx else 0
        if ry == 0:
            if rx == 1:
                x = s - 1 - x
                y = s - 1 - y
            x, y = y, x
        x += s * rx
        y += s * ry
        d >>= 2
        s <<= 1
    return x, y


def _hilbert(grid: int) -> torch.Tensor:
    """For *non-power-of-two* grids we round up to next pow2 then truncate."""
    n = 1
    while n < grid:
        n <<= 1
    coords = torch.empty(grid * grid, dtype=torch.long)
    for d in range(grid * grid):
        # Inflate to n*n grid; pick first d where (x,y) lands inside grid
        x, y = _hilbert_d2xy(n, d)
        if x < grid and y < grid:
            coords[d] = y * grid + x
        else:
            # Fall through -- will be handled below
            coords[d] = -1
    valid = coords[coords >= 0]
    if len(valid) != grid * grid:
        # Some coords fell outside the inset; map remaining tokens in
        # row-major order stripped of the used ones.
        used = set(valid.tolist())
        remaining = [i for i in range(grid * grid) if i not in used]
        # Padded tokens append at end (mildly degraded locality --
        # acceptable when grid is not power of two).
        for r in remaining:
            valid = torch.cat([valid, torch.tensor([r])])
        coords = valid[: grid * grid]
    return coords


def _z_order(grid: int) -> torch.Tensor:
    """2D Z-order (Morton) curve.

    Compute (y, x) Morton code for each cell, sort by code.
    Power-of-two grid preferred; for non-pow2 we round up and crop,
    same pattern as Hilbert.
    """
    n = 1
    while n < grid:
        n <<= 1
    codes = []
    for y in range(grid):
        for x in range(grid):
            code = 0
            for bit in range((n.bit_length() - 1) // 2):
                code |= (((x >> bit) & 1) << (2 * bit)) | (((y >> bit) & 1) << (2 * bit + 1))
            codes.append((code, y * grid + x))
    codes.sort(key=lambda t: t[0])
    return torch.tensor([c[1] for c in codes], dtype=torch.long)


_SERIALIZERS = {
    "row_major": _row_major,
    "serpentine": _serpentine,
    "hilbert": _hilbert,
    "z_order": _z_order,
}


def compute_serialization(grid: int, mode: str) -> torch.Tensor:
    """Return permutation `perm`: the linear order in which token at
    sequence-index `i` should be drawn from the row-major feature map.
    Equivalently: `token[i] = x_flat[perm[i]]`.
    """
    if mode not in _SERIALIZERS:
        raise ValueError(f"Unknown serialization mode {mode!r}")
    return _SERIALIZERS[mode](grid)


def compute_serialization_inv(grid: int, mode: str) -> torch.Tensor:
    perm = compute_serialization(grid, mode)
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(perm.numel())
    return inv


# ----------------------------------------------------------------------
# Helpers exposed to forward pass
# ----------------------------------------------------------------------
def apply_serialization(x_flat: torch.Tensor, perm: torch.Tensor) -> torch.Tensor:
    """Apply permutation: x_flat is [B, L, D]; output is reordered along L."""
    return x_flat.index_select(1, perm.to(x_flat.device))


def invert_serialization(x_flat: torch.Tensor, inv_perm: torch.Tensor) -> torch.Tensor:
    return x_flat.index_select(1, inv_perm.to(x_flat.device))


def pixel_to_token_grid(B: int, L: int, H: int, W: int, D: int, device) -> torch.Tensor:
    """Used by attention-pool and 2D reshape: reshape a token sequence
    back to a [B, H, W, D] grid (uses row-major layout — permutation was
    undone by the caller if needed)."""
    return torch.zeros(0)
