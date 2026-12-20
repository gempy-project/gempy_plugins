"""Cell declustering (owner: A4).

Contract: ``cell_declustering_weights`` returns weights ``(n,)`` that sum to 1
(each sample weighted by the inverse count of samples in its cell, averaged over
``n_offsets`` grid origins). The cell size is a required user input (no default);
``declustering_curve`` helps choose it.

Choosing the cell size is the caller's decision and should be recorded with the
result. A common basis is the nominal spacing of the sparse (regular) part of the
drilling: cells much smaller than the spacing leave the weights equal, cells larger
than the deposit merge everything into one cell. ``declustering_curve`` shows the
declustered mean against candidate sizes; with preferential drilling in high grade,
the size giving the minimum mean is one usual choice. Use ``np.inf`` on an axis to
decluster in fewer dimensions (``(50., 50., np.inf)`` treats every sample in a
50 m x 50 m column as clustered, e.g. for composites down vertical holes).
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np


def cell_declustering_weights(xyz: np.ndarray, cell_size, *, n_offsets: int = 1,
                              seed: Optional[int] = None) -> np.ndarray:
    """``cell_size``: scalar or ``(3,)`` in m (required). ``n_offsets`` random origin shifts.

    Origin 0 is the minimum corner of the samples; origins ``1..n_offsets-1`` are shifted
    by a uniform random fraction of a cell per axis drawn from
    ``np.random.default_rng(seed)``. ``seed`` is required when ``n_offsets > 1``. For each
    origin, sample ``i`` in a cell holding ``n_c`` samples, among ``L`` occupied cells,
    gets ``1 / (L n_c)``; the weights are averaged over origins and sum to 1.
    """
    xyz = _as_points(xyz)
    size = _cell_size(cell_size)
    n_offsets = int(n_offsets)
    if n_offsets < 1:
        raise ValueError("n_offsets must be at least 1")
    if n_offsets > 1 and seed is None:
        raise ValueError("seed is required when n_offsets > 1 (random origin shifts must be reproducible)")
    n = len(xyz)
    if n == 0:
        return np.zeros(0)
    rng = np.random.default_rng(seed) if n_offsets > 1 else None
    finite = np.isfinite(size)
    origin = xyz.min(axis=0)
    weights = np.zeros(n)
    for k in range(n_offsets):
        shift = np.zeros(3) if k == 0 else rng.uniform(0., 1., 3)
        index = np.zeros((n, 3), dtype=np.int64)
        index[:, finite] = np.floor((xyz[:, finite] - origin[finite]) / size[finite] + shift[finite]).astype(np.int64)
        _, cell, counts = np.unique(index, axis=0, return_inverse=True, return_counts=True)
        cell = cell.reshape(-1)
        weights += 1. / (len(counts) * counts[cell])
    weights /= weights.sum()
    return weights


def declustered_mean(values: np.ndarray, weights: np.ndarray) -> float:
    """Weighted mean ignoring NaN values (weights renormalised)."""
    values = np.asarray(values, dtype=float).reshape(-1)
    weights = np.asarray(weights, dtype=float).reshape(-1)
    if values.shape != weights.shape:
        raise ValueError(f"values ({values.size}) and weights ({weights.size}) must have the same length")
    if np.any(weights < 0) or not np.all(np.isfinite(weights)):
        raise ValueError("weights must be finite and non-negative")
    keep = np.isfinite(values)
    total = weights[keep].sum()
    if total <= 0:
        return float('nan')
    return float(np.sum(weights[keep] * values[keep]) / total)


def declustering_curve(xyz: np.ndarray, values: np.ndarray, cell_sizes: Sequence[float], *,
                       n_offsets: int = 1, seed: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Declustered mean per candidate cell size: ``(cell_sizes, means)``.

    Each entry of ``cell_sizes`` is a scalar or a ``(3,)`` size; every size uses the
    same ``seed``, so the curve reflects the size and not a change of random origins.
    """
    sizes = [np.asarray(s, dtype=float) for s in cell_sizes]
    if not sizes:
        raise ValueError("cell_sizes must hold at least one candidate size")
    means = np.array([declustered_mean(values, cell_declustering_weights(xyz, s, n_offsets=n_offsets, seed=seed))
                      for s in sizes])
    return np.asarray(sizes), means


def _as_points(xyz) -> np.ndarray:
    xyz = np.asarray(xyz, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"xyz must have shape (n, 3), got {xyz.shape}")
    if not np.all(np.isfinite(xyz)):
        raise ValueError("xyz must be finite")
    return xyz


def _cell_size(cell_size) -> np.ndarray:
    size = np.broadcast_to(np.asarray(cell_size, dtype=float), (3,)).copy()
    if np.any(np.isnan(size)) or np.any(size <= 0):
        raise ValueError(f"cell_size must be positive (np.inf to ignore an axis), got {cell_size!r}")
    return size
