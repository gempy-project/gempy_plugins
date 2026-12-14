"""Cell declustering (Wave 0 stub; owner: A4).

Contract: ``cell_declustering_weights`` returns weights ``(n,)`` that sum to 1
(each sample weighted by the inverse count of samples in its cell, averaged over
``n_offsets`` grid origins). The cell size is a required user input (no default);
``declustering_curve`` helps choose it.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np


def cell_declustering_weights(xyz: np.ndarray, cell_size, *, n_offsets: int = 1,
                              seed: Optional[int] = None) -> np.ndarray:
    """``cell_size``: scalar or ``(3,)`` in m (required). ``n_offsets`` random origin shifts."""
    raise NotImplementedError("Wave 1 (A4)")


def declustered_mean(values: np.ndarray, weights: np.ndarray) -> float:
    """Weighted mean ignoring NaN values (weights renormalised)."""
    raise NotImplementedError("Wave 1 (A4)")


def declustering_curve(xyz: np.ndarray, values: np.ndarray, cell_sizes: Sequence[float], *,
                       n_offsets: int = 1, seed: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Declustered mean per candidate cell size: ``(cell_sizes, means)``."""
    raise NotImplementedError("Wave 1 (A4)")
