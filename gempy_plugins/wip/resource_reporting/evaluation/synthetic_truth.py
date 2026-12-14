"""Synthetic deposits with known truth (Wave 0 stub; owner: E1).

Contract: ``make_synthetic_truth`` builds an offline model with
``property_estimation.examples.geological_models.make_geological_model``, then a
lognormal grade field (and correlated density, t/m3) inside the mineralised unit with
a known covariance model. Everything is keyed by ``seed``; values are flat
``(n_cells,)`` in grid order (C3).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, Optional, Sequence

import numpy as np

if TYPE_CHECKING:
    import gempy as gp
    from gempy_plugins.property_estimation.block_model import BlockModel


@dataclass
class SyntheticTruth:
    geo_model: 'gp.data.GeoModel'
    block_model: 'BlockModel'
    grade: np.ndarray              # (n_cells,) true grade, NaN outside the mineralised domain
    density: np.ndarray            # (n_cells,) true density (t/m3)
    covariance: dict               # true covariance model parameters (range a, sill, nugget, anisotropy)
    mineralised_domain: tuple      # DomainKey or DomainGroup
    seed: int
    metadata: dict = field(default_factory=dict)

    def grade_at(self, xyz: np.ndarray) -> np.ndarray:
        """True grade at arbitrary points (nearest cell or exact field evaluation, recorded)."""
        raise NotImplementedError("Wave 1 (E1)")


def make_synthetic_truth(geometry: str, resolution: Sequence[int], *, seed: int, range_m: float,
                         log_mean: float, log_std: float, density_mean: float, density_std: float,
                         density_correlation: float, mineralised_unit: str) -> SyntheticTruth:
    raise NotImplementedError("Wave 1 (E1)")
