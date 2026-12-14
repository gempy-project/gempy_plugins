"""Extrapolation disclosure support (clause 6.7) (Wave 0 stub; owner: B2).

The standard does not define "nominal sampling spacing" or "extrapolated", so the
basis is always explicit and recorded:

* ``basis='distance'``: a cell is extrapolated when its distance to the nearest sample
  exceeds ``factor * nominal_spacing`` (Euclidean, or variogram-isometrised when a
  ``metric`` callable/anisotropy is supplied).
* ``basis='hull'``: a cell is extrapolated when it lies outside the convex hull of the
  samples (optionally buffered).

Proportions are reported by tonnes (and volume) of the given mask, which should be
the Inferred cells after the economic-extraction test. ``factor`` and
``nominal_spacing`` are required; there are no defaults.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, List, Optional

import numpy as np

from .contracts import EvidenceItem

if TYPE_CHECKING:
    from gempy_plugins.property_estimation.block_model import BlockModel


@dataclass
class ExtrapolationReport:
    basis: str                       # 'distance' | 'hull'
    basis_text: str                  # plain-language statement of the basis used
    factor: Optional[float]
    nominal_spacing: Optional[float]  # m
    max_distance: float              # m, largest nearest-sample distance in the mask
    proportion_tonnes: float         # extrapolated tonnes / mask tonnes
    proportion_volume: float
    extrapolated_mask: np.ndarray    # bool (n_cells,)
    metadata: dict = field(default_factory=dict)

    def to_evidence(self) -> List[EvidenceItem]:
        raise NotImplementedError("Wave 1 (B2)")


def assess_extrapolation(block_model: 'BlockModel', sample_xyz: np.ndarray, mask: np.ndarray, *, basis: str,
                         nominal_spacing: Optional[float], factor: Optional[float],
                         metric: Optional[Callable[[np.ndarray], np.ndarray]] = None) -> ExtrapolationReport:
    """Assess extrapolation of ``mask`` cells beyond the samples.

    ``nominal_spacing`` and ``factor`` are required for ``basis='distance'`` (pass
    ``None`` explicitly for ``basis='hull'``). ``metric`` maps lag vectors ``(n, 3)``
    to isometrised lags (e.g. a GSTools ``CovModel.isometrize`` wrapper).
    """
    raise NotImplementedError("Wave 1 (B2)")


def max_distance_by_category(block_model: 'BlockModel', sample_xyz: np.ndarray, category: np.ndarray, *,
                             metric: Optional[Callable[[np.ndarray], np.ndarray]] = None) -> dict:
    """Largest nearest-sample distance (m) for each ``Category`` present in ``category``."""
    raise NotImplementedError("Wave 1 (B2)")
