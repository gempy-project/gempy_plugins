"""Extrapolation disclosure support (clause 6.7) (Wave 0 stub; owner: B2).

The standard does not define "nominal sampling spacing" or "extrapolated", so the
basis is always explicit and recorded:

* ``basis='distance'``: a cell is extrapolated when its distance to the nearest sample
  exceeds ``factor * nominal_spacing`` (Euclidean, or variogram-isometrised when a
  ``metric`` callable is supplied).
* ``basis='hull'``: a cell is extrapolated when it lies outside the convex hull of the
  samples (no buffer).

``metric`` orientation (frozen, DESIGN.md "Metric callables"): it maps lag vectors
shaped ``(n, 3)`` to isometrised lags shaped ``(n, 3)``. GSTools ``isometrize`` takes
``(dim, n)``, so wrap it as ``lambda lags: model.isometrize(np.asarray(lags).T).T``.

Proportions are reported by tonnes (and volume) of the given mask, which should be
the Inferred cells after the economic-extraction test. Tonnes come from
``property_estimation.tonnage.cell_tonnes``; without a density (``density`` argument
or ``block_model.density``) a ``ValueError`` is raised. ``factor`` and
``nominal_spacing`` are required; there are no defaults. Evidence: ``C6.7`` and
``T1-4.2(ii)`` (``contracts.REPORT_ITEM_IDS``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, List, Optional, Union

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
                         metric: Optional[Callable[[np.ndarray], np.ndarray]] = None,
                         density: Optional[Union[float, np.ndarray]] = None) -> ExtrapolationReport:
    """Assess extrapolation of ``mask`` cells beyond the samples.

    ``nominal_spacing`` and ``factor`` are required for ``basis='distance'`` (pass
    ``None`` explicitly for ``basis='hull'``). ``metric`` maps lag vectors ``(n, 3)``
    to isometrised lags ``(n, 3)`` (see the module docstring for the GSTools wrapper).
    ``density`` (scalar or ``(n_cells,)`` t/m3) overrides ``block_model.density`` as in
    ``tonnage.cell_tonnes``.
    """
    raise NotImplementedError("Wave 1 (B2)")


def max_distance_by_category(block_model: 'BlockModel', sample_xyz: np.ndarray, category: np.ndarray, *,
                             metric: Optional[Callable[[np.ndarray], np.ndarray]] = None) -> dict:
    """Largest nearest-sample distance (m) for each ``Category`` present in ``category``."""
    raise NotImplementedError("Wave 1 (B2)")
