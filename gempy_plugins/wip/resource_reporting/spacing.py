"""Drill spacing measures (Wave 0 stub; owner: B2).

Contract: spacing is measured between distinct holes (collars or pierce points of a
reference surface), in m, with the method recorded. ``local_spacing`` returns a
per-cell array (C6 key ``local_spacing``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Optional

import numpy as np

from .contracts import EvidenceItem

if TYPE_CHECKING:
    from gempy_plugins.property_estimation.block_model import BlockModel


@dataclass
class SpacingResult:
    method: str                    # e.g. 'nearest_neighbour_median', 'voronoi_area'
    nominal_spacing: float         # m
    per_hole: np.ndarray           # (n_holes,) nearest distinct-hole distance (m)
    metadata: dict = field(default_factory=dict)

    def to_evidence(self) -> List[EvidenceItem]:
        raise NotImplementedError("Wave 1 (B2)")


def nominal_spacing(hole_xyz: np.ndarray, *, method: str, plane: Optional[str] = None) -> SpacingResult:
    """Nominal spacing of holes from one point per hole ``(n_holes, 3)``.

    ``plane`` (``'xy'``, ``'xz'``, ``'yz'`` or ``None`` for 3-D) selects the projection.
    """
    raise NotImplementedError("Wave 1 (B2)")


def local_spacing(block_model: 'BlockModel', hole_xyz: np.ndarray, *, n_holes: int,
                  plane: Optional[str] = None) -> np.ndarray:
    """Per-cell local spacing (m): mean distance to the ``n_holes`` nearest distinct holes."""
    raise NotImplementedError("Wave 1 (B2)")
