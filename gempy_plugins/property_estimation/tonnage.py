"""Tonnage and grade summaries (Wave 0 stub; owner: A4).

Contract: tonnes = sum(cell_volume * volume_fraction * density) over the mask (t, with
density in t/m3); grades are tonnage-weighted means; contained = tonnes * grade *
unit factor computed from unrounded values. Density is required (from the block model
or the ``density`` argument). Kriged curves are smoothed: ``grade_tonnage_curve``
records ``source='estimate'`` or ``'realizations'``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Union

import numpy as np

if TYPE_CHECKING:
    from gempy_plugins.property_estimation.block_model import BlockModel
    from gempy_plugins.property_estimation.domains import DomainGroup, DomainKey
    from gempy_plugins.property_estimation.realizations import PropertyRealizations
    from gempy_plugins.wip.resource_reporting.contracts import EvidenceItem


@dataclass
class TonnageGrade:
    volume: float                      # m3
    tonnes: float                      # t
    grade: Dict[str, float]            # variable -> tonnage-weighted mean
    content: Dict[str, float]          # variable -> tonnes * grade (grade units x t, unscaled)
    density_basis: str
    metadata: dict = field(default_factory=dict)

    def to_evidence(self) -> List['EvidenceItem']:
        raise NotImplementedError("Wave 1 (A4)")


@dataclass
class GradeTonnageCurve:
    cutoffs: np.ndarray                # (k,)
    tonnes: np.ndarray                 # (k,) or (n_real, k) for realizations
    grade: np.ndarray                  # (k,) or (n_real, k)
    variable: str
    source: str                        # 'estimate' | 'realizations'
    metadata: dict = field(default_factory=dict)

    def to_evidence(self) -> List['EvidenceItem']:
        raise NotImplementedError("Wave 1 (A4)")


def tonnage_grade(block_model: 'BlockModel', mask: np.ndarray, grade: Union[str, Sequence[str]], *,
                  domain: Optional[Union['DomainKey', 'DomainGroup']] = None,
                  density: Optional[Union[float, np.ndarray]] = None) -> TonnageGrade:
    """Tonnes and tonnage-weighted grades of the cells in ``mask`` (bool ``(n_cells,)``)."""
    raise NotImplementedError("Wave 1 (A4)")


def grade_tonnage_curve(block_model: 'BlockModel', mask: np.ndarray, grade: str, cutoffs: Sequence[float], *,
                        realizations: Optional['PropertyRealizations'] = None,
                        domain: Optional[Union['DomainKey', 'DomainGroup']] = None) -> GradeTonnageCurve:
    """Tonnes and grade above each cut-off, from ``block_model.fields[grade]`` or ``realizations``."""
    raise NotImplementedError("Wave 1 (A4)")
