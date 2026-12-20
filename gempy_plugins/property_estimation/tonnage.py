"""Tonnage and grade summaries (Wave 0 stub; owner: A4).

Contract (frozen in Wave 0, see DESIGN.md "Per-cell tonnes"):

* Per-cell tonnes are ``cell_tonnes(block_model, domain=, density=)`` =
  ``cell_volume * block_model.domain_volume_fraction(domain) * density`` (t, with
  density in t/m3). ``domain=None`` sums every domain key. ``cell_tonnes`` is
  implemented in Wave 0; every module that needs tonnes calls it.
* Density is required: the ``density`` argument wins, else ``block_model.density``;
  if both are ``None`` a ``ValueError`` is raised. There is no default density.
* Grades are tonnage-weighted means; contained = tonnes * grade * unit factor,
  computed from unrounded values. Kriged curves are smoothed:
  ``grade_tonnage_curve`` records ``source='estimate'`` or ``'realizations'``.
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


def cell_tonnes(block_model: 'BlockModel', *, domain: Optional[Union['DomainKey', 'DomainGroup']] = None,
                density: Optional[Union[float, np.ndarray]] = None) -> np.ndarray:
    """Tonnes per cell ``(n_cells,)`` (implemented in Wave 0).

    ``cell_volume * block_model.domain_volume_fraction(domain) * density``. ``density``
    (scalar or ``(n_cells,)``, t/m3) overrides ``block_model.density``; with neither a
    ``ValueError`` is raised. Cells with zero fraction get 0 t even where density is
    NaN; cells with a positive fraction and NaN density get NaN, so missing density is
    never hidden.
    """
    if density is None:
        density = block_model.density
    if density is None:
        raise ValueError("density is required: call BlockModel.set_density(..., basis=...) "
                         "or pass density= explicitly (there is no default density)")
    fraction = block_model.domain_volume_fraction(domain)
    density = np.broadcast_to(np.asarray(density, dtype=float), fraction.shape)
    with np.errstate(invalid='ignore'):
        tonnes = float(block_model.cell_volume) * fraction * density
    return np.where(fraction > 0, tonnes, 0.)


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
