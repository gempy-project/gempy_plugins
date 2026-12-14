"""Grade capping (top-cutting) with diagnostics (Wave 0 stub; owner: A1).

Contract: there is NO default cap. ``capping_diagnostics`` helps the CP choose one
(quantiles, coefficient of variation, metal removed per candidate cap); ``cap`` applies
an explicit user value and reports the metal removed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Optional, Sequence, Tuple

import numpy as np

if TYPE_CHECKING:
    from gempy_plugins.wip.resource_reporting.contracts import EvidenceItem


@dataclass
class CappingReport:
    """Effect of capping (T1-4.2(ii)). ``cap_value`` is ``None`` for diagnostics only."""
    cap_value: Optional[float]
    n_capped: int
    mean_before: float
    mean_after: float
    metal_removed_fraction: float
    cv_before: float
    cv_after: float
    candidates: dict = field(default_factory=dict)   # candidate cap -> {n_capped, metal_removed_fraction, cv}
    metadata: dict = field(default_factory=dict)

    def to_evidence(self) -> List['EvidenceItem']:
        raise NotImplementedError("Wave 1 (A1)")


def cap(values: np.ndarray, cap_value: float, *, weights: Optional[np.ndarray] = None
        ) -> Tuple[np.ndarray, CappingReport]:
    """Return ``min(values, cap_value)`` (NaN preserved) and a report. ``cap_value`` is required."""
    raise NotImplementedError("Wave 1 (A1)")


def capping_diagnostics(values: np.ndarray, weights: Optional[np.ndarray] = None, *,
                        candidates: Optional[Sequence[float]] = None) -> CappingReport:
    """Describe the upper tail and the effect of each candidate cap, without applying one."""
    raise NotImplementedError("Wave 1 (A1)")
