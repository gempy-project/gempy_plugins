"""Down-hole compositing that breaks at domain contacts (Wave 0 stub; owner: A1).

Contract: ``composite`` conserves total sampled length and length-weighted metal per
hole and domain (or length x density weighted when ``weight_by='length_density'``).
Composites never straddle a change of ``logged_domain`` when ``break_on_domain``.
Residual intervals shorter than ``min_fraction * length`` are merged or dropped as
recorded in the report. No default composite length or minimum fraction.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Optional, Tuple

if TYPE_CHECKING:
    from gempy_plugins.property_estimation.drillholes import DrillholeSamples
    from gempy_plugins.wip.resource_reporting.contracts import EvidenceItem


@dataclass
class CompositingReport:
    """What compositing did, for the run record (T1-4.2(ii))."""
    length: float
    min_fraction: float
    break_on_domain: bool
    weight_by: str
    n_input: int
    n_output: int
    n_residuals_dropped: int
    n_residuals_merged: int
    length_in: float
    length_out: float
    metadata: dict = field(default_factory=dict)

    def to_evidence(self) -> List['EvidenceItem']:
        raise NotImplementedError("Wave 1 (A1)")


def composite(samples: 'DrillholeSamples', length: float, *, min_fraction: float,
              break_on_domain: bool = True, weight_by: str = 'length',
              density: Optional[str] = None) -> Tuple['DrillholeSamples', CompositingReport]:
    """Composite ``samples`` to ``length`` m.

    Args:
        samples: Interval samples.
        length: Composite length (m), required.
        min_fraction: Residual composites shorter than ``min_fraction * length`` are
            merged with the previous composite of the same hole and domain (required).
        break_on_domain: Start a new composite at every ``logged_domain`` change.
        weight_by: ``'length'`` or ``'length_density'``.
        density: Name of the density variable when ``weight_by='length_density'``.
    """
    raise NotImplementedError("Wave 1 (A1)")
