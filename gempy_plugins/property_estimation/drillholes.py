"""Drillhole interval samples (Wave 0 stub; owner: A1).

Contract (frozen in Wave 0, see ``wip/resource_reporting/DESIGN.md`` C1):

* One row per sampled interval, in input order. Depths ``from_``/``to`` are along-hole
  distances in m from the collar; ``xyz_mid`` are the desurveyed interval midpoints in
  model coordinates (m); ``length = to - from_`` (m).
* ``variables`` maps a variable name (e.g. ``"cu_pct"``) to a float array, one value per
  interval, ``NaN`` for unsampled intervals.
* ``logged_domain`` (optional) holds the logged lithology/domain label per interval
  (int lith_block id or str), used to break composites and to honour logged contacts.
* ``to_conditioning_data`` drops NaN rows and fills the C1 keyword fields
  ``hole_id``, ``length``, ``weights=None``, ``name=variable``.

No pandas import at module level: ``from_tables`` accepts DataFrames or plain
mappings of column -> array and imports pandas lazily only if needed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, Mapping, Optional

import numpy as np

if TYPE_CHECKING:
    from gempy_plugins.property_estimation.conditioning_data import ConditioningData


@dataclass
class DrillholeSamples:
    """Interval samples along drillholes.

    Args:
        hole_id: ``(n,)`` array of hole identifiers (str or int).
        from_: ``(n,)`` interval start depth along hole (m).
        to: ``(n,)`` interval end depth along hole (m), ``to > from_``.
        xyz_mid: ``(n, 3)`` interval midpoints in model coordinates (m).
        length: ``(n,)`` interval lengths (m).
        variables: name -> ``(n,)`` float array.
        logged_domain: optional ``(n,)`` logged domain label per interval.
        metadata: JSON-friendly provenance (source files, desurvey method ...).
    """
    hole_id: np.ndarray
    from_: np.ndarray
    to: np.ndarray
    xyz_mid: np.ndarray
    length: np.ndarray
    variables: Dict[str, np.ndarray]
    logged_domain: Optional[np.ndarray] = None
    metadata: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.hole_id)

    @property
    def holes(self) -> np.ndarray:
        """Distinct hole ids in first-appearance order."""
        raise NotImplementedError("Wave 1 (A1)")

    @classmethod
    def from_tables(cls, collar: Mapping[str, Any], survey: Optional[Mapping[str, Any]],
                    assay: Mapping[str, Any], *, hole_column: str = 'hole_id',
                    from_column: str = 'from', to_column: str = 'to',
                    domain_column: Optional[str] = None) -> 'DrillholeSamples':
        """Build samples from collar / survey / assay tables (minimal desurvey).

        ``collar`` needs hole id, x, y, z; ``survey`` hole id, depth, azimuth, dip
        (degrees; ``None`` means vertical holes); ``assay`` hole id, from, to and one
        column per variable. Midpoints are desurveyed with a documented method
        recorded in ``metadata['desurvey']``.
        """
        raise NotImplementedError("Wave 1 (A1)")

    def to_conditioning_data(self, variable: str) -> 'ConditioningData':
        """Midpoints and values of ``variable`` as ``ConditioningData`` (C1 fields filled)."""
        raise NotImplementedError("Wave 1 (A1)")
