"""Drillhole interval samples (owner: A1).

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

Desurvey
--------
``from_tables`` uses the **minimum curvature** method. Between two survey stations the
hole follows a circular arc tangent to both station directions; positions inside a
segment are evaluated on that arc, so a straight hole (constant direction) and a hole
with constant curvature in one plane are reproduced exactly. Conventions:

* azimuth in degrees clockwise from +y (grid north);
* dip in degrees from horizontal, **negative downward** (``-90`` is a vertical
  down-hole, positive values point upward);
* above the first station the first direction is used up to the collar, and below the
  last station the hole continues straight along the last direction;
* ``survey=None`` means every hole is vertical (dip ``-90``).

The collar and survey are kept in ``metadata`` so that ``compositing`` can desurvey
composite midpoints with the same method.

No pandas import at module level: ``from_tables`` accepts DataFrames or plain
mappings of column -> array; it only uses ``table[column]`` and ``table.keys()``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, Mapping, Optional

import numpy as np

if TYPE_CHECKING:
    from gempy_plugins.property_estimation.conditioning_data import ConditioningData

DESURVEY_METHOD = 'minimum_curvature'
DESURVEY_CONVENTIONS = {
    'method': DESURVEY_METHOD,
    'azimuth': 'degrees clockwise from +y (grid north)',
    'dip': 'degrees from horizontal, negative downward',
    'above_first_station': 'first station direction extended to the collar',
    'below_last_station': 'straight extension along the last station direction',
    'no_survey': 'vertical hole (dip -90)',
}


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

    def __post_init__(self):
        self.hole_id = np.asarray(self.hole_id)
        n = len(self.hole_id)
        self.from_ = np.asarray(self.from_, dtype=float)
        self.to = np.asarray(self.to, dtype=float)
        self.length = np.asarray(self.length, dtype=float)
        self.xyz_mid = np.asarray(self.xyz_mid, dtype=float).reshape(-1, 3) if n else np.zeros((0, 3))
        for label, array in (('hole_id', self.hole_id), ('from_', self.from_), ('to', self.to),
                             ('length', self.length)):
            if array.shape != (n,):
                raise ValueError(f"{label} must have shape ({n},), got {array.shape}.")
        if self.xyz_mid.shape != (n, 3):
            raise ValueError(f"xyz_mid must have shape ({n}, 3), got {self.xyz_mid.shape}.")
        if np.any(~(self.to > self.from_)):
            raise ValueError("Every interval needs to > from_.")
        if not np.allclose(self.length, self.to - self.from_, rtol=1e-9, atol=1e-9):
            raise ValueError("length must equal to - from_.")
        variables = {}
        for name, values in dict(self.variables).items():
            values = np.asarray(values, dtype=float)
            if values.shape != (n,):
                raise ValueError(f"variable {name!r} must have shape ({n},), got {values.shape}.")
            variables[str(name)] = values
        self.variables = variables
        if self.logged_domain is not None:
            self.logged_domain = np.asarray(self.logged_domain)
            if self.logged_domain.shape != (n,):
                raise ValueError(f"logged_domain must have shape ({n},), got {self.logged_domain.shape}.")

    def __len__(self) -> int:
        return len(self.hole_id)

    @property
    def holes(self) -> np.ndarray:
        """Distinct hole ids in first-appearance order."""
        _, first = np.unique(self.hole_id, return_index=True)
        return self.hole_id[np.sort(first)]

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

        The method is minimum curvature (see the module docstring for the azimuth and
        dip conventions). Column names ``x``, ``y``, ``z``, ``depth``, ``azimuth`` and
        ``dip`` are matched case-insensitively. Every assay column other than the
        hole, from, to and domain columns that converts to float becomes a variable;
        other columns are listed in ``metadata['ignored_columns']``. Rows keep the
        assay order. A hole missing from ``collar``, or from ``survey`` when one is
        given, raises ``ValueError``.
        """
        collar_ids = _column(collar, hole_column, 'collar').tolist()
        collar_xyz = np.column_stack([_column(collar, name, 'collar', fuzzy=True).astype(float)
                                      for name in ('x', 'y', 'z')])
        if len(set(collar_ids)) != len(collar_ids):
            raise ValueError("collar has duplicated hole ids.")
        collars = {hole: collar_xyz[i] for i, hole in enumerate(collar_ids)}

        surveys = None
        if survey is not None:
            survey_ids = _column(survey, hole_column, 'survey').tolist()
            depth, azimuth, dip = (_column(survey, name, 'survey', fuzzy=True).astype(float)
                                   for name in ('depth', 'azimuth', 'dip'))
            surveys = {}
            for i, hole in enumerate(survey_ids):
                surveys.setdefault(hole, []).append((depth[i], azimuth[i], dip[i]))
            surveys = {hole: {k: [row[j] for row in sorted(rows)] for j, k in enumerate(('depth', 'azimuth', 'dip'))}
                       for hole, rows in surveys.items()}

        hole_id = _column(assay, hole_column, 'assay')
        from_ = _column(assay, from_column, 'assay').astype(float)
        to = _column(assay, to_column, 'assay').astype(float)
        if np.any(from_ < 0):
            raise ValueError("Assay depths must be non-negative along-hole distances.")
        logged_domain = None if domain_column is None else _column(assay, domain_column, 'assay')

        reserved = {hole_column, from_column, to_column, domain_column}
        variables, ignored = {}, []
        for name in list(assay.keys()):
            if name in reserved:
                continue
            try:
                values = np.asarray(assay[name], dtype=float)
            except (TypeError, ValueError):
                ignored.append(str(name))
                continue
            if values.shape != from_.shape:
                ignored.append(str(name))
                continue
            variables[str(name)] = values

        ids = hole_id.tolist()
        missing = sorted({str(h) for h in ids if h not in collars})
        if missing:
            raise ValueError(f"Holes without a collar: {missing}.")
        if surveys is not None:
            missing = sorted({str(h) for h in ids if h not in surveys})
            if missing:
                raise ValueError(f"Holes without survey rows: {missing}.")

        holes_used = list(dict.fromkeys(ids))
        collar_meta = {hole: [float(v) for v in collars[hole]] for hole in holes_used}
        survey_meta = None if surveys is None else {hole: surveys[hole] for hole in holes_used}
        md = .5 * (from_ + to)
        xyz_mid = np.zeros((len(ids), 3))
        ids_array = np.asarray(ids, dtype=object)
        for hole in holes_used:
            rows = np.flatnonzero(ids_array == hole)
            xyz_mid[rows] = _desurvey_from_meta(collar_meta, survey_meta, hole, md[rows])

        metadata = dict(source='from_tables', desurvey=dict(DESURVEY_CONVENTIONS), collar=collar_meta,
                        survey=survey_meta, ignored_columns=ignored)
        return cls(hole_id=hole_id, from_=from_, to=to, xyz_mid=xyz_mid, length=to - from_, variables=variables,
                   logged_domain=logged_domain, metadata=metadata)

    def to_conditioning_data(self, variable: str) -> 'ConditioningData':
        """Midpoints and values of ``variable`` as ``ConditioningData`` (C1 fields filled).

        Rows where ``variable`` is NaN (unsampled) are dropped. ``hole_id`` and
        ``length`` come from the intervals, ``weights`` is ``None`` (equal weights) and
        ``name`` is ``variable``. For composites, ``length`` is ``to - from_`` and
        includes any unsampled stretch inside the composite, so it can overstate the
        support of a partly sampled composite; the sampled length per variable is in
        ``metadata['sampled_length']`` (see ``compositing``).
        """
        from gempy_plugins.property_estimation.conditioning_data import ConditioningData

        if variable not in self.variables:
            raise KeyError(f"Unknown variable {variable!r}; available: {sorted(self.variables)}.")
        values = self.variables[variable]
        keep = np.isfinite(values) & np.all(np.isfinite(self.xyz_mid), axis=1)
        xyz = self.xyz_mid[keep]
        return ConditioningData(xyz[:, 0], xyz[:, 1], xyz[:, 2], values[keep], hole_id=self.hole_id[keep],
                                length=self.length[keep], weights=None, name=variable)


def desurvey(collar: np.ndarray, depth: Optional[np.ndarray], azimuth: Optional[np.ndarray],
             dip: Optional[np.ndarray], md: np.ndarray) -> np.ndarray:
    """Minimum-curvature positions ``(k, 3)`` at along-hole depths ``md`` (m) of one hole.

    Args:
        collar: ``(3,)`` collar coordinates (m).
        depth, azimuth, dip: Survey stations of the hole (m, degrees; conventions in the
            module docstring). ``None`` or empty means a vertical hole.
        md: ``(k,)`` along-hole depths, ``>= 0``.
    """
    collar = np.asarray(collar, dtype=float).reshape(3)
    md = np.atleast_1d(np.asarray(md, dtype=float))
    if np.any(md < 0):
        raise ValueError("Along-hole depths must be non-negative.")
    if depth is None or len(depth) == 0:
        depth, azimuth, dip = np.zeros(1), np.zeros(1), np.full(1, -90.)
    depth = np.asarray(depth, dtype=float)
    azimuth = np.asarray(azimuth, dtype=float)
    dip = np.asarray(dip, dtype=float)
    order = np.argsort(depth, kind='stable')
    depth, directions = depth[order], _directions(azimuth[order], dip[order])
    if np.any(np.diff(depth) <= 0):
        raise ValueError("Survey depths of a hole must be distinct.")
    if depth[0] < 0:
        raise ValueError("Survey depths must be non-negative.")
    if depth[0] > 0:
        depth = np.concatenate([[0.], depth])
        directions = np.vstack([directions[:1], directions])

    stations = np.zeros((len(depth), 3))
    stations[0] = collar
    for i in range(len(depth) - 1):
        stations[i + 1] = stations[i] + _arc_offset(directions[i], directions[i + 1], depth[i + 1] - depth[i], 1.)

    out = np.empty((len(md), 3))
    segment = np.clip(np.searchsorted(depth, md, side='right') - 1, 0, len(depth) - 1)
    for k, (s, d) in enumerate(zip(segment, md)):
        if s == len(depth) - 1:
            out[k] = stations[s] + (d - depth[s]) * directions[s]
        else:
            seg_length = depth[s + 1] - depth[s]
            out[k] = stations[s] + _arc_offset(directions[s], directions[s + 1], seg_length,
                                                (d - depth[s]) / seg_length)
    return out


def _directions(azimuth: np.ndarray, dip: np.ndarray) -> np.ndarray:
    az, dp = np.radians(azimuth), np.radians(dip)
    return np.column_stack([np.cos(dp) * np.sin(az), np.cos(dp) * np.cos(az), np.sin(dp)])


def _arc_offset(t1: np.ndarray, t2: np.ndarray, seg_length: float, fraction: float) -> np.ndarray:
    """Offset after ``fraction * seg_length`` m along the minimum-curvature arc from ``t1`` to ``t2``."""
    beta = float(np.arccos(np.clip(np.dot(t1, t2), -1., 1.)))
    s = fraction * seg_length
    if beta < 1e-9:
        return s * t1
    if np.pi - beta < 1e-9:
        raise ValueError("Consecutive survey directions are opposite; the arc is undefined.")
    sin_beta = np.sin(beta)
    t_f = (np.sin((1 - fraction) * beta) * t1 + np.sin(fraction * beta) * t2) / sin_beta
    sub = fraction * beta
    if sub < 1e-12:
        return s * t1
    ratio = 2. / sub * np.tan(sub / 2.)
    return .5 * s * (t1 + t_f) * ratio


def _desurvey_from_meta(collar_meta: Mapping, survey_meta: Optional[Mapping], hole, md: np.ndarray) -> np.ndarray:
    station = None if survey_meta is None else survey_meta[hole]
    if station is None:
        return desurvey(collar_meta[hole], None, None, None, md)
    return desurvey(collar_meta[hole], station['depth'], station['azimuth'], station['dip'], md)


def positions_along_hole(samples: DrillholeSamples, hole, md: np.ndarray) -> np.ndarray:
    """Model coordinates ``(k, 3)`` at along-hole depths ``md`` of ``hole``.

    Uses the collar and survey kept in ``samples.metadata`` (``from_tables``) when
    present, so the desurvey method matches. Otherwise it interpolates linearly between
    the interval midpoints of the hole and extrapolates the end segments; a hole with a
    single interval then has no direction and raises ``ValueError`` unless every ``md``
    is that interval's midpoint.
    """
    md = np.atleast_1d(np.asarray(md, dtype=float))
    collar_meta = samples.metadata.get('collar') if isinstance(samples.metadata, Mapping) else None
    if collar_meta is not None and hole in collar_meta:
        return _desurvey_from_meta(collar_meta, samples.metadata.get('survey'), hole, md)

    rows = np.flatnonzero(samples.hole_id == hole)
    mid = .5 * (samples.from_[rows] + samples.to[rows])
    order = np.argsort(mid, kind='stable')
    mid, xyz = mid[order], samples.xyz_mid[rows][order]
    mid, unique = np.unique(mid, return_index=True)
    xyz = xyz[unique]
    if len(mid) == 1:
        if np.allclose(md, mid[0]):
            return np.repeat(xyz, len(md), axis=0)
        raise ValueError(f"Hole {hole!r} has one interval and no survey; positions along it are undefined.")
    out = np.empty((len(md), 3))
    for axis in range(3):
        out[:, axis] = np.interp(md, mid, xyz[:, axis])
        low, high = md < mid[0], md > mid[-1]
        slope_low = (xyz[1, axis] - xyz[0, axis]) / (mid[1] - mid[0])
        slope_high = (xyz[-1, axis] - xyz[-2, axis]) / (mid[-1] - mid[-2])
        out[low, axis] = xyz[0, axis] + (md[low] - mid[0]) * slope_low
        out[high, axis] = xyz[-1, axis] + (md[high] - mid[-1]) * slope_high
    return out


def _column(table: Mapping[str, Any], name: str, label: str, fuzzy: bool = False) -> np.ndarray:
    keys = list(table.keys())
    if name not in keys and fuzzy:
        matches = [k for k in keys if str(k).lower() == name.lower()]
        if len(matches) == 1:
            name = matches[0]
    if name not in keys:
        raise KeyError(f"{label} table has no column {name!r}; columns: {[str(k) for k in keys]}.")
    return np.asarray(table[name])
