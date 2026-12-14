"""Virtual drilling of a synthetic truth (owner: E1).

Returns a ``DrillingCampaign`` holding:

* ``samples``: ``property_estimation.drillholes.DrillholeSamples`` built by direct
  dataclass construction (Wave 1 cross-package rule), with the true values sampled along
  holes at ``sample_length`` intervals and the logged lithology id per interval;
* ``tables``: the same data as plain collar / survey / assay / lithology tables
  (``dict`` of column -> array) shaped for ``DrillholeSamples.from_tables``. The assay
  table carries the logged lithology id in column ``'lith'``, so call
  ``from_tables(collar, survey, assay, domain_column='lith')``; without
  ``domain_column='lith'`` that column is read as an assay variable. The survey table
  has two stations per hole (depth 0 and end of hole) with ``azimuth`` and ``dip`` in
  the convention below; the extra collar column ``max_depth`` is the hole length;
* ``contacts``: logged contact points (surface name -> ``(n, 3)``), for re-interpolating
  the geology from drillholes only.

Conventions (recorded in ``metadata``):

* Holes are straight lines collared on the top of the model extent. ``azimuth`` is in
  degrees clockwise from +y (north); ``dip`` is in degrees from horizontal, negative
  downwards, so ``dip=-90`` is vertical (the convention of
  ``DrillholeSamples.from_tables``). The ``dip`` argument and the survey table use the
  same convention; ``dip`` must lie in ``[-90, 0)``. A hole ends where it leaves the
  extent (or at ``max_depth``).
* Intervals are full ``sample_length`` intervals from the collar; a remainder shorter
  than ``sample_length`` at the end of the hole is not sampled.
* Each interval takes the truth of the cell holding its midpoint (nearest cell,
  ``SyntheticTruth.cell_index``); ``sample_cells`` keeps those cell indices. Grade-like
  variables are NaN (unsampled) outside the mineralised domain.
* Optional assay noise is multiplicative and mean-preserving lognormal with the given
  coefficient of variation.
* Contacts are exact: they are the cell-face crossings along the hole where the truth
  lithology or fault block changes. The ``lithology`` table has one row per run of
  constant ``(lith, fault_block)`` along each hole.

Everything is deterministic by ``seed``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Mapping, Optional, Tuple, Union

import numpy as np

if TYPE_CHECKING:
    from gempy_plugins.property_estimation.drillholes import DrillholeSamples
    from .synthetic_truth import SyntheticTruth

_EPS = 1e-9


@dataclass
class DrillingCampaign:
    samples: 'DrillholeSamples'
    collars: np.ndarray                     # (n_holes, 3)
    contacts: dict                          # surface name -> (n, 3) contact points
    pattern: str                            # 'regular' | 'clustered'
    spacing: Optional[float]                # m (regular patterns)
    seed: int
    metadata: dict = field(default_factory=dict)
    # appended in Wave 1 (E1)
    tables: dict = field(default_factory=dict)          # 'collar' | 'survey' | 'assay' | 'lithology' -> column dict
    sample_cells: Optional[np.ndarray] = None           # (n_intervals,) flat truth cell of each midpoint

    @property
    def n_holes(self) -> int:
        return len(self.collars)


def drill_regular(truth: 'SyntheticTruth', spacing: float, *, sample_length: float, seed: int,
                  azimuth: float, dip: float, jitter: float,
                  assay_noise: Optional[Union[float, Mapping[str, float]]] = None,
                  max_depth: Optional[float] = None) -> DrillingCampaign:
    """Regular grid of holes at ``spacing`` (m), jittered by ``jitter`` (m).

    Along each horizontal axis of length ``L`` the pattern has ``floor(L / spacing)``
    collars, ``spacing`` apart and centred in the extent; ``jitter`` adds a uniform
    offset in ``[-jitter, jitter]`` to x and y (clipped to the extent).

    Args:
        assay_noise: ``None`` (exact truth), a coefficient of variation applied to every
            sampled variable and density, or ``variable -> coefficient of variation``.
        azimuth: degrees clockwise from +y.
        dip: degrees from horizontal, negative downwards, in ``[-90, 0)`` (``-90`` vertical).
        max_depth: optional along-hole length limit (m).
    """
    spacing = _positive(spacing, 'spacing')
    jitter = float(jitter)
    if not np.isfinite(jitter) or jitter < 0:
        raise ValueError("jitter must be finite and non-negative")
    extent = _extent(truth)
    axes = []
    for lo, hi in extent[:2]:
        count = int(np.floor((hi - lo) / spacing + _EPS))
        if count < 1:
            raise ValueError(f"spacing {spacing} m exceeds the model extent ({hi - lo} m)")
        axes.append(lo + (hi - lo - (count - 1) * spacing) / 2. + spacing * np.arange(count))
    x, y = np.meshgrid(*axes, indexing='ij')
    xy = np.column_stack([x.ravel(), y.ravel()])
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0]))
    if jitter > 0:
        xy = xy + rng.uniform(-jitter, jitter, size=xy.shape)
    xy = np.clip(xy, extent[:2, 0], extent[:2, 1])
    return _drill(truth, xy, sample_length=sample_length, seed=seed, azimuth=azimuth, dip=dip,
                  assay_noise=assay_noise, max_depth=max_depth, pattern='regular', spacing=spacing,
                  pattern_record=dict(spacing=spacing, jitter=jitter, holes_per_axis=[len(a) for a in axes]))


def drill_clustered(truth: 'SyntheticTruth', n_holes: int, *, n_clusters: int, cluster_radius: float,
                    sample_length: float, seed: int, azimuth: float, dip: float,
                    assay_noise: Optional[Union[float, Mapping[str, float]]] = None,
                    max_depth: Optional[float] = None) -> DrillingCampaign:
    """``n_holes`` collars in ``n_clusters`` clusters of radius ``cluster_radius`` (m).

    Cluster centres are uniform in the horizontal extent shrunk by ``cluster_radius``;
    holes are split as evenly as possible between clusters and placed uniformly in a
    disc around their centre (clipped to the extent). Other arguments as in
    ``drill_regular``.
    """
    n_holes, n_clusters = int(n_holes), int(n_clusters)
    if n_clusters < 1 or n_holes < n_clusters:
        raise ValueError("need n_holes >= n_clusters >= 1")
    cluster_radius = float(cluster_radius)
    if not np.isfinite(cluster_radius) or cluster_radius < 0:
        raise ValueError("cluster_radius must be finite and non-negative")
    extent = _extent(truth)
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0]))
    lo = np.minimum(extent[:2, 0] + cluster_radius, extent[:2].mean(axis=1))
    hi = np.maximum(extent[:2, 1] - cluster_radius, extent[:2].mean(axis=1))
    centres = rng.uniform(lo, hi, size=(n_clusters, 2))
    membership = np.concatenate([np.full(len(part), c) for c, part in
                                 enumerate(np.array_split(np.arange(n_holes), n_clusters))])
    radius = cluster_radius * np.sqrt(rng.uniform(size=n_holes))
    angle = rng.uniform(0., 2. * np.pi, size=n_holes)
    xy = centres[membership] + radius[:, None] * np.column_stack([np.cos(angle), np.sin(angle)])
    xy = np.clip(xy, extent[:2, 0], extent[:2, 1])
    return _drill(truth, xy, sample_length=sample_length, seed=seed, azimuth=azimuth, dip=dip,
                  assay_noise=assay_noise, max_depth=max_depth, pattern='clustered', spacing=None,
                  pattern_record=dict(n_clusters=n_clusters, cluster_radius=cluster_radius,
                                      cluster_centres=centres.tolist(), cluster_of_hole=membership.tolist()))


# ---------------------------------------------------------------------------
# internals
# ---------------------------------------------------------------------------

def _positive(value, name) -> float:
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def _extent(truth) -> np.ndarray:
    return np.asarray(truth.block_model.extent, dtype=float).reshape(3, 2)


def _direction(azimuth: float, dip: float) -> np.ndarray:
    azimuth, dip = float(azimuth), float(dip)
    if not (np.isfinite(azimuth) and np.isfinite(dip)) or not -90 <= dip < 0:
        raise ValueError("dip must be in [-90, 0) degrees (negative downwards, -90 vertical); azimuth finite")
    a, d = np.radians(azimuth), np.radians(dip)
    direction = np.array([np.sin(a) * np.cos(d), np.cos(a) * np.cos(d), np.sin(d)])
    direction[np.abs(direction) < 1e-15] = 0.
    return direction


def _exit_distance(collar: np.ndarray, direction: np.ndarray, extent: np.ndarray) -> float:
    """Along-hole distance from ``collar`` (inside the extent) to where the line leaves it."""
    distances = []
    for axis in range(3):
        if direction[axis] > 0:
            distances.append((extent[axis, 1] - collar[axis]) / direction[axis])
        elif direction[axis] < 0:
            distances.append((extent[axis, 0] - collar[axis]) / direction[axis])
    return max(0., min(distances))


def _traverse(collar, direction, length, extent, resolution) -> np.ndarray:
    """Sorted along-hole distances of every cell-face crossing in ``[0, length]`` (ends included)."""
    crossings = [np.array([0., length])]
    for axis in range(3):
        if direction[axis] == 0:
            continue
        planes = np.linspace(extent[axis, 0], extent[axis, 1], resolution[axis] + 1)
        t = (planes - collar[axis]) / direction[axis]
        crossings.append(t[(t > 0) & (t < length)])
    t = np.unique(np.concatenate(crossings))
    return t[np.concatenate([[True], np.diff(t) > _EPS])]


def _surface_names(truth) -> Tuple[List[str], Optional[str]]:
    frame = truth.geo_model.structural_frame
    names = list(frame.elements_names)
    faults = [e.name for g in frame.structural_groups if g.is_fault for e in g.elements]
    return names, (faults[0] if len(faults) == 1 else None)


def _noise_levels(noise, variables: List[str]) -> Dict[str, float]:
    if noise is None:
        return {}
    if isinstance(noise, Mapping):
        unknown = set(noise) - set(variables)
        if unknown:
            raise ValueError(f"assay_noise names unknown variables {sorted(unknown)}; known: {variables}")
        levels = {name: float(noise[name]) for name in variables if name in noise}
    else:
        levels = {name: float(noise) for name in variables}
    if any(not np.isfinite(v) or v < 0 for v in levels.values()):
        raise ValueError("assay_noise coefficients of variation must be finite and non-negative")
    return levels


def _drill(truth, xy, *, sample_length, seed, azimuth, dip, assay_noise, max_depth, pattern, spacing,
           pattern_record) -> DrillingCampaign:
    from gempy_plugins.property_estimation.drillholes import DrillholeSamples

    seed = int(seed)
    sample_length = _positive(sample_length, 'sample_length')
    if max_depth is not None:
        max_depth = _positive(max_depth, 'max_depth')
    direction = _direction(azimuth, dip)
    extent = _extent(truth)
    resolution = np.asarray(truth.block_model.resolution, dtype=int)
    lith = np.asarray(truth.block_model.lith)
    fault = np.asarray(truth.block_model.fault)
    names, fault_name = _surface_names(truth)
    variable_names = list(truth.variables) + ['density']
    noise = _noise_levels(assay_noise, variable_names)

    collars = np.column_stack([xy, np.full(len(xy), extent[2, 1])])
    hole_ids = np.array([f"DH{i + 1:03d}" for i in range(len(collars))])
    hole, from_, to, mid, cells = [], [], [], [], []
    lith_hole, lith_from, lith_to, lith_id, fault_id = [], [], [], [], []
    contacts: Dict[str, list] = {}
    depths = np.zeros(len(collars))
    for index, collar in enumerate(collars):
        length = _exit_distance(collar, direction, extent)
        if max_depth is not None:
            length = min(length, max_depth)
        depths[index] = length
        count = int(np.floor(length / sample_length + _EPS))
        tops = sample_length * np.arange(count)
        midpoints = collar + np.outer(tops + sample_length / 2., direction)
        hole += [hole_ids[index]] * count
        from_.append(tops)
        to.append(tops + sample_length)
        mid.append(midpoints)
        cells.append(truth.cell_index(midpoints) if count else np.zeros(0, dtype=np.int64))
        if length <= 0:
            continue
        # exact logging: cell-face crossings, one truth cell per segment
        t = _traverse(collar, direction, length, extent, resolution)
        segment_cells = truth.cell_index(collar + np.outer((t[:-1] + t[1:]) / 2., direction))
        seg_lith, seg_fault = lith[segment_cells], fault[segment_cells]
        changes = np.flatnonzero((np.diff(seg_lith) != 0) | (np.diff(seg_fault) != 0))
        for c in changes:
            point = collar + t[c + 1] * direction
            if seg_fault[c] != seg_fault[c + 1]:
                surfaces = [fault_name or f"fault_block_{min(seg_fault[c:c + 2])}_{max(seg_fault[c:c + 2])}"]
            else:
                a, b = sorted((int(seg_lith[c]), int(seg_lith[c + 1])))
                surfaces = [names[i - 1] for i in range(a, b) if 0 < i <= len(names)]
            for surface in surfaces:
                contacts.setdefault(surface, []).append(point)
        bounds = np.concatenate([[0], changes + 1, [len(seg_lith)]])
        for start, stop in zip(bounds[:-1], bounds[1:]):
            lith_hole.append(hole_ids[index])
            lith_from.append(t[start])
            lith_to.append(t[stop])
            lith_id.append(int(seg_lith[start]))
            fault_id.append(int(seg_fault[start]))

    from_ = np.concatenate(from_) if from_ else np.zeros(0)
    to = np.concatenate(to) if to else np.zeros(0)
    mid = np.vstack(mid) if mid else np.zeros((0, 3))
    cells = np.concatenate(cells).astype(np.int64) if cells else np.zeros(0, dtype=np.int64)
    hole = np.array(hole, dtype=hole_ids.dtype)
    if np.any(cells < 0):
        raise RuntimeError("an interval midpoint fell outside the model extent")

    rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    values = {}
    for name in variable_names:
        exact = np.asarray(truth.density if name == 'density' else truth.variables[name], dtype=float)[cells]
        draws = rng.standard_normal(len(cells))             # drawn for every variable: streams stay aligned
        cv = noise.get(name, 0.)
        if cv > 0:
            sigma = np.sqrt(np.log1p(cv ** 2))
            exact = exact * np.exp(sigma * draws - sigma ** 2 / 2.)
        values[name] = exact
    logged = lith[cells].astype(np.int64)

    conventions = dict(azimuth='degrees clockwise from +y', dip='degrees from horizontal, negative down; -90 vertical',
                       desurvey='straight hole, constant azimuth and dip', collar_z='top of model extent',
                       sampling='truth at the cell holding the interval midpoint (nearest cell)',
                       remainder='final partial interval not sampled',
                       noise='multiplicative mean-preserving lognormal, given coefficient of variation',
                       contacts='exact cell-face crossings where truth lith or fault block changes',
                       domain_column='lith')
    record = dict(pattern=pattern, seed=seed, azimuth=float(azimuth), dip=float(dip),
                  sample_length=sample_length, max_depth=max_depth, assay_noise=noise or None,
                  n_holes=len(collars), n_intervals=len(cells), truth_seed=int(truth.seed),
                  units=dict({k: v for k, v in truth.units.items()}, length='m'), conventions=conventions,
                  **pattern_record)
    samples = DrillholeSamples(hole_id=hole, from_=from_, to=to, xyz_mid=mid, length=to - from_,
                               variables=values, logged_domain=logged,
                               metadata=dict(source='synthetic drilling', desurvey=conventions['desurvey'],
                                             seed=seed, pattern=pattern))
    n = len(collars)
    tables = dict(
        collar=dict(hole_id=hole_ids, x=collars[:, 0].copy(), y=collars[:, 1].copy(), z=collars[:, 2].copy(),
                    max_depth=depths.copy()),
        survey=dict(hole_id=np.repeat(hole_ids, 2), depth=np.column_stack([np.zeros(n), depths]).ravel(),
                    azimuth=np.full(2 * n, float(azimuth)), dip=np.full(2 * n, float(dip))),
        assay=dict({'hole_id': hole.copy(), 'from': from_.copy(), 'to': to.copy()},
                   **{name: v.copy() for name, v in values.items()}, lith=logged.copy()),
        lithology=dict({'hole_id': np.array(lith_hole, dtype=hole_ids.dtype), 'from': np.array(lith_from),
                        'to': np.array(lith_to)}, lith=np.array(lith_id, dtype=np.int64),
                       fault_block=np.array(fault_id, dtype=np.int64)),
    )
    contacts = {name: np.asarray(points, dtype=float).reshape(-1, 3) for name, points in contacts.items()}
    return DrillingCampaign(samples=samples, collars=collars, contacts=contacts, pattern=pattern,
                            spacing=spacing, seed=seed, metadata=record, tables=tables, sample_cells=cells)
