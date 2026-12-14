"""Per-cell confidence indicators (wip; owner: C1).

``compute_indicators`` gathers, for every cell of a ``BlockModel``, the measurements a
Competent Person (CP) may weigh when assigning confidence categories: estimation
diagnostics (kriging variance, slope of regression, kriging efficiency), data
density (sample and hole counts, distances, local drill spacing), the spread of
simulated panel averages and the stability of the geological domain.

Not a compliance tool. Indicators are measurements; which of them matter, and every
threshold, are the CP's decision (``classification.py`` takes the rules). Kriging
variance depends only on the data geometry and the variogram, so it is always
reported alongside the other indicators rather than alone.

Output contract (Wave 2, consumed by classification and plotting)
-----------------------------------------------------------------
``ConfidenceIndicators`` is a read-only ``Mapping[str, np.ndarray]`` of float
``(n_cells,)`` arrays. It always holds the eleven keys of ``INDICATOR_KEYS``
(``contracts.DiagnosticsKeys`` names); a key that the inputs cannot provide is all
NaN, and ``metadata['provenance'][key]`` says why. Extra C6 keys
(``block_variance``, ``sum_of_weights``, ``negative_weight_fraction``) appear only when a
source supplies them, and tool-specific keys start with ``x_``. Every array is NaN
outside the populated cells (cells with material of ``domain``). Scalars (C6 metadata
keys ``estimation_method``, ``support``, ``n_features``, ``nth_hole``) live in
``metadata``.

Sources and precedence
----------------------
* ``engine``: a ``ConditionalGaussianField`` (or a sequence of them, one per unit, with
  disjoint active nodes). Active node ``i`` is cell ``engine.embedding.node_indices[i]``
  (C3). ``diagnostics_for`` gives point-support ``kriging_variance``,
  ``kriging_efficiency``, ``slope_of_regression`` (NaN under simple kriging, never 1),
  ``sum_of_weights``, ``negative_weight_fraction`` and ``n_samples`` (every observation
  of the node's component). The engine does not know hole ids, so ``n_holes`` stays
  NaN on this path.
* ``estimate``: a ``PropertyField`` (``variance`` is the point kriging variance; its
  ``diagnostics`` supply C6 keys, e.g. ``n_samples``/``n_holes`` from ``run_kriging``)
  or a mapping of C6 keys to arrays with ``n_cells`` values (e.g. engine diagnostics
  already scattered to the full grid).
* When both supply a key, the **engine wins**; ``provenance[key]['also_supplied_by']``
  records the other source. A source supplies a key only if its array has a finite
  value in a populated cell. Precedence is per key, never per cell (one key, one
  estimator). ``provenance[key]['finite_cells_dropped'][source]`` counts the populated
  cells where the winner is NaN and the losing source is finite; a ``UserWarning`` is
  issued when it is above zero (for several units pass a list of engines or one
  pre-scattered mapping).
* ``n_samples`` and ``n_holes`` are never invented from a search radius: they come from
  ``engine`` or ``estimate`` only.

Support
-------
The frozen keys are on **point** support (cell centres): ``metadata['support'] ==
'point'``. With ``panel`` and ``engine``, the block (panel) support values go to
separate keys, never mixed into the point keys: ``block_variance`` (C6),
``x_panel_kriging_efficiency`` and ``x_panel_slope_of_regression``, from
``engine.block_moments``/``kriging_efficiency``/``slope_of_regression`` over the
active nodes of each panel inside the populated cells (equal weight per node). A panel
that straddles two engines (units) gets one group per engine, and each cell takes the
value of its own engine's group. ``sim_cv_panel`` is the coefficient of variation
(``std(ddof=1) / |mean|``) over realizations of the tonnage-weighted panel mean
(volume-weighted when the block model has no density, recorded). Without ``panel``,
``sim_cv_panel`` stays NaN (it is a panel quantity) and the per-cell CV goes to the
extra key ``x_sim_cv_cell`` (point support).

Distances
---------
``dist_nearest`` and ``dist_nth_hole`` are measured from cell centres to sample
points (``samples.xyz``), Euclidean or through a ``metric`` callable (see
``extrapolation.nearest_sample_distance``). The distance to a hole is the distance to
its nearest sample; ``dist_nth_hole`` is the ``nth_hole``-th smallest of those
(``nth_hole=1`` equals ``dist_nearest``). Pass the samples that inform the estimate,
e.g. ``samples.for_domain(group)``. ``local_spacing`` reuses
``spacing.local_spacing`` with the ``LocalSpacingOptions`` given.

Domain stability
----------------
With a ``domain_ensemble`` (``contracts.DomainEnsembleLike``),
``domain_probability`` is ``ensemble.probability(domain)`` when ``domain`` is given;
otherwise, per cell, the fraction of realizations in which the cell has its block-model
domain (``(lith, fault)``). When the ensemble has no fault blocks (``fault is None``)
only lith ids are compared, also for ``domain`` (the fraction of realizations whose
lith is one of the domain's lith ids), so a key with a non-zero fault id is not
silently 0.
``domain_entropy`` is ``ensemble.entropy()``.

Evidence: ``T1-4.4(i)`` (``contracts.REPORT_ITEM_IDS['indicators']``). Everything is
deterministic.
"""
from __future__ import annotations

import warnings
from collections.abc import Mapping as MappingABC
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterator, List, Optional, Union

import numpy as np

from .contracts import (
    METADATA_DIAGNOSTICS, PER_CELL_DIAGNOSTICS, REPORT_ITEM_IDS, DiagnosticsKeys, EvidenceItem, EvidenceKind,
    jsonable,
)

if TYPE_CHECKING:
    from gempy_plugins.property_estimation.block_model import BlockModel
    from gempy_plugins.property_estimation.domains import DomainGroup, DomainKey
    from gempy_plugins.property_estimation.realizations import PropertyRealizations
    from .contracts import DomainEnsembleLike
    from .panels import PanelScheme, Panels

__all__ = ['ConfidenceIndicators', 'LocalSpacingOptions', 'compute_indicators', 'INDICATOR_KEYS', 'PANEL_KEYS']

K = DiagnosticsKeys
#: Keys always present in ``ConfidenceIndicators`` (all NaN when not computable).
INDICATOR_KEYS = (
    K.KRIGING_VARIANCE, K.SLOPE_OF_REGRESSION, K.KRIGING_EFFICIENCY, K.N_SAMPLES, K.N_HOLES, K.DIST_NEAREST,
    K.DIST_NTH_HOLE, K.LOCAL_SPACING, K.SIM_CV_PANEL, K.DOMAIN_PROBABILITY, K.DOMAIN_ENTROPY,
)
#: Block (panel) support keys added with ``panel`` and ``engine``.
PANEL_KEYS = (K.BLOCK_VARIANCE, 'x_panel_kriging_efficiency', 'x_panel_slope_of_regression')
_ENGINE_POINT_KEYS = (K.KRIGING_VARIANCE, K.KRIGING_EFFICIENCY, K.SLOPE_OF_REGRESSION, K.SUM_OF_WEIGHTS,
                      K.NEGATIVE_WEIGHT_FRACTION, K.N_SAMPLES, K.N_HOLES)
_OPTIONAL_KEYS = (K.SUM_OF_WEIGHTS, K.NEGATIVE_WEIGHT_FRACTION, K.BLOCK_VARIANCE)
_EVIDENCE_ID = REPORT_ITEM_IDS['indicators'][0]
_DISTANCE_CHUNK = 2_000_000   # cell x hole distances held at once (memory knob, not a threshold)


# ---------------------------------------------------------------------------
# result type
# ---------------------------------------------------------------------------

class ConfidenceIndicators(MappingABC):
    """Read-only mapping of per-cell indicator arrays ``(n_cells,)`` plus ``metadata``.

    Arrays are float, NaN where not computed, and not writeable. ``metadata`` holds
    the C6 scalar keys, the populated-cell count, the inputs used and, under
    ``'provenance'``, one record per key (``status``, ``source``, ``support``, and
    ``reason`` when the key is NaN).
    """

    def __init__(self, arrays: Dict[str, np.ndarray], metadata: dict):
        n_cells = None
        frozen = {}
        for key, value in arrays.items():
            if not isinstance(key, str) or not (key in PER_CELL_DIAGNOSTICS or key.startswith('x_')):
                raise ValueError(f"indicator key {key!r} is neither a C6 per-cell key nor prefixed 'x_'")
            value = np.array(value, dtype=float)
            if value.ndim != 1 or (n_cells is not None and len(value) != n_cells):
                raise ValueError(f"indicator {key!r} must be a 1-D (n_cells,) array, got shape {value.shape}")
            n_cells = len(value)
            value.setflags(write=False)
            frozen[key] = value
        self._arrays = frozen
        self.metadata = metadata
        self.n_cells = 0 if n_cells is None else int(n_cells)

    def __getitem__(self, key: str) -> np.ndarray:
        return self._arrays[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._arrays)

    def __len__(self) -> int:
        return len(self._arrays)

    def __repr__(self) -> str:
        return f"ConfidenceIndicators(n_cells={self.n_cells}, available={self.available()})"

    def available(self) -> List[str]:
        """Keys with at least one finite value."""
        return [key for key, value in self._arrays.items() if np.isfinite(value).any()]

    def as_dict(self) -> Dict[str, np.ndarray]:
        """Writeable copies of every array."""
        return {key: value.copy() for key, value in self._arrays.items()}

    def to_evidence(self) -> List[EvidenceItem]:
        provenance = self.metadata.get('provenance', {})
        summaries = {}
        for key, value in self._arrays.items():
            entry = dict(provenance.get(key, {}))
            entry.update(_summary(value))
            summaries[key] = entry
        scalars = {key: self.metadata.get(key) for key in METADATA_DIAGNOSTICS}
        payload = dict(indicators=summaries, populated_cells=self.metadata.get('populated_cells'),
                       n_cells=self.n_cells, domain=self.metadata.get('domain'), inputs=self.metadata.get('inputs'),
                       panels=self.metadata.get('panels'), **scalars)
        available = [key for key in INDICATOR_KEYS if key in self.available()]
        return [EvidenceItem(
            _EVIDENCE_ID, EvidenceKind.DIAGNOSTIC,
            f"Confidence indicators for {self.metadata.get('populated_cells')} populated cells: "
            f"{len(available)} of {len(INDICATOR_KEYS)} available ({', '.join(available) or 'none'}).",
            jsonable(payload),
        )]


@dataclass(frozen=True)
class LocalSpacingOptions:
    """Arguments for ``spacing.local_spacing`` (all required; no defaults).

    Args:
        n_holes: Number of nearest holes averaged per cell.
        plane: ``'xy'``, ``'xz'``, ``'yz'`` or ``None`` (3-D distances).
        point: Hole reference point for ``spacing.hole_reference_points``
            (``'top'``, ``'bottom'`` or ``'mean'``); give this or ``hole_xyz``.
        hole_xyz: ``(n_holes, 3)`` one point per hole, used as is.
    """
    n_holes: int
    plane: Optional[str]
    point: Optional[str] = None
    hole_xyz: Optional[np.ndarray] = None

    def __post_init__(self):
        if (self.point is None) == (self.hole_xyz is None):
            raise ValueError("give exactly one of point= (to derive hole points from samples) or hole_xyz=")


# ---------------------------------------------------------------------------
# main entry point
# ---------------------------------------------------------------------------

def compute_indicators(block_model: 'BlockModel', samples: Any, *,
                       estimate: Any = None, engine: Any = None,
                       realizations: Optional['PropertyRealizations'] = None,
                       domain_ensemble: Optional['DomainEnsembleLike'] = None,
                       panel: Optional[Union['PanelScheme', 'Panels']] = None,
                       domain: Optional[Union['DomainKey', 'DomainGroup']] = None,
                       nth_hole: Optional[int] = None,
                       spacing: Optional[LocalSpacingOptions] = None,
                       metric: Optional[Callable[[np.ndarray], np.ndarray]] = None,
                       density: Optional[Union[float, np.ndarray]] = None) -> ConfidenceIndicators:
    """Per-cell confidence indicators from whatever inputs are given (see the module docstring).

    Args:
        block_model: The ``BlockModel``; arrays follow its flat cell order.
        samples: ``ConditioningData`` (``xyz``/``x, y, z``; ``hole_id`` for hole-based
            indicators) informing the estimate, or ``None``.
        estimate: ``PropertyField`` or mapping of C6 keys to ``n_cells`` arrays.
        engine: ``ConditionalGaussianField`` or a sequence of them.
        realizations: ``PropertyRealizations`` on the block model's cells.
        domain_ensemble: Any ``DomainEnsembleLike``.
        panel: ``PanelScheme`` or ``panels.Panels`` for block-support keys and
            ``sim_cv_panel``.
        domain: Domain key or group of the estimate. Cells without its material are
            NaN; ``None`` keeps all modelled material.
        nth_hole: The ``n`` of ``dist_nth_hole`` (requested when given; needs
            ``samples.hole_id``).
        spacing: ``LocalSpacingOptions`` requesting ``local_spacing``.
        metric: Lag metric for the distances (``(n, 3) -> (n, 3)``).
        density: Overrides the block model's density for panel weights.
    """
    n_cells = block_model.n_cells
    domain = _domain_arg(domain)
    populated = _populated_mask(block_model, domain)
    builder = _Builder(n_cells, populated)
    inputs = dict(samples=samples is not None, estimate=_describe(estimate), engine=_describe(engine),
                  realizations=realizations is not None, domain_ensemble=domain_ensemble is not None,
                  panel=panel is not None, metric=metric is not None)
    metadata: dict = dict(n_cells=n_cells, populated_cells=int(populated.sum()), domain=_domain_record(domain),
                          inputs=inputs, support='point', estimation_method=None, n_features=None,
                          nth_hole=None if nth_hole is None else int(nth_hole), panels=None)

    panels = _resolve_panels(block_model, panel, domain, realizations, density) if panel is not None else None
    if panels is not None:
        metadata['panels'] = panels.to_record()

    engines = _engine_parts(engine, n_cells) if engine is not None else []
    if engines:
        _engine_point(builder, engines, metadata)
        if panels is not None:
            _engine_panel(builder, engines, panels)
    if estimate is not None:
        _estimate_keys(builder, estimate, block_model, metadata)
    _distance_keys(builder, block_model, samples, nth_hole, metric)
    _spacing_key(builder, block_model, samples, spacing)
    _simulation_key(builder, block_model, realizations, panels, domain, density)
    _domain_keys(builder, block_model, domain_ensemble, domain)
    for key in INDICATOR_KEYS:
        builder.ensure(key)
    metadata['provenance'] = builder.provenance
    return ConfidenceIndicators(builder.ordered(), metadata)


# ---------------------------------------------------------------------------
# builder: holds arrays, provenance and the precedence rule
# ---------------------------------------------------------------------------

class _Builder:
    def __init__(self, n_cells: int, populated: np.ndarray):
        self.n_cells = n_cells
        self.populated = populated
        self.arrays: Dict[str, np.ndarray] = {}
        self.provenance: Dict[str, dict] = {}
        self.reasons: Dict[str, List[str]] = {}

    def supplies(self, values: np.ndarray) -> bool:
        return bool(np.isfinite(values[self.populated]).any())

    def offer(self, key: str, values, source: str, **info) -> bool:
        """Set ``key`` from ``source`` unless an earlier source supplied it (precedence by call order)."""
        values = np.asarray(values, dtype=float).reshape(-1)
        if values.shape != (self.n_cells,):
            raise ValueError(f"{source} gives {key!r} with {values.size} values; expected {self.n_cells}")
        if not self.supplies(values):
            self.note(key, f"{source} gives no finite value in the populated cells")
            return False
        if key in self.arrays:
            self.provenance[key].setdefault('also_supplied_by', []).append(source)
            dropped = int(np.count_nonzero(self.populated & np.isnan(self.arrays[key]) & np.isfinite(values)))
            self.provenance[key].setdefault('finite_cells_dropped', {})[source] = dropped
            if dropped:
                warnings.warn(f"{key!r}: {self.provenance[key]['source']} takes precedence, so {dropped} populated "
                              f"cells where it is NaN and {source} is finite stay NaN (precedence is per key, not "
                              f"per cell); pass every engine, or one pre-scattered mapping, to cover them",
                              UserWarning, stacklevel=4)
            return False
        self.arrays[key] = np.where(self.populated, values, np.nan)
        self.provenance[key] = dict(status='computed', source=source, **info)
        return True

    def note(self, key: str, reason: str) -> None:
        self.reasons.setdefault(key, []).append(reason)

    def ensure(self, key: str) -> None:
        if key not in self.arrays:
            self.arrays[key] = np.full(self.n_cells, np.nan)
            reasons = self.reasons.get(key) or ['no input provides it']
            self.provenance[key] = dict(status='unavailable', reason='; '.join(reasons))

    def ordered(self) -> Dict[str, np.ndarray]:
        keys = list(INDICATOR_KEYS) + [k for k in _OPTIONAL_KEYS if k in self.arrays]
        keys += sorted(k for k in self.arrays if k not in keys)
        return {key: self.arrays[key] for key in keys}


# ---------------------------------------------------------------------------
# helpers: domain, panels, engine and estimate
# ---------------------------------------------------------------------------

def _domain_arg(domain):
    from .panels import _domain_arg as panel_domain_arg
    return panel_domain_arg(domain)


def _domain_record(domain):
    from .panels import _domain_record as panel_domain_record
    return panel_domain_record(domain)


def _populated_mask(block_model: 'BlockModel', domain) -> np.ndarray:
    if not block_model.volume_fraction:
        if domain is not None:
            raise ValueError("domain= needs block_model.volume_fraction; it is empty")
        return np.ones(block_model.n_cells, dtype=bool)
    return block_model.domain_volume_fraction(domain) > 0


def _describe(value) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return f"{len(value)} x {type(value[0]).__name__}" if value else 'empty'
    return type(value).__name__


def _has_density(block_model: 'BlockModel', density) -> bool:
    return density is not None or block_model.density is not None or block_model.domain_density is not None


def _resolve_panels(block_model, panel, domain, realizations, density):
    from .panels import PanelScheme, Panels, build_panels

    if isinstance(panel, Panels):
        if panel.n_cells != block_model.n_cells:
            raise ValueError("panel does not match the block model")
        return panel
    if not isinstance(panel, PanelScheme):
        raise TypeError("panel must be a PanelScheme or a Panels instance")
    weight_domain = domain
    if weight_domain is None and realizations is not None and len(realizations.domain_keys):
        weight_domain = tuple(tuple(int(v) for v in key) for key in realizations.domain_keys)
    weighting = 'tonnes' if _has_density(block_model, density) else 'volume'
    return build_panels(block_model, panel, domain=weight_domain, density=density, weighting=weighting)


def _engine_parts(engine, n_cells: int):
    engines = list(engine) if isinstance(engine, (list, tuple)) else [engine]
    if not engines:
        raise ValueError("engine is an empty sequence")
    parts, owner = [], np.full(n_cells, -1)
    for index, item in enumerate(engines):
        embedding = getattr(item, 'embedding', None)
        if embedding is None or not hasattr(item, 'diagnostics_for'):
            raise TypeError("engine must be a ConditionalGaussianField (or a sequence of them)")
        node_indices = np.asarray(embedding.node_indices, dtype=np.int64)
        grid_shape = getattr(embedding, 'grid_shape', None)
        if grid_shape is not None and int(np.prod(grid_shape)) != n_cells:
            raise ValueError(f"engine {index}: embedding grid {tuple(grid_shape)} does not hold the block model's "
                             f"{n_cells} cells")
        if len(node_indices) and (node_indices.min() < 0 or node_indices.max() >= n_cells):
            raise ValueError(f"engine {index}: node_indices fall outside the block model")
        clash = owner[node_indices] >= 0
        if clash.any():
            raise ValueError(f"engine {index} shares {int(clash.sum())} active nodes with engine "
                             f"{int(owner[node_indices][clash][0])}; engines must cover disjoint cells")
        owner[node_indices] = index
        parts.append((item, node_indices))
    return parts


def _scalar_or_mixed(values):
    distinct = []
    for value in values:
        if value not in distinct:
            distinct.append(value)
    return distinct[0] if len(distinct) == 1 else distinct


def _engine_point(builder: _Builder, engines, metadata: dict) -> None:
    full = {key: np.full(builder.n_cells, np.nan) for key in _ENGINE_POINT_KEYS}
    methods, features = [], []
    for item, node_indices in engines:
        diagnostics = item.diagnostics_for(np.arange(len(node_indices)))
        for key in _ENGINE_POINT_KEYS:
            values = diagnostics.get(key, np.full(len(node_indices), np.nan))
            if hasattr(values, 'detach'):
                values = values.detach().cpu().numpy()
            full[key][node_indices] = np.asarray(values, dtype=float)
        methods.append(diagnostics.get(K.ESTIMATION_METHOD))
        features.append(diagnostics.get(K.N_FEATURES))
    method = _scalar_or_mixed(methods)
    metadata['estimation_method'] = method
    metadata['n_features'] = _scalar_or_mixed(features)
    for key in _ENGINE_POINT_KEYS:
        info = dict(support='point', estimation_method=method)
        if key == K.SLOPE_OF_REGRESSION and 'finite_feature_simple_kriging' in np.atleast_1d(method).tolist():
            builder.note(key, 'slope of regression is not informative under simple kriging (engine gives NaN)')
        if key == K.N_HOLES:
            builder.note(key, 'the engine does not know hole ids')
            continue
        builder.offer(key, full[key], 'engine.diagnostics_for', **info)


def _engine_panel(builder: _Builder, engines, panels: 'Panels') -> None:
    out = {key: np.full(builder.n_cells, np.nan) for key in PANEL_KEYS}
    groups_used = 0
    for item, node_indices in engines:
        groups = panels.groups(node_indices, cell_mask=builder.populated)
        chosen = [index for index, group in enumerate(groups) if len(group)]
        if not chosen:
            continue
        selected = [groups[index] for index in chosen]
        _, variance = item.block_moments(selected)
        efficiency = item.kriging_efficiency(selected)
        slope = item.slope_of_regression(selected)
        for group, v, e, s in zip(selected, variance, efficiency, slope):
            cells = node_indices[group]
            out[K.BLOCK_VARIANCE][cells] = v
            out['x_panel_kriging_efficiency'][cells] = e
            out['x_panel_slope_of_regression'][cells] = s
        groups_used += len(selected)
    sources = dict(zip(PANEL_KEYS, ('engine.block_moments', 'engine.kriging_efficiency',
                                    'engine.slope_of_regression')))
    for key in PANEL_KEYS:
        builder.offer(key, out[key], sources[key], support='block', reblock=list(panels.reblock),
                      groups=groups_used, block_weighting='equal weight per active node')


def _flat(values, n_cells: int, what: str) -> np.ndarray:
    if hasattr(values, 'detach'):
        values = values.detach().cpu().numpy()
    values = np.asarray(values, dtype=float)
    if values.size != n_cells:
        raise ValueError(f"{what} has {values.size} values; expected {n_cells} (scatter engine diagnostics over "
                         f"active nodes to the full grid first)")
    return values.reshape(-1)


def _estimate_keys(builder: _Builder, estimate, block_model, metadata: dict) -> None:
    n_cells = builder.n_cells
    is_field = hasattr(estimate, 'values') and hasattr(estimate, 'variance') and not isinstance(estimate, MappingABC)
    if is_field:
        diagnostics = dict(getattr(estimate, 'diagnostics', None) or {})
        source = 'estimate.diagnostics'
    elif isinstance(estimate, MappingABC):
        diagnostics = dict(estimate)
        source = 'estimate'
    else:
        raise TypeError("estimate must be a PropertyField or a mapping of C6 keys to arrays")
    skipped = []
    for key, value in diagnostics.items():
        if key in METADATA_DIAGNOSTICS:
            if metadata.get(key) is None and key != K.NTH_HOLE:
                metadata[key] = value.item() if isinstance(value, np.generic) else value
            continue
        if not (key in PER_CELL_DIAGNOSTICS or str(key).startswith('x_')) or np.ndim(value) == 0 \
                or isinstance(value, MappingABC):
            skipped.append(str(key))
            continue
        try:
            array = _flat(value, n_cells, f"estimate[{key!r}]")
        except (TypeError, ValueError):
            if str(key).startswith('x_'):
                skipped.append(str(key))
                continue
            raise
        support = 'block' if key == K.BLOCK_VARIANCE else diagnostics.get(K.SUPPORT, 'point')
        builder.offer(key, array, source, support=support)
    if is_field:
        builder.offer(K.KRIGING_VARIANCE, _flat(estimate.variance, n_cells, 'estimate.variance'),
                      'estimate.variance', support='point')
    if skipped:
        metadata.setdefault('skipped_estimate_keys', []).extend(skipped)
    method = metadata.get('estimation_method')
    if method is not None and 'simple' in str(method):
        builder.note(K.SLOPE_OF_REGRESSION, 'slope of regression is not informative under simple kriging')


# ---------------------------------------------------------------------------
# helpers: distances, spacing, simulation, domains
# ---------------------------------------------------------------------------

def _sample_xyz(samples) -> np.ndarray:
    from .spacing import _sample_xyz as spacing_sample_xyz
    xyz = spacing_sample_xyz(samples)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"sample coordinates must be (n, 3), got {xyz.shape}")
    return xyz


def _distance_keys(builder: _Builder, block_model, samples, nth_hole, metric) -> None:
    from .extrapolation import nearest_sample_distance

    if nth_hole is not None and (isinstance(nth_hole, (bool, np.bool_)) or not isinstance(nth_hole, (int, np.integer))
                                 or nth_hole < 1):
        raise ValueError(f"nth_hole must be a positive integer, got {nth_hole!r}")
    if samples is None:
        builder.note(K.DIST_NEAREST, 'no samples given')
        builder.note(K.DIST_NTH_HOLE, 'no samples given')
        return
    xyz = _sample_xyz(samples)
    cells = np.flatnonzero(builder.populated)
    distance_kind = 'euclidean' if metric is None else 'metric (isometrised)'
    if len(xyz) == 0:
        builder.note(K.DIST_NEAREST, 'samples are empty')
    elif len(cells):
        full = np.full(builder.n_cells, np.nan)
        full[cells] = nearest_sample_distance(block_model.cell_centers[cells], xyz, metric=metric)
        builder.offer(K.DIST_NEAREST, full, 'samples', distance=distance_kind, n_samples=int(len(xyz)))
    if nth_hole is None:
        builder.note(K.DIST_NTH_HOLE, 'not requested (pass nth_hole=n)')
        return
    hole_id = getattr(samples, 'hole_id', None)
    if hole_id is None:
        raise ValueError("dist_nth_hole needs samples.hole_id; build the samples with ConditioningData(..., hole_id=)")
    hole_id = np.asarray(hole_id)
    if hole_id.shape != (len(xyz),):
        raise ValueError(f"samples.hole_id has shape {hole_id.shape}, expected ({len(xyz)},)")
    holes, inverse = np.unique(hole_id, return_inverse=True)
    inverse = np.asarray(inverse).ravel()
    if nth_hole > len(holes):
        raise ValueError(f"nth_hole={nth_hole} exceeds the {len(holes)} holes in the samples")
    if not len(cells):
        return
    full = np.full(builder.n_cells, np.nan)
    trees = None
    if metric is None:
        from scipy.spatial import cKDTree
        trees = [cKDTree(xyz[inverse == h]) for h in range(len(holes))]
    step = max(1, _DISTANCE_CHUNK // len(holes))
    for start in range(0, len(cells), step):
        chunk = cells[start:start + step]
        points = block_model.cell_centers[chunk]
        per_hole = np.empty((len(chunk), len(holes)))
        for h in range(len(holes)):
            if trees is not None:
                per_hole[:, h] = trees[h].query(points, k=1)[0]
            else:
                per_hole[:, h] = nearest_sample_distance(points, xyz[inverse == h], metric=metric)
        full[chunk] = np.partition(per_hole, nth_hole - 1, axis=1)[:, nth_hole - 1]
    builder.offer(K.DIST_NTH_HOLE, full, 'samples', distance=distance_kind, nth_hole=int(nth_hole),
                  n_holes=int(len(holes)), hole_distance='distance to the nearest sample of each hole')


def _spacing_key(builder: _Builder, block_model, samples, spacing: Optional[LocalSpacingOptions]) -> None:
    from . import spacing as spacing_module

    if spacing is None:
        builder.note(K.LOCAL_SPACING, 'not requested (pass spacing=LocalSpacingOptions(...))')
        return
    if not isinstance(spacing, LocalSpacingOptions):
        raise TypeError("spacing must be a LocalSpacingOptions")
    if spacing.hole_xyz is not None:
        hole_xyz = np.asarray(spacing.hole_xyz, dtype=float)
        point = 'given hole_xyz'
    else:
        if samples is None:
            raise ValueError("local_spacing with point= needs samples (with hole_id)")
        _, hole_xyz = spacing_module.hole_reference_points(samples, point=spacing.point)
        point = spacing.point
    values = spacing_module.local_spacing(block_model, hole_xyz, n_holes=spacing.n_holes, plane=spacing.plane)
    builder.offer(K.LOCAL_SPACING, values, 'spacing.local_spacing', n_holes=int(spacing.n_holes),
                  plane=spacing.plane, hole_point=point, n_hole_points=int(len(hole_xyz)),
                  scale_note='mean cell-to-hole distance, about 0.7-0.75 x a square grid spacing for n_holes=4')


def _simulation_key(builder: _Builder, block_model, realizations, panels, domain, density) -> None:
    if realizations is None:
        builder.note(K.SIM_CV_PANEL, 'no realizations given')
        return
    values = np.asarray(realizations.values, dtype=float)
    if values.ndim != 2 or values.shape[1] != builder.n_cells:
        raise ValueError(f"realizations have shape {values.shape}; expected (n_realizations, {builder.n_cells})")
    if values.shape[0] < 2:
        builder.note(K.SIM_CV_PANEL, 'fewer than two realizations')
        return
    info = dict(n_realizations=int(values.shape[0]), ddof=1,
                distinct_seeds=sorted({int(s) for s in np.asarray(realizations.seeds).ravel()}))
    if panels is None:
        mean = _cellwise_mean(values)
        std = _cellwise_std(values, mean)
        with np.errstate(invalid='ignore', divide='ignore'):
            cv = np.where(mean != 0, std / np.abs(np.where(mean != 0, mean, 1.)), np.nan)
        builder.offer('x_sim_cv_cell', cv, 'realizations', support='point (cell centre)', **info)
        builder.note(K.SIM_CV_PANEL, 'no panel given (sim_cv_panel is a panel quantity; the per-cell CV is in '
                                     'x_sim_cv_cell)')
        return
    else:
        from .panels import panel_means
        means, _, covered, _ = panel_means(values, panels)
        panel_mean = means.mean(axis=0)
        panel_std = means.std(axis=0, ddof=1)
        mean, std = panels.broadcast(panel_mean), panels.broadcast(panel_std)
        extra = dict(reblock=list(panels.reblock), panel_weighting=panels.weighting,
                     panels_without_coverage=int(np.sum(covered == 0)))
    with np.errstate(invalid='ignore', divide='ignore'):
        cv = np.where(mean != 0, std / np.abs(np.where(mean != 0, mean, 1.)), np.nan)
    if not builder.offer(K.SIM_CV_PANEL, cv, 'realizations', support='panel', **info, **extra):
        builder.note(K.SIM_CV_PANEL, 'realizations do not populate the requested cells')


def _cellwise_mean(values: np.ndarray) -> np.ndarray:
    present = ~np.isnan(values)
    count = present.sum(axis=0)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(count > 0, np.where(present, values, 0.).sum(axis=0) / np.maximum(count, 1), np.nan)


def _cellwise_std(values: np.ndarray, mean: np.ndarray) -> np.ndarray:
    present = ~np.isnan(values)
    count = present.sum(axis=0)
    centred = np.where(present, values - mean, 0.)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(count > 1, np.sqrt((centred ** 2).sum(axis=0) / np.maximum(count - 1, 1)), np.nan)


def _domain_keys(builder: _Builder, block_model, ensemble, domain) -> None:
    if ensemble is None:
        builder.note(K.DOMAIN_PROBABILITY, 'no domain ensemble given')
        builder.note(K.DOMAIN_ENTROPY, 'no domain ensemble given')
        return
    lith = np.asarray(ensemble.lith)
    if lith.ndim != 2 or lith.shape[1] != builder.n_cells:
        raise ValueError(f"domain_ensemble.lith has shape {lith.shape}; expected (n_realizations, {builder.n_cells})")
    n_real = int(lith.shape[0])
    fault = getattr(ensemble, 'fault', None)
    if domain is not None and fault is None:
        keys = list(domain) if isinstance(domain[0], tuple) else [domain]
        lith_ids = sorted({int(key[0]) for key in keys})
        probability = np.isin(lith, lith_ids).mean(axis=0)
        method = f"fraction of realizations with lith in {lith_ids} (ensemble has no fault blocks)"
    elif domain is not None:
        probability = ensemble.probability(domain)
        method = 'ensemble.probability(domain)'
    else:
        member = lith == np.asarray(block_model.lith)[None, :]
        if fault is not None:
            member &= np.asarray(fault) == np.asarray(block_model.fault)[None, :]
            method = "fraction of realizations with the cell's block-model (lith, fault) domain"
        else:
            method = "fraction of realizations with the cell's block-model lith (ensemble has no fault blocks)"
        probability = member.mean(axis=0)
    builder.offer(K.DOMAIN_PROBABILITY, probability, 'domain_ensemble', method=method, n_realizations=n_real)
    builder.offer(K.DOMAIN_ENTROPY, ensemble.entropy(), 'domain_ensemble.entropy', units='nats',
                  n_realizations=n_real)


def _summary(values: np.ndarray) -> dict:
    finite = values[np.isfinite(values)]
    if not finite.size:
        return dict(n_finite=0)
    return dict(n_finite=int(finite.size), min=float(finite.min()), median=float(np.median(finite)),
                max=float(finite.max()))
