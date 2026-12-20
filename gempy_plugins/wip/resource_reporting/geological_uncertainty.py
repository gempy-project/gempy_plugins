"""Geological-domain ensembles (owner: B3).

Contract C5 (``contracts.DomainEnsembleLike``): a plain ``(n_realizations, n_cells)``
lith array (and optional fault array) in flat grid order. gempy_probability is one
optional producer (``require_gempy_probability``). Perturbed ensembles must honour
logged contacts; how sample domains are treated per realization is an explicit,
recorded option (``sample_domains='reassign'`` or ``'logged'``).

Producers:

* ``DomainEnsemble.from_lith_blocks``: stack lith (and fault) blocks computed elsewhere.
* ``run_perturbed_ensemble``: copy a GemPy model, apply a user perturbation of its
  inputs (for example ``surface_point_jitter``), recompute and record the seeds. Rows
  of surface points that are logged drillhole contacts can be kept fixed with
  ``fixed_surface_points``.
* ``from_gempy_probability``: lith blocks computed from gempy_probability samples.
  The conversion itself is plain numpy, so it works without gempy_probability;
  ``cross_check_with_gempy_probability`` compares against that package's own field
  statistics and is the only function that imports it.

The ensemble describes alternative geological interpretations; it is evidence for
the Competent Person, not a decision. No thresholds are applied here: quantile levels
and cell volumes are required arguments.
"""
from __future__ import annotations

import copy
import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .contracts import REPORT_ITEM_IDS, EvidenceItem, EvidenceKind

if TYPE_CHECKING:
    import gempy as gp
    from gempy_plugins.property_estimation.domains import DomainGroup, DomainKey

__all__ = ['DomainEnsemble', 'SAMPLE_DOMAIN_OPTIONS', 'run_perturbed_ensemble', 'surface_point_jitter',
           'from_gempy_probability', 'cross_check_with_gempy_probability']

SAMPLE_DOMAIN_OPTIONS = ('reassign', 'logged')
_EVIDENCE_IDS = REPORT_ITEM_IDS['geological_uncertainty.DomainEnsemble']
_INTEGER_TOLERANCE = 1e-6  # numerical tolerance for float-coded lith ids, not a modelling threshold


@dataclass
class DomainEnsemble:
    """Ensemble of geological-domain realizations on one grid (contract C5).

    Args:
        lith: int ``(n_realizations, n_cells)`` lith_block ids in the flat grid order
            (``geo_model.grid.regular_grid.values``). Float arrays holding integral
            values (as produced by some samplers) are rounded to int.
        fault: Matching fault-block ids, or ``None`` for a single fault block
            (equivalent to fault block 0 everywhere).
        metadata: Provenance: ``producer``, ``seed``/``seeds``, ``sample_domains``,
            ``perturbation``, ``cell_volume`` (m3) and so on. ``to_evidence`` reads it.

    Every id in ``lith`` is a category, including any id a producer uses for "no
    material" (for example above topography).
    """
    lith: np.ndarray                       # int (n_realizations, n_cells)
    fault: Optional[np.ndarray] = None     # int (n_realizations, n_cells) or None
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        self.lith = _as_int_array(self.lith, 'lith')
        if self.lith.ndim != 2:
            raise ValueError(f"lith must be 2-D (n_realizations, n_cells); got shape {self.lith.shape}")
        if self.lith.shape[0] == 0:
            raise ValueError("A DomainEnsemble needs at least one realization")
        if self.fault is not None:
            self.fault = _as_int_array(self.fault, 'fault')
            if self.fault.shape != self.lith.shape:
                raise ValueError(f"fault shape {self.fault.shape} differs from lith shape {self.lith.shape}")
        if self.metadata is None:
            self.metadata = {}

    @property
    def n_realizations(self) -> int:
        return int(self.lith.shape[0])

    @property
    def n_cells(self) -> int:
        return int(self.lith.shape[1])

    # ------------------------------------------------------------------
    # frequencies
    # ------------------------------------------------------------------

    @property
    def lith_ids(self) -> np.ndarray:
        """Sorted lith ids present in any realization."""
        return np.unique(self.lith)

    def _fault_or_zero(self) -> np.ndarray:
        return np.zeros_like(self.lith) if self.fault is None else self.fault

    def domain_keys(self) -> List['DomainKey']:
        """Sorted ``(lith_id, fault_block_id)`` keys present in any realization."""
        pairs = np.unique(np.stack([self.lith.ravel(), self._fault_or_zero().ravel()], axis=-1), axis=0)
        return [(int(lith_id), int(fault_id)) for lith_id, fault_id in pairs]

    def probability(self, group: Union['DomainKey', 'DomainGroup', int]) -> np.ndarray:
        """Per-cell frequency ``(n_cells,)`` of a domain key/group (or a bare lith id).

        * a bare ``int`` lith id counts that lith in any fault block;
        * a ``DomainKey`` ``(lith_id, fault_block_id)`` counts that pair (with
          ``fault=None`` every cell is in fault block 0);
        * a ``DomainGroup`` (tuple of keys) counts the union of its keys.

        Several lith ids across all fault blocks are a group of keys, not a tuple of
        ints: ``(1, 2)`` is read as the key lith 1, fault block 1.
        """
        return self._membership(group).mean(axis=0)

    def _membership(self, group) -> np.ndarray:
        if isinstance(group, (int, np.integer)) and not isinstance(group, bool):
            return self.lith == int(group)
        keys = _as_keys(group)
        fault = self._fault_or_zero()
        member = np.zeros(self.lith.shape, dtype=bool)
        for lith_id, fault_id in keys:
            member |= (self.lith == lith_id) & (fault == fault_id)
        return member

    def lith_probabilities(self) -> Tuple[np.ndarray, np.ndarray]:
        """``(lith_ids, p)`` with ``p`` of shape ``(n_lith, n_cells)``; columns sum to 1."""
        ids = self.lith_ids
        return ids, np.stack([(self.lith == lith_id).mean(axis=0) for lith_id in ids])

    def domain_probabilities(self) -> Tuple[List['DomainKey'], np.ndarray]:
        """``(keys, p)`` with ``p`` of shape ``(n_keys, n_cells)``; columns sum to 1."""
        keys = self.domain_keys()
        return keys, np.stack([self.probability(key) for key in keys])

    def entropy(self, *, by: str = 'lith') -> np.ndarray:
        """Per-cell information entropy (natural log) of lith frequencies ``(n_cells,)``.

        ``by='lith'`` (the contract) uses lith frequencies; ``by='domain'`` uses the
        ``(lith, fault block)`` frequencies, which also reflects fault-position
        uncertainty. 0 where every realization agrees; ``log(k)`` for k equally
        frequent outcomes.
        """
        if by == 'lith':
            _, p = self.lith_probabilities()
        elif by == 'domain':
            _, p = self.domain_probabilities()
        else:
            raise ValueError(f"by must be 'lith' or 'domain'; got {by!r}")
        with np.errstate(divide='ignore', invalid='ignore'):
            terms = np.where(p > 0, -p * np.log(np.where(p > 0, p, 1.)), 0.)
        return np.maximum(terms.sum(axis=0), 0.)  # avoid -0.0

    @property
    def most_likely(self) -> np.ndarray:
        """Most frequent lith id per cell ``(n_cells,)``; ties go to the smallest id."""
        ids, p = self.lith_probabilities()
        return ids[np.argmax(p, axis=0)]  # argmax returns the first (smallest-id) maximum

    def most_likely_probability(self) -> np.ndarray:
        """Frequency of the most likely lith per cell ``(n_cells,)``."""
        return self.lith_probabilities()[1].max(axis=0)

    def diagnostics(self, group: Union['DomainKey', 'DomainGroup', int]) -> Dict[str, np.ndarray]:
        """C6 per-cell diagnostics for an estimated domain: ``domain_probability``, ``domain_entropy``."""
        from .contracts import DiagnosticsKeys
        return {DiagnosticsKeys.DOMAIN_PROBABILITY: self.probability(group),
                DiagnosticsKeys.DOMAIN_ENTROPY: self.entropy()}

    # ------------------------------------------------------------------
    # volumes and samples
    # ------------------------------------------------------------------

    def domain_volumes(self, cell_volume, *, groups: Optional[Sequence] = None) -> Dict[Any, np.ndarray]:
        """Volume (m3) of each domain in each realization: ``{group: (n_realizations,)}``.

        Args:
            cell_volume: Scalar or ``(n_cells,)`` volume per cell in m3 (required; for
                example ``dx * dy * dz`` of the regular grid, or a per-cell modelled
                volume that is 0 above topography).
            groups: Keys, groups or bare lith ids to report. Default: every present key.
        """
        weights = _cell_volume(cell_volume, self.n_cells)
        groups = self.domain_keys() if groups is None else list(groups)
        return {_hashable(g): (self._membership(g) * weights).sum(axis=1) for g in groups}

    def domain_volume_intervals(self, cell_volume, *, quantiles: Sequence[float],
                                groups: Optional[Sequence] = None) -> Dict[Any, Dict[str, Any]]:
        """Per-domain spread of volume over the realizations.

        Returns ``{group: {'mean', 'std', 'min', 'max', 'quantiles': {q: volume}}}`` in
        m3. ``quantiles`` (levels in [0, 1]) are required: the interval width to report
        is the CP's choice.
        """
        levels = np.asarray(quantiles, dtype=float).ravel()
        if levels.size == 0 or np.any(~np.isfinite(levels)) or np.any((levels < 0) | (levels > 1)):
            raise ValueError("quantiles must be a non-empty sequence of levels in [0, 1]")
        out = {}
        for group, volumes in self.domain_volumes(cell_volume, groups=groups).items():
            out[group] = dict(mean=float(volumes.mean()), std=float(volumes.std()), min=float(volumes.min()),
                              max=float(volumes.max()),
                              quantiles={float(q): float(v) for q, v in zip(levels, np.quantile(volumes, levels))})
        return out

    def lith_at(self, cell_index) -> np.ndarray:
        """Lith id of the given flat cells in every realization ``(n_realizations, n_samples)``.

        With ``sample_domains='reassign'`` consumers take each sample's domain from
        this array, per realization.
        """
        return self.lith[:, np.asarray(cell_index, dtype=int)]

    def logged_mismatch(self, cell_index, logged_lith) -> np.ndarray:
        """Count, per realization, of samples whose cell lith differs from the logged lith ``(n_realizations,)``.

        A non-zero count means that realization contradicts the drillhole log at cell
        resolution; with ``sample_domains='logged'`` this should be reported.
        """
        logged = np.asarray(logged_lith).ravel()
        cells = self.lith_at(cell_index)
        if cells.shape[1] != logged.size:
            raise ValueError("cell_index and logged_lith must have the same length")
        return (cells != logged[None, :]).sum(axis=1)

    # ------------------------------------------------------------------
    # construction
    # ------------------------------------------------------------------

    @classmethod
    def from_lith_blocks(cls, lith_blocks: Sequence[np.ndarray], fault_blocks: Optional[Sequence[np.ndarray]] = None,
                         *, metadata: Optional[dict] = None) -> 'DomainEnsemble':
        """Stack per-realization blocks (flat or shaped like the grid resolution, C order)."""
        lith = _stack_blocks(lith_blocks, 'lith_blocks')
        fault = None if fault_blocks is None else _stack_blocks(fault_blocks, 'fault_blocks')
        meta = dict(metadata or {})
        meta.setdefault('producer', 'lith_blocks')
        return cls(lith=lith, fault=fault, metadata=meta)

    # ------------------------------------------------------------------
    # evidence
    # ------------------------------------------------------------------

    def to_evidence(self) -> List[EvidenceItem]:
        """One item per ID in ``REPORT_ITEM_IDS['geological_uncertainty.DomainEnsemble']``.

        ``domain_volume_range_m3`` multiplies the scalar ``cell_volume`` by cell counts
        over every id in the ensemble, so it includes any 'no material' id (cells above
        topography); ignore that entry or pass an ensemble without such cells.
        """
        meta = self.metadata
        lith_entropy = self.entropy()
        disagreement = self.most_likely_probability() < 1.  # cells where realizations differ
        payload: Dict[str, Any] = dict(
            producer=str(meta.get('producer', 'arrays')),
            n_realizations=self.n_realizations,
            n_cells=self.n_cells,
            lith_ids=[int(i) for i in self.lith_ids],
            domain_keys=[list(k) for k in self.domain_keys()],
            has_fault_blocks=self.fault is not None,
            entropy_base='e',
            mean_lith_entropy=float(lith_entropy.mean()),
            max_lith_entropy=float(lith_entropy.max()),
            fraction_cells_with_disagreement=float(disagreement.mean()),
        )
        for key in ('seed', 'seed_scheme', 'sample_domains', 'perturbation', 'n_fixed_surface_points',
                    'engine', 'source_model'):
            if key in meta:
                payload[key] = _small_jsonable(meta[key])
        if 'cell_volume' in meta and np.ndim(meta['cell_volume']) == 0:
            payload['cell_volume_m3'] = float(meta['cell_volume'])
            payload['domain_volume_range_m3'] = [
                dict(domain=list(key), min=float(v.min()), mean=float(v.mean()), max=float(v.max()))
                for key, v in self.domain_volumes(meta['cell_volume']).items()]
        producer = payload['producer']
        summary = (f"{self.n_realizations} alternative geological realizations ({producer}); "
                   f"per-cell domain frequency and entropy recorded")
        return [EvidenceItem(item_id=item_id, kind=EvidenceKind.DIAGNOSTIC, summary=summary, payload=payload)
                for item_id in _EVIDENCE_IDS]


# ----------------------------------------------------------------------
# perturbed-input runner
# ----------------------------------------------------------------------

def run_perturbed_ensemble(geo_model: 'gp.data.GeoModel', perturb_fn: Callable[['gp.data.GeoModel', np.random.Generator], None],
                           n_realizations: int, *, seed: int, sample_domains: str,
                           fixed_surface_points=None, engine_config=None) -> DomainEnsemble:
    """Recompute ``geo_model`` ``n_realizations`` times after ``perturb_fn(model_copy, rng)``.

    Each realization starts from a fresh deep copy of ``geo_model`` (perturbations never
    accumulate and the input model is left untouched), calls ``perturb_fn`` on the copy
    with its own generator, recomputes it with gempy and keeps the dense-grid
    ``lith_block``/``fault_block``.

    Args:
        geo_model: GemPy model with a regular (dense) grid.
        perturb_fn: Mutates the copy in place, e.g. ``surface_point_jitter(sigma)``.
        n_realizations: Number of realizations (positive int).
        seed: Base seed. Realization ``r`` uses
            ``np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(r,)))``, the
            ``r``-th child of ``SeedSequence(seed).spawn``, so it does not depend on
            ``n_realizations``. Recorded in ``metadata``.
        sample_domains: How downstream consumers treat sample domains per realization,
            recorded in ``metadata`` (the runner does not change samples):
            ``'reassign'`` re-derives each sample's domain from each realization
            (``DomainEnsemble.lith_at``); ``'logged'`` keeps the logged domain in every
            realization, so the ensemble should honour the logged contacts (use
            ``fixed_surface_points`` and report ``DomainEnsemble.logged_mismatch``).
            ``'logged'`` without ``fixed_surface_points`` emits a ``UserWarning``,
            because realizations can then contradict the logs; it is not an error,
            since fixed contacts cannot guarantee zero mismatches at cell resolution.
        fixed_surface_points: Rows of ``geo_model.surface_points_copy`` (int indices or
            a bool mask, in that table's order) that are logged drillhole contacts.
            After ``perturb_fn`` their X/Y/Z are restored to the original values, so
            every realization interpolates through the logged contacts. ``perturb_fn``
            must not add or remove surface points when this is set.
        engine_config: ``gp.data.GemPyEngineConfig`` for the recomputation. ``None``
            uses numpy, float64, CPU (gempy's own default is the PyTorch backend).

    Returns:
        ``DomainEnsemble`` with ``metadata`` holding ``producer``, ``seed``, ``seeds``,
        ``seed_scheme``, ``sample_domains``, ``perturbation``, ``n_fixed_surface_points``,
        ``cell_volume``, ``resolution`` and ``engine``.
    """
    import gempy as gp

    if isinstance(n_realizations, bool) or not isinstance(n_realizations, (int, np.integer)) or n_realizations < 1:
        raise ValueError(f"n_realizations must be a positive int; got {n_realizations!r}")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed must be an int; got {seed!r}")
    if sample_domains not in SAMPLE_DOMAIN_OPTIONS:
        raise ValueError(f"sample_domains must be one of {SAMPLE_DOMAIN_OPTIONS}; got {sample_domains!r}")
    if not callable(perturb_fn):
        raise TypeError("perturb_fn must be callable as perturb_fn(model_copy, rng)")
    if sample_domains == 'logged' and fixed_surface_points is None:
        warnings.warn("sample_domains='logged' without fixed_surface_points: realizations are not tied to the "
                      "logged contacts and can contradict the logs; pass fixed_surface_points and report "
                      "DomainEnsemble.logged_mismatch", UserWarning, stacklevel=2)

    regular_grid = geo_model.grid.regular_grid
    resolution = tuple(int(r) for r in regular_grid.resolution)
    n_cells = int(np.prod(resolution))
    original_points = geo_model.surface_points_copy.data.copy()
    fixed_rows = _fixed_rows(fixed_surface_points, len(original_points))
    if engine_config is None:
        engine_config = gp.data.GemPyEngineConfig(backend=gp.data.AvailableBackends.numpy, dtype='float64',
                                                  use_gpu=False)

    lith_blocks, fault_blocks = [], []
    for realization in range(int(n_realizations)):
        rng = np.random.default_rng(np.random.SeedSequence(int(seed), spawn_key=(realization,)))
        model = copy.deepcopy(geo_model)
        perturb_fn(model, rng)
        if fixed_rows is not None:
            _restore_rows(gp, model, original_points, fixed_rows)
        gp.compute_model(model, engine_config=engine_config)
        raw = model.solutions.raw_arrays
        lith = np.asarray(raw.lith_block).ravel()
        if lith.size != n_cells:
            raise ValueError(f"lith_block has {lith.size} values but the regular grid has {n_cells} cells; "
                             "run_perturbed_ensemble needs a dense regular grid")
        fault = getattr(raw, 'fault_block', None)
        fault = np.zeros(n_cells, dtype=int) if fault is None else np.asarray(fault).ravel()
        lith_blocks.append(lith)
        fault_blocks.append(fault)

    metadata = dict(
        producer='run_perturbed_ensemble',
        seed=int(seed),
        seeds=[int(seed)] * int(n_realizations),
        seed_scheme='np.random.SeedSequence(seed, spawn_key=(realization,))',
        sample_domains=sample_domains,
        perturbation=getattr(perturb_fn, 'description', None) or getattr(perturb_fn, '__qualname__', repr(perturb_fn)),
        n_fixed_surface_points=0 if fixed_rows is None else int(fixed_rows.size),
        cell_volume=float(np.prod([regular_grid.dx, regular_grid.dy, regular_grid.dz])),
        resolution=list(resolution),
        engine=dict(backend=str(getattr(engine_config.backend, 'name', engine_config.backend)),
                    dtype=str(engine_config.dtype)),
        source_model=str(getattr(getattr(geo_model, 'meta', None), 'name', '')),
    )
    return DomainEnsemble.from_lith_blocks(lith_blocks, fault_blocks, metadata=metadata)


def surface_point_jitter(sigma, *, elements: Optional[Sequence[str]] = None) -> Callable:
    """Perturbation that adds independent Gaussian noise to surface-point coordinates.

    Args:
        sigma: Standard deviation in m, a scalar (same for X, Y, Z) or ``(3,)`` per
            axis. Required: the size of the input uncertainty is the modeller's choice.
            Use 0 on an axis to leave it unchanged.
        elements: Names of structural elements to jitter; ``None`` jitters every point.

    Returns:
        ``perturb_fn(model, rng)`` for ``run_perturbed_ensemble``, carrying a
        ``description`` for the run metadata.
    """
    sigma = np.broadcast_to(np.asarray(sigma, dtype=float), (3,)).copy()
    if np.any(~np.isfinite(sigma)) or np.any(sigma < 0):
        raise ValueError("sigma must be finite and non-negative")
    names = None if elements is None else [str(e) for e in elements]

    def perturb(model, rng: np.random.Generator) -> None:
        import gempy as gp
        points = model.surface_points_copy
        rows = np.arange(len(points.data))
        if names is not None:
            ids = [points.name_id_map[name] for name in names]
            rows = np.flatnonzero(np.isin(points.data['id'], ids))
        noise = rng.normal(size=(rows.size, 3)) * sigma
        gp.modify_surface_points(model, slice=rows, X=points.data['X'][rows] + noise[:, 0],
                                 Y=points.data['Y'][rows] + noise[:, 1], Z=points.data['Z'][rows] + noise[:, 2])

    perturb.description = dict(kind='surface_point_jitter', sigma_m=sigma.tolist(), elements=names)
    return perturb


# ----------------------------------------------------------------------
# gempy_probability adapter (optional dependency)
# ----------------------------------------------------------------------

def from_gempy_probability(lith_samples: np.ndarray, *, metadata: Optional[dict] = None) -> DomainEnsemble:
    """Adapter for lith blocks produced via gempy_probability (optional dependency).

    gempy_probability's predictive runs return Pyro sites, not lith blocks; recompute
    the model for each posterior draw (as its ``OnlineProbability`` loop does) and pass
    the stacked blocks here. Accepted inputs: an array or torch tensor of shape
    ``(n_realizations, n_cells)``, ``(chains, draws, n_cells)`` or
    ``(n_realizations, nx, ny, nz)``, or a sequence of per-draw blocks. Float-coded ids
    are rounded, as gempy_probability's ``probability`` does.

    The conversion is plain numpy and does not import gempy_probability; use
    ``cross_check_with_gempy_probability`` to compare with that package's statistics.
    """
    if isinstance(lith_samples, (list, tuple)):
        array = np.stack([_to_numpy(block).ravel() for block in lith_samples])
    else:
        array = _to_numpy(lith_samples)
        if array.ndim == 3:
            array = array.reshape(-1, array.shape[-1])  # (chains, draws, n_cells)
        elif array.ndim == 4:
            array = array.reshape(array.shape[0], -1)  # (n_realizations, nx, ny, nz), C order
        elif array.ndim != 2:
            raise ValueError(f"lith_samples must have 2, 3 or 4 dimensions; got shape {array.shape}")
    meta = dict(metadata or {})
    meta.setdefault('producer', 'gempy_probability')
    return DomainEnsemble(lith=array, metadata=meta)


def cross_check_with_gempy_probability(ensemble: DomainEnsemble) -> Dict[str, float]:
    """Compare lith probabilities and entropy with ``gempy_probability.modules.fields``.

    Requires gempy_probability. Returns the maximum absolute differences
    (``probability``, ``entropy``); its entropy is evaluated with base e to match.
    """
    from gempy_plugins.optional_dependencies import require_gempy_probability
    require_gempy_probability()
    from gempy_probability.modules.fields import fields

    ids, ours = ensemble.lith_probabilities()
    theirs = np.asarray(fields.probability(ensemble.lith.astype(float)))
    entropy = np.asarray(fields.information_entropy(theirs, base=np.e))
    return dict(probability=float(np.max(np.abs(theirs - ours))),
                entropy=float(np.max(np.abs(entropy - ensemble.entropy()))))


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------

def _to_numpy(value) -> np.ndarray:
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _as_int_array(values, name: str) -> np.ndarray:
    array = _to_numpy(values)
    if np.issubdtype(array.dtype, np.integer):
        return array
    if array.dtype == bool:
        return array.astype(np.int64)
    array = array.astype(float)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains NaN or inf; every cell needs an integer id")
    rounded = np.round(array)
    if np.max(np.abs(array - rounded), initial=0.) > _INTEGER_TOLERANCE:
        raise ValueError(f"{name} must hold integer ids")
    return rounded.astype(np.int64)


def _stack_blocks(blocks, name: str) -> np.ndarray:
    if isinstance(blocks, np.ndarray) and blocks.ndim == 2:
        return blocks
    flat = [_to_numpy(block).ravel() for block in blocks]
    if not flat:
        raise ValueError(f"{name} is empty")
    if len({b.size for b in flat}) != 1:
        raise ValueError(f"every block in {name} must have the same number of cells")
    return np.stack(flat)


def _as_keys(group) -> List[Tuple[int, int]]:
    items = tuple(group)
    if len(items) == 0:
        raise ValueError("Empty domain group")
    if all(isinstance(v, (int, np.integer)) for v in items):
        if len(items) != 2:
            raise ValueError(f"A DomainKey is (lith_id, fault_block_id); got {group!r}")
        return [(int(items[0]), int(items[1]))]
    keys = []
    for key in items:
        key = tuple(key)
        if len(key) != 2 or not all(isinstance(v, (int, np.integer)) for v in key):
            raise ValueError(f"A DomainGroup is a tuple of (lith_id, fault_block_id) keys; got {group!r}")
        keys.append((int(key[0]), int(key[1])))
    return keys


def _hashable(group):
    """Dictionary key for a bare lith id, a ``DomainKey`` or a ``DomainGroup``."""
    if isinstance(group, (int, np.integer)):
        return int(group)
    keys = _as_keys(group)
    is_bare_key = all(isinstance(v, (int, np.integer)) for v in tuple(group))
    return keys[0] if is_bare_key else tuple(keys)


def _cell_volume(cell_volume, n_cells: int) -> np.ndarray:
    volume = np.asarray(cell_volume, dtype=float)
    if volume.ndim == 0:
        volume = np.full(n_cells, float(volume))
    if volume.shape != (n_cells,):
        raise ValueError(f"cell_volume must be a scalar or have shape ({n_cells},)")
    if np.any(~np.isfinite(volume)) or np.any(volume < 0):
        raise ValueError("cell_volume must be finite and non-negative")
    return volume


def _fixed_rows(fixed, n_points: int) -> Optional[np.ndarray]:
    if fixed is None:
        return None
    fixed = np.asarray(fixed)
    if fixed.dtype == bool:
        if fixed.shape != (n_points,):
            raise ValueError(f"fixed_surface_points mask must have shape ({n_points},)")
        return np.flatnonzero(fixed)
    rows = np.unique(fixed.astype(int).ravel())
    if rows.size and (rows.min() < 0 or rows.max() >= n_points):
        raise ValueError(f"fixed_surface_points indices must be in [0, {n_points})")
    return rows


def _restore_rows(gp, model, original_points: np.ndarray, rows: np.ndarray) -> None:
    current = model.surface_points_copy.data
    if len(current) != len(original_points):
        raise ValueError("perturb_fn changed the number of surface points; fixed_surface_points cannot be restored")
    if rows.size == 0:
        return
    gp.modify_surface_points(model, slice=rows, X=original_points['X'][rows], Y=original_points['Y'][rows],
                             Z=original_points['Z'][rows])


def _small_jsonable(value):
    """Keep evidence payloads small: scalars, short lists and dicts of those."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist() if value.size <= 16 else f"array{value.shape}"
    if isinstance(value, dict):
        return {str(k): _small_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_small_jsonable(v) for v in value] if len(value) <= 16 else f"list[{len(value)}]"
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return repr(value)
