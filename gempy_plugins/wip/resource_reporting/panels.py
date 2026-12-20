"""Panels (groups of cells) and panel intervals from property realizations (wip; owner: C1).

A *panel* is a group of block-model cells, larger than a cell, over which grade is
averaged: for example the volume mined in a period. Cell-centre values have point
support; a panel average has a lower variance, so intervals for a statement or a
mining period are computed on panels, never read off per-cell spreads.

Not a compliance tool. The panel size, the interval level and how the intervals are
used remain the Competent Person's choice; nothing here carries a default size or
level.

Panel schemes
-------------
``PanelScheme(reblock=(i, j, k))`` groups ``i x j x k`` cells, counted from the grid
origin (cell ``(0, 0, 0)``); panels at the far edges may hold fewer cells.
``PanelScheme(target_tonnes=T)`` picks a reblock for you, deterministically:

* candidate panels are roughly equidimensional in metres: for ``L = m * min(dx, dy,
  dz)`` (``m = 1, 2, ...``), the factors are ``clip(round(L / d), 1, n)`` per axis;
* for each candidate, the median tonnage of the panels that hold material is
  computed;
* the candidate whose median is closest to ``T`` wins (ties go to the smaller panel).

The resolved reblock, the median tonnage and the target are recorded in
``Panels.metadata``.

Weights
-------
Each cell is weighted by the tonnes of the requested domain in it,
``tonnage.cell_tonnes(block_model, domain=..., density=...)``, so a contact cell that is
partly inside the domain counts only for its share. ``weighting='volume'`` uses
``cell_volume * volume_fraction`` instead (for diagnostics when no density exists; it
is recorded). A panel holds the cells with a positive weight; cells with zero weight
get ``panel_id == -1``.

Realizations and missing values
-------------------------------
A cell that is NaN in the realizations (outside the simulated domain) is left out of
its panel: its tonnes are reported as ``uncovered_tonnes`` and the panel mean is the
weighted mean over the covered cells. The NaN pattern must be the same in every
realization (``ValueError`` otherwise), so every realization averages the same cells.

Panel intervals
---------------
``panel_intervals`` returns, per panel, the mean over realizations of the
tonnage-weighted panel grade, the empirical ``(1 - level) / 2`` and ``(1 + level) / 2``
quantiles (``numpy.quantile``, method ``'linear'``), the relative half-width
``(hi - lo) / (2 |mean|)`` and the same for contained content (tonnes x grade, in
``t x <grade unit>``; convert with the grade unit, e.g. divide by 100 for ``%``).
These intervals carry only the uncertainty the realizations carry: the variogram,
the geological model and the domain boundaries are fixed unless the realizations
vary them. Evidence: ``T1-4.4(i)`` (``contracts.REPORT_ITEM_IDS['indicators']``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Optional, Sequence, Tuple, Union

import numpy as np

from .contracts import REPORT_ITEM_IDS, EvidenceItem, EvidenceKind

if TYPE_CHECKING:
    from gempy_plugins.property_estimation.block_model import BlockModel
    from gempy_plugins.property_estimation.domains import DomainGroup, DomainKey
    from gempy_plugins.property_estimation.realizations import PropertyRealizations

__all__ = ['PanelScheme', 'Panels', 'PanelIntervals', 'build_panels', 'panel_means', 'panel_intervals',
           'WEIGHTINGS', 'QUANTILE_METHOD']

WEIGHTINGS: Tuple[str, ...] = ('tonnes', 'volume')
QUANTILE_METHOD = 'linear'
_EVIDENCE_ID = REPORT_ITEM_IDS['indicators'][0]


# ---------------------------------------------------------------------------
# scheme and panel assignment
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PanelScheme:
    """How cells are grouped into panels: give exactly one of ``reblock`` or ``target_tonnes``.

    Args:
        reblock: ``(i, j, k)`` cells per panel along x, y and z (positive integers).
        target_tonnes: Target panel tonnage (t); the reblock is chosen as described in
            the module docstring and recorded.
    """
    reblock: Optional[Tuple[int, int, int]] = None
    target_tonnes: Optional[float] = None

    def __post_init__(self):
        if (self.reblock is None) == (self.target_tonnes is None):
            raise ValueError("give exactly one of reblock=(i, j, k) or target_tonnes=")
        if self.reblock is not None:
            reblock = tuple(self.reblock)
            if len(reblock) != 3 or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer))
                                        or v < 1 for v in reblock):
                raise ValueError(f"reblock must be three positive integers, got {self.reblock!r}")
            object.__setattr__(self, 'reblock', tuple(int(v) for v in reblock))
        else:
            target = self.target_tonnes
            if isinstance(target, (bool, np.bool_)) or not np.isscalar(target) or not np.isfinite(target) \
                    or target <= 0:
                raise ValueError(f"target_tonnes must be a finite positive number, got {target!r}")
            object.__setattr__(self, 'target_tonnes', float(target))

    def to_record(self) -> dict:
        if self.reblock is not None:
            return dict(reblock=list(self.reblock))
        return dict(target_tonnes=self.target_tonnes)


@dataclass
class Panels:
    """Panel membership of every cell.

    Args:
        panel_id: int ``(n_cells,)``; ``-1`` for cells in no panel (zero weight).
        reblock: Cells per panel ``(i, j, k)`` actually used.
        coarse_index: int ``(n_panels, 3)`` panel position on the coarse grid.
        weights: float ``(n_cells,)`` cell weights (tonnes or m3, see ``weighting``).
        weighting: ``'tonnes'`` or ``'volume'``.
        metadata: Provenance (scheme, domain, resolved reblock, tonnage summary).
    """
    panel_id: np.ndarray
    reblock: Tuple[int, int, int]
    coarse_index: np.ndarray
    weights: np.ndarray
    weighting: str
    metadata: dict = field(default_factory=dict)

    @property
    def n_panels(self) -> int:
        return int(len(self.coarse_index))

    @property
    def n_cells(self) -> int:
        return int(len(self.panel_id))

    def panel_weights(self) -> np.ndarray:
        """Total weight (tonnes or m3) of each panel ``(n_panels,)``."""
        inside = self.panel_id >= 0
        return np.bincount(self.panel_id[inside], weights=self.weights[inside], minlength=self.n_panels)

    def broadcast(self, values) -> np.ndarray:
        """Panel values ``(..., n_panels)`` -> cell values ``(..., n_cells)``; NaN outside panels."""
        values = np.asarray(values, dtype=float)
        if values.shape[-1] != self.n_panels:
            raise ValueError(f"values have {values.shape[-1]} panels, expected {self.n_panels}")
        out = np.full(values.shape[:-1] + (self.n_cells,), np.nan)
        inside = self.panel_id >= 0
        out[..., inside] = values[..., self.panel_id[inside]]
        return out

    def cells(self) -> List[np.ndarray]:
        """Flat cell indices of each panel, in panel order."""
        inside = np.flatnonzero(self.panel_id >= 0)
        order = inside[np.argsort(self.panel_id[inside], kind='stable')]
        counts = np.bincount(self.panel_id[inside], minlength=self.n_panels)
        return np.split(order, np.cumsum(counts)[:-1])

    def groups(self, node_indices: np.ndarray, *, cell_mask: Optional[np.ndarray] = None) -> List[np.ndarray]:
        """Active-node index arrays per panel for an embedding with ``node_indices`` (C3).

        Active node ``i`` is cell ``node_indices[i]``. A panel's group holds the active
        nodes among its cells (restricted to ``cell_mask`` when given); a panel with
        none gets an empty array.
        """
        node_indices = np.asarray(node_indices, dtype=np.int64)
        inverse = np.full(self.n_cells, -1, dtype=np.int64)
        inverse[node_indices] = np.arange(len(node_indices))
        keep = np.ones(self.n_cells, bool) if cell_mask is None else np.asarray(cell_mask, bool)
        groups = []
        for cells in self.cells():
            nodes = inverse[cells[keep[cells]]]
            groups.append(nodes[nodes >= 0])
        return groups

    def to_record(self) -> dict:
        weights = self.panel_weights()
        return dict(reblock=list(self.reblock), n_panels=self.n_panels, weighting=self.weighting,
                    panel_weight=_summary(weights), **self.metadata)


def _domain_arg(domain):
    if domain is None:
        return None
    domain = tuple(tuple(int(v) for v in key) for key in domain) if len(domain) and isinstance(domain[0], (tuple, list)) \
        else tuple(int(v) for v in domain)
    return domain


def _domain_record(domain):
    if domain is None:
        return 'all modelled material'
    if isinstance(domain[0], tuple):
        return [list(key) for key in domain]
    return list(domain)


def _cell_weights(block_model: 'BlockModel', domain, density, weighting: str) -> np.ndarray:
    from gempy_plugins.property_estimation.tonnage import cell_tonnes

    if weighting not in WEIGHTINGS:
        raise ValueError(f"weighting must be one of {list(WEIGHTINGS)}, got {weighting!r}")
    if not block_model.volume_fraction:
        raise ValueError("block_model.volume_fraction is empty; build the block model with "
                         "BlockModel.from_geo_model or set 0/1 volume fractions")
    if weighting == 'tonnes':
        weights = np.asarray(cell_tonnes(block_model, domain=domain, density=density), dtype=float)
        if np.isnan(weights).any():
            raise ValueError(f"{int(np.isnan(weights).sum())} cells with material have no density (NaN tonnes); "
                             f"set the density of every domain before building panels")
    else:
        weights = float(block_model.cell_volume) * block_model.domain_volume_fraction(domain)
    return weights


def _assign(resolution, reblock, weights):
    resolution = np.asarray(resolution, dtype=np.int64)
    reblock_arr = np.asarray(reblock, dtype=np.int64)
    coarse_shape = -(-resolution // reblock_arr)
    ijk = np.stack(np.unravel_index(np.arange(int(np.prod(resolution))), tuple(resolution)), axis=-1)
    linear = np.ravel_multi_index(tuple((ijk // reblock_arr).T), tuple(coarse_shape))
    populated = weights > 0
    used, compact = np.unique(linear[populated], return_inverse=True)
    panel_id = np.full(len(weights), -1, dtype=np.int64)
    panel_id[populated] = np.asarray(compact).ravel()
    coarse_index = np.stack(np.unravel_index(used, tuple(coarse_shape)), axis=-1).astype(np.int64)
    return panel_id, coarse_index.reshape(-1, 3)


def _resolve_target(block_model: 'BlockModel', target: float, tonnes: np.ndarray):
    resolution = np.asarray(block_model.resolution, dtype=np.int64)
    extent = np.asarray(block_model.extent, dtype=float)
    size = (extent[1::2] - extent[::2]) / resolution
    candidates = []
    for multiple in range(1, int(resolution.max()) + 1):
        length = multiple * float(size.min())
        reblock = tuple(int(v) for v in np.clip(np.rint(length / size), 1, resolution))
        if reblock not in candidates:
            candidates.append(reblock)
    best = None
    for reblock in candidates:
        panel_id, coarse = _assign(resolution, reblock, tonnes)
        per_panel = np.bincount(panel_id[panel_id >= 0], weights=tonnes[panel_id >= 0], minlength=len(coarse))
        median = float(np.median(per_panel)) if len(per_panel) else math.nan
        gap = abs(median - target) if math.isfinite(median) else math.inf
        if best is None or gap < best[0]:
            best = (gap, reblock, median)
    if best is None or not math.isfinite(best[0]):
        raise ValueError("no panel holds any tonnes; cannot resolve target_tonnes")
    return best[1], dict(target_tonnes=target, resolved_reblock=list(best[1]), median_panel_tonnes=best[2],
                         candidates_evaluated=len(candidates),
                         rule='equidimensional candidates; median panel tonnes closest to target; ties -> smaller')


def build_panels(block_model: 'BlockModel', scheme: PanelScheme, *,
                 domain: Optional[Union['DomainKey', 'DomainGroup']] = None,
                 density: Optional[Union[float, np.ndarray]] = None, weighting: str = 'tonnes') -> Panels:
    """Assign every cell of ``block_model`` to a panel of ``scheme``.

    ``domain`` (key or group, ``None`` = all modelled material) and ``density``
    (overrides the block model's) feed ``tonnage.cell_tonnes``. ``weighting='volume'``
    weights cells by domain volume instead of tonnes (not allowed with
    ``target_tonnes``). Without a density, ``weighting='tonnes'`` raises
    ``ValueError`` (there is no default density).
    """
    if not isinstance(scheme, PanelScheme):
        raise TypeError("scheme must be a PanelScheme")
    domain = _domain_arg(domain)
    if scheme.target_tonnes is not None and weighting != 'tonnes':
        raise ValueError("target_tonnes needs weighting='tonnes'")
    weights = _cell_weights(block_model, domain, density, weighting)
    metadata: dict = dict(scheme=scheme.to_record(), domain=_domain_record(domain), origin='grid origin (cell 0, 0, 0)')
    if scheme.reblock is not None:
        reblock = scheme.reblock
    else:
        reblock, extra = _resolve_target(block_model, scheme.target_tonnes, weights)
        metadata.update(extra)
    panel_id, coarse_index = _assign(block_model.resolution, reblock, weights)
    if not len(coarse_index):
        raise ValueError("no cell has a positive weight in the requested domain; no panel can be built")
    metadata['weight_units'] = 't' if weighting == 'tonnes' else 'm3'
    return Panels(panel_id=panel_id, reblock=tuple(int(v) for v in reblock), coarse_index=coarse_index,
                  weights=np.where(panel_id >= 0, weights, 0.), weighting=weighting, metadata=metadata)


# ---------------------------------------------------------------------------
# panel means over realizations
# ---------------------------------------------------------------------------

def panel_means(values: np.ndarray, panels: Panels) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Weighted panel means of per-cell values ``(n_real, n_cells)``.

    Returns ``(means, content, covered_weight, uncovered_weight)``: ``means`` and
    ``content`` (sum of weight x value) are ``(n_real, n_panels)``; the weights are
    ``(n_panels,)``. Cells that are NaN are left out (see the module docstring); their
    NaN pattern must be the same in every realization. A panel with no covered cell
    gets NaN.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[None, :]
    if values.ndim != 2 or values.shape[1] != panels.n_cells:
        raise ValueError(f"values must be shaped (n_realizations, {panels.n_cells}), got {values.shape}")
    inside = panels.panel_id >= 0
    missing = np.isnan(values)
    varying = inside & missing.any(axis=0) & ~missing.all(axis=0)
    if varying.any():
        raise ValueError(f"{int(varying.sum())} panel cells are NaN in some realizations but not in others; "
                         f"every realization must populate the same cells")
    covered = inside & ~missing[0]
    uncovered = inside & missing[0]
    n_panels = panels.n_panels
    covered_weight = np.bincount(panels.panel_id[covered], weights=panels.weights[covered], minlength=n_panels)
    uncovered_weight = np.bincount(panels.panel_id[uncovered], weights=panels.weights[uncovered], minlength=n_panels)
    content = np.zeros((values.shape[0], n_panels))
    np.add.at(content, (slice(None), panels.panel_id[covered]), values[:, covered] * panels.weights[covered])
    with np.errstate(invalid='ignore', divide='ignore'):
        means = np.where(covered_weight > 0, content / np.where(covered_weight > 0, covered_weight, 1.), np.nan)
    content = np.where(covered_weight > 0, content, np.nan)
    return means, content, covered_weight, uncovered_weight


# ---------------------------------------------------------------------------
# panel intervals
# ---------------------------------------------------------------------------

@dataclass
class PanelIntervals:
    """Per-panel intervals of the tonnage-weighted grade and contained content.

    Arrays are ``(n_panels,)`` in the order of ``panels``. ``tonnes`` are the covered
    tonnes (cells populated by the realizations); ``content_*`` is tonnes x grade in
    ``metadata['content_unit']``. ``rel_halfwidth = (hi - lo) / (2 |mean|)`` (NaN where
    the mean is 0).
    """
    mean: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    rel_halfwidth: np.ndarray
    level: float
    tonnes: np.ndarray
    content_mean: np.ndarray
    content_lo: np.ndarray
    content_hi: np.ndarray
    panels: Panels
    metadata: dict = field(default_factory=dict)

    @property
    def n_panels(self) -> int:
        return int(len(self.mean))

    def to_cells(self, name: str = 'rel_halfwidth') -> np.ndarray:
        """Broadcast the panel array ``name`` (e.g. ``'mean'``, ``'lo'``) to cells; NaN outside panels."""
        if name not in ('mean', 'lo', 'hi', 'rel_halfwidth', 'tonnes', 'content_mean', 'content_lo', 'content_hi'):
            raise ValueError(f"unknown panel array {name!r}")
        return self.panels.broadcast(getattr(self, name))

    def contains(self, values) -> np.ndarray:
        """Bool ``(n_panels,)``: ``lo <= values <= hi`` (False where either side is NaN)."""
        values = np.asarray(values, dtype=float)
        if values.shape != self.mean.shape:
            raise ValueError(f"values must be shaped ({self.n_panels},), got {values.shape}")
        with np.errstate(invalid='ignore'):
            return (self.lo <= values) & (values <= self.hi)

    def to_evidence(self) -> List[EvidenceItem]:
        finite = np.isfinite(self.rel_halfwidth)
        payload = dict(
            level=self.level, n_panels=self.n_panels, panels=self.panels.to_record(),
            rel_halfwidth=_summary(self.rel_halfwidth), panel_tonnes=_summary(self.tonnes),
            mean_grade=_summary(self.mean), **{k: v for k, v in self.metadata.items() if k != 'seeds'},
            distinct_seeds=sorted(set(self.metadata.get('seeds') or [])),
        )
        median = float(np.median(self.rel_halfwidth[finite])) if finite.any() else math.nan
        median_text = f"{100. * median:.1f}%" if math.isfinite(median) else 'undefined'
        return [EvidenceItem(
            _EVIDENCE_ID, EvidenceKind.DIAGNOSTIC,
            f"{100. * self.level:g}% intervals of tonnage-weighted grade for {self.n_panels} panels of "
            f"{'x'.join(map(str, self.panels.reblock))} cells from {self.metadata.get('n_realizations')} "
            f"realizations; median relative half-width {median_text}.",
            payload,
        )]


def panel_intervals(realizations: 'PropertyRealizations', block_model: 'BlockModel',
                    scheme: Union[PanelScheme, Panels], level: float, *,
                    domain: Optional[Union['DomainKey', 'DomainGroup']] = None,
                    density: Optional[Union[float, np.ndarray]] = None) -> PanelIntervals:
    """Intervals of tonnage-weighted panel grade (and contained content) over realizations.

    Args:
        realizations: ``PropertyRealizations`` ``(n_real, n_cells)`` in property units.
        block_model: The block model the realizations live on (same ``n_cells``).
        scheme: A ``PanelScheme``, or ``Panels`` already built (then ``domain`` and
            ``density`` are ignored and the panels' own weights are used; they must be
            tonnes).
        level: Central interval probability in (0, 1), e.g. 0.9; required.
        domain: Domain key or group for the weights; ``None`` uses
            ``realizations.domain_keys``.
        density: Overrides the block model's density (t/m3). Without any density a
            ``ValueError`` is raised.
    """
    if isinstance(level, (bool, np.bool_)) or not np.isscalar(level) or not 0 < float(level) < 1:
        raise ValueError(f"level must be a probability strictly between 0 and 1, got {level!r}")
    level = float(level)
    values = np.asarray(realizations.values, dtype=float)
    if values.ndim != 2 or values.shape[1] != block_model.n_cells:
        raise ValueError(f"realizations have shape {values.shape}; expected (n_realizations, {block_model.n_cells})")
    if isinstance(scheme, Panels):
        panels = scheme
        if panels.weighting != 'tonnes':
            raise ValueError("panel intervals are tonnage-weighted; build the panels with weighting='tonnes'")
        if panels.n_cells != block_model.n_cells:
            raise ValueError("panels do not match the block model")
    else:
        if domain is None and len(realizations.domain_keys):
            domain = tuple(tuple(int(v) for v in key) for key in realizations.domain_keys)
        panels = build_panels(block_model, scheme, domain=domain, density=density, weighting='tonnes')
    means, content, covered, uncovered = panel_means(values, panels)
    q = [(1. - level) / 2., (1. + level) / 2.]
    with np.errstate(invalid='ignore'):
        lo, hi = _quantiles(means, q)
        content_lo, content_hi = _quantiles(content, q)
        mean = _nanmean(means)
        content_mean = _nanmean(content)
        rel = np.where(mean != 0, (hi - lo) / (2. * np.abs(np.where(mean != 0, mean, 1.))), np.nan)
    unit = (block_model.metadata.get('units') or {}).get(realizations.name)
    metadata = dict(
        variable=realizations.name, grade_unit=unit, content_unit=f"t x {unit}" if unit else 't x grade unit',
        n_realizations=int(values.shape[0]), quantile_method=QUANTILE_METHOD,
        quantiles=q, seeds=[int(s) for s in np.asarray(realizations.seeds).ravel()],
        uncovered_tonnes=float(uncovered.sum()), covered_tonnes=float(covered.sum()),
        panels_without_coverage=int(np.sum(covered == 0)),
        density_basis=block_model.density_basis,
        support='panel average of cell-centre realizations (tonnage-weighted)',
    )
    return PanelIntervals(mean=mean, lo=lo, hi=hi, rel_halfwidth=rel, level=level, tonnes=covered,
                          content_mean=content_mean, content_lo=content_lo, content_hi=content_hi, panels=panels,
                          metadata=metadata)


def _quantiles(values: np.ndarray, q: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    out = np.full((len(q), values.shape[1]), np.nan)
    finite = np.isfinite(values).all(axis=0)
    if finite.any():
        out[:, finite] = np.quantile(values[:, finite], q, axis=0, method=QUANTILE_METHOD)
    return out[0], out[1]


def _nanmean(values: np.ndarray) -> np.ndarray:
    finite = np.isfinite(values).all(axis=0)
    out = np.full(values.shape[1], np.nan)
    out[finite] = values[:, finite].mean(axis=0)
    return out


def _summary(values) -> Optional[dict]:
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if not finite.size:
        return dict(n_finite=0)
    return dict(n_finite=int(finite.size), min=float(finite.min()), median=float(np.median(finite)),
                max=float(finite.max()), mean=float(finite.mean()))
