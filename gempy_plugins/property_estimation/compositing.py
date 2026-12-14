"""Down-hole compositing that breaks at domain contacts (owner: A1).

Contract: ``composite`` conserves total sampled length and length-weighted metal per
hole and domain (or length x density weighted when ``weight_by='length_density'``).
Composites never straddle a change of ``logged_domain`` when ``break_on_domain``.
Residual intervals shorter than ``min_fraction * length`` are merged or dropped as
recorded in the report. No default composite length or minimum fraction.

Algorithm
---------
1. Each hole's intervals are sorted by depth and cut into *runs*: maximal stretches of
   contiguous intervals (no gap) with the same ``logged_domain`` (when
   ``break_on_domain``). Overlapping intervals raise ``ValueError``. Represent
   unsampled stretches as rows with NaN values to keep a run continuous.
2. Each run is cut into windows of ``length`` m starting at the run's top. A residual
   window shorter than ``min_fraction * length`` is merged into the previous window of
   the same run; when the run has no full window (the run itself is shorter than
   ``min_fraction * length``) it is dropped. Dropped length and metal are reported.
3. A composite's value is the weighted mean of the finite input values over the
   overlapping parts of the intervals, with weight = overlap length
   (``weight_by='length'``) or overlap length x density
   (``weight_by='length_density'``; the density variable itself is length weighted,
   so composite length x density conserves tonnage per unit area). A composite with no
   finite value of a variable gets NaN for it.

With this rule ``value x weight`` sums are conserved exactly per hole and domain, where
the composite weight counts only the part of the composite where the variable is
sampled. The output's ``metadata['sampled_length']`` and ``metadata['sampled_weight']``
hold, per variable, that sampled length and its weight (length, or length x density).
For a fully sampled run the composite weight is simply ``length`` (or
``length x composite density``).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, List, Optional, Tuple

import numpy as np

if TYPE_CHECKING:
    from gempy_plugins.property_estimation.drillholes import DrillholeSamples
    from gempy_plugins.wip.resource_reporting.contracts import EvidenceItem

WEIGHT_BY = ('length', 'length_density')
_TOL = 1e-9  # numerical tolerance in m for contiguity and window bookkeeping, not a threshold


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
        """One ``method`` item per ID in ``REPORT_ITEM_IDS['compositing.CompositingReport']``."""
        from gempy_plugins.wip.resource_reporting.contracts import REPORT_ITEM_IDS, EvidenceItem, EvidenceKind

        weighting = 'length x density' if self.weight_by == 'length_density' else 'length'
        breaks = 'breaking at logged domain contacts' if self.break_on_domain else 'ignoring logged domains'
        summary = (f"Composited {self.n_input} intervals into {self.n_output} composites of {self.length:g} m, "
                   f"{breaks}, {weighting} weighted; residuals below {self.min_fraction:g} of the length: "
                   f"{self.n_residuals_merged} merged, {self.n_residuals_dropped} dropped.")
        payload = asdict(self)
        return [EvidenceItem(item_id, EvidenceKind.METHOD, summary, payload)
                for item_id in REPORT_ITEM_IDS['compositing.CompositingReport']]


def composite(samples: 'DrillholeSamples', length: float, *, min_fraction: float,
              break_on_domain: bool = True, weight_by: str = 'length',
              density: Optional[str] = None) -> Tuple['DrillholeSamples', CompositingReport]:
    """Composite ``samples`` to ``length`` m.

    Args:
        samples: Interval samples.
        length: Composite length (m), required.
        min_fraction: Residual composites shorter than ``min_fraction * length`` are
            merged with the previous composite of the same hole and domain (required).
            The previous composite must be in the same run (contiguous, same domain);
            a run shorter than ``min_fraction * length`` is dropped. ``0`` keeps every
            residual as its own composite.
        break_on_domain: Start a new composite at every ``logged_domain`` change.
        weight_by: ``'length'`` or ``'length_density'``.
        density: Name of the density variable when ``weight_by='length_density'``.
            It must be finite wherever another variable is finite: there is no default
            density.

    Returns:
        ``(composites, report)``. The composites keep the variables, carry the run's
        ``logged_domain`` and copy the collar and survey metadata, and their midpoints
        are desurveyed with ``drillholes.positions_along_hole``.
    """
    from gempy_plugins.property_estimation.drillholes import DrillholeSamples, positions_along_hole

    length = float(length)
    min_fraction = float(min_fraction)
    if not np.isfinite(length) or length <= 0:
        raise ValueError("length must be a positive composite length in m.")
    if not np.isfinite(min_fraction) or not 0 <= min_fraction <= 1:
        raise ValueError("min_fraction must be in [0, 1].")
    if weight_by not in WEIGHT_BY:
        raise ValueError(f"weight_by must be one of {WEIGHT_BY}, got {weight_by!r}.")
    if weight_by == 'length_density':
        if density is None:
            raise ValueError("weight_by='length_density' needs the name of the density variable.")
        if density not in samples.variables:
            raise KeyError(f"Density variable {density!r} not in samples.variables.")
    elif density is not None:
        raise ValueError("density is only used with weight_by='length_density'.")

    names = list(samples.variables)
    values_in = {name: samples.variables[name] for name in names}
    weight_in = samples.length.copy()
    if weight_by == 'length_density':
        rho = values_in[density]
        sampled_any = np.zeros(len(samples), dtype=bool)
        for name in names:
            if name != density:
                sampled_any |= np.isfinite(values_in[name])
        bad = sampled_any & ~np.isfinite(rho)
        if np.any(bad):
            raise ValueError(f"{int(bad.sum())} intervals have sampled values but no {density!r}; "
                             "fill the density first (there is no default density).")
        if np.any(rho[np.isfinite(rho)] <= 0):
            raise ValueError(f"{density!r} must be positive.")
        weight_in = samples.length * np.where(np.isfinite(rho), rho, 0.)
    use_domain = break_on_domain and samples.logged_domain is not None

    out = {key: [] for key in ('hole', 'from', 'to', 'domain')}
    out_values = {name: [] for name in names}
    out_sampled = {name: [] for name in names}
    out_weight = {name: [] for name in names}
    n_merged = n_dropped = n_runs = 0
    dropped_length = 0.
    dropped_metal = {name: 0. for name in names}

    for hole in samples.holes:
        rows = np.flatnonzero(samples.hole_id == hole)
        rows = rows[np.lexsort((samples.to[rows], samples.from_[rows]))]
        for run in _runs(samples, rows, use_domain):
            n_runs += 1
            top, bottom = samples.from_[run[0]], samples.to[run[-1]]
            windows, merged, dropped = _windows(top, bottom, length, min_fraction)
            n_merged += merged
            if dropped:
                n_dropped += 1
                dropped_length += bottom - top
                for name in names:
                    w = samples.length[run] if name == density else weight_in[run]
                    dropped_metal[name] += _weighted_sum(values_in[name][run], w)
                continue
            for w_top, w_bottom in windows:
                overlap = np.clip(np.minimum(samples.to[run], w_bottom) - np.maximum(samples.from_[run], w_top),
                                  0., None)
                out['hole'].append(hole)
                out['from'].append(w_top)
                out['to'].append(w_bottom)
                out['domain'].append(samples.logged_domain[run[0]] if use_domain else None)
                for name in names:
                    v = values_in[name][run]
                    finite = np.isfinite(v) & (overlap > 0)
                    if name == density or weight_by == 'length':
                        w = overlap
                    else:
                        w = overlap * values_in[density][run]
                    w_sum = float(np.sum(w[finite]))
                    out_values[name].append(float(np.sum(w[finite] * v[finite]) / w_sum) if w_sum > 0 else np.nan)
                    out_sampled[name].append(float(np.sum(overlap[finite])))
                    out_weight[name].append(w_sum)

    hole_ids = np.asarray(out['hole'], dtype=samples.hole_id.dtype) if out['hole'] else samples.hole_id[:0]
    from_ = np.asarray(out['from'], dtype=float)
    to = np.asarray(out['to'], dtype=float)
    md = .5 * (from_ + to)
    xyz = np.zeros((len(md), 3))
    for hole in dict.fromkeys(out['hole']):
        rows = np.flatnonzero(hole_ids == hole)
        xyz[rows] = positions_along_hole(samples, hole, md[rows])
    if use_domain:
        logged = np.asarray(out['domain'], dtype=samples.logged_domain.dtype) if out['domain'] \
            else samples.logged_domain[:0]
    else:
        logged = None

    metadata = {k: v for k, v in samples.metadata.items() if k in ('source', 'desurvey', 'collar', 'survey')}
    sampled_length = {name: np.asarray(out_sampled[name], dtype=float) for name in names}
    sampled_weight = {name: np.asarray(out_weight[name], dtype=float) for name in names}
    metadata.update(composited=True, weight_by=weight_by, sampled_length=sampled_length,
                    sampled_weight=sampled_weight)
    composites = DrillholeSamples(hole_id=hole_ids, from_=from_, to=to, xyz_mid=xyz, length=to - from_,
                                  variables={name: np.asarray(out_values[name], dtype=float) for name in names},
                                  logged_domain=logged, metadata=metadata)

    report = CompositingReport(
        length=length, min_fraction=min_fraction, break_on_domain=bool(break_on_domain), weight_by=weight_by,
        n_input=len(samples), n_output=len(composites), n_residuals_dropped=n_dropped,
        n_residuals_merged=n_merged, length_in=float(np.sum(samples.length)),
        length_out=float(np.sum(composites.length)),
        metadata=dict(
            density=density, n_runs=n_runs, length_dropped=float(dropped_length),
            domain_breaks='logged_domain' if use_domain else (
                'none (no logged_domain)' if break_on_domain else 'none (break_on_domain=False)'),
            residual_rule='merged into the previous composite of the same run; a run shorter than '
                          'min_fraction x length is dropped',
            runs_break_at='domain changes and gaps between intervals' if use_domain else 'gaps between intervals',
            metal_in={name: _weighted_sum(values_in[name], samples.length if name == density else weight_in)
                      for name in names},
            metal_out={name: _weighted_sum(composites.variables[name], sampled_weight[name]) for name in names},
            metal_dropped=dropped_metal,
            position_method=('desurvey from collar and survey' if 'collar' in samples.metadata
                             else 'linear between input midpoints'),
        ),
    )
    return composites, report


def _runs(samples: 'DrillholeSamples', rows: np.ndarray, use_domain: bool) -> List[np.ndarray]:
    """Split depth-sorted ``rows`` of one hole at gaps and (optionally) domain changes."""
    if len(rows) == 0:
        return []
    from_, to = samples.from_[rows], samples.to[rows]
    if np.any(from_[1:] < to[:-1] - _TOL):
        raise ValueError(f"Overlapping intervals in hole {samples.hole_id[rows[0]]!r}.")
    cut = from_[1:] > to[:-1] + _TOL
    if use_domain:
        domain = samples.logged_domain[rows]
        cut |= domain[1:] != domain[:-1]
    return np.split(rows, np.flatnonzero(cut) + 1)


def _windows(top: float, bottom: float, length: float, min_fraction: float):
    """Composite windows of one run, number of merges and whether the run is dropped."""
    run_length = bottom - top
    n_full = int(np.floor(run_length / length + _TOL))
    residual = run_length - n_full * length
    edges = [top + k * length for k in range(n_full + 1)]
    if residual <= _TOL:
        edges[-1] = bottom
        return list(zip(edges[:-1], edges[1:])), 0, False
    if residual >= min_fraction * length:
        edges.append(bottom)
        return list(zip(edges[:-1], edges[1:])), 0, False
    if n_full == 0:
        return [], 0, True
    edges[-1] = bottom
    return list(zip(edges[:-1], edges[1:])), 1, False


def _weighted_sum(values: np.ndarray, weights: np.ndarray) -> float:
    """Sum of ``value x weight`` over finite values."""
    finite = np.isfinite(values)
    return float(np.sum(weights[finite] * values[finite]))
