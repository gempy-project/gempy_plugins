"""Grade capping (top-cutting) with diagnostics (owner: A1).

Contract: there is NO default cap. ``capping_diagnostics`` helps the CP choose one
(quantiles, coefficient of variation, metal removed per candidate cap); ``cap`` applies
an explicit user value and reports the metal removed.

Definitions (all statistics ignore NaN values; ``weights`` default to equal weights and
are typically sample lengths or declustering weights):

* mean ``m = sum(w v) / sum(w)``; coefficient of variation ``CV = s / m`` with the
  weighted population standard deviation ``s``;
* metal ``sum(w v)``; ``metal_removed_fraction = sum(w (v - min(v, cap))) / sum(w v)``;
* weighted quantile ``q``: the smallest value whose cumulative weight share reaches
  ``q`` (inverted CDF; with equal weights this equals
  ``np.quantile(..., method='inverted_cdf')``).

The percentile levels in ``metadata['percentiles']`` are descriptive reporting levels,
not candidate caps.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, List, Optional, Sequence, Tuple

import numpy as np

if TYPE_CHECKING:
    from gempy_plugins.wip.resource_reporting.contracts import EvidenceItem

REPORTED_PERCENTILES = (50., 75., 90., 95., 97.5, 99., 99.5, 99.9)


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
        """One item per ID in ``REPORT_ITEM_IDS['capping.CappingReport']``.

        Kind ``parameter`` when a cap was applied, ``diagnostic`` for diagnostics only.
        """
        from gempy_plugins.wip.resource_reporting.contracts import REPORT_ITEM_IDS, EvidenceItem, EvidenceKind

        if self.cap_value is None:
            kind = EvidenceKind.DIAGNOSTIC
            summary = (f"Upper-tail diagnostics of {self.metadata.get('n_finite', 'the')} values "
                       f"(CV {self.cv_before:.3g}) with {len(self.candidates)} candidate caps; no cap applied.")
        else:
            kind = EvidenceKind.PARAMETER
            summary = (f"Capped {self.n_capped} values at {self.cap_value:g}, removing "
                       f"{100 * self.metal_removed_fraction:.3g}% of the metal; mean {self.mean_before:.4g} -> "
                       f"{self.mean_after:.4g}, CV {self.cv_before:.3g} -> {self.cv_after:.3g}.")
        payload = asdict(self)
        payload['candidates'] = {f"{float(k):g}": v for k, v in self.candidates.items()}
        return [EvidenceItem(item_id, kind, summary, payload)
                for item_id in REPORT_ITEM_IDS['capping.CappingReport']]


def cap(values: np.ndarray, cap_value: float, *, weights: Optional[np.ndarray] = None
        ) -> Tuple[np.ndarray, CappingReport]:
    """Return ``min(values, cap_value)`` (NaN preserved) and a report. ``cap_value`` is required."""
    if cap_value is None:
        raise ValueError("cap_value is required; there is no default cap.")
    cap_value = float(cap_value)
    if not np.isfinite(cap_value):
        raise ValueError("cap_value must be finite.")
    values, w, finite = _prepare(values, weights)
    capped = np.where(finite, np.minimum(values, cap_value), np.nan)
    stats = _cap_effect(values[finite], w[finite], cap_value)
    mean_before = _mean(values[finite], w[finite])
    metadata = _describe(values, w, finite, weights is not None)
    metadata['cap_quantile'] = _weight_share_at_or_below(values[finite], w[finite], cap_value)
    return capped, CappingReport(
        cap_value=cap_value, n_capped=stats['n_capped'], mean_before=mean_before, mean_after=stats['mean'],
        metal_removed_fraction=stats['metal_removed_fraction'], cv_before=_cv(values[finite], w[finite]),
        cv_after=stats['cv'], candidates={}, metadata=metadata)


def capping_diagnostics(values: np.ndarray, weights: Optional[np.ndarray] = None, *,
                        candidates: Optional[Sequence[float]] = None) -> CappingReport:
    """Describe the upper tail and the effect of each candidate cap, without applying one.

    ``candidates`` are caps the CP wants to compare; there are none by default. Each
    entry of ``report.candidates`` maps the cap to ``n_capped``, ``metal_removed_fraction``,
    ``mean``, ``cv`` (after capping) and ``quantile`` (weight share at or below the cap).
    ``metadata`` holds the weighted percentiles, the share of metal above each of them,
    the maximum and the counts.
    """
    values, w, finite = _prepare(values, weights)
    v, wf = values[finite], w[finite]
    table = {}
    for candidate in ([] if candidates is None else candidates):
        candidate = float(candidate)
        if not np.isfinite(candidate):
            raise ValueError("Candidate caps must be finite.")
        effect = _cap_effect(v, wf, candidate)
        effect['quantile'] = _weight_share_at_or_below(v, wf, candidate)
        table[candidate] = effect
    mean, cv = _mean(v, wf), _cv(v, wf)
    return CappingReport(cap_value=None, n_capped=0, mean_before=mean, mean_after=mean,
                         metal_removed_fraction=0., cv_before=cv, cv_after=cv, candidates=table,
                         metadata=_describe(values, w, finite, weights is not None))


def weighted_quantile(values: np.ndarray, weights: Optional[np.ndarray], q) -> np.ndarray:
    """Inverted-CDF weighted quantiles of the finite ``values`` (``q`` in [0, 1])."""
    values, w, finite = _prepare(values, weights)
    v, wf = values[finite], w[finite]
    q = np.atleast_1d(np.asarray(q, dtype=float))
    if v.size == 0 or wf.sum() <= 0:
        return np.full(q.shape, np.nan)
    order = np.argsort(v, kind='stable')
    v, cum = v[order], np.cumsum(wf[order])
    share = cum / cum[-1]
    index = np.searchsorted(share, q - 1e-12, side='left')
    return v[np.clip(index, 0, len(v) - 1)]


def _prepare(values, weights):
    values = np.asarray(values, dtype=float).ravel()
    if weights is None:
        w = np.ones_like(values)
    else:
        w = np.asarray(weights, dtype=float).ravel()
        if w.shape != values.shape:
            raise ValueError(f"weights must have shape {values.shape}, got {w.shape}.")
    finite = np.isfinite(values)
    if np.any(~np.isfinite(w[finite])) or np.any(w[finite] < 0):
        raise ValueError("weights must be finite and non-negative where values are finite.")
    return values, w, finite


def _mean(v, w) -> float:
    total = w.sum()
    return float(np.sum(w * v) / total) if total > 0 else float('nan')


def _cv(v, w) -> float:
    mean = _mean(v, w)
    if not np.isfinite(mean) or mean == 0:
        return float('nan')
    variance = np.sum(w * (v - mean) ** 2) / w.sum()
    return float(np.sqrt(variance) / mean)


def _cap_effect(v, w, cap_value: float) -> dict:
    capped = np.minimum(v, cap_value)
    metal = np.sum(w * v)
    removed = np.sum(w * (v - capped))
    return dict(n_capped=int(np.sum(v > cap_value)), mean=_mean(capped, w), cv=_cv(capped, w),
                metal_removed_fraction=float(removed / metal) if metal != 0 else float('nan'))


def _weight_share_at_or_below(v, w, threshold: float) -> float:
    total = w.sum()
    return float(np.sum(w[v <= threshold]) / total) if total > 0 else float('nan')


def _describe(values, w, finite, weighted: bool) -> dict:
    v, wf = values[finite], w[finite]
    levels = np.asarray(REPORTED_PERCENTILES)
    quantiles = weighted_quantile(v, wf, levels / 100.)
    metal = np.sum(wf * v)
    above = {f"{level:g}": (float(np.sum(wf[v > q] * v[v > q]) / metal) if metal != 0 else float('nan'))
             for level, q in zip(levels, quantiles)}
    return dict(n=int(values.size), n_finite=int(finite.sum()), n_nan=int((~finite).sum()),
                weighted=bool(weighted),
                max=float(v.max()) if v.size else float('nan'),
                percentiles={f"{level:g}": float(q) for level, q in zip(levels, quantiles)},
                metal_share_above_percentile=above, quantile_method='inverted_cdf')
