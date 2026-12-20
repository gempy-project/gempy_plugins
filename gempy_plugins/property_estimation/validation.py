"""Estimate validation: swaths, global mean, cross-validation (owner: A4).

Contract: results carry plain arrays (no plotting); plotting lives in
``wip/resource_reporting/plotting.py``. Cross-validation leaves out one whole hole at
a time when ``by='hole'`` (requires ``ConditioningData.hole_id``, C1); it raises
``ValueError`` when ``by='hole'`` and ``hole_id`` is ``None``. Evidence items:
``T1-4.2(v)`` (``contracts.REPORT_ITEM_IDS``) for ``SwathResult``, ``GlobalMeanCheck``
and ``CrossValidationResult``.

These functions report numbers only. Whether a difference is acceptable is the
Competent Person's judgement; nothing here applies a tolerance.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, List, Optional

import numpy as np

if TYPE_CHECKING:
    from gempy_plugins.property_estimation.block_model import BlockModel
    from gempy_plugins.property_estimation.conditioning_data import ConditioningData
    from gempy_plugins.wip.resource_reporting.contracts import EvidenceItem


@dataclass
class SwathResult:
    axis: int                      # 0=x, 1=y, 2=z
    centers: np.ndarray            # (k,) swath centres (m)
    estimate_mean: np.ndarray      # (k,) volume/tonnage-weighted estimate per swath
    sample_mean: np.ndarray        # (k,) (declustered) sample mean per swath, NaN if empty
    n_samples: np.ndarray          # (k,)
    metadata: dict = field(default_factory=dict)

    def to_evidence(self) -> List['EvidenceItem']:
        """``T1-4.2(v)``: estimate and sample means per swath (no verdict)."""
        from gempy_plugins.wip.resource_reporting.contracts import REPORT_ITEM_IDS, EvidenceItem, EvidenceKind

        axis = 'xyz'[self.axis] if self.axis in (0, 1, 2) else self.axis
        return [EvidenceItem(
            REPORT_ITEM_IDS['validation.SwathResult'][0], EvidenceKind.DIAGNOSTIC,
            f"Swath means of the {self.metadata.get('variable')} estimate and of the samples along {axis} "
            f"({len(self.centers)} swaths).",
            dict(axis=self.axis, centers=np.asarray(self.centers), estimate_mean=np.asarray(self.estimate_mean),
                 sample_mean=np.asarray(self.sample_mean), n_samples=np.asarray(self.n_samples),
                 metadata=dict(self.metadata)),
        )]


@dataclass
class GlobalMeanCheck:
    estimate_mean: float
    declustered_mean: float
    relative_difference: float
    metadata: dict = field(default_factory=dict)

    def to_evidence(self) -> List['EvidenceItem']:
        """``T1-4.2(v)``: estimate mean against the declustered sample mean (no verdict)."""
        from gempy_plugins.wip.resource_reporting.contracts import REPORT_ITEM_IDS, EvidenceItem, EvidenceKind

        variable = self.metadata.get('variable')
        return [EvidenceItem(
            REPORT_ITEM_IDS['validation.GlobalMeanCheck'][0], EvidenceKind.DIAGNOSTIC,
            f"Global mean of the {variable} estimate compared with the declustered sample mean.",
            dict(estimate_mean=self.estimate_mean, declustered_mean=self.declustered_mean,
                 relative_difference=self.relative_difference, metadata=dict(self.metadata)),
        )]


@dataclass
class CrossValidationResult:
    observed: np.ndarray
    estimated: np.ndarray
    variance: np.ndarray
    group: np.ndarray              # hole id (or sample index) left out
    metadata: dict = field(default_factory=dict)

    def statistics(self) -> dict:
        """Summary of ``estimated - observed`` over samples with finite values (no verdict).

        ``mean_error``, ``rmse``, ``correlation`` (Pearson), ``regression_slope``
        (slope of observed on estimated) and, where the variance is positive and finite,
        ``mean_standardized_error`` and ``mean_squared_standardized_error``
        (``(est - obs)**2 / variance``).
        """
        observed = np.asarray(self.observed, dtype=float)
        estimated = np.asarray(self.estimated, dtype=float)
        variance = np.asarray(self.variance, dtype=float)
        ok = np.isfinite(observed) & np.isfinite(estimated)
        error = estimated[ok] - observed[ok]
        stats = dict(n=int(ok.sum()), n_not_estimated=int(np.sum(~np.isfinite(estimated))),
                     mean_error=float(np.mean(error)) if ok.any() else float('nan'),
                     rmse=float(np.sqrt(np.mean(error ** 2))) if ok.any() else float('nan'),
                     correlation=float('nan'), regression_slope=float('nan'),
                     mean_standardized_error=float('nan'), mean_squared_standardized_error=float('nan'))
        if ok.sum() > 1 and np.std(estimated[ok]) > 0 and np.std(observed[ok]) > 0:
            stats['correlation'] = float(np.corrcoef(estimated[ok], observed[ok])[0, 1])
            stats['regression_slope'] = float(np.cov(estimated[ok], observed[ok])[0, 1] / np.var(estimated[ok], ddof=1))
        scaled = ok & np.isfinite(variance) & (variance > 0)
        if scaled.any():
            z = (estimated[scaled] - observed[scaled]) / np.sqrt(variance[scaled])
            stats['mean_standardized_error'] = float(np.mean(z))
            stats['mean_squared_standardized_error'] = float(np.mean(z ** 2))
        return stats

    def to_evidence(self) -> List['EvidenceItem']:
        """``T1-4.2(v)``: cross-validation statistics (no verdict)."""
        from gempy_plugins.wip.resource_reporting.contracts import REPORT_ITEM_IDS, EvidenceItem, EvidenceKind

        by = self.metadata.get('by')
        what = 'one hole' if by == 'hole' else 'one sample'
        return [EvidenceItem(
            REPORT_ITEM_IDS['validation.CrossValidationResult'][0], EvidenceKind.DIAGNOSTIC,
            f"Cross-validation leaving out {what} at a time ({self.metadata.get('n_groups')} groups).",
            dict(statistics=self.statistics(), metadata=dict(self.metadata)),
        )]


def swath(block_model: 'BlockModel', samples: 'ConditioningData', variable: str, *, axis: int, width: float,
          mask: Optional[np.ndarray] = None, sample_weights: Optional[np.ndarray] = None) -> SwathResult:
    """Mean of the estimate and of the samples in slices of ``width`` m along ``axis``.

    Slices start at the model extent minimum along ``axis``. The estimate mean per slice
    is weighted by cell tonnes when ``block_model.density`` is set, else by cell volume
    (``cell_volume * domain_volume_fraction()``), over cells in ``mask`` with a finite
    estimate; ``metadata['weighting']`` records which. Cells in ``mask`` with a finite
    estimate whose tonnes are NaN (material without density) cannot be weighted and are
    left out; ``metadata['n_cells_missing_density']`` counts them. The sample mean uses
    ``sample_weights``, else ``samples.weights`` (C1, read with ``getattr``), else equal
    weights, over finite sample values; NaN in a slice without samples.
    """
    if axis not in (0, 1, 2):
        raise ValueError("axis must be 0 (x), 1 (y) or 2 (z)")
    width = float(width)
    if not np.isfinite(width) or width <= 0:
        raise ValueError("width must be a positive length in m (no default)")
    estimate = np.asarray(block_model.fields[variable], dtype=float).reshape(-1)
    cells = _mask(block_model, mask)
    weights, weighting = _cell_weights(block_model)
    lo, hi = block_model.extent[2 * axis], block_model.extent[2 * axis + 1]
    n_slices = max(1, int(np.ceil((hi - lo) / width - 1e-9)))
    edges = lo + width * np.arange(n_slices + 1)
    centers = .5 * (edges[:-1] + edges[1:])

    cell_slice = np.clip(np.floor((block_model.cell_centers[:, axis] - lo) / width).astype(int), 0, n_slices - 1)
    use = cells & np.isfinite(estimate) & np.isfinite(weights) & (weights > 0)
    n_missing = int(np.sum(cells & np.isfinite(estimate) & np.isnan(weights)))
    w_sum = np.bincount(cell_slice[use], weights=weights[use], minlength=n_slices)
    wv_sum = np.bincount(cell_slice[use], weights=weights[use] * estimate[use], minlength=n_slices)
    with np.errstate(invalid='ignore', divide='ignore'):
        estimate_mean = np.where(w_sum > 0, wv_sum / np.where(w_sum > 0, w_sum, 1.), np.nan)

    values = np.asarray(samples.values, dtype=float)
    position = np.asarray(samples.xyz, dtype=float)[:, axis]
    s_weights, s_source = _sample_weights(samples, sample_weights)
    inside = np.isfinite(values) & (position >= lo) & (position <= hi)
    sample_slice = np.clip(np.floor((position - lo) / width).astype(int), 0, n_slices - 1)
    n_samples = np.bincount(sample_slice[inside], minlength=n_slices)
    sw = np.bincount(sample_slice[inside], weights=s_weights[inside], minlength=n_slices)
    swv = np.bincount(sample_slice[inside], weights=s_weights[inside] * values[inside], minlength=n_slices)
    with np.errstate(invalid='ignore', divide='ignore'):
        sample_mean = np.where(sw > 0, swv / np.where(sw > 0, sw, 1.), np.nan)
    return SwathResult(axis=axis, centers=centers, estimate_mean=estimate_mean, sample_mean=sample_mean,
                       n_samples=n_samples, metadata=dict(variable=variable, width=width, edges=edges.tolist(),
                                                          weighting=weighting, sample_weighting=s_source,
                                                          n_cells_missing_density=n_missing))


def global_mean_check(block_model: 'BlockModel', variable: str, declustered_mean: float, *,
                      mask: Optional[np.ndarray] = None) -> GlobalMeanCheck:
    """Volume-weighted mean of ``block_model.fields[variable]`` against a declustered sample mean.

    The estimate mean is weighted by ``cell_volume * domain_volume_fraction()`` over cells
    in ``mask`` with a finite estimate. Volume weighting matches a declustered mean,
    which is itself a spatial (volume) average of the samples. ``relative_difference``
    is ``(estimate_mean - declustered_mean) / declustered_mean`` (NaN when the
    declustered mean is 0). No tolerance is applied.
    """
    estimate = np.asarray(block_model.fields[variable], dtype=float).reshape(-1)
    cells = _mask(block_model, mask)
    volume = block_model.cell_volume * block_model.domain_volume_fraction()
    use = cells & np.isfinite(estimate) & (volume > 0)
    estimate_mean = float(np.sum(volume[use] * estimate[use]) / np.sum(volume[use])) if use.any() else float('nan')
    declustered_mean = float(declustered_mean)
    relative = (estimate_mean - declustered_mean) / declustered_mean if declustered_mean != 0 else float('nan')
    return GlobalMeanCheck(estimate_mean=estimate_mean, declustered_mean=declustered_mean,
                           relative_difference=float(relative),
                           metadata=dict(variable=variable, weighting='volume', n_cells=int(use.sum()),
                                         relative_difference_definition='(estimate - declustered) / declustered'))


def cross_validate(samples: 'ConditioningData', estimator: Callable[['ConditioningData', np.ndarray], tuple], *,
                   by: str = 'hole') -> CrossValidationResult:
    """``estimator(training_data, query_xyz) -> (values, variance)``; ``by`` is ``'hole'`` or ``'sample'``.

    With ``by='hole'`` every sample of one hole (``samples.hole_id``, C1) is left out
    together, so samples down the same hole never estimate each other; a missing
    ``hole_id`` raises ``ValueError``. The training subset keeps ``lith_id``,
    ``fault_id``, the C1 arrays ``hole_id``/``length``/``weights`` with the same mask,
    and ``domain_method``.
    Results are in the input sample order; ``group`` is the left-out hole id (or sample
    index).
    """
    if by not in ('hole', 'sample'):
        raise ValueError("by must be 'hole' or 'sample'")
    n = len(samples)
    if by == 'hole':
        hole_id = getattr(samples, 'hole_id', None)
        if hole_id is None:
            raise ValueError("cross_validate(by='hole') needs samples.hole_id (ConditioningData C1 field); "
                             "set it or use by='sample'")
        group = np.asarray(hole_id)
        if group.shape != (n,):
            raise ValueError(f"hole_id has shape {group.shape}; expected ({n},)")
    else:
        group = np.arange(n)
    estimated = np.full(n, np.nan)
    variance = np.full(n, np.nan)
    xyz = np.asarray(samples.xyz, dtype=float)
    groups = list(dict.fromkeys(group.tolist()))
    for g in groups:
        out = group == g
        values, var = estimator(_subset(samples, ~out), xyz[out])
        estimated[out] = np.asarray(values, dtype=float).reshape(-1)
        variance[out] = np.broadcast_to(np.asarray(np.nan if var is None else var, dtype=float), (int(out.sum()),))
    return CrossValidationResult(observed=np.asarray(samples.values, dtype=float).copy(), estimated=estimated,
                                 variance=variance, group=group.copy(),
                                 metadata=dict(by=by, n_groups=len(groups), n_samples=n,
                                               estimator=getattr(estimator, '__name__', repr(estimator))))


def _mask(block_model, mask) -> np.ndarray:
    if mask is None:
        return np.ones(block_model.n_cells, dtype=bool)
    mask = np.asarray(mask)
    if mask.dtype != bool or mask.size != block_model.n_cells:
        raise ValueError(f"mask must be a boolean array with {block_model.n_cells} cells")
    return mask.reshape(-1)


def _cell_weights(block_model):
    volume = block_model.cell_volume * block_model.domain_volume_fraction()
    if block_model.density is None:
        return volume, 'volume'
    from gempy_plugins.property_estimation.tonnage import cell_tonnes
    return cell_tonnes(block_model), 'tonnes'


def _sample_weights(samples, sample_weights):
    n = len(samples)
    if sample_weights is not None:
        weights, source = np.asarray(sample_weights, dtype=float), 'argument'
    elif getattr(samples, 'weights', None) is not None:
        weights, source = np.asarray(samples.weights, dtype=float), 'samples.weights'
    else:
        return np.ones(n), 'equal'
    if weights.shape != (n,) or np.any(weights < 0) or not np.all(np.isfinite(weights)):
        raise ValueError(f"sample weights must be ({n},) finite and non-negative")
    return weights, source


def _subset(samples, keep: np.ndarray):
    """Masked copy of ``samples`` keeping domain ids, ``domain_method``, ``name`` and the C1 arrays."""
    from gempy_plugins.property_estimation.conditioning_data import ConditioningData

    c1 = {}
    for name in ('hole_id', 'length', 'weights'):
        value = getattr(samples, name, None)
        c1[name] = None if value is None else np.asarray(value)[keep]
    subset = ConditioningData(samples.x[keep], samples.y[keep], samples.z[keep], samples.values[keep],
                              name=getattr(samples, 'name', None), **c1)
    for name in ('lith_id', 'fault_id'):
        value = getattr(samples, name, None)
        setattr(subset, name, None if value is None else np.asarray(value)[keep])
    subset.domain_method = getattr(samples, 'domain_method', None)
    return subset
