"""Evaluation metrics against a synthetic truth (owner: E2).

Plain-array functions that measure how well estimates, intervals, confidence
indicators, categories and domain probabilities track a known truth (for example
``evaluation.synthetic_truth.SyntheticTruth``). No plotting and no optional
dependencies: numpy and the standard library only (``scipy.stats`` is imported lazily
for the t quantile of ``pool_coverage``).

What is here (metric IDs follow the evaluation plan):

* **M1, interval coverage.** ``interval_coverage`` (fraction of truths inside
  ``[lo, hi]`` with a Wilson score interval), ``reliability_curve`` over several nominal
  levels, ``pool_coverage`` over independent replicates (truth seeds), and the interval
  builders ``central_intervals`` (realization quantiles) and ``gaussian_intervals``
  (mean +- z sd).
* **M2, indicator ranking.** ``spearman_rank`` (average ranks for ties) and
  ``indicator_error_correlation`` for any ``Mapping[str, ndarray]`` of indicators.
* **M3, error by category.** ``error_by_category`` (relative error of tonnes, grade and
  content, tonnage weighted) and ``monotonicity_check`` (error should grow from
  Measured to Indicated to Inferred).
* **M5, domain probability.** ``brier_score`` and ``probability_reliability`` (binned
  reliability diagram with the Murphy decomposition).
* **M6, tonnage.** ``tonnage_error`` of one estimate against references (truth, mesh).
* **M7, grade-tonnage curves.** ``grade_tonnage_arrays`` (curve from per-cell arrays) and
  ``compare_grade_tonnage`` (kriged and simulated curves against the true one).
* ``MetricsReport`` collects results; ``to_evidence()`` emits one
  ``X-evaluation-metrics`` item and ``to_markdown()`` writes sections for RESULTS.md.

**NaN policy** (applies to every metric unless its docstring says otherwise):

* *Listwise deletion.* An element (cell, cut-off, ...) enters a metric only where every
  array the metric reads is finite (NaN and +-inf are both "missing"). Nothing is
  imputed. The number of elements left out is recorded as ``n_dropped``.
* *Nothing usable.* With no usable element the metric value is NaN and its count is 0;
  this is not an error.
* *Zero denominators.* A relative error against a zero reference, a rank correlation with
  a constant input, a skill score with zero uncertainty and the grade of zero tonnes are
  NaN.
* *Invalid input raises.* Arrays of different shapes, ``lo > hi``, probabilities outside
  ``[0, 1]``, outcomes other than 0/1 and confidence levels outside ``(0, 1)`` raise
  ``ValueError``.
* *Aggregates* over categories or cut-offs skip NaN entries and report how many they
  used.

**Independence caveat.** The Wilson interval treats every cell as an independent
Bernoulli trial. Neighbouring cells are spatially correlated, so with thousands of cells
the interval is far too narrow. Pass ``n_effective`` (a design-effect correction chosen
by the user) or, better, compute coverage per independent truth seed and use the
between-replicate interval of ``pool_coverage``.

Confidence levels and nominal levels are always explicit arguments; this module holds no
threshold or recommended value. These are evaluation numbers for a synthetic study, not
evidence about any real deposit.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field, fields
from statistics import NormalDist
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from ..contracts import CATEGORY_ORDER, REPORT_ITEM_IDS, Category, EvidenceItem, EvidenceKind, jsonable

__all__ = [
    'wilson_interval', 'interval_coverage', 'reliability_curve', 'pool_coverage', 'central_intervals',
    'gaussian_intervals', 'spearman_rank', 'indicator_error_correlation', 'error_by_category',
    'monotonicity_check', 'brier_score', 'probability_reliability', 'grade_tonnage_arrays',
    'compare_grade_tonnage', 'tonnage_error', 'CoverageResult', 'ReliabilityCurve', 'PooledCoverage',
    'RankCorrelation', 'IndicatorErrorRanking', 'CategoryErrors', 'MonotonicityResult',
    'ProbabilityReliability', 'GradeTonnageComparison', 'TonnageComparison', 'MetricsReport',
]

EVIDENCE_ID = REPORT_ITEM_IDS['evaluation'][0]

#: Category codes checked by ``monotonicity_check``, most to least confident.
_RANKED = tuple(c for c in CATEGORY_ORDER if c is not Category.UNCLASSIFIED)


# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------

def _array(values, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim == 0:
        raise ValueError(f"{name} must be an array, not a scalar")
    return array


def _same_shape(*named) -> Tuple[np.ndarray, ...]:
    arrays = tuple(_array(value, name) for name, value in named)
    shapes = {a.shape for a in arrays}
    if len(shapes) > 1:
        raise ValueError("arrays must have the same shape; got "
                         + ", ".join(f"{name} {a.shape}" for (name, _), a in zip(named, arrays)))
    return arrays


def _finite(*arrays) -> np.ndarray:
    keep = np.ones(arrays[0].shape, dtype=bool)
    for array in arrays:
        keep &= np.isfinite(array)
    return keep


def _check_level(value, name: str) -> float:
    value = float(value)
    if not (0. < value < 1.):
        raise ValueError(f"{name} must be strictly between 0 and 1, got {value!r}")
    return value


def _z(confidence: float) -> float:
    """Two-sided standard normal quantile for a central ``confidence`` interval."""
    return NormalDist().inv_cdf(.5 + _check_level(confidence, 'confidence') / 2.)


def _ratio(numerator: float, denominator: float) -> float:
    if not (math.isfinite(numerator) and math.isfinite(denominator)) or denominator == 0:
        return math.nan
    return numerator / denominator


def _relative_error(estimate: float, reference: float) -> float:
    return _ratio(estimate - reference, reference)


def _fmt(value) -> str:
    if value is None:
        return 'n/a'
    if isinstance(value, (bool, np.bool_)):
        return 'yes' if value else 'no'
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return 'n/a' if not math.isfinite(value) else f"{float(value):.4g}"
    return str(value)


def _table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = ['| ' + ' | '.join(header) + ' |', '|' + '|'.join('---' for _ in header) + '|']
    lines += ['| ' + ' | '.join(_fmt(v) for v in row) + ' |' for row in rows]
    return '\n'.join(lines)


class _MetricResult:
    """Mixin for metric dataclasses: ``to_dict``, ``to_markdown`` and ``to_evidence``."""

    def to_dict(self) -> Dict[str, Any]:
        out = {}
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, _MetricResult):
                value = value.to_dict()
            elif isinstance(value, (list, tuple)) and value and all(isinstance(v, _MetricResult) for v in value):
                value = [v.to_dict() for v in value]
            elif isinstance(value, Mapping) and value and all(isinstance(v, _MetricResult) for v in value.values()):
                value = {k: v.to_dict() for k, v in value.items()}
            out[f.name] = jsonable(value)
        return out

    def summary(self) -> str:  # pragma: no cover - overridden
        return f"{type(self).__name__} evaluation metric."

    def to_markdown(self) -> str:  # pragma: no cover - overridden
        return _table(['field', 'value'], [(k, v) for k, v in self.to_dict().items() if np.ndim(v) == 0])

    def to_evidence(self) -> List[EvidenceItem]:
        return [EvidenceItem(EVIDENCE_ID, EvidenceKind.DIAGNOSTIC, self.summary(),
                             dict(result_type=type(self).__name__, **self.to_dict()))]


# ---------------------------------------------------------------------------
# M1 -- interval coverage
# ---------------------------------------------------------------------------

def wilson_interval(successes: float, n: float, *, confidence: float) -> Tuple[float, float]:
    """Wilson score interval ``(low, high)`` for a binomial proportion ``successes / n``.

    ``successes`` and ``n`` may be non-integer (effective counts). ``n == 0`` gives
    ``(nan, nan)``. The bounds are clipped to ``[0, 1]``; at 0 or ``n`` successes the
    interval touches 0 or 1 exactly.
    """
    z = _z(confidence)
    successes, n = float(successes), float(n)
    if not (math.isfinite(successes) and math.isfinite(n)) or n < 0 or successes < 0 or successes > n:
        raise ValueError(f"need 0 <= successes <= n with finite values, got successes={successes}, n={n}")
    if n == 0:
        return math.nan, math.nan
    p = successes / n
    z2 = z * z
    denominator = 1. + z2 / n
    centre = (p + z2 / (2. * n)) / denominator
    half = z * math.sqrt(p * (1. - p) / n + z2 / (4. * n * n)) / denominator
    low = 0. if successes == 0 else max(0., centre - half)
    high = 1. if successes == n else min(1., centre + half)
    return low, high


@dataclass
class CoverageResult(_MetricResult):
    """Share of truths inside their intervals (``lo <= truth <= hi``)."""
    coverage: float
    n: int
    n_covered: int
    ci_low: float
    ci_high: float
    confidence: float
    nominal: Optional[float]
    n_effective: Optional[float]
    n_below: int                 # truth < lo
    n_above: int                 # truth > hi
    mean_width: float
    n_dropped: int

    @property
    def nominal_in_ci(self) -> Optional[bool]:
        if self.nominal is None or not math.isfinite(self.ci_low):
            return None
        return bool(self.ci_low <= self.nominal <= self.ci_high)

    def to_dict(self) -> Dict[str, Any]:
        return dict(super().to_dict(), nominal_in_ci=self.nominal_in_ci)

    def summary(self) -> str:
        nominal = '' if self.nominal is None else f" (nominal {self.nominal:g})"
        return f"Interval coverage{nominal}: {_fmt(self.coverage)} of {self.n} truths inside their intervals."

    def to_markdown(self) -> str:
        return _table(['nominal', 'coverage', f'CI ({self.confidence:g})', 'n', 'n_effective', 'below', 'above',
                       'mean width', 'dropped'],
                      [(self.nominal, self.coverage, f"[{_fmt(self.ci_low)}, {_fmt(self.ci_high)}]", self.n,
                        self.n_effective, self.n_below, self.n_above, self.mean_width, self.n_dropped)])


def interval_coverage(truth, lo, hi, *, confidence: float, nominal: Optional[float] = None,
                      n_effective: Optional[float] = None) -> CoverageResult:
    """Coverage of ``truth`` by the intervals ``[lo, hi]`` (bounds inclusive).

    Args:
        truth, lo, hi: arrays of the same shape. Elements where any of the three is not
            finite are dropped (NaN policy). ``lo > hi`` raises ``ValueError``.
        confidence: level of the Wilson interval on the coverage (e.g. 0.95; required).
        nominal: the nominal level of the intervals, recorded and compared with the CI.
        n_effective: optional effective number of independent trials (``0 < n_effective
            <= n``); the CI then uses ``n_effective`` trials at the observed coverage
            (NaN bounds when no element is usable). ``None`` treats every element as
            independent (see the module caveat).
    """
    truth, lo, hi = _same_shape(('truth', truth), ('lo', lo), ('hi', hi))
    if nominal is not None:
        nominal = _check_level(nominal, 'nominal')
    keep = _finite(truth, lo, hi)
    t, a, b = truth[keep], lo[keep], hi[keep]
    if np.any(a > b):
        raise ValueError("every interval needs lo <= hi")
    n = int(t.size)
    below, above = int(np.sum(t < a)), int(np.sum(t > b))
    covered = n - below - above
    coverage = covered / n if n else math.nan
    if n_effective is not None:
        n_effective = float(n_effective)
        if not (n_effective > 0. and (n == 0 or n_effective <= n)):
            raise ValueError(f"n_effective must be in (0, n={n}], got {n_effective}")
        ci = (wilson_interval(coverage * n_effective, n_effective, confidence=confidence) if n
              else (math.nan, math.nan))          # nothing usable: NaN, not an error
    else:
        ci = wilson_interval(covered, n, confidence=confidence)
    return CoverageResult(coverage=coverage, n=n, n_covered=covered, ci_low=ci[0], ci_high=ci[1],
                          confidence=float(confidence), nominal=nominal, n_effective=n_effective, n_below=below,
                          n_above=above, mean_width=float(np.mean(b - a)) if n else math.nan,
                          n_dropped=int(keep.size - n))


@dataclass
class ReliabilityCurve(_MetricResult):
    """Observed against nominal coverage over several nominal levels."""
    nominal: np.ndarray
    coverage: np.ndarray
    ci_low: np.ndarray
    ci_high: np.ndarray
    results: List[CoverageResult]
    mean_abs_deviation: float     # mean |coverage - nominal| over levels with a finite coverage

    def summary(self) -> str:
        return (f"Coverage reliability at nominal levels {[float(v) for v in self.nominal]}: "
                f"mean |observed - nominal| = {_fmt(self.mean_abs_deviation)}.")

    def to_markdown(self) -> str:
        r0 = self.results[0]
        return _table(['nominal', 'coverage', f'CI ({r0.confidence:g})', 'nominal in CI', 'n', 'below', 'above',
                       'mean width'],
                      [(r.nominal, r.coverage, f"[{_fmt(r.ci_low)}, {_fmt(r.ci_high)}]", r.nominal_in_ci, r.n,
                        r.n_below, r.n_above, r.mean_width) for r in self.results])


def reliability_curve(truth, intervals: Mapping[float, Tuple[Any, Any]], *, confidence: float,
                      n_effective: Optional[float] = None) -> ReliabilityCurve:
    """``interval_coverage`` at every nominal level of ``intervals`` (level -> ``(lo, hi)``).

    Levels are sorted ascending. Build ``intervals`` with ``central_intervals`` or
    ``gaussian_intervals``. ``n_effective`` applies to every level.
    """
    if not intervals:
        raise ValueError("intervals must hold at least one nominal level")
    results = [interval_coverage(truth, lo, hi, confidence=confidence, nominal=level, n_effective=n_effective)
               for level, (lo, hi) in sorted(intervals.items(), key=lambda item: float(item[0]))]
    nominal = np.array([r.nominal for r in results])
    coverage = np.array([r.coverage for r in results])
    deviation = np.abs(coverage - nominal)
    deviation = deviation[np.isfinite(deviation)]
    return ReliabilityCurve(nominal=nominal, coverage=coverage, ci_low=np.array([r.ci_low for r in results]),
                            ci_high=np.array([r.ci_high for r in results]), results=results,
                            mean_abs_deviation=float(deviation.mean()) if deviation.size else math.nan)


@dataclass
class PooledCoverage(_MetricResult):
    """Coverage over independent replicates (for example truth seeds).

    ``coverage``/``ci_*`` pool the counts and treat every element as independent (too
    narrow under spatial correlation). ``replicate_*`` treat each replicate's coverage as
    one independent observation (equal weight per replicate): mean, sample standard
    deviation and a t interval clipped to ``[0, 1]`` (NaN with fewer than two
    replicates). The replicate interval is the honest one when
    cells within a replicate are correlated.
    """
    coverage: float
    n: int
    n_covered: int
    ci_low: float
    ci_high: float
    n_replicates: int
    n_skipped: int                # replicates with no usable element
    replicate_mean: float
    replicate_std: float
    replicate_ci_low: float
    replicate_ci_high: float
    confidence: float
    nominal: Optional[float]

    def summary(self) -> str:
        return (f"Coverage over {self.n_replicates} replicates: mean {_fmt(self.replicate_mean)}, "
                f"between-replicate CI [{_fmt(self.replicate_ci_low)}, {_fmt(self.replicate_ci_high)}].")

    def to_markdown(self) -> str:
        return _table(['nominal', 'replicates', 'mean coverage', 'replicate sd', f'replicate CI ({self.confidence:g})',
                       'pooled coverage', 'pooled CI (independent cells)', 'n'],
                      [(self.nominal, self.n_replicates, self.replicate_mean, self.replicate_std,
                        f"[{_fmt(self.replicate_ci_low)}, {_fmt(self.replicate_ci_high)}]", self.coverage,
                        f"[{_fmt(self.ci_low)}, {_fmt(self.ci_high)}]", self.n)])


def pool_coverage(results: Sequence[CoverageResult], *, confidence: float) -> PooledCoverage:
    """Pool ``CoverageResult`` objects from independent replicates (see ``PooledCoverage``).

    Every result must share the same ``nominal`` (or all ``None``). Replicates with
    ``n == 0`` are skipped and counted in ``n_skipped``.
    """
    results = list(results)
    if not results:
        raise ValueError("results must hold at least one CoverageResult")
    nominals = {r.nominal for r in results}
    if len(nominals) > 1:
        raise ValueError(f"results mix nominal levels {sorted(nominals, key=str)}")
    used = [r for r in results if r.n > 0]
    n, covered = sum(r.n for r in used), sum(r.n_covered for r in used)
    ci = wilson_interval(covered, n, confidence=confidence)
    values = np.array([r.coverage for r in used], dtype=float)
    k = int(values.size)
    mean = float(values.mean()) if k else math.nan
    std = float(values.std(ddof=1)) if k > 1 else math.nan
    if k > 1:
        from scipy.stats import t as student_t
        half = float(student_t.ppf(.5 + _check_level(confidence, 'confidence') / 2., k - 1)) * std / math.sqrt(k)
        rep_ci = (max(0., mean - half), min(1., mean + half))
    else:
        rep_ci = (math.nan, math.nan)
    return PooledCoverage(coverage=covered / n if n else math.nan, n=n, n_covered=covered, ci_low=ci[0],
                          ci_high=ci[1], n_replicates=k, n_skipped=len(results) - k, replicate_mean=mean,
                          replicate_std=std, replicate_ci_low=rep_ci[0], replicate_ci_high=rep_ci[1],
                          confidence=float(confidence), nominal=nominals.pop())


def central_intervals(samples, levels: Sequence[float]) -> Dict[float, Tuple[np.ndarray, np.ndarray]]:
    """Central intervals from an ensemble ``samples`` ``(n_real, ...)``.

    For each level ``p`` the bounds are the ``(1 - p) / 2`` and ``(1 + p) / 2`` quantiles
    over axis 0 (``np.nanquantile``, linear interpolation), ignoring NaN realizations of
    a cell; a cell that is NaN in every realization gets NaN bounds.
    """
    samples = _array(samples, 'samples')
    if samples.ndim < 2:
        raise ValueError("samples must be (n_real, ...) with at least two dimensions")
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)       # all-NaN cells give NaN bounds
        for level in levels:
            level = _check_level(level, 'level')
            lo, hi = np.nanquantile(samples, [(1. - level) / 2., (1. + level) / 2.], axis=0)
            out[level] = (lo, hi)
    return out


def gaussian_intervals(mean, variance, levels: Sequence[float]) -> Dict[float, Tuple[np.ndarray, np.ndarray]]:
    """Central Gaussian intervals ``mean +- z_p sqrt(variance)`` for each level ``p``.

    Meaningful for a Gaussian (or normal-score) variable; for skewed grades build the
    intervals in normal-score space or from realizations. Negative variance raises
    ``ValueError`` (round-off below ``1e-12`` times the largest variance is set to 0).
    """
    mean, variance = _same_shape(('mean', mean), ('variance', variance))
    finite = variance[np.isfinite(variance)]
    scale = max(1., float(np.abs(finite).max())) if finite.size else 1.
    if np.any(finite < -1e-12 * scale):
        raise ValueError("variance must be non-negative")
    sd = np.sqrt(np.where(variance < 0, 0., variance))
    out = {}
    for level in levels:
        level = _check_level(level, 'level')
        z = _z(level)
        out[level] = (mean - z * sd, mean + z * sd)
    return out


# ---------------------------------------------------------------------------
# M2 -- indicator against actual error
# ---------------------------------------------------------------------------

def _average_ranks(values: np.ndarray) -> np.ndarray:
    """1-based ranks; tied values share the mean of their ranks."""
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    end = np.cumsum(counts)
    return ((end - counts + 1 + end) / 2.)[inverse.reshape(-1)]


@dataclass
class RankCorrelation(_MetricResult):
    """Spearman rank correlation (Pearson correlation of average ranks)."""
    rho: float
    n: int
    n_dropped: int
    n_tied_x: int                 # elements of x that share their value with another element
    n_tied_y: int
    x_name: str
    y_name: str

    def summary(self) -> str:
        return f"Spearman rank correlation of {self.x_name} with {self.y_name}: {_fmt(self.rho)} over {self.n} pairs."

    def to_markdown(self) -> str:
        return _table(['x', 'y', 'rho', 'n', 'dropped', 'tied x', 'tied y'],
                      [(self.x_name, self.y_name, self.rho, self.n, self.n_dropped, self.n_tied_x, self.n_tied_y)])


def spearman_rank(x, y, *, x_name: str = 'x', y_name: str = 'y') -> RankCorrelation:
    """Spearman's rho between ``x`` and ``y`` (same shape, flattened).

    Ties get average ranks, so rho is the Pearson correlation of the ranks (the same as
    ``scipy.stats.spearmanr``). Non-finite pairs are dropped. Fewer than two pairs, or a
    constant ``x`` or ``y`` after dropping, give NaN. No p-value is given: neighbouring
    cells are not independent, so a textbook p-value would overstate significance.
    """
    x, y = _same_shape(('x', x), ('y', y))
    x, y = x.reshape(-1), y.reshape(-1)
    keep = _finite(x, y)
    xs, ys = x[keep], y[keep]
    n = int(xs.size)

    def tied(v):
        if v.size == 0:
            return 0
        _, counts = np.unique(v, return_counts=True)
        return int(counts[counts > 1].sum())

    rho = math.nan
    if n >= 2:
        rx, ry = _average_ranks(xs), _average_ranks(ys)
        rx, ry = rx - rx.mean(), ry - ry.mean()
        denominator = math.sqrt(float(rx @ rx) * float(ry @ ry))
        if denominator > 0:
            rho = float(np.clip((rx @ ry) / denominator, -1., 1.))
    return RankCorrelation(rho=rho, n=n, n_dropped=int(keep.size - n), n_tied_x=tied(xs), n_tied_y=tied(ys),
                           x_name=str(x_name), y_name=str(y_name))


@dataclass
class IndicatorErrorRanking(_MetricResult):
    """Spearman's rho of each indicator against the per-cell error."""
    correlations: Dict[str, RankCorrelation]
    error: str                    # 'absolute' or 'relative'

    def summary(self) -> str:
        return (f"Rank correlation of {len(self.correlations)} indicators with the {self.error} error "
                f"of the estimate.")

    def to_markdown(self) -> str:
        return _table(['indicator', 'rho', 'n', 'dropped', 'tied indicator values'],
                      [(name, c.rho, c.n, c.n_dropped, c.n_tied_x) for name, c in self.correlations.items()])


def indicator_error_correlation(indicators: Mapping[str, Any], estimate, truth, *,
                                error: str = 'absolute') -> IndicatorErrorRanking:
    """Rank each per-cell indicator against the actual error of ``estimate`` vs ``truth``.

    Args:
        indicators: any mapping of name -> per-cell array shaped like ``estimate`` (a
            plain dict, a ``PropertyField.diagnostics`` dict without its scalar metadata
            keys, or a ``ConfidenceIndicators`` mapping). Scalar entries raise.
        estimate, truth: per-cell arrays.
        error: ``'absolute'`` uses ``|estimate - truth|``; ``'relative'`` uses
            ``|estimate - truth| / |truth|`` (NaN where ``truth == 0``).

    The sign of rho is reported as is: an indicator that grows with uncertainty (kriging
    variance) should correlate positively, one that grows with confidence (kriging
    efficiency, number of holes) negatively.
    """
    estimate, truth = _same_shape(('estimate', estimate), ('truth', truth))
    if error not in ('absolute', 'relative'):
        raise ValueError("error must be 'absolute' or 'relative'")
    err = np.abs(estimate - truth)
    if error == 'relative':
        with np.errstate(divide='ignore', invalid='ignore'):
            err = np.where(truth != 0, err / np.abs(truth), np.nan)
    correlations = {}
    for name, values in indicators.items():
        values = _array(values, f"indicator {name!r}")
        if values.shape != estimate.shape:
            raise ValueError(f"indicator {name!r} has shape {values.shape}, expected {estimate.shape}")
        correlations[str(name)] = spearman_rank(values, err, x_name=str(name), y_name=f"{error} error")
    return IndicatorErrorRanking(correlations=correlations, error=error)


# ---------------------------------------------------------------------------
# M3 -- error by category and monotonicity
# ---------------------------------------------------------------------------

_CATEGORY_FIELDS = ('n_cells', 'tonnes_estimate', 'tonnes_true', 'tonnes_rel_error', 'grade_estimate', 'grade_true',
                    'grade_rel_error', 'content_estimate', 'content_true', 'content_rel_error', 'grade_mae',
                    'grade_mae_rel', 'n_dropped_tonnes', 'n_dropped_grade')


@dataclass
class MonotonicityResult(_MetricResult):
    """Whether a metric grows from Measured to Indicated to Inferred."""
    holds: Optional[bool]          # None when fewer than two categories have a finite value
    values: Dict[str, Optional[float]]
    compared: List[str]            # categories with a finite value, most to least confident
    missing: List[str]             # categories without a finite value (skipped)
    violations: List[Dict[str, Any]]
    strict: bool
    absolute: bool
    metric: Optional[str] = None

    def summary(self) -> str:
        what = self.metric or 'metric'
        state = {True: 'grows', False: 'does not grow', None: 'cannot be tested'}[self.holds]
        return f"Monotonicity: {what} {state} from Measured to Inferred (compared {self.compared})."

    def to_markdown(self) -> str:
        rows = [(c, self.values.get(c)) for c in self.values]
        text = _table(['category', self.metric or 'value'], rows)
        return text + f"\n\nMonotone ({'strict' if self.strict else 'non-strict'}"\
                      f"{', absolute values' if self.absolute else ''}): {_fmt(self.holds)}."


def _category_key(key) -> Category:
    if isinstance(key, Category):
        return key
    if isinstance(key, (int, np.integer)) and not isinstance(key, bool):
        return Category.from_code(int(key))
    return Category(str(key).lower())


def monotonicity_check(values: Mapping[Any, Optional[float]], *, strict: bool, absolute: bool,
                       metric: Optional[str] = None) -> MonotonicityResult:
    """Check ``value(Measured) < value(Indicated) < value(Inferred)`` for an error metric.

    Args:
        values: mapping keyed by ``Category``, its value/label (``'measured'``) or its
            code (1, 2, 3). Unclassified entries are ignored. Missing, ``None`` or NaN
            values are skipped and listed in ``missing``; the order is checked among the
            remaining categories (adjacent pairs, which implies every pair).
        strict: ``True`` needs strictly increasing values, ``False`` allows equal ones.
        absolute: compare ``|value|`` (use for signed relative errors, where a large
            negative bias is a large error).
        metric: optional name recorded in the result.

    ``holds`` is ``None`` when fewer than two categories have a finite value.
    """
    clean: Dict[Category, Optional[float]] = {}
    for key, value in values.items():
        category = _category_key(key)
        if category is Category.UNCLASSIFIED:
            continue
        clean[category] = None if value is None else float(value)
    usable = [c for c in _RANKED if clean.get(c) is not None and math.isfinite(clean[c])]
    missing = [c.value for c in _RANKED if c not in usable]
    compare = {c: abs(clean[c]) if absolute else clean[c] for c in usable}
    violations = []
    for better, worse in zip(usable, usable[1:]):
        ok = compare[better] < compare[worse] if strict else compare[better] <= compare[worse]
        if not ok:
            violations.append(dict(more_confident=better.value, less_confident=worse.value,
                                   value_more_confident=clean[better], value_less_confident=clean[worse]))
    holds = None if len(usable) < 2 else not violations
    return MonotonicityResult(holds=holds, values={c.value: clean.get(c) for c in _RANKED},
                              compared=[c.value for c in usable], missing=missing, violations=violations,
                              strict=bool(strict), absolute=bool(absolute), metric=metric)


@dataclass
class CategoryErrors(_MetricResult):
    """Tonnes, grade and content of the estimate against the truth, per category.

    ``rows`` is keyed by ``Category.value`` (most to least confident, then
    ``'unclassified'``), plus ``'classified'`` (Measured + Indicated + Inferred) and
    ``'total'`` (every selected cell). Each row holds ``_CATEGORY_FIELDS``.
    """
    rows: Dict[str, Dict[str, float]]
    variable: Optional[str]
    weighting: str

    def monotonicity(self, metric: str, *, strict: bool, absolute: bool) -> MonotonicityResult:
        """``monotonicity_check`` of one row field (e.g. ``'grade_mae_rel'``) across categories."""
        if metric not in _CATEGORY_FIELDS:
            raise ValueError(f"unknown metric {metric!r}; choose from {_CATEGORY_FIELDS}")
        return monotonicity_check({c.value: self.rows[c.value][metric] for c in _RANKED}, strict=strict,
                                  absolute=absolute, metric=metric)

    def summary(self) -> str:
        var = f" of {self.variable}" if self.variable else ''
        return f"Estimate{var} against the truth by confidence category ({self.weighting})."

    def to_markdown(self) -> str:
        header = ['category', 'cells', 'tonnes est', 'tonnes true', 'tonnes rel err', 'grade est', 'grade true',
                  'grade rel err', 'content rel err', 'grade MAE', 'grade MAE rel']
        rows = [(name, r['n_cells'], r['tonnes_estimate'], r['tonnes_true'], r['tonnes_rel_error'],
                 r['grade_estimate'], r['grade_true'], r['grade_rel_error'], r['content_rel_error'], r['grade_mae'],
                 r['grade_mae_rel']) for name, r in self.rows.items()]
        return _table(header, rows)


def _category_row(cells, t_est, t_true, g_est, g_true) -> Dict[str, float]:
    tonnes_ok = cells & _finite(t_est, t_true)
    grade_ok = tonnes_ok & _finite(g_est, g_true)
    tonnes_e, tonnes_t = math.fsum(t_est[tonnes_ok]), math.fsum(t_true[tonnes_ok])
    we, wt = t_est[grade_ok], t_true[grade_ok]
    ge, gt = g_est[grade_ok], g_true[grade_ok]
    content_e, content_t = math.fsum(we * ge), math.fsum(wt * gt)
    grade_e, grade_t = _ratio(content_e, math.fsum(we)), _ratio(content_t, math.fsum(wt))
    mae = _ratio(math.fsum(wt * np.abs(ge - gt)), math.fsum(wt))
    return dict(n_cells=int(cells.sum()), tonnes_estimate=tonnes_e, tonnes_true=tonnes_t,
                tonnes_rel_error=_relative_error(tonnes_e, tonnes_t), grade_estimate=grade_e, grade_true=grade_t,
                grade_rel_error=_relative_error(grade_e, grade_t), content_estimate=content_e,
                content_true=content_t, content_rel_error=_relative_error(content_e, content_t), grade_mae=mae,
                grade_mae_rel=_ratio(mae, grade_t), n_dropped_tonnes=int(cells.sum() - tonnes_ok.sum()),
                n_dropped_grade=int(tonnes_ok.sum() - grade_ok.sum()))


def error_by_category(category, *, tonnes_estimate, tonnes_true, grade_estimate, grade_true, mask=None,
                      variable: Optional[str] = None) -> CategoryErrors:
    """Relative error of tonnes, grade and contained content per confidence category.

    Args:
        category: int ``Category.code`` per cell, or a ``ClassificationResult`` (its
            ``category`` array is used).
        tonnes_estimate, tonnes_true: per-cell tonnes (t) of the estimate (estimated
            density and domain fractions) and of the truth for the same cells.
        grade_estimate, grade_true: per-cell grades in the same unit.
        mask: optional bool selection applied to every category (for example the
            RPEEE mask of the estimate); ``None`` selects every cell.
        variable: grade name recorded in the result.

    Per category, over the selected cells of that category:

    * tonnes: sums over cells with finite estimated and true tonnes;
    * grade: tonnage-weighted means, ``sum(t g) / sum(t)``, each side with its own
      tonnes, over cells where tonnes and both grades are finite; content is
      ``sum(t g)`` over the same cells;
    * relative errors are ``(estimate - truth) / truth``; NaN for a zero truth;
    * ``grade_mae`` is the true-tonnes weighted mean of ``|g_est - g_true|`` (local
      accuracy, which does not cancel out like the global bias) and ``grade_mae_rel``
      divides it by the true grade of the category.

    A category without cells has zero tonnes and NaN grades and errors.
    """
    codes = np.asarray(getattr(category, 'category', category))
    if codes.ndim != 1 or not np.issubdtype(codes.dtype, np.integer):
        raise ValueError("category must be a 1-D integer array of Category codes")
    t_est, t_true, g_est, g_true = _same_shape(('tonnes_estimate', tonnes_estimate), ('tonnes_true', tonnes_true),
                                               ('grade_estimate', grade_estimate), ('grade_true', grade_true))
    if t_est.shape != codes.shape:
        raise ValueError(f"per-cell arrays have shape {t_est.shape}, category has {codes.shape}")
    valid_codes = [c.code for c in CATEGORY_ORDER]
    if not np.isin(codes, valid_codes).all():
        raise ValueError(f"category holds values that are not Category codes {valid_codes}")
    selected = np.ones(codes.shape, dtype=bool) if mask is None else np.asarray(mask)
    if selected.dtype != bool or selected.shape != codes.shape:
        raise ValueError("mask must be a boolean array shaped like category")
    rows = {c.value: _category_row(selected & (codes == c.code), t_est, t_true, g_est, g_true) for c in CATEGORY_ORDER}
    rows['classified'] = _category_row(selected & (codes != Category.UNCLASSIFIED.code), t_est, t_true, g_est, g_true)
    rows['total'] = _category_row(selected, t_est, t_true, g_est, g_true)
    return CategoryErrors(rows=rows, variable=variable,
                          weighting='grades weighted by tonnes; MAE weighted by true tonnes')


# ---------------------------------------------------------------------------
# M5 -- domain probability
# ---------------------------------------------------------------------------

def _probability_pairs(probability, outcome):
    p, o = _same_shape(('probability', probability), ('outcome', outcome))
    p, o = p.reshape(-1), o.reshape(-1)
    keep = _finite(p, o)
    p, o = p[keep], o[keep]
    if np.any((p < 0) | (p > 1)):
        raise ValueError("probabilities must lie in [0, 1]")
    if not np.isin(o, (0., 1.)).all():
        raise ValueError("outcomes must be 0/1 (or bool)")
    return p, o, int(keep.size - p.size)


def brier_score(probability, outcome) -> float:
    """Mean of ``(probability - outcome)**2`` over finite pairs; NaN without pairs.

    ``outcome`` is the actual membership (bool or 0/1), e.g. ``truth_lith == lith_id``.
    """
    p, o, _ = _probability_pairs(probability, outcome)
    return float(np.mean((p - o) ** 2)) if p.size else math.nan


@dataclass
class ProbabilityReliability(_MetricResult):
    """Binned reliability of a probability forecast and the Murphy decomposition.

    ``brier = reliability - resolution + uncertainty + within_bin``; ``within_bin`` is 0
    when every forecast in a bin has the same value and otherwise collects the effect of
    forecast spread inside bins. ``skill = 1 - brier / uncertainty`` (Brier skill score
    against the base rate; NaN when ``uncertainty == 0``). Empty bins hold NaN means.
    """
    bin_edges: np.ndarray
    count: np.ndarray
    mean_forecast: np.ndarray
    observed_frequency: np.ndarray
    ci_low: np.ndarray
    ci_high: np.ndarray
    confidence: float
    brier: float
    reliability: float
    resolution: float
    uncertainty: float
    within_bin: float
    skill: float
    base_rate: float
    n: int
    n_dropped: int

    def summary(self) -> str:
        return (f"Brier score {_fmt(self.brier)} (reliability {_fmt(self.reliability)}, resolution "
                f"{_fmt(self.resolution)}, uncertainty {_fmt(self.uncertainty)}) over {self.n} cells.")

    def to_markdown(self) -> str:
        rows = [(f"[{_fmt(lo)}, {_fmt(hi)}{']' if k == len(self.count) - 1 else ')'}", int(c), f, o,
                 f"[{_fmt(a)}, {_fmt(b)}]")
                for k, (lo, hi, c, f, o, a, b) in enumerate(zip(self.bin_edges[:-1], self.bin_edges[1:], self.count,
                                                                self.mean_forecast, self.observed_frequency,
                                                                self.ci_low, self.ci_high))]
        text = _table(['bin', 'cells', 'mean probability', 'observed frequency', f'CI ({self.confidence:g})'], rows)
        scores = _table(['Brier', 'reliability', 'resolution', 'uncertainty', 'within bin', 'skill', 'base rate'],
                        [(self.brier, self.reliability, self.resolution, self.uncertainty, self.within_bin,
                          self.skill, self.base_rate)])
        return text + '\n\n' + scores


def probability_reliability(probability, outcome, *, bins: Union[int, Sequence[float]],
                            confidence: float) -> ProbabilityReliability:
    """Reliability diagram data and Brier decomposition for a probability forecast.

    Args:
        probability: forecast probability per cell (e.g. ``DomainEnsemble.probability``).
        outcome: actual membership per cell (bool or 0/1).
        bins: number of equal-width bins on ``[0, 1]`` or increasing edges from 0 to 1.
            Bins are ``[e_k, e_k+1)``, the last one closed, so a probability of 1 falls
            in the last bin.
        confidence: level of the Wilson interval on each bin's observed frequency.
    """
    p, o, dropped = _probability_pairs(probability, outcome)
    if isinstance(bins, (int, np.integer)) and not isinstance(bins, bool):
        if bins < 1:
            raise ValueError("bins must be at least 1")
        edges = np.linspace(0., 1., int(bins) + 1)
    else:
        edges = np.asarray(bins, dtype=float)
        if edges.ndim != 1 or edges.size < 2 or edges[0] != 0. or edges[-1] != 1. or np.any(np.diff(edges) <= 0):
            raise ValueError("bin edges must increase strictly from 0 to 1")
    _check_level(confidence, 'confidence')
    n_bins = edges.size - 1
    index = np.clip(np.searchsorted(edges, p, side='right') - 1, 0, n_bins - 1)
    count = np.bincount(index, minlength=n_bins).astype(int)
    sum_f = np.bincount(index, weights=p, minlength=n_bins)
    sum_o = np.bincount(index, weights=o, minlength=n_bins)
    with np.errstate(invalid='ignore', divide='ignore'):
        mean_f = np.where(count > 0, sum_f / np.maximum(count, 1), np.nan)
        freq = np.where(count > 0, sum_o / np.maximum(count, 1), np.nan)
    ci = np.array([wilson_interval(s, c, confidence=confidence) for s, c in zip(sum_o, count)]).reshape(n_bins, 2)
    n = int(p.size)
    if n:
        brier = float(np.mean((p - o) ** 2))
        base = float(o.mean())
        filled = count > 0
        reliability = float(np.sum(count[filled] * (mean_f[filled] - freq[filled]) ** 2) / n)
        resolution = float(np.sum(count[filled] * (freq[filled] - base) ** 2) / n)
        uncertainty = base * (1. - base)
        within = brier - (reliability - resolution + uncertainty)
        skill = 1. - brier / uncertainty if uncertainty > 0 else math.nan
    else:
        brier = base = reliability = resolution = uncertainty = within = skill = math.nan
    return ProbabilityReliability(bin_edges=edges, count=count, mean_forecast=mean_f, observed_frequency=freq,
                                  ci_low=ci[:, 0], ci_high=ci[:, 1], confidence=float(confidence), brier=brier,
                                  reliability=reliability, resolution=resolution, uncertainty=uncertainty,
                                  within_bin=within, skill=skill, base_rate=base, n=n, n_dropped=dropped)


# ---------------------------------------------------------------------------
# M6 -- tonnage against references
# ---------------------------------------------------------------------------

@dataclass
class TonnageComparison(_MetricResult):
    """One estimated quantity (tonnes, volume) against named references."""
    estimate: float
    references: Dict[str, float]
    abs_error: Dict[str, float]   # estimate - reference
    rel_error: Dict[str, float]   # (estimate - reference) / reference; NaN for a zero reference
    quantity: str
    unit: Optional[str]

    def summary(self) -> str:
        return (f"Estimated {self.quantity} {_fmt(self.estimate)} against "
                + ', '.join(f"{k} ({_fmt(v)})" for k, v in self.rel_error.items()) + ' relative error.')

    def to_markdown(self) -> str:
        unit = f" ({self.unit})" if self.unit else ''
        return _table(['reference', f'{self.quantity}{unit}', f'estimate{unit}', 'error', 'relative error'],
                      [(k, self.references[k], self.estimate, self.abs_error[k], self.rel_error[k])
                       for k in self.references])


def tonnage_error(estimate: float, references: Mapping[str, float], *, quantity: str,
                  unit: Optional[str] = None) -> TonnageComparison:
    """Error of a scalar ``estimate`` against each reference (for example ``truth``, ``mesh``).

    ``quantity`` names what is compared (``'tonnes'``, ``'volume'``) and ``unit`` its unit.
    A non-finite estimate or reference gives NaN errors for that reference.
    """
    if not references:
        raise ValueError("references must name at least one reference value")
    estimate = float(estimate)
    refs = {str(k): float(v) for k, v in references.items()}
    abs_error = {k: (estimate - v) if math.isfinite(estimate) and math.isfinite(v) else math.nan
                 for k, v in refs.items()}
    rel_error = {k: _relative_error(estimate, v) for k, v in refs.items()}
    return TonnageComparison(estimate=estimate, references=refs, abs_error=abs_error, rel_error=rel_error,
                             quantity=str(quantity), unit=unit)


# ---------------------------------------------------------------------------
# M7 -- grade-tonnage curves
# ---------------------------------------------------------------------------

def grade_tonnage_arrays(cell_tonnes, grade, cutoffs: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """Tonnes and grade above each cut-off from per-cell arrays.

    Same rule as ``property_estimation.tonnage.grade_tonnage_curve``: a cell counts at
    cut-off ``c`` when its grade is finite and ``>= c`` and its tonnes are non-zero;
    tonnes are plain sums, so a NaN tonnage in a selected cell propagates (missing
    density is never hidden); the grade is ``sum(t g) / sum(t)``, NaN with no tonnes.
    ``grade`` may be ``(n_cells,)`` or ``(n_real, n_cells)``; the outputs are ``(k,)`` or
    ``(n_real, k)``. Cut-offs are required (no default).
    """
    tonnes = _array(cell_tonnes, 'cell_tonnes').reshape(-1)
    values = _array(grade, 'grade')
    single = values.ndim == 1
    values = values[None, :] if single else values
    if values.ndim != 2 or values.shape[1] != tonnes.size:
        raise ValueError(f"grade has shape {np.shape(grade)}; expected ({tonnes.size},) or (n_real, {tonnes.size})")
    cutoffs = np.asarray(cutoffs, dtype=float)
    if cutoffs.ndim != 1 or cutoffs.size == 0 or not np.all(np.isfinite(cutoffs)):
        raise ValueError("cutoffs must be a non-empty 1-D sequence of finite values")
    t_out = np.zeros((len(values), cutoffs.size))
    g_out = np.full((len(values), cutoffs.size), np.nan)
    for r, row in enumerate(values):
        for k, cutoff in enumerate(cutoffs):
            with np.errstate(invalid='ignore'):
                selected = np.isfinite(row) & (row >= cutoff) & (tonnes != 0)
            t = tonnes[selected]
            t_out[r, k] = np.sum(t)
            if t_out[r, k] > 0:
                g_out[r, k] = np.sum(t * row[selected]) / t_out[r, k]
    return (t_out[0], g_out[0]) if single else (t_out, g_out)


def _curve(value, name: str, cutoffs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if hasattr(value, 'tonnes') and hasattr(value, 'grade'):
        own = getattr(value, 'cutoffs', None)
        if own is not None and (np.shape(own) != cutoffs.shape or not np.allclose(own, cutoffs)):
            raise ValueError(f"{name} was built on other cut-offs")
        tonnes, grade = value.tonnes, value.grade
    else:
        tonnes, grade = value
    tonnes, grade = _same_shape((f"{name} tonnes", tonnes), (f"{name} grade", grade))
    if tonnes.shape[-1] != cutoffs.size or tonnes.ndim > 2:
        raise ValueError(f"{name} must be (k,) or (n_real, k) with k = {cutoffs.size} cut-offs")
    return tonnes, grade


def _metal(tonnes, grade):
    """Content ``t * g``, 0 where there are no tonnes (the grade is then NaN)."""
    with np.errstate(invalid='ignore'):
        return np.where(tonnes == 0, 0., tonnes * grade)


@dataclass
class GradeTonnageComparison(_MetricResult):
    """Candidate grade-tonnage curves (kriged, simulated) against the true curve.

    ``curves[name]`` holds the candidate's tonnes, grade and metal per cut-off (for an
    ensemble: the mean tonnes, the mean metal, and grade = mean metal / mean tonnes),
    their relative errors against the truth, and, for an ensemble with ``band``, the
    central band and whether the truth lies inside it. ``summary_errors[name]`` gives
    the mean and maximum absolute relative error over cut-offs with a finite error.
    """
    cutoffs: np.ndarray
    truth: Dict[str, np.ndarray]
    curves: Dict[str, Dict[str, Any]]
    summary_errors: Dict[str, Dict[str, float]]
    band: Optional[float]

    def summary(self) -> str:
        parts = [f"{name}: tonnes {_fmt(s['tonnes_mean_abs_rel_error'])}, metal {_fmt(s['metal_mean_abs_rel_error'])}"
                 for name, s in self.summary_errors.items()]
        return "Grade-tonnage curves against the truth (mean |relative error|): " + '; '.join(parts) + '.'

    def to_markdown(self) -> str:
        header = ['curve', 'tonnes mean abs rel err', 'tonnes max', 'grade mean abs rel err', 'grade max',
                  'metal mean abs rel err', 'metal max', 'cut-offs used']
        if self.band is not None:
            header += [f'truth in {self.band:g} band (tonnes/grade/metal)']
        rows = []
        for name, s in self.summary_errors.items():
            row = [name, s['tonnes_mean_abs_rel_error'], s['tonnes_max_abs_rel_error'], s['grade_mean_abs_rel_error'],
                   s['grade_max_abs_rel_error'], s['metal_mean_abs_rel_error'], s['metal_max_abs_rel_error'],
                   s['n_cutoffs']]
            if self.band is not None:
                cov = [s.get(f"{q}_band_coverage") for q in ('tonnes', 'grade', 'metal')]
                row.append('n/a' if cov[0] is None else '/'.join(_fmt(v) for v in cov))
            rows.append(row)
        return _table(header, rows)


def _abs_rel_stats(values: np.ndarray) -> Tuple[float, float, int]:
    values = np.abs(values[np.isfinite(values)])
    return (float(values.mean()), float(values.max()), int(values.size)) if values.size else (math.nan, math.nan, 0)


def compare_grade_tonnage(cutoffs: Sequence[float], truth, candidates: Mapping[str, Any], *,
                          band: Optional[float] = None) -> GradeTonnageComparison:
    """Compare grade-tonnage curves against the true curve at the same cut-offs.

    Args:
        cutoffs: the cut-offs ``(k,)`` shared by every curve.
        truth: ``(tonnes, grade)`` arrays ``(k,)`` or an object with ``tonnes``/``grade``
            (and optionally ``cutoffs``), such as ``tonnage.GradeTonnageCurve``.
        candidates: name -> curve in the same form; arrays may be ``(k,)`` (an estimate)
            or ``(n_real, k)`` (realizations).
        band: optional central level (e.g. 0.8) of a band over realizations; for each
            ensemble the share of cut-offs whose true tonnes, grade and metal lie inside
            the band is reported. Cut-offs are nested, so this share has no binomial
            interval.

    Relative errors are ``(candidate - truth) / truth`` per cut-off; NaN where the truth is
    0 or either side is NaN (e.g. the grade above a cut-off without tonnes). An estimate
    curve is smoothed and usually overstates tonnes at high cut-offs; a point-support
    simulated curve overstates selectivity (see ``tonnage.grade_tonnage_curve``).
    """
    cutoffs = np.asarray(cutoffs, dtype=float)
    if cutoffs.ndim != 1 or cutoffs.size == 0 or not np.all(np.isfinite(cutoffs)):
        raise ValueError("cutoffs must be a non-empty 1-D sequence of finite values")
    if band is not None:
        band = _check_level(band, 'band')
    if not candidates:
        raise ValueError("candidates must hold at least one curve")
    t_true, g_true = _curve(truth, 'truth', cutoffs)
    if t_true.ndim != 1:
        raise ValueError("the true curve must be one curve (k,)")
    m_true = _metal(t_true, g_true)
    truth_out = dict(tonnes=t_true, grade=g_true, metal=m_true)
    curves, summaries = {}, {}
    for name, value in candidates.items():
        tonnes, grade = _curve(value, str(name), cutoffs)
        metal = _metal(tonnes, grade)
        entry: Dict[str, Any] = {}
        if tonnes.ndim == 2:
            mean_t, mean_m = tonnes.mean(axis=0), metal.mean(axis=0)
            with np.errstate(invalid='ignore', divide='ignore'):
                mean_g = np.where(mean_t > 0, mean_m / np.where(mean_t > 0, mean_t, 1.), np.nan)
            entry.update(n_realizations=int(tonnes.shape[0]))
        else:
            mean_t, mean_g, mean_m = tonnes, grade, metal
        entry.update(tonnes=mean_t, grade=mean_g, metal=mean_m)
        stats = {}
        for q, est, ref in (('tonnes', mean_t, t_true), ('grade', mean_g, g_true), ('metal', mean_m, m_true)):
            with np.errstate(invalid='ignore', divide='ignore'):
                rel = np.where(np.isfinite(est) & np.isfinite(ref) & (ref != 0), (est - ref) / np.where(ref != 0, ref, 1.),
                               np.nan)
            entry[f"{q}_rel_error"] = rel
            mean_abs, max_abs, used = _abs_rel_stats(rel)
            stats[f"{q}_mean_abs_rel_error"], stats[f"{q}_max_abs_rel_error"] = mean_abs, max_abs
            stats[f"{q}_n_cutoffs"] = used
        stats['n_cutoffs'] = stats['tonnes_n_cutoffs']
        if band is not None and tonnes.ndim == 2:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                for q, ens, ref in (('tonnes', tonnes, t_true), ('grade', grade, g_true), ('metal', metal, m_true)):
                    lo, hi = np.nanquantile(ens, [(1. - band) / 2., (1. + band) / 2.], axis=0)
                    ok = np.isfinite(lo) & np.isfinite(hi) & np.isfinite(ref)
                    inside = ok & (ref >= lo) & (ref <= hi)
                    entry[f"{q}_band"] = (lo, hi)
                    entry[f"{q}_in_band"] = np.where(ok, inside, False)
                    stats[f"{q}_band_coverage"] = float(inside[ok].mean()) if ok.any() else math.nan
        curves[str(name)] = entry
        summaries[str(name)] = stats
    return GradeTonnageComparison(cutoffs=cutoffs, truth=truth_out, curves=curves, summary_errors=summaries,
                                  band=band)


# ---------------------------------------------------------------------------
# collector
# ---------------------------------------------------------------------------

@dataclass
class MetricsReport:
    """Named evaluation results of one study (for RESULTS.md and the run record).

    Args:
        title: study name (e.g. "Regular drilling at a/2, 20 truth seeds").
        results: name -> metric result (any object with ``to_dict``/``to_markdown``, such
            as the results above) or a plain scalar/string.
        metadata: JSON-friendly study description (seeds, drilling, estimator settings).
        notes: free-text caveats printed under the title.
    """
    title: str
    results: Dict[str, Any] = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    def add(self, name: str, result: Any) -> Any:
        """Add ``result`` under a new ``name`` and return it."""
        name = str(name)
        if not name.strip():
            raise ValueError("name must be a non-empty string")
        if name in self.results:
            raise ValueError(f"a result named {name!r} already exists")
        scalar = result is None or isinstance(result, (str, bool, int, float, np.generic))
        if not (scalar or (hasattr(result, 'to_dict') and hasattr(result, 'to_markdown'))):
            raise TypeError("result must provide to_dict() and to_markdown(), or be a number or string")
        self.results[name] = result
        return result

    def _result_dict(self, result) -> Any:
        if hasattr(result, 'to_dict'):
            return dict(result_type=type(result).__name__, **result.to_dict())
        return jsonable(result)

    def to_dict(self) -> Dict[str, Any]:
        return dict(title=self.title, metadata=jsonable(dict(self.metadata)), notes=list(self.notes),
                    results={name: self._result_dict(r) for name, r in self.results.items()})

    def to_evidence(self) -> List[EvidenceItem]:
        """One ``X-evaluation-metrics`` item holding every result (no counterpart item)."""
        return [EvidenceItem(EVIDENCE_ID, EvidenceKind.DIAGNOSTIC,
                             f"Synthetic-truth evaluation '{self.title}' with {len(self.results)} metric results.",
                             self.to_dict())]

    def to_markdown(self, *, heading_level: int = 2) -> str:
        """Markdown section: title heading, notes, metadata, then one sub-heading per result."""
        if int(heading_level) < 1:
            raise ValueError("heading_level must be at least 1")
        h = '#' * int(heading_level)
        parts = [f"{h} {self.title}"]
        if self.notes:
            parts.append('\n'.join(f"- {note}" for note in self.notes))
        if self.metadata:
            parts.append(_table(['setting', 'value'], [(k, v if np.ndim(v) == 0 else str(jsonable(v)))
                                                     for k, v in self.metadata.items()]))
        scalars = [(name, r) for name, r in self.results.items() if not hasattr(r, 'to_markdown')]
        for name, result in self.results.items():
            if hasattr(result, 'to_markdown'):
                parts.append(f"{h}# {name}\n\n{result.to_markdown()}")
        if scalars:
            parts.append(f"{h}# Scalars\n\n" + _table(['metric', 'value'], scalars))
        return '\n\n'.join(parts) + '\n'
