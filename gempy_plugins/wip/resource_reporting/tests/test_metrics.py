"""E2: evaluation metrics (evaluation/metrics.py), hand-checked on tiny arrays."""
import importlib
import inspect
import json
import math

import numpy as np
import pytest

from gempy_plugins.wip.resource_reporting.contracts import (
    REPORT_ITEM_IDS, Category, ClassificationResult, EvidenceItem)
from gempy_plugins.wip.resource_reporting.evaluation import metrics as m

NAN = np.nan
ID = REPORT_ITEM_IDS['evaluation'][0]


# ---------------------------------------------------------------------------
# Wilson interval and coverage
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('successes, n, low, high', [
    (8, 10, 0.4902, 0.9433),     # hand-computed from the Wilson score formula
    (0, 10, 0.0, 0.2775),
    (10, 10, 0.7225, 1.0),
    (1, 2, 0.0945, 0.9055),
    (50, 100, 0.4038, 0.5962),
])
def test_wilson_interval_known_values(successes, n, low, high):
    lo, hi = m.wilson_interval(successes, n, confidence=.95)
    assert lo == pytest.approx(low, abs=5e-5)
    assert hi == pytest.approx(high, abs=5e-5)


def test_wilson_interval_matches_scipy():
    scipy_stats = pytest.importorskip('scipy.stats')
    for k, n in [(0, 7), (3, 7), (7, 7), (41, 120)]:
        ci = scipy_stats.binomtest(k, n).proportion_ci(confidence_level=.9, method='wilson')
        assert m.wilson_interval(k, n, confidence=.9) == pytest.approx((ci.low, ci.high), abs=1e-12)


def test_wilson_interval_degenerate_and_invalid():
    assert all(math.isnan(v) for v in m.wilson_interval(0, 0, confidence=.9))
    lo, hi = m.wilson_interval(0, 5, confidence=.9)
    assert lo == 0. and 0 < hi < 1
    lo, hi = m.wilson_interval(5, 5, confidence=.9)
    assert hi == 1. and 0 < lo < 1
    # wider with higher confidence
    assert m.wilson_interval(3, 10, confidence=.99)[0] < m.wilson_interval(3, 10, confidence=.8)[0]
    for bad in (dict(successes=11, n=10), dict(successes=-1, n=10)):
        with pytest.raises(ValueError):
            m.wilson_interval(bad['successes'], bad['n'], confidence=.95)
    for conf in (0., 1., 1.5):
        with pytest.raises(ValueError):
            m.wilson_interval(1, 2, confidence=conf)


def test_interval_coverage_hand_check_and_nan_policy():
    truth = np.array([1., 2., 3., 4., NAN, 6.])
    lo = np.array([0., 2., 3.5, 3., 0., NAN])
    hi = np.array([2., 3., 4., 4., 1., 7.])
    r = m.interval_coverage(truth, lo, hi, confidence=.95, nominal=.8)
    # pairs 0..3 usable; 0 inside, 1 on lower bound (inclusive), 2 below, 3 on upper bound
    assert (r.n, r.n_covered, r.n_below, r.n_above, r.n_dropped) == (4, 3, 1, 0, 2)
    assert r.coverage == .75
    assert (r.ci_low, r.ci_high) == pytest.approx(m.wilson_interval(3, 4, confidence=.95))
    assert r.mean_width == pytest.approx(np.mean([2., 1., .5, 1.]))
    assert r.nominal_in_ci is True
    assert r.to_dict()['nominal_in_ci'] is True


def test_interval_coverage_perfect_empty_and_invalid():
    truth = np.arange(5.)
    perfect = m.interval_coverage(truth, truth - 1, truth + 1, confidence=.95)
    assert perfect.coverage == 1. and perfect.ci_high == 1. and perfect.nominal_in_ci is None
    none = m.interval_coverage(truth, truth + 1, truth + 2, confidence=.95)
    assert none.coverage == 0. and none.ci_low == 0. and none.n_below == 5
    empty = m.interval_coverage(np.full(3, NAN), np.zeros(3), np.ones(3), confidence=.95)
    assert empty.n == 0 and math.isnan(empty.coverage) and math.isnan(empty.ci_low) and empty.n_dropped == 3
    empty_eff = m.interval_coverage(np.full(3, NAN), np.zeros(3), np.ones(3), confidence=.95, n_effective=2)
    assert empty_eff.n == 0 and math.isnan(empty_eff.ci_low) and math.isnan(empty_eff.ci_high)
    with pytest.raises(ValueError):
        m.interval_coverage(np.full(3, NAN), np.zeros(3), np.ones(3), confidence=.95, n_effective=0)
    with pytest.raises(ValueError, match='lo <= hi'):
        m.interval_coverage(truth, truth + 1, truth, confidence=.95)
    with pytest.raises(ValueError, match='same shape'):
        m.interval_coverage(truth, truth[:4], truth, confidence=.95)
    with pytest.raises(ValueError):
        m.interval_coverage(truth, truth - 1, truth + 1, confidence=.95, nominal=1.)


def test_interval_coverage_effective_sample_size_widens_ci():
    rng = np.random.default_rng(0)
    truth = rng.normal(size=400)
    lo, hi = -np.ones(400), np.ones(400)
    full = m.interval_coverage(truth, lo, hi, confidence=.95)
    eff = m.interval_coverage(truth, lo, hi, confidence=.95, n_effective=40)
    assert eff.coverage == full.coverage
    assert (eff.ci_high - eff.ci_low) > 2.5 * (full.ci_high - full.ci_low)
    assert (eff.ci_low, eff.ci_high) == pytest.approx(
        m.wilson_interval(full.coverage * 40, 40, confidence=.95))
    with pytest.raises(ValueError):
        m.interval_coverage(truth, lo, hi, confidence=.95, n_effective=401)


def test_gaussian_intervals_and_reliability_curve_on_standard_normal():
    rng = np.random.default_rng(1)
    truth = rng.normal(size=20000)
    intervals = m.gaussian_intervals(np.zeros_like(truth), np.ones_like(truth), [.9, .5, .8])
    assert intervals[.5][1][0] == pytest.approx(0.6744898, abs=1e-6)
    curve = m.reliability_curve(truth, intervals, confidence=.99)
    np.testing.assert_allclose(curve.nominal, [.5, .8, .9])          # sorted
    np.testing.assert_allclose(curve.coverage, curve.nominal, atol=.015)
    assert all(r.nominal_in_ci for r in curve.results)
    assert curve.mean_abs_deviation < .015
    with pytest.raises(ValueError, match='non-negative'):
        m.gaussian_intervals([0.], [-1.], [.5])
    zero = m.gaussian_intervals([1.], [-1e-18], [.5])                # round-off clipped
    assert zero[.5][0][0] == zero[.5][1][0] == 1.


def test_central_intervals_hand_check():
    samples = np.array([[0., 10., NAN], [1., 20., NAN], [2., 30., NAN], [3., 40., NAN], [4., 50., NAN]])
    out = m.central_intervals(samples, [.5])
    lo, hi = out[.5]
    np.testing.assert_allclose(lo[:2], [1., 20.])     # 25 % quantile, linear
    np.testing.assert_allclose(hi[:2], [3., 40.])
    assert np.isnan(lo[2]) and np.isnan(hi[2])
    with pytest.raises(ValueError):
        m.central_intervals(np.zeros(4), [.5])


def test_pool_coverage_replicates():
    truth = np.zeros(10)
    results = []
    for covered in (6, 8, 10):
        hi = np.where(np.arange(10) < covered, 1., -.5)
        results.append(m.interval_coverage(truth, np.full(10, -1.), hi, confidence=.95, nominal=.8))
    empty = m.interval_coverage(np.full(2, NAN), np.zeros(2), np.ones(2), confidence=.95, nominal=.8)
    pooled = m.pool_coverage(results + [empty], confidence=.95)
    assert (pooled.n, pooled.n_covered, pooled.n_replicates, pooled.n_skipped) == (30, 24, 3, 1)
    assert pooled.coverage == pytest.approx(.8)
    assert pooled.replicate_mean == pytest.approx(.8)
    assert pooled.replicate_std == pytest.approx(.2)
    half = 4.302653 * .2 / math.sqrt(3)                               # t_{0.975, 2}
    assert (pooled.replicate_ci_low, pooled.replicate_ci_high) == pytest.approx((.8 - half, 1.), abs=1e-5)  # clipped
    assert (pooled.ci_low, pooled.ci_high) == pytest.approx(m.wilson_interval(24, 30, confidence=.95))
    single = m.pool_coverage(results[:1], confidence=.95)
    assert math.isnan(single.replicate_ci_low) and math.isnan(single.replicate_std)
    other = m.interval_coverage(truth, truth - 1, truth + 1, confidence=.95, nominal=.5)
    with pytest.raises(ValueError, match='nominal'):
        m.pool_coverage([results[0], other], confidence=.95)


# ---------------------------------------------------------------------------
# Spearman
# ---------------------------------------------------------------------------

def test_spearman_hand_values():
    assert m.spearman_rank([1, 2, 3, 4], [1, 3, 2, 4]).rho == pytest.approx(.8)       # 1 - 6*2/(4*15)
    assert m.spearman_rank([1, 2, 3], [30, 20, 10]).rho == pytest.approx(-1.)
    assert m.spearman_rank([1, 2, 3], [1, 4, 9]).rho == pytest.approx(1.)             # monotone, not linear
    tied = m.spearman_rank([1, 2, 2, 3], [1, 2, 3, 4])
    assert tied.rho == pytest.approx(4.5 / math.sqrt(4.5 * 5.))                       # average ranks
    assert tied.n_tied_x == 2 and tied.n_tied_y == 0


def test_spearman_matches_scipy_with_ties():
    scipy_stats = pytest.importorskip('scipy.stats')
    rng = np.random.default_rng(3)
    x = rng.integers(0, 5, 200).astype(float)
    y = x + rng.integers(0, 3, 200)
    assert m.spearman_rank(x, y).rho == pytest.approx(scipy_stats.spearmanr(x, y)[0], abs=1e-12)


def test_spearman_nan_and_degenerate():
    r = m.spearman_rank([1., NAN, 3., 4., np.inf], [1., 2., NAN, 0., 5.])
    assert (r.n, r.n_dropped) == (2, 3) and r.rho == pytest.approx(-1.)
    assert math.isnan(m.spearman_rank([1., 1., 1.], [1., 2., 3.]).rho)                # constant input
    assert math.isnan(m.spearman_rank([1.], [2.]).rho)
    assert m.spearman_rank([NAN], [NAN]).n == 0
    with pytest.raises(ValueError):
        m.spearman_rank([1, 2], [1, 2, 3])


def test_indicator_error_correlation_accepts_plain_mapping():
    truth = np.array([1., 2., 3., 4., 5.])
    estimate = truth + np.array([.1, -.2, .4, -.8, NAN])       # |error| = .1 .2 .4 .8 nan
    indicators = {'kriging_variance': np.array([1., 2., 3., 4., 5.]),
                  'kriging_efficiency': np.array([.9, .8, .7, .6, .5]),
                  'x_flat': np.ones(5)}
    out = m.indicator_error_correlation(indicators, estimate, truth)
    assert out.correlations['kriging_variance'].rho == pytest.approx(1.)
    assert out.correlations['kriging_efficiency'].rho == pytest.approx(-1.)
    assert math.isnan(out.correlations['x_flat'].rho)
    assert out.correlations['kriging_variance'].n_dropped == 1
    rel = m.indicator_error_correlation({'k': np.array([1., 2., 3., 4.])}, np.array([1., 3., 0., 2.]),
                                        np.array([0., 2., 1., 4.]), error='relative')
    assert rel.correlations['k'].n == 3                       # truth == 0 gives NaN relative error
    assert '| kriging_variance | 1 |' in out.to_markdown()
    with pytest.raises(ValueError, match='shape'):
        m.indicator_error_correlation({'k': np.ones(3)}, estimate, truth)
    with pytest.raises(ValueError):
        m.indicator_error_correlation(indicators, estimate, truth, error='squared')


# ---------------------------------------------------------------------------
# Error by category and monotonicity
# ---------------------------------------------------------------------------

def _category_case():
    category = np.array([1, 1, 2, 2, 3, 3, 0], dtype=np.int8)
    t_est = np.array([10., 10., 10., 10., 10., 10., 5.])
    t_true = np.array([10., 10., 12., 8., 20., 10., 5.])
    g_est = np.array([1., 2., 1., 1., 2., 2., 9.])
    g_true = np.array([1., 2., 2., 1., 1., 1., NAN])
    return category, t_est, t_true, g_est, g_true


def test_error_by_category_hand_check():
    category, t_est, t_true, g_est, g_true = _category_case()
    out = m.error_by_category(category, tonnes_estimate=t_est, tonnes_true=t_true, grade_estimate=g_est,
                              grade_true=g_true, variable='cu')
    measured, indicated, inferred = out.rows['measured'], out.rows['indicated'], out.rows['inferred']
    # Measured: exact
    assert measured['tonnes_rel_error'] == 0. and measured['grade_rel_error'] == 0. and measured['grade_mae'] == 0.
    # Indicated: tonnes 20 vs 20; grade 1 vs (12*2 + 8*1)/20 = 1.6; content 20 vs 32
    assert indicated['tonnes_rel_error'] == 0.
    assert indicated['grade_true'] == pytest.approx(1.6)
    assert indicated['grade_rel_error'] == pytest.approx((1. - 1.6) / 1.6)
    assert indicated['content_rel_error'] == pytest.approx((20. - 32.) / 32.)
    assert indicated['grade_mae'] == pytest.approx(12. * 1. / 20.)
    assert indicated['grade_mae_rel'] == pytest.approx(.6 / 1.6)
    # Inferred: tonnes 20 vs 30; grade 2 vs 1; content 40 vs 30; MAE 1
    assert inferred['tonnes_rel_error'] == pytest.approx(-1. / 3.)
    assert inferred['grade_rel_error'] == pytest.approx(1.)
    assert inferred['content_rel_error'] == pytest.approx(1. / 3.)
    assert inferred['grade_mae'] == pytest.approx(1.)
    # Unclassified: tonnes kept, grade dropped (true grade NaN)
    unclassified = out.rows['unclassified']
    assert unclassified['tonnes_estimate'] == 5. and unclassified['n_dropped_grade'] == 1
    assert math.isnan(unclassified['grade_estimate'])
    assert out.rows['classified']['tonnes_true'] == 70. and out.rows['total']['tonnes_true'] == 75.
    mono = out.monotonicity('grade_mae_rel', strict=True, absolute=False)
    assert mono.holds is True and mono.compared == ['measured', 'indicated', 'inferred']
    assert 'grade MAE rel' in out.to_markdown()


def test_error_by_category_accepts_classification_result_and_mask():
    category, t_est, t_true, g_est, g_true = _category_case()
    result = ClassificationResult(category, convention_label='test convention', rationale='hand check')
    mask = np.array([True, False, True, True, True, True, True])
    out = m.error_by_category(result, tonnes_estimate=t_est, tonnes_true=t_true, grade_estimate=g_est,
                              grade_true=g_true, mask=mask)
    assert out.rows['measured']['n_cells'] == 1 and out.rows['measured']['tonnes_estimate'] == 10.


def test_error_by_category_empty_category_nan_and_invalid():
    category = np.array([2, 2, 3], dtype=np.int8)
    t = np.array([1., NAN, 1.])
    g = np.array([1., 1., 1.])
    out = m.error_by_category(category, tonnes_estimate=t, tonnes_true=np.ones(3), grade_estimate=g, grade_true=g)
    measured = out.rows['measured']
    assert measured['n_cells'] == 0 and measured['tonnes_estimate'] == 0.
    assert math.isnan(measured['tonnes_rel_error']) and math.isnan(measured['grade_estimate'])
    assert out.rows['indicated']['n_dropped_tonnes'] == 1
    mono = out.monotonicity('grade_mae', strict=False, absolute=False)
    assert mono.missing == ['measured'] and mono.holds is True
    with pytest.raises(ValueError, match='Category codes'):
        m.error_by_category(np.array([4, 1, 1]), tonnes_estimate=t, tonnes_true=t, grade_estimate=g, grade_true=g)
    with pytest.raises(ValueError, match='integer'):
        m.error_by_category(np.array([1., 1., 1.]), tonnes_estimate=t, tonnes_true=t, grade_estimate=g,
                            grade_true=g)
    with pytest.raises(ValueError, match='unknown metric'):
        out.monotonicity('nope', strict=True, absolute=True)


def test_monotonicity_check_cases():
    ok = m.monotonicity_check({Category.MEASURED: .05, 'indicated': .1, 3: .2, 0: .01}, strict=True, absolute=False)
    assert ok.holds is True and ok.violations == []
    bad = m.monotonicity_check({'measured': .1, 'indicated': .05, 'inferred': .2}, strict=True, absolute=False)
    assert bad.holds is False and bad.violations[0]['more_confident'] == 'measured'
    tie = {'measured': .1, 'indicated': .1, 'inferred': .2}
    assert m.monotonicity_check(tie, strict=True, absolute=False).holds is False
    assert m.monotonicity_check(tie, strict=False, absolute=False).holds is True
    signed = {'measured': -.02, 'indicated': .05, 'inferred': -.3}
    assert m.monotonicity_check(signed, strict=True, absolute=True).holds is True
    assert m.monotonicity_check(signed, strict=True, absolute=False).holds is False
    gap = m.monotonicity_check({'measured': .1, 'indicated': NAN, 'inferred': None}, strict=True, absolute=False)
    assert gap.holds is None and gap.missing == ['indicated', 'inferred']
    skip = m.monotonicity_check({'measured': .1, 'indicated': NAN, 'inferred': .3}, strict=True, absolute=False)
    assert skip.holds is True and skip.compared == ['measured', 'inferred']
    assert 'Monotone (strict)' in skip.to_markdown()


# ---------------------------------------------------------------------------
# Brier score and probability reliability
# ---------------------------------------------------------------------------

def test_brier_and_decomposition_hand_check():
    p = np.array([.2, .2, .8, .8, NAN])
    o = np.array([0, 1, 1, 1, 1])
    assert m.brier_score(p, o) == pytest.approx(.19)
    r = m.probability_reliability(p, o.astype(bool), bins=2, confidence=.95)
    assert (r.n, r.n_dropped) == (4, 1)
    np.testing.assert_array_equal(r.count, [2, 2])
    np.testing.assert_allclose(r.mean_forecast, [.2, .8])
    np.testing.assert_allclose(r.observed_frequency, [.5, 1.])
    assert r.brier == pytest.approx(.19)
    assert r.reliability == pytest.approx(.065)
    assert r.resolution == pytest.approx(.0625)
    assert r.uncertainty == pytest.approx(.1875)
    assert r.within_bin == pytest.approx(0., abs=1e-15)
    assert r.skill == pytest.approx(1. - .19 / .1875)
    assert (r.ci_low[1], r.ci_high[1]) == pytest.approx(m.wilson_interval(2, 2, confidence=.95))


def test_probability_reliability_perfect_degenerate_and_edges():
    o = np.array([0., 0., 1., 1.])
    perfect = m.probability_reliability(o, o, bins=[0., .5, 1.], confidence=.9)
    assert perfect.brier == 0. and perfect.reliability == 0. and perfect.skill == 1.
    assert perfect.count[-1] == 2                              # p = 1 falls in the last (closed) bin
    constant = m.probability_reliability(np.full(3, .3), np.ones(3), bins=4, confidence=.9)
    assert constant.uncertainty == 0. and math.isnan(constant.skill)
    assert constant.brier == pytest.approx(.49)
    assert np.isnan(constant.mean_forecast[0]) and constant.count[1] == 3      # empty bin -> NaN
    spread = m.probability_reliability(np.array([.1, .4, .6, .9]), o, bins=1, confidence=.9)
    assert spread.within_bin != pytest.approx(0.)              # forecasts differ inside the bin
    assert spread.brier == pytest.approx(spread.reliability - spread.resolution + spread.uncertainty
                                         + spread.within_bin)
    empty = m.probability_reliability(np.full(2, NAN), np.ones(2), bins=2, confidence=.9)
    assert empty.n == 0 and math.isnan(empty.brier) and math.isnan(m.brier_score([NAN], [1]))
    with pytest.raises(ValueError, match=r'\[0, 1\]'):
        m.brier_score([1.2], [1])
    with pytest.raises(ValueError, match='0/1'):
        m.brier_score([.5], [2])
    with pytest.raises(ValueError, match='edges'):
        m.probability_reliability(o, o, bins=[0., .6, .5, 1.], confidence=.9)


# ---------------------------------------------------------------------------
# Tonnage and grade-tonnage curves
# ---------------------------------------------------------------------------

def test_tonnage_error():
    out = m.tonnage_error(110., {'truth': 100., 'mesh': 120., 'zero': 0.}, quantity='tonnes', unit='t')
    assert out.abs_error == {'truth': 10., 'mesh': -10., 'zero': 110.}
    assert out.rel_error['truth'] == pytest.approx(.1) and out.rel_error['mesh'] == pytest.approx(-1. / 12.)
    assert math.isnan(out.rel_error['zero'])
    assert math.isnan(m.tonnage_error(NAN, {'truth': 1.}, quantity='tonnes').abs_error['truth'])
    assert '| truth | 100 | 110 | 10 | 0.1 |' in out.to_markdown()
    with pytest.raises(ValueError):
        m.tonnage_error(1., {}, quantity='tonnes')


def test_grade_tonnage_arrays_hand_check():
    tonnes = np.array([10., 20., 30., 0., 5.])
    grade = np.array([1., 2., 3., 9., NAN])
    t, g = m.grade_tonnage_arrays(tonnes, grade, [0., 2., 3.5])
    np.testing.assert_allclose(t, [60., 50., 0.])
    np.testing.assert_allclose(g[:2], [140. / 60., 130. / 50.])
    assert np.isnan(g[2])
    t2, g2 = m.grade_tonnage_arrays(tonnes, np.vstack([grade, grade + 1.]), [2.])
    assert t2.shape == (2, 1) and t2[1, 0] == 60.
    nan_t, _ = m.grade_tonnage_arrays(np.array([1., NAN]), np.array([1., 1.]), [0.])
    assert np.isnan(nan_t[0])                                  # missing density is not hidden
    with pytest.raises(ValueError, match='cutoffs'):
        m.grade_tonnage_arrays(tonnes, grade, [])


def test_grade_tonnage_arrays_match_tonnage_module(dipping_model):
    from gempy_plugins.property_estimation.block_model import BlockModel
    from gempy_plugins.property_estimation.tonnage import cell_tonnes, grade_tonnage_curve
    bm = BlockModel.from_geo_model(dipping_model)
    rng = np.random.default_rng(0)
    bm.add_field('cu', rng.lognormal(size=bm.n_cells), unit='%')
    bm.set_density(2.7, basis='dry')
    cutoffs = [0., .5, 1., 2.]
    mask = np.ones(bm.n_cells, dtype=bool)
    curve = grade_tonnage_curve(bm, mask, 'cu', cutoffs)
    t, g = m.grade_tonnage_arrays(cell_tonnes(bm), bm.fields['cu'], cutoffs)
    np.testing.assert_allclose(t, curve.tonnes)
    np.testing.assert_allclose(g, curve.grade)
    same = m.compare_grade_tonnage(cutoffs, curve, {'estimate': curve})
    assert same.summary_errors['estimate']['tonnes_max_abs_rel_error'] == 0.


def test_compare_grade_tonnage_hand_check():
    cutoffs = [0., 1., 2.]
    truth = (np.array([100., 50., 0.]), np.array([1., 2., NAN]))
    kriged = (np.array([110., 40., 10.]), np.array([1., 2.5, 3.]))
    sims_t = np.array([[90., 40., 0.], [110., 60., 10.]])
    sims_g = np.array([[1., 2., NAN], [1., 2., 3.]])
    out = m.compare_grade_tonnage(cutoffs, truth, {'kriged': kriged, 'simulated': (sims_t, sims_g)}, band=.8)
    k = out.curves['kriged']
    np.testing.assert_allclose(k['tonnes_rel_error'][:2], [.1, -.2])
    assert np.isnan(k['tonnes_rel_error'][2])                  # zero true tonnes
    np.testing.assert_allclose(k['metal_rel_error'][:2], [.1, 0.])
    s = out.summary_errors['kriged']
    assert s['tonnes_mean_abs_rel_error'] == pytest.approx(.15) and s['tonnes_max_abs_rel_error'] == pytest.approx(.2)
    assert s['n_cutoffs'] == 2
    sim = out.curves['simulated']
    np.testing.assert_allclose(sim['tonnes'], [100., 50., 5.])
    np.testing.assert_allclose(sim['metal'], [100., 100., 15.])  # metal 0 where tonnes are 0
    np.testing.assert_allclose(sim['grade'], [1., 2., 3.])       # mean metal / mean tonnes
    assert sim['n_realizations'] == 2
    np.testing.assert_allclose(sim['tonnes_rel_error'][:2], [0., 0.])
    # 80 % band from two realizations: [q10, q90] = [92, 108] etc.; truth inside at cut-offs 0 and 1
    np.testing.assert_allclose(sim['tonnes_band'][0], [92., 42., 1.])
    np.testing.assert_array_equal(sim['tonnes_in_band'], [True, True, False])
    assert out.summary_errors['simulated']['tonnes_band_coverage'] == pytest.approx(2. / 3.)
    assert 'band' not in out.summary_errors['kriged'] and 'tonnes_band_coverage' not in out.summary_errors['kriged']
    md = out.to_markdown()
    assert '| kriged |' in md and '| simulated |' in md


def test_compare_grade_tonnage_validates():
    truth = (np.ones(2), np.ones(2))
    with pytest.raises(ValueError, match='cut-offs'):
        m.compare_grade_tonnage([0., 1.], truth, {'a': (np.ones(3), np.ones(3))})
    with pytest.raises(ValueError):
        m.compare_grade_tonnage([0., 1.], truth, {})

    class Curve:
        cutoffs = np.array([0., 2.])
        tonnes = np.ones(2)
        grade = np.ones(2)

    with pytest.raises(ValueError, match='other cut-offs'):
        m.compare_grade_tonnage([0., 1.], truth, {'a': Curve()})


# ---------------------------------------------------------------------------
# MetricsReport, evidence and wording
# ---------------------------------------------------------------------------

def _report():
    truth = np.arange(10.)
    report = m.MetricsReport('Tiny study', metadata=dict(seeds=[1, 2], drilling='regular'),
                             notes=['Cells are correlated; see pooled coverage.'])
    report.add('coverage_80', m.interval_coverage(truth, truth - 1, truth + 1, confidence=.95, nominal=.8))
    report.add('rank', m.indicator_error_correlation({'kv': truth}, truth + truth / 10, truth))
    report.add('brier', m.brier_score([.2, .8], [0, 1]))
    return report


def test_metrics_report_evidence_and_markdown():
    report = _report()
    items = report.to_evidence()
    assert len(items) == 1 and isinstance(items[0], EvidenceItem) and items[0].item_id == ID
    payload = items[0].to_dict()['payload']
    json.dumps(payload)
    assert payload['results']['coverage_80']['result_type'] == 'CoverageResult'
    assert payload['results']['rank']['correlations']['kv']['rho'] == pytest.approx(1.)
    assert payload['results']['brier'] == pytest.approx(.04)
    md = report.to_markdown()
    assert md.startswith('## Tiny study')
    assert '### coverage_80' in md and '### rank' in md and '### Scalars' in md and '| brier | 0.04 |' in md
    assert report.to_markdown(heading_level=1).startswith('# Tiny study')
    with pytest.raises(ValueError, match='already exists'):
        report.add('brier', 1.)
    with pytest.raises(TypeError):
        report.add('bad', object())


def test_every_result_emits_valid_evidence():
    truth = np.arange(6.)
    results = [
        m.interval_coverage(truth, truth - 1, truth + 1, confidence=.9),
        m.reliability_curve(truth, m.gaussian_intervals(truth, np.ones(6), [.5, .9]), confidence=.9),
        m.pool_coverage([m.interval_coverage(truth, truth - 1, truth + 1, confidence=.9)] * 2, confidence=.9),
        m.spearman_rank(truth, truth),
        m.monotonicity_check({'measured': 1., 'indicated': 2.}, strict=True, absolute=False),
        m.probability_reliability([.1, .9], [0, 1], bins=2, confidence=.9),
        m.tonnage_error(1., {'truth': 1.}, quantity='tonnes'),
        m.compare_grade_tonnage([0.], (np.ones(1), np.ones(1)), {'a': (np.ones(1), np.ones(1))}),
        m.error_by_category(np.ones(6, dtype=np.int8), tonnes_estimate=truth, tonnes_true=truth,
                            grade_estimate=truth, grade_true=truth),
    ]
    for result in results:
        (item,) = result.to_evidence()
        assert item.item_id == ID and item.kind == 'diagnostic'
        json.dumps(item.to_dict())
        assert result.to_markdown().startswith('|')


def test_module_exports_and_evidence_id():
    import gempy_plugins.wip.resource_reporting.evaluation.metrics as module
    assert m.EVIDENCE_ID == 'X-evaluation-metrics' and m.EVIDENCE_ID in REPORT_ITEM_IDS['evaluation']
    assert module.__all__ and all(hasattr(module, name) for name in module.__all__)


def test_metric_levels_are_required_arguments():
    for function, names in [(m.wilson_interval, ['confidence']), (m.interval_coverage, ['confidence']),
                            (m.reliability_curve, ['confidence']), (m.pool_coverage, ['confidence']),
                            (m.probability_reliability, ['bins', 'confidence']),
                            (m.monotonicity_check, ['strict', 'absolute']),
                            (m.grade_tonnage_arrays, ['cutoffs']), (m.central_intervals, ['levels'])]:
        parameters = inspect.signature(function).parameters
        for name in names:
            assert parameters[name].default is inspect.Parameter.empty, f"{function.__name__}({name})"


def test_metrics_module_imports_with_core_dependencies_only():
    import subprocess
    import sys
    from pathlib import Path
    code = ("import sys, importlib\n"
            "importlib.import_module('gempy_plugins.wip.resource_reporting.evaluation.metrics')\n"
            "print(sorted(m for m in ('pandas', 'pyvista', 'matplotlib', 'gstools', 'approvaltests', "
            "'gempy_probability', 'mmgpy') if m in sys.modules))\n")
    root = Path(importlib.import_module('gempy_plugins').__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, '-c', code], cwd=root, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-3000:]
    assert result.stdout.strip().splitlines()[-1] == '[]'
