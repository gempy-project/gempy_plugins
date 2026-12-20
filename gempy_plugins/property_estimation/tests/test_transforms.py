import inspect
import json

import numpy as np
import pytest
from scipy.special import ndtri

from gempy_plugins.property_estimation.transforms import NormalScoreTransform
from gempy_plugins.wip.resource_reporting.tests.verify_helper import tiny_drillholes


def _weighted_moments(scores, weights):
    weights = np.asarray(weights, float) / np.sum(weights)
    mean = np.sum(weights * scores)
    return mean, np.sum(weights * (scores - mean) ** 2)


def test_round_trip_is_identity_at_data_values_with_ties_and_weights():
    rng = np.random.default_rng(3)
    values = np.round(rng.lognormal(0, 1, 300), 1)            # rounding creates many ties
    weights = rng.uniform(.2, 3, size=values.size)
    transform = NormalScoreTransform.fit(values, weights)
    scores = transform.forward(values)
    assert np.isfinite(scores).all()
    np.testing.assert_array_equal(transform.back(scores), values)
    np.testing.assert_array_equal(transform.forward(transform.values), transform.scores)
    # forward and back are inverse piecewise-linear maps on the same knots
    between = np.linspace(values.min(), values.max(), 1001)
    np.testing.assert_allclose(transform.back(transform.forward(between)), between, rtol=1e-12, atol=1e-12)


def test_weighted_scores_are_standard_normal_and_weights_matter():
    rng = np.random.default_rng(11)
    values = rng.lognormal(0, .9, 4000)
    weights = rng.gamma(2., size=values.size) * np.where(values > np.median(values), .3, 1.)   # down-weight high grades
    weighted = NormalScoreTransform.fit(values, weights)
    mean, variance = _weighted_moments(weighted.forward(values), weights)
    assert abs(mean) < .01
    assert abs(variance - 1) < .01
    np.testing.assert_allclose(weighted.weights.sum(), 1)
    plain = NormalScoreTransform.fit(values)
    assert np.max(np.abs(plain.forward(values) - weighted.forward(values))) > .3
    assert weighted.metadata['weighted'] and not plain.metadata['weighted']
    # the weighted median maps to a score near zero
    order = np.argsort(values)
    median = values[order][np.searchsorted(np.cumsum(weights[order]) / weights.sum(), .5)]
    assert abs(weighted.forward(median)) < .01


def test_weighted_cdf_uses_step_midpoints():
    transform = NormalScoreTransform.fit([4., 1., 2., 3.], [.1, .7, .1, .1])
    np.testing.assert_array_equal(transform.values, [1, 2, 3, 4])
    np.testing.assert_allclose(transform.weights, [.7, .1, .1, .1])
    np.testing.assert_allclose(transform.scores, ndtri([.35, .75, .85, .95]))


def test_ties_share_one_score_and_merge_weights():
    values = np.array([1., 2., 2., 2., 5.])
    transform = NormalScoreTransform.fit(values, [1., 1., 2., 1., 1.])
    np.testing.assert_array_equal(transform.values, [1, 2, 5])
    np.testing.assert_allclose(transform.weights, [1 / 6, 4 / 6, 1 / 6])
    scores = transform.forward(values)
    assert scores[1] == scores[2] == scores[3]
    np.testing.assert_allclose(scores[1], ndtri(1 / 6 + 2 / 6))
    assert transform.metadata['n_tied_data'] == 2 and transform.metadata['ties'] == 'merged_summed_weights'


def test_zero_weight_values_leave_the_table_but_still_round_trip():
    values = np.array([1., 2., 3., 10.])
    transform = NormalScoreTransform.fit(values, [1., 0., 1., 0.])
    np.testing.assert_array_equal(transform.values, [1, 3])
    assert transform.metadata['n_zero_weight_values'] == 2
    assert transform.tails == (1., 10.)                      # data range, not the table range
    np.testing.assert_allclose(transform.back(transform.forward(values)), values, rtol=1e-12)
    # the zero-weight maximum sits on the default upper bound, where the CDF reaches 1
    assert transform.forward(10.) == np.inf
    wider = NormalScoreTransform.fit(values, [1., 0., 1., 0.], tails=(0., 20.))
    assert np.isfinite(wider.forward(values)).all()
    np.testing.assert_allclose(wider.back(wider.forward(values)), values, rtol=1e-12)


def test_default_tails_clamp_to_the_data_range():
    values = np.array([.5, 1., 2., 8.])
    transform = NormalScoreTransform.fit(values)
    assert transform.tails == (.5, 8.) and transform.metadata['tails_source'] == 'data'
    np.testing.assert_array_equal(transform.back([-np.inf, -9., 9., np.inf]), [.5, .5, 8., 8.])
    with pytest.raises(ValueError, match='outside the transform tails'):
        transform.forward([9.])
    with pytest.raises(ValueError, match='outside the transform tails'):
        transform.forward([.1])


def test_user_tails_extrapolate_linearly_in_probability_and_invert():
    values = np.array([1., 2., 4., 8.])
    transform = NormalScoreTransform.fit(values, tails=(0., 20.))
    assert transform.metadata['tails_source'] == 'user'
    assert transform.metadata['tail_model'] == 'linear_in_probability'
    np.testing.assert_array_equal(transform.back([-np.inf, np.inf]), [0., 20.])
    grid = np.linspace(-8, 8, 2001)
    back = transform.back(grid)
    assert np.all(np.diff(back) >= 0) and back.min() >= 0 and back.max() <= 20
    tail_scores = np.concatenate([np.linspace(-5, transform.scores[0], 50), np.linspace(transform.scores[-1], 5, 50)])
    np.testing.assert_allclose(transform.forward(transform.back(tail_scores)), tail_scores, rtol=1e-9, atol=1e-9)
    tail_values = np.array([.01, .5, .99, 8.5, 12., 19.9])
    np.testing.assert_allclose(transform.back(transform.forward(tail_values)), tail_values, rtol=1e-12)
    # continuous at the outermost knots; the CDF is linear between (lower, 0) and (values[0], p0)
    np.testing.assert_allclose(transform.back(transform.scores[[0, -1]] + [-1e-9, 1e-9]), [1, 8], atol=1e-6)
    np.testing.assert_allclose(transform.forward(.5), ndtri(.125 / 2))
    assert transform.forward(0.) == -np.inf and transform.forward(20.) == np.inf


def test_nan_passes_through_and_shapes_are_kept():
    transform = NormalScoreTransform.fit([1., 2., 3.])
    scores = transform.forward(np.array([[1., np.nan], [3., 2.]]))
    assert scores.shape == (2, 2) and np.isnan(scores[0, 1])
    back = transform.back(np.array([[np.nan, 0.]]))
    assert np.isnan(back[0, 0]) and back[0, 1] == 2.


def test_single_value_transform():
    transform = NormalScoreTransform.fit([3., 3.])
    np.testing.assert_array_equal(transform.forward([3.]), [0.])
    np.testing.assert_array_equal(transform.back([-2., 0., 2.]), [3., 3., 3.])


@pytest.mark.parametrize('values, weights, tails, match', [
    ([], None, None, 'at least one'),
    ([1., np.nan], None, None, 'finite'),
    ([1., 2.], [1.], None, 'one entry per value'),
    ([1., 2.], [1., -1.], None, 'non-negative'),
    ([1., 2.], [0., 0.], None, 'positive sum'),
    ([1., 2.], [1., np.inf], None, 'finite'),
    ([1., 2.], None, (1.5, 3.), 'bracket'),
    ([1., 2.], None, (0., 1.5), 'bracket'),
    ([1., 2.], None, (0., np.inf), 'finite'),
])
def test_fit_rejects_bad_input(values, weights, tails, match):
    with pytest.raises(ValueError, match=match):
        NormalScoreTransform.fit(values, weights, tails=tails)


def test_to_dict_is_json_friendly_and_round_trips():
    transform = NormalScoreTransform.fit([1., 2., 2., 7.], [1., 2., 1., 1.], tails=(0., 10.))
    data = json.loads(json.dumps(transform.to_dict()))
    rebuilt = NormalScoreTransform.from_dict(data)
    probe = np.linspace(-4, 4, 33)
    np.testing.assert_array_equal(rebuilt.back(probe), transform.back(probe))
    assert rebuilt.metadata == transform.metadata
    assert 'n_table=3' in repr(transform) and '\n' not in repr(transform)


def test_fit_has_no_numeric_defaults():
    for function in (NormalScoreTransform.fit, NormalScoreTransform.forward, NormalScoreTransform.back):
        for parameter in inspect.signature(function).parameters.values():
            assert not isinstance(parameter.default, (int, float)) or isinstance(parameter.default, bool)


def test_drillhole_grade_scores_approved():
    pytest.importorskip('approvaltests')
    from gempy_plugins.wip.resource_reporting.tests.verify_helper import verify_array
    holes = tiny_drillholes(0)
    transform = NormalScoreTransform.fit(holes['grade'], holes['length'])
    verify_array(transform.forward(holes['grade']), 'tiny_drillholes_grade_scores')
