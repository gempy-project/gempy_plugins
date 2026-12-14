"""Tests for grade capping and capping diagnostics (A1)."""
import inspect
import json

import numpy as np
import pytest

from gempy_plugins.property_estimation.capping import CappingReport, cap, capping_diagnostics, weighted_quantile
from gempy_plugins.wip.resource_reporting.contracts import REPORT_ITEM_IDS, Report


def test_cap_values_and_report():
    values = np.array([1., 2., np.nan, 10., 4., 20.])
    capped, report = cap(values, 5.)
    np.testing.assert_array_equal(capped, [1., 2., np.nan, 5., 4., 5.])
    finite = values[np.isfinite(values)]
    assert report.cap_value == 5. and report.n_capped == 2
    assert np.isclose(report.mean_before, finite.mean())
    assert np.isclose(report.mean_after, np.minimum(finite, 5.).mean())
    assert np.isclose(report.metal_removed_fraction, (5. + 15.) / finite.sum())
    assert np.isclose(report.cv_before, finite.std() / finite.mean())
    assert np.isclose(report.cv_after, np.minimum(finite, 5.).std() / np.minimum(finite, 5.).mean())
    assert report.candidates == {}
    assert report.metadata['n_nan'] == 1 and report.metadata['cap_quantile'] == pytest.approx(3 / 5)


def test_cap_with_weights():
    values = np.array([1., 3., 12.])
    weights = np.array([2., 1., .5])
    capped, report = cap(values, 6., weights=weights)
    metal = np.sum(weights * values)
    assert np.isclose(report.metal_removed_fraction, .5 * 6. / metal)
    assert np.isclose(report.mean_before, metal / weights.sum())
    assert np.isclose(report.mean_after, np.sum(weights * capped) / weights.sum())
    assert report.metadata['weighted'] is True
    with pytest.raises(ValueError):
        cap(values, 6., weights=np.array([1., -1., 1.]))
    with pytest.raises(ValueError):
        cap(values, 6., weights=np.ones(2))


def test_no_default_cap():
    assert inspect.signature(cap).parameters['cap_value'].default is inspect.Parameter.empty
    with pytest.raises(ValueError):
        cap(np.ones(3), None)
    with pytest.raises(ValueError):
        cap(np.ones(3), np.inf)
    report = capping_diagnostics(np.arange(1., 11.))
    assert report.cap_value is None and report.candidates == {} and report.n_capped == 0


def test_diagnostics_percentiles_candidates_and_metal():
    rng = np.random.default_rng(7)
    values = rng.lognormal(0., 1.2, 500)
    values[:5] = np.nan
    report = capping_diagnostics(values, candidates=[5., 10.])
    finite = values[np.isfinite(values)]
    for level, value in report.metadata['percentiles'].items():
        assert np.isclose(value, np.quantile(finite, float(level) / 100, method='inverted_cdf'))
    for candidate in (5., 10.):
        entry = report.candidates[candidate]
        clipped = np.minimum(finite, candidate)
        assert entry['n_capped'] == int(np.sum(finite > candidate))
        assert np.isclose(entry['metal_removed_fraction'], 1 - clipped.sum() / finite.sum())
        assert np.isclose(entry['cv'], clipped.std() / clipped.mean())
        assert np.isclose(entry['quantile'], np.mean(finite <= candidate))
    assert report.candidates[10.]['metal_removed_fraction'] < report.candidates[5.]['metal_removed_fraction']
    p99 = report.metadata['percentiles']['99']
    assert np.isclose(report.metadata['metal_share_above_percentile']['99'],
                      finite[finite > p99].sum() / finite.sum())
    assert report.mean_before == report.mean_after and report.metal_removed_fraction == 0.
    assert np.isclose(report.cv_before, finite.std() / finite.mean())
    assert report.metadata['max'] == finite.max()


def test_weighted_quantile_matches_repeated_samples():
    values = np.array([3., 1., 2., 5.])
    weights = np.array([1., 2., 3., 2.])
    repeated = np.repeat(values, weights.astype(int))
    q = np.array([0., .2, .5, .75, .9, 1.])
    np.testing.assert_allclose(weighted_quantile(values, weights, q), np.quantile(repeated, q, method='inverted_cdf'))


def test_evidence_items():
    _, applied = cap(np.array([1., 2., 30.]), 10.)
    diagnostics = capping_diagnostics(np.array([1., 2., 30.]), candidates=[10.])
    for report, kind in ((applied, 'parameter'), (diagnostics, 'diagnostic')):
        assert isinstance(report, CappingReport) and isinstance(report, Report)
        items = report.to_evidence()
        assert [item.item_id for item in items] == list(REPORT_ITEM_IDS['capping.CappingReport'])
        assert items[0].kind == kind
        json.dumps(items[0].to_dict())
    assert '10' in diagnostics.to_evidence()[0].payload['candidates']
