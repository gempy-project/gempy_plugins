"""Tests for domain-aware down-hole compositing (A1)."""
import json
from collections import defaultdict

import numpy as np
import pytest

from gempy_plugins.property_estimation.compositing import CompositingReport, composite
from gempy_plugins.property_estimation.drillholes import DrillholeSamples, desurvey
from gempy_plugins.wip.resource_reporting.contracts import REPORT_ITEM_IDS, Report
from gempy_plugins.wip.resource_reporting.tests.verify_helper import tiny_drillholes, verify_array


def _tiny_samples():
    table = tiny_drillholes(seed=0)
    return DrillholeSamples(hole_id=table['hole_id'], from_=table['from'], to=table['to'],
                            xyz_mid=table['xyz_mid'], length=table['length'],
                            variables={'grade': table['grade'], 'density': table['density']},
                            logged_domain=table['logged_domain'])


def _irregular_samples(seed=3):
    """Three holes with irregular contiguous intervals, several domain contacts and a gap."""
    rng = np.random.default_rng(seed)
    hole_id, from_, to, domain = [], [], [], []
    for hole in ('H1', 'H2', 'H3'):
        edges = np.concatenate([[0.], np.cumsum(rng.uniform(.4, 3.7, 40))])
        dom = np.repeat([1, 2, 1, 3], 10)
        keep = np.ones(40, bool)
        if hole == 'H3':
            keep[20:23] = False  # a gap inside domain 1
        hole_id += [hole] * int(keep.sum())
        from_.append(edges[:-1][keep])
        to.append(edges[1:][keep])
        domain.append(dom[keep])
    from_, to, domain = np.concatenate(from_), np.concatenate(to), np.concatenate(domain)
    n = len(from_)
    grade = rng.lognormal(0., 1., n)
    grade[rng.choice(n, 6, replace=False)] = np.nan
    density = rng.uniform(2.4, 3.1, n)
    xyz = np.column_stack([np.zeros(n), np.zeros(n), -.5 * (from_ + to)])
    order = rng.permutation(n)  # input order is not depth order
    return DrillholeSamples(hole_id=np.array(hole_id)[order], from_=from_[order], to=to[order], xyz_mid=xyz[order],
                            length=(to - from_)[order], variables={'grade': grade[order], 'density': density[order]},
                            logged_domain=domain[order])


def _sums_by_hole_domain(samples, weights_fn):
    totals = defaultdict(lambda: np.zeros(2))
    for i in range(len(samples)):
        key = (samples.hole_id[i], samples.logged_domain[i])
        g = samples.variables['grade'][i]
        totals[key][0] += samples.length[i]
        if np.isfinite(g):
            totals[key][1] += weights_fn(samples, i) * g
    return totals


def _assert_no_straddle(samples, composites):
    for c in range(len(composites)):
        rows = np.flatnonzero(samples.hole_id == composites.hole_id[c])
        overlap = (np.minimum(samples.to[rows], composites.to[c]) - np.maximum(samples.from_[rows], composites.from_[c]))
        inside = rows[overlap > 1e-9]
        assert len(inside) > 0
        assert np.all(samples.logged_domain[inside] == composites.logged_domain[c])


@pytest.mark.parametrize('length, min_fraction', [(5., .5), (2.5, 0.), (7., 1.), (4., .25)])
def test_length_and_metal_conserved_per_hole_and_domain(length, min_fraction):
    samples = _irregular_samples()
    composites, report = composite(samples, length, min_fraction=min_fraction)
    _assert_no_straddle(samples, composites)
    sampled = composites.metadata['sampled_length']['grade']
    before = _sums_by_hole_domain(samples, lambda s, i: s.length[i])
    after = defaultdict(lambda: np.zeros(2))
    for c in range(len(composites)):
        key = (composites.hole_id[c], composites.logged_domain[c])
        after[key][0] += composites.length[c]
        g = composites.variables['grade'][c]
        if np.isfinite(g):
            after[key][1] += sampled[c] * g
    # runs are always longer than the minimum here, so nothing is dropped
    assert report.n_residuals_dropped == 0
    assert set(after) == set(before)
    for key in before:
        np.testing.assert_allclose(after[key], before[key], rtol=1e-12)
    assert np.isclose(report.length_in, report.length_out)
    assert np.isclose(report.metadata['metal_in']['grade'], report.metadata['metal_out']['grade'])
    assert np.all(composites.length <= length * (1 + min_fraction) + 1e-9)
    assert np.all(composites.length > 0)


def test_length_density_weighting_conserves_tonnage_and_metal():
    samples = _irregular_samples()
    samples.variables['grade'] = np.where(np.isfinite(samples.variables['grade']), samples.variables['grade'], 1.)
    composites, report = composite(samples, 5., min_fraction=.5, weight_by='length_density', density='density')
    _assert_no_straddle(samples, composites)
    rho_in, rho_out = samples.variables['density'], composites.variables['density']
    before = _sums_by_hole_domain(samples, lambda s, i: s.length[i] * s.variables['density'][i])
    tonnage_in, tonnage_out = defaultdict(float), defaultdict(float)
    after = defaultdict(lambda: np.zeros(2))
    for i in range(len(samples)):
        tonnage_in[(samples.hole_id[i], samples.logged_domain[i])] += samples.length[i] * rho_in[i]
    for c in range(len(composites)):
        key = (composites.hole_id[c], composites.logged_domain[c])
        tonnage_out[key] += composites.length[c] * rho_out[c]
        after[key] += [composites.length[c], composites.length[c] * rho_out[c] * composites.variables['grade'][c]]
    for key in before:
        np.testing.assert_allclose(after[key], before[key], rtol=1e-12)
        assert np.isclose(tonnage_out[key], tonnage_in[key], rtol=1e-12)
    assert report.weight_by == 'length_density' and report.metadata['density'] == 'density'
    # a plain length-weighted grade differs from the density-weighted one
    plain, _ = composite(samples, 5., min_fraction=.5)
    assert not np.allclose(plain.variables['grade'], composites.variables['grade'])
    np.testing.assert_allclose(plain.variables['density'], composites.variables['density'])


def test_residuals_merged_and_dropped_are_accounted():
    # one hole: domain 1 over 0-23 m, domain 2 over 23-24 m (shorter than min_fraction * length)
    from_ = np.arange(0., 24.)
    to = from_ + 1.
    domain = np.where(from_ < 23, 1, 2)
    grade = np.linspace(1., 2., 24)
    samples = DrillholeSamples(np.full(24, 'A'), from_, to, np.column_stack([np.zeros(24), np.zeros(24), -from_ - .5]),
                               to - from_, {'grade': grade}, logged_domain=domain)
    composites, report = composite(samples, 10., min_fraction=.5)
    # domain 1: 10, 10 and a 3 m residual merged into the second composite; domain 2 (1 m) dropped
    np.testing.assert_allclose(composites.from_, [0., 10.])
    np.testing.assert_allclose(composites.to, [10., 23.])
    assert (report.n_residuals_merged, report.n_residuals_dropped) == (1, 1)
    assert np.isclose(report.length_in, report.length_out + report.metadata['length_dropped'])
    assert np.isclose(report.metadata['metal_in']['grade'],
                      report.metadata['metal_out']['grade'] + report.metadata['metal_dropped']['grade'])
    np.testing.assert_allclose(composites.variables['grade'][1], grade[10:23].mean())
    # a residual kept as its own composite when long enough
    kept, kept_report = composite(samples, 10., min_fraction=.2)
    np.testing.assert_allclose(kept.to, [10., 20., 23.])
    assert (kept_report.n_residuals_merged, kept_report.n_residuals_dropped) == (0, 1)
    # without domain breaks the hole is a single 24 m run
    single, single_report = composite(samples, 10., min_fraction=.5, break_on_domain=False)
    np.testing.assert_allclose(single.to, [10., 24.])
    assert single.logged_domain is None and single_report.n_residuals_dropped == 0


def test_composites_split_intervals_and_break_at_gaps():
    samples = DrillholeSamples(np.array(['A'] * 3), [0., 4., 12.], [4., 10., 15.], np.zeros((3, 3)), [4., 6., 3.],
                               {'cu': [1., 2., 4.]})
    composites, report = composite(samples, 3., min_fraction=0.)
    np.testing.assert_allclose(composites.from_, [0., 3., 6., 9., 12.])
    np.testing.assert_allclose(composites.to, [3., 6., 9., 10., 15.])
    np.testing.assert_allclose(composites.variables['cu'], [1., (1 + 2 * 2) / 3, 2., 2., 4.])
    assert report.metadata['n_runs'] == 2
    with pytest.raises(ValueError, match='Overlapping'):
        composite(DrillholeSamples(['A', 'A'], [0., 1.], [2., 3.], np.zeros((2, 3)), [2., 2.], {}), 1.,
                  min_fraction=0.)


def test_composite_midpoints_desurveyed_from_tables():
    collar = {'hole_id': ['A'], 'x': [0.], 'y': [0.], 'z': [100.]}
    survey = {'hole_id': ['A'], 'depth': [0.], 'azimuth': [45.], 'dip': [-60.]}
    assay = {'hole_id': ['A'] * 7, 'from': np.arange(0., 21., 3.), 'to': np.arange(3., 24., 3.),
             'cu': np.arange(7.)}
    samples = DrillholeSamples.from_tables(collar, survey, assay)
    composites, report = composite(samples, 5., min_fraction=.5)
    md = .5 * (composites.from_ + composites.to)
    np.testing.assert_allclose(composites.xyz_mid, desurvey([0., 0., 100.], [0.], [45.], [-60.], md), atol=1e-12)
    assert report.metadata['position_method'] == 'desurvey from collar and survey'
    assert composites.metadata['collar'] == samples.metadata['collar']


def test_input_validation_and_no_default_density():
    samples = _tiny_samples()
    with pytest.raises(ValueError):
        composite(samples, 0., min_fraction=.5)
    with pytest.raises(ValueError):
        composite(samples, 5., min_fraction=1.5)
    with pytest.raises(ValueError, match='density'):
        composite(samples, 5., min_fraction=.5, weight_by='length_density')
    with pytest.raises(ValueError):
        composite(samples, 5., min_fraction=.5, density='density')
    samples.variables['density'][3] = np.nan
    with pytest.raises(ValueError, match='no default density'):
        composite(samples, 5., min_fraction=.5, weight_by='length_density', density='density')


def test_report_evidence():
    composites, report = composite(_tiny_samples(), 15., min_fraction=.5)
    assert isinstance(report, CompositingReport) and isinstance(report, Report)
    items = report.to_evidence()
    assert [item.item_id for item in items] == list(REPORT_ITEM_IDS['compositing.CompositingReport'])
    payload = items[0].to_dict()
    json.dumps(payload)
    assert payload['payload']['length'] == 15. and payload['kind'] == 'method'
    # tiny holes: 0-60 m domain 1 (4 x 15 m), 60-100 m domain 2 (15, 15 and a 10 m residual kept)
    assert report.n_output == 4 * 7 and report.n_residuals_merged == 0
    verify_array(composites.variables['grade'], 'tiny_composite_grade')
