"""Tests for ``indicators`` (C1): hand-checked distances and counts, engine diagnostics, NaN policy."""
import importlib
import inspect
import json
import math

import numpy as np
import pytest

from gempy_plugins.property_estimation.conditioning_data import ConditioningData
from gempy_plugins.property_estimation.kriging import PropertyField
from gempy_plugins.property_estimation.realizations import PropertyRealizations
from gempy_plugins.wip.resource_reporting.contracts import (
    PER_CELL_DIAGNOSTICS, REPORT_ITEM_IDS, DiagnosticsKeys as K, validate_diagnostics)
from gempy_plugins.wip.resource_reporting.geological_uncertainty import DomainEnsemble
from gempy_plugins.wip.resource_reporting.indicators import (
    INDICATOR_KEYS, PANEL_KEYS, ConfidenceIndicators, LocalSpacingOptions, compute_indicators)
from gempy_plugins.wip.resource_reporting.panels import PanelScheme, build_panels

from .test_panels import grid_model, split_plane_model
from .verify_helper import plane_embedding


def line_model(domain_of_last=1):
    """Four cells along x with centres (5, 5, 5), (15, 5, 5), (25, 5, 5), (35, 5, 5)."""
    bm = grid_model((4, 1, 1), {(1, 0): [1., 1., 1., float(domain_of_last == 1)],
                                (2, 0): [0., 0., 0., float(domain_of_last == 2)]}, spacing=(10., 10., 10.))
    bm.cell_centers = bm.cell_centers + 5.
    bm.extent = (0., 40., 0., 10., 0., 10.)
    return bm


def line_samples():
    # hole A: (5,5,5) and (5,5,-5); hole B: (35,5,5); hole C: (20,5,25)
    xyz = np.array([[5., 5., 5.], [5., 5., -5.], [35., 5., 5.], [20., 5., 25.]])
    return ConditioningData(xyz[:, 0], xyz[:, 1], xyz[:, 2], [1., 2., 3., 4.], hole_id=['A', 'A', 'B', 'C'])


# ---------------------------------------------------------------------------
# output contract and NaN policy
# ---------------------------------------------------------------------------

def test_no_inputs_gives_every_key_as_nan_with_reasons():
    bm = line_model()
    ind = compute_indicators(bm, None)
    assert isinstance(ind, ConfidenceIndicators)
    assert list(ind) == list(INDICATOR_KEYS)
    for key in INDICATOR_KEYS:
        assert ind[key].shape == (4,) and np.isnan(ind[key]).all()
        record = ind.metadata['provenance'][key]
        assert record['status'] == 'unavailable' and record['reason']
    assert ind.available() == []
    assert ind.metadata['support'] == 'point'


def test_mapping_is_read_only_and_passes_c6_validation():
    ind = compute_indicators(line_model(), line_samples(), nth_hole=2)
    with pytest.raises(ValueError):
        ind[K.DIST_NEAREST][0] = 1.
    with pytest.raises(TypeError):
        ind['new'] = np.zeros(4)
    validate_diagnostics(dict(ind), (4,), allow_extra=True)
    copies = ind.as_dict()
    copies[K.DIST_NEAREST][0] = 99.
    assert ind[K.DIST_NEAREST][0] == 0.
    assert all(key in PER_CELL_DIAGNOSTICS or key.startswith('x_') for key in ind)


def test_constructor_rejects_unknown_keys():
    with pytest.raises(ValueError, match="x_"):
        ConfidenceIndicators({'grade_cv': np.zeros(3)}, {})


# ---------------------------------------------------------------------------
# hand-checked distances, holes and spacing
# ---------------------------------------------------------------------------

def test_hand_checked_distances():
    ind = compute_indicators(line_model(), line_samples(), nth_hole=2)
    np.testing.assert_allclose(ind[K.DIST_NEAREST], [0., 10., 10., 0.])
    np.testing.assert_allclose(ind[K.DIST_NTH_HOLE], [25., 20., 20., 25.])
    assert ind.metadata['nth_hole'] == 2
    assert ind.metadata['provenance'][K.DIST_NTH_HOLE]['n_holes'] == 3
    third = compute_indicators(line_model(), line_samples(), nth_hole=3)
    np.testing.assert_allclose(third[K.DIST_NTH_HOLE], [30., math.hypot(5, 20), math.hypot(5, 20), 30.])


def test_first_hole_distance_equals_nearest_sample_distance():
    ind = compute_indicators(line_model(), line_samples(), nth_hole=1)
    np.testing.assert_allclose(ind[K.DIST_NTH_HOLE], ind[K.DIST_NEAREST])


def test_metric_distances():
    stretch = lambda lags: np.asarray(lags) * np.array([.5, 1., 1.])    # x lags count half
    ind = compute_indicators(line_model(), line_samples(), nth_hole=2, metric=stretch)
    np.testing.assert_allclose(ind[K.DIST_NEAREST], [0., 5., 5., 0.])
    # c0: A 0, B 15, C hypot(7.5, 20) -> 2nd = 15
    np.testing.assert_allclose(ind[K.DIST_NTH_HOLE][0], 15.)
    assert ind.metadata['provenance'][K.DIST_NEAREST]['distance'] == 'metric (isometrised)'


def test_nth_hole_errors():
    samples = line_samples()
    with pytest.raises(ValueError, match='exceeds'):
        compute_indicators(line_model(), samples, nth_hole=4)
    with pytest.raises(ValueError, match='positive integer'):
        compute_indicators(line_model(), samples, nth_hole=0)
    no_holes = ConditioningData(samples.x, samples.y, samples.z, samples.values)
    with pytest.raises(ValueError, match='hole_id'):
        compute_indicators(line_model(), no_holes, nth_hole=1)
    ind = compute_indicators(line_model(), no_holes)      # not requested: no error, NaN with reason
    assert np.isnan(ind[K.DIST_NTH_HOLE]).all()
    assert 'not requested' in ind.metadata['provenance'][K.DIST_NTH_HOLE]['reason']


def test_cells_outside_domain_are_nan():
    bm = line_model(domain_of_last=2)
    ind = compute_indicators(bm, line_samples(), nth_hole=2, domain=(1, 0))
    np.testing.assert_allclose(ind[K.DIST_NEAREST], [0., 10., 10., np.nan])
    np.testing.assert_allclose(ind[K.DIST_NTH_HOLE], [25., 20., 20., np.nan])
    assert ind.metadata['populated_cells'] == 3
    everything = compute_indicators(bm, line_samples())
    assert np.isfinite(everything[K.DIST_NEAREST]).all()


def test_local_spacing_hand_checked():
    bm = line_model()
    holes = np.array([[0., 5., 5.], [10., 5., 5.], [40., 5., 5.]])
    ind = compute_indicators(bm, None, spacing=LocalSpacingOptions(n_holes=2, plane='xy', hole_xyz=holes))
    np.testing.assert_allclose(ind[K.LOCAL_SPACING], [5., 10., 15., 15.])
    from_samples = compute_indicators(bm, line_samples(), spacing=LocalSpacingOptions(n_holes=2, plane='xy',
                                                                                      point='top'))
    # top points A (5,5), B (35,5), C (20,5) in plan
    np.testing.assert_allclose(from_samples[K.LOCAL_SPACING], [7.5, 7.5, 7.5, 7.5])
    assert from_samples.metadata['provenance'][K.LOCAL_SPACING]['hole_point'] == 'top'
    with pytest.raises(ValueError, match='exactly one'):
        LocalSpacingOptions(n_holes=2, plane='xy')


# ---------------------------------------------------------------------------
# estimate inputs
# ---------------------------------------------------------------------------

def test_estimate_mapping_supplies_counts_and_diagnostics():
    bm = line_model(domain_of_last=2)
    estimate = {K.N_SAMPLES: [4., 3., 2., 1.], K.N_HOLES: [2., 2., 1., 1.], K.KRIGING_VARIANCE: [.1, .2, .3, .4],
                K.SLOPE_OF_REGRESSION: [.9, .8, np.nan, .5], K.ESTIMATION_METHOD: 'gstools_ordinary',
                'x_neighborhood': {'a': 1}}
    ind = compute_indicators(bm, None, estimate=estimate, domain=(1, 0))
    np.testing.assert_allclose(ind[K.N_SAMPLES], [4., 3., 2., np.nan])
    np.testing.assert_allclose(ind[K.N_HOLES], [2., 2., 1., np.nan])
    np.testing.assert_allclose(ind[K.SLOPE_OF_REGRESSION], [.9, .8, np.nan, np.nan])
    assert ind.metadata['estimation_method'] == 'gstools_ordinary'
    assert ind.metadata['provenance'][K.N_SAMPLES]['source'] == 'estimate'
    assert 'x_neighborhood' in ind.metadata['skipped_estimate_keys']


def test_estimate_property_field_uses_variance_and_diagnostics():
    bm = grid_model((2, 2, 1), {(1, 0): np.ones(4)})
    values = np.arange(4.).reshape(2, 2, 1)
    field = PropertyField(values, np.full((2, 2, 1), .5), [(1, 0)],
                          diagnostics={K.N_SAMPLES: np.full((2, 2, 1), 7.), K.N_HOLES: np.full((2, 2, 1), 3.),
                                       K.ESTIMATION_METHOD: 'finite_feature_simple_kriging', K.SUPPORT: 'point'},
                          name='cu')
    ind = compute_indicators(bm, None, estimate=field)
    np.testing.assert_allclose(ind[K.KRIGING_VARIANCE], .5)
    np.testing.assert_allclose(ind[K.N_SAMPLES], 7.)
    np.testing.assert_allclose(ind[K.N_HOLES], 3.)
    assert ind.metadata['provenance'][K.KRIGING_VARIANCE]['source'] == 'estimate.variance'
    assert np.isnan(ind[K.SLOPE_OF_REGRESSION]).all()
    assert 'simple kriging' in ind.metadata['provenance'][K.SLOPE_OF_REGRESSION]['reason']


def test_estimate_with_wrong_size_raises():
    with pytest.raises(ValueError, match='scatter'):
        compute_indicators(line_model(), None, estimate={K.KRIGING_VARIANCE: np.ones(3)})


# ---------------------------------------------------------------------------
# engine inputs
# ---------------------------------------------------------------------------

@pytest.fixture(scope='module')
def engines():
    pytest.importorskip('torch')
    from gempy_plugins.property_estimation.gaussian_fields import GaussianCovariance, GaussianFieldSimulator
    embedding = plane_embedding((6, 5, 1), split_at=3)
    simulator = GaussianFieldSimulator(embedding, GaussianCovariance(2., 3.), n_frequencies=48, dtype='float64')
    observations, values = np.array([0, 7, 12, 20]), np.array([1., 4., 2., .5])
    simple = simulator.condition(observations, values, mean=2.)
    unknown = simulator.condition(observations, values, mean=2., unknown_mean_variance=50.)
    return simple, unknown


@pytest.mark.parametrize('which', ['simple', 'unknown'])
def test_engine_point_diagnostics_match_engine_methods(engines, which):
    engine = engines[0] if which == 'simple' else engines[1]
    bm = split_plane_model(density=None)
    ind = compute_indicators(bm, None, engine=engine)
    nodes = np.asarray(engine.embedding.node_indices)
    singletons = [np.array([i]) for i in range(len(nodes))]
    np.testing.assert_allclose(ind[K.KRIGING_EFFICIENCY][nodes], engine.kriging_efficiency(singletons), atol=1e-12)
    expected_slope = engine.slope_of_regression(singletons)
    np.testing.assert_allclose(ind[K.SLOPE_OF_REGRESSION][nodes], expected_slope, atol=1e-12)
    np.testing.assert_allclose(ind[K.KRIGING_VARIANCE][nodes], engine.block_moments(singletons)[1], atol=1e-12)
    diagnostics = engine.diagnostics_for(np.arange(len(nodes)))
    np.testing.assert_allclose(ind[K.N_SAMPLES][nodes], diagnostics['n_samples'])
    np.testing.assert_allclose(ind[K.SUM_OF_WEIGHTS][nodes], diagnostics['sum_of_weights'])
    # the inactive slice (domain 2) is populated but outside the engine: NaN
    assert np.isnan(ind[K.KRIGING_VARIANCE].reshape(6, 5)[3]).all()
    assert np.isnan(ind[K.N_HOLES]).all()
    assert 'hole ids' in ind.metadata['provenance'][K.N_HOLES]['reason']
    assert ind.metadata['estimation_method'] == engine.estimation_method
    assert ind.metadata['n_features'] == engine.n_features
    if which == 'simple':
        assert np.isnan(ind[K.SLOPE_OF_REGRESSION]).all()
        assert 'simple kriging' in ind.metadata['provenance'][K.SLOPE_OF_REGRESSION]['reason']
    else:
        assert np.isfinite(ind[K.SLOPE_OF_REGRESSION][nodes]).all()


def test_engine_panel_keys_match_block_methods(engines):
    _, engine = engines
    bm = split_plane_model(density=None)
    ind = compute_indicators(bm, None, engine=engine, panel=PanelScheme(reblock=(5, 5, 1)))
    nodes = np.asarray(engine.embedding.node_indices)
    panels = build_panels(bm, PanelScheme(reblock=(5, 5, 1)), weighting='volume')
    groups = panels.groups(nodes)
    _, variance = engine.block_moments(groups)
    efficiency = engine.kriging_efficiency(groups)
    slope = engine.slope_of_regression(groups)
    for group, v, e, s in zip(groups, variance, efficiency, slope):
        cells = nodes[group]
        np.testing.assert_allclose(ind[K.BLOCK_VARIANCE][cells], v, atol=1e-12)
        np.testing.assert_allclose(ind['x_panel_kriging_efficiency'][cells], e, atol=1e-12)
        np.testing.assert_allclose(ind['x_panel_slope_of_regression'][cells], s, atol=1e-12)
    # point keys stay point support
    assert ind.metadata['support'] == 'point'
    assert ind.metadata['provenance'][K.BLOCK_VARIANCE]['support'] == 'block'
    assert set(PANEL_KEYS) <= set(ind)
    assert not np.allclose(ind['x_panel_kriging_efficiency'][nodes], ind[K.KRIGING_EFFICIENCY][nodes])


def test_engine_precedence_over_estimate(engines):
    simple, _ = engines
    bm = split_plane_model(density=None)
    estimate = {K.KRIGING_VARIANCE: np.full(30, 123.), K.N_HOLES: np.full(30, 2.)}
    with pytest.warns(UserWarning, match='precedence is per key'):
        ind = compute_indicators(bm, None, engine=simple, estimate=estimate)
    nodes = np.asarray(simple.embedding.node_indices)
    assert not np.any(ind[K.KRIGING_VARIANCE][nodes] == 123.)
    populated_off_engine = int(np.count_nonzero(bm.domain_volume_fraction() > 0)) - nodes.size
    record = ind.metadata['provenance'][K.KRIGING_VARIANCE]
    assert record['source'] == 'engine.diagnostics_for' and record['also_supplied_by'] == ['estimate']
    # populated cells outside the engine's nodes keep NaN; they are counted, not filled per cell
    assert record['finite_cells_dropped'] == {'estimate': populated_off_engine} and populated_off_engine > 0
    np.testing.assert_allclose(ind[K.N_HOLES], 2.)      # the engine has no hole ids; the estimate fills it


def test_precedence_counts_and_warns_on_finite_cells_left_nan():
    from gempy_plugins.wip.resource_reporting.indicators import _Builder

    builder = _Builder(4, np.array([True, True, True, False]))
    assert builder.offer('kriging_variance', [1., np.nan, np.nan, 5.], 'engine')
    with pytest.warns(UserWarning, match='2 populated cells'):
        assert not builder.offer('kriging_variance', [9., 9., 9., 9.], 'estimate')
    assert builder.provenance['kriging_variance']['finite_cells_dropped'] == {'estimate': 2}
    np.testing.assert_array_equal(builder.arrays['kriging_variance'], [1., np.nan, np.nan, np.nan])


def test_engine_grid_mismatch_raises(engines):
    simple, _ = engines
    with pytest.raises(ValueError, match='does not hold'):
        compute_indicators(line_model(), None, engine=simple)
    with pytest.raises(ValueError, match='disjoint'):
        compute_indicators(split_plane_model(density=None), None, engine=[simple, simple])


# ---------------------------------------------------------------------------
# realizations and domain ensembles
# ---------------------------------------------------------------------------

def test_sim_cv_per_cell_and_per_panel():
    bm = grid_model((4, 1, 1), {(1, 0): np.ones(4)})
    values = np.array([[1., 2., 2., 4.], [3., 2., 4., 8.], [2., 2., 6., 12.]])
    realizations = PropertyRealizations(values, [(1, 0)], np.array([1, 1, 1]), name='cu')
    ind = compute_indicators(bm, None, realizations=realizations)
    expected = values.std(axis=0, ddof=1) / values.mean(axis=0)
    np.testing.assert_allclose(ind['x_sim_cv_cell'], expected)
    assert np.isnan(ind[K.SIM_CV_PANEL]).all()          # a panel quantity: never filled at cell support
    assert 'no panel given' in ind.metadata['provenance'][K.SIM_CV_PANEL]['reason']
    validate_diagnostics(dict(ind), (4,), allow_extra=True)
    # panels of 2 cells, volume-weighted (no density): panel means (1.5, 2.5, 2) and (3, 6, 9)
    paneled = compute_indicators(bm, None, realizations=realizations, panel=PanelScheme(reblock=(2, 1, 1)))
    cv0 = np.std([1.5, 2.5, 2.], ddof=1) / 2.
    cv1 = np.std([3., 6., 9.], ddof=1) / 6.
    np.testing.assert_allclose(paneled[K.SIM_CV_PANEL], [cv0, cv0, cv1, cv1])
    record = paneled.metadata['provenance'][K.SIM_CV_PANEL]
    assert record['support'] == 'panel' and record['panel_weighting'] == 'volume'
    # tonnage weighting with a per-cell density
    bm.set_density(np.array([1., 3., 1., 1.]), basis='dry')
    weighted = compute_indicators(bm, None, realizations=realizations, panel=PanelScheme(reblock=(2, 1, 1)))
    means = (values[:, 0] * 1 + values[:, 1] * 3) / 4
    np.testing.assert_allclose(weighted[K.SIM_CV_PANEL][0], means.std(ddof=1) / means.mean())
    assert weighted.metadata['provenance'][K.SIM_CV_PANEL]['panel_weighting'] == 'tonnes'


def test_sim_cv_zero_mean_and_single_realization_are_nan():
    bm = grid_model((2, 1, 1), {(1, 0): np.ones(2)})
    realizations = PropertyRealizations(np.array([[-1., 1.], [1., 1.]]), [(1, 0)], np.zeros(2, int))
    ind = compute_indicators(bm, None, realizations=realizations)
    assert np.isnan(ind['x_sim_cv_cell'][0]) and ind['x_sim_cv_cell'][1] == 0.
    paneled = compute_indicators(bm, None, realizations=realizations, panel=PanelScheme(reblock=(1, 1, 1)))
    assert np.isnan(paneled[K.SIM_CV_PANEL][0]) and paneled[K.SIM_CV_PANEL][1] == 0.
    single = compute_indicators(bm, None, realizations=PropertyRealizations(np.ones((1, 2)), [(1, 0)], np.zeros(1)),
                                panel=PanelScheme(reblock=(1, 1, 1)))
    assert np.isnan(single[K.SIM_CV_PANEL]).all()
    assert 'fewer than two' in single.metadata['provenance'][K.SIM_CV_PANEL]['reason']


def test_domain_probability_and_entropy():
    bm = line_model(domain_of_last=2)
    bm.lith = np.array([1, 1, 1, 2])
    ensemble = DomainEnsemble(np.array([[1, 1, 1, 2], [1, 1, 2, 2], [1, 2, 2, 2]]))
    ind = compute_indicators(bm, None, domain_ensemble=ensemble)
    np.testing.assert_allclose(ind[K.DOMAIN_PROBABILITY], [1., 2 / 3, 1 / 3, 1.])
    np.testing.assert_allclose(ind[K.DOMAIN_ENTROPY], ensemble.entropy())
    in_domain = compute_indicators(bm, None, domain_ensemble=ensemble, domain=(1, 0))
    np.testing.assert_allclose(in_domain[K.DOMAIN_PROBABILITY], [1., 2 / 3, 1 / 3, np.nan])
    assert 'no fault blocks' in in_domain.metadata['provenance'][K.DOMAIN_PROBABILITY]['method']
    with_faults = DomainEnsemble(ensemble.lith, fault=np.zeros((3, 4), int))
    faulted = compute_indicators(bm, None, domain_ensemble=with_faults, domain=(1, 0))
    np.testing.assert_allclose(faulted[K.DOMAIN_PROBABILITY], [1., 2 / 3, 1 / 3, np.nan])
    assert faulted.metadata['provenance'][K.DOMAIN_PROBABILITY]['method'] == 'ensemble.probability(domain)'


def test_domain_probability_uses_fault_blocks_when_present():
    bm = grid_model((2, 1, 1), {(1, 0): [1., 0.], (1, 1): [0., 1.]})
    bm.lith, bm.fault = np.array([1, 1]), np.array([0, 1])
    ensemble = DomainEnsemble(np.ones((2, 2), int), fault=np.array([[0, 1], [0, 0]]))
    ind = compute_indicators(bm, None, domain_ensemble=ensemble)
    np.testing.assert_allclose(ind[K.DOMAIN_PROBABILITY], [1., .5])


# ---------------------------------------------------------------------------
# evidence and determinism
# ---------------------------------------------------------------------------

def test_evidence_payload_is_json_and_uses_indicator_id():
    ind = compute_indicators(line_model(), line_samples(), nth_hole=2)
    items = ind.to_evidence()
    assert [item.item_id for item in items] == list(REPORT_ITEM_IDS['indicators'])
    payload = json.loads(json.dumps(items[0].to_dict()))['payload']
    assert payload['indicators'][K.DIST_NEAREST]['status'] == 'computed'
    assert payload['indicators'][K.DIST_NEAREST]['max'] == 10.
    assert payload['indicators'][K.KRIGING_VARIANCE]['status'] == 'unavailable'
    assert payload['nth_hole'] == 2
    assert '2 of 11' in items[0].summary


def test_everything_is_deterministic(engines):
    _, engine = engines
    bm = split_plane_model()
    draws = engine.simulate(realizations=20, seed=3)
    realizations = PropertyRealizations.from_conditional_gaussian(draws, n_cells=30, name='g')
    xyz = bm.cell_centers[[0, 7, 12, 20]]
    samples = ConditioningData(xyz[:, 0], xyz[:, 1], xyz[:, 2], np.ones(4), hole_id=['a', 'b', 'c', 'd'])
    kwargs = dict(engine=engine, realizations=realizations, panel=PanelScheme(reblock=(2, 5, 1)), nth_hole=2,
                  spacing=LocalSpacingOptions(n_holes=2, plane='xy', point='mean'), domain=(1, 0))
    a = compute_indicators(bm, samples, **kwargs)
    b = compute_indicators(bm, samples, **kwargs)
    assert list(a) == list(b)
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])
    assert set(a.available()) >= {K.KRIGING_VARIANCE, K.KRIGING_EFFICIENCY, K.SLOPE_OF_REGRESSION, K.N_SAMPLES,
                                  K.DIST_NEAREST, K.DIST_NTH_HOLE, K.LOCAL_SPACING, K.SIM_CV_PANEL}


def test_indicators_module_has_no_numeric_defaults():
    module = importlib.import_module('gempy_plugins.wip.resource_reporting.indicators')
    for name, obj in vars(module).items():
        if name.startswith('_') or getattr(obj, '__module__', None) != module.__name__:
            continue
        functions = [obj] if inspect.isfunction(obj) else [
            f for f in vars(obj).values() if inspect.isfunction(f)] if inspect.isclass(obj) else []
        for function in functions:
            for parameter in inspect.signature(function).parameters.values():
                default = parameter.default
                assert isinstance(default, bool) or not isinstance(default, (int, float)), \
                    f"{function.__qualname__}({parameter.name}={default!r})"


def test_domain_probability_with_fault_key_and_lith_only_ensemble():
    bm = grid_model((2, 1, 1), {(1, 0): [1., 0.], (1, 1): [0., 1.]})
    bm.lith, bm.fault = np.array([1, 1]), np.array([0, 1])
    ensemble = DomainEnsemble(np.array([[1, 2], [1, 1]]))          # lith only (fault=None)
    ind = compute_indicators(bm, None, domain_ensemble=ensemble, domain=(1, 1))
    np.testing.assert_allclose(ind[K.DOMAIN_PROBABILITY], [np.nan, .5])
    assert 'no fault blocks' in ind.metadata['provenance'][K.DOMAIN_PROBABILITY]['method']
