"""Tests for ``panels`` (C1): panel assignment, tonnage weighting and panel intervals."""
import importlib
import inspect
import json

import numpy as np
import pytest
from scipy.stats import norm

from gempy_plugins.property_estimation.block_model import BlockModel
from gempy_plugins.property_estimation.realizations import PropertyRealizations
from gempy_plugins.wip.resource_reporting.contracts import REPORT_ITEM_IDS
from gempy_plugins.wip.resource_reporting.panels import (
    PanelIntervals, Panels, PanelScheme, build_panels, panel_intervals, panel_means)

from .verify_helper import plane_embedding


def grid_model(shape, fractions, *, spacing=(1., 1., 1.)):
    """Block model with cell centres ``index * spacing`` (C order) and the given volume fractions."""
    spacing = np.asarray(spacing, float)
    centers = np.indices(shape).reshape(3, -1).T * spacing
    lo = -spacing / 2
    hi = lo + np.asarray(shape) * spacing
    extent = tuple(float(v) for pair in zip(lo, hi) for v in pair)
    n = int(np.prod(shape))
    lith = np.zeros(n, int)
    for (l, _), f in fractions.items():
        lith[np.asarray(f) > 0] = l
    return BlockModel(extent=extent, resolution=tuple(shape), cell_centers=centers, cell_volume=float(np.prod(spacing)),
                      lith=lith, fault=np.zeros(n, int),
                      volume_fraction={k: np.asarray(v, float) for k, v in fractions.items()})


def split_plane_model(density=2.):
    """6 x 5 x 1 plane; slice x=3 is domain (2, 0), the rest domain (1, 0) (matches plane_embedding split_at=3)."""
    inside = np.ones((6, 5, 1), bool)
    inside[3] = False
    bm = grid_model((6, 5, 1), {(1, 0): inside.ravel().astype(float), (2, 0): (~inside).ravel().astype(float)})
    if density is not None:
        bm.set_density(density, basis='dry')
    return bm


# ---------------------------------------------------------------------------
# scheme and assignment
# ---------------------------------------------------------------------------

def test_scheme_requires_exactly_one_option():
    with pytest.raises(ValueError, match='exactly one'):
        PanelScheme()
    with pytest.raises(ValueError, match='exactly one'):
        PanelScheme(reblock=(2, 2, 1), target_tonnes=10.)
    with pytest.raises(ValueError, match='positive integers'):
        PanelScheme(reblock=(2, 0, 1))
    with pytest.raises(ValueError, match='positive'):
        PanelScheme(target_tonnes=-5.)


def test_reblock_assignment_and_broadcast():
    bm = grid_model((4, 3, 1), {(1, 0): np.ones(12)})
    bm.set_density(2., basis='dry')
    panels = build_panels(bm, PanelScheme(reblock=(2, 2, 1)))
    # coarse grid 2 x 2: x {0,1},{2,3}; y {0,1},{2}
    expected = np.array([0, 0, 1, 0, 0, 1, 2, 2, 3, 2, 2, 3])
    np.testing.assert_array_equal(panels.panel_id, expected)
    np.testing.assert_array_equal(panels.coarse_index, [[0, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0]])
    np.testing.assert_allclose(panels.panel_weights(), [8., 4., 8., 4.])
    np.testing.assert_allclose(panels.broadcast([10., 20., 30., 40.]), [10, 10, 20, 10, 10, 20, 30, 30, 40, 30, 30, 40])
    assert [c.tolist() for c in panels.cells()] == [[0, 1, 3, 4], [2, 5], [6, 7, 9, 10], [8, 11]]
    assert panels.metadata['weight_units'] == 't'


def test_cells_without_domain_material_are_in_no_panel():
    bm = split_plane_model()
    panels = build_panels(bm, PanelScheme(reblock=(2, 5, 1)), domain=(1, 0))
    assert np.all(panels.panel_id.reshape(6, 5)[3] == -1)
    assert panels.n_panels == 3
    np.testing.assert_allclose(panels.panel_weights(), [20., 10., 20.])
    out = panels.broadcast(np.arange(3.))
    assert np.isnan(out.reshape(6, 5)[3]).all()


def test_partial_volume_fraction_weights_contact_cells():
    bm = grid_model((2, 1, 1), {(1, 0): [1., .25], (2, 0): [0., .75]})
    bm.set_density({(1, 0): 2., (2, 0): 4.}, basis='dry')
    panels = build_panels(bm, PanelScheme(reblock=(2, 1, 1)), domain=(1, 0))
    np.testing.assert_allclose(panels.weights, [2., .5])          # tonnes of domain (1, 0) only
    means, content, covered, uncovered = panel_means(np.array([[1., 3.]]), panels)
    np.testing.assert_allclose(means, [[(2. * 1 + .5 * 3) / 2.5]])
    np.testing.assert_allclose(content, [[3.5]])
    np.testing.assert_allclose(covered, [2.5])
    np.testing.assert_allclose(uncovered, [0.])


def test_tonnes_weighting_needs_density_volume_does_not():
    bm = split_plane_model(density=None)
    with pytest.raises(ValueError, match='density'):
        build_panels(bm, PanelScheme(reblock=(2, 5, 1)))
    panels = build_panels(bm, PanelScheme(reblock=(2, 5, 1)), weighting='volume')
    assert panels.weighting == 'volume' and panels.metadata['weight_units'] == 'm3'
    with pytest.raises(ValueError, match='target_tonnes'):
        build_panels(bm, PanelScheme(target_tonnes=10.), weighting='volume')


def test_target_tonnes_resolves_hand_checked_reblock():
    # 6 x 5 cells of 2 t. Candidates (m, m, 1): medians 2, 8, 15, 12, 30, 60 t -> 20 t picks (3, 3, 1).
    bm = grid_model((6, 5, 1), {(1, 0): np.ones(30)})
    bm.set_density(2., basis='wet')
    panels = build_panels(bm, PanelScheme(target_tonnes=20.))
    assert panels.reblock == (3, 3, 1)
    assert panels.metadata['median_panel_tonnes'] == pytest.approx(15.)
    assert panels.metadata['resolved_reblock'] == [3, 3, 1]
    assert panels.metadata['target_tonnes'] == 20.
    # deterministic
    again = build_panels(bm, PanelScheme(target_tonnes=20.))
    np.testing.assert_array_equal(panels.panel_id, again.panel_id)


def test_target_tonnes_respects_anisotropic_cells():
    bm = grid_model((8, 8, 2), {(1, 0): np.ones(128)}, spacing=(10., 10., 20.))
    bm.set_density(1., basis='dry')
    panels = build_panels(bm, PanelScheme(target_tonnes=8000.))   # 2 x 2 x 1 cells of 2000 m3
    assert panels.reblock == (2, 2, 1)


def test_groups_map_cells_to_active_nodes():
    bm = split_plane_model()
    panels = build_panels(bm, PanelScheme(reblock=(5, 5, 1)))   # panel 0 straddles the gap at x=3
    node_indices = np.flatnonzero(bm.volume_fraction[(1, 0)] > 0)
    groups = panels.groups(node_indices)
    assert len(groups) == 2
    cells0 = node_indices[groups[0]]
    assert set(cells0 // 5) == {0, 1, 2, 4}
    assert set(node_indices[groups[1]] // 5) == {5}
    restricted = panels.groups(node_indices, cell_mask=np.arange(30) < 10)
    assert len(restricted[0]) == 10 and len(restricted[1]) == 0


# ---------------------------------------------------------------------------
# panel means and NaN policy
# ---------------------------------------------------------------------------

def test_panel_means_leave_out_nan_cells_and_report_them():
    bm = grid_model((4, 1, 1), {(1, 0): np.ones(4)})
    bm.set_density(1., basis='dry')
    panels = build_panels(bm, PanelScheme(reblock=(2, 1, 1)))
    values = np.array([[1., np.nan, 3., 5.], [2., np.nan, 5., 7.]])
    means, content, covered, uncovered = panel_means(values, panels)
    np.testing.assert_allclose(means, [[1., 4.], [2., 6.]])
    np.testing.assert_allclose(covered, [1., 2.])
    np.testing.assert_allclose(uncovered, [1., 0.])
    np.testing.assert_allclose(content, [[1., 8.], [2., 12.]])


def test_panel_means_reject_realization_dependent_nan_pattern():
    bm = grid_model((2, 1, 1), {(1, 0): np.ones(2)})
    bm.set_density(1., basis='dry')
    panels = build_panels(bm, PanelScheme(reblock=(2, 1, 1)))
    with pytest.raises(ValueError, match='same cells'):
        panel_means(np.array([[1., np.nan], [1., 2.]]), panels)


def test_panel_fully_uncovered_is_nan():
    bm = grid_model((4, 1, 1), {(1, 0): np.ones(4)})
    bm.set_density(1., basis='dry')
    realizations = PropertyRealizations(np.array([[np.nan, np.nan, 1., 2.], [np.nan, np.nan, 3., 4.]]),
                                        [], np.array([5, 5]), name='cu')
    result = panel_intervals(realizations, bm, PanelScheme(reblock=(2, 1, 1)), .5)
    assert np.isnan(result.mean[0]) and np.isnan(result.lo[0]) and np.isnan(result.rel_halfwidth[0])
    assert result.metadata['panels_without_coverage'] == 1
    assert result.metadata['uncovered_tonnes'] == pytest.approx(2.)
    assert np.isfinite(result.mean[1])


# ---------------------------------------------------------------------------
# panel intervals
# ---------------------------------------------------------------------------

def test_panel_intervals_hand_checked():
    bm = grid_model((4, 1, 1), {(1, 0): np.ones(4)})
    bm.set_density(2., basis='dry')
    bm.metadata['units'] = {'cu': '%'}
    values = np.array([[1., 1., 2., 2.], [2., 2., 4., 4.], [3., 3., 6., 6.]])
    realizations = PropertyRealizations(values, [(1, 0)], np.array([9, 9, 9]), name='cu')
    result = panel_intervals(realizations, bm, PanelScheme(reblock=(2, 1, 1)), .5)
    assert isinstance(result, PanelIntervals)
    np.testing.assert_allclose(result.mean, [2., 4.])
    np.testing.assert_allclose(result.lo, [1.5, 3.])        # linear quantile 0.25 of (1, 2, 3) and (2, 4, 6)
    np.testing.assert_allclose(result.hi, [2.5, 5.])
    np.testing.assert_allclose(result.rel_halfwidth, [.25, .25])
    np.testing.assert_allclose(result.tonnes, [4., 4.])
    np.testing.assert_allclose(result.content_mean, [8., 16.])
    np.testing.assert_allclose(result.content_lo, [6., 12.])
    assert result.metadata['content_unit'] == 't x %'
    np.testing.assert_allclose(result.to_cells('mean'), [2., 2., 4., 4.])
    np.testing.assert_array_equal(result.contains(np.array([2.6, 3.])), [False, True])
    with pytest.raises(ValueError):
        result.to_cells('nope')


@pytest.mark.parametrize('level', [0, 1, 1.5, -.1, True])
def test_level_is_validated(level):
    bm = grid_model((2, 1, 1), {(1, 0): np.ones(2)})
    bm.set_density(1., basis='dry')
    realizations = PropertyRealizations(np.ones((2, 2)), [(1, 0)], np.zeros(2, int))
    with pytest.raises(ValueError, match='level'):
        panel_intervals(realizations, bm, PanelScheme(reblock=(1, 1, 1)), level)


def test_panel_intervals_need_density():
    bm = grid_model((2, 1, 1), {(1, 0): np.ones(2)})
    realizations = PropertyRealizations(np.ones((2, 2)), [(1, 0)], np.zeros(2, int))
    with pytest.raises(ValueError, match='density'):
        panel_intervals(realizations, bm, PanelScheme(reblock=(1, 1, 1)), .9)
    result = panel_intervals(realizations, bm, PanelScheme(reblock=(1, 1, 1)), .9, density=2.5)
    np.testing.assert_allclose(result.tonnes, [2.5, 2.5])


def test_prebuilt_volume_panels_are_rejected():
    bm = grid_model((2, 1, 1), {(1, 0): np.ones(2)})
    panels = build_panels(bm, PanelScheme(reblock=(1, 1, 1)), weighting='volume')
    realizations = PropertyRealizations(np.ones((2, 2)), [(1, 0)], np.zeros(2, int))
    with pytest.raises(ValueError, match='tonnage'):
        panel_intervals(realizations, bm, panels, .9)


def test_evidence_is_json_and_uses_indicator_id():
    bm = grid_model((4, 1, 1), {(1, 0): np.ones(4)})
    bm.set_density(1., basis='dry')
    values = np.array([[1., 1., 2., 2.], [2., 2., 4., 4.]])
    result = panel_intervals(PropertyRealizations(values, [(1, 0)], np.array([3, 3]), name='cu'), bm,
                             PanelScheme(reblock=(2, 1, 1)), .8)
    items = result.to_evidence()
    assert [item.item_id for item in items] == list(REPORT_ITEM_IDS['indicators'])
    payload = json.loads(json.dumps(items[0].to_dict()))['payload']
    assert payload['level'] == .8 and payload['n_panels'] == 2 and payload['distinct_seeds'] == [3]


# ---------------------------------------------------------------------------
# Gaussian coverage sanity against the engine's analytic block moments
# ---------------------------------------------------------------------------

@pytest.fixture(scope='module')
def gaussian_case():
    pytest.importorskip('torch')
    from gempy_plugins.property_estimation.gaussian_fields import GaussianCovariance, GaussianFieldSimulator
    embedding = plane_embedding((6, 5, 1), split_at=3)
    simulator = GaussianFieldSimulator(embedding, GaussianCovariance(2., 3.), n_frequencies=48, dtype='float64')
    observations, values = np.array([0, 7, 12, 20]), np.array([1., 4., 2., .5])
    engine = simulator.condition(observations, values, mean=2., noise_variance=np.array([0., .1, 0., 0.]))
    draws = engine.simulate(realizations=4000, seed=11)
    realizations = PropertyRealizations.from_conditional_gaussian(draws, n_cells=30, name='grade')
    return engine, realizations, split_plane_model(density=2.)


@pytest.mark.parametrize('reblock', [(2, 5, 1), (5, 5, 1), (1, 1, 1)])
def test_panel_intervals_match_analytic_block_moments(gaussian_case, reblock):
    engine, realizations, bm = gaussian_case
    level = .8
    result = panel_intervals(realizations, bm, PanelScheme(reblock=reblock), level)
    node_indices = np.asarray(engine.embedding.node_indices)
    groups = result.panels.groups(node_indices)
    assert all(len(g) for g in groups)
    mean, variance = engine.block_moments(groups)
    n_real = realizations.n_realizations
    sd = np.sqrt(variance)
    informative = sd > 1e-6
    # tonnage-weighted mean equals the equal-weight node average here (0/1 fractions, one density)
    np.testing.assert_allclose(result.mean, mean, atol=1e-9 + 5 * float(sd.max()) / np.sqrt(n_real))
    means, *_ = panel_means(realizations.values, result.panels)
    np.testing.assert_allclose(means.var(axis=0, ddof=1)[informative], variance[informative], rtol=.12)
    z = norm.ppf(.5 + level / 2)
    half = (result.hi - result.lo) / 2
    np.testing.assert_allclose(half[informative], z * sd[informative], rtol=.12)
    # empirical coverage of the analytic interval
    inside = np.abs(means - mean) <= z * sd
    coverage = inside[:, informative].mean(axis=0)
    assert np.all(np.abs(coverage - level) < .04), coverage


def test_straddling_panel_uses_both_components(gaussian_case):
    engine, realizations, bm = gaussian_case
    result = panel_intervals(realizations, bm, PanelScheme(reblock=(5, 5, 1)), .9)
    components = np.asarray(engine.embedding.component_ids)
    groups = result.panels.groups(np.asarray(engine.embedding.node_indices))
    assert len(np.unique(components[groups[0]])) == 2


def test_panel_intervals_are_deterministic(gaussian_case):
    _, realizations, bm = gaussian_case
    a = panel_intervals(realizations, bm, PanelScheme(reblock=(2, 5, 1)), .9)
    b = panel_intervals(realizations, bm, PanelScheme(reblock=(2, 5, 1)), .9)
    for name in ('mean', 'lo', 'hi', 'rel_halfwidth', 'content_mean'):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))


def test_panels_module_has_no_numeric_defaults():
    module = importlib.import_module('gempy_plugins.wip.resource_reporting.panels')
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
