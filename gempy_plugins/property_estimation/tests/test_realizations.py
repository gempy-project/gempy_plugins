import inspect
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from gempy_plugins.property_estimation.gaussian_fields import (
    GaussianCovariance, GaussianFieldSimulator, GaussianRealizations)
from gempy_plugins.property_estimation.realizations import PropertyRealizations, spawn_unit_seeds
from gempy_plugins.property_estimation.transforms import NormalScoreTransform
from gempy_plugins.wip.resource_reporting.tests.verify_helper import plane_embedding, tiny_drillholes

SHAPE = (6, 5, 1)
N_CELLS = 30
SPLIT_CELLS = np.arange(15, 20)          # the x == 3 slice that plane_embedding leaves inactive
OBSERVED_NODES = np.array([2, 9, 18])    # node 18 lies in the second component (cell 23)


def _simulator(embedding=None):
    return GaussianFieldSimulator(embedding if embedding is not None else plane_embedding(),
                                  GaussianCovariance(2., 1.), n_frequencies=64, dtype='float64')


def _slice_embedding():
    """The complement of ``plane_embedding()``: only the x == 3 slice, a second unit."""
    from gempy_plugins.property_estimation.geological_coordinates import (
        AnisotropicGraph, GeologicalEmbedding, GeologicalMetricField)
    xyz = np.indices(SHAPE).reshape(3, -1).T.astype(float)
    mask = np.zeros(SHAPE, bool)
    mask[3] = True
    metric = GeologicalMetricField.from_gradients(xyz, np.tile([0., 0., 1.], (len(xyz), 1)), mask,
                                                 anisotropy_ratio=1, metadata={'domain_keys': [[2, 0]]})
    return GeologicalEmbedding.from_graph(AnisotropicGraph.from_metric(metric), landmarks=4, dimensions=2)


def test_back_transformed_realizations_honour_data_at_observation_cells():
    grades = tiny_drillholes(0)['grade']
    transform = NormalScoreTransform.fit(grades, tails=(0., 3 * grades.max()))
    data = grades[[4, 17, 31]]
    field = _simulator().condition(OBSERVED_NODES, transform.forward(data), mean=0.)
    draws = field.simulate(realizations=50, seed=21)
    real = PropertyRealizations.from_conditional_gaussian(draws, n_cells=N_CELLS, transform=transform, name='cu_pct')
    assert (real.n_realizations, real.n_cells) == (50, N_CELLS)
    cells = plane_embedding().node_indices[OBSERVED_NODES]
    np.testing.assert_array_equal(cells, [2, 9, 23])
    np.testing.assert_allclose(real.values[:, cells], np.broadcast_to(data, (50, 3)), rtol=1e-8)
    assert np.isnan(real.values[:, SPLIT_CELLS]).all()
    active = np.setdiff1d(np.arange(N_CELLS), SPLIT_CELLS)
    assert np.isfinite(real.values[:, active]).all()
    assert real.values[:, active].min() >= 0 and real.values[:, active].max() <= 3 * grades.max()
    assert real.transform is transform and real.metadata['back_transformed'] and real.name == 'cu_pct'
    assert real.domain_keys == [(1, 0)]
    # back-transforming is applied per node, so it matches transforming the latent draws directly
    np.testing.assert_allclose(real.values[:, active], transform.back(draws.values.numpy()), rtol=1e-12)


def test_ensemble_moments_converge_to_conditional_gaussian_moments():
    field = _simulator().condition(OBSERVED_NODES, [2.5, .3, 1.8], mean=1.5)
    real = PropertyRealizations.from_conditional_gaussian(
        field.simulate(realizations=4000, seed=8, realization_batch_size=1000), n_cells=N_CELLS)
    moments = field.moments()
    cells = plane_embedding().node_indices
    expected_mean, expected_var = moments.mean.numpy(), moments.variance.numpy()
    n = real.n_realizations
    mean, variance = real.mean(), real.variance()
    assert np.isnan(mean[SPLIT_CELLS]).all() and np.isnan(variance[SPLIT_CELLS]).all()
    assert np.all(np.abs(mean[cells] - expected_mean) < 6 * np.sqrt(expected_var / n) + 1e-10)
    assert np.all(np.abs(variance[cells] - expected_var) < 6 * expected_var * np.sqrt(2 / (n - 1)) + 1e-10)
    np.testing.assert_allclose(variance[cells[OBSERVED_NODES]], 0, atol=1e-12)
    # mean/quantile/probability agree with numpy on the populated cells
    np.testing.assert_allclose(mean[cells], real.values[:, cells].mean(axis=0))
    np.testing.assert_allclose(real.quantile([.5])[0, cells], np.median(real.values[:, cells], axis=0))
    np.testing.assert_allclose(real.probability_above(1.5)[cells], (real.values[:, cells] > 1.5).mean(axis=0))


def test_seeds_are_recorded_and_reproducible_across_batches():
    field = _simulator().condition(OBSERVED_NODES, [1., 0., -1.])
    first = PropertyRealizations.from_conditional_gaussian(field.simulate(realizations=7, seed=5), n_cells=N_CELLS)
    again = PropertyRealizations.from_conditional_gaussian(field.simulate(realizations=7, seed=5), n_cells=N_CELLS)
    other = PropertyRealizations.from_conditional_gaussian(field.simulate(realizations=7, seed=6), n_cells=N_CELLS)
    np.testing.assert_array_equal(first.values, again.values)
    assert not np.allclose(first.values, other.values, equal_nan=True)
    np.testing.assert_array_equal(first.seeds, np.full(7, 5))
    assert first.seeds.dtype == np.int64 and first.metadata['realization_index'] == list(range(7))
    assert first.metadata['source']['seed'] == 5
    assert first.metadata['source']['basis_fingerprint'] == field.simulator.basis_fingerprint
    batches = [PropertyRealizations.from_conditional_gaussian(batch, n_cells=N_CELLS)
               for batch in field.iter_simulate(realizations=7, seed=5, realization_batch_size=3)]
    assert [batch.metadata['realization_index'] for batch in batches] == [[0, 1, 2], [3, 4, 5], [6]]
    np.testing.assert_allclose(np.concatenate([batch.values for batch in batches]), first.values,
                               rtol=1e-12, atol=1e-12)
    # unconditional simulator output works too
    prior = PropertyRealizations.from_conditional_gaussian(_simulator().simulate(realizations=2, seed=9), n_cells=N_CELLS)
    np.testing.assert_array_equal(prior.seeds, [9, 9])


def test_from_conditional_gaussian_validates_inputs():
    draws = _simulator().simulate(realizations=2, seed=1)
    with pytest.raises(ValueError, match='does not match the embedding grid'):
        PropertyRealizations.from_conditional_gaussian(draws, n_cells=N_CELLS + 1)
    no_seed = GaussianRealizations(draws.values, draws.embedding, metadata={})
    with pytest.raises(ValueError, match="no 'seed'"):
        PropertyRealizations.from_conditional_gaussian(no_seed, n_cells=N_CELLS)
    fake = SimpleNamespace(node_indices=draws.embedding.node_indices, grid_shape=SHAPE, metadata={})
    with pytest.raises(ValueError, match='domain_keys'):
        PropertyRealizations.from_conditional_gaussian(SimpleNamespace(values=draws.values, embedding=fake,
                                                                       metadata=dict(seed=1)), n_cells=N_CELLS)


def test_combine_two_units_drawn_with_their_own_seeds():
    seeds = spawn_unit_seeds(42, 2)
    assert seeds == spawn_unit_seeds(42, 2) and seeds[0] != seeds[1]
    assert all(isinstance(seed, int) and seed >= 0 for seed in seeds)
    first_transform = NormalScoreTransform.fit([.5, 1., 2., 4.])
    unit_a = _simulator().condition(OBSERVED_NODES, first_transform.forward([1., 2., .5]))
    unit_b = _simulator(_slice_embedding()).condition([1], [3.], mean=2.)
    part_a = PropertyRealizations.from_conditional_gaussian(unit_a.simulate(realizations=6, seed=seeds[0]),
                                                            n_cells=N_CELLS, transform=first_transform, name='cu')
    part_b = PropertyRealizations.from_conditional_gaussian(unit_b.simulate(realizations=6, seed=seeds[1]),
                                                            n_cells=N_CELLS, name='cu')
    merged = PropertyRealizations.combine([part_a, part_b])
    assert np.isfinite(merged.values).all()
    np.testing.assert_array_equal(merged.values[:, SPLIT_CELLS], part_b.values[:, SPLIT_CELLS])
    np.testing.assert_array_equal(merged.values[:, :15], part_a.values[:, :15])
    np.testing.assert_allclose(merged.values[:, 16], 3.)
    assert merged.domain_keys == [(1, 0), (2, 0)]
    np.testing.assert_array_equal(merged.seeds, part_a.seeds)
    assert merged.metadata['part_seeds'] == [
        dict(domain_keys=[(1, 0)], seeds=[seeds[0]] * 6, realization_index=list(range(6))),
        dict(domain_keys=[(2, 0)], seeds=[seeds[1]] * 6, realization_index=list(range(6)))]
    assert merged.metadata['part_transforms'] == [repr(first_transform), 'None']
    assert merged.transform is None and merged.name == 'cu'
    assert PropertyRealizations.combine([part_a, part_b], name='zn').name == 'zn'
    with pytest.raises(ValueError, match='overlaps'):
        PropertyRealizations.combine([part_a, part_b, part_a])


def _hand_built(values, keys=((1, 0),), seeds=None, name=None):
    values = np.asarray(values, float)
    seeds = np.arange(len(values)) if seeds is None else seeds
    return PropertyRealizations(values, list(keys), np.asarray(seeds), name=name)


def test_combine_checks_shapes_and_disjointness():
    nan = np.nan
    left = _hand_built([[1., nan, nan], [2., nan, nan]])
    right = _hand_built([[nan, 3., nan], [nan, 4., nan]], keys=[(1, 0), (2, 0)], seeds=[7, 8])
    merged = PropertyRealizations.combine([left, right])
    np.testing.assert_array_equal(merged.values, [[1, 3, nan], [2, 4, nan]])
    assert merged.domain_keys == [(1, 0), (2, 0)]
    assert merged.metadata['part_seeds'][1] == dict(domain_keys=[(1, 0), (2, 0)], seeds=[7, 8])
    assert 'realization_index' not in merged.metadata
    with pytest.raises(ValueError, match='share n_realizations'):
        PropertyRealizations.combine([left, _hand_built([[nan, 3., nan]])])
    with pytest.raises(ValueError, match='share n_realizations'):
        PropertyRealizations.combine([left, _hand_built([[nan, 3.], [nan, 4.]])])
    with pytest.raises(ValueError, match='overlaps'):
        PropertyRealizations.combine([left, _hand_built([[nan, 3., nan], [5., nan, nan]])])
    with pytest.raises(ValueError, match='at least one'):
        PropertyRealizations.combine([])


def test_summary_helpers_on_a_hand_built_ensemble():
    nan = np.nan
    real = _hand_built([[1., 10., nan], [2., 20., nan], [3., 30., nan], [4., 40., nan]], name='au_gpt')
    np.testing.assert_array_equal(real.mean(), [2.5, 25, nan])
    np.testing.assert_allclose(real.variance(), [5 / 3, 500 / 3, nan])
    np.testing.assert_allclose(real.variance(ddof=0), [1.25, 125, nan])
    quantiles = real.quantile([0., .5, 1.])
    assert quantiles.shape == (3, 3)
    np.testing.assert_array_equal(quantiles, [[1, 10, nan], [2.5, 25, nan], [4, 40, nan]])
    assert real.quantile(.5).shape == (1, 3)
    np.testing.assert_array_equal(real.probability_above(2.), [.5, 1., nan])
    np.testing.assert_array_equal(real.probability_above(2., inclusive=True), [.75, 1., nan])
    assert inspect.signature(PropertyRealizations.probability_above).parameters['threshold'].default \
        is inspect.Parameter.empty
    with pytest.raises(ValueError):
        real.quantile([1.5])
    with pytest.raises(ValueError):
        real.probability_above(np.nan)
    field = real.to_property_field(1, (3, 1, 1))
    assert field.values.shape == (3, 1, 1) and np.isnan(field.variance).all()
    np.testing.assert_array_equal(field.values.ravel(), [2, 20, nan])
    assert field.domain_keys == [(1, 0)] and field.name == 'au_gpt'
    with pytest.raises(IndexError):
        real.to_property_field(4, (3, 1, 1))
    with pytest.raises(ValueError):
        real.to_property_field(0, (2, 1, 1))
