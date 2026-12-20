"""Cell declustering (A4)."""
import numpy as np
import pytest

from gempy_plugins.property_estimation.declustering import (
    cell_declustering_weights, declustered_mean, declustering_curve,
)


def _grade(xyz):
    return 1. + .02 * xyz[:, 0] + .03 * xyz[:, 1]          # mean over [0, 100]^2 is exactly 3.5


def _clustered_samples(seed=0):
    """A regular 10 m grid of 100 samples plus 100 extra samples clustered in the high-grade corner."""
    x, y = np.meshgrid(np.arange(5., 100., 10.), np.arange(5., 100., 10.), indexing='ij')
    regular = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, 50.)))
    rng = np.random.default_rng(seed)
    cluster = np.column_stack((rng.uniform(80, 100, 100), rng.uniform(80, 100, 100), np.full(100, 50.)))
    xyz = np.vstack((regular, cluster))
    return xyz, _grade(xyz)


def test_declustering_removes_clustered_sampling_bias():
    xyz, values = _clustered_samples()
    true_mean = 3.5
    naive = values.mean()
    assert naive - true_mean > .8                            # preferential sampling of high grade
    for n_offsets, seed in ((1, None), (8, 3)):
        weights = cell_declustering_weights(xyz, 10., n_offsets=n_offsets, seed=seed)
        assert weights.shape == (200,) and weights.sum() == pytest.approx(1.)
        assert abs(declustered_mean(values, weights) - true_mean) < .1
        assert weights[100:].mean() < weights[:100].mean()   # clustered samples count less


def test_regular_sampling_gives_equal_weights_and_axis_can_be_ignored():
    xyz, _ = _clustered_samples()
    regular = xyz[:100]
    np.testing.assert_allclose(cell_declustering_weights(regular, 10.), 1 / 100)
    # Ten samples down each of ten vertical holes: inf on z declusters per column.
    holes = np.repeat(regular[:10, :2], 10, axis=0)
    column = np.column_stack((holes, np.tile(np.arange(10.), 10)))
    np.testing.assert_allclose(cell_declustering_weights(column, (10., 10., np.inf)), 1 / 100)
    one_hole = np.vstack((column, [[500., 500., 0.]]))       # an isolated sample holds a whole cell
    weights = cell_declustering_weights(one_hole, (10., 10., np.inf))
    assert weights[-1] == pytest.approx(1 / 11)


def test_cell_size_and_seed_are_explicit():
    xyz, _ = _clustered_samples()
    with pytest.raises(ValueError, match='seed'):
        cell_declustering_weights(xyz, 10., n_offsets=4)
    with pytest.raises(ValueError, match='cell_size'):
        cell_declustering_weights(xyz, 0.)
    with pytest.raises(ValueError, match='xyz'):
        cell_declustering_weights(xyz[:, :2], 10.)
    a = cell_declustering_weights(xyz, 10., n_offsets=4, seed=1)
    b = cell_declustering_weights(xyz, 10., n_offsets=4, seed=1)
    np.testing.assert_array_equal(a, b)


def test_declustered_mean_ignores_nan_and_renormalises():
    assert declustered_mean([1., np.nan, 3.], [.25, .5, .25]) == pytest.approx(2.)
    assert np.isnan(declustered_mean([np.nan], [1.]))
    with pytest.raises(ValueError):
        declustered_mean([1., 2.], [1.])


def test_declustering_curve_spans_naive_to_declustered():
    xyz, values = _clustered_samples()
    sizes, means = declustering_curve(xyz, values, [.01, 10., 1e4])
    np.testing.assert_allclose(sizes, [.01, 10., 1e4])
    assert means[0] == pytest.approx(values.mean())          # every sample in its own cell
    assert means[2] == pytest.approx(values.mean())          # one cell holds every sample
    assert means[1] < means[0] - .8
