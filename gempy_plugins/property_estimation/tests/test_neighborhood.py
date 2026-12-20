"""Neighbourhood extras for the GSTools path: min_samples, max_per_hole, octants (None = off)."""
import numpy as np
import pytest

from gempy_plugins.property_estimation.neighborhood import Neighborhood, local_neighbor_indices, neighborhood_counts
from gempy_plugins.wip.resource_reporting.tests.verify_helper import tiny_drillholes

gs = pytest.importorskip('gstools')


@pytest.fixture(scope='module')
def holes():
    table = tiny_drillholes(seed=0)
    # a small jitter breaks the exact distance ties of the regular 10 m spacing
    jitter = np.random.default_rng(1).normal(scale=.5, size=table['xyz_mid'].shape)
    return table['xyz_mid'] + jitter, table['hole_id']


@pytest.fixture(scope='module')
def model():
    return gs.Exponential(dim=3, var=1., len_scale=[60., 30., 15.], angles=[.4, 0., 0.])


QUERIES = np.array([[25., 12., 50.], [50., 20., 50.], [78., 28., 12.], [0., 0., 100.]])


def _isometric(model, xyz):
    return np.array(model.isometrize((xyz[:, 0], xyz[:, 1], xyz[:, 2]))).T


def _greedy_oracle(model, query, cond, neighborhood, hole_id):
    """Brute force: sort by isometrised distance, apply the caps greedily."""
    q, c = _isometric(model, query[None])[0], _isometric(model, cond)
    distance = np.linalg.norm(c - q, axis=1)
    order = np.argsort(distance, kind='stable')
    if neighborhood.mode == 'range':
        order = order[distance[order] <= neighborhood.radius]
    limit = neighborhood.n if neighborhood.mode == 'n_closest' else len(order)
    per_hole, per_octant, chosen = {}, {}, []
    for index in order:
        octant = tuple(c[index] - q >= 0)
        if neighborhood.max_per_hole is not None and per_hole.get(hole_id[index], 0) >= neighborhood.max_per_hole:
            continue
        if neighborhood.octants is not None and per_octant.get(octant, 0) >= neighborhood.octants:
            continue
        chosen.append(index)
        per_hole[hole_id[index]] = per_hole.get(hole_id[index], 0) + 1
        per_octant[octant] = per_octant.get(octant, 0) + 1
        if len(chosen) == limit:
            break
    if neighborhood.min_samples is not None and len(chosen) < neighborhood.min_samples:
        return []
    return chosen


def test_defaults_are_off_and_non_binding_caps_reproduce_the_plain_search(holes, model):
    xyz, hole_id = holes
    plain = Neighborhood(mode='n_closest', n=7)
    assert (plain.min_samples, plain.max_per_hole, plain.octants) == (None, None, None) and not plain.has_extras
    reference = local_neighbor_indices(QUERIES, xyz, plain, model)
    loose = Neighborhood(mode='n_closest', n=7, max_per_hole=100, octants=100, min_samples=1)
    for expected, actual in zip(reference, local_neighbor_indices(QUERIES, xyz, loose, model, hole_id=hole_id)):
        np.testing.assert_array_equal(actual, expected)
    plain_range = Neighborhood(mode='range', radius=.8)
    loose_range = Neighborhood(mode='range', radius=.8, max_per_hole=100)
    for expected, actual in zip(local_neighbor_indices(QUERIES, xyz, plain_range, model),
                                local_neighbor_indices(QUERIES, xyz, loose_range, model, hole_id=hole_id)):
        assert sorted(actual.tolist()) == sorted(np.asarray(expected).tolist())
    # hole_id is accepted and ignored when no cap needs it
    for expected, actual in zip(reference, local_neighbor_indices(QUERIES, xyz, plain, model, hole_id=hole_id)):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('neighborhood', [
    Neighborhood(mode='n_closest', n=6, max_per_hole=2),
    Neighborhood(mode='n_closest', n=8, octants=1),
    Neighborhood(mode='n_closest', n=9, max_per_hole=3, octants=2),
    Neighborhood(mode='range', radius=1.2, max_per_hole=3),
    Neighborhood(mode='range', radius=1.5, octants=2, min_samples=3),
])
def test_caps_match_a_brute_force_greedy_oracle(holes, model, neighborhood):
    xyz, hole_id = holes
    selected = local_neighbor_indices(QUERIES, xyz, neighborhood, model, hole_id=hole_id)
    assert len(selected) == len(QUERIES)
    for query, actual in zip(QUERIES, selected):
        assert actual.tolist() == _greedy_oracle(model, query, xyz, neighborhood, hole_id)
        if neighborhood.max_per_hole is not None and len(actual):
            assert np.unique(hole_id[actual], return_counts=True)[1].max() <= neighborhood.max_per_hole


def test_max_per_hole_spreads_the_search_over_holes(holes, model):
    xyz, hole_id = holes
    query = np.array([[20., 10., 50.]])            # on hole DH01
    isotropic = gs.Exponential(dim=3, var=1., len_scale=20.)
    plain = local_neighbor_indices(query, xyz, Neighborhood(mode='n_closest', n=6), isotropic)[0]
    capped = local_neighbor_indices(query, xyz, Neighborhood(mode='n_closest', n=6, max_per_hole=2), isotropic,
                                    hole_id=hole_id)[0]
    assert set(hole_id[plain]) == {'DH01'}
    assert len(set(hole_id[plain])) < len(set(hole_id[capped])) and len(capped) == 6
    n_samples, n_holes = neighborhood_counts([plain, capped], hole_id)
    np.testing.assert_array_equal(n_samples, [6, 6])
    assert n_holes[1] == 3
    _, no_holes = neighborhood_counts([plain], None)
    assert np.isnan(no_holes).all()


def test_min_samples_leaves_sparse_queries_empty(holes, model):
    xyz, hole_id = holes
    # only four holes exist, so one sample per hole can never reach five samples
    sparse = Neighborhood(mode='n_closest', n=6, max_per_hole=1, min_samples=5)
    assert all(len(idx) == 0 for idx in local_neighbor_indices(QUERIES, xyz, sparse, model, hole_id=hole_id))
    reachable = Neighborhood(mode='n_closest', n=6, max_per_hole=1, min_samples=4)
    assert all(len(idx) == 4 for idx in local_neighbor_indices(QUERIES, xyz, reachable, model, hole_id=hole_id))
    tight = Neighborhood(mode='range', radius=.05, min_samples=1)
    selected = local_neighbor_indices(np.array([[0., 0., 0.], xyz[3] + .01]), xyz, tight, model)
    assert len(selected[0]) == 0 and selected[1].tolist() == [3]


def test_validation_and_record(holes, model):
    xyz, hole_id = holes
    with pytest.raises(ValueError, match='hole_id'):
        local_neighbor_indices(QUERIES, xyz, Neighborhood(mode='n_closest', n=4, max_per_hole=1), model)
    with pytest.raises(ValueError, match='hole_id'):
        local_neighbor_indices(QUERIES, xyz, Neighborhood(mode='n_closest', n=4, max_per_hole=1), model,
                               hole_id=hole_id[:-1])
    for bad in (dict(mode='all', octants=1), dict(mode='n_closest', n=4, max_per_hole=0),
                dict(mode='range', radius=1., min_samples=1.5), dict(mode='n_closest', n=4, min_samples=5),
                dict(mode='n_closest', n=4, octants=True)):
        with pytest.raises(ValueError):
            Neighborhood(**bad)
    record = Neighborhood(mode='range', radius=2, octants=2, min_samples=3).to_record()
    assert record == dict(mode='range', n=None, radius=2., min_samples=3, max_per_hole=None, octants=2)
