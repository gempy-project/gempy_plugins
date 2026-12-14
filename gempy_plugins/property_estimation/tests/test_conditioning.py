"""Kriging view of ConditionalGaussianField: weights, block moments, C6 diagnostics and unknown mean.

Every check uses a dense numpy oracle on ``simulator.finite_covariance`` (the covariance
the engine conditions on), except the finite-feature test, which compares with exact
kriging under the target ``GaussianCovariance``.
"""
import numpy as np
import pytest

torch = pytest.importorskip('torch')

from gempy_plugins.property_estimation.gaussian_fields import GaussianCovariance, GaussianFieldSimulator
from gempy_plugins.wip.resource_reporting.contracts import validate_diagnostics
from gempy_plugins.wip.resource_reporting.tests.verify_helper import plane_embedding

OBSERVATIONS = np.array([0, 7, 12, 16, 20])          # three in component 0, two in component 1
VALUES = np.array([1., 4., 2., 3., .5])
NOISE = np.array([0., .1, 0., 0., .05])
MEAN = 2.


@pytest.fixture(scope='module')
def simulator():
    return GaussianFieldSimulator(plane_embedding(), GaussianCovariance(2., 3.), n_frequencies=48, dtype='float64')


def _dense(simulator):
    n = len(simulator._component_ids)
    return simulator.finite_covariance(np.arange(n)).numpy(), simulator._component_ids


def _blocks(components):
    split = int(np.sum(components == 0))
    return [np.array([1, 2, 8, 9]), np.array([split + 1, split + 2, split + 6]),
            np.array([split - 2, split - 1, split, split + 1, split + 2]),   # straddles both components
            np.array([4])]


def _ordinary_block_oracle(covariance, components, block, observations=OBSERVATIONS, values=VALUES,
                           noise=NOISE, mean=MEAN, unknown_mean_variance=None):
    """Exact block kriging, one independent system per component (shares w_c = n_c / n).

    ``unknown_mean_variance=None`` gives exact ordinary kriging (Lagrange constraint);
    a value gives simple kriging with the augmented covariance ``C + v`` per component.
    Returns mean, variance, full weight vector, stationary prior block variance.
    """
    estimate, variance, prior = 0., 0., 0.
    weights = np.zeros(len(observations))
    for component in np.unique(components[block]):
        members = block[components[block] == component]
        share = len(members) / len(block)
        c_bb = covariance[np.ix_(members, members)].mean()
        prior += share ** 2 * c_bb
        columns = np.flatnonzero(components[observations] == component)
        if not len(columns):
            estimate += share * mean
            variance += share ** 2 * (c_bb + (unknown_mean_variance or 0.))
            continue
        nodes = observations[columns]
        c_oo = covariance[np.ix_(nodes, nodes)] + np.diag(noise[columns])
        c_ob = covariance[np.ix_(nodes, members)].mean(axis=1)
        if unknown_mean_variance is None:
            k = len(nodes)
            system = np.block([[c_oo, np.ones((k, 1))], [np.ones((1, k)), np.zeros((1, 1))]])
            solution = np.linalg.solve(system, np.append(c_ob, 1.))
            lam, mu = solution[:k], solution[k]
            component_variance = c_bb - lam @ c_ob - mu
        else:
            v = unknown_mean_variance
            lam = np.linalg.solve(c_oo + v, c_ob + v)
            component_variance = c_bb + v - lam @ (c_ob + v)
        estimate += share * (mean + lam @ (values[columns] - mean))
        variance += share ** 2 * component_variance
        weights[columns] = share * lam
    return estimate, variance, weights, prior


def test_weights_and_moments_match_dense_simple_kriging(simulator):
    covariance, components = _dense(simulator)
    n = len(components)
    posterior = simulator.condition(OBSERVATIONS, VALUES, mean=MEAN, noise_variance=NOISE)
    data = covariance[np.ix_(OBSERVATIONS, OBSERVATIONS)] + np.diag(NOISE)
    oracle = np.linalg.solve(data, covariance[:, OBSERVATIONS].T).T

    weights = posterior.weights(np.arange(n), chunk_size=4)
    np.testing.assert_allclose(weights, oracle, atol=1e-10)
    cross = components[:, None] != components[OBSERVATIONS][None, :]
    assert np.all(weights[cross] == 0.)
    moments = posterior.moments()
    np.testing.assert_allclose(MEAN + weights @ (VALUES - MEAN), moments.mean.numpy(), atol=1e-10)
    point_variance = np.diag(covariance) - np.einsum('ij,ij->i', oracle, covariance[:, OBSERVATIONS])
    np.testing.assert_allclose(moments.variance.numpy(), point_variance, atol=1e-10)

    nodes = np.array([3, 0, 22, 14, 7])
    diagnostics = posterior.diagnostics_for(nodes)
    validate_diagnostics(diagnostics, (len(nodes),))
    assert diagnostics['estimation_method'] == 'finite_feature_simple_kriging'
    assert diagnostics['support'] == 'point' and diagnostics['n_features'] == posterior.n_features == 96
    np.testing.assert_allclose(diagnostics['kriging_variance'], point_variance[nodes], atol=1e-10)
    np.testing.assert_allclose(diagnostics['sum_of_weights'], oracle[nodes].sum(axis=1), atol=1e-10)
    selected = oracle[nodes]
    negative = np.abs(np.minimum(selected, 0)).sum(axis=1) / np.abs(selected).sum(axis=1)
    np.testing.assert_allclose(diagnostics['negative_weight_fraction'], negative, atol=1e-10)
    np.testing.assert_array_equal(diagnostics['n_samples'], np.where(components[nodes] == 0, 3, 2))
    assert np.isnan(diagnostics['n_holes']).all()
    # simple kriging: the slope is identically one, so it is reported as NaN (C6)
    assert np.isnan(diagnostics['slope_of_regression']).all()
    prior = np.diag(covariance)[nodes]
    np.testing.assert_allclose(diagnostics['kriging_efficiency'], (prior - point_variance[nodes]) / prior, atol=1e-10)


@pytest.mark.parametrize('unknown_mean_variance', [None, 50.])
def test_block_moments_match_dense_oracle_including_straddling_blocks(simulator, unknown_mean_variance):
    covariance, components = _dense(simulator)
    posterior = simulator.condition(OBSERVATIONS, VALUES, mean=MEAN, noise_variance=NOISE,
                                    unknown_mean_variance=unknown_mean_variance)
    moments = posterior.moments()
    blocks = _blocks(components)
    block_mean, block_variance = posterior.block_moments(blocks, chunk_size=2)
    batched = posterior.block_moments(blocks, chunk_size=1000)        # all groups in one batch
    np.testing.assert_allclose(batched[0], block_mean, atol=1e-12)
    np.testing.assert_allclose(batched[1], block_variance, atol=1e-12)
    v = unknown_mean_variance
    for index, block in enumerate(blocks):
        if v is None:
            # simple kriging: block oracle directly on the dense finite covariance
            c_bb = covariance[np.ix_(block, block)].mean()
            c_bo = covariance[np.ix_(block, OBSERVATIONS)].mean(axis=0)
            data = covariance[np.ix_(OBSERVATIONS, OBSERVATIONS)] + np.diag(NOISE)
            oracle_mean = MEAN + c_bo @ np.linalg.solve(data, VALUES - MEAN)
            oracle_variance = c_bb - c_bo @ np.linalg.solve(data, c_bo)
        else:
            oracle_mean, oracle_variance, _, _ = _ordinary_block_oracle(covariance, components, block,
                                                                        unknown_mean_variance=v)
        assert block_mean[index] == pytest.approx(oracle_mean, abs=1e-9)
        assert block_variance[index] == pytest.approx(oracle_variance, abs=1e-9)
        assert block_mean[index] == pytest.approx(moments.mean.numpy()[block].mean(), abs=1e-10)
        assert block_variance[index] <= moments.variance.numpy()[block].mean() + 1e-12
    # a single-node group is point support
    np.testing.assert_allclose(block_variance[-1], moments.variance.numpy()[4], atol=1e-12)


def test_unknown_mean_converges_to_exact_ordinary_kriging(simulator):
    covariance, components = _dense(simulator)
    n = len(components)
    blocks = _blocks(components)
    exact = [_ordinary_block_oracle(covariance, components, block) for block in blocks]
    point_exact = np.array([_ordinary_block_oracle(covariance, components, np.array([node]))[2] for node in range(n)])
    previous = np.inf
    for v in (1e2, 1e4, 1e6, 1e8):
        posterior = simulator.condition(OBSERVATIONS, VALUES, mean=MEAN, noise_variance=NOISE, unknown_mean_variance=v)
        weights = posterior.weights(np.arange(n))
        error = np.abs(weights - point_exact).max()
        assert error < previous
        previous = error
        mean, variance = posterior.block_moments(blocks)
        assert np.abs(mean - [e[0] for e in exact]).max() < 50 / v
        assert np.abs(variance - [e[1] for e in exact]).max() < 50 / v
    assert previous < 1e-6
    # exactly one Lagrange constraint per component: weights within a component sum to 1
    for component in (0, 1):
        rows, columns = components == component, components[OBSERVATIONS] == component
        np.testing.assert_allclose(weights[np.ix_(rows, columns)].sum(axis=1), 1., atol=1e-6)


def test_unknown_mean_weight_sum_follows_documented_tolerance(simulator):
    """``1 - sum(lambda) = (1 - s) / (1 + v S)``, s = simple-kriging weight sum, S = 1' C_oo^+ 1."""
    n = len(simulator._component_ids)
    components = simulator._component_ids
    simple = simulator.condition(OBSERVATIONS, VALUES, mean=MEAN, noise_variance=NOISE)
    s = simple.weights(np.arange(n)).sum(axis=1)
    for v in (1., 30., 1e5):
        posterior = simulator.condition(OBSERVATIONS, VALUES, mean=MEAN, noise_variance=NOISE, unknown_mean_variance=v)
        assert posterior.estimation_method == 'finite_feature_unknown_mean_kriging'
        information = {entry['component']: entry['mean_information'] for entry in posterior.diagnostics}
        S = np.array([information[c] for c in components])
        total = posterior.weights(np.arange(n)).sum(axis=1)
        np.testing.assert_allclose(1 - total, (1 - s) / (1 + v * S), atol=1e-12)
        np.testing.assert_allclose(posterior.diagnostics_for(np.arange(n))['sum_of_weights'], total, atol=1e-12)
        metadata = posterior.moments().metadata
        assert metadata['unknown_mean_variance'] == v and metadata['n_features'] == 96
    assert np.abs(1 - total).max() < 1e-4


def test_slope_and_efficiency_follow_the_frozen_c6_rule(simulator):
    covariance, components = _dense(simulator)
    v = 1e3
    posterior = simulator.condition(OBSERVATIONS, VALUES, mean=MEAN, noise_variance=NOISE, unknown_mean_variance=v)
    blocks = _blocks(components)
    slope, efficiency = posterior.slope_of_regression(blocks), posterior.kriging_efficiency(blocks)
    _, block_variance = posterior.block_moments(blocks)
    data = covariance[np.ix_(OBSERVATIONS, OBSERVATIONS)] + np.diag(NOISE)   # constant feature excluded
    for index, block in enumerate(blocks):
        _, oracle_variance, weights, prior = _ordinary_block_oracle(covariance, components, block,
                                                                    unknown_mean_variance=v)
        c_ob = covariance[np.ix_(OBSERVATIONS, block)].mean(axis=1)
        assert slope[index] == pytest.approx((weights @ c_ob) / (weights @ data @ weights), rel=1e-8)
        assert prior == pytest.approx(covariance[np.ix_(block, block)].mean(), rel=1e-12)
        assert efficiency[index] == pytest.approx((prior - oracle_variance) / prior, rel=1e-8, abs=1e-10)
        assert efficiency[index] == pytest.approx((prior - block_variance[index]) / prior, rel=1e-10)
    assert np.all(np.isfinite(slope)) and not np.allclose(slope, 1.)
    point = posterior.diagnostics_for(np.array([4, 22]))
    np.testing.assert_allclose(point['slope_of_regression'], posterior.slope_of_regression([[4], [22]]), rtol=1e-10)
    np.testing.assert_allclose(point['kriging_efficiency'], posterior.kriging_efficiency([[4], [22]]), rtol=1e-10)
    validate_diagnostics(point, (2,))
    simple = simulator.condition(OBSERVATIONS, VALUES, mean=MEAN, noise_variance=NOISE)
    assert np.isnan(simple.slope_of_regression(blocks)).all()
    assert np.isfinite(simple.kriging_efficiency(blocks)).all()


def test_component_without_observations_keeps_prior_and_zero_weights(simulator):
    components = simulator._component_ids
    v = 4.
    posterior = simulator.condition([0, 7], [1., 3.], mean=MEAN, unknown_mean_variance=v)
    other = np.flatnonzero(components == 1)
    assert np.all(posterior.weights(other) == 0.)
    moments = posterior.moments()
    np.testing.assert_allclose(moments.mean.numpy()[other], MEAN)
    np.testing.assert_allclose(moments.variance.numpy()[other], 3. + v, atol=1e-10)
    diagnostics = posterior.diagnostics_for(other[:3])
    assert np.isnan(diagnostics['slope_of_regression']).all() and np.isnan(diagnostics['negative_weight_fraction']).all()
    np.testing.assert_allclose(diagnostics['kriging_efficiency'], -v / 3., rtol=1e-10)
    np.testing.assert_array_equal(diagnostics['n_samples'], 0)


@pytest.mark.parametrize('v', [4., 1e8])
def test_unknown_mean_draws_match_moments_and_honour_exact_data(simulator, v):
    observations, values = np.array([0, 7, 12, 20]), np.array([1., 4., 2., .5])
    posterior = simulator.condition(observations, values, mean=MEAN, noise_variance=[0., .1, 0., 0.],
                                    unknown_mean_variance=v)
    moments = posterior.moments()
    draws = posterior.simulate(realizations=6000, seed=5, realization_batch_size=1000, point_chunk_size=7)
    samples = draws.values.numpy()
    variance = moments.variance.numpy()
    assert np.all(np.abs(samples.mean(axis=0) - moments.mean.numpy()) < 6 * np.sqrt(variance / len(samples)) + 1e-10)
    assert np.all(np.abs(samples.var(axis=0) - variance) < 6 * variance * np.sqrt(2 / len(samples)) + 1e-10)
    exact = np.array([0, 2, 3])
    np.testing.assert_allclose(samples[:, observations[exact]], np.broadcast_to(values[exact], (len(samples), 3)),
                               atol=1e-9)
    np.testing.assert_allclose(draws.observation_values, samples[:, observations], atol=1e-10)
    batches = list(posterior.iter_simulate(realizations=6, seed=5, realization_batch_size=4, point_chunk_size=3))
    np.testing.assert_allclose(torch.cat([batch.values for batch in batches]), samples[:6], atol=1e-10)


def test_simple_kriging_path_is_unchanged_by_the_switch(simulator):
    simple = simulator.condition(OBSERVATIONS, VALUES, mean=MEAN, noise_variance=NOISE)
    explicit = simulator.condition(OBSERVATIONS, VALUES, mean=MEAN, noise_variance=NOISE, unknown_mean_variance=None)
    unknown = simulator.condition(OBSERVATIONS, VALUES, mean=MEAN, noise_variance=NOISE, unknown_mean_variance=10.)
    assert simple._metadata['conditioning_fingerprint'] == explicit._metadata['conditioning_fingerprint']
    assert simple._metadata['conditioning_fingerprint'] != unknown._metadata['conditioning_fingerprint']
    assert all(block.whitened_ones is None for block in simple._blocks.values())
    a = simple.simulate(realizations=3, seed=2).values
    b = explicit.simulate(realizations=3, seed=2).values
    assert torch.equal(a, b)


@pytest.mark.parametrize('bad', [0., -1., np.inf, np.nan, True, [1.]])
def test_invalid_unknown_mean_variance_and_groups_raise(simulator, bad):
    with pytest.raises(ValueError, match='unknown_mean_variance'):
        simulator.condition([0], [1.], unknown_mean_variance=bad)
    posterior = simulator.condition([0], [1.])
    with pytest.raises(ValueError):
        posterior.block_moments(np.array([0, 1]))
    with pytest.raises(ValueError):
        posterior.block_moments([np.array([], dtype=int)])
    with pytest.raises(ValueError):
        posterior.weights([1000])


def _target_kriging(covariance, coordinates, observations, values, mean, unknown_mean):
    distances = np.linalg.norm(coordinates[:, None] - coordinates[None], axis=-1)
    target = covariance(distances)
    k = len(observations)
    if unknown_mean:
        system = np.block([[target[np.ix_(observations, observations)], np.ones((k, 1))],
                           [np.ones((1, k)), np.zeros((1, 1))]])
        rhs = np.vstack([target[observations], np.ones((1, len(target)))])
        solution = np.linalg.solve(system, rhs)
        weights, lagrange = solution[:k].T, solution[k]
        variance = np.diag(target) - np.einsum('ij,ij->i', weights, target[:, observations]) - lagrange
    else:
        weights = np.linalg.solve(target[np.ix_(observations, observations)], target[:, observations].T).T
        variance = np.diag(target) - np.einsum('ij,ij->i', weights, target[:, observations])
    return mean + weights @ (values - mean), variance


@pytest.mark.parametrize('unknown_mean', [False, True])
def test_finite_feature_error_against_target_covariance(unknown_mean):
    """Error of the finite basis against exact kriging with the target GaussianCovariance, as 2F grows.

    Observations are about one length scale apart so the exact system is well posed;
    errors are averaged over five basis seeds. The measured numbers are quoted in the
    ``ConditionalGaussianField`` docstring.
    """
    embedding = plane_embedding(split_at=None)
    covariance = GaussianCovariance(2., 3.)
    observations, values, mean = np.array([0, 4, 14, 22, 29]), np.array([1., 4., 2., 3., .5]), 2.
    expected_mean, expected_variance = _target_kriging(covariance, np.asarray(embedding.coordinates, float),
                                                       observations, values, mean, unknown_mean)
    errors = []
    for frequencies in (16, 64, 256, 1024):
        mean_error, variance_error = [], []
        for basis_seed in range(5):
            simulator = GaussianFieldSimulator(embedding, covariance, n_frequencies=frequencies, dtype='float64',
                                               basis_seed=basis_seed)
            posterior = simulator.condition(observations, values, mean=mean,
                                            unknown_mean_variance=1e8 if unknown_mean else None)
            moments = posterior.moments()
            mean_error.append(np.abs(moments.mean.numpy() - expected_mean).mean())
            variance_error.append(np.abs(moments.variance.numpy() - expected_variance).mean() / covariance.variance)
        errors.append((2 * frequencies, np.mean(mean_error), np.mean(variance_error)))
    print('\n2F, mean abs error of posterior mean, of posterior variance / prior variance:', errors)
    errors = np.array(errors)
    assert errors[-1, 1] < errors[0, 1] / 4 and errors[-1, 2] < errors[0, 2] / 4
    assert np.all(np.diff(errors[:, 1]) < 0)
    assert errors[-1, 1] < .1 and errors[-1, 2] < .05


def test_dense_basis_matches_gstools_simple_kriging():
    gs = pytest.importorskip('gstools')
    embedding = plane_embedding(split_at=None)
    covariance = GaussianCovariance(2., 3.)
    coordinates = np.asarray(embedding.coordinates, float)
    observations, values, mean = np.array([0, 4, 14, 22, 29]), np.array([1., 4., 2., 3., .5]), 2.
    # GSTools Gaussian: cor(h) = exp(-pi/4 (h/len_scale)^2), so len_scale = length_scale * sqrt(pi / 2)
    model = gs.Gaussian(dim=coordinates.shape[1], var=covariance.variance,
                        len_scale=covariance.length_scale * np.sqrt(np.pi / 2))
    krige = gs.krige.Simple(model, cond_pos=coordinates[observations].T, cond_val=values, mean=mean)
    reference_mean, reference_variance = krige(coordinates.T, mesh_type='unstructured')
    simulator = GaussianFieldSimulator(embedding, covariance, n_frequencies=4096, dtype='float64', basis_seed=0)
    moments = simulator.condition(observations, values, mean=mean).moments()
    # documented tolerance for 2F = 8192 on this case (Monte Carlo basis error, not a solver error)
    assert np.abs(moments.mean.numpy() - reference_mean).max() < .15
    assert np.abs(moments.variance.numpy() - reference_variance).max() / covariance.variance < .05
