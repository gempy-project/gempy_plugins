"""E1: synthetic truth (evaluation/synthetic_truth.py)."""
import numpy as np
import pytest

from gempy_plugins.wip.resource_reporting.evaluation.synthetic_truth import (
    PRACTICAL_RANGE_FACTOR, SyntheticTruth, make_quality_truth, make_synthetic_truth)
from .verify_helper import verify_array

RESOLUTION = (20, 8, 20)
LOG_MEAN = {(3, 0): 0., (3, 1): .5}       # 'lower' is lith 3, split by the fault into blocks 0 and 1


def _faulted(seed=3, **overrides):
    kwargs = dict(seed=seed, range_m=40., log_mean=LOG_MEAN, log_std=.6, density_mean=2.7, density_std=.08,
                  density_correlation=.6, mineralised_unit='lower', anisotropy=(1., .3),
                  grade_unit='%', density_basis='dry')
    kwargs.update(overrides)
    return make_synthetic_truth('faulted', RESOLUTION, **kwargs)


QUALITY = dict(CaO=dict(distribution='normal', mean=50., std=2., unit='%'),
               MgO=dict(distribution='lognormal', mean=0., std=.5, unit='%'),
               SiO2=dict(distribution='lognormal', mean=1., std=.4, unit='%'))
QUALITY_CORRELATION = [[1., -.6, -.7], [-.6, 1., .3], [-.7, .3, 1.]]


def _quality(seed=1):
    return make_quality_truth('dipping', (10, 4, 10), seed=seed, range_m=50., variables=QUALITY,
                              correlation=QUALITY_CORRELATION, density_mean=2.6, density_std=.05,
                              density_correlation={'CaO': .5}, mineralised_unit='lower', density_basis='dry')


@pytest.fixture(scope='module')
def faulted_truth():
    return _faulted()


@pytest.fixture(scope='module')
def quality_truth():
    return _quality()


def _domain_mask(truth, key):
    return (truth.block_model.lith == key[0]) & (truth.block_model.fault == key[1])


def test_truth_is_deterministic_by_seed(faulted_truth, quality_truth):
    again = _faulted()
    np.testing.assert_array_equal(again.grade, faulted_truth.grade)
    np.testing.assert_array_equal(again.density, faulted_truth.density)
    other = _faulted(seed=4)
    inside = ~np.isnan(faulted_truth.grade)
    assert not np.allclose(other.grade[inside], faulted_truth.grade[inside])
    quality = _quality()
    for name in QUALITY:
        np.testing.assert_array_equal(quality.variables[name], quality_truth.variables[name])


def test_block_model_is_built_directly_from_the_grid(faulted_truth):
    truth, model = faulted_truth, faulted_truth.block_model
    raw = truth.geo_model.solutions.raw_arrays
    np.testing.assert_array_equal(model.cell_centers, truth.geo_model.grid.regular_grid.values)
    np.testing.assert_array_equal(model.lith, raw.lith_block)
    np.testing.assert_array_equal(model.fault, raw.fault_block)
    assert model.resolution == RESOLUTION and model.cell_volume == pytest.approx(5. * 5. * 5.)
    np.testing.assert_allclose(model.domain_volume_fraction(), 1.)
    assert set(model.volume_fraction) == {(2, 0), (2, 1), (3, 0), (3, 1), (4, 0), (4, 1)}
    assert truth.mineralised_domain == ((3, 0), (3, 1))
    assert model.metadata['construction'] == 'direct' and model.density_basis == 'dry'
    np.testing.assert_array_equal(model.fields['grade'], truth.grade)
    np.testing.assert_array_equal(model.density, truth.density)
    assert truth.units == {'grade': '%', 'density': 't/m3'}


def test_grade_lives_only_in_the_mineralised_domain(faulted_truth):
    inside = faulted_truth.block_model.domain_volume_fraction(faulted_truth.mineralised_domain) > 0
    assert np.all(np.isfinite(faulted_truth.grade[inside])) and np.all(faulted_truth.grade[inside] > 0)
    assert np.all(np.isnan(faulted_truth.grade[~inside]))
    assert np.all(np.isfinite(faulted_truth.density)) and np.all(faulted_truth.density > 0)


def test_domain_means_and_log_std_enter_exactly(faulted_truth):
    """Same seed: log grade minus the domain mean, divided by log_std, is the same normal score."""
    shifted = _faulted(log_mean={(3, 0): 1., (3, 1): -2.}, log_std=1.2)
    for key, mean in LOG_MEAN.items():
        mask = _domain_mask(faulted_truth, key)
        score = (np.log(faulted_truth.grade[mask]) - mean) / .6
        new_mean = {(3, 0): 1., (3, 1): -2.}[key]
        np.testing.assert_allclose((np.log(shifted.grade[mask]) - new_mean) / 1.2, score, atol=1e-12)
    single = _faulted(log_mean=.25)
    assert single.metadata['variables']['grade']['mean'] == {'3,0': .25, '3,1': .25}


def test_density_correlation_of_one_makes_density_affine_in_log_grade():
    truth = _faulted(density_correlation=1.)
    for key, mean in LOG_MEAN.items():
        mask = _domain_mask(truth, key)
        score = (np.log(truth.grade[mask]) - mean) / .6
        np.testing.assert_allclose(truth.density[mask], 2.7 + .08 * score, atol=1e-12)


def test_cell_lookup_matches_cell_centres(faulted_truth):
    centres = faulted_truth.block_model.cell_centers
    np.testing.assert_array_equal(faulted_truth.cell_index(centres), np.arange(len(centres)))
    np.testing.assert_array_equal(faulted_truth.grade_at(centres), faulted_truth.grade)
    np.testing.assert_array_equal(faulted_truth.values_at(centres, 'density'), faulted_truth.density)
    corners = np.array([[0., 0., 0.], [100., 40., 100.], [100.1, 20., 50.], [-1., 20., 50.]])
    np.testing.assert_array_equal(faulted_truth.cell_index(corners), [0, len(centres) - 1, -1, -1])
    assert np.isnan(faulted_truth.grade_at(corners[2:])).all()
    with pytest.raises(KeyError):
        faulted_truth.values_at(centres[:1], 'gold')


def test_covariance_record(faulted_truth):
    cov = faulted_truth.covariance
    assert cov['model'] == 'gaussian' and cov['nugget'] == 0. and cov['sill'] == 1.
    np.testing.assert_allclose(cov['practical_range'], [40., 40., 12.])
    np.testing.assert_allclose(cov['length_scale'], np.array([40., 40., 12.]) / PRACTICAL_RANGE_FACTOR)
    assert cov['log_sill'] == pytest.approx(.36) and cov['n_frequencies'] > 0
    # practical range: correlation 0.05 at h = range_m
    assert np.exp(-.5 * PRACTICAL_RANGE_FACTOR ** 2) == pytest.approx(.05)


def _lag_one_correlation(values, axis):
    head, tail = np.moveaxis(values, axis, 0)[:-1].ravel(), np.moveaxis(values, axis, 0)[1:].ravel()
    both = np.isfinite(head) & np.isfinite(tail)
    return np.corrcoef(head[both], tail[both])[0, 1]


def test_anisotropy_shortens_continuity_along_z(faulted_truth):
    """Ranges 40 m along x and 12 m along z: the one-cell (5 m) correlation is ~0.95 along x, ~0.6 along z."""
    log_grade = np.where(_domain_mask(faulted_truth, (3, 0)), np.log(faulted_truth.grade), np.nan)
    volume = faulted_truth.block_model.reshape(log_grade)
    along_x, along_z = _lag_one_correlation(volume, 0), _lag_one_correlation(volume, 2)
    assert along_x > .85 and along_z < .75 and along_x - along_z > .2


def test_quality_truth_multivariate(quality_truth):
    truth = quality_truth
    assert list(truth.variables) == ['CaO', 'MgO', 'SiO2'] and truth.grade_name == 'CaO'
    np.testing.assert_array_equal(truth.grade, truth.variables['CaO'])
    assert set(truth.block_model.fields) == {'CaO', 'MgO', 'SiO2'}
    inside = ~np.isnan(truth.grade)
    for name in ('MgO', 'SiO2'):
        assert np.all(truth.variables[name][inside] > 0)
        np.testing.assert_array_equal(np.isnan(truth.variables[name]), ~inside)
    np.testing.assert_allclose(np.asarray(truth.covariance['correlation'])[:3, :3], QUALITY_CORRELATION)


def test_invalid_inputs_raise():
    with pytest.raises(ValueError, match='cover exactly'):
        _faulted(log_mean={(3, 0): 0.})
    with pytest.raises(ValueError, match='unknown mineralised'):
        _faulted(mineralised_unit='ore')
    with pytest.raises(ValueError, match='positive semidefinite'):
        make_quality_truth('dipping', (6, 4, 5), seed=0, range_m=50., variables=QUALITY,
                           correlation=[[1., .9, -.9], [.9, 1., .9], [-.9, .9, 1.]], density_mean=2.6,
                           density_std=.05, density_correlation={}, mineralised_unit='lower', density_basis='dry')
    with pytest.raises(ValueError, match='unknown variables'):
        make_quality_truth('dipping', (6, 4, 5), seed=0, range_m=50., variables=QUALITY,
                           correlation=QUALITY_CORRELATION, density_mean=2.6, density_std=.05,
                           density_correlation={'Fe2O3': .1}, mineralised_unit='lower', density_basis='dry')


def _summary(values):
    values = values[np.isfinite(values)]
    return [len(values), values.mean(), values.std(), values.min(), values.max()]


def test_truth_statistics_approval(faulted_truth):
    from gempy_plugins.property_estimation.tonnage import cell_tonnes
    truth = faulted_truth
    stats = []
    for key in truth.mineralised_domain:
        mask = _domain_mask(truth, key)
        stats += _summary(np.log(truth.grade[mask])) + _summary(truth.density[mask])
    inside = ~np.isnan(truth.grade)
    stats += _summary(truth.grade) + _summary(truth.density)
    stats.append(np.corrcoef(np.log(truth.grade[inside]), truth.density[inside])[0, 1])
    stats.append(cell_tonnes(truth.block_model, domain=truth.mineralised_domain).sum())
    verify_array(np.array(stats), 'faulted_lower_lognormal')


def test_quality_statistics_approval(quality_truth):
    truth = quality_truth
    inside = ~np.isnan(truth.grade)
    scores = np.vstack([truth.variables['CaO'][inside], np.log(truth.variables['MgO'][inside]),
                        np.log(truth.variables['SiO2'][inside]), truth.density[inside]])
    stats = np.concatenate([scores.mean(axis=1), scores.std(axis=1), np.corrcoef(scores)[np.triu_indices(4, 1)]])
    verify_array(stats, 'dipping_lower_quality')


def test_grade_unit_and_density_basis_are_required():
    kwargs = dict(seed=0, range_m=40., log_mean=0., log_std=.5, density_mean=2.7, density_std=.05,
                  density_correlation=0., mineralised_unit='lower')
    with pytest.raises(TypeError, match='grade_unit'):
        make_synthetic_truth('dipping', (6, 4, 5), density_basis='dry', **kwargs)
    with pytest.raises(TypeError, match='density_basis'):
        make_synthetic_truth('dipping', (6, 4, 5), grade_unit='%', **kwargs)
    with pytest.raises(TypeError, match='density_basis'):
        make_quality_truth('dipping', (6, 4, 5), seed=0, range_m=50., variables=QUALITY,
                           correlation=QUALITY_CORRELATION, density_mean=2.6, density_std=.05,
                           density_correlation={}, mineralised_unit='lower')
    truth = make_synthetic_truth('dipping', (6, 4, 5), grade_unit='g/t', density_basis='wet', **kwargs)
    assert truth.units['grade'] == 'g/t' and truth.block_model.density_basis == 'wet'


def test_model_kwargs_may_switch_scalar_gradients_on():
    """``model_kwargs`` overrides the gradients-off default instead of clashing with it, so
    ``truth.geo_model`` can serve geological coordinates (regression: duplicate keyword)."""
    truth = make_synthetic_truth('faulted', (10, 4, 10), seed=0, range_m=40., log_mean=0., log_std=.5,
                                 density_mean=2.7, density_std=.05, density_correlation=0.,
                                 mineralised_unit='lower', grade_unit='%', density_basis='dry',
                                 model_kwargs={'compute_gradients': True})
    assert truth.geo_model.interpolation_options.evaluation_options.compute_scalar_gradient
    default = make_synthetic_truth('faulted', (10, 4, 10), seed=0, range_m=40., log_mean=0., log_std=.5,
                                   density_mean=2.7, density_std=.05, density_correlation=0.,
                                   mineralised_unit='lower', grade_unit='%', density_basis='dry')
    assert not default.geo_model.interpolation_options.evaluation_options.compute_scalar_gradient
    np.testing.assert_array_equal(truth.block_model.lith, default.block_model.lith)
    np.testing.assert_array_equal(truth.grade, default.grade, strict=False)
