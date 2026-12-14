"""Multivariate property fields, derived variables and sample correlations (C7).

Offline: direct-construction fields and block models, the cached dipping model with
``tiny_drillholes`` for the GSTools path, and a tiny voxel embedding for the engine path.
"""
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gempy_plugins.property_estimation.block_model import BlockModel
from gempy_plugins.property_estimation.kriging import PropertyField
from gempy_plugins.property_estimation.multivariate import (
    NO_CROSS_CORRELATION, PropertyFieldSet, aggregate_derived, alumina_modulus, condition_gaussian_set,
    correlation_report, lime_saturation_factor, run_kriging_set, silica_modulus,
)
from gempy_plugins.wip.resource_reporting.contracts import REPORT_ITEM_IDS, EvidenceItem
from gempy_plugins.wip.resource_reporting.tests.verify_helper import (
    plane_embedding, small_geological_model, tiny_drillholes,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
MULTIVARIATE_ID = REPORT_ITEM_IDS['multivariate'][0]


def _field(values, keys=((1, 0),), name=None):
    values = np.asarray(values, dtype=float)
    return PropertyField(values, np.full(values.shape, np.nan), list(keys), name=name)


def _oxide_set():
    """Four cells (shape (4, 1, 1)) of cement raw-material oxide grades in %."""
    shape = (4, 1, 1)
    oxides = dict(cao=[44., 40., 50., 30.], sio2=[12., 16., 6., 25.], al2o3=[3., 4., 2., 6.], fe2o3=[1.5, 2., 1., 3.])
    fields = {name: _field(np.reshape(v, shape)) for name, v in oxides.items()}
    return PropertyFieldSet(fields, units={name: '%' for name in oxides}), oxides


def _row_block_model(n, density):
    """n cells along x, 1 m3 each, all in domain (1, 0)."""
    centers = np.column_stack([np.arange(n) + .5, np.full(n, .5), np.full(n, .5)])
    model = BlockModel(extent=(0, n, 0, 1, 0, 1), resolution=(n, 1, 1), cell_centers=centers, cell_volume=1.,
                       lith=np.ones(n, dtype=int), fault=np.zeros(n, dtype=int),
                       volume_fraction={(1, 0): np.ones(n)})
    if density is not None:
        model.set_density(np.asarray(density, dtype=float), basis='dry')
    return model


# ---------------------------------------------------------------------------
# PropertyFieldSet validation
# ---------------------------------------------------------------------------

def test_set_is_a_read_only_mapping_with_units_and_a_common_grid():
    original = _field(np.ones((2, 3, 1)))
    field_set = PropertyFieldSet({'cu': original, 'au': _field(np.zeros((2, 3, 1)), name='au')},
                                 units={'cu': '%', 'au': 'g/t'})
    assert list(field_set) == ['cu', 'au'] and len(field_set) == 2
    assert field_set.shape == (2, 3, 1) and field_set.n_cells == 6
    assert field_set.units == {'cu': '%', 'au': 'g/t'}
    assert field_set['cu'].name == 'cu' and original.name is None      # named on a copy
    assert field_set.flat('cu').shape == (6,)
    assert field_set.is_additive('cu')
    with pytest.raises(TypeError):
        field_set['zn'] = original                                     # Mapping, no item assignment


@pytest.mark.parametrize('fields, units, match', [
    ({}, {}, 'non-empty'),
    ({'cu': _field(np.ones(3))}, {}, 'missing'),
    ({'cu': _field(np.ones(3))}, {'cu': '%', 'au': 'g/t'}, 'unexpected'),
    ({'cu': _field(np.ones(3))}, {'cu': ' '}, 'unit'),
    ({'cu': _field(np.ones(3)), 'au': _field(np.ones(4))}, {'cu': '%', 'au': 'g/t'}, 'share the grid'),
    ({'cu': PropertyField(np.ones(3), np.ones(2), [])}, {'cu': '%'}, 'variance'),
    ({'cu:x': _field(np.ones(3))}, {'cu:x': '%'}, "without ':'"),
    ({'cu': _field(np.ones(3), name='zn')}, {'cu': '%'}, 'named'),
])
def test_set_validation_errors(fields, units, match):
    with pytest.raises(ValueError, match=match):
        PropertyFieldSet(fields, units=units)


def test_set_rejects_wrong_types_duplicates_and_unknown_non_additive():
    with pytest.raises(TypeError, match='PropertyField'):
        PropertyFieldSet({'cu': np.ones(3)}, units={'cu': '%'})
    with pytest.raises(ValueError, match='non_additive'):
        PropertyFieldSet({'cu': _field(np.ones(3))}, units={'cu': '%'}, non_additive=['au'])
    field_set = PropertyFieldSet({'cu': _field(np.ones(3))}, units={'cu': '%'})
    with pytest.raises(ValueError, match='already'):
        field_set.add('cu', _field(np.ones(3)), unit='%')
    with pytest.raises(ValueError, match='share the grid'):
        field_set.add('au', _field(np.ones(5)), unit='g/t')
    field_set.add('au', _field(np.ones(3)), unit='g/t')
    assert list(field_set) == ['cu', 'au']


# ---------------------------------------------------------------------------
# derive
# ---------------------------------------------------------------------------

def test_derive_lsf_per_cell_from_additive_components():
    field_set, ox = _oxide_set()
    lsf = field_set.derive('lsf', lime_saturation_factor, ['cao', 'sio2', 'al2o3', 'fe2o3'], additive=False,
                           unit='%', description='100 CaO / (2.8 SiO2 + 1.18 Al2O3 + 0.65 Fe2O3)')
    # cell 0 by hand: 100 * 44 / (33.6 + 3.54 + 0.975) = 4400 / 38.115
    assert lsf.values.ravel()[0] == pytest.approx(4400. / 38.115)
    expected = [100 * c / (2.8 * s + 1.18 * a + .65 * f)
                for c, s, a, f in zip(ox['cao'], ox['sio2'], ox['al2o3'], ox['fe2o3'])]
    np.testing.assert_allclose(lsf.values.ravel(), expected)
    assert np.isnan(lsf.variance).all() and lsf.name == 'lsf' and lsf.domain_keys == [(1, 0)]
    assert field_set['lsf'] is lsf and field_set.units['lsf'] == '%'
    definition = field_set.derived['lsf']
    assert definition.inputs == ('cao', 'sio2', 'al2o3', 'fe2o3') and definition.additive is False
    assert definition.function == 'lime_saturation_factor' and definition.input_units == ('%',) * 4
    assert not field_set.is_additive('lsf')

    sm = field_set.derive('sm', silica_modulus, ['sio2', 'al2o3', 'fe2o3'], additive=False, unit='-')
    am = field_set.derive('am', alumina_modulus, ['al2o3', 'fe2o3'], additive=False, unit='-')
    np.testing.assert_allclose(sm.values.ravel(), [12 / 4.5, 16 / 6, 6 / 3, 25 / 9])
    np.testing.assert_allclose(am.values.ravel(), 2.)


def test_derive_requires_an_explicit_additive_flag_and_checks_it():
    field_set, _ = _oxide_set()
    with pytest.raises(TypeError):
        field_set.derive('r', np.divide, ['cao', 'sio2'], unit='-')                  # additive is required
    with pytest.raises(TypeError, match='True or False'):
        field_set.derive('r', np.divide, ['cao', 'sio2'], additive=1, unit='-')
    with pytest.raises(ValueError, match='not affine'):
        field_set.derive('r', np.divide, ['cao', 'sio2'], additive=True, unit='-')   # a ratio is not additive
    assert 'r' not in field_set
    total = field_set.derive('iron_alumina', lambda a, f: a + f, ['al2o3', 'fe2o3'], additive=True, unit='%')
    np.testing.assert_allclose(total.values.ravel(), [4.5, 6., 3., 9.])
    assert field_set.is_additive('iron_alumina')
    # an additive derived variable may feed another derivation, a ratio may not
    field_set.derive('sm2', lambda s, t: s / t, ['sio2', 'iron_alumina'], additive=False, unit='-')
    with pytest.raises(ValueError, match='not additive'):
        field_set.derive('bad', lambda r: 2 * r, ['sm2'], additive=False, unit='-')


def test_derive_input_checks_nan_and_undefined_cells():
    shape = (3, 1, 1)
    field_set = PropertyFieldSet(
        {'a': _field(np.reshape([1., np.nan, 2.], shape), keys=[(1, 0), (2, 0)]),
         'b': _field(np.reshape([2., 1., 0.], shape), keys=[(2, 0)]),
         'ratio_in': _field(np.ones(shape))},
        units={'a': '%', 'b': '%', 'ratio_in': '-'}, non_additive=['ratio_in'])
    with pytest.raises(KeyError, match='zz'):
        field_set.derive('r', np.divide, ['a', 'zz'], additive=False, unit='-')
    with pytest.raises(ValueError, match='not additive'):
        field_set.derive('r', np.divide, ['a', 'ratio_in'], additive=False, unit='-')
    with pytest.raises(ValueError, match='distinct'):
        field_set.derive('r', np.divide, ['a', 'a'], additive=False, unit='-')
    with pytest.raises(ValueError, match='grid shape'):
        field_set.derive('r', lambda a, b: np.sum(a / b), ['a', 'b'], additive=False, unit='-')
    ratio = field_set.derive('r', np.divide, ['a', 'b'], additive=False, unit='-')
    np.testing.assert_allclose(ratio.values.ravel(), [.5, np.nan, np.nan])   # NaN input; zero denominator
    assert field_set.derived['r'].n_cells_undefined == 1
    assert ratio.domain_keys == [(2, 0)]                                       # keys shared by every input


def test_to_block_model_records_non_additive_base_variables():
    shape = (3, 1, 1)
    field_set = PropertyFieldSet({'a': _field(np.reshape([1., 2., 3.], shape)),
                                  'ratio_in': _field(np.ones(shape))},
                                 units={'a': '%', 'ratio_in': '-'}, non_additive=['ratio_in'])
    model = _row_block_model(3, density=[1., 1., 1.])
    model.metadata['non_additive_variables'] = ['older']
    field_set.to_block_model(model)
    assert model.metadata['non_additive_variables'] == ['older', 'ratio_in']
    assert model.metadata['derived_variables'] == {}


# ---------------------------------------------------------------------------
# aggregate_derived: ratio of aggregates, never the aggregate of ratios
# ---------------------------------------------------------------------------

def test_ratio_of_aggregates_differs_from_aggregate_of_ratios_and_is_used():
    # Two cells of 1 m3 with densities 2 and 1 t/m3 -> 2 t and 1 t.
    field_set = PropertyFieldSet({'a': _field(np.reshape([1., 1.], (2, 1, 1))),
                                  'b': _field(np.reshape([1., 3.], (2, 1, 1)))}, units={'a': '%', 'b': '%'})
    field_set.derive('ratio', np.divide, ['a', 'b'], additive=False, unit='-')
    model = _row_block_model(2, density=[2., 1.])
    result = aggregate_derived(field_set, model, np.ones(2, dtype=bool))
    # aggregated components: a = (2*1 + 1*1)/3 = 1, b = (2*1 + 1*3)/3 = 5/3 -> ratio 3/5
    assert result.tonnes == pytest.approx(3.) and result.volume == pytest.approx(2.)
    assert result.components == pytest.approx({'a': 1., 'b': 5. / 3.})
    assert result.values['ratio'] == pytest.approx(.6)
    # averaging per-cell ratios (1 and 1/3) by tonnes gives (2*1 + 1/3)/3 = 7/9: different, kept only for comparison
    assert result.mean_of_cell_values['ratio'] == pytest.approx(7. / 9.)
    assert abs(result.values['ratio'] - result.mean_of_cell_values['ratio']) > .1
    assert result.density_basis == 'dry' and result.units == {'a': '%', 'b': '%', 'ratio': '-'}
    assert model.fields == {}                                                   # block model untouched

    (item,) = result.to_evidence()
    assert isinstance(item, EvidenceItem) and item.item_id == MULTIVARIATE_ID == 'T1-4.2(iii)'
    assert item.payload['values'] == {'ratio': pytest.approx(.6)}
    assert item.payload['definitions']['ratio']['aggregation'].startswith('recomputed')


def test_lsf_aggregate_from_tonnage_weighted_oxides():
    field_set, ox = _oxide_set()
    field_set.derive('lsf', lime_saturation_factor, ['cao', 'sio2', 'al2o3', 'fe2o3'], additive=False, unit='%')
    field_set.derive('sum_af', lambda a, f: a + f, ['al2o3', 'fe2o3'], additive=True, unit='%')
    density = np.array([2.6, 2.4, 2.7, 2.2])
    model = _row_block_model(4, density=density)
    mask = np.array([True, True, True, False])
    result = aggregate_derived(field_set, model, mask)
    t = density[:3]
    agg = {k: float(np.sum(t * np.asarray(v[:3])) / t.sum()) for k, v in ox.items()}
    assert result.components == pytest.approx(agg)
    assert result.values['lsf'] == pytest.approx(lime_saturation_factor(agg['cao'], agg['sio2'], agg['al2o3'],
                                                                        agg['fe2o3']))
    cell_lsf = field_set.flat('lsf')[:3]
    assert result.mean_of_cell_values['lsf'] == pytest.approx(np.sum(t * cell_lsf) / t.sum())
    assert result.values['lsf'] != pytest.approx(result.mean_of_cell_values['lsf'], rel=1e-6)
    # an additive derived quantity aggregates the same either way
    assert result.values['sum_af'] == pytest.approx(result.mean_of_cell_values['sum_af'])
    only = aggregate_derived(field_set, model, mask, 'lsf')
    assert list(only.values) == ['lsf']


def test_aggregate_common_support_density_and_argument_checks():
    shape = (3, 1, 1)
    field_set = PropertyFieldSet({'a': _field(np.reshape([1., 2., 4.], shape)),
                                  'b': _field(np.reshape([2., np.nan, 4.], shape))}, units={'a': '%', 'b': '%'})
    field_set.derive('r', np.divide, ['a', 'b'], additive=False, unit='-')
    model = _row_block_model(3, density=None)
    with pytest.raises(ValueError, match='density'):
        aggregate_derived(field_set, model, np.ones(3, dtype=bool))
    result = aggregate_derived(field_set, model, np.ones(3, dtype=bool), density=2., density_basis='wet')
    # cell 1 lacks b: excluded from every component, its tonnes recorded
    assert result.components == pytest.approx({'a': 2.5, 'b': 3.})
    assert result.values['r'] == pytest.approx(2.5 / 3.)
    assert result.tonnes == pytest.approx(4.) and result.metadata['tonnes_missing_inputs'] == pytest.approx(2.)
    with pytest.raises(KeyError, match='derived'):
        aggregate_derived(field_set, model, np.ones(3, dtype=bool), ['a'], density=2., density_basis='wet')
    with pytest.raises(ValueError, match='boolean'):
        aggregate_derived(field_set, model, np.ones(3), density=2., density_basis='wet')
    with pytest.raises(ValueError, match='cells'):
        aggregate_derived(field_set, _row_block_model(4, density=[1.] * 4), np.ones(4, dtype=bool))
    plain = PropertyFieldSet({'a': _field(np.ones(shape))}, units={'a': '%'})
    with pytest.raises(ValueError, match='no derived'):
        aggregate_derived(plain, model, np.ones(3, dtype=bool), density=2., density_basis='wet')


# ---------------------------------------------------------------------------
# correlation_report
# ---------------------------------------------------------------------------

def test_correlation_numbers_are_hand_checked():
    samples = dict(x=[1., 2., 3., 4.], y=[2., 4., 5., 9.], z=[1., np.nan, 0., 2.])
    report = correlation_report(samples, units={'x': '%', 'y': 'g/t'},
                                assumed_relations={'estimation': 'independent kriging'})
    # dx = [-1.5, -.5, .5, 1.5], dy = [-3, -1, 0, 4]: r = 11 / sqrt(5 * 26)
    assert report.pair('x', 'y')['pearson'] == pytest.approx(11. / np.sqrt(130.))
    assert report.pair('x', 'y')['spearman'] == pytest.approx(1.)
    assert report.pair('x', 'y')['n_pairs'] == 4
    # x-z on the pairs (1, 1), (3, 0), (4, 2): dx = [-1.67, .33, 1.33], dz = [0, -1, 1] -> r = 1 / sqrt(4.667 * 2)
    assert report.pair('x', 'z')['n_pairs'] == 3
    assert report.pair('x', 'z')['pearson'] == pytest.approx(1. / np.sqrt(14. / 3. * 2.))
    assert report.pair('x', 'z')['spearman'] == pytest.approx(.5)       # ranks (1, 2, 3) vs (2, 1, 3)
    np.testing.assert_allclose(np.diag(report.pearson), 1.)
    np.testing.assert_allclose(report.pearson, report.pearson.T)
    assert report.n == {'x': 4, 'y': 4, 'z': 3}
    assert report.mean['y'] == pytest.approx(5.) and report.std['x'] == pytest.approx(np.sqrt(1.25))
    assert report.units == {'x': '%', 'y': 'g/t', 'z': None}
    assert [(p['a'], p['b']) for p in report.pairs()] == [('x', 'y'), ('x', 'z'), ('y', 'z')]

    (item,) = report.to_evidence()
    assert item.item_id == MULTIVARIATE_ID and item.kind == 'diagnostic'
    assert item.payload['assumed_relations'] == {'estimation': 'independent kriging'}
    assert item.to_dict()['payload']['pairs'][0]['pearson'] == pytest.approx(11. / np.sqrt(130.))


def test_weighted_correlation_and_ties():
    samples = dict(x=[1., 2., 3., 4.], y=[2., 4., 5., 9.])
    # zero weight drops the last sample: x = [1, 2, 3], y = [2, 4, 5] -> r = 3 / sqrt(2 * 42 / 9)
    report = correlation_report(samples, weights=[1., 1., 1., 0.])
    assert report.pair('x', 'y')['pearson'] == pytest.approx(3. / np.sqrt(2. * 42. / 9.))
    assert report.pair('x', 'y')['n_pairs'] == 3 and report.metadata['weighting'] == 'user weights'
    # weight 2 equals duplicating the sample
    doubled = correlation_report(dict(x=[1., 2., 3., 4., 4.], y=[2., 4., 5., 9., 9.]))
    weighted = correlation_report(samples, weights=[1., 1., 1., 2.])
    assert weighted.pair('x', 'y')['pearson'] == pytest.approx(doubled.pair('x', 'y')['pearson'])
    # ties use average ranks: ranks x = (1.5, 1.5, 3), y = (1, 2, 3) -> rho = 1.5 / sqrt(1.5 * 2)
    tied = correlation_report(dict(x=[1., 1., 2.], y=[1., 2., 3.]))
    assert tied.pair('x', 'y')['spearman'] == pytest.approx(1.5 / np.sqrt(3.))
    constant = correlation_report(dict(x=[1., 1., 1.], y=[1., 2., 3.]))
    assert np.isnan(constant.pair('x', 'y')['pearson'])


def test_correlation_from_drillhole_like_samples_and_input_errors():
    holes = SimpleNamespace(variables=dict(cu=np.array([1., 2., 3.]), au=np.array([1., 3., 2.])),
                            length=np.array([1., 1., 2.]))
    report = correlation_report(holes, weights='length')
    duplicated = correlation_report(dict(cu=[1., 2., 3., 3.], au=[1., 3., 2., 2.]))
    assert report.pair('cu', 'au')['pearson'] == pytest.approx(duplicated.pair('cu', 'au')['pearson'])
    assert report.metadata['weighting'] == 'length'
    with pytest.raises(ValueError, match='two distinct'):
        correlation_report(dict(cu=[1., 2.]))
    with pytest.raises(ValueError, match='same number'):
        correlation_report(dict(cu=[1., 2.], au=[1., 2., 3.]))
    with pytest.raises(ValueError, match='length'):
        correlation_report(dict(cu=[1., 2.], au=[1., 2.]), weights='length')
    with pytest.raises(ValueError, match='non-negative'):
        correlation_report(dict(cu=[1., 2.], au=[1., 2.]), weights=[1., -1.])
    with pytest.raises(KeyError):
        correlation_report(dict(cu=[1., 2.], au=[1., 2.]), names=['cu', 'zn'])


# ---------------------------------------------------------------------------
# estimation paths
# ---------------------------------------------------------------------------

@pytest.fixture(scope='module')
def kriging_setup():
    pytest.importorskip('gstools')
    from gempy_plugins.property_estimation.conditioning_data import ConditioningData
    from gempy_plugins.property_estimation.domains import compute_domains
    geo_model = small_geological_model('dipping', (6, 4, 5))
    lith, fault, _ = compute_domains(geo_model)
    table = tiny_drillholes(0)
    xyz = table['xyz_mid']
    data = {}
    for name in ('grade', 'density'):
        samples = ConditioningData(xyz[:, 0], xyz[:, 1], xyz[:, 2], table[name], hole_id=table['hole_id'],
                                   name=name)
        samples.assign_domains(geo_model, lith, fault)
        data[name] = samples
    return geo_model, data, table


def _configs():
    import gstools as gs
    from gempy_plugins.property_estimation.kriging import KrigingDomainConfig
    return {'grade': {(1, 0): KrigingDomainConfig(model=gs.Gaussian(dim=3, var=1., len_scale=60.))},
            'density': {(1, 0): KrigingDomainConfig(model=gs.Exponential(dim=3, var=.01, len_scale=40.))}}


def test_run_kriging_set_equals_independent_run_kriging(kriging_setup):
    from gempy_plugins.property_estimation.kriging import run_kriging
    geo_model, data, table = kriging_setup
    configs = _configs()
    field_set = run_kriging_set(geo_model, data, configs, units={'grade': 'g/t', 'density': 't/m3'})
    assert list(field_set) == ['grade', 'density']
    assert field_set.shape == tuple(geo_model.grid.regular_grid.resolution)
    for name in field_set:
        direct = run_kriging(geo_model, data[name], configs[name])
        np.testing.assert_array_equal(field_set[name].values, direct.values)
        np.testing.assert_array_equal(field_set[name].variance, direct.variance)
        assert field_set[name].name == name
    estimation = field_set.metadata['estimation']
    assert estimation['cross_correlation'] == NO_CROSS_CORRELATION and 'no co-kriging' in NO_CROSS_CORRELATION
    assert estimation['isotopic'] is True and estimation['n_samples'] == {'grade': 40, 'density': 40}
    assert estimation['krige_class']['grade'] == {'1,0': 'Ordinary (run_kriging default)'}

    (item,) = field_set.to_evidence()
    assert item.item_id == MULTIVARIATE_ID and item.payload['estimation'] == NO_CROSS_CORRELATION

    # the observed correlation is recorded next to the one left in the independent estimates
    report = correlation_report(dict(grade=table['grade'], density=table['density']), field_set=field_set)
    assert report.assumed_relations['estimation'] == NO_CROSS_CORRELATION
    assert np.isfinite(report.pair('grade', 'density')['estimate_pearson'])
    assert report.units == {'grade': 'g/t', 'density': 't/m3'}

    # into a block model, with units and the derived definitions
    field_set.derive('grade_x_density', np.multiply, ['grade', 'density'], additive=False, unit='g/t * t/m3')
    model = BlockModel.from_geo_model(geo_model)
    field_set.to_block_model(model)
    np.testing.assert_array_equal(model.fields['grade'], field_set.flat('grade'))
    assert model.metadata['units']['density'] == 't/m3'
    assert 'grade:n_samples' in model.fields
    assert model.metadata['derived_variables']['grade_x_density']['additive'] is False


def test_run_kriging_set_validation(kriging_setup):
    geo_model, data, _ = kriging_setup
    configs = _configs()
    units = {'grade': 'g/t', 'density': 't/m3'}
    with pytest.raises(ValueError, match='own'):
        run_kriging_set(geo_model, data, {'grade': {}, 'density': configs['density']}, units=units)
    with pytest.raises(ValueError, match='domain_configs'):
        shared = configs['grade']                                    # one shared {domain: config} dict
        run_kriging_set(geo_model, data, shared, units=units)
    with pytest.raises(ValueError, match='units'):
        run_kriging_set(geo_model, data, configs, units={'grade': 'g/t'})
    from gempy_plugins.property_estimation.conditioning_data import ConditioningData
    renamed = ConditioningData(data['grade'].x, data['grade'].y, data['grade'].z, data['grade'].values, name='cu')
    with pytest.raises(ValueError, match="named 'cu'"):
        run_kriging_set(geo_model, {'grade': renamed, 'density': data['density']}, configs, units=units)
    with pytest.raises(ValueError, match='non-empty'):
        run_kriging_set(geo_model, {}, {}, units={})


def test_condition_gaussian_set_conditions_each_variable_independently():
    pytest.importorskip('torch')
    from gempy_plugins.property_estimation.gaussian_fields import GaussianCovariance, GaussianFieldSimulator
    embedding = plane_embedding((6, 5, 1), split_at=None)
    simulators = {'cao': GaussianFieldSimulator(embedding, GaussianCovariance(2., 4.), n_frequencies=64,
                                                dtype='float64', basis_seed=1),
                  'sio2': GaussianFieldSimulator(embedding, GaussianCovariance(3., 1.), n_frequencies=64,
                                                 dtype='float64', basis_seed=2)}
    data = {'cao': (np.array([0, 7, 20]), np.array([44., 40., 48.])),
            'sio2': (np.array([3, 12]), np.array([12., 15.]))}
    kwargs = {'cao': dict(mean=45.), 'sio2': dict(mean=13., unknown_mean_variance=100.)}
    field_set = condition_gaussian_set(simulators, data, condition_kwargs=kwargs, units={'cao': '%', 'sio2': '%'})
    for name in data:
        moments = simulators[name].condition(*data[name], **kwargs[name]).moments()
        mean, variance = moments.to_grids()
        np.testing.assert_allclose(field_set[name].values, mean)
        np.testing.assert_allclose(field_set[name].variance, variance)
    assert field_set['cao'].diagnostics['estimation_method'] == 'finite_feature_simple_kriging'
    assert field_set['sio2'].diagnostics['estimation_method'] == 'finite_feature_unknown_mean_kriging'
    assert field_set['cao'].diagnostics['support'] == 'point'
    assert field_set.metadata['estimation']['cross_correlation'] == NO_CROSS_CORRELATION
    assert field_set.metadata['estimation']['n_samples'] == {'cao': 3, 'sio2': 2}
    flat = field_set.flat('cao')
    np.testing.assert_allclose(flat[[0, 7, 20]], [44., 40., 48.], atol=1e-6)    # exact data honoured

    with pytest.raises(ValueError, match="'mean'"):
        condition_gaussian_set(simulators, data, condition_kwargs={'cao': {}, 'sio2': dict(mean=13.)},
                               units={'cao': '%', 'sio2': '%'})
    with pytest.raises(ValueError, match='simulators'):
        condition_gaussian_set({'cao': simulators['cao']}, data, condition_kwargs=kwargs,
                               units={'cao': '%', 'sio2': '%'})
    shared = condition_gaussian_set(simulators['cao'], {'cao': data['cao']}, condition_kwargs={'cao': kwargs['cao']},
                                    units={'cao': '%'})
    np.testing.assert_allclose(shared['cao'].values, field_set['cao'].values)


def test_multivariate_imports_without_optional_dependencies():
    code = ("import sys\n"
            "import gempy_plugins.property_estimation.multivariate\n"
            "print(sorted(m for m in ('pandas', 'pyvista', 'matplotlib', 'gstools', 'approvaltests', "
            "'gempy_probability', 'mmgpy') if m in sys.modules))\n")
    result = subprocess.run([sys.executable, '-c', code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-3000:]
    assert result.stdout.strip().splitlines()[-1] == '[]'
