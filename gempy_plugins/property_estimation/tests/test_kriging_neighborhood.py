"""run_kriging wiring of the A2 neighbourhood extras (Wave 1 integration).

Checks that ``hole_id`` reaches the neighbourhood search, that empty neighbourhoods stay
NaN, and that the C6 counts and the neighbourhood record land in
``PropertyField.diagnostics``. Offline: dipping model and ``tiny_drillholes``.
"""
import numpy as np
import pytest

from gempy_plugins.property_estimation.block_model import BlockModel
from gempy_plugins.property_estimation.conditioning_data import ConditioningData
from gempy_plugins.property_estimation.domains import compute_domains, domain_mask
from gempy_plugins.property_estimation.kriging import KrigingDomainConfig, run_kriging
from gempy_plugins.property_estimation.neighborhood import Neighborhood, local_neighbor_indices
from gempy_plugins.wip.resource_reporting.contracts import validate_diagnostics
from gempy_plugins.wip.resource_reporting.tests.verify_helper import small_geological_model, tiny_drillholes

gs = pytest.importorskip('gstools')


@pytest.fixture(scope='module')
def setup():
    geo_model = small_geological_model('dipping', (6, 4, 5))
    lith, fault, keys = compute_domains(geo_model)
    table = tiny_drillholes(0)
    xyz = table['xyz_mid']
    samples = ConditioningData(xyz[:, 0], xyz[:, 1], xyz[:, 2], table['grade'], hole_id=table['hole_id'])
    samples.assign_domains(geo_model, lith, fault)
    return geo_model, lith, fault, samples


def _model():
    return gs.Gaussian(dim=3, var=1., len_scale=60.)


def test_max_per_hole_reaches_the_search_and_counts_are_recorded(setup):
    geo_model, lith, fault, samples = setup
    key = (1, 0)
    neighborhood = Neighborhood(mode='n_closest', n=6, max_per_hole=2)
    field = run_kriging(geo_model, samples, {key: KrigingDomainConfig(model=_model(), neighborhood=neighborhood)})

    mask = domain_mask(lith, fault, key)
    validate_diagnostics(field.diagnostics, field.values.shape, allow_extra=True)
    assert np.isfinite(field.values[mask]).all() and np.isnan(field.values[~mask]).all()
    n_samples, n_holes = field.diagnostics['n_samples'], field.diagnostics['n_holes']
    assert np.isnan(n_samples[~mask]).all() and np.isnan(n_holes[~mask]).all()

    # oracle: the same search called directly on the domain subset
    subset = samples.for_domain(key)
    query = geo_model.grid.regular_grid.values[mask.ravel()]
    idx = local_neighbor_indices(query, subset.xyz, neighborhood, _model(), hole_id=subset.hole_id)
    np.testing.assert_array_equal(n_samples[mask], [len(i) for i in idx])
    np.testing.assert_array_equal(n_holes[mask], [len(np.unique(subset.hole_id[i])) for i in idx])
    assert np.all(n_samples[mask] <= 2 * n_holes[mask])          # at most two samples per hole
    assert field.diagnostics['x_neighborhood'] == {'1,0': neighborhood.to_record()}


def test_empty_neighbourhood_is_left_nan(setup):
    geo_model, lith, fault, samples = setup
    key = (1, 0)
    # min_samples above what max_per_hole allows: every query has an empty neighbourhood
    neighborhood = Neighborhood(mode='n_closest', n=8, max_per_hole=1, min_samples=5)
    field = run_kriging(geo_model, samples, {key: KrigingDomainConfig(model=_model(), neighborhood=neighborhood)})
    mask = domain_mask(lith, fault, key)
    assert np.isnan(field.values).all() and np.isnan(field.variance).all()
    np.testing.assert_array_equal(field.diagnostics['n_samples'][mask], 0.)

    # a tight radius leaves only the cells with a sample nearby estimated
    tight = Neighborhood(mode='range', radius=.1)
    field = run_kriging(geo_model, samples, {key: KrigingDomainConfig(model=_model(), neighborhood=tight)})
    estimated = np.isfinite(field.values[mask])
    np.testing.assert_array_equal(estimated, field.diagnostics['n_samples'][mask] > 0)
    assert not estimated.all()


def test_global_mode_counts_every_sample_and_needs_no_hole_id(setup):
    geo_model, lith, fault, samples = setup
    key = (2, 0)
    field = run_kriging(geo_model, samples, {key: KrigingDomainConfig(model=_model())})
    mask = domain_mask(lith, fault, key)
    subset = samples.for_domain(key)
    np.testing.assert_array_equal(field.diagnostics['n_samples'][mask], len(subset))
    np.testing.assert_array_equal(field.diagnostics['n_holes'][mask], len(np.unique(subset.hole_id)))
    assert field.diagnostics['x_neighborhood']['2,0']['mode'] == 'all'

    no_holes = ConditioningData(samples.x, samples.y, samples.z, samples.values)
    no_holes.lith_id, no_holes.fault_id = samples.lith_id, samples.fault_id
    field = run_kriging(geo_model, no_holes, {key: KrigingDomainConfig(model=_model())})
    assert np.isnan(field.diagnostics['n_holes']).all()
    with pytest.raises(ValueError, match='hole_id'):
        run_kriging(geo_model, no_holes, {key: KrigingDomainConfig(
            model=_model(), neighborhood=Neighborhood(mode='n_closest', n=4, max_per_hole=1))})


def test_kriged_field_with_diagnostics_goes_into_a_block_model(setup):
    geo_model, lith, fault, samples = setup
    field = run_kriging(geo_model, samples, {(1, 0): KrigingDomainConfig(
        model=_model(), neighborhood=Neighborhood(mode='n_closest', n=6, max_per_hole=2))})
    block_model = BlockModel.from_geo_model(geo_model)
    block_model.add_property_field(field, 'grade', unit='%')
    assert block_model.fields['grade:n_samples'].shape == (block_model.n_cells,)
    info = block_model.metadata['field_metadata']['grade']['diagnostics']
    assert info['x_neighborhood']['1,0']['max_per_hole'] == 2
