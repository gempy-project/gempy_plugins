"""Wave 1 integration checks across packages (A1 <-> E1, A4 <-> E1). Offline."""
import numpy as np
import pytest

from gempy_plugins.property_estimation.block_model import BlockModel
from gempy_plugins.property_estimation.drillholes import DrillholeSamples
from gempy_plugins.wip.resource_reporting.evaluation import drill_regular, make_synthetic_truth


@pytest.fixture(scope='module')
def truth():
    return make_synthetic_truth('faulted', (20, 8, 20), seed=3, range_m=40., log_mean={(3, 0): 0., (3, 1): .5},
                                log_std=.6, density_mean=2.7, density_std=.08, density_correlation=.6,
                                mineralised_unit='lower', grade_unit='%', density_basis='dry')


def _sorted(samples):
    order = np.lexsort((samples.from_, samples.hole_id.astype(str)))
    return order


@pytest.mark.parametrize('azimuth, dip', [(30., -65.), (0., -90.), (250., -45.)])
def test_e1_tables_round_trip_through_a1_from_tables(truth, azimuth, dip):
    """E1's tables read back with A1's desurvey give E1's directly built samples."""
    campaign = drill_regular(truth, 20., sample_length=5., seed=4, azimuth=azimuth, dip=dip, jitter=3.,
                             assay_noise=.1)
    tables = campaign.tables
    read = DrillholeSamples.from_tables(tables['collar'], tables['survey'], tables['assay'], domain_column='lith')
    direct = campaign.samples
    assert len(read.hole_id) == len(direct.hole_id) > 0
    a, b = _sorted(read), _sorted(direct)
    np.testing.assert_array_equal(read.hole_id[a].astype(str), direct.hole_id[b].astype(str))
    np.testing.assert_allclose(read.from_[a], direct.from_[b], rtol=0, atol=1e-9)
    np.testing.assert_allclose(read.to[a], direct.to[b], rtol=0, atol=1e-9)
    np.testing.assert_allclose(read.xyz_mid[a], direct.xyz_mid[b], rtol=0, atol=1e-6)
    assert set(read.variables) == set(direct.variables)
    for name in direct.variables:
        np.testing.assert_array_equal(read.variables[name][a], direct.variables[name][b])
    np.testing.assert_array_equal(np.asarray(read.logged_domain)[a].astype(np.int64),
                                  np.asarray(direct.logged_domain)[b].astype(np.int64))


def test_e1_direct_block_model_matches_from_geo_model(truth):
    """E1 builds its BlockModel directly; A4's from_geo_model gives the same geometry and fractions."""
    direct = truth.block_model
    built = BlockModel.from_geo_model(truth.geo_model)
    assert tuple(built.resolution) == tuple(direct.resolution)
    np.testing.assert_allclose(built.extent, direct.extent)
    np.testing.assert_allclose(built.cell_centers, direct.cell_centers)
    assert built.cell_volume == pytest.approx(direct.cell_volume, rel=1e-12)
    np.testing.assert_array_equal(np.asarray(built.lith).ravel(), np.asarray(direct.lith).ravel())
    np.testing.assert_array_equal(np.asarray(built.fault).ravel(), np.asarray(direct.fault).ravel())
    assert set(built.volume_fraction) == set(direct.volume_fraction)
    for key, fraction in direct.volume_fraction.items():
        np.testing.assert_array_equal(np.asarray(built.volume_fraction[key]).ravel(), np.asarray(fraction).ravel())
