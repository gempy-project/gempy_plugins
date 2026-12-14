"""BlockModel (contract C3): construction from a GemPy model, supersampled volume fractions, setters."""
import numpy as np
import pytest

from gempy_plugins.property_estimation.block_model import BlockModel
from gempy_plugins.property_estimation.examples.geological_models import make_geological_model
from gempy_plugins.property_estimation.kriging import PropertyField
from gempy_plugins.property_estimation.tonnage import cell_tonnes, tonnage_grade

# make_geological_model's extent is 100 x 40 x 100 m. The dipping horizons are the planes
# z = 28 + .3 (x - 50) ('lower') and z = 58 + .3 (x - 50) ('upper'); both stay inside the
# box, so the units have exact volumes. lith ids: 1 = above 'upper', 2 = between, 3 = below.
AREA = 100. * 40.
ANALYTIC = {1: AREA * 42., 2: AREA * 30., 3: AREA * 28.}
LOWER_LEFT_HALF = 50. * 40. * (28. - .3 * 25.)       # below 'lower' for x < 50: mean height 20.5 m


@pytest.fixture(scope='module')
def dipping():
    # Built here, not with the session cache: the field evaluator needs the backend of
    # the model's own compute_model call, and other tests may change it.
    return make_geological_model('dipping', (6, 4, 5))


@pytest.fixture(scope='module')
def faulted():
    return make_geological_model('faulted', (10, 4, 7))


def _unit_volumes(block_model):
    volumes = {}
    for (lith, _), fraction in block_model.volume_fraction.items():
        volumes[lith] = volumes.get(lith, 0.) + block_model.cell_volume * float(np.sum(fraction))
    return volumes


def test_from_geo_model_stair_step_matches_raw_arrays(dipping):
    model = BlockModel.from_geo_model(dipping)
    grid = dipping.grid.regular_grid
    assert model.resolution == (6, 4, 5) and model.n_cells == 120
    np.testing.assert_array_equal(model.cell_centers, grid.values)
    assert model.cell_volume == pytest.approx(100 / 6 * 10 * 20)
    np.testing.assert_array_equal(model.lith, dipping.solutions.raw_arrays.lith_block)
    assert set(model.volume_fraction) == {(1, 0), (2, 0), (3, 0)}
    for (lith, fault), fraction in model.volume_fraction.items():
        np.testing.assert_array_equal(fraction, (model.lith == lith).astype(float))
    np.testing.assert_allclose(model.domain_volume_fraction(), 1.)
    assert model.metadata['supersample'] == 1 and model.metadata['volume_fraction_method'] == 'cell_indicator'


def test_supersampled_fractions_converge_to_the_analytic_contact_volume(dipping):
    tolerance = 5e-3   # relative; the s = 12 discretisation error here is about 3e-3
    errors = {}
    for s in (1, 12):
        model = BlockModel.from_geo_model(dipping, supersample=s)
        np.testing.assert_allclose(model.domain_volume_fraction(), 1., atol=1e-12)
        assert model.metadata['supersample'] == s
        volumes = _unit_volumes(model)
        assert sum(volumes.values()) == pytest.approx(AREA * 100.)
        left = model.cell_centers[:, 0] < 50.     # x = 50 is a cell face at nx = 6
        lower = model.cell_volume * model.volume_fraction[(3, 0)]
        errors[s] = (max(abs(volumes[k] / v - 1) for k, v in ANALYTIC.items()),
                     abs(lower[left].sum() / LOWER_LEFT_HALF - 1))
    assert errors[12][0] < tolerance and errors[12][1] < tolerance
    assert errors[1][0] > tolerance and errors[1][1] > tolerance     # the stair step misses it
    model = BlockModel.from_geo_model(dipping, supersample=12)
    assert model.metadata['subpoints_per_cell'] == 12 ** 3 and model.metadata['fault_subpoints_from_cell'] == 0
    mixed = (model.volume_fraction[(3, 0)] > 0) & (model.volume_fraction[(3, 0)] < 1)
    assert mixed.any()


def test_per_domain_tonnes_match_the_analytic_value_with_a_density_mapping(dipping):
    """Each unit's tonnes use its own density in mixed cells (C3 amendment).

    A per-cell blended density would move mass between units in every contact cell
    (about +3.3 %, -0.6 % and -2.6 % on this grid); weighting each fraction by its own
    density leaves only the supersampling error of the volumes (about 3e-3).
    """
    tolerance = 5e-3
    rho = {1: 2.0, 2: 2.7, 3: 3.4}
    model = BlockModel.from_geo_model(dipping, supersample=12)
    model.set_density({(k, 0): v for k, v in rho.items()}, basis='dry')
    model.add_field('g', np.ones(model.n_cells))
    everything = np.ones(model.n_cells, dtype=bool)
    per_unit = {k: tonnage_grade(model, everything, 'g', domain=(k, 0)).tonnes for k in rho}
    for k, tonnes in per_unit.items():
        assert tonnes == pytest.approx(ANALYTIC[k] * rho[k], rel=tolerance)
    total = cell_tonnes(model)
    assert sum(per_unit.values()) == pytest.approx(total.sum(), rel=1e-12)
    np.testing.assert_allclose(total, cell_tonnes(model, density=model.density), rtol=1e-12)   # domain=None unchanged
    blended = cell_tonnes(model, domain=(1, 0), density=model.density).sum()
    assert abs(blended / (ANALYTIC[1] * rho[1]) - 1) > tolerance                 # the blend is biased here


def test_supersampled_fault_blocks_keep_domain_keys(faulted):
    stair = BlockModel.from_geo_model(faulted)
    model = BlockModel.from_geo_model(faulted, supersample=4)
    assert set(model.volume_fraction) == set(stair.volume_fraction) == {
        (2, 0), (2, 1), (3, 0), (3, 1), (4, 0), (4, 1)}
    np.testing.assert_allclose(model.domain_volume_fraction(), 1., atol=1e-12)
    # The fault is the plane x = 50, a cell face at nx = 10: fault blocks never mix.
    for lith in (2, 3, 4):
        for block in (0, 1):
            fraction = model.volume_fraction[(lith, block)]
            assert np.all(fraction[stair.fault != block] == 0)


@pytest.mark.parametrize('remesh', [False, True])
def test_supersampled_volumes_agree_with_volume_mesh(faulted, remesh):
    """Per-unit volumes against ``VolumeMesh.unit_volumes`` within a stated tolerance.

    Without remeshing (snap 0) the tetrahedral cut is exact for the piecewise-linear
    field, so the tolerance is the supersampling error. MMG remeshing (needs mmgpy)
    changes unit volumes by up to about 1e-2 by design, so that case uses 1e-2.
    """
    pytest.importorskip('gempy_plugins.volume_mesh')
    if remesh:
        pytest.importorskip('mmgpy')
    from gempy_plugins.volume_mesh import compute_volume_mesh

    tolerance = 1e-2 if remesh else 5e-3
    mesh = compute_volume_mesh(faulted, cells=4000, remesh=remesh, snap=.15 if remesh else 0.)
    mesh_volumes = {}
    for lith, volume in zip(mesh.unit_ids.tolist(), mesh.unit_volumes.values()):
        mesh_volumes[int(lith)] = mesh_volumes.get(int(lith), 0.) + volume
    block_volumes = _unit_volumes(BlockModel.from_geo_model(faulted, supersample=12))
    assert set(block_volumes) == set(mesh_volumes)
    for lith, volume in mesh_volumes.items():
        assert block_volumes[lith] == pytest.approx(volume, rel=tolerance)


def test_topography_cells_hold_no_material():
    model = make_geological_model('horizontal', (4, 2, 5))
    above = np.zeros(40, dtype=bool)
    above[4::5] = True                         # top layer of cells (z fastest)
    model.grid.regular_grid.mask_topo = above.reshape(4, 2, 5)
    try:
        for s in (1, 2):
            block = BlockModel.from_geo_model(model, supersample=s)
            np.testing.assert_array_equal(block.masks['above_topography'], above)
            np.testing.assert_allclose(block.domain_volume_fraction(), (~above).astype(float), atol=1e-12)
            assert block.metadata['topography_resolution'] == 'cell'
    finally:
        model.grid.regular_grid.mask_topo = np.empty((0, 3), dtype=bool)


def test_supersample_argument_validation(dipping):
    for bad in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match='supersample'):
            BlockModel.from_geo_model(dipping, supersample=bad)


def test_supersample_centre_check_accepts_centres_on_a_surface():
    """Regression: a cell centre on a surface may be rounded to either side by lith_block
    and the field evaluator; lith_block stands there and the count is recorded. Other
    disagreements still raise and name the cells."""
    # nz = 25 puts the centres of layer k = 14 exactly on the 'upper' surface (z = 58 m).
    model = make_geological_model('horizontal', (4, 2, 25), compute_gradients=False)
    lith = model.solutions.raw_arrays.lith_block
    original = lith.copy()
    on_surface = np.flatnonzero(np.isclose(model.grid.regular_grid.values[:, 2], 58.))
    assert on_surface.size == 8 and np.all(original[on_surface] == 1) and np.all(original[on_surface - 1] == 2)
    try:
        assert BlockModel.from_geo_model(model, supersample=3).metadata['centres_on_surface_from_lith_block'] == 0
        lith[on_surface[:3]] = 2                       # the unit just below the surface
        block = BlockModel.from_geo_model(model, supersample=3)
        assert block.metadata['centres_on_surface_from_lith_block'] == 3
        np.testing.assert_array_equal(block.lith[on_surface[:3]], 2)
        np.testing.assert_allclose(block.domain_volume_fraction(), 1.)
        lith[0] = 1                                    # z = 2 m, far below both surfaces
        with pytest.raises(ValueError, match=r'in 1 of 200 cell centres away from any surface.*indices: 0 \('):
            BlockModel.from_geo_model(model, supersample=3)
    finally:
        lith[:] = original


def _direct(n=4):
    lith = np.array([1, 1, 2, 2])[:n]
    fractions = {(1, 0): np.array([1., .5, 0., 0.]), (2, 0): np.array([0., .5, 1., 1.])}
    return BlockModel(extent=(0, 4, 0, 1, 0, 1), resolution=(4, 1, 1), cell_centers=np.zeros((4, 3)),
                      cell_volume=1., lith=lith, fault=np.zeros(4, dtype=int), volume_fraction=fractions)


def test_add_field_accepts_flat_or_resolution_shaped_values():
    model = _direct()
    model.add_field('cu', np.arange(4.).reshape(4, 1, 1))
    np.testing.assert_array_equal(model.fields['cu'], [0, 1, 2, 3])
    assert 'units' not in model.metadata
    model.add_field('au', np.ones(4), unit='g/t')
    model.add_field('au', np.ones(4))                              # unit=None keeps the recorded unit
    assert model.metadata['units'] == {'au': 'g/t'}
    with pytest.raises(ValueError, match='shape'):
        model.add_field('bad', np.zeros(5))


def test_add_property_field_stores_values_and_diagnostics():
    model = _direct()
    field = PropertyField(np.ones((4, 1, 1)), np.zeros((4, 1, 1)), [(1, 0)],
                          {'kriging_variance': np.full((4, 1, 1), .5), 'estimation_method': 'test_method'}, 'cu')
    model.add_property_field(field)
    np.testing.assert_array_equal(model.fields['cu'], 1.)
    np.testing.assert_array_equal(model.fields['cu:kriging_variance'], .5)
    assert model.metadata['field_metadata']['cu'] == dict(domain_keys=[[1, 0]],
                                                          diagnostics={'estimation_method': 'test_method'})
    model.add_property_field(field, name='cu_copy', unit='%')
    assert 'cu_copy' in model.fields and model.metadata['units'] == {'cu_copy': '%'}
    with pytest.raises(ValueError, match='name'):
        model.add_property_field(PropertyField(np.ones(4), np.zeros(4), []))


def test_set_density_requires_basis_and_blends_per_domain_mapping():
    model = _direct()
    with pytest.raises(ValueError, match='basis'):
        model.set_density(2.7, basis='moist')
    model.set_density(2.7, basis='dry')
    np.testing.assert_allclose(model.density, 2.7)
    assert model.density_basis == 'dry' and model.metadata['density']['source'] == 'scalar'
    assert model.domain_density is None
    model.set_density({(1, 0): 2., (2, 0): 3.}, basis='wet')
    np.testing.assert_allclose(model.density, [2., 2.5, 3., 3.])   # volume-weighted blend in the mixed cell
    assert model.density_basis == 'wet' and model.domain_density == {(1, 0): 2., (2, 0): 3.}
    # Per-domain tonnes use each key's own density in the mixed cell, not the blend.
    np.testing.assert_allclose(cell_tonnes(model, domain=(1, 0)), [2., 1., 0., 0.])
    np.testing.assert_allclose(cell_tonnes(model, domain=(2, 0)), [0., 1.5, 3., 3.])
    np.testing.assert_allclose(cell_tonnes(model), [2., 2.5, 3., 3.])
    np.testing.assert_allclose(cell_tonnes(model, domain=(1, 0), density=1.), [1., .5, 0., 0.])   # argument wins
    model.set_density({(1, 0): 2.}, basis='dry')                    # (2, 0) missing: NaN where present
    assert model.density[0] == 2. and np.isnan(model.density[1:]).all()
    np.testing.assert_allclose(cell_tonnes(model, domain=(1, 0)), [2., 1., 0., 0.])   # known part stays finite
    assert np.isnan(cell_tonnes(model, domain=(2, 0))[1:]).all() and np.isnan(cell_tonnes(model)[1:]).all()
    with pytest.raises(ValueError, match='positive'):
        model.set_density(-1., basis='dry')
    model.set_density({(1, 0): 2., (2, 0): np.nan}, basis='dry')    # NaN value counts as missing
    assert model.density[0] == 2. and np.isnan(model.density[1:]).all()
    np.testing.assert_allclose(cell_tonnes(model, domain=(1, 0)), [2., 1., 0., 0.])
    model.set_density({(1, 0): 2.}, basis='dry')
    with pytest.raises(ValueError, match='positive'):
        model.set_density({(1, 0): -2., (2, 0): 3.}, basis='dry')
    assert model.domain_density == {(1, 0): 2.}                     # a failed call keeps the old state
    model.set_density(np.full(4, 2.), basis='dry')
    assert model.domain_density is None                             # an array clears the mapping
