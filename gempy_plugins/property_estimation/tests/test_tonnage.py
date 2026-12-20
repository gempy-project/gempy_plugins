"""Tonnage, tonnage-weighted grade and grade-tonnage curves (A4)."""
import numpy as np
import pytest

from gempy_plugins.property_estimation.block_model import BlockModel
from gempy_plugins.property_estimation.examples.geological_models import make_geological_model
from gempy_plugins.property_estimation.realizations import PropertyRealizations
from gempy_plugins.property_estimation.tonnage import cell_tonnes, grade_tonnage_curve, tonnage_grade
from gempy_plugins.wip.resource_reporting.contracts import REPORT_ITEM_IDS, EvidenceItem


def _slab(nz=10):
    """Direct-construction slab: 10 x 10 x nz cells of 10 m; domain (2, 0) fills z in [20, 50)."""
    resolution = (10, 10, nz)
    z = (np.arange(nz) + .5) * 10.
    centers = np.stack(np.meshgrid((np.arange(10) + .5) * 10, (np.arange(10) + .5) * 10, z, indexing='ij'),
                       axis=-1).reshape(-1, 3)
    lith = np.where(centers[:, 2] < 20, 3, np.where(centers[:, 2] < 50, 2, 1))
    fractions = {(k, 0): (lith == k).astype(float) for k in (1, 2, 3)}
    return BlockModel(extent=(0, 100, 0, 100, 0, 10. * nz), resolution=resolution, cell_centers=centers,
                      cell_volume=1000., lith=lith, fault=np.zeros(len(lith), dtype=int), volume_fraction=fractions)


def test_slab_tonnage_equals_the_analytic_value():
    model = _slab()
    model.set_density(2.65, basis='dry')
    model.add_field('cu', np.full(model.n_cells, 1.2))
    result = tonnage_grade(model, np.ones(model.n_cells, dtype=bool), 'cu', domain=(2, 0))
    assert result.volume == pytest.approx(100. * 100. * 30.)
    assert result.tonnes == pytest.approx(100. * 100. * 30. * 2.65)
    assert result.grade['cu'] == pytest.approx(1.2)
    assert result.content['cu'] == pytest.approx(result.tonnes * 1.2)
    assert result.density_basis == 'dry'


def test_geomodel_slab_tonnage_converges_to_the_analytic_value():
    """Middle unit of the horizontal model: 30 m between z = 28 and z = 58 over 100 x 40 m."""
    geo_model = make_geological_model('horizontal', (4, 2, 10))
    model = BlockModel.from_geo_model(geo_model, supersample=5)   # dz = 10 m, sub-step 2 m: 28 and 58 are faces
    model.set_density(2.5, basis='wet')
    model.add_field('zn', np.ones(model.n_cells))
    result = tonnage_grade(model, np.ones(model.n_cells, dtype=bool), 'zn', domain=(2, 0))
    assert result.tonnes == pytest.approx(100. * 40. * 30. * 2.5, rel=1e-9)


def test_tonnage_weighted_grade_hand_case():
    """Non-uniform density and a partial fraction: tonnage weighting differs from volume weighting."""
    fractions = {(1, 0): np.array([1., .5, 1., 0.]), (2, 0): np.array([0., .5, 0., 1.])}
    model = BlockModel(extent=(0, 4, 0, 1, 0, 1), resolution=(4, 1, 1), cell_centers=np.zeros((4, 3)),
                       cell_volume=2., lith=np.array([1, 1, 1, 2]), fault=np.zeros(4, dtype=int),
                       volume_fraction=fractions)
    model.set_density(np.array([2., 4., 3., 9.]), basis='dry')
    model.add_field('au', np.array([1., 3., 5., 100.]))
    model.add_field('ag', np.array([10., np.nan, 20., 1.]))
    model.metadata['units'] = {'au': 'g/t', 'ag': 'g/t'}
    mask = np.array([True, True, True, False])
    result = tonnage_grade(model, mask, ['au', 'ag'], domain=(1, 0))
    tonnes = np.array([2 * 1 * 2, 2 * .5 * 4, 2 * 1 * 3])          # 4, 4, 6 t
    assert result.tonnes == pytest.approx(14.)
    assert result.volume == pytest.approx(5.)
    assert result.grade['au'] == pytest.approx((4 * 1 + 4 * 3 + 6 * 5) / 14)   # 3.29
    assert result.grade['au'] != pytest.approx((2 * 1 + 1 * 3 + 2 * 5) / 5)     # volume-weighted: 3.0
    assert result.content['au'] == pytest.approx(46.)
    # The NaN grade cell carries 4 t: reported, and left out of the ag grade and content.
    assert result.grade['ag'] == pytest.approx((4 * 10 + 6 * 20) / 10)
    assert result.content['ag'] == pytest.approx(160.)
    assert result.metadata['tonnes_without_grade'] == {'au': 0., 'ag': pytest.approx(4.)}
    assert result.metadata['units'] == {'au': 'g/t', 'ag': 'g/t'}
    np.testing.assert_allclose(cell_tonnes(model, domain=(1, 0))[mask], tonnes)
    # A per-domain mapping: the mixed cell 1 carries .5 * 2 m3 of (1, 0) at 2 t/m3 and of (2, 0) at 9 t/m3.
    model.set_density({(1, 0): 2., (2, 0): 9.}, basis='dry')
    np.testing.assert_allclose(cell_tonnes(model, domain=(1, 0)), [4., 2., 4., 0.])
    np.testing.assert_allclose(cell_tonnes(model, domain=(2, 0)), [0., 9., 0., 18.])
    result = tonnage_grade(model, mask, 'au', domain=(1, 0))
    assert result.tonnes == pytest.approx(10.) and result.metadata['density']['per_domain']
    assert result.grade['au'] == pytest.approx((4 * 1 + 2 * 3 + 4 * 5) / 10)


def test_density_and_basis_are_required():
    model = _slab()
    model.add_field('cu', np.ones(model.n_cells))
    mask = np.ones(model.n_cells, dtype=bool)
    with pytest.raises(ValueError, match='basis'):
        tonnage_grade(model, mask, 'cu', density=2.7)
    with pytest.raises(ValueError, match='density_basis'):
        tonnage_grade(model, mask, 'cu', density=2.7, density_basis='moist')
    explicit = tonnage_grade(model, mask, 'cu', domain=(2, 0), density=2.7, density_basis='wet')
    assert explicit.density_basis == 'wet' and explicit.tonnes == pytest.approx(100. * 100. * 30. * 2.7)
    assert explicit.metadata['density']['basis_origin'] == 'argument'
    assert explicit.to_evidence()[1].payload['density_basis'] == 'wet'
    model.density_basis = 'dry'
    model.set_density(2.7, basis='dry')
    with pytest.raises(ValueError, match='differs'):                # the model's density keeps its basis
        tonnage_grade(model, mask, 'cu', density_basis='wet')
    assert tonnage_grade(model, mask, 'cu', density_basis='dry').density_basis == 'dry'
    model.density = None
    with pytest.raises(ValueError, match='density is required'):
        tonnage_grade(model, mask, 'cu')
    with pytest.raises(ValueError, match='density is required'):
        grade_tonnage_curve(model, mask, 'cu', [0.5])
    model.set_density(np.where(model.lith == 2, np.nan, 2.), basis='dry')
    assert np.isnan(tonnage_grade(model, mask, 'cu', domain=(2, 0)).tonnes)   # missing density is never hidden


def test_partially_missing_density_makes_grade_and_content_nan():
    model = _slab()
    model.add_field('cu', np.arange(model.n_cells, dtype=float))
    density = np.full(model.n_cells, 2.)
    density[np.flatnonzero(model.lith == 2)[0]] = np.nan          # one cell of the domain lacks density
    model.set_density(density, basis='dry')
    result = tonnage_grade(model, np.ones(model.n_cells, dtype=bool), 'cu', domain=(2, 0))
    assert np.isnan(result.tonnes) and np.isnan(result.grade['cu']) and np.isnan(result.content['cu'])
    assert result.metadata['n_cells_missing_density'] == 1
    outside = tonnage_grade(model, model.lith == 1, 'cu', domain=(1, 0))         # unaffected elsewhere
    assert np.isfinite(outside.grade['cu']) and outside.metadata['n_cells_missing_density'] == 0
    curve = grade_tonnage_curve(model, np.ones(model.n_cells, dtype=bool), 'cu', [0.], domain=(2, 0))
    assert np.isnan(curve.tonnes[0]) and np.isnan(curve.grade[0])
    realizations = PropertyRealizations(np.vstack([model.fields['cu']] * 2), [(2, 0)], np.zeros(2, dtype=int))
    item, = grade_tonnage_curve(model, np.ones(model.n_cells, dtype=bool), 'cu', [0.], realizations=realizations,
                                domain=(2, 0)).to_evidence()
    assert np.isnan(item.payload['tonnes_mean'][0])


def test_tonnage_grade_evidence_items():
    model = _slab()
    model.set_density(2.65, basis='dry')
    model.add_field('cu', np.ones(model.n_cells))
    items = tonnage_grade(model, np.ones(model.n_cells, dtype=bool), 'cu').to_evidence()
    assert [i.item_id for i in items] == list(REPORT_ITEM_IDS['tonnage.TonnageGrade'])
    assert all(isinstance(i, EvidenceItem) for i in items)
    assert items[1].payload['density_basis'] == 'dry'
    assert items[2].item_id == 'T1-3.7(iv)' and items[2].payload['density_basis'] == 'dry'
    for item in items:
        item.to_dict()


def test_grade_tonnage_curve_from_estimate_and_realizations():
    model = BlockModel(extent=(0, 4, 0, 1, 0, 1), resolution=(4, 1, 1), cell_centers=np.zeros((4, 3)),
                       cell_volume=1., lith=np.ones(4, dtype=int), fault=np.zeros(4, dtype=int),
                       volume_fraction={(1, 0): np.ones(4)})
    model.set_density(np.array([1., 2., 3., 4.]), basis='dry')
    model.add_field('cu', np.array([.5, 1., 2., np.nan]))
    mask = np.ones(4, dtype=bool)
    curve = grade_tonnage_curve(model, mask, 'cu', [0., 1., 3.])
    assert curve.source == 'estimate' and curve.variable == 'cu'
    np.testing.assert_allclose(curve.tonnes, [6., 5., 0.])
    np.testing.assert_allclose(curve.grade[:2], [(.5 + 2 + 6) / 6, (2 + 6) / 5])
    assert np.isnan(curve.grade[2])
    assert curve.metadata['cutoff_rule'] == 'grade >= cutoff'

    values = np.array([[.5, 1., 2., 3.], [0., 0., 0., 5.]])
    realizations = PropertyRealizations(values, [(1, 0)], np.array([7, 7]))
    curve = grade_tonnage_curve(model, mask, 'cu', [0., 1., 3.], realizations=realizations)
    assert curve.source == 'realizations' and curve.tonnes.shape == (2, 3)
    np.testing.assert_allclose(curve.tonnes, [[10., 9., 4.], [10., 4., 4.]])
    np.testing.assert_allclose(curve.grade[1], [2., 5., 5.])
    assert curve.metadata['seeds'] == [7, 7]
    assert curve.metadata['support'] == 'point (cell centre)'
    item, = curve.to_evidence()
    assert item.item_id == REPORT_ITEM_IDS['tonnage.GradeTonnageCurve'][0]
    assert item.payload['n_realizations'] == 2 and item.payload['support'] == 'point (cell centre)'
    item.to_dict()
    with pytest.raises(ValueError, match='cutoffs'):
        grade_tonnage_curve(model, mask, 'cu', [])
    with pytest.raises(ValueError, match='realizations.values'):
        grade_tonnage_curve(model, mask, 'cu', [0.], realizations=PropertyRealizations(np.ones((1, 3)), [], np.zeros(1)))
