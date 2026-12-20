"""Tests for the RPEEE steps (C3): cut-off, quality specs, shapes, contiguity and combine."""
import importlib
import inspect
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from gempy_plugins.wip.resource_reporting.contracts import REPORT_ITEM_IDS, RPEEEResult
from gempy_plugins.wip.resource_reporting.rpeee import (
    COMBINE_OPERATION, CutoffRule, QualitySpec, apply_cutoff, apply_quality_specs, below_topography,
    breakeven_cutoff, combine, depletion_mask, from_mask, licence_mask, mask_from_mesh, mask_from_polygons,
    mask_from_surface, min_contiguous_volume, probability_passing,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
RPEEE_ITEM = REPORT_ITEM_IDS['contracts.RPEEEResult'][0]


def _block_model(resolution=(10, 8, 6), spacing=(10., 10., 10.), fields=None, units=None, fraction=None):
    """BlockModel built by direct construction: one domain, C order with z fastest."""
    from gempy_plugins.property_estimation.block_model import BlockModel
    resolution = tuple(resolution)
    spacing = np.asarray(spacing, dtype=float)
    idx = np.indices(resolution).reshape(3, -1).T
    centers = (idx + 0.5) * spacing
    n = int(np.prod(resolution))
    extent = tuple(float(v) for pair in zip(np.zeros(3), spacing * resolution) for v in pair)
    model = BlockModel(extent=extent, resolution=resolution, cell_centers=centers, cell_volume=float(np.prod(spacing)),
                       lith=np.ones(n, dtype=int), fault=np.zeros(n, dtype=int),
                       volume_fraction={(1, 0): np.ones(n) if fraction is None else np.asarray(fraction, float)})
    for name, values in (fields or {}).items():
        model.add_field(name, values, unit=(units or {}).get(name))
    return model


def _assert_evidence(result: RPEEEResult):
    items = result.to_evidence()
    assert [i.item_id for i in items] == [RPEEE_ITEM]
    json.dumps([i.to_dict() for i in items])
    return items[0]


# ---------------------------------------------------------------------------
# cut-off
# ---------------------------------------------------------------------------

def _line_model(values, unit='%'):
    values = np.asarray(values, dtype=float)
    return _block_model((values.size, 1, 1), fields={'cu': values}, units={'cu': unit})


def test_cutoff_is_inclusive_for_ge_and_nan_never_passes():
    model = _line_model([0.4, 0.5, 0.6, np.nan, 0.5000001])
    result = apply_cutoff(model, CutoffRule('cu', '>=', 0.5, 'in situ Cu, CP rule'))
    np.testing.assert_array_equal(result.mask, [False, True, True, False, True])
    assert list(result.steps) == ['cutoff'] and np.array_equal(result.steps['cutoff'], result.mask)
    assert result.record['inclusive'] and result.record['rule'] == 'cu >= 0.5'
    assert result.record['unit'] == '%' and result.record['cells_with_material_without_value'] == 1
    np.testing.assert_array_equal(apply_cutoff(model, CutoffRule('cu', '>', 0.5, 'b')).mask,
                                  [False, False, True, False, True])
    np.testing.assert_array_equal(apply_cutoff(model, CutoffRule('cu', '<=', 0.5, 'b')).mask,
                                  [True, True, False, False, False])
    np.testing.assert_array_equal(apply_cutoff(model, CutoffRule('cu', '<', 0.5, 'b')).mask,
                                  [True, False, False, False, False])
    item = _assert_evidence(result)
    assert item.payload['record']['value'] == 0.5 and item.payload['record']['basis'] == 'in situ Cu, CP rule'


def test_cutoff_rule_requires_operator_value_and_basis():
    with pytest.raises(TypeError):
        CutoffRule('cu', value=0.5, basis='b')                              # op has no default
    with pytest.raises(ValueError, match='op must be one of'):
        CutoffRule('cu', '=>', 0.5, 'b')
    with pytest.raises(ValueError, match='basis'):
        CutoffRule('cu', '>=', 0.5, ' ')
    with pytest.raises(ValueError, match='finite'):
        CutoffRule('cu', '>=', float('nan'), 'b')
    model = _line_model([1., 2.])
    with pytest.raises(ValueError, match='no field'):
        apply_cutoff(model, CutoffRule('au', '>=', 1., 'b'))
    with pytest.raises(ValueError, match='differs from the block model unit'):
        apply_cutoff(model, CutoffRule('cu', '>=', 1., 'b', unit='g/t'))


def test_breakeven_cutoff_formula_and_rule():
    copper = breakeven_cutoff(price=9000., price_unit='USD/t', recovery=0.9, costs={'mining': 2., 'processing': 13.},
                              cost_unit='USD/t', selling_cost=0., grade_unit='%')
    assert copper.value == pytest.approx(15. / (9000. * 0.9 * 0.01))
    assert copper.record['formula'].startswith('cutoff = sum(costs)')
    assert copper.record['k'] == pytest.approx(0.01) and copper.record['total_cost'] == 15.
    gold = breakeven_cutoff(price=1800., price_unit='USD/oz', recovery=0.9, costs={'all_in': 30.},
                            cost_unit='USD/t', selling_cost=50., grade_unit='g/t')
    assert gold.value == pytest.approx(30. / (1750. * 0.9 / 31.1034768))
    rule = copper.to_rule('cu', op='>=', basis='break-even, open pit')
    assert rule.value == copper.value and rule.unit == '%'
    result = apply_cutoff(_line_model([0.1, 0.2]), rule)
    np.testing.assert_array_equal(result.mask, [False, True])
    assert result.record['derivation']['formula'] == copper.record['formula']
    assert [i.item_id for i in copper.to_evidence()] == [RPEEE_ITEM]
    kwargs = dict(price=9000., price_unit='USD/t', recovery=0.9, costs={'mining': 2.}, cost_unit='USD/t',
                  selling_cost=0., grade_unit='%')
    for bad in (dict(cost_unit='EUR/t'), dict(recovery=1.2), dict(selling_cost=9000.), dict(grade_unit='oz/t'),
                dict(cost_unit='USD/oz'), dict(costs={})):
        with pytest.raises(ValueError):
            breakeven_cutoff(**{**kwargs, **bad})
    parameters = inspect.signature(breakeven_cutoff).parameters
    assert all(p.default is inspect.Parameter.empty and p.kind is p.KEYWORD_ONLY for p in parameters.values())


def test_probability_passing_uses_inclusive_cutoff():
    from gempy_plugins.property_estimation.realizations import PropertyRealizations
    values = np.array([[0.5, 0.2, np.nan], [0.7, 0.5, np.nan], [0.4, 0.5, np.nan], [0.5, 0.1, np.nan]])
    realizations = PropertyRealizations(values, [(1, 0)], np.zeros(4, dtype=int))
    ge = probability_passing(realizations, CutoffRule('cu', '>=', 0.5, 'b'))
    np.testing.assert_allclose(ge[:2], [0.75, 0.5])
    assert np.isnan(ge[2])
    np.testing.assert_allclose(probability_passing(realizations, CutoffRule('cu', '>', 0.5, 'b'))[:2], [0.25, 0.])
    np.testing.assert_allclose(probability_passing(realizations, CutoffRule('cu', '<=', 0.5, 'b'))[:2], [0.75, 1.])
    np.testing.assert_allclose(probability_passing(realizations, CutoffRule('cu', '<', 0.5, 'b'))[:2], [0.25, 0.5])
    wrapped = from_mask(ge >= 0.75, step='cutoff_probability', basis='P(cu >= 0.5) >= 0.75',
                        parameters={'level': 0.75})
    np.testing.assert_array_equal(wrapped.mask, [True, False, False])
    assert wrapped.record['parameters'] == {'level': 0.75}


# ---------------------------------------------------------------------------
# quality specs
# ---------------------------------------------------------------------------

def _quality_model():
    sio2 = np.array([99.5, 99.5, 97.0, 95.0, 99.5, np.nan])
    fe2o3 = np.array([0.01, 0.05, 0.03, 0.20, np.nan, 0.01])
    return _block_model((6, 1, 1), fields={'sio2': sio2, 'fe2o3': fe2o3}, units={'sio2': '%', 'fe2o3': '%'})


def test_quality_specs_priority_and_open_bounds():
    model = _quality_model()
    glass = QualitySpec('glass sand', {'sio2': (99., None), 'fe2o3': (None, 0.03)}, priority=1, basis='saleable')
    foundry = QualitySpec('foundry sand', {'sio2': (96.5, None)}, priority=2, basis='as-mined')
    result = apply_quality_specs(model, [foundry, glass])                  # index = order passed
    np.testing.assert_array_equal(result.product_id, [1, 0, 0, -1, 0, -1])
    np.testing.assert_array_equal(result.mask, result.product_id >= 0)
    assert result.record['products'] == ['foundry sand', 'glass sand']
    assert result.record['priority_order'] == ['glass sand', 'foundry sand']
    assert result.record['assigned_cells'] == {'foundry sand': 3, 'glass sand': 1}
    assert result.record['cells_meeting_limits'] == {'glass sand': 1, 'foundry sand': 4}
    assert 'blending' in result.record and 'saleable_basis_note' in result.record
    assert result.record['specs'][1]['limits'] == {'sio2': [99., None], 'fe2o3': [None, 0.03]}
    # reversing the priorities gives every foundry-quality cell the foundry product
    swapped = apply_quality_specs(model, [QualitySpec('foundry sand', {'sio2': (96.5, None)}, 1, 'as-mined'),
                                          QualitySpec('glass sand', glass.limits, 2, 'saleable')])
    np.testing.assert_array_equal(swapped.product_id, [0, 0, 0, -1, 0, -1])
    # bounds are inclusive at both ends
    edge = apply_quality_specs(model, [QualitySpec('edge', {'fe2o3': (0.03, 0.05)}, 1, 'as-mined')])
    np.testing.assert_array_equal(edge.mask, [False, True, True, False, False, False])
    _assert_evidence(result)


def test_quality_spec_validation():
    with pytest.raises(ValueError, match='basis'):
        QualitySpec('p', {'sio2': (1., None)}, 1, 'dry')
    with pytest.raises(ValueError, match='two open bounds'):
        QualitySpec('p', {'sio2': (None, None)}, 1, 'as-mined')
    with pytest.raises(ValueError, match='exceeds'):
        QualitySpec('p', {'sio2': (2., 1.)}, 1, 'as-mined')
    with pytest.raises(ValueError, match='priority'):
        QualitySpec('p', {'sio2': (1., None)}, 1.5, 'as-mined')
    with pytest.raises(TypeError):
        QualitySpec('p', {'sio2': (1., None)}, 1)                          # basis is required
    a = QualitySpec('a', {'sio2': (1., None)}, 1, 'as-mined')
    with pytest.raises(ValueError, match='priorities must be unique'):
        apply_quality_specs(_quality_model(), [a, QualitySpec('b', {'sio2': (1., None)}, 1, 'as-mined')])
    with pytest.raises(ValueError, match='unique'):
        apply_quality_specs(_quality_model(), [a, QualitySpec('a', {'sio2': (1., None)}, 2, 'as-mined')])
    with pytest.raises(ValueError, match='no field'):
        apply_quality_specs(_quality_model(), [QualitySpec('c', {'al2o3': (None, 1.)}, 1, 'as-mined')])


# ---------------------------------------------------------------------------
# surfaces, topography, meshes, polygons
# ---------------------------------------------------------------------------

def _plane(x, y):
    return 22. + 0.13 * x - 0.21 * y


def test_mask_from_surface_on_analytic_plane_in_three_forms():
    model = _block_model()
    centers = model.cell_centers
    expected_below = centers[:, 2] <= _plane(centers[:, 0], centers[:, 1])
    below = mask_from_surface(model, _plane, keep='below', name='topography', basis='survey 2026')
    np.testing.assert_array_equal(below.mask, expected_below)
    assert 0 < below.mask.sum() < model.n_cells
    above = mask_from_surface(model, _plane, keep='above', name='topography', basis='survey 2026')
    np.testing.assert_array_equal(above.mask, ~expected_below)
    gx, gy = np.linspace(-5, 105, 23), np.linspace(-5, 85, 19)
    gridded = mask_from_surface(model, (gx, gy, _plane(gx[:, None], gy[None, :])), keep='below', name='t', basis='b')
    np.testing.assert_array_equal(gridded.mask, expected_below)
    xx, yy = np.meshgrid(gx, gy, indexing='ij')
    points = np.column_stack((xx.ravel(), yy.ravel(), _plane(xx, yy).ravel()))
    scattered = mask_from_surface(model, points, keep='below', name='t', basis='b')
    np.testing.assert_array_equal(scattered.mask, expected_below)
    assert below.record['cell_rule'] == 'cell centre' and below.record['comparison'] == 'z <= surface'
    _assert_evidence(below)
    small = (np.linspace(0, 50, 5), np.linspace(0, 40, 5), np.zeros((5, 5)))
    with pytest.raises(ValueError, match='undefined'):
        mask_from_surface(model, small, keep='below', name='t', basis='b')
    with pytest.raises(ValueError, match='keep'):
        mask_from_surface(model, _plane, keep='under', name='t', basis='b')


def test_below_topography_reads_the_frozen_mask_read_only():
    model = _block_model((4, 1, 3))
    above = model.cell_centers[:, 2] > 20.
    model.masks['above_topography'] = above.copy()
    result = below_topography(model)
    np.testing.assert_array_equal(result.mask, ~above)
    np.testing.assert_array_equal(model.masks['above_topography'], above)       # untouched
    assert set(model.masks) == {'above_topography'}
    with pytest.raises(ValueError, match='above_topography'):
        below_topography(_block_model((4, 1, 3)))


def _octahedron(center, radius):
    c = np.asarray(center, float)
    vertices = np.array([c + d for d in radius * np.array(
        [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)])
    faces = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]])
    return vertices, faces


def test_mask_from_mesh_ray_parity_matches_analytic_octahedron():
    model = _block_model()
    center, radius = (55., 45., 30.), 32.
    offset = model.cell_centers - np.asarray(center)
    expected = np.abs(offset).sum(axis=1) <= radius
    # the projected edges run along x = 55 and y = 45, right through cell centres: the ray offset handles them
    assert np.sum(((offset[:, 0] == 0) | (offset[:, 1] == 0)) & expected) > 0
    result = mask_from_mesh(model, _octahedron(center, radius), keep='inside', name='solid', basis='b',
                            method='numpy')
    np.testing.assert_array_equal(result.mask, expected)
    assert result.record['method'] == 'numpy' and result.record['n_triangles'] == 8
    outside = mask_from_mesh(model, _octahedron(center, radius), keep='outside', name='mined', basis='b',
                             method='numpy')
    np.testing.assert_array_equal(outside.mask, ~expected)
    vertices, faces = _octahedron(center, radius)
    flat = np.column_stack((np.full(len(faces), 3), faces)).ravel()
    np.testing.assert_array_equal(mask_from_mesh(model, (vertices, flat), keep='inside', name='s', basis='b',
                                                 method='numpy').mask, expected)
    with pytest.raises(ValueError, match='not closed'):
        mask_from_mesh(model, (vertices, faces[:-1]), keep='inside', name='s', basis='b', method='numpy')
    _assert_evidence(result)


def test_mask_from_mesh_pyvista_agrees_with_numpy():
    pytest.importorskip('pyvista')
    model = _block_model()
    mesh = _octahedron((55., 45., 30.), 32.)
    numpy_mask = mask_from_mesh(model, mesh, keep='inside', name='s', basis='b', method='numpy').mask
    vertices, faces = mesh
    mixed = faces.copy()
    mixed[::2] = mixed[::2, ::-1]
    for winding in (faces, faces[:, ::-1], mixed):                          # the result must not depend on winding
        for method in ('numpy', 'pyvista'):
            result = mask_from_mesh(model, (vertices, winding), keep='inside', name='s', basis='b', method=method)
            np.testing.assert_array_equal(result.mask, numpy_mask)
    assert mask_from_mesh(model, mesh, keep='inside', name='s', basis='b').record['method'] == 'pyvista'


class _Ring:
    def __init__(self, coords):
        self.coords = coords


class _Polygon:
    """Minimal shapely-like polygon (exterior + interiors)."""

    def __init__(self, exterior, interiors=()):
        self.exterior = _Ring(exterior)
        self.interiors = [_Ring(i) for i in interiors]


def test_licence_and_depletion_polygons():
    model = _block_model()
    x, y, z = model.cell_centers.T
    square = [(20, 20), (60, 20), (60, 60), (20, 60)]
    licence = licence_mask(model, square, basis='licence EL-1, 2026')
    np.testing.assert_array_equal(licence.mask, (x > 20) & (x < 60) & (y > 20) & (y < 60))
    assert licence.record['keep'] == 'inside' and licence.record['step'] == 'licence'
    holed = mask_from_polygons(model, _Polygon(square, [[(30, 30), (50, 30), (50, 50), (30, 50)]]), keep='inside',
                               name='licence', basis='b')
    np.testing.assert_array_equal(holed.mask, licence.mask & ~((x > 30) & (x < 50) & (y > 30) & (y < 50)))
    two = mask_from_polygons(model, [square, [(70, 0), (100, 0), (100, 30)]], keep='inside', name='l', basis='b')
    assert two.mask.sum() > licence.mask.sum() and two.record['n_polygons'] == 2
    depleted = depletion_mask(model, square, z_range=(30., None), basis='mined to 2025-12')
    np.testing.assert_array_equal(depleted.mask, ~(licence.mask & (z >= 30)))
    with pytest.raises(ValueError, match='z_range is required'):
        depletion_mask(model, square, z_range=None, basis='b')
    _assert_evidence(depleted)


# ---------------------------------------------------------------------------
# contiguity
# ---------------------------------------------------------------------------

def test_min_contiguous_volume_removes_small_islands_and_keeps_large_ones():
    model = _block_model((10, 10, 10), spacing=(2., 2., 2.))                # 8 m3 cells
    grid = np.zeros(model.resolution, dtype=bool)
    grid[1:4, 1:4, 1:4] = True                                              # 27 cells, 216 m3
    grid[8, 8, 8] = True                                                    # isolated cell
    grid[6, 1, 1] = grid[7, 2, 2] = True                                    # pair touching at a corner
    mask = grid.ravel()
    face = min_contiguous_volume(mask, model, volume_m3=16., connectivity='face')
    expected = np.zeros_like(grid)
    expected[1:4, 1:4, 1:4] = True
    np.testing.assert_array_equal(face.mask, expected.ravel())
    assert face.record['n_components'] == 4 and face.record['n_components_kept'] == 1
    assert face.record['removed_cells'] == 3 and face.record['kept_volume_m3'] == pytest.approx(216.)
    assert face.record['largest_removed_volume_m3'] == pytest.approx(8.)
    vertex = min_contiguous_volume(mask, model, volume_m3=16., connectivity=26)
    expected[6, 1, 1] = expected[7, 2, 2] = True                            # the corner pair is one 16 m3 group
    np.testing.assert_array_equal(vertex.mask, expected.ravel())
    assert vertex.record['connectivity'] == 'vertex' and vertex.record['comparison'] == 'component volume >= volume_m3'
    assert not min_contiguous_volume(mask, model, volume_m3=217., connectivity='face').mask.any()
    # accepts an RPEEEResult and weights cell volume by the modelled fraction
    half = _block_model((10, 10, 10), spacing=(2., 2., 2.), fraction=np.full(1000, 0.5))
    rpeee = from_mask(mask, step='cutoff', basis='b')
    halved = min_contiguous_volume(rpeee, half, volume_m3=108., connectivity='face')
    assert halved.mask.sum() == 27 and halved.record['kept_volume_m3'] == pytest.approx(108.)
    with pytest.raises(ValueError, match='connectivity'):
        min_contiguous_volume(mask, model, volume_m3=16., connectivity='diagonal')
    _assert_evidence(face)


# ---------------------------------------------------------------------------
# combine
# ---------------------------------------------------------------------------

def test_combine_ands_masks_and_merges_records():
    model = _quality_model()
    model.add_field('cu', np.array([0.6, 0.1, 0.8, 0.9, 0.7, 0.6]), unit='%')
    cutoff = apply_cutoff(model, CutoffRule('cu', '>=', 0.5, 'b'))
    quality = apply_quality_specs(model, [QualitySpec('foundry', {'sio2': (96.5, None)}, 1, 'as-mined')])
    licence = from_mask(np.array([True, True, True, True, False, True]), step='licence', basis='EL-1')
    result = combine(cutoff, quality, licence)
    np.testing.assert_array_equal(result.mask, cutoff.mask & quality.mask & licence.mask)
    np.testing.assert_array_equal(result.mask, [True, False, True, False, False, False])
    assert list(result.steps) == ['cutoff', 'quality', 'licence']
    assert result.record['operation'] == COMBINE_OPERATION
    assert [p['record']['step'] for p in result.record['parts']] == ['cutoff', 'quality', 'licence']
    assert result.record['parts'][0]['record']['value'] == 0.5
    np.testing.assert_array_equal(result.product_id, np.where(result.mask, quality.product_id, -1))
    assert result.record['products'] == ['foundry']
    twice = combine(result, quality)                                        # masked product_id still agrees
    np.testing.assert_array_equal(twice.product_id, result.product_id)
    assert twice.record['products'] == ['foundry']
    nested = combine(combine(cutoff, quality), licence)
    assert list(nested.steps) == list(result.steps) and nested.record == result.record
    again = combine(result, apply_cutoff(model, CutoffRule('sio2', '>=', 99., 'b')))
    assert list(again.steps) == ['cutoff', 'quality', 'licence', 'cutoff_2']
    assert again.record['parts'][-1]['steps'] == ['cutoff_2']
    item = _assert_evidence(result)
    assert item.payload['retained_cells'] == 2
    other = apply_quality_specs(model, [QualitySpec('glass', {'sio2': (99., None)}, 1, 'as-mined')])
    with pytest.raises(ValueError, match='product_id'):
        combine(quality, other)
    broken = RPEEEResult(mask=np.ones(6, bool), record={}, steps={'x': np.zeros(6, bool)})
    with pytest.raises(ValueError, match='logical AND'):
        combine(broken)
    with pytest.raises(ValueError, match='same number of cells'):
        combine(cutoff, from_mask(np.ones(3, bool), step='s', basis='b'))
    plain = combine(RPEEEResult(mask=np.ones(6, bool), record={'step': 'shell'}))
    assert list(plain.steps) == ['shell']


# ---------------------------------------------------------------------------
# a real geological model
# ---------------------------------------------------------------------------

def test_steps_on_a_gempy_block_model(dipping_model):
    from gempy_plugins.property_estimation.block_model import BlockModel
    model = BlockModel.from_geo_model(dipping_model)
    z = model.cell_centers[:, 2]
    model.add_field('grade', (z - z.min()) / np.ptp(z), unit='g/t')
    cutoff = apply_cutoff(model, CutoffRule('grade', '>=', 0.5, 'test rule'))
    contiguity = min_contiguous_volume(cutoff, model, volume_m3=model.cell_volume, connectivity='face')
    result = combine(cutoff, contiguity)
    np.testing.assert_array_equal(result.mask, cutoff.mask)                 # one slab, nothing removed
    assert result.record['parts'][1]['record']['n_components'] == 1


# ---------------------------------------------------------------------------
# house rules: no numeric defaults, required thresholds, import hygiene
# ---------------------------------------------------------------------------

RPEEE_MODULES = [
    'gempy_plugins.wip.resource_reporting.rpeee',
    'gempy_plugins.wip.resource_reporting.rpeee.cutoff',
    'gempy_plugins.wip.resource_reporting.rpeee.quality_spec',
    'gempy_plugins.wip.resource_reporting.rpeee.shapes',
]


@pytest.mark.parametrize('module_name', RPEEE_MODULES)
def test_rpeee_signatures_have_no_numeric_defaults(module_name):
    module = importlib.import_module(module_name)
    checked = 0
    for name, obj in vars(module).items():
        if getattr(obj, '__module__', None) != module.__name__:
            continue
        functions = [obj] if inspect.isfunction(obj) else [
            f for f in vars(obj).values() if inspect.isfunction(f)] if inspect.isclass(obj) else []
        for function in functions:
            checked += 1
            for parameter in inspect.signature(function).parameters.values():
                default = parameter.default
                assert isinstance(default, bool) or not isinstance(default, (int, float)), \
                    f"{module_name}.{function.__qualname__}({parameter.name}={default!r})"
    assert checked


def _no_default(function, *names):
    parameters = inspect.signature(function).parameters
    return all(parameters[name].default is inspect.Parameter.empty for name in names)


def test_rpeee_thresholds_are_required():
    assert _no_default(CutoffRule, 'variable', 'op', 'value', 'basis')
    assert _no_default(QualitySpec, 'product', 'limits', 'priority', 'basis')
    assert _no_default(min_contiguous_volume, 'volume_m3', 'connectivity')
    assert _no_default(mask_from_surface, 'surface', 'keep', 'name', 'basis')
    assert _no_default(mask_from_mesh, 'mesh', 'keep', 'name', 'basis')
    assert _no_default(mask_from_polygons, 'polygons', 'keep', 'name', 'basis')
    assert _no_default(depletion_mask, 'z_range', 'basis')
    assert _no_default(licence_mask, 'basis')
    assert _no_default(from_mask, 'step', 'basis')


def test_rpeee_imports_without_optional_dependencies():
    # Gate 2: pit_shell is re-exported from rpeee/__init__ (the Wave 2 C3/C4 isolation rule has ended)
    code = ("import sys\n"
            "import gempy_plugins.wip.resource_reporting.rpeee as rpeee\n"
            "assert rpeee.compute_pit_shell.__module__.endswith('rpeee.pit_shell')\n"
            "print(sorted(m for m in ('pandas', 'pyvista', 'matplotlib', 'gstools', 'approvaltests', "
            "'gempy_probability', 'mmgpy') if m in sys.modules))\n")
    result = subprocess.run([sys.executable, '-c', code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-3000:]
    assert result.stdout.strip().splitlines()[-1] == '[]'
