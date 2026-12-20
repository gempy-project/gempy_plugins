"""Tests for ``spacing`` (B2): nominal and local drill spacing on known hole patterns."""
import json
import math

import numpy as np
import pytest

from gempy_plugins.property_estimation.block_model import BlockModel
from gempy_plugins.property_estimation.conditioning_data import ConditioningData
from gempy_plugins.wip.resource_reporting.contracts import REPORT_ITEM_IDS
from gempy_plugins.wip.resource_reporting.spacing import (
    SpacingResult, hole_reference_points, local_spacing, nominal_spacing)


def pattern(sx, sy, nx, ny, *, z=None, seed=None):
    """Rectangular ``nx x ny`` pattern; ``z`` varies per hole when ``seed`` is set (pierce points)."""
    xy = np.array([(i * sx, j * sy) for i in range(nx) for j in range(ny)], dtype=float)
    zz = np.full(len(xy), 0. if z is None else z)
    if seed is not None:
        zz = np.random.default_rng(seed).uniform(-50., 50., len(xy))
    return np.column_stack([xy, zz])


def block_model(extent, resolution, fraction=True):
    lo, hi = np.array(extent[0::2], float), np.array(extent[1::2], float)
    step = (hi - lo) / np.array(resolution)
    axes = [lo[i] + step[i] * (np.arange(resolution[i]) + .5) for i in range(3)]
    centers = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
    n = len(centers)
    volume_fraction = {(1, 0): np.ones(n)} if fraction else {}
    return BlockModel(extent=tuple(extent), resolution=tuple(resolution), cell_centers=centers,
                      cell_volume=float(np.prod(step)), lith=np.ones(n, int), fault=np.zeros(n, int),
                      volume_fraction=volume_fraction)


@pytest.mark.parametrize('method', ['nearest_neighbour_median', 'nearest_neighbour_mean', 'voronoi_area'])
def test_square_pattern_gives_its_spacing(method):
    result = nominal_spacing(pattern(25., 25., 5, 4), method=method, plane='xy')
    assert result.nominal_spacing == pytest.approx(25., rel=1e-12)
    np.testing.assert_allclose(result.per_hole, 25.)
    assert result.method == method and result.metadata['plane'] == 'xy'


def test_rectangular_pattern_nearest_neighbour_vs_voronoi():
    holes = pattern(40., 10., 5, 6)
    assert nominal_spacing(holes, method='nearest_neighbour_median', plane='xy').nominal_spacing == pytest.approx(10.)
    voronoi = nominal_spacing(holes, method='voronoi_area', plane='xy')
    assert voronoi.nominal_spacing == pytest.approx(20., rel=1e-12)          # sqrt(40 * 10)
    assert voronoi.metadata['n_interior_holes'] == (5 - 2) * (6 - 2)


def test_plane_projection_ignores_the_dropped_axis():
    holes = pattern(30., 30., 4, 4, seed=1)                               # pierce points at varied z
    plan = nominal_spacing(holes, method='nearest_neighbour_median', plane='xy')
    assert plan.nominal_spacing == pytest.approx(30.)
    spatial = nominal_spacing(holes, method='nearest_neighbour_median', plane=None)
    assert spatial.nominal_spacing > 30.
    assert spatial.metadata['point_dimension'] == 3
    # a vertical section of a fence of holes along x
    section = np.column_stack([np.arange(5) * 15., np.zeros(5), np.full(5, -20.)])
    assert nominal_spacing(section, method='nearest_neighbour_mean', plane='xz').nominal_spacing == pytest.approx(15.)


def test_nominal_spacing_validation():
    holes = pattern(25., 25., 3, 3)
    with pytest.raises(ValueError, match='method must be one of'):
        nominal_spacing(holes, method='kriging', plane='xy')
    with pytest.raises(ValueError, match='plane must be one of'):
        nominal_spacing(holes, method='nearest_neighbour_median', plane='zx')
    with pytest.raises(ValueError, match='at least two holes'):
        nominal_spacing(holes[:1], method='nearest_neighbour_median')
    with pytest.raises(ValueError, match='coincide'):
        nominal_spacing(np.vstack([holes, holes[:1]]), method='nearest_neighbour_median', plane='xy')
    with pytest.raises(ValueError, match='projection plane'):
        nominal_spacing(holes, method='voronoi_area', plane=None)
    with pytest.raises(ValueError, match='no interior hole'):
        nominal_spacing(pattern(25., 25., 2, 2), method='voronoi_area', plane='xy')
    with pytest.raises(ValueError, match='collinear'):
        nominal_spacing(pattern(25., 25., 5, 1), method='voronoi_area', plane='xy')


def test_local_spacing_on_a_square_pattern():
    holes = pattern(20., 20., 3, 3) + [10., 10., 0.]                       # holes at 10, 30, 50 m
    model = block_model((0, 60, 0, 60, -5, 5), (6, 6, 1))                  # cell centres at 5, 15, ..., 55
    nearest = local_spacing(model, holes, n_holes=1, plane='xy')
    np.testing.assert_allclose(nearest, 5. * math.sqrt(2))                 # every centre is a half-cell diagonal away
    four = local_spacing(model, holes, n_holes=4, plane='xy').reshape(6, 6)
    # centre (25, 25): holes at distances sqrt(50) (one), sqrt(250) (two), sqrt(450) (one)
    expected = (math.sqrt(50) + 2 * math.sqrt(250) + math.sqrt(450)) / 4
    assert four[2, 2] == pytest.approx(expected, rel=1e-12)
    # 3-D distances include the z offset
    lifted = local_spacing(model, holes + [0., 0., 10.], n_holes=1, plane=None)
    np.testing.assert_allclose(lifted, math.sqrt(50 + 100))


def test_local_spacing_nan_outside_modelled_material_and_validation():
    holes = pattern(20., 20., 3, 3)
    model = block_model((0, 40, 0, 40, -5, 5), (4, 4, 1))
    model.volume_fraction[(1, 0)][:3] = 0.
    spacing = local_spacing(model, holes, n_holes=2, plane='xy')
    assert np.isnan(spacing[:3]).all() and np.isfinite(spacing[3:]).all()
    no_fraction = block_model((0, 40, 0, 40, -5, 5), (4, 4, 1), fraction=False)
    assert np.isfinite(local_spacing(no_fraction, holes, n_holes=2, plane='xy')).all()
    with pytest.raises(ValueError, match='exceeds'):
        local_spacing(model, holes, n_holes=10, plane='xy')
    with pytest.raises(ValueError, match='positive integer'):
        local_spacing(model, holes, n_holes=0, plane='xy')
    with pytest.raises(ValueError, match='positive integer'):
        local_spacing(model, holes, n_holes=2.5, plane='xy')


def test_hole_reference_points_from_samples(drillhole_table):
    table = drillhole_table
    xyz = table['xyz_mid']
    samples = ConditioningData(xyz[:, 0], xyz[:, 1], xyz[:, 2], table['grade'])
    with pytest.raises(ValueError, match='hole_id is required'):
        hole_reference_points(samples, point='top')
    samples = ConditioningData(xyz[:, 0], xyz[:, 1], xyz[:, 2], table['grade'], hole_id=table['hole_id'])
    ids, top = hole_reference_points(samples, point='top')
    assert list(ids) == ['DH01', 'DH02', 'DH03', 'DH04']
    np.testing.assert_allclose(top, table['collar'] - [0., 0., 5.])         # first sample midpoint below collar
    _, bottom = hole_reference_points(samples, point='bottom')
    np.testing.assert_allclose(bottom[:, 2], 5.)
    _, mean = hole_reference_points(samples, point='mean')
    np.testing.assert_allclose(mean[:, 2], 50.)
    # pierce point of the roof of logged domain 2 (z < 40): the shallowest sample inside it
    _, pierce = hole_reference_points(samples, point='top', mask=table['logged_domain'] == 2)
    np.testing.assert_allclose(pierce[:, 2], 35.)
    spacing = nominal_spacing(pierce, method='nearest_neighbour_median', plane='xy')
    assert spacing.nominal_spacing == pytest.approx(math.hypot(20., 20.))
    with pytest.raises(ValueError, match='point must be one of'):
        hole_reference_points(samples, point='collar')


def test_spacing_result_to_evidence():
    result = nominal_spacing(pattern(25., 25., 4, 4), method='voronoi_area', plane='xy')
    items = result.to_evidence()
    assert [item.item_id for item in items] == list(REPORT_ITEM_IDS['spacing.SpacingResult'])
    payload = items[0].payload
    assert payload['nominal_spacing_m'] == pytest.approx(25.) and payload['n_holes'] == 16
    assert payload['method'] == 'voronoi_area'
    json.dumps(items[0].to_dict())
    assert isinstance(result, SpacingResult)
    built = SpacingResult(method='site_layout', nominal_spacing=30., per_hole=np.array([30., 30.]))
    assert 'projection not recorded' in built.to_evidence()[0].summary
