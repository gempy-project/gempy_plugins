"""Tests for ``extrapolation`` (B2): analytical slab and hole-grid cases.

Block models are built by direct construction (DESIGN.md "Wave 1 cross-package rule").
Hole coordinates sit on cell boundaries and samples sit at every cell-centre level, so
the nearest-sample distance of a cell is its horizontal distance to the nearest hole
and no cell centre lies exactly on a threshold radius or a hull face.
"""
import json
import math

import numpy as np
import pytest

from gempy_plugins.property_estimation.block_model import BlockModel
from gempy_plugins.wip.resource_reporting import extrapolation
from gempy_plugins.wip.resource_reporting.contracts import REPORT_ITEM_IDS, Category
from gempy_plugins.wip.resource_reporting.extrapolation import (
    ExtrapolationReport, assess_extrapolation, max_distance_by_category, nearest_sample_distance)
from gempy_plugins.wip.resource_reporting.spacing import nominal_spacing


def slab(extent, resolution, *, lith=None):
    """Flat BlockModel with a 0/1 volume fraction for domain (1, 0) (C order, z fastest)."""
    extent = tuple(float(e) for e in extent)
    resolution = tuple(int(r) for r in resolution)
    lo, hi = np.array(extent[0::2]), np.array(extent[1::2])
    step = (hi - lo) / np.array(resolution)
    axes = [lo[i] + step[i] * (np.arange(resolution[i]) + .5) for i in range(3)]
    centers = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
    n_cells = len(centers)
    lith = np.ones(n_cells, int) if lith is None else lith
    fraction = {(int(k), 0): (lith == k).astype(float) for k in np.unique(lith)}
    return BlockModel(extent=extent, resolution=resolution, cell_centers=centers, cell_volume=float(np.prod(step)),
                      lith=lith, fault=np.zeros(n_cells, int), volume_fraction=fraction)


def vertical_holes(collars_xy, z_levels):
    return np.array([[x, y, z] for x, y in collars_xy for z in z_levels], dtype=float)


# ---------------------------------------------------------------------------
# single vertical hole in a slab: cylinder of radius r
# ---------------------------------------------------------------------------

L, H = 200., 20.
SLAB_RES = (100, 100, 4)                       # dx = dy = 2 m, dz = 5 m
Z_CENTRES = (2.5, 7.5, 12.5, 17.5)


def test_single_vertical_hole_proportion_is_one_minus_cylinder_fraction():
    model = slab((0, L, 0, L, 0, H), SLAB_RES)
    hole = vertical_holes([(60., 100.)], Z_CENTRES)
    spacing, factor = 25., 1.2
    radius = spacing * factor                     # 30 m; no centre at exactly 30 m (odd offsets)
    density = 1. + model.cell_centers[:, 0] / L   # linear in x: 1.3 t/m3 mean over the disc, 1.5 over the slab
    report = assess_extrapolation(model, hole, np.ones(model.n_cells, bool), basis='distance',
                                  nominal_spacing=spacing, factor=factor, density=density)

    disc = math.pi * radius ** 2
    tolerance = 2 * math.pi * radius * 2. / L ** 2          # perimeter band of one cell width
    assert report.proportion_volume == pytest.approx(1 - disc / L ** 2, abs=tolerance)
    assert report.proportion_tonnes == pytest.approx(1 - disc * 1.3 / (L ** 2 * 1.5), abs=tolerance)
    assert report.proportion_tonnes > report.proportion_volume           # denser material sits away from the hole
    # farthest cell centre: (199, 1) from the hole at (60, 100)
    assert report.max_distance == pytest.approx(math.hypot(139., 99.), rel=1e-12)
    assert report.metadata['threshold_distance_m'] == pytest.approx(radius)
    assert report.extrapolated_mask.dtype == bool and report.extrapolated_mask.shape == (model.n_cells,)
    assert report.metadata['metric_evaluation'] == 'kd_tree' and report.metadata['density_source'] == 'argument'


def test_single_vertical_hole_constant_density_tonnes_equal_volume_share():
    model = slab((0, L, 0, L, 0, H), SLAB_RES)
    hole = vertical_holes([(100., 100.)], Z_CENTRES)
    report = assess_extrapolation(model, hole, np.ones(model.n_cells, bool), basis='distance',
                                  nominal_spacing=30., factor=1., density=2.6)
    assert report.proportion_tonnes == pytest.approx(report.proportion_volume, rel=1e-12)
    assert report.max_distance == pytest.approx(99. * math.sqrt(2), rel=1e-12)
    assert report.metadata['mask_tonnes'] == pytest.approx(L * L * H * 2.6)


def test_mask_restricts_cells_and_extrapolated_mask_is_subset():
    model = slab((0, L, 0, L, 0, H), SLAB_RES)
    hole = vertical_holes([(100., 100.)], Z_CENTRES)
    mask = model.cell_centers[:, 0] < 100.        # west half only
    report = assess_extrapolation(model, hole, mask, basis='distance', nominal_spacing=30., factor=1., density=1.)
    assert not report.extrapolated_mask[~mask].any()
    assert report.metadata['n_mask_cells'] == int(mask.sum())
    full = assess_extrapolation(model, hole, np.ones(model.n_cells, bool), basis='distance', nominal_spacing=30.,
                                factor=1., density=1.)
    assert report.proportion_volume == pytest.approx(full.proportion_volume, rel=1e-12)   # symmetric about x=100


# ---------------------------------------------------------------------------
# regular 3 x 3 hole grid at spacing s with margin m
# ---------------------------------------------------------------------------

S, M, K = 50., 40., 3
WIDTH = (K - 1) * S + 2 * M                   # 180 m
GRID_RES = (180, 180, 2)                      # 1 m cells in plan, cell centres at half-integers
GRID_Z = (2.5, 7.5)
GRID_COLLARS = [(M + i * S, M + j * S) for i in range(K) for j in range(K)]
# grid tolerance: a half-cell band (dx = 1 m) around the perimeter of K * K discs of radius 20 m
GRID_TOL = K * K * math.pi * 20. * 1. / WIDTH ** 2


@pytest.fixture(scope='module')
def grid_model():
    return slab((0, WIDTH, 0, WIDTH, 0, 10), GRID_RES)


def _oracle_nearest(model, samples, matrix=None):
    """Dense numpy oracle: min over samples of |lag @ matrix| (matrix maps rows of lags)."""
    lags = model.cell_centers[:, None, :] - samples[None, :, :]
    if matrix is not None:
        lags = lags @ matrix
    return np.linalg.norm(lags, axis=-1).min(axis=1)


def test_regular_grid_known_max_distance_and_proportion(grid_model):
    samples = vertical_holes(GRID_COLLARS, GRID_Z)
    factor = .4                                    # r = 20 m < s/2: disjoint discs, all inside the margin
    radius = factor * S
    report = assess_extrapolation(grid_model, samples, np.ones(grid_model.n_cells, bool), basis='distance',
                                  nominal_spacing=S, factor=factor, density=2.7)
    expected = 1 - K * K * math.pi * radius ** 2 / WIDTH ** 2
    assert report.proportion_volume == pytest.approx(expected, abs=GRID_TOL)
    assert report.proportion_tonnes == pytest.approx(report.proportion_volume, rel=1e-12)
    np.testing.assert_array_equal(report.extrapolated_mask, _oracle_nearest(grid_model, samples) > radius)
    # m > s/2, so the corner cell centre (0.5, 0.5) is the farthest point from any hole
    assert report.max_distance == pytest.approx(math.sqrt(2) * (M - .5), rel=1e-12)


def test_regular_grid_spacing_result_is_accepted_and_recorded(grid_model):
    samples = vertical_holes(GRID_COLLARS, GRID_Z)
    spacing = nominal_spacing(np.array([[x, y, 10.] for x, y in GRID_COLLARS]), method='nearest_neighbour_median',
                              plane='xy')
    assert spacing.nominal_spacing == pytest.approx(S)
    report = assess_extrapolation(grid_model, samples, np.ones(grid_model.n_cells, bool), basis='distance',
                                  nominal_spacing=spacing, factor=.4, density=1.)
    assert report.nominal_spacing == pytest.approx(S)
    assert report.metadata['spacing_method'] == 'nearest_neighbour_median'


def test_regular_grid_hull_proportion_is_exact(grid_model):
    samples = vertical_holes(GRID_COLLARS, (0., 5., 10.))      # holes span the slab top to bottom
    report = assess_extrapolation(grid_model, samples, np.ones(grid_model.n_cells, bool), basis='hull',
                                  nominal_spacing=None, factor=None, density=2.)
    inner = (K - 1) * S
    assert report.proportion_volume == pytest.approx(1 - inner ** 2 / WIDTH ** 2, rel=1e-12)
    assert report.proportion_tonnes == pytest.approx(report.proportion_volume, rel=1e-12)
    assert report.metadata['hull_degenerate'] is False
    assert report.max_distance == pytest.approx(math.hypot(M - .5, M - .5, 2.5), rel=1e-12)
    xy = grid_model.cell_centers[:, :2]
    outside = ~((xy > M) & (xy < M + inner)).all(axis=1)
    np.testing.assert_array_equal(report.extrapolated_mask, outside)


def test_hull_is_unchanged_by_a_linear_metric(grid_model):
    samples = vertical_holes(GRID_COLLARS, (0., 5., 10.))
    mask = np.ones(grid_model.n_cells, bool)
    plain = assess_extrapolation(grid_model, samples, mask, basis='hull', nominal_spacing=None, factor=None,
                                 density=1.)
    scaled = assess_extrapolation(grid_model, samples, mask, basis='hull', nominal_spacing=None, factor=None,
                                  density=1., metric=lambda lags: np.asarray(lags) * [1., 2., 1.])
    np.testing.assert_array_equal(plain.extrapolated_mask, scaled.extrapolated_mask)
    assert scaled.max_distance > plain.max_distance


# ---------------------------------------------------------------------------
# anisotropic metric: ellipses of area pi r^2 / det
# ---------------------------------------------------------------------------

def test_axis_aligned_anisotropic_metric(grid_model):
    samples = vertical_holes(GRID_COLLARS, GRID_Z)
    radius = 20.
    metric = lambda lags: np.asarray(lags) * [1., 2., 1.]          # y lags count double: semi-axes r and r/2
    report = assess_extrapolation(grid_model, samples, np.ones(grid_model.n_cells, bool), basis='distance',
                                  nominal_spacing=S, factor=radius / S, density=1., metric=metric)
    expected = 1 - K * K * math.pi * radius * (radius / 2) / WIDTH ** 2
    assert report.proportion_volume == pytest.approx(expected, abs=GRID_TOL)
    assert report.max_distance == pytest.approx(math.sqrt(5) * (M - .5), rel=1e-12)
    oracle = _oracle_nearest(grid_model, samples, np.diag([1., 2., 1.]))
    np.testing.assert_array_equal(report.extrapolated_mask, oracle > radius)
    assert report.metadata['distance'] == 'variogram-isometrised'
    assert report.metadata['metric_evaluation'] == 'linear_map'


def test_identity_metric_matches_euclidean(grid_model):
    samples = vertical_holes(GRID_COLLARS, GRID_Z)
    mask = np.ones(grid_model.n_cells, bool)
    kwargs = dict(basis='distance', nominal_spacing=S, factor=.4, density=1.)
    plain = assess_extrapolation(grid_model, samples, mask, **kwargs)
    identity = assess_extrapolation(grid_model, samples, mask, metric=lambda lags: np.asarray(lags), **kwargs)
    np.testing.assert_array_equal(plain.extrapolated_mask, identity.extrapolated_mask)
    assert identity.max_distance == pytest.approx(plain.max_distance, rel=1e-12)


def test_rotated_nonsymmetric_metric_matches_dense_oracle(grid_model):
    samples = vertical_holes(GRID_COLLARS, GRID_Z)
    angle = math.radians(30.)
    rotation = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    matrix = np.eye(3)
    matrix[:2, :2] = rotation @ np.diag([1., 2.])                   # not symmetric, det 2
    assert not np.allclose(matrix, matrix.T)
    metric = lambda lags: np.asarray(lags) @ matrix
    radius = 20.                                                    # largest semi-axis r / 1 = 20 < s/2
    report = assess_extrapolation(grid_model, samples, np.ones(grid_model.n_cells, bool), basis='distance',
                                  nominal_spacing=S, factor=radius / S, density=1., metric=metric)
    oracle = _oracle_nearest(grid_model, samples, matrix)
    assert report.max_distance == pytest.approx(oracle.max(), rel=1e-12)
    np.testing.assert_array_equal(report.extrapolated_mask, oracle > radius)
    expected = 1 - K * K * math.pi * radius ** 2 / 2. / WIDTH ** 2
    assert report.proportion_volume == pytest.approx(expected, abs=GRID_TOL)


def test_nonlinear_metric_uses_chunked_pairwise_path(grid_model, monkeypatch):
    monkeypatch.setattr(extrapolation, '_PAIRWISE_CHUNK_LAGS', 1000)
    samples = vertical_holes(GRID_COLLARS, GRID_Z)
    metric = lambda lags: np.sign(lags) * np.abs(lags) ** 1.5
    distance = nearest_sample_distance(grid_model.cell_centers[::97], samples, metric=metric)
    lags = grid_model.cell_centers[::97, None, :] - samples[None]
    oracle = np.linalg.norm(np.sign(lags) * np.abs(lags) ** 1.5, axis=-1).min(axis=1)
    np.testing.assert_allclose(distance, oracle, rtol=1e-12)
    small = slab((0, 20, 0, 20, 0, 10), (10, 10, 2))
    report = assess_extrapolation(small, vertical_holes([(10., 10.)], GRID_Z), np.ones(small.n_cells, bool),
                                  basis='distance', nominal_spacing=5., factor=2., density=1., metric=metric)
    assert report.metadata['metric_evaluation'] == 'pairwise'


def test_gstools_isometrize_wrapper_matches_oracle(grid_model):
    gs = pytest.importorskip('gstools')
    model = gs.Gaussian(dim=3, var=1., len_scale=[30., 15., 10.], angles=[.4, 0., 0.])
    metric = lambda lags: model.isometrize(np.asarray(lags).T).T
    samples = vertical_holes(GRID_COLLARS, GRID_Z)
    cells = grid_model.cell_centers[::53]
    distance = nearest_sample_distance(cells, samples, metric=metric)
    lags = (cells[:, None, :] - samples[None]).reshape(-1, 3)
    oracle = np.linalg.norm(model.isometrize(lags.T), axis=0).reshape(len(cells), len(samples)).min(axis=1)
    np.testing.assert_allclose(distance, oracle, rtol=1e-10)


# ---------------------------------------------------------------------------
# degenerate hull, categories, validation, evidence
# ---------------------------------------------------------------------------

def test_single_hole_hull_is_degenerate_and_everything_is_extrapolated():
    model = slab((0, 20, 0, 20, 0, 10), (10, 10, 2))
    with pytest.warns(UserWarning, match='degenerate'):
        report = assess_extrapolation(model, vertical_holes([(10., 10.)], (0., 5., 10.)),
                                      np.ones(model.n_cells, bool), basis='hull', nominal_spacing=None, factor=None,
                                      density=1.)
    assert report.metadata['hull_degenerate'] is True
    assert report.proportion_tonnes == 1. and report.extrapolated_mask.all()
    assert 'do not span a volume' in report.basis_text


def test_max_distance_by_category(grid_model):
    samples = vertical_holes(GRID_COLLARS, GRID_Z)
    oracle = _oracle_nearest(grid_model, samples)
    category = np.where(oracle <= 10., Category.MEASURED.code,
                        np.where(oracle <= 25., Category.INDICATED.code, Category.INFERRED.code)).astype(np.int8)
    result = max_distance_by_category(grid_model, samples, category)
    assert list(result) == [Category.MEASURED, Category.INDICATED, Category.INFERRED]
    assert result[Category.MEASURED] <= 10. < result[Category.INDICATED] <= 25. < result[Category.INFERRED]
    assert result[Category.INFERRED] == pytest.approx(math.sqrt(2) * (M - .5), rel=1e-12)
    with pytest.raises(ValueError, match='Category codes'):
        max_distance_by_category(grid_model, samples, np.full(grid_model.n_cells, 7))


def test_validation_errors():
    model = slab((0, 20, 0, 20, 0, 10), (10, 10, 2))
    samples = vertical_holes([(10., 10.)], GRID_Z)
    mask = np.ones(model.n_cells, bool)
    with pytest.raises(ValueError, match='density is required'):
        assess_extrapolation(model, samples, mask, basis='distance', nominal_spacing=5., factor=1.)
    with pytest.raises(ValueError, match='nominal_spacing is required'):
        assess_extrapolation(model, samples, mask, basis='distance', nominal_spacing=None, factor=1., density=1.)
    with pytest.raises(ValueError, match='factor is required'):
        assess_extrapolation(model, samples, mask, basis='distance', nominal_spacing=5., factor=None, density=1.)
    with pytest.raises(ValueError, match='positive'):
        assess_extrapolation(model, samples, mask, basis='distance', nominal_spacing=5., factor=0., density=1.)
    with pytest.raises(ValueError, match="basis='hull' uses no spacing"):
        assess_extrapolation(model, samples, mask, basis='hull', nominal_spacing=5., factor=1., density=1.)
    with pytest.raises(ValueError, match='basis must be one of'):
        assess_extrapolation(model, samples, mask, basis='buffer', nominal_spacing=5., factor=1., density=1.)
    with pytest.raises(ValueError, match='boolean'):
        assess_extrapolation(model, samples, mask.astype(int), basis='distance', nominal_spacing=5., factor=1.,
                             density=1.)
    with pytest.raises(ValueError, match=r'\(n, 3\)'):
        assess_extrapolation(model, samples, mask, basis='distance', nominal_spacing=5., factor=1., density=1.,
                             metric=lambda lags: np.asarray(lags).T)
    density = np.ones(model.n_cells)
    density[3] = np.nan
    with pytest.raises(ValueError, match='NaN'):
        assess_extrapolation(model, samples, mask, basis='distance', nominal_spacing=5., factor=1., density=density)
    # NaN density outside the mask is irrelevant
    mask[3] = False
    assess_extrapolation(model, samples, mask, basis='distance', nominal_spacing=5., factor=1., density=density)


def test_empty_mask_gives_nan_proportions():
    model = slab((0, 20, 0, 20, 0, 10), (10, 10, 2))
    with pytest.warns(UserWarning, match='no tonnes'):
        report = assess_extrapolation(model, vertical_holes([(10., 10.)], GRID_Z), np.zeros(model.n_cells, bool),
                                      basis='distance', nominal_spacing=5., factor=1., density=1.)
    assert math.isnan(report.proportion_tonnes) and math.isnan(report.max_distance)
    assert len(report.to_evidence()) == 2


def test_to_evidence_ids_order_and_json(grid_model):
    samples = vertical_holes(GRID_COLLARS, GRID_Z)
    report = assess_extrapolation(grid_model, samples, np.ones(grid_model.n_cells, bool), basis='distance',
                                  nominal_spacing=S, factor=.4, density=2.7)
    items = report.to_evidence()
    assert tuple(item.item_id for item in items) == REPORT_ITEM_IDS['extrapolation.ExtrapolationReport']
    assert items[0].payload['proportion_tonnes'] == report.proportion_tonnes
    assert items[0].payload['basis_text'] == report.basis_text
    assert items[1].payload['max_distance_m'] == report.max_distance
    for item in items:
        text = json.dumps(item.to_dict())
        assert 'extrapolated_mask' not in text
    assert isinstance(report, ExtrapolationReport)


def test_dipping_model_smoke(dipping_model):
    from .verify_helper import tiny_drillholes
    grid = dipping_model.grid.regular_grid
    raw = dipping_model.solutions.raw_arrays
    lith = np.asarray(raw.lith_block).ravel().astype(int)
    fault = np.asarray(raw.fault_block).ravel().astype(int) if raw.fault_block is not None else np.zeros_like(lith)
    keys = sorted(set(zip(lith.tolist(), fault.tolist())))
    extent = tuple(float(e) for e in grid.extent)
    step = (np.array(extent[1::2]) - np.array(extent[0::2])) / np.array(grid.resolution)
    model = BlockModel(extent=extent, resolution=tuple(int(r) for r in grid.resolution), cell_centers=grid.values,
                       cell_volume=float(np.prod(step)), lith=lith, fault=fault,
                       volume_fraction={k: ((lith == k[0]) & (fault == k[1])).astype(float) for k in keys})
    holes = tiny_drillholes(seed=0)
    mask = lith == lith.max()
    for basis, spacing, factor in (('distance', 20., 1.), ('hull', None, None)):
        report = assess_extrapolation(model, holes['xyz_mid'], mask, basis=basis, nominal_spacing=spacing,
                                      factor=factor, density=2.7)
        assert 0. <= report.proportion_tonnes <= 1. and not report.extrapolated_mask[~mask].any()
        assert report.max_distance > 0.


def test_domain_restricts_tonnes_and_extrapolated_distance_is_reported():
    """Integration additions (Gate 1): ``domain=`` keyword and ``max_distance_extrapolated_m``."""
    centers = np.column_stack(((np.arange(4) + .5) * 10., np.full(4, 5.), np.full(4, 5.)))
    model = BlockModel(extent=(0, 40, 0, 10, 0, 10), resolution=(4, 1, 1), cell_centers=centers, cell_volume=1000.,
                       lith=np.array([1, 1, 2, 2]), fault=np.zeros(4, int),
                       volume_fraction={(1, 0): np.array([1., .5, 0., 0.]), (2, 0): np.array([0., .5, 1., 1.])})
    sample = centers[:1]
    everything = np.ones(4, bool)
    kwargs = dict(basis='distance', nominal_spacing=5., factor=1., density=2.)
    all_material = assess_extrapolation(model, sample, everything, **kwargs)
    assert all_material.proportion_tonnes == pytest.approx(3 / 4)
    assert all_material.metadata['domain'] == 'all'
    upper = assess_extrapolation(model, sample, everything, domain=(1, 0), **kwargs)
    assert upper.proportion_tonnes == pytest.approx(.5 / 1.5) and upper.proportion_volume == pytest.approx(.5 / 1.5)
    assert upper.metadata['mask_tonnes'] == pytest.approx(1.5 * 1000. * 2.)
    assert upper.metadata['domain'] == [[1, 0]]
    assert all_material.metadata['max_distance_extrapolated_m'] == pytest.approx(30.)
    near = assess_extrapolation(model, sample, np.array([True, True, False, False]), **kwargs)
    assert near.metadata['max_distance_extrapolated_m'] == pytest.approx(10.)
    none = assess_extrapolation(model, sample, np.array([True, False, False, False]), **kwargs)
    assert math.isnan(none.metadata['max_distance_extrapolated_m'])
    clause, _ = upper.to_evidence()
    assert clause.payload['max_distance_extrapolated_m'] == pytest.approx(30.)
    assert clause.payload['domain'] == [[1, 0]]
