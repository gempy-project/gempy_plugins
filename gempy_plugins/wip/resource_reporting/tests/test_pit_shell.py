"""Tests for the constraining shell (rpeee/pit_shell.py, owner C4).

The oracle is an exhaustive enumeration of every closed set (a closed set is a depth
per column, because the vertical neighbour is always in the slope cone), with closure
checked against the slope-cone relation evaluated directly from the geometry, not from
the module's precedence pattern.
"""
import dataclasses
import importlib
import inspect
import itertools
import json
import math

import numpy as np
import pytest

from gempy_plugins.wip.resource_reporting.contracts import REPORT_ITEM_IDS, RPEEEResult
from gempy_plugins.wip.resource_reporting.rpeee import pit_shell
from gempy_plugins.wip.resource_reporting.rpeee.pit_shell import (
    BlockValue, EconomicParameters, block_value, compute_pit_shell, nested_shells, precedence_pattern)


# ---------------------------------------------------------------------------
# helpers (independent of the module under test)
# ---------------------------------------------------------------------------

def _block_model(resolution, cell_size, *, grade=None, density=None, air=None):
    from gempy_plugins.property_estimation.block_model import BlockModel
    nx, ny, nz = resolution
    dx, dy, dz = cell_size
    i, j, k = np.indices(resolution).reshape(3, -1)
    centers = np.stack([(i + .5) * dx, (j + .5) * dy, (k + .5) * dz], axis=1)
    n = nx * ny * nz
    material = np.ones(n) if air is None else (~air).astype(float)
    model = BlockModel(extent=(0, nx * dx, 0, ny * dy, 0, nz * dz), resolution=tuple(resolution),
                       cell_centers=centers, cell_volume=dx * dy * dz, lith=np.where(material > 0, 1, 0),
                       fault=np.zeros(n, dtype=int), volume_fraction={(1, 0): material})
    if air is not None:
        model.masks['above_topography'] = air.copy()
    if grade is not None:
        model.add_field('cu', grade, unit='%')
    if density is not None:
        model.set_density(density, basis='dry')
    return model


def _slope(slopes, azimuth):
    """Independent circular linear interpolation of slope sectors (degrees)."""
    if isinstance(slopes, (int, float)):
        return float(slopes)
    pairs = sorted((az % 360, s) for az, s in (slopes.items() if isinstance(slopes, dict) else slopes))
    azimuth %= 360
    extended = [(az - 360, s) for az, s in pairs] + pairs + [(az + 360, s) for az, s in pairs]
    for (a0, s0), (a1, s1) in zip(extended, extended[1:]):
        if a0 <= azimuth <= a1:
            return s0 + (s1 - s0) * (azimuth - a0) / (a1 - a0)
    raise AssertionError


def _in_cone(offset_m, slopes):
    hx, hy, hz = offset_m
    if hz <= 0:
        return False
    horizontal = math.hypot(hx, hy)
    if horizontal == 0:
        return True
    azimuth = math.degrees(math.atan2(hx, hy))
    return horizontal <= hz / math.tan(math.radians(_slope(slopes, azimuth))) * (1 + 1e-9) + 1e-9 * hz


def _cone_pairs(resolution, cell_size, slopes):
    """All (lower cell, upper cell) pairs where the upper cell lies in the lower cell's cone."""
    cells = list(itertools.product(*(range(n) for n in resolution)))
    flat = {c: index for index, c in enumerate(cells)}
    pairs = []
    for a in cells:
        for b in cells:
            if _in_cone([(b[d] - a[d]) * cell_size[d] for d in range(3)], slopes):
                pairs.append((flat[a], flat[b]))
    return np.array(pairs)


def _violations(mined, pairs):
    return int(np.sum(mined[pairs[:, 0]] & ~mined[pairs[:, 1]]))


def _closed_sets(resolution, cell_size, slopes):
    """Every closed set, as a bool matrix ``(n_sets, n_cells)``, by exhaustive enumeration of column depths.

    The vertical neighbour is always in the cone, so a closed set is a depth per column.
    ``need[p, q, d]`` (minimum depth of column ``q`` once column ``p`` is mined to depth
    ``d``) is read off the cone relation evaluated directly from the geometry; partial
    assignments are extended one column at a time and kept only when every pair of
    assigned columns satisfies it, so no closed set is missed and none is invented.
    """
    nx, ny, nz = resolution
    columns = [(i, j) for i in range(nx) for j in range(ny)]
    need = np.zeros((len(columns), len(columns), nz + 1), dtype=int)
    for p, (ip, jp) in enumerate(columns):
        for q, (iq, jq) in enumerate(columns):
            for d in range(1, nz + 1):
                required = 0
                for ka in range(nz - d, nz):
                    for kb in range(nz):
                        offset = ((iq - ip) * cell_size[0], (jq - jp) * cell_size[1], (kb - ka) * cell_size[2])
                        if _in_cone(offset, slopes):
                            required = max(required, nz - kb)
                need[p, q, d] = required
    assert all(need[p, p, d] == max(d - 1, 0) for p in range(len(columns)) for d in range(nz + 1))  # vertical
    depths = np.zeros((1, 0), dtype=np.int8)
    for c in range(len(columns)):
        candidates = np.repeat(depths, nz + 1, axis=0)
        d = np.tile(np.arange(nz + 1, dtype=np.int8), len(depths))
        ok = np.ones(len(d), dtype=bool)
        for p in range(c):
            ok &= (d >= need[p, c, candidates[:, p]]) & (candidates[:, p] >= need[c, p, d])
        depths = np.column_stack([candidates[ok], d[ok]])
    levels = np.arange(nz)
    mined = depths[:, :, None] > (nz - 1 - levels)[None, None, :]          # (n_sets, n_columns, nz)
    return mined.reshape(len(depths), -1)


def _params(*, revenue_factor=1., slope=45.):
    return EconomicParameters(price=6000., recovery=.9, mining_cost=2., processing_cost=10., selling_cost=500.,
                              revenue_factor=revenue_factor, slope_deg=slope, basis='USD; per t Cu; per t rock')


# ---------------------------------------------------------------------------
# parameters and house rules
# ---------------------------------------------------------------------------

def test_economic_parameters_are_all_required_and_validated():
    for f in dataclasses.fields(EconomicParameters):
        assert f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING, f.name
    with pytest.raises(TypeError):
        EconomicParameters(price=1., recovery=1., mining_cost=1., processing_cost=1., selling_cost=0.,
                           revenue_factor=1., slope_deg=45.)                     # basis missing
    good = dict(price=1., recovery=.5, mining_cost=1., processing_cost=1., selling_cost=0., revenue_factor=1.,
                slope_deg=45., basis='b')
    for name, bad in [('price', 0.), ('recovery', 1.5), ('recovery', 0.), ('mining_cost', -1.),
                      ('revenue_factor', 0.), ('slope_deg', 90.), ('slope_deg', 0.), ('basis', ' '),
                      ('price', float('nan')), ('slope_deg', {0: 40., 360: 50.})]:
        with pytest.raises((ValueError, TypeError)):
            EconomicParameters(**{**good, name: bad})
    sectors = EconomicParameters(**{**good, 'slope_deg': {90: 50, 0: 40.}})
    assert sectors.slope_deg == ((0., 40.), (90., 50.))
    assert pit_shell.slope_at(sectors.slope_deg, [0, 45, 90, 225]).tolist() == [40., 45., 50., 45.]


def test_pit_shell_module_has_no_numeric_defaults():
    module = importlib.import_module('gempy_plugins.wip.resource_reporting.rpeee.pit_shell')
    checked = 0
    for name, obj in vars(module).items():
        if name.startswith('_') or getattr(obj, '__module__', None) != module.__name__:
            continue
        functions = [obj] if inspect.isfunction(obj) else [
            f for f in vars(obj).values() if inspect.isfunction(f)] if inspect.isclass(obj) else []
        for function in functions:
            for parameter in inspect.signature(function).parameters.values():
                default = parameter.default
                checked += 1
                assert isinstance(default, bool) or not isinstance(default, (int, float)), \
                    f"{function.__qualname__}({parameter.name}={default!r})"
    assert checked > 10
    signature = inspect.signature(block_value).parameters
    assert signature['density'].default is inspect.Parameter.empty
    assert signature['grade_factor'].default is inspect.Parameter.empty
    assert inspect.signature(compute_pit_shell).parameters['slopes'].default is inspect.Parameter.empty


def test_block_value_formula_partial_cells_missing_grade_and_density():
    grade = np.array([1., .1, np.nan, 2.])
    model = _block_model((4, 1, 1), (10., 10., 10.), grade=grade)
    model.volume_fraction[(1, 0)] = np.array([1., 1., 1., .5])
    params = _params()
    with pytest.raises(ValueError, match='density'):
        block_value(model, 'cu', params, density=None, grade_factor=.01)
    result = block_value(model, 'cu', params, density=2.5, grade_factor=.01)
    tonnes = np.array([2500., 2500., 2500., 1250.])
    net = 6000. - 500.
    process = tonnes * (grade * .01 * .9 * net - 10. - 2.)
    waste = -2. * tonnes
    expected = np.array([process[0], waste[1], waste[2], process[3]])        # 0.1 % does not pay processing
    np.testing.assert_allclose(result.values, expected)
    np.testing.assert_allclose(result.tonnes, tonnes)
    assert result.process.tolist() == [True, False, False, True]
    assert result.record['cells_with_material_without_grade'] == 1
    assert result.record['grade_unit'] == '%'
    assert result.record['implied_marginal_cutoff_grade'] == pytest.approx(10. / (.01 * .9 * net))
    density = np.array([2.5, np.nan, 2.5, 2.5])
    with pytest.raises(ValueError, match='NaN tonnes'):
        block_value(model, 'cu', params, density=density, grade_factor=.01)
    with pytest.raises(KeyError):
        block_value(model, 'zn', params, density=2.5, grade_factor=.01)
    model.fields['cu'] = np.array([-1., .1, np.nan, 2.])
    loss = dataclasses.replace(params, price=400.)                     # net price < 0
    result = block_value(model, 'cu', loss, density=2.5, grade_factor=.01)
    assert result.record['cells_with_negative_grade_clamped'] == 1 and not result.process[0]
    assert result.values[0] == pytest.approx(-2. * 2500.)


# ---------------------------------------------------------------------------
# acceptance: brute-force oracle, slopes, nesting, empty shell
# ---------------------------------------------------------------------------

BRUTE_FORCE_CASES = [
    ((3, 3, 3), (10., 10., 10.), 45.),
    ((3, 3, 3), (10., 10., 10.), 75.),                      # steep: no lateral precedence at one level
    ((3, 3, 3), (10., 20., 5.), 35.),                       # non-cubic cells, flat slope
    ((3, 3, 3), (10., 10., 10.), {0: 40., 90: 60., 180: 50., 270: 70.}),
    ((4, 4, 3), (10., 10., 10.), 45.),
    ((4, 3, 3), (10., 5., 8.), 50.),
]


@pytest.mark.parametrize('resolution,cell_size,slopes', BRUTE_FORCE_CASES)
def test_shell_equals_brute_force_closure(resolution, cell_size, slopes):
    closed = _closed_sets(resolution, cell_size, slopes)
    pairs = _cone_pairs(resolution, cell_size, slopes)
    sample = closed[np.random.default_rng(0).choice(len(closed), min(len(closed), 200), replace=False)]
    assert all(_violations(m, pairs) == 0 for m in sample)
    model = _block_model(resolution, cell_size)
    n = int(np.prod(resolution))
    closed_float = closed.astype(float)
    for seed in range(4):
        rng = np.random.default_rng(seed)
        values = rng.normal(-1., 2., n)
        values[rng.random(n) < .2] *= 4.
        result = compute_pit_shell(model, values, slopes=slopes)
        totals = closed_float @ values
        best = totals.max()
        assert result.record['shell_value'] == pytest.approx(best, abs=1e-6)
        assert values[result.mask].sum() == pytest.approx(best, abs=1e-6)
        optimal = np.flatnonzero(totals > best - 1e-9)
        assert len(optimal) == 1                             # continuous random values: unique optimum
        np.testing.assert_array_equal(result.mask, closed[optimal[0]])
        assert _violations(result.mask, pairs) == 0


@pytest.mark.parametrize('resolution,cell_size,slopes', [
    ((7, 6, 5), (10., 10., 10.), 45.),
    ((6, 7, 5), (10., 15., 6.), {0: 35., 120: 55., 240: 45.}),
    ((7, 5, 4), (5., 10., 10.), 62.),
])
def test_precedence_pattern_reproduces_the_slope_cone_exactly(resolution, cell_size, slopes):
    """Reachability through the arcs inside the grid equals the chained cone relation: not steeper, not flatter.

    For a constant angle the chained relation is the cone itself; with sectors it is
    the transitive closure of the cone relation (what the slope rule implies anyway).
    """
    import scipy.sparse as sp
    from scipy.sparse.csgraph import breadth_first_order
    pattern = precedence_pattern(slopes, cell_size, resolution)
    assert (pattern.offsets[:, 2] >= 1).all()
    for di, dj, dk in pattern.offsets:                       # every arc is itself a cone offset
        assert _in_cone((di * cell_size[0], dj * cell_size[1], dk * cell_size[2]), slopes)
    src, dst = pit_shell._precedence_arcs(resolution, pattern.offsets)
    n = int(np.prod(resolution))
    graph = sp.csr_array((np.ones(src.size), (src, dst)), shape=(n, n))
    pairs = _cone_pairs(resolution, cell_size, slopes)
    cone = sp.csr_array((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    direct = cone.toarray() > 0
    for cell in range(n):
        got, chained = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
        got[breadth_first_order(graph, cell, directed=True, return_predecessors=False)] = True
        chained[breadth_first_order(cone, cell, directed=True, return_predecessors=False)] = True
        got[cell] = chained[cell] = False
        np.testing.assert_array_equal(got, chained, err_msg=f"cell {cell}")
        assert not (direct[cell] & ~got).any()                # never steeper than the cone
        if isinstance(slopes, float):
            np.testing.assert_array_equal(got, direct[cell])   # constant angle: exactly the cone


def test_non_convex_sector_cone_is_chained_never_steeper():
    """Four sectors give a non-convex cone: one block forces out its cone chained with the cones of its cells."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import breadth_first_order
    resolution, cell_size, slopes = (21, 21, 10), (5., 5., 10.), {0: 40., 90: 60., 180: 50., 270: 70.}
    nx, ny, nz = resolution
    ri, rj = nx - 1, ny - 1
    offsets = np.array([(di, dj, dk) for di in range(-ri, ri + 1) for dj in range(-rj, rj + 1) for dk in range(1, nz)
                        if _in_cone((di * cell_size[0], dj * cell_size[1], dk * cell_size[2]), slopes)])
    start = np.array([10, 10, 0])
    direct = {tuple(c) for c in start + offsets if (c >= 0).all() and (c < resolution).all()}
    visited, frontier = np.zeros(resolution, dtype=bool), start[None]
    while len(frontier):                                      # transitive closure of the cone relation
        cells = (frontier[:, None, :] + offsets[None]).reshape(-1, 3)
        cells = cells[((cells >= 0) & (cells < resolution)).all(axis=1)]
        cells = np.unique(cells, axis=0)
        frontier = cells[~visited[tuple(cells.T)]]
        visited[tuple(frontier.T)] = True
    chained = {tuple(int(v) for v in c) for c in np.argwhere(visited)}
    pattern = precedence_pattern(slopes, cell_size, resolution)
    src, dst = pit_shell._precedence_arcs(resolution, pattern.offsets)
    n = nx * ny * nz
    graph = sp.csr_array((np.ones(src.size), (src, dst)), shape=(n, n))
    reached = breadth_first_order(graph, int(np.ravel_multi_index(start, resolution)), directed=True,
                                  return_predecessors=False)
    got = {tuple(int(v) for v in np.unravel_index(r, resolution)) for r in reached} - {tuple(start)}
    assert got == chained
    assert direct < got                                       # strictly larger: chaining matters here


def test_known_pattern_sizes():
    assert len(precedence_pattern(45., (10., 10., 10.), (5, 5, 2)).offsets) == 5          # the 1:5 step
    assert len(precedence_pattern(45., (10., 10., 10.), (50, 50, 30)).offsets) == 69
    assert len(precedence_pattern(45., (10., 10., 10.), (5, 5, 1)).offsets) == 0


@pytest.mark.parametrize('seed', [3, 4])
def test_slope_constraint_never_violated_on_medium_grid(seed):
    resolution, cell_size = (10, 9, 6), (10., 12., 8.)
    slopes = {0: 38., 90: 55., 200: 47.}
    rng = np.random.default_rng(seed)
    values = rng.normal(-1., 1., int(np.prod(resolution)))
    values[rng.random(values.size) < .05] = 40.
    result = compute_pit_shell(_block_model(resolution, cell_size), values, slopes=slopes)
    assert 0 < result.mask.sum() < values.size
    assert _violations(result.mask, _cone_pairs(resolution, cell_size, slopes)) == 0


def _grade_model(seed, resolution=(8, 7, 5), air=None):
    rng = np.random.default_rng(seed)
    nx, ny, nz = resolution
    grade = np.full(resolution, .05) + rng.lognormal(-2., 1., resolution)
    grade[nx // 2 - 1:nx // 2 + 1, ny // 2 - 1:ny // 2 + 1, :nz - 1] += 1.5               # a buried high-grade pod
    return _block_model(resolution, (10., 10., 10.), grade=grade.reshape(-1), density=2.7, air=air)


def test_nested_shells_grow_monotonically_with_revenue_factor():
    model = _grade_model(5)
    results = nested_shells(model, 'cu', _params(), [1.2, .4, .6, .8, 1.], density=None, grade_factor=.01)
    factors = [r.record['revenue_factor'] for r in results]
    assert factors == [.4, .6, .8, 1., 1.2]
    sizes = [int(r.mask.sum()) for r in results]
    assert sizes[0] < sizes[-1]
    for small, large in zip(results, results[1:]):
        assert not (small.mask & ~large.mask).any()
    assert all(r.record['nested_series'] == factors for r in results)
    # each nested shell equals the shell computed alone (same minimal closure, up to scaling)
    single = compute_pit_shell(model, block_value(model, 'cu', _params(revenue_factor=1.), density=None,
                                                  grade_factor=.01), slopes=45.)
    np.testing.assert_array_equal(single.mask, results[3].mask)


def test_all_negative_values_give_an_empty_shell():
    model = _grade_model(6)
    poor = dataclasses.replace(_params(), price=1.)
    result = compute_pit_shell(model, block_value(model, 'cu', poor, density=None, grade_factor=.01), slopes=45.)
    assert not result.mask.any() and not result.steps['shell'].any()
    assert result.record['solver']['trivial'] is True
    assert result.record['tonnes']['strip_ratio'] is None and result.record['tonnes']['plant_feed_tonnes'] == 0
    result = compute_pit_shell(_block_model((3, 3, 2), (1., 1., 1.)), -np.ones(18), slopes=45.)
    assert not result.mask.any()


def test_air_above_topography_is_free_and_never_in_the_mask():
    resolution = (5, 1, 4)
    air = np.zeros(resolution, dtype=bool)
    air[:, :, 3] = True                                       # flat air layer on top
    air[1:4, :, 2] = True                                     # a valley above the centre column
    model = _block_model(resolution, (10., 10., 10.), air=air.reshape(-1))
    values = np.full(resolution, -1.)
    values[2, 0, 1] = 1.5                                      # pays its own cone only if air is free
    values[:, :, 3] = -100.                                    # ignored: air is forced to zero
    result = compute_pit_shell(model, values.reshape(-1), slopes=45.)
    mined = result.mask.reshape(resolution)
    assert mined[2, 0, 1] and not mined[air].any()
    assert int(mined.sum()) == 1                               # its whole cone is air (layer and valley)
    assert result.record['topography']['source'] == "block_model.masks['above_topography']"
    assert result.record['block_value']['nonzero_values_set_to_zero_on_air'] == 8
    other = compute_pit_shell(model, values.reshape(-1), slopes=45., topography_mask=np.zeros(20, dtype=bool))
    assert other.record['topography']['source'] == 'argument'


def test_record_strip_ratio_and_evidence():
    model = _grade_model(7)
    params = _params()
    value = block_value(model, 'cu', params, density=None, grade_factor=.01)
    result = compute_pit_shell(model, value, slopes=params.slope_deg)
    assert isinstance(result, RPEEEResult) and list(result.steps) == ['shell']
    np.testing.assert_array_equal(result.steps['shell'], result.mask)
    record = result.record
    tonnes = record['tonnes']
    feed = value.tonnes[result.mask & value.process].sum()
    waste = value.tonnes[result.mask & ~value.process].sum()
    assert feed > 0 and waste > 0
    assert tonnes['plant_feed_tonnes'] == pytest.approx(feed) and tonnes['waste_tonnes'] == pytest.approx(waste)
    assert tonnes['strip_ratio'] == pytest.approx(waste / feed)
    assert record['step'] == 'constraining shell'
    assert record['economic_parameters']['price'] == 6000. and record['economic_parameters']['basis']
    assert record['precedence']['n_offsets'] == len(record['precedence']['offsets'])
    solver = record['solver']
    assert solver['solver'] == 'maxflow' and solver['n_nodes'] == model.n_cells + 2
    assert solver['optimality_gap_bound'] == pytest.approx(model.n_cells * solver['value_quantum'])
    assert record['shell_value'] == pytest.approx(value.values[result.mask].sum())
    text = json.dumps(record)
    assert 'pit ' + 'design' not in text.lower()
    assert 'ore_' not in text and 'elapsed' not in text           # plant-feed keys; no wall-clock timing
    again = compute_pit_shell(model, value, slopes=params.slope_deg)
    assert json.dumps(again.record, sort_keys=True) == json.dumps(record, sort_keys=True)   # deterministic record
    evidence = result.to_evidence()
    assert [e.item_id for e in evidence] == list(REPORT_ITEM_IDS['contracts.RPEEEResult'])
    json.dumps([e.to_dict() for e in evidence])


def test_input_errors():
    model = _grade_model(8)
    value = block_value(model, 'cu', _params(slope=45.), density=None, grade_factor=.01)
    with pytest.raises(ValueError, match='slopes'):
        compute_pit_shell(model, value, slopes=50.)
    with pytest.raises(ValueError, match='solver'):
        compute_pit_shell(model, value, slopes=45., solver='lerchs_grossmann')
    with pytest.raises(ValueError):
        compute_pit_shell(model, np.zeros(3), slopes=45.)
    with pytest.raises(ValueError, match='finite'):
        compute_pit_shell(model, np.full(model.n_cells, np.nan), slopes=45.)
    with pytest.raises(ValueError):
        compute_pit_shell(model, value, slopes=45., topography_mask=np.zeros(model.n_cells))
    assert isinstance(value, BlockValue)


def test_shell_on_a_geological_model(dipping_model):
    from gempy_plugins.property_estimation.block_model import BlockModel
    model = BlockModel.from_geo_model(dipping_model)
    lith = model.lith
    grade = np.where(lith == lith.min(), 2., .05)            # upper unit rich, everything else poor
    model.add_field('cu', grade, unit='%')
    model.set_density(2.6, basis='dry')
    params = _params(slope={0: 40., 180: 50.})
    result = compute_pit_shell(model, block_value(model, 'cu', params, density=None, grade_factor=.01),
                               slopes=params.slope_deg)
    assert result.mask.any()
    assert result.record['tonnes']['plant_feed_tonnes'] > 0


@pytest.mark.parametrize('resolution,cell_size,slopes', [((3, 3, 3), (10., 10., 10.), 45.),
                                                         ((3, 3, 3), (10., 10., 10.), 75.),
                                                         ((3, 2, 3), (10., 20., 5.), {0: 35., 180: 60.})])
def test_oracle_enumerates_every_closed_subset(resolution, cell_size, slopes):
    """The column-depth oracle equals filtering every depth map by the cone relation."""
    nx, ny, nz = resolution
    pairs = _cone_pairs(resolution, cell_size, slopes)
    maps = np.array(list(itertools.product(range(nz + 1), repeat=nx * ny)))
    mined = (maps[:, :, None] > (nz - 1 - np.arange(nz))[None, None, :]).reshape(len(maps), -1)
    feasible = mined[~(mined[:, pairs[:, 0]] & ~mined[:, pairs[:, 1]]).any(axis=1)]
    closed = _closed_sets(resolution, cell_size, slopes)
    assert len(closed) == len(feasible)
    assert {m.tobytes() for m in closed} == {m.tobytes() for m in feasible}
