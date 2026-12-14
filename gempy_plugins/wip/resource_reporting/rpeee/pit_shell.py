"""Constraining open-pit shell for the economic-extraction (RPEEE) test (wip; owner: C4).

Not a compliance tool. The shell computed here is a *constraining shell*: the
material that a maximum-closure (ultimate-pit) optimisation on the block model would
extract under the user's prices, costs, recovery and slope angles. It is a screening
device for reasonable prospects of eventual economic extraction. It is not a mining
plan, a schedule or an engineered pit, and every economic and geotechnical number is a
required, recorded argument chosen by the Competent Person (CP); nothing has a default.

Block value (``block_value``)
    Per cell, with ``t`` the cell tonnes from ``property_estimation.tonnage.cell_tonnes``
    (all modelled material, 0 above topography) and ``g`` the grade::

        product   = g * grade_factor * recovery                  (payable units per t)
        net_price = revenue_factor * price - selling_cost        (per payable unit)
        process   = t * (product * net_price - processing_cost - mining_cost)
        waste     = -t * mining_cost
        value     = max(process, waste)

    A cell goes to the plant when ``process > waste`` (its recovered revenue pays the
    processing cost: the marginal cut-off implied by the parameters), otherwise it is
    waste. ``grade_factor`` converts one grade unit into payable units per tonne of
    rock (``0.01`` for a ``%`` grade priced per tonne of metal, ``1 / 31.1035`` for a
    ``g/t`` grade priced per troy ounce); it is required because the block model
    does not know the price unit. Negative grades (possible from kriging) are clamped
    at 0 for revenue and counted. ``revenue_factor`` scales the price only, so block
    values never decrease with it and shells nest. Cells with material and no grade
    (NaN) earn no revenue and are counted in the record; a NaN tonnage (missing
    density) raises ``ValueError``.

Slopes and precedence (``precedence_pattern``)
    ``slope_deg`` is the overall slope angle from horizontal, either one number or
    per-azimuth sectors ``{azimuth_deg: slope_deg}`` (or ``((azimuth, slope), ...)``).
    Azimuths are degrees clockwise from +y, as in the drillhole survey convention.
    Between the given azimuths the angle is interpolated linearly (circularly). The
    angle at azimuth ``a`` applies to a wall that lies in direction ``a`` from the pit
    bottom: block ``b`` at offset ``(dx, dy, dz)``, ``dz > 0``, above block ``a`` must
    be removed before ``a`` when ``hypot(dx, dy) <= dz / tan(slope(azimuth(dx, dy)))``
    (offsets in m between cell centres; boundary inclusive up to a relative tolerance
    of 1e-9). That relation on the whole grid is the slope constraint.

    The precedence arcs are a *minimal generating set* of that relation, derived from
    the slope angles and the cell aspect ratio ``(dx, dy, dz)``, rather than a fixed
    1:5:9 or 1:9 pattern. All cone offsets up to the full grid height ``nz - 1`` are
    enumerated, and an offset is dropped when it is the sum of two cone offsets lying
    in the same closed horizontal quadrant (so the intermediate cell lies between the
    two end cells and is inside the grid). By induction on height, every cone offset
    is a chain of kept arcs through cells of the grid, and every kept arc is itself a
    cone offset, so a set of cells is closed under the arcs exactly when it satisfies
    the slope constraint: the shells are never steeper (as a 1:5 pattern is on the
    diagonals) and never more constrained than the given angles require, up to the
    grid discretisation. With a constant angle the cells forced out by one block are
    exactly its cone. With azimuth sectors the cone can be non-convex near a locally
    steepest azimuth; the cells forced out by one block are then the cone chained
    with the cones of its cells (the transitive closure), which is what the slope
    rule itself implies, and slightly flatter there than the nominal angle. Lateral
    offsets are limited to the grid size. With 45 degrees on cubic cells and 30 levels
    there are 69 arcs per cell (237 at 35 degrees).

Topography
    Cells above topography (``topography_mask``, default
    ``block_model.masks['above_topography']``) and cells without modelled material are
    air: value 0, so taking them is free. They stay in the graph, because chains of
    precedence arcs may pass through them; they are never part of the returned mask.

Solver (``solver='maxflow'``)
    Maximum closure as a minimum cut (Picard 1976): a source arc of capacity ``v`` into
    every positive cell, an arc of capacity ``-v`` from every negative cell to the sink
    and an arc of capacity larger than any cut along every precedence arc.
    ``scipy.sparse.csgraph.maximum_flow`` (Dinic's algorithm) needs int32 capacities, so
    values are scaled by ``scale = (2**31 - 2) / max(sum of positive values,
    largest negative magnitude)`` and floored. The "infinite" capacity is the scaled
    positive sum plus one, which fits in int32. The shell is the set of cells reachable
    from the source in the residual graph, i.e. the smallest optimal closure for the
    scaled values. Flooring changes each value by less than ``1 / scale``, so the true
    value of the returned shell is within ``n_cells / scale`` of the optimum
    (``record['solver']['optimality_gap_bound']``, in value units). Because flooring
    is monotone and ``nested_shells`` uses one scale for every revenue factor, nested
    shells stay nested after scaling.

Output
    ``compute_pit_shell`` returns a ``contracts.RPEEEResult`` with one step,
    ``'shell'``: True for cells with material inside the constraining shell, waste
    included (a cut-off is a separate RPEEE step). The record holds the economic
    parameters, slope specification and precedence pattern, plant-feed and waste tonnes
    inside the shell, the strip ratio (waste t / plant-feed t) and solver statistics.
    Wall-clock timing is not recorded, so the record (and its evidence payload) is
    deterministic for the same inputs. Evidence ID
    ``T1-4.3`` (``contracts.REPORT_ITEM_IDS['contracts.RPEEEResult']``).

Performance (measured on a laptop CPU, scipy 1.17): a 50x50x30 grid of cubic cells
(75,000 cells) at 45 degrees has 69 offsets and about 2.0 M precedence arcs inside the
grid and solves in about 1.2 s (0.9 s max flow); at 35 degrees, 237 offsets and 5.0 M
arcs, about 2.5 s and 1.1 GB peak memory. Flatter slopes and taller grids add arcs.
This module does not import the other RPEEE modules.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from ..contracts import RPEEEResult, jsonable

if TYPE_CHECKING:
    from gempy_plugins.property_estimation.block_model import BlockModel

__all__ = ['EconomicParameters', 'BlockValue', 'block_value', 'compute_pit_shell', 'nested_shells',
           'precedence_pattern', 'PrecedencePattern', 'normalize_slopes', 'slope_at', 'SOLVERS', 'STEP_NAME']

SOLVERS = ('maxflow',)
#: Name of the RPEEE step produced here (``RPEEEResult.steps`` key).
STEP_NAME = 'shell'
_INT32_MAX = 2 ** 31 - 1               # scipy maximum_flow works in int32 (int64 input overflows silently)
_CONE_RTOL = 1e-9                      # numerical tolerance of the cone boundary (not a threshold)
_DESCRIPTION = ("Constraining shell from a maximum-closure (ultimate-pit) optimisation of block values; "
                "a screening shell for the economic-extraction test, not an engineered pit or mining plan.")

SlopeSpec = Union[float, Mapping[float, float], Sequence[Tuple[float, float]]]


# ---------------------------------------------------------------------------
# parameters and slopes
# ---------------------------------------------------------------------------

def normalize_slopes(slopes: SlopeSpec) -> Tuple[Tuple[float, float], ...]:
    """Canonical slope specification: a sorted tuple of ``(azimuth_deg, slope_deg)`` pairs.

    A single number gives ``((0.0, slope),)`` (the same angle in every direction).
    Azimuths are taken modulo 360 and must be distinct; angles must lie strictly
    between 0 and 90 degrees.
    """
    if isinstance(slopes, bool):
        raise TypeError("slopes must be a number or azimuth -> slope sectors, not a bool")
    if isinstance(slopes, (int, float, np.integer, np.floating)):
        pairs = [(0.0, float(slopes))]
    else:
        items = slopes.items() if isinstance(slopes, Mapping) else slopes
        try:
            pairs = [(float(az) % 360.0, float(angle)) for az, angle in items]
        except (TypeError, ValueError):
            raise TypeError("slopes must be a number, a mapping azimuth -> slope or a sequence of "
                            "(azimuth, slope) pairs (degrees)") from None
        if not pairs:
            raise ValueError("slopes needs at least one (azimuth, slope) sector")
    azimuths = [az for az, _ in pairs]
    if len(set(azimuths)) != len(azimuths):
        raise ValueError(f"slope azimuths must be distinct modulo 360, got {azimuths}")
    for az, angle in pairs:
        if not (math.isfinite(az) and math.isfinite(angle) and 0.0 < angle < 90.0):
            raise ValueError(f"slope angle {angle!r} at azimuth {az!r} must be strictly between 0 and 90 degrees")
    return tuple(sorted(pairs))


def slope_at(slopes: SlopeSpec, azimuth_deg) -> np.ndarray:
    """Slope angle (degrees) at ``azimuth_deg`` (clockwise from +y), linear between sectors."""
    pairs = normalize_slopes(slopes)
    azimuth = np.asarray(azimuth_deg, dtype=float) % 360.0
    if len(pairs) == 1:
        return np.full(azimuth.shape, pairs[0][1])
    xp, fp = zip(*pairs)
    return np.interp(azimuth, xp, fp, period=360.0)


def _slopes_record(pairs: Tuple[Tuple[float, float], ...]) -> dict:
    if len(pairs) == 1:
        return dict(type='constant', slope_deg=pairs[0][1], angle='overall slope from horizontal')
    return dict(type='azimuth_sectors', sectors=[list(p) for p in pairs], angle='overall slope from horizontal',
                azimuth='degrees clockwise from +y', interpolation='linear in azimuth, circular')


@dataclass(frozen=True)
class EconomicParameters:
    """Economic and slope inputs of a constraining shell; every field is required.

    Args:
        price: Price per payable unit of product (e.g. per t of metal, per oz), in the
            currency named in ``basis``. Must be > 0.
        recovery: Process recovery, a fraction in (0, 1].
        mining_cost: Cost per tonne of material mined (plant feed and waste), >= 0.
        processing_cost: Cost per tonne of material processed, >= 0.
        selling_cost: Cost per payable unit sold (refining, transport, royalty), >= 0.
        revenue_factor: Multiplier applied to ``price`` (1 for the base price), > 0.
        slope_deg: Overall slope angle(s) from horizontal: a number, or sectors
            ``{azimuth_deg: slope_deg}`` (azimuth clockwise from +y).
        basis: Free text stating currency, price date and unit basis of the numbers
            (e.g. "USD real 2026; price per t Cu; costs per t rock"). Required.
    """
    price: float
    recovery: float
    mining_cost: float
    processing_cost: float
    selling_cost: float
    revenue_factor: float
    slope_deg: SlopeSpec
    basis: str

    def __post_init__(self):
        for name in ('price', 'recovery', 'mining_cost', 'processing_cost', 'selling_cost', 'revenue_factor'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)) \
                    or not math.isfinite(float(value)):
                raise ValueError(f"{name} must be a finite number, got {value!r}")
            object.__setattr__(self, name, float(value))
        if self.price <= 0:
            raise ValueError("price must be > 0")
        if not 0.0 < self.recovery <= 1.0:
            raise ValueError("recovery must be a fraction in (0, 1]")
        for name in ('mining_cost', 'processing_cost', 'selling_cost'):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")
        if self.revenue_factor <= 0:
            raise ValueError("revenue_factor must be > 0")
        object.__setattr__(self, 'slope_deg', normalize_slopes(self.slope_deg))
        if not isinstance(self.basis, str) or not self.basis.strip():
            raise ValueError("basis is required: state currency, price date and units")

    def to_record(self) -> dict:
        return dict(price=self.price, recovery=self.recovery, mining_cost=self.mining_cost,
                    processing_cost=self.processing_cost, selling_cost=self.selling_cost,
                    revenue_factor=self.revenue_factor, slopes=_slopes_record(self.slope_deg), basis=self.basis,
                    cost_units=dict(price='per payable unit', mining_cost='per t mined',
                                    processing_cost='per t processed', selling_cost='per payable unit'))


# ---------------------------------------------------------------------------
# block value
# ---------------------------------------------------------------------------

@dataclass
class BlockValue:
    """Per-cell block values with the inputs that produced them.

    Args:
        values: ``(n_cells,)`` value per cell (``max(process, waste)``), in the currency
            of ``params.basis``.
        tonnes: ``(n_cells,)`` tonnes per cell (0 above topography / without material).
        process: ``(n_cells,)`` bool, True where the cell goes to the plant.
        params: The ``EconomicParameters`` used.
        record: JSON-friendly record of the computation.
    """
    values: np.ndarray
    tonnes: np.ndarray
    process: np.ndarray
    params: EconomicParameters
    record: dict = field(default_factory=dict)


def block_value(block_model: 'BlockModel', grade_variable: str, params: EconomicParameters, *,
                density, grade_factor: float) -> BlockValue:
    """Per-cell block value ``max(process, waste)`` (see the module docstring).

    Args:
        block_model: ``BlockModel`` holding ``fields[grade_variable]``.
        grade_variable: Name of the grade field.
        params: ``EconomicParameters`` (prices, costs, recovery, revenue factor).
        density: Scalar or ``(n_cells,)`` t/m3 passed to ``cell_tonnes``; ``None`` uses
            the block model's density (set with ``set_density``). Required keyword.
        grade_factor: Payable units per tonne of rock per grade unit (e.g. 0.01 for a
            ``%`` grade priced per tonne of metal). Required.
    """
    from gempy_plugins.property_estimation.tonnage import cell_tonnes

    if not isinstance(params, EconomicParameters):
        raise TypeError("params must be an EconomicParameters instance")
    if grade_variable not in block_model.fields:
        raise KeyError(f"block_model has no field {grade_variable!r}; fields: {sorted(block_model.fields)}")
    if isinstance(grade_factor, bool) or not math.isfinite(float(grade_factor)) or float(grade_factor) <= 0:
        raise ValueError("grade_factor must be a finite number > 0")
    grade_factor = float(grade_factor)
    tonnes = np.asarray(cell_tonnes(block_model, density=density), dtype=float)
    if np.isnan(tonnes).any():
        raise ValueError(f"{int(np.isnan(tonnes).sum())} cells have material but no density (NaN tonnes); "
                         f"missing density is never treated as zero")
    grade = np.asarray(block_model.fields[grade_variable], dtype=float).reshape(-1)
    material = tonnes > 0
    no_grade = material & ~np.isfinite(grade)
    negative_grade = material & np.isfinite(grade) & (grade < 0)
    payable_grade = np.where(np.isfinite(grade), np.maximum(grade, 0.0), 0.0)   # keeps value monotone in price
    product = payable_grade * grade_factor * params.recovery
    net_price = params.revenue_factor * params.price - params.selling_cost
    process_per_t = product * net_price - params.processing_cost - params.mining_cost
    waste_per_t = -params.mining_cost
    process = material & (process_per_t > waste_per_t)
    values = tonnes * np.where(process, process_per_t, waste_per_t)
    marginal = (params.processing_cost / (grade_factor * params.recovery * net_price)) if net_price > 0 else None
    units = (block_model.metadata or {}).get('units') or {}
    record = dict(
        formula='value = max(t*(g*grade_factor*recovery*(revenue_factor*price - selling_cost) - processing_cost '
                '- mining_cost), -t*mining_cost)',
        grade_variable=grade_variable, grade_unit=units.get(grade_variable), grade_factor=grade_factor,
        economic_parameters=params.to_record(),
        density=('block_model' if density is None else
                 ('scalar' if np.ndim(density) == 0 else 'per-cell array')),
        density_basis=getattr(block_model, 'density_basis', None),
        net_price_per_unit=net_price,
        implied_marginal_cutoff_grade=marginal,
        implied_marginal_cutoff_note='derived from the parameters (cell goes to the plant when its recovered '
                                     'revenue pays processing); any RPEEE cut-off is a separate CP choice',
        cells_with_material=int(material.sum()), cells_to_process=int(process.sum()),
        cells_with_material_without_grade=int(no_grade.sum()),
        no_grade_rule='cells with material and NaN grade earn no revenue (waste)',
        cells_with_negative_grade_clamped=int(negative_grade.sum()),
        negative_grade_rule='negative grades are clamped at 0 for revenue',
        total_value=float(values.sum()),
    )
    return BlockValue(values=values, tonnes=tonnes, process=process, params=params, record=record)


# ---------------------------------------------------------------------------
# precedence pattern
# ---------------------------------------------------------------------------

@dataclass
class PrecedencePattern:
    """Precedence offsets ``(n_offsets, 3)`` as ``(di, dj, dk)`` cell steps, ``dk >= 1`` (upwards)."""
    offsets: np.ndarray
    cell_size: Tuple[float, float, float]
    slopes: Tuple[Tuple[float, float], ...]
    max_height: int
    n_cone_offsets: int

    def to_record(self) -> dict:
        return dict(method='minimal generating set of the slope-cone relation (see pit_shell docstring); '
                           'closure under the arcs equals closure under the cone relation inside the grid',
                    cell_size_m=list(self.cell_size), slopes=_slopes_record(self.slopes),
                    max_height_levels=self.max_height, n_cone_offsets=self.n_cone_offsets,
                    n_offsets=int(len(self.offsets)), offsets=self.offsets.tolist(),
                    rule='block at horizontal distance h and height dz above must go when '
                         'h <= dz / tan(slope(azimuth)); azimuth clockwise from +y')


def _cone(slopes, cell_size, max_height, reach):
    """Boolean cone ``(max_height + 1, 2 Ri + 1, 2 Rj + 1)``; index ``[k, Ri + di, Rj + dj]``."""
    dx, dy, dz = cell_size
    ri, rj = reach
    di, dj = np.meshgrid(np.arange(-ri, ri + 1), np.arange(-rj, rj + 1), indexing='ij')
    hx, hy = di * dx, dj * dy
    horizontal = np.hypot(hx, hy)
    azimuth = np.degrees(np.arctan2(hx, hy)) % 360.0           # clockwise from +y
    cot = 1.0 / np.tan(np.radians(slope_at(slopes, azimuth)))
    levels = np.arange(max_height + 1)[:, None, None] * dz
    cone = horizontal[None] <= levels * cot[None] * (1 + _CONE_RTOL) + _CONE_RTOL * dz
    cone[0] = False
    return cone


def precedence_pattern(slopes: SlopeSpec, cell_size: Sequence[float], resolution: Sequence[int]) -> PrecedencePattern:
    """Minimal precedence offsets reproducing the slope cone on a grid of ``resolution``.

    Args:
        slopes: Slope specification (see ``normalize_slopes``).
        cell_size: ``(dx, dy, dz)`` in m.
        resolution: ``(nx, ny, nz)``; offsets reach the full height ``nz - 1`` and at most
            ``nx - 1`` / ``ny - 1`` cells laterally.
    """
    from scipy.signal import fftconvolve

    pairs = normalize_slopes(slopes)
    dx, dy, dz = (float(c) for c in cell_size)
    if min(dx, dy, dz) <= 0:
        raise ValueError("cell_size must be positive")
    nx, ny, nz = (int(n) for n in resolution)
    height = nz - 1
    if height < 1:
        return PrecedencePattern(np.zeros((0, 3), dtype=int), (dx, dy, dz), pairs, max(height, 0), 0)
    max_cot = 1.0 / math.tan(math.radians(min(angle for _, angle in pairs)))
    ri = min(nx - 1, int(math.ceil(height * dz * max_cot / dx * (1 + _CONE_RTOL))))
    rj = min(ny - 1, int(math.ceil(height * dz * max_cot / dy * (1 + _CONE_RTOL))))
    cone = _cone(pairs, (dx, dy, dz), height, (ri, rj))
    decomposable = np.zeros_like(cone)
    # Each closed quadrant viewed with its origin at [k, 0, 0]: an offset is dropped when it
    # is the sum of two cone offsets of the same quadrant (FFT Minkowski sum, exact for 0/1).
    for si in (slice(ri, None), slice(ri, None, -1)):
        for sj in (slice(rj, None), slice(rj, None, -1)):
            quadrant = cone[:, si, sj]
            target = decomposable[:, si, sj]
            shape = quadrant.shape[1:]
            for k in range(2, height + 1):
                for k1 in range(1, k // 2 + 1):
                    a, b = quadrant[k1], quadrant[k - k1]
                    if not (a.any() and b.any()):
                        continue
                    sums = fftconvolve(a.astype(float), b.astype(float))[:shape[0], :shape[1]] > 0.5
                    target[k] |= sums & quadrant[k]
    keep = cone & ~decomposable
    k, i, j = np.nonzero(keep)
    offsets = np.stack([i - ri, j - rj, k], axis=1).astype(np.int64)
    return PrecedencePattern(offsets, (dx, dy, dz), pairs, height, int(cone.sum()))


def _precedence_arcs(resolution, offsets):
    """Arrays ``(from_cell, to_cell)`` for every offset that stays inside the grid."""
    nx, ny, nz = resolution
    index = np.arange(nx * ny * nz).reshape(nx, ny, nz)
    sources, targets = [], []
    for di, dj, dk in offsets:
        src = index[max(0, -di):nx - max(0, di), max(0, -dj):ny - max(0, dj), 0:nz - dk]
        dst = index[max(0, di):nx + min(0, di), max(0, dj):ny + min(0, dj), dk:nz]
        if src.size:
            sources.append(src.ravel())
            targets.append(dst.ravel())
    if not sources:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    return np.concatenate(sources), np.concatenate(targets)


# ---------------------------------------------------------------------------
# maximum closure
# ---------------------------------------------------------------------------

def _closure_scale(values: np.ndarray) -> float:
    positive = float(values[values > 0].sum())
    negative = float(-values[values < 0].min()) if (values < 0).any() else 0.0
    largest = max(positive, negative)
    return (_INT32_MAX - 2) / largest if largest > 0 else 1.0


def _max_closure(values: np.ndarray, arcs: Tuple[np.ndarray, np.ndarray], scale: float, solver: str) -> Tuple[np.ndarray, dict]:
    """Smallest maximum-value closure of ``values`` under ``arcs`` (``from`` requires ``to``)."""
    import scipy
    import scipy.sparse as sp
    from scipy.sparse.csgraph import breadth_first_order, maximum_flow

    if solver not in SOLVERS:
        raise ValueError(f"solver must be one of {SOLVERS}, got {solver!r}")
    n = values.size
    scaled = np.floor(values * scale).astype(np.int64)
    stats: Dict[str, Any] = dict(solver=solver, backend='scipy.sparse.csgraph.maximum_flow', method='dinic',
                                 scipy_version=scipy.__version__, scale=scale, value_quantum=1.0 / scale,
                                 optimality_gap_bound=n / scale, capacity_dtype='int32',
                                 n_precedence_arcs=int(arcs[0].size))
    positive = scaled > 0
    if not positive.any():
        stats.update(trivial=True, flow_value=0, n_nodes=n + 2, n_arcs=0)
        return np.zeros(n, dtype=bool), stats
    total_positive = int(scaled[positive].sum())
    infinite = total_positive + 1
    if infinite > _INT32_MAX or (-scaled).max() > _INT32_MAX:
        raise OverflowError("scaled capacities exceed int32")  # guarded by _closure_scale
    source, sink = n, n + 1
    negative = scaled < 0
    pos_idx, neg_idx = np.flatnonzero(positive), np.flatnonzero(negative)
    rows = np.concatenate([arcs[0], np.full(pos_idx.size, source), neg_idx])
    cols = np.concatenate([arcs[1], pos_idx, np.full(neg_idx.size, sink)])
    caps = np.concatenate([np.full(arcs[0].size, infinite), scaled[pos_idx], -scaled[neg_idx]]).astype(np.int32)
    graph = sp.csr_array((caps, (rows, cols)), shape=(n + 2, n + 2))
    graph.sum_duplicates()
    result = maximum_flow(graph, source, sink, method='dinic')
    residual = (graph - result.flow).tocsr()
    residual.data = (residual.data > 0).astype(np.int8)
    residual.eliminate_zeros()
    reached = breadth_first_order(residual, source, directed=True, return_predecessors=False)
    inside = np.zeros(n + 2, dtype=bool)
    inside[reached] = True
    inside = inside[:n]
    closure_scaled = int(scaled[inside].sum())
    if closure_scaled != total_positive - int(result.flow_value):
        raise RuntimeError("max-flow/min-cut mismatch: closure value differs from positive sum minus flow")
    stats.update(trivial=False, flow_value=int(result.flow_value), n_nodes=n + 2, n_arcs=int(graph.nnz),
                 infinite_capacity=infinite)
    return inside, stats


def _cell_size(block_model) -> Tuple[float, float, float]:
    extent = np.asarray(block_model.extent, dtype=float)
    resolution = np.asarray(block_model.resolution, dtype=float)
    return tuple(float(v) for v in (extent[1::2] - extent[0::2]) / resolution)


def _air_mask(block_model, topography_mask) -> Tuple[np.ndarray, str]:
    n = block_model.n_cells
    if topography_mask is not None:
        mask, source = np.asarray(topography_mask), 'argument'
    elif getattr(block_model, 'masks', None) and 'above_topography' in block_model.masks:
        mask, source = np.asarray(block_model.masks['above_topography']), "block_model.masks['above_topography']"
    else:
        return np.zeros(n, dtype=bool), 'none'
    if mask.shape != (n,) or mask.dtype != bool:
        raise ValueError(f"topography_mask must be a bool array shaped ({n},) (True above topography)")
    return mask, source


@dataclass
class _Problem:
    values: np.ndarray
    tonnes: Optional[np.ndarray]
    process: Optional[np.ndarray]
    material: np.ndarray
    air: np.ndarray
    topography_source: str
    params: Optional[EconomicParameters]
    value_record: dict


def _problem(block_model, block_value_, slopes, topography_mask) -> _Problem:
    n = block_model.n_cells
    air, topography_source = _air_mask(block_model, topography_mask)
    if isinstance(block_value_, BlockValue):
        if block_value_.params.slope_deg != slopes:
            raise ValueError(f"slopes {slopes} differ from the slopes of the block value's EconomicParameters "
                             f"{block_value_.params.slope_deg}; pass params.slope_deg")
        values = np.asarray(block_value_.values, dtype=float)
        tonnes, process, params = block_value_.tonnes, block_value_.process, block_value_.params
        material = (tonnes > 0) & ~air
        value_record = dict(source='block_value()', **block_value_.record)
    else:
        values = np.asarray(block_value_, dtype=float).reshape(-1)
        material = (block_model.domain_volume_fraction() > 0) & ~air
        tonnes = process = params = None
        try:
            from gempy_plugins.property_estimation.tonnage import cell_tonnes
            tonnes = np.asarray(cell_tonnes(block_model), dtype=float)
        except ValueError:
            tonnes = None
        if tonnes is not None and np.isnan(tonnes[material]).any():
            tonnes = None
        process = (values > 0) & material
        value_record = dict(source='user-supplied per-cell values; plant feed (plant_feed_tonnes) taken as cells with '
                                   'positive value')
    if values.shape != (n,):
        raise ValueError(f"block values have shape {values.shape}; expected ({n},)")
    if not np.isfinite(values).all():
        raise ValueError("block values must be finite")
    forced = int(np.count_nonzero(values[~material]))
    values = np.where(material, values, 0.0)
    value_record['nonzero_values_set_to_zero_on_air'] = forced
    return _Problem(values, tonnes, process, material, air, topography_source, params, value_record)


def _shell_result(block_model, problem: _Problem, inside: np.ndarray, stats: dict, pattern: PrecedencePattern,
                  extra: Optional[dict] = None) -> RPEEEResult:
    mask = inside & problem.material
    record: Dict[str, Any] = dict(step='constraining shell', description=_DESCRIPTION)
    record['economic_parameters'] = problem.params.to_record() if problem.params is not None else None
    record['block_value'] = problem.value_record
    record['slopes'] = _slopes_record(pattern.slopes)
    record['precedence'] = pattern.to_record()
    record['topography'] = dict(source=problem.topography_source, air_cells=int(problem.air.sum()),
                                rule='cells above topography or without material are air: value 0, free to take, '
                                     'never in the mask')
    if problem.tonnes is not None:
        feed = float(problem.tonnes[mask & problem.process].sum())
        waste = float(problem.tonnes[mask & ~problem.process].sum())
        record['tonnes'] = dict(plant_feed_tonnes=feed, waste_tonnes=waste, total_tonnes=feed + waste,
                                strip_ratio=(waste / feed) if feed > 0 else None,
                                strip_ratio_definition='waste_tonnes / plant_feed_tonnes inside the shell',
                                plant_feed_definition='cells inside the shell sent to the plant')
    else:
        record['tonnes'] = dict(plant_feed_tonnes=None, waste_tonnes=None, total_tonnes=None, strip_ratio=None,
                                note='no density on the block model: tonnes and strip ratio not computed')
    record['shell_value'] = float(problem.values[inside].sum())
    record['cells_in_shell'] = int(mask.sum())
    record['solver'] = stats
    if extra:
        record.update(extra)
    return RPEEEResult(mask=mask, record=jsonable(record), steps={STEP_NAME: mask.copy()})


def compute_pit_shell(block_model: 'BlockModel', block_value: Union[BlockValue, np.ndarray], *, slopes: SlopeSpec,
                      topography_mask: Optional[np.ndarray] = None, solver: str = 'maxflow') -> RPEEEResult:
    """Constraining shell (maximum closure of block values under slope precedence).

    Args:
        block_model: ``BlockModel`` giving the regular grid (``extent``, ``resolution``).
        block_value: ``BlockValue`` from ``block_value()``, or a plain ``(n_cells,)``
            value array (plant feed is then taken as the cells with positive value, and tonnes
            come from the block model's density when it has one).
        slopes: Slope specification (number or azimuth sectors). With a ``BlockValue``
            it must equal ``params.slope_deg``.
        topography_mask: bool ``(n_cells,)``, True above topography; ``None`` uses
            ``block_model.masks['above_topography']`` when present.
        solver: ``'maxflow'`` (min cut with ``scipy.sparse.csgraph.maximum_flow``).

    Returns:
        ``RPEEEResult`` with step ``'shell'`` (see the module docstring).
    """
    if solver not in SOLVERS:
        raise ValueError(f"solver must be one of {SOLVERS}, got {solver!r}")
    pairs = normalize_slopes(slopes)
    problem = _problem(block_model, block_value, pairs, topography_mask)
    resolution = tuple(int(r) for r in block_model.resolution)
    pattern = precedence_pattern(pairs, _cell_size(block_model), resolution)
    arcs = _precedence_arcs(resolution, pattern.offsets)
    inside, stats = _max_closure(problem.values, arcs, _closure_scale(problem.values), solver)
    return _shell_result(block_model, problem, inside, stats, pattern)


def nested_shells(block_model: 'BlockModel', grade_variable: str, params: EconomicParameters,
                  revenue_factors: Sequence[float], *, density, grade_factor: float,
                  topography_mask: Optional[np.ndarray] = None, solver: str = 'maxflow') -> List[RPEEEResult]:
    """Constraining shells for several revenue factors, nested and in ascending order.

    ``params.revenue_factor`` is replaced by each value of ``revenue_factors`` (sorted
    ascending, duplicates removed); slopes are ``params.slope_deg``. One precedence
    graph and one integer scale (from the largest revenue factor) serve every shell,
    so the smallest optimal closures are nested exactly. Each result's record carries
    ``revenue_factor`` and ``nested_series`` (all factors); nesting is checked.
    """
    if solver not in SOLVERS:
        raise ValueError(f"solver must be one of {SOLVERS}, got {solver!r}")
    factors = sorted({float(f) for f in revenue_factors})
    if not factors:
        raise ValueError("revenue_factors must not be empty")
    values = [block_value(block_model, grade_variable, replace(params, revenue_factor=f), density=density,
                          grade_factor=grade_factor) for f in factors]
    problems = [_problem(block_model, v, params.slope_deg, topography_mask) for v in values]
    resolution = tuple(int(r) for r in block_model.resolution)
    pattern = precedence_pattern(params.slope_deg, _cell_size(block_model), resolution)
    arcs = _precedence_arcs(resolution, pattern.offsets)
    scale = min(_closure_scale(p.values) for p in problems)
    results, previous = [], None
    for factor, problem in zip(factors, problems):
        inside, stats = _max_closure(problem.values, arcs, scale, solver)
        if previous is not None and (previous & ~inside).any():
            raise RuntimeError("shells are not nested; please report this (a common scale should prevent it)")
        previous = inside
        results.append(_shell_result(block_model, problem, inside, stats, pattern,
                                     extra=dict(revenue_factor=factor, nested_series=factors)))
    return results
