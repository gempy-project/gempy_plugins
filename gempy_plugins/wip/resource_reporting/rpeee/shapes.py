"""Spatial steps of the economic-extraction (RPEEE) test: surfaces, solids, polygons, contiguity (wip).

Every function returns a one-step ``contracts.RPEEEResult`` (True = cell kept) and
never modifies the block model. Cells are tested at their **centre**
(``BlockModel.cell_centers``); this cell-centre rule is recorded.

* ``mask_from_surface``: keep cells above or below a surface (a callable
  ``z = f(x, y)``, a regular ``(x, y, z)`` grid or scattered ``(n, 3)`` points),
  e.g. topography, a depletion (mined-out) surface or a depth limit.
* ``below_topography``: keep cells under topography, read-only from the frozen
  ``BlockModel.masks['above_topography']`` (C3; True above topography).
* ``mask_from_mesh``: keep cells inside or outside a closed triangle mesh (pyvista
  when available, else a numpy ray-parity test), e.g. mined-out solids.
* ``mask_from_polygons``, ``licence_mask``, ``depletion_mask``: keep cells inside or
  outside plan-view polygons, optionally limited to an elevation range.
* ``min_contiguous_volume``: drop connected groups of kept cells smaller than a
  CP-chosen volume (a continuity diagnostic, not a mining shape).

Not a compliance tool: the surfaces, solids, polygons and the minimum volume are the
Competent Person's choices; nothing here has a default threshold.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Callable, List, Optional, Sequence, Tuple, Union

import numpy as np

from ..contracts import RPEEEResult, jsonable
from .cutoff import _required_text

if TYPE_CHECKING:  # pragma: no cover
    from gempy_plugins.property_estimation.block_model import BlockModel

__all__ = ['mask_from_surface', 'below_topography', 'mask_from_mesh', 'mask_from_polygons', 'licence_mask',
           'depletion_mask', 'min_contiguous_volume', 'CONNECTIVITY']

CELL_RULE = 'cell centre'

#: Connectivity names (and neighbour counts) -> ``scipy.ndimage.generate_binary_structure`` rank.
CONNECTIVITY = {'face': 1, 'edge': 2, 'vertex': 3, 6: 1, 18: 2, 26: 3}

# Point x triangle pairs evaluated per chunk by the numpy ray-parity test (memory knob, not a threshold).
_RAY_CHUNK_ELEMENTS = 4_000_000


# ---------------------------------------------------------------------------
# surfaces
# ---------------------------------------------------------------------------

def mask_from_surface(block_model: 'BlockModel', surface, *, keep: str, name: str, basis: str) -> RPEEEResult:
    """Keep the cells whose centre lies above (``z > s(x, y)``) or below (``z <= s(x, y)``) a surface.

    Args:
        block_model: The block model (not modified).
        surface: One of
            * a callable ``f(x, y) -> z`` taking and returning arrays;
            * a regular grid ``(x (nx,), y (ny,), z (nx, ny))`` with ascending ``x``
              and ``y``, interpolated bilinearly;
            * scattered points ``(n, 3)``, interpolated linearly on their Delaunay
              triangulation (e.g. ``geo_model.grid.topography.values``).
        keep: ``'above'`` or ``'below'`` (required).
        name: Step name (e.g. ``'topography'``, ``'depletion_surface'``).
        basis: CP's description of the surface and why it limits the resource.

    A cell centre where the surface is undefined (outside a grid or the points' hull)
    raises ``ValueError``: extend the surface rather than guess.
    """
    if keep not in ('above', 'below'):
        raise ValueError(f"keep must be 'above' or 'below', got {keep!r}")
    name, basis = _required_text(name, 'name'), _required_text(basis, 'basis')
    centers = _centers(block_model)
    surface_z, kind = _evaluate_surface(surface, centers[:, 0], centers[:, 1])
    undefined = ~np.isfinite(surface_z)
    if undefined.any():
        raise ValueError(f"the surface is undefined at {int(undefined.sum())} cell centres; "
                         f"extend it to cover the block model")
    mask = centers[:, 2] > surface_z if keep == 'above' else centers[:, 2] <= surface_z
    record = dict(step=name, kind='surface', surface=kind, keep=keep, basis=basis, cell_rule=CELL_RULE,
                  comparison='z > surface' if keep == 'above' else 'z <= surface',
                  surface_z_range=[float(surface_z.min()), float(surface_z.max())], retained_cells=int(mask.sum()))
    return RPEEEResult(mask=mask, record=record, steps={name: mask.copy()})


def below_topography(block_model: 'BlockModel', *, name: str = 'topography') -> RPEEEResult:
    """Keep the cells under topography, from ``block_model.masks['above_topography']`` (read-only).

    The mask is the frozen C3 convention (True above topography, set by
    ``BlockModel.from_geo_model``); it is read, never written. Without it, raise
    ``ValueError`` (use ``mask_from_surface(..., keep='below')`` with the topography).
    """
    above = block_model.masks.get('above_topography') if block_model.masks else None
    if above is None:
        raise ValueError("block_model.masks has no 'above_topography' mask; build the block model from a model with "
                         "topography, or use mask_from_surface(block_model, topography, keep='below', ...)")
    above = np.asarray(above, dtype=bool).reshape(-1)
    if above.size != block_model.n_cells:
        raise ValueError("masks['above_topography'] does not match the block model")
    mask = ~above
    name = _required_text(name, 'name')
    record = dict(step=name, kind='topography', source="block_model.masks['above_topography']",
                  basis='cells under the model topography (cell rule of BlockModel.from_geo_model)',
                  retained_cells=int(mask.sum()))
    return RPEEEResult(mask=mask, record=record, steps={name: mask.copy()})


def _evaluate_surface(surface, x, y):
    if callable(surface):
        z = np.asarray(surface(x, y), dtype=float)
        z = np.broadcast_to(z, x.shape).astype(float)
        return z, 'callable'
    if isinstance(surface, (tuple, list)) and len(surface) == 3:
        from scipy.interpolate import RegularGridInterpolator

        gx, gy, gz = (np.asarray(a, dtype=float) for a in surface)
        if gx.ndim != 1 or gy.ndim != 1 or gz.shape != (gx.size, gy.size):
            raise ValueError("a gridded surface is (x (nx,), y (ny,), z (nx, ny))")
        interpolator = RegularGridInterpolator((gx, gy), gz, method='linear', bounds_error=False, fill_value=np.nan)
        return interpolator(np.column_stack((x, y))), 'regular grid (bilinear)'
    points = np.asarray(surface, dtype=float)
    if points.ndim == 2 and points.shape[1] == 3:
        from scipy.interpolate import LinearNDInterpolator

        interpolator = LinearNDInterpolator(points[:, :2], points[:, 2], fill_value=np.nan)
        return np.asarray(interpolator(x, y), dtype=float), 'scattered points (linear on Delaunay triangles)'
    raise ValueError("surface must be a callable f(x, y), a grid (x, y, z) or an (n, 3) point array")


# ---------------------------------------------------------------------------
# closed meshes
# ---------------------------------------------------------------------------

def mask_from_mesh(block_model: 'BlockModel', mesh, *, keep: str, name: str, basis: str,
                   method: str = 'auto') -> RPEEEResult:
    """Keep the cells whose centre is inside (or outside) a closed triangle mesh.

    Args:
        mesh: ``(vertices (n, 3), faces)`` with triangle ``faces`` ``(m, 3)`` (or the
            flat pyvista layout ``[3, a, b, c, ...]``), or a pyvista ``PolyData``.
        keep: ``'inside'`` or ``'outside'`` (required); e.g. ``'outside'`` to remove a
            mined-out solid.
        name: Step name; ``basis``: CP's description of the solid.
        method: ``'pyvista'`` (``select_interior_points`` with the winding-independent
            ``'cell_locator'``), ``'numpy'`` (vertical
            ray-parity test) or ``'auto'`` (pyvista if installed, else numpy). The
            method used is recorded.

    The mesh must be closed (every edge shared by exactly two triangles), else
    ``ValueError``. Cell centres lying exactly on the mesh may fall either way.
    """
    if keep not in ('inside', 'outside'):
        raise ValueError(f"keep must be 'inside' or 'outside', got {keep!r}")
    if method not in ('auto', 'pyvista', 'numpy'):
        raise ValueError(f"method must be 'auto', 'pyvista' or 'numpy', got {method!r}")
    name, basis = _required_text(name, 'name'), _required_text(basis, 'basis')
    vertices, faces = _triangles(mesh)
    _check_closed(faces)
    centers = _centers(block_model)
    used = method
    if method == 'auto':
        try:
            from gempy_plugins.optional_dependencies import require_pyvista
            require_pyvista()
            used = 'pyvista'
        except ImportError:
            used = 'numpy'
    inside = _inside_pyvista(vertices, faces, centers) if used == 'pyvista' else _inside_ray_parity(
        vertices, faces, centers)
    mask = inside if keep == 'inside' else ~inside
    record = dict(step=name, kind='mesh', keep=keep, basis=basis, cell_rule=CELL_RULE, method=used,
                  n_vertices=int(len(vertices)), n_triangles=int(len(faces)),
                  mesh_bounds=[float(v) for pair in zip(vertices.min(0), vertices.max(0)) for v in pair],
                  cells_inside=int(inside.sum()), retained_cells=int(mask.sum()))
    return RPEEEResult(mask=mask, record=record, steps={name: mask.copy()})


def _triangles(mesh):
    if hasattr(mesh, 'points') and hasattr(mesh, 'faces'):          # pyvista PolyData
        mesh = mesh.triangulate()
        vertices = np.asarray(mesh.points, dtype=float)
        faces = np.asarray(mesh.faces).reshape(-1, 4)[:, 1:]
        return vertices, faces.astype(np.int64)
    if not isinstance(mesh, (tuple, list)) or len(mesh) != 2:
        raise ValueError("mesh must be (vertices, faces) or a pyvista PolyData")
    vertices = np.asarray(mesh[0], dtype=float)
    faces = np.asarray(mesh[1])
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("mesh vertices must be (n, 3)")
    if faces.ndim == 1:
        if faces.size % 4 or not np.all(faces.reshape(-1, 4)[:, 0] == 3):
            raise ValueError("flat faces must be triangles in the pyvista layout [3, a, b, c, ...]")
        faces = faces.reshape(-1, 4)[:, 1:]
    if faces.ndim != 2 or faces.shape[1] != 3 or not np.issubdtype(faces.dtype, np.integer):
        raise ValueError("mesh faces must be an integer (m, 3) triangle array")
    if faces.size == 0 or faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("mesh faces reference missing vertices")
    return vertices, faces.astype(np.int64)


def _check_closed(faces: np.ndarray) -> None:
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    if np.any(counts != 2):
        raise ValueError(f"mesh is not closed: {int(np.sum(counts != 2))} edges are not shared by exactly two "
                         f"triangles")


def _inside_pyvista(vertices, faces, centers):
    from gempy_plugins.optional_dependencies import require_pyvista

    pv = require_pyvista()
    surface = pv.PolyData(vertices, np.column_stack((np.full(len(faces), 3), faces)).ravel())
    points = pv.PolyData(centers)
    if hasattr(points, 'select_interior_points'):              # pyvista >= 0.47
        # 'cell_locator' (vtkSelectEnclosedPoints) does not depend on the face winding;
        # the default 'signed_distance' inverts the result for inward-wound meshes.
        selected = points.select_interior_points(surface, method='cell_locator', check_surface=True)
        return np.asarray(selected.point_data['selected_points']).astype(bool)
    selected = points.select_enclosed_points(surface, check_surface=True)
    return np.asarray(selected.point_data['SelectedPoints']).astype(bool)


def _inside_ray_parity(vertices, faces, centers):
    """Even-odd count of mesh crossings by a vertical ray from each point towards +z.

    The ray's (x, y) is shifted by a tiny irrational fraction of the mesh size so that
    it never passes exactly through an edge or a vertex of the projected triangles.
    """
    lo, hi = vertices.min(0), vertices.max(0)
    inside = np.zeros(len(centers), dtype=bool)
    candidates = np.flatnonzero(np.all((centers >= lo) & (centers <= hi), axis=1))
    if candidates.size == 0:
        return inside
    scale = float(np.max(hi - lo)) or 1.0
    px = centers[candidates, 0] + scale * 1e-9 * math.sqrt(2.0)
    py = centers[candidates, 1] + scale * 1e-9 * math.sqrt(3.0)
    pz = centers[candidates, 2]
    tri = vertices[faces]                                     # (m, 3 vertices, 3 coords)
    x0, y0, z0 = (tri[:, 0, k] for k in range(3))
    x1, y1, z1 = (tri[:, 1, k] for k in range(3))
    x2, y2, z2 = (tri[:, 2, k] for k in range(3))
    det = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    valid = np.abs(det) > 1e-12 * scale * scale               # vertical faces never cross a vertical ray
    crossings = np.zeros(candidates.size, dtype=np.int64)
    chunk = max(1, _RAY_CHUNK_ELEMENTS // candidates.size)
    index = np.flatnonzero(valid)
    for start in range(0, index.size, chunk):
        t = index[start:start + chunk][:, None]
        dx, dy = px[None, :] - x2[t], py[None, :] - y2[t]
        a = ((y1[t] - y2[t]) * dx + (x2[t] - x1[t]) * dy) / det[t]
        b = ((y2[t] - y0[t]) * dx + (x0[t] - x2[t]) * dy) / det[t]
        c = 1.0 - a - b
        hit = (a >= 0) & (b >= 0) & (c >= 0)
        z_hit = a * z0[t] + b * z1[t] + c * z2[t]
        crossings += np.sum(hit & (z_hit > pz[None, :]), axis=0)
    inside[candidates] = crossings % 2 == 1
    return inside


# ---------------------------------------------------------------------------
# plan-view polygons (licence, depletion)
# ---------------------------------------------------------------------------

def mask_from_polygons(block_model: 'BlockModel', polygons, *, keep: str, name: str, basis: str,
                       z_range: Optional[Tuple[Optional[float], Optional[float]]] = None) -> RPEEEResult:
    """Keep the cells whose centre is inside (or outside) plan-view polygons.

    Args:
        polygons: One polygon or a sequence of them. A polygon is an ``(k, 2)`` (or
            ``(k, 3)``, z ignored) vertex ring, or a shapely-like ``Polygon`` /
            ``MultiPolygon`` (``exterior``/``interiors``/``geoms``; holes respected).
            Rings of one polygon combine by the even-odd rule; polygons combine by union.
        keep: ``'inside'`` or ``'outside'`` (required).
        name: Step name; ``basis``: CP's description (e.g. licence number and date).
        z_range: Optional ``(z_min, z_max)`` limiting the polygon prism vertically
            (inclusive; ``None`` leaves a side open). ``None`` means the full column.
    """
    if keep not in ('inside', 'outside'):
        raise ValueError(f"keep must be 'inside' or 'outside', got {keep!r}")
    name, basis = _required_text(name, 'name'), _required_text(basis, 'basis')
    centers = _centers(block_model)
    rings_per_polygon = _polygon_rings(polygons)
    inside = np.zeros(len(centers), dtype=bool)
    for rings in rings_per_polygon:
        parity = np.zeros(len(centers), dtype=bool)
        for ring in rings:
            parity ^= _point_in_ring(centers[:, 0], centers[:, 1], ring)
        inside |= parity
    z_record = None
    if z_range is not None:
        if not isinstance(z_range, (tuple, list)) or len(z_range) != 2:
            raise ValueError("z_range must be (z_min, z_max), with None for an open side")
        z_min, z_max = (None if v is None else float(v) for v in z_range)
        if z_min is not None:
            inside &= centers[:, 2] >= z_min
        if z_max is not None:
            inside &= centers[:, 2] <= z_max
        z_record = [z_min, z_max]
    mask = inside if keep == 'inside' else ~inside
    record = dict(step=name, kind='polygons', keep=keep, basis=basis, cell_rule=CELL_RULE,
                  n_polygons=len(rings_per_polygon), n_rings=sum(len(r) for r in rings_per_polygon),
                  polygon_rule='even-odd within a polygon, union across polygons', z_range=z_record,
                  cells_inside=int(inside.sum()), retained_cells=int(mask.sum()))
    return RPEEEResult(mask=mask, record=jsonable(record), steps={name: mask.copy()})


def licence_mask(block_model: 'BlockModel', polygons, *, basis: str, name: str = 'licence',
                 z_range: Optional[Tuple[Optional[float], Optional[float]]] = None) -> RPEEEResult:
    """Keep cells inside the licence (tenement) polygons (``mask_from_polygons(keep='inside')``)."""
    return mask_from_polygons(block_model, polygons, keep='inside', name=name, basis=basis, z_range=z_range)


def depletion_mask(block_model: 'BlockModel', polygons, *, z_range: Optional[Tuple[Optional[float], Optional[float]]],
                   basis: str, name: str = 'depletion') -> RPEEEResult:
    """Remove cells inside mined-out polygon prisms (``mask_from_polygons(keep='outside')``).

    ``z_range`` is required (pass ``(None, None)`` for the full column) so the depleted
    elevation range is always stated. For mined-out solids use ``mask_from_mesh`` and
    for a mined-out surface ``mask_from_surface``.
    """
    if z_range is None:
        raise ValueError("z_range is required for depletion; pass (None, None) to deplete the full column")
    return mask_from_polygons(block_model, polygons, keep='outside', name=name, basis=basis, z_range=z_range)


def _polygon_rings(polygons) -> List[List[np.ndarray]]:
    def rings_of(polygon):
        if hasattr(polygon, 'geoms'):                         # MultiPolygon
            return [r for p in polygon.geoms for r in rings_of(p)]
        if hasattr(polygon, 'exterior'):                      # shapely Polygon
            return [[_ring(polygon.exterior.coords)] + [_ring(i.coords) for i in polygon.interiors]]
        return [[_ring(polygon)]]

    if hasattr(polygons, 'geoms') or hasattr(polygons, 'exterior'):
        return rings_of(polygons)
    try:
        single = np.asarray(polygons, dtype=float)
    except (TypeError, ValueError):                           # ragged: a sequence of polygons
        single = None
    if single is not None and single.ndim == 2:
        return [[_ring(single)]]
    polygons = list(polygons)
    if not polygons:
        raise ValueError("polygons must not be empty")
    return [rings for polygon in polygons for rings in rings_of(polygon)]


def _ring(coords) -> np.ndarray:
    ring = np.asarray(coords, dtype=float)
    if ring.ndim != 2 or ring.shape[1] not in (2, 3) or len(ring) < 3:
        raise ValueError("a polygon ring is an (k >= 3, 2) array of vertices")
    return ring[:, :2]


def _point_in_ring(x: np.ndarray, y: np.ndarray, ring: np.ndarray) -> np.ndarray:
    """Even-odd (crossing-number) test of points against one closed ring."""
    inside = np.zeros(x.shape, dtype=bool)
    xs, ys = ring[:, 0], ring[:, 1]
    for i in range(len(ring)):
        xi, yi, xj, yj = xs[i], ys[i], xs[i - 1], ys[i - 1]
        if yi == yj:
            continue
        crosses = (yi > y) != (yj > y)
        x_cross = (xj - xi) * (y - yi) / (yj - yi) + xi
        inside ^= crosses & (x < x_cross)
    return inside


# ---------------------------------------------------------------------------
# contiguity
# ---------------------------------------------------------------------------

def min_contiguous_volume(mask: Union[np.ndarray, RPEEEResult], block_model: 'BlockModel', *, volume_m3: float,
                          connectivity: Union[str, int]) -> RPEEEResult:
    """Drop connected groups of kept cells whose volume is below ``volume_m3`` (both required).

    Groups are the connected components of ``mask`` on the regular grid
    (``scipy.ndimage.label``) with ``connectivity`` ``'face'`` (6 neighbours),
    ``'edge'`` (18) or ``'vertex'`` (26). A group's volume is the sum of
    ``cell_volume x`` modelled volume fraction over its cells (``cell_volume`` alone
    when the block model has no ``volume_fraction``), and a group is kept when its
    volume is ``>= volume_m3``. ``mask`` may be a bool array or an ``RPEEEResult``
    (its ``mask``). The returned step ``'contiguity'`` is a subset of ``mask``;
    combine it with the input steps via ``rpeee.combine``.

    This is a continuity diagnostic on grid cells; it does not make a mining shape.
    """
    from scipy import ndimage

    if isinstance(mask, RPEEEResult):
        mask = mask.mask
    mask = np.asarray(mask)
    if mask.dtype != bool or mask.shape != (block_model.n_cells,):
        raise ValueError(f"mask must be a boolean array ({block_model.n_cells},)")
    if isinstance(volume_m3, bool) or not math.isfinite(float(volume_m3)) or float(volume_m3) < 0:
        raise ValueError("volume_m3 must be a finite, non-negative volume in m3")
    volume_m3 = float(volume_m3)
    if isinstance(connectivity, bool) or connectivity not in CONNECTIVITY:
        raise ValueError(f"connectivity must be one of 'face', 'edge', 'vertex' (or 6, 18, 26), got {connectivity!r}")
    rank = CONNECTIVITY[connectivity]
    structure = ndimage.generate_binary_structure(3, rank)
    labels, n_components = ndimage.label(block_model.reshape(mask), structure=structure)
    labels = labels.reshape(-1)
    if block_model.volume_fraction:
        cell_volumes = float(block_model.cell_volume) * block_model.domain_volume_fraction()
        measure = 'sum of cell_volume x modelled volume fraction'
    else:
        cell_volumes = np.full(block_model.n_cells, float(block_model.cell_volume))
        measure = 'sum of cell_volume'
    component_volume = np.bincount(labels, weights=cell_volumes, minlength=n_components + 1)
    component_volume[0] = 0.
    keep_component = component_volume >= volume_m3
    keep_component[0] = False
    kept = keep_component[labels] & mask
    sizes = component_volume[1:]
    kept_sizes, removed_sizes = sizes[keep_component[1:]], sizes[~keep_component[1:]]
    names = {1: 'face', 2: 'edge', 3: 'vertex'}
    record = dict(
        step='contiguity', kind='minimum contiguous volume', volume_m3=volume_m3,
        connectivity=names[rank], neighbours={1: 6, 2: 18, 3: 26}[rank], volume_measure=measure,
        cell_volume_m3=float(block_model.cell_volume), comparison='component volume >= volume_m3',
        n_components=int(n_components), n_components_kept=int(kept_sizes.size),
        kept_volume_m3=float(kept_sizes.sum()), removed_volume_m3=float(removed_sizes.sum()),
        removed_cells=int(np.sum(mask & ~kept)),
        smallest_kept_volume_m3=float(kept_sizes.min()) if kept_sizes.size else None,
        largest_removed_volume_m3=float(removed_sizes.max()) if removed_sizes.size else None,
        note='continuity diagnostic on regular-grid cells; not a mining shape', retained_cells=int(kept.sum()),
    )
    return RPEEEResult(mask=kept, record=record, steps={'contiguity': kept.copy()})


def _centers(block_model: 'BlockModel') -> np.ndarray:
    centers = np.asarray(block_model.cell_centers, dtype=float).reshape(-1, 3)
    if len(centers) != block_model.n_cells:
        raise ValueError("block_model.cell_centers does not match its resolution")
    return centers
