"""Regular block model built from a computed GemPy model (owner: A4).

Contract C3 (frozen in Wave 0, see ``wip/resource_reporting/DESIGN.md``):

* **Cell order.** ``n_cells = prod(resolution)``; every per-cell array is flat
  ``(n_cells,)`` in ``geo_model.grid.regular_grid.values`` order, which is C order over
  ``resolution = (nx, ny, nz)`` (x slowest, z fastest). The same order as
  ``solutions.raw_arrays.lith_block`` and ``lith_block.reshape(resolution).ravel()``.
  Use ``values.reshape(resolution)`` to get a 3-D view.
* **Active embedding nodes.** Geological-coordinate embeddings
  (``LandmarkGeologicalEmbedding``, one per unit) index *active nodes*;
  ``embedding.node_indices[i]`` is the flat cell index of active node ``i``
  (``node_indices == flatnonzero(metric.active_mask)``, sorted ascending). Scatter with
  ``scatter_active_nodes`` and gather with ``gather_active_nodes``. Tetrahedral
  embeddings (1-D ``grid_shape``) are out of scope for ``BlockModel``.
* **Units.** Coordinates and lengths in m, ``cell_volume`` in m3, density in t/m3,
  tonnes in t. Density has no default: it is set explicitly with a recorded basis
  (``'dry'`` or ``'wet'``).
* ``volume_fraction[key]`` is the fraction of each cell's volume inside domain ``key``
  (``(lith_id, fault_id)``), from supersampling; with ``supersample=1`` it is the 0/1
  stair-step indicator of ``lith_block``/``fault_block``. Fractions over all keys sum
  to 1 per cell (cells above topography belong to no key and sum to 0).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, Mapping, Optional, Tuple, Union

import numpy as np

if TYPE_CHECKING:
    import gempy as gp
    from gempy_plugins.property_estimation.domains import DomainGroup, DomainKey
    from gempy_plugins.property_estimation.kriging import PropertyField


def scatter_active_nodes(values, node_indices: np.ndarray, n_cells: int, fill=np.nan) -> np.ndarray:
    """Place active-node values into a flat ``(n_cells,)`` (or ``(..., n_cells)``) array.

    ``values`` has shape ``(n_active,)`` or ``(n_batch, n_active)`` (numpy or torch);
    ``full[..., node_indices] = values`` and ``fill`` elsewhere.
    """
    if hasattr(values, 'detach'):
        values = values.detach().cpu().numpy()
    values = np.asarray(values)
    node_indices = np.asarray(node_indices)
    if values.shape[-1] != len(node_indices):
        raise ValueError(f"values have {values.shape[-1]} active nodes, node_indices has {len(node_indices)}")
    dtype = np.result_type(values.dtype, np.asarray(fill).dtype)
    full = np.full(values.shape[:-1] + (int(n_cells),), fill, dtype=dtype)
    full[..., node_indices] = values
    return full


def gather_active_nodes(full: np.ndarray, node_indices: np.ndarray) -> np.ndarray:
    """Inverse of ``scatter_active_nodes``: ``full[..., node_indices]`` for flat
    ``(n_cells,)`` or ``(n_batch, n_cells)`` input (ravel ``resolution``-shaped arrays first)."""
    return np.asarray(full)[..., np.asarray(node_indices)]


@dataclass
class BlockModel:
    """Flat per-cell block model (contract C3).

    Args:
        extent: ``(xmin, xmax, ymin, ymax, zmin, zmax)`` in m.
        resolution: ``(nx, ny, nz)``.
        cell_centers: ``(n_cells, 3)``, equal to ``regular_grid.values``.
        cell_volume: m3 per cell (``dx * dy * dz``).
        lith: ``(n_cells,)`` int lith_block ids.
        fault: ``(n_cells,)`` int fault_block ids.
        volume_fraction: DomainKey -> ``(n_cells,)`` float in [0, 1].
        fields: variable name -> ``(n_cells,)`` float (property units).
        density: ``(n_cells,)`` float t/m3, or ``None`` until ``set_density``.
        density_basis: ``'dry'``/``'wet'`` once density is set.
        masks: name -> ``(n_cells,)`` bool (e.g. ``'above_topography'``, ``'licence'``).
        metadata: JSON-friendly provenance (supersample, model name ...).
        domain_density: DomainKey -> t/m3 when density was set from a per-domain mapping
            (``set_density``), else ``None``. ``tonnage.cell_tonnes`` then weights each
            requested key's fraction by its own density.
    """
    extent: Tuple[float, float, float, float, float, float]
    resolution: Tuple[int, int, int]
    cell_centers: np.ndarray
    cell_volume: float
    lith: np.ndarray
    fault: np.ndarray
    volume_fraction: Dict['DomainKey', np.ndarray] = field(default_factory=dict)
    fields: Dict[str, np.ndarray] = field(default_factory=dict)
    density: Optional[np.ndarray] = None
    density_basis: Optional[str] = None
    masks: Dict[str, np.ndarray] = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)
    domain_density: Optional[Dict['DomainKey', float]] = None

    @property
    def n_cells(self) -> int:
        return int(np.prod(self.resolution))

    @classmethod
    def from_geo_model(cls, geo_model: 'gp.data.GeoModel', *, supersample: int = 1) -> 'BlockModel':
        """Build from a computed model's dense regular grid.

        ``supersample=s`` evaluates lithology at ``s**3`` sub-points per cell to estimate
        ``volume_fraction`` (recorded in ``metadata['supersample']``).

        * ``s == 1``: ``volume_fraction`` is the 0/1 indicator of ``lith_block`` and
          ``fault_block`` (exact by construction, no new evaluation).
        * ``s > 1``: the model's fixed-weight field evaluator
          (``gempy.prepare_field_evaluator``, no new solve) is queried at the midpoints
          of an ``s x s x s`` sub-grid of every cell. Each sub-point gets a lith id
          (``classify_units`` + the production ``unit_ids``) and a fault-block id
          (looked up from its side of every fault, with the side -> ``fault_block``
          table learnt at the cell centres). The fraction of a key is its share of
          the ``s**3`` sub-points. The error of a contact volume is bounded by the
          cells the contact crosses times ``1 / s`` of their volume.
        * Before using sub-points, the same evaluation is checked at the cell centres
          against ``lith_block``/``fault_block``. A centre lying on a surface (its
          scalar within a small numerical tolerance, 1 % of the scalar change across
          the cell, of a surface value, and its ``lith_block`` unit met inside the
          cell) may be rounded to the other side by the evaluator; ``lith_block``
          stands for it and the count is recorded in
          ``metadata['centres_on_surface_from_lith_block']``. Any other disagreement
          raises ``ValueError`` naming the flat cell indices. A sub-point whose fault-side pattern never occurs at a cell
          centre takes its cell's ``fault_block`` id; how many did so is recorded in
          ``metadata['fault_subpoints_from_cell']``.
        * Topography (``regular_grid.mask_topo``, True above the surface) is applied
          per cell: every fraction is 0 in a cell above topography, also for
          ``s > 1`` (recorded as ``metadata['topography_resolution'] = 'cell'``). The
          mask is stored as ``masks['above_topography']``.

        The engine backend must be the one used by the last ``gp.compute_model``
        (the field evaluator refuses otherwise); recompute the model if it changed.
        """
        if isinstance(supersample, bool) or int(supersample) != supersample or int(supersample) < 1:
            raise ValueError(f"supersample must be a positive integer, got {supersample!r}")
        supersample = int(supersample)
        if getattr(geo_model, 'solutions', None) is None or geo_model.solutions.raw_arrays is None:
            raise ValueError("geo_model has no solutions: run gp.compute_model first")
        grid = geo_model.grid.regular_grid
        resolution = tuple(int(n) for n in grid.resolution)
        n_cells = int(np.prod(resolution))
        extent = tuple(float(v) for v in np.asarray(grid.extent, dtype=float))
        spacing = (np.asarray(extent[1::2]) - np.asarray(extent[::2])) / np.asarray(resolution)
        centers = np.asarray(grid.values, dtype=float).reshape(-1, 3)
        raw = geo_model.solutions.raw_arrays
        lith = np.asarray(raw.lith_block).ravel().astype(np.int64)
        fault = np.asarray(raw.fault_block).ravel().astype(np.int64)
        if fault.size == 0:
            fault = np.zeros(n_cells, dtype=np.int64)
        if len(centers) != n_cells or lith.size != n_cells or fault.size != n_cells:
            raise ValueError("lith_block/fault_block do not match the regular grid; recompute the model "
                             "with the dense regular grid active")

        masks: Dict[str, np.ndarray] = {}
        mask_topo = np.asarray(getattr(grid, 'mask_topo', np.empty(0)))
        above = np.zeros(n_cells, dtype=bool)
        if mask_topo.size:
            if mask_topo.size != n_cells:
                raise ValueError("regular_grid.mask_topo does not match the regular grid")
            above = mask_topo.astype(bool).ravel()
            masks['above_topography'] = above.copy()

        metadata = dict(supersample=supersample, cell_order='C over (nx, ny, nz), x slowest, z fastest',
                        model_name=getattr(getattr(geo_model, 'meta', None), 'name', None),
                        topography_resolution='cell' if mask_topo.size else None)
        if supersample == 1:
            metadata['volume_fraction_method'] = 'cell_indicator'
            keys = np.unique(np.column_stack((lith, fault)), axis=0)
            volume_fraction = {(int(l), int(f)): ((lith == l) & (fault == f) & ~above).astype(float)
                               for l, f in keys}
        else:
            volume_fraction, extra = _supersampled_fractions(geo_model, centers, spacing, lith, fault, supersample)
            for key in volume_fraction:
                volume_fraction[key][above] = 0.
            metadata.update(extra)
        return cls(extent=extent, resolution=resolution, cell_centers=centers.copy(),
                   cell_volume=float(np.prod(spacing)), lith=lith, fault=fault, volume_fraction=volume_fraction,
                   masks=masks, metadata=metadata)

    def add_field(self, name: str, values: np.ndarray, *, unit: Optional[str] = None) -> None:
        """Store a field given flat ``(n_cells,)`` or ``resolution``-shaped values (stored flat).

        ``unit`` (e.g. ``'g/t'``) is written to ``metadata['units'][name]``; ``None``
        leaves any unit already recorded for ``name`` unchanged.
        """
        if not isinstance(name, str) or not name:
            raise ValueError("field name must be a non-empty string")
        self.fields[name] = self._flat(values, name)
        if unit is not None:
            self.metadata.setdefault('units', {})[name] = str(unit)

    def add_property_field(self, field_: 'PropertyField', name: Optional[str] = None, *,
                           unit: Optional[str] = None) -> None:
        """Store ``field_.values`` (and its C6 diagnostics, prefixed ``'<name>:'``) under ``name or field_.name``.

        Per-cell diagnostics (arrays with ``n_cells`` values) become fields
        ``'<name>:<key>'``; scalar (metadata) diagnostics go to
        ``metadata['field_metadata'][name]``, together with the field's ``domain_keys``.
        Engine diagnostics over active nodes must be scattered to ``n_cells`` first
        (``scatter_active_nodes``). ``unit`` is the unit of the values (see ``add_field``).
        """
        name = name or getattr(field_, 'name', None)
        if not name:
            raise ValueError("a name is required: pass name= or set PropertyField.name")
        self.add_field(name, field_.values, unit=unit)
        scalars = {}
        for key, value in (field_.diagnostics or {}).items():
            if np.ndim(value) == 0:
                scalars[key] = value.item() if isinstance(value, np.generic) else value
            else:
                self.add_field(f"{name}:{key}", value)
        info = self.metadata.setdefault('field_metadata', {}).setdefault(name, {})
        info['domain_keys'] = [[int(k[0]), int(k[1])] for k in field_.domain_keys]
        info['diagnostics'] = scalars

    def set_density(self, density: Union[float, np.ndarray, Mapping['DomainKey', float]], *, basis: str) -> None:
        """Set density in t/m3 (scalar, per-cell array or per-domain mapping); ``basis`` is required.

        ``basis`` is ``'dry'`` or ``'wet'``. A mapping ``{DomainKey: density}`` is kept
        in ``domain_density``, and ``self.density`` gets each cell's volume-weighted
        mean ``sum_k f_k rho_k / sum_k f_k`` (for consumers that need one density per
        cell). ``cell_tonnes`` uses the mapping itself: ``cell_volume * sum_k f_k rho_k``
        over the requested keys, so per-domain tonnes are exact in cells shared by
        domains of different density. A cell with a positive fraction of a key missing
        from the mapping (or mapped to NaN) gets NaN density (and NaN tonnes for any request including that
        key), so missing density is never hidden. A scalar or per-cell array clears
        ``domain_density``. Densities must be positive where finite.
        """
        if basis not in ('dry', 'wet'):
            raise ValueError(f"basis must be 'dry' or 'wet', got {basis!r} (there is no default basis)")
        if isinstance(density, Mapping):
            mapping = {(int(k[0]), int(k[1])): float(v) for k, v in density.items()}
            weighted = np.zeros(self.n_cells)
            covered = np.zeros(self.n_cells)
            missing = np.zeros(self.n_cells, dtype=bool)
            for key, fraction in self.volume_fraction.items():
                fraction = np.asarray(fraction, dtype=float)
                if key in mapping and np.isfinite(mapping[key]):
                    weighted += fraction * mapping[key]
                    covered += fraction
                else:
                    missing |= fraction > 0
            with np.errstate(invalid='ignore', divide='ignore'):
                values = np.where(covered > 0, weighted / np.where(covered > 0, covered, 1.), np.nan)
            values[missing] = np.nan
            source = dict(source='mapping', mapping={f"{k[0]},{k[1]}": v for k, v in mapping.items()})
            if any(np.isfinite(v) and v <= 0 for v in mapping.values()):
                raise ValueError("density must be positive (t/m3)")
            domain_density = mapping
        elif np.ndim(density) == 0:
            values = np.full(self.n_cells, float(density))
            source = dict(source='scalar', value=float(density))
            domain_density = None
        else:
            values = self._flat(density, 'density')
            source = dict(source='array')
            domain_density = None
        finite = np.isfinite(values)
        if np.any(values[finite] <= 0):
            raise ValueError("density must be positive (t/m3)")
        self.density = values
        self.density_basis = basis
        self.domain_density = domain_density
        self.metadata['density'] = dict(basis=basis, units='t/m3', **source)

    def _flat(self, values, name: str) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        if values.size != self.n_cells or values.shape not in ((self.n_cells,), tuple(self.resolution)):
            raise ValueError(f"{name} has shape {values.shape}; expected ({self.n_cells},) or {tuple(self.resolution)}")
        return values.reshape(-1).copy()

    def domain_volume_fraction(self, group: Optional[Union['DomainKey', 'DomainGroup']] = None) -> np.ndarray:
        """Summed ``volume_fraction`` over the keys of ``group`` ``(n_cells,)`` (implemented in Wave 0).

        ``group=None`` sums every key, i.e. all modelled material (0 above topography).
        A key that is absent from ``volume_fraction`` contributes 0 (a domain without
        cells); a key that is not a ``(lith_id, fault_id)`` pair raises ``ValueError``.
        """
        total = np.zeros(self.n_cells, dtype=float)
        if group is None:
            keys = list(self.volume_fraction)
        else:
            keys = list(group) if len(group) and isinstance(group[0], tuple) else [group]
        for key in keys:
            if len(key) != 2:
                raise ValueError(f"{key!r} is not a (lith_id, fault_id) domain key")
            fraction = self.volume_fraction.get((int(key[0]), int(key[1])))
            if fraction is not None:
                total += np.asarray(fraction, dtype=float)
        return total

    def reshape(self, values: np.ndarray) -> np.ndarray:
        """Flat per-cell array -> ``resolution``-shaped view."""
        return np.asarray(values).reshape(tuple(self.resolution))


# Number of sub-points evaluated per call of the field evaluator (memory knob, not a threshold).
_EVALUATION_CHUNK = 200_000
# Numerical tolerance of the cell-centre check, not a threshold: a centre whose scalar
# value lies within this fraction of the scalar change across its cell of a surface
# value counts as lying on that surface, where ``lith_block`` (activation of the
# engine) and the field evaluator may round to different sides. Measured mismatches
# were about 1e-4 of a cell.
_SURFACE_TOLERANCE_CELLS = 1e-2


def _centres_on_surfaces(evaluator, centers, spacing, classify, lith):
    """Which of ``centers`` (disagreeing with ``lith``) lie on a surface, and the distance.

    Returns ``(on_surface, distance)``: ``distance`` is ``min |s - isovalue| / change``
    over stacks and surface values, with ``change`` the largest change of the stack's
    scalar across the cell along one axis (centre +- half a cell); ``on_surface`` also
    needs ``lith`` to be a unit met inside the cell at those six face points.
    """
    values = np.asarray(evaluator(centers), dtype=float)                       # (S, m)
    offsets = np.concatenate([np.diag(spacing / 2.), -np.diag(spacing / 2.)])  # (6, 3)
    faces = (centers[:, None, :] + offsets[None, :, :]).reshape(-1, 3)
    face_values = np.asarray(evaluator(faces), dtype=float).reshape(len(values), len(centers), 6)
    change = np.max(np.abs(face_values[:, :, :3] - face_values[:, :, 3:]), axis=2)    # (S, m)
    distance = np.full(len(centers), np.inf)
    for stack, isovalues in enumerate(evaluator.stack_isovalues):
        isovalues = np.asarray(isovalues.detach().cpu().numpy() if hasattr(isovalues, 'detach') else isovalues,
                               dtype=float).reshape(-1)
        gap = np.min(np.abs(values[stack][:, None] - isovalues[None, :]), axis=1)
        with np.errstate(divide='ignore', invalid='ignore'):
            distance = np.fmin(distance, np.where(change[stack] > 0, gap / change[stack], np.inf))
    face_ids = classify(faces)[0].reshape(len(centers), 6)
    met = np.any(face_ids == np.asarray(lith)[:, None], axis=1)
    return (distance <= _SURFACE_TOLERANCE_CELLS) & met, distance


def _supersampled_fractions(geo_model, centers, spacing, lith, fault, supersample):
    """``volume_fraction`` from ``supersample**3`` midpoint sub-points per cell (see ``from_geo_model``)."""
    import gempy as gp
    from gempy_engine.modules.activator.unit_classification import unit_ids

    try:
        evaluator = gp.prepare_field_evaluator(geo_model)
    except RuntimeError as error:
        raise RuntimeError(f"Cannot evaluate sub-points: {error}. Recompute the model with "
                           f"gp.compute_model on the current backend before BlockModel.from_geo_model") from error
    context = geo_model._field_evaluation_context
    surfaces = context.descriptor.stack_structure.number_of_surfaces_per_stack
    unit_values = np.asarray(context.interpolation_input.unit_values)
    unit_values = unit_values.detach().cpu().numpy() if hasattr(unit_values, 'detach') else unit_values
    null_stacks = getattr(evaluator._engine_evaluator, 'stack_null_space', ()) or None

    def classify(points):
        stack, interval = evaluator.classify_units(points)
        ids = np.asarray(unit_ids(stack, interval, surfaces, unit_values, null_stacks=null_stacks), dtype=np.int64)
        sides = (np.asarray(evaluator.fault_values(points)) > 0).T
        return ids, sides

    n_cells = len(centers)
    center_lith, center_sides = classify(centers)
    disagree = np.flatnonzero(center_lith != lith)
    on_surface = np.zeros(0, dtype=np.int64)
    if disagree.size:
        accepted, distance = _centres_on_surfaces(evaluator, centers[disagree], spacing, classify, lith[disagree])
        if not np.all(accepted):
            off = disagree[~accepted]
            shown = ', '.join(f"{int(i)} ({d:.3g} of a cell from a surface)"
                              for i, d in zip(off[:10], distance[~accepted][:10]))
            raise ValueError(f"The field evaluator disagrees with lith_block in {off.size} of {n_cells} cell "
                             f"centres away from any surface (beyond {_SURFACE_TOLERANCE_CELLS} of a cell); flat "
                             f"cell indices: {shown}{' ...' if off.size > 10 else ''}. Supersampling is not "
                             f"supported for this model (use supersample=1)")
        on_surface = disagree             # the lith_block id stands for these centres
    n_faults = center_sides.shape[1]
    pattern_to_fault = {}
    if n_faults:
        codes = center_sides.astype(np.int64) @ (1 << np.arange(n_faults, dtype=np.int64))
        for code in np.unique(codes):
            ids = np.unique(fault[codes == code])
            if len(ids) != 1:
                raise ValueError("fault_block is not a function of the fault sides at the cell centres; "
                                 "supersampling is not supported for this model (use supersample=1)")
            pattern_to_fault[int(code)] = int(ids[0])
    elif np.unique(fault).size > 1:
        raise ValueError("fault_block varies but the field evaluator reports no fault; use supersample=1")

    s = supersample
    offsets = (np.arange(s) + .5) / s - .5
    sub = np.stack(np.meshgrid(offsets, offsets, offsets, indexing='ij'), axis=-1).reshape(-1, 3) * spacing
    n_sub = len(sub)
    cells_per_chunk = max(1, _EVALUATION_CHUNK // n_sub)
    counts = {}
    from_cell = 0
    for start in range(0, n_cells, cells_per_chunk):
        cells = np.arange(start, min(start + cells_per_chunk, n_cells))
        points = (centers[cells][:, None, :] + sub[None, :, :]).reshape(-1, 3)
        parent = np.repeat(cells, n_sub)
        sub_lith, sides = classify(points)
        if n_faults:
            codes = sides.astype(np.int64) @ (1 << np.arange(n_faults, dtype=np.int64))
            sub_fault = np.array([pattern_to_fault.get(int(c), -1) for c in codes], dtype=np.int64)
            unmapped = sub_fault < 0
            from_cell += int(unmapped.sum())
            sub_fault[unmapped] = fault[parent[unmapped]]
        else:
            sub_fault = fault[parent]
        keys, inverse = np.unique(np.column_stack((sub_lith, sub_fault)), axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        for k, (l, f) in enumerate(keys):
            per_cell = np.bincount(parent[inverse == k] - start, minlength=len(cells))
            counts.setdefault((int(l), int(f)), np.zeros(n_cells))[cells] += per_cell
    for l, f in np.unique(np.column_stack((lith, fault)), axis=0):
        counts.setdefault((int(l), int(f)), np.zeros(n_cells))
    fractions = {key: value / n_sub for key, value in sorted(counts.items())}
    extra = dict(volume_fraction_method='subcell_midpoints', subpoints_per_cell=int(n_sub),
                 evaluator='gempy.prepare_field_evaluator', fault_subpoints_from_cell=from_cell,
                 centres_on_surface_from_lith_block=int(on_surface.size),
                 centre_check_tolerance_cells=_SURFACE_TOLERANCE_CELLS)
    return fractions, extra
