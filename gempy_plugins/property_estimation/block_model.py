"""Regular block model built from a computed GemPy model (Wave 0 stub; owner: A4).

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
        masks: name -> ``(n_cells,)`` bool (e.g. ``'topography'``, ``'licence'``).
        metadata: JSON-friendly provenance (supersample, model name ...).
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

    @property
    def n_cells(self) -> int:
        return int(np.prod(self.resolution))

    @classmethod
    def from_geo_model(cls, geo_model: 'gp.data.GeoModel', *, supersample: int = 1) -> 'BlockModel':
        """Build from a computed model's dense regular grid.

        ``supersample=s`` evaluates lithology at ``s**3`` sub-points per cell to estimate
        ``volume_fraction`` (recorded in ``metadata['supersample']``).
        """
        raise NotImplementedError("Wave 1 (A4)")

    def add_field(self, name: str, values: np.ndarray) -> None:
        """Store a field given flat ``(n_cells,)`` or ``resolution``-shaped values (stored flat)."""
        raise NotImplementedError("Wave 1 (A4)")

    def add_property_field(self, field_: 'PropertyField', name: Optional[str] = None) -> None:
        """Store ``field_.values`` (and its C6 diagnostics, prefixed ``'<name>:'``) under ``name or field_.name``."""
        raise NotImplementedError("Wave 1 (A4)")

    def set_density(self, density: Union[float, np.ndarray, Mapping['DomainKey', float]], *, basis: str) -> None:
        """Set density in t/m3 (scalar, per-cell array or per-domain mapping); ``basis`` is required."""
        raise NotImplementedError("Wave 1 (A4)")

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
