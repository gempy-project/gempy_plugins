"""Conditioning data: real property samples (XYZ + measured value) used to drive
kriging/simulation, with per-sample domain assignment."""
import copy
from typing import Optional, Sequence, Union

import numpy as np

import gempy as gp
from gempy_plugins.property_estimation.domains import DomainGroup, DomainKey, as_group

DOMAIN_METHODS = ('nearest_cell', 'exact')


class ConditioningData:
    """XYZ + measured property value samples, with per-sample domain assignment.

    By default, domain assignment snaps each sample to its nearest regular-grid cell
    (rather than gempy's exact per-point interpolation) so a sample's assigned domain is
    always one of `domains.compute_domains`'s own `domain_keys` -- consistent with how
    the grid itself gets partitioned. ``assign_domains(..., method='exact')`` evaluates
    the geological model at the sample locations instead.

    Args:
        x, y, z: Sample coordinates (m), shape ``(n,)``.
        values: Measured property values, shape ``(n,)``.
        hole_id: Optional drillhole identifier per sample (str or int), shape ``(n,)``.
        length: Optional sample (composite) length in m, shape ``(n,)``.
        weights: Optional declustering weights, shape ``(n,)``. These are not kriging
            weights. ``None`` means equal weights.
        name: Optional variable name, e.g. ``"cu_pct"``.
    """

    def __init__(self, x: Sequence[float], y: Sequence[float], z: Sequence[float], values: Sequence[float], *,
                 hole_id: Optional[Sequence] = None, length: Optional[Sequence[float]] = None,
                 weights: Optional[Sequence[float]] = None, name: Optional[str] = None):
        self.x = np.asarray(x, dtype=float)
        self.y = np.asarray(y, dtype=float)
        self.z = np.asarray(z, dtype=float)
        self.values = np.asarray(values, dtype=float)

        lengths = {len(self.x), len(self.y), len(self.z), len(self.values)}
        if len(lengths) != 1:
            raise ValueError("x, y, z, and values must all have the same length.")

        n = len(self.values)
        self.hole_id: Optional[np.ndarray] = _optional_array(hole_id, n, 'hole_id', dtype=None)
        self.length: Optional[np.ndarray] = _optional_array(length, n, 'length', dtype=float)
        self.weights: Optional[np.ndarray] = _optional_array(weights, n, 'weights', dtype=float)
        if name is not None and not isinstance(name, str):
            raise TypeError("name must be a str or None.")
        self.name: Optional[str] = name

        self.lith_id: Optional[np.ndarray] = None
        self.fault_id: Optional[np.ndarray] = None
        self.domain_method: Optional[str] = None

    def __len__(self) -> int:
        return len(self.values)

    @property
    def xyz(self) -> np.ndarray:
        return np.column_stack([self.x, self.y, self.z])

    def assign_domains(self, geo_model: gp.data.GeoModel, lith_array: np.ndarray, fault_array: np.ndarray, *,
                       method: str = 'nearest_cell') -> None:
        """Assign each sample a ``(lith_id, fault_id)`` domain.

        Args:
            geo_model: The computed GemPy model ``lith_array``/``fault_array`` come from.
            lith_array, fault_array: Per-cell lithology and fault-block ids (regular-grid
                order), as returned by ``domains.compute_domains``.
            method: ``'nearest_cell'`` (default) copies the ids of the nearest
                regular-grid cell centre. ``'exact'`` evaluates the model at the sample
                locations: a deep copy of ``geo_model`` gets a custom grid at the sample
                coordinates and is recomputed with the numpy backend (float64, CPU), so
                ``geo_model`` itself is not modified, but ``gp.compute_model`` sets
                gempy's global backend to numpy. ``lith_array`` and ``fault_array`` are
                then used only to align the basement id with the grid convention.

        The method used is stored in ``self.domain_method``.
        """
        if method not in DOMAIN_METHODS:
            raise ValueError(f"Unknown domain method {method!r}; expected one of {DOMAIN_METHODS}.")
        lith_flat = np.asarray(lith_array).ravel()
        fault_flat = np.asarray(fault_array).ravel()

        if len(self) == 0:
            self.lith_id = lith_flat[:0].copy()
            self.fault_id = fault_flat[:0].copy()
        elif method == 'nearest_cell':
            from scipy.spatial import cKDTree

            cell_centers = geo_model.grid.regular_grid.values
            tree = cKDTree(cell_centers)
            _, nearest_idx = tree.query(self.xyz)

            self.lith_id = lith_flat[nearest_idx]
            self.fault_id = fault_flat[nearest_idx]
        else:
            lith_id, fault_id = _evaluate_domains_at(geo_model, self.xyz)
            if np.any(lith_id == 0) and not np.any(lith_flat == 0) and lith_flat.size:
                # gempy moves the basement id from 0 to the last id on the grid blocks.
                lith_id[lith_id == 0] = lith_flat.max()
            self.lith_id = lith_id.astype(lith_flat.dtype, copy=False)
            self.fault_id = fault_id.astype(fault_flat.dtype, copy=False)
        self.domain_method = method

    def for_domain(self, domain_key: Union[DomainKey, DomainGroup]) -> "ConditioningData":
        """Return the subset of samples belonging to `domain_key`.

        Accepts either a bare `DomainKey` (single domain) or a `DomainGroup` (pools
        samples across every domain key in the group). ``hole_id``, ``length`` and
        ``weights`` are subset with the same mask; ``name`` and ``domain_method`` are
        kept.

        Requires `assign_domains` to have been called first.
        """
        if self.lith_id is None or self.fault_id is None:
            raise RuntimeError("Call assign_domains() before for_domain().")

        mask = np.zeros(len(self), dtype=bool)
        for lith_id, fault_id in as_group(domain_key):
            mask |= (self.lith_id == lith_id) & (self.fault_id == fault_id)

        subset = ConditioningData(
            self.x[mask], self.y[mask], self.z[mask], self.values[mask],
            hole_id=None if self.hole_id is None else self.hole_id[mask],
            length=None if self.length is None else self.length[mask],
            weights=None if self.weights is None else self.weights[mask],
            name=self.name,
        )
        subset.lith_id = self.lith_id[mask]
        subset.fault_id = self.fault_id[mask]
        subset.domain_method = self.domain_method
        return subset


def _optional_array(value, n: int, label: str, dtype) -> Optional[np.ndarray]:
    if value is None:
        return None
    array = np.asarray(value, dtype=dtype)
    if array.shape != (n,):
        raise ValueError(f"{label} must have shape ({n},), got {array.shape}.")
    return array


def _evaluate_domains_at(geo_model: gp.data.GeoModel, xyz: np.ndarray):
    """Lithology and fault-block ids of ``geo_model`` evaluated exactly at ``xyz``."""
    from gempy_engine.core.data.interp_output import ValueType

    model = copy.deepcopy(geo_model)
    gp.set_custom_grid(model.grid, xyz_coord=np.asarray(xyz, dtype=float), reset=True)
    solutions = gp.compute_model(model, engine_config=gp.data.GemPyEngineConfig(
        backend=gp.data.AvailableBackends.numpy, dtype='float64', use_gpu=False))
    output = solutions.octrees_output[0].outputs[-1]
    custom_slice = output.grid.custom_grid_slice
    lith = np.asarray(output.get_block_from_value_type(ValueType.ids, slice_=custom_slice), dtype=float).ravel()
    fault = np.asarray(output.get_block_from_value_type(ValueType.faults_block, slice_=custom_slice),
                       dtype=float).ravel()
    return np.rint(lith).astype(int), np.rint(fault).astype(int)
