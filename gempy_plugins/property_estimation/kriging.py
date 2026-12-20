"""Domain-aware kriging: per-domain (or per-domain-group) GSTools kriging, reinjected
into a full-grid array."""
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Type, Union

import numpy as np

import gempy as gp
from gempy_plugins.optional_dependencies import require_gstools
from gempy_plugins.property_estimation.conditioning_data import ConditioningData
from gempy_plugins.property_estimation.domains import (
    DomainGroup, DomainKey, as_group, compute_domains, domain_mask, group_mask, validate_disjoint_groups,
)
from gempy_plugins.property_estimation.neighborhood import Neighborhood, local_neighbor_indices, neighborhood_counts


@dataclass
class KrigingDomainConfig:
    """Kriging settings for one domain, or one group of domains processed together.

    Args:
        model: A GSTools `CovModel` instance (variogram) -- fully user-constructed and
            fit, passed straight through with no wrapping.
        krige_class: One of `gs.krige.Simple`/`Ordinary`/`Universal`. Defaults to
            `gs.krige.Ordinary` if not given.
        krige_kwargs: Extra kwargs for `krige_class` (e.g. `mean=` for Simple,
            `drift_functions=` for Universal).
        neighborhood: Moving-neighborhood strategy. Defaults to global ("all") kriging.
    """
    model: Any
    krige_class: Optional[Type] = None
    krige_kwargs: dict = field(default_factory=dict)
    neighborhood: Neighborhood = field(default_factory=Neighborhood)


@dataclass
class DomainFieldResult:
    """xyz + values/variance for one domain (or merged group), pulled out of a
    `PropertyField` -- e.g. to feed into GSTools variogram estimation restricted to
    that domain's own footprint."""
    xyz: np.ndarray
    values: np.ndarray
    variance: np.ndarray


@dataclass
class PropertyField:
    """Result of a domain-aware kriging or simulation run.

    `values`/`variance` are full-regular-grid-shaped arrays, `nan` wherever a domain
    wasn't in `domain_configs` (or had no conditioning data). `variance` is left `nan`
    everywhere for simulation results, since a single stochastic realization has no
    associated estimation variance.

    `diagnostics` (optional) maps the diagnostics key names frozen in contract C6
    (`gempy_plugins.wip.resource_reporting.contracts.DiagnosticsKeys`) to arrays shaped
    like `values` (per-cell keys) or to scalars/strings (metadata keys). `name` is an
    optional variable name, e.g. "cu_pct". Both are appended with defaults so the
    existing positional construction `PropertyField(values, variance, domain_keys)`
    keeps working.
    """
    values: np.ndarray
    variance: np.ndarray
    domain_keys: List[DomainKey]
    diagnostics: Optional[dict] = None
    name: Optional[str] = None

    def for_domain(
            self,
            geo_model: gp.data.GeoModel,
            domain_key: Union[DomainKey, DomainGroup],
    ) -> DomainFieldResult:
        """Pull out xyz + values/variance for one domain, or a merged group of them.

        Accepts either a bare `DomainKey` (single domain) or a `DomainGroup` (pools
        cells across every domain key in the group -- e.g. to get a merged domain's
        cells back out as one array, matching how `run_kriging`/`run_simulation`
        treated it). Cells whose domain wasn't actually populated (not in
        `domain_configs` for this run) come back as `nan`, same as in `values` itself.
        """
        lith_array, fault_array, _ = compute_domains(geo_model)
        mask = group_mask(lith_array, fault_array, domain_key).ravel()
        cell_centers = geo_model.grid.regular_grid.values

        return DomainFieldResult(
            xyz=cell_centers[mask],
            values=self.values.ravel()[mask],
            variance=self.variance.ravel()[mask],
        )


def run_kriging(
        geo_model: gp.data.GeoModel,
        conditioning_data: ConditioningData,
        domain_configs: Dict[Union[DomainKey, DomainGroup], KrigingDomainConfig],
) -> PropertyField:
    """Run kriging per-domain (or per-domain-group) and reassemble a full-grid property field.

    A domain is processed iff its key is present in `domain_configs`. A dict key may be
    a bare `DomainKey` (one domain) or a `DomainGroup` -- a tuple of several domain keys
    processed together, sharing one conditioning-data pool and one config (e.g. merging
    both fault blocks of a lithology across a negligible-offset fault, or merging two
    different lithologies that should share one property model). No domain key may
    appear in more than one group. Domains/groups with no matching cells in the model,
    or no conditioning data assigned to them, are skipped with a warning.

    The samples' ``hole_id`` (``ConditioningData`` C1 field, if set) is passed to the
    neighbourhood search, so ``Neighborhood.max_per_hole`` works. A query whose
    neighbourhood is empty (for example below ``min_samples``, or nothing within
    ``radius``) is left NaN instead of being kriged without data.

    ``diagnostics`` holds the C6 per-cell counts ``n_samples`` and ``n_holes`` (samples
    the search selected, or every sample of the domain group with ``mode='all'``; NaN
    outside populated cells; ``n_holes`` is NaN without ``hole_id``), and
    ``x_neighborhood``, a dict from the group label (``'lith,fault;lith,fault'``) to
    ``Neighborhood.to_record()``.
    """
    gs = require_gstools()
    validate_disjoint_groups(domain_configs.keys())

    resolution = tuple(geo_model.grid.regular_grid.resolution)
    raw_arrays = geo_model.solutions.raw_arrays
    lith_array = raw_arrays.lith_block.reshape(resolution)
    fault_array = raw_arrays.fault_block.reshape(resolution)
    cell_centers = geo_model.grid.regular_grid.values

    values = np.full(lith_array.size, np.nan)
    variance = np.full(lith_array.size, np.nan)
    n_samples = np.full(lith_array.size, np.nan)
    n_holes = np.full(lith_array.size, np.nan)
    neighborhood_records = {}
    populated_domains = []

    for group_key, config in domain_configs.items():
        group = as_group(group_key)
        mask = group_mask(lith_array, fault_array, group).ravel()
        if not mask.any():
            warnings.warn(f"Domain group {group} has no matching cells in this model, skipping.")
            continue

        subset = conditioning_data.for_domain(group)
        if len(subset) == 0:
            warnings.warn(f"Domain group {group} has no conditioning data assigned, skipping.")
            continue

        krige_class = config.krige_class or gs.krige.Ordinary
        query_xyz = cell_centers[mask]

        field_vals, field_var, counts = _krige_domain(krige_class, config, subset, query_xyz)

        values[mask] = field_vals
        variance[mask] = field_var
        n_samples[mask], n_holes[mask] = counts
        neighborhood_records[_group_label(group)] = config.neighborhood.to_record()
        populated_domains.extend(k for k in group if domain_mask(lith_array, fault_array, k).any())

    return PropertyField(
        values=values.reshape(resolution),
        variance=variance.reshape(resolution),
        domain_keys=populated_domains,
        diagnostics=dict(n_samples=n_samples.reshape(resolution), n_holes=n_holes.reshape(resolution),
                         x_neighborhood=neighborhood_records),
    )


def _group_label(group: DomainGroup) -> str:
    return ';'.join(f"{int(lith)},{int(fault)}" for lith, fault in group)


def _krige_domain(
        krige_class: Type,
        config: KrigingDomainConfig,
        subset: ConditioningData,
        query_xyz: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """Kriged values and variance at ``query_xyz``, plus the C6 ``(n_samples, n_holes)`` per query."""
    hole_id = getattr(subset, 'hole_id', None)
    if config.neighborhood.mode == "all":
        krige = krige_class(
            config.model,
            cond_pos=subset.xyz.T,
            cond_val=subset.values,
            **config.krige_kwargs,
        )
        x, y, z = query_xyz[:, 0], query_xyz[:, 1], query_xyz[:, 2]
        field_vals, field_var = krige((x, y, z), mesh_type="unstructured")
        n_all = float(len(subset))
        n_holes_all = np.nan if hole_id is None else float(len(np.unique(np.asarray(hole_id))))
        counts = (np.full(len(query_xyz), n_all), np.full(len(query_xyz), n_holes_all))
        return field_vals, field_var, counts

    neighbor_idx_list = local_neighbor_indices(query_xyz, subset.xyz, config.neighborhood, config.model,
                                               hole_id=hole_id)
    counts = neighborhood_counts(neighbor_idx_list, hole_id)
    field_vals = np.full(len(query_xyz), np.nan)
    field_var = np.full(len(query_xyz), np.nan)
    for i, (point, idx) in enumerate(zip(query_xyz, neighbor_idx_list)):
        if len(idx) == 0:
            continue                      # empty neighbourhood: leave NaN, never krige without data
        krige = krige_class(
            config.model,
            cond_pos=subset.xyz[idx].T,
            cond_val=subset.values[idx],
            **config.krige_kwargs,
        )
        val, var = krige(
            (point[0:1], point[1:2], point[2:3]),
            mesh_type="unstructured",
        )
        field_vals[i] = val[0]
        field_var[i] = var[0]
    return field_vals, field_var, counts
