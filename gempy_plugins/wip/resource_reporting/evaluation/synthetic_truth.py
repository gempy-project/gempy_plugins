"""Synthetic deposits with known truth (owner: E1).

``make_synthetic_truth`` builds an offline model with
``property_estimation.examples.geological_models.make_geological_model``, then a
lognormal grade field and a correlated density (t/m3) with a known covariance model.
``make_quality_truth`` does the same for several correlated quality variables (for
example CaO, MgO and SiO2 of an industrial-mineral deposit). Everything is keyed by
``seed``; values are flat ``(n_cells,)`` in grid order (C3).

How the truth is built (all of it recorded in ``SyntheticTruth.covariance`` and
``metadata``):

* **Domains.** Every ``(lith_id, fault_block_id)`` pair of the mineralised unit(s) is a
  domain. Each domain gets an independent draw, so continuity stops at faults and unit
  boundaries. Means may differ per domain (``log_mean`` or a variable's ``mean`` given as
  a mapping ``DomainKey -> value``).
* **Gaussian fields.** Normal scores come from the in-house spectral
  ``GaussianFieldSimulator`` (float64) on Euclidean cell centres, scaled per axis for
  anisotropy. The target covariance of each normal score is
  ``exp(-0.5 * (h / length_scale)**2)`` (unit sill, no nugget); ``range_m`` is the
  practical range, where the correlation drops to 0.05, so
  ``length_scale = range_m / sqrt(2 ln 20)``. The marginal of every cell is exactly
  standard normal; the spatial covariance is the finite-feature approximation of the
  target (``n_frequencies`` is recorded).
* **Correlation.** Variables and density share the spatial structure (intrinsic
  coregionalisation): independent normal-score fields are mixed with a Cholesky factor
  of the joint correlation matrix (variables first, density last).
* **Back-transform.** Lognormal variables are ``exp(mean + std * Z)`` (``mean``/``std``
  of the log), normal variables ``mean + std * Z``; density is
  ``density_mean + density_std * Z``. Variables are NaN outside the mineralised
  domains; density is defined in every modelled cell.
* **Block model.** Built by direct dataclass construction from ``regular_grid.values``,
  ``raw_arrays.lith_block``/``fault_block`` and 0/1 ``volume_fraction`` indicators (the
  Wave 1 cross-package rule), not ``BlockModel.from_geo_model``.

Limitations (keep in mind when using the truth to evaluate estimators):

* The normal scores have a Gaussian covariance with **zero nugget**, so the truth is
  smoother at short lags than real grades, which usually show a nugget and an
  exponential- or spherical-like behaviour near the origin.
* The truth comes from the **same finite-feature simulator family** as the in-house
  estimator. Evaluating that estimator against this truth is partly circular and
  coverage results can be optimistic. Use a different ``basis_seed`` and/or
  ``n_frequencies`` for the estimator, add ``assay_noise`` when drilling, and average
  over truth seeds. A nugget option (independent per-cell noise mixed into the normal
  scores) is not implemented yet.

The truth is a test object for evaluating the workflow; it is not a model of a real
deposit and carries no recommended parameter values.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

if TYPE_CHECKING:
    import gempy as gp
    from gempy_plugins.property_estimation.block_model import BlockModel

#: ``range_m / PRACTICAL_RANGE_FACTOR`` is the Gaussian-kernel length scale: the
#: correlation ``exp(-0.5 * (h / l)**2)`` equals 0.05 at ``h = sqrt(2 ln 20) * l``.
PRACTICAL_RANGE_FACTOR = float(np.sqrt(2. * np.log(20.)))

_DISTRIBUTIONS = ('normal', 'lognormal')


@dataclass
class SyntheticTruth:
    geo_model: 'gp.data.GeoModel'
    block_model: 'BlockModel'
    grade: np.ndarray              # (n_cells,) true grade, NaN outside the mineralised domain
    density: np.ndarray            # (n_cells,) true density (t/m3)
    covariance: dict               # true covariance model parameters (range a, sill, nugget, anisotropy)
    mineralised_domain: tuple      # DomainKey or DomainGroup
    seed: int
    metadata: dict = field(default_factory=dict)
    # appended in Wave 1 (E1); ``grade`` is ``variables[grade_name]``
    variables: Dict[str, np.ndarray] = field(default_factory=dict)   # name -> (n_cells,) true values
    units: Dict[str, str] = field(default_factory=dict)              # name -> unit ('%', 'g/t', 't/m3' ...)
    grade_name: str = 'grade'

    @property
    def n_cells(self) -> int:
        return int(np.prod(self.block_model.resolution))

    def cell_index(self, xyz: np.ndarray) -> np.ndarray:
        """Flat cell index ``(n,)`` of the cell holding each point; -1 outside the extent.

        A point on an interior cell face goes to the cell on its positive side; points on
        the upper extent face go to the last cell.
        """
        xyz = np.atleast_2d(np.asarray(xyz, dtype=float))
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError("xyz must have shape (n, 3)")
        extent = np.asarray(self.block_model.extent, dtype=float).reshape(3, 2)
        resolution = np.asarray(self.block_model.resolution, dtype=int)
        size = (extent[:, 1] - extent[:, 0]) / resolution
        inside = np.all((xyz >= extent[:, 0]) & (xyz <= extent[:, 1]), axis=1)
        with np.errstate(invalid='ignore'):
            ijk = np.floor((xyz - extent[:, 0]) / size).astype(np.int64)
        ijk = np.clip(ijk, 0, resolution - 1)
        flat = (ijk[:, 0] * resolution[1] + ijk[:, 1]) * resolution[2] + ijk[:, 2]
        return np.where(inside, flat, -1)

    def values_at(self, xyz: np.ndarray, variable: Optional[str] = None) -> np.ndarray:
        """True ``variable`` (default: the grade; ``'density'`` for density) at the nearest cell.

        NaN outside the extent and, for grade-like variables, outside the mineralised
        domain.
        """
        variable = self.grade_name if variable is None else variable
        if variable == 'density':
            values = np.asarray(self.density, dtype=float)
        elif variable in self.variables:
            values = np.asarray(self.variables[variable], dtype=float)
        else:
            raise KeyError(f"unknown variable {variable!r}; known: {sorted(self.variables) + ['density']}")
        cells = self.cell_index(xyz)
        return np.where(cells >= 0, values[np.maximum(cells, 0)], np.nan)

    def grade_at(self, xyz: np.ndarray) -> np.ndarray:
        """True grade at arbitrary points (nearest cell, recorded in ``metadata['grade_at']``)."""
        return self.values_at(xyz, self.grade_name)


def make_synthetic_truth(geometry: str, resolution: Sequence[int], *, seed: int, range_m: float,
                         log_mean: Union[float, Mapping[Tuple[int, int], float]],
                         log_std: float, density_mean: float, density_std: float,
                         density_correlation: float, mineralised_unit: Union[str, Sequence[str]],
                         grade_unit: str, density_basis: str,
                         anisotropy: Optional[Sequence[float]] = None, grade_name: str = 'grade',
                         n_frequencies: Optional[int] = None,
                         model_kwargs: Optional[Mapping[str, Any]] = None) -> SyntheticTruth:
    """Lognormal grade and correlated density in the mineralised unit(s) of an offline model.

    Args:
        geometry, resolution: passed to ``make_geological_model`` (with ``model_kwargs``,
            e.g. ``layer_thickness`` or ``fold_amplitude`` for model variants).
        seed: keys the spectral basis and every draw.
        range_m: practical range (m) of the normal scores along x (see module docstring).
        log_mean: mean of log grade; a float, or ``DomainKey -> float`` covering every
            mineralised domain (domain-specific means).
        log_std: standard deviation of log grade (the covariance sill of log grade is
            ``log_std**2``).
        density_mean, density_std: density in t/m3 (normal).
        density_correlation: correlation between the grade and density normal scores.
        mineralised_unit: unit name(s) of the mineralised domain(s).
        anisotropy: ``(ratio_y, ratio_z)`` ranges along y and z relative to ``range_m``
            (axis-aligned, no rotation); ``None`` is isotropic.
        grade_unit: unit string of the grade (required; no default unit).
        density_basis: basis label attached to the synthetic density, ``'dry'`` or
            ``'wet'`` (required; no default basis).
        grade_name: variable name of the grade.
        n_frequencies: spectral features ``F`` of the simulator (its own default if ``None``).
    """
    spec = {grade_name: dict(distribution='lognormal', mean=log_mean, std=log_std, unit=grade_unit)}
    return _build_truth(geometry, resolution, seed=seed, range_m=range_m, specs=spec, correlation=[[1.]],
                        density_mean=density_mean, density_std=density_std,
                        density_correlation=[density_correlation], mineralised_unit=mineralised_unit,
                        anisotropy=anisotropy, grade_name=grade_name, density_basis=density_basis,
                        n_frequencies=n_frequencies, model_kwargs=model_kwargs, kind='grade')


def make_quality_truth(geometry: str, resolution: Sequence[int], *, seed: int, range_m: float,
                       variables: Mapping[str, Mapping[str, Any]], correlation: Sequence[Sequence[float]],
                       density_mean: float, density_std: float, density_correlation: Mapping[str, float],
                       mineralised_unit: Union[str, Sequence[str]], density_basis: str,
                       primary: Optional[str] = None, anisotropy: Optional[Sequence[float]] = None,
                       n_frequencies: Optional[int] = None,
                       model_kwargs: Optional[Mapping[str, Any]] = None) -> SyntheticTruth:
    """Several correlated quality variables (e.g. CaO, MgO, SiO2) plus correlated density.

    Args:
        variables: ordered ``name -> {'distribution': 'normal'|'lognormal', 'mean': float or
            DomainKey -> float, 'std': float, 'unit': str}``. For ``'lognormal'`` the mean
            and std are those of the log.
        correlation: ``(k, k)`` correlation matrix of the variables' normal scores, in the
            order of ``variables``.
        density_correlation: ``name -> correlation`` between density and each variable's
            normal score (missing names are uncorrelated).
        density_basis: ``'dry'`` or ``'wet'`` (required; no default basis).
        primary: variable exposed as ``SyntheticTruth.grade`` (default: the first one).

    The joint ``(k + 1)`` correlation matrix must be positive semidefinite. Other
    arguments as in ``make_synthetic_truth``.
    """
    names = list(variables)
    if not names:
        raise ValueError("variables must name at least one quality variable")
    unknown = set(density_correlation) - set(names)
    if unknown:
        raise ValueError(f"density_correlation names unknown variables {sorted(unknown)}")
    primary = names[0] if primary is None else primary
    if primary not in names:
        raise ValueError(f"primary {primary!r} is not one of {names}")
    rho = [float(density_correlation.get(name, 0.)) for name in names]
    return _build_truth(geometry, resolution, seed=seed, range_m=range_m, specs=dict(variables),
                        correlation=correlation, density_mean=density_mean, density_std=density_std,
                        density_correlation=rho, mineralised_unit=mineralised_unit, anisotropy=anisotropy,
                        grade_name=primary, density_basis=density_basis, n_frequencies=n_frequencies,
                        model_kwargs=model_kwargs, kind='quality')


# ---------------------------------------------------------------------------
# internals
# ---------------------------------------------------------------------------

class _EuclideanEmbedding:
    """Minimal embedding-like object for ``GaussianFieldSimulator`` on scaled cell centres."""

    def __init__(self, coordinates, component_ids, node_indices, grid_shape, domain_keys):
        self.coordinates = np.ascontiguousarray(coordinates, dtype=float)
        self.component_ids = np.asarray(component_ids, dtype=np.int64)
        self.node_indices = np.asarray(node_indices, dtype=np.int64)
        self.grid_shape = tuple(int(n) for n in grid_shape)
        self.metadata = dict(domain_keys=[list(key) for key in domain_keys], sampling='euclidean_cell_centres')
        self.fingerprint = None


def _psd_cholesky(matrix: np.ndarray) -> np.ndarray:
    """Lower factor ``L`` with ``L L^T = matrix`` for a positive semidefinite matrix."""
    tol = 1e-10
    n = len(matrix)
    lower = np.zeros_like(matrix)
    for j in range(n):
        pivot = matrix[j, j] - lower[j, :j] @ lower[j, :j]
        if pivot < -tol:
            raise ValueError("the joint correlation matrix is not positive semidefinite")
        lower[j, j] = np.sqrt(max(pivot, 0.))
        for i in range(j + 1, n):
            residual = matrix[i, j] - lower[i, :j] @ lower[j, :j]
            if lower[j, j] > tol:
                lower[i, j] = residual / lower[j, j]
            elif abs(residual) > tol:
                raise ValueError("the joint correlation matrix is not positive semidefinite")
    return lower


def _joint_correlation(correlation, density_correlation) -> np.ndarray:
    correlation = np.asarray(correlation, dtype=float)
    k = len(density_correlation)
    if correlation.shape != (k, k):
        raise ValueError(f"correlation must have shape ({k}, {k}), got {correlation.shape}")
    joint = np.eye(k + 1)
    joint[:k, :k] = correlation
    joint[:k, k] = joint[k, :k] = density_correlation
    if not np.allclose(joint, joint.T) or not np.allclose(np.diag(joint), 1.) or np.any(np.abs(joint) > 1.):
        raise ValueError("correlations must be symmetric, in [-1, 1], with a unit diagonal")
    return joint


def _domain_means(mean, keys: List[Tuple[int, int]], name: str) -> Dict[Tuple[int, int], float]:
    if isinstance(mean, Mapping):
        values = {(int(k[0]), int(k[1])): float(v) for k, v in mean.items()}
        missing = [key for key in keys if key not in values]
        extra = [key for key in values if key not in keys]
        if missing or extra:
            raise ValueError(f"mean of {name!r} must cover exactly the mineralised domains {keys}; "
                             f"missing {missing}, unknown {extra}")
        means = {key: values[key] for key in keys}
    else:
        means = {key: float(mean) for key in keys}
    if not all(np.isfinite(list(means.values()))):
        raise ValueError(f"mean of {name!r} must be finite")
    return means


def _positive(value, name):
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def _build_truth(geometry, resolution, *, seed, range_m, specs, correlation, density_mean, density_std,
                 density_correlation, mineralised_unit, anisotropy, grade_name, density_basis, n_frequencies,
                 model_kwargs, kind) -> SyntheticTruth:
    from gempy_plugins.property_estimation.block_model import BlockModel
    from gempy_plugins.property_estimation.examples.geological_models import make_geological_model
    from gempy_plugins.property_estimation.gaussian_fields import GaussianCovariance, GaussianFieldSimulator

    seed = int(seed)
    np.random.SeedSequence(seed)                           # validates the seed
    range_m = _positive(range_m, 'range_m')
    density_mean = _positive(density_mean, 'density_mean')
    density_std = float(density_std)
    if not np.isfinite(density_std) or density_std < 0:
        raise ValueError("density_std must be finite and non-negative")
    if density_basis not in ('dry', 'wet'):
        raise ValueError("density_basis must be 'dry' or 'wet'")
    ratios = np.ones(2) if anisotropy is None else np.asarray(anisotropy, dtype=float)
    if ratios.shape != (2,) or not np.all(np.isfinite(ratios)) or np.any(ratios <= 0):
        raise ValueError("anisotropy must be (ratio_y, ratio_z), finite and positive")
    for name, spec in specs.items():
        if spec.get('distribution') not in _DISTRIBUTIONS:
            raise ValueError(f"distribution of {name!r} must be one of {_DISTRIBUTIONS}")
        if not isinstance(spec.get('unit'), str) or not spec['unit']:
            raise ValueError(f"variable {name!r} needs a unit string")
        std = float(spec.get('std', np.nan))
        if not np.isfinite(std) or std < 0:
            raise ValueError(f"std of {name!r} must be finite and non-negative")
    if 'density' in specs:
        raise ValueError("'density' is reserved for the density field")
    joint = _joint_correlation(correlation, [float(r) for r in density_correlation])
    mixing = _psd_cholesky(joint)

    resolution = tuple(int(n) for n in resolution)
    # Gradients are off by default (the truth needs only lith/fault blocks); a caller that
    # wants to reuse ``truth.geo_model`` for geological coordinates may switch them on.
    geo_kwargs = {'compute_gradients': False, **dict(model_kwargs or {})}
    geo_model = make_geological_model(geometry, resolution, **geo_kwargs)
    grid = geo_model.grid.regular_grid
    raw = geo_model.solutions.raw_arrays
    centers = np.asarray(grid.values, dtype=float)
    extent = tuple(float(v) for v in np.asarray(grid.extent, dtype=float))
    lith = np.asarray(raw.lith_block).astype(np.int64)
    fault = (np.zeros_like(lith) if raw.fault_block is None
             else np.asarray(raw.fault_block).astype(np.int64))
    n_cells = int(np.prod(resolution))
    if lith.shape != (n_cells,) or centers.shape != (n_cells, 3):
        raise RuntimeError("model arrays do not match the regular grid")

    names = list(geo_model.structural_frame.elements_names)
    units = [mineralised_unit] if isinstance(mineralised_unit, str) else list(mineralised_unit)
    unknown = [unit for unit in units if unit not in names]
    if not units or unknown:
        raise ValueError(f"unknown mineralised unit(s) {unknown or units}; model units: {names}")
    unit_ids = [names.index(unit) + 1 for unit in units]

    modelled = lith > 0                                    # cells above topography belong to no domain
    all_keys = sorted({(int(l), int(f)) for l, f in zip(lith[modelled], fault[modelled])})
    keys = [key for key in all_keys if key[0] in unit_ids]
    if not keys:
        raise ValueError(f"mineralised unit(s) {units} have no cells at resolution {resolution}")
    key_index = {key: i for i, key in enumerate(all_keys)}
    nodes = np.flatnonzero(modelled)
    components = np.array([key_index[(int(lith[i]), int(fault[i]))] for i in nodes])

    length_scale = range_m / PRACTICAL_RANGE_FACTOR
    axis_ranges = range_m * np.array([1., ratios[0], ratios[1]])
    coordinates = centers[nodes] / np.array([1., ratios[0], ratios[1]])
    embedding = _EuclideanEmbedding(coordinates, components, nodes, resolution, all_keys)
    simulator_kwargs = dict(dtype='float64', basis_seed=seed)
    if n_frequencies is not None:
        simulator_kwargs['n_frequencies'] = int(n_frequencies)
    simulator = GaussianFieldSimulator(embedding, GaussianCovariance(length_scale=length_scale, variance=1.),
                                       **simulator_kwargs)
    n_fields = len(joint)
    independent = simulator.simulate(realizations=n_fields, seed=seed, mean=0.).values
    independent = independent.detach().cpu().numpy() if hasattr(independent, 'detach') else np.asarray(independent)
    scores = mixing @ independent                          # (k + 1, n_nodes) correlated normal scores

    in_domain = np.zeros(n_cells, dtype=bool)
    for key in keys:
        in_domain |= (lith == key[0]) & (fault == key[1])
    node_key = np.array([all_keys[c] for c in components]).reshape(-1, 2)

    variables, var_units, means_record = {}, {}, {}
    for row, (name, spec) in enumerate(specs.items()):
        means = _domain_means(spec['mean'], keys, name)
        mean_per_node = np.full(len(nodes), np.nan)
        for key, value in means.items():
            mean_per_node[(node_key[:, 0] == key[0]) & (node_key[:, 1] == key[1])] = value
        normal = mean_per_node + float(spec['std']) * scores[row]
        values = np.exp(normal) if spec['distribution'] == 'lognormal' else normal
        full = np.full(n_cells, np.nan)
        full[nodes] = values
        full[~in_domain] = np.nan
        variables[name] = full
        var_units[name] = spec['unit']
        means_record[name] = dict(distribution=spec['distribution'], std=float(spec['std']), unit=spec['unit'],
                                  mean={f"{k[0]},{k[1]}": v for k, v in means.items()})
    density = np.full(n_cells, np.nan)
    density[nodes] = density_mean + density_std * scores[-1]
    if np.any(density[nodes] <= 0):
        raise ValueError("simulated density has non-positive values; lower density_std")

    volume_fraction = {key: ((lith == key[0]) & (fault == key[1])).astype(float) for key in all_keys}
    size = (np.array(extent[1::2]) - np.array(extent[0::2])) / np.array(resolution)
    mineralised_domain = tuple(keys)
    record = dict(geometry=geometry, resolution=list(resolution), seed=seed, kind=kind,
                  mineralised_units=units, construction='direct', grade_at='nearest_cell',
                  model_kwargs=dict(model_kwargs or {}))
    block_model = BlockModel(extent=extent, resolution=resolution, cell_centers=centers,
                             cell_volume=float(np.prod(size)), lith=lith, fault=fault,
                             volume_fraction=volume_fraction, fields=dict(variables), density=density,
                             density_basis=density_basis, metadata=dict(record, source='synthetic_truth'))

    first = next(iter(specs.values()))
    covariance = dict(
        model='gaussian', formula='sill * exp(-0.5 * (h / length_scale)**2)', applies_to='normal scores',
        range_m=range_m, range_definition='practical range (correlation 0.05)',
        practical_range=axis_ranges.tolist(), length_scale=(axis_ranges / PRACTICAL_RANGE_FACTOR).tolist(),
        sill=1., nugget=0., anisotropy=ratios.tolist(), axes='x, y, z (no rotation)',
        log_sill=float(first['std']) ** 2 if first['distribution'] == 'lognormal' else None,
        correlation=joint.tolist(), correlation_order=list(specs) + ['density'],
        coregionalisation='intrinsic (one shared structure)', independent_domains=True,
        simulator='GaussianFieldSimulator (spectral, float64)', n_frequencies=int(simulator.n_frequencies),
        basis_seed=seed, approximation='finite-feature approximation of the target covariance')
    metadata = dict(record, variables=means_record, density=dict(mean=density_mean, std=density_std,
                                                                   basis=density_basis, unit='t/m3'),
                    all_domain_keys=[list(k) for k in all_keys], n_cells=n_cells)
    var_units['density'] = 't/m3'
    return SyntheticTruth(geo_model=geo_model, block_model=block_model, grade=variables[grade_name],
                          density=density, covariance=covariance, mineralised_domain=mineralised_domain,
                          seed=seed, metadata=metadata, variables=variables, units=var_units,
                          grade_name=grade_name)
