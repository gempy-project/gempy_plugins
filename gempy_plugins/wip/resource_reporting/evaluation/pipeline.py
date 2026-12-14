"""Synthetic-truth evaluation pipeline (wip; owner: F3).

Runs the resource-reporting workflow against known synthetic deposits and measures,
with the E2 metrics, how well its intervals, indicators, example categories, domain
probabilities, tonnages and grade-tonnage curves track the truth. Not part of the
gallery; ``run_evaluation.py`` is the command-line entry point and writes
``RESULTS.md``.

Not a compliance tool. The numbers are evaluation results for a synthetic study, not
evidence about any real deposit, and every parameter (including each classification
threshold, labelled in the configuration) is a choice made for this study only.

One replicate (a truth seed and a drilling design)
--------------------------------------------------
1. **Truth.** ``make_synthetic_truth`` on the configured geometry. The geology varies
   with the truth seed (fold amplitude and layer thickness drawn uniformly from the
   configured ranges), so geological metrics are replicated too. The truth simulator
   uses ``basis_seed = truth seed`` and the configured ``n_frequencies``.
2. **Drilling.** ``drill_regular`` at ``spacing_factor x a`` (``a`` = variogram range)
   or ``drill_clustered``, vertical holes, ``assay_noise`` on (multiplicative, the
   configured coefficient of variation), sample length equal to the cell height.
3. **Geology re-interpolated from drillholes only.** A new GemPy model with the same
   extent, resolution and stratigraphic order is built from the logged contacts alone:
   every contact point of each surface becomes a surface point, and every contact also
   carries an orientation, the normal of the least-squares plane through its
   ``orientation_neighbours`` nearest contacts of the same surface (in plan). A
   neighbourhood that does not span a plane (holes on one line) takes the surface-wide
   least-squares plane instead (minimum-norm solution, so the dip across the line is 0);
   a surface with fewer than three contacts gets one surface-wide orientation at their
   centroid. Nothing else is taken from the truth model (only its stratigraphic order,
   extent and grid). The geometry used has no fault, so no fault is re-interpolated.
4. **Geological ensemble.** ``run_perturbed_ensemble`` on the re-interpolated model:
   every orientation is tilted by a random angle (configured standard deviation)
   while every logged contact is held fixed (``fixed_surface_points``,
   ``sample_domains='logged'``); logged-domain mismatches are recorded.
5. **Estimator.** Different from the truth: ``basis_seed = truth seed + offset`` and
   its own ``n_frequencies``. Grades of the samples logged in the mineralised unit are
   normal-score transformed (cell-declustering weights; explicit tails, lower bound and
   upper factor times the data maximum), conditioned on the known-mean path with a
   noise variance converted from the assay coefficient of variation
   (``ln(1 + cv^2) / var(ln grade)``), and simulated. The *kriged* estimate is the
   unknown-mean (ordinary-kriging-like) engine on raw grades, whose diagnostics feed
   the indicators; the E-type estimate (mean of the back-transformed realizations) is
   reported beside it in M7. Both use the Euclidean cell-centre metric of the truth.
6. **Variograms.** ``true``: the truth's Gaussian length scale, unit sill, no nugget.
   ``fitted``: a Gaussian model with nugget fitted to the experimental variogram of the
   normal scores (grid search, Cressie weights, sill 1); fewer than three lag bins with
   enough pairs is a recorded fit failure and that arm is skipped for the replicate.

Metrics (E2): M1 panel coverage at the configured levels for nine arms (``ARMS``): on
the true domain with the true variogram, the same with a denser estimator basis
(``n_frequencies_dense``), the same with the truth's own lognormal law instead of the
normal scores of the samples (an oracle that isolates the transform), a matched-basis
control (the truth's own basis seed and ``n_frequencies``, so the estimator's
finite-feature covariance equals the truth's realised one; a circular control, not an
evaluation of the estimator), the matched-basis control with the oracle transform as well
(both mismatches removed: a check that the engine, the panel intervals and the harness
reach nominal coverage when nothing is mis-specified), and with the fitted variogram; on the re-interpolated domain, grade on cells inside both domains;
and panel content (m3 x grade) with the re-interpolated domain fixed and with the
domain varying over the geological ensemble; M2 Spearman rank of each indicator against the absolute error of
the kriged estimate; M3 error by category for each example criteria set
(``grade_mae_rel`` monotonicity with ``strict=False, absolute=False``); M4 clause 6.7
analytical cases; M5 Brier score and reliability of the domain probability; M6 volume
and tonnage against the truth, a volume mesh and the input formula; M7 kriged, E-type
and simulated grade-tonnage curves against the true curve.

Determinism: every random draw is keyed by the truth seed, the design index and a tag;
torch runs single-threaded inside a replicate (and BLAS too when ``threadpoolctl`` is
installed), so results do not depend on the number of worker processes.
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..contracts import CATEGORY_ORDER, Category, EvidenceItem, jsonable
from .metrics import (
    MetricsReport, brier_score, compare_grade_tonnage, error_by_category, grade_tonnage_arrays,
    indicator_error_correlation, interval_coverage, pool_coverage, probability_reliability, spearman_rank,
    tonnage_error,
)

__all__ = ['CONFIG_DIR', 'ARMS', 'load_config', 'run_replicate', 'truth_reference', 'analytical_cases',
           'run_evaluation', 'EvaluationResult', 'AnalyticalCases', 'fit_gaussian_variogram',
           'reinterpolate_geology', 'deterministic_view']

CONFIG_DIR = Path(__file__).parent / 'configs'

#: M1 arms, in reporting order.
ARMS = ('true_domain/true_variogram', 'true_domain/true_variogram_dense_basis',
        'true_domain/true_variogram_oracle_transform', 'true_domain/matched_basis_control',
        'true_domain/matched_basis_oracle_control', 'true_domain/fitted_variogram', 'reinterpolated/true_variogram',
        'content/fixed_geology', 'content/geological_ensemble')
ARM_TEXT = {
    'true_domain/true_variogram': 'Truth domain, true variogram: panel grade (grade uncertainty only)',
    'true_domain/true_variogram_dense_basis': 'Truth domain, true variogram, denser estimator basis '
                                              '(n_frequencies_dense): panel grade',
    'true_domain/true_variogram_oracle_transform': 'Truth domain, true variogram, oracle transform (the known '
                                                   'lognormal law instead of the normal scores of the samples): '
                                                   'panel grade',
    'true_domain/matched_basis_control': 'Control, truth domain: the truth\'s own basis seed and n_frequencies '
                                         '(the estimator covariance equals the truth\'s realised finite-feature '
                                         'covariance; circular, not an evaluation of the estimator): panel grade',
    'true_domain/matched_basis_oracle_control': 'Control, truth domain: the truth\'s own basis and the oracle '
                                                'transform (no basis or transform mismatch; a harness check, not '
                                                'an evaluation of the estimator): panel grade',
    'true_domain/fitted_variogram': 'Truth domain, fitted variogram: panel grade',
    'reinterpolated/true_variogram': 'Re-interpolated domain, true variogram: panel grade on cells inside both '
                                     'the estimated and the true domain',
    'content/fixed_geology': 'Panel content (m3 x grade) with the re-interpolated domain held fixed',
    'content/geological_ensemble': 'Panel content (m3 x grade) with the domain varying over the geological '
                                   'ensemble',
}

#: Indicators ranked in M2 (when present).
M2_KEYS = ('kriging_variance', 'kriging_efficiency', 'slope_of_regression', 'n_samples', 'dist_nearest',
           'dist_nth_hole', 'local_spacing', 'sim_cv_panel', 'domain_probability', 'domain_entropy',
           'block_variance', 'x_panel_kriging_efficiency', 'x_panel_slope_of_regression', 'x_sim_cv_cell',
           'x_panel_rel_halfwidth_small', 'x_panel_rel_halfwidth_large')

_REQUIRED = ('name', 'description', 'truth', 'truth_seeds', 'designs', 'drilling', 'clustered', 'geology',
             'estimator', 'panels', 'levels', 'coverage_confidence', 'indicators', 'criteria_sets', 'm4', 'm5',
             'm6', 'm7', 'sanity_gate')
_PACKAGES = ('numpy', 'scipy', 'torch', 'gempy', 'gempy_engine', 'gempy_plugins')


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------

def load_config(name_or_path: str) -> dict:
    """Read a configuration: ``'quick'``/``'full'`` (from ``configs/``) or a JSON path."""
    path = Path(name_or_path)
    if not path.suffix:
        path = CONFIG_DIR / f"{name_or_path}.json"
    if not path.exists():
        raise FileNotFoundError(f"no evaluation configuration at {path}")
    config = json.loads(path.read_text())
    missing = [key for key in _REQUIRED if key not in config]
    if missing:
        raise ValueError(f"configuration {path.name} misses keys {missing}")
    for design in config['designs']:
        if design['pattern'] not in ('regular', 'clustered'):
            raise ValueError(f"unknown drilling pattern {design['pattern']!r}")
    for criteria in config['criteria_sets']:
        if criteria.get('label') not in ('CP-defined for this synthetic example',
                                         'an industry convention, used for illustration only'):
            raise ValueError(f"criteria set {criteria.get('name')!r} needs one of the two threshold labels")
    labels = ('CP-defined for this synthetic example', 'an industry convention, used for illustration only')
    for key in ('m4', 'm7'):
        if config[key].get('label') not in labels:
            raise ValueError(f"{key} thresholds need one of the two threshold labels in '{key}.label'")
    if len(set(config['truth_seeds'])) != len(config['truth_seeds']):
        raise ValueError("truth_seeds must be distinct")
    return config


def _seed(truth_seed: int, design_index: int, tag: int) -> int:
    """Integer seed keyed by (truth seed, design, tag); independent of run order."""
    return int(np.random.SeedSequence([int(truth_seed), int(design_index), int(tag)]).generate_state(1)[0])


def replicate_seeds(config: dict, truth_seed: int, design_index: int) -> Dict[str, int]:
    return dict(truth=int(truth_seed), truth_basis=int(truth_seed),
                estimator_basis=int(truth_seed) + int(config['estimator']['basis_seed_offset']),
                drilling=_seed(truth_seed, design_index, 1), geology=_seed(truth_seed, design_index, 2),
                simulation=_seed(truth_seed, design_index, 3))


# ---------------------------------------------------------------------------
# truth, drilling and geology
# ---------------------------------------------------------------------------

def geology_parameters(config: dict, truth_seed: int) -> Dict[str, float]:
    """Fold amplitude and layer thickness of the truth model for ``truth_seed``."""
    variation = config['truth']['geology_variation']
    rng = np.random.default_rng(np.random.SeedSequence([int(truth_seed), 0, 0]))
    return {name: float(rng.uniform(*variation[name])) for name in sorted(variation)}


def make_truth(config: dict, truth_seed: int):
    from .synthetic_truth import make_synthetic_truth
    t = config['truth']
    return make_synthetic_truth(
        t['geometry'], t['resolution'], seed=int(truth_seed), range_m=t['range_m'], log_mean=t['log_mean'],
        log_std=t['log_std'], density_mean=t['density_mean'], density_std=t['density_std'],
        density_correlation=t['density_correlation'], mineralised_unit=t['mineralised_unit'],
        grade_unit=t['grade_unit'], density_basis=t['density_basis'], n_frequencies=t['n_frequencies'],
        model_kwargs=geology_parameters(config, truth_seed))


def drill(config: dict, truth, design: dict, seed: int):
    from .drilling import drill_clustered, drill_regular
    d = config['drilling']
    common = dict(sample_length=d['sample_length'], seed=seed, azimuth=d['azimuth'], dip=d['dip'],
                  assay_noise=d['assay_noise_cv'])
    if design['pattern'] == 'regular':
        spacing = float(design['spacing_factor']) * float(config['truth']['range_m'])
        return drill_regular(truth, spacing, jitter=d['jitter_fraction'] * spacing, **common)
    c = config['clustered']
    return drill_clustered(truth, c['n_holes'], n_clusters=c['n_clusters'], cluster_radius=c['cluster_radius_m'],
                           **common)


def _plane_orientation(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray, str]:
    """Centroid and unit normal (pointing up) of a least-squares plane ``z = z0 + b dx + c dy``."""
    centroid = points.mean(axis=0)
    if len(points) < 2:
        return centroid, np.array([0., 0., 1.]), 'horizontal (single contact)'
    d = points - centroid
    (b, c), *_ = np.linalg.lstsq(d[:, :2], d[:, 2], rcond=None)
    normal = np.array([-b, -c, 1.])
    rank = np.linalg.matrix_rank(d[:, :2], tol=1e-6)
    method = 'least-squares plane' if rank == 2 else 'least-squares line (minimum norm: no dip across the line)'
    return centroid, normal / np.linalg.norm(normal), method


def _local_orientations(points: np.ndarray, neighbours: int) -> Tuple[np.ndarray, np.ndarray, str]:
    """One orientation per contact from the plane through its ``neighbours`` nearest contacts.

    Contacts whose neighbourhood does not span a plane (holes on one line) take the
    surface-wide least-squares orientation instead.
    """
    centroid, global_normal, global_method = _plane_orientation(points)
    k = min(int(neighbours), len(points))
    if len(points) < 3 or k < 3:
        return centroid[None, :], global_normal[None, :], global_method
    from scipy.spatial import cKDTree
    _, index = cKDTree(points[:, :2]).query(points[:, :2], k=k)
    normals, local = [], 0
    for row in np.atleast_2d(index):
        patch = points[row]
        d = patch[:, :2] - patch[:, :2].mean(axis=0)
        if np.linalg.matrix_rank(d, tol=1e-6) == 2:
            _, normal, _ = _plane_orientation(patch)
            local += 1
        else:
            normal = global_normal
        normals.append(normal)
    return points.copy(), np.asarray(normals), (f"local least-squares planes through the {k} nearest contacts "
                                                f"({local} of {len(points)} local, the rest surface-wide)")


def reinterpolate_geology(truth, contacts: Mapping[str, np.ndarray], *, orientation_neighbours: int):
    """GemPy model of the truth's stratigraphy from drillhole contacts only (see the module docstring)."""
    import gempy as gp

    frame = truth.geo_model.structural_frame
    if any(group.is_fault for group in frame.structural_groups):
        raise ValueError("re-interpolation from contacts supports stratigraphic models without faults only")
    names = [e.name for g in frame.structural_groups for e in g.elements]
    elements, record = [], dict(method='contacts only; orientations from planes through the contacts', surfaces={})
    for name in names:
        points = np.asarray(contacts.get(name, np.zeros((0, 3))), dtype=float).reshape(-1, 3)
        if len(points) == 0:
            raise ValueError(f"no logged contact for surface {name!r}; it cannot be re-interpolated")
        where, normals, method = _local_orientations(points, orientation_neighbours)
        record['surfaces'][name] = dict(n_contacts=int(len(points)), n_orientations=int(len(where)),
                                        mean_orientation=(normals.mean(axis=0) / np.linalg.norm(normals.mean(axis=0))
                                                          ).tolist(), orientation_method=method)
        elements.append(gp.data.StructuralElement(
            name=name, color='#999999',
            surface_points=gp.data.SurfacePointsTable.from_arrays(x=points[:, 0], y=points[:, 1], z=points[:, 2],
                                                                  names=name),
            orientations=gp.data.OrientationsTable.from_arrays(
                x=where[:, 0], y=where[:, 1], z=where[:, 2], G_x=normals[:, 0], G_y=normals[:, 1],
                G_z=normals[:, 2], names=name)))
    group = gp.data.StructuralGroup(name='stratigraphy', elements=elements,
                                    structural_relation=gp.data.StackRelationType.ERODE)
    new_frame = gp.data.StructuralFrame(structural_groups=[group], color_gen=gp.data.ColorsGenerator())
    grid = truth.geo_model.grid.regular_grid
    model = gp.create_geomodel(project_name='reinterpolated_from_contacts',
                               extent=[float(v) for v in np.asarray(grid.extent)],
                               resolution=[int(v) for v in grid.resolution], structural_frame=new_frame)
    model.update_transform(gp.data.GlobalAnisotropy.NONE)
    options = model.interpolation_options.evaluation_options
    options.mesh_extraction = False
    options.compute_scalar_gradient = False
    gp.compute_model(model, engine_config=gp.data.GemPyEngineConfig(
        backend=gp.data.AvailableBackends.numpy, dtype='float64', use_gpu=False))
    if list(model.structural_frame.elements_names) != list(frame.elements_names):
        raise RuntimeError("re-interpolated model does not reproduce the truth's unit order")
    return model, record


def orientation_tilt(sigma_deg: float):
    """Perturbation for ``run_perturbed_ensemble``: tilt every orientation normal at random.

    The horizontal components of each unit normal get independent Gaussian noise with
    standard deviation ``tan(sigma_deg)`` before renormalisation (a tilt of roughly
    ``sigma_deg``). Surface points are not touched.
    """
    sigma = math.tan(math.radians(float(sigma_deg)))

    def perturb(model, rng: np.random.Generator) -> None:
        import gempy as gp
        data = model.orientations_copy.data
        normals = np.column_stack([data['G_x'], data['G_y'], data['G_z']]).astype(float)
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        normals[:, :2] += rng.normal(size=(len(normals), 2)) * sigma
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        gp.modify_orientations(model, slice=None, G_x=normals[:, 0], G_y=normals[:, 1], G_z=normals[:, 2])

    perturb.description = dict(kind='orientation_tilt', sigma_deg=float(sigma_deg))
    return perturb


class EuclideanEmbedding:
    """Embedding-like object for the in-house engine on Euclidean cell centres of chosen cells."""

    def __init__(self, cell_centers: np.ndarray, cells: np.ndarray, resolution, domain_key):
        self.node_indices = np.asarray(cells, dtype=np.int64)
        self.coordinates = np.ascontiguousarray(np.asarray(cell_centers, dtype=float)[self.node_indices])
        self.component_ids = np.zeros(len(self.node_indices), dtype=np.int64)
        self.grid_shape = tuple(int(n) for n in resolution)
        self.metadata = dict(domain_keys=[list(domain_key)], sampling='euclidean_cell_centres')
        self.fingerprint = None

    def nodes_of(self, cells: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Active-node index of each cell and a bool mask of cells that are active."""
        cells = np.asarray(cells, dtype=np.int64)
        position = np.searchsorted(self.node_indices, cells)
        position = np.clip(position, 0, max(len(self.node_indices) - 1, 0))
        found = self.node_indices[position] == cells if len(self.node_indices) else np.zeros(len(cells), bool)
        return position, found


# ---------------------------------------------------------------------------
# variogram fit and simulation
# ---------------------------------------------------------------------------

def fit_gaussian_variogram(xyz: np.ndarray, scores: np.ndarray, settings: Mapping[str, Any]) -> dict:
    """Fit ``nugget + (1 - nugget)(1 - exp(-0.5 (h / l)^2))`` to normal-score semivariances.

    Pairs are binned by Euclidean lag (``lag_m`` wide, up to ``max_lag_m``); bins with at
    least ``min_pairs`` pairs are used, weighted by ``pairs / model^2`` (Cressie). The
    practical range ``l * sqrt(2 ln 20)`` and the nugget are searched on the configured
    grids; the sill is fixed at 1 (normal scores). Fewer than three usable bins gives
    ``status='failed'``.
    """
    from scipy.spatial.distance import pdist

    from .synthetic_truth import PRACTICAL_RANGE_FACTOR

    xyz = np.asarray(xyz, dtype=float)
    scores = np.asarray(scores, dtype=float)
    record = dict(model='gaussian with nugget, sill 1 (normal scores)', weights='Cressie (pairs / model^2)',
                  lag_m=float(settings['lag_m']), max_lag_m=float(settings['max_lag_m']),
                  min_pairs=int(settings['min_pairs']))
    if len(scores) < 3:
        return dict(record, status='failed', reason='fewer than three samples')
    h = pdist(xyz)
    gamma = .5 * pdist(scores[:, None], 'sqeuclidean')
    edges = np.arange(0., float(settings['max_lag_m']) + float(settings['lag_m']) * .5, float(settings['lag_m']))
    keep = (h > 0) & (h <= edges[-1])
    index = np.clip(np.searchsorted(edges, h[keep], side='right') - 1, 0, len(edges) - 2)
    count = np.bincount(index, minlength=len(edges) - 1)
    mean_h = np.bincount(index, weights=h[keep], minlength=len(edges) - 1) / np.maximum(count, 1)
    mean_g = np.bincount(index, weights=gamma[keep], minlength=len(edges) - 1) / np.maximum(count, 1)
    usable = count >= int(settings['min_pairs'])
    record.update(bins=dict(lag=mean_h[usable].tolist(), gamma=mean_g[usable].tolist(),
                            pairs=count[usable].tolist()))
    if usable.sum() < 3:
        return dict(record, status='failed', reason=f"{int(usable.sum())} lag bins with at least "
                                                    f"{int(settings['min_pairs'])} pairs (3 needed)")
    ranges = np.linspace(*settings['range_grid_m'][:2], int(settings['range_grid_m'][2]))
    nuggets = np.linspace(*settings['nugget_grid'][:2], int(settings['nugget_grid'][2]))
    hh, gg, nn = mean_h[usable], mean_g[usable], count[usable]
    scale = ranges[:, None, None] / PRACTICAL_RANGE_FACTOR
    model = nuggets[None, :, None] + (1. - nuggets[None, :, None]) * (1. - np.exp(-.5 * (hh / scale) ** 2))
    model = np.maximum(model, 1e-12)
    loss = np.sum(nn * ((gg - model) / model) ** 2, axis=2)
    i, j = np.unravel_index(int(np.argmin(loss)), loss.shape)
    at_edge = i in (0, len(ranges) - 1) or j == len(nuggets) - 1
    return dict(record, status='ok', range_m=float(ranges[i]), nugget=float(nuggets[j]),
                length_scale=float(ranges[i] / PRACTICAL_RANGE_FACTOR), at_grid_edge=bool(at_edge))


def _simulate_normal_scores(embedding: EuclideanEmbedding, nodes: np.ndarray, scores: np.ndarray, *,
                            length_scale: float, variance: float, noise: float, n_frequencies: int, basis_seed: int,
                            seed: int, n_realizations: int, n_cells: int, transform, name: str,
                            truth_basis: bool = False):
    """Conditional normal-score realizations. ``truth_basis=True`` marks the matched-basis
    controls, which condition on the truth's own finite basis: the truth lies in that
    basis, so the basis-load warning does not apply there and is switched off."""
    from gempy_plugins.property_estimation.gaussian_fields import GaussianCovariance, GaussianFieldSimulator
    from gempy_plugins.property_estimation.realizations import PropertyRealizations

    simulator = GaussianFieldSimulator(embedding, GaussianCovariance(length_scale=length_scale, variance=variance),
                                       dtype='float64', n_frequencies=n_frequencies, basis_seed=basis_seed)
    field_ = simulator.condition(nodes, scores, mean=0., noise_variance=noise,
                                 **(dict(basis_warning_ratio=None) if truth_basis else {}))
    draws = field_.simulate(realizations=n_realizations, seed=seed)
    return PropertyRealizations.from_conditional_gaussian(draws, n_cells=n_cells, transform=transform, name=name)


class _OracleLogTransform:
    """The truth's own lognormal law, ``z = (ln g - log_mean) / log_std`` (oracle arm of M1 only)."""

    def __init__(self, log_mean: float, log_std: float):
        self.log_mean, self.log_std = float(log_mean), float(log_std)

    def forward(self, values: np.ndarray) -> np.ndarray:
        return (np.log(np.asarray(values, dtype=float)) - self.log_mean) / self.log_std

    def back(self, scores: np.ndarray) -> np.ndarray:
        return np.exp(self.log_mean + self.log_std * np.asarray(scores, dtype=float))


def _restricted(realizations, keep: np.ndarray, domain_key):
    from gempy_plugins.property_estimation.realizations import PropertyRealizations
    values = np.where(keep[None, :], realizations.values, np.nan)
    return PropertyRealizations(values, [tuple(domain_key)], realizations.seeds, realizations.transform,
                                dict(realizations.metadata, restricted_cells=int(keep.sum())), realizations.name)


@contextlib.contextmanager
def _single_thread():
    import torch
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        limiter = None
        try:
            from threadpoolctl import threadpool_limits
            limiter = threadpool_limits(1)
        except ImportError:          # optional: BLAS threads then follow the environment
            pass
        try:
            yield
        finally:
            if limiter is not None:
                limiter.unregister() if hasattr(limiter, 'unregister') else limiter.restore_original_limits()
    finally:
        torch.set_num_threads(previous)


# ---------------------------------------------------------------------------
# coverage helpers
# ---------------------------------------------------------------------------

def _panel_coverage(realizations, block_model, panels, truth_panel: np.ndarray, levels, confidence) -> dict:
    from ..panels import panel_intervals
    out = {}
    for level in levels:
        intervals = panel_intervals(realizations, block_model, panels, level)
        result = interval_coverage(truth_panel, intervals.lo, intervals.hi, confidence=confidence, nominal=level)
        rel = intervals.rel_halfwidth[np.isfinite(intervals.rel_halfwidth)]
        out[float(level)] = dict(coverage=result, median_rel_halfwidth=float(np.median(rel)) if rel.size else math.nan)
    return out


def _content_coverage(content: np.ndarray, truth: np.ndarray, keep: np.ndarray, levels, confidence) -> dict:
    out = {}
    for level in levels:
        lo, hi = np.quantile(content[:, keep], [(1. - level) / 2., (1. + level) / 2.], axis=0, method='linear')
        result = interval_coverage(truth[keep], lo, hi, confidence=confidence, nominal=level)
        mean = content[:, keep].mean(axis=0)
        with np.errstate(invalid='ignore', divide='ignore'):
            rel = np.where(mean > 0, (hi - lo) / (2. * np.where(mean > 0, mean, 1.)), np.nan)
        rel = rel[np.isfinite(rel)]
        out[float(level)] = dict(coverage=result, median_rel_halfwidth=float(np.median(rel)) if rel.size else math.nan)
    return out


def _coarse_panel_ids(resolution, reblock) -> Tuple[np.ndarray, int]:
    nx, ny, nz = (int(v) for v in resolution)
    rx, ry, rz = (int(v) for v in reblock)
    i, j, k = np.indices((nx, ny, nz)).reshape(3, -1)
    nyc, nzc = -(-ny // ry), -(-nz // rz)
    ids = ((i // rx) * nyc + j // ry) * nzc + k // rz
    return ids, int(-(-nx // rx) * nyc * nzc)


# ---------------------------------------------------------------------------
# one replicate
# ---------------------------------------------------------------------------

def run_replicate(config: dict, design_index: int, truth_seed: int) -> dict:
    """Run one (truth seed, design) replicate; never raises (failures are recorded)."""
    design = config['designs'][design_index]
    started = time.perf_counter()
    out: Dict[str, Any] = dict(design=design['name'], design_index=int(design_index), truth_seed=int(truth_seed),
                               status='ok', error=None)
    try:
        with _single_thread(), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            _replicate_body(config, design, int(design_index), int(truth_seed), out)
        out['warnings'] = sorted({f"{w.category.__name__}: {str(w.message).splitlines()[0][:160]}"
                                  for w in caught if 'gempy_plugins' in str(w.filename)})
    except Exception as exc:  # recorded and reported in RESULTS.md
        out['status'] = 'failed'
        out['error'] = f"{type(exc).__name__}: {str(exc).splitlines()[0][:300]}"
    out['seconds'] = time.perf_counter() - started
    return out


def _replicate_body(config: dict, design: dict, design_index: int, truth_seed: int, out: dict) -> None:
    from gempy_plugins.property_estimation.block_model import BlockModel, scatter_active_nodes
    from gempy_plugins.property_estimation.conditioning_data import ConditioningData
    from gempy_plugins.property_estimation.declustering import cell_declustering_weights
    from gempy_plugins.property_estimation.gaussian_fields import GaussianCovariance, GaussianFieldSimulator
    from gempy_plugins.property_estimation.tonnage import cell_tonnes
    from gempy_plugins.property_estimation.transforms import NormalScoreTransform

    from ..classification import ClassificationCriteria, Rule, assign_categories
    from ..geological_uncertainty import run_perturbed_ensemble
    from ..indicators import LocalSpacingOptions, compute_indicators
    from ..panels import PanelScheme, build_panels, panel_intervals, panel_means

    est = config['estimator']
    levels = [float(v) for v in config['levels']]
    confidence = float(config['coverage_confidence'])
    seeds = replicate_seeds(config, truth_seed, design_index)
    out['seeds'] = seeds

    # 1-2. truth and drilling ---------------------------------------------------------------
    truth = make_truth(config, truth_seed)
    out['geology_parameters'] = geology_parameters(config, truth_seed)
    true_key = tuple(truth.mineralised_domain[0])
    if len(truth.mineralised_domain) != 1:
        raise ValueError("the evaluation expects a single mineralised domain key")
    unit_id = int(true_key[0])
    bm_true = truth.block_model
    n_cells = truth.n_cells
    resolution = tuple(bm_true.resolution)
    centers = np.asarray(bm_true.cell_centers, dtype=float)
    true_dom = bm_true.domain_volume_fraction(true_key) > 0
    campaign = drill(config, truth, design, seeds['drilling'])
    samples = campaign.samples
    grade_all = np.asarray(samples.variables[truth.grade_name], dtype=float)
    logged = np.asarray(samples.logged_domain).astype(np.int64)
    selected = (logged == unit_id) & np.isfinite(grade_all)
    xyz, grade = np.asarray(samples.xyz_mid)[selected], grade_all[selected]
    density_s = np.asarray(samples.variables['density'], dtype=float)[selected]
    holes, cells = np.asarray(samples.hole_id)[selected], np.asarray(campaign.sample_cells)[selected]
    n_holes = int(len(np.unique(holes)))
    out['drilling'] = dict(pattern=campaign.pattern, spacing_m=campaign.spacing, n_holes=campaign.n_holes,
                           n_holes_in_unit=n_holes, n_samples_in_unit=int(selected.sum()))
    if selected.sum() < 3 or n_holes < 2:
        raise ValueError(f"only {int(selected.sum())} samples in {n_holes} holes inside the mineralised unit")

    # 5. normal scores and noise -------------------------------------------------------------
    weights = cell_declustering_weights(xyz, float(est['declustering_cell_m']))
    tails = (float(est['lower_tail']), float(est['upper_tail_factor']) * float(grade.max()))
    transform = NormalScoreTransform.fit(grade, weights, tails=tails)
    scores = transform.forward(grade)
    cv = float(config['drilling']['assay_noise_cv'])
    log_var = float(np.var(np.log(grade), ddof=1))
    noise_ns = math.log1p(cv ** 2) / log_var
    mean_g = float(np.sum(weights * grade))
    var_g = float(np.sum(weights * (grade - mean_g) ** 2) * len(grade) / (len(grade) - 1))
    fit = fit_gaussian_variogram(xyz, scores, est['variogram_fit'])
    ls_true = float(truth.covariance['length_scale'][0])
    out['estimator'] = dict(noise_variance_normal_scores=noise_ns, declustered_mean=mean_g,
                            declustered_variance=var_g, tails=list(tails), variogram_fit=fit,
                            true_length_scale=ls_true, n_frequencies=int(est['n_frequencies']),
                            n_frequencies_dense=int(est['n_frequencies_dense']),
                            basis_seed=seeds['estimator_basis'], truth_n_frequencies=int(truth.covariance['n_frequencies']),
                            truth_basis_seed=int(truth.covariance['basis_seed']))
    sim_kwargs = dict(n_frequencies=int(est['n_frequencies']), basis_seed=seeds['estimator_basis'],
                      seed=seeds['simulation'], n_realizations=int(est['n_realizations']), n_cells=n_cells,
                      transform=transform, name=truth.grade_name)
    reblock, reblock_large = tuple(config['panels']['reblock']), tuple(config['panels']['reblock_large'])
    coverage: Dict[str, Optional[dict]] = {arm: None for arm in ARMS}

    # M1 arms on the truth domain ------------------------------------------------------------
    emb_true = EuclideanEmbedding(centers, np.flatnonzero(true_dom), resolution, true_key)
    nodes_true, found = emb_true.nodes_of(cells)
    if not found.all():
        raise RuntimeError("a sample logged in the unit lies outside the truth domain")
    panels_true = build_panels(bm_true, PanelScheme(reblock=reblock), domain=true_key)
    truth_panel_grade = panel_means(truth.grade[None, :], panels_true)[0][0]
    variants = {'true_domain/true_variogram': (ls_true, 1., noise_ns, sim_kwargs),
                'true_domain/true_variogram_dense_basis': (ls_true, 1., noise_ns,
                                                           dict(sim_kwargs, n_frequencies=int(est['n_frequencies_dense'])))}
    oracle = _OracleLogTransform(config['truth']['log_mean'], config['truth']['log_std'])
    variants['true_domain/true_variogram_oracle_transform'] = (
        ls_true, 1., math.log1p(cv ** 2) / float(config['truth']['log_std']) ** 2, dict(sim_kwargs, transform=oracle))
    scores_by_arm = {'true_domain/true_variogram_oracle_transform': oracle.forward(grade)}
    truth_basis = dict(n_frequencies=int(truth.covariance['n_frequencies']),
                       basis_seed=int(truth.covariance['basis_seed']), truth_basis=True)
    variants['true_domain/matched_basis_control'] = (ls_true, 1., noise_ns, dict(sim_kwargs, **truth_basis))
    variants['true_domain/matched_basis_oracle_control'] = (
        ls_true, 1., variants['true_domain/true_variogram_oracle_transform'][2],
        dict(sim_kwargs, transform=oracle, **truth_basis))
    scores_by_arm['true_domain/matched_basis_oracle_control'] = scores_by_arm[
        'true_domain/true_variogram_oracle_transform']
    if fit['status'] == 'ok':
        variants['true_domain/fitted_variogram'] = (fit['length_scale'], 1. - fit['nugget'],
                                                    max(fit['nugget'], noise_ns), sim_kwargs)
    for arm, (length_scale, variance, noise, kwargs) in variants.items():
        reals = _simulate_normal_scores(emb_true, nodes_true, scores_by_arm.get(arm, scores), length_scale=length_scale,
                                        variance=variance, noise=noise, **kwargs)
        coverage[arm] = _panel_coverage(reals, bm_true, panels_true, truth_panel_grade, levels, confidence)

    # 3-4. re-interpolated geology and ensemble ----------------------------------------------
    geo_est, geology_record = reinterpolate_geology(
        truth, campaign.contacts, orientation_neighbours=int(config['geology']['orientation_neighbours']))
    bm_est = BlockModel.from_geo_model(geo_est)
    m6_cfg = config['m6']
    supersampled, supersample_error = None, 'not requested'
    if m6_cfg['supersample'] is not None:
        try:      # A4 refuses supersampling when its field evaluator disagrees with lith_block; recorded
            supersampled = BlockModel.from_geo_model(geo_est, supersample=int(m6_cfg['supersample']))
            supersample_error = None
        except ValueError as exc:
            supersample_error = str(exc).splitlines()[0][:200]
    density_est = float(np.mean(density_s))
    bm_est.set_density(density_est, basis=config['truth']['density_basis'])
    est_key = (unit_id, 0)
    if est_key not in bm_est.volume_fraction:
        raise ValueError(f"the re-interpolated model has no cell of domain {est_key}")
    est_dom = bm_est.domain_volume_fraction(est_key) > 0
    geo_cfg = config['geology']
    n_points = len(geo_est.surface_points_copy.data)
    ensemble = run_perturbed_ensemble(geo_est, orientation_tilt(geo_cfg['orientation_sigma_deg']),
                                      int(geo_cfg['n_realizations']), seed=seeds['geology'], sample_domains='logged',
                                      fixed_surface_points=np.arange(n_points))
    mismatch = ensemble.logged_mismatch(cells, logged[selected])
    out['geology'] = dict(geology_record, density_estimate=density_est, cells_true=int(true_dom.sum()),
                          cells_estimated=int(est_dom.sum()), cells_both=int((true_dom & est_dom).sum()),
                          ensemble_logged_mismatch_mean=float(np.mean(mismatch)),
                          ensemble_logged_mismatch_max=int(np.max(mismatch)))

    union = est_dom | (ensemble.lith == unit_id).any(axis=0)
    emb_est = EuclideanEmbedding(centers, np.flatnonzero(union), resolution, est_key)
    nodes_est, found = emb_est.nodes_of(cells)
    out['geology']['samples_outside_estimated_union'] = int((~found).sum())
    reals_union = _simulate_normal_scores(emb_est, nodes_est[found], scores[found], length_scale=ls_true,
                                          variance=1., noise=noise_ns, **sim_kwargs)
    simulator_ok = GaussianFieldSimulator(emb_est, GaussianCovariance(length_scale=ls_true, variance=var_g),
                                          dtype='float64', n_frequencies=int(est['n_frequencies']),
                                          basis_seed=seeds['estimator_basis'])
    umv = float(est['unknown_mean_variance_factor']) * var_g
    engine = simulator_ok.condition(nodes_est[found], grade[found], mean=mean_g,
                                    noise_variance=(cv * grade[found]) ** 2, unknown_mean_variance=umv)
    moments = engine.moments()
    kriged = scatter_active_nodes(np.asarray(moments.mean.detach().cpu().numpy() if hasattr(moments.mean, 'detach')
                                             else moments.mean, dtype=float), emb_est.node_indices, n_cells)
    etype = np.full(n_cells, np.nan)
    etype[union] = reals_union.values[:, union].mean(axis=0)
    out['estimator'].update(unknown_mean_variance=umv, estimation_method=engine.estimation_method)

    reals_est = _restricted(reals_union, est_dom, est_key)
    both = est_dom & true_dom
    panels_est = build_panels(bm_est, PanelScheme(reblock=reblock), domain=est_key)
    panels_large = build_panels(bm_est, PanelScheme(reblock=reblock_large), domain=est_key)
    truth_both = np.where(both, truth.grade, np.nan)
    if both.any():
        truth_panel_both = panel_means(truth_both[None, :], panels_est)[0][0]
        coverage['reinterpolated/true_variogram'] = _panel_coverage(
            _restricted(reals_union, both, est_key), bm_est, panels_est, truth_panel_both, levels, confidence)

    # content arms (volume x grade; density left out so only grade and geology vary)
    ids, n_coarse = _coarse_panel_ids(resolution, reblock)
    volume = float(bm_est.cell_volume)
    values = reals_union.values
    true_content = np.bincount(ids, weights=np.where(true_dom, volume * np.nan_to_num(truth.grade), 0.),
                               minlength=n_coarse)
    n_real, n_geo = values.shape[0], ensemble.n_realizations
    fixed = np.zeros((n_real, n_coarse))
    varying = np.zeros((n_real, n_coarse))
    for r in range(n_real):
        cell_values = volume * np.nan_to_num(values[r])
        fixed[r] = np.bincount(ids, weights=np.where(est_dom, cell_values, 0.), minlength=n_coarse)
        varying[r] = np.bincount(ids, weights=np.where(ensemble.lith[r % n_geo] == unit_id, cell_values, 0.),
                                 minlength=n_coarse)
    keep = (true_content > 0) | (fixed.max(axis=0) > 0) | (varying.max(axis=0) > 0)
    coverage['content/fixed_geology'] = _content_coverage(fixed, true_content, keep, levels, confidence)
    coverage['content/geological_ensemble'] = _content_coverage(varying, true_content, keep, levels, confidence)
    out['coverage'] = coverage
    out['content'] = dict(n_panels=int(keep.sum()), pairing='grade realization r with geology realization r mod '
                                                            f'{n_geo}', unit=f"m3 x {truth.units[truth.grade_name]}")

    # indicators ------------------------------------------------------------------------------
    ind_cfg = config['indicators']
    conditioning = ConditioningData(xyz[:, 0], xyz[:, 1], xyz[:, 2], grade, hole_id=holes, name=truth.grade_name)
    nth_hole = min(int(ind_cfg['nth_hole']), n_holes)
    spacing_holes = min(int(ind_cfg['spacing_n_holes']), n_holes)
    indicators = compute_indicators(
        bm_est, conditioning, engine=engine, realizations=reals_est, domain_ensemble=ensemble, panel=panels_est,
        domain=est_key, nth_hole=nth_hole,
        spacing=LocalSpacingOptions(n_holes=spacing_holes, plane=ind_cfg['spacing_plane'], point='top'))
    arrays = {key: np.asarray(indicators[key], dtype=float) for key in indicators}
    panel_level = [c.get('panel_level') for c in config['criteria_sets'] if c.get('panel_level') is not None]
    panel_level = float(panel_level[0]) if panel_level else max(levels)
    arrays['x_panel_rel_halfwidth_small'] = panel_intervals(reals_est, bm_est, panels_est, panel_level).to_cells()
    arrays['x_panel_rel_halfwidth_large'] = panel_intervals(reals_est, bm_est, panels_large, panel_level).to_cells()
    out['indicators'] = dict(available=indicators.available(), nth_hole=nth_hole, spacing_n_holes=spacing_holes,
                             estimation_method=indicators.metadata.get('estimation_method'),
                             panel_level=panel_level)

    # M2 ----------------------------------------------------------------------------------------
    estimate_both = np.where(both, kriged, np.nan)
    ranked = {key: arrays[key] for key in M2_KEYS if key in arrays}
    out['m2'] = indicator_error_correlation(ranked, estimate_both, truth_both, error='absolute')
    m2_cells = both & np.isfinite(kriged)
    out['m2_cells'] = dict(abs_error=np.abs(kriged - truth.grade)[m2_cells],
                           indicators={key: v[m2_cells] for key, v in ranked.items()})

    # M3 ----------------------------------------------------------------------------------------
    tonnes_est = cell_tonnes(bm_est, domain=est_key)
    tonnes_true = cell_tonnes(bm_true, domain=true_key)
    relevant = est_dom | true_dom
    out['m3'], out['m3_cells'] = {}, dict(tonnes_estimate=tonnes_est[relevant], tonnes_true=tonnes_true[relevant],
                                          grade_estimate=kriged[relevant], grade_true=truth.grade[relevant],
                                          category={})
    for criteria_cfg in config['criteria_sets']:
        criteria = _criteria(criteria_cfg, ClassificationCriteria, Rule)
        result = assign_categories(arrays, criteria, block_model=bm_est)
        errors = error_by_category(result.category, tonnes_estimate=tonnes_est, tonnes_true=tonnes_true,
                                   grade_estimate=kriged, grade_true=truth.grade, variable=truth.grade_name)
        out['m3'][criteria_cfg['name']] = dict(
            errors=errors, monotonicity=errors.monotonicity('grade_mae_rel', strict=False, absolute=False),
            counts=result.record['counts']['after_overrides'])
        out['m3_cells']['category'][criteria_cfg['name']] = result.category[relevant]

    # M5 ----------------------------------------------------------------------------------------
    probability = ensemble.probability(est_key)
    outcome = (bm_true.lith == unit_id).astype(float)
    modelled = bm_true.lith > 0
    out['m5'] = dict(brier_ensemble=brier_score(probability[modelled], outcome[modelled]),
                     brier_deterministic=brier_score(est_dom[modelled].astype(float), outcome[modelled]),
                     cells_uncertain=int(np.sum((probability > 0) & (probability < 1))))
    out['m5_cells'] = dict(probability=probability[modelled], outcome=outcome[modelled])

    # M6 ----------------------------------------------------------------------------------------
    m6 = dict(volume_estimate=float(volume * bm_est.domain_volume_fraction(est_key).sum()),
              volume_supersampled=(math.nan if supersampled is None
                                   else float(volume * supersampled.domain_volume_fraction(est_key).sum())),
              supersample_error=supersample_error, tonnes_estimate=float(tonnes_est.sum()), tonnes_true=float(tonnes_true.sum()),
              volume_true_stair_step=float(volume * true_dom.sum()), supersample=m6_cfg['supersample'])
    if m6_cfg['mesh']:
        m6['volume_estimate_mesh'] = _unit_mesh_volume(geo_est, config['truth']['mineralised_unit'],
                                                       int(m6_cfg['mesh_cells']))
    out['m6'] = m6

    # M7 ----------------------------------------------------------------------------------------
    cutoffs = [float(v) for v in config['m7']['cutoffs']]
    weights_true = np.where(both, tonnes_true, 0.)
    truth_curve = grade_tonnage_arrays(weights_true, truth_both, cutoffs)
    simulated = grade_tonnage_arrays(weights_true, np.where(both[None, :], values, np.nan), cutoffs)
    candidates = dict(kriged=grade_tonnage_arrays(weights_true, estimate_both, cutoffs),
                      etype=grade_tonnage_arrays(weights_true, np.where(both, etype, np.nan), cutoffs),
                      simulated=simulated)
    out['m7'] = compare_grade_tonnage(cutoffs, truth_curve, candidates, band=float(config['m7']['band']))


def _criteria(cfg: dict, ClassificationCriteria, Rule):
    rules = {Category(name): [Rule(*rule) for rule in rule_list] for name, rule_list in cfg['rules'].items()}
    return ClassificationCriteria(rules=rules, rationale=cfg['rationale'], convention_label=cfg['convention_label'],
                                  smoothing=None, fallback=Category(cfg['fallback']))


def _unit_mesh_volume(geo_model, unit: str, cells: int) -> float:
    from gempy_plugins.volume_mesh.api import compute_volume_mesh
    mesh = compute_volume_mesh(geo_model, cells=cells, remesh=False)
    volumes = list(mesh.unit_volumes.values())
    return float(sum(v for v, name in zip(volumes, mesh.unit_names) if name == unit))


def truth_reference(config: dict, truth_seed: int) -> dict:
    """M6 references of the truth geology for ``truth_seed`` (stair step, input formula, mesh)."""
    started = time.perf_counter()
    out: Dict[str, Any] = dict(truth_seed=int(truth_seed), status='ok', error=None)
    try:
        with _single_thread(), warnings.catch_warnings():
            warnings.simplefilter('ignore')
            truth = make_truth(config, truth_seed)
            key = tuple(truth.mineralised_domain[0])
            bm = truth.block_model
            extent = np.asarray(bm.extent, dtype=float).reshape(3, 2)
            params = geology_parameters(config, truth_seed)
            out.update(volume_stair_step=float(bm.cell_volume * bm.domain_volume_fraction(key).sum()),
                       volume_input_formula=float(params['layer_thickness'] * np.prod(extent[:2, 1] - extent[:2, 0])),
                       geology_parameters=params)
            if config['m6']['mesh']:
                out['volume_mesh'] = _unit_mesh_volume(truth.geo_model, config['truth']['mineralised_unit'],
                                                       int(config['m6']['mesh_cells']))
    except Exception as exc:  # recorded
        out['status'] = 'failed'
        out['error'] = f"{type(exc).__name__}: {str(exc).splitlines()[0][:300]}"
    out['seconds'] = time.perf_counter() - started
    return out


# ---------------------------------------------------------------------------
# M4: clause 6.7 analytical cases
# ---------------------------------------------------------------------------

@dataclass
class AnalyticalCases:
    """Extrapolated share of a slab against closed-form values (M4)."""
    rows: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return dict(rows=jsonable(self.rows))

    def summary(self) -> str:
        worst = max((abs(r['difference']) for r in self.rows), default=math.nan)
        return f"Clause 6.7 analytical cases: {len(self.rows)} cases, largest |computed - expected| {worst:.4g}."

    def to_markdown(self) -> str:
        lines = ['| case | basis | expected proportion | computed proportion | difference | note |',
                 '|---|---|---|---|---|---|']
        lines += [f"| {r['case']} | {r['basis']} | {r['expected']:.4f} | {r['computed']:.4f} | "
                  f"{r['difference']:+.4f} | {r['note']} |" for r in self.rows]
        return '\n'.join(lines)


def _slab(size_x: float, size_y: float):
    from gempy_plugins.property_estimation.block_model import BlockModel
    nx, ny = int(round(size_x)), int(round(size_y))
    i, j = np.indices((nx, ny)).reshape(2, -1)
    centers = np.column_stack([i + .5, j + .5, np.full(i.size, .5)])
    n = nx * ny
    return BlockModel(extent=(0., float(nx), 0., float(ny), 0., 1.), resolution=(nx, ny, 1), cell_centers=centers,
                      cell_volume=1., lith=np.ones(n, dtype=np.int64), fault=np.zeros(n, dtype=np.int64),
                      volume_fraction={(1, 0): np.ones(n)}, density=np.ones(n), density_basis='dry')


def analytical_cases(config: dict) -> AnalyticalCases:
    """Clause 6.7 extrapolation shares on 1 m slabs against closed-form areas (M4).

    * single vertical hole at the centre of a square slab, distance basis: the share
      outside a disc of radius ``factor x spacing``, ``1 - pi R^2 / A``;
    * a square grid of holes with a margin, hull basis: ``1 - hull area / slab area``
      (hull faces on cell faces, so no centre is ambiguous);
    * single hole with an anisotropic metric (x lags scaled by ``anisotropy_x_scale``):
      the share outside an ellipse with semi-axes ``R / scale`` and ``R``.
    """
    from ..extrapolation import assess_extrapolation

    c = config['m4']
    rows = []
    size = float(c['slab_size_m'])
    slab = _slab(size, size)
    mask = np.ones(slab.n_cells, dtype=bool)
    hole = np.array([[size / 2., size / 2., .5]])
    radius = float(c['single_hole_factor']) * float(c['single_hole_spacing_m'])
    report = assess_extrapolation(slab, hole, mask, basis='distance', nominal_spacing=float(c['single_hole_spacing_m']),
                                  factor=float(c['single_hole_factor']))
    expected = 1. - math.pi * radius ** 2 / size ** 2
    rows.append(dict(case='single hole in a slab', basis='distance', expected=expected,
                     computed=report.proportion_tonnes, difference=report.proportion_tonnes - expected,
                     note=f"disc radius {radius:g} m in a {size:g} m square; cell-centre discretisation"))

    spacing, n_axis, margin = float(c['grid_spacing_m']), int(c['grid_holes_per_axis']), float(c['grid_margin_m'])
    side = 2. * margin + (n_axis - 1) * spacing
    grid_slab = _slab(side, side)
    axis = margin + spacing * np.arange(n_axis)
    gx, gy = np.meshgrid(axis, axis, indexing='ij')
    holes = np.vstack([np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, z)]) for z in (0., 1.)])
    report = assess_extrapolation(grid_slab, holes, np.ones(grid_slab.n_cells, dtype=bool), basis='hull',
                                  nominal_spacing=None, factor=None)
    expected = 1. - ((n_axis - 1) * spacing) ** 2 / side ** 2
    rows.append(dict(case='regular grid with a margin', basis='hull', expected=expected,
                     computed=report.proportion_tonnes, difference=report.proportion_tonnes - expected,
                     note=f"{n_axis}x{n_axis} holes {spacing:g} m apart, margin {margin:g} m"))

    scale = float(c['anisotropy_x_scale'])
    threshold = float(c['anisotropic_factor']) * float(c['anisotropic_spacing_m'])
    metric = lambda lags: np.asarray(lags, dtype=float) * np.array([scale, 1., 1.])
    report = assess_extrapolation(slab, hole, mask, basis='distance', nominal_spacing=float(c['anisotropic_spacing_m']),
                                  factor=float(c['anisotropic_factor']), metric=metric)
    expected = 1. - math.pi * (threshold / scale) * threshold / size ** 2
    rows.append(dict(case='single hole, anisotropic metric', basis='distance (isometrised)', expected=expected,
                     computed=report.proportion_tonnes, difference=report.proportion_tonnes - expected,
                     note=f"ellipse semi-axes {threshold / scale:g} m (x) and {threshold:g} m (y)"))
    return AnalyticalCases(rows)


# ---------------------------------------------------------------------------
# full run and aggregation
# ---------------------------------------------------------------------------

@dataclass
class EvaluationResult:
    config: dict
    replicates: List[dict]
    references: List[dict]
    aggregates: dict
    reports: List[MetricsReport]
    m4: AnalyticalCases
    volatile: dict = field(default_factory=dict)      # timings, versions, workers (not deterministic)

    def to_dict(self) -> Dict[str, Any]:
        return dict(config=self.config, aggregates=jsonable(self.aggregates), m4=self.m4.to_dict(),
                    replicates=[_replicate_summary(r) for r in self.replicates],
                    references=jsonable([{k: v for k, v in r.items() if k != 'seconds'} for r in self.references]),
                    volatile=jsonable(self.volatile))

    def to_evidence(self) -> List[EvidenceItem]:
        """Every ``MetricsReport``'s items (``X-evaluation-metrics``), in report order."""
        return [item for report in self.reports for item in report.to_evidence()]


def deterministic_view(result_dict: dict) -> dict:
    """``EvaluationResult.to_dict()`` without the volatile part (timings, versions, run id)."""
    return {k: v for k, v in result_dict.items() if k != 'volatile'}


def _replicate_summary(replicate: dict) -> dict:
    keep = {k: v for k, v in replicate.items() if not k.endswith('_cells') and k not in ('seconds', 'coverage', 'm2',
                                                                                          'm3', 'm7')}
    if replicate['status'] == 'ok':
        keep['coverage'] = {arm: None if levels is None else
                            {str(level): dict(coverage=v['coverage'].coverage, n=v['coverage'].n,
                                              median_rel_halfwidth=v['median_rel_halfwidth'])
                             for level, v in levels.items()} for arm, levels in replicate['coverage'].items()}
        keep['m2'] = {k: c.rho for k, c in replicate['m2'].correlations.items()}
        keep['m3'] = {name: dict(holds=v['monotonicity'].holds, values=v['monotonicity'].values, counts=v['counts'])
                      for name, v in replicate['m3'].items()}
        keep['m7'] = replicate['m7'].summary_errors
    return jsonable(keep)


def _run_tasks(function, tasks: List[tuple], workers: int, progress) -> List[dict]:
    if workers <= 1:
        results = []
        for task in tasks:
            results.append(function(*task))
            if progress:
                progress(results[-1])
        return results
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    saved = {k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')}
    os.environ.update({k: '1' for k in saved})
    try:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            futures = [pool.submit(function, *task) for task in tasks]
            results = []
            for future in futures:
                results.append(future.result())
                if progress:
                    progress(results[-1])
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    return results


def run_evaluation(config: dict, *, workers: int, progress=None) -> EvaluationResult:
    """Run every (design, truth seed) replicate and aggregate the metrics."""
    started = time.perf_counter()
    seeds = [int(s) for s in config['truth_seeds']]
    references = _run_tasks(truth_reference, [(config, s) for s in seeds], workers, None)
    tasks = [(config, d, s) for d in range(len(config['designs'])) for s in seeds]
    replicates = _run_tasks(run_replicate, tasks, workers, progress)
    m4 = analytical_cases(config)
    aggregates, reports = aggregate(config, replicates, references, m4)
    from ..run_record import RunRecord
    record = RunRecord('resource_reporting synthetic evaluation')
    versions = record.software_versions(list(_PACKAGES)).payload
    volatile = dict(wall_seconds=time.perf_counter() - started, workers=int(workers), versions=jsonable(versions),
                    imported=imported_versions(),
                    replicate_seconds=dict(total=float(sum(r['seconds'] for r in replicates)),
                                           max=float(max((r['seconds'] for r in replicates), default=0.))),
                    design_seconds={design['name']: _mean_sd([r['seconds'] for r in replicates
                                                              if r['design_index'] == index])
                                    for index, design in enumerate(config['designs'])})
    return EvaluationResult(config=config, replicates=replicates, references=references, aggregates=aggregates,
                            reports=reports, m4=m4, volatile=volatile)


def imported_versions() -> Dict[str, dict]:
    """``__version__``, source directory and git commit of the modules actually imported.

    ``RunRecord.software_versions`` reads installed package metadata, which can differ from
    the code in use with editable installs, so the evaluation records both.
    """
    import importlib
    import subprocess

    out = {}
    for name in _PACKAGES:
        try:
            module = importlib.import_module(name)
        except ImportError:
            out[name] = dict(version=None, path=None, git=None)
            continue
        path = Path(getattr(module, '__file__', '') or '').resolve().parent
        git = None
        try:
            sha = subprocess.run(['git', '-C', str(path), 'rev-parse', '--short', 'HEAD'], capture_output=True,
                                 text=True, timeout=10)
            if sha.returncode == 0:
                dirty = subprocess.run(['git', '-C', str(path), 'status', '--porcelain', '--untracked-files=no', '.'],
                                       capture_output=True, text=True, timeout=10)
                git = sha.stdout.strip() + ('+dirty' if dirty.stdout.strip() else '')
        except (OSError, subprocess.SubprocessError):
            pass
        out[name] = dict(version=str(getattr(module, '__version__', None)), path=str(path), git=git)
    return out


def _mean_sd(values) -> dict:
    values = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if not values.size:
        return dict(mean=math.nan, sd=math.nan, n=0)
    return dict(mean=float(values.mean()), sd=float(values.std(ddof=1)) if values.size > 1 else math.nan,
                n=int(values.size))


def aggregate(config: dict, replicates: List[dict], references: List[dict], m4: AnalyticalCases):
    """Pool replicates per design; returns ``(aggregates, MetricsReports)``."""
    confidence = float(config['coverage_confidence'])
    levels = [float(v) for v in config['levels']]
    reference_by_seed = {r['truth_seed']: r for r in references if r['status'] == 'ok'}
    aggregates: Dict[str, Any] = dict(designs={}, failures=[], references=dict(
        n_ok=len(reference_by_seed), failed=[dict(seed=r['truth_seed'], error=r['error'])
                                             for r in references if r['status'] != 'ok']))
    reports = []
    pooled_all = dict(m2=dict(abs_error=[], indicators={}), m5=dict(probability=[], outcome=[]))
    for d_index, design in enumerate(config['designs']):
        reps = [r for r in replicates if r['design_index'] == d_index]
        ok = [r for r in reps if r['status'] == 'ok']
        failed = [r for r in reps if r['status'] != 'ok']
        aggregates['failures'] += [dict(design=design['name'], seed=r['truth_seed'], error=r['error']) for r in failed]
        title = f"Design {design['name']} ({design['pattern']}), {len(ok)} of {len(reps)} truth seeds"
        report = MetricsReport(title=title, metadata=dict(design=design, seeds_ok=[r['truth_seed'] for r in ok],
                                                          seeds_failed=[r['truth_seed'] for r in failed]))
        agg: Dict[str, Any] = dict(n_requested=len(reps), n_ok=len(ok), n_failed=len(failed),
                                   drilling=_mean_sd([r['drilling']['n_holes_in_unit'] for r in ok]),
                                   samples=_mean_sd([r['drilling']['n_samples_in_unit'] for r in ok]),
                                   cells_true=_mean_sd([r['geology']['cells_true'] for r in ok]),
                                   sample_cell_share=_mean_sd([r['drilling']['n_samples_in_unit']
                                                               / r['geology']['cells_true'] for r in ok
                                                               if r['geology']['cells_true']]))
        # M1
        m1 = {}
        for arm in ARMS:
            m1[arm] = {}
            for level in levels:
                results = [r['coverage'][arm][level]['coverage'] for r in ok if r['coverage'].get(arm)]
                widths = [r['coverage'][arm][level]['median_rel_halfwidth'] for r in ok if r['coverage'].get(arm)]
                if not results:
                    m1[arm][str(level)] = None
                    continue
                pooled = pool_coverage(results, confidence=confidence)
                report.add(f"M1 {arm} @ {level:g}", pooled)
                m1[arm][str(level)] = dict(pooled.to_dict(), median_rel_halfwidth=_mean_sd(widths))
        agg['m1'] = m1
        fits = [r['estimator']['variogram_fit'] for r in ok]
        fitted = [f for f in fits if f['status'] == 'ok']
        agg['variogram_fit'] = dict(n_ok=len(fitted), n_failed=len(fits) - len(fitted),
                                    range_m=_mean_sd([f['range_m'] for f in fitted]),
                                    nugget=_mean_sd([f['nugget'] for f in fitted]),
                                    at_grid_edge=int(sum(bool(f.get('at_grid_edge')) for f in fitted)))
        # M2
        m2 = {}
        if ok:
            keys = list(ok[0]['m2'].correlations)
            abs_error = np.concatenate([r['m2_cells']['abs_error'] for r in ok])
            pooled_all['m2']['abs_error'].append(abs_error)
            for key in keys:
                values = np.concatenate([r['m2_cells']['indicators'][key] for r in ok])
                pooled_all['m2']['indicators'].setdefault(key, []).append(values)
                pooled_rho = spearman_rank(values, abs_error, x_name=key, y_name='absolute error')
                m2[key] = dict(per_replicate=_mean_sd([r['m2'].correlations[key].rho for r in ok]),
                               pooled=pooled_rho.rho, pooled_n=pooled_rho.n)
        agg['m2'] = m2
        # M3
        m3 = {}
        for criteria in config['criteria_sets']:
            name = criteria['name']
            if not ok:
                break
            cells = [r['m3_cells'] for r in ok]
            pooled = error_by_category(
                np.concatenate([c['category'][name] for c in cells]).astype(np.int64),
                tonnes_estimate=np.concatenate([c['tonnes_estimate'] for c in cells]),
                tonnes_true=np.concatenate([c['tonnes_true'] for c in cells]),
                grade_estimate=np.concatenate([c['grade_estimate'] for c in cells]),
                grade_true=np.concatenate([c['grade_true'] for c in cells]), variable=config['truth'].get('grade_name'))
            monotone = pooled.monotonicity('grade_mae_rel', strict=False, absolute=False)
            report.add(f"M3 {name} (pooled)", pooled)
            report.add(f"M3 {name} grade_mae_rel monotonicity (pooled)", monotone)
            holds = [r['m3'][name]['monotonicity'].holds for r in ok]
            m3[name] = dict(pooled_rows={k: v for k, v in pooled.rows.items()}, pooled_holds=monotone.holds,
                            pooled_compared=monotone.compared, replicates_holding=int(sum(h is True for h in holds)),
                            replicates_failing=int(sum(h is False for h in holds)),
                            replicates_untestable=int(sum(h is None for h in holds)),
                            label=criteria['label'])
        agg['m3'] = m3
        # M5
        if ok:
            probability = np.concatenate([r['m5_cells']['probability'] for r in ok])
            outcome = np.concatenate([r['m5_cells']['outcome'] for r in ok])
            pooled_all['m5']['probability'].append(probability)
            pooled_all['m5']['outcome'].append(outcome)
            reliability = probability_reliability(probability, outcome, bins=int(config['m5']['bins']),
                                                  confidence=float(config['m5']['confidence']))
            report.add('M5 domain probability reliability (pooled)', reliability)
            agg['m5'] = dict(brier_ensemble=_mean_sd([r['m5']['brier_ensemble'] for r in ok]),
                             brier_deterministic=_mean_sd([r['m5']['brier_deterministic'] for r in ok]),
                             cells_uncertain=_mean_sd([r['m5']['cells_uncertain'] for r in ok]),
                             pooled=dict(brier=reliability.brier, reliability=reliability.reliability,
                                         resolution=reliability.resolution, skill=reliability.skill,
                                         n=reliability.n))
        # M6
        m6 = {}
        for r in ok:
            ref = reference_by_seed.get(r['truth_seed'])
            if ref is None:
                continue
            refs = {'truth stair step': ref['volume_stair_step'], 'input formula': ref['volume_input_formula']}
            if 'volume_mesh' in ref:
                refs['truth mesh'] = ref['volume_mesh']
            candidates = {'estimate stair step': r['m6']['volume_estimate']}
            if r['m6']['supersample'] is not None:
                candidates[f"estimate supersampled x{r['m6']['supersample']}"] = r['m6']['volume_supersampled']
            if 'volume_estimate_mesh' in r['m6']:
                candidates['estimate mesh'] = r['m6']['volume_estimate_mesh']
            for name, value in candidates.items():
                comparison = tonnage_error(value, refs, quantity='volume', unit='m3')
                for ref_name, rel in comparison.rel_error.items():
                    m6.setdefault(f"{name} vs {ref_name}", []).append(rel)
            tonnes = tonnage_error(r['m6']['tonnes_estimate'], {'truth': r['m6']['tonnes_true']}, quantity='tonnes',
                                   unit='t')
            m6.setdefault('tonnes estimate vs truth', []).append(tonnes.rel_error['truth'])
            if 'volume_mesh' in ref:
                mesh_vs_stair = tonnage_error(ref['volume_stair_step'], {'truth mesh': ref['volume_mesh']},
                                              quantity='volume', unit='m3')
                m6.setdefault('truth stair step vs truth mesh', []).append(mesh_vs_stair.rel_error['truth mesh'])
        agg['m6'] = {k: _mean_sd(v) for k, v in m6.items()}
        agg['m6_supersample_errors'] = sorted({r['m6']['supersample_error'] for r in ok
                                               if r['m6']['supersample_error'] not in (None, 'not requested')})
        agg['m6_supersample_failed'] = int(sum(r['m6']['supersample_error'] not in (None, 'not requested') for r in ok))
        # M7
        m7 = {}
        for r in ok:
            for curve, stats in r['m7'].summary_errors.items():
                for q, v in stats.items():
                    m7.setdefault(curve, {}).setdefault(q, []).append(v)
                for q in ('tonnes', 'metal'):
                    m7.setdefault(curve, {}).setdefault(f"{q}_rel_error_by_cutoff", []).append(
                        r['m7'].curves[curve][f"{q}_rel_error"])
        agg['m7'] = {}
        for curve, stats in m7.items():
            entry = {}
            for q, v in stats.items():
                if q.endswith('_by_cutoff'):
                    stacked = np.vstack(v)
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore', RuntimeWarning)
                        entry[q] = np.nanmean(stacked, axis=0).tolist()
                else:
                    entry[q] = _mean_sd(v)
            agg['m7'][curve] = entry
        aggregates['designs'][design['name']] = agg
        reports.append(report)

    # pooled over every design
    overall = {}
    if pooled_all['m2']['abs_error']:
        abs_error = np.concatenate(pooled_all['m2']['abs_error'])
        for key, chunks in pooled_all['m2']['indicators'].items():
            values = np.concatenate(chunks)
            if values.size == abs_error.size:
                overall[key] = spearman_rank(values, abs_error, x_name=key, y_name='absolute error').rho
    aggregates['m2_all_designs'] = overall
    if pooled_all['m5']['probability']:
        reliability = probability_reliability(np.concatenate(pooled_all['m5']['probability']),
                                              np.concatenate(pooled_all['m5']['outcome']),
                                              bins=int(config['m5']['bins']), confidence=float(config['m5']['confidence']))
        aggregates['m5_all_designs'] = reliability.to_dict()
        aggregates['m5_all_designs_markdown'] = reliability.to_markdown()
    m4_report = MetricsReport(title='M4 clause 6.7 analytical cases')
    m4_report.add('M4 analytical cases', m4)
    reports.append(m4_report)
    aggregates['sanity_gate'] = sanity_gate(config, aggregates)
    return aggregates, reports


def sanity_gate(config: dict, aggregates: dict) -> dict:
    """Broad sanity check of the configured arm/level (the test gate; see ``sanity_gate`` in the config)."""
    gate = config['sanity_gate']
    lo, hi = (float(v) for v in gate['band'])
    rows = []
    for name, agg in aggregates['designs'].items():
        entry = (agg['m1'].get(gate['arm']) or {}).get(str(float(gate['level'])))
        if entry is None:
            rows.append(dict(design=name, mean=math.nan, n_replicates=0, enough=False, inside=None))
            continue
        enough = entry['n_replicates'] >= int(gate['min_replicates'])
        mean = entry['replicate_mean']
        rows.append(dict(design=name, mean=mean, n_replicates=entry['n_replicates'], enough=enough,
                         inside=bool(lo <= mean <= hi) if enough else None))
    return dict(arm=gate['arm'], level=float(gate['level']), band=[lo, hi], min_replicates=int(gate['min_replicates']),
                rows=rows)
