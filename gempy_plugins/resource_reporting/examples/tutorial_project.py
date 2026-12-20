"""The synthetic copper project shared by the resource-estimation tutorials.

Sphinx-gallery tutorials cannot share variables, so each tutorial in the GemPy docs
series rebuilds the steps before its own with ``copper_project(upto=<stage>)`` and
then performs its own step in the open. The code below is the same code those
tutorials show, step by step; read the tutorial of a stage to see why each step is
done.

The project is synthetic: a faulted two-layer deposit from
``evaluation.make_synthetic_truth`` with a lognormal Cu grade in the ``lower`` unit,
drilled by a regular campaign and a cluster of infill holes. ``CHOICES`` lists every
modelling choice and threshold the tutorials use. They are CP-defined for this
synthetic example (or an industry convention, used for illustration only, where
marked) and are not recommendations. Not a compliance tool.

Stages, in order (each includes the ones before it). The tutorials do not follow this
order exactly: each calls the stages it needs and then shows its own step in full.

=================  ==========================================================
stage              adds to the project
=================  ==========================================================
``tables``         truth, campaigns, collar/survey/assay/lithology tables,
                   the CP's GemPy model and the mineralised domains
``samples``        desurveyed drillhole samples
``composites``     composites at domain contacts and the capped grade
``block_model``    block model with density, composites assigned to domains,
                   declustering weights per domain
``estimate``       geological-coordinate engines per domain, the estimate
                   and its kriging variance on the block model
``realizations``   normal-score transforms and conditional realizations
``ensemble``       perturbed geological ensemble
``indicators``     confidence indicators per domain (merged) and the nominal
                   spacing of the regular campaign
``classification`` CP criteria and the classification with its override
``extraction``     block values, constraining shell, cut-off and contiguity
=================  ==========================================================

The nugget is a share of the total variance (``nugget_fraction``): the structured
covariance carries the rest, so the model variance equals the sample variance.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np

__all__ = ['CHOICES', 'STAGES', 'WEST', 'EAST', 'SECTION', 'SAMPLE_WINDOW_M', 'FAULT_BLOCK_BOUNDARY_X_M',
           'DOMAIN_COLORS', 'CopperProject', 'copper_project', 'merge_campaigns']

STAGES = ('tables', 'samples', 'composites', 'block_model', 'estimate', 'realizations', 'ensemble', 'indicators',
          'classification', 'extraction')

#: Every choice the tutorials make, in one place. CP-defined for this synthetic example
#: unless marked as an industry convention; none is a recommendation.
CHOICES: Dict[str, Any] = dict(
    # the synthetic world (unknown to the CP) and its drilling
    resolution=(25, 10, 25),                  # 4 m cells over 100 x 40 x 100 m
    truth=dict(seed=5, range_m=45., log_mean=-0.2, log_std=0.7, density_mean=2.75, density_std=0.07,
               density_correlation=0.5, anisotropy=(1., 0.5)),
    regular_spacing_m=20., infill_holes=6, infill_radius_m=12., sample_length_m=2.5, hole_azimuth=90.,
    hole_dip=-70., collar_jitter_m=2., assay_noise=0.15, drilling_seeds=(11, 12),
    # data handling
    composite_length_m=5.0, composite_min_fraction=0.5,
    cap_candidates_pct=(1.9, 2.1, 2.3), cap_pct=2.1,
    decluster_cell_m=(20.0, 20.0, 10.0),      # one grid origin (weights are origin-sensitive with ~50 composites)
    decluster_curve_m=(4., 6., 8., 10., 15., 20., 25., 30., 40., 50., 60.),   # horizontal sizes, shape (1, 1, 0.5)
    # estimation
    anisotropy_ratio=2.0, length_scale_m=9.0,
    nugget_fraction=0.3,                      # nugget share of the total variance (the rest is structured)
    unknown_mean_factor=10.0,                 # prior variance of the local mean, in units of the total variance
   
    n_frequencies=1024, n_realizations=64, embedding=dict(stencil_radius=2, landmarks=32, dimensions=3),
    basis_seed=101, master_seed=2026, geology_seed=7,
    # geological uncertainty
    contact_sigma_z_m=2.0, n_geological_realizations=12,
    # indicators, panels and classification
    nth_hole=3, spacing_n_holes=4, panel_reblock=(3, 3, 3),
    panel_level=0.9,                          # an industry convention, used for illustration only
    measured=dict(kriging_efficiency=0.8, dist_nth_hole_m=15.0, domain_probability=0.9),
    indicated=dict(kriging_efficiency=0.5, dist_nth_hole_m=30.0, domain_probability=0.75),
    inferred_dist_m=40.0, smoothing_passes=1, smoothing_connectivity=6, min_patch_m3=1000.0,
    # economic-extraction test (illustrative numbers, not market data)
    cutoff_pct=0.4, previous_cutoff_pct=0.5,
    gt_cutoffs_pct=tuple(round(0.1 * k, 1) for k in range(21)),   # grade-tonnage curve points, 0 to 2 %
    economics=dict(price=7000.0, recovery=0.85, mining_cost=6.0, processing_cost=20.0, selling_cost=600.0,
                   revenue_factor=1.0, slope_deg=40.0),
    min_contiguous_m3=1000.0, contiguity_connectivity='face',
    # clause 6.7 and presentation
    extrapolation_factor=1.0,
    statement_sf=3, inferred_sf=2,            # an industry convention, used for illustration only
)

WEST, EAST = 'lower unit, west block', 'lower unit, east block'

#: Section drawn by the tutorials' figures: the centre of the cell layer 20-24 m in y.
SECTION = ('y', 22.)
#: Samples within this distance (m) of the section are drawn on it.
SAMPLE_WINDOW_M = 6.
#: The GemPy fault is the plane x = 50 m, but the cell column centred on it (x = 48-52 m)
#: belongs to the west block, so the fault blocks of the block model, of the sample
#: domains, of the logged crossings and of the truth meet at x = 52 m (a 4 m cell face).
FAULT_BLOCK_BOUNDARY_X_M = 52.
#: One colour per mineralised domain, used by every figure of the series.
DOMAIN_COLORS = {WEST: '#257de0', EAST: '#f47230'}


@dataclass
class CopperProject:
    """State of the synthetic copper project after ``stage``; fields of later stages stay ``None``."""
    stage: str
    choices: Dict[str, Any]
    # tables
    truth: Any = None
    campaigns: Dict[str, Any] = field(default_factory=dict)
    tables: Optional[Dict[str, Dict[str, np.ndarray]]] = None
    lithology: Optional[Dict[str, np.ndarray]] = None
    geo_model: Any = None
    units: Optional[list] = None
    lower: Optional[int] = None
    domains: Optional[Dict[str, tuple]] = None
    # samples, composites
    samples: Any = None
    composites: Any = None
    compositing_report: Any = None
    capping_report: Any = None
    # block model
    block_model: Any = None
    density_by_unit: Optional[Dict[int, float]] = None
    data: Any = None
    by_domain: Optional[Dict[str, Any]] = None
    # estimate and realizations
    engines: Optional[Dict[str, Dict[str, Any]]] = None
    estimators: Optional[Dict[str, Any]] = None
    seeds: Any = None
    realizations: Any = None
    # geology, indicators, classification, extraction
    ensemble: Any = None
    indicator_reports: Optional[list] = None
    indicators: Optional[Dict[str, np.ndarray]] = None
    spacing: Any = None
    criteria: Any = None
    classification: Any = None
    economics: Any = None
    block_values: Any = None
    shell: Any = None
    cutoff: Any = None
    extraction: Any = None

    @property
    def lower_group(self) -> tuple:
        """Both mineralised domains, as a domain group."""
        return tuple(self.domains.values())

    @property
    def lower_samples(self):
        """Capped composites of the mineralised unit, both fault blocks."""
        return self.data.for_domain(self.lower_group)

    def __repr__(self) -> str:
        done = STAGES[:STAGES.index(self.stage) + 1]
        return f"CopperProject(stage={self.stage!r}, stages done: {', '.join(done)})"


def merge_campaigns(campaigns):
    """Concatenate the collar, survey, assay and lithology tables of several campaigns, prefixing hole ids."""
    merged = {}
    for prefix, campaign in campaigns:
        for name in ('collar', 'survey', 'assay', 'lithology'):
            table = {key: np.asarray(values) for key, values in campaign.tables[name].items()}
            table['hole_id'] = np.char.add(prefix, table['hole_id'].astype(str))
            merged.setdefault(name, []).append(table)
    return {name: {key: np.concatenate([t[key] for t in tables]) for key in tables[0]}
            for name, tables in merged.items()}


def copper_project(upto: str) -> CopperProject:
    """Rebuild the synthetic copper project up to and including the stage ``upto`` (see ``STAGES``)."""
    if upto not in STAGES:
        raise ValueError(f"upto must be one of {STAGES}, got {upto!r}")
    last = STAGES.index(upto)
    c = CHOICES
    p = CopperProject(stage=upto, choices=c)
    steps = (_tables, _samples, _composites, _block_model, _estimate, _realizations, _ensemble, _indicators,
             _classification, _extraction)
    for step in steps[:last + 1]:
        step(p, c)
    return p


# ---------------------------------------------------------------------------
# stages
# ---------------------------------------------------------------------------

def _tables(p: CopperProject, c) -> None:
    from ..evaluation import drill_clustered, drill_regular, make_synthetic_truth
    t = c['truth']
    p.truth = make_synthetic_truth(
        'faulted', c['resolution'], seed=t['seed'], range_m=t['range_m'], log_mean=t['log_mean'],
        log_std=t['log_std'], density_mean=t['density_mean'], density_std=t['density_std'],
        density_correlation=t['density_correlation'], mineralised_unit='lower', grade_unit='%',
        density_basis='dry', grade_name='cu', anisotropy=t['anisotropy'],
        model_kwargs=dict(compute_gradients=True))
    regular = drill_regular(p.truth, c['regular_spacing_m'], sample_length=c['sample_length_m'],
                            seed=c['drilling_seeds'][0], azimuth=c['hole_azimuth'], dip=c['hole_dip'],
                            jitter=c['collar_jitter_m'], assay_noise=c['assay_noise'])
    infill = drill_clustered(p.truth, c['infill_holes'], n_clusters=1, cluster_radius=c['infill_radius_m'],
                             sample_length=c['sample_length_m'], seed=c['drilling_seeds'][1],
                             azimuth=c['hole_azimuth'], dip=c['hole_dip'], assay_noise=c['assay_noise'])
    p.campaigns = {'A-': regular, 'B-': infill}
    p.tables = merge_campaigns(list(p.campaigns.items()))
    p.lithology = p.tables['lithology']      # hole_id, from, to, lith, fault_block of every logged run
    p.geo_model = p.truth.geo_model
    p.units = list(p.geo_model.structural_frame.elements_names)
    p.lower = p.units.index('lower') + 1
    p.domains = {WEST: (p.lower, 0), EAST: (p.lower, 1)}


def _samples(p: CopperProject, c) -> None:
    from gempy_plugins.property_estimation.drillholes import DrillholeSamples
    p.samples = DrillholeSamples.from_tables(p.tables['collar'], p.tables['survey'], p.tables['assay'],
                                             domain_column='lith')


def _composites(p: CopperProject, c) -> None:
    from gempy_plugins.property_estimation.capping import cap
    from gempy_plugins.property_estimation.compositing import composite
    p.composites, p.compositing_report = composite(p.samples, c['composite_length_m'],
                                                   min_fraction=c['composite_min_fraction'],
                                                   break_on_domain=True, weight_by='length')
    logged = p.composites.logged_domain.astype(int)
    cu_lower = np.where(logged == p.lower, p.composites.variables['cu'], np.nan)
    p.composites.variables['cu_cap'], p.capping_report = cap(cu_lower, c['cap_pct'])


def _block_model(p: CopperProject, c) -> None:
    from gempy_plugins.property_estimation.block_model import BlockModel
    from gempy_plugins.property_estimation.declustering import cell_declustering_weights
    p.block_model = BlockModel.from_geo_model(p.geo_model)
    logged = p.composites.logged_domain.astype(int)
    p.density_by_unit = {int(lith): float(np.nanmean(p.composites.variables['density'][logged == lith]))
                         for lith in np.unique(p.block_model.lith)}
    p.block_model.set_density({key: p.density_by_unit[key[0]] for key in p.block_model.volume_fraction},
                              basis='dry')
    p.data = p.composites.to_conditioning_data('cu_cap')
    raw = p.geo_model.solutions.raw_arrays
    p.data.assign_domains(p.geo_model, raw.lith_block, raw.fault_block)
    p.by_domain = {}
    for label, key in p.domains.items():
        subset = p.data.for_domain(key)
        subset.weights = cell_declustering_weights(subset.xyz, c['decluster_cell_m'])
        p.by_domain[label] = subset


def _estimate(p: CopperProject, c) -> None:
    from scipy.spatial import cKDTree

    from gempy_plugins.property_estimation.block_model import scatter_active_nodes
    from gempy_plugins.property_estimation.declustering import declustered_mean
    from gempy_plugins.property_estimation.gaussian_fields import GaussianCovariance, GaussianFieldSimulator
    from gempy_plugins.property_estimation.geological_coordinates import (
        AnisotropicGraph, GeologicalEmbedding, GeologicalMetricField)
    bm = p.block_model
    cell_tree = cKDTree(bm.cell_centers)
    p.engines, p.estimators = {}, {}
    posterior = {name: np.full(bm.n_cells, np.nan) for name in ('mean', 'variance')}
    for label, key in p.domains.items():
        subset = p.by_domain[label]
        metric = GeologicalMetricField.from_gempy(p.geo_model, 'lower', fault_block=key[1],
                                                  anisotropy_ratio=c['anisotropy_ratio'])
        graph = AnisotropicGraph.from_metric(metric, stencil_radius=c['embedding']['stencil_radius'])
        embedding = GeologicalEmbedding.from_graph(graph, landmarks=c['embedding']['landmarks'],
                                                   dimensions=c['embedding']['dimensions'])
        cells = cell_tree.query(subset.xyz)[1]
        position = np.minimum(np.searchsorted(embedding.node_indices, cells), len(embedding.node_indices) - 1)
        if not (embedding.node_indices[position] == cells).all():
            raise ValueError(f"{label}: composites fall outside the embedded unit")
        values, weights = subset.values, subset.weights
        mean = declustered_mean(values, weights)
        sill = float(np.cov(values, aweights=weights))
        # the sample variance is the total sill: a structured part plus the nugget, not the nugget on top of it
        structured = (1. - c['nugget_fraction']) * sill
        simulator = GaussianFieldSimulator(embedding, GaussianCovariance(c['length_scale_m'], structured),
                                           dtype='float64', n_frequencies=c['n_frequencies'],
                                           basis_seed=c['basis_seed'])
        estimator = simulator.condition(position, values, mean=mean, noise_variance=c['nugget_fraction'] * sill,
                                        unknown_mean_variance=c['unknown_mean_factor'] * sill)
        moments = estimator.moments()
        for name, array in (('mean', moments.mean), ('variance', moments.variance)):
            cell_values = scatter_active_nodes(array.numpy(), embedding.node_indices, bm.n_cells)
            posterior[name] = np.where(np.isfinite(posterior[name]), posterior[name], cell_values)
        p.engines[label] = dict(simulator=simulator, embedding=embedding, graph=graph, metric=metric, nodes=position,
                                mean=mean, sill=sill, cell_tree=cell_tree)
        p.estimators[label] = estimator
    bm.add_field('cu', posterior['mean'], unit='%')
    bm.add_field('cu_kriging_variance', posterior['variance'], unit='%^2')


def _realizations(p: CopperProject, c) -> None:
    from gempy_plugins.property_estimation.gaussian_fields import GaussianCovariance, GaussianFieldSimulator
    from gempy_plugins.property_estimation.realizations import PropertyRealizations, spawn_unit_seeds
    from gempy_plugins.property_estimation.transforms import NormalScoreTransform
    p.seeds = spawn_unit_seeds(c['master_seed'], len(p.domains))
    parts = []
    for (label, key), seed in zip(p.domains.items(), p.seeds):
        subset, engine = p.by_domain[label], p.engines[label]
        transform = NormalScoreTransform.fit(subset.values, subset.weights)
        # normal scores have unit variance: structured part 1 - nugget, nugget as noise. The realizations are of
        # the structured field at cell centres; they do not add the nugget back.
        unit_sill = GaussianFieldSimulator(engine['embedding'],
                                           GaussianCovariance(c['length_scale_m'], 1. - c['nugget_fraction']),
                                           dtype='float64', n_frequencies=c['n_frequencies'],
                                           basis_seed=c['basis_seed'])
        latent = unit_sill.condition(engine['nodes'], transform.forward(subset.values), mean=0.,
                                     noise_variance=c['nugget_fraction'])
        engine['transform'] = transform
        draws = latent.simulate(realizations=c['n_realizations'], seed=seed)
        parts.append(PropertyRealizations.from_conditional_gaussian(draws, n_cells=p.block_model.n_cells,
                                                                    transform=transform, name='cu'))
    p.realizations = PropertyRealizations.combine(parts, name='cu')


def _ensemble(p: CopperProject, c) -> None:
    from ..geological_uncertainty import run_perturbed_ensemble, surface_point_jitter
    p.ensemble = run_perturbed_ensemble(p.geo_model,
                                        surface_point_jitter((0., 0., c['contact_sigma_z_m']),
                                                             elements=['upper', 'lower']),
                                        c['n_geological_realizations'], seed=c['geology_seed'],
                                        sample_domains='reassign')


def _indicators(p: CopperProject, c) -> None:
    from ..indicators import LocalSpacingOptions, compute_indicators
    from ..panels import PanelScheme
    from ..spacing import hole_reference_points, nominal_spacing
    p.indicator_reports, merged = [], {}
    for label, key in p.domains.items():
        report = compute_indicators(p.block_model, p.by_domain[label], engine=p.estimators[label],
                                    realizations=p.realizations, domain_ensemble=p.ensemble,
                                    panel=PanelScheme(reblock=c['panel_reblock']), domain=key, nth_hole=c['nth_hole'],
                                    spacing=LocalSpacingOptions(n_holes=c['spacing_n_holes'], plane='xy', point='top'))
        p.indicator_reports.append(report)
        for name, values in report.items():
            merged[name] = values if name not in merged else np.where(np.isfinite(merged[name]), merged[name], values)
    p.indicators = merged
    samples = p.lower_samples
    regular = np.char.startswith(samples.hole_id.astype(str), 'A-')
    _, tops = hole_reference_points(samples, point='top', mask=regular)
    p.spacing = nominal_spacing(tops, method='nearest_neighbour_median', plane='xy')


def _classification(p: CopperProject, c) -> None:
    from ..classification import ClassificationCriteria, MajorityFilter, MinContiguousVolume, Rule, Smoothing, \
        assign_categories
    from ..contracts import Category
    m, i = c['measured'], c['indicated']
    p.criteria = ClassificationCriteria(
        rules={
            Category.MEASURED: [Rule('kriging_efficiency', '>=', m['kriging_efficiency']),
                                Rule('dist_nth_hole', '<=', m['dist_nth_hole_m']),
                                Rule('domain_probability', '>=', m['domain_probability'])],
            Category.INDICATED: [Rule('kriging_efficiency', '>=', i['kriging_efficiency']),
                                 Rule('dist_nth_hole', '<=', i['dist_nth_hole_m']),
                                 Rule('domain_probability', '>=', i['domain_probability'])],
            Category.INFERRED: [Rule('dist_nearest', '<=', c['inferred_dist_m'])],
        },
        rationale=('Synthetic example. Measured needs three holes within about one pattern spacing of the infill, a '
                   'high kriging efficiency and a stable domain; Indicated the same at the regular 20 m pattern; '
                   'Inferred any material within two pattern spacings of a sample.'),
        convention_label=None,
        smoothing=Smoothing((MajorityFilter(connectivity=c['smoothing_connectivity'], passes=c['smoothing_passes'],
                                            include_unclassified=False),
                             MinContiguousVolume(min_volume_m3=c['min_patch_m3'],
                                                 connectivity=c['smoothing_connectivity'],
                                                 categories=(Category.MEASURED, Category.INDICATED),
                                                 action='downgrade'))),
        fallback=Category.UNCLASSIFIED)
    proposal = assign_categories(p.indicators, p.criteria, block_model=p.block_model)
    east = (proposal.category == Category.MEASURED.code) & (p.block_model.volume_fraction[p.domains[EAST]] > 0)
    override = (east, Category.INDICATED, 'CP judgement for this synthetic example: hole-out cross-validation of the '
                'east block is weak, so its grades are not known well enough for Measured')
    p.classification = assign_categories(p.indicators, p.criteria, block_model=p.block_model, overrides=[override])


def _extraction(p: CopperProject, c) -> None:
    from .. import rpeee
    from ..rpeee import CutoffRule, apply_cutoff, combine, min_contiguous_volume
    bm = p.block_model
    p.economics = rpeee.EconomicParameters(**c['economics'], basis='synthetic USD; price per t Cu; costs per t rock; '
                                                                   'CP-defined for this synthetic example')
    p.block_values = rpeee.block_value(bm, 'cu', p.economics, density=None, grade_factor=0.01)
    p.shell = rpeee.compute_pit_shell(bm, p.block_values, slopes=p.economics.slope_deg)
    p.cutoff = apply_cutoff(bm, CutoffRule('cu', '>=', c['cutoff_pct'], basis='in situ Cu %, CP-defined for this '
                                           'synthetic example', unit='%'))
    test = combine(p.cutoff, p.shell)
    p.extraction = combine(test, min_contiguous_volume(test, bm, volume_m3=c['min_contiguous_m3'],
                                                       connectivity=c['contiguity_connectivity']))
