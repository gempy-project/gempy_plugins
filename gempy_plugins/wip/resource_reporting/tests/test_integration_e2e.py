"""End-to-end pipeline and cross-module seams (owner F5). Offline and deterministic.

A small synthetic deposit (the 'dipping' model at 20 x 8 x 20 cells, grade in the
'lower' unit) is drilled on a regular pattern; three eastern holes are dropped so the
east is sparsely drilled. The pipeline then runs from the drill tables to the formatted
statement and the run record:

    tables -> DrillholeSamples.from_tables -> composite -> ConditioningData
    -> run_kriging (GSTools ordinary kriging) -> BlockModel (waste domains kept)
    -> compute_indicators -> assign_categories
    -> apply_cutoff + compute_pit_shell -> combine -> build_statement -> format_statement
    -> assess_extrapolation (Inferred after the economic-extraction test)
    -> conditional simulation -> panel_intervals -> figures -> RunRecord

Every threshold below is chosen in this file and labelled "CP-defined for this
synthetic example"; the package ships none. The key numbers (tonnes, grades and content
per category; extrapolated proportions) are approval-tested with the C12 helper; the
run id, timestamps and software versions are never approved.
"""
import copy
import json
import math
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

matplotlib = pytest.importorskip('matplotlib')    # the figures need the viz extra
matplotlib.use('Agg')

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.text import Text  # noqa: E402

from gempy_plugins.property_estimation.block_model import BlockModel  # noqa: E402
from gempy_plugins.property_estimation.compositing import composite  # noqa: E402
from gempy_plugins.property_estimation.domains import compute_domains  # noqa: E402
from gempy_plugins.property_estimation.drillholes import DrillholeSamples  # noqa: E402
from gempy_plugins.property_estimation.realizations import PropertyRealizations  # noqa: E402
from gempy_plugins.property_estimation.tonnage import cell_tonnes  # noqa: E402
from gempy_plugins.property_estimation.transforms import NormalScoreTransform  # noqa: E402
from gempy_plugins.wip.resource_reporting import (  # noqa: E402
    Category, ClassificationCriteria, CutoffRule, PanelScheme, Rule, apply_cutoff, assess_extrapolation,
    assign_categories, build_statement, combine, compute_indicators, figure_evidence, panel_intervals,
    plot_categories_section, plot_extrapolation, plot_panel_intervals, rpeee,
)
from gempy_plugins.wip.resource_reporting.contracts import CATEGORY_ORDER, EvidenceItem  # noqa: E402
from gempy_plugins.wip.resource_reporting.evaluation import drill_regular, make_synthetic_truth  # noqa: E402
from gempy_plugins.wip.resource_reporting.plotting import CAPTION_GID  # noqa: E402
from gempy_plugins.wip.resource_reporting.run_record import RunRecord  # noqa: E402
from gempy_plugins.wip.resource_reporting.standards.perc_2021 import evidence_index, format_statement  # noqa: E402

from .test_audits import wording_violations  # noqa: E402
from .verify_helper import verify_array  # noqa: E402

M, I, INF, U = (Category.MEASURED, Category.INDICATED, Category.INFERRED, Category.UNCLASSIFIED)
RESOURCE_CATEGORIES = (M, I, INF)

# --- inputs of the synthetic example ------------------------------------------------
TRUTH_SEED, DRILL_SEED, SIM_SEEDS = 11, 5, tuple(range(101, 117))
DRILL_SPACING_M = 20.
KEPT_HOLES = ('DH001', 'DH002', 'DH003', 'DH004', 'DH005', 'DH006', 'DH007')   # sparse east: DH008-DH010 dropped
# --- thresholds: every one is CP-defined for this synthetic example -----------------
COMPOSITE_LENGTH_M = 5.          # CP-defined for this synthetic example
COMPOSITE_MIN_FRACTION = .5      # CP-defined for this synthetic example
NEIGHBOURS = 12                  # CP-defined for this synthetic example (kriging search)
NTH_HOLE = 3                     # CP-defined for this synthetic example
MEASURED_MAX_DIST_NTH_HOLE_M = 16.    # CP-defined for this synthetic example
INDICATED_MAX_DIST_NTH_HOLE_M = 30.   # CP-defined for this synthetic example
INFERRED_MAX_DIST_NEAREST_M = 35.     # CP-defined for this synthetic example
CUTOFF_PCT = .7                  # CP-defined for this synthetic example
SLOPE_DEG = 75.                  # CP-defined for this synthetic example
MINING_COST = 17.                # CP-defined for this synthetic example (synthetic currency per tonne)
NOMINAL_SPACING_M = 20.          # CP-defined for this synthetic example (the drill pattern spacing)
EXTRAPOLATION_FACTOR = 1.        # CP-defined for this synthetic example
PANEL_REBLOCK = (4, 4, 4)        # CP-defined for this synthetic example
INTERVAL_LEVEL = .9              # CP-defined for this synthetic example
SIGNIFICANT_FIGURES = 2          # CP-defined for this synthetic example
LOWER_DENSITY, WASTE_DENSITY = 2.7, 2.5   # t/m3, CP-defined for this synthetic example (dry basis)

EXPECTED_ITEM_IDS = [
    'T1-4.1(i)',                                    # CP note on the geological model
    'T1-4.2(ii)',                                   # compositing
    'T1-4.4(i)', 'T1-4.4(i)',                       # indicators, classification
    'T1-4.3',                                       # economic-extraction test
    'T1-4.5(v)', 'T1-4.5(vi)', 'T1-4.5(vii)',       # statement
    'C6.19', 'C6.22', 'C6.15', 'C6.16',             # formatted statement
    'C6.7', 'T1-4.2(ii)',                           # extrapolation
    'T1-4.4(i)',                                    # panel intervals
    'T1-4.4(i)', 'C6.7',                            # figures (categories, extrapolation)
    'T1-4.2(iv)',                                   # software versions
]


def _subset(table, holes):
    keep = np.isin(np.asarray(table['hole_id']).astype(str), list(holes))
    return {k: np.asarray(v)[keep] for k, v in table.items()}


def build_pipeline(figure_dir=None):
    """Run the whole example; returns every intermediate result."""
    gs = pytest.importorskip('gstools')
    from gempy_plugins.property_estimation.kriging import KrigingDomainConfig, run_kriging
    from gempy_plugins.property_estimation.neighborhood import Neighborhood

    truth = make_synthetic_truth('dipping', (20, 8, 20), seed=TRUTH_SEED, range_m=40., log_mean=0., log_std=.5,
                                 density_mean=LOWER_DENSITY, density_std=.05, density_correlation=.5,
                                 mineralised_unit='lower', grade_unit='%', density_basis='dry')
    geo_model = truth.geo_model
    campaign = drill_regular(truth, DRILL_SPACING_M, sample_length=2.5, seed=DRILL_SEED, azimuth=0., dip=-90.,
                             jitter=0.)
    collar, survey, assay = (_subset(campaign.tables[k], KEPT_HOLES) for k in ('collar', 'survey', 'assay'))

    # tables -> samples -> composites -> conditioning data
    samples = DrillholeSamples.from_tables(collar, survey, assay, domain_column='lith')
    composites, compositing_report = composite(samples, COMPOSITE_LENGTH_M, min_fraction=COMPOSITE_MIN_FRACTION)
    data = composites.to_conditioning_data('grade')
    lith_array, fault_array, _ = compute_domains(geo_model)
    data.assign_domains(geo_model, lith_array, fault_array)
    names = list(geo_model.structural_frame.elements_names)
    lower = names.index('lower') + 1
    domain = ((lower, 0),)

    # estimate on a block model that keeps the waste domains (upper, basement)
    block_model = BlockModel.from_geo_model(geo_model)
    variogram = gs.Exponential(dim=3, var=.6, len_scale=[40., 40., 15.])
    estimate = run_kriging(geo_model, data, {(lower, 0): KrigingDomainConfig(
        variogram, gs.krige.Ordinary, neighborhood=Neighborhood('n_closest', NEIGHBOURS))})
    block_model.add_property_field(estimate, 'grade', unit='%')
    block_model.set_density({key: LOWER_DENSITY if key[0] == lower else WASTE_DENSITY
                             for key in block_model.volume_fraction}, basis='dry')

    # indicators and categories (no precedence or all-NaN warnings may fire)
    criteria = ClassificationCriteria(
        rules={M: [Rule('dist_nth_hole', '<=', MEASURED_MAX_DIST_NTH_HOLE_M)],
               I: [Rule('dist_nth_hole', '<=', INDICATED_MAX_DIST_NTH_HOLE_M)],
               INF: [Rule('dist_nearest', '<=', INFERRED_MAX_DIST_NEAREST_M)]},
        rationale='Distance rules CP-defined for this synthetic example (not a recommendation).',
        convention_label=None, smoothing=None, fallback=U)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        indicators = compute_indicators(block_model, data, estimate=estimate, domain=domain, nth_hole=NTH_HOLE)
        classification = assign_categories(indicators, criteria, block_model=block_model)

    # economic-extraction test: constraining shell combined with a cut-off
    cutoff = apply_cutoff(block_model, CutoffRule('grade', '>=', CUTOFF_PCT, unit='%',
                                                  basis='in situ grade %, CP-defined for this synthetic example'))
    params = rpeee.EconomicParameters(price=6000., recovery=.9, mining_cost=MINING_COST, processing_cost=10.,
                                      selling_cost=0., revenue_factor=1., slope_deg=SLOPE_DEG,
                                      basis='synthetic currency units; CP-defined for this synthetic example')
    value = rpeee.block_value(block_model, 'grade', params, density=None, grade_factor=.01)
    shell = rpeee.compute_pit_shell(block_model, value, slopes=SLOPE_DEG)
    extraction = combine(shell, cutoff)

    statement = build_statement(block_model, classification, extraction, {'grade': '%'}, reference_point='in situ',
                                density_basis='dry', by=('category', 'domain'), domains={'lower': domain})
    formatted = format_statement(statement, sf=SIGNIFICANT_FIGURES)

    # clause 6.7: the Inferred cells after the economic-extraction test
    inferred_mask = extraction.mask & (classification.category == INF.code)
    extrapolation = assess_extrapolation(block_model, data.xyz, inferred_mask, basis='distance',
                                         nominal_spacing=NOMINAL_SPACING_M, factor=EXTRAPOLATION_FACTOR, domain=domain)

    # conditional simulation in normal scores (GSTools), back-transformed, for panel intervals
    in_domain = data.lith_id == lower
    transform = NormalScoreTransform.fit(data.values[in_domain])
    cells = np.flatnonzero(block_model.domain_volume_fraction(domain) > 0)
    krige = gs.krige.Simple(gs.Exponential(dim=3, var=1., len_scale=[40., 40., 15.]), data.xyz[in_domain].T,
                            transform.forward(data.values[in_domain]), mean=0.)
    field = gs.CondSRF(krige)
    values = np.full((len(SIM_SEEDS), block_model.n_cells), np.nan)
    for r, seed in enumerate(SIM_SEEDS):
        values[r, cells] = transform.back(field(block_model.cell_centers[cells].T, seed=seed))
    realizations = PropertyRealizations(values, [(lower, 0)], np.asarray(SIM_SEEDS), transform=transform,
                                        metadata=dict(source='gstools.CondSRF', seeds_per_realization=True),
                                        name='grade')
    intervals = panel_intervals(realizations, block_model, PanelScheme(reblock=PANEL_REBLOCK), INTERVAL_LEVEL)

    record = RunRecord('F5 end-to-end synthetic example')
    record.add('T1-4.1(i)', 'note', dict(geometry='dipping', resolution=[20, 8, 20], mineralised_unit='lower'),
               summary='Geological model: synthetic dipping two-horizon model, recorded as a CP note.')
    for report in (compositing_report, indicators, classification, extraction, statement, formatted, extrapolation,
                   intervals):
        record.extend(report)
    figures = {}
    fig, _ = plot_categories_section(classification, block_model, section=('y', 20.), samples=data, record=record)
    figures['categories'] = fig
    fig, _ = plot_extrapolation(extrapolation, block_model, data, section=('y', 20.), mask=inferred_mask,
                                record=record)
    figures['extrapolation'] = fig
    if figure_dir is not None:
        for name, fig in figures.items():
            record.extend([figure_evidence(fig, str(figure_dir / f'{name}.png'))])
    record.software_versions(['numpy'])
    return SimpleNamespace(**{k: v for k, v in locals().items() if not k.startswith('_')})


@pytest.fixture(scope='module')
def pipeline(tmp_path_factory):
    result = build_pipeline(tmp_path_factory.mktemp('e2e_figures'))
    yield result
    plt.close('all')


def _category_numbers(statement):
    totals = statement.category_totals()
    return [[totals[c].tonnes for c in RESOURCE_CATEGORIES], [totals[c].grades['grade'] for c in RESOURCE_CATEGORIES],
            [totals[c].contained['grade'] for c in RESOURCE_CATEGORIES]]


# ---------------------------------------------------------------------------
# approvals of the key numbers
# ---------------------------------------------------------------------------

def test_statement_by_category_approval(pipeline):
    p = pipeline
    # preconditions so the approval cannot pass on empty or NaN results
    assert p.statement.categories == RESOURCE_CATEGORIES
    numbers = np.array(_category_numbers(p.statement))
    assert np.all(np.isfinite(numbers)) and np.all(numbers > 0)
    total = p.statement.total()
    assert total.tonnes == pytest.approx(numbers[0].sum(), rel=1e-12)
    pytest.importorskip('approvaltests')
    verify_array(np.vstack([numbers, [total.tonnes, total.grades['grade'], total.contained['grade']]]),
                 'tonnes_grade_contained')


def test_inferred_extrapolation_approval(pipeline):
    report = pipeline.extrapolation
    assert pipeline.inferred_mask.any()
    assert 0. < report.proportion_tonnes < 1. and 0. < report.proportion_volume < 1.
    assert report.extrapolated_mask[~pipeline.inferred_mask].sum() == 0
    meta = report.metadata
    assert meta['threshold_distance_m'] == pytest.approx(NOMINAL_SPACING_M * EXTRAPOLATION_FACTOR)
    assert meta['max_distance_extrapolated_m'] > meta['threshold_distance_m']
    pytest.importorskip('approvaltests')
    verify_array([report.proportion_tonnes, report.proportion_volume, report.max_distance,
                  meta['max_distance_extrapolated_m'], meta['n_extrapolated_cells'], meta['n_mask_cells']],
                 'proportions_and_distances')


def test_run_record_evidence_ids_and_round_trip(pipeline, tmp_path):
    record = pipeline.record
    assert [item.item_id for item in record.items] == EXPECTED_ITEM_IDS
    assert all(isinstance(item, EvidenceItem) for item in record.items)
    # JSON round trip; run_id is random and created_utc a timestamp, so they are compared only with themselves
    path = tmp_path / 'record.json'
    record.to_json(str(path))
    restored = RunRecord.from_json(path)
    assert restored.to_dict() == json.loads(json.dumps(record.to_dict()))
    assert restored.metadata['run_id'] == record.metadata['run_id']
    rerun = build_pipeline()
    for fig in rerun.figures.values():
        plt.close(fig)
    other = rerun.record
    assert other.metadata['run_id'] != record.metadata['run_id']
    stable = [(i.item_id, i.kind, i.summary) for i in record.items if i.kind not in ('figure', 'software')]
    assert stable == [(i.item_id, i.kind, i.summary) for i in other.items if i.kind not in ('figure', 'software')]
    markdown = record.to_markdown()
    assert 'not a compliance tool' in markdown.lower() and 'T1-4.5(vii)' in markdown
    index = evidence_index(record)
    assert {k for k, items in index.items() if items} >= {'T1-4.1(i)', 'T1-4.2(ii)', 'T1-4.3', 'T1-4.4(i)',
                                                          'T1-4.5(v)', 'C6.7', 'T1-4.2(iv)'}
    figure_items = [i for i in record.items if i.kind == 'figure']
    assert len(figure_items) == 2 and all(i.artefacts for i in figure_items)


def test_pipeline_is_deterministic(pipeline):
    again = build_pipeline()
    for fig in again.figures.values():
        plt.close(fig)
    np.testing.assert_array_equal(again.classification.category, pipeline.classification.category)
    np.testing.assert_array_equal(again.extraction.mask, pipeline.extraction.mask)
    assert _category_numbers(again.statement) == _category_numbers(pipeline.statement)
    np.testing.assert_array_equal(again.intervals.mean, pipeline.intervals.mean)
    assert again.formatted.rows == pipeline.formatted.rows


# ---------------------------------------------------------------------------
# seams
# ---------------------------------------------------------------------------

def _figure_texts(fig):
    return [t.get_text() for t in fig.findobj(Text) if t.get_text()]


def _caption(fig):
    captions = [t.get_text() for t in fig.texts if t.get_gid() == CAPTION_GID]
    assert len(captions) == 1
    return captions[0]


def test_seam_categories_to_statement_to_section_figure(pipeline):
    p = pipeline
    category = p.classification.category
    # code 0 never reported; every resource category's tonnes come from cell_tonnes over its reported cells
    tonnes = cell_tonnes(p.block_model, domain=p.domain)
    totals = p.statement.category_totals()
    for c in RESOURCE_CATEGORIES:
        cells = p.extraction.mask & (category == c.code)
        assert cells.any()
        assert totals[c].tonnes == pytest.approx(tonnes[cells].sum(), rel=1e-12)
    assert all(r.category is not U for r in p.statement.rows)
    assert {r.domain for r in p.statement.rows} == {'lower'}
    assert p.statement.metadata['excluded_tonnes']['outside_domains'] == pytest.approx(0.)
    # no-data cells (outside the estimated domain) stay unclassified
    assert np.all(category[p.block_model.domain_volume_fraction(p.domain) == 0] == U.code)

    fig = p.figures['categories']
    ax = fig.axes[0]
    assert [t.get_text() for t in ax.get_legend().get_texts()] == [c.label for c in CATEGORY_ORDER]
    caption = _caption(fig)
    counts = p.classification.counts()
    assert all(f"{c.label} {counts[c]}" in caption for c in CATEGORY_ORDER)
    assert p.record.metadata['run_id'] in caption
    assert 'CP-defined' in ax.get_title()
    for text in _figure_texts(fig):
        assert not wording_violations(text), text


def test_seam_panel_intervals_to_figure(pipeline):
    intervals = pipeline.intervals
    finite = np.isfinite(intervals.mean)
    assert intervals.n_panels > 1 and finite.sum() > 1
    assert np.all(intervals.lo[finite] <= intervals.mean[finite]) and np.all(intervals.mean[finite] <= intervals.hi[finite])
    assert intervals.level == INTERVAL_LEVEL and intervals.metadata['n_realizations'] == len(SIM_SEEDS)
    assert intervals.metadata['grade_unit'] == '%'
    assert intervals.to_evidence()[0].item_id == 'T1-4.4(i)'
    panel_category = np.array([np.bincount(pipeline.classification.category[cells].astype(int), minlength=4).argmax()
                               for cells in intervals.panels.cells()])
    fig, ax = plot_panel_intervals(intervals, category=panel_category, variable='grade', unit='%')
    caption = _caption(fig)
    assert 'interval level 0.9' in caption
    shown = int(finite.sum())
    plotted = sum(len(line.get_xdata()) for container in ax.containers for line in container.lines[:1])
    assert plotted == shown
    for text in _figure_texts(fig):
        assert not wording_violations(text), text
    fig.canvas.draw()


def test_shell_combined_with_cutoff_never_reports_waste(pipeline):
    p = pipeline
    grade = np.asarray(p.block_model.fields['grade'])
    classified = p.classification.category > 0
    shell, cutoff = p.shell, p.cutoff
    # non-vacuous: the shell holds waste (other domains and classified cells below the cut-off)
    assert (shell.mask & ~cutoff.mask & classified).any()
    assert (shell.mask & (p.block_model.domain_volume_fraction(p.domain) == 0)).any()
    assert shell.record['tonnes']['waste_tonnes'] > 0
    # combined: every reported cell passes the cut-off (grade >= cut-off, inclusive)
    reported = p.extraction.mask & classified
    assert reported.any() and np.all(grade[reported] >= CUTOFF_PCT)
    assert np.array_equal(p.extraction.mask, shell.mask & cutoff.mask)
    assert list(p.extraction.steps) == ['shell', 'cutoff']
    # the shell's record sits under parts after combine (record nesting)
    parts = p.extraction.record['parts']
    assert parts[0]['steps'] == ['shell'] and parts[0]['record']['tonnes'] == shell.record['tonnes']
    assert parts[1]['record']['op'] == '>=' and parts[1]['record']['value'] == CUTOFF_PCT
    for row in p.statement.rows:
        assert row.grades['grade'] >= CUTOFF_PCT
    # what the combination prevents: a statement from the shell alone reports the low-grade cells
    shell_only = build_statement(p.block_model, p.classification, shell, {'grade': '%'}, reference_point='in situ',
                                 density_basis='dry', by=('category', 'domain'), domains={'lower': p.domain})
    assert shell_only.total().tonnes > p.statement.total().tonnes
    assert shell_only.total().grades['grade'] < p.statement.total().grades['grade']
    # and the shell binds: it leaves out classified cells that pass the cut-off, in every category,
    # so the approved statement depends on the shell, not on the cut-off alone
    excluded = cutoff.mask & ~shell.mask & classified
    for category in RESOURCE_CATEGORIES:
        assert (excluded & (p.classification.category == category.code)).any(), category
    cutoff_only = build_statement(p.block_model, p.classification, cutoff, {'grade': '%'}, reference_point='in situ',
                                  density_basis='dry', by=('category', 'domain'), domains={'lower': p.domain})
    assert cutoff_only.total().tonnes > p.statement.total().tonnes


def test_non_additive_variable_is_refused(pipeline):
    p = pipeline
    block_model = copy.deepcopy(p.block_model)
    grade = np.asarray(block_model.fields['grade'])
    block_model.add_field('grade_to_density', grade / LOWER_DENSITY, unit='-')
    arguments = dict(reference_point='in situ', density_basis='dry', by=('category',),
                     contained_units={'grade_to_density': ('t', 1.)})
    variables = {'grade': '%', 'grade_to_density': '-'}
    # control: without the flag the same call is accepted, so the refusal below comes from the flag
    assert build_statement(block_model, p.classification, p.extraction, variables, **arguments).rows
    block_model.metadata['non_additive_variables'] = ['grade_to_density']
    with pytest.raises(ValueError, match="'grade_to_density' is not mass-additive"):
        build_statement(block_model, p.classification, p.extraction, variables, **arguments)
    # the additive grade alone is still reported from the same block model
    alone = build_statement(block_model, p.classification, p.extraction, {'grade': '%'}, reference_point='in situ',
                            density_basis='dry', by=('category',))
    assert alone.total().tonnes == pytest.approx(p.statement.total().tonnes, rel=1e-12)


def test_formatted_statement_qualifies_inferred_and_keeps_totals_beside_categories(pipeline):
    formatted = pipeline.formatted
    assert formatted.columns[:3] == ('Category', 'Domain', 'Tonnes')
    labels = [row[0] for row in formatted.rows]
    assert labels == ['Measured', 'Indicated', 'Inferred', 'Total']
    figures = {label: row[2:] for label, row in zip(labels, formatted.rows)}
    assert all(cell.startswith('approximately') for cell in figures['Inferred'])
    assert all(cell.startswith('approximately') for cell in figures['Total'])     # the total includes Inferred
    assert not any(cell.startswith('approximately') for cell in figures['Measured'] + figures['Indicated'])
    assert formatted.term_flags == []
    assert [item.item_id for item in formatted.to_evidence()] == ['C6.19', 'C6.22', 'C6.15', 'C6.16']
    with pytest.raises(ValueError):
        format_statement(pipeline.statement, sf=SIGNIFICANT_FIGURES, categories=['measured', 'indicated'])


def test_clause_6_7_figure_uses_the_inferred_post_rpeee_mask(pipeline):
    p = pipeline
    report = p.extrapolation
    caption = _caption(p.figures['extrapolation'])
    assert f"{report.metadata['max_distance_extrapolated_m']:.4g} m over the extrapolated cells" in caption
    assert f"threshold {NOMINAL_SPACING_M * EXTRAPOLATION_FACTOR:g} m" in caption
    assert not np.any(report.extrapolated_mask & ~p.inferred_mask)
    assert not np.any(p.inferred_mask & ~p.extraction.mask)
    items = report.to_evidence()
    assert [i.item_id for i in items] == ['C6.7', 'T1-4.2(ii)']
    assert items[0].payload['n_mask_cells'] == int(p.inferred_mask.sum())
    assert math.isclose(items[0].payload['proportion_tonnes'], report.proportion_tonnes)
