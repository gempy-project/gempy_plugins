"""Tests for ``plotting`` (C6): structure only, Agg backend, no image approval.

Inputs are built by direct construction (no dependency on the C1-C5 modules).
"""
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.text import Text  # noqa: E402

from gempy_plugins.property_estimation.block_model import BlockModel  # noqa: E402
from gempy_plugins.property_estimation.tonnage import GradeTonnageCurve  # noqa: E402
from gempy_plugins.property_estimation.validation import SwathResult  # noqa: E402
from gempy_plugins.resource_reporting import plotting  # noqa: E402
from gempy_plugins.resource_reporting.contracts import (  # noqa: E402
    CATEGORY_ORDER, REPORT_ITEM_IDS, Category, ClassificationResult, EvidenceKind, RPEEEResult,
)
from gempy_plugins.resource_reporting.extrapolation import ExtrapolationReport  # noqa: E402
from gempy_plugins.resource_reporting.run_record import RunRecord  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
RESOLUTION = (6, 4, 5)
EXTENT = (0., 60., 0., 40., 0., 50.)
FORBIDDEN_FRAGMENTS = ('complian', 'perc')   # no claim of meeting the standard and no standard name in any figure text


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close('all')


def make_block_model(top_layer_empty: bool = True) -> BlockModel:
    nx, ny, nz = RESOLUTION
    d = (np.asarray(EXTENT[1::2]) - np.asarray(EXTENT[::2])) / np.asarray(RESOLUTION)
    ix, iy, iz = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing='ij')
    centers = np.column_stack([EXTENT[0] + d[0] * (ix.ravel() + .5), EXTENT[2] + d[1] * (iy.ravel() + .5),
                               EXTENT[4] + d[2] * (iz.ravel() + .5)])
    n = nx * ny * nz
    fraction = np.ones(n)
    if top_layer_empty:
        fraction[iz.ravel() == nz - 1] = 0.          # e.g. above topography
    return BlockModel(extent=EXTENT, resolution=RESOLUTION, cell_centers=centers, cell_volume=float(np.prod(d)),
                      lith=np.ones(n, dtype=int), fault=np.zeros(n, dtype=int), volume_fraction={(1, 0): fraction})


def flat_index(ix, iy, iz):
    return int(np.ravel_multi_index((ix, iy, iz), RESOLUTION))


def all_texts(fig):
    return [t.get_text() for t in fig.findobj(Text) if t.get_text()]


def caption_of(fig):
    captions = [t for t in fig.texts if t.get_gid() == plotting.CAPTION_GID]
    assert len(captions) == 1
    return captions[0].get_text()


def legend_labels(legend):
    return [t.get_text() for t in legend.get_texts()]


def check_common(fig):
    """Every figure: a caption slot, and no text claims to meet the standard or names it."""
    assert caption_of(fig).strip()
    for text in all_texts(fig):
        lowered = text.lower()
        assert not any(fragment in lowered for fragment in FORBIDDEN_FRAGMENTS), text
    fig.canvas.draw()   # layout and rendering run without errors


# ---------------------------------------------------------------------------
# import hygiene
# ---------------------------------------------------------------------------

def test_plotting_imports_without_optional_dependencies():
    code = ("import sys, importlib\n"
            "importlib.import_module('gempy_plugins.resource_reporting.plotting')\n"
            "print(sorted(m for m in ('pandas', 'pyvista', 'matplotlib', 'gstools', 'approvaltests', "
            "'gempy_probability', 'mmgpy') if m in sys.modules))\n")
    result = subprocess.run([sys.executable, '-c', code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-3000:]
    assert result.stdout.strip().splitlines()[-1] == '[]'


# ---------------------------------------------------------------------------
# sections
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('axis, coordinate, expected_shape, expected_index, expected_extent', [
    ('y', 25.0, (5, 6), (1, 4), (0., 60., 0., 50.)),     # layer iy=2 -> rows z, columns x
    ('x', 45.0, (5, 4), (1, 2), (0., 40., 0., 50.)),     # layer ix=4 -> rows z, columns y
    ('z', 15.0, (4, 6), (2, 4), (0., 60., 0., 40.)),     # layer iz=1 -> rows y, columns x
    (1, 25.0, (5, 6), (1, 4), (0., 60., 0., 50.)),
])
def test_section_slice_places_a_cell_correctly(axis, coordinate, expected_shape, expected_index, expected_extent):
    bm = make_block_model()
    values = np.zeros(bm.n_cells)
    values[flat_index(4, 2, 1)] = 1.
    array, s = plotting.section_slice(bm, values, (axis, coordinate))
    assert array.shape == expected_shape
    assert array[expected_index] == 1. and array.sum() == 1.
    assert s.extent == expected_extent
    assert s.label.endswith(f"= {coordinate:.4g} m")      # coordinates above are layer centres


def test_section_slice_rejects_bad_sections():
    bm = make_block_model()
    with pytest.raises(ValueError, match='outside the model extent'):
        plotting.section_slice(bm, np.zeros(bm.n_cells), ('y', 41.))
    with pytest.raises(ValueError, match='axis'):
        plotting.section_slice(bm, np.zeros(bm.n_cells), ('w', 1.))
    with pytest.raises(ValueError, match='section must be'):
        plotting.section_slice(bm, np.zeros(bm.n_cells), 3.)
    with pytest.raises(ValueError, match='cells'):
        plotting.section_slice(bm, np.zeros(bm.n_cells - 1), ('y', 5.))


# ---------------------------------------------------------------------------
# swath
# ---------------------------------------------------------------------------

def make_swath(estimate, sample, counts):
    centers = np.arange(len(estimate)) * 10. + 5.
    return SwathResult(axis=0, centers=centers, estimate_mean=np.asarray(estimate, dtype=float),
                       sample_mean=np.asarray(sample, dtype=float), n_samples=np.asarray(counts),
                       metadata=dict(variable='cu', width=10., weighting='tonnes', sample_weighting='equal',
                                     n_cells_missing_density=0))


def test_plot_swath_structure():
    swath = make_swath([1., 1.2, np.nan, 0.9, 1.1, 1.0], [1.1, np.nan, np.nan, 0.8, 1.3, np.nan], [3, 0, 0, 2, 5, 0])
    fig, (ax_mean, ax_count) = plotting.plot_swath(swath, unit='%', record=RunRecord('Swath run'))
    assert [line.get_label() for line in ax_mean.get_lines()] == ['Estimate mean', 'Sample mean']
    assert legend_labels(ax_mean.get_legend()) == ['Estimate mean', 'Sample mean']
    assert len(ax_count.patches) == 6
    assert ax_mean.get_ylabel() == 'cu (%)'
    assert ax_mean.get_lines()[1].get_marker() == 's'          # isolated sample means stay visible
    assert "run record 'Swath run'" in caption_of(fig)
    assert 'created_utc' in caption_of(fig)
    check_common(fig)


def test_plot_swath_all_nan():
    fig, axes = plotting.plot_swath(make_swath([np.nan] * 4, [np.nan] * 4, [0] * 4))
    assert '4 without estimate, 4 without samples' in caption_of(fig).replace('\n', ' ')
    check_common(fig)


# ---------------------------------------------------------------------------
# extrapolation
# ---------------------------------------------------------------------------

class _Samples:
    """Anything with an ``xyz`` attribute (as ``ConditioningData``)."""

    def __init__(self, xyz):
        self.xyz = np.asarray(xyz, dtype=float)


def make_extrapolation(bm, extrapolated, basis='distance'):
    return ExtrapolationReport(
        basis=basis, basis_text='Cells farther than 1.5 x 20 m from any sample are extrapolated.',
        factor=1.5 if basis == 'distance' else None, nominal_spacing=20. if basis == 'distance' else None,
        max_distance=42., proportion_tonnes=float(extrapolated.mean()), proportion_volume=float(extrapolated.mean()),
        extrapolated_mask=extrapolated,
        metadata=dict(threshold_distance_m=30. if basis == 'distance' else None, distance='euclidean',
                      max_distance_extrapolated_m=37.5))


def test_plot_extrapolation_structure():
    bm = make_block_model()
    mask = np.zeros(bm.n_cells, dtype=bool)
    mask[[flat_index(ix, iy, iz) for ix in range(6) for iy in range(4) for iz in range(2)]] = True
    extrapolated = np.zeros(bm.n_cells, dtype=bool)
    extrapolated[flat_index(5, 3, 0)] = True
    samples = _Samples([[5., 5., 5.], [15., 25., 15.], [np.nan, 1., 1.]])
    fig, (ax_plan, ax_sec) = plotting.plot_extrapolation(make_extrapolation(bm, extrapolated), bm, samples,
                                                         section=('y', 35.), mask=mask, caption='Inferred, RPEEE')
    labels = legend_labels(ax_sec.get_legend())
    assert labels[:3] == ['Extrapolated', 'Assessed, not extrapolated', 'Other modelled material']
    assert 'Samples' in labels and 'Threshold distance (plan)' in labels
    assert any(c.get_gid() == 'extrapolation-threshold' for c in ax_plan.collections)
    # display classes: 0 other material, 1 assessed, 2 extrapolated
    plan = ax_plan.get_images()[0].get_array()
    assert plan.shape == (4, 6) and plan[3, 5] == 2 and plan[0, 0] == 1
    section = ax_sec.get_images()[0].get_array()
    assert section.shape == (5, 6) and section[0, 5] == 2 and section[1, 0] == 1 and section[2, 0] == 0
    assert section.mask[4].all()                                  # top layer holds no material: blank
    assert len(ax_plan.collections[0].get_offsets()) == 2         # non-finite sample dropped
    assert caption_of(fig).startswith('Inferred, RPEEE')
    text = caption_of(fig).replace('\n', ' ')
    assert '37.5 m over the extrapolated cells (42 m over the assessed mask)' in text
    check_common(fig)


def test_plot_extrapolation_needs_the_assessed_mask():
    bm = make_block_model()
    report = make_extrapolation(bm, np.zeros(bm.n_cells, dtype=bool))
    with pytest.raises(TypeError, match='mask'):
        plotting.plot_extrapolation(report, bm, None, section=('y', 5.))
    with pytest.raises(ValueError, match='mask is required'):
        plotting.plot_extrapolation(report, bm, None, section=('y', 5.), mask=None)


def test_plot_extrapolation_hull_empty_mask_and_nan_heavy():
    bm = make_block_model()
    report = make_extrapolation(bm, np.zeros(bm.n_cells, dtype=bool), basis='hull')
    report.proportion_tonnes = float('nan')
    report.max_distance = float('nan')
    report.metadata['max_distance_extrapolated_m'] = float('nan')
    fig, (ax_plan, ax_sec) = plotting.plot_extrapolation(report, bm, np.empty((0, 3)), section=('x', 0.),
                                                         mask=np.zeros(bm.n_cells, dtype=bool))
    labels = legend_labels(ax_sec.get_legend())
    assert labels[:3] == ['Extrapolated', 'Assessed, not extrapolated', 'Other modelled material']
    assert 'Threshold distance (plan)' not in labels
    assert 'undefined' in caption_of(fig)
    check_common(fig)


def test_plot_extrapolation_rejects_wrong_length():
    bm = make_block_model()
    with pytest.raises(ValueError, match='cells'):
        plotting.plot_extrapolation(make_extrapolation(bm, np.zeros(5, dtype=bool)), bm, None, section=('y', 5.),
                                    mask=np.zeros(bm.n_cells, dtype=bool))


# ---------------------------------------------------------------------------
# categories
# ---------------------------------------------------------------------------

def test_plot_categories_section_structure():
    bm = make_block_model()
    codes = np.full(bm.n_cells, Category.INFERRED.code, dtype=np.int8)
    codes[flat_index(1, 0, 0)] = Category.MEASURED.code
    codes[flat_index(2, 0, 0)] = Category.INDICATED.code
    codes[flat_index(3, 0, 0)] = Category.UNCLASSIFIED.code
    result = ClassificationResult(codes, convention_label='Site X rules', rationale='test rationale')
    fig, ax = plotting.plot_categories_section(result, bm, section=('y', 1.), samples=np.array([[15., 2., 5.]]))
    legend = ax.get_legend()
    assert legend_labels(legend) == [c.label for c in CATEGORY_ORDER]
    colors = [matplotlib.colors.to_hex(h.get_facecolor()) for h in legend.legend_handles]
    assert colors == [plotting.CATEGORY_COLORS[c] for c in CATEGORY_ORDER]
    image = ax.get_images()[0]
    array = image.get_array()
    assert list(array[0, :4]) == [3, 1, 2, 0] and array.mask[4].all()
    # fixed colours: the colour drawn for each code is the category's colour
    for code in range(4):
        rgba = image.cmap(image.norm(code))
        assert matplotlib.colors.to_hex(rgba) == plotting.CATEGORY_COLORS[Category.from_code(code)]
    assert 'Site X rules' in ax.get_title()
    check_common(fig)


def test_plot_categories_section_all_unclassified_keeps_full_legend():
    bm = make_block_model()
    result = ClassificationResult(np.zeros(bm.n_cells, dtype=np.int8), convention_label='c', rationale='r')
    fig, ax = plotting.plot_categories_section(result, bm, section=('z', 49.))
    assert legend_labels(ax.get_legend()) == [c.label for c in CATEGORY_ORDER]
    assert ax.get_images()[0].get_array().mask.all()      # top layer: no material
    check_common(fig)


# ---------------------------------------------------------------------------
# grade-tonnage
# ---------------------------------------------------------------------------

def make_curve(realizations=False, unit='%', all_nan=False):
    cutoffs = np.array([0., .5, 1., 1.5])
    tonnes = np.array([1000., 600., 200., 0.])
    grade = np.array([.8, 1., 1.3, np.nan])
    meta = dict(cutoff_rule='grade >= cutoff', unit=unit, density_basis='dry', domain=None)
    if realizations:
        tonnes = np.vstack([tonnes, tonnes * 1.1, tonnes * .9])
        grade = np.vstack([grade, grade * 1.05, grade * .95])
        if all_nan:
            grade[:] = np.nan
        meta.update(support='point (cell centre)', support_note='point support overstates selectivity')
        return GradeTonnageCurve(cutoffs, tonnes, grade, 'cu', 'realizations', meta)
    meta['note'] = 'curve from a smoothed estimate'
    return GradeTonnageCurve(cutoffs, tonnes, grade, 'cu', 'estimate', meta)


def test_plot_grade_tonnage_single_and_several():
    fig, (ax_t, ax_g) = plotting.plot_grade_tonnage(make_curve())
    assert legend_labels(ax_t.get_legend()) == ['cu (estimate)']
    assert ax_t.get_shared_x_axes().joined(ax_t, ax_g)
    assert 'grade >= cut-off' in ax_g.get_xlabel() and '(t, dry)' in ax_t.get_ylabel()
    check_common(fig)

    fig, (ax_t, ax_g) = plotting.plot_grade_tonnage([make_curve(), make_curve(realizations=True)],
                                                    labels=['kriged', 'simulated'])
    assert legend_labels(ax_t.get_legend()) == ['kriged', 'simulated: min-max over 3 realizations',
                                                'simulated: mean']
    assert len(ax_t.collections) == 1 and len(ax_g.collections) == 1          # min-max bands
    assert matplotlib.colors.to_hex(ax_t.get_lines()[0].get_color()) == plotting.SERIES_COLORS[0]
    assert matplotlib.colors.to_hex(ax_t.get_lines()[1].get_color()) == plotting.SERIES_COLORS[1]
    check_common(fig)


def test_plot_grade_tonnage_all_nan_grades():
    fig, _ = plotting.plot_grade_tonnage(make_curve(realizations=True, all_nan=True))
    assert 'non-finite' in caption_of(fig)
    check_common(fig)


def test_plot_grade_tonnage_rejects_mixed_units_and_too_many_curves():
    with pytest.raises(ValueError, match='units'):
        plotting.plot_grade_tonnage([make_curve(unit='%'), make_curve(unit='g/t')])
    with pytest.raises(ValueError, match='at most'):
        plotting.plot_grade_tonnage([make_curve()] * (len(plotting.SERIES_COLORS) + 1))


# ---------------------------------------------------------------------------
# panel intervals
# ---------------------------------------------------------------------------

def test_plot_panel_intervals_mapping_with_truth_and_nan():
    panels = dict(mean=[1., np.nan, 3., 2.], lo=[.5, np.nan, 2., np.nan], hi=[1.5, np.nan, 4., 2.5],
                  metadata=dict(level=0.9, variable='cu'))
    fig, ax = plotting.plot_panel_intervals(panels, truth=[1.2, 5., 4.5, 2.], unit='%')
    containers = ax.containers
    assert len(containers) == 1
    np.testing.assert_allclose(containers[0].lines[0].get_ydata(), [1., 2., 3.])    # sorted, NaN mean left out
    assert legend_labels(ax.get_legend()) == ['Panel mean and interval', 'Truth']
    text = caption_of(fig).replace('\n', ' ')
    assert '1 without a finite mean left out' in text and '1 drawn without an interval' in text
    assert 'truth inside interval for 1 of 2 panels' in text and 'interval level 0.9' in text
    check_common(fig)


def test_plot_panel_intervals_attributes_and_categories():
    class Panels:
        mean = np.array([2., 1., 3.])
        lo = np.array([1., .5, 2.])
        hi = np.array([3., 1.5, 4.])
        level = 0.8                         # attribute, as on panels.PanelIntervals
        metadata = {}

    codes = np.array([Category.MEASURED.code, Category.INFERRED.code, Category.MEASURED.code])
    fig, ax = plotting.plot_panel_intervals(Panels(), category=codes)
    assert legend_labels(ax.get_legend()) == [c.label for c in CATEGORY_ORDER]
    assert len(ax.containers) == 2          # one errorbar group per category present
    assert 'interval level 0.8' in caption_of(fig).replace('\n', ' ')
    check_common(fig)


def test_plot_panel_intervals_all_nan_and_missing_field():
    fig, ax = plotting.plot_panel_intervals(dict(mean=[np.nan] * 3, lo=[np.nan] * 3, hi=[np.nan] * 3))
    assert '3 without a finite mean left out' in caption_of(fig).replace('\n', ' ')
    check_common(fig)
    with pytest.raises(ValueError, match="'hi'"):
        plotting.plot_panel_intervals(dict(mean=[1.], lo=[0.]))


# ---------------------------------------------------------------------------
# RPEEE
# ---------------------------------------------------------------------------

def test_plot_rpeee_steps_and_products():
    bm = make_block_model()
    cutoff = np.zeros(bm.n_cells, dtype=bool)
    cutoff[[flat_index(ix, 0, 0) for ix in range(4)]] = True
    shell = np.zeros(bm.n_cells, dtype=bool)
    shell[[flat_index(ix, 0, 0) for ix in range(2, 6)]] = True
    product = np.full(bm.n_cells, -1)
    product[flat_index(2, 0, 0)] = 0
    product[flat_index(3, 0, 0)] = 1
    result = RPEEEResult(cutoff & shell, dict(cutoff=0.5, unit='%', revenue_factor=1.0),
                         steps=dict(cutoff=cutoff, shell=shell), product_id=product)
    fig, axes = plotting.plot_rpeee(result, bm, section=('y', 5.))
    assert [ax.get_title() for ax in axes] == ['All steps combined', "Step 'cutoff'", "Step 'shell'",
                                               'Product per cell']
    assert legend_labels(axes[-1].get_legend()) == ['Retained', 'Excluded', 'Product 0', 'Product 1']
    named = RPEEEResult(result.mask, dict(result.record, products=['lump', 'fines']), steps=result.steps,
                        product_id=product)
    named_fig, named_axes = plotting.plot_rpeee(named, bm, section=('y', 5.))
    assert legend_labels(named_axes[-1].get_legend()) == ['Retained', 'Excluded', 'lump', 'fines']
    final = axes[0].get_images()[0].get_array()
    assert list(final[0]) == [0, 0, 1, 1, 0, 0] and final.mask[4].all()
    products = axes[3].get_images()[0].get_array()
    assert list(products[0]) == [0, 0, 1, 2, 0, 0]
    handles = axes[-1].get_legend().legend_handles
    assert len({matplotlib.colors.to_hex(h.get_facecolor()) for h in handles}) == len(handles)   # distinct colours
    text = caption_of(fig).replace('\n', ' ')
    assert '2 of 120 cells retained' in text and 'revenue_factor' in text
    check_common(fig)


def test_plot_rpeee_single_mask_all_false():
    bm = make_block_model()
    result = RPEEEResult(np.zeros(bm.n_cells, dtype=bool), dict(cutoff=1.0))
    fig, axes = plotting.plot_rpeee(result, bm, section=('x', 30.), show_steps=False)
    assert len(axes) == 1
    assert legend_labels(axes[-1].get_legend()) == ['Retained', 'Excluded']
    check_common(fig)


# ---------------------------------------------------------------------------
# evidence and caption
# ---------------------------------------------------------------------------

def test_figure_evidence_uses_report_item_ids(tmp_path):
    bm = make_block_model()
    result = ClassificationResult(np.zeros(bm.n_cells, dtype=np.int8), convention_label='c', rationale='r')
    fig, _ = plotting.plot_categories_section(result, bm, section=('y', 5.),
                                              record=dict(title='T', run_id='run-42'))
    assert "run record 'T', run_id run-42" in caption_of(fig)
    path = tmp_path / 'categories.png'
    item = plotting.figure_evidence(fig, str(path))
    assert path.exists()
    assert item.item_id == REPORT_ITEM_IDS['contracts.ClassificationResult'][0]
    assert item.kind == EvidenceKind.FIGURE.value and item.artefacts == (str(path),)
    record = RunRecord('figures')
    record.extend([item])
    assert record.item_ids() == [item.item_id]

    swath_fig, _ = plotting.plot_swath(make_swath([1.], [1.], [1]))
    assert plotting.figure_evidence(swath_fig, str(tmp_path / 's.png')).item_id == 'T1-4.2(v)'
    other = plt.figure()
    with pytest.raises(ValueError, match='not produced'):
        plotting.figure_evidence(other, str(tmp_path / 'x.png'))


def test_set_caption_replaces_the_single_slot():
    fig, _ = plotting.plot_swath(make_swath([1.], [1.], [1]))
    plotting.set_caption(fig, 'new caption ' * 40)
    assert caption_of(fig).startswith('new caption')
    assert '\n' in caption_of(fig)            # long captions wrap
    check_common(fig)


# ---------------------------------------------------------------------------
# optional pyvista grid
# ---------------------------------------------------------------------------

def test_to_pyvista_grid_cell_order():
    pytest.importorskip('pyvista')
    bm = make_block_model()
    values = np.zeros(bm.n_cells)
    index = flat_index(4, 2, 1)
    values[index] = 7.
    grid = plotting.to_pyvista_grid(bm, dict(marker=values))
    assert grid.n_cells == bm.n_cells
    hit = int(np.flatnonzero(np.asarray(grid.cell_data['marker']) == 7.)[0])
    np.testing.assert_allclose(np.asarray(grid.cell_centers().points)[hit], bm.cell_centers[index])


def test_rpeee_caption_lists_each_step_readably():
    """G1: one caption line per combined step with short settings, never a JSON dump."""
    bm = make_block_model()
    cut = np.zeros(bm.n_cells, dtype=bool)
    cut[:10] = True
    a = RPEEEResult(cut, dict(step='cutoff', rule='cu >= 0.4 %', basis='x' * 200), steps=dict(cutoff=cut))
    b = RPEEEResult(cut, dict(step='shell', economic_parameters=dict(revenue_factor=1.0, price=8000.)),
                    steps=dict(shell=cut))
    combined = RPEEEResult(cut, dict(step='combined', operation='and', parts=[
        dict(steps=['cutoff'], record=a.record), dict(steps=['shell'], record=b.record)]),
        steps=dict(cutoff=cut, shell=cut))
    fig, _ = plotting.plot_rpeee(combined, bm, section=('y', 5.))
    lines = caption_of(fig).split('\n')
    assert any(line.startswith('cutoff: rule=cu >= 0.4 %') for line in lines)
    assert any(line.startswith('shell: economic_parameters.revenue_factor=1') for line in lines)
    text = caption_of(fig)
    assert '{' not in text and 'x' * 50 not in text
    assert 'Full parameters: rpeee.record and the run record.' in text.replace('\n', ' ')
    check_common(fig)


def test_rpeee_long_caption_stays_below_the_axes():
    """Six combined steps: the caption must not overlap the axes, their tick labels or axis labels."""
    bm = make_block_model()
    cut = np.zeros(bm.n_cells, dtype=bool)
    cut[:10] = True
    names = ['cutoff', 'quality', 'shell', 'licence', 'topography', 'contiguity']
    parts = tuple(dict(steps=name, record=dict(step=name, rule=f'{name} rule', flag=True, value=1.5, note='a\nb'))
                  for name in names)
    combined = RPEEEResult(cut, dict(step='combined', operation='and', parts=parts),
                           steps={name: cut for name in names})
    fig, axes = plotting.plot_rpeee(combined, bm, section=('y', 5.))
    text = caption_of(fig)
    assert 'cutoff: rule=cutoff rule, flag=True, value=1.5, note=a b' in text   # string steps, bools, newlines
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    caption = next(t for t in fig.texts if t.get_gid() == plotting.CAPTION_GID)
    caption_top = caption.get_window_extent(renderer).y1
    axes_bottom = min(ax.get_tightbbox(renderer).y0 for ax in np.ravel(axes))
    assert caption_top <= axes_bottom
    title_tops = max(ax.title.get_window_extent(renderer).y1 for ax in np.ravel(axes))
    # equal-aspect panels need the compressed layout; 1.5 px allows for text bounding-box padding
    assert fig._suptitle.get_window_extent(renderer).y0 >= title_tops - 1.5
    check_common(fig)
