"""Figures for resource-reporting evidence.

Not a compliance tool. These figures show what the software computed so that a
Competent Person (CP) can review it; they never state a verdict. Titles describe the
content only.

Every ``plot_*`` function builds a new matplotlib figure and returns ``(fig, axes)``.
matplotlib is imported lazily through ``require_matplotlib`` (pyvista through
``require_pyvista`` in ``to_pyvista_grid``), so importing this module needs core
dependencies only. The module never selects a backend and never calls ``show``.

Conventions:

* **Sections.** ``section=(axis, coordinate)`` with ``axis`` in ``'x'``, ``'y'``,
  ``'z'`` (or 0, 1, 2) and ``coordinate`` in m. The cell layer that holds the
  coordinate is drawn (``section_slice``); a coordinate outside the model extent
  raises ``ValueError``. The axes title states the layer centre actually drawn.
  Cells without modelled material (``BlockModel.domain_volume_fraction() == 0``, e.g.
  above topography) are left blank. A block model without ``volume_fraction`` is
  treated as fully modelled.
* **Samples** are an ``(n, 3)`` array or anything with an ``xyz`` attribute (such as
  ``ConditioningData``). In a section, samples inside the drawn cell layer are shown,
  or those within ``sample_window`` m of the layer centre when it is given.
* **Caption slot.** Every figure carries one ``Text`` artist with
  ``gid == CAPTION_GID`` at its bottom edge. It joins the user's ``caption``, the
  provenance of ``record`` (a ``RunRecord``-like object with ``title`` and
  ``metadata``, a mapping, or a string) and a short automatic description of the
  inputs (basis, weighting, cut-off rule ...). ``set_caption`` replaces it.
* **Evidence.** ``figure_evidence(fig, path)`` saves a figure and returns an
  ``EvidenceItem`` of kind ``figure`` under the item ID of the report the figure shows
  (``contracts.REPORT_ITEM_IDS``), ready for ``RunRecord.extend``.
* **Colours.** Categories use a fixed mapping (``CATEGORY_COLORS``): one blue ramp,
  dark to light from Measured to Inferred (the confidence order), grey for
  Unclassified. Legends always list all four ``Category.label`` entries.
* **Cut-off rule** of grade-tonnage curves is ``grade >= cut-off`` (as computed by
  ``property_estimation.tonnage``).

NaN-heavy inputs (empty swaths, all-NaN curves, panels without an interval) draw
what is finite and say in the caption how many values were left out; they do not
raise.
"""
from __future__ import annotations

import textwrap
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .contracts import (
    CATEGORY_ORDER, REPORT_ITEM_IDS, Category, ClassificationResult, EvidenceItem, EvidenceKind, RPEEEResult,
)

if TYPE_CHECKING:
    from gempy_plugins.property_estimation.block_model import BlockModel
    from gempy_plugins.property_estimation.tonnage import GradeTonnageCurve
    from gempy_plugins.property_estimation.validation import SwathResult
    from .extrapolation import ExtrapolationReport

__all__ = [
    'CAPTION_GID', 'CATEGORY_COLORS', 'SERIES_COLORS', 'SectionSlice', 'section_slice', 'set_caption',
    'figure_evidence', 'plot_swath', 'plot_extrapolation', 'plot_categories_section', 'plot_grade_tonnage',
    'plot_panel_intervals', 'plot_rpeee', 'to_pyvista_grid',
]

#: ``gid`` of the caption ``Text`` artist every figure carries.
CAPTION_GID = 'resource-reporting-caption'

#: Fixed category colours: one blue ramp (dark = most confident), grey for unclassified.
CATEGORY_COLORS: Mapping[Category, str] = {
    Category.MEASURED: '#0e3d7e',
    Category.INDICATED: '#2370cd',
    Category.INFERRED: '#84b9f3',
    Category.UNCLASSIFIED: '#bdbdbd',
}

#: Categorical series colours, assigned in this fixed order (never cycled).
SERIES_COLORS: Tuple[str, ...] = ('#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2',
                                  '#ec4647')

_SAMPLE_COLOR = '#191919'
_OTHER_MATERIAL_COLOR = '#e6e6e6'
_EXCLUDED_COLOR = '#bdbdbd'
_RETAINED_COLOR = SERIES_COLORS[0]
_ASSESSED_COLOR = SERIES_COLORS[0]
_EXTRAPOLATED_COLOR = SERIES_COLORS[1]
_TEXT_SECONDARY = '#666666'
_PRODUCT_COLORS = SERIES_COLORS[1:]   # products never share the 'Retained' colour

_CAPTION_CHARS_PER_INCH = 17    # formatting knob: caption wrap width per inch of figure (not a threshold)
_CAPTION_LINE_SPACING = 1.3     # formatting knob: caption line height as a multiple of its font size
_RPEEE_H_PAD_IN = 0.1           # formatting knob: plot_rpeee vertical layout padding, inches (matplotlib: 0.042)
_RECORD_VALUE_CHARS = 40        # formatting knob: longest text value shown in a caption
_RECORD_PAIRS_PER_STEP = 6      # formatting knob: settings shown per RPEEE step in a caption
_AXIS_NAMES = 'xyz'

# Report key in contracts.REPORT_ITEM_IDS of the report each figure shows.
_FIGURE_REPORT = {
    'swath': 'validation.SwathResult',
    'extrapolation': 'extrapolation.ExtrapolationReport',
    'categories': 'contracts.ClassificationResult',
    'grade_tonnage': 'tonnage.GradeTonnageCurve',
    'panel_intervals': 'indicators',
    'rpeee': 'contracts.RPEEEResult',
}


# ---------------------------------------------------------------------------
# lazy imports and shared helpers
# ---------------------------------------------------------------------------

def _plt():
    from gempy_plugins.optional_dependencies import require_matplotlib
    require_matplotlib()
    import matplotlib.pyplot as plt
    return plt


def _patch(color: str, label: str):
    from matplotlib.patches import Patch
    return Patch(facecolor=color, edgecolor='none', label=label)


def _per_cell(block_model: 'BlockModel', values, name: str) -> np.ndarray:
    array = np.asarray(values).reshape(-1)
    if array.size != block_model.n_cells:
        raise ValueError(f"{name} has {array.size} values; the block model has {block_model.n_cells} cells")
    return array


def _material(block_model: 'BlockModel') -> np.ndarray:
    """True where the cell holds modelled material (all cells without ``volume_fraction``)."""
    if not block_model.volume_fraction:
        return np.ones(block_model.n_cells, dtype=bool)
    fraction = np.asarray(block_model.domain_volume_fraction(), dtype=float)
    return np.isfinite(fraction) & (fraction > 0)


def _sample_xyz(samples) -> np.ndarray:
    if samples is None:
        return np.empty((0, 3))
    xyz = getattr(samples, 'xyz', samples)
    xyz = np.asarray(xyz, dtype=float)
    if xyz.size == 0:
        return np.empty((0, 3))
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"samples must be (n, 3) coordinates or have an xyz attribute; got shape {xyz.shape}")
    return xyz[np.all(np.isfinite(xyz), axis=1)]


def _fmt(value) -> str:
    if value is None:
        return 'n/a'
    if isinstance(value, (float, np.floating)):
        return 'NaN' if not np.isfinite(value) else f"{float(value):.4g}"
    return str(value)


# ---------------------------------------------------------------------------
# sections
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SectionSlice:
    """Where a section cuts the block model (see ``section_slice``)."""
    axis: int                                   # axis normal to the section (0=x, 1=y, 2=z)
    index: int                                  # cell layer along ``axis``
    coordinate: float                           # m, centre of the drawn layer
    thickness: float                            # m, cell size along ``axis``
    h_axis: int                                 # model axis drawn horizontally
    v_axis: int                                 # model axis drawn vertically
    extent: Tuple[float, float, float, float]   # (h_min, h_max, v_min, v_max) for imshow

    @property
    def label(self) -> str:
        return f"section {_AXIS_NAMES[self.axis]} = {self.coordinate:.4g} m"


def _resolve_section(block_model: 'BlockModel', section) -> SectionSlice:
    if isinstance(section, SectionSlice):
        section = (section.axis, section.coordinate)
    if isinstance(section, Mapping):
        section = (section.get('axis'), section.get('coordinate'))
    try:
        axis, coordinate = section
    except (TypeError, ValueError):
        raise ValueError("section must be (axis, coordinate), e.g. ('y', 150.0)") from None
    if isinstance(axis, str):
        if axis.lower() not in ('x', 'y', 'z'):
            raise ValueError(f"section axis must be 'x', 'y' or 'z', got {axis!r}")
        axis = _AXIS_NAMES.index(axis.lower())
    if isinstance(axis, bool) or axis not in (0, 1, 2):
        raise ValueError(f"section axis must be 'x', 'y', 'z' or 0, 1, 2, got {axis!r}")
    axis = int(axis)
    coordinate = float(coordinate)
    lo, hi = float(block_model.extent[2 * axis]), float(block_model.extent[2 * axis + 1])
    if not np.isfinite(coordinate) or coordinate < lo or coordinate > hi:
        raise ValueError(f"section coordinate {coordinate!r} is outside the model extent [{lo}, {hi}] along "
                         f"{_AXIS_NAMES[axis]}")
    n = int(block_model.resolution[axis])
    size = (hi - lo) / n
    index = int(np.clip(np.floor((coordinate - lo) / size), 0, n - 1))
    h_axis, v_axis = [a for a in (0, 1, 2) if a != axis]
    extent = (float(block_model.extent[2 * h_axis]), float(block_model.extent[2 * h_axis + 1]),
              float(block_model.extent[2 * v_axis]), float(block_model.extent[2 * v_axis + 1]))
    return SectionSlice(axis=axis, index=index, coordinate=lo + size * (index + .5), thickness=size,
                        h_axis=h_axis, v_axis=v_axis, extent=extent)


def section_slice(block_model: 'BlockModel', values, section) -> Tuple[np.ndarray, SectionSlice]:
    """2-D slice of a flat per-cell array, oriented for ``imshow(..., origin='lower', extent=s.extent)``.

    Returns ``(array, s)``: ``array[j, i]`` is the cell at index ``i`` along
    ``s.h_axis`` and ``j`` along ``s.v_axis`` in layer ``s.index`` of ``s.axis``.
    """
    s = _resolve_section(block_model, section)
    cube = block_model.reshape(_per_cell(block_model, values, 'values'))
    return np.take(cube, s.index, axis=s.axis).T, s


def _samples_in_section(xyz: np.ndarray, s: SectionSlice, sample_window: Optional[float]) -> np.ndarray:
    if sample_window is None:
        half = s.thickness / 2.
    else:
        half = float(sample_window)
        if not np.isfinite(half) or half < 0:
            raise ValueError("sample_window must be a non-negative distance in m")
    keep = np.abs(xyz[:, s.axis] - s.coordinate) <= half
    return xyz[keep]


def _label_axes(ax, h_axis: int, v_axis: int) -> None:
    ax.set_xlabel(f"{_AXIS_NAMES[h_axis]} (m)")
    ax.set_ylabel(f"{_AXIS_NAMES[v_axis]} (m)")


def _show_classes(ax, array: np.ndarray, colors: Sequence[str], extent, aspect: str):
    """``array`` holds class indices 0..len(colors)-1 and NaN for blank cells."""
    from matplotlib.colors import BoundaryNorm, ListedColormap
    cmap = ListedColormap(list(colors))
    norm = BoundaryNorm(np.arange(len(colors) + 1) - .5, len(colors))
    return ax.imshow(np.ma.masked_invalid(np.asarray(array, dtype=float)), origin='lower', extent=extent,
                     cmap=cmap, norm=norm, interpolation='nearest', aspect=aspect)


def _scatter_samples(ax, xy: np.ndarray, label: str):
    return ax.scatter(xy[:, 0], xy[:, 1], s=10, c=_SAMPLE_COLOR, marker='o', linewidths=0, label=label, zorder=3)


# ---------------------------------------------------------------------------
# caption slot and evidence
# ---------------------------------------------------------------------------

def _provenance(record) -> Optional[str]:
    if record is None:
        return None
    if isinstance(record, str):
        return record.strip() or None
    if isinstance(record, Mapping):
        meta = record
        title = record.get('title')
    else:
        meta = getattr(record, 'metadata', None) or {}
        title = getattr(record, 'title', None)
    parts = []
    if title:
        parts.append(f"run record '{title}'")
    for key in ('run_id', 'id', 'created_utc'):
        if meta.get(key) is not None:
            parts.append(f"{key} {meta[key]}")
    return ', '.join(parts) or None


def set_caption(fig, text: str):
    """Write ``text`` into the figure's caption slot (created if missing) and make room for it."""
    width = max(20, int(fig.get_figwidth() * _CAPTION_CHARS_PER_INCH))
    wrapped = '\n'.join(textwrap.fill(part, width) for part in str(text).split('\n'))
    artist = next((t for t in fig.texts if t.get_gid() == CAPTION_GID), None)
    if artist is None:
        artist = fig.text(0.01, 0.005, '', ha='left', va='bottom', fontsize=7, color=_TEXT_SECONDARY,
                          gid=CAPTION_GID)
    artist.set_text(wrapped)
    n_lines = wrapped.count('\n') + 1
    # Height of the drawn caption as a figure fraction (font size in points, 72 points per inch),
    # plus one spare line, so the axes and their tick labels sit above it.
    line = artist.get_fontsize() * _CAPTION_LINE_SPACING / 72. / fig.get_figheight()
    bottom = min(.6, line * (n_lines + 1) + .005)
    engine = fig.get_layout_engine()
    if engine is not None and hasattr(engine, 'set') and 'rect' in getattr(engine, 'get', lambda: {})():
        engine.set(rect=(0, bottom, 1, 1 - bottom))
    else:
        fig.subplots_adjust(bottom=max(fig.subplotpars.bottom, bottom + .06))
    info = getattr(fig, '_resource_reporting', None)
    if info is not None:
        info['caption'] = str(text)
    return artist


def _finish(fig, kind: str, caption: Optional[str], record, details: Sequence[str]):
    parts = [p for p in (caption, _provenance(record)) if p]
    parts += [d for d in details if d]
    parts.append('Evidence figure for review by the Competent Person; no threshold is applied by the plot.')
    report_key = _FIGURE_REPORT[kind]
    fig._resource_reporting = dict(kind=kind, report=report_key, item_id=REPORT_ITEM_IDS[report_key][0])
    set_caption(fig, '\n'.join(parts))


def figure_evidence(fig, path: str, *, summary: Optional[str] = None, **savefig_kwargs) -> EvidenceItem:
    """Save ``fig`` to ``path`` and return an ``EvidenceItem`` (kind ``figure``) for a ``RunRecord``.

    The item ID is the first ID of the report the figure shows
    (``contracts.REPORT_ITEM_IDS``); ``fig`` must come from a ``plot_*`` function of
    this module.
    """
    info = getattr(fig, '_resource_reporting', None)
    if info is None:
        raise ValueError("fig was not produced by gempy_plugins.resource_reporting.plotting")
    fig.savefig(path, **savefig_kwargs)
    summary = summary or f"Figure of the {info['report']} result."
    return EvidenceItem(info['item_id'], EvidenceKind.FIGURE, summary,
                        dict(figure=info['kind'], report=info['report'], caption=info.get('caption')),
                        artefacts=(str(path),))


# ---------------------------------------------------------------------------
# swath
# ---------------------------------------------------------------------------

def plot_swath(swath: 'SwathResult', *, unit: Optional[str] = None, caption: Optional[str] = None, record=None,
               figsize: Optional[Tuple[float, float]] = None):
    """Swath plot: estimate and sample means per slice (top) and sample counts (bottom).

    Two stacked axes share the slice axis (no second y-scale). Sample means are
    drawn with markers so isolated slices between empty ones stay visible.
    Returns ``(fig, (ax_mean, ax_count))``.
    """
    plt = _plt()
    centers = np.asarray(swath.centers, dtype=float).reshape(-1)
    estimate = np.asarray(swath.estimate_mean, dtype=float).reshape(-1)
    sample = np.asarray(swath.sample_mean, dtype=float).reshape(-1)
    counts = np.asarray(swath.n_samples, dtype=float).reshape(-1)
    if not (len(centers) == len(estimate) == len(sample) == len(counts)):
        raise ValueError("swath arrays (centers, estimate_mean, sample_mean, n_samples) differ in length")
    meta = dict(swath.metadata or {})
    variable = meta.get('variable') or 'value'
    axis_name = _AXIS_NAMES[swath.axis] if swath.axis in (0, 1, 2) else str(swath.axis)
    width = meta.get('width')
    if width is None:
        width = float(np.nanmin(np.diff(centers))) if len(centers) > 1 else 1.
    fig, (ax_mean, ax_count) = plt.subplots(2, 1, sharex=True, figsize=figsize, layout='constrained',
                                            gridspec_kw=dict(height_ratios=(3, 1)))
    ax_mean.plot(centers, estimate, color=SERIES_COLORS[0], linewidth=2, marker='o', markersize=4,
                 label='Estimate mean')
    ax_mean.plot(centers, sample, color=SERIES_COLORS[1], linewidth=1, linestyle='--', marker='s', markersize=6,
                 label='Sample mean')
    ax_mean.set_ylabel(f"{variable} ({unit})" if unit else variable)
    ax_mean.set_title(f"Swath means of {variable} along {axis_name}")
    ax_mean.legend(loc='best', fontsize=8, frameon=False)
    ax_mean.grid(True, color='#e6e6e6', linewidth=.5)
    ax_count.bar(centers, np.nan_to_num(counts), width=.9 * float(width), color=_EXCLUDED_COLOR,
                 label='Samples per swath')
    ax_count.set_ylabel('samples')
    ax_count.set_xlabel(f"{axis_name} (m), swath width {_fmt(width)} m")
    n_empty_est = int(np.sum(~np.isfinite(estimate)))
    n_empty_sample = int(np.sum(~np.isfinite(sample)))
    details = [f"estimate weighting: {meta.get('weighting', 'n/a')}",
               f"sample weighting: {meta.get('sample_weighting', 'n/a')}",
               f"{len(centers)} swaths; {n_empty_est} without estimate, {n_empty_sample} without samples"]
    if meta.get('n_cells_missing_density'):
        details.append(f"{meta['n_cells_missing_density']} cells left out for missing density")
    _finish(fig, 'swath', caption, record, details)
    return fig, (ax_mean, ax_count)


# ---------------------------------------------------------------------------
# extrapolation (clause 6.7 diagram)
# ---------------------------------------------------------------------------

def plot_extrapolation(report: 'ExtrapolationReport', block_model: 'BlockModel', samples, *, section,
                       mask: np.ndarray, sample_window: Optional[float] = None,
                       show_threshold: bool = True, aspect: str = 'equal', caption: Optional[str] = None,
                       record=None, figsize: Optional[Tuple[float, float]] = None):
    """Plan view and section of the samples and of the extrapolated part of the assessed cells.

    Cell classes: *extrapolated* (``report.extrapolated_mask``), *assessed, not
    extrapolated* (``mask`` minus extrapolated) and *other modelled material*. ``mask``
    is required: it is the mask given to ``assess_extrapolation`` (for the clause 6.7
    figure, the Inferred cells after the economic-extraction test). Without it the
    assessed resource cannot be told apart from other material; ``ExtrapolationReport``
    does not store the mask, so the caller passes the same one again. The plan view
    collapses z by taking the strongest class in each column (a column with any
    extrapolated cell shows as extrapolated) and shows every sample at its x, y. With
    the Euclidean distance basis, ``show_threshold`` draws circles of the threshold
    distance around each sample in plan (the plan footprint within which a cell can be
    within the threshold at some depth). Returns ``(fig, (ax_plan, ax_section))``.
    """
    plt = _plt()
    extrapolated = _per_cell(block_model, report.extrapolated_mask, 'report.extrapolated_mask').astype(bool)
    if mask is None:
        raise ValueError("mask is required: pass the mask given to assess_extrapolation (for the clause 6.7 "
                         "figure, the Inferred cells after the economic-extraction test)")
    assessed = _per_cell(block_model, mask, 'mask').astype(bool)
    material = _material(block_model)
    # class codes: 0 blank, 1 other material, 2 assessed not extrapolated, 3 extrapolated
    classes = np.where(material, 1, 0)
    classes = np.where(assessed, 2, classes)
    classes = np.where(extrapolated, 3, classes)
    colors = (_OTHER_MATERIAL_COLOR, _ASSESSED_COLOR, _EXTRAPOLATED_COLOR)

    def display(array):
        out = np.asarray(array, dtype=float) - 1.
        out[out < 0] = np.nan
        return out

    xyz = _sample_xyz(samples)
    s = _resolve_section(block_model, section)
    fig, (ax_plan, ax_sec) = plt.subplots(1, 2, figsize=figsize or (11, 5.5), layout='constrained')

    plan = block_model.reshape(classes).max(axis=2).T
    extent_xy = tuple(float(v) for v in block_model.extent[:4])
    _show_classes(ax_plan, display(plan), colors, extent_xy, aspect)
    if len(xyz):
        _scatter_samples(ax_plan, xyz[:, :2], 'Samples')
    threshold = (report.metadata or {}).get('threshold_distance_m')
    euclidean = (report.metadata or {}).get('distance', 'euclidean') == 'euclidean'
    threshold_drawn = False
    if (show_threshold and report.basis == 'distance' and euclidean and threshold is not None
            and np.isfinite(threshold) and len(xyz)):
        from matplotlib.collections import PatchCollection
        from matplotlib.patches import Circle
        circles = [Circle((x, y), float(threshold)) for x, y in np.unique(xyz[:, :2], axis=0)]
        ax_plan.add_collection(PatchCollection(circles, facecolor='none', edgecolor=_TEXT_SECONDARY,
                                               linewidth=.5, linestyle=':', alpha=.6,
                                               gid='extrapolation-threshold'))
        ax_plan.set_xlim(extent_xy[0], extent_xy[1])
        ax_plan.set_ylim(extent_xy[2], extent_xy[3])
        threshold_drawn = True
    if s.axis != 2:
        coords = (extent_xy[0], extent_xy[1]) if s.axis == 1 else (extent_xy[2], extent_xy[3])
        if s.axis == 1:
            ax_plan.plot(coords, (s.coordinate, s.coordinate), color=_SAMPLE_COLOR, linewidth=1, linestyle='--')
        else:
            ax_plan.plot((s.coordinate, s.coordinate), coords, color=_SAMPLE_COLOR, linewidth=1, linestyle='--')
    ax_plan.set_title('Plan view (strongest class per z column)')
    _label_axes(ax_plan, 0, 1)

    array, _ = section_slice(block_model, classes, s)
    _show_classes(ax_sec, display(array), colors, s.extent, aspect)
    in_section = _samples_in_section(xyz, s, sample_window)
    if len(in_section):
        _scatter_samples(ax_sec, in_section[:, [s.h_axis, s.v_axis]], 'Samples')
    ax_sec.set_title(s.label.capitalize())
    _label_axes(ax_sec, s.h_axis, s.v_axis)

    handles = [_patch(_EXTRAPOLATED_COLOR, 'Extrapolated'), _patch(_ASSESSED_COLOR, 'Assessed, not extrapolated'),
               _patch(_OTHER_MATERIAL_COLOR, 'Other modelled material')]
    from matplotlib.lines import Line2D
    handles.append(Line2D([], [], color=_SAMPLE_COLOR, marker='o', linestyle='none', markersize=4, label='Samples'))
    if threshold_drawn:
        handles.append(Line2D([], [], color=_TEXT_SECONDARY, linestyle=':', label='Threshold distance (plan)'))
    ax_sec.legend(handles=handles, loc='upper left', bbox_to_anchor=(1.01, 1.), fontsize=8, frameon=False)
    fig.suptitle(f"Extrapolated cells on the '{report.basis}' basis")

    meta = report.metadata or {}
    share = report.proportion_tonnes
    details = [report.basis_text,
               f"factor {_fmt(report.factor)}, nominal spacing {_fmt(report.nominal_spacing)} m, "
               f"threshold {_fmt(threshold)} m ({meta.get('distance', 'euclidean')})",
               f"extrapolated share of mask tonnes {'undefined' if not np.isfinite(share) else f'{100 * share:.1f}%'}"
               f", max nearest-sample distance {_fmt(meta.get('max_distance_extrapolated_m'))} m over the "
               f"extrapolated cells ({_fmt(report.max_distance)} m over the assessed mask)",
               f"section samples within {_fmt(s.thickness / 2 if sample_window is None else sample_window)} m "
               f"of the section"]
    _finish(fig, 'extrapolation', caption, record, details)
    return fig, (ax_plan, ax_sec)


# ---------------------------------------------------------------------------
# categories
# ---------------------------------------------------------------------------

def plot_categories_section(classification: ClassificationResult, block_model: 'BlockModel', *, section,
                            samples=None, sample_window: Optional[float] = None, aspect: str = 'equal',
                            caption: Optional[str] = None, record=None,
                            figsize: Optional[Tuple[float, float]] = None):
    """Section through the per-cell categories with fixed colours (``CATEGORY_COLORS``).

    The legend always lists the four ``Category.label`` entries in reporting order.
    Cells without modelled material are blank. Returns ``(fig, ax)``.
    """
    plt = _plt()
    codes = _per_cell(block_model, classification.category, 'classification.category').astype(float)
    codes[~_material(block_model)] = np.nan
    array, s = section_slice(block_model, codes, section)
    colors = [CATEGORY_COLORS[Category.from_code(code)] for code in range(len(CATEGORY_ORDER))]
    fig, ax = plt.subplots(figsize=figsize, layout='constrained')
    _show_classes(ax, array, colors, s.extent, aspect)
    in_section = _samples_in_section(_sample_xyz(samples), s, sample_window)
    if len(in_section):
        _scatter_samples(ax, in_section[:, [s.h_axis, s.v_axis]], 'Samples')
    handles = [_patch(CATEGORY_COLORS[c], c.label) for c in CATEGORY_ORDER]
    ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(1.01, 1.), fontsize=8, frameon=False)
    ax.set_title(f"Categories under convention '{classification.convention_label}', {s.label}")
    _label_axes(ax, s.h_axis, s.v_axis)
    counts = classification.counts()
    details = ['cells per category (whole model): '
               + ', '.join(f"{c.label} {counts[c]}" for c in CATEGORY_ORDER)]
    _finish(fig, 'categories', caption, record, details)
    return fig, ax


# ---------------------------------------------------------------------------
# grade-tonnage
# ---------------------------------------------------------------------------

def plot_grade_tonnage(curves: Union['GradeTonnageCurve', Sequence['GradeTonnageCurve']], *,
                       labels: Optional[Sequence[str]] = None, caption: Optional[str] = None, record=None,
                       figsize: Optional[Tuple[float, float]] = None):
    """Tonnes (top) and mean grade (bottom) above cut-off, on stacked axes sharing the cut-off axis.

    A curve from realizations (``(n_real, k)`` arrays) is drawn as its mean with a
    min-max band over realizations; a curve from an estimate as one line. At most
    ``len(SERIES_COLORS)`` curves; curves must share one grade unit. Returns
    ``(fig, (ax_tonnes, ax_grade))``.
    """
    plt = _plt()
    curves = [curves] if hasattr(curves, 'cutoffs') else list(curves)
    if not curves:
        raise ValueError("no grade-tonnage curve to plot")
    if len(curves) > len(SERIES_COLORS):
        raise ValueError(f"at most {len(SERIES_COLORS)} curves per figure; plot further curves in another figure")
    if labels is not None and len(labels) != len(curves):
        raise ValueError("labels must have one entry per curve")
    units = {(c.metadata or {}).get('unit') for c in curves}
    if len(units) > 1:
        raise ValueError(f"curves have different grade units {sorted(map(str, units))}; plot them separately")
    unit = units.pop()
    bases = {(c.metadata or {}).get('density_basis') for c in curves}
    basis = bases.pop() if len(bases) == 1 else 'mixed'
    variables = sorted({c.variable for c in curves})

    fig, (ax_t, ax_g) = plt.subplots(2, 1, sharex=True, figsize=figsize, layout='constrained')
    n_missing = 0
    for i, curve in enumerate(curves):
        color = SERIES_COLORS[i]
        meta = curve.metadata or {}
        label = labels[i] if labels is not None else (
            f"{curve.variable} ({curve.source})" + (f", domain {meta['domain']}" if meta.get('domain') else ''))
        cutoffs = np.asarray(curve.cutoffs, dtype=float).reshape(-1)
        tonnes = np.asarray(curve.tonnes, dtype=float)
        grade = np.asarray(curve.grade, dtype=float)
        if tonnes.shape != grade.shape or tonnes.shape[-1] != len(cutoffs):
            raise ValueError(f"curve {label!r}: tonnes, grade and cutoffs do not match")
        n_missing += int(np.sum(~np.isfinite(tonnes))) + int(np.sum(~np.isfinite(grade)))
        if tonnes.ndim == 2:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)   # all-NaN columns give NaN
                bands = [(ax_t, tonnes.mean(axis=0), tonnes.min(axis=0), tonnes.max(axis=0)),
                         (ax_g, np.nanmean(grade, axis=0), np.nanmin(grade, axis=0), np.nanmax(grade, axis=0))]
            for ax, mean, lo, hi in bands:
                ax.fill_between(cutoffs, lo, hi, color=color, alpha=.2, linewidth=0,
                                label=f"{label}: min-max over {tonnes.shape[0]} realizations")
                ax.plot(cutoffs, mean, color=color, linewidth=2, marker='o', markersize=3, label=f"{label}: mean")
        else:
            ax_t.plot(cutoffs, tonnes, color=color, linewidth=2, marker='o', markersize=3, label=label)
            ax_g.plot(cutoffs, grade, color=color, linewidth=2, marker='o', markersize=3, label=label)
    unit_text = f" ({unit})" if unit else ''
    ax_t.set_ylabel(f"tonnes above cut-off (t, {basis})")
    ax_g.set_ylabel(f"mean grade above cut-off{unit_text}")
    ax_g.set_xlabel(f"cut-off{unit_text}, grade >= cut-off")
    ax_t.set_title(f"Grade-tonnage curve of {', '.join(variables)}")
    for ax in (ax_t, ax_g):
        ax.grid(True, color='#e6e6e6', linewidth=.5)
    ax_t.legend(loc='best', fontsize=8, frameon=False)
    details = ['cut-off rule: grade >= cut-off']
    notes = sorted({(c.metadata or {}).get('note') or (c.metadata or {}).get('support_note') or '' for c in curves})
    details += [n for n in notes if n]
    if n_missing:
        details.append(f"{n_missing} non-finite tonnes/grade values not drawn")
    _finish(fig, 'grade_tonnage', caption, record, details)
    return fig, (ax_t, ax_g)


# ---------------------------------------------------------------------------
# panel intervals
# ---------------------------------------------------------------------------

def _get(obj, name: str):
    value = obj.get(name) if isinstance(obj, Mapping) else getattr(obj, name, None)
    if value is None:
        raise ValueError(f"panels must provide '{name}' (attribute or mapping key)")
    return np.asarray(value, dtype=float).reshape(-1)


def plot_panel_intervals(panels, *, truth: Optional[np.ndarray] = None, category: Optional[np.ndarray] = None,
                         variable: Optional[str] = None, unit: Optional[str] = None, caption: Optional[str] = None,
                         record=None, figsize: Optional[Tuple[float, float]] = None):
    """Panel means with their intervals, panels sorted by mean.

    ``panels`` provides ``mean``, ``lo`` and ``hi`` (1-D, one value per panel) as
    attributes or mapping keys, and optionally the interval ``level`` (attribute or
    key, as on ``panels.PanelIntervals``; else ``metadata['level']``), shown when
    present. Panels with a non-finite mean are left out and counted in the caption;
    a panel with a non-finite bound is drawn without its interval. ``truth``
    (one value per panel, e.g. a synthetic truth) adds markers; ``category`` (codes)
    colours the panels with ``CATEGORY_COLORS``. Returns ``(fig, ax)``.
    """
    plt = _plt()
    mean, lo, hi = _get(panels, 'mean'), _get(panels, 'lo'), _get(panels, 'hi')
    if not (len(mean) == len(lo) == len(hi)):
        raise ValueError("panels mean, lo and hi differ in length")
    n = len(mean)
    truth = None if truth is None else np.asarray(truth, dtype=float).reshape(-1)
    codes = None if category is None else np.asarray(category).reshape(-1).astype(int)
    for name, extra in (('truth', truth), ('category', codes)):
        if extra is not None and len(extra) != n:
            raise ValueError(f"{name} has {len(extra)} values for {n} panels")
    meta = panels.get('metadata', {}) if isinstance(panels, Mapping) else getattr(panels, 'metadata', {}) or {}

    shown = np.flatnonzero(np.isfinite(mean))
    order = shown[np.argsort(mean[shown], kind='stable')]
    rank = np.arange(len(order))
    m, l, h = mean[order], lo[order], hi[order]
    bounded = np.isfinite(l) & np.isfinite(h)
    yerr = np.vstack([np.where(bounded, np.maximum(m - l, 0), 0), np.where(bounded, np.maximum(h - m, 0), 0)])

    fig, ax = plt.subplots(figsize=figsize, layout='constrained')
    groups = [(None, np.ones(len(order), dtype=bool), SERIES_COLORS[0], 'Panel mean and interval')]
    if codes is not None:
        groups = [(c, codes[order] == c.code, CATEGORY_COLORS[c], c.label) for c in CATEGORY_ORDER]
    handles = []
    for _, sel, color, label in groups:
        if codes is not None and not sel.any():
            continue
        handles.append(ax.errorbar(rank[sel], m[sel], yerr=yerr[:, sel], fmt='o', markersize=3, color=color, ecolor=color,
                    elinewidth=1, capsize=0, label=label))
    details = [f"{n} panels; {n - len(order)} without a finite mean left out; "
               f"{int(np.sum(~bounded))} drawn without an interval"]
    level = panels.get('level') if isinstance(panels, Mapping) else getattr(panels, 'level', None)
    level = meta.get('level') if level is None else level
    if level is not None:
        details.append(f"interval level {_fmt(level)}")
    if truth is not None:
        t = truth[order]
        truth_handle = ax.scatter(rank, t, marker='x', s=16, color=_SAMPLE_COLOR, linewidths=1, label='Truth',
                                  zorder=3)
        check = bounded & np.isfinite(t)
        inside = int(np.sum((t[check] >= l[check]) & (t[check] <= h[check])))
        details.append(f"truth inside interval for {inside} of {int(check.sum())} panels")
    if codes is not None:   # every category is listed, also those without panels
        handles = [_patch(CATEGORY_COLORS[c], c.label) for c in CATEGORY_ORDER]
    if truth is not None:
        handles.append(truth_handle)
    ax.legend(handles=handles, fontsize=8, frameon=False, loc='best')
    name = variable or meta.get('variable') or 'panel value'
    ax.set_ylabel(f"{name} ({unit})" if unit else name)
    ax.set_xlabel('panel rank (sorted by mean)')
    ax.set_title(f"Panel means and intervals of {name}")
    ax.grid(True, color='#e6e6e6', linewidth=.5)
    _finish(fig, 'panel_intervals', caption, record, details)
    return fig, ax


# ---------------------------------------------------------------------------
# RPEEE
# ---------------------------------------------------------------------------

def _scalar_pairs(record: Mapping[str, Any], prefix: str = '') -> List[str]:
    """Short ``key=value`` pairs of a record's scalars, one nested mapping level deep."""
    pairs: List[str] = []
    for key, value in record.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping) and not prefix:
            pairs += _scalar_pairs(value, prefix=f"{key}.")
        elif value is None:
            continue
        elif isinstance(value, (bool, np.bool_)):
            pairs.append(f"{name}={bool(value)}")
        elif isinstance(value, (int, float, np.integer, np.floating)):
            pairs.append(f"{name}={_fmt(value)}")
        elif isinstance(value, str) and len(value) <= _RECORD_VALUE_CHARS and key != 'step':
            pairs.append(f"{name}={' '.join(value.split())}")
    return pairs


def _record_summary(record: Mapping[str, Any]) -> List[str]:
    """Readable caption lines for an RPEEE record: one line per step with its short settings."""
    record = record if isinstance(record, Mapping) else {}
    parts = record.get('parts')
    if record.get('operation') and isinstance(parts, (list, tuple)):
        entries = []
        for part in parts:
            if not isinstance(part, Mapping):
                continue
            steps = part.get('steps') or []
            steps = [steps] if isinstance(steps, str) else list(steps)
            entries.append((', '.join(map(str, steps)) or 'step', part.get('record') or {}))
    else:
        entries = [(str(record.get('step') or 'settings'), record)]
    lines = []
    for name, rec in entries:
        pairs = _scalar_pairs(rec if isinstance(rec, Mapping) else {})
        shown = pairs[:_RECORD_PAIRS_PER_STEP]
        more = f" (+{len(pairs) - len(shown)} more)" if len(pairs) > len(shown) else ''
        lines.append(f"{' '.join(name.split())}: {', '.join(shown) or 'see the record'}{more}")
    lines.append('Full parameters: rpeee.record and the run record.')
    return lines


def plot_rpeee(rpeee: RPEEEResult, block_model: 'BlockModel', *, section, show_steps: bool = True,
               aspect: str = 'equal', caption: Optional[str] = None, record=None,
               figsize: Optional[Tuple[float, float]] = None):
    """Section of the cells retained by the economic-extraction test, with one panel per step.

    The first panel is ``rpeee.mask`` (all steps combined); with ``show_steps`` one
    panel follows per entry of ``rpeee.steps`` (in order), and one for
    ``rpeee.product_id`` when present (product per retained cell, named from
    ``rpeee.record['products']``, else ``'Product <id>'``). Cells without modelled
    material are blank. Returns ``(fig, axes)`` (1-D array).
    """
    plt = _plt()
    panels: List[Tuple[str, np.ndarray]] = [('All steps combined', _per_cell(block_model, rpeee.mask, 'rpeee.mask'))]
    if show_steps:
        panels += [(f"Step '{name}'", _per_cell(block_model, step, f"step {name!r}")) for name, step in rpeee.steps.items()]
    product = None if rpeee.product_id is None else _per_cell(block_model, rpeee.product_id, 'rpeee.product_id')
    n_panels = len(panels) + (product is not None)
    # Equal-aspect panels need the compressed layout: constrained layout reserves the suptitle's space
    # before the aspect adjustment moves the axes, and the suptitle then overlaps the panel titles.
    layout = 'compressed' if aspect == 'equal' else 'constrained'
    fig, axes = plt.subplots(1, n_panels, figsize=figsize or (1 + 3.5 * n_panels, 4.5), layout=layout,
                             squeeze=False)
    fig.get_layout_engine().set(h_pad=_RPEEE_H_PAD_IN)   # room between the suptitle and larger (e.g. seaborn talk) titles
    axes = axes[0]
    material = _material(block_model)
    s = None
    for ax, (title, passed) in zip(axes, panels):
        classes = np.where(np.asarray(passed, dtype=bool), 1., 0.)
        classes[~material] = np.nan
        array, s = section_slice(block_model, classes, section)
        _show_classes(ax, array, (_EXCLUDED_COLOR, _RETAINED_COLOR), s.extent, aspect)
        ax.set_title(title)
        _label_axes(ax, s.h_axis, s.v_axis)
    handles = [_patch(_RETAINED_COLOR, 'Retained'), _patch(_EXCLUDED_COLOR, 'Excluded')]
    if product is not None:
        ids = np.asarray(product, dtype=float)
        n_products = int(np.nanmax(ids)) + 1 if np.any(ids >= 0) else 0
        if n_products > len(_PRODUCT_COLORS):
            raise ValueError(f"at most {len(_PRODUCT_COLORS)} products can be drawn")
        classes = np.where(ids >= 0, ids + 1, 0.)
        classes[~material] = np.nan
        array, s = section_slice(block_model, classes, section)
        _show_classes(axes[-1], array, (_EXCLUDED_COLOR,) + _PRODUCT_COLORS[:max(n_products, 1)], s.extent, aspect)
        axes[-1].set_title('Product per cell')
        _label_axes(axes[-1], s.h_axis, s.v_axis)
        names = rpeee.record.get('products') if isinstance(rpeee.record, Mapping) else None
        names = list(names or [])
        handles += [_patch(_PRODUCT_COLORS[k], str(names[k]) if k < len(names) and names[k] else f"Product {k}")
                    for k in range(n_products)]
    axes[-1].legend(handles=handles, loc='upper left', bbox_to_anchor=(1.01, 1.), fontsize=8, frameon=False)
    fig.suptitle(f"Economic-extraction test, {s.label}")
    mask = np.asarray(rpeee.mask, dtype=bool)
    details = [f"{int(mask.sum())} of {mask.size} cells retained (whole model)",
               f"steps in order: {', '.join(rpeee.steps) or '(single mask)'}",
               *_record_summary(rpeee.record)]
    _finish(fig, 'rpeee', caption, record, details)
    return fig, axes


# ---------------------------------------------------------------------------
# optional 3-D grid (pyvista)
# ---------------------------------------------------------------------------

def to_pyvista_grid(block_model: 'BlockModel', arrays: Mapping[str, np.ndarray]):
    """``pyvista.ImageData`` of the block model with ``arrays`` (flat per-cell) as cell data.

    Our flat order is C over ``(nx, ny, nz)`` (z fastest); pyvista orders cells with x
    fastest, so values are reordered (``reshape(resolution).ravel(order='F')``). Plot
    categories with, e.g., ``grid.plot(scalars='category', cmap=[CATEGORY_COLORS[...]])``
    (not called here, so no rendering window is opened).
    """
    from gempy_plugins.optional_dependencies import require_pyvista
    pv = require_pyvista()
    resolution = tuple(int(n) for n in block_model.resolution)
    extent = np.asarray(block_model.extent, dtype=float)
    spacing = (extent[1::2] - extent[::2]) / np.asarray(resolution)
    grid = pv.ImageData(dimensions=tuple(n + 1 for n in resolution), spacing=tuple(spacing),
                        origin=tuple(extent[::2]))
    for name, values in arrays.items():
        grid.cell_data[name] = block_model.reshape(_per_cell(block_model, values, name)).ravel(order='F')
    return grid
