"""Resource-reporting helpers for GemPy (alpha).

Evidence and documentation helpers for preparing mineral-resource disclosures, with
a profile oriented to the PERC Reporting Standard 2021: confidence indicators,
extrapolation (clause 6.7) support, a run record, an economic-extraction test, an
unrounded resource statement and a Table 1 evidence index.

Not a compliance tool. Classification, every threshold and every disclosure remain
the Competent Person's decision; no default thresholds are shipped.

The modules imported eagerly here (``contracts``, ``extrapolation``, ``spacing``,
``geological_uncertainty``, and from Wave 2 ``indicators``, ``panels``,
``classification``, ``rpeee``, ``statement`` and ``plotting``) need core dependencies
only; optional dependencies (pandas, gstools, matplotlib, pyvista, gempy_probability)
are imported lazily inside functions. The constraining shell is exported from
``rpeee`` (``rpeee.compute_pit_shell``), and the presentation profile from
``standards.perc_2021`` (``format_statement``).
"""
from .contracts import (
    Category, ClassificationResult, DiagnosticsKeys, EvidenceItem, EvidenceKind, Report, RPEEEResult, StatementRow,
    clause_id, extra_id, table1_id, validate_item_id,
)
from .extrapolation import ExtrapolationReport, assess_extrapolation, max_distance_by_category, nearest_sample_distance
from .geological_uncertainty import DomainEnsemble, from_gempy_probability, run_perturbed_ensemble, surface_point_jitter
from .spacing import SpacingResult, hole_reference_points, local_spacing, nominal_spacing
# Wave 2 (Gate 2)
from .indicators import ConfidenceIndicators, LocalSpacingOptions, compute_indicators
from .panels import PanelIntervals, Panels, PanelScheme, build_panels, panel_intervals
from .classification import ClassificationCriteria, MajorityFilter, MinContiguousVolume, Rule, Smoothing, assign_categories
from . import rpeee
from .rpeee import (
    CutoffRule, QualitySpec, apply_cutoff, apply_quality_specs, below_topography, combine, depletion_mask, licence_mask,
    mask_from_mesh, mask_from_polygons, mask_from_surface, min_contiguous_volume,
)
from .statement import ResourceStatement, StatementDiff, StatementTotal, build_statement
from .report import ReportPaths, build_report
from .plotting import (
    CATEGORY_COLORS, figure_evidence, plot_categories_section, plot_extrapolation, plot_grade_tonnage,
    plot_panel_intervals, plot_rpeee, plot_swath,
)

__all__ = ['Category', 'ClassificationResult', 'DiagnosticsKeys', 'EvidenceItem', 'EvidenceKind', 'Report',
           'RPEEEResult', 'StatementRow', 'clause_id', 'extra_id', 'table1_id', 'validate_item_id',
           'ExtrapolationReport', 'assess_extrapolation', 'max_distance_by_category', 'nearest_sample_distance',
           'DomainEnsemble', 'from_gempy_probability', 'run_perturbed_ensemble', 'surface_point_jitter',
           'SpacingResult', 'hole_reference_points', 'local_spacing', 'nominal_spacing',
           # Wave 2
           'ConfidenceIndicators', 'LocalSpacingOptions', 'compute_indicators',
           'PanelIntervals', 'Panels', 'PanelScheme', 'build_panels', 'panel_intervals',
           'ClassificationCriteria', 'MajorityFilter', 'MinContiguousVolume', 'Rule', 'Smoothing', 'assign_categories',
           'rpeee', 'CutoffRule', 'QualitySpec', 'apply_cutoff', 'apply_quality_specs', 'combine',
           'mask_from_surface', 'below_topography', 'mask_from_mesh', 'mask_from_polygons', 'licence_mask',
           'depletion_mask', 'min_contiguous_volume',
           'ResourceStatement', 'StatementDiff', 'StatementTotal', 'build_statement',
           'CATEGORY_COLORS', 'figure_evidence', 'plot_categories_section', 'plot_extrapolation', 'plot_grade_tonnage',
           'plot_panel_intervals', 'plot_rpeee', 'plot_swath',
           'ReportPaths', 'build_report']
