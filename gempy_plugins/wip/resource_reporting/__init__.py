"""Resource-reporting helpers for GemPy (wip, unstable API).

Evidence and documentation helpers for preparing mineral-resource disclosures, with
a profile oriented to the PERC Reporting Standard 2021: confidence indicators,
extrapolation (clause 6.7) support, a run record, an economic-extraction test, an
unrounded resource statement and a Table 1 evidence index.

Not a compliance tool. Classification, every threshold and every disclosure remain
the Competent Person's decision; no default thresholds are shipped.

The modules imported eagerly here (``contracts``, ``extrapolation``, ``spacing``,
``geological_uncertainty``) need core dependencies only; optional dependencies
(pandas, gstools, matplotlib, pyvista, gempy_probability) are imported lazily inside
functions.
"""
from .contracts import (
    Category, ClassificationResult, DiagnosticsKeys, EvidenceItem, EvidenceKind, Report, RPEEEResult, StatementRow,
    clause_id, extra_id, table1_id, validate_item_id,
)
from .extrapolation import ExtrapolationReport, assess_extrapolation, max_distance_by_category, nearest_sample_distance
from .geological_uncertainty import DomainEnsemble, from_gempy_probability, run_perturbed_ensemble, surface_point_jitter
from .spacing import SpacingResult, hole_reference_points, local_spacing, nominal_spacing

__all__ = ['Category', 'ClassificationResult', 'DiagnosticsKeys', 'EvidenceItem', 'EvidenceKind', 'Report',
           'RPEEEResult', 'StatementRow', 'clause_id', 'extra_id', 'table1_id', 'validate_item_id',
           'ExtrapolationReport', 'assess_extrapolation', 'max_distance_by_category', 'nearest_sample_distance',
           'DomainEnsemble', 'from_gempy_probability', 'run_perturbed_ensemble', 'surface_point_jitter',
           'SpacingResult', 'hole_reference_points', 'local_spacing', 'nominal_spacing']
