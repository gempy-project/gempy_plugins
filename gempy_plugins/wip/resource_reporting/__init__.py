"""Resource-reporting helpers for GemPy (wip, unstable API).

Evidence and documentation helpers for preparing mineral-resource disclosures, with
a profile oriented to the PERC Reporting Standard 2021: confidence indicators,
extrapolation (clause 6.7) support, a run record, an economic-extraction test, an
unrounded resource statement and a Table 1 evidence index.

Not a compliance tool. Classification, every threshold and every disclosure remain
the Competent Person's decision; no default thresholds are shipped.

Only ``contracts`` is imported eagerly; optional dependencies (pandas, gstools,
matplotlib, pyvista, gempy_probability) are imported lazily inside functions.
"""
from .contracts import (
    Category, ClassificationResult, DiagnosticsKeys, EvidenceItem, EvidenceKind, Report, RPEEEResult, StatementRow,
    clause_id, extra_id, table1_id, validate_item_id,
)

__all__ = ['Category', 'ClassificationResult', 'DiagnosticsKeys', 'EvidenceItem', 'EvidenceKind', 'Report',
           'RPEEEResult', 'StatementRow', 'clause_id', 'extra_id', 'table1_id', 'validate_item_id']
