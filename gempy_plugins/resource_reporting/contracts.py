"""Frozen shared contracts for resource-reporting work (Wave 0, contracts C5-C11).

This module is the single source of truth for the small data types that several
modules exchange. It only depends on the standard library and numpy, so it can be
imported without gempy, gstools, pandas or pyvista.

Contracts C1-C4 (``ConditioningData`` extension, ``PropertyField`` appended fields,
``BlockModel`` and ``PropertyRealizations``) live in ``gempy_plugins.property_estimation``
and are documented in ``DESIGN.md``; C12 (test fixtures and verify helper) lives in
``tests/verify_helper.py``.

Not a compliance tool. These types record evidence that a Competent Person (CP) can
use; they never decide a classification and they carry no default thresholds.

Conventions shared by every contract:

* ``n_cells`` is the flat full regular grid in ``geo_model.grid.regular_grid.values``
  order (C order over ``resolution`` = (nx, ny, nz): x slowest, z fastest). Per-cell
  arrays are 1-D ``(n_cells,)``; ``NaN`` (float) or ``False`` (bool) outside populated
  cells.
* Units: lengths and coordinates in m, volumes in m3, density in t/m3, tonnes in t.
  Grades carry an explicit unit string (``"%"``, ``"g/t"``, ``"ppm"`` ...).
* Every ``*Report``/``*Result`` exposes ``to_evidence() -> list[EvidenceItem]``.
"""
from __future__ import annotations

import enum
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Protocol, Sequence, Tuple, runtime_checkable

import numpy as np

__all__ = [
    'Category', 'CATEGORY_ORDER',
    'CLAUSE_ID_PATTERN', 'TABLE1_ID_PATTERN', 'EXTRA_ID_PATTERN',
    'clause_id', 'table1_id', 'extra_id', 'is_clause_id', 'is_table1_id', 'is_extra_id', 'validate_item_id',
    'REPORT_ITEM_IDS',
    'EvidenceKind', 'EvidenceItem', 'Report', 'jsonable',
    'DiagnosticsKeys', 'PER_CELL_DIAGNOSTICS', 'METADATA_DIAGNOSTICS', 'validate_diagnostics',
    'DomainEnsembleLike', 'ClassificationResult', 'RPEEEResult',
    'StatementRow', 'STATEMENT_COLUMNS', 'DensityBasis', 'MiningSource', 'rows_total',
]


# ---------------------------------------------------------------------------
# C7 -- confidence categories
# ---------------------------------------------------------------------------

class Category(str, enum.Enum):
    """Mineral Resource confidence category assigned by the CP (contract C7).

    ``code`` is the integer stored in per-cell category arrays (int8):
    UNCLASSIFIED=0, MEASURED=1, INDICATED=2, INFERRED=3. Higher confidence has the
    lower non-zero code, so ``code`` sorts from most to least confident.
    """
    MEASURED = 'measured'
    INDICATED = 'indicated'
    INFERRED = 'inferred'
    UNCLASSIFIED = 'unclassified'

    @property
    def code(self) -> int:
        return _CATEGORY_CODES[self]

    @property
    def label(self) -> str:
        return self.value.capitalize()

    @classmethod
    def from_code(cls, code: int) -> 'Category':
        try:
            return _CODE_CATEGORIES[int(code)]
        except KeyError:
            raise ValueError(f"Unknown category code {code!r}; expected one of {sorted(_CODE_CATEGORIES)}") from None


_CATEGORY_CODES = {Category.UNCLASSIFIED: 0, Category.MEASURED: 1, Category.INDICATED: 2, Category.INFERRED: 3}
_CODE_CATEGORIES = {code: category for category, code in _CATEGORY_CODES.items()}
#: Reporting order: most to least confident, then unclassified material.
CATEGORY_ORDER: Tuple[Category, ...] = (Category.MEASURED, Category.INDICATED, Category.INFERRED, Category.UNCLASSIFIED)


# ---------------------------------------------------------------------------
# C11 -- item ID namespace
# ---------------------------------------------------------------------------
# Clause IDs and Table 1 IDs share numbers (Table 1 has a Section 6 with items 6.1-6.4,
# which collide with clauses 6.1-6.4), so every ID carries a namespace prefix:
#   C<clause>                    clause of the standard, e.g. C6.7, C6.14, CA4-3 (appendix clause)
#   T1-<section>[(<roman>)]      Table 1 item, e.g. T1-4.2(ii), T1-1.0, T1-A2.4(ii)
#   X-<slug>                     evidence produced by this tool that maps to no item of
#                                the standard (e.g. X-evaluation-metrics)
# DESIGN.md freezes which item ID each report emits (table "Report -> item ID").

# Lower-case roman numeral 1-399; the lookahead rejects the empty string, so 'T1-4.2()'
# is invalid.
_ROMAN = r'(?=[ivxlc])c{0,3}(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3})'
CLAUSE_ID_PATTERN = re.compile(r'^C(?:\d+(?:\.\d+)*|A\d+-\d+(?:\.\d+)*)$')
TABLE1_ID_PATTERN = re.compile(r'^T1-(?:A\d+\.\d+|\d+\.\d+)(?:\(' + _ROMAN + r'\))?$')
EXTRA_ID_PATTERN = re.compile(r'^X-[a-z0-9][a-z0-9_.-]*$')


def is_clause_id(item_id: str) -> bool:
    return isinstance(item_id, str) and CLAUSE_ID_PATTERN.match(item_id) is not None


def is_table1_id(item_id: str) -> bool:
    return isinstance(item_id, str) and TABLE1_ID_PATTERN.match(item_id) is not None


def is_extra_id(item_id: str) -> bool:
    return isinstance(item_id, str) and EXTRA_ID_PATTERN.match(item_id) is not None


def validate_item_id(item_id: str) -> str:
    """Return ``item_id`` unchanged if it is a valid namespaced ID, else raise ValueError."""
    if is_clause_id(item_id) or is_table1_id(item_id) or is_extra_id(item_id):
        return item_id
    raise ValueError(f"{item_id!r} is not a namespaced item ID; use 'C<clause>' (e.g. 'C6.7'), "
                     f"'T1-<section>(<roman>)' (e.g. 'T1-4.2(ii)') or 'X-<slug>'")


def clause_id(clause: str) -> str:
    """``clause_id('6.7') -> 'C6.7'``; ``clause_id('A4-3') -> 'CA4-3'``."""
    return validate_item_id(f"C{str(clause).strip()}")


def table1_id(section: str, item: Optional[str] = None) -> str:
    """``table1_id('4.2', 'ii') -> 'T1-4.2(ii)'``; ``table1_id('1.0') -> 'T1-1.0'``."""
    suffix = '' if item is None else f"({str(item).strip().strip('()').lower()})"
    return validate_item_id(f"T1-{str(section).strip()}{suffix}")


def extra_id(slug: str) -> str:
    """Tool-specific evidence ID with no counterpart in the standard: ``extra_id('evaluation-metrics')``."""
    return validate_item_id(f"X-{slug}")


#: Frozen report -> item ID map (Wave 0, see DESIGN.md "Report -> item ID"). Each
#: ``to_evidence()`` emits items under exactly these IDs (one item per ID, in this
#: order, unless DESIGN.md says otherwise). B1's ``TABLE1_ITEMS`` must hold every
#: ``T1-``/``C`` ID listed here; a mismatch against the standard is raised at the
#: wave gate, not fixed silently. Keys are ``module.Class`` names, ``Class.method``
#: for a method (``module.function`` for a function), or a bare module name
#: (``'indicators'``, ``'statement'``, ``'multivariate'``, ``'rounding'``,
#: ``'evaluation'``) for every report of a module whose classes are not named yet
#: (Wave 2 and evaluation). Gate 1 added ``validation.SwathResult``, ``T1-3.7(iv)``
#: (density basis) on ``tonnage.TonnageGrade``, ``T1-4.5(vi)`` on ``statement`` and the
#: C5 profile producers ``wording.check_terms`` and ``rounding``. Gate 2 added
#: ``profile.format_statement`` (``C6.15``, ``C6.16``: notes of the presentation
#: refusals applied by ``standards.perc_2021.profile.format_statement``).
REPORT_ITEM_IDS: Mapping[str, Tuple[str, ...]] = {
    'capping.CappingReport': ('T1-4.2(ii)',),
    'compositing.CompositingReport': ('T1-4.2(ii)',),
    'tonnage.TonnageGrade': ('T1-4.2(ii)', 'T1-3.7(i)', 'T1-3.7(iv)'),
    'tonnage.GradeTonnageCurve': ('T1-4.3(i)',),
    'validation.GlobalMeanCheck': ('T1-4.2(v)',),
    'validation.CrossValidationResult': ('T1-4.2(v)',),
    'validation.SwathResult': ('T1-4.2(v)',),
    'RunRecord.software_versions': ('T1-4.2(iv)',),
    'spacing.SpacingResult': ('T1-3.1(vi)',),
    'extrapolation.ExtrapolationReport': ('C6.7', 'T1-4.2(ii)'),
    'geological_uncertainty.DomainEnsemble': ('T1-4.1(v)',),
    'indicators': ('T1-4.4(i)',),
    'contracts.ClassificationResult': ('T1-4.4(i)',),
    'contracts.RPEEEResult': ('T1-4.3',),
    'statement': ('T1-4.5(v)', 'T1-4.5(vi)', 'T1-4.5(vii)'),
    'wording.check_terms': ('C6.19',),
    'rounding': ('C6.22',),
    'profile.format_statement': ('C6.15', 'C6.16'),
    'multivariate': ('T1-4.2(iii)',),
    'evaluation': ('X-evaluation-metrics',),
}


# ---------------------------------------------------------------------------
# C9 -- evidence items and the Report protocol
# ---------------------------------------------------------------------------

class EvidenceKind(str, enum.Enum):
    """What an ``EvidenceItem`` holds (``EvidenceItem.kind`` accepts the enum or its value)."""
    PARAMETER = 'parameter'      # user-supplied inputs (cut-off, spacing factor, density basis ...)
    METHOD = 'method'            # description of the procedure / algorithm used
    DIAGNOSTIC = 'diagnostic'    # computed quality / confidence numbers
    TABLE = 'table'              # tabular result (statement rows, grade-tonnage table)
    FIGURE = 'figure'            # path to a produced figure
    SOFTWARE = 'software'        # package versions, run environment
    NOTE = 'note'                # free text written by the user / CP


@dataclass(frozen=True)
class EvidenceItem:
    """One piece of evidence attached to an item of the standard (contract C9).

    Args:
        item_id: Namespaced ID (C11): ``C6.7``, ``T1-4.2(ii)`` or ``X-<slug>``.
        kind: An ``EvidenceKind`` (or its string value).
        summary: One-line, human-readable statement in the tool's own words. Never
            text copied from the standard.
        payload: JSON-friendly mapping (str keys; values: str, bool, int, float, None,
            lists/dicts of those, numpy scalars/small arrays -- ``RunRecord`` converts
            numpy types when serialising).
        artefacts: Paths of files supporting the item (figures, CSV tables).
    """
    item_id: str
    kind: str
    summary: str
    payload: Mapping[str, Any] = field(default_factory=dict)
    artefacts: Tuple[str, ...] = ()

    def __post_init__(self):
        validate_item_id(self.item_id)
        kind = self.kind.value if isinstance(self.kind, EvidenceKind) else str(self.kind)
        if kind not in {k.value for k in EvidenceKind}:
            raise ValueError(f"Unknown evidence kind {self.kind!r}; expected one of {[k.value for k in EvidenceKind]}")
        object.__setattr__(self, 'kind', kind)
        if not isinstance(self.summary, str) or not self.summary.strip():
            raise ValueError("summary must be a non-empty string")
        if not isinstance(self.payload, Mapping) or not all(isinstance(k, str) for k in self.payload):
            raise ValueError("payload must be a mapping with string keys")
        object.__setattr__(self, 'artefacts', tuple(str(a) for a in self.artefacts))

    def to_dict(self) -> Dict[str, Any]:
        return dict(item_id=self.item_id, kind=self.kind, summary=self.summary,
                    payload=_jsonable(dict(self.payload)), artefacts=list(self.artefacts))


@runtime_checkable
class Report(Protocol):
    """Anything that can contribute evidence to a ``RunRecord`` (contract C9)."""

    def to_evidence(self) -> List[EvidenceItem]:
        ...


def _jsonable(value):
    """Convert numpy scalars/arrays and tuples to plain JSON-friendly Python objects."""
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, float) and not math.isfinite(value):
        return None if math.isnan(value) else ('inf' if value > 0 else '-inf')
    return value


#: Public alias of the JSON conversion used by ``EvidenceItem.to_dict`` (Gate 1), so other
#: modules (``run_record``) convert metadata the same way without a private import.
jsonable = _jsonable


# ---------------------------------------------------------------------------
# C6 -- diagnostics key names
# ---------------------------------------------------------------------------

class DiagnosticsKeys:
    """Key names for ``PropertyField.diagnostics`` and confidence-indicator mappings (C6).

    Per-cell keys map to float arrays shaped like ``PropertyField.values`` (or flat
    ``(n_cells,)`` inside ``BlockModel``), ``NaN`` where not estimated. Metadata keys
    map to scalars or strings.
    """
    # per-cell estimation diagnostics
    KRIGING_VARIANCE = 'kriging_variance'            # point-support estimation variance (block support: BLOCK_VARIANCE)
    BLOCK_VARIANCE = 'block_variance'                # posterior variance of the block/panel average
    SLOPE_OF_REGRESSION = 'slope_of_regression'      # cov(Z, Z*) / var(Z*); NaN under simple kriging (DESIGN.md)
    KRIGING_EFFICIENCY = 'kriging_efficiency'        # (prior var - estimation var) / prior var, same support (DESIGN.md)
    SUM_OF_WEIGHTS = 'sum_of_weights'
    NEGATIVE_WEIGHT_FRACTION = 'negative_weight_fraction'  # sum |negative weights| / sum |weights|
    N_SAMPLES = 'n_samples'                          # samples the estimate uses: search neighbourhood, else same component
    N_HOLES = 'n_holes'                              # distinct holes among the N_SAMPLES samples
    DIST_NEAREST = 'dist_nearest'                    # m, to the nearest sample
    DIST_NTH_HOLE = 'dist_nth_hole'                  # m, to the n-th nearest distinct hole (n in metadata)
    LOCAL_SPACING = 'local_spacing'                  # m, local drill spacing estimate
    SIM_CV_PANEL = 'sim_cv_panel'                    # coefficient of variation of panel averages over realizations
    DOMAIN_PROBABILITY = 'domain_probability'        # probability the cell belongs to the estimated domain
    DOMAIN_ENTROPY = 'domain_entropy'                # information entropy of the lithology ensemble
    # metadata
    # Frozen at Gate 1 for the engine path: 'finite_feature_simple_kriging' (known mean) and
    # 'finite_feature_unknown_mean_kriging' (unknown_mean_variance set). Consumers branch on them
    # for the slope=NaN rule; GSTools-path strings (e.g. 'gstools_ordinary') are not frozen yet.
    ESTIMATION_METHOD = 'estimation_method'
    SUPPORT = 'support'                              # 'point' or 'block'
    N_FEATURES = 'n_features'                        # finite-feature basis size (2F) when relevant
    NTH_HOLE = 'nth_hole'                            # the n used for DIST_NTH_HOLE


PER_CELL_DIAGNOSTICS: Tuple[str, ...] = (
    DiagnosticsKeys.KRIGING_VARIANCE, DiagnosticsKeys.BLOCK_VARIANCE, DiagnosticsKeys.SLOPE_OF_REGRESSION,
    DiagnosticsKeys.KRIGING_EFFICIENCY, DiagnosticsKeys.SUM_OF_WEIGHTS, DiagnosticsKeys.NEGATIVE_WEIGHT_FRACTION,
    DiagnosticsKeys.N_SAMPLES, DiagnosticsKeys.N_HOLES, DiagnosticsKeys.DIST_NEAREST, DiagnosticsKeys.DIST_NTH_HOLE,
    DiagnosticsKeys.LOCAL_SPACING, DiagnosticsKeys.SIM_CV_PANEL, DiagnosticsKeys.DOMAIN_PROBABILITY,
    DiagnosticsKeys.DOMAIN_ENTROPY,
)
METADATA_DIAGNOSTICS: Tuple[str, ...] = (
    DiagnosticsKeys.ESTIMATION_METHOD, DiagnosticsKeys.SUPPORT, DiagnosticsKeys.N_FEATURES, DiagnosticsKeys.NTH_HOLE,
)


def validate_diagnostics(diagnostics: Mapping[str, Any], shape: Sequence[int], *, allow_extra: bool = False) -> None:
    """Raise ValueError if ``diagnostics`` violates C6 for per-cell arrays of ``shape``.

    Unknown keys are rejected unless ``allow_extra``; extra keys should then be
    prefixed ``'x_'`` so they never collide with future frozen names.
    """
    shape = tuple(int(s) for s in shape)
    for key, value in diagnostics.items():
        if key in PER_CELL_DIAGNOSTICS:
            if np.shape(value) != shape:
                raise ValueError(f"diagnostics[{key!r}] has shape {np.shape(value)}, expected {shape}")
        elif key in METADATA_DIAGNOSTICS:
            if np.ndim(value) != 0:
                raise ValueError(f"diagnostics[{key!r}] is metadata and must be a scalar or string")
        elif not (allow_extra and key.startswith('x_')):
            raise ValueError(f"Unknown diagnostics key {key!r}; frozen keys are listed in DiagnosticsKeys")


# ---------------------------------------------------------------------------
# C5 -- domain (geological) ensembles
# ---------------------------------------------------------------------------

@runtime_checkable
class DomainEnsembleLike(Protocol):
    """Interface of a geological-domain ensemble (contract C5).

    ``lith`` is an integer array ``(n_realizations, n_cells)`` of lith_block ids in the
    flat grid order; ``fault`` is the matching fault-block array or ``None`` (single
    fault block). ``probability(group)`` returns, per cell, the fraction of realizations
    in which the cell belongs to the domain key or domain group; ``entropy()`` returns
    the per-cell information entropy (natural log) of the lithology frequencies.
    gempy_probability is one optional producer; the contract itself is just arrays.
    Implemented by ``geological_uncertainty.DomainEnsemble``.
    """
    lith: np.ndarray
    fault: Optional[np.ndarray]
    metadata: dict

    @property
    def n_realizations(self) -> int: ...

    @property
    def n_cells(self) -> int: ...

    def probability(self, group) -> np.ndarray: ...

    def entropy(self) -> np.ndarray: ...


# ---------------------------------------------------------------------------
# C7 -- classification result
# ---------------------------------------------------------------------------

@dataclass
class ClassificationResult:
    """Per-cell categories proposed from CP-supplied criteria (contract C7).

    Args:
        category: int8 array ``(n_cells,)`` of ``Category.code`` values.
        convention_label: Name of the CP's convention (required, e.g. "Site X 2026 rules").
        rationale: CP's written justification for the criteria (required, non-empty).
        record: JSON-friendly record of rules, smoothing and overrides that were applied.
    """
    category: np.ndarray
    convention_label: str
    rationale: str
    record: dict = field(default_factory=dict)

    def __post_init__(self):
        self.category = np.asarray(self.category)
        if self.category.ndim != 1 or not np.issubdtype(self.category.dtype, np.integer):
            raise ValueError("category must be a 1-D integer array of Category codes")
        if not np.isin(self.category, list(_CODE_CATEGORIES)).all():
            raise ValueError("category contains values that are not Category codes")
        for name in ('convention_label', 'rationale'):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"{name} is required and must be a non-empty string")

    def mask(self, category: Category) -> np.ndarray:
        return self.category == Category(category).code

    def counts(self) -> Dict[Category, int]:
        return {c: int(np.sum(self.category == c.code)) for c in CATEGORY_ORDER}

    def to_evidence(self) -> List[EvidenceItem]:
        return [EvidenceItem(
            REPORT_ITEM_IDS['contracts.ClassificationResult'][0], EvidenceKind.METHOD,
            f"Cells assigned to categories with the CP convention '{self.convention_label}'.",
            dict(rationale=self.rationale, cell_counts={c.value: n for c, n in self.counts().items()},
                 record=self.record),
        )]


# ---------------------------------------------------------------------------
# C8 -- RPEEE result
# ---------------------------------------------------------------------------

@dataclass
class RPEEEResult:
    """Outcome of an economic-extraction (RPEEE) test (contract C8).

    Args:
        mask: bool array ``(n_cells,)``; True where the cell passes every applied step.
        record: JSON-friendly record of every user parameter and basis (cut-off,
            quality limits, prices/costs, slopes, revenue factor ...). No defaults.
        steps: Optional per-step bool masks ``(n_cells,)`` keyed by step name
            (e.g. ``'cutoff'``, ``'quality'``, ``'shapes'``, ``'shell'``), applied in
            insertion order; ``mask`` equals their logical AND.
        product_id: Optional int array ``(n_cells,)`` (industrial minerals): index of
            the product each cell qualifies for, ``-1`` for none.
    """
    mask: np.ndarray
    record: dict
    steps: Dict[str, np.ndarray] = field(default_factory=dict)
    product_id: Optional[np.ndarray] = None

    def __post_init__(self):
        self.mask = np.asarray(self.mask)
        if self.mask.ndim != 1 or self.mask.dtype != bool:
            raise ValueError("mask must be a 1-D boolean array (n_cells,)")
        for name, step in self.steps.items():
            if np.shape(step) != self.mask.shape or np.asarray(step).dtype != bool:
                raise ValueError(f"step {name!r} must be a boolean array shaped like mask")
        if self.product_id is not None and np.shape(self.product_id) != self.mask.shape:
            raise ValueError("product_id must be shaped like mask")

    def to_evidence(self) -> List[EvidenceItem]:
        return [EvidenceItem(
            REPORT_ITEM_IDS['contracts.RPEEEResult'][0], EvidenceKind.PARAMETER,
            f"Economic-extraction test applied with steps {list(self.steps) or ['(single mask)']}; "
            f"{int(self.mask.sum())} of {self.mask.size} cells retained.",
            dict(record=self.record, retained_cells=int(self.mask.sum()), total_cells=int(self.mask.size)),
        )]


# ---------------------------------------------------------------------------
# C10 -- resource statement rows
# ---------------------------------------------------------------------------

class DensityBasis(str, enum.Enum):
    DRY = 'dry'
    WET = 'wet'


class MiningSource(str, enum.Enum):
    """Reporting source (``T1-4.5(v)``: statement split by source)."""
    OPEN_PIT = 'open_pit'
    UNDERGROUND = 'underground'
    STOCKPILE = 'stockpile'
    ALL = 'all'


STATEMENT_COLUMNS: Tuple[str, ...] = (
    'category', 'domain', 'source', 'product', 'volume_m3', 'tonnes', 'grades', 'contained', 'units',
    'density_basis', 'reference_point',
)


@dataclass(frozen=True)
class StatementRow:
    """One UNROUNDED row of a resource statement (contract C10).

    Rounding happens only at presentation time (``standards.perc_2021.rounding``);
    contained content is computed from the unrounded tonnes and grades.

    Args:
        category: ``Category`` of the row.
        domain: Domain label (e.g. ``describe_domains`` name, or ``'all'``).
        source: ``MiningSource`` value.
        product: Product name for industrial minerals / saleable product, else ``None``.
        volume_m3: Volume in m3.
        tonnes: Tonnes (t), on the ``density_basis``.
        grades: variable -> tonnage-weighted mean grade, in ``units[variable]``.
        contained: variable -> contained content, in ``units['<variable>_contained']``
            (e.g. ``'t'``, ``'oz'``).
        units: Unit strings for every key of ``grades`` and ``<variable>_contained``.
        density_basis: ``DensityBasis`` value ('dry' or 'wet').
        reference_point: Where tonnes are reported (e.g. "in situ", "ROM pad", "saleable").
    """
    category: Category
    domain: str
    source: str
    product: Optional[str]
    volume_m3: float
    tonnes: float
    grades: Mapping[str, float]
    contained: Mapping[str, float]
    units: Mapping[str, str]
    density_basis: str
    reference_point: str

    def __post_init__(self):
        object.__setattr__(self, 'category', Category(self.category))
        object.__setattr__(self, 'source', MiningSource(self.source).value)
        object.__setattr__(self, 'density_basis', DensityBasis(self.density_basis).value)
        if not (math.isfinite(self.tonnes) and self.tonnes >= 0 and math.isfinite(self.volume_m3) and self.volume_m3 >= 0):
            raise ValueError("tonnes and volume_m3 must be finite and non-negative")
        missing = [k for k in self.grades if k not in self.units]
        missing += [f"{k}_contained" for k in self.contained if f"{k}_contained" not in self.units]
        if missing:
            raise ValueError(f"units missing for {missing}")
        if not isinstance(self.reference_point, str) or not self.reference_point.strip():
            raise ValueError("reference_point is required")

    def to_dict(self) -> Dict[str, Any]:
        return {name: _jsonable(getattr(self, name)) for name in STATEMENT_COLUMNS}


def rows_total(rows: Iterable[StatementRow], variable: Optional[str] = None) -> Tuple[float, Optional[float]]:
    """Unrounded total tonnes and (if ``variable``) total contained content of ``rows``."""
    rows = list(rows)
    tonnes = math.fsum(r.tonnes for r in rows)
    content = None if variable is None else math.fsum(r.contained.get(variable, 0.0) for r in rows)
    return tonnes, content
