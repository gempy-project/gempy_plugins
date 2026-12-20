"""Unrounded Mineral Resource statement from a block model (owner: C5).

Not a compliance tool. ``build_statement`` tabulates tonnes, tonnage-weighted grades
and contained content of the cells a Competent Person (CP) has classified and that
pass the CP's economic-extraction test; the categories, the test and every threshold
behind them are the CP's decisions, made before this module is called.

Contract (C10, DESIGN.md):

* Rows are ``contracts.StatementRow`` and are **unrounded**. Rounding happens only at
  presentation time (``standards.perc_2021.profile.format_statement``).
* Tonnes per cell come from ``tonnage.cell_tonnes(block_model, domain=..., density=...)``,
  so per-domain tonnes are exact in mixed cells (per-domain density mapping included).
* Grades are tonnage-weighted means ``sum(t_i g_i) / sum(t_i)``; contained content is
  ``factor * sum(t_i g_i)`` from unrounded per-cell values, with the factor and unit
  taken from the grade unit (``'%'`` -> t, ``'g/t'``/``'ppm'`` -> g, ...) or from
  ``contained_units``.
* UNCLASSIFIED cells (code 0, which also holds no-data and above-topography cells)
  and cells outside ``rpeee.mask`` never appear in a row; their tonnes are recorded in
  ``metadata['excluded_tonnes']`` for the CP.
* Only mass-additive variables are tabulated. A variable listed with ``additive=False``
  in ``block_model.metadata['derived_variables']`` or named in
  ``block_model.metadata['non_additive_variables']`` (both written by
  ``multivariate.PropertyFieldSet.to_block_model``) is refused: a tonnage-weighted mean
  of per-cell ratios is never reported. Evaluate such quantities per row with
  ``multivariate.aggregate_derived`` (recomputed from aggregated components).
* Rows split by category always (a statement row never combines categories), and
  optionally by domain and mining source (``by``). When ``rpeee.product_id`` is set,
  rows are also split by product, named from ``rpeee.record['products']`` (indexed by
  product id) unless ``product_names`` overrides them.
* Every row's category totals equal an independent ``cell_tonnes`` sum over the same
  cells; ``build_statement`` checks this and records it in ``metadata['tonnes_check']``.

Evidence: ``ResourceStatement.to_evidence()`` emits ``T1-4.5(v)`` (split by source),
``T1-4.5(vi)`` (change since the previous estimate, or a note that none was compared)
and ``T1-4.5(vii)`` (where tonnes are reported), in that order.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .contracts import (
    CATEGORY_ORDER, REPORT_ITEM_IDS, Category, ClassificationResult, DensityBasis, EvidenceItem, EvidenceKind,
    MiningSource, RPEEEResult, StatementRow, jsonable,
)

if TYPE_CHECKING:
    from gempy_plugins.property_estimation.block_model import BlockModel
    from gempy_plugins.property_estimation.domains import DomainGroup, DomainKey

__all__ = ['ResourceStatement', 'StatementTotal', 'StatementDiff', 'DiffRow', 'build_statement', 'aggregate_rows',
           'CONTAINED_UNITS', 'BY_KEYS']

#: Grade unit -> (contained unit, factor) so that ``contained = factor * sum(tonnes * grade)``.
#: Unit conversions, not thresholds. A grade unit missing here needs ``contained_units``.
CONTAINED_UNITS: Mapping[str, Tuple[str, float]] = {
    '%': ('t', 0.01),       # t x % / 100 = t
    'g/t': ('g', 1.0),
    'ppm': ('g', 1.0),      # mass ppm = g/t
    'kg/t': ('kg', 1.0),
    'ppb': ('mg', 1.0),     # mass ppb = mg/t
}

#: Keys accepted in ``build_statement(by=...)``. ``'category'`` is required.
BY_KEYS: Tuple[str, ...] = ('category', 'domain', 'source')

_RESOURCE_CATEGORIES = tuple(c for c in CATEGORY_ORDER if c is not Category.UNCLASSIFIED)
_SOURCE_ORDER = tuple(MiningSource)


# ---------------------------------------------------------------------------
# totals
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StatementTotal:
    """Unrounded sum of statement rows (a category total or a combined total).

    A total is not a ``StatementRow``: it may span several categories, which a row
    never does. ``categories`` lists the categories it adds up, so a presentation layer
    can show it only next to the individual categories.
    """
    label: str
    categories: Tuple[Category, ...]
    volume_m3: float
    tonnes: float
    grades: Mapping[str, float]
    contained: Mapping[str, float]
    units: Mapping[str, str]
    n_rows: int

    def to_dict(self) -> Dict[str, Any]:
        return jsonable(dict(label=self.label, categories=[c.value for c in self.categories],
                             volume_m3=self.volume_m3, tonnes=self.tonnes, grades=dict(self.grades),
                             contained=dict(self.contained), units=dict(self.units), n_rows=self.n_rows))


def aggregate_rows(rows: Iterable[StatementRow], *, label: str) -> StatementTotal:
    """Unrounded total of ``rows``: summed tonnes, volume and content; tonnage-weighted grades.

    ``grades[v] = fsum(t_r g_r) / fsum(t_r)`` over the rows that carry ``v`` (NaN with no
    tonnes); ``contained[v] = fsum(c_r)``. Categories are listed in reporting order.
    """
    rows = list(rows)
    variables = _ordered_keys(r.grades for r in rows)
    contained_vars = _ordered_keys(r.contained for r in rows)
    grades, contained, units = {}, {}, {}
    for variable in variables:
        carrying = [r for r in rows if variable in r.grades]
        weight = math.fsum(r.tonnes for r in carrying)
        grades[variable] = (math.fsum(r.tonnes * r.grades[variable] for r in carrying) / weight
                            if weight > 0 else float('nan'))
        units[variable] = carrying[0].units[variable]
    for variable in contained_vars:
        carrying = [r for r in rows if variable in r.contained]
        contained[variable] = math.fsum(r.contained[variable] for r in carrying)
        units[f"{variable}_contained"] = carrying[0].units[f"{variable}_contained"]
    categories = tuple(c for c in CATEGORY_ORDER if any(r.category is c for r in rows))
    return StatementTotal(label=label, categories=categories, volume_m3=math.fsum(r.volume_m3 for r in rows),
                          tonnes=math.fsum(r.tonnes for r in rows), grades=grades, contained=contained, units=units,
                          n_rows=len(rows))


def _ordered_keys(mappings: Iterable[Mapping[str, Any]]) -> List[str]:
    keys: List[str] = []
    for mapping in mappings:
        keys.extend(k for k in mapping if k not in keys)
    return keys


# ---------------------------------------------------------------------------
# diff (T1-4.5(vi))
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DiffRow:
    """Previous and current unrounded values of one statement key, a category or the total.

    ``level`` is ``'row'`` (a ``(category, domain, source, product)`` key), ``'category'``
    (all rows of a category) or ``'total'`` (every row; ``category`` is ``None``). A key
    missing on one side has 0 tonnes and content there and NaN grades. ``status`` is
    ``'new'``, ``'removed'`` or ``'both'``.
    """
    level: str
    category: Optional[Category]
    domain: str
    source: str
    product: Optional[str]
    status: str
    tonnes_previous: float
    tonnes_current: float
    grades_previous: Mapping[str, float]
    grades_current: Mapping[str, float]
    contained_previous: Mapping[str, float]
    contained_current: Mapping[str, float]

    @property
    def tonnes_change(self) -> float:
        return self.tonnes_current - self.tonnes_previous

    @property
    def tonnes_change_fraction(self) -> Optional[float]:
        """Relative change ``(current - previous) / previous``; ``None`` when previous tonnes are 0."""
        return None if self.tonnes_previous == 0 else self.tonnes_change / self.tonnes_previous

    @property
    def grade_change(self) -> Dict[str, float]:
        keys = _ordered_keys([self.grades_current, self.grades_previous])
        return {k: self.grades_current.get(k, float('nan')) - self.grades_previous.get(k, float('nan')) for k in keys}

    @property
    def contained_change(self) -> Dict[str, float]:
        keys = _ordered_keys([self.contained_current, self.contained_previous])
        return {k: self.contained_current.get(k, 0.) - self.contained_previous.get(k, 0.) for k in keys}

    def to_dict(self) -> Dict[str, Any]:
        return jsonable(dict(
            level=self.level, category=None if self.category is None else self.category.value, domain=self.domain,
            source=self.source, product=self.product, status=self.status, tonnes_previous=self.tonnes_previous,
            tonnes_current=self.tonnes_current, tonnes_change=self.tonnes_change,
            tonnes_change_fraction=self.tonnes_change_fraction, grades_previous=dict(self.grades_previous),
            grades_current=dict(self.grades_current), grade_change=self.grade_change,
            contained_previous=dict(self.contained_previous), contained_current=dict(self.contained_current),
            contained_change=self.contained_change))


@dataclass
class StatementDiff:
    """Change of a statement against a previous one (``current - previous``), unrounded.

    ``rows`` compare row keys, ``categories`` the category totals (reporting order) and
    ``total`` the grand totals. ``metadata`` holds the shared reference point and basis,
    the compared variables and the variables present on one side only.
    """
    rows: List[DiffRow]
    categories: List[DiffRow]
    total: DiffRow
    metadata: dict = field(default_factory=dict)

    def to_evidence(self) -> List[EvidenceItem]:
        """``T1-4.5(vi)``: the change table."""
        change = self.total.tonnes_change
        fraction = self.total.tonnes_change_fraction
        share = '' if fraction is None else f" ({100. * fraction:+.1f}%)"
        label = self.metadata.get('previous_label')
        against = f"'{label}'" if label else 'the previous estimate'
        return [EvidenceItem(
            REPORT_ITEM_IDS['statement'][1], EvidenceKind.TABLE,
            f"Change against {against}: total tonnes {change:+,.0f} t{share}.",
            dict(metadata=self.metadata, total=self.total.to_dict(), categories=[c.to_dict() for c in self.categories],
                 rows=[r.to_dict() for r in self.rows]),
        )]


def _diff_row(level, key, previous, current) -> DiffRow:
    category, domain, source, product = key
    status = 'both' if previous is not None and current is not None else ('new' if previous is None else 'removed')
    return DiffRow(
        level=level, category=category, domain=domain, source=source, product=product, status=status,
        tonnes_previous=0. if previous is None else previous.tonnes,
        tonnes_current=0. if current is None else current.tonnes,
        grades_previous={} if previous is None else dict(previous.grades),
        grades_current={} if current is None else dict(current.grades),
        contained_previous={} if previous is None else dict(previous.contained),
        contained_current={} if current is None else dict(current.contained))


# ---------------------------------------------------------------------------
# statement
# ---------------------------------------------------------------------------

@dataclass
class ResourceStatement:
    """Unrounded resource statement: ``StatementRow`` rows plus a JSON-friendly record.

    Every row has a resource category (never UNCLASSIFIED), and all rows share one
    reference point, one density basis and one unit per variable. ``comparison`` holds
    the result of the last ``diff`` call, which ``to_evidence`` reports.
    """
    rows: List[StatementRow]
    metadata: dict = field(default_factory=dict)
    comparison: Optional[StatementDiff] = None

    def __post_init__(self):
        self.rows = list(self.rows)
        if not all(isinstance(r, StatementRow) for r in self.rows):
            raise TypeError("rows must be contracts.StatementRow instances")
        if any(r.category is Category.UNCLASSIFIED for r in self.rows):
            raise ValueError("unclassified material is never reported as a resource row")
        for name in ('reference_point', 'density_basis'):
            values = {getattr(r, name) for r in self.rows}
            if len(values) > 1:
                raise ValueError(f"rows mix {name} values {sorted(values)}; state each separately")
        units: Dict[str, str] = {}
        for row in self.rows:
            for key, unit in row.units.items():
                if units.setdefault(key, unit) != unit:
                    raise ValueError(f"rows give {key!r} in different units ({units[key]!r} and {unit!r})")
        keys = [self._key(r) for r in self.rows]
        if len(set(keys)) != len(keys):
            raise ValueError("rows repeat a (category, domain, source, product) key")

    @classmethod
    def from_rows(cls, rows: Iterable[StatementRow], metadata: Optional[dict] = None) -> 'ResourceStatement':
        """Wrap rows built elsewhere (validated as in the constructor)."""
        return cls(rows=list(rows), metadata=dict(metadata or {}))

    @staticmethod
    def _key(row: StatementRow) -> Tuple[Category, str, str, Optional[str]]:
        return row.category, row.domain, row.source, row.product

    # -- shared properties ---------------------------------------------------
    @property
    def reference_point(self) -> Optional[str]:
        return self.rows[0].reference_point if self.rows else self.metadata.get('reference_point')

    @property
    def density_basis(self) -> Optional[str]:
        return self.rows[0].density_basis if self.rows else self.metadata.get('density_basis')

    @property
    def variables(self) -> List[str]:
        if 'variables' in self.metadata:
            return list(self.metadata['variables'])
        return _ordered_keys(r.grades for r in self.rows)

    @property
    def units(self) -> Dict[str, str]:
        units: Dict[str, str] = {}
        for row in self.rows:
            units.update(row.units)
        return units

    @property
    def categories(self) -> Tuple[Category, ...]:
        """Categories with at least one row, in reporting order."""
        return tuple(c for c in _RESOURCE_CATEGORIES if any(r.category is c for r in self.rows))

    # -- totals ---------------------------------------------------------------
    def rows_for(self, category: Optional[Union[Category, str]] = None) -> List[StatementRow]:
        if category is None:
            return list(self.rows)
        category = Category(category)
        return [r for r in self.rows if r.category is category]

    def category_totals(self) -> Dict[Category, StatementTotal]:
        """Unrounded total per category with rows, in reporting order."""
        return {c: aggregate_rows(self.rows_for(c), label=c.label) for c in self.categories}

    def total(self, categories: Optional[Sequence[Union[Category, str]]] = None) -> StatementTotal:
        """Unrounded total over ``categories`` (all rows by default)."""
        if categories is None:
            return aggregate_rows(self.rows, label='Total')
        wanted = tuple(Category(c) for c in categories)
        label = ' + '.join(c.label for c in _RESOURCE_CATEGORIES if c in wanted)
        return aggregate_rows([r for r in self.rows if r.category in wanted], label=label)

    # -- comparison -----------------------------------------------------------
    def diff(self, previous: 'ResourceStatement', *, previous_label: Optional[str] = None) -> StatementDiff:
        """Compare with ``previous`` (``self - previous``) and keep the result in ``self.comparison``.

        Refuses a previous statement with another reference point, density basis or
        unit for a shared variable, since its tonnes or grades are then not comparable.
        Variables found on one side only are listed in the metadata.
        """
        if not isinstance(previous, ResourceStatement):
            raise TypeError("previous must be a ResourceStatement")
        for name in ('reference_point', 'density_basis'):
            mine, theirs = getattr(self, name), getattr(previous, name)
            if mine is not None and theirs is not None and mine != theirs:
                raise ValueError(f"previous statement has {name} {theirs!r}, this one {mine!r}; not comparable")
        mine_units, their_units = self.units, previous.units
        clashes = {k: (their_units[k], u) for k, u in mine_units.items() if k in their_units and their_units[k] != u}
        if clashes:
            raise ValueError(f"previous statement uses other units {clashes} (previous, current); not comparable")
        mine_rows = {self._key(r): r for r in self.rows}
        their_rows = {previous._key(r): r for r in previous.rows}
        order = sorted(set(mine_rows) | set(their_rows), key=_key_order)
        rows = [_diff_row('row', k, their_rows.get(k), mine_rows.get(k)) for k in order]
        mine_cat, their_cat = self.category_totals(), previous.category_totals()
        categories = [_diff_row('category', (c, 'all', MiningSource.ALL.value, None), their_cat.get(c), mine_cat.get(c))
                      for c in _RESOURCE_CATEGORIES if c in mine_cat or c in their_cat]
        total = _diff_row('total', (None, 'all', MiningSource.ALL.value, None),
                          previous.total() if previous.rows else None, self.total() if self.rows else None)
        mine_vars, their_vars = self.variables, previous.variables
        metadata = dict(previous_label=previous_label, reference_point=self.reference_point,
                        density_basis=self.density_basis,
                        variables=[v for v in mine_vars if v in their_vars],
                        variables_current_only=[v for v in mine_vars if v not in their_vars],
                        variables_previous_only=[v for v in their_vars if v not in mine_vars],
                        by_current=self.metadata.get('by'), by_previous=previous.metadata.get('by'),
                        sign='current - previous')
        self.comparison = StatementDiff(rows=rows, categories=categories, total=total, metadata=metadata)
        return self.comparison

    # -- evidence -------------------------------------------------------------
    def to_evidence(self) -> List[EvidenceItem]:
        """``T1-4.5(v)``, ``T1-4.5(vi)`` and ``T1-4.5(vii)``, in that order."""
        source_id, change_id, reference_id = REPORT_ITEM_IDS['statement']
        sources = [s for s in _SOURCE_ORDER if any(r.source == s.value for r in self.rows)]
        split = [s.value for s in sources if s is not MiningSource.ALL]
        by_source = {s.value: {c.value: math.fsum(r.tonnes for r in self.rows if r.source == s.value and r.category is c)
                               for c in self.categories} for s in sources}
        if split:
            summary = f"Statement split by mining source: {', '.join(split)}."
        else:
            summary = ("Statement not split by mining source (all sources combined); "
                       "the CP states which sources it covers.")
        items = [EvidenceItem(source_id, EvidenceKind.TABLE, summary, dict(
            split_by_source=bool(split), sources=[s.value for s in sources], tonnes_by_source=by_source,
            by=self.metadata.get('by'), rows=[r.to_dict() for r in self.rows],
            category_totals={c.value: t.to_dict() for c, t in self.category_totals().items()},
            total=self.total().to_dict(), excluded_tonnes=self.metadata.get('excluded_tonnes'),
            unrounded=True))]
        if self.comparison is not None:
            items.extend(self.comparison.to_evidence())
        else:
            items.append(EvidenceItem(change_id, EvidenceKind.NOTE,
                                      "No previous estimate was compared; the CP states whether one exists "
                                      "and how this estimate differs from it.", dict(compared=False)))
        products = sorted({r.product for r in self.rows if r.product is not None})
        items.append(EvidenceItem(reference_id, EvidenceKind.PARAMETER,
                                  f"Tonnes are reported at '{self.reference_point}' on a {self.density_basis} "
                                  f"density basis.",
                                  dict(reference_point=self.reference_point, density_basis=self.density_basis,
                                       products=products, units=self.units,
                                       contained_units=self.metadata.get('contained_units'))))
        return items


def _key_order(key):
    category, domain, source, product = key
    return (category.code, str(domain), _SOURCE_ORDER.index(MiningSource(source)), '' if product is None else product)


# ---------------------------------------------------------------------------
# build_statement
# ---------------------------------------------------------------------------

def build_statement(block_model: 'BlockModel', classification: ClassificationResult, rpeee: RPEEEResult,
                    variables: Mapping[str, str], *, reference_point: str, density_basis: str,
                    by: Sequence[str] = ('category', 'domain', 'source'),
                    domains: Optional[Mapping[str, Union['DomainKey', 'DomainGroup']]] = None,
                    source_masks: Optional[Mapping[Union[MiningSource, str], np.ndarray]] = None,
                    product_names: Optional[Mapping[int, str]] = None,
                    contained_units: Optional[Mapping[str, Tuple[str, float]]] = None,
                    density: Optional[Union[float, np.ndarray]] = None) -> ResourceStatement:
    """Unrounded statement of the classified cells that pass the economic-extraction test.

    Args:
        block_model: ``BlockModel`` with the grade fields and a density (or pass ``density``).
        classification: Per-cell categories (``ClassificationResult``); code 0 is never reported.
        rpeee: ``RPEEEResult``; only cells in ``rpeee.mask`` are reported. With
            ``rpeee.product_id`` set, rows are split by product and a reported cell
            with product ``-1`` raises ``ValueError``.
        variables: Grade field name -> unit (``'%'``, ``'g/t'`` ...). A unit recorded in
            ``block_model.metadata['units']`` must agree. Non-additive variables (see
            the module docstring) raise ``ValueError``.
        reference_point: Where tonnes are reported (e.g. ``'in situ'``), required.
        density_basis: ``'dry'`` or ``'wet'``, required. Without ``density`` it must
            equal ``block_model.density_basis`` when that is set.
        by: Row split, a subset of ``BY_KEYS`` that includes ``'category'``.
        domains: Label -> domain key or group. ``None`` uses every key of
            ``block_model.volume_fraction``, labelled ``'lith,fault'``. Groups must not
            share keys; material of keys outside every group is not reported and its
            tonnes are recorded in ``metadata['excluded_tonnes']['outside_domains']``.
            Without ``'domain'`` in ``by`` the groups are merged into one ``'all'`` row.
        source_masks: ``MiningSource`` -> bool ``(n_cells,)``. Masks must be disjoint
            and cover every reported cell (``ValueError`` otherwise); ``MiningSource.ALL``
            is reserved for an unsplit statement. ``None`` reports source ``'all'``.
        product_names: Product id -> name. ``None`` takes the names from
            ``rpeee.record['products']`` (list indexed by product id) when present;
            given names override those. Ids without a name are labelled
            ``'product <id>'``.
        contained_units: Variable -> ``(contained unit, factor)`` with
            ``contained = factor * sum(tonnes * grade)``; needed for grade units missing
            from ``CONTAINED_UNITS``.
        density: Density override (t/m3) passed to ``cell_tonnes``.

    Raises:
        ValueError: a missing density or grade in a reported cell (missing values are
            never hidden), inconsistent shapes or bases, overlapping groups or masks.
    """
    from gempy_plugins.property_estimation.tonnage import cell_tonnes

    if not isinstance(reference_point, str) or not reference_point.strip():
        raise ValueError("reference_point is required (e.g. 'in situ'); there is no default")
    basis = DensityBasis(density_basis).value
    if density is None and block_model.density_basis is not None and basis != block_model.density_basis:
        raise ValueError(f"density_basis={basis!r} differs from the block model's {block_model.density_basis!r} "
                         f"density; pass density= to use another basis")
    by = tuple(by)
    if 'category' not in by or len(set(by)) != len(by) or not set(by) <= set(BY_KEYS):
        raise ValueError(f"by must list distinct keys from {BY_KEYS} and include 'category' "
                         f"(rows never combine categories); got {by}")
    n_cells = block_model.n_cells
    category = np.asarray(classification.category)
    if category.shape != (n_cells,) or rpeee.mask.shape != (n_cells,):
        raise ValueError(f"classification.category {category.shape} and rpeee.mask {rpeee.mask.shape} "
                         f"must both have shape ({n_cells},)")

    units_out, factors = _variable_units(block_model, variables, contained_units)
    _refuse_non_additive(block_model, variables)
    product_names = _product_names(rpeee, product_names)
    groups = _domain_groups(block_model, domains, split='domain' in by)
    sources = _source_masks(source_masks, n_cells, split='source' in by)

    classified = category != Category.UNCLASSIFIED.code
    reported = classified & rpeee.mask
    union = tuple(k for group in groups.values() for k in group)
    tonnes_union = cell_tonnes(block_model, domain=union, density=density) if union else np.zeros(n_cells)
    tonnes_all = cell_tonnes(block_model, density=density)
    bad = reported & ~np.isfinite(tonnes_union)
    if bad.any():
        raise ValueError(f"{int(bad.sum())} reported cells have a positive volume fraction and no density; "
                         f"set the density there (missing density is never hidden)")
    carries = reported & (tonnes_union > 0)
    if source_masks is not None:
        covered = np.zeros(n_cells, dtype=bool)
        for mask in sources.values():
            covered |= mask
        missing = carries & ~covered
        if missing.any():
            raise ValueError(f"{int(missing.sum())} reported cells are in no source mask; cover them, or remove "
                             f"them from the economic-extraction mask")
    products = _products(rpeee, carries, product_names)
    fields = {v: np.asarray(block_model.fields[v], dtype=float).reshape(-1) for v in variables}
    for variable, values in fields.items():
        ungraded = carries & ~np.isfinite(values)
        if ungraded.any():
            raise ValueError(f"{int(ungraded.sum())} reported cells carry tonnes but no {variable!r} grade "
                             f"({float(np.sum(tonnes_union[ungraded])):.6g} t); estimate them or exclude them")

    rows: List[StatementRow] = []
    for cat in _RESOURCE_CATEGORIES:
        in_category = reported & (category == cat.code)
        if not in_category.any():
            continue
        for label, group in groups.items():
            tonnes = cell_tonnes(block_model, domain=group, density=density)
            fraction = block_model.domain_volume_fraction(group)
            for source, source_mask in sources.items():
                for product, product_mask in products.items():
                    selected = in_category & source_mask & product_mask & (tonnes > 0)
                    if not selected.any():
                        continue
                    t = tonnes[selected]
                    row_tonnes = float(np.sum(t))
                    grades, contained = {}, {}
                    for variable, values in fields.items():
                        metal = float(np.sum(t * values[selected]))
                        grades[variable] = metal / row_tonnes
                        contained[variable] = factors[variable] * metal
                    rows.append(StatementRow(
                        category=cat, domain=label, source=source, product=product,
                        volume_m3=float(block_model.cell_volume * np.sum(fraction[selected])), tonnes=row_tonnes,
                        grades=grades, contained=contained, units=dict(units_out), density_basis=basis,
                        reference_point=reference_point.strip()))

    tonnes_check = {}
    for cat in _RESOURCE_CATEGORIES:
        independent = float(np.sum(tonnes_union[reported & (category == cat.code)]))
        from_rows = math.fsum(r.tonnes for r in rows if r.category is cat)
        if not math.isclose(independent, from_rows, rel_tol=1e-9, abs_tol=1e-6):
            raise RuntimeError(f"{cat.label} rows sum to {from_rows} t but the cells hold {independent} t")
        tonnes_check[cat.value] = dict(rows=from_rows, cells=independent)

    unclassified_in, outside_rpeee = rpeee.mask & ~classified, classified & ~rpeee.mask
    outside_domains = tonnes_all - tonnes_union
    excluded = dict(
        unclassified_in_rpeee=float(np.sum(tonnes_all[unclassified_in])),
        classified_outside_rpeee=float(np.sum(tonnes_all[outside_rpeee])),
        outside_domains=float(np.sum(outside_domains[reported])),
        # excluded cells with material but no density make the sum above NaN (unknown, never hidden);
        # their count says why
        cells_without_density=dict(
            unclassified_in_rpeee=int(np.sum(np.isnan(tonnes_all[unclassified_in]))),
            classified_outside_rpeee=int(np.sum(np.isnan(tonnes_all[outside_rpeee]))),
            outside_domains=int(np.sum(np.isnan(outside_domains[reported])))),
    )
    metadata = dict(
        by=list(by), reference_point=reference_point.strip(), density_basis=basis, variables=list(variables),
        units=units_out, contained_units={v: [units_out[f"{v}_contained"], factors[v]] for v in variables},
        domains={label: [[int(k[0]), int(k[1])] for k in group] for label, group in groups.items()},
        sources=list(sources), split_by_source=source_masks is not None and 'source' in by,
        products=None if rpeee.product_id is None else {str(k): v for k, v in _product_labels(
            rpeee, carries, product_names).items()},
        convention_label=classification.convention_label, rpeee_steps=list(rpeee.steps),
        n_cells_reported=int(np.sum(carries)), excluded_tonnes=excluded, tonnes_check=tonnes_check,
        weighting='tonnes', contained_rule='factor * sum(tonnes * grade), unrounded',
        density_origin='argument' if density is not None else 'block_model', unrounded=True,
    )
    return ResourceStatement(rows=rows, metadata=metadata)


def _refuse_non_additive(block_model, variables):
    derived = block_model.metadata.get('derived_variables') or {}
    listed = set(block_model.metadata.get('non_additive_variables') or ())
    for name in variables:
        definition = derived.get(name)
        if name in listed or (isinstance(definition, Mapping) and definition.get('additive') is False):
            raise ValueError(
                f"variable {name!r} is not mass-additive (block_model.metadata marks it non-additive); a "
                f"tonnage-weighted mean of its cell values would misstate it. Tabulate its additive components "
                f"and evaluate it per row with multivariate.aggregate_derived")


def _product_names(rpeee, product_names):
    recorded = rpeee.record.get('products') if isinstance(rpeee.record, Mapping) else None
    if rpeee.product_id is None or not recorded:
        return product_names
    names = {pid: name for pid, name in enumerate(recorded) if name is not None}
    names.update(dict(product_names or {}))
    return names


def _variable_units(block_model, variables, contained_units):
    if not isinstance(variables, Mapping):
        raise TypeError("variables must map each grade field name to its unit, e.g. {'cu': '%'}")
    recorded = block_model.metadata.get('units', {})
    overrides = dict(contained_units or {})
    unknown = [k for k in overrides if k not in variables]
    if unknown:
        raise ValueError(f"contained_units names variables not in variables: {unknown}")
    units, factors = {}, {}
    for name, unit in variables.items():
        if name not in block_model.fields:
            raise KeyError(f"BlockModel has no field {name!r}; fields: {sorted(block_model.fields)}")
        if not isinstance(unit, str) or not unit.strip():
            raise ValueError(f"variable {name!r} needs a unit string, e.g. '%', 'g/t' or 'ppm'")
        unit = unit.strip()
        if recorded.get(name) is not None and recorded[name] != unit:
            raise ValueError(f"variable {name!r} is given in {unit!r} but the block model records {recorded[name]!r}")
        if name in overrides:
            contained_unit, factor = overrides[name]
            factor = float(factor)
            if not isinstance(contained_unit, str) or not contained_unit.strip() or not (
                    math.isfinite(factor) and factor > 0):
                raise ValueError(f"contained_units[{name!r}] must be (unit string, positive factor)")
        elif unit in CONTAINED_UNITS:
            contained_unit, factor = CONTAINED_UNITS[unit]
        else:
            raise ValueError(f"no contained unit is known for grade unit {unit!r} of {name!r}; pass "
                             f"contained_units={{{name!r}: (unit, factor)}}")
        units[name] = unit
        units[f"{name}_contained"] = contained_unit.strip()
        factors[name] = factor
    return units, factors


def _as_group(key_or_group) -> Tuple[Tuple[int, int], ...]:
    items = list(key_or_group)
    keys = items if items and isinstance(items[0], (tuple, list)) else [items]
    out = []
    for key in keys:
        if len(key) != 2:
            raise ValueError(f"{key!r} is not a (lith_id, fault_id) domain key")
        out.append((int(key[0]), int(key[1])))
    return tuple(out)


def _domain_groups(block_model, domains, *, split):
    if domains is None:
        keys = sorted((int(k[0]), int(k[1])) for k in block_model.volume_fraction)
        groups = {f"{k[0]},{k[1]}": (k,) for k in keys}
    else:
        groups = {}
        for label, value in domains.items():
            if not isinstance(label, str) or not label.strip():
                raise ValueError("domain labels must be non-empty strings")
            groups[label.strip()] = _as_group(value)
        seen: Dict[Tuple[int, int], str] = {}
        for label, group in groups.items():
            for key in group:
                if key in seen:
                    raise ValueError(f"domain key {key} is in both {seen[key]!r} and {label!r}; groups must not "
                                     f"share keys (tonnes would be counted twice)")
                seen[key] = label
    if not split:
        groups = {'all': tuple(k for group in groups.values() for k in group)}
    return groups


def _source_masks(source_masks, n_cells, *, split):
    if source_masks is None:
        return {MiningSource.ALL.value: np.ones(n_cells, dtype=bool)}
    masks = {}
    for source, mask in source_masks.items():
        source = MiningSource(source)
        if source is MiningSource.ALL:
            raise ValueError("MiningSource.ALL is reserved for an unsplit statement; pass source_masks=None")
        mask = np.asarray(mask)
        if mask.shape != (n_cells,) or mask.dtype != bool:
            raise ValueError(f"source mask {source.value!r} must be a boolean array of shape ({n_cells},)")
        masks[source] = mask
    if not masks:
        raise ValueError("source_masks is empty; pass None for an unsplit statement")
    overlap = np.sum([m.astype(int) for m in masks.values()], axis=0) > 1
    if overlap.any():
        raise ValueError(f"source masks overlap in {int(overlap.sum())} cells; each cell belongs to one source")
    ordered = {s.value: masks[s] for s in _SOURCE_ORDER if s in masks}
    if not split:
        union = np.zeros(n_cells, dtype=bool)
        for mask in ordered.values():
            union |= mask
        return {MiningSource.ALL.value: union}
    return ordered


def _product_labels(rpeee, carries, product_names):
    ids = sorted(int(i) for i in np.unique(np.asarray(rpeee.product_id)[carries]))
    names = dict(product_names or {})
    labels = {}
    for pid in ids:
        name = names.get(pid, f"product {pid}")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"product name for id {pid} must be a non-empty string")
        labels[pid] = name.strip()
    if len(set(labels.values())) != len(labels):
        raise ValueError(f"product names must be distinct: {labels}")
    return labels


def _products(rpeee, carries, product_names):
    if rpeee.product_id is None:
        if product_names:
            raise ValueError("product_names given but rpeee.product_id is None")
        return {None: np.ones(carries.shape, dtype=bool)}
    product_id = np.asarray(rpeee.product_id)
    if not np.issubdtype(product_id.dtype, np.integer):
        raise ValueError("rpeee.product_id must be an integer array (-1 for no product)")
    orphan = carries & (product_id < 0)
    if orphan.any():
        raise ValueError(f"{int(orphan.sum())} cells pass the economic-extraction mask with product -1; "
                         f"assign a product or remove them from the mask")
    return {name: product_id == pid for pid, name in _product_labels(rpeee, carries, product_names).items()}
