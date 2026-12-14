"""Presentation of a resource statement for a PERC-2021-oriented disclosure (owner: C5).

Not a compliance tool. ``format_statement`` turns the unrounded rows of a
``statement.ResourceStatement`` into rounded table strings and notes; the number of
significant figures, the qualifier and the notes remain the Competent Person's (CP)
choices, so ``sf`` is required.

What it does:

* Rounds with B1's helpers (``round_sig``, ``format_tonnes``, ``format_grade``),
  half-up to significant figures. Contained content is rounded from the statement's
  unrounded value, never recomputed from rounded figures.
* Qualifies every figure of Inferred rows, and of any total that includes Inferred
  material, with ``qualify_inferred`` ('approximately' unless the CP passes another
  qualifier), rounded to ``inferred_sf`` (default ``sf``).
* Adds ``SUM_NOTE`` whenever subtotals or totals are shown and records, per total,
  whether the rounded parts add up.
* Refuses (``ValueError``) to present contained content without the matching tonnes
  and grades (clause 6.16 of the standard, our reading), and totals that combine
  categories whose individual figures are not shown alongside (clause 6.15).
* Runs ``wording.check_terms`` once on every free-text string the user supplies or
  the rows carry (CP notes, reference point, qualifier, variable, domain and product
  labels) and returns the flags; it never rewrites text.

Evidence: ``FormattedStatement.to_evidence()`` emits ``C6.19`` (wording check),
``C6.22`` (rounding and qualification), then ``C6.15`` and ``C6.16`` (Gate 2): notes
that the combined-total and contained-content refusals were applied, with what was
shown. These notes record the checks; they do not say the statement meets the clauses.
"""
from __future__ import annotations

import math
import numbers
from dataclasses import dataclass, field
from decimal import Decimal
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from ...contracts import CATEGORY_ORDER, REPORT_ITEM_IDS, Category, EvidenceItem, EvidenceKind, StatementRow
from .rounding import INFERRED_QUALIFIER, SUM_NOTE, format_grade, format_tonnes, qualify_inferred, round_sig
from .wording import check_terms

if TYPE_CHECKING:
    from ...statement import ResourceStatement, StatementTotal

__all__ = ['FormattedStatement', 'format_statement', 'FIGURE_COLUMNS']

#: Figure columns ``format_statement(columns=...)`` accepts, in display order.
FIGURE_COLUMNS: Tuple[str, ...] = ('volume', 'tonnes', 'grades', 'contained')

_RESOURCE_CATEGORIES = tuple(c for c in CATEGORY_ORDER if c is not Category.UNCLASSIFIED)
#: Cell text for a variable a row does not carry.
_MISSING = 'n/a'


@dataclass
class FormattedStatement:
    """Rounded statement table: header, rows of strings, notes and the wording flags.

    ``record`` keeps the presentation choices (``sf``, ``inferred_sf``, qualifier) and
    the per-total sum checks; ``term_flags`` lists every ``check_terms`` flag with the
    text it was found in.
    """
    columns: Tuple[str, ...]
    rows: List[Tuple[str, ...]]
    notes: List[str]
    term_flags: List[Dict[str, Any]] = field(default_factory=list)
    record: dict = field(default_factory=dict)

    def to_markdown(self) -> str:
        lines = ['| ' + ' | '.join(self.columns) + ' |', '|' + '---|' * len(self.columns)]
        lines += ['| ' + ' | '.join(row) + ' |' for row in self.rows]
        if self.notes:
            lines.append('')
            lines += [f"- {note}" for note in self.notes]
        return '\n'.join(lines)

    def to_evidence(self) -> List[EvidenceItem]:
        """``C6.19`` (wording flags), ``C6.22`` (rounding), then ``C6.15`` and ``C6.16`` (refusal notes)."""
        wording_id = REPORT_ITEM_IDS['wording.check_terms'][0]
        rounding_id = REPORT_ITEM_IDS['rounding'][0]
        combined_id, contained_id = REPORT_ITEM_IDS['profile.format_statement']
        n_flags = len(self.term_flags)
        record = self.record
        inferred = (f"; Inferred figures to {record['inferred_sf']} and qualified with '{record['qualifier']}'"
                    if record.get('has_inferred') else '')
        return [
            EvidenceItem(wording_id, EvidenceKind.DIAGNOSTIC,
                         f"Wording check of {record.get('n_texts_checked', 0)} statement texts raised "
                         f"{n_flags} flag{'s' if n_flags != 1 else ''} for the CP to review.",
                         dict(flags=list(self.term_flags), n_texts_checked=record.get('n_texts_checked'),
                              whitelist=record.get('whitelist'))),
            EvidenceItem(rounding_id, EvidenceKind.PARAMETER,
                         f"Figures rounded half-up to {record['sf']} significant figures{inferred}.",
                         dict(sf=record['sf'], inferred_sf=record['inferred_sf'], qualifier=record['qualifier'],
                              rounding='decimal ROUND_HALF_UP to significant figures',
                              contained_from='unrounded tonnes and grades', sum_checks=record.get('sum_checks'),
                              sum_note=SUM_NOTE in self.notes, columns=list(self.columns))),
            EvidenceItem(combined_id, EvidenceKind.NOTE,
                         "Combined and grand totals were allowed only beside every category they add up.",
                         dict(refusal='a total spanning categories is refused unless each category is shown '
                                      'individually',
                              categories_shown=record.get('categories_shown'), combined=record.get('combined'),
                              grand_total_shown=record.get('grand_total_shown'))),
            EvidenceItem(contained_id, EvidenceKind.NOTE,
                         "Contained content was allowed only with its tonnes and grades.",
                         dict(refusal='contained content is refused without the matching tonnes and a finite grade',
                              contained_shown='contained' in (record.get('columns') or ()),
                              columns=record.get('columns'))),
        ]


def _check_sf(name: str, value) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer number of significant figures, got {value!r}")
    return int(value)


def _plain(decimal: Decimal) -> str:
    return format(decimal, ',f')


def format_statement(statement: Union['ResourceStatement', Iterable[StatementRow]], *, sf: int,
                     inferred_sf: Optional[int] = None,
                     columns: Sequence[str] = ('tonnes', 'grades', 'contained'),
                     categories: Optional[Sequence[Union[Category, str]]] = None,
                     combined: Sequence[Sequence[Union[Category, str]]] = (),
                     subtotals: bool = True, total: bool = True,
                     notes: Sequence[str] = (), qualifier: Optional[str] = None,
                     whitelist: Optional[Iterable[str]] = None,
                     value_label: str = 'grade') -> FormattedStatement:
    """Round a statement for presentation.

    Args:
        statement: A ``ResourceStatement`` or an iterable of ``StatementRow``.
        sf: Significant figures for every figure (required, the CP's choice).
        inferred_sf: Significant figures for Inferred figures and totals that include
            them; ``None`` uses ``sf``.
        columns: Figure columns from ``FIGURE_COLUMNS``. ``'tonnes'`` is required, and
            ``'contained'`` needs ``'grades'``.
        categories: Categories whose rows are shown; ``None`` shows every category of
            the statement.
        combined: Groups of two or more categories to add as combined totals (e.g.
            ``[('measured', 'indicated')]``). Every member must be shown individually.
        subtotals: Add a total per category that has more than one row.
        total: Add a grand total over every category of the statement (refused unless
            every category is shown individually). Added with two or more categories, or
            with several rows of one category when ``subtotals`` is off.
        notes: CP notes appended to the generated notes (checked for wording).
        qualifier: Word placed before Inferred figures (default ``'approximately'``).
        whitelist: Passed to ``check_terms`` (default: its own whitelist).
        value_label: Word used for the tonnage-weighted variables in the column headers
            (``'<variable> <value_label>'``) and in the generated note, e.g. ``'quality'``
            for industrial-mineral qualities. A label only; the values are unchanged.

    Raises:
        ValueError: contained content without its tonnes and grades, a combined or
            grand total without its individual categories, an invalid ``sf``.
    """
    from ...statement import ResourceStatement, aggregate_rows

    sf = _check_sf('sf', sf)
    inferred_sf = sf if inferred_sf is None else _check_sf('inferred_sf', inferred_sf)
    qualifier = INFERRED_QUALIFIER if qualifier is None else qualifier
    if not isinstance(qualifier, str) or not qualifier.strip():
        raise ValueError("qualifier must be a non-empty string")
    if not isinstance(value_label, str) or not value_label.strip():
        raise ValueError("value_label must be a non-empty string")
    value_label = value_label.strip()
    if isinstance(notes, str):
        raise TypeError("notes must be a sequence of strings, not a single string")
    if not isinstance(statement, ResourceStatement):
        statement = ResourceStatement.from_rows(statement)

    columns = tuple(columns)
    unknown = [c for c in columns if c not in FIGURE_COLUMNS]
    if unknown or len(set(columns)) != len(columns):
        raise ValueError(f"columns must be distinct names from {FIGURE_COLUMNS}; got {columns}")
    if 'contained' in columns and not {'tonnes', 'grades'} <= set(columns):
        raise ValueError("contained content is never shown without the corresponding tonnes and grades "
                         "(add 'tonnes' and 'grades' to columns)")
    if 'tonnes' not in columns:
        raise ValueError("'tonnes' is a required column")
    _refuse_contained_only_rows(statement.rows)

    present = statement.categories
    shown = present if categories is None else tuple(c for c in _RESOURCE_CATEGORIES
                                                      if c in {Category(x) for x in categories})
    if categories is not None:
        asked = {Category(x) for x in categories}
        if Category.UNCLASSIFIED in asked:
            raise ValueError("unclassified material is never shown in a resource statement")
        absent = [c.value for c in asked if c not in present]
        if absent:
            raise ValueError(f"categories {absent} have no rows in the statement")
    groups = []
    for group in combined:
        members = tuple(c for c in _RESOURCE_CATEGORIES if c in {Category(x) for x in group})
        if Category.UNCLASSIFIED in {Category(x) for x in group}:
            raise ValueError("unclassified material is never combined with resource categories")
        if len(members) < 2:
            raise ValueError(f"a combined total needs at least two categories, got {list(group)}")
        hidden = [c.label for c in members if c not in shown]
        if hidden:
            raise ValueError(f"combined total {' + '.join(m.label for m in members)} needs the individual "
                             f"categories shown alongside it; not shown: {hidden}")
        groups.append(members)
    # A grand total is redundant with one category whose subtotal is already shown.
    add_total = total and (len(present) > 1 or (len(statement.rows) > 1 and not subtotals))
    if add_total and any(c not in shown for c in present):
        raise ValueError(f"a grand total combines every category, so each must be shown individually; "
                         f"not shown: {[c.label for c in present if c not in shown]} (pass total=False)")

    variables = statement.variables
    units = statement.units
    label_columns = ['Category']
    by = statement.metadata.get('by') or []
    show_domain = 'domain' in by or any(r.domain != 'all' for r in statement.rows)
    show_source = 'source' in by or any(r.source != 'all' for r in statement.rows)
    show_product = any(r.product is not None for r in statement.rows)
    label_columns += ['Domain'] * show_domain + ['Source'] * show_source + ['Product'] * show_product
    figure_header = []
    if 'volume' in columns:
        figure_header.append('Volume (m3)')
    figure_header.append('Tonnes')
    if 'grades' in columns:
        figure_header += [f"{v} {value_label}" for v in variables]
    if 'contained' in columns:
        figure_header += [f"{v} contained" for v in variables]
    header = tuple(label_columns + figure_header)

    def figures(item, row_sf, qualified):
        cells = []
        if 'volume' in columns:
            cells.append(f"{_plain(round_sig(item.volume_m3, row_sf))} m3")
        cells.append(format_tonnes(item.tonnes, row_sf))
        if 'grades' in columns:
            cells += [format_grade(item.grades[v], units[v], row_sf) if v in item.grades else _MISSING
                      for v in variables]
        if 'contained' in columns:
            for v in variables:
                unit = units[f"{v}_contained"]
                value = item.contained.get(v)
                if value is None:
                    cells.append(_MISSING)
                else:
                    cells.append(format_tonnes(value, row_sf) if unit == 't'
                                 else f"{_plain(round_sig(value, row_sf))} {unit}")
        if qualified:
            cells = [c if c == _MISSING else qualify_inferred(c, Category.INFERRED, qualifier=qualifier)
                     for c in cells]
        return cells

    def labels(category_text, row=None):
        cells = [category_text]
        if show_domain:
            cells.append('' if row is None else row.domain)
        if show_source:
            cells.append('' if row is None else row.source)
        if show_product:
            cells.append('' if row is None else (row.product or ''))
        return cells

    def rounded_parts_add_up(parts: List[StatementRow], aggregate: 'StatementTotal', aggregate_sf):
        checks = {}

        def check(name, part_values, part_sfs, total_value):
            rounded = sum((round_sig(v, s) for v, s in zip(part_values, part_sfs)), Decimal(0))
            checks[name] = bool(rounded == round_sig(total_value, aggregate_sf))

        part_sfs = [inferred_sf if p.category is Category.INFERRED else sf for p in parts]
        check('tonnes', [p.tonnes for p in parts], part_sfs, aggregate.tonnes)
        if 'contained' in columns:
            for v in variables:
                carrying = [(p.contained[v], s) for p, s in zip(parts, part_sfs) if v in p.contained]
                if carrying:
                    check(f"{v}_contained", [c for c, _ in carrying], [s for _, s in carrying],
                          aggregate.contained[v])
        return checks

    table: List[Tuple[str, ...]] = []
    sum_checks = []
    for category in shown:
        rows = statement.rows_for(category)
        is_inferred = category is Category.INFERRED
        row_sf = inferred_sf if is_inferred else sf
        for row in rows:
            table.append(tuple(labels(category.label, row) + figures(row, row_sf, is_inferred)))
        if subtotals and len(rows) > 1:
            aggregate = aggregate_rows(rows, label=f"{category.label} total")
            table.append(tuple(labels(aggregate.label) + figures(aggregate, row_sf, is_inferred)))
            sum_checks.append(dict(label=aggregate.label, adds_up=rounded_parts_add_up(rows, aggregate, row_sf)))
    aggregates = [(statement.total(members), members) for members in groups]
    if add_total:
        aggregates.append((statement.total(), present))
    for aggregate, members in aggregates:
        with_inferred = Category.INFERRED in members
        aggregate_sf = inferred_sf if with_inferred else sf
        table.append(tuple(labels(aggregate.label) + figures(aggregate, aggregate_sf, with_inferred)))
        parts = [r for r in statement.rows if r.category in members]
        sum_checks.append(dict(label=aggregate.label, categories=[c.value for c in members],
                               adds_up=rounded_parts_add_up(parts, aggregate, aggregate_sf)))

    has_inferred = Category.INFERRED in shown
    weighted = 'Grades are' if value_label == 'grade' else f"{value_label[0].upper()}{value_label[1:]} values are"
    weighted_note = f"{weighted} tonnage-weighted"
    if 'contained' in columns:        # the contained-content clause only when that column is shown
        weighted_note += "; contained content is computed from unrounded tonnes and grades, then rounded"
    generated = [f"Tonnes are reported at the reference point '{statement.reference_point}' on a "
                 f"{statement.density_basis} density basis.",
                 weighted_note + '.']
    rounding_note = f"Figures are rounded to {sf} significant figures"
    if has_inferred:
        rounding_note += (f"; Inferred figures, and totals that include them, are rounded to {inferred_sf} and "
                          f"marked '{qualifier.strip()}'")
    generated.append(rounding_note + '.')
    if sum_checks:
        generated.append(SUM_NOTE)
    all_notes = generated + [str(n) for n in notes]

    # Free text supplied by the user or carried by the rows; the generated notes around it are fixed wording.
    texts = [('note', str(n)) for n in notes]
    texts += [('reference_point', statement.reference_point or ''), ('qualifier', qualifier.strip())]
    if value_label != 'grade':                       # a custom label is free text; the default is fixed wording
        texts.append(('value_label', value_label))
    texts += [('variable', v) for v in variables]
    texts += [('domain', d) for d in dict.fromkeys(r.domain for r in statement.rows)]
    texts += [('product', p) for p in dict.fromkeys(r.product for r in statement.rows) if p is not None]
    flags = [dict(where=where, text=text, term=f.term, start=f.start, end=f.end, message=f.message)
             for where, text in texts for f in check_terms(text, whitelist=whitelist)]

    record = dict(sf=sf, inferred_sf=inferred_sf, qualifier=qualifier.strip(), has_inferred=has_inferred,
                  categories_shown=[c.value for c in shown], combined=[[c.value for c in g] for g in groups],
                  sum_checks=sum_checks, n_texts_checked=len(texts), grand_total_shown=bool(add_total),
                  whitelist=None if whitelist is None else list(whitelist), columns=list(columns),
                  value_label=value_label)
    return FormattedStatement(columns=header, rows=table, notes=all_notes, term_flags=flags, record=record)


def _refuse_contained_only_rows(rows: Iterable[StatementRow]) -> None:
    for row in rows:
        for variable, value in row.contained.items():
            grade = row.grades.get(variable)
            if grade is None or not math.isfinite(grade) or not math.isfinite(value):
                raise ValueError(f"row ({row.category.label}, {row.domain}, {row.source}) states contained "
                                 f"{variable!r} without a finite grade; contained content is never shown "
                                 f"without the corresponding tonnes and grade")
        for variable, grade in row.grades.items():
            if not math.isfinite(grade):
                raise ValueError(f"row ({row.category.label}, {row.domain}, {row.source}) has no finite "
                                 f"{variable!r} grade")
