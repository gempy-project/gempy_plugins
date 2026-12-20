"""Tests for ``standards/perc_2021/profile.py`` (C5): rounding, qualification, refusals, wording."""
import json

import numpy as np
import pytest

from gempy_plugins.property_estimation.block_model import BlockModel
from gempy_plugins.wip.resource_reporting.contracts import (
    REPORT_ITEM_IDS, Category, ClassificationResult, RPEEEResult, StatementRow,
)
from gempy_plugins.wip.resource_reporting.standards.perc_2021.profile import FormattedStatement, format_statement
from gempy_plugins.wip.resource_reporting.standards.perc_2021.rounding import SUM_NOTE
from gempy_plugins.wip.resource_reporting.statement import ResourceStatement, build_statement


def single_cell_statement(category):
    """One cell of 10,863,000 t at 8.23 % Cu (the B1 worked example) through build_statement."""
    bm = BlockModel(extent=(0, 1, 0, 1, 0, 1), resolution=(1, 1, 1), cell_centers=np.zeros((1, 3)),
                    cell_volume=10_863_000 / 2.5, lith=np.array([1]), fault=np.array([0]),
                    volume_fraction={(1, 0): np.array([1.])})
    bm.set_density(2.5, basis='dry')
    bm.add_field('cu', np.array([8.23]), unit='%')
    classification = ClassificationResult(np.array([Category(category).code], dtype=np.int8), 'Test rules',
                                          'Synthetic category.')
    return build_statement(bm, classification, RPEEEResult(np.array([True]), {}), {'cu': '%'},
                           reference_point='in situ', density_basis='dry', by=('category',))


def make_row(category, tonnes, grade, *, domain='all', contained=None, unit='%', factor=0.01, contained_unit='t'):
    return StatementRow(category=category, domain=domain, source='all', product=None, volume_m3=tonnes / 2.5,
                        tonnes=tonnes, grades={} if grade is None else {'cu': grade},
                        contained={'cu': tonnes * grade * factor} if contained is None else contained,
                        units={'cu': unit, 'cu_contained': contained_unit}, density_basis='dry',
                        reference_point='in situ')


def three_categories():
    return ResourceStatement.from_rows([make_row('measured', 1_240_000., 1.0), make_row('indicated', 1_240_000., 2.0),
                                        make_row('inferred', 3_000_000., 0.5)], metadata=dict(by=['category']))


def test_worked_example_through_build_statement():
    formatted = format_statement(single_cell_statement('indicated'), sf=2)
    assert isinstance(formatted, FormattedStatement)
    assert formatted.columns == ('Category', 'Tonnes', 'cu grade', 'cu contained')
    assert formatted.rows == [('Indicated', '11 Mt', '8.2 %', '890 kt')]     # 894,024.9 t Cu from unrounded values
    assert SUM_NOTE not in formatted.notes                                  # a single row has no total
    assert "reference point 'in situ'" in formatted.notes[0]


def test_contained_note_only_with_the_contained_column():
    """The generated note mentions contained content only when that column is shown
    (regression: it was emitted for tonnes-and-grades tables too)."""
    full = format_statement(three_categories(), sf=2)
    assert ("Grades are tonnage-weighted; contained content is computed from unrounded tonnes and grades, "
            "then rounded.") in full.notes
    without = format_statement(three_categories(), sf=2, columns=('tonnes', 'grades'))
    assert 'Grades are tonnage-weighted.' in without.notes
    assert not any('contained' in note for note in without.notes)
    assert without.columns == ('Category', 'Tonnes', 'cu grade')


def test_value_label_renames_headers_and_note_only():
    default = format_statement(three_categories(), sf=2, columns=('tonnes', 'grades'))
    quality = format_statement(three_categories(), sf=2, columns=('tonnes', 'grades'), value_label='quality')
    assert quality.columns == ('Category', 'Tonnes', 'cu quality')
    assert quality.rows == default.rows                                   # figures are unchanged
    assert 'Quality values are tonnage-weighted.' in quality.notes
    assert quality.record['value_label'] == 'quality' and default.record['value_label'] == 'grade'
    assert quality.term_flags == []
    for bad in ('', '  ', None):
        with pytest.raises(ValueError, match='value_label'):
            format_statement(three_categories(), sf=2, value_label=bad)


def test_inferred_rows_are_qualified():
    formatted = format_statement(single_cell_statement('inferred'), sf=2)
    assert formatted.rows == [('Inferred', 'approximately 11 Mt', 'approximately 8.2 %', 'approximately 890 kt')]
    formatted = format_statement(single_cell_statement('inferred'), sf=3, inferred_sf=1, qualifier='about')
    assert formatted.rows == [('Inferred', 'about 10 Mt', 'about 8 %', 'about 900 kt')]
    assert formatted.record['inferred_sf'] == 1 and formatted.record['qualifier'] == 'about'


def test_totals_sum_note_and_inferred_totals():
    formatted = format_statement(three_categories(), sf=2, combined=[('measured', 'indicated')])
    labels = [r[0] for r in formatted.rows]
    assert labels == ['Measured', 'Indicated', 'Inferred', 'Measured + Indicated', 'Total']
    combined = formatted.rows[3]
    assert combined[1] == '2.5 Mt'                       # 2,480,000 t; the rounded parts give 1.2 + 1.2 = 2.4
    assert combined[2] == '1.5 %'                        # (1.24*1 + 1.24*2) / 2.48
    assert formatted.rows[4][1] == 'approximately 5.5 Mt'   # a total that includes Inferred is qualified
    checks = {c['label']: c['adds_up'] for c in formatted.record['sum_checks']}
    assert checks['Measured + Indicated']['tonnes'] is False
    assert SUM_NOTE in formatted.notes


def test_category_subtotals_when_a_category_has_several_rows():
    statement = ResourceStatement.from_rows([make_row('measured', 1_000_000., 1.0, domain='oxide'),
                                             make_row('measured', 2_000_000., 2.0, domain='fresh')],
                                            metadata=dict(by=['category', 'domain']))
    formatted = format_statement(statement, sf=2)
    assert formatted.columns[:2] == ('Category', 'Domain')
    assert [r[:2] for r in formatted.rows] == [('Measured', 'oxide'), ('Measured', 'fresh'), ('Measured total', '')]
    assert formatted.rows[2][2:4] == ('3.0 Mt', '1.7 %')
    assert len(formatted.rows) == 3                       # one category: the grand total equals the subtotal row
    assert formatted.rows[2] != formatted.rows[0]


def test_contained_in_grams_keeps_digit_grouping():
    statement = ResourceStatement.from_rows([make_row('indicated', 1_000_000., 1.234567, unit='g/t', factor=1.,
                                                      contained_unit='g')])
    formatted = format_statement(statement, sf=3)
    assert formatted.rows == [('Indicated', '1.00 Mt', '1.23 g/t', '1,230,000 g')]


# ---------------------------------------------------------------------------
# refusals
# ---------------------------------------------------------------------------

def test_refuses_contained_without_tonnes_and_grades():
    with pytest.raises(ValueError, match='corresponding tonnes and grades'):
        format_statement(three_categories(), sf=2, columns=('tonnes', 'contained'))
    with pytest.raises(ValueError, match="'tonnes' is a required"):
        format_statement(three_categories(), sf=2, columns=('grades',))
    contained_only = ResourceStatement.from_rows([make_row('indicated', 1_000_000., None, contained={'cu': 1000.})])
    with pytest.raises(ValueError, match='without a finite grade'):
        format_statement(contained_only, sf=2)


def test_refuses_combined_totals_without_individual_categories():
    with pytest.raises(ValueError, match='individual'):
        format_statement(three_categories(), sf=2, categories=('inferred',), combined=[('measured', 'indicated')],
                         total=False)
    with pytest.raises(ValueError, match='grand total'):
        format_statement(three_categories(), sf=2, categories=('measured', 'indicated'))
    shown = format_statement(three_categories(), sf=2, categories=('measured', 'indicated'), total=False)
    assert [r[0] for r in shown.rows] == ['Measured', 'Indicated']
    with pytest.raises(ValueError, match='unclassified'):
        format_statement(three_categories(), sf=2, combined=[('indicated', 'unclassified')])
    with pytest.raises(ValueError, match='at least two'):
        format_statement(three_categories(), sf=2, combined=[('indicated',)])


@pytest.mark.parametrize('sf', [0, -1, 2.0, True, None])
def test_sf_is_a_required_positive_integer(sf):
    with pytest.raises(ValueError):
        format_statement(three_categories(), sf=sf)


def test_sf_has_no_default():
    with pytest.raises(TypeError):
        format_statement(three_categories())


# ---------------------------------------------------------------------------
# wording and evidence
# ---------------------------------------------------------------------------

def test_wording_flags_labels_and_notes():
    statement = ResourceStatement.from_rows([make_row('measured', 1e6, 1.0, domain='oxide ore'),
                                             make_row('indicated', 1e6, 1.0, domain='iron ore zone')])
    formatted = format_statement(statement, sf=2, notes=['Reserves will follow in a later study.'])
    flagged = {(f['where'], f['term'].lower()) for f in formatted.term_flags}
    assert flagged == {('domain', 'ore'), ('note', 'reserves')}
    assert formatted.notes[-1] == 'Reserves will follow in a later study.'   # flagged, never rewritten
    clean = format_statement(three_categories(), sf=2, combined=[('measured', 'indicated')])
    assert clean.term_flags == []                                            # generated notes pass the check


def test_evidence_items_and_markdown():
    formatted = format_statement(three_categories(), sf=2, inferred_sf=1)
    evidence = formatted.to_evidence()
    assert [e.item_id for e in evidence] == [REPORT_ITEM_IDS['wording.check_terms'][0], REPORT_ITEM_IDS['rounding'][0],
                                             *REPORT_ITEM_IDS['profile.format_statement']]
    assert [e.item_id for e in evidence[2:]] == ['C6.15', 'C6.16']
    assert evidence[1].payload['sf'] == 2 and evidence[1].payload['inferred_sf'] == 1
    assert evidence[1].payload['sum_note'] is True
    assert [e.kind for e in evidence[2:]] == ['note', 'note']                # notes of the refusals applied
    assert evidence[2].payload['grand_total_shown'] is True and evidence[2].payload['combined'] == []
    assert evidence[3].payload['contained_shown'] is True
    json.dumps([e.to_dict() for e in evidence])
    markdown = formatted.to_markdown()
    assert markdown.splitlines()[0] == '| Category | Tonnes | cu grade | cu contained |'
    assert 'approximately 3 Mt' in markdown


def test_accepts_plain_rows():
    rows = [make_row('measured', 1_240_000., 1.0)]
    assert format_statement(rows, sf=2).rows == [('Measured', '1.2 Mt', '1.0 %', '12 kt')]


def test_flagged_reference_point_is_reported_once():
    rows = [StatementRow(**{**make_row('measured', 1e6, 1.0).to_dict(), 'reference_point': 'ore pad'})]
    formatted = format_statement(rows, sf=2)
    assert [(f['where'], f['term']) for f in formatted.term_flags] == [('reference_point', 'ore')]
    assert formatted.to_evidence()[0].payload['flags'][0]['text'] == 'ore pad'
