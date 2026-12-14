"""Tests for standards/perc_2021/rounding.py (B1)."""
import inspect
from decimal import Decimal

import numpy as np
import pytest

from gempy_plugins.wip.resource_reporting.contracts import Category, StatementRow, rows_total
from gempy_plugins.wip.resource_reporting.standards.perc_2021 import rounding
from gempy_plugins.wip.resource_reporting.standards.perc_2021.rounding import (
    SUM_NOTE, format_grade, format_tonnes, qualify_inferred, round_sig, sum_note,
)


def test_worked_example_two_significant_figures():
    assert round_sig(10_863_000, 2) == Decimal(11_000_000)
    assert round_sig(8.23, 2) == Decimal('8.2')
    assert format_tonnes(10_863_000, 2) == '11 Mt'
    assert format_grade(8.23, '%', 2) == '8.2 %'


@pytest.mark.parametrize('value, sf, expected', [
    (0.125, 2, '0.13'),          # half-up; numpy round-half-even gives 0.12
    (0.135, 2, '0.14'),
    (2.5, 1, '3'),               # Python round() gives 2
    (2.675, 3, '2.68'),          # binary float is 2.67499...; repr-based rounding keeps the written tie
    (1250, 2, '1.3E+3'),
    (-0.125, 2, '-0.13'),        # ties away from zero
    (9.96, 2, '10'),             # carry into a new digit keeps 2 sf
    (1_000_000, 2, '1.0E+6'),    # trailing zero kept as significant
    (0.000123456, 3, '0.000123'),
    (np.float64(8.25), 2, '8.3'),
    (np.int64(10_863_000), 2, '1.1E+7'),
    (Decimal('0.0045'), 1, '0.005'),
    (0, 2, '0'),
])
def test_round_half_up(value, sf, expected):
    result = round_sig(value, sf)
    assert isinstance(result, Decimal)
    assert result == Decimal(expected)
    if result != 0:
        assert len(result.as_tuple().digits) == sf


@pytest.mark.parametrize('value, sf', [(float('nan'), 2), (float('inf'), 2), (1.0, 0), (1.0, -1), (1.0, 1.5), (1.0, True)])
def test_round_sig_rejects_bad_input(value, sf):
    with pytest.raises(ValueError):
        round_sig(value, sf)


def test_round_sig_rejects_non_numbers():
    with pytest.raises(TypeError):
        round_sig('8.23', 2)


@pytest.mark.parametrize('tonnes, sf, expected', [
    (999_600, 3, '1.00 Mt'),     # suffix follows the rounded value
    (123_456, 2, '120 kt'),
    (850.4, 2, '850 t'),
    (2_345_678_901, 2, '2.3 Gt'),
    (0, 2, '0 t'),
])
def test_format_tonnes(tonnes, sf, expected):
    assert format_tonnes(tonnes, sf) == expected


def test_format_tonnes_and_grade_validation():
    with pytest.raises(ValueError):
        format_tonnes(-5.0, 2)
    with pytest.raises(ValueError):
        format_grade(8.23, '', 2)
    assert format_grade(0.000123456, 'g/t', 2) == '0.00012 g/t'


def test_sf_is_required_everywhere():
    for function in (round_sig, format_tonnes, format_grade, sum_note):
        assert inspect.signature(function).parameters['sf'].default is inspect.Parameter.empty


def test_qualify_inferred():
    assert qualify_inferred('10 Mt', Category.INFERRED) == 'approximately 10 Mt'
    assert qualify_inferred('10 Mt', 'inferred') == 'approximately 10 Mt'
    assert qualify_inferred('approximately 10 Mt', 'inferred') == 'approximately 10 Mt'
    for category in (Category.MEASURED, Category.INDICATED, Category.UNCLASSIFIED):
        assert qualify_inferred('10 Mt', category) == '10 Mt'
    assert qualify_inferred('10 Mt', 'inferred', qualifier='about') == 'about 10 Mt'
    with pytest.raises(ValueError):
        qualify_inferred('10 Mt', 'possible')


def test_sum_note():
    assert sum_note([1.24, 1.24], 2) == SUM_NOTE          # 1.2 + 1.2 != 2.5
    assert sum_note([1.2, 1.3], 2) is None
    assert sum_note([1.0, 2.0], 2, total=3.04) is None
    assert sum_note([], 2) is None


def test_contained_metal_from_unrounded_values():
    # Contained content uses unrounded tonnes and grade; rounding happens afterwards.
    tonnes, grade = 10_863_000.0, 8.23 / 100
    contained = tonnes * grade
    assert round_sig(contained, 2) == Decimal('8.9E+5')
    rounded_first = round_sig(tonnes, 2) * round_sig(grade, 2)
    assert round_sig(rounded_first, 2) != round_sig(contained, 2)

    rows = [StatementRow(c, 'all', 'all', None, t / 2.7, t, {'cu': 1.0}, {'cu': t * 0.01},
                         {'cu': '%', 'cu_contained': 't'}, 'dry', 'in situ')
            for c, t in ((Category.MEASURED, 1_240_000.0), (Category.INDICATED, 1_240_000.0))]
    total, _ = rows_total(rows)
    assert sum_note([r.tonnes for r in rows], 2, total=total) == SUM_NOTE


def test_module_docstring_disclaimer():
    assert 'not a compliance tool' in rounding.__doc__.lower()
