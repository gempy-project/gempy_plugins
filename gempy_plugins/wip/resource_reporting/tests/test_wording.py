"""Tests for standards/perc_2021/wording.py (B1)."""
import pytest

from gempy_plugins.wip.resource_reporting.standards.perc_2021 import wording
from gempy_plugins.wip.resource_reporting.standards.perc_2021.wording import DEFAULT_WHITELIST, TermFlag, check_terms


@pytest.mark.parametrize('text', [
    'The iron ore deposit hosts an estimated 11 Mt of mineralisation.',
    'Iron Ore resources',
    'iron ores from the northern domain',
    'core samples and more drilling',
    'we preserve the drill core',
    'Mineral Resources are estimated in situ.',
    '',
])
def test_clean_text_passes(text):
    assert check_terms(text) == []


@pytest.mark.parametrize('text, term', [
    ('11 Mt of ore tonnes at 8.2 %', 'ore'),
    ('The reserves total 11 Mt.', 'reserves'),
    ('Mineral Reserves are reported here', 'Reserves'),
    ('a single reserve block', 'reserve'),
    ('ORE grade', 'ORE'),
    ('the orebody dips north', 'orebody'),
    ('the ore body dips north', 'ore body'),
    ('ore-body geometry', 'ore-body'),
])
def test_flagged_terms(text, term):
    flags = check_terms(text)
    assert [f.term for f in flags] == [term]
    flag = flags[0]
    assert isinstance(flag, TermFlag) and text[flag.start:flag.end] == term and flag.message


def test_whitelist_only_covers_the_phrase():
    text = 'iron ore and copper ore'
    flags = check_terms(text)
    assert [(f.term, f.start) for f in flags] == [('ore', text.rindex('ore'))]


def test_custom_whitelist_replaces_default():
    text = 'iron ore and manganese ore'
    assert [f.start for f in check_terms(text, whitelist=DEFAULT_WHITELIST + ('manganese ore',))] == []
    assert len(check_terms(text, whitelist=['manganese ore'])) == 1
    assert len(check_terms(text, whitelist=[])) == 2


def test_text_is_never_rewritten_and_flags_are_ordered():
    text = 'Reserves of ore'
    flags = check_terms(text)
    assert text == 'Reserves of ore'
    assert [f.start for f in flags] == sorted(f.start for f in flags) and len(flags) == 2


def test_non_string_rejected():
    with pytest.raises(TypeError):
        check_terms(None)
    with pytest.raises(TypeError):
        check_terms('iron ore', whitelist='iron ore')


def test_module_docstring_disclaimer():
    assert 'not a compliance tool' in wording.__doc__.lower()
