"""Tests for standards/perc_2021/table1_items.py (B1)."""
import re

import pytest

from gempy_plugins.wip.resource_reporting.contracts import REPORT_ITEM_IDS, EvidenceItem, is_extra_id, validate_item_id
from gempy_plugins.wip.resource_reporting.run_record import RunRecord
from gempy_plugins.wip.resource_reporting.standards import perc_2021
from gempy_plugins.wip.resource_reporting.standards.perc_2021 import table1_items
from gempy_plugins.wip.resource_reporting.standards.perc_2021.table1_items import (
    MAX_PARAPHRASE_WORDS, TABLE1_ITEMS, Table1Item, evidence_index,
)

# Wording fragments our paraphrases must not use: checklist instruction verbs and a few
# short stock phrases (each under six words) typical of checklist prose, so a paraphrase
# cannot drift back towards the original wording. The full text is never used here.
FORBIDDEN_PHRASES = (
    'describe the', 'discuss whether', 'disclose and discuss', 'state the', 'present the', 'provide details',
    'nature and appropriateness', 'with the version number', 'data spacing and distribution',
    'alternative interpretations or models', 'defined reference point', 'reasonable prospects for eventual',
    'if not, why not', 'must be', 'should be',
)
FORBIDDEN_FIRST_WORDS = {'describe', 'discuss', 'disclose', 'state', 'present', 'provide', 'identify', 'report',
                         'demonstrate', 'indicate', 'document'}


def test_every_frozen_report_id_is_indexed():
    for producer, ids in REPORT_ITEM_IDS.items():
        for item_id in ids:
            if is_extra_id(item_id):
                assert item_id not in TABLE1_ITEMS
                continue
            assert item_id in TABLE1_ITEMS, item_id
            assert producer in TABLE1_ITEMS[item_id].gempy_support, (producer, item_id)


def test_item_fields():
    for key, item in TABLE1_ITEMS.items():
        assert isinstance(item, Table1Item) and item.item_id == key and validate_item_id(key) == key
        assert not is_extra_id(key)
        assert re.fullmatch(r'A?\d+\.\d+', item.section), item
        if key.startswith('T1-'):
            assert key[3:].startswith(item.section), item
        assert isinstance(item.gempy_support, tuple) and isinstance(item.in_scope, bool)
    out_of_scope = {k for k, item in TABLE1_ITEMS.items() if not item.in_scope}
    assert {'T1-3.6', 'T1-4.5(ix)', 'T1-5.5', 'T1-6.1', 'T1-9.1'} <= out_of_scope


def test_paraphrase_length_cap():
    for item in TABLE1_ITEMS.values():
        assert item.paraphrase.strip() == item.paraphrase and item.paraphrase
        assert len(item.paraphrase.split()) <= MAX_PARAPHRASE_WORDS == 8, item


def test_paraphrases_use_our_own_wording():
    for item in TABLE1_ITEMS.values():
        text = item.paraphrase.lower()
        for phrase in FORBIDDEN_PHRASES:
            assert phrase not in text, (item.item_id, phrase)
        assert text.split()[0].strip(':,') not in FORBIDDEN_FIRST_WORDS, item.item_id
    paraphrases = [item.paraphrase.lower() for item in TABLE1_ITEMS.values()]
    assert len(set(paraphrases)) == len(paraphrases)


def test_evidence_index():
    record = RunRecord('index')
    record.add('T1-4.2(ii)', 'parameter', {'cap_value': 12.5}, summary='Capping value chosen by the CP.')
    record.add('T1-4.3(i)', 'table', {}, summary='Grade-tonnage table.')
    record.add('X-evaluation-metrics', 'diagnostic', {}, summary='Error against synthetic truth.')
    record.add('T1-4.2(ii)', 'method', {}, summary='Compositing to a fixed length.')
    record.software_versions(['numpy'])
    index = evidence_index(record)
    assert list(index) == list(TABLE1_ITEMS)
    assert [i.summary for i in index['T1-4.2(ii)']] == ['Capping value chosen by the CP.', 'Compositing to a fixed length.']
    assert len(index['T1-4.2(iv)']) == 1 and len(index['T1-4.3(i)']) == 1
    assert index['T1-4.3'] == []                                  # exact-ID matching, no roll-up
    assert all(isinstance(i, EvidenceItem) for items in index.values() for i in items)
    assert 'X-evaluation-metrics' not in index
    assert sorted(k for k, v in index.items() if v) == ['T1-4.2(ii)', 'T1-4.2(iv)', 'T1-4.3(i)']
    assert all(v == [] for v in evidence_index(RunRecord('empty')).values())


@pytest.mark.parametrize('module', [perc_2021, table1_items])
def test_module_docstring_disclaimer(module):
    assert 'not a compliance tool' in module.__doc__.lower()
