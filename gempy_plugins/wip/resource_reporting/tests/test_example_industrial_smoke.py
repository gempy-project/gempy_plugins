"""Smoke test of ``examples/industrial_mineral_quality.py`` (owner: F2).

The example is executed once, in-process with ``runpy`` (matplotlib on the Agg backend),
and checked through facts in its namespace, never through ``run_id`` or ``created_utc``.
It is therefore not in ``test_examples_smoke.EXAMPLES``, but it shares that file's skip
rule (``RR_SKIP_EXAMPLES`` set to anything but ``0``) and runtime budget. The source
checks (gallery convention, wording) always run, since they only parse the file.
"""
import ast
import math
import re
import time
from pathlib import Path

import numpy as np
import pytest

from .test_examples_smoke import SKIP_EXAMPLES, SKIP_REASON, TIME_LIMIT_S

EXAMPLE = Path(__file__).resolve().parent.parent / 'examples' / 'industrial_mineral_quality.py'
PRODUCTS = ('high-calcium limestone', 'raw-mix feed')


# ---------------------------------------------------------------------------
# source checks (no execution)
# ---------------------------------------------------------------------------

def _source() -> str:
    return EXAMPLE.read_text(encoding='utf-8')


def test_example_follows_gallery_convention():
    """The rules of gempy's ``test/test_docs_conventions.py``, applied to this example."""
    source = _source()
    docstring = ast.get_docstring(ast.parse(source), clean=False) or ''
    match = re.search(r'^\.\. admonition:: Requirements\s*$', docstring, re.MULTILINE)
    assert match, "module docstring needs a '.. admonition:: Requirements' box"
    body = []
    for line in docstring[match.end():].splitlines()[1:]:
        if line.strip() and not line.startswith((' ', '\t')):
            break
        body.append(line)
    body = '\n'.join(body)
    assert re.search(r'^\s+:class:\s+note\s*$', body, re.MULTILINE)
    for name in ('Install', 'Beyond core GemPy', 'Maturity', 'Maintained in'):
        assert re.search(rf'^\s+:{re.escape(name)}:\s+\S', body, re.MULTILINE), name
    assert re.search(r'^\s+:Maturity:\s+wip\s*$', body, re.MULTILINE)
    assert 'gempy_plugins' in re.search(r'^\s+:Install:\s+(.*)$', body, re.MULTILINE).group(1)
    assert re.search(r"^# Built with\s*\n# ([-=^~\"'`#*+])\1{3,}\s*$", source, re.MULTILINE)
    assert 'importlib.metadata' in source and 'PackageNotFoundError' in source
    assert source.lstrip().startswith('"""') and '# %%' in source


def test_example_wording():
    lowered = _source().lower()
    # The forbidden labels are assembled from parts so this file never contains them.
    for phrase in ('compli' + 'ant', 'perc ' + 'classification', 'com' + 'pliance with'):
        assert phrase not in lowered, phrase
    assert 'not a compliance tool' in lowered
    assert 'no co-kriging' in lowered
    assert 'blending' in lowered
    assert lowered.count('cp-defined for this synthetic example') >= 10


# ---------------------------------------------------------------------------
# execution
# ---------------------------------------------------------------------------

_ELAPSED = {}


@pytest.fixture(scope='module')
def namespace():
    if SKIP_EXAMPLES:
        pytest.skip(SKIP_REASON)
    pytest.importorskip('gstools')
    matplotlib = pytest.importorskip('matplotlib')
    matplotlib.use('Agg')
    import runpy

    import matplotlib.pyplot as plt

    start = time.monotonic()
    try:
        result = runpy.run_path(str(EXAMPLE), run_name='__main__')
        _ELAPSED['seconds'] = time.monotonic() - start
        yield result
    finally:
        plt.close('all')


def test_runs_within_budget(namespace):
    assert _ELAPSED['seconds'] < TIME_LIMIT_S, f"took {_ELAPSED['seconds']:.0f} s (budget {TIME_LIMIT_S} s)"


def test_non_additive_modulus_is_refused(namespace):
    assert namespace['lsf_refused'] is True
    derived = namespace['block_model'].metadata['derived_variables']
    assert sorted(name for name, definition in derived.items() if not definition['additive']) == ['LSF', 'SM']
    assert np.isnan(namespace['field_set']['LSF'].variance).all()


def test_two_products_with_priority_and_as_mined_basis(namespace):
    quality = namespace['quality']
    assert quality.record['products'] == list(PRODUCTS)
    assert quality.record['bases'] == ['as-mined']
    meets, assigned = quality.record['cells_meeting_limits'], quality.record['assigned_cells']
    assert all(assigned[p] > 0 for p in PRODUCTS)
    assert meets['raw-mix feed'] > assigned['raw-mix feed']          # priority decided some blocks
    statement = namespace['statement']
    assert {row.product for row in statement.rows} == set(PRODUCTS)
    assert set(namespace['formatted']) == set(PRODUCTS)


def test_statement_categories_sum_to_total(namespace):
    statement = namespace['statement']
    categories = {c.value for c in statement.categories}
    assert {'measured', 'indicated', 'inferred'} <= categories
    totals = statement.category_totals()
    assert math.isclose(sum(t.tonnes for t in totals.values()), statement.total().tonnes, rel_tol=1e-12)
    assert all(row.reference_point == namespace['reference_point'] for row in statement.rows)
    assert all(row.density_basis == 'dry' for row in statement.rows)


def test_extraction_steps_and_contiguity(namespace):
    extraction = namespace['extraction']
    assert list(extraction.steps) == ['quality', 'permitted area', 'contiguity']
    assert np.array_equal(extraction.mask, np.logical_and.reduce(list(extraction.steps.values())))
    parts = namespace['contiguity_parts']
    assert sum(p.record['removed_volume_m3'] for p in parts.values()) > 0
    assert all(p.record['kept_volume_m3'] > 0 for p in parts.values())


def test_ratio_of_aggregates_differs_from_aggregate_of_ratios(namespace):
    rows = namespace['derived_rows']
    assert len(rows) == len(namespace['statement'].rows)
    for row, aggregate in rows:
        assert math.isclose(aggregate.tonnes, row.tonnes, rel_tol=1e-9)
        for name in ('LSF', 'SM'):
            assert np.isfinite(aggregate.values[name])
            assert not math.isclose(aggregate.values[name], aggregate.mean_of_cell_values[name], rel_tol=1e-6)


def test_run_record_evidence(namespace):
    record = namespace['record']
    ids = set(record.item_ids())
    expected = {'T1-4.1(i)', 'T1-4.2(ii)', 'T1-4.2(iii)', 'T1-4.2(iv)', 'T1-4.3', 'T1-4.4(i)', 'T1-4.5(v)',
                'T1-4.5(vi)', 'T1-4.5(vii)', 'C6.19', 'C6.22', 'C6.15', 'C6.16',
                'T1-A4.1(iv)', 'T1-A4.1(vi)', 'T1-A4.1(viii)'}
    assert expected <= ids
    software = record.by_item('T1-4.2(iv)')
    assert len(software) == 1 and getattr(software[0].kind, 'value', software[0].kind) == 'software'
    assert namespace['classification'].convention_label == 'CP-defined'
    assert record.to_json()                               # serialisable
