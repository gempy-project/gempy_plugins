"""Tests for run_record.py (B1)."""
import json
from pathlib import Path

import numpy as np
import pytest

from gempy_plugins.resource_reporting import run_record as run_record_module
from gempy_plugins.resource_reporting.contracts import (
    REPORT_ITEM_IDS, ClassificationResult, EvidenceItem, EvidenceKind, RPEEEResult,
)
from gempy_plugins.resource_reporting.run_record import RunRecord


def _record():
    record = RunRecord('Synthetic deposit, run 1', metadata={'created_utc': '2026-01-01T00:00:00+00:00', 'seed': 7})
    record.add('T1-4.2(ii)', EvidenceKind.PARAMETER, {'cap_value': 12.5, 'unit': 'g/t', 'n_capped': np.int64(3)},
               summary='Grades capped at a CP-chosen value.')
    record.add('C6.7', 'diagnostic', {'max_distance_m': np.float64(85.0), 'share': [0.1, np.nan]},
               artefacts=('figures/extrapolation.png',), summary='Extrapolated share of Inferred tonnes.')
    record.add('T1-4.2(ii)', 'method', {'estimator': 'ordinary'}, summary='Ordinary kriging with a search.')
    return record


def test_add_validates_and_keeps_order():
    record = _record()
    assert [i.item_id for i in record.items] == ['T1-4.2(ii)', 'C6.7', 'T1-4.2(ii)']
    assert [i.kind for i in record.by_item('T1-4.2(ii)')] == ['parameter', 'method']
    assert record.item_ids() == ['T1-4.2(ii)', 'C6.7']
    assert record.items[1].artefacts == ('figures/extrapolation.png',)
    with pytest.raises(ValueError):
        record.add('4.2(ii)', 'method', {}, summary='bad id')
    with pytest.raises(ValueError):
        record.add('T1-4.2(ii)', 'opinion', {}, summary='bad kind')
    with pytest.raises(ValueError):
        record.add('T1-4.2(ii)', 'method', {}, summary=' ')
    with pytest.raises(TypeError):
        record.add('T1-4.2(ii)', 'method', {})          # summary is keyword-only and required
    with pytest.raises(ValueError):
        record.by_item('not-an-id')
    assert len(record.items) == 3


def test_extend_with_reports_and_items():
    record = RunRecord('extend')
    record.extend(ClassificationResult(np.array([1, 2, 3, 0], dtype=np.int8), 'Site rules 2026', 'Spacing-based.'))
    record.extend(RPEEEResult(np.array([True, False, True, True]), record={'cutoff': 0.3}))
    record.extend([EvidenceItem('X-evaluation-metrics', 'diagnostic', 'Error against synthetic truth.')])
    assert record.item_ids() == ['T1-4.4(i)', 'T1-4.3', 'X-evaluation-metrics']
    with pytest.raises(TypeError):
        record.extend([EvidenceItem('T1-4.3', 'note', 'ok'), {'item_id': 'T1-4.3'}])
    assert len(record.items) == 3                      # nothing appended from the rejected batch


def test_software_versions_item():
    record = RunRecord('versions')
    item = record.software_versions(['numpy', 'definitely-not-installed-pkg'])
    assert item is record.items[-1]
    assert item.item_id == REPORT_ITEM_IDS['RunRecord.software_versions'][0] == 'T1-4.2(iv)'
    assert item.kind == 'software'
    assert item.payload['packages']['numpy'] == np.__version__
    assert item.payload['packages']['definitely-not-installed-pkg'] is None
    assert 'definitely-not-installed-pkg' in item.summary and item.payload['python']
    default = record.software_versions()
    assert set(run_record_module.DEFAULT_PACKAGES) == set(default.payload['packages'])
    assert default.payload['packages']['numpy'] == np.__version__
    with pytest.raises(TypeError):
        record.software_versions('numpy')


def test_software_versions_records_imported_modules_and_mismatch(monkeypatch):
    """Editable installs can leave installed metadata behind the imported code, so the
    imported ``__version__`` and path are recorded next to it (sys.modules only)."""
    import sys
    import types

    record = RunRecord('versions')
    item = record.software_versions(['numpy', 'definitely-not-installed-pkg'])
    assert item.payload['imported']['numpy'] == dict(version=np.__version__,
                                                     path=str(Path(np.__file__).resolve().parent))
    assert item.payload['imported']['definitely-not-installed-pkg'] is None
    assert item.payload['version_mismatch'] == [] and 'differs' not in item.summary

    stale = types.ModuleType('definitely_not_installed_pkg')
    stale.__version__ = '9.9.9+local'
    monkeypatch.setitem(sys.modules, 'definitely_not_installed_pkg', stale)
    monkeypatch.setattr(np, '__version__', np.__version__ + '+local.build')     # local labels are ignored
    item = record.software_versions(['numpy', 'definitely-not-installed-pkg'])
    assert item.payload['imported']['definitely-not-installed-pkg'] == dict(version='9.9.9+local', path=None)
    assert item.payload['version_mismatch'] == ['definitely-not-installed-pkg']
    assert ('Imported version differs from installed metadata for definitely-not-installed-pkg '
            '(9.9.9+local imported, no metadata installed).') in item.summary


def test_json_round_trip(tmp_path):
    record = _record()
    record.software_versions(['numpy'])
    text = record.to_json()
    data = json.loads(text)
    assert data['title'] == record.title and data['metadata']['seed'] == 7
    assert data['items'][0]['payload']['n_capped'] == 3
    assert data['items'][1]['payload']['share'] == [0.1, None]     # NaN -> null
    assert text == record.to_json()                                # deterministic
    restored = RunRecord.from_json(text)
    assert restored.to_json() == text
    assert restored.metadata == record.metadata and restored.title == record.title
    assert [i.to_dict() for i in restored.items] == [i.to_dict() for i in record.items]
    assert restored.items[1].artefacts == ('figures/extrapolation.png',)

    path = tmp_path / 'run.json'
    assert record.to_json(str(path)) == path.read_text(encoding='utf-8')
    assert RunRecord.from_json(path).to_json() == text
    assert RunRecord.from_json(str(path)).to_json() == text


def test_created_timestamp_is_recorded():
    record = RunRecord('timestamp')
    assert record.metadata['created_utc'].endswith('+00:00')
    with pytest.raises(ValueError):
        RunRecord('')


def test_markdown_groups_by_item(tmp_path):
    record = _record()
    text = record.to_markdown()
    assert text.startswith('# Synthetic deposit, run 1\n')
    assert 'not a compliance tool' in text.lower()
    assert text.count('## T1-4.2(ii)') == 1 and text.count('## C6.7') == 1
    assert text.index('## T1-4.2(ii)') < text.index('## C6.7')
    section = text[text.index('## T1-4.2(ii)'):text.index('## C6.7')]
    assert 'Grades capped' in section and 'Ordinary kriging' in section
    assert '`figures/extrapolation.png`' in text and '"max_distance_m": 85.0' in text
    path = tmp_path / 'run.md'
    assert record.to_markdown(str(path)) == path.read_text(encoding='utf-8')
    assert 'No evidence recorded.' in RunRecord('empty').to_markdown()


def test_module_docstring_disclaimer():
    assert 'not a compliance tool' in run_record_module.__doc__.lower()


def test_run_id_is_stable_kept_when_supplied_and_restored():
    record = RunRecord('Run with an id')
    run_id = record.metadata['run_id']
    assert isinstance(run_id, str) and len(run_id) == 32
    assert RunRecord('Another run').metadata['run_id'] != run_id
    assert RunRecord.from_json(record.to_json()).metadata['run_id'] == run_id
    assert RunRecord('Supplied', metadata={'run_id': 'run-42'}).metadata['run_id'] == 'run-42'


def test_plugin_version_is_its_own_not_gempys():
    """G1: ``gempy_plugins.__version__`` is the plugin's installed version, so run records cite it correctly."""
    import importlib.metadata

    import gempy_plugins
    try:
        installed = importlib.metadata.version('gempy_plugins')
    except importlib.metadata.PackageNotFoundError:
        pytest.skip('gempy_plugins is not installed (source tree only)')
    assert gempy_plugins.__version__ == installed
