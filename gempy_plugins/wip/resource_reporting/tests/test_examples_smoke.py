"""Smoke test: the metallic worked example runs end to end as a script (offline, Agg backend).

The example runs once, in a subprocess from the repository root, with this checkout first
on ``PYTHONPATH`` (so an editable install of another checkout is not picked up), the
matplotlib Agg backend and a private temporary folder for its figures and run record.
Loose checks then pin the qualitative claims of its narrative through the run record it
writes and its printed evidence index (no approvals: engine numerics move the counts).

The industrial-mineral example runs once too, in-process, in
``test_example_industrial_smoke.py`` (its checks read the example's namespace). Both
files share the skip rule and the runtime budget defined here: set ``RR_SKIP_EXAMPLES``
to any value other than ``0`` to skip running the examples.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
#: examples run by this file; ``industrial_mineral_quality`` runs in its own smoke test.
EXAMPLES = ('metallic_resource',)
TIME_LIMIT_S = 90          # runtime budget of a gallery example on CPU (the examples take about 4 s and 8 s)
SKIP_EXAMPLES = os.environ.get('RR_SKIP_EXAMPLES', '').strip() not in ('', '0')
SKIP_REASON = 'examples skipped with RR_SKIP_EXAMPLES'

pytestmark = pytest.mark.skipif(SKIP_EXAMPLES, reason=SKIP_REASON)


def _run(name: str, out_dir: Path):
    path = [str(REPO_ROOT)] + ([os.environ['PYTHONPATH']] if os.environ.get('PYTHONPATH') else [])
    env = dict(os.environ, MPLBACKEND='Agg', PYTHONPATH=os.pathsep.join(path), TMPDIR=str(out_dir))
    command = [sys.executable, '-m', f'gempy_plugins.wip.resource_reporting.examples.{name}']
    start = time.monotonic()
    try:
        process = subprocess.run(command, cwd=REPO_ROOT, env=env, capture_output=True, text=True,
                                 timeout=TIME_LIMIT_S)
    except subprocess.TimeoutExpired:
        pytest.fail(f"{name} did not finish within {TIME_LIMIT_S} s")
    return process, time.monotonic() - start


@pytest.fixture(scope='module', params=EXAMPLES)
def example_run(request, tmp_path_factory):
    out_dir = tmp_path_factory.mktemp(request.param)
    process, elapsed = _run(request.param, out_dir)
    return request.param, process, elapsed, out_dir


def test_example_runs_within_budget(example_run):
    name, process, elapsed, out_dir = example_run
    assert process.returncode == 0, f"{name} failed:\n{process.stdout[-2000:]}\n{process.stderr[-4000:]}"
    assert elapsed < TIME_LIMIT_S, f"{name} took {elapsed:.0f} s (budget {TIME_LIMIT_S} s)"
    assert 'T1-4.2(iv) evidence' in process.stdout, "the 'Built with' cell did not print the software evidence"
    assert 'installed metadata' in process.stdout and 'imported' in process.stdout
    written = sorted(p.name for p in out_dir.rglob('*') if p.is_file())
    assert 'run_record.json' in written and 'extrapolation.png' in written, written


def test_metallic_narrative_holds(example_run):
    """The qualitative claims of the metallic narrative, read from its own outputs."""
    name, process, _, out_dir = example_run
    if name != 'metallic_resource':
        pytest.skip('narrative checks are for the metallic example')
    assert process.returncode == 0, process.stderr[-4000:]
    (path,) = out_dir.rglob('run_record.json')
    items = json.loads(path.read_text())['items']

    # cross-validation by hole: the west block validates better than the east block
    west, east = [i['payload']['statistics'] for i in items if i['summary'].startswith('Cross-validation')]
    assert west['mean_squared_standardized_error'] < east['mean_squared_standardized_error']

    # extraction test: the shell binds (fewer cells pass both than the cut-off alone) and
    # the minimum contiguous volume removes nothing
    (extraction,) = [i['payload']['record'] for i in items if i['item_id'] == 'T1-4.3' and i['kind'] == 'parameter']
    steps = extraction['step_retained_cells']
    assert [p['steps'] for p in extraction['parts']] == [['cutoff'], ['shell'], ['contiguity']]
    assert extraction['retained_cells'] < steps['cutoff']
    assert steps['contiguity'] == extraction['retained_cells']

    # evidence index: T1-4.2(iii) is the only in-scope item left for the CP to complete
    to_complete = [line.split()[0] for line in process.stdout.splitlines() if line.rstrip().endswith('CP to complete')]
    assert to_complete == ['T1-4.2(iii)'], to_complete
