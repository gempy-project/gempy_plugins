"""Smoke test: the worked examples run end to end as scripts (offline, Agg backend).

Each example runs in a subprocess from the repository root, with this checkout first on
``PYTHONPATH`` (so an editable install of another checkout is not picked up), the
matplotlib Agg backend and a private temporary folder for its figures and run record.
Set ``RR_SKIP_EXAMPLES=1`` to skip these tests.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
EXAMPLES = ('metallic_resource',)
TIME_LIMIT_S = 120   # runtime budget of a gallery example on CPU, with margin (target 90 s)

pytestmark = pytest.mark.skipif(os.environ.get('RR_SKIP_EXAMPLES') == '1',
                                reason='examples skipped with RR_SKIP_EXAMPLES=1')


@pytest.mark.parametrize('name', EXAMPLES)
def test_example_runs_within_budget(name, tmp_path):
    path = [str(REPO_ROOT)] + ([os.environ['PYTHONPATH']] if os.environ.get('PYTHONPATH') else [])
    env = dict(os.environ, MPLBACKEND='Agg', PYTHONPATH=os.pathsep.join(path), TMPDIR=str(tmp_path))
    command = [sys.executable, '-m', f'gempy_plugins.wip.resource_reporting.examples.{name}']
    start = time.monotonic()
    try:
        process = subprocess.run(command, cwd=REPO_ROOT, env=env, capture_output=True, text=True,
                                 timeout=TIME_LIMIT_S)
    except subprocess.TimeoutExpired:
        pytest.fail(f"{name} did not finish within {TIME_LIMIT_S} s")
    elapsed = time.monotonic() - start
    assert process.returncode == 0, f"{name} failed:\n{process.stdout[-2000:]}\n{process.stderr[-4000:]}"
    assert elapsed < TIME_LIMIT_S, f"{name} took {elapsed:.0f} s (budget {TIME_LIMIT_S} s)"
    assert 'T1-4.2(iv) evidence' in process.stdout, "the 'Built with' cell did not print the software evidence"
    written = sorted(p.name for p in tmp_path.rglob('*') if p.is_file())
    assert 'run_record.json' in written and 'extrapolation.png' in written, written
