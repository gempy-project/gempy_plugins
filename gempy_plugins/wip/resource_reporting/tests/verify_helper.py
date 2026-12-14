"""Shared test helpers for resource-reporting work (contract C12).

Two parts, both offline and deterministic:

* ``verify_array(item, name, rtol=, atol=)``: numerical approval test modelled on
  ``gempy_engine/tests/verify_helper.py``. Writes
  ``<test_file>.<test_name>.<name>.received.txt`` next to the test; inspect it and
  rename to ``.approved.txt``. Comparison is ``np.allclose`` on the parsed arrays,
  so small floating-point differences do not fail. approvaltests is imported lazily.
* Fixture builders, importable from any test directory (the pytest fixtures in
  ``conftest.py`` wrap them):

  - ``small_geological_model(geometry='dipping', resolution=(6, 4, 5))``: cached
    offline GemPy model (``make_geological_model``).
  - ``plane_embedding(shape=(6, 5, 1), split_at=3)``: tiny isotropic voxel embedding;
    ``split_at`` deactivates one x-slice so it has two components (fault-like).
  - ``tiny_drillholes(seed=0)``: dict of plain arrays for 4 vertical holes in the
    ``make_geological_model`` extent (``hole_id, from, to, xyz_mid, length, grade,
    density, logged_domain`` plus ``collar``), lognormal grades.
"""
from __future__ import annotations

import functools
import os
import re
from typing import Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# numerical approval testing
# ---------------------------------------------------------------------------

def _reporter():
    from approvaltests.reporters import PythonNativeReporter
    return PythonNativeReporter()


def verify_array(item, name: str, rtol: float = 1e-5, atol: float = 1e-5) -> None:
    """Approval-test a numeric array with ``np.allclose(rtol, atol)`` comparison."""
    from approvaltests import verify
    from approvaltests.namer import NamerFactory

    options = (NamerFactory.with_parameters(name)
               .with_comparator(comparator=_array_comparator(rtol=rtol, atol=atol))
               .with_reporter(reporter=_reporter()))
    if hasattr(item, 'detach'):
        item = item.detach().cpu().numpy()
    text = np.array2string(np.asarray(item, dtype=float), precision=6, separator=' ', max_line_width=np.inf,
                           threshold=np.inf)
    verify(text, options=options)


def parse_array_text(text: str) -> np.ndarray:
    """Parse ``np.array2string`` output (any dimension) back into a flat float array."""
    text = re.sub(r"tensor\(|\s*dtype=torch\.float[0-9]+|\)", "", text.replace("\r\n", "\n"))
    tokens = re.findall(r"nan|[-+]?inf|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", text)
    return np.array([float(t) for t in tokens])


def _array_comparator(rtol: float, atol: float):
    from approvaltests.core import Comparator

    class ArrayComparator(Comparator):
        def compare(self, received_path: str, approved_path: str) -> bool:
            import pathlib
            if not (os.path.exists(received_path) and os.path.exists(approved_path)):
                return False
            received = parse_array_text(pathlib.Path(received_path).read_text())
            approved = parse_array_text(pathlib.Path(approved_path).read_text())
            return received.shape == approved.shape and bool(
                np.allclose(received, approved, rtol=rtol, atol=atol, equal_nan=True))

    return ArrayComparator()


# ---------------------------------------------------------------------------
# offline fixture builders
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=8)
def small_geological_model(geometry: str = 'dipping', resolution: Tuple[int, int, int] = (6, 4, 5),
                           compute_gradients: bool = True):
    """Cached ``make_geological_model``; treat the returned model as read-only."""
    from gempy_plugins.property_estimation.examples.geological_models import make_geological_model
    return make_geological_model(geometry, tuple(resolution), compute_gradients=compute_gradients)


def plane_embedding(shape: Tuple[int, int, int] = (6, 5, 1), split_at: Optional[int] = 3):
    """Tiny isotropic voxel embedding with unit spacing; two components when ``split_at``."""
    from gempy_plugins.property_estimation.geological_coordinates import (
        AnisotropicGraph, GeologicalEmbedding, GeologicalMetricField)
    xyz = np.indices(shape).reshape(3, -1).T.astype(float)
    mask = np.ones(shape, bool)
    if split_at is not None:
        mask[split_at] = False
    metric = GeologicalMetricField.from_gradients(xyz, np.tile([0., 0., 1.], (len(xyz), 1)), mask,
                                                 anisotropy_ratio=1, metadata={'domain_keys': [[1, 0]]})
    return GeologicalEmbedding.from_graph(AnisotropicGraph.from_metric(metric), landmarks=8, dimensions=3)


def tiny_drillholes(seed: int = 0) -> dict:
    """Four vertical holes, 10 m samples from z=95 down to z=5, in extent [0,100]x[0,40]x[0,100]."""
    rng = np.random.default_rng(seed)
    collar = np.array([[20., 10., 100.], [40., 30., 100.], [60., 10., 100.], [80., 30., 100.]])
    hole_id, from_, to, xyz_mid = [], [], [], []
    for index, (x, y, z) in enumerate(collar):
        tops = np.arange(0., 100., 10.)
        hole_id += [f"DH{index + 1:02d}"] * len(tops)
        from_.append(tops)
        to.append(tops + 10.)
        xyz_mid.append(np.column_stack([np.full(len(tops), x), np.full(len(tops), y), z - tops - 5.]))
    from_, to, xyz_mid = np.concatenate(from_), np.concatenate(to), np.vstack(xyz_mid)
    grade = rng.lognormal(mean=0., sigma=.8, size=len(from_))
    density = 2.7 + .05 * rng.standard_normal(len(from_))
    logged_domain = np.where(xyz_mid[:, 2] < 40., 2, 1)
    return dict(hole_id=np.array(hole_id), **{'from': from_}, to=to, xyz_mid=xyz_mid, length=to - from_,
                grade=grade, density=density, logged_domain=logged_domain, collar=collar)
