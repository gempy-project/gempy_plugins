"""Offline fixtures for resource-reporting tests (contract C12).

Builders live in ``verify_helper.py`` so tests in other directories (e.g.
``property_estimation/tests``) can import them directly.
"""
import pytest

from .verify_helper import plane_embedding, small_geological_model, tiny_drillholes


@pytest.fixture(scope='session')
def dipping_model():
    """Two-horizon dipping model, resolution (6, 4, 5), gradients computed."""
    return small_geological_model('dipping', (6, 4, 5))


@pytest.fixture(scope='session')
def faulted_model():
    """Faulted two-horizon model, resolution (10, 4, 7): units split into two fault blocks."""
    return small_geological_model('faulted', (10, 4, 7))


@pytest.fixture(scope='session')
def split_plane_embedding():
    pytest.importorskip('torch')
    return plane_embedding((6, 5, 1), split_at=3)


@pytest.fixture
def drillhole_table():
    return tiny_drillholes(seed=0)
