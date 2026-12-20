"""Tests for the C1 extension of ConditioningData (A1)."""
import numpy as np
import pytest

from gempy_plugins.property_estimation.conditioning_data import ConditioningData
from gempy_plugins.property_estimation.domains import compute_domains
from gempy_plugins.wip.resource_reporting.tests.verify_helper import small_geological_model


def test_positional_call_unchanged():
    data = ConditioningData([0., 1.], [0., 1.], [0., 1.], [3., 4.])
    assert (data.hole_id, data.length, data.weights, data.name, data.domain_method) == (None,) * 5
    assert len(data) == 2


def test_keyword_fields_are_stored_and_validated():
    data = ConditioningData([0, 1, 2], [0, 1, 2], [0, 1, 2], [1, 2, 3], hole_id=['A', 'A', 'B'],
                            length=[1, 2, 3], weights=[.5, .5, 1], name='cu_pct')
    assert data.hole_id.shape == (3,) and data.length.dtype == float and data.weights.dtype == float
    assert data.name == 'cu_pct'
    with pytest.raises(ValueError):
        ConditioningData([0, 1], [0, 1], [0, 1], [1, 2], hole_id=['A'])
    with pytest.raises(ValueError):
        ConditioningData([0, 1], [0, 1], [0, 1], [1, 2], weights=[1, 2, 3])
    with pytest.raises(TypeError):
        ConditioningData([0], [0], [0], [1], name=3)
    with pytest.raises(TypeError):
        ConditioningData([0], [0], [0], [1], ['A'])  # the new fields are keyword-only


def _model_and_domains(geometry):
    model = small_geological_model(geometry, (6, 4, 5))
    lith, fault, _ = compute_domains(model)
    return model, lith, fault


def test_for_domain_propagates_c1_fields():
    model, lith, fault = _model_and_domains('dipping')
    centers = model.grid.regular_grid.values
    n = len(centers)
    data = ConditioningData(*centers.T, np.arange(n, dtype=float), hole_id=np.arange(n) % 4,
                            length=np.full(n, 2.), weights=np.linspace(.1, 1, n), name='grade')
    data.assign_domains(model, lith, fault)
    assert data.domain_method == 'nearest_cell'
    key = (int(lith.ravel()[0]), int(fault.ravel()[0]))
    subset = data.for_domain(key)
    mask = (lith.ravel() == key[0]) & (fault.ravel() == key[1])
    np.testing.assert_array_equal(subset.values, data.values[mask])
    np.testing.assert_array_equal(subset.hole_id, data.hole_id[mask])
    np.testing.assert_array_equal(subset.length, data.length[mask])
    np.testing.assert_array_equal(subset.weights, data.weights[mask])
    assert subset.name == 'grade' and subset.domain_method == 'nearest_cell'
    plain = ConditioningData(*centers.T, np.zeros(n))
    plain.assign_domains(model, lith, fault)
    assert plain.for_domain(key).hole_id is None


def test_assign_domains_rejects_unknown_method():
    model, lith, fault = _model_and_domains('dipping')
    with pytest.raises(ValueError):
        ConditioningData([1.], [1.], [1.], [1.]).assign_domains(model, lith, fault, method='closest')


@pytest.mark.parametrize('geometry', ['dipping', 'faulted'])
def test_exact_matches_nearest_cell_at_cell_centres(geometry):
    model, lith, fault = _model_and_domains(geometry)
    active_before = model.grid.active_grids
    solutions_before = model.solutions
    centers = model.grid.regular_grid.values
    exact = ConditioningData(*centers.T, np.zeros(len(centers)))
    exact.assign_domains(model, lith, fault, method='exact')
    assert exact.domain_method == 'exact'
    np.testing.assert_array_equal(exact.lith_id, lith.ravel())
    np.testing.assert_array_equal(exact.fault_id, fault.ravel())
    # the caller's model is untouched (exact mode works on a deep copy)
    assert model.grid.active_grids == active_before and model.solutions is solutions_before


def test_exact_resolves_contacts_inside_cells():
    model, lith, fault = _model_and_domains('dipping')
    z = np.linspace(1., 99., 99)
    xyz = np.column_stack([np.full_like(z, 41.), np.full_like(z, 15.), z])
    exact = ConditioningData(*xyz.T, np.zeros(len(z)))
    exact.assign_domains(model, lith, fault, method='exact')
    nearest = ConditioningData(*xyz.T, np.zeros(len(z)))
    nearest.assign_domains(model, lith, fault)
    # lith ids decrease upwards, and exact contacts do not follow the 20 m cell stair-step
    assert np.all(np.diff(exact.lith_id) <= 0) and len(np.unique(exact.lith_id)) == 3
    assert np.any(exact.lith_id != nearest.lith_id)
    empty = ConditioningData([], [], [], [])
    empty.assign_domains(model, lith, fault, method='exact')
    assert len(empty.lith_id) == 0 and empty.domain_method == 'exact'
