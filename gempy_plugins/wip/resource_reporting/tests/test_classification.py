"""Tests for classification.py (C2).

Every numeric threshold below is a made-up *test convention*, used only to exercise
the code; none is a recommended value.
"""
import importlib
import inspect
import json
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest

from gempy_plugins.wip.resource_reporting import classification
from gempy_plugins.wip.resource_reporting.classification import (
    CP_DEFINED_LABEL, ClassificationCriteria, MajorityFilter, MinContiguousVolume, Rule, Smoothing,
    assign_categories,
)
from gempy_plugins.wip.resource_reporting.contracts import (
    REPORT_ITEM_IDS, Category, ClassificationResult, DiagnosticsKeys as K, jsonable,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
M, I, F, U = (Category.MEASURED.code, Category.INDICATED.code, Category.INFERRED.code, Category.UNCLASSIFIED.code)


def _criteria(rules, *, smoothing=None, fallback=Category.UNCLASSIFIED, label='Test convention (not a recommendation)'):
    return ClassificationCriteria(rules, 'Test rationale: thresholds chosen only to exercise the code.', label,
                                  smoothing, fallback)


def _block_model(lith3, fault3=None, cell_volume=1.):
    from gempy_plugins.property_estimation.block_model import BlockModel
    lith3 = np.asarray(lith3)
    resolution = lith3.shape
    fault3 = np.zeros_like(lith3) if fault3 is None else np.asarray(fault3)
    n = lith3.size
    return BlockModel(extent=(0, resolution[0], 0, resolution[1], 0, resolution[2]), resolution=resolution,
                      cell_centers=np.zeros((n, 3)), cell_volume=cell_volume, lith=lith3.reshape(-1),
                      fault=fault3.reshape(-1), volume_fraction={})


# Test convention: the code of the cell is read back from a single indicator 'x_code'.
_CODE_RULES = {Category.MEASURED: [Rule('x_code', '==', 1)], Category.INDICATED: [Rule('x_code', '==', 2)],
               Category.INFERRED: [Rule('x_code', '==', 3)]}


def _from_codes(codes, *, smoothing, block_model, fallback=Category.UNCLASSIFIED, overrides=None):
    codes = np.asarray(codes, dtype=float).reshape(-1)
    return assign_categories({'x_code': codes}, _criteria(_CODE_RULES, smoothing=smoothing, fallback=fallback),
                             block_model=block_model, overrides=overrides)


# ---------------------------------------------------------------------------
# rules: truth tables, NaN, ordering
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('op, expected', [
    ('<', [True, False, False, False]),
    ('<=', [True, True, False, False]),
    ('>', [False, False, True, False]),
    ('>=', [False, True, True, False]),
    ('==', [False, True, False, False]),
])
def test_rule_truth_table_and_nan_never_satisfies(op, expected):
    values = np.array([1., 2., 3., np.nan])
    np.testing.assert_array_equal(Rule('x', op, 2).evaluate(values), expected)


@pytest.mark.parametrize('kwargs', [
    dict(indicator='x', op='!=', value=1.), dict(indicator='x', op='<', value=float('nan')),
    dict(indicator='x', op='<', value=float('inf')), dict(indicator='x', op='<', value=True),
    dict(indicator='x', op='<', value='1'), dict(indicator='', op='<', value=1.),
])
def test_rule_validation(kwargs):
    with pytest.raises(ValueError):
        Rule(**kwargs)


def test_categories_evaluated_measured_first_whatever_dict_order():
    # Test convention: distance and hole-count rules; inserted INFERRED-first on purpose.
    rules = {Category.INFERRED: [Rule(K.DIST_NEAREST, '<=', 100)],
             Category.INDICATED: [Rule(K.DIST_NEAREST, '<=', 50), Rule(K.N_HOLES, '>=', 2)],
             Category.MEASURED: [Rule(K.DIST_NEAREST, '<', 20), Rule(K.N_HOLES, '>=', 3)]}
    dist = np.array([10., 10., 10., 40., 40., 80., 200., 20.])
    holes = np.array([3., 2., 1., 2., 1., 5., 5., 3.])
    result = assign_categories({K.DIST_NEAREST: dist, K.N_HOLES: holes}, _criteria(rules))
    assert isinstance(result, ClassificationResult) and result.category.dtype == np.int8
    #                                     M  I  F  I  F  F  U  I (20 is not < 20, but <= 50)
    np.testing.assert_array_equal(result.category, [M, I, F, I, F, F, U, I])
    assert result.record['evaluation_order'] == ['measured', 'indicated', 'inferred']
    assert list(result.record['rules']) == ['measured', 'indicated', 'inferred']
    assert result.record['category_results']['inferred'] == dict(cells_matching_all_rules=7, cells_assigned=3)
    assert result.record['counts']['after_rules'] == dict(measured=1, indicated=3, inferred=3, unclassified=1)


def test_all_rules_of_a_category_must_hold_and_missing_category_is_skipped():
    rules = {Category.MEASURED: [Rule('a', '>', 0), Rule('b', '>', 0)], Category.INFERRED: [Rule('a', '>', 0)]}
    result = assign_categories({'a': np.array([1., 1., -1.]), 'b': np.array([1., -1., 1.])}, _criteria(rules))
    np.testing.assert_array_equal(result.category, [M, F, U])
    assert 'indicated' not in result.record['rules']


def test_fallback_applies_to_unmatched_cells_but_not_to_no_data_cells():
    rules = {Category.MEASURED: [Rule('a', '<', 1), Rule('b', '<', 1)]}
    a = np.array([0., 5., np.nan, np.nan, 0.])
    b = np.array([0., 5., 0., np.nan, np.nan])
    result = assign_categories({'a': a, 'b': b}, _criteria(rules, fallback=Category.INFERRED))
    # cell 2/4: one indicator NaN -> rule fails -> fallback; cell 3: every indicator NaN -> no data
    np.testing.assert_array_equal(result.category, [M, F, F, U, F])
    assert result.record['no_data_cells'] == 1 and result.record['fallback_cells'] == 3
    assert result.record['nan_cells'] == dict(a=2, b=2)
    assert result.record['fallback'] == 'inferred' and 'NaN' in result.record['nan_policy']


def test_all_nan_indicator_rule_warns_and_is_recorded():
    rules = {Category.MEASURED: [Rule(K.SLOPE_OF_REGRESSION, '>=', .9)], Category.INFERRED: [Rule(K.N_HOLES, '>=', 1)]}
    indicators = {K.SLOPE_OF_REGRESSION: np.full(3, np.nan), K.N_HOLES: np.array([2., 0., np.nan])}
    with pytest.warns(UserWarning, match='never satisfied'):
        result = assign_categories(indicators, _criteria(rules))
    np.testing.assert_array_equal(result.category, [F, U, U])
    assert result.record['all_nan_rules'] == [dict(category='measured', rule='slope_of_regression >= 0.9')]


def test_accepts_any_mapping_and_records_estimation_method():
    class ReadOnlyIndicators(Mapping):
        def __init__(self, data):
            self._data, self.metadata = data, {K.ESTIMATION_METHOD: 'finite_feature_simple_kriging'}

        def __getitem__(self, key):
            return self._data[key]

        def __iter__(self):
            return iter(self._data)

        def __len__(self):
            return len(self._data)

    result = assign_categories(ReadOnlyIndicators({'a': np.array([0., 2.])}),
                               _criteria({Category.INDICATED: [Rule('a', '<', 1)]}))
    np.testing.assert_array_equal(result.category, [I, U])
    assert result.record['estimation_method'] == 'finite_feature_simple_kriging'


def test_accepts_duck_typed_mapping_without_abc_inheritance():
    class DuckIndicators:                    # behaves as a read-only mapping without inheriting Mapping
        def __init__(self, data):
            self._data = data

        def __getitem__(self, key):
            return self._data[key]

        def __contains__(self, key):
            return key in self._data

        def __iter__(self):
            return iter(self._data)

        def __len__(self):
            return len(self._data)

        def keys(self):
            return self._data.keys()

    result = assign_categories(DuckIndicators({'a': np.array([0., 2.])}),
                               _criteria({Category.INDICATED: [Rule('a', '<', 1)]}))
    np.testing.assert_array_equal(result.category, [I, U])
    with pytest.raises(ValueError, match='missing'):
        assign_categories(DuckIndicators({}), _criteria({Category.INDICATED: [Rule('a', '<', 1)]}))


# ---------------------------------------------------------------------------
# criteria validation
# ---------------------------------------------------------------------------

def test_missing_rationale_raises():
    rules = {Category.MEASURED: [Rule('a', '<', 1)]}
    with pytest.raises(TypeError):
        ClassificationCriteria(rules=rules, convention_label=None, smoothing=None, fallback=Category.UNCLASSIFIED)
    for blank in ('', '   ', None):
        with pytest.raises(ValueError, match='rationale'):
            ClassificationCriteria(rules, blank, None, None, Category.UNCLASSIFIED)


@pytest.mark.parametrize('missing', ['rules', 'rationale', 'convention_label', 'smoothing', 'fallback'])
def test_every_criteria_field_is_required(missing):
    kwargs = dict(rules={Category.MEASURED: [Rule('a', '<', 1)]}, rationale='r', convention_label=None,
                  smoothing=None, fallback=Category.UNCLASSIFIED)
    kwargs.pop(missing)
    with pytest.raises(TypeError):
        ClassificationCriteria(**kwargs)


@pytest.mark.parametrize('rules', [
    {}, {Category.MEASURED: []}, {Category.UNCLASSIFIED: [Rule('a', '<', 1)]}, {Category.MEASURED: Rule('a', '<', 1)},
    {Category.MEASURED: [('a', '<', 1)]}, {'best': [Rule('a', '<', 1)]},
])
def test_invalid_rules_raise(rules):
    with pytest.raises(ValueError):
        _criteria(rules)


def test_invalid_label_smoothing_and_fallback_raise():
    rules = {Category.MEASURED: [Rule('a', '<', 1)]}
    with pytest.raises(ValueError, match='convention_label'):
        _criteria(rules, label='  ')
    with pytest.raises(ValueError, match='smoothing'):
        _criteria(rules, smoothing=MajorityFilter(6, 1, False))
    with pytest.raises(ValueError):
        _criteria(rules, fallback='best guess')


def test_convention_label_none_is_recorded_as_cp_defined():
    rules = {Category.MEASURED: [Rule('a', '<', 1)]}
    result = assign_categories({'a': np.zeros(2)}, _criteria(rules, label=None))
    assert result.convention_label == CP_DEFINED_LABEL
    assert result.record['convention'] == dict(label='CP-defined', named_convention=None, source='CP-defined')
    named = assign_categories({'a': np.zeros(2)}, _criteria(rules, label='Example named convention'))
    assert named.convention_label == 'Example named convention'
    assert named.record['convention']['source'] == 'named convention'


def test_indicator_errors():
    criteria = _criteria({Category.MEASURED: [Rule('a', '<', 1), Rule('b', '<', 1)]})
    with pytest.raises(ValueError, match="'b'.*missing"):
        assign_categories({'a': np.zeros(3)}, criteria)
    with pytest.raises(ValueError, match='different lengths'):
        assign_categories({'a': np.zeros(3), 'b': np.zeros(4)}, criteria)
    with pytest.raises(ValueError, match='1-D'):
        assign_categories({'a': np.zeros((3, 1)), 'b': np.zeros((3, 1))}, criteria)
    with pytest.raises(ValueError, match='block_model has'):
        assign_categories({'a': np.zeros(3), 'b': np.zeros(3)}, criteria, block_model=_block_model(np.ones((2, 2, 1))))
    with pytest.raises(TypeError):
        assign_categories({'a': np.zeros(3)}, {'rules': {}})


@pytest.mark.parametrize('factory', [
    lambda: MajorityFilter(5, 1, False), lambda: MajorityFilter(6, 0, False), lambda: MajorityFilter(6, 1, 1),
    lambda: MinContiguousVolume(0., 6, (Category.MEASURED,), 'downgrade'),
    lambda: MinContiguousVolume(10., 6, (Category.UNCLASSIFIED,), 'downgrade'),
    lambda: MinContiguousVolume(10., 6, (), 'downgrade'),
    lambda: MinContiguousVolume(10., 6, Category.MEASURED, 'downgrade'),
    lambda: MinContiguousVolume(10., 6, (Category.MEASURED,), 'merge'),
    lambda: Smoothing(()), lambda: Smoothing(MajorityFilter(6, 1, False)), lambda: Smoothing(('majority',)),
])
def test_invalid_smoothing_parameters_raise(factory):
    with pytest.raises(ValueError):
        factory()


# ---------------------------------------------------------------------------
# smoothing
# ---------------------------------------------------------------------------

def test_majority_filter_removes_isolated_cell():
    codes = np.full((5, 5, 1), I)
    codes[2, 2, 0] = M
    bm = _block_model(np.ones((5, 5, 1), dtype=int))
    smoothing = Smoothing((MajorityFilter(connectivity=6, passes=1, include_unclassified=False),))
    result = _from_codes(codes, smoothing=smoothing, block_model=bm)
    assert (result.category == I).all()
    assert result.record['counts']['after_rules']['measured'] == 1
    assert result.record['counts']['after_smoothing']['measured'] == 0
    step = result.record['smoothing_steps'][0]
    assert step['method'] == 'majority_filter' and step['connectivity'] == 6 and step['passes'] == 1
    assert step['transitions'] == {'measured->indicated': 1} and step['cells_changed_per_pass'] == [1]
    assert 'more than half' in step['majority_rule']


def test_majority_filter_is_domain_bounded():
    codes = np.full((4, 3, 1), I)
    codes[3, :, 0] = M                       # a thin Measured column ...
    lith = np.ones((4, 3, 1), dtype=int)
    lith[3, :, 0] = 2                        # ... that is its own domain
    smoothing = Smoothing((MajorityFilter(26, 1, False),))
    bounded = _from_codes(codes, smoothing=smoothing, block_model=_block_model(lith))
    np.testing.assert_array_equal(bounded.category, codes.reshape(-1))
    # the same cells in one domain: the middle cell of the column is outvoted 3 to 2
    unbounded = _from_codes(codes, smoothing=smoothing, block_model=_block_model(np.ones((4, 3, 1), dtype=int)))
    assert unbounded.category.reshape(4, 3)[3, 1] == I
    # a different fault block also bounds the domain
    fault = np.zeros((4, 3, 1), dtype=int)
    fault[3, :, 0] = 1
    by_fault = _from_codes(codes, smoothing=smoothing, block_model=_block_model(np.ones((4, 3, 1), dtype=int), fault))
    np.testing.assert_array_equal(by_fault.category, codes.reshape(-1))


def test_majority_filter_does_not_wrap_around_grid_edges():
    codes = np.array([M, I, I, I, M]).reshape(5, 1, 1)
    result = _from_codes(codes, smoothing=Smoothing((MajorityFilter(6, 1, False),)),
                         block_model=_block_model(np.ones((5, 1, 1), dtype=int)))
    np.testing.assert_array_equal(result.category, [I, I, I, I, I])


def test_majority_filter_unclassified_and_no_data_cells():
    codes = np.full((3, 3, 1), float(I))
    codes[1, 1, 0] = 9.                      # matches no rule -> fallback (unclassified)
    bm = _block_model(np.ones((3, 3, 1), dtype=int))
    keep = _from_codes(codes, smoothing=Smoothing((MajorityFilter(26, 1, False),)), block_model=bm)
    assert keep.category.reshape(3, 3)[1, 1] == U
    fill = _from_codes(codes, smoothing=Smoothing((MajorityFilter(26, 1, True),)), block_model=bm)
    assert (fill.category == I).all()
    codes[1, 1, 0] = np.nan                  # no data: never given a category by smoothing
    no_data = _from_codes(codes, smoothing=Smoothing((MajorityFilter(26, 1, True),)), block_model=bm)
    assert no_data.category.reshape(3, 3)[1, 1] == U and no_data.record['no_data_cells'] == 1
    # cells above topography are never classified by rules, never vote and never change
    bm.masks['above_topography'] = np.zeros(9, dtype=bool)
    bm.masks['above_topography'][[0, 1, 2]] = True
    codes = np.full((3, 3, 1), float(I))
    codes[0, :, 0] = M
    above = _from_codes(codes, smoothing=Smoothing((MajorityFilter(26, 1, True),)), block_model=bm)
    np.testing.assert_array_equal(above.category, [U, U, U] + [I] * 6)
    assert above.record['above_topography_cells'] == 3 and above.record['no_data_cells'] == 3
    assert above.record['smoothing_steps'][0]['cells_changed'] == 0


def test_majority_filter_passes():
    codes = np.array([M, M, I, I, I, I, I]).reshape(7, 1, 1)
    bm = _block_model(np.ones((7, 1, 1), dtype=int))
    one = _from_codes(codes, smoothing=Smoothing((MajorityFilter(6, 1, False),)), block_model=bm)
    np.testing.assert_array_equal(one.category, codes.reshape(-1))      # 1 vs 1 neighbours: no strict majority
    codes = np.full((4, 4, 1), I)
    codes[0, 0, 0] = codes[0, 1, 0] = codes[1, 0, 0] = M                # L-shaped patch in a corner
    bm = _block_model(np.ones((4, 4, 1), dtype=int))
    one = _from_codes(codes, smoothing=Smoothing((MajorityFilter(26, 1, False),)), block_model=bm)
    assert np.flatnonzero(one.category == M).tolist() == [0]           # the corner keeps 2 of 3 votes
    two = _from_codes(codes, smoothing=Smoothing((MajorityFilter(26, 2, False),)), block_model=bm)
    assert (two.category == I).all() and two.record['smoothing_steps'][0]['cells_changed_per_pass'] == [2, 1]


def test_min_contiguous_volume_removes_small_patches_within_domain():
    codes = np.full((6, 4, 1), I)
    codes[0, 0:2, 0] = M                     # 2 cells = 20 m3
    codes[3:5, 0:2, 0] = M                   # 4 cells = 40 m3
    bm = _block_model(np.ones((6, 4, 1), dtype=int), cell_volume=10.)
    step = MinContiguousVolume(min_volume_m3=30., connectivity=6, categories=(Category.MEASURED,), action='downgrade')
    result = _from_codes(codes, smoothing=Smoothing((step,)), block_model=bm)
    expected = codes.copy()
    expected[0, 0:2, 0] = I
    np.testing.assert_array_equal(result.category, expected.reshape(-1))
    record = result.record['smoothing_steps'][0]
    assert record['components'] == {'measured': dict(components=2, components_reassigned=1)}
    assert record['min_volume_m3'] == 30. and record['action'] == 'downgrade'
    unclassify = MinContiguousVolume(30., 6, (Category.MEASURED,), 'unclassify')
    result = _from_codes(codes, smoothing=Smoothing((unclassify,)), block_model=bm)
    assert (result.category.reshape(6, 4)[0, 0:2] == U).all()
    # the 4-cell patch split by a domain boundary becomes two 20 m3 patches: both removed
    lith = np.ones((6, 4, 1), dtype=int)
    lith[4:, :, 0] = 2
    split = _from_codes(codes, smoothing=Smoothing((step,)), block_model=_block_model(lith, cell_volume=10.))
    assert (split.category != M).all()


def test_min_contiguous_volume_downgrade_rechecks_lower_categories():
    all_three = (Category.MEASURED, Category.INDICATED, Category.INFERRED)
    codes = np.full((5, 5, 1), F)
    codes[2, 2, 0] = M                       # isolated Measured cell in Inferred ground
    bm = _block_model(np.ones((5, 5, 1), dtype=int), cell_volume=1.)
    step = MinContiguousVolume(2., 6, (Category.MEASURED, Category.INDICATED), 'downgrade')
    result = _from_codes(codes, smoothing=Smoothing((step,)), block_model=bm)
    assert (result.category == F).all()
    assert result.record['smoothing_steps'][0]['transitions'] == {'measured->inferred': 1}
    # a small Measured core inside a small Indicated ring, in Inferred ground
    codes = np.full((5, 5, 1), F)
    codes[1:4, 1:4, 0] = I
    codes[2, 2, 0] = M
    small = MinContiguousVolume(10., 6, all_three, 'downgrade')
    assert (_from_codes(codes, smoothing=Smoothing((small,)), block_model=bm).category == F).all()
    ring_kept = MinContiguousVolume(5., 6, all_three, 'downgrade')
    kept = _from_codes(codes, smoothing=Smoothing((ring_kept,)), block_model=bm).category.reshape(5, 5)
    assert (kept[1:4, 1:4] == I).all() and (kept == I).sum() == 9


def test_three_dimensional_offsets_follow_resolution_order():
    resolution = (3, 4, 5)
    bm = _block_model(np.ones(resolution, dtype=int), cell_volume=1.)

    def flat(*ijk):
        return np.ravel_multi_index(ijk, resolution)

    codes = np.full(60, float(I))
    codes[[flat(0, 0, 0), flat(1, 1, 1)]] = M          # corner-adjacent pair: connected only with 26
    codes[[flat(2, 3, 4), flat(1, 2, 4)]] = M          # edge-adjacent pair: connected with 18 and 26
    n_measured = {}
    for connectivity in (6, 18, 26):
        step = MinContiguousVolume(2., connectivity, (Category.MEASURED,), 'unclassify')
        n_measured[connectivity] = int((_from_codes(codes, smoothing=Smoothing((step,)),
                                                    block_model=bm).category == M).sum())
    assert n_measured == {6: 0, 18: 2, 26: 4}
    codes = np.full(60, float(I))
    codes[flat(1, 2, 3)] = M                           # interior cell with 6 face neighbours
    result = _from_codes(codes, smoothing=Smoothing((MajorityFilter(6, 1, False),)), block_model=bm)
    assert (result.category == I).all()


def test_min_contiguous_volume_connectivity_and_categories():
    codes = np.full((4, 4, 1), F)
    codes[0, 0, 0] = codes[1, 1, 0] = codes[2, 2, 0] = M      # diagonal chain of 3 cells
    bm = _block_model(np.ones((4, 4, 1), dtype=int), cell_volume=1.)
    face = MinContiguousVolume(2., 6, (Category.MEASURED,), 'downgrade')
    corner = MinContiguousVolume(2., 26, (Category.MEASURED,), 'downgrade')
    assert (_from_codes(codes, smoothing=Smoothing((face,)), block_model=bm).category == M).sum() == 0
    assert (_from_codes(codes, smoothing=Smoothing((corner,)), block_model=bm).category == M).sum() == 3
    inferred_only = MinContiguousVolume(2., 6, (Category.INFERRED,), 'downgrade')
    assert (_from_codes(codes, smoothing=Smoothing((inferred_only,)), block_model=bm).category == M).sum() == 3


def test_smoothing_steps_applied_and_recorded_in_order_and_need_block_model():
    codes = np.full((5, 5, 1), I)
    codes[2, 2, 0] = M
    smoothing = Smoothing([MinContiguousVolume(2., 6, (Category.INDICATED,), 'downgrade'),
                           MajorityFilter(6, 1, False)])
    result = _from_codes(codes, smoothing=smoothing, block_model=_block_model(np.ones((5, 5, 1), dtype=int)))
    assert [s['method'] for s in result.record['smoothing_steps']] == ['min_contiguous_volume', 'majority_filter']
    assert [s['index'] for s in result.record['smoothing_steps']] == [0, 1]
    assert result.record['smoothing'] == smoothing.to_record()
    with pytest.raises(ValueError, match='needs block_model'):
        _from_codes(codes, smoothing=smoothing, block_model=None)


# ---------------------------------------------------------------------------
# overrides
# ---------------------------------------------------------------------------

def test_overrides_applied_last_in_order_and_recorded():
    codes = np.full((5, 5, 1), I)
    first = np.zeros(25, dtype=bool)
    first[12] = True                         # centre cell, which the majority filter would not change anyway
    second = np.zeros(25, dtype=bool)
    second[[12, 13]] = True
    overrides = [(first, Category.MEASURED, 'Test reason: twinned holes'),
                 (second, 'inferred', 'Test reason: metallurgy pending')]
    result = _from_codes(codes, smoothing=Smoothing((MajorityFilter(6, 1, False),)),
                         block_model=_block_model(np.ones((5, 5, 1), dtype=int)), overrides=overrides)
    assert result.category[12] == F and result.category[13] == F and (np.delete(result.category, [12, 13]) == I).all()
    first_record, second_record = result.record['overrides']
    assert first_record == dict(index=0, category='measured', reason='Test reason: twinned holes', cells=1,
                                cells_changed=1, transitions={'indicated->measured': 1})
    assert second_record['transitions'] == {'measured->inferred': 1, 'indicated->inferred': 1}
    assert result.record['counts']['after_smoothing']['indicated'] == 25
    assert result.record['counts']['after_overrides'] == dict(measured=0, indicated=23, inferred=2, unclassified=0)


def test_override_wins_over_smoothing():
    codes = np.full((3, 3, 1), I)
    mask = np.zeros(9, dtype=bool)
    mask[4] = True
    result = _from_codes(codes, smoothing=Smoothing((MajorityFilter(26, 1, False),)),
                         block_model=_block_model(np.ones((3, 3, 1), dtype=int)),
                         overrides=[(mask, Category.MEASURED, 'Test reason: isolated by CP decision')])
    assert result.category[4] == M


@pytest.mark.parametrize('override', [
    (np.ones(4, dtype=int), Category.MEASURED, 'reason'), (np.ones(3, dtype=bool), Category.MEASURED, 'reason'),
    (np.ones(4, dtype=bool), Category.MEASURED, ''), (np.ones(4, dtype=bool), Category.MEASURED),
    (np.ones(4, dtype=bool), 'best', 'reason'),
])
def test_invalid_override_raises(override):
    criteria = _criteria({Category.MEASURED: [Rule('a', '<', 1)]})
    with pytest.raises(ValueError):
        assign_categories({'a': np.zeros(4)}, criteria, overrides=[override])


# ---------------------------------------------------------------------------
# evidence, real block model, hygiene
# ---------------------------------------------------------------------------

def test_result_round_trips_to_evidence():
    codes = np.full((5, 5, 1), float(I))
    codes[2, 2, 0] = M
    codes[0, 0, 0] = np.nan
    mask = np.zeros(25, dtype=bool)
    mask[24] = True
    result = _from_codes(codes, smoothing=Smoothing((MajorityFilter(6, 1, False),)),
                         block_model=_block_model(np.ones((5, 5, 1), dtype=int)),
                         overrides=[(mask, Category.INFERRED, 'Test reason')])
    assert result.record == json.loads(json.dumps(result.record)) == jsonable(result.record)
    items = result.to_evidence()
    assert [item.item_id for item in items] == list(REPORT_ITEM_IDS['contracts.ClassificationResult']) == ['T1-4.4(i)']
    payload = json.loads(json.dumps(items[0].to_dict()))['payload']
    assert payload['record'] == result.record and payload['rationale'] == result.rationale
    assert payload['cell_counts'] == {'measured': 0, 'indicated': 23, 'inferred': 1, 'unclassified': 1}
    rebuilt = ClassificationResult(np.asarray(result.category), result.convention_label, payload['rationale'],
                                   payload['record'])
    assert rebuilt.to_evidence()[0].to_dict() == items[0].to_dict()


def test_smoothing_on_block_model_from_geological_model(dipping_model):
    from gempy_plugins.property_estimation.block_model import BlockModel
    bm = BlockModel.from_geo_model(dipping_model)
    rng = np.random.default_rng(0)
    codes = np.where(rng.random(bm.n_cells) < .1, float(M), float(I))
    result = _from_codes(codes, smoothing=Smoothing((MajorityFilter(26, 2, False),)), block_model=bm)
    assert result.category.shape == (bm.n_cells,)
    assert result.record['counts']['after_smoothing']['measured'] < result.record['counts']['after_rules']['measured']
    for step in result.record['smoothing_steps']:
        assert set(step['transitions']) <= {'measured->indicated', 'indicated->measured'}


def test_classification_imports_without_optional_dependencies():
    code = ("import sys, importlib\n"
            "importlib.import_module('gempy_plugins.wip.resource_reporting.classification')\n"
            "print(sorted(m for m in ('pandas', 'pyvista', 'matplotlib', 'gstools', 'approvaltests', "
            "'gempy_probability', 'mmgpy') if m in sys.modules))\n")
    result = subprocess.run([sys.executable, '-c', code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-3000:]
    assert result.stdout.strip().splitlines()[-1] == '[]'


def _functions(module):
    for name, obj in vars(module).items():
        if getattr(obj, '__module__', None) != module.__name__:
            continue
        if inspect.isfunction(obj):
            yield obj
        elif inspect.isclass(obj):
            yield from (f for f in vars(obj).values() if inspect.isfunction(f))


def test_classification_signatures_have_no_numeric_defaults():
    module = importlib.import_module('gempy_plugins.wip.resource_reporting.classification')
    checked = 0
    for function in _functions(module):          # public and private, including dataclass __init__s
        for parameter in inspect.signature(function).parameters.values():
            default = parameter.default
            assert isinstance(default, bool) or not isinstance(default, (int, float)), \
                f"{function.__qualname__}({parameter.name}={default!r})"
        checked += 1
    assert checked > 10


def test_criteria_and_smoothing_fields_have_no_default_at_all():
    for cls in (Rule, MajorityFilter, MinContiguousVolume, Smoothing, ClassificationCriteria):
        parameters = list(inspect.signature(cls).parameters.values())
        assert parameters and all(p.default is inspect.Parameter.empty for p in parameters), cls.__name__
    parameters = inspect.signature(assign_categories).parameters
    assert parameters['criteria'].default is inspect.Parameter.empty
    assert classification.__all__ and not hasattr(classification, 'PRESETS')
