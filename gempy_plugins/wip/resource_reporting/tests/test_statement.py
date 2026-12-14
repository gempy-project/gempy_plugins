"""Tests for ``statement`` (C5): unrounded rows, totals, source split, diff and evidence.

Block models are built by direct construction. The hand-checked model has six
100 m3 cells with a per-domain density mapping and a mixed cell, so per-domain tonnes
must come from ``cell_tonnes`` (volume x fraction x domain density):

    cell             0     1          2    3    4    5
    (1,0) fraction   1     0.6        0    0    0    0      density 2.0
    (2,0) fraction   0     0.4        1    1    1    0      density 3.0
    (3,0) fraction   0     0          0    0    0    1      density 2.5
    cu %             1     2          3    4    5    6
    category         M     M          I    Inf  U    I
    rpeee mask       T     T          T    T    T    F
"""
import importlib
import inspect
import json
import math

import numpy as np
import pytest

from gempy_plugins.property_estimation.block_model import BlockModel
from gempy_plugins.property_estimation.tonnage import cell_tonnes
from gempy_plugins.wip.resource_reporting.contracts import (
    REPORT_ITEM_IDS, Category, ClassificationResult, EvidenceKind, MiningSource, RPEEEResult, StatementRow, rows_total,
)
from gempy_plugins.wip.resource_reporting.statement import (
    ResourceStatement, StatementDiff, aggregate_rows, build_statement,
)

M, I, INF, U = (Category.MEASURED.code, Category.INDICATED.code, Category.INFERRED.code,
                Category.UNCLASSIFIED.code)


def hand_model():
    fractions = {(1, 0): np.array([1, .6, 0, 0, 0, 0]), (2, 0): np.array([0, .4, 1, 1, 1, 0]),
                 (3, 0): np.array([0, 0, 0, 0, 0, 1.])}
    lith = np.array([1, 1, 2, 2, 2, 3])
    bm = BlockModel(extent=(0, 6, 0, 1, 0, 1), resolution=(6, 1, 1), cell_centers=np.zeros((6, 3)),
                    cell_volume=100., lith=lith, fault=np.zeros(6, dtype=int), volume_fraction=fractions)
    bm.set_density({(1, 0): 2.0, (2, 0): 3.0, (3, 0): 2.5}, basis='dry')
    bm.add_field('cu', np.array([1., 2., 3., 4., 5., 6.]), unit='%')
    return bm


def hand_inputs():
    classification = ClassificationResult(np.array([M, M, I, INF, U, I], dtype=np.int8), 'Test rules 2026',
                                          'Synthetic categories for a unit test.')
    rpeee = RPEEEResult(np.array([True, True, True, True, True, False]), dict(cutoff='synthetic'),
                        steps=dict(cutoff=np.array([True, True, True, True, True, False])))
    return classification, rpeee


def hand_statement(**kwargs):
    kwargs.setdefault('reference_point', 'in situ')
    kwargs.setdefault('density_basis', 'dry')
    kwargs.setdefault('by', ('category', 'domain'))
    return build_statement(hand_model(), *hand_inputs(), {'cu': '%'}, **kwargs)


def row(statement, category, domain='all', source='all', product=None):
    matches = [r for r in statement.rows
               if (r.category, r.domain, r.source, r.product) == (Category(category), domain, source, product)]
    assert len(matches) == 1, statement.rows
    return matches[0]


# ---------------------------------------------------------------------------
# rows and totals
# ---------------------------------------------------------------------------

def test_hand_checked_rows_with_mixed_cell_and_domain_densities():
    statement = hand_statement()
    assert [(r.category, r.domain) for r in statement.rows] == [
        (Category.MEASURED, '1,0'), (Category.MEASURED, '2,0'), (Category.INDICATED, '2,0'),
        (Category.INFERRED, '2,0')]
    measured_upper = row(statement, 'measured', '1,0')
    assert measured_upper.tonnes == pytest.approx(200. + 120.)          # 100*1*2 + 100*0.6*2
    assert measured_upper.volume_m3 == pytest.approx(160.)
    assert measured_upper.grades['cu'] == pytest.approx(440. / 320.)    # (200*1 + 120*2) / 320
    assert measured_upper.contained['cu'] == pytest.approx(4.4)         # 440 t% / 100 -> t
    assert measured_upper.units == {'cu': '%', 'cu_contained': 't'}
    measured_lower = row(statement, 'measured', '2,0')
    assert measured_lower.tonnes == pytest.approx(120.)                 # 100*0.4*3, not the blended density
    assert measured_lower.contained['cu'] == pytest.approx(2.4)
    assert row(statement, 'indicated', '2,0').tonnes == pytest.approx(300.)
    assert row(statement, 'inferred', '2,0').contained['cu'] == pytest.approx(12.)
    for r in statement.rows:
        assert r.density_basis == 'dry' and r.reference_point == 'in situ' and r.source == 'all'
        assert r.contained['cu'] == pytest.approx(r.tonnes * r.grades['cu'] / 100.)


def test_unclassified_and_cells_outside_rpeee_are_never_rows():
    statement = hand_statement()
    assert all(r.category is not Category.UNCLASSIFIED for r in statement.rows)
    assert not any(r.grades['cu'] in (5., 6.) for r in statement.rows)
    excluded = statement.metadata['excluded_tonnes']
    assert excluded['unclassified_in_rpeee'] == pytest.approx(300.)     # cell 4
    assert excluded['classified_outside_rpeee'] == pytest.approx(250.)  # cell 5
    assert excluded['outside_domains'] == pytest.approx(0.)


def test_unrounded_categories_sum_to_totals():
    statement = hand_statement()
    totals = statement.category_totals()
    assert list(totals) == [Category.MEASURED, Category.INDICATED, Category.INFERRED]
    assert totals[Category.MEASURED].tonnes == pytest.approx(440.)
    assert totals[Category.MEASURED].grades['cu'] == pytest.approx(680. / 440.)
    assert totals[Category.MEASURED].contained['cu'] == pytest.approx(6.8)
    grand = statement.total()
    assert grand.tonnes == math.fsum(t.tonnes for t in totals.values())
    assert grand.contained['cu'] == math.fsum(t.contained['cu'] for t in totals.values())
    assert (grand.tonnes, grand.contained['cu']) == rows_total(statement.rows, 'cu')
    assert grand.tonnes == pytest.approx(1040.) and grand.contained['cu'] == pytest.approx(27.8)
    # independent check: cell_tonnes over every domain at once, per category
    category, rpeee = hand_inputs()
    tonnes = cell_tonnes(hand_model())
    for cat, total in totals.items():
        assert total.tonnes == pytest.approx(tonnes[rpeee.mask & (category.category == cat.code)].sum(), rel=1e-12)
    assert statement.metadata['tonnes_check']['measured']['cells'] == pytest.approx(440.)


def test_unsplit_domains_merge_into_one_row_per_category():
    statement = hand_statement(by=('category',))
    measured = row(statement, 'measured')
    assert measured.tonnes == pytest.approx(440.)
    assert measured.grades['cu'] == pytest.approx(680. / 440.)


def test_domain_groups_restrict_and_record_material_outside():
    statement = hand_statement(domains={'upper': (1, 0)})
    assert [(r.category, r.domain) for r in statement.rows] == [(Category.MEASURED, 'upper')]
    assert statement.rows[0].tonnes == pytest.approx(320.)
    assert statement.metadata['excluded_tonnes']['outside_domains'] == pytest.approx(120. + 300. + 300.)
    with pytest.raises(ValueError, match='share keys'):
        hand_statement(domains={'a': ((1, 0), (2, 0)), 'b': (2, 0)})


def test_contained_units_and_overrides():
    bm = hand_model()
    bm.add_field('au', np.full(6, 2.), unit='g/t')
    classification, rpeee = hand_inputs()
    statement = build_statement(bm, classification, rpeee, {'cu': '%', 'au': 'g/t'}, reference_point='in situ',
                                density_basis='dry', by=('category',),
                                contained_units={'au': ('oz', 1 / 31.1034768)})
    measured = row(statement, 'measured')
    assert measured.units['au_contained'] == 'oz'
    assert measured.contained['au'] == pytest.approx(440. * 2. / 31.1034768)
    bm.add_field('ree', np.ones(6), unit='lb/st')
    with pytest.raises(ValueError, match='no contained unit'):
        build_statement(bm, classification, rpeee, {'ree': 'lb/st'}, reference_point='in situ',
                        density_basis='dry')
    with pytest.raises(ValueError, match='block model records'):
        build_statement(bm, classification, rpeee, {'cu': 'g/t'}, reference_point='in situ', density_basis='dry')


# ---------------------------------------------------------------------------
# sources and products
# ---------------------------------------------------------------------------

def test_split_by_source():
    pit = np.array([True, True, True, False, False, False])
    statement = hand_statement(by=('category', 'source'),
                               source_masks={MiningSource.OPEN_PIT: pit, 'underground': ~pit})
    assert row(statement, 'measured', source='open_pit').tonnes == pytest.approx(440.)
    assert row(statement, 'inferred', source='underground').tonnes == pytest.approx(300.)
    first = statement.to_evidence()[0]
    assert first.item_id == 'T1-4.5(v)' and 'open_pit, underground' in first.summary
    assert first.payload['tonnes_by_source']['underground'] == {'measured': 0., 'indicated': 0., 'inferred': 300.}
    json.dumps(first.to_dict())


def test_source_masks_must_be_disjoint_and_cover_reported_cells():
    pit = np.array([True, True, True, False, False, False])
    with pytest.raises(ValueError, match='overlap'):
        hand_statement(by=('category', 'source'), source_masks={'open_pit': pit, 'underground': np.ones(6, bool)})
    with pytest.raises(ValueError, match='no source mask'):
        hand_statement(by=('category', 'source'), source_masks={'open_pit': pit})
    with pytest.raises(ValueError, match='reserved'):
        hand_statement(source_masks={'all': np.ones(6, bool)})


def test_unsplit_statement_says_so_in_evidence():
    first = hand_statement().to_evidence()[0]
    assert first.payload['split_by_source'] is False
    assert 'not split by mining source' in first.summary


def test_products_from_rpeee_product_id():
    classification, _ = hand_inputs()
    product = np.array([0, 1, 1, 0, -1, -1])
    rpeee = RPEEEResult(np.array([True, True, True, True, False, False]), {}, product_id=product)
    statement = build_statement(hand_model(), classification, rpeee, {'cu': '%'}, reference_point='saleable',
                                density_basis='dry', by=('category',), product_names={0: 'lump', 1: 'fines'})
    assert row(statement, 'measured', product='lump').tonnes == pytest.approx(200.)
    assert row(statement, 'measured', product='fines').tonnes == pytest.approx(240.)   # 120 + 120
    assert row(statement, 'inferred', product='lump').tonnes == pytest.approx(300.)
    assert statement.metadata['products'] == {'0': 'lump', '1': 'fines'}
    orphan = RPEEEResult(np.ones(6, bool), {}, product_id=product)
    with pytest.raises(ValueError, match='product -1'):
        build_statement(hand_model(), classification, orphan, {'cu': '%'}, reference_point='saleable',
                        density_basis='dry')


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------

def test_required_arguments_and_consistency_checks():
    with pytest.raises(ValueError, match='reference_point'):
        hand_statement(reference_point=' ')
    with pytest.raises(ValueError):
        hand_statement(density_basis='moist')
    with pytest.raises(ValueError, match="differs from the block model"):
        hand_statement(density_basis='wet')
    wet = hand_statement(density_basis='wet', density=2.0)               # explicit density may carry another basis
    assert wet.density_basis == 'wet'
    with pytest.raises(ValueError, match="include 'category'"):
        hand_statement(by=('domain',))
    classification, rpeee = hand_inputs()
    with pytest.raises(ValueError, match='shape'):
        build_statement(hand_model(), classification, RPEEEResult(np.ones(5, bool), {}), {'cu': '%'},
                        reference_point='in situ', density_basis='dry')


def test_missing_grade_or_density_in_a_reported_cell_raises():
    bm = hand_model()
    bm.add_field('cu', np.array([1., np.nan, 3., 4., 5., 6.]), unit='%')
    with pytest.raises(ValueError, match="no 'cu' grade"):
        build_statement(bm, *hand_inputs(), {'cu': '%'}, reference_point='in situ', density_basis='dry')
    bm = hand_model()
    bm.set_density({(1, 0): 2.0, (3, 0): 2.5}, basis='dry')             # (2,0) has no density
    with pytest.raises(ValueError, match='no density'):
        build_statement(bm, *hand_inputs(), {'cu': '%'}, reference_point='in situ', density_basis='dry')


def test_resource_statement_rejects_unclassified_and_mixed_rows():
    base = dict(domain='all', source='all', product=None, volume_m3=1., tonnes=1., grades={'cu': 1.},
                contained={'cu': .01}, units={'cu': '%', 'cu_contained': 't'}, density_basis='dry',
                reference_point='in situ')
    with pytest.raises(ValueError, match='unclassified'):
        ResourceStatement.from_rows([StatementRow(category='unclassified', **base)])
    with pytest.raises(ValueError, match='reference_point'):
        ResourceStatement.from_rows([StatementRow(category='measured', **base),
                                     StatementRow(category='indicated', **{**base, 'reference_point': 'ROM'})])
    with pytest.raises(ValueError, match='repeat'):
        ResourceStatement.from_rows([StatementRow(category='measured', **base)] * 2)


def test_real_model_statement_matches_cell_tonnes(dipping_model):
    bm = BlockModel.from_geo_model(dipping_model)
    bm.set_density(2.7, basis='wet')
    grade = 1. + bm.cell_centers[:, 0] / 100.
    bm.add_field('zn', grade, unit='%')
    key = sorted(bm.volume_fraction)[0]
    in_key = bm.volume_fraction[key] > 0
    category = np.where(in_key, I, U).astype(np.int8)
    category[np.flatnonzero(in_key)[::2]] = INF
    classification = ClassificationResult(category, 'Test rules', 'Synthetic categories.')
    rpeee = RPEEEResult(np.ones(bm.n_cells, dtype=bool), {})
    statement = build_statement(bm, classification, rpeee, {'zn': '%'}, reference_point='in situ',
                                density_basis='wet', by=('category',))
    tonnes = cell_tonnes(bm)
    selected = category != U
    assert statement.total().tonnes == pytest.approx(tonnes[selected].sum(), rel=1e-12)
    assert statement.total().grades['zn'] == pytest.approx(
        np.sum(tonnes[selected] * grade[selected]) / tonnes[selected].sum(), rel=1e-12)


# ---------------------------------------------------------------------------
# diff (T1-4.5(vi)) and evidence
# ---------------------------------------------------------------------------

def previous_statement(**overrides):
    def make(category, domain, tonnes, grade):
        values = dict(category=category, domain=domain, source='all', product=None, volume_m3=tonnes / 2.5,
                      tonnes=tonnes, grades={'cu': grade}, contained={'cu': tonnes * grade / 100.},
                      units={'cu': '%', 'cu_contained': 't'}, density_basis='dry', reference_point='in situ')
        values.update(overrides)
        return StatementRow(**values)

    return ResourceStatement.from_rows([make('measured', '1,0', 300., 1.0), make('indicated', '2,0', 400., 2.5),
                                        make('inferred', '3,0', 100., 1.0)], metadata=dict(by=['category', 'domain']))


def test_diff_hand_checked():
    current = hand_statement()
    diff = current.diff(previous_statement(), previous_label='2025 estimate')
    assert isinstance(diff, StatementDiff) and current.comparison is diff
    by_key = {(r.category, r.domain): r for r in diff.rows}
    measured = by_key[(Category.MEASURED, '1,0')]
    assert measured.status == 'both'
    assert measured.tonnes_change == pytest.approx(20.)
    assert measured.tonnes_change_fraction == pytest.approx(20. / 300.)
    assert measured.grade_change['cu'] == pytest.approx(0.375)
    assert measured.contained_change['cu'] == pytest.approx(1.4)
    indicated = by_key[(Category.INDICATED, '2,0')]
    assert indicated.tonnes_change == pytest.approx(-100.)
    assert indicated.tonnes_change_fraction == pytest.approx(-.25)
    assert indicated.grade_change['cu'] == pytest.approx(.5)
    assert indicated.contained_change['cu'] == pytest.approx(-1.)
    assert by_key[(Category.MEASURED, '2,0')].status == 'new'
    assert by_key[(Category.MEASURED, '2,0')].tonnes_change_fraction is None
    removed = by_key[(Category.INFERRED, '3,0')]
    assert removed.status == 'removed' and removed.tonnes_change == pytest.approx(-100.)
    assert math.isnan(removed.grade_change['cu'])
    assert [(c.category, c.tonnes_change) for c in diff.categories] == [
        (Category.MEASURED, pytest.approx(140.)), (Category.INDICATED, pytest.approx(-100.)),
        (Category.INFERRED, pytest.approx(200.))]
    assert diff.total.tonnes_change == pytest.approx(240.)
    assert diff.total.tonnes_change_fraction == pytest.approx(.3)
    assert diff.total.contained_change['cu'] == pytest.approx(27.8 - 14.)
    evidence = current.to_evidence()
    assert [e.item_id for e in evidence] == list(REPORT_ITEM_IDS['statement'])
    assert evidence[1].kind == EvidenceKind.TABLE.value
    assert '+240 t (+30.0%)' in evidence[1].summary and '2025 estimate' in evidence[1].summary
    json.dumps([e.to_dict() for e in evidence])


def test_diff_refuses_incomparable_statements():
    current = hand_statement()
    with pytest.raises(ValueError, match='reference_point'):
        current.diff(previous_statement(reference_point='ROM pad'))
    with pytest.raises(ValueError, match='density_basis'):
        current.diff(previous_statement(density_basis='wet'))
    with pytest.raises(ValueError, match='units'):
        current.diff(previous_statement(units={'cu': 'ppm', 'cu_contained': 't'}))


def test_evidence_without_previous_estimate_is_a_note():
    evidence = hand_statement().to_evidence()
    assert [e.item_id for e in evidence] == ['T1-4.5(v)', 'T1-4.5(vi)', 'T1-4.5(vii)']
    assert evidence[1].kind == EvidenceKind.NOTE.value and 'No previous estimate' in evidence[1].summary
    assert evidence[2].payload['reference_point'] == 'in situ'
    assert evidence[2].payload['density_basis'] == 'dry'
    assert evidence[0].payload['total']['tonnes'] == pytest.approx(1040.)


def test_aggregate_rows_weights_grades_by_tonnes():
    statement = hand_statement()
    total = aggregate_rows(statement.rows_for('measured'), label='x')
    assert total.categories == (Category.MEASURED,) and total.n_rows == 2
    assert total.grades['cu'] == pytest.approx((320. * 1.375 + 120. * 2.) / 440.)


@pytest.mark.parametrize('module_name', ['gempy_plugins.wip.resource_reporting.statement',
                                         'gempy_plugins.wip.resource_reporting.standards.perc_2021.profile'])
def test_no_numeric_defaults(module_name):
    module = importlib.import_module(module_name)
    for name, obj in vars(module).items():
        if name.startswith('_') or getattr(obj, '__module__', None) != module.__name__:
            continue
        functions = [obj] if inspect.isfunction(obj) else [
            f for f in vars(obj).values() if inspect.isfunction(f)] if inspect.isclass(obj) else []
        for function in functions:
            for parameter in inspect.signature(function).parameters.values():
                default = parameter.default
                assert isinstance(default, bool) or not isinstance(default, (int, float)), \
                    f"{module_name}.{function.__qualname__}({parameter.name}={default!r})"


def test_threshold_like_arguments_are_required():
    parameters = inspect.signature(build_statement).parameters
    for name in ('reference_point', 'density_basis', 'variables'):
        assert parameters[name].default is inspect.Parameter.empty


def test_missing_density_outside_the_reported_domains_is_not_an_error():
    bm = hand_model()
    bm.set_density({(1, 0): 2.0, (3, 0): 2.5}, basis='dry')             # (2,0), not reported here, has no density
    statement = build_statement(bm, *hand_inputs(), {'cu': '%'}, reference_point='in situ', density_basis='dry',
                                by=('category', 'domain'), domains={'upper': (1, 0)})
    assert [(r.category, r.domain, r.tonnes) for r in statement.rows] == [(Category.MEASURED, 'upper', 320.)]
    assert math.isnan(statement.metadata['excluded_tonnes']['outside_domains'])   # unknown, not hidden
    assert statement.metadata['excluded_tonnes']['cells_without_density']['outside_domains'] > 0   # and explained
    json.dumps([e.to_dict() for e in statement.to_evidence()])


def test_non_additive_variables_are_refused():
    bm = hand_model()
    bm.add_field('ratio', np.array([.1, .2, .3, .4, .5, .6]), unit='-')
    bm.metadata['derived_variables'] = {'ratio': dict(name='ratio', additive=False, inputs=['cu'])}
    with pytest.raises(ValueError, match='not mass-additive'):
        build_statement(bm, *hand_inputs(), {'cu': '%', 'ratio': '-'}, reference_point='in situ',
                        density_basis='dry', contained_units={'ratio': ('t', 1.)})
    bm.metadata['derived_variables'] = {'ratio': dict(name='ratio', additive=True, inputs=['cu'])}
    build_statement(bm, *hand_inputs(), {'cu': '%', 'ratio': '-'}, reference_point='in situ',
                    density_basis='dry', contained_units={'ratio': ('t', 1.)})        # additive derived: allowed
    bm.metadata['non_additive_variables'] = ['ratio']                                  # a directly estimated ratio
    with pytest.raises(ValueError, match='not mass-additive'):
        build_statement(bm, *hand_inputs(), {'cu': '%', 'ratio': '-'}, reference_point='in situ',
                        density_basis='dry', contained_units={'ratio': ('t', 1.)})


def test_product_names_default_to_the_rpeee_record():
    product = np.array([0, 1, 1, 0, -1, -1])
    mask = np.array([True, True, True, True, False, False])
    rpeee = RPEEEResult(mask, {'products': ['lump', 'fines']}, product_id=product)
    classification = hand_inputs()[0]
    statement = build_statement(hand_model(), classification, rpeee, {'cu': '%'}, reference_point='in situ',
                                density_basis='dry', by=('category',))
    assert statement.metadata['products'] == {'0': 'lump', '1': 'fines'}
    assert {r.product for r in statement.rows} == {'lump', 'fines'}
    renamed = build_statement(hand_model(), classification, rpeee, {'cu': '%'}, reference_point='in situ',
                              density_basis='dry', by=('category',), product_names={1: 'sinter fines'})
    assert renamed.metadata['products'] == {'0': 'lump', '1': 'sinter fines'}
    assert all(r.category is not Category.UNCLASSIFIED for r in statement.rows)


def test_multivariate_to_block_model_feeds_the_refusal():
    """Seam: the keys written by PropertyFieldSet.to_block_model are the ones build_statement reads."""
    from gempy_plugins.property_estimation.kriging import PropertyField
    from gempy_plugins.property_estimation.multivariate import PropertyFieldSet

    def field_(values):
        values = np.reshape(np.asarray(values, dtype=float), (6, 1, 1))
        return PropertyField(values, np.zeros_like(values), [(1, 0), (2, 0), (3, 0)])

    field_set = PropertyFieldSet({'au': field_([1., 2., 3., 4., 5., 6.]), 'ag': field_([2., 2., 2., 2., 2., 2.]),
                                  'ratio_in': field_(np.ones(6))},
                                 units={'au': 'g/t', 'ag': 'g/t', 'ratio_in': '-'}, non_additive=['ratio_in'])
    field_set.derive('au_ag', np.divide, ['au', 'ag'], additive=False, unit='-')
    bm = hand_model()
    field_set.to_block_model(bm)
    for name in ('au_ag', 'ratio_in'):          # a derived ratio and a directly estimated one
        with pytest.raises(ValueError, match='not mass-additive'):
            build_statement(bm, *hand_inputs(), {'au': 'g/t', name: '-'}, reference_point='in situ',
                            density_basis='dry', contained_units={name: ('-', 1.)})
    statement = build_statement(bm, *hand_inputs(), {'au': 'g/t', 'ag': 'g/t'}, reference_point='in situ',
                                density_basis='dry')
    assert statement.variables == ['au', 'ag']
