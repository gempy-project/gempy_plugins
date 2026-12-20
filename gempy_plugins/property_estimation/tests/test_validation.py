"""Estimate validation: swaths, global mean check and cross-validation (A4)."""
import numpy as np
import pytest

from gempy_plugins.property_estimation.block_model import BlockModel
from gempy_plugins.property_estimation.conditioning_data import ConditioningData
from gempy_plugins.property_estimation.validation import cross_validate, global_mean_check, swath
from gempy_plugins.wip.resource_reporting.contracts import REPORT_ITEM_IDS, EvidenceItem


def _line_model():
    """4 x 1 x 1 cells of 10 m along x; the last cell is half filled."""
    centers = np.column_stack(((np.arange(4) + .5) * 10., np.full(4, 5.), np.full(4, 5.)))
    model = BlockModel(extent=(0, 40, 0, 10, 0, 10), resolution=(4, 1, 1), cell_centers=centers,
                       cell_volume=1000., lith=np.ones(4, dtype=int), fault=np.zeros(4, dtype=int),
                       volume_fraction={(1, 0): np.array([1., 1., 1., .5])})
    model.add_field('cu', np.array([1., 2., 3., 6.]))
    return model


def test_global_mean_check_is_volume_weighted_and_has_no_verdict():
    model = _line_model()
    check = global_mean_check(model, 'cu', 2.5)
    assert check.estimate_mean == pytest.approx((1 + 2 + 3 + .5 * 6) / 3.5)
    assert check.relative_difference == pytest.approx((check.estimate_mean - 2.5) / 2.5)
    assert check.metadata['weighting'] == 'volume'
    masked = global_mean_check(model, 'cu', 2.5, mask=np.array([True, True, False, False]))
    assert masked.estimate_mean == pytest.approx(1.5)
    item, = check.to_evidence()
    assert isinstance(item, EvidenceItem) and item.item_id == REPORT_ITEM_IDS['validation.GlobalMeanCheck'][0]
    assert not any(word in str(item.to_dict()).lower() for word in ('pass', 'fail'))


def test_swath_means_per_slice():
    model = _line_model()
    samples = ConditioningData([5., 6., 25., 35.], [5.] * 4, [5.] * 4, [1., 3., 3., np.nan])
    result = swath(model, samples, 'cu', axis=0, width=20.)
    np.testing.assert_allclose(result.centers, [10., 30.])
    np.testing.assert_allclose(result.estimate_mean, [1.5, (3 + .5 * 6) / 1.5])
    np.testing.assert_allclose(result.sample_mean, [2., 3.])
    np.testing.assert_array_equal(result.n_samples, [2, 1])
    assert result.metadata['weighting'] == 'volume' and result.metadata['sample_weighting'] == 'equal'
    weighted = swath(model, samples, 'cu', axis=0, width=20., sample_weights=np.array([3., 1., 1., 1.]))
    assert weighted.sample_mean[0] == pytest.approx(1.5)
    assert result.metadata['n_cells_missing_density'] == 0
    model.set_density(np.array([1., 3., 1., 1.]), basis='dry')
    assert swath(model, samples, 'cu', axis=0, width=20.).estimate_mean[0] == pytest.approx(1.75)
    model.set_density(np.array([1., np.nan, 1., 1.]), basis='dry')    # one cell without density
    missing = swath(model, samples, 'cu', axis=0, width=20.)
    assert missing.metadata['n_cells_missing_density'] == 1 and missing.estimate_mean[0] == pytest.approx(1.)
    with pytest.raises(ValueError, match='width'):
        swath(model, samples, 'cu', axis=0, width=0.)


def test_swath_evidence():
    model = _line_model()
    samples = ConditioningData([5., 6., 25., 35.], [5.] * 4, [5.] * 4, [1., 3., 3., np.nan])
    result = swath(model, samples, 'cu', axis=0, width=20.)
    item, = result.to_evidence()
    assert isinstance(item, EvidenceItem) and item.item_id == REPORT_ITEM_IDS['validation.SwathResult'][0]
    assert item.kind == 'diagnostic'
    payload = item.to_dict()['payload']
    np.testing.assert_allclose(payload['centers'], [10., 30.])
    np.testing.assert_allclose(payload['sample_mean'], [2., 3.])
    assert payload['n_samples'] == [2, 1] and payload['metadata']['variable'] == 'cu'
    assert not any(word in str(item.to_dict()).lower() for word in ('pass', 'fail'))


def _holes():
    """Three vertical holes, four samples each; the value is the hole number."""
    x = np.repeat([10., 50., 90.], 4)
    z = np.tile([10., 20., 30., 40.], 3)
    return ConditioningData(x, np.full(12, 20.), z, np.repeat([1., 2., 3.], 4)), np.repeat(['A', 'B', 'C'], 4)


def test_cross_validate_leaves_out_one_whole_hole():
    samples, hole_id = _holes()
    samples = ConditioningData(samples.x, samples.y, samples.z, samples.values, hole_id=hole_id)
    samples.lith_id = np.ones(12, dtype=int)
    samples.domain_method = 'nearest_cell'
    seen = []

    def nearest_other(training, query):
        seen.append((set(training.hole_id.tolist()), len(training.lith_id), query.copy()))
        assert training.domain_method == 'nearest_cell'
        assert len(training.values) == len(training.hole_id)
        distance = np.linalg.norm(query[:, None, :] - training.xyz[None, :, :], axis=-1)
        return training.values[np.argmin(distance, axis=1)], np.full(len(query), 4.)

    result = cross_validate(samples, nearest_other, by='hole')
    assert [s[0] for s in seen] == [{'B', 'C'}, {'A', 'C'}, {'A', 'B'}]   # held-out hole never trains
    assert all(n == 8 for _, n, _ in seen)
    np.testing.assert_allclose(result.estimated, np.repeat([2., 1., 2.], 4))   # nearest *other* hole
    np.testing.assert_array_equal(result.group, hole_id)
    np.testing.assert_allclose(result.observed, samples.values)
    stats = result.statistics()
    assert stats['n'] == 12 and stats['mean_error'] == pytest.approx(np.mean([1., -1., -1.]))
    assert stats['mean_squared_standardized_error'] == pytest.approx(np.mean([1., 1., 1.]) / 4)
    item, = result.to_evidence()
    assert item.item_id == REPORT_ITEM_IDS['validation.CrossValidationResult'][0]
    assert item.payload['metadata']['by'] == 'hole' and item.payload['metadata']['n_groups'] == 3
    item.to_dict()


def test_cross_validate_by_hole_needs_hole_id_and_by_sample_works_without():
    samples, _ = _holes()
    with pytest.raises(ValueError, match='hole_id'):
        cross_validate(samples, lambda training, query: (np.zeros(len(query)), None), by='hole')
    result = cross_validate(samples, lambda training, query: (np.full(len(query), training.values.mean()), None),
                            by='sample')
    assert result.metadata['n_groups'] == 12 and np.isnan(result.variance).all()
    assert result.estimated[0] == pytest.approx((samples.values.sum() - 1.) / 11)
    with pytest.raises(ValueError, match='by'):
        cross_validate(samples, lambda training, query: (query[:, 0], None), by='domain')
