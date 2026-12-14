"""Tests for drillhole samples and minimum-curvature desurvey (A1)."""
import numpy as np
import pytest

from gempy_plugins.property_estimation.conditioning_data import ConditioningData
from gempy_plugins.property_estimation.drillholes import (
    DrillholeSamples, desurvey, positions_along_hole,
)
from gempy_plugins.wip.resource_reporting.tests.verify_helper import tiny_drillholes


def _direction(azimuth, dip):
    az, dp = np.radians(azimuth), np.radians(dip)
    return np.array([np.cos(dp) * np.sin(az), np.cos(dp) * np.cos(az), np.sin(dp)])


def _tables(survey_rows=None):
    collar = {'hole_id': np.array(['A', 'B']), 'X': np.array([10., 50.]), 'Y': np.array([5., 20.]),
              'Z': np.array([100., 95.])}
    assay = {'hole_id': np.array(['A', 'A', 'A', 'B', 'B']),
             'from': np.array([0., 4., 10., 2., 5.]), 'to': np.array([4., 10., 12., 5., 9.]),
             'cu': np.array([1., np.nan, 3., 4., 5.]), 'lith': np.array(['ox', 'ox', 'fr', 'fr', 'fr']),
             'comment': np.array(['a', 'b', 'c', 'd', 'e'])}
    survey = None if survey_rows is None else {k: np.asarray(v) for k, v in survey_rows.items()}
    return collar, survey, assay


def test_straight_inclined_hole_is_exact():
    collar = np.array([12., -3., 250.])
    direction = _direction(37., -58.)
    md = np.array([0., .5, 7.25, 40., 123.456])
    # one station, several stations with the same direction, first station below the collar
    for depth in ([0.], [0., 30., 80.], [15., 60.]):
        n = len(depth)
        xyz = desurvey(collar, depth, np.full(n, 37.), np.full(n, -58.), md)
        np.testing.assert_allclose(xyz, collar + md[:, None] * direction, rtol=0, atol=1e-10)


def test_constant_curvature_arc_is_exact():
    """A hole turning from vertical to horizontal (north) over 100 m follows a circular arc."""
    collar = np.zeros(3)
    radius = 100. / (np.pi / 2)
    md = np.linspace(0., 100., 11)
    xyz = desurvey(collar, [0., 100.], [0., 0.], [-90., 0.], md)
    expected = np.column_stack([np.zeros_like(md), radius * (1 - np.cos(md / radius)), -radius * np.sin(md / radius)])
    np.testing.assert_allclose(xyz, expected, atol=1e-9)
    # beyond the last station the hole continues straight along the last direction
    tail = desurvey(collar, [0., 100.], [0., 0.], [-90., 0.], [130.])
    np.testing.assert_allclose(tail[0], expected[-1] + [0., 30., 0.], atol=1e-9)


def test_vertical_without_survey():
    xyz = desurvey([1., 2., 3.], None, None, None, [0., 10.])
    np.testing.assert_allclose(xyz, [[1., 2., 3.], [1., 2., -7.]])
    with pytest.raises(ValueError):
        desurvey([0., 0., 0.], None, None, None, [-1.])


def test_from_tables_inclined_and_vertical():
    survey = {'hole_id': ['A', 'B'], 'Depth': [0., 0.], 'Azimuth': [90., 0.], 'Dip': [-45., -90.]}
    collar, survey, assay = _tables(survey)
    samples = DrillholeSamples.from_tables(collar, survey, assay, domain_column='lith')
    assert len(samples) == 5
    assert list(samples.holes) == ['A', 'B']
    np.testing.assert_allclose(samples.length, [4., 6., 2., 3., 4.])
    md = .5 * (samples.from_ + samples.to)
    expected_a = np.array([10., 5., 100.]) + md[:3, None] * _direction(90., -45.)
    np.testing.assert_allclose(samples.xyz_mid[:3], expected_a, atol=1e-12)
    np.testing.assert_allclose(samples.xyz_mid[3:], np.column_stack([[50., 50.], [20., 20.], 95. - md[3:]]),
                               atol=1e-12)
    assert set(samples.variables) == {'cu'}
    assert samples.metadata['ignored_columns'] == ['comment']
    assert samples.metadata['desurvey']['method'] == 'minimum_curvature'
    assert list(samples.logged_domain) == ['ox', 'ox', 'fr', 'fr', 'fr']
    # positions along a hole reuse the stored survey
    np.testing.assert_allclose(positions_along_hole(samples, 'A', [3.]),
                               (np.array([10., 5., 100.]) + 3. * _direction(90., -45.))[None], atol=1e-12)


def test_from_tables_without_survey_and_with_dataframes():
    collar, _, assay = _tables()
    samples = DrillholeSamples.from_tables(collar, None, assay)
    np.testing.assert_allclose(samples.xyz_mid[:, 2], [98., 93., 89., 91.5, 88.])
    assert samples.logged_domain is None and samples.metadata['survey'] is None
    pd = pytest.importorskip('pandas')
    frame_samples = DrillholeSamples.from_tables(pd.DataFrame(collar), None, pd.DataFrame(assay))
    np.testing.assert_allclose(frame_samples.xyz_mid, samples.xyz_mid)
    np.testing.assert_array_equal(frame_samples.variables['cu'], samples.variables['cu'])


def test_from_tables_missing_collar_or_survey_raises():
    collar, _, assay = _tables()
    assay['hole_id'] = np.array(['A', 'A', 'A', 'B', 'C'])
    with pytest.raises(ValueError, match='collar'):
        DrillholeSamples.from_tables(collar, None, assay)
    collar, survey, assay = _tables({'hole_id': ['A'], 'depth': [0.], 'azimuth': [0.], 'dip': [-90.]})
    with pytest.raises(ValueError, match='survey'):
        DrillholeSamples.from_tables(collar, survey, assay)
    with pytest.raises(KeyError):
        DrillholeSamples.from_tables(collar, None, assay, from_column='FROM')


def test_to_conditioning_data_fills_c1_fields():
    collar, _, assay = _tables()
    samples = DrillholeSamples.from_tables(collar, None, assay)
    data = samples.to_conditioning_data('cu')
    assert isinstance(data, ConditioningData)
    assert len(data) == 4  # the NaN interval is dropped
    np.testing.assert_array_equal(data.values, [1., 3., 4., 5.])
    np.testing.assert_array_equal(data.hole_id, ['A', 'A', 'B', 'B'])
    np.testing.assert_allclose(data.length, [4., 2., 3., 4.])
    assert data.weights is None and data.name == 'cu'
    np.testing.assert_allclose(data.z, [98., 89., 91.5, 88.])
    with pytest.raises(KeyError):
        samples.to_conditioning_data('zn')


def test_direct_construction_from_c12_builder():
    table = tiny_drillholes(seed=0)
    samples = DrillholeSamples(hole_id=table['hole_id'], from_=table['from'], to=table['to'],
                               xyz_mid=table['xyz_mid'], length=table['length'],
                               variables={'grade': table['grade'], 'density': table['density']},
                               logged_domain=table['logged_domain'])
    assert list(samples.holes) == ['DH01', 'DH02', 'DH03', 'DH04']
    # without survey metadata positions interpolate between midpoints (exact for vertical holes)
    np.testing.assert_allclose(positions_along_hole(samples, 'DH02', [0., 50.]), [[40., 30., 100.], [40., 30., 50.]])
    data = samples.to_conditioning_data('grade')
    assert len(data) == 40 and data.name == 'grade'


def test_validation():
    with pytest.raises(ValueError, match='to > from_'):
        DrillholeSamples(['A'], [2.], [1.], [[0, 0, 0]], [-1.], {})
    with pytest.raises(ValueError, match='length'):
        DrillholeSamples(['A'], [0.], [1.], [[0, 0, 0]], [2.], {})
    with pytest.raises(ValueError, match='variable'):
        DrillholeSamples(['A'], [0.], [1.], [[0, 0, 0]], [1.], {'cu': [1., 2.]})
