"""E1: virtual drilling (evaluation/drilling.py)."""
import numpy as np
import pytest

from gempy_plugins.wip.resource_reporting.evaluation.drilling import DrillingCampaign, drill_clustered, drill_regular
from gempy_plugins.wip.resource_reporting.evaluation.synthetic_truth import make_synthetic_truth
from .verify_helper import verify_array


@pytest.fixture(scope='module')
def truth():
    return make_synthetic_truth('faulted', (20, 8, 20), seed=3, range_m=40., log_mean={(3, 0): 0., (3, 1): .5},
                                log_std=.6, density_mean=2.7, density_std=.08, density_correlation=.6,
                                mineralised_unit='lower', anisotropy=(1., .3),
                                grade_unit='%', density_basis='dry')


@pytest.fixture(scope='module')
def dipping_truth():
    return make_synthetic_truth('dipping', (20, 4, 50), seed=0, range_m=30., log_mean=0., log_std=.5,
                                density_mean=2.7, density_std=.05, density_correlation=0.,
                                mineralised_unit='lower', grade_unit='%', density_basis='dry')


def _vertical(truth, spacing, sample_length=10., seed=0, jitter=0., **kwargs):
    return drill_regular(truth, spacing, sample_length=sample_length, seed=seed, azimuth=0., dip=-90.,
                         jitter=jitter, **kwargs)


@pytest.mark.parametrize('spacing, sample_length', [(10., 10.), (20., 5.), (25., 10.), (40., 3.)])
def test_regular_spacing_gives_expected_holes_and_intervals(truth, spacing, sample_length):
    campaign = _vertical(truth, spacing, sample_length)
    n_holes = int(100 // spacing) * int(40 // spacing)          # extent 100 m x 40 m, 100 m deep
    assert isinstance(campaign, DrillingCampaign) and campaign.pattern == 'regular'
    assert campaign.n_holes == n_holes and campaign.spacing == spacing
    assert len(campaign.samples) == n_holes * int(100 // sample_length)
    collars = campaign.collars
    np.testing.assert_allclose(collars[:, 2], 100.)
    for axis, length in ((0, 100.), (1, 40.)):
        positions = np.unique(collars[:, axis])
        if len(positions) > 1:
            np.testing.assert_allclose(np.diff(positions), spacing)
        assert positions.mean() == pytest.approx(length / 2)    # pattern centred in the extent
    _, per_hole = np.unique(campaign.samples.hole_id, return_counts=True)
    assert np.all(per_hole == int(100 // sample_length))


def test_noise_free_samples_equal_truth_at_sample_cells(truth):
    campaign = drill_regular(truth, 20., sample_length=5., seed=4, azimuth=30., dip=-65., jitter=3.)
    samples, cells = campaign.samples, campaign.sample_cells
    np.testing.assert_array_equal(cells, truth.cell_index(samples.xyz_mid))
    centres = truth.block_model.cell_centers                # independent brute-force nearest cell centre
    nearest = np.argmin(((samples.xyz_mid[:, None] - centres[None]) ** 2).sum(-1), axis=1)
    np.testing.assert_array_equal(nearest, cells)
    np.testing.assert_array_equal(samples.variables['grade'], truth.grade[nearest])
    np.testing.assert_array_equal(samples.variables['grade'], truth.grade[cells])
    np.testing.assert_array_equal(samples.variables['density'], truth.density[cells])
    np.testing.assert_array_equal(samples.variables['grade'], truth.grade_at(samples.xyz_mid))
    np.testing.assert_array_equal(samples.logged_domain, truth.block_model.lith[cells])
    assert np.isfinite(samples.variables['grade']).any() and np.isnan(samples.variables['grade']).any()
    np.testing.assert_allclose(samples.length, samples.to - samples.from_)


def test_drilling_is_deterministic_by_seed(truth):
    first = drill_regular(truth, 20., sample_length=5., seed=7, azimuth=0., dip=-90., jitter=4., assay_noise=.2)
    again = drill_regular(truth, 20., sample_length=5., seed=7, azimuth=0., dip=-90., jitter=4., assay_noise=.2)
    other = drill_regular(truth, 20., sample_length=5., seed=8, azimuth=0., dip=-90., jitter=4., assay_noise=.2)
    np.testing.assert_array_equal(first.collars, again.collars)
    np.testing.assert_array_equal(first.samples.variables['grade'], again.samples.variables['grade'])
    assert not np.allclose(first.collars, other.collars)
    clustered = [drill_clustered(truth, 9, n_clusters=3, cluster_radius=6., sample_length=5., seed=2, azimuth=0.,
                                 dip=-90.) for _ in range(2)]
    np.testing.assert_array_equal(clustered[0].collars, clustered[1].collars)


def test_inclined_holes_follow_azimuth_and_dip(truth):
    campaign = drill_regular(truth, 25., sample_length=5., seed=1, azimuth=90., dip=-60., jitter=0.)
    direction = np.array([np.cos(np.radians(-60.)), 0., np.sin(np.radians(-60.))])   # azimuth 90 = +x
    samples = campaign.samples
    collar_of = dict(zip(campaign.tables['collar']['hole_id'], campaign.collars))
    expected_offsets = np.array([collar_of[h] for h in samples.hole_id]) + np.outer(
        (samples.from_ + samples.to) / 2, direction)
    np.testing.assert_allclose(samples.xyz_mid, expected_offsets)
    depth = campaign.tables['collar']['max_depth']
    for (x, _, z), length in zip(campaign.collars, depth):     # exits through the bottom or the +x side
        assert length == pytest.approx(min(z / np.sin(np.radians(60.)), (100. - x) / np.cos(np.radians(60.))))
    _, per_hole = np.unique(samples.hole_id, return_counts=True)
    np.testing.assert_array_equal(per_hole, np.floor(depth / 5. + 1e-9).astype(int))
    extent = np.asarray(truth.block_model.extent).reshape(3, 2)
    assert np.all((samples.xyz_mid >= extent[:, 0]) & (samples.xyz_mid <= extent[:, 1]))


def test_survey_table_desurveys_to_sample_midpoints(truth):
    """Survey dip is degrees from horizontal, negative down; desurveying the tables reproduces xyz_mid."""
    campaign = drill_regular(truth, 20., sample_length=5., seed=6, azimuth=120., dip=-55., jitter=3.)
    tables, samples = campaign.tables, campaign.samples
    survey, collar = tables['survey'], tables['collar']
    assert np.all(survey['dip'] == -55.) and np.all(survey['azimuth'] == 120.)
    assert campaign.metadata['conventions']['domain_column'] == 'lith'
    station = {h: i for i, h in enumerate(survey['hole_id'][::2])}           # first station of each hole
    xyz = []
    for hole, top, bottom in zip(tables['assay']['hole_id'], tables['assay']['from'], tables['assay']['to']):
        a, d = np.radians(survey['azimuth'][2 * station[hole]]), np.radians(survey['dip'][2 * station[hole]])
        row = np.flatnonzero(collar['hole_id'] == hole)[0]
        start = np.array([collar['x'][row], collar['y'][row], collar['z'][row]])
        xyz.append(start + (top + bottom) / 2 * np.array([np.sin(a) * np.cos(d), np.cos(a) * np.cos(d), np.sin(d)]))
    np.testing.assert_allclose(np.array(xyz), samples.xyz_mid, atol=1e-9)
    assert np.all(samples.xyz_mid[:, 2] < campaign.collars[0, 2])           # holes go down


def test_max_depth_truncates_holes(truth):
    campaign = _vertical(truth, 20., sample_length=4., max_depth=30.)
    assert len(campaign.samples) == campaign.n_holes * 7
    np.testing.assert_allclose(campaign.tables['collar']['max_depth'], 30.)


def test_assay_noise_is_seeded_mean_preserving_and_optional_per_variable(truth):
    exact = _vertical(truth, 10., sample_length=2.)
    noisy = _vertical(truth, 10., sample_length=2., assay_noise=.2)
    grade, noisy_grade = exact.samples.variables['grade'], noisy.samples.variables['grade']
    np.testing.assert_array_equal(np.isnan(grade), np.isnan(noisy_grade))
    ratio = noisy_grade[np.isfinite(grade)] / grade[np.isfinite(grade)]
    assert not np.allclose(ratio, 1.) and abs(ratio.mean() - 1.) < .02 and abs(ratio.std() - .2) < .02
    only_grade = _vertical(truth, 10., sample_length=2., assay_noise={'grade': .2})
    np.testing.assert_array_equal(only_grade.samples.variables['density'], exact.samples.variables['density'])
    np.testing.assert_array_equal(only_grade.samples.variables['grade'], noisy_grade)
    with pytest.raises(ValueError, match='unknown variables'):
        _vertical(truth, 10., assay_noise={'gold': .1})


def test_tables_match_samples_and_logging_covers_each_hole(truth):
    campaign = drill_regular(truth, 20., sample_length=5., seed=3, azimuth=45., dip=-70., jitter=2.)
    tables, samples = campaign.tables, campaign.samples
    assay = tables['assay']
    np.testing.assert_array_equal(assay['hole_id'], samples.hole_id)
    np.testing.assert_array_equal(assay['from'], samples.from_)
    np.testing.assert_array_equal(assay['to'], samples.to)
    np.testing.assert_array_equal(assay['grade'], samples.variables['grade'])
    np.testing.assert_array_equal(assay['lith'], samples.logged_domain)
    assert set(tables['collar']) == {'hole_id', 'x', 'y', 'z', 'max_depth'}
    survey = tables['survey']
    assert len(survey['hole_id']) == 2 * campaign.n_holes and np.all(survey['dip'] == -70.)
    lithology = tables['lithology']
    for hole, depth in zip(tables['collar']['hole_id'], tables['collar']['max_depth']):
        rows = lithology['hole_id'] == hole
        assert lithology['from'][rows][0] == 0. and lithology['to'][rows][-1] == pytest.approx(depth)
        np.testing.assert_allclose(lithology['from'][rows][1:], lithology['to'][rows][:-1])
        changed = (np.diff(lithology['lith'][rows]) != 0) | (np.diff(lithology['fault_block'][rows]) != 0)
        assert np.all(changed)


def test_contacts_are_logged_on_cell_faces_where_lithology_changes(dipping_truth):
    truth = dipping_truth
    campaign = drill_regular(truth, 10., sample_length=2., seed=0, azimuth=0., dip=-90., jitter=0.)
    assert set(campaign.contacts) == {'upper', 'lower'}
    dz = 100. / 50
    for name, (above, below) in {'upper': (1, 2), 'lower': (2, 3)}.items():
        points = campaign.contacts[name]
        assert len(points) == campaign.n_holes
        np.testing.assert_allclose(points[:, 2] / dz, np.round(points[:, 2] / dz), atol=1e-9)
        np.testing.assert_array_equal(truth.block_model.lith[truth.cell_index(points + [0, 0, dz / 2])], above)
        np.testing.assert_array_equal(truth.block_model.lith[truth.cell_index(points - [0, 0, dz / 2])], below)
    lower = campaign.contacts['lower']                    # analytic plane z = 28 + 0.3 (x - 50)
    assert np.all(np.abs(lower[:, 2] - (28. + .3 * (lower[:, 0] - 50.))) <= dz + 1e-9)


def test_inclined_holes_log_fault_contacts(truth):
    campaign = drill_regular(truth, 20., sample_length=5., seed=0, azimuth=90., dip=-45., jitter=0.)
    assert 'fault' in campaign.contacts
    np.testing.assert_allclose(campaign.contacts['fault'][:, 0], 50.)   # the vertical fault plane x = 50


def test_clustered_pattern(truth):
    campaign = drill_clustered(truth, 10, n_clusters=3, cluster_radius=6., sample_length=5., seed=2,
                               azimuth=0., dip=-90.)
    assert campaign.pattern == 'clustered' and campaign.spacing is None and campaign.n_holes == 10
    centres = np.asarray(campaign.metadata['cluster_centres'])
    membership = np.asarray(campaign.metadata['cluster_of_hole'])
    np.testing.assert_array_equal(np.bincount(membership), [4, 3, 3])
    distance = np.linalg.norm(campaign.collars[:, :2] - centres[membership], axis=1)
    assert np.all(distance <= 6. + 1e-9)
    assert len(campaign.samples) == 10 * 20


def test_invalid_drilling_inputs_raise(truth):
    with pytest.raises(ValueError, match='exceeds the model extent'):
        _vertical(truth, 50.)                                 # the y extent is 40 m
    with pytest.raises(ValueError, match='dip'):
        drill_regular(truth, 20., sample_length=5., seed=0, azimuth=0., dip=0., jitter=0.)
    with pytest.raises(ValueError, match='dip'):                # positive dips point upwards
        drill_regular(truth, 20., sample_length=5., seed=0, azimuth=0., dip=90., jitter=0.)
    with pytest.raises(ValueError, match='n_holes'):
        drill_clustered(truth, 2, n_clusters=3, cluster_radius=5., sample_length=5., seed=0, azimuth=0., dip=-90.)


def test_campaign_summary_approval(truth):
    campaign = drill_regular(truth, 20., sample_length=5., seed=5, azimuth=30., dip=-70., jitter=2.,
                             assay_noise=.1)
    grade = campaign.samples.variables['grade']
    summary = np.concatenate([campaign.collars.ravel(), [len(grade), np.isfinite(grade).sum(), np.nanmean(grade),
                                                          np.nanmean(campaign.samples.variables['density'])]])
    verify_array(summary, 'regular_20m_inclined')
