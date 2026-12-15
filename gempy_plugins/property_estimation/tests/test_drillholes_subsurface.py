"""``DrillholeSamples.from_borehole_set``: subsurface desurveying against the plugin's own."""
import numpy as np
import pytest

pytest.importorskip("subsurface")
pd = pytest.importorskip("pandas")

from gempy_plugins.property_estimation.drillholes import (  # noqa: E402
    DrillholeSamples, borehole_set_from_tables, positions_along_hole,
)


def _tables(curved: bool):
    collar = {'hole_id': ['H1', 'H2'], 'x': [10., 60.], 'y': [20., 20.], 'z': [100., 100.]}
    if curved:  # H1 bends from dip -60 to -80 and turns from azimuth 90 to 120
        survey = {'hole_id': ['H1', 'H1', 'H1', 'H2', 'H2'], 'depth': [0., 40., 80., 0., 80.],
                  'azimuth': [90., 105., 120., 0., 0.], 'dip': [-60., -70., -80., -90., -90.]}
    else:
        survey = {'hole_id': ['H1', 'H1', 'H2', 'H2'], 'depth': [0., 80., 0., 80.],
                  'azimuth': [90., 90., 45., 45.], 'dip': [-70., -70., -55., -55.]}
    top = np.arange(0., 80., 2.5)
    assay = {'hole_id': ['H1'] * len(top) + ['H2'] * len(top), 'from': np.r_[top, top], 'to': np.r_[top, top] + 2.5,
             'cu': np.linspace(0.1, 2., 2 * len(top)), 'density': np.full(2 * len(top), 2.7)}
    return collar, survey, assay


def _by_interval(samples):
    return {(str(h), round(f, 6)): i for i, (h, f) in enumerate(zip(samples.hole_id, samples.from_))}


@pytest.mark.parametrize("curved, atol", [(False, 1e-6), (True, 0.05)])
def test_midpoints_and_values_match_from_tables(curved, atol):
    collar, survey, assay = _tables(curved)
    ours = DrillholeSamples.from_tables(collar, survey, assay)
    theirs = DrillholeSamples.from_borehole_set(borehole_set_from_tables(collar, survey, assay, number_nodes=60))
    assert len(theirs) == len(ours)
    a, b = _by_interval(ours), _by_interval(theirs)
    assert a.keys() == b.keys()
    order_a = [a[k] for k in sorted(a)]
    order_b = [b[k] for k in sorted(a)]
    np.testing.assert_allclose(theirs.xyz_mid[order_b], ours.xyz_mid[order_a], atol=atol)
    for name in ('cu', 'density'):
        np.testing.assert_allclose(theirs.variables[name][order_b], ours.variables[name][order_a])
    assert theirs.metadata['source'] == 'from_borehole_set'


def test_positions_along_hole_follow_the_trajectory():
    collar, survey, assay = _tables(curved=False)
    samples = DrillholeSamples.from_borehole_set(borehole_set_from_tables(collar, survey, assay))
    reference = DrillholeSamples.from_tables(collar, survey, assay)
    md = np.array([0., 13.3, 79.])
    np.testing.assert_allclose(positions_along_hole(samples, 'H2', md),
                               positions_along_hole(reference, 'H2', md), atol=1e-6)


def test_copper_tables_match_from_tables():
    from gempy_plugins.resource_reporting.examples.tutorial_project import copper_project
    project = copper_project(upto='samples')
    t = project.tables
    ours = project.samples
    theirs = DrillholeSamples.from_borehole_set(borehole_set_from_tables(t['collar'], t['survey'], t['assay']))
    a, b = _by_interval(ours), _by_interval(theirs)
    assert a.keys() == b.keys()
    keys = sorted(a)
    np.testing.assert_allclose(theirs.xyz_mid[[b[k] for k in keys]], ours.xyz_mid[[a[k] for k in keys]], atol=1e-6)
    np.testing.assert_allclose(theirs.variables['cu'][[b[k] for k in keys]], ours.variables['cu'][[a[k] for k in keys]])


def test_hole_surveyed_only_at_the_collar_keeps_its_direction():
    collar, survey, assay = _tables(curved=False)
    survey = {'hole_id': ['H1', 'H2'], 'depth': [0., 0.], 'azimuth': [90., 45.], 'dip': [-70., -55.]}
    ours = DrillholeSamples.from_tables(collar, survey, assay)
    theirs = DrillholeSamples.from_borehole_set(borehole_set_from_tables(collar, survey, assay))
    a, b = _by_interval(ours), _by_interval(theirs)
    keys = sorted(a)
    np.testing.assert_allclose(theirs.xyz_mid[[b[k] for k in keys]], ours.xyz_mid[[a[k] for k in keys]], atol=1e-6)
