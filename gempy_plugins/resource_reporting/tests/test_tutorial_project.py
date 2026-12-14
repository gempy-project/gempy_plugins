"""The shared tutorial project rebuilds the metallic worked example stage by stage."""
import numpy as np
import pytest

from gempy_plugins.resource_reporting.tutorial_project import CHOICES, STAGES, copper_project


@pytest.fixture(scope='module')
def full():
    return copper_project('extraction')


def test_early_stage_leaves_later_fields_empty():
    project = copper_project('samples')
    assert project.samples is not None and project.composites is None and project.block_model is None
    assert 'stages done: tables, samples' in repr(project)


def test_unknown_stage_is_refused():
    with pytest.raises(ValueError, match='upto must be one of'):
        copper_project('statement')


def test_full_project_matches_the_metallic_example(full):
    """Same numbers as the original worked example (1146 of 6250 cells retained)."""
    assert full.extraction.mask.size == 6250
    assert int(full.extraction.mask.sum()) == 1146
    assert set(full.domains) == {'lower unit, west block', 'lower unit, east block'}
    assert full.realizations.values.shape[0] == CHOICES['n_realizations']
    assert np.isfinite(full.block_model.fields['cu'][full.block_model.lith == full.lower]).all()
    assert full.classification.record['overrides'], 'the CP override is applied'
    assert full.stage == STAGES[-1]
