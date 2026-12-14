"""F3: the quick evaluation configuration is deterministic and passes a broad sanity gate. Offline.

The quick configuration (``evaluation/configs/quick.json``) runs one drilling design
(a/2) on six truth seeds in about 25 s. The only coverage check is the broad gate of the
evaluation plan: the between-replicate mean 90% panel coverage of the truth-domain,
true-variogram arm lies in [0.80, 0.97] (six replicates, at least five required). Every
other evaluation number is reported in ``evaluation/RESULTS.md``, not tested.
"""
import json
import math

import pytest

pytest.importorskip('torch')

from gempy_plugins.wip.resource_reporting.contracts import jsonable
from gempy_plugins.wip.resource_reporting.evaluation import pipeline


@pytest.fixture(scope='module')
def quick_config():
    return pipeline.load_config('quick')


@pytest.fixture(scope='module')
def quick_result(quick_config):
    return pipeline.run_evaluation(quick_config, workers=1)


def _canonical(result) -> str:
    return json.dumps(jsonable(pipeline.deterministic_view(result.to_dict())), sort_keys=True, default=str)


def test_quick_config_is_deterministic(quick_config, quick_result):
    again = pipeline.run_evaluation(quick_config, workers=1)
    assert _canonical(again) == _canonical(quick_result)


def test_every_quick_replicate_completes(quick_result):
    failed = [(r['design'], r['truth_seed'], r['error']) for r in quick_result.replicates if r['status'] != 'ok']
    assert not failed
    design = quick_result.aggregates['designs']['a/2']
    assert design['n_ok'] == len(quick_result.config['truth_seeds'])


def test_quick_sanity_gate(quick_config, quick_result):
    gate = quick_result.aggregates['sanity_gate']
    assert gate['arm'] == 'true_domain/true_variogram' and gate['level'] == 0.9
    assert gate['band'] == [0.80, 0.97]
    (row,) = gate['rows']
    assert row['enough'], f"only {row['n_replicates']} replicates; the gate needs {gate['min_replicates']}"
    assert row['inside'], f"90% coverage {row['mean']:.3f} outside {gate['band']}"
    entry = quick_result.aggregates['designs']['a/2']['m1']['true_domain/true_variogram']['0.9']
    assert entry['n_replicates'] >= quick_config['sanity_gate']['min_replicates']
    assert 0.80 <= entry['replicate_mean'] <= 0.97


def test_quick_metrics_are_present_and_finite(quick_result):
    design = quick_result.aggregates['designs']['a/2']
    assert 'true_domain/matched_basis_oracle_control' in pipeline.ARMS
    for arm in pipeline.ARMS:
        for level in ('0.5', '0.8', '0.9'):
            assert math.isfinite(design['m1'][arm][level]['replicate_mean']), (arm, level)
    assert math.isfinite(design['m2']['kriging_variance']['per_replicate']['mean'])
    for name in ('distance', 'panel_precision'):
        assert design['m3'][name]['pooled_holds'] in (True, False, None)
    assert math.isfinite(design['m5']['brier_ensemble']['mean'])
    assert math.isfinite(design['m6']['tonnes estimate vs truth']['mean'])
    assert set(design['m7']) == {'kriged', 'etype', 'simulated'}
    rows = quick_result.m4.rows
    assert len(rows) == 3 and all(abs(r['difference']) < 0.01 for r in rows)


def test_outputs_and_wording(quick_result, tmp_path):
    from gempy_plugins.wip.resource_reporting.evaluation.run_evaluation import write_outputs
    paths = write_outputs(quick_result, tmp_path, command='quick (test)')
    text = paths['results_md'].read_text()
    assert '## M1: panel interval coverage' in text and '## Caveats' in text
    assert 'strict=False, absolute=False' in text
    for label in ('CP-defined for this synthetic example', 'an industry convention, used for illustration only'):
        assert label in text
    standard, stem = 'PE' + 'RC', 'com' + 'pliant'   # assembled so the wording audits find none in this file
    for forbidden in (f"{standard}-{stem}", f"{standard} {stem}", f"{standard} classification"):
        assert forbidden.lower() not in text.lower()
    from gempy_plugins.wip.resource_reporting.standards.perc_2021.wording import check_terms
    assert check_terms(text) == []
    record = json.loads(paths['run_record'].read_text())
    item_ids = {item['item_id'] for item in record['items']}
    assert item_ids == {'T1-4.2(iv)', 'X-evaluation-metrics'}
    evidence = quick_result.to_evidence()
    assert len(evidence) == len(quick_result.reports)
    assert {item.item_id for item in evidence} == {'X-evaluation-metrics'}


def test_supersampled_block_model_of_the_refused_replicate():
    """Regression: the full run's a/2 replicate for truth seed 1013 has one cell centre on a
    re-interpolated surface, which BlockModel.from_geo_model(supersample=3) used to refuse.
    The lith_block id now stands for such centres and the count is recorded (the
    constructed case is in property_estimation/tests/test_block_model.py)."""
    from gempy_plugins.property_estimation.block_model import BlockModel

    config = pipeline.load_config('full')
    design_index = [d['name'] for d in config['designs']].index('a/2')
    truth = pipeline.make_truth(config, 1013)
    campaign = pipeline.drill(config, truth, config['designs'][design_index],
                              pipeline.replicate_seeds(config, 1013, design_index)['drilling'])
    geo_model, _ = pipeline.reinterpolate_geology(
        truth, campaign.contacts, orientation_neighbours=int(config['geology']['orientation_neighbours']))
    block = BlockModel.from_geo_model(geo_model, supersample=int(config['m6']['supersample']))
    assert block.metadata['centres_on_surface_from_lith_block'] <= 1     # 1 with the engine of this release
    assert math.isclose(float(block.domain_volume_fraction().sum()), block.n_cells, rel_tol=1e-12)
