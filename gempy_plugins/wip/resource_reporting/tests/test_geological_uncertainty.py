"""Tests for geological-domain ensembles (B3, contract C5). Offline, small models only."""
import importlib.util
import json
import subprocess
import sys

import numpy as np
import pytest

from gempy_plugins.wip.resource_reporting.contracts import REPORT_ITEM_IDS, DiagnosticsKeys, DomainEnsembleLike
from gempy_plugins.wip.resource_reporting.geological_uncertainty import (
    DomainEnsemble, cross_check_with_gempy_probability, from_gempy_probability, run_perturbed_ensemble,
    surface_point_jitter)

from .verify_helper import small_geological_model, verify_array


def _toy_ensemble():
    lith = np.array([[1, 1, 2, 3],
                     [1, 2, 2, 3],
                     [1, 3, 2, 3],
                     [1, 1, 2, 3]])
    fault = np.array([[0, 0, 0, 1],
                      [0, 0, 1, 1],
                      [0, 0, 0, 1],
                      [0, 0, 1, 1]])
    return DomainEnsemble(lith, fault, metadata={'producer': 'test', 'cell_volume': 2.})


# ---------------------------------------------------------------------------
# DomainEnsemble on plain arrays
# ---------------------------------------------------------------------------

def test_satisfies_protocol_and_shapes():
    ensemble = _toy_ensemble()
    assert isinstance(ensemble, DomainEnsembleLike)
    assert (ensemble.n_realizations, ensemble.n_cells) == (4, 4)
    assert ensemble.domain_keys() == [(1, 0), (2, 0), (2, 1), (3, 0), (3, 1)]


def test_probability_of_lith_key_and_group():
    ensemble = _toy_ensemble()
    np.testing.assert_allclose(ensemble.probability(1), [1., .5, 0., 0.])
    np.testing.assert_allclose(ensemble.probability(np.int64(2)), [0., .25, 1., 0.])
    np.testing.assert_allclose(ensemble.probability((2, 1)), [0., 0., .5, 0.])
    np.testing.assert_allclose(ensemble.probability(((2, 0), (2, 1))), ensemble.probability(2))
    np.testing.assert_allclose(ensemble.probability([[3, 0], [3, 1]]), [0., .25, 0., 1.])


def test_probabilities_sum_to_one_per_cell():
    ensemble = _toy_ensemble()
    keys, p_domain = ensemble.domain_probabilities()
    ids, p_lith = ensemble.lith_probabilities()
    np.testing.assert_allclose(p_domain.sum(axis=0), 1.)
    np.testing.assert_allclose(p_lith.sum(axis=0), 1.)
    np.testing.assert_allclose(sum(ensemble.probability(k) for k in keys), 1.)
    np.testing.assert_allclose(sum(ensemble.probability(int(i)) for i in ids), 1.)


def test_fault_none_means_fault_block_zero():
    ensemble = DomainEnsemble(np.array([[1, 2], [1, 1]]))
    np.testing.assert_allclose(ensemble.probability((1, 0)), [1., .5])
    np.testing.assert_allclose(ensemble.probability((1, 1)), [0., 0.])
    assert ensemble.domain_keys() == [(1, 0), (2, 0)]


def test_entropy_zero_for_deterministic_and_log_k_for_uniform():
    deterministic = DomainEnsemble(np.tile([1, 2, 3, 3], (5, 1)))
    entropy = deterministic.entropy()
    assert np.all(entropy == 0.) and not np.any(np.signbit(entropy))

    k = 3
    uniform = DomainEnsemble(np.repeat(np.arange(1, k + 1), 4)[:, None].repeat(6, axis=1))  # 12 x 6
    np.testing.assert_allclose(uniform.entropy(), np.log(k))
    two = DomainEnsemble(np.array([[1, 5], [2, 5]]))
    np.testing.assert_allclose(two.entropy(), [np.log(2), 0.])


def test_entropy_by_domain_reflects_fault_uncertainty():
    ensemble = DomainEnsemble(np.array([[1], [1]]), np.array([[0], [1]]))
    assert ensemble.entropy()[0] == 0.
    np.testing.assert_allclose(ensemble.entropy(by='domain'), np.log(2))
    with pytest.raises(ValueError):
        ensemble.entropy(by='fault')


def test_most_likely_with_smallest_id_tie_break():
    ensemble = _toy_ensemble()
    np.testing.assert_array_equal(ensemble.most_likely, [1, 1, 2, 3])
    np.testing.assert_allclose(ensemble.most_likely_probability(), [1., .5, 1., 1.])
    tie = DomainEnsemble(np.array([[4, 2], [2, 4]]))
    np.testing.assert_array_equal(tie.most_likely, [2, 2])


def test_domain_volumes_and_intervals():
    ensemble = _toy_ensemble()
    volumes = ensemble.domain_volumes(2.)
    np.testing.assert_allclose(volumes[(1, 0)], [4., 2., 2., 4.])
    np.testing.assert_allclose(sum(volumes.values()), 8.)  # total volume per realization
    per_cell = ensemble.domain_volumes(np.array([1., 2., 3., 4.]), groups=[1, ((3, 0), (3, 1))])
    np.testing.assert_allclose(per_cell[1], [3., 1., 1., 3.])
    np.testing.assert_allclose(per_cell[((3, 0), (3, 1))], [4., 4., 6., 4.])

    intervals = ensemble.domain_volume_intervals(2., quantiles=[.1, .5, .9])
    lith1 = intervals[(1, 0)]
    assert (lith1['min'], lith1['max'], lith1['mean']) == (2., 4., 3.)
    assert set(lith1['quantiles']) == {.1, .5, .9}
    with pytest.raises(ValueError):
        ensemble.domain_volume_intervals(2., quantiles=[1.5])
    with pytest.raises(ValueError):
        ensemble.domain_volumes(np.ones(3))


def test_lith_at_and_logged_mismatch():
    ensemble = _toy_ensemble()
    np.testing.assert_array_equal(ensemble.lith_at([0, 1]), [[1, 1], [1, 2], [1, 3], [1, 1]])
    np.testing.assert_array_equal(ensemble.logged_mismatch([0, 1], [1, 1]), [0, 1, 1, 0])


def test_diagnostics_use_c6_keys():
    ensemble = _toy_ensemble()
    diagnostics = ensemble.diagnostics((1, 0))
    assert set(diagnostics) == {DiagnosticsKeys.DOMAIN_PROBABILITY, DiagnosticsKeys.DOMAIN_ENTROPY}
    assert all(v.shape == (ensemble.n_cells,) for v in diagnostics.values())


def test_validation_of_inputs():
    with pytest.raises(ValueError):
        DomainEnsemble(np.ones(4, dtype=int))
    with pytest.raises(ValueError):
        DomainEnsemble(np.ones((2, 4), dtype=int), np.ones((2, 3), dtype=int))
    with pytest.raises(ValueError):
        DomainEnsemble(np.array([[1., np.nan]]))
    with pytest.raises(ValueError):
        DomainEnsemble(np.array([[1.4, 2.]]))
    with pytest.raises(ValueError):
        _toy_ensemble().probability((1, 2, 3))


def test_from_lith_blocks_flattens_c_order_and_rounds_float_ids():
    resolution = (2, 3, 2)
    blocks = [np.arange(12).reshape(resolution) % 3 + 1., np.full(resolution, 2.)]
    ensemble = DomainEnsemble.from_lith_blocks(blocks, [np.zeros(resolution), np.ones(resolution)])
    assert ensemble.lith.shape == (2, 12) and np.issubdtype(ensemble.lith.dtype, np.integer)
    np.testing.assert_array_equal(ensemble.lith[0], np.arange(12) % 3 + 1)
    assert ensemble.metadata['producer'] == 'lith_blocks'
    np.testing.assert_allclose(ensemble.probability((2, 1)), .5 * np.ones(12))
    with pytest.raises(ValueError):
        DomainEnsemble.from_lith_blocks([np.ones(3), np.ones(4)])


def test_to_evidence_item_id_and_json():
    ensemble = _toy_ensemble()
    items = ensemble.to_evidence()
    assert [item.item_id for item in items] == list(REPORT_ITEM_IDS['geological_uncertainty.DomainEnsemble'])
    payload = items[0].payload
    assert payload['n_realizations'] == 4 and payload['producer'] == 'test'
    assert payload['fraction_cells_with_disagreement'] == .25
    assert payload['domain_volume_range_m3'][0] == dict(domain=[1, 0], min=2., mean=3., max=4.)
    json.dumps(items[0].to_dict())


def test_verify_entropy_approval():
    lith = np.array([[1, 1, 2, 3, 1], [1, 2, 2, 3, 2], [1, 3, 2, 2, 3], [1, 1, 3, 3, 1]])
    verify_array(DomainEnsemble(lith).entropy(), 'toy_entropy')


# ---------------------------------------------------------------------------
# gempy_probability adapter (works without the package)
# ---------------------------------------------------------------------------

def test_from_gempy_probability_plain_arrays_without_the_package():
    rng = np.random.default_rng(3)
    lith = rng.integers(1, 4, size=(2, 3, 10)).astype(float)  # (chains, draws, n_cells), float-coded
    ensemble = from_gempy_probability(lith)
    assert ensemble.lith.shape == (6, 10) and ensemble.metadata['producer'] == 'gempy_probability'
    np.testing.assert_array_equal(ensemble.lith, lith.reshape(6, 10).astype(int))
    shaped = from_gempy_probability(np.ones((4, 2, 3, 2)))
    assert shaped.lith.shape == (4, 12)
    listed = from_gempy_probability([np.ones(5), 2 * np.ones(5)])
    np.testing.assert_allclose(listed.entropy(), np.log(2))


def test_from_gempy_probability_accepts_torch_tensor():
    torch = pytest.importorskip('torch')
    ensemble = from_gempy_probability(torch.tensor([[1., 2.], [1., 1.]]))
    np.testing.assert_allclose(ensemble.probability(1), [1., .5])


def test_cross_check_with_gempy_probability():
    # Probe in a subprocess: a failed partial import of gempy_probability (pyro/arviz) can
    # leave modules and gempy's global backend changed for the rest of the session.
    if importlib.util.find_spec('gempy_probability') is None:
        pytest.skip("gempy_probability not installed")
    probe = subprocess.run([sys.executable, '-c', 'from gempy_plugins.optional_dependencies import '
                            'require_gempy_probability; require_gempy_probability()'],
                           capture_output=True, text=True, timeout=300)
    if probe.returncode != 0:
        pytest.skip("gempy_probability not importable: " + (probe.stderr.strip().splitlines() or ['?'])[-1])
    differences = cross_check_with_gempy_probability(_toy_ensemble())
    assert differences['probability'] < 1e-12 and differences['entropy'] < 1e-12


# ---------------------------------------------------------------------------
# perturbed-input runner on a small GemPy model
# ---------------------------------------------------------------------------

RESOLUTION = (6, 4, 5)


@pytest.fixture(scope='module')
def base_model():
    return small_geological_model('dipping', RESOLUTION)


def test_noop_perturbation_reproduces_base_model(base_model):
    base_lith = np.asarray(base_model.solutions.raw_arrays.lith_block).ravel().copy()
    ensemble = run_perturbed_ensemble(base_model, lambda model, rng: None, 2, seed=1, sample_domains='reassign')
    assert ensemble.lith.shape == (2, int(np.prod(RESOLUTION)))
    np.testing.assert_array_equal(ensemble.lith[0], base_lith)
    np.testing.assert_array_equal(ensemble.lith[1], base_lith)
    assert np.all(ensemble.entropy() == 0.)


def test_perturbed_runner_is_deterministic_by_seed_and_leaves_input_untouched(base_model):
    points_before = base_model.surface_points_copy.data.copy()
    lith_before = np.asarray(base_model.solutions.raw_arrays.lith_block).copy()
    jitter = surface_point_jitter([0., 0., 8.])

    first = run_perturbed_ensemble(base_model, jitter, 5, seed=7, sample_domains='logged')
    again = run_perturbed_ensemble(base_model, jitter, 5, seed=7, sample_domains='logged')
    prefix = run_perturbed_ensemble(base_model, jitter, 3, seed=7, sample_domains='logged')
    other = run_perturbed_ensemble(base_model, jitter, 5, seed=8, sample_domains='logged')

    np.testing.assert_array_equal(first.lith, again.lith)
    np.testing.assert_array_equal(first.lith[:3], prefix.lith)  # realization r does not depend on n
    assert not np.array_equal(first.lith, other.lith)
    assert first.entropy().max() > 0.
    keys, p = first.domain_probabilities()
    np.testing.assert_allclose(p.sum(axis=0), 1.)

    np.testing.assert_array_equal(base_model.surface_points_copy.data, points_before)
    np.testing.assert_array_equal(np.asarray(base_model.solutions.raw_arrays.lith_block), lith_before)

    meta = first.metadata
    assert (meta['seed'], meta['seeds'], meta['sample_domains']) == (7, [7] * 5, 'logged')
    assert meta['perturbation']['kind'] == 'surface_point_jitter'
    assert meta['cell_volume'] == pytest.approx(100 / 6 * 40 / 4 * 100 / 5)
    payload = first.to_evidence()[0].payload
    assert payload['seed'] == 7 and payload['sample_domains'] == 'logged'
    json.dumps(first.to_evidence()[0].to_dict())


def test_fixed_surface_points_are_restored(base_model, monkeypatch):
    import gempy as gp
    base_lith = np.asarray(base_model.solutions.raw_arrays.lith_block).ravel()
    base_z = base_model.surface_points_copy.data['Z'].copy()
    n_points = base_z.size
    jitter = surface_point_jitter(8.)
    fixed_all = run_perturbed_ensemble(base_model, jitter, 2, seed=3, sample_domains='logged',
                                       fixed_surface_points=np.ones(n_points, dtype=bool))
    np.testing.assert_array_equal(fixed_all.lith, np.tile(base_lith, (2, 1)))
    assert fixed_all.metadata['n_fixed_surface_points'] == n_points

    seen = {}
    original_compute = gp.compute_model

    def recording_compute(model, *args, **kwargs):
        seen['z'] = model.surface_points_copy.data['Z'].copy()
        return original_compute(model, *args, **kwargs)

    monkeypatch.setattr(gp, 'compute_model', recording_compute)
    rows = [0, 3]
    partial = run_perturbed_ensemble(base_model, jitter, 1, seed=3, sample_domains='logged', fixed_surface_points=rows)
    assert partial.metadata['n_fixed_surface_points'] == 2
    free = np.setdiff1d(np.arange(n_points), rows)
    np.testing.assert_array_equal(seen['z'][rows], base_z[rows])  # logged contacts kept
    assert not np.allclose(seen['z'][free], base_z[free])  # the rest was jittered


def _grow(model, rng):
    import gempy as gp
    gp.add_surface_points(model, x=[50.], y=[20.], z=[60.], elements_names=['upper'])


def test_fixed_surface_points_reject_changed_point_count(base_model):
    with pytest.raises(ValueError, match='number of surface points'):
        run_perturbed_ensemble(base_model, _grow, 1, seed=0, sample_domains='logged', fixed_surface_points=[0])


def test_noop_on_faulted_model_keeps_fault_blocks():
    model = small_geological_model('faulted', (10, 4, 7))
    base_lith = np.asarray(model.solutions.raw_arrays.lith_block).ravel()
    base_fault = np.asarray(model.solutions.raw_arrays.fault_block).ravel()
    ensemble = run_perturbed_ensemble(model, lambda m, rng: None, 1, seed=0, sample_domains='reassign')
    np.testing.assert_array_equal(ensemble.lith[0], base_lith)
    np.testing.assert_array_equal(ensemble.fault[0], base_fault)
    keys, p = ensemble.domain_probabilities()
    assert {fault for _, fault in keys} == {0, 1}
    np.testing.assert_allclose(p.sum(axis=0), 1.)


def test_jitter_restricted_to_elements(monkeypatch):
    import gempy as gp
    model = small_geological_model('faulted', (10, 4, 7))
    points = model.surface_points_copy
    fault_rows = points.data['id'] == points.name_id_map['fault']
    seen = {}
    original_compute = gp.compute_model

    def recording_compute(m, *args, **kwargs):
        seen['xyz'] = m.surface_points_copy.xyz.copy()
        return original_compute(m, *args, **kwargs)

    monkeypatch.setattr(gp, 'compute_model', recording_compute)
    run_perturbed_ensemble(model, surface_point_jitter(5., elements=['upper', 'lower']), 1, seed=2,
                           sample_domains='reassign')
    np.testing.assert_array_equal(seen['xyz'][fault_rows], points.xyz[fault_rows])
    assert np.all(np.any(seen['xyz'][~fault_rows] != points.xyz[~fault_rows], axis=1))


def test_runner_argument_validation(base_model):
    noop = lambda model, rng: None  # noqa: E731
    with pytest.raises(ValueError):
        run_perturbed_ensemble(base_model, noop, 1, seed=0, sample_domains='both')
    with pytest.raises(ValueError):
        run_perturbed_ensemble(base_model, noop, 0, seed=0, sample_domains='logged')
    with pytest.raises(ValueError):
        run_perturbed_ensemble(base_model, noop, 1, seed=0, sample_domains='logged', fixed_surface_points=[999])
    with pytest.raises(ValueError):
        surface_point_jitter(-1.)


def test_logged_without_fixed_points_warns(base_model):
    """Gate 1: 'logged' without fixed contacts warns (it does not raise); 'reassign' does not."""
    import warnings
    jitter = surface_point_jitter(3.)
    with pytest.warns(UserWarning, match='fixed_surface_points'):
        run_perturbed_ensemble(base_model, jitter, 1, seed=1, sample_domains='logged')
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        run_perturbed_ensemble(base_model, jitter, 1, seed=1, sample_domains='reassign')
        run_perturbed_ensemble(base_model, jitter, 1, seed=1, sample_domains='logged', fixed_surface_points=[0])
    assert not any('fixed_surface_points' in str(w.message) for w in record)
