"""Wave 0 contract tests and spike demonstrations (see DESIGN.md)."""
import importlib
import inspect
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from gempy_plugins.wip.resource_reporting.contracts import (
    CATEGORY_ORDER, METADATA_DIAGNOSTICS, PER_CELL_DIAGNOSTICS, Category, ClassificationResult, DiagnosticsKeys,
    DomainEnsembleLike, EvidenceItem, EvidenceKind, REPORT_ITEM_IDS, Report, RPEEEResult, StatementRow, clause_id,
    extra_id, is_clause_id, is_table1_id, rows_total, table1_id, validate_diagnostics, validate_item_id,
)
from .verify_helper import parse_array_text, tiny_drillholes, verify_array

REPO_ROOT = Path(__file__).resolve().parents[4]

STUB_MODULES = [
    'gempy_plugins.property_estimation.drillholes',
    'gempy_plugins.property_estimation.compositing',
    'gempy_plugins.property_estimation.capping',
    'gempy_plugins.property_estimation.declustering',
    'gempy_plugins.property_estimation.transforms',
    'gempy_plugins.property_estimation.realizations',
    'gempy_plugins.property_estimation.block_model',
    'gempy_plugins.property_estimation.tonnage',
    'gempy_plugins.property_estimation.validation',
    'gempy_plugins.wip.resource_reporting',
    'gempy_plugins.wip.resource_reporting.contracts',
    'gempy_plugins.wip.resource_reporting.run_record',
    'gempy_plugins.wip.resource_reporting.extrapolation',
    'gempy_plugins.wip.resource_reporting.spacing',
    'gempy_plugins.wip.resource_reporting.geological_uncertainty',
    'gempy_plugins.wip.resource_reporting.classification',
    'gempy_plugins.wip.resource_reporting.indicators',
    'gempy_plugins.wip.resource_reporting.panels',
    'gempy_plugins.wip.resource_reporting.statement',
    'gempy_plugins.wip.resource_reporting.plotting',
    'gempy_plugins.wip.resource_reporting.rpeee',
    'gempy_plugins.wip.resource_reporting.rpeee.cutoff',
    'gempy_plugins.wip.resource_reporting.rpeee.quality_spec',
    'gempy_plugins.wip.resource_reporting.rpeee.shapes',
    'gempy_plugins.wip.resource_reporting.rpeee.pit_shell',
    'gempy_plugins.wip.resource_reporting.standards',
    'gempy_plugins.wip.resource_reporting.standards.perc_2021',
    'gempy_plugins.wip.resource_reporting.standards.perc_2021.table1_items',
    'gempy_plugins.wip.resource_reporting.standards.perc_2021.rounding',
    'gempy_plugins.wip.resource_reporting.standards.perc_2021.wording',
    'gempy_plugins.wip.resource_reporting.standards.perc_2021.profile',
    'gempy_plugins.wip.resource_reporting.evaluation',
    'gempy_plugins.wip.resource_reporting.evaluation.synthetic_truth',
    'gempy_plugins.wip.resource_reporting.evaluation.drilling',
    'gempy_plugins.wip.resource_reporting.evaluation.metrics',
    'gempy_plugins.property_estimation.multivariate',
]


# ---------------------------------------------------------------------------
# C7 / C11 / C9
# ---------------------------------------------------------------------------

def test_category_codes_round_trip_and_order():
    assert [c.code for c in CATEGORY_ORDER] == [1, 2, 3, 0]
    for category in Category:
        assert Category.from_code(category.code) is category
        assert Category(category.value) is category
    with pytest.raises(ValueError):
        Category.from_code(7)


@pytest.mark.parametrize('item_id', ['C6.7', 'C6.14', 'C1', 'CA4-3', 'T1-4.2(ii)', 'T1-4.3(ix)', 'T1-1.0',
                                     'T1-A2.4(ii)', 'T1-4.3', 'T1-5.5(xxi)', 'T1-5.5(xxii)', 'T1-4.2(xl)',
                                     'X-software-versions', 'X-evaluation-metrics'])
def test_valid_item_ids(item_id):
    assert validate_item_id(item_id) == item_id


@pytest.mark.parametrize('item_id', ['6.7', 'c6.7', 'T1-4.2ii', 'T1-4.2(II)', 'T1-4.2(iiii)', 'T1-4', 'T14.2(ii)',
                                     'T1-4.2()', 'T1-4.2(vx)', 'T1-4.2(iix)', 'X-', 'X-Upper', 'C6.7 ', '', None])
def test_invalid_item_ids(item_id):
    with pytest.raises(ValueError):
        validate_item_id(item_id)


def test_id_helpers():
    assert clause_id('6.7') == 'C6.7' and is_clause_id('C6.7') and not is_table1_id('C6.7')
    assert table1_id('4.2', 'ii') == 'T1-4.2(ii)' == table1_id('4.2', '(II)')
    assert table1_id('1.0') == 'T1-1.0'
    assert extra_id('evaluation-metrics') == 'X-evaluation-metrics'


def test_report_item_ids_are_valid_and_used():
    assert REPORT_ITEM_IDS and all(ids for ids in REPORT_ITEM_IDS.values())
    for ids in REPORT_ITEM_IDS.values():
        assert len(set(ids)) == len(ids)
        for item_id in ids:
            assert validate_item_id(item_id) == item_id
    assert REPORT_ITEM_IDS['RunRecord.software_versions'] == ('T1-4.2(iv)',)
    assert not any(item_id.startswith('X-software') for ids in REPORT_ITEM_IDS.values() for item_id in ids)


def test_evidence_item_validation_and_json():
    item = EvidenceItem('T1-4.2(ii)', EvidenceKind.PARAMETER, 'Composite length 2 m.',
                        dict(length=np.float64(2.0), holes=np.array([1, 2]), missing=float('nan')), ('a.png',))
    assert item.kind == 'parameter'
    assert json.loads(json.dumps(item.to_dict())) == dict(
        item_id='T1-4.2(ii)', kind='parameter', summary='Composite length 2 m.',
        payload=dict(length=2.0, holes=[1, 2], missing=None), artefacts=['a.png'])
    with pytest.raises(ValueError):
        EvidenceItem('4.2', 'parameter', 'x')
    with pytest.raises(ValueError):
        EvidenceItem('C6.7', 'opinion', 'x')
    with pytest.raises(ValueError):
        EvidenceItem('C6.7', 'note', '  ')


def test_classification_and_rpeee_results_are_reports():
    category = np.array([1, 2, 3, 0, 3], dtype=np.int8)
    result = ClassificationResult(category, convention_label='example convention', rationale='stated by the CP')
    assert isinstance(result, Report)
    assert result.counts() == {Category.MEASURED: 1, Category.INDICATED: 1, Category.INFERRED: 2,
                               Category.UNCLASSIFIED: 1}
    np.testing.assert_array_equal(result.mask(Category.INFERRED), [0, 0, 1, 0, 1])
    evidence = result.to_evidence()
    assert evidence[0].item_id == 'T1-4.4(i)' and json.dumps(evidence[0].to_dict())
    with pytest.raises(ValueError):
        ClassificationResult(category, convention_label='x', rationale='')
    with pytest.raises(ValueError):
        ClassificationResult(np.array([5]), convention_label='x', rationale='y')

    steps = dict(cutoff=np.array([True, True, False]), shell=np.array([True, False, True]))
    rpeee = RPEEEResult(steps['cutoff'] & steps['shell'], record=dict(cutoff=dict(variable='cu', value=0.3)),
                        steps=steps)
    assert isinstance(rpeee, Report) and rpeee.to_evidence()[0].payload['retained_cells'] == 1
    with pytest.raises(ValueError):
        RPEEEResult(np.array([1, 0]), record={})


def test_statement_row_schema_and_unrounded_totals():
    rows = [StatementRow(c, 'ore_zone', 'open_pit', None, 1000. * i, 2700. * i, {'cu': .5 * i},
                         {'cu': 2700. * i * .5 * i / 100}, {'cu': '%', 'cu_contained': 't'}, 'dry', 'in situ')
            for i, c in enumerate([Category.MEASURED, Category.INDICATED, Category.INFERRED], start=1)]
    tonnes, content = rows_total(rows, 'cu')
    assert tonnes == pytest.approx(2700. * 6) and content == pytest.approx(sum(r.contained['cu'] for r in rows))
    assert rows[0].to_dict()['category'] == 'measured'
    with pytest.raises(ValueError):
        StatementRow('inferred', 'z', 'open_pit', None, 1., 1., {'cu': 1.}, {}, {}, 'dry', 'in situ')
    with pytest.raises(ValueError):
        StatementRow('inferred', 'z', 'mars', None, 1., 1., {}, {}, {}, 'dry', 'in situ')
    with pytest.raises(ValueError):
        StatementRow('inferred', 'z', 'all', None, 1., 1., {}, {}, {}, 'moist', 'in situ')


# ---------------------------------------------------------------------------
# C6 / C2 / C5
# ---------------------------------------------------------------------------

def test_diagnostics_keys_are_unique_and_validated():
    keys = PER_CELL_DIAGNOSTICS + METADATA_DIAGNOSTICS
    assert len(set(keys)) == len(keys)
    declared = {v for k, v in vars(DiagnosticsKeys).items() if k.isupper()}
    assert declared == set(keys)
    validate_diagnostics({DiagnosticsKeys.KRIGING_VARIANCE: np.zeros((2, 3)), DiagnosticsKeys.SUPPORT: 'point'}, (2, 3))
    with pytest.raises(ValueError):
        validate_diagnostics({DiagnosticsKeys.KRIGING_VARIANCE: np.zeros(6)}, (2, 3))
    with pytest.raises(ValueError):
        validate_diagnostics({'kv': np.zeros((2, 3))}, (2, 3))
    validate_diagnostics({'x_custom': 1}, (2, 3), allow_extra=True)


def test_property_field_appended_fields_keep_positional_construction():
    from gempy_plugins.property_estimation.kriging import PropertyField
    field = PropertyField(np.zeros((2, 2, 2)), np.ones((2, 2, 2)), [(1, 0)])
    assert field.diagnostics is None and field.name is None
    named = PropertyField(np.zeros(1), np.zeros(1), [], {DiagnosticsKeys.SUPPORT: 'block'}, 'cu_pct')
    assert named.name == 'cu_pct' and named.diagnostics['support'] == 'block'


def _direct_block_model(density=None):
    """BlockModel built by direct dataclass construction (the Wave 1 cross-package rule)."""
    from gempy_plugins.property_estimation.block_model import BlockModel
    lith = np.array([1, 1, 2, 2, 3, 0])                   # last cell: above topography
    fault = np.zeros(6, dtype=int)
    fractions = {(1, 0): (lith == 1) * 1., (2, 0): (lith == 2) * 1., (3, 0): (lith == 3) * 1.}
    fractions[(2, 0)][4], fractions[(3, 0)][4] = .25, .75  # a mixed cell
    return BlockModel(extent=(0, 6, 0, 1, 0, 1), resolution=(6, 1, 1), cell_centers=np.zeros((6, 3)),
                      cell_volume=2., lith=lith, fault=fault, volume_fraction=fractions, density=density)


def test_domain_volume_fraction_and_cell_tonnes():
    from gempy_plugins.property_estimation.tonnage import cell_tonnes
    model = _direct_block_model()
    np.testing.assert_allclose(model.domain_volume_fraction(), [1, 1, 1, 1, 1, 0])
    np.testing.assert_allclose(model.domain_volume_fraction((2, 0)), [0, 0, 1, 1, .25, 0])
    np.testing.assert_allclose(model.domain_volume_fraction(((2, 0), (3, 0), (9, 9))), [0, 0, 1, 1, 1, 0])
    with pytest.raises(ValueError, match='density is required'):
        cell_tonnes(model)
    np.testing.assert_allclose(cell_tonnes(model, domain=(2, 0), density=2.5), [0, 0, 5, 5, 1.25, 0])
    density = np.array([2., 2., 3., np.nan, 3., np.nan])
    model = _direct_block_model(density=density)
    tonnes = cell_tonnes(model, domain=(1, 0))
    np.testing.assert_allclose(tonnes, [4, 4, 0, 0, 0, 0])          # NaN density outside the domain is ignored
    assert np.isnan(cell_tonnes(model)[3]) and cell_tonnes(model)[5] == 0   # but never hidden inside it
    np.testing.assert_allclose(cell_tonnes(model, domain=(1, 0), density=1.), [2, 2, 0, 0, 0, 0])  # argument wins
    # Gate 1 C3 amendment: a per-domain density mapping weights each key's fraction by its own density
    model = _direct_block_model()
    model.set_density({(1, 0): 2., (2, 0): 3., (3, 0): 4.}, basis='dry')
    assert cell_tonnes(model, domain=(2, 0))[4] == pytest.approx(2 * .25 * 3)
    assert cell_tonnes(model, domain=(3, 0))[4] == pytest.approx(2 * .75 * 4)
    assert cell_tonnes(model)[4] == pytest.approx(2 * (.25 * 3 + .75 * 4))
    assert cell_tonnes(model, domain=(2, 0), density=1.)[4] == pytest.approx(2 * .25)    # argument still wins


def test_domain_ensemble_stub_satisfies_protocol():
    from gempy_plugins.wip.resource_reporting.geological_uncertainty import DomainEnsemble
    ensemble = DomainEnsemble(np.ones((3, 5), dtype=int))
    assert isinstance(ensemble, DomainEnsembleLike)
    assert (ensemble.n_realizations, ensemble.n_cells) == (3, 5)


# ---------------------------------------------------------------------------
# import hygiene and stub signatures
# ---------------------------------------------------------------------------

def test_stub_modules_import_without_optional_dependencies():
    code = ("import sys, importlib\n"
            f"for name in {STUB_MODULES!r}:\n"
            "    importlib.import_module(name)\n"
            "print(sorted(m for m in ('pandas', 'pyvista', 'matplotlib', 'gstools', 'approvaltests', "
            "'gempy_probability', 'mmgpy') if m in sys.modules))\n")
    result = subprocess.run([sys.executable, '-c', code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-3000:]
    assert result.stdout.strip().splitlines()[-1] == '[]'


def _no_default(function, *names):
    parameters = inspect.signature(function).parameters
    return all(parameters[name].default is inspect.Parameter.empty for name in names)


def test_threshold_parameters_are_required():
    from gempy_plugins.property_estimation import block_model, capping, compositing, declustering, tonnage
    from gempy_plugins.wip.resource_reporting import extrapolation, spacing
    assert _no_default(extrapolation.assess_extrapolation, 'basis', 'nominal_spacing', 'factor')
    assert _no_default(capping.cap, 'cap_value')
    assert _no_default(compositing.composite, 'length', 'min_fraction')
    assert _no_default(declustering.cell_declustering_weights, 'cell_size')
    assert _no_default(tonnage.grade_tonnage_curve, 'cutoffs')
    assert _no_default(block_model.BlockModel.set_density, 'basis')
    assert _no_default(spacing.local_spacing, 'n_holes')
    assert _no_default(spacing.nominal_spacing, 'method')


THRESHOLD_MODULES = [  # modules whose parameters are thresholds/criteria: no numeric defaults at all
    'gempy_plugins.wip.resource_reporting.contracts',
    'gempy_plugins.wip.resource_reporting.extrapolation',
    'gempy_plugins.wip.resource_reporting.spacing',
    'gempy_plugins.wip.resource_reporting.classification',
    'gempy_plugins.wip.resource_reporting.rpeee',
    'gempy_plugins.wip.resource_reporting.rpeee.cutoff',
    'gempy_plugins.wip.resource_reporting.rpeee.quality_spec',
    'gempy_plugins.wip.resource_reporting.rpeee.shapes',
    'gempy_plugins.wip.resource_reporting.rpeee.pit_shell',
]


@pytest.mark.parametrize('module_name', THRESHOLD_MODULES)
def test_wip_signatures_have_no_numeric_defaults(module_name):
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


# ---------------------------------------------------------------------------
# SPIKE 1: GSTools 1.7 CovModel API
# ---------------------------------------------------------------------------

def test_gstools_covmodel_api():
    gs = pytest.importorskip('gstools')
    model = gs.Exponential(dim=3, var=2.0, len_scale=[10., 5., 2.], angles=[.3, 0., 0.], nugget=.1)
    assert model.len_scale == 10. and np.allclose(model.anis, [.5, .2]) and model.sill == pytest.approx(2.1)
    xyz = np.random.default_rng(0).normal(scale=5., size=(6, 3))
    lags = (xyz[:, None, :] - xyz[None, :, :]).reshape(-1, 3).T          # (dim, n) lag vectors
    covariance = model.cov_spatial(lags).reshape(6, 6)
    isometric = np.linalg.norm(model.isometrize(lags), axis=0)          # rotate + rescale to isotropic lag
    np.testing.assert_allclose(covariance.ravel(), model.covariance(isometric))
    # cov_spatial/covariance exclude the nugget at zero lag; cov_nugget includes it.
    np.testing.assert_allclose(np.diag(covariance), model.var)
    assert model.cov_nugget(0.) == pytest.approx(model.sill)
    assert np.allclose(model.main_axes()[0], [np.cos(.3), np.sin(.3), 0.])  # rows are the main axes


# ---------------------------------------------------------------------------
# SPIKE 2: flat cell order
# ---------------------------------------------------------------------------

def test_regular_grid_values_and_lith_block_share_c_order(dipping_model):
    from gempy_plugins.property_estimation.block_model import gather_active_nodes, scatter_active_nodes
    grid = dipping_model.grid.regular_grid
    resolution = tuple(int(n) for n in grid.resolution)
    centers = grid.values.reshape(*resolution, 3)
    extent = np.asarray(grid.extent)
    for axis in range(3):
        cell = (extent[2 * axis + 1] - extent[2 * axis]) / resolution[axis]
        expected = extent[2 * axis] + cell * (np.arange(resolution[axis]) + .5)
        index = [0, 0, 0, axis]
        index[axis] = slice(None)
        np.testing.assert_allclose(centers[tuple(index)], expected)    # x slowest, z fastest
    assert len(set(resolution)) == 3, "use distinct nx, ny, nz so axis transpositions cannot pass"
    assert dipping_model.grid.dense_grid is grid
    lith = dipping_model.solutions.raw_arrays.lith_block
    assert lith.shape == (int(np.prod(resolution)),)
    # Independent geometric check of lith_block order against regular_grid.values: the
    # 'dipping' model has planar contacts z = 28 + 0.3 (x - 50) (lower) and +30 (upper).
    xyz = grid.values
    lower_contact = 28. + .3 * (xyz[:, 0] - 50.)
    names = list(dipping_model.structural_frame.elements_names)
    upper_id, lower_id, basement_id = (names.index(n) + 1 for n in ('upper', 'lower', 'basement'))
    expected = np.where(xyz[:, 2] < lower_contact, basement_id,
                        np.where(xyz[:, 2] < lower_contact + 30., lower_id, upper_id))
    np.testing.assert_array_equal(lith, expected)
    # stratigraphy: within each column lith ids do not increase upwards (basement = largest id at the bottom)
    assert np.all(np.diff(lith.reshape(resolution).astype(int), axis=2) <= 0)

    nodes = np.flatnonzero(lith == lith.max())
    full = scatter_active_nodes(np.arange(len(nodes), dtype=float), nodes, lith.size)
    assert np.isnan(full[lith != lith.max()]).all()
    np.testing.assert_array_equal(gather_active_nodes(full, nodes), np.arange(len(nodes)))
    batch = scatter_active_nodes(np.ones((2, len(nodes))), nodes, lith.size, fill=0.)
    assert batch.shape == (2, lith.size) and batch.sum() == 2 * len(nodes)


# ---------------------------------------------------------------------------
# SPIKE 3: active embedding nodes -> full-grid cells
# ---------------------------------------------------------------------------

def test_active_embedding_nodes_map_to_grid_cells(faulted_model):
    from gempy_plugins.property_estimation.geological_coordinates import (
        AnisotropicGraph, GeologicalEmbedding, GeologicalMetricField)
    metric = GeologicalMetricField.from_gempy(faulted_model, 'lower', anisotropy_ratio=5)
    graph = AnisotropicGraph.from_metric(metric)
    embedding = GeologicalEmbedding.from_graph(graph, landmarks=8, dimensions=3)
    grid = faulted_model.grid.regular_grid
    raw = faulted_model.solutions.raw_arrays
    lower_id = list(faulted_model.structural_frame.elements_names).index('lower') + 1

    assert embedding.grid_shape == tuple(int(n) for n in grid.resolution)
    np.testing.assert_array_equal(embedding.node_indices, np.flatnonzero(metric.active_mask))
    assert np.all(np.diff(embedding.node_indices) > 0)
    np.testing.assert_allclose(metric.positions, grid.values)
    np.testing.assert_array_equal(np.flatnonzero(raw.lith_block == lower_id), embedding.node_indices)
    # one connected component per fault block of the unit
    for component in np.unique(embedding.component_ids):
        blocks = np.unique(raw.fault_block[embedding.node_indices[embedding.component_ids == component]])
        assert len(blocks) == 1
    assert sorted(map(tuple, embedding.metadata['domain_keys'])) == [(lower_id, 0), (lower_id, 1)]


# ---------------------------------------------------------------------------
# SPIKE 4: kriging weights and block moments from the conditioning blocks
# ---------------------------------------------------------------------------

def _node_weights(posterior, nodes):
    """lambda(x) = phi(x) @ projected.T @ whitener.T  (= phi(x) phi_o.T C_oo^+), per component."""
    simulator, torch = posterior.simulator, posterior.torch
    weights = np.zeros((len(nodes), len(posterior.observation_values)))
    components = simulator._component_ids[nodes]
    for component, block in posterior._blocks.items():
        rows = np.flatnonzero(components == component)
        if len(rows):
            phi = simulator._basis(nodes[rows]).to(torch.float64)
            weights[np.ix_(rows, block.indices)] = (phi @ block.projected_basis.T @ block.whitener.T).cpu().numpy()
    return weights


def _block_moments(posterior, block_nodes):
    """Posterior mean/variance of the average over ``block_nodes`` (may straddle components).

    Each component contributes its averaged basis row with weight n_c / n; components
    are independent a priori and a posteriori, so variances add with weight (n_c / n)**2.
    """
    simulator, torch = posterior.simulator, posterior.torch
    components = simulator._component_ids[block_nodes]
    mean, variance = posterior.mean, 0.
    for component in np.unique(components):
        members = block_nodes[components == component]
        share = len(members) / len(block_nodes)
        phi = simulator._basis(members).to(torch.float64).mean(dim=0)
        block = posterior._blocks.get(int(component))
        component_variance = float(phi @ phi)
        if block is not None:
            mean += share * float(phi @ block.mean_coefficients)
            component_variance -= float(((phi @ block.projected_basis.T) ** 2).sum())
        variance += share ** 2 * component_variance
    return mean, variance


def test_weights_and_block_moments_match_dense_simple_kriging(split_plane_embedding):
    pytest.importorskip('torch')
    from gempy_plugins.property_estimation.gaussian_fields import GaussianCovariance, GaussianFieldSimulator
    simulator = GaussianFieldSimulator(split_plane_embedding, GaussianCovariance(2., 3.), n_frequencies=48,
                                       dtype='float64')
    n = len(split_plane_embedding.node_indices)
    observations, values, mean = np.array([0, 7, 12, 20]), np.array([1., 4., 2., .5]), 2.
    noise = np.array([0., .1, 0., 0.])
    posterior = simulator.condition(observations, values, mean=mean, noise_variance=noise)

    # dense numpy simple-kriging oracle on the finite-feature covariance actually used
    covariance = simulator.finite_covariance(np.arange(n)).numpy()
    data_covariance = covariance[np.ix_(observations, observations)] + np.diag(noise)
    oracle_weights = np.linalg.solve(data_covariance, covariance[:, observations].T).T

    nodes = np.arange(n)
    weights = _node_weights(posterior, nodes)
    np.testing.assert_allclose(weights, oracle_weights, atol=1e-10)
    moments = posterior.moments()
    np.testing.assert_allclose(mean + weights @ (values - mean), moments.mean.numpy(), atol=1e-10)
    point_variance = np.diag(covariance) - np.einsum('ij,ij->i', oracle_weights, covariance[:, observations])
    np.testing.assert_allclose(moments.variance.numpy(), point_variance, atol=1e-10)
    # weights vanish across components (fault-like split). Checked on the dense oracle,
    # whose covariance comes from finite_covariance, independently of _blocks.
    components = simulator._component_ids
    np.testing.assert_allclose(oracle_weights[np.ix_(components == 0, components[observations] == 1)], 0.,
                               atol=1e-12)

    split = int(np.sum(components == 0))
    blocks = [np.array([1, 2, 8, 9]), np.array([split + 1, split + 2, split + 6]),
              np.array([split - 2, split - 1, split, split + 1, split + 2])]   # last one straddles components
    for block_nodes in blocks:
        block_mean, block_variance = _block_moments(posterior, block_nodes)
        c_bb = covariance[np.ix_(block_nodes, block_nodes)].mean()
        c_bo = covariance[np.ix_(block_nodes, observations)].mean(axis=0)
        oracle_mean = mean + c_bo @ np.linalg.solve(data_covariance, values - mean)
        oracle_variance = c_bb - c_bo @ np.linalg.solve(data_covariance, c_bo)
        assert block_mean == pytest.approx(oracle_mean, abs=1e-10)
        assert block_variance == pytest.approx(oracle_variance, abs=1e-10)
        # block mean is the average of point means; block variance <= mean point variance
        assert block_mean == pytest.approx(moments.mean.numpy()[block_nodes].mean(), abs=1e-10)
        assert block_variance <= moments.variance.numpy()[block_nodes].mean() + 1e-12


# ---------------------------------------------------------------------------
# C12: verify helper
# ---------------------------------------------------------------------------

def test_parse_array_text_round_trip():
    array = np.array([[1.5, np.nan], [-2e-7, 3.]])
    text = np.array2string(array, precision=6, separator=' ', max_line_width=np.inf)
    np.testing.assert_allclose(parse_array_text(text), array.ravel(), equal_nan=True)


def test_verify_array_approval():
    pytest.importorskip('approvaltests')
    table = tiny_drillholes(seed=0)
    assert len(table['grade']) == 40 and set(table['hole_id']) == {'DH01', 'DH02', 'DH03', 'DH04'}
    verify_array(table['grade'][:10], 'tiny_drillholes_grade')
