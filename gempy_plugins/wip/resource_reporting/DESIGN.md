# resource_reporting: design and frozen contracts (Wave 0)

Status: **wip, unstable API.** This page freezes the shared contracts C1–C12 so the
Wave 1 packages can be built in parallel. If a Wave 1 package needs to change a
contract, flag it at the wave gate. Do not change it silently.

The package is **not a compliance tool**. It records evidence that a Competent Person
(CP) can use when preparing a disclosure oriented to the PERC Reporting Standard 2021.
Classification and every threshold remain the CP's decision.

## House rules (apply to every module, doc and test)

- **Wording.** Never describe output as meeting the standard. The F5 audit greps for
  the forbidden labels, including negated forms, so write "not a compliance tool"
  instead.
- **No default thresholds** anywhere in classification, RPEEE, the extrapolation
  factor, nominal spacing, cut-offs, caps, density or composite length. These are
  required arguments. `tests/test_contracts.py` enforces this with `inspect` for the
  stubs, and F5 extends it. `test_wip_signatures_have_no_numeric_defaults` bans *any*
  int or float default in the threshold-bearing modules (`contracts`, `extrapolation`,
  `spacing`; Wave 2 adds `classification` and `rpeee/*`). Memory or formatting knobs
  elsewhere, such as chunk sizes or JSON indent, may keep numeric defaults.
- **No text of the standard.** Do not commit the standard's text or quote it in code or
  docs. Table 1 items get namespaced IDs plus a paraphrase of at most 8 words in our own
  words.
- **Imports.** `import gempy_plugins.wip.resource_reporting` and every stub module
  import with core dependencies only: no pandas, gstools, matplotlib, pyvista,
  gempy_probability, mmgpy or approvaltests at import time (enforced by a subprocess
  test). gempy, torch and scipy are already loaded by `gempy_plugins/__init__.py`.
  Import optional libraries lazily through `gempy_plugins.optional_dependencies.require_*`.
  Use `from __future__ import annotations` with `TYPE_CHECKING` imports for type hints.
- **Additive changes only** in `property_estimation`. Existing signatures stay as they
  are, and new fields are appended with defaults.
- **Tests run offline** with `~/.venv/2025/bin/python -m pytest <paths> -q -p no:cacheprovider`.
  Build models with `make_geological_model`; never download data.

## Global conventions

| Topic | Convention |
|---|---|
| Cell order | `n_cells = prod(resolution)`. Flat order is `geo_model.grid.regular_grid.values`, which is C order over `resolution = (nx, ny, nz)`, x slowest and z fastest. `solutions.raw_arrays.lith_block` and `fault_block` use the same order. Get a 3-D view with `values.reshape(resolution)`. |
| Per-cell arrays | 1-D `(n_cells,)`. NaN (float) or False (bool) outside populated cells. Ensembles are `(n_real, n_cells)`. |
| `PropertyField` arrays | Keep their existing `resolution` shape. `BlockModel` stores them flattened. |
| Units | Lengths and coordinates in m, volume in m3, density in t/m3, mass in t. Grades always carry a unit string (`%`, `g/t`, `ppm`). |
| Domains | `DomainKey = (lith_id, fault_block_id)` and `DomainGroup = tuple[DomainKey, ...]`, as in `domains.py`. |
| Evidence | Every `*Report` and `*Result` implements `to_evidence() -> list[EvidenceItem]` (C9). |
| Randomness | Every stochastic function takes an explicit `seed` and records it. |
| Metric callables | A `metric` argument maps lag vectors `(n, 3)` to isometrised lags `(n, 3)`. GSTools `isometrize` takes and returns `(dim, n)` (and silently accepts `(n, 3)` with a different meaning), so wrap it as `lambda lags: model.isometrize(np.asarray(lags).T).T`. |

## Wave 1 cross-package rule

Wave 1 packages run in parallel, so no package may depend on another package's
unfinished code.

- **Call only what Wave 0 implemented.** At runtime, production code and tests may call
  only code that already works on the Wave 0 tip: dataclass constructors,
  `contracts.py`, `scatter_active_nodes`/`gather_active_nodes`,
  `BlockModel.domain_volume_fraction`, `BlockModel.reshape`, `tonnage.cell_tonnes`,
  the existing `property_estimation` and `gaussian_fields` APIs, and the C12 builders.
  Never call a `NotImplementedError` stub of another package.
- **Build inputs by direct construction.** Tests and production code that need a
  `BlockModel` construct the dataclass directly from `regular_grid.values`,
  `raw_arrays.lith_block`/`fault_block` and 0/1 `volume_fraction` indicators (C3).
  In particular E1's `SyntheticTruth` does this, not `BlockModel.from_geo_model`; the
  integrator may switch it to `from_geo_model` after Wave 1. The same holds for
  `DrillholeSamples` and `PropertyRealizations`.
- **C1 fields before A1 lands.** A2 (`max_per_hole`) and A4 (`cross_validate(by='hole')`,
  declustering) read `getattr(samples, 'hole_id', None)` (likewise `length` and
  `weights`) and raise `ValueError` with a clear message when the field is needed and is
  `None`. Their tests set the attribute after construction
  (`samples = ConditioningData(x, y, z, v); samples.hole_id = ...`), because the keyword
  does not exist until A1 lands. Until then `for_domain()` drops these attributes, so
  set them on the per-domain subset, or mask them yourself with the same domain mask.
- **Report evidence IDs** come from `contracts.REPORT_ITEM_IDS` (see "Report -> item
  ID"). Do not hardcode other IDs.

## Contracts

### C1. `ConditioningData` extension (owner A1, file `property_estimation/conditioning_data.py`)

```python
ConditioningData(x, y, z, values, *, hole_id=None, length=None, weights=None, name=None)
```

- The new arguments are keyword-only and default to `None`. Each is stored as an
  `np.ndarray` of shape `(n,)`, or `None` for an absent array (`name` is a `str` or
  `None`). Existing positional calls keep working.
- `for_domain()` propagates `hole_id`, `length` and `weights` with the same mask, and
  keeps `name`.
- `assign_domains(geo_model, lith_array, fault_array, *, method='nearest_cell')` takes
  `method` as `'nearest_cell'` (the current behaviour) or `'exact'` (the domain is
  evaluated at the sample location). The method is recorded in `self.domain_method`.
- `weights` are declustering weights, not kriging weights. `None` means equal weights.
- Until A1 lands, other packages read these fields with `getattr` (see "Wave 1
  cross-package rule").

### C2. `PropertyField` appended fields (done in Wave 0, `property_estimation/kriging.py`)

```python
@dataclass
class PropertyField:
    values: np.ndarray
    variance: np.ndarray
    domain_keys: List[DomainKey]
    diagnostics: Optional[dict] = None   # C6 key -> array shaped like values, or a scalar (metadata keys)
    name: Optional[str] = None           # variable name, e.g. "cu_pct"
```

`gaussian_fields/results.py` builds it positionally with three arguments, and that still
works.

### C3. `BlockModel` (owner A4, `property_estimation/block_model.py`)

The stub signature is the contract. Key points:

- **Fields.** `extent`, `resolution`, `cell_centers (n_cells, 3)` (equal to
  `regular_grid.values`), `cell_volume` (m3), `lith`, `fault`,
  `volume_fraction: dict[DomainKey, (n_cells,)]`, `fields: dict[str, (n_cells,)]`,
  `density` (t/m3 or `None`), `density_basis` (`'dry'`/`'wet'`), `masks`, `metadata`.
- **Construction.** Use `BlockModel.from_geo_model(geo_model, *, supersample=1)`.
  With `supersample=1`, `volume_fraction` is the 0/1 stair-step indicator. With
  `s > 1`, it is the fraction of `s**3` sub-points per cell. Fractions over all keys
  sum to 1 per cell, and to 0 above topography.
- **Density.** Set it with `set_density(density, *, basis)`. There is no default
  density and no default basis.
- **Per-cell tonnes (frozen, implemented in Wave 0).**
  `tonnage.cell_tonnes(block_model, *, domain=None, density=None)` returns
  `cell_volume * block_model.domain_volume_fraction(domain) * density` in t.
  - `domain=None` sums every key of `volume_fraction` (all modelled material, 0 above
    topography). A key or group sums only its keys; a key missing from
    `volume_fraction` contributes 0.
  - The `density` argument (scalar or `(n_cells,)`, t/m3) overrides
    `block_model.density`. If both are `None`, `ValueError` is raised: there is no
    default density.
  - Cells with zero fraction get 0 t even where density is NaN. Cells with a positive
    fraction and NaN density get NaN, so missing density is never hidden.
  - Every module that needs tonnes (A4 `tonnage_grade`/`grade_tonnage_curve`, B2
    `proportion_tonnes`, C5 statement) calls `cell_tonnes`. B2's
    `assess_extrapolation` takes the same keyword-only `density=None` and raises
    `ValueError` without a density.
- **Active embedding nodes.** A geological-coordinate embedding
  (`LandmarkGeologicalEmbedding`, one per unit) indexes *active nodes*. Active node `i`
  is flat cell `embedding.node_indices[i]`, with
  `node_indices == np.flatnonzero(metric.active_mask)` sorted ascending. Use the
  implemented helpers `scatter_active_nodes(values, node_indices, n_cells, fill=nan)`
  and `gather_active_nodes(full, node_indices)` in `block_model.py`.
- **Indices are per embedding.** Active-node indices are *not* full-grid indices.
  Each unit's embedding has its own index space.
- **Tetrahedral embeddings** (1-D `grid_shape`) are out of scope for `BlockModel`.

### C4. `PropertyRealizations` (owner A3, `property_estimation/realizations.py`)

```python
PropertyRealizations(values, domain_keys, seeds, transform=None, metadata={}, name=None)
```

- `values` is `(n_real, n_cells)` float in property units, already back-transformed
  from normal scores. NaN outside populated domains.
- `seeds` is `(n_real,)`. A `ConditionalGaussianField` draw `r` from base seed `s` is
  keyed `(s, component, r)`. Store `seeds[r] = s`, with the realization index in
  `metadata`.
- `PropertyRealizations.from_conditional_gaussian(realizations, *, n_cells, transform=None, name=None)`
  scatters with C3.
- **Several units.** Embeddings are per unit, so each unit gives its own
  `PropertyRealizations`. Merge them with
  `PropertyRealizations.combine(parts, *, name=None)`:
  - every part has the same `n_realizations` and `n_cells`, and the parts' populated
    (non-NaN) cells are disjoint (`ValueError` otherwise);
  - realization `r` of the result is realization `r` of every part;
  - `domain_keys` is the union; `seeds` is the first part's, and
    `metadata['part_seeds']` lists `{'domain_keys': [...], 'seeds': [...]}` per part.
  - Draw each unit with its own base seed (for example from
    `np.random.SeedSequence(master).spawn(n_units)`), so units never share a random
    stream.

### C5. `DomainEnsemble` (owner B3; protocol `contracts.DomainEnsembleLike`)

- **Data.** `lith` is int `(n_real, n_cells)`, and `fault` has the same shape or is
  `None`.
- **Methods.** `probability(group) -> (n_cells,)` and
  `entropy() -> (n_cells,)` (natural log).
- **Producers.** gempy_probability is one optional producer through
  `require_gempy_probability()`. It pins `gempy~=2025.1.0`, and in `~/.venv/2025` it
  currently fails to import with an arviz/matplotlib `AttributeError`, which the helper
  turns into an `ImportError`.
- **Sample domains.** How sample domains are treated per realization is an explicit,
  recorded option: `sample_domains='reassign'` or `'logged'`.

### C6. Diagnostics key names (`contracts.DiagnosticsKeys`)

Per-cell keys map to arrays shaped like the field and are listed in
`PER_CELL_DIAGNOSTICS`:

| Key | Meaning |
|---|---|
| `kriging_variance` | Point estimation variance |
| `block_variance` | Posterior variance of the block or panel average |
| `slope_of_regression` | `cov(Z, Z*) / var(Z*)`; NaN under simple kriging (see below) |
| `kriging_efficiency` | `(prior variance - estimation variance) / prior variance`, on the same support (see below) |
| `sum_of_weights` | Sum of the kriging weights |
| `negative_weight_fraction` | Sum of the absolute negative weights over the sum of the absolute weights |
| `n_samples` | Samples the estimate uses: those in the search neighbourhood or, without a neighbourhood, every sample in the same geological component. No weight threshold. |
| `n_holes` | Distinct holes among the `n_samples` samples (needs `hole_id`, else NaN) |
| `dist_nearest`, `dist_nth_hole` | Distance in m to the nearest sample, and to the n-th nearest distinct hole |
| `local_spacing` | Local drill spacing in m |
| `sim_cv_panel` | Coefficient of variation of panel averages over realizations |
| `domain_probability`, `domain_entropy` | From a domain ensemble |

Metadata keys are scalars, listed in `METADATA_DIAGNOSTICS`: `estimation_method`,
`support` (`'point'`/`'block'`), `n_features` (2F), and `nth_hole`.

Extra keys must start with `x_`. `validate_diagnostics(d, shape, allow_extra=)` checks a
diagnostics dict.

#### Slope of regression and kriging efficiency (frozen)

Notation, for a block `B` of active nodes (a single node for point support):

- `C` is the covariance of the stationary field: the 2F-feature covariance
  `phi phi^T`, **excluding** the constant unknown-mean feature. `N = diag(noise)`.
  In this block `C_oo = phi_o phi_o^T` is noise-free (unlike the A2 section below,
  where `C_oo` includes `diag(noise)`); noise enters only through `N`.
- `lambda` are the estimator's weights to the observations: simple-kriging weights, or
  the unknown-mean (ordinary-kriging) weights when `unknown_mean_variance` is set.
  Observations in other components have weight 0.
- `c_oB = mean_{i in B} C(x_o, x_i) = phi_o phi_B^T`.

Definitions:

- **Prior variance** `s0^2 = mean_{i,j in B} C(x_i, x_j) = |phi_B|^2` (point support:
  `C(x, x)`). It never includes the unknown-mean term.
- **Estimation variance** `sE^2` is the posterior variance on the same support:
  `block_variance` for blocks, `kriging_variance` for points. With
  `unknown_mean_variance` set it includes the mean uncertainty and approximates the
  ordinary-kriging variance (A2 documents the tolerance).
- `slope_of_regression = (lambda . c_oB) / (lambda^T (C_oo + N) lambda)`.
- `kriging_efficiency = (s0^2 - sE^2) / s0^2`. It can be negative under unknown-mean
  weights with poor data. NaN where `s0^2 == 0`.
- **Under simple kriging** (known mean: `unknown_mean_variance=None` on the engine
  path, `gs.krige.Simple` on the GSTools path) the slope is identically 1 for any set
  of observations, global or a restricted neighbourhood, because the weights solve
  `(C_oo + N) lambda = c_oB`. It carries no information, so `slope_of_regression`
  holds **NaN**. `estimation_method` records which estimator ran. Kriging efficiency
  is still computed. Under unknown-mean weights (engine `unknown_mean_variance` set;
  GSTools `Ordinary`, its default, or `Universal`) the slope is computed from the
  formula.
- Wave 2 consumers (indicators, classification) read NaN as "not informative" and
  check `estimation_method`; they never substitute 1.

### C7. Categories and `ClassificationResult` (`contracts.py`)

- **`Category`** has the values MEASURED, INDICATED, INFERRED and UNCLASSIFIED. Per-cell
  arrays store int8 `Category.code`: 1, 2, 3 and 0 respectively. `CATEGORY_ORDER` is the
  reporting order.
- **`ClassificationResult(category, convention_label, rationale, record)`.** The label
  and rationale are required and non-empty. `to_evidence()` emits `T1-4.4(i)`.
- **`assign_categories`** (C2, Wave 2) returns a `ClassificationResult`. Its
  `ClassificationCriteria` (rules, rationale, convention label, smoothing) has no
  defaults.

### C8. RPEEE result (`contracts.RPEEEResult`)

- **Fields.** `mask` is bool `(n_cells,)`. `record` is a JSON-friendly dict holding every
  parameter and its basis. `steps` is an optional dict of name to bool mask, in
  application order, and `mask` equals their AND. `product_id` is an optional int array,
  `-1` for no product.
- **Evidence.** `to_evidence()` emits `T1-4.3`.
- **Shell naming.** The pit-shell step is called a "constraining shell", never a pit
  design.

### C9. `EvidenceItem`, `Report` and `RunRecord`

- **`EvidenceItem(item_id, kind, summary, payload={}, artefacts=())`** is frozen.
  - `item_id` is validated (C11).
  - `kind` is an `EvidenceKind`: `parameter`, `method`, `diagnostic`, `table`,
    `figure`, `software` or `note`.
  - `summary` is a non-empty one-liner in our own words.
  - `payload` is a JSON-friendly mapping. `to_dict()` converts numpy values and NaN.
- **`Report`** is a runtime-checkable protocol with `to_evidence()`.
- **`RunRecord`** (owner B1, `run_record.py`):
  - `RunRecord.add(item_id, kind, payload, artefacts=(), *, summary)`
  - `extend(report_or_items)`
  - `software_versions(packages=None)`, which emits `T1-4.2(iv)` (kind `software`)
  - `by_item`, `to_json` and `to_markdown`

### C10. Resource statement rows (`contracts.StatementRow`)

`StatementRow` is frozen and **unrounded**. Its columns, also in `STATEMENT_COLUMNS`,
are:

- `category`
- `domain`
- `source`: a `MiningSource`, one of `open_pit`, `underground`, `stockpile` or `all`
- `product`
- `volume_m3`
- `tonnes`
- `grades`: variable to tonnage-weighted grade
- `contained`: variable to content
- `units`: a unit for every grade key and for every `<var>_contained` key
- `density_basis`: `dry`/`wet`
- `reference_point`: required

Contained content is computed from unrounded values. Only
`standards/perc_2021/rounding.py` and `profile.py` round, and they do so at presentation
time. `rows_total(rows, variable)` gives the unrounded totals, and categories must sum
to the total.

### C11. Item ID namespace (`contracts.py`)

| Form | Examples | Meaning |
|---|---|---|
| `C<clause>` | `C6.7`, `C6.14`, `CA4-3` | Clause of the standard; `CA4-3` is an appendix clause |
| `T1-<section>[(<roman>)]` | `T1-4.2(ii)`, `T1-1.0`, `T1-A2.4(ii)`, `T1-4.3` | Table 1 item, or a whole section |
| `X-<slug>` | `X-evaluation-metrics` | Tool evidence with no counterpart item |

- **Why the prefixes.** Table 1 Section 6 has items 6.1–6.4, which collide with clauses
  6.1–6.4.
- **Optional roman suffix.** Some Table 1 sections, such as 1.0, have no roman
  sub-items, so the suffix is optional. The suffix is any lower-case roman numeral
  (the coal part of Table 1 reaches `(xxii)`); `()` is invalid.
- **`X-` namespace.** This was added in Wave 0, beyond the plan's C11, for evidence
  with no counterpart item, such as synthetic evaluation metrics. Software versions
  are not `X-`: they map to the Table 1 item on estimation software, `T1-4.2(iv)`.
  Gate 0 should confirm the namespace.
- **Helpers.** `clause_id`, `table1_id`, `extra_id`, `validate_item_id`,
  `is_clause_id` and `is_table1_id`.

### Report -> item ID (frozen; `contracts.REPORT_ITEM_IDS`)

Every report emits evidence under these IDs only. The right-hand column is our own
short paraphrase of the item, not text of the standard. B1 builds `TABLE1_ITEMS` with
every ID below and checks each against the standard; a mismatch is raised at Gate 1,
not changed silently.

| Producer (owner) | Item IDs | Our paraphrase |
|---|---|---|
| `CappingReport`, `CompositingReport` (A1) | `T1-4.2(ii)` | Estimation approach and key choices |
| `TonnageGrade` (A4) | `T1-4.2(ii)`, `T1-3.7(i)` | Estimation approach; density method and basis |
| `GradeTonnageCurve` (A4) | `T1-4.3(i)` | Geological inputs to the extraction test |
| `GlobalMeanCheck`, `CrossValidationResult` (A4) | `T1-4.2(v)` | Checks of the model against samples |
| `RunRecord.software_versions` (B1) | `T1-4.2(iv)` | Software, versions and run parameters |
| `SpacingResult` (B2) | `T1-3.1(vi)` | Whether drill spacing supports continuity |
| `ExtrapolationReport` (B2) | `C6.7`, `T1-4.2(ii)` | Extrapolated share of Inferred; extrapolation distance |
| `DomainEnsemble` (B3) | `T1-4.1(v)` | Other geological interpretations and their impact |
| indicator and panel reports (C1) | `T1-4.4(i)` | Grounds for the confidence categories |
| `ClassificationResult` (C2) | `T1-4.4(i)` | Grounds for the confidence categories |
| `RPEEEResult` (C3/C4) | `T1-4.3` | Extraction-prospects section (C3 may refine) |
| statement (C5) | `T1-4.5(v)`, `T1-4.5(vii)` | Split by source; tonnage reference point |
| multivariate (C7) | `T1-4.2(iii)` | Relations assumed between variables |
| evaluation (E1, E2, F3) | `X-evaluation-metrics` | No counterpart item |

A report that emits two IDs emits one item per ID, in the order listed. A new report,
or a refinement such as RPEEE roman items, is added to `REPORT_ITEM_IDS` at a wave
gate.

### C12. Test fixtures and verify helper (`tests/verify_helper.py`, `tests/conftest.py`)

- **`verify_array(item, name, rtol=1e-5, atol=1e-5)`.** A numerical approval test with
  `np.allclose(..., equal_nan=True)`, modelled on `gempy_engine/tests/verify_helper.py`.
  The first run writes `.received.txt`; inspect it and rename it to `.approved.txt`.
  approvaltests is imported lazily.
- **Builders.** Import these from any test directory:
  - `small_geological_model(geometry, resolution)`: cached; read-only use.
  - `plane_embedding(shape, split_at)`: a tiny two-component voxel embedding.
  - `tiny_drillholes(seed)`: 4 vertical holes with 10 m samples, lognormal grade,
    density and logged domain, as plain arrays.
- **Fixtures** in `conftest.py`: `dipping_model`, `faulted_model`,
  `split_plane_embedding` and `drillhole_table`. They only apply under this `tests/`
  folder. Tests in `property_estimation/tests` import the builders instead.

## Engine extension contract for A2 (`gaussian_fields/conditioning.py`)

`ConditionalGaussianField` already stores, per geological component, a
`_ConditioningBlock`:

- `indices`: the observation indices in input order
- `basis`: `phi_o`, shape `(n_obs_c, 2F)`
- `whitener`: `W = V / sqrt(e)` from the eigendecomposition of
  `C_oo = phi_o phi_o^T + diag(noise)`, so that `W W^T = C_oo^+`
- `projected_basis`: `P = W^T phi_o`
- `mean_coefficients`: `phi_o^T C_oo^+ (y - m)`

Spike 4 demonstrated the following exactly, with an error of about 1e-15 against a dense
numpy oracle on `simulator.finite_covariance` (see `test_weights_and_block_moments_match_dense_simple_kriging`):

- **Point weights.** `lambda(x) = phi(x) @ P^T @ W^T`, which equals `phi(x) phi_o^T C_oo^+`.
  The posterior mean is `m + lambda(x) @ (y - m)` and the point variance is
  `|phi(x)|^2 - |phi(x) P^T|^2`. Weights for observations in another component are
  exactly 0.
- **Block moments.** Average the basis rows over a block's nodes:
  `phi_B = mean_i phi(x_i)`. Then the block mean is `m + phi_B @ mean_coefficients`
  and the block variance is `|phi_B|^2 - |phi_B P^T|^2`. This is exact because the
  model is linear in the features.
- **Blocks that straddle components** (fault blocks). Average per component `c` with
  share `w_c = n_c / n`. The block mean is `m + sum_c w_c phi_Bc @ mean_coeff_c`, and
  the block variance is `sum_c w_c**2 (|phi_Bc|^2 - |phi_Bc P_c^T|^2)`. This holds
  because components are independent a priori and a posteriori. A component without
  observations contributes `|phi_Bc|^2`, the prior.
- **Noise** enters only through `C_oo`. The variance excludes measurement error, as in
  `moments()`.

Frozen public API for A2. It is additive, and the existing methods keep their behaviour.

```python
ConditionalGaussianField.weights(nodes, *, chunk_size=...) -> np.ndarray   # (len(nodes), n_observations), columns in input order
ConditionalGaussianField.block_moments(groups, *, chunk_size=...) -> (mean (n_groups,), variance (n_groups,))
    # groups: sequence of active-node index arrays (may straddle components)
ConditionalGaussianField.kriging_efficiency(groups) -> (n_groups,)      # (prior block var - block var) / prior block var
ConditionalGaussianField.slope_of_regression(groups) -> (n_groups,)
ConditionalGaussianField.diagnostics_for(nodes) -> dict of C6 keys (sum_of_weights, negative_weight_fraction, ...)
# ordinary-kriging behaviour: optional constant feature with large prior variance
#   (unknown mean); then weights sum to 1 to within a documented tolerance.
```

**Frozen switch for ordinary-kriging behaviour:** a keyword-only
`unknown_mean_variance=None` on both `ConditionalGaussianField.__init__` and
`GaussianFieldSimulator.condition` (which forwards it; A2 owns that one method in
`gaussian_fields/spectral.py`). `None` keeps today's simple kriging. A value is the
prior variance, in squared property units, of an added constant feature whose prior
mean is `mean`. The constant feature is **per component** (one independent unknown
mean per geological component), so cross-component weights stay exactly 0 and the
straddling-block formula above still holds. There is no default value; the caller picks it and A2 documents how the
sum-of-weights tolerance depends on it. The value is recorded in the metadata. Slope of
regression and kriging efficiency follow C6 "Slope of regression and kriging
efficiency" (constant feature excluded from `C`). The Wave 0 spike test reads private attributes (`_blocks`, `_basis`,
`_component_ids`). If A2 renames them, A2 updates that test to call the new public
methods, with the agreement of the integrator.

- `nodes` and groups use *active-node* indices of the simulator's embedding (C3).
- The finite-feature basis approximates the target covariance. A2 must quantify the
  error against exact kriging with the target `GaussianCovariance`, and must expose
  `n_features = 2F`.
- Chunk sizes are memory knobs, not thresholds, so they may have numeric defaults.

**`neighborhood.py` extras (A2, GSTools path).** Append the fields `min_samples=None`,
`max_per_hole=None` and `octants=None` to the `Neighborhood` dataclass, after `mode`,
`n` and `radius`, and pass the samples' `hole_id` to `local_neighbor_indices` through a
new keyword-only `hole_id=None` argument. `None` means off, so today's behaviour is
unchanged. `max_per_hole` needs `hole_id` (read with `getattr`, see the cross-package
rule). The
values used are recorded in the estimate's metadata. `n_samples`/`n_holes` (C6) count
the samples the neighbourhood selects.

## Spike findings (Wave 0)

1. **GSTools 1.7 CovModel.** Construct the model as
   `gs.Exponential(dim=3, var=, len_scale=[major, mid, minor], angles=[...], nugget=)`.
   - **Anisotropy.** `len_scale` returns the major range, and `anis` holds the ratios
     `[mid/major, minor/major]`.
   - **Covariance of lag vectors.** `model.cov_spatial(lags)` takes `(dim, n)` lag
     vectors. It equals `model.covariance(norm(model.isometrize(lags)))`.
     `isometrize` rotates the lags and rescales them to the isotropic major range; use
     it as the `metric` for extrapolation and distances.
   - **Nugget.** `covariance` and `cov_spatial` *exclude* the nugget at zero lag, so the
     diagonal is `var`. `cov_nugget(0)` gives the sill, `var + nugget`. Add the nugget
     to the data-data diagonal yourself.
   - **Axes.** The rows of `main_axes()` are the rotated principal axes.
   - **There is no `vec_covariance`** in 1.7.
2. **Grid order.** `regular_grid.values` is C order over `(nx, ny, nz)`, with x slowest
   and z fastest. Cell centres are `extent_min + d * (i + 0.5)`.
   `raw_arrays.lith_block` is flat in the same order, so
   `lith_block.reshape(resolution)` is the matching 3-D view. For
   `make_geological_model` the dense grid is the regular grid (`grid.dense_grid is
   grid.regular_grid`). lith ids decrease upwards, with basement having the largest id.
3. **Active-node mapping.** Here is how `ConditionalGaussianField` relates active
   embedding nodes to full-grid cells.
   - **Building the embedding.** `GeologicalMetricField.from_gempy(model, unit)` builds
     `active_mask` from the unit, the optional fault block and the topography mask.
     `AnisotropicGraph.from_metric` sets `node_indices = flatnonzero(active_mask)`.
     `LandmarkGeologicalEmbedding` copies them, with `grid_shape` equal to the dense
     grid resolution and `metric.positions == regular_grid.values`.
   - **Components.** Connected components follow fault blocks. On the faulted model,
     the unit `lower` gives 2 components, `domain_keys` `[(3, 0), (3, 1)]`.
   - **Conditioning.** `ConditionalGaussianField` and `GaussianFieldSimulator` work
     entirely in active-node index space: observations are active-node indices or
     `GeologicalPoints`. `GaussianMoments.to_grids()` and
     `GaussianRealizations.to_grid()` scatter back with
     `full[embedding.node_indices] = values`.
4. **Weights and block moments.** These are verified as described in the A2 section
   above, including noisy observations and a block that straddles components. The test
   uses private attributes (`_blocks`, `_basis`, `_component_ids`); A2's public methods
   replace that usage.

## Environment notes

- **Baseline suite.** Run
  `~/.venv/2025/bin/python -m pytest gempy_plugins -q -p no:cacheprovider --ignore=gempy_plugins/archive`.
  It gives 154 passed and 4 skipped. Without `--ignore`, collection stops at
  `archive/map2gempy/tests/test_map2loop.py` (`ModuleNotFoundError: gempy.core.grid_modules`).
- **gempy_probability** fails to import in `~/.venv/2025` (arviz 1.x expects a
  different matplotlib). B3 must keep it optional and test the adapter with plain
  arrays.

## Ownership (Wave 1)

| Package | Files |
|---|---|
| A1 | `property_estimation/{drillholes,compositing,capping,conditioning_data}.py` |
| A2 | `property_estimation/gaussian_fields/conditioning.py`, `property_estimation/neighborhood.py`, and only the `condition` method of `property_estimation/gaussian_fields/spectral.py` |
| A3 | `property_estimation/{transforms,realizations}.py` |
| A4 | `property_estimation/{block_model,tonnage,declustering,validation}.py` |
| B1 | `run_record.py`, `standards/perc_2021/{__init__,table1_items,rounding,wording}.py` |
| B2 | `extrapolation.py`, `spacing.py` |
| B3 | `geological_uncertainty.py` |
| E1 | `evaluation/{synthetic_truth,drilling}.py` |

Each package also owns `tests/test_<module>.py`, under `property_estimation/tests/` or
`wip/resource_reporting/tests/`. Shared files (`__init__.py` exports, README tables,
`contracts.py`, `conftest.py`, `verify_helper.py`) change only at integration.
