# resource_reporting: design and frozen contracts (Wave 0, amended at Gates 1, 2 and 3)

Status: **alpha** (promoted out of `wip/` at G1; the API may still change between
releases). This page freezes the shared contracts C1–C12 so the
Wave 1 packages can be built in parallel. If a Wave 1 package needs to change a
contract, flag it at the wave gate. Do not change it silently. Amendments and
additions approved at Gate 1 (Wave 1 integration) are marked **(Gate 1)**; they are
binding for Wave 2. Those approved at Gate 2 (Wave 2 integration) are marked
**(Gate 2)** and are binding for Wave 3. Those made at Gate 3 (Wave 3 integration)
are marked **(Gate 3)** and are binding for Wave 4.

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
  stubs, and F5 extends it. `test_threshold_signatures_have_no_numeric_defaults` bans *any*
  int or float default in the threshold-bearing modules (`contracts`, `extrapolation`,
  `spacing`, and **(Gate 2)** `classification` and every `rpeee` module including
  `rpeee.pit_shell`). Memory or formatting knobs
  elsewhere, such as chunk sizes or JSON indent, may keep numeric defaults.
  **(Gate 3)** So may numerical-health knobs outside those modules, such as
  `rank_tolerance`, `basis_warning_ratio` or the block model's on-surface centre
  tolerance: they decide solver tolerances or whether a warning fires, never a
  result the CP reports. Each states that in its docstring.
- **No text of the standard.** Do not commit the standard's text or quote it in code or
  docs. Table 1 items get namespaced IDs plus a paraphrase of at most 8 words in our own
  words.
- **Imports.** `import gempy_plugins.resource_reporting` and every stub module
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
unfinished code. **(Gate 1)** Wave 1 is integrated, so every Wave 1 API is now
implemented and may be called; the bullets below are kept as the history of how
Wave 1 was built. Wave 2 follows the same rule for its own parallel packages.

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
  `DrillholeSamples` and `PropertyRealizations`. **(Gate 1)** E1 keeps the direct
  construction; `tests/test_integration_wave1.py` checks that it equals
  `from_geo_model` (lith, fault, cell centres, cell volume, volume-fraction keys and
  arrays).
- **C1 fields before A1 lands.** A2 (`max_per_hole`) and A4 (`cross_validate(by='hole')`,
  declustering) read `getattr(samples, 'hole_id', None)` (likewise `length` and
  `weights`) and raise `ValueError` with a clear message when the field is needed and is
  `None`. Their tests set the attribute after construction
  (`samples = ConditioningData(x, y, z, v); samples.hole_id = ...`), because the keyword
  does not exist until A1 lands. Until then `for_domain()` drops these attributes, so
  set them on the per-domain subset, or mask them yourself with the same domain mask.
  **(Gate 1)** A1 has landed: pass `hole_id=`, `length=` and `weights=` as
  `ConditioningData` keywords; `for_domain()` propagates them.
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
- **Desurvey and survey conventions (Gate 1).** `DrillholeSamples.from_tables`
  desurveys by minimum curvature. Survey azimuth is in degrees clockwise from +y; dip
  is in degrees from horizontal, negative downward (-90 = vertical down). Extra collar
  columns are ignored. Collar and survey are kept in `metadata['collar']` and
  `metadata['survey']`. Datasets with positive-down dip flip the sign before calling
  `from_tables` (a keyword-only `dip_convention` may be added later). E1's
  `evaluation/drilling.py` uses the same convention; its tables round-trip through
  `from_tables(..., domain_column='lith')` (`tests/test_integration_wave1.py`).
  Without `domain_column`, every float-convertible assay column (including `lith`)
  becomes a variable.
- **Compositing (Gate 1).** Runs break at domain changes (with `break_on_domain`) and
  also at gaps between intervals, so a residual is merged only within its run (same
  hole, same domain, no gap). Give unsampled stretches as rows with NaN values to keep
  a run continuous. Per-composite sampled length and weight per variable are in
  `composites.metadata['sampled_length']` and `['sampled_weight']`. A composite's
  `length` (`to - from_`) includes any unsampled stretch inside it, so
  `to_conditioning_data(...).length` can overstate the support of a partly sampled
  composite; metal is conserved through `sampled_weight`.
- **`assign_domains(method='exact')` (Gate 1).** It reads engine output
  (`solutions.octrees_output[0].outputs[-1]`, the custom-grid slice), because
  `raw_arrays` exposes lith ids but not fault ids at custom points. Switch when gempy
  exposes fault ids at custom points. It deep-copies the model and **switches gempy's
  global backend to numpy**; see the ordering note under C3.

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

**`run_kriging` diagnostics (Gate 1).** `run_kriging` passes the samples' `hole_id` to
`local_neighbor_indices` (so `max_per_hole` works), leaves a query with an empty
neighbourhood NaN instead of sending it to GSTools, and fills `diagnostics` with the
C6 per-cell counts `n_samples` and `n_holes` (with `mode='all'`, every sample of the
domain group; NaN outside populated cells; `n_holes` NaN without `hole_id`) and
`x_neighborhood`, a dict from the group label `'lith,fault;lith,fault'` to
`Neighborhood.to_record()`. The empty-neighbourhood rule also applies to a plain
`'range'` search that finds nothing.

### C3. `BlockModel` (owner A4, `property_estimation/block_model.py`)

The stub signature is the contract. Key points:

- **Fields.** `extent`, `resolution`, `cell_centers (n_cells, 3)` (equal to
  `regular_grid.values`), `cell_volume` (m3), `lith`, `fault`,
  `volume_fraction: dict[DomainKey, (n_cells,)]`, `fields: dict[str, (n_cells,)]`,
  `density` (t/m3 or `None`), `density_basis` (`'dry'`/`'wet'`), `masks`, `metadata`,
  and **(Gate 1)** `domain_density` (DomainKey -> t/m3 when density was set from a
  per-domain mapping, else `None`).
- **Masks (Gate 1).** `masks['above_topography']`: bool `(n_cells,)`, True above
  topography (same polarity as `regular_grid.mask_topo`); every `volume_fraction` is 0
  there. No other mask key is frozen.
- **Units (Gate 1).** `add_field(name, values, *, unit=None)` and
  `add_property_field(field_, name=None, *, unit=None)` write
  `metadata['units'][name]`; tonnage reads grade units from there.
- **Engine diagnostics (Gate 1).** `ConditionalGaussianField.diagnostics_for` returns
  arrays over *active nodes*. `add_property_field` accepts only arrays with `n_cells`
  values, so scatter them first with `scatter_active_nodes(values,
  embedding.node_indices, n_cells)`. Per-cell diagnostics become fields
  `'<name>:<key>'`; scalar ones go to `metadata['field_metadata'][name]`.
- **Exact domains and supersampling order (Gate 1).**
  `ConditioningData.assign_domains(method='exact')` switches gempy's global backend to
  numpy, and `BlockModel.from_geo_model(supersample > 1)` refuses when the backend
  changed since `compute_model`. For a model computed on torch, call
  `BlockModel.from_geo_model` **before** `assign_domains(method='exact')`.
  `make_geological_model` already computes with numpy.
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
  - **Amendment (Gate 1, A4 fix-up).** When density was set from a per-domain mapping
    (`BlockModel.domain_density` is not `None`) and `density=` is not passed,
    `cell_tonnes(domain=...)` returns `cell_volume * sum over the requested keys of
    f_k * rho_k`. A cell gets NaN where a requested key has a positive fraction and no
    (or NaN) density. `domain=None` gives the same result as the blended
    `block_model.density`, and an explicit `density=` still overrides. Set density
    through `set_density`: assigning `block_model.density` directly does not clear
    `domain_density`. Without the amendment, per-domain tonnes in supersampled contact
    cells were biased by a few percent.
  - Every module that needs tonnes (A4 `tonnage_grade`/`grade_tonnage_curve`, B2
    `proportion_tonnes`, C5 statement) calls `cell_tonnes`. B2's
    `assess_extrapolation` takes the same keyword-only `density=None` and raises
    `ValueError` without a density. **(Gate 1)** It also takes a keyword-only
    `domain=None`, passed to `cell_tonnes` and to the volume fraction, and records
    `metadata['max_distance_extrapolated_m']` (largest nearest-sample distance over the
    extrapolated cells only) in the C6.7 payload.
- **Tonnage (Gate 1).** `tonnage_grade(block_model, mask, grade, *, domain=None,
  density=None, density_basis=None)`: `density_basis` is required when `density=` is
  passed and the block model has no basis; without `density=`, a basis that differs
  from the block model's raises `ValueError`. `grade_tonnage_curve` with realizations
  records `support='point (cell centre)'` (no change of support), which overstates
  selectivity compared with block-support units.
- **Cut-off convention (Gate 1, frozen).** A cell is above a cut-off when
  `grade >= cut-off` (`grade_tonnage_curve` records `cutoff_rule='grade >= cutoff'`).
  `PropertyRealizations.probability_above(threshold, *, inclusive=False)` keeps its
  strict default, so **Wave 2 always passes `inclusive=True`** when the threshold is a
  cut-off. **(Gate 2) Exception:** `rpeee.probability_passing` passes
  `inclusive=False` for the `'>'` operator and for the complement of `'<='`
  (`P(g <= c) = 1 - P(g > c)`); both are the correct strictness for those operators
  (checked numerically). With default clamped tails (C4) realizations pile up exactly at the data
  minimum and maximum, so the two conventions differ there.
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
  - `metadata['part_seeds']` entries may also carry `realization_index` (Gate 1).
  - Draw each unit with its own base seed (for example
    `property_estimation.realizations.spawn_unit_seeds(master, n_units)`, which turns
    `SeedSequence(master).spawn(n_units)` into the integer seeds that `simulate(seed=)`
    requires; record `master`), so units never share a random stream.
- **Additions (Gate 1).** `PropertyRealizations.variance(*, ddof=1)`,
  `PropertyRealizations.probability_above(threshold, *, inclusive=False)` (threshold
  required; see the cut-off convention in C3), `NormalScoreTransform.from_dict` (the
  inverse of `to_dict`) and `spawn_unit_seeds`.
- **Normal-score tails (Gate 1).** By default `NormalScoreTransform` tails clamp to the
  data range (`metadata['tails_source'] == 'data'`): `back` never goes beyond the
  observed minimum and maximum, and `forward` raises `ValueError` for values outside
  them (for example a held-out sample in cross-validation). Wave 2 passes explicit
  `tails=(lower, upper)` wherever values beyond the data are needed (panel or
  indicator work); the bounds are the user's choice, with no built-in value.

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
- **Perturbed runner (Gate 1).** `run_perturbed_ensemble(geo_model, perturb_fn,
  n_realizations, *, seed, sample_domains, fixed_surface_points=None,
  engine_config=None)`. Realization r uses `SeedSequence(seed, spawn_key=(r,))`.
  `fixed_surface_points` (rows of `surface_points_copy`) are restored after
  `perturb_fn`, so logged contacts stay fixed. `engine_config=None` means
  numpy/float64/CPU, and **switches gempy's global backend to numpy**.
  `sample_domains` is recorded in `metadata`; consumers use `lith_at` for
  `'reassign'` and report `logged_mismatch` for `'logged'`. `'logged'` without
  `fixed_surface_points` emits a `UserWarning` (not an error: fixed contacts cannot
  guarantee zero mismatches at cell resolution). `DomainEnsemble.entropy(*, by='lith')`
  takes a keyword-only option; the default is the contract's lith-frequency entropy.
- **gempy_probability (Gate 1).** `from_gempy_probability` is plain numpy and works
  without the package; only `cross_check_with_gempy_probability` imports it.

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

**Frozen estimation-method strings (Gate 1).** The engine path records
`finite_feature_simple_kriging` (known mean, `unknown_mean_variance=None`) or
`finite_feature_unknown_mean_kriging` (`unknown_mean_variance` set). Wave 2 consumers
branch on them for the slope=NaN rule. GSTools-path strings are not frozen yet.

**`local_spacing` scale (Gate 1).** B2's `local_spacing` is the mean distance from a
cell centre to its `n_holes` nearest holes. On a square hole grid of spacing `s` with
`n_holes=4` it is about `0.7 s` to `0.75 s`, so it is not on the same scale as
`nominal_spacing`; rules that compare the two must account for that.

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
  `ClassificationCriteria` has no defaults.
- **(Gate 2) `ClassificationCriteria`** has five required fields: `rules`,
  `rationale`, `convention_label`, `smoothing` and `fallback`. `fallback` may be any
  `Category`, UNCLASSIFIED included. Rules are evaluated Measured, then Indicated, then
  Inferred, whatever the dict order; a NaN value never satisfies a rule.
- **(Gate 2) No-data rule.** Cells where every indicator the rules use is NaN stay
  UNCLASSIFIED whatever the fallback, and so do above-topography cells when
  `block_model` is passed. `block_model` stays optional (C1 already writes NaN outside
  populated cells), but examples and Wave 3 code always pass it. Code 0 therefore holds
  no-data and above-topography cells as well as unclassified material; the statement
  (C10) and figures never report it as a category.
- **(Gate 2) Convention label.** `convention_label=None` in the criteria maps to the
  label `'CP-defined'` (`classification.CP_DEFINED_LABEL`); `ClassificationResult`
  stays strict, and `record['convention']['named_convention']` stays `None`.
- **(Gate 2) Smoothing.** The majority filter's rule (more than half of the voting
  neighbours in the same `(lith, fault)` domain) is fixed and recorded, not a
  parameter. The filter and the minimum-volume step stay inside a domain and do not
  wrap at grid edges; overrides are applied last and need a reason.

### C8. RPEEE result (`contracts.RPEEEResult`)

- **Fields.** `mask` is bool `(n_cells,)`. `record` is a JSON-friendly dict holding every
  parameter and its basis. `steps` is an optional dict of name to bool mask, in
  application order, and `mask` equals their AND. `product_id` is an optional int array,
  `-1` for no product.
- **Evidence.** `to_evidence()` emits `T1-4.3`.
- **Shell naming.** The pit-shell step is called a "constraining shell", never a pit
  design.
- **(Gate 2) Product names.** `record['products']` is frozen: a list of product names
  indexed by `product_id`, in the order the specs were passed to
  `apply_quality_specs`; `combine` copies it up whenever `product_id` is carried. The
  statement and `plot_rpeee` read names from it.
- **(Gate 2) `combine` layout.** `record['operation'] == COMBINE_OPERATION`,
  `record['parts'] = [{'steps': [...], 'record': {...}}, ...]`; a repeated step name
  gets a `_2`, `_3` ... suffix and nested combines are flattened. Step names emitted:
  `cutoff`, `quality`, `contiguity`, `topography`, `licence`, `depletion`, `shell`;
  surface, mesh and polygon steps use the name the user passes. Cell membership uses
  the cell centre; surface polarity is `z > surface` (above) and `z <= surface`
  (below); quality bounds and the cut-off (`grade >= cut-off`) are inclusive and NaN
  cells fail; `depletion_mask` requires `z_range`.
- **(Gate 2) Record nesting.** After `combine`, a step's record (for example the shell's
  strip ratio and economic parameters) sits under `record['parts'][i]['record']`.
  Read it from there, or keep the un-combined result.
- **(Gate 2) Constraining shell (C4).** `rpeee.compute_pit_shell(block_model,
  block_value, *, slopes, topography_mask=None, solver='maxflow')` returns an
  `RPEEEResult` with step `'shell'`; `block_value(block_model, grade_variable, params,
  *, density, grade_factor) -> BlockValue`, `EconomicParameters` (all fields required)
  and `nested_shells` are re-exported from `rpeee`. Record paths:
  `record['tonnes']['plant_feed_tonnes' | 'waste_tonnes' | 'total_tonnes' |
  'strip_ratio' | 'plant_feed_definition']`, `record['economic_parameters']` (price,
  costs, revenue factor, basis), `record['precedence']`, `record['solver']`. The record
  holds no wall-clock timing, so it is deterministic for the same inputs.
- **(Gate 2) The shell mask includes waste** inside the shell. A statement built from
  the shell alone would report classified waste, so always `combine` the shell with a
  cut-off step. Build the block model with waste domains included: shell cells with
  zero volume fraction cost nothing to mine.
- **(Gate 2) Evidence.** Every RPEEE step, `BreakevenCutoff` included, emits `T1-4.3`
  for now. **Deferred roman refinement** (needs `REPORT_ITEM_IDS`, `TABLE1_ITEMS` and a
  step-kind -> ID map in `RPEEEResult.to_evidence`; to be done at a later gate, using
  this mapping from the reviewer's reading of the section 4.3 rows):
  - `T1-4.3(i)`: cut-off, quality specs, strip ratio, depletion, contiguity;
  - `T1-4.3(ii)`: constraining-shell slopes;
  - `T1-4.3(iv)`: licence mask only;
  - `T1-4.3(vii)`: prices, costs and recovery (including `BreakevenCutoff`).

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
  - **(Gate 2)** `metadata['run_id']`: a uuid4 hex string set at construction unless
    supplied, restored by `from_json`; figure captions quote it with the title and
    `created_utc`.
  - **(Gate 2)** Evaluation results: extend a `RunRecord` with the `MetricsReport`
    only, never with the individual metric results as well (each also emits an
    `X-evaluation-metrics` item, so evidence would be duplicated).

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

**`build_statement` (C5, Gate 2).**

- `by` must include `'category'` (a row never combines categories). Keywords beyond
  the plan: `domains`, `source_masks`, `product_names`, `contained_units` and
  `density` (override, same basis rule as `tonnage_grade`).
- Only code 1-3 cells inside `rpeee.mask` are reported; code 0 never is. Excluded
  tonnes are in `metadata['excluded_tonnes']`; a NaN there means excluded material
  without density, and `excluded_tonnes['cells_without_density']` counts those cells.
- With `rpeee.product_id` set, rows always split by product, named from
  `rpeee.record['products']` unless `product_names` overrides them (`'product <id>'`
  otherwise); a reported cell with product `-1` raises.
- `CONTAINED_UNITS` reads ppm and ppb as mass ratios: `'%'` -> t (factor 0.01),
  `'g/t'`/`'ppm'` -> g, `'kg/t'` -> kg, `'ppb'` -> mg. Other units need
  `contained_units`.
- NaN grade policy: a reported cell with tonnes and a NaN grade raises. A variable
  estimated in one domain is handled with `domains=` or a second statement.
- **Non-additive variables are refused.** A variable marked `additive=False` in
  `block_model.metadata['derived_variables']`, or listed in
  `block_model.metadata['non_additive_variables']` (both written by
  `multivariate.PropertyFieldSet.to_block_model`), raises `ValueError`: a
  tonnage-weighted mean of per-cell ratios is never reported. Such quantities are
  evaluated per row with `multivariate.aggregate_derived` (recomputed from the
  aggregated components). Routing through `aggregate_derived` inside the statement was
  not done: it needs the field set's functions, which the block model does not hold.
- `diff()` stores its result on `statement.comparison`, so the no-argument
  `to_evidence()` emits `T1-4.5(vi)` with the change table (or a note that none was
  compared).

**`format_statement` (C5 profile, Gate 2).** Figures of Inferred rows, and of any total
that includes Inferred, are qualified ('approximately' unless the CP passes another
qualifier) and rounded to `inferred_sf`; a total including Inferred is shown only with
the individual categories. A grand total is added with two or more categories, or with
several rows of one category when subtotals are off. Contained content is refused
without its tonnes and grades, and a combined or grand total without each of its
categories shown; `to_evidence()` records both refusals as notes under `C6.15` and
`C6.16` (after `C6.19` and `C6.22`).

### C11. Item ID namespace (`contracts.py`)

| Form | Examples | Meaning |
|---|---|---|
| `C<clause>` | `C6.7`, `C6.14`, `CA4-3` | Clause of the standard; `CA4-3` is an appendix clause |
| `T1-<section>[(<roman>)]` | `T1-4.2(ii)`, `T1-1.0`, `T1-A2.4(ii)`, `T1-4.3` | Table 1 item, or a whole section |
| `X-<slug>` | `X-evaluation-metrics` | Tool evidence with no counterpart item |

- **Why the prefixes.** Table 1 Section 6 has items 6.1–6.4, which collide with clauses
  6.1–6.4.
- **Optional roman suffix.** Some IDs refer to a whole Table 1 section, such as
  `T1-4.3` or `T1-1.0`, so the roman suffix is optional (Gate 1 rewording: section 1.0
  does have roman items). The suffix is any lower-case roman numeral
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
| `TonnageGrade` (A4) | `T1-4.2(ii)`, `T1-3.7(i)`, `T1-3.7(iv)` (Gate 1) | Estimation approach; density method; dry/wet basis |
| `GradeTonnageCurve` (A4) | `T1-4.3(i)` | Geological inputs to the extraction test |
| `GlobalMeanCheck`, `CrossValidationResult`, `SwathResult` (Gate 1) (A4) | `T1-4.2(v)` | Checks of the model against samples |
| `RunRecord.software_versions` (B1) | `T1-4.2(iv)` | Software, versions and run parameters |
| `SpacingResult` (B2) | `T1-3.1(vi)` | Whether drill spacing supports continuity |
| `ExtrapolationReport` (B2) | `C6.7`, `T1-4.2(ii)` | Extrapolated share of Inferred; extrapolation distance |
| `DomainEnsemble` (B3) | `T1-4.1(v)` | Other geological interpretations and their impact |
| indicator and panel reports (C1; `PanelIntervals` reuses it, Gate 2) | `T1-4.4(i)` | Grounds for the confidence categories |
| `ClassificationResult` (C2) | `T1-4.4(i)` | Grounds for the confidence categories |
| `RPEEEResult` (C3/C4) | `T1-4.3` | Extraction-prospects section (roman refinement deferred, see C8) |
| statement (C5) | `T1-4.5(v)`, `T1-4.5(vi)` (Gate 1), `T1-4.5(vii)` | Split by source; change since last estimate; tonnage reference point |
| `wording.check_terms` (C5 profile, Gate 1) | `C6.19` | Words to avoid in the statement |
| `rounding` (C5 profile, Gate 1) | `C6.22` | Rounding and qualifying reported figures |
| `profile.format_statement` (C5 profile, Gate 2) | `C6.15`, `C6.16` | Combined categories beside individual figures; contained content with tonnes and grades |
| multivariate (C7) | `T1-4.2(iii)` | Relations assumed between variables |
| evaluation (E1, E2, F3) | `X-evaluation-metrics` | No counterpart item |

A report that emits two IDs emits one item per ID, in the order listed.
**(Gate 2)** The bare `multivariate` key covers three classes, each emitting one item:
`PropertyFieldSet` (kind `method`), `DerivedAggregate` (kind `table`) and
`CorrelationReport` (kind `diagnostic`). `plotting.figure_evidence` emits `kind=figure`
items under the first ID of the report shown; it adds no new IDs. A new report,
or a refinement such as RPEEE roman items, is added to `REPORT_ITEM_IDS` at a wave
gate. `T1-4.1(i)` (geological model) has no producer; record it as a CP note through
`RunRecord.add`. `contracts.jsonable` (Gate 1) is the public form of the JSON
conversion used by `EvidenceItem.to_dict`.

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

**Neighbourhood semantics (Gate 1, as implemented).**

- `octants`: maximum samples per octant. Octants are taken in the model's isometrised
  frame (principal axes); a sample on an axis plane counts in the non-negative octant.
- `min_samples`: a query whose search selects fewer samples (after every cap) gets an
  empty index array, and `run_kriging` leaves it NaN.
- `max_per_hole`: closest-first cap per hole; needs `hole_id` (`ValueError` without).
- The extras raise `ValueError` with `mode='all'`. In `'n_closest'` the caps are
  applied greedily in order of isometrised distance and the `n` closest admissible
  samples are kept; in `'range'` every admissible sample within `radius` is kept.
  Distance ties follow KD-tree order.
- `Neighborhood.to_record()` and `neighborhood.neighborhood_counts()` give the record
  and the C6 counts; `run_kriging` stores both (see C2).

**Unknown-mean caveats (Gate 1).**

- In a component without observations (for example an empty fault block) the
  unknown-mean estimator has weights 0, mean = prior mean, variance = prior + v and
  `kriging_efficiency = -v/prior`, and its draws carry a constant offset with standard
  deviation `sqrt(v)`. A straddling block picks up `w_c**2 (prior + v)` from it.
  Consumers mask such components, or condition only where data exist.
- **Normal-score simulation uses the known-mean path** (`unknown_mean_variance=None`,
  mean 0). An unknown mean pushes the latent variance above 1, and the back-transform
  then piles values up in the tails.
- New public surface: `ConditionalGaussianField.estimation_method` and `n_features`,
  `diagnostics_for(..., chunk_size=)`, metadata keys `unknown_mean_variance`,
  `n_features` and `estimation_method` on conditional results, and per-component
  `'mean_information'` in `posterior.diagnostics` when the switch is set.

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

## Gate 1 notes for Wave 2 and evaluation

- **E2/F3 evaluation.** The truth comes from the same finite-feature simulator family
  as the in-house estimator, with zero nugget. Use a different `basis_seed` and/or
  `n_frequencies` for the estimator than for the truth, and use `assay_noise` when
  drilling; otherwise coverage results are optimistic. With a 40 m range on the 100 m
  model, single-realization statistics fluctuate strongly (empirical grade–density
  correlation 0.70 and 0.83 for a target of 0.6), so average over truth seeds.
- **Fault contacts.** Vertical holes never cross the vertical fault of the faulted
  model, so fault contacts only appear with inclined holes.
- **Sampling support.** E1 drills point-in-cell values (the truth at the cell holding
  the interval midpoint). Add interval averaging only if E2 uses samples longer than a
  cell.
- **C5 rounding.** `round_sig` returns Decimals in exponent form (`1.1E+7`); use
  `format(x, 'f')` or the `format_*` helpers. B1 ships no contained-metal helper:
  computing contained metal from unrounded values (C10) is still C5's job.

## Gate 2 additions (Wave 2 integration)

### C1 indicators and panels

- **`ConfidenceIndicators`** always holds the 11 point-support keys `kriging_variance,
  slope_of_regression, kriging_efficiency, n_samples, n_holes, dist_nearest,
  dist_nth_hole, local_spacing, sim_cv_panel, domain_probability, domain_entropy`, all
  NaN where not computable, with the reason in `metadata['provenance'][key]`. Many are
  all NaN in a given run; consumers use `.available()` or the provenance status.
  `metadata['support']` is always `'point'`.
- **Extras.** Block or cell support goes to `block_variance`,
  `x_panel_kriging_efficiency`, `x_panel_slope_of_regression` and `x_sim_cv_cell`,
  never to the point keys. `sim_cv_panel` is filled only when a panel is given (the
  per-cell value is `x_sim_cv_cell`).
- **`compute_indicators` keywords** beyond the plan: `engine`, `domain`, `nth_hole`
  (the n of `dist_nth_hole`, which is NaN unless given), `spacing=LocalSpacingOptions(
  n_holes, plane, point= | hole_xyz=)`, `metric` and `density`.
- **`n_holes` is NaN on the engine path** (the engine knows no hole ids); hole-count
  rules need an estimate mapping (for example `run_kriging` diagnostics) or
  `dist_nth_hole`.
- **Precedence is per key, engine wins.** A per-cell mix would put two estimators
  under one key and break the single `estimation_method` that the slope=NaN rule
  depends on. The loser is recorded in `provenance[key]['also_supplied_by']`, and
  `provenance[key]['finite_cells_dropped'][source]` counts populated cells where the
  winner is NaN and the loser finite; a `UserWarning` is issued when it is above zero.
  For several units pass a list of engines or one pre-scattered mapping.
- **`target_tonnes` rule** (`PanelScheme`). Candidates are panels roughly equal-sided
  in metres, reblock `clip(round(m * min(d) / d), 1, n)` for `m = 1..max(n)`; the
  winner is the candidate whose median tonnage over panels holding material is closest
  to the target, ties to the smaller panel. Panels are anchored at the grid origin;
  the resolved reblock and median are recorded in `Panels.metadata`.
- **Scale and units.** `local_spacing` is about 0.7-0.75 of a square grid spacing for
  `n_holes=4`. Panel content is in 't x grade unit', not converted. Panel intervals
  carry only the uncertainty in the realizations (fixed variogram and domains).
- **Inputs to E2.** `ConfidenceIndicators` feeds `indicator_error_correlation`
  directly; a raw `PropertyField.diagnostics` dict must first be stripped of its scalar
  keys and dict extras such as `x_neighborhood`. `PanelIntervals.contains` and
  `Panels.groups` serve M1 coverage studies.

### C6 figures

- `plot_extrapolation` **requires `mask`** (keyword-only, no default): the mask given
  to `assess_extrapolation`. This was chosen over storing the mask on
  `ExtrapolationReport` because it changes only a Wave 2 signature and leaves the B2
  report, its evidence payload and its tests untouched. For the clause 6.7 figure pass
  the **Inferred, post-RPEEE mask** to both `assess_extrapolation` and
  `plot_extrapolation`. The caption prints `metadata['max_distance_extrapolated_m']`
  (extrapolated cells) next to `report.max_distance` (whole mask).
- `plot_panel_intervals` reads the level from `panels.level` (as on `PanelIntervals`),
  then `metadata['level']`. `plot_rpeee` names products from `record['products']`.
- `CATEGORY_COLORS` stays in `plotting.py`.

### C7 multivariate

- `PropertyFieldSet.to_block_model` writes `metadata['derived_variables']` and
  `metadata['non_additive_variables']` (sorted, merged), which the statement reads.
- Each variable is estimated independently (no co-kriging). The variance of a derived
  variable is NaN by design, because cross-covariances are not modelled, and
  independent per-variable realizations misstate the uncertainty of derived quantities
  where variables are correlated. The guide and F2 state this.
- `condition_gaussian_set` handles one embedding (one unit) per call; a merge is added
  only if F2 needs several units.

### E2 / F3 notes

- `pool_coverage` also returns a pooled Wilson interval that treats cells as
  independent; F3 reports the **between-replicate interval** as the headline.
- `error_by_category`: grade errors are weighted by true tonnes, and the monotonicity
  check needs explicit `strict` and `absolute`. F3 tests `grade_mae_rel` with
  `strict=False, absolute=False` and records that choice in RESULTS.md.

### Guide items (Wave 3 must state these)

- The majority filter flips a cell on a single voting neighbour (1 of 1 is more than
  half).
- Smoothing and the fallback can assign a category whose rules the cell failed; both
  are recorded in the transitions.
- Panel block keys (`block_variance`, `x_panel_*`) weight active nodes equally, while
  `sim_cv_panel` and `panel_intervals` weight by tonnes (recorded as
  `block_weighting`); they differ slightly in supersampled contact cells or with
  variable density.
- Derived variables have NaN variance, and independent per-variable realizations
  misstate derived uncertainty where variables are correlated.
- The constraining shell includes waste; always combine it with a cut-off.

## Gate 3 additions (Wave 3 integration)

### Library changes (all additive)

- **E1 `_build_truth`.** `model_kwargs` may override `compute_gradients` (default
  still `False`), so `truth.geo_model` can carry scalar gradients; the metallic
  example now uses it instead of rebuilding the model.
- **C5 `format_statement`.** The generated note mentions contained content only
  when `'contained'` is in `columns`. New keyword `value_label='grade'` sets the
  column headers (`'<var> <value_label>'`) and the note wording, e.g. `'quality'`
  for industrial minerals; recorded as `record['value_label']`. Default output is
  unchanged.
- **C3 `BlockModel.from_geo_model(supersample > 1)`.** A cell centre where the field
  evaluator and `lith_block` disagree is accepted when its scalar lies within 1 % of
  the scalar change across the cell of a surface value and its `lith_block` unit is
  met at the cell's face points; `lith_block` stands there. Recorded as
  `metadata['centres_on_surface_from_lith_block']` and
  `metadata['centre_check_tolerance_cells']` (the private constant
  `_SURFACE_TOLERANCE_CELLS`). Any other disagreement still raises, naming the flat
  cell indices. This removes the one refusal of the full evaluation (a/2, truth
  seed 1013).
- **C9 `RunRecord.software_versions`.** The payload adds `imported` (name ->
  `{version, path}` for modules already in `sys.modules`, else `None`; nothing new
  is imported) and `version_mismatch` (names whose imported `__version__` differs
  from installed metadata, local `+...` labels ignored); the summary names them.
  (Resolved at G1: `gempy_plugins.__version__` is now the plugin's installed version,
  so `version_mismatch` no longer applies to `gempy_plugins`.)
- **A2 conditioning.** Each entry of `ConditionalGaussianField.diagnostics` adds
  `observations_per_frequency` (`n / F`), `effective_observations`
  (`trace(P^T P)` with `P = W^T phi_o`; the retained rank for exact data, smaller
  with noise) and `effective_observations_per_frequency`. A `FiniteBasisWarning`
  (`UserWarning`, exported from `gaussian_fields`) fires when the last exceeds
  `basis_warning_ratio` (keyword of `condition` and the constructor, default 0.2,
  `None` disables; recorded in metadata). With the full evaluation configuration it
  fired on an a/4 replicate and stayed silent at 2a, a/2 and clustered (one seed
  each); with exact data at a/2 it fired on 2 of 3 seeds (ratios 0.19 to 0.22), so
  it is a rule of thumb. The matched-basis control arms switch it off because the
  truth lies in that basis.

### Examples, tests and audits

- The worked examples moved to the GemPy docs as a tutorial series
  (`gempy/examples/tutorials/d_resource_estimation`, Wave 4 G3); the docs build runs
  them. Only `examples/tutorial_project.py`, the shared copper project the pages
  start from, stays here, covered by `tests/test_tutorial_project.py` (its full-project
  regression replaces the old example smoke tests). F1 and F2 below name the original
  examples, now removed.
- The "Built with" cells print installed metadata next to the imported module's
  `__version__` and folder, as `software_versions` records them.
- `examples/__init__.py` is a shared file owned by integration; whether the
  examples ship as a package is decided at G1.
- The wording audit has no per-file allowlist; the test strings it flagged were
  reworded. `PROSE_EXEMPTIONS` (DESIGN.md, 80 KB) is accepted until G1.
- Engine `n_samples` (C6) keeps its frozen meaning, every observation of the
  node's component, and the guide says so; a neighbourhood count would be a new key.

### Evaluation and RESULTS.md

- `evaluation/RESULTS.md` was not regenerated at Gate 3. Against the integrated
  tip it is stale in the recorded commit and in M6 (the supersample refusal count
  goes from 1 to 0 and that replicate's supersampled volume enters the mean); a
  regenerated file is expected to list the `FiniteBasisWarning` under Failures and
  warnings (it fired on the a/4 replicate checked). Coverage numbers do not change: the warning never alters
  results. The quick configuration raises no warning.
- The guide quotes the headline coverage range once, as of the recorded run, and
  points to RESULTS.md for the current numbers.

### Deferred (not done at Gate 3)

- Appendix 4 IDs `T1-A4.1(iv)`, `(vi)`, `(viii)` in `TABLE1_ITEMS` (paraphrases
  must be checked against the standard); the guide explains how to record them.
- `rpeee.min_contiguous_volume(by_product=...)`; the industrial example keeps its
  per-product workaround.
- A `UserWarning` in `PropertyRealizations.from_conditional_gaussian` when a
  transform is given with an unknown-mean posterior; the guide states the rule.
- A per-domain sample option for `assess_extrapolation`.
- `run_evaluation.py` reporting heuristics (`_SATURATED_SHARE`, the 0.5 split, the
  half-of-bins rule) stay module constants.

## G1 (Wave 4: promotion)

- **Path.** The package moved from `gempy_plugins/wip/resource_reporting` to
  `gempy_plugins/resource_reporting`; imports are `gempy_plugins.resource_reporting`.
  Maturity is **alpha**, the same as `property_estimation`, which it builds on
  (Requirements boxes, the guide's dependency table, the package docstring).
- **Approved by the user at G1.** The Gate 3 rule that numerical-health knobs outside
  the threshold modules keep numeric defaults (`rank_tolerance`,
  `basis_warning_ratio`, the on-surface centre tolerance), and `basis_warning_ratio`
  staying at 0.2, documented as a rule of thumb.
- **`gempy_plugins.__version__`** is the plugin's own version: installed metadata
  first, then the generated `_version.py`, then `'unknown'`. It no longer echoes
  gempy's version, so C9 `software_versions` records the plugin correctly.
- **Figure captions** join their parts with line breaks, and the space reserved for
  them follows the caption's font size and line count, so a long caption stays below
  the axes and their labels (tested with six steps). `plot_rpeee` shows one line per
  step with at most six short `key=value` settings (booleans included, text values of
  40 characters or fewer with line breaks flattened, one nested level) instead of a
  truncated JSON dump; the full parameters stay in `rpeee.record` and the run record.
- **`evaluation/RESULTS.md`** was not regenerated at G1: only its module paths were
  rewritten by the move. Its recorded imported `gempy_plugins` version is still
  gempy's (the pre-G1 behaviour). Regenerate it after reinstalling the plugin.
- `PROSE_EXEMPTIONS` keeps DESIGN.md at 80 KB: it is the internal design record, not
  user documentation.
- The examples stay in `examples/` for G1. G2 places the tutorials in the gempy repo,
  which becomes their home; whether the plugin keeps copies is decided there.

## Environment notes

- **Baseline suite.** Run
  `~/.venv/2025/bin/python -m pytest gempy_plugins -q -p no:cacheprovider --ignore=gempy_plugins/archive`.
  The Wave 0 tip gave 204 passed, 4 skipped; the stacked Wave 1 tip gave 465 passed,
  5 skipped; after the Wave 1 integration it gives 476 passed, 5 skipped (the
  Wave 2 baseline). The stacked Wave 2 tip gave 756 passed, 5 skipped; after the
  Wave 2 integration it gives **769 passed, 5 skipped** (the Wave 3 baseline). The
  stacked Wave 3 tip gave 845 passed, 1 failed, 5 skipped; after the Wave 3
  integration it gives **855 passed, 5 skipped** (the Wave 4 baseline); after G1 it
  gives **858 passed, 5 skipped**. Without `--ignore`, collection stops at
  `archive/map2gempy/tests/test_map2loop.py` (`ModuleNotFoundError: gempy.core.grid_modules`).
- **Stale editable install.** In `~/.venv/2025` the `gempy_plugins` metadata
  (`2023.2.1.dev9+...`) dates from the last `pip install -e .`, and the tracked
  `_version.py` is older still, so `gempy_plugins.__version__` is out of date there.
  Reinstall (`pip install -e . --no-deps`) before generating evidence that cites it.
- **gempy_probability** fails to import in `~/.venv/2025` (arviz 1.x expects a
  different matplotlib). B3 must keep it optional and test the adapter with plain
  arrays.

## Ownership (Waves 1 to 3)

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
| C1 (Wave 2) | `indicators.py`, `panels.py` |
| C2 (Wave 2) | `classification.py` |
| C3 (Wave 2) | `rpeee/{__init__,cutoff,quality_spec,shapes}.py` |
| C4 (Wave 2) | `rpeee/pit_shell.py` |
| C5 (Wave 2) | `statement.py`, `standards/perc_2021/profile.py` |
| C6 (Wave 2) | `plotting.py` |
| C7 (Wave 2) | `property_estimation/multivariate.py` |
| E2 (Wave 2) | `evaluation/metrics.py` |
| F1 (Wave 3) | `examples/metallic_resource.py` |
| F2 (Wave 3) | `examples/industrial_mineral_quality.py` |
| F3 (Wave 3) | `evaluation/{pipeline,run_evaluation}.py`, `evaluation/configs/*.json`, `evaluation/RESULTS.md` |
| F4 (Wave 3) | `docs/resource_reporting_guide.rst`, `README.rst` |
| F5 (Wave 3) | `tests/test_integration_e2e.py`, `tests/test_audits.py` |
| Integration (Wave 3) | `examples/__init__.py`, `tests/test_examples_smoke.py`, `tests/test_example_industrial_smoke.py`, and the Gate 3 library changes above |

Each package also owns `tests/test_<module>.py`, under `property_estimation/tests/` or
`resource_reporting/tests/`. Shared files (`__init__.py` exports, README tables,
`contracts.py`, `conftest.py`, `verify_helper.py`) change only at integration.
