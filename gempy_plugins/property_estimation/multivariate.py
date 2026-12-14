"""Several property variables on one grid, derived variables and sample correlations (owner: C7).

Wip support for resource reporting (see ``wip/resource_reporting/DESIGN.md``). It is
not a compliance tool: it records how variables were estimated and how derived
quantities were computed, so a Competent Person can judge and disclose it.

* ``PropertyFieldSet`` holds named ``PropertyField`` objects with a unit each, checked
  to share one grid (same array shape).
* ``run_kriging_set`` (GSTools path, through ``kriging.run_kriging``) and
  ``condition_gaussian_set`` (in-house finite-feature engine) estimate **each variable
  independently**. Cross-correlation between variables is **not modelled**: there is
  no co-kriging and no joint simulation, so relations between variables in the
  estimates come only from their shared data locations and geology.
  ``correlation_report(..., field_set=)`` compares sample correlations with the
  correlations left in the estimates.
* ``PropertyFieldSet.derive`` computes a quantity per cell from additive components
  (for example a lime saturation factor from CaO, SiO2, Al2O3 and Fe2O3 grades). The
  caller states whether the result is itself additive (``additive=`` is required).
* ``aggregate_derived`` evaluates derived quantities on tonnage-weighted
  **aggregated components**. A ratio of aggregates is generally not the aggregate of
  per-cell ratios; averaging ratios is never used for the reported value (the
  tonnage-weighted mean of the per-cell values is kept only for comparison).

Evidence goes to ``REPORT_ITEM_IDS['multivariate']`` (``T1-4.2(iii)``: relations
assumed between variables). Imports at module load are core-only.
"""
from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

from gempy_plugins.property_estimation.kriging import PropertyField

if TYPE_CHECKING:
    import gempy as gp
    from gempy_plugins.property_estimation.block_model import BlockModel
    from gempy_plugins.property_estimation.conditioning_data import ConditioningData
    from gempy_plugins.property_estimation.domains import DomainGroup, DomainKey
    from gempy_plugins.property_estimation.kriging import KrigingDomainConfig
    from gempy_plugins.wip.resource_reporting.contracts import EvidenceItem

__all__ = ['PropertyFieldSet', 'DerivedDefinition', 'DerivedAggregate', 'CorrelationReport', 'run_kriging_set',
           'condition_gaussian_set', 'aggregate_derived', 'correlation_report', 'lime_saturation_factor',
           'silica_modulus', 'alumina_modulus', 'NO_CROSS_CORRELATION']

#: Recorded wherever variables were estimated one by one.
NO_CROSS_CORRELATION = ('each variable estimated independently; cross-correlation between variables is not '
                        'modelled (no co-kriging, no joint simulation)')

# Numerical tolerance of the additivity check in ``derive(additive=True)`` (floating point, not a threshold).
_ADDITIVITY_RTOL = 1e-9


# ---------------------------------------------------------------------------
# Common derived quantities (cement raw-material moduli; inputs are oxide grades in %)
# ---------------------------------------------------------------------------

def lime_saturation_factor(cao, sio2, al2o3, fe2o3):
    """Lime saturation factor ``100 CaO / (2.8 SiO2 + 1.18 Al2O3 + 0.65 Fe2O3)`` (oxides in %; result in %)."""
    return 100. * np.asarray(cao, dtype=float) / (2.8 * np.asarray(sio2, dtype=float)
                                                 + 1.18 * np.asarray(al2o3, dtype=float)
                                                 + 0.65 * np.asarray(fe2o3, dtype=float))


def silica_modulus(sio2, al2o3, fe2o3):
    """Silica modulus ``SiO2 / (Al2O3 + Fe2O3)`` (oxides in %; dimensionless)."""
    return np.asarray(sio2, dtype=float) / (np.asarray(al2o3, dtype=float) + np.asarray(fe2o3, dtype=float))


def alumina_modulus(al2o3, fe2o3):
    """Alumina modulus ``Al2O3 / Fe2O3`` (oxides in %; dimensionless)."""
    return np.asarray(al2o3, dtype=float) / np.asarray(fe2o3, dtype=float)


# ---------------------------------------------------------------------------
# Field set
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DerivedDefinition:
    """How a derived variable was computed: ``fn(*inputs)`` per cell."""
    name: str
    inputs: Tuple[str, ...]
    additive: bool
    unit: str
    function: str
    description: Optional[str]
    input_units: Tuple[str, ...]
    n_cells_undefined: int = 0

    def to_record(self) -> dict:
        return dict(name=self.name, inputs=list(self.inputs), input_units=list(self.input_units),
                    additive=self.additive, unit=self.unit, function=self.function, description=self.description,
                    n_cells_undefined=self.n_cells_undefined,
                    aggregation=('tonnage-weighted mean of the cell values' if self.additive else
                                 'recomputed from tonnage-weighted aggregated inputs, never averaged'))


class PropertyFieldSet(Mapping):
    """Read-only mapping ``name -> PropertyField`` with a unit per variable and a common grid.

    Args:
        fields: variable name -> ``PropertyField``. Every field's ``values`` (and
            ``variance``) has the same shape. A field whose ``name`` is ``None`` gets
            the key as name (on a copy); a different ``name`` raises ``ValueError``.
        units: variable name -> unit string (``'%'``, ``'g/t'`` ...), one for every
            field and no others.
        non_additive: base variables that are not mass-additive (for example a ratio
            estimated directly). They cannot be inputs of ``derive`` or be aggregated
            by ``aggregate_derived``.
        metadata: JSON-friendly provenance (``run_kriging_set`` records the
            estimation method and ``NO_CROSS_CORRELATION``).

    Names must be non-empty and contain no ``':'`` (``BlockModel`` stores diagnostics
    as ``'<name>:<key>'``). New variables are added with ``add`` or ``derive``.
    """

    def __init__(self, fields: Mapping[str, PropertyField], *, units: Mapping[str, str],
                 non_additive: Iterable[str] = (), metadata: Optional[dict] = None):
        if not isinstance(fields, Mapping) or len(fields) == 0:
            raise ValueError("fields must be a non-empty mapping of variable name -> PropertyField")
        if not isinstance(units, Mapping):
            raise ValueError("units must be a mapping of variable name -> unit string")
        missing, extra = set(fields) - set(units), set(units) - set(fields)
        if missing or extra:
            raise ValueError(f"units must give one unit per field: missing {sorted(missing)}, "
                             f"unexpected {sorted(map(str, extra))}")
        self._fields: Dict[str, PropertyField] = {}
        self._units: Dict[str, str] = {}
        self._shape: Optional[Tuple[int, ...]] = None
        self._derived: Dict[str, DerivedDefinition] = {}
        self._functions: Dict[str, Callable[..., Any]] = {}
        self.metadata: dict = dict(metadata or {})
        for name, field_ in fields.items():
            self._insert(name, field_, units[name])
        non_additive = tuple(non_additive)
        unknown = set(non_additive) - set(self._fields)
        if unknown:
            raise ValueError(f"non_additive names {sorted(unknown)} are not fields of the set")
        self._non_additive = frozenset(non_additive)

    # -- Mapping protocol ------------------------------------------------------
    def __getitem__(self, name: str) -> PropertyField:
        return self._fields[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._fields)

    def __len__(self) -> int:
        return len(self._fields)

    def __repr__(self) -> str:
        variables = ', '.join(f"{n} [{u}]" for n, u in self._units.items())
        return f"PropertyFieldSet(shape={self._shape}, variables=({variables}))"

    # -- properties --------------------------------------------------------------
    @property
    def shape(self) -> Tuple[int, ...]:
        """Common shape of every field's ``values`` (the grid ``resolution`` for gempy runs)."""
        return self._shape

    @property
    def n_cells(self) -> int:
        return int(np.prod(self._shape))

    @property
    def units(self) -> Dict[str, str]:
        return dict(self._units)

    @property
    def derived(self) -> Dict[str, DerivedDefinition]:
        return dict(self._derived)

    def is_additive(self, name: str) -> bool:
        """True for base variables not listed as ``non_additive`` and for derived ones made with ``additive=True``."""
        if name not in self._fields:
            raise KeyError(f"no variable {name!r}; variables: {list(self._fields)}")
        if name in self._derived:
            return self._derived[name].additive
        return name not in self._non_additive

    def derived_function(self, name: str) -> Callable[..., Any]:
        """The ``fn`` a derived variable was computed with."""
        if name not in self._functions:
            raise KeyError(f"{name!r} is not a derived variable; derived: {list(self._functions)}")
        return self._functions[name]

    def flat(self, name: str) -> np.ndarray:
        """``values`` of ``name`` as a flat ``(n_cells,)`` float array (C order, as ``BlockModel``)."""
        return np.asarray(self[name].values, dtype=float).reshape(-1)

    # -- building ------------------------------------------------------------------
    def _insert(self, name: str, field_: PropertyField, unit: str) -> None:
        if not isinstance(name, str) or not name or ':' in name:
            raise ValueError(f"variable names must be non-empty strings without ':', got {name!r}")
        if name in self._fields:
            raise ValueError(f"variable {name!r} is already in the set")
        if not isinstance(unit, str) or not unit.strip():
            raise ValueError(f"unit of {name!r} must be a non-empty string (grades always carry a unit)")
        if not isinstance(field_, PropertyField):
            raise TypeError(f"{name!r} must be a PropertyField, got {type(field_).__name__}")
        values = np.asarray(field_.values)
        if np.shape(field_.variance) != values.shape:
            raise ValueError(f"{name!r}: variance has shape {np.shape(field_.variance)}, values {values.shape}")
        if self._shape is None:
            self._shape = tuple(values.shape)
        elif tuple(values.shape) != self._shape:
            raise ValueError(f"{name!r} has shape {values.shape}; every field of the set must share the grid "
                             f"shape {self._shape}")
        if field_.name is not None and field_.name != name:
            raise ValueError(f"field stored under {name!r} is named {field_.name!r}")
        if field_.name is None:
            field_ = dataclasses.replace(field_, name=name)
        self._fields[name] = field_
        self._units[name] = unit

    def add(self, name: str, field_: PropertyField, *, unit: str) -> None:
        """Add a base variable (validated like the constructor's fields)."""
        self._insert(name, field_, unit)

    def derive(self, name: str, fn: Callable[..., Any], inputs: Sequence[str], *, additive: bool, unit: str,
               description: Optional[str] = None) -> PropertyField:
        """Compute ``fn(*input_values)`` per cell, add it as variable ``name`` and return it.

        Args:
            name: new variable name.
            fn: vectorised function of the input arrays, in the order of ``inputs``,
                returning an array of the grid shape.
            inputs: names of additive variables of the set (base variables or derived
                ones made with ``additive=True``).
            additive: required. ``True`` only for quantities that may be averaged by
                tonnage (an affine combination of components, such as a sum of oxides);
                it is checked numerically on the cells and a non-affine ``fn`` raises
                ``ValueError``. ``False`` for ratios and moduli: ``aggregate_derived``
                then recomputes them from aggregated inputs.
            unit: unit of the result (for example ``'%'`` or ``'-'`` for dimensionless).
            description: optional formula text for the record.

        A cell where any input is not finite, or where ``fn`` gives a non-finite value
        (for example a zero denominator), is NaN; the count of the latter is recorded.
        ``variance`` is NaN everywhere: without cross-covariances no estimation variance
        of a function of several variables can be given. ``domain_keys`` are the keys
        shared by every input.
        """
        if not isinstance(additive, bool):
            raise TypeError("additive must be True or False (required: state whether the result may be averaged)")
        if not callable(fn):
            raise TypeError("fn must be callable")
        if isinstance(inputs, str):
            inputs = (inputs,)
        inputs = tuple(inputs)
        if not inputs or len(set(inputs)) != len(inputs):
            raise ValueError("inputs must be a non-empty sequence of distinct variable names")
        for input_ in inputs:
            if input_ not in self._fields:
                raise KeyError(f"input {input_!r} is not a variable of the set; variables: {list(self._fields)}")
            if not self.is_additive(input_):
                raise ValueError(f"input {input_!r} is not additive; derive from additive components only")
        arrays = [np.asarray(self[i].values, dtype=float) for i in inputs]
        defined = np.logical_and.reduce([np.isfinite(a) for a in arrays])
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            result = np.asarray(fn(*arrays), dtype=float)
        if result.shape != self._shape:
            raise ValueError(f"fn returned shape {result.shape}; expected the grid shape {self._shape}")
        result = np.where(defined, result, np.nan)
        undefined = defined & ~np.isfinite(result)
        result[undefined] = np.nan
        if additive:
            _check_affine(fn, [a[defined] for a in arrays], name)
        shared = [tuple(k) for k in self[inputs[0]].domain_keys
                  if all(tuple(k) in {tuple(j) for j in self[i].domain_keys} for i in inputs[1:])]
        derived_field = PropertyField(values=result, variance=np.full(self._shape, np.nan), domain_keys=shared,
                                      diagnostics=None, name=name)
        definition = DerivedDefinition(name=name, inputs=inputs, additive=additive, unit=unit,
                                       function=getattr(fn, '__name__', type(fn).__name__), description=description,
                                       input_units=tuple(self._units[i] for i in inputs),
                                       n_cells_undefined=int(undefined.sum()))
        self._insert(name, derived_field, unit)
        self._derived[name] = definition
        self._functions[name] = fn
        return derived_field

    # -- outputs -------------------------------------------------------------------
    def to_block_model(self, block_model: 'BlockModel') -> None:
        """Store every variable in ``block_model`` (``add_property_field`` with its unit).

        Derived definitions go to ``block_model.metadata['derived_variables']`` and the
        base variables declared ``non_additive`` to
        ``block_model.metadata['non_additive_variables']`` (sorted list, merged with any
        names already there), so that consumers such as the resource statement can see
        which fields must not be averaged by tonnage.
        """
        if block_model.n_cells != self.n_cells:
            raise ValueError(f"block model has {block_model.n_cells} cells, the field set {self.n_cells}")
        for name, field_ in self._fields.items():
            block_model.add_property_field(field_, name, unit=self._units[name])
        block_model.metadata.setdefault('derived_variables', {}).update(
            {n: d.to_record() for n, d in self._derived.items()})
        listed = set(block_model.metadata.get('non_additive_variables') or ()) | set(self._non_additive)
        block_model.metadata['non_additive_variables'] = sorted(listed)

    def assumed_relations(self) -> dict:
        """Relations between variables that the estimates assume (for ``T1-4.2(iii)``)."""
        estimation = self.metadata.get('estimation', {})
        return dict(estimation=estimation.get('cross_correlation', 'not recorded'),
                    method=estimation.get('method', 'not recorded'),
                    derived={n: d.to_record() for n, d in self._derived.items()},
                    non_additive=sorted(self._non_additive))

    def to_record(self) -> dict:
        return dict(variables=list(self._fields), units=dict(self._units), shape=list(self._shape),
                    assumed_relations=self.assumed_relations(), metadata=self.metadata)

    def to_evidence(self) -> List['EvidenceItem']:
        """One ``T1-4.2(iii)`` item: estimation independence and derived-variable definitions."""
        from gempy_plugins.wip.resource_reporting.contracts import REPORT_ITEM_IDS, EvidenceItem, EvidenceKind

        relations = self.assumed_relations()
        summary = (f"{len(self) - len(self._derived)} variables estimated ({relations['estimation']}); "
                   f"{len(self._derived)} derived per cell from additive components.")
        return [EvidenceItem(REPORT_ITEM_IDS['multivariate'][0], EvidenceKind.METHOD, summary,
                             dict(variables=list(self._fields), units=dict(self._units), **relations))]


def _check_affine(fn: Callable, columns: List[np.ndarray], name: str) -> None:
    """Raise if ``fn`` is not affine along segments between pairs of defined cells.

    Tonnage-averaging commutes with ``fn`` only for affine functions; the midpoint
    and an unequal convex combination of each cell with the next one are tested.
    """
    n = len(columns[0])
    if n < 2:
        return
    partner = [np.roll(c, 1) for c in columns]
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        f_a = np.asarray(fn(*columns), dtype=float)
        f_b = np.asarray(fn(*partner), dtype=float)
        for weight in (.5, .3):
            mixed = np.asarray(fn(*[weight * a + (1 - weight) * b for a, b in zip(columns, partner)]), dtype=float)
            expected = weight * f_a + (1 - weight) * f_b
            finite = np.abs(np.concatenate([f_a, f_b]))
            finite = finite[np.isfinite(finite)]
            scale = float(finite.max()) if finite.size and finite.max() > 0 else 1.
            if not np.allclose(mixed, expected, rtol=_ADDITIVITY_RTOL, atol=_ADDITIVITY_RTOL * scale,
                               equal_nan=True):
                raise ValueError(f"{name!r}: fn is not affine in its inputs, so its tonnage-weighted average differs "
                                 f"from fn of the averaged inputs; pass additive=False")


# ---------------------------------------------------------------------------
# Estimation of several variables (independently)
# ---------------------------------------------------------------------------

def _check_names(label: str, mapping: Mapping, names: Sequence[str]) -> None:
    if not isinstance(mapping, Mapping):
        raise ValueError(f"{label} must be a mapping keyed by variable name")
    missing, extra = set(names) - set(mapping), set(mapping) - set(names)
    if missing or extra:
        raise ValueError(f"{label} must have exactly one entry per variable: missing {sorted(missing)}, "
                         f"unexpected {sorted(map(str, extra))}")


def _isotopic(xyz: List[np.ndarray]) -> bool:
    first = xyz[0]
    return all(x.shape == first.shape and np.allclose(x, first) for x in xyz[1:])


def run_kriging_set(geo_model: 'gp.data.GeoModel', data: Mapping[str, 'ConditioningData'],
                    domain_configs: Mapping[str, Mapping[Union['DomainKey', 'DomainGroup'], 'KrigingDomainConfig']], *,
                    units: Mapping[str, str], non_additive: Iterable[str] = ()) -> PropertyFieldSet:
    """Krige every variable independently with ``kriging.run_kriging`` and collect the results.

    Args:
        geo_model: computed GemPy model (shared grid).
        data: variable name -> ``ConditioningData`` with domains assigned. A sample set
            whose ``name`` is set must match its key.
        domain_configs: variable name -> its own ``{DomainKey or DomainGroup:
            KrigingDomainConfig}`` dict (each variable has its own variogram), with
            exactly the keys of ``data``.
        units: variable name -> unit string, exactly the keys of ``data``.
        non_additive: variables that are not mass-additive (see ``PropertyFieldSet``).

    Cross-correlation is not modelled (``NO_CROSS_CORRELATION``, recorded in
    ``metadata['estimation']``): there is no co-kriging. The record also holds the
    sample count per variable and whether every variable was sampled at the same
    locations (``isotopic``).
    """
    from gempy_plugins.property_estimation.domains import as_group
    from gempy_plugins.property_estimation.kriging import run_kriging

    if not isinstance(data, Mapping) or len(data) == 0:
        raise ValueError("data must be a non-empty mapping of variable name -> ConditioningData")
    names = list(data)
    _check_names('domain_configs', domain_configs, names)
    _check_names('units', units, names)
    for name in names:
        configs = domain_configs[name]
        if not isinstance(configs, Mapping) or len(configs) == 0 or any(isinstance(k, str) for k in configs):
            raise ValueError(f"domain_configs[{name!r}] must be the variable's own non-empty {{domain key or group: "
                             f"KrigingDomainConfig}} dict")
        samples_name = getattr(data[name], 'name', None)
        if samples_name is not None and samples_name != name:
            raise ValueError(f"data[{name!r}] is named {samples_name!r}")
    fields = {}
    krige_classes = {}
    for name in names:
        field_ = run_kriging(geo_model, data[name], domain_configs[name])
        fields[name] = dataclasses.replace(field_, name=name)
        krige_classes[name] = {
            ';'.join(f"{int(k[0])},{int(k[1])}" for k in as_group(key)):
                getattr(cfg.krige_class, '__name__', None) or 'Ordinary (run_kriging default)'
            for key, cfg in domain_configs[name].items()}
    metadata = dict(estimation=dict(
        method='kriging.run_kriging (GSTools), one variable at a time', cross_correlation=NO_CROSS_CORRELATION,
        n_samples={n: int(len(data[n])) for n in names}, isotopic=_isotopic([np.asarray(data[n].xyz) for n in names]),
        krige_class=krige_classes))
    return PropertyFieldSet(fields, units=units, non_additive=non_additive, metadata=metadata)


def condition_gaussian_set(simulators: Union[Any, Mapping[str, Any]], data: Mapping[str, Tuple[Any, Any]], *,
                           condition_kwargs: Mapping[str, Mapping[str, Any]], units: Mapping[str, str],
                           non_additive: Iterable[str] = ()) -> PropertyFieldSet:
    """In-house engine path: condition every variable independently and keep its posterior moments.

    Args:
        simulators: one ``GaussianFieldSimulator`` per variable (mapping), or a single
            one shared by every variable (same covariance). All must use the same
            embedding grid, which must carry gempy ``domain_keys`` metadata (one
            geological unit per call).
        data: variable name -> ``(observations, values)`` as accepted by
            ``GaussianFieldSimulator.condition`` (active-node indices or
            ``GeologicalPoints``).
        condition_kwargs: variable name -> keyword arguments for ``condition``. Each
            must give ``mean`` (the engine's 0 default is not used silently);
            ``noise_variance`` and ``unknown_mean_variance`` pass through.
        units, non_additive: as for ``run_kriging_set``.

    Each field holds the analytical posterior mean and latent variance
    (``ConditionalGaussianField.moments``) on the embedding grid, with C6 metadata
    diagnostics ``estimation_method``, ``n_features`` and ``support='point'``.
    Cross-correlation is not modelled (``NO_CROSS_CORRELATION``).
    """
    if not isinstance(data, Mapping) or len(data) == 0:
        raise ValueError("data must be a non-empty mapping of variable name -> (observations, values)")
    names = list(data)
    if isinstance(simulators, Mapping):
        _check_names('simulators', simulators, names)
        per_variable = dict(simulators)
    else:
        per_variable = {name: simulators for name in names}
    _check_names('condition_kwargs', condition_kwargs, names)
    _check_names('units', units, names)
    for name in names:
        if 'mean' not in condition_kwargs[name]:
            raise ValueError(f"condition_kwargs[{name!r}] must give 'mean' (the prior mean of {name!r}, in its units)")
        if len(data[name]) != 2:
            raise ValueError(f"data[{name!r}] must be an (observations, values) pair")
    fields, methods = {}, {}
    for name in names:
        observations, values = data[name]
        conditioned = per_variable[name].condition(observations, values, **dict(condition_kwargs[name]))
        field_ = conditioned.moments().to_property_field()
        diagnostics = dict(estimation_method=conditioned.estimation_method, n_features=int(conditioned.n_features),
                           support='point')
        fields[name] = dataclasses.replace(field_, diagnostics=diagnostics, name=name)
        methods[name] = conditioned.estimation_method
    metadata = dict(estimation=dict(
        method='ConditionalGaussianField posterior moments (in-house engine), one variable at a time',
        cross_correlation=NO_CROSS_CORRELATION, estimation_method=methods,
        n_samples={n: int(len(np.atleast_1d(np.asarray(data[n][1], dtype=float)))) for n in names},
        condition_kwargs={n: {k: (v if np.ndim(v) == 0 else np.asarray(v).tolist())
                              for k, v in condition_kwargs[n].items()} for n in names}))
    return PropertyFieldSet(fields, units=units, non_additive=non_additive, metadata=metadata)


# ---------------------------------------------------------------------------
# Aggregation of derived variables
# ---------------------------------------------------------------------------

@dataclass
class DerivedAggregate:
    """Derived quantities of a selection, computed from tonnage-weighted aggregated inputs.

    ``values[name] = fn(*components)`` is the reported value. ``mean_of_cell_values``
    is the tonnage-weighted mean of the per-cell derived values, kept only to show
    the difference (for a ratio it is the wrong aggregate).
    """
    values: Dict[str, float]
    components: Dict[str, float]           # input -> tonnage-weighted mean over the common support
    tonnes: float
    volume: float
    density_basis: str
    units: Dict[str, str]
    mean_of_cell_values: Dict[str, float]
    definitions: Dict[str, dict]
    metadata: dict = field(default_factory=dict)

    def to_evidence(self) -> List['EvidenceItem']:
        """One ``T1-4.2(iii)`` item: derived values from aggregated components, with their definitions."""
        from gempy_plugins.wip.resource_reporting.contracts import REPORT_ITEM_IDS, EvidenceItem, EvidenceKind

        summary = (f"{', '.join(self.values)} computed from tonnage-weighted aggregated components over "
                   f"{self.metadata.get('n_cells', 'the')} cells, not by averaging cell values.")
        return [EvidenceItem(REPORT_ITEM_IDS['multivariate'][0], EvidenceKind.TABLE, summary,
                             dict(values=dict(self.values), components=dict(self.components), tonnes=self.tonnes,
                                  volume_m3=self.volume, density_basis=self.density_basis, units=dict(self.units),
                                  mean_of_cell_values=dict(self.mean_of_cell_values), definitions=self.definitions,
                                  aggregation='derived = fn(tonnage-weighted mean of each input)',
                                  domain=self.metadata.get('domain'),
                                  tonnes_missing_inputs=self.metadata.get('tonnes_missing_inputs')))]


def aggregate_derived(field_set: PropertyFieldSet, block_model: 'BlockModel', mask: np.ndarray,
                      names: Optional[Sequence[str]] = None, *,
                      domain: Optional[Union['DomainKey', 'DomainGroup']] = None,
                      density: Optional[Union[float, np.ndarray]] = None,
                      density_basis: Optional[str] = None) -> DerivedAggregate:
    """Derived quantities of the selected cells from tonnage-weighted aggregated components.

    Args:
        field_set: the set holding the derived variables and their inputs.
        block_model: gives tonnes (``tonnage.tonnage_grade``/``cell_tonnes``; density
            rules as there, no default density). Its fields are not used or changed.
        mask: bool ``(n_cells,)`` selection.
        names: derived variables to evaluate (default: every derived variable).
        domain, density, density_basis: passed to ``tonnage.tonnage_grade``.

    The inputs of all requested variables are aggregated over one common support: the
    selected cells where every input is finite. Tonnes of selected cells with a
    missing input are excluded and recorded in ``metadata['tonnes_missing_inputs']``.
    Each value is ``fn(*aggregated inputs)``; averaging per-cell ratios is never used.
    """
    from gempy_plugins.property_estimation.tonnage import cell_tonnes, tonnage_grade

    if block_model.n_cells != field_set.n_cells:
        raise ValueError(f"block model has {block_model.n_cells} cells, the field set {field_set.n_cells}")
    definitions = field_set.derived
    names = list(definitions) if names is None else ([names] if isinstance(names, str) else list(names))
    if not names:
        raise ValueError("the field set has no derived variables to aggregate")
    for name in names:
        if name not in definitions:
            raise KeyError(f"{name!r} is not a derived variable of the set; derived: {list(definitions)}")
    inputs = list(dict.fromkeys(i for n in names for i in definitions[n].inputs))
    mask = np.asarray(mask)
    if mask.dtype != bool or mask.size != block_model.n_cells:
        raise ValueError(f"mask must be a boolean array with {block_model.n_cells} cells")
    mask = mask.reshape(-1)
    inputs_finite = np.logical_and.reduce([np.isfinite(field_set.flat(i)) for i in inputs])
    support = mask & inputs_finite

    columns = {i: field_set.flat(i) for i in inputs}
    columns.update({n: field_set.flat(n) for n in names})
    units = dict(block_model.metadata.get('units', {}))
    units.update({k: field_set.units[k] for k in columns})
    view = dataclasses.replace(block_model, fields=columns, metadata=dict(block_model.metadata, units=units))
    result = tonnage_grade(view, support, inputs + names, domain=domain, density=density,
                           density_basis=density_basis)
    components = {i: result.grade[i] for i in inputs}
    values = {}
    for name in names:
        definition = definitions[name]
        args = [components[i] for i in definition.inputs]
        values[name] = _call_scalar(field_set, name, args)
    tonnes_all = cell_tonnes(block_model, domain=domain, density=density)
    missing_tonnes = float(np.sum(tonnes_all[mask & ~inputs_finite]))
    metadata = dict(n_cells=int(support.sum()), n_cells_selected=int(mask.sum()), domain=result.metadata['domain'],
                    tonnes_missing_inputs=missing_tonnes, inputs=inputs, weighting='tonnes',
                    mean_of_cell_values_support=('cells of the common support where the per-cell value is '
                                                 'finite (a zero-denominator cell still adds to the components)'),
                    density=result.metadata.get('density'))
    return DerivedAggregate(values=values, components=components, tonnes=result.tonnes, volume=result.volume,
                            density_basis=result.density_basis,
                            units={k: field_set.units[k] for k in inputs + names},
                            mean_of_cell_values={n: result.grade[n] for n in names},
                            definitions={n: definitions[n].to_record() for n in names}, metadata=metadata)


def _call_scalar(field_set: PropertyFieldSet, name: str, args: List[float]) -> float:
    fn = field_set.derived_function(name)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        value = float(np.asarray(fn(*[np.asarray(a, dtype=float) for a in args]), dtype=float).reshape(-1)[0])
    return value if np.isfinite(value) else float('nan')


# ---------------------------------------------------------------------------
# Correlations
# ---------------------------------------------------------------------------

@dataclass
class CorrelationReport:
    """Observed correlations between sample variables and the relations assumed by the estimates.

    ``pearson``/``spearman``/``n_pairs`` are ``(k, k)`` over ``names``, from pairwise
    complete samples. ``estimate_pearson`` (optional) is the Pearson correlation of the
    estimated cell values (cells where both are finite, equal weight per cell).
    """
    names: Tuple[str, ...]
    pearson: np.ndarray
    spearman: np.ndarray
    n_pairs: np.ndarray
    n: Dict[str, int]
    mean: Dict[str, float]
    std: Dict[str, float]
    units: Dict[str, Optional[str]]
    assumed_relations: dict
    estimate_pearson: Optional[np.ndarray] = None
    metadata: dict = field(default_factory=dict)

    def pair(self, a: str, b: str) -> dict:
        i, j = self.names.index(a), self.names.index(b)
        out = dict(pearson=float(self.pearson[i, j]), spearman=float(self.spearman[i, j]),
                   n_pairs=int(self.n_pairs[i, j]))
        if self.estimate_pearson is not None:
            out['estimate_pearson'] = float(self.estimate_pearson[i, j])
        return out

    def pairs(self) -> List[dict]:
        return [dict(a=a, b=b, **self.pair(a, b))
                for k, a in enumerate(self.names) for b in self.names[k + 1:]]

    def to_evidence(self) -> List['EvidenceItem']:
        """One ``T1-4.2(iii)`` item: assumed relations and observed sample correlations."""
        from gempy_plugins.wip.resource_reporting.contracts import REPORT_ITEM_IDS, EvidenceItem, EvidenceKind

        summary = (f"Sample correlations between {len(self.names)} variables, with the relations the estimates "
                   f"assume ({self.assumed_relations.get('estimation', 'not stated')}).")
        return [EvidenceItem(REPORT_ITEM_IDS['multivariate'][0], EvidenceKind.DIAGNOSTIC, summary,
                             dict(names=list(self.names), pairs=self.pairs(), pearson=self.pearson,
                                  spearman=self.spearman, n_pairs=self.n_pairs, n=dict(self.n), mean=dict(self.mean),
                                  std=dict(self.std), units=dict(self.units),
                                  assumed_relations=self.assumed_relations,
                                  estimate_pearson=self.estimate_pearson,
                                  weighting=self.metadata.get('weighting'),
                                  spearman_weighting=self.metadata.get('spearman_weighting')))]


def _weighted_pearson(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    if len(x) < 2 or np.sum(w) <= 0:
        return float('nan')
    w = w / np.sum(w)
    dx, dy = x - np.sum(w * x), y - np.sum(w * y)
    sxx, syy = np.sum(w * dx * dx), np.sum(w * dy * dy)
    if sxx <= 0 or syy <= 0:
        return float('nan')
    return float(np.sum(w * dx * dy) / np.sqrt(sxx * syy))


def correlation_report(samples: Union[Mapping[str, Sequence[float]], Any], names: Optional[Sequence[str]] = None, *,
                       weights: Union[None, str, Sequence[float]] = None,
                       units: Optional[Mapping[str, str]] = None,
                       assumed_relations: Optional[Mapping[str, Any]] = None,
                       field_set: Optional[PropertyFieldSet] = None) -> CorrelationReport:
    """Pairwise correlations of sample variables, recorded with the relations the estimates assume.

    Args:
        samples: variable name -> ``(n,)`` values (all the same length), or an object
            with a ``variables`` mapping such as ``DrillholeSamples``.
        names: variables to include, in order (default: every variable).
        weights: ``None`` (equal weights), ``'length'`` (``samples.length``) or an
            ``(n,)`` array of non-negative weights (for example declustering weights).
        units: optional variable -> unit (taken from ``field_set`` when given).
        assumed_relations: relations the estimates assume, in the CP's words. With
            ``field_set`` they are merged over ``field_set.assumed_relations()``.
        field_set: optional estimates; ``estimate_pearson`` then gives the correlation
            left in the estimated cells for the variables present in the set.

    Pearson is weighted by ``weights`` over the samples where both variables are
    finite (and the weight positive). Spearman is the unweighted Pearson correlation of
    average ranks on the same pairs. NaN when fewer than two pairs or a constant
    variable.
    """
    from scipy.stats import rankdata

    variables = getattr(samples, 'variables', samples)
    if not isinstance(variables, Mapping) or len(variables) == 0:
        raise ValueError("samples must be a non-empty mapping of name -> values, or have a 'variables' mapping")
    names = tuple(variables) if names is None else tuple(names)
    if len(names) < 2 or len(set(names)) != len(names):
        raise ValueError("at least two distinct variables are needed")
    for name in names:
        if name not in variables:
            raise KeyError(f"no variable {name!r}; variables: {list(variables)}")
    columns = {n: np.asarray(variables[n], dtype=float).reshape(-1) for n in names}
    n_samples = {len(c) for c in columns.values()}
    if len(n_samples) != 1:
        raise ValueError("every variable must have the same number of samples")
    n_total = n_samples.pop()
    if isinstance(weights, str):
        if weights != 'length' or getattr(samples, 'length', None) is None:
            raise ValueError("weights='length' needs samples with a 'length' array")
        w, weighting = np.asarray(samples.length, dtype=float).reshape(-1), 'length'
    elif weights is None:
        w, weighting = np.ones(n_total), 'equal'
    else:
        w, weighting = np.asarray(weights, dtype=float).reshape(-1), 'user weights'
    if w.shape != (n_total,) or not np.all(np.isfinite(w)) or np.any(w < 0):
        raise ValueError(f"weights must be {n_total} finite non-negative values")

    k = len(names)
    pearson, spearman = np.full((k, k), np.nan), np.full((k, k), np.nan)
    n_pairs = np.zeros((k, k), dtype=int)
    for a in range(k):
        for b in range(a, k):
            x, y = columns[names[a]], columns[names[b]]
            ok = np.isfinite(x) & np.isfinite(y) & (w > 0)
            n_pairs[a, b] = n_pairs[b, a] = int(ok.sum())
            pearson[a, b] = pearson[b, a] = _weighted_pearson(x[ok], y[ok], w[ok])
            if ok.sum() >= 2:
                spearman[a, b] = spearman[b, a] = _weighted_pearson(rankdata(x[ok]), rankdata(y[ok]),
                                                                    np.ones(int(ok.sum())))
    stats_n, mean, std = {}, {}, {}
    for name in names:
        x = columns[name]
        ok = np.isfinite(x) & (w > 0)
        stats_n[name] = int(ok.sum())
        if ok.any() and np.sum(w[ok]) > 0:
            wn = w[ok] / np.sum(w[ok])
            mean[name] = float(np.sum(wn * x[ok]))
            std[name] = float(np.sqrt(np.sum(wn * (x[ok] - mean[name]) ** 2)))
        else:
            mean[name] = std[name] = float('nan')

    relations: dict = {}
    estimate = None
    unit_map: Dict[str, Optional[str]] = {n: None for n in names}
    if field_set is not None:
        relations.update(field_set.assumed_relations())
        unit_map.update({n: field_set.units[n] for n in names if n in field_set})
        estimate = np.full((k, k), np.nan)
        for a in range(k):
            for b in range(a, k):
                if names[a] in field_set and names[b] in field_set:
                    x, y = field_set.flat(names[a]), field_set.flat(names[b])
                    ok = np.isfinite(x) & np.isfinite(y)
                    estimate[a, b] = estimate[b, a] = _weighted_pearson(x[ok], y[ok], np.ones(int(ok.sum())))
    if units is not None:
        unit_map.update({n: units[n] for n in names if n in units})
    if assumed_relations is not None:
        relations.update(dict(assumed_relations))
    if not relations:
        relations = dict(estimation='not stated')
    metadata = dict(weighting=weighting, spearman_weighting='unweighted average ranks', n_samples=n_total,
                    pairing='pairwise complete', estimate_weighting='equal weight per cell' if estimate is not None
                    else None)
    return CorrelationReport(names=names, pearson=pearson, spearman=spearman, n_pairs=n_pairs, n=stats_n, mean=mean,
                             std=std, units=unit_map, assumed_relations=relations, estimate_pearson=estimate,
                             metadata=metadata)
