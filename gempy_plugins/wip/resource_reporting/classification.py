"""Rule-based proposal of confidence categories from CP criteria (wip; owner: C2).

Not a compliance tool. This module applies criteria that the Competent Person (CP)
writes down: which indicator values put a cell in Measured, Indicated or Inferred,
why (a required written rationale), whether the rules follow a named convention or
are the CP's own, how the result is smoothed and which cells the CP overrides by
hand. It ships no preset, no example convention and no default threshold: every
number comes from the caller and is recorded.

Inputs
------
``indicators`` is any read-only ``Mapping[str, np.ndarray]`` of per-cell ``(n_cells,)``
float arrays keyed by ``contracts.DiagnosticsKeys`` names (or clearly named extras),
for example the ``ConfidenceIndicators`` returned by ``indicators.compute_indicators``
or a plain dict. It is duck-typed (``in``, ``[]`` and iteration over keys); only the
keys named by the rules are read.

Rules and evaluation order
--------------------------
``Rule(indicator, op, value)`` compares one indicator with a CP-supplied value, with
``op`` one of ``'<'``, ``'<='``, ``'>'``, ``'>='`` and ``'=='`` (``'=='`` is exact
float equality, meant for counts). ``ClassificationCriteria.rules`` maps a
``Category`` to a non-empty list of rules that must **all** hold. Categories are
tested from MEASURED to INDICATED to INFERRED, whatever the order of the mapping;
the first category whose rules all hold wins. A category without rules is skipped.
Cells that match no category receive ``ClassificationCriteria.fallback`` (a required
field; ``Category.UNCLASSIFIED`` or a category of the CP's choosing).

NaN handling
------------
A NaN indicator value never satisfies a rule, for every operator (comparisons are
evaluated directly and masked by ``~isnan``; no rule is ever negated). This follows
contract C6: a NaN diagnostic means "not informative" (for instance
``slope_of_regression`` under simple kriging) and is never replaced by a number. A
rule whose indicator is NaN wherever any referenced indicator is finite therefore
matches nothing; ``assign_categories`` records it under ``all_nan_rules`` and emits a
``UserWarning``.

A cell where **every** indicator referenced by the rules is NaN has no data to
classify (outside the estimated domains ...). It stays ``UNCLASSIFIED`` whatever the
fallback, is never changed by smoothing and never votes; only an explicit override
can give it a category. Its count is recorded as ``no_data_cells``. When
``block_model`` is given, cells flagged in ``block_model.masks['above_topography']``
(no material, C3) are treated the same way, whatever their indicator values, and
counted as ``above_topography_cells``.

Smoothing
---------
``Smoothing(steps)`` applies, in the given order, any sequence of:

* ``MajorityFilter(connectivity, passes, include_unclassified)``: on the regular grid
  of ``block_model`` (C order over ``resolution``), each cell looks at its 6-, 18- or
  26-connected neighbours **within the same domain** (same ``(lith, fault)`` pair).
  A cell takes a neighbouring category only when that category is held by a strict
  majority (more than half) of its voting neighbours; the cell itself does not vote,
  and with any tie or plurality the cell keeps its category. Each pass updates every
  cell at once from the categories at the start of the pass. With
  ``include_unclassified=False`` unclassified cells neither vote nor change; with
  ``True`` they take part like any category (so a cell can also become unclassified).
* ``MinContiguousVolume(min_volume_m3, connectivity, categories, action)``: connected
  components of one category within one domain whose volume (whole cells times
  ``block_model.cell_volume``) is strictly below ``min_volume_m3`` are reassigned,
  ``action='downgrade'`` to the next lower confidence category (MEASURED -> INDICATED
  -> INFERRED -> UNCLASSIFIED) or ``action='unclassify'`` to UNCLASSIFIED. The
  categories in ``categories`` are processed from most to least confident, each on the
  current result, so a downgraded patch is checked again with the next category (an
  isolated Measured cell inside Inferred ground does not survive as an isolated
  Indicated cell when INDICATED is listed too).

Cells flagged in ``block_model.masks['above_topography']`` and no-data cells never
vote and are never changed by smoothing. Smoothing needs ``block_model`` (shape,
domains and cell volume).

Overrides
---------
``overrides`` is a list of ``(mask, category, reason)`` applied last, in list order,
each with a non-empty written reason. Each is recorded with its cell count and the
category changes it made.

Record
------
``ClassificationResult.record`` (JSON-friendly) holds the convention (label or
``None`` for CP-defined criteria), rationale, rules, evaluation order, fallback, NaN
policy and per-rule NaN counts, counts per category after the rules, after each
smoothing step and after the overrides, and category transitions. Its
``to_evidence()`` emits ``T1-4.4(i)``.
"""
from __future__ import annotations

import math
import numbers
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .contracts import CATEGORY_ORDER, Category, ClassificationResult, DiagnosticsKeys, jsonable

if TYPE_CHECKING:  # pragma: no cover
    from gempy_plugins.property_estimation.block_model import BlockModel

__all__ = ['Rule', 'MajorityFilter', 'MinContiguousVolume', 'Smoothing', 'ClassificationCriteria',
           'assign_categories', 'OPERATORS', 'CP_DEFINED_LABEL', 'NAN_POLICY']

#: Comparison operators a ``Rule`` accepts. ``'=='`` is exact equality.
OPERATORS = {'<': np.less, '<=': np.less_equal, '>': np.greater, '>=': np.greater_equal, '==': np.equal}
#: ``ClassificationResult.convention_label`` when the criteria name no convention.
CP_DEFINED_LABEL = 'CP-defined'
#: Recorded statement of how NaN indicator values are treated.
NAN_POLICY = ("A NaN indicator value never satisfies a rule. Cells where every referenced indicator is NaN "
              "stay unclassified whatever the fallback and are never changed by smoothing.")
#: Categories that rules can assign, in evaluation order (most to least confident).
_RULE_CATEGORIES: Tuple[Category, ...] = CATEGORY_ORDER[:3]
_CONNECTIVITY_RANK = {6: 1, 18: 2, 26: 3}
_MIN_VOLUME_ACTIONS = ('downgrade', 'unclassify')
_DOWNGRADE = {Category.MEASURED: Category.INDICATED, Category.INDICATED: Category.INFERRED,
              Category.INFERRED: Category.UNCLASSIFIED}
_N_CODES = len(CATEGORY_ORDER)


def _real_number(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return value


def _positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _connectivity(value) -> int:
    if isinstance(value, bool) or value not in _CONNECTIVITY_RANK:
        raise ValueError(f"connectivity must be one of {sorted(_CONNECTIVITY_RANK)}, got {value!r}")
    return int(value)


def _non_empty_str(value, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} is required and must be a non-empty string")
    return value


# ---------------------------------------------------------------------------
# rules and criteria
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Rule:
    """One comparison ``indicators[indicator] <op> value`` (all three required).

    Args:
        indicator: Key of the indicator mapping (a ``DiagnosticsKeys`` name or an extra).
        op: One of ``'<'``, ``'<='``, ``'>'``, ``'>='``, ``'=='``.
        value: CP-supplied finite number, in the indicator's units.
    """
    indicator: str
    op: str
    value: float

    def __post_init__(self):
        _non_empty_str(self.indicator, 'Rule.indicator')
        if self.op not in OPERATORS:
            raise ValueError(f"Rule.op must be one of {list(OPERATORS)}, got {self.op!r}")
        object.__setattr__(self, 'value', _real_number(self.value, 'Rule.value'))

    def evaluate(self, values: np.ndarray) -> np.ndarray:
        """Boolean ``(n_cells,)`` array; False wherever ``values`` is NaN."""
        values = np.asarray(values, dtype=float)
        with np.errstate(invalid='ignore'):
            return ~np.isnan(values) & OPERATORS[self.op](values, self.value)

    def describe(self) -> str:
        return f"{self.indicator} {self.op} {self.value!r}"

    def to_record(self) -> Dict[str, Any]:
        return dict(indicator=self.indicator, op=self.op, value=self.value)


@dataclass(frozen=True)
class MajorityFilter:
    """Majority filter over the grid neighbourhood within each domain (see module doc).

    Args:
        connectivity: 6 (faces), 18 (faces and edges) or 26 (faces, edges, corners).
        passes: Number of simultaneous-update passes (positive integer).
        include_unclassified: Whether unclassified cells vote and may change.
    """
    connectivity: int
    passes: int
    include_unclassified: bool

    def __post_init__(self):
        object.__setattr__(self, 'connectivity', _connectivity(self.connectivity))
        object.__setattr__(self, 'passes', _positive_int(self.passes, 'MajorityFilter.passes'))
        if not isinstance(self.include_unclassified, (bool, np.bool_)):
            raise ValueError("MajorityFilter.include_unclassified must be True or False")
        object.__setattr__(self, 'include_unclassified', bool(self.include_unclassified))

    def to_record(self) -> Dict[str, Any]:
        return dict(method='majority_filter', connectivity=self.connectivity, passes=self.passes,
                    include_unclassified=self.include_unclassified, domain_bounded='(lith, fault)',
                    majority_rule='a cell takes a category held by more than half of its voting neighbours '
                                  'in the same domain; the cell does not vote; otherwise it is unchanged',
                    update='simultaneous per pass')


@dataclass(frozen=True)
class MinContiguousVolume:
    """Reassign small connected patches of a category within each domain (see module doc).

    Args:
        min_volume_m3: Patches with volume strictly below this (m3) are reassigned.
        connectivity: 6, 18 or 26, for connected components.
        categories: Categories whose patches are checked (not UNCLASSIFIED).
        action: ``'downgrade'`` (one category lower) or ``'unclassify'``.
    """
    min_volume_m3: float
    connectivity: int
    categories: Tuple[Category, ...]
    action: str

    def __post_init__(self):
        volume = _real_number(self.min_volume_m3, 'MinContiguousVolume.min_volume_m3')
        if volume <= 0:
            raise ValueError("MinContiguousVolume.min_volume_m3 must be positive")
        object.__setattr__(self, 'min_volume_m3', volume)
        object.__setattr__(self, 'connectivity', _connectivity(self.connectivity))
        if isinstance(self.categories, (str, Category)):
            raise ValueError("MinContiguousVolume.categories must be a sequence of categories")
        categories = tuple(Category(c) for c in self.categories)
        if not categories or Category.UNCLASSIFIED in categories or len(set(categories)) != len(categories):
            raise ValueError("MinContiguousVolume.categories must list distinct categories other than UNCLASSIFIED")
        object.__setattr__(self, 'categories', tuple(c for c in CATEGORY_ORDER if c in categories))
        if self.action not in _MIN_VOLUME_ACTIONS:
            raise ValueError(f"MinContiguousVolume.action must be one of {_MIN_VOLUME_ACTIONS}, got {self.action!r}")

    def to_record(self) -> Dict[str, Any]:
        return dict(method='min_contiguous_volume', min_volume_m3=self.min_volume_m3,
                    connectivity=self.connectivity, categories=[c.value for c in self.categories],
                    action=self.action, domain_bounded='(lith, fault)',
                    volume_basis='whole cells x block_model.cell_volume', comparison='volume < min_volume_m3',
                    order='categories from most to least confident, each on the running result')


_SmoothingStep = Union[MajorityFilter, MinContiguousVolume]


@dataclass(frozen=True)
class Smoothing:
    """Ordered smoothing steps (``MajorityFilter`` / ``MinContiguousVolume``), applied in order."""
    steps: Tuple[_SmoothingStep, ...]

    def __post_init__(self):
        if isinstance(self.steps, (MajorityFilter, MinContiguousVolume)):
            raise ValueError("Smoothing.steps must be a sequence of steps, e.g. Smoothing((step,))")
        steps = tuple(self.steps)
        if not steps or not all(isinstance(s, (MajorityFilter, MinContiguousVolume)) for s in steps):
            raise ValueError("Smoothing.steps must be a non-empty sequence of MajorityFilter/MinContiguousVolume")
        object.__setattr__(self, 'steps', steps)

    def to_record(self) -> List[Dict[str, Any]]:
        return [step.to_record() for step in self.steps]


@dataclass(frozen=True)
class ClassificationCriteria:
    """The CP's classification criteria. Every field is required (no defaults).

    Args:
        rules: ``Category`` (MEASURED/INDICATED/INFERRED) -> non-empty list of ``Rule``
            that must all hold. Evaluated from MEASURED to INFERRED; first match wins.
        rationale: The CP's written justification (non-empty).
        convention_label: Name of the industry convention the rules follow, or ``None``
            when the criteria are the CP's own (recorded as ``'CP-defined'``).
        smoothing: A ``Smoothing`` or ``None`` for no smoothing.
        fallback: Category for cells that match no rule (e.g. ``Category.UNCLASSIFIED``).
    """
    rules: Mapping[Category, Sequence[Rule]]
    rationale: str
    convention_label: Optional[str]
    smoothing: Optional[Smoothing]
    fallback: Category

    def __post_init__(self):
        if not isinstance(self.rules, Mapping) or not self.rules:
            raise ValueError("rules must be a non-empty mapping Category -> list of Rule")
        normalised: Dict[Category, Tuple[Rule, ...]] = {}
        for key, rules in self.rules.items():
            category = Category(key)
            if category not in _RULE_CATEGORIES:
                raise ValueError("rules may only name MEASURED, INDICATED or INFERRED; unmatched cells take "
                                 "`fallback`")
            if category in normalised:
                raise ValueError(f"rules name {category.value!r} twice")
            if isinstance(rules, Rule):
                raise ValueError(f"rules[{category.value!r}] must be a list of Rule, not a single Rule")
            rules = tuple(rules)
            if not rules:
                raise ValueError(f"rules[{category.value!r}] is empty; an empty list would match every cell")
            if not all(isinstance(rule, Rule) for rule in rules):
                raise ValueError(f"rules[{category.value!r}] must contain only Rule objects")
            normalised[category] = rules
        object.__setattr__(self, 'rules', {c: normalised[c] for c in _RULE_CATEGORIES if c in normalised})
        _non_empty_str(self.rationale, 'rationale')
        if self.convention_label is not None:
            _non_empty_str(self.convention_label, 'convention_label (or None for CP-defined criteria)')
        if self.smoothing is not None and not isinstance(self.smoothing, Smoothing):
            raise ValueError("smoothing must be a Smoothing or None")
        object.__setattr__(self, 'fallback', Category(self.fallback))

    @property
    def label(self) -> str:
        """``convention_label``, or ``'CP-defined'`` when it is ``None``."""
        return CP_DEFINED_LABEL if self.convention_label is None else self.convention_label

    @property
    def indicator_names(self) -> List[str]:
        """Indicators referenced by the rules, in first-use order."""
        names: List[str] = []
        for rules in self.rules.values():
            for rule in rules:
                if rule.indicator not in names:
                    names.append(rule.indicator)
        return names

    def to_record(self) -> Dict[str, Any]:
        return dict(
            convention=dict(label=self.label, named_convention=self.convention_label,
                            source='CP-defined' if self.convention_label is None else 'named convention'),
            rationale=self.rationale,
            rules={c.value: [r.to_record() for r in rules] for c, rules in self.rules.items()},
            evaluation_order=[c.value for c in _RULE_CATEGORIES],
            combination='all rules of a category must hold; first matching category wins',
            fallback=self.fallback.value,
            smoothing=None if self.smoothing is None else self.smoothing.to_record(),
        )


# ---------------------------------------------------------------------------
# assignment
# ---------------------------------------------------------------------------

def assign_categories(indicators: Mapping[str, np.ndarray], criteria: ClassificationCriteria, *,
                      overrides: Optional[Sequence[Tuple[np.ndarray, Category, str]]] = None,
                      block_model: Optional['BlockModel'] = None) -> ClassificationResult:
    """Apply ``criteria`` to per-cell ``indicators`` and return a ``ClassificationResult``.

    Args:
        indicators: Read-only mapping indicator name -> ``(n_cells,)`` float array.
        criteria: The CP's ``ClassificationCriteria``.
        overrides: Optional list of ``(mask, category, reason)``; ``mask`` is a bool
            ``(n_cells,)`` array, ``reason`` a non-empty string. Applied last, in order.
        block_model: Needed when ``criteria.smoothing`` is set (grid shape, domains,
            cell volume); when given, the indicator length must equal its ``n_cells``.

    Returns:
        ``ClassificationResult`` with int8 ``Category.code`` per cell, the convention
        label (``'CP-defined'`` when ``criteria.convention_label`` is ``None``), the
        rationale and the JSON-friendly record described in the module docstring.
    """
    if not isinstance(criteria, ClassificationCriteria):
        raise TypeError("criteria must be a ClassificationCriteria")
    values = _referenced_indicators(indicators, criteria, block_model)
    n_cells = next(iter(values.values())).size
    no_data = np.logical_and.reduce([np.isnan(v) for v in values.values()])
    above = _above_topography(block_model)
    if above is not None:
        no_data = no_data | above

    category = np.full(n_cells, Category.UNCLASSIFIED.code, dtype=np.int8)
    unassigned = np.ones(n_cells, dtype=bool)
    rule_records, category_records, all_nan_rules = {}, {}, []
    evaluable = ~no_data
    for cat, rules in criteria.rules.items():
        hit = evaluable.copy()           # no-data and above-topography cells never match
        records = []
        for rule in rules:
            passed = rule.evaluate(values[rule.indicator]) & evaluable
            hit &= passed
            n_nan = int(np.isnan(values[rule.indicator][evaluable]).sum())
            if evaluable.any() and n_nan == int(evaluable.sum()):
                all_nan_rules.append(dict(category=cat.value, rule=rule.describe()))
            records.append(dict(rule.to_record(), cells_satisfying=int(passed.sum()), nan_cells_evaluable=n_nan))
        assigned = hit & unassigned
        category[assigned] = cat.code
        unassigned &= ~hit
        rule_records[cat.value] = records
        category_records[cat.value] = dict(cells_matching_all_rules=int(hit.sum()), cells_assigned=int(assigned.sum()))
    fallback_cells = unassigned & ~no_data
    category[fallback_cells] = criteria.fallback.code
    for item in all_nan_rules:
        warnings.warn(f"Rule {item['rule']!r} for {item['category']} is never satisfied: its indicator is NaN in "
                      f"every cell with data (C6: NaN means 'not informative', e.g. slope_of_regression under "
                      f"simple kriging).", UserWarning, stacklevel=2)

    counts_after_rules = _counts(category)
    smoothing_record = None
    if criteria.smoothing is not None:
        if block_model is None:
            raise ValueError("criteria.smoothing needs block_model (grid shape, domains and cell volume)")
        category, smoothing_record = _apply_smoothing(category, criteria.smoothing, block_model, no_data)
    counts_after_smoothing = _counts(category)
    category, override_records = _apply_overrides(category, overrides, n_cells)

    record = criteria.to_record()
    record.update(
        n_cells=int(n_cells),
        indicators_used=list(values),
        nan_policy=NAN_POLICY,
        no_data_cells=int(no_data.sum()),
        above_topography_cells=None if above is None else int(above.sum()),
        nan_cells={name: int(np.isnan(v).sum()) for name, v in values.items()},
        rule_results=rule_records,
        category_results=category_records,
        fallback_cells=int(fallback_cells.sum()),
        all_nan_rules=all_nan_rules,
        counts=dict(after_rules=counts_after_rules, after_smoothing=counts_after_smoothing,
                    after_overrides=_counts(category)),
        smoothing_steps=smoothing_record,
        overrides=override_records,
    )
    metadata = getattr(indicators, 'metadata', None)
    if isinstance(metadata, Mapping) and DiagnosticsKeys.ESTIMATION_METHOD in metadata:
        record['estimation_method'] = jsonable(metadata[DiagnosticsKeys.ESTIMATION_METHOD])
    return ClassificationResult(category=category.astype(np.int8), convention_label=criteria.label,
                                rationale=criteria.rationale, record=jsonable(record))


def _above_topography(block_model) -> Optional[np.ndarray]:
    if block_model is None:
        return None
    above = getattr(block_model, 'masks', {}).get('above_topography')
    if above is None:
        return None
    above = np.asarray(above, dtype=bool).reshape(-1)
    if above.size != block_model.n_cells:
        raise ValueError("block_model.masks['above_topography'] must have n_cells values")
    return above


def _referenced_indicators(indicators: Mapping[str, np.ndarray], criteria: ClassificationCriteria,
                           block_model) -> Dict[str, np.ndarray]:
    values: Dict[str, np.ndarray] = {}
    for name in criteria.indicator_names:
        try:
            present = name in indicators
        except TypeError:
            raise TypeError("indicators must be a Mapping[str, np.ndarray]") from None
        if not present:
            raise ValueError(f"indicator {name!r} named by a rule is missing; available: {sorted(indicators)}")
        array = np.asarray(indicators[name], dtype=float)
        if array.ndim != 1:
            raise ValueError(f"indicator {name!r} must be a 1-D (n_cells,) array, got shape {array.shape}")
        values[name] = array
    sizes = {name: v.size for name, v in values.items()}
    if len(set(sizes.values())) != 1:
        raise ValueError(f"indicators have different lengths: {sizes}")
    if block_model is not None and next(iter(sizes.values())) != block_model.n_cells:
        raise ValueError(f"indicators have {next(iter(sizes.values()))} cells; block_model has {block_model.n_cells}")
    return values


def _counts(category: np.ndarray) -> Dict[str, int]:
    return {c.value: int(np.sum(category == c.code)) for c in CATEGORY_ORDER}


def _transitions(before: np.ndarray, after: np.ndarray) -> Dict[str, int]:
    changed = before != after
    out: Dict[str, int] = {}
    for a in CATEGORY_ORDER:
        for b in CATEGORY_ORDER:
            n = int(np.sum(changed & (before == a.code) & (after == b.code)))
            if n:
                out[f"{a.value}->{b.value}"] = n
    return out


def _apply_overrides(category: np.ndarray, overrides, n_cells: int) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    records: List[Dict[str, Any]] = []
    if overrides is None:
        return category, records
    category = category.copy()
    for index, override in enumerate(overrides):
        try:
            mask, target, reason = override
        except (TypeError, ValueError):
            raise ValueError(f"override {index} must be a (mask, category, reason) tuple") from None
        mask = np.asarray(mask)
        if mask.dtype != bool or mask.shape != (n_cells,):
            raise ValueError(f"override {index}: mask must be a boolean ({n_cells},) array, "
                             f"got dtype {mask.dtype} and shape {mask.shape}")
        target = Category(target)
        _non_empty_str(reason, f"override {index} reason")
        before = category.copy()
        category[mask] = target.code
        records.append(dict(index=index, category=target.value, reason=reason, cells=int(mask.sum()),
                            cells_changed=int(np.sum(before != category)),
                            transitions=_transitions(before, category)))
    return category, records


# ---------------------------------------------------------------------------
# smoothing
# ---------------------------------------------------------------------------

def _apply_smoothing(category: np.ndarray, smoothing: Smoothing, block_model, no_data: np.ndarray):
    resolution = tuple(int(r) for r in block_model.resolution)
    n_cells = int(np.prod(resolution))
    if category.size != n_cells:
        raise ValueError(f"categories have {category.size} cells; block_model resolution {resolution} has {n_cells}")
    lith = np.asarray(block_model.lith).reshape(-1)
    fault = np.asarray(block_model.fault).reshape(-1)
    if lith.size != n_cells or fault.size != n_cells:
        raise ValueError("block_model.lith and block_model.fault must have n_cells values")
    domain = np.unique(np.stack([lith, fault], axis=1), axis=0, return_inverse=True)[1].reshape(-1)
    frozen = no_data.copy()          # already includes cells above topography (_above_topography)
    records = []
    for index, step in enumerate(smoothing.steps):
        before = category.copy()
        if isinstance(step, MajorityFilter):
            category, details = _majority_filter(category, step, domain, frozen, resolution)
        else:
            category, details = _min_contiguous_volume(category, step, domain, frozen, resolution,
                                                       float(block_model.cell_volume))
        records.append(dict(step.to_record(), index=index, **details, cells_changed=int(np.sum(before != category)),
                            transitions=_transitions(before, category), counts_after=_counts(category)))
    return category, records


def _neighbour_offsets(connectivity: int) -> List[Tuple[int, int, int]]:
    rank = _CONNECTIVITY_RANK[connectivity]
    return [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)
            if 0 < abs(i) + abs(j) + abs(k) <= rank]


def _shifted(array: np.ndarray, offset: Tuple[int, int, int], fill) -> np.ndarray:
    """``out[c] = array[c + offset]`` where ``c + offset`` is inside the grid, else ``fill`` (no wrap)."""
    out = np.full(array.shape, fill, dtype=array.dtype)
    dst, src = [], []
    for d in offset:
        if d > 0:
            dst.append(slice(None, -d))
            src.append(slice(d, None))
        elif d < 0:
            dst.append(slice(-d, None))
            src.append(slice(None, d))
        else:
            dst.append(slice(None))
            src.append(slice(None))
    out[tuple(dst)] = array[tuple(src)]
    return out


def _majority_filter(category, step: MajorityFilter, domain, frozen, resolution):
    domain3 = domain.reshape(resolution)
    frozen3 = frozen.reshape(resolution)
    offsets = _neighbour_offsets(step.connectivity)
    current = category.reshape(resolution).copy()
    changes_per_pass = []
    for _ in range(step.passes):
        active = ~frozen3 if step.include_unclassified else ~frozen3 & (current != Category.UNCLASSIFIED.code)
        votes = np.zeros((_N_CODES,) + resolution, dtype=np.int32)
        n_votes = np.zeros(resolution, dtype=np.int32)
        for offset in offsets:
            valid = _shifted(active, offset, False) & (_shifted(domain3, offset, -1) == domain3)
            neighbour = _shifted(current, offset, -1)
            n_votes += valid
            for code in range(_N_CODES):
                votes[code] += valid & (neighbour == code)
        best = votes.argmax(axis=0).astype(current.dtype)
        best_votes = votes.max(axis=0)
        change = active & (2 * best_votes > n_votes) & (best != current)
        current = np.where(change, best, current)
        changes_per_pass.append(int(change.sum()))
    return current.reshape(-1), dict(cells_changed_per_pass=changes_per_pass)


def _min_contiguous_volume(category, step: MinContiguousVolume, domain, frozen, resolution, cell_volume: float):
    from scipy import ndimage
    structure = ndimage.generate_binary_structure(3, _CONNECTIVITY_RANK[step.connectivity])
    result = category.copy()
    removed: Dict[str, Dict[str, int]] = {}
    for cat in step.categories:      # most to least confident, each on the running result
        target = (_DOWNGRADE[cat] if step.action == 'downgrade' else Category.UNCLASSIFIED).code
        in_category = (result == cat.code) & ~frozen
        n_components = n_removed = 0
        for dom in np.unique(domain[in_category]):
            labels, n_labels = ndimage.label((in_category & (domain == dom)).reshape(resolution), structure)
            labels = labels.reshape(-1)
            sizes = np.bincount(labels, minlength=n_labels + 1)
            small = sizes * cell_volume < step.min_volume_m3
            small[0] = False
            result[small[labels]] = target
            n_components += int(n_labels)
            n_removed += int(small.sum())
        removed[cat.value] = dict(components=n_components, components_reassigned=n_removed)
    return result, dict(components=removed)
