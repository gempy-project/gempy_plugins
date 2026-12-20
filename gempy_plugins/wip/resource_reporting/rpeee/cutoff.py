"""Cut-off step of the economic-extraction (RPEEE) test (wip).

``apply_cutoff(block_model, CutoffRule(variable, op, value, basis))`` keeps the cells
whose field ``variable`` satisfies ``value_of_cell <op> value``. The operator is
required: the package-wide cut-off convention is ``grade >= cut-off`` (inclusive, see
DESIGN.md C3), so a grade cut-off is written ``op='>='``; ``'<='`` and ``'<'`` serve
upper limits such as a deleterious element. Cells without a value (NaN) never pass.

``breakeven_cutoff`` turns a price, a recovery and costs per tonne of material into a
cut-off grade and records the formula and every input. ``probability_passing`` gives
the per-cell probability of passing a rule over property realizations.

Not a compliance tool: the cut-off, its basis and the economic inputs are the
Competent Person's choices; nothing here has a default value.
"""
from __future__ import annotations

import math
import operator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional

import numpy as np

from ..contracts import REPORT_ITEM_IDS, EvidenceItem, EvidenceKind, RPEEEResult, jsonable

if TYPE_CHECKING:  # pragma: no cover
    from gempy_plugins.property_estimation.block_model import BlockModel
    from gempy_plugins.property_estimation.realizations import PropertyRealizations

__all__ = ['CutoffRule', 'apply_cutoff', 'probability_passing', 'BreakevenCutoff', 'breakeven_cutoff',
           'OPERATORS', 'MASS_UNITS_G', 'GRADE_UNITS_G_PER_T']

#: Comparison operators a ``CutoffRule`` accepts.
OPERATORS = {'>=': operator.ge, '>': operator.gt, '<=': operator.le, '<': operator.lt}

#: Grams per commodity mass unit used in prices (``oz`` is the troy ounce).
MASS_UNITS_G = {'t': 1e6, 'kg': 1e3, 'g': 1.0, 'oz': 31.1034768, 'lb': 453.59237}

#: Grams of commodity per tonne of material for one unit of grade.
GRADE_UNITS_G_PER_T = {'%': 1e4, 'kg/t': 1e3, 'g/t': 1.0, 'ppm': 1.0, 'ppb': 1e-3}

_RPEEE_ITEM = REPORT_ITEM_IDS['contracts.RPEEEResult'][0]


def _required_text(value, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} is required and must be a non-empty string")
    return value


@dataclass(frozen=True)
class CutoffRule:
    """A cut-off on one block-model field (all arguments required except the optional notes).

    Args:
        variable: Name of the field in ``BlockModel.fields`` (e.g. ``'cu_pct'``).
        op: ``'>='``, ``'>'``, ``'<='`` or ``'<'``. There is no default: a grade
            cut-off under the package convention is ``'>='`` (inclusive).
        value: Cut-off value in the field's unit.
        basis: CP's description of the basis (e.g. ``'in situ Cu %, break-even at
            USD 9000/t'``). Required.
        unit: Optional unit of ``value``; if given and the block model records a unit
            for ``variable``, the two must match.
        derivation: Optional JSON-friendly record of how ``value`` was obtained (set by
            ``BreakevenCutoff.to_rule``).
    """
    variable: str
    op: str
    value: float
    basis: str
    unit: Optional[str] = None
    derivation: Optional[Mapping[str, Any]] = field(default=None, compare=False)

    def __post_init__(self):
        _required_text(self.variable, 'variable')
        if self.op not in OPERATORS:
            raise ValueError(f"op must be one of {list(OPERATORS)}, got {self.op!r} (there is no default operator)")
        if isinstance(self.value, bool) or not math.isfinite(float(self.value)):
            raise ValueError("value must be a finite number")
        object.__setattr__(self, 'value', float(self.value))
        _required_text(self.basis, 'basis')

    @property
    def inclusive(self) -> bool:
        return self.op in ('>=', '<=')

    def describe(self) -> str:
        unit = f" {self.unit}" if self.unit else ''
        return f"{self.variable} {self.op} {self.value:g}{unit}"

    def to_record(self) -> Dict[str, Any]:
        return jsonable(dict(variable=self.variable, op=self.op, value=self.value, unit=self.unit,
                             basis=self.basis, inclusive=self.inclusive, rule=self.describe(),
                             derivation=None if self.derivation is None else dict(self.derivation)))


def apply_cutoff(block_model: 'BlockModel', rule: CutoffRule) -> RPEEEResult:
    """Keep the cells whose ``block_model.fields[rule.variable]`` satisfies the rule.

    Cells with a NaN value never pass; how many such cells hold modelled material is
    recorded (``cells_with_material_without_value``). Returns an ``RPEEEResult`` with
    the single step ``'cutoff'`` and the rule, its unit and basis in ``record``.
    """
    if not isinstance(rule, CutoffRule):
        raise TypeError("rule must be a CutoffRule")
    if rule.variable not in block_model.fields:
        raise ValueError(f"block model has no field {rule.variable!r}; fields: {sorted(block_model.fields)}")
    values = np.asarray(block_model.fields[rule.variable], dtype=float).reshape(-1)
    if values.size != block_model.n_cells:
        raise ValueError(f"field {rule.variable!r} has {values.size} values, expected {block_model.n_cells}")
    model_unit = (block_model.metadata.get('units') or {}).get(rule.variable)
    if rule.unit is not None and model_unit is not None and rule.unit != model_unit:
        raise ValueError(f"rule unit {rule.unit!r} differs from the block model unit {model_unit!r} "
                         f"of {rule.variable!r}")
    finite = np.isfinite(values)
    with np.errstate(invalid='ignore'):
        mask = OPERATORS[rule.op](values, rule.value) & finite
    material = (block_model.domain_volume_fraction() > 0) if block_model.volume_fraction \
        else np.ones(values.size, dtype=bool)
    record = dict(step='cutoff', **rule.to_record())
    record['unit'] = rule.unit or model_unit
    record.update(cells_with_material_without_value=int(np.sum(material & ~finite)),
                  retained_cells=int(mask.sum()),
                  convention="cells without a value (NaN) fail; package cut-off convention is grade >= cut-off")
    return RPEEEResult(mask=mask, record=record, steps={'cutoff': mask.copy()})


def probability_passing(realizations: 'PropertyRealizations', rule: CutoffRule) -> np.ndarray:
    """Per-cell fraction of realizations that pass ``rule`` ``(n_cells,)``, NaN where unpopulated.

    Uses ``PropertyRealizations.probability_above`` with ``inclusive=True`` for
    ``'>='`` (the package cut-off convention) and its complement for ``'<='``/``'<'``.
    Turning the probability into a mask needs a CP-chosen level: wrap
    ``probability >= level`` with ``rpeee.from_mask``.
    """
    if not isinstance(rule, CutoffRule):
        raise TypeError("rule must be a CutoffRule")
    if rule.op == '>=':
        return realizations.probability_above(rule.value, inclusive=True)
    if rule.op == '>':
        return realizations.probability_above(rule.value, inclusive=False)
    if rule.op == '<=':
        return 1.0 - realizations.probability_above(rule.value, inclusive=False)
    return 1.0 - realizations.probability_above(rule.value, inclusive=True)


@dataclass(frozen=True)
class BreakevenCutoff:
    """Cut-off grade from ``breakeven_cutoff``, with the formula and inputs in ``record``."""
    value: float
    grade_unit: str
    record: Mapping[str, Any]

    def to_rule(self, variable: str, *, op: str, basis: str) -> CutoffRule:
        """A ``CutoffRule`` at this grade (``op`` required; ``'>='`` under the package convention)."""
        return CutoffRule(variable, op, self.value, basis, unit=self.grade_unit, derivation=dict(self.record))

    def to_evidence(self) -> List[EvidenceItem]:
        return [EvidenceItem(
            _RPEEE_ITEM, EvidenceKind.PARAMETER,
            f"Break-even cut-off of {self.value:.6g} {self.grade_unit} derived from price, recovery and costs.",
            jsonable(dict(self.record)),
        )]


def breakeven_cutoff(*, price: float, price_unit: str, recovery: float, costs: Mapping[str, float],
                     cost_unit: str, selling_cost: float, grade_unit: str) -> BreakevenCutoff:
    """Break-even cut-off grade (every argument is required, keyword-only).

    ``cutoff = sum(costs) / ((price - selling_cost) * recovery * k)``, where ``k`` is
    the commodity mass (in the price's mass unit) contained in one tonne of material
    per unit of grade, ``k = GRADE_UNITS_G_PER_T[grade_unit] / MASS_UNITS_G[price mass]``.

    Args:
        price: Commodity price per unit of commodity mass (e.g. 1900 for USD/oz).
        price_unit: ``'<currency>/<mass>'``, mass in ``MASS_UNITS_G`` (``oz`` = troy).
        recovery: Metallurgical recovery as a fraction in (0, 1].
        costs: Costs per tonne of material, by name (e.g. ``{'mining': 3.0,
            'processing': 14.0, 'g_and_a': 2.0}``). Which costs to include (break-even
            or marginal) is the CP's choice and is recorded.
        cost_unit: ``'<currency>/t'`` (per tonne of material); same currency as the price.
        selling_cost: Selling, refining and royalty cost per unit of commodity mass, in
            ``price_unit`` (0 allowed, but it must be passed).
        grade_unit: Unit of the resulting grade, one of ``GRADE_UNITS_G_PER_T``.
    """
    price_currency, price_mass = _split_unit(price_unit, 'price_unit')
    cost_currency, cost_mass = _split_unit(cost_unit, 'cost_unit')
    if price_mass not in MASS_UNITS_G:
        raise ValueError(f"price_unit mass {price_mass!r} is not one of {list(MASS_UNITS_G)}")
    if cost_mass != 't':
        raise ValueError(f"cost_unit must be per tonne of material ('<currency>/t'), got {cost_unit!r}")
    if price_currency != cost_currency:
        raise ValueError(f"price currency {price_currency!r} differs from cost currency {cost_currency!r}")
    if grade_unit not in GRADE_UNITS_G_PER_T:
        raise ValueError(f"grade_unit must be one of {list(GRADE_UNITS_G_PER_T)}, got {grade_unit!r}")
    price, selling_cost, recovery = (_finite(price, 'price'), _finite(selling_cost, 'selling_cost'),
                                     _finite(recovery, 'recovery'))
    if not 0 < recovery <= 1:
        raise ValueError(f"recovery must be a fraction in (0, 1], got {recovery}")
    if selling_cost < 0 or price <= selling_cost:
        raise ValueError("price must exceed selling_cost, and selling_cost must be non-negative")
    if not isinstance(costs, Mapping) or not costs:
        raise ValueError("costs must be a non-empty mapping of cost name -> cost per tonne of material")
    costs = {str(name): _finite(value, f"costs[{name!r}]") for name, value in costs.items()}
    if any(v < 0 for v in costs.values()) or math.fsum(costs.values()) <= 0:
        raise ValueError("costs must be non-negative with a positive total")
    k = GRADE_UNITS_G_PER_T[grade_unit] / MASS_UNITS_G[price_mass]
    total_cost = math.fsum(costs.values())
    value = total_cost / ((price - selling_cost) * recovery * k)
    record = dict(
        method='break-even cut-off grade',
        formula='cutoff = sum(costs) / ((price - selling_cost) * recovery * k)',
        k=k, k_definition=f"{price_mass} of commodity per t of material per {grade_unit} of grade",
        price=price, price_unit=price_unit, selling_cost=selling_cost, recovery=recovery,
        costs=costs, total_cost=total_cost, cost_unit=cost_unit, grade_unit=grade_unit, cutoff=value,
    )
    return BreakevenCutoff(value=value, grade_unit=grade_unit, record=record)


def _split_unit(unit: str, name: str):
    if not isinstance(unit, str) or unit.count('/') != 1 or not all(p.strip() for p in unit.split('/')):
        raise ValueError(f"{name} must look like '<currency>/<mass>' (e.g. 'USD/oz'), got {unit!r}")
    currency, mass = (p.strip() for p in unit.split('/'))
    return currency, mass


def _finite(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value
