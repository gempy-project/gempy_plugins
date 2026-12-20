"""Product quality specifications for the economic-extraction (RPEEE) test (wip).

Industrial minerals (and saleable products in general) are often reported against
several products, each with limits on several quality variables. A ``QualitySpec``
holds one product's limits; ``apply_quality_specs`` gives each cell the
highest-priority product whose limits it meets and records that index in
``RPEEEResult.product_id`` (``-1`` for none).

The test is **block-wise**: each cell is compared with the limits on its own, so
blending of cells or stockpiles to reach a specification is ignored (recorded in
``record['blending']``).

Not a compliance tool: the products, their limits, their priority and the basis are
the Competent Person's choices; nothing here has a default value.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..contracts import RPEEEResult, jsonable
from .cutoff import _required_text

if TYPE_CHECKING:  # pragma: no cover
    from gempy_plugins.property_estimation.block_model import BlockModel

__all__ = ['QualitySpec', 'apply_quality_specs', 'QUALITY_BASES']

#: Allowed ``QualitySpec.basis`` values.
QUALITY_BASES = ('as-mined', 'saleable')

BLENDING_NOTE = ("block-wise specification: each cell is tested on its own; blending of cells or stockpiles "
                 "to meet a specification is not considered")


@dataclass(frozen=True)
class QualitySpec:
    """Quality limits of one product (every argument required).

    Args:
        product: Product name (e.g. ``'glass sand'``).
        limits: variable -> ``(lower, upper)`` in the field's unit; bounds are
            inclusive (``lower <= value <= upper``) and ``None`` leaves a bound open.
            At least one bound per variable must be set.
        priority: Integer rank; a cell meeting several products takes the one with the
            lowest ``priority`` value (1 = tried first). Ranks must be unique.
        basis: ``'as-mined'`` (limits apply to in situ / run-of-mine quality) or
            ``'saleable'`` (limits apply to the product after processing). The block
            fields are compared as given, so with ``'saleable'`` they must already be
            expressed on the saleable basis (for example a beneficiated-quality field).
    """
    product: str
    limits: Mapping[str, Tuple[Optional[float], Optional[float]]]
    priority: int
    basis: str

    def __post_init__(self):
        _required_text(self.product, 'product')
        if isinstance(self.priority, bool) or not isinstance(self.priority, (int, np.integer)):
            raise ValueError(f"priority must be an integer, got {self.priority!r}")
        object.__setattr__(self, 'priority', int(self.priority))
        if self.basis not in QUALITY_BASES:
            raise ValueError(f"basis must be one of {QUALITY_BASES}, got {self.basis!r} (there is no default basis)")
        if not isinstance(self.limits, Mapping) or not self.limits:
            raise ValueError("limits must be a non-empty mapping variable -> (lower, upper)")
        limits = {}
        for variable, bounds in self.limits.items():
            _required_text(variable, 'limit variable')
            if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
                raise ValueError(f"limits[{variable!r}] must be a (lower, upper) pair; use None for an open bound")
            lower, upper = (None if b is None else _bound(b, variable) for b in bounds)
            if lower is None and upper is None:
                raise ValueError(f"limits[{variable!r}] has two open bounds; drop the variable instead")
            if lower is not None and upper is not None and lower > upper:
                raise ValueError(f"limits[{variable!r}]: lower {lower} exceeds upper {upper}")
            limits[variable] = (lower, upper)
        object.__setattr__(self, 'limits', limits)

    def passes(self, block_model: 'BlockModel') -> np.ndarray:
        """Bool ``(n_cells,)``: cells meeting every limit (NaN values fail)."""
        mask = np.ones(block_model.n_cells, dtype=bool)
        for variable, (lower, upper) in self.limits.items():
            values = _field(block_model, variable)
            ok = np.isfinite(values)
            with np.errstate(invalid='ignore'):
                if lower is not None:
                    ok &= values >= lower
                if upper is not None:
                    ok &= values <= upper
            mask &= ok
        return mask

    def to_record(self) -> Dict[str, Any]:
        return jsonable(dict(product=self.product, priority=self.priority, basis=self.basis,
                             limits={v: [lo, hi] for v, (lo, hi) in self.limits.items()},
                             bounds='inclusive; None = open'))


def apply_quality_specs(block_model: 'BlockModel', specs: Sequence[QualitySpec]) -> RPEEEResult:
    """Assign each cell the highest-priority product whose limits it meets.

    ``product_id[i]`` is the index of that product in ``specs`` as passed (``-1`` for
    none; ``record['products']`` lists the names in index order) and ``mask`` is
    ``product_id >= 0``. Cells with a NaN value of a limited variable fail that
    product. The record holds every spec, the units of the limited variables, cell
    counts per product (assigned, and meeting the limits regardless of priority) and
    the blending note.
    """
    specs = list(specs)
    if not specs or not all(isinstance(s, QualitySpec) for s in specs):
        raise ValueError("specs must be a non-empty sequence of QualitySpec")
    names = [s.product for s in specs]
    if len(set(names)) != len(names):
        raise ValueError(f"product names must be unique, got {names}")
    priorities = [s.priority for s in specs]
    if len(set(priorities)) != len(priorities):
        raise ValueError(f"priorities must be unique, got {priorities}")

    product_id = np.full(block_model.n_cells, -1, dtype=np.int64)
    meets = {}
    for index in sorted(range(len(specs)), key=lambda i: specs[i].priority):
        passes = specs[index].passes(block_model)
        meets[specs[index].product] = int(passes.sum())
        product_id[(product_id < 0) & passes] = index
    mask = product_id >= 0

    units = block_model.metadata.get('units') or {}
    variables = sorted({v for s in specs for v in s.limits})
    record = dict(
        step='quality', products=names, specs=[s.to_record() for s in specs],
        priority_order=[specs[i].product for i in sorted(range(len(specs)), key=lambda i: specs[i].priority)],
        bases=sorted({s.basis for s in specs}), units={v: units.get(v) for v in variables},
        assigned_cells={name: int(np.sum(product_id == i)) for i, name in enumerate(names)},
        cells_meeting_limits=meets, retained_cells=int(mask.sum()), blending=BLENDING_NOTE,
    )
    if any(s.basis == 'saleable' for s in specs):
        record['saleable_basis_note'] = ("saleable-basis limits were compared with the block fields as given; "
                                         "the fields must already be on the saleable basis")
    return RPEEEResult(mask=mask, record=record, steps={'quality': mask.copy()}, product_id=product_id)


def _field(block_model: 'BlockModel', variable: str) -> np.ndarray:
    if variable not in block_model.fields:
        raise ValueError(f"block model has no field {variable!r}; fields: {sorted(block_model.fields)}")
    values = np.asarray(block_model.fields[variable], dtype=float).reshape(-1)
    if values.size != block_model.n_cells:
        raise ValueError(f"field {variable!r} has {values.size} values, expected {block_model.n_cells}")
    return values


def _bound(value, variable: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"limits[{variable!r}] bounds must be numbers or None")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"limits[{variable!r}] bounds must be finite; use None for an open bound")
    return value
