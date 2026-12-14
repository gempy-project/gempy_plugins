"""Economic-extraction (RPEEE) steps: cut-off, quality specs, shapes and contiguity (wip).

Every step returns a ``contracts.RPEEEResult`` (contract C8): a per-cell boolean
``mask`` (True = the cell is kept), a JSON-friendly ``record`` of every user
parameter and its basis, the per-step masks in ``steps`` and, for quality specs, a
per-cell ``product_id``. ``combine`` joins steps with a logical AND, so a full test
reads::

    result = combine(apply_cutoff(bm, rule), below_topography(bm), licence_mask(bm, polygons, name='licence'),
                     ...)
    result = combine(result, min_contiguous_volume(result, bm, volume_m3=..., connectivity='face'))

Each result's ``to_evidence()`` emits the extraction-prospects item ``T1-4.3`` with
its record. The constraining shell lives in ``rpeee/pit_shell.py`` (separate package,
re-exported here: ``compute_pit_shell``, ``nested_shells``, ``block_value``) and also
returns an ``RPEEEResult`` that ``combine`` accepts. The shell mask includes waste
inside the shell, so always ``combine`` it with a cut-off step; after ``combine`` the
shell record sits under ``record['parts'][i]['record']``.

Not a compliance tool. The cut-off, the quality limits, the shapes and the minimum
volume are the Competent Person's choices; no function here has a default threshold.
"""
from __future__ import annotations

import copy
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from ..contracts import RPEEEResult, jsonable
from .cutoff import BreakevenCutoff, CutoffRule, _required_text, apply_cutoff, breakeven_cutoff, probability_passing
from .quality_spec import QualitySpec, apply_quality_specs
from .shapes import (
    below_topography, depletion_mask, licence_mask, mask_from_mesh, mask_from_polygons, mask_from_surface,
    min_contiguous_volume,
)
from .pit_shell import BlockValue, EconomicParameters, block_value, compute_pit_shell, nested_shells

__all__ = ['RPEEEResult', 'combine', 'from_mask',
           'CutoffRule', 'apply_cutoff', 'breakeven_cutoff', 'BreakevenCutoff', 'probability_passing',
           'QualitySpec', 'apply_quality_specs',
           'mask_from_surface', 'below_topography', 'mask_from_mesh', 'mask_from_polygons', 'licence_mask',
           'depletion_mask', 'min_contiguous_volume',
           'EconomicParameters', 'BlockValue', 'block_value', 'compute_pit_shell', 'nested_shells']

#: ``record['operation']`` written by ``combine``; nested combined results are flattened.
COMBINE_OPERATION = 'logical AND of every step mask, in the order listed'


def from_mask(mask, *, step: str, basis: str, parameters: Optional[Mapping[str, Any]] = None) -> RPEEEResult:
    """Wrap a user-built boolean mask (True = kept) as a one-step ``RPEEEResult``.

    Use it for masks made outside this package, for example cells whose probability of
    passing a cut-off (``probability_passing``) reaches a CP-chosen level. ``basis`` is
    the CP's description of how the mask was made (required); ``parameters`` is any
    JSON-friendly mapping of the values used.
    """
    mask = np.asarray(mask)
    if mask.ndim != 1 or mask.dtype != bool:
        raise ValueError("mask must be a 1-D boolean array (n_cells,)")
    step = _required_text(step, 'step')
    record = dict(step=step, basis=_required_text(basis, 'basis'),
                  parameters=jsonable(dict(parameters or {})), retained_cells=int(mask.sum()))
    return RPEEEResult(mask=mask.copy(), record=record, steps={step: mask.copy()})


def combine(*results: RPEEEResult) -> RPEEEResult:
    """Logical AND of RPEEE results, with their steps and records merged in order.

    * ``mask`` is the AND of every input mask; ``steps`` lists every input step in
      order (a result without steps contributes its mask under ``record['step']`` or
      ``'step_<i>'``). A repeated step name gets a ``'_2'``, ``'_3'`` ... suffix.
    * ``record['parts']`` holds one ``{'steps': [...], 'record': {...}}`` entry per
      input step group; combining combined results flattens them, so
      ``combine(combine(a, b), c)`` equals ``combine(a, b, c)``.
    * ``product_id`` is carried from the inputs (all inputs that carry one must agree
      on the cells the combined mask keeps) and set to ``-1`` where the combined mask
      is False; the product names it indexes are hoisted to ``record['products']``.

    Each input must satisfy C8 (its ``mask`` equals the AND of its ``steps``);
    ``ValueError`` otherwise.
    """
    if not results:
        raise ValueError("combine needs at least one RPEEEResult")
    for result in results:
        if not isinstance(result, RPEEEResult):
            raise TypeError(f"combine accepts RPEEEResult objects, got {type(result).__name__}")
    shape = results[0].mask.shape
    if any(r.mask.shape != shape for r in results):
        raise ValueError("every RPEEEResult must have the same number of cells")

    units: List[Tuple[dict, Dict[str, np.ndarray]]] = []
    for index, result in enumerate(results, start=1):
        if result.steps:
            joint = np.logical_and.reduce([np.asarray(s, dtype=bool) for s in result.steps.values()])
            if not np.array_equal(joint, result.mask):
                raise ValueError(f"result {index}: mask is not the logical AND of its steps (contract C8)")
        record = result.record if isinstance(result.record, Mapping) else {}
        parts = record.get('parts')
        if (record.get('operation') == COMBINE_OPERATION and isinstance(parts, list)
                and all(isinstance(p, Mapping) and set(p.get('steps', ())) <= set(result.steps) for p in parts)
                and sum(len(p.get('steps', ())) for p in parts) == len(result.steps)):
            for part in parts:
                units.append((part.get('record', {}), {name: result.steps[name] for name in part['steps']}))
        else:
            steps = dict(result.steps) or {str(record.get('step') or f'step_{index}'): result.mask}
            units.append((record, steps))

    steps: Dict[str, np.ndarray] = {}
    out_parts = []
    for record, unit_steps in units:
        names = []
        for name, step in unit_steps.items():
            unique, suffix = name, 2
            while unique in steps:
                unique, suffix = f"{name}_{suffix}", suffix + 1
            steps[unique] = np.asarray(step, dtype=bool).copy()
            names.append(unique)
        out_parts.append(dict(steps=names, record=copy.deepcopy(dict(record))))

    mask = np.logical_and.reduce([r.mask for r in results])
    carriers = [r for r in results if r.product_id is not None]
    product_id, products = None, None
    if carriers:
        first = np.asarray(carriers[0].product_id)
        names = [r.record.get('products') for r in carriers if isinstance(r.record, Mapping)]
        names = [list(n) for n in names if n is not None]
        if any(not np.array_equal(np.asarray(r.product_id)[mask], first[mask]) for r in carriers[1:]) \
                or any(n != names[0] for n in names[1:]):
            raise ValueError("inputs carry different product_id arrays or product lists; combine quality specs "
                             "in one apply_quality_specs call")
        product_id = np.where(mask, first, -1).astype(np.int64)
        products = names[0] if names else None

    record = dict(step='combined', operation=COMBINE_OPERATION, parts=out_parts,
                  step_retained_cells={name: int(s.sum()) for name, s in steps.items()},
                  retained_cells=int(mask.sum()), total_cells=int(mask.size))
    if product_id is not None:
        record['products'] = products        # names indexed by product_id (from apply_quality_specs)
    return RPEEEResult(mask=mask, record=record, steps=steps, product_id=product_id)

