"""Tonnage and grade summaries (owner: A4).

Contract (frozen in Wave 0, see DESIGN.md "Per-cell tonnes"):

* Per-cell tonnes are ``cell_tonnes(block_model, domain=, density=)`` =
  ``cell_volume * block_model.domain_volume_fraction(domain) * density`` (t, with
  density in t/m3). ``domain=None`` sums every domain key. ``cell_tonnes`` is
  implemented in Wave 0; every module that needs tonnes calls it.
* Amendment (C3, gate-approved): when density was set from a per-domain mapping
  (``BlockModel.domain_density``) and ``density=`` is not passed, per-cell tonnes are
  ``cell_volume * sum over the requested keys of f_k * rho_k``, so per-domain tonnes
  are exact in mixed cells. ``domain=None`` gives the same result as before.
* Density is required: the ``density`` argument wins, else ``block_model.density``;
  if both are ``None`` a ``ValueError`` is raised. There is no default density.
* Grades are tonnage-weighted means; contained = tonnes * grade * unit factor,
  computed from unrounded values. Kriged curves are smoothed:
  ``grade_tonnage_curve`` records ``source='estimate'`` or ``'realizations'``.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Union

import numpy as np

if TYPE_CHECKING:
    from gempy_plugins.property_estimation.block_model import BlockModel
    from gempy_plugins.property_estimation.domains import DomainGroup, DomainKey
    from gempy_plugins.property_estimation.realizations import PropertyRealizations
    from gempy_plugins.wip.resource_reporting.contracts import EvidenceItem


def cell_tonnes(block_model: 'BlockModel', *, domain: Optional[Union['DomainKey', 'DomainGroup']] = None,
                density: Optional[Union[float, np.ndarray]] = None) -> np.ndarray:
    """Tonnes per cell ``(n_cells,)`` (implemented in Wave 0).

    ``cell_volume * block_model.domain_volume_fraction(domain) * density``. ``density``
    (scalar or ``(n_cells,)``, t/m3) overrides ``block_model.density``; with neither a
    ``ValueError`` is raised. Cells with zero fraction get 0 t even where density is
    NaN; cells with a positive fraction and NaN density get NaN, so missing density is
    never hidden.

    When ``density`` is not passed and ``block_model.domain_density`` is set (density
    from a per-domain mapping), each requested key uses its own density:
    ``cell_volume * sum_k f_k * rho_k`` over the keys of ``domain`` (every key for
    ``None``). A cell where a requested key has a positive fraction and no density gets
    NaN.
    """
    if density is None and getattr(block_model, 'domain_density', None) is not None:
        return _mapped_cell_tonnes(block_model, domain)
    if density is None:
        density = block_model.density
    if density is None:
        raise ValueError("density is required: call BlockModel.set_density(..., basis=...) "
                         "or pass density= explicitly (there is no default density)")
    fraction = block_model.domain_volume_fraction(domain)
    density = np.broadcast_to(np.asarray(density, dtype=float), fraction.shape)
    with np.errstate(invalid='ignore'):
        tonnes = float(block_model.cell_volume) * fraction * density
    return np.where(fraction > 0, tonnes, 0.)


def _mapped_cell_tonnes(block_model: 'BlockModel', domain) -> np.ndarray:
    """``cell_volume * sum_k f_k rho_k`` over the requested keys, from ``block_model.domain_density``."""
    mapping = block_model.domain_density
    if domain is None:
        keys = list(block_model.volume_fraction)
    else:
        keys = list(domain) if len(domain) and isinstance(domain[0], tuple) else [domain]
    weighted = np.zeros(block_model.n_cells)
    missing = np.zeros(block_model.n_cells, dtype=bool)
    for key in keys:                           # same key resolution as domain_volume_fraction
        if len(key) != 2:
            raise ValueError(f"{key!r} is not a (lith_id, fault_id) domain key")
        key = (int(key[0]), int(key[1]))
        fraction = block_model.volume_fraction.get(key)
        if fraction is None:
            continue
        fraction = np.asarray(fraction, dtype=float)
        rho = mapping.get(key)
        if rho is None or not np.isfinite(rho):
            missing |= fraction > 0
        else:
            weighted += np.where(fraction > 0, fraction * rho, 0.)
    tonnes = float(block_model.cell_volume) * weighted
    tonnes[missing] = np.nan
    return tonnes


@dataclass
class TonnageGrade:
    volume: float                      # m3
    tonnes: float                      # t
    grade: Dict[str, float]            # variable -> tonnage-weighted mean
    content: Dict[str, float]          # variable -> tonnes * grade (grade units x t, unscaled)
    density_basis: str
    metadata: dict = field(default_factory=dict)

    def to_evidence(self) -> List['EvidenceItem']:
        """``T1-4.2(ii)`` (tonnage-weighted grade method and result), ``T1-3.7(i)`` (density), then
        ``T1-3.7(iv)`` (the dry/wet density basis, added to ``REPORT_ITEM_IDS`` at Gate 1)."""
        from gempy_plugins.wip.resource_reporting.contracts import REPORT_ITEM_IDS, EvidenceItem, EvidenceKind

        method_id, density_id, basis_id = REPORT_ITEM_IDS['tonnage.TonnageGrade']
        units = self.metadata.get('units', {})
        return [
            EvidenceItem(method_id, EvidenceKind.TABLE,
                         f"Tonnes and tonnage-weighted grades of {self.metadata.get('n_cells', 'the')} selected cells "
                         f"({', '.join(self.grade) or 'no grade variables'}).",
                         dict(volume_m3=self.volume, tonnes=self.tonnes, grade=dict(self.grade),
                              content=dict(self.content), units=units, weighting='tonnes',
                              domain=self.metadata.get('domain'),
                              tonnes_without_grade=self.metadata.get('tonnes_without_grade', {}))),
            EvidenceItem(density_id, EvidenceKind.PARAMETER,
                         f"Tonnes computed from cell volume, volume fraction and {self.density_basis} density.",
                         dict(density_basis=self.density_basis, density=self.metadata.get('density', {}))),
            EvidenceItem(basis_id, EvidenceKind.PARAMETER,
                         f"Density, and so tonnes, are stated on a {self.density_basis} basis.",
                         dict(density_basis=self.density_basis)),
        ]


@dataclass
class GradeTonnageCurve:
    cutoffs: np.ndarray                # (k,)
    tonnes: np.ndarray                 # (k,) or (n_real, k) for realizations
    grade: np.ndarray                  # (k,) or (n_real, k)
    variable: str
    source: str                        # 'estimate' | 'realizations'
    metadata: dict = field(default_factory=dict)

    def to_evidence(self) -> List['EvidenceItem']:
        """``T1-4.3(i)``: the grade-tonnage table (per-cut-off mean and range over realizations)."""
        from gempy_plugins.wip.resource_reporting.contracts import REPORT_ITEM_IDS, EvidenceItem, EvidenceKind

        payload = dict(variable=self.variable, source=self.source, cutoffs=np.asarray(self.cutoffs),
                       cutoff_rule=self.metadata.get('cutoff_rule'), unit=self.metadata.get('unit'),
                       density_basis=self.metadata.get('density_basis'), domain=self.metadata.get('domain'))
        if self.source == 'realizations':
            tonnes, grade = np.asarray(self.tonnes, dtype=float), np.asarray(self.grade, dtype=float)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)  # all-NaN columns give NaN
                # Tonnes use plain reducers so a NaN (missing density) is never hidden; a grade is
                # NaN only where a realization has no tonnes above the cut-off.
                payload.update(n_realizations=int(tonnes.shape[0]), support=self.metadata.get('support'),
                               tonnes_mean=tonnes.mean(axis=0), tonnes_min=tonnes.min(axis=0),
                               tonnes_max=tonnes.max(axis=0), grade_mean=np.nanmean(grade, axis=0),
                               grade_min=np.nanmin(grade, axis=0), grade_max=np.nanmax(grade, axis=0))
            summary = (f"Grade-tonnage curve of {self.variable} over {tonnes.shape[0]} realizations "
                       f"at {len(self.cutoffs)} cut-offs.")
        else:
            payload.update(tonnes=np.asarray(self.tonnes), grade=np.asarray(self.grade),
                           note=self.metadata.get('note'))
            summary = (f"Grade-tonnage curve of {self.variable} from the estimate at {len(self.cutoffs)} cut-offs "
                       f"(an estimate is smoothed).")
        return [EvidenceItem(REPORT_ITEM_IDS['tonnage.GradeTonnageCurve'][0], EvidenceKind.TABLE, summary, payload)]


def tonnage_grade(block_model: 'BlockModel', mask: np.ndarray, grade: Union[str, Sequence[str]], *,
                  domain: Optional[Union['DomainKey', 'DomainGroup']] = None,
                  density: Optional[Union[float, np.ndarray]] = None,
                  density_basis: Optional[str] = None) -> TonnageGrade:
    """Tonnes and tonnage-weighted grades of the cells in ``mask`` (bool ``(n_cells,)``).

    * Tonnes per cell come from ``cell_tonnes(block_model, domain=, density=)``; total
      tonnes and volume are plain sums, so a NaN density inside the selection gives
      NaN tonnes (never hidden).
    * ``grade[v] = sum(t_i g_i) / sum(t_i)`` over selected cells with positive
      tonnes and a finite grade; ``content[v] = sum(t_i g_i)`` (grade units x t).
      Tonnes of selected cells whose grade is NaN are reported in
      ``metadata['tonnes_without_grade'][v]`` and are not in ``content``.
    * A selected cell with NaN tonnes (positive fraction, NaN density) makes the
      tonnes and every grade and content NaN; ``metadata['n_cells_missing_density']``
      counts such cells.
    * The basis is the ``density_basis`` argument (``'dry'``/``'wet'``), else
      ``block_model.density_basis``; with neither a ``ValueError`` is raised (no
      default basis), also when ``density`` is passed. Pass ``density_basis`` together
      with ``density`` when the block model has no basis. Without ``density``, a
      ``density_basis`` that differs from ``block_model.density_basis`` raises
      ``ValueError`` (the block model's density cannot be relabelled).
    * Grade units are read from ``block_model.metadata['units']`` (``None`` if absent;
      set with ``BlockModel.add_field(..., unit=)``).
    """
    if density_basis is not None and density_basis not in ('dry', 'wet'):
        raise ValueError(f"density_basis must be 'dry' or 'wet', got {density_basis!r}")
    if (density is None and density_basis is not None and block_model.density_basis is not None
            and density_basis != block_model.density_basis):
        raise ValueError(f"density_basis={density_basis!r} differs from the block model's "
                         f"{block_model.density_basis!r} density; pass density= to use another basis")
    basis = density_basis or block_model.density_basis
    if basis is None:
        raise ValueError("density basis is unknown: call BlockModel.set_density(..., basis='dry'|'wet') "
                         "or pass density_basis= with density= (there is no default basis)")
    mask = _cell_mask(block_model, mask)
    variables = [grade] if isinstance(grade, str) else list(grade)
    tonnes_all = cell_tonnes(block_model, domain=domain, density=density)
    fraction = block_model.domain_volume_fraction(domain)
    tonnes = tonnes_all[mask]
    total_tonnes = float(np.sum(tonnes))
    volume = float(block_model.cell_volume * np.sum(fraction[mask]))
    missing_density = int(np.sum(np.isnan(tonnes)))
    grades, content, without = {}, {}, {}
    for variable in variables:
        if missing_density:   # unknown tonnes in the selection: no grade or content is meaningful
            grades[variable] = content[variable] = without[variable] = float('nan')
            continue
        values = _field(block_model, variable)[mask]
        carries = tonnes > 0
        graded = carries & np.isfinite(values)
        ungraded = carries & ~np.isfinite(values)
        without[variable] = float(np.sum(tonnes[ungraded]))
        weight = float(np.sum(tonnes[graded]))
        content[variable] = float(np.sum(tonnes[graded] * values[graded]))
        grades[variable] = content[variable] / weight if weight > 0 else float('nan')
    units = block_model.metadata.get('units', {})
    metadata = dict(n_cells=int(mask.sum()), domain=_domain_record(domain), weighting='tonnes',
                    units={v: units.get(v) for v in variables}, tonnes_without_grade=without,
                    n_cells_missing_density=missing_density,
                    density=dict(origin='argument' if density is not None else 'block_model',
                                 per_domain=density is None and block_model.domain_density is not None,
                                 basis_origin='argument' if density_basis is not None else 'block_model',
                                 block_model=block_model.metadata.get('density', {})))
    return TonnageGrade(volume=volume, tonnes=total_tonnes, grade=grades, content=content,
                        density_basis=basis, metadata=metadata)


def grade_tonnage_curve(block_model: 'BlockModel', mask: np.ndarray, grade: str, cutoffs: Sequence[float], *,
                        realizations: Optional['PropertyRealizations'] = None,
                        domain: Optional[Union['DomainKey', 'DomainGroup']] = None) -> GradeTonnageCurve:
    """Tonnes and grade above each cut-off, from ``block_model.fields[grade]`` or ``realizations``.

    A cell counts at cut-off ``c`` when its grade is finite and ``>= c``. Tonnes are
    ``cell_tonnes(block_model, domain=)`` (``block_model.density`` is required).
    With ``realizations`` (``values`` ``(n_real, n_cells)``) every realization gives
    one curve, so ``tonnes``/``grade`` are ``(n_real, k)`` and ``source='realizations'``;
    otherwise the curve is from the estimate (``source='estimate'``), which is
    smoothed and overstates tonnes above high cut-offs relative to selective units.
    The grade above a cut-off with no tonnes is NaN.

    Realization values are simulated at cell centres (point support) and are used
    here as the grade of the whole cell, without a change of support. Point-support
    values vary more than block averages, so such a curve overstates selectivity
    compared with block-support units; ``metadata['support']`` records
    ``'point (cell centre)'``.
    """
    mask = _cell_mask(block_model, mask)
    cutoffs = np.asarray(cutoffs, dtype=float)
    if cutoffs.ndim != 1 or cutoffs.size == 0 or not np.all(np.isfinite(cutoffs)):
        raise ValueError("cutoffs must be a non-empty 1-D sequence of finite values (no default cut-offs)")
    tonnes = cell_tonnes(block_model, domain=domain)
    if realizations is None:
        values = _field(block_model, grade)[None, :]
        source = 'estimate'
    else:
        values = np.asarray(realizations.values, dtype=float)
        if values.ndim != 2 or values.shape[1] != block_model.n_cells:
            raise ValueError(f"realizations.values has shape {values.shape}; expected (n_real, {block_model.n_cells})")
        source = 'realizations'
    t_out = np.zeros((len(values), len(cutoffs)))
    g_out = np.full((len(values), len(cutoffs)), np.nan)
    for r, row in enumerate(values):
        for k, cutoff in enumerate(cutoffs):
            with np.errstate(invalid='ignore'):
                selected = mask & np.isfinite(row) & (row >= cutoff) & (tonnes != 0)
            t = tonnes[selected]
            t_out[r, k] = np.sum(t)
            if t_out[r, k] > 0:
                g_out[r, k] = np.sum(t * row[selected]) / t_out[r, k]
    units = block_model.metadata.get('units', {})
    metadata = dict(cutoff_rule='grade >= cutoff', weighting='tonnes', unit=units.get(grade),
                    density_basis=block_model.density_basis, domain=_domain_record(domain), n_cells=int(mask.sum()))
    if source == 'estimate':
        metadata['note'] = 'curve from a smoothed estimate, not from simulated selective units'
        t_out, g_out = t_out[0], g_out[0]
    else:
        metadata.update(n_realizations=int(len(values)), seeds=np.asarray(realizations.seeds).tolist(),
                        realization_name=getattr(realizations, 'name', None), support='point (cell centre)',
                        support_note='cell-centre simulated values used as cell grades without a change of '
                                     'support; overstates selectivity compared with block-support units')
    return GradeTonnageCurve(cutoffs=cutoffs, tonnes=t_out, grade=g_out, variable=grade, source=source,
                             metadata=metadata)


def _cell_mask(block_model: 'BlockModel', mask) -> np.ndarray:
    mask = np.asarray(mask)
    if mask.dtype != bool or mask.size != block_model.n_cells:
        raise ValueError(f"mask must be a boolean array with {block_model.n_cells} cells")
    return mask.reshape(-1)


def _field(block_model: 'BlockModel', name: str) -> np.ndarray:
    if name not in block_model.fields:
        raise KeyError(f"BlockModel has no field {name!r}; fields: {sorted(block_model.fields)}")
    return np.asarray(block_model.fields[name], dtype=float).reshape(-1)


def _domain_record(domain):
    if domain is None:
        return 'all'
    keys = list(domain) if len(domain) and isinstance(domain[0], tuple) else [domain]
    return [[int(k[0]), int(k[1])] for k in keys]

