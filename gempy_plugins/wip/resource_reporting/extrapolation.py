"""Extrapolation disclosure support (clause 6.7) (wip; owner: B2).

Not a compliance tool. The standard does not define "nominal sampling spacing" or
"extrapolated", so the basis is always explicit and recorded, and the Competent Person
chooses every parameter:

* ``basis='distance'``: a cell is extrapolated when its distance to the nearest sample
  exceeds ``factor * nominal_spacing`` (Euclidean, or variogram-isometrised when a
  ``metric`` callable is supplied). The comparison is strict (``>``).
* ``basis='hull'``: a cell is extrapolated when it lies outside the convex hull of the
  samples (no buffer). Samples that do not span a volume (a single hole, or holes in
  one vertical plane) have a hull of zero volume, so every cell of the mask is counted
  as extrapolated; ``metadata['hull_degenerate']`` records this.

Cells are tested at their centres. ``metric`` orientation (frozen, DESIGN.md "Metric
callables"): it maps lag vectors shaped ``(n, 3)`` to isometrised lags shaped
``(n, 3)``. GSTools ``isometrize`` takes ``(dim, n)``, so wrap it as
``lambda lags: model.isometrize(np.asarray(lags).T).T``. A linear metric (such as the
GSTools one, a rotation and rescaling) is detected on probe lags and evaluated through
a KD-tree on mapped coordinates; any other callable is evaluated on every cell-sample
lag in chunks. ``metadata['metric_evaluation']`` records which path ran. Isometrised
distances are in m along the major axis of the metric (GSTools rescales to the major
range), and ``factor * nominal_spacing`` is compared with them in the same units.

Proportions are reported by tonnes (and volume) of the given mask, which should be
the Inferred cells after the economic-extraction test; the function does not check
what the mask holds. Tonnes come from ``property_estimation.tonnage.cell_tonnes``
(all modelled material with ``domain=None``, else only the given domain key or group);
without a density (``density`` argument or
``block_model.density``) a ``ValueError`` is raised, and so is a NaN density on a mask
cell with modelled material. ``factor`` and ``nominal_spacing`` are required; there
are no defaults. Evidence: ``C6.7`` and ``T1-4.2(ii)`` (``contracts.REPORT_ITEM_IDS``).
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Union

import numpy as np

from .contracts import CATEGORY_ORDER, REPORT_ITEM_IDS, Category, EvidenceItem, EvidenceKind

if TYPE_CHECKING:
    from gempy_plugins.property_estimation.block_model import BlockModel
    from gempy_plugins.property_estimation.domains import DomainGroup, DomainKey

__all__ = ['ExtrapolationReport', 'assess_extrapolation', 'max_distance_by_category', 'nearest_sample_distance',
           'BASES']

BASES = ('distance', 'hull')
_PAIRWISE_CHUNK_LAGS = 2_000_000       # memory knob for the pairwise metric path (not a threshold)
_LINEARITY_RTOL = 1e-9                 # numerical tolerance of the linear-metric probe (not a threshold)

Metric = Callable[[np.ndarray], np.ndarray]


@dataclass
class ExtrapolationReport:
    basis: str                       # 'distance' | 'hull'
    basis_text: str                  # plain-language statement of the basis used
    factor: Optional[float]
    nominal_spacing: Optional[float]  # m
    max_distance: float              # m, largest nearest-sample distance in the mask
    proportion_tonnes: float         # extrapolated tonnes / mask tonnes
    proportion_volume: float
    extrapolated_mask: np.ndarray    # bool (n_cells,)
    metadata: dict = field(default_factory=dict)

    def to_evidence(self) -> List[EvidenceItem]:
        clause_item, method_item = REPORT_ITEM_IDS['extrapolation.ExtrapolationReport']
        meta = self.metadata
        share = ('undefined (the supplied mask holds no tonnes)' if not math.isfinite(self.proportion_tonnes)
                 else f"{100. * self.proportion_tonnes:.1f}%")
        clause_payload = dict(
            basis=self.basis, basis_text=self.basis_text, factor=self.factor, nominal_spacing_m=self.nominal_spacing,
            threshold_distance_m=meta.get('threshold_distance_m'), proportion_tonnes=self.proportion_tonnes,
            proportion_volume=self.proportion_volume, mask_tonnes=meta.get('mask_tonnes'),
            extrapolated_tonnes=meta.get('extrapolated_tonnes'), mask_volume_m3=meta.get('mask_volume_m3'),
            extrapolated_volume_m3=meta.get('extrapolated_volume_m3'), n_mask_cells=meta.get('n_mask_cells'),
            n_extrapolated_cells=meta.get('n_extrapolated_cells'), max_distance_m=self.max_distance,
            max_distance_extrapolated_m=meta.get('max_distance_extrapolated_m'),
            density_source=meta.get('density_source'), density_basis=meta.get('density_basis'),
            domain=meta.get('domain'),
        )
        if self.basis == 'hull':
            clause_payload['hull_degenerate'] = meta.get('hull_degenerate')
        method_payload = dict(
            max_distance_m=self.max_distance, distance=meta.get('distance'),
            metric_evaluation=meta.get('metric_evaluation'), basis=self.basis, factor=self.factor,
            nominal_spacing_m=self.nominal_spacing, threshold_distance_m=meta.get('threshold_distance_m'),
            spacing_method=meta.get('spacing_method'), n_samples=meta.get('n_samples'),
            cell_test=meta.get('cell_test'),
        )
        return [
            EvidenceItem(clause_item, EvidenceKind.DIAGNOSTIC,
                         f"{share} of the tonnes in the supplied mask are extrapolated on the "
                         f"'{self.basis}' basis.", clause_payload),
            EvidenceItem(method_item, EvidenceKind.PARAMETER,
                         f"Largest nearest-sample distance in the supplied mask is {self.max_distance:.4g} m "
                         f"({meta.get('distance', 'euclidean')}).", method_payload),
        ]


# ---------------------------------------------------------------------------
# distances
# ---------------------------------------------------------------------------

def _as_xyz(array, what: str) -> np.ndarray:
    array = np.asarray(array, dtype=float)
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"{what} must have shape (n, 3), got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{what} contains non-finite coordinates")
    return array


def _apply_metric(metric: Metric, lags: np.ndarray) -> np.ndarray:
    mapped = np.asarray(metric(lags), dtype=float)
    if mapped.shape != lags.shape:
        raise ValueError(f"metric must map lags of shape (n, 3) to (n, 3); got {mapped.shape} for {lags.shape}. "
                         f"Wrap GSTools as lambda lags: model.isometrize(np.asarray(lags).T).T")
    return mapped


def _linear_metric_matrix(metric: Metric, probes: np.ndarray) -> Optional[np.ndarray]:
    """Return ``A`` with ``metric(lags) == lags @ A`` when the metric is linear on ``probes``, else None."""
    matrix = _apply_metric(metric, np.eye(3))
    mapped = _apply_metric(metric, probes)
    expected = probes @ matrix
    scale = max(float(np.abs(mapped).max(initial=0.)), float(np.abs(expected).max(initial=0.)), 1.)
    if np.allclose(mapped, expected, rtol=_LINEARITY_RTOL, atol=_LINEARITY_RTOL * scale):
        return matrix
    return None


def _probe_lags(points: np.ndarray, samples: np.ndarray) -> np.ndarray:
    scale = float(np.ptp(np.vstack([points, samples]), axis=0).max(initial=0.)) or 1.
    fixed = np.array([[1., 2., 3.], [-2., .5, 1.], [.3, -4., 2.], [5., -1., -3.]]) * scale
    actual = points[:: max(1, len(points) // 8)][:8, None, :] - samples[None, : 8, :]
    return np.vstack([fixed, actual.reshape(-1, 3)])


def _nearest_distance(points: np.ndarray, samples: np.ndarray, metric: Optional[Metric]):
    from scipy.spatial import cKDTree

    if metric is None:
        return cKDTree(samples).query(points, k=1)[0], 'kd_tree'
    if len(points) == 0:
        return np.zeros(0), 'none'
    matrix = _linear_metric_matrix(metric, _probe_lags(points, samples))
    if matrix is not None:
        return cKDTree(samples @ matrix).query(points @ matrix, k=1)[0], 'linear_map'
    chunk = max(1, _PAIRWISE_CHUNK_LAGS // len(samples))
    out = np.empty(len(points), dtype=float)
    for start in range(0, len(points), chunk):
        block = points[start:start + chunk]
        lags = (block[:, None, :] - samples[None, :, :]).reshape(-1, 3)
        norms = np.linalg.norm(_apply_metric(metric, lags), axis=1).reshape(len(block), len(samples))
        out[start:start + chunk] = norms.min(axis=1)
    return out, 'pairwise'


def nearest_sample_distance(points: np.ndarray, sample_xyz: np.ndarray, *,
                            metric: Optional[Metric] = None) -> np.ndarray:
    """Distance (m) from each point ``(n, 3)`` to its nearest sample ``(n_samples, 3)``.

    Euclidean without ``metric``; with it, the norm of the isometrised lag (see the
    module docstring for the orientation and the GSTools wrapper).
    """
    points = _as_xyz(points, 'points')
    samples = _as_xyz(sample_xyz, 'sample_xyz')
    if len(samples) == 0:
        raise ValueError("at least one sample is required")
    return _nearest_distance(points, samples, metric)[0]


# ---------------------------------------------------------------------------
# assessment
# ---------------------------------------------------------------------------

def _positive(value, name: str) -> float:
    if value is None or isinstance(value, bool):
        raise ValueError(f"{name} is required for basis='distance' (there is no default)")
    value = float(value)
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return value


def _inside_hull(points: np.ndarray, samples: np.ndarray):
    """Bool per point (inside or on the convex hull), and whether the hull is degenerate."""
    from scipy.spatial import Delaunay, QhullError

    if len(samples) < 4 or np.linalg.matrix_rank(samples - samples.mean(axis=0)) < 3:
        return np.zeros(len(points), dtype=bool), True
    try:
        triangulation = Delaunay(samples)
    except QhullError:
        return np.zeros(len(points), dtype=bool), True
    return triangulation.find_simplex(points) >= 0, False


def _domain_record(domain) -> Union[str, List[List[int]]]:
    """``'all'`` for ``domain=None``, else the domain key(s) as ``[[lith, fault], ...]`` (as in tonnage)."""
    if domain is None:
        return 'all'
    keys = list(domain) if len(domain) and isinstance(domain[0], tuple) else [domain]
    return [[int(k[0]), int(k[1])] for k in keys]


def assess_extrapolation(block_model: 'BlockModel', sample_xyz: np.ndarray, mask: np.ndarray, *, basis: str,
                         nominal_spacing: Optional[float], factor: Optional[float],
                         metric: Optional[Callable[[np.ndarray], np.ndarray]] = None,
                         density: Optional[Union[float, np.ndarray]] = None,
                         domain: Optional[Union['DomainKey', 'DomainGroup']] = None) -> ExtrapolationReport:
    """Assess extrapolation of ``mask`` cells beyond the samples.

    ``nominal_spacing`` and ``factor`` are required for ``basis='distance'`` (pass
    ``None`` explicitly for ``basis='hull'``). ``metric`` maps lag vectors ``(n, 3)``
    to isometrised lags ``(n, 3)`` (see the module docstring for the GSTools wrapper).
    ``density`` (scalar or ``(n_cells,)`` t/m3) overrides ``block_model.density`` as in
    ``tonnage.cell_tonnes``. ``domain`` (a domain key or group, keyword-only, added at
    Gate 1) is passed to ``cell_tonnes`` and to the volume fraction, so with
    supersampled fractions a mask meant for one domain counts only that domain's tonnes
    and volume in boundary cells; ``None`` counts all modelled material.

    ``nominal_spacing`` may also be a ``spacing.SpacingResult``; its value is used and
    its method recorded. ``mask`` is bool ``(n_cells,)``. The returned
    ``extrapolated_mask`` is True only on mask cells. ``max_distance`` is the largest
    nearest-sample distance over the mask cells, on either basis;
    ``metadata['max_distance_extrapolated_m']`` is the largest over the extrapolated
    cells only (NaN when none is extrapolated). An empty mask, or one with zero tonnes,
    gives NaN proportions.
    """
    from gempy_plugins.property_estimation.tonnage import cell_tonnes

    if basis not in BASES:
        raise ValueError(f"basis must be one of {list(BASES)}, got {basis!r}")
    n_cells = block_model.n_cells
    mask = np.asarray(mask)
    if mask.shape != (n_cells,) or mask.dtype != bool:
        raise ValueError(f"mask must be a boolean array of shape ({n_cells},), got {mask.dtype} {mask.shape}")
    samples = _as_xyz(sample_xyz, 'sample_xyz')
    if len(samples) == 0:
        raise ValueError("at least one sample is required")
    centers = _as_xyz(block_model.cell_centers, 'block_model.cell_centers')
    if len(centers) != n_cells:
        raise ValueError(f"block_model.cell_centers has {len(centers)} rows, expected {n_cells}")

    spacing_method = getattr(nominal_spacing, 'method', None)
    nominal_spacing = getattr(nominal_spacing, 'nominal_spacing', nominal_spacing)
    if basis == 'distance':
        nominal_spacing = _positive(nominal_spacing, 'nominal_spacing')
        factor = _positive(factor, 'factor')
    elif nominal_spacing is not None or factor is not None:
        raise ValueError("basis='hull' uses no spacing: pass nominal_spacing=None and factor=None explicitly")

    density_source = 'argument' if density is not None else 'block_model'
    tonnes = cell_tonnes(block_model, domain=domain, density=density)   # raises without a density
    fraction = block_model.domain_volume_fraction(domain)
    volume = float(block_model.cell_volume) * fraction
    missing = mask & np.isnan(tonnes)
    if missing.any():
        raise ValueError(f"density is NaN on {int(missing.sum())} mask cells with modelled material; "
                         f"missing density is not filled in")

    distances, evaluation = _nearest_distance(centers[mask], samples, metric)
    metadata: dict = dict(n_samples=int(len(samples)), n_mask_cells=int(mask.sum()), cell_test='cell centre',
                          distance='euclidean' if metric is None else 'variogram-isometrised',
                          metric_evaluation=evaluation, density_source=density_source,
                          density_basis=getattr(block_model, 'density_basis', None), spacing_method=spacing_method,
                          threshold_distance_m=None, domain=_domain_record(domain))
    extrapolated = np.zeros(n_cells, dtype=bool)
    distance_words = 'Euclidean distance' if metric is None else 'variogram-isometrised distance (m along the major axis)'
    if basis == 'distance':
        threshold = factor * nominal_spacing
        extrapolated[np.flatnonzero(mask)[distances > threshold]] = True
        metadata['threshold_distance_m'] = threshold
        basis_text = (f"A cell of the supplied mask is counted as extrapolated when the {distance_words} from its "
                      f"centre to the nearest of {len(samples)} samples exceeds factor {factor:g} x nominal spacing "
                      f"{nominal_spacing:g} m = {threshold:g} m.")
    else:
        inside, degenerate = _inside_hull(centers[mask], samples)
        extrapolated[np.flatnonzero(mask)[~inside]] = True
        metadata['hull_degenerate'] = degenerate
        basis_text = (f"A cell of the supplied mask is counted as extrapolated when its centre lies outside the "
                      f"convex hull of the {len(samples)} samples (no buffer).")
        if degenerate:
            basis_text += (" The samples do not span a volume, so the hull is empty and every cell is counted as "
                           "extrapolated.")
            warnings.warn("samples do not span a volume (fewer than 4 points or coplanar): the convex hull is "
                          "degenerate and every mask cell is counted as extrapolated", stacklevel=2)
        if metric is not None:
            basis_text += " The hull is built in model coordinates; the metric only affects the reported distances."

    mask_tonnes = float(tonnes[mask].sum())
    extrapolated_tonnes = float(tonnes[extrapolated].sum())
    mask_volume = float(volume[mask].sum())
    extrapolated_volume = float(volume[extrapolated].sum())
    if mask_tonnes == 0:
        warnings.warn("the supplied mask holds no tonnes: extrapolated proportions are NaN", stacklevel=2)
    extrapolated_in_mask = extrapolated[np.flatnonzero(mask)]
    metadata.update(mask_tonnes=mask_tonnes, extrapolated_tonnes=extrapolated_tonnes, mask_volume_m3=mask_volume,
                    extrapolated_volume_m3=extrapolated_volume, n_extrapolated_cells=int(extrapolated.sum()),
                    max_distance_extrapolated_m=(float(distances[extrapolated_in_mask].max())
                                                 if extrapolated_in_mask.any() else float('nan')))
    return ExtrapolationReport(
        basis=basis, basis_text=basis_text, factor=factor, nominal_spacing=nominal_spacing,
        max_distance=float(distances.max()) if distances.size else float('nan'),
        proportion_tonnes=extrapolated_tonnes / mask_tonnes if mask_tonnes > 0 else float('nan'),
        proportion_volume=extrapolated_volume / mask_volume if mask_volume > 0 else float('nan'),
        extrapolated_mask=extrapolated, metadata=metadata,
    )


def max_distance_by_category(block_model: 'BlockModel', sample_xyz: np.ndarray, category: np.ndarray, *,
                             metric: Optional[Callable[[np.ndarray], np.ndarray]] = None) -> dict:
    """Largest nearest-sample distance (m) for each ``Category`` present in ``category``.

    ``category`` is an integer array ``(n_cells,)`` of ``Category.code`` values (C7).
    Returns ``{Category: distance}`` in ``CATEGORY_ORDER``. Every cell with a code is
    counted, so ``UNCLASSIFIED`` includes cells outside the modelled material.
    """
    category = np.asarray(category)
    if category.shape != (block_model.n_cells,) or not np.issubdtype(category.dtype, np.integer):
        raise ValueError(f"category must be an integer array of shape ({block_model.n_cells},)")
    codes = {c.code for c in CATEGORY_ORDER}
    if not np.isin(category, list(codes)).all():
        raise ValueError("category contains values that are not Category codes")
    distances = nearest_sample_distance(block_model.cell_centers, sample_xyz, metric=metric)
    result: Dict[Category, float] = {}
    for cat in CATEGORY_ORDER:
        selected = category == cat.code
        if selected.any():
            result[cat] = float(distances[selected].max())
    return result
