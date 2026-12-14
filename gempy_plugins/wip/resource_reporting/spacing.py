"""Drill spacing measures (wip; owner: B2).

Contract: spacing is measured between distinct holes (collars or pierce points of a
reference surface), in m, with the method recorded. ``local_spacing`` returns a
per-cell array (C6 key ``local_spacing``).

Not a compliance tool: these are measurements. Whether a spacing supports geological
and grade continuity, and which spacing is "nominal" for a disclosure, remain the
Competent Person's decision. Nothing here carries a default threshold.

One point per hole
------------------
``nominal_spacing`` and ``local_spacing`` take one point per hole, ``(n_holes, 3)``.
Choose the point with care:

* **Collars** suit vertical holes. Fans drilled from one pad share a collar, which
  makes the holes coincide; ``nominal_spacing`` rejects coincident points.
* **Pierce points** of a reference surface (for example the roof of the mineralised
  domain) measure the spacing where it matters for inclined or fanned holes.
  ``hole_reference_points(samples, point='top', mask=in_domain)`` approximates the
  pierce point of the domain roof by the shallowest sample inside the domain of each
  hole (a sample midpoint, not the exact contact).

``plane`` projects the points before measuring: ``'xy'`` (plan view, usual for
vertical drilling), ``'xz'``, ``'yz'`` or ``None`` for 3-D distances.

Methods of ``nominal_spacing``
------------------------------
* ``'nearest_neighbour_median'`` / ``'nearest_neighbour_mean'``: median or mean of the
  distance from each hole to its nearest other hole. On a rectangular ``sx x sy``
  pattern this gives ``min(sx, sy)``; on a staggered pattern it gives the shortest
  diagonal.
* ``'voronoi_area'`` (needs ``plane``): median of ``sqrt(area)`` of the Voronoi cells of
  the interior holes, i.e. the cells that are bounded and whose vertices all lie inside
  the convex hull of the holes. Edge holes are excluded because their cells are
  unbounded or cut by the hull. On a rectangular ``sx x sy`` pattern this gives
  ``sqrt(sx * sy)``. At least one interior hole is required.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, List, Optional, Tuple

import numpy as np

from .contracts import REPORT_ITEM_IDS, EvidenceItem, EvidenceKind

if TYPE_CHECKING:
    from gempy_plugins.property_estimation.block_model import BlockModel

__all__ = ['SpacingResult', 'nominal_spacing', 'local_spacing', 'hole_reference_points', 'SPACING_METHODS',
           'PLANES']

SPACING_METHODS: Tuple[str, ...] = ('nearest_neighbour_median', 'nearest_neighbour_mean', 'voronoi_area')
PLANES = {'xy': (0, 1), 'xz': (0, 2), 'yz': (1, 2), None: (0, 1, 2)}
REFERENCE_POINTS: Tuple[str, ...] = ('top', 'bottom', 'mean')


@dataclass
class SpacingResult:
    method: str                    # e.g. 'nearest_neighbour_median', 'voronoi_area'
    nominal_spacing: float         # m
    per_hole: np.ndarray           # (n_holes,) nearest distinct-hole distance (m)
    metadata: dict = field(default_factory=dict)

    def to_evidence(self) -> List[EvidenceItem]:
        per_hole = np.asarray(self.per_hole, dtype=float)
        if 'plane' not in self.metadata:
            view = 'projection not recorded'
        else:
            plane = self.metadata['plane']
            view = '3-D distances' if plane is None else f"the {plane} projection"
        payload = dict(
            method=self.method, nominal_spacing_m=float(self.nominal_spacing), n_holes=int(per_hole.size),
            per_hole_nearest_m=dict(min=float(per_hole.min()), median=float(np.median(per_hole)),
                                    max=float(per_hole.max())) if per_hole.size else None,
            metadata=dict(self.metadata),
        )
        return [EvidenceItem(
            REPORT_ITEM_IDS['spacing.SpacingResult'][0], EvidenceKind.DIAGNOSTIC,
            f"Drill spacing of {self.nominal_spacing:.4g} m measured between {per_hole.size} holes "
            f"({self.method}, {view}).",
            payload,
        )]


def _project(xyz: np.ndarray, plane: Optional[str], what: str) -> np.ndarray:
    if plane not in PLANES:
        raise ValueError(f"plane must be one of {list(PLANES)}, got {plane!r}")
    xyz = np.asarray(xyz, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"{what} must have shape (n, 3), got {xyz.shape}")
    if not np.isfinite(xyz).all():
        raise ValueError(f"{what} contains non-finite coordinates")
    return xyz[:, PLANES[plane]]


def _interior_voronoi_sizes(points: np.ndarray) -> np.ndarray:
    """``sqrt(area)`` of the bounded Voronoi cells whose vertices lie inside the hull."""
    from scipy.spatial import ConvexHull, Delaunay, QhullError, Voronoi

    try:
        voronoi = Voronoi(points)
        hull = Delaunay(points)
    except QhullError as error:
        raise ValueError("voronoi_area needs hole points that span an area (they are collinear)") from error
    sizes = []
    for point_index, region_index in enumerate(voronoi.point_region):
        region = voronoi.regions[region_index]
        if not region or -1 in region:
            continue
        vertices = voronoi.vertices[region]
        if (hull.find_simplex(vertices) < 0).any():
            continue
        sizes.append(np.sqrt(ConvexHull(vertices).volume))   # 2-D hull 'volume' is the area
    return np.asarray(sizes, dtype=float)


def nominal_spacing(hole_xyz: np.ndarray, *, method: str, plane: Optional[str] = None) -> SpacingResult:
    """Nominal spacing of holes from one point per hole ``(n_holes, 3)``.

    ``plane`` (``'xy'``, ``'xz'``, ``'yz'`` or ``None`` for 3-D) selects the projection.
    ``method`` is one of ``SPACING_METHODS`` (see the module docstring); it is required.
    Coincident hole points raise ``ValueError`` (use pierce points for fans).
    """
    from scipy.spatial import cKDTree

    if method not in SPACING_METHODS:
        raise ValueError(f"method must be one of {list(SPACING_METHODS)}, got {method!r}")
    points = _project(hole_xyz, plane, 'hole_xyz')
    if len(points) < 2:
        raise ValueError("at least two holes are needed to measure a spacing")
    distances, _ = cKDTree(points).query(points, k=2)
    per_hole = distances[:, 1]
    if (per_hole == 0).any():
        raise ValueError(f"{int((per_hole == 0).sum())} hole points coincide with another hole; pass one distinct "
                         f"point per hole (pierce points of a reference surface instead of shared collars)")
    metadata: dict = dict(plane=plane, n_holes=int(len(points)), point_dimension=int(points.shape[1]))
    if method == 'nearest_neighbour_median':
        value = float(np.median(per_hole))
    elif method == 'nearest_neighbour_mean':
        value = float(np.mean(per_hole))
    else:
        if plane is None:
            raise ValueError("method='voronoi_area' needs a projection plane ('xy', 'xz' or 'yz')")
        sizes = _interior_voronoi_sizes(points)
        if sizes.size == 0:
            raise ValueError("method='voronoi_area' found no interior hole (a bounded Voronoi cell inside the "
                             "convex hull of the holes); use a nearest-neighbour method")
        value = float(np.median(sizes))
        metadata.update(n_interior_holes=int(sizes.size), interior_cell_size_m=dict(
            min=float(sizes.min()), median=value, max=float(sizes.max())))
    return SpacingResult(method=method, nominal_spacing=value, per_hole=per_hole, metadata=metadata)


def local_spacing(block_model: 'BlockModel', hole_xyz: np.ndarray, *, n_holes: int,
                  plane: Optional[str] = None) -> np.ndarray:
    """Per-cell local spacing (m): mean distance to the ``n_holes`` nearest distinct holes.

    Distances are measured from the cell centres in the ``plane`` projection. When
    ``block_model.volume_fraction`` is populated, cells with no modelled material get
    NaN (C6 convention); otherwise every cell gets a value. ``n_holes`` is required and
    must not exceed the number of holes.

    This is a cell-to-hole distance, not a hole-to-hole spacing, so it is not on the
    same scale as ``nominal_spacing``: on a square hole grid of spacing ``s`` with
    ``n_holes=4`` it is about ``0.7 s`` to ``0.75 s``, never ``s``. Rules that compare
    it with a spacing must account for that.
    """
    from scipy.spatial import cKDTree

    points = _project(hole_xyz, plane, 'hole_xyz')
    if isinstance(n_holes, bool) or not isinstance(n_holes, (int, np.integer)) or n_holes < 1:
        raise ValueError(f"n_holes must be a positive integer, got {n_holes!r}")
    if n_holes > len(points):
        raise ValueError(f"n_holes={n_holes} exceeds the {len(points)} holes supplied")
    cells = _project(block_model.cell_centers, plane, 'block_model.cell_centers')
    distances, _ = cKDTree(points).query(cells, k=int(n_holes))
    distances = np.asarray(distances, dtype=float).reshape(len(cells), int(n_holes))
    spacing = distances.mean(axis=1)
    if block_model.volume_fraction:
        spacing = np.where(block_model.domain_volume_fraction(None) > 0, spacing, np.nan)
    return spacing


def _sample_xyz(samples: Any) -> np.ndarray:
    xyz = getattr(samples, 'xyz', None)
    if xyz is None:
        xyz = np.column_stack([np.asarray(samples.x, float), np.asarray(samples.y, float),
                               np.asarray(samples.z, float)])
    return np.asarray(xyz, dtype=float)


def hole_reference_points(samples: Any, *, point: str, mask: Optional[np.ndarray] = None
                          ) -> Tuple[np.ndarray, np.ndarray]:
    """One point per hole from per-sample coordinates, grouped by ``samples.hole_id``.

    ``samples`` is any object with ``xyz`` (or ``x``, ``y``, ``z``) and a ``hole_id``
    array (``ConditioningData``; the field is read with ``getattr`` and ``ValueError``
    is raised when it is ``None``). ``point`` is required: ``'top'`` (highest sample,
    the collar end for down-holes), ``'bottom'`` (lowest sample) or ``'mean'``
    (centroid). ``mask`` (bool per sample) restricts the samples first, e.g. to those
    inside a domain: ``point='top'`` then approximates the pierce point of the domain
    roof. Holes without a selected sample are dropped. Returns
    ``(hole_ids, xyz (n_holes, 3))`` with hole ids in sorted order.
    """
    if point not in REFERENCE_POINTS:
        raise ValueError(f"point must be one of {list(REFERENCE_POINTS)}, got {point!r}")
    hole_id = getattr(samples, 'hole_id', None)
    if hole_id is None:
        raise ValueError("samples.hole_id is required to group samples by hole; build the samples with "
                         "ConditioningData(..., hole_id=ids) (or DrillholeSamples) before calling "
                         "hole_reference_points")
    xyz = _sample_xyz(samples)
    hole_id = np.asarray(hole_id)
    if hole_id.shape != (len(xyz),):
        raise ValueError(f"hole_id has shape {hole_id.shape}, expected ({len(xyz)},)")
    if mask is not None:
        mask = np.asarray(mask)
        if mask.shape != (len(xyz),) or mask.dtype != bool:
            raise ValueError(f"mask must be a boolean array of shape ({len(xyz)},)")
        xyz, hole_id = xyz[mask], hole_id[mask]
    ids, inverse = np.unique(hole_id, return_inverse=True)
    out = np.empty((len(ids), 3), dtype=float)
    for index in range(len(ids)):
        members = xyz[inverse == index]
        if point == 'top':
            out[index] = members[np.argmax(members[:, 2])]
        elif point == 'bottom':
            out[index] = members[np.argmin(members[:, 2])]
        else:
            out[index] = members.mean(axis=0)
    return ids, out
