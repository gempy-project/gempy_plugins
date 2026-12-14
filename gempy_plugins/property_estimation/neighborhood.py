"""Moving-neighborhood strategies for restricting which conditioning points feed into a
kriging/simulation query.

GSTools' Krige/SRF classes always solve one global system over whatever `cond_pos`/
`cond_val` they're given -- there's no built-in local/windowed kriging. This module adds
that on top, mirroring the old kriging plugin's 'all'/'n_closest'/'range' neighborhood
modes.
"""
from dataclasses import dataclass
from typing import List, Literal, Optional

import numpy as np


@dataclass
class Neighborhood:
    """A moving-neighborhood strategy.

    Args:
        mode: "all" uses every conditioning point in the domain for every query (global
            kriging/simulation -- a single solve per domain, the default and by far the
            fastest option). "n_closest" uses only the `n` closest conditioning points
            to each query point. "range" uses only conditioning points within `radius`
            of each query point. Both "n_closest" and "range" solve kriging separately
            per query point, so they're much slower than "all" -- that's inherent to
            true moving-neighborhood kriging, not a shortcut worth optimizing away.
        min_samples: If set, a query whose search selects fewer samples (after every
            cap below) gets an empty index array: it should be left unestimated (NaN)
            rather than estimated from too few samples.
        max_per_hole: If set, at most this many samples from any one drillhole, the
            closest first. Needs the samples' ``hole_id`` (passed to
            ``local_neighbor_indices``).
        octants: If set, at most this many samples in each of the eight octants
            around the query. Octants are taken in the model's isometrised frame, so
            they follow the variogram's principal axes; a sample on an axis plane
            counts in the non-negative octant.

    The three extras default to ``None`` (off), which keeps the plain search. They
    apply only to "n_closest" and "range": in "n_closest" the caps are applied
    greedily in order of isometrised distance and the ``n`` closest admissible samples
    are kept; in "range" every admissible sample within ``radius`` is kept. There are
    no default values: the caller chooses them and records them (``to_record``).
    """
    mode: Literal["all", "n_closest", "range"] = "all"
    n: Optional[int] = None
    radius: Optional[float] = None
    min_samples: Optional[int] = None
    max_per_hole: Optional[int] = None
    octants: Optional[int] = None

    def __post_init__(self):
        if self.mode == "n_closest" and self.n is None:
            raise ValueError("Neighborhood(mode='n_closest') requires n.")
        if self.mode == "range" and self.radius is None:
            raise ValueError("Neighborhood(mode='range') requires radius.")
        for name in ("min_samples", "max_per_hole", "octants"):
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"Neighborhood.{name} must be None or a positive integer, got {value!r}.")
            if self.mode == "all":
                raise ValueError(f"Neighborhood.{name} applies only to 'n_closest'/'range' modes; "
                                 "mode='all' uses every sample in the domain.")
        if self.mode == "n_closest" and self.min_samples is not None and self.n is not None and self.min_samples > self.n:
            raise ValueError("Neighborhood.min_samples cannot exceed n in 'n_closest' mode.")

    @property
    def has_extras(self) -> bool:
        """Whether any of ``min_samples``, ``max_per_hole`` or ``octants`` is set."""
        return any(value is not None for value in (self.min_samples, self.max_per_hole, self.octants))

    def to_record(self) -> dict:
        """JSON-friendly record of the search parameters, for the estimate's metadata."""
        return dict(mode=self.mode, n=self.n, radius=None if self.radius is None else float(self.radius),
                    min_samples=self.min_samples, max_per_hole=self.max_per_hole, octants=self.octants)


def local_neighbor_indices(query_xyz: np.ndarray, cond_xyz: np.ndarray, neighborhood: Neighborhood, model, *,
                           hole_id: Optional[np.ndarray] = None) -> List[np.ndarray]:
    """One conditioning-point index array per query point, for 'n_closest'/'range' modes.

    `model` (the same GSTools `CovModel` used for kriging in this domain) is required
    so the search can be anisotropy-aware: raw Euclidean nearest-neighbor search would
    ignore anisotropy/rotation entirely, and for a strongly anisotropic model, "closest"
    in plain distance is not the same as "closest" in the model's actual correlation
    structure (a point far away along the long axis can be more correlated than one
    nearby along the short axis). `model.isometrize(...)` transforms coordinates into a
    space where plain Euclidean distance directly corresponds to the model's own
    covariance, so a KDTree search there is correct regardless of anisotropy/rotation --
    and for an isotropic model, it reduces to a harmless uniform rescaling that leaves
    the neighbor search unchanged.

    Note this also changes what `radius` means in "range" mode: it's a distance in this
    isometrized space, not raw physical distance -- effectively "how many of the
    model's own (main-axis) correlation lengths away", which is consistent regardless
    of direction.

    ``hole_id`` (keyword-only, one entry per conditioning point, e.g.
    ``getattr(samples, 'hole_id', None)``) is needed only by ``max_per_hole``; a
    ``ValueError`` is raised when that cap is set and ``hole_id`` is ``None``. With
    ``min_samples``, queries that cannot reach it get an empty index array. Without
    the extras the result is exactly the plain search.
    """
    from scipy.spatial import cKDTree

    if neighborhood.mode == "all":
        raise ValueError("local_neighbor_indices is only for 'n_closest'/'range' modes.")
    if hole_id is not None:
        hole_id = np.asarray(hole_id)
        if hole_id.shape != (len(cond_xyz),):
            raise ValueError(f"hole_id must have one entry per conditioning point ({len(cond_xyz)}), "
                             f"got shape {hole_id.shape}.")
    if neighborhood.max_per_hole is not None and hole_id is None:
        raise ValueError("Neighborhood.max_per_hole needs the samples' hole_id; pass hole_id= "
                         "(it is None on these samples).")

    query_xyz = np.array(model.isometrize((query_xyz[:, 0], query_xyz[:, 1], query_xyz[:, 2]))).T
    cond_xyz = np.array(model.isometrize((cond_xyz[:, 0], cond_xyz[:, 1], cond_xyz[:, 2]))).T

    tree = cKDTree(cond_xyz)

    if neighborhood.has_extras:
        return _constrained_neighbors(query_xyz, cond_xyz, tree, neighborhood, hole_id)

    if neighborhood.mode == "n_closest":
        n = min(neighborhood.n, len(cond_xyz))
        _, idx = tree.query(query_xyz, k=n)
        idx = np.atleast_2d(idx)
        if n == 1:
            idx = idx.reshape(-1, 1)
        return [row for row in idx]

    if neighborhood.mode == "range":
        idx_lists = tree.query_ball_point(query_xyz, r=neighborhood.radius)
        return [np.array(idx, dtype=int) for idx in idx_lists]

    raise ValueError(f"Unknown neighborhood mode: {neighborhood.mode}")


def _admissible(order: np.ndarray, offsets: np.ndarray, neighborhood: Neighborhood, holes: Optional[np.ndarray],
                limit: Optional[int]) -> np.ndarray:
    """Greedy selection, in the given distance order, under the per-hole and per-octant caps."""
    if neighborhood.max_per_hole is None and neighborhood.octants is None:
        return order if limit is None else order[:limit]
    octant = (offsets >= 0) @ np.array([1, 2, 4]) if neighborhood.octants is not None else None
    per_hole, per_octant, chosen = {}, np.zeros(8, dtype=int), []
    for position, index in enumerate(order):
        if neighborhood.max_per_hole is not None:
            if per_hole.get(holes[index], 0) >= neighborhood.max_per_hole:
                continue
        if octant is not None and per_octant[octant[position]] >= neighborhood.octants:
            continue
        chosen.append(index)
        if neighborhood.max_per_hole is not None:
            per_hole[holes[index]] = per_hole.get(holes[index], 0) + 1
        if octant is not None:
            per_octant[octant[position]] += 1
        if limit is not None and len(chosen) == limit:
            break
    return np.array(chosen, dtype=order.dtype)


def _constrained_neighbors(query_xyz, cond_xyz, tree, neighborhood: Neighborhood,
                           hole_id: Optional[np.ndarray]) -> List[np.ndarray]:
    n_cond = len(cond_xyz)
    capped = neighborhood.max_per_hole is not None or neighborhood.octants is not None
    result = []
    for point in query_xyz:
        if neighborhood.mode == "range":
            order = np.asarray(tree.query_ball_point(point, r=neighborhood.radius), dtype=int)
            order = order[np.argsort(np.linalg.norm(cond_xyz[order] - point, axis=1), kind="stable")]
            chosen = _admissible(order, cond_xyz[order] - point, neighborhood, hole_id, None)
        elif neighborhood.mode == "n_closest":
            limit = min(neighborhood.n, n_cond)
            k = limit
            while True:
                # Grow the candidate list until the caps leave `limit` samples or every sample is ranked.
                _, order = tree.query(point, k=k)
                order = np.atleast_1d(order).astype(int)
                chosen = _admissible(order, cond_xyz[order] - point, neighborhood, hole_id, limit)
                if not capped or len(chosen) == limit or k == n_cond:
                    break
                k = min(2 * k, n_cond)
        else:
            raise ValueError(f"Unknown neighborhood mode: {neighborhood.mode}")
        if neighborhood.min_samples is not None and len(chosen) < neighborhood.min_samples:
            chosen = np.empty(0, dtype=int)
        result.append(chosen)
    return result


def neighborhood_counts(neighbor_idx_list: List[np.ndarray], hole_id: Optional[np.ndarray] = None):
    """C6 ``n_samples`` and ``n_holes`` per query: samples the search selected and their distinct holes.

    Returns two float arrays shaped ``(n_queries,)``; ``n_holes`` is NaN without
    ``hole_id``.
    """
    n_samples = np.array([len(idx) for idx in neighbor_idx_list], dtype=float)
    if hole_id is None:
        return n_samples, np.full(len(neighbor_idx_list), np.nan)
    hole_id = np.asarray(hole_id)
    n_holes = np.array([len(np.unique(hole_id[np.asarray(idx, dtype=int)])) for idx in neighbor_idx_list], dtype=float)
    return n_samples, n_holes
