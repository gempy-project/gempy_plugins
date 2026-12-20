"""Ensembles of property realizations on the full grid (owner: A3).

Contract C4 (see ``wip/resource_reporting/DESIGN.md``):

* ``values``: float array ``(n_realizations, n_cells)`` in property units (already
  back-transformed), flat full regular grid in ``regular_grid.values`` order (C order
  over ``resolution``), ``NaN`` outside populated domains.
* ``domain_keys``: populated ``(lith_id, fault_id)`` keys.
* ``seeds``: int array ``(n_realizations,)``. For draws from
  ``ConditionalGaussianField`` realization ``r`` of a run with base seed ``s`` is keyed
  by ``(s, component, r)``; store ``seeds[r] = s`` and ``metadata['realization_index']``.
* ``transform``: the ``NormalScoreTransform`` used to back-transform (or ``None``).
* Active embedding nodes are scattered to cells with
  ``full[embedding.node_indices] = active_values`` (C3).
* Several units: embeddings are per unit, so build one ``PropertyRealizations`` per
  unit with ``from_conditional_gaussian`` and merge them with ``combine``. Draw each
  unit with its own base seed (e.g. from ``np.random.SeedSequence(master).spawn``) so
  units never share a random stream. ``simulate(seed=...)`` takes an integer, so turn
  the spawned sequences into integers first; ``spawn_unit_seeds`` does that.

A cell is *populated* in an ensemble when it is not NaN in at least one realization.
The summary helpers (``mean``, ``variance``, ``quantile``, ``probability_above``) return
NaN for cells that are NaN in every realization.

The dataclass constructor does not validate, so it stays cheap for direct construction
(see the Wave 1 cross-package rule); the classmethods validate their inputs.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Optional, Sequence

import numpy as np

if TYPE_CHECKING:
    from gempy_plugins.property_estimation.domains import DomainKey
    from gempy_plugins.property_estimation.kriging import PropertyField
    from gempy_plugins.property_estimation.transforms import NormalScoreTransform


def spawn_unit_seeds(master_seed: int, n_units: int) -> List[int]:
    """Independent integer base seeds, one per unit, from one master seed.

    Uses ``np.random.SeedSequence(master_seed).spawn(n_units)`` and turns each child
    into a non-negative 63-bit integer that ``simulate(seed=...)`` accepts. Record
    ``master_seed`` next to the result; the mapping is deterministic.
    """
    if int(n_units) < 1:
        raise ValueError("n_units must be a positive integer")
    children = np.random.SeedSequence(master_seed).spawn(int(n_units))
    return [int(child.generate_state(1, dtype=np.uint64)[0] >> np.uint64(1)) for child in children]


@dataclass
class PropertyRealizations:
    values: np.ndarray
    domain_keys: List['DomainKey']
    seeds: np.ndarray
    transform: Optional['NormalScoreTransform'] = None
    metadata: dict = field(default_factory=dict)
    name: Optional[str] = None

    @property
    def n_realizations(self) -> int:
        return int(self.values.shape[0])

    @property
    def n_cells(self) -> int:
        return int(self.values.shape[1])

    # ------------------------------------------------------------ construction

    @classmethod
    def from_conditional_gaussian(cls, realizations, *, n_cells: int, transform: Optional['NormalScoreTransform'] = None,
                                  name: Optional[str] = None) -> 'PropertyRealizations':
        """Adapt ``gaussian_fields.ConditionalGaussianRealizations`` (or ``GaussianRealizations``).

        Scatters active-node values to ``n_cells`` with ``embedding.node_indices``,
        back-transforms with ``transform`` when given and copies seed metadata.

        The latent draws are converted to float64 and back-transformed node by node
        (when ``transform`` is given, the field must have been simulated in normal-score
        space, i.e. conditioned on ``transform.forward(data)`` with zero mean and unit
        variance; that is the caller's choice and is not checked). ``seeds`` holds the
        run's base seed for every realization, ``metadata['realization_index']`` the
        realization numbers ``realization_start + arange(n)`` (so batches from
        ``iter_simulate`` keep their place in the run) and ``metadata['source']`` a copy
        of the simulator metadata.

        Raises:
            ValueError: if the run's metadata has no ``seed``, the embedding has no
                ``domain_keys`` metadata, or ``n_cells`` does not match the embedding grid.
        """
        from gempy_plugins.property_estimation.block_model import scatter_active_nodes

        embedding = realizations.embedding
        source = dict(getattr(realizations, 'metadata', None) or {})
        if source.get('seed') is None:
            raise ValueError("realizations.metadata has no 'seed'; cannot record the base seed")
        domains = (getattr(embedding, 'metadata', None) or {}).get('domain_keys')
        if not domains:
            raise ValueError("PropertyRealizations requires GemPy domain_keys metadata on the embedding")
        n_cells = int(n_cells)
        node_indices = np.asarray(embedding.node_indices)
        grid_shape = getattr(embedding, 'grid_shape', None)
        if grid_shape is not None and int(np.prod(grid_shape)) != n_cells:
            raise ValueError(f"n_cells={n_cells} does not match the embedding grid {tuple(grid_shape)}")
        if len(node_indices) and (node_indices.min() < 0 or node_indices.max() >= n_cells):
            raise ValueError("embedding.node_indices fall outside n_cells")

        latent = realizations.values
        if hasattr(latent, 'detach'):
            latent = latent.detach().cpu().numpy()
        latent = np.asarray(latent, dtype=float)
        if latent.ndim != 2:
            raise ValueError("realizations.values must be shaped (n_realizations, n_active)")
        active = transform.back(latent) if transform is not None else latent
        values = scatter_active_nodes(active, node_indices, n_cells).astype(float, copy=False)

        n_real = latent.shape[0]
        start = int(getattr(realizations, 'realization_start', 0) or 0)
        seed = int(source['seed'])
        metadata = dict(source_type=type(realizations).__name__, realization_index=list(range(start, start + n_real)),
                        n_active=int(len(node_indices)), back_transformed=transform is not None,
                        source=source)
        return cls(values, [tuple(int(v) for v in key) for key in domains], np.full(n_real, seed, dtype=np.int64),
                   transform, metadata, name)

    @classmethod
    def combine(cls, parts: Sequence['PropertyRealizations'], *, name: Optional[str] = None) -> 'PropertyRealizations':
        """Merge per-unit ensembles into one.

        Every part must have the same ``n_realizations`` and ``n_cells``, and their
        populated (non-NaN) cells must be disjoint (``ValueError`` otherwise).
        Realization ``r`` of the result is realization ``r`` of every part.
        ``domain_keys`` is the union of the parts' keys. ``seeds`` is the first part's;
        ``metadata['part_seeds']`` lists ``{'domain_keys': [...], 'seeds': [...]}`` per
        part, in order. ``transform`` is ``None`` (parts are already back-transformed);
        the per-part transforms are recorded in ``metadata['part_transforms']`` by repr.

        A part's populated cells are those that are non-NaN in at least one of its
        realizations. ``part_seeds`` entries also carry the part's
        ``realization_index`` when it has one. ``name`` defaults to the parts' common
        name, if they share one.
        """
        parts = list(parts)
        if not parts:
            raise ValueError("combine needs at least one part")
        shapes = {np.shape(part.values) for part in parts}
        if len(shapes) != 1 or len(next(iter(shapes))) != 2:
            raise ValueError(f"parts must share n_realizations and n_cells, got shapes {sorted(shapes)}")
        n_real, n_cells = next(iter(shapes))
        for part in parts:
            if np.shape(part.seeds) != (n_real,):
                raise ValueError("every part needs seeds shaped (n_realizations,)")

        values = np.full((n_real, n_cells), np.nan)
        owner = np.full(n_cells, -1)
        keys, part_seeds = [], []
        for index, part in enumerate(parts):
            part_values = np.asarray(part.values, dtype=float)
            populated = ~np.isnan(part_values).all(axis=0)
            clash = populated & (owner >= 0)
            if clash.any():
                raise ValueError(f"part {index} overlaps part {int(owner[clash][0])} in {int(clash.sum())} populated cells")
            owner[populated] = index
            values[:, populated] = part_values[:, populated]
            part_keys = [tuple(int(v) for v in key) for key in part.domain_keys]
            keys += [key for key in part_keys if key not in keys]
            entry = dict(domain_keys=part_keys, seeds=[int(s) for s in np.asarray(part.seeds)])
            if 'realization_index' in part.metadata:
                entry['realization_index'] = [int(i) for i in part.metadata['realization_index']]
            part_seeds.append(entry)

        names = {part.name for part in parts}
        if name is None and len(names) == 1:
            name = next(iter(names))
        metadata = dict(combined_parts=len(parts), part_seeds=part_seeds,
                        part_transforms=[repr(part.transform) for part in parts])
        if 'realization_index' in part_seeds[0]:
            metadata['realization_index'] = list(part_seeds[0]['realization_index'])
        return cls(values, keys, np.array(parts[0].seeds, dtype=np.int64, copy=True), None, metadata, name)

    # ------------------------------------------------------------------ summaries

    def _populated(self) -> np.ndarray:
        return ~np.isnan(self.values).all(axis=0)

    def mean(self) -> np.ndarray:
        """E-type estimate ``(n_cells,)``."""
        values = np.asarray(self.values, dtype=float)
        present = ~np.isnan(values)
        count = present.sum(axis=0)
        total = np.where(present, values, 0.).sum(axis=0)
        with np.errstate(invalid='ignore', divide='ignore'):
            return np.where(count > 0, total / np.maximum(count, 1), np.nan)

    def variance(self, *, ddof: int = 1) -> np.ndarray:
        """Per-cell variance over realizations ``(n_cells,)``.

        ``ddof`` is the delta degrees of freedom (1 gives the unbiased sample variance).
        NaN where a cell has ``ddof`` or fewer non-NaN realizations.
        """
        values = np.asarray(self.values, dtype=float)
        present = ~np.isnan(values)
        count = present.sum(axis=0)
        centred = np.where(present, values - self.mean(), 0.)
        with np.errstate(invalid='ignore', divide='ignore'):
            return np.where(count > ddof, (centred ** 2).sum(axis=0) / np.maximum(count - ddof, 1), np.nan)

    def quantile(self, q: Sequence[float]) -> np.ndarray:
        """Per-cell quantiles ``(len(q), n_cells)``.

        ``q`` holds probabilities in [0, 1]; a scalar is treated as a one-element
        sequence. NaN realizations are ignored per cell.
        """
        q = np.atleast_1d(np.asarray(q, dtype=float))
        if q.ndim != 1 or np.any(~np.isfinite(q)) or np.any((q < 0) | (q > 1)):
            raise ValueError("q must be probabilities in [0, 1]")
        out = np.full((len(q), self.n_cells), np.nan)
        populated = self._populated()
        if populated.any():
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                out[:, populated] = np.nanquantile(np.asarray(self.values, dtype=float)[:, populated], q, axis=0)
        return out

    def probability_above(self, threshold: float, *, inclusive: bool = False) -> np.ndarray:
        """Per-cell fraction of realizations above ``threshold`` ``(n_cells,)``.

        ``threshold`` (property units) is required: there is no default cut-off. With
        ``inclusive`` the comparison is ``>=``. The fraction is over the cell's non-NaN
        realizations; NaN for unpopulated cells.
        """
        threshold = float(threshold)
        if not np.isfinite(threshold):
            raise ValueError("threshold must be finite")
        values = np.asarray(self.values, dtype=float)
        present = ~np.isnan(values)
        with np.errstate(invalid='ignore'):
            hit = (values >= threshold) if inclusive else (values > threshold)
        count = present.sum(axis=0)
        with np.errstate(invalid='ignore', divide='ignore'):
            return np.where(count > 0, (hit & present).sum(axis=0) / np.maximum(count, 1), np.nan)

    def to_property_field(self, realization: int, resolution) -> 'PropertyField':
        """One realization reshaped to ``resolution`` as a ``PropertyField`` (variance NaN)."""
        from gempy_plugins.property_estimation.kriging import PropertyField

        if not isinstance(realization, (int, np.integer)) or not 0 <= realization < self.n_realizations:
            raise IndexError(f"realization must be an integer in [0, {self.n_realizations})")
        resolution = tuple(int(v) for v in resolution)
        if int(np.prod(resolution)) != self.n_cells:
            raise ValueError(f"resolution {resolution} does not hold {self.n_cells} cells")
        values = np.asarray(self.values[realization], dtype=float).reshape(resolution).copy()
        return PropertyField(values, np.full(resolution, np.nan), [tuple(key) for key in self.domain_keys],
                             name=self.name)
