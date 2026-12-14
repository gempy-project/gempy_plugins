"""Ensembles of property realizations on the full grid (Wave 0 stub; owner: A3).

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
  units never share a random stream.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Optional, Sequence

import numpy as np

if TYPE_CHECKING:
    from gempy_plugins.property_estimation.domains import DomainKey
    from gempy_plugins.property_estimation.kriging import PropertyField
    from gempy_plugins.property_estimation.transforms import NormalScoreTransform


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

    @classmethod
    def from_conditional_gaussian(cls, realizations, *, n_cells: int, transform: Optional['NormalScoreTransform'] = None,
                                  name: Optional[str] = None) -> 'PropertyRealizations':
        """Adapt ``gaussian_fields.ConditionalGaussianRealizations`` (or ``GaussianRealizations``).

        Scatters active-node values to ``n_cells`` with ``embedding.node_indices``,
        back-transforms with ``transform`` when given and copies seed metadata.
        """
        raise NotImplementedError("Wave 1 (A3)")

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
        """
        raise NotImplementedError("Wave 1 (A3)")

    def mean(self) -> np.ndarray:
        """E-type estimate ``(n_cells,)``."""
        raise NotImplementedError("Wave 1 (A3)")

    def quantile(self, q: Sequence[float]) -> np.ndarray:
        """Per-cell quantiles ``(len(q), n_cells)``."""
        raise NotImplementedError("Wave 1 (A3)")

    def to_property_field(self, realization: int, resolution) -> 'PropertyField':
        """One realization reshaped to ``resolution`` as a ``PropertyField`` (variance NaN)."""
        raise NotImplementedError("Wave 1 (A3)")
