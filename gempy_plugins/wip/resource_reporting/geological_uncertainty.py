"""Geological-domain ensembles (Wave 0 stub; owner: B3).

Contract C5 (``contracts.DomainEnsembleLike``): a plain ``(n_realizations, n_cells)``
lith array (and optional fault array) in flat grid order. gempy_probability is one
optional producer (``require_gempy_probability``). Perturbed ensembles must honour
logged contacts; how sample domains are treated per realization is an explicit,
recorded option (``sample_domains='reassign'`` or ``'logged'``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, List, Optional, Sequence, Union

import numpy as np

from .contracts import EvidenceItem

if TYPE_CHECKING:
    import gempy as gp
    from gempy_plugins.property_estimation.domains import DomainGroup, DomainKey


@dataclass
class DomainEnsemble:
    lith: np.ndarray                       # int (n_realizations, n_cells)
    fault: Optional[np.ndarray] = None     # int (n_realizations, n_cells) or None
    metadata: dict = field(default_factory=dict)

    @property
    def n_realizations(self) -> int:
        return int(self.lith.shape[0])

    @property
    def n_cells(self) -> int:
        return int(self.lith.shape[1])

    def probability(self, group: Union['DomainKey', 'DomainGroup', int]) -> np.ndarray:
        """Per-cell frequency ``(n_cells,)`` of a domain key/group (or a bare lith id)."""
        raise NotImplementedError("Wave 1 (B3)")

    def entropy(self) -> np.ndarray:
        """Per-cell information entropy (natural log) of lith frequencies ``(n_cells,)``."""
        raise NotImplementedError("Wave 1 (B3)")

    @classmethod
    def from_lith_blocks(cls, lith_blocks: Sequence[np.ndarray], fault_blocks: Optional[Sequence[np.ndarray]] = None,
                         *, metadata: Optional[dict] = None) -> 'DomainEnsemble':
        raise NotImplementedError("Wave 1 (B3)")

    def to_evidence(self) -> List[EvidenceItem]:
        raise NotImplementedError("Wave 1 (B3)")


def run_perturbed_ensemble(geo_model: 'gp.data.GeoModel', perturb_fn: Callable[['gp.data.GeoModel', np.random.Generator], None],
                           n_realizations: int, *, seed: int, sample_domains: str) -> DomainEnsemble:
    """Recompute ``geo_model`` ``n_realizations`` times after ``perturb_fn(model_copy, rng)``."""
    raise NotImplementedError("Wave 1 (B3)")


def from_gempy_probability(lith_samples: np.ndarray, *, metadata: Optional[dict] = None) -> DomainEnsemble:
    """Adapter for lith blocks produced via gempy_probability (optional dependency)."""
    raise NotImplementedError("Wave 1 (B3)")
