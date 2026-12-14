"""Virtual drilling of a synthetic truth (Wave 0 stub; owner: E1).

Contract: returns ``property_estimation.drillholes.DrillholeSamples`` with true values
sampled along holes at ``sample_length`` intervals, logged domains from the truth
model, and contacts (for re-interpolating geology from drillholes only).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional, Tuple

import numpy as np

if TYPE_CHECKING:
    from gempy_plugins.property_estimation.drillholes import DrillholeSamples
    from .synthetic_truth import SyntheticTruth


@dataclass
class DrillingCampaign:
    samples: 'DrillholeSamples'
    collars: np.ndarray                     # (n_holes, 3)
    contacts: dict                          # surface name -> (n, 3) contact points
    pattern: str                            # 'regular' | 'clustered'
    spacing: Optional[float]                # m (regular patterns)
    seed: int
    metadata: dict = field(default_factory=dict)


def drill_regular(truth: 'SyntheticTruth', spacing: float, *, sample_length: float, seed: int,
                  azimuth: float, dip: float, jitter: float) -> DrillingCampaign:
    """Regular grid of holes at ``spacing`` (m), jittered by ``jitter`` (m)."""
    raise NotImplementedError("Wave 1 (E1)")


def drill_clustered(truth: 'SyntheticTruth', n_holes: int, *, n_clusters: int, cluster_radius: float,
                    sample_length: float, seed: int, azimuth: float, dip: float) -> DrillingCampaign:
    raise NotImplementedError("Wave 1 (E1)")
