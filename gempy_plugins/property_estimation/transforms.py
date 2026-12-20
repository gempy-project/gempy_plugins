"""Normal-score transform for skewed grades (Wave 0 stub; owner: A3).

Contract: ``NormalScoreTransform.fit(values, weights)`` builds a weighted (declustering
weights) empirical CDF; ``forward`` maps property values to standard normal scores;
``back`` maps scores to property values. ``back(forward(x)) == x`` at the data values;
tails are extrapolated as recorded in ``tails``. Simulate in normal-score space and
back-transform each realization; never back-transform a kriged mean naively.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np


@dataclass
class NormalScoreTransform:
    """Fitted transform table.

    Args:
        values: sorted unique data values ``(m,)`` (property units).
        scores: matching normal scores ``(m,)``.
        weights: weight attached to each table value (sums to 1).
        tails: ``(lower, upper)`` property-unit bounds used for tail extrapolation,
            supplied by the user or the data minimum/maximum (recorded in metadata).
    """
    values: np.ndarray
    scores: np.ndarray
    weights: np.ndarray
    tails: Tuple[float, float]
    metadata: dict = field(default_factory=dict)

    @classmethod
    def fit(cls, values: np.ndarray, weights: Optional[np.ndarray] = None, *,
            tails: Optional[Tuple[float, float]] = None) -> 'NormalScoreTransform':
        raise NotImplementedError("Wave 1 (A3)")

    def forward(self, values: np.ndarray) -> np.ndarray:
        raise NotImplementedError("Wave 1 (A3)")

    def back(self, scores: np.ndarray) -> np.ndarray:
        raise NotImplementedError("Wave 1 (A3)")

    def to_dict(self) -> dict:
        raise NotImplementedError("Wave 1 (A3)")
