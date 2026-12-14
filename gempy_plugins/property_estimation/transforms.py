"""Normal-score transform for skewed grades (owner: A3).

Contract: ``NormalScoreTransform.fit(values, weights)`` builds a weighted (declustering
weights) empirical CDF; ``forward`` maps property values to standard normal scores;
``back`` maps scores to property values. ``back(forward(x)) == x`` at the data values;
tails are extrapolated as recorded in ``tails``. Simulate in normal-score space and
back-transform each realization; never back-transform a kriged mean naively.

How the table is built
----------------------

* **Weights.** ``weights`` are declustering weights (not kriging weights), one per
  datum, finite and non-negative with a positive sum; ``None`` means equal weights. They
  are normalised to sum to 1.
* **Ties.** Equal data values are merged into one table entry whose weight is the sum
  of their weights, so every copy of a tied value gets the same score. The tie handling
  is deterministic (no random despiking); a large spike of equal values (for example
  detection-limit grades) therefore gives a score distribution with a spike, and the
  scores of the data are not exactly standard normal.
* **Zero weights.** Unique values whose summed weight is 0 do not enter the CDF and are
  left out of the table. They still map consistently: ``forward``/``back`` interpolate
  between their neighbours and the round trip is the identity for them too.
* **Plotting position.** Table value ``k`` with weight ``w_k`` gets the cumulative
  probability at the middle of its step, ``p_k = sum_{j<k} w_j + w_k / 2``, and the
  score ``ndtri(p_k)``. ``p_k`` is never 0 or 1, so every data score is finite.

Interior and tails
------------------

* Between the smallest and largest table values both directions are piecewise linear
  through the same knots ``(values, scores)``, so they are exact inverses of each other
  (identity at the data values).
* **Tails** ``(lower, upper)`` are property-unit bounds. By default they are the data
  minimum and maximum (``metadata['tails_source'] == 'data'``): ``back`` then clamps
  scores below the first or above the last knot to the data minimum or maximum, and
  ``forward`` rejects values outside the data range. This never invents values beyond
  the data, but it understates the upper tail of skewed grades; set ``tails`` explicitly
  when realizations should reach beyond the data. The choice of bounds is the user's;
  there is no built-in bound.
* With user bounds the tails are linear in cumulative probability
  (``metadata['tail_model'] == 'linear_in_probability'``): below the first knot the
  value goes linearly from ``lower`` at probability 0 to ``values[0]`` at ``p_0``; above
  the last knot from ``values[-1]`` at ``p_{m-1}`` to ``upper`` at probability 1.
  ``forward`` and ``back`` are inverses there as well; ``back(-inf) == lower`` and
  ``back(+inf) == upper``.
* ``forward`` returns ``-inf``/``+inf`` exactly at a bound that lies beyond the first or
  last table value: a user bound outside the data, or a default bound set by a
  zero-weight datum at the data minimum or maximum. Such scores cannot condition a
  Gaussian field; fit with wider explicit tails to get finite scores for them.
* NaN maps to NaN in both directions.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np

_TAIL_MODEL = 'linear_in_probability'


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

    # ------------------------------------------------------------------ fitting

    @classmethod
    def fit(cls, values: np.ndarray, weights: Optional[np.ndarray] = None, *,
            tails: Optional[Tuple[float, float]] = None) -> 'NormalScoreTransform':
        """Fit the weighted empirical CDF of ``values`` (see the module docstring).

        Args:
            values: data values ``(n,)`` in property units, finite.
            weights: declustering weights ``(n,)``, finite and non-negative with a
                positive sum, or ``None`` for equal weights.
            tails: ``(lower, upper)`` bounds with ``lower <= min(values)`` and
                ``upper >= max(values)``, or ``None`` for the data minimum/maximum.

        Raises:
            ValueError: on empty or non-finite input, bad weights or bounds that do not
                bracket the data.
        """
        from scipy.special import ndtri

        data = np.asarray(values, dtype=float).ravel()
        if data.size == 0:
            raise ValueError("values must contain at least one datum")
        if not np.isfinite(data).all():
            raise ValueError("values must be finite")
        weighted = weights is not None
        if weighted:
            raw = np.asarray(weights, dtype=float).ravel()
            if raw.shape != data.shape:
                raise ValueError(f"weights must have one entry per value ({data.size}), got {raw.size}")
            if not np.isfinite(raw).all() or np.any(raw < 0):
                raise ValueError("weights must be finite and non-negative")
            if not raw.sum() > 0:
                raise ValueError("weights must have a positive sum")
        else:
            raw = np.ones_like(data)

        unique, inverse = np.unique(data, return_inverse=True)
        merged = np.bincount(inverse.ravel(), weights=raw, minlength=len(unique))
        keep = merged > 0
        table_values, table_weights = unique[keep], merged[keep] / merged[keep].sum()
        cumulative = np.cumsum(table_weights)
        cumulative /= cumulative[-1]
        probabilities = np.clip(cumulative - table_weights / 2, np.finfo(float).tiny, 1 - np.finfo(float).epsneg)
        scores = ndtri(probabilities)
        if np.any(np.diff(scores) <= 0) or not np.isfinite(scores).all():
            raise ValueError("weights are too uneven to give strictly increasing finite scores")

        data_min, data_max = float(data.min()), float(data.max())
        if tails is None:
            lower, upper, source = data_min, data_max, 'data'
        else:
            lower, upper = (float(bound) for bound in tails)
            if not (np.isfinite(lower) and np.isfinite(upper)):
                raise ValueError("tails must be finite")
            if lower > data_min or upper < data_max:
                raise ValueError(f"tails {tuple(tails)} must bracket the data range [{data_min}, {data_max}]")
            source = 'user'

        metadata = dict(method='weighted_normal_score', weighted=bool(weighted), n_data=int(data.size),
                        n_table=int(len(table_values)), n_tied_data=int(data.size - len(unique)),
                        n_zero_weight_values=int((~keep).sum()), ties='merged_summed_weights',
                        plotting_position='step_midpoint', tails_source=source, tail_model=_TAIL_MODEL,
                        data_min=data_min, data_max=data_max)
        return cls(table_values, scores, table_weights, (lower, upper), metadata)

    # --------------------------------------------------------------- transforms

    def forward(self, values: np.ndarray) -> np.ndarray:
        """Property values to normal scores (same shape; NaN stays NaN).

        Raises:
            ValueError: for values outside ``tails``.
        """
        from scipy.special import ndtri

        values = np.asarray(values, dtype=float)
        out = np.full(values.shape, np.nan)
        finite = ~np.isnan(values)
        lower, upper = self.tails
        v = values[finite]
        if np.any(v < lower) or np.any(v > upper):
            raise ValueError(f"values outside the transform tails [{lower}, {upper}]; "
                             "fit with wider explicit tails to transform them")
        u, s = self.values, self.scores
        result = np.interp(v, u, s)
        below, above = v < u[0], v > u[-1]
        if below.any():
            p0 = _ndtr(s[0])
            result[below] = ndtri(p0 * (v[below] - lower) / (u[0] - lower))
        if above.any():
            q_last = _ndtr(-s[-1])
            result[above] = -ndtri(q_last * (upper - v[above]) / (upper - u[-1]))
        out[finite] = result
        return out

    def back(self, scores: np.ndarray) -> np.ndarray:
        """Normal scores to property values (same shape; NaN stays NaN).

        Scores beyond the table are extrapolated with the recorded tail model and
        never leave ``tails``.
        """
        scores = np.asarray(scores, dtype=float)
        out = np.full(scores.shape, np.nan)
        finite = ~np.isnan(scores)
        lower, upper = self.tails
        y = scores[finite]
        u, s = self.values, self.scores
        result = np.interp(y, s, u)
        below, above = y < s[0], y > s[-1]
        if below.any():
            result[below] = lower + (u[0] - lower) * (_ndtr(y[below]) / _ndtr(s[0]))
        if above.any():
            result[above] = upper - (upper - u[-1]) * (_ndtr(-y[above]) / _ndtr(-s[-1]))
        out[finite] = np.clip(result, lower, upper)
        return out

    # ------------------------------------------------------------- persistence

    def to_dict(self) -> dict:
        """JSON-friendly dict (plain lists and floats); inverse of ``from_dict``."""
        return dict(values=[float(v) for v in self.values], scores=[float(v) for v in self.scores],
                    weights=[float(v) for v in self.weights], tails=[float(v) for v in self.tails],
                    metadata=dict(self.metadata))

    @classmethod
    def from_dict(cls, data: dict) -> 'NormalScoreTransform':
        """Rebuild a transform written by ``to_dict``."""
        return cls(np.asarray(data['values'], dtype=float), np.asarray(data['scores'], dtype=float),
                   np.asarray(data['weights'], dtype=float), tuple(float(v) for v in data['tails']),
                   dict(data.get('metadata', {})))

    def __repr__(self) -> str:
        return (f"NormalScoreTransform(n_table={len(self.values)}, "
                f"range=({float(self.values[0]):.6g}, {float(self.values[-1]):.6g}), "
                f"tails=({float(self.tails[0]):.6g}, {float(self.tails[1]):.6g}), "
                f"tails_source={self.metadata.get('tails_source')!r}, "
                f"weighted={self.metadata.get('weighted')!r})")


def _ndtr(x):
    from scipy.special import ndtr
    return ndtr(x)
