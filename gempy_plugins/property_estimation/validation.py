"""Estimate validation: swaths, global mean, cross-validation (Wave 0 stub; owner: A4).

Contract: results carry plain arrays (no plotting); plotting lives in
``wip/resource_reporting/plotting.py``. Cross-validation leaves out one whole hole at
a time when ``by='hole'`` (requires ``ConditioningData.hole_id``, C1). Until A1 lands,
read it as ``getattr(samples, 'hole_id', None)`` and raise ``ValueError`` when
``by='hole'`` and it is ``None`` (DESIGN.md "Wave 1 cross-package rule"). Evidence
items: ``T1-4.2(v)`` (``contracts.REPORT_ITEM_IDS``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, List, Optional

import numpy as np

if TYPE_CHECKING:
    from gempy_plugins.property_estimation.block_model import BlockModel
    from gempy_plugins.property_estimation.conditioning_data import ConditioningData
    from gempy_plugins.wip.resource_reporting.contracts import EvidenceItem


@dataclass
class SwathResult:
    axis: int                      # 0=x, 1=y, 2=z
    centers: np.ndarray            # (k,) swath centres (m)
    estimate_mean: np.ndarray      # (k,) volume/tonnage-weighted estimate per swath
    sample_mean: np.ndarray        # (k,) (declustered) sample mean per swath, NaN if empty
    n_samples: np.ndarray          # (k,)
    metadata: dict = field(default_factory=dict)


@dataclass
class GlobalMeanCheck:
    estimate_mean: float
    declustered_mean: float
    relative_difference: float
    metadata: dict = field(default_factory=dict)

    def to_evidence(self) -> List['EvidenceItem']:
        raise NotImplementedError("Wave 1 (A4)")


@dataclass
class CrossValidationResult:
    observed: np.ndarray
    estimated: np.ndarray
    variance: np.ndarray
    group: np.ndarray              # hole id (or sample index) left out
    metadata: dict = field(default_factory=dict)

    def to_evidence(self) -> List['EvidenceItem']:
        raise NotImplementedError("Wave 1 (A4)")


def swath(block_model: 'BlockModel', samples: 'ConditioningData', variable: str, *, axis: int, width: float,
          mask: Optional[np.ndarray] = None, sample_weights: Optional[np.ndarray] = None) -> SwathResult:
    raise NotImplementedError("Wave 1 (A4)")


def global_mean_check(block_model: 'BlockModel', variable: str, declustered_mean: float, *,
                      mask: Optional[np.ndarray] = None) -> GlobalMeanCheck:
    raise NotImplementedError("Wave 1 (A4)")


def cross_validate(samples: 'ConditioningData', estimator: Callable[['ConditioningData', np.ndarray], tuple], *,
                   by: str = 'hole') -> CrossValidationResult:
    """``estimator(training_data, query_xyz) -> (values, variance)``; ``by`` is ``'hole'`` or ``'sample'``."""
    raise NotImplementedError("Wave 1 (A4)")
