"""Synthetic-truth evaluation of the resource-reporting workflow (wip).

Builds known synthetic deposits, drills them virtually and measures how well
confidence indicators and intervals track actual errors. Not part of the gallery.
"""
from .drilling import DrillingCampaign, drill_clustered, drill_regular
from .synthetic_truth import SyntheticTruth, make_quality_truth, make_synthetic_truth
from .metrics import (
    MetricsReport, brier_score, central_intervals, compare_grade_tonnage, error_by_category, gaussian_intervals,
    grade_tonnage_arrays, indicator_error_correlation, interval_coverage, monotonicity_check, pool_coverage,
    probability_reliability, reliability_curve, spearman_rank, tonnage_error, wilson_interval,
)

__all__ = ['DrillingCampaign', 'SyntheticTruth', 'drill_clustered', 'drill_regular', 'make_quality_truth',
           'make_synthetic_truth',
           'MetricsReport', 'brier_score', 'central_intervals', 'compare_grade_tonnage', 'error_by_category',
           'gaussian_intervals', 'grade_tonnage_arrays', 'indicator_error_correlation', 'interval_coverage',
           'monotonicity_check', 'pool_coverage', 'probability_reliability', 'reliability_curve', 'spearman_rank',
           'tonnage_error', 'wilson_interval']
