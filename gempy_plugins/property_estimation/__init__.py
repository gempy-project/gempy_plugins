"""Geological property estimation for GemPy models.

Only the core-dependency modules added for resource reporting (drillholes,
compositing, capping, normal-score transform, realizations) are re-exported here, so
``import gempy_plugins.property_estimation`` pulls in no optional dependency (gstools,
pandas, pyvista, matplotlib). Import ``kriging``, ``simulation``, ``plotting`` and the
other modules from their own submodules.
"""
from gempy_plugins.property_estimation.capping import CappingReport, cap, capping_diagnostics, weighted_quantile
from gempy_plugins.property_estimation.compositing import CompositingReport, composite
from gempy_plugins.property_estimation.drillholes import DrillholeSamples, desurvey, positions_along_hole
from gempy_plugins.property_estimation.realizations import PropertyRealizations, spawn_unit_seeds
from gempy_plugins.property_estimation.transforms import NormalScoreTransform

__all__ = ['CappingReport', 'CompositingReport', 'DrillholeSamples', 'NormalScoreTransform', 'PropertyRealizations',
           'cap', 'capping_diagnostics', 'composite', 'desurvey', 'positions_along_hole', 'spawn_unit_seeds',
           'weighted_quantile']
