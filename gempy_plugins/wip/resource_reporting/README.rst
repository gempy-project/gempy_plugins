Resource reporting (wip)
========================

.. warning::

   Work in progress. APIs, outputs and file formats are unstable and may change
   without deprecation.

Evidence and documentation helpers for preparing mineral-resource disclosures from
GemPy models, with a profile oriented to the PERC Reporting Standard 2021. They cover:

* confidence indicators
* extrapolation support (clause 6.7)
* a run record of software and parameters
* an economic-extraction test (cut-off, quality specifications, a constraining shell)
* an unrounded resource statement
* an index of evidence by Table 1 item

**This is not a compliance tool.** Whether a disclosure meets a reporting standard is
the Competent Person's decision. Classification, cut-offs, extrapolation factors,
spacing, density and every other threshold are explicit user inputs. No defaults are
shipped, and every choice is recorded with its rationale. The text of the standard is
not reproduced: Table 1 items are referenced by IDs such as ``T1-4.2(ii)``, with short
paraphrases.

Installation
------------

.. code-block:: bash

   pip install "gempy_plugins[resource-reporting]"            # gempy, gstools, scipy, pandas
   pip install "gempy_plugins[resource-reporting-viz]"        # matplotlib, pyvista
   pip install "gempy_plugins[resource-reporting-ensembles]"  # gempy_probability (optional)

Importing ``gempy_plugins.wip.resource_reporting`` needs only the core dependencies.
Optional libraries are imported when a function needs them.

Layout
------

* ``contracts.py``: frozen shared types (categories, evidence items, item IDs,
  statement rows, diagnostics key names). See ``DESIGN.md``.
* ``run_record.py``, ``extrapolation.py``, ``spacing.py``,
  ``geological_uncertainty.py``: evidence producers.
* ``standards/perc_2021/``: rounding, wording checks and the Table 1 item index.
* ``evaluation/``: synthetic-truth evaluation of the workflow.
* Estimation building blocks live in ``gempy_plugins.property_estimation``
  (drillholes, compositing, capping, declustering, normal-score transform,
  realizations, block model, tonnage, validation).

Design notes, the contract definitions (C1-C12) and the Wave 0 spike findings are in
``DESIGN.md``.
