Resource reporting (alpha)
==========================

.. note::

   Alpha. Tested and documented, but the API, outputs and file formats of
   ``gempy_plugins.resource_reporting`` may still change between releases.

Evidence and paperwork helpers for Mineral Resource estimates built with GemPy. The
evidence is organised for a disclosure oriented to the PERC Reporting Standard 2021.
From a computed GemPy model and drillhole data, the package helps you record:

* confidence indicators per cell (kriging variance, slope of regression, kriging
  efficiency, sample and hole counts, distances, drill spacing, simulation CV,
  domain probability and entropy) and panel intervals from realizations
* the share of Inferred material that is extrapolated, and how far (clause 6.7),
  with a figure
* categories proposed from rules the Competent Person (CP) writes down, with the
  rationale, smoothing and overrides recorded
* an economic-extraction test: cut-off, quality specifications for one or more
  products, licence, topography and depletion masks, minimum contiguous volume and a
  constraining shell
* an unrounded resource statement by category, domain, source and product, its
  change since a previous estimate, and a rounded presentation table
* a run record of software versions, parameters and evidence, indexed by Table 1
  item

**This is not a compliance tool.** It supports a CP. It does not replace one.
Classification is the CP's judgement. Cut-offs, classification rules, extrapolation
factors, spacing, density and every other threshold are required inputs. No
defaults are shipped, and every choice is recorded with its basis. The text of the
standard is not reproduced: items are referred to by IDs such as ``T1-4.2(ii)`` or
``C6.7``, with short paraphrases in our own words.

Installation
------------

.. code-block:: bash

   pip install "gempy_plugins[resource-reporting]"            # gempy, gstools, scipy, torch, pandas
   pip install "gempy_plugins[resource-reporting-viz]"        # gempy_viewer, matplotlib, pyvista
   pip install "gempy_plugins[resource-reporting-ensembles]"  # gempy_probability (optional)
   pip install "gempy_plugins[resource-reporting-report]"     # weasyprint, for build_report's PDF (optional)

Importing ``gempy_plugins.resource_reporting`` needs only the core dependencies.
Optional libraries are imported when a function needs them. The guide has a
dependency matrix by workflow step.

Getting started
---------------

.. code-block:: python

    from gempy_plugins.property_estimation.block_model import BlockModel
    from gempy_plugins import resource_reporting as rr
    from gempy_plugins.resource_reporting.run_record import RunRecord
    from gempy_plugins.resource_reporting.standards.perc_2021 import evidence_index, format_statement

    record = RunRecord('My deposit, 2026 estimate')
    record.software_versions()                       # versions of gempy, gempy_engine, gempy_plugins, ...

    bm = BlockModel.from_geo_model(geo_model, supersample=...)
    bm.set_density(..., basis=...)                   # no default density or basis
    indicators = rr.compute_indicators(bm, samples, estimate=...)
    classification = rr.assign_categories(indicators, rr.ClassificationCriteria(...), block_model=bm)
    rpeee = rr.combine(rr.apply_cutoff(bm, rr.CutoffRule(...)), ...)
    statement = rr.build_statement(bm, classification, rpeee, {...}, reference_point=..., density_basis=...)

    for report in (indicators, classification, rpeee, statement, format_statement(statement, sf=...)):
        record.extend(report)
    record.to_json('run_record.json')
    evidence_index(record)                           # Table 1 ID -> evidence recorded

The ``...`` placeholders stand for the CP's choices; the guide has a runnable
sketch with every value labelled. Every report has ``to_evidence()``. ``RunRecord.extend`` collects the evidence
under the item IDs listed in the guide.

Documentation
-------------

* ``docs/resource_reporting_guide.rst``: the user guide. It covers the purpose and
  disclaimer, the dependency matrix, the workflow and a runnable sketch, the
  mapping from Table 1 items and clauses to GemPy functions, what is out of scope,
  conventions, limitations, and how to cite software versions.
* The tutorials: the resource-estimation tutorial series in the GemPy documentation (gallery section
  "Resource estimation and reporting"; ``examples/tutorials/g_resource_estimation`` in the
  ``gempy`` repository). Thirteen step-by-step pages take a synthetic
  copper deposit from drillhole tables to a resource statement, and a standalone page
  covers an industrial mineral with two products. ``examples/tutorial_project.py``
  rebuilds the copper project stage by stage for those pages.
* ``evaluation/RESULTS.md``: how the workflow performs against synthetic truths.
* ``DESIGN.md``: contributor notes, with the shared contracts and conventions
  between modules.

Out of scope
------------

The CP certificate, sampling QA/QC, ESG, permitting and pricing studies, Mineral
Reserves and technical studies, and metal equivalents. The constraining shell is a
screening shape for the extraction test, not a pit design.

Package layout
--------------

* ``contracts.py``: shared types (categories, evidence items, item IDs, statement
  rows, diagnostics key names).
* ``indicators.py``, ``panels.py``, ``spacing.py``, ``extrapolation.py``,
  ``geological_uncertainty.py``: confidence evidence.
* ``classification.py``: categories from CP rules.
* ``rpeee/``: the economic-extraction test (cut-off, quality specifications, shapes,
  constraining shell).
* ``statement.py``: the unrounded resource statement and its comparison with a
  previous one.
* ``run_record.py``, ``plotting.py``: the run record and the figures.
* ``report.py``: ``build_report`` writes a review report from the rounded statement,
  the run record and its figures: Markdown always, HTML when the ``pandoc`` program is
  on the PATH, and PDF from that HTML with ``weasyprint``. Its cover says the tools are
  not a compliance tool, and the generated text is checked for flagged wording.
* ``standards/perc_2021/``: rounding, wording checks, presentation and the Table 1
  item index.
* ``evaluation/``: synthetic-truth evaluation of the workflow.
* The estimation building blocks are in ``gempy_plugins.property_estimation``:
  drillholes, compositing, capping, declustering, normal-score transform,
  realizations, variables and derived quantities, block model, tonnage and
  validation.
