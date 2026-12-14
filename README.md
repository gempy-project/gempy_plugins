# GemPy Plugins

Extra, optional functionality for [GemPy](https://github.com/gempy-project/gempy) that
doesn't live in the core package. Plugins here can depend on extra third-party
libraries, move independently of GemPy's own release cycle, and don't need to meet the
same stability bar as the core repo.

## Installation

```bash
pip install gempy_plugins
```

For development, clone the repo and install it editable into the same environment as
your `gempy` checkout:

```bash
pip install -e .
```

`import gempy_plugins` imports `gempy`, so gempy must already be installed (the package
declares no `install_requires`). Each plugin pulls in its own optional dependencies
through a setuptools extra:

| Extra | Installs | For |
|---|---|---|
| `geological-simulation`, `geological-simulation-viz` | gempy, scipy, torch / matplotlib, pyvista | `property_estimation` geological-coordinate simulation |
| `property-estimation`, `property-estimation-viz` | gempy, gstools, scipy / gempy_viewer, matplotlib, pyvista | `property_estimation` kriging and resource-estimation helpers |
| `topology` | gempy, matplotlib | `topology_analysis` |
| `volume-mesh` | gempy, mmgpy | `volume_mesh` |
| `resource-reporting`, `resource-reporting-viz` | gempy, gstools, scipy, torch, pandas / gempy_viewer, matplotlib, pyvista | `resource_reporting` |
| `resource-reporting-ensembles` | gempy_probability | geological ensembles in `resource_reporting` |
| `dev` | pytest, approvaltests, pytest-approvaltests | test tooling only; combine it with the extras of the plugins under test |

```bash
pip install -e ".[property-estimation,geological-simulation,dev]"
```

## Structure

- **Active plugin directories** (e.g. `kriging/`, `topology_analysis/`) -- actively
  maintained plugins. Each should have its own `tests/` folder with sufficient test
  coverage, and its own `examples/` folder with at least one example.
- **`archive/`** -- stale or outdated code that isn't actively maintained, kept as a
  reference.
- **`resource_reporting/`** (alpha) -- evidence and documentation helpers for preparing
  mineral-resource disclosures (PERC Reporting Standard 2021 oriented), built on
  `property_estimation`. It is not a compliance tool: classification and every
  threshold remain the Competent Person's decision. See
  `gempy_plugins/resource_reporting/README.rst`.
- **`wip/`** -- features still being built out. Expect incomplete functionality and
  breaking changes.
