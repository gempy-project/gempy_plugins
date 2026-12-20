import gempy  # noqa: F401  (plugins assume gempy, and with it torch and scipy, is loaded)

# The plugin's own version, not gempy's: run records cite it as software evidence.
# Installed metadata comes first because the generated ``_version.py`` can be stale in a
# source checkout; it is only the fallback for an uninstalled tree.
try:
    from importlib.metadata import PackageNotFoundError, version as _dist_version

    __version__ = _dist_version("gempy_plugins")
except PackageNotFoundError:  # pragma: no cover - source tree that was never installed
    try:
        from ._version import __version__
    except ImportError:
        __version__ = "unknown"
