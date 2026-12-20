def require_pandas():
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("The pandas library is required to use this function.")
    return pd


def require_pooch():
    try:
        import pooch
    except ImportError:
        raise ImportError("The pooch library is required to use this function.")
    return pooch


def require_gempy_legacy():
    try:
        import gempy_legacy
    except ImportError:
        raise ImportError("The gempy_legacy library is required to use this function.")
    return gempy_legacy


def require_gempy_viewer():
    try:
        import gempy_viewer
    except ImportError:
        raise ImportError("The gempy_viewer package is required to run this function.")
    return gempy_viewer


def require_skimage():
    try:
        import skimage
    except ImportError:
        raise ImportError("The skimage package is required to run this function.")
    return skimage


def require_gdal():
    try:
        from osgeo import gdal
    except ImportError:
        raise ImportError("The gdal package is required to run this function.")
    return gdal


def require_flopy():
    try:
        import flopy
    except ImportError:
        raise ImportError("The flopy package is required to run this function.")
    return flopy


def require_sklearn():
    try:
        import sklearn
    except ImportError:
        raise ImportError("The scikit-learn package is required to use this function.")
    return sklearn


def require_gstools():
    try:
        import gstools
    except ImportError:
        raise ImportError("The gstools package is required to use this function.")
    return gstools


def require_torch():
    try:
        import torch
    except ImportError:
        raise ImportError("PyTorch is required for spectral simulation: pip install torch")
    return torch


def require_pyvista():
    try:
        import pyvista
    except ImportError:
        raise ImportError("The pyvista package is required to use this function.")
    return pyvista


def require_mmgpy():
    try:
        import mmgpy
    except ImportError:
        raise ImportError("The mmgpy package (MMG3D) is required to remesh volume meshes: pip install mmgpy")
    return mmgpy




def require_geopandas():
    try:
        import geopandas
    except ImportError:
        raise ImportError("The geopandas package is required to use this function.")
    return geopandas


def require_rasterio():
    try:
        import rasterio
    except ImportError:
        raise ImportError("The rasterio package is required to use this function.")
    return rasterio


def require_shapely():
    try:
        import shapely
    except ImportError:
        raise ImportError("The shapely package is required to use this function.")
    return shapely


def require_matplotlib():
    try:
        import matplotlib
    except ImportError:
        raise ImportError("The matplotlib package is required to use this function.")
    return matplotlib


def require_gempy_probability():
    """Import gempy_probability, the optional producer of geological ensembles.

    gempy_probability pulls in pyro/arviz; a broken install of those can fail with
    errors other than ImportError, so surface any import failure clearly.
    """
    try:
        import gempy_probability
    except ImportError as error:
        raise ImportError("The gempy_probability package is required to use this function: "
                          "pip install gempy_plugins[resource-reporting-ensembles]") from error
    except Exception as error:  # e.g. arviz/matplotlib version mismatch at import time
        raise ImportError(f"gempy_probability is installed but failed to import ({type(error).__name__}: "
                          f"{error}); check its pyro/arviz/matplotlib versions.") from error
    return gempy_probability


def require_subsurface():
    """Import subsurface (``subsurface-terra``), used for drillholes and data exchange."""
    try:
        import subsurface
    except ImportError:
        raise ImportError("The subsurface package (pip install subsurface-terra) is required to use this function.")
    return subsurface
