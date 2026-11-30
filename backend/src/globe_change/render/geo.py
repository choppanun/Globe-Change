"""Reprojection to WGS84 for display, and changed-area accounting."""

import numpy as np
import rioxarray  # noqa: F401  (registers the .rio accessor)
import xarray as xr
from numpy.typing import NDArray
from rasterio.enums import Resampling

from globe_change.detectors.base import DECREASE, INCREASE


def to_wgs84(
    rgba: NDArray[np.uint8], like: xr.DataArray
) -> tuple[NDArray[np.uint8], tuple[float, float, float, float]]:
    """Reproject an H x W x 4 image on `like`'s UTM grid to EPSG:4326.

    Returns the reprojected image and its bounds (min_lon, min_lat, max_lon, max_lat).
    Nearest resampling; pixels outside the source become fully transparent.
    """
    src = xr.DataArray(
        np.moveaxis(rgba, -1, 0),
        dims=("band", "y", "x"),
        coords={"band": [1, 2, 3, 4], "y": like["y"].values, "x": like["x"].values},
    ).rio.write_crs(like.rio.crs)
    src = src.rio.write_nodata(0)
    out = src.rio.reproject("EPSG:4326", resampling=Resampling.nearest, nodata=0)
    left, bottom, right, top = out.rio.bounds()
    image = np.ascontiguousarray(np.moveaxis(out.values.astype(np.uint8), 0, -1))
    return image, (float(left), float(bottom), float(right), float(top))


def area_km2(mask: NDArray[np.uint8], pixel_size_m: float = 10.0) -> dict[str, float]:
    """Changed area per class, computed on the (equal-area enough) UTM grid."""
    px_km2 = (pixel_size_m / 1000.0) ** 2
    return {
        "decrease": float(np.count_nonzero(mask == DECREASE) * px_km2),
        "increase": float(np.count_nonzero(mask == INCREASE) * px_km2),
    }
