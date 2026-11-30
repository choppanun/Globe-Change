"""Builders for synthetic STAC items and band datasets (no network)."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pystac
import rioxarray  # noqa: F401  (registers the .rio accessor)
import xarray as xr

from globe_change.geo import BBox

ASSET_BANDS = ("B02", "B03", "B04", "B08", "B11", "B12", "SCL")


def dt(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)  # type: ignore[misc]


def make_item(
    id: str,
    when: datetime,
    platform: str = "Sentinel-2B",
    baseline: str = "05.09",
    bbox: tuple[float, float, float, float] = (-63.5, -10.5, -62.5, -9.5),
    href_suffix: str = "",
) -> pystac.Item:
    min_lon, min_lat, max_lon, max_lat = bbox
    geometry = {
        "type": "Polygon",
        "coordinates": [
            [
                [min_lon, min_lat],
                [max_lon, min_lat],
                [max_lon, max_lat],
                [min_lon, max_lat],
                [min_lon, min_lat],
            ]
        ],
    }
    item = pystac.Item(
        id=id,
        geometry=geometry,
        bbox=list(bbox),
        datetime=when,
        properties={
            "platform": platform,
            "s2:processing_baseline": baseline,
            "eo:cloud_cover": 5.0,
        },
    )
    for band in ASSET_BANDS:
        item.add_asset(
            band,
            pystac.Asset(
                href=f"https://example.blob.core.windows.net/{id}/{band}.tif{href_suffix}",
                media_type=pystac.MediaType.COG,
            ),
        )
    return item


def make_band_dataset(
    dn: dict[str, np.ndarray],
    epsg: int = 32720,
    origin: tuple[float, float] = (500000.0, 8900000.0),
    pixel_size: float = 10.0,
) -> xr.Dataset:
    """Dataset of 2-D arrays on a north-up UTM grid; `origin` is the top-left corner."""
    shape = next(iter(dn.values())).shape
    height, width = shape
    x0, y0 = origin
    xs = x0 + pixel_size * (np.arange(width) + 0.5)
    ys = y0 - pixel_size * (np.arange(height) + 0.5)
    ds = xr.Dataset(
        {name: (("y", "x"), arr) for name, arr in dn.items()},
        coords={"x": xs, "y": ys},
    )
    return ds.rio.write_crs(epsg)


BBOX = BBox(-63.20, -10.00, -62.95, -9.75)
