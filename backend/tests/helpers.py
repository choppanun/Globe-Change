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


# Public Vallado SGP4 verification TLE (Vanguard 1, sat 00005) — not Space-Track data.
def vanguard():  # type: ignore[no-untyped-def]
    from globe_change.orbits.spacetrack import Tle

    return Tle(
        5,
        "1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753",
        "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667",
        datetime(2000, 6, 27, 18, 50, 19, tzinfo=UTC),
    )


def subpoint(tle, t: datetime) -> tuple[float, float]:  # type: ignore[no-untyped-def]
    """(lon, lat) of the sub-satellite point, computed independently with skyfield."""
    from skyfield.api import EarthSatellite, load, wgs84

    ts = load.timescale()
    sat = EarthSatellite(tle.line1, tle.line2, ts=ts)
    p = wgs84.subpoint_of(sat.at(ts.from_datetime(t)))
    return (p.longitude.degrees, p.latitude.degrees)
