"""Band loading over the AOI (odc-stac) with a NetCDF on-disk cache."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Protocol, cast

import rioxarray  # noqa: F401  (registers the .rio accessor)
import xarray as xr

from globe_change.geo import BBox
from globe_change.stac.search import DayCandidate

BANDS = ("B02", "B03", "B04", "B08", "B11", "B12", "SCL")


class BandLoader(Protocol):
    def load_scl(self, c: DayCandidate, bbox: BBox, epsg: int) -> xr.DataArray:
        """SCL only, 20 m, uint8 (cheap: used for cloud scoring)."""
        ...

    def load_bands(self, c: DayCandidate, bbox: BBox, epsg: int) -> xr.Dataset:
        """All BANDS as raw DN on a 10 m grid (dims y, x) with the CRS set."""
        ...


class OdcBandLoader:
    """Loads Planetary Computer COGs with odc-stac, signing hrefs at load time."""

    def _load(self, c: DayCandidate, bbox: BBox, epsg: int, bands: tuple[str, ...],
              resolution: int) -> xr.Dataset:
        import odc.stac
        import planetary_computer

        ds = odc.stac.load(
            [planetary_computer.sign(item) for item in c.items],
            bands=list(bands),
            crs=f"EPSG:{epsg}",
            resolution=resolution,
            bbox=(bbox.min_lon, bbox.min_lat, bbox.max_lon, bbox.max_lat),
            groupby="solar_day",
            resampling={"SCL": "nearest", "*": "bilinear"},
            fail_on_error=True,
        )
        if "time" in ds.dims:
            ds = ds.isel(time=0, drop=True)
        elif "time" in ds.coords:
            ds = ds.drop_vars("time")
        ds = ds.load()
        return cast(xr.Dataset, ds.rio.write_crs(epsg))

    def load_scl(self, c: DayCandidate, bbox: BBox, epsg: int) -> xr.DataArray:
        return self._load(c, bbox, epsg, ("SCL",), 20)["SCL"]

    def load_bands(self, c: DayCandidate, bbox: BBox, epsg: int) -> xr.Dataset:
        return self._load(c, bbox, epsg, BANDS, 10)


class CachedBandLoader:
    """Caches `load_bands` as compressed NetCDF per (bbox, solar day, epsg)."""

    def __init__(self, inner: BandLoader, cache_dir: Path) -> None:
        self._inner = inner
        self._dir = Path(cache_dir) / "bands"

    def _path(self, c: DayCandidate, bbox: BBox, epsg: int) -> Path:
        key = json.dumps([bbox.as_list(), c.solar_day.isoformat(), epsg])
        return self._dir / f"{hashlib.sha256(key.encode()).hexdigest()[:16]}.nc"

    def load_scl(self, c: DayCandidate, bbox: BBox, epsg: int) -> xr.DataArray:
        return self._inner.load_scl(c, bbox, epsg)

    def load_bands(self, c: DayCandidate, bbox: BBox, epsg: int) -> xr.Dataset:
        path = self._path(c, bbox, epsg)
        if not path.exists():
            ds = self._inner.load_bands(c, bbox, epsg)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            encoding = {name: {"zlib": True, "complevel": 4} for name in ds.data_vars}
            ds.to_netcdf(tmp, engine="netcdf4", encoding=encoding)
            tmp.replace(path)
        with xr.open_dataset(path, engine="netcdf4") as cached:
            ds = cached.load()
        return cast(xr.Dataset, ds.rio.write_crs(epsg))
