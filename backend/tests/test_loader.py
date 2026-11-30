from datetime import date
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from globe_change.geo import BBox
from globe_change.raster.loader import BANDS, CachedBandLoader
from globe_change.stac.search import DayCandidate, group_by_solar_day
from tests.helpers import BBOX, dt, make_band_dataset, make_item

CAND = group_by_solar_day([make_item("a", dt(2023, 7, 10, 14, 5))], lon=-63.0)[0]


def _dataset() -> xr.Dataset:
    rng = np.random.default_rng(0)
    arrays = {b: rng.integers(1, 10000, (4, 4)).astype(np.uint16) for b in BANDS if b != "SCL"}
    arrays["SCL"] = np.full((4, 4), 4, np.uint8)
    return make_band_dataset(arrays)


class CountingLoader:
    def __init__(self, ds: xr.Dataset) -> None:
        self.ds = ds
        self.calls = 0
        self.scl_calls = 0

    def load_scl(self, c: DayCandidate, bbox: BBox, epsg: int) -> xr.DataArray:
        self.scl_calls += 1
        return self.ds["SCL"]

    def load_bands(self, c: DayCandidate, bbox: BBox, epsg: int) -> xr.Dataset:
        self.calls += 1
        return self.ds


def test_cached_loader_hits_inner_once(tmp_path: Path) -> None:
    inner = CountingLoader(_dataset())
    cl = CachedBandLoader(inner, tmp_path)
    a = cl.load_bands(CAND, BBOX, 32720)
    b = cl.load_bands(CAND, BBOX, 32720)
    assert inner.calls == 1
    xr.testing.assert_equal(a, b)
    assert b.rio.crs.to_epsg() == 32720
    assert b["B04"].dtype == np.uint16 and b["SCL"].dtype == np.uint8
    assert list((tmp_path / "bands").glob("*.nc"))


def test_cache_key_depends_on_day(tmp_path: Path) -> None:
    other = group_by_solar_day([make_item("b", dt(2023, 7, 15, 14, 5))], lon=-63.0)[0]
    inner = CountingLoader(_dataset())
    cl = CachedBandLoader(inner, tmp_path)
    cl.load_bands(CAND, BBOX, 32720)
    cl.load_bands(other, BBOX, 32720)
    assert inner.calls == 2


def test_scl_passes_through_uncached(tmp_path: Path) -> None:
    inner = CountingLoader(_dataset())
    cl = CachedBandLoader(inner, tmp_path)
    cl.load_scl(CAND, BBOX, 32720)
    cl.load_scl(CAND, BBOX, 32720)
    assert inner.scl_calls == 2


@pytest.mark.network
def test_odc_loader_real_scene(tmp_path: Path) -> None:
    from globe_change.raster.loader import OdcBandLoader
    from globe_change.stac.search import PlanetaryComputerStac

    bbox = BBox(-63.10, -9.90, -63.05, -9.85)  # small corner of the Rondonia preset
    items = PlanetaryComputerStac(tmp_path).search(bbox, date(2023, 7, 1), date(2023, 7, 31))
    days = group_by_solar_day(items, lon=bbox.centroid()[0])
    assert len(days) >= 2
    loader = OdcBandLoader()
    ds_a = loader.load_bands(days[0], bbox, bbox.utm_epsg())
    ds_b = loader.load_bands(days[1], bbox, bbox.utm_epsg())
    assert ds_a.rio.transform() == ds_b.rio.transform() and ds_a.sizes == ds_b.sizes
    assert set(BANDS) <= set(ds_a.data_vars)
    assert "time" not in ds_a.dims
    scl = loader.load_scl(days[0], bbox, bbox.utm_epsg())
    assert scl.ndim == 2 and abs(scl.rio.resolution()[0]) == 20
