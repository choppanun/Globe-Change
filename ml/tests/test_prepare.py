from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pystac
import pytest
import rioxarray  # noqa: F401
import xarray as xr
from globe_change.stac.search import DayCandidate
from pyproj import Transformer
from rasterio.transform import from_origin

from gc_ml.oscd import CityInfo
from gc_ml.prepare import (
    UNKNOWN,
    TooManyDroppedError,
    build_all,
    nearest_clear_day,
    warp_label,
)


def utm_grid(epsg: int, x0: float, y0: float, n: int = 20, px: float = 10.0) -> xr.DataArray:
    xs = x0 + px * (np.arange(n) + 0.5)
    ys = y0 - px * (np.arange(n) + 0.5)
    da = xr.DataArray(np.zeros((n, n), np.uint8), dims=("y", "x"), coords={"x": xs, "y": ys})
    return da.rio.write_crs(epsg)


def test_warp_identity_same_grid() -> None:
    like = utm_grid(32631, 600000, 5800000)
    label = np.zeros((20, 20), np.uint8)
    label[3, 7] = 1
    out = warp_label(label, "EPSG:32631", from_origin(600000, 5800000, 10, 10), like)
    assert out[3, 7] == 1 and out.sum() == 1 and out.dtype == np.uint8


def test_warp_one_pixel_shift() -> None:
    like = utm_grid(32631, 600000, 5800000)
    label = np.zeros((20, 20), np.uint8)
    label[3, 7] = 1
    out = warp_label(label, "EPSG:32631", from_origin(600010, 5800000, 10, 10), like)
    assert out[3, 8] == 1  # source grid starts one pixel east
    assert out[0, 0] == UNKNOWN  # destination pixel not covered by the source


def test_warp_across_crs_puts_pixel_at_right_place() -> None:  # Review Focus 1
    like = utm_grid(32631, 600000, 5800000, n=60)
    # A lon/lat label grid (like OSCD's EPSG:4326 imgs_1 grid) covering the UTM grid.
    to_ll = Transformer.from_crs(32631, 4326, always_xy=True)
    lon0, lat0 = to_ll.transform(599900, 5800100)
    step = 0.0001
    label = np.zeros((120, 140), np.uint8)
    # Mark the label pixel containing the centre of UTM pixel (row 30, col 30).
    lon, lat = to_ll.transform(600000 + 305, 5800000 - 305)
    r, c = int((lat0 - lat) / step), int((lon - lon0) / step)
    label[r, c] = 1
    out = warp_label(label, "EPSG:4326", from_origin(lon0, lat0, step, step), like)
    assert out[30, 30] == 1
    assert (out == 1).sum() <= 4  # one ~11 m source pixel covers at most a few 10 m cells


def cand(day: date) -> DayCandidate:
    item = pystac.Item(day.isoformat(), None, None, datetime(day.year, day.month, day.day,
                                                             tzinfo=UTC), {})
    return DayCandidate(day, (item,), "Sentinel-2A", datetime(day.year, day.month, day.day,
                                                               tzinfo=UTC), "02.12")


def test_nearest_clear_day() -> None:
    days = [cand(date(2015, 8, 18)), cand(date(2015, 8, 21)), cand(date(2015, 8, 23))]
    frac = {date(2015, 8, 18): 0.05, date(2015, 8, 21): 0.5, date(2015, 8, 23): 0.1}
    got = nearest_clear_day(days, date(2015, 8, 21), lambda c: frac[c.solar_day])
    assert got is not None and got[0].solar_day == date(2015, 8, 23) and got[1] == 0.1


def test_nearest_clear_day_none_within_window() -> None:
    days = [cand(date(2015, 8, 10)), cand(date(2015, 8, 21))]
    got = nearest_clear_day(days, date(2015, 8, 21), lambda c: 0.9 if c.solar_day.day == 21 else 0)
    assert got is None  # the clear day is 11 days away


def test_build_all_stops_after_too_many_drops(tmp_path: Path) -> None:
    cities = [CityInfo(f"c{i}", "train", "EPSG:4326", (0, 0, 0.1, 0.1),
                       (date(2016, 1, 1), date(2017, 1, 1))) for i in range(6)]
    with pytest.raises(TooManyDroppedError):
        build_all(cities, tmp_path, tmp_path / "out", load=lambda c: "no clear scene")


def test_build_all_writes_pairs_and_reports_drops(tmp_path: Path) -> None:
    from gc_ml.prepare import Pair

    cities = [CityInfo(f"c{i}", "train", "EPSG:4326", (0, 0, 0.1, 0.1),
                       (date(2016, 1, 1), date(2017, 1, 1))) for i in range(3)]

    def load(c: CityInfo) -> Pair | str:
        if c.name == "c1":
            return "before: no clear scene within ±3 days"
        arr = np.zeros((6, 4, 4), np.float32)
        return Pair(c.name, c.split, arr, arr, np.zeros((4, 4), np.uint8), "L2A")

    drops = build_all(cities, tmp_path, tmp_path / "out", load=load)
    assert drops == ["c1: before: no clear scene within ±3 days"]
    assert sorted(p.name for p in (tmp_path / "out").glob("*.npz")) == ["c0.npz", "c2.npz"]
