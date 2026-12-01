from datetime import date
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from gc_ml.oscd import IMAGES_DIR, LABELS_DIR, inspect, parse_dates


def _tif(path: Path, georef: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    kw = dict(driver="GTiff", width=4, height=4, count=1, dtype="uint16")
    if georef:
        kw.update(crs="EPSG:32631", transform=from_origin(600000, 5800000, 10, 10))
    with rasterio.open(path, "w", **kw) as dst:
        dst.write(np.ones((1, 4, 4), np.uint16))


def make_archive(root: Path) -> None:
    for city, split, georef in (("paris", "train", True), ("nowhere", "test", False)):
        img = root / IMAGES_DIR / city
        _tif(img / "imgs_1_rect" / "B02.tif", georef)
        _tif(img / "imgs_2_rect" / "B02.tif", georef)
        (img / "dates.txt").write_text("date_1: 20151128\ndate_2: 20171025\n")
        label = root / LABELS_DIR[split] / city / "cm"
        label.mkdir(parents=True)
        (label / "cm.png").write_bytes(b"")


def test_parse_dates() -> None:
    assert parse_dates("date_1: 20151128\ndate_2: 20171025\n") == (date(2015, 11, 28),
                                                                   date(2017, 10, 25))


def test_parse_dates_rejects_garbage() -> None:
    with pytest.raises(ValueError):
        parse_dates("only one line\n")


def test_inspect_split_crs_and_dates(tmp_path: Path) -> None:
    make_archive(tmp_path)
    cities = {c.name: c for c in inspect(tmp_path)}
    assert set(cities) == {"paris", "nowhere"}
    paris, nowhere = cities["paris"], cities["nowhere"]
    assert paris.split == "train" and nowhere.split == "test"
    assert paris.crs == "EPSG:32631" and paris.dates == (date(2015, 11, 28), date(2017, 10, 25))
    assert paris.bounds_lonlat is not None
    min_lon, min_lat, max_lon, max_lat = paris.bounds_lonlat
    assert 4.0 < min_lon < max_lon < 4.5 and 52.0 < min_lat < max_lat < 52.5
    assert nowhere.crs is None and nowhere.bounds_lonlat is None
