from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from pyproj import Transformer

from globe_change.detectors.base import DECREASE, INCREASE, NODATA, NONE
from globe_change.render.geo import area_km2, to_wgs84
from globe_change.render.png import write_png
from globe_change.render.rgb import MASK_COLORS, mask_to_rgba, to_rgba
from tests.helpers import make_band_dataset


def test_stretch_values() -> None:
    v = np.array([[0.0, 0.075, 0.3, 0.6]], np.float32)
    out = to_rgba(v, v, v, np.ones_like(v, bool))
    assert out.dtype == np.uint8 and out.shape == (1, 4, 4)
    assert out[0, :, 0].tolist() == [0, 136, 255, 255] and (out[..., 3] == 255).all()


def test_invalid_and_nan_transparent() -> None:
    v = np.array([[0.1, np.nan]], np.float32)
    assert to_rgba(v, v, v, np.array([[False, True]]))[..., 3].tolist() == [[0, 0]]


def test_mask_colors() -> None:
    m = np.array([[NONE, DECREASE, INCREASE, NODATA]], np.uint8)
    out = mask_to_rgba(m)
    assert tuple(out[0, 1]) == MASK_COLORS[DECREASE] == (220, 38, 38, 170)
    assert tuple(out[0, 2]) == MASK_COLORS[INCREASE] == (22, 163, 74, 170)
    assert out[0, 0, 3] == 0 and out[0, 3, 3] == 0


def test_area() -> None:
    m = np.zeros((20, 20), np.uint8)
    m[:10, :10] = DECREASE
    m[0, 10:15] = INCREASE
    assert area_km2(m) == {"decrease": pytest.approx(0.01), "increase": pytest.approx(0.0005)}


def test_to_wgs84_bounds_cover_source() -> None:
    origin = (300000.0, 8900000.0)  # off the central meridian, so the grid is rotated
    like = make_band_dataset({"B04": np.zeros((100, 100), np.uint16)}, origin=origin)["B04"]
    rgba = np.full((100, 100, 4), 200, np.uint8)
    out, (min_lon, min_lat, max_lon, max_lat) = to_wgs84(rgba, like)
    assert out.dtype == np.uint8 and out.ndim == 3 and out.shape[2] == 4
    to_ll = Transformer.from_crs(32720, 4326, always_xy=True)
    x0, y0 = origin
    for x, y in [(x0, y0), (x0 + 1000, y0), (x0, y0 - 1000), (x0 + 1000, y0 - 1000)]:
        lon, lat = to_ll.transform(x, y)
        assert min_lon - 1e-3 <= lon <= max_lon + 1e-3
        assert min_lat - 1e-3 <= lat <= max_lat + 1e-3
    # opaque interior survives, padding introduced by the rotation is transparent
    assert out[out.shape[0] // 2, out.shape[1] // 2, 3] == 200
    assert (out[..., 3] == 0).any()


def test_png_roundtrip(tmp_path: Path) -> None:
    rgba = np.random.default_rng(1).integers(0, 256, (5, 7, 4)).astype(np.uint8)
    path = tmp_path / "x.png"
    write_png(path, rgba)
    with Image.open(path) as im:
        assert im.mode == "RGBA"
        np.testing.assert_array_equal(np.asarray(im), rgba)
