from pathlib import Path

import numpy as np
import pytest

from globe_change.detectors.base import (
    DECREASE,
    INCREASE,
    NODATA,
    NONE,
    Bands,
    normalized_difference,
)
from globe_change.detectors.indices import MndwiDetector, NbrDetector, NdviDetector
from globe_change.detectors.registry import DETECTOR_NAMES, get_detector


def bands(red: list[float], nir: list[float]) -> Bands:
    return {"B04": np.array(red, np.float32), "B08": np.array(nir, np.float32)}


def test_normalized_difference_zero_sum_is_nan() -> None:
    a = np.array([0.5, 0.0], np.float32)
    b = np.array([0.1, 0.0], np.float32)
    out = normalized_difference(a, b)
    assert out[0] == pytest.approx(0.4 / 0.6) and np.isnan(out[1])


def test_ndvi_loss_gain_none() -> None:
    before = bands([0.1, 0.1, 0.1], [0.5, 0.2, 0.3])
    after = bands([0.1, 0.1, 0.1], [0.2, 0.5, 0.3])
    r = NdviDetector().detect(before, after, np.ones(3, bool))
    assert r.mask.tolist() == [DECREASE, INCREASE, NONE]
    assert r.score[0] == pytest.approx(1 / 3 - 2 / 3, abs=1e-6)
    assert r.mask.dtype == np.uint8 and r.score.dtype == np.float32


def test_ndvi_small_change_is_none() -> None:
    r = NdviDetector().detect(bands([0.1], [0.5]), bands([0.1], [0.42]), np.ones(1, bool))
    assert r.mask.tolist() == [NONE]  # dNDVI ~ -0.07


def test_invalid_and_zero_division_are_nodata() -> None:
    before = bands([0.1, 0.0], [0.5, 0.0])
    after = bands([0.1, 0.1], [0.1, 0.5])
    r = NdviDetector().detect(before, after, np.array([False, True]))
    assert r.mask.tolist() == [NODATA, NODATA] and np.isnan(r.score).all()


def test_registry() -> None:
    assert get_detector("ndvi").name == "ndvi"
    with pytest.raises(KeyError):
        get_detector("nope")


def gs(green: list[float], swir: list[float]) -> Bands:
    return {"B03": np.array(green, np.float32), "B11": np.array(swir, np.float32)}


def test_mndwi_water_to_land_and_back() -> None:
    # (0.3, 0.1) -> MNDWI +0.5 (water); (0.1, 0.3) -> -0.5 (land)
    before = gs([0.3, 0.1, 0.3], [0.1, 0.3, 0.1])
    after = gs([0.1, 0.3, 0.25], [0.3, 0.1, 0.1])
    r = MndwiDetector().detect(before, after, np.ones(3, bool))
    assert r.mask.tolist() == [DECREASE, INCREASE, NONE]
    assert r.score[0] == pytest.approx(-1.0, abs=1e-6)  # after - before
    assert MndwiDetector().required_bands == ("B03", "B11")


def test_mndwi_zero_counts_as_land() -> None:
    # MNDWI exactly 0 is land: 0 -> +0.5 is land->water, +0.5 -> 0 is water->land
    before = gs([0.2, 0.3], [0.2, 0.1])
    after = gs([0.3, 0.2], [0.1, 0.2])
    r = MndwiDetector().detect(before, after, np.ones(2, bool))
    assert r.mask.tolist() == [INCREASE, DECREASE]


def nb(nir: list[float], swir2: list[float]) -> Bands:
    return {"B08": np.array(nir, np.float32), "B12": np.array(swir2, np.float32)}


def test_nbr_burn() -> None:
    # before NBR 0.6; after 0.2/0.2 -> 0 (dNBR 0.6, burned); 0.35/0.12 -> ~0.489 (dNBR ~0.11)
    before = nb([0.4, 0.4], [0.1, 0.1])
    after = nb([0.2, 0.35], [0.2, 0.12])
    r = NbrDetector().detect(before, after, np.ones(2, bool))
    assert r.mask.tolist() == [DECREASE, NONE]
    assert r.score[0] == pytest.approx(0.6, abs=1e-6)  # dNBR = before - after


def test_nbr_never_increases() -> None:
    # Regrowth (large negative dNBR) is not a class for this detector.
    r = NbrDetector().detect(nb([0.2], [0.2]), nb([0.4], [0.1]), np.ones(1, bool))
    assert r.mask.tolist() == [NONE]


def test_new_detectors_nodata() -> None:
    r = NbrDetector().detect(nb([0.0, 0.4], [0.0, 0.1]), nb([0.2, 0.2], [0.2, 0.2]),
                             np.array([True, False]))
    assert r.mask.tolist() == [NODATA, NODATA]


def test_registry_has_all(tmp_path: Path) -> None:
    from tests.onnx_fixtures import make_model

    assert set(DETECTOR_NAMES) == {"ndvi", "mndwi", "nbr", "urban"}
    make_model(tmp_path)
    for name in DETECTOR_NAMES:
        assert get_detector(name, models_dir=tmp_path).name == name
