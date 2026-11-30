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
from globe_change.detectors.indices import NdviDetector
from globe_change.detectors.registry import get_detector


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
