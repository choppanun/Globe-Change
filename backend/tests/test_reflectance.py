import numpy as np
import pytest

from globe_change.raster.reflectance import to_reflectance


def test_old_baseline_no_offset() -> None:
    assert to_reflectance(np.array([1500], np.uint16), "03.01")[0] == pytest.approx(0.15)


@pytest.mark.parametrize("bl", ["04.00", "05.09", "05.10"])
def test_new_baseline_subtracts_offset(bl: str) -> None:
    assert to_reflectance(np.array([1500], np.uint16), bl)[0] == pytest.approx(0.05)


def test_output_is_float32() -> None:
    assert to_reflectance(np.array([1500], np.uint16), "05.09").dtype == np.float32


def test_nodata_is_nan_and_negative_clipped() -> None:
    out = to_reflectance(np.array([0, 500], np.uint16), "04.00")
    assert np.isnan(out[0]) and out[1] == 0.0
