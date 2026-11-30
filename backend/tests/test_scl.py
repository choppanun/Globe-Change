import numpy as np
import pytest

from globe_change.raster.scl import INVALID_SCL, invalid_fraction, valid_mask


def test_invalid_classes() -> None:
    assert frozenset({0, 1, 3, 8, 9, 10}) == INVALID_SCL


def test_valid_mask_and_fraction() -> None:
    scl = np.array([[4, 5, 8], [9, 3, 6]], np.uint8)
    assert valid_mask(scl).tolist() == [[True, True, False], [False, False, True]]
    assert invalid_fraction(scl) == pytest.approx(0.5)


def test_all_nodata_is_fully_invalid() -> None:  # Review Focus 5
    assert invalid_fraction(np.zeros((4, 4), np.uint8)) == 1.0


def test_empty_array_is_fully_invalid() -> None:
    assert invalid_fraction(np.zeros((0, 0), np.uint8)) == 1.0
