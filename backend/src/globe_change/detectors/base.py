"""ChangeDetector protocol, result type and mask codes."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32]
BoolArray = NDArray[np.bool_]
UInt8Array = NDArray[np.uint8]

# Band name ("B02" ... "B12") -> float32 reflectance, NaN = nodata.
Bands = Mapping[str, FloatArray]

# Mask codes.
NONE, DECREASE, INCREASE, NODATA = 0, 1, 2, 255


@dataclass
class ChangeResult:
    score: FloatArray  # continuous change score, NaN where invalid
    mask: UInt8Array  # NONE / DECREASE / INCREASE / NODATA


class ChangeDetector(Protocol):
    name: str
    required_bands: tuple[str, ...]

    def detect(self, before: Bands, after: Bands, valid: BoolArray) -> ChangeResult: ...


def normalized_difference(a: FloatArray, b: FloatArray) -> FloatArray:
    """(a - b) / (a + b), NaN where a + b == 0."""
    a = a.astype(np.float32, copy=False)
    b = b.astype(np.float32, copy=False)
    total = a + b
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(total == 0, np.float32(np.nan), (a - b) / total)
    return out.astype(np.float32, copy=False)


def finalize(score: FloatArray, mask: UInt8Array, valid: BoolArray) -> ChangeResult:
    """Apply nodata rules shared by every detector: invalid or NaN-score pixels are NODATA."""
    nodata = ~valid | np.isnan(score)
    score = np.where(nodata, np.float32(np.nan), score).astype(np.float32)
    mask = np.where(nodata, np.uint8(NODATA), mask).astype(np.uint8)
    return ChangeResult(score=score, mask=mask)
