"""Scene Classification Layer (SCL) masking."""

import numpy as np
from numpy.typing import NDArray

# 0 no data, 1 saturated/defective, 3 cloud shadow, 8 cloud medium, 9 cloud high, 10 cirrus.
INVALID_SCL: frozenset[int] = frozenset({0, 1, 3, 8, 9, 10})


def valid_mask(scl: NDArray[np.generic]) -> NDArray[np.bool_]:
    """True where the SCL class is usable for analysis."""
    return ~np.isin(scl, list(INVALID_SCL))


def invalid_fraction(scl: NDArray[np.generic]) -> float:
    """Share of pixels that are invalid. An empty AOI counts as fully invalid."""
    if scl.size == 0:
        return 1.0
    return float(1.0 - valid_mask(scl).mean())
