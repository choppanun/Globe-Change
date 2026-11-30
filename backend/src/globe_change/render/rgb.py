"""Reflectance -> display RGBA, and change mask -> RGBA."""

import numpy as np
from numpy.typing import NDArray

from globe_change.detectors.base import DECREASE, INCREASE

# Fixed stretch, identical for both dates, so before/after compare honestly.
STRETCH_MAX = 0.3
GAMMA = 1 / 2.2

MASK_COLORS: dict[int, tuple[int, int, int, int]] = {
    DECREASE: (220, 38, 38, 170),
    INCREASE: (22, 163, 74, 170),
}


def _stretch(band: NDArray[np.floating]) -> NDArray[np.uint8]:
    scaled: NDArray[np.float64] = (
        np.clip(np.nan_to_num(band, nan=0.0) / STRETCH_MAX, 0.0, 1.0) ** GAMMA
    )
    return np.round(scaled * 255).astype(np.uint8)


def to_rgba(r: NDArray[np.floating], g: NDArray[np.floating], b: NDArray[np.floating],
            valid: NDArray[np.bool_]) -> NDArray[np.uint8]:
    """H x W x 4 uint8. Transparent where invalid or any channel is NaN."""
    opaque = valid & ~(np.isnan(r) | np.isnan(g) | np.isnan(b))
    alpha = np.where(opaque, 255, 0).astype(np.uint8)
    return np.stack([_stretch(r), _stretch(g), _stretch(b), alpha], axis=-1)


def mask_to_rgba(mask: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Colour DECREASE / INCREASE; every other code is fully transparent."""
    out = np.zeros((*mask.shape, 4), np.uint8)
    for code, color in MASK_COLORS.items():
        out[mask == code] = color
    return out
