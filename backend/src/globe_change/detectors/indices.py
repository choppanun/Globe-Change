"""Spectral-index change detectors."""

from dataclasses import dataclass

import numpy as np

from globe_change.detectors.base import (
    DECREASE,
    INCREASE,
    NONE,
    Bands,
    BoolArray,
    ChangeResult,
    finalize,
    normalized_difference,
)


@dataclass
class NdviDetector:
    """Vegetation change. Score = NDVI(after) - NDVI(before)."""

    threshold: float = 0.2
    name: str = "ndvi"
    required_bands: tuple[str, ...] = ("B04", "B08")

    def detect(self, before: Bands, after: Bands, valid: BoolArray) -> ChangeResult:
        ndvi_before = normalized_difference(before["B08"], before["B04"])
        ndvi_after = normalized_difference(after["B08"], after["B04"])
        score = ndvi_after - ndvi_before
        mask = np.full(score.shape, NONE, np.uint8)
        with np.errstate(invalid="ignore"):
            mask[score <= -self.threshold] = DECREASE
            mask[score >= self.threshold] = INCREASE
        return finalize(score, mask, valid)
