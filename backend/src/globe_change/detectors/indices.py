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


@dataclass
class MndwiDetector:
    """Surface-water change from the sign of MNDWI (>0 water, <=0 land).
    Score = MNDWI(after) - MNDWI(before); DECREASE = water -> land, INCREASE = land -> water."""

    name: str = "mndwi"
    required_bands: tuple[str, ...] = ("B03", "B11")

    def detect(self, before: Bands, after: Bands, valid: BoolArray) -> ChangeResult:
        m_before = normalized_difference(before["B03"], before["B11"])
        m_after = normalized_difference(after["B03"], after["B11"])
        score = m_after - m_before
        mask = np.full(score.shape, NONE, np.uint8)
        with np.errstate(invalid="ignore"):
            mask[(m_before > 0) & (m_after <= 0)] = DECREASE
            mask[(m_before <= 0) & (m_after > 0)] = INCREASE
        return finalize(score, mask, valid)


@dataclass
class NbrDetector:
    """Burn scars. Score = dNBR = NBR(before) - NBR(after); dNBR >= threshold -> DECREASE.
    0.27 is the USGS lower bound of 'moderate-low severity'. Never emits INCREASE."""

    threshold: float = 0.27
    name: str = "nbr"
    required_bands: tuple[str, ...] = ("B08", "B12")

    def detect(self, before: Bands, after: Bands, valid: BoolArray) -> ChangeResult:
        nbr_before = normalized_difference(before["B08"], before["B12"])
        nbr_after = normalized_difference(after["B08"], after["B12"])
        score = nbr_before - nbr_after
        mask = np.full(score.shape, NONE, np.uint8)
        with np.errstate(invalid="ignore"):
            mask[score >= self.threshold] = DECREASE
        return finalize(score, mask, valid)
