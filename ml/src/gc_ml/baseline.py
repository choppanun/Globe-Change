"""ΔNDBI baseline: change where the built-up index rises by at least t. The threshold is tuned
on the training cities only."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from gc_ml.data import valid
from gc_ml.metrics import best_threshold
from gc_ml.prepare import UNKNOWN, Pair

NIR, SWIR1 = 3, 4  # B08, B11 in prepare.BANDS
GRID = np.round(np.arange(-0.2, 0.6001, 0.02), 2)


def ndbi(img: NDArray[np.float32]) -> NDArray[np.float32]:
    """(SWIR1 - NIR) / (SWIR1 + NIR) of a 6-band stack."""
    nir, swir = img[NIR], img[SWIR1]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray((swir - nir) / (swir + nir), np.float32)


def delta(p: Pair) -> NDArray[np.float32]:
    """ndbi(after) - ndbi(before), -inf where it isn't finite (cloud, nodata, 0/0)."""
    d = ndbi(p.after) - ndbi(p.before)
    return np.where(np.isfinite(d), d, -np.inf).astype(np.float32)


def tune_threshold(train_pairs: Sequence[Pair]) -> float:
    labels = [np.where(valid(p), p.label, UNKNOWN).astype(np.uint8) for p in train_pairs]
    t, _ = best_threshold([delta(p) for p in train_pairs], labels, GRID)
    return t


def predict(p: Pair, t: float) -> NDArray[np.bool_]:
    return np.asarray(delta(p) >= t)
