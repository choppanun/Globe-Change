"""Pixel metrics for binary change masks. Label 255 (unknown) never counts."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from gc_ml.prepare import UNKNOWN


def confusion(pred: NDArray[np.bool_] | NDArray[np.uint8],
              label: NDArray[np.uint8]) -> tuple[int, int, int, int]:
    """(tp, fp, fn, tn) over pixels whose label is 0 or 1."""
    known = label != UNKNOWN
    p, t = pred.astype(bool)[known], (label[known] == 1)
    tp = int((p & t).sum())
    fp = int((p & ~t).sum())
    fn = int((~p & t).sum())
    return tp, fp, fn, int(known.sum()) - tp - fp - fn


def scores(tp: int, fp: int, fn: int) -> dict[str, float]:
    """Precision, recall, F1 and IoU of the change class; 0 where undefined."""
    def div(a: int, b: int) -> float:
        return a / b if b else 0.0
    return {
        "precision": div(tp, tp + fp),
        "recall": div(tp, tp + fn),
        "f1": div(2 * tp, 2 * tp + fp + fn),
        "iou": div(tp, tp + fp + fn),
    }


def best_threshold(probs: list[NDArray[np.float32]], labels: list[NDArray[np.uint8]],
                   grid: NDArray[np.float64]) -> tuple[float, float]:
    """The threshold on `grid` maximising F1 pooled over all images, and that F1. Callers mark
    pixels to ignore with label 255. Ties go to the lower threshold."""
    best = (float(grid[0]), -1.0)
    for t in grid:
        tp = fp = fn = 0
        for p, lab in zip(probs, labels, strict=True):
            a, b, c, _ = confusion(p >= t, lab)
            tp, fp, fn = tp + a, fp + b, fn + c
        f1 = scores(tp, fp, fn)["f1"]
        if f1 > best[1]:
            best = (float(t), f1)
    return best
