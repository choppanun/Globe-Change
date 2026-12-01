import numpy as np
import pytest

from gc_ml.baseline import ndbi, predict, tune_threshold
from gc_ml.metrics import best_threshold, confusion, scores
from gc_ml.prepare import UNKNOWN, Pair


def test_confusion_and_scores_hand_made() -> None:
    label = np.array([[1, 1, 0], [0, 0, 0], [0, 0, 0]], np.uint8)
    pred = np.array([[1, 1, 1], [0, 0, 0], [0, 0, 0]], bool)
    tp, fp, fn, tn = confusion(pred, label)
    assert (tp, fp, fn, tn) == (2, 1, 0, 6)
    s = scores(tp, fp, fn)
    assert s["precision"] == pytest.approx(2 / 3)
    assert s["recall"] == 1.0
    assert s["f1"] == pytest.approx(0.8)
    assert s["iou"] == pytest.approx(2 / 3)


def test_unknown_label_ignored() -> None:  # Review Focus 5
    label = np.array([[1, UNKNOWN], [0, UNKNOWN]], np.uint8)
    pred = np.array([[1, 1], [0, 1]], bool)
    assert confusion(pred, label) == (1, 0, 0, 1)


def test_scores_without_positives_is_zero_not_crash() -> None:
    assert scores(0, 0, 0) == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "iou": 0.0}


def test_best_threshold_pools_images() -> None:
    probs = [np.array([[0.9, 0.4]], np.float32), np.array([[0.3, 0.2]], np.float32)]
    labels = [np.array([[1, 1]], np.uint8), np.array([[0, UNKNOWN]], np.uint8)]
    t, f1 = best_threshold(probs, labels, np.array([0.1, 0.35, 0.5]))
    assert t == 0.35 and f1 == 1.0


def synthetic_pair(ndbi_before: float, ndbi_after: float, changed: bool) -> Pair:
    def stack(v: float) -> np.ndarray:
        x = np.full((6, 4, 4), 0.2, np.float32)
        nir = 0.2
        x[3] = nir
        x[4] = nir * (1 + v) / (1 - v)  # SWIR1 giving NDBI == v
        return x

    label = np.full((4, 4), 1 if changed else 0, np.uint8)
    return Pair("c", "train", stack(ndbi_before), stack(ndbi_after), label, "L2A")


def test_ndbi_formula() -> None:
    p = synthetic_pair(0.1, 0.3, True)
    assert np.allclose(ndbi(p.before), 0.1) and np.allclose(ndbi(p.after), 0.3)


def test_tune_threshold_recovers_separating_value() -> None:
    pairs = [synthetic_pair(0.0, 0.25, True), synthetic_pair(0.0, 0.05, False),
             synthetic_pair(0.1, 0.3, True), synthetic_pair(0.1, 0.12, False)]
    t = tune_threshold(pairs)
    assert 0.02 < t <= 0.2
    assert predict(pairs[0], t).all() and not predict(pairs[1], t).any()


def test_baseline_predicts_nothing_on_invalid_pixels() -> None:
    p = synthetic_pair(0.0, 0.5, True)
    p.after[:, 0, 0] = np.nan
    assert not predict(p, 0.1)[0, 0] and predict(p, 0.1)[1, 1]
