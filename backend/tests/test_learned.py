from pathlib import Path
from typing import Any

import numpy as np
import pytest

from globe_change.detectors.base import DECREASE, NODATA, NONE
from globe_change.detectors.learned import (
    BANDS,
    LearnedDetector,
    ModelNotTrainedError,
    model_fingerprint,
)
from globe_change.detectors.registry import DETECTOR_NAMES, get_detector
from tests.onnx_fixtures import make_model


def bands(h: int, w: int, value: float = 0.2) -> dict[str, np.ndarray]:
    return {b: np.full((h, w), value, np.float32) for b in BANDS}


def test_detects_where_bands_differ(tmp_path: Path) -> None:
    det = LearnedDetector(make_model(tmp_path))
    before, after = bands(10, 12), bands(10, 12)
    for b in BANDS:
        after[b][2:5, 3:7] = 0.6  # |diff| 0.4 -> prob ~0.95
    r = det.detect(before, after, np.ones((10, 12), bool))
    assert det.name == "urban" and det.required_bands == BANDS
    assert (r.mask[2:5, 3:7] == DECREASE).all()
    assert (r.mask == DECREASE).sum() == 12 and (r.mask[r.mask != DECREASE] == NONE).all()
    assert r.score[3, 4] == pytest.approx(1 / (1 + np.exp(-3.0)), rel=1e-5)


def test_threshold_comes_from_sidecar(tmp_path: Path) -> None:
    det = LearnedDetector(make_model(tmp_path, threshold=0.99))
    before, after = bands(4, 4), bands(4, 4)
    for b in BANDS:
        after[b][:] = 0.6  # prob ~0.95 < 0.99
    assert (det.detect(before, after, np.ones((4, 4), bool)).mask == NONE).all()


@pytest.mark.parametrize("shape", [(700, 530), (20, 30)])  # Review Focus 2
def test_tiling_matches_whole_image(tmp_path: Path, shape: tuple[int, int]) -> None:
    path = make_model(tmp_path)
    rng = np.random.default_rng(0)
    before = {b: rng.uniform(0, 0.4, shape).astype(np.float32) for b in BANDS}
    after = {b: rng.uniform(0, 0.4, shape).astype(np.float32) for b in BANDS}
    valid = np.ones(shape, bool)
    tiled = LearnedDetector(path, tile=256, overlap=32).detect(before, after, valid)
    whole = LearnedDetector(path, tile=4096, overlap=0).detect(before, after, valid)
    assert tiled.score.shape == shape
    np.testing.assert_allclose(tiled.score, whole.score, atol=1e-6)
    assert (tiled.mask == whole.mask).all()


class SpySession:
    def __init__(self, inner: Any) -> None:
        self.inner, self.calls = inner, 0

    def run(self, names: Any, feeds: dict[str, np.ndarray]) -> Any:
        self.calls += 1
        assert all(np.isfinite(v).all() for v in feeds.values()), "NaN passed to the model"
        return self.inner.run(names, feeds)


def test_invalid_pixels_nodata_and_never_nan_into_model(tmp_path: Path) -> None:  # RF 3
    det = LearnedDetector(make_model(tmp_path))
    spy = SpySession(det._session)
    det._session = spy
    before, after = bands(8, 8), bands(8, 8)
    before["B11"][0, 0] = np.nan  # nodata in one band
    valid = np.ones((8, 8), bool)
    valid[7, 7] = False  # cloud
    r = det.detect(before, after, valid)
    assert spy.calls >= 1
    assert r.mask[0, 0] == NODATA and r.mask[7, 7] == NODATA
    assert np.isnan(r.score[0, 0]) and np.isnan(r.score[7, 7])
    assert (r.mask[1:7, 1:7] == NONE).all()


def test_all_invalid_skips_model(tmp_path: Path) -> None:  # Review Focus 3
    det = LearnedDetector(make_model(tmp_path))
    spy = SpySession(det._session)
    det._session = spy
    r = det.detect(bands(6, 6), bands(6, 6), np.zeros((6, 6), bool))
    assert spy.calls == 0 and (r.mask == NODATA).all() and np.isnan(r.score).all()


def test_missing_model_raises(tmp_path: Path) -> None:
    with pytest.raises(ModelNotTrainedError, match="make train"):
        LearnedDetector(tmp_path / "urban.onnx")
    with pytest.raises(ModelNotTrainedError):
        get_detector("urban", models_dir=tmp_path)


def test_registry_and_fingerprint(tmp_path: Path) -> None:
    assert "urban" in DETECTOR_NAMES
    assert model_fingerprint(tmp_path) is None
    make_model(tmp_path, threshold=0.5)
    first = model_fingerprint(tmp_path)
    assert first is not None and get_detector("urban", models_dir=tmp_path).name == "urban"
    make_model(tmp_path, threshold=0.7)  # same graph, new threshold
    assert model_fingerprint(tmp_path) not in (None, first)
