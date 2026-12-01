"""Learned urban-change detector: the FC-Siam-diff model trained in `ml/`, run with
onnxruntime (no torch in the backend).

Model contract (written by `ml/src/gc_ml/train.py`): `urban.onnx` takes `before` and `after`
as float32 N x 6 x H x W reflectance in BANDS order and returns `prob` (N x 1 x H x W);
`urban.json` beside it holds the decision `threshold` (chosen on validation cities) and
`norm_mean`, the training band means.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from globe_change.detectors.base import (
    DECREASE,
    NONE,
    Bands,
    BoolArray,
    ChangeResult,
    FloatArray,
    finalize,
)

BANDS: tuple[str, ...] = ("B02", "B03", "B04", "B08", "B11", "B12")
MODEL_FILE, META_FILE = "urban.onnx", "urban.json"


class ModelNotTrainedError(Exception):
    """No model file. The message is user-facing."""

    def __init__(self) -> None:
        super().__init__("urban detector not trained: run `make train`")


def model_fingerprint(models_dir: Path) -> str | None:
    """SHA-256 over the model and its sidecar (the threshold lives there), or None."""
    files = [Path(models_dir) / MODEL_FILE, Path(models_dir) / META_FILE]
    if not all(f.exists() for f in files):
        return None
    h = hashlib.sha256()
    for f in files:
        h.update(f.read_bytes())
    return h.hexdigest()


class LearnedDetector:
    """Change probability per pixel; DECREASE (legend "Urban change") where it reaches the
    stored threshold. Runs in overlapping tiles and keeps each tile's centre, so seams don't
    show and memory stays bounded for a 3000 x 3000 px AOI."""

    name = "urban"
    required_bands = BANDS

    def __init__(self, model_path: Path, tile: int = 512, overlap: int = 64) -> None:
        model_path = Path(model_path)
        meta_path = model_path.with_name(META_FILE)
        if not model_path.exists() or not meta_path.exists():
            raise ModelNotTrainedError()
        if tile <= 2 * overlap:
            raise ValueError("tile must be larger than twice the overlap")
        meta = json.loads(meta_path.read_text())
        if list(meta.get("bands", BANDS)) != list(BANDS):
            raise ValueError(f"model expects bands {meta['bands']}, detector provides {BANDS}")
        self.threshold = float(meta["threshold"])
        # Invalid pixels get the training band mean: what training fed the model for clouds.
        self._fill = np.asarray(meta.get("norm_mean", [0.0] * len(BANDS)),
                                np.float32)[:, None, None]
        self.tile, self.overlap = tile, overlap
        self._session = ort.InferenceSession(str(model_path),
                                             providers=["CPUExecutionProvider"])

    def _stack(self, b: Bands, ok: BoolArray) -> FloatArray:
        x = np.stack([b[name] for name in BANDS]).astype(np.float32)
        return np.where(ok[None], x, self._fill).astype(np.float32)

    def _prob(self, before: FloatArray, after: FloatArray) -> FloatArray:
        _, h, w = before.shape
        o, core = self.overlap, self.tile - 2 * self.overlap
        pad = ((0, 0), (o, o), (o, o))
        before = np.pad(before, pad, mode="edge")
        after = np.pad(after, pad, mode="edge")
        out = np.empty((h, w), np.float32)
        for y in range(0, h, core):
            for x in range(0, w, core):
                y1, x1 = min(y + core, h), min(x + core, w)
                win = np.s_[:, y:y1 + 2 * o, x:x1 + 2 * o]
                prob = self._session.run(["prob"], {"before": before[win][None],
                                                    "after": after[win][None]})[0]
                out[y:y1, x:x1] = prob[0, 0, o:o + y1 - y, o:o + x1 - x]
        return out

    def detect(self, before: Bands, after: Bands, valid: BoolArray) -> ChangeResult:
        finite = np.ones(valid.shape, bool)
        for name in BANDS:
            finite &= np.isfinite(before[name]) & np.isfinite(after[name])
        ok = valid & finite
        if not ok.any():  # nothing to look at: never run the model on fill values alone
            nan = np.full(valid.shape, np.nan, np.float32)
            return finalize(nan, np.full(valid.shape, NONE, np.uint8), ok)
        score = self._prob(self._stack(before, ok), self._stack(after, ok))
        mask = np.where(score >= self.threshold, DECREASE, NONE).astype(np.uint8)
        return finalize(score, mask, ok)
