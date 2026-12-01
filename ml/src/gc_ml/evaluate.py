"""Score the exported model and the ΔNDBI baseline on the OSCD test cities, once.

The model runs from the exported ONNX file through onnxruntime (what the app will run), with
the threshold chosen on validation data. The baseline threshold is tuned on the training
cities. Results go into the marked section of ml/RESULTS.md and ml/artifacts/.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray
from PIL import Image, ImageDraw

from gc_ml import baseline
from gc_ml.metrics import confusion, scores
from gc_ml.prepare import ML_DIR, Pair
from gc_ml.train import load_split, scoring_label

ARTIFACTS = ML_DIR / "artifacts"
RESULTS_MD = ML_DIR / "RESULTS.md"
START, END = "<!-- results:start -->", "<!-- results:end -->"


@dataclass
class CityScore:
    city: str
    change: float
    model: dict[str, float]
    ndbi: dict[str, float]


def model_prob(sess: ort.InferenceSession, p: Pair) -> NDArray[np.float32]:
    out = sess.run(["prob"], {"before": p.before[None].astype(np.float32),
                              "after": p.after[None].astype(np.float32)})[0]
    return np.asarray(out[0, 0], np.float32)


def _rgb(p: Pair) -> NDArray[np.uint8]:
    rgb = np.nan_to_num(p.after[[2, 1, 0]].transpose(1, 2, 0), nan=0.0)
    return np.asarray(np.clip(rgb / 0.3, 0, 1) * 255, np.uint8)


def _overlay(pred: NDArray[np.bool_], label: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """TP white, FP red, FN cyan, TN dark, not scored grey."""
    img = np.full((*label.shape, 3), 30, np.uint8)
    t = label == 1
    img[pred & t] = (255, 255, 255)
    img[pred & (label == 0)] = (230, 60, 60)
    img[~pred & t] = (60, 200, 230)
    img[label == 255] = (90, 90, 90)
    return img


def example_png(p: Pair, label: NDArray[np.uint8], model: NDArray[np.bool_],
                base: NDArray[np.bool_], path: Path) -> None:
    truth = np.full((*label.shape, 3), 30, np.uint8)
    truth[label == 1] = (255, 255, 255)
    truth[label == 255] = (90, 90, 90)
    panels = [("after (RGB)", _rgb(p)), ("label", truth),
              ("model", _overlay(model, label)), ("dNDBI baseline", _overlay(base, label))]
    h, w = label.shape
    gap, head = 8, 18
    canvas = Image.new("RGB", (4 * w + 3 * gap, h + head), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for i, (title, arr) in enumerate(panels):
        x = i * (w + gap)
        canvas.paste(Image.fromarray(arr), (x, head))
        draw.text((x + 2, 3), f"{p.city}: {title}" if i == 0 else title, fill=(0, 0, 0))
    canvas.save(path)


def _fmt(s: dict[str, float]) -> str:
    return " | ".join(f"{s[k]:.3f}" for k in ("precision", "recall", "f1", "iou"))


def main() -> None:
    meta = json.loads((ARTIFACTS / "urban.json").read_text())
    sess = ort.InferenceSession(str(ARTIFACTS / "urban.onnx"),
                                providers=["CPUExecutionProvider"])
    t_base = baseline.tune_threshold(load_split(ML_DIR / "data" / "prepared", "train"))
    test = load_split(ML_DIR / "data" / "prepared", "test")  # the only time they're loaded

    pooled = {"model": np.zeros(4, np.int64), "ndbi": np.zeros(4, np.int64)}
    rows: list[CityScore] = []
    masks = {}
    for p in test:
        label = scoring_label(p)
        m = model_prob(sess, p) >= meta["threshold"]
        b = baseline.predict(p, t_base)
        cm, cb = confusion(m, label), confusion(b, label)
        pooled["model"] += cm
        pooled["ndbi"] += cb
        rows.append(CityScore(p.city, float((label == 1).sum() / (label != 255).sum()),
                              scores(*cm[:3]), scores(*cb[:3])))
        masks[p.city] = (p, label, m, b)

    summary = {k: scores(*(int(x) for x in v[:3])) for k, v in pooled.items()}
    ex_dir = ARTIFACTS / "examples"
    ex_dir.mkdir(parents=True, exist_ok=True)
    by_f1 = sorted(rows, key=lambda r: r.model["f1"])
    picks = {"best": by_f1[-1], "median": by_f1[len(by_f1) // 2], "worst": by_f1[0]}
    for tag, r in picks.items():
        example_png(*masks[r.city], ex_dir / f"{tag}_{r.city}.png")

    (ARTIFACTS / "results.json").write_text(json.dumps(
        {"threshold_model": meta["threshold"], "threshold_ndbi": t_base,
         "pooled": summary, "cities": [asdict(r) for r in rows]}, indent=2) + "\n")

    lines = [
        START,
        f"Test cities: {len(test)} ({', '.join(p.city for p in test)}). Scored on pixels valid "
        "on both dates; pooled over all test pixels.",
        "",
        "| Method | Threshold (chosen on) | Precision | Recall | F1 | IoU |",
        "|---|---|---|---|---|---|",
        f"| FC-Siam-diff (ONNX) | p ≥ {meta['threshold']:.2f} (validation) | "
        f"{_fmt(summary['model'])} |",
        f"| ΔNDBI baseline | Δ ≥ {t_base:.2f} (train) | {_fmt(summary['ndbi'])} |",
        "",
        "| City | Change share | F1 model | F1 ΔNDBI |",
        "|---|---|---|---|",
        *(f"| {r.city} | {r.change:.1%} | {r.model['f1']:.3f} | {r.ndbi['f1']:.3f} |"
          for r in rows),
        "",
        "Examples (`ml/artifacts/examples/`, git-ignored): "
        + ", ".join(f"{tag} model F1 = {r.city}" for tag, r in picks.items()) + ".",
        END,
    ]
    text = RESULTS_MD.read_text()
    block = "\n".join(lines)
    if START in text:
        text = re.sub(re.escape(START) + ".*?" + re.escape(END), lambda _: block, text,
                      flags=re.S)
    else:
        text = text.rstrip() + "\n\n## Test results\n\n" + block + "\n"
    RESULTS_MD.write_text(text)
    print(block)


if __name__ == "__main__":
    main()
