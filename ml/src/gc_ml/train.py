"""Train FC-Siam-diff on the prepared OSCD/L2A pairs and export it to ONNX.

Two training cities are held out for validation: they pick the best epoch and the decision
threshold. The test cities are not loaded here at all.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from numpy.typing import NDArray
from torch.utils.data import DataLoader

from gc_ml.data import PatchDataset, norm_stats, normalise, valid
from gc_ml.losses import bce_dice
from gc_ml.metrics import best_threshold
from gc_ml.model import Deployed, FCSiamDiff
from gc_ml.prepare import BANDS, ML_DIR, UNKNOWN, Pair

THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.05), 2)
DEFAULT_VAL = ["hongkong", "rennes"]  # mid-sized, ~2.5-3.5% change, unlike the others' extremes


@dataclass
class TrainConfig:
    epochs: int = 40
    lr: float = 1e-3
    batch: int = 16
    patch: int = 128
    val_cities: list[str] | None = None
    seed: int = 42
    # Class weight for change pixels: "sqrt" = sqrt(neg/pos), "ratio" = neg/pos. The full
    # ratio (~47) made the model over-predict: validation's best threshold hit the grid's 0.95.
    pos_weight: str = "sqrt"
    data_dir: Path = ML_DIR / "data" / "prepared"
    out_dir: Path = ML_DIR / "artifacts"
    models_dir: Path | None = field(default=ML_DIR.parent / "backend" / "models")


def device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_split(data_dir: Path, split: str) -> list[Pair]:
    pairs = [Pair.load(p) for p in sorted(data_dir.glob("*.npz"))]
    return [p for p in pairs if p.split == split]


def scoring_label(p: Pair) -> NDArray[np.uint8]:
    """The label with every pixel that isn't valid on both dates set to UNKNOWN."""
    return np.where(valid(p), p.label, UNKNOWN).astype(np.uint8)


@torch.no_grad()
def predict(model: torch.nn.Module, p: Pair, mean: NDArray[np.float64],
            std: NDArray[np.float64], dev: torch.device) -> NDArray[np.float32]:
    """Change probability for a whole city in one pass (the model takes any H x W)."""
    model.eval()
    a = torch.from_numpy(normalise(p.before, mean, std))[None].to(dev)
    b = torch.from_numpy(normalise(p.after, mean, std))[None].to(dev)
    prob = torch.sigmoid(model(a, b))[0, 0].float().cpu().numpy()
    return np.asarray(prob, np.float32)


def export_onnx(model: FCSiamDiff, mean: NDArray[np.float64], std: NDArray[np.float64],
                path: Path) -> Deployed:
    deployed = Deployed(model.cpu().eval(), torch.tensor(mean), torch.tensor(std)).eval()
    x = torch.rand(1, 6, 128, 128) * 0.3
    torch.onnx.export(
        deployed, (x, x), str(path), input_names=["before", "after"], output_names=["prob"],
        dynamic_axes={n: {0: "n", 2: "h", 3: "w"} for n in ("before", "after", "prob")},
        opset_version=17, dynamo=False,
    )
    return deployed


def check_onnx(deployed: Deployed, path: Path, p: Pair) -> float:
    """Max |onnxruntime - PyTorch| on one whole city, NaNs (clouds) included."""
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    before, after = p.before[None].astype(np.float32), p.after[None].astype(np.float32)
    got = sess.run(["prob"], {"before": before, "after": after})[0]
    with torch.no_grad():
        want = deployed(torch.from_numpy(before), torch.from_numpy(after)).numpy()
    return float(np.abs(got - want).max())


def main(cfg: TrainConfig) -> dict[str, object]:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    dev = device()
    pairs = load_split(cfg.data_dir, "train")
    val_names = cfg.val_cities or DEFAULT_VAL
    val = [p for p in pairs if p.city in val_names]
    train = [p for p in pairs if p.city not in val_names]
    if len(val) != len(val_names):
        raise ValueError(f"validation cities {val_names} not all among the training pairs")

    mean, std = norm_stats(train)
    pos = sum(int((valid(p) & (p.label == 1)).sum()) for p in train)
    neg = sum(int((valid(p) & (p.label == 0)).sum()) for p in train)
    pos_weight = neg / pos if cfg.pos_weight == "ratio" else math.sqrt(neg / pos)
    print(f"device {dev}; train {[p.city for p in train]}; val {val_names}; "
          f"pos_weight {pos_weight:.1f}")

    ds = PatchDataset(train, mean, std, patch=cfg.patch, augment=True, seed=cfg.seed)
    loader = DataLoader(ds, batch_size=cfg.batch, shuffle=False, num_workers=0)
    model = FCSiamDiff().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    steps = cfg.epochs * len(loader)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    val_labels = [scoring_label(p) for p in val]

    best: dict[str, object] = {"f1": -1.0}
    for epoch in range(cfg.epochs):
        t0 = time.time()
        ds.set_epoch(epoch)
        model.train()
        total = 0.0
        for a, b, label, mask in loader:
            a, b, label, mask = a.to(dev), b.to(dev), label.to(dev), mask.to(dev)
            opt.zero_grad()
            loss = bce_dice(model(a, b), label, mask, pos_weight)
            loss.backward()  # type: ignore[no-untyped-call]
            opt.step()
            sched.step()
            total += loss.item()
        probs = [predict(model, p, mean, std, dev) for p in val]
        t, f1 = best_threshold(probs, val_labels, THRESHOLDS)
        marker = ""
        if f1 > float(best["f1"]):  # type: ignore[arg-type]
            best = {"f1": f1, "threshold": t, "epoch": epoch + 1,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            marker = "  *"
        print(f"epoch {epoch + 1:3d}  loss {total / len(loader):.4f}  val F1 {f1:.3f} "
              f"@ {t:.2f}  ({time.time() - t0:.0f}s){marker}", flush=True)

    model.load_state_dict(best["state"])  # type: ignore[arg-type]
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = cfg.out_dir / "urban.onnx"
    deployed = export_onnx(model, mean, std, onnx_path)
    diff = check_onnx(deployed, onnx_path, val[0])
    print(f"ONNX vs PyTorch on {val[0].city}: max |diff| {diff:.2e}")
    if diff > 1e-4:
        raise RuntimeError(f"ONNX export disagrees with PyTorch ({diff:.2e} > 1e-4)")

    meta: dict[str, object] = {
        "bands": list(BANDS),
        "threshold": best["threshold"],
        "val_f1": round(float(best["f1"]), 4),  # type: ignore[arg-type]
        "best_epoch": best["epoch"],
        "epochs": cfg.epochs,
        "train_cities": [p.city for p in train],
        "val_cities": val_names,
        "seed": cfg.seed,
        "config": {k: v for k, v in asdict(cfg).items() if not k.endswith("_dir")},
        "norm_mean": [round(float(x), 6) for x in mean],
        "norm_std": [round(float(x), 6) for x in std],
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (cfg.out_dir / "urban.json").write_text(json.dumps(meta, indent=2) + "\n")
    if cfg.models_dir is not None:
        cfg.models_dir.mkdir(parents=True, exist_ok=True)
        for name in ("urban.onnx", "urban.json"):
            shutil.copy2(cfg.out_dir / name, cfg.models_dir / name)
    print(f"best epoch {best['epoch']}: val F1 {best['f1']:.3f} at threshold "
          f"{best['threshold']}; wrote {onnx_path}")
    return meta


def cli() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    ap.add_argument("--lr", type=float, default=TrainConfig.lr)
    ap.add_argument("--val", nargs="+", default=None, help="validation cities")
    ap.add_argument("--pos-weight", choices=["sqrt", "ratio"], default=TrainConfig.pos_weight)
    args = ap.parse_args()
    main(TrainConfig(epochs=args.epochs, lr=args.lr, val_cities=args.val,
                     pos_weight=args.pos_weight))


if __name__ == "__main__":
    cli()
