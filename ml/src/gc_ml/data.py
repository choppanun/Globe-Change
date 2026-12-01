"""Normalisation statistics and random training patches from prepared pairs."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch.utils.data import Dataset

from gc_ml.prepare import UNKNOWN, Pair


def norm_stats(pairs: Sequence[Pair]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Per-band mean and std over every finite pixel of both dates (training pairs only)."""
    total = np.zeros(6)
    sq = np.zeros(6)
    n = np.zeros(6)
    for p in pairs:
        for img in (p.before, p.after):
            x = img.reshape(6, -1).astype(np.float64)
            ok = np.isfinite(x)
            total += np.where(ok, x, 0).sum(1)
            sq += np.where(ok, x * x, 0).sum(1)
            n += ok.sum(1)
    mean = total / n
    std = np.sqrt(np.maximum(sq / n - mean**2, 1e-12))
    return mean, std


def normalise(img: NDArray[np.float32], mean: NDArray[np.float64],
              std: NDArray[np.float64]) -> NDArray[np.float32]:
    """(x - mean) / std, NaN -> 0 (the band mean). Matches `model.Deployed`."""
    x = (img - mean[:, None, None]) / std[:, None, None]
    return np.nan_to_num(x, nan=0.0).astype(np.float32)


def valid(p: Pair) -> NDArray[np.bool_]:
    """Pixels usable for training and scoring: labelled, and every band finite on both dates."""
    finite = np.isfinite(p.before).all(0) & np.isfinite(p.after).all(0)
    return np.asarray(finite & (p.label != UNKNOWN), np.bool_)


class PatchDataset(Dataset[tuple[Tensor, Tensor, Tensor, Tensor]]):
    """`length` random patch x patch windows, cities weighted by area. Item i is a pure function
    of (seed, epoch, i), so runs are reproducible. Pairs smaller than a patch are padded with
    masked pixels."""

    def __init__(self, pairs: Sequence[Pair], mean: NDArray[np.float64],
                 std: NDArray[np.float64], patch: int = 128, augment: bool = True,
                 seed: int = 42, length: int | None = None) -> None:
        self.patch, self.augment, self.seed, self.epoch = patch, augment, seed, 0
        self.items: list[tuple[NDArray[np.float32], NDArray[np.float32],
                               NDArray[np.float32], NDArray[np.bool_]]] = []
        for p in pairs:
            a, b = normalise(p.before, mean, std), normalise(p.after, mean, std)
            label = (p.label == 1).astype(np.float32)
            mask = valid(p)
            ph, pw = max(0, patch - label.shape[0]), max(0, patch - label.shape[1])
            if ph or pw:
                a = np.pad(a, ((0, 0), (0, ph), (0, pw)))
                b = np.pad(b, ((0, 0), (0, ph), (0, pw)))
                label = np.pad(label, ((0, ph), (0, pw)))
                mask = np.pad(mask, ((0, ph), (0, pw)), constant_values=False)
            self.items.append((a, b, label, mask))
        areas = np.array([m.size for *_, m in self.items], np.float64)
        self.weights = areas / areas.sum()
        # By default, enough patches to cover the total area about twice per epoch.
        self.length = length or max(1, int(2 * areas.sum() / patch**2))

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, i: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        rng = np.random.default_rng((self.seed, self.epoch, i))
        a, b, label, mask = self.items[int(rng.choice(len(self.items), p=self.weights))]
        h, w = label.shape
        r = int(rng.integers(0, h - self.patch + 1))
        c = int(rng.integers(0, w - self.patch + 1))
        win = np.s_[r:r + self.patch, c:c + self.patch]
        arrs = [a[(slice(None), *win)], b[(slice(None), *win)], label[win][None], mask[win][None]]
        if self.augment:
            k, flip = int(rng.integers(0, 4)), bool(rng.integers(0, 2))
            arrs = [np.rot90(x, k, axes=(1, 2)) for x in arrs]
            if flip:
                arrs = [x[:, :, ::-1] for x in arrs]
        ta, tb, tl, tm = (torch.from_numpy(np.ascontiguousarray(x)) for x in arrs)
        return ta, tb, tl, tm
