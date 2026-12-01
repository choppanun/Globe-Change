"""FC-Siam-diff (Daudt et al., 2018): a U-Net whose encoder runs on both dates with shared
weights; the decoder sees |enc(before) - enc(after)| at every level, so swapping the dates
gives the same output."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True),
    )


class FCSiamDiff(nn.Module):
    def __init__(self, in_ch: int = 6, base: int = 16, depth: int = 5) -> None:
        super().__init__()
        widths = [base * 2**i for i in range(depth)]  # 16, 32, 64, 128, 256
        self.enc = nn.ModuleList(
            _block(cin, cout) for cin, cout in zip([in_ch, *widths[:-1]], widths, strict=True))
        self.dec = nn.ModuleList(
            _block(deep + skip, skip) for deep, skip in zip(widths[:0:-1], widths[-2::-1],
                                                             strict=True))
        self.head = nn.Conv2d(widths[0], 1, 1)

    def _encode(self, x: Tensor) -> list[Tensor]:
        feats = []
        for i, block in enumerate(self.enc):
            x = block(x if i == 0 else F.max_pool2d(x, 2, ceil_mode=True))
            feats.append(x)
        return feats

    def forward(self, a: Tensor, b: Tensor) -> Tensor:
        diffs = [torch.abs(fa - fb) for fa, fb in zip(self._encode(a), self._encode(b),
                                                      strict=True)]
        x = diffs[-1]
        for block, skip in zip(self.dec, diffs[-2::-1], strict=True):
            # Upsample to the skip's exact size, so any H x W works (no multiple-of-16 rule).
            x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
            x = block(torch.cat([x, skip], dim=1))
        out: Tensor = self.head(x)
        return out


class Deployed(nn.Module):
    """What gets exported: reflectance in, probability out. Normalisation and the NaN -> 0
    (= band mean) fill used in training are part of the graph."""

    mean: Tensor
    std: Tensor

    def __init__(self, model: FCSiamDiff, mean: Tensor, std: Tensor) -> None:
        super().__init__()
        self.model = model
        self.register_buffer("mean", mean.reshape(1, -1, 1, 1).float())
        self.register_buffer("std", std.reshape(1, -1, 1, 1).float())

    def _prep(self, x: Tensor) -> Tensor:
        x = (x - self.mean) / self.std
        return torch.where(torch.isnan(x), torch.zeros_like(x), x)

    def forward(self, before: Tensor, after: Tensor) -> Tensor:
        return torch.sigmoid(self.model(self._prep(before), self._prep(after)))
