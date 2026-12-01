from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def bce_dice(logits: Tensor, target: Tensor, mask: Tensor, pos_weight: float,
             eps: float = 1.0) -> Tensor:
    """Weighted BCE + soft Dice over the pixels where `mask` is true only. Masked pixels may
    hold anything, NaN included: they are replaced before any arithmetic, so neither the
    loss nor its gradient sees them."""
    m = mask.bool()
    logits = torch.where(m, logits, torch.zeros_like(logits))
    target = torch.where(m, target, torch.zeros_like(target))
    mf = m.float()
    n = mf.sum().clamp(min=1.0)
    bce = F.binary_cross_entropy_with_logits(
        logits, target, reduction="none",
        pos_weight=torch.tensor(pos_weight, device=logits.device))
    bce = (bce * mf).sum() / n
    p = torch.sigmoid(logits) * mf
    dice = 1 - (2 * (p * target).sum() + eps) / (p.sum() + target.sum() + eps)
    return bce + dice
