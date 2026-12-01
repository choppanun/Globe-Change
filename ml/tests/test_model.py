import numpy as np
import torch

from gc_ml.losses import bce_dice
from gc_ml.model import FCSiamDiff


def test_forward_shapes_any_size() -> None:
    model = FCSiamDiff().eval()
    for h, w in ((64, 64), (96, 128), (75, 101)):
        a, b = torch.randn(2, 6, h, w), torch.randn(2, 6, h, w)
        with torch.no_grad():
            assert model(a, b).shape == (2, 1, h, w)


def test_parameter_count_in_budget() -> None:
    n = sum(p.numel() for p in FCSiamDiff().parameters())
    assert 1_000_000 <= n <= 2_500_000


def test_swap_symmetric() -> None:
    torch.manual_seed(0)
    model = FCSiamDiff().eval()
    a, b = torch.randn(1, 6, 64, 64), torch.randn(1, 6, 64, 64)
    with torch.no_grad():
        assert torch.allclose(model(a, b), model(b, a), atol=1e-6)


def test_bce_dice_ignores_masked_pixels_even_if_nan() -> None:  # Review Focus 5
    logits = torch.zeros(1, 1, 4, 4)
    target = torch.zeros(1, 1, 4, 4)
    mask = torch.ones(1, 1, 4, 4, dtype=torch.bool)
    mask[..., 0, :] = False
    base = bce_dice(logits, target, mask, pos_weight=5.0)
    logits2, target2 = logits.clone(), target.clone()
    logits2[..., 0, :] = float("nan")
    target2[..., 0, :] = 1.0
    other = bce_dice(logits2, target2, mask, pos_weight=5.0)
    assert torch.isfinite(other) and torch.allclose(base, other)


def test_bce_dice_gradients_finite_with_nan_in_masked_region() -> None:
    logits = torch.zeros(1, 1, 4, 4)
    logits[..., 0, 0] = float("nan")
    logits.requires_grad_(True)
    mask = torch.ones(1, 1, 4, 4, dtype=torch.bool)
    mask[..., 0, 0] = False
    bce_dice(logits, torch.ones(1, 1, 4, 4), mask, pos_weight=2.0).backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_tiny_overfit_reduces_loss() -> None:
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    a = torch.from_numpy(rng.normal(size=(1, 6, 64, 64)).astype(np.float32))
    b = a.clone()
    b[..., 20:40, 20:40] += 2.0  # the "new building"
    target = torch.zeros(1, 1, 64, 64)
    target[..., 20:40, 20:40] = 1.0
    mask = torch.ones_like(target, dtype=torch.bool)
    model = FCSiamDiff()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = []
    for _ in range(30):
        opt.zero_grad()
        loss = bce_dice(model(a, b), target, mask, pos_weight=3.0)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.7 * losses[0] and losses[-1] < min(losses[:10])
