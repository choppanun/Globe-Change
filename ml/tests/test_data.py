import numpy as np
import pytest

from gc_ml.data import PatchDataset, norm_stats
from gc_ml.prepare import UNKNOWN, Pair


def make_pair(h: int = 50, w: int = 40, name: str = "c") -> Pair:
    rng = np.random.default_rng(1)
    before = rng.uniform(0, 0.3, (6, h, w)).astype(np.float32)
    after = before.copy()
    before[:, 0, 0] = np.nan  # cloud in the before scene
    after[2, 1, 1] = np.nan  # one invalid band in the after scene
    label = np.zeros((h, w), np.uint8)
    label[5:10, 5:10] = 1
    label[-1, :] = UNKNOWN
    return Pair(name, "train", before, after, label, "L2A")


def test_norm_stats_ignore_nan() -> None:
    p = make_pair()
    mean, std = norm_stats([p])
    assert mean.shape == (6,) and std.shape == (6,)
    assert np.isfinite(mean).all() and (std > 0).all()
    both = np.concatenate([p.before[0].ravel(), p.after[0].ravel()])
    assert mean[0] == pytest.approx(np.nanmean(both), rel=1e-5)


def test_patches_in_bounds_and_mask_excludes_nan_and_unknown() -> None:  # Review Focus 5
    p = make_pair()
    mean, std = norm_stats([p])
    ds = PatchDataset([p], mean, std, patch=16, augment=False, seed=42, length=200)
    seen = 0
    for i in range(len(ds)):
        a, b, label, mask = ds[i]
        assert a.shape == (6, 16, 16) and b.shape == (6, 16, 16)
        assert label.shape == (1, 16, 16) and mask.shape == (1, 16, 16)
        assert np.isfinite(a.numpy()).all() and np.isfinite(b.numpy()).all()
        assert set(np.unique(label.numpy())) <= {0.0, 1.0}
        seen += int((~mask).sum())
    assert seen > 0  # some patches touch the NaN pixels or the UNKNOWN row


def test_full_window_mask_is_exact() -> None:
    p = make_pair(h=40, w=40)
    mean, std = norm_stats([p])
    a, b, label, mask = PatchDataset([p], mean, std, patch=40, augment=False, length=1)[0]
    m = mask.numpy()[0]
    assert not m[0, 0] and not m[1, 1] and not m[-1].any()
    assert m.sum() == 40 * 40 - 2 - 40
    assert label.numpy()[0, 5:10, 5:10].all()


def test_small_pair_is_padded_and_masked() -> None:
    p = make_pair(h=10, w=12)
    mean, std = norm_stats([p])
    a, b, label, mask = PatchDataset([p], mean, std, patch=16, augment=True, length=1)[0]
    assert a.shape == (6, 16, 16)
    assert mask.numpy().sum() <= 10 * 12


def test_deterministic_for_seed() -> None:
    p = make_pair()
    mean, std = norm_stats([p])
    d1 = PatchDataset([p], mean, std, patch=16, augment=True, seed=42, length=5)
    d2 = PatchDataset([p], mean, std, patch=16, augment=True, seed=42, length=5)
    for i in range(5):
        assert np.array_equal(d1[i][0].numpy(), d2[i][0].numpy())


def test_augment_keeps_inputs_and_label_aligned() -> None:
    p = make_pair(h=16, w=16)
    p.label[:] = 0
    p.label[2, 3] = 1
    p.after[:] = p.before
    p.after[:, 2, 3] = 5.0  # the changed pixel is also the bright one
    mean, std = norm_stats([p])
    ds = PatchDataset([p], mean, std, patch=16, augment=True, seed=7, length=20)
    for i in range(20):
        _, b, label, _ = ds[i]
        r, c = np.unravel_index(int(np.argmax(b.numpy()[0])), (16, 16))
        assert label.numpy()[0, r, c] == 1.0
