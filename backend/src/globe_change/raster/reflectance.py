"""Sentinel-2 L2A digital numbers -> surface reflectance."""

import numpy as np
from numpy.typing import NDArray

# From processing baseline 04.00 (data from 25 Jan 2022 on) ESA adds this offset to BOA values.
BOA_OFFSET = 1000
_SCALE = 1.0 / 10000.0


def _baseline_tuple(processing_baseline: str) -> tuple[int, ...]:
    return tuple(int(p) for p in processing_baseline.split("."))


def to_reflectance(dn: NDArray[np.generic], processing_baseline: str) -> NDArray[np.float32]:
    """Convert L2A DNs to reflectance. DN 0 (nodata) becomes NaN; negatives clip to 0."""
    out = dn.astype(np.float32)
    nodata = dn == 0
    if _baseline_tuple(processing_baseline) >= (4, 0):
        out -= BOA_OFFSET
    out *= np.float32(_SCALE)
    np.clip(out, 0.0, None, out=out)
    out[nodata] = np.nan
    return out
