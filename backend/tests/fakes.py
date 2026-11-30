"""In-memory stand-ins for the STAC source and band loader used by pipeline/API tests.

Scene: 8x8 pixels. Before: NIR 0.5 everywhere. After: NIR 0.1 in the top-left 4x4 block
(vegetation loss), 0.5 elsewhere. Red 0.1, green/blue 0.05, SCL 4 (vegetation).
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pystac
import xarray as xr

from globe_change.geo import BBox
from globe_change.raster.reflectance import BOA_OFFSET
from globe_change.stac.search import DayCandidate
from tests.helpers import dt, make_band_dataset, make_item

SIZE = 8


def to_dn(reflectance: np.ndarray, baseline: str) -> np.ndarray:
    offset = BOA_OFFSET if tuple(int(p) for p in baseline.split(".")) >= (4, 0) else 0
    return (np.round(reflectance * 10000) + offset).astype(np.uint16)


class FakeStac:
    """Returns one item per window, dated at the window centre (the target date)
    unless `fixed_day` pins every window to the same acquisition."""

    def __init__(self, baselines: tuple[str, str] = ("05.09", "05.09"),
                 fixed_day: date | None = None) -> None:
        self.baselines = baselines
        self.fixed_day = fixed_day
        self.calls = 0

    def search(self, bbox: BBox, start: date, end: date) -> list[pystac.Item]:
        self.calls += 1
        day = self.fixed_day or (start + timedelta(days=15))
        baseline = self.baselines[0] if self.calls % 2 == 1 else self.baselines[1]
        when = dt(day.year, day.month, day.day, 14, 5)
        return [make_item(f"S2B_{day:%Y%m%d}", when, baseline=baseline)]


class FakeLoader:
    """The first distinct solar day it is asked about is 'before', the next is 'after'."""

    def __init__(self, after_scl: np.ndarray | None = None,
                 before_scl: np.ndarray | None = None,
                 reflectance: dict[str, dict[str, np.ndarray]] | None = None) -> None:
        self.days: list[date] = []
        self.band_calls = 0
        self.scl = {
            "before": before_scl if before_scl is not None else np.full((SIZE, SIZE), 4, np.uint8),
            "after": after_scl if after_scl is not None else np.full((SIZE, SIZE), 4, np.uint8),
        }
        if reflectance is None:
            nir_after = np.full((SIZE, SIZE), 0.5, np.float32)
            nir_after[:4, :4] = 0.1
            reflectance = {
                "before": {"B08": np.full((SIZE, SIZE), 0.5, np.float32)},
                "after": {"B08": nir_after},
            }
        self.reflectance = reflectance

    def _side(self, c: DayCandidate) -> str:
        if c.solar_day not in self.days:
            self.days.append(c.solar_day)
        return "before" if self.days.index(c.solar_day) == 0 else "after"

    def _dataset(self, c: DayCandidate) -> xr.Dataset:
        side = self._side(c)
        full = np.full((SIZE, SIZE), 0.0, np.float32)
        refl = {"B02": full + 0.05, "B03": full + 0.05, "B04": full + 0.1,
                "B08": full + 0.5, "B11": full + 0.2, "B12": full + 0.1}
        refl.update(self.reflectance[side])
        arrays = {b: to_dn(v, c.processing_baseline) for b, v in refl.items()}
        arrays["SCL"] = self.scl[side]
        return make_band_dataset(arrays)

    def load_scl(self, c: DayCandidate, bbox: BBox, epsg: int) -> xr.DataArray:
        return self._dataset(c)["SCL"]

    def load_bands(self, c: DayCandidate, bbox: BBox, epsg: int) -> xr.Dataset:
        self.band_calls += 1
        return self._dataset(c)
