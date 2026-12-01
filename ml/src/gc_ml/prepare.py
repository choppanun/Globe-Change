"""Build training pairs: OSCD locations, dates and labels on L2A imagery from the app's own
pipeline (approach A in the design), so the model trains on what it will see at inference.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import rasterio
import xarray as xr
from globe_change.geo import BBox
from globe_change.raster.loader import BandLoader, CachedBandLoader, OdcBandLoader
from globe_change.raster.reflectance import to_reflectance
from globe_change.raster.scl import invalid_fraction, valid_mask
from globe_change.stac.search import (
    DayCandidate,
    PlanetaryComputerStac,
    StacSource,
    group_by_solar_day,
)
from numpy.typing import NDArray
from PIL import Image
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.warp import reproject

from gc_ml.oscd import IMAGES_DIR, LABELS_DIR, CityInfo, inspect

BANDS = ("B02", "B03", "B04", "B08", "B11", "B12")
UNKNOWN = 255  # label value: not covered by the OSCD label
MAX_DAYS = 3
MAX_INVALID = 0.20
MAX_DROPPED = 4

ML_DIR = Path(__file__).resolve().parents[2]


class TooManyDroppedError(RuntimeError):
    pass


@dataclass
class Pair:
    city: str
    split: str
    before: NDArray[np.float32]  # 6 x H x W reflectance, NaN = nodata/cloud
    after: NDArray[np.float32]
    label: NDArray[np.uint8]  # H x W: 0 no change, 1 change, 255 unknown
    source: str  # "L2A" or "L1C"
    meta: dict[str, str] = field(default_factory=dict)

    def save(self, path: Path) -> None:
        np.savez_compressed(path, before=self.before, after=self.after, label=self.label,
                            meta=json.dumps({"city": self.city, "split": self.split,
                                             "source": self.source, **self.meta}))

    @classmethod
    def load(cls, path: Path) -> Pair:
        with np.load(path) as z:
            meta = json.loads(str(z["meta"]))
            return cls(meta.pop("city"), meta.pop("split"), z["before"], z["after"],
                       z["label"], meta.pop("source"), meta)


def warp_label(label: NDArray[np.uint8], src_crs: str | CRS, src_transform: Affine,
               dst_like: xr.DataArray) -> NDArray[np.uint8]:
    """Nearest-neighbour warp of a label raster onto `dst_like`'s grid; uncovered -> 255."""
    dst = np.full(dst_like.shape, UNKNOWN, np.uint8)
    reproject(
        source=label.astype(np.uint8),
        destination=dst,
        src_transform=src_transform,
        src_crs=src_crs,
        dst_transform=dst_like.rio.transform(),
        dst_crs=dst_like.rio.crs,
        resampling=Resampling.nearest,
        src_nodata=None,
        dst_nodata=UNKNOWN,
        init_dest_nodata=True,
    )
    return dst


def nearest_clear_day(candidates: Sequence[DayCandidate], target: date,
                      score: Callable[[DayCandidate], float], max_days: int = MAX_DAYS,
                      max_invalid: float = MAX_INVALID) -> tuple[DayCandidate, float] | None:
    """The closest day to `target` (within max_days) that is clear enough; ties -> clearer."""
    best: tuple[int, float, DayCandidate] | None = None
    for c in candidates:
        gap = abs((c.solar_day - target).days)
        if gap > max_days:
            continue
        frac = score(c)
        if frac <= max_invalid and (best is None or (gap, frac) < (best[0], best[1])):
            best = (gap, frac, c)
    return (best[2], best[1]) if best else None


def _label_grid(city_dir: Path) -> tuple[CRS, Affine, tuple[int, int]]:
    """OSCD's change map shares the grid of the 10 m bands in imgs_1/."""
    b02 = next(iter(sorted((city_dir / "imgs_1").glob("*B02.tif"))))
    with rasterio.open(b02) as src:
        return src.crs, src.transform, src.shape


def _read_label(data_dir: Path, city: CityInfo) -> NDArray[np.uint8]:
    path = data_dir / LABELS_DIR[city.split] / city.name / "cm" / "cm.png"
    with Image.open(path) as im:
        return (np.asarray(im.convert("L")) > 0).astype(np.uint8)


def load_l2a_pair(city: CityInfo, data_dir: Path, stac: StacSource,
                  loader: BandLoader) -> Pair | str:
    """The city's pair on L2A, or a drop reason."""
    if city.bounds_lonlat is None or city.dates is None:
        return "not georeferenced or no dates"
    bbox = BBox(*city.bounds_lonlat)
    epsg = bbox.utm_epsg()
    chosen = []
    for which, target in zip(("before", "after"), city.dates, strict=True):
        window = timedelta(days=MAX_DAYS)
        days = group_by_solar_day(stac.search(bbox, target - window, target + window),
                                  lon=bbox.centroid()[0])
        pick = nearest_clear_day(
            days, target,
            lambda c: invalid_fraction(np.asarray(loader.load_scl(c, bbox, epsg).values)))
        if pick is None:
            return f"{which}: no L2A scene ≤{MAX_INVALID:.0%} invalid within ±{MAX_DAYS} days"
        chosen.append(pick)

    stacks, grids = [], []
    for cand, _ in chosen:
        ds = loader.load_bands(cand, bbox, epsg)
        refl = np.stack([to_reflectance(np.asarray(ds[b].values), cand.processing_baseline)
                         for b in BANDS])
        refl[:, ~valid_mask(np.asarray(ds["SCL"].values))] = np.nan
        stacks.append(refl.astype(np.float32))
        grids.append(ds)
    if grids[0].sizes != grids[1].sizes or grids[0].rio.transform() != grids[1].rio.transform():
        return "before and after loaded on different grids"

    city_dir = data_dir / IMAGES_DIR / city.name
    crs, transform, shape = _label_grid(city_dir)
    label = _read_label(data_dir, city)
    if label.shape != shape:
        return f"label shape {label.shape} != imgs_1 grid {shape}"
    warped = warp_label(label, crs, transform, grids[0]["SCL"])
    meta = {
        "before_day": chosen[0][0].solar_day.isoformat(),
        "after_day": chosen[1][0].solar_day.isoformat(),
        "before_invalid": f"{chosen[0][1]:.4f}",
        "after_invalid": f"{chosen[1][1]:.4f}",
        "epsg": str(epsg),
    }
    return Pair(city.name, city.split, stacks[0], stacks[1], warped, "L2A", meta)


def build_all(cities: Sequence[CityInfo], data_dir: Path, out_dir: Path,
              load: Callable[[CityInfo], Pair | str] | None = None) -> list[str]:
    """Write out_dir/<city>.npz for every usable city; return the drop reasons."""
    if load is None:
        cache = ML_DIR.parent / "backend" / ".cache"  # share the app's STAC/band caches
        stac, loader = PlanetaryComputerStac(cache), CachedBandLoader(OdcBandLoader(), cache)
        load = lambda c: load_l2a_pair(c, data_dir, stac, loader)  # noqa: E731
    out_dir.mkdir(parents=True, exist_ok=True)
    drops: list[str] = []
    for city in cities:
        result = load(city)
        if isinstance(result, str):
            drops.append(f"{city.name}: {result}")
            if len(drops) > MAX_DROPPED:
                raise TooManyDroppedError("; ".join(drops))
            continue
        result.save(out_dir / f"{city.name}.npz")
    return drops


def main() -> None:
    data_dir = ML_DIR / "data" / "raw"
    out_dir = ML_DIR / "data" / "prepared"
    cities = inspect(data_dir)
    drops = build_all(cities, data_dir, out_dir)
    for p in sorted(out_dir.glob("*.npz")):
        pair = Pair.load(p)
        known = pair.label != UNKNOWN
        print(f"{pair.split:5} {pair.city:12} {pair.label.shape} days {pair.meta['before_day']}"
              f" → {pair.meta['after_day']}  change {pair.label[known].mean():.2%}"
              f"  label coverage {known.mean():.1%}")
    print("dropped:", drops or "none")


if __name__ == "__main__":
    main()
