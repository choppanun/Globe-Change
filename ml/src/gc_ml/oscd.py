"""OSCD (Onera Satellite Change Detection) download and inspection.

Archive URLs and checksums are TorchGeo's (torchgeo/datasets/oscd.py, v0.3.1), with the
train-labels host moved from partage.mines-telecom.fr (certificate no longer valid) to
partage.imt.fr, which serves the same share with the same MD5. The labels
are CC BY-NC-SA, so everything stays in the git-ignored ml/data/.
"""

from __future__ import annotations

import hashlib
import zipfile
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Literal

import httpx
import rasterio
from rasterio.warp import transform_bounds

IMAGES_DIR = "Onera Satellite Change Detection dataset - Images"
LABELS_DIR: dict[str, str] = {
    "train": "Onera Satellite Change Detection dataset - Train Labels",
    "test": "Onera Satellite Change Detection dataset - Test Labels",
}
OSCD_FILES: dict[str, tuple[str, str]] = {
    f"{IMAGES_DIR}.zip": (
        "https://partage.imt.fr/index.php/s/gKRaWgRnLMfwMGo/download",
        "c50d4a2941da64e03a47ac4dec63d915",
    ),
    f"{LABELS_DIR['train']}.zip": (
        "https://partage.imt.fr/index.php/s/2D6n03k58ygBSpu/download",
        "4d2965af8170c705ebad3d6ee71b6990",
    ),
    f"{LABELS_DIR['test']}.zip": (
        "https://partage.imt.fr/index.php/s/gpStKn4Mpgfnr63/download",
        "8177d437793c522653c442aa4e66c617",
    ),
}

Split = Literal["train", "test"]


@dataclass(frozen=True)
class CityInfo:
    name: str
    split: Split
    crs: str | None
    bounds_lonlat: tuple[float, float, float, float] | None
    dates: tuple[date, date] | None


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(data_dir: Path) -> None:
    """Fetch (unless present with the right MD5), verify and extract all three archives."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, (url, md5) in OSCD_FILES.items():
        path = data_dir / name
        if not path.exists() or _md5(path) != md5:
            with httpx.stream("GET", url, follow_redirects=True, timeout=120) as r:
                r.raise_for_status()
                with path.open("wb") as f:
                    for chunk in r.iter_bytes():
                        f.write(chunk)
        if _md5(path) != md5:
            raise RuntimeError(f"MD5 mismatch for {name}")
        if not (data_dir / name.removesuffix(".zip")).exists():
            with zipfile.ZipFile(path) as z:
                z.extractall(data_dir)


def parse_dates(text: str) -> tuple[date, date]:
    """OSCD dates.txt: two lines whose last token is YYYYMMDD."""
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    if len(lines) != 2:
        raise ValueError(f"expected 2 date lines, got {len(lines)}")
    d1, d2 = (datetime.strptime(ln.split()[-1], "%Y%m%d").date() for ln in lines)
    return d1, d2


def _georef(city_dir: Path) -> tuple[str | None, tuple[float, float, float, float] | None]:
    for folder in ("imgs_1_rect", "imgs_1"):
        tifs = sorted((city_dir / folder).glob("*.tif"))
        if not tifs:
            continue
        with rasterio.open(tifs[0]) as src:
            if src.crs is None or src.transform.is_identity:
                continue
            bounds = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
            return src.crs.to_string(), (bounds[0], bounds[1], bounds[2], bounds[3])
    return None, None


def inspect(data_dir: Path) -> list[CityInfo]:
    """Every labelled city with its split (from the label archive it is in), CRS, lon/lat
    bounds and acquisition dates; None where the archive doesn't provide them."""
    cities = []
    for split, labels in LABELS_DIR.items():
        for label_dir in sorted(p for p in (data_dir / labels).glob("*") if p.is_dir()):
            city_dir = data_dir / IMAGES_DIR / label_dir.name
            dates_file = city_dir / "dates.txt"
            try:
                dates = parse_dates(dates_file.read_text()) if dates_file.exists() else None
            except ValueError:
                dates = None
            crs, bounds = _georef(city_dir)
            cities.append(CityInfo(label_dir.name, split, crs, bounds, dates))  # type: ignore[arg-type]
    return cities


def main() -> None:
    data_dir = Path(__file__).resolve().parents[2] / "data" / "raw"
    download(data_dir)
    cities = inspect(data_dir)
    for c in cities:
        print(f"{c.split:5} {c.name:14} crs={c.crs} dates={c.dates} bounds={c.bounds_lonlat}")
    usable = sum(c.crs is not None and c.dates is not None for c in cities)
    print(f"{usable}/{len(cities)} cities georeferenced with dates")


if __name__ == "__main__":
    main()
