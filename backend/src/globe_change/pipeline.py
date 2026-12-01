"""End-to-end analysis: scene selection -> bands -> change detection -> PNGs -> orbits."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import xarray as xr

from globe_change.detectors.base import Bands
from globe_change.detectors.registry import get_detector
from globe_change.geo import BBox
from globe_change.orbits.service import OrbitInfo, OrbitUnavailable, orbit_for_scene
from globe_change.orbits.spacetrack import TleSource
from globe_change.raster.loader import BandLoader
from globe_change.raster.reflectance import to_reflectance
from globe_change.raster.scl import invalid_fraction, valid_mask
from globe_change.render.geo import area_km2, to_wgs84
from globe_change.render.png import write_png
from globe_change.render.rgb import mask_to_rgba, to_rgba
from globe_change.scenes.select import WINDOW_DAYS, SceneChoice, SceneError, select_best
from globe_change.stac.search import StacSource, group_by_solar_day

RGB_BANDS = ("B04", "B03", "B02")


@dataclass(frozen=True)
class AnalysisRequest:
    bbox: BBox
    before: date
    after: date
    detector: str


@dataclass
class SceneSummary:
    image_path: Path
    datetime: datetime
    platform: str
    invalid_fraction: float
    item_ids: list[str]
    orbit: OrbitInfo | OrbitUnavailable


@dataclass
class AnalysisResult:
    bounds: tuple[float, float, float, float]
    before: SceneSummary
    after: SceneSummary
    change_path: Path
    detector: str
    area_km2: dict[str, float]


class SameSceneError(SceneError):
    def __init__(self, day: date) -> None:
        self.day = day
        super().__init__(
            f"before and after resolved to the same scene ({day.isoformat()}); "
            "pick dates further apart"
        )


def _choose(req: AnalysisRequest, target: date, stac: StacSource, loader: BandLoader,
            epsg: int) -> SceneChoice:
    window = timedelta(days=WINDOW_DAYS)
    items = stac.search(req.bbox, target - window, target + window)
    candidates = group_by_solar_day(items, lon=req.bbox.centroid()[0])
    return select_best(
        candidates,
        lambda c: invalid_fraction(np.asarray(loader.load_scl(c, req.bbox, epsg).values)),
        target,
    )


def _reflectance(ds: xr.Dataset, bands: tuple[str, ...], baseline: str) -> Bands:
    return {b: to_reflectance(np.asarray(ds[b].values), baseline) for b in bands}


def analyze(req: AnalysisRequest, stac: StacSource, loader: BandLoader, tles: TleSource,
            out_dir: Path, models_dir: Path = Path("models")) -> AnalysisResult:
    """Run the full analysis and write before.png, after.png, change.png into `out_dir`.

    Raises SceneError subclasses (user-facing) when no usable scene pair exists, and
    ModelNotTrainedError for the learned detector without a model in `models_dir`.
    """
    detector = get_detector(req.detector, models_dir)
    epsg = req.bbox.utm_epsg()

    before = _choose(req, req.before, stac, loader, epsg)
    after = _choose(req, req.after, stac, loader, epsg)
    if before.candidate.solar_day == after.candidate.solar_day:
        raise SameSceneError(before.candidate.solar_day)

    ds_before = loader.load_bands(before.candidate, req.bbox, epsg)
    ds_after = loader.load_bands(after.candidate, req.bbox, epsg)
    if ds_before.sizes != ds_after.sizes or ds_before.rio.transform() != ds_after.rio.transform():
        raise RuntimeError("before and after were loaded on different grids")

    needed = tuple(dict.fromkeys(detector.required_bands + RGB_BANDS))
    refl_before = _reflectance(ds_before, needed, before.candidate.processing_baseline)
    refl_after = _reflectance(ds_after, needed, after.candidate.processing_baseline)
    scl_before = np.asarray(ds_before["SCL"].values)
    scl_after = np.asarray(ds_after["SCL"].values)

    valid = valid_mask(scl_before) & valid_mask(scl_after)
    result = detector.detect(refl_before, refl_after, valid)
    pixel_m = abs(float(ds_before.rio.resolution()[0]))
    areas = area_km2(result.mask, pixel_size_m=pixel_m)

    like = ds_before["SCL"]
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {name: out_dir / f"{name}.png" for name in ("before", "after", "change")}
    # Imagery hides only no-data; clouds stay visible so the user sees why pixels were masked.
    for name, refl, scl in (("before", refl_before, scl_before),
                            ("after", refl_after, scl_after)):
        rgba = to_rgba(refl["B04"], refl["B03"], refl["B02"], scl != 0)
        image, _ = to_wgs84(rgba, like)
        write_png(paths[name], image)
    change_image, bounds = to_wgs84(mask_to_rgba(result.mask), like)
    write_png(paths["change"], change_image)

    centroid = req.bbox.centroid()

    def summary(choice: SceneChoice, path: Path) -> SceneSummary:
        c = choice.candidate
        return SceneSummary(
            image_path=path,
            datetime=c.datetime,
            platform=c.platform,
            invalid_fraction=choice.invalid_fraction,
            item_ids=[i.id for i in c.items],
            orbit=orbit_for_scene(c.platform, c.datetime, centroid, tles),
        )

    return AnalysisResult(
        bounds=bounds,
        before=summary(before, paths["before"]),
        after=summary(after, paths["after"]),
        change_path=paths["change"],
        detector=detector.name,
        area_km2=areas,
    )
