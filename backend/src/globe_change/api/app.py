"""FastAPI application: presets, synchronous analysis, cached result files."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles

from globe_change.api.models import (
    AnalyzeRequest,
    AnalyzeResponse,
    ChangeModel,
    LiveTleModel,
    LiveTlesResponse,
    OrbitModel,
    PresetModel,
    SceneModel,
)
from globe_change.config import PIPELINE_VERSION, Settings
from globe_change.detectors.learned import ModelNotTrainedError, model_fingerprint
from globe_change.geo import BBox
from globe_change.orbits.celestrak import (
    CelesTrakClient,
    LiveTleSource,
    LiveTlesUnavailableError,
)
from globe_change.orbits.service import OrbitInfo, OrbitUnavailable
from globe_change.orbits.spacetrack import NullTleSource, SpaceTrackClient, TleSource
from globe_change.pipeline import AnalysisRequest, AnalysisResult, SceneSummary, analyze
from globe_change.presets import PRESETS
from globe_change.raster.loader import BandLoader, CachedBandLoader, OdcBandLoader
from globe_change.scenes.select import SceneError
from globe_change.stac.search import PlanetaryComputerStac, StacSource


@dataclass
class Deps:
    stac: StacSource
    loader: BandLoader
    tles: TleSource
    live: LiveTleSource | None = None  # None -> CelesTrakClient on the cache dir


def default_deps(settings: Settings) -> Deps:
    tles: TleSource
    if settings.spacetrack_user and settings.spacetrack_password:
        tles = SpaceTrackClient(settings.spacetrack_user, settings.spacetrack_password,
                                settings.cache_dir)
    else:
        tles = NullTleSource()
    return Deps(
        stac=PlanetaryComputerStac(settings.cache_dir),
        loader=CachedBandLoader(OdcBandLoader(), settings.cache_dir),
        tles=tles,
        live=CelesTrakClient(settings.cache_dir),
    )


def result_id(req: AnalyzeRequest, model: str | None = None) -> str:
    """Cache key. `model` is the learned model's fingerprint, so retraining never serves
    results computed with an older model."""
    normalized: dict[str, object] = {
        "bbox": [round(x, 6) for x in req.bbox],
        "before": req.before.isoformat(),
        "after": req.after.isoformat(),
        "detector": req.detector,
        "v": PIPELINE_VERSION,
    }
    if req.detector == "urban":
        normalized["model"] = model
    return hashlib.sha256(json.dumps(normalized, sort_keys=True).encode()).hexdigest()[:16]


def _scene(s: SceneSummary, url: str) -> SceneModel:
    orbit = None
    reason = None
    if isinstance(s.orbit, OrbitInfo):
        orbit = OrbitModel(
            norad_id=s.orbit.norad_id,
            tle=s.orbit.tle,
            epoch=s.orbit.epoch,
            overpass_time=s.orbit.overpass_time,
            miss_distance_km=round(s.orbit.miss_distance_km, 1),
        )
    else:
        reason = s.orbit.reason
    return SceneModel(
        image_url=url,
        datetime=s.datetime,
        platform=s.platform,
        invalid_fraction=round(s.invalid_fraction, 4),
        item_ids=s.item_ids,
        orbit=orbit,
        orbit_unavailable_reason=reason,
    )


def _response(rid: str, r: AnalysisResult) -> AnalyzeResponse:
    base = f"/results/{rid}"
    return AnalyzeResponse(
        id=rid,
        bounds=r.bounds,
        before=_scene(r.before, f"{base}/{r.before.image_path.name}"),
        after=_scene(r.after, f"{base}/{r.after.image_path.name}"),
        change=ChangeModel(
            image_url=f"{base}/{r.change_path.name}",
            detector=r.detector,
            area_km2={k: round(v, 4) for k, v in r.area_km2.items()},
        ),
    )


def _cacheable(r: AnalysisResult) -> bool:
    return not any(isinstance(s.orbit, OrbitUnavailable) and s.orbit.transient
                   for s in (r.before, r.after))


def create_app(settings: Settings | None = None, deps: Deps | None = None) -> FastAPI:
    settings = settings or Settings()
    deps = deps or default_deps(settings)
    results_dir = Path(settings.cache_dir) / "results"
    live: LiveTleSource = deps.live or CelesTrakClient(settings.cache_dir)

    app = FastAPI(title="Globe-Change", version=PIPELINE_VERSION)

    @app.get("/api/presets", response_model=list[PresetModel])
    def presets() -> list[PresetModel]:
        return [
            PresetModel(id=p.id, name=p.name, description=p.description, bbox=p.bbox.as_list(),
                        before=p.before, after=p.after, detector=p.detector)
            for p in PRESETS
        ]

    @app.post("/api/analyze", response_model=AnalyzeResponse)
    async def analyze_endpoint(req: AnalyzeRequest) -> AnalyzeResponse:
        model = model_fingerprint(settings.models_dir) if req.detector == "urban" else None
        rid = result_id(req, model)
        out_dir = results_dir / rid
        cached = out_dir / "result.json"
        if cached.exists():
            return AnalyzeResponse.model_validate_json(cached.read_text())
        request = AnalysisRequest(BBox.from_list(req.bbox), req.before, req.after, req.detector)
        try:
            result = await run_in_threadpool(
                analyze, request, deps.stac, deps.loader, deps.tles, out_dir,
                settings.models_dir,
            )
        except (SceneError, ModelNotTrainedError) as e:
            raise HTTPException(status_code=422, detail=str(e)) from e
        response = _response(rid, result)
        if _cacheable(result):
            tmp = cached.with_suffix(".tmp")
            tmp.write_text(response.model_dump_json())
            tmp.replace(cached)
        return response

    @app.get("/api/live/tles", response_model=LiveTlesResponse)
    async def live_tles() -> LiveTlesResponse:
        try:
            data = await run_in_threadpool(live.live_tles)
        except LiveTlesUnavailableError as e:
            raise HTTPException(status_code=503, detail=str(e)) from e
        return LiveTlesResponse(
            fetched_at=data.fetched_at,
            stale=data.stale,
            satellites=[
                LiveTleModel(platform=s.platform, norad_id=s.norad_id,
                             tle=(s.line1, s.line2), epoch=s.epoch)
                for s in data.satellites
            ],
        )

    results_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/results", StaticFiles(directory=results_dir), name="results")
    return app


app = create_app()
