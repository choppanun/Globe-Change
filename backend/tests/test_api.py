from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from globe_change.api.app import Deps, create_app
from globe_change.config import Settings
from globe_change.orbits.spacetrack import NullTleSource, Tle
from tests.fakes import SIZE, FakeLoader, FakeStac
from tests.helpers import BBOX

REQ_JSON: dict[str, Any] = {
    "bbox": BBOX.as_list(),
    "before": "2017-07-15",
    "after": "2023-07-15",
    "detector": "ndvi",
}


def make_client(tmp_path: Path, stac: Any = None, loader: Any = None,
                tles: Any = None) -> TestClient:
    deps = Deps(stac or FakeStac(), loader or FakeLoader(), tles or NullTleSource())
    return TestClient(create_app(Settings(cache_dir=tmp_path), deps))


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    return make_client(tmp_path)


def test_presets_lists_abuna(client: TestClient) -> None:
    [p, *_] = client.get("/api/presets").json()
    assert p["id"] == "abuna" and p["detector"] == "ndvi"
    assert len(p["bbox"]) == 4 and p["before"] < p["after"]


def test_analyze_ok_and_pngs_served(client: TestClient) -> None:
    resp = client.post("/api/analyze", json=REQ_JSON)
    assert resp.status_code == 200, resp.text
    r = resp.json()
    assert len(r["id"]) == 16 and len(r["bounds"]) == 4
    for url in (r["before"]["image_url"], r["after"]["image_url"], r["change"]["image_url"]):
        assert url.startswith(f"/results/{r['id']}/")
        got = client.get(url)
        assert got.status_code == 200 and got.headers["content-type"] == "image/png"
    assert r["before"]["orbit"] is None
    assert "credentials" in r["before"]["orbit_unavailable_reason"]
    assert r["before"]["platform"] == "Sentinel-2B"
    assert r["before"]["item_ids"] == ["S2B_20170715"]
    assert r["change"]["detector"] == "ndvi"
    assert r["change"]["area_km2"]["decrease"] == pytest.approx(16 * 100 / 1e6)


def test_repeat_request_hits_cache(tmp_path: Path) -> None:
    loader = FakeLoader()
    client = make_client(tmp_path, loader=loader, tles=AlwaysTle())
    first = client.post("/api/analyze", json=REQ_JSON).json()
    calls = loader.band_calls
    second = client.post("/api/analyze", json=REQ_JSON).json()
    assert loader.band_calls == calls and first == second


def test_transient_orbit_failure_is_not_cached(tmp_path: Path) -> None:
    loader = FakeLoader()
    client = make_client(tmp_path, loader=loader)  # NullTleSource: "credentials not configured"
    client.post("/api/analyze", json=REQ_JSON)
    calls = loader.band_calls
    client.post("/api/analyze", json=REQ_JSON)
    assert loader.band_calls > calls


class AlwaysTle:
    """A TLE whose ground track passes over the request AOI at the scene time."""

    def tle_near(self, norad_id: int, when: datetime) -> Tle | None:
        from tests.helpers import vanguard

        return vanguard()


def test_orbit_serialised(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from globe_change.orbits import service

    t = datetime(2017, 7, 15, 14, 10, tzinfo=UTC)

    def fake_find(tle: Tle, start: datetime, centroid: tuple[float, float],
                  **_: Any) -> tuple[datetime, float]:
        return t, 12.3

    monkeypatch.setattr(service, "find_overpass", fake_find)
    r = make_client(tmp_path, tles=AlwaysTle()).post("/api/analyze", json=REQ_JSON).json()
    orbit = r["before"]["orbit"]
    assert orbit["norad_id"] == 42063 and len(orbit["tle"]) == 2
    assert orbit["miss_distance_km"] == 12.3
    assert datetime.fromisoformat(orbit["overpass_time"]) == t
    assert r["before"]["orbit_unavailable_reason"] is None


TOMORROW = (date.today() + timedelta(days=1)).isoformat()


@pytest.mark.parametrize(
    "patch",
    [
        {"bbox": [0, 0, 0.5, 0.1]},  # > 30 km
        {"bbox": [179.9, 0, -179.9, 0.1]},  # antimeridian
        {"bbox": [0, 0, 0.1]},  # wrong length
        {"before": "2015-01-01"},  # before Sentinel-2 L2A
        {"after": TOMORROW},  # future
        {"detector": "evi"},
        {"before": "2023-07-15", "after": "2023-07-01"},  # before >= after
        {"before": "2023-07-15", "after": "2023-07-15"},
    ],
)
def test_invalid_requests_422(client: TestClient, patch: dict[str, Any]) -> None:
    assert client.post("/api/analyze", json={**REQ_JSON, **patch}).status_code == 422


def test_scene_errors_are_422_with_message(tmp_path: Path) -> None:
    cloudy = np.full((SIZE, SIZE), 9, np.uint8)
    client = make_client(tmp_path, loader=FakeLoader(before_scl=cloudy))
    resp = client.post("/api/analyze", json=REQ_JSON)
    assert resp.status_code == 422
    detail = resp.json()["detail"]
    assert "20%" in detail and "2017-07-15" in detail and "100%" in detail


def test_same_scene_is_422(tmp_path: Path) -> None:
    client = make_client(tmp_path, stac=FakeStac(fixed_day=date(2023, 7, 10)))
    body = {**REQ_JSON, "before": "2023-07-01", "after": "2023-07-20"}
    resp = client.post("/api/analyze", json=body)
    assert resp.status_code == 422 and "same scene" in resp.json()["detail"]


def test_unknown_result_404(client: TestClient) -> None:
    assert client.get("/results/deadbeef/change.png").status_code == 404


class FakeLive:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail

    def live_tles(self):  # type: ignore[no-untyped-def]
        from globe_change.orbits.celestrak import LiveTle, LiveTles, LiveTlesUnavailableError

        if self.fail:
            raise LiveTlesUnavailableError("CelesTrak unreachable and no cached elements")
        t = datetime(2026, 11, 30, 12, tzinfo=UTC)
        sats = [LiveTle(f"Sentinel-2{c}", n, f"1 {n}", f"2 {n}", t)
                for c, n in (("A", 40697), ("B", 42063), ("C", 60989))]
        return LiveTles(fetched_at=t, stale=False, satellites=sats)


def test_live_tles_ok(tmp_path: Path) -> None:
    deps = Deps(FakeStac(), FakeLoader(), NullTleSource(), live=FakeLive())
    r = TestClient(create_app(Settings(cache_dir=tmp_path), deps)).get("/api/live/tles")
    assert r.status_code == 200
    body = r.json()
    assert body["stale"] is False and len(body["satellites"]) == 3
    assert body["satellites"][0] == {"platform": "Sentinel-2A", "norad_id": 40697,
                                     "tle": ["1 40697", "2 40697"],
                                     "epoch": "2026-11-30T12:00:00Z"}


def test_live_tles_unavailable_is_503(tmp_path: Path) -> None:
    deps = Deps(FakeStac(), FakeLoader(), NullTleSource(), live=FakeLive(fail=True))
    r = TestClient(create_app(Settings(cache_dir=tmp_path), deps)).get("/api/live/tles")
    assert r.status_code == 503 and "CelesTrak" in r.json()["detail"]


URBAN_JSON = {**REQ_JSON, "detector": "urban"}


def test_urban_without_model_is_422(tmp_path: Path) -> None:
    deps = Deps(FakeStac(), FakeLoader(), NullTleSource())
    app = create_app(Settings(cache_dir=tmp_path, models_dir=tmp_path / "models"), deps)
    resp = TestClient(app).post("/api/analyze", json=URBAN_JSON)
    assert resp.status_code == 422
    assert "urban detector not trained" in resp.json()["detail"]
    assert "make train" in resp.json()["detail"]


def test_urban_cache_key_changes_with_model(tmp_path: Path) -> None:  # Review Focus 4
    from tests.onnx_fixtures import make_model

    models = tmp_path / "models"
    make_model(models, threshold=0.5)
    loader = FakeLoader()
    deps = Deps(FakeStac(), loader, AlwaysTle())
    client = TestClient(create_app(Settings(cache_dir=tmp_path, models_dir=models), deps))
    first = client.post("/api/analyze", json=URBAN_JSON)
    assert first.status_code == 200, first.text
    assert first.json()["change"]["detector"] == "urban"
    calls = loader.band_calls
    assert client.post("/api/analyze", json=URBAN_JSON).json() == first.json()  # cached
    assert loader.band_calls == calls
    make_model(models, threshold=0.3)  # "retrained"
    second = client.post("/api/analyze", json=URBAN_JSON)
    assert loader.band_calls > calls and second.json()["id"] != first.json()["id"]
