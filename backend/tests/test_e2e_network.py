"""End-to-end against real services. Excluded by default; run with `uv run pytest -m network`.

Uses the real Planetary Computer STAC/COGs and, if SPACETRACK_USER is set, Space-Track.
"""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from globe_change.api.app import create_app
from globe_change.config import Settings
from globe_change.detectors.learned import model_fingerprint
from globe_change.orbits.platforms import NORAD_IDS
from globe_change.orbits.service import MAX_MISS_KM
from globe_change.presets import PRESETS

pytestmark = pytest.mark.network

BACKEND_DIR = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def client() -> TestClient:
    # Reuse the developer's cache (backend/.cache) and .env so repeated runs are fast.
    settings = Settings(_env_file=BACKEND_DIR / ".env", cache_dir=BACKEND_DIR / ".cache",  # type: ignore[call-arg]
                        models_dir=BACKEND_DIR / "models")
    return TestClient(create_app(settings))


@pytest.mark.parametrize("preset", PRESETS, ids=[p.id for p in PRESETS])
def test_preset_end_to_end(client: TestClient, preset) -> None:  # type: ignore[no-untyped-def]
    if preset.detector == "urban" and model_fingerprint(BACKEND_DIR / "models") is None:
        pytest.skip("urban model not trained (run `make train`)")
    body = {
        "bbox": preset.bbox.as_list(),
        "before": preset.before.isoformat(),
        "after": preset.after.isoformat(),
        "detector": preset.detector,
    }
    resp = client.post("/api/analyze", json=body)
    assert resp.status_code == 200, resp.text
    r = resp.json()

    for url in (r["before"]["image_url"], r["after"]["image_url"], r["change"]["image_url"]):
        png = client.get(url)
        assert png.status_code == 200 and png.headers["content-type"] == "image/png"

    for side in ("before", "after"):
        scene = r[side]
        assert scene["platform"].lower() in NORAD_IDS
        assert scene["invalid_fraction"] <= 0.20

    assert r["change"]["area_km2"]["decrease"] > 0

    settings = Settings(_env_file=BACKEND_DIR / ".env")  # type: ignore[call-arg]
    if settings.spacetrack_user:
        for side in ("before", "after"):
            orbit = r[side]["orbit"]
            assert orbit is not None, r[side]["orbit_unavailable_reason"]
            assert orbit["miss_distance_km"] < MAX_MISS_KM
