from datetime import date
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from globe_change.orbits.service import OrbitUnavailable
from globe_change.orbits.spacetrack import NullTleSource
from globe_change.pipeline import AnalysisRequest, SameSceneError, analyze
from globe_change.scenes.select import NoClearSceneError
from tests.fakes import SIZE, FakeLoader, FakeStac
from tests.helpers import BBOX

REQ = AnalysisRequest(BBOX, date(2017, 7, 15), date(2023, 7, 15), "ndvi")
PX_KM2 = 100 / 1e6


def test_end_to_end_with_fakes(tmp_path: Path) -> None:
    r = analyze(REQ, FakeStac(), FakeLoader(), NullTleSource(), tmp_path)
    assert r.area_km2["decrease"] == pytest.approx(16 * PX_KM2)
    assert r.area_km2["increase"] == 0
    assert {p.name for p in tmp_path.iterdir()} == {"before.png", "after.png", "change.png"}
    assert isinstance(r.before.orbit, OrbitUnavailable)
    assert r.before.platform == "Sentinel-2B" and r.detector == "ndvi"
    assert r.before.datetime.date() == date(2017, 7, 15)
    assert r.after.datetime.date() == date(2023, 7, 15)
    assert r.before.item_ids == ["S2B_20170715"] and r.before.invalid_fraction == 0.0
    assert r.change_path == tmp_path / "change.png"
    min_lon, min_lat, max_lon, max_lat = r.bounds
    assert min_lon < max_lon and min_lat < max_lat
    with Image.open(r.change_path) as im:
        assert im.mode == "RGBA" and np.asarray(im)[..., 3].max() > 0


def test_cloud_in_either_date_is_nodata(tmp_path: Path) -> None:
    scl = np.full((SIZE, SIZE), 4, np.uint8)
    scl[:2, :4] = 9  # half of the changed block is cloudy on 'after' (8/64 = 12.5% invalid)
    r = analyze(REQ, FakeStac(), FakeLoader(after_scl=scl), NullTleSource(), tmp_path)
    assert r.area_km2["decrease"] == pytest.approx(8 * PX_KM2)
    assert r.after.invalid_fraction == pytest.approx(8 / 64)


def test_too_cloudy_propagates(tmp_path: Path) -> None:
    cloudy = np.full((SIZE, SIZE), 9, np.uint8)
    with pytest.raises(NoClearSceneError):
        analyze(REQ, FakeStac(), FakeLoader(before_scl=cloudy), NullTleSource(), tmp_path)


def test_same_scene_rejected(tmp_path: Path) -> None:  # Review Focus 2
    req = AnalysisRequest(BBOX, date(2023, 7, 1), date(2023, 7, 20), "ndvi")
    with pytest.raises(SameSceneError, match="2023-07-10"):
        analyze(req, FakeStac(fixed_day=date(2023, 7, 10)), FakeLoader(), NullTleSource(),
                tmp_path)


def test_boa_offset_applied_per_scene(tmp_path: Path) -> None:
    # before (baseline 03.01) NIR DN 1500 and after (04.00) DN 2500 are both 0.15 reflectance
    flat = np.full((SIZE, SIZE), 0.15, np.float32)
    loader = FakeLoader(reflectance={"before": {"B08": flat}, "after": {"B08": flat}})
    r = analyze(REQ, FakeStac(baselines=("03.01", "04.00")), loader, NullTleSource(), tmp_path)
    assert r.area_km2 == {"decrease": 0.0, "increase": 0.0}
