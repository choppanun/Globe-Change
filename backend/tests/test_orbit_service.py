from datetime import UTC, datetime, timedelta

from globe_change.orbits.service import MAX_MISS_KM, OrbitInfo, OrbitUnavailable, orbit_for_scene
from globe_change.orbits.spacetrack import NullTleSource, Tle
from tests.helpers import subpoint, vanguard

T0 = datetime(2000, 6, 27, 20, 0, tzinfo=UTC)
ACQUIRED = T0 - timedelta(minutes=10)


class FakeTleSource:
    def __init__(self, tle: Tle | None) -> None:
        self.tle = tle
        self.asked: list[tuple[int, datetime]] = []

    def tle_near(self, norad_id: int, when: datetime) -> Tle | None:
        self.asked.append((norad_id, when))
        return self.tle


def test_returns_info_within_swath() -> None:
    tle = vanguard()
    src = FakeTleSource(tle)
    info = orbit_for_scene("Sentinel-2B", ACQUIRED, subpoint(tle, T0), src)
    assert isinstance(info, OrbitInfo)
    assert src.asked == [(42063, ACQUIRED)]
    assert info.norad_id == 42063 and info.tle == (tle.line1, tle.line2)
    assert info.epoch == tle.epoch
    assert abs((info.overpass_time - T0).total_seconds()) <= 1
    assert info.miss_distance_km < 1.0


def test_miss_beyond_swath_is_unavailable() -> None:
    r = orbit_for_scene("Sentinel-2B", ACQUIRED, (0.0, 60.0), FakeTleSource(vanguard()))
    assert isinstance(r, OrbitUnavailable)
    assert "km" in r.reason and str(int(MAX_MISS_KM)) in r.reason


def test_unknown_platform_is_unavailable() -> None:
    r = orbit_for_scene("landsat-8", ACQUIRED, (0.0, 0.0), FakeTleSource(vanguard()))
    assert isinstance(r, OrbitUnavailable) and "unknown platform" in r.reason


def test_tle_source_error_is_unavailable() -> None:
    r = orbit_for_scene("Sentinel-2B", ACQUIRED, (0.0, 0.0), NullTleSource())
    assert r == OrbitUnavailable("Space-Track credentials not configured")


def test_no_tle_is_unavailable() -> None:
    r = orbit_for_scene("Sentinel-2B", ACQUIRED, (0.0, 0.0), FakeTleSource(None))
    assert isinstance(r, OrbitUnavailable) and "element" in r.reason


def test_bad_tle_is_unavailable_not_raised() -> None:
    bad = Tle(42063, "1 garbage", "2 garbage", T0)
    r = orbit_for_scene("Sentinel-2B", ACQUIRED, (0.0, 0.0), FakeTleSource(bad))
    assert isinstance(r, OrbitUnavailable)


def test_transient_flags() -> None:
    # Permanent: re-running can't change the answer, so results may be cached.
    far = orbit_for_scene("Sentinel-2B", ACQUIRED, (0.0, 60.0), FakeTleSource(vanguard()))
    unknown = orbit_for_scene("landsat-8", ACQUIRED, (0.0, 0.0), FakeTleSource(vanguard()))
    assert isinstance(far, OrbitUnavailable) and not far.transient
    assert isinstance(unknown, OrbitUnavailable) and not unknown.transient
    # Transient: credentials/network may be fixed, so the next run must retry.
    for src in (NullTleSource(), FakeTleSource(None)):
        r = orbit_for_scene("Sentinel-2B", ACQUIRED, (0.0, 0.0), src)
        assert isinstance(r, OrbitUnavailable) and r.transient
