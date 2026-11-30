from datetime import UTC, datetime, timedelta

from globe_change.orbits.overpass import find_overpass
from tests.helpers import subpoint, vanguard

T0 = datetime(2000, 6, 27, 20, 0, tzinfo=UTC)


def test_finds_known_subpoint() -> None:
    tle = vanguard()
    lon, lat = subpoint(tle, T0)
    t, miss = find_overpass(tle, T0 - timedelta(minutes=20), (lon, lat))
    assert abs((t - T0).total_seconds()) <= 1 and miss < 1.0
    assert t.tzinfo is not None


def test_respects_window() -> None:
    # T0 lies 70 min after start: outside the default +60 min window, so it can't be found.
    tle = vanguard()
    t, _ = find_overpass(tle, T0 - timedelta(minutes=70), subpoint(tle, T0))
    assert t <= T0 - timedelta(minutes=10)


def test_miss_distance_for_unreachable_latitude() -> None:
    # Vanguard's inclination is 34.3 deg: it never gets near 60 N.
    _, miss = find_overpass(vanguard(), T0, (0.0, 60.0))
    assert miss > 2000
