"""CelesTrak client against synthetic responses (no network)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest

from globe_change.orbits.celestrak import CelesTrakClient, LiveTlesUnavailableError

T0 = datetime(2026, 11, 30, 13, 0, tzinfo=UTC)


def tle_text(norad: int) -> str:
    # Line 1 epoch 26334.50124933 -> 2026-11-30 12:01:47.9 UTC
    return (
        f"SENTINEL-2X\n"
        f"1 {norad:05d}U 17013A   26334.50124933  .00000176  00000+0  83960-4 0  9995\n"
        f"2 {norad:05d}  98.5697  46.9048 0001158  92.0879 268.0436 14.30817397508423\n"
    )


class Server:
    def __init__(self) -> None:
        self.requests = 0
        self.fail: set[int] = set()
        self.body: str | None = None
        self.down = False

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests += 1
        if self.down:
            raise httpx.ConnectError("down", request=request)
        norad = int(request.url.params["CATNR"])
        assert request.url.params["FORMAT"] == "TLE"
        if norad in self.fail:
            return httpx.Response(500, text="oops")
        return httpx.Response(200, text=self.body if self.body is not None else tle_text(norad))


class Clock:
    def __init__(self) -> None:
        self.t = T0

    def __call__(self) -> datetime:
        return self.t


def client(tmp_path: Path, server: Server, clock: Clock) -> CelesTrakClient:
    return CelesTrakClient(tmp_path, http=httpx.Client(transport=httpx.MockTransport(server)),
                           now=clock)


def test_fetches_all_three_and_parses_epoch(tmp_path: Path) -> None:
    r = client(tmp_path, Server(), Clock()).live_tles()
    assert [s.platform for s in r.satellites] == ["Sentinel-2A", "Sentinel-2B", "Sentinel-2C"]
    assert [s.norad_id for s in r.satellites] == [40697, 42063, 60989]
    expected = datetime(2026, 11, 30, 12, 1, 47, 942000, tzinfo=UTC)
    assert abs((r.satellites[0].epoch - expected).total_seconds()) < 1
    assert r.stale is False and r.fetched_at == T0
    assert r.satellites[1].line1.startswith("1 42063")


def test_fresh_cache_skips_network(tmp_path: Path) -> None:
    server, clock = Server(), Clock()
    client(tmp_path, server, clock).live_tles()
    clock.t += timedelta(seconds=7199)
    client(tmp_path, server, clock).live_tles()  # new instance: disk cache, not memory
    assert server.requests == 3


def test_expired_cache_refetches(tmp_path: Path) -> None:
    server, clock = Server(), Clock()
    c = client(tmp_path, server, clock)
    c.live_tles()
    clock.t += timedelta(seconds=7201)
    r = c.live_tles()
    assert server.requests == 6 and r.fetched_at == clock.t


def test_failure_with_cache_serves_stale(tmp_path: Path) -> None:
    server, clock = Server(), Clock()
    c = client(tmp_path, server, clock)
    first = c.live_tles()
    clock.t += timedelta(hours=3)
    server.down = True
    r = c.live_tles()
    assert r.stale is True and r.fetched_at == first.fetched_at
    assert r.satellites == first.satellites


def test_non_tle_body_is_a_failure(tmp_path: Path) -> None:  # Review Focus 1
    server = Server()
    server.body = "No GP data found"
    with pytest.raises(LiveTlesUnavailableError, match="CelesTrak"):
        client(tmp_path, server, Clock()).live_tles()
    assert not list((tmp_path / "celestrak").glob("*.json"))


def test_mismatched_catalogue_number_is_a_failure(tmp_path: Path) -> None:
    server = Server()
    server.body = tle_text(25544)  # ISS lines returned for a Sentinel request
    with pytest.raises(LiveTlesUnavailableError):
        client(tmp_path, server, Clock()).live_tles()


def test_one_satellite_failing_fails_the_refresh(tmp_path: Path) -> None:  # Review Focus 3
    server, clock = Server(), Clock()
    server.fail = {60989}
    with pytest.raises(LiveTlesUnavailableError):
        client(tmp_path, server, clock).live_tles()
    server.fail = set()
    good = client(tmp_path, server, clock).live_tles()
    clock.t += timedelta(hours=3)
    server.fail = {60989}
    r = client(tmp_path, server, clock).live_tles()
    assert r.stale is True and r.fetched_at == good.fetched_at


def test_corrupt_cache_is_ignored(tmp_path: Path) -> None:  # Review Focus 2
    (tmp_path / "celestrak").mkdir()
    (tmp_path / "celestrak" / "sentinel2.json").write_text('{"trunc')
    server = Server()
    r = client(tmp_path, server, Clock()).live_tles()
    assert server.requests == 3 and len(r.satellites) == 3
    json.loads((tmp_path / "celestrak" / "sentinel2.json").read_text())  # rewritten, valid
