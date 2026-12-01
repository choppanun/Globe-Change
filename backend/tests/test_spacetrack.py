"""Space-Track client against synthetic responses (no real Space-Track data is committed)."""

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest

from globe_change.orbits.spacetrack import (
    NullTleSource,
    SpaceTrackClient,
    TleUnavailableError,
)

T = datetime(2023, 7, 10, 14, 5, tzinfo=UTC)
L1 = "1 42063U 17013A   23191.00000000  .00000000  00000-0  00000-0 0  9990"
L2 = "2 42063  98.5600 000.0000 0001000 090.0000 270.0000 14.30800000000000"


def row(epoch: datetime, tag: str) -> dict[str, str]:
    return {
        "NORAD_CAT_ID": "42063",
        "EPOCH": epoch.replace(tzinfo=None).isoformat(timespec="microseconds"),
        "TLE_LINE1": L1[:-1] + tag,
        "TLE_LINE2": L2,
    }


ROWS = [row(T - timedelta(days=2), "1"), row(T - timedelta(hours=6), "2"),
        row(T + timedelta(days=1), "3")]


class Server:
    def __init__(self, rows: list[dict[str, str]] | None = None, login_status: int = 200,
                 login_body: str = '""',
                 fail: Callable[[httpx.Request], None] | None = None) -> None:
        self.rows = ROWS if rows is None else rows
        self.login_status = login_status
        self.login_body = login_body
        self.fail = fail
        self.logins = 0
        self.queries: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if self.fail:
            self.fail(request)
        if request.url.path == "/ajaxauth/login":
            self.logins += 1
            body = request.content.decode()
            assert "identity=u" in body and "password=p" in body
            return httpx.Response(self.login_status, text=self.login_body)
        self.queries.append(str(request.url))
        return httpx.Response(200, json=self.rows)


def client(tmp_path: Path, server: Server) -> SpaceTrackClient:
    http = httpx.Client(transport=httpx.MockTransport(server))
    return SpaceTrackClient("u", "p", tmp_path, http=http, min_interval_s=0)


def test_picks_closest_epoch(tmp_path: Path) -> None:
    server = Server()
    tle = client(tmp_path, server).tle_near(42063, T)
    assert tle is not None
    assert tle.epoch == T - timedelta(hours=6) and tle.epoch.tzinfo is not None
    assert tle.line1.endswith("2") and tle.line2 == L2 and tle.norad_id == 42063


def test_query_shape(tmp_path: Path) -> None:
    server = Server()
    client(tmp_path, server).tle_near(42063, T)
    [url] = server.queries
    # Whole days, as in Space-Track's documented range syntax; end widened to cover T+3d.
    window = "2023-07-07--2023-07-14"
    assert f"/class/gp_history/NORAD_CAT_ID/42063/EPOCH/{window}/" in url
    assert url.endswith("/format/json")


def test_second_call_uses_cache(tmp_path: Path) -> None:
    server = Server()
    c = client(tmp_path, server)
    first = c.tle_near(42063, T)
    second = client(tmp_path, server).tle_near(42063, T)  # new process, same disk cache
    assert len(server.queries) == 1 and first == second
    assert (tmp_path / "spacetrack" / "42063_2023-07-10.json").exists()


def test_logs_in_once_per_client(tmp_path: Path) -> None:
    server = Server()
    c = client(tmp_path, server)
    c.tle_near(42063, T)
    c.tle_near(42063, T + timedelta(days=5))
    assert server.logins == 1 and len(server.queries) == 2


def test_empty_history_returns_none(tmp_path: Path) -> None:
    server = Server(rows=[])
    assert client(tmp_path, server).tle_near(42063, T) is None
    assert not list((tmp_path / "spacetrack").glob("*.json"))


def test_login_failure_raises(tmp_path: Path) -> None:
    with pytest.raises(TleUnavailableError, match="login"):
        client(tmp_path, Server(login_status=401)).tle_near(42063, T)


def test_login_failed_body_raises(tmp_path: Path) -> None:
    # Space-Track answers bad credentials with HTTP 200 and {"Login": "Failed"}.
    with pytest.raises(TleUnavailableError, match="login"):
        client(tmp_path, Server(login_body='{"Login":"Failed"}')).tle_near(42063, T)


def test_network_error_raises(tmp_path: Path) -> None:  # Review Focus 3
    def boom(request: httpx.Request) -> None:
        raise httpx.ConnectError("unreachable", request=request)

    with pytest.raises(TleUnavailableError, match="unreachable"):
        client(tmp_path, Server(fail=boom)).tle_near(42063, T)


def test_timeout_raises(tmp_path: Path) -> None:  # Review Focus 3
    def slow(request: httpx.Request) -> None:
        raise httpx.ReadTimeout("timed out", request=request)

    with pytest.raises(TleUnavailableError):
        client(tmp_path, Server(fail=slow)).tle_near(42063, T)


def test_default_timeout_is_10s(tmp_path: Path) -> None:
    c = SpaceTrackClient("u", "p", tmp_path)
    assert c.timeout_s == 10.0


def test_null_source() -> None:
    with pytest.raises(TleUnavailableError, match="credentials not configured"):
        NullTleSource().tle_near(42063, T)
