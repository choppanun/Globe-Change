"""Historical two-line element sets from Space-Track's gp_history class.

Space-Track data must not be redistributed, so it is only cached locally under the
git-ignored cache directory.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

import httpx

BASE_URL = "https://www.space-track.org"
SEARCH_DAYS = 3


@dataclass(frozen=True)
class Tle:
    norad_id: int
    line1: str
    line2: str
    epoch: datetime  # UTC


class TleUnavailableError(Exception):
    """Elements could not be fetched (auth, timeout, network). `reason` is user-facing."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class TleSource(Protocol):
    def tle_near(self, norad_id: int, when: datetime) -> Tle | None:
        """Element set with epoch closest to `when`, or None if there is none nearby."""
        ...


class NullTleSource:
    def __init__(self, reason: str = "Space-Track credentials not configured") -> None:
        self.reason = reason

    def tle_near(self, norad_id: int, when: datetime) -> Tle | None:
        raise TleUnavailableError(self.reason)


def _parse_epoch(s: str) -> datetime:
    # Space-Track EPOCH strings carry no zone; they are UTC.
    return datetime.fromisoformat(s).replace(tzinfo=UTC)


def _day(t: datetime) -> str:
    return t.astimezone(UTC).strftime("%Y-%m-%d")


class SpaceTrackClient:
    """One login session per instance, throttled, with a per-(satellite, day) disk cache."""

    def __init__(self, user: str, password: str, cache_dir: Path,
                 http: httpx.Client | None = None, min_interval_s: float = 2.5,
                 timeout_s: float = 10.0) -> None:
        self._user = user
        self._password = password
        self._dir = Path(cache_dir) / "spacetrack"
        self.timeout_s = timeout_s
        self._http = http or httpx.Client(timeout=timeout_s)
        self._min_interval_s = min_interval_s
        self._last_request = float("-inf")
        self._logged_in = False
        self._lock = threading.Lock()

    def _cache_path(self, norad_id: int, when: datetime) -> Path:
        return self._dir / f"{norad_id}_{when.astimezone(UTC):%Y-%m-%d}.json"

    def _throttle(self) -> None:
        wait = self._last_request + self._min_interval_s - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self._last_request = time.monotonic()

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        self._throttle()
        try:
            return self._http.request(method, BASE_URL + path, timeout=self.timeout_s, **kwargs)
        except httpx.TimeoutException as e:
            raise TleUnavailableError(f"Space-Track timed out ({e.__class__.__name__})") from e
        except httpx.HTTPError as e:
            raise TleUnavailableError(f"Space-Track unreachable: {e}") from e

    def _login(self) -> None:
        r = self._request("POST", "/ajaxauth/login",
                          data={"identity": self._user, "password": self._password})
        failed = r.status_code != 200 or '"Login":"Failed"' in r.text.replace(" ", "")
        if failed:
            raise TleUnavailableError(f"Space-Track login failed (HTTP {r.status_code})")
        self._logged_in = True

    def _query(self, norad_id: int, when: datetime) -> list[dict[str, Any]]:
        # Whole days, Space-Track's documented range syntax; the end day is widened by one
        # so the window still covers `when + SEARCH_DAYS` whatever the time of day.
        start = _day(when - timedelta(days=SEARCH_DAYS))
        end = _day(when + timedelta(days=SEARCH_DAYS + 1))
        path = (f"/basicspacedata/query/class/gp_history/NORAD_CAT_ID/{norad_id}"
                f"/EPOCH/{start}--{end}/orderby/EPOCH asc/format/json")
        r = self._request("GET", path)
        if r.status_code == 401:
            self._logged_in = False
            raise TleUnavailableError("Space-Track session rejected (HTTP 401)")
        if r.status_code != 200:
            raise TleUnavailableError(f"Space-Track query failed (HTTP {r.status_code})")
        try:
            rows = r.json()
        except ValueError as e:
            raise TleUnavailableError("Space-Track returned a non-JSON response") from e
        if not isinstance(rows, list):
            raise TleUnavailableError("Space-Track returned an unexpected response")
        return rows

    def tle_near(self, norad_id: int, when: datetime) -> Tle | None:
        path = self._cache_path(norad_id, when)
        if path.exists():
            d = json.loads(path.read_text())
            return Tle(norad_id, d["TLE_LINE1"], d["TLE_LINE2"], _parse_epoch(d["EPOCH"]))
        with self._lock:
            if not self._logged_in:
                self._login()
            rows = self._query(norad_id, when)
        if not rows:
            return None
        best = min(rows, key=lambda r: abs(_parse_epoch(r["EPOCH"]) - when))
        chosen = {k: best[k] for k in ("TLE_LINE1", "TLE_LINE2", "EPOCH")}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(chosen))
        return Tle(norad_id, chosen["TLE_LINE1"], chosen["TLE_LINE2"],
                   _parse_epoch(chosen["EPOCH"]))
