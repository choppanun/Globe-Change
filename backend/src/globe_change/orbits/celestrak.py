"""Current Sentinel-2 element sets from CelesTrak, for live tracking.

CelesTrak asks clients not to fetch the same data more than once every 2 hours, so every
response is cached on disk and refetched only when older than that. If a refresh fails,
the last good copy is served and marked stale.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Protocol

import httpx

from globe_change.orbits.platforms import NORAD_IDS

CELESTRAK_URL = "https://celestrak.org/NORAD/elements/gp.php"
MAX_AGE_S = 7200.0


@dataclass(frozen=True)
class LiveTle:
    platform: str
    norad_id: int
    line1: str
    line2: str
    epoch: datetime


@dataclass(frozen=True)
class LiveTles:
    fetched_at: datetime
    stale: bool
    satellites: list[LiveTle]


class LiveTlesUnavailableError(Exception):
    """No current elements and nothing cached. The message is user-facing."""


class LiveTleSource(Protocol):
    def live_tles(self) -> LiveTles: ...


def _platform_name(key: str) -> str:
    # "sentinel-2a" -> "Sentinel-2A"
    return "Sentinel-" + key.split("-", 1)[1].upper()


def tle_epoch(line1: str) -> datetime:
    """Epoch from TLE line 1, columns 19-32 (YYDDD.DDDDDDDD)."""
    field = line1[18:32].strip()
    yy, day = int(field[:2]), float(field[2:])
    year = 2000 + yy if yy < 57 else 1900 + yy
    return datetime(year, 1, 1, tzinfo=UTC) + timedelta(days=day - 1)


def parse_tle(text: str, norad_id: int) -> tuple[str, str]:
    """The two element lines from CelesTrak's 3-line TLE format; ValueError if it isn't one."""
    lines = [ln.rstrip() for ln in text.strip().splitlines() if ln.strip()]
    if len(lines) == 2:
        lines = ["", *lines]
    if len(lines) != 3:
        raise ValueError(f"expected a 3-line TLE, got {len(lines)} lines")
    _, l1, l2 = lines
    if not (l1.startswith("1 ") and l2.startswith("2 ")):
        raise ValueError("not a TLE")
    if int(l1[2:7]) != norad_id or int(l2[2:7]) != norad_id:
        raise ValueError(f"TLE is for another satellite (expected {norad_id})")
    tle_epoch(l1)  # validates the epoch field
    return l1, l2


def _utc_now() -> datetime:
    return datetime.now(UTC)


class CelesTrakClient:
    def __init__(self, cache_dir: Path, http: httpx.Client | None = None,
                 max_age_s: float = MAX_AGE_S, now: Callable[[], datetime] = _utc_now,
                 timeout_s: float = 10.0) -> None:
        self._path = Path(cache_dir) / "celestrak" / "sentinel2.json"
        self._http = http or httpx.Client(timeout=timeout_s)
        self._max_age = timedelta(seconds=max_age_s)
        self._now = now
        self._timeout_s = timeout_s

    def _read_cache(self) -> LiveTles | None:
        try:
            d = json.loads(self._path.read_text())
            sats = [LiveTle(s["platform"], int(s["norad_id"]), s["line1"], s["line2"],
                            datetime.fromisoformat(s["epoch"])) for s in d["satellites"]]
            return LiveTles(datetime.fromisoformat(d["fetched_at"]), False, sats)
        except (OSError, ValueError, KeyError, TypeError):
            return None  # missing or corrupt: behave as if there were no cache

    def _write_cache(self, tles: LiveTles) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "fetched_at": tles.fetched_at.isoformat(),
            "satellites": [{**asdict(s), "epoch": s.epoch.isoformat()} for s in tles.satellites],
        }
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload))
        tmp.replace(self._path)

    def _fetch(self) -> LiveTles:
        sats = []
        for key, norad_id in sorted(NORAD_IDS.items()):
            r = self._http.get(CELESTRAK_URL, params={"CATNR": norad_id, "FORMAT": "TLE"},
                               timeout=self._timeout_s)
            r.raise_for_status()
            l1, l2 = parse_tle(r.text, norad_id)
            sats.append(LiveTle(_platform_name(key), norad_id, l1, l2, tle_epoch(l1)))
        return LiveTles(self._now(), False, sats)

    def live_tles(self) -> LiveTles:
        cached = self._read_cache()
        if cached and self._now() - cached.fetched_at < self._max_age:
            return cached
        try:
            fresh = self._fetch()  # all three or nothing: never mix fresh and old elements
        except (httpx.HTTPError, ValueError) as e:
            if cached:
                return LiveTles(cached.fetched_at, True, cached.satellites)
            raise LiveTlesUnavailableError(
                f"CelesTrak unreachable and no cached elements ({e.__class__.__name__})"
            ) from e
        self._write_cache(fresh)
        return fresh
