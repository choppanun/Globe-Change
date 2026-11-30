"""Sentinel-2 L2A search on Planetary Computer, solar-day grouping, on-disk cache."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlsplit, urlunsplit

import pystac

from globe_change.geo import BBox

PC_STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION = "sentinel-2-l2a"
MAX_SCENE_CLOUD_COVER = 80


@dataclass(frozen=True)
class DayCandidate:
    """All items acquired over the AOI on one local solar day (one satellite pass)."""

    solar_day: date
    items: tuple[pystac.Item, ...]
    platform: str
    datetime: datetime  # earliest item datetime, tz-aware UTC
    processing_baseline: str


class StacSource(Protocol):
    def search(self, bbox: BBox, start: date, end: date) -> list[pystac.Item]:
        """Items intersecting `bbox` acquired in [start, end]. Asset hrefs are unsigned."""
        ...


def _unsign(item: pystac.Item) -> pystac.Item:
    """Strip SAS query strings so cached items never carry expiring signatures."""
    for asset in item.assets.values():
        parts = urlsplit(asset.href)
        if parts.query:
            asset.href = urlunsplit(parts._replace(query=""))
    return item


class PlanetaryComputerStac:
    """Searches Planetary Computer's STAC API and caches each result as JSON."""

    def __init__(self, cache_dir: Path, client: Any | None = None) -> None:
        self._dir = Path(cache_dir) / "stac"
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            import pystac_client

            # No `modifier`: items stay unsigned; the band loader signs them at load time.
            self._client = pystac_client.Client.open(PC_STAC_URL)
        return self._client

    def _cache_path(self, bbox: BBox, start: date, end: date) -> Path:
        key = json.dumps([bbox.as_list(), start.isoformat(), end.isoformat()])
        return self._dir / f"{hashlib.sha256(key.encode()).hexdigest()[:16]}.json"

    def search(self, bbox: BBox, start: date, end: date) -> list[pystac.Item]:
        path = self._cache_path(bbox, start, end)
        if path.exists():
            return list(pystac.ItemCollection.from_dict(json.loads(path.read_text())))
        result = self._get_client().search(
            collections=[COLLECTION],
            bbox=bbox.as_list(),
            datetime=f"{start.isoformat()}/{end.isoformat()}",
            query={"eo:cloud_cover": {"lt": MAX_SCENE_CLOUD_COVER}},
        )
        items = [_unsign(i) for i in result.item_collection()]
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(pystac.ItemCollection(items).to_dict()))
        tmp.replace(path)
        return items


def _item_datetime(item: pystac.Item) -> datetime:
    if item.datetime is None:
        raise ValueError(f"STAC item {item.id} has no datetime")
    when = item.datetime
    return when.replace(tzinfo=UTC) if when.tzinfo is None else when.astimezone(UTC)


def solar_day(when: datetime, lon: float) -> date:
    """Local mean solar date at longitude `lon`."""
    return (when + timedelta(hours=lon / 15.0)).date()


def group_by_solar_day(items: Sequence[pystac.Item], lon: float) -> list[DayCandidate]:
    """One candidate per solar day (an AOI may straddle several MGRS tiles), sorted by day."""
    groups: dict[date, list[pystac.Item]] = defaultdict(list)
    for item in items:
        groups[solar_day(_item_datetime(item), lon)].append(item)
    candidates = []
    for day in sorted(groups):
        day_items = sorted(groups[day], key=_item_datetime)
        first = day_items[0]
        candidates.append(
            DayCandidate(
                solar_day=day,
                items=tuple(day_items),
                platform=str(first.properties["platform"]),
                datetime=_item_datetime(first),
                processing_baseline=str(first.properties["s2:processing_baseline"]),
            )
        )
    return candidates
