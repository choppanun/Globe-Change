from datetime import date
from pathlib import Path

from globe_change.stac.search import PlanetaryComputerStac, group_by_solar_day
from tests.conftest import FakeStacClient
from tests.helpers import BBOX, dt, make_item


def test_two_tiles_same_pass_group_into_one_day() -> None:
    items = [make_item("b", dt(2023, 7, 10, 14, 5, 30)), make_item("a", dt(2023, 7, 10, 14, 5))]
    [c] = group_by_solar_day(items, lon=-63.0)
    assert c.solar_day == date(2023, 7, 10) and len(c.items) == 2
    assert c.datetime == dt(2023, 7, 10, 14, 5)
    assert c.platform == "Sentinel-2B" and c.processing_baseline == "05.09"


def test_solar_day_uses_local_time() -> None:
    # 01:00 UTC at lon -63 is still the previous local solar day
    [c] = group_by_solar_day([make_item("a", dt(2023, 7, 11, 1, 0))], lon=-63.0)
    assert c.solar_day == date(2023, 7, 10)


def test_days_sorted() -> None:
    items = [make_item("x", dt(2023, 7, 20, 14)), make_item("y", dt(2023, 7, 5, 14))]
    days = [c.solar_day for c in group_by_solar_day(items, lon=-63.0)]
    assert days == [date(2023, 7, 5), date(2023, 7, 20)]


def test_search_parameters(tmp_path: Path, fake_client: FakeStacClient) -> None:
    PlanetaryComputerStac(tmp_path, client=fake_client).search(
        BBOX, date(2023, 7, 1), date(2023, 7, 31)
    )
    kw = fake_client.last_kwargs
    assert kw["collections"] == ["sentinel-2-l2a"]
    assert kw["bbox"] == BBOX.as_list()
    assert kw["datetime"] == "2023-07-01/2023-07-31"
    assert kw["query"] == {"eo:cloud_cover": {"lt": 80}}


def test_cache_hit_skips_client(tmp_path: Path, fake_client: FakeStacClient) -> None:
    src = PlanetaryComputerStac(tmp_path, client=fake_client)
    first = src.search(BBOX, date(2023, 7, 1), date(2023, 7, 31))
    second = src.search(BBOX, date(2023, 7, 1), date(2023, 7, 31))
    assert fake_client.calls == 1
    assert [i.id for i in first] == [i.id for i in second]
    assert list((tmp_path / "stac").glob("*.json"))


def test_cached_items_are_unsigned(tmp_path: Path, fake_client: FakeStacClient) -> None:
    # Review Focus 1: signed URLs expire, so the cache must never hold them.
    src = PlanetaryComputerStac(tmp_path, client=fake_client)
    fresh = src.search(BBOX, date(2023, 7, 1), date(2023, 7, 31))
    cached = src.search(BBOX, date(2023, 7, 1), date(2023, 7, 31))
    for items in (fresh, cached):
        assert all("?" not in a.href for i in items for a in i.assets.values())
    raw = next((tmp_path / "stac").glob("*.json")).read_text()
    assert "sig=" not in raw
