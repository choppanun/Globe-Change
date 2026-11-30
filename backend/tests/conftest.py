from __future__ import annotations

from typing import Any

import pystac
import pytest

from tests.helpers import dt, make_item


class _SearchResult:
    def __init__(self, items: list[pystac.Item]) -> None:
        self._items = items

    def item_collection(self) -> pystac.ItemCollection:
        return pystac.ItemCollection(self._items)


class FakeStacClient:
    """Stands in for pystac_client.Client: counts searches, returns signed-looking items."""

    def __init__(self, items: list[pystac.Item] | None = None) -> None:
        self.items = items or [
            make_item("a", dt(2023, 7, 10, 14, 5), href_suffix="?st=2023&sig=SECRET"),
            make_item("b", dt(2023, 7, 15, 14, 5), href_suffix="?st=2023&sig=SECRET"),
        ]
        self.calls = 0
        self.last_kwargs: dict[str, Any] = {}

    def search(self, **kwargs: Any) -> _SearchResult:
        self.calls += 1
        self.last_kwargs = kwargs
        return _SearchResult([i.clone() for i in self.items])


@pytest.fixture
def fake_client() -> FakeStacClient:
    return FakeStacClient()
