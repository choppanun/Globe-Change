import pytest

from globe_change.orbits.platforms import NORAD_IDS, UnknownPlatformError, norad_for_platform


@pytest.mark.parametrize(
    "p,i", [("Sentinel-2A", 40697), ("sentinel-2b", 42063), ("SENTINEL-2C", 60989)]
)
def test_norad_mapping(p: str, i: int) -> None:
    assert norad_for_platform(p) == i


def test_mapping_keys_are_lowercase() -> None:
    assert all(k == k.lower() for k in NORAD_IDS)


def test_unknown_platform() -> None:
    with pytest.raises(UnknownPlatformError):
        norad_for_platform("landsat-8")
