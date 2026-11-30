"""STAC `platform` -> NORAD catalogue number."""

# Verified against the public CelesTrak SATCAT (2026-11-30).
NORAD_IDS: dict[str, int] = {
    "sentinel-2a": 40697,
    "sentinel-2b": 42063,
    "sentinel-2c": 60989,
}


class UnknownPlatformError(KeyError):
    pass


def norad_for_platform(platform: str) -> int:
    try:
        return NORAD_IDS[platform.strip().lower()]
    except KeyError:
        raise UnknownPlatformError(platform) from None
