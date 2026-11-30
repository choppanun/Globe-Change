"""Area-of-interest bounding boxes: geodesic size, UTM zone, validation."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from pyproj import Geod

MAX_SIDE_KM = 30.0

_GEOD = Geod(ellps="WGS84")


class InvalidBBoxError(ValueError):
    """The bounding box is malformed or too large."""


@dataclass(frozen=True)
class BBox:
    min_lon: float
    min_lat: float
    max_lon: float
    max_lat: float

    @classmethod
    def from_list(cls, xs: Sequence[float]) -> BBox:
        if len(xs) != 4:
            raise InvalidBBoxError(f"bbox must have 4 numbers, got {len(xs)}")
        return cls(float(xs[0]), float(xs[1]), float(xs[2]), float(xs[3]))

    def as_list(self) -> list[float]:
        return [self.min_lon, self.min_lat, self.max_lon, self.max_lat]

    def centroid(self) -> tuple[float, float]:
        """(lon, lat) of the box centre."""
        return ((self.min_lon + self.max_lon) / 2, (self.min_lat + self.max_lat) / 2)

    def side_lengths_km(self) -> tuple[float, float]:
        """(width, height) in km: width along the centroid latitude, height along its longitude."""
        lon, lat = self.centroid()
        _, _, width_m = _GEOD.inv(self.min_lon, lat, self.max_lon, lat)
        _, _, height_m = _GEOD.inv(lon, self.min_lat, lon, self.max_lat)
        return (abs(width_m) / 1000.0, abs(height_m) / 1000.0)

    def utm_epsg(self) -> int:
        """EPSG code of the WGS84 UTM zone containing the centroid (326zz north, 327zz south)."""
        lon, lat = self.centroid()
        zone = min(int(math.floor((lon + 180.0) / 6.0)) + 1, 60)
        return (32600 if lat >= 0 else 32700) + zone


def validate_bbox(b: BBox) -> None:
    """Raise InvalidBBoxError unless `b` is a well-formed box with both sides <= MAX_SIDE_KM.

    min < max is required strictly on both axes, so a box crossing the antimeridian
    (min_lon > max_lon) is rejected rather than interpreted as ~360 degrees wide.
    """
    coords = (b.min_lon, b.min_lat, b.max_lon, b.max_lat)
    if not all(math.isfinite(c) for c in coords):
        raise InvalidBBoxError("bbox contains non-finite values")
    if not (-180.0 <= b.min_lon <= 180.0 and -180.0 <= b.max_lon <= 180.0):
        raise InvalidBBoxError("longitude must be within [-180, 180]")
    if not (-90.0 <= b.min_lat <= 90.0 and -90.0 <= b.max_lat <= 90.0):
        raise InvalidBBoxError("latitude must be within [-90, 90]")
    if b.min_lon >= b.max_lon:
        raise InvalidBBoxError(
            "min_lon must be less than max_lon (boxes crossing the antimeridian are not supported)"
        )
    if b.min_lat >= b.max_lat:
        raise InvalidBBoxError("min_lat must be less than max_lat")
    width, height = b.side_lengths_km()
    if width > MAX_SIDE_KM or height > MAX_SIDE_KM:
        raise InvalidBBoxError(
            f"AOI is {width:.1f} x {height:.1f} km; each side must be at most {MAX_SIDE_KM:.0f} km"
        )
