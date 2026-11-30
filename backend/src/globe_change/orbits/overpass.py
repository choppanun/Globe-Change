"""When did the satellite actually pass over the AOI?

On S2 L2A, STAC `datetime` is the datatake sensing start, shared by every tile in a
datatake that can last tens of minutes. At ~7 km/s, drawing the satellite at that
instant can put it thousands of km from the AOI, so we search for the real overpass.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
from numpy.typing import NDArray
from skyfield.api import EarthSatellite, load, wgs84

from globe_change.orbits.spacetrack import Tle

EARTH_RADIUS_KM = 6371.0
_TS = load.timescale()  # builtin leap-second data, no network


def haversine_km(lon1: NDArray[np.float64], lat1: NDArray[np.float64],
                 lon2: float, lat2: float) -> NDArray[np.float64]:
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = phi2 - phi1
    dlmb = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlmb / 2) ** 2
    result: NDArray[np.float64] = 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    return result


def find_overpass(
    tle: Tle,
    start: datetime,
    centroid: tuple[float, float],
    before_min: float = 5,
    after_min: float = 60,
    step_s: float = 1,
) -> tuple[datetime, float]:
    """Instant in [start - before_min, start + after_min] where the sub-satellite point is
    closest to `centroid` (lon, lat), and that ground distance in km."""
    sat = EarthSatellite(tle.line1, tle.line2, ts=_TS)
    t0 = start.astimezone(UTC) - timedelta(minutes=before_min)
    offsets = np.arange(0.0, (before_min + after_min) * 60.0 + step_s / 2, step_s)
    times = _TS.utc(t0.year, t0.month, t0.day, t0.hour, t0.minute,
                    t0.second + t0.microsecond / 1e6 + offsets)
    sub = wgs84.subpoint_of(sat.at(times))
    dist = haversine_km(sub.longitude.degrees, sub.latitude.degrees, *centroid)
    if not np.isfinite(dist).any():
        raise ValueError("SGP4 propagation failed over the whole search window")
    i = int(np.nanargmin(dist))
    return t0 + timedelta(seconds=float(offsets[i])), float(dist[i])
