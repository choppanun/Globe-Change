"""Orbit information for one acquisition: which satellite, its elements, and its overpass."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime

from globe_change.orbits.overpass import find_overpass
from globe_change.orbits.platforms import UnknownPlatformError, norad_for_platform
from globe_change.orbits.spacetrack import TleSource, TleUnavailableError

log = logging.getLogger(__name__)

# Half of the ~290 km MSI swath: beyond this the satellite cannot have imaged the AOI.
MAX_MISS_KM = 145.0


@dataclass(frozen=True)
class OrbitInfo:
    norad_id: int
    tle: tuple[str, str]
    epoch: datetime
    overpass_time: datetime
    miss_distance_km: float


@dataclass(frozen=True)
class OrbitUnavailable:
    reason: str
    # True when a retry could succeed (credentials, network, Space-Track hiccup), so
    # results carrying it must not be cached. False when the answer is final.
    transient: bool = True


def orbit_for_scene(
    platform: str, acquired: datetime, centroid: tuple[float, float], tles: TleSource
) -> OrbitInfo | OrbitUnavailable:
    """Never raises: any failure becomes OrbitUnavailable with a user-facing reason,
    so a missing orbit never breaks an analysis and a wrong one is never drawn."""
    try:
        norad_id = norad_for_platform(platform)
        tle = tles.tle_near(norad_id, acquired)
        if tle is None:
            return OrbitUnavailable("no Space-Track element set within ±3 days of acquisition")
        when, miss = find_overpass(tle, acquired, centroid)
    except UnknownPlatformError:
        return OrbitUnavailable(f"unknown platform: {platform}", transient=False)
    except TleUnavailableError as e:
        return OrbitUnavailable(e.reason)
    except Exception as e:  # bad elements, propagation failure: report, don't 500
        log.warning("orbit computation failed for %s at %s", platform, acquired, exc_info=True)
        return OrbitUnavailable(f"orbit computation failed: {e}")
    if miss > MAX_MISS_KM:
        return OrbitUnavailable(
            f"closest pass was {miss:.0f} km from the AOI (more than {MAX_MISS_KM:.0f} km "
            "half-swath); not drawing a position that can't be right",
            transient=False,
        )
    return OrbitInfo(norad_id, (tle.line1, tle.line2), tle.epoch, when, miss)
