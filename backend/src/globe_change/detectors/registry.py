"""Detector lookup by name."""

from collections.abc import Callable

from globe_change.detectors.base import ChangeDetector
from globe_change.detectors.indices import NdviDetector

_FACTORIES: dict[str, Callable[[], ChangeDetector]] = {
    "ndvi": NdviDetector,
}

DETECTOR_NAMES: tuple[str, ...] = tuple(_FACTORIES)


def get_detector(name: str) -> ChangeDetector:
    """Return a fresh detector with default thresholds. Raises KeyError for unknown names."""
    return _FACTORIES[name]()
