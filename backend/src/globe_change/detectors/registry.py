"""Detector lookup by name."""

from collections.abc import Callable
from pathlib import Path

from globe_change.detectors.base import ChangeDetector
from globe_change.detectors.indices import MndwiDetector, NbrDetector, NdviDetector
from globe_change.detectors.learned import MODEL_FILE, LearnedDetector

_FACTORIES: dict[str, Callable[[Path], ChangeDetector]] = {
    "ndvi": lambda _: NdviDetector(),
    "mndwi": lambda _: MndwiDetector(),
    "nbr": lambda _: NbrDetector(),
    "urban": lambda models_dir: LearnedDetector(models_dir / MODEL_FILE),
}

DETECTOR_NAMES: tuple[str, ...] = tuple(_FACTORIES)


def get_detector(name: str, models_dir: Path = Path("models")) -> ChangeDetector:
    """Return a fresh detector with default thresholds. Raises KeyError for unknown names and
    ModelNotTrainedError for "urban" when `models_dir` holds no trained model."""
    return _FACTORIES[name](Path(models_dir))
