"""Pick the clearest acquisition near a target date, scored on the AOI itself."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date

from globe_change.stac.search import DayCandidate

MAX_INVALID = 0.20
WINDOW_DAYS = 15


class SceneError(Exception):
    """No usable scene for a requested date. Messages are shown to the user."""


class NoScenesError(SceneError):
    def __init__(self, target: date) -> None:
        self.target = target
        super().__init__(
            f"No Sentinel-2 L2A scenes within ±{WINDOW_DAYS} days of {target.isoformat()}"
        )


class NoClearSceneError(SceneError):
    def __init__(self, target: date, best_day: date, best_fraction: float,
                 max_invalid: float = MAX_INVALID) -> None:
        self.target = target
        self.best_day = best_day
        self.best_fraction = best_fraction
        super().__init__(
            f"No scene ≤{max_invalid:.0%} cloudy within ±{WINDOW_DAYS} days of "
            f"{target.isoformat()}; best was {best_day.isoformat()} at {best_fraction:.0%}"
        )


@dataclass(frozen=True)
class SceneChoice:
    candidate: DayCandidate
    invalid_fraction: float


def select_best(
    candidates: Sequence[DayCandidate],
    score: Callable[[DayCandidate], float],
    target: date,
    max_invalid: float = MAX_INVALID,
) -> SceneChoice:
    """Lowest invalid fraction wins; ties go to the day closest to `target`."""
    if not candidates:
        raise NoScenesError(target)
    scored = [(score(c), abs((c.solar_day - target).days), c) for c in candidates]
    fraction, _, best = min(scored, key=lambda t: (t[0], t[1]))
    if fraction > max_invalid:
        raise NoClearSceneError(target, best.solar_day, fraction, max_invalid)
    return SceneChoice(best, fraction)
