from datetime import date

import pytest

from globe_change.scenes.select import (
    MAX_INVALID,
    WINDOW_DAYS,
    NoClearSceneError,
    NoScenesError,
    SceneError,
    select_best,
)
from globe_change.stac.search import DayCandidate
from tests.helpers import dt, make_item


def cand(day: date) -> DayCandidate:
    when = dt(day.year, day.month, day.day, 14, 5)
    return DayCandidate(day, (make_item(day.isoformat(), when),), "Sentinel-2B", when, "05.09")


def test_constants() -> None:
    assert MAX_INVALID == 0.20 and WINDOW_DAYS == 15


def test_lowest_invalid_wins() -> None:
    fractions = {date(2023, 7, 1): 0.10, date(2023, 7, 6): 0.02, date(2023, 7, 11): 0.15}
    choice = select_best([cand(d) for d in fractions], lambda c: fractions[c.solar_day],
                         date(2023, 7, 10))
    assert choice.candidate.solar_day == date(2023, 7, 6)
    assert choice.invalid_fraction == pytest.approx(0.02)


def test_tie_breaks_on_closeness_to_target() -> None:
    choice = select_best([cand(date(2023, 7, 5)), cand(date(2023, 7, 12))], lambda c: 0.01,
                         date(2023, 7, 10))
    assert choice.candidate.solar_day == date(2023, 7, 12)


def test_too_cloudy_raises_with_details() -> None:
    with pytest.raises(NoClearSceneError) as e:
        select_best([cand(date(2023, 7, 3))], lambda c: 0.35, date(2023, 7, 1))
    assert e.value.best_day == date(2023, 7, 3) and e.value.best_fraction == 0.35
    assert "35%" in str(e.value) and "2023-07-03" in str(e.value) and "20%" in str(e.value)
    assert isinstance(e.value, SceneError)


def test_no_candidates_raises() -> None:
    with pytest.raises(NoScenesError) as e:
        select_best([], lambda c: 0.0, date(2023, 7, 1))
    assert "2023-07-01" in str(e.value) and isinstance(e.value, SceneError)
