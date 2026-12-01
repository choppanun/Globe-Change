from globe_change.api.models import EARLIEST_DATE
from globe_change.detectors.registry import DETECTOR_NAMES
from globe_change.geo import validate_bbox
from globe_change.presets import PRESETS


def test_all_presets_valid() -> None:
    assert len(PRESETS) == 5
    assert len({p.id for p in PRESETS}) == 5
    for p in PRESETS:
        validate_bbox(p.bbox)
        assert EARLIEST_DATE <= p.before < p.after
        assert p.detector in DETECTOR_NAMES


def test_one_preset_per_detector_at_least() -> None:
    assert {p.detector for p in PRESETS} == set(DETECTOR_NAMES)
