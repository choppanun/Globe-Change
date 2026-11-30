"""Curated demo areas. Each must yield a clear scene pair and a convincing change map."""

from dataclasses import dataclass
from datetime import date

from globe_change.geo import BBox


@dataclass(frozen=True)
class Preset:
    id: str
    name: str
    description: str
    bbox: BBox
    before: date
    after: date
    detector: str


PRESETS: list[Preset] = [
    Preset(
        id="rondonia",
        name="Rondônia deforestation, Brazil",
        description="Forest clearing along the 'fishbone' road network in the Amazon "
        "arc of deforestation. Dry-season dates for clear skies.",
        bbox=BBox(-63.20, -10.00, -62.95, -9.75),
        before=date(2017, 7, 15),
        after=date(2023, 7, 15),
        detector="ndvi",
    ),
]
