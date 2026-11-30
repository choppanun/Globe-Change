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
    # Chosen by a coarse 200 m NDVI scan of northern Rondonia (2017 vs 2023 dry season):
    # this box was ~89% forest in 2017 and lost ~190 km2 by 2023. Same day-of-year for both
    # dates so dry-season pasture browning doesn't read as change.
    Preset(
        id="abuna",
        name="Amazon deforestation, Ponta do Abunã, Brazil",
        description="Forest cleared for pasture on the Rondônia–Amazonas frontier, one of the "
        "most active deforestation fronts of 2017–2023. Dry-season dates for clear skies.",
        bbox=BBox(-66.00, -9.365, -65.755, -9.12),
        before=date(2017, 7, 25),
        after=date(2023, 7, 25),
        detector="ndvi",
    ),
]
