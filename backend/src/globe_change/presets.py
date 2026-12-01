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
    # Overton Arm: its northern end dried out between 2019 and the July 2022 record low.
    # (Boulder Basin, tried first, only shows a thin shoreline rim.)
    Preset(
        id="lake-mead",
        name="Lake Mead shoreline retreat, USA",
        description="Drought drops the reservoir about 13 m to its July 2022 record low; the "
        "Overton Arm's northern reach turns from water to mudflat.",
        bbox=BBox(-114.47, 36.25, -114.27, 36.50),
        before=date(2019, 6, 15),
        after=date(2022, 7, 15),
        detector="mndwi",
    ),
    # June 2016 was too cloudy (best scene 82% invalid), so 'before' is April 2016, before
    # most of the island building. Box centred on both island groups.
    Preset(
        id="marker-wadden",
        name="Marker Wadden islands, Netherlands",
        description="Artificial islands built from lake-bed sediment in the Markermeer, "
        "2016–2021. Also picks up the reinforced Houtribdijk shoreline.",
        bbox=BBox(5.32, 52.55, 5.44, 52.67),
        before=date(2016, 4, 15),
        after=date(2021, 6, 15),
        detector="mndwi",
    ),
    # 'before' window (±15 days) ends before the fire started on 22 July 2024. Box kept to
    # the valley: snow melt on the surrounding peaks also lowers NBR and reads as "burned".
    Preset(
        id="jasper",
        name="Jasper wildfire, Canada",
        description="The July 2024 fire that reached Jasper townsite; burn scar south and "
        "east of town along the Athabasca valley.",
        bbox=BBox(-118.13, 52.76, -117.93, 52.93),
        before=date(2024, 7, 5),
        after=date(2024, 9, 1),
        detector="nbr",
    ),
    # Run with the trained model (`make train`) on candidate sites: a new city built on open
    # desert suits it best, since farmland changing crops is its main false alarm (see
    # ml/RESULTS.md). Both March scenes are cloud-free; the box covers the government
    # district, the first residential districts and the new ring-road/monorail corridor.
    Preset(
        id="new-capital",
        name="New Administrative Capital, Egypt",
        description="A new capital built on open desert east of Cairo from 2017 on. Uses the "
        "learned detector, which needs a trained model (`make train`).",
        bbox=BBox(31.66, 29.98, 31.84, 30.10),
        before=date(2017, 3, 15),
        after=date(2023, 3, 15),
        detector="urban",
    ),
]
