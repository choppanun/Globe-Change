"""Request/response schemas for the HTTP API."""

from __future__ import annotations

from datetime import date, datetime

from pydantic import BaseModel, Field, field_validator, model_validator

from globe_change.detectors.registry import DETECTOR_NAMES
from globe_change.geo import BBox, validate_bbox

EARLIEST_DATE = date(2015, 7, 1)


class AnalyzeRequest(BaseModel):
    bbox: list[float] = Field(min_length=4, max_length=4)
    before: date
    after: date
    detector: str

    @field_validator("bbox")
    @classmethod
    def _bbox_ok(cls, v: list[float]) -> list[float]:
        validate_bbox(BBox.from_list(v))  # InvalidBBoxError is a ValueError -> 422
        return v

    @field_validator("before", "after")
    @classmethod
    def _date_in_range(cls, v: date) -> date:
        if v < EARLIEST_DATE:
            raise ValueError(f"dates must be on or after {EARLIEST_DATE.isoformat()}")
        if v > date.today():
            raise ValueError("dates cannot be in the future")
        return v

    @field_validator("detector")
    @classmethod
    def _known_detector(cls, v: str) -> str:
        if v not in DETECTOR_NAMES:
            raise ValueError(f"detector must be one of {', '.join(DETECTOR_NAMES)}")
        return v

    @model_validator(mode="after")
    def _ordered(self) -> AnalyzeRequest:
        if self.before >= self.after:
            raise ValueError("'before' must be earlier than 'after'")
        return self


class OrbitModel(BaseModel):
    norad_id: int
    tle: tuple[str, str]
    epoch: datetime
    overpass_time: datetime
    miss_distance_km: float


class SceneModel(BaseModel):
    image_url: str
    datetime: datetime
    platform: str
    invalid_fraction: float
    item_ids: list[str]
    orbit: OrbitModel | None
    orbit_unavailable_reason: str | None


class ChangeModel(BaseModel):
    image_url: str
    detector: str
    area_km2: dict[str, float]


class AnalyzeResponse(BaseModel):
    id: str
    bounds: tuple[float, float, float, float]
    before: SceneModel
    after: SceneModel
    change: ChangeModel


class PresetModel(BaseModel):
    id: str
    name: str
    description: str
    bbox: list[float]
    before: date
    after: date
    detector: str


class LiveTleModel(BaseModel):
    platform: str
    norad_id: int
    tle: tuple[str, str]
    epoch: datetime


class LiveTlesResponse(BaseModel):
    fetched_at: datetime
    stale: bool
    satellites: list[LiveTleModel]
