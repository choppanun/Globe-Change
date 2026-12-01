// Mirrors the backend's JSON (snake_case kept on purpose: these are wire types).

export type BBox = [number, number, number, number]; // minLon, minLat, maxLon, maxLat
export type Detector = "ndvi" | "mndwi" | "nbr" | "urban";
export type Side = "before" | "after";

export interface Preset {
  id: string;
  name: string;
  description: string;
  bbox: BBox;
  before: string; // YYYY-MM-DD
  after: string;
  detector: Detector;
}

export interface AnalyzeRequest {
  bbox: BBox;
  before: string;
  after: string;
  detector: Detector;
}

export interface Orbit {
  norad_id: number;
  tle: [string, string];
  epoch: string; // ISO 8601, UTC
  overpass_time: string;
  miss_distance_km: number;
}

export interface SceneInfo {
  image_url: string;
  datetime: string;
  platform: string;
  invalid_fraction: number;
  item_ids: string[];
  orbit: Orbit | null;
  orbit_unavailable_reason: string | null;
}

export interface ChangeInfo {
  image_url: string;
  detector: Detector;
  area_km2: { decrease: number; increase: number };
}

export interface AnalyzeResponse {
  id: string;
  bounds: BBox;
  before: SceneInfo;
  after: SceneInfo;
  change: ChangeInfo;
}

export interface LiveTle {
  platform: string;
  norad_id: number;
  tle: [string, string];
  epoch: string;
}

export interface LiveTles {
  fetched_at: string;
  stale: boolean;
  satellites: LiveTle[];
}
