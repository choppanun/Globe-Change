# Globe-Change — Design

Date: 2026-11-08 · Status: draft for approval

## Intent

A local-run web app: pick an area on a 3D globe and two dates. It finds the clearest
Sentinel-2 L2A scene near each date, computes a change map, and shows before/after
imagery with a swipe and a change overlay. It also shows **which Sentinel-2 satellite took
each image, with its orbit and its position at acquisition time**.

**Why:** a portfolio piece for an aerospace MSc student moving into AI/ML and big tech.
It should show clean architecture, real tests, a good README, and a demo you can record. The
orbital-mechanics angle is what sets it apart. The pluggable change detector
gets the repo ready for a learned model (Siamese U-Net) later.

## Goals

- End-to-end pipeline that runs reliably for 4 curated presets plus user-drawn AOIs.
- Satellite position at acquisition time that is **actually correct** (historical elements).
- Change maps that aren't polluted by clouds.
- Backend logic fully unit-tested offline; CI green without network or credentials.
- README with architecture diagram, recorded GIF, one-command local setup.

## Non-goals

- Public hosting, auth, rate limiting, multi-user.
- Job queue / async processing; AOIs larger than ~30 × 30 km.
- Multi-date time series, other sensors (Landsat, SAR), mobile layout.

## Anti-goals (a failure even if it "works")

- A satellite drawn in the wrong place (e.g. today's TLE propagated back years).
- Clouds/shadows showing up as "change".
- Secrets committed to git; tests that need network/credentials to pass in CI.
- Before/after imagery that looks different just because the stretch or processing baseline differs.

## Constraints

- Local only. Python ≥ 3.12 with `uv`; Node LTS with Vite.
- Credentials: `SPACETRACK_USER` / `SPACETRACK_PASSWORD` in `backend/.env`;
  `VITE_CESIUM_ION_TOKEN` in `frontend/.env.local`. Both git-ignored, with `.env.example`
  files committed. The ion token reaches the browser regardless. Restrict it to `localhost` in the ion dashboard.
- Space-Track: respect its rate limits (<30 req/min, <300 req/h). Cache every response on disk.
  **Don't commit Space-Track data**: its user agreement restricts redistribution.
- Planetary Computer: sign assets with `planetary-computer`; no account needed.

## Approaches considered

| | Approach | Trade-off | Verdict |
|---|---|---|---|
| **A** | Backend loads bands (`odc-stac`), computes cloud score / indices / mask in numpy, writes PNGs + bounds; frontend places each as a single image layer | All logic is testable Python, already-fetched data can be reprocessed offline, same path the U-Net replaces. Imagery limited by AOI cap. | **Chosen** |
| B | Planetary Computer tiler for RGB, backend only computes mask | Sharp at all zooms, less code; but depends on third-party service, risks mask/imagery misalignment, less own engineering | Rejected |
| C | A, but COG outputs + local TiTiler | "Production" geospatial, but an extra service and too much complexity for 30 km AOIs | Rejected |

Frontend: **plain TypeScript (no React)**. One globe + one panel, and Cesium is imperative. React can come later if the panel grows.

Orbit source: **Space-Track historical GP data** (chosen over CelesTrak-current, which is
wrong for anything but the last ~2 weeks, and over orbit-only display, which would be misleading).

Change detection: **one spectral index per change type behind a common interface**
(chosen over NDVI-only, which only covers vegetation, and over change-vector analysis, which is noisy and hard to explain).

## Architecture

```
frontend (Vite + TS + Cesium + satellite.js)
   │  GET /api/presets      POST /api/analyze      GET /results/{id}/*.png
   ▼
backend (FastAPI)
   ├── stac/        search Planetary Computer, group items by solar day
   ├── scenes/      AOI cloud scoring from SCL, best-scene selection
   ├── raster/      band loading, BOA offset, reprojection, RGB stretch, PNG export
   ├── detectors/   ChangeDetector protocol + NDVI / MNDWI / NBR
   ├── orbits/      platform→NORAD map, Space-Track client + disk cache
   └── api/         routes, request/response models, result cache
ml/ (later)        OSCD training; exports a model used by a `LearnedDetector`
```

External I/O (STAC, band loading, Space-Track) sits behind small interfaces and gets injected
into the pipeline, so tests can use fakes.

### Repo layout

```
backend/   pyproject.toml (uv), src/globe_change/..., tests/
frontend/  package.json, src/..., tests/
ml/        (empty until phase 3)
docs/      specs, plans, architecture diagram
Makefile   `make dev` runs backend + frontend; `make test` runs both suites
.github/workflows/ci.yml   ruff, mypy, pytest (offline), eslint, tsc, vitest
```

## Backend behaviour

### Request

`POST /api/analyze`
```json
{ "bbox": [minLon, minLat, maxLon, maxLat], "before": "2019-08-01", "after": "2023-08-01",
  "detector": "ndvi" }
```
Validation (HTTP 422): bbox well-formed; each side ≤ 30 km (geodesic); `before < after`;
dates ≥ 2015-07-01 and not in the future; detector in {`ndvi`, `mndwi`, `nbr`}.

`GET /api/presets` returns the preset list (below) as JSON.

### Scene selection (per date)

1. STAC search `sentinel-2-l2a`, AOI intersects, datetime within **±15 days** of target,
   pre-filter `eo:cloud_cover < 80` to cut down what gets loaded.
2. Group items by **solar day** (an AOI can straddle MGRS tiles). Each day is one candidate.
3. For each candidate, load **SCL only** (20 m, cheap) over the AOI and compute
   `invalid_fraction` = share of AOI pixels with SCL ∈ {0 no data, 1 saturated, 3 cloud shadow,
   8 cloud medium, 9 cloud high, 10 cirrus}.
4. Pick the lowest `invalid_fraction`; tie-break by closeness to the target date.
5. If the best is > **20 %** invalid, return HTTP 422 with a clear message (best date found + its %).

### Raster processing

- Bands: B02, B03, B04 (RGB), B08 (NIR), B11 (SWIR1), B12 (SWIR2), SCL. Load both dates
  on the **same grid**: the UTM zone of the AOI centroid (even if the AOI straddles a zone), 10 m.
  Tiles from the same solar day get mosaicked first-valid-wins (odc-stac `groupby="solar_day"`). 20 m bands get bilinear resampling, SCL nearest.
- **Processing-baseline offset:** for items with `s2:processing_baseline` ≥ 04.00
  (data from 25 Jan 2022 on), subtract the 1000 DN BOA offset before scaling by 1/10000.
  Without this, index values shift between pre-2022 and post-2022 scenes, and three of the four presets cross that date.
- Valid mask = SCL valid in **both** dates. Invalid pixels become nodata in the change mask.
- RGB preview: fixed reflectance stretch 0–0.3 with gamma ~1/2.2, **the same for both dates**
  (not per-image percentiles), so before and after can be compared honestly.
- Outputs are reprojected to **EPSG:4326** (Cesium places a single image on a lon/lat rectangle),
  then written as RGBA PNGs with nodata transparent. Bounds are returned in lon/lat.

### Change detectors

```python
class ChangeDetector(Protocol):
    name: str
    required_bands: tuple[str, ...]
    def detect(self, before: Bands, after: Bands, valid: BoolArray) -> ChangeResult: ...

@dataclass
class ChangeResult:
    score: FloatArray     # continuous change score, NaN where invalid
    mask: UInt8Array      # 0 none, 1 decrease, 2 increase, 255 nodata
```

| Detector | Index | Change rule (documented defaults) |
|---|---|---|
| `ndvi` | (NIR−Red)/(NIR+Red) | ΔNDVI ≤ −0.2 → decrease (vegetation loss); ≥ +0.2 → increase |
| `mndwi` | (Green−SWIR1)/(Green+SWIR1) | sign flip: >0 → ≤0 = water→land (decrease); ≤0 → >0 = land→water (increase) |
| `nbr` | (NIR−SWIR2)/(NIR+SWIR2) | dNBR = before−after ≥ 0.27 → decrease (burned, USGS moderate-low+) |

Division by zero results in NaN, which becomes nodata. Mask colours: decrease red, increase green, semi-transparent.
Changed area (km²) per class gets computed on the UTM grid, before reprojection.

### Orbits

- Map STAC `platform` (normalised case-insensitively) to NORAD ID: Sentinel-2A 40697,
  Sentinel-2B 42063, Sentinel-2C 60989. *(Verify the IDs against Space-Track in the first orbit task.)*
- **Overpass time ≠ STAC `datetime`.** On S2 L2A, `datetime` is the *datatake sensing start*.
  It's shared by every tile in a datatake that can last tens of minutes, so at ~7 km/s a dot drawn at
  that instant can land thousands of km from the AOI. The backend therefore computes the
  **overpass time**: propagate the TLE with Python `sgp4` at 1 s steps over
  [`datetime` − 5 min, `datetime` + 60 min], then take the instant where the sub-satellite
  point is closest to the AOI centroid. *(Builder's call; it follows from the "wrong place" anti-goal.)*
  Acceptance test: at the overpass time, the sub-satellite point is within the half swath
  (~145 km) of the AOI centroid. If not, return orbit `null` with a reason rather than draw it wrong.
- Space-Track `gp_history` query for that NORAD ID with EPOCH within ±3 days of `datetime`.
  Choose the element set whose epoch is closest to it (the ≤ 1 h difference to the overpass doesn't matter). One login session per
  backend process; one query per (satellite, day).
- Disk cache under `backend/.cache/spacetrack/` (git-ignored), keyed by (NORAD, acquisition date).
- No credentials or Space-Track unreachable: analysis still succeeds, `orbit` is `null`
  with a `reason`, and the UI shows "orbit unavailable". Null orbits are **not** cached, so the
  next run retries.

### Response

```json
{
  "id": "<hash of request>",
  "bounds": [minLon, minLat, maxLon, maxLat],
  "before": { "image_url": "/results/<id>/before.png", "datetime": "...", "platform": "Sentinel-2B",
              "invalid_fraction": 0.03, "item_ids": ["..."],
              "orbit": { "norad_id": 42063, "tle": ["1 ...", "2 ..."], "epoch": "...",
                         "overpass_time": "...", "miss_distance_km": 12.3 } },
  "after":  { ... },
  "change": { "image_url": "/results/<id>/change.png", "detector": "ndvi",
              "area_km2": { "decrease": 12.4, "increase": 0.8 } }
}
```

Caches (all under the git-ignored `backend/.cache/`; builder's call):
- **Results** `results/<id>/`: key = hash of the normalised request **plus a `PIPELINE_VERSION`
  constant**. Bump it whenever processing changes, so stale results never get served. Served as static files.
- **STAC searches** `stac/`: key = (bbox, date window). Stored as JSON item collections.
- **Bands** `bands/`: the loaded AOI stack per (bbox, solar day), stored as compressed NetCDF
  (≤ ~60 MB per 30 km AOI). Changing the detector or tuning thresholds then needs no network.
  There's no eviction policy; `make clean-cache` wipes it.

Fully offline only applies to things already fetched; new AOIs or dates need the network. The endpoint is synchronous; the
first run may take tens of seconds, so the frontend shows a spinner.

## Frontend behaviour

```
┌──────────────────────────────────────────────┬──────────────┐
│            Cesium globe                      │ Preset  [▾]  │
│     ── orbit track    ● sat at acquisition   │ or [Draw ▭]  │
│     ▭ AOI: before│after swipe + change mask  │ Before / After│
│                                              │ Detector [▾] │
│                                              │ [Run]        │
│                                              ├──────────────┤
│                                              │ S2B · 3% cld │
│                                              │ 12.4 km² Δ   │
└──────────────────────────────────────────────┴──────────────┘
```

- Selecting a preset fills the bbox, dates and detector, and flies the camera there. **Draw** lets you drag a rectangle;
  it's rejected client-side if > 30 km per side (the server validates as well).
- Before/after are two image layers on the AOI rectangle, with Cesium's split-screen swipe. The change mask is a
  third layer with an on/off toggle.
- Orbit: `satellite.js` propagates the returned TLE at 30 s steps over ±50 min around the
  backend's `overpass_time` (≈ one revolution) and draws a polyline plus a point at that instant. Each date gets its own colour.
  The info panel shows the side under the swipe.
- Pure modules (API client, orbit sampling, bbox/size validation, state) are separate from Cesium
  wiring so they can be unit-tested with vitest.

## Presets

| Name | Change | Detector | Dates (target) |
|---|---|---|---|
| Rondônia deforestation, Brazil | forest loss | ndvi | 2017-07 → 2023-07 (dry season) |
| Lake Mead shoreline, USA | water → land | mndwi | 2019-06 → 2022-07 |
| Marker Wadden islands, NL | land reclamation | mndwi | 2016-06 → 2021-06 |
| Jasper wildfire, Canada | burn scar | nbr | 2024-07 (pre-fire) → 2024-08/09 |

Exact bboxes and dates are tuned by the builder: each must give a scene ≤ 20 % invalid and a
visibly convincing change map. First check that Planetary Computer has L2A coverage for the
2016–2017 dates; if not, move to the earliest year it has.
UI labels the mask classes per detector (e.g. ndvi: "vegetation loss / gain"; mndwi:
"water → land / land → water"; nbr: "burned").

## Testing strategy

- **Unit (offline):** index math on tiny hand-computed arrays; SCL invalid-mask; BOA offset by
  baseline; scene grouping/selection with fake STAC items; bbox/date validation; platform→NORAD;
  closest-epoch selection; RGB stretch; PNG writer (round-trip); area computation.
- **API:** FastAPI `TestClient` with injected fakes for STAC, band loading and Space-Track.
- **HTTP clients:** Space-Track client tested against recorded/synthetic responses (no real
  data committed).
- **Integration:** `@pytest.mark.network` end-to-end on one small preset, skipped by default and
  in CI.
- **Frontend:** vitest for pure modules; Cesium rendering is checked by hand.

## Phases

1. **MVP.** One hardcoded preset (Rondônia) through the full pipeline; frontend shows before/after toggle,
   mask, orbit + position.
2. **Generalise.** All four presets, draw-rectangle, date pickers, detector selection, swipe, README + GIF + CI.
3. **Learned detector.** Train a Siamese U-Net on OSCD in `ml/`. It's exposed as `LearnedDetector`
   behind the same interface. (OSCD is small, only 24 pairs, so expect a modest model; scope gets its own brainstorm.)
4. **Live tracking.** Current positions of the S2 constellation from CelesTrak current GP data,
   fetched at most every 2 h and cached. Scope gets its own brainstorm.

## Left to the builder

Library versions; internal module layout; styling; exact preset bboxes/dates; threshold
tuning per preset (keep defaults documented); orbit/mask colours; Makefile details.
