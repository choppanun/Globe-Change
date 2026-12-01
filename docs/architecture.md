# Architecture

Globe-Change is two processes on one machine: a FastAPI backend that does all the
remote-sensing and orbital work in plain Python, and a Vite + TypeScript frontend that
draws the results on a Cesium globe.

## Request flow

```mermaid
flowchart LR
    subgraph Browser["Frontend (Vite + TS + Cesium)"]
        UI["Panel: preset / draw area,<br/>dates, detector"]
        Globe["Cesium globe:<br/>swipe, mask, orbits"]
        SatJS["satellite.js<br/>(orbit track ±50 min)"]
    end

    subgraph API["Backend (FastAPI)"]
        Route["POST /api/analyze<br/>validate · result cache"]
        Pipe["pipeline.analyze()"]
    end

    subgraph Pipeline["Pipeline stages (pure Python, injected I/O)"]
        direction TB
        STAC["stac/: search ±15 days,<br/>group by solar day"]
        Score["scenes/: SCL invalid fraction<br/>in the AOI → best day"]
        Bands["raster/: load bands on one UTM grid,<br/>BOA offset per baseline"]
        Det["detectors/: NDVI · MNDWI · NBR · urban (ONNX)<br/>(cloud-masked in both dates)"]
        Render["render/: fixed stretch, mask colours,<br/>reproject to EPSG:4326, PNG"]
        Orbit["orbits/: Space-Track TLE near acquisition,<br/>SGP4 overpass search"]
    end

    PC[("Planetary Computer<br/>STAC + COGs")]
    ST[("Space-Track<br/>gp_history")]
    Cache[("backend/.cache/<br/>stac · bands · spacetrack · results")]

    UI -->|JSON request| Route --> Pipe
    Pipe --> STAC --> Score --> Bands --> Det --> Render
    Pipe --> Orbit
    STAC <--> PC
    Bands <--> PC
    Orbit <--> ST
    STAC & Bands & Orbit & Route <--> Cache
    Route -->|"JSON: bounds, scenes, orbit TLEs, area"| Globe
    Render -->|"before / after / change PNGs<br/>via /results"| Globe
    Route --> SatJS --> Globe
```

## Module map

| Package | Responsibility | External I/O (behind a protocol) |
|---|---|---|
| `geo` | `BBox`, geodesic side lengths, UTM zone, 30 km validation | — |
| `stac/` | Planetary Computer search, solar-day grouping, JSON cache of **unsigned** items | `StacSource` |
| `scenes/` | Lowest AOI invalid fraction wins, ties by date proximity; readable errors | — |
| `raster/` | DN → reflectance (BOA offset), SCL masks, odc-stac loader, NetCDF cache | `BandLoader` |
| `detectors/` | `ChangeDetector` protocol, the three index detectors and `LearnedDetector` (`urban`: the ML model run with onnxruntime in overlapping 512 px tiles) | model file in `models_dir` |
| `render/` | RGB stretch, mask colours, WGS84 reprojection, area, PNG | — |
| `orbits/` | Platform → NORAD, Space-Track client, SGP4 overpass, never-raising service | `TleSource` |
| `pipeline` | Orchestrates the stages for one request | all three, injected |
| `api/` | Pydantic models, validation, result cache, static `/results` | — |

The three protocols are why the whole backend runs offline in tests: `tests/fakes.py`
provides an in-memory STAC source and band loader, and `NullTleSource` stands in for
Space-Track.

## Caches

Everything lives under the git-ignored `backend/.cache/` and is safe to delete
(`make clean-cache`).

| Cache | Key | Why |
|---|---|---|
| `stac/` | bbox + date window | Search results stored **unsigned**: Planetary Computer SAS signatures expire after ~1 h, so items are signed only at load time. |
| `bands/` | bbox + solar day + EPSG | Compressed NetCDF of the AOI stack. Re-running with another detector or threshold needs no network. |
| `spacetrack/` | NORAD id + acquisition date | Space-Track's user agreement forbids redistribution, so this stays local; it also keeps us inside its rate limits. |
| `results/` | request + `PIPELINE_VERSION` (+ SHA-256 of `urban.onnx` and `urban.json` for `urban`) | PNGs and `result.json`. Results with a *transient* orbit failure (no credentials, network) are not cached, so the next run retries. Retraining changes the model hash, so old `urban` results are never served. |

## Learned detector (`ml/`)

`ml/` is a separate uv project with PyTorch; the backend never imports torch. It depends on
the backend package by path and reuses its STAC search, band loader and reflectance code, so
the model trains on exactly the imagery the app feeds it.

```mermaid
flowchart LR
    A["make ml-data<br/>OSCD labels + dates"] --> B["re-fetch L2A pairs<br/>(app's loader), warp labels"]
    B --> C["make train<br/>FC-Siam-diff, MPS/CPU"]
    C --> D["urban.onnx + urban.json<br/>→ backend/models/"]
    D --> E["make eval<br/>test cities, once"]
    D --> F["LearnedDetector<br/>(onnxruntime)"]
```

The ONNX graph takes reflectance and contains the normalisation, so the backend only stacks
the six bands. Invalid pixels are filled with the training band means (what the model saw
for clouds in training) and come out as no-data. Data, labels and weights are git-ignored
(OSCD's labels are CC BY-NC-SA). Without a model, `urban` requests return 422.

## Why the overpass is searched for

On Sentinel-2 L2A, STAC `datetime` is the *datatake sensing start*, shared by every tile in
a datatake that can last tens of minutes. Across the presets the real overpass came 6–15
minutes later, roughly 2,500–6,000 km of ground track. The backend therefore propagates the historical TLE
at 1 s steps over [`datetime` − 5 min, `datetime` + 60 min] and takes the instant the
sub-satellite point is closest to the AOI centre. If that is more than half a swath
(145 km) away, the orbit is reported as unavailable rather than drawn in the wrong place.
