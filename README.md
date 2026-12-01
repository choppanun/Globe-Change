# Globe-Change

Pick an area on a 3D globe and two dates. Globe-Change finds the clearest Sentinel-2 scene
near each date, maps what changed between them (forest loss, shrinking water, new land, burn
scars, and new construction with a learned model), and shows **which satellite took each image, its orbit, and where it was at that moment.**

![Demo: the New Administrative Capital preset (learned urban-change detector) with before/after swipe over 2017 desert and the 2023 city, the change mask, and the orbit of the satellite that took both images](docs/demo.gif)

## Quickstart

Requirements: Python ≥ 3.12 with [uv](https://docs.astral.sh/uv/), Node LTS, `make`.

```bash
make setup
```

```bash
cp backend/.env.example backend/.env
```

```bash
cp frontend/.env.example frontend/.env.local
```

Then fill in the two files (both are git-ignored):

- **`backend/.env`**: a free [Space-Track](https://www.space-track.org/auth/createAccount)
  account. Optional: without it everything works except the orbits, which show as
  "unavailable".
- **`frontend/.env.local`**: a free [Cesium ion](https://ion.cesium.com/tokens) token for
  high-resolution base imagery. Optional: without it the globe uses Cesium's bundled
  low-resolution imagery. The token is visible to the browser, so **restrict it to
  `http://localhost:5173`** in the ion dashboard.

```bash
make dev
```

Open http://localhost:5173, keep the first preset, and press **Run analysis**. The first run
downloads imagery and takes about a minute; after that the bands are cached and runs take
seconds. Drag the divider on the globe to swipe between before (left) and after (right).

## Presets

Each was tuned against real scenes; the reasoning sits next to each one in
[`presets.py`](backend/src/globe_change/presets.py).

| Preset | Detector | Dates | Change found |
|---|---|---|---|
| Amazon deforestation, Ponta do Abunã, Brazil | NDVI | 2017-07 → 2023-07 | ~190 km² vegetation loss |
| Lake Mead shoreline retreat, USA | MNDWI | 2019-06 → 2022-07 | ~18 km² water → land |
| Marker Wadden islands, Netherlands | MNDWI | 2016-04 → 2021-06 | ~4.5 km² new land |
| Jasper wildfire, Canada | NBR | 2024-07 → 2024-09 | ~154 km² burned |
| New Administrative Capital, Egypt | learned (`urban`) | 2017-03 → 2023-03 | ~54 km² urban change |

The last preset needs a trained model; see [Learned detector](#learned-detector).

You can also **Draw area** (two clicks, each side ≤ 30 km) and pick your own dates and
detector.

### Live satellites

Tick **Live satellites** to see where Sentinel-2A, 2B and 2C are right now, each moving in
real time with its next ~100 minutes of ground track. Current element sets come from
[CelesTrak](https://celestrak.org/) through the backend, which caches them and asks
CelesTrak again at most every two hours. If CelesTrak is unreachable it keeps showing the
last elements and the panel marks them stale. Live satellites are drawn in grey, so they
can't be confused with the cyan/orange orbits of the satellites that took your images.

## How it works

```mermaid
flowchart LR
    A["STAC search<br/>±15 days"] --> B["Score each day by<br/>cloud fraction in the AOI"]
    B --> C["Load bands on one<br/>UTM grid, fix BOA offset"]
    C --> D["Index detector,<br/>clouds masked in both dates"]
    D --> E["PNGs in lon/lat<br/>+ changed area"]
    A --> F["Space-Track TLE<br/>near acquisition"] --> G["SGP4: find the<br/>real overpass"]
```

More detail, including the caches and module layout, is in
[docs/architecture.md](docs/architecture.md).

A few decisions that matter for correctness:

- **Cloud scoring inside the AOI, not per tile.** A scene's `eo:cloud_cover` describes a
  110 km tile. Globe-Change loads only the Scene Classification Layer (SCL, 20 m) over the
  AOI for every candidate day and picks the one with the fewest invalid pixels (no data,
  saturated, cloud shadow, clouds, cirrus). If the best is still more than 20% invalid, you
  get a message naming the best date and its percentage instead of a cloudy result.
- **Clouds never count as change.** A pixel enters the change map only if it is valid in
  *both* dates.
- **BOA offset.** From processing baseline 04.00 (data from 25 January 2022 on), ESA adds
  1000 to every L2A value. Globe-Change subtracts it per scene before scaling, otherwise
  indices shift between older and newer scenes, and three of the four presets cross that
  date.
- **Same stretch for both dates.** The RGB previews use a fixed 0–0.3 reflectance stretch,
  so before and after look different only when the ground did.
- **Overpass ≠ STAC `datetime`.** On Sentinel-2 L2A, `datetime` is the start of a datatake
  that can last tens of minutes. Drawing the satellite at that instant can place it
  thousands of km from the AOI. The backend propagates the **historical** element set from
  Space-Track (not today's, which would be wrong by years) at 1 s steps and finds the moment
  the ground track passes closest to the AOI. Across the presets the real pass came 6–15
  minutes after `datetime`, roughly 2,500–6,000 km of ground track. If the closest pass is more than half a swath (145 km) away, the orbit is
  reported as unavailable rather than drawn wrong.

## Detectors

All four implement one `ChangeDetector` protocol
([`detectors/base.py`](backend/src/globe_change/detectors/base.py)).

| Detector | Index | Change rule |
|---|---|---|
| `ndvi` | (NIR − Red) / (NIR + Red) | ΔNDVI ≤ −0.2 → vegetation loss; ≥ +0.2 → gain |
| `mndwi` | (Green − SWIR1) / (Green + SWIR1) | sign flip: > 0 → ≤ 0 is water → land; ≤ 0 → > 0 is land → water |
| `nbr` | (NIR − SWIR2) / (NIR + SWIR2) | dNBR = before − after ≥ 0.27 → burned (USGS moderate-low severity and up) |
| `urban` | learned: FC-Siam-diff U-Net on 6 bands | change probability ≥ the threshold chosen on validation cities → urban change |

### Learned detector

`urban` is a Siamese U-Net (FC-Siam-diff, 1.9 M parameters) trained on the
[OSCD](https://rcdaudt.github.io/oscd/) urban change labels. The labels sit on re-fetched L2A
imagery loaded with the app's own pipeline, so the model trains on what it sees in the app. It runs in
the backend with onnxruntime (no PyTorch). On the 9 OSCD test cities, scored once:

| Method | Precision | Recall | F1 | IoU |
|---|---|---|---|---|
| FC-Siam-diff (`urban`) | 0.35 | 0.62 | **0.45** | 0.29 |
| ΔNDBI index baseline | 0.09 | 0.17 | 0.12 | 0.06 |

It finds large construction on open ground well, and it misreads farmland whose crops changed
between dates as urban change. [`ml/RESULTS.md`](ml/RESULTS.md) has the full evaluation:
data provenance, per-city scores and failure cases.

**Weights aren't shipped.** OSCD's labels are licensed CC BY-NC-SA, so neither the data nor
a model trained on it is committed. To train it yourself (downloads about 1.4 GB, then
trains for a few minutes on an Apple-silicon GPU or longer on CPU):

```bash
make ml-data
```

```bash
make train
```

```bash
make eval
```

`make train` copies `urban.onnx` and `urban.json` into `backend/models/`. Without them,
`urban` requests return a clear "not trained" error and the other detectors work as before.

## Testing

```bash
make test
```

```bash
make lint
```

The ML code has its own suite (no dataset or GPU needed): `make test-ml` and `make lint-ml`.

The backend suite runs fully offline: STAC, band loading and Space-Track sit behind
protocols, and the tests inject fakes. Space-Track tests use synthetic responses and the
public Vallado test TLE, so no Space-Track data is committed. CI runs ruff, mypy (strict),
pytest, tsc, eslint, vitest and a production build, with no network or credentials.

End-to-end tests against the real services run every preset through the API:

```bash
cd backend && uv run pytest -m network
```

## Limitations

- **Small areas only.** Each side is capped at 30 km, and the request is synchronous (no job
  queue), so the first run of a new area blocks for up to a minute.
- **The learned detector saw little data.** It was trained on 10 OSCD cities and confuses
  farmland change with construction; read its maps as candidates, not a census.
- **Thresholds are global.** The index thresholds aren't tuned per biome or season. Matching
  the day of year between dates helps, since seasonal browning otherwise reads as loss.
- **Snow melt looks like change.** Snow isn't masked, so snow melting between dates lowers
  NBR and NDVI and can show up as "burned" or "loss" on mountains. The Jasper preset is
  framed to avoid it.
- **Large images.** Results are full-resolution PNGs (about 15 MB per image for a 30 km
  area), which is fine locally but not tuned for the web.

## Data

Imagery: Copernicus Sentinel-2 L2A data via the
[Microsoft Planetary Computer](https://planetarycomputer.microsoft.com/). Orbital elements:
[Space-Track.org](https://www.space-track.org/), fetched with your own account and cached
locally only. Change labels for the learned detector:
[OSCD](https://rcdaudt.github.io/oscd/) (Daudt et al., 2018), CC BY-NC-SA, downloaded by
`make ml-data` and kept local.
