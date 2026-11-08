# Globe-Change (Phases 1–2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Local web app: pick an AOI and two dates on a Cesium globe, get before/after Sentinel-2 imagery, a cloud-masked change map, and the capturing satellite's orbit and overpass position.

**Architecture:** A FastAPI backend runs a pure-Python pipeline (STAC search → SCL scene selection → band loading → index-based `ChangeDetector` → PNG rendering → Space-Track TLE + SGP4 overpass). All I/O sits behind injected protocols, so tests use fakes. A Vite + TypeScript frontend draws the PNGs as Cesium image layers and propagates the returned TLE with satellite.js.

**Tech Stack:** Python ≥3.12, uv, FastAPI, pydantic-settings, pystac-client, planetary-computer, odc-stac, xarray, rioxarray, numpy, Pillow, httpx, skyfield (wraps `sgp4`), pytest. Node LTS, Vite, TypeScript (strict), CesiumJS, vite-plugin-cesium, satellite.js, vitest, eslint.

**Spec:** `docs/superpowers/specs/2026-11-08-globe-change-design.md`

**Scope:** Spec phases 1 (MVP, Tasks 1–14) and 2 (generalise, Tasks 15–19). Phases 3 (learned detector) and 4 (live tracking) each get their own brainstorm + plan.

## Global Constraints

- Local only. No hosting, auth or job queue. `POST /api/analyze` is synchronous.
- Secrets: `SPACETRACK_USER`, `SPACETRACK_PASSWORD` in `backend/.env`; `VITE_CESIUM_ION_TOKEN` in `frontend/.env.local`. Both are git-ignored; commit `.env.example` files.
- Never commit Space-Track data (user agreement). Test fixtures use synthetic responses or the public Vallado test TLE (sat 00005).
- Space-Track: <30 req/min, <300 req/h. Enforce ≥2.5 s between requests per process, with an on-disk cache.
- All caches live under the git-ignored `backend/.cache/` (`results/`, `stac/`, `bands/`, `spacetrack/`).
- `PIPELINE_VERSION = "1"` is part of the result cache key. Bump it whenever processing output changes.
- AOI: each geodesic side ≤ 30 km; `before < after`; both dates ≥ 2015-07-01 and ≤ today; detector ∈ {`ndvi`,`mndwi`,`nbr`}.
- Scene search: ±15 days, STAC pre-filter `eo:cloud_cover < 80`, reject when best AOI invalid fraction > 0.20.
- Invalid SCL classes: {0, 1, 3, 8, 9, 10}.
- BOA offset: subtract 1000 DN when `s2:processing_baseline` ≥ 04.00, then scale ×1/10000.
- RGB stretch: reflectance 0–0.3, gamma 1/2.2, identical for both dates.
- Mask codes: 0 none, 1 decrease, 2 increase, 255 nodata.
- NORAD: Sentinel-2A 40697, Sentinel-2B 42063, Sentinel-2C 60989 (verify in Task 8).
- Overpass search window: [`datetime` − 5 min, `datetime` + 60 min] at 1 s steps; max miss distance 145 km.
- Frontend orbit: ±50 min around `overpass_time` at 30 s steps.
- Network tests are marked `@pytest.mark.network` and excluded by default (`addopts = "-m 'not network'"`). CI never needs network or credentials.
- Commit after every task. Messages use conventional prefixes (`feat:`, `test:`, `chore:`, `docs:`).

## Review Focus

1. **Signed Planetary Computer URLs expire.** Cached STAC items must be stored *unsigned* and signed at load time, or the cache breaks after ~1 h. Test → Task 4.
2. **Close dates resolve to the same scene.** If before and after pick the same solar day, the change map is all-zero and misleading; return 422 "before and after resolved to the same scene (YYYY-MM-DD)". Test → Task 10.
3. **Space-Track unreachable or slow mid-request.** Analysis must still succeed with `orbit: null` and a reason, using a 10 s timeout and never a 500. Test → Task 8.
4. **AOI over the antimeridian, or min > max.** Reject with 422; don't produce a 360°-wide AOI. Test → Task 1.
5. **AOI at a swath edge / outside the footprint.** SCL 0 (no data) counts as invalid, so a fully empty AOI gives fraction 1.0 → "no clear scene", not a black image. Test → Task 2.

---

## File Structure

```
Makefile                                  dev / test / clean-cache targets
.github/workflows/ci.yml                  backend + frontend jobs
backend/
  pyproject.toml  .env.example
  src/globe_change/
    config.py            Settings, PIPELINE_VERSION
    geo.py               BBox, geodesic sides, UTM EPSG, validation
    raster/reflectance.py  DN → reflectance (BOA offset)
    raster/scl.py        SCL valid mask, invalid fraction
    raster/loader.py     BandLoader protocol, OdcBandLoader, CachedBandLoader
    stac/search.py       StacSource protocol, PlanetaryComputerStac (+cache), DayCandidate, group_by_solar_day
    scenes/select.py     SceneChoice, select_best, errors
    detectors/base.py    ChangeDetector protocol, ChangeResult, mask codes
    detectors/indices.py NdviDetector, MndwiDetector, NbrDetector
    detectors/registry.py get_detector
    render/rgb.py        to_rgba (stretch), mask_to_rgba
    render/geo.py        to_wgs84 reprojection, area_km2
    render/png.py        write_png
    orbits/platforms.py  norad_for_platform
    orbits/spacetrack.py Tle, TleSource, SpaceTrackClient, NullTleSource
    orbits/overpass.py   find_overpass
    orbits/service.py    OrbitInfo, OrbitUnavailable, orbit_for_scene
    pipeline.py          AnalysisRequest/Result, analyze
    presets.py           Preset, PRESETS
    api/models.py        pydantic request/response
    api/app.py           create_app, Deps
  tests/  conftest.py (make_item, make_band_dataset) + test_<module>.py per module
frontend/
  package.json  vite.config.ts  tsconfig.json  .env.example  index.html
  src/main.ts  types.ts  api.ts  orbit.ts  bbox.ts  labels.ts
      globe/viewer.ts  globe/layers.ts  globe/orbitLayer.ts  globe/draw.ts  globe/swipe.ts
      ui/panel.ts  styles.css
  tests/api.test.ts  orbit.test.ts  bbox.test.ts  labels.test.ts
```

---

## Phase 1 — MVP

### Task 1: Backend scaffold, settings, and `BBox`

**Files:**
- Create: `backend/pyproject.toml`, `backend/.env.example`, `backend/src/globe_change/{__init__,config,geo}.py`, `.gitignore`, `Makefile`, `.github/workflows/ci.yml`
- Test: `backend/tests/test_geo.py`

**Interfaces:**
- Produces:
  - `config.Settings` (pydantic-settings, `env_file=".env"`): `spacetrack_user: str | None`, `spacetrack_password: str | None`, `cache_dir: Path = Path(".cache")`
  - `config.PIPELINE_VERSION: str = "1"`
  - `geo.BBox(frozen dataclass)`: `min_lon, min_lat, max_lon, max_lat: float`; `centroid() -> tuple[float, float]` (lon, lat); `side_lengths_km() -> tuple[float, float]` (width, height); `utm_epsg() -> int`; `as_list() -> list[float]`; `@classmethod from_list(xs: Sequence[float]) -> BBox`
  - `geo.validate_bbox(b: BBox) -> None`, raises `geo.InvalidBBoxError(msg)`
  - `geo.MAX_SIDE_KM = 30.0`

- [ ] **Step 1: Scaffold.** `uv init --package backend` (Python 3.12). Add runtime deps (fastapi, uvicorn, pydantic-settings, numpy, xarray, rioxarray, odc-stac, pystac-client, planetary-computer, pillow, httpx, skyfield, netcdf4) and dev deps (pytest, ruff, mypy). In `[tool.pytest.ini_options]`, set `markers = ["network: hits real external services"]` and `addopts = "-m 'not network'"`. Add a root `.gitignore` with `.env`, `.env.local`, `backend/.cache/`, `node_modules/`, `dist/`, `.venv/`. `Makefile` targets: `test-backend` (`cd backend && uv run pytest`), `lint-backend` (`uv run ruff check . && uv run mypy src`), `clean-cache` (`rm -rf backend/.cache`). CI workflow: `backend` job with astral-sh/setup-uv, `uv sync`, ruff, mypy, pytest.

- [ ] **Step 2: Write failing tests** in `tests/test_geo.py`:

```python
def test_side_lengths_equator():
    w, h = BBox(0.0, 0.0, 0.2, 0.2).side_lengths_km()
    assert w == pytest.approx(22.26, abs=0.1) and h == pytest.approx(22.11, abs=0.1)

def test_side_lengths_shrink_with_latitude():
    w, _ = BBox(5.0, 52.0, 5.2, 52.2).side_lengths_km()
    assert w == pytest.approx(13.7, abs=0.2)

def test_centroid_and_utm():
    b = BBox(-63.2, -10.0, -62.95, -9.75)
    assert b.centroid() == pytest.approx((-63.075, -9.875))
    assert b.utm_epsg() == 32720           # zone 20 south
    assert BBox(5.2, 52.5, 5.4, 52.7).utm_epsg() == 32631

def test_validate_rejects_too_large():
    with pytest.raises(InvalidBBoxError, match="30 km"):
        validate_bbox(BBox(0, 0, 0.5, 0.1))

@pytest.mark.parametrize("b", [BBox(179.9, 0, -179.9, 0.1), BBox(1, 1, 0, 2), BBox(0, 1, 1, 0),
                               BBox(0, 91, 0.1, 91.1), BBox(0, 0, 0, 0.1)])
def test_validate_rejects_malformed_and_antimeridian(b):
    with pytest.raises(InvalidBBoxError):
        validate_bbox(b)
```

- [ ] **Step 3: Run** `cd backend && uv run pytest tests/test_geo.py -v`. Expected: FAIL (ImportError).
- [ ] **Step 4: Implement** `geo.py` and `config.py`. Sides use `pyproj.Geod(ellps="WGS84").inv`: width along the centroid latitude, height along the centroid longitude. UTM EPSG = 326zz north / 327zz south, with zz from the centroid. Validation: lon in [-180,180], lat in [-90,90], min < max strictly on both axes, both sides ≤ `MAX_SIDE_KM`.
- [ ] **Step 5: Run** the tests plus `uv run ruff check . && uv run mypy src`. Expected: all pass.
- [ ] **Step 6: Commit** `chore: scaffold backend with uv, CI, and BBox validation`.

### Task 2: Reflectance conversion and SCL masking

**Files:**
- Create: `backend/src/globe_change/raster/{__init__,reflectance,scl}.py`
- Test: `backend/tests/test_reflectance.py`, `backend/tests/test_scl.py`

**Interfaces:**
- Produces:
  - `reflectance.to_reflectance(dn: np.ndarray, processing_baseline: str) -> np.ndarray` (float32; DN 0 → NaN; clipped at ≥ 0)
  - `reflectance.BOA_OFFSET = 1000`
  - `scl.INVALID_SCL: frozenset[int] = frozenset({0, 1, 3, 8, 9, 10})`
  - `scl.valid_mask(scl: np.ndarray) -> np.ndarray[bool]`
  - `scl.invalid_fraction(scl: np.ndarray) -> float`

- [ ] **Step 1: Write failing tests:**

```python
def test_old_baseline_no_offset():
    assert to_reflectance(np.array([1500], np.uint16), "03.01")[0] == pytest.approx(0.15)

@pytest.mark.parametrize("bl", ["04.00", "05.09", "05.10"])
def test_new_baseline_subtracts_offset(bl):
    assert to_reflectance(np.array([1500], np.uint16), bl)[0] == pytest.approx(0.05)

def test_nodata_is_nan_and_negative_clipped():
    out = to_reflectance(np.array([0, 500], np.uint16), "04.00")
    assert np.isnan(out[0]) and out[1] == 0.0

def test_valid_mask_and_fraction():
    scl = np.array([[4, 5, 8], [9, 3, 6]], np.uint8)
    assert valid_mask(scl).tolist() == [[True, True, False], [False, False, True]]
    assert invalid_fraction(scl) == pytest.approx(0.5)

def test_all_nodata_is_fully_invalid():          # Review Focus 5
    assert invalid_fraction(np.zeros((4, 4), np.uint8)) == 1.0
```

- [ ] **Step 2: Run** `uv run pytest tests/test_reflectance.py tests/test_scl.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** Compare baselines as `tuple(int(p) for p in s.split("."))` ≥ `(4, 0)`.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: reflectance conversion with BOA offset and SCL cloud masking`.

### Task 3: `ChangeDetector` interface and NDVI detector

**Files:**
- Create: `backend/src/globe_change/detectors/{__init__,base,indices,registry}.py`
- Test: `backend/tests/test_detectors.py`

**Interfaces:**
- Produces:
  - `base.Bands = Mapping[str, np.ndarray]` (keys `"B02"…"B12"`, float32 reflectance, NaN = nodata)
  - `base.NONE, DECREASE, INCREASE, NODATA = 0, 1, 2, 255`
  - `base.ChangeResult(dataclass)`: `score: np.ndarray` (float32, NaN where invalid), `mask: np.ndarray` (uint8)
  - `base.ChangeDetector(Protocol)`: `name: str`, `required_bands: tuple[str, ...]`, `detect(before: Bands, after: Bands, valid: np.ndarray) -> ChangeResult`
  - `base.normalized_difference(a, b) -> np.ndarray` (NaN where a+b == 0)
  - `indices.NdviDetector` (`name="ndvi"`, bands `("B04","B08")`, `threshold=0.2`, score = after − before)
  - `registry.get_detector(name: str) -> ChangeDetector`, raises `KeyError`; `registry.DETECTOR_NAMES: tuple[str, ...]`

- [ ] **Step 1: Write failing tests:**

```python
def bands(red, nir): return {"B04": np.array(red, np.float32), "B08": np.array(nir, np.float32)}

def test_ndvi_loss_gain_none():
    before = bands([0.1, 0.1, 0.1], [0.5, 0.2, 0.3])
    after  = bands([0.1, 0.1, 0.1], [0.2, 0.5, 0.3])
    r = NdviDetector().detect(before, after, np.ones(3, bool))
    assert r.mask.tolist() == [DECREASE, INCREASE, NONE]
    assert r.score[0] == pytest.approx(1/3 - 2/3, abs=1e-6)

def test_ndvi_small_change_is_none():
    r = NdviDetector().detect(bands([0.1], [0.5]), bands([0.1], [0.42]), np.ones(1, bool))
    assert r.mask.tolist() == [NONE]        # ΔNDVI ≈ -0.07

def test_invalid_and_zero_division_are_nodata():
    before = bands([0.1, 0.0], [0.5, 0.0]); after = bands([0.1, 0.1], [0.1, 0.5])
    r = NdviDetector().detect(before, after, np.array([False, True]))
    assert r.mask.tolist() == [NODATA, NODATA] and np.isnan(r.score).all()

def test_registry():
    assert get_detector("ndvi").name == "ndvi"
    with pytest.raises(KeyError): get_detector("nope")
```

- [ ] **Step 2: Run** `uv run pytest tests/test_detectors.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** The mask is `NODATA` wherever `~valid` or the score is NaN.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: ChangeDetector protocol and NDVI detector`.

### Task 4: STAC search, solar-day grouping, search cache

**Files:**
- Create: `backend/src/globe_change/stac/{__init__,search}.py`, `backend/tests/conftest.py`
- Test: `backend/tests/test_stac.py`

**Interfaces:**
- Consumes: `BBox` (Task 1).
- Produces:
  - `search.DayCandidate(frozen dataclass)`: `solar_day: date`, `items: tuple[pystac.Item, ...]`, `platform: str`, `datetime: datetime` (earliest item, tz-aware UTC), `processing_baseline: str`
  - `search.StacSource(Protocol)`: `search(bbox: BBox, start: date, end: date) -> list[pystac.Item]` (items unsigned)
  - `search.PlanetaryComputerStac(cache_dir: Path, client: pystac_client.Client | None = None)`. It searches `sentinel-2-l2a` with `query={"eo:cloud_cover": {"lt": 80}}`, and caches the ItemCollection JSON at `cache_dir/stac/<sha256(bbox,start,end)[:16]>.json`.
  - `search.group_by_solar_day(items: Sequence[pystac.Item], lon: float) -> list[DayCandidate]` (sorted by day)
  - `conftest.make_item(id: str, dt: datetime, platform="Sentinel-2B", baseline="05.09", bbox=(...)) -> pystac.Item` with asset hrefs `https://example.blob.core.windows.net/<id>/<band>.tif`

- [ ] **Step 1: Write failing tests:**

```python
def test_two_tiles_same_pass_group_into_one_day():
    items = [make_item("a", dt(2023,7,10,14,5)), make_item("b", dt(2023,7,10,14,5,30))]
    [c] = group_by_solar_day(items, lon=-63.0)
    assert c.solar_day == date(2023,7,10) and len(c.items) == 2 and c.datetime == dt(2023,7,10,14,5)

def test_solar_day_uses_local_time():
    # 01:00 UTC at lon -63 is still the previous local solar day
    [c] = group_by_solar_day([make_item("a", dt(2023,7,11,1,0))], lon=-63.0)
    assert c.solar_day == date(2023,7,10)

def test_cache_hit_skips_client(tmp_path, fake_client):
    src = PlanetaryComputerStac(tmp_path, client=fake_client)
    src.search(BBOX, date(2023,7,1), date(2023,7,31)); src.search(BBOX, date(2023,7,1), date(2023,7,31))
    assert fake_client.calls == 1

def test_cached_items_are_unsigned(tmp_path, fake_client):        # Review Focus 1
    src = PlanetaryComputerStac(tmp_path, client=fake_client)
    items = src.search(BBOX, date(2023,7,1), date(2023,7,31))
    assert all("?" not in a.href for i in items for a in i.assets.values())
```

`fake_client` is a conftest fixture: an object with `search(**kw)` returning a stub whose `item_collection()` returns `pystac.ItemCollection([make_item(...)])`. It counts calls.

- [ ] **Step 2: Run** `uv run pytest tests/test_stac.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** Solar day = `(dt + timedelta(hours=lon/15)).date()`. Open the client with `pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1")`, with **no** `modifier`, so items stay unsigned; Task 5 signs them. The candidate's platform comes from `items[0].properties["platform"]`, and its baseline from `"s2:processing_baseline"`.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: STAC search with on-disk cache and solar-day grouping`.

### Task 5: Band loader with NetCDF cache

**Files:**
- Create: `backend/src/globe_change/raster/loader.py`
- Test: `backend/tests/test_loader.py` (unit + one `network`-marked test)

**Interfaces:**
- Consumes: `BBox`, `DayCandidate`.
- Produces:
  - `loader.BANDS = ("B02", "B03", "B04", "B08", "B11", "B12", "SCL")`
  - `loader.BandLoader(Protocol)`:
    - `load_scl(c: DayCandidate, bbox: BBox, epsg: int) -> xr.DataArray` (uint8, 20 m)
    - `load_bands(c: DayCandidate, bbox: BBox, epsg: int) -> xr.Dataset` (raw DN uint16 + SCL, 10 m, dims `y, x`, CRS set via rioxarray)
  - `loader.OdcBandLoader()`: `odc.stac.load([planetary_computer.sign(i) for i in c.items], bands=…, crs=f"EPSG:{epsg}", resolution=10|20, bbox=bbox.as_list(), groupby="solar_day", resampling={"SCL": "nearest", "*": "bilinear"})`, squeezes `time`
  - `loader.CachedBandLoader(inner: BandLoader, cache_dir: Path)`: caches `load_bands` output at `cache_dir/bands/<sha256(bbox,day,epsg)[:16]>.nc` (zlib compressed). `load_scl` is passed through uncached.
  - `conftest.make_band_dataset(dn: dict[str, np.ndarray], epsg=32720, origin=(500000, 8900000)) -> xr.Dataset`

- [ ] **Step 1: Write failing tests:**

```python
def test_cached_loader_hits_inner_once(tmp_path):
    inner = CountingLoader(make_band_dataset({...4x4 arrays...}))
    cl = CachedBandLoader(inner, tmp_path)
    a = cl.load_bands(CAND, BBOX, 32720); b = cl.load_bands(CAND, BBOX, 32720)
    assert inner.calls == 1
    xr.testing.assert_equal(a, b)
    assert b.rio.crs.to_epsg() == 32720

@pytest.mark.network
def test_odc_loader_real_scene():
    # Rondônia preset, 2023-07: same grid for two different days, expected bands present
    ...
    assert ds_a.rio.transform() == ds_b.rio.transform() and ds_a.sizes == ds_b.sizes
    assert set(BANDS) <= set(ds_a.data_vars)
```

- [ ] **Step 2: Run** `uv run pytest tests/test_loader.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** Write the CRS back after the NetCDF round-trip with `ds.rio.write_crs(epsg)`.
- [ ] **Step 4: Run** the unit tests (PASS), then `uv run pytest -m network tests/test_loader.py -v` once locally (PASS; needs network).
- [ ] **Step 5: Commit** `feat: odc-stac band loader with NetCDF cache`.

### Task 6: Scene selection

**Files:**
- Create: `backend/src/globe_change/scenes/{__init__,select}.py`
- Test: `backend/tests/test_select.py`

**Interfaces:**
- Consumes: `DayCandidate`.
- Produces:
  - `select.SceneChoice(frozen dataclass)`: `candidate: DayCandidate`, `invalid_fraction: float`
  - `select.MAX_INVALID = 0.20`, `select.WINDOW_DAYS = 15`
  - `select.NoScenesError(target: date)`; `select.NoClearSceneError(target: date, best_day: date, best_fraction: float)`. Both subclass `SceneError(Exception)` and carry a readable `str()`.
  - `select.select_best(candidates: Sequence[DayCandidate], score: Callable[[DayCandidate], float], target: date, max_invalid: float = MAX_INVALID) -> SceneChoice`

- [ ] **Step 1: Write failing tests:**

```python
def test_lowest_invalid_wins(): ...           # fractions {d1: .10, d2: .02, d3: .15} → d2
def test_tie_breaks_on_closeness_to_target(): # {Jul 5: .01, Jul 12: .01}, target Jul 10 → Jul 12
def test_too_cloudy_raises_with_details():
    with pytest.raises(NoClearSceneError) as e:
        select_best([cand(date(2023,7,3))], lambda c: 0.35, date(2023,7,1))
    assert e.value.best_day == date(2023,7,3) and e.value.best_fraction == 0.35
    assert "35%" in str(e.value)
def test_no_candidates_raises():
    with pytest.raises(NoScenesError): select_best([], lambda c: 0.0, date(2023,7,1))
```

- [ ] **Step 2: Run** `uv run pytest tests/test_select.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** Sort by `(fraction, abs(day - target))`.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: least-cloudy scene selection within AOI`.

### Task 7: Rendering: RGB stretch, mask colours, reprojection, PNG, area

**Files:**
- Create: `backend/src/globe_change/render/{__init__,rgb,geo,png}.py`
- Test: `backend/tests/test_render.py`

**Interfaces:**
- Produces:
  - `rgb.to_rgba(r, g, b: np.ndarray, valid: np.ndarray) -> np.ndarray` (uint8 H×W×4; stretch 0–0.3, gamma 1/2.2, `np.round`; alpha 0 where `~valid` or NaN)
  - `rgb.MASK_COLORS = {DECREASE: (220, 38, 38, 170), INCREASE: (22, 163, 74, 170)}`; `rgb.mask_to_rgba(mask: np.ndarray) -> np.ndarray` (other codes transparent)
  - `geo.to_wgs84(rgba: np.ndarray, like: xr.DataArray) -> tuple[np.ndarray, tuple[float, float, float, float]]`. It reprojects an H×W×4 array on `like`'s UTM grid to EPSG:4326 using nearest resampling and alpha 0 fill, and returns (rgba, bounds as min_lon, min_lat, max_lon, max_lat).
  - `geo.area_km2(mask: np.ndarray, pixel_size_m: float = 10.0) -> dict[str, float]`, keys `"decrease"`, `"increase"`
  - `png.write_png(path: Path, rgba: np.ndarray) -> None`

- [ ] **Step 1: Write failing tests:**

```python
def test_stretch_values():
    v = np.array([[0.0, 0.075, 0.3, 0.6]], np.float32)
    out = to_rgba(v, v, v, np.ones_like(v, bool))
    assert out[0, :, 0].tolist() == [0, 136, 255, 255] and (out[..., 3] == 255).all()

def test_invalid_and_nan_transparent():
    v = np.array([[0.1, np.nan]], np.float32)
    assert to_rgba(v, v, v, np.array([[False, True]]))[..., 3].tolist() == [[0, 0]]

def test_mask_colors(): ...                    # DECREASE → (220,38,38,170); NONE/NODATA → alpha 0

def test_area():
    m = np.zeros((20, 20), np.uint8); m[:10, :10] = DECREASE; m[0, 10:15] = INCREASE
    assert area_km2(m) == {"decrease": pytest.approx(0.01), "increase": pytest.approx(0.0005)}

def test_to_wgs84_bounds_cover_source(): # 100x100 px grid at UTM 32720 → bounds contain its lon/lat corners ±1e-3

def test_png_roundtrip(tmp_path): ...    # Pillow reads back identical RGBA array
```

- [ ] **Step 2: Run** `uv run pytest tests/test_render.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** `to_wgs84` builds an `xr.DataArray` (band, y, x) using `like`'s coords and CRS, then calls `.rio.reproject("EPSG:4326", resampling=Resampling.nearest, nodata=0)` and takes `.rio.bounds()`.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: RGB/mask rendering, WGS84 reprojection, PNG export, change area`.

### Task 8: Platform mapping and Space-Track client

**Files:**
- Create: `backend/src/globe_change/orbits/{__init__,platforms,spacetrack}.py`
- Test: `backend/tests/test_platforms.py`, `backend/tests/test_spacetrack.py`

**Interfaces:**
- Produces:
  - `platforms.NORAD_IDS = {"sentinel-2a": 40697, "sentinel-2b": 42063, "sentinel-2c": 60989}`; `platforms.norad_for_platform(p: str) -> int`, raises `UnknownPlatformError`
  - `spacetrack.Tle(frozen dataclass)`: `norad_id: int`, `line1: str`, `line2: str`, `epoch: datetime` (UTC)
  - `spacetrack.TleSource(Protocol)`: `tle_near(norad_id: int, when: datetime) -> Tle | None`
  - `spacetrack.TleUnavailableError(reason: str)`. Raised for auth failure, timeout or network error, so callers can turn it into a reason.
  - `spacetrack.SpaceTrackClient(user: str, password: str, cache_dir: Path, http: httpx.Client | None = None, min_interval_s: float = 2.5)`. It logs in lazily (`POST https://www.space-track.org/ajaxauth/login`, form `identity`, `password`). The query is `GET /basicspacedata/query/class/gp_history/NORAD_CAT_ID/{id}/EPOCH/{when-3d}--{when+3d}/orderby/EPOCH asc/format/json`, with an httpx timeout of 10 s. It picks the row with the closest `EPOCH` and caches the chosen row's `TLE_LINE1`, `TLE_LINE2`, `EPOCH` at `cache_dir/spacetrack/{id}_{when:%Y-%m-%d}.json`.
  - `spacetrack.NullTleSource(reason: str = "Space-Track credentials not configured")`: `tle_near` raises `TleUnavailableError(reason)`

- [ ] **Step 1: Verify NORAD IDs.** Look up "SENTINEL-2A/2B/2C" in the Space-Track satcat (web UI, logged in). Correct `NORAD_IDS` if any differ, and note the result in the commit message.
- [ ] **Step 2: Write failing tests:**

```python
@pytest.mark.parametrize("p,i", [("Sentinel-2A", 40697), ("sentinel-2b", 42063), ("SENTINEL-2C", 60989)])
def test_norad_mapping(p, i): assert norad_for_platform(p) == i
def test_unknown_platform():
    with pytest.raises(UnknownPlatformError): norad_for_platform("landsat-8")

# test_spacetrack.py: httpx.MockTransport serving login 200 + synthetic gp_history rows
def test_picks_closest_epoch(tmp_path):      # rows at T-2d, T-6h, T+1d → returns T-6h
def test_second_call_uses_cache(tmp_path):   # transport query count == 1 after two calls
def test_empty_history_returns_none(tmp_path)
def test_login_failure_raises(tmp_path):     # login 401 → TleUnavailableError
def test_network_error_raises(tmp_path):     # Review Focus 3: transport raises httpx.ConnectError → TleUnavailableError
```

Construct the client with `min_interval_s=0` in tests.

- [ ] **Step 3: Run** `uv run pytest tests/test_platforms.py tests/test_spacetrack.py -v`. Expected: FAIL.
- [ ] **Step 4: Implement.** Space-Track `EPOCH` strings look like `"2023-07-10T08:12:34.123456"` with no timezone, so treat them as UTC. Throttle with `time.monotonic()`.
- [ ] **Step 5: Run.** Expected: PASS.
- [ ] **Step 6: Commit** `feat: Sentinel-2 NORAD mapping and cached Space-Track gp_history client`.

### Task 9: Overpass computation and orbit service

**Files:**
- Create: `backend/src/globe_change/orbits/{overpass,service}.py`
- Test: `backend/tests/test_overpass.py`, `backend/tests/test_orbit_service.py`

**Interfaces:**
- Consumes: `Tle`, `TleSource`, `TleUnavailableError`, `norad_for_platform`.
- Produces:
  - `overpass.find_overpass(tle: Tle, start: datetime, centroid: tuple[float, float], before_min: float = 5, after_min: float = 60, step_s: float = 1) -> tuple[datetime, float]`. Returns (time of minimum ground distance between the sub-satellite point and `centroid` (lon, lat), that distance in km).
  - `service.MAX_MISS_KM = 145.0`
  - `service.OrbitInfo(frozen dataclass)`: `norad_id: int`, `tle: tuple[str, str]`, `epoch: datetime`, `overpass_time: datetime`, `miss_distance_km: float`
  - `service.OrbitUnavailable(frozen dataclass)`: `reason: str`
  - `service.orbit_for_scene(platform: str, acquired: datetime, centroid: tuple[float, float], tles: TleSource) -> OrbitInfo | OrbitUnavailable` (never raises)

- [ ] **Step 1: Write failing tests:**

```python
VANGUARD = Tle(5, "1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753",
                  "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667",
                  datetime(2000, 6, 27, 18, 50, 19, tzinfo=UTC))

def test_finds_known_subpoint():
    t0 = datetime(2000, 6, 27, 20, 0, tzinfo=UTC)
    lon, lat = subpoint(VANGUARD, t0)                      # helper using skyfield
    t, miss = find_overpass(VANGUARD, t0 - timedelta(minutes=20), (lon, lat))
    assert abs((t - t0).total_seconds()) <= 1 and miss < 1.0

# test_orbit_service.py with FakeTleSource
def test_returns_info_within_swath()                       # centroid = subpoint → OrbitInfo
def test_miss_beyond_swath_is_unavailable()                # centroid 1000 km off-track → reason contains "km"
def test_unknown_platform_is_unavailable()
def test_tle_source_error_is_unavailable()                 # NullTleSource → reason == "Space-Track credentials not configured"
def test_no_tle_is_unavailable()                           # tle_near → None
```

- [ ] **Step 2: Run** `uv run pytest tests/test_overpass.py tests/test_orbit_service.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** Use skyfield's `EarthSatellite(line1, line2, ts=load.timescale())` (sgp4 underneath), a vectorised time array over the window, `wgs84.subpoint_of(sat.at(times))`, then haversine distance (R = 6371 km) and argmin. `orbit_for_scene` catches `UnknownPlatformError` and `TleUnavailableError`.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: SGP4 overpass search and orbit service`.

### Task 10: Pipeline orchestration

**Files:**
- Create: `backend/src/globe_change/pipeline.py`
- Test: `backend/tests/test_pipeline.py`

**Interfaces:**
- Consumes: everything from Tasks 1–9.
- Produces:
  - `pipeline.AnalysisRequest(frozen dataclass)`: `bbox: BBox`, `before: date`, `after: date`, `detector: str`
  - `pipeline.SceneSummary(dataclass)`: `image_path: Path`, `datetime: datetime`, `platform: str`, `invalid_fraction: float`, `item_ids: list[str]`, `orbit: OrbitInfo | OrbitUnavailable`
  - `pipeline.AnalysisResult(dataclass)`: `bounds: tuple[float, float, float, float]`, `before: SceneSummary`, `after: SceneSummary`, `change_path: Path`, `detector: str`, `area_km2: dict[str, float]`
  - `pipeline.SameSceneError(SceneError)` (day: date)
  - `pipeline.analyze(req: AnalysisRequest, stac: StacSource, loader: BandLoader, tles: TleSource, out_dir: Path) -> AnalysisResult`. Writes `before.png`, `after.png`, `change.png` into `out_dir`.

- [ ] **Step 1: Write failing tests**, using `FakeStac` (returns `make_item`s per window) and `FakeLoader` (returns `make_band_dataset` arrays: 8×8, before NIR 0.5 everywhere, after NIR 0.1 in a 4×4 block, SCL 4, red 0.1):

```python
def test_end_to_end_with_fakes(tmp_path):
    r = analyze(REQ, FakeStac(), FakeLoader(), NullTleSource(), tmp_path)
    assert r.area_km2["decrease"] == pytest.approx(16 * 100 / 1e6)
    assert {p.name for p in tmp_path.iterdir()} == {"before.png", "after.png", "change.png"}
    assert isinstance(r.before.orbit, OrbitUnavailable)
    assert r.before.platform == "Sentinel-2B"

def test_cloud_in_either_date_is_nodata(tmp_path):  # SCL 9 in the block on 'after' → area 0, mask NODATA there
def test_too_cloudy_propagates(tmp_path):          # all SCL 9 → NoClearSceneError
def test_same_scene_rejected(tmp_path):            # Review Focus 2: both windows return only the same day → SameSceneError
def test_boa_offset_applied_per_scene(tmp_path):   # before baseline "03.01" DN 1500, after "04.00" DN 2500 → equal reflectance → no change
```

- [ ] **Step 2: Run** `uv run pytest tests/test_pipeline.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** `analyze`:
  1. For each date, `stac.search(bbox, d−15, d+15)` → `group_by_solar_day` → `select_best(score=lambda c: invalid_fraction(loader.load_scl(c, bbox, epsg).values))`.
  2. If both choices are the same day, raise `SameSceneError`.
  3. `loader.load_bands` for both.
  4. `to_reflectance` per band using each candidate's baseline.
  5. `valid = valid_mask(before.SCL) & valid_mask(after.SCL)`.
  6. Run the detector.
  7. Compute `area_km2` on the UTM grid.
  8. `to_rgba` → `to_wgs84` → `write_png` for before, after and mask (use the bounds from the mask call).
  9. Call `orbit_for_scene` per date with `bbox.centroid()`.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: analysis pipeline wiring scene selection, detection, rendering, orbits`.

### Task 11: FastAPI app, presets endpoint, result cache

**Files:**
- Create: `backend/src/globe_change/{presets.py,api/__init__.py,api/models.py,api/app.py}`
- Test: `backend/tests/test_api.py`

**Interfaces:**
- Consumes: `analyze`, `AnalysisRequest`, errors, `Settings`, `PIPELINE_VERSION`, `validate_bbox`, `DETECTOR_NAMES`.
- Produces:
  - `presets.Preset(frozen dataclass)`: `id`, `name`, `description: str`, `bbox: BBox`, `before: date`, `after: date`, `detector: str`
  - `presets.PRESETS: list[Preset]`. Phase 1 contains only `Preset("rondonia", "Rondônia deforestation, Brazil", …, BBox(-63.20, -10.00, -62.95, -9.75), date(2017,7,15), date(2023,7,15), "ndvi")`.
  - `api.models.AnalyzeRequest` (pydantic): `bbox: list[float]` (len 4), `before: date`, `after: date`, `detector: Literal["ndvi","mndwi","nbr"]`. Validators enforce the Global Constraints (bbox via `validate_bbox`, `before < after`, both ≥ 2015-07-01 and ≤ today).
  - `api.models.AnalyzeResponse`: exactly the spec's response JSON. `orbit` is `{norad_id, tle, epoch, overpass_time, miss_distance_km}` or `null`, plus a sibling `orbit_unavailable_reason: str | None`.
  - `api.app.Deps(dataclass)`: `stac: StacSource`, `loader: BandLoader`, `tles: TleSource`
  - `api.app.create_app(settings: Settings | None = None, deps: Deps | None = None) -> FastAPI`. With no deps it builds real ones: `PlanetaryComputerStac`, `CachedBandLoader(OdcBandLoader())`, and `SpaceTrackClient` if credentials are set, else `NullTleSource`.
  - Module-level `app = create_app()` for `uvicorn globe_change.api.app:app`.
  - Routes: `GET /api/presets`; `POST /api/analyze`; static `/results` → `cache_dir/results`.

- [ ] **Step 1: Write failing tests** (`TestClient(create_app(Settings(cache_dir=tmp_path), Deps(FakeStac(), FakeLoader(), NullTleSource())))`):

```python
def test_presets_lists_rondonia(client): assert client.get("/api/presets").json()[0]["id"] == "rondonia"
def test_analyze_ok_and_pngs_served(client):
    r = client.post("/api/analyze", json=REQ_JSON).json()
    assert client.get(r["change"]["image_url"]).status_code == 200
    assert r["before"]["orbit"] is None and "credentials" in r["before"]["orbit_unavailable_reason"]
def test_repeat_request_hits_cache(client, counting_loader): # second POST → loader.load_bands not called again
@pytest.mark.parametrize("patch", [{"bbox": [0, 0, 0.5, 0.1]}, {"after": "2015-01-01"},
                                   {"before": "2030-01-01"}, {"detector": "evi"},
                                   {"before": "2023-07-15", "after": "2023-07-01"}])
def test_invalid_requests_422(client, patch)
def test_scene_errors_are_422_with_message(client_cloudy):    # detail contains "20%" and the best date
def test_same_scene_is_422(client_same_day)
```

- [ ] **Step 2: Run** `uv run pytest tests/test_api.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** Result id = `sha256(json.dumps({**normalized_request, "v": PIPELINE_VERSION}, sort_keys=True))[:16]`. If `results/<id>/result.json` exists, return it. Otherwise run `analyze` into that dir, serialise the response to `result.json` and return it. Don't write `result.json` when either orbit is `OrbitUnavailable` with a transient reason (anything other than "unknown platform"), so the next run retries. Catch `SceneError` → `HTTPException(422, str(e))`. Run the blocking `analyze` with `run_in_threadpool`.
- [ ] **Step 4: Run** the full suite plus lint: `uv run pytest && uv run ruff check . && uv run mypy src`. Expected: PASS.
- [ ] **Step 5: Commit** `feat: FastAPI analyze/presets endpoints with result cache`.

### Task 12: Frontend scaffold, types, API client

**Files:**
- Create: `frontend/` (Vite vanilla-ts), `frontend/vite.config.ts`, `frontend/.env.example`, `frontend/src/{types,api}.ts`
- Modify: `Makefile`, `.github/workflows/ci.yml`
- Test: `frontend/tests/api.test.ts`

**Interfaces:**
- Produces:
  - `types.ts`: `BBox = [number, number, number, number]`; `Detector = "ndvi" | "mndwi" | "nbr"`; `Preset`, `AnalyzeRequest`, `Orbit`, `SceneInfo`, `AnalyzeResponse`, mirroring Task 11's JSON field names exactly (snake_case kept)
  - `api.ts`: `fetchPresets(): Promise<Preset[]>`; `analyze(req: AnalyzeRequest): Promise<AnalyzeResponse>`; `class ApiError extends Error` (message = server `detail`, or a joined pydantic error list)

- [ ] **Step 1: Scaffold.** `npm create vite@latest frontend -- --template vanilla-ts`. Install `cesium satellite.js`, plus dev deps `vite-plugin-cesium vitest eslint typescript-eslint`. In `vite.config.ts`: `cesium()` plugin, and `server.proxy` `/api` and `/results` → `http://localhost:8000`, so no CORS is needed. Set tsconfig to `strict: true`. `.env.example`: `VITE_CESIUM_ION_TOKEN=`. `Makefile`: `dev` runs `uv run uvicorn globe_change.api.app:app --reload` (in backend) and `npm run dev` (in frontend) in parallel; `test` = backend + `npm --prefix frontend test -- --run`. Add a `frontend` CI job: `npm ci`, `npx tsc --noEmit`, `npx eslint .`, `npx vitest run`.
- [ ] **Step 2: Write failing tests** (stub `fetch` with `vi.stubGlobal`):

```ts
it("returns parsed response on 200", async () => { /* … */ expect(res.change.detector).toBe("ndvi"); });
it("throws ApiError with detail string on 422", async () => {
  stubFetch(422, { detail: "No scene ≤20% cloudy within ±15 days of 2017-07-15; best was 2017-07-20 at 35%" });
  await expect(analyze(REQ)).rejects.toThrow(/best was 2017-07-20/);
});
it("joins pydantic validation errors", async () => { /* detail: [{msg:"a"},{msg:"b"}] → "a; b" */ });
```

- [ ] **Step 3: Run** `cd frontend && npx vitest run tests/api.test.ts`. Expected: FAIL.
- [ ] **Step 4: Implement** `api.ts`.
- [ ] **Step 5: Run.** Expected: PASS. Also run `npx tsc --noEmit`, which should be clean.
- [ ] **Step 6: Commit** `chore: scaffold Vite+TS+Cesium frontend with typed API client`.

### Task 13: Orbit sampling and MVP globe view

**Files:**
- Create: `frontend/src/orbit.ts`, `frontend/src/globe/{viewer,layers,orbitLayer}.ts`, `frontend/src/ui/panel.ts`, `frontend/src/styles.css`
- Modify: `frontend/src/main.ts`, `frontend/index.html`
- Test: `frontend/tests/orbit.test.ts`

**Interfaces:**
- Consumes: `api.ts`, `types.ts`.
- Produces:
  - `orbit.ts`: `interface OrbitSample { time: Date; lon: number; lat: number; heightKm: number }`; `positionAt(tle: [string, string], t: Date): OrbitSample`; `sampleOrbit(tle, center: Date, halfWindowMin = 50, stepS = 30): OrbitSample[]`
  - `globe/viewer.ts`: `createViewer(container: HTMLElement): Viewer` (reads `import.meta.env.VITE_CESIUM_ION_TOKEN`; shows a visible warning banner if it's missing)
  - `globe/layers.ts`: `showResult(viewer: Viewer, res: AnalyzeResponse): Promise<ResultLayers>`; `interface ResultLayers { before: ImageryLayer; after: ImageryLayer; change: ImageryLayer; remove(): void }`. Uses `SingleTileImageryProvider.fromUrl(url, { rectangle: Rectangle.fromDegrees(...bounds) })`.
  - `globe/orbitLayer.ts`: `showOrbit(viewer: Viewer, samples: OrbitSample[], at: OrbitSample, color: Color, label: string): Entity[]`
  - `ui/panel.ts`: `renderPanel(root: HTMLElement, handlers: { onRun(): void; onToggleSide(side: "before" | "after"): void; onToggleMask(on: boolean): void }): { setInfo(scene: SceneInfo | null): void; setBusy(b: boolean): void; setError(msg: string | null): void }`

- [ ] **Step 1: Write failing tests** (Vallado TLE as in Task 9):

```ts
it("samples ±50 min at 30 s", () => {
  const s = sampleOrbit(VANGUARD, CENTER);
  expect(s).toHaveLength(201);
  expect(s[100].time.getTime()).toBe(CENTER.getTime());
  expect(s.every(p => Number.isFinite(p.lon) && Number.isFinite(p.lat) && p.heightKm > 0)).toBe(true);
});
it("positionAt matches the centre sample", () => {
  expect(positionAt(VANGUARD, CENTER)).toEqual(sampleOrbit(VANGUARD, CENTER)[100]);
});
```

- [ ] **Step 2: Run** `npx vitest run tests/orbit.test.ts`. Expected: FAIL.
- [ ] **Step 3: Implement** `orbit.ts` using satellite.js `twoline2satrec` → `propagate` → `eciToGeodetic(pos, gstime(t))`, with radians converted to degrees.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Wire the MVP UI** in `main.ts`: fetch presets, then Run analyses the first preset and calls `showResult`. The before/after toggle sets `layer.show`; the mask checkbox toggles `change.show`. Draw both orbits with `showOrbit` (before = cyan, after = orange) centred on `overpass_time`, and show the "orbit unavailable: <reason>" text when `orbit` is null. Fly the camera to the AOI rectangle. Errors go to `setError`.
- [ ] **Step 6: Run** `npx tsc --noEmit && npx eslint . && npx vitest run`. Expected: clean.
- [ ] **Step 7: Commit** `feat: MVP globe view with before/after toggle, change mask, and orbits`.

### Task 14: Phase 1 end-to-end check

**Files:**
- Create: `backend/tests/test_e2e_network.py`

- [ ] **Step 1: Write a network test.** `@pytest.mark.network`: run `create_app()` (real deps) via TestClient on the Rondônia preset. Assert 200, three PNGs reachable, `before.platform` ∈ the NORAD map, `change.area_km2["decrease"] > 0`. If `SPACETRACK_USER` is set, also assert `miss_distance_km < 145`.
- [ ] **Step 2: Run** `cd backend && uv run pytest -m network -v`. Expected: PASS. If it fails, use superpowers:systematic-debugging. If 2017 data is missing or cloudy, adjust the preset dates within the dry season (Jun–Sep).
- [ ] **Step 3: Manual check.** `make dev`, open http://localhost:5173, click Run. Expected: imagery appears in the AOI, the toggle switches before/after, the mask overlays in red, and two orbits are drawn with the satellite point over or beside the AOI.
- [ ] **Step 4: Commit** `test: network end-to-end check for Rondônia preset`.

---

## Phase 2 — Generalise

### Task 15: MNDWI and NBR detectors

**Files:**
- Modify: `backend/src/globe_change/detectors/{indices,registry}.py`
- Test: `backend/tests/test_detectors.py`

**Interfaces:**
- Produces:
  - `MndwiDetector`: `name="mndwi"`, bands `("B03","B11")`. Score = after − before. Mask: before > 0 ∧ after ≤ 0 → `DECREASE` (water→land); before ≤ 0 ∧ after > 0 → `INCREASE`.
  - `NbrDetector`: `name="nbr"`, bands `("B08","B12")`, `threshold=0.27`. Score = dNBR = before − after. dNBR ≥ 0.27 → `DECREASE`. It never emits `INCREASE`.
  - Both registered in `DETECTOR_NAMES`.

- [ ] **Step 1: Write failing tests:**

```python
def test_mndwi_water_to_land_and_back():
    # before G/SWIR (0.3,0.1)→+0.5, after (0.1,0.3)→-0.5 → DECREASE; reversed → INCREASE; (0.3,0.1)→(0.25,0.1) → NONE
def test_nbr_burn():
    # before NIR .4 SWIR2 .1 (NBR .6); after .2/.2 (0) → dNBR .6 → DECREASE; after .35/.12 (≈.489) → dNBR ≈.11 → NONE
def test_registry_has_all(): assert set(DETECTOR_NAMES) == {"ndvi", "mndwi", "nbr"}
```

- [ ] **Step 2: Run.** Expected: FAIL. **Step 3: Implement.** **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: MNDWI water-change and NBR burn-scar detectors`.

### Task 16: All four presets, tuned against real data

**Files:**
- Modify: `backend/src/globe_change/presets.py`, `backend/tests/test_api.py`, `backend/tests/test_e2e_network.py`

**Interfaces:**
- Produces: `PRESETS` = `rondonia` (ndvi), `lake-mead` (mndwi, 2019-06 → 2022-07), `marker-wadden` (mndwi, 2016-06 → 2021-06), `jasper` (nbr, 2024-07-10 → 2024-09-01). Each bbox must pass `validate_bbox`.

- [ ] **Step 1: Write failing test** `test_all_presets_valid`: there are 4 presets, ids are unique, `validate_bbox` passes for each, `before < after`, and each detector ∈ `DETECTOR_NAMES`.
- [ ] **Step 2: Run.** Expected: FAIL. **Step 3:** Add the presets with first-guess bboxes. **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Tune.** Parametrise the network e2e test over all presets and run `uv run pytest -m network -v`. For each preset, look at `change.png` in the UI. Adjust bbox and dates until the scene is ≤ 20% invalid and the change is visibly convincing. If Planetary Computer has no L2A for 2016-06 at Marker Wadden, move to the earliest year it has. Record the final choices and the reasons in a short comment per preset.
- [ ] **Step 6: Commit** `feat: four curated presets tuned against real scenes`.

### Task 17: AOI drawing, date and detector form, client-side validation

**Files:**
- Create: `frontend/src/bbox.ts`, `frontend/src/globe/draw.ts`
- Modify: `frontend/src/ui/panel.ts`, `frontend/src/main.ts`
- Test: `frontend/tests/bbox.test.ts`

**Interfaces:**
- Produces:
  - `bbox.ts`: `MAX_SIDE_KM = 30`; `sideLengthsKm(b: BBox): [number, number]` (haversine, R = 6371); `validateBbox(b: BBox): string | null` (null = ok; mirrors the backend rules including antimeridian and min ≥ max); `bboxFromCorners(a: [number, number], b: [number, number]): BBox` (sorts the corners)
  - `globe/draw.ts`: `startRectangleDraw(viewer: Viewer, onDone: (b: BBox) => void): () => void` (two clicks set the corners, with a live rectangle preview; returns cancel)
  - Panel additions: preset `<select>`, a Draw button, two `<input type="date">` (min `2015-07-01`, max today), a detector `<select>`, and inline validation messages. Choosing a preset fills all fields and flies the camera there.

- [ ] **Step 1: Write failing tests:**

```ts
it("equator 0.2° box ≈ 22 km", () => { const [w, h] = sideLengthsKm([0, 0, 0.2, 0.2]); expect(w).toBeCloseTo(22.2, 0); expect(h).toBeCloseTo(22.2, 0); });
it("rejects > 30 km", () => expect(validateBbox([0, 0, 0.5, 0.1])).toMatch(/30 km/));
it("rejects antimeridian / inverted", () => { expect(validateBbox([179.9, 0, -179.9, 0.1])).not.toBeNull(); expect(validateBbox([1, 0, 0, 1])).not.toBeNull(); });
it("bboxFromCorners sorts", () => expect(bboxFromCorners([1, 2], [0, 1])).toEqual([0, 1, 1, 2]));
```

- [ ] **Step 2: Run** `npx vitest run tests/bbox.test.ts`. Expected: FAIL. **Step 3: Implement** `bbox.ts`. **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Implement** `draw.ts` and the panel form. Run is disabled while `validateBbox` returns a message or `before >= after`. Disable camera input (`scene.screenSpaceCameraController.enableInputs = false`) during drawing and restore it on done or cancel.
- [ ] **Step 6: Manual check.** Draw a 10 km box and run it. Draw a 50 km box: Run stays disabled and the message shows.
- [ ] **Step 7: Commit** `feat: draw-rectangle AOI, date/detector form, client-side validation`.

### Task 18: Before/after swipe and per-detector labels

**Files:**
- Create: `frontend/src/globe/swipe.ts`, `frontend/src/labels.ts`
- Modify: `frontend/src/globe/layers.ts`, `frontend/src/ui/panel.ts`, `frontend/src/main.ts`
- Test: `frontend/tests/labels.test.ts`

**Interfaces:**
- Produces:
  - `labels.ts`: `maskLegend(d: Detector): { decrease: string; increase: string | null }`. ndvi → "Vegetation loss" / "Vegetation gain"; mndwi → "Water → land" / "Land → water"; nbr → "Burned" / null.
  - `swipe.ts`: `enableSwipe(viewer: Viewer, layers: ResultLayers, onSideChange: (side: "before" | "after") => void): () => void`. Sets `before.splitDirection = SplitDirection.LEFT` and `after = RIGHT`, and adds a draggable vertical slider bound to `viewer.scene.splitPosition`. `onSideChange` fires according to which side of the slider the AOI centre falls on, and drives which scene's info and orbit get highlighted.

- [ ] **Step 1: Write failing test** `labels.test.ts`: all three detectors return the legend strings above.
- [ ] **Step 2: Run.** Expected: FAIL. **Step 3: Implement** `labels.ts`. **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Implement** the swipe, which replaces the Task 13 toggle. Add a legend under the mask checkbox. The info panel shows the active side: date, platform, cloud %, overpass time and miss distance. The active side's orbit gets full opacity, the other 30%.
- [ ] **Step 6: Manual check** on all four presets. Expected: the slider reveals before on the left and after on the right; the legend matches the detector; the highlight changes with the active side.
- [ ] **Step 7: Commit** `feat: before/after swipe, mask legend, active-side info`.

### Task 19: README, architecture diagram, demo GIF

**Files:**
- Create: `README.md`, `docs/architecture.md` (Mermaid diagram), `docs/demo.gif`
- Modify: `Makefile` (add `setup`: `uv sync` + `npm ci`)

- [ ] **Step 1:** Write the README sections:
  - pitch (2 lines) + GIF
  - quickstart: `make setup`, copy the `.env.example` files, create a free Space-Track account and a URL-restricted Cesium ion token, then `make dev`
  - how it works: pipeline diagram; why SCL-in-AOI scoring; BOA offset; why overpass ≠ STAC datetime
  - detectors table with thresholds
  - testing (`make test`, `pytest -m network`)
  - limitations: 30 km cap, sync requests, index thresholds aren't tuned per biome
  - roadmap: Siamese U-Net, live tracking
- [ ] **Step 2:** Record the GIF (about 20 s): Rondônia preset → swipe → mask toggle → orbit close-up. Keep it ≤ 8 MB.
- [ ] **Step 3: Verify from a clean clone:** `git clone . /tmp/gc && cd /tmp/gc && make setup && make test`. Expected: all tests pass with no `.env`.
- [ ] **Step 4: Commit** `docs: README with architecture, quickstart, and demo GIF`.
