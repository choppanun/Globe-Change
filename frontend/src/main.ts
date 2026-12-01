import { Color, type Entity } from "cesium";
import { analyze, fetchLiveTles, fetchPresets } from "./api";
import { validateBbox, validateDates } from "./bbox";
import { startRectangleDraw } from "./globe/draw";
import { startLive } from "./globe/liveLayer";
import { bboxRectangle, showResult, type ResultLayers } from "./globe/layers";
import { setOrbitOpacity, showOrbit } from "./globe/orbitLayer";
import { enableSwipe } from "./globe/swipe";
import { createViewer } from "./globe/viewer";
import { dataAge, needsRefresh } from "./live";
import { positionAt, sampleOrbit } from "./orbit";
import "./styles.css";
import type { AnalyzeResponse, BBox, Detector, LiveTles, Preset, Side } from "./types";
import { renderPanel, type FormValues } from "./ui/panel";

const ORBIT_COLORS: Record<Side, Color> = { before: Color.CYAN, after: Color.ORANGE };

const viewer = createViewer(document.getElementById("globe")!);
// Dev-only handle for poking at the scene from the browser console.
if (import.meta.env.DEV) (window as unknown as { viewer: typeof viewer }).viewer = viewer;

const state: { presets: Preset[]; bbox: BBox | null; form: FormValues } = {
  presets: [],
  bbox: null,
  form: { before: "", after: "", detector: "ndvi" as Detector },
};
let result: AnalyzeResponse | null = null;
let layers: ResultLayers | null = null;
let disposeSwipe: (() => void) | null = null;
let cancelDraw: (() => void) | null = null;
let orbits: Partial<Record<Side, Entity[]>> = {};
let aoiOutline: Entity | null = null;

// --- Live constellation ---------------------------------------------------------------
const LIVE_CHECK_MS = 15 * 60_000;
let liveData: LiveTles | null = null;
let stopLive: (() => void) | null = null;
let liveTimers: number[] = [];

function showLiveAge(): void {
  if (liveData) panel.setLiveStatus(dataAge(liveData.fetched_at, liveData.stale, new Date()));
}

async function loadLive(): Promise<void> {
  try {
    const data = await fetchLiveTles();
    if (!liveTimers.length) return; // toggled off while loading
    stopLive?.();
    liveData = data;
    stopLive = startLive(viewer, data);
    showLiveAge();
  } catch (e) {
    panel.setLiveStatus(`Live data unavailable: ${e instanceof Error ? e.message : String(e)}`);
  }
}

function setLive(on: boolean): void {
  for (const t of liveTimers) window.clearInterval(t);
  liveTimers = [];
  if (!on) {
    stopLive?.();
    stopLive = null;
    liveData = null;
    panel.setLiveStatus(null);
    return;
  }
  panel.setLiveStatus("Loading current elements…");
  liveTimers = [
    window.setInterval(showLiveAge, 60_000),
    // The backend refetches from CelesTrak at most every 2 h; this only picks that up.
    window.setInterval(() => {
      if (liveData && needsRefresh(liveData.fetched_at, new Date())) void loadLive();
    }, LIVE_CHECK_MS),
  ];
  void loadLive();
}

function flyTo(b: BBox, duration = 2): void {
  viewer.camera.flyTo({ destination: bboxRectangle(b), duration });
}

function showAoiOutline(b: BBox | null): void {
  if (aoiOutline) viewer.entities.remove(aoiOutline);
  aoiOutline = b
    ? viewer.entities.add({
        rectangle: { coordinates: bboxRectangle(b), fill: false, outline: true, outlineColor: Color.YELLOW, height: 0 },
      })
    : null;
}

function validate(): void {
  const msg = state.bbox ? validateBbox(state.bbox) : "Choose a preset or draw an area.";
  panel.setValidation(msg ?? validateDates(state.form.before, state.form.after));
}

function clearResult(): void {
  disposeSwipe?.();
  disposeSwipe = null;
  layers?.remove();
  layers = null;
  for (const es of Object.values(orbits)) for (const e of es) viewer.entities.remove(e);
  orbits = {};
  result = null;
  panel.setResult(null);
}

function highlight(side: Side): void {
  for (const s of ["before", "after"] as const) {
    const es = orbits[s];
    if (es) setOrbitOpacity(es, ORBIT_COLORS[s], s === side ? 1 : 0.3);
  }
  panel.setActiveSide(side);
}

function drawOrbits(res: AnalyzeResponse): void {
  for (const s of ["before", "after"] as const) {
    const orbit = res[s].orbit;
    if (!orbit) continue;
    const at = new Date(orbit.overpass_time);
    const label = `${res[s].platform} · ${s} · ${orbit.overpass_time.slice(0, 16).replace("T", " ")} UTC`;
    const offsetY = s === "before" ? -12 : 12; // keep labels apart on shared ground tracks
    orbits[s] = showOrbit(viewer, sampleOrbit(orbit.tle, at), positionAt(orbit.tle, at), ORBIT_COLORS[s], label, offsetY);
  }
}

async function run(): Promise<void> {
  if (!state.bbox) return;
  panel.setError(null);
  panel.setBusy(true);
  try {
    const res = await analyze({ bbox: state.bbox, ...state.form });
    clearResult();
    result = res;
    layers = await showResult(viewer, res);
    drawOrbits(res);
    panel.setResult(res);
    disposeSwipe = enableSwipe(viewer, layers, res.bounds, highlight);
    flyTo(res.bounds);
  } catch (e) {
    panel.setError(e instanceof Error ? e.message : String(e));
  } finally {
    panel.setBusy(false);
  }
}

function selectPreset(p: Preset): void {
  state.bbox = p.bbox;
  state.form = { before: p.before, after: p.after, detector: p.detector };
  panel.setPresetSelection(p);
  panel.setForm(state.form);
  panel.setBbox(p.bbox);
  showAoiOutline(p.bbox);
  validate();
  flyTo(p.bbox);
}

const panel = renderPanel(document.getElementById("panel")!, {
  onPreset: (id) => {
    const p = state.presets.find((x) => x.id === id);
    if (p) selectPreset(p);
  },
  onDraw: () => {
    if (cancelDraw) {
      cancelDraw();
      return;
    }
    panel.setDrawing(true);
    const done = () => {
      cancelDraw = null;
      panel.setDrawing(false);
    };
    cancelDraw = startRectangleDraw(
      viewer,
      (b) => {
        done();
        state.bbox = b;
        panel.setPresetSelection(null);
        panel.setBbox(b);
        showAoiOutline(b);
        validate();
      },
      done,
    );
  },
  onFormChange: (v) => {
    state.form = v;
    validate();
  },
  onRun: () => void run(),
  onToggleMask: (on) => {
    if (layers) layers.change.show = on;
  },
  onZoomAoi: () => {
    const b = result?.bounds ?? state.bbox;
    if (b) flyTo(b, 1.5);
  },
  onZoomOrbit: () => {
    const all = Object.values(orbits).flat();
    if (all.length) void viewer.flyTo(all);
  },
  onToggleLive: setLive,
});

fetchPresets()
  .then((presets) => {
    state.presets = presets;
    panel.setPresets(presets);
    if (presets[0]) selectPreset(presets[0]);
  })
  .catch((e: unknown) => panel.setError(e instanceof Error ? e.message : String(e)));
