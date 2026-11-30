import { Color, JulianDate, type Entity } from "cesium";
import { analyze, fetchPresets } from "./api";
import { bboxRectangle, showResult, type ResultLayers } from "./globe/layers";
import { showOrbit } from "./globe/orbitLayer";
import { createViewer } from "./globe/viewer";
import { positionAt, sampleOrbit } from "./orbit";
import "./styles.css";
import type { AnalyzeResponse, Preset, Side } from "./types";
import { renderPanel } from "./ui/panel";

const ORBIT_COLORS: Record<Side, Color> = { before: Color.CYAN, after: Color.ORANGE };

const viewer = createViewer(document.getElementById("globe")!);
// Dev-only handle for poking at the scene from the browser console.
if (import.meta.env.DEV) (window as unknown as { viewer: typeof viewer }).viewer = viewer;

let preset: Preset | null = null;
let result: AnalyzeResponse | null = null;
let layers: ResultLayers | null = null;
let orbitEntities: Entity[] = [];
let side: Side = "before";

function applySide(s: Side): void {
  side = s;
  if (layers) {
    layers.before.show = s === "before";
    layers.after.show = s === "after";
  }
  panel.setInfo(result?.[s] ?? null, s, result?.change.area_km2);
}

function drawOrbits(res: AnalyzeResponse): void {
  for (const e of orbitEntities) viewer.entities.remove(e);
  orbitEntities = [];
  for (const s of ["before", "after"] as const) {
    const orbit = res[s].orbit;
    if (!orbit) continue;
    const at = new Date(orbit.overpass_time);
    const label = `${res[s].platform} · ${s} · ${orbit.overpass_time.slice(0, 16).replace("T", " ")} UTC`;
    orbitEntities.push(...showOrbit(viewer, sampleOrbit(orbit.tle, at), positionAt(orbit.tle, at), ORBIT_COLORS[s], label));
  }
}

async function run(): Promise<void> {
  if (!preset) return;
  panel.setError(null);
  panel.setBusy(true);
  try {
    const res = await analyze({ bbox: preset.bbox, before: preset.before, after: preset.after, detector: preset.detector });
    layers?.remove();
    result = res;
    layers = await showResult(viewer, res);
    drawOrbits(res);
    panel.setResultControlsEnabled(true);
    applySide(side);
    viewer.camera.flyTo({ destination: bboxRectangle(res.bounds) });
  } catch (e) {
    panel.setError(e instanceof Error ? e.message : String(e));
  } finally {
    panel.setBusy(false);
  }
}

const panel = renderPanel(document.getElementById("panel")!, {
  onRun: () => void run(),
  onToggleSide: applySide,
  onToggleMask: (on) => {
    if (layers) layers.change.show = on;
  },
  onZoomAoi: () => {
    const b = result?.bounds ?? preset?.bbox;
    if (b) viewer.camera.flyTo({ destination: bboxRectangle(b) });
  },
  onZoomOrbit: () => {
    if (orbitEntities.length) void viewer.flyTo(orbitEntities);
  },
});

viewer.clock.currentTime = JulianDate.now();

fetchPresets()
  .then((presets) => {
    preset = presets[0] ?? null;
    if (!preset) return;
    panel.setPreset(preset);
    viewer.camera.flyTo({ destination: bboxRectangle(preset.bbox), duration: 2 });
  })
  .catch((e: unknown) => panel.setError(e instanceof Error ? e.message : String(e)));
