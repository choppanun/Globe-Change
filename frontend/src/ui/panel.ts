import { DETECTORS, detectorLabel, legendDetector, maskLegend } from "../labels";
import { EARLIEST_DATE, sideLengthsKm } from "../bbox";
import type { AnalyzeResponse, BBox, Detector, Preset, SceneInfo, Side } from "../types";

export interface FormValues {
  before: string;
  after: string;
  detector: Detector;
}

export interface PanelHandlers {
  onPreset(id: string): void;
  onDraw(): void;
  onFormChange(values: FormValues): void;
  onRun(): void;
  onToggleMask(on: boolean): void;
  onZoomAoi(): void;
  onZoomOrbit(): void;
  onToggleLive(on: boolean): void;
}

export interface Panel {
  setPresets(presets: Preset[]): void;
  /** Reflect a chosen preset (or a custom area: preset null) in the form. */
  setPresetSelection(p: Preset | null): void;
  setForm(v: FormValues): void;
  setBbox(b: BBox | null): void;
  setValidation(msg: string | null): void;
  setDrawing(on: boolean): void;
  setBusy(b: boolean): void;
  setError(msg: string | null): void;
  setResult(res: AnalyzeResponse | null): void;
  setActiveSide(side: Side): void;
  setLiveStatus(text: string | null): void;
}

const CUSTOM = "__custom";
const fmtUtc = (iso: string) => iso.replace("T", " ").replace(/\.\d+/, "").replace("Z", " UTC");
const today = () => new Date().toISOString().slice(0, 10);

function el<K extends keyof HTMLElementTagNameMap>(tag: K, attrs: Record<string, string> = {}, text = ""): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text) e.textContent = text;
  return e;
}

function field(label: string, input: HTMLElement): HTMLLabelElement {
  const l = el("label", { class: "field" });
  l.append(el("span", {}, label), input);
  return l;
}

export function renderPanel(root: HTMLElement, h: PanelHandlers): Panel {
  root.innerHTML = "";
  root.append(el("h1", {}, "Globe-Change"));

  // --- Area of interest -------------------------------------------------------------
  const presetSelect = el("select", { "aria-label": "Preset" });
  presetSelect.addEventListener("change", () => {
    if (presetSelect.value !== CUSTOM) h.onPreset(presetSelect.value);
  });
  const presetDesc = el("p", { class: "muted small" });
  const drawBtn = el("button", { type: "button" }, "Draw area");
  drawBtn.addEventListener("click", () => h.onDraw());
  const bboxText = el("p", { class: "meta small" });
  const aoi = el("section", { class: "group" });
  aoi.append(field("Preset", presetSelect), presetDesc, drawBtn, bboxText);

  // --- Dates and detector -----------------------------------------------------------
  const before = el("input", { type: "date", min: EARLIEST_DATE, max: today(), required: "" });
  const after = el("input", { type: "date", min: EARLIEST_DATE, max: today(), required: "" });
  const detector = el("select", { "aria-label": "Detector" });
  for (const d of DETECTORS) detector.append(el("option", { value: d }, detectorLabel(d)));
  const values = (): FormValues => ({ before: before.value, after: after.value, detector: detector.value as Detector });
  for (const input of [before, after, detector]) input.addEventListener("change", () => h.onFormChange(values()));
  detector.addEventListener("change", () => syncLegend());
  const form = el("section", { class: "group" });
  const dates = el("div", { class: "row" });
  dates.append(field("Before", before), field("After", after));
  form.append(dates, field("Detector", detector));

  const validation = el("p", { class: "validation", role: "status", hidden: "" });
  const run = el("button", { class: "primary", type: "button" }, "Run analysis");
  run.addEventListener("click", () => h.onRun());
  const spinner = el("div", { class: "spinner", hidden: "" }, "Analysing… the first run can take a minute.");
  const error = el("div", { class: "error", role: "alert", hidden: "" });

  // --- Result controls --------------------------------------------------------------
  const controls = el("fieldset", { class: "controls", disabled: "" });
  controls.append(el("legend", {}, "Result"));
  controls.append(el("p", { class: "muted small" }, "Drag the divider on the globe: before on the left, after on the right."));
  const maskLabel = el("label");
  const mask = el("input", { type: "checkbox" });
  mask.checked = true;
  mask.addEventListener("change", () => h.onToggleMask(mask.checked));
  maskLabel.append(mask, " Change mask");
  const legend = el("div", { class: "legend" });
  const zoom = el("div", { class: "row" });
  const zoomAoi = el("button", { type: "button" }, "Zoom to area");
  zoomAoi.addEventListener("click", () => h.onZoomAoi());
  const zoomOrbit = el("button", { type: "button" }, "Show orbits");
  zoomOrbit.addEventListener("click", () => h.onZoomOrbit());
  zoom.append(zoomAoi, zoomOrbit);
  controls.append(maskLabel, legend, zoom);

  const info = el("section", { class: "info" });

  // --- Live constellation -------------------------------------------------------------
  const live = el("section", { class: "group live" });
  const liveLabel = el("label");
  const liveToggle = el("input", { type: "checkbox" });
  liveToggle.addEventListener("change", () => h.onToggleLive(liveToggle.checked));
  liveLabel.append(liveToggle, " Live satellites (where Sentinel-2 is now)");
  const liveStatus = el("p", { class: "muted small", hidden: "" });
  live.append(liveLabel, liveStatus);

  root.append(aoi, form, validation, run, spinner, error, controls, info, live);

  let result: AnalyzeResponse | null = null;
  let side: Side = "before";
  let busy = false;
  let invalid = false;
  const syncRun = () => {
    run.disabled = busy || invalid;
  };

  const renderLegend = (d: Detector) => {
    const l = maskLegend(d);
    legend.innerHTML = "";
    const item = (cls: string, text: string) => {
      const s = el("span");
      s.append(el("i", { class: `swatch ${cls}` }), text);
      legend.append(s);
    };
    item("decrease", l.decrease);
    if (l.increase) item("increase", l.increase);
  };

  const renderInfo = () => {
    info.innerHTML = "";
    if (!result) return;
    const scene: SceneInfo = result[side];
    const dl = el("dl");
    const row = (k: string, v: string) => dl.append(el("dt", {}, k), el("dd", {}, v));
    info.append(el("h3", { class: `side ${side}` }, side === "before" ? "Before (left)" : "After (right)"));
    row("Acquired", fmtUtc(scene.datetime));
    row("Satellite", scene.platform);
    row("Cloud / no data", `${(scene.invalid_fraction * 100).toFixed(1)} % of area`);
    if (scene.orbit) {
      row("NORAD ID", String(scene.orbit.norad_id));
      row("Overpass", fmtUtc(scene.orbit.overpass_time));
      row("Ground-track miss", `${scene.orbit.miss_distance_km.toFixed(1)} km from area centre`);
      row("Elements epoch", fmtUtc(scene.orbit.epoch));
    } else {
      row("Orbit", `unavailable: ${scene.orbit_unavailable_reason ?? "unknown reason"}`);
    }
    info.append(dl);
    const l = maskLegend(result.change.detector);
    const a = result.change.area_km2;
    const parts = [`${l.decrease}: ${a.decrease.toFixed(2)} km²`];
    if (l.increase) parts.push(`${l.increase}: ${a.increase.toFixed(2)} km²`);
    info.append(el("p", { class: "area" }, parts.join(" · ")));
  };

  const syncLegend = () => renderLegend(legendDetector(result?.change.detector ?? null, detector.value as Detector));
  syncLegend();

  return {
    setPresets(presets) {
      presetSelect.innerHTML = "";
      for (const p of presets) presetSelect.append(el("option", { value: p.id }, p.name));
      presetSelect.append(el("option", { value: CUSTOM }, "Custom area (drawn)"));
    },
    setPresetSelection(p) {
      presetSelect.value = p ? p.id : CUSTOM;
      presetDesc.textContent = p ? p.description : "Your own area. Each side may be at most 30 km.";
    },
    setForm(v) {
      before.value = v.before;
      after.value = v.after;
      detector.value = v.detector;
      syncLegend();
    },
    setBbox(b) {
      if (!b) {
        bboxText.textContent = "";
        return;
      }
      const [w, hgt] = sideLengthsKm(b);
      bboxText.textContent = `${b.map((x) => x.toFixed(3)).join(", ")} · ${w.toFixed(1)} × ${hgt.toFixed(1)} km`;
    },
    setValidation(msg) {
      invalid = msg !== null;
      validation.hidden = !invalid;
      validation.textContent = msg ?? "";
      syncRun();
    },
    setDrawing(on) {
      drawBtn.textContent = on ? "Click two corners… (Esc to cancel)" : "Draw area";
      drawBtn.classList.toggle("active", on);
    },
    setBusy(b) {
      busy = b;
      spinner.hidden = !b;
      syncRun();
    },
    setError(msg) {
      error.hidden = msg === null;
      error.textContent = msg ?? "";
    },
    setResult(res) {
      result = res;
      controls.disabled = res === null;
      syncLegend();
      renderInfo();
    },
    setActiveSide(s) {
      side = s;
      renderInfo();
    },
    setLiveStatus(text) {
      liveStatus.hidden = text === null;
      liveStatus.textContent = text ?? "";
    },
  };
}
