import type { Preset, SceneInfo, Side } from "../types";

export interface PanelHandlers {
  onRun(): void;
  onToggleSide(side: Side): void;
  onToggleMask(on: boolean): void;
  onZoomAoi(): void;
  onZoomOrbit(): void;
}

export interface Panel {
  setPreset(p: Preset): void;
  setInfo(scene: SceneInfo | null, side: Side, area?: { decrease: number; increase: number }): void;
  setBusy(b: boolean): void;
  setError(msg: string | null): void;
  setResultControlsEnabled(on: boolean): void;
}

const fmtUtc = (iso: string) => iso.replace("T", " ").replace(/\.\d+/, "").replace("Z", " UTC");

function el<K extends keyof HTMLElementTagNameMap>(tag: K, attrs: Record<string, string> = {}, text = ""): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text) e.textContent = text;
  return e;
}

export function renderPanel(root: HTMLElement, h: PanelHandlers): Panel {
  root.innerHTML = "";
  root.append(el("h1", {}, "Globe-Change"));

  const presetBox = el("section", { class: "preset" });
  const presetName = el("h2");
  const presetDesc = el("p", { class: "muted" });
  const presetMeta = el("p", { class: "meta" });
  presetBox.append(presetName, presetDesc, presetMeta);

  const run = el("button", { class: "primary", type: "button" }, "Run analysis");
  run.addEventListener("click", () => h.onRun());
  const spinner = el("div", { class: "spinner", hidden: "" }, "Analysing… the first run can take a minute.");
  const error = el("div", { class: "error", role: "alert", hidden: "" });

  const controls = el("fieldset", { class: "controls", disabled: "" });
  controls.append(el("legend", {}, "View"));
  const sides: Side[] = ["before", "after"];
  for (const side of sides) {
    const label = el("label");
    const input = el("input", { type: "radio", name: "side", value: side });
    if (side === "before") input.checked = true;
    input.addEventListener("change", () => input.checked && h.onToggleSide(side));
    label.append(input, ` ${side[0]!.toUpperCase()}${side.slice(1)}`);
    controls.append(label);
  }
  const maskLabel = el("label", { class: "mask-toggle" });
  const mask = el("input", { type: "checkbox" });
  mask.checked = true;
  mask.addEventListener("change", () => h.onToggleMask(mask.checked));
  maskLabel.append(mask, " Change mask");
  const legend = el("div", { class: "legend" });
  legend.innerHTML =
    '<span><i class="swatch decrease"></i>Vegetation loss</span><span><i class="swatch increase"></i>Vegetation gain</span>';
  const zoom = el("div", { class: "zoom" });
  const zoomAoi = el("button", { type: "button" }, "Zoom to AOI");
  zoomAoi.addEventListener("click", () => h.onZoomAoi());
  const zoomOrbit = el("button", { type: "button" }, "Show orbits");
  zoomOrbit.addEventListener("click", () => h.onZoomOrbit());
  zoom.append(zoomAoi, zoomOrbit);
  controls.append(maskLabel, legend, zoom);

  const info = el("section", { class: "info" });

  root.append(presetBox, run, spinner, error, controls, info);

  return {
    setPreset(p) {
      presetName.textContent = p.name;
      presetDesc.textContent = p.description;
      presetMeta.textContent = `${p.before} → ${p.after} · ${p.detector.toUpperCase()}`;
    },
    setInfo(scene, side, area) {
      info.innerHTML = "";
      if (!scene) return;
      const dl = el("dl");
      const row = (k: string, v: string) => dl.append(el("dt", {}, k), el("dd", {}, v));
      info.append(el("h3", {}, side === "before" ? "Before" : "After"));
      row("Acquired", fmtUtc(scene.datetime));
      row("Satellite", scene.platform);
      row("Cloud / no data in AOI", `${(scene.invalid_fraction * 100).toFixed(1)} %`);
      if (scene.orbit) {
        row("NORAD ID", String(scene.orbit.norad_id));
        row("Overpass", fmtUtc(scene.orbit.overpass_time));
        row("Ground-track miss", `${scene.orbit.miss_distance_km.toFixed(1)} km`);
        row("Elements epoch", fmtUtc(scene.orbit.epoch));
      } else {
        row("Orbit", `unavailable: ${scene.orbit_unavailable_reason ?? "unknown reason"}`);
      }
      info.append(dl);
      if (area) {
        info.append(
          el("p", { class: "area" }, `Changed area: ${area.decrease.toFixed(2)} km² loss · ${area.increase.toFixed(2)} km² gain`),
        );
      }
    },
    setBusy(b) {
      run.disabled = b;
      spinner.hidden = !b;
    },
    setError(msg) {
      error.hidden = msg === null;
      error.textContent = msg ?? "";
    },
    setResultControlsEnabled(on) {
      controls.disabled = !on;
    },
  };
}
