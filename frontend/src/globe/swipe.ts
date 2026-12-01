import { Cartesian3, SceneTransforms, SplitDirection, type Viewer } from "cesium";
import type { BBox, Side } from "../types";
import type { ResultLayers } from "./layers";

/** Split-screen swipe: before on the left, after on the right, with a draggable divider.
 *  `onSideChange` reports which image is visible at the AOI centre. Returns a disposer. */
export function enableSwipe(viewer: Viewer, layers: ResultLayers, aoi: BBox, onSideChange: (side: Side) => void): () => void {
  const scene = viewer.scene;
  layers.before.show = true;
  layers.after.show = true;
  layers.before.splitDirection = SplitDirection.LEFT;
  layers.after.splitDirection = SplitDirection.RIGHT;
  scene.splitPosition = 0.5;

  const slider = document.createElement("div");
  slider.className = "swipe-slider";
  slider.setAttribute("role", "slider");
  slider.setAttribute("aria-label", "Before/after divider");
  slider.innerHTML = '<span class="swipe-tag left">Before</span><span class="swipe-tag right">After</span>';
  viewer.container.appendChild(slider);

  const centre = Cartesian3.fromDegrees((aoi[0] + aoi[2]) / 2, (aoi[1] + aoi[3]) / 2);
  let lastSide: Side | null = null;
  const report = () => {
    const px = SceneTransforms.worldToWindowCoordinates(scene, centre);
    if (!px) return;
    const side: Side = px.x < scene.splitPosition * scene.canvas.clientWidth ? "before" : "after";
    if (side !== lastSide) {
      lastSide = side;
      onSideChange(side);
    }
  };

  const place = () => {
    slider.style.left = `${scene.splitPosition * 100}%`;
  };
  place();

  let dragging = false;
  const onDown = (e: PointerEvent) => {
    dragging = true;
    slider.setPointerCapture(e.pointerId);
  };
  const onMove = (e: PointerEvent) => {
    if (!dragging) return;
    const rect = viewer.container.getBoundingClientRect();
    scene.splitPosition = Math.min(0.98, Math.max(0.02, (e.clientX - rect.left) / rect.width));
    place();
    report();
    scene.requestRender();
  };
  const onUp = () => {
    dragging = false;
  };
  slider.addEventListener("pointerdown", onDown);
  slider.addEventListener("pointermove", onMove);
  slider.addEventListener("pointerup", onUp);
  slider.addEventListener("pointercancel", onUp);
  const removeCamera = viewer.camera.changed.addEventListener(report);
  viewer.camera.percentageChanged = 0.01;
  report();

  return () => {
    removeCamera();
    slider.remove();
    layers.before.splitDirection = SplitDirection.NONE;
    layers.after.splitDirection = SplitDirection.NONE;
  };
}
