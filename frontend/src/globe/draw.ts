import {
  CallbackProperty,
  Cartographic,
  Color,
  ColorMaterialProperty,
  type Entity,
  Math as CesiumMath,
  Rectangle,
  ScreenSpaceEventHandler,
  ScreenSpaceEventType,
  type Cartesian2,
  type Viewer,
} from "cesium";
import { bboxFromCorners, validateBbox } from "../bbox";
import type { BBox } from "../types";

function pickLonLat(viewer: Viewer, pos: Cartesian2): [number, number] | null {
  const cart = viewer.camera.pickEllipsoid(pos, viewer.scene.globe.ellipsoid);
  if (!cart) return null;
  const c = Cartographic.fromCartesian(cart);
  return [CesiumMath.toDegrees(c.longitude), CesiumMath.toDegrees(c.latitude)];
}

/** Two clicks set opposite corners; a live preview turns red while the box is invalid.
 *  Camera input is disabled while drawing. Esc cancels. Returns a cancel function. */
export function startRectangleDraw(viewer: Viewer, onDone: (b: BBox) => void, onCancel: () => void = () => {}): () => void {
  const controller = viewer.scene.screenSpaceCameraController;
  controller.enableInputs = false;
  viewer.container.classList.add("drawing");

  let first: [number, number] | null = null;
  let current: BBox | null = null;
  const preview: Entity = viewer.entities.add({
    rectangle: {
      coordinates: new CallbackProperty(() => (current ? Rectangle.fromDegrees(...current) : Rectangle.fromDegrees(0, 0, 0, 0)), false),
      material: new ColorMaterialProperty(
        new CallbackProperty(() => (current && !validateBbox(current) ? Color.YELLOW.withAlpha(0.25) : Color.RED.withAlpha(0.3)), false),
      ),
      outline: false,
      show: new CallbackProperty(() => current !== null, false),
    },
  });

  const handler = new ScreenSpaceEventHandler(viewer.scene.canvas);
  let finished = false;
  const cleanup = () => {
    if (finished) return;
    finished = true;
    handler.destroy();
    viewer.entities.remove(preview);
    controller.enableInputs = true;
    viewer.container.classList.remove("drawing");
    window.removeEventListener("keydown", onKey);
  };
  const onKey = (e: KeyboardEvent) => {
    if (e.key === "Escape") {
      cleanup();
      onCancel();
    }
  };
  window.addEventListener("keydown", onKey);

  handler.setInputAction((e: { position: Cartesian2 }) => {
    const p = pickLonLat(viewer, e.position);
    if (!p) return;
    if (!first) {
      first = p;
      current = bboxFromCorners(p, p);
      return;
    }
    const b = bboxFromCorners(first, p);
    cleanup();
    onDone(b);
  }, ScreenSpaceEventType.LEFT_CLICK);

  handler.setInputAction((e: { endPosition: Cartesian2 }) => {
    if (!first) return;
    const p = pickLonLat(viewer, e.endPosition);
    if (p) current = bboxFromCorners(first, p);
  }, ScreenSpaceEventType.MOUSE_MOVE);

  return () => {
    cleanup();
    onCancel();
  };
}
