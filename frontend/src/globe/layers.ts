import { ImageryLayer, Rectangle, SingleTileImageryProvider, type Viewer } from "cesium";
import type { AnalyzeResponse, BBox } from "../types";

export interface ResultLayers {
  before: ImageryLayer;
  after: ImageryLayer;
  change: ImageryLayer;
  remove(): void;
}

export function bboxRectangle(b: BBox): Rectangle {
  return Rectangle.fromDegrees(b[0], b[1], b[2], b[3]);
}

async function addImage(viewer: Viewer, url: string, rectangle: Rectangle): Promise<ImageryLayer> {
  const provider = await SingleTileImageryProvider.fromUrl(url, { rectangle });
  return viewer.imageryLayers.addImageryProvider(provider);
}

/** Before, after and change mask as three image layers on the result's lon/lat bounds. */
export async function showResult(viewer: Viewer, res: AnalyzeResponse): Promise<ResultLayers> {
  const rect = bboxRectangle(res.bounds);
  const [before, after, change] = await Promise.all([
    addImage(viewer, res.before.image_url, rect),
    addImage(viewer, res.after.image_url, rect),
    addImage(viewer, res.change.image_url, rect),
  ]);
  // Draw order: before, after, then the mask on top.
  viewer.imageryLayers.raiseToTop(before);
  viewer.imageryLayers.raiseToTop(after);
  viewer.imageryLayers.raiseToTop(change);
  return {
    before,
    after,
    change,
    remove() {
      for (const layer of [before, after, change]) viewer.imageryLayers.remove(layer, true);
    },
  };
}
