import {
  ArcType,
  ColorMaterialProperty,
  ConstantProperty,
  Cartesian2,
  Cartesian3,
  Color,
  type Entity,
  HorizontalOrigin,
  LabelStyle,
  VerticalOrigin,
  type Viewer,
} from "cesium";
import type { OrbitSample } from "../orbit";

const toCartesian = (p: OrbitSample) => Cartesian3.fromDegrees(p.lon, p.lat, p.heightKm * 1000);

/** Orbit track, the satellite at the overpass instant, and a nadir line to the ground.
 *  `labelOffsetY` (px) keeps labels apart when two acquisitions share a ground track,
 *  which is common: S2A, S2B and S2C fly the same tracks. */
export function showOrbit(
  viewer: Viewer,
  samples: OrbitSample[],
  at: OrbitSample,
  color: Color,
  label: string,
  labelOffsetY = 0,
): Entity[] {
  const track = viewer.entities.add({
    polyline: {
      positions: samples.map(toCartesian),
      width: 2,
      arcType: ArcType.NONE,
      material: color.withAlpha(0.85),
    },
  });
  const sat = viewer.entities.add({
    position: toCartesian(at),
    point: { pixelSize: 10, color, outlineColor: Color.WHITE, outlineWidth: 2 },
    label: {
      text: label,
      font: "13px system-ui, sans-serif",
      fillColor: Color.WHITE,
      outlineColor: Color.BLACK,
      outlineWidth: 3,
      style: LabelStyle.FILL_AND_OUTLINE,
      horizontalOrigin: HorizontalOrigin.LEFT,
      verticalOrigin: VerticalOrigin.CENTER,
      pixelOffset: new Cartesian2(12, labelOffsetY),
    },
  });
  const nadir = viewer.entities.add({
    polyline: {
      positions: [toCartesian(at), Cartesian3.fromDegrees(at.lon, at.lat, 0)],
      width: 1,
      arcType: ArcType.NONE,
      material: color.withAlpha(0.5),
    },
  });
  return [track, sat, nadir];
}

/** Highlight one date's orbit: full opacity for the active side, faded for the other. */
export function setOrbitOpacity(entities: Entity[], color: Color, alpha: number): void {
  const [track, sat, nadir] = entities;
  if (track?.polyline) track.polyline.material = new ColorMaterialProperty(color.withAlpha(0.85 * alpha));
  if (nadir?.polyline) nadir.polyline.material = new ColorMaterialProperty(color.withAlpha(0.5 * alpha));
  if (sat?.point) sat.point.color = new ConstantProperty(color.withAlpha(alpha));
  if (sat?.label) sat.label.fillColor = new ConstantProperty(Color.WHITE.withAlpha(Math.max(alpha, 0.4)));
}
