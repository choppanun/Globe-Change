import {
  ArcType,
  CallbackPositionProperty,
  Cartesian2,
  Cartesian3,
  ClockStep,
  Color,
  ConstantProperty,
  type Entity,
  HorizontalOrigin,
  JulianDate,
  LabelStyle,
  VerticalOrigin,
  type Viewer,
} from "cesium";
import { upcomingTrack } from "../live";
import { positionAt } from "../orbit";
import type { LiveTles } from "../types";

// Deliberately unlike the cyan/orange acquisition orbits: these are *today's* positions.
const LIVE_COLOR = Color.fromCssColorString("#e5e7eb");
const TRACK_REFRESH_MS = 60_000;

const toCartesian = (lon: number, lat: number, hKm: number) => Cartesian3.fromDegrees(lon, lat, hKm * 1000);

/** Shows each satellite at its current position, moving in real time, with its next
 *  ~100 min of track. Returns a stop function that removes everything it added and
 *  restores the clock. */
export function startLive(viewer: Viewer, data: LiveTles): () => void {
  const clock = viewer.clock;
  const saved = { shouldAnimate: clock.shouldAnimate, clockStep: clock.clockStep, multiplier: clock.multiplier };
  clock.currentTime = JulianDate.now();
  clock.clockStep = ClockStep.SYSTEM_CLOCK;
  clock.multiplier = 1;
  clock.shouldAnimate = true;

  const entities: Entity[] = [];
  const tracks: { entity: Entity; tle: [string, string] }[] = [];

  for (const sat of data.satellites) {
    const tle = sat.tle;
    entities.push(
      viewer.entities.add({
        position: new CallbackPositionProperty((time, result) => {
          const p = positionAt(tle, JulianDate.toDate(time ?? clock.currentTime));
          return Cartesian3.fromDegrees(p.lon, p.lat, p.heightKm * 1000, undefined, result);
        }, false),
        point: { pixelSize: 7, color: LIVE_COLOR, outlineColor: Color.BLACK, outlineWidth: 1 },
        label: {
          text: `${sat.platform} · live`,
          font: "12px system-ui, sans-serif",
          fillColor: LIVE_COLOR,
          outlineColor: Color.BLACK,
          outlineWidth: 3,
          style: LabelStyle.FILL_AND_OUTLINE,
          horizontalOrigin: HorizontalOrigin.LEFT,
          verticalOrigin: VerticalOrigin.CENTER,
          pixelOffset: new Cartesian2(10, 0),
        },
      }),
    );
    const track = viewer.entities.add({
      polyline: { positions: [], width: 1.5, arcType: ArcType.NONE, material: LIVE_COLOR.withAlpha(0.45) },
    });
    entities.push(track);
    tracks.push({ entity: track, tle });
  }

  const refreshTracks = () => {
    const now = new Date();
    for (const { entity, tle } of tracks) {
      entity.polyline!.positions = new ConstantProperty(upcomingTrack(tle, now).map((s) => toCartesian(s.lon, s.lat, s.heightKm)));
    }
  };
  refreshTracks();
  const timer = window.setInterval(refreshTracks, TRACK_REFRESH_MS);

  return () => {
    window.clearInterval(timer);
    for (const e of entities) viewer.entities.remove(e);
    Object.assign(clock, saved);
  };
}
