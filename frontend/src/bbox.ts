// Client-side mirror of the backend's AOI and date rules, so the Run button can explain
// what's wrong before a request is sent. The server stays authoritative.
import type { BBox } from "./types";

export const MAX_SIDE_KM = 30;
export const EARLIEST_DATE = "2015-07-01";
const EARTH_RADIUS_KM = 6371;
const rad = (d: number) => (d * Math.PI) / 180;

function haversineKm(lon1: number, lat1: number, lon2: number, lat2: number): number {
  const a = Math.sin(rad(lat2 - lat1) / 2) ** 2 + Math.cos(rad(lat1)) * Math.cos(rad(lat2)) * Math.sin(rad(lon2 - lon1) / 2) ** 2;
  return 2 * EARTH_RADIUS_KM * Math.asin(Math.min(1, Math.sqrt(a)));
}

/** [width, height] in km: width along the centre latitude, height along the centre longitude. */
export function sideLengthsKm(b: BBox): [number, number] {
  const [minLon, minLat, maxLon, maxLat] = b;
  const lon = (minLon + maxLon) / 2;
  const lat = (minLat + maxLat) / 2;
  return [haversineKm(minLon, lat, maxLon, lat), haversineKm(lon, minLat, lon, maxLat)];
}

/** null when the box is acceptable, otherwise a message for the user. */
export function validateBbox(b: BBox): string | null {
  const [minLon, minLat, maxLon, maxLat] = b;
  if (!b.every(Number.isFinite)) return "The area has invalid coordinates.";
  if ([minLon, maxLon].some((x) => x < -180 || x > 180)) return "Longitude must be within ±180°.";
  if ([minLat, maxLat].some((y) => y < -90 || y > 90)) return "Latitude must be within ±90°.";
  if (minLon >= maxLon) return "The area can't cross the antimeridian (west edge must be west of east edge).";
  if (minLat >= maxLat) return "The area's south edge must be south of its north edge.";
  const [w, h] = sideLengthsKm(b);
  if (w > MAX_SIDE_KM || h > MAX_SIDE_KM) {
    return `Area is ${w.toFixed(1)} × ${h.toFixed(1)} km; each side must be at most ${MAX_SIDE_KM} km.`;
  }
  return null;
}

export function bboxFromCorners(a: [number, number], b: [number, number]): BBox {
  return [Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.max(a[0], b[0]), Math.max(a[1], b[1])];
}

/** Dates as YYYY-MM-DD (what <input type="date"> gives). null when acceptable. */
export function validateDates(before: string, after: string, today: Date = new Date()): string | null {
  if (!before || !after) return "Pick both dates.";
  const max = today.toISOString().slice(0, 10);
  if (before < EARLIEST_DATE || after < EARLIEST_DATE) return `Dates must be on or after ${EARLIEST_DATE} (Sentinel-2 L2A).`;
  if (before > max || after > max) return "Dates can't be in the future.";
  if (before >= after) return "'Before' must be earlier than 'after'.";
  return null;
}
