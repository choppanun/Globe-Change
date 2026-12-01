// Pure helpers for the live constellation view (no Cesium, so they're unit-tested).
import { sampleOrbit, type OrbitSample } from "./orbit";

export const LIVE_MAX_AGE_MS = 2 * 60 * 60 * 1000;

/** Ground track from `now` to `now + aheadMin`, every `stepS` seconds. */
export function upcomingTrack(tle: [string, string], now: Date, aheadMin = 100, stepS = 30): OrbitSample[] {
  const half = aheadMin / 2;
  return sampleOrbit(tle, new Date(now.getTime() + half * 60_000), half, stepS);
}

export function dataAge(fetchedAt: string, stale: boolean, now: Date): string {
  const min = Math.max(0, Math.floor((now.getTime() - new Date(fetchedAt).getTime()) / 60_000));
  const age = min < 60 ? `${min} min` : `${Math.floor(min / 60)} h ${min % 60} min`;
  return `elements ${age} old${stale ? " · stale (CelesTrak unreachable)" : ""}`;
}

export function needsRefresh(fetchedAt: string, now: Date, maxAgeMs = LIVE_MAX_AGE_MS): boolean {
  return now.getTime() - new Date(fetchedAt).getTime() >= maxAgeMs;
}
