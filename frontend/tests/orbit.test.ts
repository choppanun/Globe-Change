import { describe, expect, it } from "vitest";
import { positionAt, sampleOrbit } from "../src/orbit";

// Public Vallado SGP4 verification TLE (Vanguard 1, sat 00005).
const VANGUARD: [string, string] = [
  "1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753",
  "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667",
];
const CENTER = new Date("2000-06-27T20:00:00Z");

describe("sampleOrbit", () => {
  it("samples ±50 min at 30 s", () => {
    const s = sampleOrbit(VANGUARD, CENTER);
    expect(s).toHaveLength(201);
    expect(s[0]!.time.getTime()).toBe(CENTER.getTime() - 50 * 60_000);
    expect(s[100]!.time.getTime()).toBe(CENTER.getTime());
    expect(s.every((p) => Number.isFinite(p.lon) && Number.isFinite(p.lat) && p.heightKm > 0)).toBe(true);
    expect(s.every((p) => p.lon >= -180 && p.lon <= 180 && Math.abs(p.lat) <= 34.6)).toBe(true);
  });

  it("positionAt matches the centre sample", () => {
    expect(positionAt(VANGUARD, CENTER)).toEqual(sampleOrbit(VANGUARD, CENTER)[100]);
  });

  it("agrees with the backend's skyfield sub-satellite point", () => {
    // Reference from backend/tests/helpers.subpoint(vanguard(), 2000-06-27T20:00Z).
    const p = positionAt(VANGUARD, CENTER);
    expect(p.lon).toBeCloseTo(REF.lon, 1);
    expect(p.lat).toBeCloseTo(REF.lat, 1);
  });

  it("throws on an unusable TLE", () => {
    expect(() => positionAt(["1 garbage", "2 garbage"], CENTER)).toThrow();
  });
});

const REF = { lon: -54.5586, lat: 4.6965 };
