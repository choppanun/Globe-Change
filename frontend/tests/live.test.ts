import { describe, expect, it } from "vitest";
import { dataAge, needsRefresh, upcomingTrack } from "../src/live";

const VANGUARD: [string, string] = [
  "1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753",
  "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667",
];
const NOW = new Date("2000-06-27T20:00:00Z");

describe("upcomingTrack", () => {
  it("covers the next 100 min at 30 s, starting now", () => {
    const t = upcomingTrack(VANGUARD, NOW);
    expect(t).toHaveLength(201);
    expect(t[0]!.time.getTime()).toBe(NOW.getTime());
    expect(t[200]!.time.getTime()).toBe(NOW.getTime() + 100 * 60_000);
  });
});

describe("dataAge", () => {
  it("minutes when fresh", () => {
    expect(dataAge("2026-12-01T10:00:00Z", false, new Date("2026-12-01T10:37:00Z"))).toBe("elements 37 min old");
  });
  it("hours and stale flag", () => {
    const s = dataAge("2026-12-01T10:00:00Z", true, new Date("2026-12-01T13:05:00Z"));
    expect(s).toContain("3 h 5 min");
    expect(s).toContain("stale");
  });
});

describe("needsRefresh", () => {
  const f = "2026-12-01T10:00:00Z";
  it("false just under 2 h", () => expect(needsRefresh(f, new Date("2026-12-01T11:59:00Z"))).toBe(false));
  it("true at 2 h", () => expect(needsRefresh(f, new Date("2026-12-01T12:00:00Z"))).toBe(true));
});
