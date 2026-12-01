import { describe, expect, it } from "vitest";
import { bboxFromCorners, MAX_SIDE_KM, sideLengthsKm, validateBbox, validateDates } from "../src/bbox";

describe("sideLengthsKm", () => {
  it("equator 0.2° box ≈ 22 km", () => {
    const [w, h] = sideLengthsKm([0, 0, 0.2, 0.2]);
    expect(w).toBeCloseTo(22.2, 0);
    expect(h).toBeCloseTo(22.2, 0);
  });

  it("width shrinks with latitude like the backend (~13.7 km at 52°N)", () => {
    expect(sideLengthsKm([5.0, 52.0, 5.2, 52.2])[0]).toBeCloseTo(13.7, 0);
  });
});

describe("validateBbox", () => {
  it("accepts every 30 km-ish preset-sized box", () => {
    expect(validateBbox([-66.0, -9.365, -65.755, -9.12])).toBeNull();
    expect(MAX_SIDE_KM).toBe(30);
  });
  it("rejects > 30 km", () => expect(validateBbox([0, 0, 0.5, 0.1])).toMatch(/30 km/));
  it("rejects antimeridian / inverted / degenerate / out of range", () => {
    expect(validateBbox([179.9, 0, -179.9, 0.1])).not.toBeNull();
    expect(validateBbox([1, 0, 0, 1])).not.toBeNull();
    expect(validateBbox([0, 1, 1, 0])).not.toBeNull();
    expect(validateBbox([0, 0, 0, 0.1])).not.toBeNull();
    expect(validateBbox([0, 90.5, 0.1, 90.6])).not.toBeNull();
    expect(validateBbox([Number.NaN, 0, 0.1, 0.1])).not.toBeNull();
  });
});

describe("bboxFromCorners", () => {
  it("sorts", () => expect(bboxFromCorners([1, 2], [0, 1])).toEqual([0, 1, 1, 2]));
});

describe("validateDates", () => {
  const today = new Date("2026-12-01T12:00:00Z");
  it("accepts an ordered pair in range", () => expect(validateDates("2017-07-25", "2023-07-25", today)).toBeNull());
  it("rejects before >= after", () => {
    expect(validateDates("2023-07-25", "2023-07-25", today)).toMatch(/earlier/);
    expect(validateDates("2023-07-26", "2023-07-25", today)).toMatch(/earlier/);
  });
  it("rejects dates before Sentinel-2 L2A or in the future", () => {
    expect(validateDates("2015-06-30", "2020-01-01", today)).toMatch(/2015-07-01/);
    expect(validateDates("2020-01-01", "2026-12-02", today)).toMatch(/future/);
  });
  it("rejects missing dates", () => expect(validateDates("", "2020-01-01", today)).not.toBeNull());
});
