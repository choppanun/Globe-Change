import { describe, expect, it } from "vitest";
import { detectorLabel, legendDetector, maskLegend } from "../src/labels";

describe("maskLegend", () => {
  it("ndvi", () => expect(maskLegend("ndvi")).toEqual({ decrease: "Vegetation loss", increase: "Vegetation gain" }));
  it("mndwi", () => expect(maskLegend("mndwi")).toEqual({ decrease: "Water → land", increase: "Land → water" }));
  it("nbr", () => expect(maskLegend("nbr")).toEqual({ decrease: "Burned", increase: null }));
  it("urban", () => expect(maskLegend("urban")).toEqual({ decrease: "Urban change", increase: null }));
});

describe("detectorLabel", () => {
  it("names each detector for the select box", () => {
    expect(detectorLabel("ndvi")).toMatch(/NDVI/);
    expect(detectorLabel("mndwi")).toMatch(/MNDWI/);
    expect(detectorLabel("nbr")).toMatch(/NBR/);
    expect(detectorLabel("urban")).toBe("Learned: urban change (U-Net)");
  });
});

describe("legendDetector", () => {
  it("follows the selected detector before any result", () => {
    expect(legendDetector(null, "urban")).toBe("urban");
    expect(legendDetector(null, "nbr")).toBe("nbr");
  });
  it("describes the mask on screen once there is a result, whatever is selected", () => {
    expect(legendDetector("ndvi", "urban")).toBe("ndvi");
  });
});
