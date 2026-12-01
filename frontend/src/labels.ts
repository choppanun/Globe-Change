import type { Detector } from "./types";

export const DETECTORS: Detector[] = ["ndvi", "mndwi", "nbr", "urban"];

export function maskLegend(d: Detector): { decrease: string; increase: string | null } {
  switch (d) {
    case "ndvi":
      return { decrease: "Vegetation loss", increase: "Vegetation gain" };
    case "mndwi":
      return { decrease: "Water → land", increase: "Land → water" };
    case "nbr":
      return { decrease: "Burned", increase: null };
    case "urban":
      return { decrease: "Urban change", increase: null };
  }
}

export function detectorLabel(d: Detector): string {
  switch (d) {
    case "ndvi":
      return "NDVI: vegetation change";
    case "mndwi":
      return "MNDWI: water change";
    case "nbr":
      return "NBR: burn scars";
    case "urban":
      return "Learned: urban change (U-Net)";
  }
}
