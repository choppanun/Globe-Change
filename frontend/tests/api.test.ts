import { afterEach, describe, expect, it, vi } from "vitest";
import { analyze, ApiError, fetchLiveTles, fetchPresets } from "../src/api";
import type { AnalyzeRequest, AnalyzeResponse } from "../src/types";

const REQ: AnalyzeRequest = {
  bbox: [-63.2, -10, -62.95, -9.75],
  before: "2017-07-15",
  after: "2023-07-15",
  detector: "ndvi",
};

const scene = {
  image_url: "/results/abc/before.png",
  datetime: "2017-07-15T14:05:00Z",
  platform: "Sentinel-2B",
  invalid_fraction: 0.01,
  item_ids: ["x"],
  orbit: null,
  orbit_unavailable_reason: "Space-Track credentials not configured",
};

const RESPONSE: AnalyzeResponse = {
  id: "abc",
  bounds: [-63.2, -10, -62.95, -9.75],
  before: scene,
  after: { ...scene, image_url: "/results/abc/after.png" },
  change: { image_url: "/results/abc/change.png", detector: "ndvi", area_km2: { decrease: 1, increase: 0 } },
};

function stubFetch(status: number, body: unknown) {
  const fn = vi.fn(async (_url: string, _init?: RequestInit) => new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } }));
  vi.stubGlobal("fetch", fn);
  return fn;
}

afterEach(() => vi.unstubAllGlobals());

describe("analyze", () => {
  it("returns parsed response on 200", async () => {
    const fetchMock = stubFetch(200, RESPONSE);
    const res = await analyze(REQ);
    expect(res.change.detector).toBe("ndvi");
    const [url, init] = fetchMock.mock.calls[0]!;
    expect(url).toBe("/api/analyze");
    expect(init?.method).toBe("POST");
    expect(JSON.parse(init?.body as string)).toEqual(REQ);
  });

  it("throws ApiError with detail string on 422", async () => {
    stubFetch(422, { detail: "No scene ≤20% cloudy within ±15 days of 2017-07-15; best was 2017-07-20 at 35%" });
    await expect(analyze(REQ)).rejects.toThrow(/best was 2017-07-20/);
    await expect(analyze(REQ)).rejects.toBeInstanceOf(ApiError);
  });

  it("joins pydantic validation errors", async () => {
    stubFetch(422, { detail: [{ msg: "a" }, { msg: "b" }] });
    await expect(analyze(REQ)).rejects.toThrow("a; b");
  });

  it("reports status when the body is not JSON", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response("Internal Server Error", { status: 500 })));
    const err = await analyze(REQ).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect((err as ApiError).status).toBe(500);
    expect((err as ApiError).message).toMatch(/500/);
  });

  it("wraps network failures in ApiError", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => { throw new TypeError("Failed to fetch"); }));
    await expect(analyze(REQ)).rejects.toThrow(/backend/i);
  });
});

describe("fetchPresets", () => {
  it("GETs /api/presets", async () => {
    const fetchMock = stubFetch(200, [{ id: "rondonia" }]);
    const presets = await fetchPresets();
    expect(presets[0]?.id).toBe("rondonia");
    expect(fetchMock.mock.calls[0]?.[0]).toBe("/api/presets");
  });
});

describe("fetchLiveTles", () => {
  it("GETs /api/live/tles", async () => {
    const fetchMock = stubFetch(200, { fetched_at: "2026-12-01T10:00:00Z", stale: false, satellites: [] });
    const r = await fetchLiveTles();
    expect(r.stale).toBe(false);
    expect(fetchMock.mock.calls[0]?.[0]).toBe("/api/live/tles");
  });
  it("throws ApiError with detail on 503", async () => {
    stubFetch(503, { detail: "CelesTrak unreachable and no cached elements" });
    await expect(fetchLiveTles()).rejects.toThrow(/CelesTrak/);
  });
});
