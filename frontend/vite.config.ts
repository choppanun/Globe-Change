import { defineConfig } from "vitest/config";
import { viteStaticCopy } from "vite-plugin-static-copy";

// Cesium's recommended Vite setup: serve its prebuilt static assets (workers, widgets,
// third-party code) from /cesium and tell the library where they live.
// stripBase: 4 drops "node_modules/cesium/Build/Cesium" so files land at /cesium/<dir>/...
const cesiumSource = "node_modules/cesium/Build/Cesium";
const cesiumBaseUrl = "cesium";
// Where the dev server proxies /api and /results to (override for non-default backend ports).
const backend = process.env.GLOBE_CHANGE_BACKEND ?? "http://localhost:8000";

export default defineConfig({
  define: {
    CESIUM_BASE_URL: JSON.stringify(`/${cesiumBaseUrl}`),
  },
  plugins: [
    viteStaticCopy({
      targets: [
        { src: `${cesiumSource}/ThirdParty`, dest: cesiumBaseUrl, rename: { stripBase: 4 } },
        { src: `${cesiumSource}/Workers`, dest: cesiumBaseUrl, rename: { stripBase: 4 } },
        { src: `${cesiumSource}/Assets`, dest: cesiumBaseUrl, rename: { stripBase: 4 } },
        { src: `${cesiumSource}/Widgets`, dest: cesiumBaseUrl, rename: { stripBase: 4 } },
      ],
    }),
  ],
  // satellite.js ships optional WASM workers that use top-level await, which IIFE can't express.
  worker: { format: "es" },
  server: {
    // Same-origin in dev, so the backend needs no CORS.
    proxy: {
      "/api": backend,
      "/results": backend,
    },
  },
  test: {
    include: ["tests/**/*.test.ts"],
    environment: "node",
  },
});
