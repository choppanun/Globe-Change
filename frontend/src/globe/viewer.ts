import {
  buildModuleUrl,
  ImageryLayer,
  Ion,
  TileMapServiceImageryProvider,
  Viewer,
} from "cesium";
import "cesium/Build/Cesium/Widgets/widgets.css";

/** Cesium viewer with a minimal UI. Without an ion token it falls back to the bundled
 *  Natural Earth II imagery and shows a warning banner instead of failing silently. */
export function createViewer(container: HTMLElement): Viewer {
  const token = import.meta.env.VITE_CESIUM_ION_TOKEN?.trim();
  const common = {
    animation: false,
    timeline: false,
    baseLayerPicker: false,
    sceneModePicker: false,
    navigationHelpButton: false,
    fullscreenButton: false,
    infoBox: false,
    selectionIndicator: false,
    homeButton: true,
  } as const;

  let viewer: Viewer;
  if (token) {
    Ion.defaultAccessToken = token;
    viewer = new Viewer(container, { ...common, geocoder: true });
  } else {
    viewer = new Viewer(container, {
      ...common,
      geocoder: false,
      baseLayer: ImageryLayer.fromProviderAsync(
        TileMapServiceImageryProvider.fromUrl(buildModuleUrl("Assets/Textures/NaturalEarthII")),
      ),
    });
    const banner = document.createElement("div");
    banner.className = "token-warning";
    banner.textContent =
      "No VITE_CESIUM_ION_TOKEN set: using low-resolution offline base imagery. See frontend/.env.example.";
    container.appendChild(banner);
  }
  viewer.scene.globe.depthTestAgainstTerrain = false;
  return viewer;
}
