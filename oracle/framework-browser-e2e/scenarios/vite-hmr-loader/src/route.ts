import * as RefreshNs from "/@react-refresh";
import { RoutePanel, loader } from "virtual:mires";
import { notifyRouteLoaderUpdated } from "./route-bus";

export { RoutePanel, loader };

const refreshRuntime =
  typeof (RefreshNs as { performReactRefresh?: () => void }).performReactRefresh === "function"
    ? (RefreshNs as { performReactRefresh?: () => void; enqueueUpdate?: () => void })
    : (RefreshNs as { default?: { performReactRefresh?: () => void; enqueueUpdate?: () => void } })
        .default;

if (import.meta.hot) {
  import.meta.hot.accept((nextMod) => {
    if (!nextMod || typeof nextMod.loader !== "function") {
      return;
    }
    notifyRouteLoaderUpdated(nextMod.loader);
    if (typeof refreshRuntime?.performReactRefresh === "function") {
      refreshRuntime.performReactRefresh();
    } else if (typeof refreshRuntime?.enqueueUpdate === "function") {
      refreshRuntime.enqueueUpdate();
    }
  });
}
