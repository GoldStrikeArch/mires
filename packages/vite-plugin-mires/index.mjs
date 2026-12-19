let viteAdapter;
try {
  viteAdapter = await import("unplugin-mires/vite");
} catch (err) {
  if (err && (err.code === "ERR_MODULE_NOT_FOUND" || err.code === "ERR_PACKAGE_PATH_NOT_EXPORTED")) {
    viteAdapter = await import("../unplugin-mires/vite.mjs");
  } else {
    throw err;
  }
}

export const {
  extractErrorLocation,
  extractMiresComponentFactories,
  extractReactComponentExports,
  miresPlugin,
  renderVirtualDtsShim,
  runCargoMiresBuild,
  wrapWithReactRefresh,
} = viteAdapter;

export default viteAdapter.default;
