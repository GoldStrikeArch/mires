import miresBunPlugin from "./bun.mjs";
import {
  createMiresBuildSession,
  DEFAULT_DTS_SHIM_FILENAME,
  DEFAULT_VIRTUAL_ID,
  DTS_SHIM_HEADER,
  renderVirtualDtsShim,
  runCargoMiresBuild,
  runCargoMiresBuildSync,
} from "./core.mjs";
import miresEsbuildPlugin from "./esbuild.mjs";
import withMires, { createWithMires, getMiresTurbopackAliases } from "./next.mjs";
import {
  extractMiresComponentFactories,
  extractReactComponentExports,
  wrapWithReactRefresh,
} from "./react-refresh.mjs";
import miresRollupPlugin from "./rollup.mjs";
import miresVitePlugin from "./vite.mjs";
import miresWebpackPlugin, { MiresWebpackPlugin } from "./webpack.mjs";

export {
  createMiresBuildSession,
  createWithMires,
  DEFAULT_DTS_SHIM_FILENAME,
  DEFAULT_VIRTUAL_ID,
  DTS_SHIM_HEADER,
  extractMiresComponentFactories,
  extractReactComponentExports,
  getMiresTurbopackAliases,
  miresBunPlugin,
  miresEsbuildPlugin,
  miresRollupPlugin,
  miresVitePlugin,
  miresWebpackPlugin,
  MiresWebpackPlugin,
  renderVirtualDtsShim,
  runCargoMiresBuild,
  runCargoMiresBuildSync,
  withMires,
  wrapWithReactRefresh,
};

export const mires = {
  vite: miresVitePlugin,
  rollup: miresRollupPlugin,
  esbuild: miresEsbuildPlugin,
  webpack: miresWebpackPlugin,
  next: withMires,
  bun: miresBunPlugin,
};

export default mires;
