import miresBunPlugin from "./bun.mjs";
import {
  buildCargoMiresArgs,
  createMiresBuildSession,
  DEFAULT_DTS_SHIM_FILENAME,
  DEFAULT_VIRTUAL_ID,
  defaultDtsShimFilename,
  DTS_SHIM_HEADER,
  extractRustErrorHeadline,
  formatCargoBuildError,
  renderVirtualDtsShim,
  resolveMiresLinkBinary,
  runCargoMiresBuild,
  runCargoMiresBuildSync,
  shouldPrependUseClient,
} from "./core.mjs";
import miresEsbuildPlugin from "./esbuild.mjs";
import withMires, {
  createWithMires,
  extractChunkNamesFromRustSource,
  getMiresTurbopackAliases,
  getMiresTurbopackConfig,
} from "./next.mjs";
import {
  extractMiresComponentFactories,
  extractReactComponentExports,
  wrapWithReactRefresh,
} from "./react-refresh.mjs";
import miresRollupPlugin from "./rollup.mjs";
import miresVitePlugin, { extractErrorLocation } from "./vite.mjs";
import miresWebpackPlugin, {
  isNextDevFallbackWebpackConfig,
  MiresWebpackPlugin,
} from "./webpack.mjs";

export {
  buildCargoMiresArgs,
  createMiresBuildSession,
  createWithMires,
  DEFAULT_DTS_SHIM_FILENAME,
  DEFAULT_VIRTUAL_ID,
  defaultDtsShimFilename,
  DTS_SHIM_HEADER,
  extractChunkNamesFromRustSource,
  extractErrorLocation,
  extractMiresComponentFactories,
  extractReactComponentExports,
  extractRustErrorHeadline,
  formatCargoBuildError,
  getMiresTurbopackAliases,
  getMiresTurbopackConfig,
  isNextDevFallbackWebpackConfig,
  miresBunPlugin,
  miresEsbuildPlugin,
  miresRollupPlugin,
  miresVitePlugin,
  miresWebpackPlugin,
  MiresWebpackPlugin,
  renderVirtualDtsShim,
  resolveMiresLinkBinary,
  runCargoMiresBuild,
  runCargoMiresBuildSync,
  shouldPrependUseClient,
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
