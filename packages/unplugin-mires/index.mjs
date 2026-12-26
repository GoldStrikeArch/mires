import miresBunPlugin from "./bun.mjs";
import {
  buildCargoMiresArgs,
  canResolveBareInCrate,
  createMiresBuildSession,
  DEFAULT_DTS_SHIM_FILENAME,
  DEFAULT_VIRTUAL_ID,
  defaultDtsShimFilename,
  DTS_SHIM_HEADER,
  extractRustErrorHeadline,
  formatCargoBuildError,
  isReanchorableBareSpecifier,
  MIRES_RESOLVE_ANCHOR_FILENAME,
  renderVirtualDtsShim,
  resolveCrateDir,
  resolveMiresLinkBinary,
  runCargoMiresBuild,
  runCargoMiresBuildSync,
  shouldPrependUseClient,
  shouldReanchorBareImport,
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
  canResolveBareInCrate,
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
  isReanchorableBareSpecifier,
  MIRES_RESOLVE_ANCHOR_FILENAME,
  miresBunPlugin,
  miresEsbuildPlugin,
  miresRollupPlugin,
  miresVitePlugin,
  miresWebpackPlugin,
  MiresWebpackPlugin,
  renderVirtualDtsShim,
  resolveCrateDir,
  resolveMiresLinkBinary,
  runCargoMiresBuild,
  runCargoMiresBuildSync,
  shouldPrependUseClient,
  shouldReanchorBareImport,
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
