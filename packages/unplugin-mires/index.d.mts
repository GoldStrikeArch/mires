import type { miresBunPlugin } from "./bun.mjs";
import type { miresEsbuildPlugin } from "./esbuild.mjs";
import type { withMires } from "./next.mjs";
import type { miresRollupPlugin } from "./rollup.mjs";
import type { miresPlugin as miresVitePlugin } from "./vite.mjs";
import type { miresWebpackPlugin } from "./webpack.mjs";

export * from "./bun.mjs";
export * from "./core.mjs";
export * from "./esbuild.mjs";
export * from "./next.mjs";
export * from "./react-refresh.mjs";
export * from "./rollup.mjs";
export * from "./webpack.mjs";
export {
  extractErrorLocation,
  miresPlugin as miresVitePlugin,
  type MiresLoadResult,
  type MiresPluginContext,
  type MiresViteConfigPatch,
  type MiresViteDevServer,
  type MiresViteErrorLocation,
  type MiresViteLoadOptions,
  type MiresViteModuleNode,
  type MiresVitePlugin,
  type MiresVitePluginOptions,
  type MiresViteResolvedConfig,
  type MiresViteUserConfig,
} from "./vite.mjs";

export declare const mires: {
  readonly vite: typeof miresVitePlugin;
  readonly rollup: typeof miresRollupPlugin;
  readonly esbuild: typeof miresEsbuildPlugin;
  readonly webpack: typeof miresWebpackPlugin;
  readonly next: typeof withMires;
  readonly bun: typeof miresBunPlugin;
};

export default mires;
