import type { MiresBundlerOptions } from "./core.mjs";

export type {
  MiresBuildProfile,
  MiresBundlerOptions,
  MiresDiscoverChunksMode,
  MiresEcmaTarget,
  MiresPanicFmt,
  MiresPanicMode,
  MiresRuntimeMode,
  MiresUseClientMode,
} from "./core.mjs";

/**
 * Next.js / Turbopack Mires plugin options. Extends {@link MiresBundlerOptions} with legacy
 * `packageName` / `dts` option aliases accepted by earlier Turbopack configs.
 */
export interface MiresNextBundlerOptions extends MiresBundlerOptions {
  /** @deprecated Use `package` instead. */
  packageName?: string;
  /** @deprecated Use `emitDts` instead. */
  dts?: boolean;
}

export interface MiresNextWebpackContext {
  readonly dir?: string;
  readonly dev?: boolean;
  readonly isServer?: boolean;
  readonly nextRuntime?: "nodejs" | "edge";
}

export interface MiresNextWebpackConfig {
  plugins?: unknown[];
  [key: string]: unknown;
}

export interface MiresNextTurbopackConfig {
  root?: string;
  resolveAlias?: Record<string, string>;
  rules?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface MiresNextConfig {
  outputFileTracingRoot?: string;
  turbopack?: MiresNextTurbopackConfig;
  webpack?: (
    config: MiresNextWebpackConfig,
    context: MiresNextWebpackContext
  ) => MiresNextWebpackConfig;
  [key: string]: unknown;
}

/**
 * Wraps a Next.js configuration object to compile a Mires Rust crate with Turbopack or Webpack.
 */
export function withMires<T extends object = MiresNextConfig>(
  nextConfig?: T,
  miresOptions?: MiresNextBundlerOptions
): T & {
  webpack: (
    config: MiresNextWebpackConfig,
    context?: MiresNextWebpackContext
  ) => MiresNextWebpackConfig;
};

/**
 * Curried helper for composing Mires with other Next.js plugins.
 */
export function createWithMires(
  miresOptions?: MiresNextBundlerOptions
): <T extends object = MiresNextConfig>(
  nextConfig?: T
) => T & {
  webpack: (
    config: MiresNextWebpackConfig,
    context?: MiresNextWebpackContext
  ) => MiresNextWebpackConfig;
};

/**
 * Synchronously compiles the Mires crate and returns a POSIX-relative alias map
 * for Next.js `turbopack.resolveAlias`.
 */
export function getMiresTurbopackAliases(
  miresOptions?: MiresNextBundlerOptions
): Record<string, string>;

/**
 * Extracts `chunk = "<name>"` declarations from `#[js_export(...)]` and `#[component(...)]`
 * attributes in Rust source code (including `#[cfg_attr(..., ...)]` wrappers).
 */
export function extractChunkNamesFromRustSource(source: string): string[];

/**
 * Returns a Next.js 15/16 `turbopack` config (`resolveAlias` + `rules`, plus `root` when a
 * monorepo crate or local Cargo path dependency lies outside `projectRoot`) backed by
 * `turbopack-loader.cjs` with live Rust source dependency tracking for both `virtual:mires`
 * and `virtual:mires/<chunk>` without double-building on startup.
 */
export function getMiresTurbopackConfig(miresOptions?: MiresNextBundlerOptions): {
  root?: string;
  resolveAlias: Record<string, string>;
  rules: Record<string, unknown>;
};

export default withMires;
