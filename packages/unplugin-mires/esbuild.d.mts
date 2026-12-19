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

export interface MiresEsbuildOnResolveArgs {
  readonly path: string;
  readonly importer: string;
  readonly namespace?: string;
  readonly resolveDir?: string;
}

export interface MiresEsbuildOnLoadArgs {
  readonly path: string;
  readonly namespace?: string;
}

export interface MiresEsbuildOnLoadResult {
  contents: string;
  loader: "js";
  resolveDir: string;
  watchFiles: string[];
  watchDirs: string[];
}

export interface MiresEsbuildBuild {
  readonly initialOptions?: {
    readonly absWorkingDir?: string;
  };
  onStart(callback: () => void | Promise<void>): void;
  onDispose?(callback: () => void | Promise<void>): void;
  onResolve(
    options: { filter: RegExp; namespace?: string },
    callback: (
      args: MiresEsbuildOnResolveArgs
    ) =>
      | { path: string; namespace?: string }
      | null
      | undefined
      | Promise<{ path: string; namespace?: string } | null | undefined>
  ): void;
  onLoad(
    options: { filter: RegExp; namespace?: string },
    callback: (
      args: MiresEsbuildOnLoadArgs
    ) => MiresEsbuildOnLoadResult | null | undefined | Promise<MiresEsbuildOnLoadResult | null | undefined>
  ): void;
}

export interface MiresEsbuildPlugin {
  readonly name: "esbuild-plugin-mires";
  setup(build: MiresEsbuildBuild): void;
}

/**
 * Creates an esbuild plugin that compiles and bundles a Mires Rust crate as native ESM.
 */
export function miresEsbuildPlugin(options?: MiresBundlerOptions): MiresEsbuildPlugin;
export default miresEsbuildPlugin;
