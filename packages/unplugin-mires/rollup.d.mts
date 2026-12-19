import type { MiresBundlerOptions, MiresSourceMap } from "./core.mjs";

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

export interface MiresRollupPluginContext {
  addWatchFile?(id: string): void;
  readonly meta?: {
    readonly watchMode?: boolean;
  };
}

export interface MiresRollupLoadResult {
  code: string;
  map: MiresSourceMap | null;
}

export interface MiresRollupPlugin {
  readonly name: "rollup-plugin-mires";
  buildStart(this: MiresRollupPluginContext): Promise<void>;
  resolveId(source: string, importer?: string): Promise<string | null>;
  load(id: string): Promise<MiresRollupLoadResult | null>;
  closeWatcher(): void;
  closeBundle(): void;
}

/**
 * Creates a Rollup plugin that compiles and bundles a Mires Rust crate as native ESM.
 */
export function miresRollupPlugin(options?: MiresBundlerOptions): MiresRollupPlugin;
export default miresRollupPlugin;
