import type {
  MiresBuildReport,
  MiresBundlerOptions,
  MiresSourceMap,
  MiresVirtualDtsShimOptions,
} from "./core.mjs";
import type {
  MiresReactComponentExport,
  MiresReactRefreshMode,
  MiresReactRefreshTargets,
  MiresReactRefreshWrapOptions,
} from "./react-refresh.mjs";

export type {
  MiresBuildInvocation,
  MiresBuildProfile,
  MiresBuildReport,
  MiresBundlerOptions,
  MiresChunkArtifact,
  MiresDiscoverChunksMode,
  MiresEcmaTarget,
  MiresPanicFmt,
  MiresPanicMode,
  MiresRuntimeMode,
  MiresSourceMap,
  MiresUseClientMode,
  MiresVirtualDtsShimOptions,
} from "./core.mjs";
export type {
  MiresReactComponentExport,
  MiresReactRefreshMode,
  MiresReactRefreshWrapOptions,
} from "./react-refresh.mjs";

export interface MiresVitePluginOptions extends MiresBundlerOptions {
  /** Debounce delay in milliseconds for dev-server Rust file rebuilds (defaults to `15`). */
  debounceMs?: number;
  /** React Fast Refresh HMR mode in Vite `serve` mode (defaults to `"auto"`). */
  reactRefresh?: MiresReactRefreshMode;
  /** Module specifier imported for the React Fast Refresh runtime (defaults to `"/@react-refresh"`). */
  refreshRuntimeId?: string;
}

export interface MiresLoadResult {
  code: string;
  map: MiresSourceMap | null;
}

export interface MiresViteLoadOptions {
  readonly ssr?: boolean;
}

export interface MiresViteUserConfig {
  readonly root?: string;
  readonly server?: {
    readonly fs?: {
      readonly allow?: readonly string[];
    };
  };
}

export interface MiresViteConfigPatch {
  server: {
    fs: {
      allow: string[];
    };
  };
}

export interface MiresViteErrorLocation {
  readonly file: string;
  readonly line: number;
  readonly column: number;
}

export interface MiresViteResolvedConfig {
  readonly command: "serve" | "build";
  readonly root?: string;
  readonly plugins?: readonly { readonly name?: string }[];
}

export interface MiresViteModuleNode {
  readonly id?: string | null;
  readonly file?: string | null;
  readonly url?: string | null;
}

export interface MiresViteDevServer {
  readonly watcher: {
    add(paths: string | readonly string[]): unknown;
    on(event: string, listener: (filePath: string) => void): unknown;
  };
  readonly moduleGraph: {
    getModuleById(id: string): MiresViteModuleNode | undefined;
    getModulesByFile?(file: string): Set<MiresViteModuleNode> | undefined;
    invalidateModule(mod: MiresViteModuleNode): void;
  };
  readonly ws: {
    send(payload: Record<string, unknown>): void;
  };
  readonly config?: {
    readonly logger?: {
      error?(msg: string): void;
      warn?(msg: string): void;
    };
  };
  readonly httpServer?: {
    once(event: string, listener: () => void): unknown;
  } | null;
}

export interface MiresPluginContext {
  addWatchFile?(id: string): void;
  readonly environment?: {
    readonly config?: {
      readonly consumer?: "client" | "server";
    };
  };
}

export interface MiresVitePlugin {
  readonly name: "vite-plugin-mires";
  readonly enforce: "pre";
  config(userConfig?: MiresViteUserConfig): MiresViteConfigPatch | undefined;
  configResolved(config: MiresViteResolvedConfig): void;
  transformIndexHtml(html: string): string;
  buildStart(this: MiresPluginContext): Promise<void>;
  resolveId(source: string, importer?: string): Promise<string | null>;
  load(
    this: MiresPluginContext | void,
    id: string,
    options?: MiresViteLoadOptions
  ): Promise<MiresLoadResult | string | null>;
  configureServer(server: MiresViteDevServer): void;
  closeWatcher(): void;
  closeBundle(): void;
}

export interface MiresReactRefreshTargetCacheStat {
  readonly mtimeMs: number;
  readonly size: number;
}

export interface MiresReactRefreshTargetCacheEntry {
  readonly mtimeMs: number;
  readonly size: number;
  readonly targets: MiresReactRefreshTargets;
  readonly rawCode: string | null;
  readonly rawByteLength: number;
}

export interface MiresReactRefreshTargetCacheOptions {
  maxEntries?: number;
  maxRawBytes?: number;
  maxSingleRawBytes?: number;
  inspect?: (code: string) => MiresReactRefreshTargets;
}

export interface MiresReactRefreshTargetCache {
  statFile(filePath: string): MiresReactRefreshTargetCacheStat | null;
  getMatching(
    filePath: string,
    stat?: MiresReactRefreshTargetCacheStat | null
  ): MiresReactRefreshTargetCacheEntry | null;
  inspectFile(filePath: string): MiresReactRefreshTargetCacheEntry | null;
  inspectLoaded(
    filePath: string,
    code: string,
    stat?: MiresReactRefreshTargetCacheStat | null
  ): MiresReactRefreshTargets;
  invalidate(filePath: string): void;
  clear(): void;
  readonly size: number;
}

export const DEFAULT_DEBOUNCE_MS: 15;
export function createReactRefreshTargetCache(
  options?: MiresReactRefreshTargetCacheOptions
): MiresReactRefreshTargetCache;
export function extractErrorLocation(
  message: string,
  baseDir?: string
): MiresViteErrorLocation | null;
export function renderVirtualDtsShim(options: MiresVirtualDtsShimOptions): string | null;
export function extractReactComponentExports(code: string): MiresReactComponentExport[];
export function extractMiresComponentFactories(code: string): string[];
export function wrapWithReactRefresh(
  code: string,
  moduleId: string,
  options?: MiresReactRefreshWrapOptions
): string;
export function runCargoMiresBuild(options?: MiresBundlerOptions): Promise<MiresBuildReport>;
export function miresPlugin(options?: MiresVitePluginOptions): MiresVitePlugin;
export const miresVitePlugin: typeof miresPlugin;
export default miresPlugin;
