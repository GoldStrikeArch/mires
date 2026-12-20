/**
 * Build profile accepted by `cargo mires build --profile`.
 */
export type MiresBuildProfile =
  | "dev"
  | "release"
  | "release-fast"
  | "release-speed"
  | "release-size";

/**
 * Runtime shim embedding mode accepted by `cargo mires build --runtime`.
 */
export type MiresRuntimeMode = "inline" | "external" | "none";

/**
 * `"use client";` directive injection mode for React Server Components.
 */
export type MiresUseClientMode = boolean | "auto";

/**
 * Panic strategy accepted by `cargo mires build --panic`.
 */
export type MiresPanicMode = "unwind" | "abort";

/**
 * Panic message formatting mode accepted by `cargo mires build --panic-fmt`.
 */
export type MiresPanicFmt = "minimal" | "full";

/**
 * ECMAScript syntax ceiling accepted by `cargo mires build --ecma-target`.
 */
export type MiresEcmaTarget = "2018" | "2020" | "latest";

/**
 * React Fast Refresh HMR activation mode for {@link MiresPluginOptions.reactRefresh}.
 */
export type MiresReactRefreshMode = "auto" | boolean;

/**
 * Top-level PascalCase React component export detected by {@link extractReactComponentExports}.
 */
export interface MiresReactComponentExport {
  readonly localName: string;
  readonly exportName: string;
  readonly from?: string;
}

/**
 * Options accepted by {@link wrapWithReactRefresh}.
 */
export interface MiresReactRefreshWrapOptions {
  /** Module specifier for the React Fast Refresh runtime (defaults to `"/@react-refresh"`). */
  refreshRuntimeId?: string;
  /** Optional pre-extracted component bindings (defaults to calling {@link extractReactComponentExports}). */
  components?: readonly MiresReactComponentExport[];
  /** Optional pre-extracted zero-arg `#[component]` factory names (defaults to calling {@link extractMiresComponentFactories}). */
  componentFactories?: readonly string[];
}

/**
 * Chunk discovery mode accepted by `cargo mires build --discover-chunks`.
 */
export type MiresDiscoverChunksMode = "auto" | "on" | "off";

/**
 * Structured chunk artifact metadata emitted in `cargo mires build --message-format=json`
 * (`JsonChunkInfo` in `cargo-mires/src/build.rs`).
 */
export interface MiresChunkArtifact {
  readonly name: string;
  readonly kind: "entry" | "shared";
  readonly path: string;
  readonly source_map: string | null;
  readonly dts: string | null;
  readonly sha256: string;
  readonly bytes: number;
}

/**
 * Structured build report emitted by `cargo mires build --message-format=json`
 * (`BuildJsonOutput` in `cargo-mires/src/build.rs`).
 */
export interface MiresBuildReport {
  readonly schema: number;
  readonly package: string;
  readonly profile: string;
  readonly format: string;
  readonly runtime: string;
  readonly out_dir: string;
  readonly program: string;
  readonly source_map: string | null;
  readonly dts: string | null;
  readonly runtime_file: string | null;
  readonly package_json: string | null;
  readonly manifest_path: string | null;
  readonly manifest: Record<string, unknown> | null;
  readonly chunks: readonly MiresChunkArtifact[];
  readonly external_imports: readonly string[];
  readonly dep_files: readonly string[];
  readonly elapsed_secs: number;
}

/**
 * Invocation details passed to a custom `execBuild` hook.
 */
export interface MiresBuildInvocation {
  readonly command: string;
  readonly args: readonly string[];
  readonly cwd: string;
  readonly profile: MiresBuildProfile;
  readonly options: MiresPluginOptions;
}

/**
 * Configuration options for {@link miresPlugin} and {@link runCargoMiresBuild}.
 */
export interface MiresPluginOptions {
  /** Working directory for invoking `cargo-mires` (defaults to `process.cwd()`). */
  crateDir?: string;
  /** Optional host project root directory used to locate the auto-generated `mires-env.d.ts` shim. */
  projectRoot?: string;
  /** Optional path to the crate or workspace `Cargo.toml`. */
  manifestPath?: string;
  /** Optional Cargo package name (`-p` / `--package`). */
  package?: string;
  /** Optional artifact output directory (`--out-dir`). */
  outDir?: string;
  /** Virtual module specifier for the compiled entry module (defaults to `"virtual:mires"`). */
  virtualId?: string;
  /**
   * Mires build profile (`"dev"` in Vite `serve`, `"release-speed"` in Vite `build` when omitted,
   * matching `cargo mires build --release`). Pass `"release-size"` for minimum bundle size.
   */
  profile?: MiresBuildProfile;
  /** Extra `--cfg <SPEC>` flags passed to `cargo mires build`. */
  cfgs?: readonly string[];
  /** Additional raw CLI arguments forwarded to `cargo mires build`. */
  extraArgs?: readonly string[];
  /**
   * Path or binary name for `cargo-mires` (or `[bin, ...prefixArgs]`, e.g. `["cargo", "mires"]`).
   * Defaults to `"cargo-mires"` with automatic fallback to `["cargo", "mires"]` on `ENOENT`.
   */
  cargoMiresBin?: string | readonly string[];
  /**
   * Optional custom build executor hook (primarily for unit testing or custom wrappers).
   * May return either a parsed {@link MiresBuildReport} or the raw JSON stdout string.
   */
  execBuild?: (
    invocation: MiresBuildInvocation
  ) => MiresBuildReport | string | Promise<MiresBuildReport | string>;
  /** Whether to emit TypeScript `.d.mts` declarations (defaults to `true`). */
  emitDts?: boolean;
  /**
   * Auto-generate a TypeScript declaration shim (`declare module "virtual:mires" { ... }`)
   * referencing the emitted `.d.mts` file(s) so TypeScript resolves virtual imports with zero setup.
   * - `true` (default): writes `src/mires-env.d.ts` (when `src/` exists) or `mires-env.d.ts` under the Vite root / `crateDir` without overwriting hand-written files.
   * - `string`: writes the shim to the given file path (relative to the Vite root / `crateDir` when not absolute).
   * - `false`: disables automatic shim generation.
   */
  dtsShim?: boolean | string;
  /** Whether to emit and load Rust-to-JS source maps (defaults to `true`). */
  sourceMap?: boolean;
  /** Optional runtime mode (`"inline"`, `"external"`, or `"none"`). */
  runtime?: MiresRuntimeMode;
  /** Optional external runtime shim module specifier (`--shim-module`). */
  shimModule?: string;
  /** Optional automatic chunk discovery mode (`--discover-chunks`). */
  discoverChunks?: MiresDiscoverChunksMode;
  /** Optional shared chunk name (`--shared-chunk`). */
  sharedChunk?: string;
  /** Optional Cargo target directory (`--target-dir`). */
  targetDir?: string;
  /** Optional Mires workspace root override (`--mires-root`). */
  miresRoot?: string;
  /** Controls `"use client";` directive injection per emitted module/chunk. */
  useClient?: MiresUseClientMode;
  /** Enable or disable the persistent `mires-link --daemon` process during Vite dev sessions. */
  daemon?: boolean;
  /** Additional environment variables merged when spawning `cargo-mires`. */
  env?: Record<string, string | undefined>;
  /** Cargo feature(s) to activate (`--features`). */
  features?: string | readonly string[];
  /** Activate all available Cargo features (`--all-features`). */
  allFeatures?: boolean;
  /** Do not activate the `default` Cargo feature (`--no-default-features`). */
  noDefaultFeatures?: boolean;
  /** Build only the package's library target (`--lib`). Mutually exclusive with `bin`. */
  lib?: boolean;
  /** Build only the specified binary target (`--bin <NAME>`). Mutually exclusive with `lib`. */
  bin?: string;
  /** Explicit code-split chunk definitions (`--chunk <name>:<entry>`). */
  chunks?: readonly string[] | Record<string, string>;
  /** Dependency crate name(s) whose `#[js_export]` items are re-exported (`--reexport <CRATE>`). */
  reexport?: string | readonly string[];
  /** Panic strategy (`--panic unwind|abort`). */
  panic?: MiresPanicMode;
  /** Panic message formatting mode (`--panic-fmt minimal|full`). */
  panicFmt?: MiresPanicFmt;
  /** Emitted JavaScript syntax ceiling (`--ecma-target 2018|2020|latest`). */
  ecmaTarget?: MiresEcmaTarget;
  /** Enable (`--dev-esm`) or disable (`--no-dev-esm`) incremental partitioned dev ESM emission. */
  devEsm?: boolean;
  /** Enable (`--boundary-checks`) or disable (`--no-boundary-checks`) JS->Rust runtime boundary checks. */
  boundaryChecks?: boolean;
  /** Debounce delay in milliseconds for dev-server Rust file rebuilds (defaults to `100`). */
  debounceMs?: number;
  /**
   * React Fast Refresh HMR mode in Vite `serve` mode (never active in `build` mode).
   * - `"auto"` (default): active when `external_imports` includes `"react/jsx-runtime"` or `"react/jsx-dev-runtime"`.
   * - `true`: always active in `serve` mode.
   * - `false`: always disabled.
   */
  reactRefresh?: MiresReactRefreshMode;
  /**
   * Module specifier imported for the React Fast Refresh runtime (defaults to `"/@react-refresh"`).
   */
  refreshRuntimeId?: string;
}

/**
 * Standard v3 Source Map object returned to Vite's `load` hook.
 */
export interface MiresSourceMap {
  version: number;
  file?: string;
  sourceRoot?: string;
  sources: string[];
  sourcesContent?: (string | null)[];
  names: string[];
  mappings: string;
}

/**
 * Loaded module payload returned by the plugin's `load` hook.
 */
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

/**
 * Minimal subset of Vite's `ResolvedConfig` consumed by {@link miresPlugin}.
 */
export interface MiresViteResolvedConfig {
  readonly command: "serve" | "build";
  readonly root?: string;
  readonly plugins?: readonly { readonly name?: string }[];
}

/**
 * Minimal subset of Vite's `ModuleNode` invalidated during dev rebuilds.
 */
export interface MiresViteModuleNode {
  readonly id?: string | null;
  readonly file?: string | null;
  readonly url?: string | null;
}

/**
 * Minimal subset of Vite's `ViteDevServer` consumed by {@link miresPlugin}.
 */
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

/**
 * Minimal Rollup/Vite plugin context used in `buildStart` and `load`.
 */
export interface MiresPluginContext {
  addWatchFile?(id: string): void;
  readonly environment?: {
    readonly config?: {
      readonly consumer?: "client" | "server";
    };
  };
}

/**
 * Vite plugin instance returned by {@link miresPlugin}.
 * Structurally compatible with Vite 5+ `Plugin`.
 */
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

export function extractErrorLocation(
  message: string,
  baseDir?: string
): MiresViteErrorLocation | null;

/**
 * Arguments accepted by {@link renderVirtualDtsShim}.
 */
export interface MiresVirtualDtsShimOptions {
  /** Virtual module specifier prefix (defaults to `"virtual:mires"`). */
  virtualId?: string;
  /** Target path of the `.d.ts` shim file being generated. */
  shimPath: string;
  /** Path to the emitted entry `.d.mts` declaration file, if any. */
  entryDts?: string | null;
  /** Emitted chunk metadata from {@link MiresBuildReport.chunks}. */
  chunks?: readonly MiresChunkArtifact[];
}

/**
 * Renders an ambient TypeScript module shim (`declare module "virtual:mires" { ... }`)
 * referencing the emitted `.d.mts` declaration files via POSIX-relative paths.
 */
export function renderVirtualDtsShim(options: MiresVirtualDtsShimOptions): string | null;

/**
 * Extracts top-level exported PascalCase React component bindings from emitted ESM code.
 */
export function extractReactComponentExports(code: string): MiresReactComponentExport[];

/**
 * Extracts top-level zero-parameter `#[component]` factory functions (`...___mires_component$h...()`)
 * emitted by `mires-react-macro` so Fast Refresh can eagerly register internal Rust components.
 */
export function extractMiresComponentFactories(code: string): string[];

/**
 * Appends a React Fast Refresh registration and `import.meta.hot.accept` footer to an emitted ESM
 * module without shifting original source-map line numbers.
 */
export function wrapWithReactRefresh(
  code: string,
  moduleId: string,
  options?: MiresReactRefreshWrapOptions
): string;

/**
 * Executes `cargo mires build --message-format=json` and parses its build report.
 */
export function runCargoMiresBuild(options?: MiresPluginOptions): Promise<MiresBuildReport>;

/**
 * Creates a Vite plugin that builds and serves a Mires Rust crate as native ESM.
 */
export function miresPlugin(options?: MiresPluginOptions): MiresVitePlugin;

export default miresPlugin;
