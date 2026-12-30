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
 * Chunk discovery mode accepted by `cargo mires build --discover-chunks`.
 */
export type MiresDiscoverChunksMode = "auto" | "on" | "off";

/**
 * `"use client";` directive injection mode for React Server Components / Next.js.
 * - `false` (default in non-Next bundlers): never inject `"use client";`.
 * - `true`: inject `"use client";` into all emitted entry/chunk modules.
 * - `"auto"` (default in Next.js): inject `"use client";` per module/chunk when that module
 *   imports client React (`react`, `react/jsx-runtime`, `react/jsx-dev-runtime`, `react-dom/client`)
 *   and does not import `react-dom/server`.
 */
export type MiresUseClientMode = boolean | "auto";

/**
 * Panic strategy accepted by `cargo mires build --panic`.
 */
export type MiresPanicMode = "unwind" | "abort";

/**
 * Panic formatting mode accepted by `cargo mires build --panic-fmt`.
 */
export type MiresPanicFmt = "minimal" | "full";

/**
 * ECMAScript syntax ceiling accepted by `cargo mires build --ecma-target`.
 */
export type MiresEcmaTarget = "2018" | "2020" | "latest";

/**
 * Snapshot of tracked `dep_files` modification times and sizes used to skip redundant builds.
 */
export interface MiresDepSnapshot {
  readonly files: Record<string, { readonly mtimeMs: number; readonly size: number } | null>;
  readonly dirs: Record<string, readonly string[]>;
}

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
  readonly extra_files?: readonly string[];
  readonly dep_files: readonly string[];
  readonly js_dir?: string | null;
  readonly use_client?: "always" | "auto" | "off" | null;
  readonly elapsed_secs: number;
}

/**
 * Standard v3 Source Map object returned to bundler load hooks.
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
 * Invocation details passed to a custom `execBuild` or `execBuildSync` hook.
 */
export interface MiresBuildInvocation {
  readonly command: string;
  readonly args: readonly string[];
  readonly cwd: string;
  readonly profile: MiresBuildProfile;
  readonly options: MiresBundlerOptions;
}

/**
 * Shared configuration options accepted by every Mires bundler plugin
 * (Vite, Rollup, esbuild, Webpack, Next.js, and Bun).
 */
export interface MiresBundlerOptions {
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
   * Mires build profile (`"dev"` in dev/watch modes, `"release-speed"` in production builds when omitted).
   * Pass `"release-size"` for minimum transfer size.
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
  /** Optional custom async build executor hook (for testing or custom build wrappers). */
  execBuild?: (
    invocation: MiresBuildInvocation
  ) => MiresBuildReport | string | Promise<MiresBuildReport | string>;
  /** Optional custom synchronous build executor hook (for sync hooks such as `getMiresTurbopackAliases`). */
  execBuildSync?: (invocation: MiresBuildInvocation) => MiresBuildReport | string;
  /** Whether to emit TypeScript `.d.mts` declarations (defaults to `true`). */
  emitDts?: boolean;
  /**
   * Auto-generate a TypeScript declaration shim (`declare module "virtual:mires" { ... }`)
   * referencing the emitted `.d.mts` file(s).
   * - `true` (default): writes `src/mires-env.d.ts` (when `src/` exists) or `mires-env.d.ts`.
   * - `string`: writes to the given file path.
   * - `false`: disables shim generation.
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
  /**
   * Controls `"use client";` directive injection per emitted module/chunk
   * (`"auto"` inspects each chunk's own imports so SSR chunks are never tagged).
   */
  useClient?: MiresUseClientMode;
  /**
   * Lower-priority fallback `"use client";` mode (`--use-client-default=<mode>`) used when
   * neither `useClient` nor `Cargo.toml` `[package.metadata.mires].use-client` is set.
   */
  useClientDefault?: MiresUseClientMode;
  /**
   * Enable or disable the persistent `mires-link --daemon` process during dev/watch sessions
   * (defaults to enabled in watch/dev sessions when `mires-link` is available; pass `false` to disable).
   */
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
  /**
   * Explicit code-split chunk definitions (`--chunk <name>:<entry>`), given as `"name:entry"`
   * strings or a `{ [name]: entry }` record.
   */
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
}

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
  /** Optional file header comment line. */
  header?: string;
}

/**
 * Emitted artifact record tracked inside a {@link MiresBuildSession}.
 */
export interface MiresEmittedEntry {
  readonly path: string;
  readonly sourceMap: string | null;
  readonly kind: "entry" | "chunk" | "shared" | "runtime" | "local-asset";
  readonly chunkName: string | null;
  readonly isInternalPart: boolean;
  readonly isLocalAsset: boolean;
  readonly refreshEligible: boolean;
}

/**
 * Loaded module payload returned by {@link MiresBuildSession.loadModule}.
 */
export interface MiresLoadedModule {
  code: string;
  map: MiresSourceMap | null;
  entry: MiresEmittedEntry;
}

/**
 * Shared stateful build/resolution/load/watch session backing all Mires bundler adapters.
 */
export interface MiresBuildSession {
  readonly label: string;
  readonly virtualId: string;
  readonly virtualChunkPrefix: string;
  readonly sourceMapEnabled: boolean;
  readonly emitDtsEnabled: boolean;
  readonly hasPinnedProfile: boolean;
  setProjectRoot(rootDir: string): void;
  getProjectRoot(): string | null;
  getCrateDir(): string;
  getResolveAnchorPath(): string | null;
  shouldReanchorBareImport(
    source: string,
    importer?: string,
    options?: { readonly onlyOutOfRoot?: boolean }
  ): boolean;
  canResolveBareInCrate(source: string, importer?: string): boolean;
  canResolveBareFromDir(source: string, fromDir: string): boolean;
  setProfile(profile: MiresBuildProfile): void;
  getProfile(): MiresBuildProfile;
  build(): Promise<{ report: MiresBuildReport; prevEmitted: Set<string> }>;
  buildSync(): { report: MiresBuildReport; prevEmitted: Set<string> };
  ensureBuilt(): Promise<MiresBuildReport>;
  seedFallbackWatchPaths(): void;
  startDevDaemon(): string | null;
  stopDevDaemon(): void;
  resolveId(source: string, importer?: string): Promise<string | null>;
  resolveVirtualOnly(source: string): string | null;
  resolveRelativeLocalAsset(source: string, importer?: string): string | null;
  loadModule(
    id: string,
    loadOptions?: { inlineSourceMap?: boolean; rawCode?: string }
  ): Promise<MiresLoadedModule | null>;
  isTrackedRustInput(filePath: string): boolean;
  getVirtualAliases(relativeToDir?: string | null): Record<string, string>;
  getReport(): MiresBuildReport | null;
  getLastBuildError(): Error | null;
  getProgramPath(): string | null;
  getOutDir(): string | null;
  getEmittedFiles(): Map<string, MiresEmittedEntry>;
  getChunksByName(): Map<string, MiresChunkArtifact>;
  getExternalImports(): Set<string>;
  getDepFiles(): readonly string[];
  getDepSnapshot(): MiresDepSnapshot | null;
  hasTrackedInputsChanged(): boolean;
  getWatchedExactPaths(): Set<string>;
  getWatchedDirPaths(): Set<string>;
  getGeneratedDtsShimPath(): string | null;
}

export const DEFAULT_VIRTUAL_ID: "virtual:mires";
export const DEFAULT_DTS_SHIM_FILENAME: "mires-env.d.ts";
export const DTS_SHIM_HEADER: string;
export const MIRES_RESOLVE_ANCHOR_FILENAME: "__mires_resolve_anchor__.mjs";

export function stripQuery(id: string): string;
export function resolveCrateDir(options?: MiresBundlerOptions, projectRoot?: string | null): string;
export function canResolveBareInCrate(
  source: string,
  importer?: string,
  crateDir?: string | null
): boolean;
export function canResolveBareFromDir(source: string, fromDir: string): boolean;
export function extractBuildWarnings(stderr: string): string[];
export function isReanchorableBareSpecifier(source: string): boolean;
export function shouldReanchorBareImport(
  source: string,
  importer?: string,
  context?: {
    readonly projectRoot?: string | null;
    readonly crateDir?: string | null;
    readonly outDir?: string | null;
    readonly emittedFiles?: ReadonlyMap<string, unknown> | ReadonlySet<string> | null;
    readonly virtualId?: string;
    readonly onlyOutOfRoot?: boolean;
  }
): boolean;
export function normalizeVirtualId(raw?: string, label?: string): string;
export function defaultDtsShimFilename(virtualId?: string): string;
export function extractModuleImportSpecifiers(code: string): Set<string>;
export function shouldPrependUseClient(
  code: string,
  useClientMode?: MiresUseClientMode,
  modulePath?: string | null
): boolean;
export function resolveEffectiveOutDir(
  options?: MiresBundlerOptions,
  crateDir?: string | null
): string | null;
export function buildCargoMiresArgs(
  options: MiresBundlerOptions,
  profile?: MiresBuildProfile
): string[];
export function resolveMiresLinkBinary(
  options?: MiresBundlerOptions,
  env?: Record<string, string | undefined>,
  platform?: string
): string | null;
export function snapshotDepFiles(depFiles: readonly string[]): MiresDepSnapshot;
export function hasDepSnapshotChanged(snapshot: MiresDepSnapshot | null): boolean;
export function stripSourceMappingUrl(code: string): string;
export function isPathInsideDir(filePath: string, dirPath: string | null): boolean;
export function toPosixRelativeImport(fromDir: string, targetPath: string): string;
export function renderVirtualDtsShim(options: MiresVirtualDtsShimOptions): string | null;
export function extractRustErrorHeadline(detail: string): string | null;
export function formatCargoBuildError(
  commandDesc: string,
  exitDesc: string,
  detail?: string
): string;
export function runCargoMiresBuild(options?: MiresBundlerOptions): Promise<MiresBuildReport>;
export function runCargoMiresBuildSync(options?: MiresBundlerOptions): MiresBuildReport;
export function createMiresBuildSession(
  options?: MiresBundlerOptions,
  meta?: {
    label?: string;
    defaultProfile?: MiresBuildProfile;
    dtsHeader?: string;
    trackDepSnapshots?: boolean;
  }
): MiresBuildSession;
