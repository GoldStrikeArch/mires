/**
 * Build profile accepted by `cargo mires build --profile`.
 */
export type MiresBuildProfile = "dev" | "release" | "release-speed" | "release-size";

/**
 * Runtime shim embedding mode accepted by `cargo mires build --runtime`.
 */
export type MiresRuntimeMode = "inline" | "external" | "none";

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
  readonly kind: "entry" | "chunk" | "runtime" | "local-asset";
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
  setProfile(profile: MiresBuildProfile): void;
  getProfile(): MiresBuildProfile;
  build(): Promise<{ report: MiresBuildReport; prevEmitted: Set<string> }>;
  buildSync(): { report: MiresBuildReport; prevEmitted: Set<string> };
  ensureBuilt(): Promise<MiresBuildReport>;
  resolveId(source: string, importer?: string): Promise<string | null>;
  resolveVirtualOnly(source: string): string | null;
  resolveRelativeLocalAsset(source: string, importer?: string): string | null;
  loadModule(
    id: string,
    loadOptions?: { inlineSourceMap?: boolean }
  ): Promise<MiresLoadedModule | null>;
  isTrackedRustInput(filePath: string): boolean;
  getVirtualAliases(relativeToDir?: string | null): Record<string, string>;
  getReport(): MiresBuildReport | null;
  getProgramPath(): string | null;
  getOutDir(): string | null;
  getEmittedFiles(): Map<string, MiresEmittedEntry>;
  getChunksByName(): Map<string, MiresChunkArtifact>;
  getExternalImports(): Set<string>;
  getDepFiles(): readonly string[];
  getWatchedExactPaths(): Set<string>;
  getWatchedDirPaths(): Set<string>;
  getGeneratedDtsShimPath(): string | null;
}

export const DEFAULT_VIRTUAL_ID: "virtual:mires";
export const DEFAULT_DTS_SHIM_FILENAME: "mires-env.d.ts";
export const DTS_SHIM_HEADER: string;

export function stripQuery(id: string): string;
export function normalizeVirtualId(raw?: string, label?: string): string;
export function stripSourceMappingUrl(code: string): string;
export function isPathInsideDir(filePath: string, dirPath: string | null): boolean;
export function toPosixRelativeImport(fromDir: string, targetPath: string): string;
export function renderVirtualDtsShim(options: MiresVirtualDtsShimOptions): string | null;
export function runCargoMiresBuild(options?: MiresBundlerOptions): Promise<MiresBuildReport>;
export function runCargoMiresBuildSync(options?: MiresBundlerOptions): MiresBuildReport;
export function createMiresBuildSession(
  options?: MiresBundlerOptions,
  meta?: { label?: string; defaultProfile?: MiresBuildProfile; dtsHeader?: string }
): MiresBuildSession;
