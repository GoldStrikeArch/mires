import crypto from "node:crypto";
import fs from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";

import {
  createMiresBuildSession,
  isExistingDirectory,
  isExistingFile,
  isPathInsideDir,
  renderVirtualDtsShim,
  resolveCrateDir,
  resolveEffectiveOutDir,
  resolveFrom,
  runCargoMiresBuild,
  stripQuery,
  stripSourceMappingUrl,
} from "./core.mjs";
import {
  buildReactRefreshPreambleScript,
  DEFAULT_REFRESH_RUNTIME_ID,
  extractMiresComponentFactories,
  extractModuleExports,
  extractReactComponentExports,
  inspectReactRefreshTargets,
  nonComponentFingerprintsEqual,
  normalizeReactRefreshOption,
  normalizeRefreshRuntimeId,
  REACT_JSX_RUNTIMES,
  wrapWithReactRefresh,
} from "./react-refresh.mjs";

export const DEFAULT_DEBOUNCE_MS = 15;
const VIRTUAL_BUILTIN_REFRESH_ID = "\0mires:react-refresh-runtime";
const DEV_HASH_HEADER_LEN = 51; // "// mires-dev-hash:" (18) + 32 hex chars + "\n" (1)
const DEV_HASH_HEADER_RE = /^\/\/ mires-dev-hash:([0-9a-fA-F]{32})\r?\n/;
const DEV_HASH_PROBE_BUF = Buffer.allocUnsafe(52);
const DEFAULT_REFRESH_CACHE_MAX_ENTRIES = 512;
const DEFAULT_REFRESH_CACHE_MAX_RAW_BYTES = 16 * 1024 * 1024;
const DEFAULT_REFRESH_CACHE_MAX_SINGLE_RAW_BYTES = 1024 * 1024;

function toGlobPrefix(dirPath) {
  return dirPath.split(path.sep).join("/").replace(/\/+$/, "");
}

function tryRealpath(filePath) {
  try {
    return fs.realpathSync(filePath);
  } catch {
    return null;
  }
}

function mergeWatchIgnored(existing, additions) {
  const merged = [];
  const seenStrings = new Set();
  const pushEntry = (item) => {
    if (item === undefined || item === null) {
      return;
    }
    if (typeof item === "string") {
      if (item.length === 0 || seenStrings.has(item)) {
        return;
      }
      seenStrings.add(item);
    }
    merged.push(item);
  };

  if (Array.isArray(existing)) {
    for (const item of existing) {
      pushEntry(item);
    }
  } else if (existing !== undefined && existing !== null) {
    pushEntry(existing);
  }
  for (const item of additions) {
    pushEntry(item);
  }
  return merged;
}

function hashFileIfExists(filePath) {
  try {
    const raw = fs.readFileSync(filePath);
    return crypto.createHash("sha256").update(raw).digest("hex");
  } catch {
    return null;
  }
}

function sha256Text(text) {
  return crypto.createHash("sha256").update(text, "utf8").digest("hex");
}

function isPartsModulePath(filePath) {
  const parentName = path.basename(path.dirname(filePath));
  return parentName === ".parts" || parentName.endsWith(".parts");
}

function fingerprintPartFile(filePath, sourceMapPath) {
  let st;
  try {
    st = fs.statSync(filePath);
  } catch {
    return null;
  }
  if (!st.isFile()) {
    return null;
  }

  let devHash = null;
  if (st.size >= DEV_HASH_HEADER_LEN) {
    let fd = null;
    try {
      fd = fs.openSync(filePath, "r");
      const bytesRead = fs.readSync(fd, DEV_HASH_PROBE_BUF, 0, DEV_HASH_PROBE_BUF.length, 0);
      if (bytesRead >= DEV_HASH_HEADER_LEN) {
        const head = DEV_HASH_PROBE_BUF.toString("ascii", 0, bytesRead);
        const match = DEV_HASH_HEADER_RE.exec(head);
        if (match) {
          devHash = match[1].toLowerCase();
        }
      }
    } catch {
      return null;
    } finally {
      if (fd !== null) {
        try {
          fs.closeSync(fd);
        } catch {
          // ignore close error
        }
      }
    }
  }

  const hasSourceMap = Boolean(sourceMapPath);
  if (devHash !== null) {
    return {
      devHash,
      sha256: null,
      mtimeMs: st.mtimeMs,
      size: st.size,
      hasSourceMap,
      mapKey: null,
    };
  }

  const sha256 = hashFileIfExists(filePath);
  if (sha256 === null) {
    return null;
  }
  let mapKey = null;
  if (sourceMapPath) {
    try {
      const mapSt = fs.statSync(sourceMapPath);
      if (mapSt.isFile()) {
        mapKey = `${mapSt.mtimeMs}:${mapSt.size}`;
      }
    } catch {
      mapKey = null;
    }
  }
  return {
    devHash: null,
    sha256,
    mtimeMs: st.mtimeMs,
    size: st.size,
    hasSourceMap,
    mapKey,
  };
}

function partFingerprintsEqual(prev, next) {
  if (!prev || !next) {
    return false;
  }
  if (prev.size !== next.size || prev.hasSourceMap !== next.hasSourceMap) {
    return false;
  }
  if (prev.devHash !== null || next.devHash !== null) {
    return prev.devHash !== null && prev.devHash === next.devHash;
  }
  return prev.sha256 !== null && prev.sha256 === next.sha256 && prev.mapKey === next.mapKey;
}

/**
 * Creates a bounded LRU cache of React Fast Refresh target inspections (and optionally raw file
 * text + SHA-256) keyed by canonical `(filePath, mtimeMs, size)` so rebuild boundary checks and
 * Vite `load()` do not read or tokenize unchanged emitted modules twice.
 */
export function createReactRefreshTargetCache(options = {}) {
  const maxEntries =
    typeof options.maxEntries === "number" && options.maxEntries > 0
      ? Math.floor(options.maxEntries)
      : DEFAULT_REFRESH_CACHE_MAX_ENTRIES;
  const maxRawBytes =
    typeof options.maxRawBytes === "number" && options.maxRawBytes >= 0
      ? Math.floor(options.maxRawBytes)
      : DEFAULT_REFRESH_CACHE_MAX_RAW_BYTES;
  const maxSingleRawBytes =
    typeof options.maxSingleRawBytes === "number" && options.maxSingleRawBytes >= 0
      ? Math.floor(options.maxSingleRawBytes)
      : DEFAULT_REFRESH_CACHE_MAX_SINGLE_RAW_BYTES;
  const inspect =
    typeof options.inspect === "function" ? options.inspect : inspectReactRefreshTargets;

  const entries = new Map();
  let cachedRawBytes = 0;

  function dropRawCode(entry) {
    if (entry && entry.rawCode !== null) {
      cachedRawBytes = Math.max(0, cachedRawBytes - entry.rawByteLength);
      entry.rawCode = null;
      entry.rawByteLength = 0;
    }
  }

  function deleteKey(key) {
    const existing = entries.get(key);
    if (!existing) {
      return;
    }
    dropRawCode(existing);
    entries.delete(key);
  }

  function touch(key, entry) {
    entries.delete(key);
    entries.set(key, entry);
  }

  function evictRawIfNeeded() {
    if (cachedRawBytes <= maxRawBytes) {
      return;
    }
    for (const entry of entries.values()) {
      if (cachedRawBytes <= maxRawBytes) {
        break;
      }
      dropRawCode(entry);
    }
  }

  function statFile(filePath) {
    try {
      const st = fs.statSync(filePath);
      if (!st.isFile()) {
        return null;
      }
      return { mtimeMs: st.mtimeMs, size: st.size };
    } catch {
      return null;
    }
  }

  function getMatching(filePath, stat = undefined) {
    const resolved = path.resolve(filePath);
    const st = stat === undefined ? statFile(resolved) : stat;
    if (!st) {
      deleteKey(resolved);
      return null;
    }
    const existing = entries.get(resolved);
    if (existing && existing.mtimeMs === st.mtimeMs && existing.size === st.size) {
      touch(resolved, existing);
      return existing;
    }
    if (existing) {
      deleteKey(resolved);
    }
    return null;
  }

  function store(filePath, stat, rawCode, targets, rawSha256 = null) {
    const resolved = path.resolve(filePath);
    deleteKey(resolved);
    while (entries.size >= maxEntries) {
      const oldestKey = entries.keys().next().value;
      if (oldestKey === undefined) {
        break;
      }
      deleteKey(oldestKey);
    }
    const canCacheRaw =
      typeof rawCode === "string" &&
      stat.size <= maxSingleRawBytes &&
      maxRawBytes > 0;
    const rawByteLength = canCacheRaw ? stat.size : 0;
    const entry = {
      mtimeMs: stat.mtimeMs,
      size: stat.size,
      targets,
      rawCode: canCacheRaw ? rawCode : null,
      rawByteLength,
      rawSha256,
    };
    entries.set(resolved, entry);
    cachedRawBytes += rawByteLength;
    evictRawIfNeeded();
    return entry;
  }

  function inspectFile(filePath) {
    const resolved = path.resolve(filePath);
    const st = statFile(resolved);
    if (!st) {
      deleteKey(resolved);
      return null;
    }
    const hit = getMatching(resolved, st);
    if (hit) {
      return hit;
    }
    let rawCode;
    try {
      rawCode = fs.readFileSync(resolved, "utf8");
    } catch {
      deleteKey(resolved);
      return null;
    }
    const rawSha256 = sha256Text(rawCode);
    const targets = inspect(rawCode, resolved);
    return store(resolved, st, rawCode, targets, rawSha256);
  }

  function inspectLoaded(filePath, code, stat = undefined) {
    const resolved = path.resolve(filePath);
    const st = stat === undefined ? statFile(resolved) : stat;
    if (st) {
      const hit = getMatching(resolved, st);
      if (hit) {
        return hit.targets;
      }
    }
    const targets = inspect(code, resolved);
    if (st) {
      store(resolved, st, null, targets, null);
    }
    return targets;
  }

  return {
    statFile,
    getMatching,
    inspectFile,
    inspectLoaded,
    invalidate(filePath) {
      if (typeof filePath === "string" && filePath.length > 0) {
        deleteKey(path.resolve(filePath));
      }
    },
    clear() {
      entries.clear();
      cachedRawBytes = 0;
    },
    get size() {
      return entries.size;
    },
  };
}

function hasExternalReactRefreshPlugin(plugins) {
  if (!Array.isArray(plugins)) {
    return false;
  }
  return plugins.some(
    (plugin) =>
      plugin &&
      typeof plugin.name === "string" &&
      (plugin.name === "vite:react-refresh" ||
        plugin.name === "vite:react-swc" ||
        plugin.name === "vite:react-babel" ||
        plugin.name.startsWith("vite:react-refresh"))
  );
}

function canResolveReactRefreshRuntime(searchDirs) {
  for (const dir of searchDirs) {
    if (!dir) {
      continue;
    }
    try {
      const req = createRequire(path.join(path.resolve(dir), "package.json"));
      req.resolve("react-refresh/runtime");
      return true;
    } catch {
      // keep trying fallback search dirs
    }
  }
  return false;
}

function searchForWorkspaceRoot(currentDir) {
  let dir = path.resolve(currentDir);
  while (true) {
    if (
      isExistingFile(path.join(dir, "pnpm-workspace.yaml")) ||
      isExistingFile(path.join(dir, "lerna.json")) ||
      isExistingDirectory(path.join(dir, ".git")) ||
      isExistingFile(path.join(dir, ".git"))
    ) {
      return dir;
    }
    const pkgPath = path.join(dir, "package.json");
    if (isExistingFile(pkgPath)) {
      try {
        const pkg = JSON.parse(fs.readFileSync(pkgPath, "utf8"));
        if (pkg && pkg.workspaces) {
          return dir;
        }
      } catch {
        // ignore invalid package.json
      }
    }
    const parent = path.dirname(dir);
    if (parent === dir) {
      return path.resolve(currentDir);
    }
    dir = parent;
  }
}

function resolveDiagnosticFile(fileRaw, baseDir) {
  const trimmed = fileRaw.trim();
  if (/^[A-Za-z]:[\\/]/.test(trimmed) || path.isAbsolute(trimmed)) {
    return trimmed;
  }
  return path.resolve(baseDir, trimmed);
}

function extractLocFromJsonObject(obj, baseDir) {
  if (!obj || typeof obj !== "object") {
    return null;
  }
  // rustc `--message-format=json` / compiler-message format
  if (Array.isArray(obj.spans) && obj.spans.length > 0) {
    const primary = obj.spans.find((s) => s && s.is_primary) ?? obj.spans[0];
    if (
      primary &&
      typeof primary.file_name === "string" &&
      primary.file_name.length > 0 &&
      typeof primary.line_start === "number"
    ) {
      return {
        file: resolveDiagnosticFile(primary.file_name, baseDir),
        line: primary.line_start,
        column: typeof primary.column_start === "number" ? primary.column_start : 1,
      };
    }
  }
  if (obj.message && typeof obj.message === "object") {
    const nested = extractLocFromJsonObject(obj.message, baseDir);
    if (nested) {
      return nested;
    }
  }
  // mires-link structured JSON diagnostics: { file|path, line, column|col } or nested { location|span }
  for (const candidate of [obj, obj.location, obj.span]) {
    if (!candidate || typeof candidate !== "object") {
      continue;
    }
    const fileField =
      typeof candidate.file === "string"
        ? candidate.file
        : typeof candidate.path === "string"
          ? candidate.path
          : typeof candidate.file_name === "string"
            ? candidate.file_name
            : null;
    const lineField =
      typeof candidate.line === "number"
        ? candidate.line
        : typeof candidate.line_start === "number"
          ? candidate.line_start
          : null;
    if (fileField && fileField.trim().length > 0 && lineField !== null) {
      const colField =
        typeof candidate.column === "number"
          ? candidate.column
          : typeof candidate.col === "number"
            ? candidate.col
            : typeof candidate.column_start === "number"
              ? candidate.column_start
              : 1;
      return {
        file: resolveDiagnosticFile(fileField, baseDir),
        line: lineField,
        column: colField,
      };
    }
  }
  if (Array.isArray(obj.diagnostics)) {
    for (const diag of obj.diagnostics) {
      const found = extractLocFromJsonObject(diag, baseDir);
      if (found) {
        return found;
      }
    }
  }
  return null;
}

export function extractErrorLocation(message, baseDir = process.cwd()) {
  if (typeof message !== "string" || message.length === 0) {
    return null;
  }

  // 1. Structured JSON lines (rustc JSON or mires-link JSON diagnostics).
  for (const rawLine of message.split(/\r?\n/)) {
    const trimmed = rawLine.trim();
    if (trimmed.startsWith("{") && trimmed.endsWith("}")) {
      try {
        const parsed = JSON.parse(trimmed);
        const loc = extractLocFromJsonObject(parsed, baseDir);
        if (loc) {
          return loc;
        }
      } catch {
        // not valid JSON; continue
      }
    }
  }

  // 2. rustc span arrow (`--> path/to/file.rs:12:5`, Windows drive letters supported).
  const rustcMatch = /-->\s+(.+?):(\d+):(\d+)/.exec(message);
  if (rustcMatch) {
    return {
      file: resolveDiagnosticFile(rustcMatch[1], baseDir),
      line: Number(rustcMatch[2]),
      column: Number(rustcMatch[3]),
    };
  }

  // 3. mires-link / generic `file.rs:line[:col]` diagnostic location.
  const genericMatch =
    /(?:^|[\s(`'"])((?:[A-Za-z]:[\\/])?[^\s:`'"<>|]+?\.(?:rs|toml|mjs|js|ts|tsx|jsx)):(\d+)(?::(\d+))?(?=$|[\s:),`'"])/.exec(
      message
    );
  if (genericMatch) {
    return {
      file: resolveDiagnosticFile(genericMatch[1], baseDir),
      line: Number(genericMatch[2]),
      column: genericMatch[3] ? Number(genericMatch[3]) : 1,
    };
  }

  return null;
}

function buildViteErrorPayload(err, baseDir) {
  const message = err instanceof Error ? err.message : String(err);
  const stack = err instanceof Error && err.stack ? err.stack : "";
  const loc = extractErrorLocation(message, baseDir);
  return {
    message,
    stack,
    plugin: "vite-plugin-mires",
    ...(loc ? { loc } : {}),
  };
}

export {
  extractMiresComponentFactories,
  extractModuleExports,
  extractReactComponentExports,
  renderVirtualDtsShim,
  runCargoMiresBuild,
  wrapWithReactRefresh,
};

/**
 * Vite plugin that compiles a Rust crate via `cargo mires build --message-format=json`,
 * resolves `virtual:mires` and `virtual:mires/<chunk>` to emitted ESM artifacts, auto-generates
 * `mires-env.d.ts`, composes Rust source maps, leaves external npm imports to Vite, and supports
 * React Fast Refresh HMR and live rebuilds in dev mode.
 */
export function miresPlugin(options = {}) {
  const session = createMiresBuildSession(options, {
    label: "vite-plugin-mires",
    defaultProfile: "dev",
    trackDepSnapshots: false,
  });
  const reactRefreshMode = normalizeReactRefreshOption(options.reactRefresh, "vite-plugin-mires");
  const refreshRuntimeId = normalizeRefreshRuntimeId(options.refreshRuntimeId, "vite-plugin-mires");
  const debounceMs =
    typeof options.debounceMs === "number" && options.debounceMs >= 0
      ? options.debounceMs
      : DEFAULT_DEBOUNCE_MS;
  const refreshTargetCache = createReactRefreshTargetCache();

  let isServe = false;
  let commandResolved = false;
  let refreshProvider = "external"; // "external" | "builtin" | "none"
  let ownsRefreshPreamble = true;
  let warnedMissingRefreshProvider = false;
  let addedToWatcher = new Set();
  let clientModuleMeta = new Map();
  let ssrLoadedPaths = new Set();
  let runtimeDigests = null;
  let partFingerprints = null;
  let nonPartDigests = null;
  let devServer = null;
  let debounceTimer = null;
  let rebuildPending = false;
  let activeRebuild = false;

  function inspectFileRefreshMeta(filePath) {
    const entry = refreshTargetCache.inspectFile(filePath);
    return entry ? entry.targets : null;
  }

  function isReactRefreshActive() {
    if (!isServe || reactRefreshMode === false) {
      return false;
    }
    if (reactRefreshMode === true) {
      return true;
    }
    let usesReactJsx = false;
    for (const specifier of session.getExternalImports()) {
      if (REACT_JSX_RUNTIMES.has(specifier)) {
        usesReactJsx = true;
        break;
      }
    }
    if (!usesReactJsx) {
      return false;
    }
    if (refreshProvider === "none") {
      if (!warnedMissingRefreshProvider) {
        warnedMissingRefreshProvider = true;
        const msg =
          "[vite-plugin-mires] React JSX runtime detected, but neither `@vitejs/plugin-react` nor `react-refresh` is installed; falling back to live reload. Install `@vitejs/plugin-react` for stateful React Fast Refresh HMR.";
        if (devServer?.config?.logger?.warn) {
          devServer.config.logger.warn(msg);
        } else {
          console.warn(msg);
        }
      }
      return false;
    }
    return true;
  }

  function syncServerWatcher() {
    if (!devServer || !devServer.watcher || typeof devServer.watcher.add !== "function") {
      return;
    }
    const toAdd = [];
    for (const dep of session.getWatchedExactPaths()) {
      if (!addedToWatcher.has(dep)) {
        addedToWatcher.add(dep);
        toAdd.push(dep);
      }
    }
    if (toAdd.length > 0) {
      devServer.watcher.add(toAdd);
    }
  }

  function snapshotRuntimeDigests() {
    const digests = new Map();
    for (const [filePath, entry] of session.getEmittedFiles().entries()) {
      if (entry.kind === "runtime") {
        digests.set(filePath, hashFileIfExists(filePath));
      }
    }
    return digests;
  }

  function diffDigestMaps(prevDigests, nextDigests) {
    const changedPaths = new Set();
    if (prevDigests === null) {
      for (const filePath of nextDigests.keys()) {
        changedPaths.add(filePath);
      }
      return { changed: changedPaths.size > 0, changedPaths };
    }
    for (const [filePath, prevHash] of prevDigests.entries()) {
      if (!nextDigests.has(filePath) || nextDigests.get(filePath) !== prevHash) {
        changedPaths.add(filePath);
      }
    }
    for (const [filePath, nextHash] of nextDigests.entries()) {
      if (!prevDigests.has(filePath) || prevDigests.get(filePath) !== nextHash) {
        changedPaths.add(filePath);
      }
    }
    return { changed: changedPaths.size > 0, changedPaths };
  }

  function snapshotNonPartDigests() {
    const digests = new Map();
    for (const [filePath, entry] of session.getEmittedFiles().entries()) {
      if (entry.kind !== "runtime" && !isPartsModulePath(filePath)) {
        // Inspect through `refreshTargetCache` so rebuild digest checks, boundary checks, and
        // Vite `load()` share a single disk read and single tokenization pass per rebuilt module.
        const inspected = refreshTargetCache.inspectFile(filePath);
        digests.set(filePath, inspected ? inspected.rawSha256 : null);
      }
    }
    return digests;
  }

  function snapshotPartFingerprints() {
    const fingerprints = new Map();
    for (const [filePath, entry] of session.getEmittedFiles().entries()) {
      if (entry.kind !== "runtime" && isPartsModulePath(filePath)) {
        fingerprints.set(filePath, fingerprintPartFile(filePath, entry.sourceMap));
      }
    }
    return fingerprints;
  }

  function diffPartFingerprints(prevFingerprints, nextFingerprints) {
    const changedPaths = new Set();
    if (prevFingerprints === null) {
      for (const filePath of nextFingerprints.keys()) {
        changedPaths.add(filePath);
      }
      return { changed: changedPaths.size > 0, changedPaths };
    }
    for (const [filePath, prevFp] of prevFingerprints.entries()) {
      if (
        !nextFingerprints.has(filePath) ||
        !partFingerprintsEqual(prevFp, nextFingerprints.get(filePath))
      ) {
        changedPaths.add(filePath);
      }
    }
    for (const [filePath, nextFp] of nextFingerprints.entries()) {
      if (
        !prevFingerprints.has(filePath) ||
        !partFingerprintsEqual(prevFingerprints.get(filePath), nextFp)
      ) {
        changedPaths.add(filePath);
      }
    }
    return { changed: changedPaths.size > 0, changedPaths };
  }

  function isEmittedOutputFile(filePath) {
    if (typeof filePath !== "string" || filePath.length === 0) {
      return false;
    }
    const resolved = path.resolve(stripQuery(filePath));
    const real = tryRealpath(resolved);
    const candidates = real && real !== resolved ? [resolved, real] : [resolved];
    const emitted = session.getEmittedFiles();
    const outDir = session.getOutDir();
    const realOutDir = outDir ? tryRealpath(outDir) : null;
    const shimPath = session.getGeneratedDtsShimPath();
    const realShimPath = shimPath ? tryRealpath(shimPath) : null;

    for (const candidate of candidates) {
      if (emitted.has(candidate)) {
        return true;
      }
      if (outDir && isPathInsideDir(candidate, outDir)) {
        return true;
      }
      if (realOutDir && isPathInsideDir(candidate, realOutDir)) {
        return true;
      }
      if (shimPath && (candidate === shimPath || (realShimPath && candidate === realShimPath))) {
        return true;
      }
    }
    return false;
  }

  async function executeBuild() {
    const prevRuntimeDigests = runtimeDigests;
    const prevPartFingerprints = partFingerprints;
    const prevNonPartDigests = nonPartDigests;
    const res = await session.build();
    const nextRuntimeDigests = snapshotRuntimeDigests();
    runtimeDigests = nextRuntimeDigests;
    const runtimeDiff = diffDigestMaps(prevRuntimeDigests, nextRuntimeDigests);
    const nextPartFingerprints = snapshotPartFingerprints();
    partFingerprints = nextPartFingerprints;
    const partDiff = diffPartFingerprints(prevPartFingerprints, nextPartFingerprints);

    // Evict cached Refresh target inspections for any non-.parts emitted file, changed/removed
    // .parts/*.mjs file, or changed runtime file BEFORE snapshotting non-part digests so
    // same-ms/same-size rewrites never hit stale data while keeping a single disk read per module.
    const shouldEvictRefreshCache = (filePath, entry) => {
      if (!entry) {
        return true;
      }
      if (entry.kind === "runtime") {
        return runtimeDiff.changedPaths.has(filePath);
      }
      if (isPartsModulePath(filePath)) {
        return partDiff.changedPaths.has(filePath);
      }
      return true;
    };
    const currentEmitted = session.getEmittedFiles();
    for (const filePath of res.prevEmitted) {
      if (shouldEvictRefreshCache(filePath, currentEmitted.get(filePath))) {
        refreshTargetCache.invalidate(filePath);
      }
    }
    for (const [filePath, entry] of currentEmitted.entries()) {
      if (shouldEvictRefreshCache(filePath, entry)) {
        refreshTargetCache.invalidate(filePath);
      }
    }

    const nextNonPartDigests = snapshotNonPartDigests();
    nonPartDigests = nextNonPartDigests;
    const nonPartDiff = diffDigestMaps(prevNonPartDigests, nextNonPartDigests);

    syncServerWatcher();
    return { ...res, runtimeDiff, partDiff, nonPartDiff };
  }

  function clearDebounceTimer() {
    if (debounceTimer !== null) {
      clearTimeout(debounceTimer);
      debounceTimer = null;
    }
  }

  function collectServerModuleGraphs(server) {
    const graphs = [];
    const seen = new Set();
    const pushGraph = (graph, isServerEnv) => {
      if (!graph || seen.has(graph)) {
        return;
      }
      seen.add(graph);
      graphs.push({ graph, isServerEnv });
    };

    pushGraph(server?.moduleGraph, false);
    if (server?.environments && typeof server.environments === "object") {
      for (const [envName, env] of Object.entries(server.environments)) {
        const isServerEnv =
          env?.config?.consumer === "server" ||
          envName === "ssr" ||
          envName === "server";
        pushGraph(env?.moduleGraph, isServerEnv);
      }
    }
    return graphs;
  }

  function invalidateViteModules(server, ids, timestamp = Date.now()) {
    const graphs = collectServerModuleGraphs(server);
    const invalidated = new Set();
    const serverEnvNodes = new Set();
    const nodeToGraph = new WeakMap();
    if (graphs.length === 0) {
      return { invalidated, serverEnvNodes, nodeToGraph };
    }

    for (const { graph, isServerEnv } of graphs) {
      const graphInvalidated = new Set();
      const invalidateNode = (mod) => {
        if (!mod) {
          return;
        }
        if (isServerEnv) {
          serverEnvNodes.add(mod);
        }
        if (graphInvalidated.has(mod)) {
          return;
        }
        graphInvalidated.add(mod);
        invalidated.add(mod);
        nodeToGraph.set(mod, graph);
        if (typeof graph.invalidateModule === "function") {
          graph.invalidateModule(mod, undefined, timestamp, true);
        }
      };

      for (const id of ids) {
        if (typeof graph.getModuleById === "function") {
          invalidateNode(graph.getModuleById(id));
        }
        if (typeof graph.getModulesByFile === "function") {
          const byFile = graph.getModulesByFile(id);
          if (byFile) {
            for (const mod of byFile) {
              invalidateNode(mod);
            }
          }
        }
      }
    }

    return { invalidated, serverEnvNodes, nodeToGraph };
  }

  function invalidateModuleNodes(server, nodes, timestamp, nodeToGraph = null) {
    const graphs = collectServerModuleGraphs(server);
    for (const mod of nodes) {
      const ownerGraph = nodeToGraph?.get(mod);
      if (ownerGraph && typeof ownerGraph.invalidateModule === "function") {
        ownerGraph.invalidateModule(mod, undefined, timestamp, true);
        continue;
      }
      if (typeof mod?.id !== "string" || mod.id.length === 0) {
        continue;
      }
      for (const { graph } of graphs) {
        if (typeof graph.invalidateModule !== "function" || typeof graph.getModuleById !== "function") {
          continue;
        }
        const owned = graph.getModuleById(mod.id);
        if (owned) {
          graph.invalidateModule(owned, undefined, timestamp, true);
        }
      }
    }
  }

  function getCanonicalModulePaths(mod) {
    const paths = [];
    if (!mod || typeof mod !== "object") {
      return paths;
    }
    if (typeof mod.file === "string" && mod.file.length > 0) {
      paths.push(path.resolve(stripQuery(mod.file)));
    }
    if (
      typeof mod.id === "string" &&
      mod.id.length > 0 &&
      mod.id !== session.virtualId &&
      !mod.id.startsWith(session.virtualChunkPrefix)
    ) {
      const resolvedId = path.resolve(stripQuery(mod.id));
      if (!paths.includes(resolvedId)) {
        paths.push(resolvedId);
      }
    }
    return paths;
  }

  function getEmittedEntryForModuleNode(mod) {
    const emitted = session.getEmittedFiles();
    for (const candidate of getCanonicalModulePaths(mod)) {
      const entry = emitted.get(candidate);
      if (entry) {
        return entry;
      }
    }
    return null;
  }

  function isVirtualAliasNode(mod) {
    return (
      Boolean(mod) &&
      typeof mod.id === "string" &&
      (mod.id === session.virtualId || mod.id.startsWith(session.virtualChunkPrefix))
    );
  }

  function isSsrOnlyModuleNode(mod, serverEnvNodes = null) {
    if (!mod || typeof mod !== "object") {
      return false;
    }
    const paths = getCanonicalModulePaths(mod);
    if (serverEnvNodes && serverEnvNodes.has(mod)) {
      return !paths.some((p) => clientModuleMeta.has(p));
    }
    if (mod.transformResult === null && mod.ssrTransformResult != null) {
      return true;
    }
    for (const candidate of paths) {
      if (!clientModuleMeta.has(candidate) && ssrLoadedPaths.has(candidate)) {
        return true;
      }
    }
    return false;
  }

  function isServerEnvShadowNode(mod, serverEnvNodes) {
    if (!serverEnvNodes || !serverEnvNodes.has(mod)) {
      return false;
    }
    const paths = getCanonicalModulePaths(mod);
    return paths.some((p) => clientModuleMeta.has(p));
  }

  function isRefreshBoundaryModuleNode(mod, changedPaths, serverEnvNodes) {
    if (
      isSsrOnlyModuleNode(mod, serverEnvNodes) ||
      isServerEnvShadowNode(mod, serverEnvNodes)
    ) {
      return false;
    }
    const entry = getEmittedEntryForModuleNode(mod);
    if (!entry || entry.refreshEligible !== true) {
      return false;
    }
    if (!clientModuleMeta.has(entry.path)) {
      const meta = inspectFileRefreshMeta(entry.path);
      return Boolean(meta && meta.hasTargets && !meta.hasNonComponentExports);
    }
    const prevMeta = clientModuleMeta.get(entry.path);
    if (!prevMeta.wrapped) {
      return false;
    }
    // Fail closed if the newly rebuilt module no longer defines/registers React components.
    const nextMeta = inspectFileRefreshMeta(entry.path);
    if (!nextMeta || !nextMeta.hasTargets) {
      return false;
    }
    // Pure-component modules remain self-accepting React Fast Refresh boundaries.
    if (!prevMeta.hasNonComponentExports && !nextMeta.hasNonComponentExports) {
      return true;
    }
    // Single-file mixed modules (exporting components alongside loaders/actions/helpers):
    // allow Fast Refresh ONLY when every non-component export's transitive non-component
    // declaration fingerprint is byte-for-byte unchanged (e.g. editing only a React component).
    // Whenever any non-component export is added, removed, or edited (e.g. a Rust route loader),
    // return false so HMR propagates through Vite's importer graph or reloads cleanly.
    if (prevMeta.hasLocalNonComponentExports || nextMeta.hasLocalNonComponentExports) {
      if (
        prevMeta.hasOpaqueNonComponentExports ||
        nextMeta.hasOpaqueNonComponentExports ||
        !nonComponentFingerprintsEqual(
          prevMeta.nonComponentFingerprints,
          nextMeta.nonComponentFingerprints
        )
      ) {
        return false;
      }
      if (prevMeta.nonComponentParts.size === 0 && nextMeta.nonComponentParts.size === 0) {
        return true;
      }
    }
    // Mixed `.parts/` barrel: allow Fast Refresh ONLY when the barrel itself did not change,
    // none of its non-component `.parts/` changed, and every changed file is a pure-component `.parts/`.
    if (changedPaths.has(entry.path)) {
      return false;
    }
    for (const partPath of prevMeta.nonComponentParts) {
      if (changedPaths.has(partPath)) {
        return false;
      }
    }
    for (const partPath of nextMeta.nonComponentParts) {
      if (changedPaths.has(partPath)) {
        return false;
      }
    }
    for (const changedPath of changedPaths) {
      if (!isPartsModulePath(changedPath)) {
        return false;
      }
      const changedMeta = inspectFileRefreshMeta(changedPath);
      if (!changedMeta || !changedMeta.hasTargets || changedMeta.hasNonComponentExports) {
        return false;
      }
    }
    return true;
  }

  function isCoveredByRefreshBoundaries(
    startMod,
    invalidatedNodes,
    boundaryNodes,
    changedPaths,
    serverEnvNodes,
    externalBoundaryNodes,
    externalIntermediateNodes,
    nodeToGraph = null
  ) {
    const ownerGraph = nodeToGraph?.get(startMod) ?? null;
    if (isServerEnvShadowNode(startMod, serverEnvNodes)) {
      return true;
    }
    if (isSsrOnlyModuleNode(startMod, serverEnvNodes)) {
      // Unchanged SSR-only chunks preserve client Fast Refresh; changed SSR-only chunks
      // (such as edited Rust server loaders) must NOT be silently swallowed as covered.
      const paths = getCanonicalModulePaths(startMod);
      return !paths.some((p) => changedPaths.has(p));
    }
    const entry = getEmittedEntryForModuleNode(startMod);
    const hasImporters =
      Boolean(startMod) &&
      startMod.importers != null &&
      typeof startMod.importers[Symbol.iterator] === "function";

    if (!hasImporters) {
      if (!entry) {
        return false;
      }
      // Minimal unit-test moduleGraph mocks omit `.importers`; keep shared/local-asset modules
      // covered when at least one refresh boundary is updating, but fail closed on unwrapped entries.
      if (entry.refreshEligible === false && entry.kind !== "runtime") {
        return boundaryNodes.size > 0;
      }
      return false;
    }

    if (!entry) {
      // A non-.parts emitted module was removed from the build; fail closed to full-reload.
      const paths = getCanonicalModulePaths(startMod);
      if (paths.length === 0 || !paths.every((p) => isPartsModulePath(p))) {
        return false;
      }
    }

    const visited = new Set([startMod]);
    const stack = [];
    let hadAnyImporter = false;
    let hadClientImporter = false;
    for (const imp of startMod.importers) {
      hadAnyImporter = true;
      if (
        isSsrOnlyModuleNode(imp, serverEnvNodes) ||
        isServerEnvShadowNode(imp, serverEnvNodes)
      ) {
        continue;
      }
      hadClientImporter = true;
      stack.push(imp);
    }
    if (hadAnyImporter && !hadClientImporter) {
      const paths = getCanonicalModulePaths(startMod);
      return !paths.some((p) => changedPaths.has(p));
    }
    if (!hadClientImporter) {
      return false;
    }

    let reachedBoundary = false;
    while (stack.length > 0) {
      const current = stack.pop();
      if (!current || visited.has(current)) {
        continue;
      }
      visited.add(current);
      if (boundaryNodes.has(current)) {
        reachedBoundary = true;
        continue;
      }
      if (!invalidatedNodes.has(current)) {
        // Propagate into external Vite HMR boundaries (such as React Router v7's route modules
        // with `isSelfAccepting === true`) so route loaders automatically revalidate; fail closed
        // to full-reload when propagation escapes into non-accepting entrypoints.
        if (current.isSelfAccepting === true) {
          externalBoundaryNodes.add(current);
          if (ownerGraph && nodeToGraph) {
            nodeToGraph.set(current, ownerGraph);
          }
          reachedBoundary = true;
          continue;
        }
        if (
          !current.importers ||
          typeof current.importers[Symbol.iterator] !== "function"
        ) {
          return false;
        }
        let hasClientParent = false;
        for (const imp of current.importers) {
          if (
            isSsrOnlyModuleNode(imp, serverEnvNodes) ||
            isServerEnvShadowNode(imp, serverEnvNodes)
          ) {
            continue;
          }
          hasClientParent = true;
          if (!visited.has(imp)) {
            stack.push(imp);
          }
        }
        if (!hasClientParent) {
          return false;
        }
        externalIntermediateNodes.add(current);
        if (ownerGraph && nodeToGraph) {
          nodeToGraph.set(current, ownerGraph);
        }
        continue;
      }
      if (
        !current.importers ||
        typeof current.importers[Symbol.iterator] !== "function"
      ) {
        return false;
      }
      let hasClientParent = false;
      for (const imp of current.importers) {
        if (
          isSsrOnlyModuleNode(imp, serverEnvNodes) ||
          isServerEnvShadowNode(imp, serverEnvNodes)
        ) {
          continue;
        }
        hasClientParent = true;
        if (!visited.has(imp)) {
          stack.push(imp);
        }
      }
      if (!hasClientParent) {
        return false;
      }
    }

    return reachedBoundary;
  }

  function collectHmrUpdates(boundaryNodes, timestamp) {
    const updates = [];
    const seenPaths = new Set();
    for (const mod of boundaryNodes) {
      const updatePath = typeof mod.url === "string" && mod.url.length > 0 ? mod.url : mod.id;
      if (typeof updatePath !== "string" || updatePath.length === 0 || seenPaths.has(updatePath)) {
        continue;
      }
      seenPaths.add(updatePath);
      updates.push({
        type: "js-update",
        timestamp,
        path: updatePath,
        acceptedPath: updatePath,
      });
    }
    return updates;
  }

  async function triggerDevRebuild() {
    const owner = devServer;
    if (!owner) {
      return;
    }
    if (activeRebuild) {
      rebuildPending = true;
      return;
    }

    activeRebuild = true;
    try {
      do {
        rebuildPending = false;
        try {
          const { prevEmitted, runtimeDiff, partDiff, nonPartDiff } = await executeBuild();
          if (devServer !== owner) {
            return;
          }
          const currentEmitted = session.getEmittedFiles();
          const changedPaths = new Set([
            ...runtimeDiff.changedPaths,
            ...partDiff.changedPaths,
            ...nonPartDiff.changedPaths,
          ]);
          const allChangedAreParts =
            changedPaths.size > 0 &&
            !runtimeDiff.changed &&
            nonPartDiff.changedPaths.size === 0 &&
            partDiff.changedPaths.size > 0;
          const onlyPureComponentPartsChanged =
            allChangedAreParts &&
            Array.from(partDiff.changedPaths).every((filePath) => {
              const meta = inspectFileRefreshMeta(filePath);
              return Boolean(meta && meta.hasTargets && !meta.hasNonComponentExports);
            });

          const isUnchangedMixedPartsBarrel = (filePath) => {
            if (nonPartDiff.changedPaths.has(filePath)) {
              return false;
            }
            const meta = clientModuleMeta.get(filePath) ?? inspectFileRefreshMeta(filePath);
            return Boolean(
              meta &&
                meta.hasNonComponentExports &&
                meta.nonComponentParts instanceof Set &&
                meta.nonComponentParts.size > 0 &&
                !meta.hasLocalNonComponentExports
            );
          };

          const buildInvalidateSet = (skipUnchangedMixedBarrels) => {
            const primaryProgram = session.getReport()?.program
              ? path.resolve(session.getReport().program)
              : null;
            const ids = new Set();
            if (
              !(
                skipUnchangedMixedBarrels &&
                primaryProgram &&
                isUnchangedMixedPartsBarrel(primaryProgram)
              )
            ) {
              ids.add(session.virtualId);
            }
            // Keep byte-identical runtime modules (`shared.runtime.mjs`, `runtime_file`,
            // `.parts/runtime.mjs`) and unchanged `.parts/*.mjs` partition modules cached so Vite
            // and the browser only re-fetch and re-evaluate dirty partitions; invalidate and
            // full-reload whenever any runtime file changes. When only pure-component `.parts/`
            // changed, also keep unchanged mixed `.parts/` barrels cached so non-component exports
            // (e.g. route loaders) are not needlessly invalidated.
            for (const filePath of prevEmitted) {
              const entry = currentEmitted.get(filePath);
              if (entry && entry.kind === "runtime" && !runtimeDiff.changedPaths.has(filePath)) {
                continue;
              }
              if (
                entry &&
                entry.kind !== "runtime" &&
                isPartsModulePath(filePath) &&
                !partDiff.changedPaths.has(filePath)
              ) {
                continue;
              }
              if (
                skipUnchangedMixedBarrels &&
                entry &&
                entry.kind !== "runtime" &&
                !isPartsModulePath(filePath) &&
                isUnchangedMixedPartsBarrel(filePath)
              ) {
                continue;
              }
              ids.add(filePath);
            }
            for (const [filePath, entry] of currentEmitted.entries()) {
              if (entry.kind === "runtime" && !runtimeDiff.changedPaths.has(filePath)) {
                continue;
              }
              if (
                entry.kind !== "runtime" &&
                isPartsModulePath(filePath) &&
                !partDiff.changedPaths.has(filePath)
              ) {
                continue;
              }
              if (
                skipUnchangedMixedBarrels &&
                entry.kind !== "runtime" &&
                !isPartsModulePath(filePath) &&
                isUnchangedMixedPartsBarrel(filePath)
              ) {
                continue;
              }
              ids.add(filePath);
            }
            for (const runtimePath of runtimeDiff.changedPaths) {
              ids.add(runtimePath);
            }
            for (const [chunkName, chunk] of session.getChunksByName().entries()) {
              if (chunk.kind === "shared") {
                continue;
              }
              if (
                skipUnchangedMixedBarrels &&
                chunk.path &&
                isUnchangedMixedPartsBarrel(path.resolve(chunk.path))
              ) {
                continue;
              }
              ids.add(`${session.virtualChunkPrefix}${chunkName}`);
            }
            return ids;
          };

          const timestamp = Date.now();
          let invalidation = invalidateViteModules(
            owner,
            buildInvalidateSet(onlyPureComponentPartsChanged),
            timestamp
          );
          if (onlyPureComponentPartsChanged && invalidation.invalidated.size === 0) {
            invalidation = invalidateViteModules(owner, buildInvalidateSet(false), timestamp);
          }
          const { invalidated: invalidatedNodes, serverEnvNodes, nodeToGraph } = invalidation;

          const reactRefreshEnabled = isReactRefreshActive() && !runtimeDiff.changed;
          const boundaryDecisions = new Map();
          const isBoundaryCached = (mod) => {
            if (boundaryDecisions.has(mod)) {
              return boundaryDecisions.get(mod);
            }
            const res = isRefreshBoundaryModuleNode(mod, changedPaths, serverEnvNodes);
            boundaryDecisions.set(mod, res);
            return res;
          };

          // Propagate invalidation upward from any dirty non-boundary `.parts/*.mjs` module
          // through emitted `.parts/*.mjs` importers, stopping at the first Refresh boundary (or
          // leaving propagation to fail closed when reaching a non-Mires importer).
          const propQueue = [];
          for (const mod of invalidatedNodes) {
            const entry = getEmittedEntryForModuleNode(mod);
            const paths = getCanonicalModulePaths(mod);
            const isPartMod =
              (entry && isPartsModulePath(entry.path)) ||
              (paths.length > 0 && paths.every((p) => isPartsModulePath(p)));
            if (!isPartMod) {
              continue;
            }
            if (reactRefreshEnabled && isBoundaryCached(mod)) {
              continue;
            }
            propQueue.push(mod);
          }
          while (propQueue.length > 0) {
            const current = propQueue.pop();
            if (
              !current ||
              !current.importers ||
              typeof current.importers[Symbol.iterator] !== "function"
            ) {
              continue;
            }
            const ownerGraph = nodeToGraph.get(current) ?? null;
            for (const imp of current.importers) {
              if (!imp || invalidatedNodes.has(imp)) {
                continue;
              }
              const impEntry = getEmittedEntryForModuleNode(imp);
              if (!impEntry || impEntry.kind === "runtime" || !isPartsModulePath(impEntry.path)) {
                continue;
              }
              invalidatedNodes.add(imp);
              if (ownerGraph) {
                nodeToGraph.set(imp, ownerGraph);
              }
              invalidateModuleNodes(owner, [imp], timestamp, nodeToGraph);
              if (!(reactRefreshEnabled && isBoundaryCached(imp))) {
                propQueue.push(imp);
              }
            }
          }

          const sendWs =
            typeof owner.ws?.send === "function"
              ? (payload) => owner.ws.send(payload)
              : typeof owner.hot?.send === "function"
                ? (payload) => owner.hot.send(payload)
                : null;
          if (devServer === owner && sendWs) {
            let hmrUpdates = [];
            if (reactRefreshEnabled && invalidatedNodes.size > 0) {
              const boundaryNodes = new Set();
              const externalBoundaryNodes = new Set();
              const externalIntermediateNodes = new Set();
              for (const mod of invalidatedNodes) {
                if (isBoundaryCached(mod)) {
                  boundaryNodes.add(mod);
                }
              }
              let allCovered = true;
              for (const mod of invalidatedNodes) {
                if (
                  boundaryNodes.has(mod) ||
                  isVirtualAliasNode(mod) ||
                  isServerEnvShadowNode(mod, serverEnvNodes)
                ) {
                  continue;
                }
                if (
                  !isCoveredByRefreshBoundaries(
                    mod,
                    invalidatedNodes,
                    boundaryNodes,
                    changedPaths,
                    serverEnvNodes,
                    externalBoundaryNodes,
                    externalIntermediateNodes,
                    nodeToGraph
                  )
                ) {
                  allCovered = false;
                  break;
                }
              }
              if (allCovered && (boundaryNodes.size > 0 || externalBoundaryNodes.size > 0)) {
                if (externalIntermediateNodes.size > 0 || externalBoundaryNodes.size > 0) {
                  invalidateModuleNodes(
                    owner,
                    new Set([...externalIntermediateNodes, ...externalBoundaryNodes]),
                    timestamp,
                    nodeToGraph
                  );
                }
                hmrUpdates = collectHmrUpdates(
                  new Set([...boundaryNodes, ...externalBoundaryNodes]),
                  timestamp
                );
              }
            }
            if (hmrUpdates.length > 0) {
              sendWs({
                type: "update",
                updates: hmrUpdates,
              });
            } else {
              sendWs({ type: "full-reload", path: "*" });
            }
          }
        } catch (err) {
          if (devServer !== owner) {
            return;
          }
          const baseDir = session.getCrateDir();
          const errPayload = buildViteErrorPayload(err, baseDir);
          if (owner.config?.logger?.error) {
            owner.config.logger.error(`[vite-plugin-mires] ${errPayload.message}`);
          } else {
            console.error(`[vite-plugin-mires] ${errPayload.message}`);
          }
          if (devServer === owner && owner.ws && typeof owner.ws.send === "function") {
            owner.ws.send({
              type: "error",
              err: errPayload,
            });
          }
        }
      } while (rebuildPending && devServer === owner);
    } finally {
      activeRebuild = false;
      if (rebuildPending && devServer && devServer !== owner) {
        queueMicrotask(() => {
          void triggerDevRebuild();
        });
      }
    }
  }

  function scheduleDevRebuild(changedPath) {
    if (!session.isTrackedRustInput(changedPath)) {
      return;
    }
    clearDebounceTimer();
    debounceTimer = setTimeout(() => {
      debounceTimer = null;
      void triggerDevRebuild();
    }, debounceMs);
  }

  return {
    name: "vite-plugin-mires",
    // Resolve relative imports against the crate before Vite picks up copies in target/mires.
    enforce: "pre",

    config(userConfig) {
      const viteRoot =
        typeof userConfig?.root === "string" && userConfig.root.trim().length > 0
          ? path.resolve(userConfig.root)
          : process.cwd();
      const baseRoot = options.projectRoot ? path.resolve(options.projectRoot) : viteRoot;
      const crateDirAbs = resolveCrateDir(options, baseRoot);
      const extraAllow = [crateDirAbs, path.join(crateDirAbs, "target")];
      const watchIgnored = [];
      const effectiveOutDir = resolveEffectiveOutDir(options, crateDirAbs);
      if (effectiveOutDir) {
        extraAllow.push(effectiveOutDir);
        watchIgnored.push(`${toGlobPrefix(effectiveOutDir)}/**`);
        const realEffectiveOutDir = tryRealpath(effectiveOutDir);
        if (realEffectiveOutDir && realEffectiveOutDir !== effectiveOutDir) {
          watchIgnored.push(`${toGlobPrefix(realEffectiveOutDir)}/**`);
        }
      }
      if (typeof options.targetDir === "string" && options.targetDir.trim().length > 0) {
        const targetDirAbs = resolveFrom(crateDirAbs, options.targetDir.trim());
        extraAllow.push(targetDirAbs);
        const targetMiresDir = path.join(targetDirAbs, "mires");
        watchIgnored.push(`${toGlobPrefix(targetMiresDir)}/**`);
        const realTargetMiresDir = tryRealpath(targetMiresDir);
        if (realTargetMiresDir && realTargetMiresDir !== targetMiresDir) {
          watchIgnored.push(`${toGlobPrefix(realTargetMiresDir)}/**`);
        }
      }
      watchIgnored.push(`${toGlobPrefix(path.join(crateDirAbs, "target", "mires"))}/**`);
      watchIgnored.push("**/target/mires/**");

      const serverPatch = {
        watch: {
          ignored: mergeWatchIgnored(userConfig?.server?.watch?.ignored, watchIgnored),
        },
      };
      const existingAllow = userConfig?.server?.fs?.allow;
      if (Array.isArray(existingAllow)) {
        serverPatch.fs = {
          allow: Array.from(new Set([...existingAllow, ...extraAllow])),
        };
      } else if (extraAllow.some((dir) => !isPathInsideDir(dir, viteRoot))) {
        const workspaceRoot = searchForWorkspaceRoot(viteRoot);
        serverPatch.fs = {
          allow: Array.from(new Set([workspaceRoot, viteRoot, ...extraAllow])),
        };
      }
      return { server: serverPatch };
    },

    configResolved(config) {
      commandResolved = true;
      isServe = config.command === "serve";
      if (!options.projectRoot && typeof config.root === "string" && config.root.trim().length > 0) {
        session.setProjectRoot(config.root);
      }
      session.setProfile(config.command === "build" ? "release-speed" : "dev");

      if (!isServe || reactRefreshMode === false) {
        refreshProvider = "none";
        ownsRefreshPreamble = false;
      } else if (!Array.isArray(config.plugins)) {
        // Minimal unit-test configs without `plugins` preserve default external-runtime behavior.
        refreshProvider = "external";
        ownsRefreshPreamble = true;
      } else if (hasExternalReactRefreshPlugin(config.plugins)) {
        refreshProvider = "external";
        // Defer preamble injection to `@vitejs/plugin-react` / SWC unless the caller requested a
        // custom refresh runtime ID that the external plugin does not serve.
        ownsRefreshPreamble = refreshRuntimeId !== DEFAULT_REFRESH_RUNTIME_ID;
      } else if (
        refreshRuntimeId === DEFAULT_REFRESH_RUNTIME_ID &&
        canResolveReactRefreshRuntime([
          config.root,
          options.projectRoot,
          session.getCrateDir(),
          process.cwd(),
        ])
      ) {
        refreshProvider = "builtin";
        ownsRefreshPreamble = true;
      } else if (refreshRuntimeId !== DEFAULT_REFRESH_RUNTIME_ID) {
        // Custom refresh runtime ID supplied explicitly by the user.
        refreshProvider = "external";
        ownsRefreshPreamble = true;
      } else {
        refreshProvider = "none";
        ownsRefreshPreamble = false;
      }
    },

    transformIndexHtml(html) {
      if (!isReactRefreshActive() || !ownsRefreshPreamble) {
        return html;
      }
      if (typeof html !== "string" || html.includes("$RefreshReg$")) {
        return html;
      }
      const scriptTag = buildReactRefreshPreambleScript(refreshRuntimeId);
      const headOpenMatch = /<head\b[^>]*>/i.exec(html);
      if (headOpenMatch) {
        const insertPos = headOpenMatch.index + headOpenMatch[0].length;
        return `${html.slice(0, insertPos)}\n${scriptTag}${html.slice(insertPos)}`;
      }
      const headCloseMatch = /<\/head>/i.exec(html);
      if (headCloseMatch) {
        const insertPos = headCloseMatch.index;
        return `${html.slice(0, insertPos)}${scriptTag}\n${html.slice(insertPos)}`;
      }
      return `${scriptTag}\n${html}`;
    },

    async buildStart() {
      const owner = devServer;
      try {
        const { report: built } = await executeBuild();
        if (owner && devServer !== owner) {
          return;
        }
        if (typeof this?.addWatchFile === "function") {
          for (const dep of built.dep_files) {
            this.addWatchFile(dep);
          }
        }
      } catch (err) {
        if (!isServe) {
          throw err;
        }
        if (owner && devServer !== owner) {
          return;
        }
        if (!devServer) {
          throw err;
        }
        // Seed fallback watchers on dev startup failure so fixing the `.rs` error triggers a rebuild
        // instead of leaving the dev server permanently stuck.
        session.seedFallbackWatchPaths();
        syncServerWatcher();
        const baseDir = session.getCrateDir();
        const errPayload = buildViteErrorPayload(err, baseDir);
        if (devServer.config?.logger?.error) {
          devServer.config.logger.error(`[vite-plugin-mires] ${errPayload.message}`);
        } else {
          console.error(`[vite-plugin-mires] ${errPayload.message}`);
        }
        if (devServer.ws && typeof devServer.ws.send === "function") {
          devServer.ws.send({
            type: "error",
            err: errPayload,
          });
        }
      }
    },

    async resolveId(source, importer, resolveOptions) {
      if (refreshProvider === "builtin" && source === refreshRuntimeId) {
        return VIRTUAL_BUILTIN_REFRESH_ID;
      }
      const hadReport = Boolean(session.getReport());
      const resolved = await session.resolveId(source, importer);
      if (!hadReport && session.getReport()) {
        runtimeDigests = snapshotRuntimeDigests();
        partFingerprints = snapshotPartFingerprints();
        nonPartDigests = snapshotNonPartDigests();
        syncServerWatcher();
      }
      if (resolved) {
        return resolved;
      }
      if (typeof this?.resolve === "function" && session.shouldReanchorBareImport(source, importer)) {
        if (session.canResolveBareInCrate(source, importer)) {
          const nativeResolved = await this.resolve(source, importer, {
            ...(resolveOptions ?? {}),
            skipSelf: true,
          });
          if (nativeResolved) {
            return nativeResolved;
          }
        }
        const anchor = session.getResolveAnchorPath();
        if (anchor) {
          return this.resolve(source, anchor, {
            ...(resolveOptions ?? {}),
            skipSelf: true,
          });
        }
      }
      return null;
    },

    async load(id, loadOptions) {
      if (refreshProvider === "builtin" && id === VIRTUAL_BUILTIN_REFRESH_ID) {
        return [
          'import RefreshRuntime from "react-refresh/runtime";',
          "export const injectIntoGlobalHook = RefreshRuntime.injectIntoGlobalHook;",
          "export const register = RefreshRuntime.register;",
          "export const performReactRefresh = RefreshRuntime.performReactRefresh;",
          "export const createSignatureFunctionForTransform = RefreshRuntime.createSignatureFunctionForTransform;",
          "export default RefreshRuntime;",
          "",
        ].join("\n");
      }
      const cleanId = path.resolve(stripQuery(id));
      const emittedEntry = session.getEmittedFiles().get(cleanId);
      if (!emittedEntry) {
        return null;
      }

      const fileStat = refreshTargetCache.statFile(emittedEntry.path);
      const cached = fileStat ? refreshTargetCache.getMatching(emittedEntry.path, fileStat) : null;
      const loaded = await session.loadModule(
        id,
        cached && typeof cached.rawCode === "string" ? { rawCode: cached.rawCode } : undefined
      );
      if (!loaded) {
        return null;
      }

      const isSsr =
        loadOptions?.ssr === true || this?.environment?.config?.consumer === "server";
      let code = loaded.code;
      if (isSsr) {
        ssrLoadedPaths.add(loaded.entry.path);
      } else if (isReactRefreshActive() && loaded.entry.refreshEligible === true) {
        const meta = cached
          ? cached.targets
          : refreshTargetCache.inspectLoaded(loaded.entry.path, code, fileStat);
        if (meta.hasTargets) {
          code = wrapWithReactRefresh(code, loaded.entry.path, {
            refreshRuntimeId,
            components: meta.components,
            nonComponentExports: meta.nonComponentExports,
            hasOpaqueNonComponentExports: meta.hasOpaqueNonComponentExports,
            componentFactories: meta.componentFactories,
            nonComponentFingerprints: meta.nonComponentFingerprints,
          });
          clientModuleMeta.set(loaded.entry.path, {
            wrapped: true,
            hasTargets: true,
            hasNonComponentExports: meta.hasNonComponentExports,
            hasOpaqueNonComponentExports: meta.hasOpaqueNonComponentExports,
            nonComponentParts: meta.nonComponentParts,
            hasLocalNonComponentExports: meta.hasLocalNonComponentExports,
            nonComponentFingerprints: meta.nonComponentFingerprints,
          });
        } else {
          clientModuleMeta.set(loaded.entry.path, {
            wrapped: false,
            hasTargets: false,
            hasNonComponentExports: meta.hasNonComponentExports,
            hasOpaqueNonComponentExports: meta.hasOpaqueNonComponentExports,
            nonComponentParts: meta.nonComponentParts,
            hasLocalNonComponentExports: meta.hasLocalNonComponentExports,
            nonComponentFingerprints: meta.nonComponentFingerprints,
          });
        }
      } else {
        clientModuleMeta.set(loaded.entry.path, {
          wrapped: false,
          hasTargets: false,
          hasNonComponentExports: true,
          hasOpaqueNonComponentExports: true,
          nonComponentParts: new Set(),
          hasLocalNonComponentExports: true,
          nonComponentFingerprints: null,
        });
      }
      return { code, map: loaded.map };
    },

    handleHotUpdate(ctx) {
      if (isEmittedOutputFile(ctx?.file)) {
        return [];
      }
      return undefined;
    },

    configureServer(server) {
      if (!commandResolved) {
        isServe = true;
      }
      devServer = server;
      rebuildPending = false;
      addedToWatcher = new Set();
      clientModuleMeta = new Map();
      ssrLoadedPaths = new Set();
      refreshTargetCache.clear();
      session.seedFallbackWatchPaths();
      session.startDevDaemon();
      syncServerWatcher();

      if (server.watcher && typeof server.watcher.on === "function") {
        server.watcher.on("change", scheduleDevRebuild);
        server.watcher.on("add", scheduleDevRebuild);
        server.watcher.on("unlink", scheduleDevRebuild);
      }

      if (server.httpServer && typeof server.httpServer.once === "function") {
        server.httpServer.once("close", () => {
          clearDebounceTimer();
          session.stopDevDaemon();
          if (devServer === server) {
            devServer = null;
            rebuildPending = false;
          }
        });
      }
    },

    closeWatcher() {
      clearDebounceTimer();
      refreshTargetCache.clear();
      session.stopDevDaemon();
      devServer = null;
      rebuildPending = false;
    },

    closeBundle() {
      clearDebounceTimer();
      if (!isServe) {
        session.stopDevDaemon();
      }
    },
  };
}

export const miresVitePlugin = miresPlugin;
export default miresPlugin;
