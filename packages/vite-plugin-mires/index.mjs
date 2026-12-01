import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

const DEFAULT_VIRTUAL_ID = "virtual:mires";
const DEFAULT_DEBOUNCE_MS = 100;

function stripQuery(id) {
  const idx = id.indexOf("?");
  return idx === -1 ? id : id.slice(0, idx);
}

function normalizeVirtualId(raw) {
  const id = (raw ?? DEFAULT_VIRTUAL_ID).trim();
  if (!id) {
    throw new Error("vite-plugin-mires: `virtualId` must be a non-empty string");
  }
  return id.endsWith("/") ? id.slice(0, -1) : id;
}

function resolveFrom(baseDir, targetPath) {
  return path.isAbsolute(targetPath) ? path.normalize(targetPath) : path.resolve(baseDir, targetPath);
}

function stripSourceMappingUrl(code) {
  const trimmed = code.replace(/[\r\n]+$/, "");
  const lastNewline = trimmed.lastIndexOf("\n");
  const lastLine = lastNewline === -1 ? trimmed : trimmed.slice(lastNewline + 1);
  if (/^\/\/[#@]\s*sourceMappingURL=.+$/.test(lastLine)) {
    if (lastNewline === -1) {
      return "";
    }
    return `${trimmed.slice(0, lastNewline).replace(/\r$/, "")}\n`;
  }
  return code;
}

function isPathInsideDir(filePath, dirPath) {
  if (!dirPath) {
    return false;
  }
  const rel = path.relative(dirPath, filePath);
  return rel === "" || (!rel.startsWith("..") && !path.isAbsolute(rel));
}

function parseJsonOutput(stdout) {
  const trimmed = stdout.trim();
  if (!trimmed) {
    throw new Error("cargo-mires build produced empty stdout (expected --message-format=json report)");
  }
  try {
    return JSON.parse(trimmed);
  } catch {
    // Fall back to scanning from the end for the final JSON line in case Cargo/build scripts
    // wrote informational lines to stdout before cargo-mires emitted its report.
    const lines = trimmed.split(/\r?\n/);
    for (let i = lines.length - 1; i >= 0; i -= 1) {
      const line = lines[i].trim();
      if (line.startsWith("{") && line.endsWith("}")) {
        try {
          return JSON.parse(line);
        } catch {
          // keep scanning
        }
      }
    }
    const snippet = trimmed.length > 240 ? `${trimmed.slice(0, 240)}...` : trimmed;
    throw new Error(
      `Failed to parse JSON build report from \`cargo mires build --message-format=json\`: ${snippet}`
    );
  }
}

function validateBuildReport(raw) {
  const parsed = typeof raw === "string" ? parseJsonOutput(raw) : raw;
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new Error("Invalid cargo-mires build report: expected a JSON object");
  }
  if (typeof parsed.program !== "string" || parsed.program.trim().length === 0) {
    throw new Error('Invalid cargo-mires build report: missing non-empty string field "program"');
  }
  if (parsed.chunks !== undefined) {
    if (!Array.isArray(parsed.chunks)) {
      throw new Error('Invalid cargo-mires build report: field "chunks" must be an array');
    }
    for (const chunk of parsed.chunks) {
      if (
        !chunk ||
        typeof chunk !== "object" ||
        typeof chunk.name !== "string" ||
        chunk.name.length === 0 ||
        typeof chunk.path !== "string" ||
        chunk.path.length === 0
      ) {
        throw new Error(
          'Invalid cargo-mires build report: each chunk must have non-empty string "name" and "path"'
        );
      }
    }
  }
  if (parsed.dep_files !== undefined) {
    if (!Array.isArray(parsed.dep_files) || !parsed.dep_files.every((f) => typeof f === "string")) {
      throw new Error('Invalid cargo-mires build report: field "dep_files" must be a string array');
    }
  }
  if (parsed.external_imports !== undefined) {
    if (
      !Array.isArray(parsed.external_imports) ||
      !parsed.external_imports.every((s) => typeof s === "string")
    ) {
      throw new Error(
        'Invalid cargo-mires build report: field "external_imports" must be a string array'
      );
    }
  }

  return {
    ...parsed,
    source_map: parsed.source_map ?? null,
    dts: parsed.dts ?? null,
    runtime_file: parsed.runtime_file ?? null,
    package_json: parsed.package_json ?? null,
    manifest_path: parsed.manifest_path ?? null,
    manifest: parsed.manifest ?? null,
    chunks: parsed.chunks ?? [],
    external_imports: parsed.external_imports ?? [],
    dep_files: parsed.dep_files ?? [],
  };
}

function buildCargoMiresArgs(options, profile) {
  const crateDir = options.crateDir ? path.resolve(options.crateDir) : process.cwd();
  const args = ["build", "--message-format", "json", "--format", "esm"];

  if (options.manifestPath) {
    args.push("--manifest-path", resolveFrom(crateDir, options.manifestPath));
  }
  if (options.package) {
    args.push("--package", options.package);
  }
  if (options.outDir) {
    args.push("--out-dir", resolveFrom(crateDir, options.outDir));
  }
  if (profile) {
    args.push("--profile", profile);
  }
  if (options.emitDts === false) {
    args.push("--no-dts");
  } else {
    args.push("--dts");
  }
  if (options.sourceMap === false) {
    args.push("--no-source-map");
  } else {
    args.push("--source-map");
  }
  if (options.runtime) {
    args.push("--runtime", options.runtime);
  }
  if (options.shimModule) {
    args.push("--shim-module", options.shimModule);
  }
  if (options.discoverChunks) {
    args.push("--discover-chunks", options.discoverChunks);
  }
  if (options.sharedChunk) {
    args.push("--shared-chunk", options.sharedChunk);
  }
  if (options.targetDir) {
    args.push("--target-dir", resolveFrom(crateDir, options.targetDir));
  }
  if (options.miresRoot) {
    args.push("--mires-root", resolveFrom(crateDir, options.miresRoot));
  }
  if (Array.isArray(options.cfgs)) {
    for (const cfg of options.cfgs) {
      args.push("--cfg", cfg);
    }
  }
  if (Array.isArray(options.extraArgs) && options.extraArgs.length > 0) {
    args.push(...options.extraArgs);
  }

  return args;
}

function spawnCapture(command, args, cwd) {
  return new Promise((resolve, reject) => {
    const child = spawn(command, args, {
      cwd,
      stdio: ["ignore", "pipe", "pipe"],
      windowsHide: true,
    });
    let stdout = "";
    let stderr = "";

    child.stdout.setEncoding("utf8");
    child.stderr.setEncoding("utf8");
    child.stdout.on("data", (chunk) => {
      stdout += chunk;
    });
    child.stderr.on("data", (chunk) => {
      stderr += chunk;
    });
    child.on("error", (err) => {
      reject(err);
    });
    child.on("close", (code, signal) => {
      resolve({ code, signal, stdout, stderr });
    });
  });
}

/**
 * Runs `cargo-mires build --message-format=json` (falling back to `cargo mires` when
 * `cargoMiresBin` is not explicitly configured and `cargo-mires` is absent from PATH)
 * and returns the parsed build report matching `cargo-mires/src/build.rs`.
 */
export async function runCargoMiresBuild(options = {}) {
  const cwd = options.crateDir ? path.resolve(options.crateDir) : process.cwd();
  const profile = options.profile ?? "dev";
  const buildArgs = buildCargoMiresArgs(options, profile);

  let command;
  let fullArgs;
  let allowCargoFallback = false;

  if (options.cargoMiresBin === undefined) {
    command = "cargo-mires";
    fullArgs = buildArgs;
    allowCargoFallback = true;
  } else if (Array.isArray(options.cargoMiresBin)) {
    if (options.cargoMiresBin.length === 0 || typeof options.cargoMiresBin[0] !== "string") {
      throw new Error("vite-plugin-mires: `cargoMiresBin` array must start with a command string");
    }
    command = options.cargoMiresBin[0];
    fullArgs = [...options.cargoMiresBin.slice(1), ...buildArgs];
  } else if (typeof options.cargoMiresBin === "string" && options.cargoMiresBin.trim().length > 0) {
    command = options.cargoMiresBin;
    fullArgs = buildArgs;
  } else {
    throw new Error("vite-plugin-mires: `cargoMiresBin` must be a non-empty string or string array");
  }

  if (typeof options.execBuild === "function") {
    const raw = await options.execBuild({
      command,
      args: fullArgs,
      cwd,
      profile,
      options,
    });
    return validateBuildReport(raw);
  }

  let result;
  let invokedCommand = command;
  let invokedArgs = fullArgs;
  try {
    result = await spawnCapture(command, fullArgs, cwd);
  } catch (err) {
    if (allowCargoFallback && err && err.code === "ENOENT") {
      invokedCommand = "cargo";
      invokedArgs = ["mires", ...buildArgs];
      result = await spawnCapture(invokedCommand, invokedArgs, cwd);
    } else {
      throw new Error(
        `Failed to execute \`${command}\`: ${err instanceof Error ? err.message : String(err)}`
      );
    }
  }

  if (result.code !== 0) {
    const detail = (result.stderr || result.stdout || "").trim();
    const exitDesc = result.signal ? `signal ${result.signal}` : `exit code ${result.code}`;
    throw new Error(
      `\`${invokedCommand} ${invokedArgs.join(" ")}\` failed (${exitDesc})${detail ? `:\n${detail}` : ""}`
    );
  }

  return validateBuildReport(result.stdout);
}

function indexEmittedFiles(report) {
  const emitted = new Map();
  const programPath = path.resolve(report.program);
  emitted.set(programPath, {
    path: programPath,
    sourceMap: report.source_map ? path.resolve(report.source_map) : null,
  });

  const chunksByName = new Map();
  for (const chunk of report.chunks) {
    const chunkPath = path.resolve(chunk.path);
    const chunkMap = chunk.source_map ? path.resolve(chunk.source_map) : null;
    chunksByName.set(chunk.name, { ...chunk, path: chunkPath, source_map: chunkMap });
    emitted.set(chunkPath, {
      path: chunkPath,
      sourceMap: chunkMap,
    });
  }

  if (report.runtime_file) {
    const runtimePath = path.resolve(report.runtime_file);
    if (!emitted.has(runtimePath)) {
      emitted.set(runtimePath, {
        path: runtimePath,
        sourceMap: null,
      });
    }
  }

  // Also index extra emitted JS chunks (such as `shared.mjs`) listed in the linker artifact manifest.
  if (
    report.out_dir &&
    report.manifest &&
    typeof report.manifest === "object" &&
    report.manifest.artifacts &&
    typeof report.manifest.artifacts === "object"
  ) {
    const outDir = path.resolve(report.out_dir);
    for (const [relName, artifact] of Object.entries(report.manifest.artifacts)) {
      if (!/\.(?:m?js)$/.test(relName)) {
        continue;
      }
      const absPath = path.resolve(outDir, relName);
      if (!emitted.has(absPath)) {
        const relMap =
          artifact && typeof artifact === "object" && typeof artifact.source_map === "string"
            ? path.resolve(outDir, artifact.source_map)
            : null;
        emitted.set(absPath, {
          path: absPath,
          sourceMap: relMap,
        });
      }
    }
  }

  return { programPath, emitted, chunksByName };
}

function classifyDepFiles(depFiles) {
  const exactPaths = new Set();
  const dirPaths = new Set();

  for (const dep of depFiles) {
    const resolved = path.resolve(dep);
    exactPaths.add(resolved);
    try {
      if (fs.statSync(resolved).isDirectory()) {
        dirPaths.add(resolved);
      }
    } catch {
      // File or directory may not exist in mocked test environments; exact match still works.
    }
  }

  return { exactPaths, dirPaths };
}

/**
 * Vite plugin that compiles a Rust crate via `cargo mires build --message-format=json`,
 * resolves `virtual:mires` and `virtual:mires/<chunk>` to emitted ESM artifacts, composes
 * Rust source maps, leaves external npm imports to Vite, and triggers live rebuilds in dev mode.
 */
export function miresPlugin(options = {}) {
  const virtualId = normalizeVirtualId(options.virtualId);
  const virtualChunkPrefix = `${virtualId}/`;
  const pinnedProfile = options.profile;
  const sourceMapEnabled = options.sourceMap !== false;
  const debounceMs =
    typeof options.debounceMs === "number" && options.debounceMs >= 0
      ? options.debounceMs
      : DEFAULT_DEBOUNCE_MS;

  let resolvedProfile = pinnedProfile ?? "dev";
  let report = null;
  let programPath = null;
  let outDirPath = null;
  let emittedFiles = new Map();
  let chunksByName = new Map();
  let externalImports = new Set();
  let watchedExactPaths = new Set();
  let watchedDirPaths = new Set();
  let addedToWatcher = new Set();

  let devServer = null;
  let debounceTimer = null;
  let activeBuildPromise = null;
  let rebuildPending = false;

  function syncServerWatcher() {
    if (!devServer || !devServer.watcher || typeof devServer.watcher.add !== "function") {
      return;
    }
    const toAdd = [];
    for (const dep of watchedExactPaths) {
      if (!addedToWatcher.has(dep)) {
        addedToWatcher.add(dep);
        toAdd.push(dep);
      }
    }
    if (toAdd.length > 0) {
      devServer.watcher.add(toAdd);
    }
  }

  function applyReport(nextReport) {
    const prevEmitted = new Set(emittedFiles.keys());
    const indexed = indexEmittedFiles(nextReport);
    report = nextReport;
    programPath = indexed.programPath;
    outDirPath = nextReport.out_dir ? path.resolve(nextReport.out_dir) : path.dirname(programPath);
    emittedFiles = indexed.emitted;
    chunksByName = indexed.chunksByName;
    externalImports = new Set(nextReport.external_imports);

    const classified = classifyDepFiles(nextReport.dep_files);
    watchedExactPaths = classified.exactPaths;
    watchedDirPaths = classified.dirPaths;
    syncServerWatcher();

    return prevEmitted;
  }

  async function executeBuild() {
    if (activeBuildPromise) {
      return activeBuildPromise;
    }
    activeBuildPromise = (async () => {
      const nextReport = await runCargoMiresBuild({
        ...options,
        profile: resolvedProfile,
      });
      const prevEmitted = applyReport(nextReport);
      return { report: nextReport, prevEmitted };
    })();

    try {
      return await activeBuildPromise;
    } finally {
      activeBuildPromise = null;
    }
  }

  function clearDebounceTimer() {
    if (debounceTimer !== null) {
      clearTimeout(debounceTimer);
      debounceTimer = null;
    }
  }

  function isTrackedRustInput(filePath) {
    if (!filePath) {
      return false;
    }
    const resolved = path.resolve(filePath);
    if (outDirPath && isPathInsideDir(resolved, outDirPath)) {
      return false;
    }
    if (watchedExactPaths.has(resolved)) {
      return true;
    }
    const base = path.basename(resolved);
    if (resolved.endsWith(".rs") || base === "Cargo.toml" || base === "Cargo.lock") {
      for (const dir of watchedDirPaths) {
        if (isPathInsideDir(resolved, dir)) {
          return true;
        }
      }
    }
    return false;
  }

  function invalidateViteModules(server, ids) {
    const graph = server.moduleGraph;
    if (!graph) {
      return;
    }
    const invalidated = new Set();
    const invalidateNode = (mod) => {
      if (!mod || invalidated.has(mod)) {
        return;
      }
      invalidated.add(mod);
      if (typeof graph.invalidateModule === "function") {
        graph.invalidateModule(mod);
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

  async function triggerDevRebuild() {
    if (!devServer) {
      return;
    }
    if (activeBuildPromise) {
      rebuildPending = true;
      return;
    }

    do {
      rebuildPending = false;
      try {
        const { prevEmitted } = await executeBuild();
        const idsToInvalidate = new Set([virtualId, ...prevEmitted, ...emittedFiles.keys()]);
        for (const chunkName of chunksByName.keys()) {
          idsToInvalidate.add(`${virtualChunkPrefix}${chunkName}`);
        }
        invalidateViteModules(devServer, idsToInvalidate);
        if (devServer.ws && typeof devServer.ws.send === "function") {
          devServer.ws.send({ type: "full-reload", path: "*" });
        }
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        const stack = err instanceof Error && err.stack ? err.stack : "";
        if (devServer.config?.logger?.error) {
          devServer.config.logger.error(`[vite-plugin-mires] ${message}`);
        } else {
          console.error(`[vite-plugin-mires] ${message}`);
        }
        if (devServer.ws && typeof devServer.ws.send === "function") {
          devServer.ws.send({
            type: "error",
            err: { message, stack },
          });
        }
      }
    } while (rebuildPending && devServer);
  }

  function scheduleDevRebuild(changedPath) {
    if (!isTrackedRustInput(changedPath)) {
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

    configResolved(config) {
      if (!pinnedProfile) {
        resolvedProfile = config.command === "build" ? "release-size" : "dev";
      }
    },

    async buildStart() {
      const { report: built } = await executeBuild();
      if (typeof this?.addWatchFile === "function") {
        for (const dep of built.dep_files) {
          this.addWatchFile(dep);
        }
      }
    },

    async resolveId(source, importer) {
      if (source === virtualId || source.startsWith(virtualChunkPrefix)) {
        if (!report) {
          await executeBuild();
        }
        if (source === virtualId) {
          return programPath;
        }
        const chunkName = source.slice(virtualChunkPrefix.length);
        const chunk = chunksByName.get(chunkName);
        if (!chunk) {
          const available = Array.from(chunksByName.keys());
          const suffix = available.length > 0 ? available.join(", ") : "none";
          throw new Error(
            `vite-plugin-mires: unknown chunk "${chunkName}" requested via "${source}" (available chunks: ${suffix})`
          );
        }
        return chunk.path;
      }

      if (externalImports.has(source)) {
        return null;
      }

      // Resolve relative local chunk/shim imports emitted inside the Mires output directory
      // directly to their tracked artifact paths while leaving external npm specifiers untouched.
      if (importer && (source.startsWith("./") || source.startsWith("../"))) {
        const cleanImporter = path.resolve(stripQuery(importer));
        if (emittedFiles.has(cleanImporter)) {
          const candidate = path.resolve(path.dirname(cleanImporter), source);
          if (emittedFiles.has(candidate)) {
            return candidate;
          }
        }
      }

      return null;
    },

    async load(id) {
      const cleanId = path.resolve(stripQuery(id));
      const entry = emittedFiles.get(cleanId);
      if (!entry) {
        return null;
      }

      const code = await fs.promises.readFile(entry.path, "utf8");
      if (!sourceMapEnabled) {
        return {
          code: stripSourceMappingUrl(code),
          map: null,
        };
      }

      const candidateMapPath = entry.sourceMap ?? `${entry.path}.map`;
      if (fs.existsSync(candidateMapPath)) {
        const rawMap = await fs.promises.readFile(candidateMapPath, "utf8");
        let parsedMap;
        try {
          parsedMap = JSON.parse(rawMap);
        } catch (err) {
          throw new Error(
            `vite-plugin-mires: failed to parse source map "${candidateMapPath}": ${
              err instanceof Error ? err.message : String(err)
            }`
          );
        }
        return {
          code: stripSourceMappingUrl(code),
          map: parsedMap,
        };
      }

      return {
        code,
        map: null,
      };
    },

    configureServer(server) {
      devServer = server;
      addedToWatcher = new Set();
      syncServerWatcher();

      if (server.watcher && typeof server.watcher.on === "function") {
        server.watcher.on("change", scheduleDevRebuild);
        server.watcher.on("add", scheduleDevRebuild);
        server.watcher.on("unlink", scheduleDevRebuild);
      }

      if (server.httpServer && typeof server.httpServer.once === "function") {
        server.httpServer.once("close", () => {
          clearDebounceTimer();
          devServer = null;
        });
      }
    },

    closeBundle() {
      clearDebounceTimer();
    },
  };
}

export default miresPlugin;
