import { createRequire } from "node:module";
import path from "node:path";

import {
  createMiresBuildSession,
  renderVirtualDtsShim,
  runCargoMiresBuild,
  stripQuery,
} from "./core.mjs";
import {
  buildReactRefreshPreambleScript,
  DEFAULT_REFRESH_RUNTIME_ID,
  extractMiresComponentFactories,
  extractReactComponentExports,
  normalizeReactRefreshOption,
  normalizeRefreshRuntimeId,
  REACT_JSX_RUNTIMES,
  wrapWithReactRefresh,
} from "./react-refresh.mjs";

const DEFAULT_DEBOUNCE_MS = 100;
const VIRTUAL_BUILTIN_REFRESH_ID = "\0mires:react-refresh-runtime";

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

export {
  extractMiresComponentFactories,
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
  });
  const reactRefreshMode = normalizeReactRefreshOption(options.reactRefresh, "vite-plugin-mires");
  const refreshRuntimeId = normalizeRefreshRuntimeId(options.refreshRuntimeId, "vite-plugin-mires");
  const debounceMs =
    typeof options.debounceMs === "number" && options.debounceMs >= 0
      ? options.debounceMs
      : DEFAULT_DEBOUNCE_MS;

  let isServe = false;
  let commandResolved = false;
  let refreshProvider = "external"; // "external" | "builtin" | "none"
  let warnedMissingRefreshProvider = false;
  let addedToWatcher = new Set();
  let devServer = null;
  let debounceTimer = null;
  let rebuildPending = false;
  let activeRebuild = false;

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

  async function executeBuild() {
    const res = await session.build();
    syncServerWatcher();
    return res;
  }

  function clearDebounceTimer() {
    if (debounceTimer !== null) {
      clearTimeout(debounceTimer);
      debounceTimer = null;
    }
  }

  function invalidateViteModules(server, ids, timestamp = Date.now()) {
    const graph = server.moduleGraph;
    const invalidated = new Set();
    if (!graph) {
      return invalidated;
    }
    const invalidateNode = (mod) => {
      if (!mod || invalidated.has(mod)) {
        return;
      }
      invalidated.add(mod);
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

    return invalidated;
  }

  function isRefreshEligibleModuleNode(mod) {
    if (!mod || typeof mod !== "object") {
      return false;
    }
    const candidates = [];
    if (typeof mod.file === "string" && mod.file.length > 0) {
      candidates.push(path.resolve(stripQuery(mod.file)));
    }
    if (
      typeof mod.id === "string" &&
      mod.id.length > 0 &&
      mod.id !== session.virtualId &&
      !mod.id.startsWith(session.virtualChunkPrefix)
    ) {
      candidates.push(path.resolve(stripQuery(mod.id)));
    }
    const emitted = session.getEmittedFiles();
    for (const candidate of candidates) {
      const entry = emitted.get(candidate);
      if (entry && entry.refreshEligible === true) {
        return true;
      }
    }
    return false;
  }

  function collectHmrUpdates(invalidatedNodes, timestamp) {
    const updates = [];
    const seenPaths = new Set();
    for (const mod of invalidatedNodes) {
      if (!isRefreshEligibleModuleNode(mod)) {
        continue;
      }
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
    if (!devServer) {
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
          const { prevEmitted } = await executeBuild();
          const idsToInvalidate = new Set([
            session.virtualId,
            ...prevEmitted,
            ...session.getEmittedFiles().keys(),
          ]);
          for (const chunkName of session.getChunksByName().keys()) {
            idsToInvalidate.add(`${session.virtualChunkPrefix}${chunkName}`);
          }
          const timestamp = Date.now();
          const invalidatedNodes = invalidateViteModules(devServer, idsToInvalidate, timestamp);
          if (devServer.ws && typeof devServer.ws.send === "function") {
            const hmrUpdates = isReactRefreshActive()
              ? collectHmrUpdates(invalidatedNodes, timestamp)
              : [];
            if (hmrUpdates.length > 0) {
              devServer.ws.send({
                type: "update",
                updates: hmrUpdates,
              });
            } else {
              devServer.ws.send({ type: "full-reload", path: "*" });
            }
          }
        } catch (err) {
          const message = err instanceof Error ? err.message : String(err);
          const stack = err instanceof Error && err.stack ? err.stack : "";
          const locMatch = /-->\s+([^:\n]+):(\d+):(\d+)/.exec(message);
          const errPayload = {
            message,
            stack,
            plugin: "vite-plugin-mires",
            ...(locMatch
              ? {
                  loc: {
                    file: path.resolve(options.crateDir ? path.resolve(options.crateDir) : process.cwd(), locMatch[1].trim()),
                    line: Number(locMatch[2]),
                    column: Number(locMatch[3]),
                  },
                }
              : {}),
          };
          if (devServer.config?.logger?.error) {
            devServer.config.logger.error(`[vite-plugin-mires] ${message}`);
          } else {
            console.error(`[vite-plugin-mires] ${message}`);
          }
          if (devServer.ws && typeof devServer.ws.send === "function") {
            devServer.ws.send({
              type: "error",
              err: errPayload,
            });
          }
        }
      } while (rebuildPending && devServer);
    } finally {
      activeRebuild = false;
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

    config(userConfig) {
      const crateDirAbs = options.crateDir ? path.resolve(options.crateDir) : process.cwd();
      const extraAllow = [crateDirAbs, path.join(crateDirAbs, "target")];
      if (options.outDir) {
        extraAllow.push(path.resolve(crateDirAbs, options.outDir));
      }
      const existingAllow = userConfig?.server?.fs?.allow;
      if (Array.isArray(existingAllow)) {
        return {
          server: {
            fs: {
              allow: Array.from(new Set([...existingAllow, ...extraAllow])),
            },
          },
        };
      }
      return undefined;
    },

    configResolved(config) {
      commandResolved = true;
      isServe = config.command === "serve";
      if (typeof config.root === "string" && config.root.trim().length > 0) {
        session.setProjectRoot(config.root);
      }
      session.setProfile(config.command === "build" ? "release-speed" : "dev");

      if (!isServe || reactRefreshMode === false) {
        refreshProvider = "none";
      } else if (!Array.isArray(config.plugins)) {
        // Minimal unit-test configs without `plugins` preserve default external-runtime behavior.
        refreshProvider = "external";
      } else if (hasExternalReactRefreshPlugin(config.plugins)) {
        refreshProvider = "external";
      } else if (
        refreshRuntimeId === DEFAULT_REFRESH_RUNTIME_ID &&
        canResolveReactRefreshRuntime([
          config.root,
          options.projectRoot,
          options.crateDir,
          process.cwd(),
        ])
      ) {
        refreshProvider = "builtin";
      } else if (refreshRuntimeId !== DEFAULT_REFRESH_RUNTIME_ID) {
        // Custom refresh runtime ID supplied explicitly by the user.
        refreshProvider = "external";
      } else {
        refreshProvider = "none";
      }
    },

    transformIndexHtml(html) {
      if (!isReactRefreshActive()) {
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
      try {
        const { report: built } = await executeBuild();
        if (typeof this?.addWatchFile === "function") {
          for (const dep of built.dep_files) {
            this.addWatchFile(dep);
          }
        }
      } catch (err) {
        if (!isServe || !devServer) {
          throw err;
        }
        // Seed fallback watchers on dev startup failure so fixing the `.rs` error triggers a rebuild
        // instead of leaving the dev server permanently stuck.
        session.seedFallbackWatchPaths();
        syncServerWatcher();
        const message = err instanceof Error ? err.message : String(err);
        if (devServer.config?.logger?.error) {
          devServer.config.logger.error(`[vite-plugin-mires] ${message}`);
        } else {
          console.error(`[vite-plugin-mires] ${message}`);
        }
        if (devServer.ws && typeof devServer.ws.send === "function") {
          devServer.ws.send({
            type: "error",
            err: { message, stack: err instanceof Error && err.stack ? err.stack : "", plugin: "vite-plugin-mires" },
          });
        }
      }
    },

    async resolveId(source, importer) {
      if (refreshProvider === "builtin" && source === refreshRuntimeId) {
        return VIRTUAL_BUILTIN_REFRESH_ID;
      }
      return session.resolveId(source, importer);
    },

    async load(id) {
      if (refreshProvider === "builtin" && id === VIRTUAL_BUILTIN_REFRESH_ID) {
        return [
          'import RefreshRuntime from "react-refresh/runtime";',
          "export const injectIntoGlobalHook = RefreshRuntime.injectIntoGlobalHook;",
          "export const register = RefreshRuntime.register;",
          "export const performReactRefresh = RefreshRuntime.performReactRefresh;",
          "export default RefreshRuntime;",
          "",
        ].join("\n");
      }
      const loaded = await session.loadModule(id);
      if (!loaded) {
        return null;
      }

      let code = loaded.code;
      if (isReactRefreshActive() && loaded.entry.refreshEligible === true) {
        code = wrapWithReactRefresh(code, loaded.entry.path, { refreshRuntimeId });
      }
      return { code, map: loaded.map };
    },

    configureServer(server) {
      if (!commandResolved) {
        isServe = true;
      }
      devServer = server;
      addedToWatcher = new Set();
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
          devServer = null;
        });
      }
    },

    closeBundle() {
      clearDebounceTimer();
    },
  };
}

export const miresVitePlugin = miresPlugin;
export default miresPlugin;
