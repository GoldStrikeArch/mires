import path from "node:path";
import { fileURLToPath } from "node:url";

import { createMiresBuildSession, stripQuery } from "./core.mjs";

const PLUGIN_NAME = "MiresWebpackPlugin";
const SESSIONS_REGISTRY_KEY = Symbol.for("unplugin-mires.webpackSessions");
const WEBPACK_LOADER_PATH = path.join(
  path.dirname(fileURLToPath(import.meta.url)),
  "webpack-loader.cjs"
);

let nextSessionSeq = 1;
const sessionIdsBySession = new WeakMap();
const sessionRefCounts = new Map();

function getSessionRegistry() {
  if (!(globalThis[SESSIONS_REGISTRY_KEY] instanceof Map)) {
    globalThis[SESSIONS_REGISTRY_KEY] = new Map();
  }
  return globalThis[SESSIONS_REGISTRY_KEY];
}

function retainWebpackSession(session) {
  let id = sessionIdsBySession.get(session);
  if (!id) {
    id = `mires-wp-${nextSessionSeq}`;
    nextSessionSeq += 1;
    sessionIdsBySession.set(session, id);
  }
  const registry = getSessionRegistry();
  registry.set(id, session);
  sessionRefCounts.set(id, (sessionRefCounts.get(id) ?? 0) + 1);
  return id;
}

function releaseWebpackSession(id, session) {
  const prev = sessionRefCounts.get(id) ?? 0;
  if (prev <= 1) {
    sessionRefCounts.delete(id);
    const registry = getSessionRegistry();
    registry.delete(id);
    session.stopDevDaemon();
  } else {
    sessionRefCounts.set(id, prev - 1);
  }
}

function normalizeSlashPath(value) {
  return typeof value === "string" ? value.replace(/\\/g, "/") : "";
}

function hasFallbackOutputTemplate(value) {
  const normalized = normalizeSlashPath(value);
  return normalized.includes("/fallback/") || normalized.startsWith("fallback/");
}

function hasFallbackPlugin(plugins) {
  return (
    Array.isArray(plugins) &&
    plugins.some((plugin) => plugin && typeof plugin === "object" && plugin.isDevFallback === true)
  );
}

/**
 * Returns `true` when `config` / `context` identifies Next.js's internal dev-only client fallback
 * compiler (responsible for emitting `fallback-build-manifest.json` so Next can serve its dev
 * error overlay and keep HMR connected when the main app compiler fails).
 */
export function isNextDevFallbackWebpackConfig(config, context = null) {
  if (!config || typeof config !== "object") {
    return false;
  }

  if (context && typeof context === "object") {
    if (context.dev !== true || context.isServer === true) {
      return false;
    }
    if (context.nextRuntime === "nodejs" || context.nextRuntime === "edge") {
      return false;
    }
  } else {
    if (config.mode !== "development") {
      return false;
    }
    const target = config.target;
    if (
      target === "node" ||
      target === "webworker" ||
      (typeof target === "string" && target.startsWith("node")) ||
      (Array.isArray(target) &&
        target.some(
          (entry) =>
            typeof entry === "string" && (entry === "webworker" || entry.startsWith("node"))
        ))
    ) {
      return false;
    }
  }

  const name = typeof config.name === "string" ? config.name : "";
  if (name === "server" || name === "edge-server") {
    return false;
  }
  if (name === "client-fallback" || name.endsWith("-fallback")) {
    return true;
  }

  const cacheName =
    config.cache && typeof config.cache === "object" && typeof config.cache.name === "string"
      ? config.cache.name
      : "";
  if (cacheName.endsWith("-fallback")) {
    return true;
  }

  if (
    hasFallbackOutputTemplate(config.output?.filename) ||
    hasFallbackOutputTemplate(config.output?.chunkFilename)
  ) {
    return true;
  }

  if (hasFallbackPlugin(config.plugins)) {
    return true;
  }

  const outputPath = normalizeSlashPath(config.output?.path).replace(/\/+$/, "");
  if (outputPath.endsWith("/fallback") && !(cacheName.length > 0 && !cacheName.endsWith("-fallback"))) {
    return true;
  }

  return false;
}

function isNextDevFallbackCompiler(compiler) {
  if (!compiler || typeof compiler !== "object") {
    return false;
  }
  const options = compiler.options && typeof compiler.options === "object" ? compiler.options : {};
  const mode =
    typeof options.mode === "string"
      ? options.mode
      : compiler.watchMode === true
        ? "development"
        : undefined;
  const name =
    typeof options.name === "string" && options.name.length > 0
      ? options.name
      : typeof compiler.name === "string"
        ? compiler.name
        : undefined;
  return isNextDevFallbackWebpackConfig({
    ...options,
    mode,
    name,
  });
}

export { WEBPACK_LOADER_PATH };

/**
 * Webpack 5 plugin that compiles a Mires Rust crate via `cargo mires build --message-format=json`,
 * rewrites `virtual:mires`, `virtual:mires/<chunk>`, and crate-local relative imports, routes
 * emitted Mires artifacts through `session.loadModule()` (applying per-chunk `"use client"` and
 * source map handling), auto-generates `mires-env.d.ts`, and registers every Rust source file in
 * `dep_files` with Webpack's file/context dependency tracker for watch mode.
 */
export class MiresWebpackPlugin {
  constructor(options = {}, sharedSession = null) {
    this.options = options;
    this.session =
      sharedSession ??
      createMiresBuildSession(options, {
        label: "webpack-plugin-mires",
        defaultProfile: "release-speed",
        dtsHeader: "// Auto-generated by unplugin-mires. Do not edit manually.",
      });
  }

  apply(compiler) {
    // Next.js's internal dev fallback client compiler builds only Next's error-overlay shell and
    // `fallback-build-manifest.json` (never user `virtual:mires` modules). Attaching Rust build
    // errors to it aborts manifest emission and leaves open tabs stuck on `Internal Server Error`
    // without an overlay or HMR client.
    if (isNextDevFallbackCompiler(compiler)) {
      return;
    }

    const session = this.session;
    const sessionId = retainWebpackSession(session);
    let released = false;
    const releaseOnce = () => {
      if (released) {
        return;
      }
      released = true;
      releaseWebpackSession(sessionId, session);
    };

    if (!this.options.projectRoot && typeof compiler?.context === "string" && compiler.context.length > 0) {
      session.setProjectRoot(compiler.context);
    }
    if (!session.hasPinnedProfile && compiler?.options?.mode) {
      session.setProfile(compiler.options.mode === "development" ? "dev" : "release-speed");
    }

    let isWatchMode = Boolean(compiler?.watchMode);
    let handledInWatchRun = false;

    const reportBuildError = (compilation) => {
      const buildErr = session.getLastBuildError();
      if (!buildErr || !Array.isArray(compilation?.errors)) {
        return;
      }
      const alreadyReported = compilation.errors.some(
        (entry) =>
          entry === buildErr ||
          entry?.error === buildErr ||
          entry?.cause === buildErr ||
          (typeof entry?.message === "string" &&
            buildErr.message.length > 0 &&
            entry.message.includes(buildErr.message))
      );
      if (!alreadyReported) {
        compilation.errors.push(buildErr);
      }
    };

    const rebuildIfNeeded = async (comp) => {
      if (!session.getReport()) {
        await session.build();
        return;
      }
      const modified = comp?.modifiedFiles;
      const removed = comp?.removedFiles;
      const hasChangeSets = Boolean(modified || removed);
      if (!hasChangeSets) {
        if (session.getLastBuildError()) {
          await session.build();
        }
        return;
      }
      let shouldRebuild = false;
      if (modified) {
        for (const f of modified) {
          if (session.isTrackedRustInput(f)) {
            shouldRebuild = true;
            break;
          }
        }
      }
      if (!shouldRebuild && removed) {
        for (const f of removed) {
          if (session.isTrackedRustInput(f)) {
            shouldRebuild = true;
            break;
          }
        }
      }
      if (shouldRebuild) {
        await session.build();
      }
    };

    if (compiler?.hooks?.beforeCompile?.tapPromise) {
      compiler.hooks.beforeCompile.tapPromise(PLUGIN_NAME, async () => {
        const watching = isWatchMode || compiler?.watchMode === true;
        if (this.options.daemon !== false && (this.options.daemon === true || watching)) {
          session.startDevDaemon();
        }
        if (handledInWatchRun) {
          handledInWatchRun = false;
          return;
        }
        if (watching) {
          try {
            await session.ensureBuilt();
          } catch {
            // In watch mode, let Webpack proceed to `seal` and `afterCompile` so the Rust
            // compile error reaches `compilation.errors` while watch dependencies stay registered.
          }
          return;
        }
        await session.ensureBuilt();
      });
    }

    if (compiler?.hooks?.watchRun?.tapPromise) {
      compiler.hooks.watchRun.tapPromise(PLUGIN_NAME, async (comp) => {
        isWatchMode = true;
        handledInWatchRun = true;
        if (this.options.daemon !== false) {
          session.startDevDaemon();
        }
        try {
          await rebuildIfNeeded(comp);
        } catch {
          // Record failure via `session.getLastBuildError()` and allow Webpack to create the
          // compilation so `compilation.errors` surfaces the failure and `afterCompile` still
          // attaches Rust `fileDependencies`/`contextDependencies` for automatic recovery.
        }
      });
    }

    if (compiler?.hooks?.thisCompilation?.tap) {
      compiler.hooks.thisCompilation.tap(PLUGIN_NAME, (compilation) => {
        handledInWatchRun = false;
        if (compilation?.hooks?.seal?.tap) {
          compilation.hooks.seal.tap(PLUGIN_NAME, () => {
            reportBuildError(compilation);
          });
        }
      });
    }

    if (compiler?.hooks?.watchClose?.tap) {
      compiler.hooks.watchClose.tap(PLUGIN_NAME, () => {
        releaseOnce();
      });
    }

    if (compiler?.hooks?.shutdown?.tap) {
      compiler.hooks.shutdown.tap(PLUGIN_NAME, () => {
        releaseOnce();
      });
    }

    if (compiler?.hooks?.afterCompile?.tap) {
      compiler.hooks.afterCompile.tap(PLUGIN_NAME, (compilation) => {
        handledInWatchRun = false;
        if (session.getLastBuildError() || !session.getReport()) {
          session.seedFallbackWatchPaths();
        }
        if (compilation?.fileDependencies && typeof compilation.fileDependencies.add === "function") {
          for (const dep of session.getWatchedExactPaths()) {
            compilation.fileDependencies.add(dep);
          }
        }
        if (
          compilation?.contextDependencies &&
          typeof compilation.contextDependencies.add === "function"
        ) {
          for (const dir of session.getWatchedDirPaths()) {
            compilation.contextDependencies.add(dir);
          }
        }
        reportBuildError(compilation);
      });
    }

    if (compiler?.hooks?.normalModuleFactory?.tap) {
      compiler.hooks.normalModuleFactory.tap(PLUGIN_NAME, (nmf) => {
        if (nmf?.hooks?.beforeResolve?.tapPromise) {
          nmf.hooks.beforeResolve.tapPromise(PLUGIN_NAME, async (resolveData) => {
            const request = resolveData?.request;
            if (typeof request !== "string" || request.length === 0) {
              return;
            }
            if (request === session.virtualId || request.startsWith(session.virtualChunkPrefix)) {
              const buildErr = session.getLastBuildError();
              if (buildErr) {
                throw buildErr;
              }
              await session.ensureBuilt();
              const target = session.resolveVirtualOnly(request);
              if (target) {
                resolveData.request = target;
              }
              return;
            }
            const issuer = resolveData?.contextInfo?.issuer;
            if (request.startsWith("./") || request.startsWith("../")) {
              if (typeof issuer === "string" && issuer.length > 0) {
                const localTarget = session.resolveRelativeLocalAsset(request, issuer);
                if (localTarget) {
                  resolveData.request = localTarget;
                }
              }
              return;
            }
            if (typeof issuer === "string" && issuer.length > 0) {
              const projectRoot = session.getProjectRoot();
              if (
                projectRoot &&
                session.shouldReanchorBareImport(request, issuer) &&
                !session.canResolveBareInCrate(request, issuer)
              ) {
                const issuerDir =
                  typeof resolveData?.context === "string" && resolveData.context.length > 0
                    ? resolveData.context
                    : path.dirname(issuer);
                const resolvableInProject = session.canResolveBareFromDir(request, projectRoot);
                const resolvableFromIssuer = session.canResolveBareFromDir(request, issuerDir);
                if (resolvableInProject || !resolvableFromIssuer) {
                  resolveData.context = projectRoot;
                }
              }
            }
          });
        }

        if (nmf?.hooks?.afterResolve?.tap) {
          nmf.hooks.afterResolve.tap(PLUGIN_NAME, (resolveData) => {
            const createData = resolveData?.createData;
            const resource = createData?.resource;
            if (typeof resource !== "string" || resource.length === 0) {
              return;
            }
            const cleanResource = path.resolve(stripQuery(resource));
            if (!session.getEmittedFiles().has(cleanResource)) {
              return;
            }
            if (!Array.isArray(createData.loaders)) {
              createData.loaders = [];
            }
            const alreadyAttached = createData.loaders.some(
              (entry) =>
                entry &&
                typeof entry === "object" &&
                entry.loader === WEBPACK_LOADER_PATH
            );
            if (!alreadyAttached) {
              // Webpack runs loaders right-to-left, so pushing to the end runs our loader FIRST
              // before SWC/Babel/Next.js flight loaders inspect `"use client"` and source maps.
              createData.loaders.push({
                loader: WEBPACK_LOADER_PATH,
                options: { sessionId },
              });
            }
          });
        }
      });
    }
  }
}

export function miresWebpackPlugin(options = {}) {
  return new MiresWebpackPlugin(options);
}

export default miresWebpackPlugin;
