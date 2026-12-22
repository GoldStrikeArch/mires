"use strict";

const SESSIONS_REGISTRY_KEY = Symbol.for("unplugin-mires.webpackSessions");

/**
 * Webpack 5 loader used by `MiresWebpackPlugin` to route emitted Mires artifacts through
 * `session.loadModule()`, applying per-chunk `"use client"` directives, source-map loading/shifting,
 * and `sourceMap: false` comment stripping.
 */
module.exports = function miresWebpackModuleLoader(source, inputSourceMap) {
  const callback = typeof this.async === "function" ? this.async() : null;
  const opts = typeof this.getOptions === "function" ? this.getOptions() : {};
  const registry = globalThis[SESSIONS_REGISTRY_KEY];
  const session =
    registry && typeof opts.sessionId === "string" ? registry.get(opts.sessionId) : null;

  if (!session || typeof session.loadModule !== "function") {
    if (callback) {
      callback(null, source, inputSourceMap);
      return;
    }
    return source;
  }

  const finish = (err, code, map) => {
    if (callback) {
      callback(err, code, map);
    } else if (err) {
      throw err;
    }
  };

  const buildErr =
    typeof session.getLastBuildError === "function" ? session.getLastBuildError() : null;
  if (buildErr) {
    finish(buildErr);
    return;
  }

  session
    .loadModule(this.resourcePath)
    .then((loaded) => {
      if (!loaded) {
        finish(null, source, inputSourceMap);
        return;
      }
      finish(null, loaded.code, loaded.map ?? undefined);
    })
    .catch((err) => {
      finish(err);
    });
};
