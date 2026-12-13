"use strict";

const fs = require("node:fs");
const path = require("node:path");
const { spawnSync } = require("node:child_process");

/**
 * Webpack / Next.js Turbopack loader for `.mires-entry` sentinel files.
 *
 * Recompiles the configured Rust crate via `cargo-mires build --message-format=json`,
 * registers every Rust source & manifest dependency with `this.addDependency(...)` so
 * Turbopack watches `.rs` / `Cargo.toml` edits automatically, and returns the compiled ESM
 * (optionally prefixed with `"use client";` for React Client Components).
 */
module.exports = function miresTurbopackLoader() {
  const opts = typeof this.getOptions === "function" ? this.getOptions() : {};
  const crateDir = opts.crateDir ? path.resolve(opts.crateDir) : process.cwd();
  const profile =
    opts.profile ?? (process.env.NODE_ENV === "production" ? "release-speed" : "dev");
  const chunkName = typeof opts.chunk === "string" && opts.chunk.length > 0 ? opts.chunk : null;
  const useClient = opts.useClient ?? "auto";

  const args = ["build", "--message-format", "json", "--format", "esm", "--profile", profile];
  if (opts.packageName) args.push("--package", opts.packageName);
  if (opts.outDir) args.push("--out-dir", opts.outDir);
  if (opts.targetDir) args.push("--target-dir", opts.targetDir);
  if (opts.miresRoot) args.push("--mires-root", opts.miresRoot);
  if (opts.dts === false) args.push("--no-dts");
  else args.push("--dts");
  if (opts.sourceMap === false) args.push("--no-source-map");
  else args.push("--source-map");
  if (Array.isArray(opts.extraArgs)) args.push(...opts.extraArgs);

  let command = opts.cargoMiresBin || "cargo-mires";
  let invokedArgs = args;
  let res = spawnSync(command, invokedArgs, {
    cwd: crateDir,
    encoding: "utf8",
    stdio: ["ignore", "pipe", "pipe"],
    windowsHide: true,
  });
  if (res.error && res.error.code === "ENOENT" && !opts.cargoMiresBin) {
    command = "cargo";
    invokedArgs = ["mires", ...args];
    res = spawnSync(command, invokedArgs, {
      cwd: crateDir,
      encoding: "utf8",
      stdio: ["ignore", "pipe", "pipe"],
      windowsHide: true,
    });
  }
  if (res.error) {
    throw new Error(
      `mires-turbopack-loader: Mires toolchain (\`cargo-mires\`) not found (${res.error.message}). ` +
        "Install with `cargo binstall cargo-mires && cargo mires setup`."
    );
  }
  if (res.status !== 0) {
    const detail = (res.stderr || res.stdout || "").trim();
    throw new Error(`mires-turbopack-loader: build failed (exit ${res.status}):\n${detail}`);
  }

  let report = null;
  const trimmed = (res.stdout || "").trim();
  try {
    report = JSON.parse(trimmed);
  } catch {
    for (const line of trimmed.split(/\r?\n/).reverse()) {
      if (line.trim().startsWith("{")) {
        try {
          report = JSON.parse(line.trim());
          break;
        } catch {
          // keep scanning
        }
      }
    }
  }
  if (!report || typeof report.program !== "string") {
    throw new Error("mires-turbopack-loader: cargo-mires returned malformed JSON build report");
  }

  if (Array.isArray(report.dep_files) && typeof this.addDependency === "function") {
    for (const dep of report.dep_files) {
      if (typeof dep === "string" && dep.length > 0) {
        this.addDependency(path.resolve(dep));
      }
    }
  }

  let targetPath = report.program;
  if (chunkName && Array.isArray(report.chunks)) {
    const found = report.chunks.find((c) => c && c.name === chunkName);
    if (!found) {
      throw new Error(`mires-turbopack-loader: unknown chunk "${chunkName}"`);
    }
    targetPath = found.path;
  }

  let code = fs.readFileSync(targetPath, "utf8");
  const extImports = Array.isArray(report.external_imports) ? report.external_imports : [];
  const wantsClient =
    useClient === true ||
    (useClient === "auto" &&
      (extImports.includes("react") ||
        extImports.includes("react/jsx-runtime") ||
        extImports.includes("react/jsx-dev-runtime")));
  if (wantsClient && !code.startsWith('"use client"') && !code.startsWith("'use client'")) {
    code = `"use client";\n${code}`;
  }
  return code;
};
