import { spawnSync } from "node:child_process";
import fs from "node:fs";
import { createRequire } from "node:module";

/**
 * Canonical list of prebuilt `@mires/cli` platform packages matching `.github/workflows/release.yml`.
 */
export const PLATFORM_TARGETS = Object.freeze([
  Object.freeze({
    packageName: "@mires/cli-darwin-arm64",
    dirName: "cli-darwin-arm64",
    rustTarget: "aarch64-apple-darwin",
    platform: "darwin",
    arch: "arm64",
    os: Object.freeze(["darwin"]),
    cpu: Object.freeze(["arm64"]),
    libc: null,
    binaryName: "cargo-mires",
    binRelPath: "bin/cargo-mires",
    archiveExt: ".tar.gz",
    label: "macOS arm64",
  }),
  Object.freeze({
    packageName: "@mires/cli-darwin-x64",
    dirName: "cli-darwin-x64",
    rustTarget: "x86_64-apple-darwin",
    platform: "darwin",
    arch: "x64",
    os: Object.freeze(["darwin"]),
    cpu: Object.freeze(["x64"]),
    libc: null,
    binaryName: "cargo-mires",
    binRelPath: "bin/cargo-mires",
    archiveExt: ".tar.gz",
    label: "macOS x64",
  }),
  Object.freeze({
    packageName: "@mires/cli-linux-arm64-gnu",
    dirName: "cli-linux-arm64-gnu",
    rustTarget: "aarch64-unknown-linux-gnu",
    platform: "linux",
    arch: "arm64",
    os: Object.freeze(["linux"]),
    cpu: Object.freeze(["arm64"]),
    libc: Object.freeze(["glibc"]),
    binaryName: "cargo-mires",
    binRelPath: "bin/cargo-mires",
    archiveExt: ".tar.gz",
    label: "Linux arm64 (glibc)",
  }),
  Object.freeze({
    packageName: "@mires/cli-linux-x64-gnu",
    dirName: "cli-linux-x64-gnu",
    rustTarget: "x86_64-unknown-linux-gnu",
    platform: "linux",
    arch: "x64",
    os: Object.freeze(["linux"]),
    cpu: Object.freeze(["x64"]),
    libc: Object.freeze(["glibc"]),
    binaryName: "cargo-mires",
    binRelPath: "bin/cargo-mires",
    archiveExt: ".tar.gz",
    label: "Linux x64 (glibc)",
  }),
  Object.freeze({
    packageName: "@mires/cli-win32-arm64-msvc",
    dirName: "cli-win32-arm64-msvc",
    rustTarget: "aarch64-pc-windows-msvc",
    platform: "win32",
    arch: "arm64",
    os: Object.freeze(["win32"]),
    cpu: Object.freeze(["arm64"]),
    libc: null,
    binaryName: "cargo-mires.exe",
    binRelPath: "bin/cargo-mires.exe",
    archiveExt: ".zip",
    label: "Windows arm64 (MSVC)",
  }),
  Object.freeze({
    packageName: "@mires/cli-win32-x64-msvc",
    dirName: "cli-win32-x64-msvc",
    rustTarget: "x86_64-pc-windows-msvc",
    platform: "win32",
    arch: "x64",
    os: Object.freeze(["win32"]),
    cpu: Object.freeze(["x64"]),
    libc: null,
    binaryName: "cargo-mires.exe",
    binRelPath: "bin/cargo-mires.exe",
    archiveExt: ".zip",
    label: "Windows x64 (MSVC)",
  }),
]);

/**
 * Detects whether the current Linux runtime uses musl libc rather than glibc.
 * Accepts optional overrides for deterministic unit testing across host platforms.
 */
export function detectMusl({
  platform = process.platform,
  report,
  existsSyncFn,
  spawnSyncFn,
} = {}) {
  if (platform !== "linux") {
    return false;
  }

  let reportObj = report;
  if (reportObj === undefined && process.platform === "linux") {
    try {
      reportObj = process.report?.getReport?.();
    } catch {
      reportObj = null;
    }
  }

  const header = reportObj && typeof reportObj === "object" ? reportObj.header : null;
  if (
    header &&
    typeof header.glibcVersionRuntime === "string" &&
    header.glibcVersionRuntime.trim().length > 0
  ) {
    return false;
  }

  if (Array.isArray(reportObj?.sharedObjects)) {
    if (
      reportObj.sharedObjects.some(
        (entry) => typeof entry === "string" && /(?:^|\/)(?:ld-musl|libc\.musl)/i.test(entry)
      )
    ) {
      return true;
    }
    if (
      reportObj.sharedObjects.some(
        (entry) => typeof entry === "string" && /(?:^|\/)libc\.so\.6(?:\b|$)/.test(entry)
      )
    ) {
      return false;
    }
  }

  const checkExists = existsSyncFn ?? (process.platform === "linux" ? fs.existsSync : null);
  if (typeof checkExists === "function") {
    try {
      if (checkExists("/etc/alpine-release")) {
        return true;
      }
    } catch {
      // ignore filesystem probe failure
    }
  }

  const runSpawn = spawnSyncFn ?? (process.platform === "linux" ? spawnSync : null);
  if (typeof runSpawn === "function") {
    try {
      const res = runSpawn("ldd", ["--version"], {
        encoding: "utf8",
        stdio: ["ignore", "pipe", "pipe"],
        timeout: 2000,
      });
      const combined = `${res?.stdout ?? ""}\n${res?.stderr ?? ""}`;
      if (/musl/i.test(combined)) {
        return true;
      }
      if (/glibc|gnu libc/i.test(combined)) {
        return false;
      }
    } catch {
      // ignore missing ldd
    }
  }

  return false;
}

/**
 * Returns the platform target descriptor for `(platform, arch)` or `null` when unsupported.
 */
export function getPlatformTarget({ platform = process.platform, arch = process.arch } = {}) {
  return (
    PLATFORM_TARGETS.find((target) => target.platform === platform && target.arch === arch) ?? null
  );
}

function buildResolver(requireFn) {
  if (typeof requireFn === "function") {
    if (typeof requireFn.resolve === "function") {
      return (specifier) => requireFn.resolve(specifier);
    }
    return (specifier) => requireFn(specifier);
  }
  const req = createRequire(import.meta.url);
  return (specifier) => req.resolve(specifier);
}

/**
 * Resolves the native `cargo-mires` executable path for the current (or overridden) platform.
 *
 * Precedence:
 * 1. `env.MIRES_CLI_BINARY` if set to a non-empty path
 * 2. Platform optionalDependency package (`@mires/cli-<os>-<arch>[-<libc>]`)
 */
export function resolveBinaryPath({
  platform = process.platform,
  arch = process.arch,
  isMusl,
  env = process.env,
  requireFn,
} = {}) {
  if (typeof env?.MIRES_CLI_BINARY === "string" && env.MIRES_CLI_BINARY.trim().length > 0) {
    return env.MIRES_CLI_BINARY.trim();
  }

  const musl =
    typeof isMusl === "boolean"
      ? isMusl
      : typeof isMusl === "function"
        ? Boolean(isMusl())
        : platform === "linux" && process.platform === "linux"
          ? detectMusl({ platform })
          : false;

  if (platform === "linux" && musl) {
    throw new Error(
      `@mires/cli does not ship prebuilt binaries for Linux musl (${platform}-${arch}-musl). ` +
        "Install from source with `cargo install cargo-mires` (or build from a checkout and set `MIRES_CLI_BINARY`). " +
        "See https://github.com/GoldStrikeArch/mires#building-from-source"
    );
  }

  const target = getPlatformTarget({ platform, arch });
  if (!target) {
    const supported = PLATFORM_TARGETS.map((entry) =>
      entry.libc ? `${entry.platform}-${entry.arch}-${entry.libc[0]}` : `${entry.platform}-${entry.arch}`
    ).join(", ");
    throw new Error(
      `@mires/cli does not have a prebuilt binary for ${platform}-${arch}. ` +
        `Supported platforms: ${supported}. ` +
        "Install from source with `cargo install cargo-mires` or set `MIRES_CLI_BINARY` to a local `cargo-mires` binary."
    );
  }

  const specifier = `${target.packageName}/${target.binRelPath}`;
  const resolve = buildResolver(requireFn);
  try {
    const resolved = resolve(specifier);
    if (typeof resolved === "string" && resolved.trim().length > 0) {
      return resolved;
    }
  } catch (err) {
    const detail = err instanceof Error && err.message ? ` (${err.message})` : "";
    throw new Error(
      `Could not find the optional platform package \`${target.packageName}\` ` +
        `(expected \`${specifier}\`) for ${platform}-${arch}${detail}. ` +
        "This usually happens when packages were installed with `--no-optional` or for a different OS/CPU. " +
        `Reinstall without \`--no-optional\` (or add \`${target.packageName}\` explicitly), ` +
        "or set `MIRES_CLI_BINARY` to a local `cargo-mires` binary."
    );
  }

  throw new Error(
    `Could not resolve binary path from \`${target.packageName}\` (expected \`${specifier}\`). ` +
      "Reinstall `@mires/cli` without `--no-optional`, or set `MIRES_CLI_BINARY` to a local `cargo-mires` binary."
  );
}
