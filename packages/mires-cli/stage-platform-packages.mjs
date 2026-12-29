#!/usr/bin/env node
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { PLATFORM_TARGETS } from "./index.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DEFAULT_CLI_PACKAGE_JSON = path.join(__dirname, "package.json");
const FORBIDDEN_LIFECYCLE_SCRIPTS = [
  "preinstall",
  "install",
  "postinstall",
  "preuninstall",
  "uninstall",
  "postuninstall",
];

function isExistingFile(filePath) {
  try {
    return fs.statSync(filePath).isFile();
  } catch {
    return false;
  }
}

/**
 * Validates `packages/mires-cli/package.json` for release consistency:
 * - package name, version, public publishConfig, zero install lifecycle scripts
 * - exact 6 `optionalDependencies` matching `PLATFORM_TARGETS` and pinned to `expectedVersion`
 */
export function validateCliPackageManifest(
  cliPackageJsonPath = DEFAULT_CLI_PACKAGE_JSON,
  expectedVersion = null
) {
  const absPath = path.resolve(cliPackageJsonPath);
  const pkg = JSON.parse(fs.readFileSync(absPath, "utf8"));
  const version = expectedVersion ?? pkg.version;

  if (pkg.name !== "@mires/cli") {
    throw new Error(`${absPath}: expected name "@mires/cli", got ${JSON.stringify(pkg.name)}`);
  }
  if (typeof version !== "string" || version.trim().length === 0) {
    throw new Error(`${absPath}: version must be a non-empty string`);
  }
  if (pkg.version !== version) {
    throw new Error(`${absPath}: version is ${JSON.stringify(pkg.version)}, expected ${JSON.stringify(version)}`);
  }
  if (pkg.publishConfig?.access !== "public") {
    throw new Error(`${absPath}: publishConfig.access must be "public"`);
  }

  const scripts = pkg.scripts && typeof pkg.scripts === "object" ? pkg.scripts : {};
  for (const hook of FORBIDDEN_LIFECYCLE_SCRIPTS) {
    if (Object.prototype.hasOwnProperty.call(scripts, hook)) {
      throw new Error(`${absPath}: forbidden lifecycle script "${hook}" found`);
    }
  }

  const pkgDir = path.dirname(absPath);
  for (const binKey of ["cargo-mires", "mires"]) {
    const rel = pkg.bin?.[binKey];
    if (typeof rel !== "string" || rel.trim().length === 0) {
      throw new Error(`${absPath}: missing bin.${binKey}`);
    }
    const binPath = path.resolve(pkgDir, rel);
    if (!isExistingFile(binPath)) {
      throw new Error(`${absPath}: bin.${binKey} target does not exist: ${binPath}`);
    }
  }

  const optDeps = pkg.optionalDependencies;
  if (!optDeps || typeof optDeps !== "object" || Array.isArray(optDeps)) {
    throw new Error(`${absPath}: missing optionalDependencies object`);
  }

  const expectedNames = PLATFORM_TARGETS.map((t) => t.packageName).sort();
  const actualNames = Object.keys(optDeps).sort();
  if (JSON.stringify(actualNames) !== JSON.stringify(expectedNames)) {
    throw new Error(
      `${absPath}: optionalDependencies keys mismatch.\n` +
        `  expected: ${JSON.stringify(expectedNames)}\n` +
        `  actual:   ${JSON.stringify(actualNames)}`
    );
  }

  for (const target of PLATFORM_TARGETS) {
    const pinned = optDeps[target.packageName];
    if (pinned !== version) {
      throw new Error(
        `${absPath}: optionalDependencies["${target.packageName}"] is ${JSON.stringify(pinned)}, ` +
          `expected exact version ${JSON.stringify(version)}`
      );
    }
  }

  return pkg;
}

/**
 * Builds the deterministic `package.json` object for one platform binary package.
 */
export function buildPlatformPackageJson(target, cliPkg, version) {
  const pkg = {
    name: target.packageName,
    version,
    description: `Prebuilt cargo-mires binary for ${target.label} (${target.rustTarget})`,
    license: cliPkg.license ?? "MIT OR Apache-2.0",
    repository: cliPkg.repository ?? {
      type: "git",
      url: "git+https://github.com/GoldStrikeArch/mires.git",
      directory: "packages/mires-cli",
    },
    os: [...target.os],
    cpu: [...target.cpu],
  };
  if (target.libc) {
    pkg.libc = [...target.libc];
  }
  pkg.files = [target.binRelPath, "README.md"];
  pkg.publishConfig = { access: "public" };
  pkg.preferUnplugged = true;
  return pkg;
}

function buildPlatformReadme(target) {
  return [
    `# \`${target.packageName}\``,
    "",
    `Platform-specific prebuilt \`cargo-mires\` binary for **${target.label}** (\`${target.rustTarget}\`).`,
    "",
    "This package is installed automatically as an optional dependency of [`@mires/cli`](https://www.npmjs.com/package/@mires/cli). Do not install it directly unless you are troubleshooting optional dependency resolution.",
    "",
    "```sh",
    "npm install --save-dev @mires/cli",
    "npx cargo-mires setup",
    "```",
    "",
  ].join("\n");
}

function extractTarGz(archivePath, destDir) {
  const res = spawnSync("tar", ["-xzf", archivePath, "-C", destDir], {
    encoding: "utf8",
    stdio: ["ignore", "pipe", "pipe"],
  });
  if (res.error || res.status !== 0) {
    const detail = res.error?.message || res.stderr || res.stdout || `exit ${res.status}`;
    throw new Error(`Failed to extract ${archivePath} with tar: ${detail.trim()}`);
  }
}

function extractZip(archivePath, destDir) {
  const attempts = [
    ["unzip", ["-oq", archivePath, "-d", destDir]],
    ["python3", ["-m", "zipfile", "-e", archivePath, destDir]],
    ["tar", ["-xf", archivePath, "-C", destDir]],
  ];
  const errors = [];
  for (const [cmd, args] of attempts) {
    const res = spawnSync(cmd, args, {
      encoding: "utf8",
      stdio: ["ignore", "pipe", "pipe"],
    });
    if (!res.error && res.status === 0) {
      return;
    }
    errors.push(`${cmd}: ${(res.error?.message || res.stderr || `exit ${res.status}`).trim()}`);
  }
  throw new Error(`Failed to extract ${archivePath}: ${errors.join("; ")}`);
}

function findExtractedBinary(dir, binaryName) {
  const direct = path.join(dir, binaryName);
  if (isExistingFile(direct)) {
    return direct;
  }
  const queue = [dir];
  while (queue.length > 0) {
    const cur = queue.shift();
    for (const entry of fs.readdirSync(cur, { withFileTypes: true })) {
      const full = path.join(cur, entry.name);
      if (entry.isFile() && entry.name === binaryName) {
        return full;
      }
      if (entry.isDirectory()) {
        queue.push(full);
      }
    }
  }
  return null;
}

function locateAndCopyTargetBinary(target, assetsDir, version, destBinaryPath) {
  const absAssetsDir = path.resolve(assetsDir);

  // 1. Pre-extracted per-target directory layout: <assetsDir>/<rustTarget>/<binaryName>
  const directTargetPath = path.join(absAssetsDir, target.rustTarget, target.binaryName);
  if (isExistingFile(directTargetPath)) {
    fs.copyFileSync(directTargetPath, destBinaryPath);
    return directTargetPath;
  }

  // 2. Release archive layout produced by `.github/workflows/release.yml`:
  //    <assetsDir>/cargo-mires-v<version>-<rustTarget>.{tar.gz,zip}
  const archiveName = `cargo-mires-v${version}-${target.rustTarget}${target.archiveExt}`;
  const archivePath = path.join(absAssetsDir, archiveName);
  if (isExistingFile(archivePath)) {
    const tmpExtract = fs.mkdtempSync(path.join(os.tmpdir(), "mires-cli-extract-"));
    try {
      if (target.archiveExt === ".tar.gz") {
        extractTarGz(archivePath, tmpExtract);
      } else if (target.archiveExt === ".zip") {
        extractZip(archivePath, tmpExtract);
      } else {
        throw new Error(`Unsupported archive extension for ${target.rustTarget}: ${target.archiveExt}`);
      }
      const extracted = findExtractedBinary(tmpExtract, target.binaryName);
      if (!extracted) {
        throw new Error(`Archive ${archivePath} did not contain expected binary ${target.binaryName}`);
      }
      fs.copyFileSync(extracted, destBinaryPath);
      return archivePath;
    } finally {
      fs.rmSync(tmpExtract, { recursive: true, force: true });
    }
  }

  // 3. Flat file layout: <assetsDir>/cargo-mires-<rustTarget>[.exe]
  const flatName =
    target.platform === "win32"
      ? `cargo-mires-${target.rustTarget}.exe`
      : `cargo-mires-${target.rustTarget}`;
  const flatPath = path.join(absAssetsDir, flatName);
  if (isExistingFile(flatPath)) {
    fs.copyFileSync(flatPath, destBinaryPath);
    return flatPath;
  }

  throw new Error(
    `Missing release binary for ${target.rustTarget} in ${absAssetsDir}. ` +
      `Expected one of: ${path.join(target.rustTarget, target.binaryName)}, ${archiveName}, or ${flatName}`
  );
}

/**
 * Validates one staged platform package directory on disk.
 */
export function validateStagedPlatformPackage(pkgDir, target, expectedVersion) {
  const pkgJsonPath = path.join(pkgDir, "package.json");
  const readmePath = path.join(pkgDir, "README.md");
  const binaryPath = path.join(pkgDir, target.binRelPath);

  if (!isExistingFile(pkgJsonPath)) {
    throw new Error(`Missing staged package.json: ${pkgJsonPath}`);
  }
  if (!isExistingFile(readmePath)) {
    throw new Error(`Missing staged README.md: ${readmePath}`);
  }
  if (!isExistingFile(binaryPath)) {
    throw new Error(`Missing staged binary: ${binaryPath}`);
  }

  const stat = fs.statSync(binaryPath);
  if (stat.size <= 0) {
    throw new Error(`Staged binary is empty: ${binaryPath}`);
  }
  if (target.platform !== "win32" && process.platform !== "win32") {
    if ((stat.mode & 0o111) === 0) {
      throw new Error(`Staged Unix binary is not executable: ${binaryPath}`);
    }
  }

  const pkg = JSON.parse(fs.readFileSync(pkgJsonPath, "utf8"));
  if (pkg.name !== target.packageName) {
    throw new Error(`${pkgJsonPath}: name mismatch (${pkg.name} !== ${target.packageName})`);
  }
  if (pkg.version !== expectedVersion) {
    throw new Error(`${pkgJsonPath}: version mismatch (${pkg.version} !== ${expectedVersion})`);
  }
  if (JSON.stringify(pkg.os) !== JSON.stringify(target.os)) {
    throw new Error(`${pkgJsonPath}: os mismatch`);
  }
  if (JSON.stringify(pkg.cpu) !== JSON.stringify(target.cpu)) {
    throw new Error(`${pkgJsonPath}: cpu mismatch`);
  }
  if (target.libc) {
    if (JSON.stringify(pkg.libc) !== JSON.stringify(target.libc)) {
      throw new Error(`${pkgJsonPath}: libc mismatch`);
    }
  } else if (pkg.libc !== undefined) {
    throw new Error(`${pkgJsonPath}: unexpected libc field on non-Linux target`);
  }
  if (!Array.isArray(pkg.files) || !pkg.files.includes(target.binRelPath)) {
    throw new Error(`${pkgJsonPath}: files must include ${target.binRelPath}`);
  }
  if (pkg.publishConfig?.access !== "public") {
    throw new Error(`${pkgJsonPath}: publishConfig.access must be "public"`);
  }
  if (!pkg.license || !pkg.repository?.url) {
    throw new Error(`${pkgJsonPath}: missing license or repository metadata`);
  }
  if (pkg.scripts && Object.keys(pkg.scripts).length > 0) {
    throw new Error(`${pkgJsonPath}: platform packages must not declare scripts`);
  }

  return pkg;
}

/**
 * Stages all 6 `@mires/cli-*` platform packages from `assetsDir` into `outDir`.
 */
export function stagePlatformPackages({
  assetsDir,
  outDir,
  version = null,
  cliPackageJsonPath = DEFAULT_CLI_PACKAGE_JSON,
  check = true,
}) {
  const cliPkg = validateCliPackageManifest(cliPackageJsonPath, version);
  const resolvedVersion = version ?? cliPkg.version;
  const absOutDir = path.resolve(outDir);
  fs.mkdirSync(absOutDir, { recursive: true });

  const staged = [];
  for (const target of PLATFORM_TARGETS) {
    const pkgDir = path.join(absOutDir, target.dirName);
    fs.rmSync(pkgDir, { recursive: true, force: true });
    const destBinaryPath = path.join(pkgDir, target.binRelPath);
    fs.mkdirSync(path.dirname(destBinaryPath), { recursive: true });

    const source = locateAndCopyTargetBinary(target, assetsDir, resolvedVersion, destBinaryPath);
    if (target.platform !== "win32") {
      fs.chmodSync(destBinaryPath, 0o755);
    }

    const pkgJson = buildPlatformPackageJson(target, cliPkg, resolvedVersion);
    fs.writeFileSync(path.join(pkgDir, "package.json"), `${JSON.stringify(pkgJson, null, 2)}\n`, "utf8");
    fs.writeFileSync(path.join(pkgDir, "README.md"), buildPlatformReadme(target), "utf8");

    if (check) {
      validateStagedPlatformPackage(pkgDir, target, resolvedVersion);
    }

    staged.push({
      name: target.packageName,
      dir: pkgDir,
      dirName: target.dirName,
      rustTarget: target.rustTarget,
      platform: target.platform,
      arch: target.arch,
      libc: target.libc ? [...target.libc] : null,
      binRelPath: target.binRelPath,
      source,
    });
  }

  const manifest = {
    version: resolvedVersion,
    packages: staged,
  };
  fs.writeFileSync(
    path.join(absOutDir, "staged-packages.json"),
    `${JSON.stringify(manifest, null, 2)}\n`,
    "utf8"
  );

  return manifest;
}

function parseCliArgs(argv) {
  const parsed = {
    version: null,
    assetsDir: null,
    outDir: null,
    cliPackageJsonPath: DEFAULT_CLI_PACKAGE_JSON,
    check: false,
    help: false,
  };
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    switch (arg) {
      case "--version":
        parsed.version = argv[++i] ?? "";
        break;
      case "--assets-dir":
        parsed.assetsDir = argv[++i] ?? "";
        break;
      case "--out-dir":
        parsed.outDir = argv[++i] ?? "";
        break;
      case "--cli-package-json":
        parsed.cliPackageJsonPath = argv[++i] ?? "";
        break;
      case "--check":
        parsed.check = true;
        break;
      case "-h":
      case "--help":
        parsed.help = true;
        break;
      default:
        throw new Error(`Unknown argument: ${arg}`);
    }
  }
  return parsed;
}

function runCli() {
  const args = parseCliArgs(process.argv.slice(2));
  if (args.help) {
    process.stdout.write(
      [
        "Usage: node packages/mires-cli/stage-platform-packages.mjs [options]",
        "",
        "Options:",
        "  --version <semver>          Expected release version (defaults to packages/mires-cli/package.json)",
        "  --assets-dir <dir>          Directory containing release CLI archives or extracted binaries",
        "  --out-dir <dir>             Output directory for the 6 staged platform package directories",
        "  --cli-package-json <path>   Override path to packages/mires-cli/package.json",
        "  --check                     Validate manifest (and staged outputs if --assets-dir is provided)",
        "  -h, --help                  Show this help message",
        "",
      ].join("\n")
    );
    return;
  }

  if (!args.assetsDir) {
    if (!args.check) {
      throw new Error("Missing required --assets-dir <dir> (or pass --check to validate package.json only)");
    }
    const pkg = validateCliPackageManifest(args.cliPackageJsonPath, args.version);
    process.stdout.write(
      `Verified ${pkg.name}@${pkg.version} and all ${PLATFORM_TARGETS.length} optionalDependencies.\n`
    );
    return;
  }

  let tempOutDir = null;
  let effectiveOutDir = args.outDir;
  if (!effectiveOutDir) {
    if (!args.check) {
      throw new Error("Missing required --out-dir <dir>");
    }
    tempOutDir = fs.mkdtempSync(path.join(os.tmpdir(), "mires-cli-stage-check-"));
    effectiveOutDir = tempOutDir;
  }

  try {
    const manifest = stagePlatformPackages({
      assetsDir: args.assetsDir,
      outDir: effectiveOutDir,
      version: args.version,
      cliPackageJsonPath: args.cliPackageJsonPath,
      check: true,
    });
    process.stdout.write(
      `Staged ${manifest.packages.length} platform packages for @mires/cli@${manifest.version}` +
        (tempOutDir ? " (dry-run check passed)\n" : ` in ${path.resolve(effectiveOutDir)}\n`)
    );
  } finally {
    if (tempOutDir) {
      fs.rmSync(tempOutDir, { recursive: true, force: true });
    }
  }
}

function realpathOrResolve(filePath) {
  const resolved = path.resolve(filePath);
  try {
    return fs.realpathSync(resolved);
  } catch {
    return resolved;
  }
}

const isMain =
  Boolean(process.argv[1]) &&
  realpathOrResolve(process.argv[1]) === realpathOrResolve(fileURLToPath(import.meta.url));
if (isMain) {
  try {
    runCli();
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    process.stderr.write(`error: ${msg}\n`);
    process.exit(1);
  }
}
