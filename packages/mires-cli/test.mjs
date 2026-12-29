import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import {
  detectMusl,
  getPlatformTarget,
  PLATFORM_TARGETS,
  resolveBinaryPath,
} from "./index.mjs";
import {
  buildPlatformPackageJson,
  stagePlatformPackages,
  validateCliPackageManifest,
} from "./stage-platform-packages.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const CLI_PKG_JSON_PATH = path.join(__dirname, "package.json");
const CLI_PKG = JSON.parse(fs.readFileSync(CLI_PKG_JSON_PATH, "utf8"));
const LAUNCHER_PATH = path.join(__dirname, "bin", "cargo-mires.mjs");
const STAGE_SCRIPT_PATH = path.join(__dirname, "stage-platform-packages.mjs");

function makeTempDir(prefix = "mires-cli-test-") {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  return {
    dir,
    cleanup() {
      fs.rmSync(dir, { recursive: true, force: true });
    },
  };
}

function createMockZipArchive(binaryPath, zipOutPath) {
  const attempts = [
    [
      "python3",
      [
        "-c",
        [
          "import pathlib, sys, zipfile",
          "src = pathlib.Path(sys.argv[1])",
          "out = pathlib.Path(sys.argv[2])",
          "with zipfile.ZipFile(out, 'w', compression=zipfile.ZIP_DEFLATED) as zf:",
          "    zf.write(src, arcname=src.name)",
        ].join("\n"),
        binaryPath,
        zipOutPath,
      ],
    ],
    ["zip", ["-j", "-q", zipOutPath, binaryPath]],
  ];
  const errors = [];
  for (const [cmd, args] of attempts) {
    const res = spawnSync(cmd, args, { encoding: "utf8" });
    if (!res.error && res.status === 0 && fs.existsSync(zipOutPath)) {
      return;
    }
    errors.push(`${cmd}: ${res.error?.message || res.stderr || res.status}`);
  }
  throw new Error(`Could not create test zip archive: ${errors.join("; ")}`);
}

test("resolveBinaryPath maps all 6 supported platform/arch targets to exact optional packages", () => {
  const cases = [
    {
      platform: "darwin",
      arch: "arm64",
      isMusl: false,
      expectedSpec: "@mires/cli-darwin-arm64/bin/cargo-mires",
    },
    {
      platform: "darwin",
      arch: "x64",
      isMusl: false,
      expectedSpec: "@mires/cli-darwin-x64/bin/cargo-mires",
    },
    {
      platform: "linux",
      arch: "x64",
      isMusl: false,
      expectedSpec: "@mires/cli-linux-x64-gnu/bin/cargo-mires",
    },
    {
      platform: "linux",
      arch: "arm64",
      isMusl: false,
      expectedSpec: "@mires/cli-linux-arm64-gnu/bin/cargo-mires",
    },
    {
      platform: "win32",
      arch: "x64",
      isMusl: false,
      expectedSpec: "@mires/cli-win32-x64-msvc/bin/cargo-mires.exe",
    },
    {
      platform: "win32",
      arch: "arm64",
      isMusl: false,
      expectedSpec: "@mires/cli-win32-arm64-msvc/bin/cargo-mires.exe",
    },
  ];

  for (const tc of cases) {
    const seen = [];
    const fakeRequire = Object.assign(() => {}, {
      resolve(spec) {
        seen.push(spec);
        return `/fake/node_modules/${spec}`;
      },
    });
    const resolved = resolveBinaryPath({
      platform: tc.platform,
      arch: tc.arch,
      isMusl: tc.isMusl,
      env: {},
      requireFn: fakeRequire,
    });
    assert.deepEqual(seen, [tc.expectedSpec]);
    assert.equal(resolved, `/fake/node_modules/${tc.expectedSpec}`);
  }
});

test("resolveBinaryPath respects MIRES_CLI_BINARY override and ignores whitespace-only values", () => {
  const overridden = resolveBinaryPath({
    platform: "linux",
    arch: "x64",
    isMusl: true,
    env: { MIRES_CLI_BINARY: "  /custom/path/to/cargo-mires  " },
    requireFn() {
      throw new Error("should not call requireFn when MIRES_CLI_BINARY is set");
    },
  });
  assert.equal(overridden, "/custom/path/to/cargo-mires");

  const resolved = resolveBinaryPath({
    platform: "darwin",
    arch: "arm64",
    env: { MIRES_CLI_BINARY: "   " },
    requireFn: (spec) => `/resolved/${spec}`,
  });
  assert.equal(resolved, "/resolved/@mires/cli-darwin-arm64/bin/cargo-mires");
});

test("resolveBinaryPath reports a clear error on Linux musl and unsupported platforms", () => {
  assert.throws(
    () =>
      resolveBinaryPath({
        platform: "linux",
        arch: "x64",
        isMusl: true,
        env: {},
        requireFn: () => {
          throw new Error("should not resolve platform package on musl");
        },
      }),
    (err) => {
      assert.match(err.message, /Linux musl/i);
      assert.match(err.message, /cargo install cargo-mires/);
      assert.match(err.message, /MIRES_CLI_BINARY/);
      return true;
    }
  );

  assert.throws(
    () =>
      resolveBinaryPath({
        platform: "freebsd",
        arch: "x64",
        env: {},
        requireFn: () => "/unused",
      }),
    (err) => {
      assert.match(err.message, /freebsd-x64/);
      assert.match(err.message, /cargo install cargo-mires/);
      return true;
    }
  );
});

test("resolveBinaryPath reports actionable error naming missing optional platform package", () => {
  assert.throws(
    () =>
      resolveBinaryPath({
        platform: "linux",
        arch: "arm64",
        isMusl: false,
        env: {},
        requireFn() {
          const err = new Error("Cannot find module '@mires/cli-linux-arm64-gnu/bin/cargo-mires'");
          err.code = "MODULE_NOT_FOUND";
          throw err;
        },
      }),
    (err) => {
      assert.match(err.message, /@mires\/cli-linux-arm64-gnu/);
      assert.match(err.message, /--no-optional/);
      assert.match(err.message, /MIRES_CLI_BINARY/);
      return true;
    }
  );
});

test("detectMusl classifies glibc, Alpine, musl sharedObjects, and ldd output deterministically", () => {
  assert.equal(detectMusl({ platform: "darwin" }), false);
  assert.equal(detectMusl({ platform: "win32" }), false);

  assert.equal(
    detectMusl({
      platform: "linux",
      report: { header: { glibcVersionRuntime: "2.39" }, sharedObjects: [] },
      existsSyncFn: () => true,
    }),
    false
  );

  assert.equal(
    detectMusl({
      platform: "linux",
      report: { header: {}, sharedObjects: ["/lib/ld-musl-x86_64.so.1"] },
      existsSyncFn: () => false,
    }),
    true
  );

  assert.equal(
    detectMusl({
      platform: "linux",
      report: { header: {}, sharedObjects: [] },
      existsSyncFn: (p) => p === "/etc/alpine-release",
      spawnSyncFn: () => ({ stdout: "", stderr: "" }),
    }),
    true
  );

  assert.equal(
    detectMusl({
      platform: "linux",
      report: { header: {}, sharedObjects: [] },
      existsSyncFn: () => false,
      spawnSyncFn: () => ({ stdout: "", stderr: "musl libc (x86_64)\nVersion 1.2.5\n" }),
    }),
    true
  );

  assert.equal(
    detectMusl({
      platform: "linux",
      report: { header: {}, sharedObjects: [] },
      existsSyncFn: () => false,
      spawnSyncFn: () => ({ stdout: "ldd (Ubuntu GLIBC 2.39-0ubuntu8) 2.39\n", stderr: "" }),
    }),
    false
  );
});

test("validateCliPackageManifest verifies packages/mires-cli/package.json and rejects drift or postinstall", () => {
  const pkg = validateCliPackageManifest(CLI_PKG_JSON_PATH, CLI_PKG.version);
  assert.equal(pkg.name, "@mires/cli");
  assert.equal(pkg.publishConfig.access, "public");
  assert.equal(Object.keys(pkg.optionalDependencies).length, 6);
  assert.equal(pkg.scripts?.postinstall, undefined);

  const tmp = makeTempDir("mires-cli-manifest-");
  try {
    fs.mkdirSync(path.join(tmp.dir, "bin"), { recursive: true });
    fs.writeFileSync(path.join(tmp.dir, "bin", "cargo-mires.mjs"), "#!/usr/bin/env node\n", "utf8");

    const badPostinstall = path.join(tmp.dir, "bad-postinstall.json");
    fs.writeFileSync(
      badPostinstall,
      JSON.stringify({ ...CLI_PKG, scripts: { postinstall: "node install.js" } }, null, 2),
      "utf8"
    );
    assert.throws(() => validateCliPackageManifest(badPostinstall, CLI_PKG.version), /postinstall/);

    const badOptVer = path.join(tmp.dir, "bad-opt-ver.json");
    fs.writeFileSync(
      badOptVer,
      JSON.stringify(
        {
          ...CLI_PKG,
          optionalDependencies: {
            ...CLI_PKG.optionalDependencies,
            "@mires/cli-darwin-arm64": "9.9.9",
          },
        },
        null,
        2
      ),
      "utf8"
    );
    assert.throws(
      () => validateCliPackageManifest(badOptVer, CLI_PKG.version),
      /@mires\/cli-darwin-arm64/
    );
  } finally {
    tmp.cleanup();
  }
});

test("stage-platform-packages.mjs stages all 6 platform packages from release archives and validates manifests", () => {
  const tmp = makeTempDir("mires-cli-stage-");
  try {
    const assetsDir = path.join(tmp.dir, "release-assets");
    const rawDir = path.join(tmp.dir, "raw");
    const outDir = path.join(tmp.dir, "staged");
    fs.mkdirSync(assetsDir, { recursive: true });
    fs.mkdirSync(rawDir, { recursive: true });

    // Create realistic release archives matching `.github/workflows/release.yml` filenames.
    for (const target of PLATFORM_TARGETS) {
      const targetRawDir = path.join(rawDir, target.rustTarget);
      fs.mkdirSync(targetRawDir, { recursive: true });
      const binFile = path.join(targetRawDir, target.binaryName);
      fs.writeFileSync(binFile, `#!/bin/sh\necho "mock:${target.rustTarget}"\n`, "utf8");
      if (target.platform !== "win32") {
        fs.chmodSync(binFile, 0o755);
      }

      const archivePath = path.join(
        assetsDir,
        `cargo-mires-v${CLI_PKG.version}-${target.rustTarget}${target.archiveExt}`
      );
      if (target.archiveExt === ".tar.gz") {
        const tarRes = spawnSync("tar", ["-czf", archivePath, "-C", targetRawDir, target.binaryName], {
          encoding: "utf8",
        });
        assert.equal(tarRes.status, 0, `tar failed: ${tarRes.stderr}`);
      } else {
        createMockZipArchive(binFile, archivePath);
      }
    }

    // 1. CLI --check (manifest only)
    const checkOnly = spawnSync(
      process.execPath,
      [STAGE_SCRIPT_PATH, "--check", "--version", CLI_PKG.version],
      { encoding: "utf8" }
    );
    assert.equal(checkOnly.status, 0, checkOnly.stderr);
    assert.match(checkOnly.stdout, /Verified @mires\/cli/);

    // 1b. CLI --check invoked through a symlinked path (e.g. macOS /var -> /private/var)
    if (process.platform !== "win32") {
      const symlinkScript = path.join(tmp.dir, "stage-platform-packages-link.mjs");
      fs.symlinkSync(STAGE_SCRIPT_PATH, symlinkScript);
      const viaSymlink = spawnSync(
        process.execPath,
        [symlinkScript, "--check", "--version", CLI_PKG.version],
        { encoding: "utf8" }
      );
      assert.equal(viaSymlink.status, 0, viaSymlink.stderr);
      assert.match(viaSymlink.stdout, /Verified @mires\/cli/);
    }

    // 2. CLI --check with --assets-dir (dry-run into temp dir)
    const dryRun = spawnSync(
      process.execPath,
      [STAGE_SCRIPT_PATH, "--check", "--version", CLI_PKG.version, "--assets-dir", assetsDir],
      { encoding: "utf8" }
    );
    assert.equal(dryRun.status, 0, dryRun.stderr);
    assert.match(dryRun.stdout, /dry-run check passed/);

    // 3. Full programmatic & CLI staging into outDir
    const manifest = stagePlatformPackages({
      assetsDir,
      outDir,
      version: CLI_PKG.version,
      check: true,
    });
    assert.equal(manifest.version, CLI_PKG.version);
    assert.equal(manifest.packages.length, 6);

    const writtenManifest = JSON.parse(
      fs.readFileSync(path.join(outDir, "staged-packages.json"), "utf8")
    );
    assert.equal(writtenManifest.packages.length, 6);

    for (const target of PLATFORM_TARGETS) {
      const pkgDir = path.join(outDir, target.dirName);
      const pkgJson = JSON.parse(fs.readFileSync(path.join(pkgDir, "package.json"), "utf8"));
      const expectedJson = buildPlatformPackageJson(target, CLI_PKG, CLI_PKG.version);
      assert.deepEqual(pkgJson, expectedJson);
      assert.deepEqual(pkgJson.os, [...target.os]);
      assert.deepEqual(pkgJson.cpu, [...target.cpu]);
      if (target.libc) {
        assert.deepEqual(pkgJson.libc, ["glibc"]);
      } else {
        assert.equal(pkgJson.libc, undefined);
      }
      assert.equal(pkgJson.version, CLI_PKG.version);
      assert.deepEqual(pkgJson.files, [target.binRelPath, "README.md"]);
      assert.equal(pkgJson.publishConfig.access, "public");
      assert.equal(pkgJson.preferUnplugged, true);
      assert.equal(pkgJson.scripts, undefined);

      const binPath = path.join(pkgDir, target.binRelPath);
      assert.ok(fs.existsSync(binPath), `missing staged binary at ${binPath}`);
      assert.match(fs.readFileSync(binPath, "utf8"), new RegExp(`mock:${target.rustTarget}`));
      if (target.platform !== "win32" && process.platform !== "win32") {
        assert.notEqual(fs.statSync(binPath).mode & 0o111, 0, `expected executable bit on ${binPath}`);
      }

      const readme = fs.readFileSync(path.join(pkgDir, "README.md"), "utf8");
      assert.match(readme, new RegExp(target.packageName.replace("/", "\\/")));
    }
  } finally {
    tmp.cleanup();
  }
});

test("bin/cargo-mires.mjs launches staged optional platform binary end-to-end and forwards args, exit codes, and overrides", () => {
  const hostTarget = getPlatformTarget({ platform: process.platform, arch: process.arch });
  const tmp = makeTempDir("mires-cli-e2e-");
  try {
    // 1. Direct MIRES_CLI_BINARY override execution (works on every host platform/arch)
    const overrideBin =
      process.platform === "win32"
        ? path.join(tmp.dir, "mock-override.cmd")
        : path.join(tmp.dir, "mock-override.sh");
    if (process.platform === "win32") {
      fs.writeFileSync(
        overrideBin,
        "@echo off\r\necho OVERRIDE_ARGS=%*\r\nexit /b 7\r\n",
        "utf8"
      );
    } else {
      fs.writeFileSync(
        overrideBin,
        `#!${process.execPath}\nconsole.log("OVERRIDE_ARGS=" + JSON.stringify(process.argv.slice(2)));\nprocess.exit(7);\n`,
        "utf8"
      );
      fs.chmodSync(overrideBin, 0o755);
    }

    const overrideRes = spawnSync(process.execPath, [LAUNCHER_PATH, "--version", "extra"], {
      env: { ...process.env, MIRES_CLI_BINARY: overrideBin },
      encoding: "utf8",
    });
    assert.equal(overrideRes.status, 7, `stderr: ${overrideRes.stderr}`);
    assert.match(overrideRes.stdout, /OVERRIDE_ARGS=.*--version.*extra/);

    // 2. End-to-end resolution via staged `node_modules/@mires/cli` + `node_modules/@mires/cli-<host>`
    if (hostTarget && process.platform !== "win32") {
      const assetsDir = path.join(tmp.dir, "assets");
      for (const target of PLATFORM_TARGETS) {
        const dir = path.join(assetsDir, target.rustTarget);
        fs.mkdirSync(dir, { recursive: true });
        const binFile = path.join(dir, target.binaryName);
        fs.writeFileSync(
          binFile,
          `#!${process.execPath}\n` +
            `if (process.argv[2] === "--fail") { process.stderr.write("mock-err\\n"); process.exit(42); }\n` +
            `if (process.argv[2] === "--sigterm") { process.kill(process.pid, "SIGTERM"); }\n` +
            `process.stdout.write("STAGED_OK:" + JSON.stringify(process.argv.slice(2)) + "\\n");\n`,
          "utf8"
        );
        if (target.platform !== "win32") {
          fs.chmodSync(binFile, 0o755);
        }
      }

      const nmScopeDir = path.join(tmp.dir, "node_modules", "@mires");
      stagePlatformPackages({
        assetsDir,
        outDir: nmScopeDir,
        version: CLI_PKG.version,
        check: true,
      });

      // Copy @mires/cli into node_modules/@mires/cli so createRequire resolves sibling optional deps.
      const installedCliDir = path.join(nmScopeDir, "cli");
      fs.mkdirSync(path.join(installedCliDir, "bin"), { recursive: true });
      fs.copyFileSync(CLI_PKG_JSON_PATH, path.join(installedCliDir, "package.json"));
      fs.copyFileSync(path.join(__dirname, "index.mjs"), path.join(installedCliDir, "index.mjs"));
      fs.copyFileSync(LAUNCHER_PATH, path.join(installedCliDir, "bin", "cargo-mires.mjs"));
      fs.chmodSync(path.join(installedCliDir, "bin", "cargo-mires.mjs"), 0o755);

      const installedLauncher = path.join(installedCliDir, "bin", "cargo-mires.mjs");
      const cleanEnv = { ...process.env };
      delete cleanEnv.MIRES_CLI_BINARY;

      const okRes = spawnSync(process.execPath, [installedLauncher, "build", "--release"], {
        env: cleanEnv,
        encoding: "utf8",
      });
      assert.equal(okRes.status, 0, `stderr: ${okRes.stderr}`);
      assert.equal(okRes.stdout.trim(), 'STAGED_OK:["build","--release"]');

      const failRes = spawnSync(process.execPath, [installedLauncher, "--fail"], {
        env: cleanEnv,
        encoding: "utf8",
      });
      assert.equal(failRes.status, 42);
      assert.match(failRes.stderr, /mock-err/);

      const sigRes = spawnSync(process.execPath, [installedLauncher, "--sigterm"], {
        env: cleanEnv,
        encoding: "utf8",
      });
      assert.equal(sigRes.signal, "SIGTERM");

      // Removing the host platform package produces a clear actionable error naming the exact package.
      fs.rmSync(path.join(nmScopeDir, hostTarget.dirName), { recursive: true, force: true });
      const missingRes = spawnSync(process.execPath, [installedLauncher, "--version"], {
        env: cleanEnv,
        encoding: "utf8",
      });
      assert.equal(missingRes.status, 1);
      assert.match(missingRes.stderr, new RegExp(hostTarget.packageName.replace("/", "\\/")));
      assert.match(missingRes.stderr, /--no-optional/);
    }
  } finally {
    tmp.cleanup();
  }
});
