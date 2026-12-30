#!/usr/bin/env node
// Standalone small-program differential regression oracle.
//
// Compiles every `.rs` case in `oracle/standalone-diff/cases/` as its OWN standalone `cdylib`
// crate via `cargo mires build` (matching what users ship, so whole-program analyses cannot be
// masked by unrelated items in a combined test binary), runs the emitted `.mjs` in Node, and
// asserts exact stdout + exit parity against native `rustc -O` across all requested profiles.
//
// Usage:
//   node oracle/run-standalone-diff.mjs [--profiles dev,release-fast,release-speed,release-size]
//                                       [--filter substr] [-j N]

import { execFile } from "node:child_process";
import {
  copyFileSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  readdirSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(here, "..");
const casesDir = path.join(here, "standalone-diff", "cases");

const argv = process.argv.slice(2);
let profiles = ["dev", "release-fast", "release-speed", "release-size"];
let filter = "";
let jobs = Math.min(4, Math.max(1, os.cpus().length > 2 ? 3 : 1));

for (let i = 0; i < argv.length; i += 1) {
  const arg = argv[i];
  if (arg === "--profiles" && i + 1 < argv.length) {
    profiles = argv[++i]
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
  } else if (arg.startsWith("--profiles=")) {
    profiles = arg
      .slice("--profiles=".length)
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
  } else if (arg === "--filter" && i + 1 < argv.length) {
    filter = argv[++i];
  } else if (arg.startsWith("--filter=")) {
    filter = arg.slice("--filter=".length);
  } else if ((arg === "-j" || arg === "--jobs") && i + 1 < argv.length) {
    const parsed = Number.parseInt(argv[++i], 10);
    if (Number.isFinite(parsed) && parsed > 0) jobs = parsed;
  } else if (arg === "--help" || arg === "-h") {
    console.log(
      "Usage: node oracle/run-standalone-diff.mjs [--profiles dev,release-fast,release-speed,release-size] [--filter substr] [-j N]"
    );
    process.exit(0);
  } else {
    console.error(`unknown argument: ${arg}`);
    process.exit(2);
  }
}

const cargoMires = path.join(
  repoRoot,
  "target",
  "release",
  process.platform === "win32" ? "cargo-mires.exe" : "cargo-mires"
);
if (!existsSync(cargoMires)) {
  console.error(
    `missing ${cargoMires}; build the toolchain first (bash scripts/build.sh --locked)`
  );
  process.exit(1);
}

const caseFiles = readdirSync(casesDir)
  .filter((f) => f.endsWith(".rs") && (!filter || f.includes(filter)))
  .sort();
if (caseFiles.length === 0) {
  console.error(`no standalone diff cases matched filter=${JSON.stringify(filter)}`);
  process.exit(1);
}

const env = { ...process.env, MIRES_DAEMON_DISABLE: "1", CARGO_BUILD_JOBS: "2" };
delete env.CARGO_INCREMENTAL;

function execAsync(cmd, args, cwd) {
  return new Promise((resolve) => {
    execFile(cmd, args, { cwd, env, maxBuffer: 1 << 26 }, (err, stdout, stderr) => {
      resolve({
        ok: !err,
        stdout: (stdout || "").trim(),
        stderr: stderr || "",
      });
    });
  });
}

const tmpRoot = mkdtempSync(path.join(os.tmpdir(), "mires-standalone-diff-"));
const nativeExpected = new Map();

async function buildNative(name) {
  const code = readFileSync(path.join(casesDir, `${name}.rs`), "utf8");
  const expectMatch = code.match(/^\/\/ expect:\s*(.+)$/m);
  if (expectMatch) {
    nativeExpected.set(name, expectMatch[1].trim());
    return;
  }
  const dir = path.join(tmpRoot, "native", name);
  mkdirSync(dir, { recursive: true });
  writeFileSync(path.join(dir, "native.rs"), `${code}\nfn main() { show(); }\n`);
  const binPath = path.join(dir, process.platform === "win32" ? "native.exe" : "native");
  const build = await execAsync(
    "rustc",
    ["--edition=2021", "-O", "-Awarnings", "-o", binPath, "native.rs"],
    dir
  );
  if (!build.ok) {
    throw new Error(`native rustc failed for ${name}:\n${build.stderr}`);
  }
  const run = await execAsync(binPath, [], dir);
  if (!run.ok) {
    throw new Error(`native binary failed for ${name}:\n${run.stderr}`);
  }
  nativeExpected.set(name, run.stdout);
}

async function checkCase(profile, name, slot) {
  const dir = path.join(tmpRoot, profile, name);
  const srcDir = path.join(dir, "src");
  const outDir = path.join(dir, "out");
  mkdirSync(srcDir, { recursive: true });
  const code = readFileSync(path.join(casesDir, `${name}.rs`), "utf8");
  writeFileSync(
    path.join(dir, "Cargo.toml"),
    `[package]
name = "case"
version = "0.1.0"
edition = "2021"

[workspace]

[lib]
crate-type = ["cdylib", "rlib"]

[dependencies]
mires = { path = ${JSON.stringify(path.join(repoRoot, "mires"))} }
`
  );
  copyFileSync(
    path.join(repoRoot, "rust-toolchain.toml"),
    path.join(dir, "rust-toolchain.toml")
  );
  copyFileSync(path.join(repoRoot, "Cargo.lock"), path.join(dir, "Cargo.lock"));
  const jsExprMatch = code.match(/^\/\/ js:\s*(.+)$/m);
  writeFileSync(
    path.join(srcDir, "lib.rs"),
    jsExprMatch
      ? `${code}\n`
      : `${code}\n#[mires::js_export(name = "run_case")]\npub fn run_case() { show(); }\n`
  );

  const built = await execAsync(
    cargoMires,
    [
      "build",
      "--profile",
      profile,
      "--no-dev-esm",
      "--out-dir",
      outDir,
      "--target-dir",
      path.join(tmpRoot, `target-${slot}`),
      "--mires-root",
      repoRoot,
    ],
    dir
  );
  if (!built.ok) {
    return `mires build failed (${profile}): ${built.stderr.slice(-500)}`;
  }

  const modUrl = pathToFileURL(path.join(outDir, "case.mjs")).href;
  const nodeEval = jsExprMatch
    ? `const m = await import(${JSON.stringify(modUrl)}); console.log(${jsExprMatch[1].trim()});`
    : `(await import(${JSON.stringify(modUrl)})).run_case()`;
  const js = await execAsync(process.execPath, ["--input-type=module", "-e", nodeEval], dir);
  const want = nativeExpected.get(name);
  if (!js.ok) {
    const errLine =
      (js.stderr.match(/^.*Error.*$/m) ?? [js.stderr.trim().split("\n").pop() ?? "crash"])[0];
    return `crash (${profile}): ${errLine.slice(0, 180)} (native: ${JSON.stringify(want)})`;
  }
  if (js.stdout !== want) {
    return `mismatch (${profile}): native=${JSON.stringify(want)} mires=${JSON.stringify(js.stdout)}`;
  }
  return "";
}

try {
  const names = caseFiles.map((f) => f.slice(0, -3));
  const nativeQueue = [...names];
  await Promise.all(
    Array.from({ length: jobs }, async () => {
      for (let n; (n = nativeQueue.shift()); ) {
        await buildNative(n);
      }
    })
  );

  let totalFailures = 0;
  for (const profile of profiles) {
    const results = new Map();
    const queue = [...names];
    await Promise.all(
      Array.from({ length: jobs }, async (_, slot) => {
        for (let n; (n = queue.shift()); ) {
          results.set(n, await checkCase(profile, n, slot));
        }
      })
    );
    let profileBad = 0;
    for (const n of names) {
      const err = results.get(n);
      if (err) {
        profileBad += 1;
        console.error(`FAIL ${n} [${profile}]: ${err}`);
      }
    }
    totalFailures += profileBad;
    console.log(
      `standalone-diff [${profile}]: ${names.length - profileBad}/${names.length} passed`
    );
  }

  if (totalFailures > 0) {
    process.exitCode = 1;
  }
} finally {
  rmSync(tmpRoot, { recursive: true, force: true });
}
