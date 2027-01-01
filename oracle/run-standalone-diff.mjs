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
//                                       [--filter substr] [-j N] [--dynamic-witness] [--dump-js dir]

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
let dynamicWitness = process.env.MIRES_DYNAMIC_WITNESS === "1";
let dumpJsDir = "";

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
  } else if (arg === "--dynamic-witness") {
    dynamicWitness = true;
  } else if (arg === "--dump-js" && i + 1 < argv.length) {
    dumpJsDir = path.resolve(argv[++i]);
  } else if (arg.startsWith("--dump-js=")) {
    dumpJsDir = path.resolve(arg.slice("--dump-js=".length));
  } else if (arg === "--help" || arg === "-h") {
    console.log(
      "Usage: node oracle/run-standalone-diff.mjs [--profiles dev,release-fast,release-speed,release-size] [--filter substr] [-j N] [--dynamic-witness] [--dump-js dir]"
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

function execAsync(cmd, args, cwd, extraEnv) {
  const mergedEnv = extraEnv ? { ...env, ...extraEnv } : env;
  return new Promise((resolve) => {
    execFile(cmd, args, { cwd, env: mergedEnv, maxBuffer: 1 << 26 }, (err, stdout, stderr) => {
      resolve({
        ok: !err,
        stdout: (stdout || "").trim(),
        stderr: stderr || "",
      });
    });
  });
}

// Parse optional per-case header directives:
//   // expect: <exact stdout>
//   // expect-abort
//   // js: <module evaluation expression>
//   // panic: unwind[,full|short|message]
//   // env: KEY=VAL [KEY2=VAL2 ...]
//   // repr(<profile1,profile2|*>): [!]<literal | /regex/>
function parseCaseDirectives(code) {
  const expectMatch = code.match(/^\/\/ expect:\s*(.+)$/m);
  const expectAbort = /^\/\/ expect-abort\s*$/m.test(code);
  const jsExprMatch = code.match(/^\/\/ js:\s*(.+)$/m);
  const panicMatch = code.match(/^\/\/ panic:\s*([a-z0-9_-]+)(?:,([a-z0-9_-]+))?\s*$/m);
  const envVars = {};
  const envRe = /^\/\/ env:\s*(.+)$/gm;
  for (let m; (m = envRe.exec(code)) !== null; ) {
    for (const tok of m[1].trim().split(/\s+/)) {
      const eq = tok.indexOf("=");
      if (eq > 0) envVars[tok.slice(0, eq)] = tok.slice(eq + 1);
    }
  }
  const reprChecks = [];
  const reprRe = /^\/\/ repr\(([^)]+)\):\s*(.+)$/gm;
  for (let m; (m = reprRe.exec(code)) !== null; ) {
    const targetProfiles = m[1]
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    let raw = m[2].trim();
    const negated = raw.startsWith("!");
    if (negated) raw = raw.slice(1).trim();
    let matcher;
    if (raw.startsWith("/") && raw.lastIndexOf("/") > 0) {
      const lastSlash = raw.lastIndexOf("/");
      const pattern = raw.slice(1, lastSlash);
      const flags = raw.slice(lastSlash + 1);
      const re = new RegExp(pattern, flags);
      matcher = (text) => re.test(text);
    } else {
      matcher = (text) => text.includes(raw);
    }
    reprChecks.push({ targetProfiles, raw: m[2].trim(), negated, matcher });
  }
  return {
    expect: expectMatch ? expectMatch[1].trim() : null,
    expectAbort,
    jsExpr: jsExprMatch ? jsExprMatch[1].trim() : null,
    panicMode: panicMatch ? panicMatch[1].trim() : null,
    panicFmt: panicMatch && panicMatch[2] ? panicMatch[2].trim() : null,
    envVars,
    reprChecks,
  };
}

const tmpRoot = mkdtempSync(path.join(os.tmpdir(), "mires-standalone-diff-"));
const nativeExpected = new Map();

async function buildNative(name) {
  const code = readFileSync(path.join(casesDir, `${name}.rs`), "utf8");
  const directives = parseCaseDirectives(code);
  if (directives.expect !== null) {
    nativeExpected.set(name, { stdout: directives.expect, expectAbort: directives.expectAbort });
    return;
  }
  const dir = path.join(tmpRoot, "native", name);
  mkdirSync(dir, { recursive: true });
  writeFileSync(path.join(dir, "native.rs"), `${code}\nfn main() { show(); }\n`);
  const optBin = path.join(dir, process.platform === "win32" ? "native-opt.exe" : "native-opt");
  const dbgBin = path.join(dir, process.platform === "win32" ? "native-dbg.exe" : "native-dbg");
  const [optBuild, dbgBuild] = await Promise.all([
    execAsync("rustc", ["--edition=2021", "-O", "-Awarnings", "-o", optBin, "native.rs"], dir),
    execAsync("rustc", ["--edition=2021", "-Awarnings", "-o", dbgBin, "native.rs"], dir),
  ]);
  if (!optBuild.ok) {
    throw new Error(`native rustc -O failed for ${name}:\n${optBuild.stderr}`);
  }
  if (!dbgBuild.ok) {
    throw new Error(`native rustc (debug) failed for ${name}:\n${dbgBuild.stderr}`);
  }
  const [optRun, dbgRun] = await Promise.all([
    execAsync(optBin, [], dir),
    execAsync(dbgBin, [], dir),
  ]);
  if (directives.expectAbort) {
    if (optRun.ok) {
      throw new Error(`native -O binary unexpectedly succeeded for expect-abort case ${name}`);
    }
    if (dbgRun.ok) {
      throw new Error(`native debug binary unexpectedly succeeded for expect-abort case ${name}`);
    }
  } else {
    if (!optRun.ok) {
      throw new Error(`native -O binary failed for ${name}:\n${optRun.stderr}`);
    }
    if (!dbgRun.ok) {
      throw new Error(`native debug binary failed for ${name}:\n${dbgRun.stderr}`);
    }
  }
  if (optRun.stdout !== dbgRun.stdout) {
    throw new Error(
      `invalid oracle for ${name}: native -O (${JSON.stringify(optRun.stdout)}) != native debug (${JSON.stringify(dbgRun.stdout)})`
    );
  }
  nativeExpected.set(name, { stdout: optRun.stdout, expectAbort: directives.expectAbort });
}

async function checkCase(profile, name, slot) {
  const dir = path.join(tmpRoot, profile, name);
  const srcDir = path.join(dir, "src");
  const outDir = path.join(dir, "out");
  mkdirSync(srcDir, { recursive: true });
  const code = readFileSync(path.join(casesDir, `${name}.rs`), "utf8");
  const directives = parseCaseDirectives(code);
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
  writeFileSync(
    path.join(srcDir, "lib.rs"),
    directives.jsExpr
      ? `${code}\n`
      : `${code}\n#[mires::js_export(name = "run_case")]\npub fn run_case() { show(); }\n`
  );

  const isMirInline = profile === "release-speed-mir-inline";
  const cargoProfile = isMirInline ? "release-speed" : profile;
  const activeReprChecks = directives.reprChecks.filter(
    (c) => c.targetProfiles.includes("*") || c.targetProfiles.includes(profile)
  );
  const buildArgs = [
    "build",
    "--profile",
    cargoProfile,
    "--no-dev-esm",
    "--out-dir",
    outDir,
    "--target-dir",
    path.join(tmpRoot, isMirInline ? `target-mir-inline-${slot}` : `target-${slot}`),
    "--mires-root",
    repoRoot,
  ];
  if (directives.panicMode) {
    buildArgs.push("--panic", directives.panicMode);
    if (directives.panicFmt) {
      buildArgs.push("--panic-fmt", directives.panicFmt);
    } else if (directives.panicMode === "unwind") {
      buildArgs.push("--panic-fmt", "full");
    }
  }
  const buildEnv = { ...directives.envVars };
  if (activeReprChecks.length > 0) buildEnv.MIRES_EXPLAIN_REPR = "1";
  if (isMirInline) buildEnv.RUSTFLAGS = "-Zinline-mir=yes";
  if (dynamicWitness) {
    buildEnv.MIRES_DYNAMIC_WITNESS = "1";
    buildEnv.MIRES_WITNESS_CHECK = "1";
    buildEnv.MIRES_WITNESS_STRICT = "1";
  }
  const built = await execAsync(
    cargoMires,
    buildArgs,
    dir,
    Object.keys(buildEnv).length > 0 ? buildEnv : undefined
  );
  if (!built.ok) {
    return `mires build failed (${profile}): ${built.stderr.slice(-500)}`;
  }

  if (dumpJsDir) {
    const profileDumpDir = path.join(dumpJsDir, profile);
    mkdirSync(profileDumpDir, { recursive: true });
    copyFileSync(path.join(outDir, "case.mjs"), path.join(profileDumpDir, `${name}.mjs`));
  }

  if (activeReprChecks.length > 0) {
    const reprLines = built.stderr
      .split("\n")
      .filter((line) => /^\[(?:repr(?:\.decision)?|rc_cell(?:\.rc)?)\]/.test(line.trim()))
      .join("\n");
    for (const check of activeReprChecks) {
      const matched = check.matcher(reprLines);
      if (check.negated ? matched : !matched) {
        return `repr pin failed (${profile}): expected ${JSON.stringify(check.raw)} in:\n${reprLines || "<no [repr]/[rc_cell] output>"}`;
      }
    }
  }

  const modUrl = pathToFileURL(path.join(outDir, "case.mjs")).href;
  const nodeEval = directives.jsExpr
    ? `const m = await import(${JSON.stringify(modUrl)}); console.log(${directives.jsExpr});`
    : `(await import(${JSON.stringify(modUrl)})).run_case()`;
  const js = await execAsync(process.execPath, ["--input-type=module", "-e", nodeEval], dir);
  const want = nativeExpected.get(name);
  if (want.expectAbort) {
    if (js.ok) {
      return `expected abort (${profile}) but exited ok with stdout=${JSON.stringify(js.stdout)} (native: ${JSON.stringify(want.stdout)})`;
    }
    if (js.stdout !== want.stdout) {
      return `pre-abort stdout mismatch (${profile}): native=${JSON.stringify(want.stdout)} mires=${JSON.stringify(js.stdout)}`;
    }
    return "";
  }
  if (!js.ok) {
    const errLine =
      (js.stderr.match(/^.*Error.*$/m) ?? [js.stderr.trim().split("\n").pop() ?? "crash"])[0];
    return `crash (${profile}): ${errLine.slice(0, 180)} (native: ${JSON.stringify(want.stdout)})`;
  }
  if (js.stdout !== want.stdout) {
    return `mismatch (${profile}): native=${JSON.stringify(want.stdout)} mires=${JSON.stringify(js.stdout)}`;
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
