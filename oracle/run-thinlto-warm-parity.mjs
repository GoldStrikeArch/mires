#!/usr/bin/env node
// ThinLTO Warm-Daemon vs Clean-Build Byte-Parity Meta-Oracle.
//
// Takes a curated handful of `oracle/standalone-diff/cases/` programs, builds each as a multi-CGU
// ThinLTO crate against a warm persistent `mires-link --daemon` + disk cache, applies targeted
// 1-line edits:
//   1. Change a constant inside a closure
//   2. Add a `Drop` impl, then remove it
//   3. Toggle a `Weak` observer (crossing the `rcfree` <-> `rc_counted` tier boundary)
//   4. Toggle string/map mutation constants
// and asserts after EVERY edit that:
//   - Warm daemon `.mjs` output is BYTE-FOR-BYTE IDENTICAL to a completely clean build
//     (`MIRES_DAEMON_DISABLE=1 MIRES_CACHE_DISABLE=1 MIRES_NO_LEAF_FASTPATH=1`, fresh target dir)
//   - Warm & clean runtime output match native `rustc` output.
//
// Usage:
//   node oracle/run-thinlto-warm-parity.mjs [--profiles release-speed,release-fast] [--keep]

import { execFile, spawn } from "node:child_process";
import {
  copyFileSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(here, "..");
const casesDir = path.join(here, "standalone-diff", "cases");
const cargoMires = path.join(
  repoRoot,
  "target",
  "release",
  process.platform === "win32" ? "cargo-mires.exe" : "cargo-mires"
);
const miresLink = path.join(
  repoRoot,
  "target",
  "release",
  process.platform === "win32" ? "mires-link.exe" : "mires-link"
);

let profiles = ["release-speed", "release-fast"];
let keep = false;
const argv = process.argv.slice(2);
for (let i = 0; i < argv.length; i += 1) {
  const a = argv[i];
  if (a === "--profiles" && i + 1 < argv.length) {
    profiles = argv[++i]
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
  } else if (a === "--keep") {
    keep = true;
  } else if (a === "-h" || a === "--help") {
    console.log("Usage: node oracle/run-thinlto-warm-parity.mjs [--profiles release-speed,release-fast] [--keep]");
    process.exit(0);
  } else {
    console.error(`run-thinlto-warm-parity.mjs: unknown arg: ${a}`);
    process.exit(2);
  }
}

if (!existsSync(cargoMires) || !existsSync(miresLink)) {
  console.error("missing release binaries; run `bash scripts/build.sh --locked` first");
  process.exit(1);
}

const cleanBaseEnv = { ...process.env };
delete cleanBaseEnv.CARGO_INCREMENTAL;
delete cleanBaseEnv.MIRES_DAEMON_DISABLE;
delete cleanBaseEnv.MIRES_DAEMON_SOCK;
delete cleanBaseEnv.MIRES_CACHE_DISABLE;
delete cleanBaseEnv.MIRES_CACHE_DIR;
delete cleanBaseEnv.MIRES_LEAF_FASTPATH;
delete cleanBaseEnv.MIRES_NO_LEAF_FASTPATH;

function execAsync(cmd, args, cwd, extraEnv, timeoutMs = 120000) {
  const env = { ...cleanBaseEnv, ...extraEnv };
  return new Promise((resolve) => {
    execFile(cmd, args, { cwd, env, maxBuffer: 1 << 26, timeout: timeoutMs }, (err, stdout, stderr) => {
      resolve({
        ok: !err,
        stdout: (stdout || "").trim(),
        stderr: stderr || "",
      });
    });
  });
}

function readCase(filename) {
  return readFileSync(path.join(casesDir, filename), "utf8");
}

function mustReplace(src, needle, replacement, label) {
  if (!src.includes(needle)) {
    throw new Error(`edit template mismatch for ${label}: could not find ${JSON.stringify(needle)}`);
  }
  return src.replace(needle, replacement);
}

// Curated edit sequences derived directly from `oracle/standalone-diff/cases/*.rs`.
function buildScenarios() {
  const h04 = readCase("h04_rc_rcfree_tier_pin.rs");
  const h14 = readCase("h14_type_erased_dyn_fn_store.rs");
  const d4 = readCase("d4_box_field.rs");
  const g09 = readCase("g09_map_take_after_len.rs");
  const h06 = readCase("h06_str_unicode_plain_snapshot.rs");

  return [
    {
      name: "rc_toggle_weak_and_drop",
      steps: [
        { label: "v0_rcfree_baseline", code: h04 },
        {
          // 1-line edit: introduce a Weak observer (forces rcfree -> rc_counted across warm cache).
          label: "v1_add_weak_observer",
          code: mustReplace(
            h04,
            "let n2 = Rc::clone(&n1);",
            "let n2 = Rc::clone(&n1); let _w = Rc::downgrade(&n1);",
            "h04 add weak"
          ),
        },
        {
          // 1-line edit: add a Drop impl to Node while Weak is still present.
          label: "v2_add_drop_impl",
          code: `${mustReplace(
            h04,
            "let n2 = Rc::clone(&n1);",
            "let n2 = Rc::clone(&n1); let _w = Rc::downgrade(&n1);",
            "h04 add weak+drop"
          )}\nimpl Drop for Node { fn drop(&mut self) { println!("drop:{}", self.id); } }\n`,
        },
        {
          // 1-line edit: remove Drop impl and remove Weak observer (returns to rcfree!).
          label: "v3_remove_weak_and_drop",
          code: h04,
        },
      ],
    },
    {
      name: "closure_const_edit",
      steps: [
        { label: "v0_orig_closure", code: h14 },
        {
          // 1-line edit: change a constant inside a closure body.
          label: "v1_closure_const_changed",
          code: mustReplace(
            h14,
            "v.push(4);",
            "v.push(99);",
            "h14 closure push const"
          ),
        },
        {
          // 1-line edit: change return expression constant inside the closure.
          label: "v2_closure_ret_const",
          code: mustReplace(
            h14,
            "v.len() as u32",
            "(v.len() as u32) + 17",
            "h14 closure ret const"
          ),
        },
      ],
    },
    {
      name: "box_field_add_remove_drop",
      steps: [
        { label: "v0_no_drop", code: d4 },
        {
          // 1-line edit: add Drop impl to nested Addr struct.
          label: "v1_add_drop",
          code: `${d4}\nimpl Drop for Addr { fn drop(&mut self) { println!("drop_addr:{}", self.no); } }\n`,
        },
        {
          // 1-line edit: remove Drop impl back to v0.
          label: "v2_remove_drop",
          code: d4,
        },
      ],
    },
    {
      name: "map_take_closure_and_const",
      steps: [
        { label: "v0_map_orig", code: g09 },
        {
          label: "v1_map_const_edit",
          code: mustReplace(
            g09,
            "if self.hot.len() >= 2 {",
            "if self.hot.len() >= 1 {",
            "g09 threshold edit"
          ),
        },
        {
          label: "v2_map_closure_filter",
          code: mustReplace(
            g09,
            "let drained = take_direct(&mut c.cold);",
            "c.cold.retain(|k, _| (*k & 1) == 1); let drained = take_direct(&mut c.cold);",
            "g09 closure retain"
          ),
        },
      ],
    },
    {
      name: "str_unicode_toggle_bytes",
      steps: [
        { label: "v0_str_orig", code: h06 },
        {
          // 1-line edit: change pushed string constant.
          label: "v1_str_const",
          code: mustReplace(
            h06,
            'next.push_str(":п");',
            'next.push_str(":🚀");',
            "h06 str const"
          ),
        },
        {
          // 1-line edit: introduce byte-slice observation (toggles HostUtf16 boundary).
          label: "v2_str_bytes",
          code: mustReplace(
            h06,
            '(s.len(), s.chars().count(), s.contains("ö"))',
            '(s.len(), s.as_bytes().len(), s.contains("ö"))',
            "h06 str bytes"
          ),
        },
      ],
    },
  ];
}

async function runNative(code, dir) {
  mkdirSync(dir, { recursive: true });
  writeFileSync(path.join(dir, "native.rs"), `${code}\nfn main() { show(); }\n`);
  const bin = path.join(dir, process.platform === "win32" ? "native.exe" : "native");
  const build = await execAsync("rustc", ["--edition=2021", "-O", "-Awarnings", "-o", bin, "native.rs"], dir);
  if (!build.ok) throw new Error(`native rustc failed:\n${build.stderr}`);
  const run = await execAsync(bin, [], dir);
  if (!run.ok) throw new Error(`native run failed:\n${run.stderr}`);
  return run.stdout;
}

async function runModule(mjsPath, cwd) {
  const modUrl = pathToFileURL(mjsPath).href;
  const res = await execAsync(
    process.execPath,
    ["--input-type=module", "-e", `(await import(${JSON.stringify(modUrl)})).run_case()`],
    cwd
  );
  if (!res.ok) throw new Error(`node execution failed for ${mjsPath}:\n${res.stderr}`);
  return res.stdout;
}

function writeCrate(crateDir, code) {
  mkdirSync(path.join(crateDir, "src"), { recursive: true });
  writeFileSync(
    path.join(crateDir, "Cargo.toml"),
    `[package]
name = "thinlto_case"
version = "0.1.0"
edition = "2021"

[workspace]

[lib]
crate-type = ["cdylib", "rlib"]

[dependencies]
mires = { path = ${JSON.stringify(path.join(repoRoot, "mires"))} }
`
  );
  copyFileSync(path.join(repoRoot, "rust-toolchain.toml"), path.join(crateDir, "rust-toolchain.toml"));
  copyFileSync(path.join(repoRoot, "Cargo.lock"), path.join(crateDir, "Cargo.lock"));
  writeFileSync(
    path.join(crateDir, "src", "lib.rs"),
    `${code}\n#[mires::js_export(name = "run_case")]\npub fn run_case() { show(); }\n`
  );
}

async function waitForSocket(sockPath, timeoutMs = 10000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (existsSync(sockPath)) return;
    await new Promise((r) => setTimeout(r, 50));
  }
  throw new Error(`mires-link daemon socket did not appear at ${sockPath}`);
}

const tmpRoot = mkdtempSync(path.join(os.tmpdir(), "mires-thinlto-parity-"));
const daemonSock = path.join(os.tmpdir(), `mires-thinlto-parity-${process.pid}.sock`);
rmSync(daemonSock, { force: true });

const daemonProc = spawn(
  miresLink,
  ["--daemon", "--socket", daemonSock, "--idle-timeout", "300"],
  { stdio: "ignore", env: cleanBaseEnv }
);

let failures = 0;
let checks = 0;
const startMs = Date.now();

try {
  await waitForSocket(daemonSock);
  const scenarios = buildScenarios();

  for (const profile of profiles) {
    console.log(`\n==> ThinLTO warm-daemon vs clean-build parity [${profile}]`);
    const warmCacheDir = path.join(tmpRoot, `warm-cache-${profile}`);
    mkdirSync(warmCacheDir, { recursive: true });

    for (const sc of scenarios) {
      const warmCrate = path.join(tmpRoot, profile, sc.name, "warm-crate");
      const warmTarget = path.join(tmpRoot, profile, sc.name, "warm-target");
      const warmOut = path.join(tmpRoot, profile, sc.name, "warm-out");

      for (const step of sc.steps) {
        checks += 1;
        const stepLabel = `${profile}/${sc.name}/${step.label}`;
        writeCrate(warmCrate, step.code);
        rmSync(warmOut, { recursive: true, force: true });

        const cleanCrate = path.join(tmpRoot, profile, sc.name, `clean-${step.label}-crate`);
        const cleanTarget = path.join(tmpRoot, profile, sc.name, `clean-${step.label}-target`);
        const cleanOut = path.join(tmpRoot, profile, sc.name, `clean-${step.label}-out`);
        writeCrate(cleanCrate, step.code);

        const commonArgs = [
          "build",
          "--profile",
          profile,
          "--no-dev-esm",
          "--no-dts",
          "--no-source-map",
          "--mires-root",
          repoRoot,
        ];
        // Force multi-CGU + ThinLTO so partitioned ThinLTO caching is genuinely exercised!
        const thinLtoEnv = {
          MIRES_THIN_LTO: "1",
          RUSTFLAGS: "-Ccodegen-units=4",
          CARGO_BUILD_JOBS: "2",
        };

        const [nativeOut, warmBuild, cleanBuild] = await Promise.all([
          runNative(step.code, path.join(tmpRoot, profile, sc.name, `native-${step.label}`)),
          execAsync(
            cargoMires,
            [...commonArgs, "--target-dir", warmTarget, "--out-dir", warmOut],
            warmCrate,
            {
              ...thinLtoEnv,
              MIRES_DAEMON_SOCK: daemonSock,
              MIRES_CACHE_DIR: warmCacheDir,
            }
          ),
          execAsync(
            cargoMires,
            [...commonArgs, "--target-dir", cleanTarget, "--out-dir", cleanOut],
            cleanCrate,
            {
              ...thinLtoEnv,
              MIRES_DAEMON_DISABLE: "1",
              MIRES_CACHE_DISABLE: "1",
              MIRES_NO_LEAF_FASTPATH: "1",
            }
          ),
        ]);

        if (!warmBuild.ok) {
          failures += 1;
          console.error(`  FAIL [${stepLabel}]: warm build failed:\n${warmBuild.stderr.slice(-500)}`);
          continue;
        }
        if (!cleanBuild.ok) {
          failures += 1;
          console.error(`  FAIL [${stepLabel}]: clean build failed:\n${cleanBuild.stderr.slice(-500)}`);
          continue;
        }

        const warmMjs = path.join(warmOut, "thinlto_case.mjs");
        const cleanMjs = path.join(cleanOut, "thinlto_case.mjs");
        const warmBytes = readFileSync(warmMjs);
        const cleanBytes = readFileSync(cleanMjs);
        const [warmOutText, cleanOutText] = await Promise.all([
          runModule(warmMjs, warmOut),
          runModule(cleanMjs, cleanOut),
        ]);

        if (warmOutText !== nativeOut || cleanOutText !== nativeOut) {
          failures += 1;
          console.error(
            `  FAIL [${stepLabel}]: runtime mismatch native=${JSON.stringify(nativeOut)} warm=${JSON.stringify(warmOutText)} clean=${JSON.stringify(cleanOutText)}`
          );
          continue;
        }
        if (!warmBytes.equals(cleanBytes)) {
          failures += 1;
          console.error(
            `  FAIL [${stepLabel}]: warm daemon .mjs (${warmBytes.length}B) != clean build .mjs (${cleanBytes.length}B)`
          );
          if (keep) {
            console.error(`    warm:  ${warmMjs}\n    clean: ${cleanMjs}`);
          }
          continue;
        }
        console.log(`  PASS [${stepLabel}]: ${warmBytes.length}B byte-identical, output=${JSON.stringify(warmOutText)}`);
      }
    }
  }

  const secs = ((Date.now() - startMs) / 1000).toFixed(1);
  console.log(`\nThinLTO warm-vs-clean parity: ${checks - failures}/${checks} passed (${secs}s)`);
  if (failures > 0) process.exitCode = 1;
} finally {
  try {
    daemonProc.kill("SIGTERM");
  } catch {
    // ignore
  }
  rmSync(daemonSock, { force: true });
  if (!keep && failures === 0) {
    rmSync(tmpRoot, { recursive: true, force: true });
  } else if (failures > 0) {
    console.error(`Artifacts retained at: ${tmpRoot}`);
  }
}
