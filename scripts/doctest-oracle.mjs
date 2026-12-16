#!/usr/bin/env node
// `core` / `alloc` / `std` Doctest Differential Oracle Runner for Mires (Rust -> JS).
//
// Extracts runnable fenced Rust doc-test blocks from upstream rustc sysroot
// `library/core/src/`, `library/alloc/src/`, and `library/std/src/`, batches them
// into a single synthetic Cargo test crate (one isolated `mod dt_NNNN` + `#[test]`
// per doctest), pre-validates native compilation, and executes differentially
// against native `rustc` (or `wasm32-wasip1`) via `cargo-mires test --diff --compare-stdout`.
//
// Supports curated multi-module sweep tiers (`--tier fast|broad`) as well as
// ad-hoc single-crate filtering (`--crate`, `--module`, `--limit`).
//
// Outputs:
//   - <out-dir>/receipt.json
//   - <out-dir>/scorecard.md

import { spawn, spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, "..");
const MIRES_ROOT = process.env.MIRES_ROOT
  ? path.resolve(process.env.MIRES_ROOT)
  : REPO_ROOT;

const CANONICAL_PROFILES = ["dev", "release-size", "release-speed"];
const VALID_CRATES = ["core", "alloc", "std", "all"];
const VALID_TIERS = ["fast", "broad"];
const VALID_REF_TARGETS = ["native", "wasm32-wasip1"];

// Curated module source mappings under `<sysroot>/lib/rustlib/src/rust/library/`.
// Includes fallback paths across rustc versions (e.g. `alloc/src/rcs/{rc,arc}.rs`
// and `alloc/src/io`, `core/src/io`, `alloc/src/ffi`, `core/src/ffi` re-exported
// by `std::io` and `std::ffi` in rustc 1.102+).
const CURATED_MODULE_SPECS = {
  "core::option": { crate: "core", paths: ["core/src/option.rs"] },
  "core::result": { crate: "core", paths: ["core/src/result.rs"] },
  "core::str": { crate: "core", paths: ["core/src/str"] },
  "core::slice": { crate: "core", paths: ["core/src/slice"] },
  "core::iter": { crate: "core", paths: ["core/src/iter"] },
  "core::num": { crate: "core", paths: ["core/src/num"] },
  "core::mem": { crate: "core", paths: ["core/src/mem"] },
  "core::ptr": { crate: "core", paths: ["core/src/ptr"] },
  "core::fmt": { crate: "core", paths: ["core/src/fmt"] },
  "alloc::vec": { crate: "alloc", paths: ["alloc/src/vec"] },
  "alloc::string": { crate: "alloc", paths: ["alloc/src/string.rs"] },
  "alloc::collections": { crate: "alloc", paths: ["alloc/src/collections"] },
  "alloc::boxed": { crate: "alloc", paths: ["alloc/src/boxed.rs", "alloc/src/boxed"] },
  "alloc::rc": { crate: "alloc", paths: ["alloc/src/rcs/rc.rs", "alloc/src/rc.rs"] },
  "alloc::sync": { crate: "alloc", paths: ["alloc/src/rcs/arc.rs", "alloc/src/sync.rs"] },
  "std::collections": { crate: "std", paths: ["std/src/collections"] },
  "std::path": { crate: "std", paths: ["std/src/path.rs"] },
  "std::ffi": { crate: "std", paths: ["std/src/ffi", "alloc/src/ffi", "core/src/ffi"] },
  "std::io": { crate: "std", paths: ["std/src/io", "alloc/src/io", "core/src/io"] },
};

const TIER_PRESETS = {
  fast: {
    defaultLimitPerModule: 12,
    modules: [
      "core::option",
      "core::result",
      "core::str",
      "alloc::vec",
      "alloc::string",
      "std::path",
    ],
  },
  broad: {
    defaultLimitPerModule: 20,
    modules: [
      "core::option",
      "core::result",
      "core::str",
      "core::slice",
      "core::iter",
      "core::num",
      "core::mem",
      "core::ptr",
      "core::fmt",
      "alloc::vec",
      "alloc::string",
      "alloc::collections",
      "alloc::boxed",
      "alloc::rc",
      "alloc::sync",
      "std::collections",
      "std::path",
      "std::ffi",
      "std::io",
    ],
  },
};

const ALLOWED_RUST_FENCE_TOKENS = new Set([
  "",
  "rust",
  "should_panic",
  "edition2018",
  "edition2021",
  "edition2024",
]);

function parseArgs(argv) {
  let tier = null;
  let crateSel = "core";
  let moduleFilter = "";
  let limit = null;
  let profiles = ["dev", "release-speed"];
  let refTarget = "native";
  let jobs = 2;
  let outDir = path.join(REPO_ROOT, "build", "oracle", "doctests");
  let witness = process.env.MIRES_WITNESS_CHECK ?? "1";
  let witnessStrict = process.env.MIRES_WITNESS_STRICT ?? "1";
  let cargoMires = path.join(
    MIRES_ROOT,
    "target",
    "release",
    process.platform === "win32" ? "cargo-mires.exe" : "cargo-mires",
  );
  let verbose = false;

  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if ((a === "--tier" || a === "--suite") && i + 1 < argv.length) {
      tier = argv[++i];
    } else if (a.startsWith("--tier=")) {
      tier = a.slice("--tier=".length);
    } else if (a.startsWith("--suite=")) {
      tier = a.slice("--suite=".length);
    } else if (a === "--crate" && i + 1 < argv.length) {
      crateSel = argv[++i];
    } else if (a.startsWith("--crate=")) {
      crateSel = a.slice("--crate=".length);
    } else if (a === "--module" && i + 1 < argv.length) {
      moduleFilter = argv[++i];
    } else if (a.startsWith("--module=")) {
      moduleFilter = a.slice("--module=".length);
    } else if (a === "--limit" && i + 1 < argv.length) {
      limit = Number(argv[++i]);
    } else if (a.startsWith("--limit=")) {
      limit = Number(a.slice("--limit=".length));
    } else if (a === "--profiles" && i + 1 < argv.length) {
      profiles = argv[++i].split(",").map((s) => s.trim()).filter(Boolean);
    } else if (a.startsWith("--profiles=")) {
      profiles = a.slice("--profiles=".length).split(",").map((s) => s.trim()).filter(Boolean);
    } else if (a === "--ref-target" && i + 1 < argv.length) {
      refTarget = argv[++i];
    } else if (a.startsWith("--ref-target=")) {
      refTarget = a.slice("--ref-target=".length);
    } else if (a === "--jobs" && i + 1 < argv.length) {
      jobs = Number(argv[++i]);
    } else if (a.startsWith("--jobs=")) {
      jobs = Number(a.slice("--jobs=".length));
    } else if (a === "--out-dir" && i + 1 < argv.length) {
      outDir = path.resolve(argv[++i]);
    } else if (a.startsWith("--out-dir=")) {
      outDir = path.resolve(a.slice("--out-dir=".length));
    } else if (a === "--witness" && i + 1 < argv.length) {
      witness = argv[++i];
    } else if (a.startsWith("--witness=")) {
      witness = a.slice("--witness=".length);
    } else if (a === "--witness-strict" && i + 1 < argv.length) {
      witnessStrict = argv[++i];
    } else if (a.startsWith("--witness-strict=")) {
      witnessStrict = a.slice("--witness-strict=".length);
    } else if (a === "--cargo-mires" && i + 1 < argv.length) {
      cargoMires = path.resolve(argv[++i]);
    } else if (a.startsWith("--cargo-mires=")) {
      cargoMires = path.resolve(a.slice("--cargo-mires=".length));
    } else if (a === "--verbose" || a === "-v") {
      verbose = true;
    } else if (a === "--help" || a === "-h") {
      console.log(`Usage: node scripts/doctest-oracle.mjs [OPTIONS]

Extract runnable Rust doctests from upstream core/alloc/std, batch them into a
synthetic Cargo test crate, and verify 100% differential parity (outcomes +
stdout) between native rustc (or wasm32-wasip1) and cargo-mires.

Options:
  --tier, --suite <fast|broad>      Curated multi-module sweep across core/alloc/std:
                                      fast  = 6 modules (core::option/result/str, alloc::vec/string, std::path)
                                      broad = 19 modules across core, alloc, and std
  --crate <core|alloc|std|all>      Source crate(s) in ad-hoc mode (default: core)
  --module <substring>              Filter source files by relative path substring
  --limit <N>                       Per-module max in --tier mode (defaults: fast=12, broad=20),
                                    or global max in ad-hoc mode (default: 50); 0 = unlimited
  --profiles <p1,p2,...>            Profiles: ${CANONICAL_PROFILES.join(", ")} (default: dev,release-speed)
  --ref-target <native|wasm32-wasip1> Reference target (default: native)
  --jobs <N>                        Max concurrent profile jobs (default: 2)
  --out-dir <dir>                   Output directory (default: build/oracle/doctests)
  --witness <0|1>                   Set MIRES_WITNESS_CHECK (default: 1)
  --witness-strict <0|1>            Set MIRES_WITNESS_STRICT (default: 1)
  --cargo-mires <path>              Path to cargo-mires binary
  -v, --verbose                     Print full cargo-mires output
  -h, --help                        Print this help
`);
      process.exit(0);
    } else {
      throw new Error(`Unknown argument: ${a}`);
    }
  }

  if (tier !== null && !VALID_TIERS.includes(tier)) {
    throw new Error(`Invalid --tier '${tier}'; expected one of: ${VALID_TIERS.join(", ")}`);
  }
  if (!VALID_CRATES.includes(crateSel)) {
    throw new Error(`Invalid --crate '${crateSel}'; expected one of: ${VALID_CRATES.join(", ")}`);
  }
  const effectiveLimit =
    limit !== null ? limit : tier ? TIER_PRESETS[tier].defaultLimitPerModule : 50;
  if (!Number.isInteger(effectiveLimit) || effectiveLimit < 0) {
    throw new Error(`Invalid --limit '${effectiveLimit}'; expected a non-negative integer`);
  }
  if (!VALID_REF_TARGETS.includes(refTarget)) {
    throw new Error(
      `Invalid --ref-target '${refTarget}'; expected one of: ${VALID_REF_TARGETS.join(", ")}`,
    );
  }
  if (!Number.isInteger(jobs) || jobs < 1) {
    throw new Error(`Invalid --jobs '${jobs}'; expected a positive integer`);
  }
  if (witness !== "0" && witness !== "1") {
    throw new Error(`Invalid --witness '${witness}'; expected '0' or '1'`);
  }
  if (witnessStrict !== "0" && witnessStrict !== "1") {
    throw new Error(`Invalid --witness-strict '${witnessStrict}'; expected '0' or '1'`);
  }
  if (profiles.length === 0) {
    throw new Error("At least one profile must be specified in --profiles");
  }
  const dedupProfiles = [];
  for (const raw of profiles) {
    const p = raw === "release" ? "release-speed" : raw;
    if (!CANONICAL_PROFILES.includes(p)) {
      throw new Error(
        `Unsupported profile '${raw}'; expected one of: ${CANONICAL_PROFILES.join(", ")}`,
      );
    }
    if (!dedupProfiles.includes(p)) dedupProfiles.push(p);
  }

  return {
    tier,
    crateSel: tier ? "all" : crateSel,
    moduleFilter,
    limit: effectiveLimit,
    profiles: dedupProfiles,
    refTarget,
    jobs,
    outDir,
    witness,
    witnessStrict,
    cargoMires,
    verbose,
  };
}

function execText(cmd, args) {
  const res = spawnSync(cmd, args, { cwd: REPO_ROOT, encoding: "utf8" });
  return res.status === 0 ? res.stdout.trim() : "";
}

function getRustcSysroot() {
  const s = execText("rustc", ["--print", "sysroot"]);
  if (!s) throw new Error("Failed to determine rustc sysroot via `rustc --print sysroot`");
  return s;
}

function resolveCrateRoots(crateSel, sysroot) {
  const rustLibSrc = path.join(sysroot, "lib", "rustlib", "src", "rust", "library");
  const all = {
    core: path.join(rustLibSrc, "core", "src"),
    alloc: path.join(rustLibSrc, "alloc", "src"),
    std: path.join(rustLibSrc, "std", "src"),
  };
  const selected = crateSel === "all" ? ["core", "alloc", "std"] : [crateSel];
  const out = [];
  for (const name of selected) {
    const dir = all[name];
    if (!fs.existsSync(dir)) {
      throw new Error(
        `Source directory for '${name}' not found at ${dir}. Ensure rust-src component is installed (` +
          `rustup component add rust-src).`,
      );
    }
    out.push({ crate: name, dir });
  }
  return out;
}

function collectRustFiles(rootPath) {
  const stat = fs.statSync(rootPath);
  if (stat.isFile()) {
    return rootPath.endsWith(".rs") && !rootPath.endsWith(".miri.rs") ? [rootPath] : [];
  }
  const out = [];
  const stack = [rootPath];
  while (stack.length > 0) {
    const dir = stack.pop();
    const entries = fs.readdirSync(dir, { withFileTypes: true });
    entries.sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
    for (let i = entries.length - 1; i >= 0; i--) {
      const e = entries[i];
      const full = path.join(dir, e.name);
      if (e.isDirectory()) {
        if (e.name === "tests" || e.name === "benches") continue;
        stack.push(full);
      } else if (
        e.isFile() &&
        e.name.endsWith(".rs") &&
        !e.name.endsWith(".miri.rs") &&
        e.name !== "tests.rs" &&
        e.name !== "benches.rs"
      ) {
        out.push(full);
      }
    }
  }
  // Sort deterministically with `mod.rs` first within each directory so primary
  // module docs take precedence over internal helpers/experimental primitives.
  out.sort((a, b) => {
    const aMod = path.basename(a) === "mod.rs" ? 0 : 1;
    const bMod = path.basename(b) === "mod.rs" ? 0 : 1;
    const aDir = path.dirname(a);
    const bDir = path.dirname(b);
    if (aDir === bDir && aMod !== bMod) return aMod - bMod;
    return a < b ? -1 : a > b ? 1 : 0;
  });
  return out;
}

// Classifies a markdown fence info string following rustdoc --test rules.
function classifyFenceInfo(rawInfo) {
  const info = rawInfo.trim();
  if (info === "") {
    return { run: true, shouldPanic: false };
  }
  const tokens = info
    .split(/[,\s]+/)
    .map((t) => t.trim())
    .filter(Boolean);
  let shouldPanic = false;
  for (const tok of tokens) {
    if (tok === "ignore" || tok.startsWith("ignore-")) {
      return { run: false, reason: "fence_ignore" };
    }
    if (tok === "no_run") {
      return { run: false, reason: "fence_no_run" };
    }
    if (tok === "compile_fail" || /^E\d{4}$/.test(tok)) {
      return { run: false, reason: "fence_compile_fail" };
    }
    if (tok === "edition2015") {
      return { run: false, reason: "fence_edition2015" };
    }
    if (tok === "standalone_crate" || tok === "custom") {
      return { run: false, reason: "fence_standalone" };
    }
    if (tok === "should_panic") {
      shouldPanic = true;
      continue;
    }
    if (!ALLOWED_RUST_FENCE_TOKENS.has(tok)) {
      return { run: false, reason: "non_rust_fence" };
    }
  }
  return { run: true, shouldPanic };
}

// Unhides `# ` doctest lines per rustdoc conventions while leaving `##` unescaped
// and avoiding stripping lines inside multiline raw string literals.
function unhideDoctestLines(rawLines) {
  const out = [];
  let inRawStrHashes = null; // number of `#` if inside r#"..."#, else null
  for (const raw of rawLines) {
    let line = raw;
    if (inRawStrHashes === null) {
      const m = line.match(/^(\s*)#(?!\[|!)(.*)$/);
      if (m) {
        const rest = m[2];
        if (rest.startsWith("#")) {
          // `##` unescapes to a single `#`.
          line = m[1] + rest;
        } else if (rest === "") {
          line = "";
        } else if (rest.startsWith(" ")) {
          line = m[1] + rest.slice(1);
        }
      }
    }
    out.push(line);

    // Track basic multiline raw string state (`r#"..."#`) across lines.
    let i = 0;
    while (i < line.length) {
      if (inRawStrHashes !== null) {
        const closeSeq = '"' + "#".repeat(inRawStrHashes);
        const closeIdx = line.indexOf(closeSeq, i);
        if (closeIdx === -1) break;
        inRawStrHashes = null;
        i = closeIdx + closeSeq.length;
      } else {
        const rem = line.slice(i);
        const rm = rem.match(/\br(#+)"/);
        if (!rm) break;
        inRawStrHashes = rm[1].length;
        i += rm.index + rm[0].length;
      }
    }
  }
  return out.join("\n");
}

function stripLineAndBlockCommentsForScan(code) {
  return code
    .replace(/\/\*[\s\S]*?\*\//g, " ")
    .replace(/\/\/[^\n]*/g, " ");
}

function classifySnippetContent(code, crateName) {
  const trimmed = code.trim();
  if (!trimmed) return { ok: false, reason: "empty" };
  if (/#!\s*\[\s*feature\s*\(/.test(trimmed)) {
    return { ok: false, reason: "unstable_feature" };
  }
  if (/#!\s*\[\s*no_std\s*\]/.test(trimmed)) {
    return { ok: false, reason: "no_std" };
  }
  // Reject non-allow crate-level inner attributes that cannot live inside a submodule.
  const innerAttrs = [...trimmed.matchAll(/#!\s*\[\s*([A-Za-z0-9_:]+)/g)].map((m) => m[1]);
  for (const attr of innerAttrs) {
    if (!["allow", "warn", "expect", "deny"].includes(attr)) {
      return { ok: false, reason: "crate_inner_attr" };
    }
  }
  if (/#\s*\[\s*test\s*\]/.test(trimmed)) {
    return { ok: false, reason: "nested_test_attr" };
  }
  const scanned = stripLineAndBlockCommentsForScan(trimmed);
  if (/\$(?:SelfT|Int|ActualT|SignedInt|UnsignedInt|Ty)\b/.test(scanned)) {
    return { ok: false, reason: "macro_template" };
  }
  if (
    /\bstd::(?:fs|net|thread|os|process::Command|env::(?:args|var|var_os|current_dir|set_current_dir)|io::(?:stdin|pipe))\b/.test(
      scanned,
    ) ||
    /\buse\s+std::\{[^}]*\b(?:fs|net|thread|os|process|env)\b/.test(scanned) ||
    /\b(?:File::open|File::create|OpenOptions::new|fs::(?:read|write|metadata|File|create_dir|remove_file)|thread::spawn|TcpStream|TcpListener|UdpSocket|UnixStream|last_os_error|from_raw_os_error|raw_os_error)\b/.test(
      scanned,
    ) ||
    /\.\s*(?:exists|try_exists|is_file|is_dir|is_symlink|metadata|symlink_metadata|canonicalize|read_link|read_dir|is_terminal)\s*\(\s*\)/.test(
      scanned,
    ) ||
    /\bcfg\s*\([^)]*(?:unix|windows|target_os|target_family|target_endian|target_arch)\b/.test(
      scanned,
    )
  ) {
    return { ok: false, reason: "host_os_api" };
  }
  if (/\bcrate::/.test(scanned)) {
    return { ok: false, reason: "internal_crate_path" };
  }
  if (
    /target_pointer_width\s*=\s*"64"/.test(scanned) ||
    /\b(?:usize|isize)::(?:BITS|MAX|MIN)\b/.test(scanned) ||
    /\b(?:size_of|align_of)::<[^>]*(?:usize|isize|\*const|\*mut|&|Box|Vec|String|Rc|Arc|NonNull)/.test(
      scanned,
    )
  ) {
    return { ok: false, reason: "pointer_width_dependent" };
  }
  if (
    /\{[^}]*:p\}/.test(scanned) ||
    /\bfmt::Pointer\b/.test(scanned)
  ) {
    return { ok: false, reason: "nondeterministic_ptr_fmt" };
  }
  // HashMap / HashSet iteration order is randomized per process by RandomState,
  // so doctests that print map/set contents cannot be diffed byte-for-byte on stdout.
  if (
    /\b(?:HashMap|HashSet)\b/.test(scanned) &&
    /\b(?:println|print|eprintln|eprint|dbg)!\s*\(/.test(scanned)
  ) {
    return { ok: false, reason: "nondeterministic_hash_order" };
  }
  // mires-std API gaps (Rust 1.88+ methods not yet implemented on mires-std types):
  //   - `std::io::BufWriter::into_parts` (IntoInnerError::into_parts is supported)
  //   - `std::collections::{HashMap,HashSet}::extract_if`
  if (
    crateName === "std" &&
    ((/\bBufWriter\b/.test(scanned) &&
      !/\binto_inner_err\.into_parts\s*\(\s*\)/.test(scanned) &&
      /\.into_parts\s*\(\s*\)/.test(scanned)) ||
      (/\b(?:HashMap|HashSet)\b/.test(scanned) && /\.extract_if\s*\(/.test(scanned)))
  ) {
    return { ok: false, reason: "mires_std_gap" };
  }
  // Intentional fail-closed Mires boundaries on raw-byte/type-punning unsafe ops:
  //   1. `*mut i32` -> `*mut [u32; 2]` type-punning cast in `core::ptr::swap` doc
  //   2. `ptr::write_bytes` filling a non-zero byte over multi-byte typed elements
  if (crateName === "core" && /\.as_mut_ptr\(\)\.cast::<\[u32;\s*2\]>\(\)/.test(scanned)) {
    return { ok: false, reason: "unsupported_unsafe_ptr_pun" };
  }
  if (
    crateName === "core" &&
    /\bwrite_bytes\s*\([^,]+,\s*(?!0x0+\b|0\b)[^,]+,/.test(scanned)
  ) {
    return { ok: false, reason: "unsupported_nonzero_write_bytes" };
  }
  // Known Rc/Arc raw-allocation gaps (also tracked in oracle/alloctests/skiplist.json):
  //   - `Rc/Arc::<[T]>::new_zeroed_slice` retypes zero-filled raw allocation
  //   - `Rc/Arc::from_raw(slice_ptr.cast::<[T; N]>())` recovers sized Rc/Arc from unsized slice ptr
  if (
    crateName === "alloc" &&
    (/\bnew_zeroed_slice\s*\(/.test(scanned) ||
      /\b(?:Rc|Arc)::from_raw\s*\([^)]*\.cast::<\[/.test(scanned))
  ) {
    return { ok: false, reason: "known_rc_arc_raw_layout" };
  }
  return { ok: true };
}

function extractDocBlocksFromFile(filePath, crateName, relPath, moduleKey = null) {
  const text = fs.readFileSync(filePath, "utf8");
  const lines = text.split("\n");

  // Step 1: Collect contiguous doc-comment groups (`///` or `//!`).
  const groups = [];
  let current = null;
  for (let idx = 0; idx < lines.length; idx++) {
    const line = lines[idx];
    const m = line.match(/^\s*(\/\/\/|\/\/!)(.*)$/);
    if (m) {
      const kind = m[1];
      let content = m[2];
      if (content.startsWith(" ")) content = content.slice(1);
      if (!current || current.kind !== kind) {
        if (current) groups.push(current);
        current = { kind, lines: [{ lineNo: idx + 1, text: content }] };
      } else {
        current.lines.push({ lineNo: idx + 1, text: content });
      }
    } else {
      if (current) {
        groups.push(current);
        current = null;
      }
    }
  }
  if (current) groups.push(current);

  // Step 2: Parse fenced code blocks within each doc-comment group.
  const runnable = [];
  const skipped = [];
  for (const grp of groups) {
    let inFence = false;
    let fenceTicks = 0;
    let fenceInfo = "";
    let fenceStartLine = 0;
    let fenceLines = [];

    for (const entry of grp.lines) {
      const t = entry.text;
      if (!inFence) {
        const open = t.match(/^\s*(`{3,})(.*)$/);
        if (open) {
          inFence = true;
          fenceTicks = open[1].length;
          fenceInfo = open[2];
          fenceStartLine = entry.lineNo;
          fenceLines = [];
        }
      } else {
        const close = t.match(/^\s*(`{3,})\s*$/);
        if (close && close[1].length >= fenceTicks) {
          inFence = false;
          const fenceClass = classifyFenceInfo(fenceInfo);
          if (!fenceClass.run) {
            skipped.push({
              crate: crateName,
              file: relPath,
              line: fenceStartLine,
              reason: fenceClass.reason,
            });
          } else {
            const code = unhideDoctestLines(fenceLines);
            const contentClass = classifySnippetContent(code, crateName);
            if (!contentClass.ok) {
              skipped.push({
                crate: crateName,
                file: relPath,
                line: fenceStartLine,
                reason: contentClass.reason,
              });
            } else {
              runnable.push({
                crate: crateName,
                moduleKey: moduleKey ?? `${crateName}::${relPath.split("/")[0].replace(/\.rs$/, "")}`,
                file: relPath,
                line: fenceStartLine,
                shouldPanic: fenceClass.shouldPanic,
                code,
              });
            }
          }
          fenceLines = [];
        } else {
          fenceLines.push(t);
        }
      }
    }
  }
  return { runnable, skipped };
}

function analyzeMainSignature(code) {
  const scanned = stripLineAndBlockCommentsForScan(code);
  const m = scanned.match(/\bfn\s+main\s*\([^)]*\)\s*(->[^{]+)?\{/);
  if (!m) return { hasMain: false, hasReturnType: false };
  return { hasMain: true, hasReturnType: Boolean(m[1] && m[1].trim().length > 0) };
}

function usesTopLevelQuestionMark(code) {
  const trimmed = stripLineAndBlockCommentsForScan(code).trim();
  return /\bOk(?:::<[^>]+>)?\s*\(\s*\(\s*\)\s*\)\s*$/.test(trimmed) && /\?/.test(trimmed);
}

function renderDoctestModule(modName, dt) {
  const { hasMain, hasReturnType } = analyzeMainSignature(dt.code);
  const panicAttr = dt.shouldPanic ? "    #[should_panic]\n" : "";
  const header = `// Source: ${dt.crate}/${dt.file}:${dt.line}`;

  // Split leading inner lint attributes (`#![allow(...)]`) so they stay at module top.
  const rawLines = dt.code.split("\n");
  const innerAttrLines = [];
  const bodyLines = [];
  let stillHeader = true;
  for (const l of rawLines) {
    if (stillHeader && /^\s*#!\s*\[/.test(l)) {
      innerAttrLines.push(l);
    } else {
      if (l.trim() !== "") stillHeader = false;
      bodyLines.push(l);
    }
  }
  const innerAttrsBlock = innerAttrLines.join("\n");
  const bodyCode = bodyLines.join("\n");
  // Emit `bodyCode` without re-indenting lines so multiline string literals
  // preserve their exact whitespace (indenting breaks formatted Debug assertions).

  if (hasMain) {
    if (hasReturnType && !dt.shouldPanic) {
      return [
        header,
        `mod ${modName} {`,
        ...(innerAttrsBlock ? [innerAttrsBlock] : []),
        bodyCode,
        "    #[test]",
        "    fn doctest() -> impl std::process::Termination {",
        "        main()",
        "    }",
        "}",
      ].join("\n");
    }
    return [
      header,
      `mod ${modName} {`,
      ...(innerAttrsBlock ? [innerAttrsBlock] : []),
      bodyCode,
      "    #[test]",
      ...(panicAttr ? [panicAttr.trimEnd()] : []),
      "    fn doctest() {",
      hasReturnType ? "        let _ = main();" : "        main();",
      "    }",
      "}",
    ].join("\n");
  }

  if (usesTopLevelQuestionMark(bodyCode) && !dt.shouldPanic) {
    return [
      header,
      `mod ${modName} {`,
      ...(innerAttrsBlock ? [innerAttrsBlock] : []),
      "    fn __doctest_inner() -> Result<(), Box<dyn std::error::Error>> {",
      bodyCode,
      "    }",
      "    #[test]",
      "    fn doctest() {",
      "        __doctest_inner().unwrap();",
      "    }",
      "}",
    ].join("\n");
  }

  return [
    header,
    `mod ${modName} {`,
    ...(innerAttrsBlock ? [innerAttrsBlock] : []),
    "    #[test]",
    ...(panicAttr ? [panicAttr.trimEnd()] : []),
    "    fn doctest() {",
    bodyCode,
    "    }",
    "}",
  ].join("\n");
}

function sanitizeIdent(s) {
  return s.replace(/[^A-Za-z0-9_]/g, "_").replace(/_+/g, "_").replace(/^_|_$/g, "");
}

function writeSyntheticCrate(crateDir, doctests) {
  fs.mkdirSync(path.join(crateDir, "src"), { recursive: true });
  fs.mkdirSync(path.join(crateDir, "tests"), { recursive: true });

  const cargoToml = `[workspace]

[package]
name = "mires-doctest-oracle"
version = "0.1.0"
edition = "2021"
publish = false

[[test]]
name = "doctests"
path = "tests/doctests.rs"
`;
  fs.writeFileSync(path.join(crateDir, "Cargo.toml"), cargoToml);
  fs.writeFileSync(path.join(crateDir, "src", "lib.rs"), "");

  const prelude = [
    "#![allow(",
    "    dead_code,",
    "    deprecated,",
    "    non_snake_case,",
    "    path_statements,",
    "    unreachable_code,",
    "    unused_assignments,",
    "    unused_comparisons,",
    "    unused_imports,",
    "    unused_macros,",
    "    unused_must_use,",
    "    unused_mut,",
    "    unused_parens,",
    "    unused_variables,",
    "    clippy::all",
    ")]",
    "extern crate alloc;",
    "",
  ];

  const lines = [...prelude];
  const lineRanges = []; // { modName, dt, startLine, endLine }
  for (let i = 0; i < doctests.length; i++) {
    const dt = doctests[i];
    const modName = `dt_${String(i + 1).padStart(4, "0")}_${sanitizeIdent(dt.crate)}_${sanitizeIdent(path.basename(dt.file, ".rs"))}_l${dt.line}`;
    const rendered = renderDoctestModule(modName, dt);
    const startLine = lines.length + 1;
    const blockLines = rendered.split("\n");
    lines.push(...blockLines, "");
    const endLine = startLine + blockLines.length - 1;
    lineRanges.push({ modName, dt, startLine, endLine });
  }

  const testFile = path.join(crateDir, "tests", "doctests.rs");
  fs.writeFileSync(testFile, lines.join("\n") + "\n");
  return {
    manifestPath: path.join(crateDir, "Cargo.toml"),
    testFile,
    lineRanges,
  };
}

// Pre-validates the synthetic doctest crate with native `cargo test --no-run`.
// Any doctest module that fails to compile under native `rustc` (for example,
// a doc fragment that relies on a private item or unstable syntax) is pruned
// and recorded transparently. Mires compilation failures are NEVER pruned.
function pruneNativeNonCompilingDoctests(crateDir, targetDir, initialDoctests) {
  let active = [...initialDoctests];
  const pruned = [];
  const maxRounds = 8;

  for (let round = 0; round < maxRounds && active.length > 0; round++) {
    const { manifestPath, lineRanges } = writeSyntheticCrate(crateDir, active);
    const res = spawnSync(
      "cargo",
      [
        "test",
        "--no-run",
        "--manifest-path",
        manifestPath,
        "--target-dir",
        targetDir,
        "--test",
        "doctests",
        "--message-format=json",
      ],
      { cwd: REPO_ROOT, encoding: "utf8" },
    );
    if (res.status === 0) {
      return { active, pruned, manifestPath };
    }

    const badMods = new Set();
    for (const line of res.stdout.split("\n")) {
      if (!line.startsWith("{")) continue;
      let msg;
      try {
        msg = JSON.parse(line);
      } catch (_) {
        continue;
      }
      if (msg.reason !== "compiler-message" || !msg.message || msg.message.level !== "error") {
        continue;
      }
      for (const sp of msg.message.spans ?? []) {
        if (!sp.file_name || !sp.file_name.endsWith("doctests.rs")) continue;
        const ln = sp.line_start;
        for (const r of lineRanges) {
          if (ln >= r.startLine && ln <= r.endLine) {
            badMods.add(r.modName);
            break;
          }
        }
      }
    }

    if (badMods.size === 0) {
      throw new Error(
        `Native cargo test --no-run failed without attributable doctest module spans:\n${res.stderr}`,
      );
    }

    const nextActive = [];
    for (const r of lineRanges) {
      if (badMods.has(r.modName)) {
        pruned.push({
          crate: r.dt.crate,
          file: r.dt.file,
          line: r.dt.line,
          reason: "native_compile_error",
        });
      } else {
        nextActive.push(r.dt);
      }
    }
    active = nextActive;
  }

  const { manifestPath } = writeSyntheticCrate(crateDir, active);
  return { active, pruned, manifestPath };
}

function parseTestOutputCounts(output) {
  const diffMatch = output.match(
    /Differential check (PASSED|FAILED)(?: \(\+ stdout parity\))?: (\d+)\/(\d+) tests matched native rustc \((\d+) passed, (\d+) failed, (\d+) ignored\)/,
  );
  if (diffMatch) {
    return {
      diffMatched: diffMatch[1] === "PASSED",
      diffTotal: Number(diffMatch[3]),
      passed: Number(diffMatch[4]),
      failed: Number(diffMatch[5]),
      ignored: Number(diffMatch[6]),
    };
  }
  const resMatch = output.match(
    /test result: (\w+)\. (\d+) passed; (\d+) failed; (\d+) ignored; \d+ measured; (\d+) filtered out/,
  );
  return {
    diffMatched: false,
    diffTotal: resMatch ? Number(resMatch[2]) + Number(resMatch[3]) + Number(resMatch[4]) : 0,
    passed: resMatch ? Number(resMatch[2]) : 0,
    failed: resMatch ? Number(resMatch[3]) : 0,
    ignored: resMatch ? Number(resMatch[4]) : 0,
  };
}

function parsePerTestOutcomes(output) {
  const outcomes = new Map();
  for (const line of output.split("\n")) {
    const m = line.trim().match(/^test (\S+)(?: - should panic)? \.\.\. (ok|FAILED|ignored)/);
    if (m) outcomes.set(m[1], m[2]);
  }
  return outcomes;
}

function runProfileNativeDiff({
  cargoMires,
  manifestPath,
  targetDir,
  profile,
  witness,
  witnessStrict,
  verbose,
}) {
  return new Promise((resolve) => {
    const args = [
      "mires",
      "test",
      "--diff",
      "--compare-stdout",
      "--manifest-path",
      manifestPath,
      "--target-dir",
      targetDir,
      "--mires-root",
      MIRES_ROOT,
      "--test",
      "doctests",
    ];
    if (profile === "release-size" || profile === "release-speed") {
      args.push("--profile", profile);
    }

    const env = { ...process.env };
    delete env.CARGO_INCREMENTAL;
    env.MIRES_WITNESS_CHECK = witness;
    env.MIRES_WITNESS_STRICT = witnessStrict;

    const started = Date.now();
    const child = spawn(cargoMires, args, { cwd: REPO_ROOT, env });
    let stdout = "";
    let stderr = "";
    child.stdout.on("data", (d) => {
      const s = d.toString();
      stdout += s;
      if (verbose) process.stdout.write(s);
    });
    child.stderr.on("data", (d) => {
      const s = d.toString();
      stderr += s;
      if (verbose) process.stderr.write(s);
    });
    child.on("close", (code) => {
      const durationMs = Date.now() - started;
      const combined = `${stdout}\n${stderr}`;
      const parsed = parseTestOutputCounts(combined);
      const ok =
        code === 0 &&
        parsed.failed === 0 &&
        parsed.diffMatched &&
        parsed.passed > 0;
      if (!ok && !verbose) {
        process.stderr.write(`\n--- FAILURE LOG: doctests [${profile}] ---\n`);
        if (stdout) process.stderr.write(stdout);
        if (stderr) process.stderr.write(stderr);
        process.stderr.write("--- END FAILURE LOG ---\n");
      }
      resolve({
        profile,
        refTarget: "native",
        ok,
        exitCode: code ?? 1,
        durationMs,
        ...parsed,
      });
    });
  });
}

function runProfileWasiDiff({
  cargoMires,
  manifestPath,
  targetDir,
  profile,
  witness,
  witnessStrict,
  verbose,
}) {
  return new Promise((resolve) => {
    const wasmtimeCheck = spawnSync("wasmtime", ["--version"], { encoding: "utf8" });
    if (wasmtimeCheck.status !== 0) {
      resolve({
        profile,
        refTarget: "wasm32-wasip1",
        ok: false,
        exitCode: 1,
        durationMs: 0,
        diffMatched: false,
        diffTotal: 0,
        passed: 0,
        failed: 0,
        ignored: 0,
        error: "wasmtime is required in PATH for --ref-target wasm32-wasip1",
      });
      return;
    }

    const started = Date.now();
    const env = { ...process.env };
    delete env.CARGO_INCREMENTAL;
    env.MIRES_WITNESS_CHECK = witness;
    env.MIRES_WITNESS_STRICT = witnessStrict;
    env.CARGO_TARGET_WASM32_WASIP1_RUNNER = "wasmtime";

    const refArgs = [
      "test",
      "--target",
      "wasm32-wasip1",
      "--manifest-path",
      manifestPath,
      "--target-dir",
      path.join(targetDir, "wasi-ref"),
      "--test",
      "doctests",
      ...(profile !== "dev" ? ["--release"] : []),
      "--",
      "--test-threads=1",
    ];
    const refRes = spawnSync("cargo", refArgs, { cwd: REPO_ROOT, env, encoding: "utf8" });

    const miresArgs = [
      "mires",
      "test",
      "--manifest-path",
      manifestPath,
      "--target-dir",
      path.join(targetDir, "mires"),
      "--mires-root",
      MIRES_ROOT,
      "--test",
      "doctests",
      ...(profile === "release-size" || profile === "release-speed"
        ? ["--profile", profile]
        : []),
    ];
    const miresRes = spawnSync(cargoMires, miresArgs, { cwd: REPO_ROOT, env, encoding: "utf8" });
    const durationMs = Date.now() - started;

    const refOutcomes = parsePerTestOutcomes(refRes.stdout);
    const miresOutcomes = parsePerTestOutcomes(miresRes.stdout);
    const mismatches = [];
    for (const [k, v] of refOutcomes.entries()) {
      if (miresOutcomes.get(k) !== v) {
        mismatches.push(`${k}: wasi=${v} vs mires=${miresOutcomes.get(k) ?? "MISSING"}`);
      }
    }
    for (const [k, v] of miresOutcomes.entries()) {
      if (!refOutcomes.has(k)) {
        mismatches.push(`${k}: wasi=MISSING vs mires=${v}`);
      }
    }

    const parsed = parseTestOutputCounts(miresRes.stdout);
    const diffMatched =
      refRes.status === 0 &&
      miresRes.status === 0 &&
      mismatches.length === 0 &&
      refOutcomes.size > 0;
    const ok = diffMatched && parsed.failed === 0 && parsed.passed > 0;

    if (verbose || !ok) {
      if (refRes.stdout) process.stderr.write(refRes.stdout);
      if (refRes.stderr) process.stderr.write(refRes.stderr);
      if (miresRes.stdout) process.stderr.write(miresRes.stdout);
      if (miresRes.stderr) process.stderr.write(miresRes.stderr);
      if (mismatches.length > 0) {
        process.stderr.write(`WASI differential mismatches:\n  ${mismatches.join("\n  ")}\n`);
      }
    }

    resolve({
      profile,
      refTarget: "wasm32-wasip1",
      ok,
      exitCode: ok ? 0 : 1,
      durationMs,
      diffMatched,
      diffTotal: refOutcomes.size,
      passed: parsed.passed,
      failed: parsed.failed,
      ignored: parsed.ignored,
      mismatches,
    });
  });
}

function formatDuration(ms) {
  return `${(ms / 1000).toFixed(1)}s`;
}

function renderScorecard(receipt) {
  const lines = [];
  lines.push("# Mires `core` / `alloc` / `std` Doctest Differential Scorecard");
  lines.push("");
  const modeLabel = receipt.tier
    ? `**Tier**: \`${receipt.tier}\` (${receipt.extraction.moduleBreakdown.length} modules, limit/module=\`${receipt.limit}\`)`
    : `**Crate**: \`${receipt.crate}\` | **Module**: \`${receipt.module || "*"}\` | **Limit**: \`${receipt.limit}\``;
  lines.push(
    `- ${modeLabel} | **Ref Target**: \`${receipt.refTarget}\` | **Profiles**: ${receipt.profiles.map((p) => `\`${p}\``).join(", ")} | **Witness**: \`${receipt.witnessCheck}\` (strict=\`${receipt.witnessStrict}\`) | **Toolchain**: \`${receipt.rustcVersion}\` | **Node**: \`${receipt.nodeVersion}\` | **Commit**: \`${receipt.gitSha}\``,
  );
  lines.push(
    `- **Extracted**: ${receipt.extraction.activeDoctests} active runnable doctests (${receipt.extraction.candidateDoctests} pre-validated candidates, ${receipt.extraction.skippedBlocks} skipped fences/fragments, ${receipt.extraction.nativePruned} native-compile pruned)`,
  );
  lines.push(
    `- **Overall**: ${receipt.allPassed ? "**PASS (100% differential parity + stdout)**" : "**FAIL**"} — wall time ${formatDuration(receipt.durationMs)}`,
  );
  lines.push("");
  lines.push("## Profile Matrix");
  lines.push("");
  lines.push("| Profile | Ref Target | Status | Passed | Failed | Ignored | Diff Parity | Duration |");
  lines.push("|---|---|---|---:|---:|---:|---|---:|");
  for (const r of receipt.runs) {
    lines.push(
      `| \`${r.profile}\` | \`${r.refTarget}\` | ${r.ok ? "PASS" : "FAIL"} | ${r.passed} | ${r.failed} | ${r.ignored} | ${r.diffMatched ? "OK" : "MISMATCH"} | ${formatDuration(r.durationMs)} |`,
    );
  }
  if (receipt.extraction.moduleBreakdown && receipt.extraction.moduleBreakdown.length > 0) {
    lines.push("");
    lines.push("## Per-Module Breakdown");
    lines.push("");
    lines.push("| Module | Files | Discovered | Active Doctests |");
    lines.push("|---|---:|---:|---:|");
    for (const m of receipt.extraction.moduleBreakdown) {
      lines.push(`| \`${m.module}\` | ${m.files} | ${m.discovered} | ${m.active} |`);
    }
  }
  if (Object.keys(receipt.extraction.skipBreakdown).length > 0) {
    lines.push("");
    lines.push("## Skip & Prune Breakdown");
    lines.push("");
    lines.push("| Reason | Count |");
    lines.push("|---|---:|");
    for (const [reason, count] of Object.entries(receipt.extraction.skipBreakdown).sort()) {
      lines.push(`| \`${reason}\` | ${count} |`);
    }
  }
  lines.push("");
  return lines.join("\n");
}

function collectTierDoctests(tier, sysroot, perModuleLimit) {
  const rustLibSrc = path.join(sysroot, "lib", "rustlib", "src", "rust", "library");
  const preset = TIER_PRESETS[tier];
  const allRunnable = [];
  const allSkipped = [];
  const candidateDoctests = [];
  const moduleStats = new Map();
  let scannedFiles = 0;

  // Give native pre-validation extra headroom per module so unstable/internal
  // snippets pruned by rustc do not starve modules below `perModuleLimit`.
  const precheckCap = perModuleLimit > 0 ? Math.max(perModuleLimit * 4, 60) : 0;

  for (const modName of preset.modules) {
    const spec = CURATED_MODULE_SPECS[modName];
    const modFiles = [];
    const seen = new Set();
    for (const relSpecPath of spec.paths) {
      const fullPath = path.join(rustLibSrc, relSpecPath);
      if (!fs.existsSync(fullPath)) continue;
      for (const f of collectRustFiles(fullPath)) {
        if (!seen.has(f)) {
          seen.add(f);
          modFiles.push(f);
        }
      }
    }
    if (modFiles.length === 0) {
      throw new Error(
        `No source files found for curated module '${modName}' under ${rustLibSrc} (checked: ${spec.paths.join(", ")})`,
      );
    }

    const modRunnable = [];
    for (const file of modFiles) {
      const rel = path.relative(rustLibSrc, file).split(path.sep).join("/");
      scannedFiles++;
      const { runnable, skipped } = extractDocBlocksFromFile(file, spec.crate, rel, modName);
      modRunnable.push(...runnable);
      allSkipped.push(...skipped);
    }
    allRunnable.push(...modRunnable);
    const modCandidates =
      precheckCap > 0 ? modRunnable.slice(0, precheckCap) : [...modRunnable];
    candidateDoctests.push(...modCandidates);
    moduleStats.set(modName, {
      module: modName,
      files: modFiles.length,
      discovered: modRunnable.length,
      active: 0,
    });
  }

  return { allRunnable, allSkipped, candidateDoctests, scannedFiles, moduleStats };
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (!fs.existsSync(opts.cargoMires)) {
    throw new Error(
      `cargo-mires binary not found at ${opts.cargoMires}. Build it first with 'scripts/build.sh --locked'.`,
    );
  }

  const started = Date.now();
  const sysroot = getRustcSysroot();

  let allRunnable = [];
  let allSkipped = [];
  let candidateDoctests = [];
  let scannedFiles = 0;
  let moduleStats = new Map();

  if (opts.tier) {
    const collected = collectTierDoctests(opts.tier, sysroot, opts.limit);
    allRunnable = collected.allRunnable;
    allSkipped = collected.allSkipped;
    candidateDoctests = collected.candidateDoctests;
    scannedFiles = collected.scannedFiles;
    moduleStats = collected.moduleStats;
  } else {
    const crateRoots = resolveCrateRoots(opts.crateSel, sysroot);
    for (const { crate, dir } of crateRoots) {
      const files = collectRustFiles(dir);
      for (const file of files) {
        const rel = path.relative(dir, file).split(path.sep).join("/");
        if (
          opts.moduleFilter &&
          !rel.toLowerCase().includes(opts.moduleFilter.toLowerCase())
        ) {
          continue;
        }
        scannedFiles++;
        const { runnable, skipped } = extractDocBlocksFromFile(file, crate, rel);
        allRunnable.push(...runnable);
        allSkipped.push(...skipped);
      }
    }
    candidateDoctests =
      opts.limit > 0 ? allRunnable.slice(0, opts.limit) : [...allRunnable];
  }

  if (candidateDoctests.length === 0) {
    throw new Error(
      `No runnable doctests extracted (tier=${opts.tier || "none"}, crate=${opts.crateSel}, module=${opts.moduleFilter || "*"}, scannedFiles=${scannedFiles})`,
    );
  }

  fs.mkdirSync(opts.outDir, { recursive: true });
  const workDir = path.join(
    REPO_ROOT,
    "target",
    "oracle-work",
    "doctests",
    path.basename(opts.outDir),
  );
  fs.mkdirSync(workDir, { recursive: true });
  const crateDir = path.join(workDir, "crate");
  const precheckTarget = path.join(workDir, "target-precheck");
  fs.rmSync(crateDir, { recursive: true, force: true });

  const scopeDesc = opts.tier
    ? `tier=${opts.tier}, modules=${TIER_PRESETS[opts.tier].modules.length}, limit/module=${opts.limit}`
    : `crate=${opts.crateSel}, module=${opts.moduleFilter || "*"}, limit=${opts.limit}`;
  console.log(
    `==> Doctest Oracle: extracted ${candidateDoctests.length} candidate doctest(s) from ${scannedFiles} file(s) (${scopeDesc})`,
  );

  let { active, pruned, manifestPath } = pruneNativeNonCompilingDoctests(
    crateDir,
    precheckTarget,
    candidateDoctests,
  );
  if (active.length === 0) {
    throw new Error("All candidate doctests failed native rustc pre-validation.");
  }

  // In tier mode, apply per-module cap AFTER native pre-validation so every module
  // gets balanced active coverage up to `opts.limit`.
  if (opts.tier && opts.limit > 0) {
    const counts = new Map();
    const capped = [];
    for (const dt of active) {
      const cur = counts.get(dt.moduleKey) ?? 0;
      if (cur < opts.limit) {
        counts.set(dt.moduleKey, cur + 1);
        capped.push(dt);
      }
    }
    if (capped.length !== active.length) {
      active = capped;
      ({ manifestPath } = writeSyntheticCrate(crateDir, active));
    }
  }

  for (const dt of active) {
    const stat = moduleStats.get(dt.moduleKey) ?? {
      module: dt.moduleKey,
      files: 0,
      discovered: 0,
      active: 0,
    };
    stat.active++;
    moduleStats.set(dt.moduleKey, stat);
  }
  const moduleBreakdown = opts.tier
    ? TIER_PRESETS[opts.tier].modules.map((m) => moduleStats.get(m))
    : [...moduleStats.values()].sort((a, b) => a.module.localeCompare(b.module));

  console.log(
    `==> Native pre-validation: ${active.length} active doctest(s) compiled cleanly (${pruned.length} pruned)`,
  );

  const skipBreakdown = {};
  for (const s of [...allSkipped, ...pruned]) {
    skipBreakdown[s.reason] = (skipBreakdown[s.reason] ?? 0) + 1;
  }

  const runProfileFn =
    opts.refTarget === "wasm32-wasip1" ? runProfileWasiDiff : runProfileNativeDiff;

  // Pre-warm keyed sysroots serially before parallel profile workers fan out,
  // avoiding concurrent sysroot-build lock contention when two profiles share a key.
  for (const profile of opts.profiles) {
    const warmEnv = { ...process.env };
    delete warmEnv.CARGO_INCREMENTAL;
    const warmArgs = [
      "mires",
      "sysroot",
      "--profile",
      profile,
      "--panic",
      "unwind",
      "--panic-fmt",
      "full",
      "--mires-root",
      MIRES_ROOT,
    ];
    const warm = spawnSync(opts.cargoMires, warmArgs, {
      cwd: REPO_ROOT,
      env: warmEnv,
      encoding: "utf8",
    });
    if (warm.status !== 0) {
      throw new Error(
        `Failed to pre-warm sysroot for profile '${profile}':\n${warm.stdout}\n${warm.stderr}`,
      );
    }
  }

  const runs = [];
  let nextIdx = 0;
  const workerCount = Math.min(opts.jobs, opts.profiles.length);
  const worker = async () => {
    while (nextIdx < opts.profiles.length) {
      const profile = opts.profiles[nextIdx++];
      console.log(
        `==> Running doctest batch [${profile}] (ref=${opts.refTarget}, witness=${opts.witness}, strict=${opts.witnessStrict})`,
      );
      const targetDir = path.join(workDir, `target-${profile}`);
      const r = await runProfileFn({
        cargoMires: opts.cargoMires,
        manifestPath,
        targetDir,
        profile,
        witness: opts.witness,
        witnessStrict: opts.witnessStrict,
        verbose: opts.verbose,
      });
      console.log(
        `  [${profile}] ${r.ok ? "PASS" : "FAIL"} ${r.passed} passed, ${r.failed} failed, ${r.ignored} ignored (diff=${r.diffMatched ? "OK" : "MISMATCH"}, ${formatDuration(r.durationMs)})`,
      );
      runs.push(r);
    }
  };
  await Promise.all(Array.from({ length: workerCount }, () => worker()));

  runs.sort(
    (a, b) => opts.profiles.indexOf(a.profile) - opts.profiles.indexOf(b.profile),
  );

  const allPassed = runs.every((r) => r.ok);
  const receipt = {
    schemaVersion: 1,
    timestamp: new Date().toISOString(),
    tier: opts.tier,
    crate: opts.crateSel,
    module: opts.moduleFilter,
    limit: opts.limit,
    refTarget: opts.refTarget,
    profiles: opts.profiles,
    witnessCheck: opts.witness,
    witnessStrict: opts.witnessStrict,
    gitSha: execText("git", ["rev-parse", "--short", "HEAD"]) || "unknown",
    rustcVersion: execText("rustc", ["--version"]) || "unknown",
    nodeVersion: process.version,
    allPassed,
    durationMs: Date.now() - started,
    extraction: {
      scannedFiles,
      totalRunnableDiscovered: allRunnable.length,
      candidateDoctests: candidateDoctests.length,
      activeDoctests: active.length,
      skippedBlocks: allSkipped.length,
      nativePruned: pruned.length,
      moduleBreakdown,
      skipBreakdown,
    },
    runs,
  };

  const receiptPath = path.join(opts.outDir, "receipt.json");
  const scorecardPath = path.join(opts.outDir, "scorecard.md");
  const scorecard = renderScorecard(receipt);
  fs.writeFileSync(receiptPath, JSON.stringify(receipt, null, 2) + "\n");
  fs.writeFileSync(scorecardPath, scorecard);

  console.log("");
  console.log(scorecard);
  console.log(
    `Wrote ${path.relative(REPO_ROOT, receiptPath)} and ${path.relative(REPO_ROOT, scorecardPath)}`,
  );

  if (!allPassed) {
    process.exit(1);
  }
}

main().catch((err) => {
  console.error(
    `doctest-oracle error: ${err instanceof Error ? err.message : String(err)}`,
  );
  process.exit(1);
});
