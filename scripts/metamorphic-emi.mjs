#!/usr/bin/env node
// Pass-Ablation, Source-Level EMI, ThinLTO, and Shipped-Config Metamorphic Oracle for Mires (Rust -> JS).
//
// Part A (`--ablate` / `--mode ablate`):
//   Compiles and executes curated `examples/core-tests/` fixtures across:
//     1. `dev` (`js-fast-dev=on`, with cache dir so `fast_dev` engages) vs
//        `dev` (`js-fast-dev=off`)
//     2. `release-speed` (`js-thin-lto=on`) vs `release-speed` (`js-thin-lto=off`)
//     3. `release-speed` (`MIRES_WITNESS_CHECK=1 MIRES_WITNESS_STRICT=1`) vs
//        `release-speed` (no witness flag) — asserts BOTH stdout/exit parity AND
//        byte-for-byte identical emitted JS!
//     4. `release-fast` vs `release-size` vs `release-speed`
//     5. Deterministic seeded random subsets of `MIRES_DISABLE_PASSES`
//        (`loop_opt`, `post_opt`, `sroa`, `hoist_consts`, `fn_opt`, `bstr_opt`)
//        plus `js-jir-flat-abi=off`.
//
// Part B (`--emi` / `--mode emi`):
//   Applies 4 deterministic source-level Equivalence Modulo Inputs (EMI) &
//   perturbation transforms to real `#![no_std]` fixtures:
//     1. `emi_dead_branch`: injects `if core::hint::black_box(false) { ... }`
//        dead reads/mutations/loops/early-exits referencing live locals.
//     2. `emi_inline_perturb`: flips/injects `#[inline(always)]` / `#[inline(never)]`.
//     3. `emi_black_box`: wraps typed integer/bool literals in `core::hint::black_box(...)`.
//     4. `emi_transparent_wrap`: wraps function bodies in redundant scopes and
//        `#[repr(transparent)]` + `#[inline(never)]` identity helper calls.
//   Compiles and executes original + all mutated variants across `dev`,
//   `release-size`, and `release-speed` with `MIRES_WITNESS_CHECK=1 MIRES_WITNESS_STRICT=1`,
//   asserting byte-for-byte identical stdout and exit class.
//
// Part C (`--thin-lto` / `--mode thin-lto`):
//   Compiles and executes multi-CGU (`-Ccodegen-units=4`) fixtures and a 3-crate
//   dependency chain (`thinlto_leaf` -> `thinlto_mid` -> `thinlto_app`) across
//   optimized profiles (`release-speed`, `release-size`, and `release-fast` on multi-crate)
//   comparing whole-program monomorphic linking (`MIRES_THIN_LTO=0 js-thin-lto=off`)
//   against ThinLTO partitioned linking (`MIRES_THIN_LTO=1 js-thin-lto=on`) under
//   `MIRES_WITNESS_CHECK=1 MIRES_WITNESS_STRICT=1`, plus cold-vs-warm disk-cached
//   ThinLTO builds. Verifies via `MIRES_COST_PROFILE=1` and cache `.part` artifacts
//   that ThinLTO genuinely partitioned and ran, asserting exact stdout + exit-code parity
//   and cold-vs-warm JS byte-for-byte identity.
//
// Part D (`--shipped` / `--mode shipped`):
//   Compares the shipped no-witness user configuration (`MIRES_WITNESS_CHECK` unset / `0`
//   with `MIRES_CACHE_DIR` active so `fast_dev` and ThinLTO caches engage) across `dev`,
//   `release-fast`, `release-size`, and `release-speed` against witness-checked builds
//   (`MIRES_WITNESS_CHECK=1 MIRES_WITNESS_STRICT=1`). Asserts exact stdout + exit-code
//   parity, explicitly verifies `phase.lane.C.fast_dev.calls >= 1` and distinct `fast_dev`
//   JS emission under `dev`, and asserts byte-for-byte JS identity on release profiles.

import { spawn, spawnSync } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, "..");
const CORE_TESTS_DIR = path.join(REPO_ROOT, "examples", "core-tests");
const COMPILE_CORE_SH = path.join(REPO_ROOT, "scripts", "compile_core.sh");

const CURATED_FIXTURES = [
  "06_num",
  "08_dyn",
  "13_sort",
  "21_vec",
  "24_enum_repr",
  "37_native_vec",
  "38_native_string",
  "65_flat_abi_spill",
  "81_bounds_range",
  "101_btree_map_nodes",
  "310_i64_pair_arith",
  "320_r3_loops_bounds",
  "421_safe_rust_regressions",
  "465_pod_homogeneous_byte_views",
  "486_str_subslice_ptr_provenance",
];

const EXTRA_FULL_FIXTURES = [
  "14_str",
  "22_string",
  "29_rc",
  "30_hashmap",
  "52_sroa",
  "60_virtual_struct_merge",
  "77_pea_merge_materialize",
  "97_slice_lanes",
  "98_product_lanes",
  "413_bstr_chars_bytes_cursor",
  "440_ipv6_pod_transmute",
  "466_pod_mixed_byte_ptr_view",
  "479_split_region_rawtable_alloc",
  "485_nested_chunks_and_offset0_prefix_erasure",
];

const ABLATE_PASS_POOL = [
  "loop_opt",
  "post_opt",
  "sroa",
  "hoist_consts",
  "fn_opt",
  "bstr_opt",
];

const VALID_PARTS = ["ablate", "emi", "thin-lto", "shipped"];
const VALID_EMI_PROFILES = ["dev", "release-fast", "release-size", "release-speed"];

function expandModeTokens(rawMode) {
  const parts = [];
  for (const tok of rawMode.split(",").map((s) => s.trim()).filter(Boolean)) {
    if (tok === "both") {
      parts.push("ablate", "emi");
    } else if (tok === "all") {
      parts.push(...VALID_PARTS);
    } else if (VALID_PARTS.includes(tok)) {
      parts.push(tok);
    } else {
      throw new Error(
        `Invalid --mode token '${tok}'; expected one of: ${VALID_PARTS.join(", ")}, both, all`,
      );
    }
  }
  return parts;
}

function parseArgs(argv) {
  const requestedParts = new Set();
  let explicitSelection = false;
  let fast = false;
  let seed = 20260727;
  let jobs = Math.max(1, Math.min(4, os.cpus().length));
  let profiles = ["dev", "release-size", "release-speed"];
  let only = null;
  let skipBuild = false;
  let keep = false;
  let verbose = false;
  let timeoutSecs = 30;

  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--mode" && i + 1 < argv.length) {
      for (const p of expandModeTokens(argv[++i])) requestedParts.add(p);
      explicitSelection = true;
    } else if (a.startsWith("--mode=")) {
      for (const p of expandModeTokens(a.slice("--mode=".length))) requestedParts.add(p);
      explicitSelection = true;
    } else if (a === "--ablate") {
      requestedParts.add("ablate");
      explicitSelection = true;
    } else if (a === "--emi") {
      requestedParts.add("emi");
      explicitSelection = true;
    } else if (a === "--thin-lto") {
      requestedParts.add("thin-lto");
      explicitSelection = true;
    } else if (a === "--shipped") {
      requestedParts.add("shipped");
      explicitSelection = true;
    } else if (a === "--fast") {
      fast = true;
    } else if (a === "--full") {
      fast = false;
    } else if (a === "--seed" && i + 1 < argv.length) {
      seed = Number(argv[++i]);
    } else if (a.startsWith("--seed=")) {
      seed = Number(a.slice("--seed=".length));
    } else if ((a === "--jobs" || a === "-j") && i + 1 < argv.length) {
      jobs = Number(argv[++i]);
    } else if (a.startsWith("--jobs=")) {
      jobs = Number(a.slice("--jobs=".length));
    } else if (a === "--profiles" && i + 1 < argv.length) {
      profiles = argv[++i].split(",").map((s) => s.trim()).filter(Boolean);
    } else if (a.startsWith("--profiles=")) {
      profiles = a.slice("--profiles=".length).split(",").map((s) => s.trim()).filter(Boolean);
    } else if (a === "--only" && i + 1 < argv.length) {
      only = argv[++i].split(",").map((s) => s.trim().replace(/\.rs$/, "")).filter(Boolean);
    } else if (a.startsWith("--only=")) {
      only = a
        .slice("--only=".length)
        .split(",")
        .map((s) => s.trim().replace(/\.rs$/, ""))
        .filter(Boolean);
    } else if (a === "--timeout" && i + 1 < argv.length) {
      timeoutSecs = Number(argv[++i]);
    } else if (a.startsWith("--timeout=")) {
      timeoutSecs = Number(a.slice("--timeout=".length));
    } else if (a === "--skip-build") {
      skipBuild = true;
    } else if (a === "--keep") {
      keep = true;
    } else if (a === "--verbose" || a === "-v") {
      verbose = true;
    } else if (a === "--help" || a === "-h") {
      console.log(`Usage: node scripts/metamorphic-emi.mjs [OPTIONS]

Options:
  --ablate                   Run pass-ablation & mode-equivalence oracle (Part A)
  --emi                      Run source-level EMI perturbation oracle (Part B)
  --thin-lto                 Run ThinLTO vs whole-program parity oracle (Part C)
  --shipped                  Run shipped no-witness vs witness-checked parity oracle (Part D)
  --mode <list>              Comma-separated subset of ablate,emi,thin-lto,shipped,both,all
                             (default when no part flags are given: both)
  --fast                     Run curated fast fixture set (${CURATED_FIXTURES.length} fixtures)
  --full                     Run expanded fixture set (${CURATED_FIXTURES.length + EXTRA_FULL_FIXTURES.length} fixtures)
  --seed <N>                 Deterministic PRNG seed (default: ${seed})
  -j, --jobs <N>             Max concurrent fixture workers (default: ${jobs})
  --profiles <csv>           EMI profiles: ${VALID_EMI_PROFILES.join(",")} (default: dev,release-size,release-speed)
  --only <f1,f2,...>         Run only specific core-tests fixture name(s)
  --timeout <secs>           Per-run execution timeout in seconds (default: ${timeoutSecs})
  --skip-build               Reuse existing target/release compiler binaries
  --keep                     Preserve compiled .mjs artifacts on disk
  -v, --verbose              Verbose per-config output
`);
      process.exit(0);
    } else {
      throw new Error(`Unknown argument: ${a}`);
    }
  }

  if (!explicitSelection) {
    requestedParts.add("ablate");
    requestedParts.add("emi");
  }
  const parts = VALID_PARTS.filter((p) => requestedParts.has(p));
  if (parts.length === 0) {
    throw new Error("No metamorphic mode selected");
  }
  const mode = parts.join(",");

  if (!Number.isInteger(seed)) {
    throw new Error(`Invalid --seed '${seed}'; expected an integer`);
  }
  if (!Number.isInteger(jobs) || jobs < 1) {
    throw new Error(`Invalid --jobs '${jobs}'; expected a positive integer`);
  }
  if (!Number.isFinite(timeoutSecs) || timeoutSecs < 0) {
    throw new Error(`Invalid --timeout '${timeoutSecs}'`);
  }
  for (const p of profiles) {
    if (!VALID_EMI_PROFILES.includes(p)) {
      throw new Error(
        `Invalid profile '${p}'; expected one of: ${VALID_EMI_PROFILES.join(", ")}`,
      );
    }
  }

  return { mode, parts, fast, seed, jobs, profiles, only, skipBuild, keep, verbose, timeoutSecs };
}

// ---------------------------------------------------------------------------
// Deterministic PRNG (Mulberry32)
// ---------------------------------------------------------------------------

function hashSeed(baseSeed, label) {
  const h = crypto.createHash("sha256").update(`${baseSeed}:${label}`).digest();
  return h.readUInt32LE(0);
}

function makeRng(seedUint32) {
  let state = seedUint32 >>> 0;
  return {
    nextU32() {
      state = (state + 0x6d2b79f5) >>> 0;
      let t = Math.imul(state ^ (state >>> 15), 1 | state);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return (t ^ (t >>> 14)) >>> 0;
    },
    nextInt(maxExclusive) {
      return this.nextU32() % maxExclusive;
    },
    chance(p) {
      return this.nextU32() / 0x100000000 < p;
    },
    pickSubset(items, minCount, maxCount) {
      const copy = [...items];
      for (let i = copy.length - 1; i > 0; i--) {
        const j = this.nextInt(i + 1);
        [copy[i], copy[j]] = [copy[j], copy[i]];
      }
      const span = Math.max(1, maxCount - minCount + 1);
      const count = Math.min(copy.length, minCount + this.nextInt(span));
      return copy.slice(0, count).sort();
    },
  };
}

// ---------------------------------------------------------------------------
// Rust Lexical Scanner & Brace-Aware AST Utilities (zero external deps)
// ---------------------------------------------------------------------------

function isIdentStart(ch) {
  return (ch >= "a" && ch <= "z") || (ch >= "A" && ch <= "Z") || ch === "_";
}

function isIdentCont(ch) {
  return isIdentStart(ch) || (ch >= "0" && ch <= "9");
}

function isDigit(ch) {
  return ch >= "0" && ch <= "9";
}

/**
 * Tokenizes Rust source into lexical spans with exact byte/char offsets so
 * transforms never corrupt comments, strings, raw strings, char literals, or
 * nested braces.
 */
function lexRust(src) {
  const tokens = [];
  const n = src.length;
  let i = 0;

  while (i < n) {
    const ch = src[i];

    // Whitespace
    if (ch === " " || ch === "\t" || ch === "\n" || ch === "\r") {
      const start = i;
      while (i < n && (src[i] === " " || src[i] === "\t" || src[i] === "\n" || src[i] === "\r")) {
        i++;
      }
      tokens.push({ kind: "ws", start, end: i, text: src.slice(start, i) });
      continue;
    }

    // Line comment
    if (ch === "/" && src[i + 1] === "/") {
      const start = i;
      i += 2;
      while (i < n && src[i] !== "\n") i++;
      tokens.push({ kind: "comment", start, end: i, text: src.slice(start, i) });
      continue;
    }

    // Nested block comment
    if (ch === "/" && src[i + 1] === "*") {
      const start = i;
      i += 2;
      let depth = 1;
      while (i < n && depth > 0) {
        if (src[i] === "/" && src[i + 1] === "*") {
          depth++;
          i += 2;
        } else if (src[i] === "*" && src[i + 1] === "/") {
          depth--;
          i += 2;
        } else {
          i++;
        }
      }
      tokens.push({ kind: "comment", start, end: i, text: src.slice(start, i) });
      continue;
    }

    // Raw strings: r"...", r#"..."#, br#"..."#, cr#"..."#
    if (
      (ch === "r" || ((ch === "b" || ch === "c") && src[i + 1] === "r")) &&
      (() => {
        let j = ch === "r" ? i + 1 : i + 2;
        while (j < n && src[j] === "#") j++;
        return src[j] === '"';
      })()
    ) {
      const start = i;
      let j = ch === "r" ? i + 1 : i + 2;
      let hashes = 0;
      while (j < n && src[j] === "#") {
        hashes++;
        j++;
      }
      j++; // skip opening '"'
      const closing = '"' + "#".repeat(hashes);
      const endIdx = src.indexOf(closing, j);
      i = endIdx === -1 ? n : endIdx + closing.length;
      tokens.push({ kind: "str", start, end: i, text: src.slice(start, i) });
      continue;
    }

    // Byte/C string literal: b"...", c"..."
    if ((ch === "b" || ch === "c") && src[i + 1] === '"') {
      const start = i;
      i += 2;
      while (i < n && src[i] !== '"') {
        if (src[i] === "\\") i += 2;
        else i++;
      }
      if (i < n) i++;
      tokens.push({ kind: "str", start, end: i, text: src.slice(start, i) });
      continue;
    }

    // Normal string literal: "..."
    if (ch === '"') {
      const start = i;
      i++;
      while (i < n && src[i] !== '"') {
        if (src[i] === "\\") i += 2;
        else i++;
      }
      if (i < n) i++;
      tokens.push({ kind: "str", start, end: i, text: src.slice(start, i) });
      continue;
    }

    // Byte literal: b'x' or b'\x..'
    if (ch === "b" && src[i + 1] === "'") {
      const start = i;
      i += 2;
      while (i < n && src[i] !== "'") {
        if (src[i] === "\\") i += 2;
        else i++;
      }
      if (i < n) i++;
      tokens.push({ kind: "char", start, end: i, text: src.slice(start, i) });
      continue;
    }

    // Char literal vs lifetime: 'a' / '\n' / '\u{...}' vs 'a / 'static
    if (ch === "'") {
      const start = i;
      if (src[i + 1] === "\\") {
        i += 2;
        while (i < n && src[i] !== "'") {
          if (src[i] === "\\") i += 2;
          else i++;
        }
        if (i < n) i++;
        tokens.push({ kind: "char", start, end: i, text: src.slice(start, i) });
        continue;
      }
      if (i + 2 < n && src[i + 2] === "'") {
        i += 3;
        tokens.push({ kind: "char", start, end: i, text: src.slice(start, i) });
        continue;
      }
      // Lifetime or loop label
      i++;
      while (i < n && isIdentCont(src[i])) i++;
      tokens.push({ kind: "lifetime", start, end: i, text: src.slice(start, i) });
      continue;
    }

    // Raw identifier r#ident
    if (ch === "r" && src[i + 1] === "#" && i + 2 < n && isIdentStart(src[i + 2])) {
      const start = i;
      i += 2;
      while (i < n && isIdentCont(src[i])) i++;
      tokens.push({ kind: "ident", start, end: i, text: src.slice(start, i) });
      continue;
    }

    // Identifier / keyword
    if (isIdentStart(ch)) {
      const start = i;
      while (i < n && isIdentCont(src[i])) i++;
      tokens.push({ kind: "ident", start, end: i, text: src.slice(start, i) });
      continue;
    }

    // Number literal (int or float, including 0x/0b/0o and type suffix)
    if (isDigit(ch)) {
      const start = i;
      if (ch === "0" && (src[i + 1] === "x" || src[i + 1] === "X")) {
        i += 2;
        while (i < n && /[0-9a-fA-F_]/.test(src[i])) i++;
      } else if (ch === "0" && (src[i + 1] === "b" || src[i + 1] === "B")) {
        i += 2;
        while (i < n && /[01_]/.test(src[i])) i++;
      } else if (ch === "0" && (src[i + 1] === "o" || src[i + 1] === "O")) {
        i += 2;
        while (i < n && /[0-7_]/.test(src[i])) i++;
      } else {
        while (i < n && (isDigit(src[i]) || src[i] === "_")) i++;
        if (src[i] === "." && src[i + 1] !== "." && !isIdentStart(src[i + 1] ?? "")) {
          i++;
          while (i < n && (isDigit(src[i]) || src[i] === "_")) i++;
        }
        if ((src[i] === "e" || src[i] === "E") && (isDigit(src[i + 1] ?? "") || src[i + 1] === "+" || src[i + 1] === "-")) {
          i++;
          if (src[i] === "+" || src[i] === "-") i++;
          while (i < n && (isDigit(src[i]) || src[i] === "_")) i++;
        }
      }
      // Optional type suffix (u8, i32, usize, f64, _u32, etc.)
      if (i < n && isIdentStart(src[i])) {
        while (i < n && isIdentCont(src[i])) i++;
      }
      tokens.push({ kind: "num", start, end: i, text: src.slice(start, i) });
      continue;
    }

    // Multi-char punctuation
    const two = src.slice(i, i + 2);
    if (
      ["==", "!=", "<=", ">=", "->", "=>", "::", "..", "&&", "||", "<<", ">>", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^="].includes(two)
    ) {
      tokens.push({ kind: "punct", start: i, end: i + 2, text: two });
      i += 2;
      continue;
    }

    tokens.push({ kind: "punct", start: i, end: i + 1, text: ch });
    i++;
  }

  return tokens;
}

function sigTokens(tokens) {
  return tokens.filter((t) => t.kind !== "ws" && t.kind !== "comment");
}

function findMatchingDelim(stoks, openIdx) {
  const open = stoks[openIdx].text;
  const close = open === "{" ? "}" : open === "(" ? ")" : open === "[" ? "]" : null;
  if (!close) return -1;
  let depth = 0;
  for (let i = openIdx; i < stoks.length; i++) {
    if (stoks[i].text === open) depth++;
    else if (stoks[i].text === close) {
      depth--;
      if (depth === 0) return i;
    }
  }
  return -1;
}

/**
 * Finds every concrete `fn <name>(...) { ... }` definition in `src` along with
 * its attribute list, qualifiers (`const`, `unsafe`, `extern`, `pub`), whether
 * it is inside a `trait` / `extern` / `impl` block, and exact character offsets.
 */
function findRustFunctions(src, stoks) {
  const fns = [];
  const blockStack = []; // tracks enclosing `{` context: "trait" | "impl" | "extern" | "mod" | "fn" | "other"
  const braceCloseToCtx = new Map();

  for (let i = 0; i < stoks.length; i++) {
    const t = stoks[i];
    if (t.text === "}") {
      if (braceCloseToCtx.has(i)) blockStack.pop();
      continue;
    }

    // Track entering trait / extern / impl / mod blocks
    if (t.kind === "ident" && (t.text === "trait" || t.text === "impl" || t.text === "mod")) {
      let j = i + 1;
      while (j < stoks.length && stoks[j].text !== "{" && stoks[j].text !== ";") {
        if (stoks[j].text === "(" || stoks[j].text === "[") {
          const m = findMatchingDelim(stoks, j);
          if (m === -1) break;
          j = m + 1;
          continue;
        }
        j++;
      }
      if (j < stoks.length && stoks[j].text === "{") {
        const closeIdx = findMatchingDelim(stoks, j);
        if (closeIdx !== -1) {
          blockStack.push(t.text);
          braceCloseToCtx.set(closeIdx, t.text);
        }
      }
      continue;
    }

    // Detect `extern "C" { ... }` foreign blocks (NOT `extern "C" fn ...`)
    if (t.kind === "ident" && t.text === "extern") {
      let j = i + 1;
      if (j < stoks.length && stoks[j].kind === "str") j++;
      if (j < stoks.length && stoks[j].text === "{") {
        const closeIdx = findMatchingDelim(stoks, j);
        if (closeIdx !== -1) {
          blockStack.push("extern");
          braceCloseToCtx.set(closeIdx, "extern");
        }
      }
      continue;
    }

    if (t.kind !== "ident" || t.text !== "fn") continue;
    // Skip `fn(...)` function pointer types (`fn` immediately followed by `(`)
    if (i + 1 >= stoks.length || stoks[i + 1].kind !== "ident") continue;

    const fnName = stoks[i + 1].text;

    // Walk backward across qualifiers (`pub(...)`, `default`, `const`, `async`, `unsafe`, `extern "..."`)
    let headerStartIdx = i;
    let isConst = false;
    let isAsync = false;
    let isUnsafe = false;
    let isExternAbi = false;
    let isPub = false;

    let b = i - 1;
    while (b >= 0) {
      const prev = stoks[b];
      if (prev.kind === "str" && b > 0 && stoks[b - 1].kind === "ident" && stoks[b - 1].text === "extern") {
        isExternAbi = true;
        headerStartIdx = b - 1;
        b -= 2;
        continue;
      }
      if (prev.text === ")" && b > 0) {
        // Check `pub(...)`
        let pDepth = 1;
        let pIdx = b - 1;
        while (pIdx >= 0 && pDepth > 0) {
          if (stoks[pIdx].text === ")") pDepth++;
          else if (stoks[pIdx].text === "(") pDepth--;
          pIdx--;
        }
        if (pIdx >= 0 && stoks[pIdx].kind === "ident" && stoks[pIdx].text === "pub") {
          isPub = true;
          headerStartIdx = pIdx;
          b = pIdx - 1;
          continue;
        }
        break;
      }
      if (prev.kind === "ident") {
        if (prev.text === "const") {
          isConst = true;
          headerStartIdx = b;
          b--;
          continue;
        }
        if (prev.text === "async") {
          isAsync = true;
          headerStartIdx = b;
          b--;
          continue;
        }
        if (prev.text === "unsafe") {
          isUnsafe = true;
          headerStartIdx = b;
          b--;
          continue;
        }
        if (prev.text === "extern") {
          isExternAbi = true;
          headerStartIdx = b;
          b--;
          continue;
        }
        if (prev.text === "pub") {
          isPub = true;
          headerStartIdx = b;
          b--;
          continue;
        }
        if (prev.text === "default") {
          headerStartIdx = b;
          b--;
          continue;
        }
      }
      break;
    }

    // Walk backward across preceding outer attributes `#[...]`
    const attrs = [];
    let attrScan = headerStartIdx - 1;
    while (attrScan >= 1 && stoks[attrScan].text === "]") {
      let brDepth = 1;
      let k = attrScan - 1;
      while (k >= 0 && brDepth > 0) {
        if (stoks[k].text === "]") brDepth++;
        else if (stoks[k].text === "[") brDepth--;
        k--;
      }
      if (k >= 0 && stoks[k].text === "#") {
        // Make sure it's outer attribute `#[...]`, not inner `#![...]`
        if (k + 1 < stoks.length && stoks[k + 1].text === "[") {
          attrs.unshift({
            startIdx: k,
            endIdx: attrScan,
            startOffset: stoks[k].start,
            endOffset: stoks[attrScan].end,
            text: src.slice(stoks[k].start, stoks[attrScan].end),
          });
          attrScan = k - 1;
          continue;
        }
      }
      break;
    }

    // Walk forward to find parameter list `(...)`, optional return type `-> ...`, and body `{ ... }`
    let cur = i + 2;
    // Skip optional generic `<...>`
    if (cur < stoks.length && stoks[cur].text === "<") {
      let gDepth = 1;
      cur++;
      while (cur < stoks.length && gDepth > 0) {
        if (stoks[cur].text === "<") gDepth++;
        else if (stoks[cur].text === ">") gDepth--;
        else if (stoks[cur].text === ">>") gDepth -= 2;
        cur++;
      }
    }
    if (cur >= stoks.length || stoks[cur].text !== "(") continue;
    const paramsClose = findMatchingDelim(stoks, cur);
    if (paramsClose === -1) continue;

    cur = paramsClose + 1;
    let hasReturnType = false;
    let returnTypeText = "";
    const retStart = cur;
    while (cur < stoks.length && stoks[cur].text !== "{" && stoks[cur].text !== ";") {
      if (stoks[cur].text === "->") hasReturnType = true;
      if (stoks[cur].text === "(" || stoks[cur].text === "[") {
        const m = findMatchingDelim(stoks, cur);
        if (m === -1) break;
        cur = m + 1;
        continue;
      }
      cur++;
    }
    if (cur >= stoks.length || stoks[cur].text !== "{") continue;
    if (hasReturnType) {
      returnTypeText = src.slice(stoks[retStart].start, stoks[cur].start).trim();
    }

    const bodyOpenIdx = cur;
    const bodyCloseIdx = findMatchingDelim(stoks, bodyOpenIdx);
    if (bodyCloseIdx === -1) continue;

    const attrJoined = attrs.map((a) => a.text).join(" ");
    const isNoMangle = /\bno_mangle\b/.test(attrJoined);
    const isNaked = /\bnaked\b/.test(attrJoined);
    const isExported = isNoMangle || fnName === "rust_entry" || fnName === "main";
    const enclosing = blockStack[blockStack.length - 1] ?? "top";
    const isNestedInFn = blockStack.includes("fn");

    fns.push({
      name: fnName,
      fnTokIdx: i,
      headerStartIdx,
      headerStartOffset: stoks[headerStartIdx].start,
      firstAttrOffset: attrs.length > 0 ? attrs[0].startOffset : stoks[headerStartIdx].start,
      attrs,
      isConst,
      isAsync,
      isUnsafe,
      isExternAbi,
      isPub,
      isNoMangle,
      isNaked,
      isExported,
      hasReturnType,
      returnTypeText,
      enclosing,
      isNestedInFn,
      bodyOpenIdx,
      bodyCloseIdx,
      bodyOpenOffset: stoks[bodyOpenIdx].start,
      bodyCloseOffset: stoks[bodyCloseIdx].start,
    });

    // Track entering this fn's body so nested fns are detected cleanly.
    blockStack.push("fn");
    braceCloseToCtx.set(bodyCloseIdx, "fn");
  }

  return fns;
}

function applyTextEdits(src, edits) {
  // edits: Array<{ start, end, replacement }> (non-overlapping)
  const sorted = [...edits].sort((a, b) => b.start - a.start || b.end - a.end);
  let out = src;
  let lastStart = Infinity;
  for (const e of sorted) {
    if (e.end > lastStart) {
      // Skip overlapping edit deterministically rather than corrupting source.
      continue;
    }
    out = out.slice(0, e.start) + e.replacement + out.slice(e.end);
    lastStart = e.start;
  }
  return out;
}

// ---------------------------------------------------------------------------
// Source-Level EMI & Perturbation Transforms (4 deterministic variants)
// ---------------------------------------------------------------------------

/**
 * Transform 1: EMI Dead-Branch Injection
 * Injects `if core::hint::black_box(false) { ... }` blocks referencing live
 * locals (`addr_of!` / `addr_of_mut!` + dead loop) and dead loop exits
 * (`break;` / `continue;`) + dead early returns in `-> ()` functions.
 */
function transformDeadBranch(src, rng) {
  const stoks = sigTokens(lexRust(src));
  const fns = findRustFunctions(src, stoks);
  const edits = [];
  let sites = 0;

  for (const fn of fns) {
    if (fn.isConst || fn.isAsync || fn.enclosing === "extern") continue;
    // Skip nested helper functions inside another fn body to avoid overlapping edits.
    if (fn.isNestedInFn) continue;

    // 1. Dead early return at start of `-> ()` functions (excluding empty bodies).
    if (!fn.hasReturnType && fn.bodyCloseIdx > fn.bodyOpenIdx + 1) {
      edits.push({
        start: fn.bodyOpenOffset + 1,
        end: fn.bodyOpenOffset + 1,
        replacement: `\n    if core::hint::black_box(false) { return; }\n`,
      });
      sites++;
    }

    // 2. Scan inside function body for `let [mut] <ident> [: <ty>] = <expr>;` and `while`/`for` loops.
    //    Stay at statement boundaries (parenDepth === 0 && bracketDepth === 0, not inside nested fn/const/static/closure).
    let parenDepth = 0;
    let bracketDepth = 0;
    const stmtSkipRanges = [];

    // Find nested `fn`/`const`/`static`/`struct`/`enum`/`impl`/`trait` inside body to skip.
    for (let k = fn.bodyOpenIdx + 1; k < fn.bodyCloseIdx; k++) {
      const tk = stoks[k];
      if (
        tk.kind === "ident" &&
        ["fn", "const", "static", "struct", "enum", "impl", "trait"].includes(tk.text)
      ) {
        let j = k + 1;
        while (j < fn.bodyCloseIdx && stoks[j].text !== "{" && stoks[j].text !== ";") {
          j++;
        }
        if (j < fn.bodyCloseIdx && stoks[j].text === "{") {
          const close = findMatchingDelim(stoks, j);
          if (close !== -1) {
            stmtSkipRanges.push([k, close]);
            k = close;
          }
        } else if (j < fn.bodyCloseIdx && stoks[j].text === ";") {
          stmtSkipRanges.push([k, j]);
          k = j;
        }
      }
    }
    const inSkip = (idx) => stmtSkipRanges.some(([s, e]) => idx >= s && idx <= e);

    let localInjections = 0;
    let loopInjections = 0;
    for (let k = fn.bodyOpenIdx + 1; k < fn.bodyCloseIdx; k++) {
      if (inSkip(k)) continue;
      const tk = stoks[k];
      if (tk.text === "(") {
        parenDepth++;
        continue;
      }
      if (tk.text === ")") {
        parenDepth--;
        continue;
      }
      if (tk.text === "[") {
        bracketDepth++;
        continue;
      }
      if (tk.text === "]") {
        bracketDepth--;
        continue;
      }
      if (parenDepth !== 0 || bracketDepth !== 0) continue;

      // Dead exit inside `while` or `for` loop body
      if (tk.kind === "ident" && (tk.text === "while" || tk.text === "for")) {
        // Avoid `while let`? Actually `if black_box(false) { break; }` is valid in `while let` too!
        let j = k + 1;
        let p = 0;
        let br = 0;
        while (j < fn.bodyCloseIdx) {
          if (stoks[j].text === "(") p++;
          else if (stoks[j].text === ")") p--;
          else if (stoks[j].text === "[") br++;
          else if (stoks[j].text === "]") br--;
          else if (stoks[j].text === "{" && p === 0 && br === 0) break;
          else if (stoks[j].text === ";" && p === 0 && br === 0) {
            j = fn.bodyCloseIdx;
            break;
          }
          j++;
        }
        if (j < fn.bodyCloseIdx && stoks[j].text === "{") {
          // Ensure we didn't stop at a struct literal inside the condition (skip if preceded by uppercase ident)
          const prevTok = stoks[j - 1];
          const looksLikeStructLit =
            prevTok && prevTok.kind === "ident" && /^[A-Z]/.test(prevTok.text);
          if (!looksLikeStructLit && loopInjections < 6) {
            const action = rng.chance(0.5) ? "break" : "continue";
            edits.push({
              start: stoks[j].end,
              end: stoks[j].end,
              replacement: `\n        if core::hint::black_box(false) { core::hint::black_box(0usize); ${action}; }\n`,
            });
            loopInjections++;
            sites++;
          }
        }
        continue;
      }

      // `let [mut] <ident> [: <ty>] = <expr>;`
      if (tk.kind === "ident" && tk.text === "let" && localInjections < 8) {
        const prev = stoks[k - 1];
        // Skip `if let` and `while let`
        if (prev && prev.kind === "ident" && (prev.text === "if" || prev.text === "while")) {
          continue;
        }
        let j = k + 1;
        let isMut = false;
        if (j < fn.bodyCloseIdx && stoks[j].kind === "ident" && stoks[j].text === "mut") {
          isMut = true;
          j++;
        }
        if (j >= fn.bodyCloseIdx || stoks[j].kind !== "ident") continue;
        const varName = stoks[j].text;
        if (varName.startsWith("_")) continue;
        // Skip binding if immediately followed by `(` or `{` (tuple/struct pattern) or `@`
        const afterVar = stoks[j + 1];
        if (!afterVar || (afterVar.text !== "=" && afterVar.text !== ":")) continue;

        // Find the `=` and terminating `;` at matching brace/paren/bracket depth.
        let sawEq = false;
        let dBrace = 0;
        let dParen = 0;
        let dBrack = 0;
        let endSemi = -1;
        let sawLetElse = false;
        for (let m = j + 1; m < fn.bodyCloseIdx; m++) {
          const mt = stoks[m];
          if (mt.text === "{") dBrace++;
          else if (mt.text === "}") dBrace--;
          else if (mt.text === "(") dParen++;
          else if (mt.text === ")") dParen--;
          else if (mt.text === "[") dBrack++;
          else if (mt.text === "]") dBrack--;
          else if (dBrace === 0 && dParen === 0 && dBrack === 0) {
            if (mt.text === "=") sawEq = true;
            else if (mt.kind === "ident" && mt.text === "else") sawLetElse = true;
            else if (mt.text === ";") {
              endSemi = m;
              break;
            }
          }
        }
        if (!sawEq || sawLetElse || endSemi === -1) continue;

        // Avoid injecting on bindings whose RHS is `MaybeUninit::uninit()` only if we read value;
        // `addr_of!` / `addr_of_mut!` is 100% safe even on `MaybeUninit` and non-Copy values!
        if (rng.chance(0.75)) {
          let snippet;
          if (isMut) {
            snippet = `\n    if core::hint::black_box(false) { let __emi_p = core::ptr::addr_of_mut!(${varName}); let mut __emi_i = 0usize; while __emi_i < core::hint::black_box(2usize) { core::hint::black_box(__emi_p); __emi_i = __emi_i.wrapping_add(1); } }\n`;
          } else {
            snippet = `\n    if core::hint::black_box(false) { core::hint::black_box(core::ptr::addr_of!(${varName})); }\n`;
          }
          edits.push({
            start: stoks[endSemi].end,
            end: stoks[endSemi].end,
            replacement: snippet,
          });
          localInjections++;
          sites++;
        }
      }
    }
  }

  return { src: applyTextEdits(src, edits), sites };
}

/**
 * Transform 2: Inlining Perturbation
 * Flips existing `#[inline(always)]` <-> `#[inline(never)]` and injects
 * `#[inline(always)]` / `#[inline(never)]` on internal functions & impl methods.
 */
function transformInlinePerturb(src, rng) {
  const stoks = sigTokens(lexRust(src));
  const fns = findRustFunctions(src, stoks);
  const edits = [];
  let sites = 0;

  for (const fn of fns) {
    if (fn.isConst || fn.isNaked || fn.isExported || fn.enclosing === "extern") continue;
    const inlineAttr = fn.attrs.find((a) => /^#\[\s*inline\b/.test(a.text));
    if (inlineAttr) {
      let replacement;
      if (inlineAttr.text.includes("never")) {
        replacement = "#[inline(always)]";
      } else {
        replacement = "#[inline(never)]";
      }
      edits.push({
        start: inlineAttr.startOffset,
        end: inlineAttr.endOffset,
        replacement,
      });
      sites++;
    } else {
      const choice = rng.chance(0.5) ? "#[inline(always)]" : "#[inline(never)]";
      edits.push({
        start: fn.firstAttrOffset,
        end: fn.firstAttrOffset,
        replacement: `${choice}\n`,
      });
      sites++;
    }
  }

  // Fallback for fixtures where all functions are exported (e.g., 37_native_vec):
  // still inject an inline-perturbed internal trampoline called by `rust_entry`.
  if (sites === 0) {
    const entry = fns.find((f) => f.name === "rust_entry");
    if (entry) {
      const choice = rng.chance(0.5) ? "#[inline(always)]" : "#[inline(never)]";
      edits.push({
        start: entry.bodyOpenOffset + 1,
        end: entry.bodyOpenOffset + 1,
        replacement: `\n    ${choice} fn __emi_inline_noop(x: usize) -> usize { x.wrapping_add(1) }\n    core::hint::black_box(__emi_inline_noop(0));\n`,
      });
      sites++;
    }
  }

  return { src: applyTextEdits(src, edits), sites };
}

/**
 * Transform 3: `black_box` Perturbation
 * Wraps explicitly typed integer literals (`42u32`, `0usize`, `0xffu8`, etc.)
 * and eligible `true`/`false` literals inside non-const function bodies in
 * `core::hint::black_box(...)`.
 */
function transformBlackBox(src, rng) {
  const stoks = sigTokens(lexRust(src));
  const fns = findRustFunctions(src, stoks);
  const edits = [];
  let sites = 0;

  const TYPED_INT_RE = /^(?:0x[0-9a-fA-F_]+|0b[01_]+|0o[0-7_]+|[0-9][0-9_]*)_?(?:u8|u16|u32|u64|u128|usize|i8|i16|i32|i64|i128|isize)$/;

  for (const fn of fns) {
    if (fn.isConst || fn.isNestedInFn || fn.enclosing === "extern") continue;

    // Collect nested const/static/attribute/macro/array-len ranges to avoid touching.
    const skipRanges = [];
    for (let k = fn.bodyOpenIdx + 1; k < fn.bodyCloseIdx; k++) {
      const tk = stoks[k];
      // Skip nested const/static/fn items
      if (tk.kind === "ident" && (tk.text === "const" || tk.text === "static")) {
        let j = k + 1;
        let d = 0;
        while (j < fn.bodyCloseIdx) {
          if (stoks[j].text === "{") d++;
          else if (stoks[j].text === "}") d--;
          else if (stoks[j].text === ";" && d === 0) break;
          j++;
        }
        skipRanges.push([k, j]);
        k = j;
        continue;
      }
      // Skip attributes `#[...]`
      if (tk.text === "#" && k + 1 < fn.bodyCloseIdx && stoks[k + 1].text === "[") {
        const close = findMatchingDelim(stoks, k + 1);
        if (close !== -1) {
          skipRanges.push([k, close]);
          k = close;
          continue;
        }
      }
      // Skip macro invocations `ident!(...)` / `ident![...]` / `ident!{...}`
      if (
        tk.kind === "ident" &&
        k + 2 < fn.bodyCloseIdx &&
        stoks[k + 1].text === "!" &&
        ["(", "[", "{"].includes(stoks[k + 2].text)
      ) {
        const close = findMatchingDelim(stoks, k + 2);
        if (close !== -1) {
          skipRanges.push([k, close]);
          k = close;
          continue;
        }
      }
      // Skip array length `[T; N]` — inside `[...]`, anything after `;` up to `]`
      if (tk.text === "[") {
        const close = findMatchingDelim(stoks, k);
        if (close !== -1) {
          let depth = 0;
          for (let m = k + 1; m < close; m++) {
            if (stoks[m].text === "[" || stoks[m].text === "(" || stoks[m].text === "{") depth++;
            else if (stoks[m].text === "]" || stoks[m].text === ")" || stoks[m].text === "}") depth--;
            else if (stoks[m].text === ";" && depth === 0) {
              skipRanges.push([m, close]);
              break;
            }
          }
        }
      }
    }
    const inSkip = (idx) => skipRanges.some(([s, e]) => idx >= s && idx <= e);

    // Track `match` arm patterns (between start of arm and `=>`) so we never wrap pattern literals.
    const matchPatternRanges = [];
    for (let k = fn.bodyOpenIdx + 1; k < fn.bodyCloseIdx; k++) {
      if (stoks[k].kind === "ident" && stoks[k].text === "match") {
        let j = k + 1;
        let p = 0;
        while (j < fn.bodyCloseIdx) {
          if (stoks[j].text === "(") p++;
          else if (stoks[j].text === ")") p--;
          else if (stoks[j].text === "{" && p === 0) break;
          j++;
        }
        if (j < fn.bodyCloseIdx && stoks[j].text === "{") {
          const close = findMatchingDelim(stoks, j);
          if (close !== -1) {
            // Conservatively skip the entire match block's arm patterns by walking top-level `=>` inside it.
            let armStart = j + 1;
            let d = 0;
            for (let m = j + 1; m < close; m++) {
              const mt = stoks[m].text;
              if (mt === "{" || mt === "(" || mt === "[") d++;
              else if (mt === "}" || mt === ")" || mt === "]") d--;
              else if (d === 0 && mt === "=>") {
                matchPatternRanges.push([armStart, m]);
              } else if (d === 0 && (mt === "," || mt === "}")) {
                armStart = m + 1;
              }
            }
          }
        }
      }
    }
    const inMatchPat = (idx) => matchPatternRanges.some(([s, e]) => idx >= s && idx <= e);

    for (let k = fn.bodyOpenIdx + 1; k < fn.bodyCloseIdx; k++) {
      if (inSkip(k) || inMatchPat(k)) continue;
      const tk = stoks[k];
      const prev = stoks[k - 1];
      const next = stoks[k + 1];

      const isTypedInt = tk.kind === "num" && TYPED_INT_RE.test(tk.text);
      const isBoolLit = tk.kind === "ident" && (tk.text === "true" || tk.text === "false");
      if (!isTypedInt && !isBoolLit) continue;

      // Safety checks on surrounding tokens:
      // - Never wrap right after `.` (field/tuple index), `..`, `..=`, `-` (unary neg could change -1i32 vs -(1i32), wait: -black_box(1i32) works except for i32::MIN, so skip after `-`!), `&`, `::`
      if (prev && [".", "..", "-", "&", "::", "|", "=>"].includes(prev.text)) continue;
      // - Never wrap right before `..`, `=>`, `|`, `:` (struct field shorthand / type), `as`? Wait: `(black_box(1u32)) as i32` is valid when parenthesized!
      if (next && ["..", "=>", "|", ":"].includes(next.text)) continue;
      // - Avoid wrapping right inside `if let ... =` / `matches!` patterns: only allow after safe expr starters
      if (
        prev &&
        !["(", ",", "=", "+", "*", "/", "%", "^", "<<", ">>", "<", "<=", ">", ">=", "==", "!=", "&&", "||", "[", "return"].includes(
          prev.text,
        )
      ) {
        continue;
      }

      if (rng.chance(0.65)) {
        edits.push({
          start: tk.start,
          end: tk.end,
          replacement: `(core::hint::black_box(${tk.text}))`,
        });
        sites++;
      }
    }
  }

  // Fallback if a fixture has no typed int/bool literals (e.g. `37_native_vec` uses untyped `3`, `5`):
  if (sites === 0) {
    const entry = fns.find((f) => f.name === "rust_entry");
    if (entry) {
      edits.push({
        start: entry.bodyOpenOffset + 1,
        end: entry.bodyOpenOffset + 1,
        replacement: `\n    let _ = core::hint::black_box(0usize);\n`,
      });
      sites++;
    }
  }

  return { src: applyTextEdits(src, edits), sites };
}

/**
 * Transform 4: `#[repr(transparent)]` + Redundant Scope-Block & Identity Wrapper
 * Appends `#[repr(transparent)] struct __EmiTransparent<T>(T);` +
 * `#[inline(never)] fn __emi_id<T>(x: T) -> T { __EmiTransparent(core::hint::black_box(x)).0 }`
 * and wraps non-const function bodies in redundant scope blocks returning via `__emi_id`.
 */
function transformTransparentWrap(src, rng) {
  const stoks = sigTokens(lexRust(src));
  const fns = findRustFunctions(src, stoks);
  const edits = [];
  let sites = 0;

  for (const fn of fns) {
    if (fn.isConst || fn.isAsync || fn.isNestedInFn || fn.enclosing === "extern") continue;
    // Skip diverging functions (`-> !`)
    if (fn.hasReturnType && /\b!\s*$/.test(fn.returnTypeText)) continue;
    // Skip empty body functions unless we still wrap them in a redundant block
    const wrapWithId = rng.chance(0.75) || fn.name === "rust_entry";
    if (!wrapWithId) continue;

    if (fn.bodyOpenOffset + 1 === fn.bodyCloseOffset) {
      edits.push({
        start: fn.bodyOpenOffset + 1,
        end: fn.bodyCloseOffset,
        replacement: `\n    {\n        let __emi_v = {};\n        crate::__emi_id(__emi_v)\n    }\n`,
      });
    } else {
      // Wrap `{ <body> }` -> `{ { #[allow(unreachable_code)] let __emi_v = { <body> }; crate::__emi_id(__emi_v) } }`
      edits.push({
        start: fn.bodyOpenOffset + 1,
        end: fn.bodyOpenOffset + 1,
        replacement: `\n    {\n        #[allow(unreachable_code)]\n        let __emi_v = {\n`,
      });
      edits.push({
        start: fn.bodyCloseOffset,
        end: fn.bodyCloseOffset,
        replacement: `\n        };\n        #[allow(unreachable_code)]\n        crate::__emi_id(__emi_v)\n    }\n`,
      });
    }
    sites++;
  }

  const helper = `

#[repr(transparent)]
struct __EmiTransparent<T>(T);

#[inline(never)]
#[allow(dead_code)]
fn __emi_id<T>(x: T) -> T {
    let w = __EmiTransparent(core::hint::black_box(x));
    w.0
}
`;

  return { src: applyTextEdits(src, edits) + helper, sites };
}

const EMI_TRANSFORMS = [
  { name: "emi_dead_branch", fn: transformDeadBranch },
  { name: "emi_inline_perturb", fn: transformInlinePerturb },
  { name: "emi_black_box", fn: transformBlackBox },
  { name: "emi_transparent_wrap", fn: transformTransparentWrap },
];

// ---------------------------------------------------------------------------
// Compilation & Execution Helpers
// ---------------------------------------------------------------------------

function execAsync(cmd, args, { cwd = REPO_ROOT, env, timeoutMs = 0 } = {}) {
  return new Promise((resolve) => {
    const child = spawn(cmd, args, { cwd, env });
    let stdout = "";
    let stderr = "";
    let timedOut = false;
    let timer = null;

    if (timeoutMs > 0) {
      timer = setTimeout(() => {
        timedOut = true;
        child.kill("SIGTERM");
        setTimeout(() => child.kill("SIGKILL"), 300);
      }, timeoutMs);
    }

    child.stdout.on("data", (d) => {
      stdout += d.toString();
    });
    child.stderr.on("data", (d) => {
      stderr += d.toString();
    });
    child.on("close", (code, signal) => {
      if (timer) clearTimeout(timer);
      resolve({
        code: timedOut ? 124 : code ?? (signal ? 128 : 1),
        timedOut,
        stdout,
        stderr,
      });
    });
  });
}

function parseCostProfile(stderrText) {
  const profile = {};
  for (const line of stderrText.split("\n")) {
    const idx = line.indexOf("mires-cost-profile:");
    if (idx === -1) continue;
    const rest = line.slice(idx + "mires-cost-profile:".length).trim();
    const eq = rest.indexOf("=");
    if (eq === -1) continue;
    const key = rest.slice(0, eq).trim();
    const val = Number(rest.slice(eq + 1).trim());
    if (key && Number.isFinite(val)) {
      profile[key] = val;
    }
  }
  return profile;
}

function countCachePartitions(cacheDir) {
  if (!cacheDir) return { stage1Parts: 0, stage2Parts: 0, total: 0 };
  const countExt = (subdir, ext) => {
    const dir = path.join(cacheDir, subdir);
    if (!fs.existsSync(dir)) return 0;
    return fs.readdirSync(dir).filter((name) => name.endsWith(ext)).length;
  };
  const stage2Parts = countExt("parts", ".part");
  const stage1Parts = Math.max(
    countExt("repr", ".repr"),
    countExt("heap", ".heap"),
    countExt("ecast", ".ecast"),
  );
  return { stage1Parts, stage2Parts, total: Math.max(stage1Parts, stage2Parts) };
}

function fixtureUsesMires(srcPath) {
  const text = fs.readFileSync(srcPath, "utf8");
  return /\bmires::|\buse mires\b/.test(text);
}

function buildSanitizedCompilerEnv({
  toolchain,
  jsExtraArgs,
  remapRoot,
  witnessMode,
  witnessCheck,
  witnessStrict,
  disablePasses,
  thinLto,
  cacheDir,
  costProfile,
}) {
  const env = { ...process.env };
  delete env.CARGO_INCREMENTAL;
  delete env.MIRES_CACHE_DISABLE;
  delete env.MIRES_CACHE_DIR;
  delete env.MIRES_WITNESS_CHECK;
  delete env.MIRES_WITNESS_STRICT;
  delete env.MIRES_ASSERT_ZERO_WITNESS_FAILURES;
  delete env.MIRES_WITNESS_FAULT;
  delete env.MIRES_THIN_LTO;
  delete env.MIRES_DISABLE_PASSES;
  delete env.MIRES_COST_PROFILE;
  delete env.MIRES_REMAP_ROOT;

  if (toolchain?.miresLink) {
    env.MIRES_LINK_BIN = toolchain.miresLink;
  }

  if (cacheDir) {
    fs.mkdirSync(cacheDir, { recursive: true });
    env.MIRES_CACHE_DIR = cacheDir;
  } else {
    env.MIRES_CACHE_DISABLE = "1";
  }

  if (jsExtraArgs !== undefined && jsExtraArgs !== null) {
    env.JS_EXTRA_ARGS = jsExtraArgs;
  }

  if (remapRoot) {
    env.MIRES_REMAP_ROOT = remapRoot;
  }

  if (witnessMode === "strict") {
    env.MIRES_WITNESS_CHECK = "1";
    env.MIRES_WITNESS_STRICT = "1";
  } else if (witnessMode === "zero") {
    env.MIRES_WITNESS_CHECK = "0";
  } else if (witnessMode === "unset") {
    // Intentionally leave all witness variables unset (default shipped user shell).
  } else {
    if (witnessCheck) env.MIRES_WITNESS_CHECK = "1";
    if (witnessStrict) env.MIRES_WITNESS_STRICT = "1";
  }

  if (disablePasses) {
    env.MIRES_DISABLE_PASSES = disablePasses;
  }

  if (thinLto === "on") {
    env.MIRES_THIN_LTO = "1";
  } else if (thinLto === "off") {
    env.MIRES_THIN_LTO = "0";
  }

  if (costProfile) {
    env.MIRES_COST_PROFILE = "1";
  }

  return env;
}

async function compileRustcArtifact({
  toolchain,
  srcPath,
  outPath,
  outDir,
  crateType = "cdylib",
  crateName = null,
  codegenUnits = 1,
  externs = [],
  searches = [],
  remapRoot = null,
  jsExtraArgs = "",
  witnessMode = null,
  witnessCheck = false,
  witnessStrict = false,
  disablePasses = null,
  thinLto = null,
  cacheDir = null,
  costProfile = false,
}) {
  fs.mkdirSync(outDir, { recursive: true });
  fs.rmSync(outPath, { force: true });

  const env = buildSanitizedCompilerEnv({
    toolchain,
    jsExtraArgs: null,
    remapRoot: null,
    witnessMode,
    witnessCheck,
    witnessStrict,
    disablePasses,
    thinLto,
    cacheDir,
    costProfile,
  });

  const args = [
    `+${toolchain.channel}`,
    `-Zcodegen-backend=${toolchain.dylib}`,
    "--edition",
    "2021",
    "--target",
    toolchain.target,
    ...toolchain.unstableArgs,
    "--sysroot",
    toolchain.sysroot,
    "--crate-type",
    crateType,
  ];
  if (crateName) {
    args.push("--crate-name", crateName);
  }
  args.push(
    `-Ccodegen-units=${codegenUnits}`,
    toolchain.panicFlag,
    "-Coverflow-checks=off",
    "-Cdebug-assertions=off",
    "-Cdebuginfo=0",
  );
  if (process.env.MIRES_RUST_OPT_LEVEL) {
    args.push(`-Copt-level=${process.env.MIRES_RUST_OPT_LEVEL}`);
  }
  if (process.env.MIRES_RUST_MIR_INLINE === "on") {
    args.push("-Zinline-mir");
  }
  args.push("--remap-path-prefix", `${REPO_ROOT}/=`);
  if (remapRoot) {
    args.push("--remap-path-prefix", `${path.resolve(remapRoot)}/=`);
  }
  args.push("--cfg", "mires", "--check-cfg=cfg(mires)");
  for (const ext of externs) {
    args.push("--extern", ext);
  }
  for (const dir of searches) {
    args.push("-L", `dependency=${dir}`);
  }
  args.push(`-Cllvm-args=js-producer=${toolchain.producerSha256}`);
  if (jsExtraArgs && jsExtraArgs.trim().length > 0) {
    args.push(`-Cllvm-args=${jsExtraArgs.trim()}`);
  }
  args.push("-o", outPath, srcPath);

  const compileStarted = Date.now();
  const compRes = await execAsync("rustc", args, { cwd: outDir, env });
  const compileMs = Date.now() - compileStarted;
  if (compRes.code !== 0) {
    fs.rmSync(outPath, { force: true });
  }
  return {
    code: compRes.code,
    stdout: compRes.stdout,
    stderr: compRes.stderr,
    compileMs,
    costProfile: costProfile ? parseCostProfile(compRes.stderr) : {},
    cachePartitions: countCachePartitions(cacheDir),
  };
}

async function compileAndRunFixture({
  toolchain,
  srcPath,
  outDir,
  esmShimPath,
  remapRoot = null,
  jsExtraArgs,
  witnessMode = null,
  witnessCheck = false,
  witnessStrict = false,
  disablePasses = null,
  thinLto = null,
  cacheDir = null,
  costProfile = false,
  codegenUnits = null,
  externs = [],
  searches = [],
  crateName = null,
  timeoutSecs,
}) {
  fs.mkdirSync(outDir, { recursive: true });
  const progPath = path.join(outDir, "prog.mjs");
  const shimLink = path.join(outDir, "shim.mjs");
  const bundlePath = path.join(outDir, "bundle.mjs");

  const effectiveExterns = [...externs];
  const effectiveSearches = [...searches];
  if (toolchain?.miresExtern && fixtureUsesMires(srcPath)) {
    effectiveExterns.push(`mires=${toolchain.miresExtern.rlibPath}`);
    effectiveSearches.push(toolchain.miresExtern.procMacroDir);
  }

  const fullJsExtraArgs = `${jsExtraArgs} js-shim-module=./shim.mjs`;
  let compRes;
  let compileMs;
  let parsedProfile = {};
  let cachePartitions = { stage1Parts: 0, stage2Parts: 0, total: 0 };

  if (codegenUnits !== null || crateName !== null) {
    const res = await compileRustcArtifact({
      toolchain,
      srcPath,
      outPath: progPath,
      outDir,
      crateType: "cdylib",
      crateName,
      codegenUnits: codegenUnits ?? 1,
      externs: effectiveExterns,
      searches: effectiveSearches,
      remapRoot,
      jsExtraArgs: fullJsExtraArgs,
      witnessMode,
      witnessCheck,
      witnessStrict,
      disablePasses,
      thinLto,
      cacheDir,
      costProfile,
    });
    compRes = res;
    compileMs = res.compileMs;
    parsedProfile = res.costProfile;
    cachePartitions = res.cachePartitions;
  } else {
    const env = buildSanitizedCompilerEnv({
      toolchain,
      jsExtraArgs: fullJsExtraArgs,
      remapRoot,
      witnessMode,
      witnessCheck,
      witnessStrict,
      disablePasses,
      thinLto,
      cacheDir,
      costProfile,
    });
    const compileArgs = [srcPath, progPath];
    for (const ext of effectiveExterns) {
      compileArgs.push("--extern", ext);
    }
    for (const dir of effectiveSearches) {
      compileArgs.push("--search", dir);
    }
    const compileStarted = Date.now();
    compRes = await execAsync(COMPILE_CORE_SH, compileArgs, { env });
    compileMs = Date.now() - compileStarted;
    parsedProfile = costProfile ? parseCostProfile(compRes.stderr) : {};
    cachePartitions = countCachePartitions(cacheDir);
  }

  if (compRes.code !== 0 || !fs.existsSync(progPath)) {
    return {
      ok: false,
      stage: "compile",
      compileMs,
      runMs: 0,
      exitCode: compRes.code,
      exitClass: "compile-error",
      stdout: "",
      stderr: `${compRes.stdout}\n${compRes.stderr}`.trim(),
      compileStderr: compRes.stderr,
      jsSha256: null,
      jsPath: progPath,
      costProfile: parsedProfile,
      cachePartitions,
    };
  }

  const jsBuf = fs.readFileSync(progPath);
  const jsSha256 = crypto.createHash("sha256").update(jsBuf).digest("hex");

  try {
    fs.rmSync(shimLink, { force: true });
    fs.symlinkSync(esmShimPath, shimLink);
  } catch {
    fs.copyFileSync(esmShimPath, shimLink);
  }
  fs.writeFileSync(
    bundlePath,
    'import { rust_entry } from "./prog.mjs";\nrust_entry();\n',
  );

  const runStarted = Date.now();
  const runRes = await execAsync(process.execPath, [bundlePath], {
    cwd: outDir,
    env: { ...process.env },
    timeoutMs: timeoutSecs * 1000,
  });
  const runMs = Date.now() - runStarted;
  const exitClass = runRes.timedOut ? "timeout" : runRes.code === 0 ? "ok" : "aborted";

  return {
    ok: true,
    stage: "run",
    compileMs,
    runMs,
    exitCode: runRes.code,
    exitClass,
    stdout: runRes.stdout,
    stderr: runRes.stderr,
    compileStderr: compRes.stderr,
    jsSha256,
    jsBytes: jsBuf.length,
    jsPath: progPath,
    costProfile: parsedProfile,
    cachePartitions,
  };
}

function shortDiff(labelA, textA, labelB, textB) {
  const a = textA.split("\n");
  const b = textB.split("\n");
  const max = Math.max(a.length, b.length);
  const lines = [];
  for (let i = 0; i < max && lines.length < 24; i++) {
    if (a[i] === b[i]) continue;
    if (a[i] !== undefined) lines.push(`  -${labelA}[${i + 1}]: ${a[i]}`);
    if (b[i] !== undefined) lines.push(`  +${labelB}[${i + 1}]: ${b[i]}`);
  }
  return lines.join("\n");
}

function thinLtoTotalCalls(costProfile) {
  return costProfile?.["phase.thin_lto.total.calls"] ?? 0;
}

function thinLtoStage1Calls(costProfile) {
  return costProfile?.["phase.thin_lto.stage1.calls"] ?? 0;
}

function fastDevCalls(costProfile) {
  return costProfile?.["phase.lane.C.fast_dev.calls"] ?? 0;
}

// ---------------------------------------------------------------------------
// Part A: Pass-Ablation & Mode-Equivalence Oracle
// ---------------------------------------------------------------------------

function buildAblationConfigs(fixtureName, seed, fast) {
  const rng = makeRng(hashSeed(seed, `ablate:${fixtureName}`));
  const configs = [
    {
      name: "dev_fast_on",
      jsExtraArgs: "js-profile=dev",
      witnessMode: "unset",
      disablePasses: null,
      thinLto: null,
      useCache: true,
      costProfile: true,
    },
    {
      name: "dev_fast_off",
      jsExtraArgs: "js-profile=dev js-fast-dev=off",
      witnessMode: "unset",
      disablePasses: null,
      thinLto: null,
      useCache: true,
      costProfile: true,
    },
    {
      name: "release_speed_thinlto_on",
      jsExtraArgs: "js-profile=release-speed js-thin-lto=on",
      witnessMode: "unset",
      disablePasses: null,
      thinLto: "on",
      useCache: false,
      costProfile: false,
    },
    {
      name: "release_speed_thinlto_off",
      jsExtraArgs: "js-profile=release-speed js-thin-lto=off",
      witnessMode: "unset",
      disablePasses: null,
      thinLto: "off",
      useCache: false,
      costProfile: false,
    },
    {
      name: "release_speed_witness_strict",
      jsExtraArgs: "js-profile=release-speed",
      witnessMode: "strict",
      disablePasses: null,
      thinLto: null,
      useCache: false,
      costProfile: false,
    },
    {
      name: "release_speed_no_witness",
      jsExtraArgs: "js-profile=release-speed",
      witnessMode: "unset",
      disablePasses: null,
      thinLto: null,
      useCache: false,
      costProfile: false,
    },
    {
      name: "release_fast",
      jsExtraArgs: "js-profile=release-fast",
      witnessMode: "strict",
      disablePasses: null,
      thinLto: null,
      useCache: false,
      costProfile: false,
    },
    {
      name: "release_size",
      jsExtraArgs: "js-profile=release-size",
      witnessMode: "strict",
      disablePasses: null,
      thinLto: null,
      useCache: false,
      costProfile: false,
    },
    {
      name: "release_speed_flat_abi_off",
      jsExtraArgs: "js-profile=release-speed js-jir-flat-abi=off",
      witnessMode: "strict",
      disablePasses: null,
      thinLto: null,
      useCache: false,
      costProfile: false,
    },
  ];

  const subsetCount = fast ? 2 : 4;
  const seenSubsets = new Set();
  for (let s = 0; s < subsetCount; s++) {
    let subset = rng.pickSubset(ABLATE_PASS_POOL, 1, 3);
    for (let retry = 0; retry < 8 && seenSubsets.has(subset.join(",")); retry++) {
      subset = rng.pickSubset(ABLATE_PASS_POOL, 1, 4);
    }
    const csv = subset.join(",");
    seenSubsets.add(csv);
    configs.push({
      name: `ablate_rand_${s + 1}(${csv})`,
      dirSlug: `ablate_rand_${s + 1}`,
      jsExtraArgs: "js-profile=release-speed",
      witnessMode: "strict",
      disablePasses: csv,
      thinLto: null,
      useCache: false,
      costProfile: false,
    });
  }

  return configs;
}

async function runAblationFixture({ fixture, workDir, toolchain, opts }) {
  const started = Date.now();
  const srcPath = path.join(CORE_TESTS_DIR, `${fixture}.rs`);
  const expectedPath = path.join(CORE_TESTS_DIR, `${fixture}.expected`);
  const expectAbort = fs.existsSync(path.join(CORE_TESTS_DIR, `${fixture}.expect_abort`));
  const expectedClass = expectAbort ? "aborted" : "ok";
  const expectedStdout = fs.existsSync(expectedPath)
    ? fs.readFileSync(expectedPath, "utf8")
    : null;

  const configs = buildAblationConfigs(fixture, opts.seed, opts.fast);
  const fixtureDir = path.join(workDir, "ablate", fixture);
  const results = new Map();
  const failures = [];

  for (const cfg of configs) {
    const outDir = path.join(fixtureDir, cfg.dirSlug ?? cfg.name);
    const cacheDir = cfg.useCache ? path.join(outDir, "cache") : null;
    const r = await compileAndRunFixture({
      toolchain,
      srcPath,
      outDir,
      esmShimPath: toolchain.esmShimPath,
      remapRoot: null,
      jsExtraArgs: cfg.jsExtraArgs,
      witnessMode: cfg.witnessMode,
      disablePasses: cfg.disablePasses,
      thinLto: cfg.thinLto,
      cacheDir,
      costProfile: cfg.costProfile,
      timeoutSecs: opts.timeoutSecs,
    });
    results.set(cfg.name, r);

    if (!r.ok) {
      failures.push({
        config: cfg.name,
        kind: "compile-error",
        detail: r.stderr.slice(-1200),
      });
      continue;
    }
    if (r.exitClass !== expectedClass) {
      failures.push({
        config: cfg.name,
        kind: "exit-class",
        detail: `expected=${expectedClass} actual=${r.exitClass} (code=${r.exitCode})\n${r.stderr.slice(0, 600)}`,
      });
      continue;
    }
    if (expectedStdout !== null && r.stdout !== expectedStdout) {
      failures.push({
        config: cfg.name,
        kind: "golden-mismatch",
        detail: shortDiff("expected", expectedStdout, cfg.name, r.stdout),
      });
    }
  }

  // Cross-config stdout & exit-class equivalence against `dev_fast_on` baseline
  const baseline = results.get("dev_fast_on");
  if (baseline?.ok) {
    for (const [name, r] of results) {
      if (name === "dev_fast_on" || !r.ok) continue;
      if (r.exitClass !== baseline.exitClass) {
        failures.push({
          config: name,
          kind: "cross-config-exit-divergence",
          detail: `dev_fast_on=${baseline.exitClass} vs ${name}=${r.exitClass}`,
        });
      } else if (r.stdout !== baseline.stdout) {
        failures.push({
          config: name,
          kind: "cross-config-stdout-divergence",
          detail: shortDiff("dev_fast_on", baseline.stdout, name, r.stdout),
        });
      }
    }
  }

  // Strict JS byte-for-byte identity between `release_speed_witness_strict` and `release_speed_no_witness`
  const withWitness = results.get("release_speed_witness_strict");
  const noWitness = results.get("release_speed_no_witness");
  let witnessJsIdentical = false;
  if (withWitness?.ok && noWitness?.ok) {
    witnessJsIdentical = withWitness.jsSha256 === noWitness.jsSha256;
    if (!witnessJsIdentical) {
      const aText = fs.readFileSync(withWitness.jsPath, "utf8");
      const bText = fs.readFileSync(noWitness.jsPath, "utf8");
      failures.push({
        config: "release_speed_witness_strict vs release_speed_no_witness",
        kind: "witness-js-divergence",
        detail: `SHA-256 mismatch (witness=${withWitness.jsSha256.slice(0, 12)} [${withWitness.jsBytes}B] vs no_witness=${noWitness.jsSha256.slice(0, 12)} [${noWitness.jsBytes}B]):\n${shortDiff("no_witness", bText, "witness_strict", aText)}`,
      });
    }
  }

  const ok = failures.length === 0;
  if (ok && !opts.keep) {
    fs.rmSync(fixtureDir, { recursive: true, force: true });
  }

  return {
    part: "ablate",
    fixture,
    ok,
    configsRun: configs.length,
    witnessJsIdentical,
    fastDevEngaged: fastDevCalls(baseline?.costProfile) >= 1,
    durationMs: Date.now() - started,
    failures,
  };
}

// ---------------------------------------------------------------------------
// Part B: Source-Level EMI & Perturbation Metamorphic Testing
// ---------------------------------------------------------------------------

async function runEmiFixture({ fixture, workDir, emiSrcDir, toolchain, opts }) {
  const started = Date.now();
  const origSrcPath = path.join(CORE_TESTS_DIR, `${fixture}.rs`);
  const origSrc = fs.readFileSync(origSrcPath, "utf8");
  const expectedPath = path.join(CORE_TESTS_DIR, `${fixture}.expected`);
  const expectAbort = fs.existsSync(path.join(CORE_TESTS_DIR, `${fixture}.expect_abort`));
  const expectedClass = expectAbort ? "aborted" : "ok";
  const expectedStdout = fs.existsSync(expectedPath)
    ? fs.readFileSync(expectedPath, "utf8")
    : null;

  const fixtureWorkDir = path.join(workDir, "emi", fixture);
  const variants = [{ name: "orig", srcPath: origSrcPath, sites: 0, remapRoot: null }];

  for (const t of EMI_TRANSFORMS) {
    const rng = makeRng(hashSeed(opts.seed, `emi:${fixture}:${t.name}`));
    const { src: mutated, sites } = t.fn(origSrc, rng);
    const mutatedPath = path.join(emiSrcDir, `${fixture}__${t.name}.rs`);
    fs.writeFileSync(mutatedPath, mutated, "utf8");
    variants.push({
      name: t.name,
      srcPath: mutatedPath,
      sites,
      remapRoot: emiSrcDir,
    });
  }

  const runs = [];
  const failures = [];
  let baseline = null;

  for (const variant of variants) {
    for (const profile of opts.profiles) {
      const label = `${variant.name}[${profile}]`;
      const outDir = path.join(fixtureWorkDir, `${variant.name}_${profile}`);
      const r = await compileAndRunFixture({
        toolchain,
        srcPath: variant.srcPath,
        outDir,
        esmShimPath: toolchain.esmShimPath,
        remapRoot: variant.remapRoot,
        jsExtraArgs: `js-profile=${profile}`,
        witnessMode: "strict",
        disablePasses: null,
        timeoutSecs: opts.timeoutSecs,
      });
      runs.push({ variant: variant.name, profile, sites: variant.sites, ...r });

      if (!r.ok) {
        failures.push({
          config: label,
          kind: "compile-error",
          detail: r.stderr.slice(-1200),
        });
        continue;
      }
      if (r.exitClass !== expectedClass) {
        failures.push({
          config: label,
          kind: "exit-class",
          detail: `expected=${expectedClass} actual=${r.exitClass} (code=${r.exitCode})\n${r.stderr.slice(0, 600)}`,
        });
        continue;
      }
      if (expectedStdout !== null && r.stdout !== expectedStdout) {
        failures.push({
          config: label,
          kind: "golden-mismatch",
          detail: shortDiff("expected", expectedStdout, label, r.stdout),
        });
        continue;
      }

      if (variant.name === "orig" && !baseline) {
        baseline = { label, exitClass: r.exitClass, stdout: r.stdout };
      } else if (baseline) {
        if (r.exitClass !== baseline.exitClass) {
          failures.push({
            config: label,
            kind: "emi-exit-divergence",
            detail: `${baseline.label}=${baseline.exitClass} vs ${label}=${r.exitClass}`,
          });
        } else if (r.stdout !== baseline.stdout) {
          failures.push({
            config: label,
            kind: "emi-stdout-divergence",
            detail: shortDiff(baseline.label, baseline.stdout, label, r.stdout),
          });
        }
      }
    }
  }

  const ok = failures.length === 0;
  if (ok && !opts.keep) {
    fs.rmSync(fixtureWorkDir, { recursive: true, force: true });
    for (const v of variants) {
      if (v.name !== "orig") fs.rmSync(v.srcPath, { force: true });
    }
  }

  return {
    part: "emi",
    fixture,
    ok,
    variantsRun: variants.length,
    cellsRun: runs.length,
    mutationSites: Object.fromEntries(
      variants.filter((v) => v.name !== "orig").map((v) => [v.name, v.sites]),
    ),
    durationMs: Date.now() - started,
    failures,
  };
}

// ---------------------------------------------------------------------------
// Part C: ThinLTO Partitioned vs Whole-Program Monomorphic Parity
// ---------------------------------------------------------------------------

// ThinLTO only activates under optimized profiles (`opts.is_optimized() == true` in
// `mires-link/src/link.rs::thin_lto_enabled`); `dev` always runs the baseline path.
const THIN_LTO_FIXTURE_PROFILES = ["release-speed", "release-size"];
const THIN_LTO_CGU = 4;

async function runThinLtoFixture({ fixture, workDir, toolchain, opts }) {
  const started = Date.now();
  const srcPath = path.join(CORE_TESTS_DIR, `${fixture}.rs`);
  const expectedPath = path.join(CORE_TESTS_DIR, `${fixture}.expected`);
  const expectAbort = fs.existsSync(path.join(CORE_TESTS_DIR, `${fixture}.expect_abort`));
  const expectedClass = expectAbort ? "aborted" : "ok";
  const expectedStdout = fs.existsSync(expectedPath)
    ? fs.readFileSync(expectedPath, "utf8")
    : null;

  const fixtureDir = path.join(workDir, "thin-lto", fixture);
  const failures = [];
  let pairsRun = 0;
  let thinLtoEngagedRuns = 0;
  let maxPartitionsObserved = 0;
  let maxStage2PartsObserved = 0;
  let coldWarmJsIdentical = false;

  const profileRuns = new Map();

  for (const profile of THIN_LTO_FIXTURE_PROFILES) {
    const wholeDir = path.join(fixtureDir, `${profile}_whole`);
    const thinDir = path.join(fixtureDir, `${profile}_thinlto`);

    const whole = await compileAndRunFixture({
      toolchain,
      srcPath,
      outDir: wholeDir,
      esmShimPath: toolchain.esmShimPath,
      jsExtraArgs: `js-profile=${profile} js-thin-lto=off`,
      witnessMode: "strict",
      thinLto: "off",
      cacheDir: null,
      costProfile: true,
      codegenUnits: THIN_LTO_CGU,
      timeoutSecs: opts.timeoutSecs,
    });
    const thin = await compileAndRunFixture({
      toolchain,
      srcPath,
      outDir: thinDir,
      esmShimPath: toolchain.esmShimPath,
      jsExtraArgs: `js-profile=${profile} js-thin-lto=on`,
      witnessMode: "strict",
      thinLto: "on",
      cacheDir: null,
      costProfile: true,
      codegenUnits: THIN_LTO_CGU,
      timeoutSecs: opts.timeoutSecs,
    });

    profileRuns.set(profile, { whole, thin });
    pairsRun++;

    for (const [label, r] of [
      [`whole[${profile}]`, whole],
      [`thin_lto[${profile}]`, thin],
    ]) {
      if (!r.ok) {
        failures.push({
          config: label,
          kind: "compile-error",
          detail: r.stderr.slice(-1200),
        });
        continue;
      }
      if (r.exitClass !== expectedClass) {
        failures.push({
          config: label,
          kind: "exit-class",
          detail: `expected=${expectedClass} actual=${r.exitClass} (code=${r.exitCode})\n${r.stderr.slice(0, 600)}`,
        });
      }
      if (expectedStdout !== null && r.stdout !== expectedStdout) {
        failures.push({
          config: label,
          kind: "golden-mismatch",
          detail: shortDiff("expected", expectedStdout, label, r.stdout),
        });
      }
    }

    if (whole.ok && thinLtoTotalCalls(whole.costProfile) !== 0) {
      failures.push({
        config: `whole[${profile}]`,
        kind: "thin-lto-not-disabled",
        detail: `expected phase.thin_lto.total.calls == 0 under MIRES_THIN_LTO=0, got ${thinLtoTotalCalls(whole.costProfile)}`,
      });
    }

    if (thin.ok) {
      const tCalls = thinLtoTotalCalls(thin.costProfile);
      const s1Calls = thinLtoStage1Calls(thin.costProfile);
      if (tCalls < 1 || s1Calls < 1) {
        failures.push({
          config: `thin_lto[${profile}]`,
          kind: "thin-lto-not-engaged",
          detail: `expected ThinLTO Stage 1 -> Stage 2 to run (phase.thin_lto.total.calls=${tCalls}, stage1.calls=${s1Calls})`,
        });
      } else {
        thinLtoEngagedRuns++;
      }
    }

    if (whole.ok && thin.ok) {
      if (whole.exitCode !== thin.exitCode || whole.exitClass !== thin.exitClass) {
        failures.push({
          config: `thin_lto[${profile}] vs whole[${profile}]`,
          kind: "thin-lto-exit-divergence",
          detail: `whole=(${whole.exitClass}, code=${whole.exitCode}) vs thin_lto=(${thin.exitClass}, code=${thin.exitCode})`,
        });
      } else if (whole.stdout !== thin.stdout) {
        failures.push({
          config: `thin_lto[${profile}] vs whole[${profile}]`,
          kind: "thin-lto-stdout-divergence",
          detail: shortDiff(`whole[${profile}]`, whole.stdout, `thin_lto[${profile}]`, thin.stdout),
        });
      }
    }
  }

  // Cold + warm disk-cached ThinLTO check on `release-speed` (with `MIRES_WITNESS_CHECK` unset
  // so `MIRES_WITNESS_STRICT` does not bypass partition cache writes): verifies real multi-partition
  // `.part` emission (>= 2 partitions) and bit-for-bit identical cold/warm/witness JS output.
  const sharedCacheDir = path.join(fixtureDir, "release-speed_cache");
  const cold = await compileAndRunFixture({
    toolchain,
    srcPath,
    outDir: path.join(fixtureDir, "release-speed_thinlto_cold"),
    esmShimPath: toolchain.esmShimPath,
    jsExtraArgs: "js-profile=release-speed js-thin-lto=on",
    witnessMode: "unset",
    thinLto: "on",
    cacheDir: sharedCacheDir,
    costProfile: true,
    codegenUnits: THIN_LTO_CGU,
    timeoutSecs: opts.timeoutSecs,
  });
  const warm = await compileAndRunFixture({
    toolchain,
    srcPath,
    outDir: path.join(fixtureDir, "release-speed_thinlto_warm"),
    esmShimPath: toolchain.esmShimPath,
    jsExtraArgs: "js-profile=release-speed js-thin-lto=on",
    witnessMode: "unset",
    thinLto: "on",
    cacheDir: sharedCacheDir,
    costProfile: true,
    codegenUnits: THIN_LTO_CGU,
    timeoutSecs: opts.timeoutSecs,
  });

  const speedRef = profileRuns.get("release-speed");
  for (const [label, r] of [
    ["thin_lto_cold[release-speed]", cold],
    ["thin_lto_warm[release-speed]", warm],
  ]) {
    if (!r.ok) {
      failures.push({
        config: label,
        kind: "compile-error",
        detail: r.stderr.slice(-1200),
      });
      continue;
    }
    if (thinLtoTotalCalls(r.costProfile) < 1) {
      failures.push({
        config: label,
        kind: "thin-lto-not-engaged",
        detail: `expected phase.thin_lto.total.calls >= 1, got ${thinLtoTotalCalls(r.costProfile)}`,
      });
    } else {
      thinLtoEngagedRuns++;
    }
    if (r.exitClass !== expectedClass) {
      failures.push({
        config: label,
        kind: "exit-class",
        detail: `expected=${expectedClass} actual=${r.exitClass} (code=${r.exitCode})`,
      });
    }
    if (expectedStdout !== null && r.stdout !== expectedStdout) {
      failures.push({
        config: label,
        kind: "golden-mismatch",
        detail: shortDiff("expected", expectedStdout, label, r.stdout),
      });
    }
  }

  if (cold.ok) {
    maxPartitionsObserved = Math.max(maxPartitionsObserved, cold.cachePartitions.total);
    maxStage2PartsObserved = Math.max(maxStage2PartsObserved, cold.cachePartitions.stage2Parts);
    if (cold.cachePartitions.total < 2) {
      failures.push({
        config: "thin_lto_cold[release-speed]",
        kind: "thin-lto-partition-count-too-low",
        detail: `expected >= 2 ThinLTO partition cache artifacts under -Ccodegen-units=${THIN_LTO_CGU}, found s1=${cold.cachePartitions.stage1Parts}, s2=${cold.cachePartitions.stage2Parts}`,
      });
    }
  }
  if (cold.ok && warm.ok) {
    coldWarmJsIdentical = cold.jsSha256 === warm.jsSha256;
    if (!coldWarmJsIdentical) {
      failures.push({
        config: "thin_lto_cold vs thin_lto_warm[release-speed]",
        kind: "thin-lto-cache-js-divergence",
        detail: `cold=${cold.jsSha256.slice(0, 12)} (${cold.jsBytes}B) vs warm=${warm.jsSha256.slice(0, 12)} (${warm.jsBytes}B)`,
      });
    }
  }
  if (cold.ok && speedRef?.thin?.ok && cold.jsSha256 !== speedRef.thin.jsSha256) {
    failures.push({
      config: "thin_lto_cold vs thin_lto_witness[release-speed]",
      kind: "thin-lto-witness-js-divergence",
      detail: `cold=${cold.jsSha256.slice(0, 12)} (${cold.jsBytes}B) vs witness=${speedRef.thin.jsSha256.slice(0, 12)} (${speedRef.thin.jsBytes}B)`,
    });
  }
  if (warm.ok && speedRef?.whole?.ok) {
    if (warm.exitCode !== speedRef.whole.exitCode || warm.stdout !== speedRef.whole.stdout) {
      failures.push({
        config: "thin_lto_warm[release-speed] vs whole[release-speed]",
        kind: "thin-lto-stdout-divergence",
        detail: shortDiff("whole", speedRef.whole.stdout, "thin_lto_warm", warm.stdout),
      });
    }
  }

  const ok = failures.length === 0;
  if (ok && !opts.keep) {
    fs.rmSync(fixtureDir, { recursive: true, force: true });
  }

  return {
    part: "thin-lto",
    fixture,
    ok,
    pairsRun,
    thinLtoEngagedRuns,
    partitions: maxPartitionsObserved,
    stage2Parts: maxStage2PartsObserved,
    coldWarmJsIdentical,
    durationMs: Date.now() - started,
    failures,
  };
}

const MULTICRATE_LEAF_RS = `#![no_std]
extern crate alloc;

use alloc::string::String;
use alloc::vec::Vec;
use core::num::NonZeroU32;

pub trait Compute {
    fn eval(&self, x: i32) -> i32;
    fn tag(&self) -> &'static str;
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct WordPair {
    pub lo: u32,
    pub hi: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Empty,
    Token(NonZeroU32),
    Span(i32, i32),
}

#[inline(always)]
pub fn mix_u32(a: u32, b: u32) -> u32 {
    a.wrapping_mul(2654435761u32) ^ b.rotate_left(7)
}

#[inline(never)]
pub fn classify(v: Verdict) -> i32 {
    match v {
        Verdict::Empty => -1,
        Verdict::Token(nz) => (nz.get() as i32).wrapping_mul(3),
        Verdict::Span(a, b) => a.wrapping_sub(b).wrapping_mul(5),
    }
}

#[inline(never)]
pub fn checksum_pairs(pairs: &[WordPair]) -> u32 {
    let mut acc = 0x811c9dc5u32;
    for p in pairs {
        for b in p.lo.to_le_bytes() {
            acc = (acc ^ (b as u32)).wrapping_mul(16777619u32);
        }
        for b in p.hi.to_le_bytes() {
            acc = (acc ^ (b as u32)).wrapping_mul(16777619u32);
        }
    }
    acc
}

pub struct Affine {
    pub slope: i32,
    pub bias: i32,
}

impl Compute for Affine {
    #[inline(never)]
    fn eval(&self, x: i32) -> i32 {
        x.wrapping_mul(self.slope).wrapping_add(self.bias)
    }

    fn tag(&self) -> &'static str {
        "affine"
    }
}

pub struct Quad {
    pub scale: i32,
}

impl Compute for Quad {
    #[inline(never)]
    fn eval(&self, x: i32) -> i32 {
        x.wrapping_mul(x).wrapping_mul(self.scale)
    }

    fn tag(&self) -> &'static str {
        "quad"
    }
}

#[inline(never)]
pub fn make_words(seed: u32, count: usize) -> Vec<String> {
    let mut out = Vec::with_capacity(count);
    let mut s = seed;
    for i in 0..count {
        s = mix_u32(s, i as u32);
        let mut word = String::new();
        word.push_str(if (s & 1) == 0 { "alpha-" } else { "omega-" });
        let ch = (b'a' + ((s >> 3) % 26) as u8) as char;
        word.push(ch);
        word.push((b'0' + ((s >> 8) % 10) as u8) as char);
        out.push(word);
    }
    out
}
`;

const MULTICRATE_MID_RS = `#![no_std]
extern crate alloc;

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;
use core::num::NonZeroU32;
use thinlto_leaf::{classify, mix_u32, Affine, Compute, Quad, Verdict, WordPair};

#[inline(never)]
pub fn build_ops(n: i32) -> Vec<Box<dyn Compute>> {
    let mut v: Vec<Box<dyn Compute>> = Vec::new();
    for i in 0..n {
        if i % 2 == 0 {
            v.push(Box::new(Affine { slope: i + 2, bias: i * 3 - 5 }));
        } else {
            v.push(Box::new(Quad { scale: i + 1 }));
        }
    }
    v
}

#[inline(never)]
pub fn eval_ops(ops: &[Box<dyn Compute>], xs: &[i32]) -> (i64, usize) {
    let mut total: i64 = 0;
    let mut tag_bytes: usize = 0;
    for (idx, op) in ops.iter().enumerate() {
        let x = xs[idx % xs.len()];
        total = total.wrapping_add(op.eval(x) as i64);
        tag_bytes = tag_bytes.wrapping_add(op.tag().len());
    }
    (total, tag_bytes)
}

#[inline(never)]
pub fn build_verdicts(count: u32) -> BTreeMap<u32, Verdict> {
    let mut map = BTreeMap::new();
    for i in 0..count {
        let v = match i % 3 {
            0 => Verdict::Empty,
            1 => Verdict::Token(NonZeroU32::new(i * 7 + 1).unwrap()),
            _ => Verdict::Span((i as i32) * 4, -((i as i32) + 2)),
        };
        map.insert(i, v);
    }
    map
}

#[inline(never)]
pub fn sum_verdicts(map: &BTreeMap<u32, Verdict>) -> i64 {
    let mut acc: i64 = 0;
    for (&k, &v) in map.iter() {
        acc = acc.wrapping_add((classify(v) as i64).wrapping_mul((k + 1) as i64));
    }
    acc
}

#[inline(never)]
pub fn fold_words(words: &[String], cut: usize) -> (usize, u32) {
    let mut total_len = 0usize;
    let mut hash = 0u32;
    for w in words {
        let sub = if cut < w.len() { &w[cut..] } else { w.as_str() };
        total_len += sub.len();
        for b in sub.as_bytes() {
            hash = mix_u32(hash, *b as u32);
        }
    }
    (total_len, hash)
}

pub fn fold_pairs<F: Fn(WordPair) -> u32>(pairs: &[WordPair], f: F) -> u32 {
    let mut acc = 0u32;
    for &p in pairs {
        acc = mix_u32(acc, f(p));
    }
    acc
}
`;

const MULTICRATE_APP_RS = `#![no_std]
#![no_main]
extern crate alloc;

mod prelude;

use alloc::vec;
use prelude::*;
use thinlto_leaf::{checksum_pairs, make_words, mix_u32, WordPair};
use thinlto_mid::{build_ops, build_verdicts, eval_ops, fold_pairs, fold_words, sum_verdicts};

#[no_mangle]
pub extern "C" fn rust_entry() {
    let ops = build_ops(8);
    let xs = [3i32, -5, 11, 0, 7];
    let (eval_sum, tag_len) = eval_ops(&ops, &xs);
    print_i64(eval_sum);
    print_usize(tag_len);

    let verdicts = build_verdicts(18);
    print_i64(sum_verdicts(&verdicts));

    let mut pairs = vec![
        WordPair { lo: 0x1122_3344, hi: 0x5566_7788 },
        WordPair { lo: 0x99aa_bbcc, hi: 0xddee_ff01 },
        WordPair { lo: 0x0102_0304, hi: 0xfedc_ba98 },
        WordPair { lo: 42, hi: 9001 },
    ];
    pairs.sort_by_key(|p| p.lo ^ p.hi);
    print_u32(checksum_pairs(&pairs));
    print_u32(fold_pairs(&pairs, |p| mix_u32(p.lo, p.hi)));

    let words = make_words(0xdead_beef, 12);
    let (sub_len, word_hash) = fold_words(&words, 3);
    print_usize(sub_len);
    print_u32(word_hash);
    if let Some(first) = words.first() {
        print_str(first.as_str());
    }
}
`;

async function runThinLtoMultiCrate({ workDir, toolchain, opts }) {
  const started = Date.now();
  const mcDir = path.join(workDir, "thin-lto", "__multicrate__");
  const srcDir = path.join(mcDir, "src");
  const depsDir = path.join(mcDir, "deps");
  fs.mkdirSync(srcDir, { recursive: true });
  fs.mkdirSync(depsDir, { recursive: true });

  fs.copyFileSync(path.join(CORE_TESTS_DIR, "prelude.rs"), path.join(srcDir, "prelude.rs"));
  const leafSrc = path.join(srcDir, "thinlto_leaf.rs");
  const midSrc = path.join(srcDir, "thinlto_mid.rs");
  const appSrc = path.join(srcDir, "thinlto_app.rs");
  fs.writeFileSync(leafSrc, MULTICRATE_LEAF_RS, "utf8");
  fs.writeFileSync(midSrc, MULTICRATE_MID_RS, "utf8");
  fs.writeFileSync(appSrc, MULTICRATE_APP_RS, "utf8");

  const leafRlib = path.join(depsDir, "libthinlto_leaf.rlib");
  const midRlib = path.join(depsDir, "libthinlto_mid.rlib");
  const failures = [];

  const leafBuild = await compileRustcArtifact({
    toolchain,
    srcPath: leafSrc,
    outPath: leafRlib,
    outDir: depsDir,
    crateType: "rlib",
    crateName: "thinlto_leaf",
    codegenUnits: THIN_LTO_CGU,
    remapRoot: srcDir,
    jsExtraArgs: "",
    witnessMode: "strict",
  });
  if (leafBuild.code !== 0 || !fs.existsSync(leafRlib)) {
    return {
      part: "thin-lto",
      fixture: "__multicrate__(3-crate+cgu4)",
      ok: false,
      pairsRun: 0,
      thinLtoEngagedRuns: 0,
      partitions: 0,
      coldWarmJsIdentical: false,
      durationMs: Date.now() - started,
      failures: [
        {
          config: "build-rlib:thinlto_leaf",
          kind: "compile-error",
          detail: leafBuild.stderr.slice(-1200),
        },
      ],
    };
  }

  const midBuild = await compileRustcArtifact({
    toolchain,
    srcPath: midSrc,
    outPath: midRlib,
    outDir: depsDir,
    crateType: "rlib",
    crateName: "thinlto_mid",
    codegenUnits: THIN_LTO_CGU,
    externs: [`thinlto_leaf=${leafRlib}`],
    searches: [depsDir],
    remapRoot: srcDir,
    jsExtraArgs: "",
    witnessMode: "strict",
  });
  if (midBuild.code !== 0 || !fs.existsSync(midRlib)) {
    return {
      part: "thin-lto",
      fixture: "__multicrate__(3-crate+cgu4)",
      ok: false,
      pairsRun: 0,
      thinLtoEngagedRuns: 0,
      partitions: 0,
      coldWarmJsIdentical: false,
      durationMs: Date.now() - started,
      failures: [
        {
          config: "build-rlib:thinlto_mid",
          kind: "compile-error",
          detail: midBuild.stderr.slice(-1200),
        },
      ],
    };
  }

  const profiles = ["release-speed", "release-size", "release-fast"];
  const externs = [`thinlto_leaf=${leafRlib}`, `thinlto_mid=${midRlib}`];
  const searches = [depsDir];

  let baseline = null;
  let pairsRun = 0;
  let thinLtoEngagedRuns = 0;
  let maxPartitionsObserved = 0;
  let maxStage2PartsObserved = 0;
  let coldWarmJsIdentical = true;

  for (const profile of profiles) {
    const whole = await compileAndRunFixture({
      toolchain,
      srcPath: appSrc,
      outDir: path.join(mcDir, `${profile}_whole`),
      esmShimPath: toolchain.esmShimPath,
      remapRoot: srcDir,
      jsExtraArgs: `js-profile=${profile} js-thin-lto=off`,
      witnessMode: "strict",
      thinLto: "off",
      cacheDir: null,
      costProfile: true,
      codegenUnits: THIN_LTO_CGU,
      externs,
      searches,
      crateName: "thinlto_app",
      timeoutSecs: opts.timeoutSecs,
    });
    const thin = await compileAndRunFixture({
      toolchain,
      srcPath: appSrc,
      outDir: path.join(mcDir, `${profile}_thinlto`),
      esmShimPath: toolchain.esmShimPath,
      remapRoot: srcDir,
      jsExtraArgs: `js-profile=${profile} js-thin-lto=on`,
      witnessMode: "strict",
      thinLto: "on",
      cacheDir: null,
      costProfile: true,
      codegenUnits: THIN_LTO_CGU,
      externs,
      searches,
      crateName: "thinlto_app",
      timeoutSecs: opts.timeoutSecs,
    });
    pairsRun++;

    for (const [label, r] of [
      [`whole[${profile}]`, whole],
      [`thin_lto[${profile}]`, thin],
    ]) {
      if (!r.ok) {
        failures.push({
          config: label,
          kind: "compile-error",
          detail: r.stderr.slice(-1200),
        });
        continue;
      }
      if (r.exitClass !== "ok" || r.exitCode !== 0) {
        failures.push({
          config: label,
          kind: "exit-class",
          detail: `expected ok (0), got ${r.exitClass} (${r.exitCode})\n${r.stderr.slice(0, 600)}`,
        });
        continue;
      }
      if (!baseline) {
        baseline = { label, stdout: r.stdout, exitCode: r.exitCode };
      } else if (r.stdout !== baseline.stdout || r.exitCode !== baseline.exitCode) {
        failures.push({
          config: label,
          kind: "thin-lto-multicrate-divergence",
          detail: shortDiff(baseline.label, baseline.stdout, label, r.stdout),
        });
      }
    }

    if (whole.ok && thinLtoTotalCalls(whole.costProfile) !== 0) {
      failures.push({
        config: `whole[${profile}]`,
        kind: "thin-lto-not-disabled",
        detail: `expected phase.thin_lto.total.calls == 0, got ${thinLtoTotalCalls(whole.costProfile)}`,
      });
    }
    if (thin.ok) {
      if (thinLtoTotalCalls(thin.costProfile) < 1 || thinLtoStage1Calls(thin.costProfile) < 1) {
        failures.push({
          config: `thin_lto[${profile}]`,
          kind: "thin-lto-not-engaged",
          detail: `expected ThinLTO Stage 1 -> Stage 2 to run`,
        });
      } else {
        thinLtoEngagedRuns++;
      }
    }

    // Verify disk-cached multi-crate + multi-CGU partition emission and cold/warm bit-identity
    if (profile === "release-speed" || profile === "release-fast") {
      const cacheDir = path.join(mcDir, `${profile}_cache`);
      const cold = await compileAndRunFixture({
        toolchain,
        srcPath: appSrc,
        outDir: path.join(mcDir, `${profile}_thinlto_cold`),
        esmShimPath: toolchain.esmShimPath,
        remapRoot: srcDir,
        jsExtraArgs: `js-profile=${profile} js-thin-lto=on`,
        witnessMode: "unset",
        thinLto: "on",
        cacheDir,
        costProfile: true,
        codegenUnits: THIN_LTO_CGU,
        externs,
        searches,
        crateName: "thinlto_app",
        timeoutSecs: opts.timeoutSecs,
      });
      const warm = await compileAndRunFixture({
        toolchain,
        srcPath: appSrc,
        outDir: path.join(mcDir, `${profile}_thinlto_warm`),
        esmShimPath: toolchain.esmShimPath,
        remapRoot: srcDir,
        jsExtraArgs: `js-profile=${profile} js-thin-lto=on`,
        witnessMode: "unset",
        thinLto: "on",
        cacheDir,
        costProfile: true,
        codegenUnits: THIN_LTO_CGU,
        externs,
        searches,
        crateName: "thinlto_app",
        timeoutSecs: opts.timeoutSecs,
      });
      for (const [label, r] of [
        [`thin_lto_cold[${profile}]`, cold],
        [`thin_lto_warm[${profile}]`, warm],
      ]) {
        if (!r.ok) {
          failures.push({
            config: label,
            kind: "compile-error",
            detail: r.stderr.slice(-1200),
          });
          continue;
        }
        if (thinLtoTotalCalls(r.costProfile) < 1) {
          failures.push({
            config: label,
            kind: "thin-lto-not-engaged",
            detail: `expected phase.thin_lto.total.calls >= 1`,
          });
        } else {
          thinLtoEngagedRuns++;
        }
        if (baseline && (r.stdout !== baseline.stdout || r.exitCode !== baseline.exitCode)) {
          failures.push({
            config: label,
            kind: "thin-lto-multicrate-divergence",
            detail: shortDiff(baseline.label, baseline.stdout, label, r.stdout),
          });
        }
      }
      if (cold.ok) {
        maxPartitionsObserved = Math.max(maxPartitionsObserved, cold.cachePartitions.total);
        maxStage2PartsObserved = Math.max(maxStage2PartsObserved, cold.cachePartitions.stage2Parts);
        if (cold.cachePartitions.total < 5) {
          failures.push({
            config: `thin_lto_cold[${profile}]`,
            kind: "thin-lto-partition-count-too-low",
            detail: `expected >= 5 partitions across 3 crates + core/alloc, found s1=${cold.cachePartitions.stage1Parts}, s2=${cold.cachePartitions.stage2Parts}`,
          });
        }
      }
      if (cold.ok && warm.ok) {
        if (cold.jsSha256 !== warm.jsSha256) {
          coldWarmJsIdentical = false;
          failures.push({
            config: `thin_lto_cold vs thin_lto_warm[${profile}]`,
            kind: "thin-lto-cache-js-divergence",
            detail: `cold=${cold.jsSha256.slice(0, 12)} vs warm=${warm.jsSha256.slice(0, 12)}`,
          });
        }
      }
      if (cold.ok && thin.ok && cold.jsSha256 !== thin.jsSha256) {
        failures.push({
          config: `thin_lto_cold vs thin_lto_witness[${profile}]`,
          kind: "thin-lto-witness-js-divergence",
          detail: `cold=${cold.jsSha256.slice(0, 12)} vs witness=${thin.jsSha256.slice(0, 12)}`,
        });
      }
    }
  }

  const ok = failures.length === 0;
  if (ok && !opts.keep) {
    fs.rmSync(mcDir, { recursive: true, force: true });
  }

  return {
    part: "thin-lto",
    fixture: "__multicrate__(3-crate+cgu4)",
    ok,
    pairsRun,
    thinLtoEngagedRuns,
    partitions: maxPartitionsObserved,
    stage2Parts: maxStage2PartsObserved,
    coldWarmJsIdentical,
    durationMs: Date.now() - started,
    failures,
  };
}

// ---------------------------------------------------------------------------
// Part D: Shipped-Config (`MIRES_WITNESS_CHECK=0` / unset) vs Witness Parity
// ---------------------------------------------------------------------------

// Matches shipped `cargo-mires` profile defaults (`dev` & `release-fast` use multi-CGU +
// persistent cache dir so `fast_dev` and ThinLTO partition caches genuinely engage;
// `release-size` & `release-speed` default to single-CGU + ThinLTO).
const SHIPPED_PROFILE_SPECS = [
  { profile: "dev", codegenUnits: 4, expectFastDev: true, expectThinLto: false },
  { profile: "release-fast", codegenUnits: 4, expectFastDev: false, expectThinLto: true },
  { profile: "release-size", codegenUnits: 1, expectFastDev: false, expectThinLto: true },
  { profile: "release-speed", codegenUnits: 1, expectFastDev: false, expectThinLto: true },
];

async function runShippedFixture({ fixture, fixtureIdx, workDir, toolchain, opts }) {
  const started = Date.now();
  const srcPath = path.join(CORE_TESTS_DIR, `${fixture}.rs`);
  const expectedPath = path.join(CORE_TESTS_DIR, `${fixture}.expected`);
  const expectAbort = fs.existsSync(path.join(CORE_TESTS_DIR, `${fixture}.expect_abort`));
  const expectedClass = expectAbort ? "aborted" : "ok";
  const expectedStdout = fs.existsSync(expectedPath)
    ? fs.readFileSync(expectedPath, "utf8")
    : null;

  const fixtureDir = path.join(workDir, "shipped", fixture);
  const failures = [];
  let fastDevEngaged = false;
  let fastDevDistinctJs = false;
  let releaseWitnessJsIdentical = true;
  let thinLtoAutoEngagedCount = 0;
  let baseline = null;

  // Alternate between unset and explicit `MIRES_WITNESS_CHECK=0` across fixtures so both
  // shipped no-witness spellings are verified continuously with zero extra compile cost.
  const shippedWitnessMode = fixtureIdx % 2 === 0 ? "unset" : "zero";

  for (const spec of SHIPPED_PROFILE_SPECS) {
    const shippedOutDir = path.join(fixtureDir, `${spec.profile}_shipped`);
    const witnessOutDir = path.join(fixtureDir, `${spec.profile}_witness`);
    const shippedCacheDir = path.join(shippedOutDir, "cache");

    const shipped = await compileAndRunFixture({
      toolchain,
      srcPath,
      outDir: shippedOutDir,
      esmShimPath: toolchain.esmShimPath,
      jsExtraArgs: `js-profile=${spec.profile}`,
      witnessMode: shippedWitnessMode,
      thinLto: null,
      cacheDir: shippedCacheDir,
      costProfile: true,
      codegenUnits: spec.codegenUnits,
      timeoutSecs: opts.timeoutSecs,
    });
    const witness = await compileAndRunFixture({
      toolchain,
      srcPath,
      outDir: witnessOutDir,
      esmShimPath: toolchain.esmShimPath,
      jsExtraArgs: `js-profile=${spec.profile}`,
      witnessMode: "strict",
      thinLto: null,
      cacheDir: null,
      costProfile: true,
      codegenUnits: spec.codegenUnits,
      timeoutSecs: opts.timeoutSecs,
    });

    for (const [label, r] of [
      [`shipped[${spec.profile}]`, shipped],
      [`witness[${spec.profile}]`, witness],
    ]) {
      if (!r.ok) {
        failures.push({
          config: label,
          kind: "compile-error",
          detail: r.stderr.slice(-1200),
        });
        continue;
      }
      if (r.exitClass !== expectedClass) {
        failures.push({
          config: label,
          kind: "exit-class",
          detail: `expected=${expectedClass} actual=${r.exitClass} (code=${r.exitCode})\n${r.stderr.slice(0, 600)}`,
        });
      }
      if (expectedStdout !== null && r.stdout !== expectedStdout) {
        failures.push({
          config: label,
          kind: "golden-mismatch",
          detail: shortDiff("expected", expectedStdout, label, r.stdout),
        });
      }
      if (!baseline) {
        baseline = { label, exitClass: r.exitClass, exitCode: r.exitCode, stdout: r.stdout };
      } else if (r.exitClass !== baseline.exitClass || r.exitCode !== baseline.exitCode) {
        failures.push({
          config: label,
          kind: "shipped-cross-profile-exit-divergence",
          detail: `${baseline.label}=(${baseline.exitClass}, code=${baseline.exitCode}) vs ${label}=(${r.exitClass}, code=${r.exitCode})`,
        });
      } else if (r.stdout !== baseline.stdout) {
        failures.push({
          config: label,
          kind: "shipped-cross-profile-stdout-divergence",
          detail: shortDiff(baseline.label, baseline.stdout, label, r.stdout),
        });
      }
    }

    if (shipped.ok && witness.ok) {
      if (shipped.exitCode !== witness.exitCode || shipped.exitClass !== witness.exitClass) {
        failures.push({
          config: `shipped[${spec.profile}] vs witness[${spec.profile}]`,
          kind: "shipped-vs-witness-exit-divergence",
          detail: `shipped=(${shipped.exitClass}, code=${shipped.exitCode}) vs witness=(${witness.exitClass}, code=${witness.exitCode})`,
        });
      } else if (shipped.stdout !== witness.stdout) {
        failures.push({
          config: `shipped[${spec.profile}] vs witness[${spec.profile}]`,
          kind: "shipped-vs-witness-stdout-divergence",
          detail: shortDiff(`witness[${spec.profile}]`, witness.stdout, `shipped[${spec.profile}]`, shipped.stdout),
        });
      }
    }

    if (spec.expectFastDev) {
      if (shipped.ok) {
        const fdCalls = fastDevCalls(shipped.costProfile);
        if (fdCalls < 1) {
          failures.push({
            config: `shipped[${spec.profile}]`,
            kind: "fast-dev-not-engaged",
            detail: `expected phase.lane.C.fast_dev.calls >= 1 under shipped dev (witness=${shippedWitnessMode}), got ${fdCalls}`,
          });
        } else {
          fastDevEngaged = true;
        }
      }
      if (witness.ok && fastDevCalls(witness.costProfile) !== 0) {
        failures.push({
          config: `witness[${spec.profile}]`,
          kind: "fast-dev-unexpected-under-witness",
          detail: `expected phase.lane.C.fast_dev.calls == 0 under MIRES_WITNESS_CHECK=1, got ${fastDevCalls(witness.costProfile)}`,
        });
      }
      if (shipped.ok && witness.ok && shipped.jsSha256 !== witness.jsSha256) {
        fastDevDistinctJs = true;
      }
    }

    if (spec.expectThinLto) {
      if (shipped.ok) {
        if (thinLtoTotalCalls(shipped.costProfile) < 1) {
          failures.push({
            config: `shipped[${spec.profile}]`,
            kind: "thin-lto-not-engaged",
            detail: `expected ThinLTO auto-engagement under shipped ${spec.profile}, got phase.thin_lto.total.calls=${thinLtoTotalCalls(shipped.costProfile)}`,
          });
        } else {
          thinLtoAutoEngagedCount++;
        }
      }
      if (shipped.ok && witness.ok && shipped.jsSha256 !== witness.jsSha256) {
        releaseWitnessJsIdentical = false;
        failures.push({
          config: `shipped[${spec.profile}] vs witness[${spec.profile}]`,
          kind: "shipped-release-witness-js-divergence",
          detail: `SHA-256 mismatch (shipped=${shipped.jsSha256.slice(0, 12)} [${shipped.jsBytes}B] vs witness=${witness.jsSha256.slice(0, 12)} [${witness.jsBytes}B])`,
        });
      }
    }
  }

  const ok = failures.length === 0;
  if (ok && !opts.keep) {
    fs.rmSync(fixtureDir, { recursive: true, force: true });
  }

  return {
    part: "shipped",
    fixture,
    ok,
    witnessMode: shippedWitnessMode,
    profilesRun: SHIPPED_PROFILE_SPECS.length,
    fastDevEngaged,
    fastDevDistinctJs,
    thinLtoAutoEngagedCount,
    releaseWitnessJsIdentical,
    durationMs: Date.now() - started,
    failures,
  };
}

// ---------------------------------------------------------------------------
// Pre-build & Main Driver
// ---------------------------------------------------------------------------

function readToolchainChannel() {
  const tomlPath = path.join(REPO_ROOT, "rust-toolchain.toml");
  if (!fs.existsSync(tomlPath)) return "nightly";
  const text = fs.readFileSync(tomlPath, "utf8");
  const m = text.match(/^\s*channel\s*=\s*"([^"]+)"/m);
  return m ? m[1] : "nightly";
}

function ensureCompilerAndSysroot(workDir, skipBuild, fixtures) {
  if (!skipBuild) {
    console.log("==> Building Mires compiler via scripts/build.sh --locked ...");
    const env = { ...process.env };
    delete env.CARGO_INCREMENTAL;
    const res = spawnSync("bash", [path.join(REPO_ROOT, "scripts", "build.sh"), "--locked"], {
      cwd: REPO_ROOT,
      env,
      stdio: "inherit",
    });
    if (res.status !== 0) {
      throw new Error(`scripts/build.sh failed with exit code ${res.status ?? 1}`);
    }
  }

  const cargoMires = path.join(REPO_ROOT, "target", "release", "cargo-mires");
  const miresLink = path.join(REPO_ROOT, "target", "release", "mires-link");
  const dylib = path.join(
    REPO_ROOT,
    "target",
    "release",
    process.platform === "darwin" ? "librustc_codegen_mires.dylib" : "librustc_codegen_mires.so",
  );
  for (const bin of [cargoMires, miresLink, dylib]) {
    if (!fs.existsSync(bin)) {
      throw new Error(`Missing compiler artifact: ${bin}. Run 'bash scripts/build.sh --locked' first.`);
    }
  }

  const producerSha256 = crypto.createHash("sha256").update(fs.readFileSync(dylib)).digest("hex");
  const channel = readToolchainChannel();
  const panicMode = process.env.MIRES_PANIC ?? "unwind";
  const panicFmt = process.env.MIRES_PANIC_FMT ?? "full";
  if (panicMode !== "unwind" && panicMode !== "abort") {
    throw new Error(`Invalid MIRES_PANIC='${panicMode}' (expected unwind or abort)`);
  }
  const target =
    panicMode === "unwind"
      ? path.join(REPO_ROOT, "targets", "mires32-unwind.json")
      : "wasm32-unknown-unknown";
  const panicFlag = panicMode === "unwind" ? "-Cpanic=unwind" : "-Cpanic=abort";
  const unstableArgs = panicMode === "unwind" ? ["-Zunstable-options"] : [];

  const env = { ...process.env };
  delete env.CARGO_INCREMENTAL;

  // Ensure keyed sysroot exists before parallel workers fan out.
  const sysRes = spawnSync(
    cargoMires,
    [
      "sysroot",
      "--profile",
      "dev",
      "--panic",
      panicMode,
      "--panic-fmt",
      panicFmt,
      "--mires-root",
      REPO_ROOT,
    ],
    { cwd: REPO_ROOT, env, encoding: "utf8" },
  );
  if (sysRes.status !== 0) {
    throw new Error(`cargo-mires sysroot failed:\n${sysRes.stderr}`);
  }
  const sysroot = sysRes.stdout.trim();
  if (!sysroot || !fs.existsSync(sysroot)) {
    throw new Error(`cargo-mires sysroot returned invalid path: '${sysroot}'`);
  }

  const esmShimPath = path.join(workDir, "shim.mjs");
  const shimRes = spawnSync(
    miresLink,
    [
      "--emit-runtime",
      "--module",
      "--full",
      "--source",
      path.join(REPO_ROOT, "runtime", "shim.js"),
      esmShimPath,
    ],
    { cwd: REPO_ROOT, env, encoding: "utf8" },
  );
  if (shimRes.status !== 0) {
    throw new Error(`mires-link --emit-runtime failed:\n${shimRes.stderr}`);
  }

  let miresExtern = null;
  const needMires = fixtures.some((f) => fixtureUsesMires(path.join(CORE_TESTS_DIR, `${f}.rs`)));
  if (needMires) {
    const macroRes = spawnSync("cargo", ["build", "-p", "mires-macro"], {
      cwd: REPO_ROOT,
      env,
      encoding: "utf8",
    });
    if (macroRes.status !== 0) {
      throw new Error(`cargo build -p mires-macro failed:\n${macroRes.stderr}`);
    }
    const procMacro = path.join(
      REPO_ROOT,
      "target",
      "debug",
      process.platform === "darwin" ? "libmires_macro.dylib" : "libmires_macro.so",
    );
    const procMacroDir = path.join(workDir, "proc-macro");
    fs.mkdirSync(procMacroDir, { recursive: true });
    const procMacroLink = path.join(procMacroDir, path.basename(procMacro));
    try {
      fs.rmSync(procMacroLink, { force: true });
      fs.symlinkSync(procMacro, procMacroLink);
    } catch {
      fs.copyFileSync(procMacro, procMacroLink);
    }
    const miresDir = path.join(workDir, "mires-rlib");
    fs.mkdirSync(miresDir, { recursive: true });
    const rlibPath = path.join(miresDir, "libmires.rlib");
    const rlibEnv = { ...env, JS_EXTRA_ARGS: "" };
    const rlibRes = spawnSync(
      COMPILE_CORE_SH,
      [
        path.join(REPO_ROOT, "mires", "src", "lib.rs"),
        rlibPath,
        "--crate-type",
        "rlib",
        "--crate-name",
        "mires",
        "--extern",
        `mires_macro=${procMacro}`,
      ],
      { cwd: REPO_ROOT, env: rlibEnv, encoding: "utf8" },
    );
    if (rlibRes.status !== 0 || !fs.existsSync(rlibPath)) {
      throw new Error(`building libmires.rlib failed:\n${rlibRes.stderr}`);
    }
    miresExtern = { rlibPath, procMacroDir };
  }

  return {
    cargoMires,
    miresLink,
    dylib,
    producerSha256,
    channel,
    sysroot,
    panicMode,
    panicFmt,
    panicFlag,
    target,
    unstableArgs,
    esmShimPath,
    miresExtern,
  };
}

async function runPool(items, jobs, workerFn) {
  const results = new Array(items.length);
  let next = 0;
  const worker = async () => {
    while (next < items.length) {
      const idx = next++;
      results[idx] = await workerFn(items[idx], idx);
    }
  };
  await Promise.all(
    Array.from({ length: Math.min(jobs, Math.max(1, items.length)) }, () => worker()),
  );
  return results;
}

function formatDuration(ms) {
  return `${(ms / 1000).toFixed(1)}s`;
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  const runAblate = opts.parts.includes("ablate");
  const runEmi = opts.parts.includes("emi");
  const runThinLto = opts.parts.includes("thin-lto");
  const runShipped = opts.parts.includes("shipped");

  let fixtures;
  if (opts.only) {
    fixtures = opts.only;
  } else if (opts.fast) {
    fixtures = [...CURATED_FIXTURES];
  } else {
    fixtures = [...CURATED_FIXTURES, ...EXTRA_FULL_FIXTURES];
  }

  for (const f of fixtures) {
    const p = path.join(CORE_TESTS_DIR, `${f}.rs`);
    if (!fs.existsSync(p)) {
      throw new Error(`Core-test fixture not found: ${p}`);
    }
  }

  const workDir = path.join(REPO_ROOT, "build", "metamorphic-emi");
  fs.rmSync(workDir, { recursive: true, force: true });
  fs.mkdirSync(workDir, { recursive: true });

  const toolchain = ensureCompilerAndSysroot(workDir, opts.skipBuild, fixtures);

  const emiSrcDir = path.join(workDir, "emi-src");
  if (runEmi) {
    fs.mkdirSync(emiSrcDir, { recursive: true });
    fs.copyFileSync(
      path.join(CORE_TESTS_DIR, "prelude.rs"),
      path.join(emiSrcDir, "prelude.rs"),
    );
  }

  console.log(
    `==> Mires Metamorphic Oracle (mode=${opts.mode}, tier=${opts.fast ? "fast" : "full"}, fixtures=${fixtures.length}, seed=${opts.seed}, jobs=${opts.jobs}, emi-profiles=${opts.profiles.join(",")})`,
  );

  const overallStart = Date.now();
  const ablateResults = [];
  const emiResults = [];
  const thinLtoResults = [];
  const shippedResults = [];
  const globalFailures = [];

  if (runAblate) {
    console.log(`\n==> Part A: Pass-Ablation & Mode-Equivalence (${fixtures.length} fixture(s))`);
    const res = await runPool(fixtures, opts.jobs, async (fixture) => {
      const r = await runAblationFixture({ fixture, workDir, toolchain, opts });
      const tag = r.ok ? "PASS" : "FAIL";
      const wjs = r.witnessJsIdentical ? "witness-js=IDENTICAL" : "witness-js=DIVERGED";
      const fd = r.fastDevEngaged ? "fast_dev=ON" : "fast_dev=OFF";
      console.log(
        `  [ablate]   ${tag}  ${fixture.padEnd(36)} (${r.configsRun} configs, ${wjs}, ${fd}, ${formatDuration(r.durationMs)})`,
      );
      return r;
    });
    ablateResults.push(...res);
  }

  if (runEmi) {
    console.log(
      `\n==> Part B: Source-Level EMI & Perturbations (${fixtures.length} fixture(s) × 5 variants × ${opts.profiles.length} profiles)`,
    );
    const res = await runPool(fixtures, opts.jobs, async (fixture) => {
      const r = await runEmiFixture({ fixture, workDir, emiSrcDir, toolchain, opts });
      const tag = r.ok ? "PASS" : "FAIL";
      const siteSummary = Object.entries(r.mutationSites)
        .map(([k, v]) => `${k.replace(/^emi_/, "")}=${v}`)
        .join(",");
      console.log(
        `  [emi]      ${tag}  ${fixture.padEnd(36)} (${r.cellsRun} cells, sites: ${siteSummary}, ${formatDuration(r.durationMs)})`,
      );
      return r;
    });
    emiResults.push(...res);
  }

  if (runThinLto) {
    console.log(
      `\n==> Part C: ThinLTO Partitioned vs Whole-Program Parity (${fixtures.length} fixture(s), -Ccodegen-units=${THIN_LTO_CGU}, profiles=${THIN_LTO_FIXTURE_PROFILES.join(",")}, plus multi-crate)`,
    );
    const res = await runPool(fixtures, opts.jobs, async (fixture) => {
      const r = await runThinLtoFixture({ fixture, workDir, toolchain, opts });
      const tag = r.ok ? "PASS" : "FAIL";
      const cw = r.coldWarmJsIdentical ? "cold/warm=IDENTICAL" : "cold/warm=DIVERGED";
      console.log(
        `  [thin-lto] ${tag}  ${fixture.padEnd(36)} (${r.pairsRun} pairs, parts=${r.partitions}, ${cw}, ${formatDuration(r.durationMs)})`,
      );
      return r;
    });
    thinLtoResults.push(...res);

    if (!opts.only) {
      const mc = await runThinLtoMultiCrate({ workDir, toolchain, opts });
      const tag = mc.ok ? "PASS" : "FAIL";
      const cw = mc.coldWarmJsIdentical ? "cold/warm=IDENTICAL" : "cold/warm=DIVERGED";
      console.log(
        `  [thin-lto] ${tag}  ${mc.fixture.padEnd(36)} (${mc.pairsRun} pairs, parts=${mc.partitions}, ${cw}, ${formatDuration(mc.durationMs)})`,
      );
      thinLtoResults.push(mc);
    }

    const totalEngaged = thinLtoResults.reduce((acc, r) => acc + r.thinLtoEngagedRuns, 0);
    const totalStage2Parts = thinLtoResults.reduce((acc, r) => acc + (r.stage2Parts ?? 0), 0);
    if (totalEngaged === 0) {
      globalFailures.push({
        part: "thin-lto",
        fixture: "__global__",
        failures: [
          {
            config: "thin-lto-engagement",
            kind: "thin-lto-never-engaged",
            detail: "ThinLTO did not engage on any fixture or multi-crate build",
          },
        ],
      });
    }
    if (totalStage2Parts === 0 && thinLtoResults.length > 0 && !opts.only) {
      globalFailures.push({
        part: "thin-lto",
        fixture: "__global__",
        failures: [
          {
            config: "thin-lto-stage2-cache",
            kind: "thin-lto-stage2-cache-never-populated",
            detail: "Expected at least one ThinLTO target to populate Stage 2 parts/*.part disk cache",
          },
        ],
      });
    }
  }

  if (runShipped) {
    console.log(
      `\n==> Part D: Shipped-Config (no-witness / fast_dev) vs Witness Parity (${fixtures.length} fixture(s) × ${SHIPPED_PROFILE_SPECS.length} profiles)`,
    );
    const res = await runPool(fixtures, opts.jobs, async (fixture, idx) => {
      const r = await runShippedFixture({ fixture, fixtureIdx: idx, workDir, toolchain, opts });
      const tag = r.ok ? "PASS" : "FAIL";
      const fd = r.fastDevEngaged
        ? r.fastDevDistinctJs
          ? "fast_dev=ENGAGED(distinct-js)"
          : "fast_dev=ENGAGED(same-js)"
        : "fast_dev=NOT-ENGAGED";
      const rjs = r.releaseWitnessJsIdentical ? "rel-js=IDENTICAL" : "rel-js=DIVERGED";
      console.log(
        `  [shipped]  ${tag}  ${fixture.padEnd(36)} (witness=${r.witnessMode}, ${fd}, ${rjs}, ${formatDuration(r.durationMs)})`,
      );
      return r;
    });
    shippedResults.push(...res);

    const fastDevEngagedCount = shippedResults.filter((r) => r.fastDevEngaged).length;
    const fastDevDistinctJsCount = shippedResults.filter((r) => r.fastDevDistinctJs).length;
    if (fastDevEngagedCount === 0 || fastDevDistinctJsCount === 0) {
      globalFailures.push({
        part: "shipped",
        fixture: "__global__",
        failures: [
          {
            config: "fast-dev-verification",
            kind: "fast-dev-not-verified",
            detail: `expected fast_dev to engage and emit distinct JS on at least one fixture (engaged=${fastDevEngagedCount}/${shippedResults.length}, distinct_js=${fastDevDistinctJsCount}/${shippedResults.length})`,
          },
        ],
      });
    }
  }

  const allResults = [...ablateResults, ...emiResults, ...thinLtoResults, ...shippedResults];
  const failedRuns = [...allResults.filter((r) => !r.ok), ...globalFailures];
  const allPassed = failedRuns.length === 0;
  const durationMs = Date.now() - overallStart;

  const thinLtoEngagedTotal = thinLtoResults.reduce((acc, r) => acc + r.thinLtoEngagedRuns, 0);
  const thinLtoMaxParts = thinLtoResults.reduce((acc, r) => Math.max(acc, r.partitions), 0);
  const shippedFastDevEngaged = shippedResults.filter((r) => r.fastDevEngaged).length;
  const shippedFastDevDistinctJs = shippedResults.filter((r) => r.fastDevDistinctJs).length;

  const receipt = {
    schemaVersion: 2,
    timestamp: new Date().toISOString(),
    mode: opts.mode,
    parts: opts.parts,
    fast: opts.fast,
    seed: opts.seed,
    profiles: opts.profiles,
    fixtures,
    allPassed,
    durationMs,
    ablate: {
      total: ablateResults.length,
      passed: ablateResults.filter((r) => r.ok).length,
      failed: ablateResults.filter((r) => !r.ok).length,
      results: ablateResults,
    },
    emi: {
      total: emiResults.length,
      passed: emiResults.filter((r) => r.ok).length,
      failed: emiResults.filter((r) => !r.ok).length,
      results: emiResults,
    },
    thinLto: {
      total: thinLtoResults.length,
      passed: thinLtoResults.filter((r) => r.ok).length,
      failed: thinLtoResults.filter((r) => !r.ok).length,
      thinLtoEngagedRuns: thinLtoEngagedTotal,
      maxPartitionsObserved: thinLtoMaxParts,
      results: thinLtoResults,
    },
    shipped: {
      total: shippedResults.length,
      passed: shippedResults.filter((r) => r.ok).length,
      failed: shippedResults.filter((r) => !r.ok).length,
      fastDevEngagedFixtures: shippedFastDevEngaged,
      fastDevDistinctJsFixtures: shippedFastDevDistinctJs,
      results: shippedResults,
    },
    globalFailures,
  };

  const receiptPath = path.join(workDir, "receipt.json");
  fs.writeFileSync(receiptPath, `${JSON.stringify(receipt, null, 2)}\n`, "utf8");

  console.log("\n========================================================================");
  if (ablateResults.length > 0) {
    console.log(
      `Pass-Ablation:  ${receipt.ablate.passed}/${receipt.ablate.total} fixtures passed`,
    );
  }
  if (emiResults.length > 0) {
    console.log(
      `Source EMI:     ${receipt.emi.passed}/${receipt.emi.total} fixtures passed`,
    );
  }
  if (thinLtoResults.length > 0) {
    console.log(
      `ThinLTO Parity: ${receipt.thinLto.passed}/${receipt.thinLto.total} targets passed (ThinLTO engaged=${thinLtoEngagedTotal} runs, max partitions=${thinLtoMaxParts})`,
    );
  }
  if (shippedResults.length > 0) {
    console.log(
      `Shipped Parity: ${receipt.shipped.passed}/${receipt.shipped.total} fixtures passed (fast_dev engaged=${shippedFastDevEngaged}/${receipt.shipped.total}, distinct_js=${shippedFastDevDistinctJs}/${receipt.shipped.total})`,
    );
  }
  console.log(
    `Overall:        ${allPassed ? "PASS (100%)" : `FAIL (${failedRuns.length} failure(s))`} (${formatDuration(durationMs)})`,
  );
  console.log(`Receipt:        ${path.relative(REPO_ROOT, receiptPath)}`);
  console.log("========================================================================");

  if (!allPassed) {
    console.error("\nFAILURES:");
    for (const r of failedRuns) {
      for (const f of r.failures) {
        console.error(`  - [${r.part}] ${r.fixture} :: ${f.config} (${f.kind})`);
        if (f.detail) {
          console.error(
            f.detail
              .split("\n")
              .map((l) => `      ${l}`)
              .join("\n"),
          );
        }
      }
    }
    process.exit(1);
  }
}

main().catch((err) => {
  console.error(`metamorphic-emi error: ${err instanceof Error ? err.message : String(err)}`);
  process.exit(1);
});
