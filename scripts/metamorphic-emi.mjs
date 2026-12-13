#!/usr/bin/env node
// Pass-Ablation & Source-Level EMI Metamorphic Oracle for Mires (Rust -> JS).
//
// Part A (`--mode ablate`):
//   Compiles and executes curated `examples/core-tests/` fixtures across:
//     1. `dev` (`js-fast-dev=on`) vs `dev` (`js-fast-dev=off`)
//     2. `release-speed` (`js-thin-lto=on`) vs `release-speed` (`js-thin-lto=off`)
//     3. `release-speed` (`MIRES_WITNESS_CHECK=1 MIRES_WITNESS_STRICT=1`) vs
//        `release-speed` (no witness flag) — asserts BOTH stdout/exit parity AND
//        byte-for-byte identical emitted JS!
//     4. `release-fast` vs `release-size` vs `release-speed`
//     5. Deterministic seeded random subsets of `MIRES_DISABLE_PASSES`
//        (`loop_opt`, `post_opt`, `sroa`, `hoist_consts`, `fn_opt`, `bstr_opt`)
//        plus `js-jir-flat-abi=off`.
//
// Part B (`--mode emi`):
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

const VALID_MODES = ["ablate", "emi", "both"];
const VALID_EMI_PROFILES = ["dev", "release-fast", "release-size", "release-speed"];

function parseArgs(argv) {
  let mode = "both";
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
      mode = argv[++i].trim();
    } else if (a.startsWith("--mode=")) {
      mode = a.slice("--mode=".length).trim();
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
  --mode <ablate|emi|both>   Run pass-ablation, EMI perturbations, or both (default: both)
  --fast                     Run curated fast fixture set (15 fixtures)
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

  if (!VALID_MODES.includes(mode)) {
    throw new Error(`Invalid --mode '${mode}'; expected one of: ${VALID_MODES.join(", ")}`);
  }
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

  return { mode, fast, seed, jobs, profiles, only, skipBuild, keep, verbose, timeoutSecs };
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

async function compileAndRunFixture({
  srcPath,
  outDir,
  esmShimPath,
  remapRoot,
  jsExtraArgs,
  witnessCheck,
  witnessStrict,
  disablePasses,
  timeoutSecs,
}) {
  fs.mkdirSync(outDir, { recursive: true });
  const progPath = path.join(outDir, "prog.mjs");
  const shimLink = path.join(outDir, "shim.mjs");
  const bundlePath = path.join(outDir, "bundle.mjs");

  const env = { ...process.env };
  delete env.CARGO_INCREMENTAL;
  env.MIRES_CACHE_DISABLE = "1";
  env.JS_EXTRA_ARGS = `${jsExtraArgs} js-shim-module=./shim.mjs`;
  if (remapRoot) env.MIRES_REMAP_ROOT = remapRoot;
  else delete env.MIRES_REMAP_ROOT;

  if (witnessCheck) env.MIRES_WITNESS_CHECK = "1";
  else delete env.MIRES_WITNESS_CHECK;

  if (witnessStrict) env.MIRES_WITNESS_STRICT = "1";
  else delete env.MIRES_WITNESS_STRICT;

  if (disablePasses) env.MIRES_DISABLE_PASSES = disablePasses;
  else delete env.MIRES_DISABLE_PASSES;

  const compileStarted = Date.now();
  const compRes = await execAsync(COMPILE_CORE_SH, [srcPath, progPath], { env });
  const compileMs = Date.now() - compileStarted;
  if (compRes.code !== 0 || !fs.existsSync(progPath)) {
    return {
      ok: false,
      stage: "compile",
      compileMs,
      runMs: 0,
      exitClass: "compile-error",
      stdout: "",
      stderr: `${compRes.stdout}\n${compRes.stderr}`.trim(),
      jsSha256: null,
      jsPath: progPath,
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
    jsSha256,
    jsBytes: jsBuf.length,
    jsPath: progPath,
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

// ---------------------------------------------------------------------------
// Part A: Pass-Ablation & Mode-Equivalence Oracle
// ---------------------------------------------------------------------------

function buildAblationConfigs(fixtureName, seed, fast) {
  const rng = makeRng(hashSeed(seed, `ablate:${fixtureName}`));
  const configs = [
    {
      name: "dev_fast_on",
      jsExtraArgs: "js-profile=dev",
      witnessCheck: false,
      witnessStrict: false,
      disablePasses: null,
    },
    {
      name: "dev_fast_off",
      jsExtraArgs: "js-profile=dev js-fast-dev=off",
      witnessCheck: false,
      witnessStrict: false,
      disablePasses: null,
    },
    {
      name: "release_speed_thinlto_on",
      jsExtraArgs: "js-profile=release-speed js-thin-lto=on",
      witnessCheck: false,
      witnessStrict: false,
      disablePasses: null,
    },
    {
      name: "release_speed_thinlto_off",
      jsExtraArgs: "js-profile=release-speed js-thin-lto=off",
      witnessCheck: false,
      witnessStrict: false,
      disablePasses: null,
    },
    {
      name: "release_speed_witness_strict",
      jsExtraArgs: "js-profile=release-speed",
      witnessCheck: true,
      witnessStrict: true,
      disablePasses: null,
    },
    {
      name: "release_speed_no_witness",
      jsExtraArgs: "js-profile=release-speed",
      witnessCheck: false,
      witnessStrict: false,
      disablePasses: null,
    },
    {
      name: "release_fast",
      jsExtraArgs: "js-profile=release-fast",
      witnessCheck: true,
      witnessStrict: true,
      disablePasses: null,
    },
    {
      name: "release_size",
      jsExtraArgs: "js-profile=release-size",
      witnessCheck: true,
      witnessStrict: true,
      disablePasses: null,
    },
    {
      name: "release_speed_flat_abi_off",
      jsExtraArgs: "js-profile=release-speed js-jir-flat-abi=off",
      witnessCheck: true,
      witnessStrict: true,
      disablePasses: null,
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
      witnessCheck: true,
      witnessStrict: true,
      disablePasses: csv,
    });
  }

  return configs;
}

async function runAblationFixture({ fixture, workDir, esmShimPath, opts }) {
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
    const r = await compileAndRunFixture({
      srcPath,
      outDir,
      esmShimPath,
      remapRoot: null,
      jsExtraArgs: cfg.jsExtraArgs,
      witnessCheck: cfg.witnessCheck,
      witnessStrict: cfg.witnessStrict,
      disablePasses: cfg.disablePasses,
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
    durationMs: Date.now() - started,
    failures,
  };
}

// ---------------------------------------------------------------------------
// Part B: Source-Level EMI & Perturbation Metamorphic Testing
// ---------------------------------------------------------------------------

async function runEmiFixture({ fixture, workDir, emiSrcDir, esmShimPath, opts }) {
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
        srcPath: variant.srcPath,
        outDir,
        esmShimPath,
        remapRoot: variant.remapRoot,
        jsExtraArgs: `js-profile=${profile}`,
        witnessCheck: true,
        witnessStrict: true,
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
// Pre-build & Main Driver
// ---------------------------------------------------------------------------

function ensureCompilerAndSysroot(workDir, skipBuild) {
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
      process.env.MIRES_PANIC ?? "unwind",
      "--panic-fmt",
      process.env.MIRES_PANIC_FMT ?? "full",
      "--mires-root",
      REPO_ROOT,
    ],
    { cwd: REPO_ROOT, env, encoding: "utf8" },
  );
  if (sysRes.status !== 0) {
    throw new Error(`cargo-mires sysroot failed:\n${sysRes.stderr}`);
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

  return { esmShimPath };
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

  const { esmShimPath } = ensureCompilerAndSysroot(workDir, opts.skipBuild);

  const emiSrcDir = path.join(workDir, "emi-src");
  fs.mkdirSync(emiSrcDir, { recursive: true });
  fs.copyFileSync(
    path.join(CORE_TESTS_DIR, "prelude.rs"),
    path.join(emiSrcDir, "prelude.rs"),
  );

  console.log(
    `==> Mires Pass-Ablation & Source-Level EMI Oracle (mode=${opts.mode}, tier=${opts.fast ? "fast" : "full"}, fixtures=${fixtures.length}, seed=${opts.seed}, jobs=${opts.jobs}, emi-profiles=${opts.profiles.join(",")})`,
  );

  const overallStart = Date.now();
  const ablateResults = [];
  const emiResults = [];

  if (opts.mode === "ablate" || opts.mode === "both") {
    console.log(`\n==> Part A: Pass-Ablation & Mode-Equivalence (${fixtures.length} fixture(s))`);
    const res = await runPool(fixtures, opts.jobs, async (fixture) => {
      const r = await runAblationFixture({ fixture, workDir, esmShimPath, opts });
      const tag = r.ok ? "PASS" : "FAIL";
      const wjs = r.witnessJsIdentical ? "witness-js=IDENTICAL" : "witness-js=DIVERGED";
      console.log(
        `  [ablate] ${tag}  ${fixture.padEnd(36)} (${r.configsRun} configs, ${wjs}, ${formatDuration(r.durationMs)})`,
      );
      return r;
    });
    ablateResults.push(...res);
  }

  if (opts.mode === "emi" || opts.mode === "both") {
    console.log(
      `\n==> Part B: Source-Level EMI & Perturbations (${fixtures.length} fixture(s) × 5 variants × ${opts.profiles.length} profiles)`,
    );
    const res = await runPool(fixtures, opts.jobs, async (fixture) => {
      const r = await runEmiFixture({ fixture, workDir, emiSrcDir, esmShimPath, opts });
      const tag = r.ok ? "PASS" : "FAIL";
      const siteSummary = Object.entries(r.mutationSites)
        .map(([k, v]) => `${k.replace(/^emi_/, "")}=${v}`)
        .join(",");
      console.log(
        `  [emi]    ${tag}  ${fixture.padEnd(36)} (${r.cellsRun} cells, sites: ${siteSummary}, ${formatDuration(r.durationMs)})`,
      );
      return r;
    });
    emiResults.push(...res);
  }

  const allResults = [...ablateResults, ...emiResults];
  const failedRuns = allResults.filter((r) => !r.ok);
  const allPassed = failedRuns.length === 0;
  const durationMs = Date.now() - overallStart;

  const receipt = {
    schemaVersion: 1,
    timestamp: new Date().toISOString(),
    mode: opts.mode,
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
  };

  const receiptPath = path.join(workDir, "receipt.json");
  fs.writeFileSync(receiptPath, `${JSON.stringify(receipt, null, 2)}\n`, "utf8");

  console.log("\n========================================================================");
  if (ablateResults.length > 0) {
    console.log(
      `Pass-Ablation: ${receipt.ablate.passed}/${receipt.ablate.total} fixtures passed`,
    );
  }
  if (emiResults.length > 0) {
    console.log(
      `Source EMI:    ${receipt.emi.passed}/${receipt.emi.total} fixtures passed`,
    );
  }
  console.log(
    `Overall:       ${allPassed ? "PASS (100%)" : `FAIL (${failedRuns.length} fixture failure(s))`} (${formatDuration(durationMs)})`,
  );
  console.log(`Receipt:       ${path.relative(REPO_ROOT, receiptPath)}`);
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
