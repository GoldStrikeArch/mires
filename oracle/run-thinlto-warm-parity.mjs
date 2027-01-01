#!/usr/bin/env node
// ThinLTO Warm-Daemon vs Clean-Build Byte-Parity Meta-Oracle & Multi-CGU Edit Fuzzer.
//
// Modes:
//   1. Scripted scenarios (default, and included with `--fuzz`):
//      Takes curated `oracle/standalone-diff/cases/` programs, builds each as a multi-CGU
//      ThinLTO crate against a warm persistent `mires-link --daemon` + disk cache, applies
//      targeted 1-line edits (closure constants, Drop impl add/remove, Weak observer crossing
//      `rcfree` <-> `rc_counted`, HashMap/String tier toggles).
//   2. Multi-CGU Edit Fuzzer (`--fuzz` or `--fuzz-only`):
//      Uses a deterministic PRNG (`Mulberry32`) to generate multi-module crates
//      (`src/lib.rs`, `src/mod_a.rs`, `src/mod_b.rs`, `src/mod_c.rs`, `src/mod_d.rs`) compiled
//      with 4 CGUs (`MIRES_CODEGEN_UNITS=4` + `MIRES_THIN_LTO=1`), and applies sequential
//      cross-CGU cache/invalidation-boundary mutations plus rollback/revert steps.
//
// After EVERY step (step 0 + edits 1..=steps), asserts under strict witness verification
// (`MIRES_WITNESS_CHECK=1 MIRES_WITNESS_STRICT=1`):
//   - Warm daemon `.mjs` output is BYTE-FOR-BYTE IDENTICAL to a completely clean build
//     (`MIRES_DAEMON_DISABLE=1 MIRES_CACHE_DISABLE=1 MIRES_NO_LEAF_FASTPATH=1`, fresh target dir)
//   - Warm & clean Node runtime output match native `rustc -O` output exactly.
//
// Usage:
//   node oracle/run-thinlto-warm-parity.mjs
//     [--profiles release-speed,release-fast]
//     [--fuzz | --fuzz-only]
//     [--seeds N] [--steps K] [--seed S]
//     [--json path] [--keep] [-h|--help]

import { execFile, spawn } from "node:child_process";
import {
  copyFileSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  statSync,
  utimesSync,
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

function printUsage() {
  console.log(
    [
      "Usage: node oracle/run-thinlto-warm-parity.mjs [options]",
      "",
      "Options:",
      "  --profiles <csv>  Profiles to test (default: release-speed,release-fast)",
      "  --fuzz            Also run randomized multi-CGU edit fuzzer after scripted scenarios",
      "  --fuzz-only       Run only the randomized multi-CGU edit fuzzer",
      "  --seeds <N>       Number of fuzz crate seeds (default: 4 when fuzzing)",
      "  --steps <K>       Sequential warm-edit steps per seed (default: 4)",
      "  --seed <S>        Starting seed integer (default: 1)",
      "  --json <path>     Write JSON summary report to <path>",
      "  --keep            Retain temporary build artifacts even on success",
      "  -h, --help        Show this help message",
    ].join("\n")
  );
}

function parseIntArg(flag, raw, minVal) {
  if (!/^-?\d+$/.test(String(raw).trim())) {
    console.error(`run-thinlto-warm-parity.mjs: ${flag} expects an integer, got: ${raw}`);
    process.exit(2);
  }
  const n = Number.parseInt(String(raw).trim(), 10);
  if (!Number.isSafeInteger(n) || n < minVal) {
    console.error(`run-thinlto-warm-parity.mjs: ${flag} must be >= ${minVal}, got: ${raw}`);
    process.exit(2);
  }
  return n;
}

let profiles = ["release-speed", "release-fast"];
let keep = false;
let runScripted = true;
let runFuzz = false;
let fuzzSeeds = 4;
let fuzzSteps = 4;
let fuzzSeedStart = 1;
let jsonReportPath = "";

const argv = process.argv.slice(2);
for (let i = 0; i < argv.length; i += 1) {
  const a = argv[i];
  if (a === "--profiles" && i + 1 < argv.length) {
    profiles = argv[++i]
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
  } else if (a.startsWith("--profiles=")) {
    profiles = a
      .slice("--profiles=".length)
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
  } else if (a === "--keep") {
    keep = true;
  } else if (a === "--fuzz") {
    runFuzz = true;
  } else if (a === "--fuzz-only") {
    runFuzz = true;
    runScripted = false;
  } else if (a === "--seeds" && i + 1 < argv.length) {
    fuzzSeeds = parseIntArg("--seeds", argv[++i], 1);
  } else if (a.startsWith("--seeds=")) {
    fuzzSeeds = parseIntArg("--seeds", a.slice("--seeds=".length), 1);
  } else if (a === "--steps" && i + 1 < argv.length) {
    fuzzSteps = parseIntArg("--steps", argv[++i], 0);
  } else if (a.startsWith("--steps=")) {
    fuzzSteps = parseIntArg("--steps", a.slice("--steps=".length), 0);
  } else if (a === "--seed" && i + 1 < argv.length) {
    fuzzSeedStart = parseIntArg("--seed", argv[++i], 0);
  } else if (a.startsWith("--seed=")) {
    fuzzSeedStart = parseIntArg("--seed", a.slice("--seed=".length), 0);
  } else if (a === "--json" && i + 1 < argv.length) {
    jsonReportPath = path.resolve(argv[++i]);
  } else if (a.startsWith("--json=")) {
    jsonReportPath = path.resolve(a.slice("--json=".length));
  } else if (a === "-h" || a === "--help") {
    printUsage();
    process.exit(0);
  } else {
    console.error(`run-thinlto-warm-parity.mjs: unknown arg: ${a}`);
    process.exit(2);
  }
}

if (profiles.length === 0) {
  console.error("run-thinlto-warm-parity.mjs: --profiles must not be empty");
  process.exit(2);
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
delete cleanBaseEnv.MIRES_EXPLAIN_REPR;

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

function describeByteDiff(warmBuf, cleanBuf) {
  const minLen = Math.min(warmBuf.length, cleanBuf.length);
  let diffOffset = minLen;
  for (let i = 0; i < minLen; i += 1) {
    if (warmBuf[i] !== cleanBuf[i]) {
      diffOffset = i;
      break;
    }
  }
  const prefix = warmBuf.subarray(0, diffOffset).toString("utf8");
  const lines = prefix.split("\n");
  const line = lines.length;
  const col = lines[lines.length - 1].length + 1;

  const ctxStart = Math.max(0, diffOffset - 80);
  const ctxEndWarm = Math.min(warmBuf.length, diffOffset + 120);
  const ctxEndClean = Math.min(cleanBuf.length, diffOffset + 120);
  return {
    diffOffset,
    line,
    col,
    warmLen: warmBuf.length,
    cleanLen: cleanBuf.length,
    warmSnippet: warmBuf.subarray(ctxStart, ctxEndWarm).toString("utf8"),
    cleanSnippet: cleanBuf.subarray(ctxStart, ctxEndClean).toString("utf8"),
  };
}

// ===========================================================================
// Part 1: Curated Scripted Scenarios (backward-compatible default suite)
// ===========================================================================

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

// ===========================================================================
// Part 2: Deterministic Multi-CGU Edit Fuzzer (Mulberry32)
// ===========================================================================

function createRng(seed) {
  // SplitMix32 avalanche on seed so adjacent seeds (1, 2, 3...) diverge immediately.
  let state = (seed >>> 0) ^ 0x9e3779b9;
  state = Math.imul(state ^ (state >>> 16), 0x85ebca6b) >>> 0;
  state = Math.imul(state ^ (state >>> 13), 0xc2b2ae35) >>> 0;
  state = (state ^ (state >>> 16)) >>> 0;
  if (state === 0) state = 0x6d2b79f5;

  return {
    nextU32() {
      state = (state + 0x6d2b79f5) >>> 0;
      let t = Math.imul(state ^ (state >>> 15), 1 | state);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return (t ^ (t >>> 14)) >>> 0;
    },
    int(lo, hiInclusive) {
      const span = (hiInclusive - lo + 1) >>> 0;
      return lo + (this.nextU32() % span);
    },
    bool(num = 1, den = 2) {
      return (this.nextU32() % den) < num;
    },
    pick(arr) {
      return arr[this.nextU32() % arr.length];
    },
    pickOther(arr, current) {
      const others = arr.filter((x) => x !== current);
      return others[this.nextU32() % others.length];
    },
    shuffle(arr) {
      const copy = arr.slice();
      for (let i = copy.length - 1; i > 0; i -= 1) {
        const j = this.nextU32() % (i + 1);
        const tmp = copy[i];
        copy[i] = copy[j];
        copy[j] = tmp;
      }
      return copy;
    },
  };
}

const RC_MODES = ["rcfree", "weak_downgrade", "strong_count", "weak_upgrade_drop"];
const RC_COUNTED_MODES = ["weak_downgrade", "strong_count", "weak_upgrade_drop"];
const RAW_PTR_MODES = ["safe_ref", "field_raw_ptr", "union_pod", "mem_replace_refcell"];
const BOX_SYM_MODES = ["fast_direct", "host_proxy", "non_enum_class"];
const VEC_MODES = ["plain", "capacity_obs", "as_mut_ptr"];
const STR_MODES = ["ascii_only", "unicode_push", "as_bytes_obs", "capacity_obs"];
const MAP_MODES = ["lookup_sum", "clone_mutate", "take_retain"];
const INLINE_ATTRS = ["never", "always"];

function cloneState(s) {
  return { ...s };
}

function statesEqual(a, b) {
  const keys = Object.keys(a);
  if (keys.length !== Object.keys(b).length) return false;
  for (const k of keys) {
    if (a[k] !== b[k]) return false;
  }
  return true;
}

function buildInitialFuzzState(rng) {
  return {
    baseSeed: rng.int(17, 9973),
    aIdOff: rng.int(1, 59),
    aWeightOff: rng.int(1, 59),
    aFlagsMask: rng.int(0x13, 0x7ef),
    rawHeadOff: rng.int(1, 47),
    rawTailOff: rng.int(1, 47),
    rawDelta: rng.int(3, 97),
    tagSalt: rng.int(5, 251),
    closureK1: rng.int(3, 89),
    closureK2: rng.int(7, 199),
    vecBias: rng.int(1, 63),
    strSuffix: rng.int(10, 99),
    mapStride: rng.int(3, 37),
    rcMode: rng.pick(RC_MODES),
    dropAlpha: rng.bool(),
    dropBeta: rng.bool(),
    rawPtrMode: rng.pick(RAW_PTR_MODES),
    boxSymMode: rng.pick(BOX_SYM_MODES),
    vecMode: rng.pick(VEC_MODES),
    strMode: rng.pick(STR_MODES),
    mapMode: rng.pick(MAP_MODES),
    extraTraitImpl: rng.bool(),
    inlineAttr: rng.pick(INLINE_ATTRS),
  };
}

function applyForwardMutation(category, cur, rng) {
  const next = cloneState(cur);
  if (category === "rc_tier") {
    // Always prioritize crossing the rcfree <-> rc_counted boundary.
    if (cur.rcMode === "rcfree") {
      next.rcMode = rng.pick(RC_COUNTED_MODES);
    } else if (rng.bool(3, 4)) {
      next.rcMode = "rcfree";
    } else {
      next.rcMode = rng.pickOther(RC_COUNTED_MODES, cur.rcMode);
    }
    return {
      state: next,
      label: `rc_${cur.rcMode}_to_${next.rcMode}`,
      mutation: `mod_c rcMode: ${cur.rcMode} -> ${next.rcMode}`,
    };
  }
  if (category === "cross_cgu_drop") {
    if (rng.bool()) {
      next.dropAlpha = !cur.dropAlpha;
      const verb = next.dropAlpha ? "add" : "rm";
      return {
        state: next,
        label: `drop_alpha_${verb}`,
        mutation: `mod_b impl Drop for mod_a::DropAlpha: ${cur.dropAlpha} -> ${next.dropAlpha}`,
      };
    }
    next.dropBeta = !cur.dropBeta;
    const verb = next.dropBeta ? "add" : "rm";
    return {
      state: next,
      label: `drop_beta_${verb}`,
      mutation: `mod_c impl Drop for mod_a::DropBeta: ${cur.dropBeta} -> ${next.dropBeta}`,
    };
  }
  if (category === "raw_ptr_boundary") {
    if (cur.rawPtrMode === "safe_ref") {
      next.rawPtrMode = rng.pick(["field_raw_ptr", "union_pod", "mem_replace_refcell"]);
    } else if (rng.bool(1, 2)) {
      next.rawPtrMode = "safe_ref";
    } else {
      next.rawPtrMode = rng.pickOther(RAW_PTR_MODES, cur.rawPtrMode);
    }
    return {
      state: next,
      label: `raw_${cur.rawPtrMode}_to_${next.rawPtrMode}`,
      mutation: `mod_a+mod_c rawPtrMode: ${cur.rawPtrMode} -> ${next.rawPtrMode}`,
    };
  }
  if (category === "box_sym_export") {
    next.boxSymMode = rng.pickOther(BOX_SYM_MODES, cur.boxSymMode);
    return {
      state: next,
      label: `boxsym_${cur.boxSymMode}_to_${next.boxSymMode}`,
      mutation: `lib LocalRuntimeSpecialization/BoxSymMode: ${cur.boxSymMode} -> ${next.boxSymMode}`,
    };
  }
  if (category === "collection_str_tier") {
    const sub = rng.int(0, 2);
    if (sub === 0) {
      next.vecMode = rng.pickOther(VEC_MODES, cur.vecMode);
      return {
        state: next,
        label: `vec_${cur.vecMode}_to_${next.vecMode}`,
        mutation: `mod_d vecMode: ${cur.vecMode} -> ${next.vecMode}`,
      };
    }
    if (sub === 1) {
      next.strMode = rng.pickOther(STR_MODES, cur.strMode);
      return {
        state: next,
        label: `str_${cur.strMode}_to_${next.strMode}`,
        mutation: `mod_d strMode: ${cur.strMode} -> ${next.strMode}`,
      };
    }
    next.mapMode = rng.pickOther(MAP_MODES, cur.mapMode);
    return {
      state: next,
      label: `map_${cur.mapMode}_to_${next.mapMode}`,
      mutation: `mod_d mapMode: ${cur.mapMode} -> ${next.mapMode}`,
    };
  }
  // category === "closure_generic_inline"
  const sub = rng.int(0, 2);
  if (sub === 0) {
    let k1 = rng.int(3, 89);
    if (k1 === cur.closureK1) k1 = (k1 % 83) + 5;
    next.closureK1 = k1;
    next.closureK2 = ((cur.closureK2 + rng.int(7, 53)) % 191) + 7;
    return {
      state: next,
      label: `closure_const_${next.closureK1}`,
      mutation: `mod_b closure constants: (${cur.closureK1},${cur.closureK2}) -> (${next.closureK1},${next.closureK2})`,
    };
  }
  if (sub === 1) {
    next.extraTraitImpl = !cur.extraTraitImpl;
    const verb = next.extraTraitImpl ? "add" : "rm";
    return {
      state: next,
      label: `trait_u16_${verb}`,
      mutation: `mod_b impl Tag<u16>: ${cur.extraTraitImpl} -> ${next.extraTraitImpl}`,
    };
  }
  next.inlineAttr = cur.inlineAttr === "never" ? "always" : "never";
  return {
    state: next,
    label: `inline_${cur.inlineAttr}_to_${next.inlineAttr}`,
    mutation: `mod_b inline attr: ${cur.inlineAttr} -> ${next.inlineAttr}`,
  };
}

function applyRollbackMutation(snapshots, cur, rng, preferPartial) {
  // Partial module rollback: restore a single module's fields to step 0 while keeping other edits.
  if (preferPartial && snapshots.length >= 3) {
    const base = snapshots[0];
    const moduleSlices = [
      { name: "mod_c_rc", fields: ["rcMode", "dropBeta"] },
      { name: "mod_b", fields: ["dropAlpha", "closureK1", "closureK2", "extraTraitImpl", "inlineAttr"] },
      { name: "mod_d", fields: ["vecMode", "strMode", "mapMode"] },
      { name: "lib_boxsym", fields: ["boxSymMode"] },
      { name: "mod_ac_raw", fields: ["rawPtrMode"] },
    ];
    const changedSlices = moduleSlices.filter((sl) =>
      sl.fields.some((f) => cur[f] !== base[f])
    );
    if (changedSlices.length >= 2) {
      const chosen = rng.pick(changedSlices);
      const next = cloneState(cur);
      for (const f of chosen.fields) next[f] = base[f];
      if (!statesEqual(next, cur)) {
        return {
          state: next,
          label: `revert_${chosen.name}_to_s0`,
          mutation: `rollback ${chosen.name} snapshot -> step 0`,
        };
      }
    }
  }

  // Full rollback to an earlier snapshot strictly older than the immediate predecessor.
  const maxTarget = Math.max(0, snapshots.length - 2);
  const candidates = [];
  for (let idx = 0; idx <= maxTarget; idx += 1) {
    if (!statesEqual(snapshots[idx], cur)) candidates.push(idx);
  }
  const targetIdx =
    candidates.length === 0
      ? 0
      : candidates.includes(0) && rng.bool(2, 3)
        ? 0
        : rng.pick(candidates);
  return {
    state: cloneState(snapshots[targetIdx]),
    label: `revert_full_to_s${targetIdx}`,
    mutation: `full rollback -> step ${targetIdx} snapshot`,
  };
}

function buildFuzzSeedPlan(seed, numSteps) {
  const rng = createRng(seed);
  const initState = buildInitialFuzzState(rng);
  const snapshots = [cloneState(initState)];
  const plan = [
    {
      stepIndex: 0,
      label: "s0_init",
      mutation: "initial multi-CGU state",
      state: cloneState(initState),
    },
  ];

  const allCategories = [
    "rc_tier",
    "cross_cgu_drop",
    "raw_ptr_boundary",
    "box_sym_export",
    "collection_str_tier",
    "closure_generic_inline",
  ];
  let queue = rng.shuffle(allCategories);
  let lastCategory = "";
  const midRollbackStep = numSteps >= 5 ? Math.floor(numSteps / 2) + 1 : -1;

  for (let step = 1; step <= numSteps; step += 1) {
    const cur = snapshots[snapshots.length - 1];
    const isFinalRollback = numSteps >= 2 && step === numSteps;
    const isMidRollback = step === midRollbackStep;

    let res;
    if (isFinalRollback || isMidRollback) {
      const preferPartial = isFinalRollback && (seed % 2 === 0);
      res = applyRollbackMutation(snapshots, cur, rng, preferPartial);
      lastCategory = "rollback";
    } else {
      if (queue.length === 0) {
        queue = rng.shuffle(allCategories);
        if (queue[0] === lastCategory && queue.length > 1) {
          const first = queue.shift();
          queue.push(first);
        }
      }
      const cat = queue.shift();
      lastCategory = cat;
      res = applyForwardMutation(cat, cur, rng);
    }

    // Guarantee no-op steps never occur.
    if (statesEqual(res.state, cur)) {
      res = applyForwardMutation("closure_generic_inline", cur, rng);
    }

    snapshots.push(cloneState(res.state));
    plan.push({
      stepIndex: step,
      label: `s${step}_${res.label}`,
      mutation: res.mutation,
      state: cloneState(res.state),
    });
  }

  return plan;
}

function renderModA(s) {
  const needsCellRefCell = s.rawPtrMode === "mem_replace_refcell";
  const cellImport = needsCellRefCell
    ? "use std::cell::{Cell, RefCell};"
    : "use std::cell::Cell;";

  let rawBody;
  if (s.rawPtrMode === "safe_ref") {
    rawBody = `    crate::mod_c::touch_pair_ref(&mut pair, delta)`;
  } else if (s.rawPtrMode === "field_raw_ptr") {
    rawBody = `    let h = std::ptr::addr_of!(pair.head);
    let t = std::ptr::addr_of_mut!(pair.tail);
    let m = crate::mod_c::touch_raw_field(h, t, delta);
    m ^ pair.head ^ pair.tail ^ pair.extra`;
  } else if (s.rawPtrMode === "union_pod") {
    rawBody = `    crate::mod_c::touch_union_pod(&mut pair, delta)`;
  } else {
    rawBody = `    let cell = RefCell::new(pair);
    let cnt = Cell::new(black_box(base.wrapping_add(9)));
    let r = crate::mod_c::touch_refcell_replace(&cell, &cnt, delta);
    let final_p = cell.into_inner();
    r ^ cnt.get() ^ final_p.head ^ final_p.tail ^ final_p.extra`;
  }

  return `${cellImport}
use std::hint::black_box;
use std::rc::Rc;

thread_local! {
    static DROP_CNT: Cell<u32> = const { Cell::new(0) };
    static DROP_ACC: Cell<u32> = const { Cell::new(0) };
}

#[inline(never)]
pub(crate) fn reset_drops() {
    DROP_CNT.with(|c| c.set(0));
    DROP_ACC.with(|c| c.set(0));
}

#[inline(never)]
pub(crate) fn record_drop(tag: u32, val: u32) {
    DROP_CNT.with(|c| c.set(c.get().wrapping_add(1)));
    DROP_ACC.with(|c| c.set(c.get().wrapping_mul(31).wrapping_add(tag ^ val)));
}

#[inline(never)]
pub(crate) fn read_drops() -> (u32, u32) {
    (DROP_CNT.with(|c| c.get()), DROP_ACC.with(|c| c.get()))
}

pub(crate) struct Payload {
    pub(crate) id: u32,
    pub(crate) weight: u32,
    pub(crate) flags: u32,
}

pub(crate) struct DropAlpha {
    pub(crate) tag: u32,
    pub(crate) score: u32,
}

pub(crate) struct DropBeta {
    pub(crate) tag: u32,
    pub(crate) level: u32,
}

#[repr(C)]
pub(crate) struct RawPair {
    pub(crate) head: u32,
    pub(crate) tail: u32,
    pub(crate) extra: u32,
}

#[inline(never)]
pub(crate) fn make_rc_bundle(base: u32) -> (Rc<Payload>, Rc<Payload>, Rc<Payload>) {
    let p1 = Rc::new(Payload {
        id: black_box(base.wrapping_add(${s.aIdOff})),
        weight: black_box(base.wrapping_mul(3).wrapping_add(${s.aWeightOff})),
        flags: black_box(base ^ ${s.aFlagsMask}),
    });
    let p2 = Rc::clone(&p1);
    let p3 = Rc::new(Payload {
        id: black_box(base.wrapping_add(19)),
        weight: black_box(base.wrapping_add(41)),
        flags: black_box(base.wrapping_mul(2) ^ 0x5a),
    });
    (p1, p2, p3)
}

#[inline(never)]
pub(crate) fn exercise_drops(base: u32) -> u32 {
    let mut acc = 0u32;
    {
        let a1 = Box::new(DropAlpha {
            tag: black_box(base.wrapping_add(1)),
            score: black_box(base.wrapping_mul(5)),
        });
        let a2 = DropAlpha {
            tag: black_box(base.wrapping_add(2)),
            score: black_box(base.wrapping_mul(7)),
        };
        acc = acc.wrapping_add(a1.tag ^ a1.score ^ a2.tag ^ a2.score);
    }
    {
        let b1 = Rc::new(DropBeta {
            tag: black_box(base.wrapping_add(3)),
            level: black_box(base.wrapping_mul(11)),
        });
        let b2 = Rc::clone(&b1);
        let bv = vec![
            DropBeta {
                tag: black_box(base.wrapping_add(4)),
                level: black_box(base.wrapping_mul(13)),
            },
            DropBeta {
                tag: black_box(base.wrapping_add(5)),
                level: black_box(base.wrapping_mul(17)),
            },
        ];
        acc = acc.wrapping_add(b1.tag ^ b2.level ^ bv[0].tag ^ bv[1].level);
    }
    acc
}

#[inline(never)]
pub(crate) fn run_raw_and_cell(base: u32) -> u32 {
    #[allow(unused_mut)]
    let mut pair = RawPair {
        head: black_box(base.wrapping_add(${s.rawHeadOff})),
        tail: black_box(base.wrapping_mul(7).wrapping_add(${s.rawTailOff})),
        extra: black_box(base ^ 0x3c5a),
    };
    let delta = black_box(${s.rawDelta}u32);
${rawBody}
}
`;
}

function renderModB(s) {
  const inlineAttr = s.inlineAttr === "always" ? "#[inline(always)]" : "#[inline(never)]";
  const u16TraitImpl = s.extraTraitImpl
    ? `
impl Tag<u16> for Tagger {
    #[inline(never)]
    fn tag_mix(&self, x: u16) -> u32 {
        self.salt.wrapping_mul(29).wrapping_add(u32::from(x).wrapping_mul(3))
    }
}
`
    : "";
  const u16Call = s.extraTraitImpl
    ? `    acc = acc.wrapping_add(mix_tagged::<u16>(&tagger, black_box((base & 0xffff) as u16)));\n`
    : "";
  const dropAlphaImpl = s.dropAlpha
    ? `
impl Drop for crate::mod_a::DropAlpha {
    fn drop(&mut self) {
        crate::mod_a::record_drop(self.tag, self.score);
    }
}
`
    : "";

  return `use std::hint::black_box;

pub(crate) trait Tag<T> {
    fn tag_mix(&self, x: T) -> u32;
}

pub(crate) struct Tagger {
    pub(crate) salt: u32,
}

impl Tag<u8> for Tagger {
    #[inline(never)]
    fn tag_mix(&self, x: u8) -> u32 {
        self.salt.wrapping_mul(17).wrapping_add(u32::from(x))
    }
}
${u16TraitImpl}
${inlineAttr}
pub(crate) fn mix_tagged<T>(tagger: &Tagger, val: T) -> u32
where
    Tagger: Tag<T>,
{
    tagger.tag_mix(val)
}

${inlineAttr}
pub(crate) fn apply_closure<F>(init: u32, count: u32, mut f: F) -> u32
where
    F: FnMut(u32) -> u32,
{
    let mut acc = init;
    for i in 0..count {
        acc = acc.wrapping_add(f(i));
    }
    acc
}

#[inline(never)]
pub(crate) fn tag_salt() -> u32 {
    black_box(${s.tagSalt}u32)
}

#[inline(never)]
pub(crate) fn run_closures_and_generics(base: u32) -> u32 {
    let tagger = Tagger {
        salt: black_box(base ^ tag_salt()),
    };
    #[allow(unused_mut)]
    let mut acc = mix_tagged::<u8>(&tagger, black_box((base & 0xff) as u8));
${u16Call}    let k1: u32 = ${s.closureK1};
    let k2: u32 = ${s.closureK2};
    let mut local_bias = base.wrapping_add(3);
    let c1 = apply_closure(base, 5, |idx| {
        local_bias = local_bias.wrapping_add(k1);
        idx.wrapping_mul(k1).wrapping_add(local_bias ^ k2)
    });

    let boxed: Box<dyn Fn(u32) -> u32> = Box::new(move |x: u32| {
        x.wrapping_mul(k2).wrapping_add(k1 ^ base)
    });
    let c2 = boxed(black_box(c1 & 0xff)) ^ boxed(black_box(acc & 0xff));
    acc ^ c1 ^ c2
}
${dropAlphaImpl}`;
}

function renderModC(s) {
  const imports = ["use std::rc::Rc;"];
  if (s.rawPtrMode === "mem_replace_refcell") {
    imports.push("use std::cell::{Cell, RefCell};");
    imports.push("use std::hint::black_box;");
  }
  if (s.rawPtrMode === "field_raw_ptr") {
    imports.push("use crate::mod_a::Payload;");
  } else {
    imports.push("use crate::mod_a::{Payload, RawPair};");
  }

  let rcBody;
  if (s.rcMode === "rcfree") {
    rcBody = `    a.id.wrapping_mul(11)
        .wrapping_add(b.weight.wrapping_mul(7))
        .wrapping_add(c.flags ^ c.id)`;
  } else if (s.rcMode === "weak_downgrade") {
    rcBody = `    let w = Rc::downgrade(&a);
    let up = w.upgrade().map_or(0u32, |r| r.id ^ r.weight);
    up.wrapping_add(b.weight.wrapping_mul(7))
        .wrapping_add(c.flags ^ c.id)`;
  } else if (s.rcMode === "strong_count") {
    rcBody = `    let sc = (Rc::strong_count(&a) as u32)
        .wrapping_mul(17)
        .wrapping_add(Rc::strong_count(&c) as u32);
    sc ^ a.id
        .wrapping_mul(11)
        .wrapping_add(b.weight)
        .wrapping_add(c.flags)`;
  } else {
    rcBody = `    let w = Rc::downgrade(&a);
    let pre: u32 = if w.upgrade().is_some() { 1 } else { 0 };
    let saved = a.id.wrapping_add(b.weight);
    drop(a);
    let mid: u32 = if w.upgrade().is_some() { 2 } else { 0 };
    drop(b);
    let post: u32 = if w.upgrade().is_some() { 4 } else { 0 };
    saved
        .wrapping_add((pre | mid | post).wrapping_mul(29))
        .wrapping_add(c.flags)`;
  }

  let rawFn;
  if (s.rawPtrMode === "safe_ref") {
    rawFn = `#[inline(never)]
pub(crate) fn touch_pair_ref(p: &mut RawPair, delta: u32) -> u32 {
    p.tail = p.tail.wrapping_add(delta);
    p.head ^ p.tail ^ p.extra
}`;
  } else if (s.rawPtrMode === "field_raw_ptr") {
    rawFn = `#[inline(never)]
pub(crate) fn touch_raw_field(head_ptr: *const u32, tail_ptr: *mut u32, delta: u32) -> u32 {
    // SAFETY: caller passes pointers to disjoint initialized fields of a live RawPair.
    unsafe {
        let h = *head_ptr;
        let t = *tail_ptr;
        *tail_ptr = t.wrapping_add(delta);
        h ^ (*tail_ptr)
    }
}`;
  } else if (s.rawPtrMode === "union_pod") {
    rawFn = `#[repr(C)]
union WordBytes {
    word: u32,
    bytes: [u8; 4],
}

#[inline(never)]
pub(crate) fn touch_union_pod(p: &mut RawPair, delta: u32) -> u32 {
    let mut u = WordBytes {
        word: (p.head ^ delta).to_le(),
    };
    let b = unsafe { u.bytes };
    u = WordBytes {
        bytes: [b[3], b[2], b[1], b[0]],
    };
    let swapped = u32::from_le(unsafe { u.word });
    p.tail = p.tail.wrapping_add(swapped);
    p.head ^ p.tail ^ p.extra
}`;
  } else {
    rawFn = `#[inline(never)]
pub(crate) fn touch_refcell_replace(
    cell: &RefCell<RawPair>,
    counter: &Cell<u32>,
    delta: u32,
) -> u32 {
    let next = RawPair {
        head: black_box(counter.get().wrapping_add(delta)),
        tail: black_box(delta.wrapping_mul(9)),
        extra: black_box(counter.get() ^ 0x77),
    };
    let prev = std::mem::replace(&mut *cell.borrow_mut(), next);
    counter.set(counter.get().wrapping_add(prev.head ^ prev.tail));
    prev.head.wrapping_add(prev.tail).wrapping_add(prev.extra)
}`;
  }

  const dropBetaImpl = s.dropBeta
    ? `
impl Drop for crate::mod_a::DropBeta {
    fn drop(&mut self) {
        crate::mod_a::record_drop(self.tag.wrapping_add(100), self.level);
    }
}
`
    : "";

  return `${imports.join("\n")}

#[inline(never)]
pub(crate) fn observe_rc(a: Rc<Payload>, b: Rc<Payload>, c: Rc<Payload>) -> u32 {
${rcBody}
}

${rawFn}
${dropBetaImpl}`;
}

function renderModD(s) {
  let vecBody;
  if (s.vecMode === "plain") {
    vecBody = `    let mut sum = popped;
    for &x in &v {
        sum = sum.wrapping_add(x);
    }
    sum ^ (v.len() as u32)`;
  } else if (s.vecMode === "capacity_obs") {
    vecBody = `    let cap_ok: u32 = if v.capacity() >= v.len() { 1 } else { 0 };
    let mut sum = popped.wrapping_add(cap_ok.wrapping_mul(13));
    for &x in &v {
        sum = sum.wrapping_add(x);
    }
    sum ^ (v.len() as u32)`;
  } else {
    vecBody = `    let len = v.len();
    let ptr = v.as_mut_ptr();
    for idx in 0..len {
        // SAFETY: idx is strictly less than v.len(), within the live allocation.
        unsafe {
            let elem = ptr.add(idx);
            *elem = (*elem).wrapping_add((idx as u32).wrapping_mul(3));
        }
    }
    let mut sum = popped;
    for &x in &v {
        sum = sum.wrapping_add(x);
    }
    sum ^ (len as u32)`;
  }

  let strBody;
  if (s.strMode === "ascii_only") {
    strBody = `    s.push_str(black_box("-beta-${s.strSuffix}"));
    let has: u32 = if s.contains("beta") { 1 } else { 0 };
    (s.len() as u32, s.chars().count() as u32, has.wrapping_add(base & 7))`;
  } else if (s.strMode === "unicode_push") {
    strBody = `    s.push_str(black_box(":ö:п:🚀:${s.strSuffix}"));
    let has: u32 = if s.contains("ö") { 1 } else { 0 };
    (s.len() as u32, s.chars().count() as u32, has.wrapping_add(base & 7))`;
  } else if (s.strMode === "as_bytes_obs") {
    strBody = `    s.push_str(black_box(":ö:п:${s.strSuffix}"));
    let mut h = 2166136261u32;
    for &b in s.as_bytes() {
        h ^= u32::from(b);
        h = h.wrapping_mul(16777619u32);
    }
    (s.len() as u32, h, (s.as_bytes().len() as u32).wrapping_add(base & 7))`;
  } else {
    strBody = `    s.push_str(black_box(":ö-cap-${s.strSuffix}"));
    let cap_ok: u32 = if s.capacity() >= s.len() { 1 } else { 0 };
    (s.len() as u32, s.chars().count() as u32, cap_ok.wrapping_add(base & 7))`;
  }

  let mapBody;
  if (s.mapMode === "lookup_sum") {
    mapBody = `    let mut acc = (m.len() as u32).wrapping_mul(19);
    for i in 0u32..8 {
        let probe = CustomKey { kind: (i & 1).wrapping_add(1), slot: i };
        if let Some(&v) = m.get(&probe) {
            acc = acc.wrapping_mul(31).wrapping_add(v ^ i);
        }
    }
    acc`;
  } else if (s.mapMode === "clone_mutate") {
    mapBody = `    let key2 = CustomKey { kind: 1, slot: 2 };
    let key2_dup = key2.clone();
    m.entry(key2_dup)
        .and_modify(|v| *v = v.wrapping_add(77))
        .or_insert(5);
    let key_new = CustomKey { kind: 2, slot: 7 };
    m.entry(key_new.clone()).or_insert(base ^ 0x42);
    let removed = m.remove(&CustomKey { kind: 2, slot: 1 }).unwrap_or(0);
    let mut acc = removed ^ (m.len() as u32).wrapping_mul(19);
    for i in 0u32..8 {
        let probe = CustomKey { kind: (i & 1).wrapping_add(1), slot: i };
        if let Some(&v) = m.get(&probe) {
            acc = acc.wrapping_mul(31).wrapping_add(v ^ i);
        }
    }
    acc`;
  } else {
    mapBody = `    m.retain(|k, v| ((k.slot ^ *v) & 1) == 1);
    let kept_len = m.len() as u32;
    let moved = std::mem::take(&mut m);
    let after_len = m.len() as u32;
    let mut acc = kept_len.wrapping_mul(23).wrapping_add(after_len);
    for i in 0u32..8 {
        let probe = CustomKey { kind: (i & 1).wrapping_add(1), slot: i };
        if let Some(&v) = moved.get(&probe) {
            acc = acc.wrapping_mul(31).wrapping_add(v ^ i);
        }
    }
    acc`;
  }

  return `use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hash, Hasher};
use std::hint::black_box;

#[derive(Default)]
struct DetHasher(u64);

impl Hasher for DetHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0 ^ 0xcbf29ce484222325u64;
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x100000001b3u64);
        }
        self.0 = h;
    }
}

struct CustomKey {
    kind: u32,
    slot: u32,
}

impl Clone for CustomKey {
    #[inline(never)]
    fn clone(&self) -> Self {
        Self {
            kind: self.kind,
            slot: self.slot,
        }
    }
}

impl PartialEq for CustomKey {
    #[inline(never)]
    fn eq(&self, other: &Self) -> bool {
        self.kind == other.kind && self.slot == other.slot
    }
}

impl Eq for CustomKey {}

impl Hash for CustomKey {
    #[inline(never)]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.kind.hash(state);
        self.slot.hash(state);
    }
}

#[inline(never)]
pub(crate) fn run_vec(base: u32) -> u32 {
    let mut v: Vec<u32> = Vec::new();
    for i in 0u32..6 {
        v.push(black_box(base.wrapping_mul(i.wrapping_add(1)).wrapping_add(${s.vecBias})));
    }
    let popped = v.pop().unwrap_or(0);
${vecBody}
}

#[inline(never)]
pub(crate) fn run_str(base: u32) -> (u32, u32, u32) {
    let mut s = String::from(black_box("alpha"));
${strBody}
}

#[inline(never)]
pub(crate) fn run_map(base: u32) -> u32 {
    let mut m: HashMap<CustomKey, u32, BuildHasherDefault<DetHasher>> = HashMap::default();
    for i in 0u32..6 {
        let k = CustomKey {
            kind: black_box((i & 1).wrapping_add(1)),
            slot: black_box(i),
        };
        m.insert(k, black_box(base.wrapping_add(i.wrapping_mul(${s.mapStride}))));
    }
${mapBody}
}
`;
}

function renderShowFn(s) {
  return `use std::hint::black_box;

pub fn show() {
    mod_a::reset_drops();
    let base = black_box(${s.baseSeed}u32);
    let (p1, p2, p3) = mod_a::make_rc_bundle(base);
    let r_rc = mod_c::observe_rc(p1, p2, p3);
    let r_drop_work = mod_a::exercise_drops(base);
    let (drop_cnt, drop_acc) = mod_a::read_drops();
    let r_raw = mod_a::run_raw_and_cell(base);
    let r_b = mod_b::run_closures_and_generics(base);
    let r_vec = mod_d::run_vec(base);
    let (s_len, s_m, s_f) = mod_d::run_str(base);
    let r_map = mod_d::run_map(base);
    println!(
        "rc={r_rc} dw={r_drop_work} dc={drop_cnt} da={drop_acc} raw={r_raw} b={r_b} vec={r_vec} str={s_len}:{s_m}:{s_f} map={r_map}"
    );
}`;
}

function renderLibRs(s) {
  let extraExport = "";
  if (s.boxSymMode === "host_proxy") {
    extraExport = `
#[mires::js_export(name = "aux_host_probe")]
pub fn aux_host_probe(v: mires::JsValue) -> u32 {
    let _ = v;
    mod_b::tag_salt()
}
`;
  } else if (s.boxSymMode === "non_enum_class") {
    extraExport = `
#[mires::js_export]
pub struct AuxExportBox {
    local: u32,
}

#[mires::js_export]
impl AuxExportBox {
    pub fn new(start: u32) -> Self {
        Self { local: start }
    }

    pub fn value(&self) -> u32 {
        self.local.wrapping_add(mod_b::tag_salt())
    }
}
`;
  }

  return `pub mod mod_a;
pub mod mod_b;
pub mod mod_c;
pub mod mod_d;

${renderShowFn(s)}

#[mires::js_export(name = "run_case")]
pub fn run_case() {
    show();
}
${extraExport}`;
}

function renderNativeMainRs(s) {
  return `mod mod_a;
mod mod_b;
mod mod_c;
mod mod_d;

${renderShowFn(s)}

fn main() {
    show();
}
`;
}

function renderFuzzFiles(s) {
  return {
    "src/lib.rs": renderLibRs(s),
    "src/mod_a.rs": renderModA(s),
    "src/mod_b.rs": renderModB(s),
    "src/mod_c.rs": renderModC(s),
    "src/mod_d.rs": renderModD(s),
  };
}

// ===========================================================================
// Part 3: Build, Execute & Crate Sync Helpers
// ===========================================================================

async function runNativeSingle(code, dir) {
  mkdirSync(dir, { recursive: true });
  writeFileSync(path.join(dir, "native.rs"), `${code}\nfn main() { show(); }\n`);
  const bin = path.join(dir, process.platform === "win32" ? "native.exe" : "native");
  const build = await execAsync("rustc", ["--edition=2021", "-O", "-Awarnings", "-o", bin, "native.rs"], dir);
  if (!build.ok) throw new Error(`native rustc failed:\n${build.stderr}`);
  const run = await execAsync(bin, [], dir);
  if (!run.ok) throw new Error(`native run failed:\n${run.stderr}`);
  return run.stdout;
}

async function runNativeMulti(state, files, dir) {
  mkdirSync(dir, { recursive: true });
  writeFileSync(path.join(dir, "main.rs"), renderNativeMainRs(state));
  for (const modName of ["mod_a.rs", "mod_b.rs", "mod_c.rs", "mod_d.rs"]) {
    writeFileSync(path.join(dir, modName), files[`src/${modName}`]);
  }
  const bin = path.join(dir, process.platform === "win32" ? "native.exe" : "native");
  const build = await execAsync("rustc", ["--edition=2021", "-O", "-Awarnings", "-o", bin, "main.rs"], dir);
  if (!build.ok) throw new Error(`native multi-module rustc failed:\n${build.stderr}`);
  const run = await execAsync(bin, [], dir);
  if (!run.ok) throw new Error(`native multi-module run failed:\n${run.stderr}`);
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

function writeCargoManifest(crateDir, pkgName) {
  mkdirSync(path.join(crateDir, "src"), { recursive: true });
  writeFileSync(
    path.join(crateDir, "Cargo.toml"),
    `[package]
name = ${JSON.stringify(pkgName)}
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
}

function writeCrate(crateDir, code) {
  writeCargoManifest(crateDir, "thinlto_case");
  writeFileSync(
    path.join(crateDir, "src", "lib.rs"),
    `${code}\n#[mires::js_export(name = "run_case")]\npub fn run_case() { show(); }\n`
  );
}

// Sync only changed source files for incremental warm edits so untouched modules/CGUs
// keep their timestamps, while edited files advance mtime so Cargo never misses a rapid edit.
function syncMultiModuleCrate(crateDir, pkgName, files, prevFiles, isInitial) {
  const changed = [];
  if (isInitial) {
    writeCargoManifest(crateDir, pkgName);
  }
  for (const [relPath, content] of Object.entries(files)) {
    if (!isInitial && prevFiles && prevFiles[relPath] === content) {
      continue;
    }
    const absPath = path.join(crateDir, relPath);
    const prevMtimeMs = !isInitial && existsSync(absPath) ? statSync(absPath).mtimeMs : 0;
    writeFileSync(absPath, content);
    if (prevMtimeMs > 0) {
      const curMtimeMs = statSync(absPath).mtimeMs;
      if (curMtimeMs <= prevMtimeMs) {
        const bumped = new Date(prevMtimeMs + 1000);
        utimesSync(absPath, bumped, bumped);
      }
    }
    changed.push(relPath);
  }
  return changed;
}

async function waitForSocket(sockPath, timeoutMs = 10000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (existsSync(sockPath)) return;
    await new Promise((r) => setTimeout(r, 50));
  }
  throw new Error(`mires-link daemon socket did not appear at ${sockPath}`);
}

// ===========================================================================
// Part 4: Execution Engine
// ===========================================================================

const tmpRoot = mkdtempSync(path.join(os.tmpdir(), "mires-thinlto-parity-"));
const daemonSock = path.join(os.tmpdir(), `mires-thinlto-parity-${process.pid}.sock`);
rmSync(daemonSock, { force: true });

const daemonEnv = {
  ...cleanBaseEnv,
  MIRES_WITNESS_CHECK: "1",
  MIRES_WITNESS_STRICT: "1",
};
const daemonProc = spawn(
  miresLink,
  ["--daemon", "--socket", daemonSock, "--idle-timeout", "600"],
  { stdio: ["ignore", "ignore", "pipe"], env: daemonEnv }
);
let daemonStderrTail = "";
if (daemonProc.stderr) {
  daemonProc.stderr.on("data", (chunk) => {
    daemonStderrTail = (daemonStderrTail + chunk.toString("utf8")).slice(-8192);
  });
}

const commonBuildArgsFor = (profile) => [
  "build",
  "--profile",
  profile,
  "--no-dev-esm",
  "--no-dts",
  "--no-source-map",
  "--mires-root",
  repoRoot,
];

// Force multi-CGU + ThinLTO + strict witness checks on BOTH warm and clean builds so
// partitioned ThinLTO caching (EvictedFn, BoxSymPrescan, Stage-2 repr plans, fn_cache,
// post_o_cache) is genuinely exercised on release-speed and release-fast alike.
const thinLtoEnv = {
  MIRES_THIN_LTO: "1",
  MIRES_CODEGEN_UNITS: "4",
  RUSTFLAGS: "-Ccodegen-units=4",
  CARGO_BUILD_JOBS: "2",
  MIRES_WITNESS_CHECK: "1",
  MIRES_WITNESS_STRICT: "1",
};

let failures = 0;
let checks = 0;
let scriptedChecks = 0;
let scriptedFailed = 0;
let fuzzChecks = 0;
let fuzzFailed = 0;
const results = [];
const nativeCache = new Map();
const startMs = Date.now();

function recordFailure(entry, kind, message, extra = {}) {
  failures += 1;
  if (entry.kind === "scripted") scriptedFailed += 1;
  else fuzzFailed += 1;
  entry.ok = false;
  entry.failure = { kind, message, ...extra };
  results.push(entry);
}

function recordPass(entry, warmLen, cleanLen, output) {
  entry.ok = true;
  entry.warmBytes = warmLen;
  entry.cleanBytes = cleanLen;
  entry.output = output;
  entry.failure = null;
  results.push(entry);
}

try {
  await waitForSocket(daemonSock);
  const scenarios = runScripted ? buildScenarios() : [];
  const fuzzPlans = [];
  if (runFuzz) {
    for (let idx = 0; idx < fuzzSeeds; idx += 1) {
      const seed = fuzzSeedStart + idx;
      fuzzPlans.push({ seed, steps: buildFuzzSeedPlan(seed, fuzzSteps) });
    }
  }

  for (const profile of profiles) {
    const warmCacheDir = path.join(tmpRoot, `warm-cache-${profile}`);
    mkdirSync(warmCacheDir, { recursive: true });
    const commonArgs = commonBuildArgsFor(profile);

    // -----------------------------------------------------------------------
    // A. Scripted scenarios
    // -----------------------------------------------------------------------
    if (runScripted) {
      console.log(`\n==> ThinLTO warm-daemon vs clean-build parity [${profile}]`);
      for (const sc of scenarios) {
        const warmCrate = path.join(tmpRoot, profile, sc.name, "warm-crate");
        const warmTarget = path.join(tmpRoot, profile, sc.name, "warm-target");
        let scenarioFailed = false;

        for (let stepIdx = 0; stepIdx < sc.steps.length; stepIdx += 1) {
          const step = sc.steps[stepIdx];
          const warmOut = path.join(tmpRoot, profile, sc.name, `warm-out-${step.label}`);
          checks += 1;
          scriptedChecks += 1;
          const stepLabel = `${profile}/${sc.name}/${step.label}`;
          const reproCmd = `node oracle/run-thinlto-warm-parity.mjs --profiles ${profile} --keep`;
          const entry = {
            kind: "scripted",
            profile,
            scenario: sc.name,
            seed: null,
            stepIndex: stepIdx,
            stepLabel: step.label,
            mutation: step.label,
            changedFiles: ["src/lib.rs"],
            ok: false,
            warmBytes: null,
            cleanBytes: null,
            output: null,
            failure: null,
          };

          writeCrate(warmCrate, step.code);
          rmSync(warmOut, { recursive: true, force: true });

          const cleanCrate = path.join(tmpRoot, profile, sc.name, `clean-${step.label}-crate`);
          const cleanTarget = path.join(tmpRoot, profile, sc.name, `clean-${step.label}-target`);
          const cleanOut = path.join(tmpRoot, profile, sc.name, `clean-${step.label}-out`);
          writeCrate(cleanCrate, step.code);

          const nativeKey = `scripted:${sc.name}:${step.label}`;
          const nativeDir = path.join(tmpRoot, "native", sc.name, step.label);
          const nativePromise = nativeCache.has(nativeKey)
            ? Promise.resolve({ ok: true, stdout: nativeCache.get(nativeKey) })
            : runNativeSingle(step.code, nativeDir)
                .then((stdout) => {
                  nativeCache.set(nativeKey, stdout);
                  return { ok: true, stdout };
                })
                .catch((err) => ({ ok: false, error: err.message }));

          const [nativeRes, warmBuild, cleanBuild] = await Promise.all([
            nativePromise,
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

          if (!nativeRes.ok) {
            scenarioFailed = true;
            recordFailure(entry, "native_failed", nativeRes.error, { repro: reproCmd });
            console.error(`  FAIL [${stepLabel}]: ${nativeRes.error}\n    repro: ${reproCmd}`);
            continue;
          }
          if (!warmBuild.ok) {
            scenarioFailed = true;
            const msg = warmBuild.stderr.slice(-800);
            recordFailure(entry, "warm_build_failed", msg, { repro: reproCmd });
            console.error(`  FAIL [${stepLabel}]: warm build failed:\n${msg}\n    repro: ${reproCmd}`);
            continue;
          }
          if (!cleanBuild.ok) {
            scenarioFailed = true;
            const msg = cleanBuild.stderr.slice(-800);
            recordFailure(entry, "clean_build_failed", msg, { repro: reproCmd });
            console.error(`  FAIL [${stepLabel}]: clean build failed:\n${msg}\n    repro: ${reproCmd}`);
            continue;
          }

          const warmMjs = path.join(warmOut, "thinlto_case.mjs");
          const cleanMjs = path.join(cleanOut, "thinlto_case.mjs");
          const warmBytes = readFileSync(warmMjs);
          const cleanBytes = readFileSync(cleanMjs);
          let warmOutText;
          let cleanOutText;
          try {
            [warmOutText, cleanOutText] = await Promise.all([
              runModule(warmMjs, warmOut),
              runModule(cleanMjs, cleanOut),
            ]);
          } catch (err) {
            scenarioFailed = true;
            recordFailure(entry, "node_run_failed", err.message, { repro: reproCmd });
            console.error(`  FAIL [${stepLabel}]: ${err.message}\n    repro: ${reproCmd}`);
            continue;
          }

          if (warmOutText !== nativeRes.stdout || cleanOutText !== nativeRes.stdout) {
            scenarioFailed = true;
            const msg = `runtime mismatch native=${JSON.stringify(nativeRes.stdout)} warm=${JSON.stringify(warmOutText)} clean=${JSON.stringify(cleanOutText)}`;
            recordFailure(entry, "runtime_mismatch", msg, { repro: reproCmd });
            console.error(`  FAIL [${stepLabel}]: ${msg}\n    repro: ${reproCmd}`);
            continue;
          }
          if (!warmBytes.equals(cleanBytes)) {
            scenarioFailed = true;
            const diff = describeByteDiff(warmBytes, cleanBytes);
            const msg = `warm daemon .mjs (${warmBytes.length}B) != clean build .mjs (${cleanBytes.length}B) at byte offset ${diff.diffOffset} (line ${diff.line}, col ${diff.col})`;
            recordFailure(entry, "byte_mismatch", msg, { diff, repro: reproCmd });
            console.error(`  FAIL [${stepLabel}]: ${msg}`);
            console.error(`    warm  snippet: ${JSON.stringify(diff.warmSnippet)}`);
            console.error(`    clean snippet: ${JSON.stringify(diff.cleanSnippet)}`);
            console.error(`    warm  file:    ${warmMjs}`);
            console.error(`    clean file:    ${cleanMjs}`);
            console.error(`    repro:         ${reproCmd}`);
            continue;
          }

          recordPass(entry, warmBytes.length, cleanBytes.length, warmOutText);
          console.log(`  PASS [${stepLabel}]: ${warmBytes.length}B byte-identical, output=${JSON.stringify(warmOutText)}`);
          if (!keep) {
            rmSync(warmOut, { recursive: true, force: true });
            rmSync(cleanTarget, { recursive: true, force: true });
            rmSync(cleanCrate, { recursive: true, force: true });
            rmSync(cleanOut, { recursive: true, force: true });
          }
        }

        if (!keep && !scenarioFailed) {
          rmSync(warmTarget, { recursive: true, force: true });
        }
      }
    }

    // -----------------------------------------------------------------------
    // B. Multi-CGU Edit Fuzzer
    // -----------------------------------------------------------------------
    if (runFuzz) {
      console.log(
        `\n==> ThinLTO multi-CGU edit fuzzer [${profile}] (seeds=${fuzzSeedStart}..${fuzzSeedStart + fuzzSeeds - 1}, steps=${fuzzSteps})`
      );
      for (const seedPlan of fuzzPlans) {
        const seed = seedPlan.seed;
        const seedDir = path.join(tmpRoot, profile, `fuzz_seed_${seed}`);
        const warmCrate = path.join(seedDir, "warm-crate");
        const warmTarget = path.join(seedDir, "warm-target");
        let prevFiles = null;
        let seedFailed = false;

        for (const step of seedPlan.steps) {
          const warmOut = path.join(seedDir, `warm-out-s${step.stepIndex}`);
          checks += 1;
          fuzzChecks += 1;
          const files = renderFuzzFiles(step.state);
          const changedFiles = syncMultiModuleCrate(
            warmCrate,
            "thinlto_fuzz",
            files,
            prevFiles,
            step.stepIndex === 0
          );
          prevFiles = files;
          rmSync(warmOut, { recursive: true, force: true });

          const stepTag = `${profile}/seed_${seed}/${step.label}`;
          const reproCmd = `node oracle/run-thinlto-warm-parity.mjs --fuzz-only --seed ${seed} --seeds 1 --steps ${fuzzSteps} --profiles ${profile} --keep`;
          const entry = {
            kind: "fuzz",
            profile,
            scenario: `seed_${seed}`,
            seed,
            stepIndex: step.stepIndex,
            stepLabel: step.label,
            mutation: step.mutation,
            changedFiles,
            ok: false,
            warmBytes: null,
            cleanBytes: null,
            output: null,
            failure: null,
          };

          const cleanCrate = path.join(seedDir, `clean-s${step.stepIndex}-crate`);
          const cleanTarget = path.join(seedDir, `clean-s${step.stepIndex}-target`);
          const cleanOut = path.join(seedDir, `clean-s${step.stepIndex}-out`);
          syncMultiModuleCrate(cleanCrate, "thinlto_fuzz", files, null, true);

          const nativeKey = `fuzz:${seed}:s${step.stepIndex}`;
          const nativeDir = path.join(tmpRoot, "native", `fuzz_seed_${seed}`, `s${step.stepIndex}`);
          const nativePromise = nativeCache.has(nativeKey)
            ? Promise.resolve({ ok: true, stdout: nativeCache.get(nativeKey) })
            : runNativeMulti(step.state, files, nativeDir)
                .then((stdout) => {
                  nativeCache.set(nativeKey, stdout);
                  return { ok: true, stdout };
                })
                .catch((err) => ({ ok: false, error: err.message }));

          const [nativeRes, warmBuild, cleanBuild] = await Promise.all([
            nativePromise,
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

          if (!nativeRes.ok) {
            seedFailed = true;
            recordFailure(entry, "native_failed", nativeRes.error, { repro: reproCmd });
            console.error(
              `  FAIL [${stepTag}] (${step.mutation}): ${nativeRes.error}\n    repro: ${reproCmd}`
            );
            continue;
          }
          if (!warmBuild.ok) {
            seedFailed = true;
            const msg = warmBuild.stderr.slice(-800);
            recordFailure(entry, "warm_build_failed", msg, { repro: reproCmd });
            console.error(
              `  FAIL [${stepTag}] (${step.mutation}): warm build failed:\n${msg}\n    repro: ${reproCmd}`
            );
            continue;
          }
          if (!cleanBuild.ok) {
            seedFailed = true;
            const msg = cleanBuild.stderr.slice(-800);
            recordFailure(entry, "clean_build_failed", msg, { repro: reproCmd });
            console.error(
              `  FAIL [${stepTag}] (${step.mutation}): clean build failed:\n${msg}\n    repro: ${reproCmd}`
            );
            continue;
          }

          const warmMjs = path.join(warmOut, "thinlto_fuzz.mjs");
          const cleanMjs = path.join(cleanOut, "thinlto_fuzz.mjs");
          const warmBytes = readFileSync(warmMjs);
          const cleanBytes = readFileSync(cleanMjs);
          let warmOutText;
          let cleanOutText;
          try {
            [warmOutText, cleanOutText] = await Promise.all([
              runModule(warmMjs, warmOut),
              runModule(cleanMjs, cleanOut),
            ]);
          } catch (err) {
            seedFailed = true;
            recordFailure(entry, "node_run_failed", err.message, { repro: reproCmd });
            console.error(
              `  FAIL [${stepTag}] (${step.mutation}): ${err.message}\n    repro: ${reproCmd}`
            );
            continue;
          }

          if (warmOutText !== nativeRes.stdout || cleanOutText !== nativeRes.stdout) {
            seedFailed = true;
            const msg = `runtime mismatch native=${JSON.stringify(nativeRes.stdout)} warm=${JSON.stringify(warmOutText)} clean=${JSON.stringify(cleanOutText)}`;
            recordFailure(entry, "runtime_mismatch", msg, { repro: reproCmd });
            console.error(`  FAIL [${stepTag}] (${step.mutation}): ${msg}\n    repro: ${reproCmd}`);
            continue;
          }
          if (!warmBytes.equals(cleanBytes)) {
            seedFailed = true;
            const diff = describeByteDiff(warmBytes, cleanBytes);
            const msg = `warm daemon .mjs (${warmBytes.length}B) != clean build .mjs (${cleanBytes.length}B) at byte offset ${diff.diffOffset} (line ${diff.line}, col ${diff.col})`;
            recordFailure(entry, "byte_mismatch", msg, { diff, repro: reproCmd });
            console.error(`  FAIL [${stepTag}] (${step.mutation}): ${msg}`);
            console.error(`    seed=${seed} step=${step.stepIndex} (${step.label}) profile=${profile}`);
            console.error(`    changed files: ${changedFiles.join(", ")}`);
            console.error(`    warm  snippet: ${JSON.stringify(diff.warmSnippet)}`);
            console.error(`    clean snippet: ${JSON.stringify(diff.cleanSnippet)}`);
            console.error(`    warm  file:    ${warmMjs}`);
            console.error(`    clean file:    ${cleanMjs}`);
            console.error(`    repro:         ${reproCmd}`);
            continue;
          }

          recordPass(entry, warmBytes.length, cleanBytes.length, warmOutText);
          console.log(
            `  PASS [${stepTag}]: ${warmBytes.length}B byte-identical (${step.mutation}; edited=${changedFiles.join(",")})`
          );
          if (!keep) {
            rmSync(warmOut, { recursive: true, force: true });
            rmSync(cleanTarget, { recursive: true, force: true });
            rmSync(cleanCrate, { recursive: true, force: true });
            rmSync(cleanOut, { recursive: true, force: true });
          }
        }

        if (!keep && !seedFailed) {
          rmSync(seedDir, { recursive: true, force: true });
        }
      }
    }
  }

  const durationMs = Date.now() - startMs;
  const secs = (durationMs / 1000).toFixed(1);
  console.log(`\nThinLTO warm-vs-clean parity: ${checks - failures}/${checks} passed (${secs}s)`);
  if (runFuzz) {
    console.log(
      `  breakdown: scripted=${scriptedChecks - scriptedFailed}/${scriptedChecks}, fuzz=${fuzzChecks - fuzzFailed}/${fuzzChecks}`
    );
  }
  if (failures > 0) process.exitCode = 1;
} finally {
  if (jsonReportPath) {
    const durationMs = Date.now() - startMs;
    const report = {
      ok: failures === 0,
      profiles,
      mode: {
        scripted: runScripted,
        fuzz: runFuzz,
        seedStart: runFuzz ? fuzzSeedStart : null,
        seeds: runFuzz ? fuzzSeeds : 0,
        steps: runFuzz ? fuzzSteps : 0,
      },
      summary: {
        totalChecks: checks,
        passed: checks - failures,
        failed: failures,
        scriptedChecks,
        scriptedFailed,
        fuzzChecks,
        fuzzFailed,
        durationMs,
      },
      results,
    };
    mkdirSync(path.dirname(jsonReportPath), { recursive: true });
    writeFileSync(jsonReportPath, `${JSON.stringify(report, null, 2)}\n`);
  }

  try {
    daemonProc.kill("SIGTERM");
  } catch {
    // ignore
  }
  rmSync(daemonSock, { force: true });
  if (failures > 0 && daemonStderrTail.trim()) {
    console.error(`\nDaemon stderr tail:\n${daemonStderrTail.trim()}`);
  }
  if (!keep && failures === 0) {
    rmSync(tmpRoot, { recursive: true, force: true });
  } else if (failures > 0 || keep) {
    console.error(`Artifacts retained at: ${tmpRoot}`);
  }
}
