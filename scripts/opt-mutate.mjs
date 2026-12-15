#!/usr/bin/env node
// Targeted soundness-guard mutation testing for `mires-link/src/opt/`.
//
// Operates in an isolated scratch workspace (`/tmp/mires-opt-mutate-work`) with
// a dedicated warm Cargo target dir (`/tmp/mires-opt-mutate-target`) so the
// real working tree is never modified and each mutant incrementally recompiles
// only `mires-link` (~2-4s).
//
// Usage:
//   node scripts/opt-mutate.mjs [OPTIONS]
//
// Options:
//   --files <f1,f2,...>   Comma-separated files under mires-link/src/opt/ (default: core opt passes)
//   --limit <N>           Max mutants to execute (default: 40)
//   --seed <N>            Deterministic PRNG seed for sampling mutants (default: 20260727)
//   --timeout <secs>      Per-mutant test timeout in seconds (default: 35)
//   --out-dir <dir>       Report directory (default: build/mutate)
//   --keep-work           Do not delete /tmp/mires-opt-mutate-work on exit
//   -h, --help            Show help

import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

const DEFAULT_FILES = [
  "mires-link/src/opt/gvn.rs",
  "mires-link/src/opt/licm.rs",
  "mires-link/src/opt/range/mod.rs",
  "mires-link/src/opt/slice_forward.rs",
  "mires-link/src/opt/copy_elide.rs",
  "mires-link/src/opt/partial_escape/mod.rs",
  "mires-link/src/opt/prune_drops.rs",
  "mires-link/src/opt/prune_invoke/mod.rs",
  "mires-link/src/opt/tail_call.rs",
];

// Map each source file to the unit-test filters that exercise it (always plus ssa_fuzz).
function testFiltersFor(relPath) {
  const filters = ["opt::ssa_fuzz"];
  if (relPath.includes("/gvn")) filters.push("opt::gvn");
  else if (relPath.includes("/licm")) filters.push("opt::licm");
  else if (relPath.includes("/range")) filters.push("opt::range");
  else if (relPath.includes("/slice_forward")) filters.push("opt::slice_forward");
  else if (relPath.includes("/copy_elide")) filters.push("opt::copy_elide");
  else if (relPath.includes("/partial_escape")) filters.push("opt::partial_escape");
  else if (relPath.includes("/prune_drops")) filters.push("opt::prune_drops");
  else if (relPath.includes("/prune_invoke")) filters.push("opt::prune_invoke");
  else if (relPath.includes("/tail_call")) filters.push("opt::tail_call");
  else filters.push("opt::");
  return filters;
}

function parseArgs(argv) {
  const opts = {
    files: DEFAULT_FILES,
    limit: 40,
    seed: 20260727,
    timeoutSecs: 35,
    outDir: path.join(REPO_ROOT, "build", "mutate"),
    keepWork: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "-h" || a === "--help") {
      console.log(
        fs
          .readFileSync(fileURLToPath(import.meta.url), "utf8")
          .split("\n")
          .slice(1, 18)
          .map((l) => l.replace(/^\/\/ ?/, ""))
          .join("\n"),
      );
      process.exit(0);
    } else if (a === "--files" && i + 1 < argv.length) {
      opts.files = argv[++i].split(",").map((s) => s.trim()).filter(Boolean);
    } else if (a.startsWith("--files=")) {
      opts.files = a.slice("--files=".length).split(",").map((s) => s.trim()).filter(Boolean);
    } else if (a === "--limit" && i + 1 < argv.length) {
      opts.limit = Number.parseInt(argv[++i], 10);
    } else if (a.startsWith("--limit=")) {
      opts.limit = Number.parseInt(a.slice("--limit=".length), 10);
    } else if (a === "--seed" && i + 1 < argv.length) {
      opts.seed = Number.parseInt(argv[++i], 10);
    } else if (a.startsWith("--seed=")) {
      opts.seed = Number.parseInt(a.slice("--seed=".length), 10);
    } else if (a === "--timeout" && i + 1 < argv.length) {
      opts.timeoutSecs = Number.parseInt(argv[++i], 10);
    } else if (a.startsWith("--timeout=")) {
      opts.timeoutSecs = Number.parseInt(a.slice("--timeout=".length), 10);
    } else if (a === "--out-dir" && i + 1 < argv.length) {
      opts.outDir = path.resolve(argv[++i]);
    } else if (a.startsWith("--out-dir=")) {
      opts.outDir = path.resolve(a.slice("--out-dir=".length));
    } else if (a === "--keep-work") {
      opts.keepWork = true;
    } else {
      throw new Error(`unknown argument: ${a}`);
    }
  }
  return opts;
}

// Deterministic xorshift32 PRNG for reproducible mutant sampling.
function makeRng(seed) {
  let s = (seed >>> 0) || 1;
  return () => {
    s ^= s << 13;
    s ^= s >>> 17;
    s ^= s << 5;
    return (s >>> 0) / 0x100000000;
  };
}

// Skip `#[cfg(test)] mod tests` sections and comments/attributes so we mutate
// ONLY production optimizer logic, never unit tests.
function scanProductionLines(src) {
  const lines = src.split("\n");
  const out = [];
  let inTestMod = false;
  let testBraceDepth = 0;
  let pendingCfgTest = false;
  let inBlockComment = false;

  for (let idx = 0; idx < lines.length; idx++) {
    const raw = lines[idx];
    const trimmed = raw.trim();

    if (inBlockComment) {
      if (trimmed.includes("*/")) inBlockComment = false;
      continue;
    }
    if (trimmed.startsWith("/*")) {
      if (!trimmed.includes("*/")) inBlockComment = true;
      continue;
    }

    if (!inTestMod && /^#\[cfg\(test\)\]/.test(trimmed)) {
      pendingCfgTest = true;
      continue;
    }
    if (pendingCfgTest) {
      if (/\bmod\s+\w+\s*\{/.test(trimmed)) {
        inTestMod = true;
        testBraceDepth = (raw.match(/\{/g) || []).length - (raw.match(/\}/g) || []).length;
        pendingCfgTest = false;
        continue;
      }
      if (!trimmed.startsWith("#[") && trimmed.length > 0 && !trimmed.startsWith("//")) {
        pendingCfgTest = false;
      }
    }
    if (inTestMod) {
      testBraceDepth += (raw.match(/\{/g) || []).length - (raw.match(/\}/g) || []).length;
      if (testBraceDepth <= 0) inTestMod = false;
      continue;
    }

    if (trimmed.startsWith("//") || trimmed.startsWith("#[") || trimmed.startsWith("use ")) {
      continue;
    }
    out.push({ lineNo: idx + 1, idx, raw, trimmed });
  }
  return out;
}

// Extract high-signal compiler soundness-guard mutation candidates.
function discoverMutants(relPath, src) {
  const prod = scanProductionLines(src);
  const candidates = [];

  for (const { lineNo, idx, raw, trimmed } of prod) {
    // Skip dynamic_witness-only lines, debug logging, and panic/assert lines.
    if (
      /dynamic_witness|eprintln!|println!|debug_assert!|assert!|assert_eq!|unreachable!|expect\(/.test(
        trimmed,
      )
    ) {
      continue;
    }

    // 1. Return-false soundness bailout -> return true
    if (trimmed === "return false;") {
      candidates.push({
        file: relPath,
        lineNo,
        idx,
        kind: "return_false_to_true",
        before: raw,
        after: raw.replace("return false;", "return true;"),
      });
      continue;
    }

    // 2. Guarded `if <cond> { continue; }` or `if <cond> { return false; }` or `if <cond> { break; }`
    const singleGuard = raw.match(
      /^(\s*if\s+)(!?)([A-Za-z0-9_.:()\[\] ]+)(\s*\{\s*(?:continue|return false|return None|return|break)\s*;\s*\})$/,
    );
    if (singleGuard && !trimmed.includes("let ")) {
      const [, pfx, bang, expr, sfx] = singleGuard;
      if (!/[<>]/.test(expr) || /\s(?:<|>|<=|>=|==|!=)\s/.test(expr)) {
        candidates.push({
          file: relPath,
          lineNo,
          idx,
          kind: "negate_guard",
          before: raw,
          after: `${pfx}${bang ? "" : "!("}${expr}${bang ? "" : ")"}${sfx}`,
        });
      }
    }

    // 3. Relational boundary flips (`<` <-> `<=`, `>` <-> `>=`) on single-line conditions
    if (/^\s*(?:if|while)\s+/.test(raw) && !trimmed.includes("let ") && !trimmed.includes("::<")) {
      for (const [op, flip] of [
        [" <= ", " < "],
        [" < ", " <= "],
        [" >= ", " > "],
        [" > ", " >= "],
      ]) {
        const pos = raw.indexOf(op);
        if (pos !== -1 && raw.indexOf(op, pos + op.length) === -1) {
          candidates.push({
            file: relPath,
            lineNo,
            idx,
            kind: `rel_flip(${op.trim()}->${flip.trim()})`,
            before: raw,
            after: raw.slice(0, pos) + flip + raw.slice(pos + op.length),
          });
          break;
        }
      }
    }

    // 4. Boolean connective weakening (`&&` -> `||`) on guard conditions
    if (
      /^\s*(?:if|while)\s+/.test(raw) &&
      !trimmed.includes("let ") &&
      raw.includes(" && ") &&
      !raw.includes(" || ")
    ) {
      const pos = raw.indexOf(" && ");
      candidates.push({
        file: relPath,
        lineNo,
        idx,
        kind: "and_to_or",
        before: raw,
        after: raw.slice(0, pos) + " || " + raw.slice(pos + 4),
      });
    }
  }
  return candidates;
}

function runCargoTest(workDir, targetDir, filters, timeoutMs) {
  const args = [
    "test",
    "-p",
    "mires-link",
    "--lib",
    "--",
    "--test-threads=4",
    ...filters,
  ];
  const env = {
    ...process.env,
    CARGO_TARGET_DIR: targetDir,
    MIRES_WITNESS_CHECK: "1",
    MIRES_WITNESS_STRICT: "1",
  };
  delete env.CARGO_INCREMENTAL;
  return spawnSync("cargo", args, {
    cwd: workDir,
    env,
    encoding: "utf8",
    timeout: timeoutMs,
    maxBuffer: 16 * 1024 * 1024,
  });
}

function main() {
  const opts = parseArgs(process.argv.slice(2));
  fs.mkdirSync(opts.outDir, { recursive: true });

  const workDir = path.join(os.tmpdir(), "mires-opt-mutate-work");
  const targetDir = path.join(os.tmpdir(), "mires-opt-mutate-target");

  const existingFiles = opts.files.filter((f) => fs.existsSync(path.join(REPO_ROOT, f)));
  if (existingFiles.length === 0) {
    throw new Error("no target opt/ files found");
  }

  // Discover all candidate mutants across target files.
  const allByFile = new Map();
  let totalDiscovered = 0;
  for (const rel of existingFiles) {
    const src = fs.readFileSync(path.join(REPO_ROOT, rel), "utf8");
    const cands = discoverMutants(rel, src);
    allByFile.set(rel, cands);
    totalDiscovered += cands.length;
  }

  // Stratified deterministic sampling across files so every opt/ pass gets tested.
  const rng = makeRng(opts.seed);
  for (const cands of allByFile.values()) {
    for (let i = cands.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [cands[i], cands[j]] = [cands[j], cands[i]];
    }
  }
  const selected = [];
  let round = 0;
  while (selected.length < opts.limit) {
    let addedAny = false;
    for (const rel of existingFiles) {
      const cands = allByFile.get(rel);
      if (round < cands.length && selected.length < opts.limit) {
        selected.push(cands[round]);
        addedAny = true;
      }
    }
    if (!addedAny) break;
    round++;
  }

  console.log(
    `==> Mires Optimizer Mutation Runner (files=${existingFiles.length}, discovered=${totalDiscovered}, selected=${selected.length}, seed=${opts.seed}, timeout=${opts.timeoutSecs}s)`,
  );

  // Sync live workspace cleanly into isolated scratch dir (never touches REPO_ROOT).
  fs.mkdirSync(workDir, { recursive: true });
  const syncRes = spawnSync(
    "rsync",
    [
      "-a",
      "--delete",
      "--exclude",
      "target",
      "--exclude",
      "build",
      "--exclude",
      "node_modules",
      "--exclude",
      ".git",
      `${REPO_ROOT}/`,
      `${workDir}/`,
    ],
    { encoding: "utf8" },
  );
  if (syncRes.status !== 0) {
    throw new Error(`rsync failed: ${syncRes.stderr}`);
  }

  try {
    console.log("==> Warming baseline compilation & verifying clean pass...");
    const baseRes = runCargoTest(workDir, targetDir, ["opt::ssa_fuzz"], 240_000);
    if (baseRes.status !== 0) {
      console.error(baseRes.stdout.slice(-1500));
      console.error(baseRes.stderr.slice(-1500));
      throw new Error("baseline mires-link test failed before mutation!");
    }
    console.log("    Baseline clean pass OK.");

    const results = [];
    const byFile = new Map();
    const startAll = Date.now();

    for (let i = 0; i < selected.length; i++) {
      const m = selected[i];
      const absPath = path.join(workDir, m.file);
      const origText = fs.readFileSync(absPath, "utf8");
      const lines = origText.split("\n");
      lines[m.idx] = m.after;
      fs.writeFileSync(absPath, lines.join("\n"), "utf8");

      const t0 = Date.now();
      const filters = testFiltersFor(m.file);
      let status = "SURVIVED";
      let detail = "";
      try {
        const res = runCargoTest(workDir, targetDir, filters, opts.timeoutSecs * 1000);
        if (res.error && res.error.code === "ETIMEDOUT") {
          status = "TIMEOUT";
          detail = `exceeded ${opts.timeoutSecs}s`;
        } else if (res.status !== 0) {
          const combined = `${res.stderr || ""}\n${res.stdout || ""}`;
          if (
            /error\[E\d+\]:|error: could not compile `mires-link`/.test(combined) &&
            !/test result: FAILED/.test(combined)
          ) {
            status = "UNVIABLE";
            detail = "compile error";
          } else {
            status = "KILLED";
            const failLine = combined
              .split("\n")
              .find((l) => /FAILED|witness|panicked at/.test(l));
            detail = failLine ? failLine.trim().slice(0, 110) : `exit ${res.status}`;
          }
        } else {
          status = "SURVIVED";
          detail = `all tests in [${filters.join(", ")}] passed`;
        }
      } finally {
        fs.writeFileSync(absPath, origText, "utf8");
      }

      const elapsedMs = Date.now() - t0;
      results.push({
        index: i + 1,
        file: m.file,
        line: m.lineNo,
        kind: m.kind,
        before: m.before.trim(),
        after: m.after.trim(),
        status,
        detail,
        elapsedMs,
      });

      const stats = byFile.get(m.file) || { killed: 0, timeout: 0, survived: 0, unviable: 0 };
      if (status === "KILLED") stats.killed++;
      else if (status === "TIMEOUT") stats.timeout++;
      else if (status === "SURVIVED") stats.survived++;
      else stats.unviable++;
      byFile.set(m.file, stats);

      const tag = status.padEnd(8);
      console.log(
        `  [${String(i + 1).padStart(2)}/${selected.length}] ${tag} ${m.file}:${m.lineNo} (${m.kind}, ${(elapsedMs / 1000).toFixed(1)}s)`,
      );
    }

    const killed = results.filter((r) => r.status === "KILLED" || r.status === "TIMEOUT").length;
    const survived = results.filter((r) => r.status === "SURVIVED").length;
    const unviable = results.filter((r) => r.status === "UNVIABLE").length;
    const viable = killed + survived;
    const scorePct = viable > 0 ? (100 * killed) / viable : 100;
    const wallSecs = ((Date.now() - startAll) / 1000).toFixed(1);

    const report = {
      schemaVersion: 1,
      seed: opts.seed,
      totalDiscovered,
      selected: selected.length,
      killed,
      survived,
      unviable,
      viable,
      mutationScorePct: Number(scorePct.toFixed(2)),
      wallSecs: Number(wallSecs),
      byFile: Object.fromEntries(byFile),
      results,
    };
    fs.writeFileSync(
      path.join(opts.outDir, "report.json"),
      JSON.stringify(report, null, 2) + "\n",
    );

    const md = [
      "# Mires `opt/` Mutation Testing Report",
      "",
      `- **Mutation Score:** **${scorePct.toFixed(1)}%** (${killed}/${viable} viable mutants killed; ${survived} survived; ${unviable} unviable) in ${wallSecs}s`,
      `- **Candidates Discovered:** ${totalDiscovered} across ${existingFiles.length} files (sampled ${selected.length} with seed ${opts.seed})`,
      "",
      "## Per-File Kill Rate",
      "",
      "| File | Killed | Survived | Unviable | Kill Rate |",
      "|---|---:|---:|---:|---:|",
    ];
    for (const [f, st] of byFile.entries()) {
      const k = st.killed + st.timeout;
      const v = k + st.survived;
      const pct = v > 0 ? `${((100 * k) / v).toFixed(1)}%` : "n/a";
      md.push(`| \`${f}\` | ${k} | ${st.survived} | ${st.unviable} | ${pct} |`);
    }

    const survivors = results.filter((r) => r.status === "SURVIVED");
    md.push("", `## Surviving Mutants (${survivors.length})`, "");
    if (survivors.length === 0) {
      md.push("None — 100% of viable mutants were killed!");
    } else {
      for (const s of survivors) {
        md.push(
          `- \`${s.file}:${s.line}\` (\`${s.kind}\`): \`${s.before}\` -> \`${s.after}\``,
        );
      }
    }
    fs.writeFileSync(path.join(opts.outDir, "report.md"), md.join("\n") + "\n");

    console.log(
      `\n==> Mutation Score: ${scorePct.toFixed(1)}% (${killed}/${viable} killed, ${survived} survived, ${unviable} unviable) -> ${path.join(opts.outDir, "report.md")}`,
    );
  } finally {
    if (!opts.keepWork) {
      fs.rmSync(workDir, { recursive: true, force: true });
    }
  }
}

main();
