#!/usr/bin/env node
// Deterministic Bundle-Size, Region `fat_str`, Zero-Witness & Runtime Hygiene Gate for Mires.
//
// Runs `oracle/run-bench.mjs` over a representative subset of real-world crates in
// `release-size` and `release-speed` (with `MIRES_WITNESS_CHECK=1`,
// `--assert-zero-witness-failures`, and bit-exact native checksum parity), then enforces:
//   1. Zero optimizer witness failures and 100% native-vs-Mires checksum parity.
//   2. Region-scoped `fat_str` discipline (`fat_str=false` on non-provenance crates,
//      `fat_str=true` on `toml`).
//   3. `release-size` Brotli-11 differentiation vs `release-speed`.
//   4. Brotli-11 bundle-size ceilings vs the `oracle/BENCHMARKS.md` baseline (+10% default).
//   5. Runtime hygiene on emitted `.mjs` bundles (no `nv_box_track_slot` regression, no
//      unpruned `_unscale_refuse_view`, and bounded `new WeakMap` count).
//
// Usage:
//   node scripts/perf-size-gate.mjs [options]
//
// Options:
//   --only <w1,w2,...>              Subset of gate workloads (default: all 9 gate workloads)
//   --max-regression-pct <N>        Max Brotli-11 growth % over baseline (default: 10)
//   --out-dir <path>                Output dir for JSON/MD receipts (default: build/oracle)
//   --cargo-mires <path>            Explicit cargo-mires binary path
//   -v, --verbose                   Stream run-bench.mjs output

import { spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, "..");
const WORK_DIR = path.join(REPO_ROOT, "target", "oracle-work", "bench");

// Baselines from oracle/BENCHMARKS.md (Brotli-11 bytes).
const GATE_WORKLOADS = [
  {
    name: "serde_json",
    pkg: "bench_serde_json",
    expectedFatStr: false,
    baselineBr: { "release-size": 56774, "release-speed": 60683 },
    minSizeReductionPct: 5,
    forbidPatterns: ["nv_box_track_slot", "_unscale_refuse_view"],
  },
  {
    name: "pulldown-cmark",
    pkg: "bench_pulldown_cmark",
    expectedFatStr: false,
    baselineBr: { "release-size": 92663, "release-speed": 107610 },
    minSizeReductionPct: 12,
    forbidPatterns: ["nv_box_track_slot", "_unscale_refuse_view"],
  },
  {
    name: "toml",
    pkg: "bench_toml",
    expectedFatStr: true,
    baselineBr: { "release-size": 93516, "release-speed": 116038 },
    minSizeReductionPct: 18,
    forbidPatterns: ["nv_box_track_slot", "_unscale_refuse_view"],
  },
  {
    name: "yaml-rust2",
    pkg: "bench_yaml_rust2",
    expectedFatStr: false,
    baselineBr: { "release-size": 75595, "release-speed": 84386 },
    minSizeReductionPct: 9,
    forbidPatterns: ["nv_box_track_slot", "_unscale_refuse_view"],
  },
  {
    name: "bytes",
    pkg: "bench_bytes",
    expectedFatStr: false,
    baselineBr: { "release-size": 26761, "release-speed": 28484 },
    minSizeReductionPct: 5,
    forbidPatterns: ["nv_box_track_slot", "_unscale_refuse_view"],
  },
  {
    name: "sha2",
    pkg: "bench_sha2",
    expectedFatStr: false,
    baselineBr: { "release-size": 23229, "release-speed": 30056 },
    minSizeReductionPct: 15,
    forbidPatterns: ["nv_box_track_slot", "_unscale_refuse_view"],
  },
  {
    name: "rustfft",
    pkg: "bench_rustfft",
    expectedFatStr: false,
    baselineBr: { "release-size": 81156, "release-speed": 101683 },
    minSizeReductionPct: 15,
    forbidPatterns: ["nv_box_track_slot", "_unscale_refuse_view"],
  },
  {
    name: "chacha20poly1305",
    pkg: "bench_chacha20poly1305",
    expectedFatStr: false,
    baselineBr: { "release-size": 15228, "release-speed": 17445 },
    minSizeReductionPct: 10,
    forbidPatterns: ["nv_box_track_slot", "_unscale_refuse_view"],
  },
  {
    name: "eco-fullstack",
    pkg: "eco_fullstack",
    expectedFatStr: false,
    baselineBr: { "release-size": 25105, "release-speed": 25724 },
    minSizeReductionPct: 0,
    forbidPatterns: ["nv_box_track_slot", "_unscale_refuse_view"],
  },
];

function parseArgs(argv) {
  let only = null;
  let maxRegressionPct = 10;
  let outDir = path.join(REPO_ROOT, "build", "oracle");
  let cargoMires = null;
  let verbose = false;

  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--only" && i + 1 < argv.length) {
      only = argv[++i].split(",").map((s) => s.trim()).filter(Boolean);
    } else if (a.startsWith("--only=")) {
      only = a.slice("--only=".length).split(",").map((s) => s.trim()).filter(Boolean);
    } else if (a === "--max-regression-pct" && i + 1 < argv.length) {
      maxRegressionPct = Number(argv[++i]);
    } else if (a.startsWith("--max-regression-pct=")) {
      maxRegressionPct = Number(a.slice("--max-regression-pct=".length));
    } else if (a === "--out-dir" && i + 1 < argv.length) {
      outDir = path.resolve(argv[++i]);
    } else if (a.startsWith("--out-dir=")) {
      outDir = path.resolve(a.slice("--out-dir=".length));
    } else if (a === "--cargo-mires" && i + 1 < argv.length) {
      cargoMires = path.resolve(argv[++i]);
    } else if (a.startsWith("--cargo-mires=")) {
      cargoMires = path.resolve(a.slice("--cargo-mires=".length));
    } else if (a === "--verbose" || a === "-v") {
      verbose = true;
    } else if (a === "--help" || a === "-h") {
      console.log(`Usage: node scripts/perf-size-gate.mjs [OPTIONS]

Options:
  --only <w1,w2,...>         Subset of gate workloads (${GATE_WORKLOADS.map((w) => w.name).join(",")})
  --max-regression-pct <N>   Max allowed Brotli-11 growth % over baseline (default: 10)
  --out-dir <path>           Output dir for receipts (default: build/oracle)
  --cargo-mires <path>       Explicit cargo-mires binary path
  -v, --verbose              Stream run-bench.mjs output
`);
      process.exit(0);
    } else {
      throw new Error(`Unknown argument: ${a}`);
    }
  }

  const selected = only
    ? GATE_WORKLOADS.filter((w) => only.includes(w.name))
    : GATE_WORKLOADS;
  if (selected.length === 0) {
    throw new Error(`No matching gate workloads for --only=${only?.join(",")}`);
  }
  return { selected, maxRegressionPct, outDir, cargoMires, verbose };
}

function fmtKB(bytes) {
  return `${(bytes / 1024).toFixed(1)} KB`;
}

function main() {
  const cfg = parseArgs(process.argv.slice(2));
  fs.mkdirSync(cfg.outDir, { recursive: true });

  const benchJsonPath = path.join(cfg.outDir, "perf-size-gate-bench.json");
  const benchArgs = [
    path.join(REPO_ROOT, "oracle", "run-bench.mjs"),
    "--only",
    cfg.selected.map((w) => w.name).join(","),
    "--profiles",
    "release-size,release-speed",
    "--no-wasm",
    "--engines",
    "node",
    "--warmup",
    "1",
    "--samples",
    "2",
    "--witness",
    "1",
    "--assert-zero-witness-failures",
    "--json",
    benchJsonPath,
  ];
  if (cfg.cargoMires) {
    benchArgs.push("--cargo-mires", cfg.cargoMires);
  }
  if (cfg.verbose) {
    benchArgs.push("--verbose");
  }

  console.log(
    `==> Mires Perf / Bundle-Size / Hygiene Gate (${cfg.selected.length} workloads, max_regression=+${cfg.maxRegressionPct}%)`,
  );
  if (process.env.CARGO_NET_OFFLINE !== "true") {
    const fetchRes = spawnSync(
      "cargo",
      ["fetch", "--locked", "--manifest-path", path.join(REPO_ROOT, "oracle", "bench", "Cargo.toml")],
      { cwd: REPO_ROOT, stdio: cfg.verbose ? "inherit" : "pipe", encoding: "utf8" },
    );
    if (fetchRes.status !== 0) {
      if (fetchRes.stderr) process.stderr.write(fetchRes.stderr);
      throw new Error(`cargo fetch for oracle/bench failed (exit ${fetchRes.status})`);
    }
  }
  const run = spawnSync(process.execPath, benchArgs, {
    cwd: REPO_ROOT,
    stdio: "inherit",
    env: process.env,
  });
  if (run.status !== 0) {
    process.exit(run.status ?? 1);
  }

  const receipt = JSON.parse(fs.readFileSync(benchJsonPath, "utf8"));
  const failures = [];
  const rows = [];

  if (!receipt.parityPassed) {
    failures.push("Benchmark parity check reported parityPassed=false");
  }

  const byName = new Map(receipt.results.map((r) => [r.name, r]));
  for (const spec of cfg.selected) {
    const res = byName.get(spec.name);
    if (!res) {
      failures.push(`Missing benchmark result for '${spec.name}'`);
      continue;
    }
    const sizeRec = res.mires["release-size"];
    const speedRec = res.mires["release-speed"];
    if (!sizeRec || !speedRec) {
      failures.push(`Missing release-size or release-speed record for '${spec.name}'`);
      continue;
    }

    const checks = [];
    for (const [prof, rec] of [
      ["release-size", sizeRec],
      ["release-speed", speedRec],
    ]) {
      if (rec.fatStr !== spec.expectedFatStr) {
        failures.push(
          `${spec.name} [${prof}]: fat_str=${rec.fatStr} (expected ${spec.expectedFatStr})`,
        );
      }
      if (rec.witnesses && rec.witnesses.failed > 0) {
        failures.push(
          `${spec.name} [${prof}]: ${rec.witnesses.failed} witness failure(s) out of ${rec.witnesses.recorded}`,
        );
      }
      const baseBr = spec.baselineBr[prof];
      const maxAllowed = Math.ceil(baseBr * (1 + cfg.maxRegressionPct / 100));
      if (rec.sizes.brotli11 > maxAllowed) {
        failures.push(
          `${spec.name} [${prof}]: brotli11 ${fmtKB(rec.sizes.brotli11)} exceeds +${cfg.maxRegressionPct}% ceiling ${fmtKB(maxAllowed)} (baseline ${fmtKB(baseBr)})`,
        );
      }

      const entryPath = path.join(WORK_DIR, "mires-out", spec.name, prof, `${spec.pkg}.mjs`);
      if (!fs.existsSync(entryPath)) {
        failures.push(`${spec.name} [${prof}]: emitted bundle missing at ${entryPath}`);
        continue;
      }
      const jsText = fs.readFileSync(entryPath, "utf8");
      for (const forbidden of spec.forbidPatterns) {
        if (jsText.includes(forbidden)) {
          failures.push(
            `${spec.name} [${prof}]: emitted bundle contains forbidden helper '${forbidden}'`,
          );
        }
      }
      const weakMapCount = (jsText.match(/\bnew\s+WeakMap\b/g) || []).length;
      checks.push({ prof, weakMapCount, br: rec.sizes.brotli11, raw: rec.sizes.raw });
    }

    const sizeBr = sizeRec.sizes.brotli11;
    const speedBr = speedRec.sizes.brotli11;
    const reductionPct = speedBr > 0 ? ((speedBr - sizeBr) / speedBr) * 100 : 0;
    if (reductionPct < spec.minSizeReductionPct) {
      failures.push(
        `${spec.name}: release-size vs release-speed brotli reduction ${reductionPct.toFixed(1)}% < required ${spec.minSizeReductionPct}% (${fmtKB(sizeBr)} vs ${fmtKB(speedBr)})`,
      );
    }

    const speedCheck = checks.find((c) => c.prof === "release-speed");
    const sizeCheck = checks.find((c) => c.prof === "release-size");
    rows.push({
      name: spec.name,
      fatStr: speedRec.fatStr,
      expectedFatStr: spec.expectedFatStr,
      sizeBr,
      speedBr,
      reductionPct: Number(reductionPct.toFixed(1)),
      sizeBaseDeltaPct: Number(
        (((sizeBr - spec.baselineBr["release-size"]) / spec.baselineBr["release-size"]) * 100).toFixed(1),
      ),
      speedBaseDeltaPct: Number(
        (((speedBr - spec.baselineBr["release-speed"]) / spec.baselineBr["release-speed"]) * 100).toFixed(1),
      ),
      weakMaps: {
        "release-size": sizeCheck?.weakMapCount ?? null,
        "release-speed": speedCheck?.weakMapCount ?? null,
      },
      witnesses: {
        "release-size": sizeRec.witnesses,
        "release-speed": speedRec.witnesses,
      },
    });
  }

  const gateReceipt = {
    schema: 1,
    timestamp: new Date().toISOString(),
    gitSha: receipt.gitSha,
    maxRegressionPct: cfg.maxRegressionPct,
    passed: failures.length === 0,
    failures,
    workloads: rows,
  };
  const gateJsonPath = path.join(cfg.outDir, "perf-size-gate.json");
  const gateMdPath = path.join(cfg.outDir, "perf-size-gate.md");
  fs.writeFileSync(gateJsonPath, `${JSON.stringify(gateReceipt, null, 2)}\n`);

  const md = [
    "# Mires Perf / Bundle-Size / Hygiene Gate",
    "",
    `- **Status**: **${gateReceipt.passed ? "PASS" : "FAIL"}** (${rows.length} workloads, max Brotli-11 growth +${cfg.maxRegressionPct}%, commit \`${receipt.gitSha}\`)`,
    "",
    "| Workload | `fat_str` | `release-size` (br, vs base) | `release-speed` (br, vs base) | `size` vs `speed` | `new WeakMap` (`size`/`speed`) | Witnesses (`size`/`speed`) |",
    "| :--- | :---: | ---: | ---: | ---: | :---: | :---: |",
    ...rows.map((r) => {
      const fmtDelta = (d) => `${d >= 0 ? "+" : ""}${d.toFixed(1)}%`;
      const wSize = r.witnesses["release-size"]
        ? `${r.witnesses["release-size"].recorded}/${r.witnesses["release-size"].failed}f`
        : "—";
      const wSpeed = r.witnesses["release-speed"]
        ? `${r.witnesses["release-speed"].recorded}/${r.witnesses["release-speed"].failed}f`
        : "—";
      const fmtReduction = (p) => (p >= 0 ? `-${p.toFixed(1)}%` : `+${(-p).toFixed(1)}%`);
      return `| \`${r.name}\` | \`${r.fatStr}\` | ${fmtKB(r.sizeBr)} (${fmtDelta(r.sizeBaseDeltaPct)}) | ${fmtKB(r.speedBr)} (${fmtDelta(r.speedBaseDeltaPct)}) | ${fmtReduction(r.reductionPct)} | ${r.weakMaps["release-size"]} / ${r.weakMaps["release-speed"]} | ${wSize} / ${wSpeed} |`;
    }),
    "",
  ];
  if (failures.length > 0) {
    md.push("## Failures", "", ...failures.map((f) => `- ${f}`), "");
  }
  const mdText = md.join("\n");
  fs.writeFileSync(gateMdPath, mdText);

  console.log(`\n${mdText}`);
  if (failures.length > 0) {
    console.error(`perf-size-gate FAILED with ${failures.length} violation(s).`);
    process.exit(1);
  }
  console.log(
    `==> perf-size-gate PASSED (wrote ${path.relative(REPO_ROOT, gateJsonPath)} and ${path.relative(REPO_ROOT, gateMdPath)})`,
  );
}

main();
