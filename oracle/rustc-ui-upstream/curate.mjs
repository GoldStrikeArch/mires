#!/usr/bin/env node
// Curates safe-Rust upstream `rustc/tests/ui` (`//@ run-pass`) and
// `src/tools/miri/tests/pass` tests from rust-lang/rust pinned at
// commit `dc3f85158a955a87a6e4363af1fbe9cf2d063cce` (nightly-2026-07-27).
//
// Outputs a deterministic `oracle/rustc-ui-upstream/manifest.json` with exact
// per-file SHA-256 hashes, editions, categories, tiers, and preserved
// `skippedTests` / `discoveredBugs`.

import { spawnSync } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, "..", "..");

export const RUSTC_COMMIT = "dc3f85158a955a87a6e4363af1fbe9cf2d063cce";
export const RUSTC_TOOLCHAIN = "nightly-2026-07-27";
export const UPSTREAM_REPO = "https://github.com/rust-lang/rust.git";

export const SPARSE_DIRS = [
  "tests/ui/array-slice-vec",
  "tests/ui/associated-consts",
  "tests/ui/associated-types",
  "tests/ui/async-await",
  "tests/ui/closures",
  "tests/ui/coercion",
  "tests/ui/const-generics",
  "tests/ui/consts",
  "tests/ui/destructuring-assignment",
  "tests/ui/drop",
  "tests/ui/dropck",
  "tests/ui/dyn-compatibility",
  "tests/ui/enum",
  "tests/ui/enum-discriminant",
  "tests/ui/for-loop-while",
  "tests/ui/functions-closures",
  "tests/ui/generic-associated-types",
  "tests/ui/generics",
  "tests/ui/impl-trait",
  "tests/ui/iterators",
  "tests/ui/let-else",
  "tests/ui/lifetimes",
  "tests/ui/loops",
  "tests/ui/match",
  "tests/ui/mir",
  "tests/ui/nll",
  "tests/ui/or-patterns",
  "tests/ui/panic-runtime",
  "tests/ui/panics",
  "tests/ui/pattern",
  "tests/ui/recursion",
  "tests/ui/repr",
  "tests/ui/structs",
  "tests/ui/structs-enums",
  "tests/ui/traits",
  "tests/ui/try-trait",
  "tests/ui/tuple",
  "src/tools/miri/tests/pass",
];

// Fast-tier target counts per category (~96 diverse representative tests across all 36 categories).
const FAST_TIER_QUOTAS = {
  "miri-pass": 12,
  drop: 4,
  pattern: 4,
  match: 4,
  closures: 4,
  consts: 4,
  traits: 4,
  "associated-types": 3,
  "array-slice-vec": 3,
  "for-loop-while": 3,
  mir: 3,
  "async-await": 3,
  generics: 3,
  "const-generics": 3,
  coercion: 3,
  "structs-enums": 3,
  structs: 2,
  enum: 2,
  "impl-trait": 2,
  "or-patterns": 2,
  nll: 2,
  "associated-consts": 2,
  "destructuring-assignment": 2,
  dropck: 2,
  "enum-discriminant": 2,
  "functions-closures": 2,
  "generic-associated-types": 2,
  iterators: 2,
  "let-else": 2,
  lifetimes: 2,
  loops: 2,
  panics: 2,
  recursion: 2,
  repr: 2,
  "try-trait": 1,
  tuple: 2,
};

function parseArgs(argv) {
  let cacheDir = path.join(REPO_ROOT, "target", "oracle-work", "rustc-ui-upstream-cache");
  let manifestPath = path.join(__dirname, "manifest.json");
  let fetch = false;
  let preserveSkips = true;
  let maxTests = null;

  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--cache-dir" && i + 1 < argv.length) {
      cacheDir = path.resolve(argv[++i]);
    } else if (a === "--manifest" && i + 1 < argv.length) {
      manifestPath = path.resolve(argv[++i]);
    } else if (a === "--fetch") {
      fetch = true;
    } else if (a === "--no-preserve-skips") {
      preserveSkips = false;
    } else if (a === "--max-tests" && i + 1 < argv.length) {
      maxTests = Number(argv[++i]);
    } else if (a === "--help" || a === "-h") {
      console.log(`Usage: node oracle/rustc-ui-upstream/curate.mjs [OPTIONS]

Options:
  --fetch               Ensure shallow sparse checkout of rust-lang/rust at ${RUSTC_COMMIT}
  --cache-dir <path>    Cache directory (default: target/oracle-work/rustc-ui-upstream-cache)
  --manifest <path>     Output manifest.json path
  --no-preserve-skips   Do not merge existing skippedTests / discoveredBugs
  --max-tests <N>       Optional cap on total tests
`);
      process.exit(0);
    } else {
      throw new Error(`Unknown argument: ${a}`);
    }
  }
  return { cacheDir, manifestPath, fetch, preserveSkips, maxTests };
}

function runGit(cwd, args) {
  const res = spawnSync("git", args, { cwd, encoding: "utf8", stdio: "inherit" });
  if (res.status !== 0) {
    throw new Error(`git ${args.join(" ")} failed with exit code ${res.status ?? 1}`);
  }
}

export function ensureSparseCheckout(cacheDir) {
  fs.mkdirSync(cacheDir, { recursive: true });
  const gitDir = path.join(cacheDir, ".git");
  if (!fs.existsSync(gitDir)) {
    runGit(cacheDir, ["init", "-q"]);
    runGit(cacheDir, ["remote", "add", "origin", UPSTREAM_REPO]);
    runGit(cacheDir, ["config", "core.sparseCheckout", "true"]);
    runGit(cacheDir, ["sparse-checkout", "init", "--cone"]);
  }
  runGit(cacheDir, ["sparse-checkout", "set", ...SPARSE_DIRS]);

  const headRes = spawnSync("git", ["rev-parse", "HEAD"], {
    cwd: cacheDir,
    encoding: "utf8",
  });
  if (headRes.status !== 0 || headRes.stdout.trim() !== RUSTC_COMMIT) {
    runGit(cacheDir, [
      "fetch",
      "--ipv4",
      "--depth",
      "1",
      "--filter=blob:none",
      "origin",
      RUSTC_COMMIT,
    ]);
    runGit(cacheDir, ["checkout", "-q", "FETCH_HEAD"]);
  }
}

function walkRsFiles(dir, out = []) {
  if (!fs.existsSync(dir)) return out;
  const entries = fs.readdirSync(dir, { withFileTypes: true }).sort((a, b) =>
    a.name.localeCompare(b.name),
  );
  for (const e of entries) {
    const p = path.join(dir, e.name);
    if (e.isDirectory()) {
      if (e.name === "auxiliary" || e.name.startsWith(".")) continue;
      walkRsFiles(p, out);
    } else if (e.name.endsWith(".rs")) {
      out.push(p);
    }
  }
  return out;
}

// Strip Rust line/block comments and string literal interiors so keyword filters
// do not trigger on comments or error messages while accurately catching real code tokens.
export function stripCommentsAndStrings(src) {
  let out = "";
  let i = 0;
  let blockDepth = 0;
  let inStr = false;
  let rawHashes = -1;
  while (i < src.length) {
    if (blockDepth > 0) {
      if (src[i] === "/" && src[i + 1] === "*") {
        blockDepth++;
        i += 2;
        continue;
      }
      if (src[i] === "*" && src[i + 1] === "/") {
        blockDepth--;
        i += 2;
        out += " ";
        continue;
      }
      if (src[i] === "\n") out += "\n";
      i++;
      continue;
    }
    if (rawHashes >= 0) {
      if (src[i] === '"') {
        let h = 0;
        while (src[i + 1 + h] === "#") h++;
        if (h === rawHashes) {
          out += '"';
          i += 1 + h;
          rawHashes = -1;
          continue;
        }
      }
      if (src[i] === "\n") out += "\n";
      i++;
      continue;
    }
    if (inStr) {
      if (src[i] === "\\") {
        i += 2;
        continue;
      }
      if (src[i] === '"') {
        inStr = false;
        out += '"';
        i++;
        continue;
      }
      if (src[i] === "\n") out += "\n";
      i++;
      continue;
    }
    if (src[i] === "/" && src[i + 1] === "/") {
      while (i < src.length && src[i] !== "\n") i++;
      continue;
    }
    if (src[i] === "/" && src[i + 1] === "*") {
      blockDepth = 1;
      i += 2;
      continue;
    }
    if ((src[i] === "r" || src[i] === "b") && src[i + 1] === "r" && (src[i + 2] === '"' || src[i + 2] === "#")) {
      let j = i + 2;
      while (src[j] === "#") j++;
      if (src[j] === '"') {
        rawHashes = j - (i + 2);
        out += '"';
        i = j + 1;
        continue;
      }
    }
    if (src[i] === "r" && (src[i + 1] === '"' || src[i + 1] === "#")) {
      let j = i + 1;
      while (src[j] === "#") j++;
      if (src[j] === '"') {
        rawHashes = j - (i + 1);
        out += '"';
        i = j + 1;
        continue;
      }
    }
    if (src[i] === '"') {
      inStr = true;
      out += '"';
      i++;
      continue;
    }
    out += src[i++];
  }
  return out;
}

const EXCLUDED_DIRECTIVE_RE =
  /^(?:\[|aux-|compile-flags|rustc-env|exec-env|run-flags|revisions|ignore-wasm32|ignore-emscripten|ignore-32bit|ignore-test|only-64bit|only-unix|only-linux|only-windows|only-macos|only-x86|only-aarch64|only-target|ignore-target|needs-threads|needs-subprocess|needs-asm|needs-llvm|needs-profiler|needs-sanitizer|needs-deterministic-layouts|run-fail|run-crash|build-fail|check-fail|should-fail|error-pattern|incremental|normalize-|check-run-results|run-rustfix|rustfix-|min-llvm|min-lldb|min-gdb|edition:\s*2015\.\.)/;

export function evaluateCandidate(relPath, buf, isMiri) {
  const src = buf.toString("utf8");
  const lines = src.split(/\r?\n/);
  const directives = lines
    .filter((l) => /^\s*\/\/@/.test(l))
    .map((l) => l.replace(/^\s*\/\/@\s*/, "").trim());

  const isRunPass = isMiri
    ? !directives.some((d) => /^(?:check-pass|build-pass|run-fail|compile-fail)\b/.test(d))
    : directives.some((d) => /^run-pass\b/.test(d));
  if (!isRunPass) return { accept: false, reason: "not-run-pass" };

  const badDir = directives.find(
    (d) => EXCLUDED_DIRECTIVE_RE.test(d) || d.includes("-Zmiri") || d.includes("--test"),
  );
  if (badDir) return { accept: false, reason: `directive:${badDir.split(/\s+/)[0]}` };

  if (/\/\/~/.test(src)) return { accept: false, reason: "compiletest-error-annotation" };

  const code = stripCommentsAndStrings(src);

  if (!/\bfn\s+main\s*\(\s*\)/.test(code)) return { accept: false, reason: "no-fn-main" };
  if (/\bunsafe\b/.test(code)) return { accept: false, reason: "unsafe" };
  if (/\bextern\s+"/.test(code)) return { accept: false, reason: "extern-abi" };
  if (/\bextern\s+crate\b/.test(code)) return { accept: false, reason: "extern-crate" };
  if (
    /#!\[(?:feature|no_std|no_main|no_core|crate_type|crate_name|no_implicit_prelude)\b/.test(
      code,
    )
  ) {
    return { accept: false, reason: "unstable-or-crate-attr" };
  }
  if (
    /\b(?:std::(?:fs|process|net|os|ffi)|thread::(?:spawn|Builder|scope|sleep)|env::(?:args|vars|var|current_|set_var|remove_var)|io::stdin|process::exit)\b/.test(
      code,
    )
  ) {
    return { accept: false, reason: "host-os-api" };
  }
  if (/\bcfg!?\s*\(\s*miri\s*\)/.test(code)) return { accept: false, reason: "cfg-miri" };
  if (/\b(?:include_str!|include_bytes!|include!)\b/.test(code)) {
    return { accept: false, reason: "file-include-macro" };
  }
  if (/^\s*(?:pub\s+)?mod\s+[a-zA-Z_]\w*\s*;/m.test(code)) {
    return { accept: false, reason: "external-mod" };
  }
  if (/\b#\[test\]/.test(code)) return { accept: false, reason: "has-test-attr" };
  if (/\b(?:todo!|unimplemented!)\b/.test(code)) return { accept: false, reason: "todo-or-unimpl" };
  if (/\btype_name(?:_of_val)?\b/.test(code)) return { accept: false, reason: "hardcoded-crate-type-name" };

  const edMatch = directives.map((d) => d.match(/^edition:\s*(\d{4})\b/)).find(Boolean);
  const edition = edMatch ? edMatch[1] : isMiri ? "2021" : "2015";
  const category = isMiri ? "miri-pass" : relPath.split("/")[2];
  const source = isMiri ? "miri-pass" : "rustc-ui";

  const hasCrateRef = /\bcrate::|\$crate::/.test(code);
  const hasCrateOnlyAttr =
    /#!\[(?:recursion_limit|type_length_limit|macro_use)\b/.test(code);
  const hasMacroExport = /#\[macro_export\]/.test(code);
  const hasEd2015LocalUse =
    edition === "2015" &&
    /^\s*(?:pub\s+)?use\s+(?!(?:std|core|alloc|self|super|crate|::)\b)[A-Za-z_]/m.test(code);
  const hasGlobalOrLoc = /\b(?:set_hook|take_hook|file!|line!|module_path!)\b/.test(code);
  const solo =
    hasCrateRef || hasCrateOnlyAttr || hasMacroExport || hasEd2015LocalUse || hasGlobalOrLoc;
  const mainReturnsResult = /\bfn\s+main\s*\(\s*\)\s*->/.test(code);
  const sha256 = crypto.createHash("sha256").update(buf).digest("hex");

  return {
    accept: true,
    entry: {
      path: relPath,
      category,
      source,
      edition,
      sha256,
      ...(solo ? { solo: true } : {}),
      ...(mainReturnsResult ? { mainReturnsResult: true } : {}),
    },
  };
}

function makeUniqueTestId(relPath, category, usedIds) {
  const stem = relPath
    .replace(/^tests\/ui\/[^/]+\//, "")
    .replace(/^src\/tools\/miri\/tests\/pass\//, "")
    .replace(/\.rs$/, "");
  let raw = `${category}__${stem}`
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "_")
    .replace(/^_+|_+$/g, "");
  if (/^[0-9]/.test(raw)) raw = `t_${raw}`;
  // Rust identifier safety (avoid reserved keywords & keep compact)
  if (raw.length > 80) {
    const h = crypto.createHash("sha1").update(relPath).digest("hex").slice(0, 8);
    raw = `${raw.slice(0, 71)}_${h}`;
  }
  let candidate = raw;
  let suffix = 2;
  while (usedIds.has(candidate)) {
    candidate = `${raw}_${suffix++}`;
  }
  usedIds.add(candidate);
  return candidate;
}

function assignFastTiers(entries) {
  const byCategory = new Map();
  for (const e of entries) {
    if (!byCategory.has(e.category)) byCategory.set(e.category, []);
    byCategory.get(e.category).push(e);
  }
  for (const [cat, list] of byCategory) {
    const quota = FAST_TIER_QUOTAS[cat] ?? 2;
    // Prefer non-solo tests evenly spaced across sorted category list for broad coverage.
    const nonSolo = list.filter((e) => !e.solo);
    const pool = nonSolo.length >= quota ? nonSolo : list;
    const chosen = new Set();
    if (pool.length <= quota) {
      for (const e of pool) chosen.add(e.path);
    } else {
      for (let i = 0; i < quota; i++) {
        const idx = Math.floor((i * pool.length) / quota);
        chosen.add(pool[idx].path);
      }
    }
    for (const e of list) {
      e.tier = chosen.has(e.path) ? "fast" : "full";
    }
  }
}

function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (opts.fetch) {
    ensureSparseCheckout(opts.cacheDir);
  }

  let existingSkipped = {};
  let existingBugs = [];
  const bugsPath = path.join(path.dirname(opts.manifestPath), "discovered-bugs.json");
  if (opts.preserveSkips && fs.existsSync(bugsPath)) {
    const bugDoc = JSON.parse(fs.readFileSync(bugsPath, "utf8"));
    existingBugs = (bugDoc.bugs ?? []).map((b) => ({
      id: b.id,
      title: b.title,
      severity: b.severity,
      failureMode: b.failureMode,
      profilesAffected: b.profilesAffected,
      reproTests: b.reproTests,
      errorMessage: b.errorMessage,
      rootCause: b.rootCause,
    }));
    for (const b of bugDoc.bugs ?? []) {
      for (const p of b.reproTests ?? []) {
        existingSkipped[p] = {
          kind: "mires-bug",
          bugId: b.id,
          failureMode: b.failureMode,
          profilesAffected: b.profilesAffected,
          reason: `${b.id}: ${b.title}`,
        };
      }
    }
    for (const gap of bugDoc.stdlibSurfaceGaps ?? []) {
      for (const p of gap.tests ?? []) {
        existingSkipped[p] = {
          kind: "stdlib-gap",
          api: gap.api,
          reason: `mires-std missing ${gap.api} (${gap.errorMessage})`,
        };
      }
    }
    for (const h of bugDoc.harnessOrAllocatorSkips ?? []) {
      existingSkipped[h.path] = {
        kind: "harness-or-allocator",
        reason: h.reason,
      };
    }
  } else if (opts.preserveSkips && fs.existsSync(opts.manifestPath)) {
    const old = JSON.parse(fs.readFileSync(opts.manifestPath, "utf8"));
    existingSkipped = old.skippedTests ?? {};
    existingBugs = old.discoveredBugs ?? [];
  }
  existingSkipped = Object.fromEntries(
    Object.entries(existingSkipped).sort(([a], [b]) => a.localeCompare(b)),
  );

  const allFiles = [];
  for (const dir of SPARSE_DIRS) {
    const abs = path.join(opts.cacheDir, dir);
    const isMiri = dir.startsWith("src/tools/miri/");
    for (const f of walkRsFiles(abs)) {
      allFiles.push({ file: f, rel: path.relative(opts.cacheDir, f).replace(/\\/g, "/"), isMiri });
    }
  }
  allFiles.sort((a, b) => a.rel.localeCompare(b.rel));

  const rejectionCounts = {};
  const candidates = [];
  const usedIds = new Set();

  for (const { file, rel, isMiri } of allFiles) {
    const buf = fs.readFileSync(file);
    const res = evaluateCandidate(rel, buf, isMiri);
    if (!res.accept) {
      rejectionCounts[res.reason] = (rejectionCounts[res.reason] || 0) + 1;
      continue;
    }
    if (existingSkipped[rel]) {
      continue;
    }
    const id = makeUniqueTestId(rel, res.entry.category, usedIds);
    candidates.push({ id, ...res.entry });
  }

  const finalTests = opts.maxTests ? candidates.slice(0, opts.maxTests) : candidates;
  assignFastTiers(finalTests);

  const fastTierCount = finalTests.filter((t) => t.tier === "fast").length;
  const fullTierCount = finalTests.length;
  const byCategory = {};
  for (const t of finalTests) {
    byCategory[t.category] = (byCategory[t.category] || 0) + 1;
  }

  const manifest = {
    schemaVersion: 1,
    rustcCommit: RUSTC_COMMIT,
    rustcToolchain: RUSTC_TOOLCHAIN,
    upstreamRepo: UPSTREAM_REPO,
    fastTierCount,
    fullTierCount,
    categoryCounts: Object.fromEntries(
      Object.entries(byCategory).sort(([a], [b]) => a.localeCompare(b)),
    ),
    tests: finalTests,
    skippedTests: existingSkipped,
    discoveredBugs: existingBugs,
  };

  fs.mkdirSync(path.dirname(opts.manifestPath), { recursive: true });
  fs.writeFileSync(opts.manifestPath, JSON.stringify(manifest, null, 2) + "\n");

  console.log(
    `Curated ${fullTierCount} safe-Rust upstream tests (${fastTierCount} fast, ${fullTierCount} full) across ${Object.keys(byCategory).length} categories -> ${path.relative(REPO_ROOT, opts.manifestPath)}`,
  );
  console.log(`Skipped (preserved): ${Object.keys(existingSkipped).length}`);
  console.log("Top rejection reasons:", rejectionCounts);
}

if (process.argv[1] && path.resolve(process.argv[1]) === __filename) {
  main();
}
