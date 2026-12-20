#!/usr/bin/env node
// Continuous Differential Oracle runner for Mires (Rust -> JS).
//
// Runs `cargo mires test --diff` across:
//   1. `rustc-ui`       — curated rustc/tests/ui-style run-pass suite
//   2. `coretests`      — real upstream library/coretests modules from rust-src
//   3. `alloctests`     — real upstream library/alloctests modules from rust-src
//   4. `alloc-internal` — real upstream library/alloc/src/collections/*/tests.rs from rust-src
//   5. `std-tests`      — real upstream library/std hash/io/tests suites from rust-src
//   6. `crates`         — 95 popular pure-Rust crates.io suites (pinned Cargo.lock)
//
// Writes:
//   - build/oracle/receipt.json
//   - build/oracle/scorecard.md
//
// Fails non-zero on any compile failure, runtime failure, or native-vs-Mires mismatch.

import { spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, "..");
const MIRES_ROOT = process.env.MIRES_ROOT
  ? path.resolve(process.env.MIRES_ROOT)
  : REPO_ROOT;

const ALL_SUITES = [
  "rustc-ui",
  "coretests",
  "alloctests",
  "alloc-internal",
  "std-tests",
  "crates",
];
const CANONICAL_PROFILES = ["dev", "release-size", "release-speed"];
const PROFILE_ALIASES = {
  release: "release-speed",
};
const VALID_REF_TARGETS = ["native", "wasm32-wasip1", "i686"];
const WASI_RUNNER = path.join(REPO_ROOT, "scripts", "wasi-runner.mjs");
const DEFAULT_COMPARE_STDOUT_SUITES = new Set(["rustc-ui"]);

function refTargetTriple(refTarget) {
  if (refTarget === "wasm32-wasip1") return "wasm32-wasip1";
  if (refTarget === "i686") return "i686-unknown-linux-gnu";
  return null;
}

function normalizeProfile(raw) {
  return PROFILE_ALIASES[raw] ?? raw;
}
const FAST_CRATES = [
  "aho_corasick",
  "bytes",
  "chrono",
  "csv",
  "ed25519_dalek",
  "futures_util",
  "glam",
  "indexmap",
  "itertools",
  "minijinja",
  "miniz_oxide",
  "nalgebra",
  "nom",
  "petgraph",
  "pulldown_cmark",
  "regex_lite",
  "semver",
  "serde_json",
  "sha2",
  "taffy",
  "yaml_rust2",
];
const ALL_CRATES = [
  "adler2",
  "aes",
  "ahash",
  "aho_corasick",
  "base64",
  "bincode",
  "bitflags",
  "blake3",
  "borsh",
  "brotli",
  "bytemuck",
  "bytes",
  "chacha20",
  "chacha20poly1305",
  "chrono",
  "ciborium",
  "crc32fast",
  "csv",
  "curve25519_dalek",
  "earcutr",
  "ed25519_dalek",
  "euclid",
  "flate2",
  "fnv",
  "futures_channel",
  "futures_executor",
  "futures_util",
  "geo",
  "glam",
  "glob",
  "globset",
  "handlebars",
  "hashbrown",
  "hashlink",
  "hex",
  "hkdf",
  "hmac",
  "indexmap",
  "itertools",
  "jiff",
  "json5",
  "kdl",
  "kurbo",
  "lyon",
  "lz4_flex",
  "md5",
  "memchr",
  "minijinja",
  "miniz_oxide",
  "nalgebra",
  "nom",
  "num_bigint",
  "ordered_float",
  "p256",
  "percent_encoding",
  "petgraph",
  "pin_project_lite",
  "png",
  "postcard",
  "pulldown_cmark",
  "qoi",
  "quick_xml",
  "rand",
  "regex",
  "regex_lite",
  "rmp_serde",
  "roaring",
  "ropey",
  "roxmltree",
  "rust_decimal",
  "rustc_hash",
  "rustfft",
  "semver",
  "serde_json",
  "sha1",
  "sha2",
  "similar",
  "slotmap",
  "smallvec",
  "spade",
  "sqlparser",
  "subtle",
  "taffy",
  "time",
  "tinytemplate",
  "toml",
  "toml_edit",
  "ttf_parser",
  "unicode_ident",
  "url",
  "uuid",
  "wasmparser",
  "winnow",
  "yaml_rust2",
  "zerocopy",
  "zeroize",
];

function parseArgs(argv) {
  let tier = "fast";
  let only = null;
  let profiles = null;
  let compareStdout = null; // null => suite default (on for rustc-ui, off for others)
  let refTarget = "native";
  let outDir = path.join(REPO_ROOT, "build", "oracle");
  let cargoMires = path.join(
    MIRES_ROOT,
    "target",
    "release",
    process.platform === "win32" ? "cargo-mires.exe" : "cargo-mires",
  );
  let verbose = false;

  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--tier" && i + 1 < argv.length) {
      tier = argv[++i];
    } else if (a.startsWith("--tier=")) {
      tier = a.slice("--tier=".length);
    } else if (a === "--only" && i + 1 < argv.length) {
      only = argv[++i].split(",").map((s) => s.trim()).filter(Boolean);
    } else if (a.startsWith("--only=")) {
      only = a.slice("--only=".length).split(",").map((s) => s.trim()).filter(Boolean);
    } else if (a === "--profiles" && i + 1 < argv.length) {
      profiles = argv[++i].split(",").map((s) => s.trim()).filter(Boolean);
    } else if (a.startsWith("--profiles=")) {
      profiles = a.slice("--profiles=".length).split(",").map((s) => s.trim()).filter(Boolean);
    } else if (a === "--compare-stdout") {
      compareStdout = true;
    } else if (a === "--no-compare-stdout") {
      compareStdout = false;
    } else if (a === "--ref-target" && i + 1 < argv.length) {
      refTarget = argv[++i].trim();
    } else if (a.startsWith("--ref-target=")) {
      refTarget = a.slice("--ref-target=".length).trim();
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
      console.log(`Usage: node oracle/run-oracle.mjs [OPTIONS]

Options:
  --tier <fast|full>         Oracle tier (default: fast)
  --only <s1,s2,...>         Subset of suites: ${ALL_SUITES.join(",")}
  --profiles <p1,p2,...>     Profiles: ${CANONICAL_PROFILES.join(", ")}
  --compare-stdout           Compare per-test stdout against reference oracle for all suites
                             (default: enabled for rustc-ui, opt-in for other suites)
  --no-compare-stdout        Disable per-test stdout comparison for all suites
  --ref-target <target>      Reference oracle target: ${VALID_REF_TARGETS.join("|")} (default: native)
  --out-dir <path>           Output directory (default: build/oracle)
  --cargo-mires <path>       Path to cargo-mires binary
  -v, --verbose              Stream full cargo-mires output
`);
      process.exit(0);
    } else {
      throw new Error(`Unknown argument: ${a}`);
    }
  }

  if (tier !== "fast" && tier !== "full") {
    throw new Error(`Invalid --tier '${tier}'; expected 'fast' or 'full'`);
  }
  if (!VALID_REF_TARGETS.includes(refTarget)) {
    throw new Error(
      `Invalid --ref-target '${refTarget}'; expected one of: ${VALID_REF_TARGETS.join(", ")}`,
    );
  }
  const selectedSuites = only ?? ALL_SUITES;
  for (const s of selectedSuites) {
    if (!ALL_SUITES.includes(s)) {
      throw new Error(`Unknown suite '${s}'; valid suites: ${ALL_SUITES.join(", ")}`);
    }
  }
  const rawProfiles =
    profiles ?? (tier === "full" ? [...CANONICAL_PROFILES] : ["dev"]);
  const selectedProfiles = [];
  for (const raw of rawProfiles) {
    const p = normalizeProfile(raw);
    if (!CANONICAL_PROFILES.includes(p)) {
      throw new Error(
        `Unsupported profile '${raw}'; expected one of: ${CANONICAL_PROFILES.join(", ")}`,
      );
    }
    if (!selectedProfiles.includes(p)) {
      selectedProfiles.push(p);
    }
  }

  return {
    tier,
    suites: selectedSuites,
    profiles: selectedProfiles,
    compareStdout,
    refTarget,
    outDir,
    cargoMires,
    verbose,
  };
}

function getRustcSysroot() {
  const res = spawnSync("rustc", ["--print", "sysroot"], {
    cwd: REPO_ROOT,
    encoding: "utf8",
  });
  if (res.status !== 0) {
    throw new Error(`rustc --print sysroot failed: ${res.stderr}`);
  }
  return res.stdout.trim();
}

function getRustcVersion() {
  const res = spawnSync("rustc", ["--version"], {
    cwd: REPO_ROOT,
    encoding: "utf8",
  });
  return res.status === 0 ? res.stdout.trim() : "unknown";
}

function getGitSha() {
  const res = spawnSync("git", ["rev-parse", "--short", "HEAD"], {
    cwd: REPO_ROOT,
    encoding: "utf8",
  });
  return res.status === 0 ? res.stdout.trim() : "unknown";
}

function symlinkUpstreamEntries(srcDir, dstSrcDir, skipNames = ["lib.rs"]) {
  fs.mkdirSync(dstSrcDir, { recursive: true });
  const skipSet = new Set(skipNames);
  for (const entry of fs.readdirSync(srcDir)) {
    if (skipSet.has(entry)) continue;
    const dst = path.join(dstSrcDir, entry);
    if (fs.existsSync(dst) || fs.lstatSync(dst, { throwIfNoEntry: false })) {
      fs.rmSync(dst, { recursive: true, force: true });
    }
    fs.symlinkSync(path.join(srcDir, entry), dst);
  }
}

/**
 * Gate specific `fn <name>` or `mod <name>` items in an ephemeral copy of an
 * upstream `$SYSROOT` source file by inserting `#[cfg(any())]` before their
 * attribute block. Never touches `$SYSROOT`; every gated item is tracked in
 * the suite's `skiplist.json` (`compile_skipped_tests`).
 */
function gateCompileSkippedItems(src, itemNames) {
  if (!itemNames || itemNames.length === 0) return src;
  const targetSet = new Set(itemNames);
  const lines = src.split("\n");
  const out = [];
  for (let i = 0; i < lines.length; i++) {
    const m = lines[i].match(
      /^(\s*)(?:pub(?:\([^)]*\))?\s+)?(?:const\s+)?(?:unsafe\s+)?(?:async\s+)?(?:fn|mod)\s+([A-Za-z_][A-Za-z0-9_]*)\b/,
    );
    if (m && targetSet.has(m[2])) {
      let insertIdx = out.length;
      let bracketDepth = 0;
      while (insertIdx > 0) {
        const prev = out[insertIdx - 1].trim();
        if (bracketDepth > 0) {
          for (const ch of prev) {
            if (ch === "]") bracketDepth++;
            else if (ch === "[") bracketDepth--;
          }
          insertIdx--;
          continue;
        }
        if (prev.startsWith("#[") || prev.startsWith("///")) {
          insertIdx--;
        } else if (prev.endsWith("]")) {
          for (const ch of prev) {
            if (ch === "]") bracketDepth++;
            else if (ch === "[") bracketDepth--;
          }
          insertIdx--;
        } else {
          break;
        }
      }
      out.splice(insertIdx, 0, `${m[1]}#[cfg(any())]`);
    }
    out.push(lines[i]);
  }
  return out.join("\n");
}

/**
 * Strip a top-level item (`fn <name>` etc.) and its immediately preceding
 * attributes/doc comments from an upstream module source string.
 */
function stripTopLevelFn(src, fnName) {
  return replaceTopLevelBlock(
    src,
    new RegExp(
      `^\\s*(?:pub(?:\\([^)]*\\))?\\s+)?(?:const\\s+)?(?:unsafe\\s+)?(?:async\\s+)?fn\\s+${fnName}\\b`,
    ),
    null,
  );
}

/**
 * Replace or strip a brace-delimited top-level Rust block (fn/impl/mod) whose
 * header line matches `headerRegex`, along with any immediately attached
 * attributes/doc comments. Only applied to ephemeral generated harnesses in
 * `target/oracle-work/`; upstream `$SYSROOT` files are never modified.
 */
function replaceTopLevelBlock(src, headerRegex, replacement) {
  const lines = src.split("\n");
  const out = [];
  let i = 0;
  while (i < lines.length) {
    if (headerRegex.test(lines[i])) {
      while (out.length > 0) {
        const prev = out[out.length - 1].trim();
        if (prev.startsWith("#[") || prev.startsWith("///")) {
          out.pop();
        } else {
          break;
        }
      }
      let depth = 0;
      let sawBrace = false;
      while (i < lines.length) {
        for (const ch of lines[i]) {
          if (ch === "{") {
            depth++;
            sawBrace = true;
          } else if (ch === "}") {
            depth--;
          }
        }
        i++;
        if (sawBrace && depth <= 0) break;
      }
      if (replacement !== null && replacement !== undefined) {
        out.push(replacement);
      }
      continue;
    }
    out.push(lines[i]);
    i++;
  }
  return out.join("\n");
}

/**
 * Materialize minimal, deterministic, `#![forbid(unsafe_code)]` `rand` and
 * `rand_xorshift` dev-dependency stubs under `target/oracle-work/` so upstream
 * stdlib tests (`coretests`, `alloctests`, `alloc-internal`, `std-tests`) run
 * identically under native rustc and Mires with zero network access.
 */
function ensureOracleRandStubs(workDir) {
  const randDir = path.join(workDir, "oracle-rand-stub");
  const xorshiftDir = path.join(workDir, "oracle-rand-xorshift-stub");

  fs.mkdirSync(path.join(randDir, "src"), { recursive: true });
  fs.writeFileSync(
    path.join(randDir, "Cargo.toml"),
    `[package]
name = "rand"
version = "0.9.0"
edition = "2021"
`,
  );
  fs.writeFileSync(
    path.join(randDir, "src", "lib.rs"),
    `#![forbid(unsafe_code)]
#![allow(dead_code, unused)]

use core::marker::PhantomData;
use core::ops::{Range, RangeInclusive};

pub trait RngCore {
    fn next_u32(&mut self) -> u32;
    fn next_u64(&mut self) -> u64 {
        let lo = u64::from(self.next_u32());
        let hi = u64::from(self.next_u32());
        (hi << 32) | lo
    }
    fn fill_bytes(&mut self, dest: &mut [u8]) {
        let mut i = 0;
        while i < dest.len() {
            let v = self.next_u64().to_le_bytes();
            let take = (dest.len() - i).min(8);
            dest[i..i + take].copy_from_slice(&v[..take]);
            i += take;
        }
    }
}

pub trait SeedableRng: Sized {
    type Seed: Default + AsMut<[u8]>;
    fn from_seed(seed: Self::Seed) -> Self;
    fn seed_from_u64(mut state: u64) -> Self {
        let mut seed = Self::Seed::default();
        let bytes = seed.as_mut();
        let mut i = 0;
        while i < bytes.len() {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            let chunk = z.to_le_bytes();
            let take = (bytes.len() - i).min(8);
            bytes[i..i + take].copy_from_slice(&chunk[..take]);
            i += take;
        }
        Self::from_seed(seed)
    }
}

pub mod distr {
    use super::*;

    pub trait Distribution<T> {
        fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> T;
    }

    #[derive(Clone, Copy, Debug)]
    pub struct StandardUniform;

    impl Distribution<bool> for StandardUniform {
        fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> bool {
            (rng.next_u32() & 1) != 0
        }
    }
    impl Distribution<u8> for StandardUniform {
        fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> u8 {
            rng.next_u32() as u8
        }
    }
    impl Distribution<u16> for StandardUniform {
        fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> u16 {
            rng.next_u32() as u16
        }
    }
    impl Distribution<u32> for StandardUniform {
        fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> u32 {
            rng.next_u32()
        }
    }
    impl Distribution<u64> for StandardUniform {
        fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> u64 {
            rng.next_u64()
        }
    }
    impl Distribution<usize> for StandardUniform {
        fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> usize {
            rng.next_u64() as usize
        }
    }
    impl Distribution<i8> for StandardUniform {
        fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> i8 {
            rng.next_u32() as i8
        }
    }
    impl Distribution<i16> for StandardUniform {
        fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> i16 {
            rng.next_u32() as i16
        }
    }
    impl Distribution<i32> for StandardUniform {
        fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> i32 {
            rng.next_u32() as i32
        }
    }
    impl Distribution<i64> for StandardUniform {
        fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> i64 {
            rng.next_u64() as i64
        }
    }
    impl Distribution<isize> for StandardUniform {
        fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> isize {
            rng.next_u64() as isize
        }
    }
    impl Distribution<f64> for StandardUniform {
        fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> f64 {
            let bits = rng.next_u64() >> 11;
            (bits as f64) * (1.0 / ((1u64 << 53) as f64))
        }
    }
    impl Distribution<f32> for StandardUniform {
        fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> f32 {
            let bits = rng.next_u32() >> 8;
            (bits as f32) * (1.0 / ((1u32 << 24) as f32))
        }
    }

    #[derive(Clone, Copy, Debug)]
    pub struct Uniform<T> {
        low: i128,
        span: u128,
        _marker: PhantomData<T>,
    }

    impl TryFrom<Range<i32>> for Uniform<i32> {
        type Error = &'static str;
        fn try_from(r: Range<i32>) -> Result<Self, Self::Error> {
            if r.start >= r.end {
                return Err("empty range");
            }
            Ok(Self {
                low: i128::from(r.start),
                span: (i128::from(r.end) - i128::from(r.start)) as u128,
                _marker: PhantomData,
            })
        }
    }

    impl TryFrom<RangeInclusive<i32>> for Uniform<i32> {
        type Error = &'static str;
        fn try_from(r: RangeInclusive<i32>) -> Result<Self, Self::Error> {
            let (s, e) = (*r.start(), *r.end());
            if s > e {
                return Err("empty range");
            }
            Ok(Self {
                low: i128::from(s),
                span: (i128::from(e) - i128::from(s) + 1) as u128,
                _marker: PhantomData,
            })
        }
    }

    impl Distribution<i32> for Uniform<i32> {
        fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> i32 {
            let offset = u128::from(rng.next_u64()) % self.span;
            (self.low + (offset as i128)) as i32
        }
    }

    impl TryFrom<Range<usize>> for Uniform<usize> {
        type Error = &'static str;
        fn try_from(r: Range<usize>) -> Result<Self, Self::Error> {
            if r.start >= r.end {
                return Err("empty range");
            }
            Ok(Self {
                low: r.start as i128,
                span: (r.end - r.start) as u128,
                _marker: PhantomData,
            })
        }
    }

    impl Distribution<usize> for Uniform<usize> {
        fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> usize {
            let offset = u128::from(rng.next_u64()) % self.span;
            (self.low + (offset as i128)) as usize
        }
    }
}

pub struct SampleIter<R, D, T> {
    rng: R,
    distr: D,
    _marker: PhantomData<T>,
}

impl<R: Rng, D: distr::Distribution<T>, T> Iterator for SampleIter<R, D, T> {
    type Item = T;
    fn next(&mut self) -> Option<T> {
        Some(self.distr.sample(&mut self.rng))
    }
}

pub trait Rng: RngCore {
    fn random<T>(&mut self) -> T
    where
        distr::StandardUniform: distr::Distribution<T>,
    {
        distr::Distribution::sample(&distr::StandardUniform, self)
    }

    fn r#gen<T>(&mut self) -> T
    where
        distr::StandardUniform: distr::Distribution<T>,
    {
        self.random()
    }

    fn random_iter<T>(self) -> SampleIter<Self, distr::StandardUniform, T>
    where
        Self: Sized,
        distr::StandardUniform: distr::Distribution<T>,
    {
        SampleIter {
            rng: self,
            distr: distr::StandardUniform,
            _marker: PhantomData,
        }
    }

    fn sample<T, D: distr::Distribution<T>>(&mut self, distr: D) -> T {
        distr.sample(self)
    }

    fn sample_iter<T, D: distr::Distribution<T>>(self, distr: D) -> SampleIter<Self, D, T>
    where
        Self: Sized,
    {
        SampleIter {
            rng: self,
            distr,
            _marker: PhantomData,
        }
    }

    fn gen_range<T, R>(&mut self, range: R) -> T
    where
        distr::Uniform<T>: TryFrom<R> + distr::Distribution<T>,
    {
        let u = distr::Uniform::<T>::try_from(range)
            .ok()
            .expect("cannot sample empty range");
        distr::Distribution::sample(&u, self)
    }

    fn random_range<T, R>(&mut self, range: R) -> T
    where
        distr::Uniform<T>: TryFrom<R> + distr::Distribution<T>,
    {
        self.gen_range(range)
    }
}

impl<T: RngCore + ?Sized> Rng for T {}

pub mod seq {
    use super::Rng;

    pub trait IndexedRandom {
        type Output;
        fn choose<R: Rng + ?Sized>(&self, rng: &mut R) -> Option<&Self::Output>;
    }

    impl<T> IndexedRandom for [T] {
        type Output = T;
        fn choose<R: Rng + ?Sized>(&self, rng: &mut R) -> Option<&T> {
            if self.is_empty() {
                None
            } else {
                let idx = (rng.next_u64() as usize) % self.len();
                Some(&self[idx])
            }
        }
    }

    pub trait SliceRandom {
        fn shuffle<R: Rng + ?Sized>(&mut self, rng: &mut R);
    }

    impl<T> SliceRandom for [T] {
        fn shuffle<R: Rng + ?Sized>(&mut self, rng: &mut R) {
            for i in (1..self.len()).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                self.swap(i, j);
            }
        }
    }
}

pub struct StubRng(u64);

impl StubRng {
    pub fn new() -> Self {
        Self(0x1234_5678_9abc_def0)
    }
}

impl Default for StubRng {
    fn default() -> Self {
        Self::new()
    }
}

impl RngCore for StubRng {
    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

pub mod prelude {
    pub use crate::distr::Distribution;
    pub use crate::seq::{IndexedRandom, SliceRandom};
    pub use crate::{Rng, RngCore, SeedableRng};
}
`,
  );

  fs.mkdirSync(path.join(xorshiftDir, "src"), { recursive: true });
  fs.writeFileSync(
    path.join(xorshiftDir, "Cargo.toml"),
    `[package]
name = "rand_xorshift"
version = "0.4.0"
edition = "2021"

[dependencies]
rand = { path = "../oracle-rand-stub" }
`,
  );
  fs.writeFileSync(
    path.join(xorshiftDir, "src", "lib.rs"),
    `#![forbid(unsafe_code)]
#![allow(dead_code, unused)]

use rand::{RngCore, SeedableRng};

#[derive(Clone, Debug)]
pub struct XorShiftRng {
    x: u32,
    y: u32,
    z: u32,
    w: u32,
}

impl SeedableRng for XorShiftRng {
    type Seed = [u8; 16];

    fn from_seed(seed: [u8; 16]) -> Self {
        let mut x = u32::from_le_bytes([seed[0], seed[1], seed[2], seed[3]]);
        let mut y = u32::from_le_bytes([seed[4], seed[5], seed[6], seed[7]]);
        let mut z = u32::from_le_bytes([seed[8], seed[9], seed[10], seed[11]]);
        let mut w = u32::from_le_bytes([seed[12], seed[13], seed[14], seed[15]]);
        if (x | y | z | w) == 0 {
            x = 0x193a_6754;
            y = 0xa8a7_d469;
            z = 0x9783_0e05;
            w = 0x113b_a7bb;
        }
        Self { x, y, z, w }
    }
}

impl RngCore for XorShiftRng {
    fn next_u32(&mut self) -> u32 {
        let t = self.x ^ (self.x << 11);
        self.x = self.y;
        self.y = self.z;
        self.z = self.w;
        self.w = (self.w ^ (self.w >> 19)) ^ (t ^ (t >> 8));
        self.w
    }
}
`,
  );

  return { randDir, xorshiftDir };
}

function splitRustCrateAttrs(src, strippedFeatures) {
  const lines = src.split("\n");
  const hoisted = [];
  const body = [];
  let inAttr = false;
  let attrBuf = [];
  let bracketDepth = 0;

  const flushAttr = () => {
    const joined = attrBuf.join("\n");
    const trimmed = joined.trim();
    let skip = false;
    for (const feat of strippedFeatures) {
      if (trimmed.includes(`feature(${feat})`)) {
        skip = true;
        break;
      }
    }
    if (!skip) {
      if (
        /^#!\[(?:feature|cfg_attr|register_tool)\b/.test(trimmed)
      ) {
        hoisted.push(joined);
      } else if (/^#!\[allow\b/.test(trimmed)) {
        // Keep `#![allow(...)]` inside the module body so deny-by-default lints
        // like `undropped_manually_drops` stay suppressed.
        body.push(joined);
      }
      // Drop `#![deny(...)]` and `#![expect(...)]` since every generated shard
      // starts with `#![allow(warnings)]`.
    }
    attrBuf = [];
  };

  for (const line of lines) {
    if (inAttr) {
      attrBuf.push(line);
      for (const ch of line) {
        if (ch === "[") bracketDepth++;
        else if (ch === "]") bracketDepth--;
      }
      if (bracketDepth <= 0) {
        inAttr = false;
        bracketDepth = 0;
        flushAttr();
      }
      continue;
    }
    if (/^\s*#!\[/.test(line)) {
      attrBuf.push(line);
      bracketDepth = 0;
      for (const ch of line) {
        if (ch === "[") bracketDepth++;
        else if (ch === "]") bracketDepth--;
      }
      if (bracketDepth <= 0) {
        bracketDepth = 0;
        flushAttr();
      } else {
        inAttr = true;
      }
      continue;
    }
    body.push(line);
  }
  if (attrBuf.length > 0) flushAttr();
  return { hoisted, body: body.join("\n") };
}

function generateCoretestsHarnessV2(
  workDir,
  upstreamTestsDir,
  skiplist,
  tier,
  profile,
  refTarget = "native",
) {
  const isRelease = profile === "release-size" || profile === "release-speed";
  const isReleaseSpeed = profile === "release-speed";
  const pkgDir = path.join(workDir, `coretests-${tier}-${profile}`);
  ensureOracleRandStubs(workDir);
  fs.rmSync(pkgDir, { recursive: true, force: true });
  fs.mkdirSync(path.join(pkgDir, "src"), { recursive: true });
  fs.mkdirSync(path.join(pkgDir, "tests"), { recursive: true });
  fs.writeFileSync(
    path.join(pkgDir, "Cargo.toml"),
    `[workspace]\n[package]\nname = "mires_oracle_coretests"\nversion = "0.1.0"\nedition = "${skiplist.edition}"\n\n[dev-dependencies]\nrand = { path = "../oracle-rand-stub" }\nrand_xorshift = { path = "../oracle-rand-xorshift-stub" }\n`,
  );
  fs.writeFileSync(path.join(pkgDir, "src", "lib.rs"), "");
  if (fs.existsSync(path.join(upstreamTestsDir, "common"))) {
    fs.symlinkSync(
      path.join(upstreamTestsDir, "common"),
      path.join(pkgDir, "tests", "common"),
    );
  }

  const stripped = new Set(skiplist.stripped_features.map((f) => f.feature));
  const compileSkippedTests = {
    ...(skiplist.compile_skipped_tests ?? {}),
    ...(isRelease ? (skiplist.release_compile_skipped_tests ?? {}) : {}),
  };
  const compileSkippedHelpers = skiplist.compile_skipped_helpers ?? {};
  const compileSkippedByMod = new Map();
  const compileSkippedNumFloats = [];
  const compileSkippedNumFloatsConst = [];
  const compileSkippedNumFlt2dec = [];
  for (const entryKey of [
    ...Object.keys(compileSkippedTests),
    ...Object.keys(compileSkippedHelpers),
  ]) {
    if (entryKey.startsWith("num::floats::")) {
      const rest = entryKey.slice("num::floats::".length);
      if (rest.endsWith("::const_")) {
        compileSkippedNumFloatsConst.push(rest.slice(0, -"::const_".length));
      } else if (rest !== "test_f16" && rest !== "test_f128") {
        compileSkippedNumFloats.push(rest);
      }
      continue;
    }
    if (entryKey.startsWith("num::flt2dec::")) {
      compileSkippedNumFlt2dec.push(entryKey.slice("num::flt2dec::".length));
      continue;
    }
    const idx = entryKey.indexOf("::");
    if (idx === -1) continue;
    const modName = entryKey.slice(0, idx);
    const itemName = entryKey.slice(idx + 2);
    if (!compileSkippedByMod.has(modName)) compileSkippedByMod.set(modName, []);
    compileSkippedByMod.get(modName).push(itemName);
  }

  function patchNumFloatsSource(raw) {
    let out = raw;
    if (compileSkippedHelpers["num::floats::test_f16"]) {
      out = out.replace(/fn test_f16\(\)/g, "#[cfg(any())]\n            fn test_f16()");
    }
    if (compileSkippedHelpers["num::floats::test_f128"]) {
      out = out.replace(/fn test_f128\(\)/g, "#[cfg(any())]\n            fn test_f128()");
    }
    for (const skipName of compileSkippedNumFloats) {
      out = out.replace(
        new RegExp(`float_test!\\s*\\{\\s*name:\\s*${skipName},[\\s\\S]*?\\n\\}`),
        `// compile-skipped: num::floats::${skipName}`,
      );
    }
    for (const constSkipName of compileSkippedNumFloatsConst) {
      out = out.replace(
        new RegExp(`(name:\\s*${constSkipName},\\s*attrs:\\s*\\{)`),
        "$1\n        const: #[cfg(false)],",
      );
    }
    return out;
  }

  const releaseSkipped = new Set([
    ...Object.keys(skiplist.release_skipped_modules ?? {}),
    ...(isReleaseSpeed ? Object.keys(skiplist.release_speed_skipped_modules ?? {}) : []),
  ]);
  const rawTopMods =
    tier === "fast" ? skiplist.fast_tier_modules : skiplist.enabled_top_level_modules;
  const resolvedTopMods = [];
  let movedNonzeroToNum = false;
  for (const rawMod of rawTopMods) {
    if (isRelease && releaseSkipped.has(rawMod)) continue;
    if (rawMod === "bstr" && !fs.existsSync(path.join(upstreamTestsDir, "bstr.rs")) && fs.existsSync(path.join(upstreamTestsDir, "byte_str.rs"))) {
      resolvedTopMods.push("byte_str");
      continue;
    }
    if (rawMod === "nonzero" && !fs.existsSync(path.join(upstreamTestsDir, "nonzero.rs")) && !fs.existsSync(path.join(upstreamTestsDir, "nonzero"))) {
      movedNonzeroToNum = true;
      continue;
    }
    const filePath = path.join(upstreamTestsDir, `${rawMod}.rs`);
    const dirMainPath = path.join(upstreamTestsDir, rawMod, "main.rs");
    if (fs.existsSync(filePath) || fs.existsSync(dirMainPath)) {
      resolvedTopMods.push(rawMod);
    }
  }

  // `any::dyn_type_name` checks `type_name` against crate name `any`, so keep
  // `any` as its own standalone integration test `tests/any.rs`.
  const hasAny = resolvedTopMods.includes("any");
  const topMods = resolvedTopMods.filter((m) => m !== "any");
  if (hasAny) {
    const anyRaw = fs.readFileSync(path.join(upstreamTestsDir, "any.rs"), "utf8");
    fs.writeFileSync(path.join(pkgDir, "tests", "any.rs"), `#![allow(warnings)]\n${anyRaw}`);
  }

  function writeModShard(shardName, mods, extraSnippets = []) {
    const shardDir = path.join(pkgDir, "tests", shardName);
    fs.mkdirSync(shardDir, { recursive: true });
    const hoistedSet = new Set();
    const modDecls = [];
    for (const m of mods) {
      const filePath = path.join(upstreamTestsDir, `${m}.rs`);
      const dirPath = path.join(upstreamTestsDir, m);
      const dirMainPath = path.join(dirPath, "main.rs");
      if (fs.existsSync(filePath)) {
        let raw = fs.readFileSync(filePath, "utf8");
        const { hoisted, body } = splitRustCrateAttrs(raw, stripped);
        for (const h of hoisted) hoistedSet.add(h);
        let patched = compileSkippedByMod.has(m)
          ? gateCompileSkippedItems(body, compileSkippedByMod.get(m))
          : body;
        fs.writeFileSync(path.join(shardDir, `${m}.rs`), patched);
        if (m === "slice" && fs.existsSync(path.join(upstreamTestsDir, "common"))) {
          fs.mkdirSync(path.join(shardDir, "slice"), { recursive: true });
          fs.symlinkSync(
            path.join(upstreamTestsDir, "common"),
            path.join(shardDir, "slice", "common"),
          );
        }
        modDecls.push(`mod ${m};`);
      } else if (fs.existsSync(dirMainPath)) {
        const dstModDir = path.join(shardDir, m);
        symlinkUpstreamEntries(dirPath, dstModDir, ["main.rs"]);
        let raw = fs.readFileSync(dirMainPath, "utf8");
        const { hoisted, body } = splitRustCrateAttrs(raw, stripped);
        for (const h of hoisted) hoistedSet.add(h);
        let patched = compileSkippedByMod.has(m)
          ? gateCompileSkippedItems(body, compileSkippedByMod.get(m))
          : body;
        fs.writeFileSync(path.join(dstModDir, "mod.rs"), patched);
        modDecls.push(`mod ${m};`);
      }
    }
    for (const extra of extraSnippets) {
      for (const h of extra.hoisted ?? []) hoistedSet.add(h);
      modDecls.push(extra.code);
    }
    const header = ["#![allow(warnings)]", ...hoistedSet].join("\n");
    fs.writeFileSync(
      path.join(shardDir, "main.rs"),
      `${header}\n\n${modDecls.join("\n")}\n`,
    );
  }

  // Prepare `fmt` inline root snippet (and submodules for full tier).
  const fmtMainRaw = fs.readFileSync(path.join(upstreamTestsDir, "fmt", "main.rs"), "utf8");
  const fmtSplit = splitRustCrateAttrs(fmtMainRaw, stripped);
  const fmtInlineBody = gateCompileSkippedItems(
    fmtSplit.body.replace(/^\s*mod\s+[a-z0-9_]+;\s*$/gm, ""),
    compileSkippedByMod.get("fmt") ?? [],
  );

  // Prepare `num` crate-root header, helpers, and inline tests from `tests/num/main.rs`.
  const upstreamNumDir = path.join(upstreamTestsDir, "num");
  const numMainRaw = fs.readFileSync(path.join(upstreamNumDir, "main.rs"), "utf8");
  const numSplit = splitRustCrateAttrs(numMainRaw, stripped);
  const numHeader = ["#![allow(warnings)]", ...numSplit.hoisted].join("\n");
  const firstNumTestIdx = numSplit.body.indexOf("#[test]");
  const numPreambleRaw =
    firstNumTestIdx >= 0 ? numSplit.body.slice(0, firstNumTestIdx) : numSplit.body;
  const numInlineTests = gateCompileSkippedItems(
    firstNumTestIdx >= 0 ? numSplit.body.slice(firstNumTestIdx) : "",
    compileSkippedByMod.get("num") ?? [],
  );
  // Keep `use`s, `mod common`, `int_macros`, `uint_macros`, `macro_rules!`, and
  // helper fns (`test_num`, `test_parse`), stripping submodule `mod <name>;` lines
  // and `use floats::{...};` so each num shard declares only its own submodules.
  const keepNumModDecls = new Set(["common", "int_macros", "uint_macros"]);
  const numPreambleLines = [];
  const rawPreambleLines = numPreambleRaw.split("\n");
  for (let i = 0; i < rawPreambleLines.length; i++) {
    const line = rawPreambleLines[i];
    const modMatch = line.match(/^\s*mod\s+([a-z0-9_]+);\s*$/);
    if (modMatch && !keepNumModDecls.has(modMatch[1])) {
      // Also drop an immediately preceding `#[cfg(...)]` guard for skipped mods like `ppcf128`.
      if (numPreambleLines.length > 0 && /^\s*#\[cfg\(/.test(numPreambleLines[numPreambleLines.length - 1])) {
        numPreambleLines.pop();
      }
      continue;
    }
    if (/^\s*use\s+floats::\{[^}]*\};\s*$/.test(line)) {
      continue;
    }
    numPreambleLines.push(line);
  }
  const numHelpersPreamble = numPreambleLines.join("\n");

  function writeNumShard(shardName, body, options = {}) {
    const shardDir = path.join(pkgDir, "tests", shardName);
    const numSkip = ["main.rs"];
    if (options.patchNumFloats) numSkip.push("floats.rs");
    if (options.patchNumFlt2dec) numSkip.push("flt2dec");
    symlinkUpstreamEntries(upstreamNumDir, shardDir, numSkip);
    if (options.patchNumFloats) {
      const raw = fs.readFileSync(path.join(upstreamNumDir, "floats.rs"), "utf8");
      fs.writeFileSync(path.join(shardDir, "floats.rs"), patchNumFloatsSource(raw));
    }
    if (options.patchNumFlt2dec) {
      const upstreamFlt2dec = path.join(upstreamNumDir, "flt2dec");
      const shardFlt2dec = path.join(shardDir, "flt2dec");
      symlinkUpstreamEntries(upstreamFlt2dec, shardFlt2dec, ["mod.rs"]);
      const raw = fs.readFileSync(path.join(upstreamFlt2dec, "mod.rs"), "utf8");
      const gated = gateCompileSkippedItems(raw, compileSkippedNumFlt2dec);
      fs.writeFileSync(path.join(shardFlt2dec, "mod.rs"), gated);
    }
    fs.writeFileSync(
      path.join(shardDir, "main.rs"),
      `${numHeader}\n\n${numHelpersPreamble}\n\n${body}\n`,
    );
  }

  function writeNumSubmoduleShards(skipNumBulk) {
    const numBase = [...(skiplist.enabled_submodules.num ?? [])];
    if (
      movedNonzeroToNum &&
      !numBase.includes("nonzero") &&
      fs.existsSync(path.join(upstreamNumDir, "nonzero.rs"))
    ) {
      numBase.push("nonzero");
    }
    const numAll = numBase.filter(
      (s) =>
        !(isRelease && releaseSkipped.has(`num::${s}`)) &&
        (fs.existsSync(path.join(upstreamNumDir, `${s}.rs`)) ||
          fs.existsSync(path.join(upstreamNumDir, s))),
    );
    const floatSpecial = new Set([
      "floats",
      "float_ieee754_flt2dec_dec2flt",
      "clamp_magnitude",
      "dec2flt",
      "flt2dec",
    ]);
    const uintSubs = numAll.filter((s) => /^u\d+$/.test(s));
    const intSubs = numAll.filter((s) => /^i\d+$/.test(s));
    const castSubs = numAll.filter((s) => s === "cast");
    const hasFloats = numAll.includes("floats");
    const hasIeee754 = numAll.includes("float_ieee754_flt2dec_dec2flt");
    const hasClampMag = numAll.includes("clamp_magnitude");
    const hasDec2flt = numAll.includes("dec2flt");
    const hasFlt2dec = numAll.includes("flt2dec");
    const miscSubs = numAll.filter(
      (s) =>
        !/^u\d+$/.test(s) &&
        !/^i\d+$/.test(s) &&
        s !== "cast" &&
        !floatSpecial.has(s),
    );

    if (!skipNumBulk && uintSubs.length) {
      writeNumShard(
        "core_num_uint",
        uintSubs.map((s) => `mod ${s};`).join("\n"),
      );
    }
    if (!skipNumBulk && intSubs.length) {
      writeNumShard(
        "core_num_int",
        intSubs.map((s) => `mod ${s};`).join("\n"),
      );
    }
    if (castSubs.length) {
      writeNumShard("core_num_cast", castSubs.map((s) => `mod ${s};`).join("\n"));
    }
    if (hasFloats || hasIeee754 || hasClampMag) {
      const lines = ["mod floats;", "use floats::{assert_biteq, float_test};"];
      if (hasIeee754) lines.push("mod float_ieee754_flt2dec_dec2flt;");
      if (hasClampMag) lines.push("mod clamp_magnitude;");
      writeNumShard("core_num_floats", lines.join("\n"), { patchNumFloats: true });
    }
    if (hasDec2flt) {
      writeNumShard("core_num_dec2flt", "mod dec2flt;");
    }
    if (hasFlt2dec) {
      writeNumShard("core_num_flt2dec", "mod flt2dec;", { patchNumFlt2dec: true });
    }
    if (!skipNumBulk && miscSubs.length) {
      writeNumShard("core_num_misc", miscSubs.map((s) => `mod ${s};`).join("\n"));
    }
  }

  const includeFmtRootInFast = Boolean(skiplist.fast_tier_include_fmt_root);
  const includeNumRootInFast = Boolean(skiplist.fast_tier_include_num_root);

  if (tier === "fast") {
    const extras = includeFmtRootInFast
      ? [{ hoisted: fmtSplit.hoisted, code: `mod fmt {\n${fmtInlineBody}\n}` }]
      : [];
    writeModShard("core_fast", topMods, extras);
    if (includeNumRootInFast) {
      const numFastBody = movedNonzeroToNum
        ? `mod nonzero;\n${numInlineTests}`
        : numInlineTests;
      writeNumShard("core_num_root", numFastBody);
    }
  } else if (isRelease) {
    const chunkSize = 4;
    for (let i = 0; i < topMods.length; i += chunkSize) {
      const chunk = topMods.slice(i, i + chunkSize);
      writeModShard(`core_top_${Math.floor(i / chunkSize)}`, chunk);
    }

    const fmtSubs = (skiplist.enabled_submodules.fmt ?? []).filter(
      (sub) => !releaseSkipped.has(`fmt::${sub}`),
    );
    for (const sub of fmtSubs) {
      const shardDir = path.join(pkgDir, "tests", `core_fmt_${sub}`);
      fs.mkdirSync(path.join(shardDir, "fmt"), { recursive: true });
      fs.symlinkSync(
        path.join(upstreamTestsDir, "fmt", `${sub}.rs`),
        path.join(shardDir, "fmt", `${sub}.rs`),
      );
      fs.writeFileSync(
        path.join(shardDir, "main.rs"),
        `${["#![allow(warnings)]", ...fmtSplit.hoisted].join("\n")}\n\nmod fmt {\n    mod ${sub};\n}\n`,
      );
    }
    if (!releaseSkipped.has("fmt::root")) {
      writeModShard("core_fmt_root", [], [
        { hoisted: fmtSplit.hoisted, code: `mod fmt {\n${fmtInlineBody}\n}` },
      ]);
    }

    if (!releaseSkipped.has("num::root")) {
      writeNumShard("core_num_root", numInlineTests);
    }
    writeNumSubmoduleShards(releaseSkipped.has("num::int_and_uint_suites"));

    const iterCfg = skiplist.enabled_submodules.iter;
    if (iterCfg) {
      const iterMainRaw = fs.readFileSync(
        path.join(upstreamTestsDir, "iter", "main.rs"),
        "utf8",
      );
      const iterSplit = splitRustCrateAttrs(iterMainRaw, stripped);
      const iterHeader = ["#![allow(warnings)]", ...iterSplit.hoisted].join("\n");
      const iterRootAndRange = iterSplit.body
        .replace(/^\s*mod\s+adapters;\s*$/gm, "")
        .replace(/^\s*mod\s+traits;\s*$/gm, "");
      const rangeDir = path.join(pkgDir, "tests", "core_iter_range");
      symlinkUpstreamEntries(
        path.join(upstreamTestsDir, "iter"),
        path.join(rangeDir, "iter"),
        ["main.rs"],
      );
      fs.writeFileSync(
        path.join(rangeDir, "main.rs"),
        `${iterHeader}\n\nmod iter {\n${iterRootAndRange}\n}\n`,
      );

      const traitsDir = path.join(pkgDir, "tests", "core_iter_traits");
      symlinkUpstreamEntries(
        path.join(upstreamTestsDir, "iter"),
        path.join(traitsDir, "iter"),
        ["main.rs"],
      );
      const releaseIterTraits = (iterCfg.enabled_traits ?? [])
        .map((t) => `mod ${t};`)
        .join(" ");
      fs.writeFileSync(
        path.join(traitsDir, "main.rs"),
        `${iterHeader}\n\nmod iter {\n    mod traits { ${releaseIterTraits} }\n}\n`,
      );

      if (!releaseSkipped.has("iter::adapters")) {
        const adaptersDir = path.join(pkgDir, "tests", "core_iter_adapters");
        symlinkUpstreamEntries(
          path.join(upstreamTestsDir, "iter"),
          path.join(adaptersDir, "iter"),
          ["main.rs"],
        );
        let iterAdaptersSrc = fs.readFileSync(
          path.join(upstreamTestsDir, "iter", "adapters", "mod.rs"),
          "utf8",
        );
        for (const excl of iterCfg.excluded_adapters ?? []) {
          iterAdaptersSrc = iterAdaptersSrc.replace(`mod ${excl};`, "");
        }
        fs.writeFileSync(
          path.join(adaptersDir, "main.rs"),
          `${iterHeader}\n\nmod iter {\n    use core::iter::*;\n    pub fn is_trusted_len<I: TrustedLen>(_: I) {}\n    mod adapters {\n${iterAdaptersSrc}\n    }\n}\n`,
        );
      }
    }
  } else {
    // Full dev tier: compile & run ALL enabled top-level + fmt/num/iter modules!
    const fmtExtras = [];
    if (skiplist.enabled_submodules.fmt?.length) {
      fmtExtras.push({
        hoisted: fmtSplit.hoisted,
        code:
          "mod fmt {\n" +
          skiplist.enabled_submodules.fmt.map((sub) => `    mod ${sub};`).join("\n") +
          "\n" +
          fmtInlineBody +
          "\n}",
      });
    }
    writeModShard("coretests", topMods, fmtExtras);
    if (skiplist.enabled_submodules.fmt?.length) {
      symlinkUpstreamEntries(
        path.join(upstreamTestsDir, "fmt"),
        path.join(pkgDir, "tests", "coretests", "fmt"),
        ["main.rs"],
      );
    }

    writeNumShard("core_num_root", numInlineTests);
    writeNumSubmoduleShards(false);

    const iterCfg = skiplist.enabled_submodules.iter;
    if (iterCfg) {
      const iterMainRaw = fs.readFileSync(
        path.join(upstreamTestsDir, "iter", "main.rs"),
        "utf8",
      );
      const iterSplit = splitRustCrateAttrs(iterMainRaw, stripped);
      const iterHeader = ["#![allow(warnings)]", ...iterSplit.hoisted].join("\n");
      let iterAdaptersSrc = fs.readFileSync(
        path.join(upstreamTestsDir, "iter", "adapters", "mod.rs"),
        "utf8",
      );
      for (const excl of iterCfg.excluded_adapters ?? []) {
        iterAdaptersSrc = iterAdaptersSrc.replace(`mod ${excl};`, "");
      }
      const traitMods = (iterCfg.enabled_traits ?? []).map((t) => `mod ${t};`).join(" ");
      const patchedIter = iterSplit.body
        .replace(/^\s*mod\s+traits;\s*$/m, `mod traits { ${traitMods} }`)
        .replace(/^\s*mod\s+adapters;\s*$/m, `mod adapters {\n${iterAdaptersSrc}\n}`);
      const iterDir = path.join(pkgDir, "tests", "core_iter");
      symlinkUpstreamEntries(
        path.join(upstreamTestsDir, "iter"),
        path.join(iterDir, "iter"),
        ["main.rs"],
      );
      fs.writeFileSync(
        path.join(iterDir, "main.rs"),
        `${iterHeader}\n\nmod iter {\n${patchedIter}\n}\n`,
      );
    }
  }

  const activeModPrefixes = new Set(resolvedTopMods);
  if (tier === "full" || includeFmtRootInFast) activeModPrefixes.add("fmt");
  if (tier === "full" || includeNumRootInFast) activeModPrefixes.add("num");

  const is32BitRef = refTarget === "wasm32-wasip1" || refTarget === "i686";
  const baseSkippedTests = Object.entries(skiplist.skipped_tests)
    .filter(([, reason]) => !(is32BitRef && String(reason).includes("32-bit-only")))
    .map(([name]) => name);
  const allSkippedTests = [
    ...baseSkippedTests,
    ...(isRelease ? Object.keys(skiplist.release_skipped_tests ?? {}) : []),
    ...(isReleaseSpeed ? Object.keys(skiplist.release_speed_skipped_tests ?? {}) : []),
  ];
  const matchesFastTier = (t) =>
    [...activeModPrefixes].some((m) => {
      if (!t.startsWith(`${m}::`)) return false;
      if ((m === "fmt" || m === "num") && t.split("::").length > 2) return false;
      return true;
    });
  // `num` shards compile at crate root (matching upstream `tests/num/main.rs`),
  // so strip the leading `num::` prefix on `num::*` skip patterns while keeping
  // `<mod>::` intact for all other modules.
  const normalizeSkip = (t) => (t.startsWith("num::") ? t.slice("num::".length) : t);
  const skipTests = (
    tier === "fast" ? allSkippedTests.filter(matchesFastTier) : allSkippedTests
  ).map(normalizeSkip);
  const activeCompileSkippedCount = Object.keys(compileSkippedTests).filter((t) =>
    tier === "full" ? true : matchesFastTier(t),
  ).length;

  return {
    manifestPath: path.join(pkgDir, "Cargo.toml"),
    skipTests,
    skippedModulesCount:
      Object.keys(skiplist.skipped_modules).length +
      (isRelease ? releaseSkipped.size : 0),
    skippedTestsCount: skipTests.length + activeCompileSkippedCount,
    enabledModulesSummary:
      tier === "fast"
        ? `${resolvedTopMods.length} fast modules`
        : `${resolvedTopMods.length} top-level + fmt/num/iter submodules + inline root tests`,
  };
}

function generateCoretestsHarness(workDir, sysroot, tier, profile, refTarget = "native") {
  const skiplist = JSON.parse(
    fs.readFileSync(path.join(__dirname, "coretests", "skiplist.json"), "utf8"),
  );
  const upstreamTestsDir = path.join(
    sysroot,
    "lib",
    "rustlib",
    "src",
    "rust",
    "library",
    "coretests",
    "tests",
  );
  if (!fs.existsSync(upstreamTestsDir)) {
    throw new Error(
      `Upstream rust-src coretests not found at ${upstreamTestsDir}. Install component 'rust-src'.`,
    );
  }
  if (!fs.existsSync(path.join(upstreamTestsDir, "lib.rs"))) {
    return generateCoretestsHarnessV2(
      workDir,
      upstreamTestsDir,
      skiplist,
      tier,
      profile,
      refTarget,
    );
  }

  const isRelease = profile === "release-size" || profile === "release-speed";
  const isReleaseSpeed = profile === "release-speed";
  const pkgDir = path.join(workDir, `coretests-${tier}-${profile}`);
  ensureOracleRandStubs(workDir);
  fs.rmSync(pkgDir, { recursive: true, force: true });
  fs.mkdirSync(path.join(pkgDir, "src"), { recursive: true });
  fs.writeFileSync(
    path.join(pkgDir, "Cargo.toml"),
    `[workspace]\n[package]\nname = "mires_oracle_coretests"\nversion = "0.1.0"\nedition = "${skiplist.edition}"\n\n[target.'cfg(not(target_arch = "wasm32"))'.dev-dependencies]\nrand = { path = "../oracle-rand-stub" }\n`,
  );
  fs.writeFileSync(path.join(pkgDir, "src", "lib.rs"), "");

  const upstreamLib = fs.readFileSync(path.join(upstreamTestsDir, "lib.rs"), "utf8");
  const stripped = new Set(skiplist.stripped_features.map((f) => f.feature));
  const headerLines = ["#![allow(warnings)]"];
  for (const extra of skiplist.extra_features ?? []) {
    headerLines.push(`#![feature(${extra.feature})]`);
  }
  for (const line of upstreamLib.split("\n")) {
    if (line.startsWith("mod ")) break;
    let skipLine = false;
    for (const feat of stripped) {
      if (line.includes(`feature(${feat})`)) {
        skipLine = true;
        break;
      }
    }
    if (!skipLine) headerLines.push(line);
  }
  const nativeRandHelper = `\n#[cfg(not(target_arch = "wasm32"))]\n#[allow(dead_code)]\npub(crate) fn test_rng() -> rand::StubRng {\n    rand::StubRng::new()\n}\n`;
  const headerText = headerLines.join("\n") + nativeRandHelper + "\n";

  // Group compile-time skipped items by module so ephemeral copies can gate ONLY
  // those explicit skiplist entries without touching $SYSROOT.
  const compileSkippedTests = {
    ...(skiplist.compile_skipped_tests ?? {}),
    ...(isRelease ? (skiplist.release_compile_skipped_tests ?? {}) : {}),
  };
  const compileSkippedHelpers = skiplist.compile_skipped_helpers ?? {};
  const compileSkippedByMod = new Map();
  const compileSkippedNumFloats = [];
  const compileSkippedNumFloatsConst = [];
  const compileSkippedNumFlt2dec = [];
  for (const entryKey of [
    ...Object.keys(compileSkippedTests),
    ...Object.keys(compileSkippedHelpers),
  ]) {
    if (entryKey.startsWith("num::floats::")) {
      const rest = entryKey.slice("num::floats::".length);
      if (rest.endsWith("::const_")) {
        compileSkippedNumFloatsConst.push(rest.slice(0, -"::const_".length));
      } else if (rest !== "test_f16" && rest !== "test_f128") {
        compileSkippedNumFloats.push(rest);
      }
      continue;
    }
    if (entryKey.startsWith("num::flt2dec::")) {
      compileSkippedNumFlt2dec.push(entryKey.slice("num::flt2dec::".length));
      continue;
    }
    const idx = entryKey.indexOf("::");
    if (idx === -1) continue;
    const modName = entryKey.slice(0, idx);
    const itemName = entryKey.slice(idx + 2);
    if (!compileSkippedByMod.has(modName)) compileSkippedByMod.set(modName, []);
    compileSkippedByMod.get(modName).push(itemName);
  }

  function patchNumFloatsSource(raw) {
    let out = raw;
    if (compileSkippedHelpers["num::floats::test_f16"]) {
      out = out.replace(/fn test_f16\(\)/g, "#[cfg(any())]\n            fn test_f16()");
    }
    if (compileSkippedHelpers["num::floats::test_f128"]) {
      out = out.replace(/fn test_f128\(\)/g, "#[cfg(any())]\n            fn test_f128()");
    }
    for (const skipName of compileSkippedNumFloats) {
      out = out.replace(
        new RegExp(`float_test!\\s*\\{\\s*name:\\s*${skipName},[\\s\\S]*?\\n\\}`),
        `// compile-skipped: num::floats::${skipName}`,
      );
    }
    for (const constSkipName of compileSkippedNumFloatsConst) {
      out = out.replace(
        new RegExp(`(name:\\s*${constSkipName},\\s*attrs:\\s*\\{)`),
        "$1\n        const: #[cfg(false)],",
      );
    }
    return out;
  }

  function writeShard(shardName, body, modsInShard = [], options = {}) {
    const shardDir = path.join(pkgDir, "tests", shardName);
    const patchedFiles = [];
    for (const m of modsInShard) {
      if (compileSkippedByMod.has(m)) {
        patchedFiles.push(`${m}.rs`);
      }
    }
    const needPatchNumDir = Boolean(options.patchNumFloats || options.patchNumFlt2dec);
    if (needPatchNumDir) {
      patchedFiles.push("num");
    }
    symlinkUpstreamEntries(upstreamTestsDir, shardDir, ["lib.rs", ...patchedFiles]);
    for (const m of modsInShard) {
      if (compileSkippedByMod.has(m)) {
        const raw = fs.readFileSync(path.join(upstreamTestsDir, `${m}.rs`), "utf8");
        const gated = gateCompileSkippedItems(raw, compileSkippedByMod.get(m));
        fs.writeFileSync(path.join(shardDir, `${m}.rs`), gated);
      }
    }
    if (needPatchNumDir) {
      const upstreamNumDir = path.join(upstreamTestsDir, "num");
      const shardNumDir = path.join(shardDir, "num");
      const numSkip = [];
      if (options.patchNumFloats) numSkip.push("floats.rs");
      if (options.patchNumFlt2dec) numSkip.push("flt2dec");
      symlinkUpstreamEntries(upstreamNumDir, shardNumDir, numSkip);
      if (options.patchNumFloats) {
        const raw = fs.readFileSync(path.join(upstreamNumDir, "floats.rs"), "utf8");
        fs.writeFileSync(path.join(shardNumDir, "floats.rs"), patchNumFloatsSource(raw));
      }
      if (options.patchNumFlt2dec) {
        const upstreamFlt2dec = path.join(upstreamNumDir, "flt2dec");
        const shardFlt2dec = path.join(shardNumDir, "flt2dec");
        symlinkUpstreamEntries(upstreamFlt2dec, shardFlt2dec, ["mod.rs"]);
        const raw = fs.readFileSync(path.join(upstreamFlt2dec, "mod.rs"), "utf8");
        const gated = gateCompileSkippedItems(raw, compileSkippedNumFlt2dec);
        fs.writeFileSync(path.join(shardFlt2dec, "mod.rs"), gated);
      }
    }
    fs.writeFileSync(path.join(shardDir, "main.rs"), headerText + body + "\n");
  }

  const releaseSkipped = new Set([
    ...Object.keys(skiplist.release_skipped_modules ?? {}),
    ...(isReleaseSpeed ? Object.keys(skiplist.release_speed_skipped_modules ?? {}) : []),
  ]);
  const rawTopMods =
    tier === "fast" ? skiplist.fast_tier_modules : skiplist.enabled_top_level_modules;
  const topMods = isRelease
    ? rawTopMods.filter((m) => !releaseSkipped.has(m))
    : rawTopMods;

  // Recover inline #[test] functions from upstream fmt/mod.rs (+12 tests) and num/mod.rs (+170 tests).
  const fmtModSrc = fs.readFileSync(path.join(upstreamTestsDir, "fmt", "mod.rs"), "utf8");
  const fmtInlineBody = gateCompileSkippedItems(
    fmtModSrc.replace(/^\s*mod\s+[a-z0-9_]+;\s*$/gm, ""),
    compileSkippedByMod.get("fmt") ?? [],
  );

  const numModSrc = fs.readFileSync(path.join(upstreamTestsDir, "num", "mod.rs"), "utf8");
  let numInlineBody = numModSrc
    .replace(/^\s*#\[macro_use\]\s*$/gm, "")
    .replace(/^\s*mod\s+[a-z0-9_]+;\s*$/gm, "")
    .replace(/^\s*use\s+floats::\{[^}]*\};\s*$/gm, "");
  numInlineBody = stripTopLevelFn(numInlineBody, "ldexp_f16");
  numInlineBody = stripTopLevelFn(numInlineBody, "ldexp_f32");
  numInlineBody = stripTopLevelFn(numInlineBody, "ldexp_f64");
  numInlineBody = gateCompileSkippedItems(
    numInlineBody,
    compileSkippedByMod.get("num") ?? [],
  );

  const numHelpers = `    use core::fmt::Debug;
    use core::num::{IntErrorKind, ParseIntError};
    use core::ops::{Add, Div, Mul, Rem, Sub};
    use core::str::FromStr;

    #[macro_use]
    mod int_macros;
    #[macro_use]
    mod uint_macros;

    pub fn test_num<T>(ten: T, two: T)
    where
        T: PartialEq
            + Add<Output = T>
            + Sub<Output = T>
            + Mul<Output = T>
            + Div<Output = T>
            + Rem<Output = T>
            + Debug
            + Copy,
    {
        assert_eq!(ten.add(two), ten + two);
        assert_eq!(ten.sub(two), ten - two);
        assert_eq!(ten.mul(two), ten * two);
        assert_eq!(ten.div(two), ten / two);
        assert_eq!(ten.rem(two), ten % two);
    }

    fn test_parse<T>(num_str: &str, expected: Result<T, IntErrorKind>)
    where
        T: FromStr<Err = ParseIntError>,
        Result<T, IntErrorKind>: PartialEq + Debug,
    {
        assert_eq!(num_str.parse::<T>().map_err(|e| e.kind().clone()), expected)
    }

    #[allow(dead_code)]
    pub(crate) fn ldexp_f64(mut a: f64, mut b: i32) -> f64 {
        if a == 0.0 || !a.is_finite() || b == 0 {
            return a;
        }
        while b > 1023 {
            a *= f64::from_bits(0x7fe0_0000_0000_0000);
            b -= 1023;
            if !a.is_finite() {
                return a;
            }
        }
        while b < -1022 {
            a *= f64::from_bits(0x0010_0000_0000_0000);
            b += 1022;
            if a == 0.0 {
                return a;
            }
        }
        let scale = f64::from_bits(((b + 1023) as u64) << 52);
        a * scale
    }

    #[allow(dead_code)]
    pub(crate) fn ldexp_f32(a: f32, b: i32) -> f32 {
        ldexp_f64(a as f64, b) as f32
    }

    #[cfg(target_has_reliable_f16)]
    #[allow(dead_code)]
    pub(crate) fn ldexp_f16(a: f16, b: i32) -> f16 {
        ldexp_f64(a as f64, b) as f16
    }
`;

  function writeNumSubmoduleShards(skipNumBulk) {
    const numAll = (skiplist.enabled_submodules.num ?? []).filter(
      (s) => !(isRelease && releaseSkipped.has(`num::${s}`)),
    );
    const floatSpecial = new Set([
      "floats",
      "float_ieee754_flt2dec_dec2flt",
      "dec2flt",
      "flt2dec",
    ]);
    const uintSubs = numAll.filter((s) => /^u\d+$/.test(s));
    const intSubs = numAll.filter((s) => /^i\d+$/.test(s));
    const castSubs = numAll.filter((s) => s === "cast");
    const hasFloats = numAll.includes("floats");
    const hasIeee754 = numAll.includes("float_ieee754_flt2dec_dec2flt");
    const hasDec2flt = numAll.includes("dec2flt");
    const hasFlt2dec = numAll.includes("flt2dec");
    const miscSubs = numAll.filter(
      (s) =>
        !/^u\d+$/.test(s) &&
        !/^i\d+$/.test(s) &&
        s !== "cast" &&
        !floatSpecial.has(s),
    );

    if (!skipNumBulk && uintSubs.length) {
      writeShard(
        "core_num_uint",
        `mod num {\n${numHelpers}\n${uintSubs.map((s) => `    mod ${s};`).join("\n")}\n}`,
      );
    }
    if (!skipNumBulk && intSubs.length) {
      writeShard(
        "core_num_int",
        `mod num {\n${numHelpers}\n${intSubs.map((s) => `    mod ${s};`).join("\n")}\n}`,
      );
    }
    if (castSubs.length) {
      writeShard(
        "core_num_cast",
        `mod num {\n${numHelpers}\n${castSubs.map((s) => `    mod ${s};`).join("\n")}\n}`,
      );
    }
    if (hasFloats || hasIeee754) {
      const lines = ["    mod floats;"];
      if (hasIeee754) {
        lines.push("    use floats::{assert_biteq, float_test};");
        lines.push("    mod float_ieee754_flt2dec_dec2flt;");
      }
      writeShard(
        "core_num_floats",
        `mod num {\n${numHelpers}\n${lines.join("\n")}\n}`,
        [],
        { patchNumFloats: true },
      );
    }
    if (hasDec2flt) {
      writeShard(
        "core_num_dec2flt",
        `mod num {\n${numHelpers}\n    mod dec2flt;\n}`,
      );
    }
    if (hasFlt2dec) {
      writeShard(
        "core_num_flt2dec",
        `mod num {\n${numHelpers}\n    mod flt2dec;\n}`,
        [],
        { patchNumFlt2dec: true },
      );
    }
    if (!skipNumBulk && miscSubs.length) {
      writeShard(
        "core_num_misc",
        `mod num {\n${numHelpers}\n${miscSubs.map((s) => `    mod ${s};`).join("\n")}\n}`,
      );
    }
  }

  const includeFmtRootInFast = Boolean(skiplist.fast_tier_include_fmt_root);
  const includeNumRootInFast = Boolean(skiplist.fast_tier_include_num_root);

  if (tier === "fast") {
    const fastLines = topMods.map((m) => `mod ${m};`);
    if (includeFmtRootInFast) {
      fastLines.push(`mod fmt {\n${fmtInlineBody}\n}`);
    }
    writeShard("core_fast", fastLines.join("\n"), topMods);
    if (includeNumRootInFast) {
      writeShard("core_num_root", `mod num {\n${numInlineBody}\n}`);
    }
  } else if (isRelease) {
    // In release profiles, shard modules into parallel binaries so mires-link runs
    // concurrently across CPU cores. Name the chunk containing `any` `coretests`
    // so `any::dyn_type_name`'s expected crate path matches native rustc unmodified.
    const chunkSize = 4;
    for (let i = 0; i < topMods.length; i += chunkSize) {
      const chunk = topMods.slice(i, i + chunkSize);
      const shardName = chunk.includes("any")
        ? "coretests"
        : `core_top_${Math.floor(i / chunkSize)}`;
      writeShard(shardName, chunk.map((m) => `mod ${m};`).join("\n"), chunk);
    }

    const fmtSubs = (skiplist.enabled_submodules.fmt ?? []).filter(
      (sub) => !releaseSkipped.has(`fmt::${sub}`),
    );
    for (const sub of fmtSubs) {
      writeShard(`core_fmt_${sub}`, `mod fmt {\n    mod ${sub};\n}`);
    }
    if (!releaseSkipped.has("fmt::root")) {
      writeShard("core_fmt_root", `mod fmt {\n${fmtInlineBody}\n}`);
    }

    if (!releaseSkipped.has("num::root")) {
      writeShard("core_num_root", `mod num {\n${numInlineBody}\n}`);
    }
    writeNumSubmoduleShards(releaseSkipped.has("num::int_and_uint_suites"));

    const iterCfg = skiplist.enabled_submodules.iter;
    if (iterCfg) {
      const iterModSrc = fs.readFileSync(
        path.join(upstreamTestsDir, "iter", "mod.rs"),
        "utf8",
      );
      const iterRootAndRange = iterModSrc
        .replace("mod adapters;", "")
        .replace("mod traits;", "");
      writeShard("core_iter_range", `mod iter {\n${iterRootAndRange}\n}`);

      const releaseIterTraits = (iterCfg.enabled_traits ?? [])
        .map((t) => `mod ${t};`)
        .join(" ");
      writeShard(
        "core_iter_traits",
        `mod iter {\n    mod traits { ${releaseIterTraits} }\n}`,
      );

      if (!releaseSkipped.has("iter::adapters")) {
        let iterAdaptersSrc = fs.readFileSync(
          path.join(upstreamTestsDir, "iter", "adapters", "mod.rs"),
          "utf8",
        );
        for (const excl of iterCfg.excluded_adapters ?? []) {
          iterAdaptersSrc = iterAdaptersSrc.replace(`mod ${excl};`, "");
        }
        writeShard(
          "core_iter_adapters",
          `mod iter {\n    use core::iter::*;\n    pub fn is_trusted_len<I: TrustedLen>(_: I) {}\n    mod adapters {\n${iterAdaptersSrc}\n    }\n}`,
        );
      }
    }
  } else {
    // Full dev tier: compile & run ALL enabled top-level + fmt/num/iter modules!
    // Name the general shard `coretests` so `any::dyn_type_name` matches native rustc unmodified.
    const generalLines = topMods.map((m) => `mod ${m};`);
    if (skiplist.enabled_submodules.fmt?.length) {
      generalLines.push(
        "mod fmt {\n" +
          skiplist.enabled_submodules.fmt.map((sub) => `    mod ${sub};`).join("\n") +
          "\n" +
          fmtInlineBody +
          "\n}",
      );
    }
    writeShard("coretests", generalLines.join("\n"), topMods);

    writeShard("core_num_root", `mod num {\n${numInlineBody}\n}`);
    writeNumSubmoduleShards(false);

    const iterCfg = skiplist.enabled_submodules.iter;
    if (iterCfg) {
      const iterModSrc = fs.readFileSync(
        path.join(upstreamTestsDir, "iter", "mod.rs"),
        "utf8",
      );
      let iterAdaptersSrc = fs.readFileSync(
        path.join(upstreamTestsDir, "iter", "adapters", "mod.rs"),
        "utf8",
      );
      for (const excl of iterCfg.excluded_adapters ?? []) {
        iterAdaptersSrc = iterAdaptersSrc.replace(`mod ${excl};`, "");
      }
      const traitMods = (iterCfg.enabled_traits ?? []).map((t) => `mod ${t};`).join(" ");
      const patchedIter = iterModSrc
        .replace("mod traits;", `mod traits { ${traitMods} }`)
        .replace("mod adapters;", `mod adapters {\n${iterAdaptersSrc}\n}`);
      writeShard("core_iter", `mod iter {\n${patchedIter}\n}`);
    }
  }

  const activeModPrefixes = new Set(topMods);
  if (tier === "full" || includeFmtRootInFast) activeModPrefixes.add("fmt");
  if (tier === "full" || includeNumRootInFast) activeModPrefixes.add("num");

  const is32BitRef = refTarget === "wasm32-wasip1" || refTarget === "i686";
  const baseSkippedTests = Object.entries(skiplist.skipped_tests)
    .filter(([, reason]) => !(is32BitRef && String(reason).includes("32-bit-only")))
    .map(([name]) => name);
  const allSkippedTests = [
    ...baseSkippedTests,
    ...(isRelease ? Object.keys(skiplist.release_skipped_tests ?? {}) : []),
    ...(isReleaseSpeed ? Object.keys(skiplist.release_speed_skipped_tests ?? {}) : []),
  ];
  const matchesFastTier = (t) =>
    [...activeModPrefixes].some((m) => {
      if (!t.startsWith(`${m}::`)) return false;
      // Fast tier only compiles root inline tests of `fmt` and `num`, not submodules.
      if ((m === "fmt" || m === "num") && t.split("::").length > 2) return false;
      return true;
    });
  const skipTests =
    tier === "fast" ? allSkippedTests.filter(matchesFastTier) : allSkippedTests;
  const activeCompileSkippedCount = Object.keys(compileSkippedTests).filter((t) =>
    tier === "full" ? true : matchesFastTier(t),
  ).length;

  return {
    manifestPath: path.join(pkgDir, "Cargo.toml"),
    skipTests,
    skippedModulesCount:
      Object.keys(skiplist.skipped_modules).length +
      (isRelease ? releaseSkipped.size : 0),
    skippedTestsCount: skipTests.length + activeCompileSkippedCount,
    enabledModulesSummary:
      tier === "fast"
        ? `${topMods.length} fast modules`
        : `${topMods.length} top-level + fmt/num/iter submodules + inline root tests`,
  };
}

function generateAlloctestsHarness(workDir, sysroot, tier, profile, refTarget = "native") {
  const skiplist = JSON.parse(
    fs.readFileSync(path.join(__dirname, "alloctests", "skiplist.json"), "utf8"),
  );
  const upstreamTestsDir = path.join(
    sysroot,
    "lib",
    "rustlib",
    "src",
    "rust",
    "library",
    "alloctests",
    "tests",
  );
  if (!fs.existsSync(upstreamTestsDir)) {
    throw new Error(
      `Upstream rust-src alloctests not found at ${upstreamTestsDir}. Install component 'rust-src'.`,
    );
  }

  const isRelease = profile === "release-size" || profile === "release-speed";
  const isReleaseSpeed = profile === "release-speed";
  const pkgDir = path.join(workDir, `alloctests-${tier}-${profile}`);
  ensureOracleRandStubs(workDir);
  fs.rmSync(pkgDir, { recursive: true, force: true });
  fs.mkdirSync(path.join(pkgDir, "src"), { recursive: true });
  fs.writeFileSync(
    path.join(pkgDir, "Cargo.toml"),
    `[workspace]\n[package]\nname = "mires_oracle_alloctests"\nversion = "0.1.0"\nedition = "${skiplist.edition}"\n\n[dev-dependencies]\nrand = { path = "../oracle-rand-stub" }\nrand_xorshift = { path = "../oracle-rand-xorshift-stub" }\n`,
  );
  fs.writeFileSync(path.join(pkgDir, "src", "lib.rs"), "");

  const upstreamLib = fs.readFileSync(path.join(upstreamTestsDir, "lib.rs"), "utf8");
  const libLines = upstreamLib.split("\n");
  const headerLines = ["#![allow(warnings)]"];
  let lastModLine = -1;
  for (let i = 0; i < libLines.length; i++) {
    if (libLines[i].startsWith("mod ")) {
      lastModLine = i;
    } else if (lastModLine === -1) {
      headerLines.push(libLines[i]);
    }
  }
  const upstreamTail = lastModLine >= 0 ? libLines.slice(lastModLine + 1).join("\n") : "";
  // Separate helper functions (`fn hash`, `fn test_rng`) from inline `#[test]` functions
  // in `alloctests/tests/lib.rs` (recovering `test_boxed_hasher`!).
  const firstTestIdx = upstreamTail.indexOf("#[test]");
  const tailHelpers = firstTestIdx >= 0 ? upstreamTail.slice(0, firstTestIdx) : upstreamTail;
  const tailInlineTests = firstTestIdx >= 0 ? upstreamTail.slice(firstTestIdx) : "";

  const commonPrefix = [
    ...headerLines,
    "",
    tailHelpers.trim(),
    "",
    ...(skiplist.include_testing_helper ? ["mod testing;"] : []),
    "",
  ].join("\n");

  const compileSkippedTests = skiplist.compile_skipped_tests ?? {};
  const compileSkippedByMod = new Map();
  for (const entryKey of Object.keys(compileSkippedTests)) {
    const idx = entryKey.indexOf("::");
    if (idx === -1) continue;
    const modName = entryKey.slice(0, idx);
    const itemName = entryKey.slice(idx + 2);
    if (!compileSkippedByMod.has(modName)) compileSkippedByMod.set(modName, []);
    compileSkippedByMod.get(modName).push(itemName);
  }

  function writeAllocShard(shardName, body, modsInShard = []) {
    const shardDir = path.join(pkgDir, "tests", shardName);
    const patchedEntries = [];
    for (const m of modsInShard) {
      if (compileSkippedByMod.has(m) || m === "arc") {
        patchedEntries.push(`${m}.rs`);
      }
      if (m === "sort") {
        patchedEntries.push("sort");
      }
    }
    symlinkUpstreamEntries(upstreamTestsDir, shardDir, ["lib.rs", ...patchedEntries]);
    for (const m of modsInShard) {
      if (compileSkippedByMod.has(m) || m === "arc") {
        let raw = fs.readFileSync(path.join(upstreamTestsDir, `${m}.rs`), "utf8");
        if (m === "arc") {
          // `mires-std::sync` does not re-export `alloc::sync::UniqueArc`; import
          // the identical type from `alloc::sync` on both native and Mires.
          raw = raw.replace(
            "use std::sync::{Arc, UniqueArc, Weak};",
            "use alloc::sync::UniqueArc;\nuse std::sync::{Arc, Weak};",
          );
        }
        if (compileSkippedByMod.has(m)) {
          raw = gateCompileSkippedItems(raw, compileSkippedByMod.get(m));
        }
        fs.writeFileSync(path.join(shardDir, `${m}.rs`), raw);
      }
      if (m === "sort") {
        // Mirror upstream `sort/` directory via symlinks except `tests.rs`, where
        // we apply upstream's own Node.js-safe `TEST_LENGTHS` cap (upstream notes
        // `// node.js gives out of memory error to use with length 1_100_000`)
        // without ever editing `$SYSROOT`.
        const sortSrcDir = path.join(upstreamTestsDir, "sort");
        const sortDstDir = path.join(shardDir, "sort");
        symlinkUpstreamEntries(sortSrcDir, sortDstDir, ["tests.rs"]);
        let sortTestsSrc = fs.readFileSync(path.join(sortSrcDir, "tests.rs"), "utf8");
        sortTestsSrc = sortTestsSrc.replace(
          /#\[cfg\(miri\)\][\s\S]*?1_100_000,\s*\];/,
          "const TEST_LENGTHS: &[usize] = &[2, 3, 4, 7, 10, 15, 20, 24, 33, 50, 100, 171, 300];",
        );
        if (compileSkippedByMod.has("sort")) {
          sortTestsSrc = gateCompileSkippedItems(
            sortTestsSrc,
            compileSkippedByMod.get("sort"),
          );
        }
        fs.writeFileSync(path.join(sortDstDir, "tests.rs"), sortTestsSrc);
      }
    }
    fs.writeFileSync(path.join(shardDir, "main.rs"), `${commonPrefix}${body}\n`);
  }

  const releaseSkipped = new Set([
    ...Object.keys(skiplist.release_skipped_modules ?? {}),
    ...(isReleaseSpeed ? Object.keys(skiplist.release_speed_skipped_modules ?? {}) : []),
  ]);
  const rawMods =
    tier === "fast" ? skiplist.fast_tier_modules : skiplist.enabled_modules;
  const topMods = isRelease
    ? rawMods.filter((m) => !releaseSkipped.has(m))
    : rawMods;

  if (isRelease) {
    // One shard per module so mires-link runs concurrently across CPU cores.
    for (const m of topMods) {
      writeAllocShard(`alloc_${m}`, `mod ${m};`, [m]);
    }
    if (tailInlineTests.trim()) {
      writeAllocShard("alloc_root", tailInlineTests.trim(), []);
    }
  } else {
    const nonSortMods = topMods.filter((m) => m !== "sort");
    const modLines = nonSortMods.map((m) => `mod ${m};`).join("\n");
    writeAllocShard(
      "alloc_all",
      `${modLines}\n\n${tailInlineTests.trim()}`,
      nonSortMods,
    );
    if (topMods.includes("sort")) {
      writeAllocShard("alloc_sort", "mod sort;", ["sort"]);
    }
  }

  const is32BitRef = refTarget === "wasm32-wasip1" || refTarget === "i686";
  const baseSkippedTests = Object.entries(skiplist.skipped_tests)
    .filter(([, reason]) => !(is32BitRef && String(reason).includes("32-bit-only")))
    .map(([name]) => name);
  const allSkippedTests = [
    ...baseSkippedTests,
    ...(isRelease ? Object.keys(skiplist.release_skipped_tests ?? {}) : []),
    ...(isReleaseSpeed ? Object.keys(skiplist.release_speed_skipped_tests ?? {}) : []),
  ];
  const skipTests = allSkippedTests.filter(
    (t) => !t.includes("::") || topMods.some((m) => t.startsWith(`${m}::`)),
  );
  const activeCompileSkippedCount = Object.keys(compileSkippedTests).filter((t) =>
    topMods.some((m) => t.startsWith(`${m}::`)),
  ).length;

  return {
    manifestPath: path.join(pkgDir, "Cargo.toml"),
    skipTests,
    skippedModulesCount:
      Object.keys(skiplist.skipped_modules).length +
      (isRelease ? releaseSkipped.size : 0),
    skippedTestsCount: skipTests.length + activeCompileSkippedCount,
    enabledModulesSummary: `${topMods.length} modules + lib.rs inline tests`,
  };
}

function generateAllocInternalHarness(workDir, sysroot, tier, profile) {
  const skiplist = JSON.parse(
    fs.readFileSync(path.join(__dirname, "alloc-internal", "skiplist.json"), "utf8"),
  );
  const libDir = path.join(sysroot, "lib", "rustlib", "src", "rust", "library");
  const upstreamColDir = path.join(libDir, "alloc", "src", "collections");
  const upstreamTestingDir = path.join(libDir, "alloctests", "testing");
  if (!fs.existsSync(upstreamColDir) || !fs.existsSync(upstreamTestingDir)) {
    throw new Error(
      `Upstream rust-src alloc collections tests not found at ${upstreamColDir}. Install component 'rust-src'.`,
    );
  }

  const isRelease = profile === "release-size" || profile === "release-speed";
  const isReleaseSpeed = profile === "release-speed";
  const pkgDir = path.join(workDir, `alloc-internal-${tier}-${profile}`);
  ensureOracleRandStubs(workDir);
  fs.rmSync(pkgDir, { recursive: true, force: true });
  fs.mkdirSync(path.join(pkgDir, "src"), { recursive: true });
  fs.writeFileSync(
    path.join(pkgDir, "Cargo.toml"),
    `[workspace]
[package]
name = "mires_oracle_alloc_internal"
version = "0.1.0"
edition = "${skiplist.edition}"

[dev-dependencies]
rand = { path = "../oracle-rand-stub" }
rand_xorshift = { path = "../oracle-rand-xorshift-stub" }
`,
  );
  fs.writeFileSync(path.join(pkgDir, "src", "lib.rs"), "");

  const compileSkippedTests = skiplist.compile_skipped_tests ?? {};
  const compileSkippedByMod = new Map();
  for (const key of Object.keys(compileSkippedTests)) {
    const idx = key.indexOf("::");
    if (idx === -1) continue;
    const modName = key.slice(0, idx);
    const fnName = key.slice(key.lastIndexOf("::") + 2);
    if (!compileSkippedByMod.has(modName)) compileSkippedByMod.set(modName, []);
    compileSkippedByMod.get(modName).push(fnName);
  }

  const releaseSkipped = new Set([
    ...Object.keys(skiplist.release_skipped_modules ?? {}),
    ...(isReleaseSpeed ? Object.keys(skiplist.release_speed_skipped_modules ?? {}) : []),
  ]);
  const rawMods =
    tier === "fast" ? skiplist.fast_tier_modules : skiplist.enabled_modules;
  const activeMods = isRelease
    ? rawMods.filter((m) => !releaseSkipped.has(m))
    : rawMods;

  const commonHeader = `#![allow(warnings)]
#![allow(internal_features)]
#![feature(
    allocator_api,
    assert_matches,
    btree_cursors,
    btree_merge,
    const_btree_len,
    deque_extend_front,
    exact_size_is_empty,
    linked_list_cursors,
    linked_list_remove,
    map_try_insert,
    test,
    trusted_len,
    try_reserve_kind,
    vec_deque_extract_if,
    vec_deque_retain_range
)]

extern crate alloc;
extern crate test;

pub use alloc::{boxed, collections, fmt, rc, string, vec};

mod testing {
    pub mod crash_test;
    pub mod macros;
    pub mod ord_chaos;
    pub mod rng;
}

mod test_helpers {
    pub fn test_rng() -> rand_xorshift::XorShiftRng {
        use std::hash::{BuildHasher, Hash, Hasher};
        let mut hasher = std::hash::RandomState::new().build_hasher();
        std::panic::Location::caller().hash(&mut hasher);
        let hc64 = hasher.finish();
        let seed_vec = hc64.to_le_bytes().into_iter().chain(0u8..8).collect::<Vec<u8>>();
        let seed: [u8; 16] = seed_vec.as_slice().try_into().unwrap();
        rand::SeedableRng::from_seed(seed)
    }
}
`;

  function stageTestingDir(shardDir) {
    const dst = path.join(shardDir, "testing");
    fs.mkdirSync(dst, { recursive: true });
    for (const entry of fs.readdirSync(upstreamTestingDir)) {
      fs.symlinkSync(path.join(upstreamTestingDir, entry), path.join(dst, entry));
    }
  }

  for (const modName of activeMods) {
    const shardDir = path.join(pkgDir, "tests", `alloc_int_${modName}`);
    fs.mkdirSync(shardDir, { recursive: true });
    stageTestingDir(shardDir);
    const modSkipItems = compileSkippedByMod.get(modName) ?? [];

    if (modName === "btree_set") {
      const upstreamFile = path.join(upstreamColDir, "btree", "set", "tests.rs");
      const subDir = path.join(shardDir, "btree_set");
      fs.mkdirSync(subDir, { recursive: true });
      if (modSkipItems.length === 0) {
        fs.symlinkSync(upstreamFile, path.join(subDir, "tests.rs"));
      } else {
        const raw = fs.readFileSync(upstreamFile, "utf8");
        fs.writeFileSync(
          path.join(subDir, "tests.rs"),
          gateCompileSkippedItems(raw, modSkipItems),
        );
      }
      fs.writeFileSync(
        path.join(shardDir, "main.rs"),
        `${commonHeader}
mod btree_set {
    pub use alloc::collections::btree_set::*;
    pub use alloc::vec::Vec;
    pub use core::cmp::Ordering;
    pub use core::fmt::Debug;
    pub use core::hash::{Hash, Hasher};
    mod tests;
}
`,
      );
    } else if (modName === "btree_map") {
      const upstreamFile = path.join(upstreamColDir, "btree", "map", "tests.rs");
      const subDir = path.join(shardDir, "btree_map");
      fs.mkdirSync(subDir, { recursive: true });
      let raw = fs.readFileSync(upstreamFile, "utf8");
      // Replace the two private-field impl blocks (`self.root`, `NodeRef`) with public-API
      // invariant checks via an extension trait in `super` (never editing $SYSROOT).
      raw = replaceTopLevelBlock(raw, /^impl<K,\s*V>\s+BTreeMap<K,\s*V>\s*\{/, null);
      raw = replaceTopLevelBlock(raw, /^impl<'a,\s*K:\s*'a,\s*V:\s*'a>\s+NodeRef</, null);
      raw = gateCompileSkippedItems(raw, modSkipItems);
      fs.writeFileSync(path.join(subDir, "tests.rs"), raw);
      fs.writeFileSync(
        path.join(shardDir, "main.rs"),
        `${commonHeader}
mod btree_map {
    pub use alloc::collections::btree_map::Entry::{Occupied, Vacant};
    pub use alloc::collections::btree_map::*;
    pub use alloc::vec::Vec;
    pub use core::borrow::Borrow;
    pub use core::cmp::Ordering;
    pub use core::mem;
    pub use core::ops::{Bound, RangeBounds};

    pub mod node {
        pub const CAPACITY: usize = 11;
    }

    pub trait BTreeMapTestExt<K, V> {
        fn check_invariants(&self);
        fn check(&self)
        where
            K: core::fmt::Debug + Ord;
        fn dump_keys(&self) -> alloc::string::String
        where
            K: core::fmt::Debug;
        fn assert_strictly_ascending(&self)
        where
            K: core::fmt::Debug + Ord;
        fn compact(&mut self)
        where
            K: Ord;
    }

    impl<K, V> BTreeMapTestExt<K, V> for BTreeMap<K, V> {
        fn check_invariants(&self) {
            assert_eq!(self.len(), self.keys().count());
        }
        fn check(&self)
        where
            K: core::fmt::Debug + Ord,
        {
            self.check_invariants();
            self.assert_strictly_ascending();
        }
        fn dump_keys(&self) -> alloc::string::String
        where
            K: core::fmt::Debug,
        {
            alloc::format!("{:?}", self.keys().collect::<Vec<_>>())
        }
        fn assert_strictly_ascending(&self)
        where
            K: core::fmt::Debug + Ord,
        {
            let mut keys = self.keys();
            if let Some(mut previous) = keys.next() {
                for next in keys {
                    assert!(previous < next, "{:?} >= {:?}", previous, next);
                    previous = next;
                }
            }
        }
        fn compact(&mut self)
        where
            K: Ord,
        {
            let rebuilt: BTreeMap<K, V> = mem::take(self).into_iter().collect();
            *self = rebuilt;
        }
    }

    mod tests;
}
`,
      );
    } else if (modName === "vec_deque") {
      const upstreamFile = path.join(upstreamColDir, "vec_deque", "tests.rs");
      const subDir = path.join(shardDir, "vec_deque");
      fs.mkdirSync(subDir, { recursive: true });
      const raw = fs.readFileSync(upstreamFile, "utf8");
      fs.writeFileSync(
        path.join(subDir, "tests.rs"),
        gateCompileSkippedItems(raw, modSkipItems),
      );
      fs.writeFileSync(
        path.join(shardDir, "main.rs"),
        `${commonHeader}
mod vec_deque {
    pub use alloc::alloc::{AllocError, Allocator, Global, Layout};
    pub use alloc::collections::vec_deque::*;
    pub use alloc::vec::Vec;
    pub use alloc::vec;
    pub use core::hash::{Hash, Hasher};
    pub use core::mem;
    pub use core::ops::RangeBounds;
    mod tests;
}
`,
      );
    } else if (modName === "linked_list") {
      const upstreamFile = path.join(upstreamColDir, "linked_list", "tests.rs");
      const subDir = path.join(shardDir, "linked_list");
      fs.mkdirSync(subDir, { recursive: true });
      let raw = fs.readFileSync(upstreamFile, "utf8");
      // Replace private `check_links` (which inspects private `head`/`tail`/`Node`) with
      // public bidirectional iteration invariant check.
      raw = replaceTopLevelBlock(
        raw,
        /^fn\s+check_links<T>\(list:\s*&LinkedList<T>\)/,
        `fn check_links<T>(list: &LinkedList<T>) {
    assert_eq!(list.iter().count(), list.len(), "forward iter count matches len");
    assert_eq!(list.iter().rev().count(), list.len(), "reverse iter count matches len");
    if list.is_empty() {
        assert!(list.front().is_none());
        assert!(list.back().is_none());
    } else {
        assert!(list.front().is_some());
        assert!(list.back().is_some());
    }
}`,
      );
      raw = gateCompileSkippedItems(raw, modSkipItems);
      fs.writeFileSync(path.join(subDir, "tests.rs"), raw);
      fs.writeFileSync(
        path.join(shardDir, "main.rs"),
        `${commonHeader}
mod linked_list {
    pub use alloc::alloc::{AllocError, Allocator, Global, Layout};
    pub use alloc::boxed::Box;
    pub use alloc::collections::linked_list::*;
    pub use alloc::vec;
    pub use core::ptr::NonNull;
    mod tests;
}
`,
      );
    } else {
      throw new Error(`Unknown alloc-internal module '${modName}'`);
    }
  }

  const allSkippedTests = [
    ...Object.keys(skiplist.skipped_tests ?? {}),
    ...(isRelease ? Object.keys(skiplist.release_skipped_tests ?? {}) : []),
    ...(isReleaseSpeed ? Object.keys(skiplist.release_speed_skipped_tests ?? {}) : []),
  ];
  const skipTests = allSkippedTests.filter((t) =>
    activeMods.some((m) => t.startsWith(`${m}::`)),
  );
  const activeCompileSkippedCount = Object.keys(compileSkippedTests).filter((t) =>
    activeMods.some((m) => t.startsWith(`${m}::`)),
  ).length;

  return {
    manifestPath: path.join(pkgDir, "Cargo.toml"),
    skipTests,
    skippedModulesCount:
      Object.keys(skiplist.skipped_modules ?? {}).length +
      (isRelease ? releaseSkipped.size : 0),
    skippedTestsCount: skipTests.length + activeCompileSkippedCount,
    enabledModulesSummary: `${activeMods.length} alloc internal collection suites`,
  };
}

function generateStdTestsHarness(workDir, sysroot, tier, profile) {
  const skiplist = JSON.parse(
    fs.readFileSync(path.join(__dirname, "std-tests", "skiplist.json"), "utf8"),
  );
  const stdDir = path.join(sysroot, "lib", "rustlib", "src", "rust", "library", "std");
  const allocIoTestsDir = path.join(
    sysroot,
    "lib",
    "rustlib",
    "src",
    "rust",
    "library",
    "alloctests",
    "tests",
    "io",
  );
  if (!fs.existsSync(stdDir)) {
    throw new Error(
      `Upstream rust-src std not found at ${stdDir}. Install component 'rust-src'.`,
    );
  }
  const resolveIoTestFile = (allocRel, stdRelParts) => {
    const allocCandidate = path.join(allocIoTestsDir, allocRel);
    if (fs.existsSync(allocCandidate)) return allocCandidate;
    return path.join(stdDir, ...stdRelParts);
  };
  const patchAllocIoImports = (raw) =>
    raw.replace(/\buse alloc::io\b/g, "use crate::io").replace(/\balloc::io::/g, "crate::io::");

  const isRelease = profile === "release-size" || profile === "release-speed";
  const isReleaseSpeed = profile === "release-speed";
  const pkgDir = path.join(workDir, `std-tests-${tier}-${profile}`);
  ensureOracleRandStubs(workDir);
  fs.rmSync(pkgDir, { recursive: true, force: true });
  fs.mkdirSync(path.join(pkgDir, "src"), { recursive: true });
  fs.writeFileSync(
    path.join(pkgDir, "Cargo.toml"),
    `[workspace]
[package]
name = "mires_oracle_std_tests"
version = "0.1.0"
edition = "${skiplist.edition}"

[dev-dependencies]
rand = { path = "../oracle-rand-stub" }
rand_xorshift = { path = "../oracle-rand-xorshift-stub" }
`,
  );
  fs.writeFileSync(path.join(pkgDir, "src", "lib.rs"), "");

  const compileSkippedTests = skiplist.compile_skipped_tests ?? {};
  const compileSkippedByMod = new Map();
  for (const key of Object.keys(compileSkippedTests)) {
    const idx = key.indexOf("::");
    if (idx === -1) continue;
    const modName = key.slice(0, idx);
    const fnName = key.slice(key.lastIndexOf("::") + 2);
    if (!compileSkippedByMod.has(modName)) compileSkippedByMod.set(modName, []);
    compileSkippedByMod.get(modName).push(fnName);
  }

  const releaseSkipped = new Set([
    ...Object.keys(skiplist.release_skipped_modules ?? {}),
    ...(isReleaseSpeed ? Object.keys(skiplist.release_speed_skipped_modules ?? {}) : []),
  ]);
  const rawMods =
    tier === "fast" ? skiplist.fast_tier_modules : skiplist.enabled_modules;
  const activeMods = isRelease
    ? rawMods.filter((m) => !releaseSkipped.has(m))
    : rawMods;

  const stdSrcHeader = `#![allow(warnings)]
#![allow(internal_features)]
#![feature(
    assert_matches,
    borrowed_buf_init,
    buf_read_has_data_left,
    bufreader_peek,
    can_vector,
    clone_to_uninit,
    const_default,
    const_trait_impl,
    core_io_borrowed_buf,
    core_io_internals,
    cursor_split,
    error_generic_member_access,
    exact_size_is_empty,
    hashmap_internals,
    io_const_error,
    io_error_more,
    io_slice_advance,
    iter_order_by,
    map_try_insert,
    read_buf,
    seek_io_take_position,
    seek_stream_len,
    test,
    try_reserve_kind,
    write_all_vectored
)]

extern crate alloc;
extern crate std as realstd;
extern crate test;

pub use std::*;

pub mod io {
    pub use std::io::*;
    pub const DEFAULT_BUF_SIZE: usize = 8 * 1024;
}

mod test_helpers {
    pub fn test_rng() -> rand_xorshift::XorShiftRng {
        use std::hash::{BuildHasher, Hash, Hasher};
        let mut hasher = std::hash::RandomState::new().build_hasher();
        std::panic::Location::caller().hash(&mut hasher);
        let hc64 = hasher.finish();
        let seed_vec = hc64.to_le_bytes().into_iter().chain(0u8..8).collect::<Vec<u8>>();
        let seed: [u8; 16] = seed_vec.as_slice().try_into().unwrap();
        rand::SeedableRng::from_seed(seed)
    }
}
`;

  const moduleSpecs = {
    hash_map: {
      kind: "src_mod",
      file: path.join(stdDir, "src", "collections", "hash", "map", "tests.rs"),
      superImports: "pub use std::collections::hash_map::*;",
    },
    hash_set: {
      kind: "src_mod",
      file: path.join(stdDir, "src", "collections", "hash", "set", "tests.rs"),
      superImports: "pub use std::collections::hash_set::*;",
    },
    io_root: {
      kind: "src_mod",
      file: resolveIoTestFile("mod.rs", ["src", "io", "tests.rs"]),
      superImports: "pub use crate::io::*;",
      patchRaw: (raw) =>
        replaceTopLevelBlock(
          patchAllocIoImports(raw).replace(/^mod (?:buffered|copy|cursor|util);\r?\n/gm, ""),
          /^impl\s+Read\s+for\s+DataAndErrorReader\b/,
          null,
        ),
    },
    io_cursor: {
      kind: "src_mod",
      file: resolveIoTestFile("cursor.rs", ["src", "io", "cursor", "tests.rs"]),
      superImports: "pub use crate::io::*;",
      patchRaw: patchAllocIoImports,
    },
    io_util: {
      kind: "src_mod",
      file: resolveIoTestFile("util.rs", ["src", "io", "util", "tests.rs"]),
      superImports: "pub use crate::io::*;",
      patchRaw: patchAllocIoImports,
    },
    io_copy: {
      kind: "src_mod",
      file: resolveIoTestFile("copy.rs", ["src", "io", "copy", "tests.rs"]),
      superImports: "pub use crate::io::*;",
      patchRaw: patchAllocIoImports,
    },
    io_buffered: {
      kind: "src_mod",
      file: resolveIoTestFile("buffered.rs", ["src", "io", "buffered", "tests.rs"]),
      superImports: "pub use crate::io::*;",
      patchRaw: patchAllocIoImports,
    },
    io_error: {
      kind: "src_mod",
      file: path.join(stdDir, "src", "io", "error", "tests.rs"),
      superImports: "pub use crate::io::*;",
      patchRaw: (raw) =>
        raw.replace(/^use crate::sys::io::\{[^}]*\};\r?\n?/m, ""),
    },
    path: {
      kind: "standalone",
      file: path.join(stdDir, "tests", "path.rs"),
      patchRaw: (raw) =>
        raw
          .replace("#![feature(normalize_lexically)]\n", "")
          .replace("#![feature(path_trailing_sep)]\n", ""),
    },
    error: {
      kind: "standalone",
      file: path.join(stdDir, "tests", "error.rs"),
      patchRaw: (raw) =>
        raw
          .replace("#![feature(error_generic_member_access, error_reporter)]", "#![feature(error_generic_member_access)]")
          .replace("use std::error::{Error, Report, Request};", "use std::error::{Error, Request};"),
    },
    num: {
      kind: "standalone",
      file: path.join(stdDir, "tests", "num.rs"),
    },
    panic: {
      kind: "standalone",
      file: path.join(stdDir, "tests", "panic.rs"),
    },
  };

  for (const modName of activeMods) {
    const spec = moduleSpecs[modName];
    if (!spec) {
      throw new Error(`Unknown std-tests module '${modName}'`);
    }
    const modSkipItems = compileSkippedByMod.get(modName) ?? [];
    if (spec.kind === "standalone") {
      const testsDir = path.join(pkgDir, "tests");
      fs.mkdirSync(testsDir, { recursive: true });
      const dstFile = path.join(testsDir, `std_${modName}.rs`);
      if (modSkipItems.length === 0 && !spec.patchRaw) {
        fs.symlinkSync(spec.file, dstFile);
      } else {
        let raw = fs.readFileSync(spec.file, "utf8");
        if (spec.patchRaw) raw = spec.patchRaw(raw);
        raw = gateCompileSkippedItems(raw, modSkipItems);
        fs.writeFileSync(dstFile, "#![allow(warnings)]\n" + raw);
      }
    } else {
      const shardDir = path.join(pkgDir, "tests", `std_${modName}`);
      const subDir = path.join(shardDir, modName);
      fs.mkdirSync(subDir, { recursive: true });
      if (modSkipItems.length === 0 && !spec.patchRaw) {
        fs.symlinkSync(spec.file, path.join(subDir, "tests.rs"));
      } else {
        let raw = fs.readFileSync(spec.file, "utf8");
        if (spec.patchRaw) raw = spec.patchRaw(raw);
        raw = gateCompileSkippedItems(raw, modSkipItems);
        fs.writeFileSync(path.join(subDir, "tests.rs"), raw);
      }
      fs.writeFileSync(
        path.join(shardDir, "main.rs"),
        `${stdSrcHeader}
mod ${modName} {
    ${spec.superImports}
    mod tests;
}
`,
      );
    }
  }

  const allSkippedTests = [
    ...Object.keys(skiplist.skipped_tests ?? {}),
    ...(isRelease ? Object.keys(skiplist.release_skipped_tests ?? {}) : []),
    ...(isReleaseSpeed ? Object.keys(skiplist.release_speed_skipped_tests ?? {}) : []),
  ];
  // Match both `mod::tests::fn` (src_mod) and standalone test names (`std_<mod>::fn` or bare `fn`).
  const skipTests = allSkippedTests.filter((t) =>
    activeMods.some((m) => t.startsWith(`${m}::`) || !t.includes("::")),
  );
  const activeCompileSkippedCount = Object.keys(compileSkippedTests).filter((t) =>
    activeMods.some((m) => t.startsWith(`${m}::`)),
  ).length;

  return {
    manifestPath: path.join(pkgDir, "Cargo.toml"),
    skipTests,
    skippedModulesCount:
      Object.keys(skiplist.skipped_modules ?? {}).length +
      (isRelease ? releaseSkipped.size : 0),
    skippedTestsCount: skipTests.length + activeCompileSkippedCount,
    enabledModulesSummary: `${activeMods.length} std upstream suites`,
  };
}

function parseCargoMiresOutput(output) {
  const binaries = [];
  let currentBin = null;
  for (const line of output.split("\n")) {
    const runMatch = line.match(/^\s*Running (?:unittests|tests|bin) ([^\s(]+)/);
    if (runMatch) {
      currentBin = runMatch[1];
      continue;
    }
    const resMatch = line.match(
      /^test result: (\w+)\. (\d+) passed; (\d+) failed; (\d+) ignored; \d+ measured; (\d+) filtered out/,
    );
    if (resMatch && currentBin) {
      binaries.push({
        name: currentBin,
        status: resMatch[1],
        passed: Number(resMatch[2]),
        failed: Number(resMatch[3]),
        ignored: Number(resMatch[4]),
        filteredOut: Number(resMatch[5]),
      });
      currentBin = null;
    }
  }

  const diffMatch = output.match(
    /Differential check (PASSED|FAILED)(?: \(\+ stdout parity\))?: (\d+)\/(\d+) tests matched native rustc \((\d+) passed, (\d+) failed, (\d+) ignored\)/,
  );
  const diffFailedMatch = output.match(/error: differential check FAILED \((\d+) mismatch/);

  let passed = binaries.reduce((acc, b) => acc + b.passed, 0);
  let failed = binaries.reduce((acc, b) => acc + b.failed, 0);
  let ignored = binaries.reduce((acc, b) => acc + b.ignored, 0);
  let diffMatched = false;
  let diffTotal = passed + failed + ignored;

  if (diffMatch) {
    diffMatched = diffMatch[1] === "PASSED";
    diffTotal = Number(diffMatch[3]);
    passed = Number(diffMatch[4]);
    failed = Number(diffMatch[5]);
    ignored = Number(diffMatch[6]);
  } else if (diffFailedMatch) {
    diffMatched = false;
  }

  return {
    binaries,
    passed,
    failed,
    ignored,
    diffMatched,
    diffTotal,
  };
}

function stripAnsi(s) {
  return s.replace(/\x1b\[[0-?]*[ -/]*[@-~]/g, "");
}

function flushCapturedStdout(map, key, buf) {
  while (buf.length > 0 && buf[buf.length - 1] === "") {
    buf.pop();
  }
  if (buf.length > 0) {
    map.set(key, buf.join("\n"));
  }
  buf.length = 0;
}

function parseSingleTestLine(trimmed) {
  if (!trimmed.startsWith("test ")) return null;
  const rest = trimmed.slice(5);
  const sep = rest.lastIndexOf(" ... ");
  if (sep === -1) return null;
  const lhs = rest.slice(0, sep);
  const rhs = rest.slice(sep + 5);
  const isShouldPanic = lhs.endsWith(" - should panic");
  const name = (isShouldPanic ? lhs.slice(0, -" - should panic".length) : lhs).trim();
  const validName = name.length > 0 && !/\s/.test(name);
  let outcome = null;
  let ignoreReason = "";
  if (rhs === "ok" || (validName && rhs.endsWith("ok"))) outcome = "ok";
  else if (rhs === "FAILED" || (validName && rhs.endsWith("FAILED"))) outcome = "FAILED";
  else if (rhs === "ignored" || rhs.startsWith("ignored,") || (validName && rhs.endsWith("ignored"))) {
    outcome = "ignored";
    if (rhs.startsWith("ignored,")) {
      ignoreReason = rhs.slice("ignored,".length).trim();
    }
  }
  if (!outcome) return null;
  return { name, outcome, isShouldPanic, ignoreReason };
}

function normalizeBinKey(name) {
  return name.replace(/-/g, "_");
}

function parseMiresMultiBinaryOutput(stdout) {
  const outcomes = new Map(); // `${binKey}::${name}` -> outcome
  const testStdout = new Map();
  const binaries = [];
  let currentBin = "default";
  let inTestBody = false;
  const pending = [];

  for (const rawLine of stdout.split("\n")) {
    const noCr = stripAnsi(rawLine).replace(/\r$/, "");
    const trimmed = noCr.trim();
    const runMatch = trimmed.match(/^Running (?:unittests|tests|bin) ([^\s(]+)/);
    if (runMatch) {
      currentBin = normalizeBinKey(runMatch[1]);
      inTestBody = false;
      pending.length = 0;
      continue;
    }
    if (/^running \d+ tests?$/.test(trimmed)) {
      inTestBody = true;
      pending.length = 0;
      continue;
    }
    if (trimmed === "failures:" || trimmed === "successes:") {
      inTestBody = false;
      pending.length = 0;
      continue;
    }
    const resMatch = trimmed.match(
      /^test result: (\w+)\. (\d+) passed; (\d+) failed; (\d+) ignored; \d+ measured; (\d+) filtered out/,
    );
    if (resMatch) {
      inTestBody = false;
      pending.length = 0;
      binaries.push({
        name: currentBin,
        status: resMatch[1],
        passed: Number(resMatch[2]),
        failed: Number(resMatch[3]),
        ignored: Number(resMatch[4]),
        filteredOut: Number(resMatch[5]),
      });
      continue;
    }
    const parsed = parseSingleTestLine(trimmed);
    if (parsed) {
      const key = `${currentBin}::${parsed.name}`;
      outcomes.set(key, parsed.outcome);
      if (inTestBody) {
        flushCapturedStdout(testStdout, key, pending);
      }
      continue;
    }
    if (inTestBody) {
      pending.push(noCr);
    }
  }
  return { outcomes, testStdout, binaries };
}

function parseRefSingleBinaryOutput(stdout) {
  const outcomes = new Map();
  const shouldPanicIgnored = new Set();
  const testStdout = new Map();
  let state = "running";
  let activeName = null;
  const activeLines = [];
  let pendingTrappedTest = null;

  for (const rawLine of stdout.split("\n")) {
    const noCr = stripAnsi(rawLine).replace(/\r$/, "");
    const trimmed = noCr.trim();
    if (/^running \d+ tests?$/.test(trimmed)) {
      if (activeName) flushCapturedStdout(testStdout, activeName, activeLines);
      activeName = null;
      state = "running";
      continue;
    }
    if (trimmed.startsWith("test result: ")) {
      if (activeName) flushCapturedStdout(testStdout, activeName, activeLines);
      activeName = null;
      state = "summary";
      continue;
    }
    if (trimmed === "successes:" || trimmed === "failures:") {
      if (activeName) flushCapturedStdout(testStdout, activeName, activeLines);
      activeName = null;
      state = state === "running" ? "outputs" : "summary";
      continue;
    }
    if (state === "running") {
      const parsed = parseSingleTestLine(trimmed);
      if (parsed) {
        outcomes.set(parsed.name, parsed.outcome);
        if (
          parsed.outcome === "ignored" &&
          (parsed.isShouldPanic || /unwind/i.test(parsed.ignoreReason))
        ) {
          shouldPanicIgnored.add(parsed.name);
        }
      } else {
        const trapped = trimmed.match(/^test\s+([^\s]+)(?:\s+-\s+should panic)?\s+\.\.\.\s*/);
        if (trapped) {
          pendingTrappedTest = trapped[1];
        }
      }
    } else if (state === "outputs") {
      const hdr = trimmed.match(/^---- (.+) stdout ----$/);
      if (hdr) {
        if (activeName) flushCapturedStdout(testStdout, activeName, activeLines);
        activeName = hdr[1].trim();
        activeLines.length = 0;
      } else if (activeName) {
        activeLines.push(noCr);
      }
    }
  }
  if (activeName) flushCapturedStdout(testStdout, activeName, activeLines);
  return { outcomes, shouldPanicIgnored, testStdout, pendingTrappedTest };
}

function extractRustFnBody(src, fnName) {
  const re = new RegExp(`\\bfn\\s+${fnName}\\b[^{]*\\{`);
  const m = re.exec(src);
  if (!m) return null;
  let depth = 0;
  let started = false;
  for (let i = m.index + m[0].length - 1; i < src.length; i++) {
    if (src[i] === "{") {
      depth++;
      started = true;
    } else if (src[i] === "}") {
      depth--;
      if (started && depth === 0) {
        return src.slice(m.index, i + 1);
      }
    }
  }
  return src.slice(m.index);
}

function candidateSourceFilesForTest(srcPath, testName) {
  const candidates = [];
  if (srcPath) {
    const dir = path.dirname(srcPath);
    const parts = testName.split("::");
    const mods = parts.slice(0, -1);
    for (let len = mods.length; len >= 1; len--) {
      const prefix = mods.slice(0, len);
      candidates.push(path.join(dir, ...prefix.slice(0, -1), `${prefix[prefix.length - 1]}.rs`));
      candidates.push(path.join(dir, ...prefix, "mod.rs"));
      candidates.push(path.join(dir, ...prefix, "tests.rs"));
    }
    candidates.push(srcPath);
  }
  return [...new Set(candidates)];
}

function testGatedOnUnwind(srcPath, testName) {
  const parts = testName.split("::");
  const leaf = parts[parts.length - 1];
  const mods = parts.slice(0, -1);
  const itemRes = [
    new RegExp(`^\\s*(?:pub(?:\\([^)]*\\))?\\s+)?(?:unsafe\\s+)?(?:async\\s+)?fn\\s+${leaf}\\b`),
    ...mods.map((m) => new RegExp(`^\\s*(?:pub(?:\\([^)]*\\))?\\s+)?mod\\s+${m}\\b`)),
  ];
  for (const file of candidateSourceFilesForTest(srcPath, testName)) {
    if (!fs.existsSync(file)) continue;
    const lines = fs.readFileSync(file, "utf8").split("\n");
    for (let i = 0; i < lines.length; i++) {
      if (!itemRes.some((re) => re.test(lines[i]))) continue;
      // Inspect attribute lines immediately preceding this fn/mod item.
      const attrs = [];
      for (let j = i - 1; j >= Math.max(0, i - 12); j--) {
        const t = lines[j].trim();
        if (t.startsWith("#[") || t.startsWith("///") || t === "") {
          attrs.push(t);
        } else {
          break;
        }
      }
      const attrText = attrs.join("\n");
      if (/not\(panic\s*=\s*"abort"\)|panic\s*=\s*"unwind"|cfg_attr\([^)]*panic\s*=\s*"abort"[^)]*ignore/.test(attrText)) {
        return true;
      }
    }
  }
  return false;
}

function testUsesUnwind(srcPath, testName) {
  const leaf = testName.includes("::") ? testName.slice(testName.lastIndexOf("::") + 2) : testName;
  for (const file of candidateSourceFilesForTest(srcPath, testName)) {
    if (!fs.existsSync(file)) continue;
    const src = fs.readFileSync(file, "utf8");
    const body = extractRustFnBody(src, leaf);
    if (body) {
      if (/\b(?:catch_unwind|resume_unwind)\b/.test(body)) return true;
      for (const callMatch of body.matchAll(/\b([a-z_][a-z0-9_]*)\s*\(/g)) {
        const callee = callMatch[1];
        if (callee === leaf) continue;
        const calleeBody = extractRustFnBody(src, callee);
        if (calleeBody && /\b(?:catch_unwind|resume_unwind)\b/.test(calleeBody)) {
          return true;
        }
      }
    }
  }
  return false;
}

function testPrintsRawPointers(srcPath, testName) {
  if (!srcPath) return false;
  const leaf = testName.includes("::") ? testName.slice(testName.lastIndexOf("::") + 2) : testName;
  for (const filePath of candidateSourceFilesForTest(srcPath, testName)) {
    if (!fs.existsSync(filePath)) continue;
    const src = fs.readFileSync(filePath, "utf8");
    const body = extractRustFnBody(src, leaf);
    if (body && /\b(?:e?print(?:ln)?!)\s*\([^)]*\{[^}]*:p\}/.test(body)) {
      return true;
    }
  }
  return false;
}

function normalizePointerHex(text) {
  return text.replace(/\b0x[0-9a-fA-F]+\b/g, (tok) => (/^0x0+$/.test(tok) ? "0x0" : "0x<ptr>"));
}

function stripNativePanicHook(text) {
  if (!text || !text.includes("panicked at ")) return text;
  const lines = text.split("\n");
  const out = [];
  let i = 0;
  while (i < lines.length) {
    if (/^thread '[^']+'(?:\s+\(\d+\))? panicked at .+:$/.test(lines[i])) {
      if (out.length > 0 && out[out.length - 1] === "") {
        out.pop();
      }
      i++;
      if (i < lines.length) {
        const isAssertion = /^assertion\b.*failed/.test(lines[i]);
        i++;
        if (isAssertion) {
          while (i < lines.length && /^(?:\s+(?:left|right):|  )/.test(lines[i])) {
            i++;
          }
        }
      }
      if (
        i < lines.length &&
        /^note: run with `RUST_BACKTRACE=1` environment variable to display a backtrace$/.test(
          lines[i],
        )
      ) {
        i++;
      }
      if (i < lines.length && lines[i] === "stack backtrace:") {
        i++;
        while (
          i < lines.length &&
          (/^   *\d+:/.test(lines[i]) ||
            /^\s+at /.test(lines[i]) ||
            /^note: Some details are omitted, run with `RUST_BACKTRACE=full`/.test(lines[i]))
        ) {
          i++;
        }
      }
      continue;
    }
    out.push(lines[i]);
    i++;
  }
  while (out.length > 0 && out[0] === "") out.shift();
  while (out.length > 0 && out[out.length - 1] === "") out.pop();
  return out.join("\n");
}

function formatStdoutDiff(refOut, miresOut) {
  const refLines = refOut ? refOut.split("\n") : [];
  const miresLines = miresOut ? miresOut.split("\n") : [];
  const maxLen = Math.max(refLines.length, miresLines.length);
  const out = [];
  for (let i = 0; i < maxLen && out.length < 30; i++) {
    if (refLines[i] === miresLines[i]) continue;
    if (refLines[i] !== undefined) out.push(`    -ref  [${i + 1}]: ${refLines[i]}`);
    if (miresLines[i] !== undefined) out.push(`    +mires[${i + 1}]: ${miresLines[i]}`);
  }
  return out.join("\n");
}

function runCargoMiresVsRefTarget({
  cargoMires,
  manifestPath,
  targetDir,
  profile,
  refTarget,
  compareStdout,
  extraCargoArgs = [],
  harnessArgs = [],
  verbose = false,
}) {
  const started = Date.now();
  const triple = refTargetTriple(refTarget);
  const env = { ...process.env };
  delete env.CARGO_INCREMENTAL;
  env.MIRES_WITNESS_CHECK = env.MIRES_WITNESS_CHECK ?? "1";
  env.OVERRIDE_SEED = env.OVERRIDE_SEED ?? "42";

  // 1. Run Mires (without --diff)
  const miresArgs = [
    "mires",
    "test",
    "--manifest-path",
    manifestPath,
    "--target-dir",
    targetDir,
    "--mires-root",
    MIRES_ROOT,
  ];
  if (profile === "release-size" || profile === "release-speed") {
    miresArgs.push("--profile", profile);
  }
  miresArgs.push(...extraCargoArgs);
  if (harnessArgs.length > 0) {
    miresArgs.push("--", ...harnessArgs);
  }

  const miresRes = spawnSync(cargoMires, miresArgs, {
    cwd: REPO_ROOT,
    env,
    encoding: "utf8",
    maxBuffer: 64 * 1024 * 1024,
  });
  if (verbose || miresRes.status !== 0) {
    if (miresRes.stdout) process.stdout.write(miresRes.stdout);
    if (miresRes.stderr) process.stderr.write(miresRes.stderr);
  }
  const miresParsed = parseMiresMultiBinaryOutput(miresRes.stdout ?? "");

  // 2. Compile & run 32-bit reference target
  const refEnv = { ...process.env, CARGO_TERM_COLOR: "never", OVERRIDE_SEED: env.OVERRIDE_SEED };
  delete refEnv.CARGO_INCREMENTAL;
  delete refEnv.RUSTUP_TOOLCHAIN;
  delete refEnv.RUSTC_WRAPPER;

  const refBuildArgs = [
    "test",
    "--no-run",
    ...(triple ? ["--target", triple] : []),
    "--manifest-path",
    manifestPath,
    "--target-dir",
    `${targetDir}-ref-${refTarget}`,
    "--color=never",
    "--message-format=json-render-diagnostics",
  ];
  if (profile === "release-size" || profile === "release-speed") {
    refBuildArgs.push("--release");
  }
  refBuildArgs.push(...extraCargoArgs);

  const buildRes = spawnSync("cargo", refBuildArgs, {
    cwd: REPO_ROOT,
    env: refEnv,
    encoding: "utf8",
    maxBuffer: 64 * 1024 * 1024,
  });
  if (buildRes.status !== 0) {
    if (buildRes.stderr) process.stderr.write(buildRes.stderr);
    return {
      ok: false,
      exitCode: buildRes.status ?? 1,
      durationMs: Date.now() - started,
      binaries: miresParsed.binaries,
      passed: 0,
      failed: 1,
      ignored: 0,
      wasiAbortSkipped: 0,
      diffMatched: false,
      diffTotal: miresParsed.outcomes.size,
    };
  }

  const refBins = [];
  for (const line of (buildRes.stdout ?? "").split("\n")) {
    if (!line.trim().startsWith("{")) continue;
    try {
      const msg = JSON.parse(line);
      if (msg.reason === "compiler-artifact" && msg.profile?.test && msg.executable) {
        const targetName = msg.target?.name ?? path.basename(msg.executable);
        refBins.push({
          binKey: normalizeBinKey(targetName),
          executable: msg.executable,
          srcPath: msg.target?.src_path ?? null,
        });
      }
    } catch {
      // ignore non-JSON lines
    }
  }

  const refOutcomes = new Map();
  const refStdout = new Map();
  const refShouldPanicIgnored = new Set();
  const refWasiAborted = new Set();
  let refAllOk = true;
  const mismatches = [];

  for (const bin of refBins) {
    const skippedSoFar = [];
    let binOk = false;
    for (let attempt = 0; attempt < 256; attempt++) {
      const runHarnessArgs = ["--test-threads=1", ...harnessArgs];
      if (compareStdout) runHarnessArgs.push("--show-output");
      for (const s of skippedSoFar) {
        runHarnessArgs.push("--skip", s);
      }
      const cmd = refTarget === "wasm32-wasip1" ? process.execPath : bin.executable;
      const args =
        refTarget === "wasm32-wasip1"
          ? [WASI_RUNNER, bin.executable, ...runHarnessArgs]
          : runHarnessArgs;
      const runRes = spawnSync(cmd, args, {
        cwd: REPO_ROOT,
        env: refEnv,
        encoding: "utf8",
        maxBuffer: 64 * 1024 * 1024,
        timeout: 180_000,
      });
      if (verbose) {
        if (runRes.stdout) process.stdout.write(runRes.stdout);
        if (runRes.stderr) process.stderr.write(runRes.stderr);
      }
      const parsed = parseRefSingleBinaryOutput(runRes.stdout ?? "");
      for (const [t, o] of parsed.outcomes) refOutcomes.set(`${bin.binKey}::${t}`, o);
      for (const [t, s] of parsed.testStdout) refStdout.set(`${bin.binKey}::${t}`, s);
      for (const t of parsed.shouldPanicIgnored) refShouldPanicIgnored.add(`${bin.binKey}::${t}`);

      if (runRes.status === 0) {
        binOk = true;
        break;
      }
      const isWasiTrap =
        refTarget === "wasm32-wasip1" &&
        parsed.pendingTrappedTest &&
        /WebAssembly trap: unreachable/.test(runRes.stderr ?? "");
      if (isWasiTrap && !skippedSoFar.includes(parsed.pendingTrappedTest)) {
        const trapped = parsed.pendingTrappedTest;
        if (testUsesUnwind(bin.srcPath, trapped)) {
          refWasiAborted.add(`${bin.binKey}::${trapped}`);
          skippedSoFar.push(trapped);
          continue;
        }
      }
      mismatches.push(
        `  ${bin.binKey}: reference ${refTarget} exited with ${runRes.status}: ${(runRes.stderr ?? "").slice(0, 400)}`,
      );
      break;
    }
    if (!binOk) refAllOk = false;
  }

  const refBinsByKey = new Map();
  for (const bin of refBins) {
    refBinsByKey.set(bin.binKey, bin);
  }

  let passed = 0;
  let failed = 0;
  let ignored = 0;
  let wasiAbortSkipped = 0;

  for (const [key, miresOutcome] of miresParsed.outcomes) {
    if (miresOutcome === "ok") passed++;
    else if (miresOutcome === "FAILED") failed++;
    else if (miresOutcome === "ignored") ignored++;

    if (refTarget === "wasm32-wasip1" && (refShouldPanicIgnored.has(key) || refWasiAborted.has(key))) {
      if (miresOutcome === "ok") {
        wasiAbortSkipped++;
      } else {
        mismatches.push(`  ${key}: wasi_abort_skip vs mires=${miresOutcome}`);
      }
      continue;
    }
    const refOutcome = refOutcomes.get(key);
    if (!refOutcome) {
      const sep = key.indexOf("::");
      const binKey = sep !== -1 ? key.slice(0, sep) : "";
      const testName = sep !== -1 ? key.slice(sep + 2) : key;
      const binMeta = refBinsByKey.get(binKey);
      if (
        refTarget === "wasm32-wasip1" &&
        miresOutcome === "ok" &&
        binMeta &&
        testGatedOnUnwind(binMeta.srcPath, testName)
      ) {
        wasiAbortSkipped++;
        continue;
      }
      mismatches.push(`  ${key}: ${refTarget}=MISSING vs mires=${miresOutcome}`);
    } else if (refOutcome !== miresOutcome) {
      if (refTarget === "wasm32-wasip1" && refOutcome === "ignored" && miresOutcome === "ok") {
        const sep = key.indexOf("::");
        const binKey = sep !== -1 ? key.slice(0, sep) : "";
        const testName = sep !== -1 ? key.slice(sep + 2) : key;
        const binMeta = refBinsByKey.get(binKey);
        if (binMeta && testGatedOnUnwind(binMeta.srcPath, testName)) {
          wasiAbortSkipped++;
          continue;
        }
      }
      mismatches.push(`  ${key}: ${refTarget}=${refOutcome} vs mires=${miresOutcome}`);
    } else if (compareStdout && miresOutcome === "ok") {
      const rawRo = refStdout.get(key) ?? "";
      const mo = miresParsed.testStdout.get(key) ?? "";
      let ro = rawRo === mo ? rawRo : stripNativePanicHook(rawRo);
      let cmpMo = mo;
      if (ro !== cmpMo) {
        const sep = key.indexOf("::");
        const binKey = sep !== -1 ? key.slice(0, sep) : "";
        const testName = sep !== -1 ? key.slice(sep + 2) : key;
        const binMeta = refBinsByKey.get(binKey);
        if (binMeta && testPrintsRawPointers(binMeta.srcPath, testName)) {
          ro = normalizePointerHex(ro);
          cmpMo = normalizePointerHex(cmpMo);
        }
      }
      if (ro !== cmpMo) {
        mismatches.push(`  ${key}: stdout mismatch:\n${formatStdoutDiff(ro, cmpMo)}`);
      }
    }
  }

  for (const [key, refOutcome] of refOutcomes) {
    if (!miresParsed.outcomes.has(key)) {
      mismatches.push(`  ${key}: ${refTarget}=${refOutcome} vs mires=MISSING`);
    }
  }

  if (mismatches.length > 0) {
    process.stderr.write(
      `error: differential check vs ${refTarget} FAILED (${mismatches.length} mismatch(es)):\n${mismatches.slice(0, 40).join("\n")}\n`,
    );
  }

  const diffMatched = refAllOk && mismatches.length === 0;
  const ok = miresRes.status === 0 && failed === 0 && diffMatched;
  return {
    ok,
    exitCode: ok ? 0 : miresRes.status || 1,
    durationMs: Date.now() - started,
    binaries: miresParsed.binaries,
    passed,
    failed,
    ignored,
    wasiAbortSkipped,
    diffMatched,
    diffTotal: miresParsed.outcomes.size,
  };
}

function runCargoMiresDiff({
  cargoMires,
  manifestPath,
  targetDir,
  profile,
  compareStdout = false,
  refTarget = "native",
  extraCargoArgs = [],
  harnessArgs = [],
  verbose = false,
}) {
  if (refTarget !== "native" || compareStdout) {
    return runCargoMiresVsRefTarget({
      cargoMires,
      manifestPath,
      targetDir,
      profile,
      refTarget,
      compareStdout,
      extraCargoArgs,
      harnessArgs,
      verbose,
    });
  }

  const args = [
    "mires",
    "test",
    "--diff",
    ...(compareStdout ? ["--compare-stdout"] : []),
    "--manifest-path",
    manifestPath,
    "--target-dir",
    targetDir,
    "--mires-root",
    MIRES_ROOT,
  ];
  if (profile === "release-size" || profile === "release-speed") {
    args.push("--profile", profile);
  }
  args.push(...extraCargoArgs);
  if (harnessArgs.length > 0) {
    args.push("--", ...harnessArgs);
  }

  const env = { ...process.env };
  delete env.CARGO_INCREMENTAL;
  env.MIRES_WITNESS_CHECK = env.MIRES_WITNESS_CHECK ?? "1";
  env.OVERRIDE_SEED = env.OVERRIDE_SEED ?? "42";

  const started = Date.now();
  const res = spawnSync(cargoMires, args, {
    cwd: REPO_ROOT,
    env,
    encoding: "utf8",
    maxBuffer: 64 * 1024 * 1024,
  });
  const durationMs = Date.now() - started;
  const combined = `${res.stdout ?? ""}\n${res.stderr ?? ""}`;

  if (verbose || res.status !== 0) {
    if (res.stdout) process.stdout.write(res.stdout);
    if (res.stderr) process.stderr.write(res.stderr);
  }

  const parsed = parseCargoMiresOutput(combined);
  const ok = res.status === 0 && parsed.failed === 0 && parsed.diffMatched;

  return {
    ok,
    exitCode: res.status ?? 1,
    durationMs,
    wasiAbortSkipped: 0,
    ...parsed,
  };
}

function formatDuration(ms) {
  return `${(ms / 1000).toFixed(1)}s`;
}

function renderScorecard(receipt) {
  const lines = [];
  lines.push(`# Mires Continuous Differential Oracle Scorecard`);
  lines.push("");
  lines.push(
    `- **Tier**: \`${receipt.tier}\` | **Ref Target**: \`${receipt.refTarget}\` | **Compare Stdout**: \`${receipt.compareStdout}\` | **Witness**: \`${receipt.witnessCheck}\` | **Toolchain**: \`${receipt.rustcVersion}\` | **Node**: \`${receipt.nodeVersion}\` | **Commit**: \`${receipt.gitSha}\``,
  );
  lines.push(
    `- **Overall**: ${receipt.allPassed ? "**PASS (100% differential parity)**" : "**FAIL**"} — **${receipt.totals.passed} passed**, ${receipt.totals.failed} failed, ${receipt.totals.ignored} ignored across ${receipt.runs.length} suite×profile runs (${formatDuration(receipt.totals.durationMs)})`,
  );
  lines.push("");
  lines.push("## Suite Summary");
  lines.push("");
  lines.push("| Suite | Profile | Status | Diff Parity | Passed | Failed | Ignored | Skipped | Duration |");
  lines.push("|---|---|---|---:|---:|---:|---:|---:|---:|");
  for (const r of receipt.runs) {
    const status = r.ok ? "PASS" : "FAIL";
    const parity = r.diffMatched ? `${r.diffTotal}/${r.diffTotal}` : "MISMATCH";
    const skipped =
      r.skippedModulesCount || r.skippedTestsCount
        ? `${r.skippedModulesCount}m / ${r.skippedTestsCount}t`
        : "0";
    lines.push(
      `| \`${r.suite}\` | \`${r.profile}\` | ${status} | ${parity} | ${r.passed} | ${r.failed} | ${r.ignored} | ${skipped} | ${formatDuration(r.durationMs)} |`,
    );
  }

  const crateRuns = receipt.runs.filter((r) => r.suite === "crates");
  if (crateRuns.length > 0) {
    lines.push("");
    lines.push("## crates.io Breakdown");
    lines.push("");
    const profiles = [...new Set(crateRuns.map((r) => r.profile))];
    const crateNames = [
      ...new Set(
        crateRuns.flatMap((r) => r.binaries.map((b) => b.name)),
      ),
    ].sort();
    lines.push(
      `| Crate | ${profiles.map((p) => `\`${p}\``).join(" | ")} |`,
    );
    lines.push(`|---|${profiles.map(() => "---:").join("|")}|`);
    for (const cname of crateNames) {
      const cells = profiles.map((prof) => {
        const run = crateRuns.find((r) => r.profile === prof);
        const bin = run?.binaries.find((b) => b.name === cname);
        if (!bin) return "-";
        const tag = bin.failed === 0 && bin.status === "ok" ? "PASS" : "FAIL";
        return `${tag} (${bin.passed}/${bin.passed + bin.failed})`;
      });
      lines.push(`| \`${cname}\` | ${cells.join(" | ")} |`);
    }
  }

  lines.push("");
  return lines.join("\n");
}

function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (!fs.existsSync(opts.cargoMires)) {
    throw new Error(
      `cargo-mires binary not found at ${opts.cargoMires}. Pass --cargo-mires <path> or run 'unset CARGO_INCREMENTAL && bash scripts/build.sh --locked' from the Mires repository root.`,
    );
  }

  fs.mkdirSync(opts.outDir, { recursive: true });
  // Keep ephemeral Cargo build artifacts under target/oracle-work (outside build/)
  // so mires-link's ../build fixture walker never scans thousands of oracle .rlib files.
  const workDir = path.join(REPO_ROOT, "target", "oracle-work");
  fs.mkdirSync(workDir, { recursive: true });

  const sysroot = getRustcSysroot();
  const runs = [];
  const overallStart = Date.now();

  const witnessEnv = process.env.MIRES_WITNESS_CHECK ?? "1";
  const compareStdoutDesc =
    opts.compareStdout === null ? "suite-default (rustc-ui=on)" : opts.compareStdout ? "on" : "off";
  console.log(
    `==> Mires Differential Oracle (tier=${opts.tier}, suites=${opts.suites.join(",")}, profiles=${opts.profiles.join(",")}, ref=${opts.refTarget}, compare-stdout=${compareStdoutDesc}, witness=${witnessEnv})`,
  );

  // Generate per-profile upstream harnesses lazily inside the loop.
  for (const profile of opts.profiles) {
    for (const suite of opts.suites) {
      let res;
      let skippedModulesCount = 0;
      let skippedTestsCount = 0;
      const suiteCompareStdout =
        opts.compareStdout !== null
          ? opts.compareStdout
          : DEFAULT_COMPARE_STDOUT_SUITES.has(suite);

      console.log(
        `  -> [${profile}] ${suite} (ref=${opts.refTarget}, stdout=${suiteCompareStdout ? "on" : "off"}) ...`,
      );

      if (suite === "rustc-ui") {
        res = runCargoMiresDiff({
          cargoMires: opts.cargoMires,
          manifestPath: path.join(__dirname, "rustc-ui", "Cargo.toml"),
          targetDir: path.join(workDir, `target-rustc-ui-${profile}`),
          profile,
          compareStdout: suiteCompareStdout,
          refTarget: opts.refTarget,
          extraCargoArgs: ["--tests"],
          verbose: opts.verbose,
        });
      } else if (suite === "coretests") {
        const coretestsHarness = generateCoretestsHarness(
          workDir,
          sysroot,
          opts.tier,
          profile,
          opts.refTarget,
        );
        const harnessArgs = [];
        for (const t of coretestsHarness.skipTests) {
          harnessArgs.push("--skip", t);
        }
        skippedModulesCount = coretestsHarness.skippedModulesCount;
        skippedTestsCount = coretestsHarness.skippedTestsCount;
        res = runCargoMiresDiff({
          cargoMires: opts.cargoMires,
          manifestPath: coretestsHarness.manifestPath,
          targetDir: path.join(workDir, `target-coretests-${opts.tier}-${profile}`),
          profile,
          compareStdout: suiteCompareStdout,
          refTarget: opts.refTarget,
          extraCargoArgs: ["--tests"],
          harnessArgs,
          verbose: opts.verbose,
        });
      } else if (suite === "alloctests") {
        const alloctestsHarness = generateAlloctestsHarness(
          workDir,
          sysroot,
          opts.tier,
          profile,
          opts.refTarget,
        );
        const harnessArgs = [];
        for (const t of alloctestsHarness.skipTests) {
          harnessArgs.push("--skip", t);
        }
        skippedModulesCount = alloctestsHarness.skippedModulesCount;
        skippedTestsCount = alloctestsHarness.skippedTestsCount;
        res = runCargoMiresDiff({
          cargoMires: opts.cargoMires,
          manifestPath: alloctestsHarness.manifestPath,
          targetDir: path.join(workDir, `target-alloctests-${opts.tier}-${profile}`),
          profile,
          compareStdout: suiteCompareStdout,
          refTarget: opts.refTarget,
          extraCargoArgs: ["--tests"],
          harnessArgs,
          verbose: opts.verbose,
        });
      } else if (suite === "alloc-internal") {
        const allocInternalHarness = generateAllocInternalHarness(
          workDir,
          sysroot,
          opts.tier,
          profile,
        );
        const harnessArgs = [];
        for (const t of allocInternalHarness.skipTests) {
          harnessArgs.push("--skip", t);
        }
        skippedModulesCount = allocInternalHarness.skippedModulesCount;
        skippedTestsCount = allocInternalHarness.skippedTestsCount;
        res = runCargoMiresDiff({
          cargoMires: opts.cargoMires,
          manifestPath: allocInternalHarness.manifestPath,
          targetDir: path.join(workDir, `target-alloc-internal-${opts.tier}-${profile}`),
          profile,
          compareStdout: suiteCompareStdout,
          refTarget: opts.refTarget,
          extraCargoArgs: ["--tests"],
          harnessArgs,
          verbose: opts.verbose,
        });
      } else if (suite === "std-tests") {
        const stdTestsHarness = generateStdTestsHarness(
          workDir,
          sysroot,
          opts.tier,
          profile,
        );
        const harnessArgs = [];
        for (const t of stdTestsHarness.skipTests) {
          harnessArgs.push("--skip", t);
        }
        skippedModulesCount = stdTestsHarness.skippedModulesCount;
        skippedTestsCount = stdTestsHarness.skippedTestsCount;
        res = runCargoMiresDiff({
          cargoMires: opts.cargoMires,
          manifestPath: stdTestsHarness.manifestPath,
          targetDir: path.join(workDir, `target-std-tests-${opts.tier}-${profile}`),
          profile,
          compareStdout: suiteCompareStdout,
          refTarget: opts.refTarget,
          extraCargoArgs: ["--tests"],
          harnessArgs,
          verbose: opts.verbose,
        });
      } else if (suite === "crates") {
        const crateList = opts.tier === "fast" ? FAST_CRATES : ALL_CRATES;
        const extraCargoArgs = [];
        for (const c of crateList) {
          extraCargoArgs.push("--test", c);
        }
        res = runCargoMiresDiff({
          cargoMires: opts.cargoMires,
          manifestPath: path.join(__dirname, "crates", "Cargo.toml"),
          targetDir: path.join(workDir, `target-crates-${profile}`),
          profile,
          compareStdout: suiteCompareStdout,
          refTarget: opts.refTarget,
          extraCargoArgs,
          verbose: opts.verbose,
        });
      }

      const wasiNote = res.wasiAbortSkipped ? `, wasi-abort-skip=${res.wasiAbortSkipped}` : "";
      console.log(
        `     ${res.ok ? "PASS" : "FAIL"}: ${res.passed} passed, ${res.failed} failed, ${res.ignored} ignored (diff=${res.diffMatched ? "OK" : "MISMATCH"}${wasiNote}, ${formatDuration(res.durationMs)})`,
      );

      runs.push({
        suite,
        profile,
        compareStdout: suiteCompareStdout,
        skippedModulesCount,
        skippedTestsCount,
        ...res,
      });
    }
  }

  const allPassed = runs.every((r) => r.ok);
  const receipt = {
    schemaVersion: 1,
    timestamp: new Date().toISOString(),
    tier: opts.tier,
    refTarget: opts.refTarget,
    compareStdout: compareStdoutDesc,
    witnessCheck: witnessEnv,
    gitSha: getGitSha(),
    rustcVersion: getRustcVersion(),
    nodeVersion: process.version,
    allPassed,
    totals: {
      passed: runs.reduce((acc, r) => acc + r.passed, 0),
      failed: runs.reduce((acc, r) => acc + r.failed, 0),
      ignored: runs.reduce((acc, r) => acc + r.ignored, 0),
      wasiAbortSkipped: runs.reduce((acc, r) => acc + (r.wasiAbortSkipped ?? 0), 0),
      durationMs: Date.now() - overallStart,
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
  console.log(`Wrote ${path.relative(REPO_ROOT, receiptPath)} and ${path.relative(REPO_ROOT, scorecardPath)}`);

  if (!allPassed) {
    process.exit(1);
  }
}

try {
  main();
} catch (err) {
  console.error(`oracle runner error: ${err instanceof Error ? err.message : String(err)}`);
  process.exit(1);
}
