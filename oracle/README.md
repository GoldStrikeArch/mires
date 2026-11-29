# Mires Continuous Differential Oracle

`oracle/` continuously verifies semantic equivalence between **native `rustc`**
and **`mires` (Rust → JavaScript)** across six complementary tiers of real
Rust code, using `cargo mires test --diff` and multi-engine JS execution so
every test's pass/fail/ignore outcome and structured output must match native
Rust. Optimizer proof witness replay (`RCGJS_WITNESS_CHECK=1`) is enabled by
default for every run.

## Suites

| Suite | Location | What It Tests |
|---|---|---|
| **`coretests`** | [`oracle/coretests/`](coretests/) | Real upstream `$SYSROOT/lib/rustlib/src/rust/library/coretests/tests/` modules compiled unmodified via symlinks (**1,947 tests** across `dev`, `release-balanced`, and `release-speed`, including `slice`, `mem`, `ptr`, `manually_drop`, `fmt`, `num`, `iter`; **0** `release_skipped_modules`, **0** `release_skipped_tests`); skipped modules/tests are explicitly tracked in [`coretests/skiplist.json`](coretests/skiplist.json). |
| **`alloctests`** | [`oracle/alloctests/`](alloctests/) | Real upstream `$SYSROOT/lib/rustlib/src/rust/library/alloctests/tests/` modules compiled unmodified via symlinks (**647 tests** across `dev`, `release-balanced`, and `release-speed`; **0** `release_skipped_modules`, **0** `release_skipped_tests`, 0 skips in `boxed` and `vec_deque`); skipped modules/tests are explicitly tracked in [`alloctests/skiplist.json`](alloctests/skiplist.json). |
| **`rustc-ui`** | [`oracle/rustc-ui/`](rustc-ui/) | 54 curated `rustc/tests/ui`-style `run-pass` differential tests covering pattern matching, niches, closures, `dyn Trait` & supertrait upcasting, `Rc<str>`/`Arc<str>`, `Drop` & `catch_unwind` (including bounds-check `Assert` unwinding through `Drop` and `[T; 0]::map`), `async` pollers, interior mutability, slices/`str`, collections (`BinaryHeap`, `BTreeMap`, `LinkedList`, `VecDeque`), const eval, and generics. |
| **`crates`** | [`oracle/crates/`](crates/) | **59 popular pure-Rust `crates.io` crates** (`adler2`, `aes`, `ahash`, `aho-corasick`, `base64`, `bincode`, `bitflags`, `blake3`, `brotli`, `bytes`, `chacha20`, `ciborium`, `crc32fast`, `csv`, `earcutr`, `flate2`, `fnv`, `glob`, `globset`, `handlebars`, `hashbrown`, `hashlink`, `hex`, `hkdf`, `hmac`, `indexmap`, `itertools`, `json5`, `lz4_flex`, `md-5`, `memchr`, `minijinja`, `miniz_oxide`, `nom`, `num-bigint`, `ordered-float`, `percent-encoding`, `petgraph`, `postcard`, `pulldown-cmark`, `quick-xml`, `regex`, `regex-lite`, `rmp-serde`, `roxmltree`, `rust_decimal`, `rustc-hash`, `semver`, `serde`/`serde_json`, `sha1`, `sha2`, `smallvec`, `tinytemplate`, `toml`, `toml_edit`, `unicode-ident`, `url`, `uuid`, `yaml-rust2`) pinned in `oracle/crates/Cargo.lock` (**101 tests × 3 profiles**). |
| **`upstream-crates`** | [`oracle/upstream-crates/`](upstream-crates/) | **64 unmodified upstream `crates.io` unit & integration test suites** resolved directly from `oracle/crates/Cargo.lock` (zero vendoring, zero source edits) via [`oracle/run-upstream-crates.mjs`](run-upstream-crates.mjs): **15,254 passing differential tests** across `dev` (64/64 crates, 7,627 tests) + `release-balanced` (64/64 crates, 7,627 tests; **0 `releaseSkippedTests`**), and **2,912 passing tests** per profile in `--tier fast` (7 crates, verified across `dev` and `release-speed`). |
| **`js-ffi`** | [`oracle/js-ffi/`](js-ffi/) | Full **JS ↔ Rust FFI, Multi-Chunk ESM & Multi-Engine Differential Suite** via [`oracle/run-js-ffi.mjs`](run-js-ffi.mjs): `#[js_export]`, `#[js_opaque]`, `HostHandle`, `JsFn` callbacks + 3-frame LIFO exception unwinding, ES6 classes + `Symbol.dispose`, recursive ADTs (`Box<T>`, deep cyclic trees via `MarshalPool`), `BigInt`/float/Unicode/collection (`HashMap` incl. `"__proto__"`, `BTreeMap` in/out, `HashSet`/`BTreeSet` ↔ JS `Set<T>`, `Uint8Array`), `async`/`Promise` interop, multi-chunk `--npm` subpaths, strict `tsc` `.d.mts` verification (+31 `@ts-expect-error` negative checks), executed across **Node (V8) + Bun (JSC) + Deno (V8)** × all 3 profiles (**207/207** case runs). |

Compiler bugs and lowering limits uncovered while building and expanding the
oracle are catalogued with minimal repros in
[`oracle/CRATES-FINDINGS.md`](CRATES-FINDINGS.md).

## Running the Oracle

Build the Mires backend and `cargo-mires` once:

```bash
unset CARGO_INCREMENTAL
bash scripts/build.sh --locked
cargo build --release --locked -p cargo-mires
```

Run the **fast tier** (designed for PR CI — runs `rustc-ui`, a representative
`coretests` & `alloctests` slice, and 16 representative `crates.io` suites in
`dev` profile):

```bash
node oracle/run-oracle.mjs --tier fast
```

Run the **full tier** (designed for scheduled daily CI — runs ALL `coretests`,
`alloctests`, `rustc-ui`, and ALL 59 `crates.io` crates in `dev`,
`release-balanced`, AND `release-speed` profiles with `RCGJS_WITNESS_CHECK=1` —
**8,247 tests**, 100% differential parity):

```bash
node oracle/run-oracle.mjs --tier full
```

Run the **unmodified upstream `crates.io` test suites** (**15,254 tests** across
64 crates in `--tier full` with **0 `releaseSkippedTests`**, **2,912 tests** per
profile in `--tier fast`):

```bash
node oracle/run-upstream-crates.mjs --tier fast
node oracle/run-upstream-crates.mjs --tier full
```

Run the **JS ↔ Rust FFI, multi-chunk ESM & multi-engine (`node`/`bun`/`deno` + `tsc --strict`) suite**:

```bash
node oracle/run-js-ffi.mjs --tier fast --require-tsc
node oracle/run-js-ffi.mjs --tier full --engines node,bun,deno --require-tsc
```

Run the **real-crate benchmark & bundle-size baseline** (raw / gzip-9 / Brotli-11 sizes + Node/Bun/Deno vs LLVM `wasm32` & native Rust throughput with bit-exact checksum parity; see [`oracle/BENCHMARKS.md`](BENCHMARKS.md)):

```bash
node oracle/run-bench.mjs
```

You can also filter to specific suites or profiles (`dev`, `release-balanced`, `release-speed`):

```bash
node oracle/run-oracle.mjs --tier full --only coretests,alloctests
node oracle/run-oracle.mjs --tier full --only crates --profiles release-speed
```

## Outputs

Every run writes:

- `build/oracle/receipt.json` — machine-readable per-suite, per-profile totals,
  durations, witness-check flag, test counts, and differential parity status.
- `build/oracle/scorecard.md` — human-readable Markdown scorecard (published to
  `$GITHUB_STEP_SUMMARY` and uploaded as an artifact in
  [`.github/workflows/oracle.yml`](../.github/workflows/oracle.yml)).

Any compilation failure, runtime failure, witness mismatch, or native-vs-Mires
outcome mismatch fails the runner with a non-zero exit code.

## Policy on Upstream Assertions

Upstream `library/coretests` and `library/alloctests` files are **never edited
or weakened**. The runner generates an ephemeral Cargo package under
`target/oracle-work/` that symlinks directly to the pinned toolchain's
`$SYSROOT/lib/rustlib/src/rust/library/{coretests,alloctests}/tests/` sources
and passes explicit `--skip` flags strictly from `skiplist.json`. As compiler
support improves, delete entries from `skiplist.json` to expand differential
coverage automatically.
