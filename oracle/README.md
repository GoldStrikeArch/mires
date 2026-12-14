# Mires Continuous Differential Oracle

`oracle/` continuously verifies semantic equivalence between **native `rustc`**
and **`mires` (Rust → JavaScript)** across ten complementary tiers of real
Rust code, using `cargo mires test --diff` and multi-engine JS execution across
the canonical 3-profile matrix (**`dev`**, **`release-size`**, **`release-speed`**)
so every test's pass/fail/ignore outcome and structured output must match native
Rust. Optimizer proof witness replay (`MIRES_WITNESS_CHECK=1`) and post-lowering
JS-AST verification (`verify_ast.rs`) are enabled by default for every run.

## Suites

| Suite | Location | What It Tests |
|---|---|---|
| **`coretests`** | [`oracle/coretests/`](coretests/) | Real upstream `$SYSROOT/lib/rustlib/src/rust/library/coretests/tests/` modules compiled unmodified via symlinks across `dev`, `release-size`, and `release-speed` (including `fmt`, `num`, `atomic`, `array`, `slice`, `mem`, `ptr`, `manually_drop`, `iter`; explicit skips tracked in [`coretests/skiplist.json`](coretests/skiplist.json)). |
| **`alloctests`** | [`oracle/alloctests/`](alloctests/) | Real upstream `$SYSROOT/lib/rustlib/src/rust/library/alloctests/tests/` modules compiled unmodified via symlinks across `dev`, `release-size`, and `release-speed` (including `collections`, `rc`, `sort`, `boxed`, `vec_deque`, `slice`, `vec`, `str`, `string`; explicit skips tracked in [`alloctests/skiplist.json`](alloctests/skiplist.json)). |
| **`alloc-internal`** | [`oracle/alloc-internal/`](alloc-internal/) | **237** upstream `$SYSROOT` internal `alloc` unit tests (`btree_map`, `btree_set`, `vec_deque`, `linked_list`) across `dev`, `release-size`, and `release-speed`. |
| **`std-tests`** | [`oracle/std-tests/`](std-tests/) | **173** upstream `$SYSROOT` `std` unit tests (`hash_map`, `hash_set`, `io_*`, `path`, `error`, `num`, `panic`) exercising `mires-std` across `dev`, `release-size`, and `release-speed`. |
| **`rustc-ui`** | [`oracle/rustc-ui/`](rustc-ui/) | 54 curated `rustc/tests/ui`-style `run-pass` differential tests covering pattern matching, niches, closures, `dyn Trait` & supertrait upcasting, `Rc<str>`/`Arc<str>`, `Drop` & `catch_unwind`, `async` pollers, interior mutability, slices/`str`, collections, const eval, and generics. |
| **`rustc-ui-upstream`** | [`oracle/rustc-ui-upstream/`](rustc-ui-upstream/) | **1,069 unmodified pinned upstream `rust-lang/rust@dc3f85158a95` tests** (`tests/ui` + `miri/tests/pass`, SHA-256 verified) via [`oracle/run-rustc-ui-upstream.mjs`](run-rustc-ui-upstream.mjs) across `dev`, `release-size`, and `release-speed` (114 tests / 342 runs in `--tier fast`). |
| **`crates`** | [`oracle/crates/`](crates/) | **95 popular pure-Rust `crates.io` crates** pinned in `oracle/crates/Cargo.lock` covering serialization, compression, parsers/ASTs, regex, async/Pin, IEEE-754 float math/geometry/2D graphics, public-key/AEAD crypto, zero-copy codecs/images/fonts/Wasm, ropes, and layout (20 representative crates in `--tier fast`, all 95 in `--tier full`). |
| **`upstream-crates`** | [`oracle/upstream-crates/`](upstream-crates/) | **101 unmodified upstream `crates.io` unit & integration test suites** resolved directly from `oracle/crates/Cargo.lock` (zero vendoring, zero source edits) via [`oracle/run-upstream-crates.mjs`](run-upstream-crates.mjs) across `dev`, `release-size`, and `release-speed` (0 `skipProfiles`). |
| **`adversarial-safe`** | [`oracle/adversarial-safe/`](adversarial-safe/) | **58 `#![forbid(unsafe_code)]` adversarial safe-Rust stress tests** via [`oracle/run-adversarial-safe.mjs`](run-adversarial-safe.mjs) targeting JS hostility, polluted `Object.prototype`, IEEE-754 FMA/edge cases, `Drop`/`catch_unwind`/double-panic/hooks, async pinning, and `mires-std` edge cases — **1,044/1,044 runs** across Node + Bun + Deno × 3 profiles × clean & polluted prototype (**0 skips**). |
| **`js-ffi`** | [`oracle/js-ffi/`](js-ffi/) | Full **JS ↔ Rust FFI, Multi-Chunk ESM & Multi-Engine Differential Suite** via [`oracle/run-js-ffi.mjs`](run-js-ffi.mjs): `#[js_export]`, `#[js_opaque]`, `HostHandle`, `JsFn` callbacks + LIFO exception unwinding, ES6 classes + `Symbol.dispose`, recursive ADTs (`Box<T>`, deep cyclic trees via `MarshalPool`), `BigInt`/float/Unicode/collection marshaling, `async`/`Promise` interop, multi-chunk `--npm` subpaths, and strict `tsc` `.d.mts` verification (+31 `@ts-expect-error` checks) across **Node (V8) + Bun (JSC) + Deno (V8)** × 3 profiles (**207/207** case runs in `--tier full`). |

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

Run the **fast tier** (designed for PR CI — runs `rustc-ui`, `coretests`, `alloctests`, `alloc-internal`, `std-tests`, and 20 representative `crates.io` suites across `dev`, `release-size`, and `release-speed`):

```bash
node oracle/run-oracle.mjs --tier fast
```

Run the **full tier** (designed for scheduled daily CI — runs ALL `coretests`,
`alloctests`, `alloc-internal`, `std-tests`, `rustc-ui`, and ALL 95 `crates.io`
crates across `dev`, `release-size`, AND `release-speed` with
`MIRES_WITNESS_CHECK=1`):

```bash
node oracle/run-oracle.mjs --tier full
```

Run the **pinned upstream `rustc/tests/ui` + `miri/tests/pass` oracle** (1,069 tests in `--tier full`, 114 tests in `--tier fast`):

```bash
node oracle/run-rustc-ui-upstream.mjs --tier fast
node oracle/run-rustc-ui-upstream.mjs --tier full
```

Run the **unmodified upstream `crates.io` test suites** (101 crates in `--tier full`):

```bash
node oracle/run-upstream-crates.mjs --tier fast
node oracle/run-upstream-crates.mjs --tier full
```

Run the **multi-engine `#![forbid(unsafe_code)]` adversarial safe-Rust stress suite** (58 tests × Node/Bun/Deno × 3 profiles × clean & polluted `Object.prototype`):

```bash
node oracle/run-adversarial-safe.mjs --profiles dev,release-size,release-speed --engines node,bun,deno --polluted-proto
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

You can also filter to specific suites or profiles (`dev`, `release-size`, `release-speed`):

```bash
node oracle/run-oracle.mjs --tier full --only coretests,alloctests
node oracle/run-oracle.mjs --tier full --only crates --profiles release-speed
```

### React browser benchmarks

The standalone [React workloads](react-workloads/) compare Mires `release-speed`,
Mires `no_memo` (also disables flattening), ReScript React, plain React, React
Compiler and hand-optimized React. The build strips `memo`, `useMemo` and
`useCallback` from the hand-written TSX to produce the common input for plain
React and React Compiler. The widget adapters are shared across all builds.

From the repository root with the compiler built, run

```bash
cd oracle/react-workloads
npm ci
npx playwright install chromium
npm run build
npm run smoke
npm run bench
npm run diagnose
npm run paced
```

Use `node run.mjs --only 'Sheet/edit|Canvas/drag' --rounds 2 --out build/subset.json`
and `node report.mjs build/subset.json` for a smaller comparison. Results go to
local `build/` JSON and CSV files. The default timing run rotates the six builds
across six blocks. Each trace warms up for eight updates and measures twenty.
The reports give the median of block medians and pooled p95 in milliseconds.
`commit_ms` includes the synchronous update through React commit. Layout is
cumulative through a forced layout read. Canvas drawing is timed separately.
Input snapshots and correctness checks are outside the timer.

The separate diagnostic build counts React function renders, host elements
receiving fresh props, and DOM mutation records. The paced trading run schedules
updates at 10, 30 and 60 Hz and checks completion through layout against the next
deadline. These measurements exclude browser paint and presentation.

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
