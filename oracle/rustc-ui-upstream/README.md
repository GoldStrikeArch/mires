# Upstream `rustc/tests/ui` & `miri/tests/pass` Differential Oracle

This directory defines a pinned, zero-bloat differential oracle ingesting **1,041 real, 100% unmodified upstream safe-Rust tests** directly from [`rust-lang/rust`](https://github.com/rust-lang/rust) commit `dc3f85158a955a87a6e4363af1fbe9cf2d063cce` (the exact commit of our pinned `nightly-2026-07-27` toolchain):

- **967 `tests/ui/` (`//@ run-pass`) tests** across 35 semantic categories (`drop`, `pattern`, `match`, `closures`, `coercion`, `consts`, `async-await`, `generics`, `traits`, `lifetimes`, `nll`, `repr`, `mir`, `destructuring-assignment`, `let-else`, `for-loop-while`, `loops`, `enum`, `enum-discriminant`, `structs`, `structs-enums`, `tuple`, `array-slice-vec`, `iterators`, `recursion`, `impl-trait`, `associated-types`, `associated-consts`, `const-generics`, `generic-associated-types`, `dropck`, `or-patterns`, `panics`, `functions-closures`, `try-trait`).
- **74 `src/tools/miri/tests/pass/` tests** (pure safe-Rust pass tests).

## Design

- **Zero repo bloat & cryptographic pinning**: No upstream `.rs` files are committed to this repository. [`manifest.json`](manifest.json) pins the exact `rustcCommit`, upstream path, edition (`2015`/`2018`/`2021`/`2024`), category, tier (`fast` or `full`), and SHA-256 digest of every test file.
- **Automatic caching**: [`oracle/run-rustc-ui-upstream.mjs`](../run-rustc-ui-upstream.mjs) caches downloaded files under gitignored `target/oracle-work/rustc-ui-upstream-cache/` (reusing a local shallow sparse checkout if present, or fetching directly from `raw.githubusercontent.com` with strict SHA-256 verification).
- **Edition-aware sharded differential execution**: Unmodified upstream files are bundled (~30 tests per Cargo `[[test]]` shard) into ephemeral per-edition Cargo packages (`ed2015`, `ed2018`, `ed2021`, `ed2024`), wrapping each test verbatim inside `pub mod <id> { <verbatim upstream source> #[test] fn run() { self::main(); } }` and executing via `cargo mires test --diff` with `RCGJS_WITNESS_CHECK=1`.
- **Transparent bug accounting**: Every real safe-Rust upstream test that exposes a Mires compiler bug, stdlib surface gap, or harness/allocator incompatibility is documented in [`discovered-bugs.json`](discovered-bugs.json) and `skippedTests` in [`manifest.json`](manifest.json) with exact root-cause notes.

## Usage

```bash
# Fast tier (102 representative tests across all 36 categories; default profile: dev)
node oracle/run-rustc-ui-upstream.mjs --tier fast
node oracle/run-rustc-ui-upstream.mjs --tier fast --profiles dev,release-size,release-speed

# Full tier (all 1,041 upstream tests; default profiles: dev,release-size,release-speed)
node oracle/run-rustc-ui-upstream.mjs --tier full
node oracle/run-rustc-ui-upstream.mjs --tier full --profiles dev,release-speed

# Filter by category or source
node oracle/run-rustc-ui-upstream.mjs --tier full --only miri-pass,drop,closures --profiles dev

# Reuse prebuilt Mires compiler binaries from another checkout
MIRES_ROOT=/path/to/mires node oracle/run-rustc-ui-upstream.mjs --tier fast

# Re-curate manifest from a shallow sparse checkout
node oracle/rustc-ui-upstream/curate.mjs --fetch
```

Outputs are written to `build/oracle/rustc-ui-upstream-receipt.json` and `build/oracle/rustc-ui-upstream-scorecard.md`. The runner exits non-zero on any compilation failure, runtime failure, witness mismatch, or native-vs-Mires outcome mismatch.
