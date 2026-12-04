# Multi-Crate Composed Stress Applications (`examples/apps/`)

This directory contains four non-trivial, `#![forbid(unsafe_code)]`, multi-crate Rust applications compiled to JavaScript via **Mires** (`cargo-mires`). Each application composes real `crates.io` libraries with `#[js_export]` FFI and `mires-std` (`std`) to exercise scale, cross-crate composition, optimization passes, and native-vs-JS differential correctness across `dev`, `release-size`, and `release-speed` on both **Node.js (V8)** and **Bun (JSC)**.

## Applications & Crate Matrix

| App | Domain | Crates Composed | Compiler & Runtime Surfaces Stressed |
| --- | --- | --- | --- |
| [`sql-notebook`](sql-notebook/) | Local-First SQL & CSV Analytics Engine | `sqlparser`, `csv`, `rust_decimal`, `chrono` (`clock`, `std`, `serde`), `serde`, `serde_json`, `mires` | 100+-variant `sqlparser` AST enums (`enum_repr`, switch outlining), `fat_str` parsing, exact 128-bit `Decimal` arithmetic, `chrono` RFC-3339 & `%r` nested statics, `HashMap` `GROUP BY` aggregation, large 200+-row `Vec<Vec<CellValue>>` JS FFI marshaling, `--npm` + `.d.mts` generation |
| [`collab-markdown`](collab-markdown/) | Collaborative Markdown, Rope, Diff & Layout Studio | `ropey` (`unicode_lines`), `pulldown-cmark` (`html`), `similar` (`inline`), `taffy` (`flexbox`, `grid`, `taffy_tree`), `mires` | `Arc::make_mut` copy-on-write rope structural sharing across 13 snapshots, 120 UTF-8↔UTF-16 emoji/CJK cursor edits, Myers line/inline/word diffing, streaming GFM Markdown→HTML, recursive CSS-Grid + Flexbox layout (`Option<f32>` niches), stateful `#[js_export]` ES6 class (`CollabStudio`) |
| [`vector-workbench`](vector-workbench/) | 2D Vector Geometry, Tessellation & Spatial-Index Engine | `glam` (`scalar-math`), `lyon_tessellation`, `rstar`, `mires` | `mires-std/src/num_float.rs` transcendental math (`f32`/`f64` `sin`, `cos`, `atan2`, `hypot`, `mul_add`, `rem_euclid`), tight fill/stroke tessellation loops (`soa_vec`/`partial_escape`), generic R*-tree node splitting & reinsertion over 320 bounding boxes, viewport AABB & kNN queries, typed `Vec<f32>`/`Vec<u32>` + bulk `JsUint8Array` binary FFI |
| [`crypto-vault`](crypto-vault/) | Wasm-Free End-to-End Encrypted Local Vault | `ed25519-dalek` (pure Rust, no SIMD/asm), `chacha20poly1305`, `hkdf`, `sha2`, `hmac`, `postcard`, `serde`, `uuid` (`v4`, `rng-getrandom`), `zeroize` (`derive`), `getrandom`, `mires` (`mires::random`) | Heavy `u64`/`u128` widening curve & AEAD math (`i64_pair`, `u32_demote`), `GenericArray`/`typenum`, `ptr::write_volatile` zeroization, zero-config WebCrypto CSPRNG (`getrandom` + `mires::random` >65 KB chunking + `Uuid::new_v4()`), tamper rejection, binary `Vec<u8>` & `JsUint8Array` envelope FFI, `--npm` + `.d.mts` generation |

## Running End-to-End Verification

First build the compiler and `cargo-mires` once from the repository root:

```bash
unset CARGO_INCREMENTAL
bash scripts/build.sh --locked
cargo build --release --locked -p cargo-mires
```

Run the strict end-to-end matrix across all 4 apps, all 3 build profiles (`dev`, `release-size`, `release-speed`), `RCGJS_WITNESS_CHECK=1`, Node.js (V8), and Bun (JSC, when installed):

```bash
bash scripts/apps-e2e.sh
```

To verify all currently passing cells while skipping only cells blocked by compiler bugs documented in [`discovered-bugs.json`](discovered-bugs.json), or to target specific apps / emit a JSON report:

```bash
bash scripts/apps-e2e.sh --skip-known-bugs
bash scripts/apps-e2e.sh vector-workbench crypto-vault
APPS_E2E_REPORT_JSON=/tmp/apps-e2e-metrics.json bash scripts/apps-e2e.sh --skip-known-bugs
```

### What `scripts/apps-e2e.sh` Verifies Per App

1. **Native `cargo test`**: Runs each app's native Rust test suite and captures its deterministic digest.
2. **Differential unit test parity**: Runs `RCGJS_WITNESS_CHECK=1 cargo mires test --diff --compare-stdout` to verify every unit test outcome and stdout matches native `rustc` byte-for-byte.
3. **Multi-profile ESM compilation**: Compiles each app with `RCGJS_WITNESS_CHECK=1 cargo mires build --profile <dev|release-size|release-speed>` (with per-build timeout guard, plus `--npm` and `.d.mts` / `package.json` validation on `sql-notebook` and `crypto-vault`).
4. **Multi-engine JS verification**: Executes each app's `harness.mjs` under **Node.js (V8)** and **Bun (JSC)**, asserting bit-identical deterministic digest parity with native Rust, interactive FFI / ES6 class / `JsUint8Array` / CSPRNG behavior, and logs raw + gzip bundle sizes.

## Verified Results (at `7d75c583`, Node.js V8 + Bun JSC — **24/24 PASS**)

All 3 Phase 4C bugs (`MIRES-4C-001`, `MIRES-4C-002`, `MIRES-4C-003`) are resolved on `main` (`b5457980` + `7d75c583`). All 4 apps pass 100% of native `cargo test`, `cargo mires test --diff --compare-stdout` (13/13 unit tests with byte-exact stdout parity), and **all 24/24 app × profile × engine cells** (`dev`, `release-size`, `release-speed` × Node + Bun) with `RCGJS_WITNESS_CHECK=1`:

| App | `cargo mires test --diff` | Profile | Deterministic Digest | Raw Size | Gzip Size | Node (V8) | Bun (JSC) |
| --- | --- | --- | --- | ---: | ---: | --- | --- |
| `sql-notebook` | 4/4 PASS | `dev` (`--npm`) | `732c6ce322ceb23e` | 26,551.0 KB | 2,526.3 KB | PASS | PASS |
| `sql-notebook` | 4/4 PASS | `release-size` (`--npm`) | `732c6ce322ceb23e` | 5,734.2 KB | 1,139.8 KB | PASS | PASS |
| `sql-notebook` | 4/4 PASS | `release-speed` (`--npm`) | `732c6ce322ceb23e` | 5,753.6 KB | 1,146.8 KB | PASS | PASS |
| `collab-markdown` | 3/3 PASS | `dev` | `a2b596c52416ba0e` | 21,207.3 KB | 2,033.8 KB | PASS | PASS |
| `collab-markdown` | 3/3 PASS | `release-size` | `a2b596c52416ba0e` | 4,115.8 KB | 843.1 KB | PASS | PASS |
| `collab-markdown` | 3/3 PASS | `release-speed` | `a2b596c52416ba0e` | 4,114.9 KB | 844.3 KB | PASS | PASS |
| `vector-workbench` | 3/3 PASS | `dev` | `deaf3c4add37e600` | 2,548.7 KB | 335.2 KB | PASS | PASS |
| `vector-workbench` | 3/3 PASS | `release-size` | `deaf3c4add37e600` | 562.8 KB | 140.5 KB | PASS | PASS |
| `vector-workbench` | 3/3 PASS | `release-speed` | `deaf3c4add37e600` | 559.0 KB | 140.6 KB | PASS | PASS |
| `crypto-vault` | 3/3 PASS | `dev` (`--npm`) | `9466094de3321c77..` | 3,626.0 KB | 449.5 KB | PASS | PASS |
| `crypto-vault` | 3/3 PASS | `release-size` (`--npm`) | `9466094de3321c77..` | 834.5 KB | 198.9 KB | PASS | PASS |
| `crypto-vault` | 3/3 PASS | `release-speed` (`--npm`) | `9466094de3321c77..` | 889.4 KB | 215.9 KB | PASS | PASS |

See [`discovered-bugs.json`](discovered-bugs.json) for full root-cause notes and resolution commit SHAs for all 3 Phase 4C bugs (`MIRES-4C-001`, `MIRES-4C-002`, and `MIRES-4C-003`, all resolved).
