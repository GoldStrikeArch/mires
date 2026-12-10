# Compiler Compatibility Ledger & Documented Boundaries

This ledger records live compatibility boundaries discovered by differentially testing real Rust code (`library/coretests`, `library/alloctests`, `rustc-ui`, and upstream `crates.io` suites) via `cargo mires test --diff` on pinned nightly `nightly-2026-07-27`.

See [`oracle/README.md`](README.md) for live suite coverage (`coretests`, `alloctests`, `alloc-internal`, `std-tests`, `rustc-ui`, 1,069 pinned upstream `rustc-ui`/`miri-pass` tests, 96 `oracle/crates/` suites, 101 unmodified upstream `crates.io` suites, 58 multi-engine adversarial safe-Rust stress tests, and 207 multi-engine JS↔Rust FFI runs + strict `tsc`, all gated with `RCGJS_WITNESS_CHECK=1`).

---

## 1. Blocked `crates.io` Candidates

| Crate | Version | Status / Root Cause |
|---|---|---|
| `serde_yaml_ng` | `0.10` | `unsafe-libyaml` performs C-style `#[repr(C)]` flattened struct-prefix inheritance casts (`*const yaml_parser_t -> *const yaml_parser_t_prefix` and `yaml_emitter_t -> yaml_emitter_t_prefix`). (`yaml-rust2 = "0.10"` passes 100% across all 3 profiles, including all 165 upstream tests with 0 skips.) |
| `comrak` | `0.38` | Unconditional `slug` dependency pulls in `wasm-bindgen` external JS imports on `wasm32` targets. |
| `bumpalo` | `3.20.4` | Deferred runtime boundary (`MIRES-ECO-016`): `EMPTY_CHUNK` static interior byte-pointer constant plus heterogeneous sub-allocations and `reset()` reuse inside a single slab conflict with Mires's single-element-size retype-once heap-block contract (`ChunkFooter` size 32 at offset `464 % 32 == 16`). |

---

## 2. Localized `coretests` & `alloctests` Boundaries

| Pattern / Stdlib API | Diagnostic / Root Cause | Impacted Suites |
|---|---|---|
| Mixed-width heap block packing (`ThinBox` header+payload) & >16B alignment | `alloctests::thin_box` passes ZST cases (4/16), while remaining 12/16 retype one heap block across a 4B vtable header + `size != 4` payload or require 64B alignment (>16B granule) | `alloctests::{thin_box, heap}`, `coretests::ptr::{align_offset_various_strides, thin_box}` |
| `Rc::<str>::from_raw` & custom non-slice/str/dyn tails | Compile-time refusal (`guard_rc_str`): a bare `*const str` carries no enclosing `RcInner` block (sized `Rc::from_raw` / `Arc::from_raw` are supported) | `alloctests::rc` |
| Formatted panic messages stripped by `0001-panic-without-formatting.patch` | `#[should_panic(expected = "...")]` tests expecting formatted slice bounds, `copy_within`, `swap`, or `copy_from_slice` lengths (custom `assert_eq!` messages work) | `coretests::{mem, slice}`, `alloctests::{slice, str, string, vec}` |
| Cross-type in-place `Vec::from_iter` specialization & single-threaded `Mutex` | Disabled by `0014-same-type-in-place-collect.patch` / non-reentrant single-thread `Mutex` | `alloctests::vec` |
| Linear memory field offsets / misaligned `NonNull` tag pointers / untyped aggregate swaps | JS objects do not have flat linear field addresses; `__rt.thin` intentionally aborts on misaligned raw byte offsets (`native-values.test.mjs`), while integer `usize` low-bit tagging works via `_live_addrs` | `coretests::{mem, ptr}` |
| 32-bit vs 64-bit `#[cfg(target_pointer_width)]` tests | Mires targets 32-bit `mires32-unwind` / `wasm32` while native host is 64-bit | `coretests::{macros, mem, ptr}` |
| External `C` `strlen` / `std::os` / `std::sync::{mpsc, UniqueArc, ReentrantLock}` / `rand` | Host/OS/dev-dep APIs outside `mires-std` | `coretests::{array, atomic, error, simd, intrinsics}`, `alloctests::{arc, c_str, c_str2, collections::binary_heap, sort, sync}` |

---

## 3. Localized Upstream `crates.io` Skips & Exclusions

- All explicit skips in [`oracle/upstream-crates/manifest.json`](upstream-crates/manifest.json) carry explicit rationales separating host/OS/memory-budget/panic-formatting/intentional-guard boundaries (such as `0001` panic message format, `std::env`/`std::fs`/`std::time`/threads, `isize::MAX` OOM probes, 64-bit-only overflow tests, and `encoding_rs::test_utf8_invalid_sequences` long timeout) from compiler defects tracked in [`oracle/crates/discovered-bugs.json`](crates/discovered-bugs.json).
- *Non-bug upstream tarball / dev-dep exclusions:* `brotli` & `jiff` (published tarballs omit `testdata/`), `blake3` (omits `reference_impl`), `url` & `uuid` (unconditional `wasm_bindgen_test` on `wasm32`), `lz4_flex`/`memchr`/`toml_edit`/`spade`/`slotmap`/`winnow`/`similar`/`wasmparser` (dev-dep tests require `proptest`/`quickcheck`/`snapbox`/`insta`/`wat`), `ahash` (multi-minute statistical avalanche loops), and `fnv`/`serde`/`futures-executor` (0 runnable lib tests).
