# Compiler Bugs & Limits Discovered by the Differential Oracle

Every entry below was discovered by compiling and differentially testing real
Rust code (`examples/`, `library/coretests`, `library/alloctests`, `rustc-ui`
patterns, and popular `crates.io` crates) via `cargo mires test --diff` on
pinned nightly `nightly-2026-07-27`.

---

## 1. Resolved Across Architectural Seams 1–5 and Phases 3–5

All original runtime and compile-time bugs, all `release-balanced` /
`release-speed` optimizer timeouts, all major stdlib unwind/vtable/pointer/slice
clusters, POD byte-slice views, static interior provenance, `hashbrown`/RawTable
split-region heap blocks, `memchr` union constants, sized `Arc::from_raw`,
full-unicode `regex`, `Terminator::Assert` unwind cleanup soundness, ZST `[T; 0]`
pointer provenance, generic inlined `unwind_check` normalization, `HashMap`
`"__proto__"` prototype-pollution protection, `BTreeMap` return marshaling,
unified `BoundaryKind` FFI schema + `MarshalPool` (`Box<T>` recursive ADTs,
`HashSet`/`BTreeSet` ↔ JS `Set<T>`), lazy live-address reverse index for
bit-tagged heap pointers, zero-copy `slice::as_chunks` + generalized POD element
DAG + 1-byte enum POD views, `mires-std` `System` allocator + IEEE-754 float
math, and selective fat-slice `&str` pointer/offset provenance (`toml`, `pest`,
`nom`, `tinytemplate`, `coretests`, `alloctests`) have been structurally
resolved and are continuously gated across `core-tests` (**296/296**),
`metamorphic-test.sh` (**89 fast fixtures × 6 profiles**), differential fuzz
families `a`–`h`, the **8,247-test** 3-profile stdlib/crate oracle (`dev`,
`release-balanced`, `release-speed`; **0** `release_skipped_modules`, **0**
`release_skipped_tests`, **59/59 `crates.io` crates**), the **15,254-test**
unmodified upstream `crates.io` suite (**64/64 crates** in both `dev` &
`release-balanced`, **0** `releaseSkippedTests`), and the **207-run**
multi-engine JS-Rust FFI suite (Node + Bun + Deno × 3 profiles + strict `tsc`) —
all with `RCGJS_WITNESS_CHECK=1`:

| Previously Open Issue | Architectural Fix | Now Continuously Verified In |
|---|---|---|
| `#[js_export]` broke Rust-to-Rust callers (`examples/npm-markdown`) | **Seam 1**: External JS export facades separated from pure internal Rust bodies (`export_boundary.rs`, `link.rs`) | `examples/npm-markdown` (`cargo mires test --diff` in CI, dev & release) |
| `BinaryHeap::pop()` silent wrong ordering | **Seam 2/Runtime**: String-keyed field slots (`$o: "elt"`) handled directly in `_run`/`copy`/`copy_nonoverlapping`/`write_bytes`/`compare_bytes` | `423_binary_heap_pop_and_field_copy`, `rustc-ui`, fuzz family `g` |
| `bytes` (`v1.12.2`) runtime panic on `Bytes::drop` | **Seam 4**: Transparent-union indirectness, `_put` `_boxes` registration, fixed-point `typed_heap_enabled` | `oracle/crates` (`bytes`, all 3 profiles) |
| `Box<dyn Any>` over `Vec<u8>` drop refusal | **Seam 4** + `$`-prefixed slot keys: unified `Box<dyn Trait>` / `NativeVec` carrier & drop contract | `424_seam4_box_dyn_dealloc_const_vec`, `rustc-ui` |
| `str::rsplit_once` / reverse pattern searcher abort | **Seam 3**: Scalar reverse `memrchr` in `patches/0005-scalar-memchr.patch` | `443_scalar_memrchr_rsplit`, `coretests::pattern`, `alloctests::{str,string}` |
| `std::panic::catch_unwind` couldn't catch `#[rustc_nounwind]` core panics | **Seam 4**: Cross-realm `WeakSet` distinguishing catchable `js_panic_error` panics from compiler safety aborts + `prune_invoke.rs` landing-pad preservation | `425_catch_unwind_core_panics`, `coretests::num::int_sqrt`, `rustc-ui` |
| `vec![...]` non-const regression (`E0015`) | **Seam 4**: `const fn rcgjs_vec_from_array` in `patches/0023-native-vec.patch` | `424_seam4_box_dyn_dealloc_const_vec` |
| `AlignmentEnum` `-C opt-level=3` JIR constant encoding failure | **Seam 5**: Raw discriminant preservation for `EnumRepr::Number` | `434_const_decoding_completeness`, `coretests::alloc` |
| `BTreeMap` / `BTreeSet` drop & `MaybeUninit::spec_fill` | **Seam 2**: Unified addressable-place rule (`ensure_addressable_cells` in `ssa.rs`) + ZST deref/field projection (`place.rs`) | `422_seam2_btreemap_maybe_uninit_zst_box`, `coretests::fmt::builders`, `alloctests::{autotraits,btree_set_hash,boxed}` |
| `[T]::rotate_left`/`rotate_right` (`MaybeUninit<([usize; 32], [T; 0])>` & windowed `$w` offset) | **Seam 3** + Phase 3: `__rt.uninit_cast` lazy scratch buffers + `$w`-aware array `ptr_add`/`ptr_wrapping_add` | `441`, `457`, `468`, `alloctests::{slice,vec_deque}`, `itertools::permutations`, fuzz family `g` |
| `dyn` trait upcasting, `ptr::from_raw_parts`, const-generic vtable collisions, `url` (`#[track_caller]`), `regex-lite` & `Rc<str>`/`Arc<str>` | **Seam 5**: `JIR_SCHEMA = 25` (`CastKind::DynUpcast { slot }`, `SourceFactId::{FORWARD, NOT_TRACKED}`, `UnsizedTail`, const-generic + `type_id_hash` vtable naming, `0022-typed-rc-slice.patch`) | `430`–`433`, `oracle/crates` (`url`, `regex-lite`), `rustc-ui`, fuzz family `h` |
| `core::net::Ipv6Addr`, `NonZero<char>`, `LinkedList` `Box` transmute, nested array `raw_eq` | **Seam 3**: Layout-driven `pod_codec.rs`, structural aggregate transmute, offset-0 prefix casts, `ArrayBuffer`/`TypedArray` `alloc_zeroed` & views | `440`–`446`, `coretests::{net,num::niche_types}`, `alloctests::linked_list` |
| `jsc-link` `release-balanced` & `release-speed` superlinear latency (>45s–250s) | **Phase 3 Step 1**: `SfpUsagePolicy` (150×), linear CFG collapse (432×), `InternsPool` (500×, 5× less RSS), `OGroupCache`, `PhysicalEvaluator` + batch-and-bisect (>20×), cold-site batching, linear `loop_opt` — **7.3×–34.8× faster, 0B delta** | `oracle` `release-balanced` & `release-speed` (`0` `release_skipped_modules`; `RCGJS_WITNESS_CHECK=1`) |
| `GlobalAlloc::VTable` constants, `coretests::{mem,ptr,manually_drop,future::test_join,any::dyn_type_name}`, `alloctests::{boxed,vec_deque,slice,string::test_retain}` | **Phase 3 Step 2**: `const_vtable_pointer` + `__rt.dyn_from_raw`, 1B struct heap casts (`unscale_1_ind`), `pod_view` string-key support, `lockstep_tails`, `0020` `String::retain`, split `assert_failed` in `0001`, `mires-std` parking token, `TypeKind::Foreign` thin casts/transmutes, `[ThinPtr; N]` provenance (`each_ref`/`each_mut`) | `455`–`459`, `471`, `coretests::{mem,ptr,manually_drop,future,hint,any}`, `alloctests::{boxed (6/6), vec_deque (115/115), slice (105/107), string::test_retain}` |
| `sha2` / RustCrypto `GenericArray`, `semver::Identifier`, `option::as_slice` (incl. `NullNiche`), `map_windows::output_n2`, `alloctests::vec` | **Phase 3 Step 3**: `classify_pod_byte_dag` (`HomogeneousBytes` + `MixedBytePtr`), `_resolve_fm` (incl. `NullNiche`/`SentinelNiche`), empty `chunk_slice`, `transmute_fat_ptr_aggregate`, `PointerExposeProvenance -> u64` `BigInt(...)` | `465`–`471`, `coretests::{option::as_slice, iter::adapters::map_windows::output_n2}`, `alloctests::vec` (150/154), 21 Wave 2 crates |
| `indexmap`, `yaml-rust2`, `hashbrown` 0.15/0.17, `hashlink`, `aho-corasick`, `memchr`, `minijinja`, full-unicode `regex`, `coretests::slice`, + 10 more Wave 3 crates | **Phase 4 #1**: Static interior-offset constant array provenance (`$ms$h...`), static single-element sub-slices, non-ZST `union` constants + lazy inactive union subfields (`__rt.union_field`), split-region `(typed prefix + trailing byte metadata)` RawTable heap allocations, sized `Arc`/`Rc::from_raw` field-back tracking (`__rt.field_ptr`/`unproject_field_or`), `Arc::from(Box<dyn Trait>)`, prefix-pointer `realloc`, `core::slice::align_to` `pod_stride_view` (keeping user `Pair -> Triple` casts fail-closed), live ZST subslice defaulting (`value || []`), and `unroll.rs` Smi-bound soundness fix (`member_len_bounds` requires unconditional IV indexing) | `475`–`481`, `coretests::slice` (198 passing across all 3 profiles), **18 Wave 3 crates** (`indexmap`, `yaml-rust2`, `aho-corasick`, `minijinja`, `regex`, `hashbrown`, `hashlink`, `memchr`, `glob`, `globset`, `postcard`, `bincode`, `ciborium`, `rmp-serde`, `json5`, `tinytemplate`, `toml_edit`, `handlebars`) — **58/58 crates across all 3 profiles** |
| `bitflags` release ICE, `itertools::next_array` `Assert`-unwind drop leak & `[T; 0]::map`, `smallvec::insert_many_panic` release, `indexmap` zero-len `disjoint_mut`, `HashMap<String, V>` `"__proto__"` prototype pollution & drop, `BTreeMap` return marshaling, `JsUint8Array`/`HostHandle`/`[T; N]` `.d.mts` | **Phase 4 #3**: Instantiate generic `data.inlined` callees in `unwind_check.rs`; return non-null aligned dangling address from `__rt.thin(undefined, size)` (+ `offset_from`/`slice_from_parts` ZST guards); wire `Terminator::Assert` `Unwind::Cleanup` edges in `ssa.rs` + `opt::range` `Invoke->Goto` + unwinding-panic-aware `prune_invoke.rs`/`witness.rs`; guard `"__proto__"` via `Object.defineProperty` in `export_boundary.rs`; add `JsBTreeMapEntries` return wrapping (`js-extern-macro` + `export_boundary.rs`); map `JsUint8Array`/`HostHandle`/`[T; N]` in `backend/src/dts.rs`; add `mires-std` `io::read_to_string` | `oracle/upstream-crates` (59/59 crates, 0 skips in `bitflags` & `itertools`), `oracle/js-ffi`, `oracle/rustc-ui` (54/54 × 3 profiles) |
| Divergent `.d.mts` vs `export_boundary.rs` classifiers, `MAX_DEPTH = 16`, missing `Box<T>` / recursive ADTs & `HashSet`/`BTreeSet` ↔ JS `Set<T>` FFI | **Phase 5 Root 3**: Single `BoundaryKind` JIR schema (`JIR_SCHEMA = 26`) driving both `.d.mts` synthesis and `export_boundary.rs`; named deduplicated `MarshalPool` helpers (`$m_in_N`/`$m_out_N`, zero depth ceiling, cyclic ADTs verified at depth 27, 0 bytes on identity exports); sized global `Box<T>` marshaling across typed-heap & raw-alloc modes; `JsSetEntries<T>`/`JsBTreeSetEntries<T>` ↔ JS `Set<T>`; Bun + Deno + `release-speed` upstream CI | `oracle/js-ffi` (**207/207** across Node+Bun+Deno × 3 profiles + 31 `@ts-expect-error` checks), `.github/workflows/oracle.yml` |
| Bit-tagged heap pointers (`Bytes::from(Vec<u8>)`), flat POD `slice::as_chunks` (`encoding_rs`, `yaml-rust2`, `coretests::slice::test_align_to_mut_aliasing`), non-`u8` `GenericArray`, 1B enum POD views (`tinystr`), `indexmap` 4B→8B `partial_eq_and_eq`, `smallvec::test_retain`, `mires-std` `System::alloc` recursion & float math | **Phase 5 Root 2**: Lazy `_live_addrs` reverse index (`resolve_addr` + `_addr_release`, 0 overhead when unused); zero-copy `TypedArray.subarray`/window + nested POD `chunk_slice`; generalized `PodElemDagBuilder`; 1B `EnumRepr::Number` POD views; `dBlk.fresh = false` on unscaled raw byte copies; `sole_field_with_arity` indirect-elem gate + `unsize.rs` peeled-identity short-circuit; `mires-std` direct `System` runtime alloc & pure-Rust IEEE-754 float math (`cbrt`, `abs_sub`, `exp_m1`, `ln_1p`, trig/hyperbolic) | `482`–`485`, `guard_as_chunks` (6/6 metamorphic), `bytes` (1,073/1,073, 0 compiler skips), `encoding_rs` (150/150), `yaml-rust2` (165/165, 0 skips), `indexmap` (144/144, 0 skips), `smallvec` (63/63, 0 skips), `generic-array` (2/2), `tinystr` (6/6), `brotli-decompressor` (31/31), `num-{traits,integer,bigint}` default `std`, `coretests::slice::test_align_to_mut_aliasing` |
| `&str` subslice/literal pointer & offset provenance (`toml`/`winnow`, `pest`, `nom`, `tinytemplate`, `coretests::{char::test_encode_utf8, option::test_get_str}`, `alloctests::str::const_str_ptr`) + `Result<Impossible, E>` uninhabited-variant discriminant fold | **Phase 5 Root 1**: Two-stage interprocedural `&str` provenance demand analysis (`analysis/str_provenance.rs`, `fat_str = false` with 0% regression on `serde_json`, `pulldown-cmark`, `roxmltree`, `regex-lite`, and JS-FFI); selective `{ $b, $o, $l }` fat-slice `&str` lowering with deduplicated `$fs$h...` constants, `StrHostMode::{Bytes, FatSlice}` host/export boundaries, `BTreeMap<String, V>` lookup under `native_vec && !native_string`, unified recursive `value::is_uninhabited`, and hoisted `&[T; N]` const slots | `486_str_subslice_ptr_provenance` (6/6 metamorphic), `oracle/crates/tests/toml.rs` (3/3 × 3 profiles), `pest` (136/136 × 3), `nom` (38/38 × 3, 0 skips), `tinytemplate` (56/56 × 3, 0 skips), `toml@1.2.3+spec-1.1.0` (8/8 × 3, 0 skips), **0 `releaseSkippedTests` across all 64 upstream crates**, `coretests` (**1,947/1,947 × 3**, **0** `release_skipped_tests`), `alloctests` (**647/647 × 3**) |

---

## 2. Remaining Open Issues & Documented Boundaries

### 2.1 Blocked `crates.io` Candidates

| Crate | Version | Status / Root Cause |
|---|---|---|
| `serde_yaml_ng` | `0.10` | `unsafe-libyaml` performs C-style `#[repr(C)]` flattened struct-prefix inheritance casts (`*const yaml_parser_t -> *const yaml_parser_t_prefix` and `yaml_emitter_t -> yaml_emitter_t_prefix`). (Note: `yaml-rust2 = "0.10"` passes 100% across all 3 profiles, including all 165 upstream tests with 0 skips!) |
| `comrak` | `0.38` | Unconditional `slug` dependency pulls in `wasm-bindgen` external JS imports on `wasm32` targets. |
| `nalgebra` | `0.34.2` | Compile refusal (`MIRES-ECO-015`): `MaybeUninit<f64> -> [[f64; N]; M]` (`default_allocator.rs:58`) and `type_id`-guarded `Matrix<Dyn, Dyn> -> Matrix<Const<2>, Const<2>>` / SVD pointer casts (`linalg/svd.rs:132-140`). (`glam`, `euclid`, `kurbo`, `geo`, `lyon`, `spade` all onboarded cleanly.) |
| `bumpalo` | `3.20.4` | Compile refusal (`MIRES-ECO-016`): `bumpalo-3.20.4/src/lib.rs:436`: `JIR encoding declined: a pointer into part of a static is not encoded in a constant (type *const u8)`. |

*(Previously listed `chrono@0.4` and `kdl@6` are now **unlocked**: `chrono@0.4.45` with `features = ["clock", "std", "serde"]` passes 100% across all 3 profiles including 279 unmodified upstream tests; `kdl@6.7.1` with `default-features = false` passes 100% across `dev`, `release-size`, and `release-speed`.)*

### 2.2 Remaining Localized `coretests` & `alloctests` Limits

| Pattern / Stdlib API | Diagnostic / Root Cause | Impacted Suites |
|---|---|---|
| Mixed-width heap block packing (`ThinBox` header+payload) & >16B alignment | `alloctests::thin_box` compiles cleanly (4/16 ZST tests pass), but remaining 12/16 retype one heap block across 4B vtable header + `size != 4` payload or require 64B alignment (>16B granule) | `alloctests::{thin_box, heap}`, `coretests::ptr::{align_offset_various_strides, thin_box}` |
| `Rc::<str>::from_raw` & custom non-slice/str/dyn tails | Compile-time refusal (`guard_rc_str`) because a bare `*const str` carries no enclosing `RcInner` block (sized `Rc::from_raw` / `Arc::from_raw` now work!) | `alloctests::rc` |
| Formatted panic messages stripped by `0001-panic-without-formatting.patch` | `#[should_panic(expected = "...")]` tests expecting formatted slice bounds, `copy_within`, `swap`, or `copy_from_slice` lengths (custom `assert_eq!` messages work) | 2 `coretests::mem`, 14 `coretests::slice`, 2 `alloctests::slice`, 40 `alloctests::str`, 5 `alloctests::string`, 1 `alloctests::vec` |
| Cross-type in-place `Vec::from_iter` specialization & single-threaded `Mutex` | Disabled by `0014-same-type-in-place-collect.patch` / non-reentrant single-thread `Mutex` | 3 `alloctests::vec` tests |
| Linear memory field offsets / misaligned `NonNull` tag pointers / untyped aggregate swaps | JS objects do not have flat linear field addresses; `rt.thin` intentionally aborts on misaligned raw byte offsets (`native-values.test.mjs`), while integer `usize` low-bit tagging (`KIND_VEC = 1`) works via `_live_addrs` | 3 `coretests::mem`, 3 `coretests::ptr` |
| 32-bit vs 64-bit `#[cfg(target_pointer_width)]` tests | Mires targets 32-bit `mires32-unwind` while native host is 64-bit | 1 `macros`, 4 `mem`, 1 `ptr` |
| External `C` `strlen` / `std::os` / `std::sync::{mpsc, UniqueArc, ReentrantLock}` / `rand` | Host/OS/dev-dep APIs outside `mires-std` | `coretests::{array, atomic, error, simd, intrinsics}`, `alloctests::{arc, c_str, c_str2, collections::binary_heap, sort, sync}` |

### 2.3 Remaining Localized Upstream `crates.io` Skips (Baseline 64 Crates + Wave 2C Expansion)

All explicit skips in [`oracle/upstream-crates/manifest.json`](upstream-crates/manifest.json) carry explicit rationales distinguishing host/OS/memory-budget/panic-formatting/intentional-guard boundaries (e.g., `0001` panic message format, `std::env`/`std::fs`/`std::time`/threads, `isize::MAX` OOM probes, 64-bit-only overflow tests, `slab::key_of_zst` ZST address stride, and `encoding_rs::test_utf8_invalid_sequences` long timeout) from genuine compiler bugs cataloged below in §2.4 and [`oracle/crates/discovered-bugs.json`](crates/discovered-bugs.json).

---

### 2.4 Wave 2C Ecosystem Crates Expansion & Newly Discovered Compiler Bugs

Wave 2C expanded differential `crates.io` coverage across previously unrepresented pure-Rust domains:

- **`oracle/crates/` (59 → 95 crate test suites, +36 new suites + `uuid` v4/v7 upgrade)**:
  - **Unlocked crates**: `chrono@0.4.45`, `time@0.3.55`, `rand@0.9.5` (zero-config `getrandom`), `kdl@6.7.1` (`default-features = false`), and `uuid@1.29.3` (`v4`/`v7` via `rng-getrandom`).
  - **Async / Pin / Coroutines**: `futures-util`, `futures-channel`, `futures-executor`, `pin-project-lite`.
  - **Float Math, Linear Algebra, Geometry & 2D Graphics**: `glam`, `euclid`, `kurbo`, `geo`, `lyon_geom` + `lyon_tessellation`, `rustfft`, `spade`.
  - **Public-Key & AEAD Cryptography**: `ed25519-dalek`, `curve25519-dalek`, `chacha20poly1305`, `p256`, `subtle`, `zeroize`.
  - **Zero-Copy Binary Codecs, Images, Fonts & Wasm**: `bytemuck`, `zerocopy`, `png`, `qoi`, `ttf-parser`, `wasmparser`, `borsh`.
  - **Parsers, ASTs, Layout, Ropes & Data Structures**: `sqlparser`, `winnow`, `taffy`, `ropey`, `slotmap`, `roaring`, `similar`, `jiff`.
  - 94 of 95 crate suites (including all 36 new suites except `zerocopy`'s `dev`-only `MIRES-ECO-013`) pass 100% across all 3 canonical profiles (`dev`, `release-size`, `release-speed`) with `RCGJS_WITNESS_CHECK=1`. All 95 crate suites are wired into `oracle/run-oracle.mjs` `ALL_CRATES` (`--tier full`), with 20 representative suites in `FAST_CRATES` (`--tier fast`, including `chrono`, `ed25519_dalek`, `futures_util`, `glam`, `taffy`).
- **`oracle/upstream-crates/manifest.json` (64 → 101 unmodified upstream crates, +37 new suites + 16 existing suites expanded; **0** `skipProfiles`, **12** remaining `releaseSkippedTests` across all 101 crates)**:
  - Re-enabled all 7 stale `debug_assertions` skips across `bytes`, `encoding_rs`, and `num-traits`.
  - Unlocked `lib: true` on 4 of the 11 `"lib": false` crates (`hex`, `litemap`, `rmp-serde`, `tinystr`) and expanded integration test coverage across `base64`, `bincode`, `bytes` (`test_serde`), `flate2`, `hashbrown` (`serde`, `set`), `hashlink` (`serde`), `nom` (`custom_errors`, `mp4`, `reborrow_fold`), `rmp-serde` (`decode`, `encode`), `ryu` (`s2d_test`, `s2f_test`), and `serde_json` (`debug`, `regression`, `test`, +93 tests) using pure-Rust dev-dep helpers (`serde_test`, `serde_bytes`, `pretty_assertions`, `indoc`, `paste`, `hex-literal`, `approx`, `blobby`, etc.) and `enableGetrandom02Custom` in `oracle/run-upstream-crates.mjs`.
  - Added **15 previously-missing existing `oracle/crates/` suites**: `aes`, `chacha20`, `ciborium`, `glob`, `handlebars`, `hkdf`, `hmac`, `json5`, `md-5`, `minijinja`, `quick-xml`, `regex`, `sha1`, `sha2`, `unicode-ident`.
  - Added **22 newly onboarded domain suites**: `borsh`, `chacha20poly1305`, `chrono`, `euclid`, `futures-channel`, `futures-util`, `geo-types`, `glam`, `lyon_geom`, `lyon_tessellation`, `p256`, `pin-project-lite`, `png`, `qoi`, `rand`, `roaring`, `ropey`, `sqlparser`, `subtle`, `taffy`, `ttf-parser`, `zeroize`.
  - *Non-bug upstream tarball / dev-dep exclusions*: `brotli` & `jiff` (published tarballs omit `testdata/`), `blake3` (omits `reference_impl`), `url` & `uuid` (unconditional `wasm_bindgen_test` on `wasm32`), `lz4_flex`/`memchr`/`toml_edit`/`spade`/`slotmap`/`winnow`/`similar`/`wasmparser` (dev-dep tests require `proptest`/`quickcheck`/`snapbox`/`insta`/`wat`), `ahash` (multi-minute statistical avalanche loops), `fnv`/`serde`/`futures-executor` (0 runnable lib tests).

#### Discovered Compiler, Runtime, Optimizer & Stdlib Bugs (`oracle/crates/discovered-bugs.json` — 23/31 Fixed, 8 Open)

| Bug ID | Status | Crate (`version`) | Profile(s) | Kind | Test / Site & Error / Resolution |
|---|---|---|---|---|---|
| `MIRES-ECO-001` | fixed (`eca3e163`) | `bytes` (`1.12.2`), `rmp-serde` (`1.3.1`) | `release-size`, `release-speed` | diff mismatch | Fixed in `rvalue.rs::extract_byte_splat_source` (mutated/borrowed/`Move`-aliased byte arrays no longer fold to constant splat). Removed all 73+6 release skips (`bytes` 1,075/1,075, `rmp-serde` 121/121 across release profiles). |
| `MIRES-ECO-002` | fixed (`e08a9cd9`) | `encoding_rs` (`0.8.44`) | `release-size`, `release-speed` | diff mismatch | Fixed in `loop_opt/hoist.rs::sink_in_loop_block` (added missing WAW check `written_between.contains(dst)`). Removed all 6 release skips (`encoding_rs` 151/150/150, 0 skips). |
| `MIRES-ECO-003` | fixed (`e08a9cd9`) | `regex-syntax` (`0.8.12`) | `release-speed` | diff mismatch | Fixed in `loop_opt/guards.rs::fold_fresh_array_const_reads` (`Vec<(String, String)>` multi-branch `alias_edges` + `Stmt::Labeled` invalidation). Removed all 5 release skips (`regex-syntax` 147/147/147). |
| `MIRES-ECO-004` | fixed (`e08a9cd9`) | `zerocopy` (`0.8.66`), `rand` (`0.9.5`), `ppv-lite86`, `flate2`, `litemap`, `base64` | all 3 | runtime crash | Fixed in `lower/js/{emit,unsize}.rs::try_emit_union_field_pun` (static + dynamic lowering of `zerocopy::util::transmute_unchecked` inactive union field reads). Un-ignored `rand`/`zerocopy` and removed all `MIRES-ECO-004` skips (`rand` 89/89, `litemap` 27/27, `base64` 13/13 in release). |
| `MIRES-ECO-005` | open | `time` (`0.3.55`), `handlebars` (`6.4.4::helper_macro`) | `dev` | compile refusal | `core/src/ptr/const_ptr.rs:49:9`: cannot cast `*const truncated_subsecond_from_nanos::Digits` to `*const [MaybeUninit<u8>; 9]` (passes in release). |
| `MIRES-ECO-006` | fixed (`b5457980`) | `miniz_oxide`, `flate2`, `png`, `hashbrown`, `hashlink`, `handlebars`, `wasmparser` | `release-size`, `release-speed` | compile refusal | Fixed in `opt/partial_escape/slice_sink.rs`; `oracle/crates/tests/wasmparser.rs` un-gated and verified 1/1 across all 3 profiles. |
| `MIRES-ECO-007` | fixed (`e08a9cd9`) | `rustfft` (`6.4.1`) | `release-size`, `release-speed` | compiler crash | Fixed via iterative straight-line `Goto` lowering in `structurizer/src/emit.rs::compile_block_no_loop` + 8 MiB worker thread stacks in `jsc-link/src/par.rs`. Un-gated `oracle/crates/tests/rustfft.rs` (2/2 × 3 profiles). |
| `MIRES-ECO-008` | fixed (`7d75c583`) | `sqlparser` (`0.64.0`) | `release-size`, `release-speed` | compile refusal | Fixed via 1-element array transmute in `unsize.rs` + 15× large-crate link speedup. Un-gated `oracle/crates/tests/sqlparser.rs` (1/1 × 3) and removed `skipProfiles` in `manifest.json` (`152/152 × 3 = 456/456`, 0 skips). |
| `MIRES-ECO-009` | fixed (`7075c567`) | `bytemuck` (`1.25.2`), `geo` (`0.34.0` `BooleanOps`) | all 3 | compile refusal | Fixed via `assert_zero_valid` intrinsic lowering. Added `bytemuck::Zeroable::zeroed()`/`zeroed_box`/`zeroed_vec` (2/2 × 3) and `geo::BooleanOps` (3/3 × 3). |
| `MIRES-ECO-010` | fixed (`e08a9cd9`) | `kdl` (`6.7.1`) | `release-size`, `release-speed` | runtime crash | Fixed via transitive `!R` clone & static-initializer closure in `analysis/str_provenance.rs`. Un-gated `oracle/crates/tests/kdl.rs` (2/2 × 3 profiles). |
| `MIRES-ECO-011` | fixed | `lyon_geom` (`1.0.20`) | `release-size`, `release-speed` | diff mismatch | Fixed in `post_opt/guards.rs::build_folded_range_check` (guard integer tightening on exact integer / `NonNegI31OrNan` so float `t > 0 && t < 1` never folds to `false`). Un-ignored `lyon.rs` (3/3 × 3) and removed all 9 release skips (`lyon_geom` 90/90 × 3, 0 skips). |
| `MIRES-ECO-012` | fixed (`b5457980`) | `similar` (`3.2.1`) | `release-size`, `release-speed` | runtime crash | Fixed in `plan/enum_repr.rs` + `emit.rs`; `oracle/crates/tests/similar.rs` un-gated (4/4 × 3 profiles). |
| `MIRES-ECO-013` | open | `zerocopy` (`0.8.66`) | `dev` | runtime crash | `PacketHeader::ref_from_bytes` fails with `this pointer does not name a valid offset field of the target aggregate` in `dev` (passes in release). |
| `MIRES-ECO-014` | open | `bytemuck` (`1.25.2`) | `release-size`, `release-speed` | runtime crash | `bytemuck::bytes_of(&Vertex)` on 12-byte `#[repr(C)]` struct fails: `cannot view 12-byte non-scalar elements as a byte slice`. |
| `MIRES-ECO-015` | open | `nalgebra` (`0.34.2`) | all 3 | compile refusal | `MaybeUninit<f64> -> [[f64; N]; M]` (`default_allocator.rs:58`) and `type_id`-guarded matrix/SVD pointer casts (`linalg/svd.rs:132-140`). |
| `MIRES-ECO-016` | open | `bumpalo` (`3.20.4`) | all 3 | compile refusal | `bumpalo-3.20.4/src/lib.rs:436`: `JIR encoding declined: a pointer into part of a static is not encoded in a constant (type *const u8)`. |
| `MIRES-ECO-017` | fixed (`b69b6a82`) | `jiff` (`0.2.46` `std`), `lazy_static` (`1.5.1`) | all 3 | stdlib gap | Implemented `OsStr::into_os_string`, `Clone`/`Default`/`From` impls for `Box<OsStr>` and `Box<Path>`, plus `std::sync::ONCE_INIT` in `mires-std`. |
| `MIRES-ECO-018` | open | `hashbrown` (`0.15.5`) | all 3 | runtime crash | `tests/serde.rs::map_serde_tokens_empty`: `this pointer is not a byte view of 8-byte elements, so it cannot be cast back to one`. |
| `MIRES-ECO-019` | open | `rand_chacha` (`0.3.1`), `ciborium::canonical`, `curve25519-dalek`, `ropey::crlf` | all 3 | compile refusal | `rand_chacha-0.3.1/src/chacha.rs:92:27`: cannot cast `*const u32` to `*const [u8; 256]`. |
| `MIRES-ECO-020` | fixed (`b5457980`) | `lyon_geom` (`1.0.20`) | all 3 | runtime crash | Fixed by `c34e53ed` (`erase_indirect` `$es` tagging on offset-0 elements). Removed stale skips (`lyon_geom` 90/90 × 3, 0 skips). |
| `MIRES-ECO-021` | fixed | `glam` (`0.30.10`) | all 3 | diff mismatch | Fixed via `classify_common_pod_elem_dags` in `pod_codec.rs` & `ptr.rs` (`Affine2/3A` ↔ `Cols3/4` common-element POD views). Removed all 4 skips (`glam` 52/52 × 3, 0 skips). |
| `MIRES-ECO-022` | fixed | `lyon_tessellation` (`1.0.23`) | all 3 | diff mismatch | Fixed via string-key `_field_view` in `shim.js::{slice_from_parts,sfp}`, optional `elemOff` in `pod_elem_view`, and `try_pod_elem_field_raw_view` in `place.rs`. Removed all 7 skips (`lyon_tessellation` 191/191 × 3, 0 skips). |
| `MIRES-ECO-023` | open | `zeroize` (`1.9.2`) | all 3 | runtime crash | `tests/zeroize.rs::zeroizing_dyn_trait`: `cannot view 8-byte non-scalar elements as a byte slice`. |
| `MIRES-ECO-024` | fixed | `roaring` (`0.11.5`) | all 3 | diff mismatch | Fixed via `_copy_window` & `$w` window handling in `shim.js::{copy,copy_nonoverlapping,write_bytes}`. Enabled `tests/clone.rs` (`roaring` 42/42 × 3, 0 skips). |
| `MIRES-ECO-025` | fixed (`e08a9cd9`) | `slab` (`0.4.12`) | `release-size`, `release-speed` | infinite loop | Fixed in `loop_opt/hoist.rs` (Round-1 hoisted field-alias escaping & non-fresh local escaping) and `analysis/heap.rs` (demand-driven field-slot boxing under `enum_repr`). Removed `skipProfiles` and `key_of_zst` skip (`45/45` in `dev`, `42/42` in `release-size` & `release-speed`; only the 3 `nv_reserve_arr` `js_abort` `capacity_overflow` `#[should_panic]` tests remain in `releaseSkippedTests`). |
| `MIRES-ECO-026` | fixed (`b5457980`) | `rmp-serde` (`1.3.1`) | `release-size` | compile refusal | Fixed on `b5457980` (`121/121` pass across all 3 profiles). |
| `MIRES-ECO-027` | fixed (`b5457980`) | `nom` (`8.0.0`) | `release-size` | diff mismatch | Fixed on `b5457980` (`38/38` pass across all 3 profiles, 0 skips). |
| `MIRES-ECO-028` | fixed (`eca3e163`) | `ropey` (`1.6.1`) | `release-size`, `release-speed` | diff mismatch | Fixed in `i64_pair.rs::BigIntElideEnv::invalidate_heap` (invalidating call-clobbered spill/module globals). Removed all 48 release skips (`370/368/368`, 0 skips). |
| `MIRES-ECO-029` | fixed (`eca3e163`) | `tinystr` (`0.8.5`) | `release-size`, `release-speed` | diff mismatch | Fixed in `rvalue.rs::extract_byte_splat_source`. Removed all 14 release skips (`24/24/24`, 0 skips). |
| `MIRES-ECO-030` | fixed (`eca3e163`) | `png` (`0.18.1`) | `release-size`, `release-speed` | diff mismatch | Fixed in `rvalue.rs::extract_byte_splat_source`. Removed all 9 release skips (`73/73/73`, 0 release skips). |
| `MIRES-ECO-031` | fixed (`e08a9cd9`) | `brotli` (`8.0.4`) | `release-size`, `release-speed` | diff mismatch | Fixed in `loop_opt/guards.rs` (`alias_edges` + `Stmt::Labeled` invalidation). `oracle/crates/tests/brotli.rs` passes 1/1 across all 3 profiles. |
