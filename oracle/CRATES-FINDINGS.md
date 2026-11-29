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
| `chrono` (`alloc`) | `0.4` | Upstream `rustc` ICE on `mires32-unwind` (`unexpected sort of node in type_of(): Synthetic`). |
| `comrak` | `0.38` | Unconditional `slug` dependency pulls in `wasm-bindgen` external JS imports on `wasm32` targets. |
| `kdl` | `6` | Default `miette` dependency pulls in `anstyle-query` / `is_terminal_polyfill` (`&OsStr: Default` / `std::os::unix` absent on `mires32-unwind`). |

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

### 2.3 Remaining Localized Upstream `crates.io` Skips (33 / 7,660 tests; 0 `releaseSkippedTests`)

All 33 explicit skips remaining across the 64 unmodified upstream crates (`dev` = 33, `release-balanced` = 33, **0 release-only skips**) are host/OS/memory-budget/panic-formatting/intentional-guard boundaries tracked with rationales in [`oracle/upstream-crates/manifest.json`](upstream-crates/manifest.json) (e.g., `0001` panic message format, `std::env`/`std::fs`/`std::time`/threads, `isize::MAX` OOM probes, 64-bit-only overflow tests, `slab::key_of_zst` ZST address stride, and `encoding_rs::test_utf8_invalid_sequences` long timeout).
