# Compiler Bugs & Limits Discovered by the Differential Oracle

Every entry below was discovered by compiling and differentially testing real
Rust code (`examples/`, `library/coretests`, `library/alloctests`, `rustc-ui`
patterns, and popular `crates.io` crates) via `cargo mires test --diff` on
pinned nightly `nightly-2026-07-27`.

---

## 1. Resolved Across Architectural Seams 1–5, Phase 3, and Phase 4

All original runtime and compile-time bugs, all `release-balanced` /
`release-speed` optimizer timeouts, all major stdlib unwind/vtable/pointer/slice
clusters, POD byte-slice views, static interior provenance, `hashbrown`/RawTable
split-region heap blocks, `memchr` union constants, sized `Arc::from_raw`,
full-unicode `regex`, `Terminator::Assert` unwind cleanup soundness, ZST `[T; 0]`
pointer provenance, generic inlined `unwind_check` normalization, `HashMap`
`"__proto__"` prototype-pollution protection, `BTreeMap` return marshaling, and
`.d.mts` typing for `JsUint8Array`/`HostHandle`/`[T; N]` have been structurally
resolved and are continuously gated across `core-tests` (291/291),
`metamorphic-test.sh` (83 fixtures × 6 profiles), differential fuzz families
`a`–`h`, the **8,224-test** 3-profile stdlib/crate oracle (`dev`,
`release-balanced`, `release-speed`, 0 `release_skipped_modules`, **58/58
`crates.io` crates**), the **14,638-test** unmodified upstream `crates.io` suite
(**59/59 crates** in both `dev` & `release-balanced`), and the **189-run**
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
| `bitflags` release ICE, `itertools::next_array` `Assert`-unwind drop leak & `[T; 0]::map`, `smallvec::insert_many_panic` release, `indexmap` zero-len `disjoint_mut`, `HashMap<String, V>` `"__proto__"` prototype pollution & drop, `BTreeMap` return marshaling, `JsUint8Array`/`HostHandle`/`[T; N]` `.d.mts` | **Phase 4 #3**: Instantiate generic `data.inlined` callees in `unwind_check.rs`; return non-null aligned dangling address from `__rt.thin(undefined, size)` (+ `offset_from`/`slice_from_parts` ZST guards); wire `Terminator::Assert` `Unwind::Cleanup` edges in `ssa.rs` + `opt::range` `Invoke->Goto` + unwinding-panic-aware `prune_invoke.rs`/`witness.rs`; guard `"__proto__"` via `Object.defineProperty` in `export_boundary.rs`; add `JsBTreeMapEntries` return wrapping (`js-extern-macro` + `export_boundary.rs`); map `JsUint8Array`/`HostHandle`/`[T; N]` in `backend/src/dts.rs`; add `mires-std` `io::read_to_string` | `oracle/upstream-crates` (**59/59 crates**, 14,638 tests across `dev` + `release-balanced`, 0 skips in `bitflags` & `itertools`), `oracle/js-ffi` (**189/189** Node+Bun+Deno × 3 profiles + 24 `@ts-expect-error` checks), `oracle/rustc-ui` (54/54 × 3 profiles) |

---

## 2. Remaining Open Issues & Documented Boundaries

### 2.1 Blocked `crates.io` Candidates

| Crate | Version | Status / Root Cause |
|---|---|---|
| `toml` | `0.8` / `1.2` | Compiles cleanly; at runtime `winnow::stream::Offset::offset_from` computes token spans by subtracting raw addresses of `&str` subslices (`sub.as_ptr() as usize - base.as_ptr() as usize`), which breaks under primitive JS string representation once subslices materialize distinct byte buffers. (Note: `toml_edit = "0.22"` passes 100% across all 3 profiles!) |
| `serde_yaml_ng` | `0.10` | `unsafe-libyaml` performs C-style `#[repr(C)]` flattened struct-prefix inheritance casts (`*const yaml_parser_t -> *const yaml_parser_t_prefix` and `yaml_emitter_t -> yaml_emitter_t_prefix`). (Note: `yaml-rust2 = "0.10"` passes 100% across all 3 profiles!) |
| `chrono` (`alloc`) | `0.4` | Upstream `rustc` ICE on `mires32-unwind` (`unexpected sort of node in type_of(): Synthetic`). |
| `comrak` | `0.38` | Unconditional `slug` dependency pulls in `wasm-bindgen` external JS imports on `wasm32` targets. |
| `kdl` | `6` | Default `miette` dependency pulls in `anstyle-query` / `is_terminal_polyfill` (`&OsStr: Default` / `std::os::unix` absent on `mires32-unwind`). |

### 2.2 Remaining Localized `coretests` & `alloctests` Limits

| Pattern / Stdlib API | Diagnostic / Root Cause | Impacted Suites |
|---|---|---|
| Mixed-width heap block packing (`ThinBox` header+payload) & >16B alignment | `alloctests::thin_box` compiles cleanly (4/16 ZST tests pass), but remaining 12/16 retype one heap block across 4B vtable header + `size != 4` payload or require 64B alignment (>16B granule) | `alloctests::{thin_box, heap}`, `coretests::ptr::{align_offset_various_strides, thin_box}` |
| `Rc::<str>::from_raw` & custom non-slice/str/dyn tails | Compile-time refusal (`guard_rc_str`) because a bare `*const str` carries no enclosing `RcInner` block (sized `Rc::from_raw` / `Arc::from_raw` now work!) | `alloctests::rc` |
| Formatted panic messages stripped by `0001-panic-without-formatting.patch` | `#[should_panic(expected = "...")]` tests expecting formatted slice bounds, `copy_within`, `swap`, or `copy_from_slice` lengths (custom `assert_eq!` messages work) | 2 `coretests::mem`, 14 `coretests::slice`, 2 `alloctests::slice`, 40 `alloctests::str`, 5 `alloctests::string`, 1 `alloctests::vec` |
| `guard_as_chunks` aliasing safety boundary | Intentional fail-closed boundary on `slice::align_to_mut::<[u8; 2]>()` | 1 `coretests::slice` (`test_align_to_mut_aliasing`) |
| Cross-type in-place `Vec::from_iter` specialization & single-threaded `Mutex` | Disabled by `0014-same-type-in-place-collect.patch` / non-reentrant single-thread `Mutex` | 3 `alloctests::vec` tests |
| Linear memory field offsets / pointer bit-tagging / untyped aggregate swaps | JS objects do not have flat linear byte addresses or low-bit pointer tagging | 3 `coretests::mem`, 3 `coretests::ptr` |
| 32-bit vs 64-bit `#[cfg(target_pointer_width)]` tests | Mires targets 32-bit `mires32-unwind` while native host is 64-bit | 1 `macros`, 4 `mem`, 1 `ptr` |
| External `C` `strlen` / `std::os` / `std::sync::{mpsc, UniqueArc, ReentrantLock}` / `rand` | Host/OS/dev-dep APIs outside `mires-std` | `coretests::{array, atomic, error, simd, intrinsics}`, `alloctests::{arc, c_str, c_str2, collections::binary_heap, sort, sync}` |

### 2.3 Remaining Findings Surfaced by Unmodified Upstream Crates & JS-FFI

| Category | Status / Root Cause | Impacted Suites |
|---|---|---|
| `slice::as_chunks::<N>()` over flat POD slices | `__rt.chunk_slice` requires pre-chunked nested arrays (`guard_as_chunks` boundary); blocks flat byte/u16 chunking | `encoding_rs` (113/151 tests), `yaml-rust2` (2 BOM tests) |
| Release `&str` literal/subslice pointer identity | Under `-C opt-level=3`, identical `&str` literals/substrings can materialize distinct byte buffers, breaking `ptr::eq` / raw address subtraction | `pest` (17 tests), `tinytemplate` (6 tests), `nom` (3 tests) |
| Low-bit pointer tagging (`KIND_VEC = 1`) on heap blocks | `Bytes::from(Vec<u8>)` / `BytesMut::freeze()` masks bit 0 off `AtomicPtr`, stripping JS heap-block provenance | `bytes` (~45 tests; 990 other tests pass!) |
| Localized upstream runtime/codegen bugs | `indexmap` 4B→8B `partial_eq_and_eq` (2 tests), `smallvec::test_retain` (1 test), `slab::key_of_zst` (1 test), `tinystr`/`utf_types` 1B byte-view cast-back, `generic-array` non-`u8` cast, `mires-std` `System::alloc` custom-allocator recursion & `f32`/`f64::{cbrt,abs_sub}` | Tracked explicitly in `oracle/upstream-crates/manifest.json` |
| Missing `#[js_export]` collection/box marshaling | `HashSet<T>`, `BTreeSet<T>`, and `Box<T>` (recursive enums) do not yet have `#[js_export]` boundary adapters | Future FFI expansion |
