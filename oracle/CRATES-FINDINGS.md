# Compiler Bugs & Limits Discovered by the Differential Oracle

Every entry below was discovered by compiling and differentially testing real
Rust code (`examples/`, `library/coretests`, `library/alloctests`, `rustc-ui`
patterns, and popular `crates.io` crates) via `cargo mires test --diff` on
pinned nightly `nightly-2026-07-27`.

---

## 1. Resolved in the Architectural Track (Seams 1–5) & Phase 3 (Scalability, Unwind/VTable, POD Byte Views)

All original high/medium-severity runtime and compile-time bugs, all 5
`release-balanced` optimizer timeouts, all major stdlib unwind/vtable/pointer
clusters, and POD byte-slice views (`sha2`, RustCrypto, `semver`) have been
structurally resolved and are now continuously gated across `core-tests`
(284/284), `metamorphic-test.sh` (6 profiles including `llvm-wasm32`), and the
**5,047-test** continuous differential oracle (0 `release_skipped_modules`,
40/40 `crates.io` crates):

| Previously Open Issue | Architectural Fix | Now Continuously Verified In |
|---|---|---|
| `#[js_export]` broke Rust-to-Rust callers (`examples/npm-markdown`) | **Seam 1**: External JS export facades separated from pure internal Rust bodies (`export_boundary.rs`, `link.rs`) | `examples/npm-markdown` (`cargo mires test --diff` in CI, dev & release) |
| `BinaryHeap::pop()` silent wrong ordering | **Seam 2/Runtime**: String-keyed field slots (`$o: "elt"`) handled directly in `_run`/`copy`/`copy_nonoverlapping`/`write_bytes`/`compare_bytes` | `423_binary_heap_pop_and_field_copy`, `rustc-ui` |
| `bytes` (`v1.12.2`) runtime panic on `Bytes::drop` | **Seam 4**: Transparent-union indirectness (`place.rs`/`intrinsics.rs`), `_put` `_boxes` registration, fixed-point `typed_heap_enabled` | `oracle/crates` (`bytes`, dev & release) |
| `Box<dyn Any>` over `Vec<u8>` drop refusal | **Seam 4** + `$`-prefixed slot keys: unified `Box<dyn Trait>` / `NativeVec` carrier & drop contract | `424_seam4_box_dyn_dealloc_const_vec`, `rustc-ui` |
| `str::rsplit_once` / reverse pattern searcher abort | **Seam 3**: Scalar reverse `memrchr` in `patches/0005-scalar-memchr.patch` | `443_scalar_memrchr_rsplit`, `coretests::pattern`, `alloctests::{str,string}`, `rustc-ui` |
| `std::panic::catch_unwind` couldn't catch `#[rustc_nounwind]` core panics | **Seam 4**: Cross-realm `WeakSet` distinguishing catchable `js_panic_error` panics from compiler safety aborts + `prune_invoke.rs` landing-pad preservation | `425_catch_unwind_core_panics`, `coretests::num::int_sqrt` (20/20), `rustc-ui` |
| `vec![...]` non-const regression (`E0015`) | **Seam 4**: `const fn rcgjs_vec_from_array` in `patches/0023-native-vec.patch` | `424_seam4_box_dyn_dealloc_const_vec` |
| `AlignmentEnum` `-C opt-level=3` JIR constant encoding failure | **Seam 5**: Raw discriminant preservation for `EnumRepr::Number` in `backend/src/jir/encode/constant.rs` | `434_const_decoding_completeness`, `coretests::alloc` (release-balanced) |
| `BTreeMap` / `BTreeSet` drop & `MaybeUninit::spec_fill` (`address of direct value not in cell`) | **Seam 2**: Unified addressable-place rule (`ensure_addressable_cells` in `ssa.rs`) + ZST deref/field projection (`place.rs`) | `422_seam2_btreemap_maybe_uninit_zst_box`, `coretests::fmt::builders`, `alloctests::{autotraits,btree_set_hash,boxed}` |
| `[T]::rotate_left`/`rotate_right` (`MaybeUninit<([usize; 32], [T; 0])>` & windowed `$w` offset) | **Seam 3** + Phase 3: `__rt.uninit_cast` lazy scratch buffers + `$w`-aware array `ptr_add`/`ptr_wrapping_add` in `ptr.rs` | `441`, `457`, `468`, `alloctests::{slice,vec_deque}`, `itertools::permutations` |
| `dyn` trait upcasting, `ptr::from_raw_parts`, const-generic vtable collisions | **Seam 5**: `JIR_SCHEMA = 25` (`CastKind::DynUpcast { slot }`, `DynMetadata` transparency, `pointer_from_parts`, const-generic + `type_id_hash` vtable naming in `naming.rs`) | `431`, `432`, `coretests::iter::traits::iterator` (42/42), `rustc-ui` |
| `url` (`#[track_caller]` ABI mismatch) | **Seam 5**: Explicit `SourceFactId::{FORWARD, NOT_TRACKED}` sentinels (`JIR_SCHEMA = 25`) | `430_track_caller_explicit_abi`, `oracle/crates` (`url`, dev & release) |
| `regex-lite` & `Rc<str>` / `Arc<str>` (`str`-tail DSTs) | **Seam 5**: Generalized `UnsizedTail` + direct `[u8]`-tail → `str`-tail cast in `0022-typed-rc-slice.patch` | `433_str_tail_dst`, `oracle/crates` (`regex-lite`, dev & release), `rustc-ui` |
| `core::net::Ipv6Addr`, `NonZero<char>`, `LinkedList` `Box` transmute, nested array `raw_eq` | **Seam 3**: Layout-driven `pod_codec.rs`, structural aggregate transmute, offset-0 prefix casts, `ArrayBuffer`/`TypedArray` `alloc_zeroed` & views | `440`–`446`, `coretests::{net,num::niche_types}`, `alloctests::linked_list`, `rustc-ui` |
| `jsc-link` `release-balanced` & `release-speed` superlinear latency (>45s–250s on `fmt`/`num`/`str`/`iter::adapters`) | **Phase 3 Step 1**: Single-pass `SfpUsagePolicy` closure tracking (150×), linear `collapse_forwarders`/`fuse_straight_lines` (432×), `InternsPool` shared `Arc<Interns>` (500×, 5× less RSS), cross-round `OGroupCache`, `PhysicalEvaluator` + batch-and-bisect Brotli screening (>20×), atomic same-callee & speed cold-site batching, linear `loop_opt` — **7.3×–34.8× faster with 0B bundle delta** | `oracle` `release-balanced` (`0` `release_skipped_modules`; 1,745 `coretests` in 51.7s, 646 `alloctests` in 31.9s) |
| `GlobalAlloc::VTable` constants, `coretests::{mem,ptr,manually_drop,future::test_join,any::dyn_type_name}`, `alloctests::{boxed,vec_deque,slice,string::test_retain}` | **Phase 3 Step 2**: `const_vtable_pointer` + `__rt.dyn_from_raw`, 1-byte indirect struct heap casts (`unscale_1_ind`) + `_put`/`dealloc`/`pod_view` string-key support, unpeeled-first `lockstep_tails`, `String::retain` suffix slice in `0020`, split `assert_failed` no-msg/with-msg in `0001`, `mires-std` single-thread parking token, `TypeKind::Foreign` thin casts/transmutes, `[ThinPtr; N]` provenance preservation (`core::array::each_ref`) | `455`–`459`, `471`, `coretests::{mem,ptr,manually_drop,future,hint,any}`, `alloctests::{boxed (6/6), vec_deque (115/115), slice (105/107), string::test_retain}` |
| `sha2` / RustCrypto `GenericArray`, `semver::Identifier`, `option::as_slice`, `map_windows::output_n2`, `alloctests::vec` fat-ptr transmute | **Phase 3 Step 3**: `classify_pod_byte_dag` (`HomogeneousBytes` + `MixedBytePtr`) + live aliasing `pod_byte_view`/`pod_unbyte_view` (keeping all non-scalar guards `367`/`370`/`396`/`404`/`guard_*` fail-closed), field-offset metadata (`_resolve_fm`), empty `chunk_slice`, `transmute_fat_ptr_aggregate` (`dyn`/slice fat ptr ↔ 2-word struct/tuple), `PointerExposeProvenance -> u64/i64/u128` `BigInt(...)` wrap | `465`–`471`, `coretests::{option::as_slice, iter::adapters::map_windows::output_n2}`, `alloctests::vec` (150/154), **40/40 `oracle/crates` suites** (`sha2`, `sha1`, `md-5`, `hmac`, `hkdf`, `aes`, `chacha20`, `blake3`, `semver`, `petgraph`, `rustc-hash`, `ahash`, `nom`, `roxmltree`, `quick-xml`, `uuid`, `rust_decimal`, `num-bigint`, `lz4_flex`, `brotli`, `earcutr`, + 19 Wave 1 crates) |

---

## 2. Remaining Open Issues & Documented Boundaries

### 2.1 Blocked `crates.io` Candidates (Probed in Wave 2)

| Crate | Version | Status / Root Cause |
|---|---|---|
| `toml` | `0.8` / `1.2` | Compiles cleanly; at runtime `winnow::stream::Offset::offset_from` computes token spans by subtracting raw addresses of `&str` subslices (`sub.as_ptr() as usize - base.as_ptr() as usize`), which breaks under primitive JS string representation once subslices materialize distinct byte buffers. |
| `indexmap` / `yaml-rust2` | `2` / `0.10` | `hashbrown` (`0.15` / `0.17`) `const EMPTY_CTRL` lowers `&ALIGNED_TAGS.tags[0]` as a 1-byte `[255]` slice instead of the full 8-byte `[255; 8]` aligned control group (`backend/src/jir/encode/constant.rs`). (`yaml-rust2`'s earlier `foldhash` `PointerExposeProvenance -> u64` crash is now fixed.) |
| `aho-corasick` | `1` | `dev` hits `realloc` on a prefix pointer; `release-balanced` declines in `memchr-2.8.3` (`requires semantic cleanup lowering`). |
| `regex` (full unicode) | `1` | `dev` hits `unproject` on a non-`u8` offset-0 field; `release-balanced` exceeds 240s linking huge unicode DFA state tables (`regex-lite` passes 100% in both `dev` and `release-balanced`). |
| `minijinja` | `2` | Calls `Arc::from_raw` casting `*const T -> *const ArcInner<T>` after `byte_sub(offset_of!(ArcInner<T>, data))`. |
| `chrono` (`alloc`) | `0.4` | Upstream `rustc` ICE on `mires32-unwind` (`unexpected sort of node in type_of(): Synthetic`). |

### 2.2 Remaining Localized `coretests` & `alloctests` Limits

| Pattern / Stdlib API | Diagnostic / Root Cause | Impacted Suites |
|---|---|---|
| Mixed-width heap block packing (`ThinBox` header+payload) & >16B alignment | `alloctests::thin_box` compiles cleanly (4/16 ZST tests pass), but remaining 12/16 retype one heap block across 4B vtable header + `size != 4` payload or require 64B alignment (>16B granule) | `alloctests::{thin_box, heap}`, `coretests::ptr::{align_offset_various_strides, thin_box}` |
| Static sub-slice constants & non-trivial `align_to` | `U64 -> U64U64U32` pointer cast / partial `static` slice constant (`slice.rs:2501`) | `coretests::slice` |
| `Rc::<str>::from_raw` & custom non-slice/str/dyn tails | Compile-time refusal (`guard_rc_str`) because a bare `*const str` carries no enclosing `RcInner` block | `alloctests::rc` |
| Formatted panic messages stripped by `0001-panic-without-formatting.patch` | `#[should_panic(expected = "...")]` tests expecting formatted slice bounds or `copy_from_slice` lengths (note: custom `assert_eq!` messages now work!) | 2 `coretests::mem`, 2 `alloctests::slice`, 40 `alloctests::str`, 5 `alloctests::string`, 1 `alloctests::vec` |
| Cross-type in-place `Vec::from_iter` specialization & single-threaded `Mutex` | Disabled by `0014-same-type-in-place-collect.patch` / non-reentrant single-thread `Mutex` | 3 `alloctests::vec` tests |
| Linear memory field offsets / pointer bit-tagging / untyped aggregate swaps | JS objects do not have flat linear byte addresses or low-bit pointer tagging | 3 `coretests::mem`, 3 `coretests::ptr` |
| 32-bit vs 64-bit `#[cfg(target_pointer_width)]` tests | Mires targets 32-bit `mires32-unwind` while native host is 64-bit | 1 `macros`, 4 `mem`, 1 `ptr` |
| External `C` `strlen` / `std::os` / `std::sync::{mpsc, UniqueArc, ReentrantLock}` / `rand` | Host/OS/dev-dep APIs outside `mires-std` | `coretests::{array, atomic, error, simd, intrinsics}`, `alloctests::{arc, c_str, c_str2, collections::binary_heap, sort, sync}` |
