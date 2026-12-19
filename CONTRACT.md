# Compiler Interface Contract

This document specifies the **JavaScript runtime ABI, value/pointer semantics, module/chunk formats, and host FFI boundaries** across `rustc_codegen_mires`, `mires-link`, `mires-runtime`, `mires-object`, `mires-jsast`, `runtime/shim/`, `mires`, and the test harnesses.

Compiler-internal pipeline ordering, IR well-formedness, wire schemas, and helper/tag registries are enforced statically in Rust types and `compile_fail` doctests (see [Statically Enforced Contracts](#statically-enforced-contracts) below) rather than duplicated here in prose.

---

## Statically Enforced Contracts

The canonical sources of truth for compiler-internal invariants live in Rust code and are verified by `cargo test --workspace` and `cargo test --doc --workspace`:

| Contract Domain | Canonical Source | Key Types / Constants / Checks |
| --- | --- | --- |
| Wire & object schemas | `mires-object/src/{object.rs, jir/mod.rs, manifest.rs, jir/summary/physical.rs}` | `FORMAT_VERSION = 38`, `JIR_SCHEMA = 38`, `MANIFEST_VERSION = 15`, `PHYSICAL_SUMMARY_FORMAT = 2`, `ValidatedManifest`, `ValidatedPhysicalSummary`, `Zombie` |
| SSA IR & CFG invariants | `mires-jir-ssa/src/repr/`, `structurizer/src/region.rs` | `VerifiedFunc<S>`, `PassResult`, `InvokeOp`, `Func::verify`, `BlockId`/`SelId`/`CaseId`, `compile_fail` doctests |
| Linker phase pipeline & proofs | `mires-link/src/link/compile/driver.rs`, `mires-link/src/opt/witness.rs`, `backend/src/jir/types.rs` | Move-consumed `LaneSession` phases, `WitnessedPass`, `BudgetTicket`, `EffectsState`, `ReprState`, `TypeTxn` rollback guard |
| JS AST & lowering carriers | `mires-jsast/src/{jsast/ast.rs, ptr.rs, artifact.rs}`, `mires-link/src/lower/bstr/mod.rs`, `mires-link/src/lower/js/{ptr/carriers.rs, i64_pair/carriers.rs, call/str_ops/mod.rs}` | `JsOp`, `AssignTarget`, `PtrProp`, `SlotExpr`/`ScaledSlotExpr`/`WindowSlotExpr`/`FatSliceExpr`/`RawPtrExpr`/`RefExpr`, `Int32Expr`/`BigIntExpr`/`I64PairExpr`, `HostStrExpr`/`ByteStrExpr` |
| Runtime shim registry & elision | `runtime/shim/manifest.json`, `mires-runtime/src/{rt_helper.rs, runtime_shim.rs, runtime_emit/mod.rs}` | `ShimHelper`, `SHIM_PARTS`, `ELIDABLE_TABLES`, `TableKeepRule`, 1:1 lockstep tests against `runtime/shim/*.js` & `runtime/shim.js` |
| Host operations & macros | `mires-jsast/src/host.rs`, `mires-marker-abi/src/{descriptor.rs, block.rs}` | `HostOperation`, `mires.ext.3` & `mires.js.1` shared codecs |
| Public JS & ecosystem APIs | `mires/src/{promise.rs, typed_array.rs}`, `mires-config/src/sha256.rs`, `ecosystem/` | Affine handles (`Response`, `TimerHandle`, `Root`), `SsrHtml`, `Sha256Hex`, sealed `MapKey`, `compile_fail` doctests |

---

## Toolchain, Target, Panic Modes & Options

- **Toolchain:** `nightly-2026-12-14` pinned by `./rust-toolchain.toml` (`rust-src`, `rustc-dev`, `llvm-tools`).
- **Targets & panic modes:** Both 32-bit `wasm32`-compatible targets are supported (nothing is handed to LLVM; the target determines 32-bit `usize`/`isize` layouts, niches, `size_of`, and const folding):
  - **Unwind mode (`PanicMode::Unwind`):** `targets/mires32-unwind.json` with `-Cpanic=unwind`. Default for `cargo mires test` and compiler test scripts (`scripts/test.sh`, `oracle/`).
  - **Abort mode (`PanicMode::Abort`):** `wasm32-unknown-unknown` with `-Cpanic=abort`. Default for `cargo mires build`/`compile` and `mires-build` (smaller bundles, zero landing-pad overhead; pass `--panic unwind` or `.panic_mode(PanicMode::Unwind)` to opt into unwind).
- **Reproducible paths & backend identity:** Builds pass `--remap-path-prefix "$root/="` (so `#[track_caller]` locations and source maps are repository-relative) and `-Cllvm-args=js-producer=<sha256>` (covering the backend dylib so rustc incremental caches invalidate cleanly when the backend changes; missing, stale, or duplicate digests are rejected before queries run).
- **Compilation flow:** Crates compile against a keyed sysroot (`core`/`alloc`/`mires-std`, built by `cargo-mires sysroot`) into pure-binary `MIRES\0` JIR-S objects (`FORMAT_VERSION = 38`, contiguous sections `S1..=S5`), then link whole-program via `mires-link` (`MIRES_LINK_BIN` overrides its path).

### Panic & Unwind Model

- **Unwind mode (`-Cpanic=unwind` on `targets/mires32-unwind.json`):** Rustc's optimized MIR preserves unwind cleanup edges directly so Rust panics and host exceptions run live Rust destructors (`Drop`) and rethrow across Rust frames.
  - **Sysroot unwind patches:** `patches/unwind/0001-core-eh-personality.patch` provides `eh_personality`; `patches/unwind/0002-stdlib-cold-nounwind.patch` marks diverging pure-Rust panic/OOM helpers `#[rustc_nounwind]` to avoid dead cleanup edges. `MIRES_RUST_MIR_INLINE=off` is the default for client crates while `cargo-mires sysroot` builds stdlib with `-Zinline-mir`.
  - **Panics vs. aborts:** Under `mires-std`, Rust/`core` panics throw a cross-realm catchable panic error (`__rt.js_panic_error`), unwind through live `Drop` handlers, and are caught by `std::panic::catch_unwind` (`__rt.js_catch_unwind`). Fail-closed compiler runtime safety aborts (`__rt.js_abort` / `__rt.is_abort`), JS stack-overflow `RangeError`s (classified as fatal aborts by `__rt.is_abort`), and custom `#![no_std]` `#[panic_handler]` aborts bypass unwind landing pads and `Drop` cleanup and are never caught by `std::panic::catch_unwind`.
  - **Non-unwinding foreign ABIs (`backend/src/unwind_check.rs`):** Rustc strips unwind edges from calls whose ABI cannot unwind (`"C"`, `"system"`, `"cdecl"`, etc.). Whenever a function holds a live value with drop glue across such a call, the backend rejects it at compile time and points to `extern "C-unwind"`—covering foreign imports, non-unwinding fn pointers/`dyn` methods, inlined `UnwindTerminate(Abi)` edges, and Rust `extern "C"` callees unless their transitive call/drop graph is proven hazard-free. Exported `extern "C" fn`s run destructors and rethrow to JS. (`scripts/unwind-mode-test.sh` pins this suite.)
- **Abort mode (`-Cpanic=abort` on `wasm32-unknown-unknown`):** Panics abort directly via `__rt.js_abort`, no unwind landing pads are emitted, and `unwind_check` is inactive.
- **Foreign item lowering:** `extern "C"` / `extern "C-unwind"` declarations lower to `__rt.<symbol>(args...)`; `extern "Rust"` declarations lower to ordinary direct calls (`panic_impl`, allocator shims).

### Compiler & Linker Options (`-Cllvm-args`)

```text
js-root=NAME                 extra dead-code-elimination root (repeatable)
js-comments=on|off           // <def path> header comment on each item (default on)
js-line-comments             // <file>:<line> comments before statement runs
js-source-map=on|off         write a v3 .map beside the output (default off)
js-emit-skip=PREFIX          display-only prefix filter for emit goldens
js-minify=on|locals|off      short names and compact printing (default off)
js-ecma-target=2018|2020|latest emitted JS syntax ceiling (default latest)
js-hoist-consts=on|off       share repeated constants (default on)
js-modules=esm               ES module output (always on; `script` retired)
js-shim-module=SPEC          module specifier for __rt in ESM output (default ./shim.js)
js-opt=off|on                JIR optimizer mode (default off)
js-thin-lto=auto|on|off      partitioned ThinLTO linking (link-only; default auto: on for release profiles)
js-fast-dev=on|off           fast dev lowering path (link-only; default on when unoptimized)
js-dev-modules=on|off        unbundled per-partition ESM dev output (link-only; default off)
js-opt-report=PATH           write the v6 JSON optimization & lane telemetry report
js-profile=NAME              dev, release, release-fast, release-speed, or release-size
```

- **Profile expansion:** `js-profile` expands before explicit flags so explicit overrides always win. All profiles emit `ByteStr` strings. Release profiles enable `js-opt=on` and activate partitioned ThinLTO (`js-thin-lto=auto`): `release-size` sets `js-ecma-target=2018`, `js-minify=on`, and all passes; `release-speed` (alias `release`) sets `js-ecma-target=2020`, `js-minify=on`, and skips `link-dedup`; `release-fast` sets `js-ecma-target=2020`, `js-minify=locals`, `js-comments=off`, and skips `link-dedup`. `dev` disables optimization and minification (`js-ecma-target=latest`).
- **Link-only invariance:** Because `backend/` encodes representation-independent binary JIR-S, all valid `-Cllvm-args` options are link-only and never require a sysroot rebuild. Sysroots are keyed by backend producer digest, panic mode/target, Rust opt-level, and stdlib patches (`mires-config/src/sysroot.rs`).
- **ES2018 syntax ceiling:** `js-ecma-target=2018` prints BigInt constants via `BigInt("...")` (hoisted/deduped), avoids post-ES2018 syntax, and leaves host API capability requirements (`BigInt`, `globalThis`, `queueMicrotask`, `TextEncoder`, etc.) to the artifact manifest (`mires-jsast/src/artifact.rs`). Verified by pinned Acorn parse checks.

### Core Verification Scripts

- `scripts/build.sh` — builds release backend dylib, `mires-link`, and `cargo-mires`.
- `scripts/build-shim.mjs` — deterministically assembles `runtime/shim.js` from `runtime/shim/manifest.json` (`--check` verifies byte-for-byte sync).
- `cargo-mires sysroot`, `scripts/compile_core.sh` — sysroot & crate compilation drivers.
- `scripts/test.sh` — runs the `#![no_std]` (`examples/core-tests/`) suite against `.expected` / `.absent` / `.expect_fail` / `.expect_abort` / `.no_bigint` / `.late_bigint` companions.
- `scripts/chunk-test.sh`, `scripts/check-sourcemap.js`, `scripts/check.sh` — chunking, source-map, and umbrella checks.

---

## JavaScript Value Representation

| Rust Type | Baseline JavaScript Value | Notes |
| --- | --- | --- |
| `i8`..`i32`, `u8`..`u32`, `isize`, `usize` | JS `Number` | 32-bit masked (`\| 0` signed, `>>> 0` unsigned, `Math.imul` for 32-bit mul, shift sign-ext for 8/16-bit) |
| `i64`, `u64`, `i128`, `u128` | JS `BigInt` (`BigInt.asIntN`/`asUintN`) | Optimized JIR lane scalarizes non-escaping 64-bit values & fixed arrays into 32-bit `(lo, hi)` Smi pairs (`mires-link/src/lower/js/i64_pair/`) |
| `f32`, `f64` | JS `Number` | `f32` ops apply `Math.fround` where required; `copysign` copies NaN sign bits via `DataView` |
| `bool`, `char` | JS `boolean`, JS `Number` (Unicode scalar) | |
| Unit / ZST (`()`, `[T; 0]`, ZST structs) | `undefined` | Non-exported internal structs omit ZST fields where safe (`mires-link/src/lower/js/value.rs`) |
| Structs | `{ field_name: v, ... }` | Real field names; `__proto__` is written via `__rt._set_prop` |
| Tuples, fixed arrays, closure envs | JS `Array` (`[e0, e1, ...]`) or TypedArray | Closures store captures in MIR field order; copy of an aggregate is a shallow/recursive value clone, move is an alias |
| Transparent wrappers | Underlying non-ZST field directly | Covers `#[repr(transparent)]` (`NonNull`, `ManuallyDrop`, `NonZero`), single-field unions (`MaybeUninit<T>` — direct so `uninit()` is `undefined`), layout-identical `#[repr(packed)]` (`core::ptr::Unaligned<T>`), and global `Box<T>` (the pointer itself) |
| `&str` / `&mut str` | JS byte string (shared) / `{ $b, $o, $l }` (mut/raw/fat) | See [`str` & Byte Strings](#str--byte-strings) |
| `&[T]` / `&mut [T]` | `{ $b, $o, $l }` fat slice | Subslices share `$b` and advance `$o`/`$l` |
| `&dyn Trait` / `&mut dyn Trait` | `{ $p, $m }` fat dyn | `$m` is a module-level vtable array `[drop_glue_or_null, size, align, method0, ...]` in `tcx.vtable_entries` order |

- **Cross-engine IEEE-754 NaN semantics:** `f32`/`f64` values live in JS `Number`s, so NaN bit patterns follow the host JS engine's ECMAScript §6.1.6.1 `Number` representation: V8 (Node/Chrome) preserves `f64`/`f32` qNaN sign and payload bits (including `copysign`), whereas NaN-boxing engines such as JavaScriptCore (Bun/Safari) canonicalize all NaN `Number`s to positive canonical qNaN (`0x7ff8_0000_0000_0000` for `f64`, `0x7fc0_0000` for `f32`).

### Enums

An enum's baseline JS shape is determined solely by its declaration (`EnumRepr`):

| Enum Declaration | Baseline JS Value | Directness | Example |
| --- | --- | --- | --- |
| All variants fieldless, **with** `#[repr(int)]` | Discriminant as JS `Number` | Direct | `Ordering::Less` → `-1`, `AsciiChar::A` → `65` |
| All variants fieldless, **without** `#[repr(int)]` | Variant name as JS `string` | Direct | `Sign::Pos` → `"Pos"` |
| Any variant carries a payload | `{ TAG: "<Variant>", ... }` object (`_0`, `_1` for tuple variants; `TAG_` if a field is literally named `TAG`) | Indirect (aliased by identity; whole overwrites use `__rt.overwrite`) | `Some(3)` → `{ TAG: "Some", _0: 3 }`, `None` → `{ TAG: "None" }` |

- **Total baseline encoding:** Mixed enums keep `{ TAG: "None" }` rather than `undefined`, separating `Option<Option<&T>>` from uninitialized storage (`undefined`) and giving `&mut Option<T>` an object identity to overwrite.
- **Link-time specializations (`mires-link/src/plan/enum_repr/`):** For internal non-host-escaping enums, `EnumReprPlan` may specialize eligible enums (e.g., `IntTag`, `NullNiche`, `SentinelNiche`, and 64-bit `Option<NonZero<u64|i64>>` null-niche pairs) in place before Phase A JIR-R build.
- **Discriminants & switches:** Discriminant reads used solely by `SwitchInt` switch directly on the tag (`x` or `x.TAG`); all other reads compute the numeric discriminant. Contiguous range tests on string tags lower to `===` / `!==` chains.
- **Enum ↔ integer transmutes:** Fieldless `#[repr(int)]` enums transmute as identity (re-masked if signedness differs), including to thin pointers (`mem::Alignment` → `NonNull::dangling()`) and `[AsciiChar]` → `str`. Fieldless enums without `#[repr(int)]` have no integer discriminant and produce a zombie if transmuted. Single-payload niche enums (`NonZero`, `Option<&T>`, `Option<char>`, `ControlFlow<bool>`, multi-variant wrapping niches across `i8`/`u8`..`i128`/`u128`) encode and decode their niche values matching rustc's layout.

### Aggregates Assembled in Place

MIR (notably tuple/closure/async-closure clone shims) may initialize an aggregate field-by-field before any whole assignment. `mires-link/src/lower/assembly.rs` promotes such locals to cells with `CellAlloc` at every restart point (entry, `StorageLive`, post-move), emitting `{}` / `[]` (`value::fresh_container`) only when an in-place write can precede a whole store (`fuse::fresh_cell_allocs`).

### Statics & Mutual Cycles

A `static` emits as a module-level `let NAME = <literal>;` ordered in dependency post-order (`mires-link/src/link/statics.rs`). Mutual cycles of object/array-literal statics initialize in two phases: declare empty `{}` / `[]` bindings first, then evaluate each literal and populate via `Object.assign`, preserving object identity (`ptr::eq`) and avoiding temporal-dead-zone `ReferenceError`s. Non-object/array cycles and `__proto__` keys in cycle literals are link errors.

### Names, Source Maps, Minification & Hoisted Constants

- **Names (`backend/src/naming.rs`):** Internal items use `<sanitized_def_path>$h<16-hex-stable-hash>` (crate-independent across `core`/`alloc`); `#[no_mangle]`/`#[export_name]` keep exact names. Compiler-generated identifiers reserve the `$` prefix (`$t0`, `$s0`, `$r0`, `$v0`, `$hc_N`, `$fn_N`); item/local names never collide with `__rt`, `_$`, or JS builtins.
- **Source maps (`js-source-map=on`, `mires-jsast/src/sourcemap.rs`):** Writes v3 `<out>.js.map` plus trailing `//# sourceMappingURL=<basename>.js.map` without changing JS semantics (`Stmt::Loc` markers are transparent to peepholes). Every line is mapped; compiler glue maps to `<mires generated>` in `ignoreList`. Object section `S5` carries compressed `sourcesContent` independently of JIR bodies.
- **Minification (`js-minify=on|locals`, `mires-jsast/src/minify.rs`):** Local renaming (`a`, `b`, ...; skipped in functions containing raw `js!{}` `Expr::Raw`) and whole-program item renaming (`$a`, `$b`, ...; preserving exports and imports) occupy disjoint namespaces by construction. Compact printing (`Style::Compact`) drops whitespace, uses `!0`/`!1`/`void 0`, canonically sorts uninitialized `let` groups, and preserves token-boundary spaces (`need_space`).
- **Hoisted constants (`mires-link/src/link/hoist_consts/`):** Repeated `#[track_caller]` locations (sharing `$fn_N` filename bindings), strings, immutable slice/array tables, and ES2018 `BigInt` constants are hoisted and deduplicated into `ItemKind::Const`. Dense numeric constant tables use compact runtime decoders (`hex_u8`, `hex_u8_tuples`, `hex_u64`, `av46_pairs`) and small immutable `[u8]`/`[u32]` slice pools (`$sp_b`/`$sp_i`) where smaller.

---

## Pointers & Memory Model

A pointer is a **slot** `{ $b, $o }` (container + numeric index or string key, where `$o` counts **units of the pointee type**, never bytes), an aggregate object (for `&T`/`&mut T` of indirect aggregates), a fat pointer, a JS string, or a provenance-free address number. Every slot record is **immutable**: offsetting constructs a fresh record so `Copy` of a pointer stays an alias.

All `$`-prefixed record property keys are defined in one canonical registry: `PtrProp` in `mires-jsast/src/ptr.rs` (verified 1:1 against `runtime/shim/*.js` by `mires-runtime/src/runtime_shim.rs`).

### Forms

| Form | Canonical JS Shape (`PtrProp`) | Semantics |
| --- | --- | --- |
| Slot | `{ $b, $o }` | Dereferenceable pointer to one place (`p.$b[p.$o]`) |
| Scaled slot | `{ $b, $o, $s }` | Byte-offset view over a buffer of `$s`-byte elements (`as *const u8`); **not** directly dereferenceable without a scalar byte view |
| Prefix slot | `{ $b, $o, $pr, $ps }` | Zero-offset field projection retaining containing slot `$pr` and pointee size `$ps` (plus `$po`/`$pv` for nested views) |
| Window slot | `{ $b, $o, $w }` | Pointer to `$w` consecutive elements (`as *const [E; N]`) |
| Owned field slot | `{ $b, $o, $f: 1 }` | Slot pointing to an owned struct/tuple/enum field |
| Erased slot | `{ $b, $o, $es }` | Type-erased pointer retaining original element size `$es` for `addr`/`thin` |
| Fat slice | `{ $b, $o, $l }` | `&[T]`, `*const [T]`, `&mut str`, `Box<str>`, and `fat_str` `&str` |
| Fat dyn / Fat tail | `{ $p, $m }` | `&dyn Trait` (vtable `$m`) or unsized-tail struct (tail length/vtable `$m`) |
| Address | JS `Number` | `null()`, `NonNull::dangling()`, `without_provenance`, integer→pointer casts; never dereferenceable unless recovered via `_live_addrs` |
| Object | Pointee JS object/array | `&T` / `&mut T` of an indirect aggregate |
| String | JS `string` | Shared `&str` (unless promoted to `fat_str`) |

### References, Raw Pointers & Dereference

- **Aggregate references vs. raw pointers:** `&T`/`&mut T` of an indirect aggregate is the aggregate object itself; `*const T`/`*mut T` is a `{ $b, $o }` slot. Taking a raw pointer from a bare aggregate uses `__rt.box` (memoized via non-enumerable symbol / `WeakMap` so `ptr::eq` holds).
- **Primitive/direct pointees:** Every pointer to a direct value (`Number`, `BigInt`, `bool`, `char`, fieldless enum, pointer/box, transparent union) is a slot; address-taken locals are boxed (`let x = [init]`). A boxed return place reads `_0[0]` and disables destination passing.
- **Dereference:** Slots read/write `p.$b[p.$o]`; aggregate objects read `p` and write via `__rt.overwrite(p, v)`; fat pointers carry metadata through projections (`&*p` on unsized `*p` is the identity); ZST pointees read `undefined` and discard writes after evaluating the RHS; scaled slots and bare addresses fail closed at runtime.
- **ZST elements:** Zero-sized arrays/elements have no storage (`undefined`), while slices preserve `$l` and keep the container's pointer unnormalized in `$b`. `undefined` has synthetic address `__rt._zst_addr = 2^29`, so `is_null()` is false and alignment predicates hold.

### Unsized Struct Tails & `Rc`/`Arc` Heap Layout

A struct whose last field is unsized (`[T]`, `str`, `dyn Trait`) uses `{ $p, $m }`: `$p` holds the struct record (for references) or slot (for raw pointers), and `$m` carries the tail metadata. Coercion reads metadata from lockstep tails without copying; projecting the tail field rebuilds `{ $b: p.$p.<tail>, $o: 0, $l: p.$m }` or `{ $p: ..., $m: p.$m }`.

Heap-allocated unsized `Rc`/`Arc` blocks (`__rt.retype_rc`) store `[header, t0, t1, ..., t(len-1)]` with `hdr` recorded in the block side table so header fields live at `$b[$o]` and the tail slice begins at `$b[$o + 1]`. `RcInner<str>` / `ArcInner<str>` share `[header, b0, b1, ...]` with `[u8]`; sized `Rc::from_raw`/`Arc::from_raw` recover headers via `field_ptr`/`unproject_field_or`.

### Casts & Aliasing Byte/Scalar Views

`mires-link/src/lower/js/ptr/{cast.rs, cast_aggregate.rs}` owns the full pointer-cast matrix (`PtrToPtr`, `FnPtrToPtr`, `ArrayToPointer`, `MutToConstPointer`, pointer transmutes):

- **Same size & indirectness:** identity (including layout-identical `#[repr(packed)]` newtypes).
- **ZST erasure (`*T` ↔ `*()`):** converts between raw slot and reference form, recording `$es` via `__rt.erase` so `addr` and `__rt.thin` recover original element stride.
- **Zero-offset prefix (`__rt.prefix` / `__rt.unproject`):** projects an aggregate to a matching non-ZST field at offset 0 while retaining containing-slot provenance (`InternalNode` ↔ `LeafNode` in `BTreeMap`). Pointer arithmetic cannot leave the prefix field, and reverse casts verify both retained slot and key.
- **Byte ↔ scalar aliasing views:**
  - Byte storage → wider scalar (`__rt.unscale_scalar`): retypes a fresh heap block, recovers a scaled slot, or returns a cached phase-keyed little-endian scalar view (supporting unaligned `read_unaligned` at any `offset % width`).
  - Wider scalar → `u8`/`i8` (`__rt.scale_scalar`, `thin`, `slice_from_parts`): returns a cached aliasing LE byte `Proxy` (`_byte_view`, lazily installed by `_bv_enable` when byte-view hazards exist).
  - Non-scalar wide → byte (`__rt.scale`): fail-closed scaled slot permitting aligned byte arithmetic, whole-element `copy`/`compare_bytes`, and `unscale`, while refusing byte reads/writes/slices over non-POD aggregates.
  - Known remaining unsafe boundaries: `align == 1` heap allocations omit `_alloc_byte_proxy` (so `Vec<u8>`/`String` stay proxy-free; derive byte pointers via `p.cast::<u8>()` or erase via `cast::<()>()` rather than bare inline derefs on a retyped raw pointer); under `MIRES_RUST_MIR_INLINE=on -Oz`, MIR may fold chained prefix/element casts directly to the outer pointer.
- **POD value & slice casts:** `[u8; N]` ↔ `uN` converts LE as values; flat POD aggregates support layout-driven `pod_codec.rs`, zero-copy `slice::as_chunks` (`chunk_slice` / `TypedArray.subarray` / window slots), and `slice::align_to`/`align_to_mut` (`pod_stride_view`).
- **Lazy live-address recovery (`_live_addrs`):** Programs exposing heap addresses and converting integers back to pointers (`IntToPtr`, e.g., low-bit pointer tagging) recover owning slots via `__rt.resolve_addr`; when no `IntToPtr` exists, `_live_addrs` is tree-shaken out completely (`TableKeepRule::DirectPresent`).

### Addresses

`p as usize` lowers to `__rt.addr(p, size_of::<T>())`. Each buffer receives a stable 32-bit synthetic base from a buddy granule allocator (granules `16..=4096` bytes plus a coalesced free list for `> 4096`-byte spans, bump starting at `4096`, reclaimed by `dealloc`, `realloc` growth, and `FinalizationRegistry` above a 1 GiB high-water threshold):

1. No live base is zero (`is_null()` is true iff `0`).
2. Dangling alignments `< 4096` never collide with live bases.
3. Bases are granule-aligned (guaranteed `>= 16B`, matching alignments up to 16B).
4. Low-bit alignment tests (e.g., `fmt::Arguments::as_str`) are deterministic.
5. **Linear sub-object & element addresses:** Struct/tuple fields carry rustc layout byte offsets (`$bo` via `__rt._track_field` / `__rt.field_ptr`), so `&s.field as *const _ as usize == (&s as *const _ as usize) + offset_of!(S, field)` (including `#[repr(C)]` and nested aggregates); fixed-size arrays, slices, and `Vec`s assign linear element addresses `base + index * size_of::<T>()` (preserving identity across `Box<[T]>::into_vec` buffer-representation conversions); and `Rc<T>` / `Arc<T>` preserve route-invariant identity across `&*rc`, `Rc::as_ptr`, `.cast::<u8>()`, and `.cast::<()>()`.

Addresses are not ordered across distinct buffers and cannot be dereferenced unless recovered through `_live_addrs`.

### Element Offsets

- `ptr::add` / `offset` emit inline `$o + count` (requiring in-bounds allocation); `wrapping_add` / `arith_offset` call `__rt.offset(p, count, size)` to handle numeric addresses (`null`, dangling, ZST slices).
- `ptr_offset_from` / `byte_offset_from` subtract `$o` (using `__rt.offset_from` for aggregate pointees to locate boxed bare objects by identity in a sibling buffer).
- `copy` / `copy_nonoverlapping` / `write_bytes` operate on element runs (dividing byte counts by `$s` on scaled slots). Whole-aggregate moves write through in place (`__rt._put`) when moving owned aggregates or into `__rt.box` slots, and rebind directly for references, raw pointers, and `Box<T>` (preventing `[&h, &h2].swap(0, 1)` from overwriting referents).
- `write_bytes` accepts any byte pattern for 1-byte pointees and `0` for wider scalars; non-zero patterns on wider non-byte pointees fail closed.
- `compare_bytes` compares unscaled byte buffers or equally-scaled slots (including retyped heap pointers folded by MIR GVN); mismatched scales throw. `raw_eq` compares scalars with `===` and scalar arrays element-wise.
- `ptr_eq` compares identity / `($b, $o, $s)`; wide equality (`slice_ptr_eq`, `fat_ptr_eq`) also checks metadata (`$l` / `$m`). `ptr_cmp` compares `$o` within one buffer and synthetic addresses across buffers. Zero-length memory ops access no storage.

### A Reference to a Fixed-Size Array

`&*p` for `[E; N]` must yield an array object (`__rt.array_ref(p, n, es)`): plain slots return `p.$b[p.$o]`, while window slots and slices over sub-ranges return a memoized aliasing view (`TypedArray.subarray` or accessor/Proxy array) so writes remain visible across aliases and preserve identity. For identity-free TypedArray references, `raw_array_to_ref` emits an inline `TypedArray` fast path whose full-buffer case (`$o === 0 && $b.length === N`) returns `$b` with zero allocation (`elide_full_length_raw_array_subarray`).

---

## `str` & Byte Strings

Rust `&str` is represented as a **byte string**: a JS string whose UTF-16 code units store raw UTF-8 bytes (`0..=255`, one code unit per byte):

- `str::len` is `.length`, byte reads are `.charCodeAt(...)`, and `is_char_boundary`, slicing, `strip_*`, `trim*`, `is_ascii`, `PartialOrd`, and closed read-only `as_bytes`/`as_ptr` clusters operate directly on the byte string without array encoding. Escaping byte views materialize via `__rt.bstr_bytes` / `__rt.bstr_bytes_const` / `__rt.bstr_of` (memoized per synchronous turn via `_bstr_memo`/`_bstr_src`, cleared via microtask and bounded at 4 MiB plus up to two `> 1 MiB` strings; identity across separate turns is not guaranteed).
- **Mutable & raw `str` pointers** (`&mut str`, `*const str`, `*mut str`, `NonNull<str>`, `Unique<str>`, `Box<str>`) are live `{ $b, $o, $l }` UTF-8 byte slices aliasing their backing storage. Casting immutable `str` views to mutable targets passes through `__rt.detach_str_memo` so writes never corrupt memoized buffers.
- **Native `String` (`{ s, cap }`):** Stores a byte string in `.s` and capacity in `.cap`, tracking exact UTF-8 byte `len` via `.s.length` in O(1).
- **Selective `fat_str` provenance (`mires-link/src/analysis/str_provenance/`):** When non-stdlib code observes `&str` pointer/offset provenance (`as_ptr() as usize`, `offset_from`, `ptr::eq` across subslices; overridable via `MIRES_STR_PROVENANCE=auto|fat|off`), `mires-link` promotes `&str` to `{ $b, $o, $l }` fat slices and converts at host boundaries via `__rt.bstr_utf8_bytes` / `__rt.fstr_out` (`StrHostMode::{Bytes, FatSlice}`).
- Interprocedural `KnownAscii` provenance elides `__rt.bstr_out` at proven-ASCII host crossings. All other `str`-reaching host/export crossings convert via deduplicated `$bstr$out`/`$bstr$in` helpers (normalizing host lone surrogates to `U+FFFD` via `__rt.bstr_in`); reference/container crossings use schema-keyed `WeakMap`-cached `Proxy` views (`__rt.bstr_ref` / `__rt.bstr_ref_in`) preserving identity, cycles, live mutations, and Proxy invariants.
- Link-time refusals at `str` host boundaries: untagged multi-field unions, bare raw pointers outside smart-pointer/buffer forms, raw coroutines in `js!{}`, `FatDyn` reaching `str`, or nesting depth > 64.

---

## Allocation, Heap & Collections

### Heap Blocks, Retyping & Tier A Typed Heap

- **Baseline heap blocks (`runtime/shim/08_heap.js`):** Each `alloc` / `alloc_zeroed` creates a byte-granular JS array (`es = 1`, `fresh = true`, `bytes`, `zeroed`) tracked in `_blocks` (`WeakMap`).
  - **Retype-once / reshape-once invariant:** A fresh block may be uniformly retyped once at the first `*mut u8 → *mut T` cast (setting length to `bytes / size` and filling `alloc_zeroed` blocks via the compiler-emitted zero-element factory `() => <zero>`), plus at most one `retype_rc` reshape into `[header, ...tail]` while provably unwritten. Re-casting at the block's current `es` is free.
  - **Uninitialized stack storage (`__rt.unscale_uninit`):** Aligned stack `[MaybeUninit<u8>; N]` scratch buffers (e.g., stable sort) track retype-once state in a separate `WeakMap` without acquiring allocator ownership.
  - **Same-type in-place collect (`patches/0014-same-type-in-place-collect.patch`):** `vec::IntoIter` reuses its allocation only when source and destination element types match; distinct element types collect into a fresh allocation.
  - **Freeing & resizing:** `dealloc` unregisters, releases synthetic address granules, and poisons the block (emptying the array and marking it freed); `realloc` resizes the same array in place (releasing small address granules if capacity outgrows them).
- **Tier A typed managed heap & native containers:** When whole-program analysis (`mires-link/src/analysis/heap/`) proves global `Box`/`Vec`/`RawVec` allocations have no raw byte-view or conflicting provenance hazards, allocations use zero-WeakMap typed-array/direct backing (`t_box_*`, `t_alloc_*`, `nv_*`, `nstr_*`, `NativeBox`).
- **Allocator shim (`backend/src/alloc_support.rs`):** Synthesizes `__rust_alloc` / `alloc_zeroed` / `realloc` / `dealloc` / `alloc_error_handler` directly against `__rt` (`patches/0002-alloc-default-lib-allocator.patch` sets `#![default_lib_allocator]`). Not a DCE root, so non-allocating programs omit it.
- **`#[panic_handler]` & sysroot patches:** `#![no_std]` panic handlers may read `PanicInfo::location()` but must not format `PanicInfo::message()`. `patches/0001..0014` replace formatted `core` panic paths with constant messages, select scalar forward `memchr`, and specialize `CharSearcher`/`Lines` without dragging `core::fmt` into small binaries.

### Collections

- **Three hash-collection tiers:**
  1. `std::collections::{HashMap, HashSet}` (`mires-std`): pure safe-Rust open-addressing tables with SipHash-1-3 for arbitrary `Hash + Eq` keys.
  2. Upstream `hashbrown` / `indexmap`: pure Rust via split-region `(typed prefix + trailing byte metadata)` `RawTable` heap allocations and POD byte views.
  3. Host `mires::collections::{HashMap, HashSet}`: `#[repr(transparent)]` directly over JS `Map` (zero handle table, GC-reclaimed). Keys are restricted to value-compared JS classes (`i8..u32`/`isize`/`usize`, `i64..u128` BigInt, `bool`, `char`, `str`/`&str`/`String`) enforced both by the sealed `MapKey` trait and post-monomorphization lowering (`mires.map.{has,set,get,getmut,del,keys}`). Values are stored wrapped in Rust's `Option<V>` object so `get`/`get_mut`/`insert`/`remove` stay in safe Rust; iteration snapshots keys via `__rt.map_keys` (`{ $b, $o: 0, $l }`).

---

## Modular Runtime Shim, Modules, Chunks & JIR Linker

### Single-Source Modular Runtime Shim

The runtime shim is authored as ordered plain-JS modules under `runtime/shim/` (`00_core.js` through `12_table_decoders.js`) listed in `runtime/shim/manifest.json`:

- `scripts/build-shim.mjs` deterministically concatenates those modules into `runtime/shim.js` (and `--check` enforces byte-for-byte equality).
- `mires-runtime/src/runtime_shim.rs` embeds `runtime/shim/*.js` directly via `define_shim_parts!` (`SHIM_PARTS` + `concat!(include_str!(...))`), and verifies byte-for-byte identity against `runtime/shim.js` and `runtime/shim/manifest.json`.
- `mires-runtime/src/runtime_emit/` tree-shakes the exact transitive `__rt` helper closure, prunes unreachable dead-feature tables (`ELIDABLE_TABLES` — `_bv`, `_live_addrs`, `_blocks`, `_pod_byte_views`, etc.), minifies locals/IIFEs, and emits Script (for VM unit tests), ESM, or inline-prelude forms from one source (`mires-link --emit-runtime` exposes standalone shim emission).

### ES Modules

All linked outputs are ES modules wrapped by:
1. Synthesized `import * as __rt from "<js-shim-module>";` (omitted when `__rt` is unreachable) plus deduplicated `ItemKind::Import` bindings sorted by `(module, binding)` (never renamed by minification; `_$` is reserved for imported bindings).
2. A single trailing `export { ... };` clause naming the root crate's `#[no_mangle]`/`#[export_name]` items, placed after minification and before `//# sourceMappingURL`.

### Chunks (`js-chunk=<name>:<entry>`)

Writes `<name>.js` (plus `.map`) per entry and a `<shared>.js` chunk when shared items exist, while the primary entry output reaches and exports only unchunked roots (excluding chunk-only exports and their exclusive external imports such as `react-dom/server`):

1. **Ownership:** Each entry belongs to its own chunk; items reached by one chunk belong to it; items reached by ≥ 2 chunks belong to the shared chunk; `ItemKind::Import` is replicated into every chunk that uses it.
2. **Import-cycle safety:** Module-level value/static bindings cannot form cross-chunk initialization cycles (refused at link time; function declarations are hoisted and cycle-safe). Static cycles stay owned by a single chunk and cannot be split.
3. **Specifiers & minification:** Cross-chunk imports use relative `./<chunk>.js` specifiers. Item minification runs once globally across all chunks so shared symbols match across boundaries. Zombies report the first chunk that reaches them.

### Key `mires-link` Optimization & Verification Invariants

- **Flat direct-call ABI (`js-jir-flat-abi`, default on):** Flattens eligible private direct-call parameters and narrow product returns (lane 0 returned directly, extra lanes via collision-safe `$rN` spill bindings), with transactional rollback on unsupported boundaries.
- **Finished-AST SROA (`mires-jsast/src/sroa/`):** Forwards dominating non-reassigned local/fresh-field aliases and scalarizes non-escaping POD slots; declines on reassigned sources, shadowed names, or `Expr::Raw`.
- **Slice-iterator cursor pass (`slice-iter`):** Matches `Enumerate<{Take,Skip}<SliceIter<u8>>>` via compiler diagnostic items (`patches/0013-iterator-diagnostic-items.patch`), verified by `SliceIteratorCursor` witnesses.
- **Slot-view purity:** Effectful expressions returning a slot are materialized before deref/store/borrow to preserve Rust's single-evaluation rule.
- **Effect-summary & differential corpus (`mires-interp`):** Evaluates JIR-R callees in an explicit 128-frame interpreter stack with a single op budget, recording results/traps, ordered call/drop traces, final mutable pointees, and monotonic heap write history (so restored writes still falsify negative write claims).

---

## Coroutines, Host Callbacks, `js_bindings!` & `js!{}`

### Coroutines & Executor

After rustc's `StateTransform`, an `async fn` lowers as a stateful enum object (`EnumRepr::State`, numeric state index in `TAG`). Upvars are keyed by numeric index (`0`, `1`, ...); per-state saved locals are keyed `$s<n>` by `CoroutineSavedLocal` (never per-state field index, preventing cross-state aliasing on resume).

- `mires::spawn_local` and `mires::future_to_promise` lower unconditionally to `__rt.host_spawn` and `__rt.host_future_promise`, polling synchronously on start and coalescing wakes onto `queueMicrotask`.
- Promise bridge: `__rt.settled(v, f)` reads `v.then` once, invokes with `v` as receiver, delivers `f(x, true)` / `f(e, false)`, and queues non-thenables on `queueMicrotask`. `mires::await_promise` catches subscription throws into `Poll::Ready(Err(e))`.
- Active-poll cleanup marks terminal state and removes the future from its slot before dropping so throwing polls or drops never leave a frame reachable (`scripts/cleanup-smoke.sh`, `scripts/cleanup-transport-test.py`).

### Host Callbacks

Non-generic function items passed as callbacks use signature metadata for arity without requiring cross-crate MIR.

#### A thunk built inside a loop snapshots its environment

Because locals are declared once in a function's prelude, a closure thunk built inside any CFG cycle wraps its environment in an IIFE using reserved `$c` so each iteration captures its own environment array:

```js
(($c) => ($a0) => per_row$closure_1($c, $a0))([picked, row])
```

Outside a cycle, the arrow is emitted directly.

### Declared JavaScript Interfaces (`js_bindings!`)

`mires_macro::js_bindings` expands each declared JS binding to an unreachable marker `fn` carrying a length-delimited descriptor in `link_section`:

```text
mires.ext.3.<shape><flags>.<slots>.<module-len>,<name-len>.<module><name>
```

Shared by `mires-marker-abi/src/descriptor.rs`, `mires-macro`, and the compiler. Calls are intercepted ahead of `is_foreign_item` so marker bodies are dead-code eliminated.

- **Shapes & roots:** `call`/`new` default to the global scope unless `module = "..."` is set; `method`/`get`/`set`/`index`/`index_set` root at argument 0 unless `module` or `#[js(global)]` overrides. Dotted paths import only the first segment and walk step by step.
- **Pass-through arguments:** Numbers, `&str`, `#[repr(C)]` structs, and `#[repr(transparent)]` one-word host handles cross without padding, preserving `arguments.length`. `Option<T>` parameters unwrap across all `EnumRepr` layouts (`None` → `undefined`, `Some(v)` → lowered inner value).
- **`#[js(nullable)]`:** Evaluates the call once into a temporary and tests `$t == null` (treating both `null` and `undefined` as `None`) via `value::enum_value`.
- **Byte buffers cross by copy (`mires::JsUint8Array`, `Vec<u8>`, `&[u8]`):**
  - `from_slice` (`mires.host.u8arrayfrombytes` → `__rt.u8array_from_bytes`), `len` (`u8arraylength` → `__rt.u8array_length`), and `copy_to_slice` / `to_vec` (`u8arrayintobytes` → `__rt.u8array_into_bytes`) transfer bulk bytes by copy, never aliasing. TypedArray/buffer handles (`JsUint8Array`, `JsUint8ClampedArray`, `JsFloat32Array`, `JsFloat64Array`, `JsInt32Array`, `JsUint32Array`, `JsUint16Array`, `JsArrayBuffer`, `JsDataView`) live in `mires`.
  - Lengths are read through captured `%TypedArray%.prototype` internal-slot getters (immune to shadowed own `length` properties); detached views report length `0`.
  - `u8array_from_bytes` raises only registered compiler aborts (`HostOperation::may_throw == false`); mistyped `JsUint8Array` views in `len`/`into_bytes` throw `TypeError` (running destructors), and mismatched slice lengths panic/abort fail-closed.
- **`#[js_export]` FFI marshaling (`mires-link/src/lower/js/export_boundary/`):** Marshals structs (defaulting annotated `#[js_export]` functions, methods, and struct fields to `camelCase`; opt out with `rename_all = "none"` or `name = "..."`), enums, tuple structs as JS arrays `[T0, T1]` (1-field newtypes unwrapped), `char` as 1-char JS `string`, `Vec<u8>`/`&[u8]` as detached `Uint8Array` (accepting `Uint8Array | number[]` on input; JSON-safe `marshal_to_json*` emits plain arrays `[1, 2]`), sized global `Box<T>` (supporting recursive ADTs via deduplicated `$m_in_N`/`$m_out_N` helpers with no recursion depth cap), `Vec<T>`, `HashSet`/`BTreeSet` ↔ `Set<T>`, and `HashMap`/`BTreeMap` ↔ `Map`/`Object`. Runtime input type-validation guards (`js-boundary-checks=on`) are enabled by default in both `dev` and `release` profiles (opt out globally via `js-boundary-checks=off` / `--no-boundary-checks` or per item via `#[js_export(unchecked)]`), and unsupported Rust-only types (`Rc`, `Arc`, `RefCell`, `Mutex`, `RwLock`, raw pointers, unions) fail closed at link time.

### Written JavaScript Expressions (`js!{}`)

`mires::js!` (backed by `mires-macro`) accepts a single JS expression with explicit `#{expr}` Rust interpolation holes (rejecting top-level `;`, statement keywords, unbalanced delimiters, and capture-slot collisions at compile time) without embedding a full JS parser.

- **Hole extraction (`mires-macro/src/js_block/lexer.rs`):** Extracts explicit `#{expr}` Rust holes (supporting both token streams and raw string literals `js! { r#"..."# }` for backticks and JS comments), leaving surrounding JS identifiers, reserved keys (`class`), strings, comments, and template literals untouched. Pure repeated variable/path holes (`#{x} + #{x}`) deduplicate into a single capture slot, while side-effecting expressions (`#{next()} + #{next()}`) evaluate once per hole.
- **Descriptor & emission (`mires-marker-abi/src/block.rs`):** Encodes `mires.js.<version>.<slots>.<text>` in `link_section`, intercepted and emitted as `((_$js0, ...) => <expr>)(cap0, ...)` (or bare `<expr>` when zero captures) inside `jsast::Expr::Raw`. Local minification skips functions containing `Expr::Raw`; whole-program item renaming still runs against the item table.

---

## Unsupported Surface & Fail-Closed Boundaries

### Compile-Time Zombies (Reported Only If Reachable)

`ptr_mask` · `return_address` · `simd_*` intrinsics · `f16`/`f128` · `global_asm!` · byte punning or `raw_eq` / non-zero `write_bytes` on non-POD aggregates outside `pod_codec.rs` · reprojecting a scalar pointer to an ordinary non-transparent wrapper · integer transmutes on fieldless enums without `#[repr(int)]` · `Rc::<str>::from_raw` and custom non-slice/`str`/`dyn` unsized tails · OS/filesystem/network/multi-threaded host APIs (atomics lower to single-threaded ops).

### Fail-Closed Runtime Refusals

Retyping a non-fresh heap or stack scratch block to a different element size · reshaping an already-written block or reshaping twice · zeroed block whose capacity is not a whole element count or whose zero element cannot be spelled · casts/dealloc/realloc on freed or non-live blocks · dereferencing a scaled slot or raw address · `copy` / `compare_bytes` across disagreeing scales, partial elements, or past buffer bounds · non-zero `write_bytes` over wider non-byte pointees · misaligned `__rt.thin` / `align_to` / `as_chunks` on non-POD buffers · mixed-width single-block packing (`ThinBox`) · alignments `> 16B` beyond the synthetic granule guarantee · `addr`/`ptr_eq`/`ptr_cmp` on a strict offset applied to a numeric address.

See [`oracle/CRATES-FINDINGS.md`](oracle/CRATES-FINDINGS.md) for the live compatibility ledger across `coretests`, `alloctests`, and upstream `crates.io` crates.
