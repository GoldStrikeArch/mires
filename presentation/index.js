/* ==========================================================================
   Mires Architecture Presentation — Interactive Data, Diagrams & Q&A Engine
   ========================================================================== */

(() => {
  "use strict";

  // ------------------------------------------------------------------------
  // 1. PIPELINE STAGE INSPECTOR DATA (100% verified from repository)
  // ------------------------------------------------------------------------
  const PIPELINE_STAGES = {
    frontend: {
      badge: "Stage 1 · Rust Frontend & Sysroot",
      badgeClass: "pill-rust",
      title: "rustc Frontend + Patched Sysroot + mires-std",
      loc: "10.7k LOC mires-std · 22 core/alloc patches · 16.5k LOC cargo-mires",
      summary:
        "Your application crate stays on standard stable Rust. cargo-mires wraps invocations via RUSTC_WRAPPER, isolating a pinned nightly rustc + cached sysroots built for targets/mires32-unwind.json (-Cpanic=unwind) so rustc performs full borrow checking, trait resolution, monomorphization, and unwind-edge preservation.",
      bullets: [
        "targets/mires32-unwind.json uses 32-bit pointers/usize so indices fit cleanly in V8/JSC 31/32-bit Smi/int32 lanes.",
        "-Cpanic=unwind forces rustc to retain MIR unwind cleanup edges, enabling exact LIFO Drop on host throws and std::panic::catch_unwind.",
        "22 small patches on core/alloc add native semantic markers (0003, 0013, 0015, 0018, 0020, 0022, 0023), scalar memchr/memrchr (0005), index-cursor iterators (0019), and minimal panic formatting (0001, 0024).",
        "Sysroots are cached under keyed hashes of emit-affecting flags — editing jsc-link never invalidates the sysroot cache."
      ],
      why:
        "Mandeep will immediately ask why we don't write a custom Rust frontend. Reusing rustc's monomorphized MIR gives us 100% faithful Rust typechecking, trait solving, const-eval, and borrowck for free — while cargo-mires hides the nightly boundary from users.",
      files: ["targets/mires32-unwind.json", "cargo-mires/src/wrapper.rs", "mires-std/src/", "patches/0001..0024"]
    },
    backend: {
      badge: "Stage 2 · Thin rustc_private Adapter",
      badgeClass: "pill-rust",
      title: "rustc_codegen_mires (Only 3.1% of Total Compiler LOC)",
      loc: "11,958 LOC · 22 files · zero dependency on jsc-link",
      summary:
        "A deliberately thin CodegenBackend dylib (modeled on rustc_codegen_cranelift). It queries TyCtxt once per CGU to encode each monomorphized MIR body, static, vtable, and type layout into self-contained JIR-S binary objects, synthesizes .d.mts declarations, and spawns jsc-link via Manifest v8.",
      bullets: [
        "Classifies JS↔Rust FFI types ONCE from TyCtxt into TypeMeta::boundary_kind (BoundaryKind enum), consumed identically by .d.mts emission and link-time marshaling — zero classifier drift.",
        "Encodes explicit CastKind::DynUpcast { slot }, SourceFactId::{FORWARD, NOT_TRACKED} for #[track_caller], and JsFacts::unsized_tail for RcInner<str> / ArcInner<dyn Trait>.",
        "Performs unwind_check.rs validation and hands a postcard-serialized Manifest (MANIFEST_VERSION = 8) to jsc-link, then exits.",
        "Zero unsafe in compiler logic (unsafe_code = \"deny\" workspace-wide, scoped #[allow] only on the exported __rustc_codegen_backend symbol)."
      ],
      why:
        "Keeping rustc_private isolated to 12k LOC means 97% of the compiler compiles and runs unit/property tests on normal Cargo without relinking rustc nightly dylibs.",
      files: ["backend/src/lib.rs", "backend/src/jir/classify.rs", "backend/src/jir/encode/", "backend/src/dts.rs"]
    },
    object: {
      badge: "Shared Core · rustc-Free IR & Object Format",
      badgeClass: "pill-violet",
      title: "rcgjs-object: Binary Format v31 & JIR Schema 29",
      loc: "34,674 LOC · 44 files · postcard + raw deflate",
      summary:
        "The rustc-independent bridge shared by backend and jsc-link. Defines the RCGJS\\0 binary container (Format v31, sections S1–S7), JIR-S (MIR-faithful semantic IR), JIR-R (SSA IR), TypeTable, OriginTable, JS AST, minifier, and Source Map v3 builder.",
      bullets: [
        "Semantic vs Diagnostic split: Body: Eq contains zero file paths or spans — OriginTable lives beside it so identical bodies across crates hash identically.",
        "Eagerly-read S2 ItemSummary index stores SipHash-1-3-128 semantic_hash (computed over 7-rule NormalizedBody) so duplicate merging never inflates S3 deflate blobs just to compare them.",
        "All serialized maps/sets use BTreeMap or sorted Vec (never HashMap/DefaultHasher) for byte-for-byte deterministic reproducible builds.",
        "Strict schema guards: mismatched FORMAT_VERSION (31), JIR_SCHEMA (29), rustc version, or emit flags fail hard with a clear rebuild diagnostic."
      ],
      why:
        "Deterministic content-addressed object summaries make cross-CGU and cross-rlib duplicate resolution completely order-independent — essential for whole-program optimization.",
      files: ["rcgjs-object/src/object.rs", "rcgjs-object/src/jir/semantic.rs", "rcgjs-object/src/jir/repr.rs", "rcgjs-object/src/jir/summary/normalize.rs"]
    },
    "phase-a": {
      badge: "Stage 3 · jsc-link Phase A",
      badgeClass: "pill-cyan",
      title: "Merge, Whole-Program DCE, Braun SSA & Global Analyses",
      loc: "jsc-link/src/link.rs · lower/ssa.rs · analysis/*",
      summary:
        "Reads all .o and .rlib archives (demoting dependency exports to internal linkage), resolves duplicates by deterministic min-hash, walks reachability from JS entry points (dropping unused core/alloc), constructs JIR-R SSA, and runs interprocedural whole-program analyses.",
      bullets: [
        "7-rule NormalizedBody canonicalization strips StorageLive/Dead, collapses FalseEdge/FalseUnwind, RPO-renumbers blocks, and content-interns strings before SipHash-128 dedup.",
        "Braun-style SSA builder (lower/ssa.rs) cleanly splits pure SSA values (ValueDef) from addressable stack slots (CellDef) while preserving unwind edges and Terminator::Assert cleanup.",
        "Interprocedural analyses run across the whole call graph: effects/throw summaries, byte_views, typed-heap eligibility, monotone arena bounds, ASCII tracking, and two-stage str_provenance (deciding fat_str = true|false).",
        "Parallelized across CPU cores via jsc-link/src/par.rs with cached dominators and O(1) ProgramIndex / InternsPool (cutting superlinear 250s link spikes by 7.3×–34.8×)."
      ],
      why:
        "Because jsc-link sees EVERY caller and callee in the final program, analyses like 'does any non-stdlib code ever observe a &str's raw pointer address?' become decidable and exact.",
      files: ["jsc-link/src/link/lane/driver.rs", "jsc-link/src/lower/ssa.rs", "jsc-link/src/analysis/str_provenance.rs", "jsc-link/src/analysis/effects.rs"]
    },
    "phase-b": {
      badge: "Stage 4 · jsc-link Phase B",
      badgeClass: "pill-cyan",
      title: "Whole-Program Representation & Economic ABI Planning",
      loc: "jsc-link/src/plan/* · opt/inline.rs · opt/prune_invoke/",
      summary:
        "Legality only proposes candidate specializations; Phase B screens ABI-connected economic groups in parallel against real minified-byte and loop-allocation deltas before committing representation changes across callers and callees.",
      bullets: [
        "Pre-repr group: wavefront-parallel inlining, devirtualization, drop pruning, and unwind-aware invoke pruning (keeping landing pads alive for catch_unwind).",
        "Phase B1 (native_types): elides Box<T, Global> drop glue, lowers order-unobserved BTreeMap → JS Map, and rewrites universal NativeString format kernels.",
        "Phase B2 planners: Flat direct-call ABI (flattens private structs/tuples/slices into scalar args; proves zero-offset slices buf,len), null-niche & int-tag enums, Smi-safe u32 struct fields, ByteStr ABI, and SoA Vec<FlatStruct> into parallel TypedArray columns.",
        "PhysicalEvaluator screens each ABI-connected group locally (delta_min, delta_alloc, delta_loop_alloc) so an ABI rewrite that bloats code without winning allocations is automatically rejected."
      ],
      why:
        "This is where Rust's zero-cost abstractions stop paying a JS object-allocation tax: non-escaping Vec<Point> becomes parallel Float64Arrays, Option<&T> becomes raw ref | null, and private slice params avoid {buf,off,len} wrapper objects.",
      files: ["jsc-link/src/plan/physical_cost.rs", "jsc-link/src/plan/soa_vec.rs", "jsc-link/src/plan/abi_flat/", "jsc-link/src/plan/enum_repr.rs"]
    },
    "phase-c": {
      badge: "Stage 5 · jsc-link Phase C & Proof Gate",
      badgeClass: "pill-emerald",
      title: "Per-Function SSA Optimization, Witness Replay & Transactional Retry",
      loc: "jsc-link/src/opt/pipeline.rs · witness.rs (3,146 LOC)",
      summary:
        "Runs an iterative per-function SSA optimization pipeline on each reachable Func, verifies structural & use-after-move invariants after every pass, replays independent proof witnesses, and commits declarations transactionally.",
      bullets: [
        "Alternates DCE (const-fold, discriminant jump-threading, trivial phi cleanup) with Partial Escape Analysis (PEA — scalarizing non-escaping aggregates and unboxing local {buf,off} cells).",
        "Specialized loop passes: slice_iter (turns raw-pointer slice loops into checked index cursors), slice_forward, and range/ BCE (monotone-arena bounds, induction-variable bounds, bitmask bounds).",
        "Proof-carrying fail-closed gate (RCGJS_WITNESS_CHECK=1): independent witness checkers re-derive const folds, branch folds, range bounds, and invoke pruning from scratch. Any failure discards the rewrite.",
        "Transactional ABI retry: Phase C collects lowered declarations before mutating the item table. If any function declines after Phase B reshaped its ABI, the driver cleanly retries once from Phase A with an empty ABI plan."
      ],
      why:
        "Optimizer bugs in compilers are notoriously subtle. Independent witness checkers + transactional rollback guarantee a broken optimization can NEVER silently desync caller/callee ABIs or emit wrong code.",
      files: ["jsc-link/src/opt/pipeline.rs", "jsc-link/src/opt/witness.rs", "jsc-link/src/opt/partial_escape/", "jsc-link/src/opt/range/"]
    },
    lowering: {
      badge: "Stage 6 · Control-Flow Structurizer & JS Emission",
      badgeClass: "pill-cyan",
      title: "structurizer → JS AST → Post-Passes → link_dedup",
      loc: "structurizer (5.8k LOC) · jsc-link/src/lower/*",
      summary:
        "Converts arbitrary SSA control-flow graphs into idiomatic structured JavaScript (if/while/switch/labeled-blocks/try-catch), lowers specialized carriers and FFI facades into JS AST, runs JS-level loop & peephole opts, and deduplicates identical monomorphized functions.",
      bullets: [
        "structurizer/ is a generic Rust port of js_of_ocaml's relooper + multi-way decision trees (dtree.rs). Irreducible loops nest a clean localized Dispatch switch rather than flattening the whole function.",
        "Out-of-SSA edge-copy placement & single-use expression fusion (lower/fuse.rs) eliminates redundant temporary variables before JS printing.",
        "Specialized JS emitters: monomorphic 4-arg 32-bit lo/hi i64_pair arithmetic (avoiding BigInt overhead), POD TypedArray views, unified BoundaryKind + MarshalPool ($m_in_N/$m_out_N) export facades, loop LICM/unrolling, and dominated guard elision.",
        "link_dedup.rs merges differently named monomorphizations that print identical JavaScript (e.g. drop_glue across distinct types) and rewrites references."
      ],
      why:
        "Emitting structured JS rather than a giant while(1){switch(pc)} trampoline lets V8 TurboFan and JSC FTL optimize loops, inline caches, and register allocation natively.",
      files: ["structurizer/src/lib.rs", "jsc-link/src/lower/js/", "jsc-link/src/lower/js/export_boundary.rs", "jsc-link/src/link_dedup.rs"]
    },
    runtime: {
      badge: "Companion Infrastructure · Runtime & Oracle",
      badgeClass: "pill-violet",
      title: "Tree-Shaken runtime/shim.js + Dual Operational Interpreter (rcgjs-interp)",
      loc: "runtime/shim.js (10.8k LOC) · rcgjs-interp (5.2k LOC)",
      summary:
        "Two critical pillars surround jsc-link: a single canonical runtime shim parsed once via jslex and transitively tree-shaken per build down to a 292 B floor, and a dual operational-semantics interpreter proving JIR-S → JIR-R equivalence.",
      bullets: [
        "ShimIndex parses runtime/shim.js into member statements + top-level lexical bindings, computes the exact transitive dependency closure of __rt.* calls actually emitted, and strips everything else.",
        "Cross-realm Symbol.for WeakSets distinguish catchable Rust panics (js_panic_error) from compiler safety aborts (js_abort) without ever reading or mutating arbitrary host JS error objects.",
        "rcgjs-interp runs both JIR-S Body and JIR-R Func over ONE abstract heap, trap model, and event trace — testing SSA lowering directly as run_body(..) == run_func(..).",
        "Canon erases run-local HeapIds while preserving alias partitions and snapshots mutated &mut/slice pointees so invisible side-effects are verified too."
      ],
      why:
        "Shipping a 10.8k LOC runtime sounds heavy — until ShimIndex trims unused helpers down to 292 B gzip-9 for minimal programs and drops _addr_mint completely when unused.",
      files: ["jsc-link/src/runtime_shim.rs", "runtime/shim.js", "rcgjs-interp/src/lib.rs", "rcgjs-interp/src/heap.rs"]
    },
    artifacts: {
      badge: "Stage 7 · Output Bundles & Tooling",
      badgeClass: "pill-emerald",
      title: "Self-Contained ES Modules, .d.mts, Source Maps & Vite HMR",
      loc: "mires-build · mires-react · mires-bindgen · vite-plugin-mires",
      summary:
        "Emits production ES2018+ modules with inline or split runtime, strict TypeScript declarations, VLQ source maps back to .rs lines, code-split islands (js-chunk=), npm package metadata (--npm), and deterministic SHA-256 build receipts.",
      bullets: [
        "Single-file inline ESM default (zero Wasm fetch/instantiate async waterfall, works synchronously in browsers, Workers, Node, Bun, and Deno).",
        "Multi-chunk code splitting via #[js_export(chunk = \"counter\", role = \"island\")] automatically extracts shared modules and package.json subpath exports.",
        "Full-stack ecosystem: mires-build embeds JS assets into native Rust servers via build.rs (with recursion guard is_target_build()); mires-react adds rsx!/#[component] + Vite React Fast Refresh HMR; mires-bindgen generates safe Rust bindings directly from .d.ts files with zero external deps.",
        "Machine-readable --message-format=json and version-6 js-opt-report JSON make integration with frameworks and coding agents first-class."
      ],
      why:
        "Compiler engineering only lands when the developer workflow feels effortless. Users get strict TS types, source maps, Vite HMR, and npm packages from ordinary Rust crates.",
      files: ["jsc-link/src/link/chunks.rs", "mires-build/src/", "mires-react/src/lib.rs", "mires-bindgen/src/lib.rs"]
    }
  };

  // ------------------------------------------------------------------------
  // 2. CODE WALKTHROUGH SCENARIOS (3 scenarios × 5 stages)
  // ------------------------------------------------------------------------
  const WALKTHROUGHS = {
    soa: {
      steps: [
        {
          label: "1. Rust Input",
          file: "geometry.rs",
          badge: "Rust Source",
          badgeClass: "badge-rust",
          code: `struct Point { x: f64, y: f64, weight: u32 }

fn weighted_sum(n: usize) -> f64 {
    let mut pts: Vec<Point> = Vec::with_capacity(n);
    for i in 0..n {
        pts.push(Point { x: i as f64, y: (i * 2) as f64, weight: (i & 7) as u32 });
    }
    let mut acc = 0.0;
    for p in &pts {
        acc += (p.x + p.y) * (p.weight as f64);
    }
    acc
}`,
          title: "Ordinary Rust with Heap Vec<Struct> & Iterator",
          body: "In naive Rust-to-JS compilation, this allocates N JavaScript objects { x, y, weight } inside a heap array block, boxes iterators as raw pointers, and runs a bounds check on every index.",
          bullets: [
            "rustc borrow-checks and monomorphizes Vec<Point>, Range<usize>, and core::slice::Iter<Point>.",
            "No annotations, no unsafe, no #[no_std] hacks required — the programmer writes idiomatic Rust."
          ]
        },
        {
          label: "2. JIR-S (MIR)",
          file: "geometry.o (Section S3)",
          badge: "JIR-S · Schema 29",
          badgeClass: "badge-violet",
          code: `// Encoded by rustc_codegen_mires (postcard + raw deflate)
body fn weighted_sum(local_1: usize) -> f64 {
  let local_2: Vec<Point, Global>;   // TypeId(0x9a4f..) -> NominalForm::Vec
  bb0:
    _2 = Call(alloc::vec::Vec::with_capacity::<Point>, [_1]) -> [return: bb1, unwind: bb9];
  bb1:
    // Loop builds Aggregate(Point { x, y, weight }) -> Vec::push
    _7 = Aggregate(Adt(Point), [f64(_i), f64(_i2), u32(_w)]);
    Call(Vec::push, [&mut _2, move _7]) -> [return: bb2, unwind: bb8];
  bb5:
    // slice::Iter yields &Point via raw pointer advance + bounds
    _14 = Deref(_iter_ptr);
    _15 = Field(_14, field=0); // structural index, NOT string key!
    ...
}`,
          title: "MIR Preserved Faithfully Without rustc_private",
          body: "rustc_codegen_mires serializes MIR into JIR-S. Notice that fields are referenced by structural index (field=0) and unwind edges (bb8/bb9) remain intact so Drop semantics stay exact.",
          bullets: [
            "OriginTable (file/line spans) is stored outside Body so semantic hashing ignores debug info.",
            "TypeTable records NominalForm::Vec, AllocatorIdentity::Global, and flat scalar fields (f64, f64, u32)."
          ]
        },
        {
          label: "3. JIR-R + Plan",
          file: "jsc-link Phase A → B → C",
          badge: "JIR-R SSA + Proof",
          badgeClass: "badge-cyan",
          code: `// Phase A: Braun SSA splits ValueDef vs CellDef; escape analysis proves Point never escapes
// Phase B2 (plan/soa_vec.rs):
//   Vec<Point, Global> -> SoA { buf: { f0: Float64Array, f1: Float64Array, f2: Uint32Array }, len }
//   Point.weight: u32 -> Smi-safe Int32Array lane when non-negative range proven
// Phase B2 (opt/prune_invoke.rs):
//   No unwinding panic or host throw reachable in loop -> prune unwind landing pads
// Phase C (opt/slice_iter + opt/range + witness.rs):
//   slice::Iter raw ptr loop -> checked index cursor (idx = 0..len)
//   Induction variable proof: 0 <= idx < len  ==>  BCE eliminates bounds Assert!
//   [WITNESS CHECK PASS] BoundsFact::InductionVar { iv: v12, len: v4 } verified.`,
          title: "Whole-Program SoA Planning + Independent Witness Replay",
          body: "Because jsc-link sees every caller, it proves Point never escapes to FFI, statics, or raw byte casts. It switches Vec<Point> to Structure-of-Arrays TypedArray columns, eliminates slice bounds checks, and independently replays the bounds proof.",
          bullets: [
            "Zero per-element JS object allocations: { x, y, weight } never exists on the V8 heap.",
            "If RCGJS_WITNESS_CHECK=1 cannot re-derive 0 <= idx < len independently, the bounds check is kept (fail-closed)."
          ]
        },
        {
          label: "4. Structurizer",
          file: "structurizer/src/emit.rs",
          badge: "Region Tree",
          badgeClass: "badge-cyan",
          code: `Region::Seq([
  Region::Block(init_soa_columns),      // Float64Array(n), Float64Array(n), Uint32Array(n)
  Region::Loop {
    label: None,                        // Unused labels stripped automatically!
    body: Region::If {
      cond: cmp_lt(i, n),
      then_branch: Region::Block(write_columns_and_inc),
      else_branch: Region::Break(None),
    },
  },
  Region::Loop {
    label: None,
    body: Region::If {
      cond: cmp_lt(idx, len),
      then_branch: Region::Block(accum_from_hoisted_columns),
      else_branch: Region::Break(None),
    },
  },
  Region::Return(acc),
])`,
          title: "Structured Control Flow Ready for V8 TurboFan / JSC FTL",
          body: "The js_of_ocaml-derived relooper reconstructs clean while/if loops with resolved break/continue targets and strips unused labels, while lower/js/loop_opt hoists column references out of the hot loop.",
          bullets: [
            "No artificial switch(pc) dispatch loop on reducible Rust control flow.",
            "LICM hoists const c0 = buf.f0, c1 = buf.f1, c2 = buf.f2 before entering the summation loop."
          ]
        },
        {
          label: "5. Emitted JS",
          file: "geometry.mjs (release-speed)",
          badge: "ES2018 Module",
          badgeClass: "badge-emerald",
          code: `function weighted_sum(n) {
  let c0 = new Float64Array(n), c1 = new Float64Array(n), c2 = new Uint32Array(n);
  let len = 0;
  for (let i = 0; i < n; i = (i + 1) >>> 0) {
    c0[len] = i;
    c1[len] = (i * 2) >>> 0;
    c2[len] = i & 7;
    len = (len + 1) >>> 0;
  }
  let acc = 0;
  for (let idx = 0; idx < len; idx = (idx + 1) >>> 0) {
    acc += (c0[idx] + c1[idx]) * c2[idx];
  }
  return acc;
}`,
          title: "Idiomatic, Allocation-Free TypedArray JavaScript",
          body: "The final emitted JS looks hand-written: dense TypedArray columns, unboxed scalar math, zero GC pressure, zero runtime shim calls (292 B floor untouched), and bit-exact Rust overflow/float semantics.",
          bullets: [
            "V8 TurboFan & JSC FTL compile monomorphic TypedArray loops to tight native SIMD/scalar machine code.",
            "No Wasm module download, no WebAssembly.instantiate(), no JS↔Wasm linear memory copy."
          ]
        }
      ]
    },
    ffi: {
      steps: [
        {
          label: "1. Rust Input",
          file: "tree_api.rs",
          badge: "Rust Source",
          badgeClass: "badge-rust",
          code: `use mires::prelude::*;
use std::collections::HashMap;

#[js_export(rename_all = "camelCase")]
pub struct Node {
    pub label: String,
    pub child: Option<Box<Node>>,      // Recursive cyclic-capable ADT!
}

#[js_export(name = "indexLabels")]
pub fn index_labels(root: Node) -> HashMap<String, u32> {
    let mut map = HashMap::new();
    let mut cur: Option<&Node> = Some(&root);
    let mut depth = 0u32;
    while let Some(n) = cur {
        map.insert(n.label.clone(), depth);
        cur = n.child.as_deref();
        depth += 1;
    }
    map
}`,
          title: "Zero-Macro #[js_export] with Recursive Box<T> & HashMap",
          body: "No serde, no wasm-bindgen attributes on every field, no manual JSON serialization. Ordinary std::collections::HashMap and recursive Box<Node> cross the JS boundary automatically.",
          bullets: [
            "Internal Rust-to-Rust callers invoke the pure Rust body directly (Seam 1 facade separation).",
            "Notice Option<&Node> inside the loop — prime candidate for null-niche specialization."
          ]
        },
        {
          label: "2. BoundaryKind",
          file: "backend/src/jir/classify.rs",
          badge: "Single Schema",
          badgeClass: "badge-violet",
          code: `// Classified ONCE from TyCtxt -> stored in TypeMeta::boundary_kind (JIR_SCHEMA 29):
TypeMeta(Node)           => BoundaryKind::None (ExportedStruct, rename_all="camelCase")
  .label: String         => BoundaryKind::String
  .child: Option<Box<Node>>
                         => BoundaryKind::Option(BoundaryKind::Box(TypeId(Node)))
TypeMeta(HashMap<String, u32>)
                         => BoundaryKind::StdHashMap { k: String, v: u32 }

// backend/src/dts.rs emits strict TypeScript from the EXACT SAME BoundaryKind:
export interface Node { label: string; child: Node | null; }
export function indexLabels(root: Node): Record<string, number>;`,
          title: "Single-Source-of-Truth TypeScript & Marshaling Schema",
          body: "Previously, separate classifiers in backend (.d.mts) and jsc-link (runtime wrappers) could drift on edge types. BoundaryKind classifies every FFI type once from TyCtxt, verified by TypeTable::verify.",
          bullets: [
            "Verified continuously by oracle/js-ffi with strict tsc + 31 @ts-expect-error negative type tests.",
            "Supports Box<T>, Option, Result, Vec, HashMap, BTreeMap, HashSet/BTreeSet ↔ JS Set<T>, JsFn, async Promise, and HostBox classes."
          ]
        },
        {
          label: "3. Niche & Pool",
          file: "plan/enum_repr.rs + export_boundary.rs",
          badge: "Phase B Planning",
          badgeClass: "badge-cyan",
          code: `// 1. plan/enum_repr.rs specializes Option<&Node> and Option<Box<Node>>:
//    NullNiche: None => null, Some(x) => x   (eliminates { TAG: "Some", _0: x } wrapper!)
//
// 2. export_boundary.rs builds deduplicated MarshalPool helpers ($m_in_N / $m_out_N):
//    - Named recursive functions instead of inline tree expansion -> ZERO depth ceiling!
//    - Verified on cyclic/recursive Box<T> trees at depth 27+ (no MAX_DEPTH=16 crash).
//    - Identity exports (e.g. (i32, i32) -> i32) emit 0 bytes of marshal code.
//
// 3. Security hardening on JS object creation for HashMap<String, u32>:
//    Keys like "__proto__" use Object.defineProperty(out, k, { value: v, enumerable: true, ... })
//    instead of out[k] = v, preventing JS prototype pollution!`,
          title: "Null-Niche Enums + Recursive MarshalPool + Security Hardening",
          body: "Internal Option<&Node> drops its tag wrapper completely (null niche). At the export facade, MarshalPool emits named recursive helpers so recursive ADTs have no depth ceiling, and HashMap output guards __proto__.",
          bullets: [
            "Fixes prototype-pollution footgun where out[\"__proto__\"] = 1 mutates the prototype chain instead of defining an own property.",
            "Internal callers of index_labels pay zero marshaling overhead — only the JS export facade runs $m_in / $m_out."
          ]
        },
        {
          label: "4. Internal Body",
          file: "index_labels (internal Rust fn)",
          badge: "Pure Rust Carrier",
          badgeClass: "badge-cyan",
          code: `function _rust_index_labels(root) {
  let map = _HashMap_new();
  let cur = root;           // NullNiche: Some(&root) === root, None === null!
  let depth = 0;
  while (cur !== null) {
    _HashMap_insert(map, _String_clone(cur.label), depth);
    cur = cur.child;        // NullNiche Box<Node> -> peeled directly to Node | null!
    depth = (depth + 1) >>> 0;
  }
  return map;
}`,
          title: "Clean Internal Execution with Peeled Box & Null Niche",
          body: "Inside Rust code, Box<Node, Global> peels to its inner object, Option<Box<Node>> uses null for None, and the while-let loop becomes a direct pointer chase `while (cur !== null)`.",
          bullets: [
            "No { TAG: 'Some', _0: ... } allocation at any step.",
            "Rust-to-Rust calls invoke _rust_index_labels directly with native carriers."
          ]
        },
        {
          label: "5. Export Facade",
          file: "tree_api.mjs (ESM export)",
          badge: "ES2018 + .d.mts",
          badgeClass: "badge-emerald",
          code: `// Deduplicated MarshalPool helper (recursive, zero depth ceiling)
function $m_in_0(v) {
  return {
    label: __rt.str_to_native(v.label),
    child: v.child == null ? null : $m_in_0(v.child),
  };
}
function $m_out_1(map) {
  const out = {};
  for (const [k, v] of _HashMap_iter(map)) {
    if (k === "__proto__") Object.defineProperty(out, k, { value: v, enumerable: true, configurable: true, writable: true });
    else out[k] = v;
  }
  return out;
}
export function indexLabels(root) {
  return $m_out_1(_rust_index_labels($m_in_0(root)));
}`,
          title: "Production ESM Facade with Strict TS & Prototype Safety",
          body: "JS callers pass normal plain objects { label: 'root', child: { label: 'leaf', child: null } } and receive a safe plain Record<string, number>, matching the synthesized .d.mts declaration byte-for-byte.",
          bullets: [
            "Tested across Node (V8), Bun (JSC), and Deno (V8) × 3 profiles (207/207 runs in oracle/js-ffi).",
            "Throws clean JS exceptions on unwind; LIFO Drop runs across JS callback frames."
          ]
        }
      ]
    },
    provenance: {
      steps: [
        {
          label: "1. Rust Input",
          file: "parser_and_bytes.rs",
          badge: "Rust Source",
          badgeClass: "badge-rust",
          code: `// Pattern A (winnow / toml / pest / nom): observing &str subslice offset!
fn subslice_offset(base: &str, token: &str) -> usize {
    token.as_ptr() as usize - base.as_ptr() as usize
}

// Pattern B (bytes::Bytes v1.12): low-bit pointer tagging in usize!
const KIND_VEC: usize = 1;
fn tag_and_recover(buf: Vec<u8>) -> Vec<u8> {
    let raw = Box::into_raw(buf.into_boxed_slice()) as *mut u8 as usize;
    let tagged = raw | KIND_VEC;             // low bit tag in integer!
    let recovered = (tagged & !KIND_VEC) as *mut u8;
    // Also: hot alignment check (core::str::from_utf8, memchr)
    let _aligned = (recovered as usize) & 3 == 0;
    ...
}`,
          title: "Two Classic 'Impossible Without Linear Memory' Rust Idioms",
          body: "Naive JS strings cannot distinguish the two \"a\" subslices of \"a + a\" (breaks toml/winnow/pest/nom), and JS objects have no integer address for bit-tagging (breaks bytes::Bytes). Meanwhile, core::str::from_utf8 checks pointer alignment millions of times per second.",
          bullets: [
            "If you make ALL &str fat slices globally, serde_json & regex slow down and bloat.",
            "If you eagerly mint integer addresses in a FinalizationRegistry for every ptr as usize, V8 OOMs at ~20M calls!"
          ]
        },
        {
          label: "2. Demand Analysis",
          file: "analysis/str_provenance.rs",
          badge: "Whole-Program Proof",
          badgeClass: "badge-violet",
          code: `// Two-stage interprocedural &str provenance demand analysis:
//   Walks all reachable NON-STDLIB (!core && !alloc) functions.
//   Ignores:
//     - stdlib plumbing (str::len, str::chars, align_offset, fmt)
//     - pure small-alignment masks ((ptr as usize) & 3) and null checks
//     - same-origin slice cursor diffs (end.offset_from(ptr) on one s.as_bytes())
//
// Decision:
//   serde_json / pulldown-cmark / regex => fat_str = false (0% overhead!)
//   toml / yaml-rust2 / pest / nom      => fat_str = true  (selective upgrade!)`,
          title: "Pay-Only-When-Observed &str Provenance Analysis",
          body: "Instead of penalizing every program, jsc-link proves whether any non-stdlib reachable function actually observes &str pointer or offset provenance. If not, &str stays a zero-overhead primitive JS/ByteStr string.",
          bullets: [
            "0% speed/size regression (byte-identical output) on serde_json, pulldown-cmark, regex, and JS-FFI crates.",
            "Automatically switches to { $b, $o, $l } fat slices on toml, yaml-rust2, pest, and nom — passing 100% of upstream tests."
          ]
        },
        {
          label: "3. Zero-Mint Lowering",
          file: "lower/js/rvalue.rs + runtime/shim.js",
          badge: "V8 GC Optimization",
          badgeClass: "badge-cyan",
          code: `// Lowering recognizes alignment checks ((ptr as usize) & mask, align_offset, is_aligned):
//   OLD: (__rt.addr(p) & 3) === 0         --> minted WeakMap + FinalizationRegistry cell!
//   NEW: __rt.ptr_align_mask(p, 3) === 0  --> pure offset arithmetic, ZERO allocation!
//
// And for real integer pointer roundtrips (ptr as usize -> tagged -> as *mut T):
//   __rt.addr(p) lazily creates _live_addrs ONLY if __rt.resolve_addr is reachable!
//   Per-turn bounded FR sweeps avoid unbounded FinalizationRegistry cell accumulation.`,
          title: "Killing the FinalizationRegistry OOM Cliff",
          body: "Alignment checks don't need a global unique address — only the low bits of the offset matter! Lowering them to __rt.ptr_align_mask eliminates 20M–30M address mints in core::str::from_utf8 and lets tree-shaking drop _addr_mint completely.",
          bullets: [
            "10M × ptr_align_mask: 3.6 s & 820 MB FR cells → 115 ms & 0 MB heap growth (31× faster).",
            "Real bit-tagged roundtrips (bytes::Bytes KIND_VEC=1) recover the live JS heap block via lazy _live_addrs + resolve_addr."
          ]
        },
        {
          label: "4. Fat Slice & Addr",
          file: "lower/bstr.rs + runtime/shim.js",
          badge: "Carrier Representation",
          badgeClass: "badge-cyan",
          code: `// When fat_str = true:
//   "a + a"  => hoisted const $fs$h1 = { $b: Uint8Array([97,32,43,32,97]), $o: 0, $l: 5 }
//   &s[0..1] => { $b: $fs$h1.$b, $o: 0, $l: 1 }   // offset 0
//   &s[4..5] => { $b: $fs$h1.$b, $o: 4, $l: 1 }   // offset 4 -> distinct provenance!
//
// When resolving a bit-tagged usize back to a pointer:
//   raw = __rt.addr(slot, 1)        // assigns aligned synthetic base (e.g. 0x1000)
//   tagged = raw | 1                // 0x1001
//   ptr = __rt.resolve_addr(0x1000) // binary/range lookup in _live_addrs -> { $b: blk, $o: 0 }`,
          title: "Exact Provenance Without a Linear Memory Heap",
          body: "Two subslices of \"a + a\" share the same backing Uint8Array $b with distinct offsets $o (0 vs 4), so token.as_ptr() - base.as_ptr() returns 4 exactly like native Rust. And synthetic 16B-aligned addresses let integer bit-tagging roundtrip losslessly.",
          bullets: [
            "All 1,073 upstream tests in bytes v1.12.2 pass across dev & release profiles (0 compiler skips).",
            "All 136 pest, 38 nom, 56 tinytemplate, and 8 toml upstream suites pass with 0 release skips."
          ]
        },
        {
          label: "5. Emitted JS",
          file: "parser_and_bytes.mjs",
          badge: "Bit-Exact Parity",
          badgeClass: "badge-emerald",
          code: `function subslice_offset(base, token) {
  return (__rt.addr(token, 1) - __rt.addr(base, 1)) >>> 0; // returns 4 on "a + a"!
}

function tag_and_recover(buf) {
  const raw = __rt.addr(buf, 1);
  const tagged = (raw | 1) >>> 0;
  const recovered = __rt.resolve_addr((tagged & ~1) >>> 0, 1);
  const aligned = __rt.ptr_align_mask(recovered, 3) === 0; // zero mints!
  return recovered;
}`,
          title: "Sound, Tree-Shaken, and Verified by Differential Fuzz Family i",
          body: "Fuzz family i specifically stresses bit-tagged pointer roundtrips, multi-allocation non-overlap, >4 KiB buffers, and duplicate-token &str provenance across all 5 compiler profiles against LLVM wasm32.",
          bullets: [
            "If a crate never calls resolve_addr, _live_addrs stays null and the runtime helper is tree-shaken out.",
            "Fail-closed: misaligned raw byte offsets into non-byte blocks still trap loudly in __rt.thin."
          ]
        }
      ]
    }
  };

  // ------------------------------------------------------------------------
  // 3. THE 8 SPECIAL ARCHITECTURAL MOMENTS
  // ------------------------------------------------------------------------
  const SPECIAL_MOMENTS = [
    {
      num: "01",
      tags: ["pl"],
      tagLabel: "PL & IR",
      badgeClass: "pill-violet",
      title: "Thin rustc_private Seam (3.1% LOC) + Dual Binary IR (JIR-S → JIR-R)",
      tldr: "Decoupled rustc from whole-program optimization so 97% of the compiler is an ordinary Cargo crate with instant tests and cached sysroots.",
      trap: "Lowering MIR directly to JS inside the rustc dylib couples every optimizer edit to nightly rustc_private rebuilds, invalidates sysroots, and blinds passes to cross-crate callers.",
      solution: "rustc_codegen_mires (11.9k LOC) only encodes MIR + TyCtxt facts into postcard+deflate JIR-S (Format v31, Schema 29). jsc-link (244k LOC) reads S2 SipHash-128 NormalizedBody summaries, dedups deterministically across CGUs/rlibs, builds Braun SSA (JIR-R), and optimizes globally.",
      win: "Zero rustc_private in jsc-link; byte-for-byte deterministic order-independent linking; cached sysroots survive all linker/optimizer edits.",
      files: ["backend/", "rcgjs-object/", "jsc-link/", "JIR.md"]
    },
    {
      num: "02",
      tags: ["memory", "pl"],
      tagLabel: "Memory Model",
      badgeClass: "pill-rust",
      title: "Rust's Memory Model Without Linear Memory (Slots, Identity & Typed Blocks)",
      tldr: "Maps Rust aggregates directly onto JS objects/arrays and references onto { buf, off } slots so JS interop is zero-trampoline and GC-native.",
      trap: "Emulating flat byte arrays like Emscripten/Wasm forces an allocator, manual GC roots, and UTF-8/UTF-16 copies at every JS API call. Conversely, naive JS objects break &mut primitives and raw pointer arithmetic.",
      solution: "Indirect types (structs/arrays/enums) alias by JS object identity; address-taken direct locals box in 1-elem arrays yielding { buf, off } slots. __rt.alloc creates typed heap blocks specializing on first *mut u8 → *mut T cast; dealloc poisons freed blocks so UAF traps loudly. POD slices lower to zero-copy TypedArray.subarray/as_chunks views.",
      win: "292 B gzip-9 runtime floor; passes 64 unmodified crates.io suites including hashbrown RawTable, encoding_rs, and yaml-rust2.",
      files: ["runtime/shim.js", "jsc-link/src/lower/js/pod_codec.rs", "CONTRACT.md"]
    },
    {
      num: "03",
      tags: ["memory", "perf"],
      tagLabel: "V8 / JSC Perf",
      badgeClass: "pill-emerald",
      title: "Lazy _live_addrs + Zero-Mint ptr_align_mask (Bit-Tagged Pointers & GC Cliff)",
      tldr: "Supports real low-bit pointer tagging (bytes::Bytes) in JS without a flat heap — while eliminating a catastrophic V8 FinalizationRegistry OOM.",
      trap: "Minting synthetic integer addresses eagerly in a WeakMap + FinalizationRegistry for every ptr as usize (like core::str::from_utf8 alignment checks) causes 820 MB FR cell bloat and V8 OOM at ~20M calls.",
      solution: "Recognize alignment checks and lower them to zero-allocation __rt.ptr_align_mask(p, mask). Keep synthetic address minting lazy (_live_addrs stays null if resolve_addr is unreachable) with bounded per-turn FR sweeps.",
      win: "31× faster on 10M align checks (3.6 s → 115 ms, 0 MB heap delta); 60× less heap on 5M rt.addr() calls; 1,073/1,073 upstream bytes tests pass.",
      files: ["oracle/BENCHMARKS.md", "runtime/shim.js", "jsc-link/src/lower/js/rvalue.rs"]
    },
    {
      num: "04",
      tags: ["pl", "memory"],
      tagLabel: "PL & IR",
      badgeClass: "pill-cyan",
      title: "Selective Two-Stage &str Pointer Provenance Demand Analysis",
      tldr: "Zero-overhead primitive strings by default; automatic { $b, $o, $l } fat-slice promotion ONLY when non-stdlib code observes &str pointer offsets.",
      trap: "Primitive JS strings collapse identical subslices (breaking parser crates like toml/winnow, pest, and nom that compute token.as_ptr() - base.as_ptr()), whereas making every &str a fat object hurts serde_json and regex.",
      solution: "analysis/str_provenance.rs runs whole-program demand analysis across reachable non-stdlib functions, filtering out stdlib plumbing, alignment masks, and same-origin cursor diffs. Promotes &str to deduplicated { $b, $o, $l } fat slices only when needed.",
      win: "0% regression (byte-identical output) on serde_json, pulldown-cmark, and regex; unlocks 100% pass rate on toml, yaml-rust2, pest, and nom.",
      files: ["jsc-link/src/analysis/str_provenance.rs", "jsc-link/src/lower/bstr/"]
    },
    {
      num: "05",
      tags: ["verify", "pl"],
      tagLabel: "Verification",
      badgeClass: "pill-emerald",
      title: "Fail-Closed Verification Trinity: rcgjs-interp + Proof Witnesses + Oracle",
      tldr: "Every optimization pass is checked by structural verifiers, independent proof-witness replay, operational-semantics equivalence, and 23,708 differential tests.",
      trap: "Whole-program optimizers combining escape analysis, ABI flattening, SoA, and range BCE easily harbor silent miscompilations that only surface in complex real-world crates.",
      solution: "1) rcgjs-interp evaluates JIR-S Body and JIR-R Func over one abstract heap with alias-preserving Canon (run_body == run_func). 2) RCGJS_WITNESS_CHECK=1 independently replays const/branch/range/invoke proofs and discards any failed rewrite. 3) Transactional Phase C retries with an empty ABI plan on decline. 4) 9-family LLVM wasm32 differential fuzzer + 23,708 oracle tests.",
      win: "Zero silent miscompiles across 8,247 stdlib/59-crate + 15,254 unmodified upstream tests (0 release skips across 64 crates).",
      files: ["rcgjs-interp/src/lib.rs", "jsc-link/src/opt/witness.rs", "oracle/", "scripts/fuzz/"]
    },
    {
      num: "06",
      tags: ["perf", "pl"],
      tagLabel: "V8 / JSC Perf",
      badgeClass: "pill-cyan",
      title: "Economic Whole-Program Planner: SoA TypedArrays, Flat ABI & 32-Bit i64 Pairs",
      tldr: "Legality only creates candidates; PhysicalEvaluator screens ABI groups in parallel on minified bytes & loop allocations before rewriting.",
      trap: "Blindly flattening structs or using JS BigInt for every i64 blows up bundle size and hammers V8 allocation/GC in hot loops.",
      solution: "plan/physical_cost.rs prices ABI-connected groups in parallel. Non-escaping Vec<FlatStruct> splits into parallel TypedArray columns (SoA); private slices drop off when zero-offset is proven; Option<&T> uses null niches; hot i64 paths lower to 4-arg 32-bit lo/hi pairs instead of BigInt; SipHash switched from BigInt to 32-bit halves.",
      win: "Track 1–3 delivered 6.3×–8.9× speedup on ffi-core (33k ops/s), 3.6×–3.9× on bytes, 2.3×–2.5× on regex, and -15% to -59% raw bundle size.",
      files: ["jsc-link/src/plan/physical_cost.rs", "jsc-link/src/plan/soa_vec.rs", "jsc-link/src/lower/js/i64_pair.rs"]
    },
    {
      num: "07",
      tags: ["memory", "verify"],
      tagLabel: "Memory Model",
      badgeClass: "pill-rust",
      title: "Exact Unwind Cleanup (Drop + catch_unwind) Over JS Exceptions",
      tldr: "Preserves Rust's real MIR unwind edges via -Cpanic=unwind so LIFO destructors run accurately across both Rust panics and thrown JS host errors.",
      trap: "Compiling with panic=abort leaks destructors when JS host callbacks throw, while naïve try/catch blurs compiler safety aborts with catchable Rust panics or reads properties off untrusted thrown host values.",
      solution: "Compile against mires32-unwind with -Cpanic=unwind; lower unwind edges to structured try/catch cleanup blocks. Cross-realm Symbol.for WeakSets separate catchable js_panic_error panics from uncatchable js_abort traps without inspecting/mutating host objects. prune_invoke elides try/catch whenever no throw is reachable.",
      win: "Passes 3-frame LIFO JS callback unwind tests, coretests panic/catch_unwind suites, and Terminator::Assert unwind drop cleanup.",
      files: ["jsc-link/src/opt/prune_invoke/", "runtime/shim.js", "patches/unwind/"]
    },
    {
      num: "08",
      tags: ["dx", "verify"],
      tagLabel: "FFI & DX",
      badgeClass: "pill-violet",
      title: "Single-Schema FFI (BoundaryKind + MarshalPool) & Full-Stack DX",
      tldr: "Zero-drift .d.mts + cyclic ADT marshaling + __proto__ defense + stable-Rust cargo-mires CLI + zero-dep .d.ts bindgen + React 19 Vite HMR.",
      trap: "Separate type classifiers for .d.ts vs JS wrappers drift silently; inline marshaling hits recursion caps on Box<T> trees; plain obj[k]=v allows __proto__ pollution; nightly rustc_private scares off users.",
      solution: "BoundaryKind (classified once from TyCtxt) drives both .d.mts and named recursive MarshalPool helpers ($m_in_N/$m_out_N, verified at depth 27+, 0 B on identity exports, Object.defineProperty for __proto__). cargo-mires isolates nightly behind stable Rust via RUSTC_WRAPPER; mires-bindgen parses .d.ts in pure zero-dep Rust; mires-react brings rsx! + Vite Fast Refresh.",
      win: "207/207 multi-engine Node/Bun/Deno FFI runs + strict tsc + 31 @ts-expect-error checks; clean --message-format=json CLI for build tools & coding agents.",
      files: ["backend/src/jir/classify.rs", "jsc-link/src/lower/js/export_boundary.rs", "cargo-mires/", "mires-react/", "mires-bindgen/"]
    }
  ];

  // ------------------------------------------------------------------------
  // 4. RUST -> JS MEMORY & CARRIER REPRESENTATION EXPLORER
  // ------------------------------------------------------------------------
  const REPRESENTATIONS = [
    {
      id: "scalars",
      type: "i8..i32 / u8..u32 / i64 / u128",
      hint: "Masked JS Numbers, BigInt & 32-bit lo/hi pairs",
      title: "Integers & Floating-Point Scalars",
      badge: "Exact Rust Wrapping & IEEE-754",
      baselineCode: `// i32 / u32 / isize / usize (32-bit target):
(a + b) | 0          // i32 wrapping add
(a + b) >>> 0        // u32 wrapping add
Math.imul(a, b)      // exact 32-bit wrap mul
// i64 / u64 / i128 / u128:
BigInt.asIntN(64, a + b)
// f32:
Math.fround(x + y)   // rounded after EVERY op`,
      baselineNote: "Zero allocation for 32-bit ints and floats. Negative zero (-0) is normalized via +0 on float-to-int saturating casts (__rt.f2i).",
      optCode: `// Hot internal i64/u64 paths (lower/js/i64_pair.rs):
// Avoids heap-allocated JS BigInt! Passes lo/hi 32-bit ints:
fn hash_step(a_lo, a_hi, b_lo, b_hi) { ... }
// Smi-safe u32 struct fields (plan/smi_fields.rs):
// Proven <= i32::MAX -> stored as V8 Smi / Int32Array`,
      optNote: "Replacing BigInt SipHash with 32-bit-half arithmetic + i64_pair was a major contributor to the 2×–3.9× Track 1 speedups.",
      edge: "Edge case guarded by fuzz family a: f32/f64 -0.0 bit patterns, NaN clamping to 0 in saturating float→int casts, and ES2018 syntax ceiling printing BigInt(\"...\") instead of 1n literals.",
      svg: `<svg viewBox="0 0 640 132" xmlns="http://www.w3.org/2000/svg">
        <rect x="12" y="14" width="290" height="104" rx="10" fill="#131a27" stroke="#fb923c" stroke-width="1.4"/>
        <text x="26" y="36" fill="#fb923c" font-family="JetBrains Mono,monospace" font-size="11" font-weight="700">BASELINE i64 / u64</text>
        <rect x="26" y="48" width="260" height="54" rx="7" fill="#0b0f17" stroke="#475569"/>
        <text x="40" y="72" fill="#e2e8f0" font-family="JetBrains Mono,monospace" font-size="12">JS BigInt (heap allocated)</text>
        <text x="40" y="90" fill="#94a3b8" font-family="JetBrains Mono,monospace" font-size="11">BigInt.asUintN(64, a + b)</text>
        <path d="M 308 66 L 344 66" stroke="#38bdf8" stroke-width="2"/>
        <polygon points="342,61 352,66 342,71" fill="#38bdf8"/>
        <rect x="358" y="14" width="270" height="104" rx="10" fill="#131a27" stroke="#34d399" stroke-width="1.4"/>
        <text x="372" y="36" fill="#34d399" font-family="JetBrains Mono,monospace" font-size="11" font-weight="700">OPTIMIZED i64_pair (HOT PATH)</text>
        <rect x="372" y="48" width="116" height="54" rx="7" fill="#0b0f17" stroke="#34d399"/>
        <text x="386" y="72" fill="#34d399" font-family="JetBrains Mono,monospace" font-size="12">lo: int32</text>
        <text x="386" y="90" fill="#94a3b8" font-family="JetBrains Mono,monospace" font-size="10">unboxed Smi</text>
        <rect x="498" y="48" width="116" height="54" rx="7" fill="#0b0f17" stroke="#38bdf8"/>
        <text x="512" y="72" fill="#38bdf8" font-family="JetBrains Mono,monospace" font-size="12">hi: int32</text>
        <text x="512" y="90" fill="#94a3b8" font-family="JetBrains Mono,monospace" font-size="10">unboxed Smi</text>
      </svg>`
    },
    {
      id: "refs",
      type: "&mut x / *mut T (Slots)",
      hint: "Direct { buf, off } slots vs Indirect object identity",
      title: "References, Raw Pointers & Addressable Cells",
      badge: "Element-Indexed Slots",
      baselineCode: `// Address-taken primitive local (let mut x = 5; let p = &mut x;):
let x = [5];               // 1-element CellDef box
let p = { buf: x, off: 0 };// assignable place: p.buf[p.off] = 6
// Pointer arithmetic:
p.add(k) => { buf: p.buf, off: p.off + k }
// Indirect value (struct/array/enum):
// &s IS s itself (aliased by JS object identity)!`,
      baselineNote: "Every dereference is a direct assignable JS expression (p.buf[p.off]), with no linear memory address calculation.",
      optCode: `// Partial Escape Analysis (opt/partial_escape/):
// If &mut x never escapes the function (or after inlining):
//   CellDef unboxes back into a plain SSA register:
let x = 5;
x = 6; // zero array box, zero { buf, off } slot allocation!
// Inlined direct slot stores avoid helper call overhead.`,
      optNote: "PEA + inlining scalarizes almost all short-lived &mut local borrows back into plain JS let bindings.",
      edge: "Edge case: *target = new_enum_val cannot use Object.assign alone because stale payload keys from a larger prior variant would survive; __rt.overwrite deletes old keys first!",
      svg: `<svg viewBox="0 0 640 132" xmlns="http://www.w3.org/2000/svg">
        <rect x="12" y="14" width="215" height="104" rx="10" fill="#131a27" stroke="#38bdf8" stroke-width="1.4"/>
        <text x="26" y="36" fill="#38bdf8" font-family="JetBrains Mono,monospace" font-size="11" font-weight="700">SLOT POINTER (&amp;mut i32)</text>
        <text x="26" y="64" fill="#e2e8f0" font-family="JetBrains Mono,monospace" font-size="12">{ buf: ───────►</text>
        <text x="26" y="88" fill="#fbbf24" font-family="JetBrains Mono,monospace" font-size="12">  off: 2 }</text>
        <rect x="258" y="26" width="166" height="80" rx="8" fill="#0b0f17" stroke="#fb923c" stroke-width="1.4"/>
        <text x="272" y="47" fill="#fb923c" font-family="JetBrains Mono,monospace" font-size="10.5" font-weight="700">BACKING JS ARRAY</text>
        <rect x="272" y="58" width="32" height="34" rx="4" fill="#1e293b"/><text x="284" y="80" fill="#94a3b8" font-family="JetBrains Mono,monospace" font-size="12">0</text>
        <rect x="308" y="58" width="32" height="34" rx="4" fill="#1e293b"/><text x="320" y="80" fill="#94a3b8" font-family="JetBrains Mono,monospace" font-size="12">1</text>
        <rect x="344" y="58" width="32" height="34" rx="4" fill="#064e3b" stroke="#34d399"/><text x="355" y="80" fill="#34d399" font-family="JetBrains Mono,monospace" font-size="12">2</text>
        <rect x="380" y="58" width="32" height="34" rx="4" fill="#1e293b"/><text x="392" y="80" fill="#94a3b8" font-family="JetBrains Mono,monospace" font-size="12">3</text>
        <rect x="444" y="14" width="184" height="104" rx="10" fill="#131a27" stroke="#34d399" stroke-width="1.4"/>
        <text x="458" y="36" fill="#34d399" font-family="JetBrains Mono,monospace" font-size="11" font-weight="700">AFTER PEA UNBOX</text>
        <text x="458" y="68" fill="#e2e8f0" font-family="JetBrains Mono,monospace" font-size="12">let x = 42;</text>
        <text x="458" y="92" fill="#94a3b8" font-family="JetBrains Mono,monospace" font-size="11">0 heap allocs</text>
      </svg>`
    },
    {
      id: "vec",
      type: "Vec<T> & &[T] Slices",
      hint: "Typed heap block → NativeVec / SoA TypedArray columns",
      title: "Vectors, Slices & Structure-of-Arrays (SoA)",
      badge: "Zero Object Alloc in Hot Loops",
      baselineCode: `// Baseline Vec<T> (RawVec over __rt.alloc typed block):
{ ptr: { buf: Array/TypedArray, off: 0 }, cap, len }
// Baseline &[T] / &mut [T]:
{ buf, off, len } // subslices share buf!`,
      baselineNote: "Even baseline subslices share their backing array with O(1) slicing. __rt.dealloc clears and poisons freed blocks.",
      optCode: `// 1. NativeVec: Vec<u32> -> plain TypedArray / packed JS Array
// 2. SoA Vec<FlatStruct> (plan/soa_vec.rs, 2..12 scalar fields):
{ buf: { f0: Float64Array, f1: Int32Array, f2: Uint8Array }, len }
// 3. Flat direct-call slice ABI (plan/abi_flat/):
fn sum(buf, off, len)     // no {buf,off,len} wrapper!
fn sum_zero(buf, len)     // when off === 0 proven at ALL callers!`,
      optNote: "SoA turns Vec<Point> into parallel TypedArray columns so tight geometry/tree loops never allocate a single element object.",
      edge: "SoA triggers ONLY when escape analysis proves no element &T / *const T escapes to exports, statics, Box/Rc/Arc, or raw byte casts (fail-closed).",
      svg: `<svg viewBox="0 0 640 136" xmlns="http://www.w3.org/2000/svg">
        <rect x="12" y="12" width="265" height="112" rx="10" fill="#131a27" stroke="#fb923c" stroke-width="1.4"/>
        <text x="26" y="33" fill="#fb923c" font-family="JetBrains Mono,monospace" font-size="11" font-weight="700">AoS BASELINE (N JS OBJECTS)</text>
        <rect x="26" y="45" width="74" height="64" rx="6" fill="#0b0f17" stroke="#475569"/>
        <text x="34" y="66" fill="#e2e8f0" font-family="JetBrains Mono,monospace" font-size="10.5">{ x: 1.0</text>
        <text x="34" y="82" fill="#e2e8f0" font-family="JetBrains Mono,monospace" font-size="10.5">  y: 2.0</text>
        <text x="34" y="98" fill="#e2e8f0" font-family="JetBrains Mono,monospace" font-size="10.5">  w: 3 }</text>
        <rect x="108" y="45" width="74" height="64" rx="6" fill="#0b0f17" stroke="#475569"/>
        <text x="116" y="66" fill="#e2e8f0" font-family="JetBrains Mono,monospace" font-size="10.5">{ x: 4.0</text>
        <text x="116" y="82" fill="#e2e8f0" font-family="JetBrains Mono,monospace" font-size="10.5">  y: 5.0</text>
        <text x="116" y="98" fill="#e2e8f0" font-family="JetBrains Mono,monospace" font-size="10.5">  w: 6 }</text>
        <text x="194" y="82" fill="#94a3b8" font-family="JetBrains Mono,monospace" font-size="13">... × N</text>
        <path d="M 284 68 L 318 68" stroke="#34d399" stroke-width="2"/>
        <polygon points="316,63 326,68 316,73" fill="#34d399"/>
        <rect x="332" y="12" width="296" height="112" rx="10" fill="#131a27" stroke="#34d399" stroke-width="1.4"/>
        <text x="346" y="33" fill="#34d399" font-family="JetBrains Mono,monospace" font-size="11" font-weight="700">SoA OPTIMIZED (3 DENSE TYPEDARRAYS)</text>
        <rect x="346" y="43" width="268" height="21" rx="4" fill="#0b0f17" stroke="#38bdf8"/><text x="354" y="58" fill="#38bdf8" font-family="JetBrains Mono,monospace" font-size="11">f0: Float64Array [ 1.0, 4.0, ... ]</text>
        <rect x="346" y="69" width="268" height="21" rx="4" fill="#0b0f17" stroke="#a78bfa"/><text x="354" y="84" fill="#a78bfa" font-family="JetBrains Mono,monospace" font-size="11">f1: Float64Array [ 2.0, 5.0, ... ]</text>
        <rect x="346" y="95" width="268" height="21" rx="4" fill="#0b0f17" stroke="#34d399"/><text x="354" y="110" fill="#34d399" font-family="JetBrains Mono,monospace" font-size="11">f2: Uint32Array  [  3,   6,  ... ]</text>
      </svg>`
    },
    {
      id: "str",
      type: "&str & String",
      hint: "UTF-16 (dev) · ByteStr (release) · Selective Fat Slice",
      title: "Strings & Selective Pointer Provenance",
      badge: "3-Mode Adaptive Carrier",
      baselineCode: `// Dev (js-str=utf16):
&str   => JS primitive String ("hello")
String => NativeString { s: "hello", cap: 5 }
// Release (js-str=bytes, fat_str=false — serde_json, regex):
&str   => ByteStr UTF-8 byte view / cached TextEncoder buffer`,
      baselineNote: "Zero UTF-8/UTF-16 bounce on ASCII/JS interop, and ByteStr makes byte-oriented parsers (pulldown-cmark, regex) index UTF-8 bytes directly.",
      optCode: `// When analysis/str_provenance.rs detects non-stdlib ptr/offset demand
// (toml/winnow, yaml-rust2, pest, nom -> fat_str = true):
&str => { $b: Uint8Array, $o: offset, $l: len }
// Deduplicated hoisted literals: $fs$h...
// "a + a"[0..1] vs "a + a"[4..5] preserve distinct $o (0 vs 4)!`,
      optNote: "Programs that don't inspect &str addresses pay literally 0 bytes and 0 cycles; parser crates that do automatically stay 100% sound.",
      edge: "Documented exact-capacity note: NativeString from format!/to_string may report exact-fit capacity() == len() (never below len()).",
      svg: `<svg viewBox="0 0 640 132" xmlns="http://www.w3.org/2000/svg">
        <rect x="12" y="14" width="286" height="104" rx="10" fill="#131a27" stroke="#38bdf8" stroke-width="1.4"/>
        <text x="26" y="36" fill="#38bdf8" font-family="JetBrains Mono,monospace" font-size="11" font-weight="700">fat_str = false (serde_json, regex)</text>
        <rect x="26" y="48" width="258" height="54" rx="7" fill="#0b0f17" stroke="#38bdf8"/>
        <text x="40" y="72" fill="#e2e8f0" font-family="JetBrains Mono,monospace" font-size="12">ByteStr / primitive JS String</text>
        <text x="40" y="90" fill="#34d399" font-family="JetBrains Mono,monospace" font-size="11">0% provenance overhead · fast FFI</text>
        <rect x="322" y="14" width="306" height="104" rx="10" fill="#131a27" stroke="#a78bfa" stroke-width="1.4"/>
        <text x="336" y="36" fill="#a78bfa" font-family="JetBrains Mono,monospace" font-size="11" font-weight="700">fat_str = true (toml, pest, nom)</text>
        <rect x="336" y="48" width="278" height="54" rx="7" fill="#0b0f17" stroke="#a78bfa"/>
        <text x="346" y="71" fill="#e2e8f0" font-family="JetBrains Mono,monospace" font-size="10.2">{ $b: Uint8Array("a + a"), $o: 4, $l: 1 }</text>
        <text x="346" y="90" fill="#fbbf24" font-family="JetBrains Mono,monospace" font-size="10">subslice.as_ptr() - base.as_ptr() === 4</text>
      </svg>`
    },
    {
      id: "enums",
      type: "enum / Option<T> / Result",
      hint: "Tagged objects → Null-Niche & Integer Discriminants",
      title: "Algebraic Data Types & Niche Optimization",
      badge: "plan/enum_repr.rs",
      baselineCode: `// Fieldless #[repr(u8)] enum => numeric discriminant (0, 1, 2)
// Other fieldless enum       => variant string ("Red", "Blue")
// Payload enum (baseline):
{ TAG: "Some", _0: val }
{ TAG: "None" }`,
      baselineNote: "Struct/enum fields named 'TAG' are sanitized to 'TAG_' so discriminant keys never collide with user fields.",
      optCode: `// NullNiche (Option<&T>, Option<Box<T>>, Option<NonNull<T>>):
None    => null
Some(x) => x          // ZERO wrapper object!
// SentinelNiche (Option<bool>, Option<NonZeroU32>):
None    => -1 / 0     // unboxed scalar!
// Small payload enums -> compact integer TAG (0, 1, 2) for switch LUT`,
      optNote: "Eliminates wrapper allocations across Option/Result hot loops and integrates seamlessly with Option::as_slice (_resolve_fm).",
      edge: "Uninhabited variants like Result<Impossible, E> are folded recursively via value::is_uninhabited so unreachable match arms disappear.",
      svg: `<svg viewBox="0 0 640 128" xmlns="http://www.w3.org/2000/svg">
        <rect x="12" y="14" width="286" height="100" rx="10" fill="#131a27" stroke="#fb923c" stroke-width="1.4"/>
        <text x="26" y="36" fill="#fb923c" font-family="JetBrains Mono,monospace" font-size="11" font-weight="700">BASELINE Option&lt;Box&lt;Node&gt;&gt;</text>
        <rect x="26" y="48" width="258" height="50" rx="7" fill="#0b0f17" stroke="#475569"/>
        <text x="38" y="70" fill="#e2e8f0" font-family="JetBrains Mono,monospace" font-size="11.5">Some: { TAG: "Some", _0: node }</text>
        <text x="38" y="88" fill="#94a3b8" font-family="JetBrains Mono,monospace" font-size="11.5">None: { TAG: "None" }</text>
        <path d="M 304 64 L 340 64" stroke="#34d399" stroke-width="2"/>
        <polygon points="338,59 348,64 338,69" fill="#34d399"/>
        <rect x="354" y="14" width="274" height="100" rx="10" fill="#131a27" stroke="#34d399" stroke-width="1.4"/>
        <text x="368" y="36" fill="#34d399" font-family="JetBrains Mono,monospace" font-size="11" font-weight="700">OPTIMIZED NullNiche</text>
        <rect x="368" y="48" width="246" height="50" rx="7" fill="#0b0f17" stroke="#34d399"/>
        <text x="380" y="70" fill="#34d399" font-family="JetBrains Mono,monospace" font-size="11.5">Some: node   (direct object!)</text>
        <text x="380" y="88" fill="#38bdf8" font-family="JetBrains Mono,monospace" font-size="11.5">None: null   (1 check: x !== null)</text>
      </svg>`
    },
    {
      id: "dyn",
      type: "&dyn Trait & Rc<str>",
      hint: "Fat { ptr, meta } vtables, supertrait upcasting & unsized tails",
      title: "Trait Objects, Vtables & Unsized Struct Tails",
      badge: "JIR_SCHEMA 29 Native",
      baselineCode: `// &dyn Trait fat pointer:
{ ptr: receiver, meta: $vtable_Foo_for_Bar }
// Const vtable array (in tcx.vtable_entries order):
const $vtable = [drop_glue_or_null, size, align, method0, method1, super_vt];
// Virtual dispatch:
v.meta[slot](v.ptr, ...args)`,
      baselineNote: "Supertrait upcasting (dyn Sub → dyn Super) encodes explicit CastKind::DynUpcast { slot }: selects meta[i] for non-primary supertraits or identity for primary supertraits.",
      optCode: `// 1. opt/devirtualize.rs: resolves known concrete receivers to direct calls!
// 2. Unsized struct tails (PointerForm::FatTail):
//    RcInner<str>, ArcInner<[T]>, ArcInner<dyn Trait> store trailing tail
//    metadata directly from JsFacts::unsized_tail.
// 3. Sized Rc/Arc::from_raw uses __rt.field_ptr / unproject_field_or.`,
      optNote: "Supports Box<dyn Any>, Arc::from(Box<dyn Trait>), const-generic vtables disambiguated by type_id_hash, and full supertrait upcasting.",
      edge: "Documented boundary: bare Rc::<str>::from_raw fails closed at link time because raw *const str carries no enclosing RcInner block.",
      svg: `<svg viewBox="0 0 640 132" xmlns="http://www.w3.org/2000/svg">
        <rect x="12" y="16" width="210" height="100" rx="10" fill="#131a27" stroke="#a78bfa" stroke-width="1.4"/>
        <text x="26" y="38" fill="#a78bfa" font-family="JetBrains Mono,monospace" font-size="11" font-weight="700">FAT POINTER (&amp;dyn Sub)</text>
        <text x="26" y="66" fill="#e2e8f0" font-family="JetBrains Mono,monospace" font-size="12">{ ptr:  receiverObj,</text>
        <text x="26" y="88" fill="#38bdf8" font-family="JetBrains Mono,monospace" font-size="12">  meta: ─────────► }</text>
        <rect x="252" y="16" width="376" height="100" rx="10" fill="#0b0f17" stroke="#38bdf8" stroke-width="1.4"/>
        <text x="266" y="38" fill="#38bdf8" font-family="JetBrains Mono,monospace" font-size="11" font-weight="700">CONST VTABLE ARRAY (tcx.vtable_entries)</text>
        <rect x="266" y="52" width="58" height="44" rx="5" fill="#1e293b"/><text x="275" y="78" fill="#fb923c" font-family="JetBrains Mono,monospace" font-size="10.5">[0]drop</text>
        <rect x="330" y="52" width="58" height="44" rx="5" fill="#1e293b"/><text x="337" y="78" fill="#94a3b8" font-family="JetBrains Mono,monospace" font-size="10.5">[1]size</text>
        <rect x="394" y="52" width="64" height="44" rx="5" fill="#1e293b"/><text x="401" y="78" fill="#94a3b8" font-family="JetBrains Mono,monospace" font-size="10.5">[2]align</text>
        <rect x="464" y="52" width="70" height="44" rx="5" fill="#064e3b" stroke="#34d399"/><text x="473" y="78" fill="#34d399" font-family="JetBrains Mono,monospace" font-size="10.5">[3]fn0</text>
        <rect x="540" y="52" width="76" height="44" rx="5" fill="#2e1065" stroke="#a78bfa"/><text x="546" y="78" fill="#a78bfa" font-family="JetBrains Mono,monospace" font-size="10.5">[4]super</text>
      </svg>`
    },
    {
      id: "async",
      type: "async fn & Future ↔ Promise",
      hint: "Coroutine state objects + monomorphic Future pollers",
      title: "Async Coroutines, Poll State Machines & JS Promises",
      badge: "Native Microtask Interop",
      baselineCode: `// Rust coroutine state machine:
{ TAG: 0, $s0: saved_local_0, $s1: saved_local_1 }
// Polled via standard core::future::Future::poll(Pin<&mut Self>, &mut Context)
// Bridges to JS Promises via mires-js microtask queue (queueMicrotask)`,
      baselineNote: "Real Rust async blocks, custom Poll combinators, and Pin<Box<dyn Future>> work identically to native Rust.",
      optCode: `// Monomorphic Future poller lowering (lower/js/):
// Eliminates redundant Pin/Context wrapper overhead across direct async chains.
// #[js_export] async fn foo() -> Result<T, E>:
//   Automatically returns a JS Promise<T> that resolves on Ok(T) and rejects on Err(E)!`,
      optNote: "Zero external async runtime needed — rides directly on the JS engine's native microtask queue and event loop.",
      edge: "Tested in fuzz family h (manual Future single-step polling + Pin<Box<dyn Future>> + Waker::noop) and oracle/js-ffi async/Promise interop.",
      svg: `<svg viewBox="0 0 640 124" xmlns="http://www.w3.org/2000/svg">
        <rect x="14" y="16" width="180" height="90" rx="10" fill="#131a27" stroke="#fb923c" stroke-width="1.4"/>
        <text x="28" y="38" fill="#fb923c" font-family="JetBrains Mono,monospace" font-size="11" font-weight="700">RUST COROUTINE</text>
        <text x="28" y="64" fill="#e2e8f0" font-family="JetBrains Mono,monospace" font-size="11.5">{ TAG: state_id,</text>
        <text x="28" y="84" fill="#94a3b8" font-family="JetBrains Mono,monospace" font-size="11.5">  $s0, $s1, ... }</text>
        <path d="M 200 61 L 236 61" stroke="#38bdf8" stroke-width="2"/>
        <polygon points="234,56 244,61 234,66" fill="#38bdf8"/>
        <rect x="250" y="16" width="174" height="90" rx="10" fill="#131a27" stroke="#38bdf8" stroke-width="1.4"/>
        <text x="264" y="38" fill="#38bdf8" font-family="JetBrains Mono,monospace" font-size="11" font-weight="700">MIRES POLLER</text>
        <text x="264" y="64" fill="#e2e8f0" font-family="JetBrains Mono,monospace" font-size="11.5">queueMicrotask</text>
        <text x="264" y="84" fill="#94a3b8" font-family="JetBrains Mono,monospace" font-size="11">spawn_local_catch</text>
        <path d="M 430 61 L 466 61" stroke="#34d399" stroke-width="2"/>
        <polygon points="464,56 474,61 464,66" fill="#34d399"/>
        <rect x="480" y="16" width="146" height="90" rx="10" fill="#131a27" stroke="#34d399" stroke-width="1.4"/>
        <text x="494" y="38" fill="#34d399" font-family="JetBrains Mono,monospace" font-size="11" font-weight="700">JS HOST</text>
        <text x="494" y="64" fill="#e2e8f0" font-family="JetBrains Mono,monospace" font-size="12">Promise&lt;T&gt;</text>
        <text x="494" y="84" fill="#94a3b8" font-family="JetBrains Mono,monospace" font-size="10.5">native await</text>
      </svg>`
    }
  ];

  // ------------------------------------------------------------------------
  // 5. BENCHMARK & METRIC CHARTS (Exact verified numbers)
  // ------------------------------------------------------------------------
  const BENCH_DATASETS = {
    bundle: {
      title: "Brotli-11 Transfer Size (KB): Mires release-speed vs LLVM wasm32",
      subtitle: "Exact byte sizes of self-contained .mjs bundles (inline runtime) vs raw wasm32-unknown-unknown (no wasm-bindgen glue).",
      badges: [
        { text: "1.36×–1.97× of raw wasm32", cls: "pill-emerald" },
        { text: "-15% to -59% raw vs prior baseline", cls: "pill-cyan" }
      ],
      labels: ["serde_json", "pulldown-cmark", "regex", "toml (fat_str)", "yaml-rust2 (fat)", "encoding_rs", "bytes", "ffi-core"],
      series: [
        { label: "Mires release-speed (Brotli-11 KB)", data: [101.3, 161.1, 416.6, 178.7, 116.9, 163.1, 28.9, 68.4], color: "#fb923c" },
        { label: "LLVM wasm32 raw (Brotli-11 KB)", data: [51.3, 87.0, 243.1, 96.5, 71.4, 120.2, 11.5, null], color: "#38bdf8" }
      ],
      unit: "KB",
      insightsHtml: `
        <h4>Key Bundle-Size Takeaways</h4>
        <ul class="check-list">
          <li><strong>1.36×–1.97× over the wire</strong> vs bare <code>wasm32-unknown-unknown</code> on medium-to-large crates — WITHOUT adding <code>wasm-bindgen</code> JS glue or WebAssembly streaming instantiation overhead.</li>
          <li><strong>encoding_rs sits at just 1.36×</strong> (163.1 KB vs 120.2 KB Brotli-11) thanks to hoisted read-only constant tables.</li>
          <li><strong>Track 1–3 shrunk raw JS 15%–59%</strong> across every crate (<code>ffi-core</code>: 778 → 322 KB, -58.6%; <code>bytes</code>: -35.8%; <code>pulldown-cmark</code>: -31.6%).</li>
        </ul>
        <table class="insight-table">
          <thead><tr><th>Crate</th><th class="num">Mires Br</th><th class="num">Wasm Br</th><th class="num">Ratio</th></tr></thead>
          <tbody>
            <tr><td>encoding_rs</td><td class="num">163.1 KB</td><td class="num">120.2 KB</td><td class="num"><strong>1.36×</strong></td></tr>
            <tr><td>yaml-rust2</td><td class="num">116.9 KB</td><td class="num">71.4 KB</td><td class="num">1.64×</td></tr>
            <tr><td>regex</td><td class="num">416.6 KB</td><td class="num">243.1 KB</td><td class="num">1.71×</td></tr>
            <tr><td>pulldown-cmark</td><td class="num">161.1 KB</td><td class="num">87.0 KB</td><td class="num">1.85×</td></tr>
            <tr><td>toml (fat_str)</td><td class="num">178.7 KB</td><td class="num">96.5 KB</td><td class="num">1.85×</td></tr>
            <tr><td>serde_json</td><td class="num">101.3 KB</td><td class="num">51.3 KB</td><td class="num">1.97×</td></tr>
            <tr><td>bytes</td><td class="num">28.9 KB</td><td class="num">11.5 KB</td><td class="num">2.51×</td></tr>
          </tbody>
        </table>`
    },
    speed: {
      title: "Track 1–3 Runtime Speedup Factor (Node V8 vs Bun JSC vs Deno V8)",
      subtitle: "Speedup vs pre-Track-1 baseline (f51fee2) with 100% bit-exact FNV-1a checksum parity across all engines.",
      badges: [
        { text: "Up to 8.87× faster (ffi-core)", cls: "pill-emerald" },
        { text: "6.7× of wasm32 on pulldown-cmark", cls: "pill-cyan" }
      ],
      labels: ["ffi-core", "bytes", "regex", "encoding_rs", "pulldown-cmark", "serde_json", "yaml-rust2", "toml (fat_str)"],
      series: [
        { label: "Node (V8) speedup ×", data: [6.31, 3.65, 2.51, 2.34, 2.00, 1.32, 1.09, 0.90], color: "#34d399" },
        { label: "Bun (JSC) speedup ×", data: [8.87, 1.36, 2.25, 1.58, 2.05, 1.03, 1.08, 1.00], color: "#fb923c" },
        { label: "Deno (V8) speedup ×", data: [6.66, 3.89, 2.38, 2.46, 2.03, 1.38, 1.15, 1.01], color: "#38bdf8" }
      ],
      unit: "×",
      insightsHtml: `
        <h4>Throughput &amp; Honest wasm32 Gap</h4>
        <ul class="check-list">
          <li><strong>Biggest wins:</strong> 32-bit-half SipHash (killing BigInt), Symbol-backed block metadata, zero-Proxy <code>pod_elem_view</code>, cached <code>bstr_bytes</code>, and bitwise <code>_scalar_load</code>/<code>_scalar_store</code>.</li>
          <li><strong>Parallel link times:</strong> Wavefront inlining + parallel Phase O/B2/C cut <code>regex</code> link time ~83s → <strong>46.6s</strong> (<code>ffi-core</code> 5.7s, <code>bytes</code> 2.4s).</li>
          <li><strong>Honest next targets:</strong> <code>yaml-rust2</code> (33.7× wasm32) and <code>serde_json</code> (21.9×) still pay per-char slicing/dispatch; lowering non-escaping <code>as_chunks</code> loops directly to TypedArray indices will shrink <code>encoding_rs</code> (13× Bun).</li>
        </ul>
        <table class="insight-table">
          <thead><tr><th>Workload</th><th class="num">Best Mires</th><th class="num">ops/sec</th><th class="num">vs wasm32</th></tr></thead>
          <tbody>
            <tr><td>ffi-core</td><td class="num">0.030 ms (Bun)</td><td class="num"><strong>33,129</strong></td><td class="num">n/a (FFI)</td></tr>
            <tr><td>bytes</td><td class="num">0.053 ms (Deno)</td><td class="num"><strong>18,984</strong></td><td class="num">14.5×</td></tr>
            <tr><td>pulldown-cmark</td><td class="num">0.225 ms (Node)</td><td class="num"><strong>4,453</strong></td><td class="num"><strong>6.7×</strong></td></tr>
            <tr><td>toml (fat_str)</td><td class="num">0.327 ms (Deno)</td><td class="num"><strong>3,054</strong></td><td class="num"><strong>8.5×</strong></td></tr>
            <tr><td>serde_json</td><td class="num">0.397 ms (Bun)</td><td class="num">2,517</td><td class="num">21.9×</td></tr>
            <tr><td>regex</td><td class="num">0.711 ms (Deno)</td><td class="num">1,406</td><td class="num">15.1×</td></tr>
            <tr><td>encoding_rs</td><td class="num">1.27 ms (Bun)</td><td class="num">785</td><td class="num"><strong>13.0×</strong></td></tr>
          </tbody>
        </table>`
    },
    floor: {
      title: "Runtime Floor (Identity Program, Gzip-9 Bytes) Across 9 Compilers",
      subtitle: "From experiments/library-matrix/MATRIX.md — minimum payload shipped before any application logic (lower is better).",
      badges: [
        { text: "mires: 292 B gzip-9 (241 B Brotli)", cls: "pill-emerald" },
        { text: "0 embedded JS · 0 eval", cls: "pill-violet" }
      ],
      labels: ["ReScript", "Melange", "Kotlin/JS", "Rust (mires)", "Scala.js", "Elm (+host)", "Dart2JS", "Go (GopherJS)", "js_of_ocaml"],
      series: [
        { label: "Identity floor (Gzip-9 Bytes)", data: [66, 66, 66, 292, 3604, 3886, 13118, 13739, 21349], color: "#a78bfa" }
      ],
      unit: "B",
      logScale: true,
      insightsHtml: `
        <h4>Why 292 B Matters (and Honest Matrix Context)</h4>
        <ul class="check-list">
          <li><strong>Aggressive tree-shaking:</strong> <code>ShimIndex</code> slices <code>runtime/shim.js</code> (10.8k LOC) by lexical dependency closure — an identity function ships just <strong>416 B raw / 292 B gzip-9 / 241 B Brotli-11</strong>.</li>
          <li><strong>Beats heavy runtimes by orders of magnitude:</strong> 12× smaller floor than Scala.js, 45× smaller than Dart2JS, 47× smaller than GopherJS, 73× smaller than <code>js_of_ocaml</code>.</li>
          <li><strong>Honest tradeoff on library matrix:</strong> Once a Rust program pulls in monomorphized <code>core</code>/<code>alloc</code> (e.g. <code>minisearch</code> or <code>marked</code>), mires bundles are currently larger and ~2–10× slower than idiomatic JS/ReScript ports — because Rust semantics (overflow masks, UTF-8 byte indexing, slices, drop glue) are richer than JS-native languages like ReScript.</li>
        </ul>
        <table class="insight-table">
          <thead><tr><th>Compiler</th><th class="num">Raw</th><th class="num">Gzip-9</th><th class="num">Brotli-11</th></tr></thead>
          <tbody>
            <tr><td><strong>Rust (mires)</strong></td><td class="num">416 B</td><td class="num"><strong>292 B</strong></td><td class="num"><strong>241 B</strong></td></tr>
            <tr><td>Scala.js</td><td class="num">11,335 B</td><td class="num">3,604 B</td><td class="num">3,214 B</td></tr>
            <tr><td>Elm (+ host)</td><td class="num">9,679 B</td><td class="num">3,886 B</td><td class="num">3,510 B</td></tr>
            <tr><td>Dart2JS</td><td class="num">38,726 B</td><td class="num">13,118 B</td><td class="num">11,652 B</td></tr>
            <tr><td>GopherJS</td><td class="num">41,652 B</td><td class="num">13,739 B</td><td class="num">12,404 B</td></tr>
            <tr><td>js_of_ocaml</td><td class="num">67,208 B</td><td class="num">21,349 B</td><td class="num">18,719 B</td></tr>
          </tbody>
        </table>`
    },
    loc: {
      title: "Workspace Architecture: 383,275 LOC Safe Rust Across 18 Crates",
      subtitle: "Notice the deliberate architectural inversion: only 3.1% of the compiler touches unstable rustc_private internals.",
      badges: [
        { text: "unsafe_code = \"deny\"", cls: "pill-emerald" },
        { text: "96.9% rustc-independent", cls: "pill-cyan" }
      ],
      labels: [
        "jsc-link (linker+opt)",
        "rcgjs-object (IR+AST)",
        "cargo-mires (CLI)",
        "js-extern-macro",
        "backend (rustc_private)",
        "mires-std (sysroot)",
        "mires-build (build.rs)",
        "mires-js (host SDK)",
        "mires-bindgen (.d.ts)",
        "structurizer + interp",
        "mires-react/web/other"
      ],
      series: [
        {
          label: "Rust Source LOC",
          data: [243994, 34674, 16474, 13779, 11958, 10715, 9719, 8153, 7363, 10957, 15489],
          color: "#38bdf8"
        }
      ],
      unit: "LOC",
      horizontal: true,
      insightsHtml: `
        <h4>Architectural Proportions That Tell a Story</h4>
        <ul class="check-list">
          <li><strong>jsc-link (244.0k LOC, 63.7%):</strong> All analyses, planners, SSA optimizer, proof witnesses, JS AST lowering, and chunking live in a normal Cargo crate.</li>
          <li><strong>backend (11.9k LOC, 3.1%):</strong> Tiny surface area exposed to nightly <code>rustc_private</code> churn.</li>
          <li><strong>rcgjs-object (34.7k LOC, 9.0%):</strong> Shared binary format, JIR-S/JIR-R schemas, JS AST, minifier, source maps.</li>
          <li><strong>Verification + Relooper (11.0k LOC):</strong> <code>structurizer</code> (5.8k) + <code>rcgjs-interp</code> (5.2k) are clean, standalone, property-tested libraries.</li>
          <li><strong>DX Ecosystem (69.5k LOC):</strong> <code>cargo-mires</code>, <code>mires-std</code>, <code>mires-build</code>, <code>mires-js</code>, <code>mires-bindgen</code>, <code>mires-web</code>, <code>mires-react</code>, and proc macros.</li>
        </ul>`
    }
  };

  // ------------------------------------------------------------------------
  // 6. FOUNDER INTERVIEW Q&A WAR ROOM (14 Tailored Questions for Mandeep & Lorian)
  // ------------------------------------------------------------------------
  const INTERVIEW_QA = [
    {
      id: "q1",
      cat: "pl",
      who: "Mandeep · PL & Strategy",
      whoClass: "pill-violet",
      q: "Why compile Rust to JavaScript instead of WebAssembly? Where does mires genuinely win over wasm32 + wasm-bindgen, and where does Wasm win?",
      signal: "Testing technical realism, trade-off judgment, and whether you actually understand browser execution models rather than blindly evangelizing your project.",
      tldr: "Wasm wins on raw CPU-bound throughput over flat byte buffers (codecs, cryptography, physics — 6–20× faster). Mires wins on JS/DOM-heavy boundaries, zero-copy object interop, instant synchronous ESM loading, tiny islands (292 B floor vs Wasm+bindgen boilerplate), and letting JS engines GC Rust-created structures without manual free() leaks.",
      deep: [
        "Every Wasm ↔ JS string or object call pays UTF-8 ↔ UTF-16 transcoding and linear-memory copy/allocation glue (wasm-bindgen), plus manual .free() discipline on JS handles.",
        "Mires values ARE JS values: a Rust String or HashMap or HostHandle lives on V8's GC heap, shares browser DOM references directly, and ships as a single synchronous ES module (1.36–1.97× Brotli vs bare wasm32 without bindgen glue).",
        "Also unlocks environments where WebAssembly is restricted (strict CSP without wasm-unsafe-eval, lightweight edge isolates, or micro-islands where a 30 KB Wasm runtime floor is unacceptable)."
      ],
      bridge: "Directly mirrors Indices' own thesis: choosing the right abstraction layer for the web instead of forcing every web workflow through a heavyweight browser/runtime bridge."
    },
    {
      id: "q2",
      cat: "pl",
      who: "Mandeep · PL & Memory Model",
      whoClass: "pill-violet",
      q: "Rust assumes a flat linear address space with raw pointers, provenance, and transmute; JavaScript has GC objects with no addresses. Where does your abstraction leak — and how do you keep it sound?",
      signal: "Classic PL researcher probe! He wants to know if you hand-wave memory-model mismatches or have a crisp formal boundary with fail-closed semantics.",
      tldr: "We don't pretend JS has flat memory — we model Rust's structured access patterns directly ({ buf, off } slots, typed heap blocks, POD TypedArray views, selective fat_str, lazy _live_addrs) and enforce a strict fail-closed link error whenever a surviving construct truly demands flat linear struct-field addresses.",
      deep: [
        "Direct address-taken scalars box into 1-element arrays { buf, off }; indirect aggregates alias by JS object identity; heap blocks specialize on first *mut u8 → *mut T cast and poison on dealloc.",
        "Two real-world crates forced principled provenance solutions: bytes::Bytes (low-bit integer pointer tagging → lazy _live_addrs + resolve_addr) and toml/winnow/pest/nom (&str subslice offset arithmetic → selective whole-program fat_str demand analysis).",
        "Explicit fail-closed boundaries: C-style #[repr(C)] struct-prefix casts (unsafe-libyaml / serde_yaml_ng), mixed-width ThinBox header+payload packing, >16 B alignment, and Rc::<str>::from_raw. If any survive DCE, jsc-link refuses to emit JS and prints the exact reachability chain."
      ],
      bridge: "Knowing precisely where an abstraction holds vs fails closed is the exact engineering mindset needed for hardened sandboxes and multi-tenant isolation."
    },
    {
      id: "q3",
      cat: "pl",
      who: "Mandeep · Compiler Architecture",
      whoClass: "pill-violet",
      q: "Why split rustc_codegen_mires from jsc-link with a custom binary IR (JIR-S → JIR-R) instead of emitting JS straight from MIR inside rustc?",
      signal: "Probing system decomposition, build/test ergonomics, and why two IR layers exist instead of one.",
      tldr: "Three reasons: (1) Isolation — only 11.9k LOC (3.1%) touches unstable rustc_private, so 244k LOC of optimizer/linker tests run in seconds on standard Cargo and cached sysroots survive linker edits; (2) Whole-program visibility — SoA, flat ABI, null niches, and fat_str demand require seeing every caller across crates; (3) Clean separation of MIR encoding (JIR-S) from SSA optimization (JIR-R).",
      deep: [
        "JIR-S (postcard + raw deflate, Format v31, Schema 29) preserves MIR fidelity so backend stays dumb, fast, and auditable. OriginTable lives outside Body so semantic identity ignores debug spans.",
        "JIR-R is built by Braun-style SSA construction in jsc-link, separating pure SSA ValueDefs from addressable CellDefs and adding explicit Move ops so Func::verify catches use-after-move bugs mechanically.",
        "Separating S2 ItemSummary (with SipHash-1-3-128 NormalizedBody hashes) from S3 blobs lets jsc-link merge duplicate monomorphizations across CGUs and rlibs without even inflating dead bodies."
      ],
      bridge: "Clean process/schema boundaries (thin adapter + self-contained core engine) scale beautifully in fast-moving Rust teams."
    },
    {
      id: "q4",
      cat: "pl",
      who: "Mandeep · PL & Verification",
      whoClass: "pill-violet",
      q: "Whole-program optimizers (SoA, flat ABI, BCE, partial escape analysis) are notorious for subtle miscompiles. How do you actually trust yours across 64 crates?",
      signal: "Mandeep cares deeply about formal-ish correctness and engineering rigor. This is your single strongest PL flex — nail every layer!",
      tldr: "We layer 5 independent mechanical oracles so an optimizer bug can't validate itself: structural Func::verify, dual operational-semantics interpreter (rcgjs-interp), independent proof-witness replay (RCGJS_WITNESS_CHECK=1), transactional ABI rollback, and 23,708 differential tests + an LLVM wasm32 fuzzer.",
      deep: [
        "rcgjs-interp evaluates JIR-S Body and JIR-R Func over one shared abstract heap + event trace with alias-partition-preserving Canon, testing SSA lowering as run_body(..) == run_func(..) including mutated &mut pointee snapshots.",
        "RCGJS_WITNESS_CHECK=1 (witness.rs, 3.1k LOC) records explicit proof witnesses for const folds, branch folds, arena/IV bounds checks, and invoke pruning, then re-derives them independently — any mismatch declines and discards the rewrite rather than miscompiling.",
        "Transactional Phase C collects lowered declarations before mutating the item table; if any ABI-reshaped item declines, the driver cleanly retries once from Phase A with an empty ABI plan (fault-injected in CI via JSC_JIR_ABI_FAULT).",
        "Nightly 9-family differential fuzzer compares 5 mires profiles against LLVM wasm32 with automatic line-drop shrinking, plus 23,708 differential oracle tests (0 release skips across 64 unmodified crates)."
      ],
      bridge: "Matches Indices' exact philosophy: ship fast with high velocity while enforcing hard, mechanical correctness guarantees in critical infrastructure."
    },
    {
      id: "q5",
      cat: "pl",
      who: "Mandeep · Compilers / CFG",
      whoClass: "pill-violet",
      q: "How does your structurizer turn arbitrary Rust MIR CFGs (including unwind edges and irreducible loops) into clean JS without emitting a giant switch(pc) state machine?",
      signal: "Checking real compiler-theory depth (dominators, relooper, critical edges, exception handling).",
      tldr: "structurizer/ (5.8k LOC) is a generic Rust port of js_of_ocaml's relooper with multi-way decision trees (dtree.rs). Reducible loops and branches become clean while/if/switch/labeled-block trees with unused labels stripped; irreducible multi-entry loops localize a small Dispatch switch inside otherwise structured code.",
      deep: [
        "Before structurization, lower/structure.rs splits critical edges that carry out-of-SSA phi copies so edge copies execute strictly on the right transition.",
        "Multi-way Rust match discriminants use decision trees (switch_max_case = 60, splitting huge sparse matches via binary comparisons) while small loop continuations duplicate within a Payload::cost() budget (small_limit = 20).",
        "Unwind edges from -Cpanic=unwind lower into structured try/catch handlers wrapping only blocks with throwing invokes — and prune_invoke eliminates try/catch completely when interprocedural effect analysis proves no throw or unwinding panic is reachable."
      ],
      bridge: "Structured JS output lets V8 TurboFan and JSC FTL optimize hot loops directly instead of choking on irreducible dispatch switches."
    },
    {
      id: "q6",
      cat: "pl",
      who: "Mandeep · Determinism & Distributed Systems",
      whoClass: "pill-violet",
      q: "How do you merge duplicate monomorphized items across multiple CGUs and rlibs deterministically when different CGUs number blocks or inline slightly differently?",
      signal: "Mandeep's distributed-systems + databases brain loves deterministic consensus/canonicalization rules!",
      tldr: "We distinguish true duplicates (same SemanticKey = (link_name, ItemId)) from link_dedup aliases (different monomorphizations that print identical JS), canonicalize bodies through a 7-rule NormalizedBody pass, hash with fixed-key SipHash-1-3-128, and break remaining ties by picking the smaller hash.",
      deep: [
        "7 normalization rules: drop StorageLive/Dead/Nop; collapse borrowck FalseEdge/FalseUnwind to Goto; RPO-renumber reachable blocks (dropping dead blocks); renumber locals in declaration/first-mention order; exclude OriginTable spans (keeping #[track_caller] SourceFactId); content-re-intern strings/bytes; keep global TypeIds.",
        "If two distinct SemanticKeys collide on one link_name → hard NameCollision link error. If same key with differing normalized hashes (e.g. different upstream MIR inlining) → deterministic min(semantic_hash) choice, completely independent of .o/.rlib CLI order.",
        "We never use Rust's randomized DefaultHasher or HashMap anywhere in serialized state — strictly BTreeMap / sorted Vec + fixed-key Hash128."
      ],
      bridge: "Deterministic, order-independent canonicalization is foundational to reproducible builds, caching, and distributed compilation/execution."
    },
    {
      id: "q7",
      cat: "pl",
      who: "Mandeep · Maintenance & Pragmatism",
      whoClass: "pill-violet",
      q: "You maintain 22 patches on core and alloc. Isn't patching the Rust stdlib a huge maintenance liability across toolchain upgrades?",
      signal: "Testing pragmatic engineering trade-offs — did you patch stdlib lazily, or only where MIR erases semantic intent?",
      tldr: "Every patch exists for a specific semantic boundary where raw stdlib internals fight JS semantics (e.g. SWAR word-aligned memchr pointer tricks, formatting machinery bloating every bounds panic, or diagnostic markers for NativeVec/NativeString). They are tiny, isolated, and re-verified on every nightly bump via the 8,247-test coretests/alloctests oracle.",
      deep: [
        "Examples: 0005-scalar-memchr replaces 64-bit pointer-alignment word tricks with clean scalar scans; 0001/0024 strip heavyweight core::fmt machinery from default bounds panics; 0018/0020/0022/0023 expose diagnostic markers so jsc-link recognizes RawVec, String, Vec, and Rc<[T]> generically without hardcoding internal field offsets.",
        "Because cargo-mires ships prebuilt cached sysroots tied to a pinned internal nightly while user projects stay on stable Rust, end users never see or apply these patches.",
        "Every patch is gated by upstream unmodified coretests (1,947 tests) and alloctests (647 tests) so any semantic breakage surfaces immediately."
      ],
      bridge: "Pragmatic vertical integration: taking a tiny, well-tested seam inside a dependency to eliminate massive fragile heuristics downstream."
    },
    {
      id: "q8",
      cat: "perf",
      who: "Mandeep · Performance & Honesty",
      whoClass: "pill-cyan",
      q: "In your own benchmarks, mires is 6.7×–33× slower than LLVM wasm32 and produces larger bundles on the library matrix than ReScript or Scala.js. What's fundamental vs fixable?",
      signal: "Huge integrity + depth test! Never get defensive about benchmarks — break down the exact root causes with profiler precision.",
      tldr: "Part is fundamental (JS engines lack Wasm's linear memory & unboxed value structs, and Rust ships monomorphized core/alloc with exact overflow & UTF-8 semantics that JS-native languages like ReScript skip). A large chunk IS fixable — we already drove 2×–8.9× speedups and -15% to -59% size drops in Tracks 1–3, and we know the exact remaining hotspots.",
      deep: [
        "Fundamental tax: JS Numbers are IEEE-754 f64 (requiring |0 / >>>0 / Math.imul masks for exact Rust wrapping), structs are heap objects unless PEA/SoA eliminates them, and Rust's core/alloc monomorphization creates more code than thin JS wrappers like ReScript.",
        "Already fixed in Tracks 1–3: killed BigInt SipHash (32-bit halves), Symbol-backed block metadata, zero-Proxy pod_elem_view, hoisted read-only const tables, cached bstr_bytes → 6.3–8.9× speedup on ffi-core, 3.6–3.9× on bytes, 2.3–2.5× on regex, 6.7× of wasm32 on pulldown-cmark.",
        "Next concrete targets: (1) yaml-rust2 (33.7×) & serde_json (21.9×) still allocate transient subslices & hit polymorphic enum dispatch in tight parser loops; (2) encoding_rs (13× Bun / 19.5× Node) still constructs chunk view objects in as_chunks loops instead of lowering directly to TypedArray index arithmetic."
      ],
      bridge: "Data-driven profiling + clear separation of fundamental limits vs next engineering wins is how real infra teams cut tail latency."
    },
    {
      id: "q9",
      cat: "perf",
      who: "Mandeep · Systems Debugging",
      whoClass: "pill-cyan",
      q: "Tell me about the nastiest performance or memory cliff you hit while building mires, and how you diagnosed and fixed it.",
      signal: "Looking for battle-scarred debugging stories — real profiling, root-cause isolation, and orders-of-magnitude fixes.",
      tldr: "Two favorite war stories: (1) a V8 FinalizationRegistry OOM cliff at 20M pointer alignment checks (fixed with zero-mint ptr_align_mask + lazy _live_addrs → 31× faster, 0 MB heap growth), and (2) superlinear 45s–250s link times in jsc-link release builds (fixed via 6 algorithmic + parallel bottlenecks → 7.3×–34.8× faster with 0 B output delta).",
      deep: [
        "Runtime V8 cliff: core::str::from_utf8() runs align_offset(4) in hot loops. Minting a synthetic address registered every transient slice in V8's FinalizationRegistry (~820 MB FR cells for 10M calls, fatal OOM at 20M). Lowering alignment masks to pure offset math (__rt.ptr_align_mask) dropped 10M calls from 3.6 s → 115 ms with 0 B address space consumed.",
        "Compiler latency cliff: jsc-link took >250s on release builds of large crates. Profiling exposed quadratic hot spots: SfpUsagePolicy (150× fix), linear CFG collapse (432× fix), InternsPool cloning (500× faster, 5× less RSS), OGroupCache, PhysicalEvaluator local batch-and-bisect (>20×), plus wavefront-parallel inlining across cores (regex link time 83s → 46.6s)."
      ],
      bridge: "Directly translates to Indices' focus on minimal-latency sandboxes and diagnosing pathological distributed/runtime tails."
    },
    {
      id: "q10",
      cat: "dx",
      who: "Mandeep & Lorian · Craft & AI Tools",
      whoClass: "pill-emerald",
      q: "Mires is 383k LOC and your repo uses AI coding workflows (CLAUDE.md). At Indices we use AI tools to move fast too, but insist on deep human understanding and craftsmanship. How do you prevent architectural rot?",
      signal: "Directly echoes a literal sentence in Indices' job description! They want to know you DRIVE AI tools with ironclad architectural taste and verification, not vibe-coding slop.",
      tldr: "Humans own the invariants, seams, and verification oracles; AI accelerates implementation inside those guardrails. In mires, no change can 'look plausible' and slip through — it must satisfy unsafe_code=\"deny\", Clippy lints, Func::verify, independent proof witnesses, rcgjs-interp, and 23,708 differential tests against unmodified upstream Rust crates.",
      deep: [
        "Architectural boundaries are mechanically enforced: backend can't import jsc-link; JIR_SCHEMA bumps force explicit migrations; BoundaryKind eliminates dual-classifier drift; Clippy enforces too_many_lines, fn_params_excessive_bools, and undocumented_unsafe_blocks.",
        "Independent verification beats code review alone: witness.rs re-derives optimizer claims using separate code paths so a hallucinated optimization assumption fails closed immediately.",
        "Periodic dedicated refactoring stages (e.g. git log Stages 0–4: splitting link.rs, killing global OnceLock<Opts>, adding JIR_SCHEMA type-level invariants, decomposing dce/export_boundary) actively pay down complexity before adding new waves."
      ],
      bridge: "Exact cultural match for Indices: high agency + AI leverage + ruthless craftsmanship and verification in core systems."
    },
    {
      id: "q11",
      cat: "security",
      who: "Lorian · Security & JS Runtime",
      whoClass: "pill-rust",
      q: "When bridging untrusted JS objects into compiled Rust (and returning Rust maps/errors back to JS), what security or isolation pitfalls did you have to harden against?",
      signal: "Lorian's security-researcher lens: prototype pollution, cross-realm confusion, DoS via deep recursion, UAF, and dynamic code execution.",
      tldr: "Five concrete hardenings: (1) __proto__ prototype-pollution defense via Object.defineProperty on HashMap exports; (2) cross-realm Symbol.for WeakSets so abort checks never read/trigger getters on untrusted host objects; (3) zero eval/new Function anywhere in emitted JS; (4) named MarshalPool helpers eliminating unbounded codegen/stack-depth blowups on recursive Box<T>; (5) poisoned dealloc blocks trapping UAF loudly.",
      deep: [
        "Prototype pollution bug caught by our own FFI oracle: serializing a Rust HashMap<String, V> containing key \"__proto__\" via out[k] = v mutates Object.prototype instead of defining an own property. Guarding __proto__ with Object.defineProperty closed it cleanly.",
        "Side-effect-free error classification: marking compiler aborts on an external cross-realm WeakSet (Symbol.for(\"rustc_codegen_js.abort-errors.v1\")) means __rt.is_abort(err) never reads a property off an arbitrary host-thrown Proxy/object (preventing getter traps or mutation of frozen objects).",
        "Zero unsafe in the 383k LOC compiler itself (unsafe_code = \"deny\"), preventing memory corruption inside the compilation toolchain when compiling untrusted or complex crates."
      ],
      bridge: "Directly aligns with Lorian's work on hardened multi-tenant sandboxes, credential isolation, and hostile web environments."
    },
    {
      id: "q12",
      cat: "dx",
      who: "Mandeep & Lorian · Role Fit",
      whoClass: "pill-emerald",
      q: "How does building mires prepare you for Indices' actual roadmap — low-latency sandboxes, distributed tracing, interfacing with the messy web, and agent-friendly Rust CLIs?",
      signal: "Connecting the dots from your passion project to day-1 impact at Indices without sounding rehearsed.",
      tldr: "Mires forced me to go deep end-to-end across all four pillars in Rust: deep browser/JS engine internals (V8 & JSC), sound boundary enforcement across hostile/messy host semantics, profiling & slashing latency across a complex Rust system, and obsessing over CLI onboarding & JSON ergonomics (cargo-mires).",
      deep: [
        "Hardened runtime & minimal latency: Building a fail-closed Rust↔JS runtime boundary, diagnosing V8 FinalizationRegistry/hidden-class latency cliffs, and slashing compile/runtime overhead by 6–35× translates directly to low-latency sandboxed runtimes.",
        "Interfacing over web complexity: Writing pure-Rust .d.ts parsers (mires-bindgen), zero-trampoline DOM/React/Web bindings, and defending against JS quirks (__proto__, cross-realm objects, microtasks, Bun/Deno/Node divergences).",
        "CLI & Agent DX: Designing cargo-mires so users stay on stable Rust with zero manual setup (cargo mires setup, cached sysroots, --message-format=json, structured diagnostics) mirrors Indices' CLI + coding-agent focus.",
        "High agency / self-led depth: Taking a rustc codegen backend from scratch to passing 64 unmodified crates.io test suites proves comfort diving into unfamiliar internals (rustc MIR, relooper, V8/JSC) and owning outcomes end-to-end."
      ],
      bridge: "Ask them back: 'Which of those four representative projects is currently the tightest bottleneck for Indices — sandbox latency, web API reliability, or the CLI/agent loop?'"
    },
    {
      id: "q13",
      cat: "dx",
      who: "Mandeep · CLI & Onboarding DX",
      whoClass: "pill-cyan",
      q: "rustc codegen backends require nightly rustc_private. How did you make cargo-mires work seamlessly on stable Rust user projects?",
      signal: "Indices explicitly cares about obsessing over CLI onboarding and DX. Show how thoughtfully you engineered away toolchain friction.",
      tldr: "cargo-mires installs a self-contained prebuilt bundle (backend dylib + jsc-link + prebuilt sysroots) via `cargo mires setup` and injects itself as RUSTC_WRAPPER around a pinned isolated nightly toolchain — so the user's project, IDE (rust-analyzer), and native server crates stay 100% on stable Rust.",
      deep: [
        "Keyed sysroot cache: hashes only emit-affecting backend flags (and the backend dylib), so link-only flags (js-str, js-opt-report, js-jir-flat-abi) and linker upgrades reuse cached sysroots instantly.",
        "Single-crate fullstack build.rs support: mires-build calls `cargo-mires build --message-format=json`, uses `mires_build::is_target_build()` to prevent infinite build.rs recursion under `cfg(mires)`, emits `cargo:rerun-if-changed` for every transitive path dep, and generates a zero-dep `client_assets.rs` with SHA-256 hashes.",
        "Fast inner loop: `cargo mires check` / `watch` / `test --diff` (differential testing right in Cargo!) plus `vite-plugin-mires` with React Fast Refresh HMR."
      ],
      bridge: "Great CLI design hides extreme internal complexity behind a 2-command happy path while giving power users and agents clean JSON output."
    },
    {
      id: "q14",
      cat: "pl",
      who: "Mandeep · Senior Judgment",
      whoClass: "pill-violet",
      q: "If you were starting mires from scratch today knowing everything you know now, what architectural decision would you change on day one?",
      signal: "Senior engineers always have crisp hindsight. Giving a real, nuanced architectural critique of your own work shows deep ownership and maturity.",
      tldr: "Three things: (1) Start immediately with JIR-S/JIR-R + rcgjs-interp instead of evolving out of direct MIR-to-JS emission; (2) Make BoundaryKind a single-source-of-truth schema on day one rather than reconciling .d.mts and runtime marshalers later; (3) Design around -Cpanic=unwind + mires-std early instead of retrofitting unwind edges after a no_std panic=abort prototype.",
      deep: [
        "Direct MIR→JS was fast for an initial spike, but delayed whole-program SSA optimization and left legacy fallback paths we later had to dismantle.",
        "Retrofitting unified BoundaryKind (Schema 26) and MarshalPool eliminated an entire class of .d.mts vs runtime drift bugs and cyclic Box<T> depth crashes — starting schema-first saves months.",
        "Similarly, building the PhysicalEvaluator economic screening model upfront (instead of ad-hoc heuristics) would have prevented early release-size regressions and superlinear inliner probes."
      ],
      bridge: "Shows you don't fall in love with legacy code — you refactor cleanly toward stronger invariants as soon as the real abstractions reveal themselves."
    }
  ];

  // ------------------------------------------------------------------------
  // HELPERS
  // ------------------------------------------------------------------------
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  function escapeHtml(str) {
    return str
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // Single-pass deterministic syntax highlighter (never touches emitted HTML spans)
  const TOKEN_RE =
    /("(?:\\.|[^"\\])*")|(#\[[^\]]+\])|\b(pub|fn|let|mut|struct|enum|const|for|in|while|if|else|return|use|as|move|export|function|new|of|null|true|false|interface|body|async|await)\b|\b(Vec|String|Option|Result|Box|HashMap|BTreeMap|Point|Node|Float64Array|Uint32Array|Int32Array|Uint8Array|BigInt|Record|Promise|Region|BoundaryKind|TypeMeta|Call|Aggregate|Deref|Field|usize|u32|u8|i32|i64|f64|str|bool)\b|\b(0x[0-9a-fA-F]+|\d+(?:\.\d+)?)\b/g;

  function highlightLineCode(codePart) {
    let out = "";
    let lastIndex = 0;
    TOKEN_RE.lastIndex = 0;
    let m;
    while ((m = TOKEN_RE.exec(codePart)) !== null) {
      if (m.index > lastIndex) {
        out += escapeHtml(codePart.slice(lastIndex, m.index));
      }
      const cls = m[1]
        ? "tok-str"
        : m[2]
        ? "tok-attr"
        : m[3]
        ? "tok-kw"
        : m[4]
        ? "tok-ty"
        : "tok-num";
      out += `<span class="${cls}">${escapeHtml(m[0])}</span>`;
      lastIndex = m.index + m[0].length;
    }
    if (lastIndex < codePart.length) {
      out += escapeHtml(codePart.slice(lastIndex));
    }
    return out;
  }

  function highlightCode(raw) {
    return raw
      .split("\n")
      .map((line) => {
        let codePart = line;
        let commentPart = "";
        let inStr = false;
        for (let i = 0; i < line.length; i++) {
          const ch = line[i];
          if (ch === '"' && line[i - 1] !== "\\") inStr = !inStr;
          if (!inStr && ch === "/" && line[i + 1] === "/") {
            codePart = line.slice(0, i);
            commentPart = line.slice(i);
            break;
          }
        }
        let html = highlightLineCode(codePart);
        if (commentPart) {
          html += `<span class="tok-cmt">${escapeHtml(commentPart)}</span>`;
        }
        return html;
      })
      .join("\n");
  }

  // ------------------------------------------------------------------------
  // 1. PIPELINE INTERACTIVITY
  // ------------------------------------------------------------------------
  function renderStageInspector(stageKey) {
    const stage = PIPELINE_STAGES[stageKey];
    const container = $("#stageInspector");
    if (!stage || !container) return;

    $$(".pipe-node").forEach((n) => {
      n.classList.toggle("active", n.dataset.stage === stageKey);
    });

    container.innerHTML = `
      <div class="inspector-top">
        <div class="inspector-title">
          <span class="pill ${stage.badgeClass}">${escapeHtml(stage.badge)}</span>
          <h3>${escapeHtml(stage.title)}</h3>
        </div>
        <div class="inspector-meta">
          <span class="file-chip">${escapeHtml(stage.loc)}</span>
        </div>
      </div>
      <div class="inspector-grid">
        <div class="inspector-block">
          <h4>How This Stage Works</h4>
          <p>${escapeHtml(stage.summary)}</p>
          <ul class="check-list inspector-deep-only">
            ${stage.bullets.map((b) => `<li>${escapeHtml(b)}</li>`).join("")}
          </ul>
        </div>
        <div class="inspector-block">
          <h4>Why This Matters (Founder Signal)</h4>
          <p>${escapeHtml(stage.why)}</p>
          <h4>Key Source Paths</h4>
          <div class="file-chips">
            ${stage.files.map((f) => `<span class="file-chip">${escapeHtml(f)}</span>`).join("")}
          </div>
        </div>
      </div>
    `;
  }

  function initPipeline() {
    $$(".pipe-node").forEach((node) => {
      const activate = () => renderStageInspector(node.dataset.stage);
      node.addEventListener("click", activate);
      node.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          activate();
        }
      });
    });
    renderStageInspector("phase-a");
  }

  // ------------------------------------------------------------------------
  // 2. CODE WALKTHROUGH STEPPER
  // ------------------------------------------------------------------------
  let currentScenario = "soa";
  let currentStep = 0;

  function renderWalkthrough() {
    const scenario = WALKTHROUGHS[currentScenario];
    const step = scenario.steps[currentStep];

    // Stepper bar
    const stepperBar = $("#stepperBar");
    stepperBar.innerHTML = scenario.steps
      .map(
        (s, idx) => `
        <button type="button" class="step-btn ${idx === currentStep ? "active" : ""}" data-step="${idx}">
          <span class="step-num">STEP 0${idx + 1}</span>
          <span class="step-lbl">${s.label.replace(/^\d+\.\s*/, "")}</span>
        </button>`
      )
      .join("");

    $$(".step-btn", stepperBar).forEach((btn) => {
      btn.addEventListener("click", () => {
        currentStep = Number(btn.dataset.step);
        renderWalkthrough();
      });
    });

    $("#walkFileLabel").textContent = step.file;
    const badgeEl = $("#walkStageBadge");
    badgeEl.textContent = step.badge;
    badgeEl.className = `badge ${step.badgeClass}`;
    $("#walkCode").innerHTML = highlightCode(step.code);
    $("#walkExplainTitle").textContent = step.title;
    $("#walkExplainBody").textContent = step.body;
    $("#walkBullets").innerHTML = step.bullets.map((b) => `<li>${escapeHtml(b)}</li>`).join("");

    $("#walkPrev").disabled = currentStep === 0;
    $("#walkNext").disabled = currentStep === scenario.steps.length - 1;
  }

  function initWalkthrough() {
    $$(".scenario-tabs .tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        $$(".scenario-tabs .tab-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        currentScenario = btn.dataset.scenario;
        currentStep = 0;
        renderWalkthrough();
      });
    });

    $("#walkPrev").addEventListener("click", () => {
      if (currentStep > 0) {
        currentStep--;
        renderWalkthrough();
      }
    });

    $("#walkNext").addEventListener("click", () => {
      if (currentStep < WALKTHROUGHS[currentScenario].steps.length - 1) {
        currentStep++;
        renderWalkthrough();
      }
    });

    renderWalkthrough();
  }

  // ------------------------------------------------------------------------
  // 3. SPECIAL MOMENTS
  // ------------------------------------------------------------------------
  function renderMoments(filter = "all") {
    const grid = $("#momentsGrid");
    const items =
      filter === "all"
        ? SPECIAL_MOMENTS
        : SPECIAL_MOMENTS.filter((m) => m.tags.includes(filter));

    grid.innerHTML = items
      .map(
        (m) => `
      <article class="moment-card">
        <div class="moment-head">
          <span class="moment-num">MOMENT ${escapeHtml(m.num)}</span>
          <span class="pill ${m.badgeClass}">${escapeHtml(m.tagLabel)}</span>
        </div>
        <h3>${escapeHtml(m.title)}</h3>
        <p class="moment-tldr">${escapeHtml(m.tldr)}</p>
        <div class="moment-rows">
          <div class="moment-row"><strong class="lbl-trap">Trap:</strong>${escapeHtml(m.trap)}</div>
          <div class="moment-row"><strong class="lbl-sol">Design:</strong>${escapeHtml(m.solution)}</div>
          <div class="moment-row"><strong class="lbl-win">Result:</strong>${escapeHtml(m.win)}</div>
        </div>
        <div class="moment-foot">
          ${m.files.map((f) => `<span class="file-chip">${escapeHtml(f)}</span>`).join("")}
        </div>
      </article>`
      )
      .join("");
  }

  function initMoments() {
    $$("#momentFilters .chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        $$("#momentFilters .chip").forEach((c) => c.classList.remove("active"));
        chip.classList.add("active");
        renderMoments(chip.dataset.filter);
      });
    });
    renderMoments("all");
  }

  // ------------------------------------------------------------------------
  // 4. MEMORY & REPRESENTATION EXPLORER
  // ------------------------------------------------------------------------
  function renderReprDetail(id) {
    const item = REPRESENTATIONS.find((r) => r.id === id) || REPRESENTATIONS[0];
    $$(".repr-btn").forEach((b) => b.classList.toggle("active", b.dataset.repr === item.id));

    $("#reprDetail").innerHTML = `
      <div class="repr-header">
        <h3>${escapeHtml(item.title)}</h3>
        <span class="pill pill-cyan">${escapeHtml(item.badge)}</span>
      </div>
      <div class="repr-svg-box">${item.svg}</div>
      <div class="repr-compare">
        <div class="repr-panel">
          <h4 style="color: var(--rust);">Baseline Carrier (Dev / Pinned Boundary)</h4>
          <pre><code>${highlightCode(item.baselineCode)}</code></pre>
          <p>${escapeHtml(item.baselineNote)}</p>
        </div>
        <div class="repr-panel">
          <h4 style="color: var(--emerald);">Optimized Carrier (release-speed)</h4>
          <pre><code>${highlightCode(item.optCode)}</code></pre>
          <p>${escapeHtml(item.optNote)}</p>
        </div>
      </div>
      <div class="repr-edge">
        <strong>Subtle Soundness Invariant:</strong> ${escapeHtml(item.edge)}
      </div>
    `;
  }

  function initReprExplorer() {
    const list = $("#reprList");
    list.innerHTML = REPRESENTATIONS.map(
      (r, idx) => `
      <button type="button" class="repr-btn ${idx === 0 ? "active" : ""}" data-repr="${r.id}">
        <span class="r-type">${escapeHtml(r.type)}</span>
        <span class="r-hint">${escapeHtml(r.hint)}</span>
      </button>`
    ).join("");

    $$(".repr-btn", list).forEach((btn) => {
      btn.addEventListener("click", () => renderReprDetail(btn.dataset.repr));
    });
    renderReprDetail(REPRESENTATIONS[0].id);
  }

  // ------------------------------------------------------------------------
  // 5. BENCHMARKS & CHART.JS (WITH AUTOMATIC OFFLINE FALLBACK)
  // ------------------------------------------------------------------------
  let activeChartKey = "bundle";
  let chartInstance = null;

  function renderFallbackBars(ds) {
    const fb = $("#chartFallback");
    const canvas = $("#benchCanvas");
    canvas.classList.add("hidden");
    fb.classList.remove("hidden");

    const allVals = ds.series.flatMap((s) => s.data.filter((v) => typeof v === "number"));
    const maxVal = Math.max(...allVals, 1);

    fb.innerHTML = ds.labels
      .map((lbl, i) => {
        const bars = ds.series
          .map((s) => {
            const v = s.data[i];
            if (v == null) return "";
            const pct = ds.logScale
              ? (Math.log10(Math.max(v, 1)) / Math.log10(maxVal)) * 100
              : (v / maxVal) * 100;
            return `<div class="fb-row">
              <span class="mono" style="color: var(--text-muted);">${escapeHtml(lbl)}</span>
              <div class="fb-bar-track"><div class="fb-bar-fill" style="width:${Math.max(pct, 3)}%; background:${s.color};"></div></div>
              <span class="mono" style="text-align:right;">${v.toLocaleString()} ${ds.unit}</span>
            </div>`;
          })
          .join("");
        return bars;
      })
      .join("");
  }

  function renderBenchChart(key) {
    activeChartKey = key;
    const ds = BENCH_DATASETS[key];
    if (!ds) return;

    $("#chartTitle").textContent = ds.title;
    $("#chartSubtitle").textContent = ds.subtitle;
    $("#chartBadges").innerHTML = ds.badges
      .map((b) => `<span class="pill ${b.cls}">${b.text}</span>`)
      .join("");
    $("#benchInsights").innerHTML = ds.insightsHtml;

    const canvas = $("#benchCanvas");
    const fb = $("#chartFallback");

    if (typeof window.Chart === "undefined") {
      renderFallbackBars(ds);
      return;
    }

    canvas.classList.remove("hidden");
    fb.classList.add("hidden");

    if (chartInstance) {
      chartInstance.destroy();
      chartInstance = null;
    }

    const isLight = document.documentElement.dataset.theme === "light";
    const textColor = isLight ? "#334155" : "#cbd5e1";
    const gridColor = isLight ? "rgba(15,23,42,0.08)" : "rgba(148,163,184,0.12)";

    const datasets = ds.series.map((s) => ({
      label: s.label,
      data: s.data,
      backgroundColor: s.color + "cc",
      borderColor: s.color,
      borderWidth: 1.5,
      borderRadius: 6,
      maxBarThickness: 36
    }));

    const valueAxis = {
      type: ds.logScale ? "logarithmic" : "linear",
      beginAtZero: !ds.logScale,
      ticks: {
        color: textColor,
        font: { family: "JetBrains Mono, monospace", size: 11 },
        callback: (val) => `${Number(val).toLocaleString()} ${ds.unit}`
      },
      grid: { color: gridColor }
    };

    const catAxis = {
      ticks: {
        color: textColor,
        font: { family: "JetBrains Mono, monospace", size: 11 }
      },
      grid: { display: false }
    };

    chartInstance = new window.Chart(canvas.getContext("2d"), {
      type: "bar",
      data: { labels: ds.labels, datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        indexAxis: ds.horizontal ? "y" : "x",
        plugins: {
          legend: {
            display: ds.series.length > 1,
            labels: {
              color: textColor,
              font: { family: "Inter, sans-serif", size: 12 }
            }
          },
          tooltip: {
            backgroundColor: isLight ? "#0f172a" : "#1e293b",
            titleFont: { family: "JetBrains Mono, monospace", size: 12 },
            bodyFont: { family: "JetBrains Mono, monospace", size: 12 },
            callbacks: {
              label: (ctx) => {
                const v = ctx.raw;
                return v == null ? "n/a" : `${ctx.dataset.label}: ${Number(v).toLocaleString()} ${ds.unit}`;
              }
            }
          }
        },
        scales: ds.horizontal
          ? { x: valueAxis, y: catAxis }
          : { x: catAxis, y: valueAxis }
      }
    });
  }

  function initBenchmarks() {
    $$(".bench-tabs .tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        $$(".bench-tabs .tab-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        renderBenchChart(btn.dataset.chart);
      });
    });
    renderBenchChart("bundle");
  }

  // ------------------------------------------------------------------------
  // 6. INTERVIEW Q&A WAR ROOM
  // ------------------------------------------------------------------------
  const STORAGE_KEY = "mires_indices_mastered_v1";
  let qaCat = "all";
  let qaQuery = "";
  let allExpanded = false;
  let mastered = new Set();

  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");
    if (Array.isArray(saved)) mastered = new Set(saved);
  } catch (_) {}

  function saveMastered() {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify([...mastered]));
    } catch (_) {}
    $("#masteryCounter").textContent = `${mastered.size} / ${INTERVIEW_QA.length} rehearsed`;
  }

  function renderQaList() {
    const list = $("#qaList");
    const qLower = qaQuery.trim().toLowerCase();

    const filtered = INTERVIEW_QA.filter((item) => {
      if (qaCat !== "all" && item.cat !== qaCat) return false;
      if (!qLower) return true;
      const hay = `${item.q} ${item.tldr} ${item.signal} ${item.deep.join(" ")} ${item.bridge}`.toLowerCase();
      return hay.includes(qLower);
    });

    if (filtered.length === 0) {
      list.innerHTML = `<div class="moment-card"><p class="moment-tldr">No matching questions for "${escapeHtml(qaQuery)}".</p></div>`;
      return;
    }

    list.innerHTML = filtered
      .map((item, idx) => {
        const isMastered = mastered.has(item.id);
        const shouldOpen = allExpanded || idx === 0;
        return `
        <article class="qa-card ${shouldOpen ? "open" : ""} ${isMastered ? "mastered" : ""}" data-qa-id="${item.id}">
          <button type="button" class="qa-head" aria-expanded="${shouldOpen}">
            <div class="qa-head-left">
              <div class="qa-tags">
                <span class="pill ${item.whoClass}">${item.who}</span>
                ${isMastered ? '<span class="pill pill-emerald">✓ Rehearsed</span>' : ""}
              </div>
              <div class="qa-q">${escapeHtml(item.q)}</div>
            </div>
            <span class="qa-chevron" aria-hidden="true">›</span>
          </button>
          <div class="qa-body">
            <div class="qa-signal">
              <strong>What they're really testing:</strong> ${escapeHtml(item.signal)}
            </div>
            <div class="qa-answer-wrap">
              <div class="reveal-overlay">
                <button type="button" class="btn-primary reveal-btn">Reveal Prepared Answer</button>
              </div>
              <div class="qa-answer-content">
                <div class="qa-tldr-box">
                  <strong>30-Second Crisp Answer (TL;DR)</strong>
                  ${escapeHtml(item.tldr)}
                </div>
                <div class="qa-deep">
                  <h4>Deep Follow-Up Ammunition (If They Double-Click)</h4>
                  <ul class="check-list">
                    ${item.deep.map((d) => `<li>${escapeHtml(d)}</li>`).join("")}
                  </ul>
                </div>
                <div class="qa-bridge">
                  <strong>Natural Bridge to Indices:</strong> ${escapeHtml(item.bridge)}
                </div>
              </div>
            </div>
            <div class="qa-footer">
              <button type="button" class="master-btn ${isMastered ? "is-mastered" : ""}" data-master="${item.id}">
                ${isMastered ? "✓ Marked Rehearsed" : "Mark as Rehearsed"}
              </button>
            </div>
          </div>
        </article>`;
      })
      .join("");

    $$(".qa-card", list).forEach((card) => {
      const head = $(".qa-head", card);
      head.addEventListener("click", () => {
        const open = card.classList.toggle("open");
        head.setAttribute("aria-expanded", String(open));
      });

      const rev = $(".reveal-btn", card);
      if (rev) {
        rev.addEventListener("click", () => card.classList.add("revealed"));
      }

      const mBtn = $(".master-btn", card);
      if (mBtn) {
        mBtn.addEventListener("click", () => {
          const id = mBtn.dataset.master;
          if (mastered.has(id)) mastered.delete(id);
          else mastered.add(id);
          saveMastered();
          renderQaList();
        });
      }
    });
  }

  function initQa() {
    saveMastered();

    $$("#qaFilters .chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        $$("#qaFilters .chip").forEach((c) => c.classList.remove("active"));
        chip.classList.add("active");
        qaCat = chip.dataset.qaCat;
        renderQaList();
      });
    });

    $("#qaSearch").addEventListener("input", (e) => {
      qaQuery = e.target.value;
      renderQaList();
    });

    $("#rehearsalToggle").addEventListener("change", (e) => {
      $("#qaList").classList.toggle("rehearsal-active", e.target.checked);
      if (e.target.checked) {
        $$(".qa-card").forEach((c) => c.classList.remove("revealed"));
      }
    });

    $("#expandAllQa").addEventListener("click", () => {
      allExpanded = !allExpanded;
      $("#expandAllQa").textContent = allExpanded ? "Collapse All" : "Expand All";
      $$(".qa-card").forEach((card) => {
        card.classList.toggle("open", allExpanded);
        $(".qa-head", card).setAttribute("aria-expanded", String(allExpanded));
      });
    });

    renderQaList();
  }

  // ------------------------------------------------------------------------
  // 7. GLOBAL CONTROLS (THEME, TL;DR MODE, SCROLL PROGRESS, SHORTCUTS)
  // ------------------------------------------------------------------------
  function setTheme(theme) {
    document.documentElement.dataset.theme = theme;
    try {
      localStorage.setItem("mires_theme", theme);
    } catch (_) {}
    renderBenchChart(activeChartKey);
  }

  function setMode(mode) {
    document.documentElement.dataset.mode = mode;
    $$(".mode-btn").forEach((b) => b.classList.toggle("active", b.dataset.setMode === mode));
  }

  function initChrome() {
    try {
      const savedTheme = localStorage.getItem("mires_theme");
      if (savedTheme === "light" || savedTheme === "dark") {
        document.documentElement.dataset.theme = savedTheme;
      }
    } catch (_) {}

    $("#themeToggle").addEventListener("click", () => {
      const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
      setTheme(next);
    });

    $$(".mode-btn").forEach((btn) => {
      btn.addEventListener("click", () => setMode(btn.dataset.setMode));
    });

    // Reading progress & active nav spy
    const progressEl = $("#readingProgress");
    const sections = $$("main section[id]");
    const navAnchors = $$(".nav-links a");

    const onScroll = () => {
      const maxScroll = Math.max(document.documentElement.scrollHeight - window.innerHeight, 1);
      const pct = Math.min(100, Math.max(0, (window.scrollY / maxScroll) * 100));
      progressEl.style.width = `${pct}%`;

      let currentId = "";
      for (const sec of sections) {
        if (sec.getBoundingClientRect().top <= 120) currentId = sec.id;
      }
      navAnchors.forEach((a) => {
        a.classList.toggle("active", a.getAttribute("href") === `#${currentId}`);
      });
    };

    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();

    // Keyboard shortcuts (ignored when typing in inputs)
    document.addEventListener("keydown", (e) => {
      if (e.target.matches("input, textarea, select")) return;
      if (e.key === "t" || e.key === "T") {
        const next = document.documentElement.dataset.mode === "tldr" ? "full" : "tldr";
        setMode(next);
      } else if (e.key === "l" || e.key === "L") {
        const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
        setTheme(next);
      } else if (e.key === "/") {
        e.preventDefault();
        const search = $("#qaSearch");
        search.scrollIntoView({ behavior: "smooth", block: "center" });
        setTimeout(() => search.focus(), 200);
      }
    });
  }

  // Boot once DOM + deferred scripts are ready
  document.addEventListener("DOMContentLoaded", () => {
    initChrome();
    initPipeline();
    initWalkthrough();
    initMoments();
    initReprExplorer();
    initBenchmarks();
    initQa();
  });
})();
