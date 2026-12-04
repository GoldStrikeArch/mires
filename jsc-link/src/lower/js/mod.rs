//! The JavaScript lowering of a JIR-R [`Func`]: v1's `base.rs`/`place.rs`/`rvalue.rs`/`ptr.rs`/
//! `value.rs`/`constant.rs`/`emit.rs` over `&TypeTable + &Interns` and W6b's [`Plan`] instead of
//! a `TyCtxt` and MIR.
//!
//! [`JsCx`] is the lowering context one function is lowered through. Everything is a method on
//! it so W8 (`call.rs`, `intrinsics.rs`, `unsize.rs`) and W9 (`host.rs`, `template.rs`) extend it
//! by adding modules, not by threading new state:
//!
//! - `expr_of(v)`: the JavaScript expression of an SSA value — the cached inline expression when
//!   the plan inlined it, its `let` name otherwise (`ty_of(v)` is its type);
//! - `cell_expr(c)`/`cell_ty(c)`: a cell's storage expression (`x` or `x[0]` when boxed);
//! - `walk_place`/`borrow_view`/`raw_view`/`read_place`/`write_place` (`place.rs`);
//! - `deref_read`/`deref_write`/`write_indirect`/`ptr_*`/`cast_pointer`/`build_fat` (`ptr.rs`);
//! - `binary`/`unary`/`cast`/`aggregate`/`repeat`/`discriminant`/`set_discriminant` (`rvalue.rs`);
//! - `const_expr`/`string_literal`/`caller_location_value` (`constant.rs`);
//! - `temp(value)`: a hoisted `$tN` temporary declared in the prelude;
//! - `zombie(message)`: records a zombie and returns the `__rt.js_abort` poison expression;
//! - `loc_of(origin)`: the `Stmt::Loc` marker of an origin, deduplicated as v1 `names.rs::Locs`;
//! - `decline(op, detail)`: the one way to say no (never panic, never emit wrong JavaScript).

pub mod ast_util;
pub(crate) mod byte_view;
pub mod call;
pub mod constant;
pub mod emit;
pub mod export_boundary;
mod fn_opt;
pub mod function;
pub mod host;
pub mod host_box;
pub mod i64_pair;
pub mod intrinsics;
pub mod loop_opt;
pub mod module_ops;
pub mod place;
pub(crate) mod pod_codec;
pub mod post_opt;
pub mod ptr;
pub mod rvalue;
pub mod soa;
pub mod unsize;
pub mod value;
pub mod verify_ast;

pub(crate) use byte_view as byte_view_analysis;
pub use byte_view::{ByteView, ByteViewMode};

#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::OnceLock;

/// The ten link-time JS-AST / representation optimization groups toggleable via
/// `JSC_DISABLE_PASSES` (comma-separated).
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "documents canonical JSC_DISABLE_PASSES pass names"
    )
)]
pub const DISABLEABLE_PASSES: &[&str] = &[
    "loop_opt",
    "post_opt",
    "sroa",
    "fn_opt",
    "enum_repr",
    "soa_vec",
    "i64_pair",
    "bstr_opt",
    "hoist_consts",
    "abi_flat",
];

/// Parses a comma/whitespace-separated `JSC_DISABLE_PASSES` string into canonical pass names.
pub fn parse_disabled_passes(raw: &str) -> BTreeSet<String> {
    raw.split(|c: char| c == ',' || c.is_ascii_whitespace())
        .map(|tok| tok.trim().to_ascii_lowercase().replace('-', "_"))
        .filter(|tok| !tok.is_empty())
        .collect()
}

/// Returns `true` when `pass` is disabled via the `JSC_DISABLE_PASSES` environment variable.
pub(crate) fn pass_disabled(pass: &str) -> bool {
    static DISABLED: OnceLock<BTreeSet<String>> = OnceLock::new();
    let set = DISABLED.get_or_init(|| {
        std::env::var("JSC_DISABLE_PASSES")
            .map(|raw| parse_disabled_passes(&raw))
            .unwrap_or_default()
    });
    set.contains(pass)
}

use rcgjs_object::index_vec::IndexVec;
use rcgjs_object::item::{FlatZombie, JsName, ZombieKind};
use rcgjs_object::jir::decline::{Decline, LowerDecline, OpClass};
use rcgjs_object::jir::interns::Interns;
use rcgjs_object::jir::origin::{OriginId, OriginTable, SourceFact, SourceFactId};
use rcgjs_object::jir::repr::{CellId, Func, Op, OpKind, RBlockId, Root, ValueId};
use rcgjs_object::jir::summary::ItemSummary;
use rcgjs_object::jir::types::{TypeId, TypeTable};
use rcgjs_object::jsast::{self, Expr, Loc, Stmt};
use rcgjs_object::opts::Opts;

use super::plan::Plan;

/// The lowering result type: a JavaScript value or a `Decline`.
pub type Res<T> = Result<T, Decline>;

/// The one constructor of a lowering decline.
pub fn decline(op: OpClass, detail: impl Into<String>) -> Decline {
    Decline::Lower(LowerDecline::Other {
        op,
        detail: detail.into(),
    })
}

/// The name of the trailing caller `Location` parameter (`intrinsics.rs:65`).
pub const CALLER_LOCATION_PARAM: &str = "$loc";

/// Pending `RTerm::Return` payload for a callee returning
/// [`crate::plan::abi_flat::SentinelResultShape`].
pub(super) enum PendingSentinelReturn {
    Ok(Expr),
    Err(Option<Expr>),
    Virtual {
        val: Expr,
        err: Option<Expr>,
    },
    Canonical {
        value: Expr,
        shape: crate::plan::abi_flat::SentinelResultShape,
    },
}

/// Pending `RTerm::Return` payload for a callee returning
/// [`crate::plan::abi_flat::NicheProductResultShape`].
pub(super) enum PendingNicheProductReturn {
    None,
    Some {
        expr: Expr,
        shape: crate::plan::abi_flat::NicheProductResultShape,
    },
    Virtual {
        lanes: Vec<Expr>,
    },
    Canonical {
        value: Expr,
        shape: crate::plan::abi_flat::NicheProductResultShape,
    },
}

/// The return payload parked by the last returning block for the `Region::Return` that follows.
pub(super) enum PendingReturn {
    /// Standard (or tagged/recursive/slice flat-ABI) return expression.
    Value(Expr),
    /// Signed-`Int32` `(lo, hi)` pair for a `flat_abi` `i64_pair` return.
    I64Pair(Expr, Expr),
    /// Payload for a `flat_abi` `SentinelResult` return.
    Sentinel(PendingSentinelReturn),
    /// Payload for a `flat_abi` `NicheProduct` return.
    NicheProduct(PendingNicheProductReturn),
}

/// How a virtual [`crate::plan::abi_flat::NicheProductResultShape`] value is represented in [`JsCx`].
#[derive(Clone, Debug)]
pub(super) enum VirtualNicheProductRep {
    /// Materialized in `k` scalar local variables (`lane_vars[0] === $se` signals `none_variant`,
    /// and `lane_vars[0..k]` hold the payload lanes when `lane_vars[0] !== $se`).
    Slot { lane_vars: Vec<String> },
    /// Inline `Move`/`Copy` alias forwarding lazily to `source`.
    InlineAlias(ValueId),
    /// Inline `Aggregate` or `Const(ConstTree::Variant)` emitted directly at `Return` or a
    /// virtual `Phi` edge copy.
    InlineConstruct,
}

#[derive(Clone, Debug)]
pub(super) struct VirtualNicheProduct {
    pub shape: crate::plan::abi_flat::NicheProductResultShape,
    pub rep: VirtualNicheProductRep,
}

type NicheCandidateMap = BTreeMap<
    ValueId,
    (
        crate::plan::abi_flat::NicheProductResultShape,
        SentinelCandKind,
    ),
>;
type NicheCandidateSet = (
    Option<crate::plan::abi_flat::NicheProductResultShape>,
    NicheCandidateMap,
);

fn niche_variant_valid(
    shape: &crate::plan::abi_flat::NicheProductResultShape,
    variant: u32,
    field_count: usize,
) -> bool {
    variant == shape.none_variant
        || (variant == shape.some_variant && (shape.some_field as usize) < field_count)
}

/// How a virtual [`crate::plan::abi_flat::SentinelResultShape`] value is represented in [`JsCx`].
#[derive(Clone, Debug)]
pub(super) enum VirtualSentinelRep {
    /// Materialized in local variables `(val_var, err_var)` where `val_var === $se` signals
    /// `err_variant` and `err_var` holds the captured error payload (when non-ZST).
    Slot {
        val_var: String,
        err_var: Option<String>,
    },
    /// Inline `Move`/`Copy` alias forwarding lazily to `source`.
    InlineAlias(ValueId),
    /// Inline `Aggregate` or `Const(ConstTree::Variant)` emitted directly at `Return` or a
    /// virtual `Phi` edge copy.
    InlineConstruct,
}

#[derive(Clone, Debug)]
pub(super) struct VirtualSentinel {
    pub shape: crate::plan::abi_flat::SentinelResultShape,
    pub rep: VirtualSentinelRep,
}

type SentinelCandidateMap =
    BTreeMap<ValueId, (crate::plan::abi_flat::SentinelResultShape, SentinelCandKind)>;
type SentinelCandidateSet = (
    Option<crate::plan::abi_flat::SentinelResultShape>,
    SentinelCandidateMap,
);

#[derive(Clone, Copy, Eq, PartialEq)]
enum SentinelCandKind {
    Call,
    Phi,
    Construct,
    Alias(ValueId),
}

fn sentinel_variant_valid(
    shape: crate::plan::abi_flat::SentinelResultShape,
    variant: u32,
    field_count: usize,
) -> bool {
    (variant == shape.ok_variant
        && shape
            .ok_field
            .is_none_or(|(fi, _)| (fi as usize) < field_count))
        || (variant == shape.err_variant
            && shape
                .err_field
                .is_none_or(|(fi, _)| (fi as usize) < field_count))
}

/// Optional whole-program driver and analysis plans passed into [`JsCx::with_plans`].
///
/// Bundling these inputs into a single parameter struct eliminates the multi-call `.with_*()`
/// builder chain and ensures `heap` is already finalized before [`JsCx`] is constructed, so
/// `strict_i32_u32` and `nested_clone` are always computed against the final `HeapPlan`.
pub struct ProgramPlans<'a> {
    pub origins: Option<&'a OriginTable>,
    pub items: &'a host::ItemIndex,
    pub drop_glue: &'a host::DropGlueIndex,
    pub vtables: &'a unsize::VtableIndex,
    pub spills: &'a [JsName],
    pub abi: Option<&'a crate::plan::abi_flat::AbiPlan>,
    pub target_abi: Option<&'a crate::plan::abi_flat::FlatSig>,
    pub call_retargets: &'a crate::lower::CallRetargets,
    pub hoists_bigints: bool,
    pub byte_views: crate::analysis::byte_views::ByteViewPlan,
    pub heap: Option<&'a crate::analysis::heap::HeapPlan>,
    pub soa: Option<&'a crate::plan::soa_vec::SoaPlan>,
    pub nested_clone: crate::lower::NestedClone,
    pub ascii: Option<crate::analysis::ascii::FuncAsciiFacts<'a>>,
    pub fat_str: bool,
    pub track_alloc_origins: bool,
    pub track_panic_unwind: bool,
}

impl Default for ProgramPlans<'_> {
    fn default() -> Self {
        Self {
            origins: None,
            items: host::EMPTY_ITEMS,
            drop_glue: host::EMPTY_DROP_GLUE,
            vtables: &unsize::EMPTY_VTABLES,
            spills: &[],
            abi: None,
            target_abi: None,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            hoists_bigints: false,
            byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
            heap: None,
            soa: None,
            nested_clone: crate::lower::NestedClone::default(),
            ascii: None,
            fat_str: false,
            track_alloc_origins: false,
            track_panic_unwind: false,
        }
    }
}

/// Immutable inputs and precomputed per-function analyses for JavaScript lowering.
///
/// [`JsCx`] implements [`std::ops::Deref<Target = LowerEnv<'a>>`], so read-only fields and
/// queries work directly on `&JsCx` / `&mut JsCx` while mutating methods can borrow `&self.env`
/// and `&mut self.state` disjointly with zero interior mutability.
pub struct LowerEnv<'a> {
    pub func: &'a Func,
    pub plan: &'a Plan,
    pub table: &'a TypeTable,
    pub interns: &'a Interns,
    pub opts: &'a Opts,
    pub summary: &'a ItemSummary,
    pub origins: Option<&'a OriginTable>,
    /// Every item of the program by its [`ItemId`], which is how a host lowering names the body
    /// of a closure it is handed (`host.rs`). Empty unless the driver supplied one.
    pub items: &'a host::ItemIndex,
    /// The drop glue of every type the program drops anywhere, which is how a host marker names
    /// the one-shot drop of a closure or a future it is handed (`host.rs`).
    pub drop_glue: &'a host::DropGlueIndex,
    /// Every vtable item of the program by the `(concrete, trait)` pair it is the vtable of,
    /// which is what an unsizing coercion to `dyn` names (`unsize.rs`). Empty unless the driver
    /// supplied one.
    pub vtables: &'a unsize::VtableIndex,
    /// The name of each spill register the flat direct-call ABI allocated, register 1 first
    /// (`crate::plan::abi_flat::AbiPlan::spill_names`). Empty unless the driver supplied one, in
    /// which case `emit::spill_name` names a register the way the plan would have preferred to.
    pub spills: &'a [JsName],
    /// The selected whole-program call ABI, when phase C applies one.
    pub abi: Option<&'a crate::plan::abi_flat::AbiPlan>,
    /// This declaration's selected physical signature. Unlike `abi.call_signature(item)`, this
    /// is absent on the canonical source when only its private `$n` body is physical.
    pub target_abi: Option<&'a crate::plan::abi_flat::FlatSig>,
    /// Private native-version targets selected for direct calls in this body.
    pub call_retargets: &'a crate::lower::CallRetargets,
    /// Whether this lowering hoists BigInt constants (`crate::lower::LowerInput::bigints`), and
    /// so widens an integer literal at compile time ([`LowerEnv::to_bigint`]).
    hoists_bigints: bool,
    /// Whether whole-program analysis determined that wide (`size > 1`) storage may be observed
    /// through 1-byte pointers/slices (`MIRES-008` lazy-proxy path).
    pub byte_views: crate::analysis::byte_views::ByteViewPlan,
    /// Whole-program Tier A typed-heap and `_boxes` tracking plan (`analysis::heap`).
    pub heap: Option<&'a crate::analysis::heap::HeapPlan>,
    /// Whole-program Structure-of-Arrays (SoA) plan for non-escaping `Vec<FlatStruct, Global>`.
    pub soa: Option<&'a crate::plan::soa_vec::SoaPlan>,
    /// Whether this function carries nested native Vec/String fields needing carrier-safe clone.
    pub nested_clone: crate::lower::NestedClone,
    /// Whole-program ASCII provenance facts for this function (`js-str=bytes`).
    ascii: Option<crate::analysis::ascii::FuncAsciiFacts<'a>>,
    /// Whether whole-program `&str` provenance analysis promoted `&str` to `{ $b, $o, $l }` fat
    /// slices (`analysis::str_provenance`).
    pub fat_str: bool,
    /// Whether emitted cleanup landing pads bracket `Drop` execution with `__rt.unwind_enter` /
    /// `__rt.unwind_exit` (`mires-std` unwinding panic tracking).
    pub track_panic_unwind: bool,
    track_alloc_origins: bool,
    /// The defining op of every value an op defines: `(block, index)`, indexed O(1) by
    /// [`ValueId`].
    pub(super) defs: IndexVec<ValueId, Option<(u32, u32)>>,
    /// Overflow pairs that are never built, and how each is spelled
    /// (`rvalue::carried_overflow_pairs`).
    carried_pairs: BTreeMap<ValueId, rvalue::CarriedPair>,
    /// Unsigned 32-bit (`u32`/`usize`) SSA values whose uses all depend only on their low 32 bits
    /// (bitwise, shifts, 32-bit wrapping arithmetic, narrow casts), so they may stay in signed
    /// `Int32` without a trailing `>>> 0`.
    int32_only: BTreeSet<ValueId>,
    /// `u32` SSA values read from `heap.smi_u32_fields` whose consumers all accept strictly
    /// normalized signed `Int32` (`-2^31..=2^31-1`), computed at construction from `plans.heap`.
    strict_i32_u32: BTreeSet<ValueId>,
    /// `js-str=bytes`: the `as_bytes()` views this body holds as the string itself
    /// ([`LowerEnv::byte_view`]), precomputed when `bstr_enabled()` holds.
    byte_string_views: BTreeMap<ValueId, ByteView>,
    /// Boxed scalar cells whose borrows only feed read-only `Deref` or `HostPayload::Map` key
    /// reads (`has`/`get`/`getmut`/`set`/`del`) when optimized (`opts.is_optimized()`), allowing
    /// the `[k]` box array to be elided completely.
    unboxed_map_keys: (BTreeSet<CellId>, BTreeMap<ValueId, CellId>),
}

/// Mutable per-function emission state accumulated while lowering a body.
#[derive(Default)]
pub(super) struct EmitState {
    /// Scalarized local SoA element references (`&T` / `&mut T`): maps SSA value to `(buf, off)`.
    pub(super) soa_refs: BTreeMap<ValueId, (Expr, Expr)>,
    /// Scalarized local SoA nested sub-aggregate references (`&Sub` / `&mut Sub`): maps SSA value
    /// to `(buf, off, elem_ty, sub_path)`.
    pub(super) soa_sub_refs: BTreeMap<ValueId, (Expr, Expr, TypeId, Vec<u32>)>,
    /// Scalarized local SoA `bool` field references (`&bool` / `&mut bool`): `(buf, col, off)`.
    pub(super) soa_bool_refs: BTreeMap<ValueId, (Expr, String, Expr)>,
    /// The inline expression of every value the plan inlined, once its op has been lowered.
    pub(super) exprs: BTreeMap<ValueId, Expr>,
    /// Normalized signed-`Int32` `(lo, hi)` pair expressions for 64-bit integer (`i64`/`u64`)
    /// parameters, inlined values, and cached temporaries.
    pub(super) pair_exprs: BTreeMap<ValueId, (Expr, Expr)>,
    /// Carried 64-bit `*WithOverflow` results `(lo, hi, overflow_flag)` keyed by the pair value.
    pub(super) carried_i64_overflow: BTreeMap<ValueId, (Expr, Expr, Expr)>,
    /// Exact JavaScript formal parameter names in the emitted `function` signature (excluding
    /// expanded logical parameter names whose formal lanes are `<name>$lo`/`$buf`/etc.).
    pub(super) formal_param_names: HashSet<String>,
    /// Tagged direct-call results kept as virtual `tag, payload...` products.
    ///
    /// Their expressions are canonical object *descriptions*, but are never assigned as objects:
    /// field/discriminant reads and prepared-call projections fold their members back to the
    /// captured scalar locals. Move/Copy aliases share the same description because tagged ABI
    /// admission has already proved every use field-only or a whole-value direct-call forward.
    pub(super) tagged_exprs: BTreeMap<ValueId, Expr>,
    /// Allocation-bearing expressions paired with the JIR value that produced them. The final
    /// JavaScript allocation walker uses these only for provenance; they never affect emission.
    pub(super) allocation_origins: Vec<(ValueId, Expr)>,
    /// The hoisted `$tN` temporaries this body has asked for, in allocation order.
    pub(super) temps: Vec<String>,
    /// The zombies this body carries.
    pub(super) zombies: Vec<FlatZombie>,
    /// Pure immutable promoted constant references hoisted to module-level `const` bindings.
    pub(super) hoisted_consts: BTreeMap<JsName, Expr>,
    /// The origin lowering is currently at, for zombies and source map markers.
    pub(super) origin: Option<OriginId>,
    /// The payload the last returning block parked for the `Region::Return` that follows it.
    pub(super) pending_return: Option<PendingReturn>,
    /// Virtual `SentinelResult` values kept unboxed across calls, phis, and returns (populated
    /// lazily on first query so temp allocation order matches emission order).
    pub(super) virtual_sentinels: Option<BTreeMap<ValueId, VirtualSentinel>>,
    /// Error-payload companion temps for `CopyOperand::Temp` edge-copy cycles on virtual sentinels.
    pub(super) copy_temp_errs: BTreeMap<u32, String>,
    /// Virtual `NicheProduct` values kept unboxed across calls, phis, and returns.
    pub(super) virtual_niche_products: Option<BTreeMap<ValueId, VirtualNicheProduct>>,
    /// Non-inline `Field(v, some_variant, some_field)` unwraps of `virtual_niche_products` whose
    /// uses are all unboxed (field/discriminant/slice/flat-arg) and therefore stay in snapshot
    /// scalar locals via `bind_tagged_expr` without allocating the payload object.
    pub(super) virtual_niche_payloads: Option<BTreeSet<ValueId>>,
    /// Companion lane temps (`(temp_index, lane_idx >= 1)`) for `CopyOperand::Temp` edge-copy
    /// cycles on virtual niche products.
    pub(super) copy_temp_niche_lanes: BTreeMap<(u32, usize), String>,
    /// Single-use `Cast(&T -> *const T)` values feeding a constant-1 `copy`/`copy_nonoverlapping`
    /// under Tier A without raw allocs; lowered without `__rt.box` (populated lazily on first use).
    pub(super) direct_ref_copy_casts: Option<BTreeSet<ValueId>>,
    /// Single-use `Cast(&mut T -> *mut T)` / `RawView` values feeding only a direct bare-aggregate
    /// `typed_swap_nonoverlapping` intrinsic; lowered without `__rt.box` (populated lazily).
    pub(super) direct_swap_bare_args: Option<BTreeSet<ValueId>>,
}

impl EmitState {
    /// Allocates a hoisted `$tN` temporary name declared in the function prelude.
    pub(super) fn alloc_temp(&mut self, globals: &BTreeSet<String>) -> String {
        let base = format!("$t{}", self.temps.len());
        let mut name = base.clone();
        let mut suffix = 0;
        while globals.contains(&name) {
            suffix += 1;
            name = format!("{base}${suffix}");
        }
        self.temps.push(name.clone());
        name
    }
}

/// The state of one function's lowering.
pub struct JsCx<'a> {
    /// Immutable lowering environment and precomputed read-only analyses.
    pub env: LowerEnv<'a>,
    /// Mutable per-function emission state (plain Rust fields, statically borrow-checked).
    pub(super) state: EmitState,
}

impl<'a> std::ops::Deref for JsCx<'a> {
    type Target = LowerEnv<'a>;

    fn deref(&self) -> &Self::Target {
        &self.env
    }
}

fn compute_byte_string_views(
    func: &Func,
    plan: &Plan,
    table: &TypeTable,
    interns: &Interns,
    target_abi: Option<&crate::plan::abi_flat::FlatSig>,
    abi: Option<&crate::plan::abi_flat::AbiPlan>,
) -> BTreeMap<ValueId, ByteView> {
    let param_roots = target_abi.map_or_else(Vec::new, |sig| sig.byte_str_jir_positions());
    byte_view_analysis::analyze_with(
        func,
        Some(plan),
        table,
        interns,
        &param_roots,
        false,
        &|op, arg_idx| {
            let OpKind::Call {
                callee: rcgjs_object::jir::semantic::Callee::Direct { item, .. },
                host: None,
                ..
            } = &op.kind
            else {
                return None;
            };
            let sig = abi?.call_signature(*item)?;
            sig.byte_str_jir_positions()
                .into_iter()
                .find_map(|(pos, mode)| (pos == arg_idx).then_some(mode))
        },
    )
}

fn compute_unboxed_map_keys(
    func: &Func,
    plan: &Plan,
    table: &TypeTable,
    interns: &Interns,
    opts: &Opts,
) -> (BTreeSet<CellId>, BTreeMap<ValueId, CellId>) {
    use rcgjs_object::jir::repr::{Carrier, Proj, Root};
    use rcgjs_object::jir::semantic::{Callee, DropGlue, HostPayload};
    let mut cells_out = BTreeSet::new();
    let mut views_out = BTreeMap::new();
    if !opts.is_optimized() || func.cells.is_empty() {
        return (cells_out, views_out);
    }
    let mut store_counts = vec![0usize; func.cells.len()];
    let mut bad_cells = BTreeSet::new();
    let mut cell_views: BTreeMap<CellId, Vec<ValueId>> = BTreeMap::new();
    let mut term_uses: BTreeSet<ValueId> = BTreeSet::new();
    let mut value_uses: BTreeMap<ValueId, Vec<(RBlockId, usize)>> = BTreeMap::new();

    for (bi, block) in func.blocks.iter_enumerated() {
        for v in block.term.uses() {
            term_uses.insert(v);
        }
        for (oi, op) in block.all_ops().enumerate() {
            for v in op.kind.uses() {
                let list = value_uses.entry(v).or_default();
                if list.last().copied() != Some((bi, oi)) {
                    list.push((bi, oi));
                }
            }
            match &op.kind {
                OpKind::CellStore { cell, .. } => {
                    if let Some(slot) = store_counts.get_mut(cell.0 as usize) {
                        *slot += 1;
                    }
                }
                OpKind::RawView {
                    root: Root::Cell(c),
                    ..
                } => {
                    bad_cells.insert(*c);
                }
                OpKind::Drop {
                    root: Root::Cell(c),
                    glue,
                    ..
                } if !matches!(glue, DropGlue::None) => {
                    bad_cells.insert(*c);
                }
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    path,
                    mutable,
                } => {
                    let Some(res) = op.result else {
                        bad_cells.insert(*c);
                        continue;
                    };
                    let res_def = func.values[res];
                    if !path.is_empty()
                        || *mutable
                        || res_def.carrier != Carrier::Baseline
                        || !value::is_slot(table, res_def.ty)
                        || plan.physical_slots.contains(&res)
                    {
                        bad_cells.insert(*c);
                    } else {
                        cell_views.entry(*c).or_default().push(res);
                    }
                }
                _ => {}
            }
        }
    }

    let map_key_idx = |op: &Op| -> Option<usize> {
        let OpKind::Call { callee, host, .. } = &op.kind else {
            return None;
        };
        let marker = match host {
            Some(HostPayload::Map { marker }) => interns.str(*marker),
            None => match callee {
                Callee::Direct { link_name, .. } => interns
                    .str(*link_name)
                    .and_then(|s| s.strip_prefix("rcgjs.map.")),
                _ => None,
            },
            _ => None,
        }?;
        match marker {
            "has" | "set" | "get" | "getmut" | "try_get" | "try_getmut" | "del" => Some(1),
            _ => None,
        }
    };

    for (ci, cell_def) in func.cells.iter().enumerate() {
        let cell = CellId(ci as u32);
        if !cell_def.boxed
            || bad_cells.contains(&cell)
            || table.is_indirect(cell_def.ty)
            || table.needs_clone(cell_def.ty)
        {
            continue;
        }
        if plan.param_cells.contains_key(&cell) && store_counts[ci] > 1 {
            continue;
        }
        let Some(roots) = cell_views.get(&cell) else {
            continue;
        };
        let mut aliases = BTreeSet::new();
        let mut queue = Vec::new();
        for &r in roots {
            if aliases.insert(r) {
                queue.push(r);
            }
        }
        let mut saw_map_key = false;
        let mut ok = true;
        while let Some(ptr) = queue.pop() {
            if term_uses.contains(&ptr) || plan.physical_slots.contains(&ptr) {
                ok = false;
                break;
            }
            let Some(uses) = value_uses.get(&ptr) else {
                continue;
            };
            for &(bi, oi) in uses {
                let Some(use_op) = func.blocks[bi].op(oi) else {
                    ok = false;
                    break;
                };
                match &use_op.kind {
                    OpKind::Copy(src) | OpKind::Move(src) if *src == ptr => {
                        if let Some(res) = use_op.result {
                            let res_def = func.values[res];
                            if res_def.carrier != Carrier::Baseline
                                || !value::is_slot(table, res_def.ty)
                            {
                                ok = false;
                                break;
                            }
                            if aliases.insert(res) {
                                queue.push(res);
                            }
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(src),
                        path,
                        mutable: false,
                    } if *src == ptr && path.as_slice() == [Proj::Deref] => {
                        if let Some(res) = use_op.result {
                            let res_def = func.values[res];
                            if res_def.carrier != Carrier::Baseline
                                || !value::is_slot(table, res_def.ty)
                            {
                                ok = false;
                                break;
                            }
                            if aliases.insert(res) {
                                queue.push(res);
                            }
                        }
                    }
                    OpKind::Deref(p) if *p == ptr => {}
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    OpKind::Call { args, .. } => {
                        let Some(ki) = map_key_idx(use_op) else {
                            ok = false;
                            break;
                        };
                        let only_at_key =
                            args.iter().enumerate().all(|(i, a)| *a != ptr || i == ki);
                        if !only_at_key {
                            ok = false;
                            break;
                        }
                        saw_map_key = true;
                    }
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok {
                break;
            }
        }
        if ok && saw_map_key {
            cells_out.insert(cell);
            for v in aliases {
                views_out.insert(v, cell);
            }
        }
    }
    (cells_out, views_out)
}

impl<'a> LowerEnv<'a> {
    /// Whether this lowering holds a `str` as a byte string (`js-str=bytes`).
    /// Forced `false` when selective `&str` provenance promotes `&str` to `{ $b, $o, $l }`.
    pub(super) fn bstr_enabled(&self) -> bool {
        !self.fat_str && crate::lower::bstr::enabled_for(self.opts)
    }

    /// Whether a pointer to `str` (`ty`) is held as a `{ $b, $o, $l }` UTF-8 fat slice: always
    /// true for `&mut str` / `*const str` / `*mut str` / `NonNull<str>` / `Unique<str>` /
    /// `Box<str>`, and also true for shared `&str` when `self.fat_str` is active.
    pub(super) fn is_fat_str_ptr(&self, ty: TypeId) -> bool {
        value::is_mut_str_ptr(self.table, ty)
            || (self.fat_str && value::is_const_str_ptr(self.table, ty))
    }

    /// Host-boundary conversion mode for `&str` values crossing between Rust and JavaScript, or
    /// `None` when `&str` is already a plain UTF-16 JavaScript string.
    pub(super) fn str_host_mode(&self) -> Option<crate::lower::bstr::StrHostMode> {
        if self.fat_str {
            Some(crate::lower::bstr::StrHostMode::FatSlice)
        } else if self.bstr_enabled() {
            Some(crate::lower::bstr::StrHostMode::Bytes)
        } else {
            None
        }
    }

    pub fn is_smi_u32_field(&self, struct_ty: TypeId, field: u32) -> bool {
        let fields = &self.heap().smi_u32_fields;
        !fields.is_empty() && fields.contains(&(self.table.peeled(struct_ty), field))
    }

    pub fn is_smi_u32_ptr(&self, ptr: ValueId) -> bool {
        let fields = &self.heap().smi_u32_fields;
        if fields.is_empty() {
            return false;
        }
        let Some(def) = self.def_of(ptr) else {
            return false;
        };
        let (OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. }) =
            &def.kind
        else {
            return false;
        };
        crate::analysis::heap::view_final_struct_field(self.func, self.table, root, path)
            .is_some_and(|pair| fields.contains(&pair))
    }

    pub fn is_strict_i32_u32(&self, v: ValueId) -> bool {
        self.strict_i32_u32.contains(&v)
    }

    pub fn const_u32_bits(&self, v: ValueId) -> Option<u128> {
        let ty = self.ty_of(v).ok()?;
        if self.table.int_repr(ty) != rcgjs_object::jir::types::IntRepr::Number
            || self.table.int_info(ty) != Some((false, 32))
        {
            return None;
        }
        match &self.def_of(v)?.kind {
            OpKind::Const(rcgjs_object::jir::semantic::ConstTree::Scalar { bits, .. }) => {
                Some(*bits)
            }
            _ => None,
        }
    }

    /// Returns the unboxed scalar cell backing `value` when `value` is a read-only `Map` key view.
    pub fn unboxed_map_key_cell(&self, value: ValueId) -> Option<CellId> {
        self.unboxed_map_keys.1.get(&value).copied()
    }

    /// Whether `cell` had its `[v]` box array elided because its borrows only feed read-only
    /// `Deref` or `HostPayload::Map` key reads.
    pub(super) fn is_unboxed_map_key_cell(&self, cell: CellId) -> bool {
        self.unboxed_map_keys.0.contains(&cell)
    }

    /// Whether `value` is a 32-bit unsigned SSA value whose consumers all accept signed `Int32`.
    pub(super) fn is_int32_only(&self, value: ValueId) -> bool {
        self.int32_only.contains(&value)
    }

    /// Whether byte-slice references need the `__rt.byte_slice_ref` runtime barrier.
    ///
    /// Under Tier A (`typed_heap_enabled`) with no non-RC raw heap allocations and no wide-to-byte
    /// aliasing (`!raw_byte_derefs`), `_bv` is `null` and no fresh 1-byte raw `_blocks` entry can
    /// ever be retyped, making `byte_slice_ref(p)` an identity no-op.
    pub(super) fn needs_byte_slice_ref(&self) -> bool {
        let heap = self.heap();
        !(heap.typed_heap_enabled
            && !heap.non_rc_raw_alloc_reachable
            && !self.byte_views.raw_byte_derefs)
    }

    /// Whether every value in this function uses the baseline carrier (no `NativeVec`,
    /// `SliceView`, `HostString`, `StringBuilder`, or `NativeMap` carriers).
    pub(super) fn all_baseline_carriers(&self) -> bool {
        self.func
            .values
            .iter()
            .all(|v| v.carrier == rcgjs_object::jir::repr::Carrier::Baseline)
    }

    /// Returns the active whole-program [`crate::analysis::heap::HeapPlan`] (conservative default
    /// when `None`).
    pub fn heap(&self) -> &'a crate::analysis::heap::HeapPlan {
        self.heap
            .unwrap_or(&crate::analysis::heap::DEFAULT_HEAP_PLAN)
    }

    /// Whether this lowering hoists BigInt constants.
    pub fn hoists_bigints(&self) -> bool {
        self.hoists_bigints
    }

    /// Whole-program ASCII facts for this item, when available.
    pub fn ascii(&self) -> Option<crate::analysis::ascii::FuncAsciiFacts<'a>> {
        self.ascii
    }

    /// Whether `value` is statically proven to hold only ASCII bytes (`b < 0x80`).
    pub fn is_known_ascii(&self, value: ValueId) -> bool {
        self.ascii.is_some_and(|ascii| ascii.is_known_ascii(value))
    }

    /// `BigInt(value)`, the widening of a number to a BigInt (`jsast::to_bigint`). When this
    /// lowering hoists BigInt constants and `value` is an integer literal, the widening is done
    /// here instead: the result is the BigInt literal, which the hoist then names like any other
    /// constant. Without the hoist the call is kept, so `js-ecma-target=latest` and the cost trials
    /// print what they always printed.
    pub fn to_bigint(&self, value: Expr) -> Expr {
        match crate::lower::bigint::integer_literal(&value) {
            Some(integer) if self.hoists_bigints => jsast::bigint(integer),
            _ => jsast::to_bigint(value),
        }
    }

    /// Whether `ty` is a 64-bit integer lowered to signed-`Int32` `(lo, hi)` lanes.
    pub(super) fn is_i64_ty(&self, ty: TypeId) -> bool {
        i64_pair::is_i64(self.table, ty)
    }

    /// Whether `v`'s type is a 64-bit integer lowered to signed-`Int32` `(lo, hi)` lanes.
    pub(super) fn is_i64_value(&self, v: ValueId) -> bool {
        self.func.ty(v).is_some_and(|ty| self.is_i64_ty(ty))
    }

    /// Returns the low 32-bit signed-`Int32` value when `v` is defined by a constant scalar integer.
    pub(super) fn const_scalar_i32(&self, v: ValueId) -> Option<i32> {
        let mut cur = v;
        for _ in 0..8 {
            let def = self.def_of(cur)?;
            match &def.kind {
                OpKind::Const(rcgjs_object::jir::semantic::ConstTree::Scalar { bits, .. }) => {
                    return Some((*bits as u32) as i32);
                }
                OpKind::Copy(src) | OpKind::Move(src) => cur = *src,
                _ => return None,
            }
        }
        None
    }

    /// The `(block, op_index)` coordinates of the op defining `v`, if an op defines it.
    pub(super) fn def_loc(&self, v: ValueId) -> Option<(u32, u32)> {
        self.defs.get(v).copied().flatten()
    }

    /// The op defining `v`, if an op (rather than a block parameter) does.
    pub fn def_of(&self, v: ValueId) -> Option<&'a Op> {
        let (block, index) = self.def_loc(v)?;
        self.func.blocks.get(RBlockId(block))?.op(index as usize)
    }

    /// The type of an SSA value.
    pub fn ty_of(&self, v: ValueId) -> Res<TypeId> {
        self.func.ty(v).ok_or_else(|| {
            decline(
                OpClass::Operand,
                format!("value {} is not in the function", v.0),
            )
        })
    }

    /// Whether the plan inlined `v` (its op becomes an expression consumed at its use site).
    pub fn is_inline(&self, v: ValueId) -> bool {
        self.plan.inline.contains(&v)
    }

    /// `js-str=bytes`: whether `v` is a closed byte-string view over `&str` / `&String`.
    pub fn byte_view(&self, v: ValueId) -> Option<ByteView> {
        self.byte_string_views.get(&v).copied()
    }

    /// The `let` name of a value the plan named.
    pub fn name_of(&self, v: ValueId) -> Option<&'a str> {
        self.plan.names.get(&v).map(String::as_str)
    }

    /// The type of a cell.
    pub fn cell_ty(&self, cell: CellId) -> Res<TypeId> {
        self.func.cells.get(cell).map(|def| def.ty).ok_or_else(|| {
            decline(
                OpClass::Place,
                format!("cell {} is not in the function", cell.0),
            )
        })
    }

    /// Whether a cell is a `[v]` box.
    pub fn cell_boxed(&self, cell: CellId) -> bool {
        if self.unboxed_map_keys.0.contains(&cell) {
            return false;
        }
        self.func.cells.get(cell).is_some_and(|def| def.boxed)
    }

    /// The `let` name of a cell.
    pub fn cell_name(&self, cell: CellId) -> Res<&'a str> {
        self.plan
            .cell_names
            .get(&cell)
            .map(String::as_str)
            .ok_or_else(|| {
                decline(
                    OpClass::Place,
                    format!("cell {} has no name in the plan", cell.0),
                )
            })
    }

    /// How a cell is read and written: `x`, or `x[0]` when it is boxed (`place.rs::local_expr`).
    pub fn cell_expr(&self, cell: CellId) -> Res<Expr> {
        let name = jsast::id(self.cell_name(cell)?);
        Ok(if self.cell_boxed(cell) {
            jsast::index(name, jsast::num(0))
        } else {
            name
        })
    }

    /// The private module-scope sentinel expression (`$sn`) for [`EnumRepr::SentinelNiche`].
    #[allow(
        dead_code,
        reason = "sentinel helper exposed for SentinelNiche lowering tests"
    )]
    pub fn sentinel_none_expr(&self) -> Option<Expr> {
        value::sentinel_none_expr(self.table)
    }

    /// The private module-scope sentinel expression (`$se`) for `SentinelResult` flat returns.
    pub fn sentinel_err_expr(&self) -> Option<Expr> {
        self.abi
            .and_then(|abi| abi.sentinel_err_name())
            .map(|name| jsast::id(name.as_str()))
    }

    /// Returns the `SentinelResultShape` if `op` is a direct call to a `SentinelResult` callee.
    pub(super) fn sentinel_call_shape(
        &self,
        op: &Op,
    ) -> Option<crate::plan::abi_flat::SentinelResultShape> {
        let OpKind::Call {
            callee: rcgjs_object::jir::semantic::Callee::Direct { item, .. },
            host: None,
            ..
        } = &op.kind
        else {
            return None;
        };
        self.abi?.call_signature(*item)?.result.as_ref()?.sentinel()
    }

    /// Returns the `NicheProductResultShape` if `op` is a direct call to a `NicheProduct` callee.
    pub(super) fn niche_product_call_shape(
        &self,
        op: &Op,
    ) -> Option<crate::plan::abi_flat::NicheProductResultShape> {
        let OpKind::Call {
            callee: rcgjs_object::jir::semantic::Callee::Direct { item, .. },
            host: None,
            ..
        } = &op.kind
        else {
            return None;
        };
        self.abi?
            .call_signature(*item)?
            .result
            .as_ref()?
            .niche_product()
            .cloned()
    }

    /// Whether a Phase-C `Recursive` or `Slice` direct-call result `value` is consumed without
    /// escaping in this function (so it may stay virtual via `Lowered::Virtual` instead of
    /// materializing once via `Lowered::Value`).
    pub(super) fn is_flat_result_unboxed_at_site(&self, value: ValueId, is_slice: bool) -> bool {
        use rcgjs_object::jir::repr::{Proj, RTerm};
        use rcgjs_object::jir::semantic::{Callee, CastKind, DropGlue, UnaryOp};

        let Some(def) = self.func.values.get(value) else {
            return false;
        };
        let root_ty = def.ty;
        let mut aliases = BTreeSet::from([value]);
        loop {
            let before = aliases.len();
            for block in &self.func.blocks {
                for op in block.all_ops() {
                    let propagates = matches!(
                        &op.kind,
                        OpKind::Move(src) | OpKind::Copy(src) if aliases.contains(src)
                    );
                    if propagates {
                        let Some(res) = op.result else {
                            return false;
                        };
                        aliases.insert(res);
                    }
                }
            }
            if aliases.len() == before {
                break;
            }
        }
        let target_matches_return = self
            .target_abi
            .and_then(|sig| sig.result.as_ref())
            .is_some_and(|res| {
                res.ty == root_ty
                    && ((is_slice && res.is_slice()) || (!is_slice && res.recursive().is_some()))
            });
        for block in &self.func.blocks {
            for op in block.all_ops() {
                if !op.kind.uses().into_iter().any(|u| aliases.contains(&u)) {
                    continue;
                }
                let ok = match &op.kind {
                    OpKind::Move(src) | OpKind::Copy(src) if aliases.contains(src) => true,
                    OpKind::Drop {
                        root: Root::Value(r),
                        path,
                        glue: DropGlue::None,
                    } if aliases.contains(r) && path.is_empty() => true,
                    OpKind::Field {
                        base,
                        variant: None,
                        ..
                    } if !is_slice && aliases.contains(base) => true,
                    OpKind::Unary {
                        op: UnaryOp::PtrMetadata,
                        v,
                        ..
                    } if is_slice && aliases.contains(v) => true,
                    OpKind::BorrowView {
                        root: Root::Value(root),
                        path,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(root),
                        path,
                        ..
                    } if is_slice
                        && aliases.contains(root)
                        && crate::analysis::param_use::slice_path(path)
                        && !path.iter().any(|p| matches!(p, Proj::Subslice { .. }))
                        && path.len() > 1 =>
                    {
                        true
                    }
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Subtype,
                        v,
                        to,
                        ..
                    } if is_slice
                        && aliases.contains(v)
                        && crate::analysis::param_use::is_sized_ptr_ty(self.table, *to) =>
                    {
                        true
                    }
                    OpKind::Call {
                        callee: Callee::Direct { item, .. },
                        args,
                        host: None,
                        ..
                    } => {
                        let Some(sig) = self.abi.and_then(|abi| abi.call_signature(*item)) else {
                            return false;
                        };
                        let positions: Vec<(usize, &crate::plan::abi_flat::FlatParam)> =
                            sig.jir_param_positions().collect();
                        let mut forwarded = false;
                        for (pos, arg) in args.iter().enumerate() {
                            if !aliases.contains(arg) {
                                continue;
                            }
                            let Some((_, param)) = positions.iter().find(|(p, _)| *p == pos) else {
                                return false;
                            };
                            let matches = if is_slice {
                                param.is_slice()
                            } else {
                                param.recursive().is_some()
                            };
                            if !matches {
                                return false;
                            }
                            forwarded = true;
                        }
                        forwarded
                    }
                    _ => false,
                };
                if !ok {
                    return false;
                }
            }
            match &block.term {
                RTerm::Return(Some(v)) if aliases.contains(v) => {
                    if !target_matches_return {
                        return false;
                    }
                }
                _ => {
                    if block.term.uses().into_iter().any(|u| aliases.contains(&u)) {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// The source fact of an origin, when it has one.
    pub fn fact_of(&self, origin: OriginId) -> Option<&'a SourceFact> {
        let origin = self.origins?.origin(origin)?;
        self.interns.source_fact(origin.source?)
    }

    /// The `Loc` of an origin, spelled as `names.rs::location_of` does; `None` without a fact or
    /// with source maps off.
    pub fn loc_of(&self, origin: OriginId) -> Option<Loc> {
        let origin = self.origins?.origin(origin)?;
        self.loc_of_fact(origin.source?)
    }

    /// The `Loc` of an explicit source fact carried by a semantic payload.
    pub fn loc_of_fact(&self, source: SourceFactId) -> Option<Loc> {
        if !self.opts.source_map {
            return None;
        }
        let fact = self.interns.source_fact(source)?;
        let file = self.interns.str(fact.file)?;
        if file.is_empty() {
            return None;
        }
        Some(Loc {
            file: file.to_owned(),
            line: fact.line,
            col: fact.col,
        })
    }

    fn collect_sentinel_candidates(&self) -> Option<SentinelCandidateSet> {
        use crate::plan::abi_flat::SentinelResultShape;
        use rcgjs_object::jir::repr::{Carrier, RBlockId};
        use rcgjs_object::jir::semantic::ConstTree;

        let target_sentinel = self
            .target_abi
            .and_then(|sig| sig.result.as_ref())
            .and_then(|result| result.sentinel());
        let mut call_shapes: BTreeMap<ValueId, SentinelResultShape> = BTreeMap::new();
        let mut relevant_shapes: BTreeMap<TypeId, SentinelResultShape> = BTreeMap::new();
        if let Some(shape) = target_sentinel {
            relevant_shapes.insert(shape.ty, shape);
        }
        for block in &self.func.blocks {
            for op in block.all_ops() {
                if let Some(shape) = self.sentinel_call_shape(op) {
                    relevant_shapes.insert(shape.ty, shape);
                    if let Some(res) = op.result {
                        call_shapes.insert(res, shape);
                    }
                }
            }
        }
        if relevant_shapes.is_empty() {
            return None;
        }

        let mut cands: BTreeMap<ValueId, (SentinelResultShape, SentinelCandKind)> = BTreeMap::new();
        let has_slot_or_inline = |v: ValueId| self.is_inline(v) || self.name_of(v).is_some();

        for (&res, &shape) in &call_shapes {
            let Some(def) = self.func.values.get(res) else {
                continue;
            };
            if def.ty == shape.ty
                && def.carrier == Carrier::Baseline
                && has_slot_or_inline(res)
                && self.byte_view(res).is_none()
            {
                cands.insert(res, (shape, SentinelCandKind::Call));
            }
        }
        for block in &self.func.blocks {
            if block.id == RBlockId(0) {
                continue;
            }
            for &param in &block.params {
                let Some(def) = self.func.values.get(param) else {
                    continue;
                };
                let Some(&shape) = relevant_shapes.get(&def.ty) else {
                    continue;
                };
                if def.carrier == Carrier::Baseline
                    && !self.plan.physical_slices.contains(&param)
                    && !self.plan.physical_slots.contains(&param)
                    && self.byte_view(param).is_none()
                    && self.name_of(param).is_some()
                {
                    cands.insert(param, (shape, SentinelCandKind::Phi));
                }
            }
        }
        for block in &self.func.blocks {
            for op in block.all_ops() {
                let Some(res) = op.result else { continue };
                if cands.contains_key(&res)
                    || !has_slot_or_inline(res)
                    || self.byte_view(res).is_some()
                {
                    continue;
                }
                let Some(def) = self.func.values.get(res) else {
                    continue;
                };
                if def.carrier != Carrier::Baseline {
                    continue;
                }
                let Some(&shape) = relevant_shapes.get(&def.ty) else {
                    continue;
                };
                match &op.kind {
                    OpKind::Aggregate {
                        ty,
                        variant,
                        active_field: None,
                        fields,
                    } if *ty == shape.ty
                        && sentinel_variant_valid(shape, *variant, fields.len())
                        && fields.iter().all(|&f| self.byte_view(f).is_none()) =>
                    {
                        cands.insert(res, (shape, SentinelCandKind::Construct));
                    }
                    OpKind::Const(ConstTree::Variant { variant, fields })
                        if sentinel_variant_valid(shape, *variant, fields.len()) =>
                    {
                        cands.insert(res, (shape, SentinelCandKind::Construct));
                    }
                    OpKind::Move(src) => {
                        cands.insert(res, (shape, SentinelCandKind::Alias(*src)));
                    }
                    OpKind::Copy(src) => {
                        let payload_needs_clone = shape
                            .ok_field
                            .is_some_and(|(_, t)| self.table.needs_clone(t))
                            || shape
                                .err_field
                                .is_some_and(|(_, t)| self.table.needs_clone(t));
                        if !payload_needs_clone {
                            cands.insert(res, (shape, SentinelCandKind::Alias(*src)));
                        }
                    }
                    _ => {}
                }
            }
        }

        Some((target_sentinel, cands))
    }

    fn resolves_to_inline_sentinel_construct(
        &self,
        mut v: ValueId,
        cands: &BTreeMap<ValueId, (crate::plan::abi_flat::SentinelResultShape, SentinelCandKind)>,
    ) -> bool {
        for _ in 0..32 {
            match cands.get(&v) {
                Some((_, SentinelCandKind::Construct)) => return self.is_inline(v),
                Some((_, SentinelCandKind::Alias(src))) if self.is_inline(v) => v = *src,
                _ => return false,
            }
        }
        true
    }

    fn sentinel_op_use_allowed(
        &self,
        op: &Op,
        u: ValueId,
        shape: crate::plan::abi_flat::SentinelResultShape,
        kind: SentinelCandKind,
        cands: &BTreeMap<ValueId, (crate::plan::abi_flat::SentinelResultShape, SentinelCandKind)>,
        construct_used: &mut BTreeSet<ValueId>,
    ) -> bool {
        use rcgjs_object::jir::semantic::DropGlue;

        match &op.kind {
            OpKind::Discriminant(base) if *base == u => {
                !self.resolves_to_inline_sentinel_construct(u, cands)
            }
            OpKind::Field {
                base,
                variant,
                field,
            } if *base == u => {
                if self.resolves_to_inline_sentinel_construct(u, cands)
                    || op.result.is_some_and(|r| self.byte_view(r).is_some())
                {
                    return false;
                }
                let vi = variant.unwrap_or(0);
                let res_zst = op
                    .result
                    .and_then(|r| self.func.ty(r))
                    .is_some_and(|t| self.table.is_zst(t));
                (vi == shape.ok_variant
                    && (shape.ok_field.is_some_and(|(f, _)| f == *field) || res_zst))
                    || (vi == shape.err_variant
                        && (shape.err_field.is_some_and(|(f, _)| f == *field) || res_zst))
            }
            OpKind::Move(src) | OpKind::Copy(src) if *src == u => {
                let ok = op
                    .result
                    .is_some_and(|r| cands.get(&r).is_some_and(|(rs, _)| *rs == shape));
                if ok && kind == SentinelCandKind::Construct {
                    construct_used.insert(u);
                }
                ok
            }
            OpKind::Drop {
                root: Root::Value(r),
                path,
                glue: DropGlue::None,
            } if *r == u && path.is_empty() => true,
            _ => false,
        }
    }

    fn propagate_sentinel_aliases(
        &self,
        target_sentinel: Option<crate::plan::abi_flat::SentinelResultShape>,
        cands: &mut BTreeMap<
            ValueId,
            (crate::plan::abi_flat::SentinelResultShape, SentinelCandKind),
        >,
    ) {
        use rcgjs_object::jir::repr::{RBlockId, RTerm};

        let block_index: BTreeMap<RBlockId, RBlockId> = self
            .func
            .blocks
            .iter_enumerated()
            .map(|(i, b)| (b.id, i))
            .collect();
        let mut incoming: BTreeMap<RBlockId, Vec<&[ValueId]>> = BTreeMap::new();
        for block in &self.func.blocks {
            for (target, args) in block.term.edges() {
                incoming.entry(target).or_default().push(args);
            }
        }

        loop {
            let mut remove: BTreeSet<ValueId> = BTreeSet::new();

            // 1. Prune Phis whose incoming edges do not all supply matching candidates.
            for block in &self.func.blocks {
                if block.id == RBlockId(0) {
                    continue;
                }
                let edges = incoming.get(&block.id);
                for (pos, &param) in block.params.iter().enumerate() {
                    let Some(&(shape, SentinelCandKind::Phi)) = cands.get(&param) else {
                        continue;
                    };
                    let Some(edges) = edges.filter(|e| !e.is_empty()) else {
                        remove.insert(param);
                        continue;
                    };
                    let all_ok = edges.iter().all(|args| {
                        args.get(pos)
                            .and_then(|arg| cands.get(arg))
                            .is_some_and(|(s, _)| *s == shape)
                    });
                    if !all_ok {
                        remove.insert(param);
                    }
                }
            }

            // 2. Prune Aliases whose source is no longer a matching candidate.
            for (&v, &(shape, kind)) in cands.iter() {
                if let SentinelCandKind::Alias(src) = kind {
                    if !cands.get(&src).is_some_and(|(s, _)| *s == shape) {
                        remove.insert(v);
                    }
                }
            }

            // 3. Prune any candidate that has a disallowed use (and track Construct uses).
            let mut construct_used: BTreeSet<ValueId> = BTreeSet::new();
            for block in &self.func.blocks {
                for op in block.all_ops() {
                    for u in op.kind.uses() {
                        let Some(&(shape, kind)) = cands.get(&u) else {
                            continue;
                        };
                        if !self.sentinel_op_use_allowed(
                            op,
                            u,
                            shape,
                            kind,
                            cands,
                            &mut construct_used,
                        ) {
                            remove.insert(u);
                        }
                    }
                }
                match &block.term {
                    RTerm::Return(Some(u)) => {
                        if let Some(&(shape, kind)) = cands.get(u) {
                            if target_sentinel != Some(shape) {
                                remove.insert(*u);
                            } else if kind == SentinelCandKind::Construct {
                                construct_used.insert(*u);
                            }
                        }
                    }
                    RTerm::Switch { scrut, .. } if cands.contains_key(scrut) => {
                        remove.insert(*scrut);
                    }
                    RTerm::Throw(Some(u)) if cands.contains_key(u) => {
                        remove.insert(*u);
                    }
                    _ => {}
                }
                for (target, args) in block.term.edges() {
                    let target_params = block_index
                        .get(&target)
                        .map(|&bi| self.func.blocks[bi].params.as_slice());
                    for (pos, arg) in args.iter().enumerate() {
                        let Some(&(shape, kind)) = cands.get(arg) else {
                            continue;
                        };
                        let ok = target != RBlockId(0)
                            && target_params
                                .and_then(|ps| ps.get(pos))
                                .and_then(|p| cands.get(p))
                                .is_some_and(|(ps, _)| *ps == shape);
                        if !ok {
                            remove.insert(*arg);
                        } else if kind == SentinelCandKind::Construct {
                            construct_used.insert(*arg);
                        }
                    }
                }
            }

            // 4. Do not virtualize Construct values that never flow to a virtual Alias/Phi/Return.
            for (&v, &(_, kind)) in cands.iter() {
                if kind == SentinelCandKind::Construct && !construct_used.contains(&v) {
                    remove.insert(v);
                }
            }

            if remove.is_empty() {
                break;
            }
            for v in remove {
                cands.remove(&v);
            }
        }
    }

    fn build_virtual_sentinels(
        &self,
        cands: BTreeMap<ValueId, (crate::plan::abi_flat::SentinelResultShape, SentinelCandKind)>,
        state: &mut EmitState,
    ) -> BTreeMap<ValueId, VirtualSentinel> {
        let mut out = BTreeMap::new();
        for (v, (shape, kind)) in cands {
            let mut slot_rep = || {
                let val_var = self.name_of(v).expect("checked name").to_owned();
                let err_var = shape
                    .err_field
                    .map(|_| state.alloc_temp(&self.plan.globals));
                VirtualSentinelRep::Slot { val_var, err_var }
            };
            let rep = match kind {
                SentinelCandKind::Call => {
                    let val_var = if self.is_inline(v) {
                        state.alloc_temp(&self.plan.globals)
                    } else {
                        self.name_of(v).expect("checked name").to_owned()
                    };
                    let err_var = shape
                        .err_field
                        .map(|_| state.alloc_temp(&self.plan.globals));
                    VirtualSentinelRep::Slot { val_var, err_var }
                }
                SentinelCandKind::Phi => slot_rep(),
                SentinelCandKind::Construct => {
                    if self.is_inline(v) {
                        VirtualSentinelRep::InlineConstruct
                    } else {
                        slot_rep()
                    }
                }
                SentinelCandKind::Alias(src) => {
                    if self.is_inline(v) {
                        VirtualSentinelRep::InlineAlias(src)
                    } else {
                        slot_rep()
                    }
                }
            };
            out.insert(v, VirtualSentinel { shape, rep });
        }
        out
    }

    fn collect_niche_product_candidates(&self) -> Option<NicheCandidateSet> {
        use crate::plan::abi_flat::NicheProductResultShape;
        use rcgjs_object::jir::repr::{Carrier, RBlockId};
        use rcgjs_object::jir::semantic::ConstTree;

        let target_niche = self
            .target_abi
            .and_then(|sig| sig.result.as_ref())
            .and_then(|result| result.niche_product())
            .cloned();
        let mut call_shapes: BTreeMap<ValueId, NicheProductResultShape> = BTreeMap::new();
        let mut relevant_shapes: BTreeMap<TypeId, NicheProductResultShape> = BTreeMap::new();
        if let Some(ref shape) = target_niche {
            relevant_shapes.insert(shape.ty, shape.clone());
        }
        for block in &self.func.blocks {
            for op in block.all_ops() {
                if let Some(shape) = self.niche_product_call_shape(op) {
                    relevant_shapes.insert(shape.ty, shape.clone());
                    if let Some(res) = op.result {
                        call_shapes.insert(res, shape);
                    }
                }
            }
        }
        if relevant_shapes.is_empty() {
            return None;
        }

        let mut cands: NicheCandidateMap = BTreeMap::new();
        let has_slot_or_inline = |v: ValueId| self.is_inline(v) || self.name_of(v).is_some();

        for (res, shape) in call_shapes {
            let Some(def) = self.func.values.get(res) else {
                continue;
            };
            if def.ty == shape.ty
                && def.carrier == Carrier::Baseline
                && has_slot_or_inline(res)
                && self.byte_view(res).is_none()
            {
                cands.insert(res, (shape, SentinelCandKind::Call));
            }
        }
        for block in &self.func.blocks {
            if block.id == RBlockId(0) {
                continue;
            }
            for &param in &block.params {
                let Some(def) = self.func.values.get(param) else {
                    continue;
                };
                let Some(shape) = relevant_shapes.get(&def.ty) else {
                    continue;
                };
                if def.carrier == Carrier::Baseline
                    && !self.plan.physical_slices.contains(&param)
                    && !self.plan.physical_slots.contains(&param)
                    && self.byte_view(param).is_none()
                    && self.name_of(param).is_some()
                {
                    cands.insert(param, (shape.clone(), SentinelCandKind::Phi));
                }
            }
        }
        for block in &self.func.blocks {
            for op in block.all_ops() {
                let Some(res) = op.result else { continue };
                if cands.contains_key(&res)
                    || !has_slot_or_inline(res)
                    || self.byte_view(res).is_some()
                {
                    continue;
                }
                let Some(def) = self.func.values.get(res) else {
                    continue;
                };
                if def.carrier != Carrier::Baseline {
                    continue;
                }
                let Some(shape) = relevant_shapes.get(&def.ty) else {
                    continue;
                };
                match &op.kind {
                    OpKind::Aggregate {
                        ty,
                        variant,
                        active_field: None,
                        fields,
                    } if *ty == shape.ty
                        && niche_variant_valid(shape, *variant, fields.len())
                        && fields.iter().all(|&f| self.byte_view(f).is_none()) =>
                    {
                        cands.insert(res, (shape.clone(), SentinelCandKind::Construct));
                    }
                    OpKind::Const(ConstTree::Variant { variant, fields })
                        if niche_variant_valid(shape, *variant, fields.len()) =>
                    {
                        cands.insert(res, (shape.clone(), SentinelCandKind::Construct));
                    }
                    OpKind::Move(src) => {
                        cands.insert(res, (shape.clone(), SentinelCandKind::Alias(*src)));
                    }
                    OpKind::Copy(src)
                        if !crate::plan::abi_flat::niche_payload_needs_clone(
                            self.table,
                            &shape.payload,
                        ) =>
                    {
                        cands.insert(res, (shape.clone(), SentinelCandKind::Alias(*src)));
                    }
                    _ => {}
                }
            }
        }

        Some((target_niche, cands))
    }

    fn resolves_to_inline_niche_construct(
        &self,
        mut v: ValueId,
        cands: &NicheCandidateMap,
    ) -> bool {
        for _ in 0..32 {
            match cands.get(&v) {
                Some((_, SentinelCandKind::Construct)) => return self.is_inline(v),
                Some((_, SentinelCandKind::Alias(src))) if self.is_inline(v) => v = *src,
                _ => return false,
            }
        }
        true
    }

    fn niche_op_use_allowed(
        &self,
        op: &Op,
        u: ValueId,
        shape: &crate::plan::abi_flat::NicheProductResultShape,
        kind: SentinelCandKind,
        cands: &NicheCandidateMap,
        construct_used: &mut BTreeSet<ValueId>,
    ) -> bool {
        use rcgjs_object::jir::semantic::DropGlue;

        match &op.kind {
            OpKind::Discriminant(base) if *base == u => {
                !self.resolves_to_inline_niche_construct(u, cands)
            }
            OpKind::Field {
                base,
                variant,
                field,
            } if *base == u => {
                if self.resolves_to_inline_niche_construct(u, cands)
                    || op.result.is_some_and(|r| self.byte_view(r).is_some())
                {
                    return false;
                }
                let vi = variant.unwrap_or(0);
                let res_zst = op
                    .result
                    .and_then(|r| self.func.ty(r))
                    .is_some_and(|t| self.table.is_zst(t));
                (vi == shape.some_variant && (*field == shape.some_field || res_zst))
                    || (vi == shape.none_variant && res_zst)
            }
            OpKind::Move(src) | OpKind::Copy(src) if *src == u => {
                let ok = op
                    .result
                    .is_some_and(|r| cands.get(&r).is_some_and(|(rs, _)| rs == shape));
                if ok && kind == SentinelCandKind::Construct {
                    construct_used.insert(u);
                }
                ok
            }
            OpKind::Drop {
                root: Root::Value(r),
                path,
                glue: DropGlue::None,
            } if *r == u && path.is_empty() => true,
            _ => false,
        }
    }

    fn propagate_niche_product_aliases(
        &self,
        target_niche: Option<&crate::plan::abi_flat::NicheProductResultShape>,
        cands: &mut NicheCandidateMap,
    ) {
        use rcgjs_object::jir::repr::{RBlockId, RTerm};

        let block_index: BTreeMap<RBlockId, RBlockId> = self
            .func
            .blocks
            .iter_enumerated()
            .map(|(i, b)| (b.id, i))
            .collect();
        let mut incoming: BTreeMap<RBlockId, Vec<&[ValueId]>> = BTreeMap::new();
        for block in &self.func.blocks {
            for (target, args) in block.term.edges() {
                incoming.entry(target).or_default().push(args);
            }
        }

        loop {
            let mut remove: BTreeSet<ValueId> = BTreeSet::new();

            for block in &self.func.blocks {
                if block.id == RBlockId(0) {
                    continue;
                }
                let edges = incoming.get(&block.id);
                for (pos, &param) in block.params.iter().enumerate() {
                    let Some((shape, SentinelCandKind::Phi)) = cands.get(&param) else {
                        continue;
                    };
                    let Some(edges) = edges.filter(|e| !e.is_empty()) else {
                        remove.insert(param);
                        continue;
                    };
                    let all_ok = edges.iter().all(|args| {
                        args.get(pos)
                            .and_then(|arg| cands.get(arg))
                            .is_some_and(|(s, _)| s == shape)
                    });
                    if !all_ok {
                        remove.insert(param);
                    }
                }
            }

            for (&v, (shape, kind)) in cands.iter() {
                if let SentinelCandKind::Alias(src) = *kind {
                    if !cands.get(&src).is_some_and(|(s, _)| s == shape) {
                        remove.insert(v);
                    }
                }
            }

            let mut construct_used: BTreeSet<ValueId> = BTreeSet::new();
            for block in &self.func.blocks {
                for op in block.all_ops() {
                    for u in op.kind.uses() {
                        let Some((shape, kind)) = cands.get(&u) else {
                            continue;
                        };
                        if !self.niche_op_use_allowed(
                            op,
                            u,
                            shape,
                            *kind,
                            cands,
                            &mut construct_used,
                        ) {
                            remove.insert(u);
                        }
                    }
                }
                match &block.term {
                    RTerm::Return(Some(u)) => {
                        if let Some((shape, kind)) = cands.get(u) {
                            if target_niche != Some(shape) {
                                remove.insert(*u);
                            } else if *kind == SentinelCandKind::Construct {
                                construct_used.insert(*u);
                            }
                        }
                    }
                    RTerm::Switch { scrut, .. } if cands.contains_key(scrut) => {
                        remove.insert(*scrut);
                    }
                    RTerm::Throw(Some(u)) if cands.contains_key(u) => {
                        remove.insert(*u);
                    }
                    _ => {}
                }
                for (target, args) in block.term.edges() {
                    let target_params = block_index
                        .get(&target)
                        .map(|&bi| self.func.blocks[bi].params.as_slice());
                    for (pos, arg) in args.iter().enumerate() {
                        let Some((shape, kind)) = cands.get(arg) else {
                            continue;
                        };
                        let ok = target != RBlockId(0)
                            && target_params
                                .and_then(|ps| ps.get(pos))
                                .and_then(|p| cands.get(p))
                                .is_some_and(|(ps, _)| ps == shape);
                        if !ok {
                            remove.insert(*arg);
                        } else if *kind == SentinelCandKind::Construct {
                            construct_used.insert(*arg);
                        }
                    }
                }
            }

            for (&v, (_, kind)) in cands.iter() {
                if *kind == SentinelCandKind::Construct && !construct_used.contains(&v) {
                    remove.insert(v);
                }
            }

            if remove.is_empty() {
                break;
            }
            for v in remove {
                cands.remove(&v);
            }
        }
    }

    fn build_virtual_niche_products(
        &self,
        cands: NicheCandidateMap,
        state: &mut EmitState,
    ) -> BTreeMap<ValueId, VirtualNicheProduct> {
        let mut out = BTreeMap::new();
        for (v, (shape, kind)) in cands {
            let lane_count = shape.fields() as usize;
            let alloc_slot = |primary: String, state: &mut EmitState| -> VirtualNicheProductRep {
                let mut lane_vars = Vec::with_capacity(lane_count);
                lane_vars.push(primary);
                for _ in 1..lane_count {
                    lane_vars.push(state.alloc_temp(&self.plan.globals));
                }
                VirtualNicheProductRep::Slot { lane_vars }
            };
            let rep = match kind {
                SentinelCandKind::Call => {
                    let primary = if self.is_inline(v) {
                        state.alloc_temp(&self.plan.globals)
                    } else {
                        self.name_of(v).expect("checked name").to_owned()
                    };
                    alloc_slot(primary, state)
                }
                SentinelCandKind::Phi => {
                    let primary = self.name_of(v).expect("checked name").to_owned();
                    alloc_slot(primary, state)
                }
                SentinelCandKind::Construct => {
                    if self.is_inline(v) {
                        VirtualNicheProductRep::InlineConstruct
                    } else {
                        let primary = self.name_of(v).expect("checked name").to_owned();
                        alloc_slot(primary, state)
                    }
                }
                SentinelCandKind::Alias(src) => {
                    if self.is_inline(v) {
                        VirtualNicheProductRep::InlineAlias(src)
                    } else {
                        let primary = self.name_of(v).expect("checked name").to_owned();
                        alloc_slot(primary, state)
                    }
                }
            };
            out.insert(v, VirtualNicheProduct { shape, rep });
        }
        out
    }

    fn compute_virtual_niche_payloads(
        &self,
        virtuals: &BTreeMap<ValueId, VirtualNicheProduct>,
    ) -> BTreeSet<ValueId> {
        use crate::plan::abi_flat::{LaneComponent, NichePayloadShape, ProductNode};
        use rcgjs_object::jir::repr::{Proj, RTerm};
        use rcgjs_object::jir::semantic::{Callee, CastKind, DropGlue, UnaryOp};

        let mut out = BTreeSet::new();
        if virtuals.is_empty() {
            return out;
        }
        for block in &self.func.blocks {
            for op in block.all_ops() {
                let Some(x) = op.result else { continue };
                let OpKind::Field {
                    base,
                    variant,
                    field,
                } = &op.kind
                else {
                    continue;
                };
                if self.is_inline(x)
                    || self.plan.physical_slices.contains(&x)
                    || self.plan.physical_slots.contains(&x)
                    || self.byte_view(x).is_some()
                    || self.name_of(x).is_none()
                {
                    continue;
                }
                let Some(vnp) = virtuals.get(base) else {
                    continue;
                };
                if variant.unwrap_or(0) != vnp.shape.some_variant || *field != vnp.shape.some_field
                {
                    continue;
                }
                let needs_clone = crate::plan::abi_flat::niche_payload_needs_clone(
                    self.table,
                    &vnp.shape.payload,
                );
                let is_tagged = matches!(vnp.shape.payload, NichePayloadShape::Tagged(_));
                let is_slice = matches!(
                    &vnp.shape.payload,
                    NichePayloadShape::Product(ProductNode::Leaf { components, .. })
                        if components.as_slice()
                            == [
                                LaneComponent::Buffer,
                                LaneComponent::Offset,
                                LaneComponent::Length,
                            ]
                );
                let is_product = matches!(
                    &vnp.shape.payload,
                    NichePayloadShape::Product(ProductNode::Product { .. })
                );
                if !is_tagged && !is_slice && !is_product {
                    continue;
                }
                let x_ty = self.func.values[x].ty;
                let mut aliases = BTreeSet::from([x]);
                let mut ok = true;
                loop {
                    let before = aliases.len();
                    for b in &self.func.blocks {
                        for use_op in b.all_ops() {
                            let propagates = match &use_op.kind {
                                OpKind::Move(src) if aliases.contains(src) => true,
                                OpKind::Copy(src) if !needs_clone && aliases.contains(src) => true,
                                _ => false,
                            };
                            if propagates {
                                if let Some(res) = use_op.result {
                                    if self.byte_view(res).is_some() {
                                        ok = false;
                                    } else {
                                        aliases.insert(res);
                                    }
                                } else {
                                    ok = false;
                                }
                            }
                        }
                    }
                    if !ok || aliases.len() == before {
                        break;
                    }
                }
                if !ok {
                    continue;
                }
                let target_matches_return = self
                    .target_abi
                    .and_then(|sig| sig.result.as_ref())
                    .is_some_and(|res| {
                        res.ty == x_ty
                            && ((is_slice && res.is_slice())
                                || (is_tagged && res.tagged().is_some())
                                || (is_product && res.recursive().is_some()))
                    });
                for b in &self.func.blocks {
                    for use_op in b.all_ops() {
                        if !use_op.kind.uses().into_iter().any(|u| aliases.contains(&u)) {
                            continue;
                        }
                        let allowed = match &use_op.kind {
                            OpKind::Move(src) if aliases.contains(src) => true,
                            OpKind::Copy(src) if !needs_clone && aliases.contains(src) => true,
                            OpKind::Drop {
                                root: Root::Value(r),
                                path,
                                glue: DropGlue::None,
                            } if aliases.contains(r) && path.is_empty() => true,
                            OpKind::Field { base, variant, .. } if aliases.contains(base) => {
                                if is_product {
                                    variant.is_none()
                                } else {
                                    is_tagged
                                }
                            }
                            OpKind::Discriminant(base) if is_tagged && aliases.contains(base) => {
                                true
                            }
                            OpKind::Unary {
                                op: UnaryOp::PtrMetadata,
                                v,
                                ..
                            } if is_slice && aliases.contains(v) => true,
                            OpKind::BorrowView {
                                root: Root::Value(root),
                                path,
                                ..
                            }
                            | OpKind::RawView {
                                root: Root::Value(root),
                                path,
                                ..
                            } if is_slice
                                && aliases.contains(root)
                                && crate::analysis::param_use::slice_path(path)
                                && !path.iter().any(|p| matches!(p, Proj::Subslice { .. }))
                                && path.len() > 1 =>
                            {
                                true
                            }
                            OpKind::Cast {
                                kind:
                                    CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Subtype,
                                v,
                                to,
                                ..
                            } if is_slice
                                && aliases.contains(v)
                                && crate::analysis::param_use::is_sized_ptr_ty(self.table, *to) =>
                            {
                                true
                            }
                            OpKind::Call {
                                callee: Callee::Direct { item, .. },
                                args,
                                host: None,
                                ..
                            } => {
                                let Some(sig) = self.abi.and_then(|abi| abi.call_signature(*item))
                                else {
                                    ok = false;
                                    break;
                                };
                                let positions: Vec<(usize, &crate::plan::abi_flat::FlatParam)> =
                                    sig.jir_param_positions().collect();
                                let mut forwarded = false;
                                for (pos, arg) in args.iter().enumerate() {
                                    if !aliases.contains(arg) {
                                        continue;
                                    }
                                    let Some((_, param)) =
                                        positions.iter().find(|(p, _)| *p == pos)
                                    else {
                                        ok = false;
                                        break;
                                    };
                                    let matches = (is_slice && param.is_slice())
                                        || (is_tagged && param.tagged().is_some())
                                        || (is_product && param.recursive().is_some());
                                    if !matches {
                                        ok = false;
                                        break;
                                    }
                                    forwarded = true;
                                }
                                ok && forwarded
                            }
                            _ => false,
                        };
                        if !allowed {
                            ok = false;
                            break;
                        }
                    }
                    if !ok {
                        break;
                    }
                    match &b.term {
                        RTerm::Return(Some(v)) if aliases.contains(v) => {
                            if !target_matches_return {
                                ok = false;
                                break;
                            }
                        }
                        _ => {
                            if b.term.uses().into_iter().any(|u| aliases.contains(&u)) {
                                ok = false;
                                break;
                            }
                        }
                    }
                }
                if ok {
                    out.insert(x);
                }
            }
        }
        out
    }
}

impl<'a> JsCx<'a> {
    /// Constructs a lowering context with all whole-program driver and analysis plans upfront.
    pub fn with_plans(
        func: &'a Func,
        plan: &'a Plan,
        table: &'a TypeTable,
        interns: &'a Interns,
        opts: &'a Opts,
        summary: &'a ItemSummary,
        plans: ProgramPlans<'a>,
    ) -> Self {
        let mut defs = IndexVec::from_elem(None, func.values.len());
        for (b, block) in func.blocks.iter().enumerate() {
            for (i, op) in block.all_ops().enumerate() {
                if let Some(result) = op.result {
                    if result.0 as usize >= defs.len() {
                        defs.resize(result.0 as usize + 1, None);
                    }
                    defs[result] = Some((b as u32, i as u32));
                }
            }
        }
        let carried_pairs = rvalue::carried_overflow_pairs(func, table);
        let int32_only = rvalue::int32_only_values(func, table, interns, &carried_pairs);
        let effective_heap = plans
            .heap
            .unwrap_or(&crate::analysis::heap::DEFAULT_HEAP_PLAN);
        let mut nested_clone = plans.nested_clone;
        if effective_heap.native_string_enabled {
            nested_clone.native_string = true;
        }
        if effective_heap.native_vec_enabled {
            nested_clone.native_vec = true;
        }
        let strict_i32_u32 = rvalue::strict_i32_u32_values(
            func,
            table,
            interns,
            &defs,
            &carried_pairs,
            &effective_heap.smi_u32_fields,
        );
        let byte_string_views = if !plans.fat_str
            && crate::lower::bstr::enabled_for(opts)
            && !pass_disabled("bstr_opt")
        {
            compute_byte_string_views(func, plan, table, interns, plans.target_abi, plans.abi)
        } else {
            BTreeMap::new()
        };
        let unboxed_map_keys = compute_unboxed_map_keys(func, plan, table, interns, opts);
        JsCx {
            env: LowerEnv {
                func,
                plan,
                table,
                interns,
                opts,
                summary,
                origins: plans.origins,
                items: plans.items,
                drop_glue: plans.drop_glue,
                vtables: plans.vtables,
                spills: plans.spills,
                abi: plans.abi,
                target_abi: plans.target_abi,
                call_retargets: plans.call_retargets,
                hoists_bigints: plans.hoists_bigints,
                byte_views: plans.byte_views,
                heap: plans.heap,
                soa: plans.soa,
                nested_clone,
                ascii: plans.ascii,
                fat_str: plans.fat_str,
                track_alloc_origins: plans.track_alloc_origins,
                track_panic_unwind: plans.track_panic_unwind,
                defs,
                carried_pairs,
                int32_only,
                strict_i32_u32,
                byte_string_views,
                unboxed_map_keys,
            },
            state: EmitState::default(),
        }
    }

    #[cfg(test)]
    pub fn new(
        func: &'a Func,
        plan: &'a Plan,
        table: &'a TypeTable,
        interns: &'a Interns,
        opts: &'a Opts,
        summary: &'a ItemSummary,
        origins: Option<&'a OriginTable>,
    ) -> Self {
        Self::with_plans(
            func,
            plan,
            table,
            interns,
            opts,
            summary,
            ProgramPlans {
                origins,
                ..ProgramPlans::default()
            },
        )
    }

    #[cfg(test)]
    pub fn with_soa(mut self, soa: Option<&'a crate::plan::soa_vec::SoaPlan>) -> Self {
        self.env.soa = soa;
        self
    }

    /// The same context, carrying the whole-program Tier A typed-heap and `_boxes` plan.
    #[cfg(test)]
    pub fn with_heap(mut self, heap: Option<&'a crate::analysis::heap::HeapPlan>) -> Self {
        self.env.heap = heap;
        if self.env.heap().native_string_enabled {
            self.env.nested_clone.native_string = true;
        }
        if self.env.heap().native_vec_enabled {
            self.env.nested_clone.native_vec = true;
        }
        self.env.strict_i32_u32 = rvalue::strict_i32_u32_values(
            self.env.func,
            self.env.table,
            self.env.interns,
            &self.env.defs,
            &self.env.carried_pairs,
            &self.env.heap().smi_u32_fields,
        );
        self.state.direct_ref_copy_casts = None;
        self.state.direct_swap_bare_args = None;
        self
    }

    pub fn smi_i32_store(expr: Expr) -> Expr {
        if let Expr::Num(n) = expr {
            if n.is_finite() && n.fract() == 0.0 && n >= 0.0 && n <= f64::from(u32::MAX) {
                return jsast::num(f64::from((n as u32) as i32));
            }
        }
        value::simplify_i32_wrap(expr)
    }

    /// Whether `value` is a single-use `Cast(&T -> *const T)` whose sole use is as `src` of a
    /// constant-1 `copy`/`copy_nonoverlapping`, eligible to bypass `__rt.box` under Tier A without
    /// non-RC raw allocations.
    pub(super) fn is_direct_ref_copy_cast(&mut self, value: ValueId) -> bool {
        let heap = self.env.heap();
        if !heap.typed_heap_enabled
            || heap.non_rc_raw_alloc_reachable
            || self.env.byte_views.raw_byte_derefs
            || !self.env.byte_views.elide_scale_scalar
        {
            return false;
        }
        let env = &self.env;
        self.state
            .direct_ref_copy_casts
            .get_or_insert_with(|| {
                crate::analysis::heap::direct_ref_copy_one_casts(env.func, env.table, env.interns)
            })
            .contains(&value)
    }

    /// True when `value` is a single-use `Cast` or `RawView` whose sole consumer is a direct
    /// bare-aggregate `typed_swap_nonoverlapping` intrinsic, so it can bypass `__rt.box`.
    pub(super) fn is_direct_swap_bare_arg(&mut self, value: ValueId) -> bool {
        if !self.env.opts.is_optimized() {
            return false;
        }
        if self.state.direct_swap_bare_args.is_none() {
            let set = intrinsics::direct_swap_bare_args(self);
            self.state.direct_swap_bare_args = Some(set);
        }
        self.state
            .direct_swap_bare_args
            .as_ref()
            .is_some_and(|set| set.contains(&value))
    }

    /// Gives a semantic value a physical JavaScript expression. Slice-lane parameters use this
    /// to remain one JIR value while their declaration carries three scalar lanes.
    pub(super) fn bind_expr(&mut self, value: ValueId, expression: Expr) {
        self.state.exprs.insert(value, expression);
    }

    /// Gives a proven field-only tagged value its virtual canonical description.
    pub(super) fn bind_tagged_expr(&mut self, value: ValueId, expression: Expr) {
        self.state.exprs.insert(value, expression.clone());
        self.state.tagged_exprs.insert(value, expression);
    }

    /// Binds a 64-bit integer SSA value to its normalized signed-`Int32` `(lo, hi)` pair.
    pub(super) fn bind_pair(&mut self, value: ValueId, lo: Expr, hi: Expr) {
        self.state.pair_exprs.insert(value, (lo, hi));
    }

    /// Records the exact JavaScript formal parameter names in the emitted signature.
    pub(super) fn set_formal_param_names(&mut self, names: HashSet<String>) {
        self.state.formal_param_names = names;
    }

    /// Whether `name` is bound directly by a formal parameter in the emitted JS parameter list.
    pub(super) fn is_formal_param_name(&self, name: &str) -> bool {
        self.state.formal_param_names.contains(name)
    }

    /// Returns the normalized signed-`Int32` `(lo, hi)` expressions for a 64-bit SSA value.
    pub fn pair_of(&mut self, v: ValueId) -> Res<(Expr, Expr)> {
        if let Some(pair) = self.state.pair_exprs.get(&v) {
            return Ok(pair.clone());
        }
        if self.env.plan.inline.contains(&v) {
            let Some(def) = self.env.def_of(v) else {
                return Err(decline(
                    OpClass::Operand,
                    format!("inline 64-bit value {} has no defining op", v.0),
                ));
            };
            match &def.kind {
                OpKind::Const(tree) => {
                    let ty = self.env.ty_of(v)?;
                    if let Some(pair) = self.const_i64_pair(tree, ty) {
                        self.state.pair_exprs.insert(v, pair.clone());
                        return Ok(pair);
                    }
                }
                OpKind::Copy(src) | OpKind::Move(src) => {
                    return self.pair_of(*src);
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field: 0,
                } => {
                    let mut root = *base;
                    while let Some(def) = self.env.def_of(root) {
                        match &def.kind {
                            OpKind::Copy(src) | OpKind::Move(src) => root = *src,
                            _ => break,
                        }
                    }
                    if let Some((lo, hi, _)) = self.state.carried_i64_overflow.get(&root) {
                        return Ok((lo.clone(), hi.clone()));
                    }
                }
                _ => {}
            }
            let saved = self.state.origin.replace(def.origin);
            let expr = self.op_expr(def, v);
            self.state.origin = saved;
            let expr = expr?;
            let pair = if i64_pair::is_trivial(&expr) {
                i64_pair::unpack_bigint_exprs(expr)
            } else {
                return Err(decline(
                    OpClass::Operand,
                    format!(
                        "inline 64-bit value {} requires statement lowering before pair_of",
                        v.0
                    ),
                ));
            };
            self.state.pair_exprs.insert(v, pair.clone());
            return Ok(pair);
        }
        match self.env.plan.names.get(&v) {
            Some(name) => {
                let (lo, hi) = i64_pair::pair_names(name);
                Ok((jsast::id(lo), jsast::id(hi)))
            }
            None => Err(decline(
                OpClass::Operand,
                format!("64-bit value {} has neither a name nor a cached pair", v.0),
            )),
        }
    }

    /// The virtual tagged description already established for `value`.
    pub(super) fn tagged_expr(&self, value: ValueId) -> Option<Expr> {
        self.state.tagged_exprs.get(&value).cloned()
    }

    /// The JavaScript expression of an SSA value: the inline expression the plan chose, or the
    /// name the value was declared under.
    ///
    /// An inline value is lowered **lazily**, at its one use site: the plan promises the use is
    /// in the same block, after the definition, with only commuting ops in between, so evaluating
    /// there is evaluating in order. Laziness is what lets a synthetic view be spelled as the
    /// walked place by the `Deref`/`StoreThrough` that consumes it rather than as a pointer.
    pub fn expr_of(&mut self, v: ValueId) -> Res<Expr> {
        if let Some(expr) = self.state.exprs.get(&v) {
            return Ok(expr.clone());
        }
        if let Some(signed) = self
            .env
            .func
            .ty(v)
            .and_then(|ty| i64_pair::i64_signedness(self.env.table, ty))
        {
            let (lo, hi) = self.pair_of(v)?;
            let packed = i64_pair::pack_bigint(signed, lo, hi);
            if self.env.plan.inline.contains(&v) {
                self.state.exprs.insert(v, packed.clone());
            }
            return Ok(packed);
        }
        // Every zero-sized value is `undefined`, whatever defined it and whatever it is called:
        // naming one would only spell `x = undefined; .. x ..` where v1 spells `undefined`.
        if self.env.table.is_zst(self.env.ty_of(v)?) {
            return Ok(jsast::undefined());
        }
        if self.env.plan.inline.contains(&v) {
            let Some(def) = self.env.def_of(v) else {
                return Err(decline(
                    OpClass::Operand,
                    format!("inline value {} has no defining op", v.0),
                ));
            };
            let saved = self.state.origin.replace(def.origin);
            let expr = self.op_expr(def, v);
            self.state.origin = saved;
            let expr = expr?;
            self.record_allocation_origin(v, &expr);
            self.state.exprs.insert(v, expr.clone());
            return Ok(expr);
        }
        match self.env.plan.names.get(&v) {
            Some(name) => Ok(jsast::id(name.clone())),
            None => Err(decline(
                OpClass::Operand,
                format!("value {} has neither a name nor an inline expression", v.0),
            )),
        }
    }

    /// Caches the expression of an inlined value, for a lowering that had to run statements at
    /// the definition site (a call whose prelude cannot be an expression, `emit.rs::op_stmts`).
    /// The use site then reads the value back rather than lowering the op a second time.
    pub(super) fn cache_expr(&mut self, v: ValueId, expr: Expr) {
        self.state.exprs.insert(v, expr);
    }

    /// Records an expression when its defining JIR op is itself an allocation site.
    pub(super) fn record_allocation_origin(&mut self, value: ValueId, expression: &Expr) {
        if !self.env.track_alloc_origins {
            return;
        }
        let Some(op) = self.env.def_of(value) else {
            return;
        };
        if crate::analysis::alloc_sites::classify(self.env.func, op, self.env.table).is_none() {
            return;
        }
        if !self
            .state
            .allocation_origins
            .iter()
            .any(|(seen, candidate)| *seen == value && candidate == expression)
        {
            self.state
                .allocation_origins
                .push((value, expression.clone()));
        }
    }

    /// Takes the allocation-expression provenance captured while emitting this item.
    pub(super) fn take_allocation_origins(&mut self) -> Vec<(ValueId, Expr)> {
        std::mem::take(&mut self.state.allocation_origins)
    }

    /// Allocates a hoisted `$tN` temporary name declared in the function prelude.
    pub fn alloc_temp(&mut self) -> String {
        self.state.alloc_temp(&self.env.plan.globals)
    }

    /// Allocates a hoisted temporary holding `value` (`base.rs::temp`): the statement that fills
    /// it and the expression that reads it. Declared in the prelude.
    pub fn temp(&mut self, value: Expr) -> (Stmt, Expr) {
        let name = self.alloc_temp();
        (
            jsast::assign_stmt(jsast::id(name.clone()), value),
            jsast::id(name),
        )
    }

    /// Binds `expr` into a hoisted temporary in `stmts` unless it is already a bare identifier.
    pub fn bind_temp_if_needed(&mut self, expr: Expr, stmts: &mut Vec<Stmt>) -> Expr {
        if matches!(expr, Expr::Ident(_)) {
            expr
        } else {
            let (bind, id) = self.temp(expr);
            stmts.push(bind);
            id
        }
    }

    /// Binds `expr` into a hoisted temporary in `stmts` unless it is already a simple atomic
    /// expression (identifier or primitive literal) that is free and side-effect-free to re-read.
    pub fn bind_atom(&mut self, expr: Expr, stmts: &mut Vec<Stmt>) -> Expr {
        if ast_util::is_simple_atom(&expr) {
            expr
        } else {
            let (bind, id) = self.temp(expr);
            stmts.push(bind);
            id
        }
    }

    /// Companion error-payload temp for `CopyOperand::Temp(index)` during parallel edge-copy cycles.
    pub(super) fn copy_temp_err_var(&mut self, temp_index: u32) -> String {
        if let Some(existing) = self.state.copy_temp_errs.get(&temp_index) {
            return existing.clone();
        }
        let name = self.alloc_temp();
        self.state.copy_temp_errs.insert(temp_index, name.clone());
        name
    }

    /// Returns virtual `SentinelResult` metadata for `v`, if `v` is kept unboxed in this body.
    pub(super) fn virtual_sentinel(&mut self, v: ValueId) -> Option<VirtualSentinel> {
        self.ensure_virtual_sentinels().get(&v).cloned()
    }

    /// Returns the `SentinelResultShape` of `v`, if `v` is kept unboxed in this body.
    pub(super) fn virtual_sentinel_shape(
        &mut self,
        v: ValueId,
    ) -> Option<crate::plan::abi_flat::SentinelResultShape> {
        self.ensure_virtual_sentinels().get(&v).map(|vs| vs.shape)
    }

    /// Follows any `InlineAlias` chain to its backing `Slot` or `InlineConstruct` value.
    pub(super) fn resolve_virtual_sentinel(&mut self, mut v: ValueId) -> ValueId {
        let map = self.ensure_virtual_sentinels();
        for _ in 0..32 {
            match map.get(&v).map(|vs| &vs.rep) {
                Some(VirtualSentinelRep::InlineAlias(src)) => v = *src,
                _ => break,
            }
        }
        v
    }

    fn ensure_virtual_sentinels(&mut self) -> &BTreeMap<ValueId, VirtualSentinel> {
        if self.state.virtual_sentinels.is_none() {
            let map = if self.env.sentinel_err_expr().is_none() {
                BTreeMap::new()
            } else if let Some((target_sentinel, mut cands)) =
                self.env.collect_sentinel_candidates()
            {
                self.env
                    .propagate_sentinel_aliases(target_sentinel, &mut cands);
                self.env.build_virtual_sentinels(cands, &mut self.state)
            } else {
                BTreeMap::new()
            };
            self.state.virtual_sentinels = Some(map);
        }
        self.state
            .virtual_sentinels
            .as_ref()
            .expect("populated above")
    }

    /// Companion lane temp (`lane_idx >= 1`) for `CopyOperand::Temp(index)` during parallel
    /// edge-copy cycles on virtual niche products.
    pub(super) fn copy_temp_niche_lane_var(&mut self, temp_index: u32, lane_idx: usize) -> String {
        if let Some(existing) = self
            .state
            .copy_temp_niche_lanes
            .get(&(temp_index, lane_idx))
        {
            return existing.clone();
        }
        let name = self.alloc_temp();
        self.state
            .copy_temp_niche_lanes
            .insert((temp_index, lane_idx), name.clone());
        name
    }

    /// Returns virtual `NicheProduct` metadata for `v`, if `v` is kept unboxed in this body.
    pub(super) fn virtual_niche_product(&mut self, v: ValueId) -> Option<VirtualNicheProduct> {
        self.ensure_virtual_niche_products().get(&v).cloned()
    }

    /// Returns the `NicheProductResultShape` of `v`, if `v` is kept unboxed in this body.
    pub(super) fn virtual_niche_product_shape(
        &mut self,
        v: ValueId,
    ) -> Option<crate::plan::abi_flat::NicheProductResultShape> {
        self.ensure_virtual_niche_products()
            .get(&v)
            .map(|vnp| vnp.shape.clone())
    }

    /// Whether `x = Field(v, some_variant, some_field)` on a `VirtualNicheProduct` stays unboxed
    /// in snapshot locals via `bind_tagged_expr`.
    pub(super) fn is_virtual_niche_payload(&mut self, x: ValueId) -> bool {
        let _ = self.ensure_virtual_niche_products();
        self.state
            .virtual_niche_payloads
            .as_ref()
            .is_some_and(|set| set.contains(&x))
    }

    /// Follows any `InlineAlias` chain to its backing `Slot` or `InlineConstruct` value.
    pub(super) fn resolve_virtual_niche_product(&mut self, mut v: ValueId) -> ValueId {
        let map = self.ensure_virtual_niche_products();
        for _ in 0..32 {
            match map.get(&v).map(|vnp| &vnp.rep) {
                Some(VirtualNicheProductRep::InlineAlias(src)) => v = *src,
                _ => break,
            }
        }
        v
    }

    fn ensure_virtual_niche_products(&mut self) -> &BTreeMap<ValueId, VirtualNicheProduct> {
        if self.state.virtual_niche_products.is_none() {
            let map = if self.env.sentinel_err_expr().is_none() {
                BTreeMap::new()
            } else if let Some((target_niche, mut cands)) =
                self.env.collect_niche_product_candidates()
            {
                self.env
                    .propagate_niche_product_aliases(target_niche.as_ref(), &mut cands);
                self.env
                    .build_virtual_niche_products(cands, &mut self.state)
            } else {
                BTreeMap::new()
            };
            let payloads = self.env.compute_virtual_niche_payloads(&map);
            self.state.virtual_niche_payloads = Some(payloads);
            self.state.virtual_niche_products = Some(map);
        }
        self.state
            .virtual_niche_products
            .as_ref()
            .expect("populated above")
    }

    /// The hoisted temporaries allocated so far.
    pub fn temps(&self) -> Vec<String> {
        self.state.temps.clone()
    }

    /// Sets the origin lowering is at.
    pub fn at(&mut self, origin: OriginId) {
        self.state.origin = Some(origin);
    }

    /// The source fact of the origin lowering is at, when it has one. What
    /// `intrinsics.rs::caller_location` spells `Location::caller()` from outside a
    /// `#[track_caller]` body.
    pub fn current_fact(&self) -> Option<&'a SourceFact> {
        self.env.fact_of(self.state.origin?)
    }

    /// Records something the lowering cannot translate and stands in for it with a runtime abort
    /// (`base.rs::zombie`, `ZombieLog::record`).
    pub fn zombie(&mut self, message: String) -> Expr {
        let loc = self
            .state
            .origin
            .and_then(|origin| self.env.fact_of(origin))
            .and_then(|fact| {
                let file = self.env.interns.str(fact.file)?;
                Some(format!("{file}:{}:{}", fact.line, fact.col + 1))
            })
            .unwrap_or_default();
        self.state.zombies.push(FlatZombie {
            loc,
            message: message.clone(),
            kind: ZombieKind::Unsupported,
        });
        jsast::rt_call("js_abort", vec![jsast::string(message)])
    }

    /// The zombies recorded so far.
    pub fn take_zombies(&mut self) -> Vec<FlatZombie> {
        std::mem::take(&mut self.state.zombies)
    }

    pub fn take_hoisted_consts(&mut self) -> BTreeMap<JsName, Expr> {
        std::mem::take(&mut self.state.hoisted_consts)
    }
}
