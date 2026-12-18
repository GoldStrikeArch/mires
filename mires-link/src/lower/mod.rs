//! The JIR-S → JavaScript lowerer: one item in, one declaration out.
//!
//! This module is the contract between the lane driver (`link/lane/`) and the lowering itself
//! (`lower/{ssa,fuse,structure,plan}.rs` and `lower/js/*`). A function runs the pipeline
//! `ssa::build → fuse::plan → structure::structure → js::function::lower`; a `static` and a vtable
//! are lowered from the body's own tree.
//!
//! # The contract
//!
//! [`lower_item`] is **total**: every input either produces a [`LoweredItem`] or a [`Decline`].
//! It must never panic and must never emit a diagnostic — an item it cannot handle is a `Decline`
//! that the driver counts, reports and falls back from, so the program still links. The
//! declines are the vocabulary of `mires_object::jir::decline`, and the lowerer's own reason is
//! [`LowerDecline::Other`], whose `op` names the class of construct that stopped it.
//!
//! # What the lowerer produces, and what the driver produces
//!
//! The lowerer produces an **AST**, never text. Printing is the driver's responsibility because
//! the printed form depends on link-time options (`js-comments`, `js-minify`, source maps) that
//! the lowerer does not thread. The driver builds an `mires_object::item::JsItem` out of what
//! came back here and runs it through `minify::shorten_locals` and `JsItem::to_js_mapped`.
//!
//! What the lowerer therefore owes beyond the declaration is everything those two calls read that
//! cannot be recovered from the AST: the `names` table that maps an emitted local to the Rust
//! name behind it (the source map's `names` field), the item's own [`jsast::Loc`], its `.d.ts`
//! signature, and the zombies its body carried. `refs` is returned too, and the driver checks it
//! against the identifiers the printed declaration actually mentions: `refs` is what the
//! reachability walk runs on, so a lowering that under-reports one would drop a live item from
//! the program.
//!
//! What the driver tracks for reachability is the item-naming part of `refs` — its intersection
//! with the item table, plus namer-shaped `$h` synthetic names. Local temporary names (`$vN`,
//! `_N`) are private to each lowered declaration.
//!
//! `dts` is `None` when the lowerer has no override to emit, leaving any existing `.d.ts`
//! signature intact. `kind`, `linkage` and `order` are not in [`LoweredItem`] at all, because
//! they are intrinsic to the item.

pub mod assembly;
pub mod bigint;
pub mod bstr;
pub(crate) mod fast_dev;
pub mod fuse;
pub mod js;
pub mod plan;
pub mod semantic_ops;
pub mod ssa;
pub mod structure;

use std::collections::{BTreeMap, BTreeSet};

use crate::item::{JsName, Zombie};
use crate::jir::decline::Decline;
use crate::jir::repr::{PreAbi, VerifiedFunc};
use crate::jir::summary::ItemSummary;
use crate::jir::{Interns, ItemId, OriginTable, TypeTable};
use crate::jsast;
use crate::opts::Opts;

/// Whether a function carries a nested native container carrier inside an aggregate, requiring
/// `clone_expr` to handle native shapes at `OpKind::Copy`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct NestedClone {
    pub map: bool,
    pub native_string: bool,
    pub native_vec: bool,
    pub rc_cell: bool,
}

/// Link-time call-target overrides for one native-version caller.
pub type CallRetargets = BTreeMap<ItemId, JsName>;

/// The ordinary lowering contract: direct calls use their encoded link names.
pub static EMPTY_CALL_RETARGETS: &CallRetargets = &BTreeMap::new();

/// Whole-program flat direct-call ABI coupled with its allocated spill register names and
/// optional per-body physical signature.
///
/// Deriving spill names directly from [`crate::plan::abi_flat::AbiPlan::spill_names`] makes
/// mismatched `(abi, spills)` pairs and orphaned `target_abi` values without an `AbiPlan`
/// unrepresentable by construction.
#[derive(Clone, Copy, Debug)]
pub struct ActiveAbi<'a> {
    plan: &'a crate::plan::abi_flat::AbiPlan,
    target: Option<&'a crate::plan::abi_flat::FlatSig>,
}

impl<'a> ActiveAbi<'a> {
    /// Wraps a finalized [`crate::plan::abi_flat::AbiPlan`] without a resolved per-body target
    /// signature.
    #[must_use]
    pub const fn new(plan: &'a crate::plan::abi_flat::AbiPlan) -> Self {
        Self { plan, target: None }
    }

    /// Resolves this declaration's physical target signature for `(name, item)` from `plan`.
    #[must_use]
    pub(crate) fn for_target(self, name: &JsName, item: ItemId) -> Self {
        Self {
            plan: self.plan,
            target: self.plan.target_signature(name, item),
        }
    }

    /// Attaches an explicit target signature for single-body unit tests.
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn with_target(
        self,
        target: Option<&'a crate::plan::abi_flat::FlatSig>,
    ) -> Self {
        Self {
            plan: self.plan,
            target,
        }
    }

    /// Returns the underlying whole-program [`crate::plan::abi_flat::AbiPlan`].
    #[must_use]
    pub const fn plan(self) -> &'a crate::plan::abi_flat::AbiPlan {
        self.plan
    }

    /// Returns the allocated spill register names, register 1 first.
    #[must_use]
    pub fn spills(self) -> &'a [JsName] {
        self.plan.spill_names()
    }

    /// Returns this body's selected physical signature, when resolved.
    #[must_use]
    pub(crate) const fn target(self) -> Option<&'a crate::plan::abi_flat::FlatSig> {
        self.target
    }

    /// Returns the shared sentinel-error global name, if allocated.
    #[must_use]
    pub fn sentinel_err_name(self) -> Option<&'a JsName> {
        self.plan.sentinel_err_name()
    }
}

/// Explicit lowering pipeline phase carried on [`LowerInput`].
///
/// Couples each lowering phase with the exact context valid in that phase so invalid combinations
/// (such as non-final SSA building carrying hoisted BigInt bindings or active ABI spills) are
/// unrepresentable.
#[derive(Clone, Copy, Debug)]
pub enum LoweringPhase<'a> {
    /// Non-final lowering (Phase A SSA building and isolated lowerer unit tests): omits
    /// module-level BigInt hoisting, source-map `Stmt::Loc` markers, and final telemetry.
    BuildOnly,
    /// Final Phase-C emission: enables switch outlining, post-speed cleanup, lane telemetry
    /// alloc-origin tracking, source maps, and optional ES2018 BigInt constant hoisting.
    Final {
        abi: Option<ActiveAbi<'a>>,
        bigints: Option<&'a bigint::BigIntNames>,
    },
}

impl<'a> LoweringPhase<'a> {
    /// Returns `true` during final Phase-C lowering.
    #[must_use]
    pub const fn is_final(self) -> bool {
        matches!(self, Self::Final { .. })
    }

    /// Returns the active whole-program flat ABI, if this phase applies one.
    #[must_use]
    pub const fn abi(self) -> Option<ActiveAbi<'a>> {
        match self {
            Self::BuildOnly => None,
            Self::Final { abi, .. } => abi,
        }
    }

    /// Returns the allocated spill register names from the active ABI (empty when absent).
    #[must_use]
    pub fn spills(self) -> &'a [JsName] {
        self.abi().map_or(&[], ActiveAbi::spills)
    }

    /// Returns the module-level BigInt hoisting names, available only during [`Self::Final`].
    #[must_use]
    pub const fn bigints(self) -> Option<&'a bigint::BigIntNames> {
        match self {
            Self::Final { bigints, .. } => bigints,
            Self::BuildOnly => None,
        }
    }
}

/// Effective runtime wire representation of shared `&str` values for one lowered item.
///
/// Mutually exclusive between default Latin-1 byte strings (`Bytes`), selective provenance-promoted
/// `{ $b, $o, $l }` fat UTF-8 slices (`FatSlice`), and native well-formed JS UTF-16 strings
/// (`HostUtf16`, when no UTF-8 byte-offset / byte-view operation is observed in the region).
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd)]
pub enum StrWireRepr {
    /// `&str` is a byte-string JavaScript `string` (one UTF-8 byte per code unit).
    #[default]
    Bytes,
    /// `&str` is a `{ $b, $o, $l }` fat UTF-8 slice (`analysis::str_provenance`).
    FatSlice,
    /// `&str` is a well-formed UTF-16 JavaScript host `string` (`analysis::host_str_region`).
    HostUtf16,
}

impl StrWireRepr {
    /// Derives the effective [`StrWireRepr`] from the `fat_str` provenance flag.
    #[must_use]
    pub const fn from_fat(fat_str: bool) -> Self {
        if fat_str {
            Self::FatSlice
        } else {
            Self::Bytes
        }
    }

    /// Returns `true` when `&str` is lowered as a primitive byte string.
    #[must_use]
    pub const fn is_bytes(self) -> bool {
        matches!(self, Self::Bytes)
    }

    /// Returns `true` when `&str` is promoted to a `{ $b, $o, $l }` fat UTF-8 slice.
    #[must_use]
    pub const fn is_fat(self) -> bool {
        matches!(self, Self::FatSlice)
    }

    /// Returns `true` when `&str` is lowered as a native well-formed JS UTF-16 host string.
    #[must_use]
    pub const fn is_host_utf16(self) -> bool {
        matches!(self, Self::HostUtf16)
    }

    /// Returns `true` when `&str` is lowered as a primitive JS `string` (`Bytes` or `HostUtf16`).
    #[must_use]
    pub const fn is_js_string(self) -> bool {
        matches!(self, Self::Bytes | Self::HostUtf16)
    }
}

/// Everything the lowerer is given about one item.
///
/// Borrowed rather than owned: the driver holds the decoded body in the link item it is about to
/// replace, and the interns and the type table belong to the object the item was read from and
/// are shared by every item of that object.
#[derive(Clone, Copy)]
pub struct LowerInput<'a> {
    /// The item's emitted JavaScript identifier — the name the declaration must bind.
    pub name: &'a JsName,
    /// The summary index entry: the ABI signature, the class, the linkage, the kind.
    pub summary: &'a ItemSummary,
    /// The decoded JIR-S body or evicted function header.
    pub body: crate::item::BodyRef<'a>,
    /// The body's origin table, positional with its statements. `None` when the object carried
    /// none, which is what a body encoded with origins disabled looks like.
    pub origins: Option<&'a OriginTable>,
    /// The strings, byte blobs and signatures the body's ids refer into.
    pub interns: &'a Interns,
    /// The crate-scope type table, out of the same interns. Passed separately because it is what
    /// nearly every lowering rule consults and threading `interns.types` at each use reads worse.
    pub table: &'a TypeTable,
    /// The options this link step runs under.
    pub opts: &'a Opts,
    /// Every item of the program by its [`crate::jir::semantic::ItemId`]: how the host lowering
    /// names the body of a closure a marker is handed (`js/host.rs`).
    pub items: &'a js::host::ItemIndex,
    /// The drop glue of every type the program drops anywhere, by that type: what a host marker
    /// that takes ownership of a closure or a future names (`js/host.rs`).
    pub drop_glue: &'a js::host::DropGlueIndex,
    /// Every vtable item of the program by the `(concrete type, trait)` pair it is the vtable of:
    /// what an unsizing coercion to `dyn` names (`js/unsize.rs`), read from the vtable items the
    /// program already contains.
    pub vtables: &'a js::unsize::VtableIndex,
    /// Explicit lowering phase carrying any active flat direct-call ABI (with its spill register
    /// names) and final-only ES2018 BigInt hoisting names.
    pub phase: LoweringPhase<'a>,
    /// A private native version's direct callees, keyed by their semantic item identity. The
    /// encoded `StrId` remains untouched; version names are a linker decision and never mutate an
    /// object file's shared intern table.
    pub call_retargets: &'a CallRetargets,
    /// Whole-program lazy byte-view lowering policy (`analysis::byte_views`).
    pub byte_views: crate::analysis::byte_views::ByteViewPlan,
    /// Whole-program Tier A typed-heap and `_boxes` tracking plan (`analysis::heap`).
    pub heap: Option<&'a crate::analysis::heap::HeapPlan>,
    /// Per-function nested native carrier clone guard (`value::clone_expr_with`).
    pub nested_clone: NestedClone,
    /// Effective `&str` wire representation (`Bytes` or `FatSlice`).
    pub str_repr: StrWireRepr,
    /// Whether this program links an unwinding panic runtime (`__rt.js_panic_error`), requiring
    /// emitted cleanup landing pads to bracket `Drop` execution with `__rt.unwind_enter` /
    /// `__rt.unwind_exit`.
    pub track_panic_unwind: bool,
}

/// One lowered item, as an AST plus what the printer needs around it.
pub struct LoweredItem {
    /// The top level declaration binding [`LowerInput::name`].
    pub decl: jsast::Stmt,
    /// Every identifier the declaration mentions, its own name excluded. Over-approximate exactly
    /// as the baseline's is: the reachability walk intersects it with the item table.
    pub refs: BTreeSet<JsName>,
    /// Emitted JavaScript name to the Rust name behind it, for the source map's `names` table.
    pub names: Vec<(String, String)>,
    /// Where the item was declared, which is the location its first line maps to. `None` for a
    /// synthesized item and whenever source maps are off.
    pub loc: Option<jsast::Loc>,
    /// The item's TypeScript signature, or `None`. Replaces the baseline's.
    pub dts: Option<crate::dts::Dts>,
    /// The unsupported constructs this lowering left in the body as a runtime throw. Replaces the
    /// baseline's, so a lowering that resolved a baseline zombie reports fewer.
    pub zombies: Vec<Zombie>,
    /// JIR provenance for allocation-bearing expressions in [`Self::decl`].
    pub js_alloc_origins: Vec<crate::analysis::js_alloc::Origin>,
    /// The digits of every BigInt constant [`Self::decl`] names by its module-level binding
    /// ([`LoweringPhase::Final`]): the bindings the driver adds to the program. Empty unless the
    /// constants were hoisted.
    pub bigints: BTreeSet<String>,
    /// Pure immutable promoted constant references (`ConstTree::Reference`) hoisted to shared
    /// module-level `const` bindings so repeated evaluations preserve pointer identity.
    pub hoisted_consts: std::collections::BTreeMap<JsName, jsast::Expr>,
}

/// Lowers one item's JIR-S body to a JavaScript declaration.
///
/// A `static` and a vtable are lowered from the body's own tree; a function runs the pipeline
/// `ssa::build → fuse::plan → structure::structure → js::function::lower`.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "public lowering entrypoint preserved for unit tests without PodFlatPlan"
    )
)]
pub fn lower_item(input: &LowerInput<'_>) -> Result<LoweredItem, Decline> {
    lower_item_with_plans(input, None, None).map(|out| out.item)
}

/// Lowers one non-function (`static` or vtable) or function item carrying both
/// [`crate::plan::pod_flat::PodFlatPlan`] and [`crate::plan::flat_i64_array::FlatI64ArrayPlan`],
/// returning [`js::function::LoweredOutput`] with `ast_verified` for Track 4 B2.
pub(crate) fn lower_item_with_plans(
    input: &LowerInput<'_>,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    flat_i64_array: Option<&crate::plan::flat_i64_array::FlatI64ArrayPlan>,
) -> Result<js::function::LoweredOutput, Decline> {
    match input.body {
        crate::item::BodyRef::Decoded(crate::jir::Body::Static(_)) => {
            js::function::lower_static_with_plans(
                input,
                &plan::Plan::default(),
                pod_flat,
                flat_i64_array,
            )
        }
        crate::item::BodyRef::Decoded(crate::jir::Body::Vtable(_)) => {
            js::function::lower_vtable_verified(input)
        }
        crate::item::BodyRef::Decoded(crate::jir::Body::Function(_)) => {
            js::function::lower_func_with_flat_and_erased_facts(
                input,
                &build_func(input)?,
                LowerPassPlans {
                    pod_flat,
                    ..LowerPassPlans::default()
                },
                flat_i64_array,
                None,
            )
        }
        crate::item::BodyRef::EvictedFn(_) => Err(js::decline(
            crate::jir::decline::OpClass::Other,
            "cannot lower evicted function without pre-built VerifiedFunc",
        )),
    }
}

/// The front half of the function pipeline: the verified JIR-R [`VerifiedFunc<PreAbi>`] of
/// `input`'s body.
///
/// Split out from [`lower_func`] so the lane driver can hold every item's `Func` at once — which
/// is what a whole-program pass (`plan::abi_flat`) and a per-function one (`opt::optimize`) run
/// between the two halves. `lower_item` still runs both back to back.
pub fn build_func(input: &LowerInput<'_>) -> Result<VerifiedFunc<PreAbi>, Decline> {
    let Some(body) = input.body.as_decoded() else {
        return Err(js::decline(
            crate::jir::decline::OpClass::Other,
            "cannot build SSA Func from evicted function header",
        ));
    };
    let fold_runtime_checks =
        crate::opt::pass_config::PassConfig::from_opts(input.opts).fold_runtime_checks();
    ssa::build_with(
        body,
        input.origins,
        input.table,
        input.interns,
        fold_runtime_checks,
    )
}

/// The back half: `fuse::plan → structure::structure → js::function::lower` over a verified
/// [`VerifiedFunc`].
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "public lowering entrypoint preserved for unit tests without whole-program plans"
    )
)]
pub fn lower_func<S>(
    input: &LowerInput<'_>,
    func: &VerifiedFunc<S>,
) -> Result<LoweredItem, Decline> {
    lower_func_with_ascii(input, func, None)
}

/// [`lower_func`] carrying whole-program ASCII facts (`js-str=bytes`).
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "public lowering entrypoint preserved for ASCII unit tests"
    )
)]
pub fn lower_func_with_ascii<S>(
    input: &LowerInput<'_>,
    func: &VerifiedFunc<S>,
    ascii: Option<crate::analysis::ascii::FuncAsciiFacts<'_>>,
) -> Result<LoweredItem, Decline> {
    lower_func_with_plans(input, func, ascii, None)
}

/// Optional whole-program inter-procedural analysis plans threaded into Phase C lowering without
/// widening [`LowerInput`].
#[derive(Clone, Copy)]
pub struct LowerPassPlans<'a> {
    pub ascii: Option<crate::analysis::ascii::FuncAsciiFacts<'a>>,
    pub soa: Option<&'a crate::plan::soa_vec::SoaPlan>,
    pub pod_flat: Option<&'a crate::plan::pod_flat::PodFlatPlan>,
    pub rc_cell_ops: Option<&'a BTreeMap<JsName, crate::plan::rc_cell::RcCellInlineOp>>,
    pub map_inline_ops: Option<&'a BTreeMap<JsName, crate::lower::semantic_ops::map::MapInlineOp>>,
    pub native_map_iters: Option<&'a BTreeSet<mires_object::jir::TypeId>>,
    pub windowed_chunk_slice_params: Option<&'a BTreeMap<JsName, u64>>,
    pub has_int_to_ptr: bool,
    pub readonly_callees: Option<&'a std::sync::Arc<BTreeSet<JsName>>>,
    pub vtable_pics: Option<&'a js::unsize::VtablePicIndex>,
    pub bounds_facts: Option<&'a crate::analysis::arena::ProgramBoundsFacts>,
    /// Backing object carrying compressed S5 `OriginTable` bytes for on-demand cold lookups
    /// (zombies, `core::slice::align_to` casts, untracked `caller_location`) when `OriginPolicy::None`
    /// skipped eager S5 decoding.
    pub origin_object: Option<&'a mires_object::object::Object>,
}

impl Default for LowerPassPlans<'_> {
    fn default() -> Self {
        Self {
            ascii: None,
            soa: None,
            pod_flat: None,
            rc_cell_ops: None,
            map_inline_ops: None,
            native_map_iters: None,
            windowed_chunk_slice_params: None,
            has_int_to_ptr: true,
            readonly_callees: None,
            vtable_pics: None,
            bounds_facts: None,
            origin_object: None,
        }
    }
}

/// [`lower_func`] carrying whole-program ASCII facts and an optional SoA `Vec` plan.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "public lowering entrypoint preserved for unit tests without LowerPassPlans"
    )
)]
pub fn lower_func_with_plans<S>(
    input: &LowerInput<'_>,
    func: &VerifiedFunc<S>,
    ascii: Option<crate::analysis::ascii::FuncAsciiFacts<'_>>,
    soa: Option<&crate::plan::soa_vec::SoaPlan>,
) -> Result<LoweredItem, Decline> {
    lower_func_with_pass_plans(
        input,
        func,
        LowerPassPlans {
            ascii,
            soa,
            ..LowerPassPlans::default()
        },
    )
}

/// [`lower_func`] carrying the full set of Phase C whole-program lowering plans (ASCII, SoA,
/// inter-procedural windowed chunk slices, `has_int_to_ptr`, and read-only callees).
pub fn lower_func_with_pass_plans<S>(
    input: &LowerInput<'_>,
    func: &VerifiedFunc<S>,
    pass_plans: LowerPassPlans<'_>,
) -> Result<LoweredItem, Decline> {
    if let Some(crate::jir::semantic::BodySemantic::Standard(
        op @ (crate::jir::semantic::StandardOperation::F64FromStr
        | crate::jir::semantic::StandardOperation::F32FromStr),
    )) = input.body.semantic()
    {
        if let Some(lowered) = semantic_ops::num::lower_float_from_str(
            input,
            op == crate::jir::semantic::StandardOperation::F32FromStr,
        ) {
            return lowered;
        }
    }
    let plan = crate::profile::time("lower.fuse", || {
        fuse::plan_with_utf16_str(
            func,
            input.origins,
            input.table,
            input.interns,
            input.opts,
            input.heap.is_some_and(|h| h.utf16_str_enabled),
        )
    });
    let structured = crate::profile::time("lower.structure", || {
        structure::structure(func, &plan, input.table)
    })?;
    crate::profile::time("lower.js_emit", || {
        js::function::lower_with_pass_plans(input, func, &plan, structured.region, pass_plans)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lowering_decline_carries_a_code_the_lane_report_can_group_by() {
        use crate::jir::decline::{LowerDecline, OpClass};
        let decline = Decline::Lower(LowerDecline::Other {
            op: OpClass::Other,
            detail: "jir lowering not implemented".to_owned(),
        });
        assert_eq!(decline.code(), "lower.other");
        assert_eq!(decline.category(), "lower");
    }

    #[test]
    fn lowering_phase_active_abi_and_str_wire_repr_enforce_invariants() {
        use crate::plan::abi_flat::AbiPlan;

        let build = LoweringPhase::BuildOnly;
        assert!(!build.is_final());
        assert!(build.abi().is_none());
        assert!(build.spills().is_empty());
        assert!(build.bigints().is_none());

        let abi_plan = AbiPlan::default();
        let active = ActiveAbi::new(&abi_plan);
        assert!(active.target().is_none());
        assert_eq!(active.spills(), abi_plan.spill_names());

        let names = bigint::BigIntNames::allocate(&BTreeMap::new(), &[]).expect("prefix");
        let final_phase = LoweringPhase::Final {
            abi: Some(active),
            bigints: Some(&names),
        };
        assert!(final_phase.is_final());
        assert!(final_phase.abi().is_some());
        assert!(final_phase.bigints().is_some());

        assert_eq!(StrWireRepr::from_fat(false), StrWireRepr::Bytes);
        assert_eq!(StrWireRepr::from_fat(true), StrWireRepr::FatSlice);
        assert!(StrWireRepr::Bytes.is_bytes() && !StrWireRepr::Bytes.is_fat());
        assert!(!StrWireRepr::FatSlice.is_bytes() && StrWireRepr::FatSlice.is_fat());
    }
}
