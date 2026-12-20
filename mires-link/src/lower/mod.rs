//! The full lowering path produces declarations for the linker to validate and print.
//! Functions can be built separately so whole-program passes see their callers and
//! callees together. Statics and vtables lower directly from their JIR-S trees.
//!
//! Return a [`Decline`] for unsupported input. The driver owns retries and diagnostics.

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

/// Resolve the target signature and the spill names from the same ABI plan.
#[derive(Clone, Copy, Debug)]
pub struct ActiveAbi<'a> {
    plan: &'a crate::plan::abi_flat::AbiPlan,
    target: Option<&'a crate::plan::abi_flat::FlatSig>,
}

impl<'a> ActiveAbi<'a> {
    #[must_use]
    pub const fn new(plan: &'a crate::plan::abi_flat::AbiPlan) -> Self {
        Self { plan, target: None }
    }

    #[must_use]
    pub(crate) fn for_target(self, name: &JsName, item: ItemId) -> Self {
        Self {
            plan: self.plan,
            target: self.plan.target_signature(name, item),
        }
    }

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

    #[must_use]
    pub const fn plan(self) -> &'a crate::plan::abi_flat::AbiPlan {
        self.plan
    }

    /// Returns the allocated spill register names, register 1 first.
    #[must_use]
    pub fn spills(self) -> &'a [JsName] {
        self.plan.spill_names()
    }

    #[must_use]
    pub(crate) const fn target(self) -> Option<&'a crate::plan::abi_flat::FlatSig> {
        self.target
    }

    #[must_use]
    pub fn sentinel_err_name(self) -> Option<&'a JsName> {
        self.plan.sentinel_err_name()
    }
}

/// Only final emission can rely on module-level bindings and allocated ABI spills.
#[derive(Clone, Copy, Debug)]
pub enum LoweringPhase<'a> {
    BuildOnly,
    Final {
        abi: Option<ActiveAbi<'a>>,
        bigints: Option<&'a bigint::BigIntNames>,
    },
}

impl<'a> LoweringPhase<'a> {
    #[must_use]
    pub const fn is_final(self) -> bool {
        matches!(self, Self::Final { .. })
    }

    #[must_use]
    pub const fn abi(self) -> Option<ActiveAbi<'a>> {
        match self {
            Self::BuildOnly => None,
            Self::Final { abi, .. } => abi,
        }
    }

    #[must_use]
    pub fn spills(self) -> &'a [JsName] {
        self.abi().map_or(&[], ActiveAbi::spills)
    }

    #[must_use]
    pub const fn bigints(self) -> Option<&'a bigint::BigIntNames> {
        match self {
            Self::Final { bigints, .. } => bigints,
            Self::BuildOnly => None,
        }
    }
}

/// Byte strings and host text both use JS strings, but only the former preserve UTF-8 offsets.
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
    #[must_use]
    pub const fn from_fat(fat_str: bool) -> Self {
        if fat_str {
            Self::FatSlice
        } else {
            Self::Bytes
        }
    }

    #[must_use]
    pub const fn is_bytes(self) -> bool {
        matches!(self, Self::Bytes)
    }

    #[must_use]
    pub const fn is_fat(self) -> bool {
        matches!(self, Self::FatSlice)
    }

    #[must_use]
    pub const fn is_host_utf16(self) -> bool {
        matches!(self, Self::HostUtf16)
    }

    #[must_use]
    pub const fn is_js_string(self) -> bool {
        matches!(self, Self::Bytes | Self::HostUtf16)
    }
}

/// Resolve interned IDs against the tables belonging to this body's object.
#[derive(Clone, Copy)]
pub struct LowerInput<'a> {
    /// The item's emitted JavaScript identifier — the name the declaration must bind.
    pub name: &'a JsName,
    pub summary: &'a ItemSummary,
    pub body: crate::item::BodyRef<'a>,
    /// Origins are positional and must match this revision of the body.
    pub origins: Option<&'a OriginTable>,
    pub interns: &'a Interns,
    pub table: &'a TypeTable,
    pub opts: &'a Opts,
    /// Host markers resolve closure bodies by semantic item identity.
    pub items: &'a js::host::ItemIndex,
    /// Host markers taking ownership of closures or futures must be able to drop them.
    pub drop_glue: &'a js::host::DropGlueIndex,
    /// Unsizing needs the vtable for the concrete type and principal trait.
    pub vtables: &'a js::unsize::VtableIndex,
    pub phase: LoweringPhase<'a>,
    /// Retarget a private version's calls without changing the shared intern table.
    pub call_retargets: &'a CallRetargets,
    pub byte_views: crate::analysis::byte_views::ByteViewPlan,
    pub heap: Option<&'a crate::analysis::heap::HeapPlan>,
    pub nested_clone: NestedClone,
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
    /// Free identifiers excluding the declaration's own name. Missing references can
    /// cause a later reachability walk to discard live items.
    pub refs: BTreeSet<JsName>,
    /// Emitted JavaScript name to the Rust name behind it, for the source map's `names` table.
    pub names: Vec<(String, String)>,
    /// Where the item was declared, which is the location its first line maps to. `None` for a
    /// synthesized item and whenever source maps are off.
    pub loc: Option<jsast::Loc>,
    /// `None` preserves the existing TypeScript signature.
    pub dts: Option<crate::dts::Dts>,
    /// Report only unsupported operations that survive lowering.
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
