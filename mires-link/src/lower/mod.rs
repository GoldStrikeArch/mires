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
use crate::jir::decline::{Decline, OpClass};
use crate::jir::repr::{AbiRewritten, FuncStage, PreAbi, VerifiedFunc};
use crate::jir::summary::ItemSummary;
use crate::jir::{Interns, ItemId, OriginTable, TypeTable};
use crate::jsast;
use crate::opts::Opts;

/// Whether a function carries a nested native container carrier inside an aggregate, requiring
/// `clone_expr` to handle native shapes at `OpKind::Copy`.
#[expect(
    clippy::struct_excessive_bools,
    reason = "four orthogonal public whole-program nested-carrier clone flags read and constructed directly across modules"
)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct NestedClone {
    pub map: bool,
    pub native_string: bool,
    pub native_vec: bool,
    pub rc_cell: bool,
}

impl NestedClone {
    /// Derives nested-container clone requirements from finalized whole-program heap and
    /// committed representation plans.
    #[must_use]
    pub fn from_plans(
        heap: &crate::analysis::heap::HeapPlan,
        repr: CommittedReprBundle<'_>,
    ) -> Self {
        Self {
            map: repr.has_native_map,
            native_string: heap.native_string_enabled(),
            native_vec: heap.native_vec_enabled(),
            rc_cell: repr.has_rc_cell,
        }
    }
}

/// Committed whole-program native container and reference-counted cell lowering plans projected
/// from [`crate::plan::native_types::ReprOutcome`].
#[derive(Clone, Copy, Debug, Default)]
pub struct CommittedReprBundle<'a> {
    /// Committed direct call-site inline lowerings for `rcfree` (`Rc`/`Arc`) and `cell_form`
    /// (`RefCell`).
    pub rc_cell_ops: Option<&'a BTreeMap<JsName, crate::plan::rc_cell::RcCellInlineOp>>,
    /// Committed direct call-site lowering metadata for `StdHashMap::entry` + `OccupiedEntry` /
    /// `VacantEntry` scalarization.
    pub(crate) map_inline_ops:
        Option<&'a BTreeMap<JsName, crate::lower::semantic_ops::map::MapInlineOp>>,
    /// Committed native map iterator/entry `TypeId`s cloned via `shallow_clone`.
    pub native_map_iters: Option<&'a BTreeSet<mires_object::jir::TypeId>>,
    /// Whole-program committed native map/set `TypeId`s so `value::clone_struct_inline` emits
    /// direct monomorphic clones (`value` vs `struct_clone(value)`) with zero runtime shape checks.
    pub(crate) committed_collections: Option<
        &'a BTreeMap<
            mires_object::jir::TypeId,
            crate::lower::semantic_ops::map::NativeCollectionKind,
        >,
    >,
    /// Whether any `HashMap`/`BTreeMap`/`HashSet`/`BTreeSet` type committed to a native carrier.
    pub has_native_map: bool,
    /// Whether any `Rc`/`Arc`/`RefCell` type committed to a native carrier.
    pub has_rc_cell: bool,
}

impl<'a> CommittedReprBundle<'a> {
    /// Empty representation bundle (no committed native maps or `Rc`/`Arc`/`RefCell` carriers).
    pub const EMPTY: Self = Self {
        rc_cell_ops: None,
        map_inline_ops: None,
        native_map_iters: None,
        committed_collections: None,
        has_native_map: false,
        has_rc_cell: false,
    };

    /// Projects the lowering-relevant committed plans out of a whole-program
    /// [`crate::plan::native_types::ReprOutcome`].
    #[must_use]
    pub fn from_outcome(outcome: &'a crate::plan::native_types::ReprOutcome) -> Self {
        Self {
            rc_cell_ops: (!outcome.rc_cell_ops.is_empty()).then_some(&outcome.rc_cell_ops),
            map_inline_ops: (!outcome.map_inline_ops.is_empty()).then_some(&outcome.map_inline_ops),
            native_map_iters: (!outcome.committed_iter_types.is_empty())
                .then_some(&outcome.committed_iter_types),
            committed_collections: Some(outcome.committed_collections()),
            has_native_map: outcome.has_native_map(),
            has_rc_cell: outcome.has_rc_cell(),
        }
    }
}

/// Immutable whole-program indexes, analyses, and committed representation plans shared across
/// function, static, and vtable lowering.
///
/// Embedded directly by reference in [`LowerInput`] and [`js::LowerEnv`] so every lowering path
/// (including `static` initializers) sees the exact same finalized heap, byte-view, SoA, flat,
/// and committed representation plans with zero `..default()` divergence.
#[derive(Clone, Copy)]
pub struct WholeProgramPlans<'a> {
    /// Host markers resolve closure bodies by semantic item identity.
    pub items: &'a js::host::ItemIndex,
    /// Host markers taking ownership of closures or futures must be able to drop them.
    pub drop_glue: &'a js::host::DropGlueIndex,
    /// Cold `assert_failed(index, len[, $loc]) -> !` helpers for intercepted `Vec` OOB checks.
    pub vec_oob_asserts: &'a js::host::VecOobAssertIndex,
    /// Unsizing needs the vtable for the concrete type and principal trait.
    pub vtables: &'a js::unsize::VtableIndex,
    /// Guarded 1..=4 target polymorphic inline caches by `dyn` principal trait (`ReleaseSpeed`).
    pub vtable_pics: &'a js::unsize::VtablePicIndex,
    /// Whole-program byte-view / lazy-proxy analysis plan (`MIRES-008`).
    pub byte_views: crate::analysis::byte_views::ByteViewPlan,
    /// Whole-program Tier A typed-heap, `_boxes`, `ptr_world`, and `Utf16StrPlan` plan.
    pub heap: &'a crate::analysis::heap::HeapPlan,
    /// Whole-program Structure-of-Arrays (SoA) plan for non-escaping `Vec<FlatStruct, Global>`.
    pub soa: Option<&'a crate::plan::soa_vec::SoaPlan>,
    /// Whole-program homogeneous-byte POD flattening plan (`Uint8Array` / `Int8Array` carriers).
    pub pod_flat: Option<&'a crate::plan::pod_flat::PodFlatPlan>,
    /// Whole-program flat interleaved `Int32Array(2 * N)` layout plan for `[u64; N]`/`[i64; N]`.
    pub flat_i64_array: Option<&'a crate::plan::flat_i64_array::FlatI64ArrayPlan>,
    /// Whole-program small fixed-array (`[T; 2..=4]`) scalarization and embedded struct field
    /// flattening plan (`FlatFieldsPlan`).
    pub flat_fields: Option<&'a crate::plan::flat_fields::FlatFieldsPlan>,
    /// Committed native map, `Rc`/`Arc`, and `RefCell` lowering plans.
    pub repr: CommittedReprBundle<'a>,
    /// Per-function bitmask (bits `0..64`) of `&[[E; N]]` / `&mut [[E; N]]` chunk-slice
    /// parameters proven safe to receive windowed `{ $b, $o, $l, $w: N }` records directly.
    pub windowed_chunk_slice_params: Option<&'a BTreeMap<JsName, u64>>,
    /// Whether any reachable code can forge a pointer from an integer (`>= 4096`), requiring
    /// `NativeStrFromVec` to resolve numeric raw pointers via `__rt.resolve_addr`.
    pub has_int_to_ptr: bool,
    /// Functions proven not to write through aliasing slice references (`post_opt`).
    pub readonly_callees: Option<&'a std::sync::Arc<BTreeSet<JsName>>>,
    /// Whole-program value-range bounds facts (`opt::range`).
    pub bounds_facts: Option<&'a crate::analysis::arena::ProgramBoundsFacts>,
    /// Whole-program ZST-erasure facts (`erased_cast_targets` + `non_arith_zst_erasers`).
    pub(crate) erased_cast_info: js::ErasedCastInfo<'a>,
    /// Whether this program links an unwinding panic runtime (`__rt.js_panic_error`), requiring
    /// emitted cleanup landing pads to bracket `Drop` execution with `__rt.unwind_enter` /
    /// `__rt.unwind_exit`.
    pub track_panic_unwind: bool,
}

/// Conservative default whole-program plans for SSA-only builds and standalone unit tests.
pub static DEFAULT_WHOLE_PROGRAM_PLANS: WholeProgramPlans<'static> = WholeProgramPlans {
    items: js::host::EMPTY_ITEMS,
    drop_glue: js::host::EMPTY_DROP_GLUE,
    vec_oob_asserts: js::host::EMPTY_VEC_OOB_ASSERTS,
    vtables: &js::unsize::EMPTY_VTABLES,
    vtable_pics: &js::unsize::EMPTY_VTABLE_PICS,
    byte_views: crate::analysis::byte_views::ByteViewPlan::DirectInline,
    heap: &crate::analysis::heap::DEFAULT_HEAP_PLAN,
    soa: None,
    pod_flat: None,
    flat_i64_array: None,
    flat_fields: None,
    repr: CommittedReprBundle::EMPTY,
    windowed_chunk_slice_params: None,
    has_int_to_ptr: true,
    readonly_callees: None,
    bounds_facts: None,
    erased_cast_info: js::ErasedCastInfo::Conservative,
    track_panic_unwind: false,
};

impl Default for WholeProgramPlans<'_> {
    fn default() -> Self {
        DEFAULT_WHOLE_PROGRAM_PLANS
    }
}

impl<'a> WholeProgramPlans<'a> {
    /// Active whole-program [`crate::analysis::heap::HeapPlan`].
    #[must_use]
    pub const fn heap(&self) -> &'a crate::analysis::heap::HeapPlan {
        self.heap
    }

    /// Whole-program connected-component pointer-world analysis, if attached to `heap`.
    #[must_use]
    pub fn ptr_world(&self) -> Option<&'a crate::analysis::ptr_world::PtrWorldPlan> {
        self.heap.ptr_world()
    }

    /// Whether whole-program lossless UTF-16 JS-string container lowering (`Utf16StrPlan`) is active.
    #[must_use]
    pub fn utf16_str_enabled(&self) -> bool {
        self.heap.utf16_str_enabled()
    }

    /// Derives [`NestedClone`] from `self.heap` and `self.repr`.
    #[must_use]
    pub fn nested_clone(&self) -> NestedClone {
        NestedClone::from_plans(self.heap, self.repr)
    }

    /// Resolves the authoritative [`crate::plan::vec_repr::VecTier`] for `vec_ty` (peeling
    /// transparent wrappers), enforcing `Baseline` -> `Soa` -> `Native` precedence.
    #[inline]
    #[must_use]
    pub fn vec_tier(
        &self,
        table: &crate::jir::TypeTable,
        vec_ty: crate::jir::TypeId,
    ) -> crate::plan::vec_repr::VecTier<'a> {
        crate::plan::vec_repr::VecTier::resolve(table, self.heap, self.soa, vec_ty)
    }

    /// Resolves the authoritative [`crate::plan::vec_repr::VecTier`] strictly for a direct
    /// (unpeeled) `alloc::vec::Vec<T, Global>`.
    #[inline]
    #[must_use]
    pub fn direct_vec_tier(
        &self,
        table: &crate::jir::TypeTable,
        ty: crate::jir::TypeId,
    ) -> crate::plan::vec_repr::VecTier<'a> {
        crate::plan::vec_repr::VecTier::resolve_direct(table, self.heap, self.soa, ty)
    }

    /// Resolves the full authoritative [`crate::plan::vec_repr::VecRepr`] for `vec_ty` (peeling
    /// transparent wrappers), including its [`crate::plan::vec_repr::NativeVecStorage`].
    #[inline]
    #[must_use]
    pub fn vec_repr(
        &self,
        table: &crate::jir::TypeTable,
        interns: &crate::jir::interns::Interns,
        vec_ty: crate::jir::TypeId,
    ) -> crate::plan::vec_repr::VecRepr<'a> {
        crate::plan::vec_repr::VecRepr::resolve(table, interns, self.heap, self.soa, vec_ty)
    }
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

/// Final-emission module bindings (`ActiveAbi` + optional hoisted `BigIntNames`) paired with
/// [`VerifiedFunc<AbiRewritten>`] for final function lowering.
#[derive(Clone, Copy, Debug, Default)]
pub struct FinalPhase<'a> {
    pub abi: Option<ActiveAbi<'a>>,
    pub bigints: Option<&'a bigint::BigIntNames>,
}

impl<'a> FinalPhase<'a> {
    #[must_use]
    pub const fn into_phase(self) -> LoweringPhase<'a> {
        LoweringPhase::Final {
            abi: self.abi,
            bigints: self.bigints,
        }
    }

    #[must_use]
    pub(crate) fn for_target(self, name: &JsName, item: ItemId) -> Self {
        Self {
            abi: self.abi.map(|abi| abi.for_target(name, item)),
            bigints: self.bigints,
        }
    }
}

impl<'a> From<FinalPhase<'a>> for LoweringPhase<'a> {
    fn from(value: FinalPhase<'a>) -> Self {
        value.into_phase()
    }
}

/// Lifecycle phase of a lowering invocation.
///
/// - [`Self::BuildOnly`]: SSA construction only (`build_func`); rejects JS emission.
/// - [`Self::SizeProbe`]: non-final JS lowering for cost probes and pre-ABI tests (generic over
///   `&VerifiedFunc<S>`).
/// - [`Self::Final`]: final module emission with optional [`ActiveAbi`] and module-level
///   [`bigint::BigIntNames`]; function emission requires `&VerifiedFunc<AbiRewritten>`.
#[derive(Clone, Copy, Debug)]
pub enum LoweringPhase<'a> {
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "explicit SSA-only phase token enforced by fail-closed checks and unit tests"
        )
    )]
    BuildOnly,
    SizeProbe,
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
    pub const fn is_build_only(self) -> bool {
        matches!(self, Self::BuildOnly)
    }

    #[must_use]
    pub const fn abi(self) -> Option<ActiveAbi<'a>> {
        match self {
            Self::BuildOnly | Self::SizeProbe => None,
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
            Self::BuildOnly | Self::SizeProbe => None,
        }
    }

    #[must_use]
    pub const fn hoists_bigints(self) -> bool {
        self.bigints().is_some()
    }

    #[must_use]
    pub const fn without_bigints(self) -> Self {
        match self {
            Self::Final { abi, .. } => Self::Final { abi, bigints: None },
            other => other,
        }
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn for_target(self, name: &JsName, item: ItemId) -> Self {
        match self {
            Self::Final { abi, bigints } => Self::Final {
                abi: abi.map(|abi| abi.for_target(name, item)),
                bigints,
            },
            other => other,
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
///
/// Phase-independent: pass `&LowerInput` to [`build_func`] for SSA construction, or pair it with
/// an explicit [`LoweringPhase`] / [`FinalPhase`] for JavaScript emission.
#[derive(Clone, Copy)]
pub struct LowerInput<'a> {
    /// The item's emitted JavaScript identifier — the name the declaration must bind.
    pub name: &'a JsName,
    pub summary: &'a ItemSummary,
    pub body: crate::item::BodyRef<'a>,
    /// Origins are positional and must match this revision of the body.
    pub origins: Option<&'a OriginTable>,
    /// Backing object carrying compressed S5 `OriginTable` bytes for on-demand cold lookups
    /// (zombies, `core::slice::align_to` casts, untracked `caller_location`) when `OriginPolicy::None`
    /// skipped eager S5 decoding.
    pub origin_object: Option<&'a mires_object::object::Object>,
    pub interns: &'a Interns,
    pub table: &'a TypeTable,
    pub opts: &'a Opts,
    /// Shared whole-program indexes, analyses, and committed representation plans.
    pub plans: &'a WholeProgramPlans<'a>,
    /// Retarget a private version's calls without changing the shared intern table.
    pub call_retargets: &'a CallRetargets,
    pub str_repr: StrWireRepr,
    /// Per-function ASCII provenance facts (absent under `FatSlice` or unoptimized builds).
    pub ascii: Option<crate::analysis::ascii::FuncAsciiFacts<'a>>,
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

/// Lowers a single JIR-S item (`static`, vtable, or standalone function) under `phase`.
///
/// Rejects [`LoweringPhase::BuildOnly`] and rejects ABI-active `Final` function lowering (call
/// [`lower_func_final`] with a [`VerifiedFunc<AbiRewritten>`] instead).
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "public lowering entrypoint preserved for unit tests"
    )
)]
pub fn lower_item(
    input: &LowerInput<'_>,
    phase: LoweringPhase<'_>,
) -> Result<LoweredItem, Decline> {
    lower_item_verified(input, phase).map(|out| out.item)
}

pub(crate) fn lower_item_verified(
    input: &LowerInput<'_>,
    phase: LoweringPhase<'_>,
) -> Result<js::function::LoweredOutput, Decline> {
    if phase.is_build_only() {
        return Err(js::decline(
            OpClass::Other,
            "cannot emit JavaScript in LoweringPhase::BuildOnly",
        ));
    }
    match input.body {
        crate::item::BodyRef::Decoded(crate::jir::Body::Static(_)) => {
            js::function::lower_static(input, phase)
        }
        crate::item::BodyRef::Decoded(crate::jir::Body::Vtable(_)) => {
            js::function::lower_vtable(input, phase)
        }
        crate::item::BodyRef::Decoded(crate::jir::Body::Function(_)) => match phase {
            LoweringPhase::BuildOnly => Err(js::decline(
                OpClass::Other,
                "cannot emit JavaScript in LoweringPhase::BuildOnly",
            )),
            LoweringPhase::SizeProbe => {
                let func = build_func(input)?;
                js::function::lower_probe_verified(input, &func)
            }
            LoweringPhase::Final { abi: None, bigints } => {
                let func = build_func(input)?.into_abi_rewritten_unchanged();
                js::function::lower_final_verified(input, &func, FinalPhase { abi: None, bigints })
            }
            LoweringPhase::Final { abi: Some(_), .. } => Err(js::decline(
                OpClass::Other,
                "ABI-active Final function lowering requires VerifiedFunc<AbiRewritten> via lower_func_final",
            )),
        },
        crate::item::BodyRef::EvictedFn(_) => Err(js::decline(
            OpClass::Other,
            "cannot lower evicted function without pre-built VerifiedFunc",
        )),
    }
}

pub fn build_func(input: &LowerInput<'_>) -> Result<VerifiedFunc<PreAbi>, Decline> {
    let Some(body) = input.body.as_decoded() else {
        return Err(js::decline(
            OpClass::Other,
            "cannot build SSA Func from evicted function header",
        ));
    };
    let fold_runtime_checks =
        crate::opt::pass_config::PassConfig::from_opts(input.opts).fold_runtime_checks();
    let func = ssa::build_with(
        body,
        input.origins,
        input.table,
        input.interns,
        fold_runtime_checks,
    )?;
    Ok(crate::opt::emi::maybe_mutate(
        func,
        input.name.as_str(),
        input.table,
        input.interns,
    ))
}

/// Lowers a verified post-ABI function ([`VerifiedFunc<AbiRewritten>`]) for final module emission.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "public stage-bound final lowering entrypoint used by tests and external callers"
    )
)]
pub fn lower_func_final(
    input: &LowerInput<'_>,
    func: &VerifiedFunc<AbiRewritten>,
    phase: FinalPhase<'_>,
) -> Result<LoweredItem, Decline> {
    lower_func_final_verified(input, func, phase).map(|out| out.item)
}

pub(crate) fn lower_func_final_verified(
    input: &LowerInput<'_>,
    func: &VerifiedFunc<AbiRewritten>,
    phase: FinalPhase<'_>,
) -> Result<js::function::LoweredOutput, Decline> {
    js::function::lower_final_verified(input, func, phase)
}

/// Lowers a verified function at any stage (`PreAbi`, `AbiRewritten`, `AnyStage`) in
/// [`LoweringPhase::SizeProbe`] mode (no module-level BigInt hoisting, no ABI spills, no source maps).
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "public stage-generic probe lowering entrypoint used by cost probes and tests"
    )
)]
pub fn lower_func_probe<S: FuncStage>(
    input: &LowerInput<'_>,
    func: &VerifiedFunc<S>,
) -> Result<LoweredItem, Decline> {
    js::function::lower_probe_verified(input, func).map(|out| out.item)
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
        assert!(build.is_build_only());
        assert!(!build.is_final());
        assert!(build.abi().is_none());
        assert!(build.spills().is_empty());
        assert!(build.bigints().is_none());

        let probe = LoweringPhase::SizeProbe;
        assert!(!probe.is_build_only());
        assert!(!probe.is_final());
        assert!(probe.abi().is_none());
        assert!(probe.spills().is_empty());
        assert!(probe.bigints().is_none());

        let abi_plan = AbiPlan::default();
        let active = ActiveAbi::new(&abi_plan);
        assert!(active.target().is_none());
        assert_eq!(active.spills(), abi_plan.spill_names());

        let names = bigint::BigIntNames::allocate(&BTreeMap::new(), &[]).expect("prefix");
        let final_phase = FinalPhase {
            abi: Some(active),
            bigints: Some(&names),
        }
        .into_phase();
        assert!(final_phase.is_final());
        assert!(final_phase.abi().is_some());
        assert!(final_phase.bigints().is_some());
        assert!(final_phase.hoists_bigints());
        assert!(!final_phase.without_bigints().hoists_bigints());
        assert!(final_phase.without_bigints().abi().is_some());

        let repr = CommittedReprBundle {
            has_native_map: true,
            has_rc_cell: true,
            ..CommittedReprBundle::EMPTY
        };
        let plans = WholeProgramPlans {
            repr,
            ..WholeProgramPlans::default()
        };
        assert!(plans.nested_clone().map);
        assert!(plans.nested_clone().rc_cell);
        assert!(!plans.utf16_str_enabled());
        assert!(plans.ptr_world().is_none());

        assert_eq!(StrWireRepr::from_fat(false), StrWireRepr::Bytes);
        assert_eq!(StrWireRepr::from_fat(true), StrWireRepr::FatSlice);
        assert!(StrWireRepr::Bytes.is_bytes() && !StrWireRepr::Bytes.is_fat());
        assert!(!StrWireRepr::FatSlice.is_bytes() && StrWireRepr::FatSlice.is_fat());
        assert!(StrWireRepr::HostUtf16.is_host_utf16() && StrWireRepr::HostUtf16.is_js_string());
    }
}
