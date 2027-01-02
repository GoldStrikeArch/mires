//! Lowers eligible universal flat `NativeVec` (`alloc::vec::Vec<T, Global>`) calls and invokes
//! into explicit typed OSSA [`OpKind::NativeVec`] / [`CallLikeThrowingOpKind::NativeVec`]
//! operations under [`CarrierCommit::allowing(Carrier::NativeVec)`].
//!
//! Runs after whole-program representation and layout plans (`HeapPlan`, `SoaPlan`, `PodFlatPlan`,
//! `FlatI64ArrayPlan`, `FlatFieldsPlan`, `Utf16StrPlan`, `rc_cell_ops`, `map_inline_ops`,
//! `DropGlueIndex`, and `AbiPlan`) are final, immediately before the Phase C SSA optimization
//! pipeline so GVN, LICM, DCE, PEA, `copy_elide`, and expression fusion optimize explicit
//! `NativeVec` operations directly, with an O(1)-guarded fallback in `lower::js::function` for
//! `dev`, `SizeProbe`, and standalone unit tests.
//!
//! Soundness invariants:
//! - Only [`VecRepr::Native`] vectors are lowered; [`VecRepr::Baseline`] and [`VecRepr::Soa`]
//!   calls remain untouched as `Call`/`Invoke`.
//! - Direct callees with flattened ABI signatures in `AbiPlan` are skipped.
//! - Value-local `Utf16Str` vs `TypedArray(U16)` overrides are resolved lazily per function via
//!   [`analyze_func_utf16_chains_with_native_string`] identically to JS lowering.
//! - Every fail-closed precondition of `emit/native_vec` is checked up front so committed
//!   [`NativeVecOp`]s never need to fall back to the original Rust `Call`/`Invoke`.
//! - `meta.drop_is_noop` is `true` strictly when element drop has zero observable side effects;
//!   any element drop that executes destructors or refcount decrements sets `drop_is_noop = false`.
//! - `RTerm::Invoke` lowering handles both infallible (`!nv_op.may_unwind()` -> plain op +
//!   `RTerm::Goto(normal)`) and throwing (`nv_op.may_unwind()` -> in-place
//!   `CallLikeThrowingOpKind::NativeVec`) operations. Plain rewrites are always applied in reverse
//!   `op_idx` order before invoke rewrites so prepending `ConstTree::Unit` at index `0` of a
//!   private `normal.block` never shifts any plain rewrite index.

use std::collections::BTreeSet;

use mires_jir_ssa::repr::{
    CallLikeThrowingOpKind, Carrier, CarrierCommit, Func, FuncMut, FuncStage, InvokeOp,
    NativeVecAction, NativeVecMeta, NativeVecOp, NativeVecStorage, Op, OpKind, RBlockId, RCallee,
    RTerm, ValueId, VerifiedFunc,
};
use mires_jsast::jsast;
use mires_object::index_vec::IndexVec;
use mires_object::item::JsName;
use mires_object::jir::interns::Interns;
use mires_object::jir::origin::OriginId;
use mires_object::jir::semantic::{CallSemantic, ConstTree, StandardOperation};
use mires_object::jir::types::{
    AdtKind, AllocatorIdentity, BoundaryKind, EnumRepr, EnumTagLayout, FieldIdx, FieldKey,
    IntWidth, PinnedBoundary, PointerForm, RepresentationCandidate, SpecializedEnumRepr, TypeId,
    TypeKind, TypeTable, TypeofTag, VariantDescriptor, VariantIdx, WireEnumRepr,
};

use crate::analysis::heap::{
    global_vec_elem_ty, is_trivial_copy_primitive_vec_elem, ta_zero_is_numeric_zero,
    ty_effectively_needs_drop_for_heap,
};
use crate::analysis::utf16_str::{
    analyze_func_utf16_chains_with_native_string, is_u16_box_slice_ty, is_u16_rc_slice_ty,
    is_u16_shared_slice_ref, is_u16_vec_ty, Utf16FuncChains,
};
use crate::jir::decline::{Decline, LowerDecline, OpClass};
use crate::lower::js::byte_layout_union::byte_layout_union_size_table;
use crate::lower::js::call::native_rc::is_intrusive_native_rc_pointee_in_plans;
use crate::lower::js::host::ItemEntry;
use crate::lower::js::host_box::HostBoxStreamlineKey;
use crate::lower::js::value;
use crate::lower::WholeProgramPlans;
use crate::plan::abi_flat::AbiPlan;
use crate::plan::flat_fields::FlatFieldsEntry;
use crate::plan::vec_repr::{VecRepr, VecTier};

/// Fast read-only scan checking whether `func` contains any candidate `Vec<T, Global>` standard
/// call/invoke that [`lower_native_vec`] may lower into [`OpKind::NativeVec`].
pub(crate) fn has_any_candidate_op(func: &Func) -> bool {
    for block in &func.blocks {
        for op in block.all_ops() {
            if let OpKind::Call {
                semantic: CallSemantic::Standard(std_op),
                ..
            } = &op.kind
            {
                if is_candidate_std_op(*std_op) {
                    return true;
                }
            }
        }
    }
    false
}

/// Lowers eligible universal flat `NativeVec` plain calls and invokes in `func` into verified
/// [`OpKind::NativeVec`] / [`CallLikeThrowingOpKind::NativeVec`] operations.
///
/// Exits in O(1) when `plans.heap.native_vec_enabled()` is false and in a single read-only scan
/// without allocation or re-verification when `func` contains no eligible operations.
pub(crate) fn lower_native_vec<S: FuncStage>(
    func: VerifiedFunc<S>,
    table: &TypeTable,
    interns: &Interns,
    plans: &WholeProgramPlans<'_>,
    abi: Option<&AbiPlan>,
) -> Result<VerifiedFunc<S>, Decline> {
    if !plans.heap.native_vec_enabled() {
        return Ok(func);
    }
    let raw = func.as_func();
    if !has_any_candidate_op(raw) {
        return Ok(func);
    }
    let plan = build_rewrite_plan(raw, table, interns, plans, abi);
    if plan.is_empty() {
        return Ok(func);
    }
    commit_rewrite_plan(func, interns, plan)
}

/// Like [`lower_native_vec`], but borrows `func` and only clones when at least one eligible
/// operation will be rewritten (avoiding clones in `dev`/`SizeProbe` for functions whose only
/// `Vec` calls are `Baseline`/`Soa`/ineligible).
pub(crate) fn lower_native_vec_borrowed<S: FuncStage>(
    func: &VerifiedFunc<S>,
    table: &TypeTable,
    interns: &Interns,
    plans: &WholeProgramPlans<'_>,
    abi: Option<&AbiPlan>,
) -> Result<Option<VerifiedFunc<S>>, Decline> {
    if !plans.heap.native_vec_enabled() {
        return Ok(None);
    }
    let raw = func.as_func();
    if !has_any_candidate_op(raw) {
        return Ok(None);
    }
    let plan = build_rewrite_plan(raw, table, interns, plans, abi);
    if plan.is_empty() {
        return Ok(None);
    }
    commit_rewrite_plan(func.clone(), interns, plan).map(Some)
}

fn commit_rewrite_plan<S: FuncStage>(
    func: VerifiedFunc<S>,
    interns: &Interns,
    plan: RewritePlan,
) -> Result<VerifiedFunc<S>, Decline> {
    let (verified, (), _dirty) = func
        .try_commit_carriers_with_interns(
            interns,
            CarrierCommit::allowing(Carrier::NativeVec),
            |fm| apply_func_rewrites(fm, plan),
        )
        .map_err(|err| {
            Decline::Lower(LowerDecline::Other {
                op: OpClass::Region,
                detail: format!("opt/native_vec_lower: {err}"),
            })
        })?;
    Ok(verified)
}

#[inline]
fn is_candidate_std_op(op: StandardOperation) -> bool {
    op.is_native_vec()
        || matches!(
            op,
            StandardOperation::VecAsSlice
                | StandardOperation::VecResize
                | StandardOperation::VecLen
                | StandardOperation::VecIsEmpty
                | StandardOperation::VecCapacity
                | StandardOperation::VecShrinkToFit
                | StandardOperation::VecClear
                | StandardOperation::VecTruncate
                | StandardOperation::VecRemove
                | StandardOperation::VecSwapRemove
                | StandardOperation::VecInsert
                | StandardOperation::VecSplitOff
                | StandardOperation::VecExtendFromSlice
                | StandardOperation::VecAppend
                | StandardOperation::VecClone
                | StandardOperation::VecFromElem
                | StandardOperation::SliceToVec
        )
}

#[inline]
fn is_effect_only_candidate_std_op(op: StandardOperation) -> bool {
    matches!(
        op,
        StandardOperation::NativeVecReserve
            | StandardOperation::NativeVecReserveExact
            | StandardOperation::NativeVecShrinkTo
            | StandardOperation::NativeVecGrowOne
            | StandardOperation::NativeVecPush
            | StandardOperation::VecResize
            | StandardOperation::VecShrinkToFit
            | StandardOperation::VecClear
            | StandardOperation::VecTruncate
            | StandardOperation::VecInsert
            | StandardOperation::VecExtendFromSlice
            | StandardOperation::VecAppend
    )
}

fn needs_use_counts(func: &Func) -> bool {
    for block in &func.blocks {
        for op in block.all_ops() {
            if op.result.is_some() {
                if let OpKind::Call {
                    semantic: CallSemantic::Standard(std_op),
                    ..
                } = &op.kind
                {
                    if is_effect_only_candidate_std_op(*std_op) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

fn count_value_uses(func: &Func) -> IndexVec<ValueId, u32> {
    let mut uses = IndexVec::from_elem(0u32, func.values.len());
    for block in &func.blocks {
        for op in block.all_ops() {
            op.kind.for_each_use(|v| {
                if let Some(slot) = uses.get_mut(v) {
                    *slot = slot.saturating_add(1);
                }
            });
        }
        block.term.for_each_use(|v| {
            if let Some(slot) = uses.get_mut(v) {
                *slot = slot.saturating_add(1);
            }
        });
    }
    uses
}

fn build_plain_def_map(func: &Func) -> IndexVec<ValueId, Option<(RBlockId, usize)>> {
    let mut defs = IndexVec::from_elem(None, func.values.len());
    for (block_id, block) in func.blocks.iter_enumerated() {
        for (op_idx, op) in block.plain_ops.iter().enumerate() {
            if let Some(res) = op.result {
                if let Some(slot) = defs.get_mut(res) {
                    *slot = Some((block_id, op_idx));
                }
            }
        }
    }
    defs
}

struct LowerPlanCtx<'a> {
    func: &'a Func,
    table: &'a TypeTable,
    interns: &'a Interns,
    plans: &'a WholeProgramPlans<'a>,
    abi: Option<&'a AbiPlan>,
    use_counts: Option<IndexVec<ValueId, u32>>,
    utf16_chains: Option<Utf16FuncChains>,
    def_map: Option<IndexVec<ValueId, Option<(RBlockId, usize)>>>,
    committed_rcfree: Option<BTreeSet<TypeId>>,
}

impl<'a> LowerPlanCtx<'a> {
    fn utf16_chains(&mut self) -> &Utf16FuncChains {
        let func = self.func;
        let table = self.table;
        let interns = self.interns;
        let native_string_enabled = self.plans.heap.native_string_enabled();
        self.utf16_chains.get_or_insert_with(|| {
            analyze_func_utf16_chains_with_native_string(
                func,
                table,
                interns,
                native_string_enabled,
            )
        })
    }

    fn is_typed_array_u16_vec_op(&mut self, op: &Op, args: &[ValueId]) -> bool {
        let ta = &self.utf16_chains().typed_array_u16_values;
        if ta.is_empty() {
            return false;
        }
        op.result.is_some_and(|r| ta.contains(&r)) || args.first().is_some_and(|a| ta.contains(a))
    }

    fn plain_def_of(&mut self, v: ValueId) -> Option<&'a Op> {
        let func = self.func;
        let defs = self
            .def_map
            .get_or_insert_with(|| build_plain_def_map(func));
        let (block_id, op_idx) = defs.get(v).copied().flatten()?;
        func.blocks[block_id].plain_ops.get(op_idx)
    }

    fn committed_rcfree(&mut self) -> &BTreeSet<TypeId> {
        let table = self.table;
        let plans = self.plans;
        self.committed_rcfree
            .get_or_insert_with(|| committed_rcfree_types_from_plans(table, plans))
    }
}

#[derive(Clone, Copy)]
enum ResultPlan {
    /// Action produces a value (`produces_value() == true`) and keeps `op.result`.
    Keep(ValueId),
    /// Action is effect-only (`produces_value() == false`) and original `op.result` was `None`.
    None,
    /// Action is effect-only; original `op.result` was `Some(v)` with zero uses and will be dropped
    /// (requiring [`crate::opt::dce::cleanup::compact_values`]).
    DropUnused,
    /// Action is effect-only; original `op.result` was a used baseline unit `()` value that will
    /// be materialized as `OpKind::Const(ConstTree::Unit)`.
    MaterializeUnit(ValueId),
}

struct PlainRewrite {
    block: RBlockId,
    op_idx: usize,
    origin: OriginId,
    result: ResultPlan,
    nv_op: NativeVecOp,
}

struct InvokeRewrite {
    block: RBlockId,
    origin: OriginId,
    result: ResultPlan,
    nv_op: NativeVecOp,
}

#[derive(Default)]
struct RewritePlan {
    plain: Vec<PlainRewrite>,
    invokes: Vec<InvokeRewrite>,
    needs_compact: bool,
}

impl RewritePlan {
    #[inline]
    fn is_empty(&self) -> bool {
        self.plain.is_empty() && self.invokes.is_empty()
    }
}

fn build_rewrite_plan(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    plans: &WholeProgramPlans<'_>,
    abi: Option<&AbiPlan>,
) -> RewritePlan {
    let use_counts = needs_use_counts(func).then(|| count_value_uses(func));
    let mut ctx = LowerPlanCtx {
        func,
        table,
        interns,
        plans,
        abi,
        use_counts,
        utf16_chains: None,
        def_map: None,
        committed_rcfree: None,
    };
    plan_func_rewrites(&mut ctx)
}

fn plan_func_rewrites(ctx: &mut LowerPlanCtx<'_>) -> RewritePlan {
    let mut plan = RewritePlan::default();
    let func = ctx.func;
    for (block_id, block) in func.blocks.iter_enumerated() {
        for (op_idx, op) in block.plain_ops.iter().enumerate() {
            if let Some((nv_op, result)) = plan_op_rewrite(ctx, op) {
                if matches!(result, ResultPlan::DropUnused) {
                    plan.needs_compact = true;
                }
                plan.plain.push(PlainRewrite {
                    block: block_id,
                    op_idx,
                    origin: op.origin,
                    result,
                    nv_op,
                });
            }
        }
        if let RTerm::Invoke { op, .. } = &block.term {
            let invoke_as_op = op.as_op();
            if let Some((nv_op, result)) = plan_op_rewrite(ctx, invoke_as_op) {
                if matches!(result, ResultPlan::DropUnused) {
                    plan.needs_compact = true;
                }
                plan.invokes.push(InvokeRewrite {
                    block: block_id,
                    origin: invoke_as_op.origin,
                    result,
                    nv_op,
                });
            }
        }
    }
    plan
}

fn apply_func_rewrites(fm: &mut FuncMut<'_>, plan: RewritePlan) {
    // 1. Apply all plain-op rewrites FIRST (in reverse order within each block) so:
    //    (a) inserting a trailing `ConstTree::Unit` never shifts earlier `op_idx` entries in the
    //        same block, and
    //    (b) subsequent throwing `Invoke` rewrites prepending `ConstTree::Unit` at index `0` of
    //        `normal.block` can never shift any planned `plain` `op_idx`.
    for rw in plan.plain.into_iter().rev() {
        let new_op = Op {
            result: match rw.result {
                ResultPlan::Keep(v) => Some(v),
                ResultPlan::None | ResultPlan::DropUnused | ResultPlan::MaterializeUnit(_) => None,
            },
            origin: rw.origin,
            kind: OpKind::NativeVec(Box::new(rw.nv_op)),
        };
        let ops = fm.plain_ops_mut(rw.block);
        ops[rw.op_idx] = new_op;
        if let ResultPlan::MaterializeUnit(unit_val) = rw.result {
            ops.insert(
                rw.op_idx + 1,
                Op {
                    result: Some(unit_val),
                    origin: rw.origin,
                    kind: OpKind::Const(ConstTree::Unit),
                },
            );
        }
    }

    // 2. Apply all `RTerm::Invoke` rewrites AFTER plain rewrites.
    //    - Infallible ops (`!may_unwind()`) move onto `rw.block.plain_ops` and prune `Invoke` to
    //      `RTerm::Goto(normal)`.
    //    - Throwing ops (`may_unwind()`) rewrite `Invoke` in place to
    //      `CallLikeThrowingOpKind::NativeVec`; `MaterializeUnit(v)` prepends `ConstTree::Unit`
    //      at index 0 of `normal.block` (safe because `VerifiedFunc` guarantees `normal.block` is
    //      distinct from `rw.block` and has `rw.block` as its sole predecessor).
    for rw in plan.invokes {
        let new_result = match rw.result {
            ResultPlan::Keep(v) => Some(v),
            ResultPlan::None | ResultPlan::DropUnused | ResultPlan::MaterializeUnit(_) => None,
        };
        if !rw.nv_op.may_unwind() {
            let term = std::mem::replace(fm.term_mut(rw.block), RTerm::Unreachable);
            let RTerm::Invoke { normal, .. } = term else {
                unreachable!("planned Invoke rewrite must target an RTerm::Invoke block");
            };
            let ops = fm.plain_ops_mut(rw.block);
            ops.push(Op {
                result: new_result,
                origin: rw.origin,
                kind: OpKind::NativeVec(Box::new(rw.nv_op)),
            });
            if let ResultPlan::MaterializeUnit(unit_val) = rw.result {
                ops.push(Op {
                    result: Some(unit_val),
                    origin: rw.origin,
                    kind: OpKind::Const(ConstTree::Unit),
                });
            }
            *fm.term_mut(rw.block) = RTerm::Goto(normal);
        } else {
            let normal_block = {
                let RTerm::Invoke { op, normal, .. } = fm.term_mut(rw.block) else {
                    unreachable!("planned Invoke rewrite must target an RTerm::Invoke block");
                };
                **op = InvokeOp::call_like(
                    new_result,
                    rw.origin,
                    CallLikeThrowingOpKind::NativeVec(Box::new(rw.nv_op)),
                );
                normal.block
            };
            if let ResultPlan::MaterializeUnit(unit_val) = rw.result {
                fm.plain_ops_mut(normal_block).insert(
                    0,
                    Op {
                        result: Some(unit_val),
                        origin: rw.origin,
                        kind: OpKind::Const(ConstTree::Unit),
                    },
                );
            }
        }
    }

    if plan.needs_compact {
        crate::opt::dce::cleanup::compact_values(fm.raw_mut());
    }
}

#[derive(Clone, Copy)]
struct ResolvedVec {
    vec_ty: TypeId,
    elem_ty: TypeId,
    peeled_elem: TypeId,
    base_storage: NativeVecStorage,
    storage: NativeVecStorage,
}

fn plan_op_rewrite(ctx: &mut LowerPlanCtx<'_>, op: &Op) -> Option<(NativeVecOp, ResultPlan)> {
    let OpKind::Call {
        callee,
        args,
        semantic: CallSemantic::Standard(std_op),
        ..
    } = &op.kind
    else {
        return None;
    };
    if !is_candidate_std_op(*std_op) {
        return None;
    }

    // Match `call/mod.rs` flat-ABI guard: never intercept a direct callee whose physical signature
    // was rewritten by `AbiPlan`.
    if let RCallee::Direct { item, .. } = callee {
        if ctx
            .abi
            .and_then(|abi| abi.call_signature(*item))
            .is_some_and(|sig| sig.result.is_some() || sig.params.iter().any(Option::is_some))
        {
            return None;
        }
        // Preserve `#[track_caller]` / `#[panic_handler]` cold OOB assert routing (`vec_oob_asserts`)
        // handled by `call/native_vec.rs::vec_oob_panic_stmt`: lowering to `OpKind::NativeVec`
        // discards the original callee `ItemId` and `CallerLocation`.
        if matches!(
            *std_op,
            StandardOperation::VecRemove
                | StandardOperation::VecSwapRemove
                | StandardOperation::VecInsert
                | StandardOperation::VecSplitOff
        ) && ctx.plans.vec_oob_asserts.contains_key(item)
        {
            return None;
        }
    }

    let raw_vec_ty = resolve_vec_target_ty(ctx, op, *std_op, args)?;
    let VecRepr::Native {
        vec_ty,
        elem_ty,
        storage: base_storage,
    } = VecRepr::resolve(
        ctx.table,
        ctx.interns,
        ctx.plans.heap,
        ctx.plans.soa,
        raw_vec_ty,
    )
    else {
        return None;
    };

    // `StandardOperation::VecCapacity` is intercepted exclusively for `Utf16Str`-eligible
    // `Vec<u16>` under active `Utf16StrPlan`; all other `Vec::capacity` calls lower via
    // `NativeVecCapacity`.
    if *std_op == StandardOperation::VecCapacity
        && !(ctx.plans.utf16_str_enabled() && matches!(base_storage, NativeVecStorage::Utf16Str))
    {
        return None;
    }

    let storage = if matches!(base_storage, NativeVecStorage::Utf16Str)
        && ctx.is_typed_array_u16_vec_op(op, args)
    {
        base_storage.with_u16_typed_array_override()
    } else {
        base_storage
    };
    let resolved = ResolvedVec {
        vec_ty,
        elem_ty,
        peeled_elem: ctx.table.peeled(elem_ty),
        base_storage,
        storage,
    };

    let (action, drop_is_noop) = extract_action_and_drop(ctx, op, *std_op, args, resolved)?;
    let result_plan = plan_op_result(ctx, op.result, &action)?;

    let nv_op = NativeVecOp {
        meta: NativeVecMeta {
            vec_ty,
            elem_ty,
            storage,
            drop_is_noop,
        },
        action,
    };
    Some((nv_op, result_plan))
}

fn resolve_vec_target_ty(
    ctx: &LowerPlanCtx<'_>,
    op: &Op,
    std_op: StandardOperation,
    args: &[ValueId],
) -> Option<TypeId> {
    match std_op {
        StandardOperation::NativeVecNew
        | StandardOperation::NativeVecWithCapacity
        | StandardOperation::NativeVecFromElemZeroed
        | StandardOperation::NativeVecFromArray
        | StandardOperation::NativeVecFromRawParts
        | StandardOperation::VecFromElem
        | StandardOperation::SliceToVec => Some(ctx.func.values.get(op.result?)?.ty),
        StandardOperation::NativeVecIntoBoxedSlice => {
            let [v0] = args else { return None };
            Some(ctx.func.values.get(*v0)?.ty)
        }
        _ => {
            let &v0 = args.first()?;
            ref_pointee_of_val(ctx.func, ctx.table, v0)
        }
    }
}

fn extract_action_and_drop(
    ctx: &mut LowerPlanCtx<'_>,
    op: &Op,
    std_op: StandardOperation,
    args: &[ValueId],
    v: ResolvedVec,
) -> Option<(NativeVecAction, bool)> {
    if std_op.is_native_vec()
        || matches!(
            std_op,
            StandardOperation::VecAsSlice | StandardOperation::VecCapacity
        )
    {
        extract_core_action(ctx, op, std_op, args, v)
    } else {
        extract_method_action(ctx, std_op, args, v)
    }
}

fn extract_core_action(
    ctx: &mut LowerPlanCtx<'_>,
    op: &Op,
    std_op: StandardOperation,
    args: &[ValueId],
    v: ResolvedVec,
) -> Option<(NativeVecAction, bool)> {
    match std_op {
        StandardOperation::NativeVecNew => {
            if !args.is_empty() {
                return None;
            }
            Some((
                NativeVecAction::New,
                elem_drop_is_noop(ctx, v.storage, v.elem_ty, v.peeled_elem),
            ))
        }
        StandardOperation::NativeVecWithCapacity => {
            let [cap] = args else { return None };
            Some((
                NativeVecAction::WithCapacity { cap: *cap },
                elem_drop_is_noop(ctx, v.storage, v.elem_ty, v.peeled_elem),
            ))
        }
        StandardOperation::NativeVecFromElemZeroed => {
            let [len] = args else { return None };
            let zero_ok = match v.storage {
                NativeVecStorage::Zst | NativeVecStorage::Utf16Str => true,
                NativeVecStorage::TypedArray(_) => {
                    ta_zero_is_numeric_zero(ctx.table, ctx.interns, v.elem_ty)
                        || has_zero_value_for_plans(ctx.table, ctx.interns, ctx.plans, v.elem_ty)
                }
                NativeVecStorage::JsArray { .. } => {
                    has_zero_value_for_plans(ctx.table, ctx.interns, ctx.plans, v.elem_ty)
                }
            };
            if !zero_ok {
                return None;
            }
            Some((
                NativeVecAction::FromElemZeroed { len: *len },
                elem_drop_is_noop(ctx, v.storage, v.elem_ty, v.peeled_elem),
            ))
        }
        StandardOperation::NativeVecFromArray => {
            let [array] = args else { return None };
            let arr_ty = ctx.func.values.get(*array)?.ty;
            let TypeKind::Array { element, .. } =
                ctx.table.get(ctx.table.peeled(arr_ty)).map(|d| &d.kind)?
            else {
                return None;
            };
            if ctx.table.peeled(*element) != v.peeled_elem {
                return None;
            }
            Some((
                NativeVecAction::FromArray { array: *array },
                elem_drop_is_noop(ctx, v.storage, v.elem_ty, v.peeled_elem),
            ))
        }
        StandardOperation::NativeVecFromRawParts => {
            let [ptr, len, cap] = args else { return None };
            Some((
                NativeVecAction::FromRawParts {
                    ptr: *ptr,
                    len: *len,
                    cap: *cap,
                },
                elem_drop_is_noop(ctx, v.storage, v.elem_ty, v.peeled_elem),
            ))
        }
        StandardOperation::NativeVecCapacity | StandardOperation::VecCapacity => {
            let [vec] = args else { return None };
            Some((
                NativeVecAction::Capacity { vec: *vec },
                elem_drop_is_noop(ctx, v.storage, v.elem_ty, v.peeled_elem),
            ))
        }
        StandardOperation::NativeVecAsPtr => {
            let [vec] = args else { return None };
            Some((
                NativeVecAction::AsPtr { vec: *vec },
                elem_drop_is_noop(ctx, v.storage, v.elem_ty, v.peeled_elem),
            ))
        }
        StandardOperation::NativeVecAsMutPtr => {
            let [vec] = args else { return None };
            Some((
                NativeVecAction::AsMutPtr { vec: *vec },
                elem_drop_is_noop(ctx, v.storage, v.elem_ty, v.peeled_elem),
            ))
        }
        StandardOperation::NativeVecAsSlice | StandardOperation::VecAsSlice => {
            let [vec] = args else { return None };
            Some((
                NativeVecAction::AsSlice { vec: *vec },
                elem_drop_is_noop(ctx, v.storage, v.elem_ty, v.peeled_elem),
            ))
        }
        StandardOperation::NativeVecAsMutSlice => {
            let [vec] = args else { return None };
            Some((
                NativeVecAction::AsMutSlice { vec: *vec },
                elem_drop_is_noop(ctx, v.storage, v.elem_ty, v.peeled_elem),
            ))
        }
        StandardOperation::NativeVecReserve
        | StandardOperation::NativeVecReserveExact
        | StandardOperation::NativeVecTryReserve
        | StandardOperation::NativeVecTryReserveExact => {
            let [vec, used_len, additional] = args else {
                return None;
            };
            let action = match std_op {
                StandardOperation::NativeVecReserve => NativeVecAction::Reserve {
                    vec: *vec,
                    used_len: *used_len,
                    additional: *additional,
                },
                StandardOperation::NativeVecReserveExact => NativeVecAction::ReserveExact {
                    vec: *vec,
                    used_len: *used_len,
                    additional: *additional,
                },
                StandardOperation::NativeVecTryReserve => NativeVecAction::TryReserve {
                    vec: *vec,
                    used_len: *used_len,
                    additional: *additional,
                },
                StandardOperation::NativeVecTryReserveExact => NativeVecAction::TryReserveExact {
                    vec: *vec,
                    used_len: *used_len,
                    additional: *additional,
                },
                _ => unreachable!("matched above"),
            };
            Some((
                action,
                elem_drop_is_noop(ctx, v.storage, v.elem_ty, v.peeled_elem),
            ))
        }
        StandardOperation::NativeVecShrinkTo | StandardOperation::NativeVecTryShrinkTo => {
            let [vec, target_cap] = args else { return None };
            let action = if std_op == StandardOperation::NativeVecShrinkTo {
                NativeVecAction::ShrinkTo {
                    vec: *vec,
                    target_cap: *target_cap,
                }
            } else {
                NativeVecAction::TryShrinkTo {
                    vec: *vec,
                    target_cap: *target_cap,
                }
            };
            Some((
                action,
                elem_drop_is_noop(ctx, v.storage, v.elem_ty, v.peeled_elem),
            ))
        }
        StandardOperation::NativeVecGrowOne => {
            let [vec] = args else { return None };
            Some((
                NativeVecAction::GrowOne { vec: *vec },
                elem_drop_is_noop(ctx, v.storage, v.elem_ty, v.peeled_elem),
            ))
        }
        StandardOperation::NativeVecPush => {
            let [vec, elem] = args else { return None };
            let elem_drop = classify_vec_elem_drop(ctx, v.storage, v.elem_ty, v.peeled_elem);
            // ZST push under `panic=unwind` needs the element drop glue on capacity overflow.
            if matches!(v.storage, NativeVecStorage::Zst)
                && ctx.plans.track_panic_unwind
                && matches!(elem_drop, ElemDropClass::Unavailable)
            {
                return None;
            }
            Some((
                NativeVecAction::Push {
                    vec: *vec,
                    elem: *elem,
                },
                matches!(elem_drop, ElemDropClass::Noop),
            ))
        }
        StandardOperation::NativeVecPushMut => {
            let [vec, elem] = args else { return None };
            let res = op.result?;
            let elem_drop = classify_vec_elem_drop(ctx, v.storage, v.elem_ty, v.peeled_elem);
            match v.storage {
                NativeVecStorage::Zst => {
                    if ctx.plans.track_panic_unwind
                        && matches!(elem_drop, ElemDropClass::Unavailable)
                    {
                        return None;
                    }
                }
                NativeVecStorage::Utf16Str => {
                    // Preserves `emit/native_vec`'s explicit `Utf16Str` decline if still reachable.
                }
                NativeVecStorage::TypedArray(_) | NativeVecStorage::JsArray { .. } => {
                    let ret_ty = ctx.func.values.get(res)?.ty;
                    if !matches!(
                        ctx.table.pointer_form(ret_ty),
                        Some(PointerForm::Thin | PointerForm::Slot)
                    ) {
                        return None;
                    }
                }
            }
            Some((
                NativeVecAction::PushMut {
                    vec: *vec,
                    elem: *elem,
                },
                matches!(elem_drop, ElemDropClass::Noop),
            ))
        }
        StandardOperation::NativeVecPop => {
            let [vec] = args else { return None };
            let res = op.result?;
            let ret_ty = ctx.func.values.get(res)?.ty;
            if !can_lower_pop_result(ctx.table, ctx.interns, ret_ty) {
                return None;
            }
            Some((
                NativeVecAction::Pop { vec: *vec },
                elem_drop_is_noop(ctx, v.storage, v.elem_ty, v.peeled_elem),
            ))
        }
        StandardOperation::NativeVecIntoBoxedSlice => {
            let [vec] = args else { return None };
            let arg_ty = ctx.func.values.get(*vec)?.ty;
            if ctx.table.peeled(arg_ty) != v.vec_ty {
                return None;
            }
            Some((
                NativeVecAction::IntoBoxedSlice { vec: *vec },
                elem_drop_is_noop(ctx, v.storage, v.elem_ty, v.peeled_elem),
            ))
        }
        _ => None,
    }
}

fn extract_method_action(
    ctx: &mut LowerPlanCtx<'_>,
    std_op: StandardOperation,
    args: &[ValueId],
    v: ResolvedVec,
) -> Option<(NativeVecAction, bool)> {
    match std_op {
        StandardOperation::VecLen => {
            let [vec] = args else { return None };
            Some((
                NativeVecAction::Len { vec: *vec },
                elem_drop_is_noop(ctx, v.storage, v.elem_ty, v.peeled_elem),
            ))
        }
        StandardOperation::VecIsEmpty => {
            let [vec] = args else { return None };
            Some((
                NativeVecAction::IsEmpty { vec: *vec },
                elem_drop_is_noop(ctx, v.storage, v.elem_ty, v.peeled_elem),
            ))
        }
        StandardOperation::VecShrinkToFit => {
            let [vec] = args else { return None };
            Some((
                NativeVecAction::ShrinkToFit { vec: *vec },
                elem_drop_is_noop(ctx, v.storage, v.elem_ty, v.peeled_elem),
            ))
        }
        StandardOperation::VecClear | StandardOperation::VecTruncate => {
            let action = if std_op == StandardOperation::VecClear {
                let [vec] = args else { return None };
                NativeVecAction::Clear { vec: *vec }
            } else {
                let [vec, new_len] = args else { return None };
                NativeVecAction::Truncate {
                    vec: *vec,
                    new_len: *new_len,
                }
            };
            if matches!(v.storage, NativeVecStorage::Utf16Str) {
                return Some((action, true));
            }
            let elem_drop = classify_vec_elem_drop(ctx, v.storage, v.elem_ty, v.peeled_elem);
            if matches!(elem_drop, ElemDropClass::Unavailable) {
                return None;
            }
            Some((action, matches!(elem_drop, ElemDropClass::Noop)))
        }
        StandardOperation::VecRemove | StandardOperation::VecSwapRemove => {
            let [vec, index] = args else { return None };
            if matches!(v.storage, NativeVecStorage::Utf16Str) {
                return None;
            }
            let action = if std_op == StandardOperation::VecRemove {
                NativeVecAction::Remove {
                    vec: *vec,
                    index: *index,
                }
            } else {
                NativeVecAction::SwapRemove {
                    vec: *vec,
                    index: *index,
                }
            };
            Some((
                action,
                elem_drop_is_noop(ctx, v.storage, v.elem_ty, v.peeled_elem),
            ))
        }
        StandardOperation::VecInsert => {
            let [vec, index, elem] = args else {
                return None;
            };
            if matches!(v.storage, NativeVecStorage::Utf16Str) {
                return None;
            }
            let elem_drop = classify_vec_elem_drop(ctx, v.storage, v.elem_ty, v.peeled_elem);
            if ctx.plans.track_panic_unwind && matches!(elem_drop, ElemDropClass::Unavailable) {
                return None;
            }
            Some((
                NativeVecAction::Insert {
                    vec: *vec,
                    index: *index,
                    elem: *elem,
                },
                matches!(elem_drop, ElemDropClass::Noop),
            ))
        }
        StandardOperation::VecSplitOff => {
            let [vec, at] = args else { return None };
            if matches!(v.storage, NativeVecStorage::Utf16Str) {
                return None;
            }
            Some((
                NativeVecAction::SplitOff { vec: *vec, at: *at },
                elem_drop_is_noop(ctx, v.storage, v.elem_ty, v.peeled_elem),
            ))
        }
        StandardOperation::VecExtendFromSlice => {
            let [vec, slice] = args else { return None };
            if !slice_arg_matches_elem(ctx.func, ctx.table, *slice, v.peeled_elem) {
                return None;
            }
            if !matches!(v.base_storage, NativeVecStorage::Utf16Str) {
                if matches!(v.storage, NativeVecStorage::Zst) {
                    return None;
                }
                if !can_fast_clone_vec_elem(ctx, v.storage, v.elem_ty) {
                    return None;
                }
            }
            Some((
                NativeVecAction::ExtendFromSlice {
                    vec: *vec,
                    slice: *slice,
                },
                elem_drop_is_noop(ctx, v.storage, v.elem_ty, v.peeled_elem),
            ))
        }
        StandardOperation::VecAppend => {
            let [dst, src] = args else { return None };
            if matches!(v.storage, NativeVecStorage::Utf16Str) {
                return None;
            }
            let src_pt = ref_pointee_of_val(ctx.func, ctx.table, *src)?;
            if ctx.table.peeled(src_pt) != v.vec_ty {
                return None;
            }
            // Under active `Utf16StrPlan`, never mix a `Utf16Str` `src` with a `TypedArray(U16)` `dst`.
            if matches!(v.base_storage, NativeVecStorage::Utf16Str)
                && !ctx.utf16_chains().typed_array_u16_values.contains(src)
            {
                return None;
            }
            Some((
                NativeVecAction::Append {
                    dst: *dst,
                    src: *src,
                },
                elem_drop_is_noop(ctx, v.storage, v.elem_ty, v.peeled_elem),
            ))
        }
        StandardOperation::VecClone => {
            let [vec] = args else { return None };
            if matches!(v.storage, NativeVecStorage::Zst) {
                return None;
            }
            if !matches!(v.storage, NativeVecStorage::Utf16Str)
                && !can_fast_clone_vec_elem(ctx, v.storage, v.elem_ty)
            {
                return None;
            }
            Some((
                NativeVecAction::Clone { vec: *vec },
                elem_drop_is_noop(ctx, v.storage, v.elem_ty, v.peeled_elem),
            ))
        }
        StandardOperation::VecFromElem => {
            extract_from_elem_action(ctx, args, v.elem_ty, v.peeled_elem, v.storage)
        }
        StandardOperation::SliceToVec => {
            let [slice] = args else { return None };
            if matches!(v.base_storage, NativeVecStorage::Utf16Str) {
                if !matches!(v.storage, NativeVecStorage::Utf16Str) {
                    return None;
                }
                let slice_ty = ctx.func.values.get(*slice)?.ty;
                if !is_u16_shared_slice_ref(ctx.table, slice_ty) {
                    return None;
                }
            } else {
                if matches!(v.storage, NativeVecStorage::Zst) {
                    return None;
                }
                if !can_fast_clone_vec_elem(ctx, v.storage, v.elem_ty) {
                    return None;
                }
                if !slice_arg_matches_elem(ctx.func, ctx.table, *slice, v.peeled_elem) {
                    return None;
                }
            }
            Some((
                NativeVecAction::SliceToVec { slice: *slice },
                elem_drop_is_noop(ctx, v.storage, v.elem_ty, v.peeled_elem),
            ))
        }
        StandardOperation::VecResize => {
            extract_resize_action(ctx, args, v.elem_ty, v.peeled_elem, v.storage)
        }
        _ => None,
    }
}

fn extract_from_elem_action(
    ctx: &mut LowerPlanCtx<'_>,
    args: &[ValueId],
    elem_ty: TypeId,
    peeled_elem: TypeId,
    storage: NativeVecStorage,
) -> Option<(NativeVecAction, bool)> {
    let (elem, len) = match args {
        [e, n] => (*e, *n),
        [e, n, alloc]
            if ctx
                .func
                .values
                .get(*alloc)
                .is_some_and(|def| ctx.table.is_zst(def.ty)) =>
        {
            (*e, *n)
        }
        _ => return None,
    };
    let elem_arg_ty = ctx.func.values.get(elem)?.ty;
    if ctx.table.peeled(elem_arg_ty) != peeled_elem {
        return None;
    }
    match storage {
        NativeVecStorage::Utf16Str => return None,
        NativeVecStorage::Zst => {
            if ctx.table.get(elem_ty).is_none_or(|d| d.layout.needs_drop()) {
                return None;
            }
        }
        NativeVecStorage::TypedArray(_) => {}
        NativeVecStorage::JsArray {
            tracked,
            needs_drop,
            ..
        } => {
            let const_immut = is_const_immutable_vec_fill_val(ctx, elem, peeled_elem, tracked);
            if !const_immut
                && (tracked
                    || needs_drop
                    || ctx.table.is_indirect(peeled_elem)
                    || ctx.table.needs_clone(elem_ty)
                    || ctx.table.get(elem_ty).is_none_or(|d| d.layout.needs_drop()))
            {
                return None;
            }
        }
    }
    let drop_is_noop = elem_drop_is_noop(ctx, storage, elem_ty, peeled_elem);
    Some((NativeVecAction::FromElem { elem, len }, drop_is_noop))
}

fn extract_resize_action(
    ctx: &mut LowerPlanCtx<'_>,
    args: &[ValueId],
    elem_ty: TypeId,
    peeled_elem: TypeId,
    storage: NativeVecStorage,
) -> Option<(NativeVecAction, bool)> {
    let [vec, new_len, fill] = args else {
        return None;
    };
    let elem_desc = ctx.table.get(elem_ty)?;
    let drop_is_noop = match storage {
        NativeVecStorage::Zst => return None,
        NativeVecStorage::Utf16Str | NativeVecStorage::TypedArray(_) => true,
        NativeVecStorage::JsArray {
            tracked,
            needs_drop,
            ..
        } => {
            let fill_ok = is_const_immutable_vec_fill_val(ctx, *fill, peeled_elem, tracked)
                || is_copy_primitive_js_array_resize_elem(
                    ctx.table,
                    elem_desc,
                    peeled_elem,
                    tracked,
                    needs_drop,
                )
                || can_fast_clone_vec_elem(ctx, storage, elem_ty);
            if !fill_ok {
                return None;
            }
            if needs_drop {
                let elem_drop = classify_vec_elem_drop(ctx, storage, elem_ty, peeled_elem);
                if matches!(elem_drop, ElemDropClass::Unavailable) {
                    return None;
                }
                matches!(elem_drop, ElemDropClass::Noop)
            } else {
                true
            }
        }
    };
    Some((
        NativeVecAction::Resize {
            vec: *vec,
            new_len: *new_len,
            fill: *fill,
        },
        drop_is_noop,
    ))
}

fn is_copy_primitive_js_array_resize_elem(
    table: &TypeTable,
    elem_desc: &mires_object::jir::types::TypeDescriptor,
    peeled_elem: TypeId,
    tracked: bool,
    needs_drop: bool,
) -> bool {
    !tracked
        && !needs_drop
        && !elem_desc.js.is_indirect
        && !elem_desc.js.needs_clone
        && table.get(peeled_elem).is_some_and(|pdesc| {
            table.is_primitive_enum(peeled_elem)
                || matches!(
                    table.enum_repr(peeled_elem),
                    Some(EnumRepr::Specialized(
                        SpecializedEnumRepr::ZeroNicheU32 { .. }
                            | SpecializedEnumRepr::TaggedInt(_)
                    ))
                )
                || matches!(
                    pdesc.kind,
                    TypeKind::Bool | TypeKind::Char | TypeKind::Float(_) | TypeKind::Integer { .. }
                )
        })
}

fn plan_op_result(
    ctx: &LowerPlanCtx<'_>,
    result: Option<ValueId>,
    action: &NativeVecAction,
) -> Option<ResultPlan> {
    if action.produces_value() {
        let res = result?;
        match action {
            NativeVecAction::IsEmpty { .. }
            | NativeVecAction::TryReserve { .. }
            | NativeVecAction::TryReserveExact { .. }
            | NativeVecAction::TryShrinkTo { .. }
                if !value_is_bool(ctx.func, ctx.table, res) =>
            {
                return None;
            }
            NativeVecAction::Len { .. } | NativeVecAction::Capacity { .. }
                if !value_is_usize(ctx.func, ctx.table, res) =>
            {
                return None;
            }
            _ => {}
        }
        Some(ResultPlan::Keep(res))
    } else {
        match result {
            None => Some(ResultPlan::None),
            Some(res) => {
                let uses = ctx.use_counts.as_ref()?.get(res).copied().unwrap_or(0);
                if uses == 0 {
                    Some(ResultPlan::DropUnused)
                } else if is_baseline_unit_value(ctx.func, ctx.table, res) {
                    Some(ResultPlan::MaterializeUnit(res))
                } else {
                    None
                }
            }
        }
    }
}

fn ref_pointee_of_val(func: &Func, table: &TypeTable, val: ValueId) -> Option<TypeId> {
    let val_ty = func.values.get(val)?.ty;
    let peeled = table.peeled(val_ty);
    if !matches!(
        table.get(peeled).map(|d| &d.kind),
        Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. })
    ) {
        return None;
    }
    value::pointee_of(table, val_ty)
}

fn slice_arg_matches_elem(
    func: &Func,
    table: &TypeTable,
    slice_val: ValueId,
    peeled_elem: TypeId,
) -> bool {
    let Some(slice_ty) = func.values.get(slice_val).map(|d| d.ty) else {
        return false;
    };
    let Some(slice_pt) = value::pointee_of(table, slice_ty) else {
        return false;
    };
    matches!(
        table.get(table.peeled(slice_pt)).map(|d| &d.kind),
        Some(TypeKind::Slice(s_elem)) if table.peeled(*s_elem) == peeled_elem
    )
}

fn value_is_bool(func: &Func, table: &TypeTable, val: ValueId) -> bool {
    let Some(def) = func.values.get(val) else {
        return false;
    };
    matches!(
        table.get(table.peeled(def.ty)).map(|d| &d.kind),
        Some(TypeKind::Bool)
    )
}

fn value_is_usize(func: &Func, table: &TypeTable, val: ValueId) -> bool {
    let Some(def) = func.values.get(val) else {
        return false;
    };
    matches!(
        table.get(table.peeled(def.ty)).map(|d| &d.kind),
        Some(TypeKind::Integer {
            signed: false,
            width: IntWidth::W32 | IntWidth::W64,
        })
    )
}

fn is_baseline_unit_value(func: &Func, table: &TypeTable, val: ValueId) -> bool {
    let Some(def) = func.values.get(val) else {
        return false;
    };
    def.carrier == Carrier::Baseline
        && matches!(
            table.get(table.peeled(def.ty)).map(|d| &d.kind),
            Some(TypeKind::Tuple(elems)) if elems.is_empty()
        )
}

fn can_lower_pop_result(table: &TypeTable, interns: &Interns, ret_ty: TypeId) -> bool {
    let peeled_ret = table.peeled(ret_ty);
    let Some(TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    }) = table.get(peeled_ret).map(|d| &d.kind)
    else {
        return false;
    };
    let mut none_idx = None;
    let mut some_info = None;
    for (i, var) in variants.iter().enumerate() {
        if var.fields.is_empty() {
            none_idx = Some(i as u32);
        } else if var.fields.len() == 1 {
            some_info = Some((i as u32, var.fields[FieldIdx(0)].key));
        }
    }
    let (Some(none_idx), Some((some_idx, some_key))) = (none_idx, some_info) else {
        return false;
    };
    if value::enum_value(table, interns, ret_ty, none_idx, Vec::new()).is_none() {
        return false;
    }
    let some_fields = match value::key_name(interns, some_key) {
        Some(k) => vec![(k, jsast::undefined())],
        None => Vec::new(),
    };
    value::enum_value(table, interns, ret_ty, some_idx, some_fields).is_some()
}

// ── Element drop classification (pure read-only mirror of `call/native_vec.rs`) ──────────────────

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ElemDropClass {
    /// Element drop has zero observable side effects (never executes destructors or refcount writes).
    Noop,
    /// Element drop is supported via direct drop glue or inline `rc_counted` / `NativeRc` drop.
    Active,
    /// Element needs dropping, but no drop glue / inline path is available under `plans`.
    Unavailable,
}

fn elem_drop_is_noop(
    ctx: &mut LowerPlanCtx<'_>,
    storage: NativeVecStorage,
    elem_ty: TypeId,
    peeled_elem: TypeId,
) -> bool {
    matches!(
        classify_vec_elem_drop(ctx, storage, elem_ty, peeled_elem),
        ElemDropClass::Noop
    )
}

fn classify_vec_elem_drop(
    ctx: &mut LowerPlanCtx<'_>,
    storage: NativeVecStorage,
    elem_ty: TypeId,
    peeled_elem: TypeId,
) -> ElemDropClass {
    if matches!(
        storage,
        NativeVecStorage::TypedArray(_) | NativeVecStorage::Utf16Str
    ) {
        return ElemDropClass::Noop;
    }
    if elem_is_coinductively_drop_free(ctx, elem_ty) {
        return ElemDropClass::Noop;
    }
    if matches!(storage, NativeVecStorage::JsArray { .. }) && !ctx.table.is_indirect(elem_ty) {
        if has_fast_vec_rc_drop_elem(ctx, elem_ty) {
            return ElemDropClass::Active;
        }
        if has_fast_vec_native_rc_drop_elem(ctx, elem_ty) {
            return ElemDropClass::Active;
        }
    }
    let glue = ctx.plans.drop_glue.get(&elem_ty).or_else(|| {
        (peeled_elem != elem_ty && is_drop_preserving_transparent(ctx.table, elem_ty, peeled_elem))
            .then(|| ctx.plans.drop_glue.get(&peeled_elem))
            .flatten()
    });
    if let Some(glue) = glue {
        return if is_known_noop_drop_glue(ctx.plans, glue) {
            ElemDropClass::Noop
        } else {
            ElemDropClass::Active
        };
    }
    if matches!(storage, NativeVecStorage::JsArray { .. }) && !ctx.table.is_indirect(elem_ty) {
        if let Some(payload_ty) = null_niche_option_payload_ty(ctx.table, elem_ty) {
            if let Some(p_glue) = ctx.plans.drop_glue.get(&payload_ty) {
                return if is_known_noop_drop_glue(ctx.plans, p_glue) {
                    ElemDropClass::Noop
                } else {
                    ElemDropClass::Active
                };
            }
        }
    }
    ElemDropClass::Unavailable
}

fn elem_is_coinductively_drop_free(ctx: &mut LowerPlanCtx<'_>, elem_ty: TypeId) -> bool {
    if !needs_observable_drop(ctx, elem_ty) {
        return true;
    }
    let heap = ctx.plans.heap;
    let no_vec_heap;
    let effective_heap = if heap.non_rc_raw_alloc_reachable() && heap.native_vec_enabled() {
        no_vec_heap = heap.without_native_vec();
        &no_vec_heap
    } else {
        heap
    };
    let table = ctx.table;
    let committed_rcfree = ctx.committed_rcfree();
    let mut visited = BTreeSet::new();
    let mut work = vec![elem_ty];
    while let Some(cur) = work.pop() {
        if !visited.insert(cur) {
            continue;
        }
        let Some(desc) = table.get(cur) else {
            return false;
        };
        if !desc.layout.needs_drop()
            || (!committed_rcfree.is_empty()
                && (committed_rcfree.contains(&cur)
                    || committed_rcfree.contains(&table.peeled(cur))))
        {
            continue;
        }
        if desc.candidate() == RepresentationCandidate::String {
            if !effective_heap.native_string_enabled() {
                return false;
            }
            continue;
        }
        if desc.candidate() == RepresentationCandidate::Vec {
            if desc.allocator() == AllocatorIdentity::Global
                && effective_heap.is_native_vec_ty(table, cur)
            {
                let TypeKind::Adt { args, .. } = &desc.kind else {
                    return false;
                };
                let Some(&inner) = args.first() else {
                    return false;
                };
                work.push(inner);
                continue;
            }
            return false;
        }
        if desc.layout.has_own_drop() {
            return false;
        }
        match &desc.kind {
            TypeKind::Tuple(elems) if !elems.is_empty() => work.extend(elems.iter().copied()),
            TypeKind::Array { element, .. } | TypeKind::Slice(element) => work.push(*element),
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } if !fields.is_empty() => work.extend(fields.iter().map(|f| f.ty)),
            TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } if variants.iter().any(|v| !v.fields.is_empty()) => {
                for v in variants {
                    work.extend(v.fields.iter().map(|f| f.ty));
                }
            }
            TypeKind::Closure { upvars, .. } if !upvars.is_empty() => {
                work.extend(upvars.iter().copied());
            }
            _ => return false,
        }
    }
    true
}

fn needs_observable_drop(ctx: &mut LowerPlanCtx<'_>, ty: TypeId) -> bool {
    let table = ctx.table;
    if !table.get(ty).is_some_and(|desc| desc.layout.needs_drop()) {
        return false;
    }
    let plans = ctx.plans;
    let heap = plans.heap;
    let no_vec_heap;
    let effective_heap = if heap.non_rc_raw_alloc_reachable() && heap.native_vec_enabled() {
        no_vec_heap = heap.without_native_vec();
        &no_vec_heap
    } else {
        heap
    };
    let empty_rcfree = BTreeSet::new();
    let committed_rcfree = if plans.repr.rc_cell_ops.is_some() {
        ctx.committed_rcfree()
    } else {
        &empty_rcfree
    };
    if !ty_effectively_needs_drop_for_heap(table, ty, effective_heap, committed_rcfree) {
        return false;
    }
    let committed_collections = plans.repr.committed_collections;
    let utf16_enabled = plans.utf16_str_enabled();
    let has_extra_native_vec = heap.native_vec_enabled() && !effective_heap.native_vec_enabled();
    if committed_collections.is_none_or(std::collections::BTreeMap::is_empty)
        && !utf16_enabled
        && !has_extra_native_vec
    {
        return true;
    }
    let mut visited = BTreeSet::new();
    let mut work = vec![ty];
    while let Some(cur) = work.pop() {
        if !visited.insert(cur) {
            continue;
        }
        if !ty_effectively_needs_drop_for_heap(table, cur, effective_heap, committed_rcfree) {
            continue;
        }
        if utf16_enabled
            && (is_u16_vec_ty(table, cur)
                || is_u16_box_slice_ty(table, cur)
                || is_u16_rc_slice_ty(table, cur))
        {
            continue;
        }
        let peeled = table.peeled(cur);
        if let Some(kind) =
            committed_collections.and_then(|cols| cols.get(&cur).or_else(|| cols.get(&peeled)))
        {
            let Some(TypeKind::Adt { args, .. }) = table.get(peeled).map(|d| &d.kind) else {
                return true;
            };
            let checked_args = match kind {
                crate::lower::semantic_ops::map::NativeCollectionKind::BTreeMap
                | crate::lower::semantic_ops::map::NativeCollectionKind::StdHashMap
                | crate::lower::semantic_ops::map::NativeCollectionKind::HostHashMap => {
                    if args.len() < 2 {
                        return true;
                    }
                    &args[..2]
                }
                crate::lower::semantic_ops::map::NativeCollectionKind::StdHashSet => {
                    if args.is_empty() {
                        return true;
                    }
                    &args[..1]
                }
            };
            work.extend(checked_args.iter().copied());
            continue;
        }
        let Some(desc) = table.get(cur) else {
            return true;
        };
        if heap.native_vec_enabled()
            && desc.candidate() == RepresentationCandidate::Vec
            && desc.allocator() == AllocatorIdentity::Global
        {
            if let Some(elem) = global_vec_elem_ty(table, peeled) {
                work.push(elem);
                continue;
            }
        }
        if desc.layout.has_own_drop() {
            return true;
        }
        match &desc.kind {
            TypeKind::Tuple(elems) if !elems.is_empty() => work.extend(elems.iter().copied()),
            TypeKind::Array { element, .. } | TypeKind::Slice(element) => work.push(*element),
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } if !fields.is_empty() => work.extend(fields.iter().map(|f| f.ty)),
            TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } if variants.iter().any(|v| !v.fields.is_empty()) => {
                for v in variants {
                    work.extend(v.fields.iter().map(|f| f.ty));
                }
            }
            TypeKind::Closure { upvars, .. } if !upvars.is_empty() => {
                work.extend(upvars.iter().copied());
            }
            _ => return true,
        }
    }
    false
}

fn is_drop_preserving_transparent(table: &TypeTable, elem_ty: TypeId, peeled_elem: TypeId) -> bool {
    let mut cur = elem_ty;
    for _ in 0..16 {
        if cur == peeled_elem {
            return true;
        }
        let Some(desc) = table.get(cur) else {
            return false;
        };
        if desc.layout.has_own_drop() {
            return false;
        }
        let Some(trans) = desc.js.transparent else {
            return false;
        };
        if trans.ty == cur {
            return false;
        }
        match &desc.kind {
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                for (idx, f) in fields.iter().enumerate() {
                    if idx as u32 != trans.field.0
                        && table.get(f.ty).is_none_or(|d| d.layout.needs_drop())
                    {
                        return false;
                    }
                }
            }
            TypeKind::Tuple(elems) => {
                for (idx, &f_ty) in elems.iter().enumerate() {
                    if idx as u32 != trans.field.0
                        && table.get(f_ty).is_none_or(|d| d.layout.needs_drop())
                    {
                        return false;
                    }
                }
            }
            _ => return false,
        }
        cur = trans.ty;
    }
    false
}

fn is_known_noop_drop_glue(plans: &WholeProgramPlans<'_>, glue: &str) -> bool {
    if plans
        .readonly_callees
        .is_some_and(|ro| HostBoxStreamlineKey::NoopDropGlue.contains(ro, glue))
    {
        return true;
    }
    if plans
        .soa
        .is_some_and(|soa| !soa.is_empty() && soa.is_noop_drop_fn(&JsName::new(glue.to_owned())))
    {
        return true;
    }
    plans.repr.rc_cell_ops.is_some_and(|ops| {
        ops.get(glue).is_some_and(|inline| {
            inline
                .rc_payload
                .as_ref()
                .is_some_and(crate::plan::rc_cell::RcPayloadKind::is_rcfree)
                && inline.op == StandardOperation::RcDrop
        })
    })
}

fn null_niche_option_payload_ty(table: &TypeTable, ty: TypeId) -> Option<TypeId> {
    let desc = table.get(ty)?;
    if desc.boundary_kind() != BoundaryKind::Option
        || desc.layout.has_own_drop()
        || table.is_indirect(ty)
    {
        return None;
    }
    let EnumRepr::Specialized(SpecializedEnumRepr::NullNiche {
        none_variant,
        some_variant,
    }) = table.enum_repr(ty)?
    else {
        return None;
    };
    let TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &desc.kind
    else {
        return None;
    };
    let none_v = variants.get(none_variant)?;
    let some_v = variants.get(some_variant)?;
    if !none_v.fields.is_empty() || some_v.fields.len() != 1 {
        return None;
    }
    Some(some_v.fields.iter().next()?.ty)
}

fn has_fast_vec_rc_drop_elem(ctx: &mut LowerPlanCtx<'_>, elem_ty: TypeId) -> bool {
    if direct_committed_rc_drop_available(ctx, elem_ty) {
        return true;
    }
    let Some(payload_ty) = null_niche_option_payload_ty(ctx.table, elem_ty) else {
        return false;
    };
    direct_committed_rc_drop_available(ctx, payload_ty)
}

fn direct_committed_rc_drop_available(ctx: &mut LowerPlanCtx<'_>, ty: TypeId) -> bool {
    let Some(rc_cell_ops) = ctx.plans.repr.rc_cell_ops else {
        return false;
    };
    let Some(desc) = ctx.table.get(ty) else {
        return false;
    };
    if !matches!(
        desc.candidate(),
        RepresentationCandidate::Rc | RepresentationCandidate::Arc
    ) || ctx.table.is_indirect(ty)
    {
        return false;
    }
    let mut found: Option<(bool, bool, Option<JsName>)> = None;
    let mut counted_meta: Option<(bool, bool)> = None;
    for entry in ctx.plans.items.values() {
        let Some(inline) = rc_cell_ops.get(entry.name.as_str()) else {
            continue;
        };
        if rc_cell_inline_target_ty(ctx.table, inline.op, entry) != Some(ty) {
            continue;
        }
        if !inline.rc_direct {
            return false;
        }
        let Some(crate::plan::rc_cell::RcPayloadKind::Counted {
            indirect,
            intrusive,
            detail,
            ..
        }) = inline.rc_payload.as_ref()
        else {
            return false;
        };
        if let Some(prev) = counted_meta {
            if prev != (*indirect, *intrusive) {
                return false;
            }
        } else {
            counted_meta = Some((*indirect, *intrusive));
        }
        if inline.op == StandardOperation::RcDrop {
            let crate::plan::rc_cell::RcCountedDetail::Drop { elem_drop_glue } = detail else {
                return false;
            };
            let live_glue = elem_drop_glue
                .as_ref()
                .filter(|g| !is_known_noop_drop_glue(ctx.plans, g.as_str()))
                .cloned();
            let next = (*indirect, *intrusive, live_glue);
            if let Some(prev) = &found {
                if prev != &next {
                    return false;
                }
            } else {
                found = Some(next);
            }
        }
    }
    if found.is_some() {
        return true;
    }
    if counted_meta.is_none() {
        return false;
    }
    let TypeKind::Adt { args, .. } = &desc.kind else {
        return false;
    };
    let Some(&payload_ty) = args.first() else {
        return false;
    };
    elem_is_coinductively_drop_free(ctx, payload_ty)
        || ctx.plans.drop_glue.contains_key(&payload_ty)
}

fn has_fast_vec_native_rc_drop_elem(ctx: &mut LowerPlanCtx<'_>, elem_ty: TypeId) -> bool {
    if !ctx.plans.heap.native_rc_enabled() {
        return false;
    }
    if direct_native_rc_drop_available(ctx, elem_ty) {
        return true;
    }
    let Some(payload_ty) = null_niche_option_payload_ty(ctx.table, elem_ty) else {
        return false;
    };
    direct_native_rc_drop_available(ctx, payload_ty)
}

fn direct_native_rc_drop_available(ctx: &mut LowerPlanCtx<'_>, ty: TypeId) -> bool {
    let table = ctx.table;
    let plans = ctx.plans;
    if table.is_indirect(ty) {
        return false;
    }
    if plans.heap.is_native_weak_ty(table, ty) {
        let Some(pt) = plans.heap.native_rc_or_weak_pointee(table, ty) else {
            return false;
        };
        return classify_native_rc_pointee_kind(table, pt).is_some();
    }
    if !plans.heap.is_native_rc_ty(table, ty) || is_rc_cell_committed(table, plans, ty) {
        return false;
    }
    let Some(pt) = plans.heap.native_rc_or_weak_pointee(table, ty) else {
        return false;
    };
    match classify_native_rc_pointee_kind(table, pt) {
        Some(NativeRcPointeeKind::Str | NativeRcPointeeKind::Dyn) => true,
        Some(NativeRcPointeeKind::Sized) => !matches!(
            resolve_native_rc_drop_glue_status(ctx, pt),
            NativeRcDropStatus::Unavailable
        ),
        Some(NativeRcPointeeKind::Slice(elem_ty)) => matches!(
            resolve_native_rc_drop_glue_status(ctx, elem_ty),
            NativeRcDropStatus::Noop
        ),
        None => false,
    }
}

#[derive(Clone, Copy)]
enum NativeRcPointeeKind {
    Sized,
    Slice(TypeId),
    Str,
    Dyn,
}

fn classify_native_rc_pointee_kind(
    table: &TypeTable,
    pointee_ty: TypeId,
) -> Option<NativeRcPointeeKind> {
    let desc = table.get(pointee_ty)?;
    if desc.layout.is_sized() {
        return Some(NativeRcPointeeKind::Sized);
    }
    match value::kind(table, table.peeled(pointee_ty))? {
        TypeKind::Slice(elem_ty) => {
            table.get(*elem_ty)?;
            Some(NativeRcPointeeKind::Slice(*elem_ty))
        }
        TypeKind::Str => Some(NativeRcPointeeKind::Str),
        TypeKind::Dynamic { .. } => Some(NativeRcPointeeKind::Dyn),
        _ => None,
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum NativeRcDropStatus {
    Noop,
    Call,
    Unavailable,
}

fn resolve_native_rc_drop_glue_status(
    ctx: &mut LowerPlanCtx<'_>,
    ty: TypeId,
) -> NativeRcDropStatus {
    let table = ctx.table;
    let plans = ctx.plans;
    if is_intrusive_native_rc_pointee_in_plans(table, plans, ty) {
        return NativeRcDropStatus::Unavailable;
    }
    if !table.get(ty).is_some_and(|desc| desc.layout.needs_drop()) {
        return NativeRcDropStatus::Noop;
    }
    let heap = plans.heap;
    let no_vec_heap;
    let effective_heap = if heap.non_rc_raw_alloc_reachable() && heap.native_vec_enabled() {
        no_vec_heap = heap.without_native_vec();
        &no_vec_heap
    } else {
        heap
    };
    let empty = BTreeSet::new();
    if !ty_effectively_needs_drop_for_heap(table, ty, effective_heap, &empty) {
        return NativeRcDropStatus::Noop;
    }
    if plans.repr.rc_cell_ops.is_some() {
        let rcfree = ctx.committed_rcfree();
        if !rcfree.is_empty()
            && !ty_effectively_needs_drop_for_heap(table, ty, effective_heap, rcfree)
        {
            return NativeRcDropStatus::Noop;
        }
    }
    let peeled = table.peeled(ty);
    let glue = plans.drop_glue.get(&ty).or_else(|| {
        (peeled != ty && is_drop_preserving_transparent(table, ty, peeled))
            .then(|| plans.drop_glue.get(&peeled))
            .flatten()
    });
    match glue {
        Some(name) if is_known_noop_drop_glue(plans, name) => NativeRcDropStatus::Noop,
        Some(_) => NativeRcDropStatus::Call,
        None => NativeRcDropStatus::Unavailable,
    }
}

fn committed_rcfree_types_from_plans(
    table: &TypeTable,
    plans: &WholeProgramPlans<'_>,
) -> BTreeSet<TypeId> {
    let mut out = BTreeSet::new();
    let Some(rc_cell_ops) = plans.repr.rc_cell_ops else {
        return out;
    };
    for entry in plans.items.values() {
        let Some(inline) = rc_cell_ops.get(entry.name.as_str()) else {
            continue;
        };
        if !inline
            .rc_payload
            .as_ref()
            .is_some_and(crate::plan::rc_cell::RcPayloadKind::is_rcfree)
        {
            continue;
        }
        if let Some(ty) = rc_cell_inline_target_ty(table, inline.op, entry) {
            out.insert(ty);
        }
    }
    out
}

fn is_rc_cell_committed(table: &TypeTable, plans: &WholeProgramPlans<'_>, rc_ty: TypeId) -> bool {
    let Some(rc_cell_ops) = plans.repr.rc_cell_ops else {
        return false;
    };
    if rc_cell_ops.is_empty() {
        return false;
    }
    if let Some(drop_name) = plans.drop_glue.get(&rc_ty) {
        if rc_cell_ops.contains_key(drop_name.as_str()) {
            return true;
        }
    }
    for entry in plans.items.values() {
        let Some(inline) = rc_cell_ops.get(entry.name.as_str()) else {
            continue;
        };
        if rc_cell_inline_target_ty(table, inline.op, entry) == Some(rc_ty) {
            return true;
        }
    }
    false
}

fn rc_cell_inline_target_ty(
    table: &TypeTable,
    op: StandardOperation,
    entry: &ItemEntry,
) -> Option<TypeId> {
    match op {
        StandardOperation::RcNew
        | StandardOperation::RcClone
        | StandardOperation::RcFromVec
        | StandardOperation::RcFromSliceCopy
        | StandardOperation::RcFromBox
        | StandardOperation::RcFromStr
        | StandardOperation::RcFromString => entry.result,
        StandardOperation::RcTryUnwrap => entry.arguments.first().copied(),
        StandardOperation::RcDeref
        | StandardOperation::RcDrop
        | StandardOperation::RcSameAlloc
        | StandardOperation::RcPtrEq
        | StandardOperation::RcStrongCount
        | StandardOperation::RcGetMut
        | StandardOperation::RcMakeMut => entry
            .arguments
            .first()
            .and_then(|&arg| value::pointee_of(table, arg)),
        _ => None,
    }
}

// ── Fast-clone & const-immutable fill classification (mirror of `call/native_vec.rs`) ────────────

fn peel_pure_transparent_clone_ty(
    table: &TypeTable,
    plans: &WholeProgramPlans<'_>,
    mut ty: TypeId,
) -> TypeId {
    let Some(inline_ops) = plans.repr.map_inline_ops else {
        return ty;
    };
    for _ in 0..8 {
        let Some(desc) = table.get(ty) else {
            break;
        };
        if desc.js.is_indirect || desc.js.crosses_transparent_union {
            break;
        }
        let Some(trans) = desc.js.transparent else {
            break;
        };
        if trans.ty == ty {
            break;
        }
        let proven = inline_ops.values().any(|op| {
            matches!(
                *op,
                crate::lower::semantic_ops::map::MapInlineOp::PureTransparentClone {
                    outer_ty,
                    inner_ty,
                } if outer_ty == ty && inner_ty == trans.ty
            )
        });
        if !proven {
            break;
        }
        ty = trans.ty;
    }
    ty
}

fn can_fast_clone_vec_elem(
    ctx: &LowerPlanCtx<'_>,
    storage: NativeVecStorage,
    elem_ty: TypeId,
) -> bool {
    if can_fast_clone_vec_ty(ctx, storage, elem_ty) {
        return true;
    }
    let peeled = peel_pure_transparent_clone_ty(ctx.table, ctx.plans, elem_ty);
    peeled != elem_ty && can_fast_clone_vec_ty(ctx, storage, peeled)
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum DirectRcCloneCommit {
    CommittedSliceOnly,
    CommittedCounted,
    Incompatible,
    Uncommitted,
}

fn can_fast_clone_vec_ty(
    ctx: &LowerPlanCtx<'_>,
    storage: NativeVecStorage,
    elem_ty: TypeId,
) -> bool {
    let table = ctx.table;
    let plans = ctx.plans;
    if is_trivial_copy_primitive_vec_elem(table, ctx.interns, elem_ty) {
        return true;
    }
    if !matches!(storage, NativeVecStorage::JsArray { tracked: false, .. })
        || table.is_indirect(elem_ty)
    {
        return false;
    }
    match direct_committed_rc_clone_status(table, plans, elem_ty) {
        DirectRcCloneCommit::CommittedSliceOnly | DirectRcCloneCommit::CommittedCounted => {
            return true;
        }
        DirectRcCloneCommit::Incompatible => return false,
        DirectRcCloneCommit::Uncommitted => {}
    }
    if let Some(raw_payload_ty) = null_niche_option_payload_ty(table, elem_ty) {
        let payload_ty = peel_pure_transparent_clone_ty(table, plans, raw_payload_ty);
        match direct_committed_rc_clone_status(table, plans, payload_ty) {
            DirectRcCloneCommit::CommittedSliceOnly | DirectRcCloneCommit::CommittedCounted => {
                return true;
            }
            DirectRcCloneCommit::Incompatible => return false,
            DirectRcCloneCommit::Uncommitted => {}
        }
    }
    if plans.heap.native_rc_enabled() {
        if is_direct_native_rc_cloneable(table, plans, elem_ty) {
            return true;
        }
        if let Some(raw_payload_ty) = null_niche_option_payload_ty(table, elem_ty) {
            let payload_ty = peel_pure_transparent_clone_ty(table, plans, raw_payload_ty);
            if is_direct_native_rc_cloneable(table, plans, payload_ty) {
                return true;
            }
        }
    }
    is_direct_global_rc_elem(table, ctx.interns, plans, elem_ty)
}

fn direct_committed_rc_clone_status(
    table: &TypeTable,
    plans: &WholeProgramPlans<'_>,
    ty: TypeId,
) -> DirectRcCloneCommit {
    let Some(rc_cell_ops) = plans.repr.rc_cell_ops else {
        return DirectRcCloneCommit::Uncommitted;
    };
    let Some(desc) = table.get(ty) else {
        return DirectRcCloneCommit::Incompatible;
    };
    if !matches!(
        desc.candidate(),
        RepresentationCandidate::Rc | RepresentationCandidate::Arc
    ) || table.is_indirect(ty)
    {
        return DirectRcCloneCommit::Uncommitted;
    }
    let mut found: Option<DirectRcCloneCommit> = None;
    for entry in plans.items.values() {
        let Some(inline) = rc_cell_ops.get(entry.name.as_str()) else {
            continue;
        };
        if rc_cell_inline_target_ty(table, inline.op, entry) != Some(ty) {
            continue;
        }
        if !inline.rc_direct {
            return DirectRcCloneCommit::Incompatible;
        }
        let next = match inline.rc_payload.as_ref() {
            Some(p) if p.is_rcfree() => DirectRcCloneCommit::CommittedSliceOnly,
            Some(crate::plan::rc_cell::RcPayloadKind::Counted { .. }) => {
                DirectRcCloneCommit::CommittedCounted
            }
            _ => return DirectRcCloneCommit::Incompatible,
        };
        if let Some(prev) = found {
            if prev != next {
                return DirectRcCloneCommit::Incompatible;
            }
        } else {
            found = Some(next);
        }
    }
    found.unwrap_or(DirectRcCloneCommit::Uncommitted)
}

fn is_direct_native_rc_cloneable(
    table: &TypeTable,
    plans: &WholeProgramPlans<'_>,
    ty: TypeId,
) -> bool {
    if table.is_indirect(ty) {
        return false;
    }
    if plans.heap.is_native_weak_ty(table, ty) {
        return plans
            .heap
            .native_rc_or_weak_pointee(table, ty)
            .and_then(|pt| classify_native_rc_pointee_kind(table, pt))
            .is_some();
    }
    if plans.heap.is_native_rc_ty(table, ty) && !is_rc_cell_committed(table, plans, ty) {
        return plans
            .heap
            .native_rc_or_weak_pointee(table, ty)
            .and_then(|pt| classify_native_rc_pointee_kind(table, pt))
            .is_some();
    }
    false
}

fn is_direct_global_rc_elem(
    table: &TypeTable,
    interns: &Interns,
    plans: &WholeProgramPlans<'_>,
    elem_ty: TypeId,
) -> bool {
    let Some(elem_desc) = table.get(elem_ty) else {
        return false;
    };
    if table.is_indirect(elem_ty)
        || table.is_indirect(table.peeled(elem_ty))
        || !elem_desc.layout.is_sized()
        || elem_desc.layout.is_zst()
        || elem_desc.boundary() != PinnedBoundary::None
        || elem_desc.js.crosses_transparent_union
    {
        return false;
    }
    let rc_ty = match elem_desc.candidate() {
        RepresentationCandidate::Rc | RepresentationCandidate::Arc => elem_ty,
        _ => match null_niche_option_payload_ty(table, elem_ty) {
            Some(pt) => pt,
            None => return false,
        },
    };
    if plans.heap.is_native_rc_ty(table, rc_ty) {
        return false;
    }
    let Some(rc_desc) = table.get(rc_ty) else {
        return false;
    };
    if !matches!(
        rc_desc.candidate(),
        RepresentationCandidate::Rc | RepresentationCandidate::Arc
    ) || rc_desc.allocator() != AllocatorIdentity::Global
        || rc_desc.boundary() != PinnedBoundary::None
        || rc_desc.boundary_kind() != BoundaryKind::None
        || rc_desc.js.is_indirect
        || rc_desc.js.needs_clone
        || rc_desc.js.crosses_transparent_union
        || !rc_desc.layout.is_sized()
        || rc_desc.layout.is_zst()
    {
        return false;
    }
    let TypeKind::Adt { args, .. } = &rc_desc.kind else {
        return false;
    };
    let Some(&payload_ty) = args.first() else {
        return false;
    };
    if !table.get(payload_ty).is_some_and(|d| d.layout.is_sized()) {
        return false;
    }
    let peeled_rc = table.peeled(rc_ty);
    if table.pointer_form(peeled_rc) != Some(PointerForm::Slot) {
        return false;
    }
    let Some(TypeKind::RawPointer {
        pointee: inner_ty, ..
    }) = table.get(peeled_rc).map(|d| &d.kind)
    else {
        return false;
    };
    has_rc_inner_strong_path(table, interns, *inner_ty)
}

fn has_rc_inner_strong_path(table: &TypeTable, interns: &Interns, inner_ty: TypeId) -> bool {
    let inner_peeled = table.peeled(inner_ty);
    if !table.is_indirect(inner_peeled) {
        return false;
    }
    let Some(fields) = table.struct_fields(inner_peeled) else {
        return false;
    };
    let Some(strong_field) = fields.iter().find(|f| {
        f.offset == 0
            && matches!(
                f.key,
                FieldKey::Name(id) if interns.str(id) == Some("strong")
            )
    }) else {
        return false;
    };
    let mut cur = strong_field.ty;
    for _ in 0..4 {
        if table
            .get(cur)
            .is_none_or(|d| d.js.crosses_transparent_union)
        {
            return false;
        }
        let peeled = table.peeled(cur);
        let Some(desc) = table.get(peeled) else {
            return false;
        };
        if desc.js.crosses_transparent_union {
            return false;
        }
        match &desc.kind {
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            } => return true,
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } if desc.js.is_indirect => {
                let mut non_zst = fields.iter().filter(|f| !table.is_zst(f.ty));
                let Some(only) = non_zst.next() else {
                    return false;
                };
                if non_zst.next().is_some()
                    || only.offset != 0
                    || value::key_name(interns, only.key).is_none()
                {
                    return false;
                }
                cur = only.ty;
            }
            _ => return false,
        }
    }
    false
}

fn is_immutable_unit_enum_variant(
    table: &TypeTable,
    peeled_elem: TypeId,
    variant: VariantIdx,
    tracked: bool,
) -> bool {
    let Some(v_desc) = table.variants(peeled_elem).get(variant.as_usize()) else {
        return false;
    };
    if v_desc.fields.iter().any(|f| !table.is_zst(f.ty)) {
        return false;
    }
    match table.enum_repr(peeled_elem) {
        Some(EnumRepr::Specialized(
            SpecializedEnumRepr::NullNiche { none_variant, .. }
            | SpecializedEnumRepr::ZeroNicheU32 { none_variant, .. },
        )) => variant == none_variant,
        Some(EnumRepr::Specialized(SpecializedEnumRepr::SentinelNiche {
            none_variant, ..
        })) => !tracked && variant == none_variant,
        Some(EnumRepr::Specialized(SpecializedEnumRepr::TypeofUnion(tu))) => tu
            .variant(variant)
            .is_some_and(|tv| tv.field_idx().is_none() && tv.tag == TypeofTag::Null),
        Some(EnumRepr::Specialized(SpecializedEnumRepr::TaggedInt(ti))) => ti
            .variant(variant)
            .is_some_and(|tv| tv.field_idx().is_none()),
        Some(
            EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: true })
            | EnumRepr::Wire(WireEnumRepr::Number { .. } | WireEnumRepr::Tag { fieldless: true }),
        ) => true,
        _ => false,
    }
}

fn is_const_immutable_vec_fill_val(
    ctx: &mut LowerPlanCtx<'_>,
    mut val_v: ValueId,
    peeled_elem: TypeId,
    tracked: bool,
) -> bool {
    for _ in 0..8 {
        let Some(def) = ctx.plain_def_of(val_v) else {
            return false;
        };
        let table = ctx.table;
        match &def.kind {
            OpKind::Copy(src) | OpKind::Move(src) => val_v = *src,
            OpKind::Const(ConstTree::Variant { variant, fields }) => {
                return fields.iter().all(|f| matches!(f, ConstTree::Unit))
                    && is_immutable_unit_enum_variant(table, peeled_elem, *variant, tracked);
            }
            OpKind::Aggregate {
                ty,
                variant,
                fields,
                ..
            } => {
                return table.peeled(*ty) == peeled_elem
                    && matches!(
                        table.get(peeled_elem).map(|d| &d.kind),
                        Some(TypeKind::Adt {
                            kind: AdtKind::Enum { .. },
                            ..
                        })
                    )
                    && fields
                        .iter()
                        .all(|&f| ctx.func.values.get(f).is_some_and(|d| table.is_zst(d.ty)))
                    && is_immutable_unit_enum_variant(
                        table,
                        peeled_elem,
                        VariantIdx(*variant),
                        tracked,
                    );
            }
            OpKind::Const(ConstTree::Scalar { bits, .. }) => {
                let Some(desc) = table.get(peeled_elem) else {
                    return false;
                };
                return match &desc.kind {
                    TypeKind::Bool
                    | TypeKind::Char
                    | TypeKind::Float(_)
                    | TypeKind::Integer {
                        width: IntWidth::W8 | IntWidth::W16 | IntWidth::W32,
                        ..
                    } => true,
                    TypeKind::Adt {
                        kind: AdtKind::Enum { .. },
                        ..
                    } => match table.enum_repr(peeled_elem) {
                        Some(EnumRepr::Specialized(
                            SpecializedEnumRepr::NullNiche { none_variant, .. }
                            | SpecializedEnumRepr::ZeroNicheU32 { none_variant, .. },
                        )) => {
                            *bits == 0
                                && table
                                    .variants(peeled_elem)
                                    .get(none_variant.as_usize())
                                    .is_some_and(|v| {
                                        v.fields.iter().all(|f| table.is_zst(f.ty))
                                            && v.logical_discr == 0
                                    })
                        }
                        Some(
                            EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: true })
                            | EnumRepr::Wire(
                                WireEnumRepr::Number { .. } | WireEnumRepr::Tag { fieldless: true },
                            ),
                        ) => true,
                        _ => false,
                    },
                    _ => false,
                };
            }
            _ => return false,
        }
    }
    false
}

// ── Zero-value existence check (mirror of `value::zero_value_for_heap_plan_with_flat_plans`) ────

fn has_zero_value_for_plans(
    table: &TypeTable,
    interns: &Interns,
    plans: &WholeProgramPlans<'_>,
    ty: TypeId,
) -> bool {
    has_zero_value_at(table, interns, plans, ty, 0)
}

fn zero_variant_idx(
    table: &TypeTable,
    variants: &[VariantDescriptor],
    tag_layout: &EnumTagLayout,
) -> Option<u32> {
    match tag_layout {
        EnumTagLayout::Niche(niche) => Some(value::niche_variant(table, variants, niche, 0)),
        EnumTagLayout::Direct(width) => variants
            .iter()
            .position(|variant| width.truncate(variant.logical_discr as u128) == 0)
            .map(|position| position as u32),
        EnumTagLayout::None => (variants.len() == 1).then_some(0),
    }
}

fn has_zero_value_at(
    table: &TypeTable,
    interns: &Interns,
    plans: &WholeProgramPlans<'_>,
    ty: TypeId,
    depth: u32,
) -> bool {
    if depth > 16 {
        return false;
    }
    let Some(descriptor) = table.get(ty) else {
        return false;
    };
    if !descriptor.layout.is_sized() {
        return false;
    }
    if descriptor.layout.is_zst() {
        return true;
    }
    let heap = plans.heap;
    if heap.native_string_enabled() && descriptor.candidate() == RepresentationCandidate::String {
        return true;
    }
    if heap.native_vec_enabled() {
        match VecTier::resolve_direct(table, heap, plans.soa, ty) {
            VecTier::Soa { .. } => return true,
            VecTier::Native { .. } => {
                if value::empty_native_vec_expr_for_heap(table, interns, ty, heap).is_some() {
                    return true;
                }
            }
            VecTier::Baseline => {}
        }
    }
    if let Some(inner) = descriptor.js.transparent {
        if has_zero_value_at(table, interns, plans, inner.ty, depth + 1) {
            return true;
        }
        return matches!(
            descriptor.kind,
            TypeKind::Adt {
                kind: AdtKind::Union { .. },
                ..
            }
        );
    }
    if byte_layout_union_size_table(table, ty).is_some()
        || plans.pod_flat.and_then(|p| p.get(table, ty)).is_some()
        || plans
            .flat_i64_array
            .and_then(|p| p.info(table, ty))
            .is_some()
    {
        return true;
    }
    if let Some(soa) = plans.soa.filter(|s| !s.is_empty()) {
        if let Some(TypeKind::Array { element, length }) = value::kind(table, table.peeled(ty)) {
            if *length > 0 && soa.get(table, *element).is_some() {
                return true;
            }
        }
    }
    if let Some(entry) = plans.flat_fields.and_then(|p| p.get(table, ty)) {
        use crate::plan::flat_fields::FlatStructField;
        return match entry {
            FlatFieldsEntry::StandaloneArray(arr) => {
                has_zero_value_at(table, interns, plans, arr.elem_ty, depth + 1)
            }
            FlatFieldsEntry::FlattenedStruct(st) => st.fields.iter().all(|f| match f {
                FlatStructField::Zst | FlatStructField::UnboxedString { .. } => true,
                FlatStructField::Direct { ty, .. } => {
                    has_zero_value_at(table, interns, plans, *ty, depth + 1)
                }
                FlatStructField::FlatArray { elem_ty, .. } => {
                    has_zero_value_at(table, interns, plans, *elem_ty, depth + 1)
                }
                FlatStructField::FlatStruct { leaves, .. } => leaves
                    .iter()
                    .all(|leaf| has_zero_value_at(table, interns, plans, leaf.ty, depth + 1)),
            }),
        };
    }
    match &descriptor.kind {
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Float(..)
        | TypeKind::RawPointer { .. }
        | TypeKind::FnPtr { .. } => true,
        TypeKind::Integer { .. } => value::int_literal(table, ty, 0).is_some(),
        TypeKind::Pattern(base) => has_zero_value_at(table, interns, plans, *base, depth + 1),
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => {
            let omit_zst = value::can_omit_zst_struct_fields(table, interns, ty);
            let peeled_ty = table.peeled(ty);
            let split_i64 = heap.split_i64_fields();
            for (fi, field) in fields.iter().enumerate() {
                if omit_zst && table.is_zst(field.ty) {
                    continue;
                }
                if value::key_name(interns, field.key).is_none() {
                    return false;
                }
                if split_i64.contains(&(peeled_ty, fi as u32)) {
                    continue;
                }
                if !has_zero_value_at(table, interns, plans, field.ty, depth + 1) {
                    return false;
                }
            }
            true
        }
        TypeKind::Adt {
            kind:
                AdtKind::Enum {
                    variants,
                    tag_layout,
                    ..
                },
            ..
        } => {
            let Some(index) = zero_variant_idx(table, variants.as_slice(), tag_layout) else {
                return false;
            };
            let Some(variant) = variants.get(VariantIdx(index)) else {
                return false;
            };
            let mut fields = Vec::with_capacity(variant.fields.len());
            for field in &variant.fields {
                let Some(key) = value::key_name(interns, field.key) else {
                    return false;
                };
                if !has_zero_value_at(table, interns, plans, field.ty, depth + 1) {
                    return false;
                }
                fields.push((key, jsast::num(0)));
            }
            value::enum_value(table, interns, ty, index, fields).is_some()
        }
        TypeKind::Tuple(elements) => elements
            .iter()
            .all(|element| has_zero_value_at(table, interns, plans, *element, depth + 1)),
        TypeKind::Array { element, .. } => {
            has_zero_value_at(table, interns, plans, *element, depth + 1)
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::num::NonZeroU64;

    use mires_jir_ssa::repr::{
        BlockTarget, FuncBuilder, NativeVecArrayMode, PreAbi, Root, SwitchCase, ThrowingOpKind,
        TypedArrayKind,
    };
    use mires_object::index_vec::Idx;
    use mires_object::jir::interns::StrId;
    use mires_object::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature};
    use mires_object::jir::types::{
        DropKind, EnumBoundaryKind, EnumMeta, FieldDescriptor, HeapAllocator, JsFacts, JsShape,
        LayoutFacts, NominalAbi, StructCandidate, StructMeta, TypeDescriptor,
    };
    use mires_object::jir::CallerLocation;

    use super::*;
    use crate::analysis::heap::HeapPlan;
    use crate::plan::abi_flat::{FlatParam, FlatReturnMode, FlatSig};
    use crate::plan::soa_vec::{
        SoaAggregate, SoaAggregateKind, SoaChild, SoaChildKind, SoaColIdx, SoaField, SoaFieldKey,
        SoaFields, SoaLayout, SoaPlan, SoaScalar,
    };

    const O: OriginId = OriginId(0);
    const UNIT_TY: TypeId = TypeId(1);
    const BOOL_TY: TypeId = TypeId(2);
    const USIZE_TY: TypeId = TypeId(3);
    const U16_TY: TypeId = TypeId(4);
    const I32_TY: TypeId = TypeId(5);
    const PAIR_TY: TypeId = TypeId(6);
    const DROP_STRUCT_TY: TypeId = TypeId(7);
    const GLOBAL_TY: TypeId = TypeId(8);
    const VEC_I32_TY: TypeId = TypeId(10);
    const REF_VEC_I32_TY: TypeId = TypeId(11);
    const MUT_VEC_I32_TY: TypeId = TypeId(12);
    const OPT_I32_TY: TypeId = TypeId(13);
    const ARR_I32_2_TY: TypeId = TypeId(14);
    const SLICE_I32_TY: TypeId = TypeId(15);
    const REF_SLICE_I32_TY: TypeId = TypeId(16);
    const BOX_SLICE_I32_TY: TypeId = TypeId(17);
    const MUT_I32_TY: TypeId = TypeId(18);
    const VEC_PAIR_TY: TypeId = TypeId(20);
    const REF_VEC_PAIR_TY: TypeId = TypeId(21);
    const MUT_VEC_PAIR_TY: TypeId = TypeId(22);
    const VEC_ZST_TY: TypeId = TypeId(30);
    const REF_VEC_ZST_TY: TypeId = TypeId(31);
    const MUT_VEC_ZST_TY: TypeId = TypeId(32);
    const VEC_U16_TY: TypeId = TypeId(40);
    const REF_VEC_U16_TY: TypeId = TypeId(41);
    const MUT_VEC_U16_TY: TypeId = TypeId(42);
    const SLICE_U16_TY: TypeId = TypeId(43);
    const REF_SLICE_U16_TY: TypeId = TypeId(44);
    const VEC_DROP_TY: TypeId = TypeId(50);
    const MUT_VEC_DROP_TY: TypeId = TypeId(51);
    const VEC_CUSTOM_TY: TypeId = TypeId(60);
    const MUT_VEC_CUSTOM_TY: TypeId = TypeId(61);

    struct VecTestEnv {
        interns: Interns,
        s_fn: StrId,
    }

    #[expect(
        clippy::too_many_lines,
        reason = "test fixture registers all Vec element, slice, Option, and allocator type descriptors"
    )]
    fn make_env() -> VecTestEnv {
        let mut interns = Interns::default();
        let s_fn = interns.intern_str("vec_hook");
        let s_vec = interns.intern_str("Vec");
        let s_buf = interns.intern_str("buf");
        let s_len = interns.intern_str("len");
        let s_pair = interns.intern_str("Pair");
        let s_x = interns.intern_str("x");
        let s_y = interns.intern_str("y");
        let s_drop = interns.intern_str("DropItem");
        let s_global = interns.intern_str("Global");
        let s_opt = interns.intern_str("Option");
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_f0 = interns.intern_str("0");
        let s_box = interns.intern_str("Box");

        let nz1 = NonZeroU64::new(1).unwrap();
        let nz2 = NonZeroU64::new(2).unwrap();
        let nz4 = NonZeroU64::new(4).unwrap();
        let sz1 = LayoutFacts::sized(1, nz1);
        let sz2 = LayoutFacts::sized(2, nz2);
        let sz4 = LayoutFacts::sized(4, nz4);
        let sz8 = LayoutFacts::sized(8, nz4);
        let sz12 = LayoutFacts::sized(12, nz4);

        interns.intern_type(TypeDescriptor {
            id: UNIT_TY,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(UNIT_TY),
        });
        interns.intern_type(TypeDescriptor {
            id: BOOL_TY,
            name: None,
            kind: TypeKind::Bool,
            layout: sz1,
            js: JsFacts::plain(BOOL_TY),
        });
        interns.intern_type(TypeDescriptor {
            id: USIZE_TY,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: sz4,
            js: JsFacts::plain(USIZE_TY),
        });
        interns.intern_type(TypeDescriptor {
            id: U16_TY,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W16,
            },
            layout: sz2,
            js: JsFacts::plain(U16_TY),
        });
        interns.intern_type(TypeDescriptor {
            id: I32_TY,
            name: None,
            kind: TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            layout: sz4,
            js: JsFacts::plain(I32_TY),
        });
        interns.intern_type(TypeDescriptor {
            id: GLOBAL_TY,
            name: Some(s_global),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_global,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(GLOBAL_TY),
        });
        interns.intern_type(TypeDescriptor {
            id: PAIR_TY,
            name: Some(s_pair),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 10,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_pair,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_x),
                            ty: I32_TY,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_y),
                            ty: I32_TY,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: sz8,
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(PAIR_TY)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: DROP_STRUCT_TY,
            name: Some(s_drop),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 11,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_drop,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_x),
                        ty: I32_TY,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts {
                shape: sz4.shape,
                drop: DropKind::Own,
            },
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(DROP_STRUCT_TY)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: OPT_I32_TY,
            name: Some(s_opt),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 20,
                },
                args: vec![I32_TY],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_none,
                            logical_discr: 0,
                            fields: IndexVec::new(),
                        },
                        VariantDescriptor {
                            name: s_some,
                            logical_discr: 1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: I32_TY,
                                offset: 4,
                            }]),
                        },
                    ]),
                    meta: EnumMeta {
                        structural_eq: false,
                        boundary_kind: EnumBoundaryKind::Option,
                    },
                },
            },
            layout: sz8,
            js: JsFacts {
                is_indirect: true,
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                ..JsFacts::plain(OPT_I32_TY)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: ARR_I32_2_TY,
            name: None,
            kind: TypeKind::Array {
                element: I32_TY,
                length: 2,
            },
            layout: sz8,
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(ARR_I32_2_TY)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: SLICE_I32_TY,
            name: None,
            kind: TypeKind::Slice(I32_TY),
            layout: LayoutFacts::unsized_layout(0, nz4),
            js: JsFacts::plain(SLICE_I32_TY),
        });
        interns.intern_type(TypeDescriptor {
            id: REF_SLICE_I32_TY,
            name: None,
            kind: TypeKind::Reference {
                pointee: SLICE_I32_TY,
                mutable: false,
            },
            layout: sz8,
            js: JsFacts::plain(REF_SLICE_I32_TY),
        });
        interns.intern_type(TypeDescriptor {
            id: BOX_SLICE_I32_TY,
            name: Some(s_box),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 21,
                },
                args: vec![SLICE_I32_TY, GLOBAL_TY],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_box,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: REF_SLICE_I32_TY,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        candidate: StructCandidate::Box(HeapAllocator::Global),
                        ..Default::default()
                    },
                },
            },
            layout: sz8,
            js: JsFacts::plain(BOX_SLICE_I32_TY),
        });
        interns.intern_type(TypeDescriptor {
            id: MUT_I32_TY,
            name: None,
            kind: TypeKind::Reference {
                pointee: I32_TY,
                mutable: true,
            },
            layout: sz4,
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..JsFacts::plain(MUT_I32_TY)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: SLICE_U16_TY,
            name: None,
            kind: TypeKind::Slice(U16_TY),
            layout: LayoutFacts::unsized_layout(0, nz2),
            js: JsFacts::plain(SLICE_U16_TY),
        });
        interns.intern_type(TypeDescriptor {
            id: REF_SLICE_U16_TY,
            name: None,
            kind: TypeKind::Reference {
                pointee: SLICE_U16_TY,
                mutable: false,
            },
            layout: sz8,
            js: JsFacts::plain(REF_SLICE_U16_TY),
        });

        let mut push_vec = |id: TypeId,
                            ref_id: Option<TypeId>,
                            mut_id: TypeId,
                            elem: TypeId,
                            alloc: HeapAllocator| {
            interns.intern_type(TypeDescriptor {
                id,
                name: Some(s_vec),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: 2,
                    },
                    args: vec![elem, GLOBAL_TY],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_vec,
                        fields: IndexVec::from(vec![
                            FieldDescriptor {
                                key: FieldKey::Name(s_buf),
                                ty: USIZE_TY,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(s_len),
                                ty: USIZE_TY,
                                offset: 4,
                            },
                        ]),
                        meta: StructMeta {
                            candidate: StructCandidate::Vec(alloc),
                            ..Default::default()
                        },
                    },
                },
                layout: sz12,
                js: JsFacts {
                    is_indirect: true,
                    ..JsFacts::plain(id)
                },
            });
            if let Some(r) = ref_id {
                interns.intern_type(TypeDescriptor {
                    id: r,
                    name: None,
                    kind: TypeKind::Reference {
                        pointee: id,
                        mutable: false,
                    },
                    layout: sz4,
                    js: JsFacts::plain(r),
                });
            }
            interns.intern_type(TypeDescriptor {
                id: mut_id,
                name: None,
                kind: TypeKind::Reference {
                    pointee: id,
                    mutable: true,
                },
                layout: sz4,
                js: JsFacts::plain(mut_id),
            });
        };

        push_vec(
            VEC_I32_TY,
            Some(REF_VEC_I32_TY),
            MUT_VEC_I32_TY,
            I32_TY,
            HeapAllocator::Global,
        );
        push_vec(
            VEC_PAIR_TY,
            Some(REF_VEC_PAIR_TY),
            MUT_VEC_PAIR_TY,
            PAIR_TY,
            HeapAllocator::Global,
        );
        push_vec(
            VEC_ZST_TY,
            Some(REF_VEC_ZST_TY),
            MUT_VEC_ZST_TY,
            UNIT_TY,
            HeapAllocator::Global,
        );
        push_vec(
            VEC_U16_TY,
            Some(REF_VEC_U16_TY),
            MUT_VEC_U16_TY,
            U16_TY,
            HeapAllocator::Global,
        );
        push_vec(
            VEC_DROP_TY,
            None,
            MUT_VEC_DROP_TY,
            DROP_STRUCT_TY,
            HeapAllocator::Global,
        );
        push_vec(
            VEC_CUSTOM_TY,
            None,
            MUT_VEC_CUSTOM_TY,
            I32_TY,
            HeapAllocator::Custom,
        );

        VecTestEnv { interns, s_fn }
    }

    fn hook_item(hash: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: hash,
            },
            instantiation: 0,
        }
    }

    fn hook_callee(env: &VecTestEnv, hash: u64) -> RCallee {
        RCallee::Direct {
            item: hook_item(hash),
            link_name: env.s_fn,
        }
    }

    fn mk_builder(args: Vec<TypeId>, result: TypeId, hash: u64) -> FuncBuilder {
        let param_count = args.len() as u16;
        FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                instantiation: 0,
            },
            Signature {
                arguments: args,
                result,
                abi: AbiSignature {
                    parameters: param_count,
                    ..AbiSignature::default()
                },
            },
        )
    }

    fn std_call_op(
        env: &VecTestEnv,
        hash: u64,
        std_op: StandardOperation,
        args: Vec<ValueId>,
    ) -> OpKind {
        OpKind::Call {
            callee: hook_callee(env, hash),
            args,
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(std_op),
        }
    }

    fn make_pair_soa_plan() -> SoaPlan {
        let mut field_to_child = BTreeMap::new();
        field_to_child.insert(0, 0);
        field_to_child.insert(1, 1);
        let layout = SoaLayout {
            elem_ty: PAIR_TY,
            root: SoaAggregate {
                ty: PAIR_TY,
                kind: SoaAggregateKind::Struct,
                children: vec![
                    SoaChild {
                        field_idx: 0,
                        key: SoaFieldKey::StructProp("x".to_owned()),
                        ty: I32_TY,
                        kind: SoaChildKind::Leaf {
                            col_idx: SoaColIdx::new(0),
                        },
                    },
                    SoaChild {
                        field_idx: 1,
                        key: SoaFieldKey::StructProp("y".to_owned()),
                        ty: I32_TY,
                        kind: SoaChildKind::Leaf {
                            col_idx: SoaColIdx::new(1),
                        },
                    },
                ],
                field_to_child,
            },
            fields: SoaFields::from(vec![
                SoaField {
                    field_path: vec![0],
                    col_name: "f0".to_owned(),
                    ty: I32_TY,
                    scalar: SoaScalar::I32,
                    non_zero_zeroed: None,
                    is_heap_smi_u32: false,
                    null_zeroed: false,
                },
                SoaField {
                    field_path: vec![1],
                    col_name: "f1".to_owned(),
                    ty: I32_TY,
                    scalar: SoaScalar::I32,
                    non_zero_zeroed: None,
                    is_heap_smi_u32: false,
                    null_zeroed: false,
                },
            ]),
            elem_size: NonZeroU64::new(8).unwrap(),
            min_cap: 4,
            max_elems: 268_435_455,
            id: 0,
            empty_name: JsName::new("$__mires_soa_e0".to_owned()),
            alloc_name: JsName::new("$__mires_soa_alloc_0".to_owned()),
            zeroed_name: JsName::new("$__mires_soa_zero_0".to_owned()),
            grow_name: JsName::new("$__mires_soa_grow_0".to_owned()),
            reserve_name: JsName::new("$__mires_soa_res_0".to_owned()),
            try_reserve_name: JsName::new("$__mires_soa_try_0".to_owned()),
            shrink_name: JsName::new("$__mires_soa_shr_0".to_owned()),
            copy_name: JsName::new("$__mires_soa_copy_0".to_owned()),
        };
        SoaPlan::from_layouts_for_test(BTreeMap::from([(PAIR_TY, layout)]))
    }

    #[test]
    fn lowers_core_hooks_and_methods_across_storages() {
        let env = make_env();
        let mut fb = mk_builder(
            vec![
                MUT_VEC_I32_TY,
                REF_VEC_I32_TY,
                I32_TY,
                ARR_I32_2_TY,
                REF_SLICE_I32_TY,
                MUT_VEC_PAIR_TY,
                MUT_VEC_ZST_TY,
                REF_VEC_U16_TY,
                REF_SLICE_U16_TY,
            ],
            UNIT_TY,
            100,
        );
        let b0 = FuncBuilder::ENTRY;
        let p_mut_i32 = fb.param(MUT_VEC_I32_TY, O);
        let p_ref_i32 = fb.param(REF_VEC_I32_TY, O);
        let p_elem_i32 = fb.param(I32_TY, O);
        let p_arr_i32 = fb.param(ARR_I32_2_TY, O);
        let p_slice_i32 = fb.param(REF_SLICE_I32_TY, O);
        let p_mut_pair = fb.param(MUT_VEC_PAIR_TY, O);
        let p_mut_zst = fb.param(MUT_VEC_ZST_TY, O);
        let p_ref_u16 = fb.param(REF_VEC_U16_TY, O);
        let p_slice_u16 = fb.param(REF_SLICE_U16_TY, O);

        let v_new = fb.op(
            b0,
            std_call_op(&env, 1, StandardOperation::NativeVecNew, vec![]),
            VEC_I32_TY,
            O,
        );
        let _v_boxed = fb.op(
            b0,
            std_call_op(
                &env,
                2,
                StandardOperation::NativeVecIntoBoxedSlice,
                vec![v_new],
            ),
            BOX_SLICE_I32_TY,
            O,
        );
        let _v_arr = fb.op(
            b0,
            std_call_op(
                &env,
                3,
                StandardOperation::NativeVecFromArray,
                vec![p_arr_i32],
            ),
            VEC_I32_TY,
            O,
        );
        let _v_push_mut = fb.op(
            b0,
            std_call_op(
                &env,
                4,
                StandardOperation::NativeVecPushMut,
                vec![p_mut_i32, p_elem_i32],
            ),
            MUT_I32_TY,
            O,
        );
        let _v_pop = fb.op(
            b0,
            std_call_op(&env, 5, StandardOperation::NativeVecPop, vec![p_mut_i32]),
            OPT_I32_TY,
            O,
        );
        let _v_len = fb.op(
            b0,
            std_call_op(&env, 6, StandardOperation::VecLen, vec![p_ref_i32]),
            USIZE_TY,
            O,
        );
        let _v_empty = fb.op(
            b0,
            std_call_op(&env, 7, StandardOperation::VecIsEmpty, vec![p_ref_i32]),
            BOOL_TY,
            O,
        );
        let _v_to_vec = fb.op(
            b0,
            std_call_op(&env, 8, StandardOperation::SliceToVec, vec![p_slice_i32]),
            VEC_I32_TY,
            O,
        );
        fb.effect(
            b0,
            std_call_op(&env, 9, StandardOperation::VecClear, vec![p_mut_pair]),
            O,
        );
        fb.effect(
            b0,
            std_call_op(&env, 10, StandardOperation::VecClear, vec![p_mut_zst]),
            O,
        );
        let _v_u16_cap = fb.op(
            b0,
            std_call_op(&env, 11, StandardOperation::VecCapacity, vec![p_ref_u16]),
            USIZE_TY,
            O,
        );
        let _v_u16_to_vec = fb.op(
            b0,
            std_call_op(&env, 12, StandardOperation::SliceToVec, vec![p_slice_u16]),
            VEC_U16_TY,
            O,
        );
        let unit = fb.op(b0, OpKind::Const(ConstTree::Unit), UNIT_TY, O);
        fb.terminate(b0, RTerm::Return(Some(unit)));

        let vf = fb
            .finish()
            .into_verified_with_interns::<PreAbi>(&env.interns)
            .expect("pre-lowering IR verifies");
        let heap = HeapPlan::default()
            .with_native_vec(true)
            .with_utf16_str(true)
            .with_packed_arr_vec_types(BTreeSet::from([VEC_PAIR_TY]))
            .with_bare_arr_vec_types(BTreeSet::from([VEC_PAIR_TY]))
            .with_no_boxes();
        let plans = WholeProgramPlans {
            heap: &heap,
            ..WholeProgramPlans::default()
        };

        assert!(has_any_candidate_op(vf.as_func()));
        let lowered = lower_native_vec(vf, &env.interns.types, &env.interns, &plans, None)
            .expect("lower_native_vec succeeds");
        assert!(lowered.carrier_policy().allows(Carrier::NativeVec));

        let nv_ops: Vec<&NativeVecOp> = lowered.as_func().blocks[b0]
            .plain_ops
            .iter()
            .filter_map(|op| match &op.kind {
                OpKind::NativeVec(nv) => Some(nv.as_ref()),
                _ => None,
            })
            .collect();
        assert_eq!(nv_ops.len(), 12);
        assert_eq!(
            nv_ops[0].meta.storage,
            NativeVecStorage::TypedArray(TypedArrayKind::I32)
        );
        assert!(matches!(nv_ops[0].action, NativeVecAction::New));
        assert!(matches!(
            nv_ops[1].action,
            NativeVecAction::IntoBoxedSlice { .. }
        ));
        assert!(matches!(
            nv_ops[2].action,
            NativeVecAction::FromArray { .. }
        ));
        assert!(matches!(nv_ops[3].action, NativeVecAction::PushMut { .. }));
        assert!(matches!(nv_ops[4].action, NativeVecAction::Pop { .. }));
        assert!(matches!(nv_ops[5].action, NativeVecAction::Len { .. }));
        assert!(matches!(nv_ops[6].action, NativeVecAction::IsEmpty { .. }));
        assert!(matches!(
            nv_ops[7].action,
            NativeVecAction::SliceToVec { .. }
        ));
        assert_eq!(
            nv_ops[8].meta.storage,
            NativeVecStorage::JsArray {
                mode: NativeVecArrayMode::Bare,
                tracked: false,
                needs_drop: false,
            }
        );
        assert!(matches!(nv_ops[8].action, NativeVecAction::Clear { .. }));
        assert!(nv_ops[8].meta.drop_is_noop);
        assert_eq!(nv_ops[9].meta.storage, NativeVecStorage::Zst);
        assert!(matches!(nv_ops[9].action, NativeVecAction::Clear { .. }));
        assert_eq!(nv_ops[10].meta.storage, NativeVecStorage::Utf16Str);
        assert!(matches!(
            nv_ops[10].action,
            NativeVecAction::Capacity { .. }
        ));
        assert_eq!(nv_ops[11].meta.storage, NativeVecStorage::Utf16Str);
        assert!(matches!(
            nv_ops[11].action,
            NativeVecAction::SliceToVec { .. }
        ));
    }

    #[test]
    fn utf16_typed_array_override_lowers_with_u16_typed_array_storage() {
        let env = make_env();
        // A loop pushing into a local `Vec<u16>` cell and never escaping promotes that local
        // vector into `typed_array_u16_values` under `analyze_func_utf16_chains_with_native_string`.
        let mut fb = mk_builder(vec![U16_TY, BOOL_TY], USIZE_TY, 101);
        let b0 = FuncBuilder::ENTRY;
        let b_loop = fb.block();
        let b_exit = fb.block();
        let p_ch = fb.param(U16_TY, O);
        let p_cond = fb.param(BOOL_TY, O);
        let cell = fb.cell(VEC_U16_TY, false, O);
        fb.effect(b0, OpKind::CellAlloc(cell), O);
        let v_new = fb.op(
            b0,
            std_call_op(&env, 1, StandardOperation::NativeVecNew, vec![]),
            VEC_U16_TY,
            O,
        );
        fb.effect(b0, OpKind::CellStore { cell, v: v_new }, O);
        fb.terminate(b0, RTerm::Goto(BlockTarget::bare(b_loop)));

        let r_mut = fb.op(
            b_loop,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable: true,
            },
            MUT_VEC_U16_TY,
            O,
        );
        fb.effect(
            b_loop,
            std_call_op(&env, 2, StandardOperation::NativeVecPush, vec![r_mut, p_ch]),
            O,
        );
        fb.terminate(
            b_loop,
            RTerm::Switch {
                scrut: p_cond,
                scrut_ty: BOOL_TY,
                cases: vec![SwitchCase::bare(1, b_loop)],
                default: BlockTarget::bare(b_exit),
            },
        );

        let r_ref = fb.op(
            b_exit,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable: false,
            },
            REF_VEC_U16_TY,
            O,
        );
        let v_len = fb.op(
            b_exit,
            std_call_op(&env, 3, StandardOperation::VecLen, vec![r_ref]),
            USIZE_TY,
            O,
        );
        fb.terminate(b_exit, RTerm::Return(Some(v_len)));

        let vf = fb
            .finish()
            .into_verified_with_interns::<PreAbi>(&env.interns)
            .expect("pre-lowering IR verifies");
        let heap = HeapPlan::default()
            .with_native_vec(true)
            .with_utf16_str(true);
        let plans = WholeProgramPlans {
            heap: &heap,
            ..WholeProgramPlans::default()
        };

        let lowered = lower_native_vec(vf, &env.interns.types, &env.interns, &plans, None)
            .expect("lower_native_vec succeeds");
        let push_op = lowered.as_func().blocks[b_loop]
            .plain_ops
            .iter()
            .find_map(|op| match &op.kind {
                OpKind::NativeVec(nv) if matches!(nv.action, NativeVecAction::Push { .. }) => {
                    Some(nv.as_ref())
                }
                _ => None,
            })
            .expect("loop push lowered to OpKind::NativeVec");
        assert_eq!(
            push_op.meta.storage,
            NativeVecStorage::TypedArray(TypedArrayKind::U16),
            "loop-pushed local Vec<u16> must receive TypedArray(U16) override"
        );
    }

    #[test]
    fn invoke_prunes_infallible_and_keeps_throwing_with_materialize_unit() {
        let env = make_env();
        let mut fb = mk_builder(
            vec![MUT_VEC_I32_TY, REF_VEC_I32_TY, I32_TY, MUT_VEC_DROP_TY],
            UNIT_TY,
            102,
        );
        let b0 = FuncBuilder::ENTRY;
        let b1 = fb.block();
        let b2 = fb.block();
        let b3 = fb.block();
        let b4 = fb.block();
        let b_unw = fb.block();

        let p_mut_i32 = fb.param(MUT_VEC_I32_TY, O);
        let p_ref_i32 = fb.param(REF_VEC_I32_TY, O);
        let p_elem = fb.param(I32_TY, O);
        let p_mut_drop = fb.param(MUT_VEC_DROP_TY, O);

        // b0: infallible Invoke(VecLen) -> must prune to plain op + Goto(b1)
        let _v_len = fb.invoke_op(
            b0,
            CallLikeThrowingOpKind::Call {
                callee: hook_callee(&env, 1),
                args: vec![p_ref_i32],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::VecLen),
            },
            USIZE_TY,
            O,
            BlockTarget::bare(b1),
            BlockTarget::bare(b_unw),
        );

        // b1: infallible Invoke(VecClear on i32, drop_is_noop=true) with unused unit result ->
        // must prune to Goto(b2) and drop/compact the unused unit result.
        let _v_clear_u = fb.invoke_op(
            b1,
            CallLikeThrowingOpKind::Call {
                callee: hook_callee(&env, 2),
                args: vec![p_mut_i32],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::VecClear),
            },
            UNIT_TY,
            O,
            BlockTarget::bare(b2),
            BlockTarget::bare(b_unw),
        );

        // b2: throwing Invoke(NativeVecPush) whose unit result IS used in b3 -> keeps Invoke and
        // prepends ConstTree::Unit at b3.plain_ops[0].
        let v_push_u = fb.invoke_op(
            b2,
            CallLikeThrowingOpKind::Call {
                callee: hook_callee(&env, 3),
                args: vec![p_mut_i32, p_elem],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
            },
            UNIT_TY,
            O,
            BlockTarget::bare(b3),
            BlockTarget::bare(b_unw),
        );

        // b3: uses v_push_u via Copy, then throwing Invoke(VecClear on DropItem, drop_is_noop=false)
        let v_used = fb.op(b3, OpKind::Copy(v_push_u), UNIT_TY, O);
        fb.invoke_effect(
            b3,
            ThrowingOpKind::Call {
                callee: hook_callee(&env, 4),
                args: vec![p_mut_drop],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::VecClear),
            },
            O,
            BlockTarget::bare(b4),
            BlockTarget::bare(b_unw),
        );

        fb.terminate(b4, RTerm::Return(Some(v_used)));
        fb.terminate(b_unw, RTerm::Throw(None));

        let vf = fb
            .finish()
            .into_verified_with_interns::<PreAbi>(&env.interns)
            .expect("pre-lowering IR verifies");
        let heap = HeapPlan::default().with_native_vec(true);
        let drop_glue = BTreeMap::from([(DROP_STRUCT_TY, "drop_DropItem".to_owned())]);
        let plans = WholeProgramPlans {
            heap: &heap,
            drop_glue: &drop_glue,
            track_panic_unwind: true,
            ..WholeProgramPlans::default()
        };

        let lowered = lower_native_vec(vf, &env.interns.types, &env.interns, &plans, None)
            .expect("lower_native_vec verifies cleanly");
        let f = lowered.as_func();

        // b0 pruned to Goto(b1) with plain Len op
        assert!(matches!(f.blocks[b0].term, RTerm::Goto(ref t) if t.block == b1));
        assert!(matches!(
            f.blocks[b0].plain_ops.last().map(|op| &op.kind),
            Some(OpKind::NativeVec(nv)) if matches!(nv.action, NativeVecAction::Len { .. })
        ));

        // b1 pruned to Goto(b2) with plain Clear(drop_is_noop=true) (unused unit result compacted)
        assert!(matches!(f.blocks[b1].term, RTerm::Goto(ref t) if t.block == b2));
        assert!(matches!(
            f.blocks[b1].plain_ops.last().map(|op| &op.kind),
            Some(OpKind::NativeVec(nv))
                if matches!(nv.action, NativeVecAction::Clear { .. }) && nv.meta.drop_is_noop
        ));

        // b2 stayed RTerm::Invoke with CallLikeThrowingOpKind::NativeVec(Push) and result=None,
        // and b3[0] materialized ConstTree::Unit before Copy.
        match &f.blocks[b2].term {
            RTerm::Invoke { op, normal, .. } => {
                assert_eq!(normal.block, b3);
                assert_eq!(op.result(), None);
                assert!(matches!(
                    &op.as_op().kind,
                    OpKind::NativeVec(nv) if matches!(nv.action, NativeVecAction::Push { .. })
                ));
            }
            other => panic!("expected throwing Push to remain RTerm::Invoke, got {other:?}"),
        }
        assert!(matches!(
            f.blocks[b3].plain_ops.first().map(|op| &op.kind),
            Some(OpKind::Const(ConstTree::Unit))
        ));

        // b3 stayed RTerm::Invoke with Clear(drop_is_noop=false)
        match &f.blocks[b3].term {
            RTerm::Invoke { op, normal, .. } => {
                assert_eq!(normal.block, b4);
                assert!(matches!(
                    &op.as_op().kind,
                    OpKind::NativeVec(nv)
                        if matches!(nv.action, NativeVecAction::Clear { .. }) && !nv.meta.drop_is_noop
                ));
            }
            other => panic!("expected droppable Clear to remain RTerm::Invoke, got {other:?}"),
        }
    }

    #[test]
    fn fails_closed_on_baseline_soa_disqualified_flat_abi_and_unavailable_drop() {
        let env = make_env();
        let mut fb = mk_builder(
            vec![
                MUT_VEC_CUSTOM_TY,
                MUT_VEC_PAIR_TY,
                MUT_VEC_I32_TY,
                MUT_VEC_DROP_TY,
                I32_TY,
            ],
            UNIT_TY,
            103,
        );
        let b0 = FuncBuilder::ENTRY;
        let p_custom = fb.param(MUT_VEC_CUSTOM_TY, O);
        let p_pair = fb.param(MUT_VEC_PAIR_TY, O);
        let p_i32 = fb.param(MUT_VEC_I32_TY, O);
        let p_drop = fb.param(MUT_VEC_DROP_TY, O);
        let p_elem = fb.param(I32_TY, O);

        // 1. Custom allocator Vec -> Baseline
        fb.effect(
            b0,
            std_call_op(&env, 1, StandardOperation::VecClear, vec![p_custom]),
            O,
        );
        // 2. SoA-planned Vec<Pair> -> Soa
        fb.effect(
            b0,
            std_call_op(&env, 2, StandardOperation::VecClear, vec![p_pair]),
            O,
        );
        // 3. Disqualified Vec<i32> -> Baseline
        fb.effect(
            b0,
            std_call_op(
                &env,
                3,
                StandardOperation::NativeVecPush,
                vec![p_i32, p_elem],
            ),
            O,
        );
        // 4. Flat-ABI direct callee on eligible Vec<DropItem> (GrowOne)
        fb.effect(
            b0,
            std_call_op(&env, 4, StandardOperation::NativeVecGrowOne, vec![p_drop]),
            O,
        );
        // 5. Vec<DropItem>::clear with drop glue absent -> VecElemDrop::Unavailable
        fb.effect(
            b0,
            std_call_op(&env, 5, StandardOperation::VecClear, vec![p_drop]),
            O,
        );
        let unit = fb.op(b0, OpKind::Const(ConstTree::Unit), UNIT_TY, O);
        fb.terminate(b0, RTerm::Return(Some(unit)));

        let vf = fb
            .finish()
            .into_verified_with_interns::<PreAbi>(&env.interns)
            .expect("pre-lowering IR verifies");
        let soa = make_pair_soa_plan();
        let heap = HeapPlan::default()
            .with_native_vec(true)
            .with_vec_internally_accessed(BTreeSet::from([VEC_I32_TY]));
        let abi = AbiPlan::for_target_test(
            hook_item(4),
            JsName::new("vec_hook".to_owned()),
            FlatSig::from_parts(
                vec![Some(FlatParam::i64_pair(MUT_VEC_DROP_TY))],
                FlatReturnMode::Canonical,
            ),
        );
        let plans = WholeProgramPlans {
            heap: &heap,
            soa: Some(&soa),
            track_panic_unwind: true,
            ..WholeProgramPlans::default()
        };

        let borrowed =
            lower_native_vec_borrowed(&vf, &env.interns.types, &env.interns, &plans, Some(&abi))
                .expect("borrowed fails closed cleanly");
        assert!(
            borrowed.is_none(),
            "zero-rewrite functions must not clone or commit Carrier::NativeVec"
        );

        let lowered = lower_native_vec(vf, &env.interns.types, &env.interns, &plans, Some(&abi))
            .expect("owned fails closed cleanly");
        assert!(!lowered.carrier_policy().allows(Carrier::NativeVec));
        assert!(
            lowered.as_func().blocks[b0]
                .plain_ops
                .iter()
                .all(|op| !matches!(op.kind, OpKind::NativeVec(_))),
            "all 5 ineligible calls must remain untouched as OpKind::Call"
        );
    }
}
