//! Lowers eligible Structure-of-Arrays (SoA) `alloc::vec::Vec<T, Global>`, slice reverse, and
//! SoA pointer/slice intrinsic operations into explicit typed OSSA [`OpKind::SoaVec`] /
//! [`CallLikeThrowingOpKind::SoaVec`] operations under [`CarrierCommit::allowing(Carrier::SoaVec)`].
//!
//! Runs after whole-program representation and layout plans (`HeapPlan`, `SoaPlan`, and `AbiPlan`)
//! are final, immediately after [`crate::opt::native_vec_lower`] and before the Phase C SSA
//! optimization pipeline so GVN, LICM, DCE, PEA, `copy_elide`, and expression fusion optimize
//! explicit `SoaVec` operations directly, with an O(1)-guarded fallback in `lower::js::function`
//! for `dev`, `SizeProbe`, and standalone unit tests.
//!
//! Soundness invariants:
//! - Only [`VecRepr::Soa`] vectors (and slice/pointer operations whose element type is selected by
//!   [`SoaPlan`]) are lowered; [`VecRepr::Baseline`] and flat [`VecRepr::Native`] operations remain
//!   untouched.
//! - `StandardOperation::NativeVecFromRawParts` is never lowered (SoA forbids `from_raw_parts`;
//!   leaving it intact preserves normal decline behavior if ever reachable).
//! - Direct callees with flattened ABI signatures in [`AbiPlan`] are skipped.
//! - Every fail-closed precondition of `emit/soa_vec` is checked up front so committed
//!   [`SoaVecOp`]s never need to fall back to the original Rust `Call`/`Intrinsic`/`Invoke`.
//! - `RTerm::Invoke` lowering handles both infallible (`!soa_op.may_unwind()` -> plain op +
//!   `RTerm::Goto(normal)`) and throwing (`soa_op.may_unwind()` -> in-place
//!   `CallLikeThrowingOpKind::SoaVec`) operations. Plain rewrites are always applied in reverse
//!   `op_idx` order before invoke rewrites so prepending `ConstTree::Unit` at index `0` of a
//!   private `normal.block` never shifts any plain rewrite index.

use mires_jir_ssa::repr::{
    CallLikeThrowingOpKind, Carrier, CarrierCommit, Func, FuncMut, FuncStage, InvokeOp, Op, OpKind,
    RBlockId, RCallee, RTerm, SoaVecAction, SoaVecMeta, SoaVecOp, ValueId, VerifiedFunc,
};
use mires_jsast::jsast;
use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::{Interns, StrId};
use mires_object::jir::origin::{CallerLocation, OriginId};
use mires_object::jir::semantic::{CallSemantic, ConstTree, StandardOperation};
use mires_object::jir::types::{AdtKind, FieldIdx, IntWidth, TypeId, TypeKind, TypeTable};

use crate::jir::decline::{Decline, LowerDecline, OpClass};
use crate::lower::js::value;
use crate::lower::WholeProgramPlans;
use crate::plan::abi_flat::AbiPlan;
use crate::plan::soa_vec::{SoaLayout, SoaPlan};
use crate::plan::vec_repr::VecRepr;

/// Fast read-only scan checking whether `func` contains any candidate SoA `Vec<T, Global>`,
/// slice reverse, or SoA intrinsic operation that [`lower_soa_vec`] may lower into
/// [`OpKind::SoaVec`] / [`CallLikeThrowingOpKind::SoaVec`].
pub(crate) fn has_any_candidate_op(func: &Func) -> bool {
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Call {
                    semantic: CallSemantic::Standard(std_op),
                    ..
                } if is_candidate_std_op(*std_op) => return true,
                OpKind::Intrinsic { args, .. } if matches!(args.len(), 2 | 3) => return true,
                _ => {}
            }
        }
    }
    false
}

/// Lowers eligible Structure-of-Arrays (SoA) plain calls, intrinsics, and invokes in `func` into
/// verified [`OpKind::SoaVec`] / [`CallLikeThrowingOpKind::SoaVec`] operations.
///
/// Exits in O(1) when `!plans.heap.native_vec_enabled()` or `plans.soa` is empty, and in a single
/// read-only scan without allocation or re-verification when `func` contains no eligible ops.
pub(crate) fn lower_soa_vec<S: FuncStage>(
    func: VerifiedFunc<S>,
    table: &TypeTable,
    interns: &Interns,
    plans: &WholeProgramPlans<'_>,
    abi: Option<&AbiPlan>,
) -> Result<VerifiedFunc<S>, Decline> {
    if !plans.heap.native_vec_enabled() {
        return Ok(func);
    }
    let Some(soa) = plans.soa.filter(|s| !s.is_empty()) else {
        return Ok(func);
    };
    let raw = func.as_func();
    if !has_any_candidate_op(raw) {
        return Ok(func);
    }
    let plan = build_rewrite_plan(raw, table, interns, plans, soa, abi);
    if plan.is_empty() {
        return Ok(func);
    }
    commit_rewrite_plan(func, interns, plan)
}

/// Like [`lower_soa_vec`], but borrows `func` and only clones when at least one eligible operation
/// will be rewritten (avoiding clones in `dev`/`SizeProbe` for functions with no SoA rewrites).
pub(crate) fn lower_soa_vec_borrowed<S: FuncStage>(
    func: &VerifiedFunc<S>,
    table: &TypeTable,
    interns: &Interns,
    plans: &WholeProgramPlans<'_>,
    abi: Option<&AbiPlan>,
) -> Result<Option<VerifiedFunc<S>>, Decline> {
    if !plans.heap.native_vec_enabled() {
        return Ok(None);
    }
    let Some(soa) = plans.soa.filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    let raw = func.as_func();
    if !has_any_candidate_op(raw) {
        return Ok(None);
    }
    let plan = build_rewrite_plan(raw, table, interns, plans, soa, abi);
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
        .try_commit_carriers_with_interns(interns, CarrierCommit::allowing(Carrier::SoaVec), |fm| {
            apply_func_rewrites(fm, plan)
        })
        .map_err(|err| {
            Decline::Lower(LowerDecline::Other {
                op: OpClass::Region,
                detail: format!("opt/soa_vec_lower: {err}"),
            })
        })?;
    Ok(verified)
}

#[inline]
fn is_candidate_std_op(op: StandardOperation) -> bool {
    (op.is_native_vec() && op != StandardOperation::NativeVecFromRawParts)
        || matches!(
            op,
            StandardOperation::VecAsSlice
                | StandardOperation::VecClear
                | StandardOperation::VecTruncate
                | StandardOperation::VecSwapRemove
                | StandardOperation::VecResize
                | StandardOperation::SliceReverse
                | StandardOperation::SliceRevSwap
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
            | StandardOperation::VecClear
            | StandardOperation::VecTruncate
            | StandardOperation::VecResize
            | StandardOperation::SliceReverse
            | StandardOperation::SliceRevSwap
    )
}

#[inline]
fn is_effect_only_candidate_intrinsic(name: &str) -> bool {
    matches!(
        name,
        "typed_swap_nonoverlapping"
            | "copy"
            | "copy_nonoverlapping"
            | "volatile_copy_memory"
            | "volatile_copy_nonoverlapping_memory"
    )
}

fn needs_use_counts(func: &Func, interns: &Interns) -> bool {
    for block in &func.blocks {
        for op in block.all_ops() {
            if op.result.is_some() {
                match &op.kind {
                    OpKind::Call {
                        semantic: CallSemantic::Standard(std_op),
                        ..
                    } if is_effect_only_candidate_std_op(*std_op) => return true,
                    OpKind::Intrinsic { name, args, .. }
                        if matches!(args.len(), 2 | 3)
                            && interns
                                .str(*name)
                                .is_some_and(is_effect_only_candidate_intrinsic) =>
                    {
                        return true;
                    }
                    _ => {}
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

struct LowerPlanCtx<'a> {
    func: &'a Func,
    table: &'a TypeTable,
    interns: &'a Interns,
    plans: &'a WholeProgramPlans<'a>,
    soa: &'a SoaPlan,
    abi: Option<&'a AbiPlan>,
    use_counts: Option<IndexVec<ValueId, u32>>,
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
    soa_op: SoaVecOp,
}

struct InvokeRewrite {
    block: RBlockId,
    origin: OriginId,
    result: ResultPlan,
    soa_op: SoaVecOp,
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
    soa: &SoaPlan,
    abi: Option<&AbiPlan>,
) -> RewritePlan {
    let use_counts = needs_use_counts(func, interns).then(|| count_value_uses(func));
    let ctx = LowerPlanCtx {
        func,
        table,
        interns,
        plans,
        soa,
        abi,
        use_counts,
    };
    plan_func_rewrites(&ctx)
}

fn plan_func_rewrites(ctx: &LowerPlanCtx<'_>) -> RewritePlan {
    let mut plan = RewritePlan::default();
    let func = ctx.func;
    for (block_id, block) in func.blocks.iter_enumerated() {
        for (op_idx, op) in block.plain_ops.iter().enumerate() {
            if let Some((soa_op, result)) = plan_op_rewrite(ctx, op) {
                if matches!(result, ResultPlan::DropUnused) {
                    plan.needs_compact = true;
                }
                plan.plain.push(PlainRewrite {
                    block: block_id,
                    op_idx,
                    origin: op.origin,
                    result,
                    soa_op,
                });
            }
        }
        if let RTerm::Invoke { op, .. } = &block.term {
            let invoke_as_op = op.as_op();
            if let Some((soa_op, result)) = plan_op_rewrite(ctx, invoke_as_op) {
                if matches!(result, ResultPlan::DropUnused) {
                    plan.needs_compact = true;
                }
                plan.invokes.push(InvokeRewrite {
                    block: block_id,
                    origin: invoke_as_op.origin,
                    result,
                    soa_op,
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
            kind: OpKind::SoaVec(Box::new(rw.soa_op)),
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
    //      `CallLikeThrowingOpKind::SoaVec`; `MaterializeUnit(v)` prepends `ConstTree::Unit`
    //      at index 0 of `normal.block` (safe because `VerifiedFunc` guarantees `normal.block` is
    //      distinct from `rw.block` and has `rw.block` as its sole predecessor).
    for rw in plan.invokes {
        let new_result = match rw.result {
            ResultPlan::Keep(v) => Some(v),
            ResultPlan::None | ResultPlan::DropUnused | ResultPlan::MaterializeUnit(_) => None,
        };
        if !rw.soa_op.may_unwind() {
            let term = std::mem::replace(fm.term_mut(rw.block), RTerm::Unreachable);
            let RTerm::Invoke { normal, .. } = term else {
                unreachable!("planned Invoke rewrite must target an RTerm::Invoke block");
            };
            let ops = fm.plain_ops_mut(rw.block);
            ops.push(Op {
                result: new_result,
                origin: rw.origin,
                kind: OpKind::SoaVec(Box::new(rw.soa_op)),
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
                    CallLikeThrowingOpKind::SoaVec(Box::new(rw.soa_op)),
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

fn plan_op_rewrite(ctx: &LowerPlanCtx<'_>, op: &Op) -> Option<(SoaVecOp, ResultPlan)> {
    match &op.kind {
        OpKind::Call {
            callee,
            args,
            track_caller,
            semantic: CallSemantic::Standard(std_op),
        } => {
            if !is_candidate_std_op(*std_op) {
                return None;
            }
            // Match `call/mod.rs` flat-ABI guard: never intercept a direct callee whose physical
            // signature was rewritten by `AbiPlan`.
            if let RCallee::Direct { item, .. } = callee {
                if ctx
                    .abi
                    .and_then(|abi| abi.call_signature(*item))
                    .is_some_and(|sig| {
                        sig.result.is_some() || sig.params.iter().any(Option::is_some)
                    })
                {
                    return None;
                }
            }
            if matches!(
                *std_op,
                StandardOperation::SliceReverse | StandardOperation::SliceRevSwap
            ) {
                plan_slice_reverse_rewrite(ctx, op, callee, *track_caller, *std_op, args)
            } else {
                plan_vec_call_rewrite(ctx, op, *std_op, args)
            }
        }
        OpKind::Intrinsic { name, args, .. } => plan_intrinsic_rewrite(ctx, op, *name, args),
        _ => None,
    }
}

struct ResolvedSoaVec<'a> {
    vec_ty: TypeId,
    elem_ty: TypeId,
    layout: &'a SoaLayout,
}

fn elem_is_valid_soa(table: &TypeTable, elem_ty: TypeId) -> bool {
    table.get(elem_ty).is_some_and(|d| !d.layout.is_zst())
}

fn plan_vec_call_rewrite(
    ctx: &LowerPlanCtx<'_>,
    op: &Op,
    std_op: StandardOperation,
    args: &[ValueId],
) -> Option<(SoaVecOp, ResultPlan)> {
    let raw_vec_ty = resolve_vec_target_ty(ctx, op, std_op, args)?;
    let VecRepr::Soa {
        vec_ty,
        elem_ty,
        layout,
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
    ctx.table.get(vec_ty)?;
    if !elem_is_valid_soa(ctx.table, elem_ty) {
        return None;
    }

    let resolved = ResolvedSoaVec {
        vec_ty,
        elem_ty,
        layout,
    };
    let action = extract_vec_action(ctx, op, std_op, args, resolved)?;
    let result_plan = plan_op_result(ctx, op.result, &action)?;

    let soa_op = SoaVecOp {
        meta: SoaVecMeta {
            vec_ty: Some(vec_ty),
            elem_ty,
            has_js_ref_cols: layout.has_js_ref_cols(),
        },
        action,
    };
    Some((soa_op, result_plan))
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
        | StandardOperation::NativeVecFromArray => Some(ctx.func.values.get(op.result?)?.ty),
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

fn extract_vec_action(
    ctx: &LowerPlanCtx<'_>,
    op: &Op,
    std_op: StandardOperation,
    args: &[ValueId],
    v: ResolvedSoaVec<'_>,
) -> Option<SoaVecAction> {
    match std_op {
        StandardOperation::NativeVecNew => {
            if !args.is_empty() {
                return None;
            }
            Some(SoaVecAction::New)
        }
        StandardOperation::NativeVecWithCapacity => {
            let [cap] = args else { return None };
            Some(SoaVecAction::WithCapacity { cap: *cap })
        }
        StandardOperation::NativeVecFromElemZeroed => {
            let [len] = args else { return None };
            Some(SoaVecAction::FromElemZeroed { len: *len })
        }
        StandardOperation::NativeVecFromArray => {
            let [array] = args else { return None };
            let arr_ty = ctx.func.values.get(*array)?.ty;
            let TypeKind::Array { element, .. } =
                ctx.table.get(ctx.table.peeled(arr_ty)).map(|d| &d.kind)?
            else {
                return None;
            };
            if ctx.table.peeled(*element) != ctx.table.peeled(v.elem_ty) {
                return None;
            }
            Some(SoaVecAction::FromArray { array: *array })
        }
        StandardOperation::NativeVecCapacity => {
            let [vec] = args else { return None };
            Some(SoaVecAction::Capacity { vec: *vec })
        }
        StandardOperation::NativeVecAsPtr => {
            let [vec] = args else { return None };
            Some(SoaVecAction::AsPtr { vec: *vec })
        }
        StandardOperation::NativeVecAsMutPtr => {
            let [vec] = args else { return None };
            Some(SoaVecAction::AsMutPtr { vec: *vec })
        }
        StandardOperation::NativeVecAsSlice | StandardOperation::VecAsSlice => {
            let [vec] = args else { return None };
            Some(SoaVecAction::AsSlice { vec: *vec })
        }
        StandardOperation::NativeVecAsMutSlice => {
            let [vec] = args else { return None };
            Some(SoaVecAction::AsMutSlice { vec: *vec })
        }
        StandardOperation::NativeVecReserve => {
            let [vec, used, additional] = args else {
                return None;
            };
            Some(SoaVecAction::Reserve {
                vec: *vec,
                used: *used,
                additional: *additional,
            })
        }
        StandardOperation::NativeVecReserveExact => {
            let [vec, used, additional] = args else {
                return None;
            };
            Some(SoaVecAction::ReserveExact {
                vec: *vec,
                used: *used,
                additional: *additional,
            })
        }
        StandardOperation::NativeVecTryReserve => {
            let [vec, used, additional] = args else {
                return None;
            };
            Some(SoaVecAction::TryReserve {
                vec: *vec,
                used: *used,
                additional: *additional,
            })
        }
        StandardOperation::NativeVecTryReserveExact => {
            let [vec, used, additional] = args else {
                return None;
            };
            Some(SoaVecAction::TryReserveExact {
                vec: *vec,
                used: *used,
                additional: *additional,
            })
        }
        StandardOperation::NativeVecShrinkTo => {
            let [vec, target] = args else { return None };
            Some(SoaVecAction::ShrinkTo {
                vec: *vec,
                target: *target,
            })
        }
        StandardOperation::NativeVecTryShrinkTo => {
            let [vec, target] = args else { return None };
            Some(SoaVecAction::TryShrinkTo {
                vec: *vec,
                target: *target,
            })
        }
        StandardOperation::NativeVecGrowOne => {
            let [vec] = args else { return None };
            Some(SoaVecAction::GrowOne { vec: *vec })
        }
        StandardOperation::NativeVecPush => {
            let [vec, elem] = args else { return None };
            Some(SoaVecAction::Push {
                vec: *vec,
                elem: *elem,
            })
        }
        StandardOperation::NativeVecPushMut => {
            let [vec, elem] = args else { return None };
            Some(SoaVecAction::PushMut {
                vec: *vec,
                elem: *elem,
            })
        }
        StandardOperation::NativeVecPop => {
            let [vec] = args else { return None };
            let res = op.result?;
            let ret_ty = ctx.func.values.get(res)?.ty;
            if !can_lower_pop_result(ctx.table, ctx.interns, ret_ty) {
                return None;
            }
            Some(SoaVecAction::Pop { vec: *vec })
        }
        StandardOperation::NativeVecIntoBoxedSlice => {
            let [vec] = args else { return None };
            let arg_ty = ctx.func.values.get(*vec)?.ty;
            if ctx.table.peeled(arg_ty) != v.vec_ty {
                return None;
            }
            Some(SoaVecAction::IntoBoxedSlice { vec: *vec })
        }
        StandardOperation::VecClear => {
            let [vec] = args else { return None };
            Some(SoaVecAction::Clear { vec: *vec })
        }
        StandardOperation::VecTruncate => {
            let [vec, len] = args else { return None };
            Some(SoaVecAction::Truncate {
                vec: *vec,
                len: *len,
            })
        }
        StandardOperation::VecSwapRemove => {
            let [vec, index] = args else { return None };
            Some(SoaVecAction::SwapRemove {
                vec: *vec,
                index: *index,
            })
        }
        StandardOperation::VecResize => {
            let [vec, new_len, val] = args else {
                return None;
            };
            if !v.layout.supports_soa_vec_resize(ctx.table) {
                return None;
            }
            Some(SoaVecAction::Resize {
                vec: *vec,
                new_len: *new_len,
                val: *val,
            })
        }
        _ => None,
    }
}

fn plan_slice_reverse_rewrite(
    ctx: &LowerPlanCtx<'_>,
    op: &Op,
    callee: &RCallee,
    track_caller: CallerLocation,
    std_op: StandardOperation,
    args: &[ValueId],
) -> Option<(SoaVecOp, ResultPlan)> {
    // Match `call/mod.rs` + `call/slice_ops.rs` preconditions: untracked direct core call with
    // ZST/empty result.
    if track_caller.is_tracked() {
        return None;
    }
    let RCallee::Direct { item, .. } = callee else {
        return None;
    };
    if ctx.plans.items.get(item).is_some_and(|e| !e.is_core) {
        return None;
    }
    if op.result.is_some_and(|r| {
        ctx.func
            .values
            .get(r)
            .is_none_or(|def| !ctx.table.is_zst(def.ty))
    }) {
        return None;
    }

    let (action, elem_ty, layout) = match std_op {
        StandardOperation::SliceReverse => {
            let [slice] = args else { return None };
            let slice_ty = ctx.table.peeled(ctx.func.values.get(*slice)?.ty);
            let Some(TypeKind::Reference {
                pointee,
                mutable: true,
            }) = value::kind(ctx.table, slice_ty)
            else {
                return None;
            };
            let Some(TypeKind::Slice(elem_ty)) = value::kind(ctx.table, ctx.table.peeled(*pointee))
            else {
                return None;
            };
            let layout = ctx.soa.get(ctx.table, *elem_ty)?;
            (
                SoaVecAction::SliceReverse { slice: *slice },
                *elem_ty,
                layout,
            )
        }
        StandardOperation::SliceRevSwap => {
            let [a, b, count] = args else { return None };
            let (
                Some(TypeKind::RawPointer {
                    pointee: elem_a,
                    mutable: true,
                }),
                Some(TypeKind::RawPointer {
                    pointee: elem_b,
                    mutable: true,
                }),
            ) = (
                value::kind(ctx.table, ctx.table.peeled(ctx.func.values.get(*a)?.ty)),
                value::kind(ctx.table, ctx.table.peeled(ctx.func.values.get(*b)?.ty)),
            )
            else {
                return None;
            };
            if ctx.table.peeled(*elem_a) != ctx.table.peeled(*elem_b) {
                return None;
            }
            let layout = ctx.soa.get(ctx.table, *elem_a)?;
            (
                SoaVecAction::SliceRevSwap {
                    a: *a,
                    b: *b,
                    count: *count,
                },
                *elem_a,
                layout,
            )
        }
        _ => return None,
    };

    if !elem_is_valid_soa(ctx.table, elem_ty) {
        return None;
    }
    let result_plan = plan_op_result(ctx, op.result, &action)?;

    let soa_op = SoaVecOp {
        meta: SoaVecMeta {
            vec_ty: None,
            elem_ty,
            has_js_ref_cols: layout.has_js_ref_cols(),
        },
        action,
    };
    Some((soa_op, result_plan))
}

fn plan_intrinsic_rewrite(
    ctx: &LowerPlanCtx<'_>,
    op: &Op,
    name_id: StrId,
    args: &[ValueId],
) -> Option<(SoaVecOp, ResultPlan)> {
    let name = ctx.interns.str(name_id)?;
    let (action, elem_ty, layout) = match name {
        "slice_get_unchecked" => {
            let [slice, index] = args else { return None };
            let pointee = ref_pointee_of_val(ctx.func, ctx.table, *slice)?;
            let Some(TypeKind::Slice(elem_ty)) = value::kind(ctx.table, ctx.table.peeled(pointee))
            else {
                return None;
            };
            let layout = ctx.soa.get(ctx.table, *elem_ty)?;
            (
                SoaVecAction::SliceGetUnchecked {
                    slice: *slice,
                    index: *index,
                },
                *elem_ty,
                layout,
            )
        }
        "typed_swap_nonoverlapping" => {
            let [a, b] = args else { return None };
            let elem_ty = ref_pointee_of_val(ctx.func, ctx.table, *a)?;
            // Verifier requires both operands to be pointers/references.
            ref_pointee_of_val(ctx.func, ctx.table, *b)?;
            let layout = ctx.soa.get(ctx.table, elem_ty)?;
            (
                SoaVecAction::TypedSwapNonoverlapping { a: *a, b: *b },
                elem_ty,
                layout,
            )
        }
        "copy"
        | "copy_nonoverlapping"
        | "volatile_copy_memory"
        | "volatile_copy_nonoverlapping_memory" => {
            let [a0, a1, count] = args else { return None };
            let nonoverlapping = matches!(
                name,
                "copy_nonoverlapping" | "volatile_copy_nonoverlapping_memory"
            );
            let volatile = matches!(
                name,
                "volatile_copy_memory" | "volatile_copy_nonoverlapping_memory"
            );
            let (src, dst) = if volatile { (*a1, *a0) } else { (*a0, *a1) };
            let elem_ty = ref_pointee_of_val(ctx.func, ctx.table, src)?;
            // Verifier requires both `src` and `dst` to be pointers/references.
            ref_pointee_of_val(ctx.func, ctx.table, dst)?;
            let layout = ctx.soa.get(ctx.table, elem_ty)?;
            (
                SoaVecAction::PtrCopy {
                    src,
                    dst,
                    count: *count,
                    nonoverlapping,
                    volatile,
                },
                elem_ty,
                layout,
            )
        }
        _ => return None,
    };

    if !elem_is_valid_soa(ctx.table, elem_ty) {
        return None;
    }
    let result_plan = plan_op_result(ctx, op.result, &action)?;

    let soa_op = SoaVecOp {
        meta: SoaVecMeta {
            vec_ty: None,
            elem_ty,
            has_js_ref_cols: layout.has_js_ref_cols(),
        },
        action,
    };
    Some((soa_op, result_plan))
}

fn plan_op_result(
    ctx: &LowerPlanCtx<'_>,
    result: Option<ValueId>,
    action: &SoaVecAction,
) -> Option<ResultPlan> {
    if action.produces_value() {
        let res = result?;
        match action {
            SoaVecAction::TryReserve { .. }
            | SoaVecAction::TryReserveExact { .. }
            | SoaVecAction::TryShrinkTo { .. }
                if !value_is_bool(ctx.func, ctx.table, res) =>
            {
                return None;
            }
            SoaVecAction::Capacity { .. } if !value_is_usize(ctx.func, ctx.table, res) => {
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
    if variants.len() != 2 {
        return false;
    }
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

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::num::NonZeroU64;

    use mires_jir_ssa::repr::{BlockTarget, FuncBuilder, PreAbi};
    use mires_object::index_vec::Idx;
    use mires_object::item::JsName;
    use mires_object::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature};
    use mires_object::jir::types::{
        EnumBoundaryKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, HeapAllocator,
        JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary, PointerForm, StructCandidate,
        StructMeta, TypeDescriptor, VariantDescriptor, WireEnumRepr,
    };

    use super::*;
    use crate::analysis::heap::HeapPlan;
    use crate::plan::abi_flat::{FlatParam, FlatReturnMode, FlatSig};
    use crate::plan::soa_vec::{
        SoaAggregate, SoaAggregateKind, SoaChild, SoaChildKind, SoaColIdx, SoaField, SoaFieldKey,
        SoaFields, SoaScalar,
    };

    const O: OriginId = OriginId(0);
    const UNIT_TY: TypeId = TypeId(1);
    const BOOL_TY: TypeId = TypeId(2);
    const USIZE_TY: TypeId = TypeId(3);
    const I32_TY: TypeId = TypeId(4);
    const GLOBAL_TY: TypeId = TypeId(5);
    const PAIR_TY: TypeId = TypeId(10);
    const VEC_PAIR_TY: TypeId = TypeId(11);
    const REF_VEC_PAIR_TY: TypeId = TypeId(12);
    const MUT_VEC_PAIR_TY: TypeId = TypeId(13);
    const OPT_PAIR_TY: TypeId = TypeId(14);
    const ARR_PAIR_2_TY: TypeId = TypeId(15);
    const SLICE_PAIR_TY: TypeId = TypeId(16);
    const REF_SLICE_PAIR_TY: TypeId = TypeId(17);
    const MUT_SLICE_PAIR_TY: TypeId = TypeId(18);
    const BOX_SLICE_PAIR_TY: TypeId = TypeId(19);
    const PTR_PAIR_TY: TypeId = TypeId(20);
    const MUT_PTR_PAIR_TY: TypeId = TypeId(21);
    const REF_PAIR_TY: TypeId = TypeId(22);
    const MUT_PAIR_TY: TypeId = TypeId(23);
    const VEC_I32_TY: TypeId = TypeId(30);
    const MUT_VEC_I32_TY: TypeId = TypeId(31);
    const VEC_PAIR_CUSTOM_TY: TypeId = TypeId(32);
    const MUT_VEC_PAIR_CUSTOM_TY: TypeId = TypeId(33);
    const IND_OBJ_TY: TypeId = TypeId(40);
    const REF_PAIR_NO_RESIZE_TY: TypeId = TypeId(41);
    const VEC_NO_RESIZE_TY: TypeId = TypeId(42);
    const MUT_VEC_NO_RESIZE_TY: TypeId = TypeId(43);

    struct SoaTestEnv {
        interns: Interns,
        s_fn: StrId,
        s_slice_get_unchecked: StrId,
        s_typed_swap: StrId,
        s_copy: StrId,
        s_copy_nonoverlapping: StrId,
        s_volatile_copy: StrId,
        s_volatile_copy_nonoverlapping: StrId,
    }

    #[expect(
        clippy::too_many_lines,
        reason = "test fixture registers all SoA element, Vec, slice, pointer, and Option types"
    )]
    fn make_env() -> SoaTestEnv {
        let mut interns = Interns::default();
        let s_fn = interns.intern_str("soa_hook");
        let s_slice_get_unchecked = interns.intern_str("slice_get_unchecked");
        let s_typed_swap = interns.intern_str("typed_swap_nonoverlapping");
        let s_copy = interns.intern_str("copy");
        let s_copy_nonoverlapping = interns.intern_str("copy_nonoverlapping");
        let s_volatile_copy = interns.intern_str("volatile_copy_memory");
        let s_volatile_copy_nonoverlapping =
            interns.intern_str("volatile_copy_nonoverlapping_memory");
        let s_vec = interns.intern_str("Vec");
        let s_buf = interns.intern_str("buf");
        let s_len = interns.intern_str("len");
        let s_pair = interns.intern_str("Pair");
        let s_ref_pair = interns.intern_str("RefPair");
        let s_ind = interns.intern_str("IndObj");
        let s_x = interns.intern_str("x");
        let s_y = interns.intern_str("y");
        let s_global = interns.intern_str("Global");
        let s_opt = interns.intern_str("Option");
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_box = interns.intern_str("Box");
        let s_f0 = interns.intern_str("0");

        let nz1 = NonZeroU64::new(1).unwrap();
        let nz4 = NonZeroU64::new(4).unwrap();
        let sz1 = LayoutFacts::sized(1, nz1);
        let sz4 = LayoutFacts::sized(4, nz4);
        let sz8 = LayoutFacts::sized(8, nz4);
        let sz12 = LayoutFacts::sized(12, nz4);
        let sz16 = LayoutFacts::sized(16, nz4);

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
            id: IND_OBJ_TY,
            name: Some(s_ind),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 11,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_ind,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_x),
                        ty: I32_TY,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: sz4,
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(IND_OBJ_TY)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: REF_PAIR_NO_RESIZE_TY,
            name: Some(s_ref_pair),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 12,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_ref_pair,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_x),
                            ty: I32_TY,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_y),
                            ty: IND_OBJ_TY,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: sz8,
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(REF_PAIR_NO_RESIZE_TY)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: OPT_PAIR_TY,
            name: Some(s_opt),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 20,
                },
                args: vec![PAIR_TY],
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
                                ty: PAIR_TY,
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
            layout: sz12,
            js: JsFacts {
                is_indirect: true,
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                ..JsFacts::plain(OPT_PAIR_TY)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: ARR_PAIR_2_TY,
            name: None,
            kind: TypeKind::Array {
                element: PAIR_TY,
                length: 2,
            },
            layout: sz16,
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(ARR_PAIR_2_TY)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: SLICE_PAIR_TY,
            name: None,
            kind: TypeKind::Slice(PAIR_TY),
            layout: LayoutFacts::unsized_layout(0, nz4),
            js: JsFacts::plain(SLICE_PAIR_TY),
        });
        interns.intern_type(TypeDescriptor {
            id: REF_SLICE_PAIR_TY,
            name: None,
            kind: TypeKind::Reference {
                pointee: SLICE_PAIR_TY,
                mutable: false,
            },
            layout: sz8,
            js: JsFacts::plain(REF_SLICE_PAIR_TY),
        });
        interns.intern_type(TypeDescriptor {
            id: MUT_SLICE_PAIR_TY,
            name: None,
            kind: TypeKind::Reference {
                pointee: SLICE_PAIR_TY,
                mutable: true,
            },
            layout: sz8,
            js: JsFacts::plain(MUT_SLICE_PAIR_TY),
        });
        interns.intern_type(TypeDescriptor {
            id: BOX_SLICE_PAIR_TY,
            name: Some(s_box),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 21,
                },
                args: vec![SLICE_PAIR_TY, GLOBAL_TY],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_box,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: REF_SLICE_PAIR_TY,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        candidate: StructCandidate::Box(HeapAllocator::Global),
                        ..Default::default()
                    },
                },
            },
            layout: sz8,
            js: JsFacts::plain(BOX_SLICE_PAIR_TY),
        });
        interns.intern_type(TypeDescriptor {
            id: PTR_PAIR_TY,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: PAIR_TY,
                mutable: false,
            },
            layout: sz4,
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..JsFacts::plain(PTR_PAIR_TY)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: MUT_PTR_PAIR_TY,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: PAIR_TY,
                mutable: true,
            },
            layout: sz4,
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..JsFacts::plain(MUT_PTR_PAIR_TY)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: REF_PAIR_TY,
            name: None,
            kind: TypeKind::Reference {
                pointee: PAIR_TY,
                mutable: false,
            },
            layout: sz4,
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..JsFacts::plain(REF_PAIR_TY)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: MUT_PAIR_TY,
            name: None,
            kind: TypeKind::Reference {
                pointee: PAIR_TY,
                mutable: true,
            },
            layout: sz4,
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..JsFacts::plain(MUT_PAIR_TY)
            },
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
            VEC_PAIR_TY,
            Some(REF_VEC_PAIR_TY),
            MUT_VEC_PAIR_TY,
            PAIR_TY,
            HeapAllocator::Global,
        );
        push_vec(
            VEC_I32_TY,
            None,
            MUT_VEC_I32_TY,
            I32_TY,
            HeapAllocator::Global,
        );
        push_vec(
            VEC_PAIR_CUSTOM_TY,
            None,
            MUT_VEC_PAIR_CUSTOM_TY,
            PAIR_TY,
            HeapAllocator::Custom,
        );
        push_vec(
            VEC_NO_RESIZE_TY,
            None,
            MUT_VEC_NO_RESIZE_TY,
            REF_PAIR_NO_RESIZE_TY,
            HeapAllocator::Global,
        );

        SoaTestEnv {
            interns,
            s_fn,
            s_slice_get_unchecked,
            s_typed_swap,
            s_copy,
            s_copy_nonoverlapping,
            s_volatile_copy,
            s_volatile_copy_nonoverlapping,
        }
    }

    fn make_soa_plan() -> SoaPlan {
        let mk_layout = |elem_ty: TypeId, second_ty: TypeId, second_scalar: SoaScalar, id: u32| {
            let mut field_to_child = BTreeMap::new();
            field_to_child.insert(0, 0);
            field_to_child.insert(1, 1);
            SoaLayout {
                elem_ty,
                root: SoaAggregate {
                    ty: elem_ty,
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
                            ty: second_ty,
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
                        ty: second_ty,
                        scalar: second_scalar,
                        non_zero_zeroed: None,
                        is_heap_smi_u32: false,
                        null_zeroed: false,
                    },
                ]),
                elem_size: NonZeroU64::new(8).unwrap(),
                min_cap: 4,
                max_elems: 268_435_455,
                id,
                empty_name: JsName::new(format!("$__mires_soa_e{id}")),
                alloc_name: JsName::new(format!("$__mires_soa_alloc_{id}")),
                zeroed_name: JsName::new(format!("$__mires_soa_zero_{id}")),
                grow_name: JsName::new(format!("$__mires_soa_grow_{id}")),
                reserve_name: JsName::new(format!("$__mires_soa_res_{id}")),
                try_reserve_name: JsName::new(format!("$__mires_soa_try_{id}")),
                shrink_name: JsName::new(format!("$__mires_soa_shr_{id}")),
                copy_name: JsName::new(format!("$__mires_soa_copy_{id}")),
            }
        };

        SoaPlan::from_layouts_for_test(BTreeMap::from([
            (PAIR_TY, mk_layout(PAIR_TY, I32_TY, SoaScalar::I32, 0)),
            (
                REF_PAIR_NO_RESIZE_TY,
                mk_layout(REF_PAIR_NO_RESIZE_TY, IND_OBJ_TY, SoaScalar::JsRef, 1),
            ),
        ]))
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

    fn hook_callee(env: &SoaTestEnv, hash: u64) -> RCallee {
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
        env: &SoaTestEnv,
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

    fn intrinsic_op(name: StrId, args: Vec<ValueId>) -> OpKind {
        OpKind::Intrinsic {
            name,
            types: Vec::new(),
            fallback: None,
            args,
            track_caller: CallerLocation::None,
        }
    }

    #[test]
    fn lowers_core_vec_hooks_and_methods() {
        let env = make_env();
        let mut fb = mk_builder(
            vec![
                MUT_VEC_PAIR_TY,
                REF_VEC_PAIR_TY,
                PAIR_TY,
                USIZE_TY,
                ARR_PAIR_2_TY,
                MUT_VEC_NO_RESIZE_TY,
            ],
            UNIT_TY,
            100,
        );
        let b0 = FuncBuilder::ENTRY;
        let p_mut_vec = fb.param(MUT_VEC_PAIR_TY, O);
        let p_ref_vec = fb.param(REF_VEC_PAIR_TY, O);
        let p_pair = fb.param(PAIR_TY, O);
        let p_n = fb.param(USIZE_TY, O);
        let p_arr = fb.param(ARR_PAIR_2_TY, O);
        let p_mut_jsref_vec = fb.param(MUT_VEC_NO_RESIZE_TY, O);

        let v_new = fb.op(
            b0,
            std_call_op(&env, 1, StandardOperation::NativeVecNew, vec![]),
            VEC_PAIR_TY,
            O,
        );
        let _v_wcap = fb.op(
            b0,
            std_call_op(&env, 2, StandardOperation::NativeVecWithCapacity, vec![p_n]),
            VEC_PAIR_TY,
            O,
        );
        let _v_arr = fb.op(
            b0,
            std_call_op(&env, 3, StandardOperation::NativeVecFromArray, vec![p_arr]),
            VEC_PAIR_TY,
            O,
        );
        fb.effect(
            b0,
            std_call_op(
                &env,
                4,
                StandardOperation::NativeVecPush,
                vec![p_mut_vec, p_pair],
            ),
            O,
        );
        let _v_pop = fb.op(
            b0,
            std_call_op(&env, 5, StandardOperation::NativeVecPop, vec![p_mut_vec]),
            OPT_PAIR_TY,
            O,
        );
        let _v_slice = fb.op(
            b0,
            std_call_op(&env, 6, StandardOperation::VecAsSlice, vec![p_ref_vec]),
            REF_SLICE_PAIR_TY,
            O,
        );
        let _v_cap = fb.op(
            b0,
            std_call_op(
                &env,
                7,
                StandardOperation::NativeVecCapacity,
                vec![p_ref_vec],
            ),
            USIZE_TY,
            O,
        );
        let _v_boxed = fb.op(
            b0,
            std_call_op(
                &env,
                8,
                StandardOperation::NativeVecIntoBoxedSlice,
                vec![v_new],
            ),
            BOX_SLICE_PAIR_TY,
            O,
        );
        fb.effect(
            b0,
            std_call_op(&env, 9, StandardOperation::VecClear, vec![p_mut_vec]),
            O,
        );
        fb.effect(
            b0,
            std_call_op(
                &env,
                10,
                StandardOperation::VecTruncate,
                vec![p_mut_vec, p_n],
            ),
            O,
        );
        let _v_swap_rm = fb.op(
            b0,
            std_call_op(
                &env,
                11,
                StandardOperation::VecSwapRemove,
                vec![p_mut_vec, p_n],
            ),
            PAIR_TY,
            O,
        );
        fb.effect(
            b0,
            std_call_op(
                &env,
                12,
                StandardOperation::VecResize,
                vec![p_mut_vec, p_n, p_pair],
            ),
            O,
        );
        fb.effect(
            b0,
            std_call_op(&env, 13, StandardOperation::VecClear, vec![p_mut_jsref_vec]),
            O,
        );

        let unit = fb.op(b0, OpKind::Const(ConstTree::Unit), UNIT_TY, O);
        fb.terminate(b0, RTerm::Return(Some(unit)));

        let vf = fb
            .finish()
            .into_verified_with_interns::<PreAbi>(&env.interns)
            .expect("pre-lowering IR verifies");
        let heap = HeapPlan::default().with_native_vec(true);
        let soa = make_soa_plan();
        let plans = WholeProgramPlans {
            heap: &heap,
            soa: Some(&soa),
            ..WholeProgramPlans::default()
        };

        assert!(has_any_candidate_op(vf.as_func()));
        let lowered = lower_soa_vec(vf, &env.interns.types, &env.interns, &plans, None)
            .expect("lower_soa_vec succeeds");
        assert!(lowered.carrier_policy().allows(Carrier::SoaVec));

        let soa_ops: Vec<&SoaVecOp> = lowered.as_func().blocks[b0]
            .plain_ops
            .iter()
            .filter_map(|op| match &op.kind {
                OpKind::SoaVec(s) => Some(s.as_ref()),
                _ => None,
            })
            .collect();
        assert_eq!(soa_ops.len(), 13);

        assert_eq!(soa_ops[0].meta.vec_ty, Some(VEC_PAIR_TY));
        assert_eq!(soa_ops[0].meta.elem_ty, PAIR_TY);
        assert!(!soa_ops[0].meta.has_js_ref_cols);
        assert!(matches!(soa_ops[0].action, SoaVecAction::New));
        assert!(matches!(
            soa_ops[1].action,
            SoaVecAction::WithCapacity { .. }
        ));
        assert!(matches!(soa_ops[2].action, SoaVecAction::FromArray { .. }));
        assert!(matches!(soa_ops[3].action, SoaVecAction::Push { .. }));
        assert!(matches!(soa_ops[4].action, SoaVecAction::Pop { .. }));
        assert!(matches!(soa_ops[5].action, SoaVecAction::AsSlice { .. }));
        assert!(matches!(soa_ops[6].action, SoaVecAction::Capacity { .. }));
        assert!(matches!(
            soa_ops[7].action,
            SoaVecAction::IntoBoxedSlice { .. }
        ));
        assert!(matches!(soa_ops[8].action, SoaVecAction::Clear { .. }));
        assert!(matches!(soa_ops[9].action, SoaVecAction::Truncate { .. }));
        assert!(matches!(
            soa_ops[10].action,
            SoaVecAction::SwapRemove { .. }
        ));
        assert!(matches!(soa_ops[11].action, SoaVecAction::Resize { .. }));

        // JsRef-column layout records `has_js_ref_cols == true`
        assert_eq!(soa_ops[12].meta.vec_ty, Some(VEC_NO_RESIZE_TY));
        assert_eq!(soa_ops[12].meta.elem_ty, REF_PAIR_NO_RESIZE_TY);
        assert!(soa_ops[12].meta.has_js_ref_cols);
        assert!(matches!(soa_ops[12].action, SoaVecAction::Clear { .. }));
    }

    #[test]
    fn lowers_slice_reverse_and_soa_intrinsics() {
        let env = make_env();
        let mut fb = mk_builder(
            vec![
                MUT_SLICE_PAIR_TY,
                REF_SLICE_PAIR_TY,
                MUT_PTR_PAIR_TY,
                MUT_PTR_PAIR_TY,
                USIZE_TY,
            ],
            UNIT_TY,
            105,
        );
        let b0 = FuncBuilder::ENTRY;
        let p_mut_slice = fb.param(MUT_SLICE_PAIR_TY, O);
        let p_ref_slice = fb.param(REF_SLICE_PAIR_TY, O);
        let p_ptr_a = fb.param(MUT_PTR_PAIR_TY, O);
        let p_ptr_b = fb.param(MUT_PTR_PAIR_TY, O);
        let p_n = fb.param(USIZE_TY, O);

        fb.effect(
            b0,
            std_call_op(&env, 14, StandardOperation::SliceReverse, vec![p_mut_slice]),
            O,
        );
        fb.effect(
            b0,
            std_call_op(
                &env,
                15,
                StandardOperation::SliceRevSwap,
                vec![p_ptr_a, p_ptr_b, p_n],
            ),
            O,
        );
        let _v_elem = fb.op(
            b0,
            intrinsic_op(env.s_slice_get_unchecked, vec![p_ref_slice, p_n]),
            REF_PAIR_TY,
            O,
        );
        fb.effect(
            b0,
            intrinsic_op(env.s_typed_swap, vec![p_ptr_a, p_ptr_b]),
            O,
        );
        fb.effect(
            b0,
            intrinsic_op(env.s_copy_nonoverlapping, vec![p_ptr_a, p_ptr_b, p_n]),
            O,
        );
        // `volatile_copy_memory(dst, src, count)` -> `dst = p_ptr_a`, `src = p_ptr_b`
        fb.effect(
            b0,
            intrinsic_op(env.s_volatile_copy, vec![p_ptr_a, p_ptr_b, p_n]),
            O,
        );
        let _v_copy_u = fb.op(
            b0,
            intrinsic_op(env.s_copy, vec![p_ptr_a, p_ptr_b, p_n]),
            UNIT_TY,
            O,
        );
        let v_vol_u = fb.op(
            b0,
            intrinsic_op(
                env.s_volatile_copy_nonoverlapping,
                vec![p_ptr_a, p_ptr_b, p_n],
            ),
            UNIT_TY,
            O,
        );
        fb.terminate(b0, RTerm::Return(Some(v_vol_u)));

        let vf = fb
            .finish()
            .into_verified_with_interns::<PreAbi>(&env.interns)
            .expect("pre-lowering IR verifies");
        let heap = HeapPlan::default().with_native_vec(true);
        let soa = make_soa_plan();
        let plans = WholeProgramPlans {
            heap: &heap,
            soa: Some(&soa),
            ..WholeProgramPlans::default()
        };

        let lowered = lower_soa_vec(vf, &env.interns.types, &env.interns, &plans, None)
            .expect("lower_soa_vec succeeds");
        assert!(lowered.carrier_policy().allows(Carrier::SoaVec));

        let soa_ops: Vec<&SoaVecOp> = lowered.as_func().blocks[b0]
            .plain_ops
            .iter()
            .filter_map(|op| match &op.kind {
                OpKind::SoaVec(s) => Some(s.as_ref()),
                _ => None,
            })
            .collect();
        assert_eq!(soa_ops.len(), 8);

        assert_eq!(soa_ops[0].meta.vec_ty, None);
        assert_eq!(soa_ops[0].meta.elem_ty, PAIR_TY);
        assert!(matches!(
            soa_ops[0].action,
            SoaVecAction::SliceReverse { .. }
        ));
        assert_eq!(soa_ops[1].meta.vec_ty, None);
        assert!(matches!(
            soa_ops[1].action,
            SoaVecAction::SliceRevSwap { .. }
        ));
        assert_eq!(soa_ops[2].meta.vec_ty, None);
        assert!(matches!(
            soa_ops[2].action,
            SoaVecAction::SliceGetUnchecked { .. }
        ));
        assert!(matches!(
            soa_ops[3].action,
            SoaVecAction::TypedSwapNonoverlapping { .. }
        ));

        let mut buf = [ValueId(0); 3];
        assert_eq!(
            soa_ops[4].action,
            SoaVecAction::PtrCopy {
                src: p_ptr_a,
                dst: p_ptr_b,
                count: p_n,
                nonoverlapping: true,
                volatile: false,
            }
        );
        assert_eq!(
            soa_ops[4].action.args_buf(&mut buf),
            &[p_ptr_a, p_ptr_b, p_n]
        );

        assert_eq!(
            soa_ops[5].action,
            SoaVecAction::PtrCopy {
                src: p_ptr_b,
                dst: p_ptr_a,
                count: p_n,
                nonoverlapping: false,
                volatile: true,
            }
        );
        assert_eq!(
            soa_ops[5].action.args_buf(&mut buf),
            &[p_ptr_a, p_ptr_b, p_n],
            "volatile_copy_memory must preserve original (dst, src, count) argument order"
        );

        assert_eq!(
            soa_ops[6].action,
            SoaVecAction::PtrCopy {
                src: p_ptr_a,
                dst: p_ptr_b,
                count: p_n,
                nonoverlapping: false,
                volatile: false,
            }
        );
        assert_eq!(
            soa_ops[7].action,
            SoaVecAction::PtrCopy {
                src: p_ptr_b,
                dst: p_ptr_a,
                count: p_n,
                nonoverlapping: true,
                volatile: true,
            }
        );
        assert!(matches!(
            lowered.as_func().blocks[b0]
                .plain_ops
                .last()
                .map(|op| &op.kind),
            Some(OpKind::Const(ConstTree::Unit))
        ));
    }

    #[test]
    fn invoke_prunes_infallible_and_keeps_throwing_with_materialize_unit() {
        let env = make_env();
        let mut fb = mk_builder(
            vec![MUT_VEC_PAIR_TY, REF_SLICE_PAIR_TY, PAIR_TY, USIZE_TY],
            UNIT_TY,
            101,
        );
        let b0 = FuncBuilder::ENTRY;
        let b1 = fb.block();
        let b2 = fb.block();
        let b3 = fb.block();
        let b4 = fb.block();
        let b5 = fb.block();
        let b_unw = fb.block();

        let p_mut_vec = fb.param(MUT_VEC_PAIR_TY, O);
        let p_ref_slice = fb.param(REF_SLICE_PAIR_TY, O);
        let p_pair = fb.param(PAIR_TY, O);
        let p_idx = fb.param(USIZE_TY, O);

        // b0: infallible Invoke(VecClear) with unused unit result -> prunes to Goto(b1) + compacts
        let _v_clear_u = fb.invoke_op(
            b0,
            CallLikeThrowingOpKind::Call {
                callee: hook_callee(&env, 1),
                args: vec![p_mut_vec],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::VecClear),
            },
            UNIT_TY,
            O,
            BlockTarget::bare(b1),
            BlockTarget::bare(b_unw),
        );

        // b1: infallible Invoke(Intrinsic slice_get_unchecked) -> prunes to plain op + Goto(b2)
        let _v_elem = fb.invoke_op(
            b1,
            CallLikeThrowingOpKind::Intrinsic {
                name: env.s_slice_get_unchecked,
                types: Vec::new(),
                fallback: None,
                args: vec![p_ref_slice, p_idx],
                track_caller: CallerLocation::None,
            },
            REF_PAIR_TY,
            O,
            BlockTarget::bare(b2),
            BlockTarget::bare(b_unw),
        );

        // b2: infallible Invoke(NativeVecPop) -> prunes to plain op + Goto(b3)
        let _v_pop = fb.invoke_op(
            b2,
            CallLikeThrowingOpKind::Call {
                callee: hook_callee(&env, 2),
                args: vec![p_mut_vec],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecPop),
            },
            OPT_PAIR_TY,
            O,
            BlockTarget::bare(b3),
            BlockTarget::bare(b_unw),
        );

        // b3: throwing Invoke(NativeVecPush) with used unit result -> stays Invoke and prepends
        // ConstTree::Unit at b4.plain_ops[0].
        let v_push_u = fb.invoke_op(
            b3,
            CallLikeThrowingOpKind::Call {
                callee: hook_callee(&env, 3),
                args: vec![p_mut_vec, p_pair],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
            },
            UNIT_TY,
            O,
            BlockTarget::bare(b4),
            BlockTarget::bare(b_unw),
        );

        // b4: uses v_push_u, then throwing Invoke(VecSwapRemove) keeping its Pair result
        let v_used = fb.op(b4, OpKind::Copy(v_push_u), UNIT_TY, O);
        let _v_removed = fb.invoke_op(
            b4,
            CallLikeThrowingOpKind::Call {
                callee: hook_callee(&env, 4),
                args: vec![p_mut_vec, p_idx],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::VecSwapRemove),
            },
            PAIR_TY,
            O,
            BlockTarget::bare(b5),
            BlockTarget::bare(b_unw),
        );

        fb.terminate(b5, RTerm::Return(Some(v_used)));
        fb.terminate(b_unw, RTerm::Throw(None));

        let vf = fb
            .finish()
            .into_verified_with_interns::<PreAbi>(&env.interns)
            .expect("pre-lowering IR verifies");
        let heap = HeapPlan::default().with_native_vec(true);
        let soa = make_soa_plan();
        let plans = WholeProgramPlans {
            heap: &heap,
            soa: Some(&soa),
            track_panic_unwind: true,
            ..WholeProgramPlans::default()
        };

        let lowered = lower_soa_vec(vf, &env.interns.types, &env.interns, &plans, None)
            .expect("lower_soa_vec verifies cleanly");
        assert!(lowered.carrier_policy().allows(Carrier::SoaVec));
        let f = lowered.as_func();

        // b0: Clear pruned to Goto(b1)
        assert!(matches!(f.blocks[b0].term, RTerm::Goto(ref t) if t.block == b1));
        assert!(matches!(
            f.blocks[b0].plain_ops.last().map(|op| &op.kind),
            Some(OpKind::SoaVec(s)) if matches!(s.action, SoaVecAction::Clear { .. })
        ));

        // b1: SliceGetUnchecked pruned to Goto(b2)
        assert!(matches!(f.blocks[b1].term, RTerm::Goto(ref t) if t.block == b2));
        assert!(matches!(
            f.blocks[b1].plain_ops.last().map(|op| &op.kind),
            Some(OpKind::SoaVec(s)) if matches!(s.action, SoaVecAction::SliceGetUnchecked { .. })
        ));

        // b2: Pop pruned to Goto(b3)
        assert!(matches!(f.blocks[b2].term, RTerm::Goto(ref t) if t.block == b3));
        assert!(matches!(
            f.blocks[b2].plain_ops.last().map(|op| &op.kind),
            Some(OpKind::SoaVec(s)) if matches!(s.action, SoaVecAction::Pop { .. })
        ));

        // b3: Push remained RTerm::Invoke with result=None, and b4[0] materialized ConstTree::Unit
        match &f.blocks[b3].term {
            RTerm::Invoke { op, normal, .. } => {
                assert_eq!(normal.block, b4);
                assert_eq!(op.result(), None);
                assert!(matches!(
                    &op.as_op().kind,
                    OpKind::SoaVec(s) if matches!(s.action, SoaVecAction::Push { .. })
                ));
            }
            other => panic!("expected throwing Push to remain RTerm::Invoke, got {other:?}"),
        }
        assert!(matches!(
            f.blocks[b4].plain_ops.first().map(|op| &op.kind),
            Some(OpKind::Const(ConstTree::Unit))
        ));

        // b4: SwapRemove remained RTerm::Invoke keeping its Pair result
        match &f.blocks[b4].term {
            RTerm::Invoke { op, normal, .. } => {
                assert_eq!(normal.block, b5);
                assert!(op.result().is_some());
                assert!(matches!(
                    &op.as_op().kind,
                    OpKind::SoaVec(s) if matches!(s.action, SoaVecAction::SwapRemove { .. })
                ));
            }
            other => panic!("expected throwing SwapRemove to remain RTerm::Invoke, got {other:?}"),
        }
    }

    #[test]
    fn fails_closed_on_native_baseline_from_raw_parts_flat_abi_and_unsupported_resize() {
        let env = make_env();
        let mut fb = mk_builder(
            vec![
                MUT_VEC_I32_TY,
                MUT_VEC_PAIR_CUSTOM_TY,
                MUT_VEC_PAIR_TY,
                PTR_PAIR_TY,
                USIZE_TY,
                MUT_VEC_NO_RESIZE_TY,
                REF_PAIR_NO_RESIZE_TY,
                MUT_SLICE_PAIR_TY,
            ],
            UNIT_TY,
            102,
        );
        let b0 = FuncBuilder::ENTRY;
        let p_flat_i32 = fb.param(MUT_VEC_I32_TY, O);
        let p_custom_pair = fb.param(MUT_VEC_PAIR_CUSTOM_TY, O);
        let p_soa_pair = fb.param(MUT_VEC_PAIR_TY, O);
        let p_ptr_pair = fb.param(PTR_PAIR_TY, O);
        let p_n = fb.param(USIZE_TY, O);
        let p_no_resize_vec = fb.param(MUT_VEC_NO_RESIZE_TY, O);
        let p_no_resize_val = fb.param(REF_PAIR_NO_RESIZE_TY, O);
        let p_mut_slice = fb.param(MUT_SLICE_PAIR_TY, O);

        // 1. Flat VecRepr::Native (`Vec<i32, Global>`) -> untouched
        fb.effect(
            b0,
            std_call_op(&env, 1, StandardOperation::VecClear, vec![p_flat_i32]),
            O,
        );
        // 2. Baseline custom allocator (`Vec<Pair, Custom>`) -> untouched
        fb.effect(
            b0,
            std_call_op(&env, 2, StandardOperation::VecClear, vec![p_custom_pair]),
            O,
        );
        // 3. `NativeVecFromRawParts` on SoA `Vec<Pair, Global>` -> NEVER lowered
        let _v_raw = fb.op(
            b0,
            std_call_op(
                &env,
                3,
                StandardOperation::NativeVecFromRawParts,
                vec![p_ptr_pair, p_n, p_n],
            ),
            VEC_PAIR_TY,
            O,
        );
        // 4. Flat-ABI direct callee on eligible SoA `Vec<Pair, Global>` -> untouched
        fb.effect(
            b0,
            std_call_op(&env, 4, StandardOperation::VecClear, vec![p_soa_pair]),
            O,
        );
        // 5. `!supports_soa_vec_resize` (indirect `JsRef` field) -> untouched
        fb.effect(
            b0,
            std_call_op(
                &env,
                5,
                StandardOperation::VecResize,
                vec![p_no_resize_vec, p_n, p_no_resize_val],
            ),
            O,
        );
        // 6. `SliceReverse` with non-ZST result -> untouched
        let _bad_rev = fb.op(
            b0,
            std_call_op(&env, 6, StandardOperation::SliceReverse, vec![p_mut_slice]),
            USIZE_TY,
            O,
        );
        // 7. `Vec<Pair>` disqualified in `HeapPlan` -> Baseline, tested below via separate check;
        //    here keep all 6 ineligible ops in one function to verify zero-clone `borrowed`.
        let unit = fb.op(b0, OpKind::Const(ConstTree::Unit), UNIT_TY, O);
        fb.terminate(b0, RTerm::Return(Some(unit)));

        let vf = fb
            .finish()
            .into_verified_with_interns::<PreAbi>(&env.interns)
            .expect("pre-lowering IR verifies");
        let heap = HeapPlan::default().with_native_vec(true);
        let soa = make_soa_plan();
        let abi = AbiPlan::for_target_test(
            hook_item(4),
            JsName::new("soa_hook".to_owned()),
            FlatSig::from_parts(
                vec![Some(FlatParam::i64_pair(MUT_VEC_PAIR_TY))],
                FlatReturnMode::Canonical,
            ),
        );
        let plans = WholeProgramPlans {
            heap: &heap,
            soa: Some(&soa),
            ..WholeProgramPlans::default()
        };

        let borrowed =
            lower_soa_vec_borrowed(&vf, &env.interns.types, &env.interns, &plans, Some(&abi))
                .expect("borrowed fails closed cleanly");
        assert!(
            borrowed.is_none(),
            "zero-rewrite functions must not clone or commit Carrier::SoaVec"
        );

        let lowered = lower_soa_vec(vf, &env.interns.types, &env.interns, &plans, Some(&abi))
            .expect("owned fails closed cleanly");
        assert!(!lowered.carrier_policy().allows(Carrier::SoaVec));
        assert!(
            lowered.as_func().blocks[b0]
                .plain_ops
                .iter()
                .all(|op| !matches!(op.kind, OpKind::SoaVec(_))),
            "all 6 ineligible calls must remain untouched as OpKind::Call"
        );

        // Also confirm HeapPlan per-type disqualification beats SoaPlan -> Baseline untouched.
        let mut fb2 = mk_builder(vec![MUT_VEC_PAIR_TY], UNIT_TY, 103);
        let p_pair_disq = fb2.param(MUT_VEC_PAIR_TY, O);
        fb2.effect(
            b0,
            std_call_op(&env, 7, StandardOperation::VecClear, vec![p_pair_disq]),
            O,
        );
        let u2 = fb2.op(b0, OpKind::Const(ConstTree::Unit), UNIT_TY, O);
        fb2.terminate(b0, RTerm::Return(Some(u2)));
        let vf2 = fb2
            .finish()
            .into_verified_with_interns::<PreAbi>(&env.interns)
            .expect("pre-lowering IR verifies");
        let disq_heap = HeapPlan::default()
            .with_native_vec(true)
            .with_vec_internally_accessed(BTreeSet::from([VEC_PAIR_TY]));
        let disq_plans = WholeProgramPlans {
            heap: &disq_heap,
            soa: Some(&soa),
            ..WholeProgramPlans::default()
        };
        assert!(
            lower_soa_vec_borrowed(&vf2, &env.interns.types, &env.interns, &disq_plans, None)
                .expect("disqualified borrowed succeeds")
                .is_none()
        );
    }

    #[test]
    fn lowers_remaining_capacity_and_ptr_vec_hooks() {
        let env = make_env();
        let mut fb = mk_builder(vec![MUT_VEC_PAIR_TY, USIZE_TY, PAIR_TY], UNIT_TY, 104);
        let b0 = FuncBuilder::ENTRY;
        let p_mut_vec = fb.param(MUT_VEC_PAIR_TY, O);
        let p_n = fb.param(USIZE_TY, O);
        let p_pair = fb.param(PAIR_TY, O);

        let _v_zeroed = fb.op(
            b0,
            std_call_op(
                &env,
                1,
                StandardOperation::NativeVecFromElemZeroed,
                vec![p_n],
            ),
            VEC_PAIR_TY,
            O,
        );
        let _v_as_ptr = fb.op(
            b0,
            std_call_op(&env, 2, StandardOperation::NativeVecAsPtr, vec![p_mut_vec]),
            PTR_PAIR_TY,
            O,
        );
        let _v_as_mut_ptr = fb.op(
            b0,
            std_call_op(
                &env,
                3,
                StandardOperation::NativeVecAsMutPtr,
                vec![p_mut_vec],
            ),
            MUT_PTR_PAIR_TY,
            O,
        );
        let _v_as_mut_slice = fb.op(
            b0,
            std_call_op(
                &env,
                4,
                StandardOperation::NativeVecAsMutSlice,
                vec![p_mut_vec],
            ),
            MUT_SLICE_PAIR_TY,
            O,
        );
        fb.effect(
            b0,
            std_call_op(
                &env,
                5,
                StandardOperation::NativeVecReserve,
                vec![p_mut_vec, p_n, p_n],
            ),
            O,
        );
        fb.effect(
            b0,
            std_call_op(
                &env,
                6,
                StandardOperation::NativeVecReserveExact,
                vec![p_mut_vec, p_n, p_n],
            ),
            O,
        );
        let _v_try_res = fb.op(
            b0,
            std_call_op(
                &env,
                7,
                StandardOperation::NativeVecTryReserve,
                vec![p_mut_vec, p_n, p_n],
            ),
            BOOL_TY,
            O,
        );
        let _v_try_res_ex = fb.op(
            b0,
            std_call_op(
                &env,
                8,
                StandardOperation::NativeVecTryReserveExact,
                vec![p_mut_vec, p_n, p_n],
            ),
            BOOL_TY,
            O,
        );
        fb.effect(
            b0,
            std_call_op(
                &env,
                9,
                StandardOperation::NativeVecShrinkTo,
                vec![p_mut_vec, p_n],
            ),
            O,
        );
        let _v_try_shr = fb.op(
            b0,
            std_call_op(
                &env,
                10,
                StandardOperation::NativeVecTryShrinkTo,
                vec![p_mut_vec, p_n],
            ),
            BOOL_TY,
            O,
        );
        fb.effect(
            b0,
            std_call_op(
                &env,
                11,
                StandardOperation::NativeVecGrowOne,
                vec![p_mut_vec],
            ),
            O,
        );
        let _v_push_mut = fb.op(
            b0,
            std_call_op(
                &env,
                12,
                StandardOperation::NativeVecPushMut,
                vec![p_mut_vec, p_pair],
            ),
            MUT_PAIR_TY,
            O,
        );
        let unit = fb.op(b0, OpKind::Const(ConstTree::Unit), UNIT_TY, O);
        fb.terminate(b0, RTerm::Return(Some(unit)));

        let vf = fb
            .finish()
            .into_verified_with_interns::<PreAbi>(&env.interns)
            .expect("pre-lowering IR verifies");
        let heap = HeapPlan::default().with_native_vec(true);
        let soa = make_soa_plan();
        let plans = WholeProgramPlans {
            heap: &heap,
            soa: Some(&soa),
            ..WholeProgramPlans::default()
        };

        let lowered = lower_soa_vec(vf, &env.interns.types, &env.interns, &plans, None)
            .expect("lower_soa_vec succeeds");
        let soa_ops: Vec<&SoaVecOp> = lowered.as_func().blocks[b0]
            .plain_ops
            .iter()
            .filter_map(|op| match &op.kind {
                OpKind::SoaVec(s) => Some(s.as_ref()),
                _ => None,
            })
            .collect();
        assert_eq!(soa_ops.len(), 12);
        assert!(matches!(
            soa_ops[0].action,
            SoaVecAction::FromElemZeroed { .. }
        ));
        assert!(matches!(soa_ops[1].action, SoaVecAction::AsPtr { .. }));
        assert!(matches!(soa_ops[2].action, SoaVecAction::AsMutPtr { .. }));
        assert!(matches!(soa_ops[3].action, SoaVecAction::AsMutSlice { .. }));
        assert!(matches!(soa_ops[4].action, SoaVecAction::Reserve { .. }));
        assert!(matches!(
            soa_ops[5].action,
            SoaVecAction::ReserveExact { .. }
        ));
        assert!(matches!(soa_ops[6].action, SoaVecAction::TryReserve { .. }));
        assert!(matches!(
            soa_ops[7].action,
            SoaVecAction::TryReserveExact { .. }
        ));
        assert!(matches!(soa_ops[8].action, SoaVecAction::ShrinkTo { .. }));
        assert!(matches!(
            soa_ops[9].action,
            SoaVecAction::TryShrinkTo { .. }
        ));
        assert!(matches!(soa_ops[10].action, SoaVecAction::GrowOne { .. }));
        assert!(matches!(soa_ops[11].action, SoaVecAction::PushMut { .. }));
    }
}
