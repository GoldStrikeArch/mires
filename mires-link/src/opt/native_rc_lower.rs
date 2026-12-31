//! Lowers eligible universal Tier-2 `NativeRc` / `NativeWeak` / `RcPtrEq` / `RcSameAlloc` calls
//! into explicit typed OSSA [`OpKind::NativeRc`] operations under
//! [`CarrierCommit::allowing(Carrier::NativeRc)`].
//!
//! Runs after whole-program representation and layout plans (`HeapPlan`, `NativeRcPlan`,
//! `rc_cell_ops`, `PodFlat`, `FlatFields`, `SoA`, `SplitI64Fields`, `DropGlueIndex`) are final,
//! immediately before the Phase C SSA optimization pipeline so GVN, LICM, DCE, PEA, `copy_elide`,
//! and expression fusion optimize explicit `OpKind::NativeRc` ops directly.
//!
//! Soundness invariants:
//! - Never collides with Tier-0 (`rcfree`) or Tier-1 (`rc_counted`) handles committed in
//!   `plans.repr.rc_cell_ops`.
//! - Fails closed (leaves the original `Call`/`Invoke` intact) on any ineligible handle,
//!   disqualified pointee, unsupported shape/tier combination, or non-unit live result on an
//!   effect-only hook.
//! - Rewrites `RTerm::Invoke` strictly when `!rc_op.may_unwind()` (pruning the unreachable unwind
//!   edge into `RTerm::Goto(normal)`); potentially unwinding `Drop` / `DecStrong` invokes remain
//!   `RTerm::Invoke` so unwind cleanup edges stay intact.

use mires_jir_ssa::repr::{
    Carrier, CarrierCommit, Func, FuncMut, FuncStage, NativeRcAction, NativeRcMeta, NativeRcOp,
    NativeRcPointeeShape, NativeRcTier, Op, OpKind, RBlockId, RCallee, RTerm, ValueId,
    VerifiedFunc,
};
use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::Interns;
use mires_object::jir::origin::OriginId;
use mires_object::jir::semantic::{CallSemantic, ConstTree, StandardOperation};
use mires_object::jir::types::{IntWidth, TypeId, TypeKind, TypeTable};

use crate::analysis::heap::native_rc::{
    extract_intrusive_struct_field_keys, EphemeralPtrEqWeakOps,
};
use crate::jir::decline::{Decline, LowerDecline, OpClass};
use crate::lower::js::call::native_rc::{
    find_ephemeral_ptr_eq_weak_ops_for_lowering, is_intrusive_native_rc_pointee_in_plans,
    native_rc_pointee_drop_is_noop,
};
use crate::lower::js::host::ItemEntry;
use crate::lower::js::value;
use crate::lower::WholeProgramPlans;

/// Lowers eligible `StandardOperation::NativeRc*`, `NativeWeak*`, `RcPtrEq`, and `RcSameAlloc`
/// plain calls and non-unwinding invokes in `func` into verified [`OpKind::NativeRc`] operations.
///
/// Exits in O(1) when `plans.heap.native_rc_enabled()` is false and in a single read-only scan
/// without allocation or re-verification when `func` contains no eligible operations.
pub(crate) fn lower_native_rc<S: FuncStage>(
    func: VerifiedFunc<S>,
    table: &TypeTable,
    interns: &Interns,
    plans: &WholeProgramPlans<'_>,
    is_fat_str: bool,
) -> Result<VerifiedFunc<S>, Decline> {
    if !plans.heap.native_rc_enabled() {
        return Ok(func);
    }
    let raw = func.as_func();
    if !has_any_candidate_op(raw) {
        return Ok(func);
    }

    let ephemeral_ops = find_ephemeral_ptr_eq_weak_ops_for_lowering(raw, table);
    let use_counts = needs_use_counts(raw).then(|| count_value_uses(raw));
    let ctx = LowerPlanCtx {
        func: raw,
        table,
        interns,
        plans,
        ephemeral_ops: &ephemeral_ops,
        use_counts: use_counts.as_ref(),
        is_fat_str,
    };

    let plan = plan_func_rewrites(&ctx);
    if plan.is_empty() {
        return Ok(func);
    }

    let (verified, (), _dirty) = func
        .try_commit_carriers_with_interns(
            interns,
            CarrierCommit::allowing(Carrier::NativeRc),
            |fm| apply_func_rewrites(fm, plan),
        )
        .map_err(|err| {
            Decline::Lower(LowerDecline::Other {
                op: OpClass::Region,
                detail: format!("opt/native_rc_lower: {err}"),
            })
        })?;
    Ok(verified)
}

#[inline]
fn is_candidate_std_op(op: StandardOperation) -> bool {
    op.is_native_rc_or_weak()
        || matches!(
            op,
            StandardOperation::RcPtrEq | StandardOperation::RcSameAlloc
        )
}

fn has_any_candidate_op(func: &Func) -> bool {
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

fn needs_use_counts(func: &Func) -> bool {
    for block in &func.blocks {
        for op in block.all_ops() {
            if op.result.is_some() {
                if let OpKind::Call {
                    semantic: CallSemantic::Standard(std_op),
                    ..
                } = &op.kind
                {
                    if matches!(
                        std_op,
                        StandardOperation::NativeRcDrop
                            | StandardOperation::NativeRcDetachWeak
                            | StandardOperation::NativeRcIncStrong
                            | StandardOperation::NativeRcDecStrong
                            | StandardOperation::NativeWeakDrop
                    ) {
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

struct LowerPlanCtx<'a> {
    func: &'a Func,
    table: &'a TypeTable,
    interns: &'a Interns,
    plans: &'a WholeProgramPlans<'a>,
    ephemeral_ops: &'a EphemeralPtrEqWeakOps,
    use_counts: Option<&'a IndexVec<ValueId, u32>>,
    is_fat_str: bool,
}

#[derive(Clone, Copy)]
enum ResultPlan {
    /// Action produces a value (`produces_value() == Some(true)`) and keeps `op.result`.
    Keep(ValueId),
    /// Action is effect-only (`produces_value() == Some(false)`) and original `op.result` was `None`.
    None,
    /// Action is effect-only; original `op.result` was `Some(v)` with zero uses and will be dropped
    /// (requiring [`crate::opt::dce::cleanup::compact_values`]).
    DropUnused,
    /// Action is effect-only; original `op.result` was a used unit `()` value that will be
    /// materialized as `OpKind::Const(ConstTree::Unit)` immediately after the `NativeRc` op.
    MaterializeUnit(ValueId),
}

struct PlainRewrite {
    block: RBlockId,
    op_idx: usize,
    origin: OriginId,
    result: ResultPlan,
    rc_op: NativeRcOp,
}

struct InvokeRewrite {
    block: RBlockId,
    origin: OriginId,
    result: ResultPlan,
    rc_op: NativeRcOp,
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

fn plan_func_rewrites(ctx: &LowerPlanCtx<'_>) -> RewritePlan {
    let mut plan = RewritePlan::default();
    for (block_id, block) in ctx.func.blocks.iter_enumerated() {
        for (op_idx, op) in block.plain_ops.iter().enumerate() {
            if let Some((rc_op, result)) = plan_op_rewrite(ctx, op, false) {
                if matches!(result, ResultPlan::DropUnused) {
                    plan.needs_compact = true;
                }
                plan.plain.push(PlainRewrite {
                    block: block_id,
                    op_idx,
                    origin: op.origin,
                    result,
                    rc_op,
                });
            }
        }
        if let RTerm::Invoke { op, .. } = &block.term {
            let invoke_as_op = op.as_op();
            if let Some((rc_op, result)) = plan_op_rewrite(ctx, invoke_as_op, true) {
                if !rc_op.may_unwind() {
                    if matches!(result, ResultPlan::DropUnused) {
                        plan.needs_compact = true;
                    }
                    plan.invokes.push(InvokeRewrite {
                        block: block_id,
                        origin: invoke_as_op.origin,
                        result,
                        rc_op,
                    });
                }
            }
        }
    }
    plan
}

fn apply_func_rewrites(fm: &mut FuncMut<'_>, plan: RewritePlan) {
    // Apply plain-op rewrites in reverse order so inserting a trailing `ConstTree::Unit` op
    // never invalidates earlier `op_idx` positions in the same block.
    for rw in plan.plain.into_iter().rev() {
        let new_op = Op {
            result: match rw.result {
                ResultPlan::Keep(v) => Some(v),
                ResultPlan::None | ResultPlan::DropUnused | ResultPlan::MaterializeUnit(_) => None,
            },
            origin: rw.origin,
            kind: OpKind::NativeRc(Box::new(rw.rc_op)),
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

    for rw in plan.invokes {
        let term = std::mem::replace(fm.term_mut(rw.block), RTerm::Unreachable);
        let RTerm::Invoke { normal, .. } = term else {
            unreachable!("planned Invoke rewrite must target an RTerm::Invoke block");
        };
        let ops = fm.plain_ops_mut(rw.block);
        ops.push(Op {
            result: match rw.result {
                ResultPlan::Keep(v) => Some(v),
                ResultPlan::None | ResultPlan::DropUnused | ResultPlan::MaterializeUnit(_) => None,
            },
            origin: rw.origin,
            kind: OpKind::NativeRc(Box::new(rw.rc_op)),
        });
        if let ResultPlan::MaterializeUnit(unit_val) = rw.result {
            ops.push(Op {
                result: Some(unit_val),
                origin: rw.origin,
                kind: OpKind::Const(ConstTree::Unit),
            });
        }
        *fm.term_mut(rw.block) = RTerm::Goto(normal);
    }

    if plan.needs_compact {
        crate::opt::dce::cleanup::compact_values(fm.raw_mut());
    }
}

struct ExtractedAction {
    handle_ty: Option<TypeId>,
    pointee_ty: TypeId,
    pointee: NativeRcPointeeShape,
    action: NativeRcAction,
    ephemeral_weak: bool,
}

fn plan_op_rewrite(
    ctx: &LowerPlanCtx<'_>,
    op: &Op,
    is_invoke: bool,
) -> Option<(NativeRcOp, ResultPlan)> {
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

    let extracted = extract_native_rc_action(ctx, op, callee, *std_op, args, is_invoke)?;
    let result_plan = plan_op_result(ctx, op.result, &extracted.action)?;

    // Check intrusive tier eligibility and fail closed on intrusive-incompatible actions.
    let pointee_is_intrusive = matches!(extracted.pointee, NativeRcPointeeShape::Sized)
        && is_intrusive_native_rc_pointee_in_plans(ctx.table, ctx.plans, extracted.pointee_ty)
        && ctx.table.is_indirect(extracted.pointee_ty)
        && !ctx.table.is_zst(extracted.pointee_ty)
        && extract_intrusive_struct_field_keys(ctx.table, ctx.interns, extracted.pointee_ty)
            .is_some();

    if pointee_is_intrusive
        && matches!(
            extracted.action,
            NativeRcAction::GetMutUnchecked { .. } | NativeRcAction::DetachWeak { .. }
        )
    {
        return None;
    }

    let (count_observed, needs_raw_map) = match extracted.handle_ty {
        Some(h) => (
            ctx.plans.heap.native_rc_is_count_observed(h),
            ctx.plans.heap.native_rc_needs_raw_map(h),
        ),
        None => (true, true),
    };
    let is_intrusive = pointee_is_intrusive
        && !matches!(
            extracted.action,
            NativeRcAction::GetMutUnchecked { .. }
                | NativeRcAction::DetachWeak { .. }
                | NativeRcAction::DowncastUnchecked { .. }
        );
    let tier = if is_intrusive {
        NativeRcTier::Intrusive {
            count_observed,
            needs_raw_map,
        }
    } else {
        NativeRcTier::Counted {
            count_observed,
            needs_raw_map,
        }
    };
    let drop_is_noop = native_rc_pointee_drop_is_noop(ctx.table, ctx.plans, extracted.pointee_ty);

    let rc_op = NativeRcOp {
        meta: NativeRcMeta {
            handle_ty: extracted.handle_ty,
            pointee_ty: extracted.pointee_ty,
            tier,
            pointee: extracted.pointee,
            drop_is_noop,
            ephemeral_weak: extracted.ephemeral_weak,
        },
        action: extracted.action,
    };
    Some((rc_op, result_plan))
}

fn plan_op_result(
    ctx: &LowerPlanCtx<'_>,
    result: Option<ValueId>,
    action: &NativeRcAction,
) -> Option<ResultPlan> {
    match action.produces_value() {
        Some(true) => {
            let res = result?;
            match action {
                NativeRcAction::IsUnique { .. }
                | NativeRcAction::PtrEq { .. }
                | NativeRcAction::WeakPtrEq { .. }
                    if !value_is_bool(ctx.func, ctx.table, res) =>
                {
                    return None;
                }
                NativeRcAction::StrongCount { .. }
                | NativeRcAction::WeakCount { .. }
                | NativeRcAction::WeakStrongCount { .. }
                | NativeRcAction::WeakWeakCount { .. }
                    if !value_is_u32(ctx.func, ctx.table, res) =>
                {
                    return None;
                }
                _ => {}
            }
            Some(ResultPlan::Keep(res))
        }
        Some(false) => match result {
            None => Some(ResultPlan::None),
            Some(res) => {
                let uses = ctx.use_counts?.get(res).copied().unwrap_or(0);
                if uses == 0 {
                    Some(ResultPlan::DropUnused)
                } else if is_baseline_unit_value(ctx.func, ctx.table, res) {
                    Some(ResultPlan::MaterializeUnit(res))
                } else {
                    None
                }
            }
        },
        None => None,
    }
}

fn extract_native_rc_action(
    ctx: &LowerPlanCtx<'_>,
    op: &Op,
    callee: &RCallee,
    std_op: StandardOperation,
    args: &[ValueId],
    is_invoke: bool,
) -> Option<ExtractedAction> {
    if std_op.is_native_weak() {
        return extract_weak_action(ctx, op, std_op, args, is_invoke);
    }
    match std_op {
        StandardOperation::NativeRcNew => {
            let [val] = args else { return None };
            let rc_ty = ctx.func.values.get(op.result?)?.ty;
            let (pointee_ty, pointee) = classify_rc_handle(ctx, rc_ty)?;
            if !matches!(pointee, NativeRcPointeeShape::Sized) {
                return None;
            }
            Some(ExtractedAction {
                handle_ty: Some(rc_ty),
                pointee_ty,
                pointee,
                action: NativeRcAction::New { val: *val },
                ephemeral_weak: false,
            })
        }
        StandardOperation::NativeRcClone
        | StandardOperation::NativeRcDeref
        | StandardOperation::NativeRcGetMutUnchecked
        | StandardOperation::NativeRcDrop
        | StandardOperation::NativeRcStrongCount
        | StandardOperation::NativeRcWeakCount
        | StandardOperation::NativeRcIsUnique
        | StandardOperation::NativeRcDetachWeak
        | StandardOperation::NativeRcAsPtr => {
            let [recv] = args else { return None };
            let rc_ty = ref_pointee_of_val(ctx, *recv)?;
            let (pointee_ty, pointee) = classify_rc_handle(ctx, rc_ty)?;
            if std_op == StandardOperation::NativeRcGetMutUnchecked
                && matches!(
                    pointee,
                    NativeRcPointeeShape::Slice { elem_ty }
                        if ctx.plans.utf16_str_enabled()
                            && crate::analysis::utf16_str::is_u16_ty(ctx.table, elem_ty)
                )
            {
                return None;
            }
            let action = match std_op {
                StandardOperation::NativeRcClone => NativeRcAction::Clone { recv: *recv },
                StandardOperation::NativeRcDeref => NativeRcAction::Deref { recv: *recv },
                StandardOperation::NativeRcGetMutUnchecked => {
                    NativeRcAction::GetMutUnchecked { recv: *recv }
                }
                StandardOperation::NativeRcDrop => NativeRcAction::Drop { recv: *recv },
                StandardOperation::NativeRcStrongCount => {
                    NativeRcAction::StrongCount { recv: *recv }
                }
                StandardOperation::NativeRcWeakCount => NativeRcAction::WeakCount { recv: *recv },
                StandardOperation::NativeRcIsUnique => NativeRcAction::IsUnique { recv: *recv },
                StandardOperation::NativeRcDetachWeak => NativeRcAction::DetachWeak { recv: *recv },
                StandardOperation::NativeRcAsPtr => NativeRcAction::AsPtr { recv: *recv },
                _ => unreachable!("matched above"),
            };
            Some(ExtractedAction {
                handle_ty: Some(rc_ty),
                pointee_ty,
                pointee,
                action,
                ephemeral_weak: false,
            })
        }
        StandardOperation::NativeRcDowngrade => {
            let [recv] = args else { return None };
            let res = op.result?;
            let rc_ty = ref_pointee_of_val(ctx, *recv)?;
            let weak_ty = ctx.func.values.get(res)?.ty;
            if !ctx.plans.heap.is_native_weak_ty(ctx.table, weak_ty) {
                return None;
            }
            let (pointee_ty, pointee) = classify_rc_handle(ctx, rc_ty)?;
            let ephemeral_weak =
                !is_invoke && ctx.ephemeral_ops.elided_downgrade_vals.contains(&res);
            Some(ExtractedAction {
                handle_ty: Some(rc_ty),
                pointee_ty,
                pointee,
                action: NativeRcAction::Downgrade { recv: *recv },
                ephemeral_weak,
            })
        }
        StandardOperation::NativeRcTryTake => {
            let [rc] = args else { return None };
            let rc_ty = ctx.func.values.get(*rc)?.ty;
            let (pointee_ty, pointee) = classify_rc_handle(ctx, rc_ty)?;
            if !matches!(pointee, NativeRcPointeeShape::Sized) {
                return None;
            }
            Some(ExtractedAction {
                handle_ty: Some(rc_ty),
                pointee_ty,
                pointee,
                action: NativeRcAction::TryTake { rc: *rc },
                ephemeral_weak: false,
            })
        }
        StandardOperation::NativeRcFromVec => {
            let [vec] = args else { return None };
            let vec_ty = ctx.func.values.get(*vec)?.ty;
            let rc_ty = ctx.func.values.get(op.result?)?.ty;
            let (pointee_ty, pointee) = classify_rc_handle(ctx, rc_ty)?;
            if !matches!(pointee, NativeRcPointeeShape::Slice { .. }) {
                return None;
            }
            if !ctx.plans.heap.is_native_vec_ty(ctx.table, vec_ty) || is_soa_vec_ty(ctx, vec_ty) {
                return None;
            }
            Some(ExtractedAction {
                handle_ty: Some(rc_ty),
                pointee_ty,
                pointee,
                action: NativeRcAction::FromVec { vec: *vec },
                ephemeral_weak: false,
            })
        }
        StandardOperation::NativeRcFromSliceCopy => {
            let [slice] = args else { return None };
            let rc_ty = ctx.func.values.get(op.result?)?.ty;
            let (pointee_ty, pointee) = classify_rc_handle(ctx, rc_ty)?;
            if !matches!(pointee, NativeRcPointeeShape::Slice { .. }) {
                return None;
            }
            Some(ExtractedAction {
                handle_ty: Some(rc_ty),
                pointee_ty,
                pointee,
                action: NativeRcAction::FromSliceCopy { slice: *slice },
                ephemeral_weak: false,
            })
        }
        StandardOperation::NativeRcFromStr | StandardOperation::NativeRcFromString => {
            extract_from_str_or_string_action(ctx, op, std_op, args)
        }
        StandardOperation::NativeRcIntoRaw
        | StandardOperation::NativeRcFromRaw
        | StandardOperation::NativeRcIncStrong
        | StandardOperation::NativeRcDecStrong
        | StandardOperation::NativeRcNewCyclicAlloc
        | StandardOperation::NativeRcNewCyclicInit
        | StandardOperation::NativeRcDowncastUnchecked
        | StandardOperation::RcPtrEq
        | StandardOperation::RcSameAlloc => {
            extract_raw_cyclic_or_eq_action(ctx, op, callee, std_op, args)
        }
        _ => None,
    }
}

fn extract_from_str_or_string_action(
    ctx: &LowerPlanCtx<'_>,
    op: &Op,
    std_op: StandardOperation,
    args: &[ValueId],
) -> Option<ExtractedAction> {
    let [s] = args else { return None };
    let rc_ty = ctx.func.values.get(op.result?)?.ty;
    let (pointee_ty, pointee) = classify_rc_handle(ctx, rc_ty)?;
    if !matches!(pointee, NativeRcPointeeShape::Str) {
        return None;
    }
    if std_op == StandardOperation::NativeRcFromString && !ctx.plans.heap.native_string_enabled() {
        return None;
    }
    let action = if std_op == StandardOperation::NativeRcFromStr {
        NativeRcAction::FromStr { s: *s }
    } else {
        NativeRcAction::FromString { s: *s }
    };
    Some(ExtractedAction {
        handle_ty: Some(rc_ty),
        pointee_ty,
        pointee,
        action,
        ephemeral_weak: false,
    })
}

fn extract_raw_cyclic_or_eq_action(
    ctx: &LowerPlanCtx<'_>,
    op: &Op,
    callee: &RCallee,
    std_op: StandardOperation,
    args: &[ValueId],
) -> Option<ExtractedAction> {
    match std_op {
        StandardOperation::NativeRcIntoRaw => {
            let [rc] = args else { return None };
            let rc_ty = ctx.func.values.get(*rc)?.ty;
            let (pointee_ty, pointee) = classify_rc_handle(ctx, rc_ty)?;
            Some(ExtractedAction {
                handle_ty: Some(rc_ty),
                pointee_ty,
                pointee,
                action: NativeRcAction::IntoRaw { rc: *rc },
                ephemeral_weak: false,
            })
        }
        StandardOperation::NativeRcFromRaw => {
            let [ptr] = args else { return None };
            let rc_ty = ctx.func.values.get(op.result?)?.ty;
            let (pointee_ty, pointee) = classify_rc_handle(ctx, rc_ty)?;
            Some(ExtractedAction {
                handle_ty: Some(rc_ty),
                pointee_ty,
                pointee,
                action: NativeRcAction::FromRaw { ptr: *ptr },
                ephemeral_weak: false,
            })
        }
        StandardOperation::NativeRcIncStrong | StandardOperation::NativeRcDecStrong => {
            let [ptr] = args else { return None };
            let ptr_ty = ctx.func.values.get(*ptr)?.ty;
            let ptr_peeled = ctx.table.peeled(ptr_ty);
            let TypeKind::RawPointer {
                pointee: pointee_ty,
                ..
            } = *value::kind(ctx.table, ptr_peeled)?
            else {
                return None;
            };
            if is_rc_cell_committed_for_pointee(ctx.table, ctx.plans, pointee_ty)
                || ctx
                    .plans
                    .heap
                    .is_native_rc_pointee_disqualified(ctx.table, pointee_ty)
            {
                return None;
            }
            let pointee = classify_pointee_shape(ctx.table, pointee_ty)?;
            if ctx.is_fat_str && matches!(pointee, NativeRcPointeeShape::Str) {
                return None;
            }
            let action = if std_op == StandardOperation::NativeRcIncStrong {
                NativeRcAction::IncStrong { ptr: *ptr }
            } else {
                NativeRcAction::DecStrong { ptr: *ptr }
            };
            Some(ExtractedAction {
                handle_ty: None,
                pointee_ty,
                pointee,
                action,
                ephemeral_weak: false,
            })
        }
        StandardOperation::NativeRcNewCyclicAlloc => {
            if !args.is_empty() {
                return None;
            }
            let weak_ty = ctx.func.values.get(op.result?)?.ty;
            let (pointee_ty, pointee) = classify_weak_handle(ctx, weak_ty)?;
            if !matches!(pointee, NativeRcPointeeShape::Sized) {
                return None;
            }
            Some(ExtractedAction {
                handle_ty: Some(weak_ty),
                pointee_ty,
                pointee,
                action: NativeRcAction::NewCyclicAlloc,
                ephemeral_weak: false,
            })
        }
        StandardOperation::NativeRcNewCyclicInit => {
            let [weak, val] = args else { return None };
            let weak_ty = ctx.func.values.get(*weak)?.ty;
            if !ctx.plans.heap.is_native_weak_ty(ctx.table, weak_ty) {
                return None;
            }
            let rc_ty = ctx.func.values.get(op.result?)?.ty;
            let (pointee_ty, pointee) = classify_rc_handle(ctx, rc_ty)?;
            if !matches!(pointee, NativeRcPointeeShape::Sized) {
                return None;
            }
            Some(ExtractedAction {
                handle_ty: Some(rc_ty),
                pointee_ty,
                pointee,
                action: NativeRcAction::NewCyclicInit {
                    weak: *weak,
                    val: *val,
                },
                ephemeral_weak: false,
            })
        }
        StandardOperation::NativeRcDowncastUnchecked => {
            let [rc] = args else { return None };
            let src_ty = ctx.func.values.get(*rc)?.ty;
            let target_rc_ty = ctx.func.values.get(op.result?)?.ty;
            let (pointee_ty, pointee) = classify_rc_handle(ctx, src_ty)?;
            if !matches!(pointee, NativeRcPointeeShape::Dyn) {
                return None;
            }
            let (target_pointee_ty, target_pointee) = classify_rc_handle(ctx, target_rc_ty)?;
            if !matches!(target_pointee, NativeRcPointeeShape::Sized) {
                return None;
            }
            if is_intrusive_native_rc_pointee_in_plans(ctx.table, ctx.plans, target_pointee_ty)
                && ctx.table.is_indirect(target_pointee_ty)
                && !ctx.table.is_zst(target_pointee_ty)
                && extract_intrusive_struct_field_keys(ctx.table, ctx.interns, target_pointee_ty)
                    .is_some()
            {
                return None;
            }
            Some(ExtractedAction {
                handle_ty: Some(src_ty),
                pointee_ty,
                pointee,
                action: NativeRcAction::DowncastUnchecked {
                    rc: *rc,
                    target_rc_ty,
                },
                ephemeral_weak: false,
            })
        }
        StandardOperation::RcPtrEq | StandardOperation::RcSameAlloc => {
            if callee_is_rc_cell_op(ctx, callee) {
                return None;
            }
            let [lhs, rhs] = args else { return None };
            let rc_ty = ref_pointee_of_val(ctx, *lhs)?;
            let (pointee_ty, pointee) = classify_rc_handle(ctx, rc_ty)?;
            Some(ExtractedAction {
                handle_ty: Some(rc_ty),
                pointee_ty,
                pointee,
                action: NativeRcAction::PtrEq {
                    lhs: *lhs,
                    rhs: *rhs,
                    check_meta: std_op == StandardOperation::RcSameAlloc,
                },
                ephemeral_weak: false,
            })
        }
        _ => None,
    }
}

fn extract_weak_action(
    ctx: &LowerPlanCtx<'_>,
    op: &Op,
    std_op: StandardOperation,
    args: &[ValueId],
    is_invoke: bool,
) -> Option<ExtractedAction> {
    match std_op {
        StandardOperation::NativeWeakNew => {
            if !args.is_empty() {
                return None;
            }
            let weak_ty = ctx.func.values.get(op.result?)?.ty;
            let (pointee_ty, pointee) = classify_weak_handle(ctx, weak_ty)?;
            if matches!(pointee, NativeRcPointeeShape::Dyn) {
                return None;
            }
            Some(ExtractedAction {
                handle_ty: Some(weak_ty),
                pointee_ty,
                pointee,
                action: NativeRcAction::WeakNew,
                ephemeral_weak: false,
            })
        }
        StandardOperation::NativeWeakClone
        | StandardOperation::NativeWeakDrop
        | StandardOperation::NativeWeakStrongCount
        | StandardOperation::NativeWeakWeakCount
        | StandardOperation::NativeWeakAsPtr => {
            let [recv] = args else { return None };
            let weak_ty = ref_pointee_of_val(ctx, *recv)?;
            let (pointee_ty, pointee) = classify_weak_handle(ctx, weak_ty)?;
            let ephemeral_weak = std_op == StandardOperation::NativeWeakDrop
                && !is_invoke
                && ctx.ephemeral_ops.elided_weak_drop_args.contains(recv);
            let action = match std_op {
                StandardOperation::NativeWeakClone => NativeRcAction::WeakClone { recv: *recv },
                StandardOperation::NativeWeakDrop => NativeRcAction::WeakDrop { recv: *recv },
                StandardOperation::NativeWeakStrongCount => {
                    NativeRcAction::WeakStrongCount { recv: *recv }
                }
                StandardOperation::NativeWeakWeakCount => {
                    NativeRcAction::WeakWeakCount { recv: *recv }
                }
                StandardOperation::NativeWeakAsPtr => NativeRcAction::WeakAsPtr { recv: *recv },
                _ => unreachable!("matched above"),
            };
            Some(ExtractedAction {
                handle_ty: Some(weak_ty),
                pointee_ty,
                pointee,
                action,
                ephemeral_weak,
            })
        }
        StandardOperation::NativeWeakUpgrade => {
            let [recv] = args else { return None };
            let res = op.result?;
            let weak_ty = ref_pointee_of_val(ctx, *recv)?;
            let (pointee_ty, pointee) = classify_weak_handle(ctx, weak_ty)?;
            let res_ty = ctx.func.values.get(res)?.ty;
            let peeled_res = ctx.table.peeled(res_ty);
            let some_v = ctx
                .table
                .variants(peeled_res)
                .iter()
                .find(|v| value::variant_name(ctx.interns, v) == "Some")?;
            let rc_ty = some_v.fields.first().map(|f| f.ty)?;
            if is_rc_cell_committed(ctx.table, ctx.plans, rc_ty) {
                return None;
            }
            Some(ExtractedAction {
                handle_ty: Some(weak_ty),
                pointee_ty,
                pointee,
                action: NativeRcAction::WeakUpgrade { recv: *recv },
                ephemeral_weak: false,
            })
        }
        StandardOperation::NativeWeakPtrEq => {
            let [lhs, rhs] = args else { return None };
            let weak_ty = ref_pointee_of_val(ctx, *lhs)?;
            let (pointee_ty, pointee) = classify_weak_handle(ctx, weak_ty)?;
            Some(ExtractedAction {
                handle_ty: Some(weak_ty),
                pointee_ty,
                pointee,
                action: NativeRcAction::WeakPtrEq {
                    lhs: *lhs,
                    rhs: *rhs,
                },
                ephemeral_weak: false,
            })
        }
        StandardOperation::NativeWeakIntoRaw => {
            let [weak] = args else { return None };
            let weak_ty = ctx.func.values.get(*weak)?.ty;
            let (pointee_ty, pointee) = classify_weak_handle(ctx, weak_ty)?;
            Some(ExtractedAction {
                handle_ty: Some(weak_ty),
                pointee_ty,
                pointee,
                action: NativeRcAction::WeakIntoRaw { weak: *weak },
                ephemeral_weak: false,
            })
        }
        StandardOperation::NativeWeakFromRaw => {
            let [ptr] = args else { return None };
            let weak_ty = ctx.func.values.get(op.result?)?.ty;
            let (pointee_ty, pointee) = classify_weak_handle(ctx, weak_ty)?;
            if matches!(
                pointee,
                NativeRcPointeeShape::Slice { elem_ty }
                    if ctx.plans.utf16_str_enabled()
                        && crate::analysis::utf16_str::is_u16_ty(ctx.table, elem_ty)
            ) {
                return None;
            }
            Some(ExtractedAction {
                handle_ty: Some(weak_ty),
                pointee_ty,
                pointee,
                action: NativeRcAction::WeakFromRaw { ptr: *ptr },
                ephemeral_weak: false,
            })
        }
        _ => None,
    }
}

fn classify_pointee_shape(table: &TypeTable, pointee_ty: TypeId) -> Option<NativeRcPointeeShape> {
    let desc = table.get(pointee_ty)?;
    if desc.layout.is_sized() {
        return Some(NativeRcPointeeShape::Sized);
    }
    match value::kind(table, table.peeled(pointee_ty))? {
        TypeKind::Slice(elem_ty) => {
            table.get(*elem_ty)?;
            Some(NativeRcPointeeShape::Slice { elem_ty: *elem_ty })
        }
        TypeKind::Str => Some(NativeRcPointeeShape::Str),
        TypeKind::Dynamic { .. } => Some(NativeRcPointeeShape::Dyn),
        _ => None,
    }
}

fn classify_rc_handle(
    ctx: &LowerPlanCtx<'_>,
    rc_ty: TypeId,
) -> Option<(TypeId, NativeRcPointeeShape)> {
    if !ctx.plans.heap.is_native_rc_ty(ctx.table, rc_ty)
        || is_rc_cell_committed(ctx.table, ctx.plans, rc_ty)
    {
        return None;
    }
    let pointee_ty = ctx.plans.heap.native_rc_or_weak_pointee(ctx.table, rc_ty)?;
    let shape = classify_pointee_shape(ctx.table, pointee_ty)?;
    Some((pointee_ty, shape))
}

fn classify_weak_handle(
    ctx: &LowerPlanCtx<'_>,
    weak_ty: TypeId,
) -> Option<(TypeId, NativeRcPointeeShape)> {
    if !ctx.plans.heap.is_native_weak_ty(ctx.table, weak_ty) {
        return None;
    }
    let pointee_ty = ctx
        .plans
        .heap
        .native_rc_or_weak_pointee(ctx.table, weak_ty)?;
    let shape = classify_pointee_shape(ctx.table, pointee_ty)?;
    Some((pointee_ty, shape))
}

fn ref_pointee_of_val(ctx: &LowerPlanCtx<'_>, val: ValueId) -> Option<TypeId> {
    let val_ty = ctx.func.values.get(val)?.ty;
    value::pointee_of(ctx.table, val_ty)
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

fn value_is_u32(func: &Func, table: &TypeTable, val: ValueId) -> bool {
    let Some(def) = func.values.get(val) else {
        return false;
    };
    matches!(
        table.get(table.peeled(def.ty)).map(|d| &d.kind),
        Some(TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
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

fn is_soa_vec_ty(ctx: &LowerPlanCtx<'_>, vec_ty: TypeId) -> bool {
    let Some(soa) = ctx.plans.soa else {
        return false;
    };
    let Some(elem_ty) = crate::analysis::heap::global_vec_elem_ty(ctx.table, vec_ty) else {
        return false;
    };
    soa.get(ctx.table, ctx.table.peeled(elem_ty)).is_some()
}

fn callee_is_rc_cell_op(ctx: &LowerPlanCtx<'_>, callee: &RCallee) -> bool {
    let Some(rc_cell_ops) = ctx.plans.repr.rc_cell_ops else {
        return false;
    };
    let RCallee::Direct { link_name, .. } = callee else {
        return false;
    };
    ctx.interns
        .str(*link_name)
        .is_some_and(|name| rc_cell_ops.contains_key(name))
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

fn is_rc_cell_committed_for_pointee(
    table: &TypeTable,
    plans: &WholeProgramPlans<'_>,
    pointee_ty: TypeId,
) -> bool {
    let Some(rc_cell_ops) = plans.repr.rc_cell_ops else {
        return false;
    };
    if rc_cell_ops.is_empty() {
        return false;
    }
    for entry in plans.items.values() {
        let Some(inline) = rc_cell_ops.get(entry.name.as_str()) else {
            continue;
        };
        let Some(rc_ty) = rc_cell_inline_target_ty(table, inline.op, entry) else {
            continue;
        };
        if let Some(TypeKind::Adt { args, .. }) = table.get(rc_ty).map(|d| &d.kind) {
            if args.first().copied() == Some(pointee_ty) {
                return true;
            }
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

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::num::NonZeroU64;

    use mires_jir_ssa::repr::{
        BlockTarget, CallLikeThrowingOpKind, FuncBuilder, PreAbi, Root, ThrowingOpKind,
    };
    use mires_object::jir::interns::StrId;
    use mires_object::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature};
    use mires_object::jir::types::{
        AdtKind, DropKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, HeapAllocator,
        IntFacts, JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary, StructCandidate,
        StructMeta, TypeDescriptor, VariantDescriptor,
    };
    use mires_object::jir::CallerLocation;

    use super::*;
    use crate::analysis::heap::HeapPlan;

    const O: OriginId = OriginId(0);
    const UNIT_TY: TypeId = TypeId(1);
    const U32_TY: TypeId = TypeId(2);
    const GLOBAL_TY: TypeId = TypeId(3);
    const RC_INNER_TY: TypeId = TypeId(4);
    const PTR_RC_INNER_TY: TypeId = TypeId(5);
    const RC_U32_TY: TypeId = TypeId(6);
    const REF_RC_U32_TY: TypeId = TypeId(7);
    const MUT_REF_RC_U32_TY: TypeId = TypeId(8);
    const REF_U32_TY: TypeId = TypeId(9);
    const WEAK_U32_TY: TypeId = TypeId(10);
    const REF_WEAK_U32_TY: TypeId = TypeId(11);
    const OPT_RC_U32_TY: TypeId = TypeId(12);
    const DROP_VAL_TY: TypeId = TypeId(13);
    const RC_INNER_DROP_TY: TypeId = TypeId(14);
    const PTR_RC_INNER_DROP_TY: TypeId = TypeId(15);
    const RC_DROP_TY: TypeId = TypeId(16);
    const MUT_REF_RC_DROP_TY: TypeId = TypeId(17);

    struct RcTestStrings {
        s_rc_inner: StrId,
        s_rc: StrId,
        s_weak: StrId,
        s_ptr: StrId,
        s_alloc: StrId,
        s_strong: StrId,
        s_weak_f: StrId,
        s_value: StrId,
    }

    struct RcFamilyIds {
        pointee: TypeId,
        inner: TypeId,
        ptr_inner: TypeId,
        rc: TypeId,
        ref_rc: Option<TypeId>,
        mut_ref_rc: TypeId,
        weak: Option<(TypeId, TypeId)>,
    }

    fn insert_rc_family(table: &mut TypeTable, s: &RcTestStrings, ids: RcFamilyIds) {
        let sz4 = LayoutFacts::sized(4, NonZeroU64::new(4).unwrap());
        let sz12 = LayoutFacts::sized(12, NonZeroU64::new(4).unwrap());
        table.insert(TypeDescriptor {
            id: ids.inner,
            name: Some(s.s_rc_inner),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 2,
                },
                args: vec![ids.pointee],
                abi: NominalAbi::C,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s.s_rc_inner,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s.s_strong),
                            ty: U32_TY,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s.s_weak_f),
                            ty: U32_TY,
                            offset: 4,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s.s_value),
                            ty: ids.pointee,
                            offset: 8,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: sz12,
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(ids.inner)
            },
        });
        table.insert(TypeDescriptor {
            id: ids.ptr_inner,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: ids.inner,
                mutable: false,
            },
            layout: sz4,
            js: JsFacts::plain(ids.ptr_inner),
        });
        table.insert(TypeDescriptor {
            id: ids.rc,
            name: Some(s.s_rc),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 3,
                },
                args: vec![ids.pointee, GLOBAL_TY],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s.s_rc,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s.s_ptr),
                            ty: ids.ptr_inner,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s.s_alloc),
                            ty: GLOBAL_TY,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta {
                        candidate: StructCandidate::Rc(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts {
                shape: sz4.shape,
                drop: DropKind::Own,
            },
            js: JsFacts::plain(ids.rc),
        });
        if let Some(ref_rc) = ids.ref_rc {
            table.insert(TypeDescriptor {
                id: ref_rc,
                name: None,
                kind: TypeKind::Reference {
                    pointee: ids.rc,
                    mutable: false,
                },
                layout: sz4,
                js: JsFacts::plain(ref_rc),
            });
        }
        table.insert(TypeDescriptor {
            id: ids.mut_ref_rc,
            name: None,
            kind: TypeKind::Reference {
                pointee: ids.rc,
                mutable: true,
            },
            layout: sz4,
            js: JsFacts::plain(ids.mut_ref_rc),
        });
        if let Some((weak_ty, ref_weak_ty)) = ids.weak {
            table.insert(TypeDescriptor {
                id: weak_ty,
                name: Some(s.s_weak),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 4,
                    },
                    args: vec![ids.pointee, GLOBAL_TY],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s.s_weak,
                        fields: IndexVec::from(vec![
                            FieldDescriptor {
                                key: FieldKey::Name(s.s_ptr),
                                ty: ids.ptr_inner,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(s.s_alloc),
                                ty: GLOBAL_TY,
                                offset: 4,
                            },
                        ]),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts {
                    shape: sz4.shape,
                    drop: DropKind::Own,
                },
                js: JsFacts::plain(weak_ty),
            });
            table.insert(TypeDescriptor {
                id: ref_weak_ty,
                name: None,
                kind: TypeKind::Reference {
                    pointee: weak_ty,
                    mutable: false,
                },
                layout: sz4,
                js: JsFacts::plain(ref_weak_ty),
            });
        }
    }

    fn make_interns() -> (Interns, StrId) {
        let mut interns = Interns::default();
        let s_global = interns.intern_str("Global");
        let strings = RcTestStrings {
            s_rc_inner: interns.intern_str("RcInner"),
            s_rc: interns.intern_str("Rc"),
            s_weak: interns.intern_str("Weak"),
            s_ptr: interns.intern_str("ptr"),
            s_alloc: interns.intern_str("alloc"),
            s_strong: interns.intern_str("strong"),
            s_weak_f: interns.intern_str("weak"),
            s_value: interns.intern_str("value"),
        };
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_drop_val = interns.intern_str("DropVal");
        let s_hook = interns.intern_str("rc_hook");

        let sz4 = LayoutFacts::sized(4, NonZeroU64::new(4).unwrap());
        interns.types.insert(TypeDescriptor {
            id: UNIT_TY,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(UNIT_TY),
        });
        interns.types.insert(TypeDescriptor {
            id: U32_TY,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: sz4,
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(U32_TY)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: REF_U32_TY,
            name: None,
            kind: TypeKind::Reference {
                pointee: U32_TY,
                mutable: false,
            },
            layout: sz4,
            js: JsFacts::plain(REF_U32_TY),
        });
        interns.types.insert(TypeDescriptor {
            id: GLOBAL_TY,
            name: Some(s_global),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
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
        interns.types.insert(TypeDescriptor {
            id: DROP_VAL_TY,
            name: Some(s_drop_val),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 20,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_drop_val,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(strings.s_value),
                        ty: U32_TY,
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
                ..JsFacts::plain(DROP_VAL_TY)
            },
        });

        insert_rc_family(
            &mut interns.types,
            &strings,
            RcFamilyIds {
                pointee: U32_TY,
                inner: RC_INNER_TY,
                ptr_inner: PTR_RC_INNER_TY,
                rc: RC_U32_TY,
                ref_rc: Some(REF_RC_U32_TY),
                mut_ref_rc: MUT_REF_RC_U32_TY,
                weak: Some((WEAK_U32_TY, REF_WEAK_U32_TY)),
            },
        );
        insert_rc_family(
            &mut interns.types,
            &strings,
            RcFamilyIds {
                pointee: DROP_VAL_TY,
                inner: RC_INNER_DROP_TY,
                ptr_inner: PTR_RC_INNER_DROP_TY,
                rc: RC_DROP_TY,
                ref_rc: None,
                mut_ref_rc: MUT_REF_RC_DROP_TY,
                weak: None,
            },
        );

        interns.types.insert(TypeDescriptor {
            id: OPT_RC_U32_TY,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 10,
                },
                args: vec![RC_U32_TY],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_none,
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_some,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: RC_U32_TY,
                                offset: 0,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts {
                shape: sz4.shape,
                drop: DropKind::Structural,
            },
            js: JsFacts::plain(OPT_RC_U32_TY),
        });
        (interns, s_hook)
    }

    fn hook_callee(hash: u64, link_name: StrId) -> RCallee {
        RCallee::Direct {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 2,
                    local_hash: hash,
                },
                instantiation: 0,
            },
            link_name,
        }
    }

    fn std_call(op: StandardOperation, args: Vec<ValueId>, hash: u64, link_name: StrId) -> OpKind {
        OpKind::Call {
            callee: hook_callee(hash, link_name),
            args,
            semantic: CallSemantic::Standard(op),
            track_caller: CallerLocation::None,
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

    #[test]
    fn lowers_plain_and_non_unwinding_invoke_rc_and_weak_ops() {
        let (interns, s_hook) = make_interns();
        let heap = HeapPlan::default().with_native_rc(true);
        let plans = WholeProgramPlans {
            heap: &heap,
            ..WholeProgramPlans::default()
        };

        let mut b = mk_builder(vec![U32_TY], OPT_RC_U32_TY, 100);
        let x = b.param(U32_TY, O);
        let bb_after_new = b.block();
        let bb_unwind = b.block();

        // Invoke(NativeRcNew) — non-unwinding, must lower to plain OpKind::NativeRc + Goto.
        let rc = b.invoke_op(
            FuncBuilder::ENTRY,
            CallLikeThrowingOpKind::Call {
                callee: hook_callee(1, s_hook),
                args: vec![x],
                semantic: CallSemantic::Standard(StandardOperation::NativeRcNew),
                track_caller: CallerLocation::None,
            },
            RC_U32_TY,
            O,
            BlockTarget::new(bb_after_new, Vec::new()),
            BlockTarget::new(bb_unwind, Vec::new()),
        );
        b.terminate(bb_unwind, RTerm::Throw(None));

        let cell_rc = b.cell(RC_U32_TY, false, O);
        b.effect(bb_after_new, OpKind::CellAlloc(cell_rc), O);
        b.effect(
            bb_after_new,
            OpKind::CellStore {
                cell: cell_rc,
                v: rc,
            },
            O,
        );
        let ref_rc = b.op(
            bb_after_new,
            OpKind::BorrowView {
                root: Root::Cell(cell_rc),
                path: Vec::new(),
                mutable: false,
            },
            REF_RC_U32_TY,
            O,
        );
        let cloned = b.op(
            bb_after_new,
            std_call(StandardOperation::NativeRcClone, vec![ref_rc], 2, s_hook),
            RC_U32_TY,
            O,
        );
        let _deref = b.op(
            bb_after_new,
            std_call(StandardOperation::NativeRcDeref, vec![ref_rc], 3, s_hook),
            REF_U32_TY,
            O,
        );
        let weak = b.op(
            bb_after_new,
            std_call(
                StandardOperation::NativeRcDowngrade,
                vec![ref_rc],
                4,
                s_hook,
            ),
            WEAK_U32_TY,
            O,
        );
        let cell_weak = b.cell(WEAK_U32_TY, false, O);
        b.effect(bb_after_new, OpKind::CellAlloc(cell_weak), O);
        b.effect(
            bb_after_new,
            OpKind::CellStore {
                cell: cell_weak,
                v: weak,
            },
            O,
        );
        let ref_weak = b.op(
            bb_after_new,
            OpKind::BorrowView {
                root: Root::Cell(cell_weak),
                path: Vec::new(),
                mutable: false,
            },
            REF_WEAK_U32_TY,
            O,
        );
        let upgraded = b.op(
            bb_after_new,
            std_call(
                StandardOperation::NativeWeakUpgrade,
                vec![ref_weak],
                5,
                s_hook,
            ),
            OPT_RC_U32_TY,
            O,
        );
        let cell_cloned = b.cell(RC_U32_TY, false, O);
        b.effect(bb_after_new, OpKind::CellAlloc(cell_cloned), O);
        b.effect(
            bb_after_new,
            OpKind::CellStore {
                cell: cell_cloned,
                v: cloned,
            },
            O,
        );
        let mut_cloned = b.op(
            bb_after_new,
            OpKind::BorrowView {
                root: Root::Cell(cell_cloned),
                path: Vec::new(),
                mutable: true,
            },
            MUT_REF_RC_U32_TY,
            O,
        );
        // Unit-result Drop with zero uses must lower with result == None and compact cleanly.
        let _unused_unit = b.op(
            bb_after_new,
            std_call(StandardOperation::NativeRcDrop, vec![mut_cloned], 6, s_hook),
            UNIT_TY,
            O,
        );
        b.terminate(bb_after_new, RTerm::Return(Some(upgraded)));

        let vf = b
            .finish()
            .into_verified_with_interns::<PreAbi>(&interns)
            .expect("pre-lowering IR verifies");
        let lowered = lower_native_rc(vf, &interns.types, &interns, &plans, false)
            .expect("native_rc_lower succeeds");

        assert!(lowered.carrier_policy().allows(Carrier::NativeRc));
        assert!(matches!(
            lowered.blocks[FuncBuilder::ENTRY].term,
            RTerm::Goto(ref t) if t.block == bb_after_new
        ));

        let mut actions = Vec::new();
        for block in &lowered.blocks {
            for op in block.all_ops() {
                if let OpKind::NativeRc(rc_op) = &op.kind {
                    actions.push((
                        rc_op.op_name(),
                        op.result.is_some(),
                        rc_op.meta.drop_is_noop,
                    ));
                }
            }
        }
        assert_eq!(
            actions,
            vec![
                ("NativeRc::New", true, true),
                ("NativeRc::Clone", true, true),
                ("NativeRc::Deref", true, true),
                ("NativeRc::Downgrade", true, true),
                ("NativeRc::WeakUpgrade", true, true),
                ("NativeRc::Drop", false, true),
            ]
        );
    }

    #[test]
    fn keeps_unwinding_drop_invoke_and_lowers_noop_drop_invoke() {
        let (interns, s_hook) = make_interns();
        let heap = HeapPlan::default().with_native_rc(true);
        let drop_glue = BTreeMap::from([(DROP_VAL_TY, "drop_val_glue".to_owned())]);
        let plans = WholeProgramPlans {
            heap: &heap,
            drop_glue: &drop_glue,
            ..WholeProgramPlans::default()
        };

        // 1. Non-noop `Invoke(NativeRcDrop)` on `Rc<DropVal>` must remain `RTerm::Invoke`.
        let mut b_unwind = mk_builder(vec![MUT_REF_RC_DROP_TY], UNIT_TY, 200);
        let p_drop = b_unwind.param(MUT_REF_RC_DROP_TY, O);
        let bb_ok = b_unwind.block();
        let bb_err = b_unwind.block();
        b_unwind.invoke_effect(
            FuncBuilder::ENTRY,
            ThrowingOpKind::Call {
                callee: hook_callee(10, s_hook),
                args: vec![p_drop],
                semantic: CallSemantic::Standard(StandardOperation::NativeRcDrop),
                track_caller: CallerLocation::None,
            },
            O,
            BlockTarget::new(bb_ok, Vec::new()),
            BlockTarget::new(bb_err, Vec::new()),
        );
        b_unwind.terminate(bb_ok, RTerm::Return(None));
        b_unwind.terminate(bb_err, RTerm::Throw(None));

        let vf_unwind = b_unwind
            .finish()
            .into_verified_with_interns::<PreAbi>(&interns)
            .expect("pre-lowering IR verifies");
        let lowered_unwind = lower_native_rc(vf_unwind, &interns.types, &interns, &plans, false)
            .expect("native_rc_lower succeeds");
        assert!(
            !lowered_unwind.carrier_policy().allows(Carrier::NativeRc),
            "unwinding Invoke(NativeRcDrop) must not rewrite or widen carriers"
        );
        assert!(matches!(
            lowered_unwind.blocks[FuncBuilder::ENTRY].term,
            RTerm::Invoke { .. }
        ));

        // 2. Noop `Invoke(NativeRcDrop)` on `Rc<u32>` must lower to plain `OpKind::NativeRc` + Goto.
        let mut b_noop = mk_builder(vec![MUT_REF_RC_U32_TY], UNIT_TY, 201);
        let p_u32 = b_noop.param(MUT_REF_RC_U32_TY, O);
        let bb_ok2 = b_noop.block();
        let bb_err2 = b_noop.block();
        b_noop.invoke_effect(
            FuncBuilder::ENTRY,
            ThrowingOpKind::Call {
                callee: hook_callee(11, s_hook),
                args: vec![p_u32],
                semantic: CallSemantic::Standard(StandardOperation::NativeRcDrop),
                track_caller: CallerLocation::None,
            },
            O,
            BlockTarget::new(bb_ok2, Vec::new()),
            BlockTarget::new(bb_err2, Vec::new()),
        );
        b_noop.terminate(bb_ok2, RTerm::Return(None));
        b_noop.terminate(bb_err2, RTerm::Throw(None));

        let vf_noop = b_noop
            .finish()
            .into_verified_with_interns::<PreAbi>(&interns)
            .expect("pre-lowering IR verifies");
        let lowered_noop = lower_native_rc(vf_noop, &interns.types, &interns, &plans, false)
            .expect("native_rc_lower succeeds");
        assert!(lowered_noop.carrier_policy().allows(Carrier::NativeRc));
        assert!(matches!(
            lowered_noop.blocks[FuncBuilder::ENTRY].term,
            RTerm::Goto(ref t) if t.block == bb_ok2
        ));
        assert!(matches!(
            lowered_noop.blocks[FuncBuilder::ENTRY].plain_ops.as_slice(),
            [Op {
                result: None,
                kind: OpKind::NativeRc(rc),
                ..
            }] if matches!(rc.action, NativeRcAction::Drop { .. }) && rc.meta.drop_is_noop
        ));
    }

    #[test]
    fn materializes_const_unit_for_used_unit_result_drop() {
        let (interns, s_hook) = make_interns();
        let heap = HeapPlan::default().with_native_rc(true);
        let plans = WholeProgramPlans {
            heap: &heap,
            ..WholeProgramPlans::default()
        };

        let mut b = mk_builder(vec![MUT_REF_RC_U32_TY], UNIT_TY, 202);
        let p_rc = b.param(MUT_REF_RC_U32_TY, O);
        let unit_res = b.op(
            FuncBuilder::ENTRY,
            std_call(StandardOperation::NativeRcDrop, vec![p_rc], 12, s_hook),
            UNIT_TY,
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(unit_res)));

        let vf = b
            .finish()
            .into_verified_with_interns::<PreAbi>(&interns)
            .expect("pre-lowering IR verifies");
        let lowered = lower_native_rc(vf, &interns.types, &interns, &plans, false)
            .expect("native_rc_lower succeeds");
        assert!(lowered.carrier_policy().allows(Carrier::NativeRc));
        assert!(matches!(
            lowered.blocks[FuncBuilder::ENTRY].plain_ops.as_slice(),
            [
                Op {
                    result: None,
                    kind: OpKind::NativeRc(rc),
                    ..
                },
                Op {
                    result: Some(v),
                    kind: OpKind::Const(ConstTree::Unit),
                    ..
                }
            ] if matches!(rc.action, NativeRcAction::Drop { .. }) && *v == unit_res
        ));
    }
}
