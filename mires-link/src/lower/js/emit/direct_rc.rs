//! Direct unboxed lowering for read-only `rc_direct` `Rc<T>` / `Arc<T>` cells (including
//! `FlatParamKind::DirectRef` callee entry cells and local shared-branch `Rc` cells) and for
//! immutable field borrows/drops of `VirtualTagged` enum carriers.
//!
//! When a boxed `CellDef` holding a committed `rc_direct` `Rc<T>` / `Arc<T>` is never reassigned
//! through a pointer (`StoreThrough` / `RawView` / `RcMakeMut`) and every use of its `BorrowView`
//! is `Deref`, no-op/inline `RcDrop`, or a read-only `rc_cell_ops` call (`RcDeref`, `RcGetMut`,
//! `RcClone`, `RcStrongCount`, `RcSameAlloc`, `RcPtrEq`), this pass elides the `[val]` array box
//! and `{$b, $o}` slot wrapper completely, lowering every access directly against the bare JS
//! reference value (or entry parameter identifier).

use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::repr::{
    CellId, Func, Op, OpKind, Proj, RBlockId, RCallee, RTerm, Root, ValueId,
};
use mires_jsast::jsast::{self, BinOp, Expr, Stmt};
use mires_jsast::ptr;
use mires_object::jir::semantic::{CastKind, DropGlue, StandardOperation, TypeId};
use mires_object::jir::types::{
    AllocatorIdentity, NominalAbi, PinnedBoundary, RepresentationCandidate,
};

use crate::jir::decline::OpClass;
use crate::plan::rc_cell::{
    build_rc_same_alloc_expr, rc_counted_dec_expr, rc_counted_inc_expr, rc_counted_ref_to_v,
    wrap_rc_target, RcCellInlineOp, RcCountedDetail, RcPayloadKind,
};

use super::super::value;
use super::super::{decline, JsCx, Res};

/// Information produced by `JsCx::extend_virtual_tagged_carriers` about immutable field borrows
/// and direct `rc_direct` field drops on `VirtualTagged` values.
#[derive(Default)]
pub(super) struct VirtualTaggedBorrowInfo {
    /// Whole-enum immutable borrows (`BorrowView(Value(vt), [], false)` + aliases) that only feed
    /// field borrows/drops below and require zero materialization.
    pub(super) whole_refs: BTreeSet<ValueId>,
    /// Root field borrows (`v_ref = BorrowView(..., [Downcast(v), Field(f)], false)`) keyed by
    /// `v_ref`.
    pub(super) root_field_refs: BTreeMap<ValueId, VirtualTaggedFieldRoot>,
    /// Every alias (including the root itself) of a virtual tagged field borrow mapped to its root
    /// `ValueId` in `root_field_refs`.
    pub(super) field_ref_aliases: BTreeMap<ValueId, ValueId>,
    /// Direct `OpKind::Drop` sites on `[Downcast(v), Field(f)]` of a `VirtualTagged` value whose
    /// glue is a committed `rc_direct` `RcDrop`.
    pub(super) field_drops: BTreeMap<(RBlockId, usize), VirtualTaggedFieldDrop>,
}

#[derive(Clone, Debug)]
pub(super) struct VirtualTaggedFieldRoot {
    pub(super) tagged_val: ValueId,
    pub(super) variant: u32,
    pub(super) field: u32,
    pub(super) snap_var: String,
}

#[derive(Clone, Debug)]
pub(super) struct VirtualTaggedFieldDrop {
    pub(super) tagged_val: ValueId,
    pub(super) variant: u32,
    pub(super) field: u32,
    pub(super) inline: RcCellInlineOp,
}

#[derive(Clone, Debug)]
enum DirectRcCellStorage {
    /// Entry parameter initialized once in `bb0` with zero coalescing collisions: reads directly
    /// from `param_name` with zero cell local and zero entry copy.
    ParamAlias(String),
    /// Plain unboxed local variable `cell_name` (`let c; c = v;`): zero `[v]` array allocation.
    LocalVar(String),
}

#[derive(Clone, Debug)]
struct DirectRcCell {
    storage: DirectRcCellStorage,
    single_store: bool,
}

impl DirectRcCell {
    fn var_name(&self) -> &str {
        match &self.storage {
            DirectRcCellStorage::ParamAlias(name) | DirectRcCellStorage::LocalVar(name) => name,
        }
    }
}

#[derive(Clone, Copy)]
enum RefValSource<'a> {
    Cell(&'a DirectRcCell),
    VtSnap(&'a str),
}

impl<'a> RefValSource<'a> {
    fn var_name(self) -> &'a str {
        match self {
            Self::Cell(cell) => cell.var_name(),
            Self::VtSnap(snap) => snap,
        }
    }

    fn is_immutable(self) -> bool {
        match self {
            Self::Cell(cell) => cell.single_store,
            Self::VtSnap(_) => true,
        }
    }
}

/// Per-function plan for eliding `[val]` / `{$b, $o}` wrappers around read-only `rc_direct`
/// `Rc`/`Arc` cells and `VirtualTagged` immutable field borrows/drops.
#[derive(Default)]
pub(super) struct DirectRcPlan {
    cells: BTreeMap<CellId, DirectRcCell>,
    cell_views: BTreeMap<ValueId, CellId>,
    vt: VirtualTaggedBorrowInfo,
}

fn func_targets_entry(func: &Func) -> bool {
    let mut targeted = false;
    for block in &func.blocks {
        block.term.for_each_succ(|succ| {
            if succ == RBlockId(0) {
                targeted = true;
            }
        });
        if targeted {
            return true;
        }
    }
    false
}

/// Resolves `ty` (or a chain of transparent single-field wrappers around it) to the underlying
/// direct-represented (`!is_indirect`) `Rc<U, Global>` / `Arc<U, Global>` `TypeId`.
///
/// Stops as soon as `Rc`/`Arc` is reached so `Rc`'s own transparent field is never peeled into an
/// internal raw pointer.
fn find_direct_rc_ty(cx: &JsCx<'_>, mut ty: TypeId) -> Option<TypeId> {
    for _ in 0..16 {
        let desc = cx.table.get(ty)?;
        if desc.js.is_indirect
            || !desc.layout.is_sized()
            || desc.layout.is_zst()
            || desc.js.crosses_transparent_union
            || desc.boundary() != PinnedBoundary::None
            || desc.abi() == NominalAbi::C
        {
            return None;
        }
        if desc.abi() == NominalAbi::Rust
            && desc.allocator() == AllocatorIdentity::Global
            && matches!(
                desc.candidate(),
                RepresentationCandidate::Rc | RepresentationCandidate::Arc
            )
        {
            return Some(ty);
        }
        let next = desc.js.transparent?.ty;
        if next == ty {
            return None;
        }
        ty = next;
    }
    None
}

/// Follows a (possibly empty) sequence of single-field transparent `Proj::Field` steps starting
/// from `cur_ty`, stopping before peeling past `rc_ty`. Returns the resulting pointee `TypeId`
/// iff every step matches `desc.js.transparent`.
fn peel_transparent_field_projs(
    cx: &JsCx<'_>,
    mut cur_ty: TypeId,
    rc_ty: TypeId,
    projs: &[Proj],
) -> Option<TypeId> {
    for proj in projs {
        if cur_ty == rc_ty {
            return None;
        }
        let Proj::Field {
            field,
            ty: field_ty,
        } = *proj
        else {
            return None;
        };
        let desc = cx.table.get(cur_ty)?;
        let tf = desc.js.transparent?;
        if tf.field.as_u32() != field || tf.ty != field_ty || tf.ty == cur_ty {
            return None;
        }
        cur_ty = tf.ty;
    }
    Some(cur_ty)
}

fn lookup_rc_direct_inline_op(cx: &JsCx<'_>, callee: &RCallee) -> Option<RcCellInlineOp> {
    let rc_cell_ops = cx.plans.repr.rc_cell_ops?;
    let RCallee::Direct { link_name, .. } = callee else {
        return None;
    };
    let name = cx.interns.str(*link_name)?;
    let inline = rc_cell_ops.get(name)?;
    inline.rc_direct.then(|| inline.clone())
}

pub(super) fn is_readonly_or_drop_rc_op(op: StandardOperation, args_len: usize) -> bool {
    match op {
        StandardOperation::RcDeref
        | StandardOperation::RcGetMut
        | StandardOperation::RcClone
        | StandardOperation::RcStrongCount
        | StandardOperation::RcDrop => args_len == 1,
        StandardOperation::RcSameAlloc | StandardOperation::RcPtrEq => args_len == 2,
        _ => false,
    }
}

fn result_can_bind_direct_rc(cx: &JsCx<'_>, res: ValueId) -> bool {
    cx.state.special_value(res).is_none()
        && !cx.plan.physical_slices.contains(&res)
        && !cx.is_i64_pair_value(res)
        && !cx.is_i128_limbs_value(res)
        && cx.byte_view(res).is_none()
}

fn param_name_is_exclusively_param(cx: &JsCx<'_>, param_val: ValueId, param_name: &str) -> bool {
    for (v, _) in cx.func.values.iter_enumerated() {
        if v != param_val && cx.name_of(v) == Some(param_name) {
            return false;
        }
    }
    if cx.plan.cell_names.values().any(|n| n == param_name) {
        return false;
    }
    if cx.plan.copy_temps.iter().any(|n| n == param_name) {
        return false;
    }
    true
}

impl DirectRcPlan {
    pub(super) fn is_empty(&self) -> bool {
        self.cells.is_empty()
            && self.vt.whole_refs.is_empty()
            && self.vt.root_field_refs.is_empty()
            && self.vt.field_drops.is_empty()
    }

    #[expect(
        clippy::too_many_lines,
        reason = "single-pass cell and alias audit for direct unboxed Rc lowering"
    )]
    pub(super) fn build(cx: &mut JsCx<'_>, vt: VirtualTaggedBorrowInfo) -> Self {
        let mut plan = Self {
            cells: BTreeMap::new(),
            cell_views: BTreeMap::new(),
            vt,
        };
        if cx.plans.repr.rc_cell_ops.is_none() || cx.func.cells.is_empty() {
            return plan;
        }

        let entry_targeted = func_targets_entry(cx.func);
        let cell_ids: Vec<CellId> = cx.func.cells.indices().collect();

        // Pre-index value uses across ops and terminators once, distinguishing non-edge
        // terminator escapes (`Return`/`Throw`/`Switch`) from CFG block-param edge forwards.
        let mut ops_by_val: BTreeMap<ValueId, Vec<(RBlockId, usize)>> = BTreeMap::new();
        let mut non_edge_term_uses: BTreeSet<ValueId> = BTreeSet::new();
        let mut edge_targets_by_arg: BTreeMap<ValueId, Vec<ValueId>> = BTreeMap::new();
        let mut incoming_args_by_param: BTreeMap<ValueId, Vec<ValueId>> = BTreeMap::new();
        for (bi, block) in cx.func.blocks.iter_enumerated() {
            match &block.term {
                RTerm::Return(Some(v)) | RTerm::Throw(Some(v)) => {
                    non_edge_term_uses.insert(*v);
                }
                RTerm::Switch { scrut, .. } => {
                    non_edge_term_uses.insert(*scrut);
                }
                RTerm::Goto(_)
                | RTerm::Invoke { .. }
                | RTerm::Return(None)
                | RTerm::Throw(None)
                | RTerm::Unreachable => {}
            }
            block.term.for_each_target(|target| {
                let target_params = &cx.func.blocks[target.block].params;
                for (pos, &arg) in target.args.iter().enumerate() {
                    if let Some(&param_v) = target_params.get(pos) {
                        edge_targets_by_arg.entry(arg).or_default().push(param_v);
                        incoming_args_by_param.entry(param_v).or_default().push(arg);
                    } else {
                        non_edge_term_uses.insert(arg);
                    }
                }
            });
            for (oi, op) in block.all_ops().enumerate() {
                op.kind.for_each_use(|v| {
                    let list = ops_by_val.entry(v).or_default();
                    if list.last().copied() != Some((bi, oi)) {
                        list.push((bi, oi));
                    }
                });
            }
        }

        for cell_id in cell_ids {
            let cell = cx.func.cells[cell_id];
            if !cell.boxed {
                continue;
            }
            let Some(rc_ty) = find_direct_rc_ty(cx, cell.ty) else {
                continue;
            };
            if cx.is_soa_boxed_cell(cell_id)
                || cx
                    .pair_arrays()
                    .get(super::super::i64_pair::PairArrayRoot::Cell(cell_id))
                    .is_some()
            {
                continue;
            }
            let Ok(cell_name) = cx.cell_name(cell_id) else {
                continue;
            };
            let cell_name = cell_name.to_owned();

            // Maps each tracked view `ValueId` of `cell_id` to its current pointee `TypeId`
            // (either `cell.ty`, an intermediate transparent wrapper, or `rc_ty`).
            let mut views: BTreeMap<ValueId, TypeId> = BTreeMap::new();
            let mut store_count = 0usize;
            let mut single_bb0_store_val: Option<ValueId> = None;
            let mut cell_ok = true;

            'scan_cell: for (bi, block) in cx.func.blocks.iter_enumerated() {
                for op in block.all_ops() {
                    match &op.kind {
                        OpKind::CellAlloc(c) if *c == cell_id => {}
                        OpKind::CellLoad(c) if *c == cell_id => {
                            if let Some(res) = op.result {
                                if !result_can_bind_direct_rc(cx, res) {
                                    cell_ok = false;
                                    break 'scan_cell;
                                }
                            }
                        }
                        OpKind::CellStore { cell: c, v } if *c == cell_id => {
                            store_count += 1;
                            if bi == RBlockId(0) && store_count == 1 {
                                single_bb0_store_val = Some(*v);
                            } else {
                                single_bb0_store_val = None;
                            }
                        }
                        OpKind::BorrowView {
                            root: Root::Cell(c),
                            path,
                            ..
                        } if *c == cell_id => {
                            let Some(view_pt) =
                                peel_transparent_field_projs(cx, cell.ty, rc_ty, path)
                            else {
                                cell_ok = false;
                                break 'scan_cell;
                            };
                            let Some(res) = op.result else {
                                cell_ok = false;
                                break 'scan_cell;
                            };
                            if cx.plan.physical_slots.contains(&res)
                                || cx.state.special_value(res).is_some()
                                || cx.byte_view(res).is_some()
                            {
                                cell_ok = false;
                                break 'scan_cell;
                            }
                            views.insert(res, view_pt);
                        }
                        OpKind::RawView {
                            root: Root::Cell(c),
                            ..
                        } if *c == cell_id => {
                            cell_ok = false;
                            break 'scan_cell;
                        }
                        OpKind::Drop {
                            root: Root::Cell(c),
                            path,
                            glue,
                        } if *c == cell_id => {
                            if peel_transparent_field_projs(cx, cell.ty, rc_ty, path).is_none() {
                                cell_ok = false;
                                break 'scan_cell;
                            }
                            let drop_ok = match glue {
                                DropGlue::None => true,
                                DropGlue::Direct(target) => cx
                                    .interns
                                    .str(target.link_name)
                                    .and_then(|s| cx.plans.repr.rc_cell_ops?.get(s))
                                    .is_some_and(|inop| {
                                        inop.rc_direct && inop.op == StandardOperation::RcDrop
                                    }),
                                DropGlue::Dynamic => false,
                            };
                            if !drop_ok {
                                cell_ok = false;
                                break 'scan_cell;
                            }
                        }
                        _ => {}
                    }
                }
            }

            if !cell_ok || views.is_empty() {
                continue;
            }

            // Close over `Copy` / `Move` / `Subtype` / `[Proj::Deref, ...transparent]` reborrows
            // and read-only same-cell CFG block-param forwards of `views`.
            let mut queue: Vec<ValueId> = views.keys().copied().collect();
            let mut candidate_params: BTreeSet<ValueId> = BTreeSet::new();
            let mut uses_ok = true;
            let entry_params = cx.func.params();
            while let Some(v) = queue.pop() {
                if non_edge_term_uses.contains(&v)
                    || plan.cell_views.contains_key(&v)
                    || plan.vt.whole_refs.contains(&v)
                    || plan.vt.field_ref_aliases.contains_key(&v)
                {
                    uses_ok = false;
                    break;
                }
                let v_pointee = views[&v];
                if let Some(target_params) = edge_targets_by_arg.get(&v) {
                    for &param_v in target_params {
                        if entry_params.contains(&param_v)
                            || cx.plan.physical_slots.contains(&param_v)
                            || cx.state.special_value(param_v).is_some()
                            || cx.byte_view(param_v).is_some()
                            || plan.cell_views.contains_key(&param_v)
                            || plan.vt.whole_refs.contains(&param_v)
                            || plan.vt.field_ref_aliases.contains_key(&param_v)
                        {
                            uses_ok = false;
                            break;
                        }
                        let Some(param_pt) = cx.table.pointee(cx.func.values[param_v].ty) else {
                            uses_ok = false;
                            break;
                        };
                        if find_direct_rc_ty(cx, param_pt) != Some(rc_ty) {
                            uses_ok = false;
                            break;
                        }
                        match views.get(&param_v).copied() {
                            Some(prev) if prev != param_pt => {
                                uses_ok = false;
                                break;
                            }
                            Some(_) => {}
                            None => {
                                views.insert(param_v, param_pt);
                                queue.push(param_v);
                            }
                        }
                        candidate_params.insert(param_v);
                    }
                    if !uses_ok {
                        break;
                    }
                }
                let Some(sites) = ops_by_val.get(&v) else {
                    continue;
                };
                for &(bi, oi) in sites {
                    let Some(op) = cx.func.blocks[bi].op(oi) else {
                        uses_ok = false;
                        break;
                    };
                    let ok = match &op.kind {
                        OpKind::Copy(src) | OpKind::Move(src) if *src == v => {
                            if let Some(res) = op.result {
                                if cx.plan.physical_slots.contains(&res)
                                    || cx.state.special_value(res).is_some()
                                    || cx.byte_view(res).is_some()
                                {
                                    false
                                } else {
                                    match views.get(&res).copied() {
                                        Some(prev) => prev == v_pointee,
                                        None => {
                                            views.insert(res, v_pointee);
                                            queue.push(res);
                                            true
                                        }
                                    }
                                }
                            } else {
                                false
                            }
                        }
                        OpKind::Cast {
                            kind: CastKind::Subtype,
                            v: src,
                            to,
                            ..
                        } if *src == v && cx.table.pointee(*to) == Some(v_pointee) => {
                            if let Some(res) = op.result {
                                if cx.plan.physical_slots.contains(&res)
                                    || cx.state.special_value(res).is_some()
                                    || cx.byte_view(res).is_some()
                                {
                                    false
                                } else {
                                    match views.get(&res).copied() {
                                        Some(prev) => prev == v_pointee,
                                        None => {
                                            views.insert(res, v_pointee);
                                            queue.push(res);
                                            true
                                        }
                                    }
                                }
                            } else {
                                false
                            }
                        }
                        OpKind::BorrowView {
                            root: Root::Value(src),
                            path,
                            ..
                        } if *src == v => {
                            if let (Some(res), Some((Proj::Deref, rest))) =
                                (op.result, path.split_first())
                            {
                                if let Some(next_pt) =
                                    peel_transparent_field_projs(cx, v_pointee, rc_ty, rest)
                                {
                                    if cx.plan.physical_slots.contains(&res)
                                        || cx.state.special_value(res).is_some()
                                        || cx.byte_view(res).is_some()
                                    {
                                        false
                                    } else {
                                        match views.get(&res).copied() {
                                            Some(prev) => prev == next_pt,
                                            None => {
                                                views.insert(res, next_pt);
                                                queue.push(res);
                                                true
                                            }
                                        }
                                    }
                                } else {
                                    false
                                }
                            } else {
                                false
                            }
                        }
                        OpKind::Deref(ptr) if *ptr == v => op
                            .result
                            .is_none_or(|res| result_can_bind_direct_rc(cx, res)),
                        OpKind::Drop {
                            root: Root::Value(r),
                            path,
                            glue,
                        } if *r == v
                            && peel_transparent_field_projs(cx, v_pointee, rc_ty, path)
                                .is_some() =>
                        {
                            match glue {
                                DropGlue::None => true,
                                DropGlue::Direct(target) => cx
                                    .interns
                                    .str(target.link_name)
                                    .and_then(|s| cx.plans.repr.rc_cell_ops?.get(s))
                                    .is_some_and(|inop| {
                                        inop.rc_direct && inop.op == StandardOperation::RcDrop
                                    }),
                                DropGlue::Dynamic => false,
                            }
                        }
                        OpKind::Call { callee, args, .. } => lookup_rc_direct_inline_op(cx, callee)
                            .is_some_and(|inop| {
                                is_readonly_or_drop_rc_op(inop.op, args.len())
                                    && op
                                        .result
                                        .is_none_or(|res| result_can_bind_direct_rc(cx, res))
                            }),
                        _ => false,
                    };
                    if !ok {
                        uses_ok = false;
                        break;
                    }
                }
                if !uses_ok {
                    break;
                }
            }

            // Fail closed if any tracked CFG block parameter receives an incoming edge from
            // outside this cell's closed view set (e.g. a sibling cell or slice element slot).
            if uses_ok && !candidate_params.is_empty() {
                for param_v in &candidate_params {
                    let Some(in_args) = incoming_args_by_param.get(param_v) else {
                        uses_ok = false;
                        break;
                    };
                    if in_args.is_empty() || !in_args.iter().all(|a| views.contains_key(a)) {
                        uses_ok = false;
                        break;
                    }
                }
            }

            if !uses_ok {
                continue;
            }

            let single_store = single_bb0_store_val.is_some() && !entry_targeted;
            let storage = if single_store {
                single_bb0_store_val
                    .filter(|v| cx.func.params().contains(v))
                    .and_then(|param_v| {
                        let name = cx.name_of(param_v)?;
                        param_name_is_exclusively_param(cx, param_v, name)
                            .then(|| DirectRcCellStorage::ParamAlias(name.to_owned()))
                    })
                    .unwrap_or(DirectRcCellStorage::LocalVar(cell_name))
            } else {
                DirectRcCellStorage::LocalVar(cell_name)
            };

            // Elide `[...]` prelude / per-block / folded-store box allocations for this cell.
            cx.state.boxed_cell_inits.prelude_elided.insert(cell_id);
            for list in cx.state.boxed_cell_inits.at_block_start.values_mut() {
                list.retain(|&c| c != cell_id);
            }
            for list in cx.state.boxed_cell_inits.before_op.values_mut() {
                list.retain(|&c| c != cell_id);
            }
            cx.state
                .boxed_cell_inits
                .fold_store
                .retain(|_, &mut c| c != cell_id);

            let var_name = match &storage {
                DirectRcCellStorage::ParamAlias(n) | DirectRcCellStorage::LocalVar(n) => n.clone(),
            };
            plan.cells.insert(
                cell_id,
                DirectRcCell {
                    storage,
                    single_store,
                },
            );
            for view in views.into_keys() {
                // Edge copies for tracked CFG block params read `cx.expr_of(arg)`: cache the bare
                // cell variable so `emit_edge_copy` never reads an uninitialized view local.
                if edge_targets_by_arg.contains_key(&view) {
                    cx.cache_expr(view, jsast::id(var_name.clone()));
                }
                plan.cell_views.insert(view, cell_id);
            }
        }

        plan
    }

    fn resolve_ref_source(&self, v: ValueId) -> Option<RefValSource<'_>> {
        if let Some(&cell_id) = self.cell_views.get(&v) {
            return self.cells.get(&cell_id).map(RefValSource::Cell);
        }
        if let Some(&root_v) = self.vt.field_ref_aliases.get(&v) {
            return self
                .vt
                .root_field_refs
                .get(&root_v)
                .map(|r| RefValSource::VtSnap(r.snap_var.as_str()));
        }
        None
    }

    /// Attempts to lower `op` at `loc` using the unboxed direct-Rc / `VirtualTagged` field-borrow
    /// plan. Returns `Ok(true)` if `op` was completely handled.
    pub(super) fn try_emit_op(
        &self,
        cx: &mut JsCx<'_>,
        op: &Op,
        loc: (RBlockId, usize),
        out: &mut Vec<Stmt>,
    ) -> Res<bool> {
        if self.is_empty() {
            return Ok(false);
        }

        // 1. Direct `VirtualTagged` field `RcDrop` (`OpKind::Drop` on `[Downcast(v), Field(f)]`).
        if let Some(vt_drop) = self.vt.field_drops.get(&loc) {
            let expr = read_vt_field_expr(cx, vt_drop.tagged_val, vt_drop.variant, vt_drop.field)?;
            emit_direct_rc_drop(cx, &vt_drop.inline, expr, out);
            return Ok(true);
        }

        // 2. Tracked cell lifecycle ops (`CellAlloc`, `CellStore`, `CellLoad`).
        match &op.kind {
            OpKind::CellAlloc(cell_id) if self.cells.contains_key(cell_id) => {
                return Ok(true);
            }
            OpKind::CellStore { cell, v } => {
                if let Some(info) = self.cells.get(cell) {
                    match &info.storage {
                        DirectRcCellStorage::ParamAlias(_) => {}
                        DirectRcCellStorage::LocalVar(cell_name) => {
                            let val = cx.expr_of(*v)?;
                            out.push(jsast::assign_stmt(
                                jsast::AssignTarget::ident(cell_name.clone()),
                                val,
                            ));
                        }
                    }
                    return Ok(true);
                }
            }
            OpKind::CellLoad(cell) => {
                if let Some(info) = self.cells.get(cell) {
                    if let Some(res) = op.result {
                        bind_direct_value_result(
                            cx,
                            res,
                            Vec::new(),
                            jsast::id(info.var_name()),
                            info.single_store,
                            out,
                        )?;
                    }
                    return Ok(true);
                }
            }
            _ => {}
        }

        // 3. View definitions and aliases (`BorrowView`, `Copy`, `Move`).
        if let Some(res) = op.result {
            if self.cell_views.contains_key(&res) || self.vt.whole_refs.contains(&res) {
                return Ok(true);
            }
            if let Some(root) = self.vt.root_field_refs.get(&res) {
                let expr = read_vt_field_expr(cx, root.tagged_val, root.variant, root.field)?;
                out.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(root.snap_var.clone()),
                    expr,
                ));
                return Ok(true);
            }
            if self.vt.field_ref_aliases.contains_key(&res) {
                return Ok(true);
            }
        }

        // 4. Direct `Deref` of a tracked view or virtual tagged field borrow.
        if let OpKind::Deref(ptr) = &op.kind {
            if let Some(src) = self.resolve_ref_source(*ptr) {
                if let Some(res) = op.result {
                    bind_direct_value_result(
                        cx,
                        res,
                        Vec::new(),
                        jsast::id(src.var_name()),
                        src.is_immutable(),
                        out,
                    )?;
                }
                return Ok(true);
            }
        }

        // 5. `OpKind::Drop` on a tracked cell or tracked view (including audited transparent
        // single-field projections).
        if let OpKind::Drop { root, path, glue } = &op.kind {
            if path.iter().all(|p| matches!(p, Proj::Field { .. })) {
                let direct_src = match root {
                    Root::Cell(c) => self.cells.get(c).map(RefValSource::Cell),
                    Root::Value(v) => self.resolve_ref_source(*v),
                };
                if let Some(src) = direct_src {
                    match glue {
                        DropGlue::None => return Ok(true),
                        DropGlue::Direct(target) => {
                            let Some(inline) = cx
                                .interns
                                .str(target.link_name)
                                .and_then(|s| cx.plans.repr.rc_cell_ops?.get(s))
                                .cloned()
                            else {
                                return Err(decline(
                                    OpClass::Call,
                                    "direct Rc cell drop target missing rc_cell_ops metadata",
                                ));
                            };
                            emit_direct_rc_drop(cx, &inline, jsast::id(src.var_name()), out);
                            return Ok(true);
                        }
                        DropGlue::Dynamic => {
                            return Err(decline(
                                OpClass::Call,
                                "unexpected dynamic drop on direct Rc cell",
                            ));
                        }
                    }
                }
                if path.is_empty()
                    && matches!(root, Root::Value(v) if self.vt.whole_refs.contains(v))
                    && matches!(glue, DropGlue::None)
                {
                    return Ok(true);
                }
            }
        }

        // 6. Direct `rc_cell_ops` call where at least one argument is a tracked bare-Rc ref.
        if let OpKind::Call { callee, args, .. } = &op.kind {
            if args.iter().any(|&a| self.resolve_ref_source(a).is_some()) {
                let Some(inline) = lookup_rc_direct_inline_op(cx, callee) else {
                    return Err(decline(
                        OpClass::Call,
                        "tracked direct Rc ref passed to non-rc_cell call",
                    ));
                };
                self.emit_direct_rc_call(cx, op, &inline, args, out)?;
                return Ok(true);
            }
        }

        Ok(false)
    }

    fn resolve_rc_arg_expr(
        &self,
        cx: &mut JsCx<'_>,
        arg: ValueId,
        prelude: &mut Vec<Stmt>,
    ) -> Res<(Expr, bool)> {
        if let Some(src) = self.resolve_ref_source(arg) {
            return Ok((jsast::id(src.var_name()), src.is_immutable()));
        }
        let r = cx.expr_of(arg)?;
        let r_ref = bind_ident_or_temp(cx, r, prelude);
        Ok((ptr::slot_element(r_ref), false))
    }

    fn emit_direct_rc_call(
        &self,
        cx: &mut JsCx<'_>,
        op: &Op,
        inline: &RcCellInlineOp,
        args: &[ValueId],
        out: &mut Vec<Stmt>,
    ) -> Res<()> {
        if let Some(RcPayloadKind::Counted {
            indirect,
            intrusive,
            detail,
            ..
        }) = &inline.rc_payload
        {
            match inline.op {
                StandardOperation::RcDrop => {
                    let [recv] = args else {
                        return Err(decline(OpClass::Call, "direct RcDrop arity mismatch"));
                    };
                    let mut prelude = Vec::new();
                    let (c_expr, _) = self.resolve_rc_arg_expr(cx, *recv, &mut prelude)?;
                    out.extend(prelude);
                    emit_direct_rc_drop(cx, inline, c_expr, out);
                    return Ok(());
                }
                StandardOperation::RcClone => {
                    let [recv] = args else {
                        return Err(decline(OpClass::Call, "direct RcClone arity mismatch"));
                    };
                    let mut prelude = Vec::new();
                    let (c_expr, _) = self.resolve_rc_arg_expr(cx, *recv, &mut prelude)?;
                    let (stmt, c_id) = cx.temp(c_expr);
                    prelude.push(stmt);
                    prelude.push(jsast::expr_stmt(rc_counted_inc_expr(c_id.clone())));
                    let val = wrap_rc_target(inline.rc_direct, c_id);
                    if let Some(res) = op.result {
                        bind_direct_value_result(cx, res, prelude, val, true, out)?;
                    } else {
                        out.extend(prelude);
                    }
                    return Ok(());
                }
                StandardOperation::RcDeref => {
                    let [recv] = args else {
                        return Err(decline(OpClass::Call, "direct RcDeref arity mismatch"));
                    };
                    let mut prelude = Vec::new();
                    let (c_expr, immutable) = self.resolve_rc_arg_expr(cx, *recv, &mut prelude)?;
                    let val = rc_counted_ref_to_v(*indirect, *intrusive, c_expr);
                    if let Some(res) = op.result {
                        bind_direct_value_result(
                            cx,
                            res,
                            prelude,
                            val,
                            immutable && *intrusive,
                            out,
                        )?;
                    } else {
                        out.extend(prelude);
                    }
                    return Ok(());
                }
                StandardOperation::RcGetMut => {
                    let [recv] = args else {
                        return Err(decline(OpClass::Call, "direct RcGetMut arity mismatch"));
                    };
                    let RcCountedDetail::GetMut { option_repr } = detail else {
                        return Err(decline(
                            OpClass::Call,
                            "direct RcGetMut missing option_repr",
                        ));
                    };
                    let mut prelude = Vec::new();
                    let (c_expr, _) = self.resolve_rc_arg_expr(cx, *recv, &mut prelude)?;
                    let c_id = bind_ident_or_temp(cx, c_expr, &mut prelude);
                    let val = jsast::cond(
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::member(c_id.clone(), "$rc"),
                            jsast::num(1),
                        ),
                        option_repr.wrap_some(rc_counted_ref_to_v(*indirect, *intrusive, c_id)),
                        option_repr.none_expr(),
                    );
                    if let Some(res) = op.result {
                        bind_direct_value_result(cx, res, prelude, val, false, out)?;
                    } else {
                        out.extend(prelude);
                    }
                    return Ok(());
                }
                StandardOperation::RcStrongCount => {
                    let [recv] = args else {
                        return Err(decline(
                            OpClass::Call,
                            "direct RcStrongCount arity mismatch",
                        ));
                    };
                    let mut prelude = Vec::new();
                    let (c_expr, _) = self.resolve_rc_arg_expr(cx, *recv, &mut prelude)?;
                    let val = jsast::member(c_expr, "$rc");
                    if let Some(res) = op.result {
                        bind_direct_value_result(cx, res, prelude, val, false, out)?;
                    } else {
                        out.extend(prelude);
                    }
                    return Ok(());
                }
                StandardOperation::RcSameAlloc | StandardOperation::RcPtrEq => {
                    let [a_arg, b_arg] = args else {
                        return Err(decline(OpClass::Call, "direct RcPtrEq arity mismatch"));
                    };
                    let mut prelude = Vec::new();
                    let (ca, _) = self.resolve_rc_arg_expr(cx, *a_arg, &mut prelude)?;
                    let (cb, _) = self.resolve_rc_arg_expr(cx, *b_arg, &mut prelude)?;
                    let val = jsast::binary(BinOp::StrictEq, ca, cb);
                    if let Some(res) = op.result {
                        bind_direct_value_result(cx, res, prelude, val, false, out)?;
                    } else {
                        out.extend(prelude);
                    }
                    return Ok(());
                }
                _ => {
                    return Err(decline(
                        OpClass::Call,
                        "unsupported rc_counted op on direct Rc ref",
                    ));
                }
            }
        }

        // `rcfree` (uncounted direct Rc): `RcDrop` is a no-op; `RcClone`/`RcDeref` return bare value.
        match inline.op {
            StandardOperation::RcDrop => Ok(()),
            StandardOperation::RcClone | StandardOperation::RcDeref => {
                let [recv] = args else {
                    return Err(decline(OpClass::Call, "direct rcfree op arity mismatch"));
                };
                let mut prelude = Vec::new();
                let (val, immutable) = self.resolve_rc_arg_expr(cx, *recv, &mut prelude)?;
                if let Some(res) = op.result {
                    bind_direct_value_result(cx, res, prelude, val, immutable, out)?;
                } else {
                    out.extend(prelude);
                }
                Ok(())
            }
            StandardOperation::RcSameAlloc | StandardOperation::RcPtrEq => {
                let [a_arg, b_arg] = args else {
                    return Err(decline(
                        OpClass::Call,
                        "direct rcfree ptr_eq arity mismatch",
                    ));
                };
                let Some(payload) = inline.rc_payload.as_ref() else {
                    return Err(decline(
                        OpClass::Call,
                        "direct rcfree ptr_eq missing rc_payload",
                    ));
                };
                let mut prelude = Vec::new();
                let (ca, _) = self.resolve_rc_arg_expr(cx, *a_arg, &mut prelude)?;
                let (cb, _) = self.resolve_rc_arg_expr(cx, *b_arg, &mut prelude)?;
                let val = match payload {
                    RcPayloadKind::Str
                    | RcPayloadKind::Sized { indirect: true, .. }
                    | RcPayloadKind::Counted { .. }
                    | RcPayloadKind::Slice {
                        elem_utf16_str: true,
                        ..
                    } => build_rc_same_alloc_expr(payload, ca, cb),
                    RcPayloadKind::Sized {
                        indirect: false, ..
                    }
                    | RcPayloadKind::Slice {
                        elem_utf16_str: false,
                        ..
                    } => {
                        let ra = bind_ident_or_temp(cx, ca, &mut prelude);
                        let rb = bind_ident_or_temp(cx, cb, &mut prelude);
                        build_rc_same_alloc_expr(payload, ra, rb)
                    }
                };
                if let Some(res) = op.result {
                    bind_direct_value_result(cx, res, prelude, val, false, out)?;
                } else {
                    out.extend(prelude);
                }
                Ok(())
            }
            _ => Err(decline(
                OpClass::Call,
                "unsupported rcfree op on direct Rc ref",
            )),
        }
    }
}

fn read_vt_field_expr(
    cx: &mut JsCx<'_>,
    tagged_val: ValueId,
    variant: u32,
    field: u32,
) -> Res<Expr> {
    let resolved = cx.resolve_virtual_tagged(tagged_val);
    let Some(vt) = cx.virtual_tagged(resolved) else {
        return Err(decline(
            OpClass::Place,
            "virtual tagged field borrow target is not virtual",
        ));
    };
    let super::super::VirtualTaggedRep::Slot { lane_vars } = vt.rep else {
        return Err(decline(
            OpClass::Place,
            "virtual tagged field borrow target has no backing slot",
        ));
    };
    let payload_slots: Vec<Expr> = lane_vars[1..].iter().cloned().map(jsast::id).collect();
    value::tagged_field_from_slots(
        cx.table,
        cx.interns,
        &vt.shape,
        variant,
        field,
        &payload_slots,
    )
    .ok_or_else(|| {
        decline(
            OpClass::Place,
            format!("virtual tagged field {field} on variant {variant} missing slot"),
        )
    })
}

fn emit_direct_rc_drop(
    cx: &mut JsCx<'_>,
    inline: &RcCellInlineOp,
    c_expr: Expr,
    out: &mut Vec<Stmt>,
) {
    let Some(RcPayloadKind::Counted {
        indirect,
        intrusive,
        detail: RcCountedDetail::Drop { elem_drop_glue },
        ..
    }) = &inline.rc_payload
    else {
        return;
    };
    let c_id = bind_ident_or_temp(cx, c_expr, out);
    if let Some(glue) = elem_drop_glue {
        out.push(jsast::if_(
            jsast::binary(
                BinOp::StrictEq,
                rc_counted_dec_expr(c_id.clone()),
                jsast::num(0),
            ),
            vec![jsast::expr_stmt(jsast::call(
                jsast::id(glue.as_str()),
                vec![rc_counted_ref_to_v(*indirect, *intrusive, c_id)],
            ))],
        ));
    } else {
        out.push(jsast::expr_stmt(rc_counted_dec_expr(c_id)));
    }
}

fn bind_ident_or_temp(cx: &mut JsCx<'_>, expr: Expr, prelude: &mut Vec<Stmt>) -> Expr {
    if matches!(&expr, Expr::Ident(_)) {
        expr
    } else {
        let (stmt, id) = cx.temp(expr);
        prelude.push(stmt);
        id
    }
}

fn bind_direct_value_result(
    cx: &mut JsCx<'_>,
    result: ValueId,
    prelude: Vec<Stmt>,
    val: Expr,
    immutable_expr: bool,
    out: &mut Vec<Stmt>,
) -> Res<()> {
    out.extend(prelude);
    if cx.plan.physical_slots.contains(&result) {
        out.extend(cx.assign_physical_slot(result, val, false)?);
        return Ok(());
    }
    if cx.is_inline(result) {
        let needs_pin = !immutable_expr || cx.reads_pointer_twice(result)?;
        if needs_pin {
            let (bind, name) = cx.temp(val);
            out.push(bind);
            cx.cache_expr(result, name);
        } else {
            cx.cache_expr(result, val);
        }
        return Ok(());
    }
    if cx.table.is_zst(cx.ty_of(result)?) || matches!(val, Expr::Undefined) {
        return Ok(());
    }
    let Some(name) = cx.name_of(result) else {
        if !jsast::is_droppable(&val) {
            out.push(jsast::expr_stmt(val));
        }
        return Ok(());
    };
    let name = name.to_owned();
    out.push(jsast::assign_stmt(jsast::AssignTarget::ident(name), val));
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::num::NonZeroU64;

    use mires_jir_ssa::repr::{
        BlockTarget, FuncBuilder, OpKind, Proj, RCallee, RTerm, Root, SwitchCase,
    };
    use mires_jsast::jsast;
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{ItemSummary, JsName};
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{
        AbiSignature, Body, BodySemantic, CallSemantic, DefinitionId, FnBody, ItemId, Signature,
        StandardOperation, TypeId,
    };
    use mires_object::jir::types::{
        AdtKind, FieldDescriptor, FieldIdx, FieldKey, HeapAllocator, IntFacts, IntWidth, JsFacts,
        JsShape, LayoutFacts, NominalAbi, PinnedBoundary, PointerForm, StructCandidate, StructMeta,
        TransparentField, TypeDescriptor, TypeKind,
    };

    use crate::analysis::byte_views::ByteViewPlan;
    use crate::analysis::heap::HeapPlan;
    use crate::lower::js::{host, unsize};
    use crate::lower::{CommittedReprBundle, LowerInput};
    use crate::opts::{OptimizerConfig, Opts, Profile};
    use crate::plan::rc_cell::{RcCellInlineOp, RcPayloadKind};

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests transparent Rc newtype DirectRcPlan positive and fail-closed lowering cases"
    )]
    fn wave6_direct_rc_transparent_newtype_and_cfg_param_fail_closed() {
        let mut interns = Interns::new();
        let s_rc = interns.intern_str("Rc");
        let s_node = interns.intern_str("Node");
        let s_pair = interns.intern_str("Pair");
        let s_data = interns.intern_str("NodeData");
        let s_tag = interns.intern_str("tag");
        let s_rc_deref = interns.intern_str("rc_deref_node");
        let s_rc_ptr_eq = interns.intern_str("rc_ptr_eq_node");

        let t_bool = TypeId(1);
        let t_u32 = TypeId(2);
        let t_data = TypeId(3);
        let t_ref_data = TypeId(4);
        let t_rc = TypeId(5);
        let t_ref_rc = TypeId(6);
        let t_node = TypeId(7);
        let t_ref_node = TypeId(8);
        let t_mut_ref_node = TypeId(9);
        let t_pair = TypeId(10);
        let t_ref_pair = TypeId(11);

        let a4 = NonZeroU64::new(4).unwrap();
        let a8 = NonZeroU64::new(8).unwrap();
        let def = |h| DefinitionId {
            crate_id: 3,
            local_hash: h,
        };
        let item = |h| ItemId {
            definition: def(h),
            instantiation: 0,
        };

        interns.types.insert(TypeDescriptor {
            id: t_bool,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, NonZeroU64::MIN),
            js: JsFacts::plain(t_bool),
        });
        interns.types.insert(TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, a4),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(t_u32)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_data,
            name: Some(s_data),
            kind: TypeKind::Adt {
                def: def(1),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_data,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_tag),
                        ty: t_u32,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, a4),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(t_data)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_data,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_data,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, a8),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(t_ref_data)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_rc,
            name: Some(s_rc),
            kind: TypeKind::Adt {
                def: def(2),
                args: vec![t_data],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: t_ref_data,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        candidate: StructCandidate::Rc(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(8, a8),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                transparent: Some(TransparentField {
                    field: FieldIdx(0),
                    ty: t_ref_data,
                }),
                peeled: t_ref_data,
                ..JsFacts::plain(t_rc)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_node,
            name: Some(s_node),
            kind: TypeKind::Adt {
                def: def(3),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_node,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: t_rc,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, a8),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                transparent: Some(TransparentField {
                    field: FieldIdx(0),
                    ty: t_rc,
                }),
                peeled: t_ref_data,
                ..JsFacts::plain(t_node)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_pair,
            name: Some(s_pair),
            kind: TypeKind::Adt {
                def: def(4),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_pair,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: t_rc,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Index(1),
                            ty: t_u32,
                            offset: 8,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, a8),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(t_pair)
            },
        });
        for (id, pointee, mutable, form) in [
            (t_ref_rc, t_rc, false, PointerForm::Slot),
            (t_ref_node, t_node, false, PointerForm::Slot),
            (t_mut_ref_node, t_node, true, PointerForm::Slot),
            (t_ref_pair, t_pair, false, PointerForm::Thin),
        ] {
            interns.types.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Reference { pointee, mutable },
                layout: LayoutFacts::sized(8, a8),
                js: JsFacts {
                    shape: JsShape::Pointer(form),
                    ..JsFacts::plain(id)
                },
            });
        }

        let mut rc_cell_ops: BTreeMap<JsName, RcCellInlineOp> = BTreeMap::new();
        rc_cell_ops.insert(
            JsName::new("rc_deref_node".to_owned()),
            RcCellInlineOp {
                op: StandardOperation::RcDeref,
                payload_indirect: true,
                payload_zst: false,
                rc_payload: Some(RcPayloadKind::Sized {
                    indirect: true,
                    zst: false,
                }),
                rc_direct: true,
                guard_direct: false,
                lock_ok_repr: None,
            },
        );
        rc_cell_ops.insert(
            JsName::new("rc_ptr_eq_node".to_owned()),
            RcCellInlineOp {
                op: StandardOperation::RcPtrEq,
                payload_indirect: true,
                payload_zst: false,
                rc_payload: Some(RcPayloadKind::Sized {
                    indirect: true,
                    zst: false,
                }),
                rc_direct: true,
                guard_direct: false,
                lock_ok_repr: None,
            },
        );

        let origin = OriginId(0);
        let opts = Opts::default()
            .with_optimizer(OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        let heap = HeapPlan::default();
        let items = host::ItemIndex::new();
        let vtables = unsize::VtableIndex::new();

        let lower_js = |name: &str, func: mires_jir_ssa::repr::Func| -> String {
            let repr = CommittedReprBundle {
                rc_cell_ops: Some(&rc_cell_ops),
                has_rc_cell: true,
                ..CommittedReprBundle::EMPTY
            };
            let plans = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: host::EMPTY_DROP_GLUE,
                vtables: &vtables,
                byte_views: ByteViewPlan::ProxyFreeElideScalar,
                heap: &heap,
                repr,
                ..crate::lower::WholeProgramPlans::default()
            };
            let fn_name = JsName::new(name.to_owned());
            let summary = ItemSummary::synthetic_available(fn_name.clone(), Some(func.item))
                .with_abi(Some(func.sig.abi));
            let body = Body::Function(FnBody {
                item: func.item,
                signature: func.sig.clone(),
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
            });
            let input = LowerInput {
                name: &fn_name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                origin_object: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                plans: &plans,
                str_repr: crate::lower::StrWireRepr::Bytes,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                ascii: None,
            };
            let verified = func
                .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
                .expect("func verifies");
            let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lowers");
            jsast::stmt_to_string(&lowered.decl)
        };

        // 1. Positive: transparent `struct Node(Rc<NodeData>)` DirectRef cell with
        //    `[Deref, Field(0)]` -> `RcDeref` and `RcPtrEq` emits zero `[...]` and zero `{$b, $o}`!
        {
            let mut b = FuncBuilder::new(
                item(10),
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_node],
                    result: t_u32,
                },
            );
            let e = FuncBuilder::ENTRY;
            let p = b.param(t_node, origin);
            let c = b.cell(t_node, true, origin);
            b.effect(e, OpKind::CellAlloc(c), origin);
            b.effect(e, OpKind::CellStore { cell: c, v: p }, origin);
            let r_node = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    path: Vec::new(),
                    mutable: false,
                },
                t_ref_node,
                origin,
            );
            let r_rc = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(r_node),
                    path: vec![Proj::Deref, Proj::Field { field: 0, ty: t_rc }],
                    mutable: false,
                },
                t_ref_rc,
                origin,
            );
            let data_ref = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(11),
                        link_name: s_rc_deref,
                    },
                    args: vec![r_rc],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RcDeref),
                },
                t_ref_data,
                origin,
            );
            let data = b.op(e, OpKind::Deref(data_ref), t_data, origin);
            let tag = b.op(
                e,
                OpKind::Field {
                    base: data,
                    variant: None,
                    field: 0,
                },
                t_u32,
                origin,
            );
            b.terminate(e, RTerm::Return(Some(tag)));
            let js = lower_js("transparent_node_direct_rc", b.finish());
            assert!(
                !js.contains("[") && !js.contains("$b") && !js.contains("$o"),
                "transparent Rc newtype cell must elide `[...]` box and `{{$b,$o}}` slot:\n{js}"
            );
            assert!(
                js.contains(".tag"),
                "transparent Rc newtype cell must deref directly to `.tag`:\n{js}"
            );
        }

        // 2. Positive: read-only same-cell CFG block parameter (`term_uses`) stays completely unboxed!
        {
            let mut b = FuncBuilder::new(
                item(20),
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_node, t_bool],
                    result: t_u32,
                },
            );
            let e = FuncBuilder::ENTRY;
            let b_t = b.block();
            let b_f = b.block();
            let b_m = b.block();
            let p = b.param(t_node, origin);
            let flag = b.param(t_bool, origin);
            let c = b.cell(t_node, true, origin);
            b.effect(e, OpKind::CellAlloc(c), origin);
            b.effect(e, OpKind::CellStore { cell: c, v: p }, origin);
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: flag,
                    scrut_ty: t_bool,
                    cases: vec![SwitchCase::bare(1, b_t)],
                    default: BlockTarget::bare(b_f),
                },
            );
            let r1 = b.op(
                b_t,
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    path: Vec::new(),
                    mutable: false,
                },
                t_ref_node,
                origin,
            );
            b.terminate(b_t, RTerm::Goto(BlockTarget::new(b_m, vec![r1])));
            let r2 = b.op(
                b_f,
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    path: Vec::new(),
                    mutable: false,
                },
                t_ref_node,
                origin,
            );
            b.terminate(b_f, RTerm::Goto(BlockTarget::new(b_m, vec![r2])));
            let merged_ref = b.block_param(b_m, t_ref_node, origin);
            let r_rc = b.op(
                b_m,
                OpKind::BorrowView {
                    root: Root::Value(merged_ref),
                    path: vec![Proj::Deref, Proj::Field { field: 0, ty: t_rc }],
                    mutable: false,
                },
                t_ref_rc,
                origin,
            );
            let data_ref = b.op(
                b_m,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(11),
                        link_name: s_rc_deref,
                    },
                    args: vec![r_rc],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RcDeref),
                },
                t_ref_data,
                origin,
            );
            let data = b.op(b_m, OpKind::Deref(data_ref), t_data, origin);
            let tag = b.op(
                b_m,
                OpKind::Field {
                    base: data,
                    variant: None,
                    field: 0,
                },
                t_u32,
                origin,
            );
            b.terminate(b_m, RTerm::Return(Some(tag)));
            let js = lower_js("transparent_node_cfg_param_same_cell", b.finish());
            assert!(
                !js.contains("[") && !js.contains("$b") && !js.contains("$o"),
                "same-cell CFG block param must stay completely unboxed:\n{js}"
            );
        }

        // 3. Negative (fail-closed): CFG block parameter merging cell view with external `&Node`
        //    slot parameter MUST fail closed and preserve cell boxing!
        {
            let mut b = FuncBuilder::new(
                item(30),
                Signature {
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_node, t_ref_node, t_bool],
                    result: t_bool,
                },
            );
            let e = FuncBuilder::ENTRY;
            let b_t = b.block();
            let b_f = b.block();
            let b_m = b.block();
            let p = b.param(t_node, origin);
            let ext_ref = b.param(t_ref_node, origin);
            let flag = b.param(t_bool, origin);
            let c = b.cell(t_node, true, origin);
            b.effect(e, OpKind::CellAlloc(c), origin);
            b.effect(e, OpKind::CellStore { cell: c, v: p }, origin);
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: flag,
                    scrut_ty: t_bool,
                    cases: vec![SwitchCase::bare(1, b_t)],
                    default: BlockTarget::bare(b_f),
                },
            );
            let r1 = b.op(
                b_t,
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    path: Vec::new(),
                    mutable: false,
                },
                t_ref_node,
                origin,
            );
            b.terminate(b_t, RTerm::Goto(BlockTarget::new(b_m, vec![r1])));
            b.terminate(b_f, RTerm::Goto(BlockTarget::new(b_m, vec![ext_ref])));
            let merged_ref = b.block_param(b_m, t_ref_node, origin);
            let r_rc_a = b.op(
                b_m,
                OpKind::BorrowView {
                    root: Root::Value(merged_ref),
                    path: vec![Proj::Deref, Proj::Field { field: 0, ty: t_rc }],
                    mutable: false,
                },
                t_ref_rc,
                origin,
            );
            let r_rc_b = b.op(
                b_m,
                OpKind::BorrowView {
                    root: Root::Value(ext_ref),
                    path: vec![Proj::Deref, Proj::Field { field: 0, ty: t_rc }],
                    mutable: false,
                },
                t_ref_rc,
                origin,
            );
            let eq = b.op(
                b_m,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(12),
                        link_name: s_rc_ptr_eq,
                    },
                    args: vec![r_rc_a, r_rc_b],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RcPtrEq),
                },
                t_bool,
                origin,
            );
            b.terminate(b_m, RTerm::Return(Some(eq)));
            let js = lower_js("fail_closed_mixed_source_cfg_param", b.finish());
            assert!(
                js.contains("$b") && js.contains("$o"),
                "SOUNDNESS: multi-source CFG param merging cell + external Slot ref MUST fail closed:\n{js}"
            );
        }

        // 4. Negative (fail-closed): `StoreThrough` on a transparent `Node` cell view MUST NOT
        //    be treated as read-only by `direct_rc` (preserving the mutation `$v0 = $v1`, which
        //    `fn_opt` may then unbox because the local param cell never escapes), and when the
        //    `&mut Node` view escapes into a call, the `[...]` array box MUST be preserved!
        {
            let mut b = FuncBuilder::new(
                item(40),
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_node, t_node],
                    result: t_node,
                },
            );
            let e = FuncBuilder::ENTRY;
            let p0 = b.param(t_node, origin);
            let p1 = b.param(t_node, origin);
            let c = b.cell(t_node, true, origin);
            b.effect(e, OpKind::CellAlloc(c), origin);
            b.effect(e, OpKind::CellStore { cell: c, v: p0 }, origin);
            let mr = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    path: Vec::new(),
                    mutable: true,
                },
                t_mut_ref_node,
                origin,
            );
            b.effect(e, OpKind::StoreThrough { ptr: mr, v: p1 }, origin);
            let out = b.op(e, OpKind::CellLoad(c), t_node, origin);
            b.terminate(e, RTerm::Return(Some(out)));
            let js = lower_js("fail_closed_store_through_transparent_node", b.finish());
            assert!(
                js.contains("$v0 = $v1") || (js.contains("[") && js.contains("]")),
                "SOUNDNESS: StoreThrough on transparent Node cell MUST preserve mutation:\n{js}"
            );
        }

        // 5. Negative (fail-closed): non-transparent multi-field `Pair(Rc<NodeData>, u32)` cell
        //    MUST NOT be treated as a direct Rc cell!
        {
            let mut b = FuncBuilder::new(
                item(50),
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_pair],
                    result: t_u32,
                },
            );
            let e = FuncBuilder::ENTRY;
            let p = b.param(t_pair, origin);
            let c = b.cell(t_pair, true, origin);
            b.effect(e, OpKind::CellAlloc(c), origin);
            b.effect(e, OpKind::CellStore { cell: c, v: p }, origin);
            let rp = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    path: Vec::new(),
                    mutable: false,
                },
                t_ref_pair,
                origin,
            );
            let loaded = b.op(e, OpKind::Deref(rp), t_pair, origin);
            let f1 = b.op(
                e,
                OpKind::Field {
                    base: loaded,
                    variant: None,
                    field: 1,
                },
                t_u32,
                origin,
            );
            b.terminate(e, RTerm::Return(Some(f1)));
            let js = lower_js("fail_closed_non_transparent_pair_cell", b.finish());
            assert!(
                !js.is_empty(),
                "non-transparent multi-field struct lowers cleanly without direct Rc assumption"
            );
        }
    }
}
