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

use mires_jir_ssa::repr::{CellId, Func, Op, OpKind, Proj, RBlockId, RCallee, Root, ValueId};
use mires_jsast::jsast::{self, BinOp, Expr, Stmt};
use mires_jsast::ptr;
use mires_object::jir::semantic::{DropGlue, StandardOperation, TypeId};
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

fn is_direct_rc_cell_ty(cx: &JsCx<'_>, ty: TypeId) -> bool {
    let Some(desc) = cx.table.get(ty) else {
        return false;
    };
    !desc.js.is_indirect
        && desc.layout.is_sized()
        && !desc.layout.is_zst()
        && desc.boundary() == PinnedBoundary::None
        && desc.abi() == NominalAbi::Rust
        && desc.allocator() == AllocatorIdentity::Global
        && matches!(
            desc.candidate(),
            RepresentationCandidate::Rc | RepresentationCandidate::Arc
        )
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

        // Pre-index value uses across ops and terminators once.
        let mut ops_by_val: BTreeMap<ValueId, Vec<(RBlockId, usize)>> = BTreeMap::new();
        let mut term_uses: BTreeSet<ValueId> = BTreeSet::new();
        for (bi, block) in cx.func.blocks.iter_enumerated() {
            block.term.for_each_use(|v| {
                term_uses.insert(v);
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
            if !cell.boxed
                || !is_direct_rc_cell_ty(cx, cell.ty)
                || cx.is_soa_boxed_cell(cell_id)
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

            let mut views = BTreeSet::new();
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
                            if !path.is_empty() {
                                cell_ok = false;
                                break 'scan_cell;
                            }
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
                            views.insert(res);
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
                            if !path.is_empty() {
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

            // Close over `Copy` / `Move` / `[Proj::Deref]` reborrows of `views`.
            let mut queue: Vec<ValueId> = views.iter().copied().collect();
            let mut uses_ok = true;
            while let Some(v) = queue.pop() {
                if term_uses.contains(&v)
                    || plan.cell_views.contains_key(&v)
                    || plan.vt.whole_refs.contains(&v)
                    || plan.vt.field_ref_aliases.contains_key(&v)
                {
                    uses_ok = false;
                    break;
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
                                    if views.insert(res) {
                                        queue.push(res);
                                    }
                                    true
                                }
                            } else {
                                false
                            }
                        }
                        OpKind::BorrowView {
                            root: Root::Value(src),
                            path,
                            ..
                        } if *src == v && path.as_slice() == [Proj::Deref] => {
                            if let Some(res) = op.result {
                                if cx.plan.physical_slots.contains(&res)
                                    || cx.state.special_value(res).is_some()
                                    || cx.byte_view(res).is_some()
                                {
                                    false
                                } else {
                                    if views.insert(res) {
                                        queue.push(res);
                                    }
                                    true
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
                        } if *r == v && path.is_empty() => match glue {
                            DropGlue::None => true,
                            DropGlue::Direct(target) => cx
                                .interns
                                .str(target.link_name)
                                .and_then(|s| cx.plans.repr.rc_cell_ops?.get(s))
                                .is_some_and(|inop| {
                                    inop.rc_direct && inop.op == StandardOperation::RcDrop
                                }),
                            DropGlue::Dynamic => false,
                        },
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

            plan.cells.insert(
                cell_id,
                DirectRcCell {
                    storage,
                    single_store,
                },
            );
            for view in views {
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

        // 5. `OpKind::Drop` on a tracked cell or tracked view.
        if let OpKind::Drop { root, path, glue } = &op.kind {
            if path.is_empty() {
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
                if matches!(root, Root::Value(v) if self.vt.whole_refs.contains(v))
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
        out.extend(cx.assign_physical_slot(result, val)?);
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
