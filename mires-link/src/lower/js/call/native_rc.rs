//! Universal native `Rc<T, Global>`, `Arc<T, Global>`, `rc::Weak<T, Global>`, and
//! `sync::Weak<T, Global>` JS lowering (`StandardOperation::is_native_rc_or_weak`,
//! `StandardOperation::RcPtrEq`, and direct `OpKind::Drop` inlining).
//!
//! Runtime layout (for `NativeRc` / `NativeWeak` types not committed in Tier-0/1 `rc_cell`):
//! - Sized `Rc<T>` / `Arc<T>` / `Weak<T>`: `cell = { $rc, $wc, $v }`
//!   (`$v: undefined` for ZST `T` or dead/uninit cells).
//! - Unsized slice `Rc<[U]>`: `{ $p: { $rc, $wc, $v: buf }, $m: len }`.
//! - Unsized string `Rc<str>`: `{ $p: { $rc, $wc, $v: strOrBytes }, $m: byteLen }`.
//! - Trait object `Rc<dyn Trait>`: `{ $p: { $rc, $wc, $v: payload }, $m: vtable }`, where
//!   `vtable.$r === 1` marks direct concrete payloads (whose `&T` receiver is
//!   `{ $b: cell, $o: "$v" }`) and falsy marks indirect concrete payloads (`cell.$v`).
//! - When `Rc<T>` / `Weak<T>` itself is indirect (`table.is_indirect(ty)`), the JS carrier is
//!   wrapped in `{ ptr: carrier }`; when newtype-erased (`!table.is_indirect(ty)`), the JS value
//!   is `carrier` directly and `&Rc<T>` / `&mut Rc<T>` arrives as a `{ $b, $o }` slot.

use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::repr::{
    CellId, Func, NativeRcAction, NativeRcTier, Op, OpKind, Proj, RBlockId, RTerm, Root, ValueId,
};
use mires_jsast::jsast::{self, BinOp, CompoundOp, Expr, Stmt, UnOp};
use mires_jsast::ptr;
use mires_object::item::JsName;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{CallSemantic, CastKind, DropGlue, StandardOperation};
use mires_object::jir::types::{
    AdtKind, BoundaryKind, EnumRepr, FieldKey, PinnedBoundary, RepresentationCandidate,
    SpecializedEnumRepr, TypeId, TypeKind, TypeTable,
};
use mires_runtime::rt_helper::ShimHelper;

use crate::analysis::heap::native_rc::{
    extract_intrusive_struct_field_keys, is_global_weak_ty, EphemeralPtrEqWeakOps,
};
use crate::jir::decline::OpClass;
use crate::lower::WholeProgramPlans;
use crate::opt::dynamic_witness::{self, WitnessPass};

use super::super::ast_util::{call_rt, TypedArrayKind, TypedArrayKindExt};
use super::super::{decline, shim_call, value, JsCx, Res};
use super::Lowered;

/// Lowering-side ephemeral `Rc::downgrade` + `Weak::ptr_eq` + `Drop` `$wc` elision detector.
///
/// Extends `analysis::heap::native_rc::find_ephemeral_ptr_eq_weak_ops` with three critical
/// real-world MIR patterns:
/// 1. `OpKind::CellAlloc(c)` in entry block `bb0` while the ephemeral `CellStore`/`BorrowView`/
///    `Drop` lives inside a branch block `bbN` (`if`/`match`/`loop`, such as `diff_element`'s
///    `Value::Handler` `Rc::ptr_eq` arm in Preact): `CellAlloc` merely declares storage and never
///    observes the `Weak` value.
/// 2. Reused MIR local cells across disjoint blocks where every block's first non-`CellAlloc`
///    access is `CellStore`, the cell has no `RawView`/terminator use, and every store to that
///    cell in the entire function belongs to an accepted ephemeral candidate.
/// 3. Single-predecessor linear `Goto` chains (`bb0 -> Goto(bb1) -> ... -> Goto(bbk)` with empty
///    block params) and `[Proj::Deref]` reborrows of `&Weak`.
#[expect(
    clippy::too_many_lines,
    reason = "fail-closed whole-function verifier for ephemeral NativeRcDowngrade + NativeWeakPtrEq + Drop chains"
)]
pub(crate) fn find_ephemeral_ptr_eq_weak_ops_for_lowering(
    func: &Func,
    table: &TypeTable,
) -> EphemeralPtrEqWeakOps {
    let is_weak_ptr_eq_op = |kind: &OpKind| {
        matches!(
            kind,
            OpKind::Call {
                semantic: CallSemantic::Standard(StandardOperation::NativeWeakPtrEq),
                ..
            }
        ) || matches!(
            kind,
            OpKind::NativeRc(rc) if matches!(rc.action, NativeRcAction::WeakPtrEq { .. })
        )
    };
    let has_weak_ptr_eq = func
        .blocks
        .iter()
        .any(|block| block.plain_ops.iter().any(|op| is_weak_ptr_eq_op(&op.kind)));
    if !has_weak_ptr_eq {
        return EphemeralPtrEqWeakOps::default();
    }

    // Build maximal single-predecessor unconditional `Goto` linear chains (with empty params).
    let n_blocks = func.blocks.len();
    let mut pred_count = vec![0u32; n_blocks];
    let mut goto_succ: Vec<Option<usize>> = vec![None; n_blocks];
    for (bi, block) in func.blocks.iter().enumerate() {
        for (target, _) in block.term.edges() {
            if let Some(c) = pred_count.get_mut(target.0 as usize) {
                *c = c.saturating_add(1);
            }
        }
        if let RTerm::Goto(target) = &block.term {
            let succ = target.block.0 as usize;
            if succ != bi
                && target.args.is_empty()
                && func
                    .blocks
                    .get(target.block)
                    .is_some_and(|b| b.params.is_empty())
            {
                goto_succ[bi] = Some(succ);
            }
        }
    }

    let mut chain_id_of = vec![usize::MAX; n_blocks];
    let mut chains: Vec<Vec<usize>> = Vec::new();
    for start in 0..n_blocks {
        if chain_id_of[start] != usize::MAX {
            continue;
        }
        // Only start a chain at a block that is NOT the sole-pred Goto continuation of another.
        let is_continuation =
            pred_count[start] == 1 && (0..n_blocks).any(|p| goto_succ[p] == Some(start));
        if is_continuation {
            continue;
        }
        let cid = chains.len();
        let mut chain = Vec::new();
        let mut cur = start;
        while chain_id_of[cur] == usize::MAX {
            chain_id_of[cur] = cid;
            chain.push(cur);
            match goto_succ[cur] {
                Some(next) if pred_count[next] == 1 => cur = next,
                _ => break,
            }
        }
        chains.push(chain);
    }
    // Fallback for any pure-cycle blocks not reached above: give each its own 1-block chain.
    for (bi, cid_slot) in chain_id_of.iter_mut().enumerate() {
        if *cid_slot == usize::MAX {
            let cid = chains.len();
            *cid_slot = cid;
            chains.push(vec![bi]);
        }
    }

    const MULTI_CHAIN: usize = usize::MAX - 1;
    const UNSEEN_CHAIN: usize = usize::MAX;
    let mut val_use_chain = vec![UNSEEN_CHAIN; func.values.len()];
    let mut val_in_term = vec![false; func.values.len()];
    let mut cell_use_chain = vec![UNSEEN_CHAIN; func.cells.len()];
    let mut cell_in_term = vec![false; func.cells.len()];
    let mut cell_has_raw_view = vec![false; func.cells.len()];
    let mut cell_store_count = vec![0u32; func.cells.len()];
    let mut cell_first_non_alloc_is_store: Vec<bool> = vec![true; func.cells.len()];

    let mark_chain = |slot: &mut usize, cid: usize| {
        if *slot == UNSEEN_CHAIN {
            *slot = cid;
        } else if *slot != cid {
            *slot = MULTI_CHAIN;
        }
    };

    for (cid, chain) in chains.iter().enumerate() {
        let mut seen_cell_in_chain: BTreeSet<CellId> = BTreeSet::new();
        for &bi in chain {
            let block = &func.blocks[RBlockId(bi as u32)];
            for op in &block.plain_ops {
                op.kind.for_each_use(|u| {
                    if let Some(slot) = val_use_chain.get_mut(u.0 as usize) {
                        mark_chain(slot, cid);
                    }
                });
                // Intentionally ignore `OpKind::CellAlloc(c)` (emitted in `bb0` for every local).
                let cell_access = match &op.kind {
                    OpKind::CellStore { cell, .. } => Some((*cell, true, false)),
                    OpKind::CellLoad(c)
                    | OpKind::BorrowView {
                        root: Root::Cell(c),
                        ..
                    }
                    | OpKind::Drop {
                        root: Root::Cell(c),
                        ..
                    } => Some((*c, false, false)),
                    OpKind::RawView {
                        root: Root::Cell(c),
                        ..
                    } => Some((*c, false, true)),
                    _ => None,
                };
                if let Some((c, is_store, is_raw)) = cell_access {
                    let cidx = c.0 as usize;
                    if let Some(slot) = cell_use_chain.get_mut(cidx) {
                        mark_chain(slot, cid);
                    }
                    if is_raw {
                        if let Some(flag) = cell_has_raw_view.get_mut(cidx) {
                            *flag = true;
                        }
                    }
                    if is_store {
                        if let Some(cnt) = cell_store_count.get_mut(cidx) {
                            *cnt = cnt.saturating_add(1);
                        }
                    }
                    if seen_cell_in_chain.insert(c) && !is_store {
                        if let Some(flag) = cell_first_non_alloc_is_store.get_mut(cidx) {
                            *flag = false;
                        }
                    }
                }
            }
            block.term.for_each_use(|u| {
                if let Some(slot) = val_use_chain.get_mut(u.0 as usize) {
                    mark_chain(slot, cid);
                }
                if let Some(flag) = val_in_term.get_mut(u.0 as usize) {
                    *flag = true;
                }
            });
            if let RTerm::Invoke { op, .. } = &block.term {
                match &op.kind {
                    OpKind::CellLoad(c)
                    | OpKind::CellStore { cell: c, .. }
                    | OpKind::BorrowView {
                        root: Root::Cell(c),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(c),
                        ..
                    }
                    | OpKind::Drop {
                        root: Root::Cell(c),
                        ..
                    } => {
                        if let Some(flag) = cell_in_term.get_mut(c.0 as usize) {
                            *flag = true;
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    let val_local_to_chain = |v: ValueId, cid: usize| -> bool {
        let idx = v.0 as usize;
        !val_in_term.get(idx).copied().unwrap_or(true)
            && matches!(
                val_use_chain.get(idx).copied(),
                Some(c) if c == cid || c == UNSEEN_CHAIN
            )
    };
    let cell_eligible_in_chain = |c: CellId, cid: usize, chain_stores: u32| -> bool {
        let idx = c.0 as usize;
        !cell_in_term.get(idx).copied().unwrap_or(true)
            && !cell_has_raw_view.get(idx).copied().unwrap_or(true)
            && chain_stores == 1
            && (cell_use_chain.get(idx).copied() == Some(cid)
                || cell_first_non_alloc_is_store
                    .get(idx)
                    .copied()
                    .unwrap_or(false))
    };

    struct EphemeralCand {
        downgrade_val: ValueId,
        start_pos: usize,
        last_pos: usize,
        weak_vals: BTreeSet<ValueId>,
        weak_cells: BTreeSet<CellId>,
        drop_args: Vec<ValueId>,
        drop_positions: Vec<(usize, usize)>,
        op_loc: (usize, usize),
    }

    let mut all_cands: Vec<(usize, EphemeralCand)> = Vec::new();

    for (cid, chain) in chains.iter().enumerate() {
        let mut flat_ops: Vec<(usize, usize, &Op)> = Vec::new();
        let mut has_ptr_eq_here = false;
        let mut chain_cell_stores: BTreeMap<CellId, u32> = BTreeMap::new();
        for &bi in chain {
            for (oi, op) in func.blocks[RBlockId(bi as u32)]
                .plain_ops
                .iter()
                .enumerate()
            {
                if is_weak_ptr_eq_op(&op.kind) {
                    has_ptr_eq_here = true;
                }
                if let OpKind::CellStore { cell, .. } = op.kind {
                    *chain_cell_stores.entry(cell).or_default() += 1;
                }
                flat_ops.push((bi, oi, op));
            }
        }
        if !has_ptr_eq_here {
            continue;
        }

        let mut cands: Vec<EphemeralCand> = Vec::new();
        for (start_pos, &(start_bi, start_oi, op)) in flat_ops.iter().enumerate() {
            let is_downgrade = match &op.kind {
                OpKind::Call {
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcDowngrade),
                    args,
                    ..
                } => args.len() == 1,
                OpKind::NativeRc(rc) => matches!(rc.action, NativeRcAction::Downgrade { .. }),
                _ => false,
            };
            if !is_downgrade {
                continue;
            }
            let Some(w) = op.result else {
                continue;
            };
            if !func.ty(w).is_some_and(|t| is_global_weak_ty(table, t))
                || !val_local_to_chain(w, cid)
            {
                continue;
            }

            let mut weak_vals = BTreeSet::from([w]);
            let mut weak_cells = BTreeSet::new();
            let mut weak_refs = BTreeSet::new();
            let mut drop_args = Vec::new();
            let mut drop_positions = Vec::new();
            let mut saw_ptr_eq = false;
            let mut saw_drop = false;
            let mut last_pos = start_pos;
            let mut valid = true;

            let mut changed = true;
            while changed && valid {
                changed = false;
                for (pos, &(ubi, uoi, uop)) in flat_ops.iter().enumerate() {
                    let mut touches_val_or_ref = false;
                    uop.kind.for_each_use(|u| {
                        if weak_vals.contains(&u) || weak_refs.contains(&u) {
                            touches_val_or_ref = true;
                        }
                    });
                    let touches_cell = match &uop.kind {
                        OpKind::CellAlloc(_) => false,
                        OpKind::CellLoad(c)
                        | OpKind::CellStore { cell: c, .. }
                        | OpKind::BorrowView {
                            root: Root::Cell(c),
                            ..
                        }
                        | OpKind::RawView {
                            root: Root::Cell(c),
                            ..
                        }
                        | OpKind::Drop {
                            root: Root::Cell(c),
                            ..
                        } => weak_cells.contains(c),
                        _ => false,
                    };
                    if !touches_val_or_ref && !touches_cell {
                        continue;
                    }
                    if pos <= start_pos {
                        valid = false;
                        break;
                    }
                    last_pos = last_pos.max(pos);
                    match &uop.kind {
                        OpKind::Copy(u)
                        | OpKind::Move(u)
                        | OpKind::Cast {
                            kind: CastKind::Subtype,
                            v: u,
                            ..
                        } if weak_vals.contains(u) => {
                            let Some(r) = uop.result.filter(|&r| val_local_to_chain(r, cid)) else {
                                valid = false;
                                break;
                            };
                            if weak_vals.insert(r) {
                                changed = true;
                            }
                        }
                        OpKind::Copy(u)
                        | OpKind::Move(u)
                        | OpKind::Cast {
                            kind: CastKind::Subtype,
                            v: u,
                            ..
                        } if weak_refs.contains(u) => {
                            let Some(r) = uop.result.filter(|&r| val_local_to_chain(r, cid)) else {
                                valid = false;
                                break;
                            };
                            if weak_refs.insert(r) {
                                changed = true;
                            }
                        }
                        OpKind::CellStore { cell, v } if weak_vals.contains(v) => {
                            let local_stores = chain_cell_stores.get(cell).copied().unwrap_or(0);
                            if !cell_eligible_in_chain(*cell, cid, local_stores) {
                                valid = false;
                                break;
                            }
                            if weak_cells.insert(*cell) {
                                changed = true;
                            }
                        }
                        OpKind::CellLoad(c) if weak_cells.contains(c) => {
                            let Some(r) = uop.result.filter(|&r| val_local_to_chain(r, cid)) else {
                                valid = false;
                                break;
                            };
                            if weak_vals.insert(r) {
                                changed = true;
                            }
                        }
                        OpKind::BorrowView {
                            root: Root::Value(rv),
                            path,
                            ..
                        } if path.is_empty() && weak_vals.contains(rv) => {
                            let Some(r) = uop.result.filter(|&r| val_local_to_chain(r, cid)) else {
                                valid = false;
                                break;
                            };
                            if weak_refs.insert(r) {
                                changed = true;
                            }
                        }
                        OpKind::BorrowView {
                            root: Root::Value(rv),
                            path,
                            ..
                        } if path.as_slice() == [Proj::Deref] && weak_refs.contains(rv) => {
                            let Some(r) = uop.result.filter(|&r| val_local_to_chain(r, cid)) else {
                                valid = false;
                                break;
                            };
                            if weak_refs.insert(r) {
                                changed = true;
                            }
                        }
                        OpKind::BorrowView {
                            root: Root::Cell(c),
                            path,
                            ..
                        } if path.is_empty() && weak_cells.contains(c) => {
                            let Some(r) = uop.result.filter(|&r| val_local_to_chain(r, cid)) else {
                                valid = false;
                                break;
                            };
                            if weak_refs.insert(r) {
                                changed = true;
                            }
                        }
                        OpKind::Call {
                            semantic: CallSemantic::Standard(StandardOperation::NativeWeakPtrEq),
                            args: call_args,
                            ..
                        } if call_args.len() == 2
                            && !weak_vals.contains(&call_args[0])
                            && !weak_vals.contains(&call_args[1])
                            && (weak_refs.contains(&call_args[0])
                                || weak_refs.contains(&call_args[1])) =>
                        {
                            saw_ptr_eq = true;
                        }
                        OpKind::NativeRc(rc)
                            if matches!(
                                rc.action,
                                NativeRcAction::WeakPtrEq { lhs, rhs }
                                    if !weak_vals.contains(&lhs)
                                        && !weak_vals.contains(&rhs)
                                        && (weak_refs.contains(&lhs) || weak_refs.contains(&rhs))
                            ) =>
                        {
                            saw_ptr_eq = true;
                        }
                        OpKind::Call {
                            semantic: CallSemantic::Standard(StandardOperation::NativeWeakDrop),
                            args: call_args,
                            ..
                        } if call_args.len() == 1 && weak_refs.contains(&call_args[0]) => {
                            saw_drop = true;
                            drop_args.push(call_args[0]);
                            drop_positions.push((ubi, uoi));
                        }
                        OpKind::NativeRc(rc)
                            if matches!(
                                rc.action,
                                NativeRcAction::WeakDrop { recv } if weak_refs.contains(&recv)
                            ) =>
                        {
                            if let NativeRcAction::WeakDrop { recv } = rc.action {
                                saw_drop = true;
                                drop_args.push(recv);
                                drop_positions.push((ubi, uoi));
                            }
                        }
                        OpKind::Drop {
                            root: Root::Value(rv),
                            path,
                            ..
                        } if path.is_empty() && weak_vals.contains(rv) => {
                            saw_drop = true;
                            drop_positions.push((ubi, uoi));
                        }
                        OpKind::Drop {
                            root: Root::Cell(c),
                            path,
                            ..
                        } if path.is_empty() && weak_cells.contains(c) => {
                            saw_drop = true;
                            drop_positions.push((ubi, uoi));
                        }
                        _ => {
                            valid = false;
                            break;
                        }
                    }
                }
            }
            if !valid || !saw_ptr_eq || !saw_drop {
                continue;
            }
            drop_args.sort_unstable();
            drop_args.dedup();
            drop_positions.sort_unstable();
            drop_positions.dedup();
            cands.push(EphemeralCand {
                downgrade_val: w,
                start_pos,
                last_pos,
                weak_vals,
                weak_cells,
                drop_args,
                drop_positions,
                op_loc: (start_bi, start_oi),
            });
        }

        let mut alive = vec![true; cands.len()];
        loop {
            let mut allowed_drop_locs = BTreeSet::new();
            for (ci, c) in cands.iter().enumerate() {
                if alive[ci] {
                    allowed_drop_locs.extend(c.drop_positions.iter().copied());
                }
            }
            let mut removed_any = false;
            for (ci, c) in cands.iter().enumerate() {
                if !alive[ci] {
                    continue;
                }
                let window_ok = (c.start_pos + 1..=c.last_pos).all(|k| {
                    let (kbi, koi, kop) = flat_ops[k];
                    match &kop.kind {
                        OpKind::Const(_)
                        | OpKind::Copy(_)
                        | OpKind::Move(_)
                        | OpKind::Aggregate { .. }
                        | OpKind::Repeat { .. }
                        | OpKind::Field { .. }
                        | OpKind::SetField { .. }
                        | OpKind::Discriminant(_)
                        | OpKind::SetDiscriminant { .. }
                        | OpKind::CellAlloc(_)
                        | OpKind::CellLoad(_)
                        | OpKind::CellStore { .. }
                        | OpKind::BorrowView { .. }
                        | OpKind::RawView { .. }
                        | OpKind::SliceView { .. }
                        | OpKind::Deref(_)
                        | OpKind::Binary { .. }
                        | OpKind::Unary { .. }
                        | OpKind::VtableEq { .. }
                        | OpKind::SpillRead(_)
                        | OpKind::SpillWrite { .. }
                        | OpKind::Cast {
                            kind:
                                CastKind::Subtype
                                | CastKind::IntToInt
                                | CastKind::FloatToInt
                                | CastKind::FloatToFloat
                                | CastKind::IntToFloat,
                            ..
                        }
                        | OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        } => true,
                        OpKind::Call {
                            semantic:
                                CallSemantic::Standard(
                                    StandardOperation::NativeRcDowngrade
                                    | StandardOperation::NativeWeakPtrEq
                                    | StandardOperation::NativeRcDeref
                                    | StandardOperation::RcDeref,
                                ),
                            ..
                        } => true,
                        OpKind::NativeRc(rc)
                            if matches!(
                                rc.action,
                                NativeRcAction::Downgrade { .. }
                                    | NativeRcAction::WeakPtrEq { .. }
                                    | NativeRcAction::Deref { .. }
                            ) =>
                        {
                            true
                        }
                        OpKind::Call {
                            semantic: CallSemantic::Standard(StandardOperation::NativeWeakDrop),
                            ..
                        }
                        | OpKind::Drop { .. } => allowed_drop_locs.contains(&(kbi, koi)),
                        OpKind::NativeRc(rc)
                            if matches!(rc.action, NativeRcAction::WeakDrop { .. }) =>
                        {
                            allowed_drop_locs.contains(&(kbi, koi))
                        }
                        _ => false,
                    }
                });
                if !window_ok {
                    alive[ci] = false;
                    removed_any = true;
                }
            }
            if !removed_any {
                break;
            }
        }

        for (ci, c) in cands.into_iter().enumerate() {
            if alive[ci] {
                all_cands.push((cid, c));
            }
        }
    }

    // Fail-closed cell-consistency check: `try_lower_inline_native_rc_drop` keys cell elision by
    // `CellId`, so only retain candidates whose `weak_cells` have EVERY store in the function
    // covered by accepted ephemeral candidates (preventing mis-elision of a reused non-ephemeral
    // cell drop in another branch).
    let mut kept = vec![true; all_cands.len()];
    loop {
        let mut covered_stores: BTreeMap<CellId, u32> = BTreeMap::new();
        for (i, (_, c)) in all_cands.iter().enumerate() {
            if kept[i] {
                for &cell in &c.weak_cells {
                    *covered_stores.entry(cell).or_default() += 1;
                }
            }
        }
        let mut changed = false;
        for (i, (_, c)) in all_cands.iter().enumerate() {
            if !kept[i] {
                continue;
            }
            let all_cells_fully_covered = c.weak_cells.iter().all(|cell| {
                let total = cell_store_count.get(cell.0 as usize).copied().unwrap_or(0);
                let covered = covered_stores.get(cell).copied().unwrap_or(0);
                total > 0 && covered == total
            });
            if !all_cells_fully_covered {
                kept[i] = false;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let mut out = EphemeralPtrEqWeakOps::default();
    for (i, (_, c)) in all_cands.into_iter().enumerate() {
        if !kept[i] {
            continue;
        }
        out.elided_downgrade_vals.insert(c.downgrade_val);
        out.elided_weak_vals.extend(c.weak_vals);
        out.elided_weak_cells.extend(c.weak_cells);
        out.elided_weak_drop_args.extend(c.drop_args);
        out.elided_ops.insert(c.op_loc);
        for drop_loc in c.drop_positions {
            out.elided_ops.insert(drop_loc);
        }
    }
    out
}

const RC_STRONG: &str = ptr::PtrProp::RcStrong.as_str();
const RC_WEAK: &str = ptr::PtrProp::RcWeak.as_str();
const RC_VAL: &str = ptr::PtrProp::BoxVal.as_str();
const RC_RAW_SENTINEL: &str = ptr::PtrProp::RcRawPtr.as_str();
const RC_TOMBSTONE: &str = ptr::PtrProp::RcTombstone.as_str();
pub(in super::super) const VTABLE_DIRECT_FLAG: &str = "$r";

/// Maximum number of GC-holding payload fields cleared inline at a `try_lower_inline_native_rc_drop`
/// site for a count-observed intrusive `NativeRc` struct before delegating the cold `$rc === 1`
/// path to canonical `DropGlue(Rc<T>)`.
const INTRUSIVE_INLINE_GC_CLEAR_LIMIT: usize = 4;

const DANGLING_PTR_NUM: f64 = 4_294_967_295.0;

/// Pointee layout classification for a `NativeRc` / `NativeWeak` handle.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(in super::super) enum NativeRcPointee {
    Sized {
        ty: TypeId,
        indirect: bool,
        zst: bool,
        /// Exact JS property keys in declaration order when `ty` structurally qualifies for
        /// intrusive `NativeRc { $rc, $wc, ...fields }`.
        field_keys: Option<Vec<String>>,
        /// Subset of `field_keys` whose runtime JS values may retain GC-managed objects and must
        /// be cleared to `undefined` on intrusive drop when `$wc > 0`.
        gc_field_keys: Vec<String>,
    },
    Slice {
        elem_ty: TypeId,
        elem_zst: bool,
        elem_indirect: bool,
        elem_ta: Option<TypedArrayKind>,
        elem_utf16_str: bool,
    },
    Str,
    Dyn,
}

impl NativeRcPointee {
    #[inline]
    pub(in super::super) const fn is_fat(&self) -> bool {
        !matches!(self, Self::Sized { .. })
    }
}

/// Authoritative lowering-time predicate for intrusive `NativeRc { $rc, $wc, ...fields }`.
///
/// Shared by `lower/js/call/native_rc.rs`, `lower/js/emit/ops.rs::try_emit_direct_native_rc_deref`,
/// `build_native_rc_drop_stmts`, and `resolve_native_rc_drop_glue` so every lowering site agrees
/// 100% and fails closed whenever a post-`HeapPlan` layout pass (`PodFlat`, `FlatFields`, `SoA`,
/// `SplitI64Fields`, `raw_byte_derefs`, or committed `rc_cell`) applies to `pointee_ty`.
pub(crate) fn is_intrusive_native_rc_pointee_in_plans(
    table: &TypeTable,
    plans: &WholeProgramPlans<'_>,
    pointee_ty: TypeId,
) -> bool {
    if plans.byte_views.raw_byte_derefs()
        || !plans.heap.is_intrusive_native_rc_pointee(table, pointee_ty)
    {
        return false;
    }
    let peeled = table.peeled(pointee_ty);
    if peeled != pointee_ty {
        return false;
    }
    !(plans
        .pod_flat
        .is_some_and(|p| p.get(table, peeled).is_some())
        || plans
            .flat_fields
            .is_some_and(|p| p.get(table, peeled).is_some())
        || plans.soa.is_some_and(|s| s.get(table, peeled).is_some())
        || plans.heap.has_split_i64_field(peeled)
        || is_rc_cell_committed_for_pointee(table, plans, pointee_ty))
}

/// Resolved drop-glue action for a `NativeRc` pointee or slice element.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(in super::super) enum NativeRcDropGlue {
    /// Zero observable drop effect under the active heap and committed `rcfree` plans.
    Noop,
    /// Live drop glue function name from `WholeProgramPlans::drop_glue`.
    Call(String),
    /// Pointee needs dropping, but its drop glue is absent from `WholeProgramPlans::drop_glue`.
    Unavailable,
}

/// Returns `true` iff values of `ty` are guaranteed at JS runtime to hold only JS primitives
/// (`boolean`, `number`, `bigint`, `null`, `undefined`, or a module-level static sentinel /
/// constant tag string) that CANNOT retain any dynamically allocated JS object graph.
///
/// Used exclusively when clearing intrusive `NativeRc { $rc, $wc, ...fields }` fields after `$rc`
/// hits `0` while `$wc > 0`. Because `Weak::upgrade` checks `$rc > 0`, no Rust code can ever read
/// a dropped intrusive cell's payload fields again; clearing exists solely to keep surviving
/// `Weak` handles from retaining dropped subtrees in JS GC.
///
/// Walks transparent wrappers one layer at a time (never jumping straight to `table.peeled(ty)`),
/// checking `PinnedBoundary`, `BoundaryKind`, and `RepresentationCandidate` at EVERY layer so
/// host handles (e.g. `Cell<Option<Dom(Node(JsValue(HostHandle(u32))))>>` whose `peeled` is
/// `u32`) are NEVER misclassified as non-GC primitives.
///
/// Fails closed (`false`) on any indirect type (heap object / TypedArray / Array), `str`/`String`,
/// references/pointers, slices/arrays/structs/tuples/closures/dyn/host handles, or unknown types.
fn field_cannot_retain_gc(table: &TypeTable, ty: TypeId, depth: u8) -> bool {
    if depth > 12 {
        return false;
    }
    let Some(desc) = table.get(ty) else {
        return false;
    };
    if desc.boundary() != PinnedBoundary::None
        || !matches!(
            desc.boundary_kind(),
            BoundaryKind::None | BoundaryKind::Option | BoundaryKind::Result
        )
        || !matches!(
            desc.candidate(),
            RepresentationCandidate::None | RepresentationCandidate::StructuralEqEnum
        )
    {
        return false;
    }
    if desc.layout.is_zst() {
        return true;
    }
    if desc.js.is_indirect || desc.js.crosses_transparent_union {
        return false;
    }
    if let Some(trans) = desc.js.transparent {
        let declared_inner = match &desc.kind {
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => fields.get(trans.field).map(|f| f.ty),
            TypeKind::Tuple(elems) => elems.get(trans.field.0 as usize).copied(),
            _ => None,
        };
        let Some(inner_ty) = declared_inner else {
            return false;
        };
        if inner_ty == ty || !field_cannot_retain_gc(table, inner_ty, depth + 1) {
            return false;
        }
        return trans.ty == inner_ty
            || (trans.ty != ty && field_cannot_retain_gc(table, trans.ty, depth + 1));
    }
    match &desc.kind {
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Never => true,
        TypeKind::Pattern(inner) => {
            *inner != ty && field_cannot_retain_gc(table, *inner, depth + 1)
        }
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } if desc.js.peeled == ty => {
            if variants.iter().all(|v| {
                v.fields
                    .iter()
                    .all(|f| table.is_zst(f.ty) && field_cannot_retain_gc(table, f.ty, depth + 1))
            }) {
                return true;
            }
            match table.enum_repr(ty) {
                Some(EnumRepr::Specialized(
                    SpecializedEnumRepr::ZeroNicheU32 { .. }
                    | SpecializedEnumRepr::TaggedInt(_)
                    | SpecializedEnumRepr::TypeofUnion(_),
                )) => variants.iter().all(|v| {
                    v.fields
                        .iter()
                        .filter(|f| !table.is_zst(f.ty))
                        .all(|f| f.ty != ty && field_cannot_retain_gc(table, f.ty, depth + 1))
                }),
                Some(EnumRepr::Specialized(
                    SpecializedEnumRepr::NullNiche { some_variant, .. }
                    | SpecializedEnumRepr::SentinelNiche { some_variant, .. },
                )) => variants.get(some_variant).is_some_and(|v| {
                    let mut non_zst = v.fields.iter().filter(|f| !table.is_zst(f.ty));
                    let Some(f) = non_zst.next() else {
                        return true;
                    };
                    non_zst.next().is_none()
                        && f.ty != ty
                        && field_cannot_retain_gc(table, f.ty, depth + 1)
                }),
                _ => false,
            }
        }
        _ => false,
    }
}

/// Extracts the subset of intrusive struct JS property keys (in declaration order) whose field
/// types may retain JS GC object graphs and therefore must be cleared on `$wc > 0`.
fn extract_intrusive_struct_gc_field_keys(
    table: &TypeTable,
    interns: &Interns,
    pointee_ty: TypeId,
) -> Vec<String> {
    let Some(TypeKind::Adt {
        kind: AdtKind::Struct { fields, .. },
        ..
    }) = table.get(pointee_ty).map(|d| &d.kind)
    else {
        return Vec::new();
    };
    let omit_zst = value::can_omit_zst_struct_fields(table, interns, pointee_ty);
    let mut gc_keys = Vec::new();
    for field in fields {
        let is_zst = table.is_zst(field.ty);
        if (omit_zst && is_zst) || field_cannot_retain_gc(table, field.ty, 0) {
            continue;
        }
        if let Some(key) = match field.key {
            FieldKey::Name(id) => interns.str(id).map(str::to_owned),
            FieldKey::Index(i) => Some(i.to_string()),
            FieldKey::Transparent => None,
        } {
            gc_keys.push(key);
        }
    }
    gc_keys
}

/// Classifies the pointee `T` of a `NativeRc` / `NativeWeak` type into one of the four supported
/// runtime layouts (`Sized`, `Slice`, `Str`, `Dyn`), returning `None` (fail-closed) for custom DSTs.
pub(in super::super) fn classify_native_rc_pointee(
    table: &TypeTable,
    interns: &Interns,
    utf16_str_enabled: bool,
    pointee_ty: TypeId,
) -> Option<NativeRcPointee> {
    let desc = table.get(pointee_ty)?;
    if desc.layout.is_sized() {
        let indirect = table.is_indirect(pointee_ty);
        let zst = desc.layout.is_zst();
        let field_keys = if indirect && !zst {
            extract_intrusive_struct_field_keys(table, interns, pointee_ty)
        } else {
            None
        };
        let gc_field_keys = if field_keys.is_some() {
            extract_intrusive_struct_gc_field_keys(table, interns, pointee_ty)
        } else {
            Vec::new()
        };
        return Some(NativeRcPointee::Sized {
            ty: pointee_ty,
            indirect,
            zst,
            field_keys,
            gc_field_keys,
        });
    }
    match value::kind(table, table.peeled(pointee_ty))? {
        TypeKind::Slice(elem_ty) => {
            let elem_desc = table.get(*elem_ty)?;
            let elem_zst = elem_desc.layout.is_zst();
            let elem_indirect = table.is_indirect(*elem_ty);
            let elem_utf16_str =
                utf16_str_enabled && crate::analysis::utf16_str::is_u16_ty(table, *elem_ty);
            let elem_ta = if elem_zst || elem_utf16_str {
                None
            } else {
                TypedArrayKind::from_native_vec_elem(table, interns, *elem_ty)
            };
            Some(NativeRcPointee::Slice {
                elem_ty: *elem_ty,
                elem_zst,
                elem_indirect,
                elem_ta,
                elem_utf16_str,
            })
        }
        TypeKind::Str => Some(NativeRcPointee::Str),
        TypeKind::Dynamic { .. } => Some(NativeRcPointee::Dyn),
        _ => None,
    }
}

/// Returns the committed `RcCellInlineOp` for `rc_ty` (`Rc<T>` / `Arc<T>`) when committed in
/// Tier-0 (`rcfree`) or Tier-1 (`rc_counted` / intrusive) `rc_cell_ops`.
pub(in super::super) fn rc_cell_committed_op<'a>(
    table: &TypeTable,
    plans: &'a WholeProgramPlans<'a>,
    rc_ty: TypeId,
) -> Option<&'a crate::plan::rc_cell::RcCellInlineOp> {
    let rc_cell_ops = plans.repr.rc_cell_ops?;
    if rc_cell_ops.is_empty() {
        return None;
    }
    if let Some(drop_name) = plans.drop_glue.get(&rc_ty) {
        if let Some(inline) = rc_cell_ops.get(drop_name.as_str()) {
            return Some(inline);
        }
    }
    for entry in plans.items.values() {
        let Some(inline) = rc_cell_ops.get(entry.name.as_str()) else {
            continue;
        };
        if rc_cell_inline_target_ty(table, inline.op, entry) == Some(rc_ty) {
            return Some(inline);
        }
    }
    None
}

/// Returns `true` iff `rc_ty` (`Rc<T>` / `Arc<T>`) is committed in Tier-0 (`rcfree`) or Tier-1
/// (`rc_counted` / intrusive) `rc_cell_ops`, so `NativeRc` must never collide with its layout.
pub(in super::super) fn is_rc_cell_committed(
    table: &TypeTable,
    plans: &WholeProgramPlans<'_>,
    rc_ty: TypeId,
) -> bool {
    rc_cell_committed_op(table, plans, rc_ty).is_some()
}

/// Returns `true` iff any committed `rc_cell_ops` `Rc<T>` / `Arc<T>` targets `pointee_ty`.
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
    entry: &super::super::host::ItemEntry,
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

/// Field name holding the inner pointer on an indirect `Rc<T>` / `Arc<T>` / `Weak<T>` struct
/// (always `"ptr"` in liballoc, inspected from the type descriptor when available).
pub(in super::super) fn rc_ptr_field_name(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
) -> String {
    if let Some(fields) = table.struct_fields(ty) {
        for field in fields {
            if !table.is_zst(field.ty) {
                if let Some(name) = value::key_name(interns, field.key) {
                    return name;
                }
            }
        }
    }
    "ptr".to_owned()
}

pub(in super::super) fn native_rc_cell_inc_strong(cell: Expr) -> Expr {
    jsast::compound_assign(
        CompoundOp::Add,
        jsast::AssignTarget::member(cell, RC_STRONG),
        jsast::num(1),
    )
}

pub(in super::super) fn native_rc_cell_dec_strong(cell: Expr) -> Expr {
    jsast::compound_assign(
        CompoundOp::Sub,
        jsast::AssignTarget::member(cell, RC_STRONG),
        jsast::num(1),
    )
}

pub(in super::super) fn native_rc_cell_inc_weak(cell: Expr) -> Expr {
    jsast::compound_assign(
        CompoundOp::Add,
        jsast::AssignTarget::member(cell, RC_WEAK),
        jsast::num(1),
    )
}

pub(in super::super) fn native_rc_cell_dec_weak(cell: Expr) -> Expr {
    jsast::compound_assign(
        CompoundOp::Sub,
        jsast::AssignTarget::member(cell, RC_WEAK),
        jsast::num(1),
    )
}

fn rc_shadow_live_cell(cell: &Expr, detail: &str) -> Stmt {
    let cond = jsast::binary(
        BinOp::And,
        jsast::binary(
            BinOp::Ge,
            jsast::member(cell.clone(), RC_STRONG),
            jsast::num(1),
        ),
        jsast::binary(
            BinOp::Ge,
            jsast::member(cell.clone(), RC_WEAK),
            jsast::num(1),
        ),
    );
    dynamic_witness::js_shadow_abort_stmt(WitnessPass::NativeRc, detail, cond)
}

fn rc_shadow_released_cell(cell: &Expr, detail: &str) -> Stmt {
    let cond = jsast::binary(
        BinOp::And,
        jsast::binary(
            BinOp::StrictEq,
            jsast::member(cell.clone(), RC_STRONG),
            jsast::num(0),
        ),
        jsast::binary(
            BinOp::Ge,
            jsast::member(cell.clone(), RC_WEAK),
            jsast::num(0),
        ),
    );
    dynamic_witness::js_shadow_abort_stmt(WitnessPass::NativeRc, detail, cond)
}

fn rc_shadow_unique_cell(cell: &Expr, detail: &str) -> Stmt {
    let cond = jsast::binary(
        BinOp::And,
        jsast::binary(
            BinOp::StrictEq,
            jsast::member(cell.clone(), RC_STRONG),
            jsast::num(1),
        ),
        jsast::binary(
            BinOp::StrictEq,
            jsast::member(cell.clone(), RC_WEAK),
            jsast::num(1),
        ),
    );
    dynamic_witness::js_shadow_abort_stmt(WitnessPass::NativeRc, detail, cond)
}

fn rc_shadow_valid_counts(cell: &Expr, detail: &str) -> Stmt {
    let cond = jsast::binary(
        BinOp::And,
        jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::Ge,
                jsast::member(cell.clone(), RC_STRONG),
                jsast::num(0),
            ),
            jsast::binary(
                BinOp::Ge,
                jsast::member(cell.clone(), RC_WEAK),
                jsast::num(0),
            ),
        ),
        jsast::binary(
            BinOp::Or,
            jsast::binary(
                BinOp::StrictEq,
                jsast::member(cell.clone(), RC_STRONG),
                jsast::num(0),
            ),
            jsast::binary(
                BinOp::Ge,
                jsast::member(cell.clone(), RC_WEAK),
                jsast::num(1),
            ),
        ),
    );
    dynamic_witness::js_shadow_abort_stmt(WitnessPass::NativeRc, detail, cond)
}

/// Guarded on live `c.$wc > 0`: asserts `c.$rc === 0 || c.$wc >= 2` (and `c.$wc >= 0`),
/// remaining sound for `Weak::new()` (`$rc === 0, $wc === 0`) and `Rc::new_cyclic`
/// (`$rc === 0, $wc >= 1`).
fn rc_shadow_weak_drop_live(cell: &Expr) -> Stmt {
    let cond = jsast::binary(
        BinOp::And,
        jsast::binary(
            BinOp::Ge,
            jsast::member(cell.clone(), RC_WEAK),
            jsast::num(0),
        ),
        jsast::binary(
            BinOp::Or,
            jsast::binary(
                BinOp::StrictEq,
                jsast::member(cell.clone(), RC_WEAK),
                jsast::num(0),
            ),
            jsast::binary(
                BinOp::Or,
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(cell.clone(), RC_STRONG),
                    jsast::num(0),
                ),
                jsast::binary(
                    BinOp::Ge,
                    jsast::member(cell.clone(), RC_WEAK),
                    jsast::num(2),
                ),
            ),
        ),
    );
    dynamic_witness::js_shadow_abort_stmt(
        WitnessPass::NativeRc,
        "weak_drop refcount invariant violated",
        cond,
    )
}

fn rc_shadow_detach_pre(old_cell: &Expr) -> Stmt {
    let cond = jsast::binary(
        BinOp::And,
        jsast::binary(
            BinOp::StrictEq,
            jsast::member(old_cell.clone(), RC_STRONG),
            jsast::num(1),
        ),
        jsast::binary(
            BinOp::Ge,
            jsast::member(old_cell.clone(), RC_WEAK),
            jsast::num(2),
        ),
    );
    dynamic_witness::js_shadow_abort_stmt(
        WitnessPass::NativeRc,
        "rc_detach_weak pre-detach count invariant violated",
        cond,
    )
}

fn rc_shadow_detach_post(old_cell: &Expr, fresh: &Expr) -> Stmt {
    let old_ok = jsast::binary(
        BinOp::And,
        jsast::binary(
            BinOp::StrictEq,
            jsast::member(old_cell.clone(), RC_STRONG),
            jsast::num(0),
        ),
        jsast::binary(
            BinOp::Ge,
            jsast::member(old_cell.clone(), RC_WEAK),
            jsast::num(1),
        ),
    );
    let fresh_ok = jsast::binary(
        BinOp::And,
        jsast::binary(
            BinOp::StrictEq,
            jsast::member(fresh.clone(), RC_STRONG),
            jsast::num(1),
        ),
        jsast::binary(
            BinOp::StrictEq,
            jsast::member(fresh.clone(), RC_WEAK),
            jsast::num(1),
        ),
    );
    dynamic_witness::js_shadow_abort_stmt(
        WitnessPass::NativeRc,
        "rc_detach_weak post-detach count invariant violated",
        jsast::binary(BinOp::And, old_ok, fresh_ok),
    )
}

/// `if (c.$wc > 0 && (c.$wc -= 1) === 0 && c.$v !== undefined) { c.$v = undefined; }`
///
/// Works uniformly for standard `{ $rc, $wc, $v }` cells (clearing `$v` when `$wc` reaches `0`)
/// and intrusive `{ $rc, $wc, ...fields }` cells (where `$v` is absent so the hidden class is
/// never mutated).
pub(in super::super) fn emit_native_weak_drop_stmts(cell: Expr) -> Vec<Stmt> {
    let mut out = Vec::new();
    if dynamic_witness::enabled() {
        out.push(rc_shadow_weak_drop_live(&cell));
    }
    out.push(jsast::if_(
        jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::Gt,
                    jsast::member(cell.clone(), RC_WEAK),
                    jsast::num(0),
                ),
                jsast::binary(
                    BinOp::StrictEq,
                    native_rc_cell_dec_weak(cell.clone()),
                    jsast::num(0),
                ),
            ),
            jsast::binary(
                BinOp::StrictNe,
                jsast::member(cell.clone(), RC_VAL),
                jsast::undefined(),
            ),
        ),
        vec![jsast::assign_stmt(
            jsast::AssignTarget::member(cell, RC_VAL),
            jsast::undefined(),
        )],
    ));
    out
}

fn emit_native_weak_drop_stmts_for(cell: Expr, is_intrusive: bool) -> Vec<Stmt> {
    if is_intrusive {
        let mut out = Vec::new();
        if dynamic_witness::enabled() {
            out.push(rc_shadow_weak_drop_live(&cell));
        }
        out.push(jsast::if_(
            jsast::binary(
                BinOp::Gt,
                jsast::member(cell.clone(), RC_WEAK),
                jsast::num(0),
            ),
            vec![jsast::expr_stmt(native_rc_cell_dec_weak(cell))],
        ));
        out
    } else {
        emit_native_weak_drop_stmts(cell)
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

fn is_known_noop_drop_glue_from_plans(plans: &WholeProgramPlans<'_>, glue: &str) -> bool {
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

fn is_drop_preserving_transparent(table: &TypeTable, ty: TypeId, peeled: TypeId) -> bool {
    let mut cur = ty;
    for _ in 0..16 {
        if cur == peeled {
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

/// Resolves whether dropping `ty` is a no-op, requires calling a live drop glue function, or is
/// unavailable in `plans.drop_glue`.
///
/// Returns [`NativeRcDropGlue::Unavailable`] for intrusive `NativeRc` pointees so external inline
/// element-drop fast paths (`native_vec.rs`) that assume `{ $rc, $wc, $v }` fall back cleanly to
/// canonical `DropGlue(Rc<T>)` (which lowers via [`build_native_rc_drop_stmts`] with full
/// intrusive support).
pub(in super::super) fn resolve_native_rc_drop_glue(
    table: &TypeTable,
    plans: &WholeProgramPlans<'_>,
    ty: TypeId,
) -> NativeRcDropGlue {
    if is_intrusive_native_rc_pointee_in_plans(table, plans, ty) {
        return NativeRcDropGlue::Unavailable;
    }
    resolve_native_rc_drop_glue_inner(table, plans, ty)
}

/// Returns `true` iff dropping a `NativeRc<pointee_ty>` payload cannot execute any user
/// `Drop::drop` glue under the active `WholeProgramPlans`.
///
/// Fails closed (`false`) for `dyn Trait` (whose vtable drop slot may invoke arbitrary user
/// destructors), custom unsized DSTs, unknown types, and any sized/slice pointee whose drop glue
/// is live or unavailable.
pub(crate) fn native_rc_pointee_drop_is_noop(
    table: &TypeTable,
    plans: &WholeProgramPlans<'_>,
    pointee_ty: TypeId,
) -> bool {
    let Some(desc) = table.get(pointee_ty) else {
        return false;
    };
    if desc.layout.is_sized() {
        return matches!(
            resolve_native_rc_drop_glue_inner(table, plans, pointee_ty),
            NativeRcDropGlue::Noop
        );
    }
    match value::kind(table, table.peeled(pointee_ty)) {
        Some(TypeKind::Str) => true,
        Some(TypeKind::Slice(elem)) => matches!(
            resolve_native_rc_drop_glue_inner(table, plans, *elem),
            NativeRcDropGlue::Noop
        ),
        Some(TypeKind::Dynamic { .. }) => false,
        _ => false,
    }
}

fn resolve_native_rc_drop_glue_inner(
    table: &TypeTable,
    plans: &WholeProgramPlans<'_>,
    ty: TypeId,
) -> NativeRcDropGlue {
    if !table.get(ty).is_some_and(|desc| desc.layout.needs_drop()) {
        return NativeRcDropGlue::Noop;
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
    if !crate::analysis::heap::ty_effectively_needs_drop_for_heap(table, ty, effective_heap, &empty)
    {
        return NativeRcDropGlue::Noop;
    }
    if plans.repr.rc_cell_ops.is_some() {
        let rcfree = committed_rcfree_types_from_plans(table, plans);
        if !rcfree.is_empty()
            && !crate::analysis::heap::ty_effectively_needs_drop_for_heap(
                table,
                ty,
                effective_heap,
                &rcfree,
            )
        {
            return NativeRcDropGlue::Noop;
        }
    }
    let peeled = table.peeled(ty);
    let glue = plans.drop_glue.get(&ty).or_else(|| {
        (peeled != ty && is_drop_preserving_transparent(table, ty, peeled))
            .then(|| plans.drop_glue.get(&peeled))
            .flatten()
    });
    match glue {
        Some(name) if is_known_noop_drop_glue_from_plans(plans, name) => NativeRcDropGlue::Noop,
        Some(name) => NativeRcDropGlue::Call(name.clone()),
        None => NativeRcDropGlue::Unavailable,
    }
}

fn cell_release_stmts(cell: &Expr, tombstone_unsized: bool) -> Vec<Stmt> {
    if tombstone_unsized {
        vec![
            jsast::if_(
                jsast::binary(
                    BinOp::Gt,
                    native_rc_cell_dec_weak(cell.clone()),
                    jsast::num(0),
                ),
                vec![jsast::expr_stmt(shim_call(
                    ShimHelper::RcTombstone,
                    vec![cell.clone()],
                ))],
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::member(cell.clone(), RC_VAL),
                jsast::undefined(),
            ),
        ]
    } else {
        vec![
            jsast::assign_stmt(
                jsast::AssignTarget::member(cell.clone(), RC_VAL),
                jsast::undefined(),
            ),
            jsast::expr_stmt(native_rc_cell_dec_weak(cell.clone())),
        ]
    }
}

/// `if ((c.$wc -= 1) > 0) { c.gc0 = undefined; c.gc1 = undefined; ... }` (or simply `c.$wc -= 1;`
/// when all payload fields are non-GC primitives).
///
/// When `$wc` hits `0`, no `Weak` handles survive and `c` is GC'd immediately without clearing
/// fields. When `$wc > 0`, clearing only GC-holding payload fields to `undefined` prevents GC
/// leaks while skipping primitive fields (saving code size, GC writes, and avoiding V8
/// double-field hidden-class deprecation).
fn intrusive_cell_release_stmts(cell: &Expr, gc_field_keys: &[String]) -> Vec<Stmt> {
    if gc_field_keys.is_empty() {
        return vec![jsast::expr_stmt(native_rc_cell_dec_weak(cell.clone()))];
    }
    let clear_stmts: Vec<Stmt> = gc_field_keys
        .iter()
        .map(|k| jsast::assign_prop_stmt(cell.clone(), k.clone(), jsast::undefined()))
        .collect();
    vec![jsast::if_(
        jsast::binary(
            BinOp::Gt,
            native_rc_cell_dec_weak(cell.clone()),
            jsast::num(0),
        ),
        clear_stmts,
    )]
}

fn release_stmts_for(
    cell: &Expr,
    intrusive_gc_keys: Option<&[String]>,
    count_observed: bool,
    tombstone_unsized: bool,
) -> Vec<Stmt> {
    if !count_observed {
        return Vec::new();
    }
    match intrusive_gc_keys {
        Some(gc_keys) => intrusive_cell_release_stmts(cell, gc_keys),
        None => cell_release_stmts(cell, tombstone_unsized),
    }
}

fn dyn_cell_release_stmts(carrier: &Expr, cell: &Expr, count_observed: bool) -> Vec<Stmt> {
    if !count_observed {
        return Vec::new();
    }
    vec![
        jsast::if_(
            jsast::binary(
                BinOp::Gt,
                native_rc_cell_dec_weak(cell.clone()),
                jsast::num(0),
            ),
            vec![jsast::if_(
                jsast::not(jsast::member(
                    jsast::member(carrier.clone(), ptr::META),
                    VTABLE_DIRECT_FLAG,
                )),
                vec![jsast::expr_stmt(shim_call(
                    ShimHelper::RcTombstone,
                    vec![cell.clone()],
                ))],
            )],
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::member(cell.clone(), RC_VAL),
            jsast::undefined(),
        ),
    ]
}

fn wrap_drop_stmts_with_release(
    release: Vec<Stmt>,
    drop_stmts: Vec<Stmt>,
    track_panic_unwind: bool,
    alloc_temp: &mut impl FnMut() -> String,
) -> Vec<Stmt> {
    if drop_stmts.is_empty() {
        return release;
    }
    if release.is_empty() {
        return drop_stmts;
    }
    let mut body = Vec::new();
    if track_panic_unwind {
        let err_name = alloc_temp();
        let err_id = jsast::id(err_name.clone());
        let mut handler = release.clone();
        handler.push(jsast::throw(err_id));
        body.push(Stmt::TryCatch {
            body: drop_stmts,
            binding: err_name,
            handler,
        });
        body.extend(release);
    } else {
        body.extend(drop_stmts);
        body.extend(release);
    }
    body
}

fn wrap_drop_with_release(
    cell: &Expr,
    intrusive_gc_keys: Option<&[String]>,
    count_observed: bool,
    tombstone_unsized: bool,
    drop_stmts: Vec<Stmt>,
    track_panic_unwind: bool,
    alloc_temp: &mut impl FnMut() -> String,
) -> Vec<Stmt> {
    let release = release_stmts_for(cell, intrusive_gc_keys, count_observed, tombstone_unsized);
    wrap_drop_stmts_with_release(release, drop_stmts, track_panic_unwind, alloc_temp)
}

fn strip_zst_intrusive_expr(table: &TypeTable, interns: &Interns, ty: TypeId, expr: Expr) -> Expr {
    match expr {
        Expr::Object(_) => value::strip_zst_struct_fields(table, interns, ty, expr),
        Expr::Cond(c, t, e) => Expr::Cond(
            c,
            Box::new(strip_zst_intrusive_expr(table, interns, ty, *t)),
            Box::new(strip_zst_intrusive_expr(table, interns, ty, *e)),
        ),
        Expr::Seq(mut xs) => {
            if let Some(last) = xs.last_mut() {
                if matches!(last, Expr::Object(_) | Expr::Cond(..) | Expr::Seq(_)) {
                    let taken = std::mem::replace(last, Expr::Undefined);
                    *last = strip_zst_intrusive_expr(table, interns, ty, taken);
                }
            }
            Expr::Seq(xs)
        }
        other => other,
    }
}

fn can_prepend_intrusive_native_rc(expr: &Expr, field_keys: &[String]) -> bool {
    match expr {
        Expr::Object(entries) => {
            entries.len() == field_keys.len()
                && entries
                    .iter()
                    .zip(field_keys)
                    .all(|((k, _), expected)| k.as_str() == expected.as_str())
        }
        Expr::Cond(_, t, e) => {
            can_prepend_intrusive_native_rc(t, field_keys)
                && can_prepend_intrusive_native_rc(e, field_keys)
        }
        Expr::Seq(xs) => xs
            .last()
            .is_some_and(|last| can_prepend_intrusive_native_rc(last, field_keys)),
        _ => false,
    }
}

fn prepend_intrusive_native_rc_to_expr(expr: &mut Expr) {
    match expr {
        Expr::Object(entries) => {
            entries.insert(0, (jsast::PropKey::from_raw(RC_WEAK), jsast::num(1)));
            entries.insert(0, (jsast::PropKey::from_raw(RC_STRONG), jsast::num(1)));
        }
        Expr::Cond(_, t, e) => {
            prepend_intrusive_native_rc_to_expr(t);
            prepend_intrusive_native_rc_to_expr(e);
        }
        Expr::Seq(xs) => {
            if let Some(last) = xs.last_mut() {
                prepend_intrusive_native_rc_to_expr(last);
            }
        }
        _ => unreachable!("guarded by can_prepend_intrusive_native_rc"),
    }
}

/// Returns `true` when `ty` is an `Rc<dyn Trait>` / `Arc<dyn Trait>` (or `dyn Trait` pointee)
/// whose monomorphized trait object (or principal) is proven drop-free by closed-world CHA.
fn dyn_pointee_is_noop_drop(
    table: &TypeTable,
    heap: &crate::analysis::heap::HeapPlan,
    rc_or_pointee_ty: TypeId,
) -> bool {
    let pointee = heap
        .native_rc_or_weak_pointee(table, rc_or_pointee_ty)
        .unwrap_or(rc_or_pointee_ty);
    let peeled = table.peeled(pointee);
    matches!(
        value::kind(table, peeled),
        Some(TypeKind::Dynamic {
            principal: Some(_),
            ..
        })
    ) && heap.is_noop_drop_dyn_ty(table, peeled)
}

/// Policy options for [`build_native_rc_drop_stmts_with_options`] and shared `Drop`/`DecStrong`
/// emission across `OpKind::NativeRc` and legacy `OpKind::Call`.
#[derive(Clone, Copy, Debug)]
pub(in super::super) struct NativeRcDropOptions {
    pub is_intrusive: bool,
    pub count_observed: bool,
    pub drop_is_noop: bool,
}

/// Query kind for shared `StrongCount` / `WeakCount` / `IsUnique` emission.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in super::super) enum RcCountQuery {
    StrongCount,
    WeakCount,
    IsUnique,
}

/// Emits the complete `NativeRc` strong-count decrement and conditional payload drop statements
/// for an already-bound `carrier` (`r`) and `cell` (`c`), returning `None` only when the pointee
/// needs dropping and its drop glue is unavailable in `plans.drop_glue`.
pub(in super::super) fn build_native_rc_drop_stmts(
    table: &TypeTable,
    plans: &WholeProgramPlans<'_>,
    pointee: NativeRcPointee,
    carrier: &Expr,
    cell: &Expr,
    alloc_temp: &mut impl FnMut() -> String,
) -> Option<Vec<Stmt>> {
    let is_intrusive = matches!(
        &pointee,
        NativeRcPointee::Sized {
            ty,
            field_keys: Some(_),
            ..
        } if is_intrusive_native_rc_pointee_in_plans(table, plans, *ty)
    );
    build_native_rc_drop_stmts_with_options(
        table,
        plans,
        pointee,
        NativeRcDropOptions {
            is_intrusive,
            count_observed: true,
            drop_is_noop: false,
        },
        (carrier, cell),
        alloc_temp,
    )
}

fn build_native_rc_drop_stmts_with_options(
    table: &TypeTable,
    plans: &WholeProgramPlans<'_>,
    pointee: NativeRcPointee,
    opts: NativeRcDropOptions,
    handles: (&Expr, &Expr),
    alloc_temp: &mut impl FnMut() -> String,
) -> Option<Vec<Stmt>> {
    let (carrier, cell) = handles;
    let count_observed = opts.count_observed;
    let track_unwind = plans.track_panic_unwind;
    let mut zero_branch = match pointee {
        NativeRcPointee::Str => release_stmts_for(cell, None, count_observed, true),
        NativeRcPointee::Sized {
            ty,
            zst,
            indirect,
            field_keys,
            gc_field_keys,
            ..
        } => {
            let is_intrusive = opts.is_intrusive && field_keys.is_some();
            let intrusive_gc_keys = is_intrusive.then_some(gc_field_keys.as_slice());
            let tombstone_unsized = !is_intrusive
                && (indirect
                    || (zst
                        && matches!(
                            value::kind(table, table.peeled(ty)),
                            Some(TypeKind::Array { .. })
                        )));
            let glue_action = if opts.drop_is_noop {
                NativeRcDropGlue::Noop
            } else {
                resolve_native_rc_drop_glue_inner(table, plans, ty)
            };
            match glue_action {
                NativeRcDropGlue::Noop => {
                    release_stmts_for(cell, intrusive_gc_keys, count_observed, tombstone_unsized)
                }
                NativeRcDropGlue::Unavailable => return None,
                NativeRcDropGlue::Call(glue) => {
                    let arg = if is_intrusive {
                        cell.clone()
                    } else if indirect {
                        jsast::member(cell.clone(), RC_VAL)
                    } else {
                        ptr::slot(cell.clone(), jsast::string(RC_VAL))
                    };
                    let drop_stmt = jsast::expr_stmt(jsast::call(jsast::id(glue), vec![arg]));
                    wrap_drop_with_release(
                        cell,
                        intrusive_gc_keys,
                        count_observed,
                        tombstone_unsized,
                        vec![drop_stmt],
                        track_unwind,
                        alloc_temp,
                    )
                }
            }
        }
        NativeRcPointee::Slice {
            elem_ty,
            elem_zst,
            elem_indirect,
            ..
        } => {
            let glue_action = if opts.drop_is_noop {
                NativeRcDropGlue::Noop
            } else {
                resolve_native_rc_drop_glue_inner(table, plans, elem_ty)
            };
            match glue_action {
                NativeRcDropGlue::Noop => release_stmts_for(cell, None, count_observed, true),
                NativeRcDropGlue::Unavailable => return None,
                NativeRcDropGlue::Call(elem_glue) => build_native_rc_slice_drop_zero_branch(
                    carrier,
                    cell,
                    SliceDropSpec {
                        elem_glue: &elem_glue,
                        elem_layout: if elem_zst {
                            SliceElemLayout::Zst
                        } else if elem_indirect {
                            SliceElemLayout::Indirect
                        } else {
                            SliceElemLayout::Direct
                        },
                        track_unwind,
                        count_observed,
                    },
                    alloc_temp,
                ),
            }
        }
        NativeRcPointee::Dyn if opts.drop_is_noop => {
            dyn_cell_release_stmts(carrier, cell, count_observed)
        }
        NativeRcPointee::Dyn => {
            let m_name = alloc_temp();
            let m_id = jsast::id(m_name.clone());
            let d_name = alloc_temp();
            let d_id = jsast::id(d_name.clone());
            let receiver = jsast::cond(
                jsast::member(m_id.clone(), VTABLE_DIRECT_FLAG),
                ptr::slot(cell.clone(), jsast::string(RC_VAL)),
                jsast::member(cell.clone(), RC_VAL),
            );
            let call_drop = vec![
                jsast::const_(m_name, jsast::member(carrier.clone(), ptr::META)),
                jsast::const_(
                    d_name,
                    jsast::index(m_id, jsast::num(super::VTABLE_DROP_SLOT)),
                ),
                jsast::if_(
                    jsast::binary(BinOp::StrictNe, d_id.clone(), jsast::null()),
                    vec![jsast::expr_stmt(jsast::call(d_id, vec![receiver]))],
                ),
            ];
            let release = dyn_cell_release_stmts(carrier, cell, count_observed);
            wrap_drop_stmts_with_release(release, call_drop, track_unwind, alloc_temp)
        }
    };
    let mut out = Vec::new();
    if dynamic_witness::enabled() {
        out.push(rc_shadow_live_cell(
            cell,
            "rc_drop pre-decrement count invariant violated",
        ));
    }
    if dynamic_witness::enabled() && count_observed {
        zero_branch.push(rc_shadow_released_cell(
            cell,
            "rc_drop post-release count invariant violated",
        ));
    }
    if zero_branch.is_empty() {
        out.push(jsast::expr_stmt(native_rc_cell_dec_strong(cell.clone())));
        return Some(out);
    }
    out.push(jsast::if_(
        jsast::binary(
            BinOp::StrictEq,
            native_rc_cell_dec_strong(cell.clone()),
            jsast::num(0),
        ),
        zero_branch,
    ));
    Some(out)
}

#[derive(Clone, Copy)]
enum SliceElemLayout {
    Zst,
    Direct,
    Indirect,
}

struct SliceDropSpec<'a> {
    elem_glue: &'a str,
    elem_layout: SliceElemLayout,
    track_unwind: bool,
    count_observed: bool,
}

fn build_native_rc_slice_drop_zero_branch(
    carrier: &Expr,
    cell: &Expr,
    spec: SliceDropSpec<'_>,
    alloc_temp: &mut impl FnMut() -> String,
) -> Vec<Stmt> {
    let SliceDropSpec {
        elem_glue,
        elem_layout,
        track_unwind,
        count_observed,
    } = spec;
    let mut body = Vec::new();
    let len_name = alloc_temp();
    let len_id = jsast::id(len_name.clone());
    body.push(jsast::const_(
        len_name,
        jsast::member(carrier.clone(), ptr::META),
    ));
    let buf_id = match elem_layout {
        SliceElemLayout::Zst => None,
        SliceElemLayout::Direct | SliceElemLayout::Indirect => {
            let buf_name = alloc_temp();
            let id = jsast::id(buf_name.clone());
            body.push(jsast::const_(buf_name, jsast::member(cell.clone(), RC_VAL)));
            Some(id)
        }
    };
    let i_name = alloc_temp();
    let i_id = jsast::id(i_name.clone());
    body.push(jsast::let_(i_name.clone(), jsast::num(0)));
    let make_drop_call = |idx: Expr| -> Stmt {
        let arg = match (elem_layout, &buf_id) {
            (SliceElemLayout::Zst, _) | (_, None) => jsast::undefined(),
            (SliceElemLayout::Indirect, Some(b)) => jsast::index(b.clone(), idx),
            (SliceElemLayout::Direct, Some(b)) => ptr::slot(b.clone(), idx),
        };
        jsast::expr_stmt(jsast::call(jsast::id(elem_glue), vec![arg]))
    };
    if !track_unwind {
        body.push(jsast::while_(
            jsast::binary(BinOp::Lt, i_id.clone(), len_id),
            vec![
                make_drop_call(i_id),
                jsast::expr_stmt(jsast::compound_assign(
                    CompoundOp::Add,
                    jsast::AssignTarget::ident(i_name),
                    jsast::num(1),
                )),
            ],
        ));
        body.extend(release_stmts_for(cell, None, count_observed, true));
    } else {
        let err_name = alloc_temp();
        let err_id = jsast::id(err_name.clone());
        let pan_name = alloc_temp();
        let pan_id = jsast::id(pan_name.clone());
        body.push(jsast::let_(err_name.clone(), jsast::undefined()));
        body.push(jsast::let_(pan_name.clone(), Expr::Bool(false)));
        let k_name = alloc_temp();
        let k_id = jsast::id(k_name.clone());
        let catch_name = alloc_temp();
        let catch_id = jsast::id(catch_name.clone());
        body.push(jsast::while_(
            jsast::binary(BinOp::Lt, i_id.clone(), len_id),
            vec![
                jsast::const_(k_name, i_id),
                jsast::expr_stmt(jsast::compound_assign(
                    CompoundOp::Add,
                    jsast::AssignTarget::ident(i_name),
                    jsast::num(1),
                )),
                Stmt::TryCatch {
                    body: vec![make_drop_call(k_id)],
                    binding: catch_name,
                    handler: vec![
                        jsast::if_(
                            call_rt(ShimHelper::IsAbort, vec![catch_id.clone()]),
                            vec![jsast::throw(catch_id.clone())],
                        ),
                        jsast::if_(
                            pan_id.clone(),
                            vec![jsast::expr_stmt(call_rt(
                                ShimHelper::JsAbort,
                                vec![jsast::string("panic in a destructor during cleanup")],
                            ))],
                        ),
                        jsast::expr_stmt(call_rt(ShimHelper::UnwindEnter, vec![catch_id.clone()])),
                        jsast::assign_stmt(jsast::AssignTarget::ident(err_name), catch_id),
                        jsast::assign_stmt(jsast::AssignTarget::ident(pan_name), Expr::Bool(true)),
                    ],
                },
            ],
        ));
        body.extend(release_stmts_for(cell, None, count_observed, true));
        body.push(jsast::if_(
            pan_id,
            vec![
                jsast::expr_stmt(call_rt(ShimHelper::UnwindExit, vec![err_id.clone()])),
                jsast::throw(err_id),
            ],
        ));
    }
    body
}

fn rc_cell_literal(strong: f64, weak: f64, val: Expr) -> Expr {
    jsast::object_of(vec![
        (RC_STRONG, jsast::num(strong)),
        (RC_WEAK, jsast::num(weak)),
        (RC_VAL, val),
    ])
}

fn rc_raw_map_expr() -> Expr {
    shim_call(ShimHelper::RcRawMap, Vec::new())
}

fn rc_dead_cell_expr() -> Expr {
    shim_call(ShimHelper::RcDeadCell, Vec::new())
}

fn rc_raw_sentinel_expr(cell: &Expr, init: Expr) -> Expr {
    jsast::binary(
        BinOp::Or,
        jsast::member(cell.clone(), RC_RAW_SENTINEL),
        jsast::assign(
            jsast::AssignTarget::member(cell.clone(), RC_RAW_SENTINEL),
            init,
        ),
    )
}

fn rc_tombstone_sentinel_expr(cell: &Expr, init: Expr) -> Expr {
    jsast::binary(
        BinOp::Or,
        jsast::member(cell.clone(), RC_TOMBSTONE),
        jsast::assign(
            jsast::AssignTarget::member(cell.clone(), RC_TOMBSTONE),
            init,
        ),
    )
}

fn rc_tombstone_val_or_sentinel_expr(cell: &Expr, val_id: Expr, init: Expr) -> Expr {
    jsast::cond(
        jsast::binary(BinOp::StrictNe, val_id.clone(), jsast::undefined()),
        val_id,
        rc_tombstone_sentinel_expr(cell, init),
    )
}

fn ensure_str_cell_u8_buf_stmts(cell: &Expr, is_host_utf16: bool) -> Stmt {
    let cur = jsast::member(cell.clone(), RC_VAL);
    let bstr_arg = if is_host_utf16 {
        shim_call(ShimHelper::BstrIn, vec![cur.clone()])
    } else {
        cur.clone()
    };
    let u8_buf = ptr::slot_buf(shim_call(ShimHelper::BstrBytesMut, vec![bstr_arg]));
    jsast::if_(
        jsast::binary(
            BinOp::StrictEq,
            jsast::unary(UnOp::TypeOf, cur),
            jsast::string("string"),
        ),
        vec![jsast::assign_stmt(
            jsast::AssignTarget::member(cell.clone(), RC_VAL),
            u8_buf,
        )],
    )
}

fn empty_slice_buf_expr(elem_ta: Option<TypedArrayKind>) -> Expr {
    match elem_ta {
        Some(ta) => jsast::new(jsast::id(ta.ctor_name()), vec![jsast::num(0)]),
        None => jsast::array(Vec::new()),
    }
}

impl JsCx<'_> {
    fn empty_zst_array_buf_expr(&self, ty: TypeId) -> Option<Expr> {
        let TypeKind::Array { element, .. } = value::kind(self.table, self.table.peeled(ty))?
        else {
            return None;
        };
        let elem_ty = *element;
        let elem_zst = self.table.is_zst(elem_ty);
        let elem_utf16_str =
            self.utf16_str_enabled() && crate::analysis::utf16_str::is_u16_ty(self.table, elem_ty);
        if elem_utf16_str {
            return Some(jsast::string(""));
        }
        let elem_ta = if elem_zst {
            None
        } else {
            TypedArrayKind::from_native_vec_elem(self.table, self.interns, elem_ty)
        };
        Some(empty_slice_buf_expr(elem_ta))
    }

    fn emit_non_intrusive_indirect_raw_ptr(
        &mut self,
        c_id: &Expr,
        needs_raw_map: bool,
        stmts: &mut Vec<Stmt>,
    ) -> Expr {
        // `*const T` for sized non-ZST indirect `T` has `PointerForm::Slot`: emit a cached
        // cell slot `{ $b: c, $o: "$v" }` on `c.$rp` (anchored permanently on `c` without `$f: 1`
        // so `addr` / `ptr_eq` stay invariant across `new_cyclic` -> live -> `Rc::drop` ->
        // `Weak::as_ptr`, matching `__rt.rc_bind(c)` / `__rt.box(c.$v)` by exact slot identity).
        let (b_k, k_id) = self.temp(rc_raw_sentinel_expr(
            c_id,
            ptr::slot(c_id.clone(), jsast::string(RC_VAL)),
        ));
        stmts.push(b_k);
        if needs_raw_map {
            let map_id = self.bind_rc_raw_map(stmts);
            stmts.push(jsast::expr_stmt(jsast::method_call(
                map_id.clone(),
                "set",
                vec![k_id.clone(), c_id.clone()],
            )));
            let (b_v, v_id) = self.temp(jsast::member(c_id.clone(), RC_VAL));
            stmts.push(b_v);
            stmts.push(jsast::if_(
                jsast::binary(
                    BinOp::And,
                    jsast::binary(BinOp::StrictNe, v_id.clone(), jsast::null()),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::unary(UnOp::TypeOf, v_id.clone()),
                        jsast::string("object"),
                    ),
                ),
                vec![jsast::expr_stmt(jsast::method_call(
                    map_id,
                    "set",
                    vec![v_id, c_id.clone()],
                ))],
            ));
        }
        k_id
    }

    pub(in super::super) fn wrap_native_rc_val(&self, ty: TypeId, carrier: Expr) -> Expr {
        if !self.table.is_indirect(ty) {
            carrier
        } else {
            let field = rc_ptr_field_name(self.table, self.interns, ty);
            jsast::object(vec![(field, carrier)])
        }
    }

    pub(in super::super) fn unwrap_native_rc_ref(
        &mut self,
        ty: TypeId,
        arg: Expr,
        prelude: &mut Vec<Stmt>,
    ) -> Expr {
        if !self.table.is_indirect(ty) {
            let r_ref = self.bind_ident_or_temp(arg, prelude);
            ptr::slot_element(r_ref)
        } else {
            let field = rc_ptr_field_name(self.table, self.interns, ty);
            jsast::member(arg, field)
        }
    }

    fn unwrap_native_rc_ref_bound(&self, ty: TypeId, bound_ref: &Expr) -> Expr {
        if !self.table.is_indirect(ty) {
            ptr::slot_element(bound_ref.clone())
        } else {
            let field = rc_ptr_field_name(self.table, self.interns, ty);
            jsast::member(bound_ref.clone(), field)
        }
    }

    fn write_native_rc_ref_bound(&self, ty: TypeId, bound_ref: &Expr, new_carrier: Expr) -> Stmt {
        if !self.table.is_indirect(ty) {
            jsast::assign_stmt(ptr::slot_element_target(bound_ref.clone()), new_carrier)
        } else {
            let field = rc_ptr_field_name(self.table, self.interns, ty);
            jsast::assign_prop_stmt(bound_ref.clone(), field, new_carrier)
        }
    }

    pub(in super::super) fn unwrap_native_rc_val(
        &mut self,
        ty: TypeId,
        arg: Expr,
        prelude: &mut Vec<Stmt>,
    ) -> (Expr, Expr) {
        if !self.table.is_indirect(ty) {
            let c = self.bind_ident_or_temp(arg, prelude);
            (c.clone(), c)
        } else {
            let whole = self.bind_ident_or_temp(arg, prelude);
            let field = rc_ptr_field_name(self.table, self.interns, ty);
            let (stmt, carrier) = self.temp(jsast::member(whole.clone(), field));
            prelude.push(stmt);
            (carrier, whole)
        }
    }

    fn resolve_legacy_tier(
        &self,
        handle_ty: Option<TypeId>,
        pointee: &NativeRcPointee,
    ) -> NativeRcTier {
        let count_observed =
            handle_ty.is_none_or(|ty| self.plans.heap.native_rc_is_count_observed(ty));
        let needs_raw_map = handle_ty.is_none_or(|ty| self.heap().native_rc_needs_raw_map(ty));
        let is_intrusive = matches!(
            pointee,
            NativeRcPointee::Sized {
                ty,
                field_keys: Some(_),
                ..
            } if is_intrusive_native_rc_pointee_in_plans(self.table, self.plans, *ty)
        );
        if is_intrusive {
            NativeRcTier::Intrusive {
                count_observed,
                needs_raw_map,
            }
        } else {
            NativeRcTier::Counted {
                count_observed,
                needs_raw_map,
            }
        }
    }

    fn classify_rc_ty(&self, rc_ty: TypeId) -> Option<NativeRcPointee> {
        if !self.heap().is_native_rc_ty(self.table, rc_ty)
            || is_rc_cell_committed(self.table, self.plans, rc_ty)
        {
            return None;
        }
        let pointee_ty = self.heap().native_rc_or_weak_pointee(self.table, rc_ty)?;
        classify_native_rc_pointee(
            self.table,
            self.interns,
            self.utf16_str_enabled(),
            pointee_ty,
        )
    }

    fn classify_weak_ty(&self, weak_ty: TypeId) -> Option<NativeRcPointee> {
        if !self.heap().is_native_weak_ty(self.table, weak_ty) {
            return None;
        }
        let pointee_ty = self.heap().native_rc_or_weak_pointee(self.table, weak_ty)?;
        classify_native_rc_pointee(
            self.table,
            self.interns,
            self.utf16_str_enabled(),
            pointee_ty,
        )
    }

    fn build_native_rc_enum_variant(
        &self,
        enum_ty: TypeId,
        variant_name_target: &str,
        payload: Option<Expr>,
    ) -> Option<Expr> {
        let table = self.table;
        let interns = self.interns;
        let peeled = table.peeled(enum_ty);
        let variants = table.variants(peeled);
        let idx = variants
            .iter()
            .position(|v| value::variant_name(interns, v) == variant_name_target)?;
        let mut entries = Vec::new();
        if let Some(val) = payload {
            if let Some(field) = variants[idx].fields.first() {
                if !matches!(field.key, FieldKey::Transparent) {
                    let key = value::field_key_name(interns, field.key)?;
                    entries.push((key, val));
                }
            }
        }
        let expr = value::enum_value(table, interns, enum_ty, idx as u32, entries)?;
        Some(if self.opts.is_optimized() {
            value::pad_uniform_int_tag_expr(table, interns, peeled, expr)
        } else {
            expr
        })
    }

    fn bind_rc_raw_map(&mut self, prelude: &mut Vec<Stmt>) -> Expr {
        let (stmt, map_id) = self.temp(rc_raw_map_expr());
        prelude.push(stmt);
        map_id
    }

    pub(in super::super) fn materialize_slice_arg(&mut self, arg: ValueId) -> Res<Expr> {
        if let Some((bv, mat)) = self
            .bstr_enabled()
            .then(|| self.byte_view(arg).zip(self.lazy_byte_view_mat(arg)))
            .flatten()
        {
            self.byte_view_materialize_expr(arg, bv, mat)
        } else {
            self.expr_of(arg)
        }
    }

    pub(in super::super) fn build_slice_copy_to_fresh_buf(
        &mut self,
        src_ref: Expr,
        elem_ta: Option<TypedArrayKind>,
        clone_elem_ty: Option<TypeId>,
    ) -> (Vec<Stmt>, Expr, Expr) {
        let (b_l, l_id) = self.temp(ptr::slot_len(src_ref.clone()));
        let dst_name = self.alloc_temp();
        let dst_id = jsast::id(dst_name.clone());
        let sb_name = self.alloc_temp();
        let sb_id = jsast::id(sb_name.clone());
        let so_name = self.alloc_temp();
        let so_id = jsast::id(so_name.clone());
        let (b_i, i_name) = self.temp_var(jsast::num(0));
        let i_id = jsast::id(i_name.clone());

        if let Some(elem_ty) = clone_elem_ty {
            let (b_e, e_id) = self.temp(jsast::index(
                sb_id,
                jsast::binary(BinOp::Add, so_id, i_id.clone()),
            ));
            let cloned = self.clone_value(elem_ty, e_id);
            let stmts = vec![
                b_l,
                jsast::assign_stmt(
                    jsast::AssignTarget::ident(dst_name),
                    jsast::array(Vec::new()),
                ),
                jsast::if_(
                    jsast::binary(BinOp::Gt, l_id.clone(), jsast::num(0)),
                    vec![
                        jsast::assign_stmt(
                            jsast::AssignTarget::ident(sb_name),
                            ptr::slot_buf(src_ref.clone()),
                        ),
                        jsast::assign_stmt(
                            jsast::AssignTarget::ident(so_name),
                            ptr::slot_off(src_ref),
                        ),
                        b_i,
                        jsast::while_(
                            jsast::binary(BinOp::Lt, i_id, l_id.clone()),
                            vec![
                                b_e,
                                jsast::expr_stmt(jsast::method_call(
                                    dst_id.clone(),
                                    "push",
                                    vec![cloned],
                                )),
                                jsast::expr_stmt(jsast::compound_assign(
                                    CompoundOp::Add,
                                    jsast::AssignTarget::ident(i_name),
                                    jsast::num(1),
                                )),
                            ],
                        ),
                    ],
                ),
            ];
            return (stmts, dst_id, l_id);
        }

        let (empty_expr, fast_cond, fast_copy, fallback_stmts) = match elem_ta {
            Some(ta) => {
                let ctor = jsast::id(ta.ctor_name());
                let fallback = vec![
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident(dst_name.clone()),
                        jsast::new(ctor.clone(), vec![l_id.clone()]),
                    ),
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident(sb_name),
                        ptr::slot_buf(src_ref.clone()),
                    ),
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident(so_name),
                        ptr::slot_off(src_ref.clone()),
                    ),
                    b_i,
                    jsast::while_(
                        jsast::binary(BinOp::Lt, i_id.clone(), l_id.clone()),
                        vec![
                            jsast::assign_stmt(
                                jsast::AssignTarget::index(dst_id.clone(), i_id.clone()),
                                jsast::index(sb_id, jsast::binary(BinOp::Add, so_id, i_id)),
                            ),
                            jsast::expr_stmt(jsast::compound_assign(
                                CompoundOp::Add,
                                jsast::AssignTarget::ident(i_name),
                                jsast::num(1),
                            )),
                        ],
                    ),
                ];
                (
                    jsast::new(ctor.clone(), vec![jsast::num(0)]),
                    jsast::binary(BinOp::Instanceof, ptr::slot_buf(src_ref.clone()), ctor),
                    jsast::method_call(
                        ptr::slot_buf(src_ref.clone()),
                        "slice",
                        vec![
                            ptr::slot_off(src_ref.clone()),
                            jsast::binary(BinOp::Add, ptr::slot_off(src_ref), l_id.clone()),
                        ],
                    ),
                    fallback,
                )
            }
            None => {
                let fallback = vec![
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident(dst_name.clone()),
                        jsast::array(Vec::new()),
                    ),
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident(sb_name),
                        ptr::slot_buf(src_ref.clone()),
                    ),
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident(so_name),
                        ptr::slot_off(src_ref.clone()),
                    ),
                    b_i,
                    jsast::while_(
                        jsast::binary(BinOp::Lt, i_id.clone(), l_id.clone()),
                        vec![
                            jsast::expr_stmt(jsast::method_call(
                                dst_id.clone(),
                                "push",
                                vec![jsast::index(sb_id, jsast::binary(BinOp::Add, so_id, i_id))],
                            )),
                            jsast::expr_stmt(jsast::compound_assign(
                                CompoundOp::Add,
                                jsast::AssignTarget::ident(i_name),
                                jsast::num(1),
                            )),
                        ],
                    ),
                ];
                (
                    jsast::array(Vec::new()),
                    jsast::method_call(
                        jsast::id("Array"),
                        "isArray",
                        vec![ptr::slot_buf(src_ref.clone())],
                    ),
                    jsast::method_call(
                        ptr::slot_buf(src_ref.clone()),
                        "slice",
                        vec![
                            ptr::slot_off(src_ref.clone()),
                            jsast::binary(BinOp::Add, ptr::slot_off(src_ref), l_id.clone()),
                        ],
                    ),
                    fallback,
                )
            }
        };

        let stmts = vec![
            b_l,
            jsast::if_else(
                jsast::binary(BinOp::StrictEq, l_id.clone(), jsast::num(0)),
                vec![jsast::assign_stmt(
                    jsast::AssignTarget::ident(dst_name.clone()),
                    empty_expr,
                )],
                vec![jsast::if_else(
                    fast_cond,
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident(dst_name),
                        fast_copy,
                    )],
                    fallback_stmts,
                )],
            ),
        ];
        (stmts, dst_id, l_id)
    }

    /// Entry point for all 32 `StandardOperation::NativeRc*` & `NativeWeak*` hooks.
    pub(super) fn try_lower_native_rc_call(
        &mut self,
        op: &Op,
        operation: StandardOperation,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        if !self.heap().native_rc_enabled() {
            return Ok(None);
        }
        match operation {
            StandardOperation::NativeRcNew => self.lower_native_rc_new(op, args),
            StandardOperation::NativeRcClone => self.lower_native_rc_clone(args),
            StandardOperation::NativeRcDeref => self.lower_native_rc_deref_or_get_mut(args, false),
            StandardOperation::NativeRcGetMutUnchecked => {
                self.lower_native_rc_deref_or_get_mut(args, true)
            }
            StandardOperation::NativeRcDrop => self.lower_native_rc_drop(args),
            StandardOperation::NativeRcStrongCount
            | StandardOperation::NativeRcWeakCount
            | StandardOperation::NativeRcIsUnique => {
                self.lower_native_rc_counts_and_unique(operation, args)
            }
            StandardOperation::NativeRcDowngrade => self.lower_native_rc_downgrade(op, args),
            StandardOperation::NativeRcDetachWeak => self.lower_native_rc_detach_weak(args),
            StandardOperation::NativeRcTryTake => self.lower_native_rc_try_take(op, args),
            StandardOperation::NativeRcFromVec => self.lower_native_rc_from_vec(op, args),
            StandardOperation::NativeRcFromSliceCopy => {
                self.lower_native_rc_from_slice_copy(op, args)
            }
            StandardOperation::NativeRcFromStr => self.lower_native_rc_from_str(op, args),
            StandardOperation::NativeRcFromString => self.lower_native_rc_from_string(op, args),
            StandardOperation::NativeRcAsPtr => {
                self.lower_native_rc_as_ptr_or_into_raw(args, false)
            }
            StandardOperation::NativeRcIntoRaw => {
                self.lower_native_rc_as_ptr_or_into_raw(args, true)
            }
            StandardOperation::NativeRcFromRaw => self.lower_native_rc_from_raw(op, args),
            StandardOperation::NativeRcIncStrong => {
                self.lower_native_rc_raw_count(args, /* inc */ true)
            }
            StandardOperation::NativeRcDecStrong => {
                self.lower_native_rc_raw_count(args, /* inc */ false)
            }
            StandardOperation::NativeRcNewCyclicAlloc => {
                self.lower_native_rc_new_cyclic_alloc(op, args)
            }
            StandardOperation::NativeRcNewCyclicInit => {
                self.lower_native_rc_new_cyclic_init(op, args)
            }
            StandardOperation::NativeRcDowncastUnchecked => {
                self.lower_native_rc_downcast_unchecked(op, args)
            }
            StandardOperation::NativeWeakNew => self.lower_native_weak_new(op, args),
            StandardOperation::NativeWeakClone => self.lower_native_weak_clone(args),
            StandardOperation::NativeWeakDrop => self.lower_native_weak_drop(args),
            StandardOperation::NativeWeakUpgrade => self.lower_native_weak_upgrade(op, args),
            StandardOperation::NativeWeakStrongCount | StandardOperation::NativeWeakWeakCount => {
                self.lower_native_weak_counts(operation, args)
            }
            StandardOperation::NativeWeakPtrEq => self.lower_native_weak_ptr_eq(args),
            StandardOperation::NativeWeakAsPtr => {
                self.lower_native_weak_as_ptr_or_into_raw(args, false)
            }
            StandardOperation::NativeWeakIntoRaw => {
                self.lower_native_weak_as_ptr_or_into_raw(args, true)
            }
            StandardOperation::NativeWeakFromRaw => self.lower_native_weak_from_raw(op, args),
            _ => Ok(None),
        }
    }

    fn lower_native_rc_new(&mut self, op: &Op, args: &[ValueId]) -> Res<Option<Lowered>> {
        let [val_v] = args else {
            return Ok(None);
        };
        let Some(res_v) = op.result else {
            return Ok(None);
        };
        let rc_ty = self.ty_of(res_v)?;
        let Some(pointee @ NativeRcPointee::Sized { ty, .. }) = self.classify_rc_ty(rc_ty) else {
            return Ok(None);
        };
        let is_intrusive = is_intrusive_native_rc_pointee_in_plans(self.table, self.plans, ty);
        Ok(Some(self.emit_native_rc_new(
            rc_ty,
            pointee,
            is_intrusive,
            *val_v,
        )?))
    }

    pub(in super::super) fn emit_native_rc_new(
        &mut self,
        rc_ty: TypeId,
        pointee: NativeRcPointee,
        is_intrusive: bool,
        val_v: ValueId,
    ) -> Res<Lowered> {
        let NativeRcPointee::Sized {
            ty,
            zst,
            indirect,
            field_keys,
            ..
        } = pointee
        else {
            return Err(decline(
                OpClass::Call,
                "NativeRc::New requires Sized pointee",
            ));
        };
        let mut prelude = Vec::new();
        let val_expr = self.expr_of(val_v)?;
        if is_intrusive {
            let Some(keys) = field_keys.as_deref() else {
                return Err(decline(
                    OpClass::Call,
                    "intrusive NativeRc::New requires struct field keys",
                ));
            };
            let mut candidate = strip_zst_intrusive_expr(self.table, self.interns, ty, val_expr);
            let cell = if can_prepend_intrusive_native_rc(&candidate, keys) {
                prepend_intrusive_native_rc_to_expr(&mut candidate);
                candidate
            } else {
                let v_id = self.bind_ident_or_temp(candidate, &mut prelude);
                let mut props = Vec::with_capacity(keys.len() + 2);
                props.push((RC_STRONG.to_owned(), jsast::num(1)));
                props.push((RC_WEAK.to_owned(), jsast::num(1)));
                for k in keys {
                    props.push((k.clone(), jsast::member(v_id.clone(), k.clone())));
                }
                jsast::object(props)
            };
            return Ok(Lowered::Value(
                prelude,
                self.wrap_native_rc_val(rc_ty, cell),
            ));
        }
        let stored = if zst {
            if !jsast::is_droppable(&val_expr) {
                prelude.push(jsast::expr_stmt(val_expr));
            }
            self.empty_zst_array_buf_expr(ty)
                .unwrap_or_else(jsast::undefined)
        } else {
            val_expr
        };
        let cell = rc_cell_literal(1.0, 1.0, stored);
        let cell = if !zst && indirect && self.heap().ty_needs_box_tracking(self.table, ty) {
            shim_call(ShimHelper::RcBind, vec![cell])
        } else {
            cell
        };
        Ok(Lowered::Value(
            prelude,
            self.wrap_native_rc_val(rc_ty, cell),
        ))
    }

    fn lower_native_rc_clone(&mut self, args: &[ValueId]) -> Res<Option<Lowered>> {
        let [recv] = args else {
            return Ok(None);
        };
        let Some(rc_ty) = value::pointee_of(self.table, self.ty_of(*recv)?) else {
            return Ok(None);
        };
        let Some(pointee) = self.classify_rc_ty(rc_ty) else {
            return Ok(None);
        };
        Ok(Some(self.emit_native_rc_clone(rc_ty, &pointee, *recv)?))
    }

    pub(in super::super) fn emit_native_rc_clone(
        &mut self,
        rc_ty: TypeId,
        pointee: &NativeRcPointee,
        recv: ValueId,
    ) -> Res<Lowered> {
        let r_expr = self.expr_of(recv)?;
        let mut prelude = Vec::new();
        let carrier = self.unwrap_native_rc_ref(rc_ty, r_expr, &mut prelude);
        let (b_r, r_id) = self.temp(carrier);
        prelude.push(b_r);
        let cell = if pointee.is_fat() {
            if dynamic_witness::enabled() {
                let (b_c, c_id) = self.temp(jsast::member(r_id.clone(), ptr::PTR));
                prelude.push(b_c);
                c_id
            } else {
                jsast::member(r_id.clone(), ptr::PTR)
            }
        } else {
            r_id.clone()
        };
        if dynamic_witness::enabled() {
            prelude.push(rc_shadow_live_cell(
                &cell,
                "rc_clone pre-increment count invariant violated",
            ));
        }
        prelude.push(jsast::expr_stmt(native_rc_cell_inc_strong(cell)));
        Ok(Lowered::Value(
            prelude,
            self.wrap_native_rc_val(rc_ty, r_id),
        ))
    }

    fn lower_native_rc_deref_or_get_mut(
        &mut self,
        args: &[ValueId],
        is_mut: bool,
    ) -> Res<Option<Lowered>> {
        let [recv] = args else {
            return Ok(None);
        };
        let Some(rc_ty) = value::pointee_of(self.table, self.ty_of(*recv)?) else {
            return Ok(None);
        };
        let Some(pointee) = self.classify_rc_ty(rc_ty) else {
            return Ok(None);
        };
        let is_intrusive = matches!(
            &pointee,
            NativeRcPointee::Sized {
                ty,
                field_keys: Some(_),
                ..
            } if is_intrusive_native_rc_pointee_in_plans(self.table, self.plans, *ty)
        );
        self.emit_native_rc_deref_or_get_mut(rc_ty, pointee, is_intrusive, *recv, is_mut)
    }

    pub(in super::super) fn emit_native_rc_deref_or_get_mut(
        &mut self,
        rc_ty: TypeId,
        pointee: NativeRcPointee,
        is_intrusive: bool,
        recv: ValueId,
        is_mut: bool,
    ) -> Res<Option<Lowered>> {
        let r_expr = self.expr_of(recv)?;
        let mut prelude = Vec::new();
        let mut carrier = self.unwrap_native_rc_ref(rc_ty, r_expr, &mut prelude);
        if is_mut && dynamic_witness::enabled() {
            carrier = self.bind_ident_or_temp(carrier, &mut prelude);
            let fat_cell = if pointee.is_fat() {
                let (b_c, c_id) = self.temp(jsast::member(carrier.clone(), ptr::PTR));
                prelude.push(b_c);
                Some(c_id)
            } else {
                None
            };
            let cell = fat_cell.as_ref().unwrap_or(&carrier);
            let in_checked_get_mut = self
                .summary
                .key
                .item
                .and_then(|id| self.plans.items.get(&id))
                .is_some_and(|e| {
                    matches!(
                        e.standard,
                        Some(StandardOperation::RcGetMut | StandardOperation::RcMakeMut)
                    )
                });
            if in_checked_get_mut {
                prelude.push(rc_shadow_unique_cell(
                    cell,
                    "rc_get_mut uniqueness invariant violated",
                ));
            } else {
                prelude.push(rc_shadow_live_cell(
                    cell,
                    "rc_get_mut_unchecked live count invariant violated",
                ));
            }
        }
        let out = match pointee {
            NativeRcPointee::Sized { ty, zst: true, .. } => {
                if self.empty_zst_array_buf_expr(ty).is_some() {
                    jsast::member(carrier, RC_VAL)
                } else {
                    let c_id = self.bind_ident_or_temp(carrier, &mut prelude);
                    rc_tombstone_sentinel_expr(&c_id, jsast::object_of(Vec::new()))
                }
            }
            NativeRcPointee::Sized {
                indirect: true,
                field_keys,
                ..
            } => {
                if is_intrusive && field_keys.is_some() {
                    if is_mut {
                        // Analysis disqualifies intrusive NativeRc whenever get_mut/make_mut is
                        // reachable; fail closed defensively if invoked in synthetic tests.
                        return Ok(None);
                    }
                    carrier
                } else {
                    jsast::member(carrier, RC_VAL)
                }
            }
            NativeRcPointee::Sized {
                indirect: false, ..
            } => ptr::slot(carrier, jsast::string(RC_VAL)),
            NativeRcPointee::Slice {
                elem_utf16_str: true,
                ..
            } => {
                if is_mut {
                    return Err(decline(
                        OpClass::Call,
                        "NativeRcGetMutUnchecked on Utf16Str Rc<[u16]> is unsupported",
                    ));
                }
                jsast::member(jsast::member(carrier, ptr::PTR), RC_VAL)
            }
            NativeRcPointee::Slice {
                elem_utf16_str: false,
                ..
            } => {
                let r_id = self.bind_ident_or_temp(carrier, &mut prelude);
                ptr::fat_slice(
                    jsast::member(jsast::member(r_id.clone(), ptr::PTR), RC_VAL),
                    jsast::num(0),
                    jsast::member(r_id, ptr::META),
                )
            }
            NativeRcPointee::Str => {
                let r_id = self.bind_ident_or_temp(carrier, &mut prelude);
                if self.is_fat_str() {
                    ptr::fat_slice(
                        jsast::member(jsast::member(r_id.clone(), ptr::PTR), RC_VAL),
                        jsast::num(0),
                        jsast::member(r_id, ptr::META),
                    )
                } else if is_mut {
                    let (b_c, c_id) = self.temp(jsast::member(r_id.clone(), ptr::PTR));
                    prelude.push(b_c);
                    prelude.push(ensure_str_cell_u8_buf_stmts(&c_id, self.is_host_utf16()));
                    ptr::fat_slice(
                        jsast::member(c_id, RC_VAL),
                        jsast::num(0),
                        jsast::member(r_id, ptr::META),
                    )
                } else {
                    let (b_v, v_id) =
                        self.temp(jsast::member(jsast::member(r_id.clone(), ptr::PTR), RC_VAL));
                    prelude.push(b_v);
                    let from_buf = if self.is_host_utf16() {
                        shim_call(
                            ShimHelper::FstrOut,
                            vec![ptr::fat_slice(
                                v_id.clone(),
                                jsast::num(0),
                                jsast::member(r_id, ptr::META),
                            )],
                        )
                    } else {
                        shim_call(
                            ShimHelper::BstrOf,
                            vec![v_id.clone(), jsast::num(0), jsast::member(r_id, ptr::META)],
                        )
                    };
                    jsast::cond(
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::unary(UnOp::TypeOf, v_id.clone()),
                            jsast::string("string"),
                        ),
                        v_id,
                        from_buf,
                    )
                }
            }
            NativeRcPointee::Dyn => {
                let r_id = self.bind_ident_or_temp(carrier, &mut prelude);
                let (b_c, c_id) = self.temp(jsast::member(r_id.clone(), ptr::PTR));
                let (b_m, m_id) = self.temp(jsast::member(r_id, ptr::META));
                prelude.push(b_c);
                prelude.push(b_m);
                let data = jsast::cond(
                    jsast::member(m_id.clone(), VTABLE_DIRECT_FLAG),
                    ptr::slot(c_id.clone(), jsast::string(RC_VAL)),
                    jsast::member(c_id, RC_VAL),
                );
                ptr::fat_dyn(data, m_id)
            }
        };
        Ok(Some(Lowered::Value(prelude, out)))
    }

    fn is_incoming_param_ref(&self, mut v: ValueId) -> bool {
        let params = self.func.params();
        for _ in 0..8 {
            if params.contains(&v) {
                return true;
            }
            let Some(op) = self.def_of(v) else {
                return false;
            };
            match &op.kind {
                OpKind::Copy(inner)
                | OpKind::Move(inner)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: inner,
                    ..
                } if *inner != v => v = *inner,
                _ => return false,
            }
        }
        false
    }

    fn lower_native_rc_drop(&mut self, args: &[ValueId]) -> Res<Option<Lowered>> {
        let [recv] = args else {
            return Ok(None);
        };
        let Some(rc_ty) = value::pointee_of(self.table, self.ty_of(*recv)?) else {
            return Ok(None);
        };
        let Some(pointee) = self.classify_rc_ty(rc_ty) else {
            return Ok(None);
        };
        let is_intrusive = matches!(
            &pointee,
            NativeRcPointee::Sized {
                ty,
                field_keys: Some(_),
                ..
            } if is_intrusive_native_rc_pointee_in_plans(self.table, self.plans, *ty)
        );
        let opts = NativeRcDropOptions {
            is_intrusive,
            count_observed: self.plans.heap.native_rc_is_count_observed(rc_ty),
            drop_is_noop: false,
        };
        Ok(Some(self.emit_native_rc_drop(rc_ty, pointee, opts, *recv)?))
    }

    pub(in super::super) fn emit_native_rc_drop(
        &mut self,
        rc_ty: TypeId,
        pointee: NativeRcPointee,
        opts: NativeRcDropOptions,
        recv: ValueId,
    ) -> Res<Lowered> {
        let r_expr = self.expr_of(recv)?;
        let mut stmts = Vec::new();
        let large_intrusive_gc_clear = opts.count_observed
            && opts.is_intrusive
            && matches!(
                &pointee,
                NativeRcPointee::Sized {
                    field_keys: Some(_),
                    gc_field_keys,
                    ..
                } if gc_field_keys.len() > INTRUSIVE_INLINE_GC_CLEAR_LIMIT
            );
        let in_rc_drop_impl = self
            .summary
            .key
            .item
            .and_then(|id| self.plans.items.get(&id))
            .is_some_and(|e| {
                matches!(
                    e.standard,
                    Some(StandardOperation::RcDrop | StandardOperation::NativeRcDrop)
                )
            });
        if large_intrusive_gc_clear && !in_rc_drop_impl {
            if let Some((rc_glue, pass_by_value)) = self.resolve_canonical_rc_drop_glue(rc_ty) {
                let direct_rc = !self.table.is_indirect(rc_ty);
                let keep_caller_slot =
                    !direct_rc || (!pass_by_value && self.is_incoming_param_ref(recv));
                let (c_id, call_arg) = if keep_caller_slot {
                    let r_ref = self.bind_ident_or_temp(r_expr, &mut stmts);
                    let c_id = self.bind_ident_or_temp(
                        self.unwrap_native_rc_ref_bound(rc_ty, &r_ref),
                        &mut stmts,
                    );
                    (c_id, r_ref)
                } else {
                    // Never pass a local `&mut Rc<T>` slot (`{ $b: e, $o: 0 }`) into the cold
                    // `DropGlue(Rc<T>)` call: escaping `e` blocks `slot_deref` and
                    // `unbox_single_slot_cell_arrays`, forcing `e = [rc]` heap allocations on
                    // every function entry. Read the cell carrier once and materialize
                    // `{ $b: [c], $o: 0 }` strictly inside the cold `$rc === 1` branch.
                    let carrier = self.unwrap_native_rc_ref(rc_ty, r_expr, &mut stmts);
                    let c_id = self.bind_ident_or_temp(carrier, &mut stmts);
                    let arg = if pass_by_value {
                        c_id.clone()
                    } else {
                        ptr::slot(jsast::array(vec![c_id.clone()]), jsast::num(0))
                    };
                    (c_id, arg)
                };
                if dynamic_witness::enabled() {
                    stmts.push(rc_shadow_live_cell(
                        &c_id,
                        "rc_drop pre-decrement count invariant violated",
                    ));
                }
                stmts.push(jsast::if_else(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(c_id.clone(), RC_STRONG),
                        jsast::num(1),
                    ),
                    vec![jsast::expr_stmt(jsast::call(
                        jsast::id(rc_glue),
                        vec![call_arg],
                    ))],
                    vec![jsast::expr_stmt(native_rc_cell_dec_strong(c_id))],
                ));
                return Ok(Lowered::Done(stmts));
            }
        }
        let carrier = self.unwrap_native_rc_ref(rc_ty, r_expr, &mut stmts);
        let r_id = self.bind_ident_or_temp(carrier, &mut stmts);
        let c_id = if pointee.is_fat() {
            let (b_c, c_id) = self.temp(jsast::member(r_id.clone(), ptr::PTR));
            stmts.push(b_c);
            c_id
        } else {
            r_id.clone()
        };
        let table = self.table;
        let plans = self.plans;
        let dyn_noop = matches!(pointee, NativeRcPointee::Dyn)
            && dyn_pointee_is_noop_drop(table, plans.heap, rc_ty);
        let eff_opts = NativeRcDropOptions {
            drop_is_noop: opts.drop_is_noop || dyn_noop,
            ..opts
        };
        let Some(drop_stmts) = build_native_rc_drop_stmts_with_options(
            table,
            plans,
            pointee,
            eff_opts,
            (&r_id, &c_id),
            &mut || self.alloc_temp(),
        ) else {
            return Err(decline(
                OpClass::Call,
                "NativeRcDrop requires pointee drop glue in WholeProgramPlans::drop_glue",
            ));
        };
        stmts.extend(drop_stmts);
        Ok(Lowered::Done(stmts))
    }

    fn lower_native_rc_counts_and_unique(
        &mut self,
        operation: StandardOperation,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [recv] = args else {
            return Ok(None);
        };
        let Some(rc_ty) = value::pointee_of(self.table, self.ty_of(*recv)?) else {
            return Ok(None);
        };
        let Some(pointee) = self.classify_rc_ty(rc_ty) else {
            return Ok(None);
        };
        let query = match operation {
            StandardOperation::NativeRcStrongCount => RcCountQuery::StrongCount,
            StandardOperation::NativeRcWeakCount => RcCountQuery::WeakCount,
            StandardOperation::NativeRcIsUnique => RcCountQuery::IsUnique,
            _ => unreachable!("guarded by caller"),
        };
        Ok(Some(self.emit_native_rc_counts_and_unique(
            rc_ty, &pointee, query, *recv,
        )?))
    }

    pub(in super::super) fn emit_native_rc_counts_and_unique(
        &mut self,
        rc_ty: TypeId,
        pointee: &NativeRcPointee,
        query: RcCountQuery,
        recv: ValueId,
    ) -> Res<Lowered> {
        let r_expr = self.expr_of(recv)?;
        let mut prelude = Vec::new();
        let carrier = self.unwrap_native_rc_ref(rc_ty, r_expr, &mut prelude);
        let mut cell_expr = if pointee.is_fat() {
            jsast::member(carrier, ptr::PTR)
        } else {
            carrier
        };
        if dynamic_witness::enabled() {
            cell_expr = self.bind_ident_or_temp(cell_expr, &mut prelude);
            prelude.push(rc_shadow_valid_counts(
                &cell_expr,
                "rc_counts invalid refcount state",
            ));
        }
        let out = match query {
            RcCountQuery::StrongCount => jsast::u32_wrap(jsast::member(cell_expr, RC_STRONG)),
            RcCountQuery::WeakCount => {
                let c_id = self.bind_ident_or_temp(cell_expr, &mut prelude);
                let implicit = jsast::cond(
                    jsast::binary(
                        BinOp::Gt,
                        jsast::member(c_id.clone(), RC_STRONG),
                        jsast::num(0),
                    ),
                    jsast::num(1),
                    jsast::num(0),
                );
                jsast::u32_wrap(jsast::binary(
                    BinOp::Sub,
                    jsast::member(c_id, RC_WEAK),
                    implicit,
                ))
            }
            RcCountQuery::IsUnique => {
                let c_id = self.bind_ident_or_temp(cell_expr, &mut prelude);
                jsast::binary(
                    BinOp::And,
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(c_id.clone(), RC_STRONG),
                        jsast::num(1),
                    ),
                    jsast::binary(BinOp::StrictEq, jsast::member(c_id, RC_WEAK), jsast::num(1)),
                )
            }
        };
        Ok(Lowered::Value(prelude, out))
    }

    fn lower_native_rc_downgrade(&mut self, op: &Op, args: &[ValueId]) -> Res<Option<Lowered>> {
        let [recv] = args else {
            return Ok(None);
        };
        let Some(res_v) = op.result else {
            return Ok(None);
        };
        let Some(rc_ty) = value::pointee_of(self.table, self.ty_of(*recv)?) else {
            return Ok(None);
        };
        let weak_ty = self.ty_of(res_v)?;
        let Some(pointee) = self.classify_rc_ty(rc_ty) else {
            return Ok(None);
        };
        if !self.heap().is_native_weak_ty(self.table, weak_ty) {
            return Ok(None);
        }
        let ephemeral = find_ephemeral_ptr_eq_weak_ops_for_lowering(self.func, self.table)
            .elided_downgrade_vals
            .contains(&res_v);
        Ok(Some(self.emit_native_rc_downgrade(
            rc_ty, weak_ty, &pointee, *recv, ephemeral,
        )?))
    }

    pub(in super::super) fn emit_native_rc_downgrade(
        &mut self,
        rc_ty: TypeId,
        weak_ty: TypeId,
        pointee: &NativeRcPointee,
        recv: ValueId,
        ephemeral: bool,
    ) -> Res<Lowered> {
        let r_expr = self.expr_of(recv)?;
        let mut prelude = Vec::new();
        let carrier = self.unwrap_native_rc_ref(rc_ty, r_expr, &mut prelude);
        if ephemeral {
            return Ok(Lowered::Value(
                prelude,
                self.wrap_native_rc_val(weak_ty, carrier),
            ));
        }
        let (b_r, r_id) = self.temp(carrier);
        prelude.push(b_r);
        let cell = if pointee.is_fat() {
            jsast::member(r_id.clone(), ptr::PTR)
        } else {
            r_id.clone()
        };
        prelude.push(jsast::expr_stmt(native_rc_cell_inc_weak(cell)));
        Ok(Lowered::Value(
            prelude,
            self.wrap_native_rc_val(weak_ty, r_id),
        ))
    }

    fn lower_native_rc_detach_weak(&mut self, args: &[ValueId]) -> Res<Option<Lowered>> {
        let [recv] = args else {
            return Ok(None);
        };
        let Some(rc_ty) = value::pointee_of(self.table, self.ty_of(*recv)?) else {
            return Ok(None);
        };
        let Some(pointee) = self.classify_rc_ty(rc_ty) else {
            return Ok(None);
        };
        let is_intrusive = matches!(
            &pointee,
            NativeRcPointee::Sized {
                ty,
                field_keys: Some(_),
                ..
            } if is_intrusive_native_rc_pointee_in_plans(self.table, self.plans, *ty)
        );
        self.emit_native_rc_detach_weak(rc_ty, pointee, is_intrusive, *recv)
    }

    pub(in super::super) fn emit_native_rc_detach_weak(
        &mut self,
        rc_ty: TypeId,
        pointee: NativeRcPointee,
        is_intrusive: bool,
        recv: ValueId,
    ) -> Res<Option<Lowered>> {
        if is_intrusive {
            // Analysis disqualifies intrusive NativeRc whenever detach_weak is reachable;
            // fail closed defensively.
            return Ok(None);
        }
        let r_expr = self.expr_of(recv)?;
        let mut stmts = Vec::new();
        let r_ref = self.bind_ident_or_temp(r_expr, &mut stmts);
        let (b_old, old_id) = self.temp(self.unwrap_native_rc_ref_bound(rc_ty, &r_ref));
        stmts.push(b_old);
        let old_cell = if pointee.is_fat() {
            let (b_c, c_id) = self.temp(jsast::member(old_id.clone(), ptr::PTR));
            stmts.push(b_c);
            c_id
        } else {
            old_id.clone()
        };
        if dynamic_witness::enabled() {
            stmts.push(rc_shadow_detach_pre(&old_cell));
        }
        let (b_fresh, fresh_id) = match &pointee {
            NativeRcPointee::Sized { ty, zst: true, .. } => {
                if let Some(empty_buf) = self.empty_zst_array_buf_expr(*ty) {
                    stmts.push(jsast::expr_stmt(rc_tombstone_sentinel_expr(
                        &old_cell,
                        jsast::member(old_cell.clone(), RC_VAL),
                    )));
                    self.temp(rc_cell_literal(1.0, 1.0, empty_buf))
                } else {
                    self.temp(rc_cell_literal(1.0, 1.0, jsast::undefined()))
                }
            }
            NativeRcPointee::Sized {
                indirect: false, ..
            } => self.temp(rc_cell_literal(
                1.0,
                1.0,
                jsast::member(old_cell.clone(), RC_VAL),
            )),
            NativeRcPointee::Sized {
                ty,
                indirect: true,
                zst: false,
                ..
            } => {
                let cloner = jsast::arrow(
                    vec!["$v".to_owned()],
                    self.clone_value(*ty, jsast::id("$v")),
                );
                let bind = self.heap().ty_needs_box_tracking(self.table, *ty);
                self.temp(shim_call(
                    ShimHelper::RcDetachClone,
                    vec![old_cell.clone(), Expr::Bool(true), cloner, Expr::Bool(bind)],
                ))
            }
            NativeRcPointee::Slice {
                elem_ty,
                elem_zst: false,
                elem_indirect: true,
                ..
            } => {
                let cloner = jsast::arrow(
                    vec!["$v".to_owned()],
                    self.clone_value(*elem_ty, jsast::id("$v")),
                );
                self.temp(shim_call(
                    ShimHelper::RcDetachClone,
                    vec![old_cell.clone(), Expr::Bool(false), cloner],
                ))
            }
            _ => self.temp(shim_call(
                ShimHelper::RcDetachClone,
                vec![old_cell.clone(), Expr::Bool(false)],
            )),
        };
        stmts.push(b_fresh);
        stmts.push(jsast::assign_stmt(
            jsast::AssignTarget::member(old_cell.clone(), RC_STRONG),
            jsast::num(0),
        ));
        stmts.push(jsast::assign_stmt(
            jsast::AssignTarget::member(old_cell.clone(), RC_VAL),
            jsast::undefined(),
        ));
        stmts.push(jsast::expr_stmt(native_rc_cell_dec_weak(old_cell.clone())));
        if dynamic_witness::enabled() {
            stmts.push(rc_shadow_detach_post(&old_cell, &fresh_id));
        }
        let new_carrier = if pointee.is_fat() {
            ptr::fat_dyn(fresh_id, jsast::member(old_id, ptr::META))
        } else {
            fresh_id
        };
        stmts.push(self.write_native_rc_ref_bound(rc_ty, &r_ref, new_carrier));
        Ok(Some(Lowered::Done(stmts)))
    }

    fn lower_native_rc_try_take(&mut self, op: &Op, args: &[ValueId]) -> Res<Option<Lowered>> {
        let [rc_arg] = args else {
            return Ok(None);
        };
        let Some(res_v) = op.result else {
            return Ok(None);
        };
        let rc_ty = self.ty_of(*rc_arg)?;
        let res_ty = self.ty_of(res_v)?;
        let Some(pointee @ NativeRcPointee::Sized { ty, .. }) = self.classify_rc_ty(rc_ty) else {
            return Ok(None);
        };
        let is_intrusive = is_intrusive_native_rc_pointee_in_plans(self.table, self.plans, ty);
        Ok(Some(self.emit_native_rc_try_take(
            rc_ty,
            res_ty,
            pointee,
            is_intrusive,
            *rc_arg,
        )?))
    }

    pub(in super::super) fn emit_native_rc_try_take(
        &mut self,
        rc_ty: TypeId,
        res_ty: TypeId,
        pointee: NativeRcPointee,
        is_intrusive: bool,
        rc_arg: ValueId,
    ) -> Res<Lowered> {
        let NativeRcPointee::Sized {
            ty,
            zst,
            indirect,
            field_keys,
            gc_field_keys,
            ..
        } = pointee
        else {
            return Err(decline(
                OpClass::Call,
                "NativeRc::TryTake requires Sized pointee",
            ));
        };
        let raw_rc = self.expr_of(rc_arg)?;
        let mut prelude = Vec::new();
        let (c_id, whole_rc) = self.unwrap_native_rc_val(rc_ty, raw_rc, &mut prelude);
        if dynamic_witness::enabled() {
            prelude.push(rc_shadow_live_cell(
                &c_id,
                "rc_try_take pre-check count invariant violated",
            ));
        }
        let out_name = self.alloc_temp();
        let out_id = jsast::id(out_name.clone());

        let intrusive_keys = if is_intrusive {
            field_keys.as_deref()
        } else {
            None
        };
        let intrusive_gc_keys = intrusive_keys.is_some().then_some(gc_field_keys.as_slice());
        let mut ok_stmts = Vec::new();
        let mut released_by_helper = false;
        let mut tombstone_zst_array = false;
        let val_expr = if let Some(keys) = intrusive_keys {
            let unwrapped = jsast::object(
                keys.iter()
                    .map(|k| (k.clone(), jsast::member(c_id.clone(), k.clone())))
                    .collect(),
            );
            let (b_v, v_id) = self.temp(unwrapped);
            ok_stmts.push(b_v);
            v_id
        } else if zst {
            if let Some(empty_buf) = self.empty_zst_array_buf_expr(ty) {
                tombstone_zst_array = true;
                empty_buf
            } else {
                jsast::undefined()
            }
        } else if indirect {
            let cloner = jsast::arrow(vec!["$v".to_owned()], self.clone_value(ty, jsast::id("$v")));
            let (b_v, v_id) =
                self.temp(shim_call(ShimHelper::RcTryTake, vec![c_id.clone(), cloner]));
            ok_stmts.push(b_v);
            released_by_helper = true;
            v_id
        } else {
            let (b_v, v_id) = self.temp(jsast::member(c_id.clone(), RC_VAL));
            ok_stmts.push(b_v);
            v_id
        };
        let Some(ok_wrapped) = self.build_native_rc_enum_variant(res_ty, "Ok", Some(val_expr))
        else {
            return Err(decline(
                OpClass::Call,
                "NativeRcTryTake could not encode Result::Ok variant",
            ));
        };
        let Some(err_wrapped) = self.build_native_rc_enum_variant(res_ty, "Err", Some(whole_rc))
        else {
            return Err(decline(
                OpClass::Call,
                "NativeRcTryTake could not encode Result::Err variant",
            ));
        };
        if !released_by_helper {
            ok_stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::member(c_id.clone(), RC_STRONG),
                jsast::num(0),
            ));
            ok_stmts.extend(release_stmts_for(
                &c_id,
                intrusive_gc_keys,
                true,
                tombstone_zst_array,
            ));
        }
        if dynamic_witness::enabled() {
            ok_stmts.push(rc_shadow_released_cell(
                &c_id,
                "rc_try_take post-release count invariant violated",
            ));
        }
        ok_stmts.push(jsast::assign_stmt(
            jsast::AssignTarget::ident(out_name.clone()),
            ok_wrapped,
        ));
        prelude.push(jsast::if_else(
            jsast::binary(
                BinOp::StrictEq,
                jsast::member(c_id, RC_STRONG),
                jsast::num(1),
            ),
            ok_stmts,
            vec![jsast::assign_stmt(
                jsast::AssignTarget::ident(out_name),
                err_wrapped,
            )],
        ));
        Ok(Lowered::Value(prelude, out_id))
    }

    fn lower_native_rc_from_vec(&mut self, op: &Op, args: &[ValueId]) -> Res<Option<Lowered>> {
        let [v_arg] = args else {
            return Ok(None);
        };
        let Some(res_v) = op.result else {
            return Ok(None);
        };
        let rc_ty = self.ty_of(res_v)?;
        let Some(pointee @ NativeRcPointee::Slice { .. }) = self.classify_rc_ty(rc_ty) else {
            return Ok(None);
        };
        Ok(Some(self.emit_native_rc_from_vec(rc_ty, pointee, *v_arg)?))
    }

    pub(in super::super) fn emit_native_rc_from_vec(
        &mut self,
        rc_ty: TypeId,
        pointee: NativeRcPointee,
        v_arg: ValueId,
    ) -> Res<Lowered> {
        let NativeRcPointee::Slice {
            elem_zst,
            elem_ta,
            elem_utf16_str,
            ..
        } = pointee
        else {
            return Err(decline(
                OpClass::Call,
                "NativeRc::FromVec requires Slice pointee",
            ));
        };
        let vec_ty = self.ty_of(v_arg)?;
        if !self.heap().is_native_vec_ty(self.table, vec_ty)
            || self.soa_vec_layout(vec_ty).is_some()
        {
            return Err(decline(
                OpClass::Call,
                "NativeRcFromVec requires a non-SoA NativeVec source",
            ));
        }
        let is_bare = self.is_bare_arr_vec(vec_ty);
        let v_expr = self.expr_of(v_arg)?;
        let mut prelude = Vec::new();
        let v_ref = self.bind_ident_or_temp(v_expr, &mut prelude);
        let len_prop = if is_bare { "length" } else { "len" };
        let (b_l, l_id) = self.temp(jsast::member(v_ref.clone(), len_prop));
        prelude.push(b_l);
        let buf = if elem_utf16_str {
            jsast::member(v_ref, "buf")
        } else if elem_zst {
            jsast::array(Vec::new())
        } else {
            let raw_buf = if is_bare {
                v_ref
            } else {
                jsast::member(v_ref, "buf")
            };
            jsast::cond(
                jsast::binary(BinOp::StrictEq, l_id.clone(), jsast::num(0)),
                empty_slice_buf_expr(elem_ta),
                raw_buf,
            )
        };
        let fat = ptr::fat_dyn(rc_cell_literal(1.0, 1.0, buf), l_id);
        Ok(Lowered::Value(prelude, self.wrap_native_rc_val(rc_ty, fat)))
    }

    fn lower_native_rc_from_slice_copy(
        &mut self,
        op: &Op,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [s_arg] = args else {
            return Ok(None);
        };
        let Some(res_v) = op.result else {
            return Ok(None);
        };
        let rc_ty = self.ty_of(res_v)?;
        let Some(pointee @ NativeRcPointee::Slice { .. }) = self.classify_rc_ty(rc_ty) else {
            return Ok(None);
        };
        Ok(Some(
            self.emit_native_rc_from_slice_copy(rc_ty, pointee, *s_arg)?,
        ))
    }

    pub(in super::super) fn emit_native_rc_from_slice_copy(
        &mut self,
        rc_ty: TypeId,
        pointee: NativeRcPointee,
        s_arg: ValueId,
    ) -> Res<Lowered> {
        let NativeRcPointee::Slice {
            elem_ty,
            elem_zst,
            elem_indirect,
            elem_ta,
            elem_utf16_str,
        } = pointee
        else {
            return Err(decline(
                OpClass::Call,
                "NativeRc::FromSliceCopy requires Slice pointee",
            ));
        };
        let mut prelude = Vec::new();
        if elem_utf16_str {
            let s_expr = self.expr_of(s_arg)?;
            let s_ref = self.bind_ident_or_temp(s_expr, &mut prelude);
            let fat = ptr::fat_dyn(
                rc_cell_literal(1.0, 1.0, s_ref.clone()),
                jsast::member(s_ref, "length"),
            );
            return Ok(Lowered::Value(prelude, self.wrap_native_rc_val(rc_ty, fat)));
        }
        let s_expr = self.materialize_slice_arg(s_arg)?;
        if elem_zst {
            let fat = ptr::fat_dyn(
                rc_cell_literal(1.0, 1.0, jsast::array(Vec::new())),
                ptr::slot_len(s_expr),
            );
            return Ok(Lowered::Value(prelude, self.wrap_native_rc_val(rc_ty, fat)));
        }
        let s_ref = self.bind_ident_or_temp(s_expr, &mut prelude);
        let elem_needs_clone = elem_indirect
            || self.table.needs_clone(elem_ty)
            || self.table.needs_clone(self.table.peeled(elem_ty));
        let clone_ty = elem_needs_clone.then_some(elem_ty);
        let (copy_stmts, dst_id, l_id) =
            self.build_slice_copy_to_fresh_buf(s_ref, elem_ta, clone_ty);
        prelude.extend(copy_stmts);
        let fat = ptr::fat_dyn(rc_cell_literal(1.0, 1.0, dst_id), l_id);
        Ok(Lowered::Value(prelude, self.wrap_native_rc_val(rc_ty, fat)))
    }

    fn lower_native_rc_from_str(&mut self, op: &Op, args: &[ValueId]) -> Res<Option<Lowered>> {
        let [s_arg] = args else {
            return Ok(None);
        };
        let Some(res_v) = op.result else {
            return Ok(None);
        };
        let rc_ty = self.ty_of(res_v)?;
        let Some(NativeRcPointee::Str) = self.classify_rc_ty(rc_ty) else {
            return Ok(None);
        };
        Ok(Some(self.emit_native_rc_from_str(rc_ty, *s_arg)?))
    }

    pub(in super::super) fn emit_native_rc_from_str(
        &mut self,
        rc_ty: TypeId,
        s_arg: ValueId,
    ) -> Res<Lowered> {
        let mut prelude = Vec::new();
        let fat = if self.is_fat_str() {
            let s_expr = self.materialize_slice_arg(s_arg)?;
            let s_ref = self.bind_ident_or_temp(s_expr, &mut prelude);
            let (copy_stmts, dst_id, l_id) =
                self.build_slice_copy_to_fresh_buf(s_ref, Some(TypedArrayKind::U8), None);
            prelude.extend(copy_stmts);
            ptr::fat_dyn(rc_cell_literal(1.0, 1.0, dst_id), l_id)
        } else {
            let s_expr = self.expr_of(s_arg)?;
            let s_id = self.bind_ident_or_temp(s_expr, &mut prelude);
            let len_expr = self.str_len(s_id.clone());
            ptr::fat_dyn(rc_cell_literal(1.0, 1.0, s_id), len_expr)
        };
        Ok(Lowered::Value(prelude, self.wrap_native_rc_val(rc_ty, fat)))
    }

    fn lower_native_rc_from_string(&mut self, op: &Op, args: &[ValueId]) -> Res<Option<Lowered>> {
        let [s_arg] = args else {
            return Ok(None);
        };
        let Some(res_v) = op.result else {
            return Ok(None);
        };
        let rc_ty = self.ty_of(res_v)?;
        let Some(NativeRcPointee::Str) = self.classify_rc_ty(rc_ty) else {
            return Ok(None);
        };
        Ok(Some(self.emit_native_rc_from_string(rc_ty, *s_arg)?))
    }

    pub(in super::super) fn emit_native_rc_from_string(
        &mut self,
        rc_ty: TypeId,
        s_arg: ValueId,
    ) -> Res<Lowered> {
        if !self.heap().native_string_enabled() {
            return Err(decline(
                OpClass::Call,
                "NativeRcFromString requires NativeString",
            ));
        }
        let raw = self.expr_of(s_arg)?;
        let mut prelude = Vec::new();
        let s_field = jsast::member(raw, "s");
        let fat = if self.is_fat_str() {
            let (b_sl, sl_id) = self.temp(self.str_to_bytes_mut(s_field));
            prelude.push(b_sl);
            ptr::fat_dyn(
                rc_cell_literal(1.0, 1.0, ptr::slot_buf(sl_id.clone())),
                ptr::slot_len(sl_id),
            )
        } else {
            let s_id = self.bind_ident_or_temp(s_field, &mut prelude);
            let len_expr = self.str_len(s_id.clone());
            ptr::fat_dyn(rc_cell_literal(1.0, 1.0, s_id), len_expr)
        };
        Ok(Lowered::Value(prelude, self.wrap_native_rc_val(rc_ty, fat)))
    }

    fn lower_native_rc_as_ptr_or_into_raw(
        &mut self,
        args: &[ValueId],
        by_value: bool,
    ) -> Res<Option<Lowered>> {
        let [arg0] = args else {
            return Ok(None);
        };
        let rc_ty = if by_value {
            self.ty_of(*arg0)?
        } else {
            let Some(pt) = value::pointee_of(self.table, self.ty_of(*arg0)?) else {
                return Ok(None);
            };
            pt
        };
        if !by_value && is_rc_cell_committed(self.table, self.plans, rc_ty) {
            if let Some(rc_cell_ops) = self.plans.repr.rc_cell_ops {
                let rcfree_indirect = self.plans.items.values().find_map(|entry| {
                    let inline = rc_cell_ops.get(entry.name.as_str())?;
                    if rc_cell_inline_target_ty(self.table, inline.op, entry) == Some(rc_ty)
                        && matches!(
                            inline.rc_payload,
                            Some(crate::plan::rc_cell::RcPayloadKind::Sized {
                                indirect: true,
                                zst: false,
                            })
                        )
                    {
                        Some(inline.rc_direct)
                    } else {
                        None
                    }
                });
                if let Some(rc_direct) = rcfree_indirect {
                    let raw_expr = self.expr_of(*arg0)?;
                    let (prelude, val) = if rc_direct {
                        self.deref_direct_slot_expr(raw_expr)
                    } else {
                        (Vec::new(), jsast::member(raw_expr, "ptr"))
                    };
                    return Ok(Some(if prelude.is_empty() {
                        Lowered::value(val)
                    } else {
                        Lowered::Value(prelude, val)
                    }));
                }
            }
            return Ok(None);
        }
        let Some(pointee) = self.classify_rc_ty(rc_ty) else {
            return Ok(None);
        };
        let tier = self.resolve_legacy_tier(Some(rc_ty), &pointee);
        Ok(Some(self.emit_native_rc_as_ptr_or_into_raw(
            rc_ty, pointee, tier, *arg0, by_value,
        )?))
    }

    pub(in super::super) fn emit_native_rc_as_ptr_or_into_raw(
        &mut self,
        rc_ty: TypeId,
        pointee: NativeRcPointee,
        tier: NativeRcTier,
        arg0: ValueId,
        by_value: bool,
    ) -> Res<Lowered> {
        let raw_expr = self.expr_of(arg0)?;
        let mut prelude = Vec::new();
        let carrier = if by_value {
            self.unwrap_native_rc_val(rc_ty, raw_expr, &mut prelude).0
        } else {
            self.unwrap_native_rc_ref(rc_ty, raw_expr, &mut prelude)
        };
        let out = self.emit_live_cell_to_raw_ptr(pointee, carrier, tier, &mut prelude)?;
        Ok(Lowered::Value(prelude, out))
    }

    fn emit_live_cell_to_raw_ptr(
        &mut self,
        pointee: NativeRcPointee,
        carrier: Expr,
        tier: NativeRcTier,
        prelude: &mut Vec<Stmt>,
    ) -> Res<Expr> {
        let needs_raw_map = tier.needs_raw_map();
        let is_intrusive = tier.is_intrusive();
        match pointee {
            NativeRcPointee::Sized { ty, zst: true, .. } => {
                // ZST array payloads store their empty buffer in `cell.$v` (matching `deref` and
                // unsized `Rc<[T]>`); non-array ZSTs store `undefined` and materialize a stable
                // per-cell `$tp` sentinel object matching `deref`, `Weak::as_ptr`, and `Dyn`.
                let c_id = self.bind_ident_or_temp(carrier, prelude);
                let (b_k, k_id) = if let Some(empty_buf) = self.empty_zst_array_buf_expr(ty) {
                    let (b_v, v_id) = self.temp(jsast::member(c_id.clone(), RC_VAL));
                    prelude.push(b_v);
                    self.temp(rc_tombstone_val_or_sentinel_expr(&c_id, v_id, empty_buf))
                } else {
                    self.temp(rc_tombstone_sentinel_expr(
                        &c_id,
                        jsast::object_of(Vec::new()),
                    ))
                };
                prelude.push(b_k);
                if needs_raw_map {
                    let map_id = self.bind_rc_raw_map(prelude);
                    prelude.push(jsast::expr_stmt(jsast::method_call(
                        map_id,
                        "set",
                        vec![k_id.clone(), c_id],
                    )));
                }
                Ok(k_id)
            }
            NativeRcPointee::Sized {
                indirect: false,
                zst: false,
                ..
            } => Ok(ptr::slot(carrier, jsast::string(RC_VAL))),
            NativeRcPointee::Sized {
                indirect: true,
                zst: false,
                field_keys,
                ..
            } => {
                if is_intrusive && field_keys.is_some() {
                    // Intrusive cells store fields directly on `carrier` (no `$v` property and no
                    // enumerable `$rp` allowed): `__rt.box(carrier)` yields a canonical cached
                    // `{ $b: [carrier], $o: 0 }` `SlotPtr` identical to `(&*r) as *const T`.
                    return Ok(shim_call(ShimHelper::Box, vec![carrier]));
                }
                let c_id = self.bind_ident_or_temp(carrier, prelude);
                Ok(self.emit_non_intrusive_indirect_raw_ptr(&c_id, needs_raw_map, prelude))
            }
            NativeRcPointee::Slice {
                elem_utf16_str: true,
                ..
            } => Err(decline(
                OpClass::Call,
                "raw pointer conversion on Utf16Str Rc<[u16]> is unsupported",
            )),
            NativeRcPointee::Slice {
                elem_ta,
                elem_utf16_str: false,
                ..
            } => {
                let r_id = self.bind_ident_or_temp(carrier, prelude);
                let (b_c, c_id) = self.temp(jsast::member(r_id.clone(), ptr::PTR));
                let (b_v, v_id) = self.temp(jsast::member(c_id.clone(), RC_VAL));
                // `Rc<[T; 0]>` and `Rc<[ZST; N]>` may carry `$v: undefined` in older cells; guard
                // with a typed empty buffer `$rp` sentinel matching `Weak<[T]>`.
                let (b_b, b_id) = self.temp(rc_tombstone_val_or_sentinel_expr(
                    &c_id,
                    v_id,
                    empty_slice_buf_expr(elem_ta),
                ));
                prelude.push(b_c);
                prelude.push(b_v);
                prelude.push(b_b);
                if needs_raw_map {
                    let map_id = self.bind_rc_raw_map(prelude);
                    prelude.push(jsast::expr_stmt(jsast::method_call(
                        map_id,
                        "set",
                        vec![b_id.clone(), c_id],
                    )));
                }
                Ok(ptr::fat_slice(
                    b_id,
                    jsast::num(0),
                    jsast::member(r_id, ptr::META),
                ))
            }
            NativeRcPointee::Str => {
                let r_id = self.bind_ident_or_temp(carrier, prelude);
                let (b_c, c_id) = self.temp(jsast::member(r_id.clone(), ptr::PTR));
                prelude.push(b_c);
                if !self.is_fat_str() {
                    prelude.push(ensure_str_cell_u8_buf_stmts(&c_id, self.is_host_utf16()));
                }
                if !needs_raw_map {
                    return Ok(ptr::fat_slice(
                        jsast::member(c_id, RC_VAL),
                        jsast::num(0),
                        jsast::member(r_id, ptr::META),
                    ));
                }
                let (b_b, b_id) = self.temp(jsast::member(c_id.clone(), RC_VAL));
                prelude.push(b_b);
                let map_id = self.bind_rc_raw_map(prelude);
                prelude.push(jsast::expr_stmt(jsast::method_call(
                    map_id,
                    "set",
                    vec![b_id.clone(), c_id],
                )));
                Ok(ptr::fat_slice(
                    b_id,
                    jsast::num(0),
                    jsast::member(r_id, ptr::META),
                ))
            }
            NativeRcPointee::Dyn => {
                let r_id = self.bind_ident_or_temp(carrier, prelude);
                let (b_c, c_id) = self.temp(jsast::member(r_id.clone(), ptr::PTR));
                let (b_m, m_id) = self.temp(jsast::member(r_id, ptr::META));
                prelude.push(b_c);
                prelude.push(b_m);
                let data_name = self.alloc_temp();
                let data_id = jsast::id(data_name.clone());
                let (b_v, v_id) = self.temp(jsast::member(c_id.clone(), RC_VAL));
                // Concrete ZST pointees omit `vtable.$r` and store `$v: undefined`; fall back to
                // the per-cell `$rp` sentinel matching `Sized { zst: true }` and `Weak<dyn Trait>`.
                let (b_k, k_id) = self.temp(rc_tombstone_val_or_sentinel_expr(
                    &c_id,
                    v_id,
                    jsast::object_of(Vec::new()),
                ));
                let mut ind_stmts = vec![b_v, b_k];
                if needs_raw_map {
                    let map_id = self.bind_rc_raw_map(&mut ind_stmts);
                    ind_stmts.push(jsast::expr_stmt(jsast::method_call(
                        map_id,
                        "set",
                        vec![k_id.clone(), c_id.clone()],
                    )));
                }
                ind_stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(data_name.clone()),
                    k_id,
                ));
                prelude.push(jsast::if_else(
                    jsast::member(m_id.clone(), VTABLE_DIRECT_FLAG),
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident(data_name),
                        ptr::slot(c_id, jsast::string(RC_VAL)),
                    )],
                    ind_stmts,
                ));
                Ok(ptr::fat_dyn(data_id, m_id))
            }
        }
    }

    fn recover_live_rc_from_raw(
        &mut self,
        pointee: NativeRcPointee,
        is_intrusive: bool,
        ptr_expr: Expr,
        abort_msg: &str,
        prelude: &mut Vec<Stmt>,
    ) -> Res<(Expr, Expr)> {
        let p_id = self.bind_ident_or_temp(ptr_expr, prelude);
        let (c_id, carrier) = match pointee {
            NativeRcPointee::Sized {
                indirect: false,
                zst: false,
                ..
            } => {
                let (b_c, c_id) =
                    self.temp(call_rt(ShimHelper::RcRawGet, vec![p_id, jsast::num(0)]));
                prelude.push(b_c);
                (c_id.clone(), c_id)
            }
            NativeRcPointee::Sized {
                zst, field_keys, ..
            } => {
                let mode = if !zst && is_intrusive && field_keys.is_some() {
                    1
                } else {
                    2
                };
                let (b_c, c_id) =
                    self.temp(call_rt(ShimHelper::RcRawGet, vec![p_id, jsast::num(mode)]));
                prelude.push(b_c);
                (c_id.clone(), c_id)
            }
            NativeRcPointee::Slice {
                elem_utf16_str: true,
                ..
            } => {
                return Err(decline(
                    OpClass::Call,
                    "raw pointer recovery on Utf16Str Rc<[u16]> is unsupported",
                ));
            }
            NativeRcPointee::Slice {
                elem_utf16_str: false,
                ..
            }
            | NativeRcPointee::Str => {
                let (b_c, c_id) = self.temp(call_rt(
                    ShimHelper::RcRawGet,
                    vec![ptr::slot_buf(p_id.clone()), jsast::num(3)],
                ));
                prelude.push(b_c);
                let carrier = ptr::fat_dyn(c_id.clone(), ptr::slot_len(p_id));
                (c_id, carrier)
            }
            NativeRcPointee::Dyn => {
                let (b_m, m_id) = self.temp(jsast::member(p_id.clone(), ptr::META));
                prelude.push(b_m);
                let c_name = self.alloc_temp();
                let c_id = jsast::id(c_name.clone());
                prelude.push(jsast::if_else(
                    jsast::member(m_id.clone(), VTABLE_DIRECT_FLAG),
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident(c_name.clone()),
                        call_rt(
                            ShimHelper::RcRawGet,
                            vec![jsast::member(p_id.clone(), ptr::PTR), jsast::num(0)],
                        ),
                    )],
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident(c_name),
                        call_rt(
                            ShimHelper::RcRawGet,
                            vec![jsast::member(p_id, ptr::PTR), jsast::num(2)],
                        ),
                    )],
                ));
                let carrier = ptr::fat_dyn(c_id.clone(), m_id);
                (c_id, carrier)
            }
        };
        prelude.push(jsast::if_(
            jsast::not(c_id.clone()),
            vec![jsast::expr_stmt(call_rt(
                ShimHelper::JsAbort,
                vec![jsast::string(abort_msg)],
            ))],
        ));
        Ok((c_id, carrier))
    }

    fn lower_native_rc_downcast_unchecked(
        &mut self,
        op: &Op,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [rc_v] = args else {
            return Ok(None);
        };
        let Some(res_v) = op.result else {
            return Ok(None);
        };
        let src_ty = self.ty_of(*rc_v)?;
        let res_ty = self.ty_of(res_v)?;
        let Some(NativeRcPointee::Dyn) = self.classify_rc_ty(src_ty) else {
            return Ok(None);
        };
        let Some(NativeRcPointee::Sized { ty, field_keys, .. }) = self.classify_rc_ty(res_ty)
        else {
            return Ok(None);
        };
        if field_keys.is_some()
            && is_intrusive_native_rc_pointee_in_plans(self.table, self.plans, ty)
        {
            return Ok(None);
        }
        Ok(Some(self.emit_native_rc_downcast_unchecked(
            src_ty, res_ty, *rc_v,
        )?))
    }

    pub(in super::super) fn emit_native_rc_downcast_unchecked(
        &mut self,
        src_ty: TypeId,
        res_ty: TypeId,
        rc_v: ValueId,
    ) -> Res<Lowered> {
        let src_expr = self.expr_of(rc_v)?;
        let mut prelude = Vec::new();
        let (carrier, _) = self.unwrap_native_rc_val(src_ty, src_expr, &mut prelude);
        let cell = jsast::member(carrier, ptr::PTR);
        Ok(Lowered::Value(
            prelude,
            self.wrap_native_rc_val(res_ty, cell),
        ))
    }

    fn lower_native_rc_from_raw(&mut self, op: &Op, args: &[ValueId]) -> Res<Option<Lowered>> {
        let [ptr_v] = args else {
            return Ok(None);
        };
        let Some(res_v) = op.result else {
            return Ok(None);
        };
        let rc_ty = self.ty_of(res_v)?;
        let Some(pointee) = self.classify_rc_ty(rc_ty) else {
            return Ok(None);
        };
        let is_intrusive = self
            .resolve_legacy_tier(Some(rc_ty), &pointee)
            .is_intrusive();
        Ok(Some(self.emit_native_rc_from_raw(
            rc_ty,
            pointee,
            is_intrusive,
            *ptr_v,
        )?))
    }

    pub(in super::super) fn emit_native_rc_from_raw(
        &mut self,
        rc_ty: TypeId,
        pointee: NativeRcPointee,
        is_intrusive: bool,
        ptr_v: ValueId,
    ) -> Res<Lowered> {
        let ptr_expr = self.expr_of(ptr_v)?;
        let mut prelude = Vec::new();
        let (_c_id, carrier) = self.recover_live_rc_from_raw(
            pointee,
            is_intrusive,
            ptr_expr,
            "Rc::from_raw: invalid raw pointer",
            &mut prelude,
        )?;
        Ok(Lowered::Value(
            prelude,
            self.wrap_native_rc_val(rc_ty, carrier),
        ))
    }

    fn lower_native_rc_raw_count(&mut self, args: &[ValueId], inc: bool) -> Res<Option<Lowered>> {
        let [ptr_v] = args else {
            return Ok(None);
        };
        let Some(pointee_ty) = value::pointee_of(self.table, self.ty_of(*ptr_v)?) else {
            return Ok(None);
        };
        if is_rc_cell_committed_for_pointee(self.table, self.plans, pointee_ty) {
            return Ok(None);
        }
        // Fail closed when any global `Rc<T>` / `Arc<T>` / `Weak<T>` for `pointee_ty` anywhere
        // in the program (including sibling CGUs) was disqualified from `NativeRc`.
        if self
            .heap()
            .is_native_rc_pointee_disqualified(self.table, pointee_ty)
        {
            return Ok(None);
        }
        let Some(pointee) = classify_native_rc_pointee(
            self.table,
            self.interns,
            self.utf16_str_enabled(),
            pointee_ty,
        ) else {
            return Ok(None);
        };
        if self.is_fat_str() && matches!(pointee, NativeRcPointee::Str) {
            return Ok(None);
        }
        let is_intrusive = self.resolve_legacy_tier(None, &pointee).is_intrusive();
        let opts = NativeRcDropOptions {
            is_intrusive,
            count_observed: true,
            drop_is_noop: false,
        };
        Ok(Some(self.emit_native_rc_raw_count(
            pointee_ty, pointee, opts, *ptr_v, inc,
        )?))
    }

    pub(in super::super) fn emit_native_rc_raw_count(
        &mut self,
        pointee_ty: TypeId,
        pointee: NativeRcPointee,
        opts: NativeRcDropOptions,
        ptr_v: ValueId,
        inc: bool,
    ) -> Res<Lowered> {
        if self.is_fat_str() && matches!(pointee, NativeRcPointee::Str) {
            return Err(decline(
                OpClass::Call,
                "NativeRc raw count on fat_str Rc<str> is unsupported",
            ));
        }
        let ptr_expr = self.expr_of(ptr_v)?;
        let mut stmts = Vec::new();
        let abort_msg = if inc {
            "Rc::increment_strong_count: invalid raw pointer"
        } else {
            "Rc::decrement_strong_count: invalid raw pointer"
        };
        let (c_id, carrier) = self.recover_live_rc_from_raw(
            pointee.clone(),
            opts.is_intrusive,
            ptr_expr,
            abort_msg,
            &mut stmts,
        )?;
        if inc {
            stmts.push(jsast::expr_stmt(native_rc_cell_inc_strong(c_id)));
            return Ok(Lowered::Done(stmts));
        }
        let r_id = if pointee.is_fat() {
            let (b_r, r_id) = self.temp(carrier);
            stmts.push(b_r);
            r_id
        } else {
            c_id.clone()
        };
        let table = self.table;
        let plans = self.plans;
        let dyn_noop = matches!(pointee, NativeRcPointee::Dyn)
            && dyn_pointee_is_noop_drop(table, plans.heap, pointee_ty);
        let eff_opts = NativeRcDropOptions {
            drop_is_noop: opts.drop_is_noop || dyn_noop,
            ..opts
        };
        let Some(drop_stmts) = build_native_rc_drop_stmts_with_options(
            table,
            plans,
            pointee,
            eff_opts,
            (&r_id, &c_id),
            &mut || self.alloc_temp(),
        ) else {
            return Err(decline(
                OpClass::Call,
                "NativeRcDecStrong requires pointee drop glue in WholeProgramPlans::drop_glue",
            ));
        };
        stmts.extend(drop_stmts);
        Ok(Lowered::Done(stmts))
    }

    fn lower_native_rc_new_cyclic_alloc(
        &mut self,
        op: &Op,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        if !args.is_empty() {
            return Ok(None);
        }
        let Some(res_v) = op.result else {
            return Ok(None);
        };
        let weak_ty = self.ty_of(res_v)?;
        let Some(pointee @ NativeRcPointee::Sized { ty, .. }) = self.classify_weak_ty(weak_ty)
        else {
            return Ok(None);
        };
        let is_intrusive = is_intrusive_native_rc_pointee_in_plans(self.table, self.plans, ty);
        Ok(Some(self.emit_native_rc_new_cyclic_alloc(
            weak_ty,
            pointee,
            is_intrusive,
        )?))
    }

    pub(in super::super) fn emit_native_rc_new_cyclic_alloc(
        &mut self,
        weak_ty: TypeId,
        pointee: NativeRcPointee,
        is_intrusive: bool,
    ) -> Res<Lowered> {
        let NativeRcPointee::Sized {
            ty,
            zst,
            field_keys,
            ..
        } = pointee
        else {
            return Err(decline(
                OpClass::Call,
                "NativeRc::NewCyclicAlloc requires Sized pointee",
            ));
        };
        // Exact upstream accounting (`0028-native-rc.patch`): `strong = 0`, `weak = 1`.
        // If `data_fn` panics, `Weak::drop` decrements `$wc` from 1 to 0; on success,
        // `new_cyclic_init` converts this implicit weak ref into the strong-held weak count.
        // For ZST arrays (`[u32; 0]`, `[(); 3]`), pre-populate `$v` with the single empty array
        // buffer so pre-init `Weak::as_ptr`, live `Rc::as_ptr` / `&*r`, and post-drop `Weak::as_ptr`
        // all share one identity.
        let cell = if is_intrusive {
            let Some(keys) = field_keys.as_deref() else {
                return Err(decline(
                    OpClass::Call,
                    "intrusive NativeRc::NewCyclicAlloc requires struct field keys",
                ));
            };
            let mut props = Vec::with_capacity(keys.len() + 2);
            props.push((RC_STRONG.to_owned(), jsast::num(0)));
            props.push((RC_WEAK.to_owned(), jsast::num(1)));
            for k in keys {
                props.push((k.clone(), jsast::undefined()));
            }
            jsast::object(props)
        } else {
            let init_val = if zst {
                self.empty_zst_array_buf_expr(ty)
                    .unwrap_or_else(jsast::undefined)
            } else {
                jsast::undefined()
            };
            rc_cell_literal(0.0, 1.0, init_val)
        };
        Ok(Lowered::value(self.wrap_native_rc_val(weak_ty, cell)))
    }

    fn lower_native_rc_new_cyclic_init(
        &mut self,
        op: &Op,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [weak_v, val_v] = args else {
            return Ok(None);
        };
        let Some(res_v) = op.result else {
            return Ok(None);
        };
        let weak_ty = self.ty_of(*weak_v)?;
        let rc_ty = self.ty_of(res_v)?;
        if !self.heap().is_native_weak_ty(self.table, weak_ty) {
            return Ok(None);
        }
        let Some(pointee @ NativeRcPointee::Sized { ty, .. }) = self.classify_rc_ty(rc_ty) else {
            return Ok(None);
        };
        let is_intrusive = is_intrusive_native_rc_pointee_in_plans(self.table, self.plans, ty);
        Ok(Some(self.emit_native_rc_new_cyclic_init(
            (weak_ty, rc_ty),
            pointee,
            is_intrusive,
            (*weak_v, *val_v),
        )?))
    }

    pub(in super::super) fn emit_native_rc_new_cyclic_init(
        &mut self,
        handles: (TypeId, TypeId),
        pointee: NativeRcPointee,
        is_intrusive: bool,
        operands: (ValueId, ValueId),
    ) -> Res<Lowered> {
        let (weak_ty, rc_ty) = handles;
        let (weak_v, val_v) = operands;
        let NativeRcPointee::Sized {
            ty,
            zst,
            indirect,
            field_keys,
            ..
        } = pointee
        else {
            return Err(decline(
                OpClass::Call,
                "NativeRc::NewCyclicInit requires Sized pointee",
            ));
        };
        let weak_expr = self.expr_of(weak_v)?;
        let val_expr = self.expr_of(val_v)?;
        let mut prelude = Vec::new();
        let (c_id, _) = self.unwrap_native_rc_val(weak_ty, weak_expr, &mut prelude);
        if is_intrusive {
            let Some(keys) = field_keys.as_deref() else {
                return Err(decline(
                    OpClass::Call,
                    "intrusive NativeRc::NewCyclicInit requires struct field keys",
                ));
            };
            let candidate = if matches!(val_expr, Expr::Object(_)) {
                value::strip_zst_struct_fields(self.table, self.interns, ty, val_expr)
            } else {
                val_expr
            };
            if let Expr::Object(entries) = candidate {
                let matches_keys = entries.len() == keys.len()
                    && entries
                        .iter()
                        .zip(keys)
                        .all(|((k, _), expected)| k.as_str() == expected.as_str());
                if matches_keys {
                    let any_impure = entries.iter().any(|(_, e)| !jsast::is_droppable(e));
                    let mut bound_vals: Vec<(String, Expr)> = Vec::with_capacity(entries.len());
                    for (k, e) in entries {
                        let val = if any_impure && !jsast::is_droppable(&e) {
                            let (stmt, id) = self.temp(e);
                            prelude.push(stmt);
                            id
                        } else {
                            e
                        };
                        bound_vals.push((k.as_str().to_owned(), val));
                    }
                    for (k, val) in bound_vals {
                        prelude.push(jsast::assign_prop_stmt(c_id.clone(), k, val));
                    }
                } else {
                    let v_id = self.bind_ident_or_temp(Expr::Object(entries), &mut prelude);
                    for k in keys {
                        prelude.push(jsast::assign_prop_stmt(
                            c_id.clone(),
                            k.clone(),
                            jsast::member(v_id.clone(), k.clone()),
                        ));
                    }
                }
            } else {
                let v_id = self.bind_ident_or_temp(candidate, &mut prelude);
                for k in keys {
                    prelude.push(jsast::assign_prop_stmt(
                        c_id.clone(),
                        k.clone(),
                        jsast::member(v_id.clone(), k.clone()),
                    ));
                }
            }
            prelude.push(jsast::assign_stmt(
                jsast::AssignTarget::member(c_id.clone(), RC_STRONG),
                jsast::num(1),
            ));
            return Ok(Lowered::Value(
                prelude,
                self.wrap_native_rc_val(rc_ty, c_id),
            ));
        }
        if zst {
            if !jsast::is_droppable(&val_expr) {
                prelude.push(jsast::expr_stmt(val_expr));
            }
            if let Some(empty_buf) = self.empty_zst_array_buf_expr(ty) {
                // Preserve the buffer already allocated in `c.$v` (or `c.$tp` if pre-init
                // `Weak::as_ptr` ran) so `ptr::eq(before, Rc::as_ptr(&r))` stays true.
                let fallback = jsast::cond(
                    jsast::binary(
                        BinOp::StrictNe,
                        jsast::member(c_id.clone(), RC_TOMBSTONE),
                        jsast::undefined(),
                    ),
                    jsast::member(c_id.clone(), RC_TOMBSTONE),
                    empty_buf,
                );
                prelude.push(jsast::if_(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(c_id.clone(), RC_VAL),
                        jsast::undefined(),
                    ),
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::member(c_id.clone(), RC_VAL),
                        fallback,
                    )],
                ));
            } else {
                prelude.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(c_id.clone(), RC_VAL),
                    jsast::undefined(),
                ));
            }
        } else {
            prelude.push(jsast::assign_stmt(
                jsast::AssignTarget::member(c_id.clone(), RC_VAL),
                val_expr,
            ));
        }
        if !zst && indirect && self.heap().ty_needs_box_tracking(self.table, ty) {
            prelude.push(jsast::expr_stmt(shim_call(
                ShimHelper::RcBind,
                vec![c_id.clone()],
            )));
        }
        prelude.push(jsast::assign_stmt(
            jsast::AssignTarget::member(c_id.clone(), RC_STRONG),
            jsast::num(1),
        ));
        Ok(Lowered::Value(
            prelude,
            self.wrap_native_rc_val(rc_ty, c_id),
        ))
    }

    fn lower_native_weak_new(&mut self, op: &Op, args: &[ValueId]) -> Res<Option<Lowered>> {
        if !args.is_empty() {
            return Ok(None);
        }
        let Some(res_v) = op.result else {
            return Ok(None);
        };
        let weak_ty = self.ty_of(res_v)?;
        let Some(pointee) = self.classify_weak_ty(weak_ty) else {
            return Ok(None);
        };
        Ok(Some(self.emit_native_weak_new(weak_ty, pointee)?))
    }

    pub(in super::super) fn emit_native_weak_new(
        &mut self,
        weak_ty: TypeId,
        pointee: NativeRcPointee,
    ) -> Res<Lowered> {
        let carrier = match pointee {
            NativeRcPointee::Sized { .. } => rc_dead_cell_expr(),
            NativeRcPointee::Slice { .. } | NativeRcPointee::Str => {
                ptr::fat_dyn(rc_dead_cell_expr(), jsast::num(0))
            }
            NativeRcPointee::Dyn => {
                return Err(decline(
                    OpClass::Call,
                    "NativeWeakNew on unsized dyn Trait is unsupported",
                ));
            }
        };
        Ok(Lowered::value(self.wrap_native_rc_val(weak_ty, carrier)))
    }

    fn lower_native_weak_clone(&mut self, args: &[ValueId]) -> Res<Option<Lowered>> {
        let [recv] = args else {
            return Ok(None);
        };
        let Some(weak_ty) = value::pointee_of(self.table, self.ty_of(*recv)?) else {
            return Ok(None);
        };
        let Some(pointee) = self.classify_weak_ty(weak_ty) else {
            return Ok(None);
        };
        Ok(Some(self.emit_native_weak_clone(weak_ty, &pointee, *recv)?))
    }

    pub(in super::super) fn emit_native_weak_clone(
        &mut self,
        weak_ty: TypeId,
        pointee: &NativeRcPointee,
        recv: ValueId,
    ) -> Res<Lowered> {
        let w_expr = self.expr_of(recv)?;
        let mut prelude = Vec::new();
        let carrier = self.unwrap_native_rc_ref(weak_ty, w_expr, &mut prelude);
        let (b_r, r_id) = self.temp(carrier);
        prelude.push(b_r);
        let c_id = if pointee.is_fat() {
            let (b_c, c_id) = self.temp(jsast::member(r_id.clone(), ptr::PTR));
            prelude.push(b_c);
            c_id
        } else {
            r_id.clone()
        };
        prelude.push(jsast::if_(
            jsast::binary(
                BinOp::Gt,
                jsast::member(c_id.clone(), RC_WEAK),
                jsast::num(0),
            ),
            vec![jsast::expr_stmt(native_rc_cell_inc_weak(c_id))],
        ));
        Ok(Lowered::Value(
            prelude,
            self.wrap_native_rc_val(weak_ty, r_id),
        ))
    }

    fn lower_native_weak_drop(&mut self, args: &[ValueId]) -> Res<Option<Lowered>> {
        let [recv] = args else {
            return Ok(None);
        };
        let Some(weak_ty) = value::pointee_of(self.table, self.ty_of(*recv)?) else {
            return Ok(None);
        };
        let Some(pointee) = self.classify_weak_ty(weak_ty) else {
            return Ok(None);
        };
        let ephemeral = find_ephemeral_ptr_eq_weak_ops_for_lowering(self.func, self.table)
            .elided_weak_drop_args
            .contains(recv);
        let is_intrusive = self
            .resolve_legacy_tier(Some(weak_ty), &pointee)
            .is_intrusive();
        Ok(Some(self.emit_native_weak_drop(
            weak_ty,
            &pointee,
            is_intrusive,
            ephemeral,
            *recv,
        )?))
    }

    pub(in super::super) fn emit_native_weak_drop(
        &mut self,
        weak_ty: TypeId,
        pointee: &NativeRcPointee,
        is_intrusive: bool,
        ephemeral: bool,
        recv: ValueId,
    ) -> Res<Lowered> {
        if ephemeral {
            return Ok(Lowered::Done(Vec::new()));
        }
        let w_expr = self.expr_of(recv)?;
        let mut stmts = Vec::new();
        let carrier = self.unwrap_native_rc_ref(weak_ty, w_expr, &mut stmts);
        let cell_expr = if pointee.is_fat() {
            jsast::member(carrier, ptr::PTR)
        } else {
            carrier
        };
        let c_id = self.bind_ident_or_temp(cell_expr, &mut stmts);
        stmts.extend(emit_native_weak_drop_stmts_for(c_id, is_intrusive));
        Ok(Lowered::Done(stmts))
    }

    fn lower_native_weak_upgrade(&mut self, op: &Op, args: &[ValueId]) -> Res<Option<Lowered>> {
        let [recv] = args else {
            return Ok(None);
        };
        let Some(res_v) = op.result else {
            return Ok(None);
        };
        let Some(weak_ty) = value::pointee_of(self.table, self.ty_of(*recv)?) else {
            return Ok(None);
        };
        let Some(pointee) = self.classify_weak_ty(weak_ty) else {
            return Ok(None);
        };
        let res_ty = self.ty_of(res_v)?;
        let Some(rc_ty) = self.option_some_payload_ty(res_ty) else {
            return Ok(None);
        };
        if is_rc_cell_committed(self.table, self.plans, rc_ty) {
            return Ok(None);
        }
        Ok(Some(self.emit_native_weak_upgrade(
            weak_ty, rc_ty, res_ty, &pointee, *recv,
        )?))
    }

    pub(in super::super) fn option_some_payload_ty(&self, res_ty: TypeId) -> Option<TypeId> {
        let peeled_res = self.table.peeled(res_ty);
        let variants = self.table.variants(peeled_res);
        let some_v = variants
            .iter()
            .find(|v| value::variant_name(self.interns, v) == "Some")?;
        some_v.fields.first().map(|f| f.ty)
    }

    pub(in super::super) fn emit_native_weak_upgrade(
        &mut self,
        weak_ty: TypeId,
        rc_ty: TypeId,
        res_ty: TypeId,
        pointee: &NativeRcPointee,
        recv: ValueId,
    ) -> Res<Lowered> {
        let w_expr = self.expr_of(recv)?;
        let mut prelude = Vec::new();
        let carrier = self.unwrap_native_rc_ref(weak_ty, w_expr, &mut prelude);
        let (b_r, r_id) = self.temp(carrier);
        prelude.push(b_r);
        let c_id = if pointee.is_fat() {
            let (b_c, c_id) = self.temp(jsast::member(r_id.clone(), ptr::PTR));
            prelude.push(b_c);
            c_id
        } else {
            r_id.clone()
        };
        if dynamic_witness::enabled() {
            prelude.push(rc_shadow_valid_counts(
                &c_id,
                "weak_upgrade invalid refcount state",
            ));
        }
        let wrapped_rc = self.wrap_native_rc_val(rc_ty, r_id);
        let Some(some_expr) = self.build_native_rc_enum_variant(res_ty, "Some", Some(wrapped_rc))
        else {
            return Err(decline(
                OpClass::Call,
                "NativeWeakUpgrade could not encode Option::Some variant",
            ));
        };
        let Some(none_expr) = self.build_native_rc_enum_variant(res_ty, "None", None) else {
            return Err(decline(
                OpClass::Call,
                "NativeWeakUpgrade could not encode Option::None variant",
            ));
        };
        let out = jsast::cond(
            jsast::binary(
                BinOp::Gt,
                jsast::member(c_id.clone(), RC_STRONG),
                jsast::num(0),
            ),
            jsast::seq(vec![native_rc_cell_inc_strong(c_id), some_expr]),
            none_expr,
        );
        Ok(Lowered::Value(prelude, out))
    }

    fn lower_native_weak_counts(
        &mut self,
        operation: StandardOperation,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [recv] = args else {
            return Ok(None);
        };
        let Some(weak_ty) = value::pointee_of(self.table, self.ty_of(*recv)?) else {
            return Ok(None);
        };
        let Some(pointee) = self.classify_weak_ty(weak_ty) else {
            return Ok(None);
        };
        let is_weak_count = match operation {
            StandardOperation::NativeWeakStrongCount => false,
            StandardOperation::NativeWeakWeakCount => true,
            _ => unreachable!("guarded by caller"),
        };
        Ok(Some(self.emit_native_weak_counts(
            weak_ty,
            &pointee,
            is_weak_count,
            *recv,
        )?))
    }

    pub(in super::super) fn emit_native_weak_counts(
        &mut self,
        weak_ty: TypeId,
        pointee: &NativeRcPointee,
        is_weak_count: bool,
        recv: ValueId,
    ) -> Res<Lowered> {
        let w_expr = self.expr_of(recv)?;
        let mut prelude = Vec::new();
        let carrier = self.unwrap_native_rc_ref(weak_ty, w_expr, &mut prelude);
        let mut cell_expr = if pointee.is_fat() {
            jsast::member(carrier, ptr::PTR)
        } else {
            carrier
        };
        if dynamic_witness::enabled() {
            cell_expr = self.bind_ident_or_temp(cell_expr, &mut prelude);
            prelude.push(rc_shadow_valid_counts(
                &cell_expr,
                "weak_counts invalid refcount state",
            ));
        }
        let out = if is_weak_count {
            let c_id = self.bind_ident_or_temp(cell_expr, &mut prelude);
            // Rust stdlib semantic: `Weak::weak_count` returns 0 when `strong_count == 0`.
            jsast::cond(
                jsast::binary(
                    BinOp::Gt,
                    jsast::member(c_id.clone(), RC_STRONG),
                    jsast::num(0),
                ),
                jsast::u32_wrap(jsast::binary(
                    BinOp::Sub,
                    jsast::member(c_id, RC_WEAK),
                    jsast::num(1),
                )),
                jsast::num(0),
            )
        } else {
            jsast::u32_wrap(jsast::member(cell_expr, RC_STRONG))
        };
        Ok(Lowered::Value(prelude, out))
    }

    fn lower_native_weak_ptr_eq(&mut self, args: &[ValueId]) -> Res<Option<Lowered>> {
        let [a_arg, b_arg] = args else {
            return Ok(None);
        };
        let Some(weak_ty) = value::pointee_of(self.table, self.ty_of(*a_arg)?) else {
            return Ok(None);
        };
        let Some(pointee) = self.classify_weak_ty(weak_ty) else {
            return Ok(None);
        };
        Ok(Some(self.emit_native_weak_ptr_eq(
            weak_ty, &pointee, *a_arg, *b_arg,
        )?))
    }

    pub(in super::super) fn emit_native_weak_ptr_eq(
        &mut self,
        weak_ty: TypeId,
        pointee: &NativeRcPointee,
        a_arg: ValueId,
        b_arg: ValueId,
    ) -> Res<Lowered> {
        let a_expr = self.expr_of(a_arg)?;
        let b_expr = self.expr_of(b_arg)?;
        let mut prelude = Vec::new();
        let a_car = self.unwrap_native_rc_ref(weak_ty, a_expr, &mut prelude);
        let b_car = self.unwrap_native_rc_ref(weak_ty, b_expr, &mut prelude);
        let eq = if pointee.is_fat() {
            jsast::binary(
                BinOp::StrictEq,
                jsast::member(a_car, ptr::PTR),
                jsast::member(b_car, ptr::PTR),
            )
        } else {
            jsast::binary(BinOp::StrictEq, a_car, b_car)
        };
        Ok(Lowered::Value(prelude, eq))
    }

    fn lower_native_weak_as_ptr_or_into_raw(
        &mut self,
        args: &[ValueId],
        by_value: bool,
    ) -> Res<Option<Lowered>> {
        let [arg0] = args else {
            return Ok(None);
        };
        let weak_ty = if by_value {
            self.ty_of(*arg0)?
        } else {
            let Some(pt) = value::pointee_of(self.table, self.ty_of(*arg0)?) else {
                return Ok(None);
            };
            pt
        };
        let Some(pointee) = self.classify_weak_ty(weak_ty) else {
            return Ok(None);
        };
        let tier = self.resolve_legacy_tier(Some(weak_ty), &pointee);
        Ok(Some(self.emit_native_weak_as_ptr_or_into_raw(
            weak_ty, pointee, tier, *arg0, by_value,
        )?))
    }

    pub(in super::super) fn emit_native_weak_as_ptr_or_into_raw(
        &mut self,
        weak_ty: TypeId,
        pointee: NativeRcPointee,
        tier: NativeRcTier,
        arg0: ValueId,
        by_value: bool,
    ) -> Res<Lowered> {
        let raw_expr = self.expr_of(arg0)?;
        let mut prelude = Vec::new();
        let carrier = if by_value {
            self.unwrap_native_rc_val(weak_ty, raw_expr, &mut prelude).0
        } else {
            self.unwrap_native_rc_ref(weak_ty, raw_expr, &mut prelude)
        };
        let out = self.emit_weak_cell_to_raw_ptr(pointee, carrier, tier, &mut prelude)?;
        Ok(Lowered::Value(prelude, out))
    }

    fn emit_weak_cell_to_raw_ptr(
        &mut self,
        pointee: NativeRcPointee,
        carrier: Expr,
        tier: NativeRcTier,
        prelude: &mut Vec<Stmt>,
    ) -> Res<Expr> {
        let needs_raw_map = tier.needs_raw_map();
        let is_intrusive = tier.is_intrusive();
        match pointee {
            NativeRcPointee::Sized {
                indirect: false,
                zst: false,
                ..
            } => {
                let c_id = self.bind_ident_or_temp(carrier, prelude);
                Ok(jsast::cond(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(c_id.clone(), RC_WEAK),
                        jsast::num(0),
                    ),
                    jsast::num(DANGLING_PTR_NUM),
                    ptr::slot(c_id, jsast::string(RC_VAL)),
                ))
            }
            NativeRcPointee::Sized {
                ty,
                zst,
                field_keys,
                ..
            } => {
                let c_id = self.bind_ident_or_temp(carrier, prelude);
                if !zst && is_intrusive && field_keys.is_some() {
                    return Ok(jsast::cond(
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::member(c_id.clone(), RC_WEAK),
                            jsast::num(0),
                        ),
                        jsast::num(DANGLING_PTR_NUM),
                        shim_call(ShimHelper::Box, vec![c_id]),
                    ));
                }
                let out_name = self.alloc_temp();
                let out_id = jsast::id(out_name.clone());
                let mut non_dangling = Vec::new();
                let k_id = if zst {
                    let (b_k, k_id) = if let Some(empty_buf) = self.empty_zst_array_buf_expr(ty) {
                        let (b_v, v_id) = self.temp(jsast::member(c_id.clone(), RC_VAL));
                        non_dangling.push(b_v);
                        self.temp(rc_tombstone_val_or_sentinel_expr(&c_id, v_id, empty_buf))
                    } else {
                        self.temp(rc_tombstone_sentinel_expr(
                            &c_id,
                            jsast::object_of(Vec::new()),
                        ))
                    };
                    non_dangling.push(b_k);
                    if needs_raw_map {
                        let map_id = self.bind_rc_raw_map(&mut non_dangling);
                        non_dangling.push(jsast::expr_stmt(jsast::method_call(
                            map_id,
                            "set",
                            vec![k_id.clone(), c_id.clone()],
                        )));
                    }
                    k_id
                } else {
                    self.emit_non_intrusive_indirect_raw_ptr(
                        &c_id,
                        needs_raw_map,
                        &mut non_dangling,
                    )
                };
                non_dangling.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(out_name.clone()),
                    k_id,
                ));
                prelude.push(jsast::if_else(
                    jsast::binary(BinOp::StrictEq, jsast::member(c_id, RC_WEAK), jsast::num(0)),
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident(out_name),
                        jsast::num(DANGLING_PTR_NUM),
                    )],
                    non_dangling,
                ));
                Ok(out_id)
            }
            NativeRcPointee::Slice {
                elem_utf16_str: true,
                ..
            } => Err(decline(
                OpClass::Call,
                "raw pointer conversion on Utf16Str Weak<[u16]> is unsupported",
            )),
            NativeRcPointee::Slice {
                elem_utf16_str: false,
                ..
            }
            | NativeRcPointee::Str => {
                let is_str = matches!(pointee, NativeRcPointee::Str);
                let sentinel_init = match pointee {
                    NativeRcPointee::Str => {
                        jsast::new(jsast::id("Uint8Array"), vec![jsast::num(0)])
                    }
                    NativeRcPointee::Slice { elem_ta, .. } => empty_slice_buf_expr(elem_ta),
                    _ => unreachable!(),
                };
                let r_id = self.bind_ident_or_temp(carrier, prelude);
                let (b_c, c_id) = self.temp(jsast::member(r_id.clone(), ptr::PTR));
                prelude.push(b_c);
                let buf_name = self.alloc_temp();
                let buf_id = jsast::id(buf_name.clone());
                let mut non_dangling = Vec::new();
                if is_str && !self.is_fat_str() {
                    non_dangling.push(ensure_str_cell_u8_buf_stmts(&c_id, self.is_host_utf16()));
                }
                let (b_v, v_id) = self.temp(jsast::member(c_id.clone(), RC_VAL));
                non_dangling.push(b_v);
                let (b_k, k_id) = self.temp(rc_tombstone_val_or_sentinel_expr(
                    &c_id,
                    v_id,
                    sentinel_init,
                ));
                non_dangling.push(b_k);
                if needs_raw_map {
                    let map_id = self.bind_rc_raw_map(&mut non_dangling);
                    non_dangling.push(jsast::expr_stmt(jsast::method_call(
                        map_id,
                        "set",
                        vec![k_id.clone(), c_id.clone()],
                    )));
                }
                non_dangling.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(buf_name.clone()),
                    k_id,
                ));
                prelude.push(jsast::if_else(
                    jsast::binary(BinOp::StrictEq, jsast::member(c_id, RC_WEAK), jsast::num(0)),
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident(buf_name),
                        jsast::num(DANGLING_PTR_NUM),
                    )],
                    non_dangling,
                ));
                Ok(ptr::fat_slice(
                    buf_id,
                    jsast::num(0),
                    jsast::member(r_id, ptr::META),
                ))
            }
            NativeRcPointee::Dyn => {
                let r_id = self.bind_ident_or_temp(carrier, prelude);
                let (b_c, c_id) = self.temp(jsast::member(r_id.clone(), ptr::PTR));
                let (b_m, m_id) = self.temp(jsast::member(r_id, ptr::META));
                prelude.push(b_c);
                prelude.push(b_m);
                let data_name = self.alloc_temp();
                let data_id = jsast::id(data_name.clone());
                let (b_v, v_id) = self.temp(jsast::member(c_id.clone(), RC_VAL));
                let (b_k, k_id) = self.temp(rc_tombstone_val_or_sentinel_expr(
                    &c_id,
                    v_id,
                    jsast::object_of(Vec::new()),
                ));
                let mut ind_stmts = vec![b_v, b_k];
                if needs_raw_map {
                    let map_id = self.bind_rc_raw_map(&mut ind_stmts);
                    ind_stmts.push(jsast::expr_stmt(jsast::method_call(
                        map_id,
                        "set",
                        vec![k_id.clone(), c_id.clone()],
                    )));
                }
                ind_stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(data_name.clone()),
                    k_id,
                ));
                // Guard `c.$wc === 0` (frozen `rc_dead_cell` from `Weak::<T>::new()` coerced to
                // `Weak<dyn Trait>`) before mutating `c.$rp`.
                let non_dangling = vec![jsast::if_else(
                    jsast::member(m_id.clone(), VTABLE_DIRECT_FLAG),
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident(data_name.clone()),
                        ptr::slot(c_id.clone(), jsast::string(RC_VAL)),
                    )],
                    ind_stmts,
                )];
                prelude.push(jsast::if_else(
                    jsast::binary(BinOp::StrictEq, jsast::member(c_id, RC_WEAK), jsast::num(0)),
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident(data_name),
                        jsast::num(DANGLING_PTR_NUM),
                    )],
                    non_dangling,
                ));
                Ok(ptr::fat_dyn(data_id, m_id))
            }
        }
    }

    fn lower_native_weak_from_raw(&mut self, op: &Op, args: &[ValueId]) -> Res<Option<Lowered>> {
        let [ptr_v] = args else {
            return Ok(None);
        };
        let Some(res_v) = op.result else {
            return Ok(None);
        };
        let weak_ty = self.ty_of(res_v)?;
        let Some(pointee) = self.classify_weak_ty(weak_ty) else {
            return Ok(None);
        };
        let is_intrusive = self
            .resolve_legacy_tier(Some(weak_ty), &pointee)
            .is_intrusive();
        Ok(Some(self.emit_native_weak_from_raw(
            weak_ty,
            pointee,
            is_intrusive,
            *ptr_v,
        )?))
    }

    pub(in super::super) fn emit_native_weak_from_raw(
        &mut self,
        weak_ty: TypeId,
        pointee: NativeRcPointee,
        is_intrusive: bool,
        ptr_v: ValueId,
    ) -> Res<Lowered> {
        let ptr_expr = self.expr_of(ptr_v)?;
        let mut prelude = Vec::new();
        let p_id = self.bind_ident_or_temp(ptr_expr, &mut prelude);
        let c_name = self.alloc_temp();
        let c_id = jsast::id(c_name.clone());

        let carrier = match pointee {
            NativeRcPointee::Sized {
                indirect: false,
                zst: false,
                ..
            } => {
                prelude.push(jsast::if_else(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::unary(UnOp::TypeOf, p_id.clone()),
                        jsast::string("number"),
                    ),
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident(c_name.clone()),
                        rc_dead_cell_expr(),
                    )],
                    vec![
                        jsast::assign_stmt(jsast::AssignTarget::ident(c_name), ptr::slot_buf(p_id)),
                        jsast::if_(
                            jsast::not(c_id.clone()),
                            vec![jsast::expr_stmt(call_rt(
                                ShimHelper::JsAbort,
                                vec![jsast::string("Weak::from_raw: invalid raw pointer")],
                            ))],
                        ),
                    ],
                ));
                c_id
            }
            NativeRcPointee::Sized {
                zst, field_keys, ..
            } => {
                let mode = if !zst && is_intrusive && field_keys.is_some() {
                    1
                } else {
                    2
                };
                let non_dangling = vec![
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident(c_name.clone()),
                        call_rt(ShimHelper::RcRawGet, vec![p_id.clone(), jsast::num(mode)]),
                    ),
                    jsast::if_(
                        jsast::not(c_id.clone()),
                        vec![jsast::expr_stmt(call_rt(
                            ShimHelper::JsAbort,
                            vec![jsast::string("Weak::from_raw: invalid raw pointer")],
                        ))],
                    ),
                ];
                prelude.push(jsast::if_else(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::unary(UnOp::TypeOf, p_id),
                        jsast::string("number"),
                    ),
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident(c_name),
                        rc_dead_cell_expr(),
                    )],
                    non_dangling,
                ));
                c_id
            }
            NativeRcPointee::Slice {
                elem_utf16_str: true,
                ..
            } => {
                return Err(decline(
                    OpClass::Call,
                    "Weak::from_raw on Utf16Str Weak<[u16]> is unsupported",
                ));
            }
            NativeRcPointee::Slice {
                elem_utf16_str: false,
                ..
            }
            | NativeRcPointee::Str => {
                let (b_buf, buf_id) = self.temp(ptr::slot_buf(p_id.clone()));
                prelude.push(b_buf);
                let non_dangling = vec![
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident(c_name.clone()),
                        call_rt(ShimHelper::RcRawGet, vec![buf_id.clone(), jsast::num(3)]),
                    ),
                    jsast::if_(
                        jsast::not(c_id.clone()),
                        vec![jsast::expr_stmt(call_rt(
                            ShimHelper::JsAbort,
                            vec![jsast::string("Weak::from_raw: invalid raw pointer")],
                        ))],
                    ),
                ];
                prelude.push(jsast::if_else(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::unary(UnOp::TypeOf, buf_id),
                        jsast::string("number"),
                    ),
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident(c_name),
                        rc_dead_cell_expr(),
                    )],
                    non_dangling,
                ));
                ptr::fat_dyn(c_id, ptr::slot_len(p_id))
            }
            NativeRcPointee::Dyn => {
                let (b_p, p_data) = self.temp(jsast::member(p_id.clone(), ptr::PTR));
                let (b_m, m_id) = self.temp(jsast::member(p_id, ptr::META));
                prelude.push(b_p);
                prelude.push(b_m);
                let non_dangling = vec![
                    jsast::if_else(
                        jsast::member(m_id.clone(), VTABLE_DIRECT_FLAG),
                        vec![jsast::assign_stmt(
                            jsast::AssignTarget::ident(c_name.clone()),
                            call_rt(ShimHelper::RcRawGet, vec![p_data.clone(), jsast::num(0)]),
                        )],
                        vec![jsast::assign_stmt(
                            jsast::AssignTarget::ident(c_name.clone()),
                            call_rt(ShimHelper::RcRawGet, vec![p_data.clone(), jsast::num(2)]),
                        )],
                    ),
                    jsast::if_(
                        jsast::not(c_id.clone()),
                        vec![jsast::expr_stmt(call_rt(
                            ShimHelper::JsAbort,
                            vec![jsast::string("Weak::from_raw: invalid raw pointer")],
                        ))],
                    ),
                ];
                prelude.push(jsast::if_else(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::unary(UnOp::TypeOf, p_data),
                        jsast::string("number"),
                    ),
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident(c_name),
                        rc_dead_cell_expr(),
                    )],
                    non_dangling,
                ));
                ptr::fat_dyn(c_id, m_id)
            }
        };
        Ok(Lowered::Value(
            prelude,
            self.wrap_native_rc_val(weak_ty, carrier),
        ))
    }

    /// Lowers `Rc::ptr_eq` / `Arc::ptr_eq` (`RcPtrEq`, thin data address only) and
    /// `mires_rc_same_alloc` / `mires_arc_same_alloc` (`RcSameAlloc`, checking both `$p` and slice
    /// `$m` length metadata for unsized slices/strings so `from_raw`-resliced `Rc<[T]>` never
    /// falsely compares equal).
    pub(super) fn try_lower_native_rc_ptr_eq(
        &mut self,
        args: &[ValueId],
        check_meta: bool,
    ) -> Res<Option<Lowered>> {
        if !self.heap().native_rc_enabled() {
            return Ok(None);
        }
        let [a_arg, b_arg] = args else {
            return Ok(None);
        };
        let Some(rc_ty) = value::pointee_of(self.table, self.ty_of(*a_arg)?) else {
            return Ok(None);
        };
        let Some(pointee) = self.classify_rc_ty(rc_ty) else {
            return Ok(None);
        };
        Ok(Some(self.emit_native_rc_ptr_eq(
            rc_ty, &pointee, *a_arg, *b_arg, check_meta,
        )?))
    }

    pub(in super::super) fn emit_native_rc_ptr_eq(
        &mut self,
        rc_ty: TypeId,
        pointee: &NativeRcPointee,
        a_arg: ValueId,
        b_arg: ValueId,
        check_meta: bool,
    ) -> Res<Lowered> {
        let a_expr = self.expr_of(a_arg)?;
        let b_expr = self.expr_of(b_arg)?;
        let mut prelude = Vec::new();
        let a_car = self.unwrap_native_rc_ref(rc_ty, a_expr, &mut prelude);
        let b_car = self.unwrap_native_rc_ref(rc_ty, b_expr, &mut prelude);
        let eq = if pointee.is_fat() {
            if check_meta
                && matches!(
                    pointee,
                    NativeRcPointee::Slice { .. } | NativeRcPointee::Str
                )
            {
                let a_id = self.bind_ident_or_temp(a_car, &mut prelude);
                let b_id = self.bind_ident_or_temp(b_car, &mut prelude);
                jsast::binary(
                    BinOp::And,
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(a_id.clone(), ptr::PTR),
                        jsast::member(b_id.clone(), ptr::PTR),
                    ),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(a_id, ptr::META),
                        jsast::member(b_id, ptr::META),
                    ),
                )
            } else {
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(a_car, ptr::PTR),
                    jsast::member(b_car, ptr::PTR),
                )
            }
        } else {
            jsast::binary(BinOp::StrictEq, a_car, b_car)
        };
        Ok(Lowered::Value(prelude, eq))
    }

    fn val_comes_from_ephemeral_downgrade(&self, mut v: ValueId) -> bool {
        for _ in 0..8 {
            let Some(def) = self.def_of(v) else {
                return false;
            };
            match &def.kind {
                OpKind::Copy(inner)
                | OpKind::Move(inner)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: inner,
                    ..
                } if *inner != v => v = *inner,
                OpKind::NativeRc(rc) => {
                    return rc.meta.ephemeral_weak
                        && matches!(rc.action, NativeRcAction::Downgrade { .. });
                }
                _ => return false,
            }
        }
        false
    }

    fn root_comes_from_ephemeral_downgrade(&self, root: &Root) -> bool {
        match root {
            Root::Value(v) => self.val_comes_from_ephemeral_downgrade(*v),
            Root::Cell(target) => {
                let mut saw_store = false;
                for block in &self.func.blocks {
                    for op in block.all_ops() {
                        match &op.kind {
                            OpKind::RawView {
                                root: Root::Cell(c),
                                ..
                            } if c == target => return false,
                            OpKind::CellStore { cell, v } if cell == target => {
                                saw_store = true;
                                if !self.val_comes_from_ephemeral_downgrade(*v) {
                                    return false;
                                }
                            }
                            _ => {}
                        }
                    }
                }
                saw_store
            }
        }
    }

    /// Inlines direct `OpKind::Drop` sites on `NativeRc`, `NativeWeak`, and `NullNiche`
    /// `Option<direct NativeRc / NativeWeak>`, avoiding `{ $b, $o }` slot allocation and
    /// `drop_in_place` wrapper calls.
    pub(super) fn try_lower_inline_native_rc_drop(
        &mut self,
        root: &Root,
        path: &[Proj],
    ) -> Res<Option<Lowered>> {
        if !self.heap().native_rc_enabled() {
            return Ok(None);
        }
        let Some(cur_ty) = self.place_ty_of(root, path) else {
            return Ok(None);
        };
        let (target_ty, nullable) = if self.heap().is_native_rc_ty(self.table, cur_ty)
            || self.heap().is_native_weak_ty(self.table, cur_ty)
        {
            (cur_ty, false)
        } else if let Some(inner_ty) = self.null_niche_option_inner_ty(cur_ty) {
            if !self.table.is_indirect(inner_ty)
                && (self.heap().is_native_rc_ty(self.table, inner_ty)
                    || self.heap().is_native_weak_ty(self.table, inner_ty))
            {
                (inner_ty, true)
            } else {
                return Ok(None);
            }
        } else {
            return Ok(None);
        };

        if let Some(pointee) = self.classify_weak_ty(target_ty) {
            if !nullable && path.is_empty() {
                if self.root_comes_from_ephemeral_downgrade(root) {
                    return Ok(Some(Lowered::Done(Vec::new())));
                }
                let ephemeral = find_ephemeral_ptr_eq_weak_ops_for_lowering(self.func, self.table);
                let is_elided = match root {
                    Root::Value(v) => ephemeral.elided_weak_vals.contains(v),
                    Root::Cell(c) => ephemeral.elided_weak_cells.contains(c),
                };
                if is_elided {
                    return Ok(Some(Lowered::Done(Vec::new())));
                }
            }
            let walk = self.walk_place(root, path)?;
            let raw_val = self.read_place(&walk.place);
            let mut stmts = Vec::new();
            let val_id = self.bind_ident_or_temp(raw_val, &mut stmts);
            let mut inner_stmts = Vec::new();
            let carrier = if !self.table.is_indirect(target_ty) {
                val_id.clone()
            } else {
                let field = rc_ptr_field_name(self.table, self.interns, target_ty);
                jsast::member(val_id.clone(), field)
            };
            let cell_expr = if pointee.is_fat() {
                jsast::member(carrier, ptr::PTR)
            } else {
                carrier
            };
            let is_intrusive = self
                .resolve_legacy_tier(Some(target_ty), &pointee)
                .is_intrusive();
            let c_id = self.bind_ident_or_temp(cell_expr, &mut inner_stmts);
            inner_stmts.extend(emit_native_weak_drop_stmts_for(c_id, is_intrusive));
            if nullable {
                stmts.push(jsast::if_(
                    jsast::binary(BinOp::StrictNe, val_id, jsast::null()),
                    inner_stmts,
                ));
            } else {
                stmts.extend(inner_stmts);
            }
            return Ok(Some(Lowered::Done(stmts)));
        }

        let Some(pointee) = self.classify_rc_ty(target_ty) else {
            return Ok(None);
        };
        let dyn_noop = matches!(pointee, NativeRcPointee::Dyn)
            && dyn_pointee_is_noop_drop(self.table, self.plans.heap, target_ty);
        // Keep droppable slice loops out of inline drop sites to avoid duplicating loops;
        // their canonical `DropGlue(Rc<[U]>)` handles the element drop loop compactly.
        match &pointee {
            NativeRcPointee::Slice { elem_ty, .. }
                if !matches!(
                    resolve_native_rc_drop_glue_inner(self.table, self.plans, *elem_ty),
                    NativeRcDropGlue::Noop
                ) =>
            {
                return Ok(None);
            }
            NativeRcPointee::Sized { ty, .. }
                if matches!(
                    resolve_native_rc_drop_glue_inner(self.table, self.plans, *ty),
                    NativeRcDropGlue::Unavailable
                ) =>
            {
                return Ok(None);
            }
            NativeRcPointee::Dyn if self.plans.track_panic_unwind && !dyn_noop => {
                return Ok(None);
            }
            _ => {}
        }

        let walk = self.walk_place(root, path)?;
        let raw_val = self.read_place(&walk.place);
        let mut stmts = Vec::new();
        let val_id = self.bind_ident_or_temp(raw_val, &mut stmts);
        let mut inner_stmts = Vec::new();
        let carrier = if !self.table.is_indirect(target_ty) {
            val_id.clone()
        } else {
            let field = rc_ptr_field_name(self.table, self.interns, target_ty);
            let (b_car, car_id) = self.temp(jsast::member(val_id.clone(), field));
            inner_stmts.push(b_car);
            car_id
        };
        let c_id = if pointee.is_fat() {
            let (b_c, c_id) = self.temp(jsast::member(carrier.clone(), ptr::PTR));
            inner_stmts.push(b_c);
            c_id
        } else {
            carrier.clone()
        };
        let table = self.table;
        let plans = self.plans;
        let count_observed = plans.heap.native_rc_is_count_observed(target_ty);
        let is_intrusive = matches!(
            &pointee,
            NativeRcPointee::Sized {
                ty,
                field_keys: Some(_),
                ..
            } if is_intrusive_native_rc_pointee_in_plans(table, plans, *ty)
        );
        let drop_opts = NativeRcDropOptions {
            is_intrusive,
            count_observed,
            drop_is_noop: dyn_noop,
        };
        let large_intrusive_gc_clear = count_observed
            && is_intrusive
            && matches!(
                &pointee,
                NativeRcPointee::Sized {
                    field_keys: Some(_),
                    gc_field_keys,
                    ..
                } if gc_field_keys.len() > INTRUSIVE_INLINE_GC_CLEAR_LIMIT
            );
        let drop_stmts = if large_intrusive_gc_clear {
            if let Some((rc_glue, pass_by_value)) = self.resolve_canonical_rc_drop_glue(target_ty) {
                let arg = if !self.table.is_indirect(target_ty) && !pass_by_value {
                    ptr::slot(jsast::array(vec![val_id.clone()]), jsast::num(0))
                } else {
                    val_id.clone()
                };
                let mut stmts = Vec::new();
                if dynamic_witness::enabled() {
                    stmts.push(rc_shadow_live_cell(
                        &c_id,
                        "rc_drop pre-decrement count invariant violated",
                    ));
                }
                stmts.push(jsast::if_else(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(c_id.clone(), RC_STRONG),
                        jsast::num(1),
                    ),
                    vec![jsast::expr_stmt(jsast::call(jsast::id(rc_glue), vec![arg]))],
                    vec![jsast::expr_stmt(native_rc_cell_dec_strong(c_id))],
                ));
                stmts
            } else {
                let Some(stmts) = build_native_rc_drop_stmts_with_options(
                    table,
                    plans,
                    pointee,
                    drop_opts,
                    (&carrier, &c_id),
                    &mut || self.alloc_temp(),
                ) else {
                    return Ok(None);
                };
                stmts
            }
        } else {
            let Some(stmts) = build_native_rc_drop_stmts_with_options(
                table,
                plans,
                pointee,
                drop_opts,
                (&carrier, &c_id),
                &mut || self.alloc_temp(),
            ) else {
                return Ok(None);
            };
            stmts
        };
        inner_stmts.extend(drop_stmts);
        if nullable {
            stmts.push(jsast::if_(
                jsast::binary(BinOp::StrictNe, val_id, jsast::null()),
                inner_stmts,
            ));
        } else {
            stmts.extend(inner_stmts);
        }
        Ok(Some(Lowered::Done(stmts)))
    }

    /// Resolves the canonical `DropGlue(Rc<T>)` callee name and calling convention
    /// (`pass_by_value`) for compact cold-path delegation on large intrusive `NativeRc` structs.
    ///
    /// Fails closed (`None`) when `DropGlue(Rc<T>)` is absent from `plans.drop_glue`, equals the
    /// function currently being lowered (preventing self-recursion), or records an incompatible ABI
    /// in `plans.items`. Tolerates cross-CGU `TypeId`s (`*mut Rc<T>` or `()` absent from the
    /// caller CGU's `self.table`) and undecoded ThinLTO summary entries (`arguments` empty), since
    /// `BodySemantic::DropGlue` is excluded from `abi_flat` and always has canonical ABI
    /// `fn(*mut Rc<T>)`.
    fn resolve_canonical_rc_drop_glue(&self, rc_ty: TypeId) -> Option<(String, bool)> {
        let glue = self.plans.drop_glue.get(&rc_ty)?;
        if glue.as_str() == self.summary.key.link_name.as_str() {
            return None;
        }
        if let Some(entry) = self.plans.items.values().find(|e| e.name == *glue) {
            if entry.caller_location || entry.params.is_some_and(|p| p != 1) {
                return None;
            }
            if let Some(res) = entry.result {
                if self.table.get(res).is_some() && !self.table.is_zst(res) {
                    return None;
                }
            }
            return match entry.arguments.as_slice() {
                [arg0] if *arg0 == rc_ty => Some((glue.clone(), true)),
                [arg0] => {
                    if self.table.get(*arg0).is_some()
                        && value::pointee_of(self.table, *arg0) != Some(rc_ty)
                    {
                        return None;
                    }
                    Some((glue.clone(), false))
                }
                [] => Some((glue.clone(), false)),
                _ => None,
            };
        }
        Some((glue.clone(), false))
    }

    fn place_ty_of(&self, root: &Root, path: &[Proj]) -> Option<TypeId> {
        let mut cur_ty = self.func.root_ty(*root)?;
        for proj in path {
            match proj {
                Proj::Deref => cur_ty = value::pointee_of(self.table, cur_ty)?,
                Proj::Field { ty, .. } => cur_ty = *ty,
                Proj::Downcast { .. } | Proj::Subslice { .. } => {}
                Proj::Index(_) | Proj::ConstantIndex { .. } => {
                    let Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) =
                        self.table.get(self.table.peeled(cur_ty)).map(|d| &d.kind)
                    else {
                        return None;
                    };
                    cur_ty = *element;
                }
            }
        }
        Some(cur_ty)
    }

    fn null_niche_option_inner_ty(&self, ty: TypeId) -> Option<TypeId> {
        if self.table.peeled(ty) != ty || self.table.is_indirect(ty) {
            return None;
        }
        let desc = self.table.get(ty)?;
        if desc.boundary_kind() != BoundaryKind::Option || desc.layout.has_own_drop() {
            return None;
        }
        let EnumRepr::Specialized(SpecializedEnumRepr::NullNiche {
            none_variant,
            some_variant,
        }) = self.table.enum_repr(ty)?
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::js::{ItemSummary, Plan};
    use crate::opts::Profile;
    use mires_jir_ssa::repr::{Func, RBlock, RTerm};
    use mires_object::index_vec::IndexVec;
    use mires_object::item::JsName;
    use mires_object::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature};

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "exercises elided and WeakMap-tracked NativeRc/NativeWeak raw-ptr lowering across Sized, ZST, Slice, Str, and Dyn in Node"
    )]
    fn emit_live_and_weak_raw_ptr_elides_rc_raw_map_when_unneeded_and_keeps_when_needed() {
        let interns = Interns::default();
        let table = TypeTable::new();
        let func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 901,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: Vec::new(),
                result: TypeId(0),
                abi: AbiSignature::default(),
            },
            values: IndexVec::new(),
            cells: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: Vec::new(),
                plain_ops: Vec::new(),
                term: RTerm::Return(None),
            }]),
        };
        let plan = Plan::default();
        let summary = ItemSummary::synthetic_available(JsName::from("f"), None);
        let opts = crate::opts::Opts::default()
            .with_optimizer(crate::opts::OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        let mut cx = JsCx::new(&func, &plan, &table, &interns, &opts, &summary, None);

        let render = |cx: &mut JsCx<'_>,
                      fn_name: &str,
                      weak: bool,
                      pointee: NativeRcPointee,
                      needs_raw_map: bool|
         -> String {
            let temps_before = cx.state.temps.len();
            let mut body_stmts = Vec::new();
            let tier = NativeRcTier::Counted {
                count_observed: true,
                needs_raw_map,
            };
            let out = if weak {
                cx.emit_weak_cell_to_raw_ptr(pointee, jsast::id("c"), tier, &mut body_stmts)
            } else {
                cx.emit_live_cell_to_raw_ptr(pointee, jsast::id("c"), tier, &mut body_stmts)
            }
            .expect("raw ptr lowering succeeds");
            body_stmts.push(jsast::ret(out));
            let mut stmts: Vec<Stmt> = cx.state.temps[temps_before..]
                .iter()
                .map(|name| jsast::let_uninit(name.as_str()))
                .collect();
            stmts.extend(body_stmts);
            jsast::stmt_to_string(&jsast::function(fn_name, vec!["c".to_owned()], stmts))
        };

        let ind_pt = NativeRcPointee::Sized {
            ty: TypeId(1),
            indirect: true,
            zst: false,
            field_keys: None,
            gc_field_keys: Vec::new(),
        };
        let dir_pt = NativeRcPointee::Sized {
            ty: TypeId(2),
            indirect: false,
            zst: false,
            field_keys: None,
            gc_field_keys: Vec::new(),
        };
        let zst_ind_pt = NativeRcPointee::Sized {
            ty: TypeId(3),
            indirect: true,
            zst: true,
            field_keys: None,
            gc_field_keys: Vec::new(),
        };
        let zst_dir_pt = NativeRcPointee::Sized {
            ty: TypeId(4),
            indirect: false,
            zst: true,
            field_keys: None,
            gc_field_keys: Vec::new(),
        };
        let slice_pt = NativeRcPointee::Slice {
            elem_ty: TypeId(2),
            elem_zst: false,
            elem_indirect: false,
            elem_ta: Some(TypedArrayKind::U8),
            elem_utf16_str: false,
        };
        let zst_slice_pt = NativeRcPointee::Slice {
            elem_ty: TypeId(3),
            elem_zst: true,
            elem_indirect: false,
            elem_ta: None,
            elem_utf16_str: false,
        };

        let mut elided_node_fns = String::new();
        let mut tracked_node_fns = String::new();
        for (name, weak, pt) in [
            ("live_ind", false, ind_pt.clone()),
            ("live_dir", false, dir_pt),
            ("live_zst_ind", false, zst_ind_pt.clone()),
            ("live_zst_dir", false, zst_dir_pt.clone()),
            ("live_slice", false, slice_pt.clone()),
            ("live_zst_slice", false, zst_slice_pt.clone()),
            ("live_str", false, NativeRcPointee::Str),
            ("live_dyn", false, NativeRcPointee::Dyn),
            ("weak_ind", true, ind_pt),
            ("weak_zst_ind", true, zst_ind_pt),
            ("weak_zst_dir", true, zst_dir_pt),
            ("weak_slice", true, slice_pt),
            ("weak_zst_slice", true, zst_slice_pt),
            ("weak_str", true, NativeRcPointee::Str),
            ("weak_dyn", true, NativeRcPointee::Dyn),
        ] {
            let elided = render(&mut cx, &format!("{name}_elided"), weak, pt.clone(), false);
            let tracked = render(&mut cx, &format!("{name}_tracked"), weak, pt.clone(), true);
            assert!(
                !elided.contains("rc_raw_map"),
                "{name}_elided must NOT call rc_raw_map:\n{elided}"
            );
            if !matches!(
                pt,
                NativeRcPointee::Sized {
                    indirect: false,
                    zst: false,
                    ..
                }
            ) {
                assert!(
                    tracked.contains("rc_raw_map") && tracked.contains(".set("),
                    "{name}_tracked must register in rc_raw_map:\n{tracked}"
                );
            }
            elided_node_fns.push_str(&elided);
            elided_node_fns.push('\n');
            tracked_node_fns.push_str(&tracked);
            tracked_node_fns.push('\n');
        }

        // Execute elided raw-ptr conversions in Node (with NO `rc_raw_map` on `__rt`!) to verify
        // exact pointer values, ZST `$rp` sentinel identity, `Str` UTF-8 materialization, `Dyn`
        // direct/indirect/ZST dispatch, coerced ZST slice `$v: undefined`, non-decrementing strong
        // count (for `into_raw`), and frozen dead-Weak handling.
        let elided_script = format!(
            "'use strict';\n\
             const assert = require('node:assert/strict');\n\
             const __rt = {{\n\
               bstr_bytes_mut(s) {{\n\
                 const b = new Uint8Array(s.length);\n\
                 for (let i = 0; i < s.length; i++) b[i] = s.charCodeAt(i);\n\
                 return {{ $b: b, $o: 0, $l: b.length }};\n\
               }},\n\
             }};\n\
             {elided_node_fns}\n\
             const payload = {{ x: 42 }};\n\
             const cInd = {{ $rc: 1, $wc: 1, $v: payload }};\n\
             const pInd = live_ind_elided(cInd);\n\
             assert.strictEqual(pInd.$b, cInd);\n\
             assert.strictEqual(pInd.$o, '$v');\n\
             assert.strictEqual(pInd.$f, undefined);\n\
             assert.strictEqual(pInd.$b[pInd.$o], payload);\n\
             assert.strictEqual(weak_ind_elided(cInd), pInd, 'Weak::as_ptr must match Rc::as_ptr for indirect payload');\n\
             assert.strictEqual(cInd.$rc, 1, 'into_raw/as_ptr must never decrement $rc');\n\
             const cDir = {{ $rc: 1, $wc: 1, $v: 99 }};\n\
             const sDir = live_dir_elided(cDir);\n\
             assert.strictEqual(sDir.$b[sDir.$o], 99);\n\
             const cZst1 = {{ $rc: 1, $wc: 1, $v: undefined }};\n\
             const cZst2 = {{ $rc: 1, $wc: 1, $v: undefined }};\n\
             const pZ1a = live_zst_ind_elided(cZst1);\n\
             const pZ1b = live_zst_ind_elided(cZst1);\n\
             const pZ2 = live_zst_ind_elided(cZst2);\n\
             assert.strictEqual(typeof pZ1a, 'object');\n\
             assert.notStrictEqual(pZ1a, null);\n\
             assert.strictEqual(pZ1a, pZ1b, 'same ZST cell must reuse stable $rp sentinel');\n\
             assert.notStrictEqual(pZ1a, pZ2, 'distinct ZST cells must have distinct raw pointers');\n\
             assert.strictEqual(weak_zst_ind_elided(cZst1), pZ1a, 'Weak::as_ptr must match Arc::as_ptr for ZST');\n\
             const cZstDir = {{ $rc: 1, $wc: 1, $v: undefined }};\n\
             const pZd = live_zst_dir_elided(cZstDir);\n\
             assert.strictEqual(typeof pZd, 'object');\n\
             assert.strictEqual(weak_zst_dir_elided(cZstDir), pZd);\n\
             const buf = new Uint8Array([1, 2, 3]);\n\
             const cSl = {{ $p: {{ $rc: 1, $wc: 1, $v: buf }}, $m: 3 }};\n\
             const sl = live_slice_elided(cSl);\n\
             assert.strictEqual(sl.$b, buf);\n\
             assert.strictEqual(sl.$o, 0);\n\
             assert.strictEqual(sl.$l, 3);\n\
             const cEmptyTypedSl = {{ $p: {{ $rc: 1, $wc: 1, $v: undefined }}, $m: 0 }};\n\
             const slTyped1 = live_slice_elided(cEmptyTypedSl);\n\
             const slTyped2 = weak_slice_elided(cEmptyTypedSl);\n\
             assert.ok(slTyped1.$b instanceof Uint8Array && slTyped1.$b.length === 0, 'empty typed-array slice sentinel must use matching TypedArray');\n\
             assert.strictEqual(slTyped1.$b, slTyped2.$b);\n\
             const cZstSl = {{ $p: {{ $rc: 1, $wc: 1, $v: undefined }}, $m: 3 }};\n\
             const slZst1 = live_zst_slice_elided(cZstSl);\n\
             const slZst2 = weak_zst_slice_elided(cZstSl);\n\
             assert.ok(Array.isArray(slZst1.$b), 'coerced ZST slice with $v: undefined must materialize array sentinel');\n\
             assert.strictEqual(slZst1.$b, slZst2.$b);\n\
             const cStr = {{ $p: {{ $rc: 1, $wc: 1, $v: 'hi' }}, $m: 2 }};\n\
             const st = live_str_elided(cStr);\n\
             assert.ok(st.$b instanceof Uint8Array);\n\
             assert.strictEqual(st.$b[0], 104);\n\
             assert.strictEqual(st.$l, 2);\n\
             const vtDir = {{ $r: 1 }};\n\
             const vtInd = {{}};\n\
             const dDir = live_dyn_elided({{ $p: cDir, $m: vtDir }});\n\
             assert.strictEqual(dDir.$p.$b[dDir.$p.$o], 99);\n\
             assert.strictEqual(dDir.$m, vtDir);\n\
             const dInd = live_dyn_elided({{ $p: cInd, $m: vtInd }});\n\
             assert.strictEqual(dInd.$p, payload);\n\
             assert.strictEqual(dInd.$m, vtInd);\n\
             const dZst = live_dyn_elided({{ $p: cZst1, $m: vtInd }});\n\
             assert.strictEqual(dZst.$p, pZ1a, 'Dyn ZST live raw ptr must share concrete $rp sentinel');\n\
             assert.strictEqual(weak_dyn_elided({{ $p: cZst1, $m: vtInd }}).$p, pZ1a);\n\
             const deadWk = {{ $rc: 0, $wc: 1, $v: undefined }};\n\
             const p1 = weak_ind_elided(deadWk);\n\
             const p2 = weak_ind_elided(deadWk);\n\
             assert.strictEqual(p1, p2, 'dead Weak must keep stable $rp sentinel identity');\n\
             const frozenDead = Object.freeze({{ $rc: 0, $wc: 0, $v: undefined }});\n\
             assert.strictEqual(weak_ind_elided(frozenDead), 4294967295);\n\
             assert.strictEqual(weak_zst_ind_elided(frozenDead), 4294967295);\n\
             assert.strictEqual(weak_zst_dir_elided(frozenDead), 4294967295);\n\
             assert.strictEqual(weak_dyn_elided({{ $p: frozenDead, $m: vtInd }}).$p, 4294967295);\n\
             assert.strictEqual(weak_dyn_elided({{ $p: frozenDead, $m: vtDir }}).$p, 4294967295);\n"
        );
        let out = test_node::run(test_node::Node::Stdin(&elided_script)).expect("node");
        assert!(
            out.status.success(),
            "elided NativeRc raw-ptr Node test failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );

        // Execute tracked raw-ptr conversions against a REAL JS `WeakMap` to verify that ZST
        // `Sized` (`indirect: true` and `indirect: false`), `Dyn` over ZST, coerced ZST `Slice`,
        // and frozen dead `Weak<dyn Trait>` never pass `undefined` to `WeakMap.prototype.set`.
        let tracked_script = format!(
            "'use strict';\n\
             const assert = require('node:assert/strict');\n\
             const rawMap = new WeakMap();\n\
             const __rt = {{\n\
               rc_raw_map() {{ return rawMap; }},\n\
               bstr_bytes_mut(s) {{\n\
                 const b = new Uint8Array(s.length);\n\
                 for (let i = 0; i < s.length; i++) b[i] = s.charCodeAt(i);\n\
                 return {{ $b: b, $o: 0, $l: b.length }};\n\
               }},\n\
             }};\n\
             {tracked_node_fns}\n\
             const vtInd = {{}};\n\
             const indObj = {{ id: 7 }};\n\
             const cIndTr = {{ $rc: 1, $wc: 1, $v: indObj }};\n\
             const pIndTr = live_ind_tracked(cIndTr);\n\
             assert.strictEqual(pIndTr.$b[pIndTr.$o], indObj);\n\
             assert.strictEqual(rawMap.get(pIndTr), cIndTr);\n\
             assert.strictEqual(rawMap.get(indObj), cIndTr);\n\
             assert.strictEqual(weak_ind_tracked(cIndTr), pIndTr);\n\
             const deadIndTr = {{ $rc: 0, $wc: 1, $v: undefined }};\n\
             const pDeadIndTr = weak_ind_tracked(deadIndTr);\n\
             assert.strictEqual(rawMap.get(pDeadIndTr), deadIndTr);\n\
             const cZstInd = {{ $rc: 1, $wc: 1, $v: undefined }};\n\
             const kZstInd = live_zst_ind_tracked(cZstInd);\n\
             assert.strictEqual(rawMap.get(kZstInd), cZstInd);\n\
             assert.strictEqual(weak_zst_ind_tracked(cZstInd), kZstInd);\n\
             const cZstDir = {{ $rc: 1, $wc: 1, $v: undefined }};\n\
             const kZstDir = live_zst_dir_tracked(cZstDir);\n\
             assert.strictEqual(rawMap.get(kZstDir), cZstDir);\n\
             assert.strictEqual(weak_zst_dir_tracked(cZstDir), kZstDir);\n\
             const cZstDyn = {{ $rc: 1, $wc: 1, $v: undefined }};\n\
             const dZst = live_dyn_tracked({{ $p: cZstDyn, $m: vtInd }});\n\
             assert.strictEqual(rawMap.get(dZst.$p), cZstDyn);\n\
             assert.strictEqual(weak_dyn_tracked({{ $p: cZstDyn, $m: vtInd }}).$p, dZst.$p);\n\
             const cZstSl = {{ $rc: 1, $wc: 1, $v: undefined }};\n\
             const slZst = live_slice_tracked({{ $p: cZstSl, $m: 3 }});\n\
             assert.strictEqual(rawMap.get(slZst.$b), cZstSl);\n\
             assert.strictEqual(weak_slice_tracked({{ $p: cZstSl, $m: 3 }}).$b, slZst.$b);\n\
             const frozenDead = Object.freeze({{ $rc: 0, $wc: 0, $v: undefined }});\n\
             assert.strictEqual(weak_dyn_tracked({{ $p: frozenDead, $m: vtInd }}).$p, 4294967295);\n"
        );
        let out_tracked = test_node::run(test_node::Node::Stdin(&tracked_script)).expect("node");
        assert!(
            out_tracked.status.success(),
            "tracked NativeRc raw-ptr Node test failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out_tracked.stdout),
            String::from_utf8_lossy(&out_tracked.stderr),
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end Node execution tests for ephemeral Rc::ptr_eq $wc elision and rcfree Rc<dyn Trait>"
    )]
    fn node_exec_ephemeral_ptr_eq_and_rcfree_rc_dyn_trait() {
        use crate::analysis::byte_views::ByteViewPlan;
        use crate::analysis::heap::HeapPlan;
        use crate::lower::js::host::{DropGlueIndex, ItemEntry, ItemIndex};
        use crate::lower::js::unsize::VtableIndex;
        use crate::lower::{CommittedReprBundle, LowerInput, WholeProgramPlans};
        use crate::plan::rc_cell::{RcCellInlineOp, RcPayloadKind};
        use mires_jir_ssa::repr::{FuncBuilder, OpKind, RCallee, Root};
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{
            Body, BodySemantic, CallSemantic, CastKind, FnBody, StandardOperation,
        };
        use mires_object::jir::types::{
            AdtKind, DropKind, FieldDescriptor, FieldKey, HeapAllocator, IntFacts, IntWidth,
            JsFacts, JsShape, LayoutFacts, LayoutShape, NominalAbi, PinnedBoundary, PointerForm,
            StructCandidate, StructMeta, TypeDescriptor, TypeKind,
        };
        use std::collections::BTreeMap;
        use std::num::NonZeroU64;

        let mut interns = Interns::new();
        let nz1 = NonZeroU64::new(1).unwrap();
        let nz4 = NonZeroU64::new(4).unwrap();
        let nz8 = NonZeroU64::new(8).unwrap();
        const O: OriginId = OriginId(0);

        let unit_ty = TypeId(1);
        let bool_ty = TypeId(2);
        let u32_ty = TypeId(3);
        let conc_ty = TypeId(4);
        let dyn_sub_ty = TypeId(5);
        let dyn_super_ty = TypeId(6);
        let rc_conc_ty = TypeId(7);
        let rc_dyn_sub_ty = TypeId(8);
        let rc_dyn_super_ty = TypeId(9);
        let weak_dyn_sub_ty = TypeId(10);
        let ref_rc_dyn_sub_ty = TypeId(11);
        let ref_rc_dyn_super_ty = TypeId(12);
        let ref_weak_dyn_sub_ty = TypeId(13);
        let mut_weak_dyn_sub_ty = TypeId(14);
        let ref_dyn_super_ty = TypeId(15);
        let mut_rc_dyn_super_ty = TypeId(16);

        let trait_sub = DefinitionId {
            crate_id: 7,
            local_hash: 100,
        };
        let trait_super = DefinitionId {
            crate_id: 7,
            local_hash: 101,
        };

        let s_conc = interns.intern_str("Handler");
        let s_val = interns.intern_str("val");
        let s_rc = interns.intern_str("Rc");
        let s_weak = interns.intern_str("Weak");
        let s_rc_new = interns.intern_str("rc_conc_new");
        let s_rc_sub_clone = interns.intern_str("rc_dyn_sub_clone");
        let s_rc_super_deref = interns.intern_str("rc_dyn_super_deref");
        let s_rc_super_drop = interns.intern_str("rc_dyn_super_drop");
        let s_downgrade = interns.intern_str("mires_rc_downgrade_dyn");
        let s_weak_ptr_eq = interns.intern_str("mires_weak_ptr_eq_dyn");
        let s_weak_drop = interns.intern_str("mires_weak_drop_dyn");
        let s_side = interns.intern_str("side_effect");

        interns.types.insert(TypeDescriptor {
            id: unit_ty,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(unit_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: bool_ty,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, nz1),
            js: JsFacts::plain(bool_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(u32_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: conc_ty,
            name: Some(s_conc),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: 20,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_conc,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_val),
                        ty: u32_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(conc_ty)
            },
        });
        for (dty, principal) in [(dyn_sub_ty, trait_sub), (dyn_super_ty, trait_super)] {
            interns.types.insert(TypeDescriptor {
                id: dty,
                name: None,
                kind: TypeKind::Dynamic {
                    principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                        principal,
                    )),
                    auto: Vec::new(),
                },
                layout: LayoutFacts {
                    shape: LayoutShape::Unsized {
                        prefix_size: 0,
                        align: nz1,
                    },
                    drop: DropKind::None,
                },
                js: JsFacts {
                    is_indirect: true,
                    needs_clone: true,
                    ..JsFacts::plain(dty)
                },
            });
        }
        let global_ty = TypeId(17);
        let inner_dyn_sub_ty = TypeId(18);
        let ptr_inner_dyn_sub_ty = TypeId(19);
        let s_global = interns.intern_str("Global");
        let s_inner = interns.intern_str("RcInner");
        let s_strong = interns.intern_str("strong");
        let s_weak_f = interns.intern_str("weak");
        let s_ptr = interns.intern_str("ptr");
        let s_alloc = interns.intern_str("alloc");
        interns.types.insert(TypeDescriptor {
            id: global_ty,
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
            js: JsFacts::plain(global_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: inner_dyn_sub_ty,
            name: Some(s_inner),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 2,
                },
                args: vec![dyn_sub_ty],
                abi: NominalAbi::C,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_inner,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_strong),
                            ty: u32_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_weak_f),
                            ty: u32_ty,
                            offset: 4,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_val),
                            ty: dyn_sub_ty,
                            offset: 8,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::unsized_layout(8, nz4),
            js: JsFacts::plain(inner_dyn_sub_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: ptr_inner_dyn_sub_ty,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: inner_dyn_sub_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, nz4),
            js: JsFacts::plain(ptr_inner_dyn_sub_ty),
        });
        for (rty, hash, arg_ty) in [
            (rc_conc_ty, 30u64, conc_ty),
            (rc_dyn_sub_ty, 31u64, dyn_sub_ty),
            (rc_dyn_super_ty, 32u64, dyn_super_ty),
        ] {
            interns.types.insert(TypeDescriptor {
                id: rty,
                name: Some(s_rc),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: hash,
                    },
                    args: vec![arg_ty, global_ty],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_rc,
                        fields: IndexVec::from(vec![
                            FieldDescriptor {
                                key: FieldKey::Name(s_ptr),
                                ty: ptr_inner_dyn_sub_ty,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(s_alloc),
                                ty: global_ty,
                                offset: 8,
                            },
                        ]),
                        meta: StructMeta {
                            candidate: StructCandidate::Rc(HeapAllocator::Global),
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(8, nz8).with_drop(DropKind::Own),
                js: JsFacts {
                    is_indirect: true,
                    needs_clone: true,
                    ..JsFacts::plain(rty)
                },
            });
        }
        interns.types.insert(TypeDescriptor {
            id: weak_dyn_sub_ty,
            name: Some(s_weak),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 33,
                },
                args: vec![dyn_sub_ty, global_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_weak,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_ptr),
                            ty: ptr_inner_dyn_sub_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_alloc),
                            ty: global_ty,
                            offset: 8,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, nz8).with_drop(DropKind::Own),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(weak_dyn_sub_ty)
            },
        });
        for (id, pointee, mutable, pf) in [
            (ref_rc_dyn_sub_ty, rc_dyn_sub_ty, false, PointerForm::Thin),
            (
                ref_rc_dyn_super_ty,
                rc_dyn_super_ty,
                false,
                PointerForm::Thin,
            ),
            (
                mut_rc_dyn_super_ty,
                rc_dyn_super_ty,
                true,
                PointerForm::Thin,
            ),
            (
                ref_weak_dyn_sub_ty,
                weak_dyn_sub_ty,
                false,
                PointerForm::Thin,
            ),
            (
                mut_weak_dyn_sub_ty,
                weak_dyn_sub_ty,
                true,
                PointerForm::Thin,
            ),
            (ref_dyn_super_ty, dyn_super_ty, false, PointerForm::FatDyn),
        ] {
            interns.types.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Reference { pointee, mutable },
                layout: LayoutFacts::sized(
                    if matches!(pf, PointerForm::FatDyn) {
                        8
                    } else {
                        4
                    },
                    nz4,
                ),
                js: JsFacts {
                    shape: JsShape::Pointer(pf),
                    ..JsFacts::plain(id)
                },
            });
        }

        let mk_item = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 7,
                local_hash: h,
            },
            instantiation: 0,
        };
        let opts = crate::opts::Opts::default()
            .with_optimizer(crate::opts::OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        let drop_glue = DropGlueIndex::new();

        // --- Part 1: Tier-2 ephemeral `Rc::ptr_eq` on `Rc<dyn Sub>` elides `$wc` ---
        let build_ptr_eq_fn = |hash: u64, with_intervening_call: bool| -> Func {
            let mut b = FuncBuilder::new(
                mk_item(hash),
                Signature {
                    arguments: vec![ref_rc_dyn_sub_ty, ref_rc_dyn_sub_ty],
                    result: bool_ty,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let pa = b.param(ref_rc_dyn_sub_ty, O);
            let pb = b.param(ref_rc_dyn_sub_ty, O);
            let wa = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(601),
                        link_name: s_downgrade,
                    },
                    args: vec![pa],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcDowngrade),
                },
                weak_dyn_sub_ty,
                O,
            );
            let wb = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(601),
                        link_name: s_downgrade,
                    },
                    args: vec![pb],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcDowngrade),
                },
                weak_dyn_sub_ty,
                O,
            );
            let rwa = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(wa),
                    path: Vec::new(),
                    mutable: false,
                },
                ref_weak_dyn_sub_ty,
                O,
            );
            let rwb = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(wb),
                    path: Vec::new(),
                    mutable: false,
                },
                ref_weak_dyn_sub_ty,
                O,
            );
            let eq = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(602),
                        link_name: s_weak_ptr_eq,
                    },
                    args: vec![rwa, rwb],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeWeakPtrEq),
                },
                bool_ty,
                O,
            );
            if with_intervening_call {
                b.effect(
                    e,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_item(699),
                            link_name: s_side,
                        },
                        args: Vec::new(),
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    O,
                );
            }
            let mwa = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(wa),
                    path: Vec::new(),
                    mutable: true,
                },
                mut_weak_dyn_sub_ty,
                O,
            );
            let mwb = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(wb),
                    path: Vec::new(),
                    mutable: true,
                },
                mut_weak_dyn_sub_ty,
                O,
            );
            b.effect(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(603),
                        link_name: s_weak_drop,
                    },
                    args: vec![mwa],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeWeakDrop),
                },
                O,
            );
            b.effect(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(603),
                        link_name: s_weak_drop,
                    },
                    args: vec![mwb],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeWeakDrop),
                },
                O,
            );
            b.terminate(e, RTerm::Return(Some(eq)));
            b.finish()
        };

        let f_ptr_eq_elided = build_ptr_eq_fn(701, false);
        let f_ptr_eq_kept = build_ptr_eq_fn(702, true);

        let heap_tier2 = HeapPlan::test_unregistered().with_native_rc(true);
        let empty_items = ItemIndex::new();
        let empty_vtables = VtableIndex::new();
        let plans_tier2 = WholeProgramPlans {
            items: &empty_items,
            drop_glue: &drop_glue,
            vtables: &empty_vtables,
            byte_views: ByteViewPlan::ProxyFreeElideScalar,
            heap: &heap_tier2,
            track_panic_unwind: false,
            ..WholeProgramPlans::default()
        };

        let lower_one = |name: &str, func: &Func, plans: &WholeProgramPlans<'_>| -> String {
            let body = Body::Function(FnBody {
                item: func.item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            });
            let summary = ItemSummary::synthetic_available(JsName::from(name), None);
            let js_name = JsName::new(name.to_owned());
            let input = LowerInput {
                name: &js_name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                str_repr: crate::lower::StrWireRepr::Bytes,
                origin_object: None,
                plans,
                ascii: None,
            };
            let verified = func
                .clone()
                .into_verified::<crate::jir::repr::AnyStage>(input.table)
                .expect("valid func");
            let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lower");
            jsast::stmt_to_string(&lowered.decl)
        };

        let js_ptr_eq_elided = lower_one("ptr_eq_elided", &f_ptr_eq_elided, &plans_tier2);
        let js_ptr_eq_kept = lower_one("ptr_eq_kept", &f_ptr_eq_kept, &plans_tier2);
        assert!(
            !js_ptr_eq_elided.contains("$wc"),
            "ephemeral Rc::ptr_eq must emit ZERO $wc mutations:\n{js_ptr_eq_elided}"
        );
        assert!(
            js_ptr_eq_kept.contains("$wc"),
            "non-elided downgrade across intervening call MUST retain $wc mutation:\n{js_ptr_eq_kept}"
        );

        // --- Part 2: `rcfree` `Rc<Handler>` -> `Rc<dyn Sub>` -> clone -> upcast `Rc<dyn Super>` -> deref -> virtual call -> drop ---
        let f_rcfree_dyn = {
            let mut b = FuncBuilder::new(
                mk_item(710),
                Signature {
                    arguments: vec![u32_ty, u32_ty],
                    result: u32_ty,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let p_val = b.param(u32_ty, O);
            let p_add = b.param(u32_ty, O);
            let h_val = b.op(
                e,
                OpKind::Aggregate {
                    ty: conc_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![p_val],
                },
                conc_ty,
                O,
            );
            let rc_c = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(801),
                        link_name: s_rc_new,
                    },
                    args: vec![h_val],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RcNew),
                },
                rc_conc_ty,
                O,
            );
            let rc_sub = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: rc_c,
                    from: rc_conc_ty,
                    to: rc_dyn_sub_ty,
                },
                rc_dyn_sub_ty,
                O,
            );
            let r_sub = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(rc_sub),
                    path: Vec::new(),
                    mutable: false,
                },
                ref_rc_dyn_sub_ty,
                O,
            );
            let rc_sub2 = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(802),
                        link_name: s_rc_sub_clone,
                    },
                    args: vec![r_sub],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RcClone),
                },
                rc_dyn_sub_ty,
                O,
            );
            let rc_super = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::DynUpcast { slot: Some(4) },
                    v: rc_sub2,
                    from: rc_dyn_sub_ty,
                    to: rc_dyn_super_ty,
                },
                rc_dyn_super_ty,
                O,
            );
            let r_super = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(rc_super),
                    path: Vec::new(),
                    mutable: false,
                },
                ref_rc_dyn_super_ty,
                O,
            );
            let d_super = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(803),
                        link_name: s_rc_super_deref,
                    },
                    args: vec![r_super],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RcDeref),
                },
                ref_dyn_super_ty,
                O,
            );
            let out = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Virtual {
                        receiver: dyn_super_ty,
                        slot: 3,
                    },
                    args: vec![d_super, p_add],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                u32_ty,
                O,
            );
            let m_super = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(rc_super),
                    path: Vec::new(),
                    mutable: true,
                },
                mut_rc_dyn_super_ty,
                O,
            );
            b.effect(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(804),
                        link_name: s_rc_super_drop,
                    },
                    args: vec![m_super],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RcDrop),
                },
                O,
            );
            b.terminate(e, RTerm::Return(Some(out)));
            b.finish()
        };

        let mut items_rcfree = ItemIndex::new();
        let mk_entry = |name: &str, arguments: Vec<TypeId>, result: TypeId| ItemEntry {
            name: name.to_owned(),
            params: Some(arguments.len()),
            result: Some(result),
            arguments,
            caller_location: false,
            caller_location_def: None,
            is_core: false,
            is_zst_closure_receiver: false,
            standard: None,
        };
        items_rcfree.insert(
            mk_item(801),
            mk_entry("rc_conc_new", vec![conc_ty], rc_conc_ty),
        );
        items_rcfree.insert(
            mk_item(802),
            mk_entry("rc_dyn_sub_clone", vec![ref_rc_dyn_sub_ty], rc_dyn_sub_ty),
        );
        items_rcfree.insert(
            mk_item(803),
            mk_entry(
                "rc_dyn_super_deref",
                vec![ref_rc_dyn_super_ty],
                ref_dyn_super_ty,
            ),
        );
        items_rcfree.insert(
            mk_item(804),
            mk_entry("rc_dyn_super_drop", vec![mut_rc_dyn_super_ty], unit_ty),
        );
        items_rcfree.insert(
            mk_item(805),
            mk_entry("rc_dyn_sub_drop", vec![ref_rc_dyn_sub_ty], unit_ty),
        );

        let mk_inline = |op: StandardOperation| RcCellInlineOp {
            op,
            payload_indirect: true,
            payload_zst: false,
            rc_payload: Some(RcPayloadKind::Sized {
                indirect: true,
                zst: false,
            }),
            rc_direct: false,
            guard_direct: false,
            lock_ok_repr: None,
        };
        let mut rc_cell_ops = BTreeMap::new();
        rc_cell_ops.insert(
            JsName::from("rc_conc_new"),
            mk_inline(StandardOperation::RcNew),
        );
        rc_cell_ops.insert(
            JsName::from("rc_dyn_sub_clone"),
            mk_inline(StandardOperation::RcClone),
        );
        rc_cell_ops.insert(
            JsName::from("rc_dyn_super_deref"),
            mk_inline(StandardOperation::RcDeref),
        );
        rc_cell_ops.insert(
            JsName::from("rc_dyn_super_drop"),
            mk_inline(StandardOperation::RcDrop),
        );
        rc_cell_ops.insert(
            JsName::from("rc_dyn_sub_drop"),
            mk_inline(StandardOperation::RcDrop),
        );

        let mut vtables_rcfree = VtableIndex::new();
        vtables_rcfree.insert(
            (
                conc_ty,
                Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    trait_sub,
                )),
            ),
            "VT_HANDLER_SUB".to_owned(),
        );

        let plans_rcfree = WholeProgramPlans {
            items: &items_rcfree,
            drop_glue: &drop_glue,
            vtables: &vtables_rcfree,
            byte_views: ByteViewPlan::ProxyFreeElideScalar,
            heap: &heap_tier2,
            repr: CommittedReprBundle {
                rc_cell_ops: Some(&rc_cell_ops),
                has_rc_cell: true,
                ..CommittedReprBundle::EMPTY
            },
            track_panic_unwind: false,
            ..WholeProgramPlans::default()
        };

        let js_rcfree_dyn = lower_one("run_rcfree_dyn", &f_rcfree_dyn, &plans_rcfree);
        assert!(
            !js_rcfree_dyn.contains("$rc") && !js_rcfree_dyn.contains("$wc"),
            "rcfree Rc<dyn Trait> must emit ZERO $rc/$wc refcount traffic:\n{js_rcfree_dyn}"
        );
        assert!(
            js_rcfree_dyn.contains("VT_HANDLER_SUB"),
            "rcfree CoerceUnsized must wire concrete vtable directly:\n{js_rcfree_dyn}"
        );

        let script = format!(
            "'use strict';\n\
             const assert = require('node:assert/strict');\n\
             let sideCalls = 0;\n\
             function side_effect() {{ sideCalls++; }}\n\
             const VT_HANDLER_SUPER = [null, 4, 4, (self, add) => (self.val + add) >>> 0];\n\
             const VT_HANDLER_SUB = [null, 4, 4, null, VT_HANDLER_SUPER];\n\
             {js_ptr_eq_elided}\n\
             {js_ptr_eq_kept}\n\
             {js_rcfree_dyn}\n\
             const c1 = {{ $rc: 1, $wc: 1, $v: {{ val: 10 }} }};\n\
             const c2 = {{ $rc: 1, $wc: 1, $v: {{ val: 10 }} }};\n\
             const r1a = {{ ptr: {{ $p: c1, $m: VT_HANDLER_SUB }} }};\n\
             const r1b = {{ ptr: {{ $p: c1, $m: VT_HANDLER_SUB }} }};\n\
             const r2  = {{ ptr: {{ $p: c2, $m: VT_HANDLER_SUB }} }};\n\
             assert.strictEqual(ptr_eq_elided(r1a, r1b), true);\n\
             assert.strictEqual(ptr_eq_elided(r1a, r2), false);\n\
             assert.strictEqual(c1.$wc, 1, 'elided ptr_eq must leave $wc untouched');\n\
             assert.strictEqual(c2.$wc, 1, 'elided ptr_eq must leave $wc untouched');\n\
             assert.strictEqual(ptr_eq_kept(r1a, r1b), true);\n\
             assert.strictEqual(sideCalls, 1);\n\
             assert.strictEqual(c1.$wc, 1, 'kept ptr_eq must balance $wc');\n\
             assert.strictEqual(run_rcfree_dyn(30, 12), 42);\n"
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node");
        assert!(
            out.status.success(),
            "Node ephemeral ptr_eq + rcfree Rc<dyn Trait> test failed:\nstdout: {}\nstderr: {}\n{js_ptr_eq_elided}\n{js_rcfree_dyn}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "builds synthetic JIR-R fixture testing per-monomorphized noop_drop_dyn_tys and rcfree NativeRcAsPtr lowering"
    )]
    fn dyn_pointee_noop_drop_uses_per_monomorphized_dyn_ty_and_rcfree_as_ptr_emits_bare_obj() {
        use crate::analysis::byte_views::ByteViewPlan;
        use crate::lower::js::host::{DropGlueIndex, ItemIndex};
        use crate::lower::js::unsize::VtableIndex;
        use crate::lower::{CommittedReprBundle, LowerInput, WholeProgramPlans};
        use mires_jir_ssa::repr::{FuncBuilder, OpKind, RCallee, RTerm};
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::interns::Interns;
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{
            AbiSignature, Body, BodySemantic, CallSemantic, DefinitionId, FnBody, ItemId,
            Signature, StandardOperation,
        };
        use mires_object::jir::types::{
            AdtKind, DropKind, FieldDescriptor, FieldKey, HeapAllocator, IntWidth, JsFacts,
            JsShape, LayoutFacts, NominalAbi, PinnedBoundary, PointerForm, StructCandidate,
            StructMeta, TypeDescriptor, TypeId, TypeKind,
        };
        use std::collections::{BTreeMap, BTreeSet};
        use std::num::NonZeroU64;

        let mut interns = Interns::new();
        let nz4 = NonZeroU64::new(4).unwrap();
        let trait_def = DefinitionId {
            crate_id: 1,
            local_hash: 700,
        };
        let item_def = DefinitionId {
            crate_id: 2,
            local_hash: 701,
        };
        let rc_def = DefinitionId {
            crate_id: 1,
            local_hash: 702,
        };

        let u32_ty = TypeId(1);
        let dyn_clean_ty = TypeId(2);
        let dyn_drop_ty = TypeId(3);
        let item_ty = TypeId(4);
        let rc_item_ty = TypeId(5);
        let ref_rc_item_ty = TypeId(6);
        let raw_item_ty = TypeId(7);

        let s_item = interns.intern_str("LayoutItem");
        let s_rc = interns.intern_str("Rc");
        let s_x = interns.intern_str("x");
        let s_as_ptr = interns.intern_str("mires_rc_as_ptr_item");

        interns.types.insert(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(u32_ty),
        });
        for tid in [dyn_clean_ty, dyn_drop_ty] {
            interns.types.insert(TypeDescriptor {
                id: tid,
                name: None,
                kind: TypeKind::Dynamic {
                    principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                        trait_def,
                    )),
                    auto: Vec::new(),
                },
                layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(1).unwrap())
                    .with_drop(DropKind::Structural),
                js: JsFacts::plain(tid),
            });
        }
        let mut fields = IndexVec::new();
        fields.push(FieldDescriptor {
            key: FieldKey::Name(s_x),
            ty: u32_ty,
            offset: 0,
        });
        interns.types.insert(TypeDescriptor {
            id: item_ty,
            name: Some(s_item),
            kind: TypeKind::Adt {
                def: item_def,
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_item,
                    fields,
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(item_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: rc_item_ty,
            name: Some(s_rc),
            kind: TypeKind::Adt {
                def: rc_def,
                args: vec![item_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Rc(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, nz4).with_drop(DropKind::Own),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(rc_item_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: ref_rc_item_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: rc_item_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(ref_rc_item_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: raw_item_ty,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: item_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..JsFacts::plain(raw_item_ty)
            },
        });

        // 1. `dyn_pointee_is_noop_drop` honors per-monomorphized `noop_drop_dyn_tys`.
        let mut heap = crate::analysis::heap::HeapPlan::test_unregistered();
        heap.set_ext(crate::analysis::heap::HeapPlanExt {
            noop_drop_dyn_tys: BTreeSet::from([dyn_clean_ty]),
            ..Default::default()
        });
        assert!(
            dyn_pointee_is_noop_drop(&interns.types, &heap, dyn_clean_ty),
            "monomorphized dyn_clean_ty must be treated as noop-drop"
        );
        assert!(
            !dyn_pointee_is_noop_drop(&interns.types, &heap, dyn_drop_ty),
            "sibling dyn_drop_ty with same trait principal must NOT be treated as noop-drop"
        );

        // 2. `lower_native_rc_as_ptr_or_into_raw` emits bare JS object for committed rcfree Rc<T>.
        let mut fb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 2,
                    local_hash: 710,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![ref_rc_item_ty],
                result: raw_item_ty,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let p_rc = fb.param(ref_rc_item_ty, OriginId(0));
        let ptr = fb.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 2,
                            local_hash: 711,
                        },
                        instantiation: 0,
                    },
                    link_name: s_as_ptr,
                },
                args: vec![p_rc],
                semantic: CallSemantic::Standard(StandardOperation::NativeRcAsPtr),
                track_caller: CallerLocation::None,
            },
            raw_item_ty,
            OriginId(0),
        );
        fb.terminate(e, RTerm::Return(Some(ptr)));
        let func = fb.finish();

        let mut rc_cell_ops = BTreeMap::new();
        rc_cell_ops.insert(
            JsName::from("mires_rc_as_ptr_item"),
            crate::plan::rc_cell::RcCellInlineOp {
                op: StandardOperation::RcDeref,
                rc_direct: false,
                rc_payload: Some(crate::plan::rc_cell::RcPayloadKind::Sized {
                    indirect: true,
                    zst: false,
                }),
                payload_indirect: true,
                payload_zst: false,
                guard_direct: false,
                lock_ok_repr: None,
            },
        );
        let opts = crate::opts::Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let body = Body::Function(FnBody {
            item: func.item,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: func.sig.clone(),
        });
        let summary = ItemSummary::synthetic_available(JsName::from("get_item_ptr"), None);
        let js_name = JsName::new("get_item_ptr".to_owned());
        let empty_items = ItemIndex::new();
        let empty_vtables = VtableIndex::new();
        let drop_glue = DropGlueIndex::default();
        let plans = WholeProgramPlans {
            items: &empty_items,
            drop_glue: &drop_glue,
            vtables: &empty_vtables,
            byte_views: ByteViewPlan::ProxyFreeElideScalar,
            heap: &heap,
            repr: CommittedReprBundle {
                rc_cell_ops: Some(&rc_cell_ops),
                has_rc_cell: true,
                ..CommittedReprBundle::EMPTY
            },
            track_panic_unwind: false,
            ..WholeProgramPlans::default()
        };
        let input = LowerInput {
            name: &js_name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            interns: &interns,
            table: &interns.types,
            opts: &opts,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::Bytes,
            origin_object: None,
            plans: &plans,
            ascii: None,
        };
        let verified = func
            .into_verified::<crate::jir::repr::AnyStage>(input.table)
            .expect("valid func");
        let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lower");
        let js = jsast::stmt_to_string(&lowered.decl);
        assert!(
            !js.contains(".$v")
                && !js.contains("_rc_raw_map")
                && !js.contains("mires_rc_as_ptr_item"),
            "rcfree NativeRcAsPtr must inline directly to bare JS object without .$v or _rc_raw_map:\n{js}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies ephemeral Rc::ptr_eq $wc elision across bb0 CellAlloc + branch, linear Goto chain, and fail-closed reused cell"
    )]
    fn wave7a_ephemeral_ptr_eq_elides_wc_across_branch_and_goto_chain_and_fails_closed_on_reused_cell(
    ) {
        use crate::analysis::byte_views::ByteViewPlan;
        use crate::lower::js::host::{DropGlueIndex, ItemIndex};
        use crate::lower::js::unsize::VtableIndex;
        use crate::lower::{LowerInput, WholeProgramPlans};
        use mires_jir_ssa::repr::{
            BlockTarget, FuncBuilder, OpKind, RCallee, RTerm, Root, SwitchCase,
        };
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::interns::Interns;
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{
            AbiSignature, Body, BodySemantic, CallSemantic, ConstTree, DefinitionId, DirectItemRef,
            DropGlue, FnBody, ItemId, Signature, StandardOperation,
        };
        use mires_object::jir::types::{
            AdtKind, DropKind, FieldDescriptor, FieldKey, HeapAllocator, IntWidth, JsFacts,
            JsShape, LayoutFacts, NominalAbi, PinnedBoundary, PointerForm, StructCandidate,
            StructMeta, TypeDescriptor, TypeId, TypeKind,
        };
        use std::num::NonZeroU64;

        let mut interns = Interns::new();
        let nz4 = NonZeroU64::new(4).unwrap();
        let s_rc = interns.intern_str("Rc");
        let s_weak = interns.intern_str("Weak");
        let s_global = interns.intern_str("Global");
        let s_inner = interns.intern_str("RcInner");
        let s_strong = interns.intern_str("strong");
        let s_weak_f = interns.intern_str("weak");
        let s_val = interns.intern_str("value");
        let s_ptr = interns.intern_str("ptr");
        let s_alloc = interns.intern_str("alloc");
        let s_downgrade = interns.intern_str("rc_downgrade");
        let s_ptr_eq = interns.intern_str("weak_ptr_eq");
        let s_weak_drop = interns.intern_str("weak_drop_glue");
        let s_opaque = interns.intern_str("opaque_hook");
        let rc_def = DefinitionId {
            crate_id: 2,
            local_hash: 800,
        };
        let weak_def = DefinitionId {
            crate_id: 2,
            local_hash: 801,
        };

        let bool_ty = TypeId(1);
        let u32_ty = TypeId(2);
        let global_ty = TypeId(3);
        let inner_ty = TypeId(4);
        let ptr_inner_ty = TypeId(5);
        let rc_ty = TypeId(6);
        let ref_rc_ty = TypeId(7);
        let weak_ty = TypeId(8);
        let ref_weak_ty = TypeId(9);
        let unit_ty = TypeId(10);

        interns.types.insert(TypeDescriptor {
            id: bool_ty,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(bool_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(u32_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: global_ty,
            name: Some(s_global),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 790,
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
            js: JsFacts::plain(global_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: inner_ty,
            name: Some(s_inner),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 791,
                },
                args: vec![u32_ty],
                abi: NominalAbi::C,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_inner,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_strong),
                            ty: u32_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_weak_f),
                            ty: u32_ty,
                            offset: 4,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_val),
                            ty: u32_ty,
                            offset: 8,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(12, nz4),
            js: JsFacts::plain(inner_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: ptr_inner_ty,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: inner_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(ptr_inner_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: rc_ty,
            name: Some(s_rc),
            kind: TypeKind::Adt {
                def: rc_def,
                args: vec![u32_ty, global_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_ptr),
                            ty: ptr_inner_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_alloc),
                            ty: global_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta {
                        candidate: StructCandidate::Rc(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, nz4).with_drop(DropKind::Own),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(rc_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: ref_rc_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: rc_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(ref_rc_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: weak_ty,
            name: Some(s_weak),
            kind: TypeKind::Adt {
                def: weak_def,
                args: vec![u32_ty, global_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_weak,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_ptr),
                            ty: ptr_inner_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_alloc),
                            ty: global_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, nz4).with_drop(DropKind::Own),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(weak_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: ref_weak_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: weak_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(ref_weak_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: unit_ty,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(unit_ty),
        });

        let heap = crate::analysis::heap::HeapPlan::test_unregistered().with_native_rc(true);

        let lower_fn = |name: &str, func: mires_jir_ssa::repr::Func| -> String {
            let opts = crate::opts::Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
            let body = Body::Function(FnBody {
                item: func.item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            });
            let js_name = JsName::new(name.to_owned());
            let summary = ItemSummary::synthetic_available(js_name.clone(), None);
            let empty_items = ItemIndex::new();
            let empty_vtables = VtableIndex::new();
            let drop_glue = DropGlueIndex::default();
            let plans = WholeProgramPlans {
                items: &empty_items,
                drop_glue: &drop_glue,
                vtables: &empty_vtables,
                byte_views: ByteViewPlan::ProxyFreeElideScalar,
                heap: &heap,
                track_panic_unwind: false,
                ..WholeProgramPlans::default()
            };
            let input = LowerInput {
                name: &js_name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                str_repr: crate::lower::StrWireRepr::Bytes,
                origin_object: None,
                plans: &plans,
                ascii: None,
            };
            let verified = func
                .into_verified::<crate::jir::repr::AnyStage>(input.table)
                .expect("valid func");
            let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lower");
            jsast::stmt_to_string(&lowered.decl)
        };

        let mk_item = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: h,
            },
            instantiation: u128::from(h),
        };
        let weak_drop_glue = DropGlue::Direct(DirectItemRef {
            item: mk_item(813),
            link_name: s_weak_drop,
        });
        let o = OriginId(0);
        let sig = Signature {
            arguments: vec![bool_ty, ref_rc_ty, ref_rc_ty],
            result: bool_ty,
            abi: AbiSignature {
                parameters: 3,
                ..AbiSignature::default()
            },
        };

        // Case 1: bb0 allocates CellAlloc(0)/CellAlloc(1) and branches to bb1 which does
        // ephemeral downgrade + Weak::ptr_eq + Drop(Cell) (mirrors real MIR `if (h.TAG === 5)`).
        let mut fb1 = FuncBuilder::new(mk_item(810), sig.clone());
        let e = FuncBuilder::ENTRY;
        let cond = fb1.param(bool_ty, o);
        let a = fb1.param(ref_rc_ty, o);
        let b = fb1.param(ref_rc_ty, o);
        let bb_eq = fb1.block();
        let bb_false = fb1.block();
        let c0 = fb1.cell(weak_ty, false, o);
        let c1 = fb1.cell(weak_ty, false, o);
        fb1.effect(e, OpKind::CellAlloc(c0), o);
        fb1.effect(e, OpKind::CellAlloc(c1), o);
        fb1.terminate(
            e,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: bool_ty,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(bb_eq),
                }],
                default: BlockTarget::bare(bb_false),
            },
        );
        let w0 = fb1.op(
            bb_eq,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_item(811),
                    link_name: s_downgrade,
                },
                args: vec![a],
                semantic: CallSemantic::Standard(StandardOperation::NativeRcDowngrade),
                track_caller: CallerLocation::None,
            },
            weak_ty,
            o,
        );
        fb1.effect(bb_eq, OpKind::CellStore { cell: c0, v: w0 }, o);
        let r0 = fb1.op(
            bb_eq,
            OpKind::BorrowView {
                root: Root::Cell(c0),
                path: Vec::new(),
                mutable: false,
            },
            ref_weak_ty,
            o,
        );
        let w1 = fb1.op(
            bb_eq,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_item(811),
                    link_name: s_downgrade,
                },
                args: vec![b],
                semantic: CallSemantic::Standard(StandardOperation::NativeRcDowngrade),
                track_caller: CallerLocation::None,
            },
            weak_ty,
            o,
        );
        fb1.effect(bb_eq, OpKind::CellStore { cell: c1, v: w1 }, o);
        let r1 = fb1.op(
            bb_eq,
            OpKind::BorrowView {
                root: Root::Cell(c1),
                path: Vec::new(),
                mutable: false,
            },
            ref_weak_ty,
            o,
        );
        let eq = fb1.op(
            bb_eq,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_item(812),
                    link_name: s_ptr_eq,
                },
                args: vec![r0, r1],
                semantic: CallSemantic::Standard(StandardOperation::NativeWeakPtrEq),
                track_caller: CallerLocation::None,
            },
            bool_ty,
            o,
        );
        fb1.effect(
            bb_eq,
            OpKind::Drop {
                root: Root::Cell(c0),
                path: Vec::new(),
                glue: weak_drop_glue,
            },
            o,
        );
        fb1.effect(
            bb_eq,
            OpKind::Drop {
                root: Root::Cell(c1),
                path: Vec::new(),
                glue: weak_drop_glue,
            },
            o,
        );
        fb1.terminate(bb_eq, RTerm::Return(Some(eq)));
        let f_lit = fb1.op(
            bb_false,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W8,
            }),
            bool_ty,
            o,
        );
        fb1.terminate(bb_false, RTerm::Return(Some(f_lit)));
        let js_branch = lower_fn("branch_ptr_eq", fb1.finish());
        assert!(
            !js_branch.contains("$wc"),
            "bb0 CellAlloc + branch ephemeral Rc::ptr_eq must elide all $wc churn:\n{js_branch}"
        );

        // Case 2: Linear single-predecessor Goto chain (bb_step1 -> bb_step2) also elides $wc.
        let mut fb2 = FuncBuilder::new(mk_item(820), sig.clone());
        let e = FuncBuilder::ENTRY;
        let cond = fb2.param(bool_ty, o);
        let a = fb2.param(ref_rc_ty, o);
        let b = fb2.param(ref_rc_ty, o);
        let bb_s1 = fb2.block();
        let bb_s2 = fb2.block();
        let bb_f2 = fb2.block();
        let c0 = fb2.cell(weak_ty, false, o);
        let c1 = fb2.cell(weak_ty, false, o);
        fb2.effect(e, OpKind::CellAlloc(c0), o);
        fb2.effect(e, OpKind::CellAlloc(c1), o);
        fb2.terminate(
            e,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: bool_ty,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(bb_s1),
                }],
                default: BlockTarget::bare(bb_f2),
            },
        );
        let w0 = fb2.op(
            bb_s1,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_item(811),
                    link_name: s_downgrade,
                },
                args: vec![a],
                semantic: CallSemantic::Standard(StandardOperation::NativeRcDowngrade),
                track_caller: CallerLocation::None,
            },
            weak_ty,
            o,
        );
        fb2.effect(bb_s1, OpKind::CellStore { cell: c0, v: w0 }, o);
        let w1 = fb2.op(
            bb_s1,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_item(811),
                    link_name: s_downgrade,
                },
                args: vec![b],
                semantic: CallSemantic::Standard(StandardOperation::NativeRcDowngrade),
                track_caller: CallerLocation::None,
            },
            weak_ty,
            o,
        );
        fb2.effect(bb_s1, OpKind::CellStore { cell: c1, v: w1 }, o);
        fb2.terminate(bb_s1, RTerm::Goto(BlockTarget::bare(bb_s2)));
        let r0 = fb2.op(
            bb_s2,
            OpKind::BorrowView {
                root: Root::Cell(c0),
                path: Vec::new(),
                mutable: false,
            },
            ref_weak_ty,
            o,
        );
        let r1 = fb2.op(
            bb_s2,
            OpKind::BorrowView {
                root: Root::Cell(c1),
                path: Vec::new(),
                mutable: false,
            },
            ref_weak_ty,
            o,
        );
        let eq = fb2.op(
            bb_s2,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_item(812),
                    link_name: s_ptr_eq,
                },
                args: vec![r0, r1],
                semantic: CallSemantic::Standard(StandardOperation::NativeWeakPtrEq),
                track_caller: CallerLocation::None,
            },
            bool_ty,
            o,
        );
        fb2.effect(
            bb_s2,
            OpKind::Drop {
                root: Root::Cell(c0),
                path: Vec::new(),
                glue: weak_drop_glue,
            },
            o,
        );
        fb2.effect(
            bb_s2,
            OpKind::Drop {
                root: Root::Cell(c1),
                path: Vec::new(),
                glue: weak_drop_glue,
            },
            o,
        );
        fb2.terminate(bb_s2, RTerm::Return(Some(eq)));
        let f_lit = fb2.op(
            bb_f2,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W8,
            }),
            bool_ty,
            o,
        );
        fb2.terminate(bb_f2, RTerm::Return(Some(f_lit)));
        let js_chain = lower_fn("goto_chain_ptr_eq", fb2.finish());
        assert!(
            !js_chain.contains("$wc"),
            "linear single-predecessor Goto chain ephemeral Rc::ptr_eq must elide $wc:\n{js_chain}"
        );

        // Case 3 (fail-closed): same cell c0 reused across ephemeral bb_fast and non-ephemeral
        // bb_slow (intervening opaque call before Drop(c0)). MUST retain $wc in both branches!
        let mut fb3 = FuncBuilder::new(mk_item(830), sig);
        let e = FuncBuilder::ENTRY;
        let cond = fb3.param(bool_ty, o);
        let a = fb3.param(ref_rc_ty, o);
        let b = fb3.param(ref_rc_ty, o);
        let bb_fast = fb3.block();
        let bb_slow = fb3.block();
        let c0 = fb3.cell(weak_ty, false, o);
        let c1 = fb3.cell(weak_ty, false, o);
        fb3.effect(e, OpKind::CellAlloc(c0), o);
        fb3.effect(e, OpKind::CellAlloc(c1), o);
        fb3.terminate(
            e,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: bool_ty,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(bb_fast),
                }],
                default: BlockTarget::bare(bb_slow),
            },
        );
        // Ephemeral branch
        let w0 = fb3.op(
            bb_fast,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_item(811),
                    link_name: s_downgrade,
                },
                args: vec![a],
                semantic: CallSemantic::Standard(StandardOperation::NativeRcDowngrade),
                track_caller: CallerLocation::None,
            },
            weak_ty,
            o,
        );
        fb3.effect(bb_fast, OpKind::CellStore { cell: c0, v: w0 }, o);
        let r0 = fb3.op(
            bb_fast,
            OpKind::BorrowView {
                root: Root::Cell(c0),
                path: Vec::new(),
                mutable: false,
            },
            ref_weak_ty,
            o,
        );
        let w1 = fb3.op(
            bb_fast,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_item(811),
                    link_name: s_downgrade,
                },
                args: vec![b],
                semantic: CallSemantic::Standard(StandardOperation::NativeRcDowngrade),
                track_caller: CallerLocation::None,
            },
            weak_ty,
            o,
        );
        fb3.effect(bb_fast, OpKind::CellStore { cell: c1, v: w1 }, o);
        let r1 = fb3.op(
            bb_fast,
            OpKind::BorrowView {
                root: Root::Cell(c1),
                path: Vec::new(),
                mutable: false,
            },
            ref_weak_ty,
            o,
        );
        let eq = fb3.op(
            bb_fast,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_item(812),
                    link_name: s_ptr_eq,
                },
                args: vec![r0, r1],
                semantic: CallSemantic::Standard(StandardOperation::NativeWeakPtrEq),
                track_caller: CallerLocation::None,
            },
            bool_ty,
            o,
        );
        fb3.effect(
            bb_fast,
            OpKind::Drop {
                root: Root::Cell(c0),
                path: Vec::new(),
                glue: weak_drop_glue,
            },
            o,
        );
        fb3.effect(
            bb_fast,
            OpKind::Drop {
                root: Root::Cell(c1),
                path: Vec::new(),
                glue: weak_drop_glue,
            },
            o,
        );
        fb3.terminate(bb_fast, RTerm::Return(Some(eq)));
        // Non-ephemeral branch reusing c0 with an intervening opaque call before Drop(c0)
        let ws = fb3.op(
            bb_slow,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_item(811),
                    link_name: s_downgrade,
                },
                args: vec![a],
                semantic: CallSemantic::Standard(StandardOperation::NativeRcDowngrade),
                track_caller: CallerLocation::None,
            },
            weak_ty,
            o,
        );
        fb3.effect(bb_slow, OpKind::CellStore { cell: c0, v: ws }, o);
        let _hook = fb3.op(
            bb_slow,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_item(831),
                    link_name: s_opaque,
                },
                args: vec![],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            unit_ty,
            o,
        );
        fb3.effect(
            bb_slow,
            OpKind::Drop {
                root: Root::Cell(c0),
                path: Vec::new(),
                glue: weak_drop_glue,
            },
            o,
        );
        let f_lit3 = fb3.op(
            bb_slow,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W8,
            }),
            bool_ty,
            o,
        );
        fb3.terminate(bb_slow, RTerm::Return(Some(f_lit3)));
        let js_reused = lower_fn("reused_cell_fail_closed", fb3.finish());
        assert!(
            js_reused.contains("$wc"),
            "reused cell with non-ephemeral store MUST fail closed and retain $wc:\n{js_reused}"
        );

        // Execute lowered JS in Node to verify exact runtime pointer equality and $wc invariance.
        let script = format!(
            "'use strict';\n\
             const assert = require('node:assert/strict');\n\
             let hookSeenWc = -1;\n\
             let tracked = null;\n\
             function opaque_hook() {{ hookSeenWc = tracked.$wc; }}\n\
             {js_branch}\n{js_chain}\n{js_reused}\n\
             const cA = {{ $rc: 1, $wc: 1, $v: 42 }};\n\
             const cB = {{ $rc: 1, $wc: 1, $v: 42 }};\n\
             const rcA = {{ ptr: cA, alloc: undefined }};\n\
             const rcB = {{ ptr: cB, alloc: undefined }};\n\
             assert.strictEqual(branch_ptr_eq(true, rcA, rcA), true);\n\
             assert.strictEqual(branch_ptr_eq(true, rcA, rcB), false);\n\
             assert.strictEqual(branch_ptr_eq(false, rcA, rcA), false);\n\
             assert.strictEqual(cA.$wc, 1);\n\
             assert.strictEqual(cB.$wc, 1);\n\
             assert.strictEqual(goto_chain_ptr_eq(true, rcA, rcA), true);\n\
             assert.strictEqual(goto_chain_ptr_eq(true, rcA, rcB), false);\n\
             assert.strictEqual(cA.$wc, 1);\n\
             assert.strictEqual(cB.$wc, 1);\n\
             tracked = cA;\n\
             assert.strictEqual(reused_cell_fail_closed(false, rcA, rcB), false);\n\
             assert.strictEqual(hookSeenWc, 2, 'non-ephemeral branch must observe incremented $wc');\n\
             assert.strictEqual(cA.$wc, 1, 'non-ephemeral branch must decrement $wc back to 1');\n"
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node");
        assert!(
            out.status.success(),
            "NativeRc ephemeral ptr_eq Node test failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "comprehensive end-to-end Node.js lifecycle and fail-closed tests for intrusive NativeRc"
    )]
    fn node_exec_intrusive_native_rc_full_lifecycle() {
        use crate::analysis::byte_views::ByteViewPlan;
        use crate::analysis::heap::HeapPlan;
        use crate::lower::js::host::{DropGlueIndex, ItemIndex};
        use crate::lower::js::unsize::VtableIndex;
        use crate::lower::{LowerInput, WholeProgramPlans};
        use crate::plan::flat_fields::{
            FlatFieldsEntry, FlatFieldsPlan, FlatLeafKind, FlatStructField, FlatStructLayout,
        };
        use crate::plan::pod_flat::{PodFlatElem, PodFlatFieldKind, PodFlatLayout, PodFlatPlan};
        use mires_jir_ssa::repr::{FuncBuilder, OpKind, RCallee};
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{
            Body, BodySemantic, CallSemantic, FnBody, StandardOperation,
        };
        use mires_object::jir::types::{
            AdtKind, DropKind, EnumBoundaryKind, EnumMeta, EnumTagLayout, FieldDescriptor,
            FieldKey, HeapAllocator, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi,
            PinnedBoundary, PointerForm, StructCandidate, StructMeta, TypeDescriptor, TypeKind,
            VariantDescriptor, VariantIdx, WireEnumRepr,
        };
        use std::num::NonZeroU64;

        let mut interns = Interns::new();
        let nz1 = NonZeroU64::new(1).unwrap();
        let nz4 = NonZeroU64::new(4).unwrap();
        const O: OriginId = OriginId(0);

        let unit_ty = TypeId(1);
        let bool_ty = TypeId(2);
        let u32_ty = TypeId(3);
        let vnode_ty = TypeId(4);
        let global_ty = TypeId(5);
        let inner_ty = TypeId(6);
        let ptr_inner_ty = TypeId(7);
        let rc_ty = TypeId(8);
        let weak_ty = TypeId(9);
        let ref_rc_ty = TypeId(10);
        let mut_rc_ty = TypeId(11);
        let ref_vnode_ty = TypeId(12);
        let ref_weak_ty = TypeId(13);
        let mut_weak_ty = TypeId(14);
        let opt_rc_ty = TypeId(15);
        let res_unwrap_ty = TypeId(16);
        let ptr_vnode_ty = TypeId(17);
        let dom_ty = TypeId(18);

        let s_vnode = interns.intern_str("VNode");
        let s_dom_ty = interns.intern_str("Dom");
        let s_kind = interns.intern_str("kind");
        let s_dom = interns.intern_str("dom");
        let s_global = interns.intern_str("Global");
        let s_inner = interns.intern_str("RcInner");
        let s_rc = interns.intern_str("Rc");
        let s_weak = interns.intern_str("Weak");
        let s_strong = interns.intern_str("strong");
        let s_weak_f = interns.intern_str("weak");
        let s_val = interns.intern_str("value");
        let s_ptr = interns.intern_str("ptr");
        let s_alloc = interns.intern_str("alloc");
        let s_opt = interns.intern_str("Option");
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_res = interns.intern_str("Result");
        let s_ok = interns.intern_str("Ok");
        let s_err = interns.intern_str("Err");
        let s_hook = interns.intern_str("mires_rc_hook");

        interns.types.insert(TypeDescriptor {
            id: unit_ty,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(unit_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: bool_ty,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, nz1),
            js: JsFacts::plain(bool_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(u32_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: dom_ty,
            name: Some(s_dom_ty),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: 9,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_dom_ty,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: mires_object::jir::types::StructBoundaryKind::Opaque,
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(dom_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: vnode_ty,
            name: Some(s_vnode),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: 10,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_vnode,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_kind),
                            ty: u32_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_dom),
                            ty: dom_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, nz4).with_drop(DropKind::Own),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(vnode_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: global_ty,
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
            js: JsFacts::plain(global_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: inner_ty,
            name: Some(s_inner),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 2,
                },
                args: vec![vnode_ty],
                abi: NominalAbi::C,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_inner,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_strong),
                            ty: u32_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_weak_f),
                            ty: u32_ty,
                            offset: 4,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_val),
                            ty: vnode_ty,
                            offset: 8,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, nz4),
            js: JsFacts::plain(inner_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: ptr_inner_ty,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: inner_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(ptr_inner_ty),
        });
        // Direct (newtype-erased) `Rc<VNode>` and `Weak<VNode>`, matching optimized release builds.
        interns.types.insert(TypeDescriptor {
            id: rc_ty,
            name: Some(s_rc),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 3,
                },
                args: vec![vnode_ty, global_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_ptr),
                            ty: ptr_inner_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_alloc),
                            ty: global_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta {
                        candidate: StructCandidate::Rc(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, nz4).with_drop(DropKind::Own),
            js: JsFacts::plain(rc_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: weak_ty,
            name: Some(s_weak),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 4,
                },
                args: vec![vnode_ty, global_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_weak,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_ptr),
                            ty: ptr_inner_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_alloc),
                            ty: global_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, nz4).with_drop(DropKind::Own),
            js: JsFacts::plain(weak_ty),
        });
        for (id, pointee, mutable, pf) in [
            (ref_rc_ty, rc_ty, false, PointerForm::Slot),
            (mut_rc_ty, rc_ty, true, PointerForm::Slot),
            (ref_vnode_ty, vnode_ty, false, PointerForm::Thin),
            (ref_weak_ty, weak_ty, false, PointerForm::Slot),
            (mut_weak_ty, weak_ty, true, PointerForm::Slot),
        ] {
            interns.types.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Reference { pointee, mutable },
                layout: LayoutFacts::sized(4, nz4),
                js: JsFacts {
                    shape: JsShape::Pointer(pf),
                    ..JsFacts::plain(id)
                },
            });
        }
        interns.types.insert(TypeDescriptor {
            id: ptr_vnode_ty,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: vnode_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(ptr_vnode_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: opt_rc_ty,
            name: Some(s_opt),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 50,
                },
                args: vec![rc_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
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
                                ty: rc_ty,
                                offset: 0,
                            }]),
                        },
                    ]),
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta {
                        boundary_kind: EnumBoundaryKind::Option,
                        ..EnumMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                ..JsFacts::plain(opt_rc_ty)
            },
        });
        interns.types.set_specialized_enum_repr(
            opt_rc_ty,
            SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
            },
        );
        interns.types.insert(TypeDescriptor {
            id: res_unwrap_ty,
            name: Some(s_res),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 51,
                },
                args: vec![vnode_ty, rc_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_ok,
                            logical_discr: 0,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: vnode_ty,
                                offset: 0,
                            }]),
                        },
                        VariantDescriptor {
                            name: s_err,
                            logical_discr: 1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: rc_ty,
                                offset: 0,
                            }]),
                        },
                    ]),
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: Some(VariantIdx(0)),
                    tag_key: None,
                    meta: EnumMeta {
                        boundary_kind: EnumBoundaryKind::Result,
                        ..EnumMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(12, nz4),
            js: JsFacts {
                is_indirect: true,
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                ..JsFacts::plain(res_unwrap_ty)
            },
        });
        interns.types.set_specialized_enum_repr(
            res_unwrap_ty,
            SpecializedEnumRepr::IntTag { fieldless: false },
        );

        let mk_item = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 7,
                local_hash: h,
            },
            instantiation: 0,
        };
        let hook_callee = |h: u64| RCallee::Direct {
            item: mk_item(h),
            link_name: s_hook,
        };

        let heap_intrusive = HeapPlan::test_unregistered()
            .with_intrusive_native_rc(BTreeSet::from([rc_ty, weak_ty]), BTreeSet::from([vnode_ty]));
        let mut drop_glue = DropGlueIndex::new();
        drop_glue.insert(vnode_ty, "vnode_drop_glue".to_owned());
        let empty_items = ItemIndex::new();
        let empty_vtables = VtableIndex::new();
        let opts = crate::opts::Opts::default()
            .with_optimizer(crate::opts::OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));

        let plans_no_unwind = WholeProgramPlans {
            items: &empty_items,
            drop_glue: &drop_glue,
            vtables: &empty_vtables,
            byte_views: ByteViewPlan::ProxyFreeElideScalar,
            heap: &heap_intrusive,
            track_panic_unwind: false,
            ..WholeProgramPlans::default()
        };
        let plans_unwind = WholeProgramPlans {
            track_panic_unwind: true,
            ..plans_no_unwind
        };

        // Guard checks: `resolve_native_rc_drop_glue` returns `Unavailable` for intrusive pointees
        // (routing `native_vec.rs` cleanly to canonical `DropGlue`), and post-`HeapPlan` layout
        // plans (`FlatFieldsPlan`, `PodFlatPlan`, `raw_byte_derefs`) fail closed.
        assert_eq!(
            resolve_native_rc_drop_glue(&interns.types, &plans_no_unwind, vnode_ty),
            NativeRcDropGlue::Unavailable
        );
        assert!(is_intrusive_native_rc_pointee_in_plans(
            &interns.types,
            &plans_no_unwind,
            vnode_ty
        ));
        let ff_plan = FlatFieldsPlan::from_entries(BTreeMap::from([(
            vnode_ty,
            FlatFieldsEntry::FlattenedStruct(FlatStructLayout {
                fields: vec![
                    FlatStructField::Direct {
                        key: "kind".to_owned(),
                        ty: u32_ty,
                    },
                    FlatStructField::FlatArray {
                        prefix: "dom".to_owned(),
                        array_ty: u32_ty,
                        len: 2,
                        elem_ty: u32_ty,
                        elem_kind: FlatLeafKind::DirectScalar,
                        keys: vec!["dom$0".to_owned(), "dom$1".to_owned()],
                    },
                ],
                total_js_keys: 3,
            }),
        )]));
        let plans_ff = WholeProgramPlans {
            flat_fields: Some(&ff_plan),
            ..plans_no_unwind
        };
        assert!(
            !is_intrusive_native_rc_pointee_in_plans(&interns.types, &plans_ff, vnode_ty),
            "SOUNDNESS: FlatFieldsPlan on T MUST fail closed"
        );
        let pod_plan = PodFlatPlan::from_layouts(BTreeMap::from([(
            vnode_ty,
            PodFlatLayout {
                elem: PodFlatElem::U8,
                len: 8,
                depth: 1,
                fields: vec![PodFlatFieldKind::ByteLeaf { offset: 0 }],
                nested_pod_flat: Vec::new(),
            },
        )]));
        let plans_pod = WholeProgramPlans {
            pod_flat: Some(&pod_plan),
            ..plans_no_unwind
        };
        assert!(
            !is_intrusive_native_rc_pointee_in_plans(&interns.types, &plans_pod, vnode_ty),
            "SOUNDNESS: PodFlatPlan on T MUST fail closed"
        );
        let plans_raw_bytes = WholeProgramPlans {
            byte_views: ByteViewPlan::RawByteDerefs,
            ..plans_no_unwind
        };
        assert!(
            !is_intrusive_native_rc_pointee_in_plans(&interns.types, &plans_raw_bytes, vnode_ty),
            "SOUNDNESS: raw_byte_derefs MUST fail closed"
        );

        let lower_one = |name: &str, func: Func, plans: &WholeProgramPlans<'_>| -> String {
            let body = Body::Function(FnBody {
                item: func.item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            });
            let summary = ItemSummary::synthetic_available(JsName::from(name), None);
            let js_name = JsName::new(name.to_owned());
            let input = LowerInput {
                name: &js_name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                str_repr: crate::lower::StrWireRepr::Bytes,
                origin_object: None,
                plans,
                ascii: None,
            };
            let verified = func
                .into_verified::<crate::jir::repr::AnyStage>(input.table)
                .expect("valid func");
            let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lower");
            jsast::stmt_to_string(&lowered.decl)
        };

        // 1. Fused NativeRcNew(Aggregate(VNode { kind, dom }))
        let f_new_fused = {
            let mut b = FuncBuilder::new(
                mk_item(100),
                Signature {
                    arguments: vec![u32_ty, dom_ty],
                    result: rc_ty,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let k = b.param(u32_ty, O);
            let d = b.param(dom_ty, O);
            let agg = b.op(
                e,
                OpKind::Aggregate {
                    ty: vnode_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![k, d],
                },
                vnode_ty,
                O,
            );
            let rc = b.op(
                e,
                OpKind::Call {
                    callee: hook_callee(200),
                    args: vec![agg],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcNew),
                },
                rc_ty,
                O,
            );
            b.terminate(e, RTerm::Return(Some(rc)));
            b.finish()
        };

        // 2. Non-literal NativeRcNew(param: VNode)
        let f_new_var = {
            let mut b = FuncBuilder::new(
                mk_item(101),
                Signature {
                    arguments: vec![vnode_ty],
                    result: rc_ty,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let v = b.param(vnode_ty, O);
            let rc = b.op(
                e,
                OpKind::Call {
                    callee: hook_callee(200),
                    args: vec![v],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcNew),
                },
                rc_ty,
                O,
            );
            b.terminate(e, RTerm::Return(Some(rc)));
            b.finish()
        };

        // 3. NativeRcDeref(&rc) -> reads .kind
        let f_deref_kind = {
            let mut b = FuncBuilder::new(
                mk_item(102),
                Signature {
                    arguments: vec![ref_rc_ty],
                    result: u32_ty,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let r = b.param(ref_rc_ty, O);
            let vref = b.op(
                e,
                OpKind::Call {
                    callee: hook_callee(201),
                    args: vec![r],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcDeref),
                },
                ref_vnode_ty,
                O,
            );
            let val = b.op(e, OpKind::Deref(vref), vnode_ty, O);
            let k = b.op(
                e,
                OpKind::Field {
                    base: val,
                    variant: None,
                    field: 0,
                },
                u32_ty,
                O,
            );
            b.terminate(e, RTerm::Return(Some(k)));
            b.finish()
        };

        // 4. NativeRcNewCyclicAlloc + NativeRcNewCyclicInit + NativeWeakUpgrade
        let f_cyclic_alloc = {
            let mut b = FuncBuilder::new(
                mk_item(103),
                Signature {
                    arguments: Vec::new(),
                    result: weak_ty,
                    abi: AbiSignature::default(),
                },
            );
            let e = FuncBuilder::ENTRY;
            let w = b.op(
                e,
                OpKind::Call {
                    callee: hook_callee(202),
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcNewCyclicAlloc),
                },
                weak_ty,
                O,
            );
            b.terminate(e, RTerm::Return(Some(w)));
            b.finish()
        };
        let f_cyclic_init = {
            let mut b = FuncBuilder::new(
                mk_item(104),
                Signature {
                    arguments: vec![weak_ty, u32_ty, dom_ty],
                    result: rc_ty,
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let w = b.param(weak_ty, O);
            let k = b.param(u32_ty, O);
            let d = b.param(dom_ty, O);
            let agg = b.op(
                e,
                OpKind::Aggregate {
                    ty: vnode_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![k, d],
                },
                vnode_ty,
                O,
            );
            let rc = b.op(
                e,
                OpKind::Call {
                    callee: hook_callee(203),
                    args: vec![w, agg],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcNewCyclicInit),
                },
                rc_ty,
                O,
            );
            b.terminate(e, RTerm::Return(Some(rc)));
            b.finish()
        };
        let f_weak_upgrade = {
            let mut b = FuncBuilder::new(
                mk_item(105),
                Signature {
                    arguments: vec![ref_weak_ty],
                    result: opt_rc_ty,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let w = b.param(ref_weak_ty, O);
            let opt = b.op(
                e,
                OpKind::Call {
                    callee: hook_callee(204),
                    args: vec![w],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeWeakUpgrade),
                },
                opt_rc_ty,
                O,
            );
            b.terminate(e, RTerm::Return(Some(opt)));
            b.finish()
        };

        // 5. NativeRcDrop (both normal and unwind-tracked) + NativeRcDowngrade + NativeWeakDrop
        let build_drop_fn = |hash: u64| {
            let mut b = FuncBuilder::new(
                mk_item(hash),
                Signature {
                    arguments: vec![mut_rc_ty],
                    result: unit_ty,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let r = b.param(mut_rc_ty, O);
            b.effect(
                e,
                OpKind::Call {
                    callee: hook_callee(205),
                    args: vec![r],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcDrop),
                },
                O,
            );
            b.terminate(e, RTerm::Return(None));
            b.finish()
        };
        let f_downgrade = {
            let mut b = FuncBuilder::new(
                mk_item(107),
                Signature {
                    arguments: vec![ref_rc_ty],
                    result: weak_ty,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let r = b.param(ref_rc_ty, O);
            let w = b.op(
                e,
                OpKind::Call {
                    callee: hook_callee(206),
                    args: vec![r],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcDowngrade),
                },
                weak_ty,
                O,
            );
            b.terminate(e, RTerm::Return(Some(w)));
            b.finish()
        };
        let f_weak_drop = {
            let mut b = FuncBuilder::new(
                mk_item(108),
                Signature {
                    arguments: vec![mut_weak_ty],
                    result: unit_ty,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let w = b.param(mut_weak_ty, O);
            b.effect(
                e,
                OpKind::Call {
                    callee: hook_callee(207),
                    args: vec![w],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeWeakDrop),
                },
                O,
            );
            b.terminate(e, RTerm::Return(None));
            b.finish()
        };

        // 6. NativeRcTryTake (try_unwrap)
        let f_try_take = {
            let mut b = FuncBuilder::new(
                mk_item(109),
                Signature {
                    arguments: vec![rc_ty],
                    result: res_unwrap_ty,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let r = b.param(rc_ty, O);
            let res = b.op(
                e,
                OpKind::Call {
                    callee: hook_callee(208),
                    args: vec![r],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcTryTake),
                },
                res_unwrap_ty,
                O,
            );
            b.terminate(e, RTerm::Return(Some(res)));
            b.finish()
        };

        // 7. Raw ptr round-trip (as_ptr, from_raw, weak_as_ptr, weak_from_raw, weak_new)
        let f_as_ptr = {
            let mut b = FuncBuilder::new(
                mk_item(110),
                Signature {
                    arguments: vec![ref_rc_ty],
                    result: ptr_vnode_ty,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let r = b.param(ref_rc_ty, O);
            let p = b.op(
                e,
                OpKind::Call {
                    callee: hook_callee(209),
                    args: vec![r],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcAsPtr),
                },
                ptr_vnode_ty,
                O,
            );
            b.terminate(e, RTerm::Return(Some(p)));
            b.finish()
        };
        let f_from_raw = {
            let mut b = FuncBuilder::new(
                mk_item(111),
                Signature {
                    arguments: vec![ptr_vnode_ty],
                    result: rc_ty,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let p = b.param(ptr_vnode_ty, O);
            let r = b.op(
                e,
                OpKind::Call {
                    callee: hook_callee(210),
                    args: vec![p],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcFromRaw),
                },
                rc_ty,
                O,
            );
            b.terminate(e, RTerm::Return(Some(r)));
            b.finish()
        };
        let f_weak_as_ptr = {
            let mut b = FuncBuilder::new(
                mk_item(112),
                Signature {
                    arguments: vec![ref_weak_ty],
                    result: ptr_vnode_ty,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let w = b.param(ref_weak_ty, O);
            let p = b.op(
                e,
                OpKind::Call {
                    callee: hook_callee(211),
                    args: vec![w],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeWeakAsPtr),
                },
                ptr_vnode_ty,
                O,
            );
            b.terminate(e, RTerm::Return(Some(p)));
            b.finish()
        };
        let f_weak_from_raw = {
            let mut b = FuncBuilder::new(
                mk_item(113),
                Signature {
                    arguments: vec![ptr_vnode_ty],
                    result: weak_ty,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let p = b.param(ptr_vnode_ty, O);
            let w = b.op(
                e,
                OpKind::Call {
                    callee: hook_callee(212),
                    args: vec![p],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeWeakFromRaw),
                },
                weak_ty,
                O,
            );
            b.terminate(e, RTerm::Return(Some(w)));
            b.finish()
        };

        // 8. NativeRcClone, NativeRcStrongCount, NativeRcWeakCount, NativeRcIsUnique, RcPtrEq
        let f_clone = {
            let mut b = FuncBuilder::new(
                mk_item(114),
                Signature {
                    arguments: vec![ref_rc_ty],
                    result: rc_ty,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let r = b.param(ref_rc_ty, O);
            let c = b.op(
                e,
                OpKind::Call {
                    callee: hook_callee(213),
                    args: vec![r],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcClone),
                },
                rc_ty,
                O,
            );
            b.terminate(e, RTerm::Return(Some(c)));
            b.finish()
        };
        let f_strong_count = {
            let mut b = FuncBuilder::new(
                mk_item(115),
                Signature {
                    arguments: vec![ref_rc_ty],
                    result: u32_ty,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let r = b.param(ref_rc_ty, O);
            let n = b.op(
                e,
                OpKind::Call {
                    callee: hook_callee(214),
                    args: vec![r],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcStrongCount),
                },
                u32_ty,
                O,
            );
            b.terminate(e, RTerm::Return(Some(n)));
            b.finish()
        };
        let f_weak_count = {
            let mut b = FuncBuilder::new(
                mk_item(117),
                Signature {
                    arguments: vec![ref_rc_ty],
                    result: u32_ty,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let r = b.param(ref_rc_ty, O);
            let n = b.op(
                e,
                OpKind::Call {
                    callee: hook_callee(215),
                    args: vec![r],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcWeakCount),
                },
                u32_ty,
                O,
            );
            b.terminate(e, RTerm::Return(Some(n)));
            b.finish()
        };
        let f_is_unique = {
            let mut b = FuncBuilder::new(
                mk_item(118),
                Signature {
                    arguments: vec![ref_rc_ty],
                    result: bool_ty,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let r = b.param(ref_rc_ty, O);
            let u = b.op(
                e,
                OpKind::Call {
                    callee: hook_callee(216),
                    args: vec![r],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcIsUnique),
                },
                bool_ty,
                O,
            );
            b.terminate(e, RTerm::Return(Some(u)));
            b.finish()
        };
        let f_ptr_eq = {
            let mut b = FuncBuilder::new(
                mk_item(119),
                Signature {
                    arguments: vec![ref_rc_ty, ref_rc_ty],
                    result: bool_ty,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let a = b.param(ref_rc_ty, O);
            let c = b.param(ref_rc_ty, O);
            let eq = b.op(
                e,
                OpKind::Call {
                    callee: hook_callee(217),
                    args: vec![a, c],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RcPtrEq),
                },
                bool_ty,
                O,
            );
            b.terminate(e, RTerm::Return(Some(eq)));
            b.finish()
        };

        let js_new_fused = lower_one("rc_new_fused", f_new_fused.clone(), &plans_no_unwind);
        let js_new_var = lower_one("rc_new_var", f_new_var, &plans_no_unwind);
        let js_deref = lower_one("rc_deref_kind", f_deref_kind, &plans_no_unwind);
        let js_cyc_alloc = lower_one("rc_cyc_alloc", f_cyclic_alloc, &plans_no_unwind);
        let js_cyc_init = lower_one("rc_cyc_init", f_cyclic_init, &plans_no_unwind);
        let js_wk_upg = lower_one("wk_upgrade", f_weak_upgrade, &plans_no_unwind);
        let js_drop = lower_one("rc_drop", build_drop_fn(106), &plans_no_unwind);
        let js_drop_unwind = lower_one("rc_drop_unwind", build_drop_fn(116), &plans_unwind);
        let js_downgrade = lower_one("rc_downgrade", f_downgrade, &plans_no_unwind);
        let js_wk_drop = lower_one("wk_drop", f_weak_drop, &plans_no_unwind);
        let js_try_take = lower_one("rc_try_take", f_try_take, &plans_no_unwind);
        let js_as_ptr = lower_one("rc_as_ptr", f_as_ptr, &plans_no_unwind);
        let js_from_raw = lower_one("rc_from_raw", f_from_raw, &plans_no_unwind);
        let js_wk_as_ptr = lower_one("wk_as_ptr", f_weak_as_ptr, &plans_no_unwind);
        let js_wk_from_raw = lower_one("wk_from_raw", f_weak_from_raw, &plans_no_unwind);
        let js_clone = lower_one("rc_clone", f_clone, &plans_no_unwind);
        let js_strong_cnt = lower_one("rc_strong_count", f_strong_count, &plans_no_unwind);
        let js_weak_cnt = lower_one("rc_weak_count", f_weak_count, &plans_no_unwind);
        let js_is_unique = lower_one("rc_is_unique", f_is_unique, &plans_no_unwind);
        let js_ptr_eq = lower_one("rc_ptr_eq", f_ptr_eq, &plans_no_unwind);

        // Fail-closed lowering check: under `FlatFieldsPlan`, `NativeRcNew` MUST emit `$v`.
        let js_new_ff = lower_one("rc_new_ff", f_new_fused, &plans_ff);
        assert!(
            js_new_ff.contains("$v"),
            "FlatFieldsPlan fallback must emit standard {{ $rc, $wc, $v }}:\n{js_new_ff}"
        );

        // Assert ZERO `.$v`, ZERO `$v:`, and ZERO `rc_raw_map` across ALL intrusive functions!
        for (label, js) in [
            ("rc_new_fused", &js_new_fused),
            ("rc_new_var", &js_new_var),
            ("rc_deref_kind", &js_deref),
            ("rc_cyc_alloc", &js_cyc_alloc),
            ("rc_cyc_init", &js_cyc_init),
            ("wk_upgrade", &js_wk_upg),
            ("rc_drop", &js_drop),
            ("rc_drop_unwind", &js_drop_unwind),
            ("rc_downgrade", &js_downgrade),
            ("wk_drop", &js_wk_drop),
            ("rc_try_take", &js_try_take),
            ("rc_as_ptr", &js_as_ptr),
            ("rc_from_raw", &js_from_raw),
            ("wk_as_ptr", &js_wk_as_ptr),
            ("wk_from_raw", &js_wk_from_raw),
            ("rc_clone", &js_clone),
            ("rc_strong_count", &js_strong_cnt),
            ("rc_weak_count", &js_weak_cnt),
            ("rc_is_unique", &js_is_unique),
            ("rc_ptr_eq", &js_ptr_eq),
        ] {
            assert!(
                !js.contains(".$v") && !js.contains("$v:") && !js.contains("rc_raw_map"),
                "{label} must emit ZERO .$v, ZERO $v:, and ZERO rc_raw_map:\n{js}"
            );
        }

        // Assert primitive `kind: u32` is NOT cleared on intrusive drop, while GC-holding `dom` IS!
        assert!(
            !js_drop.contains(".kind = undefined") && js_drop.contains(".dom = undefined"),
            "intrusive drop must skip primitive `kind` clear and clear GC-holding `dom`:\n{js_drop}"
        );

        // Execute the complete intrusive lifecycle in Node.js!
        let script = format!(
            "'use strict';\n\
             const assert = require('node:assert/strict');\n\
             let _dead = null;\n\
             const _boxMap = new WeakMap();\n\
             const __rt = {{\n\
               box(v) {{\n\
                 let s = _boxMap.get(v);\n\
                 if (s === undefined) {{ s = {{ $b: [v], $o: 0 }}; _boxMap.set(v, s); }}\n\
                 return s;\n\
               }},\n\
               rc_dead_cell() {{ return _dead || (_dead = {{ $rc: 0, $wc: 0, $v: undefined }}); }},\n\
               rc_raw_get(p, mode) {{\n\
                 if (p !== null && typeof p === 'object') {{\n\
                   const H = Object.prototype.hasOwnProperty;\n\
                   if (mode === 1) {{\n\
                     if (H.call(p, '$rc') && H.call(p, '$wc')) return p;\n\
                     if (H.call(p, '$b') && H.call(p, '$o') && p.$b !== null && typeof p.$b === 'object') {{\n\
                       const v = p.$b[p.$o];\n\
                       if (v !== null && typeof v === 'object' && H.call(v, '$rc') && H.call(v, '$wc')) return v;\n\
                     }}\n\
                   }}\n\
                 }}\n\
                 return undefined;\n\
               }},\n\
               js_abort(msg) {{ throw new Error('ABORT: ' + msg); }},\n\
             }};\n\
             let dropEvents = [];\n\
             let shouldThrowInDrop = false;\n\
             function vnode_drop_glue(v) {{\n\
               dropEvents.push({{ rc: v.$rc, wc: v.$wc, kind: v.kind, dom: v.dom, upg: wk_upgrade({{ $b: [v], $o: 0 }}) }});\n\
               if (shouldThrowInDrop) throw new Error('drop-panic');\n\
             }}\n\
             {js_new_fused}\n{js_new_var}\n{js_deref}\n{js_cyc_alloc}\n{js_cyc_init}\n\
             {js_wk_upg}\n{js_drop}\n{js_drop_unwind}\n{js_downgrade}\n{js_wk_drop}\n\
             {js_try_take}\n{js_as_ptr}\n{js_from_raw}\n{js_wk_as_ptr}\n{js_wk_from_raw}\n\
             {js_clone}\n{js_strong_cnt}\n{js_weak_cnt}\n{js_is_unique}\n{js_ptr_eq}\n\
             const slot = (x) => ({{ $b: [x], $o: 0 }});\n\
             // 1. NativeRcNew fused + non-literal + deref + clone + counts + ptr_eq\n\
             const r1 = rc_new_fused(10, 20);\n\
             assert.deepStrictEqual(Object.keys(r1), ['$rc', '$wc', 'kind', 'dom']);\n\
             assert.strictEqual(r1.$rc, 1);\n\
             assert.strictEqual(r1.$wc, 1);\n\
             assert.strictEqual(rc_deref_kind(slot(r1)), 10);\n\
             assert.strictEqual(rc_strong_count(slot(r1)), 1);\n\
             assert.strictEqual(rc_weak_count(slot(r1)), 0);\n\
             assert.strictEqual(rc_is_unique(slot(r1)), true);\n\
             const r1c = rc_clone(slot(r1));\n\
             assert.strictEqual(rc_ptr_eq(slot(r1), slot(r1c)), true);\n\
             assert.strictEqual(rc_strong_count(slot(r1)), 2);\n\
             assert.strictEqual(rc_is_unique(slot(r1)), false);\n\
             const src = {{ kind: 30, dom: 40 }};\n\
             const r2 = rc_new_var(src);\n\
             assert.strictEqual(rc_ptr_eq(slot(r1), slot(r2)), false);\n\
             assert.notStrictEqual(r2, src, 'non-literal NativeRcNew must allocate fresh intrusive cell');\n\
             assert.deepStrictEqual(Object.keys(r2), ['$rc', '$wc', 'kind', 'dom']);\n\
             assert.strictEqual(r2.kind, 30);\n\
             assert.strictEqual(r2.dom, 40);\n\
             // 2. Rc::new_cyclic + Weak::upgrade before & after init + identical Hidden Class keys\n\
             const cycW = rc_cyc_alloc();\n\
             assert.deepStrictEqual(Object.keys(cycW), ['$rc', '$wc', 'kind', 'dom']);\n\
             assert.strictEqual(cycW.$rc, 0);\n\
             assert.strictEqual(cycW.$wc, 1);\n\
             assert.strictEqual(cycW.kind, undefined);\n\
             assert.strictEqual(wk_upgrade(slot(cycW)), null);\n\
             const cycR = rc_cyc_init(cycW, 77, 88);\n\
             assert.strictEqual(cycR, cycW);\n\
             assert.strictEqual(cycR.$rc, 1);\n\
             assert.strictEqual(cycR.$wc, 1);\n\
             assert.strictEqual(cycR.kind, 77);\n\
             assert.strictEqual(cycR.dom, 88);\n\
             const upg = wk_upgrade(slot(cycW));\n\
             assert.strictEqual(upg, cycR);\n\
             assert.strictEqual(cycR.$rc, 2);\n\
             // 3. Rc::drop with live Weak: drop_glue sees live fields + $rc === 0, then clears fields!\n\
             const rDrop = rc_new_fused(111, 222);\n\
             const wDrop = rc_downgrade(slot(rDrop));\n\
             assert.strictEqual(rDrop.$wc, 2);\n\
             const pBefore = rc_as_ptr(slot(rDrop));\n\
             assert.strictEqual(pBefore.$b[pBefore.$o], rDrop);\n\
             assert.strictEqual(pBefore.$b[pBefore.$o].kind, 111);\n\
             assert.strictEqual(wk_as_ptr(slot(wDrop)), pBefore);\n\
             rc_drop(slot(rDrop));\n\
             assert.strictEqual(dropEvents.length, 1);\n\
             assert.deepStrictEqual(dropEvents[0], {{ rc: 0, wc: 2, kind: 111, dom: 222, upg: null }});\n\
             assert.strictEqual(rDrop.$rc, 0);\n\
             assert.strictEqual(rDrop.$wc, 1);\n\
             assert.strictEqual(rDrop.kind, 111, 'primitive u32 field must be skipped on clear');\n\
             assert.strictEqual(rDrop.dom, undefined, 'live Weak must not retain GC-holding dom field');\n\
             assert.deepStrictEqual(Object.keys(rDrop), ['$rc', '$wc', 'kind', 'dom']);\n\
             assert.strictEqual(wk_upgrade(slot(wDrop)), null);\n\
             assert.strictEqual(wk_as_ptr(slot(wDrop)), pBefore, 'Weak::as_ptr keeps exact identity after Rc::drop');\n\
             assert.strictEqual(wk_from_raw(wk_as_ptr(slot(wDrop))), wDrop);\n\
             assert.strictEqual(wk_from_raw(4294967295), __rt.rc_dead_cell());\n\
             wk_drop(slot(wDrop));\n\
             assert.strictEqual(wDrop.$wc, 0);\n\
             assert.strictEqual('$v' in wDrop, false, 'Weak::drop must never add $v onto intrusive cell');\n\
             // 4. Rc::drop with panic unwind still decrements $wc and clears GC fields\n\
             const rPan = rc_new_fused(5, 6);\n\
             const wPan = rc_downgrade(slot(rPan));\n\
             shouldThrowInDrop = true;\n\
             assert.throws(() => rc_drop_unwind(slot(rPan)), /drop-panic/);\n\
             shouldThrowInDrop = false;\n\
             assert.strictEqual(rPan.$rc, 0);\n\
             assert.strictEqual(rPan.$wc, 1);\n\
             assert.strictEqual(rPan.kind, 5);\n\
             assert.strictEqual(rPan.dom, undefined);\n\
             assert.strictEqual(wk_upgrade(slot(wPan)), null);\n\
             // 5. Rc::try_unwrap: Ok has NO $rc/$wc keys; Err keeps rc intact; live Weak clears GC fields\n\
             const rUnwrap = rc_new_fused(90, 91);\n\
             const wUnwrap = rc_downgrade(slot(rUnwrap));\n\
             rUnwrap.$rc = 2;\n\
             const errRes = rc_try_take(rUnwrap);\n\
             assert.strictEqual(errRes.TAG, 1);\n\
             assert.strictEqual(errRes[0], rUnwrap);\n\
             assert.strictEqual(rUnwrap.$rc, 2);\n\
             rUnwrap.$rc = 1;\n\
             const okRes = rc_try_take(rUnwrap);\n\
             assert.strictEqual(okRes.TAG, 0);\n\
             assert.deepStrictEqual(Object.keys(okRes[0]), ['kind', 'dom']);\n\
             assert.strictEqual('$rc' in okRes[0], false);\n\
             assert.strictEqual('$wc' in okRes[0], false);\n\
             assert.strictEqual(okRes[0].kind, 90);\n\
             assert.strictEqual(okRes[0].dom, 91);\n\
             assert.strictEqual(rUnwrap.$rc, 0);\n\
             assert.strictEqual(rUnwrap.$wc, 1);\n\
             assert.strictEqual(rUnwrap.kind, 90);\n\
             assert.strictEqual(rUnwrap.dom, undefined);\n\
             assert.strictEqual(wk_upgrade(slot(wUnwrap)), null);\n\
             // 6. Rc::from_raw succeeds on intrusive cell and aborts on non-cell object\n\
             const rRaw = rc_new_fused(1, 2);\n\
             assert.strictEqual(rc_from_raw(rc_as_ptr(slot(rRaw))), rRaw);\n\
             assert.throws(() => rc_from_raw({{ kind: 1, dom: 2 }}), /ABORT:/);\n"
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node");
        assert!(
            out.status.success(),
            "Intrusive NativeRc Node lifecycle test failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Wave 8 Batch 2 Node.js verification of GC-only field clearing, compact inline drop delegation, non-weak fast path, and fail-closed guards"
    )]
    fn node_exec_intrusive_native_rc_gc_clear_compact_drop_and_non_weak_fast_path() {
        use crate::analysis::byte_views::ByteViewPlan;
        use crate::analysis::heap::native_rc::NativeRcPlan;
        use crate::analysis::heap::HeapPlan;
        use crate::lower::js::host::{DropGlueIndex, ItemEntry, ItemIndex};
        use crate::lower::js::unsize::VtableIndex;
        use crate::lower::{LowerInput, WholeProgramPlans};
        use mires_jir_ssa::repr::{FuncBuilder, OpKind, RCallee};
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{
            Body, BodySemantic, CallSemantic, DirectItemRef, DropGlue, DropGlueLoop, FnBody,
            StandardOperation,
        };
        use mires_object::jir::types::{
            AdtKind, DropKind, EnumBoundaryKind, EnumMeta, EnumTagLayout, FieldDescriptor,
            FieldIdx, FieldKey, FloatWidth, HeapAllocator, IntFacts, IntWidth, JsFacts, JsShape,
            LayoutFacts, NominalAbi, PinnedBoundary, PointerForm, StructCandidate, StructMeta,
            TypeDescriptor, TypeKind, VariantDescriptor, VariantIdx, WireEnumRepr,
        };
        use std::num::NonZeroU64;

        let mut interns = Interns::new();
        let nz1 = NonZeroU64::new(1).unwrap();
        let nz4 = NonZeroU64::new(4).unwrap();
        let nz8 = NonZeroU64::new(8).unwrap();
        const O: OriginId = OriginId(0);

        let unit_ty = TypeId(1);
        let bool_ty = TypeId(2);
        let u32_ty = TypeId(3);
        let f64_ty = TypeId(4);
        let char_ty = TypeId(5);
        let fieldless_ty = TypeId(6);
        let opt_u32_ty = TypeId(7);
        let gc_obj_ty = TypeId(8);
        let ind_cell_bool_ty = TypeId(9);
        let opt_gc_ty = TypeId(10);
        let opaque_js_ty = TypeId(11);
        let ref_str_ty = TypeId(12);
        let str_ty = TypeId(13);
        let errbox_ty = TypeId(14);
        let big_struct_ty = TypeId(20);
        let small_struct_ty = TypeId(21);
        let prim_only_ty = TypeId(22);
        let global_ty = TypeId(30);
        let inner_big_ty = TypeId(31);
        let ptr_inner_big_ty = TypeId(32);
        let rc_big_ty = TypeId(33);
        let mut_rc_big_ty = TypeId(34);
        let opt_rc_big_ty = TypeId(35);
        let inner_small_ty = TypeId(36);
        let ptr_inner_small_ty = TypeId(37);
        let rc_small_ty = TypeId(38);
        let inner_prim_ty = TypeId(39);
        let ptr_inner_prim_ty = TypeId(40);
        let rc_prim_ty = TypeId(41);

        let s_global = interns.intern_str("Global");
        let s_inner = interns.intern_str("RcInner");
        let s_rc = interns.intern_str("Rc");
        let s_strong = interns.intern_str("strong");
        let s_weak_f = interns.intern_str("weak");
        let s_val = interns.intern_str("value");
        let s_ptr = interns.intern_str("ptr");
        let s_alloc = interns.intern_str("alloc");
        let s_opt = interns.intern_str("Option");
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_res = interns.intern_str("Result");
        let s_ok = interns.intern_str("Ok");
        let s_err = interns.intern_str("Err");
        let s_fl = interns.intern_str("FlagEnum");
        let s_a = interns.intern_str("A");
        let s_b = interns.intern_str("B");
        let s_gc = interns.intern_str("GcObj");
        let s_cell = interns.intern_str("IndirectCellBool");
        let s_opaque = interns.intern_str("JsVal");
        let s_big = interns.intern_str("BigIntrusive");
        let s_small = interns.intern_str("SmallIntrusive");
        let s_prim = interns.intern_str("PrimOnly");
        let s_hook = interns.intern_str("rc_hook");
        let s_dg_rc_big = interns.intern_str("drop_rc_big");
        let s_dg_opt_rc_big = interns.intern_str("drop_opt_rc_big");
        let s_dg_rc_small = interns.intern_str("drop_rc_small");
        let s_dg_rc_prim = interns.intern_str("drop_rc_prim");

        // Field names
        let f_u32 = interns.intern_str("p_u32");
        let f_f64 = interns.intern_str("p_f64");
        let f_bool = interns.intern_str("p_bool");
        let f_char = interns.intern_str("p_char");
        let f_fl = interns.intern_str("p_fl");
        let f_opt_u32 = interns.intern_str("p_opt_u32");
        let f_gc0 = interns.intern_str("gc_obj");
        let f_gc1 = interns.intern_str("gc_cell");
        let f_gc2 = interns.intern_str("gc_opt");
        let f_gc3 = interns.intern_str("gc_opaque");
        let f_gc4 = interns.intern_str("gc_str");
        let f_gc5 = interns.intern_str("gc_errbox");

        interns.types.insert(TypeDescriptor {
            id: unit_ty,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(unit_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: bool_ty,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, nz1),
            js: JsFacts::plain(bool_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(u32_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: f64_ty,
            name: None,
            kind: TypeKind::Float(FloatWidth::F64),
            layout: LayoutFacts::sized(8, nz8),
            js: JsFacts::plain(f64_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: char_ty,
            name: None,
            kind: TypeKind::Char,
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(char_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: fieldless_ty,
            name: Some(s_fl),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_a,
                            logical_discr: 0,
                            fields: IndexVec::new(),
                        },
                        VariantDescriptor {
                            name: s_b,
                            logical_discr: 1,
                            fields: IndexVec::new(),
                        },
                    ]),
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(1, nz1),
            js: JsFacts {
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: true }),
                ..JsFacts::plain(fieldless_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: opt_u32_ty,
            name: Some(s_opt),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 40,
                },
                args: vec![u32_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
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
                                ty: u32_ty,
                                offset: 0,
                            }]),
                        },
                    ]),
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta {
                        boundary_kind: EnumBoundaryKind::Option,
                        ..EnumMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(8, nz4),
            js: JsFacts {
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                ..JsFacts::plain(opt_u32_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: gc_obj_ty,
            name: Some(s_gc),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: 2,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_gc,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_val),
                        ty: u32_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(gc_obj_ty)
            },
        });
        // Non-unboxed indirect `Cell<bool>` (`is_indirect: true`): MUST be treated as GC-holding!
        interns.types.insert(TypeDescriptor {
            id: ind_cell_bool_ty,
            name: Some(s_cell),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: 3,
                },
                args: vec![bool_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_cell,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_val),
                        ty: bool_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(1, nz1),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(ind_cell_bool_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: opt_gc_ty,
            name: Some(s_opt),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 40,
                },
                args: vec![gc_obj_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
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
                                ty: gc_obj_ty,
                                offset: 0,
                            }]),
                        },
                    ]),
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta {
                        boundary_kind: EnumBoundaryKind::Option,
                        ..EnumMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                ..JsFacts::plain(opt_gc_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: opaque_js_ty,
            name: Some(s_opaque),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: 4,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_opaque,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: mires_object::jir::types::StructBoundaryKind::Opaque,
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(opaque_js_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: str_ty,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unsized_layout(0, nz1),
            js: JsFacts::plain(str_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: ref_str_ty,
            name: None,
            kind: TypeKind::Reference {
                mutable: false,
                pointee: str_ty,
            },
            layout: LayoutFacts::sized(8, nz4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::FatSlice),
                ..JsFacts::plain(ref_str_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: errbox_ty,
            name: Some(s_res),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 41,
                },
                args: vec![u32_ty, gc_obj_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_ok,
                            logical_discr: 0,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: u32_ty,
                                offset: 0,
                            }]),
                        },
                        VariantDescriptor {
                            name: s_err,
                            logical_discr: 1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: gc_obj_ty,
                                offset: 0,
                            }]),
                        },
                    ]),
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: Some(VariantIdx(0)),
                    tag_key: None,
                    meta: EnumMeta {
                        boundary_kind: EnumBoundaryKind::Result,
                        ..EnumMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(8, nz4),
            js: JsFacts {
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                ..JsFacts::plain(errbox_ty)
            },
        });

        // BigIntrusive: 6 primitive fields (skipped) + 6 GC-holding fields (> 4 -> compact drop!)
        interns.types.insert(TypeDescriptor {
            id: big_struct_ty,
            name: Some(s_big),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: 20,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_big,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(f_u32),
                            ty: u32_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_f64),
                            ty: f64_ty,
                            offset: 8,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_bool),
                            ty: bool_ty,
                            offset: 16,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_char),
                            ty: char_ty,
                            offset: 20,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_fl),
                            ty: fieldless_ty,
                            offset: 24,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_opt_u32),
                            ty: opt_u32_ty,
                            offset: 28,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_gc0),
                            ty: gc_obj_ty,
                            offset: 36,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_gc1),
                            ty: ind_cell_bool_ty,
                            offset: 40,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_gc2),
                            ty: opt_gc_ty,
                            offset: 44,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_gc3),
                            ty: opaque_js_ty,
                            offset: 48,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_gc4),
                            ty: ref_str_ty,
                            offset: 52,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_gc5),
                            ty: errbox_ty,
                            offset: 60,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(68, nz8).with_drop(DropKind::Own),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(big_struct_ty)
            },
        });
        // SmallIntrusive: 2 primitive fields + 2 GC fields (<= 4 -> stays inline!)
        interns.types.insert(TypeDescriptor {
            id: small_struct_ty,
            name: Some(s_small),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: 21,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_small,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(f_u32),
                            ty: u32_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_bool),
                            ty: bool_ty,
                            offset: 4,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_gc0),
                            ty: gc_obj_ty,
                            offset: 8,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_gc3),
                            ty: opaque_js_ty,
                            offset: 12,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, nz4).with_drop(DropKind::Own),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(small_struct_ty)
            },
        });
        // PrimOnly: 2 primitive fields, 0 GC fields (no `if ((c.$wc -= 1) > 0)` clear block!)
        interns.types.insert(TypeDescriptor {
            id: prim_only_ty,
            name: Some(s_prim),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: 22,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_prim,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(f_u32),
                            ty: u32_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_f64),
                            ty: f64_ty,
                            offset: 8,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, nz8).with_drop(DropKind::Own),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(prim_only_ty)
            },
        });

        interns.types.insert(TypeDescriptor {
            id: global_ty,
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
            js: JsFacts::plain(global_ty),
        });

        let mut add_rc = |inner_id: TypeId, ptr_id: TypeId, rc_id: TypeId, pt_ty: TypeId| {
            interns.types.insert(TypeDescriptor {
                id: inner_id,
                name: Some(s_inner),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 2,
                    },
                    args: vec![pt_ty],
                    abi: NominalAbi::C,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_inner,
                        fields: IndexVec::from(vec![
                            FieldDescriptor {
                                key: FieldKey::Name(s_strong),
                                ty: u32_ty,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(s_weak_f),
                                ty: u32_ty,
                                offset: 4,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(s_val),
                                ty: pt_ty,
                                offset: 8,
                            },
                        ]),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(16, nz4),
                js: JsFacts {
                    is_indirect: true,
                    ..JsFacts::plain(inner_id)
                },
            });
            interns.types.insert(TypeDescriptor {
                id: ptr_id,
                name: None,
                kind: TypeKind::RawPointer {
                    mutable: false,
                    pointee: inner_id,
                },
                layout: LayoutFacts::sized(4, nz4),
                js: JsFacts {
                    shape: JsShape::Pointer(PointerForm::Slot),
                    ..JsFacts::plain(ptr_id)
                },
            });
            interns.types.insert(TypeDescriptor {
                id: rc_id,
                name: Some(s_rc),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 3,
                    },
                    args: vec![pt_ty, global_ty],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_rc,
                        fields: IndexVec::from(vec![
                            FieldDescriptor {
                                key: FieldKey::Name(s_ptr),
                                ty: ptr_id,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(s_alloc),
                                ty: global_ty,
                                offset: 4,
                            },
                        ]),
                        meta: StructMeta {
                            candidate: StructCandidate::Rc(HeapAllocator::Global),
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(4, nz4).with_drop(DropKind::Own),
                js: JsFacts {
                    is_indirect: false,
                    ..JsFacts::plain(rc_id)
                },
            });
        };
        add_rc(inner_big_ty, ptr_inner_big_ty, rc_big_ty, big_struct_ty);
        add_rc(
            inner_small_ty,
            ptr_inner_small_ty,
            rc_small_ty,
            small_struct_ty,
        );
        add_rc(inner_prim_ty, ptr_inner_prim_ty, rc_prim_ty, prim_only_ty);

        interns.types.insert(TypeDescriptor {
            id: mut_rc_big_ty,
            name: None,
            kind: TypeKind::Reference {
                mutable: true,
                pointee: rc_big_ty,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..JsFacts::plain(mut_rc_big_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: opt_rc_big_ty,
            name: Some(s_opt),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 40,
                },
                args: vec![rc_big_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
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
                                ty: rc_big_ty,
                                offset: 0,
                            }]),
                        },
                    ]),
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta {
                        boundary_kind: EnumBoundaryKind::Option,
                        ..EnumMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, nz4).with_drop(DropKind::Structural),
            js: JsFacts {
                is_indirect: false,
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                ..JsFacts::plain(opt_rc_big_ty)
            },
        });
        interns.types.set_specialized_enum_repr(
            opt_u32_ty,
            SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
            },
        );
        interns.types.set_specialized_enum_repr(
            opt_gc_ty,
            SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
            },
        );
        interns.types.set_specialized_enum_repr(
            errbox_ty,
            SpecializedEnumRepr::ErrBox {
                ok_variant: VariantIdx(0),
                ok_field: FieldIdx(0),
                err_variant: VariantIdx(1),
                err_field: FieldIdx(0),
            },
        );
        interns.types.set_specialized_enum_repr(
            opt_rc_big_ty,
            SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
            },
        );

        // Verify exact GC-field classification!
        assert_eq!(
            extract_intrusive_struct_gc_field_keys(&interns.types, &interns, big_struct_ty),
            vec![
                "gc_obj",
                "gc_cell",
                "gc_opt",
                "gc_opaque",
                "gc_str",
                "gc_errbox",
            ],
            "only GC-holding fields (indirect struct, indirect Cell<bool>, NullNiche<GcObj>, Opaque, &str, ErrBox) must be cleared; primitives & NullNiche<u32> must be skipped"
        );
        assert_eq!(
            extract_intrusive_struct_gc_field_keys(&interns.types, &interns, small_struct_ty),
            vec!["gc_obj", "gc_opaque"]
        );
        assert!(
            extract_intrusive_struct_gc_field_keys(&interns.types, &interns, prim_only_ty)
                .is_empty(),
            "all-primitive struct must have 0 GC-holding fields"
        );

        let s_take_rc = interns.intern_str("take_rc_big");

        let mk_item = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 7,
                local_hash: h,
            },
            instantiation: 0,
        };

        let heap_observed = HeapPlan::test_unregistered().with_intrusive_native_rc(
            BTreeSet::from([rc_big_ty, rc_small_ty, rc_prim_ty]),
            BTreeSet::from([big_struct_ty, small_struct_ty, prim_only_ty]),
        );
        let heap_unobserved = heap_observed
            .clone()
            .with_native_rc_plan(NativeRcPlan::empty());

        let mut drop_glue = DropGlueIndex::new();
        drop_glue.insert(big_struct_ty, "drop_big_payload".to_owned());
        drop_glue.insert(small_struct_ty, "drop_small_payload".to_owned());
        drop_glue.insert(prim_only_ty, "drop_prim_payload".to_owned());
        drop_glue.insert(rc_big_ty, "drop_rc_big".to_owned());
        drop_glue.insert(rc_small_ty, "drop_rc_small".to_owned());
        drop_glue.insert(rc_prim_ty, "drop_rc_prim".to_owned());

        let mut items = ItemIndex::new();
        items.insert(
            mk_item(500),
            ItemEntry {
                name: "drop_rc_big".to_owned(),
                params: Some(1),
                result: Some(unit_ty),
                arguments: vec![mut_rc_big_ty],
                caller_location: false,
                caller_location_def: None,
                is_core: true,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
        let mut items_bad_abi = ItemIndex::new();
        items_bad_abi.insert(
            mk_item(500),
            ItemEntry {
                name: "drop_rc_big".to_owned(),
                params: Some(2),
                result: Some(unit_ty),
                arguments: vec![mut_rc_big_ty],
                caller_location: true,
                caller_location_def: None,
                is_core: true,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );

        let empty_vtables = VtableIndex::new();
        let opts = crate::opts::Opts::default()
            .with_optimizer(crate::opts::OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));

        let plans_obs = WholeProgramPlans {
            items: &items,
            drop_glue: &drop_glue,
            vtables: &empty_vtables,
            byte_views: ByteViewPlan::ProxyFreeElideScalar,
            heap: &heap_observed,
            track_panic_unwind: false,
            ..WholeProgramPlans::default()
        };
        let plans_unobs_unwind = WholeProgramPlans {
            heap: &heap_unobserved,
            track_panic_unwind: true,
            ..plans_obs
        };
        let plans_bad_abi = WholeProgramPlans {
            items: &items_bad_abi,
            ..plans_obs
        };

        let lower_one =
            |name: &str, func: Func, semantic: BodySemantic, plans: &WholeProgramPlans<'_>| {
                let body = Body::Function(FnBody {
                    item: func.item,
                    locals: IndexVec::new(),
                    blocks: IndexVec::new(),
                    semantic,
                    signature: func.sig.clone(),
                });
                let summary = ItemSummary::synthetic_available(JsName::from(name), None);
                let js_name = JsName::new(name.to_owned());
                let input = LowerInput {
                    name: &js_name,
                    summary: &summary,
                    body: crate::item::BodyRef::Decoded(&body),
                    origins: None,
                    interns: &interns,
                    table: &interns.types,
                    opts: &opts,
                    call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                    str_repr: crate::lower::StrWireRepr::Bytes,
                    origin_object: None,
                    plans,
                    ascii: None,
                };
                let verified = func
                    .into_verified::<crate::jir::repr::AnyStage>(input.table)
                    .expect("valid func");
                let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lower");
                jsast::stmt_to_string(&lowered.decl)
            };

        // Canonical `DropGlue(Rc<BigIntrusive>)` lowered via `try_lower_native_rc_drop_glue`
        let f_canon_rc_big = {
            let mut b = FuncBuilder::new(
                mk_item(500),
                Signature {
                    arguments: vec![mut_rc_big_ty],
                    result: unit_ty,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let p = b.param(mut_rc_big_ty, O);
            b.effect(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(501),
                        link_name: s_hook,
                    },
                    args: vec![p],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcDrop),
                },
                O,
            );
            b.terminate(e, RTerm::Return(None));
            b.finish()
        };

        let mk_drop_op_fn =
            |hash: u64, arg_ty: TypeId, dg_sym: mires_object::jir::interns::StrId| {
                let mut b = FuncBuilder::new(
                    mk_item(hash),
                    Signature {
                        arguments: vec![arg_ty],
                        result: unit_ty,
                        abi: AbiSignature {
                            parameters: 1,
                            ..AbiSignature::default()
                        },
                    },
                );
                let e = FuncBuilder::ENTRY;
                let p = b.param(arg_ty, O);
                let cell = b.cell(arg_ty, false, O);
                b.effect(e, OpKind::CellAlloc(cell), O);
                b.effect(e, OpKind::CellStore { cell, v: p }, O);
                b.effect(
                    e,
                    OpKind::Drop {
                        root: Root::Cell(cell),
                        path: Vec::new(),
                        glue: DropGlue::Direct(DirectItemRef {
                            item: mk_item(hash + 100),
                            link_name: dg_sym,
                        }),
                    },
                    O,
                );
                b.terminate(e, RTerm::Return(None));
                b.finish()
            };

        let js_canon_rc_big = lower_one(
            "drop_rc_big",
            f_canon_rc_big,
            BodySemantic::DropGlue {
                ty: rc_big_ty,
                loop_bound: DropGlueLoop::General,
            },
            &plans_obs,
        );
        let js_inline_big = lower_one(
            "inline_drop_big",
            mk_drop_op_fn(600, rc_big_ty, s_dg_rc_big),
            BodySemantic::Ordinary,
            &plans_obs,
        );
        let js_inline_opt_big = lower_one(
            "inline_drop_opt_big",
            mk_drop_op_fn(601, opt_rc_big_ty, s_dg_opt_rc_big),
            BodySemantic::Ordinary,
            &plans_obs,
        );
        let js_inline_small = lower_one(
            "inline_drop_small",
            mk_drop_op_fn(602, rc_small_ty, s_dg_rc_small),
            BodySemantic::Ordinary,
            &plans_obs,
        );
        let js_inline_prim = lower_one(
            "inline_drop_prim",
            mk_drop_op_fn(603, rc_prim_ty, s_dg_rc_prim),
            BodySemantic::Ordinary,
            &plans_obs,
        );
        let js_inline_big_unobs = lower_one(
            "inline_drop_big_unobs",
            mk_drop_op_fn(604, rc_big_ty, s_dg_rc_big),
            BodySemantic::Ordinary,
            &plans_unobs_unwind,
        );
        // Fail-closed negative: self-recursion guard & bad ABI fall back to inline drop.
        let js_self_guard = lower_one(
            "drop_rc_big",
            mk_drop_op_fn(605, rc_big_ty, s_dg_rc_big),
            BodySemantic::Ordinary,
            &plans_obs,
        );
        let js_bad_abi = lower_one(
            "inline_drop_big_bad_abi",
            mk_drop_op_fn(606, rc_big_ty, s_dg_rc_big),
            BodySemantic::Ordinary,
            &plans_bad_abi,
        );
        // Cross-CGU DropGlue(Rc<Big>): `*mut Rc<Big>` TypeId absent from caller's `TypeTable`,
        // AND ThinLTO summary entry with empty `arguments` / `result: None` MUST both delegate!
        let mut items_cross_cgu = ItemIndex::new();
        items_cross_cgu.insert(
            mk_item(500),
            ItemEntry {
                name: "drop_rc_big".to_owned(),
                params: Some(1),
                result: Some(TypeId(99_998)),
                arguments: vec![TypeId(99_999)],
                caller_location: false,
                caller_location_def: None,
                is_core: true,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
        let plans_cross_cgu = WholeProgramPlans {
            items: &items_cross_cgu,
            ..plans_obs
        };
        let js_cross_cgu = lower_one(
            "inline_drop_big_cross_cgu",
            mk_drop_op_fn(607, rc_big_ty, s_dg_rc_big),
            BodySemantic::Ordinary,
            &plans_cross_cgu,
        );
        let mut items_thin_summary = ItemIndex::new();
        items_thin_summary.insert(
            mk_item(500),
            ItemEntry {
                name: "drop_rc_big".to_owned(),
                params: Some(1),
                result: None,
                arguments: Vec::new(),
                caller_location: false,
                caller_location_def: None,
                is_core: true,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
        let plans_thin_summary = WholeProgramPlans {
            items: &items_thin_summary,
            ..plans_obs
        };
        let js_thin_summary = lower_one(
            "inline_drop_big_thin_summary",
            mk_drop_op_fn(608, rc_big_ty, s_dg_rc_big),
            BodySemantic::Ordinary,
            &plans_thin_summary,
        );
        // Negative: known wrong-pointee `arg0` present in `self.table` MUST fail closed!
        let mut items_wrong_arg = ItemIndex::new();
        items_wrong_arg.insert(
            mk_item(500),
            ItemEntry {
                name: "drop_rc_big".to_owned(),
                params: Some(1),
                result: Some(unit_ty),
                arguments: vec![u32_ty],
                caller_location: false,
                caller_location_def: None,
                is_core: true,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
        let plans_wrong_arg = WholeProgramPlans {
            items: &items_wrong_arg,
            ..plans_obs
        };
        let js_wrong_arg = lower_one(
            "inline_drop_big_wrong_arg",
            mk_drop_op_fn(609, rc_big_ty, s_dg_rc_big),
            BodySemantic::Ordinary,
            &plans_wrong_arg,
        );
        // `NativeRcDrop` call inside an ordinary caller delegates to `drop_rc_big` directly
        // without slot boxing; inside `StandardOperation::RcDrop` itself it stays inline.
        let mk_native_rc_drop_call_fn = |hash: u64| {
            let mut b = FuncBuilder::new(
                mk_item(hash),
                Signature {
                    arguments: vec![mut_rc_big_ty],
                    result: unit_ty,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let p = b.param(mut_rc_big_ty, O);
            b.effect(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(501),
                        link_name: s_hook,
                    },
                    args: vec![p],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcDrop),
                },
                O,
            );
            b.terminate(e, RTerm::Return(None));
            b.finish()
        };
        let js_call_drop_big = lower_one(
            "call_native_rc_drop_big",
            mk_native_rc_drop_call_fn(610),
            BodySemantic::Ordinary,
            &plans_obs,
        );
        // Boxed local cell `e = [rc]` (from a call/clone, not a param cell) borrowed by
        // `drop_inline` (`BorrowView(Root::Cell)` + `NativeRcDrop`) must NOT escape `e` into
        // `drop_rc_big({ $b: e, $o: 0 })`: `fn_opt` + `post_opt` (`slot_deref` +
        // `unbox_single_slot_cell_arrays`) must unbox `e` completely so the hot `$rc > 1` path
        // does ZERO `[rc]` or `{ $b, $o }` heap allocations.
        let f_local_cell_drop_big = {
            let mut b = FuncBuilder::new(
                mk_item(612),
                Signature {
                    arguments: vec![rc_big_ty],
                    result: u32_ty,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let p = b.param(rc_big_ty, O);
            let local_rc = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(503),
                        link_name: s_take_rc,
                    },
                    args: vec![p],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                rc_big_ty,
                O,
            );
            let cell = b.cell(rc_big_ty, true, O);
            b.effect(e, OpKind::CellAlloc(cell), O);
            b.effect(e, OpKind::CellStore { cell, v: local_rc }, O);
            let r_deref = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: false,
                },
                mut_rc_big_ty,
                O,
            );
            let d = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(502),
                        link_name: s_hook,
                    },
                    args: vec![r_deref],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcDeref),
                },
                big_struct_ty,
                O,
            );
            let field_val = b.op(
                e,
                OpKind::Field {
                    base: d,
                    variant: None,
                    field: 0,
                },
                u32_ty,
                O,
            );
            let r_drop = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: true,
                },
                mut_rc_big_ty,
                O,
            );
            b.effect(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(501),
                        link_name: s_hook,
                    },
                    args: vec![r_drop],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcDrop),
                },
                O,
            );
            b.terminate(e, RTerm::Return(Some(field_val)));
            b.finish()
        };
        let js_local_cell_drop_big = lower_one(
            "local_cell_native_rc_drop_big",
            f_local_cell_drop_big,
            BodySemantic::Ordinary,
            &plans_obs,
        );
        // Unfused multi-use `BorrowView(Root::Cell)` shared across `NativeRcDeref` + `NativeRcDrop`
        // must also unbox the local cell completely.
        let f_local_cell_shared_borrow_drop = {
            let mut b = FuncBuilder::new(
                mk_item(613),
                Signature {
                    arguments: vec![rc_big_ty],
                    result: u32_ty,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let p = b.param(rc_big_ty, O);
            let local_rc = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(503),
                        link_name: s_take_rc,
                    },
                    args: vec![p],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                rc_big_ty,
                O,
            );
            let cell = b.cell(rc_big_ty, true, O);
            b.effect(e, OpKind::CellAlloc(cell), O);
            b.effect(e, OpKind::CellStore { cell, v: local_rc }, O);
            let r_shared = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: true,
                },
                mut_rc_big_ty,
                O,
            );
            let d = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(502),
                        link_name: s_hook,
                    },
                    args: vec![r_shared],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcDeref),
                },
                big_struct_ty,
                O,
            );
            let field_val = b.op(
                e,
                OpKind::Field {
                    base: d,
                    variant: None,
                    field: 0,
                },
                u32_ty,
                O,
            );
            b.effect(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(501),
                        link_name: s_hook,
                    },
                    args: vec![r_shared],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcDrop),
                },
                O,
            );
            b.terminate(e, RTerm::Return(Some(field_val)));
            b.finish()
        };
        let js_local_cell_shared_borrow_drop = lower_one(
            "local_cell_shared_borrow_drop_big",
            f_local_cell_shared_borrow_drop,
            BodySemantic::Ordinary,
            &plans_obs,
        );
        let mut items_with_rc_drop_self = items.clone();
        items_with_rc_drop_self.insert(
            mk_item(611),
            ItemEntry {
                name: "alloc_rc_drop_big".to_owned(),
                params: Some(1),
                result: Some(unit_ty),
                arguments: vec![mut_rc_big_ty],
                caller_location: false,
                caller_location_def: None,
                is_core: true,
                is_zst_closure_receiver: false,
                standard: Some(StandardOperation::RcDrop),
            },
        );
        let js_rc_drop_self = {
            let func = mk_native_rc_drop_call_fn(611);
            let body = Body::Function(FnBody {
                item: func.item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Standard(StandardOperation::RcDrop),
                signature: func.sig.clone(),
            });
            let summary = ItemSummary::synthetic_available(
                JsName::from("alloc_rc_drop_big"),
                Some(mk_item(611)),
            );
            let js_name = JsName::new("alloc_rc_drop_big".to_owned());
            let plans_self = WholeProgramPlans {
                items: &items_with_rc_drop_self,
                ..plans_obs
            };
            let input = LowerInput {
                name: &js_name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                str_repr: crate::lower::StrWireRepr::Bytes,
                origin_object: None,
                plans: &plans_self,
                ascii: None,
            };
            let verified = func
                .into_verified::<crate::jir::repr::AnyStage>(input.table)
                .expect("valid func");
            let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lower");
            jsast::stmt_to_string(&lowered.decl)
        };

        // 1. Canonical DropGlue(Rc<BigIntrusive>) clears ONLY GC fields, NEVER primitive fields!
        for prim_key in ["p_u32", "p_f64", "p_bool", "p_char", "p_fl", "p_opt_u32"] {
            assert!(
                !js_canon_rc_big.contains(&format!(".{prim_key} = undefined")),
                "canonical DropGlue must NOT clear primitive field {prim_key}:\n{js_canon_rc_big}"
            );
        }
        for gc_key in [
            "gc_obj",
            "gc_cell",
            "gc_opt",
            "gc_opaque",
            "gc_str",
            "gc_errbox",
        ] {
            assert!(
                js_canon_rc_big.contains(&format!(".{gc_key} = undefined")),
                "canonical DropGlue MUST clear GC field {gc_key}:\n{js_canon_rc_big}"
            );
        }

        // 2. Large intrusive inline drops delegate cold `$rc === 1` path to `drop_rc_big`!
        assert!(
            js_inline_big.contains("drop_rc_big(") && !js_inline_big.contains(".gc_obj = undefined"),
            "large intrusive Rc<Big> inline drop must delegate cold path to drop_rc_big:\n{js_inline_big}"
        );
        assert!(
            js_inline_opt_big.contains("drop_rc_big(")
                && !js_inline_opt_big.contains(".gc_obj = undefined"),
            "large intrusive Option<Rc<Big>> inline drop must delegate cold path to drop_rc_big:\n{js_inline_opt_big}"
        );

        // 3. Small intrusive struct (2 GC fields <= 4) stays inline with NO call to `drop_rc_small`!
        assert!(
            !js_inline_small.contains("drop_rc_small(")
                && js_inline_small.contains("drop_small_payload(")
                && js_inline_small.contains(".gc_obj = undefined")
                && !js_inline_small.contains(".p_u32 = undefined"),
            "small intrusive Rc<Small> must stay inline and skip primitive clears:\n{js_inline_small}"
        );

        // 4. All-primitive intrusive struct skips `> 0` clear block altogether!
        assert!(
            !js_inline_prim.contains("drop_rc_prim(")
                && js_inline_prim.contains("drop_prim_payload(")
                && js_inline_prim.contains(".$wc -= 1")
                && !js_inline_prim.contains("> 0")
                && !js_inline_prim.contains(".p_u32 = undefined"),
            "all-primitive intrusive struct must emit bare $wc -= 1 without field clears:\n{js_inline_prim}"
        );

        // 5. Non-count-observed large intrusive struct emits compact inline drop with ZERO $wc/clears/try!
        assert!(
            !js_inline_big_unobs.contains("drop_rc_big(")
                && js_inline_big_unobs.contains("drop_big_payload(")
                && !js_inline_big_unobs.contains("$wc")
                && !js_inline_big_unobs.contains("try")
                && !js_inline_big_unobs.contains("undefined"),
            "non-count-observed Rc<Big> must skip $wc, field clears, try/catch, and delegation:\n{js_inline_big_unobs}"
        );

        // 6. Fail-closed negative checks: self-recursion guard & bad ABI stay inline!
        assert!(
            js_self_guard.matches("drop_rc_big(").count() == 1
                && js_self_guard.contains("drop_big_payload("),
            "self-recursion guard must prevent drop_rc_big from calling itself:\n{js_self_guard}"
        );
        assert!(
            !js_bad_abi.contains("drop_rc_big(") && js_bad_abi.contains("drop_big_payload("),
            "incompatible DropGlue ABI must fail closed to inline drop:\n{js_bad_abi}"
        );
        assert!(
            js_cross_cgu.contains("drop_rc_big(") && !js_cross_cgu.contains(".gc_obj = undefined"),
            "cross-CGU DropGlue(Rc<Big>) with foreign arg/ret TypeIds MUST delegate:\n{js_cross_cgu}"
        );
        assert!(
            js_thin_summary.contains("drop_rc_big(")
                && !js_thin_summary.contains(".gc_obj = undefined"),
            "ThinLTO summary DropGlue(Rc<Big>) with empty arguments MUST delegate:\n{js_thin_summary}"
        );
        assert!(
            !js_wrong_arg.contains("drop_rc_big(") && js_wrong_arg.contains("drop_big_payload("),
            "known wrong-pointee arg0 in self.table MUST fail closed:\n{js_wrong_arg}"
        );
        assert!(
            js_call_drop_big.contains("drop_rc_big(")
                && !js_call_drop_big.contains("$b:")
                && !js_call_drop_big.contains(".gc_obj = undefined"),
            "ordinary NativeRcDrop call must delegate directly to drop_rc_big without re-boxing slot:\n{js_call_drop_big}"
        );
        for (label, js_local) in [
            ("fused local cell drop", &js_local_cell_drop_big),
            (
                "unfused shared borrow drop",
                &js_local_cell_shared_borrow_drop,
            ),
        ] {
            let before_if = js_local
                .split("if (")
                .next()
                .expect("cold drop branch must exist");
            assert!(
                !before_if.contains('[') && !before_if.contains("$b:"),
                "{label} MUST unbox local cell with ZERO array/slot allocation on hot path:\n{js_local}"
            );
            assert!(
                js_local.contains("drop_rc_big({ $b: [")
                    && !js_local.contains(".gc_obj = undefined"),
                "{label} MUST delegate cold $rc === 1 path to drop_rc_big via cold-only slot:\n{js_local}"
            );
        }
        assert!(
            !js_rc_drop_self.contains("drop_rc_big(")
                && js_rc_drop_self.contains("drop_big_payload("),
            "Rc::drop standard impl must NOT delegate back to DropGlue:\n{js_rc_drop_self}"
        );

        // 7. Execute canonical + compact inline + Option + small + prim + non-weak drops in Node.js!
        let script = format!(
            "'use strict';\n\
             const assert = require('node:assert/strict');\n\
             let bigDrops = 0, smallDrops = 0, primDrops = 0;\n\
             function drop_big_payload(x) {{ assert.strictEqual(x.$rc, 0); bigDrops++; }}\n\
             function drop_small_payload(x) {{ assert.strictEqual(x.$rc, 0); smallDrops++; }}\n\
             function drop_prim_payload(x) {{ assert.strictEqual(x.$rc, 0); primDrops++; }}\n\
             function take_rc_big(x) {{ return x; }}\n\
             {js_canon_rc_big}\n{js_inline_big}\n{js_inline_opt_big}\n\
             {js_inline_small}\n{js_inline_prim}\n{js_inline_big_unobs}\n\
             {js_call_drop_big}\n{js_local_cell_drop_big}\n{js_local_cell_shared_borrow_drop}\n\
             const mkBig = (rc, wc) => ({{ $rc: rc, $wc: wc, p_u32: 7, p_f64: 3.5, p_bool: true, p_char: 65, p_fl: 1, p_opt_u32: 99, gc_obj: {{ v: 1 }}, gc_cell: {{ value: true }}, gc_opt: {{ v: 2 }}, gc_opaque: {{ dom: 1 }}, gc_str: 'hello', gc_errbox: {{ e: 1 }} }});\n\
             // Hot path ($rc = 2 -> 1): does not drop or clear\n\
             const b1 = mkBig(2, 2);\n\
             inline_drop_big(b1);\n\
             assert.strictEqual(b1.$rc, 1);\n\
             assert.strictEqual(b1.$wc, 2);\n\
             assert.strictEqual(bigDrops, 0);\n\
             assert.notStrictEqual(b1.gc_obj, undefined);\n\
             // Cold path ($rc = 1 -> 0, $wc = 2 -> 1): delegates to drop_rc_big, drops payload, clears ONLY GC fields\n\
             inline_drop_big(b1);\n\
             assert.strictEqual(b1.$rc, 0);\n\
             assert.strictEqual(b1.$wc, 1);\n\
             assert.strictEqual(bigDrops, 1);\n\
             assert.strictEqual(b1.p_u32, 7);\n\
             assert.strictEqual(b1.p_f64, 3.5);\n\
             assert.strictEqual(b1.p_bool, true);\n\
             assert.strictEqual(b1.p_char, 65);\n\
             assert.strictEqual(b1.p_fl, 1);\n\
             assert.strictEqual(b1.p_opt_u32, 99);\n\
             assert.strictEqual(b1.gc_obj, undefined);\n\
             assert.strictEqual(b1.gc_cell, undefined);\n\
             assert.strictEqual(b1.gc_opt, undefined);\n\
             assert.strictEqual(b1.gc_opaque, undefined);\n\
             assert.strictEqual(b1.gc_str, undefined);\n\
             assert.strictEqual(b1.gc_errbox, undefined);\n\
             // Cold path with NO live Weak ($wc = 1 -> 0): skips field clearing altogether\n\
             const bNoWeak = mkBig(1, 1);\n\
             inline_drop_big(bNoWeak);\n\
             assert.strictEqual(bNoWeak.$rc, 0);\n\
             assert.strictEqual(bNoWeak.$wc, 0);\n\
             assert.strictEqual(bigDrops, 2);\n\
             assert.notStrictEqual(bNoWeak.gc_obj, undefined);\n\
             // Direct NativeRcDrop call via slot delegates cleanly\n\
             const bCall = mkBig(2, 2);\n\
             const bSlot = {{ $b: [bCall], $o: 0 }};\n\
             call_native_rc_drop_big(bSlot);\n\
             assert.strictEqual(bCall.$rc, 1);\n\
             assert.strictEqual(bigDrops, 2);\n\
             call_native_rc_drop_big(bSlot);\n\
             assert.strictEqual(bCall.$rc, 0);\n\
             assert.strictEqual(bCall.$wc, 1);\n\
             assert.strictEqual(bigDrops, 3);\n\
             assert.strictEqual(bCall.gc_obj, undefined);\n\
             assert.strictEqual(bCall.p_u32, 7);\n\
             // Nullable Option<Rc<Big>>: None is no-op, Some hot/cold match\n\
             inline_drop_opt_big(null);\n\
             assert.strictEqual(bigDrops, 3);\n\
             const bOpt = mkBig(2, 2);\n\
             inline_drop_opt_big(bOpt);\n\
             assert.strictEqual(bOpt.$rc, 1);\n\
             inline_drop_opt_big(bOpt);\n\
             assert.strictEqual(bOpt.$rc, 0);\n\
             assert.strictEqual(bOpt.$wc, 1);\n\
             assert.strictEqual(bigDrops, 4);\n\
             assert.strictEqual(bOpt.gc_obj, undefined);\n\
             assert.strictEqual(bOpt.p_u32, 7);\n\
             // Small intrusive inline drop\n\
             const s1 = {{ $rc: 1, $wc: 2, p_u32: 42, p_bool: false, gc_obj: {{}}, gc_opaque: {{}} }};\n\
             inline_drop_small(s1);\n\
             assert.strictEqual(smallDrops, 1);\n\
             assert.strictEqual(s1.$wc, 1);\n\
             assert.strictEqual(s1.p_u32, 42);\n\
             assert.strictEqual(s1.gc_obj, undefined);\n\
             assert.strictEqual(s1.gc_opaque, undefined);\n\
             // All-primitive intrusive inline drop\n\
             const p1 = {{ $rc: 1, $wc: 2, p_u32: 11, p_f64: 2.25 }};\n\
             inline_drop_prim(p1);\n\
             assert.strictEqual(primDrops, 1);\n\
             assert.strictEqual(p1.$wc, 1);\n\
             assert.strictEqual(p1.p_u32, 11);\n\
             assert.strictEqual(p1.p_f64, 2.25);\n\
             // Non-count-observed large intrusive drop\n\
             const bUnobs = mkBig(1, 1);\n\
             inline_drop_big_unobs(bUnobs);\n\
             assert.strictEqual(bUnobs.$rc, 0);\n\
             assert.strictEqual(bigDrops, 5);\n\
             // Unboxed local-cell NativeRcDrop (fused + shared-borrow): hot + cold paths\n\
             const bLocal1 = mkBig(2, 2);\n\
             assert.strictEqual(local_cell_native_rc_drop_big(bLocal1), 7);\n\
             assert.strictEqual(bLocal1.$rc, 1);\n\
             assert.strictEqual(bigDrops, 5);\n\
             assert.strictEqual(local_cell_native_rc_drop_big(bLocal1), 7);\n\
             assert.strictEqual(bLocal1.$rc, 0);\n\
             assert.strictEqual(bLocal1.$wc, 1);\n\
             assert.strictEqual(bigDrops, 6);\n\
             assert.strictEqual(bLocal1.gc_obj, undefined);\n\
             assert.strictEqual(bLocal1.p_u32, 7);\n\
             const bLocal2 = mkBig(2, 2);\n\
             assert.strictEqual(local_cell_shared_borrow_drop_big(bLocal2), 7);\n\
             assert.strictEqual(bLocal2.$rc, 1);\n\
             assert.strictEqual(bigDrops, 6);\n\
             assert.strictEqual(local_cell_shared_borrow_drop_big(bLocal2), 7);\n\
             assert.strictEqual(bLocal2.$rc, 0);\n\
             assert.strictEqual(bLocal2.$wc, 1);\n\
             assert.strictEqual(bigDrops, 7);\n\
             assert.strictEqual(bLocal2.gc_obj, undefined);\n"
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node");
        assert!(
            out.status.success(),
            "Wave 8 Batch 2 Node execution test failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "constructs full Cell<Option<Dom(Node(HostHandle(u32)))>> TypeTable fixture"
    )]
    fn intrusive_gc_clear_fails_closed_on_transparent_host_handle_chains() {
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::interns::Interns;
        use mires_object::jir::semantic::DefinitionId;
        use mires_object::jir::types::{
            AdtKind, EnumBoundaryKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldIdx,
            FieldKey, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi,
            PinnedBoundary, SpecializedEnumRepr, StructBoundaryKind, StructMeta, TransparentField,
            TypeDescriptor, TypeId, TypeKind, VariantDescriptor, VariantIdx, WireEnumRepr,
        };
        use std::num::NonZeroU64;

        let nz4 = NonZeroU64::new(4).unwrap();
        let mut interns = Interns::default();
        let s_hh = interns.intern_str("HostHandle");
        let s_node = interns.intern_str("Node");
        let s_dom = interns.intern_str("Dom");
        let s_dom_flat = interns.intern_str("DomCollapsed");
        let s_opt = interns.intern_str("Option");
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_uc = interns.intern_str("UnsafeCell");
        let s_cell = interns.intern_str("Cell");
        let s_vnode = interns.intern_str("VNode");
        let s_val = interns.intern_str("value");
        let f_depth = interns.intern_str("depth");
        let f_opt_idx = interns.intern_str("opt_idx");
        let f_dom = interns.intern_str("dom");
        let f_dom_flat = interns.intern_str("dom_collapsed");
        let f_hh = interns.intern_str("raw_hh");

        let u32_ty = TypeId(1);
        let hh_ty = TypeId(2);
        let node_ty = TypeId(3);
        let dom_ty = TypeId(4);
        let dom_collapsed_ty = TypeId(5);
        let opt_dom_ty = TypeId(6);
        let uc_opt_dom_ty = TypeId(7);
        let cell_opt_dom_ty = TypeId(8);
        let opt_u32_ty = TypeId(9);
        let uc_opt_u32_ty = TypeId(10);
        let cell_opt_u32_ty = TypeId(11);
        let uc_u32_ty = TypeId(12);
        let cell_u32_ty = TypeId(13);
        let vnode_ty = TypeId(14);

        interns.types.insert(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(u32_ty)
            },
        });
        // `#[repr(transparent)] struct HostHandle(u32)` with `PinnedBoundary::Host` + `HostAny`,
        // whose `js.peeled` peels all the way to `u32` (exact mirror of `mires::HostHandle`).
        interns.types.insert(TypeDescriptor {
            id: hh_ty,
            name: Some(s_hh),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::Host,
                kind: AdtKind::Struct {
                    name: s_hh,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: u32_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::HostAny,
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                peeled: u32_ty,
                transparent: Some(TransparentField {
                    field: FieldIdx(0),
                    ty: u32_ty,
                }),
                ..JsFacts::plain(hh_ty)
            },
        });
        // `#[js_opaque] struct Node(HostHandle)` with `peeled = u32`.
        interns.types.insert(TypeDescriptor {
            id: node_ty,
            name: Some(s_node),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 2,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::Host,
                kind: AdtKind::Struct {
                    name: s_node,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: hh_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::Opaque,
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                peeled: u32_ty,
                transparent: Some(TransparentField {
                    field: FieldIdx(0),
                    ty: hh_ty,
                }),
                ..JsFacts::plain(node_ty)
            },
        });
        // `struct Dom(Node)` — user newtype with NO boundary attribute of its own, `peeled = u32`.
        interns.types.insert(TypeDescriptor {
            id: dom_ty,
            name: Some(s_dom),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_dom,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: node_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                peeled: u32_ty,
                transparent: Some(TransparentField {
                    field: FieldIdx(0),
                    ty: node_ty,
                }),
                ..JsFacts::plain(dom_ty)
            },
        });
        // Stress case: even if `js.transparent.ty` were collapsed directly to `u32`, walking the
        // declared struct field (`fields[0].ty == node_ty`) STILL catches `Node`/`HostHandle`!
        interns.types.insert(TypeDescriptor {
            id: dom_collapsed_ty,
            name: Some(s_dom_flat),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: 2,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_dom_flat,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: node_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                peeled: u32_ty,
                transparent: Some(TransparentField {
                    field: FieldIdx(0),
                    ty: u32_ty,
                }),
                ..JsFacts::plain(dom_collapsed_ty)
            },
        });

        let mut add_opt = |id: TypeId, inner: TypeId, hash: u64| {
            interns.types.insert(TypeDescriptor {
                id,
                name: Some(s_opt),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: hash,
                    },
                    args: vec![inner],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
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
                                    ty: inner,
                                    offset: 0,
                                }]),
                            },
                        ]),
                        tag_layout: EnumTagLayout::None,
                        result_ok_variant: None,
                        tag_key: None,
                        meta: EnumMeta {
                            boundary_kind: EnumBoundaryKind::Option,
                            ..EnumMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(4, nz4),
                js: JsFacts {
                    is_indirect: false,
                    shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                    ..JsFacts::plain(id)
                },
            });
            interns.types.set_specialized_enum_repr(
                id,
                SpecializedEnumRepr::NullNiche {
                    none_variant: VariantIdx(0),
                    some_variant: VariantIdx(1),
                },
            );
        };
        add_opt(opt_dom_ty, dom_ty, 10);
        add_opt(opt_u32_ty, u32_ty, 11);

        let mut add_cell_pair = |uc_id: TypeId, cell_id: TypeId, inner: TypeId, hash: u64| {
            interns.types.insert(TypeDescriptor {
                id: uc_id,
                name: Some(s_uc),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: hash,
                    },
                    args: vec![inner],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_uc,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_val),
                            ty: inner,
                            offset: 0,
                        }]),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(4, nz4),
                js: JsFacts {
                    peeled: inner,
                    transparent: Some(TransparentField {
                        field: FieldIdx(0),
                        ty: inner,
                    }),
                    ..JsFacts::plain(uc_id)
                },
            });
            interns.types.insert(TypeDescriptor {
                id: cell_id,
                name: Some(s_cell),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: hash + 100,
                    },
                    args: vec![inner],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_cell,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_val),
                            ty: uc_id,
                            offset: 0,
                        }]),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(4, nz4),
                js: JsFacts {
                    peeled: inner,
                    transparent: Some(TransparentField {
                        field: FieldIdx(0),
                        ty: uc_id,
                    }),
                    ..JsFacts::plain(cell_id)
                },
            });
        };
        add_cell_pair(uc_opt_dom_ty, cell_opt_dom_ty, opt_dom_ty, 20);
        add_cell_pair(uc_opt_u32_ty, cell_opt_u32_ty, opt_u32_ty, 21);
        add_cell_pair(uc_u32_ty, cell_u32_ty, u32_ty, 22);

        interns.types.insert(TypeDescriptor {
            id: vnode_ty,
            name: Some(s_vnode),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: 99,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_vnode,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(f_depth),
                            ty: cell_u32_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_opt_idx),
                            ty: cell_opt_u32_ty,
                            offset: 4,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_dom),
                            ty: cell_opt_dom_ty,
                            offset: 8,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_dom_flat),
                            ty: dom_collapsed_ty,
                            offset: 12,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_hh),
                            ty: hh_ty,
                            offset: 16,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(20, nz4),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(vnode_ty)
            },
        });

        assert!(field_cannot_retain_gc(&interns.types, cell_u32_ty, 0));
        assert!(field_cannot_retain_gc(&interns.types, cell_opt_u32_ty, 0));
        assert!(!field_cannot_retain_gc(&interns.types, hh_ty, 0));
        assert!(!field_cannot_retain_gc(&interns.types, node_ty, 0));
        assert!(!field_cannot_retain_gc(&interns.types, dom_ty, 0));
        assert!(!field_cannot_retain_gc(&interns.types, dom_collapsed_ty, 0));
        assert!(!field_cannot_retain_gc(&interns.types, opt_dom_ty, 0));
        assert!(!field_cannot_retain_gc(&interns.types, cell_opt_dom_ty, 0));
        assert_eq!(
            extract_intrusive_struct_gc_field_keys(&interns.types, &interns, vnode_ty),
            vec!["dom", "dom_collapsed", "raw_hh"],
            "Cell<Option<Dom>>, collapsed Dom, and HostHandle MUST be cleared; Cell<u32> and Cell<Option<u32>> must be skipped"
        );
    }

    #[test]
    fn empty_zst_array_rc_new_uses_typed_array_and_non_array_zst_stays_undefined() {
        use crate::analysis::byte_views::ByteViewPlan;
        use crate::analysis::heap::HeapPlan;
        use crate::lower::js::host::{DropGlueIndex, ItemIndex};
        use crate::lower::js::unsize::VtableIndex;
        use crate::lower::LowerInput;
        use mires_jir_ssa::repr::{FuncBuilder, RCallee};
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{Body, BodySemantic, FnBody};
        use mires_object::jir::types::{
            DropKind, HeapAllocator, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi,
            StructCandidate, StructMeta, TypeDescriptor,
        };
        use std::num::NonZeroU64;

        let mut interns = Interns::new();
        let nz4 = NonZeroU64::new(4).unwrap();
        let i32_ty = TypeId(10);
        let unit_ty = TypeId(11);
        let arr_i32_0 = TypeId(12);
        let arr_unit_3 = TypeId(13);
        let rc_arr_i32_0 = TypeId(14);
        let rc_arr_unit_3 = TypeId(15);
        let rc_unit = TypeId(16);
        let s_rc = interns.intern_str("Rc");
        let s_hook = interns.intern_str("native_rc_hook");

        interns.types.insert(TypeDescriptor {
            id: i32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: true,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(i32_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: unit_ty,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(unit_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: arr_i32_0,
            name: None,
            kind: TypeKind::Array {
                element: i32_ty,
                length: 0,
            },
            layout: LayoutFacts::zst(),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(arr_i32_0)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: arr_unit_3,
            name: None,
            kind: TypeKind::Array {
                element: unit_ty,
                length: 3,
            },
            layout: LayoutFacts::zst(),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(arr_unit_3)
            },
        });
        for (rc_id, inner_id, hash) in [
            (rc_arr_i32_0, arr_i32_0, 1u64),
            (rc_arr_unit_3, arr_unit_3, 2u64),
            (rc_unit, unit_ty, 3u64),
        ] {
            interns.types.insert(TypeDescriptor {
                id: rc_id,
                name: Some(s_rc),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: hash,
                    },
                    args: vec![inner_id],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_rc,
                        fields: IndexVec::new(),
                        meta: StructMeta {
                            candidate: StructCandidate::Rc(HeapAllocator::Global),
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(4, nz4).with_drop(DropKind::Own),
                js: JsFacts::plain(rc_id),
            });
        }

        let heap = HeapPlan::test_unregistered().with_intrusive_native_rc(
            BTreeSet::from([rc_arr_i32_0, rc_arr_unit_3, rc_unit]),
            BTreeSet::new(),
        );
        let empty_items = ItemIndex::new();
        let drop_glue = DropGlueIndex::new();
        let empty_vtables = VtableIndex::new();
        let opts = crate::opts::Opts::default()
            .with_optimizer(crate::opts::OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        let plans = WholeProgramPlans {
            items: &empty_items,
            drop_glue: &drop_glue,
            vtables: &empty_vtables,
            byte_views: ByteViewPlan::ProxyFreeElideScalar,
            heap: &heap,
            track_panic_unwind: false,
            ..WholeProgramPlans::default()
        };

        let lower_rc_new = |name: &str, hash: u64, arg_ty: TypeId, ret_ty: TypeId| -> String {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 7,
                        local_hash: hash,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![arg_ty],
                    result: ret_ty,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let p = b.param(arg_ty, OriginId(0));
            let res = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 7,
                                local_hash: hash + 100,
                            },
                            instantiation: 0,
                        },
                        link_name: s_hook,
                    },
                    args: vec![p],
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcNew),
                    track_caller: CallerLocation::None,
                },
                ret_ty,
                OriginId(0),
            );
            b.terminate(e, RTerm::Return(Some(res)));
            let func = b.finish();
            let body = Body::Function(FnBody {
                item: func.item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            });
            let summary = ItemSummary::synthetic_available(JsName::from(name), None);
            let js_name = JsName::from(name);
            let input = LowerInput {
                name: &js_name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                str_repr: crate::lower::StrWireRepr::Bytes,
                origin_object: None,
                plans: &plans,
                ascii: None,
            };
            let verified = func
                .into_verified::<crate::jir::repr::AnyStage>(input.table)
                .expect("valid func");
            let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lower");
            jsast::stmt_to_string(&lowered.decl)
        };

        let js_i32_0 = lower_rc_new("rc_new_i32_0", 950, arr_i32_0, rc_arr_i32_0);
        assert!(
            js_i32_0.contains("new Int32Array(0)"),
            "Rc::new([i32; 0]) must initialize $v to new Int32Array(0):\n{js_i32_0}"
        );
        let js_unit_3 = lower_rc_new("rc_new_unit_3", 951, arr_unit_3, rc_arr_unit_3);
        assert!(
            js_unit_3.contains("$v: []"),
            "Rc::new([(); 3]) must initialize $v to []:\n{js_unit_3}"
        );
        let js_unit = lower_rc_new("rc_new_unit", 952, unit_ty, rc_unit);
        assert!(
            js_unit.contains("$v: undefined"),
            "Rc::new(()) must keep $v: undefined:\n{js_unit}"
        );
    }
}
