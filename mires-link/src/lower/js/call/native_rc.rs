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

use mires_jir_ssa::repr::{CellId, Func, Op, OpKind, Proj, RBlockId, RTerm, Root, ValueId};
use mires_jsast::jsast::{self, BinOp, CompoundOp, Expr, Stmt, UnOp};
use mires_jsast::ptr;
use mires_object::item::JsName;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{CallSemantic, CastKind, DropGlue, StandardOperation};
use mires_object::jir::types::{
    AdtKind, BoundaryKind, EnumRepr, FieldKey, RepresentationCandidate, SpecializedEnumRepr,
    TypeId, TypeKind, TypeTable,
};
use mires_runtime::rt_helper::ShimHelper;

use crate::analysis::heap::native_rc::{
    extract_intrusive_struct_field_keys, is_global_weak_ty, EphemeralPtrEqWeakOps,
};
use crate::jir::decline::OpClass;
use crate::lower::WholeProgramPlans;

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
fn find_ephemeral_ptr_eq_weak_ops_for_lowering(
    func: &Func,
    table: &TypeTable,
) -> EphemeralPtrEqWeakOps {
    let has_weak_ptr_eq = func.blocks.iter().any(|block| {
        block.plain_ops.iter().any(|op| {
            matches!(
                op.kind,
                OpKind::Call {
                    semantic: CallSemantic::Standard(StandardOperation::NativeWeakPtrEq),
                    ..
                }
            )
        })
    });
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
                if matches!(
                    op.kind,
                    OpKind::Call {
                        semantic: CallSemantic::Standard(StandardOperation::NativeWeakPtrEq),
                        ..
                    }
                ) {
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
            let OpKind::Call {
                semantic: CallSemantic::Standard(StandardOperation::NativeRcDowngrade),
                args,
                ..
            } = &op.kind
            else {
                continue;
            };
            let (Some(w), true) = (op.result, args.len() == 1) else {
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
                        OpKind::Call {
                            semantic: CallSemantic::Standard(StandardOperation::NativeWeakDrop),
                            args: call_args,
                            ..
                        } if call_args.len() == 1 && weak_refs.contains(&call_args[0]) => {
                            saw_drop = true;
                            drop_args.push(call_args[0]);
                            drop_positions.push((ubi, uoi));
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
                        OpKind::Call {
                            semantic: CallSemantic::Standard(StandardOperation::NativeWeakDrop),
                            ..
                        }
                        | OpKind::Drop { .. } => allowed_drop_locs.contains(&(kbi, koi)),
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

const RC_STRONG: &str = "$rc";
const RC_WEAK: &str = "$wc";
const RC_VAL: &str = "$v";
const RC_RAW_SENTINEL: &str = "$rp";
pub(in super::super) const VTABLE_DIRECT_FLAG: &str = "$r";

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
pub(in super::super) fn is_intrusive_native_rc_pointee_in_plans(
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
        return Some(NativeRcPointee::Sized {
            ty: pointee_ty,
            indirect,
            zst,
            field_keys,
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

/// Returns `true` iff `rc_ty` (`Rc<T>` / `Arc<T>`) is committed in Tier-0 (`rcfree`) or Tier-1
/// (`rc_counted` / intrusive) `rc_cell_ops`, so `NativeRc` must never collide with its layout.
pub(in super::super) fn is_rc_cell_committed(
    table: &TypeTable,
    plans: &WholeProgramPlans<'_>,
    rc_ty: TypeId,
) -> bool {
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

/// `if (c.$wc > 0 && (c.$wc -= 1) === 0 && c.$v !== undefined) { c.$v = undefined; }`
///
/// Works uniformly for standard `{ $rc, $wc, $v }` cells (clearing `$v` when `$wc` reaches `0`)
/// and intrusive `{ $rc, $wc, ...fields }` cells (where `$v` is absent so the hidden class is
/// never mutated).
pub(in super::super) fn emit_native_weak_drop_stmts(cell: Expr) -> Vec<Stmt> {
    vec![jsast::if_(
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
    )]
}

fn emit_native_weak_drop_stmts_for(cell: Expr, is_intrusive: bool) -> Vec<Stmt> {
    if is_intrusive {
        vec![jsast::if_(
            jsast::binary(
                BinOp::Gt,
                jsast::member(cell.clone(), RC_WEAK),
                jsast::num(0),
            ),
            vec![jsast::expr_stmt(native_rc_cell_dec_weak(cell))],
        )]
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

fn cell_release_stmts(cell: &Expr) -> Vec<Stmt> {
    vec![
        jsast::assign_stmt(
            jsast::AssignTarget::member(cell.clone(), RC_VAL),
            jsast::undefined(),
        ),
        jsast::expr_stmt(native_rc_cell_dec_weak(cell.clone())),
    ]
}

/// `if ((c.$wc -= 1) > 0) { c.f0 = undefined; c.f1 = undefined; ... }`
///
/// When `$wc` hits `0`, no `Weak` handles survive and `c` is GC'd immediately without clearing
/// fields. When `$wc > 0`, clearing payload fields to `undefined` prevents GC leaks while
/// preserving the monomorphic V8 Hidden Class (`$rc, $wc, f0, f1, ...`).
fn intrusive_cell_release_stmts(cell: &Expr, field_keys: &[String]) -> Vec<Stmt> {
    let clear_stmts: Vec<Stmt> = field_keys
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

fn release_stmts_for(cell: &Expr, intrusive_keys: Option<&[String]>) -> Vec<Stmt> {
    match intrusive_keys {
        Some(keys) => intrusive_cell_release_stmts(cell, keys),
        None => cell_release_stmts(cell),
    }
}

fn wrap_drop_with_release(
    cell: &Expr,
    intrusive_keys: Option<&[String]>,
    drop_stmts: Vec<Stmt>,
    track_panic_unwind: bool,
    alloc_temp: &mut impl FnMut() -> String,
) -> Vec<Stmt> {
    if drop_stmts.is_empty() {
        return release_stmts_for(cell, intrusive_keys);
    }
    let mut body = Vec::new();
    if track_panic_unwind {
        let err_name = alloc_temp();
        let err_id = jsast::id(err_name.clone());
        let mut handler = release_stmts_for(cell, intrusive_keys);
        handler.push(jsast::throw(err_id));
        body.push(Stmt::TryCatch {
            body: drop_stmts,
            binding: err_name,
            handler,
        });
        body.extend(release_stmts_for(cell, intrusive_keys));
    } else {
        body.extend(drop_stmts);
        body.extend(release_stmts_for(cell, intrusive_keys));
    }
    body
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
    build_native_rc_drop_stmts_with_dyn_noop(
        table, plans, pointee, false, carrier, cell, alloc_temp,
    )
}

fn build_native_rc_drop_stmts_with_dyn_noop(
    table: &TypeTable,
    plans: &WholeProgramPlans<'_>,
    pointee: NativeRcPointee,
    dyn_noop: bool,
    carrier: &Expr,
    cell: &Expr,
    alloc_temp: &mut impl FnMut() -> String,
) -> Option<Vec<Stmt>> {
    let track_unwind = plans.track_panic_unwind;
    let zero_branch = match pointee {
        NativeRcPointee::Str => cell_release_stmts(cell),
        NativeRcPointee::Sized {
            ty,
            indirect,
            field_keys,
            ..
        } => {
            let intrusive_keys = is_intrusive_native_rc_pointee_in_plans(table, plans, ty)
                .then_some(field_keys.as_deref())
                .flatten();
            match resolve_native_rc_drop_glue_inner(table, plans, ty) {
                NativeRcDropGlue::Noop => release_stmts_for(cell, intrusive_keys),
                NativeRcDropGlue::Unavailable => return None,
                NativeRcDropGlue::Call(glue) => {
                    let arg = if intrusive_keys.is_some() {
                        cell.clone()
                    } else if indirect {
                        jsast::member(cell.clone(), RC_VAL)
                    } else {
                        ptr::slot(cell.clone(), jsast::string(RC_VAL))
                    };
                    let drop_stmt = jsast::expr_stmt(jsast::call(jsast::id(glue), vec![arg]));
                    wrap_drop_with_release(
                        cell,
                        intrusive_keys,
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
        } => match resolve_native_rc_drop_glue_inner(table, plans, elem_ty) {
            NativeRcDropGlue::Noop => cell_release_stmts(cell),
            NativeRcDropGlue::Unavailable => return None,
            NativeRcDropGlue::Call(elem_glue) => build_native_rc_slice_drop_zero_branch(
                carrier,
                cell,
                SliceDropSpec {
                    elem_glue: &elem_glue,
                    elem_zst,
                    elem_indirect,
                    track_unwind,
                },
                alloc_temp,
            ),
        },
        NativeRcPointee::Dyn if dyn_noop => cell_release_stmts(cell),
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
            wrap_drop_with_release(cell, None, call_drop, track_unwind, alloc_temp)
        }
    };
    Some(vec![jsast::if_(
        jsast::binary(
            BinOp::StrictEq,
            native_rc_cell_dec_strong(cell.clone()),
            jsast::num(0),
        ),
        zero_branch,
    )])
}

struct SliceDropSpec<'a> {
    elem_glue: &'a str,
    elem_zst: bool,
    elem_indirect: bool,
    track_unwind: bool,
}

fn build_native_rc_slice_drop_zero_branch(
    carrier: &Expr,
    cell: &Expr,
    spec: SliceDropSpec<'_>,
    alloc_temp: &mut impl FnMut() -> String,
) -> Vec<Stmt> {
    let SliceDropSpec {
        elem_glue,
        elem_zst,
        elem_indirect,
        track_unwind,
    } = spec;
    let mut body = Vec::new();
    let len_name = alloc_temp();
    let len_id = jsast::id(len_name.clone());
    body.push(jsast::const_(
        len_name,
        jsast::member(carrier.clone(), ptr::META),
    ));
    let buf_id = if elem_zst {
        None
    } else {
        let buf_name = alloc_temp();
        let id = jsast::id(buf_name.clone());
        body.push(jsast::const_(buf_name, jsast::member(cell.clone(), RC_VAL)));
        Some(id)
    };
    let i_name = alloc_temp();
    let i_id = jsast::id(i_name.clone());
    body.push(jsast::let_(i_name.clone(), jsast::num(0)));
    let make_drop_call = |idx: Expr| -> Stmt {
        let arg = match &buf_id {
            None => jsast::undefined(),
            Some(b) if elem_indirect => jsast::index(b.clone(), idx),
            Some(b) => ptr::slot(b.clone(), idx),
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
        body.extend(cell_release_stmts(cell));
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
        body.extend(cell_release_stmts(cell));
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
    fn wrap_native_rc_val(&self, ty: TypeId, carrier: Expr) -> Expr {
        if !self.table.is_indirect(ty) {
            carrier
        } else {
            let field = rc_ptr_field_name(self.table, self.interns, ty);
            jsast::object(vec![(field, carrier)])
        }
    }

    fn unwrap_native_rc_ref(&mut self, ty: TypeId, arg: Expr, prelude: &mut Vec<Stmt>) -> Expr {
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

    fn unwrap_native_rc_val(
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

    fn intrusive_field_keys_for_sized<'a>(
        &self,
        ty: TypeId,
        field_keys: &'a Option<Vec<String>>,
    ) -> Option<&'a [String]> {
        if is_intrusive_native_rc_pointee_in_plans(self.table, self.plans, ty) {
            field_keys.as_deref()
        } else {
            None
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

    fn materialize_slice_arg(&mut self, arg: ValueId) -> Res<Expr> {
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

    fn build_slice_copy_to_fresh_buf(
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
                jsast::const_(dst_name, jsast::array(Vec::new())),
                jsast::if_(
                    jsast::binary(BinOp::Gt, l_id.clone(), jsast::num(0)),
                    vec![
                        jsast::const_(sb_name, ptr::slot_buf(src_ref.clone())),
                        jsast::const_(so_name, ptr::slot_off(src_ref)),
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
                    jsast::const_(sb_name, ptr::slot_buf(src_ref.clone())),
                    jsast::const_(so_name, ptr::slot_off(src_ref.clone())),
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
                    jsast::const_(sb_name, ptr::slot_buf(src_ref.clone())),
                    jsast::const_(so_name, ptr::slot_off(src_ref.clone())),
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
        let Some(NativeRcPointee::Sized {
            ty,
            zst,
            field_keys,
            ..
        }) = self.classify_rc_ty(rc_ty)
        else {
            return Ok(None);
        };
        let mut prelude = Vec::new();
        let val_expr = self.expr_of(*val_v)?;
        if let Some(keys) = self.intrusive_field_keys_for_sized(ty, &field_keys) {
            let mut candidate = if matches!(val_expr, Expr::Object(_) | Expr::Cond(..)) {
                value::strip_zst_struct_fields(self.table, self.interns, ty, val_expr)
            } else {
                val_expr
            };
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
            return Ok(Some(Lowered::Value(
                prelude,
                self.wrap_native_rc_val(rc_ty, cell),
            )));
        }
        let stored = if zst {
            if !jsast::is_droppable(&val_expr) {
                prelude.push(jsast::expr_stmt(val_expr));
            }
            jsast::undefined()
        } else {
            val_expr
        };
        let cell = rc_cell_literal(1.0, 1.0, stored);
        Ok(Some(Lowered::Value(
            prelude,
            self.wrap_native_rc_val(rc_ty, cell),
        )))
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
        let r_expr = self.expr_of(*recv)?;
        let mut prelude = Vec::new();
        let carrier = self.unwrap_native_rc_ref(rc_ty, r_expr, &mut prelude);
        let (b_r, r_id) = self.temp(carrier);
        prelude.push(b_r);
        let cell = if pointee.is_fat() {
            jsast::member(r_id.clone(), ptr::PTR)
        } else {
            r_id.clone()
        };
        prelude.push(jsast::expr_stmt(native_rc_cell_inc_strong(cell)));
        Ok(Some(Lowered::Value(
            prelude,
            self.wrap_native_rc_val(rc_ty, r_id),
        )))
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
        let r_expr = self.expr_of(*recv)?;
        let mut prelude = Vec::new();
        let carrier = self.unwrap_native_rc_ref(rc_ty, r_expr, &mut prelude);
        let out = match pointee {
            NativeRcPointee::Sized {
                ty,
                indirect: true,
                field_keys,
                ..
            } => {
                if self
                    .intrusive_field_keys_for_sized(ty, &field_keys)
                    .is_some()
                {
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
        let r_expr = self.expr_of(*recv)?;
        let mut stmts = Vec::new();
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
        let Some(drop_stmts) = build_native_rc_drop_stmts_with_dyn_noop(
            table,
            plans,
            pointee,
            dyn_noop,
            &r_id,
            &c_id,
            &mut || self.alloc_temp(),
        ) else {
            return Err(decline(
                OpClass::Call,
                "NativeRcDrop requires pointee drop glue in WholeProgramPlans::drop_glue",
            ));
        };
        stmts.extend(drop_stmts);
        Ok(Some(Lowered::Done(stmts)))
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
        let r_expr = self.expr_of(*recv)?;
        let mut prelude = Vec::new();
        let carrier = self.unwrap_native_rc_ref(rc_ty, r_expr, &mut prelude);
        let cell_expr = if pointee.is_fat() {
            jsast::member(carrier, ptr::PTR)
        } else {
            carrier
        };
        let out = match operation {
            StandardOperation::NativeRcStrongCount => {
                jsast::u32_wrap(jsast::member(cell_expr, RC_STRONG))
            }
            StandardOperation::NativeRcWeakCount => {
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
            StandardOperation::NativeRcIsUnique => {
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
            _ => unreachable!("guarded by caller"),
        };
        Ok(Some(Lowered::Value(prelude, out)))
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
        let r_expr = self.expr_of(*recv)?;
        let mut prelude = Vec::new();
        let carrier = self.unwrap_native_rc_ref(rc_ty, r_expr, &mut prelude);
        let ephemeral = find_ephemeral_ptr_eq_weak_ops_for_lowering(self.func, self.table);
        if ephemeral.elided_downgrade_vals.contains(&res_v) {
            return Ok(Some(Lowered::Value(
                prelude,
                self.wrap_native_rc_val(weak_ty, carrier),
            )));
        }
        let (b_r, r_id) = self.temp(carrier);
        prelude.push(b_r);
        let cell = if pointee.is_fat() {
            jsast::member(r_id.clone(), ptr::PTR)
        } else {
            r_id.clone()
        };
        prelude.push(jsast::expr_stmt(native_rc_cell_inc_weak(cell)));
        Ok(Some(Lowered::Value(
            prelude,
            self.wrap_native_rc_val(weak_ty, r_id),
        )))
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
        if let NativeRcPointee::Sized { ty, field_keys, .. } = &pointee {
            if self
                .intrusive_field_keys_for_sized(*ty, field_keys)
                .is_some()
            {
                // Analysis disqualifies intrusive NativeRc whenever detach_weak is reachable;
                // fail closed defensively.
                return Ok(None);
            }
        }
        let r_expr = self.expr_of(*recv)?;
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
        let (b_fresh, fresh_id) = self.temp(rc_cell_literal(
            1.0,
            1.0,
            jsast::member(old_cell.clone(), RC_VAL),
        ));
        stmts.push(b_fresh);
        stmts.push(jsast::assign_stmt(
            jsast::AssignTarget::member(old_cell.clone(), RC_STRONG),
            jsast::num(0),
        ));
        stmts.push(jsast::assign_stmt(
            jsast::AssignTarget::member(old_cell.clone(), RC_VAL),
            jsast::undefined(),
        ));
        stmts.push(jsast::expr_stmt(native_rc_cell_dec_weak(old_cell)));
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
        let Some(NativeRcPointee::Sized {
            ty,
            zst,
            field_keys,
            ..
        }) = self.classify_rc_ty(rc_ty)
        else {
            return Ok(None);
        };
        let raw_rc = self.expr_of(*rc_arg)?;
        let mut prelude = Vec::new();
        let (c_id, whole_rc) = self.unwrap_native_rc_val(rc_ty, raw_rc, &mut prelude);
        let out_name = self.alloc_temp();
        let out_id = jsast::id(out_name.clone());

        let intrusive_keys = self.intrusive_field_keys_for_sized(ty, &field_keys);
        let mut ok_stmts = Vec::new();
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
            jsast::undefined()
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
        ok_stmts.push(jsast::assign_stmt(
            jsast::AssignTarget::member(c_id.clone(), RC_STRONG),
            jsast::num(0),
        ));
        ok_stmts.extend(release_stmts_for(&c_id, intrusive_keys));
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
        Ok(Some(Lowered::Value(prelude, out_id)))
    }

    fn lower_native_rc_from_vec(&mut self, op: &Op, args: &[ValueId]) -> Res<Option<Lowered>> {
        let [v_arg] = args else {
            return Ok(None);
        };
        let Some(res_v) = op.result else {
            return Ok(None);
        };
        let vec_ty = self.ty_of(*v_arg)?;
        let rc_ty = self.ty_of(res_v)?;
        let Some(NativeRcPointee::Slice {
            elem_zst,
            elem_ta,
            elem_utf16_str,
            ..
        }) = self.classify_rc_ty(rc_ty)
        else {
            return Ok(None);
        };
        if !self.heap().is_native_vec_ty(self.table, vec_ty)
            || self.soa_vec_layout(vec_ty).is_some()
        {
            return Err(decline(
                OpClass::Call,
                "NativeRcFromVec requires a non-SoA NativeVec source",
            ));
        }
        let is_bare = self.is_bare_arr_vec(vec_ty);
        let v_expr = self.expr_of(*v_arg)?;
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
        Ok(Some(Lowered::Value(
            prelude,
            self.wrap_native_rc_val(rc_ty, fat),
        )))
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
        let Some(NativeRcPointee::Slice {
            elem_ty,
            elem_zst,
            elem_indirect,
            elem_ta,
            elem_utf16_str,
        }) = self.classify_rc_ty(rc_ty)
        else {
            return Ok(None);
        };
        let mut prelude = Vec::new();
        if elem_utf16_str {
            let s_expr = self.expr_of(*s_arg)?;
            let s_ref = self.bind_ident_or_temp(s_expr, &mut prelude);
            let fat = ptr::fat_dyn(
                rc_cell_literal(1.0, 1.0, s_ref.clone()),
                jsast::member(s_ref, "length"),
            );
            return Ok(Some(Lowered::Value(
                prelude,
                self.wrap_native_rc_val(rc_ty, fat),
            )));
        }
        let s_expr = self.materialize_slice_arg(*s_arg)?;
        if elem_zst {
            let fat = ptr::fat_dyn(
                rc_cell_literal(1.0, 1.0, jsast::array(Vec::new())),
                ptr::slot_len(s_expr),
            );
            return Ok(Some(Lowered::Value(
                prelude,
                self.wrap_native_rc_val(rc_ty, fat),
            )));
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
        Ok(Some(Lowered::Value(
            prelude,
            self.wrap_native_rc_val(rc_ty, fat),
        )))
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
        let mut prelude = Vec::new();
        let fat = if self.is_fat_str() {
            let s_expr = self.materialize_slice_arg(*s_arg)?;
            let s_ref = self.bind_ident_or_temp(s_expr, &mut prelude);
            let (copy_stmts, dst_id, l_id) =
                self.build_slice_copy_to_fresh_buf(s_ref, Some(TypedArrayKind::U8), None);
            prelude.extend(copy_stmts);
            ptr::fat_dyn(rc_cell_literal(1.0, 1.0, dst_id), l_id)
        } else {
            let s_expr = self.expr_of(*s_arg)?;
            let s_id = self.bind_ident_or_temp(s_expr, &mut prelude);
            let len_expr = self.str_len(s_id.clone());
            ptr::fat_dyn(rc_cell_literal(1.0, 1.0, s_id), len_expr)
        };
        Ok(Some(Lowered::Value(
            prelude,
            self.wrap_native_rc_val(rc_ty, fat),
        )))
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
        if !self.heap().native_string_enabled() {
            return Err(decline(
                OpClass::Call,
                "NativeRcFromString requires NativeString",
            ));
        }
        let raw = self.expr_of(*s_arg)?;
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
        Ok(Some(Lowered::Value(
            prelude,
            self.wrap_native_rc_val(rc_ty, fat),
        )))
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
        let raw_expr = self.expr_of(*arg0)?;
        let mut prelude = Vec::new();
        let carrier = if by_value {
            self.unwrap_native_rc_val(rc_ty, raw_expr, &mut prelude).0
        } else {
            self.unwrap_native_rc_ref(rc_ty, raw_expr, &mut prelude)
        };
        let needs_raw_map = self.heap().native_rc_needs_raw_map(rc_ty);
        let out = self.emit_live_cell_to_raw_ptr(pointee, carrier, needs_raw_map, &mut prelude)?;
        Ok(Some(Lowered::Value(prelude, out)))
    }

    fn emit_live_cell_to_raw_ptr(
        &mut self,
        pointee: NativeRcPointee,
        carrier: Expr,
        needs_raw_map: bool,
        prelude: &mut Vec<Stmt>,
    ) -> Res<Expr> {
        match pointee {
            NativeRcPointee::Sized {
                indirect: false, ..
            } => Ok(ptr::slot(carrier, jsast::string(RC_VAL))),
            NativeRcPointee::Sized {
                ty,
                indirect: true,
                field_keys,
                ..
            } => {
                if self
                    .intrusive_field_keys_for_sized(ty, &field_keys)
                    .is_some()
                {
                    return Ok(carrier);
                }
                if !needs_raw_map {
                    return Ok(jsast::member(carrier, RC_VAL));
                }
                let c_id = self.bind_ident_or_temp(carrier, prelude);
                let (b_v, v_id) = self.temp(jsast::member(c_id.clone(), RC_VAL));
                prelude.push(b_v);
                let map_id = self.bind_rc_raw_map(prelude);
                prelude.push(jsast::expr_stmt(jsast::method_call(
                    map_id,
                    "set",
                    vec![v_id.clone(), c_id],
                )));
                Ok(v_id)
            }
            NativeRcPointee::Slice {
                elem_utf16_str: true,
                ..
            } => Err(decline(
                OpClass::Call,
                "raw pointer conversion on Utf16Str Rc<[u16]> is unsupported",
            )),
            NativeRcPointee::Slice {
                elem_utf16_str: false,
                ..
            } => {
                let r_id = self.bind_ident_or_temp(carrier, prelude);
                if !needs_raw_map {
                    return Ok(ptr::fat_slice(
                        jsast::member(jsast::member(r_id.clone(), ptr::PTR), RC_VAL),
                        jsast::num(0),
                        jsast::member(r_id, ptr::META),
                    ));
                }
                let (b_c, c_id) = self.temp(jsast::member(r_id.clone(), ptr::PTR));
                let (b_b, b_id) = self.temp(jsast::member(c_id.clone(), RC_VAL));
                prelude.push(b_c);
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
                if !needs_raw_map {
                    let data = jsast::cond(
                        jsast::member(m_id.clone(), VTABLE_DIRECT_FLAG),
                        ptr::slot(c_id.clone(), jsast::string(RC_VAL)),
                        jsast::member(c_id, RC_VAL),
                    );
                    return Ok(ptr::fat_dyn(data, m_id));
                }
                let data_name = self.alloc_temp();
                let data_id = jsast::id(data_name.clone());
                let (b_v, v_id) = self.temp(jsast::member(c_id.clone(), RC_VAL));
                let mut ind_stmts = vec![b_v];
                let map_id = self.bind_rc_raw_map(&mut ind_stmts);
                ind_stmts.push(jsast::expr_stmt(jsast::method_call(
                    map_id,
                    "set",
                    vec![v_id.clone(), c_id.clone()],
                )));
                ind_stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(data_name.clone()),
                    v_id,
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
        ptr_expr: Expr,
        abort_msg: &str,
        prelude: &mut Vec<Stmt>,
    ) -> Res<(Expr, Expr)> {
        let p_id = self.bind_ident_or_temp(ptr_expr, prelude);
        let (c_id, carrier) = match pointee {
            NativeRcPointee::Sized {
                indirect: false, ..
            } => {
                let (b_c, c_id) = self.temp(ptr::slot_buf(p_id));
                prelude.push(b_c);
                (c_id.clone(), c_id)
            }
            NativeRcPointee::Sized {
                ty,
                indirect: true,
                field_keys,
                ..
            } => {
                if self
                    .intrusive_field_keys_for_sized(ty, &field_keys)
                    .is_some()
                {
                    prelude.push(jsast::if_(
                        jsast::binary(
                            BinOp::Or,
                            jsast::not(p_id.clone()),
                            jsast::binary(
                                BinOp::StrictEq,
                                jsast::member(p_id.clone(), RC_STRONG),
                                jsast::undefined(),
                            ),
                        ),
                        vec![jsast::expr_stmt(call_rt(
                            ShimHelper::JsAbort,
                            vec![jsast::string(abort_msg)],
                        ))],
                    ));
                    return Ok((p_id.clone(), p_id));
                }
                let map_id = self.bind_rc_raw_map(prelude);
                let (b_c, c_id) = self.temp(jsast::method_call(map_id, "get", vec![p_id]));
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
                let map_id = self.bind_rc_raw_map(prelude);
                let (b_c, c_id) = self.temp(jsast::method_call(
                    map_id,
                    "get",
                    vec![ptr::slot_buf(p_id.clone())],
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
                let mut ind_stmts = Vec::new();
                let map_id = self.bind_rc_raw_map(&mut ind_stmts);
                ind_stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(c_name.clone()),
                    jsast::method_call(map_id, "get", vec![jsast::member(p_id.clone(), ptr::PTR)]),
                ));
                prelude.push(jsast::if_else(
                    jsast::member(m_id.clone(), VTABLE_DIRECT_FLAG),
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident(c_name),
                        ptr::slot_buf(jsast::member(p_id, ptr::PTR)),
                    )],
                    ind_stmts,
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
        if self
            .intrusive_field_keys_for_sized(ty, &field_keys)
            .is_some()
        {
            return Ok(None);
        }
        let src_expr = self.expr_of(*rc_v)?;
        let mut prelude = Vec::new();
        let (carrier, _) = self.unwrap_native_rc_val(src_ty, src_expr, &mut prelude);
        let cell = jsast::member(carrier, ptr::PTR);
        Ok(Some(Lowered::Value(
            prelude,
            self.wrap_native_rc_val(res_ty, cell),
        )))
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
        let ptr_expr = self.expr_of(*ptr_v)?;
        let mut prelude = Vec::new();
        let (_c_id, carrier) = self.recover_live_rc_from_raw(
            pointee,
            ptr_expr,
            "Rc::from_raw: invalid raw pointer",
            &mut prelude,
        )?;
        Ok(Some(Lowered::Value(
            prelude,
            self.wrap_native_rc_val(rc_ty, carrier),
        )))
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
        // Fail closed when any global `Rc<T>` / `Arc<T>` for `pointee_ty` in this `TypeTable`
        // was disqualified from `NativeRc` (e.g. layout-escape audit).
        let peeled_pt = self.table.peeled(pointee_ty);
        for desc in self.table.iter() {
            if matches!(
                desc.candidate(),
                RepresentationCandidate::Rc | RepresentationCandidate::Arc
            ) {
                if let TypeKind::Adt { args, .. } = &desc.kind {
                    if let Some(&arg0) = args.first() {
                        if (arg0 == pointee_ty || self.table.peeled(arg0) == peeled_pt)
                            && !self.heap().is_native_rc_ty(self.table, desc.id)
                        {
                            return Ok(None);
                        }
                    }
                }
            }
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
        let ptr_expr = self.expr_of(*ptr_v)?;
        let mut stmts = Vec::new();
        let abort_msg = if inc {
            "Rc::increment_strong_count: invalid raw pointer"
        } else {
            "Rc::decrement_strong_count: invalid raw pointer"
        };
        let (c_id, carrier) =
            self.recover_live_rc_from_raw(pointee.clone(), ptr_expr, abort_msg, &mut stmts)?;
        if inc {
            stmts.push(jsast::expr_stmt(native_rc_cell_inc_strong(c_id)));
            return Ok(Some(Lowered::Done(stmts)));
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
        let Some(drop_stmts) = build_native_rc_drop_stmts_with_dyn_noop(
            table,
            plans,
            pointee,
            dyn_noop,
            &r_id,
            &c_id,
            &mut || self.alloc_temp(),
        ) else {
            return Err(decline(
                OpClass::Call,
                "NativeRcDecStrong requires pointee drop glue in WholeProgramPlans::drop_glue",
            ));
        };
        stmts.extend(drop_stmts);
        Ok(Some(Lowered::Done(stmts)))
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
        let Some(NativeRcPointee::Sized { ty, field_keys, .. }) = self.classify_weak_ty(weak_ty)
        else {
            return Ok(None);
        };
        // Exact upstream accounting (`0028-native-rc.patch`): `strong = 0`, `weak = 1`.
        // If `data_fn` panics, `Weak::drop` decrements `$wc` from 1 to 0; on success,
        // `new_cyclic_init` converts this implicit weak ref into the strong-held weak count.
        let cell = if let Some(keys) = self.intrusive_field_keys_for_sized(ty, &field_keys) {
            let mut props = Vec::with_capacity(keys.len() + 2);
            props.push((RC_STRONG.to_owned(), jsast::num(0)));
            props.push((RC_WEAK.to_owned(), jsast::num(1)));
            for k in keys {
                props.push((k.clone(), jsast::undefined()));
            }
            jsast::object(props)
        } else {
            rc_cell_literal(0.0, 1.0, jsast::undefined())
        };
        Ok(Some(Lowered::value(self.wrap_native_rc_val(weak_ty, cell))))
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
        let Some(NativeRcPointee::Sized {
            ty,
            zst,
            field_keys,
            ..
        }) = self.classify_rc_ty(rc_ty)
        else {
            return Ok(None);
        };
        let weak_expr = self.expr_of(*weak_v)?;
        let val_expr = self.expr_of(*val_v)?;
        let mut prelude = Vec::new();
        let (c_id, _) = self.unwrap_native_rc_val(weak_ty, weak_expr, &mut prelude);
        if let Some(keys) = self.intrusive_field_keys_for_sized(ty, &field_keys) {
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
            return Ok(Some(Lowered::Value(
                prelude,
                self.wrap_native_rc_val(rc_ty, c_id),
            )));
        }
        let stored = if zst {
            if !jsast::is_droppable(&val_expr) {
                prelude.push(jsast::expr_stmt(val_expr));
            }
            jsast::undefined()
        } else {
            val_expr
        };
        prelude.push(jsast::assign_stmt(
            jsast::AssignTarget::member(c_id.clone(), RC_VAL),
            stored,
        ));
        prelude.push(jsast::assign_stmt(
            jsast::AssignTarget::member(c_id.clone(), RC_STRONG),
            jsast::num(1),
        ));
        Ok(Some(Lowered::Value(
            prelude,
            self.wrap_native_rc_val(rc_ty, c_id),
        )))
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
        Ok(Some(Lowered::value(
            self.wrap_native_rc_val(weak_ty, carrier),
        )))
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
        let w_expr = self.expr_of(*recv)?;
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
        Ok(Some(Lowered::Value(
            prelude,
            self.wrap_native_rc_val(weak_ty, r_id),
        )))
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
        let ephemeral = find_ephemeral_ptr_eq_weak_ops_for_lowering(self.func, self.table);
        if ephemeral.elided_weak_drop_args.contains(recv) {
            return Ok(Some(Lowered::Done(Vec::new())));
        }
        let w_expr = self.expr_of(*recv)?;
        let mut stmts = Vec::new();
        let carrier = self.unwrap_native_rc_ref(weak_ty, w_expr, &mut stmts);
        let cell_expr = if pointee.is_fat() {
            jsast::member(carrier, ptr::PTR)
        } else {
            carrier
        };
        let is_intrusive = matches!(
            &pointee,
            NativeRcPointee::Sized { ty, field_keys, .. }
                if self.intrusive_field_keys_for_sized(*ty, field_keys).is_some()
        );
        let c_id = self.bind_ident_or_temp(cell_expr, &mut stmts);
        stmts.extend(emit_native_weak_drop_stmts_for(c_id, is_intrusive));
        Ok(Some(Lowered::Done(stmts)))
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
        let peeled_res = self.table.peeled(res_ty);
        let variants = self.table.variants(peeled_res);
        let Some(some_v) = variants
            .iter()
            .find(|v| value::variant_name(self.interns, v) == "Some")
        else {
            return Ok(None);
        };
        let Some(rc_ty) = some_v.fields.first().map(|f| f.ty) else {
            return Ok(None);
        };
        if is_rc_cell_committed(self.table, self.plans, rc_ty) {
            return Ok(None);
        }
        let w_expr = self.expr_of(*recv)?;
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
        Ok(Some(Lowered::Value(prelude, out)))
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
        let w_expr = self.expr_of(*recv)?;
        let mut prelude = Vec::new();
        let carrier = self.unwrap_native_rc_ref(weak_ty, w_expr, &mut prelude);
        let cell_expr = if pointee.is_fat() {
            jsast::member(carrier, ptr::PTR)
        } else {
            carrier
        };
        let out = match operation {
            StandardOperation::NativeWeakStrongCount => {
                jsast::u32_wrap(jsast::member(cell_expr, RC_STRONG))
            }
            StandardOperation::NativeWeakWeakCount => {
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
            }
            _ => unreachable!("guarded by caller"),
        };
        Ok(Some(Lowered::Value(prelude, out)))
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
        let a_expr = self.expr_of(*a_arg)?;
        let b_expr = self.expr_of(*b_arg)?;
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
        Ok(Some(Lowered::Value(prelude, eq)))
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
        let raw_expr = self.expr_of(*arg0)?;
        let mut prelude = Vec::new();
        let carrier = if by_value {
            self.unwrap_native_rc_val(weak_ty, raw_expr, &mut prelude).0
        } else {
            self.unwrap_native_rc_ref(weak_ty, raw_expr, &mut prelude)
        };
        let needs_raw_map = self.heap().native_rc_needs_raw_map(weak_ty);
        let out = self.emit_weak_cell_to_raw_ptr(pointee, carrier, needs_raw_map, &mut prelude)?;
        Ok(Some(Lowered::Value(prelude, out)))
    }

    fn emit_weak_cell_to_raw_ptr(
        &mut self,
        pointee: NativeRcPointee,
        carrier: Expr,
        needs_raw_map: bool,
        prelude: &mut Vec<Stmt>,
    ) -> Res<Expr> {
        match pointee {
            NativeRcPointee::Sized {
                indirect: false, ..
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
                indirect: true,
                field_keys,
                ..
            } => {
                let c_id = self.bind_ident_or_temp(carrier, prelude);
                if self
                    .intrusive_field_keys_for_sized(ty, &field_keys)
                    .is_some()
                {
                    return Ok(jsast::cond(
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::member(c_id.clone(), RC_WEAK),
                            jsast::num(0),
                        ),
                        jsast::num(DANGLING_PTR_NUM),
                        c_id,
                    ));
                }
                let out_name = self.alloc_temp();
                let out_id = jsast::id(out_name.clone());
                let mut non_dangling = Vec::new();
                let (b_v, v_id) = self.temp(jsast::member(c_id.clone(), RC_VAL));
                non_dangling.push(b_v);
                let (b_k, k_id) = self.temp(jsast::cond(
                    jsast::binary(BinOp::StrictNe, v_id.clone(), jsast::undefined()),
                    v_id,
                    jsast::binary(
                        BinOp::Or,
                        jsast::member(c_id.clone(), RC_RAW_SENTINEL),
                        jsast::assign(
                            jsast::AssignTarget::member(c_id.clone(), RC_RAW_SENTINEL),
                            jsast::object_of(Vec::new()),
                        ),
                    ),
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
                let r_id = self.bind_ident_or_temp(carrier, prelude);
                let (b_c, c_id) = self.temp(jsast::member(r_id.clone(), ptr::PTR));
                prelude.push(b_c);
                let buf_name = self.alloc_temp();
                let buf_id = jsast::id(buf_name.clone());
                let mut non_dangling = Vec::new();
                if is_str && !self.is_fat_str() {
                    non_dangling.push(ensure_str_cell_u8_buf_stmts(&c_id, self.is_host_utf16()));
                }
                let sentinel_init = if is_str {
                    jsast::new(jsast::id("Uint8Array"), vec![jsast::num(0)])
                } else {
                    jsast::array(Vec::new())
                };
                let (b_v, v_id) = self.temp(jsast::member(c_id.clone(), RC_VAL));
                non_dangling.push(b_v);
                let (b_k, k_id) = self.temp(jsast::cond(
                    jsast::binary(BinOp::StrictNe, v_id.clone(), jsast::undefined()),
                    v_id,
                    jsast::binary(
                        BinOp::Or,
                        jsast::member(c_id.clone(), RC_RAW_SENTINEL),
                        jsast::assign(
                            jsast::AssignTarget::member(c_id.clone(), RC_RAW_SENTINEL),
                            sentinel_init,
                        ),
                    ),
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
                let (b_k, k_id) = self.temp(jsast::cond(
                    jsast::binary(BinOp::StrictNe, v_id.clone(), jsast::undefined()),
                    v_id,
                    jsast::binary(
                        BinOp::Or,
                        jsast::member(c_id.clone(), RC_RAW_SENTINEL),
                        jsast::assign(
                            jsast::AssignTarget::member(c_id.clone(), RC_RAW_SENTINEL),
                            jsast::object_of(Vec::new()),
                        ),
                    ),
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
        let ptr_expr = self.expr_of(*ptr_v)?;
        let mut prelude = Vec::new();
        let p_id = self.bind_ident_or_temp(ptr_expr, &mut prelude);
        let c_name = self.alloc_temp();
        let c_id = jsast::id(c_name.clone());

        let carrier = match pointee {
            NativeRcPointee::Sized {
                indirect: false, ..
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
                ty,
                indirect: true,
                field_keys,
                ..
            } => {
                if self
                    .intrusive_field_keys_for_sized(ty, &field_keys)
                    .is_some()
                {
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
                            jsast::if_(
                                jsast::binary(
                                    BinOp::Or,
                                    jsast::not(p_id.clone()),
                                    jsast::binary(
                                        BinOp::StrictEq,
                                        jsast::member(p_id.clone(), RC_STRONG),
                                        jsast::undefined(),
                                    ),
                                ),
                                vec![jsast::expr_stmt(call_rt(
                                    ShimHelper::JsAbort,
                                    vec![jsast::string("Weak::from_raw: invalid raw pointer")],
                                ))],
                            ),
                            jsast::assign_stmt(jsast::AssignTarget::ident(c_name), p_id),
                        ],
                    ));
                    c_id
                } else {
                    let mut non_dangling = Vec::new();
                    let map_id = self.bind_rc_raw_map(&mut non_dangling);
                    non_dangling.push(jsast::assign_stmt(
                        jsast::AssignTarget::ident(c_name.clone()),
                        jsast::method_call(map_id, "get", vec![p_id.clone()]),
                    ));
                    non_dangling.push(jsast::if_(
                        jsast::not(c_id.clone()),
                        vec![jsast::expr_stmt(call_rt(
                            ShimHelper::JsAbort,
                            vec![jsast::string("Weak::from_raw: invalid raw pointer")],
                        ))],
                    ));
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
                let mut non_dangling = Vec::new();
                let map_id = self.bind_rc_raw_map(&mut non_dangling);
                non_dangling.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(c_name.clone()),
                    jsast::method_call(map_id, "get", vec![buf_id.clone()]),
                ));
                non_dangling.push(jsast::if_(
                    jsast::not(c_id.clone()),
                    vec![jsast::expr_stmt(call_rt(
                        ShimHelper::JsAbort,
                        vec![jsast::string("Weak::from_raw: invalid raw pointer")],
                    ))],
                ));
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
                let (b_m, m_id) = self.temp(jsast::member(p_id.clone(), ptr::META));
                prelude.push(b_m);
                let mut ind_stmts = Vec::new();
                let map_id = self.bind_rc_raw_map(&mut ind_stmts);
                ind_stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(c_name.clone()),
                    jsast::method_call(map_id, "get", vec![jsast::member(p_id.clone(), ptr::PTR)]),
                ));
                prelude.push(jsast::if_else(
                    jsast::member(m_id.clone(), VTABLE_DIRECT_FLAG),
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident(c_name),
                        ptr::slot_buf(jsast::member(p_id, ptr::PTR)),
                    )],
                    ind_stmts,
                ));
                prelude.push(jsast::if_(
                    jsast::not(c_id.clone()),
                    vec![jsast::expr_stmt(call_rt(
                        ShimHelper::JsAbort,
                        vec![jsast::string("Weak::from_raw: invalid raw pointer")],
                    ))],
                ));
                ptr::fat_dyn(c_id, m_id)
            }
        };
        Ok(Some(Lowered::Value(
            prelude,
            self.wrap_native_rc_val(weak_ty, carrier),
        )))
    }

    /// Lowers `Rc::ptr_eq` / `Arc::ptr_eq` (`StandardOperation::RcPtrEq`) for `NativeRc` types
    /// directly to single-instruction identity equality (`a === b` / `a.$p === b.$p`).
    pub(super) fn try_lower_native_rc_ptr_eq(&mut self, args: &[ValueId]) -> Res<Option<Lowered>> {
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
        let a_expr = self.expr_of(*a_arg)?;
        let b_expr = self.expr_of(*b_arg)?;
        let mut prelude = Vec::new();
        let a_car = self.unwrap_native_rc_ref(rc_ty, a_expr, &mut prelude);
        let b_car = self.unwrap_native_rc_ref(rc_ty, b_expr, &mut prelude);
        let eq = if pointee.is_fat() {
            jsast::binary(
                BinOp::StrictEq,
                jsast::member(a_car, ptr::PTR),
                jsast::member(b_car, ptr::PTR),
            )
        } else {
            jsast::binary(BinOp::StrictEq, a_car, b_car)
        };
        Ok(Some(Lowered::Value(prelude, eq)))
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
            let is_intrusive = matches!(
                &pointee,
                NativeRcPointee::Sized { ty, field_keys, .. }
                    if self.intrusive_field_keys_for_sized(*ty, field_keys).is_some()
            );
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
        let Some(drop_stmts) = build_native_rc_drop_stmts_with_dyn_noop(
            table,
            plans,
            pointee,
            dyn_noop,
            &carrier,
            &c_id,
            &mut || self.alloc_temp(),
        ) else {
            return Ok(None);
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
            let out = if weak {
                cx.emit_weak_cell_to_raw_ptr(
                    pointee,
                    jsast::id("c"),
                    needs_raw_map,
                    &mut body_stmts,
                )
            } else {
                cx.emit_live_cell_to_raw_ptr(
                    pointee,
                    jsast::id("c"),
                    needs_raw_map,
                    &mut body_stmts,
                )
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
        };
        let dir_pt = NativeRcPointee::Sized {
            ty: TypeId(2),
            indirect: false,
            zst: false,
            field_keys: None,
        };
        let slice_pt = NativeRcPointee::Slice {
            elem_ty: TypeId(2),
            elem_zst: false,
            elem_indirect: false,
            elem_ta: Some(TypedArrayKind::U8),
            elem_utf16_str: false,
        };

        let mut node_fns = String::new();
        for (name, weak, pt) in [
            ("live_ind", false, ind_pt.clone()),
            ("live_dir", false, dir_pt),
            ("live_slice", false, slice_pt.clone()),
            ("live_str", false, NativeRcPointee::Str),
            ("live_dyn", false, NativeRcPointee::Dyn),
            ("weak_ind", true, ind_pt),
            ("weak_slice", true, slice_pt),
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
                    ..
                }
            ) {
                assert!(
                    tracked.contains("rc_raw_map") && tracked.contains(".set("),
                    "{name}_tracked must register in rc_raw_map:\n{tracked}"
                );
            }
            node_fns.push_str(&elided);
            node_fns.push('\n');
        }

        // Execute elided raw-ptr conversions in Node (with NO `rc_raw_map` on `__rt`!) to verify
        // exact pointer values, `Str` UTF-8 materialization, `Dyn` direct/indirect dispatch,
        // non-decrementing strong count (for `into_raw`), and dead-Weak `$rp` identity.
        let script = format!(
            "'use strict';\n\
             const assert = require('node:assert/strict');\n\
             const __rt = {{\n\
               bstr_bytes_mut(s) {{\n\
                 const b = new Uint8Array(s.length);\n\
                 for (let i = 0; i < s.length; i++) b[i] = s.charCodeAt(i);\n\
                 return {{ $b: b, $o: 0, $l: b.length }};\n\
               }},\n\
             }};\n\
             {node_fns}\n\
             const payload = {{ x: 42 }};\n\
             const cInd = {{ $rc: 1, $wc: 1, $v: payload }};\n\
             assert.strictEqual(live_ind_elided(cInd), payload);\n\
             assert.strictEqual(cInd.$rc, 1, 'into_raw/as_ptr must never decrement $rc');\n\
             const cDir = {{ $rc: 1, $wc: 1, $v: 99 }};\n\
             const sDir = live_dir_elided(cDir);\n\
             assert.strictEqual(sDir.$b[sDir.$o], 99);\n\
             const buf = new Uint8Array([1, 2, 3]);\n\
             const cSl = {{ $p: {{ $rc: 1, $wc: 1, $v: buf }}, $m: 3 }};\n\
             const sl = live_slice_elided(cSl);\n\
             assert.strictEqual(sl.$b, buf);\n\
             assert.strictEqual(sl.$o, 0);\n\
             assert.strictEqual(sl.$l, 3);\n\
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
             const deadWk = {{ $rc: 0, $wc: 1, $v: undefined }};\n\
             const p1 = weak_ind_elided(deadWk);\n\
             const p2 = weak_ind_elided(deadWk);\n\
             assert.strictEqual(p1, p2, 'dead Weak must keep stable $rp sentinel identity');\n\
             assert.strictEqual(weak_ind_elided({{ $rc: 0, $wc: 0, $v: undefined }}), 4294967295);\n"
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node");
        assert!(
            out.status.success(),
            "elided NativeRc raw-ptr Node test failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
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
                    principal: Some(principal),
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
        vtables_rcfree.insert((conc_ty, Some(trait_sub)), "VT_HANDLER_SUB".to_owned());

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
                    principal: Some(trait_def),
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

        let s_vnode = interns.intern_str("VNode");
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
                            ty: u32_ty,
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
                    arguments: vec![u32_ty, u32_ty],
                    result: rc_ty,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let k = b.param(u32_ty, O);
            let d = b.param(u32_ty, O);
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
                    arguments: vec![weak_ty, u32_ty, u32_ty],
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
            let d = b.param(u32_ty, O);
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

        // Execute the complete intrusive lifecycle in Node.js!
        let script = format!(
            "'use strict';\n\
             const assert = require('node:assert/strict');\n\
             let _dead = null;\n\
             const __rt = {{\n\
               rc_dead_cell() {{ return _dead || (_dead = {{ $rc: 0, $wc: 0, $v: undefined }}); }},\n\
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
             assert.strictEqual(pBefore, rDrop);\n\
             assert.strictEqual(wk_as_ptr(slot(wDrop)), pBefore);\n\
             rc_drop(slot(rDrop));\n\
             assert.strictEqual(dropEvents.length, 1);\n\
             assert.deepStrictEqual(dropEvents[0], {{ rc: 0, wc: 2, kind: 111, dom: 222, upg: null }});\n\
             assert.strictEqual(rDrop.$rc, 0);\n\
             assert.strictEqual(rDrop.$wc, 1);\n\
             assert.strictEqual(rDrop.kind, undefined, 'live Weak must not retain cleared payload fields');\n\
             assert.strictEqual(rDrop.dom, undefined);\n\
             assert.deepStrictEqual(Object.keys(rDrop), ['$rc', '$wc', 'kind', 'dom']);\n\
             assert.strictEqual(wk_upgrade(slot(wDrop)), null);\n\
             assert.strictEqual(wk_as_ptr(slot(wDrop)), pBefore, 'Weak::as_ptr keeps exact identity after Rc::drop');\n\
             assert.strictEqual(wk_from_raw(wk_as_ptr(slot(wDrop))), wDrop);\n\
             assert.strictEqual(wk_from_raw(4294967295), __rt.rc_dead_cell());\n\
             wk_drop(slot(wDrop));\n\
             assert.strictEqual(wDrop.$wc, 0);\n\
             assert.strictEqual('$v' in wDrop, false, 'Weak::drop must never add $v onto intrusive cell');\n\
             // 4. Rc::drop with panic unwind still decrements $wc and clears fields\n\
             const rPan = rc_new_fused(5, 6);\n\
             const wPan = rc_downgrade(slot(rPan));\n\
             shouldThrowInDrop = true;\n\
             assert.throws(() => rc_drop_unwind(slot(rPan)), /drop-panic/);\n\
             shouldThrowInDrop = false;\n\
             assert.strictEqual(rPan.$rc, 0);\n\
             assert.strictEqual(rPan.$wc, 1);\n\
             assert.strictEqual(rPan.kind, undefined);\n\
             assert.strictEqual(rPan.dom, undefined);\n\
             assert.strictEqual(wk_upgrade(slot(wPan)), null);\n\
             // 5. Rc::try_unwrap: Ok has NO $rc/$wc keys; Err keeps rc intact; live Weak cleared\n\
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
             assert.strictEqual(rUnwrap.kind, undefined);\n\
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
}
