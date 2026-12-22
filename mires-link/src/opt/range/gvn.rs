//! Global value numbering and exact `Vec`/slice length unification for [`Analysis`].

use std::collections::{BTreeMap, BTreeSet};

use mires_object::index_vec::IndexVec;

use crate::analysis::arena::{find_counted_push_loop_len, ReturnVecLen};
use crate::analysis::effects::{classify_pure_js_string_op, PureJsStringOp};
use crate::analysis::heap::{is_direct_global_vec_ty, is_global_vec_ty, is_vec_len_field};
use crate::jir::repr::{CellId, Dominators, Func, OpKind, Proj, RBlockId, RCallee, Root, ValueId};
use crate::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, ConstTree, DropGlue, StandardOperation, TypeId, UnaryOp,
};
use crate::jir::types::TypeKind;
use crate::jir::TypeTable;

use super::facts::{simple_binop_tag, simple_cast_tag, simple_unop_tag, SimpleGvnKey};
use super::{
    is_slice_pointer, is_vec_len_preserving_call, peeled_desc, Analysis, RangeInputs, VecRootKey,
};
use crate::fast_hash::LookupMap;

/// Exact length provenance for a `Vec`, slice, or length SSA value / cell.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum LenOrigin {
    /// Exact dynamic length SSA value.
    Dynamic(ValueId),
    /// Exact compile-time constant length (e.g. `VecNew`, `NativeVecFromArray`, `ReturnVecLen::Const`).
    Const(u128),
    /// Exact `1 << shift` length at bit width `bits` (e.g. `ReturnVecLen::OneShlParam`).
    OneShl { shift: ValueId, bits: u32 },
}

/// Bundles exact dynamic, constant, and `1 << k` length tracking across `Vec` values, cells, and
/// storage roots during [`Analysis::number_values`].
struct VecLenTracker {
    vec_len: BTreeMap<ValueId, LenOrigin>,
    cell_len: BTreeMap<CellId, LenOrigin>,
    cell_borrows: BTreeMap<ValueId, CellId>,
    cell_len_mutated: BTreeSet<CellId>,
    val_vec_root: BTreeMap<ValueId, VecRootKey>,
    root_len_mutated: BTreeSet<VecRootKey>,
    unmutated_root_len: BTreeMap<VecRootKey, ValueId>,
    block_root_len: BTreeMap<VecRootKey, ValueId>,
    block_nonempty_roots: BTreeSet<VecRootKey>,
    dom_push_blocks: BTreeMap<VecRootKey, Vec<RBlockId>>,
    nonempty_slices: BTreeSet<ValueId>,
    param_eq_slice_len: BTreeMap<ValueId, ValueId>,
}

fn is_vec_push_call(semantic: &CallSemantic) -> bool {
    matches!(
        semantic,
        CallSemantic::Standard(
            StandardOperation::VecPush
                | StandardOperation::VecPushMut
                | StandardOperation::NativeVecPush
                | StandardOperation::NativeVecPushMut
        )
    )
}

fn is_immut_ref_ty(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        peeled_desc(table, ty).map(|d| &d.kind),
        Some(TypeKind::Reference { mutable: false, .. })
    )
}

impl VecLenTracker {
    /// Pre-scans local `Vec` cells, `VecRootKey` provenance, mutation sets, and `ParamSliceEqLen`
    /// equivalences before the RPO numbering pass.
    fn scan_vec_roots(doms: &Dominators, ctx: RangeInputs<'_>) -> Self {
        let func = ctx.func;
        let table = ctx.table;
        let (cell_borrows, cell_len_mutated) = Self::scan_vec_cells(doms, ctx);
        let val_vec_root = Self::scan_vec_root_keys(doms, func, table, &cell_borrows);
        let root_len_mutated = Self::collect_mutated_vec_roots(
            func,
            table,
            ctx.interns,
            &cell_len_mutated,
            &val_vec_root,
        );
        let dom_push_blocks =
            Self::collect_monotone_push_blocks(doms, func, table, ctx.interns, &val_vec_root);

        // Map `ParamSliceEqLen` equivalence: canon slice param `pb` -> canon slice param `pa`.
        let mut param_eq_slice_len: BTreeMap<ValueId, ValueId> = BTreeMap::new();
        if let Some(af) = ctx.arena_facts {
            if let Some(eqs) = af.param_slice_eq_len.get(&func.item) {
                for eq in eqs {
                    if let (Some(&va), Some(&vb)) =
                        (func.params().get(eq.param_a), func.params().get(eq.param_b))
                    {
                        param_eq_slice_len.insert(vb, va);
                    }
                }
            }
        }

        Self {
            vec_len: BTreeMap::new(),
            cell_len: BTreeMap::new(),
            cell_borrows,
            cell_len_mutated,
            val_vec_root,
            root_len_mutated,
            unmutated_root_len: BTreeMap::new(),
            block_root_len: BTreeMap::new(),
            block_nonempty_roots: BTreeSet::new(),
            dom_push_blocks,
            nonempty_slices: BTreeSet::new(),
            param_eq_slice_len,
        }
    }

    /// Pre-scans local `Vec` cells to identify whole-cell borrows and length-mutated cells.
    fn scan_vec_cells(
        doms: &Dominators,
        ctx: RangeInputs<'_>,
    ) -> (BTreeMap<ValueId, CellId>, BTreeSet<CellId>) {
        let func = ctx.func;
        let table = ctx.table;
        let interns = ctx.interns;

        let mut cell_borrows: BTreeMap<ValueId, CellId> = BTreeMap::new();
        let mut cell_store_val: BTreeMap<CellId, Option<ValueId>> = BTreeMap::new();
        let mut cell_len_mutated: BTreeSet<CellId> = BTreeSet::new();
        for block in &func.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::BorrowView {
                        root: Root::Cell(c),
                        path,
                        ..
                    } if is_global_vec_ty(table, func.cells[*c].ty) => {
                        if path.is_empty() {
                            if let Some(res) = op.result {
                                cell_borrows.insert(res, *c);
                            }
                        } else if !interns.is_some_and(|i| {
                            matches!(path.as_slice(), [Proj::Field { field, .. }] if is_vec_len_field(table, i, func.cells[*c].ty, *field))
                        }) {
                            cell_len_mutated.insert(*c);
                        }
                    }
                    OpKind::RawView {
                        root: Root::Cell(c),
                        ..
                    } if is_global_vec_ty(table, func.cells[*c].ty) => {
                        cell_len_mutated.insert(*c);
                    }
                    OpKind::CellStore { cell, v }
                        if is_global_vec_ty(table, func.cells[*cell].ty) =>
                    {
                        cell_store_val
                            .entry(*cell)
                            .and_modify(|slot| {
                                *slot = None;
                                cell_len_mutated.insert(*cell);
                            })
                            .or_insert(Some(*v));
                    }
                    _ => {}
                }
            }
        }
        if cell_borrows.is_empty() {
            return (cell_borrows, cell_len_mutated);
        }
        // Propagate `cell_borrows` through `Copy`/`Move`/whole-ref reborrows so copying `&v` or
        // `&mut v` doesn't falsely taint `v` as length-mutated.
        for &b in &doms.rpo {
            for op in func.blocks[b].all_ops() {
                let Some(res) = op.result else { continue };
                match &op.kind {
                    OpKind::Copy(s) | OpKind::Move(s) => {
                        if let Some(&cid) = cell_borrows.get(s) {
                            cell_borrows.insert(res, cid);
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(s),
                        path,
                        ..
                    } if matches!(path.as_slice(), [] | [Proj::Deref]) => {
                        if let Some(&cid) = cell_borrows.get(s) {
                            cell_borrows.insert(res, cid);
                        }
                    }
                    _ => {}
                }
            }
        }
        // Any call/op on a borrow of a `Vec` cell other than length-preserving ops or immutable
        // `&Vec<T>` calls marks it length-mutated.
        for block in &func.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::Call { semantic, args, .. } => {
                        for &a in args {
                            if let Some(&cid) = cell_borrows.get(&a) {
                                if !is_vec_len_preserving_call(semantic)
                                    && !is_immut_ref_ty(table, func.values[a].ty)
                                {
                                    cell_len_mutated.insert(cid);
                                }
                            }
                        }
                    }
                    OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    OpKind::Drop {
                        root: Root::Value(v),
                        path,
                        ..
                    } if path.is_empty() && is_direct_global_vec_ty(table, func.values[*v].ty) => {}
                    OpKind::BorrowView {
                        root: Root::Value(v),
                        path,
                        mutable,
                    } if matches!(path.as_slice(), [] | [Proj::Deref])
                        || (!mutable
                            && interns.is_some_and(|i| {
                                let bty = table
                                    .pointee(func.values[*v].ty)
                                    .unwrap_or(func.values[*v].ty);
                                matches!(
                                    path.as_slice(),
                                    [Proj::Field { field, .. }]
                                        | [Proj::Deref, Proj::Field { field, .. }]
                                        if is_vec_len_field(table, i, bty, *field)
                                )
                            })) => {}
                    _ => {
                        op.kind.for_each_use(|u| {
                            if let Some(&cid) = cell_borrows.get(&u) {
                                cell_len_mutated.insert(cid);
                            }
                        });
                    }
                }
            }
        }
        (cell_borrows, cell_len_mutated)
    }

    /// Maps each SSA value to its canonical `VecRootKey` for same-`Vec` length unification.
    fn scan_vec_root_keys(
        doms: &Dominators,
        func: &Func,
        table: &TypeTable,
        cell_borrows: &BTreeMap<ValueId, CellId>,
    ) -> BTreeMap<ValueId, VecRootKey> {
        let mut val_vec_root: BTreeMap<ValueId, VecRootKey> = BTreeMap::new();
        for (pi, &pv) in func.params().iter().enumerate() {
            let pty = func.values[pv].ty;
            if is_global_vec_ty(table, pty)
                || table
                    .pointee(pty)
                    .is_some_and(|pt| is_global_vec_ty(table, pt))
            {
                val_vec_root.insert(pv, VecRootKey::Param(pi));
            }
        }
        for (&bv, &cid) in cell_borrows {
            val_vec_root.insert(bv, VecRootKey::Cell(cid));
        }
        for &b in &doms.rpo {
            for &param in &func.blocks[b].params {
                if b.0 != 0 {
                    let pty = func.values[param].ty;
                    if is_global_vec_ty(table, pty)
                        || table
                            .pointee(pty)
                            .is_some_and(|pt| is_global_vec_ty(table, pt))
                    {
                        val_vec_root.insert(param, VecRootKey::Value(param));
                    }
                }
            }
            for op in func.blocks[b].all_ops() {
                let Some(res) = op.result else { continue };
                match &op.kind {
                    OpKind::Copy(s) | OpKind::Move(s) => {
                        if let Some(&rk) = val_vec_root.get(s) {
                            val_vec_root.insert(res, rk);
                        }
                    }
                    OpKind::CellLoad(c) if is_global_vec_ty(table, func.cells[*c].ty) => {
                        val_vec_root.insert(res, VecRootKey::Cell(*c));
                    }
                    OpKind::Call { .. } if is_global_vec_ty(table, func.values[res].ty) => {
                        val_vec_root.insert(res, VecRootKey::Value(res));
                    }
                    OpKind::BorrowView { root, path, .. } => match (root, path.as_slice()) {
                        (Root::Value(v), [Proj::Deref] | []) => {
                            if let Some(&rk) = val_vec_root.get(v) {
                                val_vec_root.insert(res, rk);
                            }
                        }
                        (
                            Root::Value(v),
                            [Proj::Deref, Proj::Field { field, ty }] | [Proj::Field { field, ty }],
                        ) if is_global_vec_ty(table, *ty) => {
                            if let Some(pi) = func.params().iter().position(|&p| p == *v) {
                                val_vec_root.insert(res, VecRootKey::ParamField(pi, *field));
                            }
                        }
                        (Root::Cell(c), [Proj::Field { field, ty }])
                            if is_global_vec_ty(table, *ty) =>
                        {
                            val_vec_root.insert(res, VecRootKey::CellField(*c, *field));
                        }
                        _ => {}
                    },
                    _ => {}
                }
            }
        }
        val_vec_root
    }

    /// Collects every `VecRootKey` whose length may be mutated anywhere in `func`.
    fn collect_mutated_vec_roots(
        func: &Func,
        table: &TypeTable,
        interns: Option<&crate::jir::interns::Interns>,
        cell_len_mutated: &BTreeSet<CellId>,
        val_vec_root: &BTreeMap<ValueId, VecRootKey>,
    ) -> BTreeSet<VecRootKey> {
        let mut root_len_mutated: BTreeSet<VecRootKey> = cell_len_mutated
            .iter()
            .copied()
            .map(VecRootKey::Cell)
            .collect();
        if val_vec_root.is_empty() {
            return root_len_mutated;
        }
        let mut edge_transfers: Vec<(VecRootKey, VecRootKey)> = Vec::new();
        let mut cell_transfers: Vec<(VecRootKey, CellId)> = Vec::new();
        for block in &func.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::Call { semantic, args, .. } => {
                        if !is_vec_len_preserving_call(semantic) {
                            for &a in args {
                                if let Some(&rk) = val_vec_root.get(&a) {
                                    if !is_immut_ref_ty(table, func.values[a].ty) {
                                        root_len_mutated.insert(rk);
                                    }
                                }
                            }
                            // Any opaque call taking `&mut Holder` could mutate `Holder`'s vec fields.
                            if !matches!(semantic, CallSemantic::Standard(_)) {
                                for &a in args {
                                    let aty = func.values[a].ty;
                                    if matches!(
                                        peeled_desc(table, aty).map(|d| &d.kind),
                                        Some(TypeKind::Reference { mutable: true, .. })
                                    ) {
                                        if let Some(pi) = func.params().iter().position(|&p| p == a)
                                        {
                                            for rk in val_vec_root.values() {
                                                if matches!(rk, VecRootKey::ParamField(p, _) if *p == pi)
                                                {
                                                    root_len_mutated.insert(*rk);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    OpKind::Drop {
                        root: Root::Value(v),
                        path,
                        ..
                    } if path.is_empty() && is_direct_global_vec_ty(table, func.values[*v].ty) => {}
                    OpKind::CellStore { cell, v } => {
                        if let Some(&rk) = val_vec_root.get(v) {
                            cell_transfers.push((rk, *cell));
                        }
                    }
                    OpKind::Field { base, field, .. }
                        if interns.is_some_and(|i| {
                            is_vec_len_field(table, i, func.values[*base].ty, *field)
                        }) => {}
                    OpKind::BorrowView {
                        root: Root::Value(v),
                        path,
                        mutable,
                    } => {
                        let safe = matches!(path.as_slice(), [] | [Proj::Deref])
                            || (!mutable
                                && interns.is_some_and(|i| {
                                    let bty = table
                                        .pointee(func.values[*v].ty)
                                        .unwrap_or(func.values[*v].ty);
                                    matches!(
                                        path.as_slice(),
                                        [Proj::Field { field, .. }]
                                            | [Proj::Deref, Proj::Field { field, .. }]
                                            if is_vec_len_field(table, i, bty, *field)
                                    )
                                }));
                        if !safe {
                            if let Some(&rk) = val_vec_root.get(v) {
                                root_len_mutated.insert(rk);
                            }
                        }
                    }
                    OpKind::SetField { base, .. } => {
                        if let Some(&rk) = val_vec_root.get(base) {
                            root_len_mutated.insert(rk);
                        }
                    }
                    OpKind::StoreThrough { ptr, .. } => {
                        if let Some(&rk) = val_vec_root.get(ptr) {
                            root_len_mutated.insert(rk);
                        }
                    }
                    OpKind::RawView { root, .. } => match root {
                        Root::Cell(c) => {
                            root_len_mutated.insert(VecRootKey::Cell(*c));
                        }
                        Root::Value(v) => {
                            if let Some(&rk) = val_vec_root.get(v) {
                                root_len_mutated.insert(rk);
                            }
                        }
                    },
                    _ => {
                        op.kind.for_each_use(|u| {
                            if let Some(&rk) = val_vec_root.get(&u) {
                                if !is_immut_ref_ty(table, func.values[u].ty) {
                                    root_len_mutated.insert(rk);
                                }
                            }
                        });
                    }
                }
            }
            for (target, args) in block.term.edges() {
                for (&arg, &param) in args.iter().zip(&func.blocks[target].params) {
                    if let Some(&arg_rk) = val_vec_root.get(&arg) {
                        if !is_immut_ref_ty(table, func.values[arg].ty) {
                            if let Some(&param_rk) = val_vec_root.get(&param) {
                                edge_transfers.push((arg_rk, param_rk));
                            } else {
                                root_len_mutated.insert(arg_rk);
                            }
                        }
                    }
                }
            }
        }
        // Propagate length mutation across block-param edge transfers and cell stores (a `NativeVec`
        // SSA value shares object identity with any `Cell` or block param it flows into).
        loop {
            let mut changed = false;
            for &(from_rk, to_rk) in &edge_transfers {
                if root_len_mutated.contains(&to_rk) && root_len_mutated.insert(from_rk) {
                    changed = true;
                }
                if root_len_mutated.contains(&from_rk) && root_len_mutated.insert(to_rk) {
                    changed = true;
                }
            }
            for &(val_rk, cell) in &cell_transfers {
                let cell_rk = VecRootKey::Cell(cell);
                if root_len_mutated.contains(&cell_rk) && root_len_mutated.insert(val_rk) {
                    changed = true;
                }
                if root_len_mutated.contains(&val_rk) && root_len_mutated.insert(cell_rk) {
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        root_len_mutated
    }

    /// Collects blocks that push to a monotone-push-only `Vec` root (one that never shrinks or is
    /// overwritten after its push), so any block strictly dominated by a push block knows `len >= 1`.
    fn collect_monotone_push_blocks(
        doms: &Dominators,
        func: &Func,
        table: &TypeTable,
        interns: Option<&crate::jir::interns::Interns>,
        val_vec_root: &BTreeMap<ValueId, VecRootKey>,
    ) -> BTreeMap<VecRootKey, Vec<RBlockId>> {
        if val_vec_root.is_empty() {
            return BTreeMap::new();
        }
        let mut cell_stores: BTreeMap<CellId, Vec<(RBlockId, usize)>> = BTreeMap::new();
        let mut may_shrink: BTreeSet<VecRootKey> = BTreeSet::new();
        let mut raw_pushes: BTreeMap<VecRootKey, Vec<(RBlockId, usize)>> = BTreeMap::new();
        let mut edge_transfers: Vec<(VecRootKey, VecRootKey)> = Vec::new();
        let mut cell_transfers: Vec<(VecRootKey, CellId)> = Vec::new();

        for (bid, block) in func.blocks.iter_enumerated() {
            for (idx, op) in block.all_ops().enumerate() {
                match &op.kind {
                    OpKind::Call { semantic, args, .. } => {
                        if is_vec_push_call(semantic) {
                            if let Some(&rk) = args.first().and_then(|a| val_vec_root.get(a)) {
                                raw_pushes.entry(rk).or_default().push((bid, idx));
                            }
                            for &a in args.iter().skip(1) {
                                if let Some(&rk) = val_vec_root.get(&a) {
                                    if !is_immut_ref_ty(table, func.values[a].ty) {
                                        may_shrink.insert(rk);
                                    }
                                }
                            }
                        } else if !is_vec_len_preserving_call(semantic) {
                            for &a in args {
                                if let Some(&rk) = val_vec_root.get(&a) {
                                    if !is_immut_ref_ty(table, func.values[a].ty) {
                                        may_shrink.insert(rk);
                                    }
                                }
                            }
                        }
                    }
                    OpKind::CellStore { cell, v } => {
                        if is_global_vec_ty(table, func.cells[*cell].ty) {
                            cell_stores.entry(*cell).or_default().push((bid, idx));
                        }
                        if let Some(&rk) = val_vec_root.get(v) {
                            cell_transfers.push((rk, *cell));
                        }
                    }
                    OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    OpKind::Drop {
                        root: Root::Value(v),
                        path,
                        ..
                    } if path.is_empty() && is_direct_global_vec_ty(table, func.values[*v].ty) => {}
                    OpKind::Field { base, field, .. }
                        if interns.is_some_and(|i| {
                            is_vec_len_field(table, i, func.values[*base].ty, *field)
                        }) => {}
                    OpKind::BorrowView {
                        root: Root::Cell(c),
                        path,
                        ..
                    } if is_global_vec_ty(table, func.cells[*c].ty) => {
                        let safe = path.is_empty()
                            || interns.is_some_and(|i| {
                                matches!(
                                    path.as_slice(),
                                    [Proj::Field { field, .. }]
                                        if is_vec_len_field(table, i, func.cells[*c].ty, *field)
                                )
                            });
                        if !safe {
                            may_shrink.insert(VecRootKey::Cell(*c));
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(v),
                        path,
                        mutable,
                    } => {
                        let safe = matches!(path.as_slice(), [] | [Proj::Deref])
                            || (!mutable
                                && interns.is_some_and(|i| {
                                    let bty = table
                                        .pointee(func.values[*v].ty)
                                        .unwrap_or(func.values[*v].ty);
                                    matches!(
                                        path.as_slice(),
                                        [Proj::Field { field, .. }]
                                            | [Proj::Deref, Proj::Field { field, .. }]
                                            if is_vec_len_field(table, i, bty, *field)
                                    )
                                }));
                        if !safe {
                            if let Some(&rk) = val_vec_root.get(v) {
                                may_shrink.insert(rk);
                            }
                        }
                    }
                    OpKind::SetField { base, .. } => {
                        if let Some(&rk) = val_vec_root.get(base) {
                            may_shrink.insert(rk);
                        }
                    }
                    OpKind::StoreThrough { ptr, .. } => {
                        if let Some(&rk) = val_vec_root.get(ptr) {
                            may_shrink.insert(rk);
                        }
                    }
                    OpKind::RawView { root, .. } => match root {
                        Root::Cell(c) => {
                            may_shrink.insert(VecRootKey::Cell(*c));
                        }
                        Root::Value(v) => {
                            if let Some(&rk) = val_vec_root.get(v) {
                                may_shrink.insert(rk);
                            }
                        }
                    },
                    _ => {
                        op.kind.for_each_use(|u| {
                            if let Some(&rk) = val_vec_root.get(&u) {
                                if !is_immut_ref_ty(table, func.values[u].ty) {
                                    may_shrink.insert(rk);
                                }
                            }
                        });
                    }
                }
            }
            for (target, args) in block.term.edges() {
                for (&arg, &param) in args.iter().zip(&func.blocks[target].params) {
                    if let Some(&arg_rk) = val_vec_root.get(&arg) {
                        if !is_immut_ref_ty(table, func.values[arg].ty) {
                            if let Some(&param_rk) = val_vec_root.get(&param) {
                                edge_transfers.push((arg_rk, param_rk));
                            } else {
                                may_shrink.insert(arg_rk);
                            }
                        }
                    }
                }
            }
        }
        if raw_pushes.is_empty() {
            return BTreeMap::new();
        }
        loop {
            let mut changed = false;
            for &(from_rk, to_rk) in &edge_transfers {
                if may_shrink.contains(&to_rk) && may_shrink.insert(from_rk) {
                    changed = true;
                }
                if may_shrink.contains(&from_rk) && may_shrink.insert(to_rk) {
                    changed = true;
                }
            }
            for &(val_rk, cell) in &cell_transfers {
                let cell_rk = VecRootKey::Cell(cell);
                if may_shrink.contains(&cell_rk) && may_shrink.insert(val_rk) {
                    changed = true;
                }
                if may_shrink.contains(&val_rk) && may_shrink.insert(cell_rk) {
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        let mut out: BTreeMap<VecRootKey, Vec<RBlockId>> = BTreeMap::new();
        for (rk, sites) in raw_pushes {
            if may_shrink.contains(&rk)
                || !matches!(
                    rk,
                    VecRootKey::Cell(_) | VecRootKey::Value(_) | VecRootKey::Param(_)
                )
            {
                continue;
            }
            let valid_blocks: Vec<RBlockId> = if let VecRootKey::Cell(c) = rk {
                let stores = cell_stores.get(&c).map(Vec::as_slice).unwrap_or(&[]);
                if stores.len() > 1 {
                    continue;
                }
                sites
                    .into_iter()
                    .filter(|&(pb, pidx)| {
                        stores.first().is_none_or(|&(sb, sidx)| {
                            (sb != pb && doms.dominates(sb, pb)) || (sb == pb && sidx < pidx)
                        })
                    })
                    .map(|(pb, _)| pb)
                    .collect()
            } else {
                sites.into_iter().map(|(pb, _)| pb).collect()
            };
            if !valid_blocks.is_empty() {
                out.insert(rk, valid_blocks);
            }
        }
        out
    }

    fn is_root_nonempty_at(&self, doms: &Dominators, rk: VecRootKey, block: RBlockId) -> bool {
        self.block_nonempty_roots.contains(&rk)
            || self.dom_push_blocks.get(&rk).is_some_and(|pbs| {
                pbs.iter()
                    .any(|&pb| pb != block && doms.dominates(pb, block))
            })
    }

    fn is_mutated_vec_root(&self, v: ValueId, cv: ValueId) -> bool {
        self.val_vec_root
            .get(&v)
            .or_else(|| self.val_vec_root.get(&cv))
            .is_some_and(|rk| self.root_len_mutated.contains(rk))
    }

    fn len_origin(&self, v: ValueId, cv: ValueId) -> Option<LenOrigin> {
        self.vec_len
            .get(&v)
            .or_else(|| self.vec_len.get(&cv))
            .copied()
    }

    fn dyn_len(&self, v: ValueId, cv: ValueId) -> Option<ValueId> {
        match self.len_origin(v, cv) {
            Some(LenOrigin::Dynamic(dl)) => Some(dl),
            _ => None,
        }
    }

    fn propagate_val(&mut self, from: ValueId, canon_from: ValueId, to: ValueId) {
        if let Some(origin) = self.len_origin(from, canon_from) {
            self.vec_len.insert(to, origin);
        }
    }

    fn store_to_cell(&mut self, cell: CellId, v: ValueId, cv: ValueId) {
        if !self.cell_len_mutated.contains(&cell) {
            if let Some(origin) = self.len_origin(v, cv) {
                self.cell_len.insert(cell, origin);
            } else {
                self.cell_len.remove(&cell);
            }
        } else {
            self.block_root_len.remove(&VecRootKey::Cell(cell));
        }
    }

    fn load_from_cell(&mut self, cell: CellId, to: ValueId) {
        if let Some(&origin) = self.cell_len.get(&cell) {
            self.vec_len.insert(to, origin);
        }
    }

    fn resolve_vec_len_val(
        &mut self,
        canon: &IndexVec<ValueId, ValueId>,
        vec_val: ValueId,
        result: ValueId,
    ) -> Option<ValueId> {
        let cv = canon[vec_val];
        if !self.is_mutated_vec_root(vec_val, cv) {
            match self.len_origin(vec_val, cv) {
                Some(LenOrigin::Dynamic(dl)) => return Some(canon[dl]),
                Some(origin @ (LenOrigin::Const(_) | LenOrigin::OneShl { .. })) => {
                    self.vec_len.insert(result, origin);
                }
                None => {}
            }
        }
        if let Some(&rk) = self
            .val_vec_root
            .get(&vec_val)
            .or_else(|| self.val_vec_root.get(&cv))
        {
            return self.unify_root_len(canon, rk, result);
        }
        None
    }

    fn unify_root_len(
        &mut self,
        canon: &IndexVec<ValueId, ValueId>,
        rk: VecRootKey,
        result: ValueId,
    ) -> Option<ValueId> {
        if !self.root_len_mutated.contains(&rk) {
            if let VecRootKey::Cell(c) = rk {
                match self.cell_len.get(&c).copied() {
                    Some(LenOrigin::Dynamic(dl)) => return Some(canon[dl]),
                    Some(origin @ (LenOrigin::Const(_) | LenOrigin::OneShl { .. })) => {
                        self.vec_len.insert(result, origin);
                    }
                    None => {}
                }
            }
            let entry = *self.unmutated_root_len.entry(rk).or_insert(result);
            return Some(canon[entry]);
        }
        let entry = *self.block_root_len.entry(rk).or_insert(result);
        Some(canon[entry])
    }

    fn apply_return_vec_len(
        &mut self,
        analysis: &Analysis,
        func: &Func,
        result: ValueId,
        args: &[ValueId],
        summary: &ReturnVecLen,
    ) {
        match summary {
            ReturnVecLen::Const(c) => {
                self.vec_len.insert(result, LenOrigin::Const(*c));
            }
            ReturnVecLen::Param(k) => {
                if let Some(&ak) = args.get(*k) {
                    self.vec_len
                        .insert(result, LenOrigin::Dynamic(analysis.canon(ak)));
                }
            }
            ReturnVecLen::ParamSliceLen(k) => {
                if let Some(&ak) = args.get(*k) {
                    if let Some(LenOrigin::Dynamic(dl)) = self.vec_len.get(&ak).copied() {
                        self.vec_len.insert(result, LenOrigin::Dynamic(dl));
                    }
                }
            }
            ReturnVecLen::OneShlParam { shift_param, bits } => {
                if let Some(&ak) = args.get(*shift_param) {
                    self.vec_len.insert(
                        result,
                        LenOrigin::OneShl {
                            shift: analysis.canon(ak),
                            bits: *bits,
                        },
                    );
                }
            }
            ReturnVecLen::CondBoolParam {
                cond_param,
                when_true,
                when_false,
            } => {
                if let Some(&cv) = args.get(*cond_param) {
                    match analysis.def_kind(func, analysis.canon(cv)) {
                        Some(OpKind::Const(ConstTree::Scalar { bits: 1, .. })) => {
                            self.apply_return_vec_len(analysis, func, result, args, when_true);
                        }
                        Some(OpKind::Const(ConstTree::Scalar { bits: 0, .. })) => {
                            self.apply_return_vec_len(analysis, func, result, args, when_false);
                        }
                        _ => {}
                    }
                }
            }
        }
    }
}

impl Analysis {
    /// Value numbering: congruent pure ops share one class representative, so equality of terms
    /// is equality of representatives. Assigned in reverse postorder, which is a dominance
    /// order, so an op's operands are numbered before it.
    pub(super) fn number_values(&mut self, ctx: RangeInputs<'_>) {
        let has_non_entry_params = ctx.func.blocks.len() > 1
            && ctx.func.blocks.iter().skip(1).any(|b| !b.params.is_empty());
        let incoming: Option<IndexVec<RBlockId, Vec<&[ValueId]>>> =
            has_non_entry_params.then(|| {
                let mut inc: IndexVec<RBlockId, Vec<&[ValueId]>> =
                    IndexVec::from_elem(Vec::new(), ctx.func.blocks.len());
                for block in &ctx.func.blocks {
                    for (target, args) in block.term.edges() {
                        if !ctx.func.blocks[target].params.is_empty() {
                            inc[target].push(args);
                        }
                    }
                }
                inc
            });

        let mut tracker = VecLenTracker::scan_vec_roots(&self.doms, ctx);
        self.number_rpo(ctx, incoming.as_ref(), &mut tracker);
        if let Some(ref incoming) = incoming {
            if !tracker.vec_len.is_empty() {
                self.unify_lockstep_slice_params(ctx.func, ctx.table, incoming, &mut tracker);
            }
        }
        if tracker.vec_len.is_empty() {
            self.len_origins = None;
        } else {
            let mut dense: IndexVec<ValueId, Option<LenOrigin>> =
                IndexVec::from_elem(None, ctx.func.values.len());
            for (v, orig) in tracker.vec_len {
                dense[v] = Some(orig);
            }
            self.len_origins = Some(dense);
        }
    }

    fn number_rpo(
        &mut self,
        ctx: RangeInputs<'_>,
        incoming: Option<&IndexVec<RBlockId, Vec<&[ValueId]>>>,
        tracker: &mut VecLenTracker,
    ) {
        let func = ctx.func;
        let table = ctx.table;
        let interns = ctx.interns;
        let mut classes: LookupMap<SimpleGvnKey, ValueId> = LookupMap::new();
        // Lazily precompute `defs` as `(RBlockId, usize)` pairs only if any Vec cell is mutated.
        let rdefs: Option<Vec<Option<(RBlockId, usize)>>> = (!tracker.cell_len_mutated.is_empty())
            .then(|| {
                self.defs
                    .iter()
                    .map(|d| d.map(|site| (site.block, site.index)))
                    .collect()
            });

        for rpo_idx in 0..self.doms.rpo.len() {
            let block = self.doms.rpo[rpo_idx];
            tracker.block_root_len.clear();
            tracker.block_nonempty_roots.clear();
            // A block parameter whose every incoming edge carries the same numbered value is
            // that value for analysis purposes. DCE may deliberately keep the parameter named
            // to prevent expression duplication in the printer; range proofs still need to see
            // through it (notably a `SliceView` handed to a bounds-check block).
            if block.0 != 0 {
                if let Some(incoming) = incoming {
                    for (position, param) in func.blocks[block].params.iter().enumerate() {
                        let mut representative: Option<ValueId> = None;
                        let mut equal = true;
                        for args in &incoming[block] {
                            let Some(arg) = args.get(position).copied() else {
                                equal = false;
                                break;
                            };
                            if arg == *param {
                                continue;
                            }
                            let arg = self.canon(arg);
                            match representative {
                                None => representative = Some(arg),
                                Some(known) if known == arg => {}
                                Some(_) => {
                                    equal = false;
                                    break;
                                }
                            }
                        }
                        if equal {
                            if let Some(representative) = representative {
                                self.canon[*param] = representative;
                            }
                        }
                    }
                }
            }

            for op in func.blocks[block].all_ops() {
                self.update_vec_tracker_for_op(ctx, tracker, op);

                let Some(result) = op.result else {
                    continue;
                };
                let ty = func.values[result].ty;
                let key = match &op.kind {
                    OpKind::Copy(v) | OpKind::Move(v) => {
                        let cv = self.canon(*v);
                        self.canon[result] = cv;
                        tracker.propagate_val(*v, cv, result);
                        if tracker.nonempty_slices.contains(v) {
                            tracker.nonempty_slices.insert(result);
                        }
                        continue;
                    }
                    // Same-width unsigned `IntToInt` casts (e.g. `u32 as usize` / `usize as u32`
                    // on 32-bit targets) are value-preserving identities!
                    OpKind::Cast {
                        kind: CastKind::IntToInt,
                        v,
                        from,
                        to,
                    } if matches!(
                        (table.int_info(*from), table.int_info(*to)),
                        (Some((false, fb)), Some((false, tb))) if fb == tb
                    ) =>
                    {
                        self.canon[result] = self.canon(*v);
                        continue;
                    }
                    // A whole-slice reborrow (`&*s`) is the slice it reborrows; a borrow of an
                    // unmutated SSA `Vec` value (`&v` / `&mut v`) propagates its exact length!
                    OpKind::BorrowView {
                        root: Root::Value(v),
                        path,
                        ..
                    } => {
                        let cv = self.canon(*v);
                        if matches!(path.as_slice(), [Proj::Deref]) && is_slice_pointer(table, ty) {
                            self.canon[result] = cv;
                            tracker.propagate_val(*v, cv, result);
                            if tracker.nonempty_slices.contains(v) {
                                tracker.nonempty_slices.insert(result);
                            }
                            continue;
                        }
                        if matches!(path.as_slice(), [] | [Proj::Deref])
                            && tracker
                                .val_vec_root
                                .get(v)
                                .is_some_and(|rk| !tracker.root_len_mutated.contains(rk))
                        {
                            tracker.propagate_val(*v, cv, result);
                        }
                        continue;
                    }
                    OpKind::CellLoad(c)
                        if is_global_vec_ty(table, func.cells[*c].ty)
                            && !tracker.cell_len_mutated.contains(c) =>
                    {
                        tracker.load_from_cell(*c, result);
                        continue;
                    }
                    OpKind::Field { base, field, .. }
                        if interns.is_some_and(|i| {
                            let bty = func.values[*base].ty;
                            is_direct_global_vec_ty(table, bty)
                                && is_vec_len_field(table, i, bty, *field)
                        }) =>
                    {
                        if let Some(&rk) = tracker.val_vec_root.get(base) {
                            if tracker.is_root_nonempty_at(&self.doms, rk, block) {
                                self.nonempty_vec_lens.insert(result);
                            }
                        }
                        if let Some(len_v) = tracker.resolve_vec_len_val(&self.canon, *base, result)
                        {
                            self.canon[result] = len_v;
                        }
                        continue;
                    }
                    OpKind::Deref(ptr) => {
                        // Deref of `&v.len` on a Vec!
                        if let Some(i) = interns {
                            if let Some(OpKind::BorrowView { root, path, .. }) =
                                self.def_kind(func, self.canon(*ptr))
                            {
                                let vec_rk = match (root, path.as_slice()) {
                                    (Root::Cell(c), [Proj::Field { field, .. }])
                                        if is_direct_global_vec_ty(table, func.cells[*c].ty)
                                            && is_vec_len_field(
                                                table,
                                                i,
                                                func.cells[*c].ty,
                                                *field,
                                            ) =>
                                    {
                                        Some(VecRootKey::Cell(*c))
                                    }
                                    (Root::Value(v), [Proj::Deref, Proj::Field { field, .. }])
                                        if table.pointee(func.values[*v].ty).is_some_and(
                                            |pt| {
                                                is_direct_global_vec_ty(table, pt)
                                                    && is_vec_len_field(table, i, pt, *field)
                                            },
                                        ) =>
                                    {
                                        tracker.val_vec_root.get(v).copied()
                                    }
                                    _ => None,
                                };
                                if let Some(rk) = vec_rk {
                                    if tracker.is_root_nonempty_at(&self.doms, rk, block) {
                                        self.nonempty_vec_lens.insert(result);
                                    }
                                    if let Some(len_v) =
                                        tracker.unify_root_len(&self.canon, rk, result)
                                    {
                                        self.canon[result] = len_v;
                                        continue;
                                    }
                                }
                            }
                        }
                        continue;
                    }
                    OpKind::Call { .. } => {
                        if let Some(key) =
                            self.number_pure_js_string_call(ctx, result, ty, &op.kind)
                        {
                            key
                        } else {
                            self.number_vec_call(ctx, tracker, block, result, &op.kind);
                            continue;
                        }
                    }
                    OpKind::Unary {
                        op: UnaryOp::PtrMetadata,
                        v,
                        ty: operand_ty,
                    } => {
                        if tracker.nonempty_slices.contains(v) {
                            self.nonempty_vec_lens.insert(result);
                        }
                        let Some(base) =
                            self.number_ptr_metadata(ctx, tracker, rdefs.as_deref(), result, *v)
                        else {
                            continue;
                        };
                        SimpleGvnKey::Unary(
                            simple_unop_tag(UnaryOp::PtrMetadata),
                            base.0,
                            *operand_ty,
                        )
                    }
                    OpKind::Const(ConstTree::Scalar { bits, width }) => {
                        SimpleGvnKey::Scalar(*bits, width.bytes(), ty)
                    }
                    OpKind::Binary {
                        op: binary,
                        l,
                        r,
                        ty: operand_ty,
                    } if *binary != BinaryOp::Offset => SimpleGvnKey::Binary(
                        simple_binop_tag(*binary),
                        self.canon(*l).0,
                        self.canon(*r).0,
                        *operand_ty,
                    ),
                    OpKind::Unary {
                        op: unary,
                        v,
                        ty: operand_ty,
                    } => {
                        SimpleGvnKey::Unary(simple_unop_tag(*unary), self.canon(*v).0, *operand_ty)
                    }
                    OpKind::Cast {
                        kind:
                            kind @ (CastKind::IntToInt
                            | CastKind::FloatToFloat
                            | CastKind::IntToFloat
                            | CastKind::Subtype),
                        v,
                        from,
                        to,
                    } => SimpleGvnKey::Cast(simple_cast_tag(*kind), self.canon(*v).0, *from, *to),
                    _ => continue,
                };
                let entry = classes.entry(key).or_insert(result);
                self.canon[result] = *entry;
            }
        }
    }

    fn update_vec_tracker_for_op(
        &self,
        ctx: RangeInputs<'_>,
        tracker: &mut VecLenTracker,
        op: &mires_jir_ssa::repr::Op,
    ) {
        let func = ctx.func;
        let table = ctx.table;
        let interns = ctx.interns;
        match &op.kind {
            OpKind::CellStore { cell, v } if is_global_vec_ty(table, func.cells[*cell].ty) => {
                let cv = self.canon(*v);
                tracker.store_to_cell(*cell, *v, cv);
                tracker
                    .block_nonempty_roots
                    .remove(&VecRootKey::Cell(*cell));
            }
            OpKind::Call { semantic, args, .. } if is_vec_push_call(semantic) => {
                tracker.block_root_len.clear();
                if let Some(&rk) = args.first().and_then(|a| tracker.val_vec_root.get(a)) {
                    tracker.block_nonempty_roots.insert(rk);
                }
            }
            OpKind::Call { semantic, args, .. }
                if !is_vec_len_preserving_call(semantic)
                    && !interns.is_some_and(|i| {
                        classify_pure_js_string_op(func, table, i, semantic, args, op.result)
                            .is_some()
                    }) =>
            {
                tracker.block_root_len.clear();
                tracker.block_nonempty_roots.clear();
            }
            OpKind::Intrinsic { .. } => {
                tracker.block_root_len.clear();
                tracker.block_nonempty_roots.clear();
            }
            OpKind::SetField { .. } | OpKind::StoreThrough { .. }
                if matches!(
                    &op.kind,
                    OpKind::SetField { base, .. }
                        if is_global_vec_ty(table, func.values[*base].ty)
                ) || matches!(
                    &op.kind,
                    OpKind::StoreThrough { ptr, .. }
                        if table
                            .pointee(func.values[*ptr].ty)
                            .is_some_and(|pt| is_global_vec_ty(table, pt))
                ) =>
            {
                tracker.block_root_len.clear();
                tracker.block_nonempty_roots.clear();
            }
            _ => {}
        }
    }

    fn number_pure_js_string_call(
        &self,
        ctx: RangeInputs<'_>,
        result: ValueId,
        ty: TypeId,
        kind: &OpKind,
    ) -> Option<SimpleGvnKey> {
        let OpKind::Call { semantic, args, .. } = kind else {
            return None;
        };
        let interns = ctx.interns?;
        let pure_op =
            classify_pure_js_string_op(ctx.func, ctx.table, interns, semantic, args, Some(result))?;
        Some(match pure_op {
            PureJsStringOp::Len => SimpleGvnKey::JsStringLen(self.canon(args[0]).0, ty),
            PureJsStringOp::CharCodeAt => {
                SimpleGvnKey::JsStringCharCodeAt(self.canon(args[0]).0, self.canon(args[1]).0, ty)
            }
        })
    }

    fn number_vec_call(
        &mut self,
        ctx: RangeInputs<'_>,
        tracker: &mut VecLenTracker,
        block: RBlockId,
        result: ValueId,
        kind: &OpKind,
    ) {
        let OpKind::Call {
            callee,
            semantic,
            args,
            ..
        } = kind
        else {
            return;
        };
        let func = ctx.func;
        let table = ctx.table;
        let interns = ctx.interns;
        let result_mutated = tracker.is_mutated_vec_root(result, result);
        match semantic {
            CallSemantic::Standard(StandardOperation::NativeVecFromElemZeroed)
                if !args.is_empty() && !result_mutated =>
            {
                tracker
                    .vec_len
                    .insert(result, LenOrigin::Dynamic(self.canon(args[0])));
            }
            CallSemantic::Standard(StandardOperation::VecFromElem)
                if args.len() >= 2 && !result_mutated =>
            {
                tracker
                    .vec_len
                    .insert(result, LenOrigin::Dynamic(self.canon(args[1])));
            }
            CallSemantic::Standard(
                StandardOperation::VecNew
                | StandardOperation::NativeVecNew
                | StandardOperation::VecWithCapacity
                | StandardOperation::NativeVecWithCapacity,
            ) if !result_mutated => {
                tracker.vec_len.insert(result, LenOrigin::Const(0));
            }
            CallSemantic::Standard(StandardOperation::NativeVecFromArray)
                if !args.is_empty() && !result_mutated =>
            {
                if let Some(TypeKind::Array { length, .. }) =
                    peeled_desc(table, func.values[args[0]].ty).map(|d| &d.kind)
                {
                    tracker
                        .vec_len
                        .insert(result, LenOrigin::Const(u128::from(*length)));
                }
            }
            CallSemantic::Standard(StandardOperation::VecClone)
                if !args.is_empty() && !result_mutated =>
            {
                let a0 = args[0];
                let ca0 = self.canon(a0);
                if !tracker.is_mutated_vec_root(a0, ca0) {
                    if let Some(origin) = tracker.len_origin(a0, ca0) {
                        tracker.vec_len.insert(result, origin);
                    } else if let Some(&VecRootKey::Cell(c)) = tracker.val_vec_root.get(&a0) {
                        if !tracker.cell_len_mutated.contains(&c) {
                            tracker.load_from_cell(c, result);
                        }
                    }
                } else if let Some(&rk) = tracker.val_vec_root.get(&a0) {
                    if let Some(&rl) = tracker.block_root_len.get(&rk) {
                        tracker.vec_len.insert(result, LenOrigin::Dynamic(rl));
                    }
                }
            }
            CallSemantic::Standard(StandardOperation::SliceToVec)
                if !args.is_empty() && !result_mutated =>
            {
                if let Ok(sl) = self.peel_slice_source(func, table, interns, args[0], None) {
                    tracker.vec_len.insert(result, LenOrigin::Dynamic(sl));
                }
            }
            CallSemantic::Standard(StandardOperation::VecLen) if !args.is_empty() => {
                if let Some(&rk) = tracker.val_vec_root.get(&args[0]) {
                    if tracker.is_root_nonempty_at(&self.doms, rk, block) {
                        self.nonempty_vec_lens.insert(result);
                    }
                }
                if let Some(len_v) = tracker.resolve_vec_len_val(&self.canon, args[0], result) {
                    self.canon[result] = len_v;
                }
            }
            CallSemantic::Standard(
                StandardOperation::VecAsSlice
                | StandardOperation::NativeVecAsSlice
                | StandardOperation::VecAsMutSlice
                | StandardOperation::NativeVecAsMutSlice,
            ) if !args.is_empty() => {
                let a0 = args[0];
                let ca0 = self.canon(a0);
                if !tracker.is_mutated_vec_root(a0, ca0) {
                    tracker.propagate_val(a0, ca0, result);
                }
                if let Some(&rk) = tracker.val_vec_root.get(&a0) {
                    tracker.val_vec_root.insert(result, rk);
                    if tracker.is_root_nonempty_at(&self.doms, rk, block) {
                        tracker.nonempty_slices.insert(result);
                    }
                    if let VecRootKey::Cell(c) = rk {
                        if !tracker.cell_len_mutated.contains(&c) {
                            tracker.load_from_cell(c, result);
                        }
                    }
                    // Snapshot the slice's immutable fat-pointer length from the same-block (no
                    // intervening resize) `Vec.len` read if present!
                    if let std::collections::btree_map::Entry::Vacant(e) =
                        tracker.vec_len.entry(result)
                    {
                        if let Some(&bl) = tracker.block_root_len.get(&rk) {
                            e.insert(LenOrigin::Dynamic(self.canon(bl)));
                        } else if !tracker.root_len_mutated.contains(&rk) {
                            if let Some(&ul) = tracker.unmutated_root_len.get(&rk) {
                                e.insert(LenOrigin::Dynamic(self.canon(ul)));
                            }
                        }
                    }
                }
            }
            CallSemantic::Ordinary if !result_mutated => {
                if let RCallee::Direct { item, .. } = callee {
                    if let Some(ret_len) =
                        ctx.arena_facts.and_then(|af| af.return_vec_len.get(item))
                    {
                        tracker.apply_return_vec_len(self, func, result, args, ret_len);
                    }
                }
            }
            _ => {}
        }
    }

    /// Numbers a `PtrMetadata` op. Returns `None` when resolved directly to an existing canonical
    /// length value, or `Some(base)` when the caller should value-number `PtrMetadata(base)`.
    fn number_ptr_metadata(
        &mut self,
        ctx: RangeInputs<'_>,
        tracker: &mut VecLenTracker,
        rdefs: Option<&[Option<(RBlockId, usize)>]>,
        result: ValueId,
        v: ValueId,
    ) -> Option<ValueId> {
        let meta_bits = self.widths[result];
        let cv = self.canon(v);
        match tracker.len_origin(v, cv) {
            Some(LenOrigin::Dynamic(dl)) => {
                if meta_bits.is_none_or(|b| self.widths[dl] == Some(b)) {
                    self.canon[result] = self.canon(dl);
                    return None;
                }
            }
            Some(origin @ (LenOrigin::Const(_) | LenOrigin::OneShl { .. })) => {
                tracker.vec_len.insert(result, origin);
            }
            None => {}
        }
        // Check counted `0..N` unconditional push loop length on a Vec cell!
        if let Some(&rk) = tracker
            .val_vec_root
            .get(&v)
            .or_else(|| tracker.val_vec_root.get(&cv))
        {
            if let VecRootKey::Cell(c) = rk {
                if let Some(rdefs) = rdefs.filter(|_| tracker.cell_len_mutated.contains(&c)) {
                    if let Some(loop_n) = find_counted_push_loop_len(
                        ctx.func,
                        ctx.table,
                        &self.doms,
                        rdefs,
                        self.canon.as_slice(),
                        c,
                        &tracker.cell_borrows,
                    ) {
                        let ln = self.canon(loop_n);
                        if meta_bits.is_none_or(|b| self.widths[ln] == Some(b)) {
                            self.canon[result] = ln;
                            return None;
                        }
                    }
                }
            }
            if let Some(len_v) = tracker.unify_root_len(&self.canon, rk, result) {
                if meta_bits.is_none_or(|b| self.widths[len_v] == Some(b)) {
                    self.canon[result] = len_v;
                    return None;
                }
            }
        }
        // Peel `SliceView`, sysroot `slice_from_parts` (`RawParts`), sysroot `byte_slice_ref`,
        // whole-slice reborrows, and lossless slice pointer casts so `PtrMetadata` recovers the
        // exact underlying length or root.
        let mut base = match self.peel_slice_source(ctx.func, ctx.table, ctx.interns, v, meta_bits)
        {
            Ok(len) => {
                self.canon[result] = len;
                return None;
            }
            Err(root) => root,
        };
        if let Some(&eq_base) = tracker.param_eq_slice_len.get(&base) {
            base = self.canon(eq_base);
        }
        Some(base)
    }

    /// Lockstep `(len_param, slice_param)` block-parameter unification (e.g. `fflate::inflt`
    /// carrying `(buf_len, out_sl)` across loop iterations where every incoming edge either
    /// preserves the pair unchanged or assigns `buf_len = buf.len(); out_sl = &mut buf;`):
    /// if every incoming edge to block `b` passes a slice whose known length equals the paired
    /// integer argument (or passes `(p_len, p_slice)` itself), then `PtrMetadata(p_slice)` unifies
    /// with `canon(p_len)`.
    fn unify_lockstep_slice_params(
        &mut self,
        func: &Func,
        table: &TypeTable,
        incoming: &IndexVec<RBlockId, Vec<&[ValueId]>>,
        tracker: &mut VecLenTracker,
    ) {
        let mut changed_lockstep = true;
        for _ in 0..3 {
            if !changed_lockstep {
                break;
            }
            changed_lockstep = false;
            for &block in &self.doms.rpo {
                if block.0 == 0 {
                    continue;
                }
                let params = &func.blocks[block].params;
                let edges = &incoming[block];
                if params.len() < 2 || edges.is_empty() {
                    continue;
                }
                for (sj, &p_slice) in params.iter().enumerate() {
                    if !is_slice_pointer(table, func.values[p_slice].ty)
                        || matches!(tracker.vec_len.get(&p_slice), Some(LenOrigin::Dynamic(_)))
                    {
                        continue;
                    }
                    let ps_c = self.canon(p_slice);
                    for (li, &p_len) in params.iter().enumerate() {
                        if li == sj || self.widths[p_len].is_none() {
                            continue;
                        }
                        let pl_c = self.canon(p_len);
                        let mut any_seed = false;
                        let mut all_ok = true;
                        for args in edges {
                            let (Some(&s_arg), Some(&l_arg)) = (args.get(sj), args.get(li)) else {
                                all_ok = false;
                                break;
                            };
                            let sa_c = self.canon(s_arg);
                            let la_c = self.canon(l_arg);
                            if sa_c == ps_c && la_c == pl_c {
                                continue;
                            }
                            let known_s_len = tracker.dyn_len(s_arg, sa_c).map(|v| self.canon(v));
                            if known_s_len == Some(la_c) {
                                any_seed = true;
                            } else {
                                all_ok = false;
                                break;
                            }
                        }
                        if all_ok && any_seed {
                            tracker.vec_len.insert(p_slice, LenOrigin::Dynamic(pl_c));
                            tracker.vec_len.insert(ps_c, LenOrigin::Dynamic(pl_c));
                            changed_lockstep = true;
                            break;
                        }
                    }
                }
            }
            if changed_lockstep {
                // Propagate newly discovered lockstep slice lengths to copies, reborrows, and
                // `PtrMetadata` ops in RPO.
                for rpo_idx in 0..self.doms.rpo.len() {
                    let block = self.doms.rpo[rpo_idx];
                    for op in func.blocks[block].all_ops() {
                        let Some(res) = op.result else { continue };
                        match &op.kind {
                            OpKind::Copy(v) | OpKind::Move(v) => {
                                let cv = self.canon(*v);
                                if let Some(dl) = tracker.dyn_len(*v, cv) {
                                    tracker.vec_len.insert(res, LenOrigin::Dynamic(dl));
                                }
                            }
                            OpKind::BorrowView {
                                root: Root::Value(v),
                                path,
                                ..
                            } if matches!(path.as_slice(), [Proj::Deref])
                                && is_slice_pointer(table, func.values[res].ty) =>
                            {
                                let cv = self.canon(*v);
                                if let Some(dl) = tracker.dyn_len(*v, cv) {
                                    tracker.vec_len.insert(res, LenOrigin::Dynamic(dl));
                                }
                            }
                            OpKind::Unary {
                                op: UnaryOp::PtrMetadata,
                                v,
                                ..
                            } => {
                                let cv = self.canon(*v);
                                if let Some(dl) = tracker.dyn_len(*v, cv) {
                                    let meta_bits = self.widths[res];
                                    if meta_bits.is_none_or(|b| self.widths[dl] == Some(b)) {
                                        self.canon[res] = self.canon(dl);
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
    }
}
