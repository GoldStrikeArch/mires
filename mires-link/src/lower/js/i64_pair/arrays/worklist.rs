//! Per-root worklist analysis for non-escaping `[u64; N]` / `[i64; N]` pair arrays and
//! element-pointer origin resolution.

use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::repr::{CellId, Op, OpKind, Proj, RBlockId, Root, ValueId};
use mires_object::jir::semantic::{BinaryOp, CastKind, DropGlue, UnaryOp};
use mires_object::jir::types::{IntRepr, TypeId, TypeKind};

use crate::lower::plan::Plan;

use super::super::super::value;
use super::flat_slice::{flat_is_multi_field_wrapper_ty, flat_ptr_pointee_peeled};
use super::{
    classify_array_elem_path, const_usize_index, const_usize_val, pair_array_elem_signedness,
    pair_array_ty_info, trailing_transparent_i64_fields, DirectTransferSink, DynElemPtrInit,
    ElemPtrOrigin, PairArrayAnalyzeCx, PairArrayCandidate, PairArrayElemIndex, PairArrayRoot,
    RawArrayStep,
};

struct PairArrayWorklist {
    len: usize,
    elem_ty: TypeId,
    whole_vals: BTreeSet<ValueId>,
    whole_ptrs: BTreeSet<ValueId>,
    dead_wrappers: BTreeSet<ValueId>,
    live_wrappers: BTreeMap<ValueId, BTreeSet<u32>>,
    live_wrapper_refs: BTreeMap<ValueId, BTreeSet<u32>>,
    live_wrapper_cells: BTreeMap<CellId, BTreeSet<u32>>,
    ptr_field_refs: BTreeSet<ValueId>,
    pending_guard_field_writes: Vec<(ValueId, u32, ValueId)>,
    pending_ptr_field_stores: Vec<(ValueId, ValueId)>,
    pending_guard_ref_stores: Vec<(ValueId, ValueId)>,
    pending_guard_cell_stores: Vec<(CellId, ValueId)>,
    elem_ptrs: BTreeMap<ValueId, ElemPtrOrigin>,
    const_slots: BTreeSet<usize>,
    has_dynamic_index: bool,
    has_elem_access: bool,
    skip_alloc_init: bool,
    store_sources: Vec<(RBlockId, usize, ValueId)>,
    whole_reads: Vec<(RBlockId, usize, ValueId)>,
    direct_sinks: Vec<(RBlockId, usize, DirectTransferSink)>,
    write_sites: Vec<(RBlockId, usize)>,
    q_vals: Vec<ValueId>,
    q_whole_ptrs: Vec<ValueId>,
    q_elem_ptrs: Vec<ValueId>,
    q_live_wrappers: Vec<ValueId>,
    q_live_wrapper_refs: Vec<ValueId>,
    q_live_wrapper_cells: Vec<CellId>,
    q_ptr_field_refs: Vec<ValueId>,
}

impl PairArrayWorklist {
    fn new(len: usize, elem_ty: TypeId) -> Self {
        Self {
            len,
            elem_ty,
            whole_vals: BTreeSet::new(),
            whole_ptrs: BTreeSet::new(),
            dead_wrappers: BTreeSet::new(),
            live_wrappers: BTreeMap::new(),
            live_wrapper_refs: BTreeMap::new(),
            live_wrapper_cells: BTreeMap::new(),
            ptr_field_refs: BTreeSet::new(),
            pending_guard_field_writes: Vec::new(),
            pending_ptr_field_stores: Vec::new(),
            pending_guard_ref_stores: Vec::new(),
            pending_guard_cell_stores: Vec::new(),
            elem_ptrs: BTreeMap::new(),
            const_slots: BTreeSet::new(),
            has_dynamic_index: false,
            has_elem_access: false,
            skip_alloc_init: false,
            store_sources: Vec::new(),
            whole_reads: Vec::new(),
            direct_sinks: Vec::new(),
            write_sites: Vec::new(),
            q_vals: Vec::new(),
            q_whole_ptrs: Vec::new(),
            q_elem_ptrs: Vec::new(),
            q_live_wrappers: Vec::new(),
            q_live_wrapper_refs: Vec::new(),
            q_live_wrapper_cells: Vec::new(),
            q_ptr_field_refs: Vec::new(),
        }
    }

    fn record_live_wrapper(&mut self, v: ValueId, fields: BTreeSet<u32>) {
        let entry = self.live_wrappers.entry(v).or_default();
        let before = entry.len();
        entry.extend(fields);
        if before == 0 || entry.len() > before {
            self.q_live_wrappers.push(v);
        }
    }

    fn record_live_wrapper_ref(&mut self, v: ValueId, fields: BTreeSet<u32>) {
        let entry = self.live_wrapper_refs.entry(v).or_default();
        let before = entry.len();
        entry.extend(fields);
        if before == 0 || entry.len() > before {
            self.q_live_wrapper_refs.push(v);
        }
    }

    fn record_live_wrapper_cell(&mut self, c: CellId, fields: BTreeSet<u32>) {
        let entry = self.live_wrapper_cells.entry(c).or_default();
        let before = entry.len();
        entry.extend(fields);
        if before == 0 || entry.len() > before {
            self.q_live_wrapper_cells.push(c);
        }
    }

    fn record_ptr_field_ref(&mut self, cx: &PairArrayAnalyzeCx<'_>, v: ValueId) -> Option<()> {
        if cx.uses.term_used[v.0 as usize] {
            return None;
        }
        if self.ptr_field_refs.insert(v) {
            self.q_ptr_field_refs.push(v);
        }
        Some(())
    }

    fn record_borrow(
        &mut self,
        cx: &PairArrayAnalyzeCx<'_>,
        res: ValueId,
        path: &[Proj],
    ) -> Option<()> {
        if cx.uses.term_used[res.0 as usize] {
            return None;
        }
        if path.is_empty() {
            if self.whole_ptrs.insert(res) {
                self.q_whole_ptrs.push(res);
            }
            return Some(());
        }
        let step =
            classify_array_elem_path(cx.func, cx.table, cx.defs, self.elem_ty, self.len, path)?;
        let origin = match step {
            RawArrayStep::Const(k) => {
                self.const_slots.insert(k);
                ElemPtrOrigin::Const(k)
            }
            RawArrayStep::Dynamic(idx_v) => {
                self.has_dynamic_index = true;
                ElemPtrOrigin::DynamicDirect(idx_v)
            }
        };
        if self.elem_ptrs.insert(res, origin).is_none() {
            self.q_elem_ptrs.push(res);
        }
        Some(())
    }

    fn seed(&mut self, cx: &PairArrayAnalyzeCx<'_>, root: PairArrayRoot) -> Option<()> {
        match root {
            PairArrayRoot::Value(v) => {
                self.whole_vals.insert(v);
                self.q_vals.push(v);
            }
            PairArrayRoot::FlatRef(_) => return None,
            PairArrayRoot::Cell(cell) => {
                let ops = &cx.uses.cell_ops[cell.0 as usize];
                let mut saw_alloc = false;
                let mut all_allocs_have_store = true;
                for (pos, &(bi, oi)) in ops.iter().enumerate() {
                    let op = cx.func.blocks[bi].op(oi)?;
                    match &op.kind {
                        OpKind::CellAlloc(c) if *c == cell => {
                            saw_alloc = true;
                            let next_is_same_block_store =
                                ops.get(pos + 1).is_some_and(|&(nbi, noi)| {
                                    nbi == bi
                                        && matches!(
                                            cx.func.blocks[nbi].op(noi).map(|o| &o.kind),
                                            Some(OpKind::CellStore { cell: sc, .. }) if *sc == cell
                                        )
                                });
                            if !next_is_same_block_store {
                                all_allocs_have_store = false;
                            }
                        }
                        OpKind::CellStore { cell: c, v } if *c == cell => {
                            self.store_sources.push((bi, oi, *v));
                            self.write_sites.push((bi, oi));
                        }
                        OpKind::CellLoad(c) if *c == cell => {
                            let res = op.result?;
                            let (_, res_len, _) =
                                pair_array_ty_info(cx.table, cx.func.values[res].ty)?;
                            if res_len != self.len {
                                return None;
                            }
                            self.whole_reads.push((bi, oi, res));
                        }
                        OpKind::Drop {
                            root: Root::Cell(c),
                            glue: DropGlue::None,
                            ..
                        } if *c == cell => {}
                        OpKind::BorrowView {
                            root: Root::Cell(c),
                            path,
                            ..
                        }
                        | OpKind::RawView {
                            root: Root::Cell(c),
                            path,
                            ..
                        } if *c == cell => {
                            self.record_borrow(cx, op.result?, path)?;
                        }
                        _ => return None,
                    }
                }
                self.skip_alloc_init = saw_alloc && all_allocs_have_store;
            }
        }
        Some(())
    }

    fn drain_vals(&mut self, cx: &PairArrayAnalyzeCx<'_>) -> Option<()> {
        while let Some(w) = self.q_vals.pop() {
            if cx.uses.term_used[w.0 as usize] {
                return None;
            }
            for &(bi, oi) in &cx.uses.val_uses[w.0 as usize] {
                let op = cx.func.blocks[bi].op(oi)?;
                match &op.kind {
                    OpKind::Move(src) if *src == w => {
                        let res = op.result?;
                        if self.whole_vals.insert(res) {
                            self.q_vals.push(res);
                        }
                    }
                    OpKind::Copy(src) if *src == w => {
                        let res = op.result?;
                        let (_, res_len, _) = pair_array_ty_info(cx.table, cx.func.values[res].ty)?;
                        if res_len != self.len {
                            return None;
                        }
                        self.whole_reads.push((bi, oi, res));
                    }
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: src,
                        to,
                        ..
                    } if *src == w => {
                        let res = op.result?;
                        let (_, to_len, _) = pair_array_ty_info(cx.table, *to)?;
                        if to_len != self.len {
                            return None;
                        }
                        self.whole_reads.push((bi, oi, res));
                    }
                    OpKind::Intrinsic { name, args, .. }
                        if args.as_slice() == [w]
                            && matches!(
                                cx.interns.str(*name),
                                Some("transmute" | "transmute_unchecked")
                            ) =>
                    {
                        let res = op.result?;
                        let (_, res_len, _) = pair_array_ty_info(cx.table, cx.func.values[res].ty)?;
                        if res_len != self.len {
                            return None;
                        }
                        self.whole_reads.push((bi, oi, res));
                    }
                    OpKind::CellStore { cell, v } if *v == w => {
                        self.direct_sinks
                            .push((bi, oi, DirectTransferSink::Cell(*cell)));
                    }
                    OpKind::StoreThrough { ptr, v } if *v == w && *ptr != w => {
                        self.direct_sinks
                            .push((bi, oi, DirectTransferSink::WholePtr(*ptr)));
                    }
                    OpKind::Drop {
                        root: Root::Value(r),
                        path,
                        glue: DropGlue::None,
                    } if *r == w && path.is_empty() => {}
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(r),
                        path,
                        ..
                    } if *r == w => {
                        self.record_borrow(cx, op.result?, path)?;
                    }
                    _ => return None,
                }
            }
        }
        Some(())
    }

    fn record_whole_ptr_slice_view(
        &mut self,
        cx: &PairArrayAnalyzeCx<'_>,
        len: ValueId,
        res: ValueId,
    ) -> Option<()> {
        if const_usize_val(cx.func, cx.defs, len) != Some(self.len)
            || cx.uses.term_used[res.0 as usize]
        {
            return None;
        }
        let Some(TypeKind::Slice(elem)) =
            value::pointee_of(cx.table, cx.table.peeled(cx.func.values[res].ty))
                .and_then(|pt| value::kind(cx.table, cx.table.peeled(pt)))
        else {
            return None;
        };
        pair_array_elem_signedness(cx.table, *elem)?;
        if self.whole_ptrs.insert(res) {
            self.q_whole_ptrs.push(res);
        }
        Some(())
    }

    fn step_whole_ptr_slice_get_unchecked(
        &mut self,
        cx: &PairArrayAnalyzeCx<'_>,
        p: ValueId,
        idx_v: ValueId,
        res: ValueId,
    ) -> Option<()> {
        if cx.uses.term_used[res.0 as usize]
            || cx.table.int_repr(cx.func.values[idx_v].ty) != IntRepr::Number
        {
            return None;
        }
        let Some(TypeKind::Slice(slice_elem)) =
            value::pointee_of(cx.table, cx.table.peeled(cx.func.values[p].ty))
                .and_then(|pt| value::kind(cx.table, cx.table.peeled(pt)))
        else {
            return None;
        };
        pair_array_elem_signedness(cx.table, *slice_elem)?;
        let res_pointee = value::pointee_of(cx.table, cx.table.peeled(cx.func.values[res].ty))?;
        pair_array_elem_signedness(cx.table, res_pointee)?;
        let origin = if let Some(k) = const_usize_index(cx.func, cx.defs, idx_v, self.len) {
            self.const_slots.insert(k);
            ElemPtrOrigin::Const(k)
        } else {
            self.has_dynamic_index = true;
            ElemPtrOrigin::DynamicDirect(idx_v)
        };
        if self.elem_ptrs.insert(res, origin).is_none() {
            self.q_elem_ptrs.push(res);
        }
        Some(())
    }

    fn step_whole_ptr_cast(
        &mut self,
        cx: &PairArrayAnalyzeCx<'_>,
        kind: CastKind,
        to: TypeId,
        res: ValueId,
    ) -> Option<()> {
        let raw_to_pointee = value::pointee_of(cx.table, cx.table.peeled(to))?;
        let to_pointee = cx.table.peeled(raw_to_pointee);
        let preserves_whole = match pair_array_ty_info(cx.table, to_pointee) {
            Some((_, to_len, _)) => to_len == self.len,
            None => matches!(
                cx.table.get(to_pointee).map(|d| &d.kind),
                Some(TypeKind::Slice(elem))
                    if pair_array_elem_signedness(cx.table, *elem).is_some()
            ),
        };
        if cx.uses.term_used[res.0 as usize] {
            return None;
        }
        if preserves_whole {
            if self.whole_ptrs.insert(res) {
                self.q_whole_ptrs.push(res);
            }
            Some(())
        } else if matches!(kind, CastKind::PtrToPtr | CastKind::PointerCoercion)
            && pair_array_elem_signedness(cx.table, raw_to_pointee).is_some()
        {
            if self
                .elem_ptrs
                .insert(res, ElemPtrOrigin::Const(0))
                .is_none()
            {
                self.q_elem_ptrs.push(res);
            }
            Some(())
        } else {
            None
        }
    }

    fn step_whole_ptr_use(
        &mut self,
        cx: &PairArrayAnalyzeCx<'_>,
        p: ValueId,
        (bi, oi): (RBlockId, usize),
        op: &Op,
    ) -> Option<()> {
        match &op.kind {
            OpKind::Copy(src) | OpKind::Move(src) if *src == p => {
                let res = op.result?;
                if cx.uses.term_used[res.0 as usize] {
                    return None;
                }
                if self.whole_ptrs.insert(res) {
                    self.q_whole_ptrs.push(res);
                }
                Some(())
            }
            OpKind::Drop {
                root: Root::Value(r),
                path,
                glue: DropGlue::None,
            } if *r == p && path.is_empty() => Some(()),
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v,
                ..
            } if *v == p => self.check_whole_ptr_metadata(cx, p, op.result?),
            OpKind::Intrinsic { name, args, .. }
                if args.as_slice() == [p] && cx.interns.str(*name) == Some("ptr_metadata") =>
            {
                self.check_whole_ptr_metadata(cx, p, op.result?)
            }
            OpKind::Intrinsic { name, args, .. }
                if args.len() == 2
                    && args[0] == p
                    && args[1] != p
                    && cx.interns.str(*name) == Some("slice_get_unchecked") =>
            {
                self.step_whole_ptr_slice_get_unchecked(cx, p, args[1], op.result?)
            }
            OpKind::Aggregate {
                ty,
                variant,
                active_field,
                fields,
            } if fields.contains(&p) => {
                let res = op.result?;
                if let Some(dead) = collect_dead_wrapper_chain(cx, res) {
                    self.dead_wrappers.extend(dead);
                    Some(())
                } else if *variant == 0
                    && active_field.is_none()
                    && flat_is_multi_field_wrapper_ty(cx.table, *ty)
                {
                    if cx.uses.term_used[res.0 as usize] {
                        return None;
                    }
                    let ptr_fields: BTreeSet<u32> = fields
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &f)| (f == p).then_some(i as u32))
                        .collect();
                    self.record_live_wrapper(res, ptr_fields);
                    Some(())
                } else {
                    None
                }
            }
            OpKind::SetField {
                base,
                variant: None,
                field,
                v,
            } if *v == p && *base != p => {
                self.pending_guard_field_writes.push((*base, *field, p));
                Some(())
            }
            OpKind::SliceView { ptr, len } if *ptr == p && *len != p => {
                self.record_whole_ptr_slice_view(cx, *len, op.result?)
            }
            OpKind::Deref(ptr) if *ptr == p => self.record_whole_read(cx, (bi, oi), op.result?),
            OpKind::Intrinsic { name, args, .. }
                if args.as_slice() == [p] && cx.interns.str(*name) == Some("read_via_copy") =>
            {
                self.record_whole_read(cx, (bi, oi), op.result?)
            }
            OpKind::StoreThrough { ptr, v } if *v == p && *ptr != p => {
                self.pending_ptr_field_stores.push((*ptr, p));
                Some(())
            }
            OpKind::StoreThrough { ptr, v } if *ptr == p && *v != p => {
                let pointee = value::pointee_of(cx.table, cx.table.peeled(cx.func.values[p].ty))?;
                let (_, p_len, _) = pair_array_ty_info(cx.table, cx.table.peeled(pointee))?;
                if p_len != self.len {
                    return None;
                }
                self.store_sources.push((bi, oi, *v));
                self.write_sites.push((bi, oi));
                Some(())
            }
            OpKind::BorrowView {
                root: Root::Value(r),
                path,
                ..
            }
            | OpKind::RawView {
                root: Root::Value(r),
                path,
                ..
            } if *r == p => {
                let (Proj::Deref, rest) = path.split_first()? else {
                    return None;
                };
                self.record_borrow(cx, op.result?, rest)
            }
            OpKind::Cast {
                kind: kind @ (CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Subtype),
                v: src,
                to,
                ..
            } if *src == p => self.step_whole_ptr_cast(cx, *kind, *to, op.result?),
            _ => None,
        }
    }

    fn check_whole_ptr_metadata(
        &self,
        cx: &PairArrayAnalyzeCx<'_>,
        p: ValueId,
        res: ValueId,
    ) -> Option<()> {
        let is_slice = value::pointee_of(cx.table, cx.func.values[p].ty)
            .and_then(|pt| value::kind(cx.table, cx.table.peeled(pt)))
            .is_some_and(|k| matches!(k, TypeKind::Slice(_)));
        (is_slice || cx.table.is_zst(cx.func.values[res].ty)).then_some(())
    }

    fn record_whole_read(
        &mut self,
        cx: &PairArrayAnalyzeCx<'_>,
        (bi, oi): (RBlockId, usize),
        res: ValueId,
    ) -> Option<()> {
        let (_, res_len, _) = pair_array_ty_info(cx.table, cx.func.values[res].ty)?;
        if res_len != self.len {
            return None;
        }
        self.whole_reads.push((bi, oi, res));
        Some(())
    }

    fn drain_whole_ptrs(&mut self, cx: &PairArrayAnalyzeCx<'_>) -> Option<()> {
        while let Some(p) = self.q_whole_ptrs.pop() {
            if cx.uses.term_used[p.0 as usize] {
                return None;
            }
            for &(bi, oi) in &cx.uses.val_uses[p.0 as usize] {
                let op = cx.func.blocks[bi].op(oi)?;
                self.step_whole_ptr_use(cx, p, (bi, oi), op)?;
            }
        }
        Some(())
    }

    fn step_elem_ptr_offset(
        &mut self,
        cx: &PairArrayAnalyzeCx<'_>,
        origin: ElemPtrOrigin,
        idx_v: ValueId,
        res: ValueId,
    ) -> Option<()> {
        if cx.uses.term_used[res.0 as usize]
            || cx.table.int_repr(cx.func.values[idx_v].ty) != IntRepr::Number
        {
            return None;
        }
        let to_pointee = value::pointee_of(cx.table, cx.table.peeled(cx.func.values[res].ty))?;
        pair_array_elem_signedness(cx.table, to_pointee)?;
        let offset_origin = match origin {
            ElemPtrOrigin::Const(c) => {
                if let Some(k) = const_usize_index(cx.func, cx.defs, idx_v, self.len) {
                    let sum = c.checked_add(k).filter(|&s| s < self.len)?;
                    ElemPtrOrigin::Const(sum)
                } else if c == 0 {
                    self.has_dynamic_index = true;
                    ElemPtrOrigin::DynamicDirect(idx_v)
                } else {
                    return None;
                }
            }
            ElemPtrOrigin::DynamicDirect(_)
            | ElemPtrOrigin::DynamicAlias(_)
            | ElemPtrOrigin::Offset { .. }
            | ElemPtrOrigin::NormalOp => return None,
        };
        if self.elem_ptrs.insert(res, offset_origin).is_none() {
            self.q_elem_ptrs.push(res);
        }
        Some(())
    }

    fn record_elem_read(
        &mut self,
        cx: &PairArrayAnalyzeCx<'_>,
        origin: ElemPtrOrigin,
        res: ValueId,
    ) -> Option<()> {
        pair_array_elem_signedness(cx.table, cx.func.values[res].ty)?;
        if let ElemPtrOrigin::Const(k) = origin {
            self.const_slots.insert(k);
        }
        self.has_elem_access = true;
        Some(())
    }

    fn step_elem_ptr_use(
        &mut self,
        cx: &PairArrayAnalyzeCx<'_>,
        ep: ValueId,
        (origin, next_origin): (ElemPtrOrigin, ElemPtrOrigin),
        (bi, oi): (RBlockId, usize),
        op: &Op,
    ) -> Option<()> {
        match &op.kind {
            OpKind::Copy(src) | OpKind::Move(src) if *src == ep => {
                let res = op.result?;
                if cx.uses.term_used[res.0 as usize] {
                    return None;
                }
                if self.elem_ptrs.insert(res, next_origin).is_none() {
                    self.q_elem_ptrs.push(res);
                }
                Some(())
            }
            OpKind::BorrowView {
                root: Root::Value(r),
                path,
                ..
            }
            | OpKind::RawView {
                root: Root::Value(r),
                path,
                ..
            } if *r == ep => {
                let (Proj::Deref, rest) = path.split_first()? else {
                    return None;
                };
                let pt = value::pointee_of(cx.table, cx.func.values[ep].ty).unwrap_or(self.elem_ty);
                if !trailing_transparent_i64_fields(cx.table, pt, rest) {
                    return None;
                }
                let res = op.result?;
                if cx.uses.term_used[res.0 as usize] {
                    return None;
                }
                if self.elem_ptrs.insert(res, next_origin).is_none() {
                    self.q_elem_ptrs.push(res);
                }
                Some(())
            }
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Subtype,
                v: src,
                to,
                ..
            } if *src == ep => {
                let to_pointee = value::pointee_of(cx.table, cx.table.peeled(*to))?;
                pair_array_elem_signedness(cx.table, to_pointee)?;
                let res = op.result?;
                if cx.uses.term_used[res.0 as usize] {
                    return None;
                }
                if self.elem_ptrs.insert(res, next_origin).is_none() {
                    self.q_elem_ptrs.push(res);
                }
                Some(())
            }
            OpKind::Binary {
                op: BinaryOp::Offset,
                l,
                r,
                ..
            } if *l == ep && *r != ep => self.step_elem_ptr_offset(cx, origin, *r, op.result?),
            OpKind::Intrinsic { name, args, .. }
                if args.len() == 2
                    && args[0] == ep
                    && args[1] != ep
                    && matches!(cx.interns.str(*name), Some("offset" | "arith_offset")) =>
            {
                self.step_elem_ptr_offset(cx, origin, args[1], op.result?)
            }
            OpKind::Deref(ptr) if *ptr == ep => self.record_elem_read(cx, origin, op.result?),
            OpKind::Intrinsic { name, args, .. }
                if args.as_slice() == [ep] && cx.interns.str(*name) == Some("read_via_copy") =>
            {
                self.record_elem_read(cx, origin, op.result?)
            }
            OpKind::StoreThrough { ptr, v } if *ptr == ep && *v != ep => {
                pair_array_elem_signedness(cx.table, cx.func.values[*v].ty)?;
                if let ElemPtrOrigin::Const(k) = origin {
                    self.const_slots.insert(k);
                }
                self.has_elem_access = true;
                self.write_sites.push((bi, oi));
                Some(())
            }
            OpKind::Intrinsic { name, args, .. }
                if args.len() == 2
                    && args[0] == ep
                    && args[1] != ep
                    && cx.interns.str(*name) == Some("write_via_move") =>
            {
                pair_array_elem_signedness(cx.table, cx.func.values[args[1]].ty)?;
                if op
                    .result
                    .is_some_and(|r| !cx.table.is_zst(cx.func.values[r].ty))
                {
                    return None;
                }
                if let ElemPtrOrigin::Const(k) = origin {
                    self.const_slots.insert(k);
                }
                self.has_elem_access = true;
                self.write_sites.push((bi, oi));
                Some(())
            }
            OpKind::SliceView { ptr, len }
                if *ptr == ep && *len != ep && matches!(origin, ElemPtrOrigin::Const(0)) =>
            {
                self.record_whole_ptr_slice_view(cx, *len, op.result?)
            }
            OpKind::Drop {
                root: Root::Value(r),
                path,
                glue: DropGlue::None,
            } if *r == ep && path.is_empty() => Some(()),
            _ => None,
        }
    }

    fn drain_elem_ptrs(&mut self, cx: &PairArrayAnalyzeCx<'_>) -> Option<()> {
        while let Some(ep) = self.q_elem_ptrs.pop() {
            if cx.uses.term_used[ep.0 as usize] {
                return None;
            }
            let origin = *self.elem_ptrs.get(&ep)?;
            if !cx.uses.val_uses[ep.0 as usize].is_empty()
                && !cx.plan.inline.contains(&ep)
                && !cx.plan.names.contains_key(&ep)
            {
                return None;
            }
            let next_origin = match origin {
                ElemPtrOrigin::Const(k) => ElemPtrOrigin::Const(k),
                ElemPtrOrigin::DynamicDirect(_) | ElemPtrOrigin::DynamicAlias(_) => {
                    ElemPtrOrigin::DynamicAlias(ep)
                }
                ElemPtrOrigin::Offset { .. } | ElemPtrOrigin::NormalOp => return None,
            };
            for &(bi, oi) in &cx.uses.val_uses[ep.0 as usize] {
                let op = cx.func.blocks[bi].op(oi)?;
                self.step_elem_ptr_use(cx, ep, (origin, next_origin), (bi, oi), op)?;
            }
        }
        Some(())
    }

    fn step_guard_borrow(
        &mut self,
        cx: &PairArrayAnalyzeCx<'_>,
        root_v: Option<ValueId>,
        ptr_fields: &BTreeSet<u32>,
        is_ref: bool,
        path: &[Proj],
        op: &Op,
    ) -> Option<()> {
        let res = op.result?;
        let rest = if is_ref {
            let (Proj::Deref, tail) = path.split_first()? else {
                return None;
            };
            tail
        } else {
            path
        };
        if rest.is_empty() {
            if cx.uses.term_used[res.0 as usize] {
                return None;
            }
            self.record_live_wrapper_ref(res, ptr_fields.clone());
            return Some(());
        }
        let (Proj::Field { field, .. }, tail) = rest.split_first()? else {
            return None;
        };
        if !ptr_fields.contains(field) {
            if path
                .iter()
                .any(|p| matches!(p, Proj::Index(iv) if Some(*iv) == root_v))
            {
                return None;
            }
            return Some(());
        }
        if tail.is_empty() {
            return self.record_ptr_field_ref(cx, res);
        }
        let (Proj::Deref, after_deref) = tail.split_first()? else {
            return None;
        };
        self.record_borrow(cx, res, after_deref)
    }

    fn drain_live_wrappers(&mut self, cx: &PairArrayAnalyzeCx<'_>) -> Option<()> {
        while let Some(w) = self.q_live_wrappers.pop() {
            if cx.uses.term_used[w.0 as usize] {
                return None;
            }
            let ptr_fields = self.live_wrappers.get(&w)?.clone();
            for &(bi, oi) in &cx.uses.val_uses[w.0 as usize] {
                let op = cx.func.blocks[bi].op(oi)?;
                match &op.kind {
                    OpKind::Drop {
                        root: Root::Value(r),
                        glue: DropGlue::None,
                        ..
                    } if *r == w => {}
                    OpKind::Intrinsic { name, args, .. }
                        if args.as_slice() == [w]
                            && cx.interns.str(*name) == Some("forget")
                            && op
                                .result
                                .is_none_or(|r| cx.table.is_zst(cx.func.values[r].ty)) => {}
                    OpKind::Copy(src) | OpKind::Move(src) if *src == w => {
                        let res = op.result?;
                        if cx.uses.term_used[res.0 as usize] {
                            return None;
                        }
                        self.record_live_wrapper(res, ptr_fields.clone());
                    }
                    OpKind::CellStore { cell, v } if *v == w => {
                        self.record_live_wrapper_cell(*cell, ptr_fields.clone());
                        self.pending_guard_cell_stores.push((*cell, w));
                    }
                    OpKind::StoreThrough { ptr, v } if *v == w && *ptr != w => {
                        self.pending_guard_ref_stores.push((*ptr, w));
                    }
                    OpKind::Field {
                        base,
                        variant: None,
                        field,
                    } if *base == w => {
                        if ptr_fields.contains(field) {
                            let res = op.result?;
                            if cx.uses.term_used[res.0 as usize] {
                                return None;
                            }
                            if self.whole_ptrs.insert(res) {
                                self.q_whole_ptrs.push(res);
                            }
                        }
                    }
                    OpKind::SetField {
                        base,
                        variant: None,
                        field,
                        v: rhs,
                    } if *base == w && *rhs != w => {
                        if ptr_fields.contains(field) {
                            self.pending_guard_field_writes.push((w, *field, *rhs));
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        ..
                    } if *r == w => {
                        self.step_guard_borrow(cx, Some(w), &ptr_fields, false, path, op)?;
                    }
                    _ => return None,
                }
            }
        }
        Some(())
    }

    fn drain_live_wrapper_refs(&mut self, cx: &PairArrayAnalyzeCx<'_>) -> Option<()> {
        while let Some(r) = self.q_live_wrapper_refs.pop() {
            if cx.uses.term_used[r.0 as usize] {
                return None;
            }
            let ptr_fields = self.live_wrapper_refs.get(&r)?.clone();
            for &(bi, oi) in &cx.uses.val_uses[r.0 as usize] {
                let op = cx.func.blocks[bi].op(oi)?;
                match &op.kind {
                    OpKind::Drop {
                        root: Root::Value(rv),
                        path,
                        glue: DropGlue::None,
                    } if *rv == r && path.is_empty() => {}
                    OpKind::Copy(src) | OpKind::Move(src) if *src == r => {
                        let res = op.result?;
                        if cx.uses.term_used[res.0 as usize] {
                            return None;
                        }
                        self.record_live_wrapper_ref(res, ptr_fields.clone());
                    }
                    OpKind::Cast {
                        kind: CastKind::Subtype | CastKind::PointerCoercion,
                        v: src,
                        to,
                        ..
                    } if *src == r => {
                        let from_pt = flat_ptr_pointee_peeled(cx.table, cx.func.values[r].ty)?;
                        if flat_ptr_pointee_peeled(cx.table, *to) != Some(from_pt) {
                            return None;
                        }
                        let res = op.result?;
                        if cx.uses.term_used[res.0 as usize] {
                            return None;
                        }
                        self.record_live_wrapper_ref(res, ptr_fields.clone());
                    }
                    OpKind::Deref(ptr) if *ptr == r => {
                        let res = op.result?;
                        if cx.uses.term_used[res.0 as usize] {
                            return None;
                        }
                        self.record_live_wrapper(res, ptr_fields.clone());
                    }
                    OpKind::StoreThrough { ptr, v } if *ptr == r && *v != r => {
                        self.pending_guard_ref_stores.push((r, *v));
                    }
                    OpKind::BorrowView {
                        root: Root::Value(rv),
                        path,
                        ..
                    } if *rv == r => {
                        self.step_guard_borrow(cx, Some(r), &ptr_fields, true, path, op)?;
                    }
                    _ => return None,
                }
            }
        }
        Some(())
    }

    fn drain_live_wrapper_cells(&mut self, cx: &PairArrayAnalyzeCx<'_>) -> Option<()> {
        while let Some(cell) = self.q_live_wrapper_cells.pop() {
            let ptr_fields = self.live_wrapper_cells.get(&cell)?.clone();
            for &(bi, oi) in &cx.uses.cell_ops[cell.0 as usize] {
                let op = cx.func.blocks[bi].op(oi)?;
                match &op.kind {
                    OpKind::CellAlloc(c) if *c == cell => {}
                    // Soundness: a non-`None` drop (e.g. `Guard::drop` on an unwind path) must
                    // fail closed so the drop glue observes a real array rather than `undefined`.
                    OpKind::Drop {
                        root: Root::Cell(c),
                        glue: DropGlue::None,
                        ..
                    } if *c == cell => {}
                    OpKind::CellStore { cell: c, v } if *c == cell => {
                        self.pending_guard_cell_stores.push((cell, *v));
                    }
                    OpKind::CellLoad(c) if *c == cell => {
                        let res = op.result?;
                        if cx.uses.term_used[res.0 as usize] {
                            return None;
                        }
                        self.record_live_wrapper(res, ptr_fields.clone());
                    }
                    OpKind::BorrowView {
                        root: Root::Cell(c),
                        path,
                        ..
                    } if *c == cell => {
                        self.step_guard_borrow(cx, None, &ptr_fields, false, path, op)?;
                    }
                    _ => return None,
                }
            }
        }
        Some(())
    }

    fn drain_ptr_field_refs(&mut self, cx: &PairArrayAnalyzeCx<'_>) -> Option<()> {
        while let Some(pfr) = self.q_ptr_field_refs.pop() {
            if cx.uses.term_used[pfr.0 as usize] {
                return None;
            }
            for &(bi, oi) in &cx.uses.val_uses[pfr.0 as usize] {
                let op = cx.func.blocks[bi].op(oi)?;
                match &op.kind {
                    OpKind::Drop {
                        root: Root::Value(r),
                        path,
                        glue: DropGlue::None,
                    } if *r == pfr && path.is_empty() => {}
                    OpKind::Copy(src) | OpKind::Move(src) if *src == pfr => {
                        self.record_ptr_field_ref(cx, op.result?)?;
                    }
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        ..
                    } if *r == pfr && path.as_slice() == [Proj::Deref] => {
                        self.record_ptr_field_ref(cx, op.result?)?;
                    }
                    OpKind::Cast {
                        kind: CastKind::Subtype | CastKind::PointerCoercion,
                        v: src,
                        to,
                        ..
                    } if *src == pfr => {
                        let from_pt = flat_ptr_pointee_peeled(cx.table, cx.func.values[pfr].ty)?;
                        if flat_ptr_pointee_peeled(cx.table, *to) != Some(from_pt) {
                            return None;
                        }
                        self.record_ptr_field_ref(cx, op.result?)?;
                    }
                    OpKind::Deref(ptr) if *ptr == pfr => {
                        let res = op.result?;
                        if cx.uses.term_used[res.0 as usize] {
                            return None;
                        }
                        if self.whole_ptrs.insert(res) {
                            self.q_whole_ptrs.push(res);
                        }
                    }
                    OpKind::Intrinsic { name, args, .. }
                        if args.as_slice() == [pfr]
                            && cx.interns.str(*name) == Some("read_via_copy") =>
                    {
                        let res = op.result?;
                        if cx.uses.term_used[res.0 as usize] {
                            return None;
                        }
                        if self.whole_ptrs.insert(res) {
                            self.q_whole_ptrs.push(res);
                        }
                    }
                    OpKind::StoreThrough { ptr, v } if *ptr == pfr && *v != pfr => {
                        self.pending_ptr_field_stores.push((pfr, *v));
                    }
                    _ => return None,
                }
            }
        }
        Some(())
    }

    fn verify_live_wrappers(&self) -> Option<()> {
        for &(w, field, rhs) in &self.pending_guard_field_writes {
            let fields = self.live_wrappers.get(&w)?;
            if !fields.contains(&field) || !self.whole_ptrs.contains(&rhs) {
                return None;
            }
        }
        for &(pfr, rhs) in &self.pending_ptr_field_stores {
            if !self.ptr_field_refs.contains(&pfr) || !self.whole_ptrs.contains(&rhs) {
                return None;
            }
        }
        for &(wref, rhs) in &self.pending_guard_ref_stores {
            let ref_fields = self.live_wrapper_refs.get(&wref)?;
            let rhs_fields = self.live_wrappers.get(&rhs)?;
            if ref_fields != rhs_fields {
                return None;
            }
        }
        for &(cell, rhs) in &self.pending_guard_cell_stores {
            let cell_fields = self.live_wrapper_cells.get(&cell)?;
            let rhs_fields = self.live_wrappers.get(&rhs)?;
            if cell_fields != rhs_fields {
                return None;
            }
        }
        Some(())
    }
}

fn collect_dead_wrapper_chain(
    cx: &PairArrayAnalyzeCx<'_>,
    root: ValueId,
) -> Option<BTreeSet<ValueId>> {
    let mut visited = BTreeSet::new();
    let mut queue = vec![root];
    visited.insert(root);
    while let Some(w) = queue.pop() {
        if cx.uses.term_used[w.0 as usize] {
            return None;
        }
        for &(bi, oi) in &cx.uses.val_uses[w.0 as usize] {
            let op = cx.func.blocks[bi].op(oi)?;
            match &op.kind {
                OpKind::Copy(src) | OpKind::Move(src) if *src == w => {
                    let res = op.result?;
                    if visited.insert(res) {
                        queue.push(res);
                    }
                }
                OpKind::Drop {
                    root: Root::Value(r),
                    path,
                    glue: DropGlue::None,
                } if *r == w && path.is_empty() => {}
                OpKind::Intrinsic { name, args, .. }
                    if args.as_slice() == [w] && cx.interns.str(*name) == Some("forget") =>
                {
                    if let Some(fres) = op.result {
                        if !cx.table.is_zst(cx.func.values[fres].ty) {
                            return None;
                        }
                    }
                }
                _ => return None,
            }
        }
    }
    Some(visited)
}

fn elem_index_to_dyn_init(idx: PairArrayElemIndex) -> DynElemPtrInit {
    match idx {
        PairArrayElemIndex::Const(k) => DynElemPtrInit::Const(k),
        PairArrayElemIndex::InlineDynamic(iv) => DynElemPtrInit::FromIndexValue(iv),
        PairArrayElemIndex::CapturedDynamic(cap) => DynElemPtrInit::FromCapturedPtr(cap),
    }
}

pub(super) fn resolve_elem_ptrs_with_materialized(
    plan: &Plan,
    elem_ptrs: &BTreeMap<ValueId, ElemPtrOrigin>,
    must_materialize: &BTreeSet<ValueId>,
) -> Option<(
    BTreeMap<ValueId, PairArrayElemIndex>,
    BTreeMap<ValueId, DynElemPtrInit>,
)> {
    for &ep in must_materialize {
        if plan.physical_slots.contains(&ep) || plan.physical_slices.contains(&ep) {
            return None;
        }
        if !plan.inline.contains(&ep) && !plan.names.contains_key(&ep) {
            return None;
        }
    }
    let mut resolved: BTreeMap<ValueId, PairArrayElemIndex> = BTreeMap::new();
    let mut dyn_ptr_inits: BTreeMap<ValueId, DynElemPtrInit> = BTreeMap::new();
    for (&ep, &origin) in elem_ptrs {
        let needs_mat = must_materialize.contains(&ep);
        let is_inline = plan.inline.contains(&ep);
        let has_name = plan.names.contains_key(&ep);
        match origin {
            ElemPtrOrigin::Const(k) => {
                if needs_mat {
                    if is_inline {
                        resolved.insert(ep, PairArrayElemIndex::Const(k));
                        dyn_ptr_inits.insert(ep, DynElemPtrInit::Const(k));
                    } else {
                        resolved.insert(ep, PairArrayElemIndex::CapturedDynamic(ep));
                        dyn_ptr_inits.insert(ep, DynElemPtrInit::Const(k));
                    }
                } else {
                    resolved.insert(ep, PairArrayElemIndex::Const(k));
                }
            }
            ElemPtrOrigin::DynamicDirect(idx_v) => {
                if is_inline || (!needs_mat && !has_name) {
                    resolved.insert(ep, PairArrayElemIndex::InlineDynamic(idx_v));
                    if is_inline && needs_mat {
                        dyn_ptr_inits.insert(ep, DynElemPtrInit::FromIndexValue(idx_v));
                    }
                } else {
                    resolved.insert(ep, PairArrayElemIndex::CapturedDynamic(ep));
                    dyn_ptr_inits.insert(ep, DynElemPtrInit::FromIndexValue(idx_v));
                }
            }
            ElemPtrOrigin::NormalOp => {
                if is_inline || !has_name {
                    resolved.insert(ep, PairArrayElemIndex::InlineDynamic(ep));
                    dyn_ptr_inits.insert(ep, DynElemPtrInit::NormalOp);
                } else {
                    if plan.physical_slots.contains(&ep) || plan.physical_slices.contains(&ep) {
                        return None;
                    }
                    resolved.insert(ep, PairArrayElemIndex::CapturedDynamic(ep));
                    dyn_ptr_inits.insert(ep, DynElemPtrInit::NormalOp);
                }
            }
            ElemPtrOrigin::DynamicAlias(_) | ElemPtrOrigin::Offset { .. } => {}
        }
    }
    let mut progress = true;
    while progress && resolved.len() < elem_ptrs.len() {
        progress = false;
        for (&ep, &origin) in elem_ptrs {
            if resolved.contains_key(&ep) {
                continue;
            }
            let needs_mat = must_materialize.contains(&ep);
            let is_inline = plan.inline.contains(&ep);
            let has_name = plan.names.contains_key(&ep);
            match origin {
                ElemPtrOrigin::DynamicAlias(parent) => {
                    let Some(&parent_idx) = resolved.get(&parent) else {
                        continue;
                    };
                    if is_inline || (!needs_mat && !has_name) {
                        resolved.insert(ep, parent_idx);
                        if is_inline && needs_mat {
                            dyn_ptr_inits.insert(ep, elem_index_to_dyn_init(parent_idx));
                        }
                    } else {
                        resolved.insert(ep, PairArrayElemIndex::CapturedDynamic(ep));
                        dyn_ptr_inits.insert(ep, elem_index_to_dyn_init(parent_idx));
                    }
                    progress = true;
                }
                ElemPtrOrigin::Offset { base, delta } => {
                    let Some(&base_idx) = resolved.get(&base) else {
                        continue;
                    };
                    if is_inline {
                        resolved.insert(ep, PairArrayElemIndex::InlineDynamic(ep));
                        dyn_ptr_inits.insert(
                            ep,
                            DynElemPtrInit::Offset {
                                base: base_idx,
                                delta,
                            },
                        );
                    } else if has_name {
                        resolved.insert(ep, PairArrayElemIndex::CapturedDynamic(ep));
                        dyn_ptr_inits.insert(
                            ep,
                            DynElemPtrInit::Offset {
                                base: base_idx,
                                delta,
                            },
                        );
                    } else if !needs_mat {
                        resolved.insert(ep, PairArrayElemIndex::InlineDynamic(ep));
                    } else {
                        return None;
                    }
                    progress = true;
                }
                _ => {}
            }
        }
    }
    (resolved.len() == elem_ptrs.len()).then_some((resolved, dyn_ptr_inits))
}

pub(super) fn resolve_elem_ptrs(
    plan: &Plan,
    elem_ptrs: &BTreeMap<ValueId, ElemPtrOrigin>,
) -> Option<(
    BTreeMap<ValueId, PairArrayElemIndex>,
    BTreeMap<ValueId, DynElemPtrInit>,
)> {
    resolve_elem_ptrs_with_materialized(plan, elem_ptrs, &BTreeSet::new())
}

pub(super) fn analyze_one_pair_array(
    cx: &PairArrayAnalyzeCx<'_>,
    root: PairArrayRoot,
    len: usize,
    elem_ty: TypeId,
) -> Option<PairArrayCandidate> {
    let mut wl = PairArrayWorklist::new(len, elem_ty);
    wl.seed(cx, root)?;
    while !wl.q_vals.is_empty()
        || !wl.q_whole_ptrs.is_empty()
        || !wl.q_elem_ptrs.is_empty()
        || !wl.q_live_wrappers.is_empty()
        || !wl.q_live_wrapper_refs.is_empty()
        || !wl.q_live_wrapper_cells.is_empty()
        || !wl.q_ptr_field_refs.is_empty()
    {
        wl.drain_vals(cx)?;
        wl.drain_whole_ptrs(cx)?;
        wl.drain_elem_ptrs(cx)?;
        wl.drain_live_wrappers(cx)?;
        wl.drain_live_wrapper_refs(cx)?;
        wl.drain_live_wrapper_cells(cx)?;
        wl.drain_ptr_field_refs(cx)?;
    }
    wl.verify_live_wrappers()?;
    if !wl.has_elem_access {
        return None;
    }
    if wl.store_sources.iter().any(|(_, _, v)| {
        wl.whole_vals.contains(v)
            || wl.whole_ptrs.contains(v)
            || wl.elem_ptrs.contains_key(v)
            || wl.dead_wrappers.contains(v)
            || wl.ptr_field_refs.contains(v)
            || wl.live_wrappers.contains_key(v)
    }) {
        return None;
    }
    wl.dead_wrappers.extend(wl.ptr_field_refs);
    let (resolved_elem_ptrs, dyn_ptr_inits) = resolve_elem_ptrs(cx.plan, &wl.elem_ptrs)?;
    Some(PairArrayCandidate {
        len,
        elem_ty,
        skip_alloc_init: wl.skip_alloc_init,
        whole_vals: wl.whole_vals,
        whole_ptrs: wl.whole_ptrs,
        dead_wrappers: wl.dead_wrappers,
        resolved_elem_ptrs,
        dyn_ptr_inits,
        const_slots: wl.const_slots,
        has_dynamic_index: wl.has_dynamic_index,
        store_sources: wl.store_sources,
        whole_reads: wl.whole_reads,
        direct_sinks: wl.direct_sinks,
        write_sites: wl.write_sites,
    })
}
