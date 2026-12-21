//! Slot/slice AST literal parsing, windowed chunk-slice analysis, and identity-free array-ref
//! escape analysis over [`PtrUseIndex`].

use mires_jir_ssa::repr::{OpKind, Proj, RCallee, Root, ValueId};
use mires_jsast::jsast::{self, Expr};
use mires_jsast::ptr::{self, BUF, LEN, OFF};
use mires_object::jir::semantic::{BinaryOp, CallSemantic, CastKind, DropGlue, UnaryOp};
use mires_object::jir::types::{AdtKind, FieldKey, TypeId, TypeKind, TypeTable};

use super::super::value;
use super::super::{JsCx, LowerEnv};
use super::use_index::{PtrUseIndex, PtrUseSite};

/// Exact shape of a syntactic `{ $b, $o, ... }` pointer/slot object literal.
#[derive(Clone, Copy, Debug)]
pub(in super::super) enum SlotLiteralKind<'a> {
    /// Exact two-field `{ $b, $o }` slot.
    Plain,
    /// Exact three-field `{ $b, $o, $l }` fat-slice literal.
    Slice { len: &'a Expr },
    /// Exact three-field `{ $b, $o, $w }` window slot.
    Window { width: &'a Expr },
    /// Exact three-field `{ $b, $o, $f }` owned field slot.
    OwnedField { flag: &'a Expr },
    /// Any other `{ $b, $o, ... }` literal carrying additional properties (e.g. `$sc`, `$pr`, `$l+$w`).
    Extended,
}

/// Parsed view of a syntactic `{ $b, $o, ... }` slot object literal.
#[derive(Clone, Copy, Debug)]
pub(in super::super) struct SlotLiteral<'a> {
    pub buf: &'a Expr,
    pub off: &'a Expr,
    pub kind: SlotLiteralKind<'a>,
    /// True iff every entry other than `$b` and `$o` is side-effect-free (`jsast::is_droppable`).
    pub extras_droppable: bool,
}

/// Parsed view of an exact three-field fat-slice literal `{ $b, $o, $l }`.
#[derive(Clone, Copy, Debug)]
pub(in super::super) struct SliceLiteral<'a> {
    pub buf: &'a Expr,
    pub off: &'a Expr,
    pub len: &'a Expr,
}

/// Parses a syntactic `{ $b, $o, ... }` slot object literal from `expr`.
pub(in super::super) fn parse_slot_literal(expr: &Expr) -> Option<SlotLiteral<'_>> {
    let Expr::Object(entries) = expr else {
        return None;
    };
    let mut buf = None;
    let mut off = None;
    let mut third: Option<(&str, &Expr)> = None;
    let mut extra_count = 0usize;
    let mut extras_droppable = true;
    for (k, v) in entries {
        match k.as_str() {
            BUF => {
                if buf.is_some() {
                    return None;
                }
                buf = Some(v);
            }
            OFF => {
                if off.is_some() {
                    return None;
                }
                off = Some(v);
            }
            other => {
                extra_count += 1;
                if extra_count == 1 {
                    third = Some((other, v));
                }
                if !jsast::is_droppable(v) {
                    extras_droppable = false;
                }
            }
        }
    }
    let (buf, off) = (buf?, off?);
    let kind = match (extra_count, third) {
        (0, _) => SlotLiteralKind::Plain,
        (1, Some((LEN, len))) => SlotLiteralKind::Slice { len },
        (1, Some((ptr::WINDOW, width))) => SlotLiteralKind::Window { width },
        (1, Some((ptr::FIELD_OWNED, flag))) => SlotLiteralKind::OwnedField { flag },
        _ => SlotLiteralKind::Extended,
    };
    Some(SlotLiteral {
        buf,
        off,
        kind,
        extras_droppable,
    })
}

/// Parses an exact `{ $b, $o, $l }` fat-slice literal from `expr`.
pub(in super::super) fn parse_slice_literal(expr: &Expr) -> Option<SliceLiteral<'_>> {
    let slot = parse_slot_literal(expr)?;
    let SlotLiteralKind::Slice { len } = slot.kind else {
        return None;
    };
    Some(SliceLiteral {
        buf: slot.buf,
        off: slot.off,
        len,
    })
}

impl<'a> JsCx<'a> {
    /// Fail-closed per-SSA-value check: returns `true` iff chunk slice `seed` (whose element type
    /// peels to `arr_ty` = `[E; N]`) stays strictly within `$l` / `$w`-aware element-pointer ops
    /// (never direct `Proj::Index`, `Proj::Subslice`, `slice_get_unchecked`, `ptr_offset_from`, or
    /// escaping calls/returns).
    pub(super) fn chunk_slice_stays_windowed(&mut self, seed: ValueId, arr_ty: TypeId) -> bool {
        let target_arr = self.table.peeled(arr_ty);
        let env = &self.env;
        let idx = self.state.ptr_use_index(env.func, env.table, env.interns);
        if let Some(&cached) = idx.chunk_slice_val_windowed.get(&seed) {
            return cached;
        }
        let ok = env.compute_chunk_slices_stay_windowed_from(idx, vec![seed], target_arr);
        idx.chunk_slice_val_windowed.insert(seed, ok);
        ok
    }

    /// True iff SSA value `v` is statically proven to carry a window slot (`$w === expected_len`)
    /// over flat scalar elements — either created by `cast_pointer_to_array` (`*const E` / `*const [E]`
    /// -> `*const [E; N]`) or forwarded/offset from an outer windowed chunk slice of identical
    /// stride `target_arr`.
    pub(super) fn is_proven_windowed_chunk_ptr(
        &mut self,
        mut v: ValueId,
        arr_ty: TypeId,
        arr_elem: TypeId,
        expected_len: u64,
    ) -> bool {
        let table = self.table;
        let target_arr = table.peeled(arr_ty);
        let expected_elem = table.peeled(arr_elem);
        let mut visited = Vec::new();
        for _ in 0..12 {
            if visited.contains(&v) {
                return false;
            }
            visited.push(v);
            let Some(def) = self.def_of(v) else {
                return false;
            };
            match &def.kind {
                OpKind::Copy(src) | OpKind::Move(src) => v = *src,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: src,
                    ty,
                    ..
                } if value::pointee_of(table, table.peeled(*ty))
                    .is_some_and(|p| table.peeled(p) == target_arr) =>
                {
                    v = *src;
                }
                OpKind::Intrinsic { name, args, .. }
                    if matches!(self.interns.str(*name), Some("offset" | "arith_offset"))
                        && !args.is_empty() =>
                {
                    v = args[0];
                }
                OpKind::BorrowView {
                    root: Root::Value(src),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(src),
                    path,
                    ..
                } if matches!(path.as_slice(), [Proj::Deref]) => {
                    v = *src;
                }
                OpKind::Cast {
                    kind:
                        CastKind::PtrToPtr
                        | CastKind::PointerCoercion
                        | CastKind::Transmute
                        | CastKind::Subtype,
                    v: src,
                    from,
                    to,
                } => {
                    let (Some(fp), Some(tp)) = (
                        value::pointee_of(table, table.peeled(*from)),
                        value::pointee_of(table, table.peeled(*to)),
                    ) else {
                        return false;
                    };
                    let fp_peeled = table.peeled(fp);
                    let tp_peeled = table.peeled(tp);
                    if fp_peeled == tp_peeled
                        || (is_same_chunk_slice(table, fp, target_arr)
                            && (tp_peeled == target_arr
                                || is_same_chunk_slice(table, tp, target_arr)))
                    {
                        v = *src;
                        continue;
                    }
                    // `cast_pointer_to_array`: `*const/mut E` (or `*const/mut [E]`) -> `*const/mut [E; N]`
                    // (`N >= 2`) always emits `{ $b, $o, $w: N }` when `src` is not a byte view.
                    if expected_len >= 2
                        && tp_peeled == target_arr
                        && self.byte_view(*src).is_none()
                        && !value::is_str(table, fp)
                        && !table.is_zst(fp_peeled)
                        && table.unsized_tail(fp_peeled).is_none()
                    {
                        let src_elem = match value::kind(table, fp_peeled) {
                            Some(TypeKind::Slice(el)) => table.peeled(*el),
                            _ => fp_peeled,
                        };
                        return src_elem == expected_elem;
                    }
                    return false;
                }
                OpKind::SliceView { ptr: inner_ptr, .. } => {
                    let cur_ty = self.func.values[v].ty;
                    if !value::pointee_of(table, cur_ty)
                        .is_some_and(|p| is_same_chunk_slice(table, p, target_arr))
                    {
                        return false;
                    }
                    if !self.chunk_slice_stays_windowed(v, arr_ty) {
                        return false;
                    }
                    v = *inner_ptr;
                }
                OpKind::Intrinsic { name, args, .. }
                    if self.interns.str(*name) == Some("aggregate_raw_ptr") && args.len() == 2 =>
                {
                    let cur_ty = self.func.values[v].ty;
                    if !value::pointee_of(table, cur_ty)
                        .is_some_and(|p| is_same_chunk_slice(table, p, target_arr))
                    {
                        return false;
                    }
                    if !self.chunk_slice_stays_windowed(v, arr_ty) {
                        return false;
                    }
                    v = args[0];
                }
                OpKind::Aggregate {
                    ty,
                    variant: 0,
                    active_field: None,
                    fields,
                } if fields.len() == 2
                    && matches!(
                        value::kind(table, table.peeled(*ty)),
                        Some(TypeKind::RawPointer { .. })
                    ) =>
                {
                    let cur_ty = self.func.values[v].ty;
                    if !value::pointee_of(table, cur_ty)
                        .is_some_and(|p| is_same_chunk_slice(table, p, target_arr))
                    {
                        return false;
                    }
                    if !self.chunk_slice_stays_windowed(v, arr_ty) {
                        return false;
                    }
                    v = fields[0];
                }
                _ => return false,
            }
        }
        false
    }

    /// Fail-closed intra-function check: returns `true` iff `self.func` constructs at least one
    /// chunk slice of `slice_pointee` (`[[E; N]]`) and EVERY such chunk slice stays strictly
    /// within `$l` / `$w`-aware element-pointer operations (never direct `Proj::Index`,
    /// `Proj::Subslice`, `slice_get_unchecked`, `ptr_offset_from`, or escaping calls/returns).
    pub(super) fn all_chunk_slices_stay_windowed(
        &mut self,
        slice_pointee: TypeId,
        arr_ty: TypeId,
    ) -> bool {
        let target_slice = self.table.peeled(slice_pointee);
        let target_arr = self.table.peeled(arr_ty);
        let key = (target_slice, target_arr);
        let env = &self.env;
        let idx = self.state.ptr_use_index(env.func, env.table, env.interns);
        if let Some(&cached) = idx.chunk_slices_windowed.get(&key) {
            return cached;
        }
        let ok = env.compute_chunk_slices_stay_windowed(idx, target_slice, target_arr);
        idx.chunk_slices_windowed.insert(key, ok);
        ok
    }

    /// Fail-closed intra-function check: returns `true` iff `self.func` produces at least one
    /// `&[E; N]` / `&mut [E; N]` from a raw pointer (`BorrowView([Deref])` or `Transmute`) and
    /// EVERY such reference only reads/writes elements locally without ever escaping to a call,
    /// return, raw pointer cast, address exposure, or pointer comparison (`ptr_eq` / `addr`).
    pub(super) fn all_array_refs_identity_free(&mut self, arr_ty: TypeId) -> bool {
        let target_arr = self.table.peeled(arr_ty);
        let env = &self.env;
        let idx = self.state.ptr_use_index(env.func, env.table, env.interns);
        if let Some(&cached) = idx.array_refs_identity_free.get(&target_arr) {
            return cached;
        }
        let ok = env.compute_array_refs_identity_free(idx, target_arr);
        idx.array_refs_identity_free.insert(target_arr, ok);
        ok
    }

    /// Per-SSA-value identity-freedom check: returns `true` iff every seed in `seeds` is provably
    /// identity-free, isolating clean windowed array references from unrelated escaping `&[E; N]`
    /// references of the same type elsewhere in the function.
    pub(super) fn array_ref_values_identity_free(&mut self, seeds: &[ValueId]) -> bool {
        let env = &self.env;
        let idx = self.state.ptr_use_index(env.func, env.table, env.interns);
        for &seed in seeds {
            if let Some(&cached) = idx.array_ref_val_identity_free.get(&seed) {
                if !cached {
                    return false;
                }
                continue;
            }
            let ok = env.compute_single_array_ref_identity_free(idx, seed);
            idx.array_ref_val_identity_free.insert(seed, ok);
            if !ok {
                return false;
            }
        }
        !seeds.is_empty()
    }

    /// Matches raw-array-ref SSA seeds produced by `BorrowView { root, path, mutable }` for
    /// `arr_ty`, so `place.rs::borrow_view` checks identity-freedom per SSA value.
    pub(in super::super) fn matching_borrow_array_ref_seeds(
        &mut self,
        arr_ty: TypeId,
        root: &Root,
        path: &[Proj],
        mutable: bool,
    ) -> Option<Vec<ValueId>> {
        let target_arr = self.table.peeled(arr_ty);
        let env = &self.env;
        let idx = self.state.ptr_use_index(env.func, env.table, env.interns);
        let mut matched = Vec::new();
        for seeds in [
            idx.raw_array_refs.get(&target_arr),
            idx.flat_sub_borrows.get(&target_arr),
        ]
        .into_iter()
        .flatten()
        {
            for &seed in seeds {
                if !matched.contains(&seed)
                    && env.def_of(seed).is_some_and(|op| {
                        matches!(
                            &op.kind,
                            OpKind::BorrowView {
                                root: r,
                                path: p,
                                mutable: m,
                            } if r == root && p.as_slice() == path && *m == mutable
                        )
                    })
                {
                    matched.push(seed);
                }
            }
        }
        (!matched.is_empty()).then_some(matched)
    }

    /// Infers the exact raw-array-ref SSA seed(s) consuming `raw` (when `raw` names a unique SSA
    /// identifier) so `raw_to_ref` / `Transmute` sites also check identity-freedom per SSA value.
    pub(super) fn infer_raw_array_ref_seeds(
        &mut self,
        arr_ty: TypeId,
        raw: &Expr,
    ) -> Option<Vec<ValueId>> {
        let Expr::Ident(name) = raw else {
            return None;
        };
        let src_val = self.unique_ssa_ident_value(name)?;
        let target_arr = self.table.peeled(arr_ty);
        let env = &self.env;
        let idx = self.state.ptr_use_index(env.func, env.table, env.interns);
        let seeds = idx.raw_array_refs.get(&target_arr)?;
        let peels_to = |mut cur: ValueId| -> bool {
            for _ in 0..8 {
                if cur == src_val {
                    return true;
                }
                let Some(op) = env.def_of(cur) else {
                    break;
                };
                match &op.kind {
                    OpKind::Copy(u) | OpKind::Move(u) => cur = *u,
                    _ => break,
                }
            }
            cur == src_val
        };
        let matched: Vec<ValueId> = seeds
            .iter()
            .copied()
            .filter(|&seed| {
                env.def_of(seed).is_some_and(|op| match &op.kind {
                    OpKind::BorrowView {
                        root: Root::Value(v),
                        ..
                    } => peels_to(*v),
                    OpKind::Cast { v, .. } => peels_to(*v),
                    OpKind::Intrinsic { args, .. } => args.first().copied().is_some_and(peels_to),
                    _ => false,
                })
            })
            .collect();
        (!matched.is_empty()).then_some(matched)
    }

    /// Infers the unique `OpKind::Aggregate` raw-pointer result `ValueId` matching `(ty, data_val, meta_val)`
    /// so `rvalue.rs::aggregate` can thread `result_val` into `build_fat_for_value`.
    pub(in super::super) fn infer_raw_ptr_aggregate_result(
        &mut self,
        ty: TypeId,
        pointee: TypeId,
        data_val: Option<ValueId>,
        meta_val: Option<ValueId>,
    ) -> Option<ValueId> {
        let peeled_pointee = self.table.peeled(pointee);
        let env = &self.env;
        let idx = self.state.ptr_use_index(env.func, env.table, env.interns);
        let ctors = idx.slice_ctors.get(&peeled_pointee)?;
        let peels_to = |mut cur: ValueId, target: ValueId| -> bool {
            for _ in 0..8 {
                if cur == target {
                    return true;
                }
                let Some(op) = env.def_of(cur) else {
                    break;
                };
                match &op.kind {
                    OpKind::Copy(u) | OpKind::Move(u) => cur = *u,
                    _ => break,
                }
            }
            cur == target
        };
        let mut hit = None;
        for &res in ctors {
            let Some(op) = env.def_of(res) else {
                continue;
            };
            let OpKind::Aggregate {
                ty: agg_ty,
                variant: 0,
                active_field: None,
                fields,
            } = &op.kind
            else {
                continue;
            };
            if *agg_ty != ty || fields.len() != 2 {
                continue;
            }
            if data_val.is_some_and(|dv| !peels_to(fields[0], dv))
                || meta_val.is_some_and(|mv| !peels_to(fields[1], mv))
            {
                continue;
            }
            if hit.is_some() {
                return None;
            }
            hit = Some(res);
        }
        hit
    }
}

impl<'a> LowerEnv<'a> {
    fn compute_chunk_slices_stay_windowed(
        &self,
        index: &PtrUseIndex,
        target_slice: TypeId,
        target_arr: TypeId,
    ) -> bool {
        let Some(slice_seeds) = index.slice_ctors.get(&target_slice) else {
            return false;
        };
        self.compute_chunk_slices_stay_windowed_from(index, slice_seeds.clone(), target_arr)
    }

    fn compute_chunk_slices_stay_windowed_from(
        &self,
        index: &PtrUseIndex,
        slice_seeds: Vec<ValueId>,
        target_arr: TypeId,
    ) -> bool {
        if slice_seeds.is_empty() {
            return false;
        }
        let func = self.func;
        let mut wl = ChunkWindowWorklist::new(slice_seeds);
        while wl.has_work() {
            while let Some((fref, kind)) = wl.field_ref_queue.pop() {
                if !wl.field_ref_seen.insert((fref, kind)) {
                    continue;
                }
                for site in index.uses_of(func, fref) {
                    if !step_chunk_field_ref_use(&site, fref, kind, &mut wl) {
                        return false;
                    }
                }
            }
            while let Some((aref, path, kind)) = wl.agg_ref_queue.pop() {
                if !wl.agg_ref_seen.insert((aref, path.clone(), kind)) {
                    continue;
                }
                for site in index.uses_of(func, aref) {
                    if !step_chunk_agg_ref_use(&site, aref, &path, kind, &mut wl) {
                        return false;
                    }
                }
            }
            while let Some((agg_val, path, kind)) = wl.agg_queue.pop() {
                if !wl.agg_seen.insert((agg_val, path.clone(), kind)) {
                    continue;
                }
                for site in index.uses_of(func, agg_val) {
                    if !self.step_chunk_agg_use(&site, agg_val, &path, kind, &mut wl) {
                        return false;
                    }
                }
            }
            while let Some(s) = wl.slice_queue.pop() {
                if !wl.slice_seen.insert(s) {
                    continue;
                }
                for site in index.uses_of(func, s) {
                    if !self.step_chunk_slice_use(&site, s, target_arr, &mut wl) {
                        return false;
                    }
                }
            }
            while let Some(p) = wl.elem_queue.pop() {
                if !wl.elem_seen.insert(p) {
                    continue;
                }
                for site in index.uses_of(func, p) {
                    if !self.step_chunk_elem_use(&site, p, target_arr, &mut wl) {
                        return false;
                    }
                }
            }
        }
        true
    }

    fn step_chunk_agg_use(
        &self,
        site: &PtrUseSite<'_>,
        agg_val: ValueId,
        path: &[(u32, u32)],
        kind: ChunkTracked,
        wl: &mut ChunkWindowWorklist,
    ) -> bool {
        let Some(&(exp_variant, exp_field)) = path.last() else {
            return false;
        };
        match site {
            PtrUseSite::EdgeArg(param) => {
                wl.agg_queue.push((*param, path.to_vec(), kind));
                true
            }
            PtrUseSite::Escape => false,
            PtrUseSite::Op(op) => match &op.kind {
                OpKind::Copy(_) | OpKind::Move(_) => {
                    let Some(r) = op.result else { return false };
                    wl.agg_queue.push((r, path.to_vec(), kind));
                    true
                }
                OpKind::BorrowView {
                    root: Root::Value(v),
                    path: projs,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(v),
                    path: projs,
                    ..
                } if *v == agg_val => {
                    let Some(r) = op.result else { return false };
                    step_chunk_agg_projs(projs, path, r, kind, wl)
                }
                OpKind::Call {
                    callee: RCallee::Direct { item, .. },
                    args,
                    semantic,
                    ..
                } if !semantic.is_host()
                    && path.len() < CHUNK_MAX_AGG_DEPTH
                    && self.is_core_slice_iter_zip_new(*item, args, op.result) =>
                {
                    let Some(r) = op.result else { return false };
                    for (idx, &a) in args.iter().enumerate() {
                        if a == agg_val {
                            let mut next = path.to_vec();
                            next.push((0, idx as u32));
                            wl.agg_queue.push((r, next, kind));
                        }
                    }
                    true
                }
                OpKind::Aggregate {
                    variant, fields, ..
                } if path.len() < CHUNK_MAX_AGG_DEPTH => {
                    let Some(r) = op.result else { return false };
                    for (idx, &f) in fields.iter().enumerate() {
                        if f == agg_val {
                            let mut next = path.to_vec();
                            next.push((*variant, idx as u32));
                            wl.agg_queue.push((r, next, kind));
                        }
                    }
                    true
                }
                OpKind::Field {
                    base,
                    variant,
                    field,
                } if *base == agg_val => {
                    if variant.is_none_or(|v| v == exp_variant) && *field == exp_field {
                        let Some(r) = op.result else { return false };
                        if path.len() == 1 {
                            wl.push_tracked(r, kind);
                        } else {
                            let mut rest = path.to_vec();
                            rest.pop();
                            wl.agg_queue.push((r, rest, kind));
                        }
                    }
                    true
                }
                OpKind::SetField {
                    base,
                    variant,
                    field,
                    v,
                } if *base == agg_val
                    && *v != agg_val
                    && variant.is_none_or(|dv| dv == exp_variant)
                    && *field != exp_field =>
                {
                    true
                }
                OpKind::Discriminant(_)
                | OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                } => true,
                _ => false,
            },
        }
    }

    fn step_chunk_slice_use(
        &self,
        site: &PtrUseSite<'_>,
        s: ValueId,
        target_arr: TypeId,
        wl: &mut ChunkWindowWorklist,
    ) -> bool {
        let table = self.table;
        let func = self.func;
        match site {
            PtrUseSite::EdgeArg(param) => {
                wl.slice_queue.push(*param);
                true
            }
            PtrUseSite::Escape => false,
            PtrUseSite::Op(op) => match &op.kind {
                OpKind::Copy(_) | OpKind::Move(_) => {
                    let Some(r) = op.result else { return false };
                    wl.slice_queue.push(r);
                    true
                }
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    ..
                } => true,
                OpKind::Intrinsic { name, .. }
                    if self.interns.str(*name) == Some("ptr_metadata") =>
                {
                    true
                }
                OpKind::Cast {
                    kind:
                        CastKind::PtrToPtr
                        | CastKind::PointerCoercion
                        | CastKind::Transmute
                        | CastKind::Subtype,
                    to,
                    ..
                } => {
                    let Some(r) = op.result else { return false };
                    let peeled_to = table.peeled(*to);
                    let Some(tp) = value::pointee_of(table, peeled_to) else {
                        return false;
                    };
                    if is_same_chunk_slice(table, tp, target_arr) {
                        wl.slice_queue.push(r);
                        true
                    } else if value::is_raw(table, peeled_to) && table.peeled(tp) == target_arr {
                        wl.elem_queue.push(r);
                        true
                    } else {
                        false
                    }
                }
                OpKind::Aggregate {
                    ty,
                    variant,
                    active_field,
                    fields,
                } => {
                    let Some(r) = op.result else { return false };
                    let is_transparent_slice = active_field.is_none()
                        && fields.len() == 1
                        && fields[0] == s
                        && !table.crosses_transparent_union(*ty)
                        && value::pointee_of(table, table.peeled(*ty))
                            .is_some_and(|tp| is_same_chunk_slice(table, tp, target_arr));
                    if is_transparent_slice {
                        wl.slice_queue.push(r);
                    } else {
                        for (idx, &f) in fields.iter().enumerate() {
                            if f == s {
                                wl.agg_queue.push((
                                    r,
                                    vec![(*variant, idx as u32)],
                                    ChunkTracked::Slice,
                                ));
                            }
                        }
                    }
                    true
                }
                OpKind::Field { base, .. } if *base == s => {
                    let Some(r) = op.result else { return false };
                    let r_ty = func.values[r].ty;
                    let rt = table.peeled(r_ty);
                    if table.is_zst(rt) {
                        true
                    } else if !table.crosses_transparent_union(r_ty)
                        && value::pointee_of(table, rt)
                            .is_some_and(|tp| is_same_chunk_slice(table, tp, target_arr))
                    {
                        wl.slice_queue.push(r);
                        true
                    } else {
                        false
                    }
                }
                OpKind::RawView {
                    root: Root::Value(v),
                    path,
                    ..
                }
                | OpKind::BorrowView {
                    root: Root::Value(v),
                    path,
                    ..
                } if *v == s && matches!(path.as_slice(), [Proj::Deref]) => {
                    let Some(r) = op.result else { return false };
                    if value::pointee_of(table, func.values[r].ty)
                        .is_some_and(|p| is_same_chunk_slice(table, p, target_arr))
                    {
                        wl.slice_queue.push(r);
                        true
                    } else {
                        false
                    }
                }
                OpKind::Call {
                    callee: RCallee::Direct { item, link_name },
                    semantic: CallSemantic::Ordinary,
                    args,
                    ..
                } => {
                    let callee_str = if let Some(retarget) = self.call_retargets.get(item) {
                        retarget.as_str()
                    } else if let Some(name) = self.interns.str(*link_name) {
                        name
                    } else {
                        return false;
                    };
                    let mask = self.windowed_chunk_slice_param_mask(callee_str);
                    if mask == 0 {
                        return false;
                    }
                    let flat_sig = self.abi_plan().and_then(|abi| abi.call_signature(*item));
                    for (arg_idx, arg) in args.iter().enumerate() {
                        if *arg != s {
                            continue;
                        }
                        if !flat_sig.is_none_or(|sig| sig.is_post_abi_param_unsplit_slice(arg_idx))
                        {
                            return false;
                        }
                        if arg_idx >= 64 || (mask & (1u64 << arg_idx)) == 0 {
                            return false;
                        }
                    }
                    true
                }
                OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                } => true,
                _ => false,
            },
        }
    }

    /// Whether a direct call is authenticated `core::iter::adapters::zip::ZipImpl::new(a, b)` on
    /// two index-based `core::slice::iter::Iter`/`IterMut` structs (whose non-pointer fields are
    /// integers/ZSTs, so `ZipImpl::new` only computes `min(end - pos)` and packs `(a, b)` into
    /// fields `0` and `1` of `Zip<A, B>` without dereferencing or comparing `ptr`).
    fn is_core_slice_iter_zip_new(
        &self,
        item: mires_object::jir::semantic::ItemId,
        args: &[ValueId],
        result: Option<ValueId>,
    ) -> bool {
        if args.len() != 2 {
            return false;
        }
        let Some(res) = result else {
            return false;
        };
        let Some(entry) = self.items.get(&item) else {
            return false;
        };
        if !entry.is_core || !is_core_zip_new_link_name(&entry.name) {
            return false;
        }
        let table = self.table;
        let a_ty = table.peeled(self.func.values[args[0]].ty);
        let b_ty = table.peeled(self.func.values[args[1]].ty);
        let is_index_slice_iter = |ty: TypeId| {
            let Some(desc) = table.get(ty) else {
                return false;
            };
            let name_ok = desc
                .name
                .and_then(|id| self.interns.str(id))
                .is_some_and(|n| {
                    n.starts_with("core::slice::iter::Iter<")
                        || n.starts_with("core::slice::iter::IterMut<")
                });
            if !name_ok {
                return false;
            }
            let TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } = &desc.kind
            else {
                return false;
            };
            fields.len() >= 3
                && fields[1..].iter().all(|f| {
                    let ft = table.peeled(f.ty);
                    table.is_zst(ft) || table.int_info(ft).is_some()
                })
        };
        if !is_index_slice_iter(a_ty) || !is_index_slice_iter(b_ty) {
            return false;
        }
        let ret_ty = table.peeled(self.func.values[res].ty);
        let Some(TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        }) = value::kind(table, ret_ty)
        else {
            return false;
        };
        fields.len() >= 2
            && table.peeled(fields[0].ty) == a_ty
            && table.peeled(fields[1].ty) == b_ty
    }

    fn step_chunk_elem_use(
        &self,
        site: &PtrUseSite<'_>,
        p: ValueId,
        target_arr: TypeId,
        wl: &mut ChunkWindowWorklist,
    ) -> bool {
        let table = self.table;
        let func = self.func;
        match site {
            PtrUseSite::EdgeArg(param) => {
                wl.elem_queue.push(*param);
                true
            }
            PtrUseSite::Escape => false,
            PtrUseSite::Op(op) => match &op.kind {
                OpKind::Copy(_) | OpKind::Move(_) => {
                    let Some(r) = op.result else { return false };
                    wl.elem_queue.push(r);
                    true
                }
                OpKind::Cast {
                    kind:
                        CastKind::PtrToPtr
                        | CastKind::PointerCoercion
                        | CastKind::Transmute
                        | CastKind::Subtype,
                    to,
                    ..
                } => {
                    let Some(r) = op.result else { return false };
                    let peeled_to = table.peeled(*to);
                    let Some(tp) = value::pointee_of(table, peeled_to) else {
                        return false;
                    };
                    if table.peeled(tp) != target_arr {
                        return false;
                    }
                    if value::is_raw(table, peeled_to) {
                        wl.elem_queue.push(r);
                        true
                    } else {
                        matches!(
                            value::kind(table, peeled_to),
                            Some(TypeKind::Reference { .. })
                        )
                    }
                }
                // Transparent 1-field wrapper (`NonNull<[E; N]>`) or multi-field iterator struct.
                OpKind::Aggregate {
                    ty,
                    variant,
                    fields,
                    ..
                } => {
                    let Some(r) = op.result else { return false };
                    let is_transparent_raw = fields.len() == 1
                        && fields[0] == p
                        && value::is_raw(table, table.peeled(*ty))
                        && value::pointee_of(table, table.peeled(*ty))
                            .is_some_and(|tp| table.peeled(tp) == target_arr);
                    if is_transparent_raw {
                        wl.elem_queue.push(r);
                    } else {
                        for (idx, &f) in fields.iter().enumerate() {
                            if f == p {
                                wl.agg_queue.push((
                                    r,
                                    vec![(*variant, idx as u32)],
                                    ChunkTracked::Elem,
                                ));
                            }
                        }
                    }
                    true
                }
                OpKind::Field { base, field: 0, .. } if *base == p => {
                    let Some(r) = op.result else { return false };
                    let rt = table.peeled(func.values[r].ty);
                    if value::is_raw(table, rt)
                        && value::pointee_of(table, rt)
                            .is_some_and(|tp| table.peeled(tp) == target_arr)
                    {
                        wl.elem_queue.push(r);
                        true
                    } else {
                        false
                    }
                }
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l,
                    r,
                    ty,
                } if *l == p
                    && *r != p
                    && value::pointee_of(table, table.peeled(*ty))
                        .is_some_and(|tp| table.peeled(tp) == target_arr) =>
                {
                    let Some(res) = op.result else { return false };
                    wl.elem_queue.push(res);
                    true
                }
                OpKind::Intrinsic { name, args, .. }
                    if matches!(self.interns.str(*name), Some("offset" | "arith_offset"))
                        && args.first() == Some(&p) =>
                {
                    let Some(r) = op.result else { return false };
                    wl.elem_queue.push(r);
                    true
                }
                OpKind::SliceView { ptr, len } if *ptr == p && *len != p => {
                    let Some(r) = op.result else { return false };
                    if value::pointee_of(table, func.values[r].ty)
                        .is_some_and(|rp| is_same_chunk_slice(table, rp, target_arr))
                    {
                        wl.slice_queue.push(r);
                        true
                    } else {
                        false
                    }
                }
                OpKind::Intrinsic { name, args, .. }
                    if self.interns.str(*name) == Some("aggregate_raw_ptr")
                        && args.first() == Some(&p)
                        && args.get(1) != Some(&p) =>
                {
                    let Some(r) = op.result else { return false };
                    if value::pointee_of(table, func.values[r].ty)
                        .is_some_and(|rp| is_same_chunk_slice(table, rp, target_arr))
                    {
                        wl.slice_queue.push(r);
                        true
                    } else {
                        false
                    }
                }
                OpKind::RawView {
                    root: Root::Value(v),
                    path,
                    ..
                } if *v == p && matches!(path.as_slice(), [Proj::Deref]) => {
                    let Some(r) = op.result else { return false };
                    if value::pointee_of(table, func.values[r].ty)
                        .is_some_and(|tp| table.peeled(tp) == target_arr)
                    {
                        wl.elem_queue.push(r);
                        true
                    } else {
                        false
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(v),
                    path,
                    ..
                } if *v == p && matches!(path.as_slice(), [Proj::Deref]) => true,
                OpKind::BorrowView {
                    root: Root::Value(v),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(v),
                    path,
                    ..
                } if *v == p
                    && is_chunk_elem_deref_index_path(
                        table,
                        self.pod_flat,
                        func.values[p].ty,
                        p,
                        path,
                    ) =>
                {
                    true
                }
                OpKind::Deref(v) if *v == p => true,
                OpKind::StoreThrough { ptr, v } if *ptr == p && *v != p => true,
                OpKind::Intrinsic { name, args, .. }
                    if matches!(
                        self.interns.str(*name),
                        Some("read_via_copy" | "volatile_load" | "unaligned_volatile_load")
                    ) && args.first() == Some(&p) =>
                {
                    true
                }
                OpKind::Intrinsic { name, args, .. }
                    if matches!(
                        self.interns.str(*name),
                        Some(
                            "write_via_move"
                                | "volatile_store"
                                | "unaligned_volatile_store"
                                | "nontemporal_store"
                        )
                    ) && args.first() == Some(&p)
                        && args.get(1) != Some(&p) =>
                {
                    true
                }
                OpKind::Binary {
                    op:
                        BinaryOp::Eq
                        | BinaryOp::Ne
                        | BinaryOp::Lt
                        | BinaryOp::Le
                        | BinaryOp::Gt
                        | BinaryOp::Ge,
                    ..
                }
                | OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                } => true,
                _ => false,
            },
        }
    }

    fn compute_array_refs_identity_free(&self, index: &PtrUseIndex, target_arr: TypeId) -> bool {
        let Some(seeds) = index.raw_array_refs.get(&target_arr) else {
            return false;
        };
        self.compute_array_ref_seeds_identity_free(index, seeds)
    }

    fn compute_single_array_ref_identity_free(&self, index: &PtrUseIndex, seed: ValueId) -> bool {
        self.compute_array_ref_seeds_identity_free(index, &[seed])
    }

    fn compute_array_ref_seeds_identity_free(
        &self,
        index: &PtrUseIndex,
        seeds: &[ValueId],
    ) -> bool {
        let func = self.func;
        let table = self.table;
        if seeds.is_empty() {
            return false;
        }
        let mut seen = std::collections::BTreeSet::new();
        let mut queue: Vec<ValueId> = seeds.to_vec();
        while let Some(v) = queue.pop() {
            if !seen.insert(v) {
                continue;
            }
            for site in index.uses_of(func, v) {
                match site {
                    PtrUseSite::EdgeArg(param) => queue.push(param),
                    PtrUseSite::Escape => return false,
                    PtrUseSite::Op(op) => match &op.kind {
                        OpKind::Copy(_) | OpKind::Move(_) | OpKind::Aggregate { .. } => {
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::Field { base, .. } if *base == v => {
                            if let Some(r) = op.result {
                                let r_ty = table.peeled(func.values[r].ty);
                                if !table.is_zst(r_ty)
                                    && !matches!(
                                        value::kind(table, r_ty),
                                        Some(
                                            TypeKind::Integer { .. }
                                                | TypeKind::Float { .. }
                                                | TypeKind::Bool
                                                | TypeKind::Char
                                        )
                                    )
                                {
                                    queue.push(r);
                                }
                            }
                        }
                        OpKind::Discriminant(_) => {}
                        OpKind::Deref(p) if *p == v => {
                            if let Some(r) = op.result {
                                if !is_pure_value_ty(table, self.pod_flat, func.values[r].ty) {
                                    queue.push(r);
                                }
                            }
                        }
                        OpKind::StoreThrough { ptr, v: val } if *ptr == v && *val != v => {}
                        OpKind::SetField { base, v: val, .. } if *base == v && *val != v => {}
                        OpKind::Unary {
                            op: UnaryOp::PtrMetadata,
                            ..
                        } => {}
                        OpKind::Intrinsic { name, .. }
                            if self.interns.str(*name) == Some("ptr_metadata") => {}
                        OpKind::SliceView { ptr, len } if *ptr == v && *len != v => {
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::BorrowView {
                            root: Root::Value(root_v),
                            path,
                            ..
                        }
                        | OpKind::RawView {
                            root: Root::Value(root_v),
                            path,
                            ..
                        } if *root_v == v
                            && path.iter().all(|pr| {
                                matches!(
                                    pr,
                                    Proj::Deref
                                        | Proj::Index(_)
                                        | Proj::ConstantIndex { .. }
                                        | Proj::Subslice { .. }
                                        | Proj::Field { .. }
                                        | Proj::Downcast { .. }
                                )
                            })
                            && !path
                                .iter()
                                .any(|pr| matches!(pr, Proj::Index(iv) if *iv == v)) =>
                        {
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::Binary {
                            op: BinaryOp::Offset,
                            l,
                            r,
                            ..
                        } if *l == v && *r != v => {
                            let Some(res) = op.result else { return false };
                            queue.push(res);
                        }
                        OpKind::Intrinsic { name, args, .. }
                            if matches!(
                                self.interns.str(*name),
                                Some("offset" | "arith_offset")
                            ) && args.first() == Some(&v)
                                && args.get(1) != Some(&v) =>
                        {
                            let Some(res) = op.result else { return false };
                            queue.push(res);
                        }
                        OpKind::Intrinsic {
                            name, types, args, ..
                        } if self.interns.str(*name) == Some("copy_nonoverlapping")
                            && args.len() == 3
                            && args[2] != v
                            && types
                                .first()
                                .is_some_and(|t| is_pure_value_ty(table, self.pod_flat, *t)) => {}
                        OpKind::Intrinsic { name, args, .. }
                            if matches!(
                                self.interns.str(*name),
                                Some(
                                    "write_via_move"
                                        | "volatile_store"
                                        | "unaligned_volatile_store"
                                        | "nontemporal_store"
                                )
                            ) && args.first() == Some(&v)
                                && args.get(1) != Some(&v) => {}
                        OpKind::Intrinsic { name, args, .. }
                            if matches!(
                                self.interns.str(*name),
                                Some("read_via_copy" | "volatile_load" | "unaligned_volatile_load")
                            ) && args.first() == Some(&v)
                                && op.result.is_none_or(|r| {
                                    is_pure_value_ty(table, self.pod_flat, func.values[r].ty)
                                }) => {}
                        OpKind::Cast {
                            kind:
                                CastKind::PointerCoercion
                                | CastKind::PtrToPtr
                                | CastKind::Transmute
                                | CastKind::Subtype,
                            from,
                            to,
                            ..
                        } if same_scalar_ptr_family(table, self.pod_flat, *from, *to) => {
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::Cast {
                            kind: CastKind::Subtype,
                            ..
                        } => {
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::Cast {
                            kind: CastKind::PointerCoercion,
                            to,
                            ..
                        } if matches!(
                            value::kind(table, table.peeled(*to)),
                            Some(TypeKind::Reference { .. })
                        ) =>
                        {
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        } => {}
                        OpKind::Call {
                            callee: RCallee::Direct { item, link_name },
                            semantic,
                            args,
                            ..
                        } if !semantic.is_host() => {
                            let Some(heap) = self.heap else {
                                return false;
                            };
                            // `identity_free_array_params` is keyed by pre-ABI canonical names and
                            // indexed by pre-ABI parameter positions. Resolve private `abi_flat`
                            // clones back to their source name and translate post-ABI argument
                            // indices via `FlatSig::pre_abi_param_index` (failing closed when an
                            // ABI-rewritten parameter has no single pre-ABI index).
                            let primary = match self.call_retargets.get(item) {
                                Some(retarget) => retarget.as_str(),
                                None => match self.interns.str(*link_name) {
                                    Some(name) => name,
                                    None => return false,
                                },
                            };
                            let mask = heap
                                .identity_free_array_params
                                .get(primary)
                                .copied()
                                .or_else(|| {
                                    let source = self.abi_plan()?.clones().get(primary)?;
                                    heap.identity_free_array_params.get(source).copied()
                                });
                            let Some(mask) = mask else {
                                return false;
                            };
                            let flat_sig =
                                self.abi_plan().and_then(|abi| abi.call_signature(*item));
                            for (arg_idx, arg) in args.iter().enumerate() {
                                if *arg != v {
                                    continue;
                                }
                                let Some(pre_idx) = (match flat_sig {
                                    Some(sig) => sig.pre_abi_param_index(arg_idx),
                                    None => Some(arg_idx),
                                }) else {
                                    return false;
                                };
                                if pre_idx >= 64 || (mask & (1u64 << pre_idx)) == 0 {
                                    return false;
                                }
                            }
                        }
                        _ => return false,
                    },
                }
            }
        }
        true
    }
}

const CHUNK_MAX_AGG_DEPTH: usize = 4;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum ChunkTracked {
    Slice,
    Elem,
}

type ChunkAggEntry = (ValueId, Vec<(u32, u32)>, ChunkTracked);

struct ChunkWindowWorklist {
    slice_seen: std::collections::BTreeSet<ValueId>,
    elem_seen: std::collections::BTreeSet<ValueId>,
    slice_queue: Vec<ValueId>,
    elem_queue: Vec<ValueId>,
    agg_queue: Vec<ChunkAggEntry>,
    agg_seen: std::collections::BTreeSet<ChunkAggEntry>,
    agg_ref_queue: Vec<ChunkAggEntry>,
    agg_ref_seen: std::collections::BTreeSet<ChunkAggEntry>,
    field_ref_queue: Vec<(ValueId, ChunkTracked)>,
    field_ref_seen: std::collections::BTreeSet<(ValueId, ChunkTracked)>,
}

impl ChunkWindowWorklist {
    fn new(slice_seeds: Vec<ValueId>) -> Self {
        Self {
            slice_seen: std::collections::BTreeSet::new(),
            elem_seen: std::collections::BTreeSet::new(),
            slice_queue: slice_seeds,
            elem_queue: Vec::new(),
            agg_queue: Vec::new(),
            agg_seen: std::collections::BTreeSet::new(),
            agg_ref_queue: Vec::new(),
            agg_ref_seen: std::collections::BTreeSet::new(),
            field_ref_queue: Vec::new(),
            field_ref_seen: std::collections::BTreeSet::new(),
        }
    }

    fn has_work(&self) -> bool {
        !self.slice_queue.is_empty()
            || !self.elem_queue.is_empty()
            || !self.agg_queue.is_empty()
            || !self.agg_ref_queue.is_empty()
            || !self.field_ref_queue.is_empty()
    }

    fn push_tracked(&mut self, value: ValueId, kind: ChunkTracked) {
        match kind {
            ChunkTracked::Slice => self.slice_queue.push(value),
            ChunkTracked::Elem => self.elem_queue.push(value),
        }
    }
}

fn step_chunk_agg_projs(
    projs: &[Proj],
    path: &[(u32, u32)],
    result: ValueId,
    kind: ChunkTracked,
    wl: &mut ChunkWindowWorklist,
) -> bool {
    let mut rem = path.to_vec();
    let mut cur_variant: Option<u32> = None;
    for proj in projs {
        match proj {
            Proj::Downcast { variant: dv } => {
                cur_variant = Some(*dv);
            }
            Proj::Field { field, .. } => {
                let Some(&(exp_var, exp_field)) = rem.last() else {
                    return false;
                };
                let var_ok = cur_variant.is_none_or(|dv| dv == exp_var);
                cur_variant = None;
                if var_ok && *field == exp_field {
                    rem.pop();
                } else {
                    return true;
                }
            }
            _ => return false,
        }
    }
    if rem.is_empty() {
        wl.field_ref_queue.push((result, kind));
    } else {
        wl.agg_ref_queue.push((result, rem, kind));
    }
    true
}

fn step_chunk_field_ref_use(
    site: &PtrUseSite<'_>,
    fref: ValueId,
    kind: ChunkTracked,
    wl: &mut ChunkWindowWorklist,
) -> bool {
    match site {
        PtrUseSite::EdgeArg(param) => {
            wl.field_ref_queue.push((*param, kind));
            true
        }
        PtrUseSite::Escape => false,
        PtrUseSite::Op(op) => match &op.kind {
            OpKind::Copy(_) | OpKind::Move(_) => {
                let Some(r) = op.result else { return false };
                wl.field_ref_queue.push((r, kind));
                true
            }
            OpKind::BorrowView {
                root: Root::Value(v),
                path,
                ..
            }
            | OpKind::RawView {
                root: Root::Value(v),
                path,
                ..
            } if *v == fref && matches!(path.as_slice(), [Proj::Deref]) => {
                let Some(r) = op.result else { return false };
                wl.field_ref_queue.push((r, kind));
                true
            }
            OpKind::Deref(v) if *v == fref => {
                let Some(r) = op.result else { return false };
                wl.push_tracked(r, kind);
                true
            }
            OpKind::Drop {
                glue: DropGlue::None,
                ..
            } => true,
            _ => false,
        },
    }
}

fn step_chunk_agg_ref_use(
    site: &PtrUseSite<'_>,
    aref: ValueId,
    path: &[(u32, u32)],
    kind: ChunkTracked,
    wl: &mut ChunkWindowWorklist,
) -> bool {
    match site {
        PtrUseSite::EdgeArg(param) => {
            wl.agg_ref_queue.push((*param, path.to_vec(), kind));
            true
        }
        PtrUseSite::Escape => false,
        PtrUseSite::Op(op) => match &op.kind {
            OpKind::Copy(_) | OpKind::Move(_) => {
                let Some(r) = op.result else { return false };
                wl.agg_ref_queue.push((r, path.to_vec(), kind));
                true
            }
            OpKind::Deref(v) if *v == aref => {
                let Some(r) = op.result else { return false };
                wl.agg_queue.push((r, path.to_vec(), kind));
                true
            }
            OpKind::BorrowView {
                root: Root::Value(v),
                path: projs,
                ..
            }
            | OpKind::RawView {
                root: Root::Value(v),
                path: projs,
                ..
            } if *v == aref && matches!(projs.first(), Some(Proj::Deref)) => {
                let Some(r) = op.result else { return false };
                step_chunk_agg_projs(&projs[1..], path, r, kind, wl)
            }
            OpKind::Drop {
                glue: DropGlue::None,
                ..
            } => true,
            _ => false,
        },
    }
}

fn is_core_zip_new_link_name(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("core$iter$adapters$zip$") else {
        return false;
    };
    let head = match rest.rsplit_once("$h") {
        Some((h, hash)) if hash.len() == 16 && hash.bytes().all(|b| b.is_ascii_hexdigit()) => h,
        _ => rest,
    };
    if head == "Zip$new" {
        return true;
    }
    let Some(mid) = head.strip_prefix("impl_") else {
        return false;
    };
    let Some(digits) = mid.strip_suffix("_new") else {
        return false;
    };
    !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
}

fn is_pure_value_ty(
    table: &TypeTable,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    ty: TypeId,
) -> bool {
    let peeled = table.peeled(ty);
    if table.is_zst(peeled) {
        return true;
    }
    if let Some((element, _)) =
        crate::plan::pod_flat::PodFlatPlan::flat_array_shape(table, pod_flat, peeled)
    {
        return is_pure_value_ty(table, pod_flat, element);
    }
    matches!(
        value::kind(table, peeled),
        Some(TypeKind::Integer { .. } | TypeKind::Float { .. } | TypeKind::Bool | TypeKind::Char)
    )
}

fn ptr_elem_family(
    table: &TypeTable,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    ty: TypeId,
) -> Option<TypeId> {
    let peeled = table.peeled(ty);
    let pointee = value::pointee_of(table, peeled)?;
    let p = table.peeled(pointee);
    if let Some((element, _)) =
        crate::plan::pod_flat::PodFlatPlan::flat_array_shape(table, pod_flat, p)
    {
        let e = table.peeled(element);
        return is_pure_value_ty(table, pod_flat, e).then_some(e);
    }
    match value::kind(table, p) {
        Some(TypeKind::Slice(element)) => {
            let e = table.peeled(*element);
            is_pure_value_ty(table, pod_flat, e).then_some(e)
        }
        _ => is_pure_value_ty(table, pod_flat, p).then_some(p),
    }
}

fn same_scalar_ptr_family(
    table: &TypeTable,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    from: TypeId,
    to: TypeId,
) -> bool {
    matches!(
        (
            ptr_elem_family(table, pod_flat, from),
            ptr_elem_family(table, pod_flat, to),
        ),
        (Some(a), Some(b)) if a == b
    )
}

/// True iff `pointee` is a slice `[T]` whose peeled element type equals `target_arr` (handling
/// transparent newtype wrappers such as `Array<u8, N>` around `[u8; N]`).
fn is_same_chunk_slice(table: &TypeTable, pointee: TypeId, target_arr: TypeId) -> bool {
    matches!(
        value::kind(table, table.peeled(pointee)),
        Some(TypeKind::Slice(el)) if table.peeled(*el) == target_arr
    )
}

/// True iff `path` on a `*const/mut [E; N]` (or `*const/mut PodFlat`) window slot `p` is
/// `[Deref, (transparent | PodFlat non-ZST Field)*, Index(idx) | ConstantIndex]` (or ends at a
/// `PodFlat` field), which `place.rs` lowers through `$w`-aware `unwindow_element` / `FlatSub`.
fn is_chunk_elem_deref_index_path(
    table: &TypeTable,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    ptr_ty: TypeId,
    p: ValueId,
    path: &[Proj],
) -> bool {
    let Some((Proj::Deref, rest)) = path.split_first() else {
        return false;
    };
    let Some(mut cur_ty) = value::pointee_of(table, table.peeled(ptr_ty)) else {
        return false;
    };
    if rest.is_empty() {
        return false;
    }
    let mut saw_pod_flat = false;
    for (i, proj) in rest.iter().enumerate() {
        let is_last = i + 1 == rest.len();
        match proj {
            Proj::Field { field, ty } => {
                if table.is_zst(*ty) {
                    return false;
                }
                if table
                    .field(cur_ty, None, *field)
                    .is_some_and(|f| f.key == FieldKey::Transparent)
                {
                    cur_ty = *ty;
                } else if pod_flat.is_some_and(|pf| pf.get(table, cur_ty).is_some()) {
                    saw_pod_flat = true;
                    cur_ty = *ty;
                } else {
                    return false;
                }
            }
            Proj::Index(idx) if is_last && *idx != p => return true,
            Proj::ConstantIndex { .. } if is_last => return true,
            _ => return false,
        }
    }
    saw_pod_flat
}

#[cfg(test)]
mod tests {
    use super::*;
    use mires_jir_ssa::repr::{BlockTarget, FuncBuilder, RTerm, SwitchCase};
    use mires_object::item::JsName;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::OriginId;
    use mires_object::jir::semantic::{AbiSignature, ConstTree, DefinitionId, ItemId, Signature};
    use mires_object::jir::summary::ItemSummary;
    use mires_object::jir::types::{
        AdtKind, AdtMeta, FieldDescriptor, IntFacts, IntWidth, JsFacts, LayoutFacts, TypeDescriptor,
    };
    use mires_object::opts::Opts;

    const NO_ORIGIN: OriginId = OriginId(0);

    fn mk_desc(id: u128, kind: TypeKind, size: u64, is_indirect: bool) -> TypeDescriptor {
        let tid = TypeId(id);
        let int = match kind {
            TypeKind::Integer { signed, width } => Some(IntFacts { signed, width }),
            _ => None,
        };
        TypeDescriptor {
            id: tid,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.max(1)).unwrap()),
            js: JsFacts {
                int,
                is_indirect,
                needs_clone: is_indirect,
                peeled: tid,
                transparent: None,
                crosses_transparent_union: false,
                enum_repr: None,
                unsized_tail: None,
                byte_element: false,
                pointer_form: None,
                fields: Vec::new(),
            },
        }
    }

    struct ChunkTestTypes {
        interns: Interns,
        usize_ty: TypeId,
        bool_ty: TypeId,
        unit_ty: TypeId,
        arr_ty: TypeId,
        ref_slice_ty: TypeId,
        raw_slice_ty: TypeId,
        raw_arr_ty: TypeId,
        ref_arr_ty: TypeId,
        iter_ty: TypeId,
        other_ty: TypeId,
    }

    fn mk_chunk_test_types() -> ChunkTestTypes {
        let mut interns = Interns::new();
        let u8_ty = TypeId(1);
        let usize_ty = TypeId(2);
        let bool_ty = TypeId(3);
        let unit_ty = TypeId(4);
        let arr_ty = TypeId(5);
        let slice_ty = TypeId(6);
        let ref_slice_ty = TypeId(7);
        let raw_slice_ty = TypeId(8);
        let raw_arr_ty = TypeId(9);
        let ref_arr_ty = TypeId(10);
        let iter_ty = TypeId(11);
        let other_ty = TypeId(12);

        let f_ptr = interns.intern_str("ptr");
        let f_pos = interns.intern_str("pos");
        let f_len = interns.intern_str("len");
        let iter_name = interns.intern_str("Iter");
        let iter_fields = vec![
            FieldDescriptor {
                key: FieldKey::Name(f_ptr),
                ty: raw_arr_ty,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(f_pos),
                ty: usize_ty,
                offset: 4,
            },
            FieldDescriptor {
                key: FieldKey::Name(f_len),
                ty: usize_ty,
                offset: 8,
            },
        ];
        let mut iter_desc = mk_desc(
            11,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 100,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: iter_name,
                    fields: iter_fields.clone(),
                },
                meta: AdtMeta::default(),
            },
            12,
            true,
        );
        iter_desc.js.fields = iter_fields;

        let other_name = interns.intern_str("Other");
        let f_slot = interns.intern_str("slot");
        let other_fields = vec![FieldDescriptor {
            key: FieldKey::Name(f_slot),
            ty: iter_ty,
            offset: 0,
        }];
        let mut other_desc = mk_desc(
            12,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 101,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: other_name,
                    fields: other_fields.clone(),
                },
                meta: AdtMeta::default(),
            },
            12,
            true,
        );
        other_desc.js.fields = other_fields;

        for desc in [
            mk_desc(
                1,
                TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W8,
                },
                1,
                false,
            ),
            mk_desc(
                2,
                TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                },
                4,
                false,
            ),
            mk_desc(3, TypeKind::Bool, 1, false),
            mk_desc(4, TypeKind::Tuple(Vec::new()), 0, false),
            mk_desc(
                5,
                TypeKind::Array {
                    element: u8_ty,
                    length: 64,
                },
                64,
                true,
            ),
            mk_desc(6, TypeKind::Slice(arr_ty), 0, true),
            mk_desc(
                7,
                TypeKind::Reference {
                    pointee: slice_ty,
                    mutable: false,
                },
                8,
                false,
            ),
            mk_desc(
                8,
                TypeKind::RawPointer {
                    pointee: slice_ty,
                    mutable: false,
                },
                8,
                false,
            ),
            mk_desc(
                9,
                TypeKind::RawPointer {
                    pointee: arr_ty,
                    mutable: false,
                },
                4,
                false,
            ),
            mk_desc(
                10,
                TypeKind::Reference {
                    pointee: arr_ty,
                    mutable: false,
                },
                4,
                false,
            ),
            iter_desc,
            other_desc,
        ] {
            interns.intern_type(desc);
        }

        ChunkTestTypes {
            interns,
            usize_ty,
            bool_ty,
            unit_ty,
            arr_ty,
            ref_slice_ty,
            raw_slice_ty,
            raw_arr_ty,
            ref_arr_ty,
            iter_ty,
            other_ty,
        }
    }

    #[derive(Clone, Copy)]
    enum SetFieldMode {
        SiblingPosUpdate,
        OverwriteTrackedField,
        EscapeIntoOtherSetField,
    }

    fn run_chunk_setfield_check(t: &ChunkTestTypes, mode: SetFieldMode) -> bool {
        let item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 1,
            },
            instantiation: 0,
        };
        let args = match mode {
            SetFieldMode::EscapeIntoOtherSetField => vec![t.raw_arr_ty, t.usize_ty, t.other_ty],
            _ => vec![t.raw_arr_ty, t.usize_ty],
        };
        let sig = Signature {
            arguments: args.clone(),
            result: t.unit_ty,
            abi: AbiSignature {
                parameters: args.len() as u16,
                ..AbiSignature::default()
            },
        };
        let mut b = FuncBuilder::new(item, sig);
        let data_p = b.param(t.raw_arr_ty, NO_ORIGIN);
        let len_p = b.param(t.usize_ty, NO_ORIGIN);
        let other_p = matches!(mode, SetFieldMode::EscapeIntoOtherSetField)
            .then(|| b.param(t.other_ty, NO_ORIGIN));

        let chunk_raw = b.op(
            FuncBuilder::ENTRY,
            OpKind::SliceView {
                ptr: data_p,
                len: len_p,
            },
            t.raw_slice_ty,
            NO_ORIGIN,
        );
        let chunk_ref = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(chunk_raw),
                path: vec![Proj::Deref],
                mutable: false,
            },
            t.ref_slice_ty,
            NO_ORIGIN,
        );
        let elem_raw = b.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: chunk_ref,
                from: t.ref_slice_ty,
                to: t.raw_arr_ty,
            },
            t.raw_arr_ty,
            NO_ORIGIN,
        );
        let zero = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
            t.usize_ty,
            NO_ORIGIN,
        );
        let iter_agg = b.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: t.iter_ty,
                variant: 0,
                active_field: None,
                fields: vec![elem_raw, zero, len_p],
            },
            t.iter_ty,
            NO_ORIGIN,
        );
        let bb_head = b.block();
        let bb_body = b.block();
        let bb_exit = b.block();
        b.terminate(FuncBuilder::ENTRY, RTerm::Goto(BlockTarget::bare(bb_head)));

        let pos = b.op(
            bb_head,
            OpKind::Field {
                base: iter_agg,
                variant: None,
                field: 1,
            },
            t.usize_ty,
            NO_ORIGIN,
        );
        let end = b.op(
            bb_head,
            OpKind::Field {
                base: iter_agg,
                variant: None,
                field: 2,
            },
            t.usize_ty,
            NO_ORIGIN,
        );
        let done = b.op(
            bb_head,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: pos,
                r: end,
                ty: t.usize_ty,
            },
            t.bool_ty,
            NO_ORIGIN,
        );
        b.terminate(
            bb_head,
            RTerm::Switch {
                scrut: done,
                scrut_ty: t.bool_ty,
                cases: vec![SwitchCase::bare(0, bb_body)],
                default: BlockTarget::bare(bb_exit),
            },
        );
        b.terminate(bb_exit, RTerm::Return(None));

        let one = b.op(
            bb_body,
            OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
            t.usize_ty,
            NO_ORIGIN,
        );
        let next_pos = b.op(
            bb_body,
            OpKind::Binary {
                op: BinaryOp::AddUnchecked,
                l: pos,
                r: one,
                ty: t.usize_ty,
            },
            t.usize_ty,
            NO_ORIGIN,
        );
        match mode {
            SetFieldMode::SiblingPosUpdate => {
                b.effect(
                    bb_body,
                    OpKind::SetField {
                        base: iter_agg,
                        variant: None,
                        field: 1,
                        v: next_pos,
                    },
                    NO_ORIGIN,
                );
            }
            SetFieldMode::OverwriteTrackedField => {
                b.effect(
                    bb_body,
                    OpKind::SetField {
                        base: iter_agg,
                        variant: None,
                        field: 0,
                        v: elem_raw,
                    },
                    NO_ORIGIN,
                );
            }
            SetFieldMode::EscapeIntoOtherSetField => {
                b.effect(
                    bb_body,
                    OpKind::SetField {
                        base: other_p.unwrap(),
                        variant: None,
                        field: 0,
                        v: iter_agg,
                    },
                    NO_ORIGIN,
                );
            }
        }
        let ptr = b.op(
            bb_body,
            OpKind::Field {
                base: iter_agg,
                variant: None,
                field: 0,
            },
            t.raw_arr_ty,
            NO_ORIGIN,
        );
        let elem_ptr = b.op(
            bb_body,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l: ptr,
                r: pos,
                ty: t.raw_arr_ty,
            },
            t.raw_arr_ty,
            NO_ORIGIN,
        );
        let _elem_ref = b.op(
            bb_body,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: elem_ptr,
                from: t.raw_arr_ty,
                to: t.ref_arr_ty,
            },
            t.ref_arr_ty,
            NO_ORIGIN,
        );
        b.terminate(bb_body, RTerm::Goto(BlockTarget::bare(bb_head)));

        let func = b.finish();
        let opts = Opts::default();
        let plan = crate::lower::fuse::plan(&func, None, &t.interns.types, &t.interns, &opts);
        let summary = ItemSummary::synthetic_available(JsName::from("test_chunk"), None);
        let mut cx = JsCx::new(
            &func,
            &plan,
            &t.interns.types,
            &t.interns,
            &opts,
            &summary,
            None,
        );
        cx.chunk_slice_stays_windowed(chunk_raw, t.arr_ty)
    }

    #[test]
    fn chunk_slice_stays_windowed_allows_sibling_setfield_and_fails_closed_on_tracked_field() {
        let t = mk_chunk_test_types();
        assert!(
            run_chunk_setfield_check(&t, SetFieldMode::SiblingPosUpdate),
            "SetField on sibling iter.pos must keep chunk slice windowed"
        );
        assert!(
            !run_chunk_setfield_check(&t, SetFieldMode::OverwriteTrackedField),
            "SetField overwriting tracked ptr field must fail closed"
        );
        assert!(
            !run_chunk_setfield_check(&t, SetFieldMode::EscapeIntoOtherSetField),
            "SetField storing tracked aggregate into another object must fail closed"
        );
    }

    #[test]
    fn array_ref_identity_free_maps_post_abi_arg_indices_and_fails_closed() {
        use crate::analysis::heap::HeapPlan;
        use crate::lower::js::ProgramPlans;
        use crate::lower::ActiveAbi;
        use crate::plan::abi_flat::{
            AbiPlan, FlatParam, FlatParamKind, FlatReturnMode, FlatSig, ParamAccess,
            ScalarRefAccess,
        };
        use mires_object::jir::origin::CallerLocation;

        let mut t = mk_chunk_test_types();
        let callee_link = t.interns.intern_str("flat_callee");
        let caller_item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 200,
            },
            instantiation: 0,
        };
        let callee_item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 201,
            },
            instantiation: 0,
        };

        // Post-ABI caller passes `(a: usize, b: usize, arr_ref: &[u8; 64])` to `flat_callee`:
        // pre-ABI param 0 was a 2-field by-value aggregate (expanded to post-ABI args 0, 1),
        // shifting pre-ABI param 1 (`arr_ref`) to post-ABI `arg_idx = 2`.
        let caller_args = vec![t.usize_ty, t.usize_ty, t.raw_arr_ty];
        let caller_sig = Signature {
            arguments: caller_args.clone(),
            result: t.unit_ty,
            abi: AbiSignature {
                parameters: caller_args.len() as u16,
                ..AbiSignature::default()
            },
        };
        let mut fb = FuncBuilder::new(caller_item, caller_sig);
        let lane0 = fb.param(t.usize_ty, NO_ORIGIN);
        let lane1 = fb.param(t.usize_ty, NO_ORIGIN);
        let raw_arr = fb.param(t.raw_arr_ty, NO_ORIGIN);
        let arr_ref = fb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(raw_arr),
                path: vec![Proj::Deref],
                mutable: false,
            },
            t.ref_arr_ty,
            NO_ORIGIN,
        );
        fb.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: callee_item,
                    link_name: callee_link,
                },
                args: vec![lane0, lane1, arr_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            NO_ORIGIN,
        );
        fb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let func = fb.finish();

        let opts = Opts::default();
        let plan = crate::lower::fuse::plan(&func, None, &t.interns.types, &t.interns, &opts);
        let summary = ItemSummary::synthetic_available(JsName::from("caller"), None);

        let check = |sig: FlatSig, mask: u64| -> bool {
            let mut heap = HeapPlan::default();
            heap.identity_free_array_params
                .insert(JsName::from("flat_callee"), mask);
            let abi = AbiPlan::for_target_test(callee_item, JsName::from("flat_callee"), sig);
            let plans = ProgramPlans {
                active_abi: Some(ActiveAbi::new(&abi)),
                heap: Some(&heap),
                ..ProgramPlans::default()
            };
            let mut cx = JsCx::with_plans(
                &func,
                &plan,
                &t.interns.types,
                &t.interns,
                &opts,
                &summary,
                plans,
            );
            cx.all_array_refs_identity_free(t.arr_ty)
        };

        let shifted_sig = FlatSig::from_parts(
            vec![
                Some(FlatParam {
                    ty: t.iter_ty,
                    kind: FlatParamKind::Aggregate {
                        field_tys: vec![t.usize_ty, t.usize_ty],
                        passed: vec![0, 1],
                        access: ParamAccess::ByValue,
                    },
                }),
                None,
            ],
            FlatReturnMode::Canonical,
        );

        // Pre-ABI bit 1 set -> post-ABI `arg_idx = 2` maps to pre-ABI index 1 -> accepted.
        assert!(
            check(shifted_sig.clone(), 1u64 << 1),
            "post-ABI shifted arg_idx 2 must map to pre-ABI param 1 in identity_free_array_params"
        );
        // Only pre-ABI bit 2 set (bit 1 clear) -> post-ABI `arg_idx = 2` maps to pre-ABI 1 -> rejected!
        assert!(
            !check(shifted_sig, 1u64 << 2),
            "post-ABI arg_idx 2 must NOT read unshifted bit 2 when pre-ABI param 1 is not identity-free"
        );

        // ABI-rewritten parameter with no single pre-ABI index (`ScalarRef`) must fail closed
        // even when all mask bits are set.
        let unmapped_sig = FlatSig::from_parts(
            vec![
                Some(FlatParam {
                    ty: t.iter_ty,
                    kind: FlatParamKind::Aggregate {
                        field_tys: vec![t.usize_ty, t.usize_ty],
                        passed: vec![0, 1],
                        access: ParamAccess::ByValue,
                    },
                }),
                Some(FlatParam {
                    ty: t.ref_arr_ty,
                    kind: FlatParamKind::ScalarRef {
                        access: ScalarRefAccess::Shared,
                    },
                }),
            ],
            FlatReturnMode::Canonical,
        );
        assert!(
            !check(unmapped_sig, u64::MAX),
            "ABI-rewritten param with no pre-ABI index must fail closed"
        );
    }
}
