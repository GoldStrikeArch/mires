//! Slot/slice AST literal parsing, windowed chunk-slice analysis, and identity-free array-ref
//! escape analysis over [`PtrUseIndex`].

use mires_jir_ssa::repr::{OpKind, Proj, RCallee, Root, ValueId};
use mires_jsast::jsast::{self, Expr};
use mires_jsast::ptr::{self, BUF, LEN, OFF};
use rcgjs_object::jir::semantic::{BinaryOp, CallSemantic, CastKind, DropGlue, UnaryOp};
use rcgjs_object::jir::types::{AdtKind, FieldKey, TypeId, TypeKind, TypeTable};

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
                    variant, fields, ..
                } => {
                    let Some(r) = op.result else { return false };
                    for (idx, &f) in fields.iter().enumerate() {
                        if f == s {
                            wl.agg_queue.push((
                                r,
                                vec![(*variant, idx as u32)],
                                ChunkTracked::Slice,
                            ));
                        }
                    }
                    true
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
                    let orig_param_idx = |arg_idx: usize| -> Option<usize> {
                        let Some(sig) = flat_sig else {
                            return Some(arg_idx);
                        };
                        let mut cursor = 0usize;
                        for (orig_idx, param) in sig.params.iter().enumerate() {
                            match param {
                                None => {
                                    if cursor == arg_idx {
                                        return Some(orig_idx);
                                    }
                                    cursor += 1;
                                }
                                Some(flat) => {
                                    let arity = flat.jir_param_arity();
                                    if arg_idx < cursor + arity {
                                        return None;
                                    }
                                    cursor += arity;
                                }
                            }
                        }
                        None
                    };
                    for (arg_idx, arg) in args.iter().enumerate() {
                        if *arg != s {
                            continue;
                        }
                        let Some(orig_idx) = orig_param_idx(arg_idx) else {
                            return false;
                        };
                        if orig_idx >= 64 || (mask & (1u64 << orig_idx)) == 0 {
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
        item: rcgjs_object::jir::semantic::ItemId,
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
                    && is_chunk_elem_deref_index_path(table, func.values[p].ty, p, path) =>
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
        let func = self.func;
        let table = self.table;
        let Some(seeds) = index.raw_array_refs.get(&target_arr) else {
            return false;
        };
        let mut seen = std::collections::BTreeSet::new();
        let mut queue = seeds.clone();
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
                                if !is_pure_value_ty(table, func.values[r].ty) {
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
                            && types.first().is_some_and(|t| is_pure_value_ty(table, *t)) => {}
                        OpKind::Cast {
                            kind:
                                CastKind::PointerCoercion
                                | CastKind::PtrToPtr
                                | CastKind::Transmute
                                | CastKind::Subtype,
                            from,
                            to,
                            ..
                        } if same_scalar_ptr_family(table, *from, *to) => {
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
                            callee: RCallee::Direct { link_name, .. },
                            semantic,
                            args,
                            ..
                        } if !semantic.is_host() => {
                            let Some(callee_str) = self.interns.str(*link_name) else {
                                return false;
                            };
                            let Some(&mask) = self
                                .heap
                                .and_then(|h| h.identity_free_array_params.get(callee_str))
                            else {
                                return false;
                            };
                            for (arg_idx, arg) in args.iter().enumerate() {
                                if *arg == v && (arg_idx >= 64 || (mask & (1u64 << arg_idx)) == 0) {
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

fn is_pure_value_ty(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    if table.is_zst(peeled) {
        return true;
    }
    match value::kind(table, peeled) {
        Some(
            TypeKind::Integer { .. } | TypeKind::Float { .. } | TypeKind::Bool | TypeKind::Char,
        ) => true,
        Some(TypeKind::Array { element, .. }) => is_pure_value_ty(table, *element),
        _ => false,
    }
}

fn ptr_elem_family(table: &TypeTable, ty: TypeId) -> Option<TypeId> {
    let peeled = table.peeled(ty);
    let pointee = value::pointee_of(table, peeled)?;
    let p = table.peeled(pointee);
    match value::kind(table, p) {
        Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => {
            let e = table.peeled(*element);
            is_pure_value_ty(table, e).then_some(e)
        }
        _ => is_pure_value_ty(table, p).then_some(p),
    }
}

fn same_scalar_ptr_family(table: &TypeTable, from: TypeId, to: TypeId) -> bool {
    matches!(
        (ptr_elem_family(table, from), ptr_elem_family(table, to)),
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

/// True iff `path` on a `*const/mut [E; N]` window slot `p` is `[Deref, (transparent non-ZST Field)*,
/// Index(idx) | ConstantIndex]`, which `place.rs` lowers through `$w`-aware `unwindow_element`.
fn is_chunk_elem_deref_index_path(
    table: &TypeTable,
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
    let Some((last, mid)) = rest.split_last() else {
        return false;
    };
    let last_is_index = match last {
        Proj::Index(idx) => *idx != p,
        Proj::ConstantIndex { .. } => true,
        _ => false,
    };
    if !last_is_index {
        return false;
    }
    for proj in mid {
        let Proj::Field { field, ty } = *proj else {
            return false;
        };
        if !table
            .field(cur_ty, None, field)
            .is_some_and(|f| f.key == FieldKey::Transparent)
            || table.is_zst(ty)
        {
            return false;
        }
        cur_ty = ty;
    }
    true
}
