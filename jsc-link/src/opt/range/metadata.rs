//! Slice/array metadata length bounds, constant array element bounds, and affine peeling.

use crate::analysis::arena::ProgramBoundsFacts;
use crate::jir::interns::Interns;
use crate::jir::repr::{Func, OpKind, Proj, RBlockId, RCallee, Root, ValueId};
use crate::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, ConstTree, GlobalReference, StandardOperation, TypeId,
};
use crate::jir::types::{AdtKind, TypeKind};
use crate::jir::TypeTable;

use super::super::cfg::mask;
use super::gvn::LenOrigin;
use super::iv::{width_max, Iv};
use super::{Analysis, RangeInputs};

impl Analysis {
    /// Computes `[min, max]` over all elements when `ptr` indexes a constant or immutable-static
    /// scalar array/slice.
    pub(super) fn const_array_element_interval(
        &self,
        func: &Func,
        arena_facts: Option<&ProgramBoundsFacts>,
        ptr: ValueId,
        max: u128,
    ) -> Option<Iv> {
        let (root_val, path) = match self.def_kind(func, self.canon(ptr))? {
            OpKind::BorrowView {
                root: Root::Value(v),
                path,
                ..
            }
            | OpKind::RawView {
                root: Root::Value(v),
                path,
                ..
            } => (*v, path),
            _ => return None,
        };
        let valid_path = matches!(
            path.as_slice(),
            [Proj::Index(_)] | [Proj::Deref, Proj::Index(_)]
        );
        if !valid_path {
            return None;
        }
        let OpKind::Const(root_tree) = self.def_kind(func, self.canon(root_val))? else {
            return None;
        };
        let mut tree: &ConstTree = root_tree;
        while let ConstTree::Reference(inner) = tree {
            tree = inner.as_ref();
        }
        // Immutable static unsigned scalar arrays/slices (e.g. `fflate::tables::CLIM`).
        if let Some(af) = arena_facts {
            let static_def = match tree {
                ConstTree::Global {
                    target: GlobalReference::Static(stat),
                    offset: 0,
                } => Some(&stat.definition),
                ConstTree::StaticSlice { target, path, .. } if path.is_empty() => {
                    Some(&target.definition)
                }
                _ => None,
            };
            if let Some(definition) = static_def {
                if let Some(&(lo, hi)) = af.static_array_bounds.get(definition) {
                    return Iv::try_new(lo.min(max), hi.min(max));
                }
            }
        }
        let items = match tree {
            ConstTree::Aggregate(items) | ConstTree::Slice(items) if !items.is_empty() => items,
            _ => return None,
        };
        let mut lo = u128::MAX;
        let mut hi = 0u128;
        for item in items {
            let ConstTree::Scalar { bits: val, bytes } = item else {
                return None;
            };
            let v = mask(*val, *bytes).min(max);
            lo = lo.min(v);
            hi = hi.max(v);
        }
        Iv::try_new(lo, hi)
    }

    /// The length bound of a pointer's metadata: a slice of elements of size `elem_size >= 1`,
    /// or `str`, cannot be longer than `isize::MAX / elem_size`, which certifies `+ k` and
    /// `* elem_size` arithmetic without overflow.
    pub(super) fn metadata_bound(
        &self,
        func: &Func,
        table: &TypeTable,
        pointer: ValueId,
        bits: u32,
    ) -> Iv {
        let full = Iv::full(width_max(bits));
        let Some(pointee) = table.pointee(func.values[pointer].ty) else {
            return full;
        };
        let pointee = table.peeled(pointee);
        let elem_size: Option<u64> = match table.get(pointee).map(|descriptor| &descriptor.kind) {
            Some(TypeKind::Slice(element)) => {
                table.get(table.peeled(*element)).and_then(|descriptor| {
                    if descriptor.layout.is_zst() {
                        None
                    } else {
                        Some(descriptor.layout.size().unwrap_or(1).max(1))
                    }
                })
            }
            Some(TypeKind::Str) => Some(1),
            _ => None,
        };
        if let Some(es) = elem_size {
            if bits >= 2 {
                return Iv::full(width_max(bits - 1) / u128::from(es));
            }
        }
        full
    }

    /// Peels slice-length-preserving constructors and wrappers off `pointer`.
    ///
    /// Returns `Ok(len)` when a length-supplying op (`SliceView`, `Aggregate`,
    /// `Intrinsic("aggregate_raw_ptr")`, sysroot `slice_from_parts`, or a slice merge param whose
    /// incoming edges all supply the same length) is reached, or `Err(root)` with the innermost
    /// slice pointer value after peeling copies, whole-slice reborrows, carrier conversions,
    /// aggregate field extracts, lossless slice casts/transmutes, and sysroot `byte_slice_ref`.
    pub(super) fn peel_slice_source(
        &self,
        func: &Func,
        table: &TypeTable,
        interns: Option<&Interns>,
        pointer: ValueId,
        expected_bits: Option<u32>,
    ) -> Result<ValueId, ValueId> {
        self.peel_slice_source_at(func, table, interns, pointer, expected_bits, 0)
    }

    pub(super) fn peel_slice_source_at(
        &self,
        func: &Func,
        table: &TypeTable,
        interns: Option<&Interns>,
        pointer: ValueId,
        expected_bits: Option<u32>,
        depth: u8,
    ) -> Result<ValueId, ValueId> {
        let mut pointer = self.canon(pointer);
        for _ in 0..8 {
            let ptr_ty = func.values[pointer].ty;
            match self.def_kind(func, pointer) {
                Some(OpKind::SliceView { len, .. })
                    if is_slice_pointer(table, ptr_ty)
                        && expected_bits.is_none_or(|b| self.widths[*len] == Some(b))
                        && self.widths[*len].is_some() =>
                {
                    return Ok(self.canon(*len));
                }
                Some(OpKind::Aggregate { ty, fields, .. })
                    if fields.len() == 2
                        && is_slice_pointer(table, *ty)
                        && expected_bits.is_none_or(|b| self.widths[fields[1]] == Some(b))
                        && self.widths[fields[1]].is_some() =>
                {
                    return Ok(self.canon(fields[1]));
                }
                Some(OpKind::Intrinsic { name, args, .. })
                    if args.len() == 2
                        && is_slice_pointer(table, ptr_ty)
                        && expected_bits.is_none_or(|b| self.widths[args[1]] == Some(b))
                        && self.widths[args[1]].is_some()
                        && interns.is_some_and(|i| i.str(*name) == Some("aggregate_raw_ptr")) =>
                {
                    return Ok(self.canon(args[1]));
                }
                Some(OpKind::Intrinsic { name, args, .. })
                    if args.len() == 1
                        && interns.is_some_and(|i| {
                            matches!(i.str(*name), Some("transmute" | "transmute_unchecked"))
                        })
                        && same_slice_or_str_pointer(table, ptr_ty, func.values[args[0]].ty) =>
                {
                    pointer = self.canon(args[0]);
                }
                Some(OpKind::Call {
                    callee:
                        RCallee::Runtime {
                            member,
                            sysroot: true,
                        },
                    semantic: CallSemantic::RawParts,
                    args,
                    ..
                }) if args.len() == 2
                    && is_slice_pointer(table, ptr_ty)
                    && expected_bits.is_none_or(|b| self.widths[args[1]] == Some(b))
                    && self.widths[args[1]].is_some()
                    && interns.is_none_or(|i| i.str(*member) == Some("slice_from_parts")) =>
                {
                    return Ok(self.canon(args[1]));
                }
                Some(OpKind::Call {
                    callee:
                        RCallee::Runtime {
                            member,
                            sysroot: true,
                        },
                    semantic: CallSemantic::Ordinary | CallSemantic::RawParts,
                    args,
                    ..
                }) if args.len() == 1
                    && same_slice_pointer(table, ptr_ty, func.values[args[0]].ty)
                    && interns.is_none_or(|i| i.str(*member) == Some("byte_slice_ref")) =>
                {
                    pointer = self.canon(args[0]);
                }
                Some(
                    OpKind::BorrowView {
                        root: Root::Value(source),
                        path,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(source),
                        path,
                        ..
                    },
                ) if path.as_slice() == [Proj::Deref]
                    && is_slice_pointer(table, ptr_ty)
                    && is_slice_pointer(table, func.values[*source].ty) =>
                {
                    pointer = self.canon(*source);
                }
                Some(OpKind::Cast {
                    kind:
                        CastKind::PtrToPtr
                        | CastKind::PointerCoercion
                        | CastKind::Subtype
                        | CastKind::Transmute,
                    v: source,
                    from,
                    to,
                }) if same_slice_or_str_pointer(table, *to, *from) => {
                    pointer = self.canon(*source);
                }
                Some(OpKind::Field {
                    base,
                    variant,
                    field,
                }) if is_slice_pointer(table, ptr_ty) => {
                    let base_canon = self.canon(*base);
                    if let Some(OpKind::Aggregate {
                        variant: agg_v,
                        active_field: None,
                        fields,
                        ..
                    }) = self.def_kind(func, base_canon)
                    {
                        if variant.unwrap_or(0) == *agg_v
                            && !self.aggregate_field_is_mutated(func, table, base_canon, *field)
                        {
                            if let Some(&fval) = fields.get(*field as usize) {
                                if same_slice_or_str_pointer(table, ptr_ty, func.values[fval].ty) {
                                    pointer = self.canon(fval);
                                    continue;
                                }
                            }
                        }
                    }
                    break;
                }
                Some(OpKind::Copy(source) | OpKind::Move(source)) => {
                    pointer = self.canon(*source);
                }
                None if depth < 2 && is_slice_pointer(table, ptr_ty) => {
                    if let Some((blk_id, pos)) = find_non_entry_param(func, pointer) {
                        if let Some(common_len) = self.peel_slice_param_len(
                            (func, table, interns),
                            (blk_id, pos, pointer),
                            expected_bits,
                            depth,
                        ) {
                            return Ok(common_len);
                        }
                    }
                    break;
                }
                _ => break,
            }
        }
        Err(pointer)
    }

    pub(super) fn peel_slice_param_len(
        &self,
        (func, table, interns): (&Func, &TypeTable, Option<&Interns>),
        (blk_id, pos, param): (RBlockId, usize, ValueId),
        expected_bits: Option<u32>,
        depth: u8,
    ) -> Option<ValueId> {
        let preds = &self.preds[blk_id];
        if preds.is_empty() {
            return None;
        }
        let mut common: Option<ValueId> = None;
        for &pred in preds {
            for (target, args) in func.blocks[pred].term.edges() {
                if target != blk_id {
                    continue;
                }
                let &arg = args.get(pos)?;
                let arg_c = self.canon(arg);
                if arg_c == param {
                    continue;
                }
                let Ok(len) = self.peel_slice_source_at(
                    func,
                    table,
                    interns,
                    arg_c,
                    expected_bits,
                    depth + 1,
                ) else {
                    return None;
                };
                match common {
                    None => common = Some(len),
                    Some(prev) if prev == len => {}
                    Some(_) => return None,
                }
            }
        }
        common
    }

    /// The exact/bounded length exposed by a slice view or subslice.
    pub(super) fn metadata_interval(
        &self,
        ctx: RangeInputs<'_>,
        block: RBlockId,
        pointer: ValueId,
        bits: u32,
    ) -> Iv {
        self.metadata_interval_at(ctx, block, pointer, bits, 0)
    }

    pub(super) fn metadata_interval_at(
        &self,
        ctx: RangeInputs<'_>,
        block: RBlockId,
        pointer: ValueId,
        bits: u32,
        depth: u8,
    ) -> Iv {
        let func = ctx.func;
        let table = ctx.table;
        let interns = ctx.interns;
        let arena_facts = ctx.arena_facts;
        let max = width_max(bits);
        let mut pointer = self.canon(pointer);
        let mut trim = 0_u128;
        for _ in 0..8 {
            match self.len_origins.get(&pointer).copied() {
                Some(LenOrigin::Const(c)) => {
                    return Iv::point(c.saturating_sub(trim).min(max));
                }
                Some(LenOrigin::OneShl { bits: shl_bits, .. }) => {
                    let hi = if shl_bits >= 2 && shl_bits <= bits {
                        1u128 << (shl_bits - 1)
                    } else {
                        max
                    };
                    if let Some(iv) = Iv::try_new(1, hi) {
                        return iv.saturating_sub(trim);
                    }
                    return Iv::full(max).saturating_sub(trim);
                }
                Some(LenOrigin::Dynamic(_)) | None => {}
            }
            let ptr_ty = func.values[pointer].ty;
            match self.def_kind(func, pointer) {
                Some(OpKind::Const(ConstTree::StaticSlice { length, .. })) => {
                    return Iv::point(u128::from(*length).saturating_sub(trim).min(max));
                }
                Some(OpKind::Const(ConstTree::Slice(items))) => {
                    return Iv::point((items.len() as u128).saturating_sub(trim).min(max));
                }
                Some(OpKind::Const(ConstTree::Global {
                    target: GlobalReference::Static(stat),
                    offset: 0,
                })) => {
                    if let Some(&len) =
                        arena_facts.and_then(|af| af.static_array_lens.get(&stat.definition))
                    {
                        return Iv::point(len.saturating_sub(trim).min(max));
                    }
                }
                Some(OpKind::SliceView { len, .. })
                    if is_slice_pointer(table, ptr_ty) && self.widths[*len] == Some(bits) =>
                {
                    let Some(interval) = self.interval_at(*len, block) else {
                        return self.metadata_bound(func, table, pointer, bits);
                    };
                    return interval.saturating_sub(trim);
                }
                Some(OpKind::Aggregate { ty, fields, .. })
                    if fields.len() == 2
                        && is_slice_pointer(table, *ty)
                        && self.widths[fields[1]] == Some(bits) =>
                {
                    let Some(interval) = self.interval_at(fields[1], block) else {
                        return self.metadata_bound(func, table, pointer, bits);
                    };
                    return interval.saturating_sub(trim);
                }
                Some(OpKind::Intrinsic { name, args, .. })
                    if args.len() == 2
                        && is_slice_pointer(table, ptr_ty)
                        && self.widths[args[1]] == Some(bits)
                        && interns.is_some_and(|i| i.str(*name) == Some("aggregate_raw_ptr")) =>
                {
                    let Some(interval) = self.interval_at(args[1], block) else {
                        return self.metadata_bound(func, table, pointer, bits);
                    };
                    return interval.saturating_sub(trim);
                }
                Some(OpKind::Intrinsic { name, args, .. })
                    if args.len() == 1
                        && interns.is_some_and(|i| {
                            matches!(i.str(*name), Some("transmute" | "transmute_unchecked"))
                        })
                        && same_slice_or_str_pointer(table, ptr_ty, func.values[args[0]].ty) =>
                {
                    pointer = self.canon(args[0]);
                }
                Some(OpKind::Call {
                    callee:
                        RCallee::Runtime {
                            member,
                            sysroot: true,
                        },
                    semantic: CallSemantic::RawParts,
                    args,
                    ..
                }) if args.len() == 2
                    && is_slice_pointer(table, ptr_ty)
                    && self.widths[args[1]] == Some(bits)
                    && interns.is_none_or(|i| i.str(*member) == Some("slice_from_parts")) =>
                {
                    let Some(interval) = self.interval_at(args[1], block) else {
                        return self.metadata_bound(func, table, pointer, bits);
                    };
                    return interval.saturating_sub(trim);
                }
                Some(OpKind::Call {
                    callee:
                        RCallee::Runtime {
                            member,
                            sysroot: true,
                        },
                    semantic: CallSemantic::Ordinary | CallSemantic::RawParts,
                    args,
                    ..
                }) if args.len() == 1
                    && same_slice_pointer(table, ptr_ty, func.values[args[0]].ty)
                    && interns.is_none_or(|i| i.str(*member) == Some("byte_slice_ref")) =>
                {
                    pointer = self.canon(args[0]);
                }
                Some(
                    OpKind::BorrowView {
                        root: Root::Value(source),
                        path,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(source),
                        path,
                        ..
                    },
                ) => match path.as_slice() {
                    [Proj::Deref] => pointer = self.canon(*source),
                    [Proj::Deref, Proj::Subslice {
                        from,
                        to,
                        from_end: false,
                    }] => {
                        return Iv::point(u128::from(to.saturating_sub(*from)).min(max));
                    }
                    [Proj::Deref, Proj::Subslice {
                        from,
                        to,
                        from_end: true,
                    }] => {
                        let Some(next) = trim.checked_add(u128::from(*from) + u128::from(*to))
                        else {
                            return Iv::full(max);
                        };
                        trim = next;
                        pointer = self.canon(*source);
                    }
                    _ => break,
                },
                Some(OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    from,
                    to,
                    ..
                }) if is_slice_pointer(table, *to) => {
                    if let Some(arr_len) = array_pointer_length(table, *from) {
                        return Iv::point(u128::from(arr_len).saturating_sub(trim).min(max));
                    }
                    if same_slice_or_str_pointer(table, *to, *from) {
                        if let Some(OpKind::Cast { v: source, .. }) = self.def_kind(func, pointer) {
                            pointer = self.canon(*source);
                            continue;
                        }
                    }
                    break;
                }
                Some(OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::Transmute,
                    v: source,
                    from,
                    to,
                }) if same_slice_or_str_pointer(table, *to, *from) => {
                    pointer = self.canon(*source);
                }
                Some(OpKind::Field {
                    base,
                    variant,
                    field,
                }) if is_slice_pointer(table, ptr_ty) => {
                    let base_canon = self.canon(*base);
                    if let Some(OpKind::Aggregate {
                        variant: agg_v,
                        active_field: None,
                        fields,
                        ..
                    }) = self.def_kind(func, base_canon)
                    {
                        if variant.unwrap_or(0) == *agg_v
                            && !self.aggregate_field_is_mutated(func, table, base_canon, *field)
                        {
                            if let Some(&fval) = fields.get(*field as usize) {
                                if same_slice_or_str_pointer(table, ptr_ty, func.values[fval].ty) {
                                    pointer = self.canon(fval);
                                    continue;
                                }
                            }
                        }
                    }
                    break;
                }
                Some(OpKind::Copy(source) | OpKind::Move(source)) => {
                    pointer = self.canon(*source);
                }
                None if depth < 2 && is_slice_pointer(table, ptr_ty) => {
                    if let Some(iv) =
                        self.metadata_param_interval(ctx, block, pointer, bits, trim, depth)
                    {
                        return iv;
                    }
                    break;
                }
                _ => break,
            }
        }
        self.metadata_bound(func, table, pointer, bits)
            .saturating_sub(trim)
    }

    /// True if field `target_field` of `base_canon` (an `Aggregate` SSA value) may be mutated
    /// anywhere in `func` via `SetField`, `SetDiscriminant`, mutable `BorrowView`, or `RawView`
    /// (so `Field` cannot soundly peel back to the initial `Aggregate` operand).
    ///
    /// For non-union structs/tuples/enums, mutating a distinct sibling field (such as a loop's
    /// drop-guard counter alongside an invariant slice field) leaves `target_field` intact.
    pub(super) fn aggregate_field_is_mutated(
        &self,
        func: &Func,
        table: &TypeTable,
        base_canon: ValueId,
        target_field: u32,
    ) -> bool {
        let is_union = matches!(
            table
                .get(table.peeled(func.values[base_canon].ty))
                .map(|d| &d.kind),
            Some(TypeKind::Adt {
                kind: AdtKind::Union { .. },
                ..
            })
        );
        for block in &func.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::SetField { base, field, .. } if self.canon(*base) == base_canon => {
                        if is_union || *field == target_field {
                            return true;
                        }
                    }
                    OpKind::SetDiscriminant { base, .. } if self.canon(*base) == base_canon => {
                        return true;
                    }
                    OpKind::BorrowView {
                        root: Root::Value(v),
                        path,
                        mutable: true,
                    } if self.canon(*v) == base_canon => {
                        if is_union {
                            return true;
                        }
                        let sibling_field_only = matches!(
                            path.first(),
                            Some(Proj::Field { field, .. }) if *field != target_field
                        );
                        if !sibling_field_only {
                            return true;
                        }
                    }
                    OpKind::RawView {
                        root: Root::Value(v),
                        ..
                    } if self.canon(*v) == base_canon => {
                        return true;
                    }
                    _ => {}
                }
            }
        }
        false
    }

    /// Joins slice-length intervals across incoming edges of a non-entry block param, allowing
    /// loop headers whose backedges are strictly self-looping (`self.canon(arg) == pointer`).
    pub(super) fn metadata_param_interval(
        &self,
        ctx: RangeInputs<'_>,
        _block: RBlockId,
        pointer: ValueId,
        bits: u32,
        trim: u128,
        depth: u8,
    ) -> Option<Iv> {
        let (blk_id, pos) = find_non_entry_param(ctx.func, pointer)?;
        let preds = &self.preds[blk_id];
        if preds.is_empty() {
            return None;
        }
        let mut joined: Option<Iv> = None;
        for &pred in preds {
            let is_backedge = self.doms.dominates(blk_id, pred);
            for (target, args) in ctx.func.blocks[pred].term.edges() {
                if target != blk_id {
                    continue;
                }
                let &arg = args.get(pos)?;
                if self.canon(arg) == pointer {
                    continue;
                }
                if is_backedge {
                    return None;
                }
                let iv = self.metadata_interval_at(ctx, pred, arg, bits, depth + 1);
                joined = Some(match joined {
                    None => iv,
                    Some(prev) => prev.join(iv),
                });
            }
        }
        Some(joined?.saturating_sub(trim))
    }

    /// Peels a chain of `+ constant` / `- constant` off `v` where the intervals at `block` certify
    /// no step can wrap: the result is `(base, offset)` with `v == base + offset` as mathematical
    /// integers.
    pub(super) fn peel(
        &self,
        func: &Func,
        table: &TypeTable,
        block: RBlockId,
        v: ValueId,
    ) -> (ValueId, i128) {
        let mut at = self.canon(v);
        let mut offset = 0i128;
        for _ in 0..8 {
            let Some(OpKind::Binary { op, l, r, ty }) = self.def_kind(func, at) else {
                break;
            };
            let Some((false, bits)) = table.int_info(*ty) else {
                break;
            };
            let max = width_max(bits);
            let constant = |side: ValueId| match self.def_kind(func, self.canon(side)) {
                Some(OpKind::Const(ConstTree::Scalar { bits: value, bytes })) => {
                    Some(mask(*value, *bytes).min(max))
                }
                _ => None,
            };
            match op {
                BinaryOp::Add | BinaryOp::AddUnchecked => {
                    let (base, k) = match (constant(*l), constant(*r)) {
                        (None, Some(k)) => (*l, k),
                        (Some(k), None) => (*r, k),
                        _ => break,
                    };
                    let Some(iv) = self.interval_in(self.canon(base), block) else {
                        break;
                    };
                    let Some(sum) = iv.hi().checked_add(k) else {
                        break;
                    };
                    if sum > max {
                        break;
                    }
                    let Ok(k_i) = i128::try_from(k) else { break };
                    let Some(total) = offset.checked_add(k_i) else {
                        break;
                    };
                    offset = total;
                    at = self.canon(base);
                }
                BinaryOp::Sub | BinaryOp::SubUnchecked => {
                    let Some(k) = constant(*r) else { break };
                    if constant(*l).is_some() {
                        break;
                    }
                    let Some(iv) = self.interval_in(self.canon(*l), block) else {
                        break;
                    };
                    if iv.lo() < k {
                        break;
                    }
                    let Ok(k_i) = i128::try_from(k) else { break };
                    let Some(total) = offset.checked_sub(k_i) else {
                        break;
                    };
                    offset = total;
                    at = self.canon(*l);
                }
                _ => break,
            }
        }
        (at, offset)
    }

    /// Dominance-safe counterpart of [`Self::peel`] using explicit `facts` and `ne_facts` at
    /// `block`: only inspects values whose defining blocks dominate `block`, and peels `Copy`,
    /// `Move`, same-width unsigned `IntToInt`, and provably non-wrapping `+ k` / `- k` steps.
    pub(super) fn peel_dom_under(
        &self,
        func: &Func,
        table: &TypeTable,
        block: RBlockId,
        v: ValueId,
        facts: &[usize],
        ne_facts: &[usize],
    ) -> (ValueId, i128) {
        let mut at = v;
        let mut offset = 0i128;
        for _ in 0..8 {
            if self.defs[at].is_none() {
                let c = self.canon(at);
                if c != at && self.doms.dominates(self.def_blocks[c], block) {
                    at = c;
                }
            }
            let Some(kind) = self.def_kind(func, at) else {
                break;
            };
            match kind {
                OpKind::Copy(src) | OpKind::Move(src) => {
                    at = *src;
                }
                OpKind::Cast {
                    kind: CastKind::IntToInt,
                    v: src,
                    from,
                    to,
                } if matches!(
                    (table.int_info(*from), table.int_info(*to)),
                    (Some((false, fb)), Some((false, tb))) if fb == tb
                ) =>
                {
                    at = *src;
                }
                OpKind::Binary { op, l, r, ty } => {
                    let Some((false, bits)) = table.int_info(*ty) else {
                        break;
                    };
                    let max = width_max(bits);
                    let point_of = |side: ValueId| -> Option<u128> {
                        if let Some(OpKind::Const(ConstTree::Scalar { bits: value, bytes })) =
                            self.def_kind(func, self.canon(side))
                        {
                            return Some(mask(*value, *bytes).min(max));
                        }
                        self.interval_under_in(side, block, facts, ne_facts)
                            .and_then(|iv| (iv.lo() == iv.hi()).then_some(iv.lo()))
                    };
                    match op {
                        BinaryOp::Add | BinaryOp::AddUnchecked => {
                            let (base, k) = match (point_of(*l), point_of(*r)) {
                                (None, Some(k)) => (*l, k),
                                (Some(k), None) => (*r, k),
                                _ => break,
                            };
                            let Some(iv) = self.interval_under_in(base, block, facts, ne_facts)
                            else {
                                break;
                            };
                            let Some(sum) = iv.hi().checked_add(k) else {
                                break;
                            };
                            if sum > max {
                                break;
                            }
                            let Ok(k_i) = i128::try_from(k) else { break };
                            let Some(total) = offset.checked_add(k_i) else {
                                break;
                            };
                            offset = total;
                            at = base;
                        }
                        BinaryOp::Sub | BinaryOp::SubUnchecked => {
                            let Some(k) = point_of(*r) else { break };
                            if point_of(*l).is_some() {
                                break;
                            }
                            let Some(iv) = self.interval_under_in(*l, block, facts, ne_facts)
                            else {
                                break;
                            };
                            if iv.lo() < k {
                                break;
                            }
                            let Ok(k_i) = i128::try_from(k) else { break };
                            let Some(total) = offset.checked_sub(k_i) else {
                                break;
                            };
                            offset = total;
                            at = *l;
                        }
                        _ => break,
                    }
                }
                _ => break,
            }
        }
        (self.canon(at), offset)
    }

    pub(super) fn peel_dom(
        &self,
        func: &Func,
        table: &TypeTable,
        block: RBlockId,
        v: ValueId,
    ) -> (ValueId, i128) {
        self.peel_dom_under(
            func,
            table,
            block,
            v,
            &self.entry_facts[block],
            &self.entry_ne_facts[block],
        )
    }
}

/// Whether a call semantic cannot change any `Vec` length.
pub(super) fn is_vec_len_preserving_call(semantic: &CallSemantic) -> bool {
    matches!(
        semantic,
        CallSemantic::Standard(
            StandardOperation::VecLen
                | StandardOperation::VecIsEmpty
                | StandardOperation::VecCapacity
                | StandardOperation::NativeVecCapacity
                | StandardOperation::VecAsSlice
                | StandardOperation::NativeVecAsSlice
                | StandardOperation::VecAsMutSlice
                | StandardOperation::NativeVecAsMutSlice
                | StandardOperation::VecIndex
                | StandardOperation::VecIndexMut
                | StandardOperation::VecIter
                | StandardOperation::VecIterMut
                | StandardOperation::VecClone
                | StandardOperation::VecDrop
                | StandardOperation::VecReserve
                | StandardOperation::VecReserveExact
                | StandardOperation::NativeVecReserve
                | StandardOperation::NativeVecReserveExact
                | StandardOperation::NativeVecTryReserve
                | StandardOperation::NativeVecTryReserveExact
                | StandardOperation::VecShrinkToFit
                | StandardOperation::NativeVecShrinkTo
                | StandardOperation::NativeVecTryShrinkTo
                | StandardOperation::SliceSwap
                | StandardOperation::SliceSort
                | StandardOperation::SliceSortCmp
        )
    )
}

/// Whether `ty` is a reference or raw pointer to a slice or `str`.
pub(in super::super) fn is_slice_pointer(table: &TypeTable, ty: TypeId) -> bool {
    slice_pointee_element(table, ty).is_some()
}

pub(super) fn slice_pointee_element(table: &TypeTable, ty: TypeId) -> Option<Option<TypeId>> {
    let pointee = table.pointee(ty)?;
    match table.get(table.peeled(pointee)).map(|d| &d.kind) {
        Some(TypeKind::Slice(element)) => Some(Some(*element)),
        Some(TypeKind::Str) => Some(None),
        _ => None,
    }
}

pub(super) fn array_pointer_length(table: &TypeTable, ty: TypeId) -> Option<u64> {
    let pointee = table.pointee(ty)?;
    match table.get(table.peeled(pointee)).map(|d| &d.kind) {
        Some(TypeKind::Array { length, .. }) => Some(*length),
        _ => None,
    }
}

pub(super) fn find_non_entry_param(func: &Func, value: ValueId) -> Option<(RBlockId, usize)> {
    func.blocks
        .iter_enumerated()
        .skip(1)
        .find_map(|(block_id, block)| {
            block
                .params
                .iter()
                .position(|&p| p == value)
                .map(|pos| (block_id, pos))
        })
}

pub(super) fn same_slice_pointer(table: &TypeTable, a: TypeId, b: TypeId) -> bool {
    matches!(
        (slice_pointee_element(table, a), slice_pointee_element(table, b)),
        (Some(Some(ea)), Some(Some(eb))) if table.peeled(ea) == table.peeled(eb)
    )
}

pub(super) fn same_slice_or_str_pointer(table: &TypeTable, a: TypeId, b: TypeId) -> bool {
    match (
        slice_pointee_element(table, a),
        slice_pointee_element(table, b),
    ) {
        (Some(Some(ea)), Some(Some(eb))) => table.peeled(ea) == table.peeled(eb),
        (Some(None), Some(None)) => true,
        (Some(None), Some(Some(elem))) | (Some(Some(elem)), Some(None)) => {
            table.int_info(table.peeled(elem)) == Some((false, 8))
        }
        _ => false,
    }
}
