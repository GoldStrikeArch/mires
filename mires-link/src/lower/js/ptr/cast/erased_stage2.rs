//! Whole-program ZST-erasure Stage 2 verification: ADT field origin tracing,
//! paired pointer/fn-pointer field verification, and boundary/cast disqualification.

use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::repr::{Func, Op, OpKind, Proj, RCallee, Root, ValueId};
use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{BinaryOp, CastKind, DropGlue};
use mires_object::jir::types::{TypeId, TypeKind, TypeTable};

use super::super::super::value;
use super::super::use_index::{
    is_single_non_zst_wrapper_aggregate, zst_raw_pointee, OpLoc, PtrUseIndex, PtrUseSite,
    PtrUseSiteWithLoc,
};
use super::erased_stage1::{
    build_cell_single_write, build_def_ops, peel_copies, trace_transmuted_fn_input,
};
use super::{ActiveCandidates, CandidateSpec, Stage2SpecChunk};

#[derive(Clone, Debug, Eq, PartialEq)]
enum InstanceStep {
    Deref,
    Field {
        variant: Option<u32>,
        field: u32,
    },
    Index(ValueId),
    ConstantIndex {
        offset: u64,
        min_length: u64,
        from_end: bool,
    },
    Subslice {
        from: u64,
        to: u64,
        from_end: bool,
    },
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct AdtInstanceKey {
    root: Root,
    steps: Vec<InstanceStep>,
    /// When the canonical path dereferenced a `*const T` raw pointer (rather than an immutable
    /// `&T`), records the `OpLoc` of the deref so two field reads only match when they occur in
    /// the same block with no intervening memory-writing or calling operations.
    raw_deref_loc: Option<OpLoc>,
}

fn op_is_readonly_between_raw_derefs(op: &Op) -> bool {
    matches!(
        op.kind,
        OpKind::Const(_)
            | OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Field { .. }
            | OpKind::Discriminant(_)
            | OpKind::Deref(_)
            | OpKind::CellLoad(_)
            | OpKind::BorrowView { mutable: false, .. }
            | OpKind::RawView { mutable: false, .. }
            | OpKind::SliceView { .. }
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Cast { .. }
            | OpKind::Aggregate { .. }
            | OpKind::Repeat { .. }
            | OpKind::Drop {
                glue: DropGlue::None,
                ..
            }
    )
}

fn adt_origins_match(func: &Func, a: &AdtInstanceKey, b: &AdtInstanceKey) -> bool {
    if a.root != b.root || a.steps != b.steps {
        return false;
    }
    match (a.raw_deref_loc, b.raw_deref_loc) {
        (None, None) => true,
        (Some(la), Some(lb)) if la.block == lb.block => {
            let (lo, hi) = if la.op_idx <= lb.op_idx {
                (la.op_idx as usize, lb.op_idx as usize)
            } else {
                (lb.op_idx as usize, la.op_idx as usize)
            };
            let block = &func.blocks[la.block];
            (lo.saturating_add(1)..hi)
                .all(|idx| block.op(idx).is_some_and(op_is_readonly_between_raw_derefs))
        }
        _ => false,
    }
}

fn push_proj_slice_as_steps(
    func: &Func,
    def_ops: &IndexVec<ValueId, Option<OpLoc>>,
    projs: &[Proj],
    out: &mut Vec<InstanceStep>,
) {
    let mut pending_downcast: Option<u32> = None;
    for proj in projs {
        match *proj {
            Proj::Deref => {
                pending_downcast = None;
                out.push(InstanceStep::Deref);
            }
            Proj::Downcast { variant } => {
                pending_downcast = Some(variant);
            }
            Proj::Field { field, .. } => {
                out.push(InstanceStep::Field {
                    variant: pending_downcast.take(),
                    field,
                });
            }
            Proj::Index(idx_v) => {
                pending_downcast = None;
                out.push(InstanceStep::Index(peel_copies(func, def_ops, idx_v)));
            }
            Proj::ConstantIndex {
                offset,
                min_length,
                from_end,
            } => {
                pending_downcast = None;
                out.push(InstanceStep::ConstantIndex {
                    offset,
                    min_length,
                    from_end,
                });
            }
            Proj::Subslice { from, to, from_end } => {
                pending_downcast = None;
                out.push(InstanceStep::Subslice { from, to, from_end });
            }
        }
    }
}

fn is_immutable_ref_value(func: &Func, table: &TypeTable, v: ValueId) -> bool {
    func.ty(v)
        .and_then(|ty| value::kind(table, table.peeled(ty)))
        .is_some_and(|k| matches!(k, TypeKind::Reference { mutable: false, .. }))
}

fn is_const_raw_ptr_value(func: &Func, table: &TypeTable, v: ValueId) -> bool {
    func.ty(v)
        .and_then(|ty| value::kind(table, table.peeled(ty)))
        .is_some_and(|k| matches!(k, TypeKind::RawPointer { mutable: false, .. }))
}

fn borrow_view_can_flatten(
    func: &Func,
    table: &TypeTable,
    def_ops: &IndexVec<ValueId, Option<OpLoc>>,
    cell_single_write: &[bool],
    inner_root: Root,
    inner_path: &[Proj],
) -> bool {
    match inner_root {
        Root::Cell(c) => cell_single_write
            .get(c.0 as usize)
            .copied()
            .unwrap_or(false),
        Root::Value(irv) => {
            !matches!(inner_path.first(), Some(Proj::Deref))
                || is_immutable_ref_value(func, table, peel_copies(func, def_ops, irv))
        }
    }
}

fn canonical_view_prefix_instance(
    func: &Func,
    table: &TypeTable,
    def_ops: &IndexVec<ValueId, Option<OpLoc>>,
    cell_single_write: &[bool],
    root: Root,
    prefix: &[Proj],
    raw_deref_loc: Option<OpLoc>,
) -> Option<AdtInstanceKey> {
    let mut flat_root = root;
    let mut steps = Vec::new();
    let mut cur_prefix: &[Proj] = prefix;

    // Flatten `BorrowView(Value(inner_bv), [Proj::Deref, rest...])` only when the inner borrow
    // itself has a canonical immutable root; otherwise stop at the immutable reference `rv_peeled`
    // (e.g. `&*raw_ptr` produced by `slice::Iter::next`).
    let mut tail_steps = Vec::new();
    for _ in 0..8 {
        let Root::Value(rv) = flat_root else {
            break;
        };
        let rv_peeled = peel_copies(func, def_ops, rv);
        if matches!(cur_prefix.first(), Some(Proj::Deref))
            && is_immutable_ref_value(func, table, rv_peeled)
        {
            if let Some(loc) = def_ops.get(rv_peeled).copied().flatten() {
                if let OpKind::BorrowView {
                    root: inner_root,
                    path: inner_path,
                    mutable: false,
                } = &loc.op(func).kind
                {
                    if borrow_view_can_flatten(
                        func,
                        table,
                        def_ops,
                        cell_single_write,
                        *inner_root,
                        inner_path,
                    ) {
                        let mut rest_steps = Vec::new();
                        push_proj_slice_as_steps(func, def_ops, &cur_prefix[1..], &mut rest_steps);
                        rest_steps.extend(tail_steps);
                        tail_steps = rest_steps;
                        flat_root = *inner_root;
                        cur_prefix = inner_path.as_slice();
                        continue;
                    }
                }
            }
        }
        flat_root = Root::Value(rv_peeled);
        break;
    }

    match flat_root {
        Root::Cell(c) => {
            if !cell_single_write
                .get(c.0 as usize)
                .copied()
                .unwrap_or(false)
            {
                return None;
            }
            push_proj_slice_as_steps(func, def_ops, cur_prefix, &mut steps);
            steps.extend(tail_steps);
            Some(AdtInstanceKey {
                root: Root::Cell(c),
                steps,
                raw_deref_loc: None,
            })
        }
        Root::Value(rv) => {
            let rv_peeled = peel_copies(func, def_ops, rv);
            let deref_loc = if matches!(cur_prefix.first(), Some(Proj::Deref)) {
                if is_immutable_ref_value(func, table, rv_peeled) {
                    None
                } else if is_const_raw_ptr_value(func, table, rv_peeled) {
                    Some(raw_deref_loc?)
                } else {
                    return None;
                }
            } else {
                None
            };
            push_proj_slice_as_steps(func, def_ops, cur_prefix, &mut steps);
            steps.extend(tail_steps);
            Some(AdtInstanceKey {
                root: Root::Value(rv_peeled),
                steps,
                raw_deref_loc: deref_loc,
            })
        }
    }
}

fn canonical_value_instance(
    func: &Func,
    table: &TypeTable,
    def_ops: &IndexVec<ValueId, Option<OpLoc>>,
    cell_single_write: &[bool],
    base: ValueId,
) -> AdtInstanceKey {
    let mut cur = peel_copies(func, def_ops, base);
    let mut rev_steps = Vec::new();
    for _ in 0..8 {
        let Some(loc) = def_ops.get(cur).copied().flatten() else {
            break;
        };
        match &loc.op(func).kind {
            OpKind::Copy(s)
            | OpKind::Move(s)
            | OpKind::Cast {
                kind: CastKind::Subtype,
                v: s,
                ..
            } => {
                cur = *s;
            }
            OpKind::Field {
                base: b,
                variant,
                field,
            } => {
                rev_steps.push(InstanceStep::Field {
                    variant: *variant,
                    field: *field,
                });
                cur = peel_copies(func, def_ops, *b);
            }
            OpKind::Deref(p)
                if is_immutable_ref_value(func, table, *p)
                    || is_const_raw_ptr_value(func, table, *p) =>
            {
                let p_peeled = peel_copies(func, def_ops, *p);
                let is_raw = !is_immutable_ref_value(func, table, *p);
                if !is_raw {
                    if let Some(ploc) = def_ops.get(p_peeled).copied().flatten() {
                        if let OpKind::BorrowView {
                            root,
                            path,
                            mutable: false,
                        } = &ploc.op(func).kind
                        {
                            if let Some(mut key) = canonical_view_prefix_instance(
                                func,
                                table,
                                def_ops,
                                cell_single_write,
                                *root,
                                path,
                                Some(loc),
                            ) {
                                rev_steps.reverse();
                                key.steps.extend(rev_steps);
                                return key;
                            }
                        }
                    }
                }
                rev_steps.push(InstanceStep::Deref);
                rev_steps.reverse();
                return AdtInstanceKey {
                    root: Root::Value(p_peeled),
                    steps: rev_steps,
                    raw_deref_loc: is_raw.then_some(loc),
                };
            }
            OpKind::CellLoad(c)
                if cell_single_write
                    .get(c.0 as usize)
                    .copied()
                    .unwrap_or(false) =>
            {
                rev_steps.reverse();
                return AdtInstanceKey {
                    root: Root::Cell(*c),
                    steps: rev_steps,
                    raw_deref_loc: None,
                };
            }
            _ => break,
        }
    }
    rev_steps.reverse();
    AdtInstanceKey {
        root: Root::Value(cur),
        steps: rev_steps,
        raw_deref_loc: None,
    }
}

fn view_targets_adt_field(
    func: &Func,
    table: &TypeTable,
    root: Root,
    path: &[Proj],
    expected_adt: TypeId,
    expected_variant: u32,
    expected_field: u32,
) -> bool {
    if path.is_empty() {
        return false;
    }
    let Some(mut cur_ty) = (match root {
        Root::Value(v) => func.ty(v),
        Root::Cell(c) => func.cells.get(c).map(|d| d.ty),
    }) else {
        return false;
    };
    let mut cur_variant: Option<u32> = None;
    for (idx, proj) in path.iter().enumerate() {
        let is_last = idx + 1 == path.len();
        match *proj {
            Proj::Deref => {
                let Some(pt) = value::pointee_of(table, table.peeled(cur_ty)) else {
                    return false;
                };
                cur_ty = pt;
                cur_variant = None;
            }
            Proj::Downcast { variant } => {
                cur_variant = Some(variant);
            }
            Proj::Field { field, ty } => {
                if is_last {
                    return table.transparent_field(cur_ty).is_none()
                        && table.peeled(cur_ty) == expected_adt
                        && cur_variant.unwrap_or(0) == expected_variant
                        && field == expected_field;
                }
                cur_ty = ty;
                cur_variant = None;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                let Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) =
                    value::kind(table, table.peeled(cur_ty))
                else {
                    return false;
                };
                cur_ty = *element;
                cur_variant = None;
            }
            Proj::Subslice { .. } => {
                cur_variant = None;
            }
        }
    }
    false
}

struct OriginQueryCx<'a> {
    func: &'a Func,
    interns: &'a Interns,
    table: &'a TypeTable,
    def_ops: &'a IndexVec<ValueId, Option<OpLoc>>,
    cell_single_write: &'a [bool],
}

impl OriginQueryCx<'_> {
    fn trace_adt_field_origin(
        &self,
        val: ValueId,
        (expected_adt, expected_variant, expected_field): (TypeId, u32, u32),
        allow_transparent_unwraps: bool,
    ) -> Option<AdtInstanceKey> {
        let mut cur = val;
        for _ in 0..16 {
            let loc = (*self.def_ops.get(cur)?)?;
            match &loc.op(self.func).kind {
                OpKind::Copy(s)
                | OpKind::Move(s)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: s,
                    ..
                } => cur = *s,
                OpKind::Aggregate {
                    ty,
                    variant,
                    active_field,
                    fields,
                } if allow_transparent_unwraps
                    && is_single_non_zst_wrapper_aggregate(
                        self.table,
                        self.func,
                        *ty,
                        *variant,
                        *active_field,
                        fields,
                    ) =>
                {
                    cur = *fields
                        .iter()
                        .find(|&&f| self.func.ty(f).is_some_and(|t| !self.table.is_zst(t)))?;
                }
                OpKind::Field {
                    base,
                    variant,
                    field,
                } => {
                    let bty = self.func.ty(*base)?;
                    if self.table.transparent_field(bty).is_some() {
                        if allow_transparent_unwraps {
                            cur = *base;
                            continue;
                        }
                        return None;
                    }
                    if self.table.peeled(bty) == expected_adt
                        && variant.unwrap_or(0) == expected_variant
                        && *field == expected_field
                    {
                        return Some(canonical_value_instance(
                            self.func,
                            self.table,
                            self.def_ops,
                            self.cell_single_write,
                            *base,
                        ));
                    }
                    return None;
                }
                OpKind::Deref(p) => {
                    let p_peeled = peel_copies(self.func, self.def_ops, *p);
                    let ploc = (*self.def_ops.get(p_peeled)?)?;
                    let OpKind::BorrowView {
                        root,
                        path,
                        mutable: false,
                    } = &ploc.op(self.func).kind
                    else {
                        return None;
                    };
                    if !view_targets_adt_field(
                        self.func,
                        self.table,
                        *root,
                        path,
                        expected_adt,
                        expected_variant,
                        expected_field,
                    ) {
                        return None;
                    }
                    return canonical_view_prefix_instance(
                        self.func,
                        self.table,
                        self.def_ops,
                        self.cell_single_write,
                        *root,
                        &path[..path.len() - 1],
                        Some(loc),
                    );
                }
                _ => return None,
            }
        }
        None
    }

    fn verify_erased_field_read(
        &self,
        index: &PtrUseIndex,
        read_val: ValueId,
        origin: &AdtInstanceKey,
        spec: CandidateSpec,
    ) -> bool {
        let mut queue = vec![read_val];
        let mut seen = BTreeSet::new();
        while let Some(cur) = queue.pop() {
            if !seen.insert(cur) {
                continue;
            }
            for site in index.uses_of(self.func, cur) {
                match site {
                    PtrUseSite::EdgeArg(param) => queue.push(param),
                    PtrUseSite::Escape => return false,
                    PtrUseSite::Op(op) => match &op.kind {
                        OpKind::Copy(src) | OpKind::Move(src) if *src == cur => {
                            let Some(r) = op.result else {
                                return false;
                            };
                            queue.push(r);
                        }
                        OpKind::Cast {
                            kind: CastKind::Subtype,
                            v,
                            ..
                        } if *v == cur => {
                            let Some(r) = op.result else {
                                return false;
                            };
                            queue.push(r);
                        }
                        OpKind::Cast {
                            kind:
                                CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                            v,
                            to,
                            ..
                        } if *v == cur => {
                            if zst_raw_pointee(self.table, *to) != Some(spec.zst_pointee) {
                                return false;
                            }
                            let Some(r) = op.result else {
                                return false;
                            };
                            queue.push(r);
                        }
                        OpKind::Intrinsic { name, args, .. }
                            if matches!(
                                self.interns.str(*name),
                                Some("transmute" | "transmute_unchecked")
                            ) && args.as_slice() == [cur] =>
                        {
                            let Some(r) = op.result else {
                                return false;
                            };
                            if self.func.ty(r).and_then(|t| zst_raw_pointee(self.table, t))
                                != Some(spec.zst_pointee)
                            {
                                return false;
                            }
                            queue.push(r);
                        }
                        OpKind::Aggregate {
                            ty,
                            variant,
                            active_field,
                            fields,
                        } if is_single_non_zst_wrapper_aggregate(
                            self.table,
                            self.func,
                            *ty,
                            *variant,
                            *active_field,
                            fields,
                        ) =>
                        {
                            let Some(r) = op.result else {
                                return false;
                            };
                            if self.func.ty(r).and_then(|t| zst_raw_pointee(self.table, t))
                                != Some(spec.zst_pointee)
                            {
                                return false;
                            }
                            queue.push(r);
                        }
                        OpKind::Field { base, .. } if *base == cur => {
                            let Some(bty) = self.func.ty(*base) else {
                                return false;
                            };
                            if self.table.transparent_field(bty).is_none() {
                                return false;
                            }
                            let Some(r) = op.result else {
                                return false;
                            };
                            if self.func.ty(r).is_some_and(|t| !self.table.is_zst(t)) {
                                if self.func.ty(r).and_then(|t| zst_raw_pointee(self.table, t))
                                    != Some(spec.zst_pointee)
                                {
                                    return false;
                                }
                                queue.push(r);
                            }
                        }
                        OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        } => {}
                        OpKind::Aggregate {
                            ty,
                            variant,
                            active_field: None,
                            fields,
                        } if self.table.transparent_field(*ty).is_none()
                            && self.table.peeled(*ty) == spec.adt_ty
                            && *variant == spec.variant =>
                        {
                            let ptr_idx = spec.ptr_fidx as usize;
                            let fn_idx = spec.fn_fidx as usize;
                            if fields.get(ptr_idx) != Some(&cur)
                                || fields
                                    .iter()
                                    .enumerate()
                                    .any(|(i, &f)| i != ptr_idx && f == cur)
                            {
                                return false;
                            }
                            let Some(&fn_val) = fields.get(fn_idx) else {
                                return false;
                            };
                            let fn_origin = self.trace_adt_field_origin(
                                fn_val,
                                (spec.adt_ty, spec.variant, spec.fn_fidx),
                                true,
                            );
                            if !fn_origin
                                .as_ref()
                                .is_some_and(|fo| adt_origins_match(self.func, fo, origin))
                            {
                                return false;
                            }
                        }
                        OpKind::Call {
                            callee: RCallee::Indirect { function, .. },
                            args,
                            semantic,
                            ..
                        } if !semantic.is_host() => {
                            if *function == cur
                                || args.get(spec.param_idx) != Some(&cur)
                                || args
                                    .iter()
                                    .enumerate()
                                    .any(|(i, &a)| i != spec.param_idx && a == cur)
                            {
                                return false;
                            }
                            let fn_origin = self.trace_adt_field_origin(
                                *function,
                                (spec.adt_ty, spec.variant, spec.fn_fidx),
                                true,
                            );
                            if !fn_origin
                                .as_ref()
                                .is_some_and(|fo| adt_origins_match(self.func, fo, origin))
                            {
                                return false;
                            }
                        }
                        _ => return false,
                    },
                }
            }
        }
        true
    }

    fn verify_erased_field_ref_borrow(
        &self,
        index: &PtrUseIndex,
        ref_val: ValueId,
        origin: &AdtInstanceKey,
        spec: CandidateSpec,
    ) -> bool {
        let mut queue = vec![ref_val];
        let mut seen = BTreeSet::new();
        while let Some(cur) = queue.pop() {
            if !seen.insert(cur) {
                continue;
            }
            for site in index.uses_with_locs(self.func, cur) {
                match site {
                    PtrUseSiteWithLoc::EdgeArg(param) => queue.push(param),
                    PtrUseSiteWithLoc::Escape => return false,
                    PtrUseSiteWithLoc::Op(use_loc, op) => match &op.kind {
                        OpKind::Copy(src) | OpKind::Move(src) if *src == cur => {
                            let Some(r) = op.result else {
                                return false;
                            };
                            queue.push(r);
                        }
                        OpKind::Cast {
                            kind: CastKind::Subtype,
                            v,
                            ..
                        } if *v == cur => {
                            let Some(r) = op.result else {
                                return false;
                            };
                            queue.push(r);
                        }
                        OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        } => {}
                        OpKind::Deref(p) if *p == cur => {
                            let Some(deref_res) = op.result else {
                                continue;
                            };
                            let mut deref_origin = origin.clone();
                            if deref_origin.raw_deref_loc.is_some() {
                                deref_origin.raw_deref_loc = Some(use_loc);
                            }
                            if !self.verify_erased_field_read(index, deref_res, &deref_origin, spec)
                            {
                                return false;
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

fn disqualify_adt_specs(
    by_adt: &BTreeMap<TypeId, Vec<CandidateSpec>>,
    opaque_adts: Option<&BTreeSet<TypeId>>,
    adt_ty: TypeId,
    disqualified: &mut BTreeSet<CandidateSpec>,
    disqualified_opaque: &mut BTreeSet<TypeId>,
) {
    if let Some(specs) = by_adt.get(&adt_ty) {
        for &spec in specs {
            disqualified.insert(spec);
        }
    }
    if opaque_adts.is_some_and(|set| set.contains(&adt_ty)) {
        disqualified_opaque.insert(adt_ty);
    }
}

fn check_boundary_ty_for_adts(
    table: &TypeTable,
    ty: TypeId,
    by_adt: &BTreeMap<TypeId, Vec<CandidateSpec>>,
    opaque_adts: Option<&BTreeSet<TypeId>>,
    disqualified: &mut BTreeSet<CandidateSpec>,
    disqualified_opaque: &mut BTreeSet<TypeId>,
) {
    let peeled = table.peeled(ty);
    disqualify_adt_specs(
        by_adt,
        opaque_adts,
        peeled,
        disqualified,
        disqualified_opaque,
    );
    if let Some(pt) = value::pointee_of(table, peeled) {
        let peeled_pt = table.peeled(pt);
        disqualify_adt_specs(
            by_adt,
            opaque_adts,
            peeled_pt,
            disqualified,
            disqualified_opaque,
        );
        if let Some(TypeKind::Slice(elem) | TypeKind::Array { element: elem, .. }) =
            value::kind(table, peeled_pt)
        {
            disqualify_adt_specs(
                by_adt,
                opaque_adts,
                table.peeled(*elem),
                disqualified,
                disqualified_opaque,
            );
        }
    } else if let Some(TypeKind::Array { element, .. }) = value::kind(table, peeled) {
        disqualify_adt_specs(
            by_adt,
            opaque_adts,
            table.peeled(*element),
            disqualified,
            disqualified_opaque,
        );
    }
}

/// True iff `seed` (a ZST raw pointer cast from `*const/mut Adt`) only feeds integer address
/// extraction (`Cast`/`transmute` to `Integer`), pointer equality/order comparisons, or no-op
/// drops—never un-erasure back to a non-ZST pointer or escape.
fn zst_ptr_flows_only_to_addr_or_cmp(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    index: &PtrUseIndex,
    seed: ValueId,
) -> bool {
    let mut queue = vec![seed];
    let mut seen = BTreeSet::new();
    while let Some(cur) = queue.pop() {
        if !seen.insert(cur) {
            continue;
        }
        for site in index.uses_of(func, cur) {
            match site {
                PtrUseSite::EdgeArg(param) => queue.push(param),
                PtrUseSite::Escape => return false,
                PtrUseSite::Op(op) => match &op.kind {
                    OpKind::Copy(s) | OpKind::Move(s) if *s == cur => {
                        let Some(r) = op.result else { return false };
                        queue.push(r);
                    }
                    OpKind::Cast {
                        kind: CastKind::Subtype,
                        v,
                        ..
                    } if *v == cur => {
                        let Some(r) = op.result else { return false };
                        queue.push(r);
                    }
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance | CastKind::Transmute,
                        v,
                        to,
                        ..
                    } if *v == cur
                        && matches!(
                            value::kind(table, table.peeled(*to)),
                            Some(TypeKind::Integer { .. })
                        ) => {}
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                        v,
                        to,
                        ..
                    } if *v == cur && zst_raw_pointee(table, *to).is_some() => {
                        let Some(r) = op.result else { return false };
                        queue.push(r);
                    }
                    OpKind::Intrinsic { name, args, .. }
                        if matches!(
                            interns.str(*name),
                            Some("transmute" | "transmute_unchecked")
                        ) && args.as_slice() == [cur]
                            && op.result.and_then(|r| func.ty(r)).is_some_and(|t| {
                                matches!(
                                    value::kind(table, table.peeled(t)),
                                    Some(TypeKind::Integer { .. })
                                )
                            }) => {}
                    OpKind::Binary {
                        op:
                            BinaryOp::Eq
                            | BinaryOp::Ne
                            | BinaryOp::Lt
                            | BinaryOp::Le
                            | BinaryOp::Gt
                            | BinaryOp::Ge
                            | BinaryOp::Cmp,
                        ..
                    } => {}
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    _ => return false,
                },
            }
        }
    }
    true
}

struct Stage2FuncVerifier<'a> {
    func: &'a Func,
    interns: &'a Interns,
    table: &'a TypeTable,
    active: &'a ActiveCandidates,
    opaque_adts: Option<&'a BTreeSet<TypeId>>,
    def_ops: Option<IndexVec<ValueId, Option<OpLoc>>>,
    cell_single_write: Option<Vec<bool>>,
    idx: Option<PtrUseIndex>,
    out: &'a mut Stage2SpecChunk,
}

impl Stage2FuncVerifier<'_> {
    fn check_cast_for_adts(
        &mut self,
        kind: CastKind,
        from: TypeId,
        to: TypeId,
        op_res: Option<ValueId>,
    ) {
        let peeled_from = self.table.peeled(from);
        let peeled_to = self.table.peeled(to);
        if kind == CastKind::Transmute && peeled_from != peeled_to {
            disqualify_adt_specs(
                &self.active.by_adt,
                self.opaque_adts,
                peeled_from,
                &mut self.out.disqualified_specs,
                &mut self.out.disqualified_opaque_adts,
            );
            disqualify_adt_specs(
                &self.active.by_adt,
                self.opaque_adts,
                peeled_to,
                &mut self.out.disqualified_specs,
                &mut self.out.disqualified_opaque_adts,
            );
        }
        let is_tracked = |adt: TypeId| {
            self.active.by_adt.contains_key(&adt)
                || self.opaque_adts.is_some_and(|set| set.contains(&adt))
        };
        if !matches!(
            kind,
            CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute
        ) {
            return;
        }
        let from_pt = value::pointee_of(self.table, peeled_from).map(|t| self.table.peeled(t));
        let to_pt = value::pointee_of(self.table, peeled_to).map(|t| self.table.peeled(t));
        if let Some(fpt) = from_pt {
            if is_tracked(fpt) && to_pt != Some(fpt) {
                let to_is_int = matches!(
                    value::kind(self.table, peeled_to),
                    Some(TypeKind::Integer { .. })
                );
                let to_is_zst_addr_only = to_pt.is_some_and(|tpt| self.table.is_zst(tpt))
                    && op_res.is_some_and(|r| {
                        let index = self.idx.get_or_insert_with(|| {
                            PtrUseIndex::build(self.func, self.table, self.interns)
                        });
                        zst_ptr_flows_only_to_addr_or_cmp(
                            self.func,
                            self.table,
                            self.interns,
                            index,
                            r,
                        )
                    });
                if !to_is_int && !to_is_zst_addr_only {
                    disqualify_adt_specs(
                        &self.active.by_adt,
                        self.opaque_adts,
                        fpt,
                        &mut self.out.disqualified_specs,
                        &mut self.out.disqualified_opaque_adts,
                    );
                }
            }
        }
        if let Some(tpt) = to_pt {
            if is_tracked(tpt) {
                if let Some(fpt) = from_pt {
                    if fpt != tpt {
                        let slice_or_arr_decay = matches!(
                            value::kind(self.table, fpt),
                            Some(TypeKind::Slice(elem) | TypeKind::Array { element: elem, .. })
                                if self.table.peeled(*elem) == tpt
                        );
                        if !slice_or_arr_decay {
                            disqualify_adt_specs(
                                &self.active.by_adt,
                                self.opaque_adts,
                                tpt,
                                &mut self.out.disqualified_specs,
                                &mut self.out.disqualified_opaque_adts,
                            );
                        }
                    }
                }
            }
        }
    }

    fn verify_aggregate(
        &mut self,
        ty: TypeId,
        variant: u32,
        active_field: Option<u32>,
        fields: &[ValueId],
    ) {
        if self.table.transparent_field(ty).is_some() {
            return;
        }
        let adt_ty = self.table.peeled(ty);
        if self.opaque_adts.is_some_and(|set| set.contains(&adt_ty)) {
            self.out.disqualified_opaque_adts.insert(adt_ty);
        }
        let Some(specs) = self.active.by_adt.get(&adt_ty) else {
            return;
        };
        for &spec in specs {
            if spec.variant != variant || self.out.disqualified_specs.contains(&spec) {
                continue;
            }
            let ptr_idx = spec.ptr_fidx as usize;
            let fn_idx = spec.fn_fidx as usize;
            if active_field.is_some()
                || fields.len() <= ptr_idx.max(fn_idx)
                || self
                    .func
                    .ty(fields[ptr_idx])
                    .and_then(|t| zst_raw_pointee(self.table, t))
                    != Some(spec.zst_pointee)
            {
                self.out.disqualified_specs.insert(spec);
                continue;
            }
            let defs = self.def_ops.get_or_insert_with(|| build_def_ops(self.func));
            if let Some(callee) = trace_transmuted_fn_input(
                self.func,
                self.table,
                self.interns,
                defs,
                fields[fn_idx],
                spec.zst_pointee,
            ) {
                if callee.param_idx == spec.param_idx {
                    self.out
                        .recorded_callees
                        .entry(spec)
                        .or_default()
                        .insert(callee);
                    continue;
                }
            }
            let csw = self
                .cell_single_write
                .get_or_insert_with(|| build_cell_single_write(self.func));
            let origin_cx = OriginQueryCx {
                func: self.func,
                interns: self.interns,
                table: self.table,
                def_ops: defs,
                cell_single_write: csw,
            };
            let ptr_origin = origin_cx.trace_adt_field_origin(
                fields[ptr_idx],
                (spec.adt_ty, spec.variant, spec.ptr_fidx),
                true,
            );
            let fn_origin = origin_cx.trace_adt_field_origin(
                fields[fn_idx],
                (spec.adt_ty, spec.variant, spec.fn_fidx),
                true,
            );
            if !matches!(
                (ptr_origin.as_ref(), fn_origin.as_ref()),
                (Some(po), Some(fo)) if adt_origins_match(self.func, po, fo)
            ) {
                self.out.disqualified_specs.insert(spec);
            }
        }
    }

    fn verify_view(
        &mut self,
        root: Root,
        path: &[Proj],
        mutable: bool,
        is_raw: bool,
        op_res: Option<ValueId>,
        cur_loc: OpLoc,
    ) {
        let Some(mut cur_ty) = (match root {
            Root::Value(v) => self.func.ty(v),
            Root::Cell(c) => self.func.cells.get(c).map(|d| d.ty),
        }) else {
            return;
        };
        let mut cur_variant: Option<u32> = None;
        for (step_idx, proj) in path.iter().enumerate() {
            match *proj {
                Proj::Deref => {
                    let Some(pt) = value::pointee_of(self.table, self.table.peeled(cur_ty)) else {
                        break;
                    };
                    cur_ty = pt;
                    cur_variant = None;
                }
                Proj::Downcast { variant } => {
                    cur_variant = Some(variant);
                }
                Proj::Field { field, ty } => {
                    if self.table.transparent_field(cur_ty).is_none() {
                        let peeled_cur = self.table.peeled(cur_ty);
                        if self
                            .opaque_adts
                            .is_some_and(|set| set.contains(&peeled_cur))
                        {
                            self.out.disqualified_opaque_adts.insert(peeled_cur);
                        }
                        if let Some(specs) = self.active.by_adt.get(&peeled_cur) {
                            let v_idx = cur_variant.unwrap_or(0);
                            for &spec in specs {
                                if spec.variant != v_idx
                                    || (field != spec.ptr_fidx && field != spec.fn_fidx)
                                    || self.out.disqualified_specs.contains(&spec)
                                {
                                    continue;
                                }
                                let at_end = step_idx + 1 == path.len();
                                if is_raw || mutable || !at_end {
                                    self.out.disqualified_specs.insert(spec);
                                    continue;
                                }
                                if field == spec.ptr_fidx {
                                    let Some(ref_res) = op_res else {
                                        continue;
                                    };
                                    let defs = self
                                        .def_ops
                                        .get_or_insert_with(|| build_def_ops(self.func));
                                    let csw = self
                                        .cell_single_write
                                        .get_or_insert_with(|| build_cell_single_write(self.func));
                                    let index = self.idx.get_or_insert_with(|| {
                                        PtrUseIndex::build(self.func, self.table, self.interns)
                                    });
                                    let Some(origin) = canonical_view_prefix_instance(
                                        self.func,
                                        self.table,
                                        defs,
                                        csw,
                                        root,
                                        &path[..step_idx],
                                        Some(cur_loc),
                                    ) else {
                                        self.out.disqualified_specs.insert(spec);
                                        continue;
                                    };
                                    let origin_cx = OriginQueryCx {
                                        func: self.func,
                                        interns: self.interns,
                                        table: self.table,
                                        def_ops: defs,
                                        cell_single_write: csw,
                                    };
                                    if !origin_cx.verify_erased_field_ref_borrow(
                                        index, ref_res, &origin, spec,
                                    ) {
                                        self.out.disqualified_specs.insert(spec);
                                    }
                                }
                            }
                        }
                    }
                    cur_ty = ty;
                    cur_variant = None;
                }
                Proj::Index(_) | Proj::ConstantIndex { .. } => {
                    let Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) =
                        value::kind(self.table, self.table.peeled(cur_ty))
                    else {
                        break;
                    };
                    cur_ty = *element;
                    cur_variant = None;
                }
                Proj::Subslice { .. } => {
                    cur_variant = None;
                }
            }
        }
    }

    fn verify_boundary_values(&mut self, args: &[ValueId], res: Option<ValueId>) {
        for v in args.iter().copied().chain(res) {
            if let Some(ty) = self.func.ty(v) {
                check_boundary_ty_for_adts(
                    self.table,
                    ty,
                    &self.active.by_adt,
                    self.opaque_adts,
                    &mut self.out.disqualified_specs,
                    &mut self.out.disqualified_opaque_adts,
                );
            }
        }
    }

    fn verify_op(&mut self, cur_loc: OpLoc, op: &Op) {
        match &op.kind {
            OpKind::Aggregate {
                ty,
                variant,
                active_field,
                fields,
            } => self.verify_aggregate(*ty, *variant, *active_field, fields),
            OpKind::SetField {
                base,
                variant,
                field,
                ..
            } => {
                let Some(bty) = self.func.ty(*base) else {
                    return;
                };
                if self.table.transparent_field(bty).is_some() {
                    return;
                }
                let peeled = self.table.peeled(bty);
                if self.opaque_adts.is_some_and(|set| set.contains(&peeled)) {
                    self.out.disqualified_opaque_adts.insert(peeled);
                }
                if let Some(specs) = self.active.by_adt.get(&peeled) {
                    for &spec in specs {
                        if (variant.is_none() || *variant == Some(spec.variant))
                            && (*field == spec.ptr_fidx || *field == spec.fn_fidx)
                        {
                            self.out.disqualified_specs.insert(spec);
                        }
                    }
                }
            }
            OpKind::SetDiscriminant { base, variant } => {
                let Some(bty) = self.func.ty(*base) else {
                    return;
                };
                let peeled = self.table.peeled(bty);
                if self.opaque_adts.is_some_and(|set| set.contains(&peeled)) {
                    self.out.disqualified_opaque_adts.insert(peeled);
                }
                if let Some(specs) = self.active.by_adt.get(&peeled) {
                    for &spec in specs {
                        if spec.variant == *variant {
                            self.out.disqualified_specs.insert(spec);
                        }
                    }
                }
            }
            OpKind::Field {
                base,
                variant,
                field,
            } => {
                let Some(bty) = self.func.ty(*base) else {
                    return;
                };
                if self.table.transparent_field(bty).is_some() {
                    return;
                }
                let peeled = self.table.peeled(bty);
                if self.opaque_adts.is_some_and(|set| set.contains(&peeled)) {
                    self.out.disqualified_opaque_adts.insert(peeled);
                }
                let Some(specs) = self.active.by_adt.get(&peeled) else {
                    return;
                };
                let v_idx = variant.unwrap_or(0);
                for &spec in specs {
                    if spec.variant != v_idx
                        || spec.ptr_fidx != *field
                        || self.out.disqualified_specs.contains(&spec)
                    {
                        continue;
                    }
                    let Some(res) = op.result else { continue };
                    let defs = self.def_ops.get_or_insert_with(|| build_def_ops(self.func));
                    let csw = self
                        .cell_single_write
                        .get_or_insert_with(|| build_cell_single_write(self.func));
                    let index = self.idx.get_or_insert_with(|| {
                        PtrUseIndex::build(self.func, self.table, self.interns)
                    });
                    let origin = canonical_value_instance(self.func, self.table, defs, csw, *base);
                    let origin_cx = OriginQueryCx {
                        func: self.func,
                        interns: self.interns,
                        table: self.table,
                        def_ops: defs,
                        cell_single_write: csw,
                    };
                    if !origin_cx.verify_erased_field_read(index, res, &origin, spec) {
                        self.out.disqualified_specs.insert(spec);
                    }
                }
            }
            OpKind::BorrowView {
                root,
                path,
                mutable,
            }
            | OpKind::RawView {
                root,
                path,
                mutable,
            } if !path.is_empty() => {
                let is_raw = matches!(&op.kind, OpKind::RawView { .. });
                self.verify_view(*root, path, *mutable, is_raw, op.result, cur_loc);
            }
            OpKind::Cast { kind, from, to, .. } => {
                self.check_cast_for_adts(*kind, *from, *to, op.result);
            }
            OpKind::Intrinsic { name, args, .. }
                if matches!(
                    self.interns.str(*name),
                    Some("transmute" | "transmute_unchecked")
                ) && args.len() == 1 =>
            {
                if let (Some(from_ty), Some(to_ty)) = (
                    self.func.ty(args[0]),
                    op.result.and_then(|r| self.func.ty(r)),
                ) {
                    self.check_cast_for_adts(CastKind::Transmute, from_ty, to_ty, op.result);
                }
            }
            OpKind::Host { args, .. } => self.verify_boundary_values(args, op.result),
            OpKind::Call {
                callee,
                args,
                semantic,
                ..
            } if semantic.is_host()
                || matches!(callee, RCallee::Foreign { .. } | RCallee::Runtime { .. }) =>
            {
                self.verify_boundary_values(args, op.result);
            }
            _ => {}
        }
    }

    fn run(mut self) {
        for (block_id, block) in self.func.blocks.iter_enumerated() {
            for (op_idx, op) in block.all_ops().enumerate() {
                let cur_loc = OpLoc {
                    block: block_id,
                    op_idx: op_idx as u32,
                };
                self.verify_op(cur_loc, op);
            }
        }
    }
}

pub(in super::super) fn verify_stage2_chunk_specs(
    chunk_funcs: &[(&Func, &Interns)],
    active: &ActiveCandidates,
    opaque_adts: Option<&BTreeSet<TypeId>>,
) -> Stage2SpecChunk {
    let mut out = Stage2SpecChunk::default();
    for &(func, interns) in chunk_funcs {
        Stage2FuncVerifier {
            func,
            interns,
            table: &interns.types,
            active,
            opaque_adts,
            def_ops: None,
            cell_single_write: None,
            idx: None,
            out: &mut out,
        }
        .run();
    }
    out
}
