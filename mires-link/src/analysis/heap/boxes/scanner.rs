//! Per-function `_boxes` / WeakMap / ZST / field-slot scanner (`BoxFuncScanner`).

use std::collections::{BTreeSet, HashMap};

use mires_jir_ssa::repr::{
    Func, NativeMapAction, NativeMapKey, NativeRcAction, Op, OpKind, Proj, RBlock, RCallee, Root,
    ValueId,
};
use mires_object::jir::interns::{Interns, StrId};
use mires_object::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, ConstTree, GlobalReference, StandardOperation,
};
use mires_object::jir::types::{
    AllocatorIdentity, BoundaryKind, RepresentationCandidate, TypeId, TypeKind, TypeTable,
};

use crate::analysis::intrinsic::IntrinsicId;
use crate::lower::js::value;
use crate::plan::pod_flat::PodFlatPlan;

use super::direct_copy::{
    direct_ref_copy_one_casts_with_pod_flat, direct_ref_zst_erasure_casts, for_each_adt_field,
    local_non_zst_ptr_origin, mark_adt_ptr_fields_for_transmute, mark_if_non_plain_struct,
    mark_weakmap_adt, DirectRefZstErasure,
};
use super::field_refs::{
    classify_raw_field_ptr_uses, classify_same_block_raw_to_ref_view, extract_field_ref_deps,
    field_ref_stays_safe, field_slot_containers_of, field_slot_key_of,
    insert_field_slot_containers, is_align_mask_or_null_check, is_direct_slot_pointee,
    is_known_buffer_elem_ptr, mark_raw_view_containers, path_may_yield_field_slot,
    raw_dyn_cast_only_global_dealloc, raw_field_ptr_only_in_place_access, raw_view_may_box,
    record_field_slot_containers, ref_val_may_be_field_slot, zst_field_boxed_container,
    FieldRefUse, FnRefUses, PendingFieldSlotBorrow, RawFieldPtrUseKind, SafeFieldRefParams,
};
use super::{
    dyn_principal_of_pointee, dyn_principal_of_target, peel_unsize_pointee, target_is_dynamic,
    zst_key_of, BoxScanAcc, BoxedSet,
};
use crate::analysis::heap::ZstKey;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum IdentityFromRefKind {
    /// Escapes, dereferences/mutates, offsets, or casts across types: must be boxed.
    None,
    /// Strictly compared via `BinaryOp::Eq`/`Ne` on identical `*const T` (never `addr()`/escape).
    StrictEqOnly,
    /// Strictly passed as `*const T` / `&*const T` key to `HashMap`/`HashSet` (and/or `Eq`/`Ne`).
    MapKeyOnly,
}

/// Per-function immutable inputs for scanning `_boxes`, WeakMap, ZST, and field-slot tracking.
#[derive(Clone, Copy)]
pub(in crate::analysis::heap) struct BoxScanEnv<'a> {
    pub(in crate::analysis::heap) func: &'a Func,
    pub(in crate::analysis::heap) table: &'a TypeTable,
    pub(in crate::analysis::heap) interns: &'a Interns,
    pub(in crate::analysis::heap) is_drop_glue: bool,
    pub(in crate::analysis::heap) tail_ptrs: Option<&'a HashMap<TypeId, TypeId>>,
    pub(in crate::analysis::heap) pod_flat: Option<&'a PodFlatPlan>,
}

enum FieldRefSafetyMode<'a> {
    Resolved(Option<&'a SafeFieldRefParams>),
    CollectPending(&'a mut Vec<PendingFieldSlotBorrow>),
}

#[derive(Clone, Copy)]
struct CastPtrOperands {
    v: ValueId,
    from_pt: TypeId,
    from_is_ref: bool,
    to_pt: Option<TypeId>,
    to_is_ref: bool,
}

#[cfg(test)]
pub(in crate::analysis::heap) fn scan_func_for_boxes(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    is_drop_glue: bool,
    acc: &mut BoxScanAcc,
) {
    scan_func_for_boxes_with_tails(
        BoxScanEnv {
            func,
            table,
            interns,
            is_drop_glue,
            tail_ptrs: None,
            pod_flat: None,
        },
        None,
        acc,
    );
}

pub(in crate::analysis::heap) fn scan_func_for_boxes_with_tails(
    env: BoxScanEnv<'_>,
    safe_field_ref_params: Option<&SafeFieldRefParams>,
    acc: &mut BoxScanAcc,
) {
    BoxFuncScanner::new(
        env,
        FieldRefSafetyMode::Resolved(safe_field_ref_params),
        acc,
    )
    .scan();
}

pub(in crate::analysis::heap) fn scan_func_for_boxes_partition(
    env: BoxScanEnv<'_>,
    acc: &mut BoxScanAcc,
    pending_borrows: &mut Vec<PendingFieldSlotBorrow>,
) {
    BoxFuncScanner::new(
        env,
        FieldRefSafetyMode::CollectPending(pending_borrows),
        acc,
    )
    .scan();
}

struct BoxFuncScanner<'a> {
    env: BoxScanEnv<'a>,
    direct_copy_casts: BTreeSet<ValueId>,
    zst_erasure: DirectRefZstErasure,
    ref_uses: Option<FnRefUses<'a>>,
    val_defs: Vec<Option<&'a OpKind>>,
    cell_store_counts: Vec<u8>,
    field_ref_mode: FieldRefSafetyMode<'a>,
    acc: &'a mut BoxScanAcc,
}

impl<'a> BoxFuncScanner<'a> {
    fn new(
        env: BoxScanEnv<'a>,
        field_ref_mode: FieldRefSafetyMode<'a>,
        acc: &'a mut BoxScanAcc,
    ) -> Self {
        let direct_copy_casts =
            direct_ref_copy_one_casts_with_pod_flat(env.func, env.table, env.interns, env.pod_flat);
        let zst_erasure = direct_ref_zst_erasure_casts(env.func, env.table);
        let mut val_defs: Vec<Option<&'a OpKind>> = vec![None; env.func.values.len()];
        let mut cell_store_counts: Vec<u8> = vec![0; env.func.cells.len()];
        let in_loop = crate::analysis::graph::cyclic_cfg_blocks(env.func);
        for (bb_idx, block) in env.func.blocks.iter().enumerate() {
            // A `CellStore` inside a CFG cycle can execute on multiple iterations, overwriting
            // the same stack slot after an earlier iteration took its address.
            let store_weight: u8 = if in_loop[bb_idx] { 2 } else { 1 };
            for op in block.all_ops() {
                if let Some(res) = op.result {
                    if let Some(slot) = val_defs.get_mut(res.0 as usize) {
                        *slot = Some(&op.kind);
                    }
                }
                if let OpKind::CellStore { cell, .. } = op.kind {
                    if let Some(cnt) = cell_store_counts.get_mut(cell.0 as usize) {
                        *cnt = cnt.saturating_add(store_weight);
                    }
                }
            }
        }
        Self {
            env,
            direct_copy_casts,
            zst_erasure,
            ref_uses: None,
            val_defs,
            cell_store_counts,
            field_ref_mode,
            acc,
        }
    }

    fn is_dyn_ty(&self, ty: TypeId) -> bool {
        matches!(
            self.env
                .table
                .get(self.env.table.peeled(ty))
                .map(|d| &d.kind),
            Some(TypeKind::Dynamic { .. })
        )
    }

    fn mark(&mut self, ty: TypeId) {
        self.acc.boxed.record(
            self.env.table,
            self.env.pod_flat,
            ty,
            &mut self.acc.adt_inline_embeds,
        );
        mark_if_non_plain_struct(self.env.table, ty, &mut self.acc.needs_weakmap_box);
    }

    fn scan(&mut self) {
        self.scan_tail_adts();
        for block in &self.env.func.blocks {
            for (op_idx, op) in block.all_ops().enumerate() {
                self.scan_op(block, op_idx, op);
            }
        }
    }

    /// Unsized-tail ADTs (e.g. `RcInner<[T]>`, custom slice-tail DST) only need `_boxes` when
    /// `retype_rc` (`raw_alloc_reachable`) may exist in the program; otherwise only actual
    /// `&UnsizedTail as *const UnsizedTail` (`tail_raw`) conversions mark them below.
    fn scan_tail_adts(&mut self) {
        let table = self.env.table;
        let pod_flat = self.env.pod_flat;
        if let Some(tail_map) = self.env.tail_ptrs {
            if !tail_map.is_empty() {
                for v in &self.env.func.values {
                    if let Some(&pt) = tail_map.get(&v.ty) {
                        self.acc.tail_adts.record(
                            table,
                            pod_flat,
                            pt,
                            &mut self.acc.adt_inline_embeds,
                        );
                        mark_weakmap_adt(table, pt, &mut self.acc.needs_weakmap_box);
                    }
                }
            }
        } else {
            for v in &self.env.func.values {
                if let Some(pt) = value::pointee_of(table, v.ty) {
                    if table.unsized_tail(pt).is_some() {
                        self.acc.tail_adts.record(
                            table,
                            pod_flat,
                            pt,
                            &mut self.acc.adt_inline_embeds,
                        );
                        mark_weakmap_adt(table, pt, &mut self.acc.needs_weakmap_box);
                    }
                }
            }
        }
    }

    fn scan_op(&mut self, block: &RBlock, op_idx: usize, op: &Op) {
        match &op.kind {
            OpKind::StoreThrough { ptr, v } => self.scan_store_through(*ptr, *v),
            OpKind::SetField { v, .. } => {
                if let Some(v_ty) = self.env.func.ty(*v) {
                    self.record_slot_mutated_inline(v_ty);
                }
            }
            OpKind::CellStore { cell, v } => {
                if self
                    .cell_store_counts
                    .get(cell.0 as usize)
                    .is_some_and(|&n| n > 1)
                {
                    if let Some(c_def) = self.env.func.cells.get(*cell) {
                        self.record_slot_mutated_inline(c_def.ty);
                    }
                    if let Some(v_ty) = self.env.func.ty(*v) {
                        self.record_slot_mutated_inline(v_ty);
                    }
                }
            }
            OpKind::Host { args, .. } => {
                for &arg in args {
                    if let Some(arg_ty) = self.env.func.ty(arg) {
                        if let Some(
                            TypeKind::Reference {
                                pointee,
                                mutable: true,
                            }
                            | TypeKind::RawPointer {
                                pointee,
                                mutable: true,
                            },
                        ) = self
                            .env
                            .table
                            .get(self.env.table.peeled(arg_ty))
                            .map(|d| &d.kind)
                        {
                            self.record_slot_mutated_inline(*pointee);
                        }
                    }
                }
            }
            OpKind::Cast { kind, v, from, to } => self.scan_cast(op, kind, *v, *from, *to),
            OpKind::Const(tree) => self.scan_const(op, tree),
            OpKind::BorrowView { root, path, .. } => self.scan_borrow_view(op, root, path),
            OpKind::RawView { root, path, .. } => self.scan_raw_view(block, op_idx, op, root, path),
            OpKind::SliceView { ptr, .. } => self.scan_slice_view(op, *ptr),
            OpKind::Binary {
                op: bin_op,
                l,
                r,
                ty,
            } => self.scan_binary(*bin_op, *l, *r, *ty),
            OpKind::Intrinsic { name, args, .. } => self.scan_intrinsic(op, *name, args),
            OpKind::Call {
                callee,
                semantic,
                args,
                ..
            } => self.scan_call(op.result, callee, semantic, args),
            OpKind::NativeRc(rc) => {
                let table = self.env.table;
                rc.for_each_use(|arg| {
                    if let Some(arg_ty) = self.env.func.ty(arg) {
                        if let Some(
                            TypeKind::Reference {
                                pointee,
                                mutable: true,
                            }
                            | TypeKind::RawPointer {
                                pointee,
                                mutable: true,
                            },
                        ) = table.get(table.peeled(arg_ty)).map(|d| &d.kind)
                        {
                            self.record_slot_mutated_inline(*pointee);
                        }
                    }
                });
                if matches!(
                    rc.action,
                    NativeRcAction::AsPtr { .. }
                        | NativeRcAction::IntoRaw { .. }
                        | NativeRcAction::FromRaw { .. }
                        | NativeRcAction::WeakAsPtr { .. }
                        | NativeRcAction::WeakIntoRaw { .. }
                        | NativeRcAction::WeakFromRaw { .. }
                ) {
                    if matches!(
                        rc.action,
                        NativeRcAction::AsPtr { .. }
                            | NativeRcAction::IntoRaw { .. }
                            | NativeRcAction::WeakAsPtr { .. }
                            | NativeRcAction::WeakIntoRaw { .. }
                    ) {
                        // `NativeRc::as_ptr`/`into_raw` on direct/scalar payloads emits `{ $b, $o: "$v" }`.
                        self.acc.has_prefix_or_field_raw_ptrs = true;
                    }
                    let peeled_pt = table.peeled(rc.meta.pointee_ty);
                    if self.is_dyn_ty(peeled_pt) {
                        self.acc.has_identity_only_raw_ptrs = true;
                        self.record_dyn_unref(peeled_pt);
                    } else if let Some(TypeKind::Slice(elem)) =
                        table.get(peeled_pt).map(|d| &d.kind)
                    {
                        self.acc.has_identity_only_raw_ptrs = true;
                        self.acc
                            .boxed
                            .boxed_array_elems
                            .insert(crate::analysis::heap::non_adt_elem_key(table, *elem));
                    } else if !table.is_zst(peeled_pt)
                        && table.is_indirect(peeled_pt)
                        && value::is_slot_pointee(table, peeled_pt)
                    {
                        self.acc.has_identity_only_raw_ptrs = true;
                        self.mark(peeled_pt);
                    }
                }
            }
            OpKind::NativeVec(nv) => {
                let mut buf = [ValueId(0); 3];
                let args = nv.action.args_buf(&mut buf);
                self.scan_call(
                    op.result,
                    &RCallee::Nop,
                    &CallSemantic::Standard(nv.action.std_op()),
                    args,
                );
            }
            OpKind::SoaVec(soa) => {
                let mut buf = [ValueId(0); 3];
                let args = soa.action.args_buf(&mut buf);
                if let Some(std_op) = soa.action.std_op() {
                    self.scan_call(
                        op.result,
                        &RCallee::Nop,
                        &CallSemantic::Standard(std_op),
                        args,
                    );
                } else {
                    if soa.effects().may_mutate_memory() {
                        for &arg in args {
                            if let Some(arg_ty) = self.env.func.ty(arg) {
                                self.record_deref_slot_mutated_inline(arg_ty);
                            }
                        }
                    }
                    for &arg in args {
                        if let Some(dt) = self.env.func.ty(arg) {
                            if let Some(pt) = value::pointee_of(self.env.table, dt) {
                                mark_weakmap_adt(
                                    self.env.table,
                                    pt,
                                    &mut self.acc.needs_weakmap_box,
                                );
                            }
                        }
                    }
                }
            }
            // Pure value, cell alloc/load, aggregate, deref, unary, drop, assert, spill,
            // native-map, and vtable-eq ops do not emit `__rt.box(...)`, `__rt.unref(...)`,
            // raw pointer address/identity observation, or in-place slot overwrites.
            OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Aggregate { .. }
            | OpKind::Repeat { .. }
            | OpKind::Field { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellLoad(_)
            | OpKind::Deref(_)
            | OpKind::Unary { .. }
            | OpKind::Drop { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::VtableEq { .. } => {}
        }
    }

    /// Records every ADT whose inline slot can be overwritten when a value of type `root_ty` is
    /// written in place, stopping at independent heap allocations (`Box`/`Rc`/`Arc`/`Weak`) and
    /// references/raw pointers (mirroring `native_types::audit::ty_contains_pointee_inline`).
    fn record_slot_mutated_inline(&mut self, root_ty: TypeId) {
        let table = self.env.table;
        let mut visited = BTreeSet::new();
        let mut stack = vec![root_ty];
        while let Some(ty) = stack.pop() {
            if !visited.insert(ty) {
                continue;
            }
            let peeled = table.peeled(ty);
            if peeled != ty && visited.insert(peeled) {
                stack.push(peeled);
            }
            let Some(desc) = table.get(ty) else {
                self.acc.slot_mutated.all_adts_boxed = true;
                return;
            };
            if matches!(
                desc.candidate(),
                RepresentationCandidate::Box
                    | RepresentationCandidate::Rc
                    | RepresentationCandidate::Arc
            ) || crate::analysis::heap::is_global_weak_ty(table, ty)
            {
                if let TypeKind::Adt { def, .. } = &desc.kind {
                    if table.is_indirect(peeled) && value::is_slot_pointee(table, peeled) {
                        self.acc.slot_mutated.boxed_defs.insert(*def);
                        self.acc.adt_inline_embeds.record(table, *def, peeled);
                    }
                }
                continue;
            }
            if desc.candidate() == RepresentationCandidate::Vec {
                if let TypeKind::Adt { def, args, .. } = &desc.kind {
                    if table.is_indirect(peeled) && value::is_slot_pointee(table, peeled) {
                        self.acc.slot_mutated.boxed_defs.insert(*def);
                        self.acc.adt_inline_embeds.record(table, *def, peeled);
                    }
                    if let Some(&elem) = args.first() {
                        stack.push(elem);
                    }
                }
                continue;
            }
            match &desc.kind {
                TypeKind::Bool
                | TypeKind::Char
                | TypeKind::Integer { .. }
                | TypeKind::Float(_)
                | TypeKind::Never
                | TypeKind::Str
                | TypeKind::Reference { .. }
                | TypeKind::RawPointer { .. }
                | TypeKind::FnDef { .. }
                | TypeKind::FnPtr { .. }
                | TypeKind::Dynamic { .. }
                | TypeKind::Foreign(_) => {}
                TypeKind::Array { element, .. }
                | TypeKind::Slice(element)
                | TypeKind::Pattern(element) => stack.push(*element),
                TypeKind::Tuple(elems) => stack.extend(elems.iter().copied()),
                TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                    stack.extend(upvars.iter().copied());
                }
                TypeKind::Adt {
                    def,
                    kind:
                        mires_object::jir::types::AdtKind::Struct { fields, .. }
                        | mires_object::jir::types::AdtKind::Union { fields, .. },
                    ..
                } => {
                    if table.is_indirect(peeled) && value::is_slot_pointee(table, peeled) {
                        self.acc.slot_mutated.boxed_defs.insert(*def);
                        self.acc.adt_inline_embeds.record(table, *def, peeled);
                    }
                    for f in fields {
                        stack.push(f.ty);
                    }
                }
                TypeKind::Adt {
                    def,
                    kind: mires_object::jir::types::AdtKind::Enum { variants, .. },
                    ..
                } => {
                    if table.is_indirect(peeled) && value::is_slot_pointee(table, peeled) {
                        self.acc.slot_mutated.boxed_defs.insert(*def);
                        self.acc.adt_inline_embeds.record(table, *def, peeled);
                    }
                    for v in variants {
                        for f in &v.fields {
                            stack.push(f.ty);
                        }
                    }
                }
                TypeKind::Adt {
                    kind: mires_object::jir::types::AdtKind::Opaque,
                    ..
                }
                | TypeKind::Coroutine(_)
                | TypeKind::Opaque => {
                    self.acc.slot_mutated.all_adts_boxed = true;
                    return;
                }
            }
        }
    }

    fn record_deref_slot_mutated_inline(&mut self, ty: TypeId) {
        self.record_slot_mutated_inline(ty);
        if let Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) =
            self.env
                .table
                .get(self.env.table.peeled(ty))
                .map(|d| &d.kind)
        {
            self.record_slot_mutated_inline(*pointee);
        }
    }

    fn record_strict_eq_identity_ptr(&mut self, pt: TypeId) {
        let table = self.env.table;
        let peeled = table.peeled(pt);
        self.acc.has_identity_only_raw_ptrs = true;
        if table.is_indirect(peeled) && value::is_slot_pointee(table, peeled) {
            if let Some(TypeKind::Adt { def, .. }) = table.get(peeled).map(|d| &d.kind) {
                self.acc.identity_eq_ptrs.insert(*def);
                self.acc.adt_inline_embeds.record(table, *def, peeled);
            }
        }
    }

    fn scan_store_through(&mut self, ptr: ValueId, val: ValueId) {
        let table = self.env.table;
        if let Some(ptr_ty) = self.env.func.ty(ptr) {
            if let Some(pt) = value::pointee_of(table, ptr_ty) {
                self.record_slot_mutated_inline(pt);
                if value::is_raw(table, ptr_ty) {
                    mark_weakmap_adt(table, pt, &mut self.acc.needs_weakmap_box);
                }
            }
        }
        if let Some(val_ty) = self.env.func.ty(val) {
            self.record_slot_mutated_inline(val_ty);
        }
    }

    fn scan_cast(&mut self, op: &Op, kind: &CastKind, v: ValueId, from: TypeId, to: TypeId) {
        match kind {
            CastKind::PointerCoercion => self.scan_pointer_coercion_cast(op, v, from, to),
            CastKind::PtrToPtr | CastKind::PointerExposeProvenance | CastKind::Transmute => {
                self.scan_ptr_or_transmute_cast(op, kind, v, from, to);
            }
            CastKind::DynUpcast { .. } => {
                let table = self.env.table;
                match (
                    dyn_principal_of_target(table, from),
                    dyn_principal_of_target(table, to),
                ) {
                    (Some(Some(from_p)), Some(Some(to_p))) => {
                        if from_p != to_p {
                            self.acc.dyn_upcast_edges.insert((from_p, to_p));
                        }
                    }
                    _ => {
                        self.acc.any_opaque_dyn_unref = true;
                    }
                }
            }
            // Numeric, fn-ptr, lifetime-subtype, and exposed-provenance-to-ptr casts never emit
            // `__rt.box(...)` or `__rt.unref(...)`.
            CastKind::PointerWithExposedProvenance
            | CastKind::IntToInt
            | CastKind::FloatToInt
            | CastKind::FloatToFloat
            | CastKind::IntToFloat
            | CastKind::FnPtrToPtr
            | CastKind::Subtype => {}
        }
    }

    fn record_dyn_unref(&mut self, dyn_ty: TypeId) {
        match dyn_principal_of_pointee(self.env.table, dyn_ty) {
            Some(Some(principal)) => {
                self.acc.dyn_unref_principals.insert(principal);
            }
            Some(None) | None => {
                self.acc.any_opaque_dyn_unref = true;
            }
        }
    }

    /// Returns `true` iff `start` (an immutable `*const T` produced by casting `*const dyn Trait`
    /// -> `*const T` for concrete sized non-`dyn` `T`) is used exclusively for immutable reborrows
    /// (`BorrowView([Proj::Deref, ..], mutable: false)`), `Deref` reads (matching
    /// `dyn Any::downcast_ref::<T>`), or authenticated `Global` `Rc::from_raw` / `Arc::from_raw`
    /// (`StandardOperation::NativeRcFromRaw` recovering `Rc<T>` / `Arc<T>` without taking any
    /// sub-field/element raw pointer), never mutating, offsetting, comparing, or escaping.
    ///
    /// Sized ZST and direct non-ZST targets are also safe because `__rt.unref` never calls
    /// `__rt.box` for ZST/direct values and `_field_view` never requires `_boxes`/`_track_field`.
    fn raw_ptr_only_immut_downcast_deref(&mut self, start: ValueId, target_ty: TypeId) -> bool {
        let table = self.env.table;
        let func = self.env.func;
        if self.is_dyn_ty(target_ty)
            || (table.is_indirect(target_ty) && !value::is_slot_pointee(table, target_ty))
            || table.unsized_tail(target_ty).is_some()
            || table.crosses_transparent_union(target_ty)
            || !table.get(target_ty).is_some_and(|d| d.layout.is_sized())
        {
            return false;
        }
        let target_peeled = table.peeled(target_ty);
        let uses = self.ref_uses.get_or_insert_with(|| FnRefUses::build(func));
        let mut stack = vec![start];
        let mut seen = BTreeSet::new();
        let mut saw_valid_sink = false;
        while let Some(cur) = stack.pop() {
            if !seen.insert(cur) {
                continue;
            }
            let Some(cur_uses) = uses.val_uses.get(cur.0 as usize) else {
                return false;
            };
            for &site in cur_uses {
                match site {
                    FieldRefUse::EdgeArg(param) => stack.push(param),
                    FieldRefUse::Return | FieldRefUse::Escape => {
                        return false;
                    }
                    FieldRefUse::Op(uop) => match &uop.kind {
                        OpKind::Copy(u) | OpKind::Move(u) if *u == cur => {
                            let Some(r) = uop.result else { return false };
                            stack.push(r);
                        }
                        OpKind::Cast {
                            kind: CastKind::Subtype,
                            v: u,
                            ..
                        } if *u == cur => {
                            let Some(r) = uop.result else { return false };
                            stack.push(r);
                        }
                        OpKind::Drop {
                            glue: mires_object::jir::semantic::DropGlue::None,
                            ..
                        } => {}
                        OpKind::BorrowView {
                            root: Root::Value(r),
                            path,
                            mutable: false,
                        } if *r == cur
                            && path.first() == Some(&Proj::Deref)
                            && !path
                                .iter()
                                .any(|p| matches!(p, Proj::Index(iv) if *iv == cur)) =>
                        {
                            saw_valid_sink = true;
                        }
                        OpKind::Deref(p) if *p == cur => {
                            saw_valid_sink = true;
                        }
                        OpKind::Call {
                            semantic: CallSemantic::Standard(StandardOperation::NativeRcFromRaw),
                            args,
                            ..
                        } if args.len() == 1
                            && args[0] == cur
                            && uop.result.and_then(|r| func.ty(r)).is_some_and(|res_ty| {
                                table.get(table.peeled(res_ty)).is_some_and(|desc| {
                                    matches!(
                                        desc.candidate(),
                                        RepresentationCandidate::Rc | RepresentationCandidate::Arc
                                    ) && desc.allocator() == AllocatorIdentity::Global
                                        && matches!(
                                            &desc.kind,
                                            TypeKind::Adt { args: rc_args, .. }
                                                if rc_args
                                                    .first()
                                                    .is_some_and(|&payload| {
                                                        table.peeled(payload) == target_peeled
                                                    })
                                        )
                                })
                            }) =>
                        {
                            saw_valid_sink = true;
                        }
                        OpKind::NativeRc(rc)
                            if matches!(rc.action, NativeRcAction::FromRaw { ptr } if ptr == cur)
                                && uop.result.and_then(|r| func.ty(r)).is_some_and(|res_ty| {
                                    table.get(table.peeled(res_ty)).is_some_and(|desc| {
                                        matches!(
                                            desc.candidate(),
                                            RepresentationCandidate::Rc
                                                | RepresentationCandidate::Arc
                                        ) && desc.allocator() == AllocatorIdentity::Global
                                            && table.peeled(rc.meta.pointee_ty) == target_peeled
                                    })
                                }) =>
                        {
                            saw_valid_sink = true;
                        }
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
                        | OpKind::StoreThrough { .. }
                        | OpKind::Binary { .. }
                        | OpKind::Unary { .. }
                        | OpKind::Cast { .. }
                        | OpKind::Call { .. }
                        | OpKind::Intrinsic { .. }
                        | OpKind::Host { .. }
                        | OpKind::Drop { .. }
                        | OpKind::Assert { .. }
                        | OpKind::SpillRead(_)
                        | OpKind::SpillWrite { .. }
                        | OpKind::NativeMap(_)
                        | OpKind::NativeRc(_)
                        | OpKind::NativeVec(_)
                        | OpKind::SoaVec(_)
                        | OpKind::VtableEq { .. } => return false,
                    },
                }
            }
        }
        saw_valid_sink
    }

    /// Recognizes `dyn Any::downcast_ref::<T>` step 1 from an immutable `*const dyn Trait` SSA
    /// value (`PointerCoercion` or `RawView { mutable: false }`): returns `Some(targets)` iff
    /// every transitive use of `start` is an immutable `PtrToPtr` cast to a concrete sized
    /// `*const T` passing [`Self::raw_ptr_only_immut_downcast_deref`].
    fn safe_immut_dyn_downcast_from_raw_ptr(&mut self, start: ValueId) -> Option<Vec<TypeId>> {
        let table = self.env.table;
        let func = self.env.func;
        let mut stack = vec![start];
        let mut seen = BTreeSet::new();
        let mut candidates: Vec<(ValueId, TypeId)> = Vec::new();
        {
            let uses = self.ref_uses.get_or_insert_with(|| FnRefUses::build(func));
            while let Some(cur) = stack.pop() {
                if !seen.insert(cur) {
                    continue;
                }
                let cur_uses = uses.val_uses.get(cur.0 as usize)?;
                for &site in cur_uses {
                    match site {
                        FieldRefUse::EdgeArg(param) => stack.push(param),
                        FieldRefUse::Return | FieldRefUse::Escape => {
                            return None;
                        }
                        FieldRefUse::Op(uop) => match &uop.kind {
                            OpKind::Copy(u) | OpKind::Move(u) if *u == cur => {
                                stack.push(uop.result?);
                            }
                            OpKind::Cast {
                                kind: CastKind::Subtype,
                                v: u,
                                ..
                            } if *u == cur => {
                                stack.push(uop.result?);
                            }
                            OpKind::Drop {
                                glue: mires_object::jir::semantic::DropGlue::None,
                                ..
                            } => {}
                            OpKind::Cast {
                                kind: CastKind::PtrToPtr,
                                v: u,
                                to: cast_to,
                                ..
                            } if *u == cur => {
                                let Some(TypeKind::RawPointer {
                                    pointee,
                                    mutable: false,
                                }) = value::kind(table, table.peeled(*cast_to))
                                else {
                                    return None;
                                };
                                candidates.push((uop.result?, *pointee));
                            }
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
                            | OpKind::StoreThrough { .. }
                            | OpKind::Binary { .. }
                            | OpKind::Unary { .. }
                            | OpKind::Cast { .. }
                            | OpKind::Call { .. }
                            | OpKind::Intrinsic { .. }
                            | OpKind::Host { .. }
                            | OpKind::Drop { .. }
                            | OpKind::Assert { .. }
                            | OpKind::SpillRead(_)
                            | OpKind::SpillWrite { .. }
                            | OpKind::NativeMap(_)
                            | OpKind::NativeRc(_)
                            | OpKind::NativeVec(_)
                            | OpKind::SoaVec(_)
                            | OpKind::VtableEq { .. } => return None,
                        },
                    }
                }
            }
        }
        if candidates.is_empty() {
            return None;
        }
        let mut targets = Vec::with_capacity(candidates.len());
        for (cast_res, pt) in candidates {
            if !self.raw_ptr_only_immut_downcast_deref(cast_res, pt) {
                return None;
            }
            targets.push(pt);
        }
        Some(targets)
    }

    /// Recognizes `dyn Any::downcast_ref::<T>` step 1 (`&dyn Trait -> *const dyn Trait`): returns
    /// `Some(targets)` iff every transitive use of `op.result` is an immutable `PtrToPtr` cast to
    /// a concrete sized `*const T` passing [`Self::raw_ptr_only_immut_downcast_deref`].
    fn safe_immut_dyn_downcast_targets(
        &mut self,
        op: &Op,
        from: TypeId,
        to: TypeId,
    ) -> Option<Vec<TypeId>> {
        let table = self.env.table;
        let start = op.result?;
        let from_immut_ref = matches!(
            value::kind(table, table.peeled(from)),
            Some(TypeKind::Reference { mutable: false, .. })
        );
        let to_immut_raw = matches!(
            value::kind(table, table.peeled(to)),
            Some(TypeKind::RawPointer { mutable: false, .. })
        );
        if !from_immut_ref || !to_immut_raw {
            return None;
        }
        self.safe_immut_dyn_downcast_from_raw_ptr(start)
    }

    /// Classifies an immutable `&T -> *const T` (`RawView` or `PointerCoercion`) whose transitive
    /// uses stay strictly within pointer-identity equality (`BinaryOp::Eq`/`Ne` on `*const T`) or
    /// `HashMap<*const T, _>` / `HashSet<*const T>` key arguments (including `&*const T` via a
    /// non-escaping local cell for `HashSet::remove(&ptr)` / `HashMap::get(&ptr)`).
    #[expect(
        clippy::too_many_lines,
        reason = "exhaustive identity-only use-def walk over SSA ops, local spill cells, RawParts calls, and OpKind::NativeMap direct keys"
    )]
    fn classify_identity_only_from_ref(
        &mut self,
        start: ValueId,
        pt: TypeId,
    ) -> IdentityFromRefKind {
        let table = self.env.table;
        let func = self.env.func;
        if self.is_dyn_ty(pt)
            || table.is_zst(pt)
            || !table.is_indirect(pt)
            || !value::is_slot_pointee(table, pt)
            || table.unsized_tail(pt).is_some()
            || table.crosses_transparent_union(pt)
            || !table.get(pt).is_some_and(|d| d.layout.is_sized())
        {
            return IdentityFromRefKind::None;
        }
        let peeled_pt = table.peeled(pt);
        let is_same_const_ptr = |ty: TypeId| {
            matches!(
                value::kind(table, table.peeled(ty)),
                Some(TypeKind::RawPointer {
                    pointee,
                    mutable: false,
                }) if table.peeled(*pointee) == peeled_pt
            )
        };
        let is_map_or_set_receiver_for_key = |recv_ty: TypeId| {
            let Some(map_ty) = value::pointee_of(table, table.peeled(recv_ty)) else {
                return false;
            };
            let Some(desc) = table
                .get(map_ty)
                .or_else(|| table.get(table.peeled(map_ty)))
            else {
                return false;
            };
            if !matches!(
                desc.boundary_kind(),
                BoundaryKind::StdHashMap
                    | BoundaryKind::StdHashSet
                    | BoundaryKind::HostHashMap
                    | BoundaryKind::HostHashSet
            ) {
                return false;
            }
            let TypeKind::Adt { args, .. } = &desc.kind else {
                return false;
            };
            args.first().is_some_and(|&k| is_same_const_ptr(k))
        };

        let uses = self.ref_uses.get_or_insert_with(|| FnRefUses::build(func));
        let mut stack: Vec<(ValueId, bool)> = vec![(start, false)]; // (val, is_ref_to_ptr)
        let mut seen: BTreeSet<(ValueId, bool)> = BTreeSet::new();
        let mut seen_cells = BTreeSet::new();
        let mut saw_eq = false;
        let mut saw_map_key = false;

        while let Some((cur, is_ref)) = stack.pop() {
            if !seen.insert((cur, is_ref)) {
                continue;
            }
            let Some(cur_uses) = uses.val_uses.get(cur.0 as usize) else {
                return IdentityFromRefKind::None;
            };
            for &site in cur_uses {
                match site {
                    FieldRefUse::EdgeArg(_) | FieldRefUse::Return | FieldRefUse::Escape => {
                        return IdentityFromRefKind::None;
                    }
                    FieldRefUse::Op(uop) => match &uop.kind {
                        OpKind::Copy(u) | OpKind::Move(u) if *u == cur => {
                            let Some(r) = uop.result else {
                                return IdentityFromRefKind::None;
                            };
                            stack.push((r, is_ref));
                        }
                        OpKind::Cast {
                            kind: CastKind::Subtype,
                            v: u,
                            ..
                        } if *u == cur => {
                            let Some(r) = uop.result else {
                                return IdentityFromRefKind::None;
                            };
                            stack.push((r, is_ref));
                        }
                        OpKind::Drop {
                            glue: mires_object::jir::semantic::DropGlue::None,
                            ..
                        } => {}
                        OpKind::Binary {
                            op: BinaryOp::Eq | BinaryOp::Ne,
                            ty,
                            ..
                        } if !is_ref && is_same_const_ptr(*ty) => {
                            saw_eq = true;
                        }
                        OpKind::BorrowView {
                            root: Root::Value(r),
                            path,
                            mutable: false,
                        } if !is_ref && *r == cur && path.is_empty() => {
                            let Some(res) = uop.result else {
                                return IdentityFromRefKind::None;
                            };
                            stack.push((res, true));
                        }
                        OpKind::CellStore { cell, v } if !is_ref && *v == cur => {
                            if !seen_cells.insert(*cell) {
                                continue;
                            }
                            let mut cell_ok = true;
                            for blk in &func.blocks {
                                for cop in blk.all_ops() {
                                    match &cop.kind {
                                        OpKind::CellLoad(c) if *c == *cell => {
                                            if let Some(r) = cop.result {
                                                stack.push((r, false));
                                            }
                                        }
                                        OpKind::BorrowView {
                                            root: Root::Cell(c),
                                            path,
                                            mutable: false,
                                        } if *c == *cell && path.is_empty() => {
                                            if let Some(r) = cop.result {
                                                stack.push((r, true));
                                            }
                                        }
                                        OpKind::CellStore { cell: c, .. } if *c == *cell => {
                                            if !std::ptr::eq(cop, uop) {
                                                cell_ok = false;
                                                break;
                                            }
                                        }
                                        OpKind::CellAlloc(c) if *c == *cell => {}
                                        OpKind::Drop {
                                            root: Root::Cell(c),
                                            glue: mires_object::jir::semantic::DropGlue::None,
                                            ..
                                        } if *c == *cell => {}
                                        OpKind::BorrowView {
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
                                        } if *c == *cell => {
                                            cell_ok = false;
                                            break;
                                        }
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
                                        | OpKind::StoreThrough { .. }
                                        | OpKind::Binary { .. }
                                        | OpKind::Unary { .. }
                                        | OpKind::Cast { .. }
                                        | OpKind::Call { .. }
                                        | OpKind::Intrinsic { .. }
                                        | OpKind::Host { .. }
                                        | OpKind::Drop { .. }
                                        | OpKind::Assert { .. }
                                        | OpKind::SpillRead(_)
                                        | OpKind::SpillWrite { .. }
                                        | OpKind::NativeMap(_)
                                        | OpKind::NativeRc(_)
                                        | OpKind::NativeVec(_)
                                        | OpKind::SoaVec(_)
                                        | OpKind::VtableEq { .. } => {}
                                    }
                                }
                                if !cell_ok {
                                    break;
                                }
                            }
                            if !cell_ok {
                                return IdentityFromRefKind::None;
                            }
                        }
                        OpKind::Call {
                            callee: RCallee::Direct { .. },
                            semantic:
                                CallSemantic::Ordinary
                                | CallSemantic::Standard(_)
                                | CallSemantic::RawParts,
                            args,
                            ..
                        } if args.len() >= 2
                            && args[0] != cur
                            && args[1] == cur
                            && !args[2..].contains(&cur)
                            && func.ty(args[0]).is_some_and(is_map_or_set_receiver_for_key) =>
                        {
                            saw_map_key = true;
                        }
                        OpKind::NativeMap(nm) if !is_ref => {
                            let (map, key, extra_val) = match &nm.action {
                                NativeMapAction::Has { map, key }
                                | NativeMapAction::Probe { map, key }
                                | NativeMapAction::SetInsert { map, key }
                                | NativeMapAction::Remove { map, key } => (*map, key, None),
                                NativeMapAction::Insert { map, key, val } => {
                                    (*map, key, Some(*val))
                                }
                                NativeMapAction::New
                                | NativeMapAction::WithCapacity { .. }
                                | NativeMapAction::Len { .. }
                                | NativeMapAction::IsEmpty { .. }
                                | NativeMapAction::SlotIsHit { .. }
                                | NativeMapAction::SlotReadVal { .. }
                                | NativeMapAction::SlotReadRef { .. }
                                | NativeMapAction::SlotWriteVal { .. }
                                | NativeMapAction::Tier1Field { .. }
                                | NativeMapAction::Clear { .. }
                                | NativeMapAction::Reserve { .. } => {
                                    return IdentityFromRefKind::None;
                                }
                            };
                            if map == cur
                                || extra_val == Some(cur)
                                || !matches!(
                                    key,
                                    NativeMapKey::Direct { val, is_bool: false } if *val == cur
                                )
                            {
                                return IdentityFromRefKind::None;
                            }
                            saw_map_key = true;
                        }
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
                        | OpKind::StoreThrough { .. }
                        | OpKind::Binary { .. }
                        | OpKind::Unary { .. }
                        | OpKind::Cast { .. }
                        | OpKind::Call { .. }
                        | OpKind::Intrinsic { .. }
                        | OpKind::Host { .. }
                        | OpKind::Drop { .. }
                        | OpKind::Assert { .. }
                        | OpKind::SpillRead(_)
                        | OpKind::SpillWrite { .. }
                        | OpKind::NativeMap(_)
                        | OpKind::NativeRc(_)
                        | OpKind::NativeVec(_)
                        | OpKind::SoaVec(_)
                        | OpKind::VtableEq { .. } => return IdentityFromRefKind::None,
                    },
                }
            }
        }
        if saw_map_key {
            IdentityFromRefKind::MapKeyOnly
        } else if saw_eq {
            IdentityFromRefKind::StrictEqOnly
        } else {
            IdentityFromRefKind::None
        }
    }

    fn val_only_flows_to_fmt_placeholder(&mut self, start: ValueId) -> bool {
        let table = self.env.table;
        let func = self.env.func;
        let interns = self.env.interns;
        let uses = self.ref_uses.get_or_insert_with(|| FnRefUses::build(func));
        let mut stack = vec![start];
        let mut seen = BTreeSet::new();
        let mut saw_placeholder = false;
        while let Some(v) = stack.pop() {
            if !seen.insert(v) {
                continue;
            }
            let Some(v_uses) = uses.val_uses.get(v.0 as usize) else {
                return false;
            };
            for &site in v_uses {
                match site {
                    FieldRefUse::EdgeArg(param) => stack.push(param),
                    FieldRefUse::Return | FieldRefUse::Escape => return false,
                    FieldRefUse::Op(uop) => match &uop.kind {
                        OpKind::Copy(u) | OpKind::Move(u) if *u == v => {
                            let Some(r) = uop.result else { return false };
                            stack.push(r);
                        }
                        OpKind::Drop {
                            glue: mires_object::jir::semantic::DropGlue::None,
                            ..
                        } => {}
                        OpKind::Cast {
                            kind:
                                CastKind::PtrToPtr
                                | CastKind::PointerCoercion
                                | CastKind::Subtype
                                | CastKind::Transmute,
                            v: u,
                            to,
                            ..
                        } if *u == v
                            && !target_is_dynamic(table, *to)
                            && matches!(
                                value::kind(table, table.peeled(*to)),
                                Some(TypeKind::RawPointer { .. })
                            ) =>
                        {
                            let Some(r) = uop.result else { return false };
                            stack.push(r);
                        }
                        OpKind::Field { base, .. }
                            if *base == v
                                && func.ty(v).is_some_and(|t| {
                                    matches!(
                                        value::kind(table, table.peeled(t)),
                                        Some(TypeKind::RawPointer { .. })
                                    )
                                })
                                && uop.result.and_then(|r| func.ty(r)).is_some_and(|t| {
                                    matches!(
                                        value::kind(table, table.peeled(t)),
                                        Some(TypeKind::RawPointer { .. })
                                    )
                                }) =>
                        {
                            let Some(r) = uop.result else { return false };
                            stack.push(r);
                        }
                        OpKind::Aggregate { ty, .. }
                            if matches!(
                                value::kind(table, table.peeled(*ty)),
                                Some(TypeKind::RawPointer { .. })
                            ) =>
                        {
                            let Some(r) = uop.result else { return false };
                            stack.push(r);
                        }
                        OpKind::Aggregate {
                            ty,
                            variant,
                            fields,
                            ..
                        } => {
                            let Some((value_idx, formatter_idx)) =
                                is_named_core_fmt_placeholder(table, interns, *ty, *variant)
                            else {
                                return false;
                            };
                            if fields.get(value_idx) != Some(&v)
                                || fields.get(formatter_idx) == Some(&v)
                                || fields
                                    .iter()
                                    .enumerate()
                                    .any(|(i, &f)| i != value_idx && f == v)
                            {
                                return false;
                            }
                            if !has_concrete_formatter_fn(
                                func,
                                table,
                                interns,
                                &self.val_defs,
                                fields[formatter_idx],
                            ) {
                                return false;
                            }
                            saw_placeholder = true;
                        }
                        OpKind::Const(_)
                        | OpKind::Copy(_)
                        | OpKind::Move(_)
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
                        | OpKind::StoreThrough { .. }
                        | OpKind::Binary { .. }
                        | OpKind::Unary { .. }
                        | OpKind::Cast { .. }
                        | OpKind::Call { .. }
                        | OpKind::Intrinsic { .. }
                        | OpKind::Host { .. }
                        | OpKind::Drop { .. }
                        | OpKind::Assert { .. }
                        | OpKind::SpillRead(_)
                        | OpKind::SpillWrite { .. }
                        | OpKind::NativeMap(_)
                        | OpKind::NativeRc(_)
                        | OpKind::NativeVec(_)
                        | OpKind::SoaVec(_)
                        | OpKind::VtableEq { .. } => return false,
                    },
                }
            }
        }
        saw_placeholder
    }

    /// Returns `true` iff `op` is a reference-to-ZST-pointer erasure (`&T -> NonNull<()>` or the
    /// 2-step `NonNull::from_ref(x).cast::<()>()`) whose erased pointer flows **exclusively** into
    /// `core::fmt::rt::ArgumentType::Placeholder { value, formatter }` with a concrete formatter
    /// function (`FnDef` or `ConstTree::Global(Function)`).
    ///
    /// At runtime `lower/js/ptr/cast/emit.rs` unwraps `&T -> NonNull<()>` directly to bare `x`
    /// without calling `__rt.box`, and `Argument::fmt` invokes `formatter(x, f)` passing `x`
    /// straight through as `&T`. Any formatter that itself casts `&T -> *const T` (e.g.
    /// `Pointer::fmt`) marks `T` directly when that formatter is scanned. Isolating verified
    /// `Placeholder` erasures prevents unrelated `*const ()` observations (`ZstKey::Unit`) from
    /// poisoning every formatted type into `boxed_defs`.
    fn is_fmt_placeholder_only_zst_erasure(&mut self, op: &Op, cast: CastPtrOperands) -> bool {
        let Some(res) = op.result else {
            return false;
        };
        let table = self.env.table;
        if table.is_zst(cast.from_pt)
            || table.unsized_tail(cast.from_pt).is_some()
            || !value::is_slot_pointee(table, cast.from_pt)
        {
            return false;
        }
        let is_zst_erasure_cast =
            (cast.from_is_ref && !cast.to_is_ref && cast.to_pt.is_some_and(|tp| table.is_zst(tp)))
                || self.zst_erasure.ref_casts.contains_key(&res)
                || self.zst_erasure.direct_ref_casts.contains_key(&res)
                || ((self.zst_erasure.erased_inputs.contains(&cast.v)
                    || self.zst_erasure.direct_erased_inputs.contains(&cast.v))
                    && cast.to_pt.is_some_and(|tp| table.is_zst(tp)));
        if !is_zst_erasure_cast {
            return false;
        }
        self.val_only_flows_to_fmt_placeholder(res)
    }

    fn zst_erasure_target_key(&self, op: &Op, cast: CastPtrOperands) -> Option<ZstKey> {
        let table = self.env.table;
        let direct = if cast.from_is_ref
            && !cast.to_is_ref
            && table.unsized_tail(cast.from_pt).is_none()
            && table.is_indirect(cast.from_pt)
            && value::is_slot_pointee(table, cast.from_pt)
        {
            cast.to_pt
                .filter(|tp| table.is_zst(*tp))
                .map(|tp| zst_key_of(table, tp))
        } else {
            None
        };
        direct
            .or_else(|| {
                op.result
                    .and_then(|r| self.zst_erasure.ref_casts.get(&r).copied())
            })
            .or_else(|| {
                self.zst_erasure
                    .erased_inputs
                    .contains(&cast.v)
                    .then(|| cast.to_pt.map(|tp| zst_key_of(table, tp)))
                    .flatten()
            })
    }

    /// Returns `true` when every transitive use of immutable raw pointer `start: *const pt`
    /// flows exclusively into an immutable same-element `OpKind::SliceView` producing
    /// `*const [pt]` or `&[pt]` (the `core::slice::from_ref` pattern).
    ///
    /// In that shape the raw pointer never escapes, is never mutated through, and never has its
    /// address compared directly; any downstream address observation on the resulting slice
    /// marks `pt` via its own scanner path.
    fn raw_ptr_only_immut_same_elem_slice_view(&mut self, start: ValueId, pt: TypeId) -> bool {
        let func = self.env.func;
        let table = self.env.table;
        let uses = self.ref_uses.get_or_insert_with(|| FnRefUses::build(func));
        let want_elem = table.peeled(pt);
        let mut work = vec![start];
        let mut visited = BTreeSet::new();
        let mut saw_slice_view = false;

        while let Some(cur) = work.pop() {
            if !visited.insert(cur) {
                continue;
            }
            let Some(cur_uses) = uses.val_uses.get(cur.0 as usize) else {
                return false;
            };
            for &u in cur_uses {
                match u {
                    FieldRefUse::EdgeArg(param) => work.push(param),
                    FieldRefUse::Return | FieldRefUse::Escape => return false,
                    FieldRefUse::Op(use_op) => match &use_op.kind {
                        OpKind::Copy(src) | OpKind::Move(src) if *src == cur => {
                            let Some(r) = use_op.result else {
                                return false;
                            };
                            work.push(r);
                        }
                        OpKind::Cast {
                            kind: CastKind::Subtype,
                            v,
                            ..
                        } if *v == cur => {
                            let Some(r) = use_op.result else {
                                return false;
                            };
                            work.push(r);
                        }
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v,
                            to,
                            ..
                        } if *v == cur => {
                            let same_immut_ptr = matches!(
                                value::kind(table, table.peeled(*to)),
                                Some(TypeKind::RawPointer {
                                    pointee,
                                    mutable: false,
                                }) if table.peeled(*pointee) == want_elem
                            );
                            if !same_immut_ptr {
                                return false;
                            }
                            let Some(r) = use_op.result else {
                                return false;
                            };
                            work.push(r);
                        }
                        OpKind::SliceView { ptr, len } if *ptr == cur && *len != cur => {
                            let Some(res) = use_op.result else {
                                return false;
                            };
                            let Some(res_ty) = func.ty(res) else {
                                return false;
                            };
                            let Some(
                                TypeKind::Reference {
                                    pointee,
                                    mutable: false,
                                }
                                | TypeKind::RawPointer {
                                    pointee,
                                    mutable: false,
                                },
                            ) = value::kind(table, table.peeled(res_ty))
                            else {
                                return false;
                            };
                            let Some(TypeKind::Slice(el)) =
                                value::kind(table, table.peeled(*pointee))
                            else {
                                return false;
                            };
                            if table.peeled(*el) != want_elem {
                                return false;
                            }
                            saw_slice_view = true;
                        }
                        OpKind::Copy(_)
                        | OpKind::Move(_)
                        | OpKind::Cast { .. }
                        | OpKind::SliceView { .. }
                        | OpKind::Const(_)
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
                        | OpKind::Deref(_)
                        | OpKind::StoreThrough { .. }
                        | OpKind::Binary { .. }
                        | OpKind::Unary { .. }
                        | OpKind::Call { .. }
                        | OpKind::Intrinsic { .. }
                        | OpKind::Host { .. }
                        | OpKind::Drop { .. }
                        | OpKind::Assert { .. }
                        | OpKind::SpillRead(_)
                        | OpKind::SpillWrite { .. }
                        | OpKind::NativeMap(_)
                        | OpKind::NativeRc(_)
                        | OpKind::NativeVec(_)
                        | OpKind::SoaVec(_)
                        | OpKind::VtableEq { .. } => return false,
                    },
                }
            }
        }
        saw_slice_view
    }

    fn record_ref_to_raw_box(&mut self, op: &Op, from: TypeId, to: TypeId, from_pt: TypeId) {
        let table = self.env.table;
        if (table.is_indirect(from_pt) && value::is_slot_pointee(table, from_pt))
            || table.unsized_tail(from_pt).is_some()
        {
            if op
                .result
                .is_some_and(|r| self.direct_copy_casts.contains(&r))
            {
                self.acc.copy_one_boxed.record(
                    table,
                    self.env.pod_flat,
                    from_pt,
                    &mut self.acc.adt_inline_embeds,
                );
            } else {
                let from_immut_ref = matches!(
                    value::kind(table, table.peeled(from)),
                    Some(TypeKind::Reference { mutable: false, .. })
                );
                let to_immut_same_raw = matches!(
                    value::kind(table, table.peeled(to)),
                    Some(TypeKind::RawPointer {
                        pointee,
                        mutable: false,
                    }) if table.peeled(*pointee) == table.peeled(from_pt)
                );
                if from_immut_ref
                    && to_immut_same_raw
                    && !self.is_dyn_ty(from_pt)
                    && table.unsized_tail(from_pt).is_none()
                {
                    if let Some(r) = op.result {
                        match self.classify_identity_only_from_ref(r, from_pt) {
                            IdentityFromRefKind::StrictEqOnly => {
                                self.record_strict_eq_identity_ptr(from_pt);
                                return;
                            }
                            IdentityFromRefKind::MapKeyOnly => {
                                self.acc.has_identity_only_raw_ptrs = true;
                                self.acc.identity_map_key_ptrs.record(
                                    table,
                                    self.env.pod_flat,
                                    from_pt,
                                    &mut self.acc.adt_inline_embeds,
                                );
                                return;
                            }
                            IdentityFromRefKind::None => {}
                        }
                        if self.raw_ptr_only_immut_same_elem_slice_view(r, from_pt) {
                            self.acc.boxed.record(
                                table,
                                self.env.pod_flat,
                                from_pt,
                                &mut self.acc.adt_inline_embeds,
                            );
                            return;
                        }
                    }
                }
                self.mark(from_pt);
            }
        }
    }

    fn is_in_place_only_same_pointee(&mut self, op: &Op, from_pt: TypeId, to_pt: TypeId) -> bool {
        let table = self.env.table;
        table.peeled(from_pt) == table.peeled(to_pt)
            && op.result.is_some_and(|r| {
                let uses = self
                    .ref_uses
                    .get_or_insert_with(|| FnRefUses::build(self.env.func));
                raw_field_ptr_only_in_place_access(uses, table, self.env.interns, r)
            })
    }

    fn is_dealloc_only_raw_dyn_cast(
        &mut self,
        op: &Op,
        from_is_ref: bool,
        to_pt: Option<TypeId>,
        to_is_ref: bool,
    ) -> bool {
        !from_is_ref
            && !to_is_ref
            && to_pt.is_some_and(|tp| !self.is_dyn_ty(tp))
            && op.result.is_some_and(|r| {
                let uses = self
                    .ref_uses
                    .get_or_insert_with(|| FnRefUses::build(self.env.func));
                raw_dyn_cast_only_global_dealloc(
                    self.env.func,
                    uses,
                    self.env.table,
                    self.env.interns,
                    &self.val_defs,
                    r,
                )
            })
    }

    fn cast_may_produce_prefix_or_field_slot(
        &self,
        from_pt: TypeId,
        from_is_ref: bool,
        to_pt: TypeId,
        to_is_ref: bool,
    ) -> bool {
        let table = self.env.table;
        let from_peeled = table.peeled(from_pt);
        let to_peeled = table.peeled(to_pt);
        if from_peeled == to_peeled || table.is_zst(to_peeled) || self.is_dyn_ty(to_peeled) {
            return false;
        }
        if is_raw_slice_or_arr_elem_decay(table, from_pt, from_is_ref, to_pt, to_is_ref) {
            return false;
        }
        let is_byte_int = |ty: TypeId| {
            matches!(
                value::kind(table, table.peeled(ty)),
                Some(TypeKind::Integer {
                    width: mires_object::jir::types::IntWidth::W8,
                    ..
                })
            )
        };
        let benign_seq_or_str_cast = matches!(
            (
                value::kind(table, from_peeled),
                value::kind(table, to_peeled),
            ),
            (Some(TypeKind::Array { element, .. }), Some(TypeKind::Slice(el2)))
                if table.peeled(*element) == table.peeled(*el2)
        ) || matches!(
            value::kind(table, from_peeled),
            Some(TypeKind::Slice(elem)) if table.peeled(*elem) == to_peeled
        ) || matches!(
            value::kind(table, from_peeled),
            Some(TypeKind::Array { element, length })
                if *length > 0 && table.peeled(*element) == to_peeled
        ) || matches!(
            (
                value::kind(table, from_peeled),
                value::kind(table, to_peeled),
            ),
            (Some(TypeKind::Str), Some(TypeKind::Slice(el))) if is_byte_int(*el)
        ) || matches!(
            value::kind(table, from_peeled),
            Some(TypeKind::Str) if is_byte_int(to_peeled)
        ) || matches!(
            (
                value::kind(table, from_peeled),
                value::kind(table, to_peeled),
            ),
            (Some(TypeKind::Slice(el)), Some(TypeKind::Str)) if is_byte_int(*el)
        );
        if benign_seq_or_str_cast {
            return false;
        }
        let from_is_zero_size = table.get(from_peeled).and_then(|d| d.layout.size()) == Some(0);
        let to_is_nonzero_size = table
            .get(to_peeled)
            .and_then(|d| d.layout.size())
            .is_some_and(|s| s > 0);
        let from_unsized = !table.get(from_peeled).is_some_and(|d| d.layout.is_sized());
        let from_is_union = table.crosses_transparent_union(from_pt)
            || matches!(
                table.get(from_peeled).map(|d| &d.kind),
                Some(TypeKind::Adt {
                    kind: mires_object::jir::types::AdtKind::Union { .. },
                    ..
                })
            );
        table.is_indirect(from_peeled)
            || table.unsized_tail(from_peeled).is_some()
            || self.is_dyn_ty(from_peeled)
            || from_unsized
            || (from_is_zero_size && to_is_nonzero_size)
            || from_is_union
    }

    fn scan_pointer_coercion_cast(&mut self, op: &Op, v: ValueId, from: TypeId, to: TypeId) {
        let table = self.env.table;
        let to_dyn_principal = dyn_principal_of_target(table, to);
        let to_is_dyn = to_dyn_principal.is_some();
        if let Some(principal_opt) = to_dyn_principal {
            // Propagate `dyn_unref` backward across distinct `dyn -> dyn` pointer coercions
            // (e.g. `dyn Trait + Send -> dyn Trait`).
            match (dyn_principal_of_target(table, from), principal_opt) {
                (Some(Some(from_p)), Some(to_p)) if from_p != to_p => {
                    self.acc.dyn_upcast_edges.insert((from_p, to_p));
                }
                (Some(None), Some(_)) | (Some(Some(_)), None) => {
                    self.acc.any_opaque_dyn_unref = true;
                }
                _ => {}
            }
            // Unsizing `&T -> &dyn Trait` does not call `__rt.box` unless some reachable site
            // invokes `__rt.unref` on a `dyn` fat pointer of the same (or supertrait) principal.
            // Raw-pointer unsizes (`Box<T> -> Box<dyn Trait>`) also record into `copy_one_boxed`
            // so `BlkRegistered`/`Off` modes retain `_boxes` tracking for `_blk` recovery during
            // `Box<dyn Trait>::drop`.
            if let Some((src_pt, from_is_raw)) = peel_unsize_pointee(table, from) {
                match principal_opt {
                    Some(principal) => {
                        self.acc
                            .dyn_unsized_by_principal
                            .entry(principal)
                            .or_default()
                            .record(
                                table,
                                self.env.pod_flat,
                                src_pt,
                                &mut self.acc.adt_inline_embeds,
                            );
                        if table.is_zst(src_pt) {
                            self.acc
                                .dyn_unsized_zsts_by_principal
                                .entry(principal)
                                .or_default()
                                .insert(zst_key_of(table, src_pt));
                        }
                    }
                    None => {
                        self.acc.dyn_unsized.record(
                            table,
                            self.env.pod_flat,
                            src_pt,
                            &mut self.acc.adt_inline_embeds,
                        );
                        if table.is_zst(src_pt) {
                            self.acc.dyn_unsized_zsts.insert(zst_key_of(table, src_pt));
                        }
                    }
                }
                if from_is_raw {
                    self.acc.copy_one_boxed.record(
                        table,
                        self.env.pod_flat,
                        src_pt,
                        &mut self.acc.adt_inline_embeds,
                    );
                }
            } else {
                match principal_opt {
                    Some(principal) => {
                        let set = self
                            .acc
                            .dyn_unsized_by_principal
                            .entry(principal)
                            .or_default();
                        set.all_adts_boxed = true;
                        set.all_non_adt_boxed = true;
                        self.acc
                            .dyn_unsized_zsts_by_principal
                            .entry(principal)
                            .or_default()
                            .mark_all();
                    }
                    None => {
                        self.acc.dyn_unsized.all_adts_boxed = true;
                        self.acc.dyn_unsized.all_non_adt_boxed = true;
                        self.acc.dyn_unsized_zsts.mark_all();
                    }
                }
                self.acc.copy_one_boxed.all_adts_boxed = true;
                self.acc.copy_one_boxed.all_non_adt_boxed = true;
            }
        }
        let Some(from_pt) = value::pointee_of(table, from) else {
            return;
        };
        let from_is_ref = !value::is_raw(table, from);
        let to_pt = value::pointee_of(table, to);
        let to_is_ref = to_pt.is_some() && !value::is_raw(table, to);
        if self.is_dyn_ty(from_pt) {
            if let Some(tp) = to_pt.filter(|tp| self.is_dyn_ty(*tp)) {
                match (
                    dyn_principal_of_pointee(table, from_pt),
                    dyn_principal_of_pointee(table, tp),
                ) {
                    (Some(Some(from_p)), Some(Some(to_p))) if from_p != to_p => {
                        self.acc.dyn_upcast_edges.insert((from_p, to_p));
                    }
                    (Some(None), Some(Some(_))) | (Some(Some(_)), Some(None)) => {
                        self.acc.any_opaque_dyn_unref = true;
                    }
                    _ => {}
                }
            }
        }
        if self.is_dyn_ty(from_pt)
            && (!to_pt.is_some_and(|tp| self.is_dyn_ty(tp)) || (from_is_ref && !to_is_ref))
            && !self.is_dealloc_only_raw_dyn_cast(op, from_is_ref, to_pt, to_is_ref)
        {
            if self.safe_immut_dyn_downcast_targets(op, from, to).is_some() {
                return;
            }
            self.record_dyn_unref(from_pt);
        }
        let cast = CastPtrOperands {
            v,
            from_pt,
            from_is_ref,
            to_pt,
            to_is_ref,
        };
        if self.is_fmt_placeholder_only_zst_erasure(op, cast) {
            return;
        }
        if let Some(zkey) = self.zst_erasure_target_key(op, cast) {
            self.acc.zst_erased_refs.entry(zkey).or_default().record(
                table,
                self.env.pod_flat,
                from_pt,
                &mut self.acc.adt_inline_embeds,
            );
            return;
        }
        if from_is_ref && !to_is_ref {
            self.record_ref_to_raw_box(op, from, to, from_pt);
        }
        if !to_is_dyn {
            if let Some(tp) = to_pt {
                if is_direct_slot_pointee(table, from_pt) {
                    let fk = field_slot_key_of(table, from_pt);
                    let in_place_only = self.is_in_place_only_same_pointee(op, from_pt, tp);
                    if from_is_ref
                        && !to_is_ref
                        && !in_place_only
                        && ref_val_may_be_field_slot(self.env.func, table, &self.val_defs, v)
                    {
                        self.acc.ref_to_raw_slot_ptrs.insert(fk);
                    }
                    if table.is_zst(tp) {
                        self.acc
                            .slot_to_zst_edges
                            .insert((fk, zst_key_of(table, tp)));
                    } else if is_direct_slot_pointee(table, tp) {
                        let tk = field_slot_key_of(table, tp);
                        if fk != tk {
                            self.acc.slot_ptr_edges.insert((fk, tk));
                        }
                    } else {
                        self.acc.observed_slot_ptrs.insert(fk);
                    }
                }
                if table.peeled(from_pt) != table.peeled(tp)
                    && !is_raw_slice_or_arr_elem_decay(table, from_pt, from_is_ref, tp, to_is_ref)
                {
                    mark_weakmap_adt(table, from_pt, &mut self.acc.needs_weakmap_box);
                    mark_weakmap_adt(table, tp, &mut self.acc.needs_weakmap_box);
                }
                if !self.is_dealloc_only_raw_dyn_cast(op, from_is_ref, to_pt, to_is_ref)
                    && self.cast_may_produce_prefix_or_field_slot(
                        from_pt,
                        from_is_ref,
                        tp,
                        to_is_ref,
                    )
                {
                    self.acc.has_prefix_or_field_raw_ptrs = true;
                }
            }
        }
        if from_is_ref && !to_is_ref && is_zst_or_zst_slice(table, from_pt) {
            self.acc
                .ref_to_raw_zst_ptrs
                .insert(zst_key_of(table, from_pt));
        }
        if !from_is_ref && !to_is_dyn && is_zst_or_zst_slice(table, from_pt) {
            let fz = zst_key_of(table, from_pt);
            if let Some(tp) = to_pt.filter(|tp| is_zst_or_zst_slice(table, *tp)) {
                let tz = zst_key_of(table, tp);
                if fz != tz {
                    self.acc.zst_ptr_edges.insert((fz, tz));
                }
            } else {
                self.acc.observed_zst_ptrs.insert(fz);
            }
        }
    }

    fn scan_ptr_or_transmute_cast(
        &mut self,
        op: &Op,
        kind: &CastKind,
        v: ValueId,
        from: TypeId,
        to: TypeId,
    ) {
        let table = self.env.table;
        // Mirrors `lower/js/unsize.rs::try_transmute` (1-element array wrap/unwrap before wrapper
        // peeling): transmuting `T <-> [E; 1]` with `peeled(T) == peeled(E)` (e.g.
        // `&T -> [MaybeUninit<&T>; 1]` in `core::iter::once`) lowers directly to `[v]` / `v[0]`
        // without calling `__rt.box`, `__rt.unref`, or observing pointer identity.
        if *kind == CastKind::Transmute && is_single_elem_identity_array_transmute(table, from, to)
        {
            return;
        }
        let Some(from_pt) = value::pointee_of(table, from) else {
            if *kind == CastKind::Transmute {
                self.scan_transmute_non_ptr(from, to);
            }
            return;
        };
        let from_is_ref = !value::is_raw(table, from);
        let to_pt = value::pointee_of(table, to);
        let to_is_ref = to_pt.is_some() && !value::is_raw(table, to);
        if self.is_dyn_ty(from_pt) {
            if let Some(tp) = to_pt.filter(|tp| self.is_dyn_ty(*tp)) {
                match (
                    dyn_principal_of_pointee(table, from_pt),
                    dyn_principal_of_pointee(table, tp),
                ) {
                    (Some(Some(from_p)), Some(Some(to_p))) if from_p != to_p => {
                        self.acc.dyn_upcast_edges.insert((from_p, to_p));
                    }
                    (Some(None), Some(Some(_))) | (Some(Some(_)), Some(None)) => {
                        self.acc.any_opaque_dyn_unref = true;
                    }
                    _ => {}
                }
            }
        }
        if self.is_dyn_ty(from_pt)
            && (!to_pt.is_some_and(|tp| self.is_dyn_ty(tp)) || (from_is_ref && !to_is_ref))
            && (*kind == CastKind::PointerExposeProvenance
                || !self.is_dealloc_only_raw_dyn_cast(op, from_is_ref, to_pt, to_is_ref))
        {
            if *kind == CastKind::PtrToPtr
                && self.safe_immut_dyn_downcast_targets(op, from, to).is_some()
            {
                return;
            }
            let safe_immut_downcast = *kind == CastKind::PtrToPtr
                && matches!(
                    value::kind(table, table.peeled(from)),
                    Some(TypeKind::RawPointer { mutable: false, .. })
                )
                && matches!(
                    value::kind(table, table.peeled(to)),
                    Some(TypeKind::RawPointer { mutable: false, .. })
                )
                && to_pt
                    .zip(op.result)
                    .is_some_and(|(tp, res)| self.raw_ptr_only_immut_downcast_deref(res, tp));
            if safe_immut_downcast {
                return;
            }
            // `lower/js/ptr/cast/emit.rs` lowers raw `*const/*mut Struct<dyn Trait> -> *const/*mut T`
            // (where `table.unsized_tail(from_pt).is_some()`, e.g. `RcInner<dyn Any> -> RcInner<T>`
            // in `Rc::downcast` / `mires_rc_downcast_unchecked`) directly to `cast.value.$p` and
            // never invokes `__rt.unref`. Still continue to the remaining non-`dyn_unref` checks
            // below (e.g. weakmap tracking) rather than returning early.
            let unsized_tail_raw_thin = !from_is_ref
                && !to_is_ref
                && matches!(*kind, CastKind::PtrToPtr | CastKind::Transmute)
                && table.unsized_tail(from_pt).is_some()
                && to_pt.is_some_and(|tp| table.unsized_tail(tp).is_none() && !table.is_zst(tp));
            if !unsized_tail_raw_thin {
                self.record_dyn_unref(from_pt);
            }
        }
        let cast = CastPtrOperands {
            v,
            from_pt,
            from_is_ref,
            to_pt,
            to_is_ref,
        };
        if *kind != CastKind::PointerExposeProvenance {
            if self.is_fmt_placeholder_only_zst_erasure(op, cast) {
                return;
            }
            if let Some(zkey) = self.zst_erasure_target_key(op, cast) {
                self.acc.zst_erased_refs.entry(zkey).or_default().record(
                    table,
                    self.env.pod_flat,
                    from_pt,
                    &mut self.acc.adt_inline_embeds,
                );
                return;
            }
        }
        if from_is_ref && !to_is_ref {
            self.record_ref_to_raw_box(op, from, to, from_pt);
        }
        // Type-erased `*const ()` cast back to `*const T` calls `ref_to_raw(to, value)`;
        // `*const ()` -> `&T` does not.
        if table.is_zst(from_pt) && !to_is_ref {
            if let Some(tp) = to_pt {
                self.mark(tp);
            }
        }
        // Type-erasing `*const/mut T` to `*const/mut ()` calls `raw_to_ref(from, value)`,
        // unwrapping the slot to the bare JS object whose identity depends on `_boxes`.
        if to_pt.is_some_and(|tp| table.is_zst(tp))
            && table.is_indirect(from_pt)
            && value::is_slot_pointee(table, from_pt)
        {
            self.mark(from_pt);
        }
        self.scan_ptr_cast_slot_and_zst_obs(op, kind, cast);
    }

    fn scan_ptr_cast_slot_and_zst_obs(&mut self, op: &Op, kind: &CastKind, cast: CastPtrOperands) {
        let CastPtrOperands {
            v,
            from_pt,
            from_is_ref,
            to_pt,
            to_is_ref,
        } = cast;
        let table = self.env.table;
        let func = self.env.func;
        if is_direct_slot_pointee(table, from_pt) {
            let fk = field_slot_key_of(table, from_pt);
            let in_place_only = *kind == CastKind::PtrToPtr
                && to_pt.is_some_and(|tp| self.is_in_place_only_same_pointee(op, from_pt, tp));
            if from_is_ref
                && !to_is_ref
                && !in_place_only
                && ref_val_may_be_field_slot(func, table, &self.val_defs, v)
            {
                self.acc.ref_to_raw_slot_ptrs.insert(fk);
            }
            if *kind == CastKind::PointerExposeProvenance {
                if !op
                    .result
                    .is_some_and(|r| is_align_mask_or_null_check(func, r))
                {
                    self.acc.observed_slot_ptrs.insert(fk);
                }
            } else if let Some(tp) = to_pt {
                if table.is_zst(tp) {
                    self.acc
                        .slot_to_zst_edges
                        .insert((fk, zst_key_of(table, tp)));
                } else if is_direct_slot_pointee(table, tp) {
                    let tk = field_slot_key_of(table, tp);
                    if fk != tk {
                        self.acc.slot_ptr_edges.insert((fk, tk));
                        if *kind == CastKind::Transmute && from_is_ref {
                            self.acc.ref_to_raw_slot_ptrs.insert(fk);
                        }
                    }
                } else {
                    self.acc.observed_slot_ptrs.insert(fk);
                }
            } else if *kind == CastKind::Transmute {
                self.acc.observed_slot_ptrs.insert(fk);
            }
        }
        let same_non_zst_pt = to_pt
            .is_some_and(|tp| table.peeled(from_pt) == table.peeled(tp) && !table.is_zst(from_pt));
        let raw_slice_or_arr_elem_decay =
            matches!(kind, CastKind::PtrToPtr | CastKind::PointerCoercion)
                && to_pt.is_some_and(|tp| {
                    is_raw_slice_or_arr_elem_decay(table, from_pt, from_is_ref, tp, to_is_ref)
                });
        if *kind == CastKind::PointerExposeProvenance
            || (!same_non_zst_pt && !raw_slice_or_arr_elem_decay)
        {
            mark_weakmap_adt(table, from_pt, &mut self.acc.needs_weakmap_box);
            if let Some(tp) = to_pt {
                mark_weakmap_adt(table, tp, &mut self.acc.needs_weakmap_box);
            }
        }
        if matches!(kind, CastKind::PtrToPtr | CastKind::Transmute) {
            if let Some(tp) = to_pt {
                if !self.is_dealloc_only_raw_dyn_cast(op, from_is_ref, to_pt, to_is_ref)
                    && self.cast_may_produce_prefix_or_field_slot(
                        from_pt,
                        from_is_ref,
                        tp,
                        to_is_ref,
                    )
                {
                    self.acc.has_prefix_or_field_raw_ptrs = true;
                }
            }
        }
        if from_is_ref && !to_is_ref && is_zst_or_zst_slice(table, from_pt) {
            let fz = zst_key_of(table, from_pt);
            self.acc.ref_to_raw_zst_ptrs.insert(fz);
            if (*kind == CastKind::PointerExposeProvenance
                && !op
                    .result
                    .is_some_and(|r| is_align_mask_or_null_check(func, r)))
                || (*kind == CastKind::Transmute
                    && !to_pt.is_some_and(|tp| is_zst_or_zst_slice(table, tp)))
            {
                self.acc.observed_zst_ptrs.insert(fz);
            }
        }
        if !from_is_ref && is_zst_or_zst_slice(table, from_pt) {
            let fz = zst_key_of(table, from_pt);
            if *kind != CastKind::PointerExposeProvenance
                && to_pt.is_some_and(|tp| is_zst_or_zst_slice(table, tp))
            {
                if let Some(tp) = to_pt {
                    let tz = zst_key_of(table, tp);
                    if fz != tz {
                        self.acc.zst_ptr_edges.insert((fz, tz));
                    }
                }
            } else if let Some(orig_pt) = local_non_zst_ptr_origin(table, &self.val_defs, v) {
                self.mark(orig_pt);
                mark_weakmap_adt(table, orig_pt, &mut self.acc.needs_weakmap_box);
            } else {
                self.acc.observed_zst_ptrs.insert(fz);
            }
        }
    }

    fn scan_transmute_non_ptr(&mut self, from: TypeId, to: TypeId) {
        let table = self.env.table;
        // `niche_to_scalar` can unwrap `Option<&T>` and recurse into
        // `transmute_scalar(&T, *const T / usize)`.
        if let Some(TypeKind::Adt { kind, .. }) = table.get(table.peeled(from)).map(|d| &d.kind) {
            for_each_adt_field(kind, |field| {
                if !value::is_raw(table, field.ty) {
                    if let Some(pt) = value::pointee_of(table, field.ty) {
                        if self.is_dyn_ty(pt) {
                            self.record_dyn_unref(pt);
                        }
                        self.mark(pt);
                    }
                }
            });
        }
        mark_adt_ptr_fields_for_transmute(
            table,
            from,
            &mut self.acc.needs_weakmap_box,
            &mut self.acc.observed_zst_ptrs,
        );
        mark_adt_ptr_fields_for_transmute(
            table,
            to,
            &mut self.acc.needs_weakmap_box,
            &mut self.acc.observed_zst_ptrs,
        );
        if let Some(tp) = value::pointee_of(table, to) {
            mark_weakmap_adt(table, tp, &mut self.acc.needs_weakmap_box);
        }
    }

    fn scan_const(&mut self, op: &Op, tree: &ConstTree) {
        if let ConstTree::Global {
            target: GlobalReference::Static(_),
            ..
        } = tree
        {
            let table = self.env.table;
            // `constant.rs` lowers a raw pointer to an indirect static (`*mut S`) via
            // `__rt.box(S)`, so mark its pointee type as boxed.
            if let Some(res_ty) = op.result.and_then(|r| self.env.func.ty(r)) {
                if value::is_raw(table, res_ty) {
                    if let Some(pt) = value::pointee_of(table, res_ty) {
                        if table.is_indirect(pt) && value::is_slot_pointee(table, pt) {
                            self.mark(pt);
                            mark_weakmap_adt(table, pt, &mut self.acc.needs_weakmap_box);
                        }
                    }
                }
            }
        }
    }

    fn scan_borrow_view(&mut self, op: &Op, root: &Root, path: &[Proj]) {
        if self.env.is_drop_glue {
            return;
        }
        let table = self.env.table;
        let func = self.env.func;
        let pod_flat = self.env.pod_flat;
        if let Some((zkey, parent_ty)) = zst_field_boxed_container(func, table, root, path) {
            self.acc
                .zst_field_containers
                .entry(zkey)
                .or_default()
                .record(table, pod_flat, parent_ty, &mut self.acc.adt_inline_embeds);
        }
        let Some(res) = op.result else {
            return;
        };
        let Some((fkey, containers)) = field_slot_containers_of(func, table, root, path) else {
            return;
        };
        let uses = self.ref_uses.get_or_insert_with(|| FnRefUses::build(func));
        match &mut self.field_ref_mode {
            FieldRefSafetyMode::Resolved(safe_field_ref_params) => {
                if !field_ref_stays_safe(
                    uses,
                    table,
                    self.env.interns,
                    res,
                    *safe_field_ref_params,
                    false,
                ) {
                    insert_field_slot_containers(
                        table,
                        pod_flat,
                        fkey,
                        containers,
                        &mut self.acc.field_slot_containers,
                        &mut self.acc.adt_inline_embeds,
                    );
                }
            }
            FieldRefSafetyMode::CollectPending(pending) => {
                match extract_field_ref_deps(uses, table, self.env.interns, res, false) {
                    None => {
                        insert_field_slot_containers(
                            table,
                            pod_flat,
                            fkey,
                            containers,
                            &mut self.acc.field_slot_containers,
                            &mut self.acc.adt_inline_embeds,
                        );
                    }
                    Some(deps) if deps.is_empty() => {}
                    Some(deps) => {
                        let mut boxed_containers = BoxedSet::default();
                        for c in containers {
                            boxed_containers.record(
                                table,
                                pod_flat,
                                c,
                                &mut self.acc.adt_inline_embeds,
                            );
                        }
                        if !boxed_containers.is_empty() {
                            pending.push(PendingFieldSlotBorrow {
                                key: fkey,
                                containers: boxed_containers,
                                deps,
                            });
                        }
                    }
                }
            }
        }
    }

    /// Resolves whether an immutable `RawView { mutable: false }` projection path ending in
    /// `Proj::Deref` walks solely through safe references, global `Box`es, and field/downcast
    /// projections (never raw pointers, indices, or transparent unions) to dereference `&dyn Trait`
    /// or `Box<dyn Trait, Global>` (such as `struct Opaque(Box<dyn Any>); opaque.0.downcast_ref()`).
    fn raw_view_safe_immut_dyn_deref_source(&self, root_ty: TypeId, path: &[Proj]) -> bool {
        let table = self.env.table;
        let Some((Proj::Deref, prefix)) = path.split_last() else {
            return false;
        };
        let box_pointee = |ty: TypeId| -> Option<TypeId> {
            let desc = table.get(ty)?;
            if desc.candidate() != RepresentationCandidate::Box
                || desc.allocator() != AllocatorIdentity::Global
            {
                return None;
            }
            if let TypeKind::Adt { args, .. } = &desc.kind {
                args.first().copied()
            } else {
                None
            }
        };
        let mut cur_ty = root_ty;
        for proj in prefix {
            if table.crosses_transparent_union(cur_ty) {
                return false;
            }
            match proj {
                Proj::Field { ty, .. } => cur_ty = *ty,
                Proj::Downcast { .. } => {}
                Proj::Deref => {
                    let peeled = table.peeled(cur_ty);
                    if let Some(TypeKind::Reference { pointee, .. }) = value::kind(table, peeled) {
                        cur_ty = *pointee;
                    } else if let Some(pt) = box_pointee(cur_ty).or_else(|| box_pointee(peeled)) {
                        cur_ty = pt;
                    } else {
                        return false;
                    }
                }
                Proj::Index(_) | Proj::ConstantIndex { .. } | Proj::Subslice { .. } => {
                    return false;
                }
            }
        }
        if table.crosses_transparent_union(cur_ty) {
            return false;
        }
        let peeled = table.peeled(cur_ty);
        if let Some(TypeKind::Reference { pointee, .. }) = value::kind(table, peeled) {
            return self.is_dyn_ty(*pointee);
        }
        box_pointee(cur_ty)
            .or_else(|| box_pointee(peeled))
            .is_some_and(|pt| self.is_dyn_ty(pt))
    }

    /// Returns `true` when every transitive use of a raw `*const/*mut dyn Trait` value `start`
    /// stays strictly within dynamic drop (`OpKind::Drop` on `[Proj::Deref]`), layout queries
    /// (`size_of_val` / `align_of_val` / `min_align_of_val` / `PtrMetadata`), and global-allocator
    /// deallocation (`raw_dyn_cast_only_global_dealloc`), e.g. `Box<dyn Any>::drop` in drop glue.
    /// None of those operations invoke `__rt.unref` on the concrete payload.
    fn raw_dyn_ptr_only_drop_or_dealloc(&mut self, start: ValueId) -> bool {
        let table = self.env.table;
        let func = self.env.func;
        let interns = self.env.interns;
        let uses = self.ref_uses.get_or_insert_with(|| FnRefUses::build(func));
        let mut stack = vec![start];
        let mut seen = BTreeSet::new();
        let mut saw_sink = false;
        while let Some(cur) = stack.pop() {
            if !seen.insert(cur) {
                continue;
            }
            let Some(cur_uses) = uses.val_uses.get(cur.0 as usize) else {
                return false;
            };
            for &site in cur_uses {
                match site {
                    FieldRefUse::EdgeArg(param) => stack.push(param),
                    FieldRefUse::Return | FieldRefUse::Escape => return false,
                    FieldRefUse::Op(uop) => match &uop.kind {
                        OpKind::Copy(u) | OpKind::Move(u) if *u == cur => {
                            let Some(r) = uop.result else { return false };
                            stack.push(r);
                        }
                        OpKind::Cast {
                            kind: CastKind::Subtype,
                            v: u,
                            ..
                        } if *u == cur => {
                            let Some(r) = uop.result else { return false };
                            stack.push(r);
                        }
                        OpKind::Drop {
                            root: Root::Value(r),
                            path,
                            ..
                        } if *r == cur && (path.is_empty() || path.as_slice() == [Proj::Deref]) => {
                            saw_sink = true;
                        }
                        OpKind::Unary {
                            op: mires_object::jir::semantic::UnaryOp::PtrMetadata,
                            v: u,
                            ..
                        } if *u == cur => {
                            saw_sink = true;
                        }
                        OpKind::Intrinsic { name, args, .. }
                            if args.as_slice() == [cur]
                                && matches!(
                                    interns.str(*name),
                                    Some("size_of_val" | "align_of_val" | "min_align_of_val")
                                ) =>
                        {
                            saw_sink = true;
                        }
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr | CastKind::Transmute,
                            v: u,
                            to,
                            ..
                        } if *u == cur => {
                            let Some(res) = uop.result else { return false };
                            let Some(tp) = value::pointee_of(table, *to) else {
                                return false;
                            };
                            if matches!(
                                table.get(table.peeled(tp)).map(|d| &d.kind),
                                Some(TypeKind::Dynamic { .. })
                            ) {
                                if !value::is_raw(table, *to) {
                                    return false;
                                }
                                stack.push(res);
                            } else if value::is_raw(table, *to)
                                && raw_dyn_cast_only_global_dealloc(
                                    func,
                                    uses,
                                    table,
                                    interns,
                                    &self.val_defs,
                                    res,
                                )
                            {
                                saw_sink = true;
                            } else {
                                return false;
                            }
                        }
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
                        | OpKind::StoreThrough { .. }
                        | OpKind::Binary { .. }
                        | OpKind::Unary { .. }
                        | OpKind::Cast { .. }
                        | OpKind::Call { .. }
                        | OpKind::Intrinsic { .. }
                        | OpKind::Host { .. }
                        | OpKind::Drop { .. }
                        | OpKind::Assert { .. }
                        | OpKind::SpillRead(_)
                        | OpKind::SpillWrite { .. }
                        | OpKind::NativeMap(_)
                        | OpKind::NativeRc(_)
                        | OpKind::NativeVec(_)
                        | OpKind::SoaVec(_)
                        | OpKind::VtableEq { .. } => return false,
                    },
                }
            }
        }
        saw_sink
    }

    fn check_raw_view_root_dyn(&mut self, op: &Op, root: &Root, path: &[Proj]) -> bool {
        let table = self.env.table;
        let func = self.env.func;
        let root_ty = match root {
            Root::Cell(c) => func.cells.get(*c).map(|cell| cell.ty),
            Root::Value(v) => func.ty(*v),
        };
        if matches!(op.kind, OpKind::RawView { mutable: false, .. })
            && root_ty.is_some_and(|rt| self.raw_view_safe_immut_dyn_deref_source(rt, path))
            && op.result.is_some_and(|res| {
                func.ty(res)
                    .and_then(|t| value::pointee_of(table, t))
                    .is_some_and(|pt| self.is_dyn_ty(pt))
                    && self.safe_immut_dyn_downcast_from_raw_ptr(res).is_some()
            })
        {
            return true;
        }
        if op.result.is_some_and(|res| {
            func.ty(res)
                .and_then(|t| value::pointee_of(table, t))
                .is_some_and(|pt| self.is_dyn_ty(pt))
                && self.raw_dyn_ptr_only_drop_or_dealloc(res)
        }) {
            return true;
        }
        if let Some(rt) = root_ty {
            if self.is_dyn_ty(rt) {
                self.record_dyn_unref(rt);
            } else if let Some(pt) = value::pointee_of(table, rt).filter(|&pt| self.is_dyn_ty(pt)) {
                self.record_dyn_unref(pt);
            }
        }
        false
    }

    #[expect(
        clippy::too_many_lines,
        reason = "raw-view escape audit over all consumer OpKind variants including NativeVec"
    )]
    fn scan_raw_view(
        &mut self,
        block: &RBlock,
        op_idx: usize,
        op: &Op,
        root: &Root,
        path: &[Proj],
    ) {
        let table = self.env.table;
        let func = self.env.func;
        let pod_flat = self.env.pod_flat;
        let raw_view_use_kind = op.result.map_or(RawFieldPtrUseKind::Escapes, |r| {
            let pt_opt = func.ty(r).and_then(|t| value::pointee_of(table, t));
            let is_direct = pt_opt.is_some_and(|pt| is_direct_slot_pointee(table, pt));
            let direct_kind = if is_direct {
                classify_raw_field_ptr_uses(
                    self.ref_uses.get_or_insert_with(|| FnRefUses::build(func)),
                    table,
                    self.env.interns,
                    r,
                    Some((block, op_idx)),
                )
            } else {
                RawFieldPtrUseKind::Escapes
            };
            if direct_kind != RawFieldPtrUseKind::Escapes {
                direct_kind
            } else if pt_opt.is_some_and(|pt| {
                !table.is_zst(pt)
                    && value::is_slot_pointee(table, pt)
                    && !table.crosses_transparent_union(pt)
                    && table.unsized_tail(pt).is_none()
            }) {
                let uses = self.ref_uses.get_or_insert_with(|| FnRefUses::build(func));
                match classify_same_block_raw_to_ref_view(
                    uses,
                    table,
                    self.env.interns,
                    r,
                    block,
                    op_idx,
                ) {
                    Some(reborrows) => RawFieldPtrUseKind::SameBlockSafeReborrow(reborrows),
                    None => RawFieldPtrUseKind::Escapes,
                }
            } else {
                RawFieldPtrUseKind::Escapes
            }
        });
        let raw_view_in_place_only = !matches!(raw_view_use_kind, RawFieldPtrUseKind::Escapes);
        if !self.env.is_drop_glue {
            if let Some((zkey, parent_ty)) = zst_field_boxed_container(func, table, root, path) {
                self.acc
                    .zst_field_containers
                    .entry(zkey)
                    .or_default()
                    .record(table, pod_flat, parent_ty, &mut self.acc.adt_inline_embeds);
                self.acc.ref_to_raw_zst_ptrs.insert(zkey);
            }
            if let Some(res_pt) = op
                .result
                .and_then(|r| func.ty(r))
                .and_then(|t| value::pointee_of(table, t))
            {
                if is_zst_or_zst_slice(table, res_pt) {
                    self.acc
                        .ref_to_raw_zst_ptrs
                        .insert(zst_key_of(table, res_pt));
                } else if is_direct_slot_pointee(table, res_pt)
                    && !raw_view_in_place_only
                    && path_may_yield_field_slot(func, table, root, path)
                    && !op.result.is_some_and(|r| {
                        self.zst_erasure.direct_ref_casts.contains_key(&r)
                            && self.val_only_flows_to_fmt_placeholder(r)
                    })
                {
                    self.acc
                        .ref_to_raw_slot_ptrs
                        .insert(field_slot_key_of(table, res_pt));
                }
            }
        }
        if self.check_raw_view_root_dyn(op, root, path) {
            return;
        }
        if matches!(raw_view_use_kind, RawFieldPtrUseKind::Escapes)
            && raw_view_projects_non_transparent_field(func, table, root, path)
            && !op.result.is_some_and(|r| {
                func.ty(r)
                    .and_then(|t| value::pointee_of(table, t))
                    .is_some_and(|pt| table.is_zst(pt))
                    || (self.zst_erasure.direct_ref_casts.contains_key(&r)
                        && self.val_only_flows_to_fmt_placeholder(r))
            })
        {
            self.acc.has_prefix_or_field_raw_ptrs = true;
        }
        if !self.env.is_drop_glue {
            if !matches!(
                raw_view_use_kind,
                RawFieldPtrUseKind::SameBlockInPlace | RawFieldPtrUseKind::SameBlockSafeReborrow(_)
            ) {
                mark_raw_view_containers(
                    func,
                    table,
                    pod_flat,
                    root,
                    path,
                    &mut self.acc.raw_field_projected,
                    &mut self.acc.adt_inline_embeds,
                );
            }
            match &raw_view_use_kind {
                RawFieldPtrUseKind::Escapes => {
                    if let Some(fkey) = record_field_slot_containers(
                        func,
                        table,
                        pod_flat,
                        root,
                        path,
                        &mut self.acc.field_slot_containers,
                        &mut self.acc.adt_inline_embeds,
                    ) {
                        self.acc.ref_to_raw_slot_ptrs.insert(fkey);
                    }
                }
                RawFieldPtrUseKind::SameBlockSafeReborrow(reborrows) => {
                    // For a direct field-slot reborrow (e.g. `&*UnsafeCell::raw_get(&raw const
                    // self.value)` on `RefCell<i32>`), mirror `scan_borrow_view`: do NOT mark
                    // `ref_to_raw_slot_ptrs` or `raw_field_projected`, while still recording
                    // `field_slot_containers` whenever any safe reborrow is not proven safe.
                    if let Some((fkey, containers)) =
                        field_slot_containers_of(func, table, root, path)
                    {
                        let uses = self.ref_uses.get_or_insert_with(|| FnRefUses::build(func));
                        for &reborrow in reborrows {
                            match &mut self.field_ref_mode {
                                FieldRefSafetyMode::Resolved(safe_field_ref_params) => {
                                    if !field_ref_stays_safe(
                                        uses,
                                        table,
                                        self.env.interns,
                                        reborrow,
                                        *safe_field_ref_params,
                                        false,
                                    ) {
                                        insert_field_slot_containers(
                                            table,
                                            pod_flat,
                                            fkey,
                                            containers,
                                            &mut self.acc.field_slot_containers,
                                            &mut self.acc.adt_inline_embeds,
                                        );
                                        break;
                                    }
                                }
                                FieldRefSafetyMode::CollectPending(pending) => {
                                    match extract_field_ref_deps(
                                        uses,
                                        table,
                                        self.env.interns,
                                        reborrow,
                                        false,
                                    ) {
                                        None => {
                                            insert_field_slot_containers(
                                                table,
                                                pod_flat,
                                                fkey,
                                                containers,
                                                &mut self.acc.field_slot_containers,
                                                &mut self.acc.adt_inline_embeds,
                                            );
                                            break;
                                        }
                                        Some(deps) if deps.is_empty() => {}
                                        Some(deps) => {
                                            let mut boxed_containers = BoxedSet::default();
                                            for &c in &containers {
                                                boxed_containers.record(
                                                    table,
                                                    pod_flat,
                                                    c,
                                                    &mut self.acc.adt_inline_embeds,
                                                );
                                            }
                                            if !boxed_containers.is_empty() {
                                                pending.push(PendingFieldSlotBorrow {
                                                    key: fkey,
                                                    containers: boxed_containers,
                                                    deps,
                                                });
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                RawFieldPtrUseKind::InPlaceOnly | RawFieldPtrUseKind::SameBlockInPlace => {}
            }
        }
        if let Some(res) = op.result {
            if raw_view_may_box(func, table, root, path) {
                if let Some(pt) = func.ty(res).and_then(|t| value::pointee_of(table, t)) {
                    if self.is_dyn_ty(pt) {
                        self.record_dyn_unref(pt);
                    }
                    if let Some(&zkey) = self.zst_erasure.ref_casts.get(&res) {
                        if table.unsized_tail(pt).is_some()
                            || !self.val_only_flows_to_fmt_placeholder(res)
                        {
                            self.acc.zst_erased_refs.entry(zkey).or_default().record(
                                table,
                                pod_flat,
                                pt,
                                &mut self.acc.adt_inline_embeds,
                            );
                        }
                    } else if self.direct_copy_casts.contains(&res) {
                        self.acc.copy_one_boxed.record(
                            table,
                            pod_flat,
                            pt,
                            &mut self.acc.adt_inline_embeds,
                        );
                    } else if matches!(op.kind, OpKind::RawView { mutable: false, .. })
                        && !self.is_dyn_ty(pt)
                        && table.unsized_tail(pt).is_none()
                    {
                        match self.classify_identity_only_from_ref(res, pt) {
                            IdentityFromRefKind::StrictEqOnly => {
                                self.record_strict_eq_identity_ptr(pt);
                            }
                            IdentityFromRefKind::MapKeyOnly => {
                                self.acc.has_identity_only_raw_ptrs = true;
                                self.acc.identity_map_key_ptrs.record(
                                    table,
                                    pod_flat,
                                    pt,
                                    &mut self.acc.adt_inline_embeds,
                                );
                            }
                            IdentityFromRefKind::None => {
                                if self.raw_ptr_only_immut_same_elem_slice_view(res, pt) {
                                    self.acc.boxed.record(
                                        table,
                                        pod_flat,
                                        pt,
                                        &mut self.acc.adt_inline_embeds,
                                    );
                                } else {
                                    self.mark(pt);
                                }
                            }
                        }
                    } else {
                        self.mark(pt);
                    }
                }
            }
        }
    }

    fn scan_slice_view(&mut self, op: &Op, ptr: ValueId) {
        let table = self.env.table;
        // `ptr.rs` calls `ref_to_raw` when `ptr` is a reference to an indirect
        // non-array/slice/str pointee.
        if let Some(dt) = self.env.func.ty(ptr) {
            if let Some(pt) = value::pointee_of(table, dt) {
                let res_slice = op.result.and_then(|r| self.env.func.ty(r)).and_then(|rt| {
                    let (rp, res_mut) = match value::kind(table, table.peeled(rt)) {
                        Some(
                            TypeKind::Reference {
                                pointee, mutable, ..
                            }
                            | TypeKind::RawPointer {
                                pointee, mutable, ..
                            },
                        ) => (*pointee, *mutable),
                        _ => return None,
                    };
                    match value::kind(table, table.peeled(rp)) {
                        Some(TypeKind::Slice(el)) => Some((*el, res_mut)),
                        _ => None,
                    }
                });
                let is_ref = matches!(value::kind(table, dt), Some(TypeKind::Reference { .. }));
                let is_immut_ref = matches!(
                    value::kind(table, dt),
                    Some(TypeKind::Reference { mutable: false, .. })
                );
                let same_elem =
                    res_slice.is_some_and(|(el, _)| table.peeled(pt) == table.peeled(el));
                let res_is_immut_same_elem = res_slice
                    .is_some_and(|(el, res_mut)| !res_mut && table.peeled(pt) == table.peeled(el));
                let skip_weakmap = res_is_immut_same_elem
                    || (!is_ref
                        && same_elem
                        && is_known_buffer_elem_ptr(
                            self.env.func,
                            table,
                            self.env.interns,
                            &self.val_defs,
                            ptr,
                        ));
                if !skip_weakmap {
                    mark_weakmap_adt(table, pt, &mut self.acc.needs_weakmap_box);
                }
                if is_ref
                    && !matches!(
                        value::kind(table, table.peeled(pt)),
                        Some(TypeKind::Array { .. } | TypeKind::Slice(_) | TypeKind::Str)
                    )
                {
                    if is_immut_ref
                        && res_is_immut_same_elem
                        && !self.is_dyn_ty(pt)
                        && table.unsized_tail(pt).is_none()
                    {
                        self.acc.boxed.record(
                            table,
                            self.env.pod_flat,
                            pt,
                            &mut self.acc.adt_inline_embeds,
                        );
                    } else {
                        self.mark(pt);
                    }
                }
            }
        }
    }

    fn scan_binary(&mut self, bin_op: BinaryOp, lhs: ValueId, rhs: ValueId, ty: TypeId) {
        if !matches!(
            bin_op,
            BinaryOp::Eq
                | BinaryOp::Ne
                | BinaryOp::Lt
                | BinaryOp::Le
                | BinaryOp::Gt
                | BinaryOp::Ge
                | BinaryOp::Offset
        ) {
            return;
        }
        let table = self.env.table;
        if let Some(pt) = value::pointee_of(table, ty) {
            let skip_weakmap_for_buffer_offset = bin_op == BinaryOp::Offset
                && value::is_raw(table, ty)
                && is_known_buffer_elem_ptr(
                    self.env.func,
                    table,
                    self.env.interns,
                    &self.val_defs,
                    lhs,
                );
            if !skip_weakmap_for_buffer_offset {
                mark_weakmap_adt(table, pt, &mut self.acc.needs_weakmap_box);
            }
            let is_const_null = |v: ValueId| {
                matches!(
                    self.val_defs.get(v.0 as usize).copied().flatten(),
                    Some(OpKind::Const(ConstTree::Address(0)))
                )
            };
            if value::is_raw(table, ty) && is_zst_or_zst_slice(table, pt) {
                self.acc.observed_zst_ptrs.insert(zst_key_of(table, pt));
            } else if (matches!(
                bin_op,
                BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge
            ) || (matches!(bin_op, BinaryOp::Eq | BinaryOp::Ne)
                && value::is_raw(table, ty)
                && !is_const_null(lhs)
                && !is_const_null(rhs))
                || (bin_op == BinaryOp::Offset
                    && value::is_raw(table, ty)
                    && !skip_weakmap_for_buffer_offset))
                && is_direct_slot_pointee(table, pt)
            {
                self.acc
                    .observed_slot_ptrs
                    .insert(field_slot_key_of(table, pt));
            }
            if matches!(
                table.get(table.peeled(ty)).map(|d| &d.kind),
                Some(TypeKind::Reference { .. })
            ) {
                if self.is_dyn_ty(pt) {
                    self.record_dyn_unref(pt);
                }
                self.mark(pt);
            }
        }
    }

    fn scan_intrinsic(&mut self, op: &Op, name: StrId, args: &[ValueId]) {
        let table = self.env.table;
        let func = self.env.func;
        let id = IntrinsicId::from_interns(self.env.interns, name);
        if matches!(
            id,
            IntrinsicId::WriteViaMove
                | IntrinsicId::Copy
                | IntrinsicId::CopyNonOverlapping
                | IntrinsicId::TypedSwapNonOverlapping
                | IntrinsicId::VolatileStore
                | IntrinsicId::NontemporalStore
                | IntrinsicId::AtomicStore
                | IntrinsicId::AtomicRmw(_)
                | IntrinsicId::AtomicCmpXchg { .. }
                | IntrinsicId::AtomicOther
                | IntrinsicId::WriteBytes
                | IntrinsicId::VolatileMemOp
                | IntrinsicId::Transmute
                | IntrinsicId::TransmuteUnchecked
                | IntrinsicId::Unknown
        ) {
            for &arg in args {
                if let Some(arg_ty) = func.ty(arg) {
                    self.record_deref_slot_mutated_inline(arg_ty);
                }
            }
        }
        if id.is_transmute() {
            if let (Some(from_ty), Some(to_ty)) = (
                args.first().and_then(|&a| func.ty(a)),
                op.result.and_then(|r| func.ty(r)),
            ) {
                if let (Some(fp), Some(tp)) = (
                    value::pointee_of(table, from_ty),
                    value::pointee_of(table, to_ty),
                ) {
                    if self.cast_may_produce_prefix_or_field_slot(
                        fp,
                        !value::is_raw(table, from_ty),
                        tp,
                        !value::is_raw(table, to_ty),
                    ) {
                        self.acc.has_prefix_or_field_raw_ptrs = true;
                    }
                }
            }
        }
        if id.is_transmute() || id == IntrinsicId::PtrGuaranteedCmp || id.is_ptr_offset_from() {
            for &arg in args {
                if let Some(dt) = func.ty(arg) {
                    if let Some(pt) = value::pointee_of(table, dt) {
                        if self.is_dyn_ty(pt) {
                            self.record_dyn_unref(pt);
                        }
                        if !value::is_raw(table, dt) {
                            self.mark(pt);
                            if is_zst_or_zst_slice(table, pt) {
                                let zk = zst_key_of(table, pt);
                                self.acc.ref_to_raw_zst_ptrs.insert(zk);
                                self.acc.observed_zst_ptrs.insert(zk);
                            }
                            if id.is_transmute() && is_direct_slot_pointee(table, pt) {
                                let fk = field_slot_key_of(table, pt);
                                self.acc.ref_to_raw_slot_ptrs.insert(fk);
                                self.acc.observed_slot_ptrs.insert(fk);
                            }
                        }
                        if id.is_ptr_offset_from() && is_direct_slot_pointee(table, pt) {
                            self.acc
                                .observed_slot_ptrs
                                .insert(field_slot_key_of(table, pt));
                        }
                    }
                }
            }
        }
        let weakmap_benign = matches!(
            id,
            IntrinsicId::ReadViaCopy
                | IntrinsicId::VolatileLoad
                | IntrinsicId::PtrMetadata
                | IntrinsicId::SizeOfVal
                | IntrinsicId::AlignOfVal
                | IntrinsicId::DiscriminantValue
                | IntrinsicId::BlackBox
                | IntrinsicId::ColdPath
                | IntrinsicId::Prefetch
                | IntrinsicId::RustcPeek
                | IntrinsicId::Likely
                | IntrinsicId::Unlikely
                | IntrinsicId::Forget
                | IntrinsicId::SelectUnpredictable
                | IntrinsicId::IsValStaticallyKnown
                | IntrinsicId::UbChecks
                | IntrinsicId::ContractChecks
                | IntrinsicId::Assume
        );
        if !weakmap_benign {
            for &arg in args {
                if let Some(dt) = func.ty(arg) {
                    if let Some(pt) = value::pointee_of(table, dt) {
                        mark_weakmap_adt(table, pt, &mut self.acc.needs_weakmap_box);
                    } else if id.is_transmute() {
                        mark_adt_ptr_fields_for_transmute(
                            table,
                            dt,
                            &mut self.acc.needs_weakmap_box,
                            &mut self.acc.observed_zst_ptrs,
                        );
                    }
                }
            }
            if let Some(res_ty) = op.result.and_then(|r| func.ty(r)) {
                if let Some(pt) = value::pointee_of(table, res_ty) {
                    mark_weakmap_adt(table, pt, &mut self.acc.needs_weakmap_box);
                } else if id.is_transmute() {
                    mark_adt_ptr_fields_for_transmute(
                        table,
                        res_ty,
                        &mut self.acc.needs_weakmap_box,
                        &mut self.acc.observed_zst_ptrs,
                    );
                }
            }
        }
        let zst_benign = matches!(
            id,
            IntrinsicId::BlackBox
                | IntrinsicId::ColdPath
                | IntrinsicId::Prefetch
                | IntrinsicId::RustcPeek
                | IntrinsicId::Likely
                | IntrinsicId::Unlikely
                | IntrinsicId::Forget
                | IntrinsicId::SelectUnpredictable
                | IntrinsicId::IsValStaticallyKnown
                | IntrinsicId::UbChecks
                | IntrinsicId::ContractChecks
                | IntrinsicId::Assume
        );
        if !zst_benign {
            for &arg in args {
                if let Some(dt) = func.ty(arg) {
                    if value::is_raw(table, dt) {
                        if let Some(pt) = value::pointee_of(table, dt) {
                            if is_zst_or_zst_slice(table, pt) {
                                self.acc.observed_zst_ptrs.insert(zst_key_of(table, pt));
                            }
                        }
                    }
                }
            }
        }
    }

    fn scan_call(
        &mut self,
        result: Option<ValueId>,
        callee: &RCallee,
        semantic: &CallSemantic,
        args: &[ValueId],
    ) {
        let table = self.env.table;
        let func = self.env.func;
        if matches!(
            semantic,
            CallSemantic::Standard(
                StandardOperation::CellSwap
                    | StandardOperation::RefCellReplace
                    | StandardOperation::SliceSwap
                    | StandardOperation::SliceReverse
                    | StandardOperation::SliceRevSwap
                    | StandardOperation::SliceCopyFromSlice
                    | StandardOperation::SliceSort
                    | StandardOperation::SliceSortCmp
                    | StandardOperation::PtrSwapNonOverlapping
                    | StandardOperation::VecPush
                    | StandardOperation::VecPushMut
                    | StandardOperation::VecPop
                    | StandardOperation::VecClear
                    | StandardOperation::VecRemove
                    | StandardOperation::VecSwapRemove
                    | StandardOperation::VecInsert
                    | StandardOperation::VecTruncate
                    | StandardOperation::VecResize
                    | StandardOperation::VecSplitOff
                    | StandardOperation::VecAppend
                    | StandardOperation::VecExtendFromSlice
                    | StandardOperation::VecExtendFromVec
                    | StandardOperation::VecReplace
                    | StandardOperation::VecMemSwap
                    | StandardOperation::NativeVecPush
                    | StandardOperation::NativeVecPushMut
                    | StandardOperation::NativeVecPop
            )
        ) {
            for &arg in args {
                if let Some(arg_ty) = func.ty(arg) {
                    self.record_deref_slot_mutated_inline(arg_ty);
                    let inner_ty = value::pointee_of(table, table.peeled(arg_ty)).unwrap_or(arg_ty);
                    if let Some(TypeKind::Adt {
                        args: type_args, ..
                    }) = table.get(table.peeled(inner_ty)).map(|d| &d.kind)
                    {
                        for &ta in type_args {
                            self.record_slot_mutated_inline(ta);
                        }
                    }
                }
            }
        }
        if !matches!(callee, RCallee::Direct { .. } | RCallee::Nop) {
            for &arg in args {
                if let Some(arg_ty) = func.ty(arg) {
                    if let Some(
                        TypeKind::Reference {
                            pointee,
                            mutable: true,
                        }
                        | TypeKind::RawPointer {
                            pointee,
                            mutable: true,
                        },
                    ) = table.get(table.peeled(arg_ty)).map(|d| &d.kind)
                    {
                        self.record_slot_mutated_inline(*pointee);
                    }
                }
            }
        }
        match callee {
            RCallee::Virtual { .. } => {
                // `call/mod.rs` emits `__rt.unref` for owned by-value `dyn` receivers AND raw-ptr
                // `dyn` receivers (`Box<dyn Trait>`, `Pin<Box<dyn Trait>>`, `*[const|mut] dyn T`).
                if let Some(ty) = args.first().and_then(|a| func.ty(*a)) {
                    if self.is_dyn_ty(ty) {
                        self.record_dyn_unref(ty);
                    } else if let Some(TypeKind::RawPointer { pointee, .. }) =
                        table.get(table.peeled(ty)).map(|d| &d.kind)
                    {
                        if self.is_dyn_ty(*pointee) {
                            self.record_dyn_unref(*pointee);
                        }
                    }
                }
            }
            RCallee::Runtime { member, .. } => {
                if self.env.interns.str(*member) == Some("prefix") {
                    self.acc.has_prefix_or_field_raw_ptrs = true;
                }
                if matches!(
                    self.env.interns.str(*member),
                    Some(
                        "box"
                            | "unref"
                            | "tail_ref"
                            | "tail_slice"
                            | "addr"
                            | "ptr_eq"
                            | "ptr_cmp"
                            | "offset_from"
                    )
                ) {
                    self.acc.boxed.all_adts_boxed = true;
                    self.acc.boxed.all_non_adt_boxed = true;
                }
                self.mark_raw_call_args(args);
            }
            RCallee::Foreign { .. } => self.mark_raw_call_args(args),
            RCallee::Direct { .. } | RCallee::Indirect { .. } | RCallee::Nop => {}
        }
        if let CallSemantic::Standard(
            op @ (StandardOperation::NativeRcAsPtr
            | StandardOperation::NativeRcIntoRaw
            | StandardOperation::NativeRcFromRaw
            | StandardOperation::NativeWeakAsPtr
            | StandardOperation::NativeWeakIntoRaw
            | StandardOperation::NativeWeakFromRaw),
        ) = semantic
        {
            if matches!(
                op,
                StandardOperation::NativeRcAsPtr
                    | StandardOperation::NativeRcIntoRaw
                    | StandardOperation::NativeWeakAsPtr
                    | StandardOperation::NativeWeakIntoRaw
            ) {
                self.acc.has_prefix_or_field_raw_ptrs = true;
            }
            let rc_or_weak_ty = if matches!(
                op,
                StandardOperation::NativeRcFromRaw | StandardOperation::NativeWeakFromRaw
            ) {
                result.and_then(|r| func.ty(r))
            } else {
                args.first()
                    .and_then(|&a| func.ty(a))
                    .map(|ty| value::pointee_of(table, table.peeled(ty)).unwrap_or(ty))
            };
            if let Some(outer_ty) = rc_or_weak_ty {
                let pointee =
                    crate::analysis::heap::native_rc::global_rc_or_weak_pointee_and_inner(
                        table,
                        outer_ty,
                        &BTreeSet::new(),
                    )
                    .map(|(pt, _)| pt)
                    .or_else(|| {
                        if let Some(TypeKind::Adt {
                            args: type_args, ..
                        }) = table.get(outer_ty).map(|d| &d.kind)
                        {
                            type_args.first().copied()
                        } else {
                            None
                        }
                    });
                if let Some(pointee) = pointee {
                    let peeled_pt = table.peeled(pointee);
                    if self.is_dyn_ty(peeled_pt) {
                        self.acc.has_identity_only_raw_ptrs = true;
                        self.record_dyn_unref(peeled_pt);
                    } else if let Some(TypeKind::Slice(elem)) =
                        table.get(peeled_pt).map(|d| &d.kind)
                    {
                        self.acc.has_identity_only_raw_ptrs = true;
                        self.acc
                            .boxed
                            .boxed_array_elems
                            .insert(crate::analysis::heap::non_adt_elem_key(table, *elem));
                    } else if !table.is_zst(peeled_pt)
                        && table.is_indirect(peeled_pt)
                        && value::is_slot_pointee(table, peeled_pt)
                    {
                        self.acc.has_identity_only_raw_ptrs = true;
                        self.mark(peeled_pt);
                    }
                }
            }
        }
        if matches!(
            semantic,
            CallSemantic::Standard(StandardOperation::TypedDeallocRaw)
        ) {
            if let Some(dt) = args.first().and_then(|a| func.ty(*a)) {
                if let Some(pt) = value::pointee_of(table, dt) {
                    mark_weakmap_adt(table, pt, &mut self.acc.needs_weakmap_box);
                }
            }
        }
    }

    fn mark_raw_call_args(&mut self, args: &[ValueId]) {
        let table = self.env.table;
        for &arg in args {
            if let Some(dt) = self.env.func.ty(arg) {
                if value::is_raw(table, dt) {
                    if let Some(pt) = value::pointee_of(table, dt) {
                        mark_weakmap_adt(table, pt, &mut self.acc.needs_weakmap_box);
                        if is_zst_or_zst_slice(table, pt) {
                            self.acc.observed_zst_ptrs.insert(zst_key_of(table, pt));
                        }
                    }
                }
            }
        }
    }
}

/// Returns `true` for a sized ZST (`()`, `[T; 0]`, `[(); N]`, empty structs) or an unsized slice
/// of ZST elements (`[()]`, `[Align32Zst]`). Needed because `TypeTable::is_zst` is `false` for
/// unsized `[Z]` slices, yet `slice::as_ptr` (`&[Z] -> *const Z`) and raw slice casts observe the
/// underlying ZST element key via `zst_key_of`.
fn is_zst_or_zst_slice(table: &TypeTable, ty: TypeId) -> bool {
    if table.is_zst(ty) {
        return true;
    }
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Slice(elem)) if table.is_zst(*elem)
    )
}

/// Recognizes `core::fmt::rt::ArgumentType::Placeholder { value, formatter, .. }` purely from
/// `TypeTable` + `Interns` without relying on optional `TypeDescriptor::name`:
/// - `variants` is `[Placeholder, Count]`,
/// - `formatter` is a `FnPtr { sig }` whose return type `sig.output` is `core::result::Result`
///   (`EnumBoundaryKind::Result`, set exclusively from rustc's `sym::Result` diagnostic item),
/// - `ArgumentType.def.crate_id == result_def.crate_id`, proving `ArgumentType` lives in `core`
///   identically across Monolithic and ThinLTO scans and failing closed on fake user-crate enums.
fn is_named_core_fmt_placeholder(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    variant: u32,
) -> Option<(usize, usize)> {
    if variant != 0 {
        return None;
    }
    let peeled = table.peeled(ty);
    let desc = table.get(peeled)?;
    let TypeKind::Adt {
        def,
        kind: mires_object::jir::types::AdtKind::Enum { variants, .. },
        ..
    } = &desc.kind
    else {
        return None;
    };
    if variants.len() != 2 {
        return None;
    }
    let v0 = &variants[mires_object::jir::types::VariantIdx(0)];
    let v1 = &variants[mires_object::jir::types::VariantIdx(1)];
    if interns.str(v0.name) != Some("Placeholder") || interns.str(v1.name) != Some("Count") {
        return None;
    }
    let mut value_idx = None;
    let mut formatter_idx = None;
    let mut formatter_sig = None;
    for (idx, field) in v0.fields.iter().enumerate() {
        match field.key {
            mires_object::jir::types::FieldKey::Name(name)
                if interns.str(name) == Some("value") =>
            {
                if !matches!(
                    value::kind(table, table.peeled(field.ty)),
                    Some(TypeKind::RawPointer { .. })
                ) {
                    return None;
                }
                value_idx = Some(idx);
            }
            mires_object::jir::types::FieldKey::Name(name)
                if interns.str(name) == Some("formatter") =>
            {
                let Some(TypeKind::FnPtr { sig }) = value::kind(table, table.peeled(field.ty))
                else {
                    return None;
                };
                formatter_idx = Some(idx);
                formatter_sig = Some(*sig);
            }
            mires_object::jir::types::FieldKey::Name(_)
            | mires_object::jir::types::FieldKey::Index(_)
            | mires_object::jir::types::FieldKey::Transparent => {
                if !table.is_zst(field.ty) {
                    return None;
                }
            }
        }
    }
    let sig_desc = interns.sig(formatter_sig?)?;
    let TypeKind::Adt {
        def: out_def,
        kind: mires_object::jir::types::AdtKind::Enum { meta: out_meta, .. },
        ..
    } = value::kind(table, table.peeled(sig_desc.output))?
    else {
        return None;
    };
    if out_meta.boundary_kind != mires_object::jir::types::EnumBoundaryKind::Result
        || out_def.crate_id != def.crate_id
    {
        return None;
    }
    Some((value_idx?, formatter_idx?))
}

fn has_concrete_formatter_fn(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    val_defs: &[Option<&OpKind>],
    mut v: ValueId,
) -> bool {
    for _ in 0..16 {
        if let Some(ty) = func.ty(v) {
            if matches!(
                value::kind(table, table.peeled(ty)),
                Some(TypeKind::FnDef {
                    instance: Some(_),
                    ..
                })
            ) {
                return true;
            }
        }
        let Some(def) = val_defs.get(v.0 as usize).copied().flatten() else {
            return false;
        };
        match def {
            OpKind::Copy(src) | OpKind::Move(src) => v = *src,
            OpKind::CellLoad(cell) => {
                let mut stored: Option<ValueId> = None;
                let mut count = 0u32;
                let mut has_view = false;
                for blk in &func.blocks {
                    for op in blk.all_ops() {
                        match &op.kind {
                            OpKind::CellStore { cell: c, v: val } if *c == *cell => {
                                count = count.saturating_add(1);
                                if stored.is_none() {
                                    stored = Some(*val);
                                }
                            }
                            OpKind::BorrowView {
                                root: Root::Cell(c),
                                ..
                            }
                            | OpKind::RawView {
                                root: Root::Cell(c),
                                ..
                            } if *c == *cell => {
                                has_view = true;
                            }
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
                            | OpKind::StoreThrough { .. }
                            | OpKind::Binary { .. }
                            | OpKind::Unary { .. }
                            | OpKind::Cast { .. }
                            | OpKind::Call { .. }
                            | OpKind::Intrinsic { .. }
                            | OpKind::Host { .. }
                            | OpKind::Drop { .. }
                            | OpKind::Assert { .. }
                            | OpKind::SpillRead(_)
                            | OpKind::SpillWrite { .. }
                            | OpKind::NativeMap(_)
                            | OpKind::NativeRc(_)
                            | OpKind::NativeVec(_)
                            | OpKind::SoaVec(_)
                            | OpKind::VtableEq { .. } => {}
                        }
                    }
                }
                if count != 1 || has_view {
                    return false;
                }
                let Some(src) = stored else {
                    return false;
                };
                v = src;
            }
            OpKind::Cast {
                kind:
                    CastKind::Transmute
                    | CastKind::PointerCoercion
                    | CastKind::FnPtrToPtr
                    | CastKind::PtrToPtr
                    | CastKind::Subtype,
                v: src,
                ..
            } => v = *src,
            OpKind::Intrinsic { name, args, .. }
                if args.len() == 1
                    && matches!(
                        interns.str(*name),
                        Some("transmute" | "transmute_unchecked")
                    ) =>
            {
                v = args[0];
            }
            OpKind::Const(ConstTree::Global {
                target: GlobalReference::Function(_),
                offset: 0,
            }) => return true,
            OpKind::Const(_)
            | OpKind::Aggregate { .. }
            | OpKind::Repeat { .. }
            | OpKind::Field { .. }
            | OpKind::SetField { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellStore { .. }
            | OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
            | OpKind::Deref(_)
            | OpKind::StoreThrough { .. }
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Cast { .. }
            | OpKind::Call { .. }
            | OpKind::Intrinsic { .. }
            | OpKind::Host { .. }
            | OpKind::Drop { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_)
            | OpKind::VtableEq { .. } => return false,
        }
    }
    false
}

/// Returns `true` when `RawView` on `(root, path)` projects a non-transparent `Proj::Field`
/// (not subsequently overwritten by a `Proj::Deref`, `Proj::Index`, `Proj::ConstantIndex`, or
/// `Proj::Subslice`), which lowers to a string-keyed field slot `{ $b, $o: "field", ... }`.
fn raw_view_projects_non_transparent_field(
    func: &Func,
    table: &TypeTable,
    root: &Root,
    path: &[Proj],
) -> bool {
    let mut ty = match root {
        Root::Cell(c) => match func.cells.get(*c) {
            Some(cell) => cell.ty,
            None => return true,
        },
        Root::Value(v) => match func.ty(*v) {
            Some(t) => t,
            None => return true,
        },
    };
    let mut variant: Option<u32> = None;
    let mut has_non_transparent_field = false;
    for proj in path {
        match *proj {
            Proj::Downcast { variant: v } => {
                variant = Some(v);
            }
            Proj::Deref => {
                has_non_transparent_field = false;
                let Some(pointee) = value::pointee_of(table, ty) else {
                    return true;
                };
                ty = pointee;
                variant = None;
            }
            Proj::Field {
                field,
                ty: field_ty,
            } => {
                let Some(desc) = table.field(
                    ty,
                    variant.map(mires_object::jir::types::VariantIdx),
                    mires_object::jir::types::FieldIdx(field),
                ) else {
                    return true;
                };
                if !matches!(desc.key, mires_object::jir::types::FieldKey::Transparent) {
                    has_non_transparent_field = true;
                }
                ty = field_ty;
                variant = None;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                has_non_transparent_field = false;
                let Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) =
                    value::kind(table, table.peeled(ty))
                else {
                    return true;
                };
                ty = *element;
                variant = None;
            }
            Proj::Subslice { .. } => {
                has_non_transparent_field = false;
                variant = None;
            }
        }
    }
    has_non_transparent_field
}

/// Raw slice/array-to-element decay (`*const [T] -> *const T`, `*const [T; N] -> *const T`)
/// extracts `{ $b, $o }` from an existing backing buffer without consulting `_boxes` or retyping.
fn is_raw_slice_or_arr_elem_decay(
    table: &TypeTable,
    from_pt: TypeId,
    from_is_ref: bool,
    to_pt: TypeId,
    to_is_ref: bool,
) -> bool {
    !from_is_ref
        && !to_is_ref
        && !table.is_zst(to_pt)
        && matches!(
            value::kind(table, table.peeled(from_pt)),
            Some(TypeKind::Slice(elem) | TypeKind::Array { element: elem, .. })
                if table.peeled(*elem) == table.peeled(to_pt)
        )
}

fn is_single_elem_identity_array_transmute(table: &TypeTable, from: TypeId, to: TypeId) -> bool {
    if table.is_zst(from) || table.is_zst(to) {
        return false;
    }
    if let Some(TypeKind::Array {
        element: to_element,
        length: 1,
    }) = value::kind(table, table.peeled(to))
    {
        if table.peeled(from) == table.peeled(*to_element) {
            return true;
        }
    }
    if let Some(TypeKind::Array {
        element: from_element,
        length: 1,
    }) = value::kind(table, table.peeled(from))
    {
        if table.peeled(*from_element) == table.peeled(to) {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod scanner_slice_view_tests {
    use super::*;
    use mires_jir_ssa::repr::{FuncBuilder, OpKind, RTerm};
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::OriginId;
    use mires_object::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature};
    use mires_object::jir::types::{
        AdtKind, IntWidth, JsFacts, LayoutFacts, NominalAbi, PinnedBoundary, StructBoundaryKind,
        StructCandidate, StructMeta, TypeDescriptor, TypeId, TypeKind,
    };

    #[test]
    fn immutable_string_slice_view_skips_weakmap_box_while_mutable_from_mut_marks_it() {
        let mut interns = Interns::new();
        let nz4 = std::num::NonZeroU64::new(4).unwrap();
        let t_usize = TypeId(1);
        let t_string = TypeId(2);
        let t_ref_str = TypeId(3);
        let t_mut_str = TypeId(4);
        let t_slice_str = TypeId(5);
        let t_ref_slice_str = TypeId(6);
        let t_mut_slice_str = TypeId(7);
        let str_def = DefinitionId {
            crate_id: 2,
            local_hash: 7,
        };
        let s_string = interns.intern_str("String");

        interns.types.insert(TypeDescriptor {
            id: t_usize,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(t_usize),
        });
        interns.types.insert(TypeDescriptor {
            id: t_string,
            name: None,
            kind: TypeKind::Adt {
                def: str_def,
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_string,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::String,
                        boundary_kind: StructBoundaryKind::String,
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(12, nz4),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_string)
            },
        });
        for (tid, mutable) in [(t_ref_str, false), (t_mut_str, true)] {
            interns.types.insert(TypeDescriptor {
                id: tid,
                name: None,
                kind: TypeKind::Reference {
                    pointee: t_string,
                    mutable,
                },
                layout: LayoutFacts::sized(4, nz4),
                js: JsFacts::plain(tid),
            });
        }
        interns.types.insert(TypeDescriptor {
            id: t_slice_str,
            name: None,
            kind: TypeKind::Slice(t_string),
            layout: LayoutFacts::unsized_layout(0, nz4),
            js: JsFacts::plain(t_slice_str),
        });
        for (tid, mutable) in [(t_ref_slice_str, false), (t_mut_slice_str, true)] {
            interns.types.insert(TypeDescriptor {
                id: tid,
                name: None,
                kind: TypeKind::Reference {
                    pointee: t_slice_str,
                    mutable,
                },
                layout: LayoutFacts::sized(8, nz4),
                js: JsFacts::plain(tid),
            });
        }

        let scan_case = |ptr_ty: TypeId, out_ty: TypeId| {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 1,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![ptr_ty, t_usize],
                    result: out_ty,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let p = b.param(ptr_ty, OriginId(0));
            let len = b.param(t_usize, OriginId(0));
            let e = FuncBuilder::ENTRY;
            let sv = b.op(e, OpKind::SliceView { ptr: p, len }, out_ty, OriginId(0));
            b.terminate(e, RTerm::Return(Some(sv)));
            let func = b.finish();
            let mut acc = BoxScanAcc::default();
            scan_func_for_boxes_with_tails(
                BoxScanEnv {
                    func: &func,
                    table: &interns.types,
                    interns: &interns,
                    is_drop_glue: false,
                    tail_ptrs: None,
                    pod_flat: None,
                },
                None,
                &mut acc,
            );
            acc.needs_weakmap_box.contains(&str_def)
        };

        assert!(
            !scan_case(t_ref_str, t_ref_slice_str),
            "immutable SliceView(&String) -> &[String] must not force String into _boxes WeakMap"
        );
        assert!(
            scan_case(t_mut_str, t_mut_slice_str),
            "mutable SliceView(&mut String) -> &mut [String] must stay fail-closed in _boxes WeakMap"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "constructs Box<dyn Any> multi-step RawView, downcast_mut, and fail-closed negative fixtures"
    )]
    fn dyn_downcast_box_raw_view_and_mut_reborrow_avoid_dyn_unref_and_fail_closed() {
        use mires_jir_ssa::repr::{FuncBuilder, OpKind, Proj, RTerm, Root};
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::interns::Interns;
        use mires_object::jir::origin::OriginId;
        use mires_object::jir::semantic::{
            AbiSignature, CastKind, DefinitionId, ItemId, Signature,
        };
        use mires_object::jir::types::{
            AdtKind, FieldDescriptor, FieldKey, HeapAllocator, IntWidth, JsFacts, LayoutFacts,
            NominalAbi, PinnedBoundary, StructCandidate, StructMeta, TypeDescriptor, TypeId,
            TypeKind,
        };
        use std::num::NonZeroU64;

        let nz4 = NonZeroU64::new(4).unwrap();
        let nz8 = NonZeroU64::new(8).unwrap();
        let mut interns = Interns::default();
        let s_props = interns.intern_str("Props");
        let s_box = interns.intern_str("Box");
        let s_opaque = interns.intern_str("Opaque");
        let s_a = interns.intern_str("a");
        let s_b = interns.intern_str("b");
        let s_inner = interns.intern_str("0");

        let any_def = DefinitionId {
            crate_id: 2,
            local_hash: 0xA001,
        };
        let props_def = DefinitionId {
            crate_id: 9,
            local_hash: 0xB001,
        };
        let box_def = DefinitionId {
            crate_id: 3,
            local_hash: 0xC001,
        };
        let opaque_def = DefinitionId {
            crate_id: 9,
            local_hash: 0xD001,
        };

        let t_unit = TypeId(10);
        let t_u32 = TypeId(11);
        let t_props = TypeId(12);
        let t_dyn_any = TypeId(13);
        let t_box_dyn = TypeId(14);
        let t_opaque = TypeId(15);
        let t_ref_opaque = TypeId(16);
        let t_ref_mut_dyn = TypeId(17);
        let t_ref_dyn = TypeId(18);
        let t_ptr_const_dyn = TypeId(19);
        let t_ptr_mut_dyn = TypeId(20);
        let t_ptr_const_props = TypeId(21);
        let t_ptr_mut_props = TypeId(22);
        let t_ref_props = TypeId(23);
        let t_ref_mut_props = TypeId(24);
        let t_ptr_const_box_dyn = TypeId(25);

        interns.types.insert(TypeDescriptor {
            id: t_unit,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::sized(0, NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(t_unit),
        });
        interns.types.insert(TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(t_u32),
        });
        let mut js_props = JsFacts::plain(t_props);
        js_props.is_indirect = true;
        interns.types.insert(TypeDescriptor {
            id: t_props,
            name: Some(s_props),
            kind: TypeKind::Adt {
                def: props_def,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_props,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_a),
                            ty: t_u32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_b),
                            ty: t_u32,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, nz4),
            js: js_props,
        });
        interns.types.insert(TypeDescriptor {
            id: t_dyn_any,
            name: None,
            kind: TypeKind::Dynamic {
                principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    any_def,
                )),
                auto: Vec::new(),
            },
            layout: LayoutFacts::unsized_layout(0, nz4),
            js: JsFacts::plain(t_dyn_any),
        });
        interns.types.insert(TypeDescriptor {
            id: t_box_dyn,
            name: Some(s_box),
            kind: TypeKind::Adt {
                def: box_def,
                args: vec![t_dyn_any],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_box,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Box(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(8, nz4),
            js: JsFacts::plain(t_box_dyn),
        });
        let mut js_opaque = JsFacts::plain(t_opaque);
        js_opaque.is_indirect = true;
        interns.types.insert(TypeDescriptor {
            id: t_opaque,
            name: Some(s_opaque),
            kind: TypeKind::Adt {
                def: opaque_def,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_opaque,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_inner),
                        ty: t_box_dyn,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, nz4),
            js: js_opaque,
        });
        for (tid, pointee, mutable) in [
            (t_ref_opaque, t_opaque, false),
            (t_ref_dyn, t_dyn_any, false),
            (t_ref_mut_dyn, t_dyn_any, true),
            (t_ref_props, t_props, false),
            (t_ref_mut_props, t_props, true),
        ] {
            interns.types.insert(TypeDescriptor {
                id: tid,
                name: None,
                kind: TypeKind::Reference { pointee, mutable },
                layout: LayoutFacts::sized(if pointee == t_dyn_any { 8 } else { 4 }, nz4),
                js: JsFacts::plain(tid),
            });
        }
        for (tid, pointee, mutable) in [
            (t_ptr_const_dyn, t_dyn_any, false),
            (t_ptr_mut_dyn, t_dyn_any, true),
            (t_ptr_const_props, t_props, false),
            (t_ptr_mut_props, t_props, true),
            (t_ptr_const_box_dyn, t_box_dyn, false),
        ] {
            interns.types.insert(TypeDescriptor {
                id: tid,
                name: None,
                kind: TypeKind::RawPointer { pointee, mutable },
                layout: LayoutFacts::sized(if pointee == t_dyn_any { 8 } else { 4 }, nz8),
                js: JsFacts::plain(tid),
            });
        }

        fn scan_with(interns: &Interns, func: &Func) -> BoxScanAcc {
            let mut acc = BoxScanAcc::default();
            scan_func_for_boxes_with_tails(
                BoxScanEnv {
                    func,
                    table: &interns.types,
                    interns,
                    is_drop_glue: false,
                    tail_ptrs: None,
                    pod_flat: None,
                },
                None,
                &mut acc,
            );
            acc
        }
        let scan_fn = |func: &Func| scan_with(&interns, func);

        // Positive 1: `&Opaque` (`Opaque(Box<dyn Any>)`) multi-step `RawView([Deref, Field(0),
        // Deref])` -> `*const Props` -> `&Props` must NOT poison `dyn_unref_principals`.
        let fn_box_downcast = {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: opaque_def,
                    instantiation: 1,
                },
                Signature {
                    arguments: vec![t_ref_opaque],
                    result: t_ref_props,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let p_op = b.param(t_ref_opaque, OriginId(0));
            let raw_dyn = b.op(
                e,
                OpKind::RawView {
                    root: Root::Value(p_op),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: t_box_dyn,
                        },
                        Proj::Deref,
                    ],
                    mutable: false,
                },
                t_ptr_const_dyn,
                OriginId(0),
            );
            let raw_props = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: raw_dyn,
                    from: t_ptr_const_dyn,
                    to: t_ptr_const_props,
                },
                t_ptr_const_props,
                OriginId(0),
            );
            let ref_props = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(raw_props),
                    path: vec![Proj::Deref],
                    mutable: false,
                },
                t_ref_props,
                OriginId(0),
            );
            b.terminate(e, RTerm::Return(Some(ref_props)));
            b.finish()
        };
        assert!(
            !scan_fn(&fn_box_downcast)
                .dyn_unref_principals
                .contains(&t_dyn_any),
            "Box<dyn Any> multi-step RawView downcast_ref must not mark dyn_unref_principals"
        );

        // Negative 0 (fail-closed): mutable `&mut dyn Any -> *mut dyn Any -> *mut Props -> &mut Props`
        // MUST stay fail-closed and record `dyn_unref_principals`.
        let fn_mut_downcast = {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: opaque_def,
                    instantiation: 2,
                },
                Signature {
                    arguments: vec![t_ref_mut_dyn],
                    result: t_ref_mut_props,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let p_dyn = b.param(t_ref_mut_dyn, OriginId(0));
            let raw_dyn = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: p_dyn,
                    from: t_ref_mut_dyn,
                    to: t_ptr_mut_dyn,
                },
                t_ptr_mut_dyn,
                OriginId(0),
            );
            let raw_props = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: raw_dyn,
                    from: t_ptr_mut_dyn,
                    to: t_ptr_mut_props,
                },
                t_ptr_mut_props,
                OriginId(0),
            );
            let mut_ref = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(raw_props),
                    path: vec![Proj::Deref],
                    mutable: true,
                },
                t_ref_mut_props,
                OriginId(0),
            );
            b.terminate(e, RTerm::Return(Some(mut_ref)));
            b.finish()
        };
        assert!(
            scan_fn(&fn_mut_downcast)
                .dyn_unref_principals
                .contains(&t_dyn_any),
            "mutable downcast_mut must fail closed and record dyn_unref_principals"
        );

        // Negative 1 (fail-closed): direct `StoreThrough` on `*mut Props` MUST mark `dyn_unref`.
        let fn_raw_store = {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: opaque_def,
                    instantiation: 3,
                },
                Signature {
                    arguments: vec![t_ref_mut_dyn, t_props],
                    result: t_unit,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let p_dyn = b.param(t_ref_mut_dyn, OriginId(0));
            let val = b.param(t_props, OriginId(0));
            let raw_dyn = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: p_dyn,
                    from: t_ref_mut_dyn,
                    to: t_ptr_mut_dyn,
                },
                t_ptr_mut_dyn,
                OriginId(0),
            );
            let raw_props = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: raw_dyn,
                    from: t_ptr_mut_dyn,
                    to: t_ptr_mut_props,
                },
                t_ptr_mut_props,
                OriginId(0),
            );
            b.effect(
                e,
                OpKind::StoreThrough {
                    ptr: raw_props,
                    v: val,
                },
                OriginId(0),
            );
            b.terminate(e, RTerm::Return(None));
            b.finish()
        };
        assert!(
            scan_fn(&fn_raw_store)
                .dyn_unref_principals
                .contains(&t_dyn_any),
            "direct StoreThrough on downcast *mut Props must fail closed into dyn_unref_principals"
        );

        // Negative 2 (fail-closed): `*const dyn Any -> *mut Props` const-to-mut escalation.
        let fn_const_to_mut = {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: opaque_def,
                    instantiation: 4,
                },
                Signature {
                    arguments: vec![t_ref_dyn],
                    result: t_ref_mut_props,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let p_dyn = b.param(t_ref_dyn, OriginId(0));
            let raw_dyn = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: p_dyn,
                    from: t_ref_dyn,
                    to: t_ptr_const_dyn,
                },
                t_ptr_const_dyn,
                OriginId(0),
            );
            let raw_props = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: raw_dyn,
                    from: t_ptr_const_dyn,
                    to: t_ptr_mut_props,
                },
                t_ptr_mut_props,
                OriginId(0),
            );
            let mut_ref = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(raw_props),
                    path: vec![Proj::Deref],
                    mutable: true,
                },
                t_ref_mut_props,
                OriginId(0),
            );
            b.terminate(e, RTerm::Return(Some(mut_ref)));
            b.finish()
        };
        assert!(
            scan_fn(&fn_const_to_mut)
                .dyn_unref_principals
                .contains(&t_dyn_any),
            "*const dyn Any -> *mut Props escalation must fail closed into dyn_unref_principals"
        );

        // Negative 3 (fail-closed): `RawView` dereferencing through a raw `*const Box<dyn Any>`.
        let fn_raw_box_deref = {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: opaque_def,
                    instantiation: 5,
                },
                Signature {
                    arguments: vec![t_ptr_const_box_dyn],
                    result: t_ref_props,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let p_raw_box = b.param(t_ptr_const_box_dyn, OriginId(0));
            let raw_dyn = b.op(
                e,
                OpKind::RawView {
                    root: Root::Value(p_raw_box),
                    path: vec![Proj::Deref, Proj::Deref],
                    mutable: false,
                },
                t_ptr_const_dyn,
                OriginId(0),
            );
            let raw_props = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: raw_dyn,
                    from: t_ptr_const_dyn,
                    to: t_ptr_const_props,
                },
                t_ptr_const_props,
                OriginId(0),
            );
            let ref_props = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(raw_props),
                    path: vec![Proj::Deref],
                    mutable: false,
                },
                t_ref_props,
                OriginId(0),
            );
            b.terminate(e, RTerm::Return(Some(ref_props)));
            b.finish()
        };
        assert!(
            scan_fn(&fn_raw_box_deref)
                .dyn_unref_principals
                .contains(&t_dyn_any),
            "RawView dereferencing through raw *const Box<dyn Any> must fail closed"
        );

        // Positive 2: Raw unsized-tail struct cast `*const RcInner<dyn Any> -> *const RcInner<Props>`
        // (as in `mires_rc_downcast_unchecked`) lowers directly to `$p` and never calls `__rt.unref`,
        // so it must NOT record `dyn_unref_principals`.
        let rc_inner_def = DefinitionId {
            crate_id: 3,
            local_hash: 0xDC05,
        };
        let s_rc_inner = interns.intern_str("RcInner");
        let s_strong = interns.intern_str("strong");
        let s_value = interns.intern_str("value");
        let t_rc_inner_dyn = TypeId(40);
        let t_rc_inner_props = TypeId(41);
        let t_ptr_rc_inner_dyn = TypeId(42);
        let t_ptr_rc_inner_props = TypeId(43);
        let t_u8 = TypeId(44);
        let t_ptr_mut_u8 = TypeId(45);
        let t_usize = TypeId(46);
        let t_ref_mut_box_dyn = TypeId(47);
        let t_ptr_mut_dyn = TypeId(48);
        interns.types.insert(TypeDescriptor {
            id: t_u8,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: LayoutFacts::sized(1, NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(t_u8),
        });
        interns.types.insert(TypeDescriptor {
            id: t_ptr_mut_u8,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: t_u8,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(t_ptr_mut_u8),
        });
        interns.types.insert(TypeDescriptor {
            id: t_usize,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(t_usize),
        });
        interns.types.insert(TypeDescriptor {
            id: t_rc_inner_dyn,
            name: Some(s_rc_inner),
            kind: TypeKind::Adt {
                def: rc_inner_def,
                args: vec![t_dyn_any],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc_inner,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_strong),
                            ty: t_usize,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_value),
                            ty: t_dyn_any,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::unsized_layout(4, nz4),
            js: {
                let mut f = JsFacts::plain(t_rc_inner_dyn);
                f.is_indirect = true;
                f.shape = mires_object::jir::types::JsShape::UnsizedTail(
                    mires_object::jir::types::TransparentField {
                        field: mires_object::jir::types::FieldIdx(1),
                        ty: t_dyn_any,
                    },
                );
                f
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_rc_inner_props,
            name: Some(s_rc_inner),
            kind: TypeKind::Adt {
                def: rc_inner_def,
                args: vec![t_props],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc_inner,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_strong),
                            ty: t_usize,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_value),
                            ty: t_props,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(12, nz4),
            js: {
                let mut f = JsFacts::plain(t_rc_inner_props);
                f.is_indirect = true;
                f
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_ptr_rc_inner_dyn,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: t_rc_inner_dyn,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, nz4),
            js: JsFacts::plain(t_ptr_rc_inner_dyn),
        });
        interns.types.insert(TypeDescriptor {
            id: t_ptr_rc_inner_props,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: t_rc_inner_props,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(t_ptr_rc_inner_props),
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_mut_box_dyn,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_box_dyn,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(t_ref_mut_box_dyn),
        });
        interns.types.insert(TypeDescriptor {
            id: t_ptr_mut_dyn,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: t_dyn_any,
                mutable: true,
            },
            layout: LayoutFacts::sized(8, nz4),
            js: JsFacts::plain(t_ptr_mut_dyn),
        });

        let fn_rc_downcast = {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: opaque_def,
                    instantiation: 6,
                },
                Signature {
                    arguments: vec![t_ptr_rc_inner_dyn],
                    result: t_ptr_rc_inner_props,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let p_in = b.param(t_ptr_rc_inner_dyn, OriginId(0));
            let p_out = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: p_in,
                    from: t_ptr_rc_inner_dyn,
                    to: t_ptr_rc_inner_props,
                },
                t_ptr_rc_inner_props,
                OriginId(0),
            );
            b.terminate(e, RTerm::Return(Some(p_out)));
            b.finish()
        };
        assert!(
            !scan_with(&interns, &fn_rc_downcast)
                .dyn_unref_principals
                .contains(&t_dyn_any),
            "unsized-tail raw cast *const RcInner<dyn Any> -> *const RcInner<Props> must not record dyn_unref_principals"
        );

        // Positive 3: `RawView { mutable: true }` on `&mut Box<dyn Any>` consumed solely by
        // `OpKind::Drop` + `size_of_val` + global dealloc (`Box<dyn Any>::drop`) must NOT record
        // `dyn_unref_principals`, whereas passing the raw ptr to a non-dealloc call MUST fail closed.
        let s_size_of_val = interns.intern_str("size_of_val");
        let s_dealloc = interns.intern_str("alloc$alloc$__rust_dealloc");
        let s_escape = interns.intern_str("custom_free");
        let mk_box_drop_fn = |custom_free: bool| -> Func {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: opaque_def,
                    instantiation: 7 + u128::from(custom_free),
                },
                Signature {
                    arguments: vec![t_ref_mut_box_dyn],
                    result: t_u32,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let r_box = b.param(t_ref_mut_box_dyn, OriginId(0));
            let raw_dyn = b.op(
                e,
                OpKind::RawView {
                    root: Root::Value(r_box),
                    path: vec![Proj::Deref, Proj::Deref],
                    mutable: true,
                },
                t_ptr_mut_dyn,
                OriginId(0),
            );
            b.effect(
                e,
                OpKind::Drop {
                    root: Root::Value(raw_dyn),
                    path: vec![Proj::Deref],
                    glue: mires_object::jir::semantic::DropGlue::Dynamic,
                },
                OriginId(0),
            );
            let sz = b.op(
                e,
                OpKind::Intrinsic {
                    name: s_size_of_val,
                    types: vec![t_dyn_any],
                    fallback: None,
                    args: vec![raw_dyn],
                    track_caller: mires_object::jir::CallerLocation::NotTracked,
                },
                t_usize,
                OriginId(0),
            );
            let raw_u8 = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: raw_dyn,
                    from: t_ptr_mut_dyn,
                    to: t_ptr_mut_u8,
                },
                t_ptr_mut_u8,
                OriginId(0),
            );
            b.effect(
                e,
                OpKind::Call {
                    callee: mires_jir_ssa::repr::RCallee::Direct {
                        item: ItemId {
                            definition: opaque_def,
                            instantiation: 99,
                        },
                        link_name: if custom_free { s_escape } else { s_dealloc },
                    },
                    args: vec![raw_u8, sz],
                    track_caller: mires_object::jir::origin::CallerLocation::NotTracked,
                    semantic: if custom_free {
                        mires_object::jir::semantic::CallSemantic::Ordinary
                    } else {
                        mires_object::jir::semantic::CallSemantic::Standard(
                            mires_object::jir::semantic::StandardOperation::TypedDeallocRaw,
                        )
                    },
                },
                OriginId(0),
            );
            b.terminate(e, RTerm::Return(Some(sz)));
            b.finish()
        };
        assert!(
            !scan_with(&interns, &mk_box_drop_fn(false))
                .dyn_unref_principals
                .contains(&t_dyn_any),
            "Box<dyn Any>::drop RawView used only by Drop + size_of_val + GlobalAllocator dealloc must not record dyn_unref"
        );
        assert!(
            scan_with(&interns, &mk_box_drop_fn(true))
                .dyn_unref_principals
                .contains(&t_dyn_any),
            "Box<dyn Any> RawView flowing to non-global custom_free MUST fail closed into dyn_unref_principals"
        );
    }
}
