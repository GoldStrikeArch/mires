//! Lazily-built O(N) per-function SSA pointer-use index and scale/unscale cast-use analyses.

use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::repr::{CellId, Func, Op, OpKind, Proj, RBlockId, RCallee, Root, ValueId};
use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, DropGlue, ItemId, StandardOperation, UnaryOp,
};
use mires_object::jir::types::{
    AdtKind, BoundaryKind, FieldKey, PointerForm, TypeId, TypeKind, TypeTable,
};

use super::super::value;
use super::super::{JsCx, LowerEnv};
use super::cast::{trace_transmuted_fn_input_with, AdtFieldKey, AdtFieldSink, ErasedCastFacts};

impl<'a> JsCx<'a> {
    /// True iff `self.func` contains at least one `*const/mut T -> *const/mut u8|i8` cast
    /// matching `(from_peeled, to_peeled)` and EVERY such cast flows exclusively into `dealloc` /
    /// `TypedDealloc` / `TypedDeallocRaw` / `__rust_dealloc` (where `__rt.dealloc` unwraps the
    /// backing heap block directly and never observes element scale or field-map metadata).
    pub(super) fn all_scale_casts_flow_only_to_dealloc(
        &mut self,
        from_peeled: TypeId,
        to_peeled: TypeId,
    ) -> bool {
        let key = (from_peeled, to_peeled);
        let env = &self.env;
        let idx = self.state.ptr_use_index(env.func, env.table, env.interns);
        if let Some(&cached) = idx.scale_casts_dealloc_only.get(&key) {
            return cached;
        }
        let ok = env.compute_scale_casts_flow_only_to_dealloc(idx, from_peeled, to_peeled);
        idx.scale_casts_dealloc_only.insert(key, ok);
        ok
    }

    /// True iff `self.func` contains at least one `*mut u8 -> *mut T` cast matching
    /// `(from_peeled, to_peeled)` and EVERY such cast:
    /// 1. Consumes a proven fresh, non-zeroed allocation (so it can never be a field-offset
    ///    sub-pointer or a zeroed block); and
    /// 2. Is immediately overwritten in the same block by a whole-value `StoreThrough` of `to_peeled`
    ///    before any read, projection, call, or escape of the cast result.
    ///
    /// When true, `unproject_field_or` and the uninitialized dummy shell `mk` in `unscale` are
    /// both provably unnecessary, eliminating double `_put` + `overwrite` on `Box::new`.
    pub(super) fn all_unscale_casts_fresh_non_zeroed_whole_store(
        &mut self,
        from_peeled: TypeId,
        to_peeled: TypeId,
    ) -> bool {
        let key = (from_peeled, to_peeled);
        let env = &self.env;
        let idx = self.state.ptr_use_index(env.func, env.table, env.interns);
        if let Some(&cached) = idx.unscale_fresh_whole_store.get(&key) {
            return cached;
        }
        let ok =
            env.compute_unscale_casts_fresh_non_zeroed_whole_store(idx, from_peeled, to_peeled);
        idx.unscale_fresh_whole_store.insert(key, ok);
        ok
    }

    /// True iff `self.func` contains at least one `*const/mut u8|i8 -> *const/mut Int` cast
    /// matching `(from_peeled, to_peeled)` and EVERY such cast is consumed solely by a single-access
    /// read/write intrinsic (`read_via_copy`/`write_via_move`/volatile/unaligned siblings) whose
    /// source byte pointer is safe to read at the intrinsic site without duplicating side effects.
    pub(in super::super) fn all_unscale_scalar_casts_are_intrinsic_access(
        &mut self,
        from_peeled: TypeId,
        to_peeled: TypeId,
    ) -> bool {
        let key = (from_peeled, to_peeled);
        let env = &self.env;
        let idx = self
            .state
            .ptr_use_index
            .get_or_insert_with(|| PtrUseIndex::build(env.func, env.table, env.interns));
        if let Some(&cached) = idx.unscale_scalar_intrinsic.get(&key) {
            return cached;
        }
        if !idx.ptr_casts.contains_key(&key) {
            idx.unscale_scalar_intrinsic.insert(key, false);
            return false;
        }
        let direct_ref_copy_eligible = {
            let heap = env.heap();
            heap.is_unregistered_typed_heap()
                && !env.plans.byte_views.raw_byte_derefs()
                && env.plans.byte_views.elide_scale_scalar()
        };
        let direct_ref_copy_set = direct_ref_copy_eligible.then(|| {
            &*self.state.direct_ref_copy_casts.get_or_insert_with(|| {
                crate::analysis::heap::direct_ref_copy_one_casts_with_plans(
                    env.func,
                    env.table,
                    env.interns,
                    env.plans.pod_flat,
                    env.plans.soa,
                )
            })
        });
        let ok = env.compute_unscale_scalar_casts_are_intrinsic_access(
            idx,
            from_peeled,
            to_peeled,
            direct_ref_copy_set,
        );
        idx.unscale_scalar_intrinsic.insert(key, ok);
        ok
    }

    /// Classifies all `*const/mut From -> *const/mut To` casts matching `(from_peeled, to_peeled)`
    /// in `self.func`: returns `ReadOnly` / `ReadWrite` iff at least one such cast exists and
    /// EVERY cast is used exclusively for direct offset-0 dereferences/loads/stores/atomics
    /// (never pointer arithmetic, slice construction, `unproject`, comparison, address exposure,
    /// or escape), so a `pod_elem_view` Proxy is provably unnecessary.
    pub(super) fn offset0_cast_mode(
        &mut self,
        from_peeled: TypeId,
        to_peeled: TypeId,
    ) -> Offset0CastMode {
        let key = (from_peeled, to_peeled);
        let env = &self.env;
        let idx = self.state.ptr_use_index(env.func, env.table, env.interns);
        if let Some(&cached) = idx.offset0_cast_modes.get(&key) {
            return cached;
        }
        let mode = env.compute_offset0_cast_mode(idx, from_peeled, to_peeled);
        idx.offset0_cast_modes.insert(key, mode);
        mode
    }

    /// Classifies an `OpKind::RawView` result `result` to determine whether it only feeds
    /// single-element dereferences/loads/stores/atomics (or proven non-arithmetic ZST erasers),
    /// allowing `pod_elem_view` Proxy elision and—when unconditionally dereferenced in the same
    /// block—`__rt.field_ptr` elision.
    pub(in super::super) fn field_raw_view_mode(&mut self, result: ValueId) -> FieldRawViewMode {
        let env = &self.env;
        let idx = self.state.ptr_use_index(env.func, env.table, env.interns);
        if let Some(&cached) = idx.raw_view_modes.get(&result) {
            return cached;
        }
        let mode = env.compute_field_raw_view_mode(idx, result);
        idx.raw_view_modes.insert(result, mode);
        mode
    }

    /// True iff `result` (an inline `OpKind::RawView` yielding a pointer to an indirect owned
    /// field `field_ty`, e.g. `(&raw const (*self).v)` on `AtomicUsize` / `(*arc_inner).weak.v`)
    /// flows strictly through a single-use inline chain directly into a non-arithmetic offset-0
    /// struct-field cast (`cast_aggregate.rs::emit_non_arithmetic_offset0_cast`) whose target
    /// storage is guaranteed initialized and non-union.
    ///
    /// When true, `place.rs::raw_view_for` emits `__rt.box(base.field)` instead of
    /// `owned_field_slot(base, "field")`: `emit_non_arithmetic_offset0_cast` immediately strips
    /// `__rt.box(...)` via `unwrap_rt_box` into an unconditional `{ $b: base.field, $o: "_0" }`
    /// with zero `is_obj` check and zero `pod_elem_view` fallback, allowing downstream scalar
    /// dereferences / atomics to read/write `base.field._0` with zero allocations.
    pub(in super::super) fn raw_view_is_proven_init_offset0_cast(
        &mut self,
        result: ValueId,
        root: &Root,
        path: &[Proj],
        field_ty: TypeId,
    ) -> bool {
        if !self.opts.is_optimized()
            || !self.is_inline(result)
            || self.table.crosses_transparent_union(field_ty)
            || self.pod_flat_layout(field_ty).is_some()
        {
            return false;
        }
        // Step 1: verify `root` + `path` crosses no union/MaybeUninit/index step, and check
        // whether the root guarantees initialized non-null object storage.
        let Some(mut cur_ty) = self.func.root_ty(*root) else {
            return false;
        };
        let mut saw_raw_ptr_deref = false;
        let mut always_init = matches!(root, Root::Value(_));
        let mut field_steps = 0usize;
        for step in path {
            if self.table.crosses_transparent_union(cur_ty)
                || matches!(
                    value::kind(self.table, self.table.peeled(cur_ty)),
                    Some(TypeKind::Adt {
                        kind: AdtKind::Union { .. },
                        ..
                    })
                )
            {
                return false;
            }
            match step {
                Proj::Deref => {
                    let peeled = self.table.peeled(cur_ty);
                    match value::kind(self.table, peeled) {
                        Some(TypeKind::RawPointer { pointee, .. }) => {
                            saw_raw_ptr_deref = true;
                            always_init = false;
                            cur_ty = *pointee;
                        }
                        Some(TypeKind::Reference { pointee, .. }) => {
                            cur_ty = *pointee;
                        }
                        _ => {
                            let Some(pointee) = value::pointee_of(self.table, peeled) else {
                                return false;
                            };
                            if self.table.get(peeled).is_none_or(|d| {
                                d.candidate()
                                    != mires_object::jir::types::RepresentationCandidate::Box
                            }) {
                                always_init = false;
                            }
                            cur_ty = pointee;
                        }
                    }
                }
                Proj::Downcast { .. } => {}
                Proj::Field { ty, .. } => {
                    field_steps += 1;
                    cur_ty = *ty;
                }
                Proj::Index(_) | Proj::ConstantIndex { .. } | Proj::Subslice { .. } => {
                    return false;
                }
            }
        }
        if self.table.crosses_transparent_union(cur_ty)
            || matches!(
                value::kind(self.table, self.table.peeled(cur_ty)),
                Some(TypeKind::Adt {
                    kind: AdtKind::Union { .. },
                    ..
                })
            )
        {
            return false;
        }
        if saw_raw_ptr_deref && field_steps == 0 {
            return false;
        }

        // Step 2: trace `result` through a single-use inline chain to the offset-0 pointer cast.
        let target_cast = {
            let env = &self.env;
            let table = env.table;
            let func = env.func;
            let idx = self.state.ptr_use_index(func, table, env.interns);
            let mut cur = result;
            let mut found = None;
            for _ in 0..16 {
                if !env.is_inline(cur) {
                    return false;
                }
                let mut uses = idx.uses_of(func, cur);
                let Some(PtrUseSite::Op(op)) = uses.next() else {
                    return false;
                };
                if uses.next().is_some() {
                    return false;
                }
                match &op.kind {
                    OpKind::Copy(v) | OpKind::Move(v) if *v == cur => {
                        let Some(next) = op.result else {
                            return false;
                        };
                        cur = next;
                    }
                    OpKind::Cast {
                        kind: CastKind::Subtype,
                        v,
                        ..
                    } if *v == cur => {
                        let Some(next) = op.result else {
                            return false;
                        };
                        cur = next;
                    }
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr | CastKind::PointerCoercion,
                        v,
                        to,
                        ..
                    } if *v == cur => {
                        let from_ty = func.values[cur].ty;
                        let Some(from_pt) = value::pointee_of(table, table.peeled(from_ty)) else {
                            return false;
                        };
                        let Some(to_pt) = value::pointee_of(table, table.peeled(*to)) else {
                            return false;
                        };
                        if table.crosses_transparent_union(from_pt)
                            || table.crosses_transparent_union(to_pt)
                            || !is_thin_sized_pointee(table, from_pt)
                            || !is_thin_sized_pointee(table, to_pt)
                        {
                            return false;
                        }
                        let from_peeled = table.peeled(from_pt);
                        let to_peeled = table.peeled(to_pt);
                        let Some(next) = op.result else {
                            return false;
                        };
                        if from_peeled == to_peeled {
                            // No-op transparent cast (`cast.rs::cast_pointer_at` returns `Ok(value)`
                            // unchanged, e.g. `UnsafeCell::get`), so keep tracing.
                            cur = next;
                            continue;
                        }
                        found = Some((from_peeled, to_peeled, next));
                        break;
                    }
                    _ => return false,
                }
            }
            found
        };

        let Some((from_peeled, to_peeled, cast_res)) = target_cast else {
            return false;
        };

        // Step 3: mirror `cast_aggregate.rs::cast_initialized_aggregate_ptr` preconditions so we
        // only return `true` when `emit_non_arithmetic_offset0_cast` is guaranteed to consume
        // `__rt.box(...)` via `unwrap_rt_box`.
        let Some(from_size) = value::size_of(self.table, from_peeled).filter(|&s| s > 0) else {
            return false;
        };
        let Some(to_size) = value::size_of(self.table, to_peeled).filter(|&s| s > 0) else {
            return false;
        };
        if self.pod_flat_layout(from_peeled).is_some()
            || self.pod_flat_layout(to_peeled).is_some()
            || !(to_size > 1
                || self.table.is_indirect(to_peeled)
                || (from_size == 1 && to_size == 1))
        {
            return false;
        }
        if to_size == 1
            && !self.table.is_indirect(to_peeled)
            && self.all_scale_casts_flow_only_to_dealloc(from_peeled, to_peeled)
        {
            return false;
        }
        if !self.plans.byte_views.elide_scale_scalar()
            && self.table.is_indirect(to_peeled)
            && matches!(
                self.classify_pod_byte_dag(from_peeled),
                Some((super::super::pod_codec::PodByteKind::HomogeneousBytes, ..))
            )
            && matches!(
                self.classify_pod_byte_dag(to_peeled),
                Some((super::super::pod_codec::PodByteKind::HomogeneousBytes, ..))
            )
        {
            return false;
        }
        if self
            .offset0_struct_field_chain(from_peeled, to_peeled)
            .is_none()
        {
            return false;
        }
        let mode = self.offset0_cast_mode(from_peeled, to_peeled);
        if mode == Offset0CastMode::None {
            return false;
        }
        if !always_init && mode != Offset0CastMode::ReadOnly {
            let env = &self.env;
            let idx = self.state.ptr_use_index(env.func, env.table, env.interns);
            if !env.cast_result_only_reads_or_rmw_atomics(idx, cast_res) {
                return false;
            }
        }
        true
    }
}

/// Result of per-function local use analysis on an `OpKind::RawView` result.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in super::super) enum FieldRawViewMode {
    /// General pointer: may participate in pointer arithmetic, slice construction, comparison,
    /// address exposure, cross-type cast, or escape.
    General,
    /// Every use accesses at most this single field element (or erases through a proven
    /// non-arithmetic ZST eraser), so `pod_elem_view` is unnecessary. `elide_field_ptr` is `true`
    /// only when an unconditional same-block deref proves the parent slot is live and non-null.
    SingleElementOnly { elide_field_ptr: bool },
}

/// Result of per-function non-arithmetic offset-0 `*Struct -> *Field0` cast analysis.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Offset0CastMode {
    /// Unsafe or unused: at least one cast may perform pointer arithmetic, slice construction,
    /// `unproject`, comparison, address exposure, or escape (keep `pod_elem_view` / `prefix`).
    None,
    /// Every cast flows solely into offset-0 reads/loads (never mutates storage).
    ReadOnly,
    /// Every cast flows solely into offset-0 reads/writes/atomics (may mutate storage).
    ReadWrite,
}

/// Location of a single op within `Func::blocks` (`func.blocks[block].op(op_idx as usize)`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct OpLoc {
    pub(super) block: RBlockId,
    pub(super) op_idx: u32,
}

impl OpLoc {
    #[inline]
    pub(super) fn op(self, func: &Func) -> &Op {
        func.blocks[self.block]
            .op(self.op_idx as usize)
            .expect("indexed op loc")
    }
}

/// Lifetime-free SSA use site recorded in [`PtrUseIndex`].
#[derive(Clone, Copy, Debug)]
pub(super) enum StoredUseSite {
    Op(OpLoc),
    EdgeArg(ValueId),
    Escape,
}

/// Resolved SSA use site yielded when querying [`PtrUseIndex::uses_of`].
pub(super) enum PtrUseSite<'a> {
    Op(&'a Op),
    EdgeArg(ValueId),
    Escape,
}

/// Resolved SSA use site with block location yielded when querying [`PtrUseIndex::uses_with_locs`].
pub(super) enum PtrUseSiteWithLoc<'a> {
    Op(OpLoc, &'a Op),
    EdgeArg(ValueId),
    Escape,
}

/// Lazily-built O(N) per-function SSA use and pointer-cast seed index cached on [`EmitState`].
///
/// Built once on the first pointer cast/slice analysis in a function, avoiding repeated O(N²)
/// full-function scans across `all_scale_casts_flow_only_to_dealloc`,
/// `all_unscale_casts_fresh_non_zeroed_whole_store`, `all_unscale_scalar_casts_are_intrinsic_access`,
/// `all_chunk_slices_stay_windowed`, and `all_array_refs_identity_free`.
pub(in super::super) struct PtrUseIndex {
    uses: IndexVec<ValueId, Vec<StoredUseSite>>,
    /// For every non-address-taken, non-dropped local cell, all `CellLoad` results reading it;
    /// `None` if the cell is ever borrowed/raw-viewed or dropped with non-trivial glue.
    pub(super) cell_safe_loads: Vec<Option<Vec<ValueId>>>,
    /// For every cell whose only `BorrowView`/`RawView` accesses begin with `Proj::Deref` (reading
    /// through the stored reference without taking the cell's own address) and that has no
    /// non-trivial `Drop`, all `CellLoad` results and single-`Deref` cell views.
    pub(super) cell_safe_direct_reads: Vec<Option<Vec<ValueId>>>,
    ptr_casts: BTreeMap<(TypeId, TypeId), Vec<OpLoc>>,
    transmute_ptr_casts: BTreeSet<(TypeId, TypeId)>,
    pub(super) slice_ctors: BTreeMap<TypeId, Vec<ValueId>>,
    pub(super) raw_array_refs: BTreeMap<TypeId, Vec<ValueId>>,
    pub(super) flat_sub_borrows: BTreeMap<TypeId, Vec<ValueId>>,
    scale_casts_dealloc_only: BTreeMap<(TypeId, TypeId), bool>,
    unscale_fresh_whole_store: BTreeMap<(TypeId, TypeId), bool>,
    unscale_scalar_intrinsic: BTreeMap<(TypeId, TypeId), bool>,
    offset0_cast_modes: BTreeMap<(TypeId, TypeId), Offset0CastMode>,
    raw_view_modes: BTreeMap<ValueId, FieldRawViewMode>,
    pub(super) chunk_slices_windowed: BTreeMap<(TypeId, TypeId), bool>,
    pub(super) chunk_slice_val_windowed: BTreeMap<ValueId, bool>,
    pub(super) array_refs_identity_free: BTreeMap<TypeId, bool>,
    pub(super) array_ref_val_identity_free: BTreeMap<ValueId, bool>,
}

impl PtrUseIndex {
    pub(in super::super) fn build(func: &Func, table: &TypeTable, interns: &Interns) -> Self {
        let block_params: BTreeMap<RBlockId, &[ValueId]> = func
            .blocks
            .iter_enumerated()
            .map(|(id, b)| (id, b.params.as_slice()))
            .collect();
        let mut uses: IndexVec<ValueId, Vec<StoredUseSite>> =
            IndexVec::from_fn(func.values.len(), |_| Vec::new());
        let mut cell_safe_loads: Vec<Option<Vec<ValueId>>> =
            vec![Some(Vec::new()); func.cells.len()];
        let mut cell_safe_direct_reads: Vec<Option<Vec<ValueId>>> =
            vec![Some(Vec::new()); func.cells.len()];
        let mut ptr_casts: BTreeMap<(TypeId, TypeId), Vec<OpLoc>> = BTreeMap::new();
        let mut transmute_ptr_casts: BTreeSet<(TypeId, TypeId)> = BTreeSet::new();
        let mut slice_ctors: BTreeMap<TypeId, Vec<ValueId>> = BTreeMap::new();
        let mut raw_array_refs: BTreeMap<TypeId, Vec<ValueId>> = BTreeMap::new();
        let mut flat_sub_borrows: BTreeMap<TypeId, Vec<ValueId>> = BTreeMap::new();

        for (blk_idx, block) in func.blocks.iter_enumerated() {
            for (op_idx, op) in block.all_ops().enumerate() {
                let loc = OpLoc {
                    block: blk_idx,
                    op_idx: op_idx as u32,
                };
                op.kind.for_each_use(|used| {
                    uses[used].push(StoredUseSite::Op(loc));
                });
                match &op.kind {
                    OpKind::CellLoad(c) => {
                        if let Some(r) = op.result {
                            if let Some(Some(loads)) = cell_safe_loads.get_mut(c.0 as usize) {
                                loads.push(r);
                            }
                            if let Some(Some(reads)) = cell_safe_direct_reads.get_mut(c.0 as usize)
                            {
                                reads.push(r);
                            }
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Cell(c),
                        path,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(c),
                        path,
                        ..
                    } => {
                        if let Some(slot) = cell_safe_loads.get_mut(c.0 as usize) {
                            *slot = None;
                        }
                        if path.first() == Some(&Proj::Deref) {
                            if !path[1..].iter().any(|p| matches!(p, Proj::Deref)) {
                                if let (Some(Some(reads)), Some(r)) =
                                    (cell_safe_direct_reads.get_mut(c.0 as usize), op.result)
                                {
                                    reads.push(r);
                                }
                            }
                        } else if let Some(slot) = cell_safe_direct_reads.get_mut(c.0 as usize) {
                            *slot = None;
                        }
                    }
                    OpKind::Drop {
                        root: Root::Cell(c),
                        glue,
                        ..
                    } if !matches!(glue, DropGlue::None) => {
                        if let Some(slot) = cell_safe_loads.get_mut(c.0 as usize) {
                            *slot = None;
                        }
                        if let Some(slot) = cell_safe_direct_reads.get_mut(c.0 as usize) {
                            *slot = None;
                        }
                    }
                    _ => {}
                }
                let Some(res) = op.result else { continue };
                match &op.kind {
                    OpKind::Cast {
                        kind:
                            kind
                            @ (CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute),
                        from,
                        to,
                        ..
                    } => {
                        let peeled_from = table.peeled(*from);
                        let peeled_to = table.peeled(*to);
                        if let (Some(fp), Some(tp)) = (
                            value::pointee_of(table, peeled_from),
                            value::pointee_of(table, peeled_to),
                        ) {
                            ptr_casts
                                .entry((table.peeled(fp), table.peeled(tp)))
                                .or_default()
                                .push(loc);
                        }
                        if *kind == CastKind::Transmute && value::is_raw(table, peeled_from) {
                            let res_ty = table.peeled(func.values[res].ty);
                            if matches!(
                                value::kind(table, res_ty),
                                Some(TypeKind::Reference { .. })
                            ) {
                                if let Some(p) = value::pointee_of(table, res_ty) {
                                    raw_array_refs.entry(table.peeled(p)).or_default().push(res);
                                }
                            }
                        }
                    }
                    OpKind::SliceView { .. } => {
                        if let Some(p) = value::pointee_of(table, func.values[res].ty) {
                            slice_ctors.entry(table.peeled(p)).or_default().push(res);
                        }
                    }
                    OpKind::Intrinsic { name, args, .. } => match interns.str(*name) {
                        Some("aggregate_raw_ptr") => {
                            if let Some(p) = value::pointee_of(table, func.values[res].ty) {
                                slice_ctors.entry(table.peeled(p)).or_default().push(res);
                            }
                        }
                        Some("transmute" | "transmute_unchecked") if args.len() == 1 => {
                            let from_ty = table.peeled(func.values[args[0]].ty);
                            let to_ty = table.peeled(func.values[res].ty);
                            if let (Some(fp), Some(tp)) = (
                                value::pointee_of(table, from_ty),
                                value::pointee_of(table, to_ty),
                            ) {
                                transmute_ptr_casts.insert((table.peeled(fp), table.peeled(tp)));
                            }
                        }
                        _ => {}
                    },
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
                        if let Some(p) = value::pointee_of(table, func.values[res].ty) {
                            slice_ctors.entry(table.peeled(p)).or_default().push(res);
                        }
                    }
                    OpKind::BorrowView { root, path, .. } => {
                        let res_ty = table.peeled(func.values[res].ty);
                        if matches!(value::kind(table, res_ty), Some(TypeKind::Reference { .. })) {
                            if let Some(p) = value::pointee_of(table, res_ty) {
                                let peeled_p = table.peeled(p);
                                if matches!(root, Root::Value(_))
                                    && matches!(path.first(), Some(Proj::Deref))
                                {
                                    raw_array_refs.entry(peeled_p).or_default().push(res);
                                }
                                if matches!(
                                    path.last(),
                                    Some(Proj::Field { .. } | Proj::Subslice { .. })
                                ) {
                                    flat_sub_borrows.entry(peeled_p).or_default().push(res);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            match &block.term {
                mires_jir_ssa::repr::RTerm::Return(Some(v))
                | mires_jir_ssa::repr::RTerm::Throw(Some(v)) => {
                    uses[*v].push(StoredUseSite::Escape);
                }
                mires_jir_ssa::repr::RTerm::Return(None)
                | mires_jir_ssa::repr::RTerm::Throw(None)
                | mires_jir_ssa::repr::RTerm::Unreachable => {}
                mires_jir_ssa::repr::RTerm::Switch { scrut, .. } => {
                    uses[*scrut].push(StoredUseSite::Escape);
                    record_term_edge_uses(&block.term, &block_params, &mut uses);
                }
                mires_jir_ssa::repr::RTerm::Goto(..)
                | mires_jir_ssa::repr::RTerm::Invoke { .. } => {
                    record_term_edge_uses(&block.term, &block_params, &mut uses);
                }
            }
        }

        Self {
            uses,
            cell_safe_loads,
            cell_safe_direct_reads,
            ptr_casts,
            transmute_ptr_casts,
            slice_ctors,
            raw_array_refs,
            flat_sub_borrows,
            scale_casts_dealloc_only: BTreeMap::new(),
            unscale_fresh_whole_store: BTreeMap::new(),
            unscale_scalar_intrinsic: BTreeMap::new(),
            offset0_cast_modes: BTreeMap::new(),
            raw_view_modes: BTreeMap::new(),
            chunk_slices_windowed: BTreeMap::new(),
            chunk_slice_val_windowed: BTreeMap::new(),
            array_refs_identity_free: BTreeMap::new(),
            array_ref_val_identity_free: BTreeMap::new(),
        }
    }

    pub(super) fn op<'a>(&self, func: &'a Func, loc: OpLoc) -> &'a Op {
        func.blocks[loc.block]
            .op(loc.op_idx as usize)
            .expect("indexed op loc")
    }

    #[inline]
    pub(super) fn safe_cell_loads(&self, cell: CellId) -> Option<&[ValueId]> {
        self.cell_safe_loads
            .get(cell.0 as usize)
            .and_then(|o| o.as_deref())
    }

    #[inline]
    pub(super) fn safe_cell_direct_reads(&self, cell: CellId) -> Option<&[ValueId]> {
        self.cell_safe_direct_reads
            .get(cell.0 as usize)
            .and_then(|o| o.as_deref())
    }

    pub(super) fn uses_of<'a>(
        &'a self,
        func: &'a Func,
        v: ValueId,
    ) -> impl Iterator<Item = PtrUseSite<'a>> + 'a {
        self.uses[v].iter().map(move |site| match *site {
            StoredUseSite::Op(loc) => PtrUseSite::Op(self.op(func, loc)),
            StoredUseSite::EdgeArg(param) => PtrUseSite::EdgeArg(param),
            StoredUseSite::Escape => PtrUseSite::Escape,
        })
    }

    pub(super) fn uses_with_locs<'a>(
        &'a self,
        func: &'a Func,
        v: ValueId,
    ) -> impl Iterator<Item = PtrUseSiteWithLoc<'a>> + 'a {
        self.uses[v].iter().map(move |site| match *site {
            StoredUseSite::Op(loc) => PtrUseSiteWithLoc::Op(loc, self.op(func, loc)),
            StoredUseSite::EdgeArg(param) => PtrUseSiteWithLoc::EdgeArg(param),
            StoredUseSite::Escape => PtrUseSiteWithLoc::Escape,
        })
    }
}

fn record_term_edge_uses(
    term: &mires_jir_ssa::repr::RTerm,
    block_params: &BTreeMap<RBlockId, &[ValueId]>,
    uses: &mut IndexVec<ValueId, Vec<StoredUseSite>>,
) {
    for (target, args) in term.edges() {
        let params = block_params.get(&target).copied().unwrap_or(&[]);
        for (idx, arg) in args.iter().enumerate() {
            if let Some(&param) = params.get(idx) {
                uses[*arg].push(StoredUseSite::EdgeArg(param));
            } else {
                uses[*arg].push(StoredUseSite::Escape);
            }
        }
    }
}

impl<'a> LowerEnv<'a> {
    fn is_dealloc_call_target(&self, callee: &RCallee, semantic: &CallSemantic) -> bool {
        if matches!(
            semantic,
            CallSemantic::Standard(
                StandardOperation::TypedDealloc | StandardOperation::TypedDeallocRaw
            )
        ) {
            return true;
        }
        match callee {
            RCallee::Runtime { member, .. } => self.interns.str(*member) == Some("dealloc"),
            RCallee::Direct { item, link_name } => {
                if self.plans.items.get(item).is_some_and(|e| {
                    matches!(
                        e.standard,
                        Some(StandardOperation::TypedDealloc | StandardOperation::TypedDeallocRaw)
                    )
                }) {
                    return true;
                }
                self.interns
                    .str(*link_name)
                    .is_some_and(|n| n.ends_with("__rust_dealloc"))
            }
            RCallee::Foreign { symbol, .. } => self
                .interns
                .str(*symbol)
                .is_some_and(|n| n.ends_with("__rust_dealloc")),
            _ => false,
        }
    }

    fn compute_scale_casts_flow_only_to_dealloc(
        &self,
        index: &PtrUseIndex,
        from_peeled: TypeId,
        to_peeled: TypeId,
    ) -> bool {
        let table = self.table;
        let func = self.func;
        let Some(locs) = index.ptr_casts.get(&(from_peeled, to_peeled)) else {
            return false;
        };
        let mut seeds = Vec::with_capacity(locs.len());
        for &loc in locs {
            let op = index.op(func, loc);
            let res = op.result.expect("indexed cast has result");
            let OpKind::Cast { from, to, .. } = &op.kind else {
                unreachable!("indexed cast op");
            };
            let from_form = table
                .get(table.peeled(*from))
                .and_then(|d| d.js.pointer_form());
            let to_form = table
                .get(table.peeled(*to))
                .and_then(|d| d.js.pointer_form());
            if !matches!(from_form, Some(PointerForm::Slot | PointerForm::FatSlice))
                || !matches!(to_form, Some(PointerForm::Slot | PointerForm::FatSlice))
            {
                return false;
            }
            seeds.push(res);
        }
        let mut seen = std::collections::BTreeSet::new();
        let mut queue = seeds;
        let mut saw_dealloc = false;
        while let Some(cur) = queue.pop() {
            if !seen.insert(cur) {
                continue;
            }
            for site in index.uses_of(func, cur) {
                match site {
                    PtrUseSite::EdgeArg(param) => queue.push(param),
                    PtrUseSite::Escape => return false,
                    PtrUseSite::Op(op) => match &op.kind {
                        OpKind::Copy(_) | OpKind::Move(_) => {
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::Cast {
                            kind:
                                CastKind::PtrToPtr
                                | CastKind::PointerCoercion
                                | CastKind::Transmute
                                | CastKind::Subtype,
                            from,
                            to,
                            ..
                        } => {
                            let from_form = table
                                .get(table.peeled(*from))
                                .and_then(|d| d.js.pointer_form());
                            let to_form = table
                                .get(table.peeled(*to))
                                .and_then(|d| d.js.pointer_form());
                            if !matches!(from_form, Some(PointerForm::Slot | PointerForm::FatSlice))
                                || !matches!(
                                    to_form,
                                    Some(PointerForm::Slot | PointerForm::FatSlice)
                                )
                            {
                                return false;
                            }
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::Aggregate { fields, .. } => {
                            let non_zst_count = fields
                                .iter()
                                .filter(|&&f| !table.is_zst(func.values[f].ty))
                                .count();
                            if non_zst_count != 1 {
                                return false;
                            }
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::Field { base, .. } if *base == cur => {
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::Discriminant(v) if *v == cur => {}
                        OpKind::Binary {
                            op:
                                mires_object::jir::semantic::BinaryOp::Eq
                                | mires_object::jir::semantic::BinaryOp::Ne,
                            l,
                            r,
                            ..
                        } if (*l == cur && self.is_null_ptr_const(*r))
                            || (*r == cur && self.is_null_ptr_const(*l)) => {}
                        OpKind::Call {
                            callee,
                            args,
                            semantic,
                            ..
                        } if self.is_dealloc_call_target(callee, semantic)
                            && args.first() == Some(&cur)
                            && !args[1..].contains(&cur) =>
                        {
                            saw_dealloc = true;
                        }
                        OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        } => {}
                        _ => return false,
                    },
                }
            }
        }
        saw_dealloc
    }

    fn is_null_ptr_const(&self, mut v: ValueId) -> bool {
        for _ in 0..8 {
            let Some(def) = self.def_of(v) else {
                return false;
            };
            match &def.kind {
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind:
                        CastKind::PointerWithExposedProvenance
                        | CastKind::PtrToPtr
                        | CastKind::PointerCoercion
                        | CastKind::Transmute
                        | CastKind::Subtype,
                    v: src,
                    ..
                } => v = *src,
                OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar {
                    bits: 0, ..
                }) => return true,
                _ => return false,
            }
        }
        false
    }

    fn const_scalar_zero(&self, mut v: ValueId) -> bool {
        for _ in 0..6 {
            let Some(def) = self.def_of(v) else {
                return false;
            };
            match &def.kind {
                OpKind::Copy(src) | OpKind::Move(src) => v = *src,
                OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar {
                    bits: 0, ..
                }) => {
                    return true;
                }
                _ => return false,
            }
        }
        false
    }

    /// True iff `v` traces directly back to a proven fresh, non-zeroed heap allocation (such as
    /// `alloc_impl_runtime(size, align, false)` or `__rust_alloc`) with zero pointer inputs, so
    /// the returned pointer is never a field-offset sub-pointer and never a zeroed block.
    fn is_proven_fresh_non_zeroed_alloc(&self, mut v: ValueId) -> bool {
        let table = self.table;
        for _ in 0..16 {
            let Some(def) = self.def_of(v) else {
                return false;
            };
            match &def.kind {
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind:
                        CastKind::PtrToPtr
                        | CastKind::PointerCoercion
                        | CastKind::Transmute
                        | CastKind::Subtype,
                    v: src,
                    ..
                }
                | OpKind::Field { base: src, .. }
                | OpKind::SliceView { ptr: src, .. } => v = *src,
                OpKind::Aggregate { fields, .. } => {
                    let mut non_zst = fields
                        .iter()
                        .copied()
                        .filter(|&f| !table.is_zst(self.func.values[f].ty));
                    let Some(only) = non_zst.next() else {
                        return false;
                    };
                    if non_zst.next().is_some() {
                        return false;
                    }
                    v = only;
                }
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } if !semantic.is_host() => match callee {
                    RCallee::Runtime { member, .. } => {
                        return self.interns.str(*member) == Some("alloc");
                    }
                    RCallee::Direct { link_name, .. } => {
                        let Some(name) = self.interns.str(*link_name) else {
                            return false;
                        };
                        if name.ends_with("__rust_alloc")
                            && !name.ends_with("__rust_alloc_zeroed")
                            && !name.contains("error_handler")
                        {
                            return true;
                        }
                        if is_alloc_impl_link_name(name) {
                            // Every arg must be scalar/layout/ZST (no pointers) and any `bool`
                            // `zeroed` flag must be constant `false` (0).
                            let mut saw_zeroed_false = false;
                            for &arg in args {
                                let arg_ty = table.peeled(self.func.values[arg].ty);
                                match value::kind(table, arg_ty) {
                                    Some(TypeKind::Bool) => {
                                        if !self.const_scalar_zero(arg) {
                                            return false;
                                        }
                                        saw_zeroed_false = true;
                                    }
                                    Some(TypeKind::Integer { .. }) => {}
                                    _ if table.is_zst(arg_ty) => {}
                                    Some(TypeKind::Adt {
                                        kind: AdtKind::Enum { variants, .. },
                                        ..
                                    }) if variants.iter().all(|v| v.fields.is_empty()) => {}
                                    Some(TypeKind::Adt {
                                        kind: AdtKind::Struct { fields, .. },
                                        ..
                                    }) if fields.iter().all(|f| {
                                        let ft = table.peeled(f.ty);
                                        matches!(
                                            value::kind(table, ft),
                                            Some(TypeKind::Integer { .. })
                                        ) || table.is_zst(ft)
                                    }) => {}
                                    _ => return false,
                                }
                            }
                            return saw_zeroed_false;
                        }
                        return false;
                    }
                    _ => return false,
                },
                _ => return false,
            }
        }
        false
    }

    fn compute_unscale_casts_fresh_non_zeroed_whole_store(
        &self,
        index: &PtrUseIndex,
        from_peeled: TypeId,
        to_peeled: TypeId,
    ) -> bool {
        let table = self.table;
        let func = self.func;
        let Some(locs) = index.ptr_casts.get(&(from_peeled, to_peeled)) else {
            return false;
        };
        let mut saw_cast = false;
        for &loc in locs {
            let block = &func.blocks[loc.block];
            let op_idx = loc.op_idx as usize;
            let Some(op) = block.plain_ops.get(op_idx) else {
                continue;
            };
            let res = op.result.expect("indexed cast has result");
            let OpKind::Cast { v, .. } = &op.kind else {
                unreachable!("indexed cast op");
            };
            saw_cast = true;
            if !self.is_proven_fresh_non_zeroed_alloc(*v) {
                return false;
            }
            let mut aliases = std::collections::BTreeSet::new();
            aliases.insert(res);
            let mut found_whole_store = false;
            for next_op in &block.plain_ops[op_idx + 1..] {
                match &next_op.kind {
                    OpKind::Copy(src)
                    | OpKind::Move(src)
                    | OpKind::Cast {
                        kind:
                            CastKind::PtrToPtr
                            | CastKind::PointerCoercion
                            | CastKind::Transmute
                            | CastKind::Subtype,
                        v: src,
                        ..
                    } if aliases.contains(src) => {
                        if let Some(r) = next_op.result {
                            aliases.insert(r);
                        }
                    }
                    OpKind::Aggregate { fields, .. }
                        if fields.iter().any(|f| aliases.contains(f)) =>
                    {
                        let non_zst_count = fields
                            .iter()
                            .filter(|&&f| !table.is_zst(func.values[f].ty))
                            .count();
                        if non_zst_count != 1 {
                            return false;
                        }
                        if let Some(r) = next_op.result {
                            aliases.insert(r);
                        }
                    }
                    OpKind::Field { base, .. } if aliases.contains(base) => {
                        if let Some(r) = next_op.result {
                            aliases.insert(r);
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(src),
                        path,
                        mutable: true,
                    } if aliases.contains(src)
                        && (path.is_empty() || matches!(path.as_slice(), [Proj::Deref])) =>
                    {
                        if let Some(r) = next_op.result {
                            aliases.insert(r);
                        }
                    }
                    OpKind::StoreThrough { ptr, v: val } if aliases.contains(ptr) => {
                        if table.peeled(func.values[*val].ty) == to_peeled && !aliases.contains(val)
                        {
                            found_whole_store = true;
                            break;
                        }
                        return false;
                    }
                    _ => {
                        // Any other op that observes an alias before the whole store fails closed.
                        if next_op.kind.uses().iter().any(|u| aliases.contains(u)) {
                            return false;
                        }
                    }
                }
            }
            if !found_whole_store {
                return false;
            }
        }
        saw_cast
    }

    fn compute_unscale_scalar_casts_are_intrinsic_access(
        &self,
        index: &PtrUseIndex,
        from_peeled: TypeId,
        to_peeled: TypeId,
        direct_ref_copy_casts: Option<&std::collections::BTreeSet<ValueId>>,
    ) -> bool {
        let table = self.table;
        let func = self.func;
        let Some(locs) = index.ptr_casts.get(&(from_peeled, to_peeled)) else {
            return false;
        };
        let mut seeds = Vec::with_capacity(locs.len());
        for &loc in locs {
            let op = index.op(func, loc);
            let res = op.result.expect("indexed cast has result");
            let OpKind::Cast { v, from, .. } = &op.kind else {
                unreachable!("indexed cast op");
            };
            let fp = value::pointee_of(table, table.peeled(*from)).expect("indexed cast pointee");
            if table.crosses_transparent_union(fp)
                || direct_ref_copy_casts.is_some_and(|set| set.contains(&res))
                || (!self.is_inline(res) && self.is_inline(*v))
            {
                return false;
            }
            seeds.push(res);
        }
        let mut seen = std::collections::BTreeSet::new();
        let mut queue = seeds;
        while let Some(cur) = queue.pop() {
            if !seen.insert(cur) {
                continue;
            }
            for site in index.uses_of(func, cur) {
                let PtrUseSite::Op(op) = site else {
                    return false;
                };
                match &op.kind {
                    OpKind::Copy(_) | OpKind::Move(_) => {
                        let Some(r) = op.result else { return false };
                        queue.push(r);
                    }
                    OpKind::Aggregate { fields, .. } if fields.len() == 1 => {
                        let Some(r) = op.result else { return false };
                        queue.push(r);
                    }
                    OpKind::Field { base, field: 0, .. } if *base == cur => {
                        let Some(r) = op.result else { return false };
                        queue.push(r);
                    }
                    OpKind::Intrinsic {
                        name, types, args, ..
                    } if matches!(
                        self.interns.str(*name),
                        Some(
                            "read_via_copy"
                                | "volatile_load"
                                | "unaligned_volatile_load"
                                | "write_via_move"
                                | "volatile_store"
                                | "unaligned_volatile_store"
                                | "nontemporal_store"
                        )
                    ) && types.first().is_some_and(|t| table.peeled(*t) == to_peeled)
                        && args.first() == Some(&cur)
                        && args.get(1) != Some(&cur) => {}
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    _ => return false,
                }
            }
        }
        true
    }

    /// Walks an offset-0 non-ZST struct/tuple field chain from `from` down to `to`, rejecting
    /// `PodFlat`, `SoaVec`, special representations, `"__proto__"`, and intermediate transparent
    /// unions (`MaybeUninit<Inner>`).
    pub(super) fn offset0_struct_field_chain(
        &self,
        from: TypeId,
        to: TypeId,
    ) -> Option<Vec<FieldKey>> {
        let table = self.table;
        let to = table.peeled(to);
        let to_size = value::size_of(table, to)?;
        if to_size == 0 || self.pod_flat_layout(to).is_some() {
            return None;
        }
        let mut current = table.peeled(from);
        if current == to {
            return None;
        }
        let mut keys = Vec::new();
        for _ in 0..super::cast::CAST_DEPTH {
            if self.pod_flat_layout(current).is_some()
                || self
                    .plans
                    .soa
                    .is_some_and(|s| s.get(table, current).is_some())
            {
                return None;
            }
            let desc = table.get(current)?;
            if !desc.layout.is_sized()
                || desc.layout.is_zst()
                || !table.is_indirect(current)
                || desc.candidate().is_special_repr()
                || matches!(
                    desc.boundary_kind(),
                    BoundaryKind::StdHashMap | BoundaryKind::StdHashSet
                )
            {
                return None;
            }
            let cur_size = desc.layout.size()?;
            if cur_size < to_size {
                return None;
            }
            let fields = match &desc.kind {
                TypeKind::Adt {
                    kind: AdtKind::Struct { fields, .. },
                    ..
                } => fields.as_slice(),
                TypeKind::Tuple(elems)
                | TypeKind::Closure { upvars: elems, .. }
                | TypeKind::CoroutineClosure { upvars: elems, .. }
                    if desc.js.positional_fields().len() == elems.len() =>
                {
                    desc.js.positional_fields()
                }
                _ => return None,
            };
            let first = fields.iter().find(|f| {
                f.offset == 0 && !table.is_zst(f.ty) && !matches!(f.key, FieldKey::Transparent)
            })?;
            if let FieldKey::Name(name_id) = first.key {
                if self.interns.str(name_id)? == "__proto__" {
                    return None;
                }
            }
            keys.push(first.key);
            let next = table.peeled(first.ty);
            if next == to {
                return Some(keys);
            }
            if table.crosses_transparent_union(first.ty) {
                return None;
            }
            current = next;
        }
        None
    }

    fn collect_offset0_cast_seeds(
        &self,
        index: &PtrUseIndex,
        from_peeled: TypeId,
        to_peeled: TypeId,
    ) -> Option<Vec<ValueId>> {
        let table = self.table;
        let func = self.func;
        if index
            .transmute_ptr_casts
            .contains(&(from_peeled, to_peeled))
        {
            return None;
        }
        let locs = index.ptr_casts.get(&(from_peeled, to_peeled))?;
        if locs.is_empty() {
            return None;
        }
        let mut seeds = Vec::with_capacity(locs.len());
        for &loc in locs {
            let op = index.op(func, loc);
            let res = op.result.expect("indexed cast has result");
            let OpKind::Cast { from, to, .. } = &op.kind else {
                unreachable!("indexed cast op");
            };
            let fp = value::pointee_of(table, table.peeled(*from))?;
            let tp = value::pointee_of(table, table.peeled(*to))?;
            if table.crosses_transparent_union(fp)
                || !Self::is_thin_sized_pointee(table, fp)
                || !Self::is_thin_sized_pointee(table, tp)
            {
                return None;
            }
            seeds.push(res);
        }
        Some(seeds)
    }

    fn is_thin_sized_pointee(table: &TypeTable, pt: TypeId) -> bool {
        is_thin_sized_pointee(table, pt)
    }

    fn is_safe_zst_erasure_site(
        &self,
        index: &PtrUseIndex,
        erased_res: Option<ValueId>,
        zst: TypeId,
        non_arith_zst: Option<&BTreeSet<TypeId>>,
        erased_facts: Option<&ErasedCastFacts>,
    ) -> bool {
        if non_arith_zst.is_some_and(|set| set.contains(&zst)) {
            return true;
        }
        let (Some(facts), Some(res)) = (erased_facts, erased_res) else {
            return false;
        };
        if !facts.has_safe_erased_adts() {
            return false;
        }
        let mut resolve_callee = |key: AdtFieldKey, ptr_fidx: usize, fields: &[ValueId]| {
            if facts.safe_erased_adt_fields.contains(&key) {
                return None;
            }
            // Inspect ONLY the Stage-2-verified paired `fn_fidx` for `key`.
            let &fn_fidx = facts.adt_key_fn_fidx.get(&key)?;
            let fn_idx = fn_fidx as usize;
            if fn_idx == ptr_fidx {
                return None;
            }
            let &fn_val = fields.get(fn_idx)?;
            trace_transmuted_fn_input_with(
                self.func,
                self.table,
                self.interns,
                |v| self.def_of(v),
                fn_val,
                zst,
            )
            .and_then(|rec| rec.item)
        };
        collect_local_zst_adt_field_sinks(
            self.func,
            self.table,
            self.interns,
            index,
            res,
            zst,
            &mut resolve_callee,
        )
        .is_some_and(|sinks| {
            !sinks.is_empty()
                && sinks
                    .iter()
                    .all(|&(key, callee)| facts.is_safe_adt_field_for_callee(key, callee))
        })
    }

    fn compute_field_raw_view_mode(
        &self,
        index: &PtrUseIndex,
        result: ValueId,
    ) -> FieldRawViewMode {
        let table = self.table;
        let func = self.func;
        let Some(res_ty) = func.ty(result) else {
            return FieldRawViewMode::General;
        };
        let Some(seed_pt_raw) = value::pointee_of(table, table.peeled(res_ty)) else {
            return FieldRawViewMode::General;
        };
        if table.crosses_transparent_union(seed_pt_raw)
            || !is_thin_sized_pointee(table, seed_pt_raw)
        {
            return FieldRawViewMode::General;
        }
        let seed_pt = table.peeled(seed_pt_raw);
        let def_block = self.def_loc(result).map(|(b, _)| RBlockId(b));
        let non_arith_zst = self.non_arith_zst_erasers();
        let erased_facts = match self.plans.erased_cast_info {
            super::super::ErasedCastInfo::Facts(facts) if facts.has_safe_erased_adts() => {
                Some(facts)
            }
            _ => None,
        };

        let mut queue = vec![result];
        let mut seen = BTreeSet::new();
        let mut saw_deref = false;
        let mut saw_zst_erase = false;
        let mut crossed_cfg = false;

        while let Some(cur) = queue.pop() {
            if !seen.insert(cur) {
                continue;
            }
            let cur_pointee = func
                .ty(cur)
                .and_then(|ty| value::pointee_of(table, table.peeled(ty)))
                .map(|pt| table.peeled(pt));
            for site in index.uses_with_locs(func, cur) {
                let op = match site {
                    PtrUseSiteWithLoc::EdgeArg(param) => {
                        crossed_cfg = true;
                        queue.push(param);
                        continue;
                    }
                    PtrUseSiteWithLoc::Escape => return FieldRawViewMode::General,
                    PtrUseSiteWithLoc::Op(loc, op) => {
                        if def_block != Some(loc.block) {
                            crossed_cfg = true;
                        }
                        op
                    }
                };
                match &op.kind {
                    OpKind::Copy(src) | OpKind::Move(src) if *src == cur => {
                        let Some(r) = op.result else {
                            return FieldRawViewMode::General;
                        };
                        queue.push(r);
                    }
                    OpKind::Cast {
                        kind: CastKind::Subtype,
                        v,
                        ..
                    } if *v == cur => {
                        let Some(r) = op.result else {
                            return FieldRawViewMode::General;
                        };
                        queue.push(r);
                    }
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                        v,
                        to,
                        ..
                    } if *v == cur => {
                        let Some(cur_pt) = cur_pointee else {
                            return FieldRawViewMode::General;
                        };
                        let peeled_to = table.peeled(*to);
                        if let Some(z) = zst_raw_pointee(table, peeled_to) {
                            if self.is_safe_zst_erasure_site(
                                index,
                                op.result,
                                z,
                                non_arith_zst,
                                erased_facts,
                            ) {
                                saw_zst_erase = true;
                                continue;
                            }
                            return FieldRawViewMode::General;
                        }
                        if !matches!(
                            value::kind(table, peeled_to),
                            Some(TypeKind::RawPointer { .. } | TypeKind::Reference { .. })
                        ) {
                            return FieldRawViewMode::General;
                        }
                        let Some(to_pt_raw) = value::pointee_of(table, peeled_to) else {
                            return FieldRawViewMode::General;
                        };
                        if table.crosses_transparent_union(to_pt_raw)
                            || !is_thin_sized_pointee(table, to_pt_raw)
                            || table.peeled(to_pt_raw) != cur_pt
                        {
                            return FieldRawViewMode::General;
                        }
                        let Some(r) = op.result else {
                            return FieldRawViewMode::General;
                        };
                        queue.push(r);
                    }
                    OpKind::Aggregate {
                        ty,
                        variant,
                        active_field,
                        fields,
                    } if is_single_non_zst_wrapper_aggregate(
                        table,
                        func,
                        *ty,
                        *variant,
                        *active_field,
                        fields,
                    ) =>
                    {
                        let Some(r) = op.result else {
                            return FieldRawViewMode::General;
                        };
                        queue.push(r);
                    }
                    OpKind::Field { base, .. } if *base == cur => {
                        let Some(r) = op.result else {
                            return FieldRawViewMode::General;
                        };
                        if func.ty(r).is_some_and(|ty| !table.is_zst(ty)) {
                            queue.push(r);
                        }
                    }
                    OpKind::Deref(p) if *p == cur => {
                        saw_deref = true;
                    }
                    OpKind::StoreThrough { ptr, v } if *ptr == cur && *v != cur => {
                        saw_deref = true;
                    }
                    OpKind::Intrinsic { name, args, .. }
                        if args.first() == Some(&cur) && !args[1..].contains(&cur) =>
                    {
                        let n = self.interns.str(*name);
                        if is_single_element_intrinsic(n) {
                            saw_deref = true;
                        } else if matches!(n, Some("transmute" | "transmute_unchecked"))
                            && args.len() == 1
                        {
                            let Some(z) = op
                                .result
                                .and_then(|r| func.ty(r))
                                .and_then(|ty| zst_raw_pointee(table, ty))
                            else {
                                return FieldRawViewMode::General;
                            };
                            if self.is_safe_zst_erasure_site(
                                index,
                                op.result,
                                z,
                                non_arith_zst,
                                erased_facts,
                            ) {
                                saw_zst_erase = true;
                            } else {
                                return FieldRawViewMode::General;
                            }
                        } else {
                            return FieldRawViewMode::General;
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        ..
                    } if *r == cur && path.as_slice() == [Proj::Deref] => {
                        let Some(res) = op.result else {
                            return FieldRawViewMode::General;
                        };
                        queue.push(res);
                    }
                    OpKind::RawView {
                        root: Root::Value(r),
                        path,
                        ..
                    } if *r == cur
                        && matches!(path.first(), Some(Proj::Deref))
                        && !path
                            .iter()
                            .any(|pr| matches!(pr, Proj::Index(iv) if *iv == cur)) =>
                    {
                        let Some(cur_pt) = cur_pointee else {
                            return FieldRawViewMode::General;
                        };
                        let start_pt =
                            value::pointee_of(table, func.values[cur].ty).unwrap_or(cur_pt);
                        match classify_raw_view_after_deref(table, start_pt, &path[1..]) {
                            RawViewDerefStep::TransparentOnly => {
                                let Some(res) = op.result else {
                                    return FieldRawViewMode::General;
                                };
                                queue.push(res);
                            }
                            RawViewDerefStep::CrossedRealField if table.is_indirect(cur_pt) => {
                                saw_deref = true;
                            }
                            RawViewDerefStep::CrossedRealField | RawViewDerefStep::Unsupported => {
                                return FieldRawViewMode::General;
                            }
                        }
                    }
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    _ => return FieldRawViewMode::General,
                }
            }
        }

        if !saw_deref && !saw_zst_erase {
            return FieldRawViewMode::General;
        }
        let elide_field_ptr = saw_deref
            && !saw_zst_erase
            && !crossed_cfg
            && (self.is_inline_direct_deref(index, result, seed_pt)
                || self.has_unconditional_same_block_deref(result, seed_pt));
        FieldRawViewMode::SingleElementOnly { elide_field_ptr }
    }

    /// True iff `result` (and any single-use inline forwarding ops) is inlined directly into a
    /// deref, store-through, or single-element load/store/atomic intrinsic.
    fn is_inline_direct_deref(
        &self,
        index: &PtrUseIndex,
        result: ValueId,
        seed_pt: TypeId,
    ) -> bool {
        let table = self.table;
        let func = self.func;
        let mut cur = result;
        let mut seen = BTreeSet::new();
        for _ in 0..16 {
            if !self.is_inline(cur) || !seen.insert(cur) {
                return false;
            }
            let mut uses = index.uses_of(func, cur);
            let Some(PtrUseSite::Op(op)) = uses.next() else {
                return false;
            };
            if uses.next().is_some() {
                return false;
            }
            match &op.kind {
                OpKind::Deref(p) if *p == cur => return true,
                OpKind::StoreThrough { ptr, v } if *ptr == cur && *v != cur => return true,
                OpKind::Intrinsic { name, args, .. }
                    if args.first() == Some(&cur)
                        && !args[1..].contains(&cur)
                        && is_single_element_intrinsic(self.interns.str(*name)) =>
                {
                    return true;
                }
                OpKind::Copy(src) | OpKind::Move(src) if *src == cur => {
                    let Some(r) = op.result else { return false };
                    cur = r;
                }
                OpKind::Cast {
                    kind: CastKind::Subtype,
                    v,
                    ..
                } if *v == cur => {
                    let Some(r) = op.result else { return false };
                    cur = r;
                }
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                    v,
                    to,
                    ..
                } if *v == cur => {
                    let Some(to_pt_raw) = value::pointee_of(table, table.peeled(*to)) else {
                        return false;
                    };
                    if table.crosses_transparent_union(to_pt_raw)
                        || !is_thin_sized_pointee(table, to_pt_raw)
                        || table.peeled(to_pt_raw) != seed_pt
                    {
                        return false;
                    }
                    let Some(r) = op.result else { return false };
                    cur = r;
                }
                OpKind::Aggregate {
                    ty,
                    variant,
                    active_field,
                    fields,
                } if is_single_non_zst_wrapper_aggregate(
                    table,
                    func,
                    *ty,
                    *variant,
                    *active_field,
                    fields,
                ) =>
                {
                    let Some(r) = op.result else { return false };
                    cur = r;
                }
                OpKind::Field { base, .. } if *base == cur => {
                    let Some(r) = op.result else { return false };
                    cur = r;
                }
                OpKind::BorrowView {
                    root: Root::Value(r),
                    path,
                    ..
                } if *r == cur && path.as_slice() == [Proj::Deref] => {
                    if table.is_indirect(seed_pt) {
                        return true;
                    }
                    let Some(res) = op.result else { return false };
                    cur = res;
                }
                _ => return false,
            }
        }
        false
    }

    /// True iff `result` (or a same-block copy/move/transparent-cast chain) reaches a direct
    /// deref/store/load-store-intrinsic in `result`'s defining block with zero potentially
    /// throwing or diverging ops in between.
    fn has_unconditional_same_block_deref(&self, result: ValueId, seed_pt: TypeId) -> bool {
        let table = self.table;
        let func = self.func;
        let Some((block_idx, op_idx)) = self.def_loc(result) else {
            return false;
        };
        let block = &func.blocks[RBlockId(block_idx)];
        let idx = op_idx as usize;
        if idx >= block.plain_ops.len() {
            return false;
        }
        let mut aliases = BTreeSet::from([result]);
        for next_op in &block.plain_ops[idx + 1..] {
            match &next_op.kind {
                OpKind::Deref(p) if aliases.contains(p) => return true,
                OpKind::StoreThrough { ptr, v }
                    if aliases.contains(ptr) && !aliases.contains(v) =>
                {
                    return true;
                }
                OpKind::Intrinsic { name, args, .. }
                    if args.first().is_some_and(|a| aliases.contains(a))
                        && !args[1..].iter().any(|a| aliases.contains(a))
                        && is_single_element_intrinsic(self.interns.str(*name)) =>
                {
                    return true;
                }
                OpKind::Copy(src) | OpKind::Move(src) if aliases.contains(src) => {
                    if let Some(r) = next_op.result {
                        aliases.insert(r);
                    }
                    continue;
                }
                OpKind::Cast {
                    kind: CastKind::Subtype,
                    v,
                    ..
                } if aliases.contains(v) => {
                    if let Some(r) = next_op.result {
                        aliases.insert(r);
                    }
                    continue;
                }
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                    v,
                    to,
                    ..
                } if aliases.contains(v) => {
                    let Some(to_pt_raw) = value::pointee_of(table, table.peeled(*to)) else {
                        return false;
                    };
                    if table.crosses_transparent_union(to_pt_raw)
                        || !is_thin_sized_pointee(table, to_pt_raw)
                        || table.peeled(to_pt_raw) != seed_pt
                    {
                        return false;
                    }
                    if let Some(r) = next_op.result {
                        aliases.insert(r);
                    }
                    continue;
                }
                OpKind::Aggregate {
                    ty,
                    variant,
                    active_field,
                    fields,
                } if fields.iter().any(|f| aliases.contains(f)) => {
                    if !is_single_non_zst_wrapper_aggregate(
                        table,
                        func,
                        *ty,
                        *variant,
                        *active_field,
                        fields,
                    ) {
                        return false;
                    }
                    if let Some(r) = next_op.result {
                        aliases.insert(r);
                    }
                    continue;
                }
                OpKind::Field { base, .. } if aliases.contains(base) => {
                    if let Some(r) = next_op.result {
                        if func.ty(r).is_some_and(|ty| !table.is_zst(ty)) {
                            aliases.insert(r);
                        }
                    }
                    continue;
                }
                OpKind::BorrowView {
                    root: Root::Value(r),
                    path,
                    ..
                } if aliases.contains(r) && path.as_slice() == [Proj::Deref] => {
                    if table.is_indirect(seed_pt) {
                        return true;
                    }
                    if let Some(res) = next_op.result {
                        aliases.insert(res);
                    }
                    continue;
                }
                OpKind::RawView {
                    root: Root::Value(r),
                    path,
                    ..
                } if aliases.contains(r)
                    && matches!(path.first(), Some(Proj::Deref))
                    && !path.iter().any(|pr| matches!(pr, Proj::Index(_))) =>
                {
                    let start_pt = value::pointee_of(table, func.values[*r].ty).unwrap_or(seed_pt);
                    if classify_raw_view_after_deref(table, start_pt, &path[1..])
                        == RawViewDerefStep::TransparentOnly
                    {
                        if let Some(res) = next_op.result {
                            aliases.insert(res);
                        }
                        continue;
                    }
                    return false;
                }
                _ => {}
            }
            if !is_guaranteed_non_throwing_op(table, next_op) {
                return false;
            }
        }
        false
    }

    fn compute_offset0_cast_mode(
        &self,
        index: &PtrUseIndex,
        from_peeled: TypeId,
        to_peeled: TypeId,
    ) -> Offset0CastMode {
        let table = self.table;
        let func = self.func;
        let Some(mut queue) = self.collect_offset0_cast_seeds(index, from_peeled, to_peeled) else {
            return Offset0CastMode::None;
        };
        let mut seen = BTreeSet::new();
        let mut saw_deref = false;
        let mut saw_write = false;
        while let Some(cur) = queue.pop() {
            if !seen.insert(cur) {
                continue;
            }
            let cur_pointee = value::pointee_of(table, table.peeled(func.values[cur].ty))
                .map(|pt| table.peeled(pt));
            for site in index.uses_of(func, cur) {
                match site {
                    PtrUseSite::EdgeArg(param) => queue.push(param),
                    PtrUseSite::Escape => return Offset0CastMode::None,
                    PtrUseSite::Op(op) => match &op.kind {
                        OpKind::Copy(_)
                        | OpKind::Move(_)
                        | OpKind::Cast {
                            kind: CastKind::Subtype,
                            ..
                        } => {
                            let Some(r) = op.result else {
                                return Offset0CastMode::None;
                            };
                            queue.push(r);
                        }
                        OpKind::Cast {
                            kind:
                                CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                            to,
                            ..
                        } => {
                            let Some(cur_pt) = cur_pointee else {
                                return Offset0CastMode::None;
                            };
                            let Some(next_pt_raw) = value::pointee_of(table, table.peeled(*to))
                            else {
                                return Offset0CastMode::None;
                            };
                            if !Self::is_thin_sized_pointee(table, next_pt_raw) {
                                return Offset0CastMode::None;
                            }
                            let next_pt = table.peeled(next_pt_raw);
                            if next_pt != cur_pt
                                && self.offset0_struct_field_chain(cur_pt, next_pt).is_none()
                            {
                                return Offset0CastMode::None;
                            }
                            let Some(r) = op.result else {
                                return Offset0CastMode::None;
                            };
                            queue.push(r);
                        }
                        OpKind::Aggregate {
                            variant: 0,
                            active_field: None,
                            fields,
                            ..
                        } => {
                            let non_zst_count = fields
                                .iter()
                                .filter(|&&f| !table.is_zst(func.values[f].ty))
                                .count();
                            if non_zst_count != 1 {
                                return Offset0CastMode::None;
                            }
                            let Some(r) = op.result else {
                                return Offset0CastMode::None;
                            };
                            queue.push(r);
                        }
                        OpKind::Field { base, .. } if *base == cur => {
                            let Some(r) = op.result else {
                                return Offset0CastMode::None;
                            };
                            queue.push(r);
                        }
                        OpKind::Deref(p) if *p == cur => {
                            saw_deref = true;
                        }
                        OpKind::StoreThrough { ptr, v } if *ptr == cur && *v != cur => {
                            saw_deref = true;
                            saw_write = true;
                        }
                        OpKind::BorrowView {
                            root: Root::Value(r),
                            path,
                            mutable,
                        } if *r == cur
                            && matches!(path.first(), Some(Proj::Deref))
                            && !path
                                .iter()
                                .any(|pr| matches!(pr, Proj::Index(iv) if *iv == cur)) =>
                        {
                            let Some(cur_pt) = cur_pointee else {
                                return Offset0CastMode::None;
                            };
                            if path.len() == 1 {
                                if table.is_indirect(cur_pt) {
                                    saw_deref = true;
                                    if *mutable {
                                        saw_write = true;
                                    }
                                } else {
                                    let Some(res) = op.result else {
                                        return Offset0CastMode::None;
                                    };
                                    queue.push(res);
                                }
                            } else if table.is_indirect(cur_pt)
                                && path[1..].iter().any(|pr| {
                                    matches!(
                                        pr,
                                        Proj::Field { .. }
                                            | Proj::Index(_)
                                            | Proj::ConstantIndex { .. }
                                            | Proj::Subslice { .. }
                                    )
                                })
                            {
                                saw_deref = true;
                                if *mutable {
                                    saw_write = true;
                                }
                            } else {
                                return Offset0CastMode::None;
                            }
                        }
                        OpKind::RawView {
                            root: Root::Value(r),
                            path,
                            mutable,
                        } if *r == cur
                            && matches!(path.first(), Some(Proj::Deref))
                            && !path
                                .iter()
                                .any(|pr| matches!(pr, Proj::Index(iv) if *iv == cur)) =>
                        {
                            let Some(cur_pt) = cur_pointee else {
                                return Offset0CastMode::None;
                            };
                            let mut cur_ty =
                                value::pointee_of(table, func.values[cur].ty).unwrap_or(cur_pt);
                            let mut crossed_real_field = false;
                            let mut valid = true;
                            for pr in &path[1..] {
                                match pr {
                                    Proj::Downcast { .. } => {}
                                    Proj::Field { field, ty } => {
                                        if table
                                            .field(
                                                cur_ty,
                                                None,
                                                mires_object::jir::types::FieldIdx(*field),
                                            )
                                            .is_some_and(|f| f.key == FieldKey::Transparent)
                                        {
                                            cur_ty = *ty;
                                        } else {
                                            crossed_real_field = true;
                                            break;
                                        }
                                    }
                                    _ => {
                                        valid = false;
                                        break;
                                    }
                                }
                            }
                            if !valid {
                                return Offset0CastMode::None;
                            }
                            if !crossed_real_field {
                                let Some(res) = op.result else {
                                    return Offset0CastMode::None;
                                };
                                queue.push(res);
                            } else if table.is_indirect(cur_pt) {
                                saw_deref = true;
                                if *mutable {
                                    saw_write = true;
                                }
                            } else {
                                return Offset0CastMode::None;
                            }
                        }
                        OpKind::Intrinsic { name, args, .. }
                            if args.first() == Some(&cur) && !args[1..].contains(&cur) =>
                        {
                            let Some(n) = self.interns.str(*name) else {
                                return Offset0CastMode::None;
                            };
                            if matches!(
                                n,
                                "read_via_copy" | "volatile_load" | "unaligned_volatile_load"
                            ) || n.starts_with("atomic_load")
                            {
                                saw_deref = true;
                            } else if matches!(
                                n,
                                "write_via_move"
                                    | "volatile_store"
                                    | "unaligned_volatile_store"
                                    | "nontemporal_store"
                            ) || n.starts_with("atomic_")
                            {
                                saw_deref = true;
                                saw_write = true;
                            } else {
                                return Offset0CastMode::None;
                            }
                        }
                        OpKind::Call {
                            callee: RCallee::Direct { item, link_name },
                            args,
                            semantic: CallSemantic::Ordinary,
                            ..
                        } => {
                            let Some(writes) =
                                self.check_direct_call_offset0_only(*item, *link_name, args, cur)
                            else {
                                return Offset0CastMode::None;
                            };
                            saw_deref = true;
                            if writes {
                                saw_write = true;
                            }
                        }
                        OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        } => {}
                        _ => return Offset0CastMode::None,
                    },
                }
            }
        }
        if !saw_deref {
            Offset0CastMode::None
        } else if saw_write {
            Offset0CastMode::ReadWrite
        } else {
            Offset0CastMode::ReadOnly
        }
    }

    /// True iff `cast_res` (the result of an offset-0 pointer cast) flows solely into consumers
    /// that read the existing value (loads, derefs, read-modify-write atomics, or read-only
    /// `offset0_only` direct callees) — rejecting pure stores (`atomic_store*`, `write_via_move`,
    /// `StoreThrough`, read-write callees) that could lawfully initialize an uninitialized raw
    /// allocation.
    fn cast_result_only_reads_or_rmw_atomics(
        &self,
        index: &PtrUseIndex,
        cast_res: ValueId,
    ) -> bool {
        let table = self.table;
        let func = self.func;
        let Some(seed_pt) = value::pointee_of(table, table.peeled(func.values[cast_res].ty))
            .map(|p| table.peeled(p))
        else {
            return false;
        };
        let mut queue = vec![cast_res];
        let mut seen = BTreeSet::new();
        let mut saw_read_or_rmw = false;
        while let Some(cur) = queue.pop() {
            if !seen.insert(cur) {
                continue;
            }
            for site in index.uses_of(func, cur) {
                match site {
                    PtrUseSite::EdgeArg(param) => queue.push(param),
                    PtrUseSite::Escape => return false,
                    PtrUseSite::Op(op) => match &op.kind {
                        OpKind::Copy(_) | OpKind::Move(_) => {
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
                            kind:
                                CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                            to,
                            ..
                        } => {
                            let Some(next_pt_raw) = value::pointee_of(table, table.peeled(*to))
                            else {
                                return false;
                            };
                            if !Self::is_thin_sized_pointee(table, next_pt_raw)
                                || table.peeled(next_pt_raw) != seed_pt
                            {
                                return false;
                            }
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::Aggregate {
                            variant: 0,
                            active_field: None,
                            fields,
                            ..
                        } => {
                            let non_zst_count = fields
                                .iter()
                                .filter(|&&f| !table.is_zst(func.values[f].ty))
                                .count();
                            if non_zst_count != 1 {
                                return false;
                            }
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::Field { base, .. } if *base == cur => {
                            let Some(r) = op.result else { return false };
                            queue.push(r);
                        }
                        OpKind::Deref(p) if *p == cur => {
                            saw_read_or_rmw = true;
                        }
                        OpKind::BorrowView {
                            root: Root::Value(r),
                            path,
                            mutable: false,
                        } if *r == cur && path.as_slice() == [Proj::Deref] => {
                            if table.is_indirect(seed_pt) {
                                saw_read_or_rmw = true;
                            } else {
                                let Some(res) = op.result else { return false };
                                queue.push(res);
                            }
                        }
                        OpKind::RawView {
                            root: Root::Value(r),
                            path,
                            ..
                        } if *r == cur && path.as_slice() == [Proj::Deref] => {
                            let Some(res) = op.result else { return false };
                            queue.push(res);
                        }
                        OpKind::Intrinsic { name, args, .. }
                            if args.first() == Some(&cur) && !args[1..].contains(&cur) =>
                        {
                            let Some(n) = self.interns.str(*name) else {
                                return false;
                            };
                            if matches!(
                                n,
                                "read_via_copy" | "volatile_load" | "unaligned_volatile_load"
                            ) || (n.starts_with("atomic_") && !n.starts_with("atomic_store"))
                            {
                                saw_read_or_rmw = true;
                            } else {
                                return false;
                            }
                        }
                        OpKind::Call {
                            callee: RCallee::Direct { item, link_name },
                            args,
                            semantic: CallSemantic::Ordinary,
                            ..
                        } => {
                            // Only read-only (`writes == false`) callees prove existing
                            // initialization without knowing whether a write-capable callee
                            // does a pure store vs RMW.
                            if self.check_direct_call_offset0_only(*item, *link_name, args, cur)
                                != Some(false)
                            {
                                return false;
                            }
                            saw_read_or_rmw = true;
                        }
                        OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        } => {}
                        _ => return false,
                    },
                }
            }
        }
        saw_read_or_rmw
    }

    /// Checks every argument slot passing `cur` into an ordinary direct call against the
    /// whole-program `offset0_only` table (accounting for `abi_flat` call retargets and clones),
    /// returning `Some(any_writes)` iff `cur` appears at least once and every slot is proven
    /// offset-0-only.
    fn check_direct_call_offset0_only(
        &self,
        item: ItemId,
        link_name: mires_object::jir::interns::StrId,
        args: &[ValueId],
        cur: ValueId,
    ) -> Option<bool> {
        let lookup_off0 = |slot_idx: usize| -> Option<bool> {
            let primary = match self.call_retargets.get(&item) {
                Some(r) => r.as_str(),
                None => self.interns.str(link_name)?,
            };
            if let Some(writes) = self
                .heap()
                .addr_free_ref_params()
                .lookup_offset0_only(primary, slot_idx)
            {
                return Some(writes);
            }
            if let Some(retarget) = self.call_retargets.get(&item) {
                if let Some(source) = self.abi_plan().and_then(|abi| abi.clones().get(retarget)) {
                    return self
                        .heap()
                        .addr_free_ref_params()
                        .lookup_offset0_only(source.as_str(), slot_idx);
                }
            }
            None
        };
        let mut matched = false;
        let mut any_writes = false;
        for (arg_idx, &arg) in args.iter().enumerate() {
            if arg != cur {
                continue;
            }
            matched = true;
            let pre_idx = match self.abi_plan().and_then(|abi| abi.call_signature(item)) {
                Some(sig) => sig.pre_abi_param_index(arg_idx)?,
                None => arg_idx,
            };
            let writes = lookup_off0(pre_idx)?;
            any_writes |= writes;
        }
        matched.then_some(any_writes)
    }
}

pub(super) fn is_thin_sized_pointee(table: &TypeTable, pt: TypeId) -> bool {
    let p = table.peeled(pt);
    !table.is_zst(p)
        && table.get(p).is_some_and(|d| d.layout.is_sized())
        && table.unsized_tail(p).is_none()
        && !matches!(
            value::kind(table, p),
            Some(
                TypeKind::Slice(_)
                    | TypeKind::Str
                    | TypeKind::Dynamic { .. }
                    | TypeKind::Foreign(_)
            )
        )
}

pub(super) fn zst_raw_pointee(table: &TypeTable, ty: TypeId) -> Option<TypeId> {
    let peeled = table.peeled(ty);
    if let Some(TypeKind::RawPointer { pointee, .. }) = value::kind(table, peeled) {
        let pt = table.peeled(*pointee);
        if table.is_zst(pt) {
            return Some(pt);
        }
    }
    None
}

pub(super) fn is_single_element_intrinsic(name: Option<&str>) -> bool {
    let Some(n) = name else {
        return false;
    };
    matches!(
        n,
        "read_via_copy"
            | "volatile_load"
            | "unaligned_volatile_load"
            | "write_via_move"
            | "volatile_store"
            | "unaligned_volatile_store"
            | "nontemporal_store"
    ) || n.starts_with("atomic_")
}

pub(super) fn is_single_non_zst_wrapper_aggregate(
    table: &TypeTable,
    func: &Func,
    ty: TypeId,
    variant: u32,
    active_field: Option<u32>,
    fields: &[ValueId],
) -> bool {
    variant == 0
        && active_field.is_none()
        && matches!(
            table.get(ty).map(|d| &d.kind),
            Some(
                TypeKind::Adt {
                    kind: AdtKind::Struct { .. },
                    ..
                } | TypeKind::Tuple(_)
                    | TypeKind::Closure { .. }
                    | TypeKind::CoroutineClosure { .. }
            )
        )
        && fields
            .iter()
            .filter(|&&f| func.ty(f).is_some_and(|t| !table.is_zst(t)))
            .count()
            == 1
}

/// Traces a ZST-erased pointer `erased_seed` (peeled ZST pointee `zst_pt`) forward within `func`
/// through value-preserving ops (`Copy`, `Move`, `Cast(Subtype)`, same-ZST pointer casts or
/// `transmute`s, single-non-ZST wrapper `Aggregate`s such as `NonNull<Z>`, transparent `Field`
/// projections, block edges, and `DropGlue::None`).
///
/// Returns `Some(sinks)` iff EVERY terminal use is either `DropGlue::None` or a non-transparent
/// multi-field `OpKind::Aggregate` slot `(peeled_adt_ty, variant, field_idx)` paired with the
/// optional concrete callee resolved by `resolve_callee`. Returns `None` on any escape,
/// comparison, arithmetic, call, cross-pointee cast, or unsupported op.
pub(super) fn collect_local_zst_adt_field_sinks(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    index: &PtrUseIndex,
    erased_seed: ValueId,
    zst_pt: TypeId,
    resolve_callee: &mut impl FnMut(AdtFieldKey, usize, &[ValueId]) -> Option<ItemId>,
) -> Option<BTreeSet<AdtFieldSink>> {
    let mut queue = vec![erased_seed];
    let mut seen = BTreeSet::new();
    let mut sinks = BTreeSet::new();
    while let Some(cur) = queue.pop() {
        if !seen.insert(cur) {
            continue;
        }
        for site in index.uses_of(func, cur) {
            match site {
                PtrUseSite::EdgeArg(param) => queue.push(param),
                PtrUseSite::Escape => return None,
                PtrUseSite::Op(op) => match &op.kind {
                    OpKind::Copy(src) | OpKind::Move(src) if *src == cur => {
                        queue.push(op.result?);
                    }
                    OpKind::Cast {
                        kind: CastKind::Subtype,
                        v,
                        ..
                    } if *v == cur => {
                        queue.push(op.result?);
                    }
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                        v,
                        to,
                        ..
                    } if *v == cur => {
                        if zst_raw_pointee(table, *to) != Some(zst_pt) {
                            return None;
                        }
                        queue.push(op.result?);
                    }
                    OpKind::Intrinsic { name, args, .. }
                        if matches!(
                            interns.str(*name),
                            Some("transmute" | "transmute_unchecked")
                        ) && args.as_slice() == [cur] =>
                    {
                        let r = op.result?;
                        if func.ty(r).and_then(|ty| zst_raw_pointee(table, ty)) != Some(zst_pt) {
                            return None;
                        }
                        queue.push(r);
                    }
                    OpKind::Aggregate {
                        ty,
                        variant,
                        active_field,
                        fields,
                    } if is_single_non_zst_wrapper_aggregate(
                        table,
                        func,
                        *ty,
                        *variant,
                        *active_field,
                        fields,
                    ) =>
                    {
                        let r = op.result?;
                        if func.ty(r).and_then(|t| zst_raw_pointee(table, t)) != Some(zst_pt) {
                            return None;
                        }
                        queue.push(r);
                    }
                    OpKind::Field { base, .. } if *base == cur => {
                        let base_ty = func.ty(*base)?;
                        table.transparent_field(base_ty)?;
                        let r = op.result?;
                        if func.ty(r).is_some_and(|t| !table.is_zst(t)) {
                            if func.ty(r).and_then(|t| zst_raw_pointee(table, t)) != Some(zst_pt) {
                                return None;
                            }
                            queue.push(r);
                        }
                    }
                    OpKind::Aggregate {
                        ty,
                        variant,
                        active_field: None,
                        fields,
                    } if table.transparent_field(*ty).is_none() => {
                        let adt_ty = table.peeled(*ty);
                        if !matches!(
                            value::kind(table, adt_ty),
                            Some(TypeKind::Adt {
                                kind: AdtKind::Struct { .. } | AdtKind::Enum { .. },
                                ..
                            })
                        ) {
                            return None;
                        }
                        let mut matched_any = false;
                        for (fidx, &f) in fields.iter().enumerate() {
                            if f == cur {
                                let key = (adt_ty, *variant, fidx as u32);
                                let paired = resolve_callee(key, fidx, fields);
                                sinks.insert((key, paired));
                                matched_any = true;
                            }
                        }
                        if !matched_any {
                            return None;
                        }
                    }
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    _ => return None,
                },
            }
        }
    }
    Some(sinks)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum RawViewDerefStep {
    TransparentOnly,
    CrossedRealField,
    Unsupported,
}

pub(super) fn classify_raw_view_after_deref(
    table: &TypeTable,
    start_pt: TypeId,
    rest: &[Proj],
) -> RawViewDerefStep {
    let mut cur_ty = start_pt;
    let mut cur_variant: Option<u32> = None;
    for pr in rest {
        match pr {
            Proj::Downcast { variant } => {
                cur_variant = Some(*variant);
            }
            Proj::Field { field, ty } => {
                if table
                    .field(
                        cur_ty,
                        cur_variant.map(mires_object::jir::types::VariantIdx),
                        mires_object::jir::types::FieldIdx(*field),
                    )
                    .is_some_and(|f| f.key == FieldKey::Transparent)
                {
                    cur_ty = *ty;
                    cur_variant = None;
                } else {
                    return RawViewDerefStep::CrossedRealField;
                }
            }
            _ => return RawViewDerefStep::Unsupported,
        }
    }
    RawViewDerefStep::TransparentOnly
}

/// Conservative allowlist of ops guaranteed not to throw or diverge in JavaScript, used to prove
/// that a same-block deref executes unconditionally after a `RawView`.
fn is_guaranteed_non_throwing_op(table: &TypeTable, op: &Op) -> bool {
    match &op.kind {
        OpKind::Const(_)
        | OpKind::Copy(_)
        | OpKind::Move(_)
        | OpKind::Aggregate { .. }
        | OpKind::Field { .. }
        | OpKind::Discriminant(_)
        | OpKind::CellLoad(_)
        | OpKind::CellAlloc(_)
        | OpKind::Drop {
            glue: DropGlue::None,
            ..
        } => true,
        OpKind::BorrowView { path, .. } | OpKind::RawView { path, .. } => {
            !path.iter().any(|p| matches!(p, Proj::Deref))
        }
        OpKind::Cast {
            kind:
                CastKind::Subtype | CastKind::IntToInt | CastKind::FloatToFloat | CastKind::IntToFloat,
            ..
        } => true,
        OpKind::Cast {
            kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
            from,
            to,
            ..
        } => matches!(
            (
                value::pointee_of(table, table.peeled(*from)),
                value::pointee_of(table, table.peeled(*to)),
            ),
            (Some(fp), Some(tp)) if table.peeled(fp) == table.peeled(tp)
        ),
        OpKind::Unary {
            op: UnaryOp::Not | UnaryOp::Neg,
            ..
        } => true,
        OpKind::Binary { op, .. } => matches!(
            op,
            BinaryOp::Add
                | BinaryOp::AddUnchecked
                | BinaryOp::Sub
                | BinaryOp::SubUnchecked
                | BinaryOp::Mul
                | BinaryOp::MulUnchecked
                | BinaryOp::BitXor
                | BinaryOp::BitAnd
                | BinaryOp::BitOr
                | BinaryOp::Shl
                | BinaryOp::ShlUnchecked
                | BinaryOp::Shr
                | BinaryOp::ShrUnchecked
                | BinaryOp::Eq
                | BinaryOp::Lt
                | BinaryOp::Le
                | BinaryOp::Ne
                | BinaryOp::Ge
                | BinaryOp::Gt
                | BinaryOp::Cmp
        ),
        _ => false,
    }
}

pub(super) fn is_alloc_impl_link_name(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("alloc$alloc$") else {
        return false;
    };
    let head = match rest.rsplit_once("$h") {
        Some((h, tail)) => {
            let hash = tail.split_once("$n").map_or(tail, |(hex, suffix)| {
                if !suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_digit()) {
                    hex
                } else {
                    ""
                }
            });
            if hash.len() == 16 && hash.bytes().all(|b| b.is_ascii_hexdigit()) {
                h
            } else {
                return false;
            }
        }
        None => rest,
    };
    let Some(mid) = head.strip_prefix("impl_") else {
        return false;
    };
    let Some(digits) = mid
        .strip_suffix("_alloc_impl_runtime")
        .or_else(|| mid.strip_suffix("_alloc_impl"))
    else {
        return false;
    };
    !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
}
