//! Lazily-built O(N) per-function SSA pointer-use index and scale/unscale cast-use analyses.

use std::collections::BTreeMap;

use mires_jir_ssa::repr::{Func, Op, OpKind, Proj, RBlockId, RCallee, Root, ValueId};
use rcgjs_object::index_vec::IndexVec;
use rcgjs_object::jir::interns::Interns;
use rcgjs_object::jir::semantic::{CallSemantic, CastKind, DropGlue, StandardOperation};
use rcgjs_object::jir::types::{AdtKind, PointerForm, TypeId, TypeKind, TypeTable};

use super::super::value;
use super::super::{JsCx, LowerEnv};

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
                && !env.byte_views.raw_byte_derefs()
                && env.byte_views.elide_scale_scalar()
        };
        let direct_ref_copy_set = direct_ref_copy_eligible.then(|| {
            &*self.state.direct_ref_copy_casts.get_or_insert_with(|| {
                crate::analysis::heap::direct_ref_copy_one_casts(env.func, env.table, env.interns)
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
}

/// Location of a single op within `Func::blocks` (`func.blocks[block].op(op_idx as usize)`).
#[derive(Clone, Copy, Debug)]
pub(super) struct OpLoc {
    block: RBlockId,
    op_idx: u32,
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

/// Lazily-built O(N) per-function SSA use and pointer-cast seed index cached on [`EmitState`].
///
/// Built once on the first pointer cast/slice analysis in a function, avoiding repeated O(N²)
/// full-function scans across `all_scale_casts_flow_only_to_dealloc`,
/// `all_unscale_casts_fresh_non_zeroed_whole_store`, `all_unscale_scalar_casts_are_intrinsic_access`,
/// `all_chunk_slices_stay_windowed`, and `all_array_refs_identity_free`.
pub(in super::super) struct PtrUseIndex {
    uses: IndexVec<ValueId, Vec<StoredUseSite>>,
    ptr_casts: BTreeMap<(TypeId, TypeId), Vec<OpLoc>>,
    pub(super) slice_ctors: BTreeMap<TypeId, Vec<ValueId>>,
    pub(super) raw_array_refs: BTreeMap<TypeId, Vec<ValueId>>,
    scale_casts_dealloc_only: BTreeMap<(TypeId, TypeId), bool>,
    unscale_fresh_whole_store: BTreeMap<(TypeId, TypeId), bool>,
    unscale_scalar_intrinsic: BTreeMap<(TypeId, TypeId), bool>,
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
        let mut ptr_casts: BTreeMap<(TypeId, TypeId), Vec<OpLoc>> = BTreeMap::new();
        let mut slice_ctors: BTreeMap<TypeId, Vec<ValueId>> = BTreeMap::new();
        let mut raw_array_refs: BTreeMap<TypeId, Vec<ValueId>> = BTreeMap::new();

        for (blk_idx, block) in func.blocks.iter_enumerated() {
            for (op_idx, op) in block.all_ops().enumerate() {
                let loc = OpLoc {
                    block: blk_idx,
                    op_idx: op_idx as u32,
                };
                op.kind.for_each_use(|used| {
                    uses[used].push(StoredUseSite::Op(loc));
                });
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
                    OpKind::Intrinsic { name, .. }
                        if interns.str(*name) == Some("aggregate_raw_ptr") =>
                    {
                        if let Some(p) = value::pointee_of(table, func.values[res].ty) {
                            slice_ctors.entry(table.peeled(p)).or_default().push(res);
                        }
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
                        if let Some(p) = value::pointee_of(table, func.values[res].ty) {
                            slice_ctors.entry(table.peeled(p)).or_default().push(res);
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(_),
                        path,
                        ..
                    } if matches!(path.first(), Some(Proj::Deref)) => {
                        let res_ty = table.peeled(func.values[res].ty);
                        if matches!(value::kind(table, res_ty), Some(TypeKind::Reference { .. })) {
                            if let Some(p) = value::pointee_of(table, res_ty) {
                                raw_array_refs.entry(table.peeled(p)).or_default().push(res);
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
            ptr_casts,
            slice_ctors,
            raw_array_refs,
            scale_casts_dealloc_only: BTreeMap::new(),
            unscale_fresh_whole_store: BTreeMap::new(),
            unscale_scalar_intrinsic: BTreeMap::new(),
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
                if self.items.get(item).is_some_and(|e| {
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
                .and_then(|d| d.js.pointer_form);
            let to_form = table.get(table.peeled(*to)).and_then(|d| d.js.pointer_form);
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
                                .and_then(|d| d.js.pointer_form);
                            let to_form =
                                table.get(table.peeled(*to)).and_then(|d| d.js.pointer_form);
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

    fn const_scalar_zero(&self, mut v: ValueId) -> bool {
        for _ in 0..6 {
            let Some(def) = self.def_of(v) else {
                return false;
            };
            match &def.kind {
                OpKind::Copy(src) | OpKind::Move(src) => v = *src,
                OpKind::Const(rcgjs_object::jir::semantic::ConstTree::Scalar {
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
