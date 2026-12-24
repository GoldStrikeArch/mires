//! Whole-program monotone-length `Vec<Elem, Global>` analysis over live JIR-R functions.
//!
//! Proves when every reachable `Vec<Elem, Global>` (keyed by the element ADT's [`DefinitionId`])
//! in the closed program can never shrink in length and can never be overwritten/replaced across
//! calls. Consumed by `opt/range` to preserve dominating `idx < vec.len` lower-bound facts across
//! intervening calls (while never equating pre- and post-call lengths).

use std::collections::{BTreeSet, HashSet};

use mires_jir_ssa::repr::{Func, Op, OpKind, Proj, RCallee, Root, ValueId};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{CallSemantic, CastKind, DefinitionId, StandardOperation};
use mires_object::jir::types::{AdtKind, FieldIdx, TypeId, TypeKind, TypeTable};

use crate::analysis::heap::is_direct_global_vec_ty;
use crate::analysis::type_escape::TrackedSet;
use crate::lower::js::value;

use super::preconditions::is_monotone_arena_vec_op;
use super::{
    for_each_type_child, vec_elem_def, vec_ref_elem_def, LiveProgram, ProgramBoundsFacts,
    ReachIndexCache, TableReachIndex,
};

/// `StandardOperation` calls that either construct a fresh `Vec`, read a `Vec`, drop an owned
/// `Vec` whose ownership is ending, or monotonically preserve/grow a `Vec`'s length (`len_after
/// >= len_before`).
fn is_monotone_len_vec_op(op: StandardOperation) -> bool {
    use StandardOperation as SO;
    is_monotone_arena_vec_op(op)
        || matches!(
            op,
            SO::VecFromElem
                | SO::NativeVecFromElemZeroed
                | SO::NativeVecFromArray
                | SO::VecClone
                | SO::SliceToVec
                | SO::VecInsert
                | SO::VecExtendFromSlice
                | SO::NativeVecGrowOne
        )
}

/// Returns `true` if `ty` transitively reaches a `TypeKind::FnPtr`.
fn ty_reaches_fn_ptr(types: &TypeTable, root: TypeId) -> bool {
    let mut visited = HashSet::new();
    let mut stack = vec![root];
    while let Some(cur) = stack.pop() {
        if !visited.insert(cur) {
            continue;
        }
        let Some(desc) = types.get(cur) else {
            return true;
        };
        if matches!(desc.kind, TypeKind::FnPtr { .. }) {
            return true;
        }
        for_each_type_child(&desc.kind, |child, _| {
            if !visited.contains(&child) {
                stack.push(child);
            }
        });
    }
    false
}

/// Returns `true` if `ty` transitively reaches a `TypeKind::Dynamic`.
fn ty_reaches_dyn(types: &TypeTable, root: TypeId) -> bool {
    let mut visited = HashSet::new();
    let mut stack = vec![root];
    while let Some(cur) = stack.pop() {
        if !visited.insert(cur) {
            continue;
        }
        let Some(desc) = types.get(cur) else {
            return true;
        };
        if matches!(desc.kind, TypeKind::Dynamic { .. }) {
            return true;
        }
        for_each_type_child(&desc.kind, |child, _| {
            if !visited.contains(&child) {
                stack.push(child);
            }
        });
    }
    false
}

/// Whether `from` and `to` both peel through transparent wrappers to a pointer/reference targeting
/// the **exact same** `TypeKind::Dynamic` pointee `TypeId` (e.g. `NonNull<dyn Trait>` -> `*const
/// dyn Trait`). Such a wrapper/mutability transmute preserves the fat-pointer vtable identically
/// and cannot forge an external trait-object target.
fn same_dyn_pointee_pointer(types: &TypeTable, from: TypeId, to: TypeId) -> bool {
    fn direct_dyn_pointee(types: &TypeTable, ty: TypeId) -> Option<TypeId> {
        let pt = value::pointee_of(types, ty)?;
        let pt_peeled = types.peeled(pt);
        matches!(
            types.get(pt_peeled).map(|d| &d.kind),
            Some(TypeKind::Dynamic { .. })
        )
        .then_some(pt_peeled)
    }
    matches!(
        (direct_dyn_pointee(types, from), direct_dyn_pointee(types, to)),
        (Some(pf), Some(pt)) if pf == pt
    )
}

/// Scans `program` to populate [`ProgramBoundsFacts::monotone_len_vecs`].
///
/// Completely fail-closed: returns without inserting any facts if `program.poisoned_defs.is_all()`.
pub(super) fn analyze_monotone_len_vecs(program: &LiveProgram<'_>, facts: &mut ProgramBoundsFacts) {
    let TrackedSet::Exact(mut disqualified) = program.poisoned_defs.clone() else {
        return;
    };

    // 1. Discover every ADT `DefinitionId` appearing as `Vec<Elem, Global>` in live user items.
    let mut candidate_set: BTreeSet<DefinitionId> = BTreeSet::new();
    for &(_, _, func, interns) in &program.live_items {
        if !program.is_user_item(func.item) {
            continue;
        }
        let types = &interns.types;
        for ty in func
            .values
            .iter()
            .map(|v| v.ty)
            .chain(func.cells.iter().map(|c| c.ty))
        {
            if let Some(def) = vec_elem_def(types, ty).or_else(|| vec_ref_elem_def(types, ty)) {
                if !disqualified.contains(&def) {
                    candidate_set.insert(def);
                }
            }
        }
    }
    if candidate_set.is_empty() {
        return;
    }

    let candidate_defs: Vec<DefinitionId> = candidate_set.iter().copied().collect();
    let mut reach_cache = ReachIndexCache::new(&candidate_defs);

    // 2. Check closed-world boundary properties: whether any external/host/transmuted `FnPtr`
    //    or `dyn Trait` indirect target could enter the program, and whether any host/foreign call
    //    exists.
    let mut has_external_fn_ptr = false;
    let mut has_external_dyn = false;
    let mut any_host_or_foreign = false;
    for &(_, _, func, interns) in &program.live_items {
        if !program.is_user_item(func.item) {
            continue;
        }
        let types = &interns.types;
        if program.root_or_exported.contains(&func.item) {
            for &arg_ty in &func.sig.arguments {
                if ty_reaches_fn_ptr(types, arg_ty) {
                    has_external_fn_ptr = true;
                }
                if ty_reaches_dyn(types, arg_ty) {
                    has_external_dyn = true;
                }
            }
        }
        for block in &func.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::Host { args, .. } => {
                        any_host_or_foreign = true;
                        for ty in op
                            .result
                            .iter()
                            .chain(args.iter())
                            .map(|&v| func.values[v].ty)
                        {
                            if ty_reaches_fn_ptr(types, ty) {
                                has_external_fn_ptr = true;
                            }
                            if ty_reaches_dyn(types, ty) {
                                has_external_dyn = true;
                            }
                        }
                    }
                    OpKind::Call {
                        callee,
                        args,
                        semantic,
                        ..
                    } => {
                        let is_external =
                            matches!(callee, RCallee::Foreign { .. } | RCallee::Runtime { .. })
                                || matches!(semantic, CallSemantic::Host(_));
                        if is_external {
                            any_host_or_foreign = true;
                            for ty in op
                                .result
                                .iter()
                                .chain(args.iter())
                                .map(|&v| func.values[v].ty)
                            {
                                if ty_reaches_fn_ptr(types, ty) {
                                    has_external_fn_ptr = true;
                                }
                                if ty_reaches_dyn(types, ty) {
                                    has_external_dyn = true;
                                }
                            }
                        }
                    }
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        from,
                        to,
                        ..
                    } => {
                        if types.peeled(*from) != types.peeled(*to) && ty_reaches_fn_ptr(types, *to)
                        {
                            has_external_fn_ptr = true;
                        }
                        if !same_dyn_pointee_pointer(types, *from, *to)
                            && ty_reaches_dyn(types, *to)
                        {
                            has_external_dyn = true;
                        }
                    }
                    OpKind::Cast {
                        kind: CastKind::PointerWithExposedProvenance,
                        to,
                        ..
                    } => {
                        if ty_reaches_fn_ptr(types, *to) {
                            has_external_fn_ptr = true;
                        }
                        if ty_reaches_dyn(types, *to) {
                            has_external_dyn = true;
                        }
                    }
                    OpKind::Intrinsic { name, .. }
                        if matches!(
                            interns.str(*name),
                            Some("transmute" | "transmute_unchecked")
                        ) =>
                    {
                        if let Some(r) = op.result {
                            let rty = func.values[r].ty;
                            if ty_reaches_fn_ptr(types, rty) {
                                has_external_fn_ptr = true;
                            }
                            if ty_reaches_dyn(types, rty) {
                                has_external_dyn = true;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    // 3. Enforce monotone-length preconditions across every live user function.
    for &(_, _, func, interns) in &program.live_items {
        if !program.is_user_item(func.item) {
            continue;
        }
        let types = &interns.types;
        let reach_idx = reach_cache.get(types);
        let mut active_mask = reach_idx.func_mentioned_mask(func, candidate_defs.len());
        let mut active_count = 0usize;
        for (ci, &def) in candidate_defs.iter().enumerate() {
            if active_mask[ci] && !disqualified.contains(&def) {
                active_count += 1;
            } else {
                active_mask[ci] = false;
            }
        }
        if active_count == 0 {
            continue;
        }

        let mut checker = MonotoneVecChecker {
            func,
            types,
            interns,
            program,
            candidate_defs: &candidate_defs,
            reach_idx,
            active_mask,
            has_external_fn_ptr,
            has_external_dyn,
            any_host_or_foreign,
            disqualified: &mut disqualified,
        };
        checker.run();
    }

    for def in candidate_set {
        if !disqualified.contains(&def) {
            facts.monotone_len_vecs.insert(def);
        }
    }
}

struct MonotoneVecChecker<'a> {
    func: &'a Func,
    types: &'a TypeTable,
    interns: &'a Interns,
    program: &'a LiveProgram<'a>,
    candidate_defs: &'a [DefinitionId],
    reach_idx: &'a TableReachIndex,
    active_mask: Vec<bool>,
    has_external_fn_ptr: bool,
    has_external_dyn: bool,
    any_host_or_foreign: bool,
    disqualified: &'a mut BTreeSet<DefinitionId>,
}

impl MonotoneVecChecker<'_> {
    fn run(&mut self) {
        // If an exported/root function exchanges a value/ref reaching `Vec<Elem>` AND any host or
        // foreign call exists, JS could mutate the exposed object during a foreign callback.
        if self.any_host_or_foreign && self.program.root_or_exported.contains(&self.func.item) {
            for &ty in self
                .func
                .sig
                .arguments
                .iter()
                .chain(std::iter::once(&self.func.sig.result))
            {
                let inner = value::pointee_of(self.types, ty).unwrap_or(ty);
                self.disqualify_vec_by_value(inner);
                if let Some(def) =
                    vec_elem_def(self.types, ty).or_else(|| vec_ref_elem_def(self.types, ty))
                {
                    self.disqualified.insert(def);
                }
            }
        }

        // Disqualify any `Vec<Elem>` embedded by value inside a union or opaque ADT.
        for ty in self
            .func
            .values
            .iter()
            .map(|v| v.ty)
            .chain(self.func.cells.iter().map(|c| c.ty))
        {
            if matches!(
                self.types.get(self.types.peeled(ty)).map(|d| &d.kind),
                Some(
                    TypeKind::Adt {
                        kind: AdtKind::Union { .. } | AdtKind::Opaque,
                        ..
                    } | TypeKind::Opaque
                )
            ) {
                self.disqualify_vec_by_value(ty);
            }
        }

        for block in &self.func.blocks {
            for op in block.all_ops() {
                self.check_op(op);
            }
        }
    }

    fn disqualify_all_active(&mut self) {
        for (ci, &is_active) in self.active_mask.iter().enumerate() {
            if is_active {
                self.disqualified.insert(self.candidate_defs[ci]);
            }
        }
    }

    fn disqualify_reaching(&mut self, ty: TypeId) {
        for &ci in self.reach_idx.defs_reached_by(ty) {
            if self.active_mask[ci as usize] {
                self.disqualified.insert(self.candidate_defs[ci as usize]);
            }
        }
    }

    fn disqualify_vec_by_value(&mut self, ty: TypeId) {
        for &ci in self.reach_idx.vec_defs_by_value(ty) {
            if self.active_mask[ci as usize] {
                self.disqualified.insert(self.candidate_defs[ci as usize]);
            }
        }
    }

    fn disqualify_reaching_values(&mut self, values: &[ValueId], result: Option<ValueId>) {
        for &v in values {
            self.disqualify_reaching(self.func.values[v].ty);
        }
        if let Some(r) = result {
            self.disqualify_reaching(self.func.values[r].ty);
        }
    }

    fn check_op(&mut self, op: &Op) {
        match &op.kind {
            OpKind::Call {
                callee,
                args,
                semantic,
                ..
            } => self.check_call(op, callee, args, semantic),
            OpKind::Host { args, .. } => {
                self.disqualify_reaching_values(args, op.result);
            }
            OpKind::Intrinsic {
                name,
                types: ity,
                args,
                ..
            } => {
                let benign = self.interns.str(*name).is_some_and(|n| {
                    matches!(
                        n,
                        "size_of"
                            | "min_align_of"
                            | "align_of"
                            | "needs_drop"
                            | "type_id"
                            | "type_name"
                            | "size_of_val"
                            | "align_of_val"
                            | "assume"
                            | "likely"
                            | "unlikely"
                            | "black_box"
                            | "rotate_left"
                            | "rotate_right"
                            | "wrapping_add"
                            | "wrapping_sub"
                            | "wrapping_mul"
                            | "saturating_add"
                            | "saturating_sub"
                            | "unchecked_add"
                            | "unchecked_sub"
                            | "unchecked_mul"
                            | "unchecked_div"
                            | "exact_div"
                            | "unchecked_rem"
                            | "unchecked_shl"
                            | "unchecked_shr"
                            | "disjoint_bitor"
                            | "add_with_overflow"
                            | "sub_with_overflow"
                            | "mul_with_overflow"
                            | "ctlz"
                            | "cttz"
                            | "ctpop"
                            | "bswap"
                            | "bitreverse"
                    )
                });
                if !benign {
                    self.disqualify_reaching_values(args, op.result);
                    for &t in ity {
                        self.disqualify_reaching(t);
                    }
                }
            }
            OpKind::Cast { kind, from, to, .. } => match kind {
                CastKind::Subtype
                | CastKind::IntToInt
                | CastKind::FloatToInt
                | CastKind::FloatToFloat
                | CastKind::IntToFloat
                | CastKind::FnPtrToPtr => {}
                CastKind::PointerCoercion | CastKind::DynUpcast { .. } => {
                    if value::is_raw(self.types, *from) || value::is_raw(self.types, *to) {
                        for &ty in &[*from, *to] {
                            match value::pointee_of(self.types, ty) {
                                Some(pt) => self.disqualify_vec_by_value(pt),
                                None => self.disqualify_reaching(ty),
                            }
                        }
                    }
                }
                CastKind::Transmute
                | CastKind::PtrToPtr
                | CastKind::PointerExposeProvenance
                | CastKind::PointerWithExposedProvenance => {
                    self.disqualify_reaching(*from);
                    self.disqualify_reaching(*to);
                }
            },
            OpKind::RawView { root, path, .. } => {
                if let Some(res) = op.result {
                    match value::pointee_of(self.types, self.func.values[res].ty) {
                        Some(pt) => self.disqualify_vec_by_value(pt),
                        None => self.disqualify_all_active(),
                    }
                }
                self.check_path_for_vec_internal_access(*root, path, true);
            }
            OpKind::BorrowView {
                root,
                path,
                mutable: true,
            } => {
                self.check_path_for_vec_internal_access(*root, path, false);
            }
            OpKind::SetField { base, field, .. } => {
                let base_ty = self.func.values[*base].ty;
                if let Some(def) = vec_elem_def(self.types, base_ty) {
                    self.disqualified.insert(def);
                }
                if let Some(fd) = self.types.field(base_ty, None, FieldIdx(*field)) {
                    self.disqualify_vec_by_value(fd.ty);
                } else {
                    self.disqualify_vec_by_value(base_ty);
                }
            }
            OpKind::StoreThrough { ptr, v } => {
                let ptr_ty = self.func.values[*ptr].ty;
                let val_ty = self.func.values[*v].ty;
                if self.types.get(ptr_ty).is_none() || self.types.get(val_ty).is_none() {
                    self.disqualify_all_active();
                    return;
                }
                if let Some(pt) = value::pointee_of(self.types, ptr_ty) {
                    self.disqualify_vec_by_value(pt);
                } else {
                    self.disqualify_vec_by_value(ptr_ty);
                }
                self.disqualify_vec_by_value(val_ty);
            }
            _ => {}
        }
    }

    fn check_path_for_vec_internal_access(
        &mut self,
        root: Root,
        path: &[Proj],
        disqualify_final_vec_by_value: bool,
    ) {
        let Some(mut cur) = self.func.root_ty(root) else {
            self.disqualify_all_active();
            return;
        };
        for proj in path {
            match proj {
                Proj::Deref => {
                    let Some(pt) = value::pointee_of(self.types, cur) else {
                        self.disqualify_all_active();
                        return;
                    };
                    cur = pt;
                }
                Proj::Field { ty, .. } => {
                    if is_direct_global_vec_ty(self.types, cur) {
                        if let Some(def) = vec_elem_def(self.types, cur) {
                            self.disqualified.insert(def);
                        }
                    }
                    cur = *ty;
                }
                Proj::Index(_) | Proj::ConstantIndex { .. } => {
                    let Some(next) = (match self.types.get(self.types.peeled(cur)).map(|d| &d.kind)
                    {
                        Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => {
                            Some(*element)
                        }
                        _ => None,
                    }) else {
                        self.disqualify_all_active();
                        return;
                    };
                    cur = next;
                }
                Proj::Subslice { .. } | Proj::Downcast { .. } => {}
            }
        }
        if disqualify_final_vec_by_value {
            self.disqualify_vec_by_value(cur);
        }
    }

    fn check_call(&mut self, op: &Op, callee: &RCallee, args: &[ValueId], semantic: &CallSemantic) {
        match semantic {
            CallSemantic::Standard(std_op) => {
                if is_monotone_len_vec_op(*std_op) {
                    return;
                }
                if matches!(
                    std_op,
                    StandardOperation::SliceSwap
                        | StandardOperation::SliceReverse
                        | StandardOperation::SliceSort
                        | StandardOperation::SliceSortCmp
                ) {
                    // Permuting `&mut [T]` cannot change `Vec<T>.len`, but overwrites elements
                    // `T` in place (which would swap/replace any `Vec<Inner>` contained by value
                    // inside `T`).
                    for &a in args {
                        let ty = self.func.values[a].ty;
                        let pt = value::pointee_of(self.types, ty).unwrap_or(ty);
                        let elem = match self.types.get(self.types.peeled(pt)).map(|d| &d.kind) {
                            Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) => *e,
                            _ => pt,
                        };
                        self.disqualify_vec_by_value(elem);
                    }
                    return;
                }
                // Non-monotone or unrecognized `StandardOperation` (e.g. `VecPop`, `VecClear`,
                // `VecTruncate`, `VecRemove`, `VecSwapRemove`, `VecSplitOff`, `VecResize`,
                // `VecReplace`, `VecMemSwap`, `NativeVecAsMutPtr`, `NativeVecIntoBoxedSlice`,
                // `NativeVecFromRawParts`, etc.): disqualify any `Vec<Elem>` directly targeted or
                // contained by value inside any arg/result.
                for &v in args.iter().chain(op.result.iter()) {
                    let ty = self.func.values[v].ty;
                    if let Some(def) =
                        vec_elem_def(self.types, ty).or_else(|| vec_ref_elem_def(self.types, ty))
                    {
                        self.disqualified.insert(def);
                    }
                    let inner = value::pointee_of(self.types, ty).unwrap_or(ty);
                    self.disqualify_vec_by_value(inner);
                }
            }
            CallSemantic::Ordinary => match callee {
                RCallee::Nop => {}
                RCallee::Direct { item, .. } if self.program.by_item_id.contains_key(item) => {}
                RCallee::Virtual { .. } if !self.has_external_dyn => {}
                RCallee::Indirect { .. } if !self.has_external_fn_ptr => {}
                RCallee::Direct { .. }
                | RCallee::Virtual { .. }
                | RCallee::Indirect { .. }
                | RCallee::Foreign { .. }
                | RCallee::Runtime { .. } => {
                    self.disqualify_reaching_values(args, op.result);
                }
            },
            CallSemantic::Host(_) | CallSemantic::RawParts | CallSemantic::GlobalAllocator => {
                self.disqualify_reaching_values(args, op.result);
            }
        }
    }
}
