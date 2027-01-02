//! Pointer-escape, unscale, and scalar-view dataflow traversals over [`ByteViewFuncCx`].

use std::collections::BTreeSet;

use mires_jir_ssa::repr::{OpKind, Proj, RCallee, Root, ValueId};
use mires_object::jir::interns::{Interns, StrId};
use mires_object::jir::semantic::{BinaryOp, CastKind};
use mires_object::jir::types::{AdtKind, IntWidth, TypeId, TypeKind, TypeTable};

use crate::lower::js::value;

use super::classify::{is_byte_ptr, wide_vec_or_rawvec_elem_size, ByteViewFuncCx, DirectAllocKind};
use super::effects::{
    is_alloc_wrapper_ty, is_pure_metadata_ret, is_returnable_container, is_safe_std_drop,
    is_safe_std_drop_path, is_sealed_wide_vec_container, is_wrapper_aggregate,
    matches_exact_unscale_target, record_wide_typed_alloc_target,
    same_byte_ptr_or_slice_to_byte_ptr, CallEffect,
};
use super::origins::UseSite;
use super::ScalarOrigin;

impl<'a> ByteViewFuncCx<'a> {
    /// Checks whether a non-stdlib direct allocator call (`alloc`, `alloc_zeroed`, `realloc`,
    /// `Global::allocate`/`grow`) can expose a pre-retype byte pointer, alias bytes with wide
    /// elements, or retype into multiple/unknown element types.
    ///
    /// Returns `None` ONLY when the returned byte pointer never escapes, is never dereferenced,
    /// written, offset, or sliced as bytes, and every non-null-check/non-dealloc use immediately
    /// casts it to ONE concrete wide typed pointer (`size_of::<T>() > 1`, sized, non-ZST), and for
    /// `Realloc`, the reallocated input pointer traces locally to a `*mut T -> *mut u8` cast for
    /// that exact same `T`.
    pub(super) fn direct_alloc_escapes(
        &self,
        start: ValueId,
        kind: DirectAllocKind,
        alloc_args: &[ValueId],
    ) -> Option<&'static str> {
        let mut visited = BTreeSet::new();
        let mut queue = vec![start];
        let mut target_ty: Option<TypeId> = None;

        while let Some(v) = queue.pop() {
            if !visited.insert(v) {
                continue;
            }
            for site in &self.uses[v] {
                match site {
                    UseSite::EdgeArg(param) => queue.push(*param),
                    UseSite::Return => return Some("return"),
                    UseSite::OtherTerm | UseSite::SwitchZero => return Some("term"),
                    UseSite::Op(op) => match &op.kind {
                        OpKind::Move(_) | OpKind::Copy(_) => {
                            if let Some(res) = op.result {
                                queue.push(res);
                            }
                        }
                        OpKind::CellStore { cell, .. } => {
                            if self.cell_has_view[*cell] {
                                return Some("cell_view");
                            }
                            queue.extend(self.cell_reads[*cell].iter().copied());
                        }
                        OpKind::Discriminant(_) => {}
                        OpKind::Field { base, .. }
                            if *base == v
                                && is_alloc_wrapper_ty(
                                    self.table,
                                    self.interns,
                                    self.func.values[*base].ty,
                                    self.std_crate_ids,
                                ) =>
                        {
                            if let Some(res) = op.result {
                                let res_ty = self.func.values[res].ty;
                                if !is_pure_metadata_ret(self.table, res_ty) {
                                    queue.push(res);
                                }
                            }
                        }
                        OpKind::Aggregate { ty, .. }
                            if is_alloc_wrapper_ty(
                                self.table,
                                self.interns,
                                *ty,
                                self.std_crate_ids,
                            ) =>
                        {
                            if let Some(res) = op.result {
                                queue.push(res);
                            }
                        }
                        OpKind::Binary {
                            op: BinaryOp::Eq | BinaryOp::Ne,
                            l,
                            r,
                            ..
                        } if (*l == v && self.is_null_or_zero_const(*r))
                            || (*r == v && self.is_null_or_zero_const(*l)) => {}
                        OpKind::Cast { .. } | OpKind::Intrinsic { .. }
                            if self.is_ptr_to_usize_zero_check(op, v) => {}
                        OpKind::Cast { from, to, .. }
                            if same_byte_ptr_or_slice_to_byte_ptr(self.table, *from, *to) =>
                        {
                            if let Some(res) = op.result {
                                queue.push(res);
                            }
                        }
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            from,
                            to,
                            ..
                        } if is_same_byte_ptr_alloc_wrapper_transmute(
                            self.table,
                            self.interns,
                            *from,
                            *to,
                            self.std_crate_ids,
                        ) =>
                        {
                            if let Some(res) = op.result {
                                queue.push(res);
                            }
                        }
                        OpKind::Cast { kind, from, to, .. }
                            if is_ptr_or_thin_raw_transmute(self.table, *kind, *from, *to)
                                && value::pointee_of(self.table, self.table.peeled(*to))
                                    .is_some_and(|tp| self.table.is_zst(tp))
                                && op
                                    .result
                                    .is_some_and(|r| self.only_used_for_ptr_null_check(r)) => {}
                        OpKind::Cast { kind, from, to, .. }
                            if is_ptr_or_thin_raw_transmute(self.table, *kind, *from, *to) =>
                        {
                            if let Err(why) =
                                record_wide_typed_alloc_target(&mut target_ty, self.table, *to)
                            {
                                return Some(why);
                            }
                        }
                        OpKind::Call { callee, .. } => {
                            match self.classify_direct_alloc_helper_call(
                                callee,
                                self.func.values[v].ty,
                                op.result,
                                &mut target_ty,
                            ) {
                                Ok(CallEffect::Sink) => {}
                                Ok(CallEffect::PropagateToResult) => {
                                    if let Some(res) = op.result {
                                        queue.push(res);
                                    }
                                }
                                Ok(CallEffect::Escape) => return Some("call"),
                                Err(why) => return Some(why),
                            }
                        }
                        OpKind::Drop { glue, .. } => {
                            let dropped_ty = self.func.values[v].ty;
                            if !is_safe_std_drop(
                                glue,
                                dropped_ty,
                                self.table,
                                self.interns,
                                self.items,
                                self.std_crate_ids,
                            ) {
                                return Some("drop");
                            }
                        }
                        OpKind::Deref(_) => return Some("deref"),
                        OpKind::StoreThrough { .. } => return Some("store_through"),
                        OpKind::Binary { .. } => return Some("binary"),
                        OpKind::Aggregate { .. } => return Some("aggregate"),
                        OpKind::Cast { .. } => return Some("cast"),
                        OpKind::Intrinsic { .. } => return Some("intrinsic"),
                        OpKind::SliceView { .. } => return Some("slice_view"),
                        OpKind::BorrowView { .. } | OpKind::RawView { .. } => return Some("view"),
                        OpKind::Const(_)
                        | OpKind::Repeat { .. }
                        | OpKind::Field { .. }
                        | OpKind::SetField { .. }
                        | OpKind::SetDiscriminant { .. }
                        | OpKind::CellAlloc(_)
                        | OpKind::CellLoad(_)
                        | OpKind::Unary { .. }
                        | OpKind::Host { .. }
                        | OpKind::Assert { .. }
                        | OpKind::SpillRead(_)
                        | OpKind::SpillWrite { .. }
                        | OpKind::NativeMap(_)
                        | OpKind::NativeRc(_)
                        | OpKind::NativeVec(_)
                        | OpKind::SoaVec(_)
                        | OpKind::VtableEq { .. } => return Some("other_op"),
                    },
                }
            }
        }

        if kind == DirectAllocKind::Realloc {
            let Some(tp) = target_ty else {
                return Some("realloc_no_typed_cast");
            };
            if !self.realloc_old_ptr_matches_type(alloc_args, tp) {
                return Some("realloc_old_ptr_mismatch");
            }
        }
        None
    }

    pub(super) fn classify_direct_alloc_helper_call(
        &self,
        callee: &RCallee,
        src_ty: TypeId,
        result: Option<ValueId>,
        target_ty: &mut Option<TypeId>,
    ) -> Result<CallEffect, &'static str> {
        match callee {
            RCallee::Nop => Ok(CallEffect::Sink),
            RCallee::Runtime { member, .. } => match self.interns.str(*member).unwrap_or("") {
                "dealloc" | "ptr_is_null" => Ok(CallEffect::Sink),
                _ => Ok(CallEffect::Escape),
            },
            RCallee::Foreign { symbol, .. } => {
                let sym = self.interns.str(*symbol).unwrap_or("");
                if sym.contains("__rust_dealloc") {
                    Ok(CallEffect::Sink)
                } else {
                    Ok(CallEffect::Escape)
                }
            }
            RCallee::Direct { item, link_name } => {
                let name = self.interns.str(*link_name).unwrap_or("");
                if name.contains("__rust_dealloc") {
                    return Ok(CallEffect::Sink);
                }
                let Some(target) = self.items.get(name) else {
                    return Ok(CallEffect::Escape);
                };
                let dp = target.debug_path.as_str();
                let target_is_std = target.crate_name == "core"
                    || target.crate_name == "alloc"
                    || self.std_crate_ids.contains(&item.definition.crate_id)
                    || target
                        .jir
                        .body_item_id()
                        .or_else(|| target.jir.summary().and_then(|s| s.key.item))
                        .is_some_and(|id| self.std_crate_ids.contains(&id.definition.crate_id));
                if dp.starts_with("alloc::alloc::Global::deallocate")
                    || dp.starts_with("alloc::Global::deallocate")
                    || dp
                        .starts_with("<alloc::alloc::Global as core::alloc::Allocator>::deallocate")
                    || dp.starts_with("<alloc::Global as core::alloc::Allocator>::deallocate")
                    || dp.starts_with("alloc::alloc::dealloc")
                    || dp.starts_with("core::ptr::const_ptr::<impl *const T>::is_null")
                    || dp.starts_with("core::ptr::mut_ptr::<impl *mut T>::is_null")
                    || is_safe_std_drop_path(dp)
                    || (target_is_std
                        && (dp.starts_with("std::alloc::Global::deallocate")
                            || dp.starts_with("<std::alloc::Global as ")
                                && dp.ends_with("::deallocate")
                            || dp.starts_with("std::alloc::dealloc")
                            || dp.starts_with("std::ptr::const_ptr::<impl *const T>::is_null")
                            || dp.starts_with("std::ptr::mut_ptr::<impl *mut T>::is_null")
                            || dp.ends_with("::deallocate")
                            || dp.ends_with("::deallocate_managed")
                            || dp.ends_with("::dealloc_elems")
                            || dp.contains("mires_typed_dealloc")))
                {
                    return Ok(CallEffect::Sink);
                }
                if !target_is_std {
                    return Ok(CallEffect::Escape);
                }
                let is_non_null = dp.starts_with("core::ptr::non_null::NonNull")
                    || dp.starts_with("std::ptr::non_null::NonNull")
                    || dp.starts_with("ptr::non_null::NonNull");
                let is_unique = dp.starts_with("core::ptr::unique::Unique")
                    || dp.starts_with("std::ptr::unique::Unique")
                    || dp.starts_with("ptr::unique::Unique");
                let is_raw_ptr_cast = dp.starts_with("core::ptr::mut_ptr::<impl *mut T>::cast")
                    || dp.starts_with("core::ptr::const_ptr::<impl *const T>::cast")
                    || dp.starts_with("std::ptr::mut_ptr::<impl *mut T>::cast")
                    || dp.starts_with("std::ptr::const_ptr::<impl *const T>::cast");
                if is_non_null
                    && (dp.ends_with("::new_unchecked")
                        || dp.ends_with("::new")
                        || dp.ends_with("::as_ptr")
                        || dp.ends_with("::as_mut_ptr")
                        || dp.ends_with("::as_non_null_ptr"))
                {
                    return Ok(CallEffect::PropagateToResult);
                }
                if is_non_null && dp.ends_with("::len") {
                    if result
                        .is_none_or(|r| is_pure_metadata_ret(self.table, self.func.values[r].ty))
                    {
                        return Ok(CallEffect::Sink);
                    }
                    return Ok(CallEffect::Escape);
                }
                if is_unique
                    && (dp.ends_with("::new_unchecked")
                        || dp.ends_with("::new")
                        || dp.ends_with("::as_ptr")
                        || dp.ends_with("::as_non_null_ptr"))
                {
                    return Ok(CallEffect::PropagateToResult);
                }
                if is_raw_ptr_cast
                    || ((is_non_null || is_unique)
                        && (dp.ends_with("::cast") || dp.contains("::cast::<")))
                {
                    let Some(res) = result else {
                        return Ok(CallEffect::Sink);
                    };
                    let res_ty = self.table.peeled(self.func.values[res].ty);
                    if same_byte_ptr_or_slice_to_byte_ptr(
                        self.table,
                        self.table.peeled(src_ty),
                        res_ty,
                    ) {
                        return Ok(CallEffect::PropagateToResult);
                    }
                    record_wide_typed_alloc_target(target_ty, self.table, res_ty)?;
                    return Ok(CallEffect::Sink);
                }
                Ok(CallEffect::Escape)
            }
            RCallee::Indirect { .. } | RCallee::Virtual { .. } => Ok(CallEffect::Escape),
        }
    }

    pub(super) fn realloc_old_ptr_matches_type(
        &self,
        alloc_args: &[ValueId],
        target_tp: TypeId,
    ) -> bool {
        let Some(&old_ptr) = alloc_args.iter().find(|&&arg| {
            let peeled = self.table.peeled(self.func.values[arg].ty);
            value::pointee_of(self.table, peeled).is_some_and(|p| !self.table.is_zst(p))
        }) else {
            return false;
        };
        let mut cur = old_ptr;
        let mut seen = BTreeSet::new();
        while seen.insert(cur) {
            let Some(op) = self.def_map[cur] else {
                return false;
            };
            match &op.kind {
                OpKind::Copy(v) | OpKind::Move(v) => cur = *v,
                OpKind::Field { base, .. }
                    if is_alloc_wrapper_ty(
                        self.table,
                        self.interns,
                        self.func.values[*base].ty,
                        self.std_crate_ids,
                    ) =>
                {
                    cur = *base;
                }
                OpKind::Aggregate { ty, fields, .. }
                    if is_alloc_wrapper_ty(self.table, self.interns, *ty, self.std_crate_ids) =>
                {
                    let mut ptr_fields = fields.iter().copied().filter(|&f| {
                        let ft = self.table.peeled(self.func.values[f].ty);
                        value::pointee_of(self.table, ft).is_some_and(|p| !self.table.is_zst(p))
                    });
                    let Some(first) = ptr_fields.next() else {
                        return false;
                    };
                    if ptr_fields.next().is_some() {
                        return false;
                    }
                    cur = first;
                }
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v,
                    from,
                    to,
                } if is_same_byte_ptr_alloc_wrapper_transmute(
                    self.table,
                    self.interns,
                    *from,
                    *to,
                    self.std_crate_ids,
                ) =>
                {
                    cur = *v;
                }
                OpKind::Cast { kind, v, from, to }
                    if is_ptr_or_thin_raw_transmute(self.table, *kind, *from, *to) =>
                {
                    if same_byte_ptr_or_slice_to_byte_ptr(self.table, *from, *to) {
                        cur = *v;
                        continue;
                    }
                    return value::pointee_of(self.table, self.table.peeled(*from))
                        .is_some_and(|fp| self.table.peeled(fp) == target_tp);
                }
                OpKind::Call {
                    callee: RCallee::Direct { item, link_name },
                    args,
                    ..
                } => {
                    let Some(&arg0) = args.first() else {
                        return false;
                    };
                    let name = self.interns.str(*link_name).unwrap_or("");
                    let Some(target) = self.items.get(name) else {
                        return false;
                    };
                    let target_is_std = target.crate_name == "core"
                        || target.crate_name == "alloc"
                        || self.std_crate_ids.contains(&item.definition.crate_id)
                        || target
                            .jir
                            .body_item_id()
                            .or_else(|| target.jir.summary().and_then(|s| s.key.item))
                            .is_some_and(|id| self.std_crate_ids.contains(&id.definition.crate_id));
                    if !target_is_std {
                        return false;
                    }
                    let dp = target.debug_path.as_str();
                    let is_nn = dp.starts_with("core::ptr::non_null::NonNull")
                        || dp.starts_with("std::ptr::non_null::NonNull")
                        || dp.starts_with("ptr::non_null::NonNull");
                    let is_uniq = dp.starts_with("core::ptr::unique::Unique")
                        || dp.starts_with("std::ptr::unique::Unique")
                        || dp.starts_with("ptr::unique::Unique");
                    let is_ptr_cast = dp.starts_with("core::ptr::mut_ptr::<impl *mut T>::cast")
                        || dp.starts_with("core::ptr::const_ptr::<impl *const T>::cast")
                        || dp.starts_with("std::ptr::mut_ptr::<impl *mut T>::cast")
                        || dp.starts_with("std::ptr::const_ptr::<impl *const T>::cast");
                    if (is_nn || is_uniq)
                        && (dp.ends_with("::new_unchecked")
                            || dp.ends_with("::new")
                            || dp.ends_with("::as_ptr")
                            || dp.ends_with("::as_mut_ptr")
                            || dp.ends_with("::as_non_null_ptr"))
                    {
                        cur = arg0;
                        continue;
                    }
                    if is_ptr_cast
                        || ((is_nn || is_uniq)
                            && (dp.ends_with("::cast") || dp.contains("::cast::<")))
                    {
                        let arg0_ty = self.table.peeled(self.func.values[arg0].ty);
                        if value::pointee_of(self.table, arg0_ty)
                            .is_some_and(|fp| self.table.peeled(fp) == target_tp)
                        {
                            return true;
                        }
                        if is_byte_ptr(self.table, arg0_ty) {
                            cur = arg0;
                            continue;
                        }
                    }
                    return false;
                }
                OpKind::Const(_)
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
            }
        }
        false
    }

    /// Resolves a direct function-pointer value (reified `FnDef` coercion or `Global::Function`
    /// constant) back to its target `JsName`.
    fn resolve_fn_target(&self, mut v: ValueId) -> Option<crate::item::JsName> {
        for _ in 0..32 {
            let op = self.def_map[v]?;
            match &op.kind {
                OpKind::Copy(inner) | OpKind::Move(inner) => v = *inner,
                OpKind::Const(mires_object::jir::semantic::ConstTree::Global {
                    target: mires_object::jir::semantic::GlobalReference::Function(func_ref),
                    offset: 0,
                }) => {
                    return self
                        .interns
                        .str(func_ref.link_name)
                        .map(|s| crate::item::JsName::new(s.to_owned()));
                }
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: inner,
                    from,
                    ..
                } => {
                    if let Some(TypeKind::FnDef {
                        instance: Some(instance),
                        ..
                    }) = value::kind(self.table, *from)
                    {
                        return self
                            .interns
                            .str(instance.link_name)
                            .map(|s| crate::item::JsName::new(s.to_owned()));
                    }
                    v = *inner;
                }
                OpKind::Cast {
                    kind: CastKind::FnPtrToPtr | CastKind::Subtype,
                    v: inner,
                    ..
                } => v = *inner,
                OpKind::Const(_)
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
            }
        }
        None
    }

    /// Returns `Some(size)` when this function takes a single byte-pointer parameter whose ONLY
    /// reachable uses are casting back to a thin raw pointer to a non-scalar, non-`PodFlat`
    /// pointee of exact byte size `size > 0` (plus trivial copies/moves/null checks).
    pub(super) fn compute_param0_non_scalar_unscale_size(
        &self,
        pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    ) -> Option<u64> {
        let entry_params = &self.func.blocks[mires_jir_ssa::repr::RBlockId(0)].params;
        if entry_params.len() != 1 {
            return None;
        }
        let param0 = entry_params[0];
        if !super::classify::is_byte_ptr(self.table, self.func.values[param0].ty) {
            return None;
        }
        let mut visited = BTreeSet::new();
        let mut queue = vec![param0];
        let mut unscale_size: Option<u64> = None;
        while let Some(v) = queue.pop() {
            if !visited.insert(v) {
                continue;
            }
            for site in &self.uses[v] {
                match site {
                    UseSite::EdgeArg(p) => queue.push(*p),
                    UseSite::Return | UseSite::OtherTerm | UseSite::SwitchZero => return None,
                    UseSite::Op(op) => match &op.kind {
                        OpKind::Copy(_) | OpKind::Move(_) => {
                            if let Some(res) = op.result {
                                queue.push(res);
                            }
                        }
                        OpKind::Binary {
                            op: BinaryOp::Eq | BinaryOp::Ne,
                            l,
                            r,
                            ..
                        } if (*l == v && self.is_null_or_zero_const(*r))
                            || (*r == v && self.is_null_or_zero_const(*l)) => {}
                        OpKind::Cast { from, to, .. }
                            if same_byte_ptr_sign(self.table, *from, *to) =>
                        {
                            if let Some(res) = op.result {
                                queue.push(res);
                            }
                        }
                        OpKind::Cast {
                            kind: kind @ (CastKind::PtrToPtr | CastKind::Transmute),
                            from,
                            to,
                            ..
                        } if (*kind == CastKind::PtrToPtr
                            || (is_thin_raw_ptr(self.table, *from)
                                && is_thin_raw_ptr(self.table, *to))) =>
                        {
                            let to_p = value::pointee_of(self.table, self.table.peeled(*to))?;
                            let eff_to = self.table.peeled(to_p);
                            if self.table.is_zst(eff_to)
                                || super::classify::is_byte_int(self.table, eff_to)
                                || super::classify::scalar_view_origin(self.table, eff_to).is_some()
                                || crate::plan::pod_flat::PodFlatPlan::flat_byte_shape(
                                    self.table, pod_flat, eff_to,
                                )
                                .is_some()
                            {
                                return None;
                            }
                            let sz = value::size_of(self.table, eff_to)?;
                            if sz == 0 {
                                return None;
                            }
                            match unscale_size {
                                None => unscale_size = Some(sz),
                                Some(prev) if prev == sz => {}
                                Some(_) => return None,
                            }
                        }
                        OpKind::Const(_)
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
        unscale_size
    }

    /// Checks whether a `scale` / `scale_scalar` result escapes outside wide stdlib container
    /// plumbing (`RawVec`/`Vec`/`Box`/`IntoIter`/`dealloc`/`realloc`), or (when `origin` is
    /// `Some(ScalarOrigin)`) same-type whole-element `compare_bytes(a, b, n) == 0 / != 0`.
    /// Returns `Some(reason)` if it escapes.
    pub(super) fn scale_value_escapes(
        &self,
        start: ValueId,
        elem_size: u64,
        eff_from: TypeId,
        origin: Option<ScalarOrigin>,
        mut catch_unwind_checks: Option<&mut Vec<(crate::item::JsName, u64)>>,
    ) -> Option<&'static str> {
        let mut visited = BTreeSet::new();
        let mut queue = vec![start];
        while let Some(v) = queue.pop() {
            if !visited.insert(v) {
                continue;
            }
            for site in &self.uses[v] {
                match site {
                    UseSite::EdgeArg(param) => queue.push(*param),
                    UseSite::Return => {
                        let ty = self.func.values[v].ty;
                        if !is_returnable_container(
                            self.table,
                            self.interns,
                            ty,
                            self.std_crate_ids,
                        ) {
                            return Some("return");
                        }
                    }
                    UseSite::OtherTerm | UseSite::SwitchZero => return Some("term"),
                    UseSite::Op(op) => match &op.kind {
                        OpKind::Move(_) | OpKind::Copy(_) => {
                            if let Some(res) = op.result {
                                queue.push(res);
                            }
                        }
                        OpKind::CellStore { cell, .. } => {
                            queue.extend(self.cell_reads[*cell].iter().copied());
                        }
                        OpKind::Discriminant(_) => {}
                        OpKind::Binary {
                            op: BinaryOp::Eq | BinaryOp::Ne,
                            l,
                            r,
                            ..
                        } if (*l == v && self.is_null_or_zero_const(*r))
                            || (*r == v && self.is_null_or_zero_const(*l)) => {}
                        OpKind::Cast { .. } | OpKind::Intrinsic { .. }
                            if self.is_ptr_to_usize_zero_check(op, v) => {}
                        OpKind::Cast { kind, from, to, .. }
                            if is_ptr_or_thin_raw_transmute(self.table, *kind, *from, *to)
                                && value::pointee_of(self.table, self.table.peeled(*to))
                                    .is_some_and(|tp| self.table.is_zst(tp))
                                && op
                                    .result
                                    .is_some_and(|r| self.only_used_for_ptr_null_check(r)) => {}
                        // Mutability cast `*mut u8 -> *const u8` (same signedness byte ptr).
                        OpKind::Cast { from, to, .. }
                            if same_byte_ptr_sign(self.table, *from, *to) =>
                        {
                            if let Some(res) = op.result {
                                queue.push(res);
                            }
                        }
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            from,
                            to,
                            ..
                        } if is_same_byte_ptr_alloc_wrapper_transmute(
                            self.table,
                            self.interns,
                            *from,
                            *to,
                            self.std_crate_ids,
                        ) =>
                        {
                            if let Some(res) = op.result {
                                queue.push(res);
                            }
                        }
                        // Direct `PtrToPtr` or thin-raw-pointer `Transmute` (`NonNull::cast`) back
                        // to the exact original scalar/element type: `__rt.unscale_scalar` /
                        // `__rt.unscale` unscales `{ $b, $o, $s: elem_size }` back to `{ $b, $o }`
                        // without needing a byte-view Proxy.
                        OpKind::Cast {
                            kind: kind @ (CastKind::PtrToPtr | CastKind::Transmute),
                            from,
                            to,
                            ..
                        } if (*kind == CastKind::PtrToPtr
                            || (is_thin_raw_ptr(self.table, *from)
                                && is_thin_raw_ptr(self.table, *to)))
                            && matches_exact_unscale_target(
                                self.table, *to, eff_from, elem_size, origin,
                            ) => {}
                        OpKind::Aggregate { ty, .. }
                            if !self.in_stdlib_alloc
                                && is_sealed_wide_vec_container(
                                    self.table,
                                    self.interns,
                                    *ty,
                                    self.std_crate_ids,
                                    elem_size,
                                    eff_from,
                                    origin,
                                ) =>
                        {
                            // Sealed inside a matching wide `Vec<T>` / `RawVec<T>`; Rule 5 guards
                            // any subsequent extraction of its internal `RawVecInner` byte pointer.
                        }
                        OpKind::Aggregate { ty, .. }
                            if is_alloc_wrapper_ty(
                                self.table,
                                self.interns,
                                *ty,
                                self.std_crate_ids,
                            ) =>
                        {
                            if let Some(res) = op.result {
                                queue.push(res);
                            }
                        }
                        OpKind::Field { .. } => {
                            if let Some(res) = op.result {
                                let res_ty = self.func.values[res].ty;
                                if !is_pure_metadata_ret(self.table, res_ty) {
                                    queue.push(res);
                                }
                            }
                        }
                        OpKind::Call {
                            callee,
                            args,
                            semantic,
                            ..
                        } => {
                            let is_catch_unwind = match callee {
                                RCallee::Runtime { member, .. } => {
                                    self.interns.str(*member) == Some("js_catch_unwind")
                                }
                                RCallee::Foreign { symbol, .. } => {
                                    self.interns.str(*symbol) == Some("js_catch_unwind")
                                }
                                RCallee::Direct { .. }
                                | RCallee::Indirect { .. }
                                | RCallee::Virtual { .. }
                                | RCallee::Nop => false,
                            };
                            if is_catch_unwind
                                && origin.is_none()
                                && args.len() == 2
                                && args[1] == v
                                && args[0] != v
                            {
                                if let Some(checks) = catch_unwind_checks.as_deref_mut() {
                                    if let Some(target_name) = self.resolve_fn_target(args[0]) {
                                        checks.push((target_name, elem_size));
                                        continue;
                                    }
                                }
                            }
                            match self.classify_stdlib_ptr_call(
                                callee,
                                semantic,
                                op.result,
                                Some(elem_size),
                                Some(eff_from),
                                origin,
                            ) {
                                CallEffect::Sink => {}
                                CallEffect::PropagateToResult => {
                                    if let Some(res) = op.result {
                                        queue.push(res);
                                    }
                                }
                                CallEffect::Escape => return Some("call"),
                            }
                        }
                        OpKind::Intrinsic { name, args, .. } => {
                            if let Some(reason) =
                                self.check_scale_intrinsic_escape(*name, args, op.result, origin)
                            {
                                return Some(reason);
                            }
                        }
                        OpKind::Drop { glue, .. } => {
                            let dropped_ty = self.func.values[v].ty;
                            if !is_safe_std_drop(
                                glue,
                                dropped_ty,
                                self.table,
                                self.interns,
                                self.items,
                                self.std_crate_ids,
                            ) {
                                return Some("drop");
                            }
                        }
                        OpKind::Aggregate { .. } => return Some("aggregate"),
                        OpKind::Cast { .. } => return Some("cast"),
                        OpKind::SetField { .. } => return Some("set_field"),
                        OpKind::StoreThrough { .. } => return Some("store_through"),
                        OpKind::BorrowView { root, path, .. }
                        | OpKind::RawView { root, path, .. } => {
                            // Taking a whole-container reference/pointer (`&Vec<T>`, `&mut Vec<T>`,
                            // `&RawVec<T>`) does not expose its internal raw byte pointer directly;
                            // any consumer that unpacks the buffer pointer is guarded by Rule 5.
                            if path.is_empty()
                                && matches!(root, Root::Value(rv) if *rv == v)
                                && wide_vec_or_rawvec_elem_size(
                                    self.table,
                                    self.interns,
                                    self.func.values[v].ty,
                                    self.std_crate_ids,
                                )
                                .is_some()
                            {
                                continue;
                            }
                            return Some("view");
                        }
                        OpKind::Const(_)
                        | OpKind::Repeat { .. }
                        | OpKind::SetDiscriminant { .. }
                        | OpKind::CellAlloc(_)
                        | OpKind::CellLoad(_)
                        | OpKind::SliceView { .. }
                        | OpKind::Deref(_)
                        | OpKind::Binary { .. }
                        | OpKind::Unary { .. }
                        | OpKind::Host { .. }
                        | OpKind::Assert { .. }
                        | OpKind::SpillRead(_)
                        | OpKind::SpillWrite { .. }
                        | OpKind::NativeMap(_)
                        | OpKind::NativeRc(_)
                        | OpKind::NativeVec(_)
                        | OpKind::SoaVec(_)
                        | OpKind::VtableEq { .. } => return Some("other_op"),
                    },
                }
            }
        }
        None
    }

    fn check_scale_intrinsic_escape(
        &self,
        name: StrId,
        args: &[ValueId],
        result: Option<ValueId>,
        origin: Option<ScalarOrigin>,
    ) -> Option<&'static str> {
        if origin.is_none() {
            return Some("intrinsic");
        }
        match self.interns.str(name).unwrap_or("") {
            "compare_bytes" => {
                let Some(res) = result else {
                    return Some("compare_bytes_no_res");
                };
                if args.len() < 3 {
                    return Some("compare_bytes_args");
                }
                let (Some(o0), Some(o1)) =
                    (self.scalar_origins[args[0]], self.scalar_origins[args[1]])
                else {
                    return Some("compare_bytes_origin");
                };
                if o0 != o1 {
                    return Some("compare_bytes_type_mismatch");
                }
                if !self.is_multiple_of_elem_size(args[2], o0.byte_size()) {
                    return Some("compare_bytes_unaligned_count");
                }
                if !self.only_used_for_zero_equality(res) {
                    return Some("compare_bytes_ord");
                }
                None
            }
            "copy" | "copy_nonoverlapping" => {
                if args.len() < 3 {
                    return Some("copy_args");
                }
                let (Some(o0), Some(o1)) =
                    (self.scalar_origins[args[0]], self.scalar_origins[args[1]])
                else {
                    return Some("copy_origin");
                };
                if o0 != o1 {
                    return Some("copy_type_mismatch");
                }
                if !self.is_multiple_of_elem_size(args[2], o0.byte_size()) {
                    return Some("copy_unaligned_count");
                }
                None
            }
            _ => Some("intrinsic"),
        }
    }

    /// Checks whether a byte pointer projected out of a wide `Vec<T>` / `RawVec<T>` escapes
    /// into any operation other than re-casting back to `T` (`unscale`/`unscale_scalar`),
    /// rebuilding `RawVec`/`NonNull`, or calling `RawVecInner`/`dealloc`/`realloc`/`ptr_is_null`.
    pub(super) fn rawvec_byte_ptr_escapes(&self, start: ValueId, elem_size: u64) -> bool {
        let mut visited = BTreeSet::new();
        let mut queue = vec![start];
        while let Some(v) = queue.pop() {
            if !visited.insert(v) {
                continue;
            }
            for site in &self.uses[v] {
                match site {
                    UseSite::EdgeArg(param) => queue.push(*param),
                    UseSite::Return => {
                        let ty = self.func.values[v].ty;
                        if !is_returnable_container(
                            self.table,
                            self.interns,
                            ty,
                            self.std_crate_ids,
                        ) {
                            return true;
                        }
                    }
                    UseSite::OtherTerm | UseSite::SwitchZero => return true,
                    UseSite::Op(op) => match &op.kind {
                        OpKind::Move(_) | OpKind::Copy(_) => {
                            if let Some(res) = op.result {
                                queue.push(res);
                            }
                        }
                        OpKind::CellStore { cell, .. } => {
                            queue.extend(self.cell_reads[*cell].iter().copied());
                        }
                        OpKind::Field { .. } => {
                            if let Some(res) = op.result {
                                let res_ty = self.func.values[res].ty;
                                if !is_pure_metadata_ret(self.table, res_ty) {
                                    queue.push(res);
                                }
                            }
                        }
                        OpKind::BorrowView { root, path, .. }
                        | OpKind::RawView { root, path, .. } => {
                            if path.iter().any(|p| matches!(p, Proj::Deref)) {
                                return true;
                            }
                            if path.is_empty()
                                && matches!(root, Root::Value(rv) if *rv == v)
                                && wide_vec_or_rawvec_elem_size(
                                    self.table,
                                    self.interns,
                                    self.func.values[v].ty,
                                    self.std_crate_ids,
                                )
                                .is_some()
                            {
                                continue;
                            }
                            if let Some(res) = op.result {
                                queue.push(res);
                            } else {
                                return true;
                            }
                        }
                        OpKind::Aggregate { ty, .. }
                            if is_wrapper_aggregate(
                                self.table,
                                self.interns,
                                *ty,
                                self.std_crate_ids,
                            ) =>
                        {
                            if let Some(res) = op.result {
                                queue.push(res);
                            }
                        }
                        OpKind::Cast { kind, from, to, .. } => {
                            if same_byte_ptr_sign(self.table, *from, *to)
                                || (*kind == CastKind::Transmute
                                    && is_same_byte_ptr_alloc_wrapper_transmute(
                                        self.table,
                                        self.interns,
                                        *from,
                                        *to,
                                        self.std_crate_ids,
                                    ))
                            {
                                if let Some(res) = op.result {
                                    queue.push(res);
                                }
                                continue;
                            }
                            let ok = is_ptr_or_thin_raw_transmute(self.table, *kind, *from, *to)
                                && value::pointee_of(self.table, *to)
                                    .and_then(|p| value::size_of(self.table, p))
                                    .is_some_and(|s| s == elem_size);
                            if !ok {
                                return true;
                            }
                        }
                        OpKind::Call {
                            callee, semantic, ..
                        } => {
                            match self.classify_stdlib_ptr_call(
                                callee,
                                semantic,
                                op.result,
                                Some(elem_size),
                                None,
                                None,
                            ) {
                                CallEffect::Sink => {}
                                CallEffect::PropagateToResult => {
                                    if let Some(res) = op.result {
                                        queue.push(res);
                                    }
                                }
                                CallEffect::Escape => return true,
                            }
                        }
                        OpKind::Drop { glue, .. } => {
                            let dropped_ty = self.func.values[v].ty;
                            if !is_safe_std_drop(
                                glue,
                                dropped_ty,
                                self.table,
                                self.interns,
                                self.items,
                                self.std_crate_ids,
                            ) {
                                return true;
                            }
                        }
                        OpKind::Const(_)
                        | OpKind::Aggregate { .. }
                        | OpKind::Repeat { .. }
                        | OpKind::SetField { .. }
                        | OpKind::Discriminant(_)
                        | OpKind::SetDiscriminant { .. }
                        | OpKind::CellAlloc(_)
                        | OpKind::CellLoad(_)
                        | OpKind::SliceView { .. }
                        | OpKind::Deref(_)
                        | OpKind::StoreThrough { .. }
                        | OpKind::Binary { .. }
                        | OpKind::Unary { .. }
                        | OpKind::Intrinsic { .. }
                        | OpKind::Host { .. }
                        | OpKind::Assert { .. }
                        | OpKind::SpillRead(_)
                        | OpKind::SpillWrite { .. }
                        | OpKind::NativeMap(_)
                        | OpKind::NativeRc(_)
                        | OpKind::NativeVec(_)
                        | OpKind::SoaVec(_)
                        | OpKind::VtableEq { .. } => return true,
                    },
                }
            }
        }
        false
    }
}

/// True if `ty` (after peeling transparent wrappers like `NonNull<T>` / `Unique<T>`) is a thin
/// raw pointer (`*const T` / `*mut T` to a sized or foreign pointee; never a reference or fat ptr).
pub(super) fn is_thin_raw_ptr(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    let Some((pointee, _, is_raw)) = table.ptr_info(peeled) else {
        return false;
    };
    if !is_raw {
        return false;
    }
    let pointee_peeled = table.peeled(pointee);
    table
        .get(pointee_peeled)
        .is_some_and(|d| d.layout.is_sized() || matches!(d.kind, TypeKind::Foreign(_)))
}

/// True if `kind` is a pointer cast (`PtrToPtr` / `PointerCoercion`) or a thin-raw-pointer
/// `Transmute` (`NonNull<u8> -> NonNull<T>` from `NonNull::cast`, which `unsize.rs` lowers
/// identically to `PtrToPtr`).
fn is_ptr_or_thin_raw_transmute(
    table: &TypeTable,
    kind: CastKind,
    from: TypeId,
    to: TypeId,
) -> bool {
    match kind {
        CastKind::PtrToPtr | CastKind::PointerCoercion => true,
        CastKind::Transmute => is_thin_raw_ptr(table, from) && is_thin_raw_ptr(table, to),
        CastKind::PointerExposeProvenance
        | CastKind::PointerWithExposedProvenance
        | CastKind::IntToInt
        | CastKind::FloatToInt
        | CastKind::FloatToFloat
        | CastKind::IntToFloat
        | CastKind::FnPtrToPtr
        | CastKind::Subtype
        | CastKind::DynUpcast { .. } => false,
    }
}

/// Unwraps a thin raw pointer or single-payload stdlib alloc-wrapper enum/struct (e.g.
/// `Option<NonNull<u8>>`, `Result<NonNull<u8>, AllocError>`, `ControlFlow<Zst, NonNull<u8>>`)
/// to its underlying peeled thin raw pointer type.
fn thin_raw_ptr_or_alloc_wrapper_ptr(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    std_crate_ids: &BTreeSet<u64>,
    depth: usize,
) -> Option<TypeId> {
    if depth >= 4 {
        return None;
    }
    if is_thin_raw_ptr(table, ty) {
        return Some(table.peeled(ty));
    }
    if !is_alloc_wrapper_ty(table, interns, ty, std_crate_ids) {
        return None;
    }
    let peeled = table.peeled(ty);
    let desc = table.get(peeled)?;
    match &desc.kind {
        TypeKind::Adt { kind, .. } => match kind {
            AdtKind::Enum { variants, .. } if variants.len() == 2 => {
                let mut payload_ty: Option<TypeId> = None;
                let mut empty_variants = 0usize;
                for variant in variants {
                    let mut live = variant.fields.iter().filter(|f| !table.is_zst(f.ty));
                    match (live.next(), live.next()) {
                        (None, _) => empty_variants += 1,
                        (Some(f), None) if payload_ty.is_none() => payload_ty = Some(f.ty),
                        _ => return None,
                    }
                }
                if empty_variants != 1 {
                    return None;
                }
                thin_raw_ptr_or_alloc_wrapper_ptr(
                    table,
                    interns,
                    payload_ty?,
                    std_crate_ids,
                    depth + 1,
                )
            }
            AdtKind::Struct { fields, .. } => {
                let mut live = fields.iter().filter(|f| !table.is_zst(f.ty));
                let (Some(f), None) = (live.next(), live.next()) else {
                    return None;
                };
                thin_raw_ptr_or_alloc_wrapper_ptr(table, interns, f.ty, std_crate_ids, depth + 1)
            }
            AdtKind::Enum { .. } | AdtKind::Union { .. } | AdtKind::Opaque => None,
        },
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Str
        | TypeKind::Never
        | TypeKind::Tuple(_)
        | TypeKind::Array { .. }
        | TypeKind::Slice(_)
        | TypeKind::Reference { .. }
        | TypeKind::RawPointer { .. }
        | TypeKind::Pattern(_)
        | TypeKind::Opaque
        | TypeKind::FnDef { .. }
        | TypeKind::FnPtr { .. }
        | TypeKind::Dynamic { .. }
        | TypeKind::Closure { .. }
        | TypeKind::Coroutine(_)
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Foreign(_) => None,
    }
}

/// True if a `CastKind::Transmute` converts between a same-sign thin byte pointer and a
/// same-size stdlib alloc wrapper carrying that same thin byte pointer (e.g.
/// `*mut u8 -> Option<NonNull<u8>>` from `NonNull::new`), rejecting integer/float/struct
/// reinterpretation and pointee-type mismatches.
pub(super) fn is_same_byte_ptr_alloc_wrapper_transmute(
    table: &TypeTable,
    interns: &Interns,
    from: TypeId,
    to: TypeId,
    std_crate_ids: &BTreeSet<u64>,
) -> bool {
    let (Some(from_size), Some(to_size)) = (
        value::size_of(table, table.peeled(from)),
        value::size_of(table, table.peeled(to)),
    ) else {
        return false;
    };
    if from_size == 0 || from_size != to_size {
        return false;
    }
    let (Some(fp), Some(tp)) = (
        thin_raw_ptr_or_alloc_wrapper_ptr(table, interns, from, std_crate_ids, 0),
        thin_raw_ptr_or_alloc_wrapper_ptr(table, interns, to, std_crate_ids, 0),
    ) else {
        return false;
    };
    same_byte_ptr_sign(table, fp, tp)
}

pub(super) fn same_byte_ptr_sign(table: &TypeTable, from: TypeId, to: TypeId) -> bool {
    let (Some(fp), Some(tp)) = (value::pointee_of(table, from), value::pointee_of(table, to))
    else {
        return false;
    };
    matches!(
        (
            value::kind(table, table.peeled(fp)),
            value::kind(table, table.peeled(tp))
        ),
        (
            Some(TypeKind::Integer {
                width: IntWidth::W8,
                signed: s1,
            }),
            Some(TypeKind::Integer {
                width: IntWidth::W8,
                signed: s2,
            }),
        ) if s1 == s2
    )
}
