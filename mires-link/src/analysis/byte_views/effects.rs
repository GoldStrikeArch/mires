//! Alignment proofs, call-effect & std-drop classification, and wrapper/container predicates.

use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::repr::{Func, Op, OpKind, RCallee, ValueId};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{BinaryOp, CallSemantic, CastKind, DropGlue};
use mires_object::jir::types::{
    AdtKind, IntWidth, RepresentationCandidate, TypeId, TypeKind, TypeTable,
};

use crate::analysis::std_index::adt_short_name;
use crate::item::{JsName, LinkItem};
use crate::lower::js::value;

use super::classify::{is_byte_int, is_byte_ptr, is_std_adt, scalar_view_origin, ByteViewFuncCx};
use super::flow::{is_thin_raw_ptr, same_byte_ptr_sign};
use super::origins::UseSite;
use super::{ScalarOrigin, ScalarView};

impl<'a> ByteViewFuncCx<'a> {
    /// Returns `true` if unsigned integer value `val` is statically proven to be a multiple of
    /// `elem_size` (which is always a power of 2 in `{2, 4, 8, 16}` for wide scalars).
    pub(super) fn is_multiple_of_elem_size(&self, val: ValueId, elem_size: u64) -> bool {
        if elem_size <= 1 || !elem_size.is_power_of_two() {
            return false;
        }
        let mut seen = BTreeSet::new();
        self.is_multiple_of_rec(val, elem_size, &mut seen)
    }

    pub(super) fn is_multiple_of_rec(
        &self,
        val: ValueId,
        elem_size: u64,
        seen: &mut BTreeSet<ValueId>,
    ) -> bool {
        if !seen.insert(val) {
            return false;
        }
        if let Some(c) = self.u_consts[val] {
            return c % u128::from(elem_size) == 0;
        }
        let Some(op) = self.def_map[val] else {
            return false;
        };
        match &op.kind {
            OpKind::Copy(v) | OpKind::Move(v) => self.is_multiple_of_rec(*v, elem_size, seen),
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v,
                from,
                to,
            } => {
                if let (
                    Some(TypeKind::Integer {
                        signed: false,
                        width: fw,
                    }),
                    Some(TypeKind::Integer {
                        signed: false,
                        width: tw,
                    }),
                ) = (
                    value::kind(self.table, self.table.peeled(*from)),
                    value::kind(self.table, self.table.peeled(*to)),
                ) {
                    if tw >= fw {
                        return self.is_multiple_of_rec(*v, elem_size, seen);
                    }
                }
                false
            }
            OpKind::Binary { op: bop, l, r, ty } => {
                let Some(TypeKind::Integer {
                    signed: false,
                    width,
                }) = value::kind(self.table, self.table.peeled(*ty))
                else {
                    return false;
                };
                match bop {
                    BinaryOp::Mul | BinaryOp::MulUnchecked => {
                        self.is_multiple_of_rec(*l, elem_size, seen)
                            || self.is_multiple_of_rec(*r, elem_size, seen)
                    }
                    BinaryOp::Shl | BinaryOp::ShlUnchecked => self.u_consts[*r].is_some_and(|s| {
                        s >= u128::from(elem_size.trailing_zeros()) && s < u128::from(width.bits())
                    }),
                    BinaryOp::Add
                    | BinaryOp::AddUnchecked
                    | BinaryOp::Sub
                    | BinaryOp::SubUnchecked => {
                        self.is_multiple_of_rec(*l, elem_size, seen)
                            && self.is_multiple_of_rec(*r, elem_size, seen)
                    }
                    BinaryOp::AddWithOverflow
                    | BinaryOp::SubWithOverflow
                    | BinaryOp::MulWithOverflow
                    | BinaryOp::Div
                    | BinaryOp::Rem
                    | BinaryOp::BitXor
                    | BinaryOp::BitAnd
                    | BinaryOp::BitOr
                    | BinaryOp::Shr
                    | BinaryOp::ShrUnchecked
                    | BinaryOp::Eq
                    | BinaryOp::Lt
                    | BinaryOp::Le
                    | BinaryOp::Ne
                    | BinaryOp::Ge
                    | BinaryOp::Gt
                    | BinaryOp::Cmp
                    | BinaryOp::Offset => false,
                }
            }
            OpKind::Field { base, field: 0, .. } => {
                if let Some(base_op) = self.def_map[*base] {
                    if let OpKind::Binary {
                        op: BinaryOp::MulWithOverflow,
                        l,
                        r,
                        ty,
                    } = &base_op.kind
                    {
                        if matches!(
                            value::kind(self.table, self.table.peeled(*ty)),
                            Some(TypeKind::Integer { signed: false, .. })
                        ) {
                            return self.is_multiple_of_rec(*l, elem_size, seen)
                                || self.is_multiple_of_rec(*r, elem_size, seen);
                        }
                    }
                }
                false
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
            | OpKind::VtableEq { .. } => false,
        }
    }

    /// True if every use of `val` (e.g. `compare_bytes` `i32` or pointer-to-`usize` null check)
    /// is purely a zero-equality test (`val == 0`, `val != 0`, or `switchInt(val) { 0 => .. }`).
    pub(super) fn only_used_for_zero_equality(&self, val: ValueId) -> bool {
        let mut visited = BTreeSet::new();
        let mut queue = vec![val];
        while let Some(v) = queue.pop() {
            if !visited.insert(v) {
                continue;
            }
            for site in &self.uses[v] {
                match site {
                    UseSite::EdgeArg(param) => queue.push(*param),
                    UseSite::SwitchZero => {}
                    UseSite::Return | UseSite::OtherTerm => return false,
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
                        } if (*l == v && self.zero_consts[*r])
                            || (*r == v && self.zero_consts[*l]) => {}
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
                    },
                }
            }
        }
        true
    }

    /// True if `op` converts thin pointer `v` to `usize` (`PointerExposeProvenance`,
    /// `CastKind::Transmute`, or `transmute`/`transmute_unchecked` intrinsic) solely to test
    /// `== 0` / `!= 0` (the modern libcore `ptr::is_null` / `NonNull::new` lowering).
    pub(super) fn is_ptr_to_usize_zero_check(&self, op: &Op, v: ValueId) -> bool {
        let Some(res) = op.result else {
            return false;
        };
        let is_ptr_to_int = match &op.kind {
            OpKind::Cast {
                kind,
                v: src,
                from,
                to,
            } => match kind {
                CastKind::PointerExposeProvenance => *src == v,
                CastKind::Transmute => *src == v && is_thin_ptr_to_usize(self.table, *from, *to),
                CastKind::PointerWithExposedProvenance
                | CastKind::PointerCoercion
                | CastKind::IntToInt
                | CastKind::FloatToInt
                | CastKind::FloatToFloat
                | CastKind::IntToFloat
                | CastKind::PtrToPtr
                | CastKind::FnPtrToPtr
                | CastKind::Subtype
                | CastKind::DynUpcast { .. } => false,
            },
            OpKind::Intrinsic {
                name, args, types, ..
            } => {
                args.len() == 1
                    && args[0] == v
                    && matches!(
                        self.interns.str(*name),
                        Some("transmute" | "transmute_unchecked")
                    )
                    && {
                        let from = types.first().copied().unwrap_or(self.func.values[v].ty);
                        let to = types.get(1).copied().unwrap_or(self.func.values[res].ty);
                        is_thin_ptr_to_usize(self.table, from, to)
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
            | OpKind::Call { .. }
            | OpKind::Host { .. }
            | OpKind::Drop { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_)
            | OpKind::VtableEq { .. } => false,
        };
        is_ptr_to_int && self.only_used_for_zero_equality(res)
    }

    /// True if every use of a ZST-erased thin pointer `val` (e.g. `*const ()` from
    /// `ptr.cast::<()>().addr() == 0`) is purely a null/zero-equality check.
    pub(super) fn only_used_for_ptr_null_check(&self, val: ValueId) -> bool {
        let mut visited = BTreeSet::new();
        let mut queue = vec![val];
        while let Some(v) = queue.pop() {
            if !visited.insert(v) {
                continue;
            }
            for site in &self.uses[v] {
                match site {
                    UseSite::EdgeArg(param) => queue.push(*param),
                    UseSite::Return | UseSite::OtherTerm | UseSite::SwitchZero => return false,
                    UseSite::Op(op) => match &op.kind {
                        OpKind::Copy(_) | OpKind::Move(_) => {
                            if let Some(res) = op.result {
                                queue.push(res);
                            }
                        }
                        OpKind::Cast {
                            kind:
                                CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                            from,
                            to,
                            ..
                        } if is_thin_raw_ptr(self.table, *from)
                            && is_thin_raw_ptr(self.table, *to)
                            && value::pointee_of(self.table, self.table.peeled(*to))
                                .is_some_and(|tp| self.table.is_zst(tp)) =>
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
                    },
                }
            }
        }
        true
    }
}

pub(super) fn is_thin_ptr_to_usize(table: &TypeTable, from: TypeId, to: TypeId) -> bool {
    let from_peeled = table.peeled(from);
    let to_peeled = table.peeled(to);
    let Some(pointee) = value::pointee_of(table, from_peeled) else {
        return false;
    };
    let pointee_peeled = table.peeled(pointee);
    let is_thin = table
        .get(pointee_peeled)
        .is_some_and(|d| d.layout.is_sized() || matches!(d.kind, TypeKind::Foreign(_)));
    if !is_thin {
        return false;
    }
    matches!(
        value::kind(table, to_peeled),
        Some(TypeKind::Integer {
            signed: false,
            width: IntWidth::W32 | IntWidth::W64,
        })
    ) && value::size_of(table, from_peeled) == value::size_of(table, to_peeled)
}

pub(super) enum CallEffect {
    /// Call consumes pointer safely without dereferencing or returning a tainted pointer.
    Sink,
    /// Call passes the pointer through into its return value (taint MUST propagate to `op.result`).
    PropagateToResult,
    /// Call may dereference or leak the pointer.
    Escape,
}

pub(super) fn is_safe_std_drop_path(dp: &str) -> bool {
    dp.starts_with("core::ptr::drop_in_place<alloc::raw_vec::RawVec")
        || dp.starts_with("core::ptr::drop_in_place<alloc::vec::Vec<")
        || dp.starts_with("core::ptr::drop_in_place<alloc::vec::into_iter::IntoIter<")
        || dp.starts_with("core::ptr::drop_in_place<alloc::boxed::Box<")
        || dp.starts_with("std::ptr::drop_in_place<std::raw_vec::RawVec")
        || dp.starts_with("std::ptr::drop_in_place<alloc::raw_vec::RawVec")
        || dp.starts_with("std::ptr::drop_in_place<std::vec::Vec<")
        || dp.starts_with("std::ptr::drop_in_place<std::vec::into_iter::IntoIter<")
        || dp.starts_with("std::ptr::drop_in_place<std::boxed::Box<")
}

pub(super) fn is_std_drop_container(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    std_crate_ids: &BTreeSet<u64>,
) -> bool {
    for candidate in [ty, table.peeled(ty)] {
        if !is_std_adt(table, candidate, std_crate_ids) {
            continue;
        }
        if matches!(
            adt_short_name(table, interns, candidate),
            "RawVecInner" | "RawVec" | "Vec" | "IntoIter" | "Box" | "DropGuard"
        ) {
            return true;
        }
        if let Some(desc) = table.get(candidate) {
            if matches!(
                desc.candidate(),
                RepresentationCandidate::Vec | RepresentationCandidate::Box
            ) {
                return true;
            }
        }
    }
    false
}

pub(super) fn is_safe_std_drop(
    glue: &DropGlue,
    dropped_ty: TypeId,
    table: &TypeTable,
    interns: &Interns,
    items: &BTreeMap<JsName, LinkItem>,
    std_crate_ids: &BTreeSet<u64>,
) -> bool {
    match glue {
        DropGlue::None => true,
        DropGlue::Dynamic => false,
        DropGlue::Direct(target) => {
            if is_std_drop_container(table, interns, dropped_ty, std_crate_ids) {
                return true;
            }
            let name = interns.str(target.link_name).unwrap_or("");
            items
                .get(name)
                .is_some_and(|t| is_safe_std_drop_path(t.debug_path.as_str()))
        }
    }
}

pub(super) fn is_pure_metadata_ret(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    table.is_zst(peeled)
        || matches!(
            value::kind(table, peeled),
            Some(TypeKind::Bool | TypeKind::Integer { .. })
        )
}

impl<'a> ByteViewFuncCx<'a> {
    pub(super) fn is_null_or_zero_const(&self, start: ValueId) -> bool {
        let mut cur = start;
        let mut seen = BTreeSet::new();
        while seen.insert(cur) {
            if self.zero_consts[cur] {
                return true;
            }
            let Some(op) = self.def_map[cur] else {
                return false;
            };
            match &op.kind {
                OpKind::Copy(v) | OpKind::Move(v) => cur = *v,
                OpKind::Cast { kind, v, .. } => match kind {
                    CastKind::PointerWithExposedProvenance
                    | CastKind::PtrToPtr
                    | CastKind::PointerCoercion
                    | CastKind::IntToInt
                    | CastKind::Transmute => cur = *v,
                    CastKind::PointerExposeProvenance
                    | CastKind::FloatToInt
                    | CastKind::FloatToFloat
                    | CastKind::IntToFloat
                    | CastKind::FnPtrToPtr
                    | CastKind::Subtype
                    | CastKind::DynUpcast { .. } => return false,
                },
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

    pub(super) fn classify_stdlib_ptr_call(
        &self,
        callee: &RCallee,
        semantic: &CallSemantic,
        result: Option<ValueId>,
        elem_size: Option<u64>,
        exact_target: Option<TypeId>,
        expected_origin: Option<ScalarOrigin>,
    ) -> CallEffect {
        match callee {
            RCallee::Nop => CallEffect::Sink,
            RCallee::Runtime { member, .. } => match self.interns.str(*member).unwrap_or("") {
                "dealloc" | "ptr_is_null" => CallEffect::Sink,
                "realloc" => CallEffect::PropagateToResult,
                m => {
                    if self.debug {
                        eprintln!("[bv]   escape runtime callee: {m}");
                    }
                    CallEffect::Escape
                }
            },
            RCallee::Foreign { symbol, .. } => {
                let sym = self.interns.str(*symbol).unwrap_or("");
                if sym.contains("__rust_dealloc") {
                    CallEffect::Sink
                } else if sym.contains("__rust_realloc") {
                    CallEffect::PropagateToResult
                } else {
                    if self.debug {
                        eprintln!("[bv]   escape foreign callee: {sym}");
                    }
                    CallEffect::Escape
                }
            }
            RCallee::Direct { item, link_name } => {
                let name = self.interns.str(*link_name).unwrap_or("");
                if name.contains("__rust_dealloc") {
                    return CallEffect::Sink;
                }
                if name.contains("__rust_realloc") {
                    return CallEffect::PropagateToResult;
                }
                if matches!(
                    semantic,
                    CallSemantic::Standard(
                        mires_object::jir::semantic::StandardOperation::TypedDealloc
                            | mires_object::jir::semantic::StandardOperation::TypedDeallocRaw
                    )
                ) {
                    return CallEffect::Sink;
                }
                if matches!(
                    semantic,
                    CallSemantic::Standard(
                        mires_object::jir::semantic::StandardOperation::TypedRealloc
                    )
                ) {
                    return CallEffect::PropagateToResult;
                }
                let Some(target) = self.items.get(name) else {
                    if self.debug {
                        eprintln!("[bv]   escape unknown direct callee: {name}");
                    }
                    return CallEffect::Escape;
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
                // True sinks (free memory or query nullness/metadata without returning a pointer).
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
                    || matches!(
                        target.jir.semantic(),
                        Some(mires_object::jir::semantic::BodySemantic::Standard(
                            mires_object::jir::semantic::StandardOperation::TypedDealloc
                                | mires_object::jir::semantic::StandardOperation::TypedDeallocRaw
                        ))
                    )
                {
                    return CallEffect::Sink;
                }
                // Realloc propagates the pointer (possibly scaled) to its result.
                if dp.starts_with("alloc::alloc::realloc")
                    || dp.starts_with("alloc::alloc::Global::grow_impl")
                    || dp.starts_with("alloc::Global::grow_impl")
                    || dp.starts_with("alloc::alloc::Global::shrink_impl")
                    || dp.starts_with("alloc::Global::shrink_impl")
                    || (target_is_std
                        && (dp.starts_with("std::alloc::realloc")
                            || dp.starts_with("std::alloc::Global::grow_impl")
                            || dp.starts_with("std::alloc::Global::shrink_impl")
                            || dp.ends_with("::realloc_elems")
                            || dp.contains("mires_typed_realloc")))
                    || matches!(
                        target.jir.semantic(),
                        Some(mires_object::jir::semantic::BodySemantic::Standard(
                            mires_object::jir::semantic::StandardOperation::TypedRealloc
                        ))
                    )
                {
                    return CallEffect::PropagateToResult;
                }
                // `core::ptr::{const_ptr,mut_ptr}::cast` (pure pointer cast without deref).
                if target_is_std
                    && (dp.starts_with("core::ptr::mut_ptr::<impl *mut T>::cast")
                        || dp.starts_with("core::ptr::const_ptr::<impl *const T>::cast")
                        || dp.starts_with("std::ptr::mut_ptr::<impl *mut T>::cast")
                        || dp.starts_with("std::ptr::const_ptr::<impl *const T>::cast"))
                {
                    return classify_wrapper_cast_result(
                        self.func,
                        self.table,
                        result,
                        elem_size,
                        exact_target,
                        expected_origin,
                    );
                }
                // NonNull / Unique constructors & pointer accessors ONLY (never read/write/as_ref!).
                if target_is_std
                    && (dp.starts_with("core::ptr::non_null::NonNull")
                        || dp.starts_with("std::ptr::non_null::NonNull")
                        || dp.starts_with("ptr::non_null::NonNull"))
                {
                    if dp.ends_with("::new_unchecked")
                        || dp.ends_with("::new")
                        || dp.ends_with("::as_ptr")
                        || dp.ends_with("::as_mut_ptr")
                        || dp.ends_with("::as_non_null_ptr")
                    {
                        return CallEffect::PropagateToResult;
                    }
                    if dp.ends_with("::cast") || dp.contains("::cast::<") {
                        return classify_wrapper_cast_result(
                            self.func,
                            self.table,
                            result,
                            elem_size,
                            exact_target,
                            expected_origin,
                        );
                    }
                    if self.debug {
                        eprintln!("[bv]   escape NonNull callee: {dp}");
                    }
                    return CallEffect::Escape;
                }
                if target_is_std
                    && (dp.starts_with("core::ptr::unique::Unique")
                        || dp.starts_with("std::ptr::unique::Unique")
                        || dp.starts_with("ptr::unique::Unique"))
                {
                    if dp.ends_with("::new_unchecked")
                        || dp.ends_with("::new")
                        || dp.ends_with("::as_ptr")
                        || dp.ends_with("::as_non_null_ptr")
                    {
                        return CallEffect::PropagateToResult;
                    }
                    if dp.ends_with("::cast") || dp.contains("::cast::<") {
                        return classify_wrapper_cast_result(
                            self.func,
                            self.table,
                            result,
                            elem_size,
                            exact_target,
                            expected_origin,
                        );
                    }
                    if self.debug {
                        eprintln!("[bv]   escape Unique callee: {dp}");
                    }
                    return CallEffect::Escape;
                }
                // `alloc::raw_vec` internal plumbing: deallocate/reserve/capacity/grow/etc.
                if target_is_std
                    && (dp.starts_with("alloc::raw_vec::")
                        || dp.starts_with("std::raw_vec::")
                        || dp.starts_with("raw_vec::RawVecInner"))
                {
                    if let Some(res) = result {
                        let res_ty = self.func.values[res].ty;
                        if is_pure_metadata_ret(self.table, res_ty) {
                            return CallEffect::Sink;
                        }
                        // If `RawVec::ptr` / `non_null` casts back to the exact `T` element type/size,
                        // it is equivalent to `unscale` back to `*mut T`.
                        if matches_unscale_target(
                            self.table,
                            self.table.peeled(res_ty),
                            elem_size,
                            expected_origin,
                        ) {
                            return CallEffect::Sink;
                        }
                        return CallEffect::PropagateToResult;
                    }
                    return CallEffect::Sink;
                }
                if self.debug {
                    eprintln!("[bv]   escape direct callee: {dp} ({name})");
                }
                CallEffect::Escape
            }
            RCallee::Indirect { .. } | RCallee::Virtual { .. } => CallEffect::Escape,
        }
    }
}

pub(super) fn matches_unscale_target(
    table: &TypeTable,
    res_ty: TypeId,
    elem_size: Option<u64>,
    expected_origin: Option<ScalarOrigin>,
) -> bool {
    let Some(p) = value::pointee_of(table, res_ty) else {
        return false;
    };
    if let Some(orig) = expected_origin {
        return scalar_view_origin(table, p) == Some(ScalarView::IntOrChar(orig));
    }
    elem_size.is_some_and(|sz| value::size_of(table, p) == Some(sz))
}

pub(super) fn matches_exact_unscale_target(
    table: &TypeTable,
    res_ty: TypeId,
    eff_from: TypeId,
    elem_size: u64,
    expected_origin: Option<ScalarOrigin>,
) -> bool {
    let Some(p) = value::pointee_of(table, res_ty) else {
        return false;
    };
    if let Some(orig) = expected_origin {
        return scalar_view_origin(table, p) == Some(ScalarView::IntOrChar(orig));
    }
    table.peeled(p) == eff_from && value::size_of(table, p) == Some(elem_size)
}

pub(super) fn classify_wrapper_cast_result(
    func: &Func,
    table: &TypeTable,
    result: Option<ValueId>,
    elem_size: Option<u64>,
    exact_target: Option<TypeId>,
    expected_origin: Option<ScalarOrigin>,
) -> CallEffect {
    let Some(res) = result else {
        return CallEffect::Sink;
    };
    let res_ty = table.peeled(func.values[res].ty);
    if is_byte_ptr(table, res_ty) {
        return CallEffect::PropagateToResult;
    }
    let ok = match (exact_target, elem_size) {
        (Some(eff_from), Some(sz)) => {
            matches_exact_unscale_target(table, res_ty, eff_from, sz, expected_origin)
        }
        _ => matches_unscale_target(table, res_ty, elem_size, expected_origin),
    };
    if ok {
        return CallEffect::Sink;
    }
    CallEffect::Escape
}

pub(super) fn is_alloc_wrapper_ty(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    std_crate_ids: &BTreeSet<u64>,
) -> bool {
    if is_wrapper_aggregate(table, interns, ty, std_crate_ids) {
        return true;
    }
    for candidate in [ty, table.peeled(ty)] {
        if !is_std_adt(table, candidate, std_crate_ids) {
            continue;
        }
        if let Some(TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        }) = table.get(candidate).map(|d| &d.kind)
        {
            let is_result = variants.len() == 2
                && variants.iter().any(|v| interns.str(v.name) == Some("Ok"))
                && variants.iter().any(|v| interns.str(v.name) == Some("Err"));
            let is_control_flow = variants.len() == 2
                && variants
                    .iter()
                    .any(|v| interns.str(v.name) == Some("Continue"))
                && variants
                    .iter()
                    .any(|v| interns.str(v.name) == Some("Break"));
            if is_result || is_control_flow {
                return true;
            }
        }
    }
    false
}

pub(super) fn record_wide_typed_alloc_target(
    target_ty: &mut Option<TypeId>,
    table: &TypeTable,
    to_ty: TypeId,
) -> Result<(), &'static str> {
    let Some(to_pt) = value::pointee_of(table, table.peeled(to_ty)) else {
        return Err("alloc_non_ptr_cast");
    };
    let tp = table.peeled(to_pt);
    let Some(sz) = value::size_of(table, tp) else {
        return Err("alloc_unsized_cast");
    };
    if sz <= 1 || table.is_zst(tp) || table.unsized_tail(tp).is_some() || is_byte_int(table, tp) {
        return Err("alloc_non_wide_cast");
    }
    match *target_ty {
        None => {
            *target_ty = Some(tp);
            Ok(())
        }
        Some(prev) if prev == tp => Ok(()),
        Some(_) => Err("alloc_multi_type_cast"),
    }
}

pub(super) fn same_byte_ptr_or_slice_to_byte_ptr(
    table: &TypeTable,
    from: TypeId,
    to: TypeId,
) -> bool {
    if same_byte_ptr_sign(table, from, to) {
        return true;
    }
    let (Some(fp), Some(tp)) = (value::pointee_of(table, from), value::pointee_of(table, to))
    else {
        return false;
    };
    let Some(TypeKind::Slice(e)) = value::kind(table, table.peeled(fp)) else {
        return false;
    };
    let from_elem = table.peeled(*e);
    matches!(
        (
            value::kind(table, from_elem),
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

pub(super) fn is_wrapper_aggregate(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    std_crate_ids: &BTreeSet<u64>,
) -> bool {
    for candidate in [ty, table.peeled(ty)] {
        if !is_std_adt(table, candidate, std_crate_ids) {
            continue;
        }
        if matches!(
            adt_short_name(table, interns, candidate),
            "RawVecInner"
                | "RawVec"
                | "Vec"
                | "IntoIter"
                | "Box"
                | "Unique"
                | "NonNull"
                | "ManuallyDrop"
                | "MaybeUninit"
        ) {
            return true;
        }
        if let Some(desc) = table.get(candidate) {
            if matches!(
                desc.candidate(),
                RepresentationCandidate::Vec | RepresentationCandidate::Box
            ) {
                return true;
            }
            if let TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } = &desc.kind
            {
                if variants.len() == 2
                    && variants.iter().any(|v| interns.str(v.name) == Some("Some"))
                    && variants.iter().any(|v| interns.str(v.name) == Some("None"))
                {
                    return true;
                }
            }
        }
    }
    false
}

/// True if `ty` is an opaque **wide** stdlib container (`Vec<T>`, `RawVec<T>`, `Box<T>`,
/// `IntoIter<T>` with `size_of::<T>() > 1`) that may safely cross a function return boundary
/// because any caller unpacking its internal buffer pointer is guarded by Rule 5.
///
/// 1-byte containers (`Vec<u8>`, `Box<u8>`) and element-erased `RawVecInner` are intentionally
/// rejected so a scaled wide pointer can never escape disguised as a 1-byte container.
pub(super) fn is_returnable_container(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    std_crate_ids: &BTreeSet<u64>,
) -> bool {
    for candidate in [ty, table.peeled(ty)] {
        if !is_std_adt(table, candidate, std_crate_ids) {
            continue;
        }
        let Some(desc) = table.get(candidate) else {
            continue;
        };
        let TypeKind::Adt { args, .. } = &desc.kind else {
            continue;
        };
        let is_container = matches!(
            desc.candidate(),
            RepresentationCandidate::Vec | RepresentationCandidate::Box
        ) || matches!(
            adt_short_name(table, interns, candidate),
            "RawVec" | "Vec" | "IntoIter" | "Box"
        );
        if is_container {
            if let Some(&elem) = args.first() {
                if value::size_of(table, elem).is_some_and(|s| s > 1) {
                    return true;
                }
            }
        }
    }
    false
}

/// True if `ty` is a wide stdlib `Vec<T>` or `RawVec<T>` whose element type matches
/// `(elem_size, eff_from, expected_origin)`. Sealing a scaled byte pointer into such a container
/// outside `in_stdlib_alloc` is safe because Rule 5 (`wide_rawvec_byte_ptrs`) guards any
/// later extraction of its internal `RawVecInner` byte pointer, and `classify_cast` guards any
/// later `*const T -> *const u8` cast.
pub(super) fn is_sealed_wide_vec_container(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    std_crate_ids: &BTreeSet<u64>,
    elem_size: u64,
    eff_from: TypeId,
    expected_origin: Option<ScalarOrigin>,
) -> bool {
    if elem_size <= 1 {
        return false;
    }
    let mut cur = table.peeled(ty);
    if let Some(p) = value::pointee_of(table, cur) {
        cur = table.peeled(p);
    }
    let Some(desc) = table.get(cur) else {
        return false;
    };
    let TypeKind::Adt { args, .. } = &desc.kind else {
        return false;
    };
    let is_vec_or_rawvec = matches!(desc.candidate(), RepresentationCandidate::Vec)
        || (is_std_adt(table, cur, std_crate_ids)
            && matches!(adt_short_name(table, interns, cur), "Vec" | "RawVec"));
    if !is_vec_or_rawvec {
        return false;
    }
    let Some(&elem) = args.first() else {
        return false;
    };
    if let Some(orig) = expected_origin {
        return scalar_view_origin(table, elem) == Some(ScalarView::IntOrChar(orig));
    }
    if let Some(TypeKind::Float(width)) = value::kind(table, eff_from) {
        return matches!(
            value::kind(table, table.peeled(elem)),
            Some(TypeKind::Float(eb)) if eb == width
        );
    }
    scalar_view_origin(table, elem).is_none() && value::size_of(table, elem) == Some(elem_size)
}
