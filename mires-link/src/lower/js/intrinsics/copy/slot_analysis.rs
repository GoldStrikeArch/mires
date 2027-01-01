//! Plain unscaled slot and slice-length provenance analysis for inline copy elision.

use mires_jir_ssa::repr::{OpKind, Proj, Root, ValueId};
use mires_jsast::jsast::{self, BinOp, Expr};
use mires_jsast::ptr;
use mires_object::jir::semantic::{BinaryOp, CastKind};
use mires_object::jir::types::{IntWidth, TypeId, TypeKind, TypeTable};

use super::super::super::{value, JsCx};

/// Unwraps an inlined zero-guarded pointer-offset ternary `d === 0 ? k : { $b: k.$b, $o: k.$o + d }`
/// when the base `k` is already proven to be a plain unscaled slot object.
pub(super) fn unwrap_ident_offset_slot(expr: &Expr) -> Option<super::super::super::ptr::SlotParts> {
    let Expr::Cond(cond, then_expr, else_expr) = expr else {
        return None;
    };
    if !matches!(
        cond.as_ref(),
        Expr::Binary(BinOp::StrictEq, _, zero) if **zero == jsast::num(0)
    ) {
        return None;
    }
    let Expr::Ident(base_id) = then_expr.as_ref() else {
        return None;
    };
    let Expr::Object(fields) = else_expr.as_ref() else {
        return None;
    };
    if fields.len() != 2 {
        return None;
    }
    let buf = fields.iter().find(|(k, _)| k == ptr::BUF).map(|(_, v)| v)?;
    let off = fields.iter().find(|(k, _)| k == ptr::OFF).map(|(_, v)| v)?;
    let buf_matches = matches!(
        buf,
        Expr::Member(obj, prop)
            if prop == ptr::BUF && matches!(obj.as_ref(), Expr::Ident(id) if id == base_id)
    );
    let off_matches = matches!(
        off,
        Expr::Binary(BinOp::Add, l, r)
            if matches!(
                l.as_ref(),
                Expr::Member(obj, prop)
                    if prop == ptr::OFF && matches!(obj.as_ref(), Expr::Ident(id) if id == base_id)
            ) && super::super::super::ast_util::is_side_effect_free_expr(r)
    );
    if !buf_matches || !off_matches {
        return None;
    }
    Some(super::super::super::ptr::SlotParts::new(
        buf.clone(),
        off.clone(),
    ))
}

fn peel_copy_move(cx: &JsCx<'_>, mut v: ValueId) -> ValueId {
    for _ in 0..8 {
        match cx.def_of(v).map(|op| &op.kind) {
            Some(OpKind::Copy(u) | OpKind::Move(u)) => v = *u,
            _ => break,
        }
    }
    v
}

fn same_copied_val(cx: &JsCx<'_>, a: ValueId, b: ValueId) -> bool {
    peel_copy_move(cx, a) == peel_copy_move(cx, b)
}

pub(super) fn val_is_slice_len_of(cx: &JsCx<'_>, len_val: ValueId, slice_val: ValueId) -> bool {
    let target = peel_copy_move(cx, slice_val);
    let v = peel_copy_move(cx, len_val);
    match cx.def_of(v).map(|op| &op.kind) {
        Some(OpKind::Unary {
            op: mires_object::jir::semantic::UnaryOp::PtrMetadata,
            v: inner,
            ..
        }) => peel_copy_move(cx, *inner) == target,
        Some(OpKind::Intrinsic { name, args, .. })
            if cx.interns.str(*name) == Some("ptr_metadata") && args.len() == 1 =>
        {
            peel_copy_move(cx, args[0]) == target
        }
        _ => false,
    }
}

/// Whether `ty` has the same JS numeric element bit-representation as scalar `target_peeled`
/// (exact same peeled scalar type, or same-width `8`/`16`/`32`-bit integer pair such as `u8`/`i8`
/// where JS TypedArray assignment preserves the exact two's-complement bit pattern).
fn same_scalar_elem(
    table: &mires_object::jir::types::TypeTable,
    ty: TypeId,
    target_peeled: TypeId,
) -> bool {
    let p = table.peeled(ty);
    if p == target_peeled {
        return true;
    }
    matches!(
        (value::kind(table, p), value::kind(table, target_peeled)),
        (
            Some(TypeKind::Integer { width: a, .. }),
            Some(TypeKind::Integer { width: b, .. })
        ) if a == b && matches!(a, IntWidth::W8 | IntWidth::W16 | IntWidth::W32)
    )
}

fn is_plain_slice_or_arr_ref_ty(
    table: &TypeTable,
    ty: TypeId,
    target_peeled: TypeId,
    exact_elem: bool,
) -> bool {
    let elem_matches = |el: TypeId| {
        if exact_elem {
            table.peeled(el) == target_peeled
        } else {
            same_scalar_elem(table, el, target_peeled)
        }
    };
    let p = table.peeled(ty);
    matches!(value::kind(table, p), Some(TypeKind::Reference { .. }))
        && value::pointee_of(table, p).is_some_and(|pt| {
            match value::kind(table, table.peeled(pt)) {
                Some(TypeKind::Slice(el)) => elem_matches(*el),
                Some(TypeKind::Array {
                    element: el,
                    length,
                }) if *length > 0 => elem_matches(*el),
                _ => false,
            }
        })
}

/// Fail-closed intra-function check: returns `true` when `val` is statically guaranteed (whenever
/// `count_val > 0`) to evaluate to a non-null plain JS `{ $b, $o }` (or `{ $b, $o, $l }`) slot
/// object for scalar `pointee` with no `$s` byte-scale property and never a numeric address.
///
/// When `exact_elem` is `true`, every matched element type must have the exact peeled `pointee`
/// (rejecting cross-signed `u8`/`i8` or `u32`/`i32` casts) and `OpKind::SliceView` is traced back
/// to its underlying pointer rather than trusted blindly, making fallback elision fail closed.
pub(super) fn is_plain_unscaled_slot_val(
    cx: &JsCx<'_>,
    val: ValueId,
    count_val: ValueId,
    pointee: TypeId,
    exact_elem: bool,
) -> bool {
    let table = cx.table;
    let target_peeled = table.peeled(pointee);
    let elem_matches = |ty: TypeId| -> bool {
        if exact_elem {
            table.peeled(ty) == target_peeled
        } else {
            same_scalar_elem(table, ty, target_peeled)
        }
    };
    let is_plain_slice_or_arr_ref =
        |ty: TypeId| is_plain_slice_or_arr_ref_ty(table, ty, target_peeled, exact_elem);
    let mut cur = val;
    for _ in 0..16 {
        if cx.byte_view(cur).is_some() {
            return false;
        }
        let cur_ty = cx.func.values[cur].ty;
        let Some(op) = cx.def_of(cur) else {
            return is_plain_slice_or_arr_ref(cur_ty);
        };
        match &op.kind {
            OpKind::Copy(u) | OpKind::Move(u) => cur = *u,
            OpKind::Aggregate { ty, fields, .. }
                if table
                    .get(*ty)
                    .and_then(|d| d.js.transparent)
                    .is_some_and(|tf| {
                        fields.get(tf.field.as_usize()).is_some()
                            && table.peeled(*ty)
                                == table.peeled(cx.func.values[fields[tf.field.as_usize()]].ty)
                    }) =>
            {
                let fi = table
                    .get(*ty)
                    .and_then(|d| d.js.transparent)
                    .unwrap()
                    .field
                    .as_usize();
                cur = fields[fi];
            }
            OpKind::Aggregate { ty, fields, .. }
                if fields.len() == 1
                    && table.peeled(*ty) == table.peeled(cx.func.values[fields[0]].ty) =>
            {
                cur = fields[0];
            }
            OpKind::Field { base, field, .. }
                if (*field == 0
                    || table
                        .get(cx.func.values[*base].ty)
                        .and_then(|d| d.js.transparent)
                        .is_some_and(|tf| tf.field.as_u32() == *field))
                    && table.peeled(cur_ty) == table.peeled(cx.func.values[*base].ty) =>
            {
                cur = *base;
            }
            OpKind::Binary {
                op: BinaryOp::Offset,
                l,
                ..
            } => cur = *l,
            OpKind::Intrinsic { name, args, .. }
                if matches!(cx.interns.str(*name), Some("offset" | "arith_offset"))
                    && !args.is_empty() =>
            {
                cur = args[0];
            }
            OpKind::SliceView { ptr, len } => {
                if !exact_elem {
                    let elem_ok =
                        value::pointee_of(table, table.peeled(cur_ty)).is_some_and(|pt| {
                            matches!(
                                value::kind(table, table.peeled(pt)),
                                Some(TypeKind::Slice(el)) if elem_matches(*el)
                            )
                        });
                    if elem_ok
                        && (same_copied_val(cx, *len, count_val)
                            || val_is_slice_len_of(cx, count_val, cur))
                    {
                        return true;
                    }
                }
                cur = *ptr;
            }
            OpKind::Call {
                semantic:
                    mires_object::jir::semantic::CallSemantic::Standard(
                        mires_object::jir::semantic::StandardOperation::NativeVecAsPtr
                        | mires_object::jir::semantic::StandardOperation::NativeVecAsMutPtr
                        | mires_object::jir::semantic::StandardOperation::NativeVecAsSlice
                        | mires_object::jir::semantic::StandardOperation::NativeVecAsMutSlice
                        | mires_object::jir::semantic::StandardOperation::VecAsSlice
                        | mires_object::jir::semantic::StandardOperation::VecAsMutSlice,
                    ),
                args,
                ..
            } => {
                if !super::super::call_receiver_is_native_vec(cx, args) {
                    return false;
                }
                return value::pointee_of(table, table.peeled(cur_ty)).is_some_and(|pt| {
                    match value::kind(table, table.peeled(pt)) {
                        Some(TypeKind::Slice(el)) => elem_matches(*el),
                        _ => elem_matches(pt),
                    }
                });
            }
            OpKind::NativeVec(nv)
                if matches!(
                    nv.action,
                    mires_jir_ssa::repr::NativeVecAction::AsPtr { .. }
                        | mires_jir_ssa::repr::NativeVecAction::AsMutPtr { .. }
                        | mires_jir_ssa::repr::NativeVecAction::AsSlice { .. }
                        | mires_jir_ssa::repr::NativeVecAction::AsMutSlice { .. }
                ) =>
            {
                if matches!(
                    nv.meta.storage,
                    mires_jir_ssa::repr::NativeVecStorage::Zst
                        | mires_jir_ssa::repr::NativeVecStorage::Utf16Str
                ) || (matches!(
                    nv.action,
                    mires_jir_ssa::repr::NativeVecAction::AsSlice { .. }
                ) && cx.utf16_str_enabled()
                    && crate::analysis::utf16_str::is_u16_ty(table, nv.meta.elem_ty))
                {
                    return false;
                }
                return value::pointee_of(table, table.peeled(cur_ty)).is_some_and(|pt| {
                    match value::kind(table, table.peeled(pt)) {
                        Some(TypeKind::Slice(el)) => elem_matches(*el),
                        _ => elem_matches(pt),
                    }
                });
            }
            OpKind::Call {
                semantic:
                    mires_object::jir::semantic::CallSemantic::Standard(
                        mires_object::jir::semantic::StandardOperation::TypedAlloc
                        | mires_object::jir::semantic::StandardOperation::TypedRealloc,
                    ),
                ..
            } => {
                if !cx.heap().is_unregistered_typed_heap() {
                    return false;
                }
                return value::pointee_of(table, table.peeled(cur_ty)).is_some_and(|pt| {
                    elem_matches(pt)
                        && crate::analysis::heap::peeled_typed_array_kind(table, cx.interns, pt)
                            .is_some()
                        && crate::analysis::heap::ta_zero_is_numeric_zero(table, cx.interns, pt)
                });
            }
            OpKind::Call { .. }
            | OpKind::Field { .. }
            | OpKind::CellLoad(_)
            | OpKind::Deref(_)
            | OpKind::Const(_) => {
                return is_plain_slice_or_arr_ref(cur_ty);
            }
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                v,
                from,
                to,
            } => match step_plain_unscaled_cast(cx, *v, *from, *to, target_peeled, exact_elem) {
                PlainSlotStep::Done(res) => return res,
                PlainSlotStep::Chase(next) => cur = next,
            },
            OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                match step_plain_unscaled_view(cx, root, path, target_peeled, exact_elem) {
                    PlainSlotStep::Done(res) => return res,
                    PlainSlotStep::Chase(next) => cur = next,
                }
            }
            _ => return false,
        }
    }
    false
}

enum PlainSlotStep {
    Done(bool),
    Chase(ValueId),
}

fn step_plain_unscaled_cast(
    cx: &JsCx<'_>,
    v: ValueId,
    from: TypeId,
    to: TypeId,
    target_peeled: TypeId,
    exact_elem: bool,
) -> PlainSlotStep {
    let table = cx.table;
    let elem_matches = |ty: TypeId| {
        if exact_elem {
            table.peeled(ty) == target_peeled
        } else {
            same_scalar_elem(table, ty, target_peeled)
        }
    };
    let from_peeled = table.peeled(from);
    let to_peeled = table.peeled(to);
    let (Some(from_pt), Some(to_pt)) = (
        value::pointee_of(table, from_peeled),
        value::pointee_of(table, to_peeled),
    ) else {
        return PlainSlotStep::Done(false);
    };
    let from_pt_peeled = table.peeled(from_pt);
    let to_pt_peeled = table.peeled(to_pt);
    let to_matches = elem_matches(to_pt_peeled)
        || matches!(
            value::kind(table, to_pt_peeled),
            Some(TypeKind::Slice(el2)) if elem_matches(*el2)
        );
    if !to_matches {
        return PlainSlotStep::Done(false);
    }
    let from_is_ref = matches!(
        value::kind(table, from_peeled),
        Some(TypeKind::Reference { .. })
    );
    if from_is_ref
        && cx.byte_view(v).is_none()
        && (!exact_elem
            || !matches!(
                cx.def_of(v).map(|o| &o.kind),
                Some(OpKind::SliceView { .. })
            ))
    {
        match value::kind(table, from_pt_peeled) {
            Some(TypeKind::Slice(el)) if elem_matches(*el) => {
                return PlainSlotStep::Done(true);
            }
            Some(TypeKind::Array {
                element: el,
                length,
            }) if *length > 0 && elem_matches(*el) => {
                return PlainSlotStep::Done(true);
            }
            _ => {}
        }
    }
    let from_matches = match value::kind(table, from_pt_peeled) {
        Some(TypeKind::Slice(el) | TypeKind::Array { element: el, .. }) => elem_matches(*el),
        _ => elem_matches(from_pt_peeled),
    };
    if !from_matches {
        return PlainSlotStep::Done(false);
    }
    PlainSlotStep::Chase(v)
}

fn step_plain_unscaled_view(
    cx: &JsCx<'_>,
    root: &Root,
    path: &[Proj],
    target_peeled: TypeId,
    exact_elem: bool,
) -> PlainSlotStep {
    let table = cx.table;
    let elem_matches = |ty: TypeId| {
        if exact_elem {
            table.peeled(ty) == target_peeled
        } else {
            same_scalar_elem(table, ty, target_peeled)
        }
    };
    match (root, path) {
        (Root::Cell(cell), []) => {
            let cty = cx.func.cells[*cell].ty;
            PlainSlotStep::Done(
                elem_matches(cty)
                    || matches!(
                        value::kind(table, table.peeled(cty)),
                        Some(TypeKind::Array {
                            element: el,
                            length,
                        }) if *length > 0 && elem_matches(*el)
                    ),
            )
        }
        (
            Root::Cell(cell),
            [Proj::Index(_) | Proj::ConstantIndex { .. } | Proj::Subslice { .. }],
        ) => PlainSlotStep::Done(matches!(
            value::kind(table, table.peeled(cx.func.cells[*cell].ty)),
            Some(TypeKind::Array { element: el, .. } | TypeKind::Slice(el)) if elem_matches(*el)
        )),
        (
            Root::Cell(cell),
            [Proj::Deref]
            | [Proj::Deref, Proj::Index(_) | Proj::ConstantIndex { .. } | Proj::Subslice { .. }],
        ) => PlainSlotStep::Done(is_plain_slice_or_arr_ref_ty(
            table,
            cx.func.cells[*cell].ty,
            target_peeled,
            exact_elem,
        )),
        (
            Root::Value(base),
            [Proj::Deref]
            | [Proj::Deref, Proj::Index(_) | Proj::ConstantIndex { .. } | Proj::Subslice { .. }],
        ) => {
            if cx.byte_view(*base).is_some() {
                return PlainSlotStep::Done(false);
            }
            let base_ty = table.peeled(cx.func.values[*base].ty);
            let base_pt_ok =
                value::pointee_of(table, base_ty).is_some_and(|pt| {
                    match value::kind(table, table.peeled(pt)) {
                        Some(TypeKind::Slice(el)) => elem_matches(*el),
                        Some(TypeKind::Array {
                            element: el,
                            length,
                        }) if *length > 0 => elem_matches(*el),
                        _ => false,
                    }
                });
            if !base_pt_ok {
                PlainSlotStep::Done(false)
            } else {
                PlainSlotStep::Chase(*base)
            }
        }
        _ => PlainSlotStep::Done(false),
    }
}
