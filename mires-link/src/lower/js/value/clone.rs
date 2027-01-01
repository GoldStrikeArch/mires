//! Structural deep-clone synthesis and fresh-value elision.

use std::collections::BTreeMap;

use mires_jsast::jsast::{self, BinOp, Expr};
use mires_object::jir::interns::Interns;
use mires_object::jir::types::{
    AdtKind, BoundaryKind, FieldDescriptor, FieldKey, RepresentationCandidate, TypeDescriptor,
    TypeId, TypeKind, TypeTable, VariantDescriptor,
};

use super::classify::{can_omit_zst_struct_fields, field_expr, field_key_name, key_name};
use super::clone_helpers::{
    clone_helper_name, enum_needs_clone_helper_with_policy, enum_payload_needs_deep_or_proto_clone,
    struct_needs_clone_helper_size,
};
use super::enum_repr::{
    err_box_ctor_expr, int_tag_shape, niche_none_expr, tag_literal, uniform_int_tag_pad_expr,
    variant_tag, CompactVariantLayout, IntTagShape, TAG,
};
use super::FlatPlans;

/// Outlining policy for structural deep clones in `clone_expr_with_policy`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ClonePolicy {
    /// `ReleaseSpeed` / default: only outline enums with more than `MAX_CLONED_VARIANTS`
    /// variants so hot inline clones pay zero extra call overhead.
    #[default]
    Speed,
    /// `ReleaseSize`: also outline medium deep-cloning enums (`>= 3` deep-cloning variants) and
    /// large/nested deep-cloning structs so repeated copy sites share one per-type helper.
    Size,
}

/// Shared context threaded through internal structural clone synthesizers.
#[derive(Clone, Copy)]
pub(super) struct CloneCx<'a> {
    pub(super) table: &'a TypeTable,
    pub(super) interns: &'a Interns,
    pub(super) nested_clone: crate::lower::NestedClone,
    pub(super) policy: ClonePolicy,
    pub(super) plans: FlatPlans<'a>,
}

impl CloneCx<'_> {
    fn clone_field(self, field_ty: TypeId, read: Expr) -> Expr {
        if self.table.needs_clone(field_ty) {
            clone_expr_inner(self, field_ty, read)
        } else {
            read
        }
    }
}

/// `Object.assign({}, value)`, a one level copy for a shape this module cannot take apart.
pub(super) fn shallow_clone(value: Expr) -> Expr {
    jsast::call(
        jsast::member(jsast::id("Object"), "assign"),
        vec![jsast::object(vec![]), value],
    )
}

/// A copy of an aggregate value that shares nothing with the original (`value.rs:603-689`).
pub fn clone_expr(table: &TypeTable, interns: &Interns, ty: TypeId, value: Expr) -> Expr {
    clone_expr_with(
        table,
        interns,
        ty,
        value,
        crate::lower::NestedClone::default(),
    )
}

fn soa_clone_cols_expr(layout: &crate::plan::soa_vec::SoaLayout, value: Expr) -> Expr {
    let build = |base: Expr| {
        let entries = layout
            .fields
            .iter()
            .map(|f| {
                (
                    f.col_name.clone(),
                    jsast::method_call(
                        jsast::member(base.clone(), f.col_name.clone()),
                        "slice",
                        vec![],
                    ),
                )
            })
            .collect();
        jsast::object(entries)
    };
    if matches!(value, Expr::Ident(_)) {
        build(value)
    } else {
        jsast::call(
            jsast::arrow(vec![CLONE_PARAM.to_owned()], build(jsast::id(CLONE_PARAM))),
            vec![value],
        )
    }
}

/// Returns `true` when `expr` already evaluates to a freshly allocated (or immutable niche/unit)
/// JavaScript value of `ty` whose nested fields require no further deep cloning, so emitting a
/// second structural clone wrapper around `expr` is a no-op.
fn is_fresh_shallow_value(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    expr: &Expr,
    plans: FlatPlans<'_>,
) -> bool {
    is_fresh_shallow_value_at(table, interns, ty, expr, 0, plans)
}

fn is_fresh_new_array_like(expr: &Expr, allow_ctor: impl Fn(&str) -> bool) -> bool {
    match expr {
        Expr::New(callee, args) => {
            let Expr::Ident(ctor) = callee.as_ref() else {
                return false;
            };
            if !allow_ctor(ctor) {
                return false;
            }
            match args.as_slice() {
                [] => ctor == "Array",
                [arg] => matches!(arg.as_value(), Some(Expr::Num(_) | Expr::Array(_))),
                _ => false,
            }
        }
        Expr::Call(callee, _) => match callee.as_ref() {
            Expr::Member(recv, method) if method == "fill" => {
                is_fresh_new_array_like(recv, allow_ctor)
            }
            Expr::Member(_, method) if method == "slice" => true,
            _ => false,
        },
        _ => false,
    }
}

fn stmts_always_exit(stmts: &[jsast::Stmt], depth: u8) -> bool {
    if depth >= 8 {
        return false;
    }
    stmts.iter().any(|stmt| match stmt {
        jsast::Stmt::Return(_) | jsast::Stmt::Throw(_) => true,
        jsast::Stmt::If(_, then_b, Some(else_b)) => {
            stmts_always_exit(then_b, depth + 1) && stmts_always_exit(else_b, depth + 1)
        }
        jsast::Stmt::TryCatch { body, handler, .. } => {
            stmts_always_exit(body, depth + 1) && stmts_always_exit(handler, depth + 1)
        }
        jsast::Stmt::Block(inner) => stmts_always_exit(inner, depth + 1),
        jsast::Stmt::ExprStmt(_)
        | jsast::Stmt::Let(_, _)
        | jsast::Stmt::Lets(_)
        | jsast::Stmt::Const(_, _)
        | jsast::Stmt::If(_, _, None)
        | jsast::Stmt::Switch(_, _)
        | jsast::Stmt::Labeled(_, _)
        | jsast::Stmt::LoopForever(_)
        | jsast::Stmt::While(_, _)
        | jsast::Stmt::Continue(_)
        | jsast::Stmt::Break(_)
        | jsast::Stmt::FunctionDecl { .. }
        | jsast::Stmt::Import { .. }
        | jsast::Stmt::Comment(_)
        | jsast::Stmt::Loc(_) => false,
    })
}

fn is_fresh_shallow_arrow_body(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    body: &jsast::ArrowBody,
    depth: u8,
    plans: FlatPlans<'_>,
) -> bool {
    match body {
        jsast::ArrowBody::Expr(inner) => {
            is_fresh_shallow_value_at(table, interns, ty, inner, depth, plans)
        }
        jsast::ArrowBody::Block(stmts) => {
            if !stmts_always_exit(stmts, 0) {
                return false;
            }
            let mut saw_return = false;
            let mut stack: Vec<&jsast::Stmt> = stmts.iter().collect();
            while let Some(stmt) = stack.pop() {
                match stmt {
                    jsast::Stmt::Return(Some(ret_expr)) => {
                        if !is_fresh_shallow_value_at(table, interns, ty, ret_expr, depth, plans) {
                            return false;
                        }
                        saw_return = true;
                    }
                    jsast::Stmt::Return(None) => return false,
                    jsast::Stmt::If(_, then_b, else_b) => {
                        stack.extend(then_b.iter());
                        if let Some(eb) = else_b {
                            stack.extend(eb.iter());
                        }
                    }
                    jsast::Stmt::Switch(_, cases) => {
                        for c in cases {
                            stack.extend(c.body().iter());
                        }
                    }
                    jsast::Stmt::Labeled(_, inner) => stack.push(inner),
                    jsast::Stmt::LoopForever(body)
                    | jsast::Stmt::While(_, body)
                    | jsast::Stmt::Block(body) => stack.extend(body.iter()),
                    jsast::Stmt::TryCatch { body, handler, .. } => {
                        stack.extend(body.iter());
                        stack.extend(handler.iter());
                    }
                    jsast::Stmt::FunctionDecl { .. }
                    | jsast::Stmt::ExprStmt(_)
                    | jsast::Stmt::Let(_, _)
                    | jsast::Stmt::Lets(_)
                    | jsast::Stmt::Const(_, _)
                    | jsast::Stmt::Continue(_)
                    | jsast::Stmt::Break(_)
                    | jsast::Stmt::Throw(_)
                    | jsast::Stmt::Import { .. }
                    | jsast::Stmt::Comment(_)
                    | jsast::Stmt::Loc(_) => {}
                }
            }
            saw_return
        }
    }
}

fn is_fresh_shallow_value_at(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    expr: &Expr,
    depth: u8,
    plans: FlatPlans<'_>,
) -> bool {
    if depth >= 6 {
        return false;
    }
    if let Expr::Seq(items) = expr {
        return items.last().is_some_and(|last| {
            is_fresh_shallow_value_at(table, interns, ty, last, depth + 1, plans)
        });
    }
    if let Expr::Call(callee, _) = expr {
        if let Expr::Arrow(_, body) = callee.as_ref() {
            return is_fresh_shallow_arrow_body(table, interns, ty, body, depth + 1, plans);
        }
    }
    let peeled = table.peeled(ty);
    if peeled != ty {
        if !table.needs_clone(peeled) {
            return true;
        }
        if table.crosses_transparent_union(ty) && matches!(expr, Expr::Undefined) {
            return true;
        }
        return is_fresh_shallow_value_at(table, interns, peeled, expr, depth + 1, plans);
    }
    if !table.needs_clone(ty) {
        return true;
    }
    let flat_ta_ctor =
        if super::super::byte_layout_union::byte_layout_union_size_table(table, peeled).is_some() {
            Some("Uint8Array")
        } else if let Some(layout) = plans.pod_flat.and_then(|p| p.get(table, peeled)) {
            Some(layout.elem.ta_ctor())
        } else if plans
            .flat_i64_array
            .and_then(|p| p.info(table, peeled))
            .is_some()
        {
            Some("Int32Array")
        } else {
            None
        };
    if let Some(expected_ctor) = flat_ta_ctor {
        return match expr {
            Expr::Cond(_, t, e) => {
                is_fresh_shallow_value_at(table, interns, ty, t, depth + 1, plans)
                    && is_fresh_shallow_value_at(table, interns, ty, e, depth + 1, plans)
            }
            _ => is_fresh_new_array_like(expr, |ctor| ctor == expected_ctor),
        };
    }
    if plans.soa_array_layout(table, peeled).is_some() {
        return false;
    }
    if let Some(entry) = plans.flat_fields.and_then(|p| p.get(table, peeled)) {
        use crate::plan::flat_fields::FlatStructField;
        let all_shallow = match entry {
            crate::plan::flat_fields::FlatFieldsEntry::StandaloneArray(arr) => {
                !table.needs_clone(arr.elem_ty)
            }
            crate::plan::flat_fields::FlatFieldsEntry::FlattenedStruct(st) => {
                st.fields.iter().all(|f| match f {
                    FlatStructField::Zst | FlatStructField::UnboxedString { .. } => true,
                    FlatStructField::Direct { ty, .. } => !table.needs_clone(*ty),
                    FlatStructField::FlatArray { elem_ty, .. } => !table.needs_clone(*elem_ty),
                    FlatStructField::FlatStruct { leaves, .. } => {
                        leaves.iter().all(|l| !table.needs_clone(l.ty))
                    }
                })
            }
        };
        if !all_shallow {
            return false;
        }
        return match expr {
            Expr::Object(_) => true,
            Expr::Cond(_, t, e) => {
                is_fresh_shallow_value_at(table, interns, ty, t, depth + 1, plans)
                    && is_fresh_shallow_value_at(table, interns, ty, e, depth + 1, plans)
            }
            _ => false,
        };
    }
    let Some(descriptor) = table.get(ty) else {
        return false;
    };
    match &descriptor.kind {
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } if descriptor.candidate() == RepresentationCandidate::None => {
            let all_shallow_plain = fields.iter().all(|field| {
                !table.needs_clone(field.ty)
                    && key_name(interns, field.key).as_deref() != Some("__proto__")
            });
            if !all_shallow_plain {
                return false;
            }
            match expr {
                Expr::Object(_) => true,
                Expr::Cond(_, t, e) => {
                    is_fresh_shallow_value_at(table, interns, ty, t, depth + 1, plans)
                        && is_fresh_shallow_value_at(table, interns, ty, e, depth + 1, plans)
                }
                _ => false,
            }
        }
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } => {
            if let Some(repr) = table.enum_repr(ty) {
                if repr.tagged_int().is_some() {
                    return true;
                }
                if let Some((_, some_variant, some_field)) = repr.niche_variants() {
                    let Some(payload_ty) = variants
                        .get(some_variant)
                        .and_then(|v| v.fields.get(some_field))
                        .map(|f| f.ty)
                    else {
                        return false;
                    };
                    let Some(none_expr) = niche_none_expr(table, repr) else {
                        return false;
                    };
                    if expr == &none_expr {
                        return true;
                    }
                    if let Expr::Cond(_, t, e) = expr {
                        return is_fresh_shallow_value_at(table, interns, ty, t, depth + 1, plans)
                            && is_fresh_shallow_value_at(table, interns, ty, e, depth + 1, plans);
                    }
                    return is_fresh_shallow_value_at(
                        table,
                        interns,
                        payload_ty,
                        expr,
                        depth + 1,
                        plans,
                    );
                }
                if let Some((ok_variant, ok_field, err_variant, err_field)) =
                    repr.err_box_variants()
                {
                    let Some(ok_ty) = variants
                        .get(ok_variant)
                        .and_then(|v| v.fields.get(ok_field))
                        .map(|f| f.ty)
                    else {
                        return false;
                    };
                    let Some(err_ty) = variants
                        .get(err_variant)
                        .and_then(|v| v.fields.get(err_field))
                        .map(|f| f.ty)
                    else {
                        return false;
                    };
                    if let Expr::Cond(_, t, e) = expr {
                        return is_fresh_shallow_value_at(table, interns, ty, t, depth + 1, plans)
                            && is_fresh_shallow_value_at(table, interns, ty, e, depth + 1, plans);
                    }
                    if let Expr::New(callee, args) = expr {
                        if let Some(ctor) = table.err_box_ctor() {
                            if matches!(callee.as_ref(), Expr::Ident(id) if id == ctor)
                                && args.len() == 1
                            {
                                return !table.needs_clone(err_ty);
                            }
                        }
                    }
                    return !table.needs_clone(ok_ty)
                        && is_fresh_shallow_value_at(
                            table,
                            interns,
                            ok_ty,
                            expr,
                            depth + 1,
                            plans,
                        );
                }
                if let Some(tu) = repr.typeof_union() {
                    return is_fresh_typeof_union_value_at(
                        table,
                        interns,
                        ty,
                        variants.as_slice(),
                        tu,
                        expr,
                        depth,
                        plans,
                    );
                }
            }
            if enum_payload_needs_deep_or_proto_clone(table, interns, variants.as_slice()) {
                return false;
            }
            let uniform_len = match int_tag_shape(table, interns, peeled) {
                Some(IntTagShape::Uniform(k)) => Some(1 + k.len()),
                Some(IntTagShape::CompactPerVariant { .. }) | None => None,
            };
            match expr {
                Expr::Object(entries) => uniform_len.is_none_or(|n| entries.len() == n),
                Expr::Cond(_, t, e) => {
                    is_fresh_shallow_value_at(table, interns, ty, t, depth + 1, plans)
                        && is_fresh_shallow_value_at(table, interns, ty, e, depth + 1, plans)
                }
                _ => false,
            }
        }
        TypeKind::Tuple(_) | TypeKind::Closure { .. } => {
            let all_shallow = descriptor
                .js
                .positional_fields()
                .iter()
                .all(|field| !table.needs_clone(field.ty));
            if !all_shallow {
                return false;
            }
            match expr {
                Expr::Array(_) => true,
                Expr::Cond(_, t, e) => {
                    is_fresh_shallow_value_at(table, interns, ty, t, depth + 1, plans)
                        && is_fresh_shallow_value_at(table, interns, ty, e, depth + 1, plans)
                }
                _ => false,
            }
        }
        TypeKind::Array { element, .. } => {
            if table.needs_clone(*element) {
                return false;
            }
            match expr {
                Expr::Array(_) => true,
                Expr::Cond(_, t, e) => {
                    is_fresh_shallow_value_at(table, interns, ty, t, depth + 1, plans)
                        && is_fresh_shallow_value_at(table, interns, ty, e, depth + 1, plans)
                }
                _ => is_fresh_new_array_like(expr, |ctor| {
                    ctor == "Array"
                        || super::super::ast_util::TypedArrayKind::from_ctor_name(ctor).is_some()
                }),
            }
        }
        _ => false,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal recursive helper sharing is_fresh_shallow_value_at's context"
)]
fn is_fresh_typeof_union_value_at(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    variants: &[mires_object::jir::types::VariantDescriptor],
    tu: mires_object::jir::types::TypeofUnionRepr,
    expr: &Expr,
    depth: u8,
    plans: FlatPlans<'_>,
) -> bool {
    if let Expr::Cond(_, t, e) = expr {
        return is_fresh_shallow_value_at(table, interns, ty, t, depth + 1, plans)
            && is_fresh_shallow_value_at(table, interns, ty, e, depth + 1, plans);
    }
    let Some((obj_v, obj_f)) = tu.object_variant() else {
        return true;
    };
    let Some(obj_ty) = variants
        .get(obj_v.as_u32() as usize)
        .and_then(|v| v.fields.get(obj_f))
        .map(|f| f.ty)
    else {
        return false;
    };
    if !table.needs_clone(obj_ty)
        || matches!(
            expr,
            Expr::Null | Expr::Bool(_) | Expr::Num(_) | Expr::Str(_)
        )
    {
        return true;
    }
    is_fresh_shallow_value_at(table, interns, obj_ty, expr, depth + 1, plans)
}

/// Like [`clone_expr_with_pod_flat`], also recognizing [`crate::plan::flat_i64_array::FlatI64ArrayPlan`]
/// interleaved `Int32Array(2 * N)` arrays (cloned via `.slice()`).
pub(in crate::lower::js) fn clone_expr_with_flat_plans(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    value: Expr,
    nested_clone: crate::lower::NestedClone,
    policy: ClonePolicy,
    plans: FlatPlans<'_>,
) -> Expr {
    clone_expr_inner(
        CloneCx {
            table,
            interns,
            nested_clone,
            policy,
            plans,
        },
        ty,
        value,
    )
}

/// Like [`clone_expr`], guarding `Vec`/`String` struct fields against native carriers when
/// `nested_clone` indicates this function may hold nested `NativeVec`/`SliceView` or native
/// `String` carriers inside an aggregate, and cloning [`crate::plan::pod_flat::PodFlatPlan`]
/// structs/tuples via `.slice()`.
pub fn clone_expr_with_pod_flat(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    value: Expr,
    nested_clone: crate::lower::NestedClone,
    policy: ClonePolicy,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
) -> Expr {
    clone_expr_inner(
        CloneCx {
            table,
            interns,
            nested_clone,
            policy,
            plans: FlatPlans {
                pod_flat,
                flat_i64_array: None,
                flat_fields: None,
                split_i64_fields: None,
                soa: None,
                native_map_iters: None,
                committed_collections: None,
                heap: None,
                string_capacity_observed: None,
            },
        },
        ty,
        value,
    )
}

fn clone_expr_inner(cx: CloneCx<'_>, ty: TypeId, value: Expr) -> Expr {
    let CloneCx {
        table,
        interns,
        nested_clone,
        policy,
        plans,
    } = cx;
    if is_fresh_shallow_value(table, interns, ty, &value, plans) {
        return value;
    }
    let peeled = table.peeled(ty);
    if peeled != ty {
        if !table.needs_clone(peeled) {
            return value;
        }
        let copy = clone_expr_inner(cx, peeled, value.clone());
        if !table.crosses_transparent_union(ty) {
            return copy;
        }
        return jsast::cond(
            jsast::binary(BinOp::StrictNe, value, jsast::undefined()),
            copy,
            jsast::undefined(),
        );
    }
    if super::super::byte_layout_union::byte_layout_union_size_table(table, peeled).is_some()
        || plans.pod_flat.and_then(|p| p.get(table, peeled)).is_some()
        || plans
            .flat_i64_array
            .and_then(|p| p.info(table, peeled))
            .is_some()
    {
        return jsast::method_call(value, "slice", vec![]);
    }
    if let Some((layout, _)) = plans.soa_array_layout(table, peeled) {
        return soa_clone_cols_expr(layout, value);
    }
    if let Some(arr) = plans
        .flat_fields
        .and_then(|p| p.standalone_array(table, peeled))
    {
        return clone_once(value, "$cf", |src| {
            let entries = arr
                .keys
                .iter()
                .map(|k| {
                    let read = jsast::member(src.clone(), k.clone());
                    (k.clone(), cx.clone_field(arr.elem_ty, read))
                })
                .collect();
            jsast::object(entries)
        });
    }
    let Some(descriptor) = table.get(ty) else {
        return shallow_clone(value);
    };
    match &descriptor.kind {
        TypeKind::Adt {
            kind: kind @ (AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. }),
            ..
        } => {
            let is_union = matches!(kind, AdtKind::Union { .. });
            if !is_union
                && policy == ClonePolicy::Size
                && struct_needs_clone_helper_size(table, interns, ty)
            {
                let helper = clone_helper_name(ty, nested_clone, policy);
                return jsast::call(jsast::id(helper), vec![value]);
            }
            clone_struct_inline(cx, ty, descriptor, fields.as_slice(), is_union, value)
        }
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } => {
            if let Some(repr) = table.enum_repr(ty) {
                if repr.tagged_int().is_some() {
                    return value;
                }
                if let Some((_, some_variant, some_field)) = repr.niche_variants() {
                    if let Some(payload_ty) = variants
                        .get(some_variant)
                        .and_then(|v| v.fields.get(some_field))
                        .map(|f| f.ty)
                    {
                        if !table.needs_clone(payload_ty) {
                            return value;
                        }
                        if let Some(none_expr) = niche_none_expr(table, repr) {
                            return clone_once(value, "$co", |v| {
                                jsast::cond(
                                    jsast::binary(BinOp::StrictNe, v.clone(), none_expr.clone()),
                                    clone_expr_inner(cx, payload_ty, v),
                                    none_expr,
                                )
                            });
                        }
                    }
                }
                if let Some((ok_variant, ok_field, err_variant, err_field)) =
                    repr.err_box_variants()
                {
                    if let (Some(ok_ty), Some(err_ty), Some(ctor)) = (
                        variants
                            .get(ok_variant)
                            .and_then(|v| v.fields.get(ok_field))
                            .map(|f| f.ty),
                        variants
                            .get(err_variant)
                            .and_then(|v| v.fields.get(err_field))
                            .map(|f| f.ty),
                        err_box_ctor_expr(table),
                    ) {
                        return clone_once(value, "$ce", |v| {
                            let err_read = jsast::member(v.clone(), "_0");
                            let err_cloned = cx.clone_field(err_ty, err_read);
                            let ok_cloned = cx.clone_field(ok_ty, v.clone());
                            jsast::cond(
                                jsast::binary(BinOp::Instanceof, v, ctor.clone()),
                                jsast::new(ctor, vec![err_cloned]),
                                ok_cloned,
                            )
                        });
                    }
                }
                if let Some(tu) = repr.typeof_union() {
                    let Some((obj_v, obj_f)) = tu.object_variant() else {
                        return value;
                    };
                    let Some(obj_ty) = variants
                        .get(obj_v)
                        .and_then(|v| v.fields.get(obj_f))
                        .map(|f| f.ty)
                    else {
                        return value;
                    };
                    if !table.needs_clone(obj_ty) {
                        return value;
                    }
                    return clone_once(value, "$ct", |v| {
                        let is_obj = super::enum_repr::typeof_tag_test_with_null(
                            tu.has_null(),
                            mires_object::jir::types::TypeofTag::Object,
                            v.clone(),
                            false,
                        );
                        jsast::cond(is_obj, clone_expr_inner(cx, obj_ty, v.clone()), v)
                    });
                }
            }
            clone_enum(cx, peeled, variants.as_slice(), value)
        }
        TypeKind::Tuple(_) | TypeKind::Closure { .. } => jsast::array(
            descriptor
                .js
                .positional_fields()
                .iter()
                .enumerate()
                .map(|(i, field)| {
                    cx.clone_field(field.ty, jsast::index(value.clone(), jsast::num(i as f64)))
                })
                .collect(),
        ),
        TypeKind::Array { element, .. } if table.needs_clone(*element) => jsast::method_call(
            value,
            "map",
            vec![jsast::arrow(
                vec![CLONE_PARAM.to_string()],
                clone_expr_inner(cx, *element, jsast::id(CLONE_PARAM)),
            )],
        ),
        TypeKind::Array { .. } => jsast::method_call(value, "slice", vec![]),
        _ => shallow_clone(value),
    }
}

pub fn clone_expr_with(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    value: Expr,
    nested_clone: crate::lower::NestedClone,
) -> Expr {
    clone_expr_with_pod_flat(
        table,
        interns,
        ty,
        value,
        nested_clone,
        ClonePolicy::Speed,
        None,
    )
}

/// Like [`clone_expr_with`], parameterized by [`ClonePolicy`] so `ReleaseSize` can outline
/// repeated medium-enum and large/nested-struct deep clones into shared per-type helpers while
/// keeping `ReleaseSpeed` inline thresholds unchanged.
#[cfg(test)]
pub fn clone_expr_with_policy(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    value: Expr,
    nested_clone: crate::lower::NestedClone,
    policy: ClonePolicy,
) -> Expr {
    clone_expr_with_pod_flat(table, interns, ty, value, nested_clone, policy, None)
}

/// Whether a global `Vec<T, Global>` can ever lower as a bare JS `Array` (`bare_arr_vec_types`)
/// rather than a `{ buf, len }` wrapper.
///
/// Mirrors `analysis/heap/containers.rs::bare_eligible_vec_ty` minus `SoaVec`: ZST `Vec`s,
/// `SoaVec`s, and non-`i32`/`u32` TypedArray `Vec`s (`Vec<u8>`, `Vec<i8>`, `Vec<u16>`, `Vec<i16>`,
/// `Vec<f32>`, `Vec<f64>`, primitive enums) can never be bare arrays, so shallow moves skip the
/// runtime `Array.isArray(v)` check.
fn vec_can_be_bare_arr(
    table: &TypeTable,
    interns: &Interns,
    peeled_ty: TypeId,
    plans: FlatPlans<'_>,
) -> bool {
    let Some(elem) = crate::analysis::heap::global_vec_elem_ty(table, peeled_ty) else {
        return false;
    };
    if plans.soa.is_some_and(|soa| soa.get(table, elem).is_some()) {
        return false;
    }
    let Some(elem_desc) = table.get(elem) else {
        return true;
    };
    if elem_desc.layout.is_zst() {
        return false;
    }
    let Some(vec_desc) = table.get(peeled_ty) else {
        return true;
    };
    if vec_desc.boundary() != mires_object::jir::types::PinnedBoundary::None
        || !matches!(
            vec_desc.boundary_kind(),
            mires_object::jir::types::BoundaryKind::None
                | mires_object::jir::types::BoundaryKind::Vec
        )
        || vec_desc.js.crosses_transparent_union
    {
        return false;
    }
    if crate::analysis::heap::native_vec_ta_kind(table, interns, elem).is_none() {
        return true;
    }
    let Some((kind, bytes)) = crate::analysis::heap::peeled_typed_array_kind(table, interns, elem)
    else {
        return false;
    };
    if bytes != 4 || (kind != 4 && kind != 5) {
        return false;
    }
    matches!(
        table.get(table.peeled(elem)).map(|d| &d.kind),
        Some(TypeKind::Integer {
            width: mires_object::jir::types::IntWidth::W32,
            ..
        })
    )
}

/// Returns `true` when `expr` is a pure side-effect-free local identifier or short static
/// property chain rooted at a local identifier (e.g. `c`, `c.data`, `c.extended.ctrl`).
fn is_pure_ident_member_chain(expr: &Expr, max_depth: u8) -> bool {
    match expr {
        Expr::Ident(_) => true,
        Expr::Member(base, _) if max_depth > 0 => is_pure_ident_member_chain(base, max_depth - 1),
        _ => false,
    }
}

fn clone_vec_boxed_expr(value: Expr) -> Expr {
    if is_pure_ident_member_chain(&value, 3) {
        jsast::object_of(vec![
            ("buf", jsast::member(value.clone(), "buf")),
            ("len", jsast::member(value, "len")),
        ])
    } else {
        clone_once(value, "$cv", |v| {
            jsast::object_of(vec![
                ("buf", jsast::member(v.clone(), "buf")),
                ("len", jsast::member(v, "len")),
            ])
        })
    }
}

fn clone_native_vec_inline(
    table: &TypeTable,
    interns: &Interns,
    peeled_ty: TypeId,
    plans: FlatPlans<'_>,
    value: Expr,
) -> Expr {
    if matches!(value, Expr::Array(_)) {
        return value;
    }
    if let Some(heap) = plans.heap.filter(|h| h.native_vec_enabled()) {
        // Authoritative post-Phase-O `VecTier`: enforces `Soa` > `bare` precedence identically to
        // `zero.rs`, `ops.rs`, and `call/native_vec.rs`.
        return match crate::plan::vec_repr::VecTier::resolve(table, heap, plans.soa, peeled_ty) {
            crate::plan::vec_repr::VecTier::Native { bare: true, .. } => value,
            crate::plan::vec_repr::VecTier::Soa { .. }
            | crate::plan::vec_repr::VecTier::Native { bare: false, .. }
            | crate::plan::vec_repr::VecTier::Baseline => clone_vec_boxed_expr(value),
        };
    }
    let is_soa = plans.soa.is_some_and(|soa| {
        crate::analysis::heap::global_vec_elem_ty(table, peeled_ty)
            .is_some_and(|e| soa.get(table, e).is_some())
    });
    if is_soa || !vec_can_be_bare_arr(table, interns, peeled_ty, plans) {
        clone_vec_boxed_expr(value)
    } else {
        clone_once(value, "$cv", |v| {
            jsast::cond(
                jsast::method_call(jsast::id("Array"), "isArray", vec![v.clone()]),
                v.clone(),
                jsast::object_of(vec![
                    ("buf", jsast::member(v.clone(), "buf")),
                    ("len", jsast::member(v, "len")),
                ]),
            )
        })
    }
}

pub(super) fn clone_struct_inline(
    cx: CloneCx<'_>,
    ty: TypeId,
    descriptor: &TypeDescriptor,
    fields: &[FieldDescriptor],
    is_union: bool,
    value: Expr,
) -> Expr {
    let CloneCx {
        table,
        interns,
        nested_clone,
        plans,
        ..
    } = cx;
    let omit_zst = !is_union && can_omit_zst_struct_fields(table, interns, ty);
    let clone_field = |field_ty: TypeId, read: Expr| cx.clone_field(field_ty, read);
    let peeled_ty = table.peeled(ty);
    if !is_union {
        if let Some(st) = plans
            .flat_fields
            .and_then(|p| p.struct_layout(table, peeled_ty))
        {
            use crate::plan::flat_fields::FlatStructField;
            return clone_once(value, "$cf", |src| {
                let mut entries = Vec::with_capacity(st.total_js_keys);
                for f in &st.fields {
                    match f {
                        FlatStructField::Zst => {}
                        FlatStructField::Direct { key, ty } => {
                            let read = jsast::member(src.clone(), key.clone());
                            entries.push((key.clone(), cx.clone_field(*ty, read)));
                        }
                        FlatStructField::UnboxedString { key, .. } => {
                            entries.push((key.clone(), jsast::member(src.clone(), key.clone())));
                        }
                        FlatStructField::FlatArray { keys, elem_ty, .. } => {
                            for k in keys {
                                let read = jsast::member(src.clone(), k.clone());
                                entries.push((k.clone(), cx.clone_field(*elem_ty, read)));
                            }
                        }
                        FlatStructField::FlatStruct { leaves, .. } => {
                            for leaf in leaves {
                                let read = jsast::member(src.clone(), leaf.full_key.clone());
                                entries
                                    .push((leaf.full_key.clone(), cx.clone_field(leaf.ty, read)));
                            }
                        }
                    }
                }
                jsast::object(entries)
            });
        }
    }
    let struct_clone = |src: Expr| {
        let mut entries = Vec::with_capacity(fields.len());
        for (fi, field) in fields.iter().enumerate() {
            if omit_zst && table.is_zst(field.ty) {
                continue;
            }
            let key = key_name(interns, field.key).unwrap_or_default();
            if !is_union && plans.is_split_i64_field(peeled_ty, fi as u32) {
                let (k_lo, k_hi) = crate::plan::smi_fields::split_i64_field_keys(&key);
                entries.push((k_lo.clone(), jsast::member(src.clone(), k_lo)));
                entries.push((k_hi.clone(), jsast::member(src.clone(), k_hi)));
                continue;
            }
            let field_read = jsast::member(src.clone(), key.clone());
            let read = if is_union && table.needs_clone(field.ty) {
                // Only one union field is active at runtime; inactive fields are
                // `undefined` and must not invoke `.slice()` / field clones.
                clone_once(field_read, "$cu", |v| {
                    jsast::cond(
                        jsast::binary(BinOp::StrictNe, v.clone(), jsast::undefined()),
                        clone_field(field.ty, v),
                        jsast::undefined(),
                    )
                })
            } else {
                clone_field(field.ty, field_read)
            };
            entries.push((key, read));
        }
        jsast::object(entries)
    };
    // A struct/enum containing a Vec or String field may carry a native carrier
    // (`NativeVec`, `SliceView`, `HostString`, `StringBuilder`) at runtime when cloned
    // via `OpKind::Copy` (e.g. `Result::branch`, `Option::take`, `mem::replace`). Only
    // emit the native-shape guard in functions that actually carry nested native carriers.
    match descriptor.candidate() {
        RepresentationCandidate::Vec
            if nested_clone.native_vec
                && descriptor.allocator()
                    == mires_object::jir::types::AllocatorIdentity::Global =>
        {
            clone_native_vec_inline(table, interns, peeled_ty, plans, value)
        }
        RepresentationCandidate::String if nested_clone.native_string => {
            if plans.string_capacity_observed.unwrap_or(true) {
                clone_once(value, "$cs", |v| {
                    jsast::object_of(vec![
                        ("s", jsast::member(v.clone(), "s")),
                        ("cap", jsast::member(v, "cap")),
                    ])
                })
            } else {
                jsast::object_of(vec![("s", jsast::member(value, "s"))])
            }
        }
        RepresentationCandidate::BTreeMap if nested_clone.map => {
            if let Some(committed) = plans.committed_collections {
                if committed.contains_key(&peeled_ty) {
                    value
                } else {
                    struct_clone(value)
                }
            } else {
                clone_once(value, "$cm", |v| {
                    jsast::cond(
                        jsast::binary(
                            BinOp::StrictNe,
                            jsast::member(v.clone(), "size"),
                            jsast::undefined(),
                        ),
                        v.clone(),
                        struct_clone(v),
                    )
                })
            }
        }
        RepresentationCandidate::Rc | RepresentationCandidate::Arc
            if nested_clone.rc_cell
                && descriptor.allocator()
                    == mires_object::jir::types::AllocatorIdentity::Global =>
        {
            clone_once(value, "$cr", |v| {
                jsast::object_of(vec![("ptr", jsast::member(v, "ptr"))])
            })
        }
        RepresentationCandidate::RefCell
        | RepresentationCandidate::Mutex
        | RepresentationCandidate::RwLock
            if nested_clone.rc_cell =>
        {
            let (flag_key, payload_key) = match descriptor.candidate() {
                RepresentationCandidate::RefCell => ("borrow", "value"),
                RepresentationCandidate::Mutex => ("locked", "data"),
                RepresentationCandidate::RwLock => ("state", "data"),
                _ => unreachable!(),
            };
            let val_ty = fields
                .iter()
                .find(|f| key_name(interns, f.key).as_deref() == Some(payload_key))
                .map(|f| f.ty);
            if let Some(val_ty) = val_ty {
                clone_once(value, "$cc", |v| {
                    jsast::cond(
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::member(v.clone(), flag_key),
                            jsast::undefined(),
                        ),
                        jsast::object_of(vec![(
                            "value",
                            clone_field(val_ty, jsast::member(v.clone(), "value")),
                        )]),
                        struct_clone(v),
                    )
                })
            } else {
                struct_clone(value)
            }
        }
        RepresentationCandidate::RefCellRef
        | RepresentationCandidate::RefCellRefMut
        | RepresentationCandidate::MutexGuard
        | RepresentationCandidate::RwLockReadGuard
        | RepresentationCandidate::RwLockWriteGuard
            if nested_clone.rc_cell =>
        {
            let flag_key = match descriptor.candidate() {
                RepresentationCandidate::RefCellRef | RepresentationCandidate::RefCellRefMut => {
                    "borrow"
                }
                _ => "lock",
            };
            clone_once(value, "$cg", |v| {
                jsast::cond(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(v.clone(), flag_key),
                        jsast::undefined(),
                    ),
                    v.clone(),
                    struct_clone(v),
                )
            })
        }
        _ if nested_clone.map
            && plans
                .native_map_iters
                .is_some_and(|iters| iters.contains(&peeled_ty)) =>
        {
            shallow_clone(value)
        }
        _ if nested_clone.map
            && matches!(
                descriptor.boundary_kind(),
                BoundaryKind::StdHashMap | BoundaryKind::StdHashSet | BoundaryKind::HostHashMap
            ) =>
        {
            if let Some(committed) = plans.committed_collections {
                if committed.contains_key(&peeled_ty) {
                    value
                } else {
                    struct_clone(value)
                }
            } else {
                clone_once(value, "$cm", |v| {
                    jsast::cond(
                        jsast::binary(
                            BinOp::Or,
                            jsast::binary(
                                BinOp::StrictNe,
                                jsast::member(v.clone(), "size"),
                                jsast::undefined(),
                            ),
                            jsast::binary(
                                BinOp::StrictNe,
                                jsast::member(v.clone(), "c"),
                                jsast::undefined(),
                            ),
                        ),
                        v.clone(),
                        struct_clone(v),
                    )
                })
            }
        }
        _ => struct_clone(value),
    }
}

/// Evaluates `value` once when `build` references it multiple times.
fn clone_once(value: Expr, param: &str, build: impl FnOnce(Expr) -> Expr) -> Expr {
    if matches!(&value, Expr::Ident(_)) {
        build(value)
    } else {
        jsast::call(
            jsast::arrow(vec![param.to_owned()], build(jsast::id(param))),
            vec![value],
        )
    }
}

/// The parameter of the clone arrow (`value.rs`, `ptr.rs`): `$`-prefixed so it cannot shadow a
/// local.
pub const CLONE_PARAM: &str = "$e";

pub(super) fn uniform_shallow_clone_object(src: Expr, union_keys: &[String]) -> Expr {
    let mut entries = Vec::with_capacity(1 + union_keys.len());
    entries.push((TAG.to_string(), jsast::member(src.clone(), TAG)));
    for key in union_keys {
        entries.push((key.clone(), jsast::member(src.clone(), key.clone())));
    }
    jsast::object(entries)
}

pub(super) fn uniform_variant_clone_object(
    cx: CloneCx<'_>,
    peeled_ty: TypeId,
    src: Expr,
    tag: Expr,
    variant: &VariantDescriptor,
    union_keys: &[String],
) -> Expr {
    let CloneCx { table, interns, .. } = cx;
    let mut by_key: BTreeMap<String, Expr> = BTreeMap::new();
    for field in &variant.fields {
        if table.is_zst(field.ty) || matches!(field.key, FieldKey::Transparent) {
            continue;
        }
        let Some(key) = key_name(interns, field.key) else {
            continue;
        };
        let read = cx.clone_field(field.ty, jsast::member(src.clone(), key.clone()));
        by_key.insert(key, read);
    }
    let mut entries = Vec::with_capacity(1 + union_keys.len());
    entries.push((TAG.to_string(), tag));
    for uk in union_keys {
        let val = by_key
            .remove(uk)
            .unwrap_or_else(|| uniform_int_tag_pad_expr(table, interns, peeled_ty, uk));
        entries.push((uk.clone(), val));
    }
    jsast::object(entries)
}

pub(super) fn compact_variant_clone_object(
    cx: CloneCx<'_>,
    src: Expr,
    tag: Expr,
    layout: &CompactVariantLayout,
) -> Expr {
    let mut entries = Vec::with_capacity(1 + layout.keys.len());
    entries.push((TAG.to_string(), tag));
    for (key, field_ty) in &layout.keys {
        let read = cx.clone_field(*field_ty, jsast::member(src.clone(), key.clone()));
        entries.push((key.clone(), read));
    }
    jsast::object(entries)
}

/// A copy of an enum value: `TAG === "A" ? { TAG: "A", _0: ... } : ...` (`value.rs:700-758`),
/// or a call to a deduplicated per-type deep-clone helper when `policy` outlines the enum.
fn clone_enum(cx: CloneCx<'_>, ty: TypeId, variants: &[VariantDescriptor], value: Expr) -> Expr {
    let CloneCx {
        table,
        interns,
        nested_clone,
        policy,
        ..
    } = cx;
    let shape = int_tag_shape(table, interns, ty);
    if let Some(IntTagShape::CompactPerVariant {
        variants: compact_variants,
        ..
    }) = shape
    {
        if enum_needs_clone_helper_with_policy(table, interns, ty, policy) {
            let helper = clone_helper_name(ty, nested_clone, policy);
            return jsast::call(jsast::id(helper), vec![value]);
        }
        return clone_once(value, "$ce", |v| {
            let mut payload_indices: Vec<usize> = Vec::new();
            let mut unit_indices: Vec<usize> = Vec::new();
            for (index, layout) in compact_variants.iter().enumerate() {
                if layout.keys.is_empty() {
                    unit_indices.push(index);
                } else {
                    payload_indices.push(index);
                }
            }
            let variant_copy = |index: usize| {
                let tag = variant_tag(table, interns, ty, index as u32)
                    .unwrap_or_else(|| jsast::num(index as f64));
                let rebuilt = compact_variant_clone_object(
                    cx,
                    v.clone(),
                    tag.clone(),
                    &compact_variants[index],
                );
                (tag, rebuilt)
            };
            let (tested, mut copy) = match unit_indices.as_slice() {
                [] => {
                    let Some((&last_idx, rest)) = payload_indices.split_last() else {
                        return jsast::object_of(vec![(TAG, jsast::member(v, TAG))]);
                    };
                    (rest, variant_copy(last_idx).1)
                }
                &[sole_unit] => {
                    let tag = variant_tag(table, interns, ty, sole_unit as u32)
                        .unwrap_or_else(|| jsast::num(sole_unit as f64));
                    (
                        payload_indices.as_slice(),
                        jsast::object_of(vec![(TAG, tag)]),
                    )
                }
                _ => (
                    payload_indices.as_slice(),
                    jsast::object_of(vec![(TAG, jsast::member(v.clone(), TAG))]),
                ),
            };
            for &index in tested.iter().rev() {
                let (tag, rebuilt) = variant_copy(index);
                copy = jsast::cond(
                    jsast::binary(BinOp::StrictEq, jsast::member(v.clone(), TAG), tag),
                    rebuilt,
                    copy,
                );
            }
            copy
        });
    }
    let uniform_keys = match shape {
        Some(IntTagShape::Uniform(keys)) => Some(keys),
        _ => None,
    };
    if !enum_payload_needs_deep_or_proto_clone(table, interns, variants) {
        if let Some(union_keys) = uniform_keys {
            return clone_once(value, "$ce", |v| {
                uniform_shallow_clone_object(v, &union_keys)
            });
        }
        if let Some(rebuilt) =
            clone_small_shallow_tagged_enum(table, interns, ty, variants, policy, &value)
        {
            return rebuilt;
        }
        return shallow_clone(value);
    }
    if enum_needs_clone_helper_with_policy(table, interns, ty, policy) {
        let helper = clone_helper_name(ty, nested_clone, policy);
        return jsast::call(jsast::id(helper), vec![value]);
    }
    if let Some(union_keys) = uniform_keys {
        return clone_once(value, "$ce", |v| {
            let mut deep_indices: Vec<usize> = Vec::new();
            let mut shallow_indices: Vec<usize> = Vec::new();
            for (index, variant) in variants.iter().enumerate() {
                let is_deep = variant
                    .fields
                    .iter()
                    .any(|field| !table.is_zst(field.ty) && table.needs_clone(field.ty));
                if is_deep {
                    deep_indices.push(index);
                } else {
                    shallow_indices.push(index);
                }
            }
            if deep_indices.is_empty() {
                return uniform_shallow_clone_object(v, &union_keys);
            }
            let variant_copy = |index: usize| {
                let variant = &variants[index];
                let tag = variant_tag(table, interns, ty, index as u32)
                    .unwrap_or_else(|| tag_literal(interns, variant));
                let rebuilt = uniform_variant_clone_object(
                    cx,
                    ty,
                    v.clone(),
                    tag.clone(),
                    variant,
                    &union_keys,
                );
                (tag, rebuilt)
            };
            let (tested, mut copy) = match shallow_indices.as_slice() {
                [] => {
                    let (&last_idx, rest) = deep_indices
                        .split_last()
                        .expect("deep_indices checked non-empty");
                    (rest, variant_copy(last_idx).1)
                }
                &[sole_shallow] => (deep_indices.as_slice(), variant_copy(sole_shallow).1),
                _ => (
                    deep_indices.as_slice(),
                    uniform_shallow_clone_object(v.clone(), &union_keys),
                ),
            };
            for &index in tested.iter().rev() {
                let (tag, rebuilt) = variant_copy(index);
                copy = jsast::cond(
                    jsast::binary(BinOp::StrictEq, jsast::member(v.clone(), TAG), tag),
                    rebuilt,
                    copy,
                );
            }
            copy
        });
    }
    let variant_copy = |index: usize, variant: &VariantDescriptor| {
        let tag = variant_tag(table, interns, ty, index as u32)
            .unwrap_or_else(|| tag_literal(interns, variant));
        let mut entries = vec![(TAG.to_string(), tag.clone())];
        for field in &variant.fields {
            let key = key_name(interns, field.key).unwrap_or_default();
            let read = cx.clone_field(field.ty, jsast::member(value.clone(), key.clone()));
            entries.push((key, read));
        }
        (tag, jsast::object(entries))
    };
    let Some((last_idx, last)) = variants.iter().enumerate().next_back() else {
        return shallow_clone(value);
    };
    let mut copy = variant_copy(last_idx, last).1;
    for (index, variant) in variants[..variants.len() - 1].iter().enumerate().rev() {
        let (tag, rebuilt) = variant_copy(index, variant);
        copy = jsast::cond(
            jsast::binary(BinOp::StrictEq, jsast::member(value.clone(), TAG), tag),
            rebuilt,
            copy,
        );
    }
    copy
}

/// Exact tag-branch literal rebuild for small/known non-`IntTag` tagged enums whose payload fields
/// require no deep clone and contain no `__proto__` keys (e.g., wire-pinned `Option<f64>` or
/// `Option<HtmlElement>`), avoiding megamorphic `Object.assign({}, v)` calls in V8.
fn clone_small_shallow_tagged_enum(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    variants: &[VariantDescriptor],
    policy: ClonePolicy,
    value: &Expr,
) -> Option<Expr> {
    let max_variants = match policy {
        ClonePolicy::Speed => 8,
        ClonePolicy::Size => 4,
    };
    if variants.is_empty() || variants.len() > max_variants {
        return None;
    }
    let mut total_fields = 0usize;
    let mut payload_indices: Vec<usize> = Vec::new();
    let mut unit_indices: Vec<usize> = Vec::new();
    for (index, variant) in variants.iter().enumerate() {
        if variant.fields.is_empty() {
            unit_indices.push(index);
            continue;
        }
        total_fields += variant.fields.len();
        if total_fields > 16 {
            return None;
        }
        for field in &variant.fields {
            let key = field_key_name(interns, field.key)?;
            if key == jsast::PROTO_KEY {
                return None;
            }
        }
        payload_indices.push(index);
    }
    Some(clone_once(value.clone(), "$ce", |v| {
        let variant_copy = |index: usize| {
            let variant = &variants[index];
            let tag = variant_tag(table, interns, ty, index as u32)
                .unwrap_or_else(|| tag_literal(interns, variant));
            let mut entries = Vec::with_capacity(1 + variant.fields.len());
            entries.push((TAG.to_string(), tag.clone()));
            for field in &variant.fields {
                let key = field_key_name(interns, field.key).unwrap_or_default();
                entries.push((key, field_expr(interns, v.clone(), field.key)));
            }
            (tag, jsast::object(entries))
        };
        let (tested, mut copy) = match unit_indices.as_slice() {
            [] => {
                let Some((&last_idx, rest)) = payload_indices.split_last() else {
                    return jsast::object_of(vec![(TAG, jsast::member(v, TAG))]);
                };
                (rest, variant_copy(last_idx).1)
            }
            &[sole_unit] => {
                let variant = &variants[sole_unit];
                let tag = variant_tag(table, interns, ty, sole_unit as u32)
                    .unwrap_or_else(|| tag_literal(interns, variant));
                (
                    payload_indices.as_slice(),
                    jsast::object_of(vec![(TAG, tag)]),
                )
            }
            _ => (
                payload_indices.as_slice(),
                jsast::object_of(vec![(TAG, jsast::member(v.clone(), TAG))]),
            ),
        };
        for &index in tested.iter().rev() {
            let (tag, rebuilt) = variant_copy(index);
            copy = jsast::cond(
                jsast::binary(BinOp::StrictEq, jsast::member(v.clone(), TAG), tag),
                rebuilt,
                copy,
            );
        }
        copy
    }))
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use mires_jsast::jsast;
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::semantic::DefinitionId;
    use mires_object::jir::types::{
        AdtKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, FloatWidth, JsFacts, JsShape,
        LayoutFacts, NominalAbi, PinnedBoundary, TypeDescriptor, TypeId, TypeKind,
        VariantDescriptor, WireEnumRepr,
    };

    use super::{clone_expr_with_policy, ClonePolicy};

    #[test]
    fn shallow_tagged_enum_clones_with_exact_tag_branch_literal_not_object_assign() {
        const F64: TypeId = TypeId(1);
        const OPT_F64: TypeId = TypeId(2);
        const PROTO_ENUM: TypeId = TypeId(3);

        let mut interns = Interns::new();
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_f0 = interns.intern_str("_0");
        let s_proto = interns.intern_str("__proto__");

        interns.types.insert(TypeDescriptor {
            id: F64,
            name: None,
            kind: TypeKind::Float(FloatWidth::F64),
            layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
            js: JsFacts::plain(F64),
        });
        interns.types.insert(TypeDescriptor {
            id: OPT_F64,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 10,
                },
                args: vec![F64],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_none,
                            logical_discr: 0,
                            fields: IndexVec::new(),
                        },
                        VariantDescriptor {
                            name: s_some,
                            logical_discr: 1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: F64,
                                offset: 8,
                            }]),
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(mires_object::jir::types::IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                ..JsFacts::plain(OPT_F64)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: PROTO_ENUM,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 11,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![VariantDescriptor {
                        name: s_some,
                        logical_discr: 0,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_proto),
                            ty: F64,
                            offset: 0,
                        }]),
                    }]),
                    tag_layout: EnumTagLayout::Direct(mires_object::jir::types::IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                ..JsFacts::plain(PROTO_ENUM)
            },
        });

        let cloned = clone_expr_with_policy(
            &interns.types,
            &interns,
            OPT_F64,
            jsast::id("v"),
            crate::lower::NestedClone::default(),
            ClonePolicy::Speed,
        );
        let js = jsast::expr_to_string(&cloned);
        assert!(
            !js.contains("Object.assign")
                && js.contains("\"Some\"")
                && js.contains("\"None\"")
                && js.contains("_0"),
            "small tagged Option<f64> must clone via exact tag-branch object literal, not Object.assign:\n{js}"
        );

        let proto_cloned = clone_expr_with_policy(
            &interns.types,
            &interns,
            PROTO_ENUM,
            jsast::id("v"),
            crate::lower::NestedClone::default(),
            ClonePolicy::Speed,
        );
        let proto_js = jsast::expr_to_string(&proto_cloned);
        assert!(
            proto_js.contains("[\"__proto__\"]") && !proto_js.contains("Object.assign"),
            "SOUNDNESS: enum with __proto__ field must use computed own-property key [\"__proto__\"]:\n{proto_js}"
        );
    }
}
