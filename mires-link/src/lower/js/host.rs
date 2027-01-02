//! Host calls: `#[js_extern]` declarations, `js!{}` blocks, and the `mires.host.*`/
//! `mires.map.*` marker functions.
//!
//! # Dispatch boundary
//!
//! `call/` owns the Rust calling convention and routes everything host-shaped here **before**
//! it looks at the callee, so this module sees the call exactly as the encoder recorded it:
//!
//! - every `OpKind::Call` whose `host` is `Some(payload)`, and
//! - every `OpKind::Call` whose `Callee::Direct` link name is a `mires.host.*`/`mires.map.*`
//!   marker that arrived without a payload,
//!
//! through [`lower_call`]; and the payload-only op `OpKind::Host` through [`lower_host`].
//!
//! Both take the whole [`Op`] rather than its pieces: a host lowering needs the argument values,
//! the result value (to know the result type), and the origin. Everything else is reached through
//! [`JsCx`] as in every other lowering module. The return value is the **expression** of the call,
//! as `call/` returns: `emit/` binds it to the result's name, or emits it as an expression
//! statement when the result is unused. A host lowering that has to emit statements hoists them
//! with `JsCx::temp` (as `ptr/` does) and returns the temporary.
//!
//! Every unsupported shape is a [`decline`], never a panic.
//!
//! # Link-time metadata read from the object
//!
//! * a **closure's body**, by the [`ItemId`] its type spells (`type_id_hash(instance.ty)` of a
//!   closure instance IS the closure type), through [`super::super::LowerInput::items`];
//! * the **drop glue** of a closure or a future a marker takes ownership of, through
//!   [`super::super::LowerInput::drop_glue`] (a body says it is one: `BodySemantic::DropGlue`). A
//!   type whose `LayoutFacts::needs_drop` is false has empty glue and needs no callback;
//! * a marker's **sibling helper instances** — `poll_once::<F>`/`poll_result::<F>` for the async
//!   markers — off `HostPayload::helper`.

use std::collections::{BTreeMap, BTreeSet};

use crate::jir::decline::OpClass;
use mires_jir_ssa::repr::{Carrier, Op, OpKind, RCallee, ValueId};
use mires_jsast::jsast::{self, BinOp, Expr};
use mires_jsast::ptr::{self, PtrProp};
use mires_marker_abi::host::{HostIntrinsic, MapIntrinsic};
pub use mires_marker_abi::host::{HOST_PREFIX, MAP_PREFIX};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    CallSemantic, CastKind, ConstTree, DefinitionId, HostPayload, ItemId, StandardOperation, TypeId,
};
use mires_object::jir::types::{
    AdtKind, AllocatorIdentity, BoundaryKind, EnumRepr, FieldKey, PointerForm,
    RepresentationCandidate, SpecializedEnumRepr, TypeKind, TypeTable, WireEnumRepr,
};

use crate::block::{self, Block};
use crate::descriptor::{Descriptor, JsOp, ReturnKind, Root};
use crate::rt_helper::ShimHelper;

use super::{decline, value, JsCx, Res};

/// The parameter that gives a loop-created thunk its own closure environment.
const CAPTURED_ENVIRONMENT: &str = "$c";

/// Whether a `Callee::Direct` link name is one of the host/map marker functions intercepted here.
pub fn is_marker_name(name: &str) -> bool {
    name.starts_with(HOST_PREFIX) || name.starts_with(MAP_PREFIX)
}

/// What one host call turned out to be, after the payload has been read.
enum Family<'a> {
    Extern(&'a [u8]),
    Block(&'a [u8]),
    Host(HostIntrinsic),
    Map(MapIntrinsic),
    UnknownHost(&'a str),
    UnknownMap(&'a str),
}

/// The payload family of a call, or `None` for a call this module does not own.
fn family<'a>(cx: &JsCx<'a>, op: &Op) -> Option<Family<'a>> {
    let OpKind::Call {
        callee, semantic, ..
    } = &op.kind
    else {
        return None;
    };
    let classify_host = |marker: &'a str| match HostIntrinsic::from_host_marker(marker) {
        Some(intrinsic) => Family::Host(intrinsic),
        None => Family::UnknownHost(marker),
    };
    let classify_map = |marker: &'a str| match MapIntrinsic::from_marker(marker) {
        Some(intrinsic) => Family::Map(intrinsic),
        None => Family::UnknownMap(marker),
    };
    match semantic.host_payload() {
        Some(HostPayload::Extern(bytes)) => cx.interns.bytes(*bytes).map(Family::Extern),
        Some(HostPayload::Block(bytes)) => cx.interns.bytes(*bytes).map(Family::Block),
        Some(HostPayload::Marker { section, .. }) => cx
            .interns
            .str(*section)?
            .strip_prefix(HOST_PREFIX)
            .map(classify_host),
        Some(HostPayload::Map { marker }) => cx.interns.str(*marker).map(classify_map),
        // A marker the encoder did not recognize, reaching here through its link name alone.
        None => {
            let RCallee::Direct { link_name, .. } = callee else {
                return None;
            };
            let name = cx.interns.str(*link_name)?;
            if let Some(marker) = name.strip_prefix(HOST_PREFIX) {
                return Some(classify_host(marker));
            }
            name.strip_prefix(MAP_PREFIX).map(classify_map)
        }
    }
}

/// Whether this call is one the JavaScript lowering intercepts instead of calling the callee's
/// body.
pub fn intercepts(cx: &JsCx<'_>, op: &Op) -> bool {
    match family(cx, op) {
        Some(Family::Host(HostIntrinsic::BoxVal)) => super::host_box::can_intercept_boxval(cx, op),
        Some(Family::Host(HostIntrinsic::VecArr)) => can_intercept_native_vec_arr(cx, op),
        Some(_) => true,
        None => is_identity_marshal_from_js_call(cx, op),
    }
}

/// Whether `BodySemantic::JsMarshalFromJs` for `ret_ty` passes boundary validation and lowers to
/// the pure identity `function ($p0) { return $p0; }` under `boundary` and `boundary_checks`.
pub(crate) fn is_identity_marshal_from_js_body(
    boundary: &super::export_boundary::BoundaryCx<'_>,
    ret_ty: TypeId,
    boundary_checks: bool,
) -> bool {
    if super::export_boundary::check_marshal_input_ty(boundary, ret_ty).is_some() {
        return false;
    }
    let stmts = super::export_boundary::lower_marshal_from_js_body_with_checks(
        boundary,
        "$p0",
        ret_ty,
        boundary_checks,
    );
    matches!(
        stmts.as_slice(),
        [jsast::Stmt::Return(Some(Expr::Ident(id)))] if id == "$p0"
    )
}

/// Whether `op` is a direct 1-arg call to a `BodySemantic::JsMarshalFromJs` intrinsic proven to
/// lower to the pure identity `function ($p0) { return $p0; }`.
fn is_identity_marshal_from_js_call(cx: &JsCx<'_>, op: &Op) -> bool {
    if !cx.opts.is_optimized() {
        return false;
    }
    let Some(ro) = cx.plans.readonly_callees else {
        return false;
    };
    if !super::host_box::HostBoxStreamlineKey::has_any_encoded(ro) {
        return false;
    }
    let OpKind::Call {
        callee: RCallee::Direct { item, link_name },
        args,
        semantic: CallSemantic::Ordinary,
        ..
    } = &op.kind
    else {
        return false;
    };
    let [arg0] = args.as_slice() else {
        return false;
    };
    if cx.call_retargets.contains_key(item) {
        return false;
    }
    let Ok(arg0_ty) = cx.ty_of(*arg0) else {
        return false;
    };
    if cx.table.is_zst(arg0_ty)
        || !cx
            .table
            .get(arg0_ty)
            .is_some_and(|d| d.boundary_kind() == BoundaryKind::HostAny)
    {
        return false;
    }
    if op.result.is_some_and(|r| cx.is_zst_value(r)) {
        return false;
    }
    let Some(name) = cx.interns.str(*link_name) else {
        return false;
    };
    super::host_box::HostBoxStreamlineKey::IdentityMarshal.contains(ro, name)
}

/// Whether `mires.host.vecarr` can lower directly to `__rt.nv_to_arr` on a JS-Array-backed
/// `NativeVec<T, Global>` whose elements need no string boundary conversion.
fn can_intercept_native_vec_arr(cx: &JsCx<'_>, op: &Op) -> bool {
    let OpKind::Call { args, .. } = &op.kind else {
        return false;
    };
    let [vec_id] = args.as_slice() else {
        return false;
    };
    let Ok(vec_ty) = cx.ty_of(*vec_id) else {
        return false;
    };
    match cx.vec_repr(vec_ty) {
        crate::plan::vec_repr::VecRepr::Native {
            elem_ty,
            storage:
                crate::plan::vec_repr::NativeVecStorage::JsArray {
                    mode:
                        crate::plan::vec_repr::NativeVecArrayMode::Sparse
                        | crate::plan::vec_repr::NativeVecArrayMode::Packed,
                    ..
                },
            ..
        } => {
            crate::analysis::heap::native_vec_ta_kind(cx.table, cx.interns, elem_ty).is_none()
                && !crate::lower::bstr::reaches_str(cx.table, elem_ty)
        }
        crate::plan::vec_repr::VecRepr::Baseline
        | crate::plan::vec_repr::VecRepr::Soa { .. }
        | crate::plan::vec_repr::VecRepr::Native { .. } => false,
    }
}

/// Resolves `(HostIntrinsic, args)` from either `OpKind::Call` (via `family`) or `OpKind::Host`.
fn host_intrinsic_of_op<'op>(
    cx: &JsCx<'_>,
    op: &'op Op,
) -> Option<(HostIntrinsic, &'op [ValueId])> {
    match &op.kind {
        OpKind::Call { args, .. } => match family(cx, op) {
            Some(Family::Host(intrinsic)) => Some((intrinsic, args.as_slice())),
            _ => None,
        },
        OpKind::Host {
            payload: HostPayload::Marker { section, .. },
            args,
        } => {
            let marker = cx.interns.str(*section)?.strip_prefix(HOST_PREFIX)?;
            Some((HostIntrinsic::from_host_marker(marker)?, args.as_slice()))
        }
        _ => None,
    }
}

/// Whether `op` is a pure 1-arg JS-identity host transfer (`RawToJs`, `RawFromJs`, `OpaqueToJs`,
/// `OpaqueFromJs`, or non-converting `Erase` / `Read`) with no representation rewrite and non-ZST
/// operand/result.
fn pure_identity_host_transfer_src(cx: &JsCx<'_>, op: &Op) -> Option<ValueId> {
    let (intrinsic, [src]) = host_intrinsic_of_op(cx, op)? else {
        return None;
    };
    let src_ty = cx.ty_of(*src).ok()?;
    if cx.table.is_zst(src_ty) {
        return None;
    }
    let res_ty = match op.result {
        Some(r) => {
            let t = cx.ty_of(r).ok()?;
            if cx.table.is_zst(t) {
                return None;
            }
            Some(t)
        }
        None => None,
    };
    match intrinsic {
        HostIntrinsic::RawToJs
        | HostIntrinsic::RawFromJs
        | HostIntrinsic::OpaqueToJs
        | HostIntrinsic::OpaqueFromJs => {
            (super::host_box::UnboxBoxMarker::from_op(op).is_none()).then_some(*src)
        }
        HostIntrinsic::Erase | HostIntrinsic::Read => {
            if cx
                .func
                .values
                .get(*src)
                .is_some_and(|v| v.carrier == mires_jir_ssa::repr::Carrier::FmtKernel)
                || option_param_info(cx, src_ty).is_some()
                || crate::lower::bstr::reaches_str(cx.table, src_ty)
            {
                return None;
            }
            if intrinsic == HostIntrinsic::Read {
                if let Some(rt) = res_ty {
                    if crate::lower::bstr::reaches_str(cx.table, rt)
                        || value::float_bits(cx.table, rt) == Some(32)
                    {
                        return None;
                    }
                }
            }
            Some(*src)
        }
        _ => None,
    }
}

/// Whether `entry` is proven non-reentrant with respect to `HostBox` (cannot invoke `box_mut`,
/// `box_take`, `box_drop`, `box_replace`, or arbitrary user/host callbacks that could observe
/// `cell.$b` or mutate/dispose `cell`).
fn is_streamlined_box_ref_callee(cx: &JsCx<'_>, entry: &ItemEntry) -> bool {
    if cx.plans.readonly_callees.is_some_and(|ro| {
        ro.contains(entry.name.as_str())
            || super::host_box::HostBoxStreamlineKey::SharedSafe.contains(ro, entry.name.as_str())
            || super::host_box::HostBoxStreamlineKey::MutSafe.contains(ro, entry.name.as_str())
    }) {
        return true;
    }
    if cx
        .plans
        .repr
        .rc_cell_ops
        .and_then(|ops| ops.get(entry.name.as_str()))
        .is_some_and(|inline| {
            matches!(
                inline.op,
                StandardOperation::RefCellBorrow
                    | StandardOperation::RefCellRefDeref
                    | StandardOperation::RefCellBorrowMut
                    | StandardOperation::RefCellRefMutDeref
                    | StandardOperation::RefCellRefMutDerefMut
                    | StandardOperation::RefCellReplace
                    | StandardOperation::RefCellGetMut
                    | StandardOperation::RefCellNew
                    | StandardOperation::RefCellIntoInner
                    | StandardOperation::RcDeref
                    | StandardOperation::RcClone
                    | StandardOperation::RcNew
            )
        })
    {
        return true;
    }
    entry.standard.is_some_and(|std_op| {
        matches!(
            std_op,
            StandardOperation::VecLen
                | StandardOperation::VecIsEmpty
                | StandardOperation::VecCapacity
                | StandardOperation::VecAsSlice
                | StandardOperation::NativeVecAsSlice
                | StandardOperation::NativeVecCapacity
                | StandardOperation::StringLen
                | StandardOperation::NativeStrLen
                | StandardOperation::NativeStrCapacity
                | StandardOperation::StringAsStr
                | StandardOperation::NativeStrAsStr
                | StandardOperation::StrLen
                | StandardOperation::StrIsAscii
                | StandardOperation::StrEq
                | StandardOperation::StrCmp
                | StandardOperation::StrPartialCmp
                | StandardOperation::StrStartsWith
                | StandardOperation::StrEndsWith
                | StandardOperation::StrContains
                | StandardOperation::BstrEq
                | StandardOperation::BstrCmp
                | StandardOperation::BstrStartsWith
                | StandardOperation::BstrEndsWith
                | StandardOperation::BstrContains
                | StandardOperation::RcDeref
                | StandardOperation::RcClone
                | StandardOperation::RcNew
                | StandardOperation::RcStrongCount
                | StandardOperation::NativeRcDeref
                | StandardOperation::NativeRcClone
                | StandardOperation::NativeRcNew
                | StandardOperation::NativeRcStrongCount
                | StandardOperation::NativeRcWeakCount
                | StandardOperation::RefCellBorrow
                | StandardOperation::RefCellRefDeref
                | StandardOperation::RefCellBorrowMut
                | StandardOperation::RefCellRefMutDeref
                | StandardOperation::RefCellRefMutDerefMut
                | StandardOperation::RefCellReplace
                | StandardOperation::RefCellGetMut
                | StandardOperation::RefCellNew
                | StandardOperation::RefCellIntoInner
                | StandardOperation::BTreeMapLen
                | StandardOperation::BTreeMapIsEmpty
        )
    })
}

/// Resolves the boxed pointee `T` for `HostIntrinsic::BoxRef(cell, closure)`.
fn box_ref_inner_ty(
    cx: &JsCx<'_>,
    cell: ValueId,
    entry: &ItemEntry,
    is_closure: bool,
) -> Option<TypeId> {
    let cell_ty = cx.ty_of(cell).ok()?;
    let unwrapped_cell_ty = match cx.table.get(cell_ty).map(|d| &d.kind) {
        Some(TypeKind::Reference { pointee, .. }) => *pointee,
        _ => cell_ty,
    };
    if let Some(TypeKind::Adt { args, .. }) = cx.table.get(unwrapped_cell_ty).map(|d| &d.kind) {
        if let Some(&inner) = args.first() {
            return Some(inner);
        }
    }
    let user_end = entry
        .arguments
        .len()
        .saturating_sub(usize::from(entry.caller_location));
    let user_args = if is_closure {
        entry.arguments.get(1..user_end)?
    } else {
        entry.arguments.get(..user_end)?
    };
    let ref_ty = if user_args.len() == 1 {
        match value::kind(cx.table, cx.table.peeled(user_args[0])) {
            Some(TypeKind::Tuple(elems)) if elems.len() == 1 => elems[0],
            _ => user_args[0],
        }
    } else {
        return None;
    };
    match value::kind(cx.table, cx.table.peeled(ref_ty))? {
        TypeKind::Reference { pointee, .. } => Some(*pointee),
        _ => None,
    }
}

/// Streamlines `HostIntrinsic::BoxRef(cell, closure)` when the closure capture value has no
/// observable drop (`needs_observable_drop_val` or known no-op drop glue) and the callee is
/// proven non-reentrant/read-only (`readonly_callees`, read-only `rc_cell_ops`, or read-only
/// `StandardOperation`). Emits the exact `cell.$b` validity check with `__rt.box_val(cell)` error
/// fallback and zero `try/catch` or `$b++`/`$b--` borrow counter traffic.
fn try_lower_streamlined_box_ref(
    cx: &mut JsCx<'_>,
    op: &Op,
    args: &[ValueId],
) -> Res<Option<super::call::Lowered>> {
    let [cell, closure] = args else {
        return Ok(None);
    };
    let closure_ty = cx.ty_of(*closure)?;
    let closure_peeled = cx.table.peeled(closure_ty);
    let (def, is_closure) = match value::kind(cx.table, closure_peeled) {
        Some(TypeKind::Closure { def, .. }) => (*def, true),
        Some(TypeKind::FnDef { def, .. }) => (*def, false),
        _ => return Ok(None),
    };
    let item_id = ItemId {
        definition: def,
        instantiation: closure_peeled.0,
    };
    let Some(entry) = cx.plans.items.get(&item_id) else {
        return Ok(None);
    };
    if !is_streamlined_box_ref_callee(cx, entry) {
        return Ok(None);
    }
    if needs_observable_drop_val(cx, closure_ty, Some(*closure)) {
        let noop_glue = cx
            .plans
            .drop_glue
            .get(&closure_ty)
            .or_else(|| cx.plans.drop_glue.get(&closure_peeled))
            .is_some_and(|glue| is_known_noop_drop_glue(cx, glue));
        if !noop_glue {
            return Ok(None);
        }
    }
    let Some(inner_ty) = box_ref_inner_ty(cx, *cell, entry, is_closure) else {
        return Ok(None);
    };
    let cell_expr = cx.expr_of(*cell)?;
    let parts = closure_thunk_parts(
        cx,
        Some(op),
        *closure,
        ClosureThunkOpts {
            convert_params_in: false,
            convert_result_out: false,
            may_escape: false,
            share_env_with_drop: false,
            need_direct_call: true,
        },
    )?;
    let Expr::Call(callee, mut call_args) = parts.call else {
        return Ok(None);
    };
    let expected_args = if is_closure { 2 } else { 1 };
    let valid_param = matches!(
        call_args.last(),
        Some(jsast::ArgOrElem::Value(Expr::Ident(name))) if name == "$a0"
    );
    if call_args.len() != expected_args || !valid_param {
        return Ok(None);
    }

    let mut seq_steps: Vec<Expr> = Vec::new();
    if let Some(setup_expr) = parts.setup {
        seq_steps.push(setup_expr);
    }
    let c_expr = match cell_expr {
        Expr::Ident(_) => cell_expr,
        other => {
            let c_tmp = cx.alloc_temp();
            seq_steps.push(jsast::assign(jsast::AssignTarget::ident(&c_tmp), other));
            jsast::id(c_tmp)
        }
    };
    let borrow_prop = ptr::prop(c_expr.clone(), PtrProp::Buf);
    let valid_cell = jsast::binary(
        BinOp::And,
        c_expr.clone(),
        jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::StrictEq,
                jsast::unary(jsast::UnOp::TypeOf, borrow_prop.clone()),
                jsast::string("number"),
            ),
            jsast::binary(BinOp::Ge, borrow_prop, jsast::num(0.0)),
        ),
    );
    let err_call = jsast::rt_call(ShimHelper::BoxVal.js_name(), vec![c_expr.clone()]);
    let validated_ref = if cx.table.is_zst(inner_ty) {
        jsast::cond(
            valid_cell,
            jsast::undefined(),
            jsast::seq(vec![err_call, jsast::undefined()]),
        )
    } else if cx.table.is_indirect(inner_ty) {
        jsast::cond(valid_cell, ptr::prop(c_expr, PtrProp::BoxVal), err_call)
    } else {
        jsast::cond(
            valid_cell,
            ptr::slot(c_expr, jsast::string(PtrProp::BoxVal.as_str())),
            err_call,
        )
    };
    if let Some(last) = call_args.last_mut() {
        *last = jsast::ArgOrElem::Value(validated_ref);
    }
    let expr = super::ptr::sequenced_vec(seq_steps, Expr::Call(callee, call_args));
    let is_inline = op.result.is_some_and(|r| cx.is_inline(r));
    let is_zst_result = op.result.is_some_and(|r| cx.is_zst_value(r));
    if is_zst_result {
        let stmts = vec![jsast::expr_stmt(expr)];
        return Ok(Some(if is_inline {
            super::call::Lowered::Value(stmts, jsast::undefined())
        } else {
            super::call::Lowered::Done(stmts)
        }));
    }
    Ok(Some(super::call::Lowered::value(expr)))
}

fn value_is_used_in_func(func: &mires_jir_ssa::repr::Func, target: ValueId) -> bool {
    let mut used = false;
    for block in &func.blocks {
        for op in block.all_ops() {
            op.kind.for_each_use(|v| {
                if v == target {
                    used = true;
                }
            });
            if used {
                return true;
            }
        }
        block.term.for_each_use(|v| {
            if v == target {
                used = true;
            }
        });
        if used {
            return true;
        }
    }
    false
}

/// Whether `target` is consumed exclusively by `OpKind::Discriminant` (following
/// `Copy`/`Move`/`Cast(Subtype)` and ignoring no-op drops), never reading either `Ok` or `Err`
/// payload, escaping, or taking references/pointers to the `Result`.
fn result_used_only_for_discriminant(func: &mires_jir_ssa::repr::Func, target: ValueId) -> bool {
    let mut stack = vec![target];
    let mut seen = BTreeSet::from([target]);
    let mut saw_discriminant = false;
    while let Some(cur) = stack.pop() {
        for block in &func.blocks {
            let mut term_uses_cur = false;
            block.term.for_each_use(|v| {
                if v == cur {
                    term_uses_cur = true;
                }
            });
            if term_uses_cur {
                return false;
            }
            for op in block.all_ops() {
                let mut op_uses_cur = false;
                op.kind.for_each_use(|v| {
                    if v == cur {
                        op_uses_cur = true;
                    }
                });
                if !op_uses_cur {
                    continue;
                }
                match &op.kind {
                    OpKind::Copy(u)
                    | OpKind::Move(u)
                    | OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: u,
                        ..
                    } if *u == cur => {
                        let Some(res) = op.result else {
                            return false;
                        };
                        if seen.insert(res) {
                            stack.push(res);
                        }
                    }
                    OpKind::Drop {
                        glue: mires_object::jir::semantic::DropGlue::None,
                        ..
                    } => {}
                    OpKind::Discriminant(u) if *u == cur => {
                        saw_discriminant = true;
                    }
                    _ => return false,
                }
            }
        }
    }
    saw_discriminant
}

/// Canonical cache key for a pure constant enum object `{ TAG: ..., _0: void 0 }` hoisted into
/// `hoisted_consts`, returning `None` if the expression is not a pure constant object literal.
fn hoisted_try_const_key(expr: &Expr) -> Option<String> {
    let Expr::Object(entries) = expr else {
        return None;
    };
    let mut key = String::new();
    for (k, v) in entries {
        key.push_str(k.as_str());
        key.push('=');
        match v {
            Expr::Str(s) => {
                key.push_str("s:");
                key.push_str(s);
            }
            Expr::Num(n) if n.is_finite() => {
                key.push_str(&format!("n:{:016x}", n.to_bits()));
            }
            Expr::Bool(b) => {
                key.push_str(if *b { "b:1" } else { "b:0" });
            }
            Expr::Null => key.push_str("null"),
            Expr::Undefined => key.push_str("undef"),
            _ => return None,
        }
        key.push(';');
    }
    Some(key)
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum HostTryOkMode {
    /// Store `body_expr`'s value as the `Ok` payload when `Ok` has a non-ZST payload field.
    Value,
    /// Evaluate `body_expr` for side effects only and produce `Ok(void 0)` (used for
    /// `try_host(|| { setter(...); JsValue::undefined() })` inlined from `JsOp::Set`/`IndexSet`).
    Void,
}

/// Emits a structured JS `try { ... } catch ($te) { ... }` matching `__rt.host_try(f, drop)`
/// bit-for-bit without allocating a throwaway `() => ...` arrow or calling `__rt.host_try`.
///
/// Because `catch ($te)` only stores `Err($te)` and cannot throw, emitting `drop_stmt` right
/// after the `TryCatch` preserves `__rt.host_try`'s `finally { drop(); }` behavior on both normal
/// completion and caught throws. When `op.result` is unused, omits constructing the `Ok`/`Err`
/// objects completely; when `op.result` is consumed solely by `OpKind::Discriminant` (e.g.
/// `.is_ok()` / `.is_err()`) and both payloads are drop-free, hoists immutable `$ht$h...`
/// sentinel objects so neither path allocates on the heap.
fn emit_inline_host_try(
    cx: &mut JsCx<'_>,
    op: &Op,
    setup: &mut Vec<jsast::Stmt>,
    body_expr: Expr,
    drop_stmt: Option<jsast::Stmt>,
) -> Res<Option<super::call::Lowered>> {
    emit_inline_host_try_with_mode(cx, op, setup, body_expr, drop_stmt, HostTryOkMode::Value)
}

fn emit_inline_host_try_with_mode(
    cx: &mut JsCx<'_>,
    op: &Op,
    setup: &mut Vec<jsast::Stmt>,
    body_expr: Expr,
    drop_stmt: Option<jsast::Stmt>,
    ok_mode: HostTryOkMode,
) -> Res<Option<super::call::Lowered>> {
    let result_unused = match op.result {
        None => true,
        Some(r) => {
            !cx.is_inline(r) && cx.name_of(r).is_none() && !value_is_used_in_func(cx.func, r)
        }
    };
    if result_unused {
        let mut stmts = std::mem::take(setup);
        stmts.push(jsast::Stmt::TryCatch {
            body: vec![jsast::expr_stmt(body_expr)],
            binding: "$te".to_owned(),
            handler: Vec::new(),
        });
        if let Some(drop_stmt) = drop_stmt {
            stmts.push(drop_stmt);
        }
        return Ok(Some(super::call::Lowered::Done(stmts)));
    }
    let Some(result) = op.result else {
        return Ok(None);
    };
    let result_ty = cx.ty_of(result)?;
    let peeled = cx.table.peeled(result_ty);
    let Some(repr) = cx.table.enum_repr(peeled) else {
        return Ok(None);
    };
    let variants = cx.table.variants(peeled);
    let variant_index = |name: &str| -> Option<u32> {
        variants
            .iter()
            .position(|variant| value::variant_name(cx.interns, variant) == name)
            .map(|idx| idx as u32)
    };
    let (Some(ok_idx), Some(err_idx)) = (variant_index("Ok"), variant_index("Err")) else {
        return Ok(None);
    };
    let is_niche = repr.is_null_or_sentinel_niche();
    let is_fieldless_repr = matches!(
        repr,
        EnumRepr::Wire(WireEnumRepr::Number { .. } | WireEnumRepr::Tag { fieldless: true })
            | EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: true })
    );
    let field_key_of =
        |interns: &Interns, field: &mires_object::jir::types::FieldDescriptor| -> Res<String> {
            Ok(match field.key {
                FieldKey::Name(id) => interns
                    .str(id)
                    .ok_or_else(|| {
                        decline(
                            OpClass::Host,
                            "Result payload field name is not in the intern table",
                        )
                    })?
                    .to_owned(),
                FieldKey::Index(idx) => format!("_{idx}"),
                FieldKey::Transparent => "_0".to_owned(),
            })
        };

    let payloads_drop_free = variants[ok_idx as usize]
        .fields
        .iter()
        .chain(variants[err_idx as usize].fields.iter())
        .all(|f| cx.table.get(f.ty).is_some_and(|d| !d.layout.needs_drop()));
    if cx.opts.is_optimized()
        && !cx.plans.items.is_empty()
        && !is_niche
        && !is_fieldless_repr
        && payloads_drop_free
        && result_used_only_for_discriminant(cx.func, result)
    {
        let undef_fields = |cx: &JsCx<'_>, idx: u32| -> Res<Vec<(String, Expr)>> {
            match variants[idx as usize].fields.first() {
                Some(field) if !matches!(field.key, FieldKey::Transparent) => {
                    Ok(vec![(field_key_of(cx.interns, field)?, jsast::undefined())])
                }
                _ => Ok(Vec::new()),
            }
        };
        let ok_const_fields = undef_fields(cx, ok_idx)?;
        let err_const_fields = undef_fields(cx, err_idx)?;
        if let (Some(ok_const), Some(err_const)) = (
            value::enum_value(cx.table, cx.interns, peeled, ok_idx, ok_const_fields),
            value::enum_value(cx.table, cx.interns, peeled, err_idx, err_const_fields),
        ) {
            if let (Some(ok_key), Some(err_key)) = (
                hoisted_try_const_key(&ok_const),
                hoisted_try_const_key(&err_const),
            ) {
                let ok_name = super::constant::hoisted_name("$ht", &ok_key);
                let err_name = super::constant::hoisted_name("$ht", &err_key);
                cx.state
                    .hoisted_consts
                    .entry(mires_object::item::JsName::new(ok_name.clone()))
                    .or_insert(ok_const);
                cx.state
                    .hoisted_consts
                    .entry(mires_object::item::JsName::new(err_name.clone()))
                    .or_insert(err_const);
                let res_tmp = cx.alloc_temp();
                let mut stmts = std::mem::take(setup);
                stmts.push(jsast::Stmt::TryCatch {
                    body: vec![
                        jsast::expr_stmt(body_expr),
                        jsast::assign_stmt(
                            jsast::AssignTarget::ident(&res_tmp),
                            jsast::id(ok_name),
                        ),
                    ],
                    binding: "$te".to_owned(),
                    handler: vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident(&res_tmp),
                        jsast::id(err_name),
                    )],
                });
                if let Some(drop_stmt) = drop_stmt {
                    stmts.push(drop_stmt);
                }
                return Ok(Some(super::call::Lowered::Value(stmts, jsast::id(res_tmp))));
            }
        }
    }

    let catch_binding = "$te".to_owned();
    let err_fields = match variants[err_idx as usize].fields.first() {
        Some(field) if !matches!(field.key, FieldKey::Transparent) || is_niche => {
            let key = field_key_of(cx.interns, field)?;
            let payload = if cx.table.is_zst(field.ty) {
                jsast::undefined()
            } else {
                jsast::id(catch_binding.clone())
            };
            vec![(key, payload)]
        }
        _ => Vec::new(),
    };
    let Some(err_val) = value::enum_value(cx.table, cx.interns, peeled, err_idx, err_fields) else {
        return Ok(None);
    };

    let ok_field = variants[ok_idx as usize].fields.first();
    let ok_takes_value = ok_mode == HostTryOkMode::Value
        && ok_field.is_some_and(|field| {
            !is_fieldless_repr
                && !cx.table.is_zst(field.ty)
                && (!matches!(field.key, FieldKey::Transparent) || is_niche)
        });
    let res_tmp = cx.alloc_temp();
    let try_body = if ok_takes_value {
        let field = ok_field.expect("checked is_some");
        let ok_key = field_key_of(cx.interns, field)?;
        let Some(ok_val) = value::enum_value(
            cx.table,
            cx.interns,
            peeled,
            ok_idx,
            vec![(ok_key, body_expr)],
        ) else {
            return Ok(None);
        };
        vec![jsast::assign_stmt(
            jsast::AssignTarget::ident(&res_tmp),
            ok_val,
        )]
    } else {
        let ok_fields = match ok_field {
            Some(field) if !matches!(field.key, FieldKey::Transparent) || is_niche => {
                vec![(field_key_of(cx.interns, field)?, jsast::undefined())]
            }
            _ => Vec::new(),
        };
        let Some(ok_val) = value::enum_value(cx.table, cx.interns, peeled, ok_idx, ok_fields)
        else {
            return Ok(None);
        };
        vec![
            jsast::expr_stmt(body_expr),
            jsast::assign_stmt(jsast::AssignTarget::ident(&res_tmp), ok_val),
        ]
    };
    let mut stmts = std::mem::take(setup);
    stmts.push(jsast::Stmt::TryCatch {
        body: try_body,
        binding: catch_binding,
        handler: vec![jsast::assign_stmt(
            jsast::AssignTarget::ident(&res_tmp),
            err_val,
        )],
    });
    if let Some(drop_stmt) = drop_stmt {
        stmts.push(drop_stmt);
    }
    Ok(Some(super::call::Lowered::Value(stmts, jsast::id(res_tmp))))
}

/// Inlines `HostIntrinsic::Try` (`mires::try_host`) into structured JS `try { ... } catch ($te)`
/// when the closure/fn-item callee is a known 0-arity direct target, eliminating the outer
/// `() => ...` arrow allocation and `__rt.host_try` wrapper call.
fn try_lower_host_try(
    cx: &mut JsCx<'_>,
    op: &Op,
    args: &[ValueId],
) -> Res<Option<super::call::Lowered>> {
    let [closure] = args else {
        return Ok(None);
    };
    let closure_ty = cx.ty_of(*closure)?;
    let (_, arity, _, _, _) = closure_item(cx, closure_ty, true, true)?;
    if arity != 0 {
        return Ok(None);
    }
    let glue = glue_of_val(cx, closure_ty, Some(*closure))?;
    let has_drop = glue.is_some();
    let parts = closure_thunk_parts(
        cx,
        Some(op),
        *closure,
        ClosureThunkOpts {
            convert_params_in: true,
            convert_result_out: true,
            may_escape: false,
            share_env_with_drop: has_drop,
            need_direct_call: true,
        },
    )?;
    let mut setup: Vec<jsast::Stmt> = parts.setup.into_iter().map(jsast::expr_stmt).collect();
    let drop_stmt = match glue {
        Some(glue_name) => {
            let target = match parts.environment {
                Some(expr) => expr,
                None => cx.expr_of(*closure)?,
            };
            Some(jsast::expr_stmt(jsast::call(
                jsast::id(glue_name),
                vec![target],
            )))
        }
        None => None,
    };
    emit_inline_host_try(cx, op, &mut setup, parts.call, drop_stmt)
}

/// Lowers a host call, returning direct inline statements for `BoxRef`/`BoxMut`/`Try`/fallible
/// `#[js_extern]` (including single-use inlined calls, whose prelude is emitted at definition site
/// and result cached) and direct throwing statements (`Lowered::Done`) for non-inlined
/// `BadRead`/`Throw`/`NoMemo`.
pub fn lower_call_lowered(cx: &mut JsCx<'_>, op: &Op) -> Res<super::call::Lowered> {
    let OpKind::Call { args, .. } = &op.kind else {
        return Err(decline(OpClass::Host, "not a call"));
    };
    if is_identity_marshal_from_js_call(cx, op) {
        return Ok(super::call::Lowered::value(cx.expr_of(args[0])?));
    }
    if cx.opts.is_optimized() {
        match family(cx, op) {
            Some(Family::Host(HostIntrinsic::BoxRef)) => {
                if let Some(streamlined) = try_lower_streamlined_box_ref(cx, op, args)? {
                    return Ok(streamlined);
                }
                return super::host_box::lower_borrow_stmt(
                    cx,
                    op,
                    super::host_box::BoxBorrowKind::Shared,
                    args,
                );
            }
            Some(Family::Host(HostIntrinsic::BoxMut)) => {
                return super::host_box::lower_borrow_stmt(
                    cx,
                    op,
                    super::host_box::BoxBorrowKind::Mutable,
                    args,
                );
            }
            Some(Family::Host(HostIntrinsic::Try)) => {
                if let Some(inlined) = try_lower_host_try(cx, op, args)? {
                    return Ok(inlined);
                }
            }
            Some(Family::Extern(bytes)) => {
                return js_extern_lowered(cx, op, bytes, args);
            }
            _ => {}
        }
    }
    if !op.result.is_some_and(|r| cx.is_inline(r)) {
        match family(cx, op) {
            Some(Family::Host(HostIntrinsic::BadRead)) => {
                if args.len() > 2 {
                    return Err(decline(
                        OpClass::Host,
                        format!("`{}` takes at most two arguments", HostIntrinsic::BadRead),
                    ));
                }
                let mut seen_cse = BTreeSet::new();
                let mut call_args = Vec::with_capacity(args.len());
                for &arg in args {
                    let expr = cx.expr_of(arg)?;
                    call_args.push(host_argument_with_cse(cx, op, arg, expr, &mut seen_cse)?);
                }
                return Ok(super::call::Lowered::Done(vec![jsast::throw(
                    jsast::rt_call(ShimHelper::HostBadRead.js_name(), call_args),
                )]));
            }
            Some(Family::Host(HostIntrinsic::NoMemo)) => {
                if !args.is_empty() {
                    return Err(decline(
                        OpClass::Host,
                        format!("`{}` takes no arguments", HostIntrinsic::NoMemo),
                    ));
                }
                return Ok(super::call::Lowered::Done(Vec::new()));
            }
            Some(Family::Host(HostIntrinsic::Throw)) => {
                let [arg] = args.as_slice() else {
                    return Err(decline(
                        OpClass::Host,
                        format!("`{}` takes one argument", HostIntrinsic::Throw),
                    ));
                };
                let expr = cx.expr_of(*arg)?;
                let mut seen_cse = BTreeSet::new();
                let val = host_argument_with_cse(cx, op, *arg, expr, &mut seen_cse)?;
                return Ok(super::call::Lowered::Done(vec![jsast::throw(val)]));
            }
            _ => {}
        }
    }
    lower_call(cx, op).map(super::call::Lowered::value)
}

/// Lowers a call the JavaScript lowering intercepts instead of calling the callee's body.
///
/// `op.kind` is an `OpKind::Call`; its `host` is the payload when the encoder recorded one.
pub fn lower_call(cx: &mut JsCx<'_>, op: &Op) -> Res<Expr> {
    let OpKind::Call { args, .. } = &op.kind else {
        return Err(decline(OpClass::Host, "not a call"));
    };
    if is_identity_marshal_from_js_call(cx, op) {
        return cx.expr_of(args[0]);
    }
    let Some(family) = family(cx, op) else {
        return Err(decline(
            OpClass::Host,
            "a call with a host payload this lowering does not recognize",
        ));
    };
    match family {
        Family::Extern(bytes) => js_extern(cx, op, bytes, args),
        Family::Block(bytes) => js_block(cx, op, bytes, args),
        Family::Host(intrinsic) => host_marker(cx, op, intrinsic, args),
        Family::Map(intrinsic) => map_marker(cx, op, intrinsic, args),
        Family::UnknownHost(other) => Err(decline(
            OpClass::Host,
            format!("`{HOST_PREFIX}{other}` is not a host marker this backend knows"),
        )),
        Family::UnknownMap(other) => Err(decline(
            OpClass::Host,
            format!(
                "`{MAP_PREFIX}{other}` is not a `mires-js` collection marker this backend knows"
            ),
        )),
    }
}

/// Maximum fixed argument count folded directly from `HostIntrinsic::Invoke` with `undefined`
/// receiver into a direct JS call `callee(a0, ...)`, avoiding `Reflect.apply` + array/slice
/// allocation.
const MAX_DIRECT_INVOKE_ARITY: usize = 4;

/// Emits a strict-mode direct call with `this === undefined`, preserving indirect-call semantics
/// when `callee` is a member/index reference or direct `eval`.
fn direct_invoke_expr(callee: Expr, args: Vec<Expr>) -> Expr {
    let needs_detach = matches!(callee, Expr::Member(..) | Expr::Index(..))
        || matches!(&callee, Expr::Ident(name) if name == "eval");
    let fn_expr = if needs_detach {
        jsast::seq(vec![jsast::num(0.0), callee])
    } else {
        callee
    };
    jsast::call(fn_expr, args)
}

/// Returns `true` iff `val` (lowered as `expr`) is statically proven to evaluate to JS `undefined`.
fn is_provably_undefined_host_val(cx: &JsCx<'_>, val: ValueId, expr: &Expr) -> bool {
    if matches!(expr, Expr::Undefined) {
        return true;
    }
    let mut cur = val;
    for _ in 0..8 {
        let Some(def) = cx.def_of(cur) else {
            return false;
        };
        match &def.kind {
            OpKind::Copy(inner) | OpKind::Move(inner) => cur = *inner,
            OpKind::Call {
                semantic: CallSemantic::Host(HostPayload::Marker { section, .. }),
                args,
                ..
            } if args.is_empty() => {
                return cx
                    .interns
                    .str(*section)
                    .and_then(HostIntrinsic::from_section)
                    == Some(HostIntrinsic::Undefined);
            }
            _ => return false,
        }
    }
    false
}

/// Returns `true` iff `val` is a pure, side-effect-free `&[T]` / `*const [T]` expression whose
/// statically known length is `0` (so skipping its materialization avoids allocating `$_c(_, 0)`).
fn is_pure_empty_slice_val(cx: &JsCx<'_>, val: ValueId) -> bool {
    let mut cur = val;
    for _ in 0..8 {
        let Some(def) = cx.def_of(cur) else {
            return false;
        };
        match &def.kind {
            OpKind::Copy(inner) | OpKind::Move(inner) => cur = *inner,
            OpKind::Const(tree) => {
                return match tree {
                    ConstTree::SliceAddress { length: 0, .. }
                    | ConstTree::StaticSlice { length: 0, .. } => true,
                    ConstTree::Slice(e) | ConstTree::Aggregate(e) => e.is_empty(),
                    ConstTree::Reference(inner) => {
                        matches!(
                            inner.as_ref(),
                            ConstTree::Slice(e) | ConstTree::Aggregate(e) if e.is_empty()
                        ) || matches!(
                            inner.as_ref(),
                            ConstTree::SliceAddress { length: 0, .. } | ConstTree::Unit
                        )
                    }
                    _ => false,
                };
            }
            OpKind::Cast {
                kind: CastKind::PointerCoercion | CastKind::Subtype,
                v: inner,
                ..
            } => {
                let inner_is_zero_arr_ref = cx.ty_of(*inner).ok().is_some_and(|ty| {
                    matches!(
                        cx.table.get(cx.table.peeled(ty)).map(|d| &d.kind),
                        Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. })
                            if matches!(
                                cx.table.get(cx.table.peeled(*pointee)).map(|d| &d.kind),
                                Some(TypeKind::Array { length: 0, .. })
                            )
                    )
                });
                if inner_is_zero_arr_ref && is_pure_value_chain(cx, *inner) {
                    return true;
                }
                return false;
            }
            OpKind::SliceView { ptr, len } => {
                let len_zero = cx.def_of(*len).is_some_and(|op| {
                    matches!(op.kind, OpKind::Const(ConstTree::Scalar { bits: 0, .. }))
                });
                return len_zero && is_pure_value_chain(cx, *ptr);
            }
            _ => return false,
        }
    }
    false
}

fn is_pure_value_chain(cx: &JsCx<'_>, mut val: ValueId) -> bool {
    for _ in 0..8 {
        let Some(def) = cx.def_of(val) else {
            return cx.func.params().contains(&val);
        };
        match &def.kind {
            OpKind::Const(_) => return true,
            OpKind::Copy(inner) | OpKind::Move(inner) => val = *inner,
            OpKind::BorrowView {
                root: mires_jir_ssa::repr::Root::Value(inner),
                ..
            }
            | OpKind::RawView {
                root: mires_jir_ssa::repr::Root::Value(inner),
                ..
            } => val = *inner,
            OpKind::BorrowView {
                root: mires_jir_ssa::repr::Root::Cell(_),
                ..
            }
            | OpKind::RawView {
                root: mires_jir_ssa::repr::Root::Cell(_),
                ..
            } => return true,
            OpKind::Aggregate { fields, .. } if fields.is_empty() => return true,
            _ => return false,
        }
    }
    false
}

/// Returns the statically known fixed element count `0..=MAX_DIRECT_INVOKE_ARITY` of a `&[JsValue]`
/// slice SSA value when determinable from its defining cast or `SliceView`.
fn fixed_slice_len_of(cx: &JsCx<'_>, mut val: ValueId) -> Option<usize> {
    for _ in 0..8 {
        let def = cx.def_of(val)?;
        match &def.kind {
            OpKind::Copy(inner) | OpKind::Move(inner) => val = *inner,
            OpKind::Cast {
                kind: CastKind::PointerCoercion | CastKind::Subtype,
                v: inner,
                ..
            } => {
                let inner_ty = cx.ty_of(*inner).ok()?;
                if let Some(
                    TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. },
                ) = cx.table.get(cx.table.peeled(inner_ty)).map(|d| &d.kind)
                {
                    if let Some(TypeKind::Array { length, .. }) =
                        cx.table.get(cx.table.peeled(*pointee)).map(|d| &d.kind)
                    {
                        let len = usize::try_from(*length).ok()?;
                        return (len <= MAX_DIRECT_INVOKE_ARITY).then_some(len);
                    }
                }
                return None;
            }
            OpKind::SliceView { len, .. } => {
                let len_op = cx.def_of(*len)?;
                if let OpKind::Const(ConstTree::Scalar { bits, .. }) = len_op.kind {
                    let n = usize::try_from(bits).ok()?;
                    return (n <= MAX_DIRECT_INVOKE_ARITY).then_some(n);
                }
                return None;
            }
            _ => return None,
        }
    }
    None
}

/// Lowers a fixed argument-array call after its private-storage proof.
pub fn lower_host(cx: &mut JsCx<'_>, op: &Op) -> Res<Expr> {
    let invalid = || decline(OpClass::Host, "unsupported payload-only host operation");
    let OpKind::Host {
        payload: HostPayload::Marker { section, .. },
        args,
    } = &op.kind
    else {
        return Err(invalid());
    };
    let intrinsic = cx
        .interns
        .str(*section)
        .and_then(HostIntrinsic::from_section)
        .filter(|intrinsic| matches!(intrinsic, HostIntrinsic::Invoke | HostIntrinsic::Construct))
        .ok_or_else(invalid)?;
    let array = args.last().ok_or_else(invalid)?;
    let Some(TypeKind::Array { length, .. }) = cx.table.get(cx.ty_of(*array)?).map(|ty| &ty.kind)
    else {
        return Err(invalid());
    };
    if intrinsic == HostIntrinsic::Invoke && args.len() == 3 {
        let callee = cx.expr_of(args[0])?;
        let receiver = cx.expr_of(args[1])?;
        if is_provably_undefined_host_val(cx, args[1], &receiver) {
            if *length == 0 {
                return Ok(direct_invoke_expr(callee, Vec::new()));
            }
            let arr_expr = cx.expr_of(args[2])?;
            let len = usize::try_from(*length).ok();
            if let Some(n) = len.filter(|&n| n <= MAX_DIRECT_INVOKE_ARITY) {
                match arr_expr {
                    Expr::Array(elems)
                        if elems.len() == n && elems.iter().all(|e| e.as_value().is_some()) =>
                    {
                        let direct_args = elems
                            .into_iter()
                            .filter_map(|e| match e {
                                jsast::ArgOrElem::Value(v) => Some(v),
                                jsast::ArgOrElem::Spread(_) => None,
                            })
                            .collect();
                        return Ok(direct_invoke_expr(callee, direct_args));
                    }
                    Expr::Ident(_) => {
                        let direct_args = (0..n)
                            .map(|i| jsast::index(arr_expr.clone(), jsast::num(i as f64)))
                            .collect();
                        return Ok(direct_invoke_expr(callee, direct_args));
                    }
                    other => {
                        let call = mires_jsast::host::HostCall::Invoke {
                            callee,
                            receiver,
                            args: mires_jsast::host::HostArgList::Array(other),
                        };
                        return Ok(call.lower());
                    }
                }
            }
            let call = mires_jsast::host::HostCall::Invoke {
                callee,
                receiver,
                args: mires_jsast::host::HostArgList::Array(arr_expr),
            };
            return Ok(call.lower());
        }
        let arr_expr = if *length == 0 {
            let empty = Expr::Array(Vec::new());
            if let Some(result) = op.result {
                cx.record_allocation_origin(result, &empty);
            }
            empty
        } else {
            cx.expr_of(args[2])?
        };
        let call = mires_jsast::host::HostCall::Invoke {
            callee,
            receiver,
            args: mires_jsast::host::HostArgList::Array(arr_expr),
        };
        return Ok(call.lower());
    }
    let mut arguments = args
        .iter()
        .map(|arg| cx.expr_of(*arg))
        .collect::<Res<Vec<_>>>()?;
    if *length == 0 {
        // Rust's zero-sized array carrier is erased. Reflect still requires a fresh object.
        let empty = Expr::Array(Vec::new());
        if let Some(result) = op.result {
            cx.record_allocation_origin(result, &empty);
        }
        *arguments.last_mut().ok_or_else(invalid)? = empty;
    }
    let call = match intrinsic {
        HostIntrinsic::Invoke => {
            let [callee, receiver, args]: [Expr; 3] = arguments
                .try_into()
                .map_err(|_| decline(OpClass::Host, "host operation Invoke takes 3 arguments"))?;
            mires_jsast::host::HostCall::Invoke {
                callee,
                receiver,
                args: mires_jsast::host::HostArgList::Array(args),
            }
        }
        HostIntrinsic::Construct => {
            let [ctor, args]: [Expr; 2] = arguments.try_into().map_err(|_| {
                decline(OpClass::Host, "host operation Construct takes 2 arguments")
            })?;
            mires_jsast::host::HostCall::Construct {
                ctor,
                args: mires_jsast::host::HostArgList::Array(args),
            }
        }
        _ => return Err(invalid()),
    };
    Ok(call.lower())
}

// ---------------------------------------------------------------------------------------------
// `mires.host.*`
// ---------------------------------------------------------------------------------------------

/// Lowers `HostIntrinsic::Invoke` marker calls, folding `undefined`-receiver calls with empty or
/// small fixed-arity (`0..=4`) argument slices directly to `callee(a0, ...)` without `Reflect.apply`.
fn lower_invoke_marker(cx: &mut JsCx<'_>, op: &Op, args: &[ValueId]) -> Res<Expr> {
    let mut seen_cse = BTreeSet::new();
    let callee_raw = cx.expr_of(args[0])?;
    let callee = host_argument_with_cse(cx, op, args[0], callee_raw, &mut seen_cse)?;
    let receiver_raw = cx.expr_of(args[1])?;
    let receiver = host_argument_with_cse(cx, op, args[1], receiver_raw, &mut seen_cse)?;
    if is_provably_undefined_host_val(cx, args[1], &receiver) {
        if is_pure_empty_slice_val(cx, args[2]) {
            return Ok(direct_invoke_expr(callee, Vec::new()));
        }
        let slice_raw = cx.expr_of(args[2])?;
        let slice_expr = host_argument(cx, args[2], slice_raw)?;
        if let Some(sl) = super::ptr::parse_slice_literal(&slice_expr) {
            if super::ast_util::is_zero_num(sl.off) {
                if let Some(n) = super::ast_util::exact_u32(sl.len)
                    .map(|v| v as usize)
                    .filter(|&n| n <= MAX_DIRECT_INVOKE_ARITY)
                {
                    if let Expr::Array(elems) = sl.buf {
                        if elems.len() == n && elems.iter().all(|e| e.as_value().is_some()) {
                            let direct_args =
                                elems.iter().filter_map(|e| e.as_value().cloned()).collect();
                            return Ok(direct_invoke_expr(callee, direct_args));
                        }
                    }
                }
            }
        }
        if matches!(slice_expr, Expr::Ident(_)) {
            if let Some(n) = fixed_slice_len_of(cx, args[2]) {
                let direct_args = (0..n)
                    .map(|i| {
                        let buf = ptr::prop(slice_expr.clone(), ptr::PtrProp::Buf);
                        let off = ptr::prop(slice_expr.clone(), ptr::PtrProp::Off);
                        let idx = if i == 0 {
                            off
                        } else {
                            jsast::binary(BinOp::Add, off, jsast::num(i as f64))
                        };
                        jsast::index(buf, idx)
                    })
                    .collect();
                return Ok(direct_invoke_expr(callee, direct_args));
            }
        }
        return mires_jsast::host::HostOperation::Invoke
            .bind(vec![callee, receiver, slice_expr])
            .map(mires_jsast::host::HostCall::lower)
            .map_err(|error| decline(OpClass::Host, error.to_string()));
    }
    let slice_raw = cx.expr_of(args[2])?;
    let slice_expr = host_argument(cx, args[2], slice_raw)?;
    mires_jsast::host::HostOperation::Invoke
        .bind(vec![callee, receiver, slice_expr])
        .map(mires_jsast::host::HostCall::lower)
        .map_err(|error| decline(OpClass::Host, error.to_string()))
}

/// Lowers one `mires-js` host marker.
fn host_marker(
    cx: &mut JsCx<'_>,
    op: &Op,
    intrinsic: HostIntrinsic,
    args: &[ValueId],
) -> Res<Expr> {
    if intrinsic.is_async_driver() {
        return future_driver(cx, op, intrinsic, args);
    }
    if intrinsic.is_host_box() {
        return super::host_box::lower_marker(cx, op, intrinsic, args);
    }
    if intrinsic.is_module_op() {
        return super::module_ops::lower_marker(cx, op, intrinsic, args);
    }
    if let HostIntrinsic::Map(map) = intrinsic {
        return map_marker(cx, op, map, args);
    }

    let wrong = |what: &str| Err(decline(OpClass::Host, format!("`{intrinsic}` {what}")));
    let values = |cx: &mut JsCx<'_>| -> Res<Vec<Expr>> {
        let mut seen_cse = BTreeSet::new();
        args.iter()
            .map(|arg| {
                let expr = cx.expr_of(*arg)?;
                host_argument_with_cse(cx, op, *arg, expr, &mut seen_cse)
            })
            .collect()
    };

    // The markers that read a closure rather than a value come first: their argument is a Rust
    // closure environment and what the host is handed is a thunk that calls its body.
    match intrinsic {
        HostIntrinsic::Callback0
        | HostIntrinsic::Callback1
        | HostIntrinsic::Callback2
        | HostIntrinsic::Callback3
        | HostIntrinsic::Callback4 => {
            let (closure, prev) = match args {
                [closure] => (*closure, None),
                [closure, prev] => (*closure, Some(*prev)),
                _ => return wrong("takes one closure and optional previous stabilized callback"),
            };
            let (setup, arrow, drop) = closure_thunk_and_drop_for_op(cx, Some(op), closure, true)?;
            let value = match drop {
                Some(drop_fn) => super::shim_call(ShimHelper::CbFn, vec![arrow, drop_fn]),
                None => arrow,
            };
            let value = match prev {
                Some(prev_val) => {
                    let prev_expr = cx.expr_of(prev_val)?;
                    super::shim_call(ShimHelper::CbReplace, vec![value, prev_expr])
                }
                None => value,
            };
            return Ok(super::ptr::sequenced(setup, value));
        }
        HostIntrinsic::CallbackMut | HostIntrinsic::Task => {
            let [closure] = args else {
                return wrong("takes one closure");
            };
            let (setup, arrow, _) = closure_thunk_for_op(cx, Some(op), *closure)?;
            let value = match intrinsic {
                HostIntrinsic::CallbackMut => {
                    jsast::rt_call(ShimHelper::CbMut.js_name(), vec![arrow])
                }
                HostIntrinsic::Task => jsast::rt_call(ShimHelper::HostTask.js_name(), vec![arrow]),
                _ => unreachable!(),
            };
            return Ok(super::ptr::sequenced(setup, value));
        }
        HostIntrinsic::CallbackOnce | HostIntrinsic::CallbackDisposable => {
            let [closure] = args else {
                return wrong("takes one closure");
            };
            let (setup, arrow, drop) = closure_thunk_and_drop_for_op(cx, Some(op), *closure, true)?;
            let mut arguments = vec![arrow];
            arguments.extend(drop);
            let rt_helper = match intrinsic {
                HostIntrinsic::CallbackOnce => ShimHelper::CbOnce,
                HostIntrinsic::CallbackDisposable => ShimHelper::CbDisposable,
                _ => unreachable!(),
            };
            return Ok(super::ptr::sequenced(
                setup,
                jsast::rt_call(rt_helper.js_name(), arguments),
            ));
        }
        HostIntrinsic::CallbackScoped
        | HostIntrinsic::CallbackScopedMut
        | HostIntrinsic::CallbackScopedOnce => {
            let [closure, scope] = args else {
                return wrong("takes a closure and a scope closure");
            };
            // `cb_scoped*` runs synchronously and revokes `wrapped` in `finally` before returning,
            // so neither `closure` nor `scope` can execute on a subsequent loop iteration.
            let (setup_f, f_arrow, _) = closure_thunk_with_opts(
                cx,
                Some(op),
                *closure,
                ClosureThunkOpts {
                    convert_params_in: true,
                    convert_result_out: true,
                    may_escape: false,
                    share_env_with_drop: false,
                    need_direct_call: false,
                },
            )?;
            // `scope` receives the wrapped JS callback and returns `Out` straight back to Rust
            // (`return scope(wrapped)`), so its result never crosses the JS host boundary.
            let (setup_scope, scope_arrow, _) = closure_thunk_with_opts(
                cx,
                Some(op),
                *scope,
                ClosureThunkOpts {
                    convert_params_in: false,
                    convert_result_out: false,
                    may_escape: false,
                    share_env_with_drop: false,
                    need_direct_call: false,
                },
            )?;
            let rt_helper = match intrinsic {
                HostIntrinsic::CallbackScoped => ShimHelper::CbScoped,
                HostIntrinsic::CallbackScopedMut => ShimHelper::CbScopedMut,
                HostIntrinsic::CallbackScopedOnce => ShimHelper::CbScopedOnce,
                _ => unreachable!(),
            };
            let call = jsast::rt_call(rt_helper.js_name(), vec![f_arrow, scope_arrow]);
            let mut seq = Vec::with_capacity(3);
            seq.extend(setup_f);
            seq.extend(setup_scope);
            if seq.is_empty() {
                return Ok(call);
            }
            seq.push(call);
            return Ok(jsast::seq(seq));
        }
        HostIntrinsic::Try => {
            let [closure] = args else {
                return wrong("takes one closure");
            };
            let (setup, arrow, drop) =
                closure_thunk_and_drop_for_op(cx, Some(op), *closure, false)?;
            let mut arguments = vec![arrow];
            arguments.extend(drop);
            return Ok(super::ptr::sequenced(
                setup,
                jsast::rt_call(ShimHelper::HostTry.js_name(), arguments),
            ));
        }
        HostIntrinsic::Settled => {
            let [value, closure] = args else {
                return wrong("takes a value and a closure");
            };
            let value = cx.expr_of(*value)?;
            let (setup, arrow, _) = closure_thunk_for_op(cx, Some(op), *closure)?;
            return Ok(super::ptr::sequenced(
                setup,
                jsast::rt_call(ShimHelper::Settled.js_name(), vec![value, arrow]),
            ));
        }
        HostIntrinsic::NoMemo => {
            if !args.is_empty() {
                return wrong("takes no arguments");
            }
            return Ok(jsast::undefined());
        }
        HostIntrinsic::ObjLit => return lower_obj_lit(cx, op, args),
        HostIntrinsic::ArrLit => return lower_arr_lit(cx, op, args),
        HostIntrinsic::SlotGet => return lower_slot_get(cx, op, args),
        HostIntrinsic::SlotSet => return lower_slot_set(cx, op, args),
        HostIntrinsic::PropGet => return lower_prop_get(cx, op, args),
        HostIntrinsic::PropSet => return lower_prop_set(cx, op, args),
        HostIntrinsic::SameCaptureIdentity => return lower_same_capture_identity(cx, args),
        HostIntrinsic::VecArr => {
            let [vec_id] = args else {
                return wrong("takes one Vec argument");
            };
            return Ok(jsast::rt_call(
                ShimHelper::NvToArr.js_name(),
                vec![cx.expr_of(*vec_id)?],
            ));
        }
        _ => {}
    }

    if cx.opts.is_optimized() && args.len() == 1 {
        match intrinsic {
            HostIntrinsic::IsString => {
                if let Some(known) = dominated_host_string_state(cx, op, args[0]) {
                    return Ok(jsast::boolean(known));
                }
            }
            HostIntrinsic::IsNull | HostIntrinsic::IsUndefined => {
                if is_dominated_host_object(cx, op, args[0])
                    || dominated_host_string_state(cx, op, args[0]) == Some(true)
                {
                    return Ok(jsast::boolean(false));
                }
            }
            HostIntrinsic::IsObject
            | HostIntrinsic::IsBoolean
            | HostIntrinsic::IsNumber
            | HostIntrinsic::IsBigInt
            | HostIntrinsic::IsFunction
                if dominated_host_string_state(cx, op, args[0]) == Some(true) =>
            {
                return Ok(jsast::boolean(false));
            }
            _ => {}
        }
    }

    if intrinsic == HostIntrinsic::Invoke && args.len() == 3 {
        return lower_invoke_marker(cx, op, args);
    }

    let values = values(cx)?;
    if let Some(operation) = mires_jsast::host::HostOperation::from_marker(intrinsic.marker_name())
    {
        return operation
            .bind(values)
            .map(mires_jsast::host::HostCall::lower)
            .map_err(|error| decline(OpClass::Host, error.to_string()));
    }
    let one = || -> Res<Expr> {
        values
            .first()
            .cloned()
            .ok_or_else(|| decline(OpClass::Host, format!("`{intrinsic}` takes one argument")))
    };
    match intrinsic {
        HostIntrinsic::IsError => Ok(jsast::rt_call(
            ShimHelper::HostIsError.js_name(),
            vec![one()?],
        )),
        HostIntrinsic::BadRead => {
            if values.len() > 2 {
                return wrong("takes at most two arguments");
            }
            Ok(jsast::rt_call(ShimHelper::HostBadRead.js_name(), values))
        }
        // A JavaScript Number has f64 precision. Reading one as Rust `f32` must round at the
        // boundary, before a comparison or move can observe extra precision.
        HostIntrinsic::Read => {
            let value = one()?;
            let Some(result) = op.result else {
                return Ok(value);
            };
            let guarantee = args
                .first()
                .map_or(StrGuarantee::None, |&src| value_str_guarantee(cx, src));
            boundary_value_with_guarantee(cx, cx.ty_of(result)?, value, guarantee)
        }
        HostIntrinsic::Throw => Ok(throw_expr(one()?)),
        other => Err(decline(
            OpClass::Host,
            format!("`{other}` is not a host marker this backend knows"),
        )),
    }
}

/// `throw value` as an expression: the statement wrapped in an immediately called arrow so it
/// can sit in operand position while preserving non-returning control flow.
fn throw_expr(value: Expr) -> Expr {
    jsast::call(
        jsast::arrow_block(Vec::new(), vec![jsast::throw(value)]),
        Vec::new(),
    )
}

/// Returns `true` iff `op` is a 2-arg `Object.assign(target, src)` extern call.
fn is_object_assign_2arg(cx: &JsCx<'_>, op: &Op) -> Option<(ValueId, ValueId)> {
    let OpKind::Call { args, .. } = &op.kind else {
        return None;
    };
    let [target, src] = args.as_slice() else {
        return None;
    };
    let Family::Extern(bytes) = family(cx, op)? else {
        return None;
    };
    let text = std::str::from_utf8(bytes).ok()?;
    let descriptor = Descriptor::decode(text).ok()?;
    if descriptor.acts_on_argument() || descriptor.is_variadic() {
        return None;
    }
    if !matches!(descriptor.op, JsOp::Call { .. }) {
        return None;
    }
    let Expr::Ident(root) = js_binding(&descriptor) else {
        return None;
    };
    let segments = descriptor.segments();
    let steps = segments.get(1..).unwrap_or_default();
    if root == "Object" && steps == ["assign"] {
        Some((*target, *src))
    } else {
        None
    }
}

/// If `op` is a pure transparent single-non-ZST-field wrapper / copy / move / same-peeled
/// transmute alias hop whose JS runtime value is strictly identical to its single non-ZST input
/// (never crossing a transparent union), returns `Some(input_v)`.
fn transparent_obj_alias_src_strict(cx: &JsCx<'_>, op: &Op) -> Option<ValueId> {
    match &op.kind {
        OpKind::Copy(s)
        | OpKind::Move(s)
        | OpKind::Cast {
            kind: CastKind::Subtype,
            v: s,
            ..
        } => Some(*s),
        OpKind::Cast {
            kind: CastKind::Transmute,
            v: s,
            from,
            to,
        } if cx.table.peeled(*from) == cx.table.peeled(*to)
            && !cx.table.crosses_transparent_union(*from)
            && !cx.table.crosses_transparent_union(*to) =>
        {
            Some(*s)
        }
        OpKind::Aggregate {
            ty,
            variant: 0,
            active_field: None,
            fields,
        } if !cx.table.crosses_transparent_union(*ty) => {
            let tf = cx.table.transparent_field(*ty)?;
            let inner_idx = tf.field.as_usize();
            let inner_v = *fields.get(inner_idx)?;
            let siblings_zst = fields
                .iter()
                .enumerate()
                .all(|(i, &fv)| i == inner_idx || cx.ty_of(fv).is_ok_and(|t| cx.table.is_zst(t)));
            siblings_zst.then_some(inner_v)
        }
        OpKind::Field {
            base,
            variant: None,
            field,
        } => {
            let bty = cx.ty_of(*base).ok()?;
            (!cx.table.crosses_transparent_union(bty)
                && cx
                    .table
                    .transparent_field(bty)
                    .is_some_and(|tf| tf.field.as_u32() == *field))
            .then_some(*base)
        }
        OpKind::Deref(ptr) => {
            if let Some(OpKind::BorrowView {
                root: mires_jir_ssa::repr::Root::Value(v),
                path,
                mutable: false,
            }) = cx.def_of(*ptr).map(|d| &d.kind)
            {
                if path.is_empty() {
                    return Some(*v);
                }
            }
            None
        }
        OpKind::Call { .. } | OpKind::Host { .. } => pure_identity_host_transfer_src(cx, op),
        _ => None,
    }
}

/// Peels `Copy`/`Move`/`Cast(Subtype)` and transparent single-non-ZST-field wrapper `Aggregate`/
/// `Field`/`Transmute` hops (such as `RestProps` <-> `JsObject` <-> `JsValue` <-> `HostHandle`)
/// back to the canonical root SSA value.
fn canonical_transparent_obj_root(cx: &JsCx<'_>, mut v: ValueId) -> ValueId {
    for _ in 0..16 {
        let Some(def) = cx.def_of(v) else {
            break;
        };
        let Some(src) = transparent_obj_alias_src_strict(cx, def) else {
            break;
        };
        if src == v {
            break;
        }
        v = src;
    }
    v
}

/// Returns `true` iff `op` is guaranteed not to throw and not to observe or mutate `target`.
fn is_pure_non_throwing_between_assign(
    cx: &JsCx<'_>,
    op: &Op,
    target_aliases: &BTreeSet<ValueId>,
    src_aliases: &BTreeSet<ValueId>,
) -> bool {
    let mut touches_target = false;
    op.kind.for_each_use(|u| {
        if target_aliases.contains(&u) {
            touches_target = true;
        }
    });
    if touches_target {
        return transparent_obj_alias_src_strict(cx, op).is_some()
            || matches!(
                &op.kind,
                OpKind::Drop {
                    glue: mires_object::jir::semantic::DropGlue::None,
                    ..
                }
            );
    }
    match &op.kind {
        OpKind::Copy(_)
        | OpKind::Move(_)
        | OpKind::Const(_)
        | OpKind::Aggregate { .. }
        | OpKind::BorrowView { .. }
        | OpKind::Field { .. }
        | OpKind::Discriminant(_)
        | OpKind::CellLoad(_)
        | OpKind::Cast {
            kind: CastKind::Subtype,
            ..
        }
        | OpKind::Drop {
            glue: mires_object::jir::semantic::DropGlue::None,
            ..
        } => true,
        OpKind::Unary {
            op:
                mires_object::jir::semantic::UnaryOp::Not
                | mires_object::jir::semantic::UnaryOp::PtrMetadata,
            ..
        } => true,
        OpKind::Binary {
            op:
                mires_object::jir::semantic::BinaryOp::Eq
                | mires_object::jir::semantic::BinaryOp::Ne
                | mires_object::jir::semantic::BinaryOp::Lt
                | mires_object::jir::semantic::BinaryOp::Le
                | mires_object::jir::semantic::BinaryOp::Gt
                | mires_object::jir::semantic::BinaryOp::Ge
                | mires_object::jir::semantic::BinaryOp::BitAnd
                | mires_object::jir::semantic::BinaryOp::BitOr
                | mires_object::jir::semantic::BinaryOp::BitXor,
            ..
        } => true,
        OpKind::Cast {
            kind: CastKind::Transmute,
            from,
            to,
            ..
        } => cx.table.peeled(*from) == cx.table.peeled(*to),
        OpKind::Deref(ptr) => cx.ty_of(*ptr).ok().is_some_and(|t| {
            matches!(
                cx.table.get(cx.table.peeled(t)).map(|d| &d.kind),
                Some(TypeKind::Reference { mutable: false, .. })
            )
        }),
        OpKind::Host { .. } => pure_identity_host_transfer_src(cx, op).is_some(),
        OpKind::Call { args, semantic, .. } => {
            if pure_identity_host_transfer_src(cx, op).is_some() {
                return true;
            }
            match family(cx, op) {
                Some(Family::Host(
                    HostIntrinsic::Undefined
                    | HostIntrinsic::Null
                    | HostIntrinsic::Erase
                    | HostIntrinsic::IsNull
                    | HostIntrinsic::IsUndefined
                    | HostIntrinsic::IsBoolean
                    | HostIntrinsic::IsNumber
                    | HostIntrinsic::IsString
                    | HostIntrinsic::IsObject
                    | HostIntrinsic::IsFunction
                    | HostIntrinsic::Truthy
                    | HostIntrinsic::StrictEq
                    | HostIntrinsic::SameCaptureIdentity
                    | HostIntrinsic::Callback0
                    | HostIntrinsic::Callback1
                    | HostIntrinsic::Callback2
                    | HostIntrinsic::Callback3
                    | HostIntrinsic::Callback4
                    | HostIntrinsic::CallbackOnce
                    | HostIntrinsic::CallbackDisposable,
                )) => true,
                Some(Family::Host(HostIntrinsic::PropSet)) => {
                    args.first().is_some_and(|a| src_aliases.contains(a))
                }
                None => matches!(
                    semantic,
                    CallSemantic::Standard(
                        StandardOperation::NativeStrAsStr
                            | StandardOperation::StringAsStr
                            | StandardOperation::StrLen
                            | StandardOperation::NativeStrLen
                            | StandardOperation::StringLen
                            | StandardOperation::VecLen
                            | StandardOperation::VecIsEmpty
                            | StandardOperation::VecAsSlice
                            | StandardOperation::NativeVecAsSlice
                    )
                ),
                _ => false,
            }
        }
        OpKind::NativeVec(nv) => matches!(
            nv.action,
            mires_jir_ssa::repr::NativeVecAction::Len { .. }
                | mires_jir_ssa::repr::NativeVecAction::IsEmpty { .. }
                | mires_jir_ssa::repr::NativeVecAction::AsSlice { .. }
        ),
        OpKind::SoaVec(soa) => matches!(
            soa.action,
            mires_jir_ssa::repr::SoaVecAction::AsSlice { .. }
                | mires_jir_ssa::repr::SoaVecAction::Capacity { .. }
                | mires_jir_ssa::repr::SoaVecAction::SliceGetUnchecked { .. }
        ),
        _ => false,
    }
}

/// Checks whether `src_root` is a dead temporary `HostIntrinsic::ObjLit` whose sole uses in the
/// entire function are static non-`"__proto__"` `PropSet` writes merged into a fresh unescaped
/// dominating `ObjLit` via `Object.assign(target, src)`.
struct DeadTempSrcAudit {
    obj_bb: mires_jir_ssa::repr::RBlockId,
    obj_oi: usize,
    assign_bb: mires_jir_ssa::repr::RBlockId,
    assign_oi: usize,
    target_v: ValueId,
    src_aliases: BTreeSet<ValueId>,
    prop_sets: Vec<(mires_jir_ssa::repr::RBlockId, usize)>,
    region_blocks: BTreeSet<mires_jir_ssa::repr::RBlockId>,
    obj_pair_count: usize,
}

/// Collects the single-entry, single-exit acyclic DAG region from `obj_bb` to `assign_bb`
/// (inclusive). Fails closed (`None`) if any path starting from `obj_bb` can exit, unwind
/// (`Invoke`), or loop before reaching `assign_bb`, or if any external/backedge enters a block
/// inside the region.
fn collect_acyclic_dag_region(
    func: &mires_jir_ssa::repr::Func,
    cfg: &crate::opt::cfg::Cfg,
    obj_bb: mires_jir_ssa::repr::RBlockId,
    assign_bb: mires_jir_ssa::repr::RBlockId,
) -> Option<BTreeSet<mires_jir_ssa::repr::RBlockId>> {
    if obj_bb == assign_bb {
        return Some(BTreeSet::from([obj_bb]));
    }
    if !cfg.doms.dominates(obj_bb, assign_bb) {
        return None;
    }
    // Iterative 3-color DFS from `obj_bb` stopping at `assign_bb`:
    // 0 = unvisited, 1 = on stack (gray), 2 = finished (black).
    let n = func.blocks.len();
    let mut color = vec![0u8; n];
    let mut region = BTreeSet::new();
    let mut stack: Vec<(mires_jir_ssa::repr::RBlockId, usize)> = Vec::new();
    color[obj_bb.0 as usize] = 1;
    region.insert(obj_bb);
    stack.push((obj_bb, 0));

    while let Some((cur, idx)) = stack.last_mut() {
        let b = *cur;
        if b == assign_bb {
            color[b.0 as usize] = 2;
            stack.pop();
            continue;
        }
        let term = &func.blocks[b].term;
        if !matches!(
            term,
            mires_jir_ssa::repr::RTerm::Goto(_) | mires_jir_ssa::repr::RTerm::Switch { .. }
        ) {
            return None;
        }
        let succs = term.successors();
        if succs.is_empty() {
            return None;
        }
        if *idx < succs.len() {
            let next = succs[*idx];
            *idx += 1;
            match color[next.0 as usize] {
                0 => {
                    color[next.0 as usize] = 1;
                    region.insert(next);
                    stack.push((next, 0));
                }
                1 => return None, // Cycle inside the region.
                _ => {}
            }
        } else {
            color[b.0 as usize] = 2;
            stack.pop();
        }
    }

    if !region.contains(&assign_bb) {
        return None;
    }
    for &b in &region {
        if b == obj_bb {
            continue;
        }
        if !cfg.doms.dominates(obj_bb, b) {
            return None;
        }
        if cfg.preds[b]
            .iter()
            .any(|p| *p == assign_bb || !region.contains(p))
        {
            return None;
        }
    }
    Some(region)
}

/// Collects blocks in `region_blocks` strictly reachable forward (stopping at `assign_bb`) from
/// any block that contains a forwarded write (`write_blocks`). Every op in a returned block executes
/// after at least one forwarded write on some path.
fn collect_post_write_blocks(
    func: &mires_jir_ssa::repr::Func,
    region_blocks: &BTreeSet<mires_jir_ssa::repr::RBlockId>,
    write_blocks: &BTreeSet<mires_jir_ssa::repr::RBlockId>,
    assign_bb: mires_jir_ssa::repr::RBlockId,
) -> BTreeSet<mires_jir_ssa::repr::RBlockId> {
    let mut post_write = BTreeSet::new();
    let mut work: Vec<mires_jir_ssa::repr::RBlockId> = write_blocks.iter().copied().collect();
    while let Some(b) = work.pop() {
        if b == assign_bb {
            continue;
        }
        for succ in func.blocks[b].term.successors() {
            if region_blocks.contains(&succ) && post_write.insert(succ) {
                work.push(succ);
            }
        }
    }
    post_write
}

/// Phase 1 of dead-temp `Object.assign(target, src)` forwarding: verifies `src_root` is a
/// static-key, non-`"__proto__"`, distinct-key `ObjLit` whose sole uses in the entire function
/// (modulo pure transparent wrapper aliases such as `RestProps` / `JsObject` / `JsValue`) are
/// static non-`"__proto__"` `PropSet`s inside a single-entry, single-exit acyclic DAG region
/// between `obj_bb` and `assign_bb`, followed by one `Object.assign(target, src)` in `assign_bb`.
fn audit_dead_temp_assign_src(cx: &JsCx<'_>, src_root: ValueId) -> Option<DeadTempSrcAudit> {
    let def = cx.def_of(src_root)?;
    let OpKind::Call { args: obj_args, .. } = &def.kind else {
        return None;
    };
    if !matches!(family(cx, def), Some(Family::Host(HostIntrinsic::ObjLit)))
        || !obj_args.len().is_multiple_of(2)
    {
        return None;
    }
    let mut seen_keys = BTreeSet::new();
    let (obj_pairs, _) = obj_args.as_chunks::<2>();
    for &[key_id, _] in obj_pairs {
        let static_key = super::module_ops::const_str_arg(cx, key_id)?;
        if static_key == "__proto__" || !seen_keys.insert(static_key) {
            return None;
        }
    }

    let (obj_bb, obj_oi) = cx.func.blocks.iter_enumerated().find_map(|(b, blk)| {
        blk.plain_ops
            .iter()
            .position(|o| o.result == Some(src_root))
            .map(|oi| (b, oi))
    })?;

    if !cx.func.blocks.iter().any(|blk| {
        blk.plain_ops
            .iter()
            .any(|o| is_object_assign_2arg(cx, o).is_some())
    }) {
        return None;
    }

    let mut src_aliases = BTreeSet::from([src_root]);
    loop {
        let mut grew = false;
        for blk in &cx.func.blocks {
            for op in &blk.plain_ops {
                if let Some(s) = transparent_obj_alias_src_strict(cx, op) {
                    if src_aliases.contains(&s) {
                        if let Some(res) = op.result {
                            grew |= src_aliases.insert(res);
                        }
                    }
                }
            }
        }
        if !grew {
            break;
        }
    }

    let mut prop_sets: Vec<(mires_jir_ssa::repr::RBlockId, usize)> = Vec::new();
    let mut assign_match: Option<(mires_jir_ssa::repr::RBlockId, usize, ValueId)> = None;

    for (cur_bb, cur_blk) in cx.func.blocks.iter_enumerated() {
        let mut term_uses_src = false;
        cur_blk.term.for_each_use(|u| {
            if src_aliases.contains(&u) {
                term_uses_src = true;
            }
        });
        if term_uses_src {
            return None;
        }
        if let Some(inv_op) = cur_blk.invoke_op() {
            let mut inv_uses_src = false;
            inv_op.kind.for_each_use(|u| {
                if src_aliases.contains(&u) {
                    inv_uses_src = true;
                }
            });
            if inv_uses_src {
                return None;
            }
        }
        for (oi, op) in cur_blk.plain_ops.iter().enumerate() {
            let mut uses_src = false;
            op.kind.for_each_use(|u| {
                if src_aliases.contains(&u) {
                    uses_src = true;
                }
            });
            if !uses_src {
                continue;
            }
            if cur_bb == obj_bb && oi <= obj_oi {
                return None;
            }
            if transparent_obj_alias_src_strict(cx, op).is_some()
                && op.result.is_some_and(|r| src_aliases.contains(&r))
            {
                continue;
            }
            match &op.kind {
                OpKind::Drop {
                    glue: mires_object::jir::semantic::DropGlue::None,
                    ..
                } => {}
                OpKind::Call { args, .. }
                    if matches!(family(cx, op), Some(Family::Host(HostIntrinsic::PropSet))) =>
                {
                    let [obj_a, key_v, val_v] = args.as_slice() else {
                        return None;
                    };
                    if !src_aliases.contains(obj_a)
                        || src_aliases.contains(key_v)
                        || src_aliases.contains(val_v)
                    {
                        return None;
                    }
                    let static_key = super::module_ops::const_str_arg(cx, *key_v)?;
                    if static_key == "__proto__" || !seen_keys.insert(static_key) {
                        return None;
                    }
                    prop_sets.push((cur_bb, oi));
                }
                OpKind::Call { .. } => {
                    let (target_v, src_a) = is_object_assign_2arg(cx, op)?;
                    if !src_aliases.contains(&src_a)
                        || src_aliases.contains(&target_v)
                        || assign_match.is_some()
                    {
                        return None;
                    }
                    assign_match = Some((cur_bb, oi, target_v));
                }
                _ => return None,
            }
        }
    }

    let (assign_bb, assign_oi, target_v) = assign_match?;
    if assign_bb != obj_bb && !obj_pairs.is_empty() {
        return None;
    }
    let cfg = crate::opt::cfg::Cfg::of(cx.func);
    let region_blocks = collect_acyclic_dag_region(cx.func, &cfg, obj_bb, assign_bb)?;
    for &(pbb, poi) in &prop_sets {
        if !region_blocks.contains(&pbb) {
            return None;
        }
        if pbb == obj_bb && poi <= obj_oi {
            return None;
        }
        if pbb == assign_bb && poi >= assign_oi {
            return None;
        }
    }

    Some(DeadTempSrcAudit {
        obj_bb,
        obj_oi,
        assign_bb,
        assign_oi,
        target_v,
        src_aliases,
        prop_sets,
        region_blocks,
        obj_pair_count: obj_pairs.len(),
    })
}

/// Walks from `(target_bb, target_oi)` through `target_bb` and any bounded chain of
/// single-predecessor unconditional `Goto` blocks (with zero block parameters, no `Invoke`, and
/// only pure non-aliasing intervening ops) to locate the first bound immutable SSA alias of
/// `target_root` (e.g. `ObjLit {}` in `bb7` -> `Field` / `RawToJs` in `bb12` -> bound `RawFromJs`
/// in `bb13`). Fails closed (`None`) on any branch, merge, cycle, call, or mutation along the
/// cross-block chain.
fn find_bound_target_alias_along_goto_chain(
    cx: &JsCx<'_>,
    cfg: &crate::opt::cfg::Cfg,
    target_root: ValueId,
    target_bb: mires_jir_ssa::repr::RBlockId,
    target_oi: usize,
    assign_bb: mires_jir_ssa::repr::RBlockId,
    assign_oi: usize,
) -> Option<(ValueId, mires_jir_ssa::repr::RBlockId, usize)> {
    let mut aliases = BTreeSet::from([target_root]);
    let mut visited = BTreeSet::from([target_bb]);
    let mut cur_bb = target_bb;
    let mut start_oi = target_oi + 1;

    for hop in 0..16usize {
        let blk = &cx.func.blocks[cur_bb];
        let limit = if cur_bb == assign_bb {
            assign_oi
        } else {
            blk.plain_ops.len()
        };
        let mut can_cross_goto = true;
        for (oi, op) in blk.plain_ops.iter().enumerate().take(limit).skip(start_oi) {
            if let Some(s) = transparent_obj_alias_src_strict(cx, op) {
                if aliases.contains(&s) {
                    if let Some(res) = op.result {
                        aliases.insert(res);
                        if is_bound_immutable_ssa_root(cx, res) {
                            return Some((res, cur_bb, oi));
                        }
                    }
                    continue;
                }
            }
            let mut touches_alias = false;
            op.kind.for_each_use(|u| {
                if aliases.contains(&u) {
                    touches_alias = true;
                }
            });
            let harmless_drop = matches!(
                op.kind,
                OpKind::Drop {
                    glue: mires_object::jir::semantic::DropGlue::None,
                    ..
                }
            );
            let pure_non_aliasing = !touches_alias
                && matches!(
                    op.kind,
                    OpKind::Const(_)
                        | OpKind::Copy(_)
                        | OpKind::Move(_)
                        | OpKind::Field { .. }
                        | OpKind::Aggregate { .. }
                        | OpKind::CellAlloc(_)
                        | OpKind::Cast {
                            kind: CastKind::Subtype,
                            ..
                        }
                );
            if !(harmless_drop || pure_non_aliasing) {
                if hop > 0 {
                    return None;
                }
                can_cross_goto = false;
            }
        }
        if !can_cross_goto || cur_bb == assign_bb || blk.invoke_op().is_some() {
            return None;
        }
        let mires_jir_ssa::repr::RTerm::Goto(next) = &blk.term else {
            return None;
        };
        if !next.args.is_empty() || cfg.preds[next.block].len() != 1 || !visited.insert(next.block)
        {
            return None;
        }
        cur_bb = next.block;
        start_oi = 0;
    }
    None
}

/// Audits whether `src_root` is a dead temporary `ObjLit` that is only populated via static
/// non-`"__proto__"` `PropSet` writes and merged into an unescaped dominating `ObjLit`
/// `target_root` via `Object.assign(target, src)`.
///
/// When this returns `Some(target_root)`, writes on `src_root` can be forwarded directly onto
/// `target_root` and the temporary `{}` + `Object.assign` call elided with identical JS semantics.
fn dead_temp_assign_target_for_obj_lit(cx: &JsCx<'_>, src_root: ValueId) -> Option<ValueId> {
    let audit = audit_dead_temp_assign_src(cx, src_root)?;
    let block = &cx.func.blocks[audit.assign_bb];

    let target_root = canonical_transparent_obj_root(cx, audit.target_v);
    if target_root == src_root || audit.src_aliases.contains(&target_root) {
        return None;
    }
    let target_def = cx.def_of(target_root)?;
    if !matches!(
        family(cx, target_def),
        Some(Family::Host(HostIntrinsic::ObjLit))
    ) {
        return None;
    }
    let (target_bb, target_oi) = cx.func.blocks.iter_enumerated().find_map(|(b, blk)| {
        blk.plain_ops
            .iter()
            .position(|o| o.result == Some(target_root))
            .map(|oi| (b, oi))
    })?;
    let cfg = crate::opt::cfg::Cfg::of(cx.func);
    // `target_root` (`ObjLit`) may itself be bound, or it may be single-use and inlined into a
    // chain of pure transparent wrappers (e.g. `RestProps(JsObject(HostHandle(ObjLit)))`, or
    // `Field -> RawToJs -> RawFromJs`) within `target_bb` or across single-predecessor
    // unconditional `Goto` blocks whose outer bound SSA variable holds the exact same JS object.
    let (target_emit, target_emit_bb, target_emit_oi) =
        if is_bound_immutable_ssa_root(cx, target_root) {
            (target_root, target_bb, target_oi)
        } else {
            find_bound_target_alias_along_goto_chain(
                cx,
                &cfg,
                target_root,
                target_bb,
                target_oi,
                audit.assign_bb,
                audit.assign_oi,
            )?
        };

    let target_dominates_point = |bb: mires_jir_ssa::repr::RBlockId, oi: usize| -> bool {
        if target_emit_bb == bb {
            target_emit_oi < oi
        } else {
            cfg.doms.dominates(target_emit_bb, bb)
        }
    };
    if !target_dominates_point(audit.assign_bb, audit.assign_oi) {
        return None;
    }
    if audit.obj_pair_count > 0 && !target_dominates_point(audit.obj_bb, audit.obj_oi) {
        return None;
    }
    for &(pbb, poi) in &audit.prop_sets {
        if !target_dominates_point(pbb, poi) {
            return None;
        }
    }

    // Collect the set of blocks strictly between `target_bb` and `audit.assign_bb` (excluding
    // `audit.assign_bb`) that can execute before `assign_oi`. Reject loops returning to
    // `audit.assign_bb` without passing through `target_bb`.
    let mut pre_blocks = BTreeSet::new();
    if target_bb != audit.assign_bb {
        let mut work = vec![audit.assign_bb];
        while let Some(cur) = work.pop() {
            for &pred in &cfg.preds[cur] {
                if pred == audit.assign_bb {
                    return None;
                }
                if pre_blocks.insert(pred) && pred != target_bb {
                    work.push(pred);
                }
            }
        }
        if !pre_blocks.contains(&target_bb) {
            return None;
        }
    }

    let mut target_aliases = BTreeSet::from([target_root]);
    let collect_aliases_in = |ops: &[Op], aliases: &mut BTreeSet<ValueId>| -> bool {
        let mut grew = false;
        for op in ops {
            if let Some(s) = transparent_obj_alias_src_strict(cx, op) {
                if aliases.contains(&s) {
                    if let Some(res) = op.result {
                        grew |= aliases.insert(res);
                    }
                }
            }
        }
        grew
    };
    let bb_start = if target_bb == audit.assign_bb {
        target_oi + 1
    } else {
        0
    };
    loop {
        let mut grew = false;
        for &b in &pre_blocks {
            let start = if b == target_bb { target_oi + 1 } else { 0 };
            grew |= collect_aliases_in(&cx.func.blocks[b].plain_ops[start..], &mut target_aliases);
        }
        grew |= collect_aliases_in(
            &block.plain_ops[bb_start..audit.assign_oi],
            &mut target_aliases,
        );
        if !grew {
            break;
        }
    }

    let target_loc = (target_bb, target_oi);
    if !verify_dead_temp_assign_region_purity(
        cx,
        src_root,
        &audit,
        target_loc,
        &pre_blocks,
        &target_aliases,
    ) {
        return None;
    }

    Some(target_emit)
}

/// Phase 2 of dead-temp `Object.assign(target, src)` forwarding: verifies that `target` is never
/// observed or mutated after any forwarded write, and that every op or inlined `Switch` scrutinee
/// after the earliest forwarded write is pure and non-throwing so partial-write atomicity and JS
/// property insertion order match `Object.assign(target, src)` identically.
fn verify_dead_temp_assign_region_purity(
    cx: &JsCx<'_>,
    src_root: ValueId,
    audit: &DeadTempSrcAudit,
    target_loc: (mires_jir_ssa::repr::RBlockId, usize),
    pre_blocks: &BTreeSet<mires_jir_ssa::repr::RBlockId>,
    target_aliases: &BTreeSet<ValueId>,
) -> bool {
    let (target_bb, target_oi) = target_loc;
    let block = &cx.func.blocks[audit.assign_bb];
    let bb_start = if target_bb == audit.assign_bb {
        target_oi + 1
    } else {
        0
    };

    let check_target_use_op = |op: &Op, allow_mutations: bool| -> bool {
        let mut uses_target = false;
        op.kind.for_each_use(|u| {
            if target_aliases.contains(&u) {
                uses_target = true;
            }
        });
        if !uses_target {
            return true;
        }
        if transparent_obj_alias_src_strict(cx, op).is_some()
            || matches!(
                &op.kind,
                OpKind::Drop {
                    glue: mires_object::jir::semantic::DropGlue::None,
                    ..
                }
            )
        {
            return true;
        }
        if !allow_mutations {
            return false;
        }
        match &op.kind {
            OpKind::Call { args, .. }
                if matches!(family(cx, op), Some(Family::Host(HostIntrinsic::PropSet))) =>
            {
                let [obj_a, key_v, val_v] = args.as_slice() else {
                    return false;
                };
                !target_aliases.contains(key_v)
                    && !target_aliases.contains(val_v)
                    && target_aliases.contains(obj_a)
                    && super::module_ops::const_str_arg(cx, *key_v)
                        .is_some_and(|k| k != "__proto__")
            }
            OpKind::Call { .. } => is_object_assign_2arg(cx, op).is_some_and(|(t_a, s_a)| {
                target_aliases.contains(&t_a) && !target_aliases.contains(&s_a)
            }),
            _ => false,
        }
    };

    let mut earliest_write_in_block: BTreeMap<mires_jir_ssa::repr::RBlockId, usize> =
        BTreeMap::new();
    if audit.obj_pair_count > 0 {
        earliest_write_in_block.insert(audit.obj_bb, audit.obj_oi);
    }
    for &(pbb, poi) in &audit.prop_sets {
        earliest_write_in_block
            .entry(pbb)
            .and_modify(|e| *e = (*e).min(poi))
            .or_insert(poi);
    }
    let write_blocks: BTreeSet<mires_jir_ssa::repr::RBlockId> =
        earliest_write_in_block.keys().copied().collect();
    let post_write_blocks = collect_post_write_blocks(
        cx.func,
        &audit.region_blocks,
        &write_blocks,
        audit.assign_bb,
    );

    let inline_val_pure = |val_id: ValueId| -> bool {
        !cx.is_inline(val_id)
            || cx.def_of(val_id).is_some_and(|vdef| {
                is_pure_non_throwing_between_assign(cx, vdef, target_aliases, &audit.src_aliases)
            })
    };

    for &b in pre_blocks {
        let blk = &cx.func.blocks[b];
        let start = if b == target_bb { target_oi + 1 } else { 0 };
        let no_mut_from = if post_write_blocks.contains(&b) {
            0
        } else {
            earliest_write_in_block
                .get(&b)
                .copied()
                .unwrap_or(usize::MAX)
        };
        let in_region = audit.region_blocks.contains(&b);
        for (oi, op) in blk.plain_ops.iter().enumerate().skip(start) {
            if !check_target_use_op(op, oi < no_mut_from) {
                return false;
            }
            if in_region
                && (post_write_blocks.contains(&b)
                    || earliest_write_in_block.get(&b).is_some_and(|&w| oi > w))
                && !is_pure_non_throwing_between_assign(cx, op, target_aliases, &audit.src_aliases)
            {
                return false;
            }
        }
        if blk
            .invoke_op()
            .is_some_and(|inv| !check_target_use_op(inv, no_mut_from == usize::MAX))
        {
            return false;
        }
        let mut term_uses_target = false;
        blk.term.for_each_use(|u| {
            if target_aliases.contains(&u) {
                term_uses_target = true;
            }
        });
        if term_uses_target {
            return false;
        }
        if in_region && (post_write_blocks.contains(&b) || earliest_write_in_block.contains_key(&b))
        {
            if let mires_jir_ssa::repr::RTerm::Switch { scrut, .. } = blk.term {
                if !inline_val_pure(scrut) {
                    return false;
                }
            }
        }
    }

    let assign_no_mut_from = if post_write_blocks.contains(&audit.assign_bb) {
        0
    } else {
        earliest_write_in_block
            .get(&audit.assign_bb)
            .copied()
            .unwrap_or(audit.assign_oi)
    };
    for (oi, op) in block.plain_ops.iter().enumerate() {
        if oi < bb_start || oi >= audit.assign_oi {
            continue;
        }
        if !check_target_use_op(op, oi < assign_no_mut_from) {
            return false;
        }
        if (post_write_blocks.contains(&audit.assign_bb)
            || earliest_write_in_block
                .get(&audit.assign_bb)
                .is_some_and(|&w| oi > w))
            && !is_pure_non_throwing_between_assign(cx, op, target_aliases, &audit.src_aliases)
        {
            return false;
        }
    }

    // Verify exception / partial-write atomicity after the first forwarded write.
    let total_writes = audit.obj_pair_count + audit.prop_sets.len();
    if audit.obj_pair_count > 1 {
        let Some(OpKind::Call { args: obj_args, .. }) = cx.def_of(src_root).map(|d| &d.kind) else {
            return false;
        };
        let (obj_pairs, _) = obj_args.as_chunks::<2>();
        if obj_pairs[1..]
            .iter()
            .any(|&[_, val_id]| !inline_val_pure(val_id))
        {
            return false;
        }
    }
    if total_writes >= 2 {
        for &(pbb, poi) in &audit.prop_sets {
            let is_after_earlier_write = audit.obj_pair_count > 0
                || post_write_blocks.contains(&pbb)
                || earliest_write_in_block.get(&pbb).is_some_and(|&w| poi > w);
            if is_after_earlier_write {
                if let OpKind::Call { args, .. } = &cx.func.blocks[pbb].plain_ops[poi].kind {
                    if !inline_val_pure(args[2]) {
                        return false;
                    }
                }
            }
        }
    }

    true
}

/// Lowers `mires.host.objlit(k0, v0, ...)` to a pure-AST JS object literal when all keys are
/// compile-time constant strings, or a temp-initialized comma sequence for dynamic keys.
///
/// When `op` constructs a dead temporary object whose only uses are static non-`"__proto__"`
/// `PropSet` writes immediately merged into a fresh unescaped `ObjLit` via `Object.assign(target,
/// temp)`, forwards any initial properties directly onto `target` and elides the temp object.
fn lower_obj_lit(cx: &mut JsCx<'_>, op: &Op, args: &[ValueId]) -> Res<Expr> {
    if !args.len().is_multiple_of(2) {
        return Err(decline(
            OpClass::Host,
            "`mires.host.objlit` takes an even number of key/value arguments",
        ));
    }
    if cx.opts.is_optimized() {
        if let Some(res) = op.result {
            if let Some(target_v) = dead_temp_assign_target_for_obj_lit(cx, res) {
                if args.is_empty() {
                    return Ok(jsast::undefined());
                }
                let mut seen_cse = BTreeSet::new();
                let target_expr = cx.expr_of(target_v)?;
                let (pairs, _) = args.as_chunks::<2>();
                let mut seq = Vec::with_capacity(pairs.len() + 1);
                for &[key_id, val_id] in pairs {
                    let static_key = super::module_ops::const_str_arg(cx, key_id)
                        .expect("verified static non-__proto__ key")
                        .to_owned();
                    let raw_val = cx.expr_of(val_id)?;
                    let val_expr = host_argument_with_cse(cx, op, val_id, raw_val, &mut seen_cse)?;
                    let assign_target = match jsast::PropName::try_new(static_key) {
                        Some(prop) if jsast::is_plain_ident(prop.as_str()) => {
                            jsast::AssignTarget::member_prop(target_expr.clone(), prop)
                        }
                        Some(prop) => jsast::AssignTarget::Index(
                            Box::new(target_expr.clone()),
                            Box::new(jsast::string(prop.into_string())),
                        ),
                        None => unreachable!("__proto__ rejected by dead_temp_assign_target"),
                    };
                    seq.push(jsast::assign(assign_target, val_expr));
                }
                seq.push(jsast::undefined());
                return Ok(jsast::seq(seq));
            }
        }
    }
    if args.is_empty() {
        return Ok(jsast::object(Vec::new()));
    }
    let pair_count = args.len() / 2;
    let mut static_keys: Vec<Option<String>> = Vec::with_capacity(pair_count);
    let mut key_exprs: Vec<Option<Expr>> = Vec::with_capacity(pair_count);
    let mut val_exprs: Vec<Expr> = Vec::with_capacity(pair_count);
    let mut all_static = true;
    let mut seen_cse = BTreeSet::new();

    let (pairs, _) = args.as_chunks::<2>();
    for &[key_id, val_id] in pairs {
        if let Some(static_key) = super::module_ops::const_str_arg(cx, key_id) {
            static_keys.push(Some(static_key.to_owned()));
            key_exprs.push(None);
        } else {
            let raw_key = cx.expr_of(key_id)?;
            let host_key = host_argument_with_cse(cx, op, key_id, raw_key, &mut seen_cse)?;
            if let Expr::Str(s) = host_key {
                static_keys.push(Some(s));
                key_exprs.push(None);
            } else {
                all_static = false;
                static_keys.push(None);
                key_exprs.push(Some(host_key));
            }
        }
        let raw_val = cx.expr_of(val_id)?;
        val_exprs.push(host_argument_with_cse(
            cx,
            op,
            val_id,
            raw_val,
            &mut seen_cse,
        )?);
    }

    if all_static {
        let entries = static_keys
            .into_iter()
            .zip(val_exprs)
            .map(|(key, val)| (key.expect("all objlit keys are static strings"), val))
            .collect();
        return Ok(jsast::object(entries));
    }

    let tmp_name = cx.alloc_temp();
    let tmp = jsast::id(tmp_name.clone());
    let mut seq = Vec::with_capacity(pair_count + 2);
    seq.push(jsast::assign(
        jsast::AssignTarget::ident(tmp_name),
        jsast::object(Vec::new()),
    ));
    for ((static_key, key_expr), val_expr) in static_keys.into_iter().zip(key_exprs).zip(val_exprs)
    {
        match (static_key, key_expr) {
            (Some(s), _) => match jsast::PropName::try_new(s) {
                Some(prop) if jsast::is_plain_ident(prop.as_str()) => {
                    seq.push(jsast::assign_member(tmp.clone(), prop, val_expr));
                }
                Some(prop) => {
                    seq.push(jsast::assign(
                        jsast::AssignTarget::Index(
                            Box::new(tmp.clone()),
                            Box::new(jsast::string(prop.into_string())),
                        ),
                        val_expr,
                    ));
                }
                None => {
                    seq.push(value::define_proto_prop(tmp.clone(), val_expr));
                }
            },
            (None, Some(k_expr)) => {
                seq.push(jsast::assign(
                    jsast::AssignTarget::Index(Box::new(tmp.clone()), Box::new(k_expr)),
                    val_expr,
                ));
            }
            (None, None) => unreachable!("objlit key is either static or dynamic"),
        }
    }
    seq.push(tmp);
    Ok(jsast::seq(seq))
}

/// Lowers `mires.host.arrlit(v0, v1, ...)` to a pure-AST JS array literal `[v0, v1, ...]`.
fn lower_same_capture_identity(cx: &mut JsCx<'_>, args: &[ValueId]) -> Res<Expr> {
    let [a_ref, b_ref] = args else {
        return Err(decline(
            OpClass::Host,
            "`mires.host.samecaptureidentity` takes two reference arguments",
        ));
    };
    let ref_ty = cx.ty_of(*a_ref)?;
    let Some(pointee_ty) = value::pointee_of(cx.table, ref_ty) else {
        return Err(decline(
            OpClass::Host,
            "`mires.host.samecaptureidentity` expects `&T` arguments",
        ));
    };
    if cx.table.is_zst(pointee_ty) {
        return Ok(jsast::boolean(true));
    }
    let walk_a = cx.pointee_place(*a_ref)?;
    let val_a = cx.read_place(&walk_a.place);
    let walk_b = cx.pointee_place(*b_ref)?;
    let val_b = cx.read_place(&walk_b.place);
    Ok(emit_capture_identity_eq(cx, pointee_ty, val_a, val_b, 0))
}

fn emit_object_is(a: Expr, b: Expr) -> Expr {
    jsast::method_call(jsast::id("Object"), "is", vec![a, b])
}

fn emit_capture_identity_eq(cx: &mut JsCx<'_>, ty: TypeId, a: Expr, b: Expr, depth: u8) -> Expr {
    let table = cx.table;
    if table.is_zst(ty) {
        return jsast::boolean(true);
    }
    if depth >= 4 {
        return emit_object_is(a, b);
    }
    if let Some(desc) = table.get(ty) {
        if matches!(
            desc.candidate(),
            mires_object::jir::types::RepresentationCandidate::Rc
                | mires_object::jir::types::RepresentationCandidate::Arc
        ) {
            return emit_rc_capture_identity_eq(cx, ty, a, b);
        }
        if desc.candidate() == mires_object::jir::types::RepresentationCandidate::String
            || desc.boundary_kind() == mires_object::jir::types::BoundaryKind::String
        {
            return emit_string_capture_identity_eq(cx, ty, a, b);
        }
        if desc.boundary_kind() != mires_object::jir::types::BoundaryKind::None {
            return emit_object_is(a, b);
        }
    }
    if let Some(inner) = table.transparent_field(ty) {
        return emit_capture_identity_eq(cx, inner.ty, a, b, depth + 1);
    }
    let peeled = table.peeled(ty);
    if cx
        .flat_fields_plan()
        .is_some_and(|p| p.get(table, ty).is_some() || p.get(table, peeled).is_some())
    {
        return emit_object_is(a, b);
    }
    let fields: Vec<(mires_object::jir::types::FieldKey, TypeId)> =
        match table.get(peeled).map(|d| &d.kind) {
            Some(TypeKind::Closure { upvars, .. }) => (0..upvars.len())
                .filter_map(|i| {
                    let fd = table.field(peeled, None, mires_object::jir::FieldIdx(i as u32))?;
                    (!table.is_zst(fd.ty)).then_some((fd.key, fd.ty))
                })
                .collect(),
            Some(TypeKind::Tuple(elems)) => (0..elems.len())
                .filter_map(|i| {
                    let fd = table.field(peeled, None, mires_object::jir::FieldIdx(i as u32))?;
                    (!table.is_zst(fd.ty)).then_some((fd.key, fd.ty))
                })
                .collect(),
            Some(TypeKind::Adt {
                kind: mires_object::jir::types::AdtKind::Struct { fields, .. },
                ..
            }) => {
                let mut non_zst = fields
                    .iter()
                    .filter(|f| !table.is_zst(f.ty))
                    .map(|f| (f.key, f.ty));
                match (non_zst.next(), non_zst.next()) {
                    (Some(sole), None) => vec![sole],
                    _ => return emit_object_is(a, b),
                }
            }
            _ => return emit_object_is(a, b),
        };
    if fields.is_empty() {
        return jsast::boolean(true);
    }
    if fields.len() == 1 {
        let (key, f_ty) = fields[0];
        let fa = value::field_expr(cx.interns, a, key);
        let fb = value::field_expr(cx.interns, b, key);
        return emit_capture_identity_eq(cx, f_ty, fa, fb, depth + 1);
    }
    let mut seq = Vec::new();
    let a_id = cx.bind_atom_seq(&mut seq, a);
    let b_id = cx.bind_atom_seq(&mut seq, b);
    let mut acc: Option<Expr> = None;
    for (key, f_ty) in fields {
        let fa = value::field_expr(cx.interns, a_id.to_expr(), key);
        let fb = value::field_expr(cx.interns, b_id.to_expr(), key);
        let cmp = emit_capture_identity_eq(cx, f_ty, fa, fb, depth + 1);
        acc = Some(match acc {
            None => cmp,
            Some(prev) => jsast::binary(BinOp::And, prev, cmp),
        });
    }
    let result = acc.unwrap_or_else(|| jsast::boolean(true));
    super::ptr::sequenced_vec(seq, result)
}

fn emit_string_capture_identity_eq(cx: &JsCx<'_>, str_ty: TypeId, a: Expr, b: Expr) -> Expr {
    if cx.heap().native_string_enabled() {
        return jsast::binary(
            BinOp::StrictEq,
            jsast::member(a, "s"),
            jsast::member(b, "s"),
        );
    }
    let boundary = super::export_boundary::BoundaryCx {
        table: cx.table,
        interns: cx.interns,
        heap: cx.heap(),
        str_repr: cx.str_repr,
    };
    let sa = super::export_boundary::string_rust_to_js_expr(&boundary, a, str_ty);
    let sb = super::export_boundary::string_rust_to_js_expr(&boundary, b, str_ty);
    jsast::binary(BinOp::StrictEq, sa, sb)
}

fn emit_rc_capture_identity_eq(cx: &mut JsCx<'_>, rc_ty: TypeId, a: Expr, b: Expr) -> Expr {
    let table = cx.table;
    if let Some(rc_inline) = super::call::native_rc::rc_cell_committed_op(table, cx.plans, rc_ty) {
        let (a_inner, b_inner) = if rc_inline.rc_direct {
            (a, b)
        } else {
            let ptr_field = super::call::native_rc::rc_ptr_field_name(table, cx.interns, rc_ty);
            (
                jsast::member(a, ptr_field.clone()),
                jsast::member(b, ptr_field),
            )
        };
        if matches!(
            rc_inline.rc_payload,
            Some(crate::plan::rc_cell::RcPayloadKind::Slice { .. })
        ) {
            let mut seq = Vec::new();
            let a_id = cx.bind_atom_seq(&mut seq, a_inner);
            let b_id = cx.bind_atom_seq(&mut seq, b_inner);
            let eq = jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::And,
                    emit_object_is(
                        mires_jsast::ptr::slot_buf(a_id.to_expr()),
                        mires_jsast::ptr::slot_buf(b_id.to_expr()),
                    ),
                    jsast::binary(
                        BinOp::StrictEq,
                        mires_jsast::ptr::slot_off(a_id.to_expr()),
                        mires_jsast::ptr::slot_off(b_id.to_expr()),
                    ),
                ),
                jsast::binary(
                    BinOp::StrictEq,
                    mires_jsast::ptr::slot_len(a_id.into_expr()),
                    mires_jsast::ptr::slot_len(b_id.into_expr()),
                ),
            );
            return super::ptr::sequenced_vec(seq, eq);
        }
        return emit_object_is(a_inner, b_inner);
    }
    let is_committed_native =
        cx.heap().native_rc_enabled() && cx.heap().is_native_rc_ty(table, rc_ty);
    if is_committed_native {
        let (a_inner, b_inner) = if table.is_indirect(rc_ty) {
            let ptr_field = super::call::native_rc::rc_ptr_field_name(table, cx.interns, rc_ty);
            (
                jsast::member(a, ptr_field.clone()),
                jsast::member(b, ptr_field),
            )
        } else {
            (a, b)
        };
        let pointee_unsized = table
            .get(rc_ty)
            .and_then(|d| match &d.kind {
                TypeKind::Adt { args, .. } => args.first().copied(),
                _ => None,
            })
            .is_some_and(|pt| {
                table
                    .get(table.peeled(pt))
                    .is_some_and(|d| !d.layout.is_sized())
            });
        if !pointee_unsized {
            return emit_object_is(a_inner, b_inner);
        }
        // Unsized `NativeRc` (`Rc<[T]>`, `Rc<str>`, `Rc<dyn Trait>`): `{ $p: cell, $m: meta }`.
        let mut seq = Vec::new();
        let a_id = cx.bind_atom_seq(&mut seq, a_inner);
        let b_id = cx.bind_atom_seq(&mut seq, b_inner);
        let eq = jsast::binary(
            BinOp::And,
            emit_object_is(
                jsast::member(a_id.to_expr(), mires_jsast::ptr::PTR),
                jsast::member(b_id.to_expr(), mires_jsast::ptr::PTR),
            ),
            emit_object_is(
                jsast::member(a_id.into_expr(), mires_jsast::ptr::META),
                jsast::member(b_id.into_expr(), mires_jsast::ptr::META),
            ),
        );
        return super::ptr::sequenced_vec(seq, eq);
    }

    // Baseline `Rc<T>` / `Arc<T>` (dev builds or `MIRES_NATIVE_RC=0`): walk statically typed
    // wrapper fields (`Rc.ptr` -> `NonNull.pointer` -> `*const RcInner<T>`) and compare the
    // underlying allocation pointer without ever touching arbitrary host/user objects.
    let mut cur_ty = rc_ty;
    let mut cur_a = a;
    let mut cur_b = b;
    for _ in 0..4 {
        if table.pointer_form(cur_ty).is_some() {
            break;
        }
        if let Some(tf) = table.transparent_field(cur_ty) {
            cur_ty = tf.ty;
            continue;
        }
        let Some(TypeKind::Adt {
            kind: mires_object::jir::types::AdtKind::Struct { fields, .. },
            ..
        }) = table.get(cur_ty).map(|d| &d.kind)
        else {
            break;
        };
        let mut non_zst = fields.iter().filter(|f| !table.is_zst(f.ty));
        let (Some(f), None) = (non_zst.next(), non_zst.next()) else {
            break;
        };
        cur_a = value::field_expr(cx.interns, cur_a, f.key);
        cur_b = value::field_expr(cx.interns, cur_b, f.key);
        cur_ty = f.ty;
    }
    let mut seq = Vec::new();
    let pa = cx.bind_atom_seq(&mut seq, cur_a);
    let pb = cx.bind_atom_seq(&mut seq, cur_b);
    let is_obj = |e: Expr| {
        jsast::binary(
            BinOp::And,
            jsast::binary(BinOp::StrictNe, e.clone(), jsast::null()),
            jsast::binary(
                BinOp::StrictEq,
                jsast::unary(jsast::UnOp::TypeOf, e),
                jsast::string("object"),
            ),
        )
    };
    let same_slot = |sa: Expr, sb: Expr| {
        jsast::binary(
            BinOp::Or,
            emit_object_is(sa.clone(), sb.clone()),
            jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::And, is_obj(sa.clone()), is_obj(sb.clone())),
                jsast::binary(
                    BinOp::And,
                    emit_object_is(
                        mires_jsast::ptr::slot_buf(sa.clone()),
                        mires_jsast::ptr::slot_buf(sb.clone()),
                    ),
                    jsast::binary(
                        BinOp::StrictEq,
                        mires_jsast::ptr::slot_off(sa),
                        mires_jsast::ptr::slot_off(sb),
                    ),
                ),
            ),
        )
    };
    let eq = match table.pointer_form(cur_ty) {
        Some(mires_object::jir::types::PointerForm::Slot) => {
            same_slot(pa.into_expr(), pb.into_expr())
        }
        Some(mires_object::jir::types::PointerForm::FatSlice) => jsast::binary(
            BinOp::And,
            same_slot(pa.to_expr(), pb.to_expr()),
            jsast::binary(
                BinOp::StrictEq,
                mires_jsast::ptr::slot_len(pa.into_expr()),
                mires_jsast::ptr::slot_len(pb.into_expr()),
            ),
        ),
        Some(mires_object::jir::types::PointerForm::FatDyn) => {
            let p_eq = same_slot(
                jsast::member(pa.to_expr(), mires_jsast::ptr::PTR),
                jsast::member(pb.to_expr(), mires_jsast::ptr::PTR),
            );
            let m_eq = emit_object_is(
                jsast::member(pa.to_expr(), mires_jsast::ptr::META),
                jsast::member(pb.to_expr(), mires_jsast::ptr::META),
            );
            jsast::binary(
                BinOp::Or,
                emit_object_is(pa.to_expr(), pb.to_expr()),
                jsast::binary(
                    BinOp::And,
                    jsast::binary(BinOp::And, is_obj(pa.into_expr()), is_obj(pb.into_expr())),
                    jsast::binary(BinOp::And, p_eq, m_eq),
                ),
            )
        }
        _ => emit_object_is(pa.into_expr(), pb.into_expr()),
    };
    super::ptr::sequenced_vec(seq, eq)
}

fn lower_arr_lit(cx: &mut JsCx<'_>, op: &Op, args: &[ValueId]) -> Res<Expr> {
    let mut seen_cse = BTreeSet::new();
    let elems = args
        .iter()
        .map(|arg| {
            let expr = cx.expr_of(*arg)?;
            host_argument_with_cse(cx, op, *arg, expr, &mut seen_cse)
        })
        .collect::<Res<Vec<Expr>>>()?;
    Ok(jsast::array(elems))
}

/// Lowers `arg` and converts any `&str` crossing to host UTF-16 text, applying `bstr_out` CSE.
fn lower_host_arg_cse(
    cx: &mut JsCx<'_>,
    op: &Op,
    arg: ValueId,
    seen_cse: &mut BTreeSet<BstrOutKey>,
) -> Res<Expr> {
    let expr = cx.expr_of(arg)?;
    host_argument_with_cse(cx, op, arg, expr, seen_cse)
}

/// Lowers `mires.host.slotget(arr, idx)` to `arr[idx]`.
fn lower_slot_get(cx: &mut JsCx<'_>, op: &Op, args: &[ValueId]) -> Res<Expr> {
    let [arr, idx] = args else {
        return Err(decline(
            OpClass::Host,
            "`mires.host.slotget` takes an array and an index",
        ));
    };
    let mut seen_cse = BTreeSet::new();
    let arr_expr = lower_host_arg_cse(cx, op, *arr, &mut seen_cse)?;
    let idx_expr = lower_host_arg_cse(cx, op, *idx, &mut seen_cse)?;
    Ok(Expr::Index(Box::new(arr_expr), Box::new(idx_expr)))
}

/// Lowers `mires.host.slotset(arr, idx, val)` to `arr[idx] = val`.
fn lower_slot_set(cx: &mut JsCx<'_>, op: &Op, args: &[ValueId]) -> Res<Expr> {
    let [arr, idx, val] = args else {
        return Err(decline(
            OpClass::Host,
            "`mires.host.slotset` takes an array, an index, and a value",
        ));
    };
    let mut seen_cse = BTreeSet::new();
    let arr_expr = lower_host_arg_cse(cx, op, *arr, &mut seen_cse)?;
    let idx_expr = lower_host_arg_cse(cx, op, *idx, &mut seen_cse)?;
    let val_expr = lower_host_arg_cse(cx, op, *val, &mut seen_cse)?;
    Ok(jsast::assign(
        jsast::AssignTarget::Index(Box::new(arr_expr), Box::new(idx_expr)),
        val_expr,
    ))
}

/// Lowers `mires.host.propget(obj, key)` to `obj.key` (plain ident) or `obj[key]`.
///
/// Uses `jsast::member` so reads out of inline object literals may fold.
fn lower_prop_get(cx: &mut JsCx<'_>, op: &Op, args: &[ValueId]) -> Res<Expr> {
    let [obj, key] = args else {
        return Err(decline(
            OpClass::Host,
            "`mires.host.propget` takes an object and a property key",
        ));
    };
    let mut seen_cse = BTreeSet::new();
    let obj_expr = lower_host_arg_cse(cx, op, *obj, &mut seen_cse)?;
    if let Some(static_key) = super::module_ops::const_str_arg(cx, *key) {
        return Ok(if jsast::is_plain_ident(static_key) {
            jsast::member(obj_expr, static_key.to_owned())
        } else {
            Expr::Index(Box::new(obj_expr), Box::new(jsast::string(static_key)))
        });
    }
    let key_expr = lower_host_arg_cse(cx, op, *key, &mut seen_cse)?;
    if let Expr::Str(s) = &key_expr {
        if jsast::is_plain_ident(s) {
            return Ok(jsast::member(obj_expr, s.clone()));
        }
    }
    Ok(Expr::Index(Box::new(obj_expr), Box::new(key_expr)))
}

/// Lowers `mires.host.propset(obj, key, val)` to `obj.key = val` (plain ident) or `obj[key] = val`.
fn lower_prop_set(cx: &mut JsCx<'_>, op: &Op, args: &[ValueId]) -> Res<Expr> {
    let [obj, key, val] = args else {
        return Err(decline(
            OpClass::Host,
            "`mires.host.propset` takes an object, a property key, and a value",
        ));
    };
    let effective_obj = if cx.opts.is_optimized() {
        dead_temp_assign_target_for_obj_lit(cx, canonical_transparent_obj_root(cx, *obj))
            .unwrap_or(*obj)
    } else {
        *obj
    };
    let mut seen_cse = BTreeSet::new();
    let obj_expr = lower_host_arg_cse(cx, op, effective_obj, &mut seen_cse)?;
    let target = if let Some(static_key) = super::module_ops::const_str_arg(cx, *key) {
        match jsast::PropName::from_str_checked(static_key) {
            Some(prop) if jsast::is_plain_ident(prop.as_str()) => {
                jsast::AssignTarget::member_prop(obj_expr, prop)
            }
            _ => {
                jsast::AssignTarget::Index(Box::new(obj_expr), Box::new(jsast::string(static_key)))
            }
        }
    } else {
        let key_expr = lower_host_arg_cse(cx, op, *key, &mut seen_cse)?;
        jsast::AssignTarget::index(obj_expr, key_expr)
    };
    let val_expr = lower_host_arg_cse(cx, op, *val, &mut seen_cse)?;
    Ok(jsast::assign(target, val_expr))
}

// ---------------------------------------------------------------------------------------------
// Closures
// ---------------------------------------------------------------------------------------------

/// The thunk a marker is handed for a closure argument, and the call inside it.
///
/// Answers the optional assignment that materializes an inline environment, the arrow
/// `(...$aN) => body(env, ...$aN)`, and the call `body(env, ...$aN)` alone.
///
/// The closure type's `DefinitionId` and the type's own id form the instance's [`ItemId`] (the
/// encoder builds one as `type_id_hash(instance.ty)`, which for a closure instance is the closure
/// type), and the item index answers with its JavaScript name and its parameter count.
///
/// # The arrow snapshots its environment inside a loop
///
/// An environment is a value the marker takes ownership of at the call. Two cases need care:
///
/// * an **inline** environment (`JsCx::expr_of` spells an inlined value at its use site) is first
///   assigned to a generated temporary, so the host cannot rebuild it when it runs the thunk — the
///   `Rc::clone` of an already scheduled task, run after the task had moved on;
/// * a **loop-reused** binding would be read again on a later turn, so every row's handler would
///   see the last row's environment. A hoisted temporary alone does not help because the loop
///   reuses that binding too. The arrow therefore receives its current value through an
///   immediately invoked wrapper.
///
#[expect(
    clippy::struct_excessive_bools,
    reason = "five orthogonal closure thunk emission flags bundled to keep helper signatures compact"
)]
#[derive(Clone, Copy)]
struct ClosureThunkOpts {
    convert_params_in: bool,
    convert_result_out: bool,
    may_escape: bool,
    share_env_with_drop: bool,
    need_direct_call: bool,
}

/// A bare identifier in a body with no cycle needs neither and is spelled directly. The call form
/// runs in the marker's own effect or accessor.
pub(super) fn closure_thunk_with(
    cx: &mut JsCx<'_>,
    closure: ValueId,
    convert_params_in: bool,
    convert_result_out: bool,
) -> Res<(Option<Expr>, Expr, Expr)> {
    closure_thunk_with_opts(
        cx,
        None,
        closure,
        ClosureThunkOpts {
            convert_params_in,
            convert_result_out,
            may_escape: false,
            share_env_with_drop: false,
            need_direct_call: true,
        },
    )
}

fn closure_thunk_for_op(
    cx: &mut JsCx<'_>,
    op: Option<&Op>,
    closure: ValueId,
) -> Res<(Option<Expr>, Expr, Expr)> {
    closure_thunk_with_opts(
        cx,
        op,
        closure,
        ClosureThunkOpts {
            convert_params_in: true,
            convert_result_out: true,
            may_escape: true,
            share_env_with_drop: false,
            need_direct_call: false,
        },
    )
}

struct ClosureThunkParts {
    setup: Option<Expr>,
    environment: Option<Expr>,
    needs_snapshot: bool,
    arrow: Expr,
    call: Expr,
}

fn closure_thunk_with_opts(
    cx: &mut JsCx<'_>,
    op: Option<&Op>,
    closure: ValueId,
    opts: ClosureThunkOpts,
) -> Res<(Option<Expr>, Expr, Expr)> {
    let parts = closure_thunk_parts(cx, op, closure, opts)?;
    Ok((parts.setup, parts.arrow, parts.call))
}

/// Lowers a closure argument into `(setup, arrow, drop)`, sharing any hoisted environment temp
/// between the invocation thunk and its drop callback (and snapshotting loop-reused environments
/// for escaping callbacks when `snapshot_drop_in_cycle` is set).
fn closure_thunk_and_drop_for_op(
    cx: &mut JsCx<'_>,
    op: Option<&Op>,
    closure: ValueId,
    may_escape: bool,
) -> Res<(Option<Expr>, Expr, Option<Expr>)> {
    let closure_ty = cx.ty_of(closure)?;
    let has_drop = glue_of_val(cx, closure_ty, Some(closure))?.is_some();
    let parts = closure_thunk_parts(
        cx,
        op,
        closure,
        ClosureThunkOpts {
            convert_params_in: true,
            convert_result_out: true,
            may_escape,
            share_env_with_drop: has_drop,
            need_direct_call: false,
        },
    )?;
    let drop = if has_drop {
        closure_drop_with_env(
            cx,
            closure,
            parts.environment.as_ref(),
            may_escape && parts.needs_snapshot,
        )?
    } else {
        None
    };
    Ok((parts.setup, parts.arrow, drop))
}

fn closure_thunk_parts(
    cx: &mut JsCx<'_>,
    op: Option<&Op>,
    closure: ValueId,
    opts: ClosureThunkOpts,
) -> Res<ClosureThunkParts> {
    let ty = cx.ty_of(closure)?;
    let (name, arity, param_tys, result_ty, has_environment) =
        closure_item(cx, ty, opts.convert_params_in, opts.convert_result_out)?;
    let params: Vec<String> = (0..arity).map(|index| format!("$a{index}")).collect();
    let (raw_env, needs_hoist) = if has_environment {
        let value = cx.expr_of(closure)?;
        match value {
            Expr::Ident(_) | Expr::Undefined => (Some(value), false),
            _ if cx.table.is_zst(ty) && !super::ast_util::expr_has_side_effect(&value) => {
                (Some(jsast::undefined()), false)
            }
            other => (Some(other), true),
        }
    } else {
        (None, false)
    };

    let needs_snapshot = opts.may_escape
        && raw_env
            .as_ref()
            .is_some_and(|env| !matches!(env, Expr::Undefined))
        && closure_needs_cycle_snapshot(cx, op, closure, needs_hoist);

    // When a snapshot IIFE `(($c) => ...)(env)` is the sole consumer of an inline environment
    // expression (no drop callback sharing the binding and no direct `parts.call` consumer), pass
    // the inline expression directly to the IIFE without allocating a redundant single-use temp.
    let direct_snapshot_inline =
        needs_snapshot && needs_hoist && !opts.share_env_with_drop && !opts.need_direct_call;

    let (setup, environment) = match raw_env {
        Some(value) if needs_hoist && !direct_snapshot_inline => {
            let held_name = cx.alloc_temp();
            let held = jsast::id(held_name.clone());
            (
                Some(jsast::assign(jsast::AssignTarget::ident(held_name), value)),
                Some(held),
            )
        }
        other => (None, other),
    };

    let convert_params = || -> Res<Vec<Expr>> {
        if !opts.convert_params_in {
            return Ok(params.iter().cloned().map(jsast::id).collect());
        }
        params
            .iter()
            .zip(&param_tys)
            .map(|(param, param_ty)| {
                crossing(
                    cx,
                    *param_ty,
                    jsast::id(param.clone()),
                    crate::lower::bstr::Crossing::In,
                )
            })
            .collect()
    };
    let convert_result = |call_expr: Expr| -> Res<Expr> {
        if !opts.convert_result_out {
            return Ok(call_expr);
        }
        match result_ty {
            Some(res_ty) => crossing(cx, res_ty, call_expr, crate::lower::bstr::Crossing::Out),
            None => Ok(call_expr),
        }
    };

    let call = if opts.need_direct_call {
        let mut raw_arguments = Vec::with_capacity(arity + 1);
        raw_arguments.extend(environment.clone());
        raw_arguments.extend(params.iter().cloned().map(jsast::id));
        convert_result(jsast::call(jsast::id(name.clone()), raw_arguments))?
    } else {
        jsast::undefined()
    };

    let arrow = match environment.clone().filter(|_| needs_snapshot) {
        Some(captured) => {
            let mut arguments = Vec::with_capacity(arity + 1);
            arguments.push(jsast::id(CAPTURED_ENVIRONMENT));
            arguments.extend(convert_params()?);
            let inner_call = convert_result(jsast::call(jsast::id(name), arguments))?;
            let inner = jsast::arrow(params, inner_call);
            jsast::call(
                jsast::arrow(vec![CAPTURED_ENVIRONMENT.to_owned()], inner),
                vec![captured],
            )
        }
        None => {
            let mut arguments = Vec::with_capacity(arity + 1);
            arguments.extend(environment.clone());
            arguments.extend(convert_params()?);
            let arrow_call = convert_result(jsast::call(jsast::id(name), arguments))?;
            jsast::arrow(params, arrow_call)
        }
    };
    Ok(ClosureThunkParts {
        setup,
        environment,
        needs_snapshot,
        arrow,
        call,
    })
}

fn op_block_of(cx: &JsCx<'_>, op: &Op) -> Option<mires_jir_ssa::repr::RBlockId> {
    if let Some(res) = op.result {
        if let Some((block, _)) = cx.def_loc(res) {
            return Some(mires_jir_ssa::repr::RBlockId(block));
        }
    }
    for (bid, block) in cx.func.blocks.iter_enumerated() {
        if block.all_ops().any(|cand| std::ptr::eq(cand, op)) {
            return Some(bid);
        }
    }
    None
}

fn value_def_block(cx: &JsCx<'_>, v: ValueId) -> Option<mires_jir_ssa::repr::RBlockId> {
    if let Some((block, _)) = cx.def_loc(v) {
        return Some(mires_jir_ssa::repr::RBlockId(block));
    }
    for (bid, block) in cx.func.blocks.iter_enumerated() {
        if block.params.contains(&v) {
            return Some(bid);
        }
    }
    None
}

/// Whether a closure thunk's captured JS environment binding may be overwritten by a subsequent
/// loop iteration after the thunk is created.
///
/// Only thunks created inside a directed cycle (loop SCC) whose captured binding is reassigned on
/// each iteration need an IIFE snapshot `(c => (...args) => fn(c, ...args))(env)`. Thunks created
/// outside all cycles—or inside a cycle when capturing a non-inlined SSA value defined outside all
/// cycles—can capture their binding directly because JS local coalescing excludes arrow captures.
fn closure_needs_cycle_snapshot(
    cx: &JsCx<'_>,
    op: Option<&Op>,
    closure: ValueId,
    has_setup: bool,
) -> bool {
    let n = cx.func.blocks.len();
    if n == 0 {
        return false;
    }
    let cyclic = crate::analysis::graph::cyclic_nodes(n, |b| {
        cx.func.blocks[mires_jir_ssa::repr::RBlockId(b as u32)]
            .term
            .successors()
            .into_iter()
            .map(|id| id.0 as usize)
            .filter(|&succ| succ < n)
    });
    if !cyclic.iter().any(|&in_cycle| in_cycle) {
        return false;
    }
    let Some(op_bb) = op.and_then(|op| op_block_of(cx, op)) else {
        return true;
    };
    if !cyclic[op_bb.0 as usize] {
        return false;
    }
    if !has_setup
        && !cx.is_inline(closure)
        && value_def_block(cx, closure).is_some_and(|def_bb| !cyclic[def_bb.0 as usize])
    {
        return false;
    }
    true
}

type ClosureItem = (String, usize, Vec<TypeId>, Option<TypeId>, bool);

/// The JavaScript name, the splatted arity and whether it takes an environment, of the body a
/// closure or function-item value calls.
fn closure_item(
    cx: &JsCx<'_>,
    ty: TypeId,
    convert_params_in: bool,
    convert_result_out: bool,
) -> Res<ClosureItem> {
    let peeled = cx.table.peeled(ty);
    let (definition, sig_id, has_environment) = match value::kind(cx.table, peeled) {
        Some(TypeKind::Closure { def, .. }) => (*def, None, true),
        Some(TypeKind::FnDef { def, sig, .. }) => (*def, Some(*sig), false),
        _ => {
            return Err(decline(
                OpClass::Host,
                "a host marker was given a value that is neither a closure nor a function item",
            ));
        }
    };
    let item = ItemId {
        definition,
        instantiation: peeled.0,
    };
    let Some(entry) = cx.plans.items.get(&item) else {
        return Err(decline(
            OpClass::Host,
            "the closure a host marker was given has no item in this program",
        ));
    };
    // A closure body takes its environment and then the elements a caller splats out of the
    // `"rust-call"` tuple; `AbiSignature::parameters` already counts the tuple as its arity.
    let Some(params) = entry.params else {
        return Err(decline(
            OpClass::Host,
            "the closure a host marker was given records no parameter shape",
        ));
    };
    let arity = params
        .saturating_sub(usize::from(has_environment))
        .saturating_sub(usize::from(entry.caller_location));
    if !convert_params_in && !convert_result_out {
        return Ok((entry.name.clone(), arity, Vec::new(), None, has_environment));
    }
    let mut result_ty = entry.result;
    let param_tys = if !convert_params_in {
        if !has_environment {
            if let Some(sig) = sig_id.and_then(|id| cx.interns.sigs.get(id)) {
                if sig.spread_arity().is_none() && sig.inputs.len() >= arity {
                    result_ty = Some(sig.output);
                }
            }
        }
        Vec::new()
    } else if has_environment {
        let user_end = entry
            .arguments
            .len()
            .saturating_sub(usize::from(entry.caller_location));
        let user_args = entry.arguments.get(1..user_end).unwrap_or(&[]);
        if user_args.len() == 1 {
            match value::kind(cx.table, cx.table.peeled(user_args[0])) {
                Some(TypeKind::Tuple(elems)) if elems.len() == arity => elems.clone(),
                _ if arity == 1 => vec![user_args[0]],
                _ if arity == 0 => Vec::new(),
                _ => {
                    return Err(decline(
                        OpClass::Host,
                        "closure parameter shape disagrees with its arity",
                    ));
                }
            }
        } else if user_args.len() == arity {
            user_args.to_vec()
        } else if arity == 0 {
            Vec::new()
        } else {
            return Err(decline(
                OpClass::Host,
                "closure parameter count disagrees with its arity",
            ));
        }
    } else if let Some(sig) = sig_id.and_then(|id| cx.interns.sigs.get(id)) {
        if sig.spread_arity().is_none() && sig.inputs.len() >= arity {
            result_ty = Some(sig.output);
            sig.inputs[..arity].to_vec()
        } else if entry.arguments.len() >= arity {
            entry.arguments[..arity].to_vec()
        } else {
            return Err(decline(
                OpClass::Host,
                "function item parameter count disagrees with its arity",
            ));
        }
    } else if entry.arguments.len() >= arity {
        entry.arguments[..arity].to_vec()
    } else {
        return Err(decline(
            OpClass::Host,
            "function item parameter count disagrees with its arity",
        ));
    };
    Ok((
        entry.name.clone(),
        arity,
        param_tys,
        result_ty,
        has_environment,
    ))
}

/// Collects `Rc<T>` / `Arc<T>` types committed to `rcfree` from `cx.rc_cell_ops` + `cx.items`.
pub(super) fn committed_rcfree_types(cx: &JsCx<'_>) -> BTreeSet<TypeId> {
    let mut out = BTreeSet::new();
    let Some(rc_cell_ops) = cx.plans.repr.rc_cell_ops else {
        return out;
    };
    for entry in cx.plans.items.values() {
        let Some(inline) = rc_cell_ops.get(entry.name.as_str()) else {
            continue;
        };
        if !inline
            .rc_payload
            .as_ref()
            .is_some_and(crate::plan::rc_cell::RcPayloadKind::is_rcfree)
        {
            continue;
        }
        let rc_ty = match inline.op {
            StandardOperation::RcNew
            | StandardOperation::RcClone
            | StandardOperation::RcFromVec
            | StandardOperation::RcFromSliceCopy
            | StandardOperation::RcFromBox
            | StandardOperation::RcFromStr
            | StandardOperation::RcFromString => entry.result,
            StandardOperation::RcDeref
            | StandardOperation::RcDrop
            | StandardOperation::RcSameAlloc
            | StandardOperation::RcPtrEq => entry
                .arguments
                .first()
                .and_then(|&arg| value::pointee_of(cx.table, arg)),
            _ => None,
        };
        if let Some(ty) = rc_ty {
            out.insert(ty);
        }
    }
    out
}

/// Structural drop check extending `ty_effectively_needs_drop_for_heap` with committed native
/// collections (`NativeMap`/`NativeSet`/`NativeBTreeMap`/`NativeBTreeSet`) and `Utf16StrPlan`
/// `[u16]` containers so host callback `FinalizationRegistry` registration is elided whenever
/// dropping `ty` is provably a no-op under all active link-time plans.
fn ty_needs_observable_drop_in_cx(
    cx: &JsCx<'_>,
    ty: TypeId,
    effective_heap: &crate::analysis::heap::HeapPlan,
    committed_rcfree: &BTreeSet<TypeId>,
) -> bool {
    if !crate::analysis::heap::ty_effectively_needs_drop_for_heap(
        cx.table,
        ty,
        effective_heap,
        committed_rcfree,
    ) {
        return false;
    }
    let committed_collections = cx.plans.repr.committed_collections;
    let utf16_enabled = cx.utf16_str_enabled();
    let has_extra_native_vec =
        cx.plans.heap.native_vec_enabled() && !effective_heap.native_vec_enabled();
    if committed_collections.is_none_or(BTreeMap::is_empty)
        && !utf16_enabled
        && !has_extra_native_vec
    {
        return true;
    }
    let mut visited = BTreeSet::new();
    let mut work = vec![ty];
    while let Some(cur) = work.pop() {
        if !visited.insert(cur) {
            continue;
        }
        if !crate::analysis::heap::ty_effectively_needs_drop_for_heap(
            cx.table,
            cur,
            effective_heap,
            committed_rcfree,
        ) {
            continue;
        }
        if utf16_enabled
            && (crate::analysis::utf16_str::is_u16_vec_ty(cx.table, cur)
                || crate::analysis::utf16_str::is_u16_box_slice_ty(cx.table, cur)
                || crate::analysis::utf16_str::is_u16_rc_slice_ty(cx.table, cur))
        {
            continue;
        }
        let peeled = cx.table.peeled(cur);
        if let Some(kind) =
            committed_collections.and_then(|cols| cols.get(&cur).or_else(|| cols.get(&peeled)))
        {
            let Some(TypeKind::Adt { args, .. }) = cx.table.get(peeled).map(|d| &d.kind) else {
                return true;
            };
            let checked_args = match kind {
                crate::lower::semantic_ops::map::NativeCollectionKind::BTreeMap
                | crate::lower::semantic_ops::map::NativeCollectionKind::StdHashMap
                | crate::lower::semantic_ops::map::NativeCollectionKind::HostHashMap => {
                    if args.len() < 2 {
                        return true;
                    }
                    &args[..2]
                }
                crate::lower::semantic_ops::map::NativeCollectionKind::StdHashSet => {
                    if args.is_empty() {
                        return true;
                    }
                    &args[..1]
                }
            };
            work.extend(checked_args.iter().copied());
            continue;
        }
        let Some(desc) = cx.table.get(cur) else {
            return true;
        };
        // Global `Vec<T, Global>` under `native_vec` needs no observable Rust drop beyond its
        // element type `T` (checked directly via final `HeapPlan::native_vec_enabled`).
        if cx.plans.heap.native_vec_enabled()
            && desc.candidate() == RepresentationCandidate::Vec
            && desc.allocator() == mires_object::jir::types::AllocatorIdentity::Global
        {
            if let Some(elem) = crate::analysis::heap::global_vec_elem_ty(cx.table, peeled) {
                work.push(elem);
                continue;
            }
        }
        if desc.layout.has_own_drop() {
            return true;
        }
        match &desc.kind {
            TypeKind::Tuple(elems) if !elems.is_empty() => work.extend(elems.iter().copied()),
            TypeKind::Array { element, .. } | TypeKind::Slice(element) => work.push(*element),
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } if !fields.is_empty() => work.extend(fields.iter().map(|f| f.ty)),
            TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } if variants.iter().any(|v| !v.fields.is_empty()) => {
                for v in variants {
                    work.extend(v.fields.iter().map(|f| f.ty));
                }
            }
            TypeKind::Closure { upvars, .. } if !upvars.is_empty() => {
                work.extend(upvars.iter().copied());
            }
            _ => return true,
        }
    }
    false
}

/// Whether dropping a value of `ty` can execute any observable drop effect under the active
/// `HeapPlan`, committed `rcfree` types, committed native collections, and `Utf16StrPlan`.
pub(super) fn needs_observable_drop(cx: &JsCx<'_>, ty: TypeId) -> bool {
    if !cx
        .table
        .get(ty)
        .is_some_and(|desc| desc.layout.needs_drop())
    {
        return false;
    }
    let heap = cx.heap();
    let no_vec_heap;
    let effective_heap = if heap.non_rc_raw_alloc_reachable() && heap.native_vec_enabled() {
        no_vec_heap = heap.without_native_vec();
        &no_vec_heap
    } else {
        heap
    };
    let committed_rcfree = if cx.plans.repr.rc_cell_ops.is_some() {
        committed_rcfree_types(cx)
    } else {
        BTreeSet::new()
    };
    ty_needs_observable_drop_in_cx(cx, ty, effective_heap, &committed_rcfree)
}

/// Whether `glue` is already proven to be a no-op drop function by active link-time plans.
pub(super) fn is_known_noop_drop_glue(cx: &JsCx<'_>, glue: &str) -> bool {
    if cx
        .plans
        .readonly_callees
        .is_some_and(|ro| super::host_box::HostBoxStreamlineKey::NoopDropGlue.contains(ro, glue))
    {
        return true;
    }
    if cx.plans.soa.is_some_and(|soa| {
        !soa.is_empty() && soa.is_noop_drop_fn(&mires_object::item::JsName::new(glue.to_owned()))
    }) {
        return true;
    }
    cx.plans.repr.rc_cell_ops.is_some_and(|ops| {
        ops.get(glue).is_some_and(|inline| {
            inline
                .rc_payload
                .as_ref()
                .is_some_and(crate::plan::rc_cell::RcPayloadKind::is_rcfree)
                && inline.op == StandardOperation::RcDrop
        })
    })
}

/// Whether `ty` (or a specific local SSA `val` of type `ty`) can execute any observable drop
/// effect under the active `HeapPlan` and committed `rcfree` types.
///
/// When `val` is `Some(v)`, traces bounded-depth local `Aggregate` / `Copy` / `Move` /
/// `Cast(PointerCoercion(Unsize) | Subtype)` / `Box::new` / `Rc::new` chains within `cx.func`
/// through `Freeze` (interior-mutability-free) types with no custom `impl Drop`. When a local
/// `Box<dyn Trait>` or committed `rcfree` `Rc<dyn Trait>` originates from a local `Unsize`
/// coercion of concrete type `C`, checks `C` instead of falling back to global CHA. Fails closed
/// to type-based analysis on `BlockParam`, `CellLoad`, arbitrary `Call`, `!Freeze` (`UnsafeCell`),
/// or custom `Drop`.
pub(super) fn needs_observable_drop_val(cx: &JsCx<'_>, ty: TypeId, val: Option<ValueId>) -> bool {
    if !needs_observable_drop(cx, ty) {
        return false;
    }
    let Some(v) = val else {
        return true;
    };
    let heap = cx.heap();
    let no_vec_heap;
    let effective_heap = if heap.non_rc_raw_alloc_reachable() && heap.native_vec_enabled() {
        no_vec_heap = heap.without_native_vec();
        &no_vec_heap
    } else {
        heap
    };
    let committed_rcfree = if cx.plans.repr.rc_cell_ops.is_some() {
        committed_rcfree_types(cx)
    } else {
        BTreeSet::new()
    };
    let mut seen_params = BTreeSet::new();
    val_needs_observable_drop(
        cx,
        ty,
        v,
        effective_heap,
        &committed_rcfree,
        &mut seen_params,
        0,
    )
}

fn find_non_entry_block_param(
    func: &mires_jir_ssa::repr::Func,
    v: ValueId,
) -> Option<(mires_jir_ssa::repr::RBlockId, usize)> {
    if func.blocks[mires_jir_ssa::repr::RBlockId(0)]
        .params
        .contains(&v)
    {
        return None;
    }
    func.blocks
        .iter_enumerated()
        .find_map(|(bb, blk)| blk.params.iter().position(|&p| p == v).map(|idx| (bb, idx)))
}

fn field_proj_needs_observable_drop(
    cx: &JsCx<'_>,
    base: ValueId,
    (variant, field): (Option<u32>, u32),
    effective_heap: &crate::analysis::heap::HeapPlan,
    committed_rcfree: &BTreeSet<TypeId>,
    seen_params: &mut BTreeSet<(ValueId, Option<(u32, u32)>)>,
    depth: u8,
) -> bool {
    let b = canonical_copy_move_root(cx, base);
    if let Ok(bty) = cx.ty_of(b) {
        if cx.table.crosses_transparent_union(bty) || !cx.table.is_freeze(bty) {
            return true;
        }
    }
    if let Some(bdef) = cx.def_of(b) {
        if let OpKind::Aggregate {
            variant: agg_v,
            active_field: None,
            fields,
            ..
        } = &bdef.kind
        {
            if variant.is_none_or(|w| w == *agg_v) {
                if let Some(&fv) = fields.get(field as usize) {
                    let Ok(fty) = cx.ty_of(fv) else {
                        return true;
                    };
                    return val_needs_observable_drop(
                        cx,
                        fty,
                        fv,
                        effective_heap,
                        committed_rcfree,
                        seen_params,
                        depth + 1,
                    );
                }
            }
        }
        return true;
    }
    let Some((owner_bb, param_idx)) = find_non_entry_block_param(cx.func, b) else {
        return true;
    };
    let key = (b, Some((variant.unwrap_or(u32::MAX), field)));
    if !seen_params.insert(key) {
        return true;
    }
    let mut saw_edge = false;
    let mut needs_drop = false;
    for blk in &cx.func.blocks {
        blk.term.for_each_target(|t| {
            if !needs_drop && t.block == owner_bb {
                saw_edge = true;
                let Some(&raw_in) = t.args.get(param_idx) else {
                    needs_drop = true;
                    return;
                };
                let in_v = canonical_copy_move_root(cx, raw_in);
                let Some(in_def) = cx.def_of(in_v) else {
                    needs_drop = true;
                    return;
                };
                match &in_def.kind {
                    OpKind::Const(ConstTree::Variant { variant: cv, .. })
                        if variant.is_some_and(|w| cv.0 != w) => {}
                    OpKind::Aggregate {
                        variant: av,
                        active_field: None,
                        fields,
                        ..
                    } => {
                        if variant.is_some_and(|w| *av != w) {
                            // Impossible variant for this downcast path (e.g. `None` cannot
                            // enter a `Some` field extraction).
                        } else if variant.is_none() && *av != 0 {
                            needs_drop = true;
                        } else if let Some(&fv) = fields.get(field as usize) {
                            match cx.ty_of(fv) {
                                Ok(fty) => {
                                    if val_needs_observable_drop(
                                        cx,
                                        fty,
                                        fv,
                                        effective_heap,
                                        committed_rcfree,
                                        seen_params,
                                        depth + 1,
                                    ) {
                                        needs_drop = true;
                                    }
                                }
                                Err(_) => needs_drop = true,
                            }
                        } else {
                            needs_drop = true;
                        }
                    }
                    _ => needs_drop = true,
                }
            }
        });
        if needs_drop {
            break;
        }
    }
    seen_params.remove(&key);
    !saw_edge || needs_drop
}

#[expect(
    clippy::too_many_lines,
    reason = "fail-closed value-level observable drop analysis across aggregates, unsizing, cells, and block params"
)]
fn val_needs_observable_drop(
    cx: &JsCx<'_>,
    ty: TypeId,
    mut v: ValueId,
    effective_heap: &crate::analysis::heap::HeapPlan,
    committed_rcfree: &BTreeSet<TypeId>,
    seen_params: &mut BTreeSet<(ValueId, Option<(u32, u32)>)>,
    depth: u8,
) -> bool {
    if !ty_needs_observable_drop_in_cx(cx, ty, effective_heap, committed_rcfree) {
        return false;
    }
    if depth >= 8 {
        return true;
    }
    for _ in 0..8 {
        let Some(def) = cx.def_of(v) else {
            break;
        };
        match &def.kind {
            OpKind::Copy(src)
            | OpKind::Move(src)
            | OpKind::Cast {
                kind: CastKind::Subtype,
                v: src,
                ..
            } if *src != v => v = *src,
            _ => break,
        }
    }
    // Owned unmutated `Aggregate` (e.g., closure environment capturing a no-drop `!Freeze` field
    // such as `Cell<u32>` or `RefCell<String>` alongside a `Freeze` `Box<dyn FnOnce()>`): inspect
    // each field individually rather than rejecting the whole aggregate on sibling `!Freeze`.
    if let Some(OpKind::Aggregate {
        ty: agg_ty,
        active_field: None,
        fields,
        ..
    }) = cx.def_of(v).map(|d| &d.kind)
    {
        if let Some(unpeeled_desc) = cx.table.get(*agg_ty) {
            if unpeeled_desc.layout.has_own_drop()
                || cx.table.get(ty).is_none_or(|d| d.layout.has_own_drop())
            {
                return true;
            }
        } else {
            return true;
        }
        let peeled = cx.table.peeled(*agg_ty);
        if let Some(desc) = cx.table.get(peeled) {
            let supported_kind = matches!(
                &desc.kind,
                TypeKind::Tuple(_)
                    | TypeKind::Closure { .. }
                    | TypeKind::Adt {
                        kind: AdtKind::Struct { .. } | AdtKind::Enum { .. },
                        ..
                    }
            );
            if supported_kind
                && !desc.layout.has_own_drop()
                && !desc.js.crosses_transparent_union
                && ssa_value_is_unmutated(cx, v)
                // Any `!Freeze` aggregate whose fields are all `Freeze` is an interior-mutability
                // primitive (e.g. `UnsafeCell<T>`) whose payload can be swapped via `&self`, so
                // fail closed unless `!Freeze` is strictly inherited from at least one `!Freeze`
                // field. For every `!Freeze` field, check static type drop freedom only (never
                // value-sensitive inspection of interior-mutable contents like `RefCell<Box<dyn>>`).
                && fields
                    .iter()
                    .any(|&f| cx.ty_of(f).is_ok_and(|fty| !cx.table.is_freeze(fty)))
            {
                return fields.iter().any(|&f| {
                    cx.ty_of(f).is_ok_and(|fty| {
                        if !cx.table.is_freeze(fty) {
                            ty_needs_observable_drop_in_cx(
                                cx,
                                fty,
                                effective_heap,
                                committed_rcfree,
                            )
                        } else {
                            val_needs_observable_drop(
                                cx,
                                fty,
                                f,
                                effective_heap,
                                committed_rcfree,
                                seen_params,
                                depth + 1,
                            )
                        }
                    }) || cx.ty_of(f).is_err()
                });
            }
        }
    }
    if !cx.table.is_freeze(ty) {
        return true;
    }
    let Some(def) = cx.def_of(v) else {
        let Some((owner_bb, param_idx)) = find_non_entry_block_param(cx.func, v) else {
            return true;
        };
        if !seen_params.insert((v, None)) {
            return true;
        }
        let mut saw_edge = false;
        let mut needs_drop = false;
        for blk in &cx.func.blocks {
            blk.term.for_each_target(|t| {
                if !needs_drop && t.block == owner_bb {
                    saw_edge = true;
                    match t.args.get(param_idx) {
                        Some(&arg) => {
                            if val_needs_observable_drop(
                                cx,
                                ty,
                                arg,
                                effective_heap,
                                committed_rcfree,
                                seen_params,
                                depth + 1,
                            ) {
                                needs_drop = true;
                            }
                        }
                        None => needs_drop = true,
                    }
                }
            });
            if needs_drop {
                break;
            }
        }
        seen_params.remove(&(v, None));
        return !saw_edge || needs_drop;
    };
    match &def.kind {
        OpKind::Cast {
            kind: CastKind::PointerCoercion,
            v: src,
            from,
            to,
        } => {
            let from_peeled = cx.table.peeled(*from);
            let to_peeled = cx.table.peeled(*to);
            let from_desc = cx.table.get(from_peeled);
            let to_desc = cx.table.get(to_peeled);
            let is_local_box_unsize = from_desc.is_some_and(|d| {
                d.candidate() == RepresentationCandidate::Box
                    && d.allocator() == AllocatorIdentity::Global
            }) && to_desc.is_some_and(|d| {
                d.candidate() == RepresentationCandidate::Box
                    && d.allocator() == AllocatorIdentity::Global
            }) && effective_heap.typed_heap_enabled()
                && !effective_heap.non_rc_raw_alloc_reachable();
            let rc_plan = effective_heap.native_rc_plan();
            let is_rc_or_arc = |d: &mires_object::jir::types::TypeDescriptor| {
                matches!(
                    d.candidate(),
                    RepresentationCandidate::Rc | RepresentationCandidate::Arc
                )
            };
            let is_zero_cost_rc = |tid: TypeId, peeled: TypeId| {
                committed_rcfree.contains(&tid)
                    || committed_rcfree.contains(&peeled)
                    || (effective_heap.is_native_rc_ty(cx.table, peeled)
                        && rc_plan.is_some_and(|plan| !plan.is_count_observed(peeled)))
            };
            let is_local_rc_unsize = from_desc.is_some_and(is_rc_or_arc)
                && to_desc.is_some_and(is_rc_or_arc)
                && from_desc.map(|d| d.candidate()) == to_desc.map(|d| d.candidate())
                && is_zero_cost_rc(*from, from_peeled)
                && is_zero_cost_rc(*to, to_peeled);
            if is_local_box_unsize || is_local_rc_unsize {
                val_needs_observable_drop(
                    cx,
                    *from,
                    *src,
                    effective_heap,
                    committed_rcfree,
                    seen_params,
                    depth + 1,
                )
            } else {
                true
            }
        }
        OpKind::Field {
            base,
            variant,
            field,
        } => field_proj_needs_observable_drop(
            cx,
            *base,
            (*variant, *field),
            effective_heap,
            committed_rcfree,
            seen_params,
            depth,
        ),
        OpKind::Call {
            semantic: CallSemantic::Standard(StandardOperation::BoxNew),
            args,
            ..
        } if args.len() == 1
            && effective_heap.typed_heap_enabled()
            && !effective_heap.non_rc_raw_alloc_reachable()
            && cx.table.get(cx.table.peeled(ty)).is_some_and(|d| {
                d.candidate() == RepresentationCandidate::Box
                    && d.allocator() == AllocatorIdentity::Global
            }) =>
        {
            let inner = args[0];
            let Ok(inner_ty) = cx.ty_of(inner) else {
                return true;
            };
            val_needs_observable_drop(
                cx,
                inner_ty,
                inner,
                effective_heap,
                committed_rcfree,
                seen_params,
                depth + 1,
            )
        }
        OpKind::Call {
            semantic: CallSemantic::Standard(StandardOperation::RcNew),
            args,
            ..
        } if args.len() == 1
            && (committed_rcfree.contains(&ty)
                || committed_rcfree.contains(&cx.table.peeled(ty))) =>
        {
            let inner = args[0];
            let Ok(inner_ty) = cx.ty_of(inner) else {
                return true;
            };
            val_needs_observable_drop(
                cx,
                inner_ty,
                inner,
                effective_heap,
                committed_rcfree,
                seen_params,
                depth + 1,
            )
        }
        OpKind::Aggregate {
            ty: agg_ty,
            active_field: None,
            fields,
            ..
        } => {
            if cx
                .table
                .get(*agg_ty)
                .is_none_or(|d| d.layout.has_own_drop())
                || cx.table.get(ty).is_none_or(|d| d.layout.has_own_drop())
            {
                return true;
            }
            let peeled = cx.table.peeled(*agg_ty);
            let Some(desc) = cx.table.get(peeled) else {
                return true;
            };
            if desc.layout.has_own_drop()
                || desc.js.crosses_transparent_union
                || !cx.table.is_freeze(*agg_ty)
            {
                return true;
            }
            let supported_kind = matches!(
                &desc.kind,
                TypeKind::Tuple(_)
                    | TypeKind::Closure { .. }
                    | TypeKind::Adt {
                        kind: AdtKind::Struct { .. } | AdtKind::Enum { .. },
                        ..
                    }
            );
            if !supported_kind {
                return true;
            }
            fields.iter().any(|&f| {
                cx.ty_of(f).map_or(true, |fty| {
                    val_needs_observable_drop(
                        cx,
                        fty,
                        f,
                        effective_heap,
                        committed_rcfree,
                        seen_params,
                        depth + 1,
                    )
                })
            })
        }
        OpKind::CellLoad(cell) if cell_is_write_once_non_cyclic(cx, *cell) => {
            let single_store = cx.func.blocks.iter().find_map(|blk| {
                blk.all_ops().find_map(|o| match o.kind {
                    OpKind::CellStore { cell: c, v: init } if c == *cell => Some(init),
                    _ => None,
                })
            });
            single_store.is_none_or(|init| {
                val_needs_observable_drop(
                    cx,
                    ty,
                    init,
                    effective_heap,
                    committed_rcfree,
                    seen_params,
                    depth + 1,
                )
            })
        }
        OpKind::Const(ConstTree::Variant { fields, .. }) if fields.is_empty() => {
            if cx.table.get(ty).is_none_or(|d| d.layout.has_own_drop()) {
                return true;
            }
            let peeled = cx.table.peeled(ty);
            cx.table.get(peeled).is_none_or(|d| d.layout.has_own_drop())
        }
        _ => true,
    }
}

/// The drop glue of a value a host marker takes ownership of, or `None` when the glue is empty
/// or has no observable drop effect under the active heap / `rcfree` plans.
fn glue_of_val(cx: &JsCx<'_>, ty: TypeId, val: Option<ValueId>) -> Res<Option<String>> {
    if !needs_observable_drop_val(cx, ty, val) {
        return Ok(None);
    }
    let peeled = cx.table.peeled(ty);
    let wrapper_has_own_drop = cx.table.get(ty).is_some_and(|d| d.layout.has_own_drop());
    let Some(glue) = cx.plans.drop_glue.get(&ty).or_else(|| {
        if wrapper_has_own_drop && peeled != ty {
            None
        } else {
            cx.plans.drop_glue.get(&peeled)
        }
    }) else {
        return Err(decline(
            OpClass::Host,
            "a value a host marker takes ownership of needs dropping, and this program has no \
             drop glue item for its type",
        ));
    };
    if is_known_noop_drop_glue(cx, glue) {
        return Ok(None);
    }
    Ok(Some(glue.clone()))
}

fn glue_of(cx: &JsCx<'_>, ty: TypeId) -> Res<Option<String>> {
    glue_of_val(cx, ty, None)
}

/// The one-shot drop callback of a closure a host marker takes ownership of, or `None` when its
/// drop glue is empty.
fn closure_drop_with_env(
    cx: &mut JsCx<'_>,
    closure: ValueId,
    environment: Option<&Expr>,
    snapshot_in_cycle: bool,
) -> Res<Option<Expr>> {
    let Some(glue) = glue_of_val(cx, cx.ty_of(closure)?, Some(closure))? else {
        return Ok(None);
    };
    let target = match environment {
        Some(expr) => expr.clone(),
        None => cx.expr_of(closure)?,
    };
    if snapshot_in_cycle {
        let inner = jsast::arrow(
            Vec::new(),
            jsast::call(jsast::id(glue), vec![jsast::id(CAPTURED_ENVIRONMENT)]),
        );
        return Ok(Some(jsast::call(
            jsast::arrow(vec![CAPTURED_ENVIRONMENT.to_owned()], inner),
            vec![target],
        )));
    }
    Ok(Some(jsast::arrow(
        Vec::new(),
        jsast::call(jsast::id(glue), vec![target]),
    )))
}

/// `spawn` and `futurepromise`: the monomorphic poller backed by native JavaScript task state.
///
/// The poller and the drop callback are the concrete future's own: `poll_once::<F>` /
/// `poll_result::<F>` are the marker's sibling instances the encoder recorded on the payload
/// (`HostPayload::helper`), and the glue comes from the program's drop glue index.
fn future_driver(
    cx: &mut JsCx<'_>,
    op: &Op,
    intrinsic: HostIntrinsic,
    args: &[ValueId],
) -> Res<Expr> {
    let promise = intrinsic == HostIntrinsic::FuturePromise;
    let [future] = args else {
        return Err(decline(
            OpClass::Host,
            format!("`{intrinsic}` takes one future"),
        ));
    };
    let future = *future;
    let helper = match &op.kind {
        OpKind::Call {
            semantic: mires_object::jir::semantic::CallSemantic::Host(payload),
            ..
        } => payload.helper(
            cx.interns,
            if promise { "poll_result" } else { "poll_once" },
        ),
        _ => None,
    };
    let Some(poll_name) = helper.and_then(|helper| cx.interns.str(helper.link_name)) else {
        return Err(decline(
            OpClass::Host,
            format!("`{intrinsic}` records no `poll_once`/`poll_result` helper instance"),
        ));
    };

    // The task state holds the future in its `future` field; a direct future lives in a slot of
    // that record, so the poller is handed the slot rather than the value.
    let future_ty = cx.ty_of(future)?;
    let state = jsast::id("$s");
    let future_ref = match cx.table.is_indirect(future_ty) {
        true => jsast::member(state, "future"),
        false => ptr::slot(state, jsast::string("future")),
    };
    let poll = jsast::arrow(
        vec!["$s".to_owned(), "$w".to_owned()],
        jsast::call(
            jsast::id(poll_name.to_owned()),
            vec![future_ref.clone(), jsast::id("$w")],
        ),
    );
    let drop = match glue_of(cx, future_ty)? {
        Some(glue) => jsast::arrow(
            vec!["$s".to_owned()],
            jsast::call(jsast::id(glue), vec![future_ref]),
        ),
        None => jsast::undefined(),
    };
    let future = cx.expr_of(future)?;
    let helper_name = if promise {
        ShimHelper::HostFuturePromise.js_name()
    } else {
        ShimHelper::HostSpawn.js_name()
    };
    Ok(jsast::rt_call(helper_name, vec![future, poll, drop]))
}

/// Statically proven UTF-16 well-formedness / ASCII guarantee on a JS host string value.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum StrGuarantee {
    None,
    /// Guaranteed well-formed UTF-16 (no lone surrogates — skips `__rt.hstr_in` / `toWellFormed`).
    WellFormedUtf16,
    /// Guaranteed pure ASCII (`<= 0x7F` — skips both `__rt.hstr_in` and `__rt.bstr_in`).
    Ascii,
}

impl StrGuarantee {
    const fn meet(self, other: Self) -> Self {
        match (self, other) {
            (Self::Ascii, Self::Ascii) => Self::Ascii,
            (Self::None, _) | (_, Self::None) => Self::None,
            _ => Self::WellFormedUtf16,
        }
    }
}

/// A host result can contain strings nested inside other values.
fn boundary_value(cx: &JsCx<'_>, ty: TypeId, value: Expr) -> Res<Expr> {
    boundary_value_with_guarantee(cx, ty, value, StrGuarantee::None)
}

fn boundary_value_with_guarantee(
    cx: &JsCx<'_>,
    ty: TypeId,
    value: Expr,
    guarantee: StrGuarantee,
) -> Res<Expr> {
    if value::is_const_str_ptr(cx.table, ty) {
        match (cx.str_repr, guarantee) {
            (
                crate::lower::StrWireRepr::HostUtf16,
                StrGuarantee::WellFormedUtf16 | StrGuarantee::Ascii,
            )
            | (crate::lower::StrWireRepr::Bytes, StrGuarantee::Ascii) => return Ok(value),
            _ => {}
        }
    }
    if crate::lower::bstr::reaches_str(cx.table, ty) {
        return crossing(cx, ty, value, crate::lower::bstr::Crossing::In);
    }
    Ok(match value::float_bits(cx.table, ty) {
        Some(32) => jsast::fround(value),
        _ => value,
    })
}

fn is_rust_owned_string_ty(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    table
        .get(peeled)
        .is_some_and(|d| d.candidate() == mires_object::jir::types::RepresentationCandidate::String)
}

fn is_js_string_ty(table: &TypeTable, ty: TypeId) -> bool {
    table
        .get(ty)
        .is_some_and(|d| d.boundary_kind() == mires_object::jir::types::BoundaryKind::JsString)
}

fn is_ascii_only_rust_scalar_ty(table: &TypeTable, ty: TypeId) -> bool {
    // Do NOT peel transparent wrappers here: host handles (`JsValue`, `JsString`, `JsFn`,
    // `HostBox`, `#[js_interface]`, etc.) are `#[repr(transparent)]` over integer scalars and
    // can hold arbitrary non-ASCII JS values!
    matches!(
        table.get(ty).map(|d| (d.boundary_kind(), &d.kind)),
        Some((
            mires_object::jir::types::BoundaryKind::None,
            TypeKind::Bool | TypeKind::Integer { .. } | TypeKind::Float(_),
        ))
    )
}

fn is_known_ascii_str_arg(cx: &JsCx<'_>, arg: ValueId) -> bool {
    if super::module_ops::const_str_arg(cx, arg).is_some_and(str::is_ascii) {
        return true;
    }
    let mut cur = arg;
    for _ in 0..8 {
        if cx.is_known_ascii(cur) {
            return true;
        }
        let Some(def) = cx.def_of(cur) else {
            break;
        };
        match def.kind {
            OpKind::Copy(src) | OpKind::Move(src) => cur = src,
            _ => break,
        }
    }
    false
}

fn rust_value_str_guarantee(cx: &JsCx<'_>, v: ValueId) -> StrGuarantee {
    let Ok(ty) = cx.ty_of(v) else {
        return StrGuarantee::None;
    };
    if is_ascii_only_rust_scalar_ty(cx.table, ty) {
        return StrGuarantee::Ascii;
    }
    if value::is_const_str_ptr(cx.table, ty) {
        return if is_known_ascii_str_arg(cx, v) {
            StrGuarantee::Ascii
        } else {
            StrGuarantee::WellFormedUtf16
        };
    }
    if is_rust_owned_string_ty(cx.table, ty) {
        return if cx.is_known_ascii(v) {
            StrGuarantee::Ascii
        } else {
            StrGuarantee::WellFormedUtf16
        };
    }
    if matches!(
        cx.table.get(ty).map(|d| (d.boundary_kind(), &d.kind)),
        Some((mires_object::jir::types::BoundaryKind::None, TypeKind::Char))
    ) {
        return StrGuarantee::WellFormedUtf16;
    }
    if is_js_string_ty(cx.table, ty) {
        return value_str_guarantee(cx, v);
    }
    StrGuarantee::None
}

fn obj_lit_keys_str_guarantee(cx: &JsCx<'_>, obj_val: ValueId) -> StrGuarantee {
    let mut cur = obj_val;
    for _ in 0..8 {
        let Some(def) = cx.def_of(cur) else {
            return StrGuarantee::None;
        };
        match &def.kind {
            OpKind::Copy(src) | OpKind::Move(src) => cur = *src,
            OpKind::Call { args, .. }
                if matches!(family(cx, def), Some(Family::Host(HostIntrinsic::ObjLit)))
                    && args.len().is_multiple_of(2) =>
            {
                let mut acc = StrGuarantee::Ascii;
                for pair in args.as_chunks::<2>().0 {
                    let key_g = rust_value_str_guarantee(cx, pair[0]);
                    acc = acc.meet(key_g);
                    if acc == StrGuarantee::None {
                        return StrGuarantee::None;
                    }
                }
                return acc;
            }
            _ => return StrGuarantee::None,
        }
    }
    StrGuarantee::None
}

fn extern_result_str_guarantee(
    cx: &JsCx<'_>,
    descriptor: &Descriptor,
    args: &[ValueId],
) -> StrGuarantee {
    let segments = descriptor.segments();
    match &descriptor.op {
        JsOp::Call { .. } if !descriptor.acts_on_argument() => match segments.as_slice() {
            ["btoa" | "encodeURI" | "encodeURIComponent"] => StrGuarantee::Ascii,
            ["String"] if args.len() == 1 => rust_value_str_guarantee(cx, args[0]),
            _ => StrGuarantee::None,
        },
        JsOp::Method { .. } if descriptor.acts_on_argument() => match segments.as_slice() {
            ["toISOString" | "toFixed" | "toExponential" | "toPrecision"] => StrGuarantee::Ascii,
            ["toWellFormed"] => StrGuarantee::WellFormedUtf16,
            ["toLowerCase" | "toUpperCase" | "trim" | "trimStart" | "trimEnd"] => args
                .first()
                .map_or(StrGuarantee::None, |&recv| value_str_guarantee(cx, recv)),
            _ => StrGuarantee::None,
        },
        JsOp::Index { .. } if descriptor.acts_on_argument() && segments.is_empty() => {
            args.first().map_or(StrGuarantee::None, |&arr| {
                object_keys_array_guarantee(cx, arr)
            })
        }
        _ => StrGuarantee::None,
    }
}

fn object_keys_array_guarantee(cx: &JsCx<'_>, arr_val: ValueId) -> StrGuarantee {
    let mut cur = arr_val;
    for _ in 0..8 {
        let Some(def) = cx.def_of(cur) else {
            return StrGuarantee::None;
        };
        match &def.kind {
            OpKind::Copy(src) | OpKind::Move(src) => cur = *src,
            OpKind::Call { args, .. } => match family(cx, def) {
                Some(Family::Host(HostIntrinsic::Read | HostIntrinsic::Erase))
                    if args.len() == 1 =>
                {
                    cur = args[0];
                }
                Some(Family::Extern(bytes)) if args.len() == 1 => {
                    let is_object_keys = std::str::from_utf8(bytes)
                        .ok()
                        .and_then(|text| Descriptor::decode(text).ok())
                        .is_some_and(|desc| {
                            matches!(desc.op, JsOp::Call { .. })
                                && !desc.acts_on_argument()
                                && desc.segments().as_slice() == ["Object", "keys"]
                        });
                    return if is_object_keys {
                        obj_lit_keys_str_guarantee(cx, args[0])
                    } else {
                        StrGuarantee::None
                    };
                }
                _ => return StrGuarantee::None,
            },
            _ => return StrGuarantee::None,
        }
    }
    StrGuarantee::None
}

fn value_str_guarantee(cx: &JsCx<'_>, v: ValueId) -> StrGuarantee {
    let mut cur = v;
    for _ in 0..8 {
        if let Ok(ty) = cx.ty_of(cur) {
            if value::is_const_str_ptr(cx.table, ty) {
                return if is_known_ascii_str_arg(cx, cur) {
                    StrGuarantee::Ascii
                } else {
                    StrGuarantee::WellFormedUtf16
                };
            }
        }
        let Some(def) = cx.def_of(cur) else {
            return StrGuarantee::None;
        };
        match &def.kind {
            OpKind::Copy(src) | OpKind::Move(src) => cur = *src,
            OpKind::Call { args, .. } => match family(cx, def) {
                Some(Family::Host(HostIntrinsic::Erase)) if args.len() == 1 => {
                    return rust_value_str_guarantee(cx, args[0]);
                }
                Some(Family::Host(HostIntrinsic::Read)) if args.len() == 1 => {
                    cur = args[0];
                }
                Some(Family::Host(HostIntrinsic::SlotGet)) if args.len() == 2 => {
                    return object_keys_array_guarantee(cx, args[0]);
                }
                Some(Family::Extern(bytes)) => {
                    return std::str::from_utf8(bytes)
                        .ok()
                        .and_then(|text| Descriptor::decode(text).ok())
                        .map_or(StrGuarantee::None, |desc| {
                            extern_result_str_guarantee(cx, &desc, args)
                        });
                }
                _ => return StrGuarantee::None,
            },
            _ => return StrGuarantee::None,
        }
    }
    StrGuarantee::None
}

/// Recognizes `core::option::Option<T>` in the type table and returns `(none_idx, some_idx, inner_ty)`.
fn option_param_info(cx: &JsCx<'_>, ty: TypeId) -> Option<(u32, u32, TypeId)> {
    let peeled = cx.table.peeled(ty);
    let desc = cx.table.get(peeled)?;
    if desc.boundary_kind() != mires_object::jir::types::BoundaryKind::Option {
        return None;
    }
    let TypeKind::Adt { args, .. } = &desc.kind else {
        return None;
    };
    let &inner_ty = args.first()?;
    let variants = cx.table.variants(peeled);
    let mut none_idx = None;
    let mut some_idx = None;
    for (idx, variant) in variants.iter().enumerate() {
        match value::variant_name(cx.interns, variant) {
            "None" => none_idx = Some(idx as u32),
            "Some" => some_idx = Some(idx as u32),
            _ => {}
        }
    }
    Some((none_idx?, some_idx?, inner_ty))
}

fn host_argument_for_ty(
    cx: &JsCx<'_>,
    ty: TypeId,
    value: Expr,
    known_ascii: bool,
    carrier: mires_jir_ssa::repr::Carrier,
    depth: usize,
) -> Res<Expr> {
    if let Some((none_idx, some_idx, inner_ty)) = option_param_info(cx, ty) {
        let peeled = cx.table.peeled(ty);
        let repr = cx.table.enum_repr(peeled);
        let bind_once = |expr: Expr, build: &mut dyn FnMut(Expr) -> Res<Expr>| -> Res<Expr> {
            if matches!(expr, Expr::Ident(_)) {
                build(expr)
            } else {
                let param = if depth == 0 {
                    "$o".to_owned()
                } else {
                    format!("$o{depth}")
                };
                let body = build(jsast::id(param.clone()))?;
                Ok(jsast::call(jsast::arrow(vec![param], body), vec![expr]))
            }
        };
        return match repr {
            Some(mires_object::jir::types::EnumRepr::Specialized(
                mires_object::jir::types::SpecializedEnumRepr::NullNiche {
                    none_variant,
                    some_variant,
                },
            )) if none_variant.as_u32() == none_idx && some_variant.as_u32() == some_idx => {
                bind_once(value, &mut |v| {
                    let inner = host_argument_for_ty(
                        cx,
                        inner_ty,
                        v.clone(),
                        false,
                        mires_jir_ssa::repr::Carrier::Baseline,
                        depth + 1,
                    )?;
                    Ok(jsast::cond(
                        jsast::binary(BinOp::StrictEq, v, jsast::null()),
                        jsast::undefined(),
                        inner,
                    ))
                })
            }
            Some(mires_object::jir::types::EnumRepr::Specialized(
                mires_object::jir::types::SpecializedEnumRepr::SentinelNiche {
                    none_variant,
                    some_variant,
                    ..
                },
            )) if none_variant.as_u32() == none_idx && some_variant.as_u32() == some_idx => {
                let sentinel = value::sentinel_none_expr(cx.table).ok_or_else(|| {
                    decline(
                        OpClass::Host,
                        "SentinelNiche `Option` parameter has no sentinel binding",
                    )
                })?;
                bind_once(value, &mut |v| {
                    let inner = host_argument_for_ty(
                        cx,
                        inner_ty,
                        v.clone(),
                        false,
                        mires_jir_ssa::repr::Carrier::Baseline,
                        depth + 1,
                    )?;
                    Ok(jsast::cond(
                        jsast::binary(BinOp::StrictEq, v, sentinel.clone()),
                        jsast::undefined(),
                        inner,
                    ))
                })
            }
            Some(
                repr @ (mires_object::jir::types::EnumRepr::Wire(
                    mires_object::jir::types::WireEnumRepr::Tag { fieldless: false },
                )
                | mires_object::jir::types::EnumRepr::Specialized(
                    mires_object::jir::types::SpecializedEnumRepr::IntTag { fieldless: false },
                )),
            ) => {
                let none_tag = value::variant_tag(cx.table, cx.interns, peeled, none_idx)
                    .ok_or_else(|| {
                        decline(OpClass::Host, "tagged `Option` parameter has no `None` tag")
                    })?;
                bind_once(value, &mut |v| {
                    let inner = if cx.table.is_zst(inner_ty) {
                        jsast::undefined()
                    } else {
                        let payload_expr = match cx
                            .table
                            .variants(peeled)
                            .get(some_idx as usize)
                            .and_then(|var| var.fields.first())
                        {
                            Some(field) => match field.key {
                                mires_object::jir::types::FieldKey::Name(id) => {
                                    let key = cx.interned_str(
                                        id,
                                        OpClass::Host,
                                        "Option payload field name",
                                    )?;
                                    jsast::member(v.clone(), key.to_owned())
                                }
                                mires_object::jir::types::FieldKey::Index(i) => {
                                    jsast::index(v.clone(), jsast::num(f64::from(i)))
                                }
                                mires_object::jir::types::FieldKey::Transparent => v.clone(),
                            },
                            None => jsast::member(v.clone(), "_0"),
                        };
                        host_argument_for_ty(
                            cx,
                            inner_ty,
                            payload_expr,
                            false,
                            mires_jir_ssa::repr::Carrier::Baseline,
                            depth + 1,
                        )?
                    };
                    Ok(jsast::cond(
                        jsast::binary(BinOp::StrictEq, value::tag_expr(repr, v), none_tag.clone()),
                        jsast::undefined(),
                        inner,
                    ))
                })
            }
            Some(
                repr @ (mires_object::jir::types::EnumRepr::Wire(
                    mires_object::jir::types::WireEnumRepr::Tag { fieldless: true }
                    | mires_object::jir::types::WireEnumRepr::Number { .. },
                )
                | mires_object::jir::types::EnumRepr::Specialized(
                    mires_object::jir::types::SpecializedEnumRepr::IntTag { fieldless: true },
                )),
            ) => {
                let none_tag = value::variant_tag(cx.table, cx.interns, peeled, none_idx)
                    .ok_or_else(|| {
                        decline(
                            OpClass::Host,
                            "fieldless `Option` parameter has no `None` tag",
                        )
                    })?;
                // Payload is a ZST (represented as `undefined`), so both arms yield `undefined`
                // while preserving side effects of `value` when it is not a simple identifier.
                let cond = jsast::cond(
                    jsast::binary(BinOp::StrictEq, value::tag_expr(repr, value), none_tag),
                    jsast::undefined(),
                    jsast::undefined(),
                );
                Ok(cond)
            }
            None => Ok(jsast::undefined()),
            Some(_) => Err(decline(
                OpClass::Host,
                "unsupported `Option` representation at the host boundary",
            )),
        };
    }

    let mode = cx.str_repr;
    if mode.is_host_utf16() || (mode.is_bytes() && known_ascii) {
        return Ok(value);
    }
    if carrier == mires_jir_ssa::repr::Carrier::FmtKernel {
        return Ok(crate::lower::bstr::host_out_for(value, mode));
    }
    crate::lower::bstr::host_convert_carrier_for(
        cx.table,
        cx.interns,
        ty,
        carrier,
        value,
        crate::lower::bstr::Crossing::Out,
        mode,
    )
    .map_err(|why| {
        decline(
            OpClass::Host,
            format!("cannot convert `str` value at the host boundary: {why}"),
        )
    })
}

/// How an immutable `&str` was dereferenced from its underlying container/field.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum BstrOutDerefKind {
    DirectStr,
    StringAsStr,
    RcStrDeref,
}

/// Canonical identity of an inlined pure shared-reference (`&T`) chain peeled down to a bound,
/// unmutated immutable SSA root (e.g., `Option<&T>` downcast `Field(Some(1), 0)` from
/// `slice::Iter::next` or `Cast(Transmute | PtrToPtr)` of `Binary::Offset`).
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum ProjectedSharedPtr {
    /// Bound immutable SSA pointer reached through pure `Cast(Transmute | PtrToPtr | Subtype)`
    /// or `Field` of an inlined `Aggregate`.
    Bound(ValueId),
    /// Inlined pure `Field { base, variant, field }` on a bound, unmutated non-reference SSA value.
    FieldOfBound {
        base: ValueId,
        variant: Option<u32>,
        field: u32,
    },
    /// Inlined `Binary::Offset(ptr_base, offset)` with bound `ptr_base` and bound `offset`.
    OffsetBound { ptr_base: ValueId, offset: ValueId },
    /// Inlined `Binary::Offset(ptr_base, const_offset)` with bound `ptr_base` and scalar const.
    OffsetConst {
        ptr_base: ValueId,
        offset_bits: u128,
    },
}

/// Immutable slice/vec origin canonicalized for `BstrOutKey` CSE.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum CanonicalSliceBase {
    /// Bound immutable `&[Elem]`, `&[Elem; N]`, or `&Vec<Elem>` SSA root.
    Bound(ValueId),
    /// Immutable `&[Elem]` or `&Vec<Elem>` field projected from a bound immutable `&Owner`.
    FieldOfBound {
        base: ValueId,
        variant: Option<u32>,
        field: u32,
    },
}

/// Canonical identity of an immutable `&str` expression eligible for dominating `bstr_out` CSE.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum BstrOutKey {
    /// Non-inlined `&str` SSA value (never an inlined mutable `CellLoad`).
    StrVal(ValueId),
    /// Write-once, non-cyclic, never-mutably-borrowed local `&str` cell.
    CellStrVal(mires_jir_ssa::repr::CellId),
    /// `NativeStrAsStr`/`StringAsStr` or `RcDeref` on a non-inlined immutable `&String`/`&Rc<str>`.
    StrOfSharedDeref {
        ptr: ValueId,
        kind: BstrOutDerefKind,
    },
    /// Immutable `&str` (directly, via `String::as_str`, or via `Rc<str>::deref`) projected from
    /// a non-inlined immutable `&T` (non-`UnsafeCell`, target field `Freeze`) or unmutated by-value `T`.
    SharedFieldStr {
        base: ValueId,
        variant: Option<u32>,
        field: u32,
        kind: BstrOutDerefKind,
    },
    /// Immutable `&str` (directly, via `String::as_str`, or via `Rc<str>::deref`) projected from
    /// an element of a non-inlined immutable `&[Elem]` / `&Vec<Elem>` at a non-inlined `index`.
    SharedSliceElemStr {
        slice_base: ValueId,
        index: ValueId,
        field: Option<u32>,
        kind: BstrOutDerefKind,
    },
    /// Immutable `&str` projected from an element of an immutable `&[Elem]` / `&Vec<Elem>` field
    /// on a bound immutable `&Owner` (e.g. `self.fields[e].0`) at a bound `index`.
    SharedFieldSliceElemStr {
        base: ValueId,
        variant: Option<u32>,
        base_field: u32,
        index: ValueId,
        elem_field: Option<u32>,
        kind: BstrOutDerefKind,
    },
    /// Immutable `&str` (directly, via `String::as_str`, or via `Rc<str>::deref`) projected from
    /// an inlined pure `Field` / `Binary::Offset` / `Cast` shared-reference chain rooted at a
    /// bound, unmutated immutable SSA value.
    SharedProjectedPtrStr {
        ptr: ProjectedSharedPtr,
        field: Option<u32>,
        kind: BstrOutDerefKind,
    },
}

fn make_slice_elem_bstr_out_key(
    slice_base: CanonicalSliceBase,
    index: ValueId,
    field: Option<u32>,
    kind: BstrOutDerefKind,
) -> BstrOutKey {
    match slice_base {
        CanonicalSliceBase::Bound(v) => BstrOutKey::SharedSliceElemStr {
            slice_base: v,
            index,
            field,
            kind,
        },
        CanonicalSliceBase::FieldOfBound {
            base,
            variant,
            field: base_field,
        } => BstrOutKey::SharedFieldSliceElemStr {
            base,
            variant,
            base_field,
            index,
            elem_field: field,
            kind,
        },
    }
}

/// Walks `Copy`/`Move`/`Cast::Subtype` hops to the canonical root SSA value.
fn canonical_copy_move_root(cx: &JsCx<'_>, mut v: ValueId) -> ValueId {
    for _ in 0..8 {
        let Some(def) = cx.def_of(v) else {
            break;
        };
        match def.kind {
            OpKind::Copy(src)
            | OpKind::Move(src)
            | OpKind::Cast {
                kind: mires_object::jir::semantic::CastKind::Subtype,
                v: src,
                ..
            } if src != v => v = src,
            _ => break,
        }
    }
    v
}

/// Walks `Copy`/`Move`/`Cast::Subtype` plus immutable shared reborrows (`&(*src)` where `src` is
/// an immutable `TypeKind::Reference { mutable: false, .. }`) to the canonical SSA root.
/// Fails closed on `&mut` reborrows, raw pointers, or `BorrowView` with other projections.
fn canonical_shared_ref_root(cx: &JsCx<'_>, mut v: ValueId) -> ValueId {
    for _ in 0..8 {
        v = canonical_copy_move_root(cx, v);
        let Some(def) = cx.def_of(v) else {
            break;
        };
        match &def.kind {
            OpKind::BorrowView {
                root: mires_jir_ssa::repr::Root::Value(src),
                path,
                mutable: false,
            } if matches!(path.as_slice(), [mires_jir_ssa::repr::Proj::Deref])
                && *src != v
                && cx.ty_of(*src).ok().is_some_and(|t| {
                    matches!(
                        cx.table.get(cx.table.peeled(t)).map(|d| &d.kind),
                        Some(TypeKind::Reference { mutable: false, .. })
                    )
                }) =>
            {
                v = *src;
            }
            _ => break,
        }
    }
    v
}

/// Returns `true` iff `cell` is written by at most one `CellStore` in `cx.func`, that store is
/// outside every loop cycle, and `cell` is never mutably borrowed or taken via `RawView`.
fn cell_is_write_once_non_cyclic(cx: &JsCx<'_>, cell: mires_jir_ssa::repr::CellId) -> bool {
    let mut store_bb: Option<mires_jir_ssa::repr::RBlockId> = None;
    for (bb, blk) in cx.func.blocks.iter_enumerated() {
        for op in blk.all_ops() {
            match &op.kind {
                OpKind::CellStore { cell: c, .. } if *c == cell => {
                    if store_bb.is_some() {
                        return false;
                    }
                    store_bb = Some(bb);
                }
                OpKind::BorrowView {
                    root: mires_jir_ssa::repr::Root::Cell(c),
                    mutable: true,
                    ..
                }
                | OpKind::RawView {
                    root: mires_jir_ssa::repr::Root::Cell(c),
                    ..
                } if *c == cell => return false,
                _ => {}
            }
        }
    }
    let Some(sbb) = store_bb else {
        return false;
    };
    let n = cx.func.blocks.len();
    let cyclic = crate::analysis::graph::cyclic_nodes(n, |b| {
        cx.func.blocks[mires_jir_ssa::repr::RBlockId(b as u32)]
            .term
            .successors()
            .into_iter()
            .map(|id| id.0 as usize)
            .filter(|&succ| succ < n)
    });
    !cyclic[sbb.0 as usize]
}

/// Canonicalizes a slice index SSA value through `Copy`/`Move`/`Subtype` and `0 + idx` / `idx + 0`.
fn canonical_slice_index_root(cx: &JsCx<'_>, mut v: ValueId) -> ValueId {
    for _ in 0..8 {
        v = canonical_copy_move_root(cx, v);
        let Some(def) = cx.def_of(v) else {
            break;
        };
        match def.kind {
            OpKind::Binary {
                op: mires_object::jir::semantic::BinaryOp::Add,
                l,
                r,
                ..
            } => {
                let l_zero = cx.def_of(l).is_some_and(|d| {
                    matches!(d.kind, OpKind::Const(ConstTree::Scalar { bits: 0, .. }))
                });
                let r_zero = cx.def_of(r).is_some_and(|d| {
                    matches!(d.kind, OpKind::Const(ConstTree::Scalar { bits: 0, .. }))
                });
                if l_zero && r != v {
                    v = r;
                    continue;
                }
                if r_zero && l != v {
                    v = l;
                    continue;
                }
                break;
            }
            _ => break,
        }
    }
    v
}

/// Whether `v` (already peeled via `canonical_copy_move_root`) is a bound, immutable SSA value
/// (not an inlined op that could re-read a mutable cell or re-run a call on each use).
fn is_bound_immutable_ssa_root(cx: &JsCx<'_>, v: ValueId) -> bool {
    !cx.is_inline(v)
}

/// Whether `ty` is an immutable `&T` whose pointee `T` satisfies `Freeze` (no interior mutability),
/// OR (when `field` is `Some(f)`) whose pointee is a non-`UnsafeCell` tuple/struct whose field `f`
/// itself satisfies `Freeze` (even if sibling fields contain interior mutability).
fn shared_ref_field_is_freeze(
    table: &TypeTable,
    interns: &Interns,
    ref_ty: TypeId,
    field: Option<u32>,
) -> bool {
    let Some(TypeKind::Reference {
        mutable: false,
        pointee,
    }) = table.get(table.peeled(ref_ty)).map(|d| &d.kind)
    else {
        return false;
    };
    type_field_is_freeze(table, interns, *pointee, field)
}

fn type_field_is_freeze(
    table: &TypeTable,
    interns: &Interns,
    container_ty: TypeId,
    field: Option<u32>,
) -> bool {
    if table.is_freeze(container_ty) {
        return true;
    }
    let Some(field_idx) = field else {
        return false;
    };
    let Some(desc) = table.get(container_ty) else {
        return false;
    };
    if desc.js.crosses_transparent_union {
        return false;
    }
    match &desc.kind {
        TypeKind::Tuple(elems) => elems
            .get(field_idx as usize)
            .is_some_and(|&ft| table.is_freeze(ft)),
        TypeKind::Adt {
            kind: AdtKind::Struct { name, fields, .. },
            ..
        } => {
            // `UnsafeCell<T>` is `#[repr(transparent)]`, so rejecting transparent structs and any
            // struct named `"UnsafeCell"` guarantees no interior mutability on `container_ty`.
            desc.js.transparent.is_none()
                && interns.str(*name) != Some("UnsafeCell")
                && fields
                    .get(mires_object::jir::types::FieldIdx(field_idx))
                    .is_some_and(|fd| table.is_freeze(fd.ty))
        }
        _ => false,
    }
}

/// Peels a shared reference `&F` (e.g. `&self.fields`) back to a `CanonicalSliceBase`, checking
/// deep `FieldOfBound` before falling back to `Bound(v)` so two separately bound/inlined borrows
/// of the same `Freeze` field canonicalize identically.
fn canonical_slice_base_from_ref(cx: &JsCx<'_>, v: ValueId) -> Option<CanonicalSliceBase> {
    let cur = canonical_shared_ref_root(cx, v);
    if let Some(OpKind::BorrowView {
        root: mires_jir_ssa::repr::Root::Value(owner),
        path,
        mutable: false,
    }) = cx.def_of(cur).map(|d| &d.kind)
    {
        let owner_root = canonical_shared_ref_root(cx, *owner);
        if is_bound_immutable_ssa_root(cx, owner_root) {
            if let Ok(owner_ty) = cx.ty_of(owner_root) {
                match path.as_slice() {
                    [mires_jir_ssa::repr::Proj::Deref, mires_jir_ssa::repr::Proj::Field { field, .. }]
                        if shared_ref_field_is_freeze(
                            cx.table,
                            cx.interns,
                            owner_ty,
                            Some(*field),
                        ) =>
                    {
                        return Some(CanonicalSliceBase::FieldOfBound {
                            base: owner_root,
                            variant: None,
                            field: *field,
                        });
                    }
                    [mires_jir_ssa::repr::Proj::Deref, mires_jir_ssa::repr::Proj::Downcast { variant }, mires_jir_ssa::repr::Proj::Field { field, .. }]
                        if shared_ref_field_is_freeze(cx.table, cx.interns, owner_ty, None) =>
                    {
                        return Some(CanonicalSliceBase::FieldOfBound {
                            base: owner_root,
                            variant: Some(*variant),
                            field: *field,
                        });
                    }
                    _ => {}
                }
            }
        }
    }
    if let Some(OpKind::Deref(ptr)) = cx.def_of(cur).map(|d| &d.kind) {
        if let Some(base) = canonical_slice_base_from_ref(cx, *ptr) {
            return Some(base);
        }
    }
    if let Some(OpKind::Field {
        base,
        variant,
        field,
    }) = cx.def_of(cur).map(|d| &d.kind)
    {
        let b = canonical_shared_ref_root(cx, *base);
        let owner_root_opt = match cx.def_of(b).map(|d| &d.kind) {
            Some(OpKind::Deref(ptr)) => Some(canonical_shared_ref_root(cx, *ptr)),
            _ if cx.ty_of(b).ok().is_some_and(|t| {
                matches!(
                    cx.table.get(cx.table.peeled(t)).map(|d| &d.kind),
                    Some(TypeKind::Reference { mutable: false, .. })
                )
            }) =>
            {
                Some(b)
            }
            _ => None,
        };
        if let Some(owner_root) = owner_root_opt {
            if is_bound_immutable_ssa_root(cx, owner_root) {
                if let Ok(owner_ty) = cx.ty_of(owner_root) {
                    let field_opt = if variant.is_some() {
                        None
                    } else {
                        Some(*field)
                    };
                    if shared_ref_field_is_freeze(cx.table, cx.interns, owner_ty, field_opt) {
                        return Some(CanonicalSliceBase::FieldOfBound {
                            base: owner_root,
                            variant: *variant,
                            field: *field,
                        });
                    }
                }
            }
        }
    }
    // Fail closed if `cur` is a shared reborrow of a mutable reference, raw pointer, or local cell
    // (those borrows are lifetime-bounded and can be invalidated by subsequent mutations).
    if let Some(OpKind::BorrowView { root, .. }) = cx.def_of(cur).map(|d| &d.kind) {
        let backed_by_mut_or_cell = match root {
            mires_jir_ssa::repr::Root::Cell(_) => true,
            mires_jir_ssa::repr::Root::Value(owner) => {
                let owner_root = canonical_shared_ref_root(cx, *owner);
                cx.ty_of(owner_root).ok().is_none_or(|t| {
                    matches!(
                        cx.table.get(cx.table.peeled(t)).map(|d| &d.kind),
                        Some(
                            TypeKind::Reference { mutable: true, .. } | TypeKind::RawPointer { .. }
                        )
                    ) || !shared_ref_field_is_freeze(cx.table, cx.interns, t, None)
                })
            }
        };
        if backed_by_mut_or_cell {
            return None;
        }
    }
    is_bound_immutable_ssa_root(cx, cur).then_some(CanonicalSliceBase::Bound(cur))
}

/// If `slice_v` is an immutable `&[Elem]` (or `NativeVecAsSlice`/`VecAsSlice` on an immutable
/// `&Vec<Elem>`, whether bound or inlined), returns `(canonical_slice_base, elem_ty)`.
fn canonical_shared_slice_base(
    cx: &JsCx<'_>,
    slice_v: ValueId,
) -> Option<(CanonicalSliceBase, TypeId)> {
    let cur = canonical_shared_ref_root(cx, slice_v);
    let ty = cx.ty_of(cur).ok()?;
    let TypeKind::Reference {
        mutable: false,
        pointee,
    } = cx.table.get(cx.table.peeled(ty))?.kind
    else {
        return None;
    };
    let elem_ty = match cx.table.get(cx.table.peeled(pointee))?.kind {
        TypeKind::Slice(elem) => elem,
        TypeKind::Array { element, .. } => element,
        _ => return None,
    };
    // Always peel `NativeVecAsSlice`/`VecAsSlice` (and `OpKind::NativeVec(AsSlice)`) BEFORE
    // checking `is_bound_immutable_ssa_root` so two separately bound `as_slice()` calls on the
    // same `&Vec<Elem>` share one key.
    let vec_as_slice_recv = match cx.def_of(cur).map(|d| &d.kind) {
        Some(OpKind::Call {
            semantic:
                CallSemantic::Standard(
                    StandardOperation::NativeVecAsSlice | StandardOperation::VecAsSlice,
                ),
            args,
            ..
        }) => match args.as_slice() {
            [vec_ref] => Some(*vec_ref),
            _ => None,
        },
        Some(OpKind::NativeVec(nv)) => match nv.action {
            mires_jir_ssa::repr::NativeVecAction::AsSlice { vec } => Some(vec),
            _ => None,
        },
        Some(OpKind::SoaVec(soa)) => match soa.action {
            mires_jir_ssa::repr::SoaVecAction::AsSlice { vec } => Some(vec),
            _ => None,
        },
        _ => None,
    };
    if let Some(vec_ref) = vec_as_slice_recv {
        let vroot = canonical_shared_ref_root(cx, vec_ref);
        let vty = cx.ty_of(vroot).ok()?;
        let is_shared_vec = matches!(
            cx.table.get(cx.table.peeled(vty)).map(|d| &d.kind),
            Some(TypeKind::Reference {
                mutable: false,
                pointee: vec_ty,
            }) if crate::analysis::heap::global_vec_elem_ty(cx.table, *vec_ty) == Some(elem_ty)
        );
        if is_shared_vec {
            return canonical_slice_base_from_ref(cx, vroot).map(|base| (base, elem_ty));
        }
        return None;
    }
    canonical_slice_base_from_ref(cx, cur).map(|base| (base, elem_ty))
}

/// Whether bound SSA value `root` is never mutated in place by `SetField`, `SetDiscriminant`,
/// mutable `BorrowView`, or `RawView` anywhere in `cx.func`.
fn ssa_value_is_unmutated(cx: &JsCx<'_>, root: ValueId) -> bool {
    for blk in &cx.func.blocks {
        for op in blk.all_ops() {
            match &op.kind {
                OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. }
                    if canonical_copy_move_root(cx, *base) == root =>
                {
                    return false;
                }
                OpKind::BorrowView {
                    root: mires_jir_ssa::repr::Root::Value(v),
                    mutable: true,
                    ..
                }
                | OpKind::RawView {
                    root: mires_jir_ssa::repr::Root::Value(v),
                    ..
                } if canonical_copy_move_root(cx, *v) == root => {
                    return false;
                }
                _ => {}
            }
        }
    }
    true
}

/// Peels an inlined immutable shared reference `ptr_root: &T` (whose `target_field` has already
/// been verified `Freeze`) through pure `OpKind::Field` (including enum downcast `Field(Some(v),
/// 0)` on a bound unmutated `Option<&T>`), `Cast(Transmute | PtrToPtr | Subtype)` of immutable
/// pointers, and `Binary::Offset` chains down to a bound immutable SSA root.
///
/// Fails closed (`None`) on `&mut`, `*mut`, `CellLoad`, `Call`, mutated bases, or transparent
/// unions.
fn canonical_projected_shared_ptr(cx: &JsCx<'_>, ptr_root: ValueId) -> Option<ProjectedSharedPtr> {
    let is_immut_ptr_ty = |ty: TypeId| {
        matches!(
            cx.table.get(cx.table.peeled(ty)).map(|d| &d.kind),
            Some(
                TypeKind::Reference { mutable: false, .. }
                    | TypeKind::RawPointer { mutable: false, .. }
            )
        )
    };
    let bound_fallback = |cur: ValueId, step: usize| -> Option<ProjectedSharedPtr> {
        if step > 0 && is_bound_immutable_ssa_root(cx, cur) {
            let cur_ty = cx.ty_of(cur).ok()?;
            return is_immut_ptr_ty(cur_ty).then_some(ProjectedSharedPtr::Bound(cur));
        }
        None
    };
    let mut cur = ptr_root;
    for step in 0..8 {
        cur = canonical_shared_ref_root(cx, cur);
        let Some(def) = cx.def_of(cur) else {
            return bound_fallback(cur, step);
        };
        match &def.kind {
            OpKind::Field {
                base,
                variant,
                field,
            } => {
                let b = canonical_copy_move_root(cx, *base);
                let b_ty = cx.ty_of(b).ok()?;
                if cx.table.crosses_transparent_union(b_ty)
                    || matches!(
                        cx.table.get(cx.table.peeled(b_ty)).map(|d| &d.kind),
                        Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. })
                    )
                {
                    return bound_fallback(cur, step);
                }
                if is_bound_immutable_ssa_root(cx, b) {
                    if !ssa_value_is_unmutated(cx, b) {
                        return bound_fallback(cur, step);
                    }
                    return Some(ProjectedSharedPtr::FieldOfBound {
                        base: b,
                        variant: *variant,
                        field: *field,
                    });
                }
                if let Some(OpKind::Aggregate {
                    variant: agg_v,
                    active_field: None,
                    fields,
                    ..
                }) = cx.def_of(b).map(|d| &d.kind)
                {
                    if variant.unwrap_or(0) == *agg_v {
                        if let Some(&inner) = fields.get(*field as usize) {
                            let inner_ty = cx.ty_of(inner).ok()?;
                            if is_immut_ptr_ty(inner_ty) {
                                cur = inner;
                                continue;
                            }
                        }
                    }
                }
                return bound_fallback(cur, step);
            }
            OpKind::Cast {
                kind: CastKind::Transmute | CastKind::PtrToPtr | CastKind::Subtype,
                v: src,
                from,
                ..
            } => {
                if !is_immut_ptr_ty(*from) {
                    return bound_fallback(cur, step);
                }
                cur = *src;
            }
            OpKind::Binary {
                op: mires_object::jir::semantic::BinaryOp::Offset,
                l,
                r,
                ..
            } => {
                // Peel pure immutable pointer casts (`&[T] -> *const T`, `NonNull<T> -> *const T`)
                // and immutable `NativeVecAsPtr(&Vec<T>)` on `l` so two separate `slice.as_ptr().add(e)`
                // chains share the same canonical `ptr_base`.
                let mut l_root = canonical_shared_ref_root(cx, *l);
                for _ in 0..4 {
                    let Some(ldef) = cx.def_of(l_root) else {
                        break;
                    };
                    match &ldef.kind {
                        OpKind::Cast {
                            kind: CastKind::Transmute | CastKind::PtrToPtr | CastKind::Subtype,
                            v: src,
                            from,
                            ..
                        } if is_immut_ptr_ty(*from) => {
                            l_root = canonical_shared_ref_root(cx, *src);
                        }
                        OpKind::Call {
                            semantic: CallSemantic::Standard(StandardOperation::NativeVecAsPtr),
                            args,
                            ..
                        } if args.len() == 1
                            && cx.ty_of(args[0]).ok().is_some_and(|t| {
                                matches!(
                                    cx.table.get(cx.table.peeled(t)).map(|d| &d.kind),
                                    Some(TypeKind::Reference { mutable: false, .. })
                                )
                            }) =>
                        {
                            l_root = canonical_shared_ref_root(cx, args[0]);
                        }
                        OpKind::NativeVec(nv)
                            if matches!(
                                nv.action,
                                mires_jir_ssa::repr::NativeVecAction::AsPtr { vec }
                                    if cx.ty_of(vec).ok().is_some_and(|t| {
                                        matches!(
                                            cx.table.get(cx.table.peeled(t)).map(|d| &d.kind),
                                            Some(TypeKind::Reference { mutable: false, .. })
                                        )
                                    })
                            ) =>
                        {
                            if let mires_jir_ssa::repr::NativeVecAction::AsPtr { vec } = nv.action {
                                l_root = canonical_shared_ref_root(cx, vec);
                            }
                        }
                        OpKind::SoaVec(soa)
                            if matches!(
                                soa.action,
                                mires_jir_ssa::repr::SoaVecAction::AsPtr { vec }
                                    if cx.ty_of(vec).ok().is_some_and(|t| {
                                        matches!(
                                            cx.table.get(cx.table.peeled(t)).map(|d| &d.kind),
                                            Some(TypeKind::Reference { mutable: false, .. })
                                        )
                                    })
                            ) =>
                        {
                            if let mires_jir_ssa::repr::SoaVecAction::AsPtr { vec } = soa.action {
                                l_root = canonical_shared_ref_root(cx, vec);
                            }
                        }
                        _ => break,
                    }
                }
                let l_ty = cx.ty_of(l_root).ok()?;
                if !is_immut_ptr_ty(l_ty) || !is_bound_immutable_ssa_root(cx, l_root) {
                    return bound_fallback(cur, step);
                }
                let r_root = canonical_slice_index_root(cx, *r);
                if is_bound_immutable_ssa_root(cx, r_root) {
                    return Some(ProjectedSharedPtr::OffsetBound {
                        ptr_base: l_root,
                        offset: r_root,
                    });
                }
                if let Some(OpKind::Const(ConstTree::Scalar { bits, .. })) =
                    cx.def_of(r_root).map(|d| &d.kind)
                {
                    return Some(ProjectedSharedPtr::OffsetConst {
                        ptr_base: l_root,
                        offset_bits: *bits,
                    });
                }
                return bound_fallback(cur, step);
            }
            _ => return bound_fallback(cur, step),
        }
    }
    None
}

/// If `ptr_ref` is an immutable borrow projecting a field (and/or slice element) from a bound
/// immutable SSA root, returns its canonical `BstrOutKey`.
fn canonical_bstr_out_key_from_shared_ref(
    cx: &JsCx<'_>,
    ptr_ref: ValueId,
    kind: BstrOutDerefKind,
) -> Option<BstrOutKey> {
    let ptr_ref = canonical_shared_ref_root(cx, ptr_ref);
    if let Some(OpKind::BorrowView {
        root: mires_jir_ssa::repr::Root::Value(b),
        path,
        mutable: false,
    }) = cx.def_of(ptr_ref).map(|d| &d.kind)
    {
        let base = canonical_shared_ref_root(cx, *b);
        match path.as_slice() {
            [mires_jir_ssa::repr::Proj::Field { field, .. }] => {
                if let Some(OpKind::Deref(inner_ptr)) = cx.def_of(base).map(|d| &d.kind) {
                    let ptr_root = canonical_shared_ref_root(cx, *inner_ptr);
                    if let Ok(ptr_ty) = cx.ty_of(ptr_root) {
                        if shared_ref_field_is_freeze(cx.table, cx.interns, ptr_ty, Some(*field)) {
                            if let Some(OpKind::BorrowView {
                                root: mires_jir_ssa::repr::Root::Value(sl),
                                path: inner_path,
                                mutable: false,
                            }) = cx.def_of(ptr_root).map(|d| &d.kind)
                            {
                                if let [mires_jir_ssa::repr::Proj::Deref, mires_jir_ssa::repr::Proj::Index(idx)] =
                                    inner_path.as_slice()
                                {
                                    let idx_root = canonical_slice_index_root(cx, *idx);
                                    if is_bound_immutable_ssa_root(cx, idx_root) {
                                        if let Some((slice_base, elem_ty)) =
                                            canonical_shared_slice_base(cx, *sl)
                                        {
                                            if type_field_is_freeze(
                                                cx.table,
                                                cx.interns,
                                                elem_ty,
                                                Some(*field),
                                            ) {
                                                return Some(make_slice_elem_bstr_out_key(
                                                    slice_base,
                                                    idx_root,
                                                    Some(*field),
                                                    kind,
                                                ));
                                            }
                                        }
                                    }
                                }
                            }
                            if let Some(proj_ptr) = canonical_projected_shared_ptr(cx, ptr_root) {
                                return Some(BstrOutKey::SharedProjectedPtrStr {
                                    ptr: proj_ptr,
                                    field: Some(*field),
                                    kind,
                                });
                            }
                            if is_bound_immutable_ssa_root(cx, ptr_root) {
                                return Some(BstrOutKey::SharedFieldStr {
                                    base: ptr_root,
                                    variant: None,
                                    field: *field,
                                    kind,
                                });
                            }
                        }
                    }
                }
                if is_bound_immutable_ssa_root(cx, base)
                    && cx.ty_of(base).ok().is_some_and(|t| {
                        !matches!(
                            cx.table.get(cx.table.peeled(t)).map(|d| &d.kind),
                            Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. })
                        )
                    })
                {
                    return Some(BstrOutKey::SharedFieldStr {
                        base,
                        variant: None,
                        field: *field,
                        kind,
                    });
                }
            }
            [mires_jir_ssa::repr::Proj::Deref, mires_jir_ssa::repr::Proj::Downcast { variant }, mires_jir_ssa::repr::Proj::Field { field, .. }] =>
            {
                let base_ty = cx.ty_of(base).ok()?;
                if shared_ref_field_is_freeze(cx.table, cx.interns, base_ty, None)
                    && is_bound_immutable_ssa_root(cx, base)
                {
                    return Some(BstrOutKey::SharedFieldStr {
                        base,
                        variant: Some(*variant),
                        field: *field,
                        kind,
                    });
                }
            }
            [mires_jir_ssa::repr::Proj::Deref, mires_jir_ssa::repr::Proj::Field { field, .. }] => {
                let base_ty = cx.ty_of(base).ok()?;
                if !shared_ref_field_is_freeze(cx.table, cx.interns, base_ty, Some(*field)) {
                    return None;
                }
                // Check deeper immutable slice-element & projected-pointer origins BEFORE
                // falling back to `is_bound_immutable_ssa_root(base)`, so two separately bound
                // borrows of the same `slice[idx]` or `Offset(ptr, idx)` share one `BstrOutKey`.
                if let Some(OpKind::BorrowView {
                    root: mires_jir_ssa::repr::Root::Value(sl),
                    path: inner_path,
                    mutable: false,
                }) = cx.def_of(base).map(|d| &d.kind)
                {
                    if let [mires_jir_ssa::repr::Proj::Deref, mires_jir_ssa::repr::Proj::Index(idx)] =
                        inner_path.as_slice()
                    {
                        let idx_root = canonical_slice_index_root(cx, *idx);
                        if is_bound_immutable_ssa_root(cx, idx_root) {
                            if let Some((slice_base, elem_ty)) =
                                canonical_shared_slice_base(cx, *sl)
                            {
                                if type_field_is_freeze(cx.table, cx.interns, elem_ty, Some(*field))
                                {
                                    return Some(make_slice_elem_bstr_out_key(
                                        slice_base,
                                        idx_root,
                                        Some(*field),
                                        kind,
                                    ));
                                }
                            }
                        }
                    }
                }
                if let Some(proj_ptr) = canonical_projected_shared_ptr(cx, base) {
                    return Some(BstrOutKey::SharedProjectedPtrStr {
                        ptr: proj_ptr,
                        field: Some(*field),
                        kind,
                    });
                }
                if is_bound_immutable_ssa_root(cx, base) {
                    return Some(BstrOutKey::SharedFieldStr {
                        base,
                        variant: None,
                        field: *field,
                        kind,
                    });
                }
            }
            [mires_jir_ssa::repr::Proj::Deref, mires_jir_ssa::repr::Proj::Index(idx)] => {
                let idx_root = canonical_slice_index_root(cx, *idx);
                if is_bound_immutable_ssa_root(cx, idx_root) {
                    if let Some((slice_base, elem_ty)) = canonical_shared_slice_base(cx, base) {
                        if type_field_is_freeze(cx.table, cx.interns, elem_ty, None) {
                            return Some(make_slice_elem_bstr_out_key(
                                slice_base, idx_root, None, kind,
                            ));
                        }
                    }
                }
            }
            [mires_jir_ssa::repr::Proj::Deref, mires_jir_ssa::repr::Proj::Index(idx), mires_jir_ssa::repr::Proj::Field { field, .. }] =>
            {
                let idx_root = canonical_slice_index_root(cx, *idx);
                if is_bound_immutable_ssa_root(cx, idx_root) {
                    if let Some((slice_base, elem_ty)) = canonical_shared_slice_base(cx, base) {
                        if type_field_is_freeze(cx.table, cx.interns, elem_ty, Some(*field)) {
                            return Some(make_slice_elem_bstr_out_key(
                                slice_base,
                                idx_root,
                                Some(*field),
                                kind,
                            ));
                        }
                    }
                }
            }
            _ => {}
        }
    }
    if cx
        .ty_of(ptr_ref)
        .ok()
        .is_some_and(|t| shared_ref_field_is_freeze(cx.table, cx.interns, t, None))
    {
        if let Some(proj_ptr) = canonical_projected_shared_ptr(cx, ptr_ref) {
            return Some(BstrOutKey::SharedProjectedPtrStr {
                ptr: proj_ptr,
                field: None,
                kind,
            });
        }
    }
    if is_bound_immutable_ssa_root(cx, ptr_ref) && kind != BstrOutDerefKind::DirectStr {
        return Some(BstrOutKey::StrOfSharedDeref { ptr: ptr_ref, kind });
    }
    None
}

fn is_rc_deref_call(
    cx: &JsCx<'_>,
    callee: &mires_jir_ssa::repr::RCallee,
    semantic: &CallSemantic,
) -> bool {
    if matches!(semantic, CallSemantic::Standard(StandardOperation::RcDeref)) {
        return true;
    }
    let Some(rc_cell_ops) = cx.plans.repr.rc_cell_ops else {
        return false;
    };
    let mires_jir_ssa::repr::RCallee::Direct { link_name, .. } = callee else {
        return false;
    };
    cx.interns
        .str(*link_name)
        .and_then(|name| rc_cell_ops.get(name))
        .is_some_and(|inline| inline.op == StandardOperation::RcDeref)
}

/// Extracts a canonical `BstrOutKey` for a `&str` argument if its underlying UTF-8 bytes are
/// guaranteed immutable across every dominated point in the CFG.
fn canonical_bstr_out_key(cx: &JsCx<'_>, arg: ValueId) -> Option<BstrOutKey> {
    let mut cur = canonical_shared_ref_root(cx, arg);
    let ty = cx.ty_of(cur).ok()?;
    if !value::is_const_str_ptr(cx.table, ty) {
        return None;
    }
    // Peel transparent single-non-ZST-field `&str` wrappers (e.g. `struct Text(&str)` -> `.0`)
    // and immutable shared reborrows.
    for _ in 0..4 {
        cur = canonical_shared_ref_root(cx, cur);
        let Some(OpKind::Field {
            base,
            variant: None,
            field,
        }) = cx.def_of(cur).map(|d| &d.kind)
        else {
            break;
        };
        let b = canonical_shared_ref_root(cx, *base);
        let Ok(bty) = cx.ty_of(b) else {
            break;
        };
        if !cx.table.crosses_transparent_union(bty)
            && cx
                .table
                .transparent_field(bty)
                .is_some_and(|tf| tf.field.as_u32() == *field)
            && value::is_const_str_ptr(cx.table, bty)
        {
            cur = b;
            continue;
        }
        break;
    }
    if let Some(def) = cx.def_of(cur) {
        match &def.kind {
            OpKind::Call {
                callee,
                semantic,
                args,
                ..
            } if args.len() == 1 => {
                let ptr_ref = canonical_shared_ref_root(cx, args[0]);
                let ref_ty = cx.ty_of(ptr_ref).ok()?;
                if matches!(
                    semantic,
                    CallSemantic::Standard(
                        StandardOperation::NativeStrAsStr | StandardOperation::StringAsStr
                    )
                ) && cx.heap().native_string_enabled()
                    && !cx.is_fat_str()
                {
                    let is_shared_string_ref = matches!(
                        cx.table.get(cx.table.peeled(ref_ty)).map(|d| &d.kind),
                        Some(TypeKind::Reference {
                            mutable: false,
                            pointee,
                        }) if is_rust_owned_string_ty(cx.table, *pointee)
                    );
                    if is_shared_string_ref {
                        if let Some(key) = canonical_bstr_out_key_from_shared_ref(
                            cx,
                            ptr_ref,
                            BstrOutDerefKind::StringAsStr,
                        ) {
                            return Some(key);
                        }
                    }
                } else if is_rc_deref_call(cx, callee, semantic) {
                    let is_shared_rc_ref = matches!(
                        cx.table.get(cx.table.peeled(ref_ty)).map(|d| &d.kind),
                        Some(TypeKind::Reference {
                            mutable: false,
                            pointee,
                        }) if cx.table.is_freeze(*pointee)
                            && cx.table.get(cx.table.peeled(*pointee)).is_some_and(|d| {
                                matches!(
                                    d.candidate(),
                                    RepresentationCandidate::Rc | RepresentationCandidate::Arc
                                )
                            })
                    );
                    if is_shared_rc_ref {
                        if let Some(key) = canonical_bstr_out_key_from_shared_ref(
                            cx,
                            ptr_ref,
                            BstrOutDerefKind::RcStrDeref,
                        ) {
                            return Some(key);
                        }
                    }
                }
            }
            OpKind::Field {
                base,
                variant,
                field,
            } => {
                let b = canonical_shared_ref_root(cx, *base);
                let ptr_root_opt = match cx.def_of(b).map(|d| &d.kind) {
                    Some(OpKind::Deref(ptr)) => Some(canonical_shared_ref_root(cx, *ptr)),
                    _ if cx.ty_of(b).ok().is_some_and(|t| {
                        matches!(
                            cx.table.get(cx.table.peeled(t)).map(|d| &d.kind),
                            Some(TypeKind::Reference { mutable: false, .. })
                        )
                    }) =>
                    {
                        Some(b)
                    }
                    _ => None,
                };
                if let Some(ptr_root) = ptr_root_opt {
                    if let Ok(ptr_ty) = cx.ty_of(ptr_root) {
                        let field_opt = if variant.is_some() {
                            None
                        } else {
                            Some(*field)
                        };
                        if shared_ref_field_is_freeze(cx.table, cx.interns, ptr_ty, field_opt) {
                            // Peel slice-element and projected-pointer chains BEFORE falling back
                            // to `is_bound_immutable_ssa_root(ptr_root)` so two separately bound
                            // `&slice[e]` / `Offset(ptr, e)` reads share ONE `BstrOutKey`.
                            if variant.is_none() {
                                if let Some(OpKind::BorrowView {
                                    root: mires_jir_ssa::repr::Root::Value(sl),
                                    path,
                                    mutable: false,
                                }) = cx.def_of(ptr_root).map(|d| &d.kind)
                                {
                                    if let [mires_jir_ssa::repr::Proj::Deref, mires_jir_ssa::repr::Proj::Index(idx)] =
                                        path.as_slice()
                                    {
                                        let idx_root = canonical_slice_index_root(cx, *idx);
                                        if is_bound_immutable_ssa_root(cx, idx_root) {
                                            if let Some((slice_base, elem_ty)) =
                                                canonical_shared_slice_base(cx, *sl)
                                            {
                                                if type_field_is_freeze(
                                                    cx.table,
                                                    cx.interns,
                                                    elem_ty,
                                                    Some(*field),
                                                ) {
                                                    return Some(make_slice_elem_bstr_out_key(
                                                        slice_base,
                                                        idx_root,
                                                        Some(*field),
                                                        BstrOutDerefKind::DirectStr,
                                                    ));
                                                }
                                            }
                                        }
                                    }
                                }
                                if let Some(proj_ptr) = canonical_projected_shared_ptr(cx, ptr_root)
                                {
                                    return Some(BstrOutKey::SharedProjectedPtrStr {
                                        ptr: proj_ptr,
                                        field: Some(*field),
                                        kind: BstrOutDerefKind::DirectStr,
                                    });
                                }
                            }
                            if is_bound_immutable_ssa_root(cx, ptr_root) {
                                return Some(BstrOutKey::SharedFieldStr {
                                    base: ptr_root,
                                    variant: *variant,
                                    field: *field,
                                    kind: BstrOutDerefKind::DirectStr,
                                });
                            }
                        }
                    }
                }
                if is_bound_immutable_ssa_root(cx, b)
                    && cx.ty_of(b).ok().is_some_and(|t| {
                        !matches!(
                            cx.table.get(cx.table.peeled(t)).map(|d| &d.kind),
                            Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. })
                        )
                    })
                    && (variant.is_none() || ssa_value_is_unmutated(cx, b))
                {
                    return Some(BstrOutKey::SharedFieldStr {
                        base: b,
                        variant: *variant,
                        field: *field,
                        kind: BstrOutDerefKind::DirectStr,
                    });
                }
            }
            OpKind::Deref(ptr) => {
                if let Some(key) =
                    canonical_bstr_out_key_from_shared_ref(cx, *ptr, BstrOutDerefKind::DirectStr)
                {
                    return Some(key);
                }
            }
            OpKind::CellLoad(cell) if cell_is_write_once_non_cyclic(cx, *cell) => {
                return Some(BstrOutKey::CellStrVal(*cell));
            }
            _ => {}
        }
    }
    if !is_bound_immutable_ssa_root(cx, cur) {
        return None;
    }
    Some(BstrOutKey::StrVal(cur))
}

/// Computes a collision-free deterministic prelude temp name for caching `__rt.bstr_out(key)`.
fn bstr_out_cse_temp_name(cx: &JsCx<'_>, key: BstrOutKey) -> String {
    let kind_tag = |k: BstrOutDerefKind| match k {
        BstrOutDerefKind::DirectStr => "",
        BstrOutDerefKind::StringAsStr => "s",
        BstrOutDerefKind::RcStrDeref => "r",
    };
    let base = match key {
        BstrOutKey::StrVal(v) => format!("$bo{}", v.0),
        BstrOutKey::CellStrVal(c) => format!("$boc{}", c.0),
        BstrOutKey::StrOfSharedDeref { ptr, kind } => {
            format!("$bo{}_{}", kind_tag(kind), ptr.0)
        }
        BstrOutKey::SharedFieldStr {
            base,
            variant: None,
            field,
            kind,
        } => {
            format!("$bof{}_{}_{}", kind_tag(kind), base.0, field)
        }
        BstrOutKey::SharedFieldStr {
            base,
            variant: Some(v),
            field,
            kind,
        } => {
            format!("$bofv{}_{}_{v}_{}", kind_tag(kind), base.0, field)
        }
        BstrOutKey::SharedSliceElemStr {
            slice_base,
            index,
            field: None,
            kind,
        } => format!("$boi{}_{}_{}", kind_tag(kind), slice_base.0, index.0),
        BstrOutKey::SharedSliceElemStr {
            slice_base,
            index,
            field: Some(f),
            kind,
        } => format!("$boif{}_{}_{}_{}", kind_tag(kind), slice_base.0, index.0, f),
        BstrOutKey::SharedFieldSliceElemStr {
            base,
            variant,
            base_field,
            index,
            elem_field,
            kind,
        } => {
            let v_tag = match variant {
                Some(v) => format!("v{v}"),
                None => String::from("n"),
            };
            let ef_tag = match elem_field {
                Some(f) => format!("f{f}"),
                None => String::new(),
            };
            format!(
                "$bofs{}_{}_{v_tag}_{base_field}_{}_{ef_tag}",
                kind_tag(kind),
                base.0,
                index.0
            )
        }
        BstrOutKey::SharedProjectedPtrStr { ptr, field, kind } => {
            let f_tag = match field {
                Some(f) => format!("f{f}"),
                None => String::new(),
            };
            match ptr {
                ProjectedSharedPtr::Bound(v) => {
                    format!("$bopb{}_{}_{f_tag}", kind_tag(kind), v.0)
                }
                ProjectedSharedPtr::FieldOfBound {
                    base,
                    variant,
                    field: pf,
                } => {
                    let v_tag = match variant {
                        Some(v) => format!("v{v}"),
                        None => String::from("n"),
                    };
                    format!("$bopf{}_{}_{v_tag}_{pf}_{f_tag}", kind_tag(kind), base.0)
                }
                ProjectedSharedPtr::OffsetBound { ptr_base, offset } => {
                    format!(
                        "$bopo{}_{}_{}_{f_tag}",
                        kind_tag(kind),
                        ptr_base.0,
                        offset.0
                    )
                }
                ProjectedSharedPtr::OffsetConst {
                    ptr_base,
                    offset_bits,
                } => {
                    format!(
                        "$bopc{}_{}_{offset_bits}_{f_tag}",
                        kind_tag(kind),
                        ptr_base.0
                    )
                }
            }
        }
    };
    let collides = |cand: &str| {
        cx.plan.globals.contains(cand)
            || cx.state.formal_param_names.contains(cand)
            || cx.plan.names.values().any(|n| n == cand)
            || cx.plan.cell_names.values().any(|n| n == cand)
    };
    if !collides(&base) {
        return base;
    }
    let mut suffix = 1u32;
    loop {
        let cand = format!("{base}${suffix}");
        if !collides(&cand) {
            return cand;
        }
        suffix += 1;
    }
}

/// Resolves the `(block, op_index)` of host call `op` even when `op` is inlined into another op
/// or into a block terminator (where `cx.state.cur_op_loc` points at the consumer or `None`).
fn locate_host_op(cx: &JsCx<'_>, op: &Op) -> Option<(mires_jir_ssa::repr::RBlockId, u32)> {
    if let Some(res) = op.result {
        if let Some((bb, oi)) = cx.state.cur_op_loc {
            if cx.func.blocks[bb]
                .all_ops()
                .nth(oi as usize)
                .is_some_and(|cand| cand.result == Some(res))
            {
                return Some((bb, oi));
            }
        }
        for (bb, block) in cx.func.blocks.iter_enumerated() {
            for (oi, cand) in block.all_ops().enumerate() {
                if cand.result == Some(res) {
                    return Some((bb, oi as u32));
                }
            }
        }
        return None;
    }
    cx.state.cur_op_loc
}

/// Effective execution `(oi, is_invoke)` within `bb` for a host op guaranteed to execute
/// unconditionally when `bb` runs. For non-inlined ops returns `(oi, is_invoke)`; for inlined
/// ops walks the single-use chain strictly within `bb` through eager non-short-circuiting ops or
/// terminators (`Switch` scrutinee, `Return`, `Throw`, `Goto` args).
fn bstr_out_unconditional_exec_loc(
    cx: &JsCx<'_>,
    bb: mires_jir_ssa::repr::RBlockId,
    oi: u32,
) -> Option<(u32, bool)> {
    let block = &cx.func.blocks[bb];
    let mut cur_oi = oi as usize;
    let op = block.all_ops().nth(cur_oi)?;
    let Some(mut cur_val) = op.result else {
        return Some((oi, block.is_invoke_op(cur_oi)));
    };
    if !cx.is_inline(cur_val) {
        return Some((oi, block.is_invoke_op(cur_oi)));
    }
    for _ in 0..16 {
        let mut op_consumer: Option<(usize, &Op)> = None;
        let mut op_use_count = 0usize;
        for (ci, cand) in block.all_ops().enumerate() {
            let mut hits = 0usize;
            cand.kind.for_each_use(|u| {
                if u == cur_val {
                    hits += 1;
                }
            });
            if hits > 0 {
                op_use_count += hits;
                op_consumer = Some((ci, cand));
            }
        }
        let mut term_use_count = 0usize;
        block.term.for_each_use(|u| {
            if u == cur_val {
                term_use_count += 1;
            }
        });
        if op_use_count + term_use_count != 1 {
            return None;
        }
        if term_use_count == 1 {
            let term_eager = match &block.term {
                mires_jir_ssa::repr::RTerm::Return(Some(v))
                | mires_jir_ssa::repr::RTerm::Throw(Some(v))
                | mires_jir_ssa::repr::RTerm::Switch { scrut: v, .. } => *v == cur_val,
                mires_jir_ssa::repr::RTerm::Goto(t) => t.args.contains(&cur_val),
                _ => false,
            };
            return term_eager.then_some((block.all_ops().count() as u32, false));
        }
        let (ci, cand) = op_consumer?;
        if ci <= cur_oi {
            return None;
        }
        let eager = match &cand.kind {
            OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Cast { .. }
            | OpKind::Aggregate { .. }
            | OpKind::Repeat { .. }
            | OpKind::CellStore { .. }
            | OpKind::StoreThrough { .. }
            | OpKind::SetField { .. }
            | OpKind::Unary { .. }
            | OpKind::Binary { .. }
            | OpKind::Assert { .. }
            | OpKind::NativeMap(_)
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_) => true,
            OpKind::Field { .. } | OpKind::BorrowView { .. } => {
                !cand.result.is_some_and(|r| cx.is_zst_value(r))
            }
            OpKind::Call { semantic, .. } => match semantic {
                CallSemantic::Ordinary
                | CallSemantic::Standard(_)
                | CallSemantic::GlobalAllocator
                | CallSemantic::RawParts => true,
                CallSemantic::Host(_) => matches!(
                    family(cx, cand),
                    Some(
                        Family::Extern(_)
                            | Family::Block(_)
                            | Family::Host(
                                HostIntrinsic::ObjLit
                                    | HostIntrinsic::ArrLit
                                    | HostIntrinsic::SlotGet
                                    | HostIntrinsic::SlotSet
                                    | HostIntrinsic::PropGet
                                    | HostIntrinsic::PropSet
                                    | HostIntrinsic::Erase
                                    | HostIntrinsic::Read
                                    | HostIntrinsic::Add
                                    | HostIntrinsic::StrictEq
                                    | HostIntrinsic::SameCaptureIdentity
                                    | HostIntrinsic::BadRead
                                    | HostIntrinsic::Throw
                                    | HostIntrinsic::Invoke
                                    | HostIntrinsic::IsNull
                                    | HostIntrinsic::IsUndefined
                                    | HostIntrinsic::IsBoolean
                                    | HostIntrinsic::IsNumber
                                    | HostIntrinsic::IsBigInt
                                    | HostIntrinsic::IsString
                                    | HostIntrinsic::IsObject
                                    | HostIntrinsic::IsFunction
                                    | HostIntrinsic::IsError
                                    | HostIntrinsic::IsInteger
                                    | HostIntrinsic::Truthy
                            )
                    )
                ),
            },
            _ => false,
        };
        if !eager {
            return None;
        }
        cur_oi = ci;
        match cand.result {
            Some(next_v) if cx.is_inline(next_v) => cur_val = next_v,
            _ => return Some((ci as u32, block.is_invoke_op(ci))),
        }
    }
    None
}

/// Counts how many direct `&str` arguments of host call `cand_op` unconditionally decode `key`
/// via `bstr_out`.
fn op_unconditional_bstr_out_uses(cx: &JsCx<'_>, cand_op: &Op, key: BstrOutKey) -> usize {
    let OpKind::Call { args, .. } = &cand_op.kind else {
        return 0;
    };
    let Some(fam) = family(cx, cand_op) else {
        return 0;
    };
    let check_arg = |arg: ValueId| -> bool {
        let carrier = cx
            .func
            .values
            .get(arg)
            .map(|v| v.carrier)
            .unwrap_or(mires_jir_ssa::repr::Carrier::Baseline);
        carrier != mires_jir_ssa::repr::Carrier::FmtKernel
            && !is_known_ascii_str_arg(cx, arg)
            && canonical_bstr_out_key(cx, arg) == Some(key)
    };
    match fam {
        Family::Extern(bytes) => {
            let variadic = std::str::from_utf8(bytes)
                .ok()
                .and_then(|t| Descriptor::decode(t).ok())
                .is_some_and(|d| d.is_variadic());
            let slice_end = if variadic {
                args.len().saturating_sub(1)
            } else {
                args.len()
            };
            args[..slice_end].iter().filter(|&&a| check_arg(a)).count()
        }
        Family::Block(_) => args.iter().filter(|&&a| check_arg(a)).count(),
        Family::Host(
            HostIntrinsic::ObjLit
            | HostIntrinsic::ArrLit
            | HostIntrinsic::SlotGet
            | HostIntrinsic::SlotSet
            | HostIntrinsic::PropGet
            | HostIntrinsic::PropSet
            | HostIntrinsic::Erase
            | HostIntrinsic::Add
            | HostIntrinsic::StrictEq
            | HostIntrinsic::SameCaptureIdentity
            | HostIntrinsic::BadRead
            | HostIntrinsic::Throw,
        ) => args.iter().filter(|&&a| check_arg(a)).count(),
        Family::Host(HostIntrinsic::Invoke) => {
            args.iter().take(2).filter(|&&a| check_arg(a)).count()
        }
        _ => 0,
    }
}

fn bstr_out_producer_dominates(
    cfg: &crate::opt::cfg::Cfg,
    func: &mires_jir_ssa::repr::Func,
    prod_bb: mires_jir_ssa::repr::RBlockId,
    prod_eff_oi: u32,
    prod_is_invoke: bool,
    use_bb: mires_jir_ssa::repr::RBlockId,
    use_eff_oi: u32,
) -> bool {
    if prod_bb == use_bb {
        return prod_eff_oi < use_eff_oi;
    }
    if !prod_is_invoke {
        return cfg.doms.dominates(prod_bb, use_bb);
    }
    matches!(
        &func.blocks[prod_bb].term,
        mires_jir_ssa::repr::RTerm::Invoke { normal, unwind, .. }
            if normal.block != unwind.block && cfg.doms.dominates(normal.block, use_bb)
    )
}

/// Common-subexpression elimination for repeated `__rt.bstr_out(v)` on the same canonical
/// immutable `&str` key across a basic block or dominating CFG path in optimized `Bytes` mode.
///
/// Soundness: every unconditionally executed dominating producer (including single-use inlined
/// host calls such as `host::get` / `Reflect.has` feeding eager ops or `Switch` scrutinees)
/// assigns the deterministic prelude temp `$bo*`, and every strictly dominated use reads `$bo*`
/// (remaining safe under structured block duplication because every copy of the producer block
/// still executes the assignment before its dominated uses, and safe under loops because the
/// key's root dominates every producer so each loop iteration refreshes `$bo*`).
fn try_cse_bstr_out(
    cx: &mut JsCx<'_>,
    op: &Op,
    arg: ValueId,
    value: &Expr,
    seen_in_op: &mut BTreeSet<BstrOutKey>,
) -> Option<Expr> {
    if !cx.opts.is_optimized() || !cx.str_repr.is_bytes() {
        return None;
    }
    if super::ast_util::expr_has_side_effect(value) {
        return None;
    }
    let key = canonical_bstr_out_key(cx, arg)?;
    if let BstrOutKey::StrVal(canon) = key {
        if is_known_ascii_str_arg(cx, canon) {
            return None;
        }
    }
    let (cur_bb, cur_oi) = locate_host_op(cx, op)?;
    let (cur_eff_oi, cur_is_invoke) = bstr_out_unconditional_exec_loc(cx, cur_bb, cur_oi)?;
    let temp_name = bstr_out_cse_temp_name(cx, key);
    if seen_in_op.contains(&key) {
        return Some(jsast::id(temp_name));
    }

    let cfg = crate::opt::cfg::Cfg::of(cx.func);

    // 1. Check whether any strictly dominating unconditional host op already computed `$bo*`.
    let mut walk_bb = Some(cur_bb);
    while let Some(bb) = walk_bb {
        let block = &cx.func.blocks[bb];
        for (oi_usize, cand) in block.all_ops().enumerate() {
            let oi = oi_usize as u32;
            if op_unconditional_bstr_out_uses(cx, cand, key) == 0 {
                continue;
            }
            let Some((prod_eff_oi, prod_is_invoke)) = bstr_out_unconditional_exec_loc(cx, bb, oi)
            else {
                continue;
            };
            if bstr_out_producer_dominates(
                &cfg,
                cx.func,
                bb,
                prod_eff_oi,
                prod_is_invoke,
                cur_bb,
                cur_eff_oi,
            ) {
                if !cx.state.temps.contains(&temp_name) {
                    cx.state.temps.push(temp_name.clone());
                }
                seen_in_op.insert(key);
                return Some(jsast::id(temp_name));
            }
        }
        walk_bb = cfg.doms.idom[bb];
    }

    // 2. No strictly dominating producer exists: if THIS op unconditionally executes and
    //    dominates at least one subsequent `bstr_out(key)` use (or uses `key` twice itself),
    //    assign `$bo*`.
    let self_uses = op_unconditional_bstr_out_uses(cx, op, key);
    if self_uses == 0 {
        return None;
    }
    let mut has_later_dominated_use = self_uses >= 2;
    if !has_later_dominated_use {
        'scan: for (bb_id, block) in cx.func.blocks.iter_enumerated() {
            if bb_id != cur_bb && !cfg.doms.dominates(cur_bb, bb_id) {
                continue;
            }
            for (oi_usize, cand) in block.all_ops().enumerate() {
                let oi = oi_usize as u32;
                if op_unconditional_bstr_out_uses(cx, cand, key) == 0 {
                    continue;
                }
                let Some((use_eff_oi, _)) = bstr_out_unconditional_exec_loc(cx, bb_id, oi) else {
                    continue;
                };
                if bstr_out_producer_dominates(
                    &cfg,
                    cx.func,
                    cur_bb,
                    cur_eff_oi,
                    cur_is_invoke,
                    bb_id,
                    use_eff_oi,
                ) {
                    has_later_dominated_use = true;
                    break 'scan;
                }
            }
        }
    }
    if !has_later_dominated_use {
        return None;
    }
    if !cx.state.temps.contains(&temp_name) {
        cx.state.temps.push(temp_name.clone());
    }
    seen_in_op.insert(key);
    let converted = crate::lower::bstr::host_out_for(value.clone(), cx.str_repr);
    Some(jsast::assign(
        jsast::AssignTarget::ident(temp_name),
        converted,
    ))
}

/// What the host is handed for the Rust value `arg`, spelled `value`, with static ASCII literal
/// bypass and per-block / dominating-path `bstr_out` CSE.
fn host_argument_with_cse(
    cx: &mut JsCx<'_>,
    op: &Op,
    arg: ValueId,
    value: Expr,
    seen_in_op: &mut BTreeSet<BstrOutKey>,
) -> Res<Expr> {
    let carrier = cx
        .func
        .values
        .get(arg)
        .map(|v| v.carrier)
        .unwrap_or(mires_jir_ssa::repr::Carrier::Baseline);
    let ty = cx.ty_of(arg)?;
    if value::is_const_str_ptr(cx.table, ty) {
        if let Some(static_s) = super::module_ops::const_str_arg(cx, arg) {
            if static_s.is_ascii() && jsast::is_droppable(&value) {
                return Ok(jsast::string(static_s));
            }
        }
    }
    let known_ascii = is_known_ascii_str_arg(cx, arg);
    if !known_ascii
        && carrier != mires_jir_ssa::repr::Carrier::FmtKernel
        && value::is_const_str_ptr(cx.table, ty)
    {
        if let Some(cse_expr) = try_cse_bstr_out(cx, op, arg, &value, seen_in_op) {
            return Ok(cse_expr);
        }
    }
    host_argument_for_ty(cx, ty, value, known_ascii, carrier, 0)
}

/// What the host is handed for the Rust value `arg`, spelled `value`.
///
/// Unwraps `Option<T>` parameters (`Some(v)` -> lowered `v`, `None` -> `undefined`) across all
/// `EnumRepr` layouts, and decodes every `str` (or host-string `String`) to host UTF-16 text.
fn host_argument(cx: &JsCx<'_>, arg: ValueId, value: Expr) -> Res<Expr> {
    let carrier = cx
        .func
        .values
        .get(arg)
        .map(|v| v.carrier)
        .unwrap_or(mires_jir_ssa::repr::Carrier::Baseline);
    let ty = cx.ty_of(arg)?;
    if value::is_const_str_ptr(cx.table, ty) {
        if let Some(static_s) = super::module_ops::const_str_arg(cx, arg) {
            if static_s.is_ascii() && jsast::is_droppable(&value) {
                return Ok(jsast::string(static_s));
            }
        }
    }
    let known_ascii = is_known_ascii_str_arg(cx, arg);
    host_argument_for_ty(cx, ty, value, known_ascii, carrier, 0)
}

/// [`crate::lower::bstr::host_convert_for`] at a host crossing, its refusal a decline that names it.
pub(super) fn crossing(
    cx: &JsCx<'_>,
    ty: TypeId,
    value: Expr,
    direction: crate::lower::bstr::Crossing,
) -> Res<Expr> {
    let mode = cx.str_repr;
    crate::lower::bstr::host_convert_for(cx.table, cx.interns, ty, value, direction, mode).map_err(
        |why| {
            decline(
                OpClass::Host,
                format!("cannot convert `str` value at the host boundary: {why}"),
            )
        },
    )
}

// ---------------------------------------------------------------------------------------------
// `js!{}`
// ---------------------------------------------------------------------------------------------

/// Lowers a call to a `js!{}` marker.
fn js_block(cx: &mut JsCx<'_>, op: &Op, bytes: &[u8], args: &[ValueId]) -> Res<Expr> {
    let text = std::str::from_utf8(bytes)
        .map_err(|_| decline(OpClass::Host, "a `js!{}` block section is not UTF-8"))?;
    let block = Block::decode(text).map_err(|why| decline(OpClass::Host, why.to_string()))?;
    if args.len() != block.slots {
        return Err(decline(
            OpClass::Host,
            format!(
                "a `js!{{}}` block takes {} capture(s) and was called with {}",
                block.slots,
                args.len()
            ),
        ));
    }
    let value = match block.slots {
        0 => jsast::raw_expr(block.text),
        slots => {
            let mut seen_cse = BTreeSet::new();
            let captures: Res<Vec<Expr>> = args
                .iter()
                .map(|arg| {
                    let expr = cx.expr_of(*arg)?;
                    host_argument_with_cse(cx, op, *arg, expr, &mut seen_cse)
                })
                .collect();
            let params = (0..slots).map(block::slot_name).collect();
            jsast::call(jsast::arrow(params, jsast::raw_expr(block.text)), captures?)
        }
    };
    // The block's value is host JavaScript: a `str` result is host text.
    match op.result {
        Some(result) => boundary_value(cx, cx.ty_of(result)?, value),
        None => Ok(value),
    }
}

// ---------------------------------------------------------------------------------------------
// `#[js_extern]`
// ---------------------------------------------------------------------------------------------

/// The expression that reads `steps` off `root`, one member at a time.
fn walk(root: Expr, steps: &[&str]) -> Expr {
    steps.iter().fold(root, |object, step| {
        jsast::member(object, (*step).to_owned())
    })
}

/// If `ty` (after peeling transparent wrappers) is a Rust slice reference (`&[T]` or `&mut [T]`),
/// returns its element type `T`.
fn variadic_slice_elem(table: &TypeTable, ty: TypeId) -> Option<TypeId> {
    let peeled = table.peeled(ty);
    let TypeKind::Reference { pointee, .. } = table.get(peeled)?.kind else {
        return None;
    };
    let TypeKind::Slice(elem) = table.get(table.peeled(pointee))?.kind else {
        return None;
    };
    Some(elem)
}

/// Whether `ty` (after peeling transparent wrappers) is a zero-length Rust array `[T; 0]` or a
/// reference to one (`&[T; 0]` / `&mut [T; 0]`), whose JS value is erased to `undefined` and must
/// therefore be materialized as `[]` before spreading.
fn is_zero_len_array_arg(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    let Some(desc) = table.get(peeled) else {
        return false;
    };
    match desc.kind {
        TypeKind::Array { length: 0, .. } => true,
        TypeKind::Reference { pointee, .. } => matches!(
            table.get(table.peeled(pointee)).map(|d| &d.kind),
            Some(TypeKind::Array { length: 0, .. })
        ),
        _ => false,
    }
}

/// Validates a variadic trailing argument and, when it is a Rust slice reference `&[T]` /
/// `&mut [T]`, returns its element type `T` after checking its carrier and pointer form.
fn classify_variadic_slice(cx: &JsCx<'_>, last_val: ValueId) -> Res<Option<TypeId>> {
    let last_ty = cx.ty_of(last_val)?;
    let Some(elem_ty) = variadic_slice_elem(cx.table, last_ty) else {
        return Ok(None);
    };
    let carrier = cx
        .func
        .values
        .get(last_val)
        .map_or(Carrier::Baseline, |v| v.carrier);
    if carrier != Carrier::Baseline {
        return Err(decline(
            OpClass::Host,
            "a `#[js_extern]` `variadic` slice argument has an unsupported carrier",
        ));
    }
    let peeled = cx.table.peeled(last_ty);
    if cx
        .table
        .pointer_form(peeled)
        .is_some_and(|form| form != PointerForm::FatSlice)
    {
        return Err(decline(
            OpClass::Host,
            "a `#[js_extern]` `variadic` slice argument has an unsupported pointer form",
        ));
    }
    Ok(Some(elem_ty))
}

fn variadic_slice_array(cx: &JsCx<'_>, slice: Expr, elem_ty: TypeId) -> Res<Expr> {
    let mut non_empty = jsast::method_call(
        ptr::slot_buf(slice.clone()),
        "slice",
        vec![
            ptr::slot_off(slice.clone()),
            jsast::binary(
                BinOp::Add,
                ptr::slot_off(slice.clone()),
                ptr::slot_len(slice.clone()),
            ),
        ],
    );
    if option_param_info(cx, elem_ty).is_some()
        || crate::lower::bstr::reaches_str(cx.table, elem_ty)
    {
        let elem_param = "$s";
        let elem_id = jsast::id(elem_param);
        let converted = host_argument_for_ty(
            cx,
            elem_ty,
            elem_id.clone(),
            false,
            mires_jir_ssa::repr::Carrier::Baseline,
            0,
        )?;
        if converted != elem_id {
            non_empty = jsast::method_call(
                non_empty,
                "map",
                vec![jsast::arrow(vec![elem_param.to_owned()], converted)],
            );
        }
    }
    // Empty dev-mode slices (`&[]`) can carry a non-Array `$b` (e.g. `null`, `undefined`,
    // a dangling address number, or a plain `{}` object) while `$l === 0`; short-circuit to
    // `[]` before touching `$b.slice`.
    Ok(jsast::cond(
        jsast::binary(BinOp::StrictEq, ptr::slot_len(slice), jsast::num(0)),
        jsast::array(Vec::new()),
        non_empty,
    ))
}

/// `js_bindings!` calls receive host values directly without running export marshaling
/// (except `&str`, which `boundary_value` converts into the internal string carrier).
/// Walk stored fields iteratively, stopping at host handle types (`JsValue`, `JsString`,
/// `JsFn`, `HostBox`, `#[js_interface]`, etc.) so type arguments on handles are not misread
/// as stored Rust layouts.
fn owned_import_layout(table: &TypeTable, ty: TypeId) -> Option<&'static str> {
    use std::collections::BTreeSet;

    use mires_object::jir::types::{AdtKind, BoundaryKind, RepresentationCandidate};

    let mut seen = BTreeSet::new();
    let mut stack = vec![ty];
    while let Some(cur) = stack.pop() {
        if !seen.insert(cur) {
            continue;
        }
        let Some(desc) = table.get(cur) else {
            continue;
        };
        match desc.boundary_kind() {
            BoundaryKind::HostAny
            | BoundaryKind::Opaque
            | BoundaryKind::HostBox
            | BoundaryKind::Promise
            | BoundaryKind::TypedPromise
            | BoundaryKind::JsString
            | BoundaryKind::JsObject
            | BoundaryKind::JsArray
            | BoundaryKind::JsUint8Array
            | BoundaryKind::JsFn
            | BoundaryKind::DisposableCallback
            | BoundaryKind::JsCallback => continue,
            BoundaryKind::HostHashMap => return Some("mires::collections::HashMap"),
            BoundaryKind::HostHashSet => return Some("mires::collections::HashSet"),
            BoundaryKind::String => return Some("String"),
            BoundaryKind::Vec => return Some("Vec<T>"),
            BoundaryKind::Box => return Some("Box<T>"),
            BoundaryKind::StdHashMap => return Some("std::collections::HashMap"),
            BoundaryKind::StdHashSet => return Some("std::collections::HashSet"),
            BoundaryKind::BTreeMap => return Some("BTreeMap"),
            BoundaryKind::BTreeSet => return Some("BTreeSet"),
            BoundaryKind::None
            | BoundaryKind::Option
            | BoundaryKind::Result
            | BoundaryKind::JsMapEntries
            | BoundaryKind::JsBTreeMapEntries
            | BoundaryKind::JsSetEntries
            | BoundaryKind::JsBTreeSetEntries => {}
        }
        match desc.candidate() {
            RepresentationCandidate::Rc => return Some("Rc<T>"),
            RepresentationCandidate::Arc => return Some("Arc<T>"),
            RepresentationCandidate::RefCell => return Some("RefCell<T>"),
            RepresentationCandidate::Mutex => return Some("Mutex<T>"),
            RepresentationCandidate::RwLock => return Some("RwLock<T>"),
            _ => {}
        }
        match &desc.kind {
            TypeKind::Reference { mutable: true, .. } => return Some("&mut T"),
            TypeKind::Reference {
                mutable: false,
                pointee,
            } => {
                let is_str = matches!(
                    table.get(table.peeled(*pointee)).map(|d| &d.kind),
                    Some(TypeKind::Str)
                );
                if !is_str {
                    return Some("&T");
                }
            }
            TypeKind::RawPointer { .. } => return Some("raw-pointer layout"),
            TypeKind::Tuple(elems) => stack.extend(elems.iter().copied()),
            TypeKind::Array { element, .. } => stack.push(*element),
            TypeKind::Adt { kind, .. } => match kind {
                AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                    stack.extend(fields.iter().map(|f| f.ty));
                }
                AdtKind::Enum { variants, .. } => {
                    for variant in variants {
                        stack.extend(variant.fields.iter().map(|f| f.ty));
                    }
                }
                AdtKind::Opaque => {}
            },
            _ => {}
        }
    }
    None
}

/// Lowers a call to a `#[js_extern]` declaration.
fn js_extern(cx: &mut JsCx<'_>, op: &Op, bytes: &[u8], args: &[ValueId]) -> Res<Expr> {
    js_extern_inner(cx, op, bytes, args, false)?
        .into_expr()
        .ok_or_else(|| decline(OpClass::Host, "host argument capture is not an expression"))
}

fn js_extern_lowered(
    cx: &mut JsCx<'_>,
    op: &Op,
    bytes: &[u8],
    args: &[ValueId],
) -> Res<super::call::Lowered> {
    js_extern_inner(cx, op, bytes, args, true)
}

fn js_extern_inner(
    cx: &mut JsCx<'_>,
    op: &Op,
    bytes: &[u8],
    args: &[ValueId],
    allow_try_stmt: bool,
) -> Res<super::call::Lowered> {
    let text = std::str::from_utf8(bytes)
        .map_err(|_| decline(OpClass::Host, "a `#[js_extern]` descriptor is not UTF-8"))?;
    let descriptor =
        Descriptor::decode(text).map_err(|why| decline(OpClass::Host, why.to_string()))?;

    if let Some(result) = op.result {
        if let Some(layout) = owned_import_layout(cx.table, cx.ty_of(result)?) {
            return Ok(super::call::Lowered::value(cx.zombie(format!(
                "`js_bindings!` import `{}` cannot return a Rust-owned `{layout}` directly or \
                 inside another value; use `JsString` or return `JsValue` and decode with \
                 `FromJs` or `marshal_from_js`",
                descriptor.name,
            ))));
        }
    }

    let required = descriptor.required_arguments();
    if args.len() < required {
        return Err(decline(
            OpClass::Host,
            format!(
                "a `#[js_extern]` declaration acts on {required} argument(s) and was called with {}",
                args.len()
            ),
        ));
    }
    let variadic = descriptor.is_variadic();
    if variadic && args.len() <= required {
        return Err(decline(
            OpClass::Host,
            "a `#[js_extern]` `variadic` declaration requires at least one trailing argument \
             to spread",
        ));
    }

    let variadic_slice = if variadic {
        let last_val = *args.last().expect("checked args.len() > required");
        classify_variadic_slice(cx, last_val)?
    } else {
        None
    };

    let last_idx = args.len().saturating_sub(1);
    let mut seen_cse = BTreeSet::new();
    let lowered: Vec<Expr> = args
        .iter()
        .enumerate()
        .map(|(index, arg)| {
            let expr = cx.expr_of(*arg)?;
            // A variadic Rust slice `&[T]` is sliced into a fresh JS array below; element-level
            // `bstr` / `fat_str` conversion runs directly on that sliced array instead of wrapping
            // the `{ $b, $o, $l }` fat pointer in a throwaway Proxy membrane.
            if variadic_slice.is_some() && index == last_idx {
                Ok(expr)
            } else {
                host_argument_with_cse(cx, op, *arg, expr, &mut seen_cse)
            }
        })
        .collect::<Res<Vec<Expr>>>()?;
    let (mut setup, mut arguments) = mires_jsast::evaluation::OperandEvaluation::Materialize
        .capture(lowered, |value| cx.temp(value));

    let raw_passed = arguments.split_off(required);
    let mut passed: Vec<jsast::ArgOrElem> = raw_passed
        .into_iter()
        .map(jsast::ArgOrElem::Value)
        .collect();

    if variadic {
        let last_val = *args.last().expect("checked args.len() > required");
        let last_ty = cx.ty_of(last_val)?;
        let last_expr = passed
            .pop()
            .expect("checked args.len() > required")
            .into_expr();
        let spread_target = if let Some(elem_ty) = variadic_slice {
            let slice = cx.bind_temp_if_needed(last_expr, &mut setup);
            variadic_slice_array(cx, slice, elem_ty)?
        } else if is_zero_len_array_arg(cx.table, last_ty) {
            jsast::array(Vec::new())
        } else {
            last_expr
        };
        passed.push(jsast::spread(spread_target));
    }

    js_extern_value(
        cx,
        op,
        &descriptor,
        JsExternArgs {
            raw_args: args,
            acted_on: &arguments,
            passed,
        },
        &mut setup,
        allow_try_stmt,
    )
}

fn unwrap_copy_move_chain(cx: &JsCx<'_>, mut v: ValueId) -> Vec<ValueId> {
    let mut chain = Vec::with_capacity(4);
    chain.push(v);
    for _ in 0..8 {
        let Some(def_op) = cx.def_of(v) else {
            break;
        };
        match def_op.kind {
            OpKind::Copy(src) | OpKind::Move(src) if !chain.contains(&src) => {
                chain.push(src);
                v = src;
            }
            _ => break,
        }
    }
    chain
}

fn is_non_null_object_producer(cx: &JsCx<'_>, v: ValueId) -> bool {
    let Some(def_op) = cx.def_of(v) else {
        return false;
    };
    match family(cx, def_op) {
        Some(Family::Host(HostIntrinsic::ObjLit | HostIntrinsic::ArrLit)) => true,
        Some(Family::Extern(bytes)) => std::str::from_utf8(bytes)
            .ok()
            .and_then(|text| Descriptor::decode(text).ok())
            .is_some_and(|desc| {
                matches!(desc.op, JsOp::New { .. })
                    && !desc.acts_on_argument()
                    && matches!(desc.segments().as_slice(), ["Object"] | ["Array"])
            }),
        _ => false,
    }
}

fn cond_proves_host_object(
    cx: &JsCx<'_>,
    mut cond: ValueId,
    mut expected: bool,
    target_equiv: &[ValueId],
) -> bool {
    for _ in 0..6 {
        let Some(def_op) = cx.def_of(cond) else {
            return false;
        };
        match &def_op.kind {
            OpKind::Copy(src) | OpKind::Move(src) => cond = *src,
            OpKind::Unary {
                op: mires_object::jir::semantic::UnaryOp::Not,
                v,
                ..
            } => {
                expected = !expected;
                cond = *v;
            }
            OpKind::Call { args, .. }
                if expected
                    && args.len() == 1
                    && matches!(
                        family(cx, def_op),
                        Some(Family::Host(HostIntrinsic::IsObject))
                    ) =>
            {
                let arg_chain = unwrap_copy_move_chain(cx, args[0]);
                return arg_chain.iter().any(|u| target_equiv.contains(u));
            }
            _ => return false,
        }
    }
    false
}

/// Whether `target` is proven to satisfy `typeof target === "object" && target !== null` at `op`
/// (either constructed as a non-null JS object/array literal or dominated by a `HostIntrinsic::IsObject`
/// guard branch or assertion).
fn is_dominated_host_object(cx: &JsCx<'_>, op: &Op, target: ValueId) -> bool {
    let equiv = unwrap_copy_move_chain(cx, target);
    if equiv.iter().any(|&v| is_non_null_object_producer(cx, v)) {
        return true;
    }
    let has_is_object = cx.func.blocks.iter().any(|block| {
        block.all_ops().any(|cand| {
            matches!(
                family(cx, cand),
                Some(Family::Host(HostIntrinsic::IsObject))
            )
        })
    });
    if !has_is_object {
        return false;
    }
    let Some(op_bb) = op_block_of(cx, op) else {
        return false;
    };
    let cfg = crate::opt::cfg::Cfg::of(cx.func);
    let mut cur = op_bb;
    loop {
        let block = &cx.func.blocks[cur];
        for cand in &block.plain_ops {
            if cur == op_bb && std::ptr::eq(cand, op) {
                break;
            }
            if let OpKind::Assert { cond, expected, .. } = &cand.kind {
                if cond_proves_host_object(cx, *cond, *expected, &equiv) {
                    return true;
                }
            }
        }
        let Some(idom) = cfg.doms.idom[cur] else {
            break;
        };
        let mut preds = cfg.reachable_preds(cur);
        let is_sole_pred = matches!((preds.next(), preds.next()), (Some(p), None) if p == idom);
        if is_sole_pred {
            if let mires_jir_ssa::repr::RTerm::Switch {
                scrut,
                scrut_ty,
                cases,
                default,
            } = &cx.func.blocks[idom].term
            {
                let is_bool = matches!(
                    cx.table.get(cx.table.peeled(*scrut_ty)).map(|d| &d.kind),
                    Some(TypeKind::Bool)
                );
                if is_bool {
                    let default_matches = default.block == cur;
                    let mut matched: Option<u128> = None;
                    let mut multi = false;
                    for case in cases {
                        if case.target.block != cur {
                            continue;
                        }
                        let val = case.value & 1;
                        match matched {
                            None => matched = Some(val),
                            Some(prev) if prev == val => {}
                            Some(_) => {
                                multi = true;
                                break;
                            }
                        }
                    }
                    let forced = if !default_matches {
                        (!multi).then_some(matched).flatten().map(|v| v != 0)
                    } else if matched.is_none() {
                        let has_zero = cases.iter().any(|c| (c.value & 1) == 0);
                        let has_one = cases.iter().any(|c| (c.value & 1) == 1);
                        match (has_zero, has_one) {
                            (true, false) => Some(true),
                            (false, true) => Some(false),
                            _ => None,
                        }
                    } else {
                        None
                    };
                    if let Some(expected) = forced {
                        if cond_proves_host_object(cx, *scrut, expected, &equiv) {
                            return true;
                        }
                    }
                }
            }
        }
        cur = idom;
    }
    false
}

fn is_known_host_string_producer(cx: &JsCx<'_>, v: ValueId) -> bool {
    if cx
        .ty_of(v)
        .ok()
        .is_some_and(|ty| value::is_const_str_ptr(cx.table, ty) || is_js_string_ty(cx.table, ty))
    {
        return true;
    }
    let Some(def_op) = cx.def_of(v) else {
        return false;
    };
    match (&def_op.kind, family(cx, def_op)) {
        (OpKind::Call { args, .. }, Some(Family::Host(HostIntrinsic::Erase)))
            if args.len() == 1 =>
        {
            cx.ty_of(args[0]).ok().is_some_and(|ty| {
                value::is_const_str_ptr(cx.table, ty)
                    || is_rust_owned_string_ty(cx.table, ty)
                    || is_js_string_ty(cx.table, ty)
            })
        }
        (OpKind::Call { args, .. }, Some(Family::Extern(bytes))) => std::str::from_utf8(bytes)
            .ok()
            .and_then(|text| Descriptor::decode(text).ok())
            .is_some_and(|desc| {
                extern_result_str_guarantee(cx, &desc, args) != StrGuarantee::None
                    || (matches!(desc.op, JsOp::Call { .. })
                        && !desc.acts_on_argument()
                        && matches!(
                            desc.segments().as_slice(),
                            ["String"] | ["String", "fromCharCode"] | ["String", "fromCodePoint"]
                        ))
            }),
        _ => false,
    }
}

fn cond_proves_host_string_state(
    cx: &JsCx<'_>,
    mut cond: ValueId,
    mut expected: bool,
    target_equiv: &[ValueId],
) -> Option<bool> {
    for _ in 0..6 {
        let def_op = cx.def_of(cond)?;
        match &def_op.kind {
            OpKind::Copy(src) | OpKind::Move(src) => cond = *src,
            OpKind::Unary {
                op: mires_object::jir::semantic::UnaryOp::Not,
                v,
                ..
            } => {
                expected = !expected;
                cond = *v;
            }
            OpKind::Call { args, .. } if args.len() == 1 => match family(cx, def_op) {
                Some(Family::Host(HostIntrinsic::IsString)) => {
                    let arg_chain = unwrap_copy_move_chain(cx, args[0]);
                    if arg_chain.iter().any(|u| target_equiv.contains(u)) {
                        return Some(expected);
                    }
                    return None;
                }
                Some(Family::Host(
                    HostIntrinsic::IsObject
                    | HostIntrinsic::IsNull
                    | HostIntrinsic::IsUndefined
                    | HostIntrinsic::IsBoolean
                    | HostIntrinsic::IsNumber
                    | HostIntrinsic::IsBigInt
                    | HostIntrinsic::IsFunction,
                )) if expected => {
                    let arg_chain = unwrap_copy_move_chain(cx, args[0]);
                    if arg_chain.iter().any(|u| target_equiv.contains(u)) {
                        return Some(false);
                    }
                    return None;
                }
                _ => return None,
            },
            _ => return None,
        }
    }
    None
}

/// Returns `Some(true)` when `target` is statically proven to satisfy `typeof target === "string"`
/// at `op`, `Some(false)` when proven `typeof target !== "string"` (dominated by a negated
/// `IsString` guard or a positive disjoint type guard such as `IsObject`), or `None` if unknown.
fn dominated_host_string_state(cx: &JsCx<'_>, op: &Op, target: ValueId) -> Option<bool> {
    let equiv = unwrap_copy_move_chain(cx, target);
    if equiv.iter().any(|&v| is_known_host_string_producer(cx, v)) {
        return Some(true);
    }
    if equiv.iter().any(|&v| is_non_null_object_producer(cx, v)) {
        return Some(false);
    }
    let has_type_guard = cx.func.blocks.iter().any(|block| {
        block.all_ops().any(|cand| {
            matches!(
                family(cx, cand),
                Some(Family::Host(
                    HostIntrinsic::IsString
                        | HostIntrinsic::IsObject
                        | HostIntrinsic::IsNull
                        | HostIntrinsic::IsUndefined
                        | HostIntrinsic::IsBoolean
                        | HostIntrinsic::IsNumber
                        | HostIntrinsic::IsBigInt
                        | HostIntrinsic::IsFunction
                ))
            )
        })
    });
    if !has_type_guard {
        return None;
    }
    let op_bb = op_block_of(cx, op)?;
    let cfg = crate::opt::cfg::Cfg::of(cx.func);
    let mut cur = op_bb;
    loop {
        let block = &cx.func.blocks[cur];
        for cand in &block.plain_ops {
            if cur == op_bb && std::ptr::eq(cand, op) {
                break;
            }
            if let OpKind::Assert { cond, expected, .. } = &cand.kind {
                if let Some(state) = cond_proves_host_string_state(cx, *cond, *expected, &equiv) {
                    return Some(state);
                }
            }
        }
        let Some(idom) = cfg.doms.idom[cur] else {
            break;
        };
        let mut preds = cfg.reachable_preds(cur);
        let is_sole_pred = matches!((preds.next(), preds.next()), (Some(p), None) if p == idom);
        if is_sole_pred {
            if let mires_jir_ssa::repr::RTerm::Switch {
                scrut,
                scrut_ty,
                cases,
                default,
            } = &cx.func.blocks[idom].term
            {
                let is_bool = matches!(
                    cx.table.get(cx.table.peeled(*scrut_ty)).map(|d| &d.kind),
                    Some(TypeKind::Bool)
                );
                if is_bool {
                    let default_matches = default.block == cur;
                    let mut matched: Option<u128> = None;
                    let mut multi = false;
                    for case in cases {
                        if case.target.block != cur {
                            continue;
                        }
                        let val = case.value & 1;
                        match matched {
                            None => matched = Some(val),
                            Some(prev) if prev == val => {}
                            Some(_) => {
                                multi = true;
                                break;
                            }
                        }
                    }
                    let forced = if !default_matches {
                        (!multi).then_some(matched).flatten().map(|v| v != 0)
                    } else if matched.is_none() {
                        let has_zero = cases.iter().any(|c| (c.value & 1) == 0);
                        let has_one = cases.iter().any(|c| (c.value & 1) == 1);
                        match (has_zero, has_one) {
                            (true, false) => Some(true),
                            (false, true) => Some(false),
                            _ => None,
                        }
                    } else {
                        None
                    };
                    if let Some(expected) = forced {
                        if let Some(state) =
                            cond_proves_host_string_state(cx, *scrut, expected, &equiv)
                        {
                            return Some(state);
                        }
                    }
                }
            }
        }
        cur = idom;
    }
    None
}

fn is_safe_ascii_ident(name: &str) -> bool {
    let bytes = name.as_bytes();
    if bytes.is_empty() || name == "__proto__" {
        return false;
    }
    let first = bytes[0];
    if !(first.is_ascii_alphabetic() || first == b'_' || first == b'$') {
        return false;
    }
    bytes[1..]
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || b == b'_' || b == b'$')
}

struct JsExternArgs<'a> {
    raw_args: &'a [ValueId],
    acted_on: &'a [Expr],
    passed: Vec<jsast::ArgOrElem>,
}

fn js_extern_value(
    cx: &mut JsCx<'_>,
    op: &Op,
    descriptor: &Descriptor,
    extern_args: JsExternArgs<'_>,
    setup: &mut Vec<jsast::Stmt>,
    allow_try_stmt: bool,
) -> Res<super::call::Lowered> {
    let JsExternArgs {
        raw_args,
        acted_on,
        passed,
    } = extern_args;
    let first_passed_arg = raw_args
        .get(usize::from(descriptor.acts_on_argument()))
        .copied();
    let mut operands = acted_on.iter();
    let root = match descriptor.acts_on_argument() {
        true => operands.next().cloned().unwrap_or_else(jsast::undefined),
        false => js_binding(descriptor),
    };
    let segments = descriptor.segments();
    let steps = match descriptor.acts_on_argument() {
        true => &segments[..],
        false => segments.get(1..).unwrap_or_default(),
    };

    let value = match &descriptor.op {
        JsOp::Call { .. }
            if cx.opts.is_optimized()
                && !descriptor.acts_on_argument()
                && matches!(&root, Expr::Ident(name) if name == "Object")
                && steps == ["assign"]
                && passed.len() == 2
                && raw_args.len() == 2
                && passed
                    .iter()
                    .all(|arg| matches!(arg, jsast::ArgOrElem::Value(_)))
                && dead_temp_assign_target_for_obj_lit(
                    cx,
                    canonical_transparent_obj_root(cx, raw_args[1]),
                )
                .is_some_and(|forwarded_target| {
                    canonical_transparent_obj_root(cx, forwarded_target)
                        == canonical_transparent_obj_root(cx, raw_args[0])
                }) =>
        {
            let mut it = passed.into_iter().map(jsast::ArgOrElem::into_expr);
            let target_expr = it.next().expect("checked len == 2");
            let src_expr = it.next().expect("checked len == 2");
            if !jsast::is_droppable(&src_expr) {
                setup.push(jsast::expr_stmt(src_expr));
            }
            target_expr
        }
        JsOp::Call { .. }
            if cx.opts.is_optimized()
                && !descriptor.acts_on_argument()
                && matches!(&root, Expr::Ident(name) if name == "Reflect")
                && steps == ["get"]
                && passed.len() == 2
                && passed
                    .iter()
                    .all(|arg| matches!(arg, jsast::ArgOrElem::Value(_))) =>
        {
            let mut it = passed.into_iter().map(jsast::ArgOrElem::into_expr);
            let target_raw = it.next().expect("checked len == 2");
            let key_raw = it.next().expect("checked len == 2");
            if first_passed_arg.is_some_and(|v| is_dominated_host_object(cx, op, v)) {
                match key_raw {
                    Expr::Str(ref s) if is_safe_ascii_ident(s) => {
                        jsast::member(target_raw, s.clone())
                    }
                    other => jsast::index(target_raw, other),
                }
            } else {
                let target = cx.bind_temp_if_needed(target_raw, setup);
                let is_obj = jsast::binary(
                    jsast::BinOp::And,
                    jsast::binary(
                        jsast::BinOp::StrictEq,
                        jsast::type_of(target.clone()),
                        jsast::string("object"),
                    ),
                    jsast::binary(jsast::BinOp::StrictNe, target.clone(), jsast::null()),
                );
                match key_raw {
                    Expr::Str(ref s) if is_safe_ascii_ident(s) => {
                        let fast = jsast::member(target.clone(), s.clone());
                        let fallback =
                            jsast::method_call(jsast::id("Reflect"), "get", vec![target, key_raw]);
                        jsast::cond(is_obj, fast, fallback)
                    }
                    Expr::Str(_) | Expr::Num(_) | Expr::Bool(_) | Expr::Ident(_) => {
                        let fast = jsast::index(target.clone(), key_raw.clone());
                        let fallback =
                            jsast::method_call(jsast::id("Reflect"), "get", vec![target, key_raw]);
                        jsast::cond(is_obj, fast, fallback)
                    }
                    other => {
                        let key = cx.bind_temp_if_needed(other, setup);
                        let fast = jsast::index(target.clone(), key.clone());
                        let fallback =
                            jsast::method_call(jsast::id("Reflect"), "get", vec![target, key]);
                        jsast::cond(is_obj, fast, fallback)
                    }
                }
            }
        }
        JsOp::Call { .. } | JsOp::Method { .. } => match steps.split_last() {
            Some((last, before)) => {
                jsast::method_call_with_args(walk(root, before), (*last).to_owned(), passed)
            }
            None => jsast::call_with_args(root, passed),
        },
        JsOp::New { .. }
            if cx.opts.is_optimized()
                && !descriptor.acts_on_argument()
                && steps.is_empty()
                && passed.is_empty()
                && matches!(&root, Expr::Ident(name) if name == "Object") =>
        {
            Expr::Object(Vec::new())
        }
        JsOp::New { .. }
            if cx.opts.is_optimized()
                && !descriptor.acts_on_argument()
                && steps.is_empty()
                && passed.is_empty()
                && matches!(&root, Expr::Ident(name) if name == "Array") =>
        {
            Expr::Array(Vec::new())
        }
        JsOp::New { .. } => jsast::new_with_args(walk(root, steps), passed),
        JsOp::Get { .. } => walk(root, steps),
        JsOp::Set { .. } => match steps.split_last() {
            Some((last, before)) => {
                let target = match jsast::PropName::from_str_checked(last) {
                    Some(prop) => jsast::AssignTarget::member_prop(walk(root, before), prop),
                    None => jsast::AssignTarget::Index(
                        Box::new(walk(root, before)),
                        Box::new(jsast::string(*last)),
                    ),
                };
                jsast::assign(
                    target,
                    operands.next().cloned().unwrap_or_else(jsast::undefined),
                )
            }
            None => {
                return Err(decline(
                    OpClass::Host,
                    "a `#[js_extern]` `set` declaration writes no property",
                ));
            }
        },
        JsOp::Index { .. } => jsast::index(
            walk(root, steps),
            operands.next().cloned().unwrap_or_else(jsast::undefined),
        ),
        JsOp::IndexSet { .. } => {
            let key = operands.next().cloned().unwrap_or_else(jsast::undefined);
            let written = operands.next().cloned().unwrap_or_else(jsast::undefined);
            jsast::assign(jsast::AssignTarget::index(walk(root, steps), key), written)
        }
        JsOp::Has { .. } => jsast::method_call(
            jsast::id("Reflect"),
            "has",
            vec![
                walk(root, steps),
                operands.next().cloned().unwrap_or_else(jsast::undefined),
            ],
        ),
        JsOp::ComputedMethod { .. } => jsast::call_with_args(
            jsast::index(
                walk(root, steps),
                operands.next().cloned().unwrap_or_else(jsast::undefined),
            ),
            passed,
        ),
    };

    let result_ty = match op.result {
        Some(result) => cx.ty_of(result)?,
        // A declaration whose result is unused still performs its operation.
        None => return Ok(super::call::Lowered::Value(std::mem::take(setup), value)),
    };

    let guarantee = extern_result_str_guarantee(cx, descriptor, raw_args);
    match descriptor.return_kind() {
        ReturnKind::Fallible => {
            // The destination a `#[js(fallible)]` declaration promises is
            // `Result<T, mires::JsValue>`, and nothing else. A lookalike error type would
            // silently receive a JavaScript exception it has no representation for. The type table
            // marks `mires` host handle types with `PinnedBoundary::Host`.
            let Some(ok_ty) = result_value_ty(cx, result_ty) else {
                return Ok(super::call::Lowered::Value(
                    std::mem::take(setup),
                    cx.zombie(
                        "`#[js(fallible)]` returns a `Result<T, mires::JsValue>`, and this \
                         declaration does not"
                            .to_owned(),
                    ),
                ));
            };
            if !fallible_error_is_host_value(cx, result_ty) {
                return Ok(super::call::Lowered::Value(
                    std::mem::take(setup),
                    cx.zombie(
                        "`#[js(fallible)]` returns a `Result<T, mires::JsValue>`, and this \
                         declaration returns another error type"
                            .to_owned(),
                    ),
                ));
            }
            let value = boundary_value_with_guarantee(cx, ok_ty, value, guarantee)?;
            if allow_try_stmt && cx.opts.is_optimized() {
                if let Some(inlined) = emit_inline_host_try(cx, op, setup, value.clone(), None)? {
                    return Ok(inlined);
                }
            }
            Ok(super::call::Lowered::Value(
                std::mem::take(setup),
                jsast::rt_call(
                    ShimHelper::HostTry.js_name(),
                    vec![jsast::arrow(Vec::new(), value)],
                ),
            ))
        }
        ReturnKind::Nullable => Ok(super::call::Lowered::Value(
            std::mem::take(setup),
            nullable_with_guarantee(cx, result_ty, value, guarantee)?,
        )),
        ReturnKind::Plain => {
            // Rewritten by `opt/inline` from `try_host(|| extern_call(...))`: a `ReturnKind::Plain`
            // `#[js_extern]` whose result type is `Result<Ok, JsValue>`. Void setters
            // (`Set` / `IndexSet`) evaluate for side effects and yield `Ok(void 0)`; value-returning
            // externs convert their result into `Ok(val)`.
            if let Some(ok_ty) = result_value_ty(cx, result_ty)
                .filter(|_| fallible_error_is_host_value(cx, result_ty))
            {
                return lower_inlined_try_host_extern_plain(
                    cx,
                    op,
                    setup,
                    value,
                    TryExternPlainSpec {
                        ok_ty,
                        is_void_setter: matches!(
                            descriptor.op,
                            JsOp::Set { .. } | JsOp::IndexSet { .. }
                        ),
                        guarantee,
                        allow_try_stmt,
                    },
                );
            }
            Ok(super::call::Lowered::Value(
                std::mem::take(setup),
                boundary_value_with_guarantee(cx, result_ty, value, guarantee)?,
            ))
        }
    }
}

struct TryExternPlainSpec {
    ok_ty: TypeId,
    is_void_setter: bool,
    guarantee: StrGuarantee,
    allow_try_stmt: bool,
}

fn lower_inlined_try_host_extern_plain(
    cx: &mut JsCx<'_>,
    op: &Op,
    setup: &mut Vec<jsast::Stmt>,
    value: Expr,
    spec: TryExternPlainSpec,
) -> Res<super::call::Lowered> {
    let (ok_mode, body_expr) = if spec.is_void_setter {
        (HostTryOkMode::Void, value)
    } else {
        (
            HostTryOkMode::Value,
            boundary_value_with_guarantee(cx, spec.ok_ty, value, spec.guarantee)?,
        )
    };
    if spec.allow_try_stmt && cx.opts.is_optimized() {
        if let Some(inlined) =
            emit_inline_host_try_with_mode(cx, op, setup, body_expr.clone(), None, ok_mode)?
        {
            return Ok(inlined);
        }
    }
    let thunk_body = match ok_mode {
        HostTryOkMode::Void => jsast::seq(vec![body_expr, jsast::undefined()]),
        HostTryOkMode::Value => body_expr,
    };
    Ok(super::call::Lowered::Value(
        std::mem::take(setup),
        jsast::rt_call(
            ShimHelper::HostTry.js_name(),
            vec![jsast::arrow(Vec::new(), thunk_body)],
        ),
    ))
}

/// What a `#[js_extern]` path is rooted at when it is not rooted at an argument: the module's
/// imported binding, or a global of the same name.
///
/// The `ItemKind::Import` item the binding needs is already interned in the program, so lowering
/// simply references it by its canonical extern import name.
fn js_binding(descriptor: &Descriptor) -> Expr {
    let head = descriptor
        .segments()
        .first()
        .copied()
        .unwrap_or_default()
        .to_owned();
    match (descriptor.root(), descriptor.module()) {
        (Root::Module, Some(module)) => {
            jsast::id(mires_jsast::host::extern_import_name(module, &head))
        }
        _ => jsast::id(head),
    }
}

/// `#[js(nullable)]`: `null` and `undefined` become `None`, anything else `Some`.
fn nullable_with_guarantee(
    cx: &mut JsCx<'_>,
    ty: TypeId,
    value: Expr,
    guarantee: StrGuarantee,
) -> Res<Expr> {
    let peeled = cx.table.peeled(ty);
    let variants = cx.table.variants(peeled);
    let index = |name: &str| -> Option<u32> {
        variants
            .iter()
            .position(|variant| value::variant_name(cx.interns, variant) == name)
            .map(|index| index as u32)
    };
    let (Some(some), Some(none)) = (index("Some"), index("None")) else {
        return Err(decline(
            OpClass::Host,
            "a `#[js(nullable)]` declaration returns an `Option`, and this one does not",
        ));
    };
    let value_ty = match value::kind(cx.table, peeled) {
        Some(TypeKind::Adt { args, .. }) => args.first().copied(),
        _ => None,
    };
    let value_ty = value_ty.ok_or_else(|| {
        decline(
            OpClass::Host,
            "a `#[js(nullable)]` declaration returns an `Option`, whose value type is not in the \
             type table",
        )
    })?;
    // Always bind a temporary: both arms read the value, and a declared interface may be called
    // for its effects as well as its answer, so evaluating it twice would perform it twice.
    let held_name = cx.alloc_temp();
    let held = jsast::id(held_name.clone());
    let setup = Some(jsast::assign(jsast::AssignTarget::ident(held_name), value));
    let some = value::enum_value(
        cx.table,
        cx.interns,
        peeled,
        some,
        vec![(
            "_0".to_owned(),
            boundary_value_with_guarantee(cx, value_ty, held.clone(), guarantee)?,
        )],
    )
    .ok_or_else(|| decline(OpClass::Host, "an `Option` with no enum representation"))?;
    let none = value::enum_value(cx.table, cx.interns, peeled, none, Vec::new())
        .ok_or_else(|| decline(OpClass::Host, "an `Option` with no enum representation"))?;
    let chosen = jsast::cond(jsast::binary(BinOp::Eq, held, jsast::null()), none, some);
    Ok(super::ptr::sequenced(setup, chosen))
}

/// The success type of a `Result<T, E>`.
fn result_value_ty(cx: &JsCx<'_>, ty: TypeId) -> Option<TypeId> {
    let peeled = cx.table.peeled(ty);
    cx.table.get(peeled)?.result_ok_variant()?;
    match value::kind(cx.table, peeled) {
        Some(TypeKind::Adt { args, .. }) => args.first().copied(),
        _ => None,
    }
}

/// Whether the `Err` half of a `Result` destination is a `mires_js` host value.
///
/// The type table records the crate a nominal type belongs to as
/// [`PinnedBoundary::Host`](mires_object::jir::types::PinnedBoundary): a lookalike `JsValue` in
/// the user's crate carries no boundary, which is what this guard rejects.
fn fallible_error_is_host_value(cx: &JsCx<'_>, result_ty: TypeId) -> bool {
    let peeled = cx.table.peeled(result_ty);
    let Some(TypeKind::Adt { args, .. }) = value::kind(cx.table, peeled) else {
        return false;
    };
    let Some(error) = args.get(1) else {
        return false;
    };
    // Asked of the type itself, never of its peeled representation: `JsValue` is a transparent
    // handle, and the handle's own type belongs to no crate in particular.
    cx.table
        .get(*error)
        .is_some_and(|d| matches!(d.boundary(), mires_object::jir::types::PinnedBoundary::Host))
}

// ---------------------------------------------------------------------------------------------
// `mires.map.*`
// ---------------------------------------------------------------------------------------------

/// Expected arity of each `mires-js` collection marker.
const fn map_arity(intrinsic: MapIntrinsic) -> usize {
    match intrinsic {
        MapIntrinsic::New => 0,
        MapIntrinsic::Len | MapIntrinsic::Clear | MapIntrinsic::Keys | MapIntrinsic::Values => 1,
        MapIntrinsic::Has | MapIntrinsic::TryGet | MapIntrinsic::TryGetMut | MapIntrinsic::Del => 2,
        MapIntrinsic::Set => 3,
    }
}

/// Which argument of a marker is the key.
const fn map_key_argument(intrinsic: MapIntrinsic) -> Option<usize> {
    match intrinsic {
        MapIntrinsic::Has
        | MapIntrinsic::Set
        | MapIntrinsic::TryGet
        | MapIntrinsic::TryGetMut
        | MapIntrinsic::Del => Some(1),
        MapIntrinsic::New
        | MapIntrinsic::Len
        | MapIntrinsic::Clear
        | MapIntrinsic::Keys
        | MapIntrinsic::Values => None,
    }
}

/// Lowers a call to one of the `mires-js` collection markers.
fn map_marker(cx: &mut JsCx<'_>, op: &Op, intrinsic: MapIntrinsic, args: &[ValueId]) -> Res<Expr> {
    let arity = map_arity(intrinsic);
    let wrong_arity = || {
        decline(
            OpClass::Host,
            format!(
                "`{intrinsic}` expects {arity} arguments, got {}",
                args.len()
            ),
        )
    };
    if args.len() != arity {
        return Err(wrong_arity());
    }
    let key = map_key_argument(intrinsic);
    let mut lowered = Vec::with_capacity(args.len());
    for (index, arg) in args.iter().enumerate() {
        if Some(index) != key {
            lowered.push(cx.expr_of(*arg)?);
            continue;
        }
        let ty = cx.ty_of(*arg)?;
        map_key_class(cx, ty)?;
        if cx.is_fat_str() && value::is_const_str_ptr(cx.table, ty) {
            let value = cx.expr_of(*arg)?;
            lowered.push(cx.bytes_to_str(value));
        } else if value::is_slot(cx.table, ty) && cx.unboxed_map_key_cell(*arg).is_none() {
            if let Some(direct) = direct_unboxed_slot_key(cx, *arg)? {
                lowered.push(direct);
            } else {
                let value = cx.expr_of(*arg)?;
                lowered.push(unbox_slot_key(cx, value));
            }
        } else {
            lowered.push(cx.expr_of(*arg)?);
        }
    }
    Ok(match intrinsic {
        MapIntrinsic::New => jsast::new(jsast::id("Map"), Vec::new()),
        MapIntrinsic::Len => {
            let [map] = lowered.try_into().map_err(|_| wrong_arity())?;
            jsast::member(map, "size")
        }
        MapIntrinsic::Clear => {
            let [map] = lowered.try_into().map_err(|_| wrong_arity())?;
            jsast::call(jsast::member(map, "clear"), Vec::new())
        }
        MapIntrinsic::Has => {
            let [map, k] = lowered.try_into().map_err(|_| wrong_arity())?;
            jsast::call(jsast::member(map, "has"), vec![k])
        }
        MapIntrinsic::Set => {
            let [map, k, v] = lowered.try_into().map_err(|_| wrong_arity())?;
            jsast::call(jsast::member(map, "set"), vec![k, v])
        }
        MapIntrinsic::Del => {
            let [map, k] = lowered.try_into().map_err(|_| wrong_arity())?;
            jsast::call(jsast::member(map, "delete"), vec![k])
        }
        MapIntrinsic::Keys => {
            let [map] = lowered.try_into().map_err(|_| wrong_arity())?;
            let call = jsast::rt_call(ShimHelper::MapKeys.js_name(), vec![map]);
            if cx.is_fat_str() {
                if let Some(res_id) = op.result {
                    let res_ty = cx.ty_of(res_id)?;
                    if crate::lower::bstr::reaches_str(cx.table, res_ty) {
                        return crossing(cx, res_ty, call, crate::lower::bstr::Crossing::In);
                    }
                }
            }
            call
        }
        MapIntrinsic::Values => {
            let [map] = lowered.try_into().map_err(|_| wrong_arity())?;
            jsast::rt_call(ShimHelper::MapValues.js_name(), vec![map])
        }
        MapIntrinsic::TryGet | MapIntrinsic::TryGetMut => {
            let [map, k] = lowered.try_into().map_err(|_| wrong_arity())?;
            let res_id = op.result.ok_or_else(|| {
                decline(
                    OpClass::Host,
                    format!("`{intrinsic}` requires an `Option` result"),
                )
            })?;
            let res_ty = cx.ty_of(res_id)?;
            let peeled = cx.table.peeled(res_ty);
            let variants = cx.table.variants(peeled);
            if variants.len() != 2 {
                return Err(decline(
                    OpClass::Host,
                    format!("`{intrinsic}` result must be an `Option`-shaped enum"),
                ));
            }
            let f0 = mires_object::jir::types::FieldIdx(0);
            let (none_idx, some_idx, some_field) =
                if variants[0].fields.is_empty() && variants[1].fields.len() == 1 {
                    let field = match variants[1].fields[f0].key {
                        mires_object::jir::types::FieldKey::Name(id) => cx
                            .interned_str(id, OpClass::Host, "Option payload field name")?
                            .to_owned(),
                        _ => "_0".to_owned(),
                    };
                    (0u32, 1u32, field)
                } else if variants[1].fields.is_empty() && variants[0].fields.len() == 1 {
                    let field = match variants[0].fields[f0].key {
                        mires_object::jir::types::FieldKey::Name(id) => cx
                            .interned_str(id, OpClass::Host, "Option payload field name")?
                            .to_owned(),
                        _ => "_0".to_owned(),
                    };
                    (1u32, 0u32, field)
                } else {
                    return Err(decline(
                        OpClass::Host,
                        format!("`{intrinsic}` result must be an `Option`-shaped enum"),
                    ));
                };
            let tmp_name = cx.alloc_temp();
            let tmp = jsast::id(tmp_name.clone());
            let get_call = jsast::call(jsast::member(map, "get"), vec![k]);
            let none_val = value::enum_value(cx.table, cx.interns, res_ty, none_idx, Vec::new())
                .ok_or_else(|| {
                    decline(
                        OpClass::Host,
                        "missing `None` value for `mires.map.try_get`",
                    )
                })?;
            let some_val = value::enum_value(
                cx.table,
                cx.interns,
                res_ty,
                some_idx,
                vec![(some_field, tmp.clone())],
            )
            .ok_or_else(|| {
                decline(
                    OpClass::Host,
                    "missing `Some` value for `mires.map.try_get`",
                )
            })?;
            jsast::seq(vec![
                jsast::assign(jsast::AssignTarget::ident(tmp_name), get_call),
                jsast::cond(
                    jsast::binary(BinOp::StrictEq, tmp, Expr::Undefined),
                    none_val,
                    some_val,
                ),
            ])
        }
    })
}

/// Directly unboxes a read-only `mires.map.*` slot key when the slot traces to an immutable
/// `BorrowView` of a constant or a uniquely named entry-block scalar value, avoiding both the
/// `{ $b: [k], $o: 0 }` slot wrapper and any `slot.$b[slot.$o]` dereference.
fn direct_unboxed_slot_key(cx: &mut JsCx<'_>, arg: ValueId) -> Res<Option<Expr>> {
    let mut cur = arg;
    for _ in 0..8 {
        let Some(def) = cx.def_of(cur) else {
            return Ok(None);
        };
        match &def.kind {
            OpKind::Copy(src) | OpKind::Move(src) => cur = *src,
            OpKind::BorrowView {
                root: mires_jir_ssa::repr::Root::Value(inner),
                path,
                mutable: false,
            } if path.is_empty() => {
                let inner = *inner;
                let inner_ty = cx.table.peeled(cx.ty_of(inner)?);
                if cx.table.is_indirect(inner_ty) {
                    return Ok(None);
                }
                if !matches!(
                    value::kind(cx.table, inner_ty),
                    Some(TypeKind::Bool | TypeKind::Char | TypeKind::Integer { .. })
                ) {
                    return Ok(None);
                }
                if matches!(cx.def_of(inner).map(|op| &op.kind), Some(OpKind::Const(_))) {
                    return Ok(Some(cx.expr_of(inner)?));
                }
                if cx.is_inline(inner) || cx.is_i64_value(inner) {
                    return Ok(None);
                }
                let entry = mires_jir_ssa::repr::RBlockId(0);
                let Some(entry_block) = cx.func.blocks.get(entry) else {
                    return Ok(None);
                };
                let defined_in_entry = entry_block.params.contains(&inner)
                    || cx.def_loc(inner).is_some_and(|(b, _)| b == 0);
                if !defined_in_entry {
                    return Ok(None);
                }
                let entry_has_preds = cx
                    .func
                    .blocks
                    .iter()
                    .any(|b| b.term.successors().into_iter().any(|t| t == entry));
                if entry_has_preds {
                    return Ok(None);
                }
                let Some(name) = cx.name_of(inner) else {
                    return Ok(None);
                };
                let unique_name = cx
                    .plan
                    .names
                    .iter()
                    .all(|(vid, mapped)| *vid == inner || mapped != name);
                if !unique_name {
                    return Ok(None);
                }
                return Ok(Some(cx.expr_of(inner)?));
            }
            _ => return Ok(None),
        }
    }
    Ok(None)
}

/// Lowers a read-only `mires.map.*` slot key by collapsing `__rt.box(x)` and `{ $b: [x], $o: 0 }`
/// literals directly to `x` (and `{ $b: buf, $o: off }` to `buf[off]`) without allocating a
/// 1-element box array or duplicating side-effecting slot expressions.
fn unbox_slot_key(cx: &mut JsCx<'_>, value: Expr) -> Expr {
    let elem = super::ptr::slot_element_read(cx, value);
    if let Expr::Index(ref buf, ref off) = elem {
        if matches!(off.as_ref(), Expr::Num(n) if *n == 0.0) {
            match buf.as_ref() {
                Expr::Array(items) => {
                    if let [jsast::ArgOrElem::Value(only)] = items.as_slice() {
                        return only.clone();
                    }
                }
                Expr::Seq(items) if !items.is_empty() => {
                    if let Some(Expr::Array(arr)) = items.last() {
                        if let [jsast::ArgOrElem::Value(only)] = arr.as_slice() {
                            let mut out = items[..items.len() - 1].to_vec();
                            out.push(only.clone());
                            return jsast::seq(out);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    elem
}

/// Checks that a marker's key argument is a reference to a class a host `Map` compares by value.
fn map_key_class(cx: &JsCx<'_>, key_ty: TypeId) -> Res<()> {
    let Some(TypeKind::Reference { pointee, .. }) = value::kind(cx.table, cx.table.peeled(key_ty))
    else {
        return Err(decline(
            OpClass::Host,
            "a `mires.map.` marker takes its key by reference, and this argument is not one",
        ));
    };
    let class = cx.table.peeled(*pointee);
    match value::kind(cx.table, class) {
        Some(TypeKind::Bool | TypeKind::Char | TypeKind::Integer { .. } | TypeKind::Str) => Ok(()),
        Some(TypeKind::Float { .. }) => Err(decline(
            OpClass::Host,
            "a float cannot be a map key: `core` gives the floats no `Eq` for the reason that \
             `NaN != NaN`, and a host `Map` answers a third way again",
        )),
        _ => Err(decline(
            OpClass::Host,
            "this type cannot be a map key: a host `Map` compares keys with SameValueZero, which \
             is identity for anything that is not an integer, a `bool`, a `char` or a `str`, so \
             an equal key built later would never find this entry",
        )),
    }
}

/// One item of the program, as a lowering that has to spell a call to it needs it: its JavaScript
/// name and its parameter shape.
#[derive(Clone, Debug)]
pub struct ItemEntry {
    pub name: String,
    /// `AbiSignature::parameters` when the item supplied an ABI (including `Some(0)` for a known
    /// zero-parameter ABI): MIR arguments, a spread tuple counted as its arity, and the caller
    /// `Location` counted when `caller_location` is set. `None` when the item records no ABI.
    pub params: Option<usize>,
    pub result: Option<TypeId>,
    pub arguments: Vec<TypeId>,
    pub caller_location: bool,
    /// The `DefinitionId` of `core::panic::Location` when this item directly calls the
    /// `caller_location` intrinsic, letting non-intrinsic `caller_location_value` sites
    /// disambiguate `core::panic::Location` from user-defined `Location` structs.
    pub caller_location_def: Option<DefinitionId>,
    /// Whether this item belongs to an authenticated `core` crate (`crate_name == "core"`).
    pub is_core: bool,
    /// Whether the callee's first MIR parameter is a zero-sized closure environment
    /// (`ClosureOnceShim` coerced to a `fn` pointer in CTFE needs `undefined` prepended).
    pub is_zst_closure_receiver: bool,
    /// The body's `BodySemantic::Standard` tag, when it has one: the exact linked identity the
    /// call-site format kernel resolves a callee by (`lower/semantic_ops/fmt_kernel.rs`).
    pub standard: Option<crate::jir::semantic::StandardOperation>,
}

/// Every item of the program by its semantic identity: what a closure body is called and how many
/// arguments it takes.
pub type ItemIndex = BTreeMap<ItemId, ItemEntry>;

/// The empty index a [`JsCx`] built without a driver carries.
pub static EMPTY_ITEMS: &ItemIndex = &BTreeMap::new();

/// The drop glue of every type the program drops anywhere, by that type.
///
/// Each drop-glue JIR-S body records its own identity (`BodySemantic::DropGlue(ty)`), so the glue
/// of a closure or a future a host marker takes ownership of is nameable here even though no
/// `Drop` op in *this* body names it.
pub type DropGlueIndex = BTreeMap<TypeId, String>;

/// The empty drop-glue index a [`JsCx`] built without a driver carries.
pub static EMPTY_DROP_GLUE: &DropGlueIndex = &BTreeMap::new();

/// Maps intercepted `Vec::{remove, swap_remove, insert, split_off}` `ItemId`s to their nested
/// cold `#[inline(never)] fn assert_failed(index: usize, len: usize) -> !` helper `ItemId`, so
/// cold OOB panics route through Rust's real panic formatting, panic hooks, and `#[track_caller]`
/// location without keeping the whole `Vec` method body alive.
pub type VecOobAssertIndex = BTreeMap<ItemId, ItemId>;

/// The empty `Vec` OOB assert-helper index for standalone unit tests without stdlib bodies.
pub static EMPTY_VEC_OOB_ASSERTS: &VecOobAssertIndex = &BTreeMap::new();

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::plan::{Plan, NO_ORIGIN};
    use mires_jir_ssa::repr::{FuncBuilder, RBlockId, RTerm};
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::CallerLocation;
    use mires_object::jir::semantic::{
        AbiSignature, CallSemantic, DirectItemRef, InlineHint, Signature,
    };
    use mires_object::jir::summary::ItemSummary;
    use mires_object::jir::types::{JsFacts, LayoutFacts, TypeDescriptor};
    use mires_object::opts::{OptimizerConfig, Opts};

    fn def(n: u64) -> DefinitionId {
        DefinitionId {
            crate_id: 1,
            local_hash: n,
        }
    }

    fn item(n: u64) -> ItemId {
        ItemId {
            definition: def(n),
            instantiation: u128::from(n),
        }
    }

    fn type_desc(
        id: TypeId,
        kind: TypeKind,
        is_indirect: bool,
        needs_drop: bool,
    ) -> TypeDescriptor {
        let mut layout = LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap());
        if needs_drop {
            layout.drop = mires_object::jir::types::DropKind::Structural;
        }
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout,
            js: JsFacts {
                is_indirect,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Plain,
                is_freeze: false,
            },
        }
    }

    fn empty_summary() -> ItemSummary {
        ItemSummary::synthetic_available(mires_object::item::JsName::from("test_fn"), None)
    }

    #[test]
    fn spawn_intercepts_unconditionally_and_lowers_to_three_arg_host_spawn() {
        const UNIT: TypeId = TypeId(1);
        const INDIRECT_FUT: TypeId = TypeId(4);
        const DIRECT_FUT: TypeId = TypeId(5);

        let mut interns = Interns::default();
        interns.intern_type(type_desc(UNIT, TypeKind::Tuple(Vec::new()), true, false));
        interns.intern_type(type_desc(
            INDIRECT_FUT,
            TypeKind::Tuple(Vec::new()),
            true,
            true,
        ));
        interns.intern_type(type_desc(
            DIRECT_FUT,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            false,
            false,
        ));

        let section = interns.intern_str("mires.host.spawn");
        let marker_link = interns.intern_str("host_spawn");
        let poll_key = interns.intern_str("poll_once");
        let poll_link = interns.intern_str("poll_once_f");

        let mut drop_glue = DropGlueIndex::new();
        drop_glue.insert(INDIRECT_FUT, "drop_future_f".to_owned());

        let cases = [
            (
                INDIRECT_FUT,
                "__rt.host_spawn(fut, ($s, $w) => poll_once_f($s.future, $w), ($s) => drop_future_f($s.future))",
            ),
            (
                DIRECT_FUT,
                "__rt.host_spawn(fut, ($s, $w) => poll_once_f({ $b: $s, $o: \"future\" }, $w), undefined)",
            ),
        ];

        for (future_ty, expected) in cases {
            let sig = Signature {
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![future_ty],
                result: UNIT,
            };
            let mut b = FuncBuilder::new(item(1), sig);
            let p_fut = b.param(future_ty, NO_ORIGIN);
            let _call = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(2),
                        link_name: marker_link,
                    },
                    args: vec![p_fut],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Marker {
                        section,
                        def: def(2),
                        helpers: vec![(
                            poll_key,
                            DirectItemRef {
                                item: item(3),
                                link_name: poll_link,
                            },
                        )],
                    }),
                },
                UNIT,
                NO_ORIGIN,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            let func = b.finish();
            let op = func.blocks[RBlockId(0)]
                .all_ops()
                .next()
                .expect("spawn call op");

            let mut plan = Plan::default();
            plan.names.insert(p_fut, "fut".to_owned());

            let summary = empty_summary();
            for opts in [
                Opts::default(),
                Opts::default().with_optimizer(OptimizerConfig::on()),
            ] {
                let _plans_1 = crate::lower::WholeProgramPlans {
                    drop_glue: &drop_glue,
                    ..crate::lower::WholeProgramPlans::default()
                };
                let mut cx = JsCx::for_test(
                    &func,
                    &plan,
                    &interns.types,
                    &interns,
                    &opts,
                    &summary,
                    crate::lower::js::TestLowerConfig {
                        plans: &_plans_1,
                        ..crate::lower::js::TestLowerConfig::default()
                    },
                );
                assert!(
                    intercepts(&cx, op),
                    "spawn must intercept unconditionally in both dev and optimized modes"
                );
                let expr = lower_call(&mut cx, op).expect("spawn lowering should succeed");
                assert_eq!(jsast::expr_to_string(&expr), expected);
            }
        }
    }

    #[test]
    fn spawn_declines_wrong_arity() {
        const UNIT: TypeId = TypeId(1);
        const DIRECT_FUT: TypeId = TypeId(2);

        let mut interns = Interns::default();
        interns.intern_type(type_desc(UNIT, TypeKind::Tuple(Vec::new()), true, false));
        interns.intern_type(type_desc(
            DIRECT_FUT,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            false,
            false,
        ));
        let section = interns.intern_str("mires.host.spawn");
        let marker_link = interns.intern_str("host_spawn");
        let poll_key = interns.intern_str("poll_once");
        let poll_link = interns.intern_str("poll_once_f");

        let sig = Signature {
            abi: AbiSignature {
                parameters: 2,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: vec![DIRECT_FUT, DIRECT_FUT],
            result: UNIT,
        };
        let mut b = FuncBuilder::new(item(1), sig);
        let p_fut = b.param(DIRECT_FUT, NO_ORIGIN);
        let p_extra = b.param(DIRECT_FUT, NO_ORIGIN);
        let _call = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(2),
                    link_name: marker_link,
                },
                args: vec![p_fut, p_extra],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section,
                    def: def(2),
                    helpers: vec![(
                        poll_key,
                        DirectItemRef {
                            item: item(3),
                            link_name: poll_link,
                        },
                    )],
                }),
            },
            UNIT,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let func = b.finish();
        let op = func.blocks[RBlockId(0)].all_ops().next().expect("call op");
        let mut plan = Plan::default();
        plan.names.insert(p_fut, "fut".to_owned());
        plan.names.insert(p_extra, "extra".to_owned());

        let summary = empty_summary();
        let opts = Opts::default();
        let mut cx = JsCx::new(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            None,
        );
        let err = lower_call(&mut cx, op).expect_err("wrong arity must decline");
        assert!(err.to_string().contains("one future"), "{err}");
    }

    fn closure_entry(
        name: &str,
        params: usize,
        arguments: Vec<TypeId>,
        result: TypeId,
    ) -> ItemEntry {
        ItemEntry {
            name: name.to_owned(),
            params: Some(params),
            result: Some(result),
            arguments,
            caller_location: false,
            caller_location_def: None,
            is_core: false,
            is_zst_closure_receiver: false,
            standard: None,
        }
    }

    #[test]
    fn callback_once_mut_and_disposable_lower_to_unified_runtime_helpers() {
        const JS_VAL: TypeId = TypeId(10);
        const CL_NO_DROP: TypeId = TypeId(11);
        const CL_DROP: TypeId = TypeId(12);

        let mut interns = Interns::default();
        interns.intern_type(type_desc(
            JS_VAL,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            false,
            false,
        ));
        interns.intern_type(type_desc(
            CL_NO_DROP,
            TypeKind::Closure {
                def: def(11),
                upvars: Vec::new(),
                fn_pointer_shim: None,
            },
            true,
            false,
        ));
        const DROP_GUARD: TypeId = TypeId(13);
        let mut drop_guard = type_desc(
            DROP_GUARD,
            TypeKind::Adt {
                def: def(13),
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: mires_object::index_vec::IndexVec::new(),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            true,
            true,
        );
        drop_guard.layout.drop = mires_object::jir::types::DropKind::Own;
        interns.intern_type(drop_guard);
        interns.intern_type(type_desc(
            CL_DROP,
            TypeKind::Closure {
                def: def(12),
                upvars: vec![DROP_GUARD],
                fn_pointer_shim: None,
            },
            true,
            true,
        ));

        let mut items = ItemIndex::new();
        items.insert(
            item(11),
            closure_entry("cl_no_drop", 2, vec![CL_NO_DROP, JS_VAL], JS_VAL),
        );
        items.insert(
            item(12),
            closure_entry("cl_drop", 2, vec![CL_DROP, JS_VAL], JS_VAL),
        );
        let mut drop_glue = DropGlueIndex::new();
        drop_glue.insert(CL_DROP, "drop_cl".to_owned());

        let cases = [
            (
                "mires.host.callback1",
                CL_NO_DROP,
                false,
                "($a0) => cl_no_drop(cl, $a0)",
            ),
            (
                "mires.host.callback1",
                CL_DROP,
                false,
                "__rt.cb_fn(($a0) => cl_drop(cl, $a0), () => drop_cl(cl))",
            ),
            (
                "mires.host.callback1",
                CL_DROP,
                true,
                "__rt.cb_fn((($c) => ($a0) => cl_drop($c, $a0))(cl), (($c) => () => drop_cl($c))(cl))",
            ),
            (
                "mires.host.callbackonce",
                CL_NO_DROP,
                false,
                "__rt.cb_once(($a0) => cl_no_drop(cl, $a0))",
            ),
            (
                "mires.host.callbackonce",
                CL_DROP,
                false,
                "__rt.cb_once(($a0) => cl_drop(cl, $a0), () => drop_cl(cl))",
            ),
            (
                "mires.host.callbackonce",
                CL_DROP,
                true,
                "__rt.cb_once((($c) => ($a0) => cl_drop($c, $a0))(cl), (($c) => () => drop_cl($c))(cl))",
            ),
            (
                "mires.host.callbackmut",
                CL_NO_DROP,
                false,
                "__rt.cb_mut(($a0) => cl_no_drop(cl, $a0))",
            ),
            (
                "mires.host.callbackmut",
                CL_DROP,
                true,
                "__rt.cb_mut((($c) => ($a0) => cl_drop($c, $a0))(cl))",
            ),
            (
                "mires.host.callbackdisposable",
                CL_NO_DROP,
                false,
                "__rt.cb_disposable(($a0) => cl_no_drop(cl, $a0))",
            ),
            (
                "mires.host.callbackdisposable",
                CL_DROP,
                false,
                "__rt.cb_disposable(($a0) => cl_drop(cl, $a0), () => drop_cl(cl))",
            ),
            (
                "mires.host.callbackdisposable",
                CL_DROP,
                true,
                "__rt.cb_disposable((($c) => ($a0) => cl_drop($c, $a0))(cl), (($c) => () => drop_cl($c))(cl))",
            ),
        ];

        let summary = empty_summary();
        let opts = Opts::default();
        for (section_name, cl_ty, with_cycle, expected) in cases {
            let section = interns.intern_str(section_name);
            let link = interns.intern_str("marker_fn");
            let sig = Signature {
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![cl_ty],
                result: JS_VAL,
            };
            let mut b = FuncBuilder::new(item(100), sig);
            let p_cl = b.param(cl_ty, NO_ORIGIN);
            let (call_block, cl_val) = if with_cycle {
                let loop_bb = b.block();
                let loop_cl = b.block_param(loop_bb, cl_ty, NO_ORIGIN);
                b.terminate(
                    FuncBuilder::ENTRY,
                    RTerm::Goto(crate::jir::repr::BlockTarget::new(loop_bb, vec![p_cl])),
                );
                b.terminate(
                    loop_bb,
                    RTerm::Goto(crate::jir::repr::BlockTarget::new(loop_bb, vec![loop_cl])),
                );
                (loop_bb, loop_cl)
            } else {
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
                (FuncBuilder::ENTRY, p_cl)
            };
            let _ = b.op(
                call_block,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(101),
                        link_name: link,
                    },
                    args: vec![cl_val],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Marker {
                        section,
                        def: def(101),
                        helpers: Vec::new(),
                    }),
                },
                JS_VAL,
                NO_ORIGIN,
            );
            let func = b.finish();
            let op = func.blocks[call_block]
                .all_ops()
                .next()
                .expect("closure call op");
            let mut plan = Plan::default();
            plan.names.insert(cl_val, "cl".to_owned());
            let _plans_2 = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: &drop_glue,
                ..crate::lower::WholeProgramPlans::default()
            };
            let mut cx = JsCx::for_test(
                &func,
                &plan,
                &interns.types,
                &interns,
                &opts,
                &summary,
                crate::lower::js::TestLowerConfig {
                    plans: &_plans_2,
                    ..crate::lower::js::TestLowerConfig::default()
                },
            );
            assert!(intercepts(&cx, op), "{section_name} must intercept");
            let expr = lower_call(&mut cx, op).expect("closure marker lowering should succeed");
            assert_eq!(
                jsast::expr_to_string(&expr),
                expected,
                "case {section_name}"
            );
        }
    }

    #[test]
    fn callback_scoped_markers_lower_and_preserve_scope_return_under_bytes_str() {
        const JS_VAL: TypeId = TypeId(20);
        const STR_TY: TypeId = TypeId(21);
        const REF_STR: TypeId = TypeId(22);
        const CL_F: TypeId = TypeId(23);
        const CL_SCOPE: TypeId = TypeId(24);

        let mut interns = Interns::default();
        interns.intern_type(type_desc(
            JS_VAL,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            false,
            false,
        ));
        interns.intern_type(type_desc(STR_TY, TypeKind::Str, true, false));
        interns.intern_type(type_desc(
            REF_STR,
            TypeKind::Reference {
                pointee: STR_TY,
                mutable: false,
            },
            false,
            false,
        ));
        interns.intern_type(type_desc(
            CL_F,
            TypeKind::Closure {
                def: def(23),
                upvars: Vec::new(),
                fn_pointer_shim: None,
            },
            true,
            false,
        ));
        interns.intern_type(type_desc(
            CL_SCOPE,
            TypeKind::Closure {
                def: def(24),
                upvars: Vec::new(),
                fn_pointer_shim: None,
            },
            true,
            false,
        ));

        let mut items = ItemIndex::new();
        items.insert(
            item(23),
            closure_entry("cl_f", 2, vec![CL_F, JS_VAL], JS_VAL),
        );
        items.insert(
            item(24),
            closure_entry("cl_scope", 2, vec![CL_SCOPE, JS_VAL], REF_STR),
        );

        let summary = empty_summary();
        let opts_bytes = Opts::default();

        let cases = [
            (
                "mires.host.callbackscoped",
                "__rt.cb_scoped(($a0) => cl_f(f_env, $a0), ($a0) => cl_scope(s_env, $a0))",
            ),
            (
                "mires.host.callbackscopedmut",
                "__rt.cb_scoped_mut(($a0) => cl_f(f_env, $a0), ($a0) => cl_scope(s_env, $a0))",
            ),
            (
                "mires.host.callbackscopedonce",
                "__rt.cb_scoped_once(($a0) => cl_f(f_env, $a0), ($a0) => cl_scope(s_env, $a0))",
            ),
        ];

        for (section_name, expected) in cases {
            let section = interns.intern_str(section_name);
            let link = interns.intern_str("scoped_marker");
            let sig = Signature {
                abi: AbiSignature {
                    parameters: 2,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![CL_F, CL_SCOPE],
                result: REF_STR,
            };
            let mut b = FuncBuilder::new(item(200), sig);
            let p_f = b.param(CL_F, NO_ORIGIN);
            let p_scope = b.param(CL_SCOPE, NO_ORIGIN);
            let _ = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(201),
                        link_name: link,
                    },
                    args: vec![p_f, p_scope],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Marker {
                        section,
                        def: def(201),
                        helpers: Vec::new(),
                    }),
                },
                REF_STR,
                NO_ORIGIN,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            let func = b.finish();
            let op = func.blocks[RBlockId(0)]
                .all_ops()
                .next()
                .expect("scoped call op");
            let mut plan = Plan::default();
            plan.names.insert(p_f, "f_env".to_owned());
            plan.names.insert(p_scope, "s_env".to_owned());
            let _plans_3 = crate::lower::WholeProgramPlans {
                items: &items,
                ..crate::lower::WholeProgramPlans::default()
            };
            let mut cx = JsCx::for_test(
                &func,
                &plan,
                &interns.types,
                &interns,
                &opts_bytes,
                &summary,
                crate::lower::js::TestLowerConfig {
                    plans: &_plans_3,
                    ..crate::lower::js::TestLowerConfig::default()
                },
            );
            let expr = lower_call(&mut cx, op).expect("scoped marker lowering should succeed");
            assert_eq!(
                jsast::expr_to_string(&expr),
                expected,
                "case {section_name}"
            );
        }
    }

    #[test]
    fn new_callback_markers_decline_wrong_arity() {
        const JS_VAL: TypeId = TypeId(30);
        let mut interns = Interns::default();
        interns.intern_type(type_desc(
            JS_VAL,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            false,
            false,
        ));
        let summary = empty_summary();
        let opts = Opts::default();

        for (section_name, arg_count, needle) in [
            ("mires.host.callbackonce", 0usize, "takes one closure"),
            ("mires.host.callbackmut", 2usize, "takes one closure"),
            ("mires.host.callbackdisposable", 0usize, "takes one closure"),
            (
                "mires.host.callbackscoped",
                1usize,
                "takes a closure and a scope closure",
            ),
            (
                "mires.host.callbackscopedmut",
                1usize,
                "takes a closure and a scope closure",
            ),
            (
                "mires.host.callbackscopedonce",
                0usize,
                "takes a closure and a scope closure",
            ),
        ] {
            let section = interns.intern_str(section_name);
            let link = interns.intern_str("bad_marker");
            let sig = Signature {
                abi: AbiSignature {
                    parameters: arg_count as u16,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![JS_VAL; arg_count],
                result: JS_VAL,
            };
            let mut b = FuncBuilder::new(item(300), sig);
            let args: Vec<ValueId> = (0..arg_count).map(|_| b.param(JS_VAL, NO_ORIGIN)).collect();
            let _ = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(301),
                        link_name: link,
                    },
                    args,
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Marker {
                        section,
                        def: def(301),
                        helpers: Vec::new(),
                    }),
                },
                JS_VAL,
                NO_ORIGIN,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            let func = b.finish();
            let op = func.blocks[RBlockId(0)].all_ops().next().expect("call op");
            let plan = Plan::default();
            let mut cx = JsCx::new(
                &func,
                &plan,
                &interns.types,
                &interns,
                &opts,
                &summary,
                None,
            );
            let err = lower_call(&mut cx, op).expect_err("wrong arity must decline");
            assert!(err.to_string().contains(needle), "{section_name}: {err}");
        }
    }

    struct VariadicTypeIds {
        js_val: TypeId,
        js_array: TypeId,
        str_ty: TypeId,
        ref_str: TypeId,
        ref_slice_js_val: TypeId,
        ref_slice_str: TypeId,
        wrapped_slice_js_val: TypeId,
        arr2_js_val: TypeId,
        arr0_js_val: TypeId,
        bad_ptr_slice: TypeId,
    }

    fn variadic_interns() -> (Interns, VariadicTypeIds) {
        use mires_object::jir::types::TransparentField;

        let ids = VariadicTypeIds {
            js_val: TypeId(40),
            js_array: TypeId(41),
            str_ty: TypeId(42),
            ref_str: TypeId(43),
            ref_slice_js_val: TypeId(45),
            ref_slice_str: TypeId(47),
            wrapped_slice_js_val: TypeId(48),
            arr2_js_val: TypeId(49),
            arr0_js_val: TypeId(50),
            bad_ptr_slice: TypeId(51),
        };
        const SLICE_JS_VAL: TypeId = TypeId(44);
        const SLICE_STR: TypeId = TypeId(46);

        let mut interns = Interns::default();
        interns.intern_type(type_desc(
            ids.js_val,
            TypeKind::Adt {
                def: def(40),
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: mires_object::index_vec::IndexVec::new(),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            false,
            false,
        ));
        interns.intern_type(type_desc(
            ids.js_array,
            TypeKind::Adt {
                def: def(41),
                args: vec![ids.js_val],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: mires_object::index_vec::IndexVec::new(),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            false,
            false,
        ));
        interns.intern_type(type_desc(ids.str_ty, TypeKind::Str, true, false));
        let mut ref_str_desc = type_desc(
            ids.ref_str,
            TypeKind::Reference {
                pointee: ids.str_ty,
                mutable: false,
            },
            false,
            false,
        );
        ref_str_desc.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Str);
        interns.intern_type(ref_str_desc);

        interns.intern_type(type_desc(
            SLICE_JS_VAL,
            TypeKind::Slice(ids.js_val),
            true,
            false,
        ));
        let mut ref_slice_js = type_desc(
            ids.ref_slice_js_val,
            TypeKind::Reference {
                pointee: SLICE_JS_VAL,
                mutable: false,
            },
            false,
            false,
        );
        ref_slice_js.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
        interns.intern_type(ref_slice_js);

        interns.intern_type(type_desc(
            SLICE_STR,
            TypeKind::Slice(ids.ref_str),
            true,
            false,
        ));
        let mut ref_slice_s = type_desc(
            ids.ref_slice_str,
            TypeKind::Reference {
                pointee: SLICE_STR,
                mutable: false,
            },
            false,
            false,
        );
        ref_slice_s.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
        interns.intern_type(ref_slice_s);

        let mut wrapped = type_desc(
            ids.wrapped_slice_js_val,
            TypeKind::Adt {
                def: def(48),
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: mires_object::index_vec::IndexVec::new(),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            false,
            false,
        );
        wrapped.js.transparent = Some(TransparentField {
            field: mires_object::jir::types::FieldIdx(0),
            ty: ids.ref_slice_js_val,
        });
        wrapped.js.peeled = ids.ref_slice_js_val;
        interns.intern_type(wrapped);

        interns.intern_type(type_desc(
            ids.arr2_js_val,
            TypeKind::Array {
                element: ids.js_val,
                length: 2,
            },
            true,
            false,
        ));
        let mut arr0 = type_desc(
            ids.arr0_js_val,
            TypeKind::Array {
                element: ids.js_val,
                length: 0,
            },
            false,
            false,
        );
        arr0.layout = LayoutFacts::zst();
        interns.intern_type(arr0);

        let mut bad_ptr = type_desc(
            ids.bad_ptr_slice,
            TypeKind::Reference {
                pointee: SLICE_JS_VAL,
                mutable: false,
            },
            false,
            false,
        );
        bad_ptr.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        interns.intern_type(bad_ptr);

        (interns, ids)
    }

    struct ExternCaseOpts<'a> {
        opts: &'a Opts,
        fat_str: bool,
        last_carrier: Option<Carrier>,
    }

    impl<'a> ExternCaseOpts<'a> {
        fn plain(opts: &'a Opts) -> Self {
            Self {
                opts,
                fat_str: false,
                last_carrier: None,
            }
        }
    }

    fn lower_extern_case(
        interns: &mut Interns,
        descriptor_body: &str,
        params: &[(&str, TypeId)],
        result_ty: TypeId,
        case_opts: ExternCaseOpts<'_>,
    ) -> Res<String> {
        let bytes = interns.intern_bytes(descriptor_body.as_bytes());
        let link = interns.intern_str("extern_marker");
        let sig = Signature {
            abi: AbiSignature {
                parameters: params.len() as u16,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: params.iter().map(|(_, ty)| *ty).collect(),
            result: result_ty,
        };
        let mut b = FuncBuilder::new(item(400), sig);
        let mut args = Vec::with_capacity(params.len());
        let mut plan = Plan::default();
        for (name, ty) in params {
            let v = b.param(*ty, NO_ORIGIN);
            plan.names.insert(v, (*name).to_owned());
            args.push(v);
        }
        let _ = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(401),
                    link_name: link,
                },
                args: args.clone(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(bytes)),
            },
            result_ty,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let mut func = b.finish();
        if let (Some(carrier), Some(last)) = (case_opts.last_carrier, args.last()) {
            func.values[*last].carrier = carrier;
        }
        let op = func.blocks[RBlockId(0)]
            .all_ops()
            .next()
            .expect("extern call op");
        let summary = empty_summary();
        let mut cx = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            interns,
            case_opts.opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                str_repr: crate::lower::StrWireRepr::from_fat(case_opts.fat_str),
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        lower_call(&mut cx, op).map(|expr| jsast::expr_to_string(&expr))
    }

    fn lower_variadic_side_effect_slice(
        interns: &mut Interns,
        ids: &VariadicTypeIds,
        opts: &Opts,
    ) -> String {
        let bytes_once = interns.intern_bytes(b"3.cv.-.0,11.collectArgs");
        let link_once = interns.intern_str("extern_once");
        let sig_once = Signature {
            abi: AbiSignature {
                parameters: 0,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: Vec::new(),
            result: ids.js_val,
        };
        let mut b = FuncBuilder::new(item(410), sig_once);
        let getter_v = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(411),
                    link_name: interns.intern_str("getSlice"),
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            ids.ref_slice_js_val,
            NO_ORIGIN,
        );
        let _ = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(412),
                    link_name: link_once,
                },
                args: vec![getter_v],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(bytes_once)),
            },
            ids.js_val,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let func_once = b.finish();
        let op_once = func_once.blocks[RBlockId(0)]
            .all_ops()
            .nth(1)
            .expect("second op");
        let mut plan_once = Plan::default();
        plan_once.inline.insert(getter_v);
        let summary = empty_summary();
        let mut cx_once = JsCx::new(
            &func_once,
            &plan_once,
            &interns.types,
            interns,
            opts,
            &summary,
            None,
        );
        cx_once.cache_expr(getter_v, jsast::call(jsast::id("getSlice"), Vec::new()));
        jsast::expr_to_string(&lower_call(&mut cx_once, op_once).unwrap())
    }

    #[test]
    fn raw_import_results_reject_stored_owned_values_but_not_handle_type_arguments() {
        use mires_object::jir::types::StructBoundaryKind;

        let (mut interns, ids) = variadic_interns();
        let opts = Opts::default();
        let owned = TypeId(60);
        let record = TypeId(61);
        let handle = TypeId(62);
        let named = interns.intern_str("String");
        for (id, boundary_kind, args) in [
            (owned, StructBoundaryKind::String, vec![]),
            (handle, StructBoundaryKind::Opaque, vec![owned]),
        ] {
            interns.intern_type(type_desc(
                id,
                TypeKind::Adt {
                    def: def(id.0 as u64),
                    args,
                    abi: mires_object::jir::types::NominalAbi::Rust,
                    boundary: mires_object::jir::types::PinnedBoundary::None,
                    kind: mires_object::jir::types::AdtKind::Struct {
                        name: named,
                        fields: mires_object::index_vec::IndexVec::new(),
                        meta: mires_object::jir::types::StructMeta {
                            boundary_kind,
                            ..mires_object::jir::types::StructMeta::default()
                        },
                    },
                },
                false,
                id == owned,
            ));
        }
        interns.intern_type(type_desc(
            record,
            TypeKind::Tuple(vec![ids.js_val, owned]),
            true,
            true,
        ));
        let mut_ref = TypeId(63);
        let rc_ty = TypeId(65);
        interns.intern_type(type_desc(
            mut_ref,
            TypeKind::Reference {
                pointee: ids.js_val,
                mutable: true,
            },
            false,
            false,
        ));
        let rc_name = interns.intern_str("Rc");
        interns.intern_type(type_desc(
            rc_ty,
            TypeKind::Adt {
                def: def(65),
                args: vec![ids.js_val],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: rc_name,
                    fields: mires_object::index_vec::IndexVec::new(),
                    meta: mires_object::jir::types::StructMeta {
                        candidate: mires_object::jir::types::StructCandidate::Rc(
                            mires_object::jir::types::HeapAllocator::Global,
                        ),
                        ..mires_object::jir::types::StructMeta::default()
                    },
                },
            },
            false,
            true,
        ));
        let host_hm = TypeId(66);
        let host_hs = TypeId(67);
        for (id, boundary_kind, label) in [
            (host_hm, StructBoundaryKind::HostHashMap, "HashMap"),
            (host_hs, StructBoundaryKind::HostHashSet, "HashSet"),
        ] {
            let sym = interns.intern_str(label);
            interns.intern_type(type_desc(
                id,
                TypeKind::Adt {
                    def: def(id.0 as u64),
                    args: vec![ids.js_val],
                    abi: mires_object::jir::types::NominalAbi::Rust,
                    boundary: mires_object::jir::types::PinnedBoundary::None,
                    kind: mires_object::jir::types::AdtKind::Struct {
                        name: sym,
                        fields: mires_object::index_vec::IndexVec::new(),
                        meta: mires_object::jir::types::StructMeta {
                            boundary_kind,
                            ..mires_object::jir::types::StructMeta::default()
                        },
                    },
                },
                false,
                false,
            ));
        }
        for (ty, expected) in [
            (owned, Some("Rust-owned `String`")),
            (record, Some("Rust-owned `String`")),
            (mut_ref, Some("`&mut T`")),
            (ids.ref_slice_js_val, Some("`&T`")),
            (rc_ty, Some("`Rc<T>`")),
            (host_hm, Some("`mires::collections::HashMap`")),
            (host_hs, Some("`mires::collections::HashSet`")),
            (handle, None),
            (ids.ref_str, None),
        ] {
            let lowered = lower_extern_case(
                &mut interns,
                "3.c-.-.0,4.load",
                &[],
                ty,
                ExternCaseOpts::plain(&opts),
            )
            .unwrap();
            match expected {
                None if ty == handle => assert_eq!(lowered, "load()"),
                None => assert!(lowered.contains("load()"), "{lowered}"),
                Some(needle) => {
                    assert!(lowered.contains(needle), "{lowered}");
                    assert!(lowered.contains("FromJs"), "{lowered}");
                }
            }
        }
    }

    #[test]
    fn js_extern_variadic_lowers_all_call_shapes_and_argument_kinds() {
        let (mut interns, ids) = variadic_interns();
        let opts = Opts::default();
        let react_create_element = format!(
            "$t0 = __rt.bstr_out(tag), {}($t0, props, ...children.$l === 0 ? [] : children.$b.slice(children.$o, children.$o + children.$l))",
            mires_jsast::host::extern_import_name("react", "createElement")
        );

        type VariadicCase<'a> = (&'a str, Vec<(&'a str, TypeId)>, ExternCaseOpts<'a>, String);
        let cases: Vec<VariadicCase<'_>> = vec![
            (
                "3.cv.-.0,13.createElement",
                vec![
                    ("tag", ids.ref_str),
                    ("props", ids.js_val),
                    ("children", ids.ref_slice_js_val),
                ],
                ExternCaseOpts::plain(&opts),
                "$t0 = __rt.bstr_out(tag), createElement($t0, props, ...children.$l === 0 ? [] : children.$b.slice(children.$o, children.$o + children.$l))".to_owned(),
            ),
            (
                "3.cv.-.5,13.reactcreateElement",
                vec![
                    ("tag", ids.ref_str),
                    ("props", ids.js_val),
                    ("children", ids.wrapped_slice_js_val),
                ],
                ExternCaseOpts::plain(&opts),
                react_create_element,
            ),
            (
                "3.cv.-.0,13.createElement",
                vec![
                    ("tag", ids.ref_str),
                    ("props", ids.js_val),
                    ("children", ids.js_array),
                ],
                ExternCaseOpts::plain(&opts),
                "$t0 = __rt.bstr_out(tag), createElement($t0, props, ...children)".to_owned(),
            ),
            (
                "3.cv.-.0,1.f",
                vec![("items", ids.arr2_js_val)],
                ExternCaseOpts::plain(&opts),
                "f(...items)".to_owned(),
            ),
            (
                "3.cv.-.0,1.f",
                vec![("items", ids.arr0_js_val)],
                ExternCaseOpts::plain(&opts),
                "f(...[])".to_owned(),
            ),
            (
                "3.sv.-.0,4.push",
                vec![("arr", ids.js_val), ("items", ids.js_array)],
                ExternCaseOpts::plain(&opts),
                "arr.push(...items)".to_owned(),
            ),
            (
                "3.sv.-.0,6.splice",
                vec![
                    ("arr", ids.js_val),
                    ("start", ids.js_val),
                    ("items", ids.ref_slice_js_val),
                ],
                ExternCaseOpts::plain(&opts),
                "arr.splice(start, ...items.$l === 0 ? [] : items.$b.slice(items.$o, items.$o + items.$l))".to_owned(),
            ),
            (
                "3.nv.-.0,3.Foo",
                vec![("a", ids.js_val), ("rest", ids.ref_slice_js_val)],
                ExternCaseOpts::plain(&opts),
                "new Foo(a, ...rest.$l === 0 ? [] : rest.$b.slice(rest.$o, rest.$o + rest.$l))".to_owned(),
            ),
            (
                "3.nv.-.0,3.Foo",
                vec![("a", ids.js_val), ("rest", ids.js_val)],
                ExternCaseOpts::plain(&opts),
                "new Foo(a, ...rest)".to_owned(),
            ),
            (
                "3.mv.-.0,0.",
                vec![
                    ("obj", ids.js_val),
                    ("k", ids.ref_str),
                    ("a", ids.js_val),
                    ("rest", ids.ref_slice_js_val),
                ],
                ExternCaseOpts::plain(&opts),
                "$t0 = __rt.bstr_out(k), obj[$t0](a, ...rest.$l === 0 ? [] : rest.$b.slice(rest.$o, rest.$o + rest.$l))".to_owned(),
            ),
            (
                "3.mv.-.0,0.",
                vec![
                    ("obj", ids.js_val),
                    ("k", ids.ref_str),
                    ("rest", ids.js_array),
                ],
                ExternCaseOpts::plain(&opts),
                "$t0 = __rt.bstr_out(k), obj[$t0](...rest)".to_owned(),
            ),
            (
                "3.cv.-.0,13.createElement",
                vec![
                    ("tag", ids.ref_str),
                    ("props", ids.js_val),
                    ("children", ids.ref_slice_str),
                ],
                ExternCaseOpts::plain(&opts),
                "$t0 = __rt.bstr_out(tag), createElement($t0, props, ...children.$l === 0 ? [] : children.$b.slice(children.$o, children.$o + children.$l).map(($s) => __rt.bstr_out($s)))".to_owned(),
            ),
            (
                "3.cv.-.0,6.concat",
                vec![("parts", ids.ref_slice_str)],
                ExternCaseOpts {
                    opts: &opts,
                    fat_str: true,
                    last_carrier: None,
                },
                "concat(...parts.$l === 0 ? [] : parts.$b.slice(parts.$o, parts.$o + parts.$l).map(($s) => __rt.fstr_out($s)))".to_owned(),
            ),
        ];

        for (desc, params, case_opts, expected) in cases {
            assert_eq!(
                lower_extern_case(&mut interns, desc, &params, ids.js_val, case_opts).unwrap(),
                expected,
                "descriptor {desc}"
            );
        }
    }

    #[test]
    fn js_extern_variadic_declines_missing_trailing_arg_or_invalid_slice() {
        let (mut interns, ids) = variadic_interns();
        let opts = Opts::default();

        for (desc, params) in [
            ("3.cv.-.0,1.f", vec![]),
            ("3.nv.-.0,3.Foo", vec![]),
            ("3.sv.-.0,4.push", vec![("arr", ids.js_val)]),
            ("3.mv.-.0,0.", vec![("obj", ids.js_val), ("k", ids.ref_str)]),
        ] {
            let err = lower_extern_case(
                &mut interns,
                desc,
                &params,
                ids.js_val,
                ExternCaseOpts::plain(&opts),
            )
            .expect_err("variadic without trailing arg must decline");
            assert!(
                err.to_string()
                    .contains("at least one trailing argument to spread"),
                "{desc}: {err}"
            );
        }

        let err_carrier = lower_extern_case(
            &mut interns,
            "3.cv.-.0,1.f",
            &[("rest", ids.ref_slice_js_val)],
            ids.js_val,
            ExternCaseOpts {
                opts: &opts,
                fat_str: false,
                last_carrier: Some(Carrier::FmtKernel),
            },
        )
        .expect_err("unsupported slice carrier must decline");
        assert!(
            err_carrier.to_string().contains("unsupported carrier"),
            "{err_carrier}"
        );

        let err_form = lower_extern_case(
            &mut interns,
            "3.cv.-.0,1.f",
            &[("rest", ids.bad_ptr_slice)],
            ids.js_val,
            ExternCaseOpts::plain(&opts),
        )
        .expect_err("unsupported slice pointer form must decline");
        assert!(
            err_form.to_string().contains("unsupported pointer form"),
            "{err_form}"
        );
    }

    #[test]
    fn js_extern_variadic_executes_correctly_in_node() {
        use test_node::Node;

        const RUNTIME: &str = include_str!("../../../../runtime/shim.js");

        let (mut interns, ids) = variadic_interns();
        let opts = Opts::default();

        let js_call_slice = lower_extern_case(
            &mut interns,
            "3.cv.-.0,13.createElement",
            &[
                ("tag", ids.ref_str),
                ("props", ids.js_val),
                ("children", ids.ref_slice_js_val),
            ],
            ids.js_val,
            ExternCaseOpts::plain(&opts),
        )
        .unwrap();
        let js_call_array = lower_extern_case(
            &mut interns,
            "3.cv.-.0,13.createElement",
            &[
                ("tag", ids.ref_str),
                ("props", ids.js_val),
                ("children", ids.js_array),
            ],
            ids.js_val,
            ExternCaseOpts::plain(&opts),
        )
        .unwrap();
        let js_method = lower_extern_case(
            &mut interns,
            "3.sv.-.0,4.push",
            &[("arr", ids.js_val), ("items", ids.ref_slice_js_val)],
            ids.js_val,
            ExternCaseOpts::plain(&opts),
        )
        .unwrap();
        let js_new = lower_extern_case(
            &mut interns,
            "3.nv.-.0,3.Foo",
            &[("a", ids.js_val), ("rest", ids.ref_slice_js_val)],
            ids.js_val,
            ExternCaseOpts::plain(&opts),
        )
        .unwrap();
        let js_computed = lower_extern_case(
            &mut interns,
            "3.mv.-.0,0.",
            &[
                ("obj", ids.js_val),
                ("k", ids.ref_str),
                ("a", ids.js_val),
                ("rest", ids.ref_slice_js_val),
            ],
            ids.js_val,
            ExternCaseOpts::plain(&opts),
        )
        .unwrap();
        let js_bstr = lower_extern_case(
            &mut interns,
            "3.cv.-.0,13.createElement",
            &[
                ("tag", ids.ref_str),
                ("props", ids.js_val),
                ("children", ids.ref_slice_str),
            ],
            ids.js_val,
            ExternCaseOpts::plain(&opts),
        )
        .unwrap();
        let js_fstr = lower_extern_case(
            &mut interns,
            "3.cv.-.0,11.collectArgs",
            &[("parts", ids.ref_slice_str)],
            ids.js_val,
            ExternCaseOpts {
                opts: &opts,
                fat_str: true,
                last_carrier: None,
            },
        )
        .unwrap();
        let js_once = lower_variadic_side_effect_slice(&mut interns, &ids, &opts);
        assert_eq!(
            js_once,
            "$t0 = getSlice(), collectArgs(...$t0.$l === 0 ? [] : $t0.$b.slice($t0.$o, $t0.$o + $t0.$l))"
        );

        let script = format!(
            r#"'use strict';
{RUNTIME}
const assert = require('node:assert/strict');
let $t0;
function createElement(tag, props, ...children) {{
  return {{ tag, props, children }};
}}
function collectArgs(...args) {{
  return args;
}}
class Foo {{
  constructor(a, ...rest) {{
    this.a = a;
    this.rest = rest;
  }}
}}

// 1. Shape::Call with &[JsValue] (non-zero $o and empty dev-mode slices) + JsArray
{{
  const tag = "div";
  const props = {{ id: "root" }};
  let children = {{ $b: ["skip", "c1", "c2", "tail"], $o: 1, $l: 2 }};
  assert.deepEqual(({js_call_slice}), {{ tag: "div", props, children: ["c1", "c2"] }});
  for (const emptyBuf of [["ignored"], null, undefined, {{}}, 8]) {{
    children = {{ $b: emptyBuf, $o: 0, $l: 0 }};
    assert.deepEqual(({js_call_slice}), {{ tag: "div", props, children: [] }});
  }}
}}
{{
  const tag = "span";
  const props = null;
  const children = ["a", 2, true];
  assert.deepEqual(({js_call_array}), {{ tag: "span", props: null, children: ["a", 2, true] }});
}}

// 2. Shape::Method with &[JsValue] (including empty dev-mode `&[]` with non-Array `$b`)
{{
  const arr = [1];
  let items = {{ $b: [0, 2, 3, 4, 99], $o: 1, $l: 3 }};
  const len = {js_method};
  assert.equal(len, 4);
  assert.deepEqual(arr, [1, 2, 3, 4]);
  for (const emptyBuf of [null, undefined, {{}}, 8]) {{
    items = {{ $b: emptyBuf, $o: 0, $l: 0 }};
    assert.equal(({js_method}), 4);
  }}
  assert.deepEqual(arr, [1, 2, 3, 4]);
}}

// 3. Shape::New with &[JsValue]
{{
  const a = "head";
  const rest = {{ $b: ["pad", 10, 20, "pad"], $o: 1, $l: 2 }};
  const inst = {js_new};
  assert.ok(inst instanceof Foo);
  assert.equal(inst.a, "head");
  assert.deepEqual(inst.rest, [10, 20]);
}}

// 4. Shape::ComputedMethod with &[JsValue]
{{
  const obj = {{
    tag: "receiver",
    combine(a, ...rest) {{
      return [this.tag, a, ...rest];
    }},
  }};
  const k = "combine";
  const a = 1;
  const rest = {{ $b: [9, 2, 3, 9], $o: 1, $l: 2 }};
  assert.deepEqual(({js_computed}), ["receiver", 1, 2, 3]);
}}

// 5. &[&str] with non-ASCII UTF-8 byte strings and empty dev-mode `&[]` slices
{{
  let $t0;
  const tag = "d\xc3\xa9v";
  const props = {{}};
  let children = {{ $b: ["pad", "caf\xc3\xa9", "\xf0\x9f\xa6\x80", "pad"], $o: 1, $l: 2 }};
  assert.deepEqual(({js_bstr}), {{ tag: "dév", props, children: ["café", "🦀"] }});
  for (const emptyBuf of [null, undefined, {{}}, 8]) {{
    children = {{ $b: emptyBuf, $o: 0, $l: 0 }};
    assert.deepEqual(({js_bstr}), {{ tag: "dév", props, children: [] }});
  }}
}}

// 6. &[&str] under selective fat_str (decoded via __rt.fstr_out) + empty dev-mode `&[]`
{{
  const enc = new TextEncoder();
  const s1 = enc.encode("xxcaféyy");
  const s2 = enc.encode("🦀");
  let parts = {{
    $b: [
      {{ $b: new Uint8Array(0), $o: 0, $l: 0 }},
      {{ $b: s1, $o: 2, $l: 5 }},
      {{ $b: s2, $o: 0, $l: s2.length }},
    ],
    $o: 1,
    $l: 2,
  }};
  assert.deepEqual(({js_fstr}), ["café", "🦀"]);
  for (const emptyBuf of [null, undefined, {{}}, 8]) {{
    parts = {{ $b: emptyBuf, $o: 0, $l: 0 }};
    assert.deepEqual(({js_fstr}), []);
  }}
}}

// 7. Side-effecting slice expression runs exactly once
{{
  let $t0;
  let calls = 0;
  function getSlice() {{
    calls += 1;
    return {{ $b: ["skip", 7, 8, "tail"], $o: 1, $l: 2 }};
  }}
  assert.deepEqual(({js_once}), [7, 8]);
  assert.equal(calls, 1);
}}
console.log("VARIADIC_EXTERN_NODE_OK");
"#
        );

        let output = test_node::run(Node::Stdin(&script)).expect("node execution failed");
        assert!(
            output.status.success(),
            "node failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&output.stdout).trim(),
            "VARIADIC_EXTERN_NODE_OK"
        );
    }

    #[test]
    fn map_marker_unboxes_slot_keys_without_array_alloc_or_double_eval() {
        use mires_jir_ssa::repr::Root;
        use mires_object::jir::semantic::ConstTree;
        use mires_object::jir::types::{IntFacts, PointerForm};
        use test_node::Node;

        const MAP_HANDLE: TypeId = TypeId(70);
        const U32_TY: TypeId = TypeId(71);
        const REF_U32: TypeId = TypeId(72);
        const BOOL_TY: TypeId = TypeId(73);
        const I64_TY: TypeId = TypeId(74);
        const REF_I64: TypeId = TypeId(75);

        let mut interns = Interns::default();
        let mk_int = |id: TypeId, signed: bool, bits: u32| {
            let width = mires_object::jir::types::IntWidth::from_bits(bits).unwrap();
            let mut d = type_desc(id, TypeKind::Integer { signed, width }, false, false);
            d.js.shape = mires_object::jir::types::JsShape::Int(IntFacts { signed, width });
            d
        };
        interns.intern_type(mk_int(MAP_HANDLE, false, 32));
        interns.intern_type(mk_int(U32_TY, false, 32));
        interns.intern_type(mk_int(I64_TY, true, 64));
        interns.intern_type(type_desc(BOOL_TY, TypeKind::Bool, false, false));
        let mut ref_u32 = type_desc(
            REF_U32,
            TypeKind::Reference {
                pointee: U32_TY,
                mutable: false,
            },
            false,
            false,
        );
        ref_u32.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        interns.intern_type(ref_u32);
        let mut ref_i64 = type_desc(
            REF_I64,
            TypeKind::Reference {
                pointee: I64_TY,
                mutable: false,
            },
            false,
            false,
        );
        ref_i64.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        interns.intern_type(ref_i64);

        let marker = interns.intern_str("has");
        let link = interns.intern_str("map_has_marker");

        // Build a function with 3 map.has calls:
        // (1) BorrowView of entry-block u32 param -> directly unboxed to `k`!
        // (2) BorrowView of Const(42u32) -> directly unboxed to `42`!
        // (3) BorrowView of entry-block i64 param -> NOT directly unboxed (BigInt safe fallback).
        // (4) Side-effecting slot expression `getSlot()` -> evaluated once via `unbox_slot_key`.
        let sig = Signature {
            abi: AbiSignature {
                parameters: 3,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: vec![MAP_HANDLE, U32_TY, I64_TY],
            result: BOOL_TY,
        };
        let mut b = FuncBuilder::new(item(700), sig);
        let p_map = b.param(MAP_HANDLE, NO_ORIGIN);
        let p_k = b.param(U32_TY, NO_ORIGIN);
        let p_big = b.param(I64_TY, NO_ORIGIN);
        let ref_param = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(p_k),
                path: Vec::new(),
                mutable: false,
            },
            REF_U32,
            NO_ORIGIN,
        );
        let c42 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 42,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            U32_TY,
            NO_ORIGIN,
        );
        let ref_const = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(c42),
                path: Vec::new(),
                mutable: false,
            },
            REF_U32,
            NO_ORIGIN,
        );
        let ref_big = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(p_big),
                path: Vec::new(),
                mutable: false,
            },
            REF_I64,
            NO_ORIGIN,
        );
        let mk_has = |b: &mut FuncBuilder, key_v: ValueId| {
            b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(701),
                        link_name: link,
                    },
                    args: vec![p_map, key_v],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Map { marker }),
                },
                BOOL_TY,
                NO_ORIGIN,
            )
        };
        let _c1 = mk_has(&mut b, ref_param);
        let _c2 = mk_has(&mut b, ref_const);
        let _c3 = mk_has(&mut b, ref_big);
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let func = b.finish();

        let mut plan = Plan::default();
        plan.names.insert(p_map, "m".to_owned());
        plan.names.insert(p_k, "k".to_owned());
        plan.names.insert(p_big, "big".to_owned());
        plan.names.insert(ref_big, "big_slot".to_owned());
        plan.inline.insert(c42);

        let summary = empty_summary();
        let opts = Opts::default().with_optimizer(OptimizerConfig::on());
        let mut cx = JsCx::new(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            None,
        );

        let ops: Vec<&Op> = func.blocks[RBlockId(0)]
            .plain_ops
            .iter()
            .filter(|op| matches!(op.kind, OpKind::Call { .. }))
            .collect();
        let js_param = jsast::expr_to_string(&lower_call(&mut cx, ops[0]).expect("has(param)"));
        let js_const = jsast::expr_to_string(&lower_call(&mut cx, ops[1]).expect("has(const)"));
        let js_big = jsast::expr_to_string(&lower_call(&mut cx, ops[2]).expect("has(i64)"));

        assert_eq!(js_param, "m.has(k)");
        assert_eq!(js_const, "m.has(42)");
        assert!(
            js_big.contains("big_slot.$b[big_slot.$o]"),
            "i64 slot must fall back cleanly instead of direct unboxing: {js_big}"
        );

        // Verify `unbox_slot_key` collapses `__rt.box(x)` and `{ $b: [x], $o: 0 }` and evaluates
        // side-effecting slot calls exactly once.
        let unboxed_rt_box = jsast::expr_to_string(&unbox_slot_key(
            &mut cx,
            jsast::rt_call("box", vec![jsast::id("x")]),
        ));
        assert_eq!(unboxed_rt_box, "x");
        let unboxed_lit = jsast::expr_to_string(&unbox_slot_key(
            &mut cx,
            jsast::object(vec![
                ("$b".to_owned(), jsast::array(vec![jsast::id("y")])),
                ("$o".to_owned(), jsast::num(0.0)),
            ]),
        ));
        assert_eq!(unboxed_lit, "y");
        let unboxed_call = jsast::expr_to_string(&unbox_slot_key(
            &mut cx,
            jsast::call(jsast::id("getSlot"), Vec::new()),
        ));
        assert_eq!(unboxed_call, "$t0 = getSlot(), $t0.$b[$t0.$o]");

        let script = format!(
            r#"'use strict';
const assert = require('node:assert/strict');
let $t0;
let calls = 0;
function getSlot() {{ calls += 1; return {{ $b: [10, 77, 99], $o: 1 }}; }}
const m = new Map([[7, true], [42, true], [77, true]]);
const k = 7;
assert.equal({js_param}, true);
assert.equal({js_const}, true);
assert.equal(m.has(({unboxed_call})), true);
assert.equal(calls, 1);
console.log("HOST_MAP_UNBOX_OK");
"#
        );
        let output = test_node::run(Node::Stdin(&script)).expect("node execution failed");
        assert!(
            output.status.success(),
            "node failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&output.stdout).trim(),
            "HOST_MAP_UNBOX_OK"
        );
    }

    fn build_fast_ast_fixture() -> (Interns, mires_jir_ssa::repr::Func, Plan, Vec<usize>) {
        use mires_object::jir::semantic::ConstTree;
        use mires_object::jir::types::IntFacts;

        const UNIT: TypeId = TypeId(100);
        const U32: TypeId = TypeId(101);
        const JS_VAL: TypeId = TypeId(102);
        const STR_TY: TypeId = TypeId(103);
        const REF_STR: TypeId = TypeId(104);

        let mut interns = Interns::default();
        interns.intern_type(type_desc(UNIT, TypeKind::Tuple(Vec::new()), false, false));
        let mut u32_desc = type_desc(
            U32,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            false,
            false,
        );
        u32_desc.js.shape = mires_object::jir::types::JsShape::Int(IntFacts {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        });
        interns.intern_type(u32_desc);
        interns.intern_type(type_desc(
            JS_VAL,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            false,
            false,
        ));
        interns.intern_type(type_desc(STR_TY, TypeKind::Str, true, false));
        interns.intern_type(type_desc(
            REF_STR,
            TypeKind::Reference {
                pointee: STR_TY,
                mutable: false,
            },
            false,
            false,
        ));

        let k_class_name = interns.intern_str("className");
        let k_data_testid = interns.intern_str("data-testid");
        let k_aria_sel = interns.intern_str("aria-selected");
        let k_reserved = interns.intern_str("class");
        let k_proto = interns.intern_str("__proto__");
        let k_current = interns.intern_str("current");
        let k_dunder_p = interns.intern_str("__p");

        let s_objlit = interns.intern_str("mires.host.objlit");
        let s_arrlit = interns.intern_str("mires.host.arrlit");
        let s_slotget = interns.intern_str("mires.host.slotget");
        let s_slotset = interns.intern_str("mires.host.slotset");
        let s_propget = interns.intern_str("mires.host.propget");
        let s_propset = interns.intern_str("mires.host.propset");
        let link = interns.intern_str("fast_marker");

        let sig = Signature {
            abi: AbiSignature {
                parameters: 6,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: vec![JS_VAL, JS_VAL, JS_VAL, JS_VAL, REF_STR, U32],
            result: UNIT,
        };
        let mut b = FuncBuilder::new(item(900), sig);
        let p_v0 = b.param(JS_VAL, NO_ORIGIN);
        let p_v1 = b.param(JS_VAL, NO_ORIGIN);
        let p_v2 = b.param(JS_VAL, NO_ORIGIN);
        let p_obj = b.param(JS_VAL, NO_ORIGIN);
        let p_dyn_key = b.param(REF_STR, NO_ORIGIN);
        let p_idx = b.param(U32, NO_ORIGIN);

        let c_class_name = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Str(k_class_name)),
            REF_STR,
            NO_ORIGIN,
        );
        let c_class_copy = b.op(
            FuncBuilder::ENTRY,
            OpKind::Copy(c_class_name),
            REF_STR,
            NO_ORIGIN,
        );
        let c_data_testid = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Str(k_data_testid)),
            REF_STR,
            NO_ORIGIN,
        );
        let c_aria_sel = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Str(k_aria_sel)),
            REF_STR,
            NO_ORIGIN,
        );
        let c_reserved = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Str(k_reserved)),
            REF_STR,
            NO_ORIGIN,
        );
        let c_proto = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Str(k_proto)),
            REF_STR,
            NO_ORIGIN,
        );
        let c_current = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Str(k_current)),
            REF_STR,
            NO_ORIGIN,
        );
        let c_dunder_p = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Str(k_dunder_p)),
            REF_STR,
            NO_ORIGIN,
        );
        let c_zero = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            U32,
            NO_ORIGIN,
        );

        let mk_call = |b: &mut FuncBuilder, section, args, res_ty| {
            b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(901),
                        link_name: link,
                    },
                    args,
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Marker {
                        section,
                        def: def(901),
                        helpers: Vec::new(),
                    }),
                },
                res_ty,
                NO_ORIGIN,
            );
        };

        mk_call(&mut b, s_objlit, vec![], JS_VAL);
        mk_call(
            &mut b,
            s_objlit,
            vec![
                c_class_copy,
                p_v0,
                c_data_testid,
                p_v1,
                c_aria_sel,
                p_v2,
                c_reserved,
                p_v0,
                c_proto,
                p_v1,
            ],
            JS_VAL,
        );
        mk_call(
            &mut b,
            s_objlit,
            vec![c_class_name, p_v0, p_dyn_key, p_v1],
            JS_VAL,
        );
        mk_call(&mut b, s_arrlit, vec![], JS_VAL);
        mk_call(&mut b, s_arrlit, vec![p_v0, p_v1, p_v2], JS_VAL);
        mk_call(&mut b, s_slotget, vec![p_obj, c_zero], JS_VAL);
        mk_call(&mut b, s_slotset, vec![p_obj, p_idx, p_v0], UNIT);
        mk_call(&mut b, s_propget, vec![p_obj, c_dunder_p], JS_VAL);
        mk_call(&mut b, s_propget, vec![p_obj, c_data_testid], JS_VAL);
        mk_call(&mut b, s_propget, vec![p_obj, p_dyn_key], JS_VAL);
        mk_call(&mut b, s_propset, vec![p_obj, c_current, p_v0], UNIT);
        mk_call(&mut b, s_propset, vec![p_obj, c_data_testid, p_v1], UNIT);
        mk_call(&mut b, s_propset, vec![p_obj, p_dyn_key, p_v2], UNIT);
        mk_call(&mut b, s_objlit, vec![c_class_name], JS_VAL);
        mk_call(&mut b, s_slotget, vec![p_obj], JS_VAL);
        mk_call(&mut b, s_slotset, vec![p_obj, c_zero], UNIT);
        mk_call(&mut b, s_propget, vec![p_obj], JS_VAL);
        mk_call(&mut b, s_propset, vec![p_obj, c_current], UNIT);

        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let func = b.finish();

        let mut plan = Plan::default();
        plan.names.insert(p_v0, "v0".to_owned());
        plan.names.insert(p_v1, "v1".to_owned());
        plan.names.insert(p_v2, "v2".to_owned());
        plan.names.insert(p_obj, "obj".to_owned());
        plan.names.insert(p_dyn_key, "dyn_k".to_owned());
        plan.names.insert(p_idx, "idx".to_owned());
        plan.inline.insert(c_zero);

        let call_indices = func.blocks[RBlockId(0)]
            .plain_ops
            .iter()
            .enumerate()
            .filter_map(|(idx, op)| matches!(op.kind, OpKind::Call { .. }).then_some(idx))
            .collect();
        (interns, func, plan, call_indices)
    }

    #[test]
    fn fast_ast_markers_lower_objlit_arrlit_slot_and_prop_without_raw_js() {
        use test_node::Node;

        let (interns, func, plan, call_indices) = build_fast_ast_fixture();
        let calls: Vec<&Op> = call_indices
            .iter()
            .map(|&i| &func.blocks[RBlockId(0)].plain_ops[i])
            .collect();

        let summary = empty_summary();
        let opts = Opts::default();
        let mut cx = JsCx::new(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            None,
        );

        let mut lowered = Vec::new();
        for op in &calls[..13] {
            let expr = lower_call(&mut cx, op).expect("fast AST marker should lower");
            assert!(
                !matches!(expr, Expr::Raw(_)),
                "fast AST marker must never emit Expr::Raw"
            );
            lowered.push(jsast::expr_to_string(&expr));
        }

        assert_eq!(lowered[0], "{}");
        assert_eq!(
            lowered[1],
            "{ className: v0, \"data-testid\": v1, \"aria-selected\": v2, \"class\": v0, [\"__proto__\"]: v1 }"
        );
        assert_eq!(
            lowered[2],
            "$t0 = {}, $t0.className = v0, $t0[__rt.bstr_out(dyn_k)] = v1, $t0"
        );
        assert_eq!(lowered[3], "[]");
        assert_eq!(lowered[4], "[v0, v1, v2]");
        assert_eq!(lowered[5], "obj[0]");
        assert_eq!(lowered[6], "obj[idx] = v0");
        assert_eq!(lowered[7], "obj.__p");
        assert_eq!(lowered[8], "obj[\"data-testid\"]");
        assert_eq!(lowered[9], "obj[__rt.bstr_out(dyn_k)]");
        assert_eq!(lowered[10], "obj.current = v0");
        assert_eq!(lowered[11], "obj[\"data-testid\"] = v1");
        assert_eq!(lowered[12], "obj[__rt.bstr_out(dyn_k)] = v2");

        for bad_op in &calls[13..] {
            assert!(
                lower_call(&mut cx, bad_op).is_err(),
                "malformed arity must decline"
            );
        }

        // Verify `fat_str = true` still recovers static keys without hoisting dead `$fs` constants.
        let items = ItemIndex::new();
        let _plans_5 = crate::lower::WholeProgramPlans {
            items: &items,
            ..crate::lower::WholeProgramPlans::default()
        };
        let mut cx_fat = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &_plans_5,
                str_repr: crate::lower::StrWireRepr::FatSlice,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        let fat_obj = lower_call(&mut cx_fat, calls[1]).expect("fat_str objlit should lower");
        assert_eq!(
            jsast::expr_to_string(&fat_obj),
            "{ className: v0, \"data-testid\": v1, \"aria-selected\": v2, \"class\": v0, [\"__proto__\"]: v1 }"
        );
        let fat_prop = lower_call(&mut cx_fat, calls[7]).expect("fat_str propget should lower");
        assert_eq!(jsast::expr_to_string(&fat_prop), "obj.__p");
        assert!(
            cx_fat.take_hoisted_consts().is_empty(),
            "static object/property keys must not emit dead hoisted fat-str constants"
        );

        const RUNTIME: &str = include_str!("../../../../runtime/shim.js");
        let script = format!(
            r#"'use strict';
{RUNTIME}
const assert = require('node:assert/strict');
let $t0;
const v0 = "card", v1 = "row-7", v2 = true, dyn_k = "customKey", idx = 1;
const emptyObj = {o0};
assert.deepEqual(emptyObj, {{}});
const rich = {o1};
assert.equal(rich.className, "card");
assert.equal(rich["data-testid"], "row-7");
assert.equal(rich["aria-selected"], true);
assert.equal(rich["class"], "card");
assert.equal(Object.getOwnPropertyDescriptor(rich, "__proto__").value, "row-7");
const dynObj = ({o2});
assert.deepEqual(dynObj, {{ className: "card", customKey: "row-7" }});
assert.deepEqual({a0}, []);
assert.deepEqual({a1}, ["card", "row-7", true]);
const obj = ["first", "second"];
assert.equal({sg}, "first");
{ss};
assert.equal(obj[1], "card");
obj.__p = 42;
assert.equal({pg0}, 42);
{ps0};
{ps1};
{ps2};
assert.equal(obj.current, "card");
assert.equal({pg1}, "row-7");
assert.equal({pg2}, true);
console.log("FAST_AST_MARKERS_OK");
"#,
            o0 = lowered[0],
            o1 = lowered[1],
            o2 = lowered[2],
            a0 = lowered[3],
            a1 = lowered[4],
            sg = lowered[5],
            ss = lowered[6],
            pg0 = lowered[7],
            pg1 = lowered[8],
            pg2 = lowered[9],
            ps0 = lowered[10],
            ps1 = lowered[11],
            ps2 = lowered[12],
        );
        let output = test_node::run(Node::Stdin(&script)).expect("node execution failed");
        assert!(
            output.status.success(),
            "node failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&output.stdout).trim(),
            "FAST_AST_MARKERS_OK"
        );
    }

    #[test]
    fn vecarr_marker_lowers_cleanly() {
        use mires_object::jir::types::{HeapAllocator, StructCandidate};

        use crate::analysis::heap::HeapPlan;

        let mut interns = Interns::default();
        const JS_VAL: TypeId = TypeId(1);
        const VEC_EL: TypeId = TypeId(2);
        const GLOBAL_ALLOC: TypeId = TypeId(5);
        const U32_TY: TypeId = TypeId(6);
        const VEC_U32: TypeId = TypeId(7);

        let mut u32_desc = type_desc(
            U32_TY,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            false,
            false,
        );
        u32_desc.layout = LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap());
        interns.intern_type(u32_desc);

        // Opaque host handle ADT: backed by plain JS Array, not TypedArray.
        let mut el_desc = type_desc(
            JS_VAL,
            TypeKind::Adt {
                def: def(76),
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: mires_object::index_vec::IndexVec::new(),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            false,
            false,
        );
        el_desc.layout = LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap());
        interns.intern_type(el_desc);

        let mut alloc_desc = type_desc(
            GLOBAL_ALLOC,
            TypeKind::Adt {
                def: def(78),
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: mires_object::index_vec::IndexVec::new(),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            false,
            false,
        );
        alloc_desc.layout = LayoutFacts::zst();
        interns.intern_type(alloc_desc);

        let mut vec_desc = type_desc(
            VEC_EL,
            TypeKind::Adt {
                def: def(77),
                args: vec![JS_VAL, GLOBAL_ALLOC],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: mires_object::index_vec::IndexVec::new(),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            true,
            true,
        );
        vec_desc.struct_meta_mut().unwrap().candidate = StructCandidate::Vec(HeapAllocator::Global);
        interns.intern_type(vec_desc);

        let mut vec_u32_desc = type_desc(
            VEC_U32,
            TypeKind::Adt {
                def: def(77),
                args: vec![U32_TY, GLOBAL_ALLOC],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: mires_object::index_vec::IndexVec::new(),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            true,
            true,
        );
        vec_u32_desc.struct_meta_mut().unwrap().candidate =
            StructCandidate::Vec(HeapAllocator::Global);
        interns.intern_type(vec_u32_desc);

        let s_vecarr = interns.intern_str("mires.host.vecarr");
        let s_fn = interns.intern_str("dummy");

        let sig = Signature {
            abi: AbiSignature {
                parameters: 2,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: vec![VEC_EL, VEC_U32],
            result: JS_VAL,
        };
        let mut b = FuncBuilder::new(item(910), sig);
        let p_vec = b.param(VEC_EL, NO_ORIGIN);
        let p_ta = b.param(VEC_U32, NO_ORIGIN);
        for arg in [p_vec, p_ta] {
            b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(911),
                        link_name: s_fn,
                    },
                    args: vec![arg],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Marker {
                        section: s_vecarr,
                        def: def(911),
                        helpers: Vec::new(),
                    }),
                },
                JS_VAL,
                NO_ORIGIN,
            );
        }
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let func = b.finish();
        let mut plan = Plan::default();
        plan.names.insert(p_vec, "v".to_owned());
        plan.names.insert(p_ta, "ta".to_owned());
        let opts = Opts::default();
        let summary = empty_summary();

        // Without native_vec_enabled, vecarr does NOT intercept (uses Rust fallback).
        let cx_off = JsCx::new(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            None,
        );
        let ops = &func.blocks[RBlockId(0)].plain_ops;
        assert!(!intercepts(&cx_off, &ops[0]));
        assert!(!intercepts(&cx_off, &ops[1]));

        // With native_vec_enabled, JS-Array NativeVec intercepts, while TypedArray Vec<u32> does not.
        let heap_on = HeapPlan::default().with_native_vec(true);
        let items = ItemIndex::new();
        let _plans_6 = crate::lower::WholeProgramPlans {
            items: &items,
            heap: &heap_on,
            ..crate::lower::WholeProgramPlans::default()
        };
        let mut cx_on = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &_plans_6,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        assert!(intercepts(&cx_on, &ops[0]));
        assert!(!intercepts(&cx_on, &ops[1]));
        assert_eq!(
            jsast::expr_to_string(&lower_call(&mut cx_on, &ops[0]).unwrap()),
            "__rt.nv_to_arr(v)"
        );
    }

    #[test]
    fn bad_read_and_throw_lower_directly_without_iife_or_dead_unreachable() {
        use crate::lower::js::call::Lowered;

        const NEVER: TypeId = TypeId(10);
        const JS_VAL: TypeId = TypeId(11);

        let mut interns = Interns::new();
        interns.intern_type(type_desc(NEVER, TypeKind::Never, false, false));
        interns.intern_type(type_desc(
            JS_VAL,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            false,
            false,
        ));

        let s_bad = interns.intern_str("mires.host.badread");
        let s_throw = interns.intern_str("mires.host.throw");
        let s_fn = interns.intern_str("dummy");

        let sig = Signature {
            abi: AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: vec![JS_VAL],
            result: NEVER,
        };
        let mut b = FuncBuilder::new(item(920), sig);
        let p_val = b.param(JS_VAL, NO_ORIGIN);
        let _bad = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(921),
                    link_name: s_fn,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section: s_bad,
                    def: def(921),
                    helpers: Vec::new(),
                }),
            },
            NEVER,
            NO_ORIGIN,
        );
        let _thr = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(922),
                    link_name: s_fn,
                },
                args: vec![p_val],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section: s_throw,
                    def: def(922),
                    helpers: Vec::new(),
                }),
            },
            NEVER,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Unreachable);
        let func = b.finish();
        let mut plan = Plan::default();
        plan.names.insert(p_val, "err".to_owned());
        let opts = Opts::default();
        let summary = empty_summary();
        let mut cx = JsCx::new(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            None,
        );
        let ops = &func.blocks[RBlockId(0)].plain_ops;
        match lower_call_lowered(&mut cx, &ops[0]).unwrap() {
            Lowered::Done(stmts) => {
                assert_eq!(stmts.len(), 1);
                assert_eq!(
                    jsast::stmt_to_string(&stmts[0]).trim(),
                    "throw __rt.host_bad_read();"
                );
            }
            _ => panic!("expected Lowered::Done for BadRead"),
        }
        match lower_call_lowered(&mut cx, &ops[1]).unwrap() {
            Lowered::Done(stmts) => {
                assert_eq!(stmts.len(), 1);
                assert_eq!(jsast::stmt_to_string(&stmts[0]).trim(), "throw err;");
            }
            _ => panic!("expected Lowered::Done for Throw"),
        }
    }

    #[test]
    fn closure_thunk_elides_cycle_iife_outside_loop_scc_and_keeps_inside_loop() {
        use mires_jir_ssa::repr::BlockTarget;

        const UNIT: TypeId = TypeId(10);
        const BOOL: TypeId = TypeId(11);
        const I32: TypeId = TypeId(12);
        const CLOSURE: TypeId = TypeId(13);
        const JS_VAL: TypeId = TypeId(14);

        let mut interns = Interns::new();
        interns.intern_type(type_desc(UNIT, TypeKind::Tuple(Vec::new()), false, false));
        interns.intern_type(type_desc(BOOL, TypeKind::Bool, false, false));
        interns.intern_type(type_desc(
            I32,
            TypeKind::Integer {
                signed: true,
                width: mires_object::jir::types::IntWidth::W32,
            },
            false,
            false,
        ));
        interns.intern_type(type_desc(
            CLOSURE,
            TypeKind::Closure {
                def: def(950),
                upvars: vec![I32],
                fn_pointer_shim: None,
            },
            false,
            false,
        ));
        interns.intern_type(type_desc(
            JS_VAL,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            false,
            false,
        ));

        let s_cb2 = interns.intern_str("mires.host.callback2");
        let s_dummy = interns.intern_str("dummy");

        let sig = Signature {
            abi: AbiSignature {
                parameters: 2,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: vec![BOOL, CLOSURE],
            result: JS_VAL,
        };
        let mut b = FuncBuilder::new(item(951), sig);
        let flag = b.param(BOOL, NO_ORIGIN);
        let env_param = b.param(CLOSURE, NO_ORIGIN);
        let loop_bb = b.block();
        let exit_bb = b.block();

        let cb_call = |hash: u64, arg: ValueId| OpKind::Call {
            callee: RCallee::Direct {
                item: item(hash),
                link_name: s_dummy,
            },
            args: vec![arg],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Host(HostPayload::Marker {
                section: s_cb2,
                def: def(hash),
                helpers: Vec::new(),
            }),
        };

        // Entry block (NOT in loop): creates callback even though the function has a loop below.
        let _cb_entry = b.op(
            FuncBuilder::ENTRY,
            cb_call(952, env_param),
            JS_VAL,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Goto(BlockTarget::bare(loop_bb)));

        // Loop block (IN loop): constructs fresh per-iteration env `loop_env` and creates callback.
        let one = b.op(
            loop_bb,
            OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar {
                bits: 1,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            I32,
            NO_ORIGIN,
        );
        let loop_env = b.op(
            loop_bb,
            OpKind::Aggregate {
                ty: CLOSURE,
                variant: 0,
                active_field: None,
                fields: vec![one],
            },
            CLOSURE,
            NO_ORIGIN,
        );
        let _cb_in_loop = b.op(loop_bb, cb_call(953, loop_env), JS_VAL, NO_ORIGIN);
        // Loop block capturing entry param `env_param` (invariant outside loop SCC).
        let _cb_in_loop_inv = b.op(loop_bb, cb_call(954, env_param), JS_VAL, NO_ORIGIN);
        b.terminate(
            loop_bb,
            RTerm::Switch {
                scrut: flag,
                scrut_ty: BOOL,
                cases: vec![mires_jir_ssa::repr::SwitchCase::bare(1, loop_bb)],
                default: BlockTarget::bare(exit_bb),
            },
        );

        // Post-loop exit block (NOT in loop): creates callback after loop finishes.
        let cb_exit = b.op(exit_bb, cb_call(955, env_param), JS_VAL, NO_ORIGIN);
        b.terminate(exit_bb, RTerm::Return(Some(cb_exit)));

        let func = b.finish();
        let mut plan = Plan::default();
        plan.names.insert(flag, "flag".to_owned());
        plan.names.insert(env_param, "env".to_owned());
        plan.names.insert(loop_env, "loop_env".to_owned());

        let mut items = ItemIndex::new();
        items.insert(
            ItemId {
                definition: def(950),
                instantiation: CLOSURE.0,
            },
            ItemEntry {
                name: "cmp_body".to_owned(),
                params: Some(3),
                arguments: vec![CLOSURE, JS_VAL, JS_VAL],
                result: Some(JS_VAL),
                caller_location: false,
                caller_location_def: None,
                standard: None,
                is_core: false,
                is_zst_closure_receiver: false,
            },
        );
        let opts = Opts::default();
        let summary = empty_summary();
        let _plans_7 = crate::lower::WholeProgramPlans {
            items: &items,
            ..crate::lower::WholeProgramPlans::default()
        };
        let mut cx = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &_plans_7,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );

        let entry_js = jsast::expr_to_string(
            &lower_call(&mut cx, &func.blocks[FuncBuilder::ENTRY].plain_ops[0]).unwrap(),
        );
        assert_eq!(
            entry_js, "($a0, $a1) => cmp_body(env, $a0, $a1)",
            "callback outside loop SCC must not wrap in IIFE"
        );

        let loop_js = jsast::expr_to_string(
            &lower_call(&mut cx, &func.blocks[loop_bb].plain_ops[2]).unwrap(),
        );
        assert_eq!(
            loop_js, "(($c) => ($a0, $a1) => cmp_body($c, $a0, $a1))(loop_env)",
            "callback inside loop SCC capturing loop-defined env must snapshot via IIFE"
        );

        let loop_inv_js = jsast::expr_to_string(
            &lower_call(&mut cx, &func.blocks[loop_bb].plain_ops[3]).unwrap(),
        );
        assert_eq!(
            loop_inv_js, "($a0, $a1) => cmp_body(env, $a0, $a1)",
            "callback inside loop SCC capturing non-cyclic SSA param needs no IIFE"
        );

        let exit_js = jsast::expr_to_string(
            &lower_call(&mut cx, &func.blocks[exit_bb].plain_ops[0]).unwrap(),
        );
        assert_eq!(
            exit_js, "($a0, $a1) => cmp_body(env, $a0, $a1)",
            "callback in post-loop block must not wrap in IIFE"
        );
    }

    #[test]
    fn dominated_host_is_object_elides_reflect_get_guard_and_host_is_null() {
        use mires_jir_ssa::repr::BlockTarget;

        const BOOL: TypeId = TypeId(20);
        const JS_VAL: TypeId = TypeId(21);

        let mut interns = Interns::new();
        interns.intern_type(type_desc(BOOL, TypeKind::Bool, false, false));
        interns.intern_type(type_desc(
            JS_VAL,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            false,
            false,
        ));

        let s_is_obj = interns.intern_str("mires.host.isobject");
        let s_is_null = interns.intern_str("mires.host.isnull");
        let s_dummy = interns.intern_str("dummy");
        let b_reflect_get = interns.intern_bytes(b"3.c-.-.0,11.Reflect.get");

        let sig = Signature {
            abi: AbiSignature {
                parameters: 2,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: vec![JS_VAL, JS_VAL],
            result: JS_VAL,
        };
        let mut b = FuncBuilder::new(item(960), sig);
        let obj = b.param(JS_VAL, NO_ORIGIN);
        let key = b.param(JS_VAL, NO_ORIGIN);
        let then_bb = b.block();
        let else_bb = b.block();

        let is_obj = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(961),
                    link_name: s_dummy,
                },
                args: vec![obj],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section: s_is_obj,
                    def: def(961),
                    helpers: Vec::new(),
                }),
            },
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: is_obj,
                scrut_ty: BOOL,
                cases: vec![mires_jir_ssa::repr::SwitchCase::bare(1, then_bb)],
                default: BlockTarget::bare(else_bb),
            },
        );

        let reflect_call = |hash: u64| OpKind::Call {
            callee: RCallee::Direct {
                item: item(hash),
                link_name: s_dummy,
            },
            args: vec![obj, key],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Host(HostPayload::Extern(b_reflect_get)),
        };
        let null_call = |hash: u64| OpKind::Call {
            callee: RCallee::Direct {
                item: item(hash),
                link_name: s_dummy,
            },
            args: vec![obj],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Host(HostPayload::Marker {
                section: s_is_null,
                def: def(hash),
                helpers: Vec::new(),
            }),
        };

        let then_get = b.op(then_bb, reflect_call(962), JS_VAL, NO_ORIGIN);
        let _then_null = b.op(then_bb, null_call(963), BOOL, NO_ORIGIN);
        b.terminate(then_bb, RTerm::Return(Some(then_get)));

        let else_get = b.op(else_bb, reflect_call(964), JS_VAL, NO_ORIGIN);
        let _else_null = b.op(else_bb, null_call(965), BOOL, NO_ORIGIN);
        b.terminate(else_bb, RTerm::Return(Some(else_get)));

        let func = b.finish();
        let mut plan = Plan::default();
        plan.names.insert(obj, "o".to_owned());
        plan.names.insert(key, "k".to_owned());
        let opts = Opts::default().with_optimizer(crate::opts::OptimizerConfig::on());
        let summary = empty_summary();
        let mut cx = JsCx::new(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            None,
        );

        assert_eq!(
            jsast::expr_to_string(&lower_call(&mut cx, &func.blocks[then_bb].plain_ops[0]).unwrap()),
            "o[k]",
            "Reflect.get dominated by HostIsObject must emit direct index without typeof/null guard"
        );
        assert_eq!(
            jsast::expr_to_string(
                &lower_call(&mut cx, &func.blocks[then_bb].plain_ops[1]).unwrap()
            ),
            "false",
            "HostIsNull dominated by HostIsObject must fold to false"
        );
        let else_get_js = jsast::expr_to_string(
            &lower_call(&mut cx, &func.blocks[else_bb].plain_ops[0]).unwrap(),
        );
        assert!(
            else_get_js.contains("Reflect.get("),
            "Reflect.get in else branch must preserve fallback guard, got {else_get_js}"
        );
        let else_null_js = jsast::expr_to_string(
            &lower_call(&mut cx, &func.blocks[else_bb].plain_ops[1]).unwrap(),
        );
        assert_eq!(
            else_null_js, "o === null",
            "HostIsNull in else branch must not fold"
        );
    }

    #[test]
    fn js_extern_option_parameters_unwrap_across_all_enum_reprs() {
        use mires_object::jir::types::{
            EnumTagLayout, FieldDescriptor, FieldKey, IntWidth, PointerForm, SpecializedEnumRepr,
            VariantDescriptor, WireEnumRepr,
        };

        const I32: TypeId = TypeId(100);
        const UNIT: TypeId = TypeId(101);
        const STR_T: TypeId = TypeId(102);
        const REF_STR: TypeId = TypeId(103);
        const OPT_TAG: TypeId = TypeId(110);
        const OPT_INT_TAG: TypeId = TypeId(111);
        const OPT_NULL_NICHE: TypeId = TypeId(112);
        const OPT_SENTINEL: TypeId = TypeId(113);
        const OPT_NUMBER: TypeId = TypeId(114);
        const OPT_STR: TypeId = TypeId(115);

        let mut interns = Interns::new();
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_f0 = interns.intern_str("_0");
        let s_dummy = interns.intern_str("dummy");
        let b_call = interns.intern_bytes(b"3.c-.-.0,4.ping");

        interns.intern_type(type_desc(
            I32,
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            false,
            false,
        ));
        let mut unit_desc = type_desc(UNIT, TypeKind::Tuple(Vec::new()), false, false);
        unit_desc.layout = LayoutFacts::zst();
        interns.intern_type(unit_desc);
        interns.intern_type(type_desc(STR_T, TypeKind::Str, true, false));
        let mut ref_str_desc = type_desc(
            REF_STR,
            TypeKind::Reference {
                pointee: STR_T,
                mutable: false,
            },
            false,
            false,
        );
        ref_str_desc.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
        interns.intern_type(ref_str_desc);

        let make_opt = |id: TypeId, inner: TypeId, wire: WireEnumRepr, payload: bool| {
            let some_fields = if payload {
                vec![FieldDescriptor {
                    key: FieldKey::Name(s_f0),
                    ty: inner,
                    offset: 4,
                }]
            } else {
                Vec::new()
            };
            let mut d = type_desc(
                id,
                TypeKind::Adt {
                    def: def(id.0 as u64),
                    args: vec![inner],
                    abi: mires_object::jir::types::NominalAbi::Rust,
                    boundary: mires_object::jir::types::PinnedBoundary::None,
                    kind: mires_object::jir::types::AdtKind::Enum {
                        variants: mires_object::index_vec::IndexVec::from(vec![
                            VariantDescriptor {
                                name: s_none,
                                fields: mires_object::index_vec::IndexVec::new(),
                                logical_discr: 0,
                            },
                            VariantDescriptor {
                                name: s_some,
                                fields: mires_object::index_vec::IndexVec::from(some_fields),
                                logical_discr: 1,
                            },
                        ]),
                        tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                        result_ok_variant: None,
                        tag_key: None,
                        meta: mires_object::jir::types::EnumMeta {
                            boundary_kind: mires_object::jir::types::EnumBoundaryKind::Option,
                            ..mires_object::jir::types::EnumMeta::default()
                        },
                    },
                },
                !wire.is_primitive(),
                false,
            );
            d.js.shape = mires_object::jir::types::JsShape::Enum(wire);
            d
        };

        interns.intern_type(make_opt(
            OPT_TAG,
            I32,
            WireEnumRepr::Tag { fieldless: false },
            true,
        ));
        interns.intern_type(make_opt(
            OPT_INT_TAG,
            I32,
            WireEnumRepr::Tag { fieldless: false },
            true,
        ));
        interns.intern_type(make_opt(
            OPT_NULL_NICHE,
            I32,
            WireEnumRepr::Tag { fieldless: false },
            true,
        ));
        interns.intern_type(make_opt(
            OPT_SENTINEL,
            I32,
            WireEnumRepr::Tag { fieldless: false },
            true,
        ));
        interns.intern_type(make_opt(
            OPT_NUMBER,
            UNIT,
            WireEnumRepr::Number {
                width: IntWidth::W8,
                signed: false,
            },
            false,
        ));
        interns.intern_type(make_opt(
            OPT_STR,
            REF_STR,
            WireEnumRepr::Tag { fieldless: false },
            true,
        ));

        interns.types.set_specialized_enum_repr(
            OPT_INT_TAG,
            SpecializedEnumRepr::IntTag { fieldless: false },
        );
        interns.types.set_specialized_enum_repr(
            OPT_NULL_NICHE,
            SpecializedEnumRepr::NullNiche {
                none_variant: mires_object::jir::types::VariantIdx(0),
                some_variant: mires_object::jir::types::VariantIdx(1),
            },
        );
        interns.types.set_sentinel_none(Some("$sn".to_owned()));
        interns.types.set_specialized_enum_repr(
            OPT_SENTINEL,
            SpecializedEnumRepr::SentinelNiche {
                none_variant: mires_object::jir::types::VariantIdx(0),
                some_variant: mires_object::jir::types::VariantIdx(1),
                some_field: mires_object::jir::types::FieldIdx(0),
            },
        );

        let sig = Signature {
            abi: AbiSignature {
                parameters: 6,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: vec![
                OPT_TAG,
                OPT_INT_TAG,
                OPT_NULL_NICHE,
                OPT_SENTINEL,
                OPT_NUMBER,
                OPT_STR,
            ],
            result: UNIT,
        };
        let mut b = FuncBuilder::new(item(970), sig);
        let p_tag = b.param(OPT_TAG, NO_ORIGIN);
        let p_int = b.param(OPT_INT_TAG, NO_ORIGIN);
        let p_null = b.param(OPT_NULL_NICHE, NO_ORIGIN);
        let p_sent = b.param(OPT_SENTINEL, NO_ORIGIN);
        let p_num = b.param(OPT_NUMBER, NO_ORIGIN);
        let p_str = b.param(OPT_STR, NO_ORIGIN);

        let call_op = |b: &mut FuncBuilder, hash: u64, arg: ValueId| {
            b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(hash),
                        link_name: s_dummy,
                    },
                    args: vec![arg],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Extern(b_call)),
                },
                UNIT,
                NO_ORIGIN,
            );
        };
        call_op(&mut b, 971, p_tag);
        call_op(&mut b, 972, p_int);
        call_op(&mut b, 973, p_null);
        call_op(&mut b, 974, p_sent);
        call_op(&mut b, 975, p_num);
        call_op(&mut b, 976, p_str);
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let func = b.finish();
        let mut plan = Plan::default();
        plan.names.insert(p_tag, "a".to_owned());
        plan.names.insert(p_int, "b".to_owned());
        plan.names.insert(p_null, "c".to_owned());
        plan.names.insert(p_sent, "d".to_owned());
        plan.names.insert(p_num, "e".to_owned());
        plan.names.insert(p_str, "f".to_owned());

        let opts = Opts::default();
        let summary = empty_summary();
        let mut cx = JsCx::new(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            None,
        );

        let ops = &func.blocks[FuncBuilder::ENTRY].plain_ops;
        assert_eq!(
            jsast::expr_to_string(&lower_call(&mut cx, &ops[0]).unwrap()),
            r#"$t0 = a.TAG === "None" ? undefined : a._0, ping($t0)"#
        );
        assert_eq!(
            jsast::expr_to_string(&lower_call(&mut cx, &ops[1]).unwrap()),
            "$t1 = b.TAG === 0 ? undefined : b._0, ping($t1)"
        );
        assert_eq!(
            jsast::expr_to_string(&lower_call(&mut cx, &ops[2]).unwrap()),
            "$t2 = c === null ? undefined : c, ping($t2)"
        );
        assert_eq!(
            jsast::expr_to_string(&lower_call(&mut cx, &ops[3]).unwrap()),
            "$t3 = d === $sn ? undefined : d, ping($t3)"
        );
        assert_eq!(
            jsast::expr_to_string(&lower_call(&mut cx, &ops[4]).unwrap()),
            "$t4 = e === 0 ? undefined : undefined, ping($t4)"
        );
        assert_eq!(
            jsast::expr_to_string(&lower_call(&mut cx, &ops[5]).unwrap()),
            r#"$t5 = f.TAG === "None" ? undefined : __rt.bstr_out(f._0), ping($t5)"#
        );
    }

    #[test]
    fn callback_fn_elides_cb_fn_when_captured_drop_is_noop_under_heap_and_rcfree() {
        const JS_VAL: TypeId = TypeId(90);
        const NATIVE_STR: TypeId = TypeId(91);
        const RC_U32: TypeId = TypeId(92);
        const CL_CAP: TypeId = TypeId(93);

        let mut interns = Interns::default();
        interns.intern_type(type_desc(
            JS_VAL,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            false,
            false,
        ));
        let mut nstr_desc = type_desc(
            NATIVE_STR,
            TypeKind::Adt {
                def: def(91),
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: mires_object::index_vec::IndexVec::new(),
                    meta: mires_object::jir::types::StructMeta {
                        candidate: mires_object::jir::types::StructCandidate::String,
                        ..mires_object::jir::types::StructMeta::default()
                    },
                },
            },
            true,
            true,
        );
        nstr_desc.layout.drop = mires_object::jir::types::DropKind::Own;
        interns.intern_type(nstr_desc);

        let mut rc_desc = type_desc(
            RC_U32,
            TypeKind::Adt {
                def: def(92),
                args: vec![JS_VAL],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: mires_object::index_vec::IndexVec::new(),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            true,
            true,
        );
        rc_desc.layout.drop = mires_object::jir::types::DropKind::Own;
        interns.intern_type(rc_desc);

        interns.intern_type(type_desc(
            CL_CAP,
            TypeKind::Closure {
                def: def(93),
                upvars: vec![NATIVE_STR, RC_U32],
                fn_pointer_shim: None,
            },
            true,
            true,
        ));

        let mut items = ItemIndex::new();
        items.insert(
            item(93),
            closure_entry("cl_cap", 2, vec![CL_CAP, JS_VAL], JS_VAL),
        );
        items.insert(
            item(94),
            ItemEntry {
                name: "rc_u32_new".to_owned(),
                params: Some(1),
                result: Some(RC_U32),
                arguments: vec![JS_VAL],
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: Some(StandardOperation::RcNew),
            },
        );
        let mut drop_glue = DropGlueIndex::new();
        drop_glue.insert(CL_CAP, "drop_cl_cap".to_owned());

        let mut rc_ops = BTreeMap::new();
        rc_ops.insert(
            mires_object::item::JsName::new("rc_u32_new".to_owned()),
            crate::plan::rc_cell::RcCellInlineOp {
                op: StandardOperation::RcNew,
                payload_indirect: false,
                payload_zst: false,
                rc_payload: Some(crate::plan::rc_cell::RcPayloadKind::Sized {
                    indirect: false,
                    zst: false,
                }),
                rc_direct: false,
                guard_direct: false,
                lock_ok_repr: None,
            },
        );

        let section = interns.intern_str("mires.host.callback1");
        let link = interns.intern_str("marker_fn");
        let sig = Signature {
            abi: AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: vec![CL_CAP],
            result: JS_VAL,
        };
        let mut b = FuncBuilder::new(item(190), sig);
        let p_cl = b.param(CL_CAP, NO_ORIGIN);
        let _ = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(191),
                    link_name: link,
                },
                args: vec![p_cl],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section,
                    def: def(191),
                    helpers: Vec::new(),
                }),
            },
            JS_VAL,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let func = b.finish();
        let op = func.blocks[FuncBuilder::ENTRY]
            .all_ops()
            .next()
            .expect("callback1 call op");
        let mut plan = Plan::default();
        plan.names.insert(p_cl, "cl".to_owned());
        let summary = empty_summary();
        let opts = Opts::default();

        // 1. Without native string / rcfree: emits `__rt.cb_fn` with drop glue.
        let _plans_8 = crate::lower::WholeProgramPlans {
            items: &items,
            drop_glue: &drop_glue,
            ..crate::lower::WholeProgramPlans::default()
        };
        let mut cx_base = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &_plans_8,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        assert_eq!(
            jsast::expr_to_string(&lower_call(&mut cx_base, op).unwrap()),
            "__rt.cb_fn(($a0) => cl_cap(cl, $a0), () => drop_cl_cap(cl))"
        );

        // 2. With native string only (Rc NOT in rcfree): still keeps `__rt.cb_fn`.
        let native_heap = crate::analysis::heap::HeapPlan::default()
            .with_native_string(true)
            .with_native_vec(true)
            .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::None);
        let _plans_9 = crate::lower::WholeProgramPlans {
            items: &items,
            drop_glue: &drop_glue,
            heap: &native_heap,
            ..crate::lower::WholeProgramPlans::default()
        };
        let mut cx_str_only = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &_plans_9,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        assert_eq!(
            jsast::expr_to_string(&lower_call(&mut cx_str_only, op).unwrap()),
            "__rt.cb_fn(($a0) => cl_cap(cl, $a0), () => drop_cl_cap(cl))"
        );

        // 3. With native string + committed rcfree Rc: elides `__rt.cb_fn` to bare arrow.
        let _plans_10 = crate::lower::WholeProgramPlans {
            items: &items,
            drop_glue: &drop_glue,
            heap: &native_heap,
            repr: crate::lower::CommittedReprBundle {
                rc_cell_ops: Some(&rc_ops),
                has_rc_cell: true,
                ..crate::lower::CommittedReprBundle::EMPTY
            },
            ..crate::lower::WholeProgramPlans::default()
        };
        let mut cx_noop = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &_plans_10,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        assert_eq!(
            jsast::expr_to_string(&lower_call(&mut cx_noop, op).unwrap()),
            "($a0) => cl_cap(cl, $a0)"
        );
    }

    struct InvokeTestTypes {
        interns: Interns,
        s_invoke: mires_object::jir::interns::StrId,
        s_undef: mires_object::jir::interns::StrId,
        s_sym: mires_object::jir::interns::StrId,
        t_js: TypeId,
        t_ref_slice_js: TypeId,
        t_arr0: TypeId,
        t_arr2: TypeId,
        t_ref_arr2: TypeId,
    }

    fn build_invoke_test_types() -> InvokeTestTypes {
        use std::num::NonZeroU64;
        let mut interns = Interns::new();
        let s_invoke = interns.intern_str("mires.host.invoke");
        let s_undef = interns.intern_str("mires.host.undefined");
        let s_sym = interns.intern_str("invoke_marker");
        let (t_js, t_slice_js, t_ref_slice_js, t_arr0, t_arr2, t_ref_arr2) = (
            TypeId(10),
            TypeId(11),
            TypeId(12),
            TypeId(13),
            TypeId(14),
            TypeId(15),
        );
        let sized4 = LayoutFacts::sized(4, NonZeroU64::new(4).unwrap());
        let sized8 = LayoutFacts::sized(8, NonZeroU64::new(4).unwrap());
        let mut add = |id, kind, layout| {
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind,
                layout,
                js: JsFacts::plain(id),
            });
        };
        add(t_js, TypeKind::Opaque, sized4);
        add(t_slice_js, TypeKind::Slice(t_js), LayoutFacts::default());
        add(
            t_arr0,
            TypeKind::Array {
                element: t_js,
                length: 0,
            },
            LayoutFacts::zst(),
        );
        add(
            t_arr2,
            TypeKind::Array {
                element: t_js,
                length: 2,
            },
            sized8,
        );
        add(
            t_ref_arr2,
            TypeKind::Reference {
                pointee: t_arr2,
                mutable: false,
            },
            sized4,
        );
        let mut ref_slice_desc = TypeDescriptor {
            id: t_ref_slice_js,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_slice_js,
                mutable: false,
            },
            layout: sized8,
            js: JsFacts::plain(t_ref_slice_js),
        };
        ref_slice_desc.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
        interns.intern_type(ref_slice_desc);
        InvokeTestTypes {
            interns,
            s_invoke,
            s_undef,
            s_sym,
            t_js,
            t_ref_slice_js,
            t_arr0,
            t_arr2,
            t_ref_arr2,
        }
    }

    #[test]
    fn folds_host_invoke_with_undefined_receiver_and_fixed_arity_to_direct_call() {
        let InvokeTestTypes {
            interns,
            s_invoke,
            s_undef,
            s_sym,
            t_js,
            t_ref_slice_js,
            t_arr0,
            t_arr2,
            t_ref_arr2,
        } = build_invoke_test_types();

        let mk_def = |h: u64| DefinitionId {
            crate_id: 9,
            local_hash: h,
        };
        let mk_item = |h: u64| ItemId {
            definition: mk_def(h),
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(
            mk_item(1),
            Signature {
                abi: AbiSignature {
                    parameters: 4,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![t_js, t_js, t_js, t_js],
                result: t_js,
            },
        );
        let e = FuncBuilder::ENTRY;
        let f_val = b.param(t_js, NO_ORIGIN);
        let this_val = b.param(t_js, NO_ORIGIN);
        let a0 = b.param(t_js, NO_ORIGIN);
        let a1 = b.param(t_js, NO_ORIGIN);

        let mk_marker = |h: u64, section, args| OpKind::Call {
            callee: RCallee::Direct {
                item: mk_item(h),
                link_name: s_sym,
            },
            args,
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Host(HostPayload::Marker {
                section,
                def: mk_def(h),
                helpers: Vec::new(),
            }),
        };
        let mk_host = |h: u64, args| OpKind::Host {
            payload: HostPayload::Marker {
                section: s_invoke,
                def: mk_def(h),
                helpers: Vec::new(),
            },
            args,
        };
        let undef = b.op(e, mk_marker(2, s_undef, Vec::new()), t_js, NO_ORIGIN);
        // 1. Marker call with empty `SliceAddress { length: 0 }` + `undefined` receiver -> `f()`.
        let empty_slice = b.op(
            e,
            OpKind::Const(ConstTree::SliceAddress {
                address: 4,
                length: 0,
            }),
            t_ref_slice_js,
            NO_ORIGIN,
        );
        let _inv0 = b.op(
            e,
            mk_marker(3, s_invoke, vec![f_val, undef, empty_slice]),
            t_js,
            NO_ORIGIN,
        );
        // 2. Marker call with non-undefined `this` MUST keep `Reflect.apply`.
        let _inv_this = b.op(
            e,
            mk_marker(4, s_invoke, vec![f_val, this_val, empty_slice]),
            t_js,
            NO_ORIGIN,
        );
        // 3. `OpKind::Host` with 0-len and 2-len fixed array + `undefined` receiver -> `f()` / `f(a0, a1)`.
        let arr0 = b.op(e, OpKind::Const(ConstTree::Unit), t_arr0, NO_ORIGIN);
        let _host0 = b.op(e, mk_host(5, vec![f_val, undef, arr0]), t_js, NO_ORIGIN);
        let arr2 = b.op(
            e,
            OpKind::Aggregate {
                ty: t_arr2,
                variant: 0,
                active_field: None,
                fields: vec![a0, a1],
            },
            t_arr2,
            NO_ORIGIN,
        );
        let host2 = b.op(e, mk_host(6, vec![f_val, undef, arr2]), t_js, NO_ORIGIN);
        // 4. Marker call with 2-elem array coerced to `&[JsValue]` -> direct call without `Reflect.apply`.
        let ref_arr2 = b.op(
            e,
            OpKind::BorrowView {
                root: mires_jir_ssa::repr::Root::Value(arr2),
                path: Vec::new(),
                mutable: false,
            },
            t_ref_arr2,
            NO_ORIGIN,
        );
        let slice2 = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: ref_arr2,
                from: t_ref_arr2,
                to: t_ref_slice_js,
            },
            t_ref_slice_js,
            NO_ORIGIN,
        );
        let _inv2 = b.op(
            e,
            mk_marker(7, s_invoke, vec![f_val, undef, slice2]),
            t_js,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(host2)));
        let func = b.finish();
        let mut plan = Plan::default();
        plan.names.insert(f_val, "$v0".to_owned());
        plan.names.insert(this_val, "$v1".to_owned());
        plan.names.insert(a0, "$v2".to_owned());
        plan.names.insert(a1, "$v3".to_owned());
        plan.names.insert(undef, "$u".to_owned());
        plan.names.insert(empty_slice, "$e".to_owned());
        plan.names.insert(arr2, "$arr".to_owned());
        plan.names.insert(slice2, "$sl".to_owned());
        let opts = Opts::default();
        let summary = empty_summary();
        let mut cx = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig::default(),
        );

        let js_inv0 =
            jsast::expr_to_string(&lower_call(&mut cx, &func.blocks[e].plain_ops[2]).unwrap());
        assert_eq!(js_inv0, "$v0()");
        let js_inv_this =
            jsast::expr_to_string(&lower_call(&mut cx, &func.blocks[e].plain_ops[3]).unwrap());
        assert!(
            js_inv_this.contains("Reflect.apply"),
            "non-undefined receiver must preserve Reflect.apply: {js_inv_this}"
        );
        let js_host0 =
            jsast::expr_to_string(&lower_host(&mut cx, &func.blocks[e].plain_ops[5]).unwrap());
        assert_eq!(js_host0, "$v0()");
        let js_host2 =
            jsast::expr_to_string(&lower_host(&mut cx, &func.blocks[e].plain_ops[7]).unwrap());
        assert!(
            !js_host2.contains("Reflect.apply") && js_host2.starts_with("$v0("),
            "2-arg fixed array invoke with undefined receiver must emit direct call: {js_host2}"
        );
        let js_inv2 =
            jsast::expr_to_string(&lower_call(&mut cx, &func.blocks[e].plain_ops[10]).unwrap());
        assert!(
            !js_inv2.contains("Reflect.apply") && js_inv2.starts_with("$v0("),
            "2-arg fixed slice invoke with undefined receiver must emit direct call: {js_inv2}"
        );

        // Detach check: member/index/eval callee must emit `(0, callee)()`.
        assert_eq!(
            jsast::expr_to_string(&direct_invoke_expr(
                jsast::member(jsast::id("obj"), "fn"),
                Vec::new()
            )),
            "(0, obj.fn)()"
        );
        assert_eq!(
            jsast::expr_to_string(&direct_invoke_expr(jsast::id("eval"), vec![jsast::id("s")])),
            "(0, eval)(s)"
        );
    }

    #[test]
    fn host_codec_ascii_bypass_bstr_out_cse_is_string_dom_and_well_formed_elision() {
        let mut interns = Interns::default();
        let t_str = TypeId(1);
        let t_ref_str = TypeId(2);
        let t_js = TypeId(3);
        let t_bool = TypeId(4);
        interns.intern_type(type_desc(t_str, TypeKind::Str, false, false));
        interns.intern_type(type_desc(
            t_ref_str,
            TypeKind::Reference {
                mutable: false,
                pointee: t_str,
            },
            false,
            false,
        ));
        interns.intern_type(type_desc(
            t_js,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            false,
            false,
        ));
        interns.intern_type(type_desc(t_bool, TypeKind::Bool, false, false));

        let s_prop_get = interns.intern_str("mires.host.propget");
        let s_ext_link = interns.intern_str("ext_call");
        let b_js_foo = interns.intern_bytes(b"3.c-.-.0,3.foo");
        let s_is_str = interns.intern_str("mires.host.isstring");
        let s_is_num = interns.intern_str("mires.host.isnumber");
        let s_ascii = interns.intern_str("field_name");
        let s_utf8 = interns.intern_str("caf\u{00e9}");
        let b_btoa = interns.intern_bytes(b"3.c-.-.0,4.btoa");
        let b_obj_keys = interns.intern_bytes(b"3.c-.-.0,11.Object.keys");

        let mk_marker =
            |n: u64, section: mires_object::jir::StrId, args: Vec<ValueId>| OpKind::Call {
                callee: mires_jir_ssa::repr::RCallee::Direct {
                    item: item(n),
                    link_name: section,
                },
                args,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section,
                    def: def(n),
                    helpers: Vec::new(),
                }),
                track_caller: CallerLocation::None,
            };
        let mk_extern =
            |n: u64, bytes: mires_object::jir::BytesId, args: Vec<ValueId>| OpKind::Call {
                callee: mires_jir_ssa::repr::RCallee::Direct {
                    item: item(n),
                    link_name: s_ext_link,
                },
                args,
                semantic: CallSemantic::Host(HostPayload::Extern(bytes)),
                track_caller: CallerLocation::None,
            };

        let mut b = FuncBuilder::new(
            item(100),
            Signature {
                arguments: vec![t_js, t_ref_str],
                result: t_js,
                abi: AbiSignature::default(),
            },
        );
        let b0 = FuncBuilder::ENTRY;
        let b_str = b.block();
        let b_not_str = b.block();
        let obj = b.param(t_js, NO_ORIGIN);
        let dyn_key = b.param(t_ref_str, NO_ORIGIN);

        // Static ASCII vs non-ASCII `&str` literals.
        let lit_ascii = b.op(
            b0,
            OpKind::Const(mires_object::jir::semantic::ConstTree::Str(s_ascii)),
            t_ref_str,
            NO_ORIGIN,
        );
        let lit_utf8 = b.op(
            b0,
            OpKind::Const(mires_object::jir::semantic::ConstTree::Str(s_utf8)),
            t_ref_str,
            NO_ORIGIN,
        );
        let get_ascii = b.op(b0, mk_extern(1, b_js_foo, vec![lit_ascii]), t_js, NO_ORIGIN);
        let get_utf8 = b.op(b0, mk_extern(2, b_js_foo, vec![lit_utf8]), t_js, NO_ORIGIN);
        // Repeated `bstr_out(dyn_key)` in the same block -> CSE into `$bo*`.
        let get_dyn1 = b.op(
            b0,
            mk_marker(3, s_prop_get, vec![obj, dyn_key]),
            t_js,
            NO_ORIGIN,
        );
        let get_dyn2 = b.op(
            b0,
            mk_marker(4, s_prop_get, vec![obj, dyn_key]),
            t_js,
            NO_ORIGIN,
        );
        // Well-formed producer (`btoa`) vs arbitrary `Object.keys(obj)`.
        let btoa_res = b.op(b0, mk_extern(5, b_btoa, vec![obj]), t_js, NO_ORIGIN);
        let keys_unknown = b.op(b0, mk_extern(6, b_obj_keys, vec![obj]), t_js, NO_ORIGIN);

        let is_s = b.op(b0, mk_marker(7, s_is_str, vec![obj]), t_bool, NO_ORIGIN);
        b.terminate(
            b0,
            RTerm::Switch {
                scrut: is_s,
                scrut_ty: t_bool,
                cases: vec![mires_jir_ssa::repr::SwitchCase::bare(1, b_str)],
                default: mires_jir_ssa::repr::BlockTarget::bare(b_not_str),
            },
        );

        let dom_is_str_true = b.op(b_str, mk_marker(8, s_is_str, vec![obj]), t_bool, NO_ORIGIN);
        let dom_is_num_false = b.op(b_str, mk_marker(9, s_is_num, vec![obj]), t_bool, NO_ORIGIN);
        b.terminate(b_str, RTerm::Return(Some(get_dyn2)));

        let dom_is_str_false = b.op(
            b_not_str,
            mk_marker(10, s_is_str, vec![obj]),
            t_bool,
            NO_ORIGIN,
        );
        b.terminate(b_not_str, RTerm::Return(Some(get_dyn1)));

        let func = b.finish();
        let mut plan = Plan::default();
        plan.names.insert(obj, "obj".to_owned());
        plan.names.insert(dyn_key, "k".to_owned());
        plan.names.insert(lit_ascii, "la".to_owned());
        plan.names.insert(lit_utf8, "lu".to_owned());
        plan.names.insert(get_ascii, "ga".to_owned());
        plan.names.insert(get_utf8, "gu".to_owned());
        plan.names.insert(get_dyn1, "gd1".to_owned());
        plan.names.insert(get_dyn2, "gd2".to_owned());
        plan.names.insert(btoa_res, "br".to_owned());
        plan.names.insert(keys_unknown, "ku".to_owned());
        plan.names.insert(is_s, "is_s".to_owned());
        plan.names.insert(dom_is_str_true, "dst".to_owned());
        plan.names.insert(dom_is_num_false, "dnf".to_owned());
        plan.names.insert(dom_is_str_false, "dsf".to_owned());

        let opts = Opts::default().with_optimized();
        let summary = empty_summary();
        let mut cx = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig::default(),
        );

        // 1. Static ASCII bypass vs non-ASCII `bstr_out`.
        cx.state.cur_op_loc = Some((b0, 2));
        let js_ascii =
            jsast::expr_to_string(&lower_call(&mut cx, &func.blocks[b0].plain_ops[2]).unwrap());
        assert!(
            !js_ascii.contains("bstr_out"),
            "static ASCII &str literal must bypass bstr_out: {js_ascii}"
        );
        cx.state.cur_op_loc = Some((b0, 3));
        let js_utf8 =
            jsast::expr_to_string(&lower_call(&mut cx, &func.blocks[b0].plain_ops[3]).unwrap());
        assert!(
            js_utf8.contains("bstr_out"),
            "non-ASCII &str literal must keep bstr_out: {js_utf8}"
        );

        // 2. CSE repeated `bstr_out(dyn_key)`: first binds `$bo*`, second reuses `$bo*`.
        cx.state.cur_op_loc = Some((b0, 4));
        let js_d1 =
            jsast::expr_to_string(&lower_call(&mut cx, &func.blocks[b0].plain_ops[4]).unwrap());
        cx.state.cur_op_loc = Some((b0, 5));
        let js_d2 =
            jsast::expr_to_string(&lower_call(&mut cx, &func.blocks[b0].plain_ops[5]).unwrap());
        assert!(
            js_d1.contains("bstr_out") && js_d1.contains("$bo"),
            "first bstr_out(dyn_key) must populate CSE temp: {js_d1}"
        );
        assert!(
            !js_d2.contains("bstr_out") && js_d2.contains("$bo"),
            "second bstr_out(dyn_key) must reuse CSE temp without calling bstr_out: {js_d2}"
        );

        // 3. `btoa` produces guaranteed ASCII (`StrGuarantee::Ascii`); arbitrary `Object.keys(obj)`
        // fails closed (`StrGuarantee::None`, because JS object keys can hold lone surrogates).
        assert_eq!(value_str_guarantee(&cx, btoa_res), StrGuarantee::Ascii);
        assert_eq!(
            object_keys_array_guarantee(&cx, keys_unknown),
            StrGuarantee::None
        );

        // 4. Dominated `IsString` folding & mutually exclusive `IsNumber` folding.
        cx.state.cur_op_loc = Some((b_str, 0));
        let js_dom_true =
            jsast::expr_to_string(&lower_call(&mut cx, &func.blocks[b_str].plain_ops[0]).unwrap());
        assert_eq!(js_dom_true, "true");
        cx.state.cur_op_loc = Some((b_str, 1));
        let js_dom_num =
            jsast::expr_to_string(&lower_call(&mut cx, &func.blocks[b_str].plain_ops[1]).unwrap());
        assert_eq!(js_dom_num, "false");
        cx.state.cur_op_loc = Some((b_not_str, 0));
        let js_dom_false = jsast::expr_to_string(
            &lower_call(&mut cx, &func.blocks[b_not_str].plain_ops[0]).unwrap(),
        );
        assert_eq!(js_dom_false, "false");
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests cross-block bstr_out CSE across inlined host::get -> inlined Reflect.has in Switch -> dominated host::set, shared &String as_str, and fail-closed on inlined CellLoad"
    )]
    fn bstr_out_cse_cross_block_inlined_producers_and_shared_string_ref() {
        let mut interns = Interns::default();
        let sized = |s: u64, a: u64| LayoutFacts::sized(s, std::num::NonZeroU64::new(a).unwrap());
        let t_unit = TypeId(1);
        let t_bool = TypeId(2);
        let t_js = TypeId(3);
        let t_str = TypeId(4);
        let t_ref_str = TypeId(5);
        let t_string = TypeId(6);
        let t_ref_string = TypeId(7);
        let sym_string = interns.intern_str("String");
        interns.intern_type(type_desc(t_unit, TypeKind::Tuple(Vec::new()), false, false));
        interns.intern_type(type_desc(t_bool, TypeKind::Bool, false, false));
        interns.intern_type(type_desc(
            t_js,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            false,
            false,
        ));
        interns.intern_type(type_desc(t_str, TypeKind::Str, false, false));
        let mut ref_str_desc = type_desc(
            t_ref_str,
            TypeKind::Reference {
                mutable: false,
                pointee: t_str,
            },
            false,
            false,
        );
        ref_str_desc.js.shape =
            mires_object::jir::types::JsShape::Pointer(mires_object::jir::types::PointerForm::Str);
        interns.intern_type(ref_str_desc);
        interns.intern_type(TypeDescriptor {
            id: t_string,
            name: Some(sym_string),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 6,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: sym_string,
                    fields: mires_object::index_vec::IndexVec::new(),
                    meta: mires_object::jir::types::StructMeta {
                        candidate: mires_object::jir::types::StructCandidate::String,
                        ..mires_object::jir::types::StructMeta::default()
                    },
                },
            },
            layout: sized(24, 8),
            js: JsFacts {
                is_indirect: true,
                is_freeze: true,
                ..JsFacts::plain(t_string)
            },
        });
        interns.intern_type(type_desc(
            t_ref_string,
            TypeKind::Reference {
                mutable: false,
                pointee: t_string,
            },
            false,
            false,
        ));

        let s_prop_get = interns.intern_str(HostIntrinsic::PropGet.section_name());
        let s_prop_set = interns.intern_str(HostIntrinsic::PropSet.section_name());
        let s_ext_link = interns.intern_str("ext_reflect_has");
        let b_reflect_has = interns.intern_bytes(b"3.c-.-.0,11.Reflect.has");
        let s_as_str = interns.intern_str("String::as_str");
        let s_sink = interns.intern_str("sink");

        let mk_marker =
            |h: u64, section: mires_object::jir::StrId, args: Vec<ValueId>| OpKind::Call {
                callee: RCallee::Direct {
                    item: item(h),
                    link_name: section,
                },
                args,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section,
                    def: def(h),
                    helpers: Vec::new(),
                }),
                track_caller: CallerLocation::None,
            };
        let mk_extern =
            |h: u64, bytes: mires_object::jir::BytesId, args: Vec<ValueId>| OpKind::Call {
                callee: RCallee::Direct {
                    item: item(h),
                    link_name: s_ext_link,
                },
                args,
                semantic: CallSemantic::Host(HostPayload::Extern(bytes)),
                track_caller: CallerLocation::None,
            };

        // Pattern matching object parsing:
        //   b0:
        //     val = PropGet(input, key)        [inlined into ordinary call sink(val)]
        //     sink(val)
        //     has = Reflect.has(input, key)    [inlined into Switch scrutinee!]
        //     switch has { 1 -> b_then, _ -> b_else }
        //   b_then:
        //     PropSet(out, key, val_param)
        //     s1 = String::as_str(str_ref)     [inlined into PropGet]
        //     g1 = PropGet(out, s1)
        //     s2 = String::as_str(str_ref)     [inlined into PropSet]
        //     PropSet(out, s2, g1)
        //     return g1
        //   b_else:
        //     return out
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 90,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_js, t_js, t_ref_str, t_ref_string],
                result: t_js,
                abi: AbiSignature {
                    parameters: 4,
                    ..AbiSignature::default()
                },
            },
        );
        let b0 = FuncBuilder::ENTRY;
        let b_then = b.block();
        let b_else = b.block();
        let input = b.param(t_js, NO_ORIGIN);
        let out = b.param(t_js, NO_ORIGIN);
        let key = b.param(t_ref_str, NO_ORIGIN);
        let str_ref = b.param(t_ref_string, NO_ORIGIN);

        let get_inlined = b.op(
            b0,
            mk_marker(1, s_prop_get, vec![input, key]),
            t_js,
            NO_ORIGIN,
        );
        b.effect(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 2,
                            local_hash: 2,
                        },
                        instantiation: 0,
                    },
                    link_name: s_sink,
                },
                args: vec![get_inlined],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            NO_ORIGIN,
        );
        let has_inlined = b.op(
            b0,
            mk_extern(3, b_reflect_has, vec![input, key]),
            t_bool,
            NO_ORIGIN,
        );
        b.terminate(
            b0,
            RTerm::Switch {
                scrut: has_inlined,
                scrut_ty: t_bool,
                cases: vec![mires_jir_ssa::repr::SwitchCase::bare(1, b_then)],
                default: mires_jir_ssa::repr::BlockTarget::bare(b_else),
            },
        );

        b.effect(
            b_then,
            mk_marker(4, s_prop_set, vec![out, key, input]),
            NO_ORIGIN,
        );
        let s1 = b.op(
            b_then,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 2,
                            local_hash: 5,
                        },
                        instantiation: 0,
                    },
                    link_name: s_as_str,
                },
                args: vec![str_ref],
                semantic: CallSemantic::Standard(StandardOperation::StringAsStr),
                track_caller: CallerLocation::None,
            },
            t_ref_str,
            NO_ORIGIN,
        );
        let g1 = b.op(
            b_then,
            mk_marker(6, s_prop_get, vec![out, s1]),
            t_js,
            NO_ORIGIN,
        );
        let s2 = b.op(
            b_then,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 2,
                            local_hash: 7,
                        },
                        instantiation: 0,
                    },
                    link_name: s_as_str,
                },
                args: vec![str_ref],
                semantic: CallSemantic::Standard(StandardOperation::StringAsStr),
                track_caller: CallerLocation::None,
            },
            t_ref_str,
            NO_ORIGIN,
        );
        b.effect(
            b_then,
            mk_marker(8, s_prop_set, vec![out, s2, g1]),
            NO_ORIGIN,
        );
        b.terminate(b_then, RTerm::Return(Some(g1)));

        b.terminate(b_else, RTerm::Return(Some(out)));

        let func = b.finish();
        let body =
            mires_object::jir::semantic::Body::Function(mires_object::jir::semantic::FnBody {
                item: func.item,
                locals: mires_object::index_vec::IndexVec::new(),
                blocks: mires_object::index_vec::IndexVec::new(),
                semantic: mires_object::jir::semantic::BodySemantic::Ordinary,
                signature: func.sig.clone(),
            });
        let js_name = crate::item::JsName::new("obj_parse_cse".to_owned());
        let summary = crate::jir::summary::ItemSummary::synthetic_available(js_name.clone(), None);
        let opts = Opts::default()
            .with_optimizer(crate::opts::OptimizerConfig::on())
            .with_profile(Some(crate::opts::Profile::ReleaseSpeed));
        let items = ItemIndex::new();
        let vtables = crate::lower::js::unsize::VtableIndex::new();
        let heap = crate::analysis::heap::HeapPlan::default().with_native_string(true);
        let plans = crate::lower::WholeProgramPlans {
            items: &items,
            drop_glue: EMPTY_DROP_GLUE,
            vtables: &vtables,
            heap: &heap,
            track_panic_unwind: false,
            ..crate::lower::WholeProgramPlans::default()
        };
        let input_l = crate::lower::LowerInput {
            name: &js_name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            interns: &interns,
            table: &interns.types,
            opts: &opts,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::Bytes,
            origin_object: None,
            plans: &plans,
            ascii: None,
        };
        let verified = func
            .into_verified::<crate::jir::repr::AnyStage>(input_l.table)
            .expect("valid func");
        let js = jsast::stmt_to_string(
            &crate::lower::lower_func_probe(&input_l, &verified)
                .expect("lower")
                .decl,
        );
        // `key` is used 3x across inlined `PropGet`, inlined `Reflect.has` (in Switch), and
        // dominated `PropSet`; `str_ref` is used 2x via `String::as_str`. Total `bstr_out` calls
        // MUST be 2 (one for `key`, one for `str_ref`), NOT 5!
        assert_eq!(
            js.matches("bstr_out").count(),
            2,
            "expected exactly 2 bstr_out calls (1 for key across 3 inlined/cross-block uses, 1 for &String across 2 uses):\n{js}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests slice-element RcDeref bstr_out CSE with !Freeze sibling and fail-closed on UnsafeCell/&mut"
    )]
    fn bstr_out_cse_dedups_slice_elem_rc_deref_with_non_freeze_sibling_and_fails_closed() {
        use mires_jir_ssa::repr::{Proj, Root};
        use mires_object::jir::types::{
            AdtKind, FieldDescriptor, FieldKey, HeapAllocator, IntWidth, NominalAbi,
            PinnedBoundary, PointerForm, StructCandidate, StructMeta,
        };

        let mut interns = Interns::new();
        let s_prop_get = interns.intern_str("mires.host.propget");
        let s_prop_set = interns.intern_str("mires.host.propset");
        let s_rc_deref = interns.intern_str("alloc$rc$Rc$deref");
        let s_unsafe_cell = interns.intern_str("UnsafeCell");
        let s_val = interns.intern_str("value");
        let s_rc_name = interns.intern_str("Rc");

        let t_u32 = TypeId(10);
        let t_str = TypeId(11);
        let t_ref_str = TypeId(12);
        let t_js = TypeId(13);
        let t_cell = TypeId(14);
        let t_rc_str = TypeId(15);
        let t_ref_rc_str = TypeId(16);
        let t_tuple = TypeId(17);
        let t_ref_tuple = TypeId(18);
        let t_slice_tuple = TypeId(19);
        let t_ref_slice = TypeId(20);
        let t_mut_slice = TypeId(21);
        let t_uc_rc = TypeId(22);
        let t_ref_uc_rc = TypeId(23);

        let mut d_u32 = type_desc(
            t_u32,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            false,
            false,
        );
        d_u32.js.is_freeze = true;
        interns.intern_type(d_u32);

        let mut d_str = type_desc(t_str, TypeKind::Str, true, false);
        d_str.layout = LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap());
        d_str.js.is_freeze = true;
        interns.intern_type(d_str);

        let mut d_ref_str = type_desc(
            t_ref_str,
            TypeKind::Reference {
                pointee: t_str,
                mutable: false,
            },
            false,
            false,
        );
        d_ref_str.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Str);
        d_ref_str.js.is_freeze = true;
        interns.intern_type(d_ref_str);

        let mut d_js = type_desc(
            t_js,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            false,
            false,
        );
        d_js.js.is_freeze = true;
        interns.intern_type(d_js);

        // `!Freeze` sibling type (interior mutability).
        let mut d_cell = type_desc(
            t_cell,
            TypeKind::Adt {
                def: def(50),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_unsafe_cell,
                    fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_val),
                        ty: t_u32,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            true,
            false,
        );
        d_cell.js.is_freeze = false;
        interns.intern_type(d_cell);

        // `Rc<str>` is `Freeze` (`NonNull<RcBox<str>>`).
        let mut d_rc = type_desc(
            t_rc_str,
            TypeKind::Adt {
                def: def(51),
                args: vec![t_str],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc_name,
                    fields: mires_object::index_vec::IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Rc(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            false,
            false,
        );
        d_rc.js.is_freeze = true;
        interns.intern_type(d_rc);

        let mut d_ref_rc = type_desc(
            t_ref_rc_str,
            TypeKind::Reference {
                pointee: t_rc_str,
                mutable: false,
            },
            false,
            false,
        );
        d_ref_rc.js.is_freeze = true;
        interns.intern_type(d_ref_rc);

        // `(Rc<str>, UnsafeCell<u32>)`: whole tuple is `!Freeze`, field 0 (`Rc<str>`) IS `Freeze`.
        let mut d_tuple = type_desc(
            t_tuple,
            TypeKind::Tuple(vec![t_rc_str, t_cell]),
            true,
            false,
        );
        d_tuple.js.is_freeze = false;
        interns.intern_type(d_tuple);

        let mut d_ref_tuple = type_desc(
            t_ref_tuple,
            TypeKind::Reference {
                pointee: t_tuple,
                mutable: false,
            },
            false,
            false,
        );
        d_ref_tuple.js.is_freeze = true;
        interns.intern_type(d_ref_tuple);

        let mut d_slice = type_desc(t_slice_tuple, TypeKind::Slice(t_tuple), true, false);
        d_slice.layout = LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(4).unwrap());
        d_slice.js.is_freeze = false;
        interns.intern_type(d_slice);

        let mut d_ref_slice = type_desc(
            t_ref_slice,
            TypeKind::Reference {
                pointee: t_slice_tuple,
                mutable: false,
            },
            false,
            false,
        );
        d_ref_slice.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
        d_ref_slice.js.is_freeze = true;
        interns.intern_type(d_ref_slice);

        let mut d_mut_slice = type_desc(
            t_mut_slice,
            TypeKind::Reference {
                pointee: t_slice_tuple,
                mutable: true,
            },
            false,
            false,
        );
        d_mut_slice.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
        d_mut_slice.js.is_freeze = true;
        interns.intern_type(d_mut_slice);

        // `UnsafeCell<Rc<str>>` (transparent + named `UnsafeCell`, `!Freeze`): MUST fail closed!
        let mut d_uc_rc = type_desc(
            t_uc_rc,
            TypeKind::Adt {
                def: def(52),
                args: vec![t_rc_str],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_unsafe_cell,
                    fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_val),
                        ty: t_rc_str,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            false,
            false,
        );
        d_uc_rc.js.is_freeze = false;
        d_uc_rc.js.transparent = Some(mires_object::jir::types::TransparentField {
            field: mires_object::jir::types::FieldIdx(0),
            ty: t_rc_str,
        });
        interns.intern_type(d_uc_rc);
        let mut d_ref_uc_rc = type_desc(
            t_ref_uc_rc,
            TypeKind::Reference {
                pointee: t_uc_rc,
                mutable: false,
            },
            false,
            false,
        );
        d_ref_uc_rc.js.is_freeze = true;
        interns.intern_type(d_ref_uc_rc);

        // 1. Positive: `&[(Rc<str>, UnsafeCell<u32>)]` -> inlined `BorrowView([Deref, Index(idx)])`
        //    -> two separate `BorrowView([Deref, Field(0)])` + `RcDeref` calls MUST share ONE `BstrOutKey`!
        let mut b = FuncBuilder::new(
            item(901),
            Signature {
                arguments: vec![t_ref_slice, t_u32, t_js, t_mut_slice, t_ref_uc_rc],
                result: t_js,
                abi: AbiSignature {
                    parameters: 5,
                    ..AbiSignature::default()
                },
            },
        );
        let p_slice = b.param(t_ref_slice, NO_ORIGIN);
        let p_idx = b.param(t_u32, NO_ORIGIN);
        let p_obj = b.param(t_js, NO_ORIGIN);
        let p_mut_slice = b.param(t_mut_slice, NO_ORIGIN);
        let p_uc = b.param(t_ref_uc_rc, NO_ORIGIN);
        let e = FuncBuilder::ENTRY;

        let mk_rc_deref = |arg: ValueId| OpKind::Call {
            callee: RCallee::Direct {
                item: item(902),
                link_name: s_rc_deref,
            },
            args: vec![arg],
            semantic: CallSemantic::Standard(StandardOperation::RcDeref),
            track_caller: CallerLocation::None,
        };
        let elem_ref = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(p_slice),
                path: vec![Proj::Deref, Proj::Index(p_idx)],
                mutable: false,
            },
            t_ref_tuple,
            NO_ORIGIN,
        );
        let f0_a = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(elem_ref),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: t_rc_str,
                    },
                ],
                mutable: false,
            },
            t_ref_rc_str,
            NO_ORIGIN,
        );
        let k_a = b.op(e, mk_rc_deref(f0_a), t_ref_str, NO_ORIGIN);
        let f0_b = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(elem_ref),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: t_rc_str,
                    },
                ],
                mutable: false,
            },
            t_ref_rc_str,
            NO_ORIGIN,
        );
        let k_b = b.op(e, mk_rc_deref(f0_b), t_ref_str, NO_ORIGIN);

        // Negative 1: `&mut [(Rc<str>, UnsafeCell<u32>)]` -> MUST NOT share a slice-elem key.
        let mut_elem = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(p_mut_slice),
                path: vec![Proj::Deref, Proj::Index(p_idx)],
                mutable: false,
            },
            t_ref_tuple,
            NO_ORIGIN,
        );
        let mut_f0 = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(mut_elem),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: t_rc_str,
                    },
                ],
                mutable: false,
            },
            t_ref_rc_str,
            NO_ORIGIN,
        );
        let k_mut = b.op(e, mk_rc_deref(mut_f0), t_ref_str, NO_ORIGIN);

        // Negative 2: `&UnsafeCell<Rc<str>>` field 0 -> MUST fail closed (`None` when inlined).
        let uc_f0 = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(p_uc),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: t_rc_str,
                    },
                ],
                mutable: false,
            },
            t_ref_rc_str,
            NO_ORIGIN,
        );
        let k_uc = b.op(e, mk_rc_deref(uc_f0), t_ref_str, NO_ORIGIN);

        let g = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(903),
                    link_name: s_prop_get,
                },
                args: vec![p_obj, k_a],
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section: s_prop_get,
                    def: def(903),
                    helpers: Vec::new(),
                }),
                track_caller: CallerLocation::None,
            },
            t_js,
            NO_ORIGIN,
        );
        b.effect(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(904),
                    link_name: s_prop_set,
                },
                args: vec![p_obj, k_b, g],
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section: s_prop_set,
                    def: def(904),
                    helpers: Vec::new(),
                }),
                track_caller: CallerLocation::None,
            },
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(g)));
        let func = b.finish();

        let mut plan = Plan::default();
        plan.inline.insert(elem_ref);
        plan.inline.insert(f0_a);
        plan.inline.insert(f0_b);
        plan.inline.insert(mut_elem);
        plan.inline.insert(mut_f0);
        plan.inline.insert(k_mut);
        plan.inline.insert(uc_f0);
        plan.inline.insert(k_uc);
        let opts = Opts::default().with_optimized();
        let summary = empty_summary();
        let plans = crate::lower::WholeProgramPlans::default();
        let cx = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &plans,
                str_repr: crate::lower::StrWireRepr::Bytes,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        let key_a = canonical_bstr_out_key(&cx, k_a);
        let key_b = canonical_bstr_out_key(&cx, k_b);
        assert_eq!(
            key_a,
            Some(BstrOutKey::SharedSliceElemStr {
                slice_base: p_slice,
                index: p_idx,
                field: Some(0),
                kind: BstrOutDerefKind::RcStrDeref,
            })
        );
        assert_eq!(
            key_a, key_b,
            "both RcDeref reads of slice[idx].0 must share one BstrOutKey"
        );
        assert_eq!(
            canonical_bstr_out_key(&cx, k_mut),
            None,
            "&mut [T] slice must fail closed for bstr_out CSE"
        );
        assert_eq!(
            canonical_bstr_out_key(&cx, k_uc),
            None,
            "UnsafeCell<Rc<str>> field must fail closed for bstr_out CSE"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests value-sensitive needs_observable_drop_val for local Unsize Box<dyn FnOnce> and fail-closed negatives"
    )]
    fn value_sensitive_drop_elides_local_unsize_box_dyn_fn_once_and_fails_closed() {
        use mires_object::jir::types::{
            AdtKind, EnumMeta, FieldDescriptor, FieldKey, HeapAllocator, NominalAbi,
            PinnedBoundary, StructCandidate, StructMeta, VariantDescriptor,
        };

        let mut interns = Interns::new();
        let s_box = interns.intern_str("Box");
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_f0 = interns.intern_str("_0");
        let s_refcell = interns.intern_str("RefCell");
        let s_box_new = interns.intern_str("alloc$boxed$Box$new");

        let fn_once_def = def(700);
        let t_u32 = TypeId(10);
        let t_noop_cl = TypeId(11);
        let t_drop_cl = TypeId(12);
        let t_dyn_fn = TypeId(13);
        let t_box_noop = TypeId(14);
        let t_box_drop = TypeId(15);
        let t_box_dyn = TypeId(16);
        let t_opt_box_dyn = TypeId(17);
        let t_wrapper_cl = TypeId(18);
        let t_refcell_opt = TypeId(19);
        let t_refcell_cl = TypeId(20);

        let mut d_u32 = type_desc(
            t_u32,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            false,
            false,
        );
        d_u32.js.is_freeze = true;
        interns.intern_type(d_u32);

        let mut d_noop_cl = type_desc(
            t_noop_cl,
            TypeKind::Closure {
                def: def(701),
                upvars: vec![t_u32],
                fn_pointer_shim: None,
            },
            true,
            false,
        );
        d_noop_cl.js.is_freeze = true;
        interns.intern_type(d_noop_cl);

        // Concrete closure with custom `impl Drop` (`has_own_drop() == true`).
        let mut d_drop_cl = type_desc(
            t_drop_cl,
            TypeKind::Closure {
                def: def(702),
                upvars: vec![t_u32],
                fn_pointer_shim: None,
            },
            true,
            true,
        );
        d_drop_cl.layout.drop = mires_object::jir::types::DropKind::Own;
        d_drop_cl.js.is_freeze = true;
        interns.intern_type(d_drop_cl);

        let mut d_dyn = type_desc(
            t_dyn_fn,
            TypeKind::Dynamic {
                principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    fn_once_def,
                )),
                auto: Vec::new(),
            },
            true,
            true,
        );
        d_dyn.layout = LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap());
        d_dyn.layout.drop = mires_object::jir::types::DropKind::Structural;
        d_dyn.js.is_freeze = true;
        interns.intern_type(d_dyn);

        let mk_box = |id: TypeId, pointee: TypeId, d_num: u64, needs_drop: bool| {
            let mut d = type_desc(
                id,
                TypeKind::Adt {
                    def: def(d_num),
                    args: vec![pointee],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_box,
                        fields: mires_object::index_vec::IndexVec::new(),
                        meta: StructMeta {
                            candidate: StructCandidate::Box(HeapAllocator::Global),
                            ..StructMeta::default()
                        },
                    },
                },
                false,
                needs_drop,
            );
            d.js.is_freeze = true;
            d
        };
        interns.intern_type(mk_box(t_box_noop, t_noop_cl, 710, true));
        interns.intern_type(mk_box(t_box_drop, t_drop_cl, 711, true));
        interns.intern_type(mk_box(t_box_dyn, t_dyn_fn, 712, true));

        let mut d_opt = type_desc(
            t_opt_box_dyn,
            TypeKind::Adt {
                def: def(713),
                args: vec![t_box_dyn],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: mires_object::index_vec::IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_none,
                            logical_discr: 0,
                            fields: mires_object::index_vec::IndexVec::new(),
                        },
                        VariantDescriptor {
                            name: s_some,
                            logical_discr: 1,
                            fields: mires_object::index_vec::IndexVec::from(vec![
                                FieldDescriptor {
                                    key: FieldKey::Name(s_f0),
                                    ty: t_box_dyn,
                                    offset: 0,
                                },
                            ]),
                        },
                    ]),
                    tag_layout: mires_object::jir::types::EnumTagLayout::Direct(
                        mires_object::jir::types::IntWidth::W8,
                    ),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            true,
            true,
        );
        d_opt.js.is_freeze = true;
        interns.intern_type(d_opt);

        let mut d_wrap = type_desc(
            t_wrapper_cl,
            TypeKind::Closure {
                def: def(714),
                upvars: vec![t_opt_box_dyn],
                fn_pointer_shim: None,
            },
            true,
            true,
        );
        d_wrap.js.is_freeze = true;
        interns.intern_type(d_wrap);

        // `!Freeze` RefCell wrapping `Option<Box<dyn FnOnce()>>`.
        let mut d_rcell = type_desc(
            t_refcell_opt,
            TypeKind::Adt {
                def: def(715),
                args: vec![t_opt_box_dyn],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_refcell,
                    fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: t_opt_box_dyn,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        candidate: StructCandidate::RefCell,
                        ..StructMeta::default()
                    },
                },
            },
            true,
            true,
        );
        d_rcell.js.is_freeze = false;
        interns.intern_type(d_rcell);

        let mut d_rcell_cl = type_desc(
            t_refcell_cl,
            TypeKind::Closure {
                def: def(716),
                upvars: vec![t_refcell_opt],
                fn_pointer_shim: None,
            },
            true,
            true,
        );
        d_rcell_cl.js.is_freeze = false;
        interns.intern_type(d_rcell_cl);

        let mut b = FuncBuilder::new(
            item(950),
            Signature {
                arguments: vec![t_u32, t_box_dyn],
                result: t_u32,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let p_x = b.param(t_u32, NO_ORIGIN);
        let p_param_dyn = b.param(t_box_dyn, NO_ORIGIN);
        let e = FuncBuilder::ENTRY;

        // 1. Drop-free concrete closure -> Box::new -> Unsize -> Some -> Closure env.
        let c_noop = b.op(
            e,
            OpKind::Aggregate {
                ty: t_noop_cl,
                variant: 0,
                active_field: None,
                fields: vec![p_x],
            },
            t_noop_cl,
            NO_ORIGIN,
        );
        let box_noop = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(951),
                    link_name: s_box_new,
                },
                args: vec![c_noop],
                semantic: CallSemantic::Standard(StandardOperation::BoxNew),
                track_caller: CallerLocation::None,
            },
            t_box_noop,
            NO_ORIGIN,
        );
        let unsized_noop = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: box_noop,
                from: t_box_noop,
                to: t_box_dyn,
            },
            t_box_dyn,
            NO_ORIGIN,
        );
        let some_noop = b.op(
            e,
            OpKind::Aggregate {
                ty: t_opt_box_dyn,
                variant: 1,
                active_field: None,
                fields: vec![unsized_noop],
            },
            t_opt_box_dyn,
            NO_ORIGIN,
        );
        let env_noop = b.op(
            e,
            OpKind::Aggregate {
                ty: t_wrapper_cl,
                variant: 0,
                active_field: None,
                fields: vec![some_noop],
            },
            t_wrapper_cl,
            NO_ORIGIN,
        );

        // 2. Droppable concrete closure -> Box::new -> Unsize -> Some -> Closure env (MUST keep drop!).
        let c_drop = b.op(
            e,
            OpKind::Aggregate {
                ty: t_drop_cl,
                variant: 0,
                active_field: None,
                fields: vec![p_x],
            },
            t_drop_cl,
            NO_ORIGIN,
        );
        let box_drop = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(952),
                    link_name: s_box_new,
                },
                args: vec![c_drop],
                semantic: CallSemantic::Standard(StandardOperation::BoxNew),
                track_caller: CallerLocation::None,
            },
            t_box_drop,
            NO_ORIGIN,
        );
        let unsized_drop = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: box_drop,
                from: t_box_drop,
                to: t_box_dyn,
            },
            t_box_dyn,
            NO_ORIGIN,
        );
        let some_drop = b.op(
            e,
            OpKind::Aggregate {
                ty: t_opt_box_dyn,
                variant: 1,
                active_field: None,
                fields: vec![unsized_drop],
            },
            t_opt_box_dyn,
            NO_ORIGIN,
        );
        let env_drop = b.op(
            e,
            OpKind::Aggregate {
                ty: t_wrapper_cl,
                variant: 0,
                active_field: None,
                fields: vec![some_drop],
            },
            t_wrapper_cl,
            NO_ORIGIN,
        );

        // 3. Non-local `Box<dyn FnOnce()>` param -> Some -> Closure env (MUST fail closed!).
        let some_param = b.op(
            e,
            OpKind::Aggregate {
                ty: t_opt_box_dyn,
                variant: 1,
                active_field: None,
                fields: vec![p_param_dyn],
            },
            t_opt_box_dyn,
            NO_ORIGIN,
        );
        let env_param = b.op(
            e,
            OpKind::Aggregate {
                ty: t_wrapper_cl,
                variant: 0,
                active_field: None,
                fields: vec![some_param],
            },
            t_wrapper_cl,
            NO_ORIGIN,
        );

        // 4. Local drop-free unsized box inside `!Freeze` `RefCell` (MUST fail closed!).
        let rcell_v = b.op(
            e,
            OpKind::Aggregate {
                ty: t_refcell_opt,
                variant: 0,
                active_field: None,
                fields: vec![some_noop],
            },
            t_refcell_opt,
            NO_ORIGIN,
        );
        let env_refcell = b.op(
            e,
            OpKind::Aggregate {
                ty: t_refcell_cl,
                variant: 0,
                active_field: None,
                fields: vec![rcell_v],
            },
            t_refcell_cl,
            NO_ORIGIN,
        );

        b.terminate(e, RTerm::Return(Some(p_x)));
        let func = b.finish();

        // HeapPlan has typed_heap enabled with no raw alloc reachable, and NO `fn_once_def` in
        // `noop_drop_dyn_principals` (simulating an unrelated droppable `dyn FnOnce()` elsewhere
        // in the program).
        let heap = crate::analysis::heap::HeapPlan::default()
            .with_typed_heap_mode(crate::analysis::heap::TypedHeapMode::Unregistered)
            .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::None);
        let plans = crate::lower::WholeProgramPlans {
            heap: &heap,
            ..crate::lower::WholeProgramPlans::default()
        };
        let plan = Plan::default();
        let opts = Opts::default().with_optimized();
        let summary = empty_summary();
        let cx = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &plans,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );

        // Type-based analysis conservatively says `true` (global CHA has droppable `dyn FnOnce`).
        assert!(needs_observable_drop(&cx, t_wrapper_cl));
        assert!(needs_observable_drop_val(&cx, t_wrapper_cl, None));

        // Value-sensitive analysis proves local drop-free Unsize needs NO drop!
        assert!(
            !needs_observable_drop_val(&cx, t_wrapper_cl, Some(env_noop)),
            "local Unsize of drop-free Box<Concrete> inside Freeze closure must elide FR.register"
        );
        // Fail-closed negatives:
        assert!(
            needs_observable_drop_val(&cx, t_wrapper_cl, Some(env_drop)),
            "local Unsize of droppable Box<Droppable> MUST keep drop"
        );
        assert!(
            needs_observable_drop_val(&cx, t_wrapper_cl, Some(env_param)),
            "non-local Box<dyn FnOnce()> param MUST fail closed and keep drop"
        );
        assert!(
            needs_observable_drop_val(&cx, t_refcell_cl, Some(env_refcell)),
            "!Freeze RefCell wrapping Box<dyn FnOnce()> MUST fail closed and keep drop"
        );

        // Fail-closed negative when general raw alloc is reachable (`Box` drop frees raw memory).
        let raw_heap = crate::analysis::heap::HeapPlan::default()
            .with_typed_heap_mode(crate::analysis::heap::TypedHeapMode::Unregistered)
            .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::General);
        let raw_plans = crate::lower::WholeProgramPlans {
            heap: &raw_heap,
            ..crate::lower::WholeProgramPlans::default()
        };
        let cx_raw = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &raw_plans,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        assert!(
            needs_observable_drop_val(&cx_raw, t_wrapper_cl, Some(env_noop)),
            "general raw-alloc reachability MUST fail closed and keep Box drop"
        );
    }

    #[test]
    fn dead_temp_object_assign_forwards_writes_and_fails_closed() {
        use mires_jir_ssa::repr::{BlockTarget, SwitchCase};

        let mut interns = Interns::new();
        let s_objlit = interns.intern_str("mires.host.objlit");
        let s_propset = interns.intern_str("mires.host.propset");
        let s_assign_sym = interns.intern_str("js_object_assign");
        let b_assign = interns.intern_bytes(b"3.c-.-.0,13.Object.assign");
        let s_k_cmdk = interns.intern_str("cmdk-item");
        let s_k_move = interns.intern_str("onPointerMove");
        let s_k_proto = interns.intern_str("__proto__");
        let s_v_empty = interns.intern_str("");
        let s_v_handler = interns.intern_str("fn_move");

        let t_js = TypeId(10);
        let t_bool = TypeId(11);
        let t_str = TypeId(12);
        let t_ref_str = TypeId(13);
        let t_unit = TypeId(14);
        interns.intern_type(type_desc(
            t_js,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            false,
            false,
        ));
        interns.intern_type(type_desc(t_bool, TypeKind::Bool, false, false));
        let mut d_str = type_desc(t_str, TypeKind::Str, true, false);
        d_str.layout = LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap());
        interns.intern_type(d_str);
        let mut d_rstr = type_desc(
            t_ref_str,
            TypeKind::Reference {
                pointee: t_str,
                mutable: false,
            },
            false,
            false,
        );
        d_rstr.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Str);
        interns.intern_type(d_rstr);
        let mut d_unit = type_desc(t_unit, TypeKind::Tuple(Vec::new()), false, false);
        d_unit.layout = LayoutFacts::zst();
        interns.intern_type(d_unit);

        let mk_host = |id: u64, section: mires_object::jir::interns::StrId, args: Vec<ValueId>| {
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(id),
                    link_name: section,
                },
                args,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section,
                    def: def(id),
                    helpers: Vec::new(),
                }),
                track_caller: CallerLocation::None,
            }
        };
        let mk_assign = |id: u64, target: ValueId, src: ValueId| OpKind::Call {
            callee: RCallee::Direct {
                item: item(id),
                link_name: s_assign_sym,
            },
            args: vec![target, src],
            semantic: CallSemantic::Host(HostPayload::Extern(b_assign)),
            track_caller: CallerLocation::None,
        };
        let mk_str = |s: mires_object::jir::interns::StrId| {
            OpKind::Const(ConstTree::Reference(Box::new(ConstTree::Str(s))))
        };

        let lower_case = |use_proto: bool, escape_tmp: bool, param_target: bool| -> String {
            let mut b = FuncBuilder::new(
                item(980),
                Signature {
                    arguments: vec![t_bool, t_js],
                    result: t_js,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let p_cond = b.param(t_bool, NO_ORIGIN);
            let p_ext_target = b.param(t_js, NO_ORIGIN);
            let bb0 = FuncBuilder::ENTRY;
            let bb1 = b.block();
            let bb2 = b.block();
            let bb3 = b.block();
            let v_val = b.block_param(bb3, t_ref_str, NO_ORIGIN);

            let target = if param_target {
                p_ext_target
            } else {
                let t = b.op(bb0, mk_host(981, s_objlit, Vec::new()), t_js, NO_ORIGIN);
                let tmp1 = b.op(bb0, mk_host(982, s_objlit, Vec::new()), t_js, NO_ORIGIN);
                let k1 = b.op(bb0, mk_str(s_k_cmdk), t_ref_str, NO_ORIGIN);
                let v1 = b.op(bb0, mk_str(s_v_empty), t_ref_str, NO_ORIGIN);
                b.effect(bb0, mk_host(983, s_propset, vec![tmp1, k1, v1]), NO_ORIGIN);
                b.effect(bb0, mk_assign(984, t, tmp1), NO_ORIGIN);
                t
            };
            b.terminate(
                bb0,
                RTerm::Switch {
                    scrut: p_cond,
                    scrut_ty: t_bool,
                    cases: vec![SwitchCase::bare(1, bb1)],
                    default: BlockTarget::bare(bb2),
                },
            );
            let s_yes = b.op(bb1, mk_str(s_v_handler), t_ref_str, NO_ORIGIN);
            b.terminate(
                bb1,
                RTerm::Goto(BlockTarget {
                    block: bb3,
                    args: vec![s_yes],
                }),
            );
            let s_no = b.op(bb2, mk_str(s_v_empty), t_ref_str, NO_ORIGIN);
            b.terminate(
                bb2,
                RTerm::Goto(BlockTarget {
                    block: bb3,
                    args: vec![s_no],
                }),
            );

            // In `bb3` (dominated by `bb0`): build second temp object and merge into `target`.
            let tmp2 = b.op(bb3, mk_host(985, s_objlit, Vec::new()), t_js, NO_ORIGIN);
            let k2 = b.op(
                bb3,
                mk_str(if use_proto { s_k_proto } else { s_k_move }),
                t_ref_str,
                NO_ORIGIN,
            );
            b.effect(
                bb3,
                mk_host(986, s_propset, vec![tmp2, k2, v_val]),
                NO_ORIGIN,
            );
            b.effect(bb3, mk_assign(987, target, tmp2), NO_ORIGIN);
            b.terminate(
                bb3,
                RTerm::Return(Some(if escape_tmp { tmp2 } else { target })),
            );

            let func = b.finish();
            let body =
                mires_object::jir::semantic::Body::Function(mires_object::jir::semantic::FnBody {
                    item: func.item,
                    locals: mires_object::index_vec::IndexVec::new(),
                    blocks: mires_object::index_vec::IndexVec::new(),
                    semantic: mires_object::jir::semantic::BodySemantic::Ordinary,
                    signature: func.sig.clone(),
                });
            let js_name = crate::item::JsName::new("build_props".to_owned());
            let summary =
                crate::jir::summary::ItemSummary::synthetic_available(js_name.clone(), None);
            let opts = Opts::default()
                .with_optimizer(crate::opts::OptimizerConfig::on())
                .with_profile(Some(crate::opts::Profile::ReleaseSpeed));
            let items = ItemIndex::new();
            let vtables = crate::lower::js::unsize::VtableIndex::new();
            let plans = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: EMPTY_DROP_GLUE,
                vtables: &vtables,
                ..crate::lower::WholeProgramPlans::default()
            };
            let input_l = crate::lower::LowerInput {
                name: &js_name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                str_repr: crate::lower::StrWireRepr::HostUtf16,
                origin_object: None,
                plans: &plans,
                ascii: None,
            };
            let verified = func
                .into_verified::<crate::jir::repr::AnyStage>(input_l.table)
                .expect("valid func");
            jsast::stmt_to_string(
                &crate::lower::lower_func_probe(&input_l, &verified)
                    .expect("lower")
                    .decl,
            )
        };

        let js_ok = lower_case(false, false, false);
        assert!(
            !js_ok.contains("Object.assign"),
            "both same-block and cross-block dead temp Object.assign must be forwarded:\n{js_ok}"
        );
        let js_proto = lower_case(true, false, false);
        assert!(
            js_proto.contains("Object.assign"),
            "__proto__ key MUST fail closed and keep Object.assign:\n{js_proto}"
        );
        let js_esc = lower_case(false, true, false);
        assert!(
            js_esc.contains("Object.assign"),
            "escaping temp object MUST fail closed and keep Object.assign:\n{js_esc}"
        );
        let js_param = lower_case(false, false, true);
        assert!(
            js_param.contains("Object.assign"),
            "non-ObjLit target param MUST fail closed and keep Object.assign:\n{js_param}"
        );

        let script = format!(
            "{js_ok}\n\
             const a = build_props(true, null);\n\
             const b = build_props(false, null);\n\
             if (a['cmdk-item'] !== '' || a.onPointerMove !== 'fn_move') throw new Error(JSON.stringify(a));\n\
             if (b['cmdk-item'] !== '' || b.onPointerMove !== '') throw new Error(JSON.stringify(b));\n\
             console.log('ok');\n"
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node run");
        assert!(
            out.status.success(),
            "node failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests Gate 2 BstrOutKey CSE on inlined Field downcast / Binary::Offset and fail-closed negatives"
    )]
    fn bstr_out_cse_peels_inlined_field_downcast_and_offset_and_fails_closed() {
        use mires_jir_ssa::repr::{FuncBuilder, OpKind, RCallee, RTerm};
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{
            AbiSignature, BinaryOp, DefinitionId, ItemId, Signature,
        };
        use mires_object::jir::types::{
            AdtKind, EnumBoundaryKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey,
            IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary,
            PointerForm, StructMeta, TypeDescriptor, TypeKind, VariantDescriptor,
        };

        const RUNTIME: &str = include_str!("../../../../runtime/shim.js");

        let mut interns = Interns::new();
        let sym_none = interns.intern_str("None");
        let sym_some = interns.intern_str("Some");
        let sym_f0 = interns.intern_str("_0");
        let sym_uc = interns.intern_str("UnsafeCell");
        let sym_val = interns.intern_str("value");
        let s_reflect_has = interns.intern_str("Reflect::has");
        let s_reflect_get = interns.intern_str("Reflect::get");
        let b_reflect_has = interns.intern_bytes(b"3.c-.-.0,11.Reflect.has");
        let b_reflect_get = interns.intern_bytes(b"3.c-.-.0,11.Reflect.get");

        let mk_td = |id: TypeId, kind: TypeKind, indirect: bool, freeze: bool| TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: indirect,
                is_freeze: freeze,
                ..JsFacts::plain(id)
            },
        };

        let t_js = TypeId(1);
        let t_bool = TypeId(2);
        let t_u32 = TypeId(3);
        let t_str = TypeId(4);
        let t_ref_str = TypeId(5);
        let t_pair = TypeId(6);
        let t_ref_pair = TypeId(7);
        let t_mut_pair = TypeId(8);
        let t_raw_pair = TypeId(9);
        let t_opt_ref_pair = TypeId(10);
        let t_opt_mut_pair = TypeId(11);
        let t_uc_str = TypeId(12);
        let t_ref_uc_str = TypeId(13);
        let t_opt_ref_uc = TypeId(14);
        let t_usize = TypeId(15);

        interns.intern_type(mk_td(t_js, TypeKind::Tuple(Vec::new()), false, true));
        interns.intern_type(mk_td(t_bool, TypeKind::Bool, false, true));
        let mut d_u32 = mk_td(
            t_u32,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            false,
            true,
        );
        d_u32.js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        interns.intern_type(d_u32);
        let mut d_usize = mk_td(
            t_usize,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            false,
            true,
        );
        d_usize.js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        interns.intern_type(d_usize);
        interns.intern_type(mk_td(t_str, TypeKind::Str, true, true));
        let mut d_ref_str = mk_td(
            t_ref_str,
            TypeKind::Reference {
                pointee: t_str,
                mutable: false,
            },
            false,
            true,
        );
        d_ref_str.js.shape = JsShape::Pointer(PointerForm::Str);
        interns.intern_type(d_ref_str);
        let mut d_pair = mk_td(t_pair, TypeKind::Tuple(vec![t_ref_str, t_u32]), true, true);
        d_pair.js.shape = JsShape::PositionalFields(IndexVec::from(vec![
            FieldDescriptor {
                key: FieldKey::Index(0),
                ty: t_ref_str,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Index(1),
                ty: t_u32,
                offset: 8,
            },
        ]));
        interns.intern_type(d_pair);
        let mut d_ref_pair = mk_td(
            t_ref_pair,
            TypeKind::Reference {
                pointee: t_pair,
                mutable: false,
            },
            false,
            true,
        );
        d_ref_pair.js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.intern_type(d_ref_pair);
        let mut d_mut_pair = mk_td(
            t_mut_pair,
            TypeKind::Reference {
                pointee: t_pair,
                mutable: true,
            },
            false,
            true,
        );
        d_mut_pair.js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.intern_type(d_mut_pair);
        let mut d_raw_pair = mk_td(
            t_raw_pair,
            TypeKind::RawPointer {
                pointee: t_pair,
                mutable: false,
            },
            false,
            true,
        );
        d_raw_pair.js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.intern_type(d_raw_pair);

        let mk_opt = |id: TypeId, inner: TypeId, hash: u64| {
            let mut td = mk_td(
                id,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: hash,
                    },
                    args: vec![inner],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
                        variants: IndexVec::from(vec![
                            VariantDescriptor {
                                name: sym_none,
                                logical_discr: 0,
                                fields: IndexVec::new(),
                            },
                            VariantDescriptor {
                                name: sym_some,
                                logical_discr: 1,
                                fields: IndexVec::from(vec![FieldDescriptor {
                                    key: FieldKey::Name(sym_f0),
                                    ty: inner,
                                    offset: 0,
                                }]),
                            },
                        ]),
                        tag_layout: EnumTagLayout::None,
                        result_ok_variant: None,
                        tag_key: None,
                        meta: EnumMeta {
                            boundary_kind: EnumBoundaryKind::Option,
                            ..EnumMeta::default()
                        },
                    },
                },
                true,
                true,
            );
            td.js.shape =
                JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false });
            td
        };
        interns.intern_type(mk_opt(t_opt_ref_pair, t_ref_pair, 31));
        interns.intern_type(mk_opt(t_opt_mut_pair, t_mut_pair, 32));

        interns.intern_type(mk_td(
            t_uc_str,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 33,
                },
                args: vec![t_ref_str],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sym_uc,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(sym_val),
                        ty: t_ref_str,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            true,
            false,
        ));
        let mut d_ref_uc = mk_td(
            t_ref_uc_str,
            TypeKind::Reference {
                pointee: t_uc_str,
                mutable: false,
            },
            false,
            true,
        );
        d_ref_uc.js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.intern_type(d_ref_uc);
        interns.intern_type(mk_opt(t_opt_ref_uc, t_ref_uc_str, 34));

        // Build SSA checking all positive & negative `canonical_bstr_out_key` cases:
        // - `p_opt`: bound `Option<&(&str, u32)>`, `v_ref = Field(p_opt, Some(1), 0)` (inlined!)
        //   Two separate `Deref(v_ref); Field(0)` loads must share ONE `BstrOutKey`!
        // - `p_raw` + `p_idx`: inlined `Binary::Offset(p_raw, p_idx)` -> `Cast(Transmute, &pair)`
        //   Two separate `Deref; Field(0)` loads must share ONE `BstrOutKey`!
        // - `p_opt_mut`: `Option<&mut (&str, u32)>` -> MUST return `None`!
        // - `p_opt_uc`: `Option<&UnsafeCell<&str>>` -> MUST return `None`!
        // - `p_opt_mutated`: `Option<&(&str, u32)>` mutated by `SetField` -> MUST return `None`!
        // - `c_opt`: inlined `CellLoad(c_opt)` -> MUST return `None`!
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 400,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![
                    t_opt_ref_pair,
                    t_raw_pair,
                    t_usize,
                    t_opt_mut_pair,
                    t_opt_ref_uc,
                    t_opt_ref_pair,
                    t_js,
                ],
                result: t_js,
                abi: AbiSignature {
                    parameters: 7,
                    ..AbiSignature::default()
                },
            },
        );
        let p_opt = b.param(t_opt_ref_pair, OriginId(0));
        let p_raw = b.param(t_raw_pair, OriginId(0));
        let p_idx = b.param(t_usize, OriginId(0));
        let p_opt_mut = b.param(t_opt_mut_pair, OriginId(0));
        let p_opt_uc = b.param(t_opt_ref_uc, OriginId(0));
        let p_opt_mutated = b.param(t_opt_ref_pair, OriginId(0));
        let p_obj = b.param(t_js, OriginId(0));
        let e = FuncBuilder::ENTRY;

        let v40 = b.op(
            e,
            OpKind::Field {
                base: p_opt,
                variant: Some(1),
                field: 0,
            },
            t_ref_pair,
            OriginId(0),
        );
        let d1 = b.op(e, OpKind::Deref(v40), t_pair, OriginId(0));
        let k1 = b.op(
            e,
            OpKind::Field {
                base: d1,
                variant: None,
                field: 0,
            },
            t_ref_str,
            OriginId(0),
        );
        let d2 = b.op(e, OpKind::Deref(v40), t_pair, OriginId(0));
        let k2 = b.op(
            e,
            OpKind::Field {
                base: d2,
                variant: None,
                field: 0,
            },
            t_ref_str,
            OriginId(0),
        );

        let off_a = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l: p_raw,
                r: p_idx,
                ty: t_raw_pair,
            },
            t_raw_pair,
            OriginId(0),
        );
        let cast_a = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: off_a,
                from: t_raw_pair,
                to: t_ref_pair,
            },
            t_ref_pair,
            OriginId(0),
        );
        let od1 = b.op(e, OpKind::Deref(cast_a), t_pair, OriginId(0));
        let ok1 = b.op(
            e,
            OpKind::Field {
                base: od1,
                variant: None,
                field: 0,
            },
            t_ref_str,
            OriginId(0),
        );
        let off_b = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l: p_raw,
                r: p_idx,
                ty: t_raw_pair,
            },
            t_raw_pair,
            OriginId(0),
        );
        let cast_b = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: off_b,
                from: t_raw_pair,
                to: t_ref_pair,
            },
            t_ref_pair,
            OriginId(0),
        );
        let od2 = b.op(e, OpKind::Deref(cast_b), t_pair, OriginId(0));
        let ok2 = b.op(
            e,
            OpKind::Field {
                base: od2,
                variant: None,
                field: 0,
            },
            t_ref_str,
            OriginId(0),
        );

        // Negatives:
        let v_mut = b.op(
            e,
            OpKind::Field {
                base: p_opt_mut,
                variant: Some(1),
                field: 0,
            },
            t_mut_pair,
            OriginId(0),
        );
        let dm = b.op(e, OpKind::Deref(v_mut), t_pair, OriginId(0));
        let km = b.op(
            e,
            OpKind::Field {
                base: dm,
                variant: None,
                field: 0,
            },
            t_ref_str,
            OriginId(0),
        );

        let v_uc = b.op(
            e,
            OpKind::Field {
                base: p_opt_uc,
                variant: Some(1),
                field: 0,
            },
            t_ref_uc_str,
            OriginId(0),
        );
        let du = b.op(e, OpKind::Deref(v_uc), t_uc_str, OriginId(0));
        let ku = b.op(
            e,
            OpKind::Field {
                base: du,
                variant: None,
                field: 0,
            },
            t_ref_str,
            OriginId(0),
        );

        b.effect(
            e,
            OpKind::SetField {
                base: p_opt_mutated,
                variant: Some(1),
                field: 0,
                v: v40,
            },
            OriginId(0),
        );
        let v_mutated = b.op(
            e,
            OpKind::Field {
                base: p_opt_mutated,
                variant: Some(1),
                field: 0,
            },
            t_ref_pair,
            OriginId(0),
        );
        let dmut = b.op(e, OpKind::Deref(v_mutated), t_pair, OriginId(0));
        let kmutated = b.op(
            e,
            OpKind::Field {
                base: dmut,
                variant: None,
                field: 0,
            },
            t_ref_str,
            OriginId(0),
        );

        let c_opt = b.cell(t_opt_ref_pair, false, OriginId(0));
        b.effect(e, OpKind::CellAlloc(c_opt), OriginId(0));
        let cl_opt = b.op(e, OpKind::CellLoad(c_opt), t_opt_ref_pair, OriginId(0));
        let v_cl = b.op(
            e,
            OpKind::Field {
                base: cl_opt,
                variant: Some(1),
                field: 0,
            },
            t_ref_pair,
            OriginId(0),
        );
        let dcl = b.op(e, OpKind::Deref(v_cl), t_pair, OriginId(0));
        let kcl = b.op(
            e,
            OpKind::Field {
                base: dcl,
                variant: None,
                field: 0,
            },
            t_ref_str,
            OriginId(0),
        );
        b.terminate(e, RTerm::Return(Some(p_obj)));
        let func = b.finish();

        let mut plan = Plan::default();
        for v in [
            v40, d1, k1, d2, k2, off_a, cast_a, od1, ok1, off_b, cast_b, od2, ok2, v_mut, dm, km,
            v_uc, du, ku, v_mutated, dmut, kmutated, cl_opt, v_cl, dcl, kcl,
        ] {
            plan.inline.insert(v);
        }
        let opts = Opts::default().with_optimized();
        let summary = empty_summary();
        let plans = crate::lower::WholeProgramPlans::default();
        let cx = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &plans,
                str_repr: crate::lower::StrWireRepr::Bytes,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        assert_eq!(
            canonical_bstr_out_key(&cx, k1),
            Some(BstrOutKey::SharedProjectedPtrStr {
                ptr: ProjectedSharedPtr::FieldOfBound {
                    base: p_opt,
                    variant: Some(1),
                    field: 0,
                },
                field: Some(0),
                kind: BstrOutDerefKind::DirectStr,
            })
        );
        assert_eq!(
            canonical_bstr_out_key(&cx, k1),
            canonical_bstr_out_key(&cx, k2),
            "both loads through inlined Field(Some(1), 0) must share one BstrOutKey"
        );
        assert_eq!(
            canonical_bstr_out_key(&cx, ok1),
            Some(BstrOutKey::SharedProjectedPtrStr {
                ptr: ProjectedSharedPtr::OffsetBound {
                    ptr_base: p_raw,
                    offset: p_idx,
                },
                field: Some(0),
                kind: BstrOutDerefKind::DirectStr,
            })
        );
        assert_eq!(
            canonical_bstr_out_key(&cx, ok1),
            canonical_bstr_out_key(&cx, ok2),
            "both loads through inlined Binary::Offset + Transmute must share one BstrOutKey"
        );
        assert_eq!(
            canonical_bstr_out_key(&cx, km),
            None,
            "&mut T inside Option MUST fail closed"
        );
        assert_eq!(
            canonical_bstr_out_key(&cx, ku),
            None,
            "&UnsafeCell<&str> inside Option MUST fail closed"
        );
        assert_eq!(
            canonical_bstr_out_key(&cx, kmutated),
            None,
            "SetField-mutated Option base MUST fail closed"
        );
        assert_eq!(
            canonical_bstr_out_key(&cx, kcl),
            None,
            "inlined CellLoad base MUST fail closed"
        );

        // End-to-end JS lowering: two host calls (`Reflect.has` + `Reflect.get`) reading `k1`/`k2`
        // emit ONLY ONE `__rt.bstr_out(` call and run identically in Node!
        let f_e2e = {
            let mut fb = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 9,
                        local_hash: 401,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![t_opt_ref_pair, t_js],
                    result: t_js,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let opt_p = fb.param(t_opt_ref_pair, OriginId(0));
            let obj_p = fb.param(t_js, OriginId(0));
            let bb0 = FuncBuilder::ENTRY;
            let ref_p = fb.op(
                bb0,
                OpKind::Field {
                    base: opt_p,
                    variant: Some(1),
                    field: 0,
                },
                t_ref_pair,
                OriginId(0),
            );
            let dd1 = fb.op(bb0, OpKind::Deref(ref_p), t_pair, OriginId(0));
            let kk1 = fb.op(
                bb0,
                OpKind::Field {
                    base: dd1,
                    variant: None,
                    field: 0,
                },
                t_ref_str,
                OriginId(0),
            );
            let _has = fb.op(
                bb0,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 8,
                                local_hash: 1,
                            },
                            instantiation: 0,
                        },
                        link_name: s_reflect_has,
                    },
                    args: vec![obj_p, kk1],
                    semantic: CallSemantic::Host(HostPayload::Extern(b_reflect_has)),
                    track_caller: CallerLocation::None,
                },
                t_bool,
                OriginId(0),
            );
            let dd2 = fb.op(bb0, OpKind::Deref(ref_p), t_pair, OriginId(0));
            let kk2 = fb.op(
                bb0,
                OpKind::Field {
                    base: dd2,
                    variant: None,
                    field: 0,
                },
                t_ref_str,
                OriginId(0),
            );
            let got = fb.op(
                bb0,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 8,
                                local_hash: 2,
                            },
                            instantiation: 0,
                        },
                        link_name: s_reflect_get,
                    },
                    args: vec![obj_p, kk2],
                    semantic: CallSemantic::Host(HostPayload::Extern(b_reflect_get)),
                    track_caller: CallerLocation::None,
                },
                t_js,
                OriginId(0),
            );
            fb.terminate(bb0, RTerm::Return(Some(got)));
            fb.finish()
        };
        let body =
            mires_object::jir::semantic::Body::Function(mires_object::jir::semantic::FnBody {
                item: f_e2e.item,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: mires_object::jir::semantic::BodySemantic::Ordinary,
                signature: f_e2e.sig.clone(),
            });
        let js_name = crate::item::JsName::new("lookup_field".to_owned());
        let sum = crate::jir::summary::ItemSummary::synthetic_available(js_name.clone(), None);
        let opts_speed = Opts::default()
            .with_optimizer(crate::opts::OptimizerConfig::on())
            .with_profile(Some(crate::opts::Profile::ReleaseSpeed));
        let items = ItemIndex::new();
        let vtables = crate::lower::js::unsize::VtableIndex::new();
        let plans_e2e = crate::lower::WholeProgramPlans {
            items: &items,
            drop_glue: EMPTY_DROP_GLUE,
            vtables: &vtables,
            ..crate::lower::WholeProgramPlans::default()
        };
        let input_l = crate::lower::LowerInput {
            name: &js_name,
            summary: &sum,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            interns: &interns,
            table: &interns.types,
            opts: &opts_speed,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::Bytes,
            origin_object: None,
            plans: &plans_e2e,
            ascii: None,
        };
        let verified = f_e2e
            .into_verified::<crate::jir::repr::AnyStage>(input_l.table)
            .expect("valid func");
        let js = jsast::stmt_to_string(
            &crate::lower::lower_func_probe(&input_l, &verified)
                .expect("lower")
                .decl,
        );
        assert_eq!(
            js.matches("__rt.bstr_out(").count(),
            1,
            "two host reads through inlined Field(Some(1), 0) must CSE to ONE __rt.bstr_out:\n{js}"
        );
        let script = format!(
            "{RUNTIME}\n{js}\n\
             const key = __rt.bstr_in('café');\n\
             const opt = {{ TAG: 'Some', _0: [key, 7] }};\n\
             const got = lookup_field(opt, {{ 'café': 42 }});\n\
             if (got !== 42) throw new Error('expected 42, got ' + got);\n\
             console.log('ok');\n"
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node execution");
        assert!(
            out.status.success(),
            "node failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests Gate 4A transparent RestProps/JsObject wrapper forwarding and cross-block empty ObjLit in Node"
    )]
    fn dead_temp_object_assign_forwards_transparent_wrappers_and_cross_block_empty_objlit() {
        use mires_jir_ssa::repr::{BlockTarget, FuncBuilder, OpKind, RCallee, RTerm, SwitchCase};
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature};
        use mires_object::jir::types::{
            AdtKind, FieldDescriptor, FieldIdx, FieldKey, JsFacts, JsShape, LayoutFacts,
            NominalAbi, PinnedBoundary, PointerForm, StructMeta, TransparentField, TypeDescriptor,
            TypeKind,
        };

        const NO_ORIGIN: OriginId = OriginId(0);
        let mut interns = Interns::new();
        let s_objlit = interns.intern_str("mires.host.objlit");
        let s_propset = interns.intern_str("mires.host.propset");
        let s_assign_name = interns.intern_str("Object::assign");
        let b_assign = interns.intern_bytes(b"3.c-.-.0,13.Object.assign");
        let s_handle = interns.intern_str("HostHandle");
        let s_rest = interns.intern_str("RestProps");
        let s_f0 = interns.intern_str("_0");
        let s_k_move = interns.intern_str("onPointerMove");
        let s_k_init = interns.intern_str("init");
        let s_v_yes = interns.intern_str("fn_move");
        let s_v_no = interns.intern_str("none");

        let t_handle = TypeId(1);
        let t_rest = TypeId(2);
        let t_bool = TypeId(3);
        let t_str = TypeId(4);
        let t_ref_str = TypeId(5);
        let t_unit = TypeId(6);

        let mk_td = |id: TypeId, kind: TypeKind| TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
            js: JsFacts::plain(id),
        };
        interns.intern_type(mk_td(
            t_handle,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_handle,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
        ));
        let mut d_rest = mk_td(
            t_rest,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 2,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rest,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: t_handle,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
        );
        d_rest.js.peeled = t_handle;
        d_rest.js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: t_handle,
        });
        interns.intern_type(d_rest);
        interns.intern_type(mk_td(t_bool, TypeKind::Bool));
        interns.intern_type(mk_td(t_str, TypeKind::Str));
        let mut d_ref_str = mk_td(
            t_ref_str,
            TypeKind::Reference {
                pointee: t_str,
                mutable: false,
            },
        );
        d_ref_str.js.shape = JsShape::Pointer(PointerForm::Str);
        interns.intern_type(d_ref_str);
        let mut d_unit = mk_td(t_unit, TypeKind::Tuple(Vec::new()));
        d_unit.layout = LayoutFacts::sized(0, std::num::NonZeroU64::new(1).unwrap());
        interns.intern_type(d_unit);

        let lower_case = |non_empty_cross_block: bool| {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 9,
                        local_hash: 500,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![t_bool],
                    result: t_rest,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let p_cond = b.param(t_bool, NO_ORIGIN);
            let bb0 = FuncBuilder::ENTRY;
            let bb1 = b.block();
            let bb2 = b.block();
            let bb3 = b.block();
            let v_val = b.block_param(bb3, t_ref_str, NO_ORIGIN);

            let mk_host = |hash: u64, section, args| OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 1,
                            local_hash: hash,
                        },
                        instantiation: 0,
                    },
                    link_name: section,
                },
                args,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section,
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: hash,
                    },
                    helpers: Vec::new(),
                }),
                track_caller: CallerLocation::None,
            };

            let raw_target = b.op(bb0, mk_host(10, s_objlit, Vec::new()), t_handle, NO_ORIGIN);
            let target_rest = b.op(
                bb0,
                OpKind::Aggregate {
                    ty: t_rest,
                    variant: 0,
                    active_field: None,
                    fields: vec![raw_target],
                },
                t_rest,
                NO_ORIGIN,
            );
            // Create `src` in `bb0` BEFORE the `Option::into_prop_value` diamond (`bb1`/`bb2` -> `bb3`)!
            let src_args = if non_empty_cross_block {
                let k0 = b.op(
                    bb0,
                    OpKind::Const(ConstTree::Str(s_k_init)),
                    t_ref_str,
                    NO_ORIGIN,
                );
                let v0 = b.op(
                    bb0,
                    OpKind::Const(ConstTree::Str(s_v_yes)),
                    t_ref_str,
                    NO_ORIGIN,
                );
                vec![k0, v0]
            } else {
                Vec::new()
            };
            let raw_src = b.op(bb0, mk_host(11, s_objlit, src_args), t_handle, NO_ORIGIN);
            let src_rest = b.op(
                bb0,
                OpKind::Aggregate {
                    ty: t_rest,
                    variant: 0,
                    active_field: None,
                    fields: vec![raw_src],
                },
                t_rest,
                NO_ORIGIN,
            );
            b.terminate(
                bb0,
                RTerm::Switch {
                    scrut: p_cond,
                    scrut_ty: t_bool,
                    cases: vec![SwitchCase::bare(1, bb1)],
                    default: BlockTarget::bare(bb2),
                },
            );
            let s1 = b.op(
                bb1,
                OpKind::Const(ConstTree::Str(s_v_yes)),
                t_ref_str,
                NO_ORIGIN,
            );
            b.terminate(
                bb1,
                RTerm::Goto(BlockTarget {
                    block: bb3,
                    args: vec![s1],
                }),
            );
            let s2 = b.op(
                bb2,
                OpKind::Const(ConstTree::Str(s_v_no)),
                t_ref_str,
                NO_ORIGIN,
            );
            b.terminate(
                bb2,
                RTerm::Goto(BlockTarget {
                    block: bb3,
                    args: vec![s2],
                }),
            );

            // In `bb3`: unwrap `RestProps` -> `HostHandle`, write `PropSet`, then `Object.assign`.
            let src_h1 = b.op(
                bb3,
                OpKind::Field {
                    base: src_rest,
                    variant: None,
                    field: 0,
                },
                t_handle,
                NO_ORIGIN,
            );
            let k_move = b.op(
                bb3,
                OpKind::Const(ConstTree::Str(s_k_move)),
                t_ref_str,
                NO_ORIGIN,
            );
            b.effect(
                bb3,
                mk_host(12, s_propset, vec![src_h1, k_move, v_val]),
                NO_ORIGIN,
            );
            let target_h = b.op(
                bb3,
                OpKind::Field {
                    base: target_rest,
                    variant: None,
                    field: 0,
                },
                t_handle,
                NO_ORIGIN,
            );
            let src_h2 = b.op(
                bb3,
                OpKind::Field {
                    base: src_rest,
                    variant: None,
                    field: 0,
                },
                t_handle,
                NO_ORIGIN,
            );
            b.effect(
                bb3,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 13,
                            },
                            instantiation: 0,
                        },
                        link_name: s_assign_name,
                    },
                    args: vec![target_h, src_h2],
                    semantic: CallSemantic::Host(HostPayload::Extern(b_assign)),
                    track_caller: CallerLocation::None,
                },
                NO_ORIGIN,
            );
            b.terminate(bb3, RTerm::Return(Some(target_rest)));
            let func = b.finish();
            let body =
                mires_object::jir::semantic::Body::Function(mires_object::jir::semantic::FnBody {
                    item: func.item,
                    locals: IndexVec::new(),
                    blocks: IndexVec::new(),
                    semantic: mires_object::jir::semantic::BodySemantic::Ordinary,
                    signature: func.sig.clone(),
                });
            let js_name = crate::item::JsName::new("build_rest_props".to_owned());
            let sum = crate::jir::summary::ItemSummary::synthetic_available(js_name.clone(), None);
            let opts = Opts::default()
                .with_optimizer(crate::opts::OptimizerConfig::on())
                .with_profile(Some(crate::opts::Profile::ReleaseSpeed));
            let items = ItemIndex::new();
            let vtables = crate::lower::js::unsize::VtableIndex::new();
            let plans = crate::lower::WholeProgramPlans {
                items: &items,
                drop_glue: EMPTY_DROP_GLUE,
                vtables: &vtables,
                ..crate::lower::WholeProgramPlans::default()
            };
            let input_l = crate::lower::LowerInput {
                name: &js_name,
                summary: &sum,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                str_repr: crate::lower::StrWireRepr::HostUtf16,
                origin_object: None,
                plans: &plans,
                ascii: None,
            };
            let verified = func
                .into_verified::<crate::jir::repr::AnyStage>(input_l.table)
                .expect("valid func");
            jsast::stmt_to_string(
                &crate::lower::lower_func_probe(&input_l, &verified)
                    .expect("lower")
                    .decl,
            )
        };

        let js_ok = lower_case(false);
        assert!(
            !js_ok.contains("Object.assign"),
            "transparent RestProps wrapper + cross-block empty ObjLit must forward without Object.assign:\n{js_ok}"
        );
        let js_non_empty = lower_case(true);
        assert!(
            js_non_empty.contains("Object.assign"),
            "cross-block non-empty ObjLit MUST fail closed and keep Object.assign:\n{js_non_empty}"
        );

        let script = format!(
            "{js_ok}\n\
             const a = build_rest_props(true);\n\
             const b = build_rest_props(false);\n\
             if (a.onPointerMove !== 'fn_move') throw new Error(JSON.stringify(a));\n\
             if (b.onPointerMove !== 'none') throw new Error(JSON.stringify(b));\n\
             console.log('ok');\n"
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node execution");
        assert!(
            out.status.success(),
            "node failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests Gate 4B val_needs_observable_drop through Option<Box<dyn FnOnce()>> BlockParam and Field(Some, 0)"
    )]
    fn value_sensitive_drop_traces_field_and_option_block_param_and_fails_closed() {
        use mires_jir_ssa::repr::{BlockTarget, FuncBuilder, OpKind, RTerm, SwitchCase};
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::origin::OriginId;
        use mires_object::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature};
        use mires_object::jir::types::{
            AdtKind, DropKind, EnumBoundaryKind, EnumMeta, EnumTagLayout, FieldDescriptor,
            FieldKey, HeapAllocator, IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi,
            PinnedBoundary, PointerForm, StructCandidate, StructMeta, TypeDescriptor, TypeKind,
            VariantDescriptor, VariantIdx,
        };

        let mut interns = Interns::new();
        let sym_none = interns.intern_str("None");
        let sym_some = interns.intern_str("Some");
        let sym_f0 = interns.intern_str("_0");
        let sym_drop_s = interns.intern_str("DropGuard");
        let sym_box = interns.intern_str("Box");

        let t_bool = TypeId(1);
        let t_u32 = TypeId(2);
        let t_drop_s = TypeId(3);
        let t_cl_noop = TypeId(4);
        let t_cl_drop = TypeId(5);
        let t_dyn_fn = TypeId(6);
        let t_box_noop = TypeId(7);
        let t_box_drop = TypeId(8);
        let t_box_dyn = TypeId(9);
        let t_opt_box_dyn = TypeId(10);

        let mk_td = |id: TypeId, kind: TypeKind, needs_drop: bool, has_own_drop: bool| {
            let mut layout = LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap());
            layout.drop = if has_own_drop {
                DropKind::Own
            } else if needs_drop {
                DropKind::Structural
            } else {
                DropKind::None
            };
            TypeDescriptor {
                id,
                name: None,
                kind,
                layout,
                js: JsFacts {
                    is_freeze: true,
                    ..JsFacts::plain(id)
                },
            }
        };

        interns.intern_type(mk_td(t_bool, TypeKind::Bool, false, false));
        interns.intern_type(mk_td(
            t_u32,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            false,
            false,
        ));
        interns.intern_type(mk_td(
            t_drop_s,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sym_drop_s,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            true,
            true,
        ));
        interns.intern_type(mk_td(
            t_cl_noop,
            TypeKind::Closure {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 2,
                },
                upvars: vec![t_u32],
                fn_pointer_shim: None,
            },
            false,
            false,
        ));
        interns.intern_type(mk_td(
            t_cl_drop,
            TypeKind::Closure {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 3,
                },
                upvars: vec![t_drop_s],
                fn_pointer_shim: None,
            },
            true,
            false,
        ));
        interns.intern_type(mk_td(
            t_dyn_fn,
            TypeKind::Dynamic {
                principal: None,
                auto: Vec::new(),
            },
            true,
            false,
        ));
        let mk_box = |id: TypeId, inner: TypeId, hash: u64, needs_drop: bool| {
            let mut td = mk_td(
                id,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: hash,
                    },
                    args: vec![inner],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: sym_box,
                        fields: IndexVec::new(),
                        meta: StructMeta {
                            candidate: StructCandidate::Box(HeapAllocator::Global),
                            ..StructMeta::default()
                        },
                    },
                },
                needs_drop,
                false,
            );
            td.js.shape = JsShape::Pointer(PointerForm::Thin);
            td
        };
        interns.intern_type(mk_box(t_box_noop, t_cl_noop, 10, true));
        interns.intern_type(mk_box(t_box_drop, t_cl_drop, 11, true));
        interns.intern_type(mk_box(t_box_dyn, t_dyn_fn, 12, true));
        let mut d_opt_box_dyn = mk_td(
            t_opt_box_dyn,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 13,
                },
                args: vec![t_box_dyn],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: sym_none,
                            logical_discr: 0,
                            fields: IndexVec::new(),
                        },
                        VariantDescriptor {
                            name: sym_some,
                            logical_discr: 1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(sym_f0),
                                ty: t_box_dyn,
                                offset: 0,
                            }]),
                        },
                    ]),
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta {
                        boundary_kind: EnumBoundaryKind::Option,
                        ..EnumMeta::default()
                    },
                },
            },
            true,
            false,
        );
        d_opt_box_dyn.js.shape =
            JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false });
        interns.intern_type(d_opt_box_dyn);

        let check_case = |use_drop_closure: bool| {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 9,
                        local_hash: 600,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![t_bool, t_box_noop, t_box_drop],
                    result: t_bool,
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                },
            );
            let p_cond = b.param(t_bool, OriginId(0));
            let p_box_noop = b.param(t_box_noop, OriginId(0));
            let p_box_drop = b.param(t_box_drop, OriginId(0));
            let bb0 = FuncBuilder::ENTRY;
            let bb_none = b.block();
            let bb_some = b.block();
            let bb_join = b.block();
            let v_opt = b.block_param(bb_join, t_opt_box_dyn, OriginId(0));

            b.terminate(
                bb0,
                RTerm::Switch {
                    scrut: p_cond,
                    scrut_ty: t_bool,
                    cases: vec![SwitchCase::bare(1, bb_some)],
                    default: BlockTarget::bare(bb_none),
                },
            );
            let v_none = b.op(
                bb_none,
                OpKind::Const(ConstTree::Variant {
                    variant: VariantIdx(0),
                    fields: Vec::new(),
                }),
                t_opt_box_dyn,
                OriginId(0),
            );
            b.terminate(
                bb_none,
                RTerm::Goto(BlockTarget {
                    block: bb_join,
                    args: vec![v_none],
                }),
            );
            let (src_box, src_ty) = if use_drop_closure {
                (p_box_drop, t_box_drop)
            } else {
                (p_box_noop, t_box_noop)
            };
            let v_dyn = b.op(
                bb_some,
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: src_box,
                    from: src_ty,
                    to: t_box_dyn,
                },
                t_box_dyn,
                OriginId(0),
            );
            let v_some = b.op(
                bb_some,
                OpKind::Aggregate {
                    ty: t_opt_box_dyn,
                    variant: 1,
                    active_field: None,
                    fields: vec![v_dyn],
                },
                t_opt_box_dyn,
                OriginId(0),
            );
            b.terminate(
                bb_some,
                RTerm::Goto(BlockTarget {
                    block: bb_join,
                    args: vec![v_some],
                }),
            );
            let v_cleanup = b.op(
                bb_join,
                OpKind::Field {
                    base: v_opt,
                    variant: Some(1),
                    field: 0,
                },
                t_box_dyn,
                OriginId(0),
            );
            b.terminate(bb_join, RTerm::Return(Some(p_cond)));
            let func = b.finish();
            let plan = Plan::default();
            let opts = Opts::default().with_optimized();
            let summary = empty_summary();
            let heap = crate::analysis::heap::HeapPlan::default()
                .with_typed_heap_mode(crate::analysis::heap::TypedHeapMode::Unregistered)
                .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::None);
            let plans = crate::lower::WholeProgramPlans {
                heap: &heap,
                ..crate::lower::WholeProgramPlans::default()
            };
            let cx = JsCx::for_test(
                &func,
                &plan,
                &interns.types,
                &interns,
                &opts,
                &summary,
                crate::lower::js::TestLowerConfig {
                    plans: &plans,
                    ..crate::lower::js::TestLowerConfig::default()
                },
            );
            needs_observable_drop_val(&cx, t_box_dyn, Some(v_cleanup))
        };

        assert!(
            !check_case(false),
            "Option<Box<dyn FnOnce()>> BlockParam merging None + Box<NoopClosure> must elide observable drop"
        );
        assert!(
            check_case(true),
            "Option<Box<dyn FnOnce()>> BlockParam with DropGuard closure MUST keep observable drop"
        );
    }

    #[test]
    fn bstr_out_cse_peels_immutable_reborrow_and_write_once_cell_and_fails_closed() {
        use mires_jir_ssa::repr::{BlockTarget, Proj, Root, SwitchCase};
        let mut interns = Interns::default();
        let t_bool = TypeId(1);
        let t_str = TypeId(2);
        let t_ref_str = TypeId(3);
        let t_mut_str = TypeId(4);
        interns.intern_type(type_desc(t_bool, TypeKind::Bool, false, false));
        interns.intern_type(type_desc(t_str, TypeKind::Str, false, false));
        let mut ref_d = type_desc(
            t_ref_str,
            TypeKind::Reference {
                mutable: false,
                pointee: t_str,
            },
            false,
            false,
        );
        ref_d.js.shape =
            mires_object::jir::types::JsShape::Pointer(mires_object::jir::types::PointerForm::Str);
        interns.intern_type(ref_d);
        let mut mut_d = type_desc(
            t_mut_str,
            TypeKind::Reference {
                mutable: true,
                pointee: t_str,
            },
            false,
            false,
        );
        mut_d.js.shape =
            mires_object::jir::types::JsShape::Pointer(mires_object::jir::types::PointerForm::Str);
        interns.intern_type(mut_d);

        let mut b = FuncBuilder::new(
            item(910),
            Signature {
                arguments: vec![t_ref_str, t_mut_str, t_bool],
                result: t_bool,
                abi: AbiSignature::default(),
            },
        );
        let p_key = b.param(t_ref_str, NO_ORIGIN);
        let p_mut_key = b.param(t_mut_str, NO_ORIGIN);
        let p_cond = b.param(t_bool, NO_ORIGIN);
        let e = FuncBuilder::ENTRY;
        let bb_lp = b.block();
        let bb_exit = b.block();

        // Positive 1: two immutable reborrows `&*p_key`.
        let r1 = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(p_key),
                path: vec![Proj::Deref],
                mutable: false,
            },
            t_ref_str,
            NO_ORIGIN,
        );
        let r2 = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(p_key),
                path: vec![Proj::Deref],
                mutable: false,
            },
            t_ref_str,
            NO_ORIGIN,
        );
        // Negative 1: reborrow from `&mut str` MUST fail closed.
        let r_mut = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(p_mut_key),
                path: vec![Proj::Deref],
                mutable: false,
            },
            t_ref_str,
            NO_ORIGIN,
        );
        // Positive 2: write-once non-cyclic `&str` cell.
        let c_once = b.cell(t_ref_str, false, NO_ORIGIN);
        b.effect(e, OpKind::CellAlloc(c_once), NO_ORIGIN);
        b.effect(
            e,
            OpKind::CellStore {
                cell: c_once,
                v: p_key,
            },
            NO_ORIGIN,
        );
        let cl_once = b.op(e, OpKind::CellLoad(c_once), t_ref_str, NO_ORIGIN);
        // Negative 2: twice-stored `&str` cell MUST fail closed.
        let c_twice = b.cell(t_ref_str, false, NO_ORIGIN);
        b.effect(e, OpKind::CellAlloc(c_twice), NO_ORIGIN);
        b.effect(
            e,
            OpKind::CellStore {
                cell: c_twice,
                v: p_key,
            },
            NO_ORIGIN,
        );
        b.effect(
            e,
            OpKind::CellStore {
                cell: c_twice,
                v: p_key,
            },
            NO_ORIGIN,
        );
        let cl_twice = b.op(e, OpKind::CellLoad(c_twice), t_ref_str, NO_ORIGIN);
        // Negative 3: single `CellStore` inside a loop cycle MUST fail closed.
        let c_loop = b.cell(t_ref_str, false, NO_ORIGIN);
        b.effect(e, OpKind::CellAlloc(c_loop), NO_ORIGIN);
        b.terminate(e, RTerm::Goto(BlockTarget::bare(bb_lp)));
        b.effect(
            bb_lp,
            OpKind::CellStore {
                cell: c_loop,
                v: p_key,
            },
            NO_ORIGIN,
        );
        let cl_loop = b.op(bb_lp, OpKind::CellLoad(c_loop), t_ref_str, NO_ORIGIN);
        b.terminate(
            bb_lp,
            RTerm::Switch {
                scrut: p_cond,
                scrut_ty: t_bool,
                cases: vec![SwitchCase::bare(1, bb_lp)],
                default: BlockTarget::bare(bb_exit),
            },
        );
        b.terminate(bb_exit, RTerm::Return(Some(p_cond)));
        let func = b.finish();

        let mut plan = Plan::default();
        for v in [r1, r2, r_mut, cl_once, cl_twice, cl_loop] {
            plan.inline.insert(v);
        }
        let opts = Opts::default().with_optimized();
        let summary = empty_summary();
        let plans = crate::lower::WholeProgramPlans::default();
        let cx = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &plans,
                str_repr: crate::lower::StrWireRepr::Bytes,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        assert_eq!(
            canonical_bstr_out_key(&cx, r1),
            Some(BstrOutKey::StrVal(p_key))
        );
        assert_eq!(
            canonical_bstr_out_key(&cx, r1),
            canonical_bstr_out_key(&cx, r2)
        );
        assert_eq!(
            canonical_bstr_out_key(&cx, cl_once),
            Some(BstrOutKey::CellStrVal(c_once))
        );
        assert_eq!(
            canonical_bstr_out_key(&cx, r_mut),
            None,
            "&*mut_key reborrow MUST fail closed"
        );
        assert_eq!(
            canonical_bstr_out_key(&cx, cl_twice),
            None,
            "twice-stored cell MUST fail closed"
        );
        assert_eq!(
            canonical_bstr_out_key(&cx, cl_loop),
            None,
            "cyclic-block CellStore MUST fail closed"
        );
    }

    #[test]
    fn dead_temp_assign_cross_block_dag_forwards_and_fails_closed() {
        use mires_jir_ssa::repr::{BlockTarget, SwitchCase};
        let mut interns = Interns::default();
        let t_bool = TypeId(1);
        let t_js = TypeId(2);
        let t_str = TypeId(3);
        let t_ref_str = TypeId(4);
        interns.intern_type(type_desc(t_bool, TypeKind::Bool, false, false));
        interns.intern_type(type_desc(
            t_js,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            false,
            false,
        ));
        interns.intern_type(type_desc(t_str, TypeKind::Str, false, false));
        let mut ref_d = type_desc(
            t_ref_str,
            TypeKind::Reference {
                mutable: false,
                pointee: t_str,
            },
            false,
            false,
        );
        ref_d.js.shape =
            mires_object::jir::types::JsShape::Pointer(mires_object::jir::types::PointerForm::Str);
        interns.intern_type(ref_d);

        let s_obj = interns.intern_str(HostIntrinsic::ObjLit.section_name());
        let s_pset = interns.intern_str(HostIntrinsic::PropSet.section_name());
        let s_assign = interns.intern_str("ext_obj_assign");
        let b_assign = interns.intern_bytes(b"3.c-.-.0,13.Object.assign");
        let k_id = interns.intern_str("id");
        let k_late = interns.intern_str("late");
        let s_throw = interns.intern_str("maybe_throw");

        #[derive(Clone, Copy)]
        enum Case {
            ValidDag,
            ThrowingOpBetween,
            LateTargetPropSet,
            EarlyExit,
        }

        let run_case = |case: Case| -> Option<ValueId> {
            let mut b = FuncBuilder::new(
                item(920),
                Signature {
                    arguments: vec![t_bool, t_js],
                    result: t_js,
                    abi: AbiSignature::default(),
                },
            );
            let p_cond = b.param(t_bool, NO_ORIGIN);
            let p_val = b.param(t_js, NO_ORIGIN);
            let e = FuncBuilder::ENTRY;
            let bb_then = b.block();
            let bb_else = b.block();
            let bb_merge = b.block();

            let mk_marker =
                |h: u64, section: mires_object::jir::StrId, args: Vec<ValueId>| OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(h),
                        link_name: section,
                    },
                    args,
                    semantic: CallSemantic::Host(HostPayload::Marker {
                        section,
                        def: def(h),
                        helpers: Vec::new(),
                    }),
                    track_caller: CallerLocation::None,
                };
            let target = b.op(e, mk_marker(1, s_obj, Vec::new()), t_js, NO_ORIGIN);
            let temp = b.op(e, mk_marker(2, s_obj, Vec::new()), t_js, NO_ORIGIN);
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: p_cond,
                    scrut_ty: t_bool,
                    cases: vec![SwitchCase::bare(1, bb_then)],
                    default: BlockTarget::bare(bb_else),
                },
            );
            let k1 = b.op(
                bb_then,
                OpKind::Const(ConstTree::Str(k_id)),
                t_ref_str,
                NO_ORIGIN,
            );
            b.effect(
                bb_then,
                mk_marker(3, s_pset, vec![temp, k1, p_val]),
                NO_ORIGIN,
            );
            if matches!(case, Case::ThrowingOpBetween) {
                b.effect(
                    bb_then,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: item(9),
                            link_name: s_throw,
                        },
                        args: Vec::new(),
                        semantic: CallSemantic::Ordinary,
                        track_caller: CallerLocation::None,
                    },
                    NO_ORIGIN,
                );
            }
            b.terminate(bb_then, RTerm::Goto(BlockTarget::bare(bb_merge)));
            if matches!(case, Case::EarlyExit) {
                b.terminate(bb_else, RTerm::Return(Some(target)));
            } else {
                b.terminate(bb_else, RTerm::Goto(BlockTarget::bare(bb_merge)));
            }
            if matches!(case, Case::LateTargetPropSet) {
                let k2 = b.op(
                    bb_merge,
                    OpKind::Const(ConstTree::Str(k_late)),
                    t_ref_str,
                    NO_ORIGIN,
                );
                b.effect(
                    bb_merge,
                    mk_marker(4, s_pset, vec![target, k2, p_val]),
                    NO_ORIGIN,
                );
            }
            let assigned = b.op(
                bb_merge,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(5),
                        link_name: s_assign,
                    },
                    args: vec![target, temp],
                    semantic: CallSemantic::Host(HostPayload::Extern(b_assign)),
                    track_caller: CallerLocation::None,
                },
                t_js,
                NO_ORIGIN,
            );
            b.terminate(bb_merge, RTerm::Return(Some(assigned)));
            let func = b.finish();
            let plan = Plan::default();
            let opts = Opts::default().with_optimized();
            let summary = empty_summary();
            let plans = crate::lower::WholeProgramPlans::default();
            let cx = JsCx::for_test(
                &func,
                &plan,
                &interns.types,
                &interns,
                &opts,
                &summary,
                crate::lower::js::TestLowerConfig {
                    plans: &plans,
                    ..crate::lower::js::TestLowerConfig::default()
                },
            );
            dead_temp_assign_target_for_obj_lit(&cx, temp).map(|_| target)
        };

        assert!(
            run_case(Case::ValidDag).is_some(),
            "cross-block conditional PropSet in acyclic DAG must forward onto target"
        );
        assert!(
            run_case(Case::ThrowingOpBetween).is_none(),
            "throwing call after cross-block PropSet MUST fail closed"
        );
        assert!(
            run_case(Case::LateTargetPropSet).is_none(),
            "target PropSet after forwarded write MUST fail closed (property order)"
        );
        assert!(
            run_case(Case::EarlyExit).is_none(),
            "early return skipping assign_bb MUST fail closed"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests streamlined BoxRef read-only fast path, fail-closed effect callee, non-escaping CallbackScoped in loop, and direct-snapshot Callback0"
    )]
    fn streamlined_box_ref_and_scoped_callback_elide_overhead_and_fail_closed() {
        use mires_jir_ssa::repr::{BlockTarget, SwitchCase};
        let mut interns = Interns::default();
        let t_bool = TypeId(1);
        let t_u32 = TypeId(2);
        let t_ref_u32 = TypeId(3);
        let t_box_u32 = TypeId(4);
        let t_fn_ro = TypeId(5);
        let t_fn_eff = TypeId(6);
        let t_closure = TypeId(7);
        let t_scope = TypeId(8);
        let s_box = interns.intern_str("HostBox");

        interns.intern_type(type_desc(t_bool, TypeKind::Bool, false, false));
        interns.intern_type(type_desc(
            t_u32,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            false,
            false,
        ));
        interns.intern_type(type_desc(
            t_ref_u32,
            TypeKind::Reference {
                mutable: false,
                pointee: t_u32,
            },
            false,
            false,
        ));
        interns.intern_type(TypeDescriptor {
            id: t_box_u32,
            name: Some(s_box),
            kind: TypeKind::Adt {
                def: def(10),
                args: vec![t_u32],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_box,
                    fields: mires_object::index_vec::IndexVec::new(),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(t_box_u32),
        });
        interns.intern_type(type_desc(
            t_fn_ro,
            TypeKind::FnDef {
                def: def(11),
                sig: mires_object::jir::SigId(0),
                instance: None,
            },
            false,
            false,
        ));
        interns.intern_type(type_desc(
            t_fn_eff,
            TypeKind::FnDef {
                def: def(12),
                sig: mires_object::jir::SigId(0),
                instance: None,
            },
            false,
            false,
        ));
        interns.intern_type(type_desc(
            t_closure,
            TypeKind::Closure {
                def: def(13),
                upvars: vec![t_u32],
                fn_pointer_shim: None,
            },
            true,
            false,
        ));
        interns.intern_type(type_desc(
            t_scope,
            TypeKind::Closure {
                def: def(14),
                upvars: vec![t_u32],
                fn_pointer_shim: None,
            },
            true,
            false,
        ));

        let mut items = ItemIndex::new();
        items.insert(
            ItemId {
                definition: def(11),
                instantiation: t_fn_ro.0,
            },
            ItemEntry {
                name: "ro_len".to_owned(),
                params: Some(1),
                result: Some(t_u32),
                arguments: vec![t_ref_u32],
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: Some(StandardOperation::VecLen),
            },
        );
        items.insert(
            ItemId {
                definition: def(12),
                instantiation: t_fn_eff.0,
            },
            ItemEntry {
                name: "effect_fn".to_owned(),
                params: Some(1),
                result: Some(t_u32),
                arguments: vec![t_ref_u32],
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
        items.insert(
            ItemId {
                definition: def(13),
                instantiation: t_closure.0,
            },
            ItemEntry {
                name: "cb_body".to_owned(),
                params: Some(1),
                result: Some(t_u32),
                arguments: vec![t_closure],
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
        items.insert(
            ItemId {
                definition: def(14),
                instantiation: t_scope.0,
            },
            ItemEntry {
                name: "scope_body".to_owned(),
                params: Some(2),
                result: Some(t_u32),
                arguments: vec![t_scope, t_u32],
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );

        let s_boxref = interns.intern_str(HostIntrinsic::BoxRef.section_name());
        let s_scoped = interns.intern_str(HostIntrinsic::CallbackScoped.section_name());
        let s_cb0 = interns.intern_str(HostIntrinsic::Callback0.section_name());

        let lower_box_ref = |fn_ty: TypeId| -> String {
            let mut b = FuncBuilder::new(
                item(930),
                Signature {
                    arguments: vec![t_box_u32, fn_ty],
                    result: t_u32,
                    abi: AbiSignature::default(),
                },
            );
            let p_cell = b.param(t_box_u32, NO_ORIGIN);
            let p_fn = b.param(fn_ty, NO_ORIGIN);
            let e = FuncBuilder::ENTRY;
            let res = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(1),
                        link_name: s_boxref,
                    },
                    args: vec![p_cell, p_fn],
                    semantic: CallSemantic::Host(HostPayload::Marker {
                        section: s_boxref,
                        def: def(1),
                        helpers: Vec::new(),
                    }),
                    track_caller: CallerLocation::None,
                },
                t_u32,
                NO_ORIGIN,
            );
            b.terminate(e, RTerm::Return(Some(res)));
            let func = b.finish();
            let mut plan = Plan::default();
            plan.names.insert(p_cell, "c".to_owned());
            plan.names.insert(p_fn, "f".to_owned());
            let opts = Opts::default().with_optimized();
            let summary = empty_summary();
            let plans = crate::lower::WholeProgramPlans {
                items: &items,
                ..crate::lower::WholeProgramPlans::default()
            };
            let mut cx = JsCx::for_test(
                &func,
                &plan,
                &interns.types,
                &interns,
                &opts,
                &summary,
                crate::lower::js::TestLowerConfig {
                    plans: &plans,
                    ..crate::lower::js::TestLowerConfig::default()
                },
            );
            let op = &func.blocks[FuncBuilder::ENTRY].plain_ops[0];
            match lower_call_lowered(&mut cx, op).expect("lower boxref") {
                crate::lower::js::call::Lowered::Value(stmts, expr) => {
                    let mut out = stmts
                        .iter()
                        .map(jsast::stmt_to_string)
                        .collect::<Vec<_>>()
                        .join("\n");
                    out.push_str(&jsast::expr_to_string(&expr));
                    out
                }
                crate::lower::js::call::Lowered::Done(stmts) => stmts
                    .iter()
                    .map(jsast::stmt_to_string)
                    .collect::<Vec<_>>()
                    .join("\n"),
                crate::lower::js::call::Lowered::Virtual(_, _)
                | crate::lower::js::call::Lowered::Pair(_, _) => {
                    panic!("unexpected Lowered variant for BoxRef")
                }
            }
        };

        let js_ro = lower_box_ref(t_fn_ro);
        assert!(
            !js_ro.contains("try") && !js_ro.contains("$b +=") && js_ro.contains("ro_len("),
            "read-only std BoxRef callee must elide try/catch and $b counter:\n{js_ro}"
        );
        let js_eff = lower_box_ref(t_fn_eff);
        assert!(
            js_eff.contains("try") && js_eff.contains("$b +="),
            "non-readonly BoxRef callee MUST fail closed to try/catch + $b counter:\n{js_eff}"
        );

        // CallbackScoped inside a loop elides snapshot IIFE, while escaping Callback0 passes
        // inline env directly to snapshot IIFE without allocating a redundant setup temp.
        let mut b = FuncBuilder::new(
            item(931),
            Signature {
                arguments: vec![t_u32, t_bool],
                result: t_u32,
                abi: AbiSignature::default(),
            },
        );
        let p_x = b.param(t_u32, NO_ORIGIN);
        let p_cond = b.param(t_bool, NO_ORIGIN);
        let e = FuncBuilder::ENTRY;
        let lp = b.block();
        let exit = b.block();
        b.terminate(e, RTerm::Goto(BlockTarget::bare(lp)));
        let env_f = b.op(
            lp,
            OpKind::Aggregate {
                ty: t_closure,
                variant: 0,
                active_field: None,
                fields: vec![p_x],
            },
            t_closure,
            NO_ORIGIN,
        );
        let env_s = b.op(
            lp,
            OpKind::Aggregate {
                ty: t_scope,
                variant: 0,
                active_field: None,
                fields: vec![p_x],
            },
            t_scope,
            NO_ORIGIN,
        );
        let scoped_res = b.op(
            lp,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(2),
                    link_name: s_scoped,
                },
                args: vec![env_f, env_s],
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section: s_scoped,
                    def: def(2),
                    helpers: Vec::new(),
                }),
                track_caller: CallerLocation::None,
            },
            t_u32,
            NO_ORIGIN,
        );
        let env_esc = b.op(
            lp,
            OpKind::Aggregate {
                ty: t_closure,
                variant: 0,
                active_field: None,
                fields: vec![p_x],
            },
            t_closure,
            NO_ORIGIN,
        );
        let _esc_res = b.op(
            lp,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(3),
                    link_name: s_cb0,
                },
                args: vec![env_esc],
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section: s_cb0,
                    def: def(3),
                    helpers: Vec::new(),
                }),
                track_caller: CallerLocation::None,
            },
            t_u32,
            NO_ORIGIN,
        );
        b.terminate(
            lp,
            RTerm::Switch {
                scrut: p_cond,
                scrut_ty: t_bool,
                cases: vec![SwitchCase::bare(1, lp)],
                default: BlockTarget::bare(exit),
            },
        );
        b.terminate(exit, RTerm::Return(Some(scoped_res)));
        let func = b.finish();
        let mut plan = Plan::default();
        plan.names.insert(p_x, "x".to_owned());
        plan.inline.insert(env_f);
        plan.inline.insert(env_s);
        plan.inline.insert(env_esc);
        let opts = Opts::default().with_optimized();
        let summary = empty_summary();
        let plans = crate::lower::WholeProgramPlans {
            items: &items,
            ..crate::lower::WholeProgramPlans::default()
        };
        let mut cx = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &plans,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        let scoped_js = jsast::expr_to_string(
            &lower_call(&mut cx, &func.blocks[lp].plain_ops[2]).expect("lower scoped"),
        );
        assert!(
            !scoped_js.contains("$c =>") && !scoped_js.contains("($c) =>"),
            "CallbackScoped inside a loop must omit cycle snapshot IIFE:\n{scoped_js}"
        );
        let esc_js = jsast::expr_to_string(
            &lower_call(&mut cx, &func.blocks[lp].plain_ops[4]).expect("lower escaping cb0"),
        );
        assert!(
            esc_js.contains("($c) =>") && !esc_js.contains("$t"),
            "escaping Callback0 in loop with inline no-drop env must snapshot directly without a dead $t temp:\n{esc_js}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests Wave 6 Task 4a/4b/4c/4d positive fast paths and fail-closed negative guards in host.rs"
    )]
    fn wave6_host_assign_identity_box_ref_drop_elision_and_bstr_cse() {
        use mires_jir_ssa::repr::{BlockTarget, Proj, Root, SwitchCase};
        use mires_object::index_vec::IndexVec;
        use mires_object::item::JsName;
        use mires_object::jir::semantic::{BinaryOp, CastKind, ConstTree};
        use mires_object::jir::types::{
            FieldDescriptor, FieldKey, HeapAllocator, IntWidth, JsShape, NominalAbi,
            PinnedBoundary, PointerForm, StructBoundaryKind, StructCandidate, StructMeta,
        };
        use std::collections::BTreeMap;
        use std::num::NonZeroU64;

        let mut interns = Interns::default();
        let t_unit = TypeId(1);
        let t_bool = TypeId(2);
        let t_u32 = TypeId(3);
        let t_js = TypeId(4);
        let t_str = TypeId(5);
        let t_ref_str = TypeId(6);
        let t_box_u32 = TypeId(7);
        let t_fn_rc_mut = TypeId(8);
        let t_fn_str_eq = TypeId(9);
        let t_fn_ord = TypeId(10);
        let t_map_nodrop = TypeId(11);
        let t_map_drop = TypeId(12);
        let t_custom_drop = TypeId(13);
        let t_cell_u32 = TypeId(14);
        let t_cell_drop = TypeId(15);
        let t_dyn_fn = TypeId(16);
        let t_box_dyn = TypeId(17);
        let t_concrete_fn = TypeId(18);
        let t_box_concrete = TypeId(19);
        let t_closure_ok = TypeId(20);
        let t_closure_bad = TypeId(21);
        let t_entry = TypeId(22);
        let t_slice_entry = TypeId(23);
        let t_ref_slice_entry = TypeId(24);
        let t_mut_slice_entry = TypeId(25);
        let t_ref_entry = TypeId(26);
        let t_ptr_entry = TypeId(27);
        let t_vec_entry = TypeId(28);
        let t_ref_vec_entry = TypeId(29);
        let t_owner = TypeId(30);
        let t_ref_owner = TypeId(31);
        let t_mut_owner = TypeId(32);

        let mk_freeze = |mut d: TypeDescriptor| {
            d.js.is_freeze = true;
            d
        };

        interns.intern_type(TypeDescriptor {
            id: t_unit,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::sized(0, NonZeroU64::new(1).unwrap()),
            js: JsFacts {
                is_freeze: true,
                ..JsFacts::plain(t_unit)
            },
        });
        interns.intern_type(mk_freeze(type_desc(t_bool, TypeKind::Bool, false, false)));
        interns.intern_type(mk_freeze(type_desc(
            t_u32,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            false,
            false,
        )));
        interns.intern_type(mk_freeze(type_desc(
            t_js,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            false,
            false,
        )));
        interns.intern_type(mk_freeze(type_desc(t_str, TypeKind::Str, false, false)));
        let mut d_ref_str = mk_freeze(type_desc(
            t_ref_str,
            TypeKind::Reference {
                mutable: false,
                pointee: t_str,
            },
            false,
            false,
        ));
        d_ref_str.js.shape = JsShape::Pointer(PointerForm::Str);
        interns.intern_type(d_ref_str);

        // --- 4a: Object.assign forwarding peels pure identity RawToJs/RawFromJs/OpaqueToJs/OpaqueFromJs ---
        let s_obj = interns.intern_str(HostIntrinsic::ObjLit.section_name());
        let s_pset = interns.intern_str(HostIntrinsic::PropSet.section_name());
        let s_raw_to = interns.intern_str(HostIntrinsic::RawToJs.section_name());
        let s_raw_from = interns.intern_str(HostIntrinsic::RawFromJs.section_name());
        let s_opaque_to = interns.intern_str(HostIntrinsic::OpaqueToJs.section_name());
        let s_opaque_from = interns.intern_str(HostIntrinsic::OpaqueFromJs.section_name());
        let s_assign = interns.intern_str("ext_obj_assign");
        let b_assign = interns.intern_bytes(b"3.c-.-.0,13.Object.assign");
        let k_id = interns.intern_str("id");

        #[derive(Clone, Copy)]
        enum IdentityCase {
            PureIdentityChain,
            UnboxBoxHelperFailsClosed,
            ZstTransferFailsClosed,
        }
        let run_4a = |case: IdentityCase| -> bool {
            let mut b = FuncBuilder::new(
                item(940),
                Signature {
                    arguments: vec![t_bool, t_js],
                    result: t_js,
                    abi: AbiSignature::default(),
                },
            );
            let p_cond = b.param(t_bool, NO_ORIGIN);
            let p_val = b.param(t_js, NO_ORIGIN);
            let e = FuncBuilder::ENTRY;
            let bb_then = b.block();
            let bb_else = b.block();
            let bb_merge = b.block();
            let mk_host = |h: u64,
                           section: mires_object::jir::StrId,
                           args: Vec<ValueId>,
                           marker_def: DefinitionId| {
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(h),
                        link_name: section,
                    },
                    args,
                    semantic: CallSemantic::Host(HostPayload::Marker {
                        section,
                        def: marker_def,
                        helpers: Vec::new(),
                    }),
                    track_caller: CallerLocation::None,
                }
            };
            let target = b.op(e, mk_host(1, s_obj, Vec::new(), def(1)), t_js, NO_ORIGIN);
            let temp = b.op(e, mk_host(2, s_obj, Vec::new(), def(2)), t_js, NO_ORIGIN);
            let wrapped = match case {
                IdentityCase::PureIdentityChain => {
                    let w1 = b.op(e, mk_host(3, s_raw_to, vec![temp], def(3)), t_js, NO_ORIGIN);
                    let w2 = b.op(e, mk_host(4, s_raw_from, vec![w1], def(4)), t_js, NO_ORIGIN);
                    let w3 = b.op(
                        e,
                        mk_host(5, s_opaque_to, vec![w2], def(5)),
                        t_js,
                        NO_ORIGIN,
                    );
                    b.op(
                        e,
                        mk_host(6, s_opaque_from, vec![w3], def(6)),
                        t_js,
                        NO_ORIGIN,
                    )
                }
                IdentityCase::UnboxBoxHelperFailsClosed => b.op(
                    e,
                    mk_host(
                        3,
                        s_raw_to,
                        vec![temp],
                        crate::lower::js::host_box::UnboxBoxMarker::NativeStringNew.def_id(),
                    ),
                    t_js,
                    NO_ORIGIN,
                ),
                IdentityCase::ZstTransferFailsClosed => b.op(
                    e,
                    mk_host(3, s_raw_to, vec![temp], def(3)),
                    t_unit,
                    NO_ORIGIN,
                ),
            };
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: p_cond,
                    scrut_ty: t_bool,
                    cases: vec![SwitchCase::bare(1, bb_then)],
                    default: BlockTarget::bare(bb_else),
                },
            );
            let k1 = b.op(
                bb_then,
                OpKind::Const(ConstTree::Str(k_id)),
                t_ref_str,
                NO_ORIGIN,
            );
            b.effect(
                bb_then,
                mk_host(7, s_pset, vec![wrapped, k1, p_val], def(7)),
                NO_ORIGIN,
            );
            b.terminate(bb_then, RTerm::Goto(BlockTarget::bare(bb_merge)));
            b.terminate(bb_else, RTerm::Goto(BlockTarget::bare(bb_merge)));
            let assigned = b.op(
                bb_merge,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(8),
                        link_name: s_assign,
                    },
                    args: vec![target, wrapped],
                    semantic: CallSemantic::Host(HostPayload::Extern(b_assign)),
                    track_caller: CallerLocation::None,
                },
                t_js,
                NO_ORIGIN,
            );
            b.terminate(bb_merge, RTerm::Return(Some(assigned)));
            let func = b.finish();
            let plan = Plan::default();
            let opts = Opts::default().with_optimized();
            let summary = empty_summary();
            let plans = crate::lower::WholeProgramPlans::default();
            let cx = JsCx::for_test(
                &func,
                &plan,
                &interns.types,
                &interns,
                &opts,
                &summary,
                crate::lower::js::TestLowerConfig {
                    plans: &plans,
                    ..crate::lower::js::TestLowerConfig::default()
                },
            );
            dead_temp_assign_target_for_obj_lit(&cx, temp).is_some()
        };
        assert!(
            run_4a(IdentityCase::PureIdentityChain),
            "4a: cross-block Object.assign forwarding must peel RawToJs/RawFromJs/OpaqueToJs/OpaqueFromJs"
        );
        assert!(
            !run_4a(IdentityCase::UnboxBoxHelperFailsClosed),
            "4a: RawToJs carrying UnboxBoxMarker MUST fail closed"
        );
        assert!(
            !run_4a(IdentityCase::ZstTransferFailsClosed),
            "4a: ZST RawToJs transfer MUST fail closed"
        );

        // --- 4b: streamlined BoxRef admits non-reentrant RefCellBorrowMut & StrEq, fails closed on ordinary ---
        let s_box = interns.intern_str("HostBox");
        interns.intern_type(TypeDescriptor {
            id: t_box_u32,
            name: Some(s_box),
            kind: TypeKind::Adt {
                def: def(10),
                args: vec![t_u32],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_box,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(t_box_u32),
        });
        for (ty, d) in [(t_fn_rc_mut, 11), (t_fn_str_eq, 12), (t_fn_ord, 13)] {
            interns.intern_type(type_desc(
                ty,
                TypeKind::FnDef {
                    def: def(d),
                    sig: mires_object::jir::SigId(0),
                    instance: None,
                },
                false,
                false,
            ));
        }
        let mut items = ItemIndex::new();
        let rc_item = ItemId {
            definition: def(11),
            instantiation: t_fn_rc_mut.0,
        };
        items.insert(
            rc_item,
            ItemEntry {
                name: "refcell_borrow_mut".to_owned(),
                params: Some(1),
                result: Some(t_u32),
                arguments: vec![t_u32],
                caller_location: false,
                caller_location_def: None,
                is_core: true,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
        let str_eq_item = ItemId {
            definition: def(12),
            instantiation: t_fn_str_eq.0,
        };
        items.insert(
            str_eq_item,
            ItemEntry {
                name: "str_eq_fn".to_owned(),
                params: Some(1),
                result: Some(t_bool),
                arguments: vec![t_u32],
                caller_location: false,
                caller_location_def: None,
                is_core: true,
                is_zst_closure_receiver: false,
                standard: Some(StandardOperation::StrEq),
            },
        );
        let ord_item = ItemId {
            definition: def(13),
            instantiation: t_fn_ord.0,
        };
        items.insert(
            ord_item,
            ItemEntry {
                name: "ordinary_user_fn".to_owned(),
                params: Some(1),
                result: Some(t_u32),
                arguments: vec![t_u32],
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
        let mut rc_cell_ops = BTreeMap::new();
        rc_cell_ops.insert(
            JsName::from("refcell_borrow_mut"),
            crate::plan::rc_cell::RcCellInlineOp {
                op: StandardOperation::RefCellBorrowMut,
                payload_indirect: false,
                payload_zst: false,
                rc_payload: None,
                rc_direct: false,
                guard_direct: false,
                lock_ok_repr: None,
            },
        );
        let s_boxref = interns.intern_str(HostIntrinsic::BoxRef.section_name());
        let run_4b = |fn_ty: TypeId| -> String {
            let mut b = FuncBuilder::new(
                item(941),
                Signature {
                    arguments: vec![t_box_u32, fn_ty],
                    result: t_u32,
                    abi: AbiSignature::default(),
                },
            );
            let p_cell = b.param(t_box_u32, NO_ORIGIN);
            let p_fn = b.param(fn_ty, NO_ORIGIN);
            let e = FuncBuilder::ENTRY;
            let res = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(1),
                        link_name: s_boxref,
                    },
                    args: vec![p_cell, p_fn],
                    semantic: CallSemantic::Host(HostPayload::Marker {
                        section: s_boxref,
                        def: def(1),
                        helpers: Vec::new(),
                    }),
                    track_caller: CallerLocation::None,
                },
                t_u32,
                NO_ORIGIN,
            );
            b.terminate(e, RTerm::Return(Some(res)));
            let func = b.finish();
            let mut plan = Plan::default();
            plan.names.insert(p_cell, "c".to_owned());
            plan.names.insert(p_fn, "f".to_owned());
            let opts = Opts::default().with_optimized();
            let summary = empty_summary();
            let mut plans = crate::lower::WholeProgramPlans {
                items: &items,
                ..crate::lower::WholeProgramPlans::default()
            };
            plans.repr.rc_cell_ops = Some(&rc_cell_ops);
            let mut cx = JsCx::for_test(
                &func,
                &plan,
                &interns.types,
                &interns,
                &opts,
                &summary,
                crate::lower::js::TestLowerConfig {
                    plans: &plans,
                    ..crate::lower::js::TestLowerConfig::default()
                },
            );
            match lower_call_lowered(&mut cx, &func.blocks[e].plain_ops[0]).expect("boxref") {
                crate::lower::js::call::Lowered::Value(stmts, expr) => {
                    let mut out = stmts
                        .iter()
                        .map(jsast::stmt_to_string)
                        .collect::<Vec<_>>()
                        .join("\n");
                    out.push_str(&jsast::expr_to_string(&expr));
                    out
                }
                crate::lower::js::call::Lowered::Done(stmts) => stmts
                    .iter()
                    .map(jsast::stmt_to_string)
                    .collect::<Vec<_>>()
                    .join("\n"),
                _ => panic!("unexpected BoxRef lowering"),
            }
        };
        let js_rc_mut = run_4b(t_fn_rc_mut);
        assert!(
            !js_rc_mut.contains("try") && !js_rc_mut.contains("$b +="),
            "4b: RefCellBorrowMut BoxRef callee must streamline without try/catch or $b counter:\n{js_rc_mut}"
        );
        let js_str_eq = run_4b(t_fn_str_eq);
        assert!(
            !js_str_eq.contains("try") && !js_str_eq.contains("$b +="),
            "4b: StrEq BoxRef callee must streamline without try/catch or $b counter:\n{js_str_eq}"
        );
        let js_ord = run_4b(t_fn_ord);
        assert!(
            js_ord.contains("try") && js_ord.contains("$b +="),
            "4b: ordinary user BoxRef callee MUST fail closed to try/catch + $b counter:\n{js_ord}"
        );

        // --- 4c: FinalizationRegistry observable-drop elision ---
        let s_map = interns.intern_str("BTreeMap");
        let s_custom = interns.intern_str("CustomDrop");
        let s_ucell = interns.intern_str("UnsafeCell");
        let s_box_std = interns.intern_str("Box");
        let mut d_custom = type_desc(
            t_custom_drop,
            TypeKind::Adt {
                def: def(20),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_custom,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            true,
            true,
        );
        d_custom.layout.drop = mires_object::jir::types::DropKind::Own;
        interns.intern_type(d_custom);

        let mk_map = |id: TypeId, val_ty: TypeId| TypeDescriptor {
            id,
            name: Some(s_map),
            kind: TypeKind::Adt {
                def: def(21),
                args: vec![t_u32, val_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_map,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts {
                drop: mires_object::jir::types::DropKind::Own,
                ..LayoutFacts::sized(8, NonZeroU64::new(4).unwrap())
            },
            js: JsFacts {
                is_indirect: true,
                is_freeze: true,
                ..JsFacts::plain(id)
            },
        };
        interns.intern_type(mk_map(t_map_nodrop, t_u32));
        interns.intern_type(mk_map(t_map_drop, t_custom_drop));

        // !Freeze Cell<u32> (no drop) vs !Freeze UnsafeCell<CustomDrop> (droppable)
        let mk_ucell = |id: TypeId, inner: TypeId, drop: bool| TypeDescriptor {
            id,
            name: Some(s_ucell),
            kind: TypeKind::Adt {
                def: def(22),
                args: vec![inner],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_ucell,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: inner,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts {
                drop: if drop {
                    mires_object::jir::types::DropKind::Structural
                } else {
                    mires_object::jir::types::DropKind::None
                },
                ..LayoutFacts::sized(4, NonZeroU64::new(4).unwrap())
            },
            js: JsFacts {
                is_indirect: true,
                is_freeze: false,
                ..JsFacts::plain(id)
            },
        };
        interns.intern_type(mk_ucell(t_cell_u32, t_u32, false));
        interns.intern_type(mk_ucell(t_cell_drop, t_custom_drop, true));

        interns.intern_type(type_desc(
            t_dyn_fn,
            TypeKind::Dynamic {
                principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(def(
                    23,
                ))),
                auto: Vec::new(),
            },
            true,
            true,
        ));
        let mk_box = |id: TypeId, inner: TypeId| {
            let mut d = type_desc(
                id,
                TypeKind::Adt {
                    def: def(24),
                    args: vec![inner],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_box_std,
                        fields: IndexVec::new(),
                        meta: StructMeta {
                            boundary_kind: StructBoundaryKind::Box(HeapAllocator::Global),
                            candidate: StructCandidate::Box(HeapAllocator::Global),
                            ..StructMeta::default()
                        },
                    },
                },
                true,
                true,
            );
            d.js.is_freeze = true;
            d
        };
        interns.intern_type(mk_box(t_box_dyn, t_dyn_fn));
        interns.intern_type(mk_freeze(type_desc(
            t_concrete_fn,
            TypeKind::Closure {
                def: def(25),
                upvars: vec![t_u32],
                fn_pointer_shim: None,
            },
            true,
            false,
        )));
        interns.intern_type(mk_box(t_box_concrete, t_concrete_fn));
        interns.intern_type(TypeDescriptor {
            id: t_closure_ok,
            name: None,
            kind: TypeKind::Closure {
                def: def(26),
                upvars: vec![t_cell_u32, t_box_dyn],
                fn_pointer_shim: None,
            },
            layout: LayoutFacts {
                drop: mires_object::jir::types::DropKind::Structural,
                ..LayoutFacts::sized(8, NonZeroU64::new(4).unwrap())
            },
            js: JsFacts {
                is_indirect: true,
                is_freeze: false,
                ..JsFacts::plain(t_closure_ok)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: t_closure_bad,
            name: None,
            kind: TypeKind::Closure {
                def: def(27),
                upvars: vec![t_cell_drop, t_box_dyn],
                fn_pointer_shim: None,
            },
            layout: LayoutFacts {
                drop: mires_object::jir::types::DropKind::Structural,
                ..LayoutFacts::sized(8, NonZeroU64::new(4).unwrap())
            },
            js: JsFacts {
                is_indirect: true,
                is_freeze: false,
                ..JsFacts::plain(t_closure_bad)
            },
        });

        let mut committed = BTreeMap::new();
        committed.insert(
            t_map_nodrop,
            crate::lower::semantic_ops::map::NativeCollectionKind::BTreeMap,
        );
        committed.insert(
            t_map_drop,
            crate::lower::semantic_ops::map::NativeCollectionKind::BTreeMap,
        );

        let mut b4c = FuncBuilder::new(
            item(942),
            Signature {
                arguments: vec![t_cell_u32, t_cell_drop, t_box_concrete],
                result: t_unit,
                abi: AbiSignature::default(),
            },
        );
        let p_c_u32 = b4c.param(t_cell_u32, NO_ORIGIN);
        let p_c_drop = b4c.param(t_cell_drop, NO_ORIGIN);
        let p_box_conc = b4c.param(t_box_concrete, NO_ORIGIN);
        let e4c = FuncBuilder::ENTRY;
        let unsized_box = b4c.op(
            e4c,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: p_box_conc,
                from: t_box_concrete,
                to: t_box_dyn,
            },
            t_box_dyn,
            NO_ORIGIN,
        );
        let cell_box = b4c.cell(t_box_dyn, false, NO_ORIGIN);
        b4c.effect(
            e4c,
            OpKind::CellStore {
                cell: cell_box,
                v: unsized_box,
            },
            NO_ORIGIN,
        );
        let loaded_box = b4c.op(e4c, OpKind::CellLoad(cell_box), t_box_dyn, NO_ORIGIN);
        let agg_ok = b4c.op(
            e4c,
            OpKind::Aggregate {
                ty: t_closure_ok,
                variant: 0,
                active_field: None,
                fields: vec![p_c_u32, loaded_box],
            },
            t_closure_ok,
            NO_ORIGIN,
        );
        let agg_bad = b4c.op(
            e4c,
            OpKind::Aggregate {
                ty: t_closure_bad,
                variant: 0,
                active_field: None,
                fields: vec![p_c_drop, loaded_box],
            },
            t_closure_bad,
            NO_ORIGIN,
        );
        b4c.terminate(e4c, RTerm::Return(None));
        let func4c = b4c.finish();
        let plan4c = Plan::default();
        let opts = Opts::default().with_optimized();
        let summary = empty_summary();
        let heap4c = crate::analysis::heap::HeapPlan::default()
            .with_typed_heap_mode(crate::analysis::heap::TypedHeapMode::Unregistered)
            .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::None);
        let mut plans4c = crate::lower::WholeProgramPlans {
            heap: &heap4c,
            ..crate::lower::WholeProgramPlans::default()
        };
        plans4c.repr.committed_collections = Some(&committed);
        let cx4c = JsCx::for_test(
            &func4c,
            &plan4c,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &plans4c,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        assert!(
            !needs_observable_drop(&cx4c, t_map_nodrop),
            "4c: committed NativeBTreeMap<u32, u32> needs no observable drop"
        );
        assert!(
            needs_observable_drop(&cx4c, t_map_drop),
            "4c: committed NativeBTreeMap<u32, CustomDrop> MUST retain observable drop"
        );
        assert!(
            !needs_observable_drop_val(&cx4c, t_box_dyn, Some(loaded_box)),
            "4c: write-once non-cyclic CellLoad of concrete no-drop Box<dyn FnOnce()> needs no drop"
        );
        assert!(
            !needs_observable_drop_val(&cx4c, t_closure_ok, Some(agg_ok)),
            "4c: owned Aggregate with sibling no-drop !Freeze Cell<u32> + concrete no-drop Box<dyn> needs no drop"
        );
        assert!(
            needs_observable_drop_val(&cx4c, t_closure_bad, Some(agg_bad)),
            "4c: owned Aggregate with droppable !Freeze UnsafeCell<CustomDrop> MUST fail closed"
        );

        // --- 4d: BstrOutKey CSE across repeated BorrowView(Index), NativeVecAsSlice(&self.fields), Offset(Cast) ---
        let s_entry = interns.intern_str("Entry");
        let s_vec = interns.intern_str("Vec");
        let s_owner = interns.intern_str("Owner");
        let s_fields = interns.intern_str("fields");
        interns.intern_type(TypeDescriptor {
            id: t_entry,
            name: Some(s_entry),
            kind: TypeKind::Adt {
                def: def(30),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_entry,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: t_ref_str,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                is_freeze: true,
                ..JsFacts::plain(t_entry)
            },
        });
        interns.intern_type(mk_freeze(type_desc(
            t_slice_entry,
            TypeKind::Slice(t_entry),
            true,
            false,
        )));
        interns.intern_type(mk_freeze(type_desc(
            t_ref_slice_entry,
            TypeKind::Reference {
                mutable: false,
                pointee: t_slice_entry,
            },
            false,
            false,
        )));
        interns.intern_type(mk_freeze(type_desc(
            t_mut_slice_entry,
            TypeKind::Reference {
                mutable: true,
                pointee: t_slice_entry,
            },
            false,
            false,
        )));
        interns.intern_type(mk_freeze(type_desc(
            t_ref_entry,
            TypeKind::Reference {
                mutable: false,
                pointee: t_entry,
            },
            false,
            false,
        )));
        interns.intern_type(mk_freeze(type_desc(
            t_ptr_entry,
            TypeKind::RawPointer {
                mutable: false,
                pointee: t_entry,
            },
            false,
            false,
        )));
        interns.intern_type(TypeDescriptor {
            id: t_vec_entry,
            name: Some(s_vec),
            kind: TypeKind::Adt {
                def: def(31),
                args: vec![t_entry],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_vec,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(12, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                is_freeze: true,
                ..JsFacts::plain(t_vec_entry)
            },
        });
        interns.intern_type(mk_freeze(type_desc(
            t_ref_vec_entry,
            TypeKind::Reference {
                mutable: false,
                pointee: t_vec_entry,
            },
            false,
            false,
        )));
        interns.intern_type(TypeDescriptor {
            id: t_owner,
            name: Some(s_owner),
            kind: TypeKind::Adt {
                def: def(32),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_owner,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_fields),
                        ty: t_vec_entry,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(12, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                is_freeze: true,
                ..JsFacts::plain(t_owner)
            },
        });
        interns.intern_type(mk_freeze(type_desc(
            t_ref_owner,
            TypeKind::Reference {
                mutable: false,
                pointee: t_owner,
            },
            false,
            false,
        )));
        interns.intern_type(mk_freeze(type_desc(
            t_mut_owner,
            TypeKind::Reference {
                mutable: true,
                pointee: t_owner,
            },
            false,
            false,
        )));

        let mut b4d = FuncBuilder::new(
            item(943),
            Signature {
                arguments: vec![
                    t_ref_slice_entry,
                    t_mut_slice_entry,
                    t_ref_owner,
                    t_mut_owner,
                    t_u32,
                ],
                result: t_unit,
                abi: AbiSignature::default(),
            },
        );
        let p_sl = b4d.param(t_ref_slice_entry, NO_ORIGIN);
        let p_mut_sl = b4d.param(t_mut_slice_entry, NO_ORIGIN);
        let p_own = b4d.param(t_ref_owner, NO_ORIGIN);
        let p_mut_own = b4d.param(t_mut_owner, NO_ORIGIN);
        let p_idx = b4d.param(t_u32, NO_ORIGIN);
        let e4d = FuncBuilder::ENTRY;

        // (i) Two separately bound `BorrowView(p_sl, [Deref, Index(p_idx)])` -> `Field(0)`
        let elem_a = b4d.op(
            e4d,
            OpKind::BorrowView {
                root: Root::Value(p_sl),
                path: vec![Proj::Deref, Proj::Index(p_idx)],
                mutable: false,
            },
            t_ref_entry,
            NO_ORIGIN,
        );
        let str_a = b4d.op(
            e4d,
            OpKind::Field {
                base: elem_a,
                variant: None,
                field: 0,
            },
            t_ref_str,
            NO_ORIGIN,
        );
        let elem_b = b4d.op(
            e4d,
            OpKind::BorrowView {
                root: Root::Value(p_sl),
                path: vec![Proj::Deref, Proj::Index(p_idx)],
                mutable: false,
            },
            t_ref_entry,
            NO_ORIGIN,
        );
        let str_b = b4d.op(
            e4d,
            OpKind::Field {
                base: elem_b,
                variant: None,
                field: 0,
            },
            t_ref_str,
            NO_ORIGIN,
        );

        let s_vec_as_slice = interns.intern_str("vec_as_slice");
        // (ii) Two separately bound `NativeVecAsSlice(&p_own.fields)` -> `Index(p_idx)` -> `Field(0)`
        let vec_ref_a = b4d.op(
            e4d,
            OpKind::BorrowView {
                root: Root::Value(p_own),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: t_vec_entry,
                    },
                ],
                mutable: false,
            },
            t_ref_vec_entry,
            NO_ORIGIN,
        );
        let sl_field_a = b4d.op(
            e4d,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(40),
                    link_name: s_vec_as_slice,
                },
                args: vec![vec_ref_a],
                semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
                track_caller: CallerLocation::None,
            },
            t_ref_slice_entry,
            NO_ORIGIN,
        );
        let f_elem_a = b4d.op(
            e4d,
            OpKind::BorrowView {
                root: Root::Value(sl_field_a),
                path: vec![Proj::Deref, Proj::Index(p_idx)],
                mutable: false,
            },
            t_ref_entry,
            NO_ORIGIN,
        );
        let f_str_a = b4d.op(
            e4d,
            OpKind::Field {
                base: f_elem_a,
                variant: None,
                field: 0,
            },
            t_ref_str,
            NO_ORIGIN,
        );
        let vec_ref_b = b4d.op(
            e4d,
            OpKind::BorrowView {
                root: Root::Value(p_own),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: t_vec_entry,
                    },
                ],
                mutable: false,
            },
            t_ref_vec_entry,
            NO_ORIGIN,
        );
        let sl_field_b = b4d.op(
            e4d,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(40),
                    link_name: s_vec_as_slice,
                },
                args: vec![vec_ref_b],
                semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
                track_caller: CallerLocation::None,
            },
            t_ref_slice_entry,
            NO_ORIGIN,
        );
        let f_elem_b = b4d.op(
            e4d,
            OpKind::BorrowView {
                root: Root::Value(sl_field_b),
                path: vec![Proj::Deref, Proj::Index(p_idx)],
                mutable: false,
            },
            t_ref_entry,
            NO_ORIGIN,
        );
        let f_str_b = b4d.op(
            e4d,
            OpKind::Field {
                base: f_elem_b,
                variant: None,
                field: 0,
            },
            t_ref_str,
            NO_ORIGIN,
        );

        // (iii) Two `Offset(Cast(&[Entry] -> *const Entry), p_idx)` -> `Field(0)`
        let ptr_a = b4d.op(
            e4d,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: p_sl,
                from: t_ref_slice_entry,
                to: t_ptr_entry,
            },
            t_ptr_entry,
            NO_ORIGIN,
        );
        let off_a = b4d.op(
            e4d,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l: ptr_a,
                r: p_idx,
                ty: t_ptr_entry,
            },
            t_ptr_entry,
            NO_ORIGIN,
        );
        let ref_off_a = b4d.op(
            e4d,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: off_a,
                from: t_ptr_entry,
                to: t_ref_entry,
            },
            t_ref_entry,
            NO_ORIGIN,
        );
        let off_str_a = b4d.op(
            e4d,
            OpKind::Field {
                base: ref_off_a,
                variant: None,
                field: 0,
            },
            t_ref_str,
            NO_ORIGIN,
        );
        let ptr_b = b4d.op(
            e4d,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: p_sl,
                from: t_ref_slice_entry,
                to: t_ptr_entry,
            },
            t_ptr_entry,
            NO_ORIGIN,
        );
        let off_b = b4d.op(
            e4d,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l: ptr_b,
                r: p_idx,
                ty: t_ptr_entry,
            },
            t_ptr_entry,
            NO_ORIGIN,
        );
        let ref_off_b = b4d.op(
            e4d,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: off_b,
                from: t_ptr_entry,
                to: t_ref_entry,
            },
            t_ref_entry,
            NO_ORIGIN,
        );
        let off_str_b = b4d.op(
            e4d,
            OpKind::Field {
                base: ref_off_b,
                variant: None,
                field: 0,
            },
            t_ref_str,
            NO_ORIGIN,
        );

        // (iv) Fail-closed negatives: `&mut [Entry]` and `&mut Owner`
        let mut_elem = b4d.op(
            e4d,
            OpKind::BorrowView {
                root: Root::Value(p_mut_sl),
                path: vec![Proj::Deref, Proj::Index(p_idx)],
                mutable: false,
            },
            t_ref_entry,
            NO_ORIGIN,
        );
        let mut_str = b4d.op(
            e4d,
            OpKind::Field {
                base: mut_elem,
                variant: None,
                field: 0,
            },
            t_ref_str,
            NO_ORIGIN,
        );
        let mut_vec_ref = b4d.op(
            e4d,
            OpKind::BorrowView {
                root: Root::Value(p_mut_own),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: t_vec_entry,
                    },
                ],
                mutable: false,
            },
            t_ref_vec_entry,
            NO_ORIGIN,
        );
        let mut_sl_field = b4d.op(
            e4d,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(40),
                    link_name: s_vec_as_slice,
                },
                args: vec![mut_vec_ref],
                semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
                track_caller: CallerLocation::None,
            },
            t_ref_slice_entry,
            NO_ORIGIN,
        );
        let mut_f_elem = b4d.op(
            e4d,
            OpKind::BorrowView {
                root: Root::Value(mut_sl_field),
                path: vec![Proj::Deref, Proj::Index(p_idx)],
                mutable: false,
            },
            t_ref_entry,
            NO_ORIGIN,
        );
        let mut_f_str = b4d.op(
            e4d,
            OpKind::Field {
                base: mut_f_elem,
                variant: None,
                field: 0,
            },
            t_ref_str,
            NO_ORIGIN,
        );

        b4d.terminate(e4d, RTerm::Return(None));
        let func4d = b4d.finish();
        let mut plan4d = Plan::default();
        // Bind `str_a`, `str_b`, `f_str_a`, `f_str_b`, `off_str_a`, `off_str_b`, `elem_a`, `elem_b`
        // (simulating real JS temp bindings like `O = i[e][0]; ... p = i[e][0]`).
        for (v, name) in [
            (p_sl, "sl"),
            (p_mut_sl, "msl"),
            (p_own, "own"),
            (p_mut_own, "mown"),
            (p_idx, "e"),
            (elem_a, "ea"),
            (elem_b, "eb"),
            (str_a, "O"),
            (str_b, "p"),
            (sl_field_a, "sfa"),
            (sl_field_b, "sfb"),
            (f_elem_a, "fea"),
            (f_elem_b, "feb"),
            (f_str_a, "fO"),
            (f_str_b, "fp"),
            (off_str_a, "oO"),
            (off_str_b, "op"),
            (mut_str, "mO"),
            (mut_f_str, "mfO"),
        ] {
            plan4d.names.insert(v, name.to_owned());
        }
        let plans4d = crate::lower::WholeProgramPlans::default();
        let cx4d = JsCx::for_test(
            &func4d,
            &plan4d,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &plans4d,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        let ka = canonical_bstr_out_key(&cx4d, str_a);
        let kb = canonical_bstr_out_key(&cx4d, str_b);
        assert!(
            matches!(ka, Some(BstrOutKey::SharedSliceElemStr { slice_base, index, field: Some(0), .. }) if slice_base == p_sl && index == p_idx)
                && ka == kb,
            "4d: two bound BorrowView(sl, [Deref, Index(e)]) -> Field(0) reads must share ONE SharedSliceElemStr key: ka={ka:?}, kb={kb:?}"
        );
        let fka = canonical_bstr_out_key(&cx4d, f_str_a);
        let fkb = canonical_bstr_out_key(&cx4d, f_str_b);
        assert!(
            matches!(fka, Some(BstrOutKey::SharedFieldSliceElemStr { base, base_field: 0, index, elem_field: Some(0), .. }) if base == p_own && index == p_idx)
                && fka == fkb,
            "4d: two bound NativeVecAsSlice(&self.fields) -> Index(e) -> Field(0) reads must share ONE SharedFieldSliceElemStr key: fka={fka:?}, fkb={fkb:?}"
        );
        let oka = canonical_bstr_out_key(&cx4d, off_str_a);
        let okb = canonical_bstr_out_key(&cx4d, off_str_b);
        assert!(
            matches!(oka, Some(BstrOutKey::SharedProjectedPtrStr { ptr: ProjectedSharedPtr::OffsetBound { ptr_base, offset }, field: Some(0), .. }) if ptr_base == p_sl && offset == p_idx)
                && oka == okb,
            "4d: two bound Offset(Cast(sl), e) -> Field(0) reads must share ONE SharedProjectedPtrStr key: oka={oka:?}, okb={okb:?}"
        );
        let mka = canonical_bstr_out_key(&cx4d, mut_str);
        assert!(
            !matches!(
                mka,
                Some(
                    BstrOutKey::SharedSliceElemStr { .. }
                        | BstrOutKey::SharedFieldSliceElemStr { .. }
                        | BstrOutKey::SharedProjectedPtrStr { .. }
                )
            ),
            "4d: &mut [Entry] MUST fail closed and not collapse to a shared slice key: {mka:?}"
        );
        let mfka = canonical_bstr_out_key(&cx4d, mut_f_str);
        assert!(
            !matches!(
                mfka,
                Some(
                    BstrOutKey::SharedSliceElemStr { .. }
                        | BstrOutKey::SharedFieldSliceElemStr { .. }
                        | BstrOutKey::SharedProjectedPtrStr { .. }
                )
            ),
            "4d: &mut Owner.fields MUST fail closed and not collapse to a shared field-slice key: {mfka:?}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests cross-block Goto alias chain forwarding positive and 5 fail-closed negatives plus ty_needs_observable_drop_in_cx native-vec fix"
    )]
    fn wave7a_goto_chain_dead_temp_assign_and_drop_none_native_vec() {
        use std::num::NonZeroU64;

        use mires_jir_ssa::repr::{BlockTarget, SwitchCase};
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::interns::StrId;
        use mires_object::jir::types::{
            AdtKind, DropKind, FieldDescriptor, FieldIdx, FieldKey, HeapAllocator, IntWidth,
            JsShape, NominalAbi, PinnedBoundary, PointerForm, StructCandidate, StructMeta,
            TransparentField,
        };

        use crate::analysis::heap::RawAllocReach;

        let mut interns = Interns::default();
        let t_bool = TypeId(1);
        let t_u32 = TypeId(2);
        let t_str = TypeId(3);
        let t_ref_str = TypeId(4);
        let t_js = TypeId(5);
        let t_wrap = TypeId(6);
        let t_vec_u32 = TypeId(7);
        let t_has_drop = TypeId(8);
        let t_vec_drop = TypeId(9);
        let t_clos_nodrop = TypeId(10);
        let t_clos_drop = TypeId(11);

        let def = |h: u64| DefinitionId {
            crate_id: 2,
            local_hash: h,
        };
        let item = |h: u64| ItemId {
            definition: def(h),
            instantiation: 0,
        };
        let sized = |s: u64, a: u64| LayoutFacts::sized(s, NonZeroU64::new(a).unwrap());

        interns.intern_type(TypeDescriptor {
            id: t_bool,
            name: None,
            kind: TypeKind::Bool,
            layout: sized(1, 1),
            js: JsFacts::plain(t_bool),
        });
        interns.intern_type(TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: sized(4, 4),
            js: JsFacts::plain(t_u32),
        });
        interns.intern_type(TypeDescriptor {
            id: t_str,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(t_str),
        });
        interns.intern_type(TypeDescriptor {
            id: t_ref_str,
            name: None,
            kind: TypeKind::Reference {
                mutable: false,
                pointee: t_str,
            },
            layout: sized(8, 4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Str),
                ..JsFacts::plain(t_ref_str)
            },
        });
        let s_js = interns.intern_str("JsValue");
        interns.intern_type(TypeDescriptor {
            id: t_js,
            name: Some(s_js),
            kind: TypeKind::Adt {
                def: def(1),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::Host,
                kind: AdtKind::Struct {
                    name: s_js,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(4, 4),
            js: JsFacts::plain(t_js),
        });
        let s_wrap = interns.intern_str("RestWrap");
        let s_f0 = interns.intern_str("0");
        interns.intern_type(TypeDescriptor {
            id: t_wrap,
            name: Some(s_wrap),
            kind: TypeKind::Adt {
                def: def(2),
                args: Vec::new(),
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_wrap,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: t_js,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(4, 4),
            js: JsFacts {
                peeled: t_js,
                transparent: Some(TransparentField {
                    field: FieldIdx(0),
                    ty: t_js,
                }),
                ..JsFacts::plain(t_wrap)
            },
        });

        let s_obj = interns.intern_str(HostIntrinsic::ObjLit.section_name());
        let s_pset = interns.intern_str(HostIntrinsic::PropSet.section_name());
        let s_to_js = interns.intern_str(HostIntrinsic::RawToJs.section_name());
        let s_from_js = interns.intern_str(HostIntrinsic::RawFromJs.section_name());
        let s_assign = interns.intern_str("ext$Object$assign");
        let s_side = interns.intern_str("user$side_effect");
        let k_id = interns.intern_str("data-k");
        let b_assign = interns.intern_bytes(b"3.c-.-.0,13.Object.assign");

        let mk_marker = |h: u64, section: StrId, args: Vec<ValueId>| OpKind::Call {
            callee: RCallee::Direct {
                item: item(h),
                link_name: section,
            },
            args,
            semantic: CallSemantic::Host(HostPayload::Marker {
                section,
                def: def(h),
                helpers: Vec::new(),
            }),
            track_caller: CallerLocation::None,
        };

        #[derive(Clone, Copy)]
        enum GotoCase {
            ValidChain,
            MergePredecessor,
            BlockParam,
            SideEffectBetween,
            Cycle,
            NonDominatingTargetAlias,
        }

        let run_goto_case = |case: GotoCase| -> Option<ValueId> {
            let mut b = FuncBuilder::new(
                item(50),
                Signature {
                    arguments: vec![t_bool, t_u32],
                    result: t_js,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let p_cond = b.param(t_bool, NO_ORIGIN);
            let p_val = b.param(t_u32, NO_ORIGIN);
            let bb1 = b.block();
            let bb2 = b.block();
            let bb3 = b.block();

            // `target_root` (ObjLit {}) alone in `e`, inlined (not bound in `plan.names`).
            let target_root = b.op(e, mk_marker(10, s_obj, Vec::new()), t_js, NO_ORIGIN);
            let mut src_early: Option<ValueId> = None;
            if matches!(case, GotoCase::NonDominatingTargetAlias) {
                // Create `src` and write to it BEFORE `target_emit` is materialized in `bb2`.
                let s0 = b.op(e, mk_marker(10, s_obj, Vec::new()), t_js, NO_ORIGIN);
                let k = b.op(e, OpKind::Const(ConstTree::Str(k_id)), t_ref_str, NO_ORIGIN);
                b.effect(e, mk_marker(11, s_pset, vec![s0, k, p_val]), NO_ORIGIN);
                src_early = Some(s0);
            }

            let mut param_v = None;
            match case {
                GotoCase::MergePredecessor => {
                    let bb_alt = b.block();
                    b.terminate(
                        e,
                        RTerm::Switch {
                            scrut: p_cond,
                            scrut_ty: t_bool,
                            cases: vec![SwitchCase::bare(1, bb1)],
                            default: BlockTarget::bare(bb_alt),
                        },
                    );
                    b.terminate(bb_alt, RTerm::Goto(BlockTarget::bare(bb1)));
                }
                GotoCase::BlockParam => {
                    let bp = b.block_param(bb1, t_js, NO_ORIGIN);
                    param_v = Some(bp);
                    b.terminate(
                        e,
                        RTerm::Goto(BlockTarget {
                            block: bb1,
                            args: vec![target_root],
                        }),
                    );
                }
                _ => {
                    b.terminate(e, RTerm::Goto(BlockTarget::bare(bb1)));
                }
            }

            // `bb1`: transparent alias steps (`Aggregate -> Field -> RawToJs`).
            let base_in_bb1 = param_v.unwrap_or(target_root);
            let wrapped = b.op(
                bb1,
                OpKind::Aggregate {
                    ty: t_wrap,
                    variant: 0,
                    active_field: None,
                    fields: vec![base_in_bb1],
                },
                t_wrap,
                NO_ORIGIN,
            );
            let unwrapped = b.op(
                bb1,
                OpKind::Field {
                    base: wrapped,
                    variant: None,
                    field: 0,
                },
                t_js,
                NO_ORIGIN,
            );
            if matches!(case, GotoCase::SideEffectBetween) {
                b.effect(
                    bb1,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: item(99),
                            link_name: s_side,
                        },
                        args: Vec::new(),
                        semantic: CallSemantic::Ordinary,
                        track_caller: CallerLocation::None,
                    },
                    NO_ORIGIN,
                );
            }
            let raw_js = b.op(
                bb1,
                mk_marker(12, s_to_js, vec![unwrapped]),
                t_js,
                NO_ORIGIN,
            );
            if matches!(case, GotoCase::Cycle) {
                b.terminate(bb1, RTerm::Goto(BlockTarget::bare(bb1)));
            } else {
                b.terminate(bb1, RTerm::Goto(BlockTarget::bare(bb2)));
            }

            // `bb2`: bound alias `target_bound = RawFromJs(raw_js)`.
            let target_bound = b.op(bb2, mk_marker(13, s_from_js, vec![raw_js]), t_js, NO_ORIGIN);
            b.terminate(bb2, RTerm::Goto(BlockTarget::bare(bb3)));

            // `bb3`: `src = ObjLit {}`, `PropSet`, `Object.assign(target_bound, src)`.
            let src = if let Some(s0) = src_early {
                s0
            } else {
                let s0 = b.op(bb3, mk_marker(10, s_obj, Vec::new()), t_js, NO_ORIGIN);
                let k = b.op(
                    bb3,
                    OpKind::Const(ConstTree::Str(k_id)),
                    t_ref_str,
                    NO_ORIGIN,
                );
                b.effect(bb3, mk_marker(11, s_pset, vec![s0, k, p_val]), NO_ORIGIN);
                s0
            };
            let assigned = b.op(
                bb3,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(14),
                        link_name: s_assign,
                    },
                    args: vec![target_bound, src],
                    semantic: CallSemantic::Host(HostPayload::Extern(b_assign)),
                    track_caller: CallerLocation::None,
                },
                t_js,
                NO_ORIGIN,
            );
            b.terminate(bb3, RTerm::Return(Some(assigned)));

            let func = b.finish();
            let mut plan = Plan::default();
            // Simulate JS planner: `target_root`, `wrapped`, `unwrapped`, `raw_js` are inlined;
            // ONLY `target_bound` in `bb2` is bound to an SSA local (`d`), mirroring RSX spreads!
            plan.inline.insert(target_root);
            plan.inline.insert(wrapped);
            plan.inline.insert(unwrapped);
            plan.inline.insert(raw_js);
            plan.names.insert(target_bound, "d".to_owned());
            let opts = Opts::default().with_optimized();
            let summary = empty_summary();
            let plans = crate::lower::WholeProgramPlans::default();
            let cx = JsCx::for_test(
                &func,
                &plan,
                &interns.types,
                &interns,
                &opts,
                &summary,
                crate::lower::js::TestLowerConfig {
                    plans: &plans,
                    ..crate::lower::js::TestLowerConfig::default()
                },
            );
            dead_temp_assign_target_for_obj_lit(&cx, src)
        };

        assert!(
            run_goto_case(GotoCase::ValidChain).is_some(),
            "2b: unconditional single-predecessor Goto alias chain must locate bound target alias"
        );
        assert!(
            run_goto_case(GotoCase::MergePredecessor).is_none(),
            "2b: merge block (preds > 1) along Goto alias chain MUST fail closed"
        );
        assert!(
            run_goto_case(GotoCase::BlockParam).is_none(),
            "2b: non-empty Goto block arguments along alias chain MUST fail closed"
        );
        assert!(
            run_goto_case(GotoCase::SideEffectBetween).is_none(),
            "2b: side-effecting call along Goto alias chain MUST fail closed"
        );
        assert!(
            run_goto_case(GotoCase::Cycle).is_none(),
            "2b: cyclic Goto chain MUST fail closed"
        );
        assert!(
            run_goto_case(GotoCase::NonDominatingTargetAlias).is_none(),
            "2b: src write occurring before target_emit_bb MUST fail closed (dominance)"
        );

        // --- 3b: ty_needs_observable_drop_in_cx skips FinalizationRegistry for Vec<NoDrop> under
        // native_vec_enabled even when committed_collections is empty, !utf16_enabled, and
        // non_rc_raw_alloc_reachable is true; still requires drop for Vec<HasDrop>. ---
        let s_vec = interns.intern_str("Vec");
        let s_drop = interns.intern_str("HasDrop");
        interns.intern_type(TypeDescriptor {
            id: t_has_drop,
            name: Some(s_drop),
            kind: TypeKind::Adt {
                def: def(20),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_drop,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(4, 4).with_drop(DropKind::Own),
            js: JsFacts::plain(t_has_drop),
        });
        let mk_vec_desc = |id: TypeId, elem: TypeId| TypeDescriptor {
            id,
            name: Some(s_vec),
            kind: TypeKind::Adt {
                def: def(21),
                args: vec![elem],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_vec,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: sized(12, 4).with_drop(DropKind::Own),
            js: JsFacts::plain(id),
        };
        interns.intern_type(mk_vec_desc(t_vec_u32, t_u32));
        interns.intern_type(mk_vec_desc(t_vec_drop, t_has_drop));
        interns.intern_type(TypeDescriptor {
            id: t_clos_nodrop,
            name: None,
            kind: TypeKind::Closure {
                def: def(22),
                upvars: vec![t_vec_u32],
                fn_pointer_shim: None,
            },
            layout: sized(12, 4).with_drop(DropKind::Structural),
            js: JsFacts::plain(t_clos_nodrop),
        });
        interns.intern_type(TypeDescriptor {
            id: t_clos_drop,
            name: None,
            kind: TypeKind::Closure {
                def: def(23),
                upvars: vec![t_vec_drop],
                fn_pointer_shim: None,
            },
            layout: sized(12, 4).with_drop(DropKind::Structural),
            js: JsFacts::plain(t_clos_drop),
        });

        let mut b_drop = FuncBuilder::new(
            item(51),
            Signature {
                arguments: Vec::new(),
                result: t_u32,
                abi: AbiSignature::default(),
            },
        );
        let z = b_drop.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            t_u32,
            NO_ORIGIN,
        );
        b_drop.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(z)));
        let f_drop = b_drop.finish();
        let plan_drop = Plan::default();
        let opts_drop = Opts::default().with_optimized();
        let summary_drop = empty_summary();
        let heap_native_vec = crate::analysis::heap::HeapPlan::default()
            .with_native_vec(true)
            .with_raw_alloc_reach(RawAllocReach::General);
        let plans_drop = crate::lower::WholeProgramPlans {
            heap: &heap_native_vec,
            ..crate::lower::WholeProgramPlans::default()
        };
        let cx_drop = JsCx::for_test(
            &f_drop,
            &plan_drop,
            &interns.types,
            &interns,
            &opts_drop,
            &summary_drop,
            crate::lower::js::TestLowerConfig {
                plans: &plans_drop,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        assert!(
            !needs_observable_drop(&cx_drop, t_clos_nodrop),
            "3b: closure capturing Vec<u32> under native_vec_enabled (empty committed_collections) must skip FinalizationRegistry drop"
        );
        assert!(
            needs_observable_drop(&cx_drop, t_clos_drop),
            "3b: closure capturing Vec<HasDrop> MUST keep observable drop"
        );
        let heap_no_native_vec = crate::analysis::heap::HeapPlan::default()
            .with_native_vec(false)
            .with_raw_alloc_reach(RawAllocReach::General);
        let plans_no_nv = crate::lower::WholeProgramPlans {
            heap: &heap_no_native_vec,
            ..crate::lower::WholeProgramPlans::default()
        };
        let cx_no_nv = JsCx::for_test(
            &f_drop,
            &plan_drop,
            &interns.types,
            &interns,
            &opts_drop,
            &summary_drop,
            crate::lower::js::TestLowerConfig {
                plans: &plans_no_nv,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        assert!(
            needs_observable_drop(&cx_no_nv, t_clos_nodrop),
            "3b neg: closure capturing Vec<u32> without native_vec_enabled MUST keep observable drop under General raw alloc"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end JIR fixture testing Erase/Read identity hops in dead_temp_assign_target_for_obj_lit with positive and fail-closed negative cases"
    )]
    fn dead_temp_assign_forwards_through_erase_and_read_and_fails_closed() {
        use std::num::NonZeroU64;

        use mires_jir_ssa::repr::{BlockTarget, FuncBuilder, RCallee, RTerm};
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::interns::{Interns, StrId};
        use mires_object::jir::origin::CallerLocation;
        use mires_object::jir::semantic::{
            AbiSignature, CallSemantic, ConstTree, DefinitionId, HostPayload, ItemId, Signature,
        };
        use mires_object::jir::types::{
            AdtKind, EnumBoundaryKind, EnumMeta, EnumTagLayout, FloatWidth, IntWidth, JsFacts,
            JsShape, LayoutFacts, NominalAbi, PinnedBoundary, PointerForm, StructMeta,
            TypeDescriptor, TypeKind, VariantDescriptor, WireEnumRepr,
        };

        let sized = |s: u64, a: u64| LayoutFacts::sized(s, NonZeroU64::new(a).unwrap());
        let def = |h: u64| DefinitionId {
            crate_id: 2,
            local_hash: h,
        };
        let item = |h: u64| ItemId {
            definition: def(h),
            instantiation: 0,
        };

        let mut interns = Interns::default();
        let t_u32 = TypeId(1);
        let t_f32 = TypeId(2);
        let t_zst = TypeId(3);
        let t_str = TypeId(4);
        let t_ref_str = TypeId(5);
        let t_js = TypeId(6);
        let t_opt_js = TypeId(7);

        interns.intern_type(TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: sized(4, 4),
            js: JsFacts::plain(t_u32),
        });
        interns.intern_type(TypeDescriptor {
            id: t_f32,
            name: None,
            kind: TypeKind::Float(FloatWidth::F32),
            layout: sized(4, 4),
            js: JsFacts::plain(t_f32),
        });
        interns.intern_type(TypeDescriptor {
            id: t_zst,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(t_zst),
        });
        interns.intern_type(TypeDescriptor {
            id: t_str,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(t_str),
        });
        interns.intern_type(TypeDescriptor {
            id: t_ref_str,
            name: None,
            kind: TypeKind::Reference {
                mutable: false,
                pointee: t_str,
            },
            layout: sized(8, 4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Str),
                ..JsFacts::plain(t_ref_str)
            },
        });
        let s_js = interns.intern_str("JsObject");
        interns.intern_type(TypeDescriptor {
            id: t_js,
            name: Some(s_js),
            kind: TypeKind::Adt {
                def: def(1),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::Host,
                kind: AdtKind::Struct {
                    name: s_js,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(4, 4),
            js: JsFacts::plain(t_js),
        });
        let s_opt = interns.intern_str("core::option::Option");
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_f0 = interns.intern_str("0");
        interns.intern_type(TypeDescriptor {
            id: t_opt_js,
            name: Some(s_opt),
            kind: TypeKind::Adt {
                def: def(2),
                args: vec![t_js],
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
                            fields: IndexVec::from(vec![
                                mires_object::jir::types::FieldDescriptor {
                                    key: mires_object::jir::types::FieldKey::Name(s_f0),
                                    ty: t_js,
                                    offset: 0,
                                },
                            ]),
                        },
                    ]),
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta {
                        boundary_kind: EnumBoundaryKind::Option,
                        ..EnumMeta::default()
                    },
                },
            },
            layout: sized(8, 4),
            js: JsFacts {
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                ..JsFacts::plain(t_opt_js)
            },
        });

        let s_obj = interns.intern_str(HostIntrinsic::ObjLit.section_name());
        let s_pset = interns.intern_str(HostIntrinsic::PropSet.section_name());
        let s_erase = interns.intern_str(HostIntrinsic::Erase.section_name());
        let s_read = interns.intern_str(HostIntrinsic::Read.section_name());
        let s_assign = interns.intern_str("ext$Object$assign");
        let k_id = interns.intern_str("data-v");
        let b_assign = interns.intern_bytes(b"3.c-.-.0,13.Object.assign");

        let mk_marker = |h: u64, section: StrId, args: Vec<ValueId>| OpKind::Call {
            callee: RCallee::Direct {
                item: item(h),
                link_name: section,
            },
            args,
            semantic: CallSemantic::Host(HostPayload::Marker {
                section,
                def: def(h),
                helpers: Vec::new(),
            }),
            track_caller: CallerLocation::None,
        };

        // Positive: `ObjLit -> Erase -> Read -> Erase -> PropSet -> Erase -> Read -> Erase -> Object.assign`
        let mut b = FuncBuilder::new(
            item(60),
            Signature {
                arguments: vec![t_u32],
                result: t_js,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let p_val = b.param(t_u32, NO_ORIGIN);
        let bb1 = b.block();
        let target_root = b.op(e, mk_marker(10, s_obj, Vec::new()), t_js, NO_ORIGIN);
        let t_erased = b.op(
            e,
            mk_marker(11, s_erase, vec![target_root]),
            t_js,
            NO_ORIGIN,
        );
        let t_read = b.op(e, mk_marker(12, s_read, vec![t_erased]), t_js, NO_ORIGIN);
        b.terminate(e, RTerm::Goto(BlockTarget::bare(bb1)));

        let src_root = b.op(bb1, mk_marker(10, s_obj, Vec::new()), t_js, NO_ORIGIN);
        let s_e1 = b.op(bb1, mk_marker(11, s_erase, vec![src_root]), t_js, NO_ORIGIN);
        let s_r1 = b.op(bb1, mk_marker(12, s_read, vec![s_e1]), t_js, NO_ORIGIN);
        let s_e2 = b.op(bb1, mk_marker(11, s_erase, vec![s_r1]), t_js, NO_ORIGIN);
        let k = b.op(
            bb1,
            OpKind::Const(ConstTree::Str(k_id)),
            t_ref_str,
            NO_ORIGIN,
        );
        b.effect(bb1, mk_marker(13, s_pset, vec![s_e2, k, p_val]), NO_ORIGIN);
        let s_e3 = b.op(bb1, mk_marker(11, s_erase, vec![s_r1]), t_js, NO_ORIGIN);
        let s_r2 = b.op(bb1, mk_marker(12, s_read, vec![s_e3]), t_js, NO_ORIGIN);
        let s_e4 = b.op(bb1, mk_marker(11, s_erase, vec![s_r2]), t_js, NO_ORIGIN);
        let t_e2 = b.op(bb1, mk_marker(11, s_erase, vec![t_read]), t_js, NO_ORIGIN);
        let assigned = b.op(
            bb1,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(14),
                    link_name: s_assign,
                },
                args: vec![t_e2, s_e4],
                semantic: CallSemantic::Host(HostPayload::Extern(b_assign)),
                track_caller: CallerLocation::None,
            },
            t_js,
            NO_ORIGIN,
        );
        b.terminate(bb1, RTerm::Return(Some(assigned)));
        let func = b.finish();

        let mut plan = Plan::default();
        plan.inline.insert(target_root);
        plan.inline.insert(t_erased);
        plan.names.insert(t_read, "dst".to_owned());
        let opts = Opts::default().with_optimized();
        let summary = empty_summary();
        let plans = crate::lower::WholeProgramPlans::default();
        let cx = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &plans,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        assert_eq!(
            dead_temp_assign_target_for_obj_lit(&cx, src_root),
            Some(t_read),
            "ObjLit forwarded through non-converting Erase/Read chains must resolve to bound target"
        );

        // Fail-closed negatives for pure_identity_host_transfer_src:
        // f32 Read (fround), &str Erase/Read, Option<JsObject> Erase, ZST Erase.
        let mut bn = FuncBuilder::new(
            item(61),
            Signature {
                arguments: vec![t_js, t_ref_str, t_opt_js, t_zst],
                result: t_js,
                abi: AbiSignature {
                    parameters: 4,
                    ..AbiSignature::default()
                },
            },
        );
        let ne = FuncBuilder::ENTRY;
        let p_js = bn.param(t_js, NO_ORIGIN);
        let p_str = bn.param(t_ref_str, NO_ORIGIN);
        let p_opt = bn.param(t_opt_js, NO_ORIGIN);
        let p_zst = bn.param(t_zst, NO_ORIGIN);
        let v_f32_read = bn.op(ne, mk_marker(12, s_read, vec![p_js]), t_f32, NO_ORIGIN);
        let v_str_erase = bn.op(ne, mk_marker(11, s_erase, vec![p_str]), t_js, NO_ORIGIN);
        let v_str_read = bn.op(ne, mk_marker(12, s_read, vec![p_js]), t_ref_str, NO_ORIGIN);
        let v_opt_erase = bn.op(ne, mk_marker(11, s_erase, vec![p_opt]), t_js, NO_ORIGIN);
        let v_zst_erase = bn.op(ne, mk_marker(11, s_erase, vec![p_zst]), t_js, NO_ORIGIN);
        bn.terminate(ne, RTerm::Return(Some(p_js)));
        let func_neg = bn.finish();
        let plan_neg = Plan::default();
        let cx_neg = JsCx::for_test(
            &func_neg,
            &plan_neg,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &plans,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        for (label, vid) in [
            ("f32 Read (Math.fround)", v_f32_read),
            ("&str Erase (string conversion)", v_str_erase),
            ("&str Read (string conversion)", v_str_read),
            ("Option<T> Erase (Some/None unwrap)", v_opt_erase),
            ("ZST Erase", v_zst_erase),
        ] {
            let op = cx_neg.def_of(vid).expect("op present");
            assert_eq!(
                pure_identity_host_transfer_src(&cx_neg, op),
                None,
                "pure_identity_host_transfer_src MUST fail closed on {label}"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end fixture testing inline HostIntrinsic::Try across Ok/Err/drop/unused-result and Node execution"
    )]
    fn inline_host_try_structured_try_catch_with_and_without_drop_and_unused_result() {
        use crate::lower::js::call::Lowered;
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::types::{
            EnumBoundaryKind, EnumMeta, EnumTagLayout, FieldDescriptor, JsShape, NominalAbi,
            PinnedBoundary, VariantDescriptor, VariantIdx,
        };
        use test_node::Node;

        const JS_VAL: TypeId = TypeId(700);
        const RES_TY: TypeId = TypeId(701);
        const CL_OK: TypeId = TypeId(702);
        const CL_DROP: TypeId = TypeId(703);

        let mut interns = Interns::default();
        let s_ok = interns.intern_str("Ok");
        let s_err = interns.intern_str("Err");
        let s_try = interns.intern_str("mires.host.try");
        let s_try_link = interns.intern_str("host_try");

        let mut js_desc = type_desc(
            JS_VAL,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            false,
            false,
        );
        js_desc.js.shape = JsShape::Plain;
        interns.intern_type(js_desc);

        let mut res_desc = type_desc(
            RES_TY,
            TypeKind::Adt {
                def: def(701),
                args: vec![JS_VAL, JS_VAL],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: Some(VariantIdx(0)),
                    tag_key: None,
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_ok,
                            logical_discr: 0,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: JS_VAL,
                                offset: 0,
                            }]),
                        },
                        VariantDescriptor {
                            name: s_err,
                            logical_discr: 1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: JS_VAL,
                                offset: 0,
                            }]),
                        },
                    ]),
                    meta: EnumMeta {
                        boundary_kind: EnumBoundaryKind::Result,
                        structural_eq: false,
                    },
                },
            },
            true,
            false,
        );
        res_desc.js.peeled = RES_TY;
        res_desc.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        interns.intern_type(res_desc);

        interns.intern_type(type_desc(
            CL_OK,
            TypeKind::Closure {
                def: def(702),
                upvars: Vec::new(),
                fn_pointer_shim: None,
            },
            true,
            false,
        ));
        interns.intern_type(type_desc(
            CL_DROP,
            TypeKind::Closure {
                def: def(703),
                upvars: Vec::new(),
                fn_pointer_shim: None,
            },
            true,
            true,
        ));

        let mut items = ItemIndex::new();
        items.insert(
            ItemId {
                definition: def(702),
                instantiation: CL_OK.0,
            },
            ItemEntry {
                name: "cl_ok".to_owned(),
                params: Some(1),
                result: Some(JS_VAL),
                arguments: vec![CL_OK],
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
        items.insert(
            ItemId {
                definition: def(703),
                instantiation: CL_DROP.0,
            },
            ItemEntry {
                name: "cl_drop".to_owned(),
                params: Some(1),
                result: Some(JS_VAL),
                arguments: vec![CL_DROP],
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
        let mut drop_glue = DropGlueIndex::new();
        drop_glue.insert(CL_DROP, "drop_cl".to_owned());

        let plans = crate::lower::WholeProgramPlans {
            items: &items,
            drop_glue: &drop_glue,
            ..crate::lower::WholeProgramPlans::default()
        };
        let summary = empty_summary();
        let opt_opts = Opts::default().with_optimizer(OptimizerConfig::on());
        let dev_opts = Opts::default();

        // 1. Used drop-free `Try` + used droppable `Try` + unused `Try`
        let sig = Signature {
            abi: AbiSignature {
                parameters: 2,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: vec![CL_OK, CL_DROP],
            result: RES_TY,
        };
        let mut b = FuncBuilder::new(item(710), sig);
        let p_ok = b.param(CL_OK, NO_ORIGIN);
        let p_drop = b.param(CL_DROP, NO_ORIGIN);
        let mk_try = |h: u64, cl: ValueId| OpKind::Call {
            callee: RCallee::Direct {
                item: item(h),
                link_name: s_try_link,
            },
            args: vec![cl],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Host(HostPayload::Marker {
                section: s_try,
                def: def(h),
                helpers: Vec::new(),
            }),
        };
        let r_ok = b.op(FuncBuilder::ENTRY, mk_try(711, p_ok), RES_TY, NO_ORIGIN);
        let r_drop = b.op(FuncBuilder::ENTRY, mk_try(712, p_drop), RES_TY, NO_ORIGIN);
        let _r_unused = b.op(FuncBuilder::ENTRY, mk_try(713, p_ok), RES_TY, NO_ORIGIN);
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r_ok)));
        let func = b.finish();
        let mut plan = Plan::default();
        plan.names.insert(p_ok, "c_ok".to_owned());
        plan.names.insert(p_drop, "c_drop".to_owned());
        plan.names.insert(r_ok, "res_ok".to_owned());
        plan.names.insert(r_drop, "res_drop".to_owned());

        let mut cx_opt = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opt_opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &plans,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        let ops = &func.blocks[RBlockId(0)].plain_ops;
        let lowered_ok = lower_call_lowered(&mut cx_opt, &ops[0]).expect("inline try ok");
        let (ok_stmts, ok_val) = match lowered_ok {
            Lowered::Value(stmts, val) => (stmts, val),
            _ => panic!("expected Lowered::Value for used Try"),
        };
        let ok_js = jsast::program_to_string(&ok_stmts);
        assert!(
            ok_js.contains("try {")
                && ok_js.contains("catch ($te)")
                && ok_js.contains("cl_ok(c_ok)")
                && !ok_js.contains("host_try")
                && !ok_js.contains("=>"),
            "optimized Try must inline structured try/catch without arrow or __rt.host_try:\n{ok_js}"
        );

        let lowered_drop = lower_call_lowered(&mut cx_opt, &ops[1]).expect("inline try drop");
        let (drop_stmts, drop_val) = match lowered_drop {
            Lowered::Value(stmts, val) => (stmts, val),
            _ => panic!("expected Lowered::Value for droppable Try"),
        };
        let drop_js = jsast::program_to_string(&drop_stmts);
        assert!(
            drop_js.contains("try {")
                && drop_js.contains("catch ($te)")
                && drop_js.contains("drop_cl(c_drop)")
                && !drop_js.contains("host_try")
                && !drop_js.contains("=>"),
            "droppable Try must inline try/catch and emit post-try drop call:\n{drop_js}"
        );

        let lowered_unused = lower_call_lowered(&mut cx_opt, &ops[2]).expect("inline try unused");
        let unused_stmts = match lowered_unused {
            Lowered::Done(stmts) => stmts,
            _ => panic!("expected Lowered::Done for unused Try result"),
        };
        let unused_js = jsast::program_to_string(&unused_stmts);
        assert!(
            unused_js.contains("try {")
                && unused_js.contains("cl_ok(c_ok)")
                && !unused_js.contains("TAG")
                && !unused_js.contains("host_try"),
            "unused Try result must omit Ok/Err object allocation:\n{unused_js}"
        );

        // Dev mode keeps `__rt.host_try`.
        let mut cx_dev = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &dev_opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &plans,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        let dev_lowered = lower_call_lowered(&mut cx_dev, &ops[0]).expect("dev try");
        let dev_js = match dev_lowered {
            Lowered::Value(_, e) => jsast::expr_to_string(&e),
            _ => panic!("expected dev Lowered::Value"),
        };
        assert!(
            dev_js.contains("__rt.host_try("),
            "dev mode Try must keep __rt.host_try: {dev_js}"
        );

        // Behavioral Node execution check: Ok, Err, and post-try drop on both Ok and Err.
        let ok_res_name = jsast::expr_to_string(&ok_val);
        let drop_res_name = jsast::expr_to_string(&drop_val);
        let script = format!(
            "'use strict';\n\
             const assert = require('node:assert/strict');\n\
             let drops = 0;\n\
             function drop_cl(c) {{ drops += c.id; }}\n\
             function cl_ok(c) {{ if (c.fail) throw c.err; return c.val; }}\n\
             function cl_drop(c) {{ if (c.fail) throw c.err; return c.val; }}\n\
             function run_ok(c_ok) {{ let {ok_res_name}; {ok_js} return {ok_res_name}; }}\n\
             function run_drop(c_drop) {{ let {drop_res_name}; {drop_js} return {drop_res_name}; }}\n\
             function run_unused(c_ok) {{ {unused_js} }}\n\
             assert.deepStrictEqual(run_ok({{ val: 42 }}), {{ TAG: 'Ok', _0: 42 }});\n\
             const boom = new Error('boom');\n\
             const errRes = run_ok({{ fail: true, err: boom }});\n\
             assert.strictEqual(errRes.TAG, 'Err');\n\
             assert.strictEqual(errRes._0, boom);\n\
             assert.deepStrictEqual(run_drop({{ id: 3, val: 9 }}), {{ TAG: 'Ok', _0: 9 }});\n\
             assert.strictEqual(drops, 3);\n\
             const errDrop = run_drop({{ id: 5, fail: true, err: boom }});\n\
             assert.strictEqual(errDrop.TAG, 'Err');\n\
             assert.strictEqual(errDrop._0, boom);\n\
             assert.strictEqual(drops, 8);\n\
             run_unused({{ fail: true, err: boom }});\n"
        );
        let out = test_node::run(Node::Stdin(&script)).expect("node");
        assert!(
            out.status.success(),
            "inline HostIntrinsic::Try Node check failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end fixture testing identity JsMarshalFromJs elision and CallbackOnce NoopDropGlue pruning"
    )]
    fn identity_marshal_from_js_and_noop_drop_glue_callback_once() {
        use mires_object::item::JsName;
        use mires_object::jir::types::{
            NominalAbi, PinnedBoundary, StructBoundaryKind, StructMeta,
        };
        use std::sync::Arc;

        const JS_VAL: TypeId = TypeId(720);
        const I32_TY: TypeId = TypeId(721);
        const CL_NOOP: TypeId = TypeId(722);
        const CL_REAL: TypeId = TypeId(723);

        let mut interns = Interns::default();
        let s_jsval = interns.intern_str("JsValue");
        let s_id_fn = interns.intern_str("mires$marshal$id_jsval");
        let s_other_fn = interns.intern_str("mires$marshal$non_id");
        let s_cb_once = interns.intern_str("mires.host.callbackonce");
        let s_cb_link = interns.intern_str("host_callback_once");

        let mut js_desc = type_desc(
            JS_VAL,
            TypeKind::Adt {
                def: def(720),
                args: Vec::new(),
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::Host,
                kind: AdtKind::Struct {
                    name: s_jsval,
                    fields: mires_object::index_vec::IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::HostAny,
                        ..StructMeta::default()
                    },
                },
            },
            false,
            false,
        );
        js_desc.js.peeled = JS_VAL;
        interns.intern_type(js_desc);
        interns.intern_type(type_desc(
            I32_TY,
            TypeKind::Integer {
                signed: true,
                width: mires_object::jir::types::IntWidth::W32,
            },
            false,
            false,
        ));
        interns.intern_type(type_desc(
            CL_NOOP,
            TypeKind::Closure {
                def: def(722),
                upvars: Vec::new(),
                fn_pointer_shim: None,
            },
            true,
            true,
        ));
        interns.intern_type(type_desc(
            CL_REAL,
            TypeKind::Closure {
                def: def(723),
                upvars: Vec::new(),
                fn_pointer_shim: None,
            },
            true,
            true,
        ));

        let mut items = ItemIndex::new();
        items.insert(
            ItemId {
                definition: def(722),
                instantiation: CL_NOOP.0,
            },
            ItemEntry {
                name: "cl_noop".to_owned(),
                params: Some(1),
                result: Some(JS_VAL),
                arguments: vec![CL_NOOP],
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
        items.insert(
            ItemId {
                definition: def(723),
                instantiation: CL_REAL.0,
            },
            ItemEntry {
                name: "cl_real".to_owned(),
                params: Some(1),
                result: Some(JS_VAL),
                arguments: vec![CL_REAL],
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
        let mut drop_glue = DropGlueIndex::new();
        drop_glue.insert(CL_NOOP, "drop_noop_cl".to_owned());
        drop_glue.insert(CL_REAL, "drop_real_cl".to_owned());

        let ro_set = Arc::new(BTreeSet::from([
            crate::lower::js::host_box::HostBoxStreamlineKey::IdentityMarshal
                .encode("mires$marshal$id_jsval"),
            crate::lower::js::host_box::HostBoxStreamlineKey::NoopDropGlue.encode("drop_noop_cl"),
        ]));
        let plans = crate::lower::WholeProgramPlans {
            items: &items,
            drop_glue: &drop_glue,
            readonly_callees: Some(&ro_set),
            ..crate::lower::WholeProgramPlans::default()
        };

        // Check `is_identity_marshal_from_js_body` directly.
        let boundary = crate::lower::js::export_boundary::BoundaryCx {
            table: &interns.types,
            interns: &interns,
            heap: &crate::analysis::heap::DEFAULT_HEAP_PLAN,
            str_repr: crate::lower::StrWireRepr::Bytes,
        };
        assert!(
            is_identity_marshal_from_js_body(&boundary, JS_VAL, true),
            "JsValue marshal_from_js must classify as identity"
        );
        assert!(
            !is_identity_marshal_from_js_body(&boundary, I32_TY, true),
            "checked i32 marshal_from_js validates input and must NOT classify as identity"
        );

        let sig = Signature {
            abi: AbiSignature {
                parameters: 4,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: vec![JS_VAL, I32_TY, CL_NOOP, CL_REAL],
            result: JS_VAL,
        };
        let mut b = FuncBuilder::new(item(730), sig);
        let p_js = b.param(JS_VAL, NO_ORIGIN);
        let p_i32 = b.param(I32_TY, NO_ORIGIN);
        let p_cl_noop = b.param(CL_NOOP, NO_ORIGIN);
        let p_cl_real = b.param(CL_REAL, NO_ORIGIN);
        let e = FuncBuilder::ENTRY;
        let _r_id = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(731),
                    link_name: s_id_fn,
                },
                args: vec![p_js],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            NO_ORIGIN,
        );
        let _r_non_id = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(732),
                    link_name: s_other_fn,
                },
                args: vec![p_js],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            NO_ORIGIN,
        );
        let _r_wrong_arg = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(731),
                    link_name: s_id_fn,
                },
                args: vec![p_i32],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            NO_ORIGIN,
        );
        let _r_cb_noop = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(733),
                    link_name: s_cb_link,
                },
                args: vec![p_cl_noop],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section: s_cb_once,
                    def: def(733),
                    helpers: Vec::new(),
                }),
            },
            JS_VAL,
            NO_ORIGIN,
        );
        let _r_cb_real = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(734),
                    link_name: s_cb_link,
                },
                args: vec![p_cl_real],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section: s_cb_once,
                    def: def(734),
                    helpers: Vec::new(),
                }),
            },
            JS_VAL,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(p_js)));
        let func = b.finish();
        let mut plan = Plan::default();
        plan.names.insert(p_js, "raw_x".to_owned());
        plan.names.insert(p_i32, "raw_n".to_owned());
        plan.names.insert(p_cl_noop, "c_noop".to_owned());
        plan.names.insert(p_cl_real, "c_real".to_owned());

        let summary = empty_summary();
        let opt_opts = Opts::default().with_optimizer(OptimizerConfig::on());
        let dev_opts = Opts::default();
        let mut cx_opt = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opt_opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &plans,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        let ops = &func.blocks[e].plain_ops;
        assert!(
            intercepts(&cx_opt, &ops[0]),
            "identity JsMarshalFromJs must intercept"
        );
        let lowered = lower_call_lowered(&mut cx_opt, &ops[0]).expect("lower id");
        let crate::lower::js::call::Lowered::Value(pre, expr) = lowered else {
            panic!("expected Lowered::Value");
        };
        assert!(pre.is_empty() && jsast::expr_to_string(&expr) == "raw_x");
        assert!(
            !intercepts(&cx_opt, &ops[1]),
            "non-identity callee must NOT intercept"
        );
        assert!(
            !intercepts(&cx_opt, &ops[2]),
            "non-JsValue arg must NOT intercept"
        );

        // CallbackOnce with NoopDropGlue skips drop callback (1-arg __rt.cb_once); real drop keeps 2-arg.
        let cb_noop_js = jsast::expr_to_string(&lower_call(&mut cx_opt, &ops[3]).unwrap());
        let cb_real_js = jsast::expr_to_string(&lower_call(&mut cx_opt, &ops[4]).unwrap());
        assert_eq!(cb_noop_js, "__rt.cb_once(() => cl_noop(c_noop))");
        assert_eq!(
            cb_real_js,
            "__rt.cb_once(() => cl_real(c_real), () => drop_real_cl(c_real))"
        );

        // Dev mode must NOT intercept identity marshal.
        let cx_dev = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &dev_opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &plans,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        assert!(!intercepts(&cx_dev, &ops[0]));
        let _ = JsName::new("check".to_owned());
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests discriminant-only $ht sentinel hoisting, inlined ReturnKind::Plain Result<JsValue, JsValue> lowering, fail-closed negatives, and Node execution"
    )]
    fn inline_host_try_hoists_discriminant_only_sentinels_and_lowers_inlined_plain_extern_result() {
        use crate::descriptor::{Descriptor, IndexedRoot, JsOp, MemberRoot, ReturnKind};
        use crate::item::JsName;
        use crate::opts::{OptimizerConfig, Opts};
        use mires_jir_ssa::repr::{FuncBuilder, OpKind, RCallee, RTerm};
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{
            AbiSignature, DefinitionId, InlineHint, ItemId, Signature,
        };
        use mires_object::jir::types::{
            AdtKind, DropKind, EnumTagLayout, FieldDescriptor, FieldKey, IntWidth, JsFacts,
            JsShape, LayoutFacts, NominalAbi, PinnedBoundary, StructMeta, TypeDescriptor, TypeKind,
            VariantDescriptor, WireEnumRepr,
        };
        use std::num::NonZeroU64;

        const NO_ORIGIN: OriginId = OriginId(0);
        let nz1 = NonZeroU64::new(1).unwrap();
        let nz4 = NonZeroU64::new(4).unwrap();
        let mut interns = Interns::new();
        let s_jsval = interns.intern_str("JsValue");
        let s_drop_val = interns.intern_str("DropVal");
        let s_res = interns.intern_str("Result");
        let s_ok = interns.intern_str("Ok");
        let s_err = interns.intern_str("Err");
        let s_assign_link = interns.intern_str("assign_property");
        let s_method_link = interns.intern_str("call_foo");

        let d_index_set = Descriptor {
            op: JsOp::IndexSet {
                root: IndexedRoot::Argument,
            },
            name: String::new(),
            slots: BTreeMap::new(),
        }
        .encode();
        let b_index_set = interns.intern_bytes(
            d_index_set
                .strip_prefix("mires.ext.")
                .unwrap_or(&d_index_set)
                .as_bytes(),
        );
        let d_method = Descriptor {
            op: JsOp::Method {
                root: MemberRoot::Argument,
                return_kind: ReturnKind::Plain,
                variadic: false,
            },
            name: "foo".to_owned(),
            slots: BTreeMap::new(),
        }
        .encode();
        let b_method = interns.intern_bytes(
            d_method
                .strip_prefix("mires.ext.")
                .unwrap_or(&d_method)
                .as_bytes(),
        );

        let t_u32 = TypeId(10);
        let t_jsval = TypeId(11);
        let t_drop_val = TypeId(12);
        let t_res_js = TypeId(13);
        let t_res_drop = TypeId(14);
        let t_unit = TypeId(15);

        let def_of = |h: u64| DefinitionId {
            crate_id: 9,
            local_hash: h,
        };
        let item_of = |h: u64| ItemId {
            definition: def_of(h),
            instantiation: 0,
        };

        interns.types.insert(TypeDescriptor {
            id: t_unit,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::sized(0, nz1),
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
        interns.types.insert(TypeDescriptor {
            id: t_jsval,
            name: Some(s_jsval),
            kind: TypeKind::Adt {
                def: def_of(1),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::Host,
                kind: AdtKind::Struct {
                    name: s_jsval,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(t_jsval),
        });
        interns.types.insert(TypeDescriptor {
            id: t_drop_val,
            name: Some(s_drop_val),
            kind: TypeKind::Adt {
                def: def_of(2),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::Host,
                kind: AdtKind::Struct {
                    name: s_drop_val,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, nz4).with_drop(DropKind::Structural),
            js: JsFacts::plain(t_drop_val),
        });
        for (tid, ok_ty) in [(t_res_js, t_jsval), (t_res_drop, t_drop_val)] {
            let mut js = JsFacts::plain(tid);
            js.is_indirect = true;
            js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
            interns.types.insert(TypeDescriptor {
                id: tid,
                name: Some(s_res),
                kind: TypeKind::Adt {
                    def: def_of(3),
                    args: vec![ok_ty, t_jsval],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
                        variants: IndexVec::from(vec![
                            VariantDescriptor {
                                name: s_ok,
                                logical_discr: 0,
                                fields: IndexVec::from(vec![FieldDescriptor {
                                    key: FieldKey::Index(0),
                                    ty: ok_ty,
                                    offset: 0,
                                }]),
                            },
                            VariantDescriptor {
                                name: s_err,
                                logical_discr: 1,
                                fields: IndexVec::from(vec![FieldDescriptor {
                                    key: FieldKey::Index(0),
                                    ty: t_jsval,
                                    offset: 0,
                                }]),
                            },
                        ]),
                        tag_layout: EnumTagLayout::None,
                        result_ok_variant: Some(mires_object::jir::types::VariantIdx(0)),
                        tag_key: None,
                        meta: mires_object::jir::types::EnumMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(8, nz4),
                js,
            });
        }

        let mut items = ItemIndex::new();
        items.insert(
            item_of(100),
            ItemEntry {
                name: "dummy".to_owned(),
                params: Some(0),
                result: Some(t_unit),
                arguments: Vec::new(),
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
        let plans = crate::lower::WholeProgramPlans {
            items: &items,
            ..crate::lower::WholeProgramPlans::default()
        };
        let opt_opts = Opts::default().with_optimizer(OptimizerConfig::on());
        let summary = empty_summary();

        let lower_case = |res_ty: TypeId,
                          ext_bytes: mires_object::jir::interns::BytesId,
                          ext_link: mires_object::jir::interns::StrId,
                          is_method: bool,
                          disc_only: bool|
         -> (String, String, BTreeMap<JsName, String>) {
            let args_tys = if is_method {
                vec![t_jsval, t_jsval]
            } else {
                vec![t_jsval, t_jsval, t_jsval]
            };
            let ret_ty = if disc_only { t_u32 } else { res_ty };
            let mut b = FuncBuilder::new(
                item_of(200),
                Signature {
                    arguments: args_tys.clone(),
                    result: ret_ty,
                    abi: AbiSignature {
                        parameters: args_tys.len() as u16,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::None,
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let p0 = b.param(t_jsval, NO_ORIGIN);
            let p1 = b.param(t_jsval, NO_ORIGIN);
            let call_args = if is_method {
                vec![p0, p1]
            } else {
                let p2 = b.param(t_jsval, NO_ORIGIN);
                vec![p0, p1, p2]
            };
            let call_res = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_of(201),
                        link_name: ext_link,
                    },
                    args: call_args,
                    track_caller: CallerLocation::NotTracked,
                    semantic: CallSemantic::Host(HostPayload::Extern(ext_bytes)),
                },
                res_ty,
                NO_ORIGIN,
            );
            if disc_only {
                let disc = b.op(e, OpKind::Discriminant(call_res), t_u32, NO_ORIGIN);
                b.terminate(e, RTerm::Return(Some(disc)));
            } else {
                b.terminate(e, RTerm::Return(Some(call_res)));
            }
            let func = b.finish();
            let mut plan = Plan::default();
            plan.names.insert(p0, "obj".to_owned());
            plan.names.insert(p1, "arg1".to_owned());
            if !is_method {
                plan.names.insert(func.params()[2], "arg2".to_owned());
            }
            plan.names.insert(call_res, "res".to_owned());
            let mut cx = JsCx::for_test(
                &func,
                &plan,
                &interns.types,
                &interns,
                &opt_opts,
                &summary,
                crate::lower::js::TestLowerConfig {
                    plans: &plans,
                    ..crate::lower::js::TestLowerConfig::default()
                },
            );
            let op = &func.blocks[e].plain_ops[0];
            let crate::lower::js::call::Lowered::Value(stmts, expr) =
                lower_call_lowered(&mut cx, op).expect("lower host extern try")
            else {
                panic!("expected Lowered::Value");
            };
            let stmts_js = stmts
                .iter()
                .map(jsast::stmt_to_string)
                .collect::<Vec<_>>()
                .join("\n");
            let val_js = jsast::expr_to_string(&expr);
            let hoisted = cx
                .take_hoisted_consts()
                .into_iter()
                .map(|(k, v)| (k, jsast::expr_to_string(&v)))
                .collect();
            (stmts_js, val_js, hoisted)
        };

        // Positive 1: Discriminant-only IndexSet `Result<JsValue, JsValue>` hoists `$ht$h...` Ok/Err
        // sentinels with ZERO inline object allocations in `try`/`catch`.
        let (stmts_disc, val_disc, hoisted_disc) =
            lower_case(t_res_js, b_index_set, s_assign_link, false, true);
        assert_eq!(
            hoisted_disc.len(),
            2,
            "expected hoisted Ok & Err $ht consts"
        );
        assert!(
            stmts_disc.contains("try {")
                && stmts_disc.contains("obj[arg1] = arg2;")
                && stmts_disc.contains("$ht$h")
                && !stmts_disc.contains("TAG:"),
            "discriminant-only try must assign hoisted $ht sentinels without inline object allocs:\n{stmts_disc}"
        );

        // Positive 2: Returning IndexSet `Result<JsValue, JsValue>` (payload observable) MUST NOT
        // hoist `$ht$h...` and MUST produce `Ok(void 0)` (not `Ok(arg2)`!) + `Err($te)`.
        let (stmts_ret, val_ret, hoisted_ret) =
            lower_case(t_res_js, b_index_set, s_assign_link, false, false);
        assert!(hoisted_ret.is_empty());
        assert!(
            stmts_ret.contains("obj[arg1] = arg2;")
                && stmts_ret.contains("{ TAG: \"Ok\", _0: undefined }")
                && stmts_ret.contains("{ TAG: \"Err\", _0: $te }"),
            "payload-observable IndexSet must yield Ok(undefined) / Err($te):\n{stmts_ret}"
        );

        // Positive 3: Returning value-producing Method `Result<JsValue, JsValue>` captures `obj.foo(arg1)`.
        let (stmts_meth, _val_meth, hoisted_meth) =
            lower_case(t_res_js, b_method, s_method_link, true, false);
        assert!(hoisted_meth.is_empty());
        assert!(
            stmts_meth.contains("{ TAG: \"Ok\", _0: obj.foo(arg1) }")
                && stmts_meth.contains("{ TAG: \"Err\", _0: $te }"),
            "value-returning Method must wrap obj.foo(arg1) in Ok:\n{stmts_meth}"
        );

        // Negative (fail-closed): discriminant-only with drop-bearing `Ok` payload MUST NOT hoist.
        let (stmts_drop, _val_drop, hoisted_drop) =
            lower_case(t_res_drop, b_index_set, s_assign_link, false, true);
        assert!(
            hoisted_drop.is_empty() && stmts_drop.contains("TAG: \"Ok\""),
            "drop-bearing Ok payload must fail closed and not hoist $ht sentinels:\n{stmts_drop}"
        );

        // Node execution check: verify normal & throwing paths for both hoisted & payload-observable forms.
        let mut const_decls = String::new();
        for (k, v) in &hoisted_disc {
            const_decls.push_str(&format!("const {k} = {v};\n"));
        }
        let script = format!(
            "{const_decls}\n\
             function assign_is_ok(obj, arg1, arg2) {{\n\
               let {val_disc};\n\
               {stmts_disc}\n\
               return {val_disc}.TAG === 'Ok';\n\
             }}\n\
             function assign_res(obj, arg1, arg2) {{\n\
               let {val_ret};\n\
               {stmts_ret}\n\
               return {val_ret};\n\
             }}\n\
             const o = {{}};\n\
             if (assign_is_ok(o, 'k', 99) !== true || o.k !== 99) throw new Error('ok path failed');\n\
             const okRes = assign_res(o, 'm', 123);\n\
             if (okRes.TAG !== 'Ok' || okRes._0 !== undefined || o.m !== 123) throw new Error('ok payload wrong');\n\
             const ro = Object.defineProperty({{}}, 'bad', {{ set() {{ throw new TypeError('readonly'); }} }});\n\
             if (assign_is_ok(ro, 'bad', 1) !== false) throw new Error('err is_ok failed');\n\
             const errRes = assign_res(ro, 'bad', 1);\n\
             if (errRes.TAG !== 'Err' || !(errRes._0 instanceof TypeError)) throw new Error('err payload wrong');\n"
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node execution");
        assert!(
            out.status.success(),
            "node failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}
