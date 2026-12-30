//! Key encoding/lookup lowering, `Option` layout helpers, and iterator metadata validation.

use std::collections::BTreeSet;

use mires_runtime::rt_helper::ShimHelper;

use crate::jir::semantic::{BodySemantic, StandardOperation};
use crate::jir::types::{
    AdtKind, AllocatorIdentity, EnumRepr, FieldKey, NominalAbi, PinnedBoundary,
    RepresentationCandidate, SpecializedEnumRepr, TypeDescriptor, TypeId, TypeKind, TypeTable,
    WireEnumRepr,
};
use crate::jsast::{self, BinOp, Expr, Stmt};
use crate::lower::semantic_ops::{
    is_trivial_clone_primitive, slot_type, type_get, unsigned_bits, LowerCx, SemanticDecline,
    SignatureSlot,
};
use crate::ptr;

use super::classify::{
    classify_key, cow_str_layout, is_u16_ty, is_u8_ty, native_vec_string_field, rc_str_ptr_field,
    simple_tagged_enum_layout, validate_kv, BaselineStringLayout, CloneValKind, IterFamily,
    IterReceiver, KeyKind, KeyLowering, PackedTupleSpec, SimpleTaggedEnumLayout,
    SimpleTaggedEnumPayload, StrPairElem, ValidatedCollection,
};
use super::{
    emit_rt_call, MapLowerConfig, MapProofs, ObjIdRawPtrMode, ShallowCopyPlan, ShallowFieldKey,
    ValueClonePlan,
};

pub(super) struct BTreeMapKv<'a> {
    pub(super) owner_desc: &'a TypeDescriptor,
    pub(super) k_desc: &'a TypeDescriptor,
    pub(super) k_kind: KeyKind,
    pub(super) raw_v_ty: TypeId,
    pub(super) v_desc: &'a TypeDescriptor,
}

pub(super) fn map_kv_full<'a>(cx: &LowerCx<'a>) -> Result<BTreeMapKv<'a>, SemanticDecline> {
    let mut map_ty = match cx.semantic {
        BodySemantic::DropGlue { ty: dropped, .. } => dropped,
        BodySemantic::Standard(StandardOperation::BTreeMapNew) => cx.sig.result,
        BodySemantic::Standard(op) if op.is_btree_map_direct_op() => cx
            .sig
            .arguments
            .first()
            .copied()
            .ok_or(SemanticDecline::WrongArgumentType(0))?,
        BodySemantic::Standard(op) => return Err(SemanticDecline::UnsupportedOperation(op)),
        BodySemantic::Ordinary
        | BodySemantic::StdContainerDrop
        | BodySemantic::PanicImpl
        | BodySemantic::JsExport
        | BodySemantic::JsExportUnchecked
        | BodySemantic::JsExportOut
        | BodySemantic::JsMarshalToJs
        | BodySemantic::JsMarshalFromJs
        | BodySemantic::JsCodecToJs
        | BodySemantic::JsCodecFromJs => {
            return Err(SemanticDecline::NotAStandardOperation);
        }
    };
    if let TypeKind::Reference { pointee, .. } = type_get(cx.table, map_ty)?.kind {
        map_ty = pointee;
    }
    let map_desc = type_get(cx.table, cx.table.peeled(map_ty))?;
    if map_desc.candidate() != RepresentationCandidate::BTreeMap
        || map_desc.abi() != NominalAbi::Rust
        || map_desc.allocator() != AllocatorIdentity::Global
        || map_desc.boundary() != PinnedBoundary::None
        || !map_desc.layout.is_sized()
        || map_desc.layout.is_zst()
    {
        return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
    }
    let TypeKind::Adt { args, .. } = &map_desc.kind else {
        return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
    };
    let (k_desc, k_kind, raw_v_ty, v_desc) = validate_kv(cx, args)?;
    Ok(BTreeMapKv {
        owner_desc: map_desc,
        k_desc,
        k_kind,
        raw_v_ty,
        v_desc,
    })
}

pub(super) fn map_kv<'a>(
    cx: &LowerCx<'a>,
) -> Result<(&'a TypeDescriptor, &'a TypeDescriptor), SemanticDecline> {
    let kv = map_kv_full(cx)?;
    Ok((kv.k_desc, kv.v_desc))
}

pub(super) fn iter_kv<'a>(
    cx: &LowerCx<'a>,
    recv: IterReceiver,
) -> Result<BTreeMapKv<'a>, SemanticDecline> {
    let raw_ty = match recv {
        IterReceiver::None => cx.sig.result,
        IterReceiver::Shared | IterReceiver::Mutable | IterReceiver::MutableOrValue => {
            let arg0 = *cx
                .sig
                .arguments
                .first()
                .ok_or(SemanticDecline::WrongArgumentType(0))?;
            match (recv, &type_get(cx.table, cx.table.peeled(arg0))?.kind) {
                (
                    IterReceiver::Shared,
                    TypeKind::Reference {
                        pointee,
                        mutable: false,
                    },
                ) => *pointee,
                (
                    IterReceiver::Mutable | IterReceiver::MutableOrValue,
                    TypeKind::Reference {
                        pointee,
                        mutable: true,
                    },
                ) => *pointee,
                (IterReceiver::MutableOrValue, TypeKind::Adt { .. }) => arg0,
                _ => {
                    return Err(SemanticDecline::WrongReferenceKind(
                        SignatureSlot::Argument(0),
                    ))
                }
            }
        }
    };
    let iter_desc = type_get(cx.table, cx.table.peeled(raw_ty))?;
    if !iter_desc.layout.is_sized() || iter_desc.layout.is_zst() {
        return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
    }
    let TypeKind::Adt {
        args,
        kind: AdtKind::Struct { .. },
        ..
    } = &iter_desc.kind
    else {
        return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
    };
    let (k_desc, k_kind, raw_v_ty, v_desc) = validate_kv(cx, args)?;
    Ok(BTreeMapKv {
        owner_desc: iter_desc,
        k_desc,
        k_kind,
        raw_v_ty,
        v_desc,
    })
}

pub(super) fn check_preserve_key_match(
    k_kind: KeyKind,
    cfg: MapLowerConfig,
) -> Result<(), SemanticDecline> {
    if cfg.preserve_key && k_kind != KeyKind::OwnedString {
        return Err(SemanticDecline::WrongArgumentType(0));
    }
    Ok(())
}

pub(super) fn check_ordered_config(
    cx: &LowerCx<'_>,
    k_kind: KeyKind,
    family: IterFamily,
    cfg: MapLowerConfig,
) -> Result<(), SemanticDecline> {
    check_preserve_key_match(k_kind, cfg)?;
    match k_kind {
        KeyKind::Primitive => {}
        KeyKind::StrRef | KeyKind::OwnedString => {
            if !cfg.str_repr.is_bytes() || !cx.str_repr.is_bytes() {
                return Err(SemanticDecline::WrongArgumentType(0));
            }
        }
        KeyKind::FieldlessEnum
        | KeyKind::SimpleTaggedEnum
        | KeyKind::PackedIntTuple(_)
        | KeyKind::IntPair64(_)
        | KeyKind::StrPair { .. }
        | KeyKind::JsString
        | KeyKind::RcStr
        | KeyKind::CowStr
        | KeyKind::ThinRawPtr { .. }
        | KeyKind::ObjIdRawPtr(_)
        | KeyKind::U16SliceRef
        | KeyKind::OwnedU16Vec
        | KeyKind::U8SliceRef
        | KeyKind::OwnedU8Vec => {
            return Err(SemanticDecline::WrongArgumentType(0));
        }
    }
    if k_kind == KeyKind::OwnedString && family != IterFamily::Values && !cfg.preserve_key {
        return Err(SemanticDecline::WrongArgumentType(0));
    }
    Ok(())
}

pub(super) fn classify_clone_val(
    cx: &LowerCx<'_>,
    raw_v_ty: TypeId,
    v_desc: &TypeDescriptor,
    cfg: MapLowerConfig,
    proofs: &MapProofs,
) -> Option<CloneValKind> {
    // Inspect UNPEELED `raw_v_desc` before treating ZSTs, primitives, `&str`, or `String` as
    // trivially copyable/clonable: a user ZST struct (`struct Probe;`) or transparent wrapper
    // (`struct Wrap(u32)`) can define a custom `impl Clone` with observable side effects.
    let raw_v_desc = cx.table.get(raw_v_ty)?;
    if matches!(&raw_v_desc.kind, TypeKind::Tuple(elems) if elems.is_empty()) {
        return Some(CloneValKind::Zst);
    }
    if !raw_v_desc.js.is_indirect
        && (is_trivial_clone_primitive(raw_v_desc)
            || (!cx.str_repr.is_fat()
                && matches!(
                    raw_v_desc.kind,
                    TypeKind::Reference {
                        pointee,
                        mutable: false,
                    } if cx
                        .table
                        .get(cx.table.peeled(pointee))
                        .is_some_and(|d| d.kind == TypeKind::Str)
                )))
    {
        return Some(CloneValKind::DirectCopy);
    }
    if raw_v_desc.js.is_indirect
        && raw_v_desc.candidate() == RepresentationCandidate::String
        && raw_v_desc.allocator() == AllocatorIdentity::Global
        && !raw_v_desc.layout.has_own_drop()
        && cx.native_string_enabled
        && cfg.str_repr.is_bytes()
        && !cx.str_repr.is_fat()
    {
        return Some(CloneValKind::NativeString);
    }
    let _ = v_desc;
    proofs.value_clone.clone().map(CloneValKind::Plan)
}

/// Emits statements + cloned value expression for a single value `raw_val` (already extracted from
/// `[v, orig_k]` when `preserve_key`, or the map entry itself otherwise).
///
/// When `boxed_slot` is `true`, `raw_val` is a 1-element `[v]` slot array (for direct values) and
/// the returned expression is likewise wrapped as `[cloned]`.
pub(super) fn emit_clone_val_expr(
    val_kind: &CloneValKind,
    raw_val: Expr,
    boxed_slot: bool,
    refs: &mut BTreeSet<crate::item::JsName>,
) -> (Vec<Stmt>, Expr) {
    match val_kind {
        CloneValKind::Zst => (Vec::new(), jsast::num(0)),
        CloneValKind::DirectCopy => {
            if boxed_slot {
                (
                    Vec::new(),
                    jsast::array(vec![jsast::index(raw_val, jsast::num(0))]),
                )
            } else {
                (Vec::new(), raw_val)
            }
        }
        CloneValKind::NativeString => {
            let s = jsast::member(raw_val, "s");
            let stmts = vec![jsast::const_("$ncs", s)];
            let s_id = jsast::id("$ncs");
            (
                stmts,
                jsast::object_of(vec![
                    ("s", s_id.clone()),
                    ("cap", jsast::member(s_id, "length")),
                ]),
            )
        }
        CloneValKind::Plan(plan) => match plan {
            ValueClonePlan::CallFn {
                fn_name,
                val_is_indirect,
            } => {
                refs.insert(fn_name.clone());
                let arg = if *val_is_indirect {
                    raw_val
                } else if boxed_slot {
                    ptr::slot(raw_val, jsast::num(0))
                } else {
                    ptr::slot(jsast::array(vec![raw_val]), jsast::num(0))
                };
                let call = jsast::call(jsast::id(fn_name.as_str()), vec![arg]);
                if !*val_is_indirect && boxed_slot {
                    (Vec::new(), jsast::array(vec![call]))
                } else {
                    (Vec::new(), call)
                }
            }
            ValueClonePlan::NativeRc {
                val_is_indirect,
                ptr_field,
                is_fat,
            } => {
                let carrier = if *val_is_indirect {
                    jsast::member(raw_val, ptr_field.clone())
                } else if boxed_slot {
                    jsast::index(raw_val, jsast::num(0))
                } else {
                    raw_val
                };
                let r_id = jsast::id("$ncr");
                let cell = if *is_fat {
                    jsast::member(r_id.clone(), ptr::PTR)
                } else {
                    r_id.clone()
                };
                let inc = jsast::compound_assign(
                    jsast::CompoundOp::Add,
                    jsast::AssignTarget::member(cell, "$rc"),
                    jsast::num(1),
                );
                let out = if *val_is_indirect {
                    jsast::object_of(vec![(ptr_field.as_str(), r_id)])
                } else if boxed_slot {
                    jsast::array(vec![r_id])
                } else {
                    r_id
                };
                (
                    vec![jsast::const_("$ncr", carrier), jsast::expr_stmt(inc)],
                    out,
                )
            }
            ValueClonePlan::RcFree { rc_direct } => {
                if *rc_direct {
                    if boxed_slot {
                        (
                            Vec::new(),
                            jsast::array(vec![jsast::index(raw_val, jsast::num(0))]),
                        )
                    } else {
                        (Vec::new(), raw_val)
                    }
                } else {
                    (
                        Vec::new(),
                        jsast::object_of(vec![("ptr", jsast::member(raw_val, "ptr"))]),
                    )
                }
            }
            ValueClonePlan::RcCounted { rc_direct } => {
                let cell_expr = if *rc_direct {
                    if boxed_slot {
                        jsast::index(raw_val, jsast::num(0))
                    } else {
                        raw_val
                    }
                } else {
                    jsast::member(raw_val, "ptr")
                };
                let c_id = jsast::id("$ncc");
                let inc = crate::plan::rc_cell::rc_counted_inc_expr(c_id.clone());
                let wrapped = crate::plan::rc_cell::wrap_rc_target(*rc_direct, c_id);
                let out = if *rc_direct && boxed_slot {
                    jsast::array(vec![wrapped])
                } else {
                    wrapped
                };
                (
                    vec![jsast::const_("$ncc", cell_expr), jsast::expr_stmt(inc)],
                    out,
                )
            }
            ValueClonePlan::ShallowCopy(plan) => {
                let mut stmts = Vec::new();
                let mut next_tmp = 0u32;
                let expr = emit_shallow_copy_plan(plan, raw_val, &mut stmts, &mut next_tmp);
                (stmts, expr)
            }
        },
    }
}

fn emit_shallow_copy_plan(
    plan: &ShallowCopyPlan,
    val: Expr,
    stmts: &mut Vec<Stmt>,
    next_tmp: &mut u32,
) -> Expr {
    match plan {
        ShallowCopyPlan::Leaf => val,
        ShallowCopyPlan::FlatObjectAssign => jsast::method_call(
            jsast::id("Object"),
            "assign",
            vec![jsast::object(vec![]), val],
        ),
        ShallowCopyPlan::ArraySlice => jsast::method_call(val, "slice", vec![]),
        ShallowCopyPlan::Struct(fields) => {
            let base = if matches!(val, Expr::Ident(_)) {
                val
            } else {
                let tmp = format!("$ncp{}", *next_tmp);
                *next_tmp += 1;
                stmts.push(jsast::const_(tmp.as_str(), val));
                jsast::id(tmp)
            };
            let entries = fields
                .iter()
                .map(|(key, sub)| {
                    let (prop_name, read) = match key {
                        ShallowFieldKey::Name(name) => {
                            (name.clone(), jsast::member(base.clone(), name.as_str()))
                        }
                        ShallowFieldKey::Index(i) => (
                            i.to_string(),
                            jsast::index(base.clone(), jsast::num(f64::from(*i))),
                        ),
                    };
                    (
                        prop_name,
                        emit_shallow_copy_plan(sub, read, stmts, next_tmp),
                    )
                })
                .collect();
            jsast::object(entries)
        }
        ShallowCopyPlan::Tuple(elems) => {
            let base = if matches!(val, Expr::Ident(_)) {
                val
            } else {
                let tmp = format!("$ncp{}", *next_tmp);
                *next_tmp += 1;
                stmts.push(jsast::const_(tmp.as_str(), val));
                jsast::id(tmp)
            };
            let items = elems
                .iter()
                .enumerate()
                .map(|(i, sub)| {
                    let read = jsast::index(base.clone(), jsast::num(i as f64));
                    emit_shallow_copy_plan(sub, read, stmts, next_tmp)
                })
                .collect();
            jsast::array(items)
        }
        ShallowCopyPlan::NullNiche(inner) => {
            let base = if matches!(val, Expr::Ident(_)) {
                val
            } else {
                let tmp = format!("$ncp{}", *next_tmp);
                *next_tmp += 1;
                stmts.push(jsast::const_(tmp.as_str(), val));
                jsast::id(tmp)
            };
            let mut inner_stmts = Vec::new();
            let cloned = emit_shallow_copy_plan(inner, base.clone(), &mut inner_stmts, next_tmp);
            if inner_stmts.is_empty() {
                jsast::cond(
                    jsast::binary(BinOp::StrictEq, base, jsast::null()),
                    jsast::null(),
                    cloned,
                )
            } else {
                let out_tmp = format!("$ncp{}", *next_tmp);
                *next_tmp += 1;
                stmts.push(jsast::let_(out_tmp.as_str(), jsast::null()));
                inner_stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(out_tmp.as_str()),
                    cloned,
                ));
                stmts.push(jsast::if_(
                    jsast::binary(BinOp::StrictNe, base, jsast::null()),
                    inner_stmts,
                ));
                jsast::id(out_tmp)
            }
        }
    }
}

/// Unwraps a `{ $b, $o }` slot wrapper (from `std::ptr::from_ref`) to its canonical indirect JS
/// object while returning bare JS objects (from `NativeRc::as_ptr`) unchanged, immune to
/// `Object.prototype.$b` pollution via short-circuited own-property check.
pub(crate) fn emit_unwrap_slot_to_obj(p: Expr) -> Expr {
    let has_own_b = jsast::binary(
        BinOp::And,
        jsast::binary(
            BinOp::StrictNe,
            jsast::member(p.clone(), "$b"),
            jsast::undefined(),
        ),
        jsast::method_call(
            jsast::member(
                jsast::member(jsast::id("Object"), "prototype"),
                "hasOwnProperty",
            ),
            "call",
            vec![p.clone(), jsast::string("$b")],
        ),
    );
    jsast::cond(has_own_b, ptr::slot_element(p.clone()), p)
}

pub(super) fn owned_key_lowering(
    cx: &LowerCx<'_>,
    k_desc: &TypeDescriptor,
) -> Result<KeyLowering, SemanticDecline> {
    let k_kind = classify_key(cx.table, k_desc).ok_or(SemanticDecline::WrongArgumentType(1))?;
    owned_key_lowering_for(cx, k_desc, k_kind)
}

pub(super) fn owned_key_lowering_for_validated(
    cx: &LowerCx<'_>,
    validated: &ValidatedCollection<'_>,
) -> Result<KeyLowering, SemanticDecline> {
    if let Some(prop) = validated.newtype_wrapper_prop() {
        let arg_ty = cx
            .table
            .peeled(slot_type(cx.sig, SignatureSlot::Argument(1))?);
        if arg_ty != validated.k_sig_ty(cx.table) {
            return Err(SemanticDecline::WrongArgumentType(1));
        }
        let inner = inner_key_lowering_from_value(cx, validated.k_desc, validated.k_kind)?;
        return Ok(KeyLowering::NewtypeWrap {
            prop: prop.to_owned(),
            inner: Box::new(inner),
        });
    }
    owned_key_lowering_for(cx, validated.k_desc, validated.k_kind)
}

fn inner_key_lowering_from_value(
    cx: &LowerCx<'_>,
    k_desc: &TypeDescriptor,
    k_kind: KeyKind,
) -> Result<KeyLowering, SemanticDecline> {
    match k_kind {
        KeyKind::Primitive | KeyKind::FieldlessEnum | KeyKind::JsString => Ok(KeyLowering::Direct),
        KeyKind::SimpleTaggedEnum => {
            let layout = simple_tagged_enum_layout(cx.table, cx.interns, k_desc)
                .ok_or(SemanticDecline::UnknownLayout)?;
            if layout.has_str_ref && cx.str_repr.is_fat() {
                return Err(SemanticDecline::WrongArgumentType(1));
            }
            Ok(KeyLowering::SimpleTaggedEnum(layout))
        }
        KeyKind::PackedIntTuple(spec) => Ok(KeyLowering::PackedTuple(spec)),
        KeyKind::IntPair64(_) => Ok(KeyLowering::IntPair64),
        KeyKind::StrPair { .. } => Err(SemanticDecline::WrongArgumentType(1)),
        KeyKind::StrRef => {
            if cx.str_repr.is_fat() {
                Ok(KeyLowering::FatStrRef)
            } else {
                Ok(KeyLowering::Direct)
            }
        }
        KeyKind::OwnedString => {
            if cx.native_string_enabled {
                Ok(KeyLowering::NativeString)
            } else if cx.native_vec_enabled {
                let vec_key = native_vec_string_field(cx.table, cx.interns, k_desc.id)
                    .ok_or(SemanticDecline::UnknownLayout)?;
                Ok(KeyLowering::NativeVecString(vec_key))
            } else {
                let layout = BaselineStringLayout::of(cx.table, cx.interns, k_desc.id)
                    .ok_or(SemanticDecline::UnknownLayout)?;
                Ok(KeyLowering::BaselineString(layout))
            }
        }
        KeyKind::RcStr => {
            if cx.str_repr.is_fat() {
                return Err(SemanticDecline::WrongArgumentType(1));
            }
            let ptr_field = rc_str_ptr_field(cx.table, cx.interns, k_desc)
                .ok_or(SemanticDecline::UnknownLayout)?;
            Ok(KeyLowering::RcStr {
                ptr_field,
                is_slot_ref: false,
            })
        }
        KeyKind::CowStr => {
            if !cx.native_string_enabled || cx.str_repr.is_fat() {
                return Err(SemanticDecline::WrongArgumentType(1));
            }
            let layout = cow_str_layout(cx.table, cx.interns, k_desc)
                .ok_or(SemanticDecline::UnknownLayout)?;
            Ok(KeyLowering::CowStr(layout))
        }
        KeyKind::ThinRawPtr { pointee_size } => Ok(KeyLowering::ThinRawPtr { pointee_size }),
        KeyKind::ObjIdRawPtr(mode) => Ok(KeyLowering::ObjIdRawPtr(mode)),
        KeyKind::U16SliceRef => {
            if cx.utf16_str_enabled {
                Ok(KeyLowering::Direct)
            } else {
                Ok(KeyLowering::U16SliceRef)
            }
        }
        KeyKind::OwnedU16Vec => {
            if cx.utf16_str_enabled && cx.native_vec_enabled {
                Ok(KeyLowering::NativeUtf16StrVec)
            } else if cx.native_vec_enabled {
                Ok(KeyLowering::NativeVecU16)
            } else {
                let layout =
                    BaselineStringLayout::of_vec(cx.table, cx.interns, k_desc.id, is_u16_ty)
                        .ok_or(SemanticDecline::UnknownLayout)?;
                Ok(KeyLowering::BaselineVecU16(layout))
            }
        }
        KeyKind::U8SliceRef => Ok(KeyLowering::U8SliceRef),
        KeyKind::OwnedU8Vec => {
            if cx.native_vec_enabled {
                Ok(KeyLowering::NativeVecU8)
            } else {
                let layout =
                    BaselineStringLayout::of_vec(cx.table, cx.interns, k_desc.id, is_u8_ty)
                        .ok_or(SemanticDecline::UnknownLayout)?;
                Ok(KeyLowering::BaselineVecU8(layout))
            }
        }
    }
}

pub(super) fn owned_key_lowering_for(
    cx: &LowerCx<'_>,
    k_desc: &TypeDescriptor,
    k_kind: KeyKind,
) -> Result<KeyLowering, SemanticDecline> {
    let raw_arg_ty = slot_type(cx.sig, SignatureSlot::Argument(1))?;
    let arg_ty = cx.table.peeled(raw_arg_ty);
    if raw_arg_ty != k_desc.id
        && arg_ty != k_desc.id
        && !(k_kind == KeyKind::RcStr && arg_ty == cx.table.peeled(k_desc.id))
    {
        return Err(SemanticDecline::WrongArgumentType(1));
    }
    inner_key_lowering_from_value(cx, k_desc, k_kind)
}

pub(super) fn lookup_key_lowering(
    cx: &LowerCx<'_>,
    k_desc: &TypeDescriptor,
) -> Result<KeyLowering, SemanticDecline> {
    let k_kind = classify_key(cx.table, k_desc).ok_or(SemanticDecline::WrongArgumentType(1))?;
    lookup_key_lowering_for(cx, k_desc, k_kind)
}

pub(super) fn lookup_key_lowering_for_validated(
    cx: &LowerCx<'_>,
    validated: &ValidatedCollection<'_>,
) -> Result<KeyLowering, SemanticDecline> {
    if let Some(prop) = validated.newtype_wrapper_prop() {
        let arg_ty = cx
            .table
            .peeled(slot_type(cx.sig, SignatureSlot::Argument(1))?);
        let TypeKind::Reference {
            pointee,
            mutable: false,
        } = type_get(cx.table, arg_ty)?.kind
        else {
            return Err(SemanticDecline::WrongArgumentType(1));
        };
        let q_ty = cx.table.peeled(pointee);
        if q_ty == validated.k_sig_ty(cx.table) {
            // Non-transparent indirect newtype `&Newtype` is already the JS object `{ [prop]: inner }`.
            let inner = inner_key_lowering_from_value(cx, validated.k_desc, validated.k_kind)?;
            return Ok(KeyLowering::NewtypeWrap {
                prop: prop.to_owned(),
                inner: Box::new(inner),
            });
        }
        // Proven `Borrow<Inner>` or `Borrow<str>` lookup on a non-transparent newtype.
        return lookup_key_lowering_for(cx, validated.k_desc, validated.k_kind);
    }
    lookup_key_lowering_for(cx, validated.k_desc, validated.k_kind)
}

pub(super) fn lookup_key_lowering_for(
    cx: &LowerCx<'_>,
    k_desc: &TypeDescriptor,
    k_kind: KeyKind,
) -> Result<KeyLowering, SemanticDecline> {
    let arg_ty = cx
        .table
        .peeled(slot_type(cx.sig, SignatureSlot::Argument(1))?);
    let TypeKind::Reference {
        pointee,
        mutable: false,
    } = type_get(cx.table, arg_ty)?.kind
    else {
        return Err(SemanticDecline::WrongArgumentType(1));
    };
    let q_ty = cx.table.peeled(pointee);
    let q_desc = type_get(cx.table, q_ty)?;
    match k_kind {
        KeyKind::StrPair { .. } => Err(SemanticDecline::WrongArgumentType(1)),
        KeyKind::Primitive | KeyKind::FieldlessEnum => {
            if q_ty != k_desc.id {
                return Err(SemanticDecline::WrongArgumentType(1));
            }
            Ok(KeyLowering::SlotDeref)
        }
        KeyKind::SimpleTaggedEnum => {
            if q_ty != k_desc.id {
                return Err(SemanticDecline::WrongArgumentType(1));
            }
            let layout = simple_tagged_enum_layout(cx.table, cx.interns, k_desc)
                .ok_or(SemanticDecline::UnknownLayout)?;
            if layout.has_str_ref && cx.str_repr.is_fat() {
                return Err(SemanticDecline::WrongArgumentType(1));
            }
            Ok(KeyLowering::SimpleTaggedEnum(layout))
        }
        KeyKind::PackedIntTuple(spec) => {
            if q_ty != k_desc.id {
                return Err(SemanticDecline::WrongArgumentType(1));
            }
            Ok(KeyLowering::PackedTuple(spec))
        }
        KeyKind::IntPair64(_) => {
            if q_ty != k_desc.id {
                return Err(SemanticDecline::WrongArgumentType(1));
            }
            Ok(KeyLowering::IntPair64)
        }
        KeyKind::JsString => {
            if q_ty != k_desc.id {
                return Err(SemanticDecline::WrongArgumentType(1));
            }
            Ok(KeyLowering::SlotDeref)
        }
        KeyKind::RcStr => {
            if cx.str_repr.is_fat() {
                return Err(SemanticDecline::WrongArgumentType(1));
            }
            if q_desc.kind == TypeKind::Str {
                Ok(KeyLowering::Direct)
            } else if pointee == k_desc.id
                || q_ty == k_desc.id
                || q_ty == cx.table.peeled(k_desc.id)
            {
                let ptr_field = rc_str_ptr_field(cx.table, cx.interns, k_desc)
                    .ok_or(SemanticDecline::UnknownLayout)?;
                Ok(KeyLowering::RcStr {
                    ptr_field,
                    is_slot_ref: !k_desc.js.is_indirect,
                })
            } else {
                Err(SemanticDecline::WrongArgumentType(1))
            }
        }
        KeyKind::CowStr => {
            if !cx.native_string_enabled || cx.str_repr.is_fat() {
                return Err(SemanticDecline::WrongArgumentType(1));
            }
            if q_desc.kind == TypeKind::Str {
                Ok(KeyLowering::Direct)
            } else if q_ty == k_desc.id {
                let layout = cow_str_layout(cx.table, cx.interns, k_desc)
                    .ok_or(SemanticDecline::UnknownLayout)?;
                Ok(KeyLowering::CowStr(layout))
            } else {
                Err(SemanticDecline::WrongArgumentType(1))
            }
        }
        KeyKind::ThinRawPtr { pointee_size } => {
            if q_ty != k_desc.id {
                return Err(SemanticDecline::WrongArgumentType(1));
            }
            Ok(KeyLowering::ThinRawPtrSlotDeref { pointee_size })
        }
        KeyKind::ObjIdRawPtr(mode) => {
            if q_ty != k_desc.id {
                return Err(SemanticDecline::WrongArgumentType(1));
            }
            Ok(KeyLowering::ObjIdRawPtrSlotDeref(mode))
        }
        KeyKind::StrRef => {
            if q_desc.kind == TypeKind::Str {
                if cx.str_repr.is_fat() {
                    Ok(KeyLowering::FatStrRef)
                } else {
                    Ok(KeyLowering::Direct)
                }
            } else if matches!(
                q_desc.kind,
                TypeKind::Reference { pointee: p, mutable: false }
                    if cx.table.get(cx.table.peeled(p)).is_some_and(|d| d.kind == TypeKind::Str)
            ) {
                if cx.str_repr.is_fat() {
                    Ok(KeyLowering::FatStrSlotDeref)
                } else {
                    Ok(KeyLowering::SlotDeref)
                }
            } else {
                Err(SemanticDecline::WrongArgumentType(1))
            }
        }
        KeyKind::OwnedString => {
            if q_desc.kind == TypeKind::Str {
                if cx.str_repr.is_fat() {
                    Ok(KeyLowering::FatStrRef)
                } else {
                    Ok(KeyLowering::Direct)
                }
            } else if q_ty == k_desc.id {
                if cx.native_string_enabled {
                    Ok(KeyLowering::NativeString)
                } else if cx.native_vec_enabled {
                    let vec_key = native_vec_string_field(cx.table, cx.interns, k_desc.id)
                        .ok_or(SemanticDecline::UnknownLayout)?;
                    Ok(KeyLowering::NativeVecString(vec_key))
                } else {
                    let layout = BaselineStringLayout::of(cx.table, cx.interns, k_desc.id)
                        .ok_or(SemanticDecline::UnknownLayout)?;
                    Ok(KeyLowering::BaselineString(layout))
                }
            } else {
                Err(SemanticDecline::WrongArgumentType(1))
            }
        }
        KeyKind::U16SliceRef => {
            if matches!(q_desc.kind, TypeKind::Slice(e) if is_u16_ty(cx.table, e)) {
                if cx.utf16_str_enabled {
                    Ok(KeyLowering::Direct)
                } else {
                    Ok(KeyLowering::U16SliceRef)
                }
            } else if matches!(
                q_desc.kind,
                TypeKind::Reference { pointee: p, mutable: false }
                    if matches!(
                        cx.table.get(cx.table.peeled(p)).map(|d| &d.kind),
                        Some(TypeKind::Slice(e)) if is_u16_ty(cx.table, *e)
                    )
            ) {
                if cx.utf16_str_enabled {
                    Ok(KeyLowering::SlotDeref)
                } else {
                    Ok(KeyLowering::U16SliceSlotDeref)
                }
            } else {
                Err(SemanticDecline::WrongArgumentType(1))
            }
        }
        KeyKind::OwnedU16Vec => {
            if matches!(q_desc.kind, TypeKind::Slice(e) if is_u16_ty(cx.table, e)) {
                if cx.utf16_str_enabled {
                    Ok(KeyLowering::Direct)
                } else {
                    Ok(KeyLowering::U16SliceRef)
                }
            } else if q_ty == k_desc.id {
                if cx.utf16_str_enabled && cx.native_vec_enabled {
                    Ok(KeyLowering::NativeUtf16StrVec)
                } else if cx.native_vec_enabled {
                    Ok(KeyLowering::NativeVecU16)
                } else {
                    let layout =
                        BaselineStringLayout::of_vec(cx.table, cx.interns, k_desc.id, is_u16_ty)
                            .ok_or(SemanticDecline::UnknownLayout)?;
                    Ok(KeyLowering::BaselineVecU16(layout))
                }
            } else {
                Err(SemanticDecline::WrongArgumentType(1))
            }
        }
        KeyKind::U8SliceRef => {
            if matches!(q_desc.kind, TypeKind::Slice(e) if is_u8_ty(cx.table, e)) {
                Ok(KeyLowering::U8SliceRef)
            } else if matches!(
                q_desc.kind,
                TypeKind::Reference { pointee: p, mutable: false }
                    if matches!(
                        cx.table.get(cx.table.peeled(p)).map(|d| &d.kind),
                        Some(TypeKind::Slice(e)) if is_u8_ty(cx.table, *e)
                    )
            ) {
                Ok(KeyLowering::U8SliceSlotDeref)
            } else {
                Err(SemanticDecline::WrongArgumentType(1))
            }
        }
        KeyKind::OwnedU8Vec => {
            if matches!(q_desc.kind, TypeKind::Slice(e) if is_u8_ty(cx.table, e)) {
                Ok(KeyLowering::U8SliceRef)
            } else if q_ty == k_desc.id {
                if cx.native_vec_enabled {
                    Ok(KeyLowering::NativeVecU8)
                } else {
                    let layout =
                        BaselineStringLayout::of_vec(cx.table, cx.interns, k_desc.id, is_u8_ty)
                            .ok_or(SemanticDecline::UnknownLayout)?;
                    Ok(KeyLowering::BaselineVecU8(layout))
                }
            } else {
                Err(SemanticDecline::WrongArgumentType(1))
            }
        }
    }
}

pub(super) fn emit_key(
    lowering: &KeyLowering,
    helpers: &mut BTreeSet<ShimHelper>,
) -> (Option<Stmt>, Expr) {
    emit_key_for_expr(jsast::id("$native1"), lowering, helpers)
}

pub(super) fn emit_key_for_expr(
    arg: Expr,
    lowering: &KeyLowering,
    helpers: &mut BTreeSet<ShimHelper>,
) -> (Option<Stmt>, Expr) {
    match lowering {
        KeyLowering::NewtypeWrap { prop, inner } => {
            emit_key_for_expr(jsast::member(arg, prop.clone()), inner, helpers)
        }
        KeyLowering::Direct => (None, arg),
        KeyLowering::SlotDeref => (None, ptr::slot_element(arg)),
        KeyLowering::PackedTuple(spec) => (None, emit_pack_tuple(arg, *spec)),
        KeyLowering::IntPair64 => (None, arg),
        KeyLowering::RcStr {
            ptr_field,
            is_slot_ref,
        } => {
            let base = if *is_slot_ref {
                ptr::slot_element(arg)
            } else if let Some(field) = ptr_field {
                jsast::member(arg, field.clone())
            } else {
                arg
            };
            let setup = jsast::const_("$nmr", base);
            let r = jsast::id("$nmr");
            let expr = jsast::cond(
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::unary(jsast::UnOp::TypeOf, r.clone()),
                    jsast::string("string"),
                ),
                r.clone(),
                jsast::member(jsast::member(r, "$p"), "$v"),
            );
            (Some(setup), expr)
        }
        KeyLowering::CowStr(layout) => {
            let setup = jsast::const_("$nmc", arg);
            let c = jsast::id("$nmc");
            let tag_val = if layout.borrowed_is_int {
                jsast::num(f64::from(layout.borrowed_idx))
            } else {
                jsast::string("Borrowed")
            };
            let expr = jsast::cond(
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(c.clone(), layout.tag_key.clone()),
                    tag_val,
                ),
                jsast::member(c.clone(), layout.borrowed_field.clone()),
                jsast::member(jsast::member(c, layout.owned_field.clone()), "s"),
            );
            (Some(setup), expr)
        }
        KeyLowering::SimpleTaggedEnum(layout) => emit_simple_tagged_enum_key(arg, layout),
        KeyLowering::ThinRawPtr { pointee_size } => (
            None,
            emit_rt_call(
                helpers,
                ShimHelper::Addr,
                vec![arg, jsast::num(*pointee_size as f64), jsast::num(0)],
            ),
        ),
        KeyLowering::ThinRawPtrSlotDeref { pointee_size } => (
            None,
            emit_rt_call(
                helpers,
                ShimHelper::Addr,
                vec![
                    ptr::slot_element(arg),
                    jsast::num(*pointee_size as f64),
                    jsast::num(0),
                ],
            ),
        ),
        KeyLowering::ObjIdRawPtr(ObjIdRawPtrMode::DirectObj) => (None, arg),
        KeyLowering::ObjIdRawPtrSlotDeref(ObjIdRawPtrMode::DirectObj) => {
            (None, ptr::slot_element(arg))
        }
        KeyLowering::ObjIdRawPtr(ObjIdRawPtrMode::UnwrapSlotToObj) => {
            let setup = jsast::const_("$nmp", arg);
            (Some(setup), emit_unwrap_slot_to_obj(jsast::id("$nmp")))
        }
        KeyLowering::ObjIdRawPtrSlotDeref(ObjIdRawPtrMode::UnwrapSlotToObj) => {
            let setup = jsast::const_("$nmp", ptr::slot_element(arg));
            (Some(setup), emit_unwrap_slot_to_obj(jsast::id("$nmp")))
        }
        KeyLowering::FatStrRef => (
            None,
            emit_rt_call(
                helpers,
                ShimHelper::BstrOf,
                vec![
                    ptr::slot_buf(arg.clone()),
                    ptr::slot_off(arg.clone()),
                    ptr::slot_len(arg),
                ],
            ),
        ),
        KeyLowering::FatStrSlotDeref => {
            let setup = jsast::const_("$nms", ptr::slot_element(arg));
            let s = jsast::id("$nms");
            let expr = emit_rt_call(
                helpers,
                ShimHelper::BstrOf,
                vec![
                    ptr::slot_buf(s.clone()),
                    ptr::slot_off(s.clone()),
                    ptr::slot_len(s),
                ],
            );
            (Some(setup), expr)
        }
        KeyLowering::NativeString => (None, jsast::member(arg, "s")),
        KeyLowering::NativeVecString(vec_key) => {
            let vec_expr = jsast::member(arg, vec_key.clone());
            (
                None,
                emit_rt_call(
                    helpers,
                    ShimHelper::BstrOf,
                    vec![
                        jsast::member(vec_expr.clone(), "buf"),
                        jsast::num(0),
                        jsast::member(vec_expr, "len"),
                    ],
                ),
            )
        }
        KeyLowering::BaselineString(layout) | KeyLowering::BaselineVecU8(layout) => {
            let ptr_expr = layout.member(arg.clone(), &layout.ptr);
            let len_expr = layout.member(arg, &layout.len);
            (
                None,
                emit_rt_call(
                    helpers,
                    ShimHelper::BstrOf,
                    vec![
                        ptr::slot_buf(ptr_expr.clone()),
                        ptr::slot_off(ptr_expr),
                        len_expr,
                    ],
                ),
            )
        }
        KeyLowering::U16SliceRef => (
            None,
            emit_rt_call(
                helpers,
                ShimHelper::U16Key,
                vec![
                    ptr::slot_buf(arg.clone()),
                    ptr::slot_off(arg.clone()),
                    ptr::slot_len(arg),
                ],
            ),
        ),
        KeyLowering::U16SliceSlotDeref => {
            let setup = jsast::const_("$nms", ptr::slot_element(arg));
            let s = jsast::id("$nms");
            let expr = emit_rt_call(
                helpers,
                ShimHelper::U16Key,
                vec![
                    ptr::slot_buf(s.clone()),
                    ptr::slot_off(s.clone()),
                    ptr::slot_len(s),
                ],
            );
            (Some(setup), expr)
        }
        KeyLowering::NativeUtf16StrVec => (None, jsast::member(arg, "buf")),
        KeyLowering::NativeVecU16 => (
            None,
            emit_rt_call(
                helpers,
                ShimHelper::U16Key,
                vec![
                    jsast::member(arg.clone(), "buf"),
                    jsast::num(0),
                    jsast::member(arg, "len"),
                ],
            ),
        ),
        KeyLowering::BaselineVecU16(layout) => {
            let ptr_expr = layout.member(arg.clone(), &layout.ptr);
            let len_expr = layout.member(arg, &layout.len);
            (
                None,
                emit_rt_call(
                    helpers,
                    ShimHelper::U16Key,
                    vec![
                        ptr::slot_buf(ptr_expr.clone()),
                        ptr::slot_off(ptr_expr),
                        len_expr,
                    ],
                ),
            )
        }
        KeyLowering::U8SliceRef => (
            None,
            emit_rt_call(
                helpers,
                ShimHelper::BstrOf,
                vec![
                    ptr::slot_buf(arg.clone()),
                    ptr::slot_off(arg.clone()),
                    ptr::slot_len(arg),
                ],
            ),
        ),
        KeyLowering::U8SliceSlotDeref => {
            let setup = jsast::const_("$nms", ptr::slot_element(arg));
            let s = jsast::id("$nms");
            let expr = emit_rt_call(
                helpers,
                ShimHelper::BstrOf,
                vec![
                    ptr::slot_buf(s.clone()),
                    ptr::slot_off(s.clone()),
                    ptr::slot_len(s),
                ],
            );
            (Some(setup), expr)
        }
        KeyLowering::NativeVecU8 => (
            None,
            emit_rt_call(
                helpers,
                ShimHelper::BstrOf,
                vec![
                    jsast::member(arg.clone(), "buf"),
                    jsast::num(0),
                    jsast::member(arg, "len"),
                ],
            ),
        ),
    }
}

#[derive(Clone, Eq, PartialEq)]
enum SimpleKeyOut {
    Num(i32),
    FieldDirect(String),
    ConstStr(String),
    BoolStr { prefix: char, field: String },
    PrefixAdd { prefix: char, field: String },
}

fn emit_simple_key_out(base: &Expr, out: &SimpleKeyOut) -> Expr {
    match out {
        SimpleKeyOut::Num(n) => jsast::num(f64::from(*n)),
        SimpleKeyOut::FieldDirect(field) => jsast::member(base.clone(), field.clone()),
        SimpleKeyOut::ConstStr(s) => jsast::string(s.clone()),
        SimpleKeyOut::BoolStr { prefix, field } => jsast::cond(
            jsast::member(base.clone(), field.clone()),
            jsast::string(format!("{prefix}1")),
            jsast::string(format!("{prefix}0")),
        ),
        SimpleKeyOut::PrefixAdd { prefix, field } => jsast::binary(
            BinOp::Add,
            jsast::string(prefix.to_string()),
            jsast::member(base.clone(), field.clone()),
        ),
    }
}

fn emit_simple_tagged_enum_key(arg: Expr, layout: &SimpleTaggedEnumLayout) -> (Option<Stmt>, Expr) {
    let mut outs: Vec<SimpleKeyOut> = Vec::with_capacity(layout.variants.len());
    if layout.type_disjoint {
        let has_unsigned_num = layout.variants.iter().any(|v| {
            matches!(
                v.payload,
                SimpleTaggedEnumPayload::Char | SimpleTaggedEnumPayload::UnsignedInt32
            )
        });
        let mut unit_rank = 0i32;
        for v in &layout.variants {
            if let Some(field) = &v.field {
                outs.push(SimpleKeyOut::FieldDirect(field.clone()));
            } else {
                let code = if has_unsigned_num {
                    -(unit_rank + 1)
                } else {
                    unit_rank
                };
                unit_rank += 1;
                outs.push(SimpleKeyOut::Num(code));
            }
        }
    } else {
        for (vi, v) in layout.variants.iter().enumerate() {
            let prefix = char::from(b'0' + vi as u8);
            match (v.payload, &v.field) {
                (SimpleTaggedEnumPayload::Unit, None) => {
                    outs.push(SimpleKeyOut::ConstStr(prefix.to_string()));
                }
                (SimpleTaggedEnumPayload::Bool, Some(field)) => {
                    outs.push(SimpleKeyOut::BoolStr {
                        prefix,
                        field: field.clone(),
                    });
                }
                (
                    SimpleTaggedEnumPayload::Char
                    | SimpleTaggedEnumPayload::UnsignedInt32
                    | SimpleTaggedEnumPayload::SignedInt32
                    | SimpleTaggedEnumPayload::BigInt64
                    | SimpleTaggedEnumPayload::StrRef
                    | SimpleTaggedEnumPayload::JsString,
                    Some(field),
                ) => {
                    outs.push(SimpleKeyOut::PrefixAdd {
                        prefix,
                        field: field.clone(),
                    });
                }
                (
                    SimpleTaggedEnumPayload::Bool
                    | SimpleTaggedEnumPayload::Char
                    | SimpleTaggedEnumPayload::UnsignedInt32
                    | SimpleTaggedEnumPayload::SignedInt32
                    | SimpleTaggedEnumPayload::BigInt64
                    | SimpleTaggedEnumPayload::StrRef
                    | SimpleTaggedEnumPayload::JsString,
                    None,
                )
                | (SimpleTaggedEnumPayload::Unit, Some(_)) => {
                    outs.push(SimpleKeyOut::ConstStr(prefix.to_string()));
                }
            }
        }
    }

    // Choose the output shared by the most variants as the default ternary fallback so identical
    // direct payload reads (e.g. `$nmc._0` across `Bool`/`Number`/`Text`) collapse to one arm.
    let mut default_idx = outs.len() - 1;
    let mut best_count = 0usize;
    for (i, candidate) in outs.iter().enumerate() {
        let count = outs.iter().filter(|o| *o == candidate).count();
        if count >= best_count {
            best_count = count;
            default_idx = i;
        }
    }
    let default_out = &outs[default_idx];
    if best_count == outs.len() {
        return (None, emit_simple_key_out(&arg, default_out));
    }

    let setup = jsast::const_("$nmc", arg);
    let c = jsast::id("$nmc");
    let mut acc = emit_simple_key_out(&c, default_out);
    for (v, out) in layout.variants.iter().zip(outs.iter()).rev() {
        if out == default_out {
            continue;
        }
        let tag_val = if layout.tag_is_int {
            jsast::num(f64::from(v.idx))
        } else {
            jsast::string(v.name.clone())
        };
        acc = jsast::cond(
            jsast::binary(
                BinOp::StrictEq,
                jsast::member(c.clone(), layout.tag_key.clone()),
                tag_val,
            ),
            emit_simple_key_out(&c, out),
            acc,
        );
    }
    (Some(setup), acc)
}

pub(super) enum ExpectedOptionPayload {
    Value(TypeId),
    Ref { pointee: TypeId, mutable: bool },
    RefPair { first: TypeId, second: TypeId },
    RefMutPair { first: TypeId, second: TypeId },
    ValuePair { first: TypeId, second: TypeId },
}

pub(super) fn is_ref_to(table: &TypeTable, ty: TypeId, pointee: TypeId, mutable: bool) -> bool {
    type_get(table, table.peeled(ty)).is_ok_and(|d| {
        matches!(
            d.kind,
            TypeKind::Reference {
                pointee: p,
                mutable: m,
            } if table.peeled(p) == pointee && m == mutable
        )
    })
}

pub(super) fn is_shared_ref_to(table: &TypeTable, ty: TypeId, pointee: TypeId) -> bool {
    is_ref_to(table, ty, pointee, false)
}

pub(super) fn zst_ref_expr(v_desc: &TypeDescriptor) -> Expr {
    let align = v_desc.layout.align().unwrap_or(1).max(1);
    ptr::slot(jsast::null(), jsast::num(align as f64))
}

pub(super) fn unsigned_part(expr: Expr, bits: u8, is_bool: bool) -> Expr {
    if is_bool {
        jsast::cond(expr, jsast::num(1), jsast::num(0))
    } else if bits == 32 {
        jsast::binary(BinOp::UShr, expr, jsast::num(0))
    } else {
        let mask = (1u32 << bits) - 1;
        jsast::binary(BinOp::BitAnd, expr, jsast::num(f64::from(mask)))
    }
}

pub(super) fn decode_part(expr: Expr, bits: u8, signed: bool, is_bool: bool) -> Expr {
    if is_bool {
        jsast::binary(BinOp::StrictNe, expr, jsast::num(0))
    } else if !signed {
        expr
    } else if bits == 32 {
        jsast::binary(BinOp::BitOr, expr, jsast::num(0))
    } else {
        let shift = 32 - u32::from(bits);
        jsast::binary(
            BinOp::Shr,
            jsast::binary(BinOp::Shl, expr, jsast::num(f64::from(shift))),
            jsast::num(f64::from(shift)),
        )
    }
}

pub(crate) fn emit_pack_tuple(tuple_expr: Expr, spec: PackedTupleSpec) -> Expr {
    let a = unsigned_part(
        jsast::index(tuple_expr.clone(), jsast::num(0)),
        spec.a.bits,
        spec.a.is_bool(),
    );
    let b = unsigned_part(
        jsast::index(tuple_expr, jsast::num(1)),
        spec.b.bits,
        spec.b.is_bool(),
    );
    if spec.fits_u32() {
        let shifted = jsast::binary(BinOp::Shl, a, jsast::num(f64::from(spec.b.bits)));
        jsast::binary(
            BinOp::UShr,
            jsast::binary(BinOp::BitOr, shifted, b),
            jsast::num(0),
        )
    } else {
        let mult = (1u64 << spec.b.bits) as f64;
        jsast::binary(
            BinOp::Add,
            jsast::binary(BinOp::Mul, a, jsast::num(mult)),
            b,
        )
    }
}

pub(crate) fn emit_unpack_tuple(key_expr: Expr, spec: PackedTupleSpec) -> Expr {
    if spec.fits_u32() {
        let a_raw = jsast::binary(
            BinOp::UShr,
            key_expr.clone(),
            jsast::num(f64::from(spec.b.bits)),
        );
        let b_mask = (1u32 << spec.b.bits) - 1;
        let b_raw = jsast::binary(BinOp::BitAnd, key_expr, jsast::num(f64::from(b_mask)));
        jsast::array(vec![
            decode_part(a_raw, spec.a.bits, spec.a.is_signed(), spec.a.is_bool()),
            decode_part(b_raw, spec.b.bits, spec.b.is_signed(), spec.b.is_bool()),
        ])
    } else {
        let mult = (1u64 << spec.b.bits) as f64;
        let a_raw = jsast::method_call(
            jsast::id("Math"),
            "floor",
            vec![jsast::binary(
                BinOp::Div,
                key_expr.clone(),
                jsast::num(mult),
            )],
        );
        let b_raw = jsast::binary(BinOp::Rem, key_expr, jsast::num(mult));
        jsast::array(vec![
            decode_part(a_raw, spec.a.bits, spec.a.is_signed(), spec.a.is_bool()),
            decode_part(b_raw, spec.b.bits, spec.b.is_signed(), spec.b.is_bool()),
        ])
    }
}

/// Lowering plan for a `(String, String)` / `(&str, &str)` / `(String, &str)` / `(&str, String)`
/// 2-tuple key used by `MapStorage::NestedStrMap`.
pub(super) struct StrPairKeyLowering {
    pub(super) elem0: KeyLowering,
    pub(super) elem1: KeyLowering,
}

fn str_elem_lowering(
    cx: &LowerCx<'_>,
    elem_ty: TypeId,
    elem_kind: StrPairElem,
) -> Result<KeyLowering, SemanticDecline> {
    let desc = type_get(cx.table, elem_ty)?;
    match elem_kind {
        StrPairElem::StrRef => inner_key_lowering_from_value(cx, desc, KeyKind::StrRef),
        StrPairElem::OwnedString => inner_key_lowering_from_value(cx, desc, KeyKind::OwnedString),
    }
}

pub(super) fn str_pair_key_lowering(
    cx: &LowerCx<'_>,
    validated: &ValidatedCollection<'_>,
    owned: bool,
) -> Result<StrPairKeyLowering, SemanticDecline> {
    let KeyKind::StrPair { a, b } = validated.k_kind else {
        return Err(SemanticDecline::WrongArgumentType(1));
    };
    let TypeKind::Tuple(k_elems) = &validated.k_desc.kind else {
        return Err(SemanticDecline::WrongArgumentType(1));
    };
    if k_elems.len() != 2 {
        return Err(SemanticDecline::WrongArgumentType(1));
    }
    let arg_ty = cx
        .table
        .peeled(slot_type(cx.sig, SignatureSlot::Argument(1))?);
    let tuple_ty = if owned {
        arg_ty
    } else {
        let TypeKind::Reference {
            pointee,
            mutable: false,
        } = type_get(cx.table, arg_ty)?.kind
        else {
            return Err(SemanticDecline::WrongArgumentType(1));
        };
        cx.table.peeled(pointee)
    };
    if tuple_ty != validated.k_desc.id {
        return Err(SemanticDecline::WrongArgumentType(1));
    }
    Ok(StrPairKeyLowering {
        elem0: str_elem_lowering(cx, k_elems[0], a)?,
        elem1: str_elem_lowering(cx, k_elems[1], b)?,
    })
}

pub(super) fn emit_str_pair_keys(
    lowering: &StrPairKeyLowering,
    helpers: &mut BTreeSet<ShimHelper>,
) -> (Vec<Stmt>, Expr, Expr) {
    let mut stmts = Vec::new();
    let (s0, k0) = emit_key_for_expr(
        jsast::index(jsast::id("$native1"), jsast::num(0)),
        &lowering.elem0,
        helpers,
    );
    if let Some(s) = s0 {
        stmts.push(s);
    }
    let (s1, k1) = emit_key_for_expr(
        jsast::index(jsast::id("$native1"), jsast::num(1)),
        &lowering.elem1,
        helpers,
    );
    if let Some(s) = s1 {
        stmts.push(s);
    }
    (stmts, k0, k1)
}

/// Decodes a stored JS key back into a Rust owned key value (`None` for non-reconstructible keys
/// like `Vec<u16>`/`Vec<u8>` or `OwnedString` without `preserve_key` or unobserved-capacity proof).
pub(super) fn emit_decode_owned_key(
    cx: &LowerCx<'_>,
    key_expr: Expr,
    k_kind: KeyKind,
    key_is_bool: bool,
    string_key_cap_unobserved: bool,
) -> Option<Expr> {
    match k_kind {
        KeyKind::Primitive => {
            if key_is_bool {
                Some(jsast::binary(BinOp::StrictNe, key_expr, jsast::num(0)))
            } else {
                Some(key_expr)
            }
        }
        KeyKind::FieldlessEnum => Some(key_expr),
        KeyKind::PackedIntTuple(spec) => Some(emit_unpack_tuple(key_expr, spec)),
        KeyKind::JsString => Some(key_expr),
        KeyKind::StrRef if !cx.str_repr.is_fat() => Some(key_expr),
        KeyKind::OwnedString
            if cx.native_string_enabled && !cx.str_repr.is_fat() && string_key_cap_unobserved =>
        {
            if matches!(key_expr, Expr::Ident(_)) {
                Some(jsast::object_of(vec![
                    ("s", key_expr.clone()),
                    ("cap", jsast::member(key_expr, "length")),
                ]))
            } else {
                let s = jsast::id("$sk");
                Some(jsast::call(
                    jsast::arrow(
                        vec!["$sk".to_owned()],
                        jsast::object_of(vec![
                            ("s", s.clone()),
                            ("cap", jsast::member(s, "length")),
                        ]),
                    ),
                    vec![key_expr],
                ))
            }
        }
        KeyKind::ObjIdRawPtr(ObjIdRawPtrMode::DirectObj) => Some(key_expr),
        _ => None,
    }
}

/// Decodes a stored JS key back into a Rust owned key value, wrapping `{ [prop]: inner }` for
/// proven non-transparent newtype keys.
pub(super) fn emit_decode_owned_key_for_validated(
    cx: &LowerCx<'_>,
    key_expr: Expr,
    validated: &ValidatedCollection<'_>,
    key_is_bool: bool,
) -> Option<Expr> {
    let inner = emit_decode_owned_key(
        cx,
        key_expr,
        validated.k_kind,
        key_is_bool,
        validated.string_key_cap_unobserved,
    )?;
    if let Some(prop) = validated.newtype_wrapper_prop() {
        Some(jsast::object_of(vec![(prop, inner)]))
    } else {
        Some(inner)
    }
}

/// Locates `Entry::Occupied` and `Entry::Vacant` variant indices, field keys, and inner ADT `TypeId`s.
pub(super) fn entry_enum_layout(
    cx: &LowerCx<'_>,
    entry_ty: TypeId,
) -> Result<(u32, String, TypeId, u32, String, TypeId), SemanticDecline> {
    let peeled = cx.table.peeled(entry_ty);
    let desc = type_get(cx.table, peeled)?;
    let TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &desc.kind
    else {
        return Err(SemanticDecline::WrongReturnType);
    };
    if variants.len() != 2 {
        return Err(SemanticDecline::WrongReturnType);
    }
    let mut occ = None;
    let mut vac = None;
    for (idx, v) in variants.iter().enumerate() {
        let vname = cx.interns.str(v.name).unwrap_or("");
        let [field] = v.fields.as_slice() else {
            return Err(SemanticDecline::WrongReturnType);
        };
        let fname = match field.key {
            FieldKey::Name(id) => cx
                .interns
                .str(id)
                .ok_or(SemanticDecline::WrongReturnType)?
                .to_owned(),
            FieldKey::Index(i) => format!("_{i}"),
            FieldKey::Transparent => return Err(SemanticDecline::WrongReturnType),
        };
        let fty = cx.table.peeled(field.ty);
        if vname == "Occupied" {
            occ = Some((idx as u32, fname, fty));
        } else if vname == "Vacant" {
            vac = Some((idx as u32, fname, fty));
        }
    }
    let (Some((oi, of, oty)), Some((vi, vf, vty))) = (occ, vac) else {
        return Err(SemanticDecline::WrongReturnType);
    };
    Ok((oi, of, oty, vi, vf, vty))
}

pub(super) fn option_layout_for(
    cx: &LowerCx<'_>,
    opt_ty: TypeId,
    expected: ExpectedOptionPayload,
) -> Result<(u32, u32, String), SemanticDecline> {
    let result = type_get(cx.table, cx.table.peeled(opt_ty))?;
    if !matches!(
        cx.table.enum_repr(result.id),
        Some(
            EnumRepr::Wire(WireEnumRepr::Number { .. } | WireEnumRepr::Tag { .. })
                | EnumRepr::Specialized(
                    SpecializedEnumRepr::IntTag { .. }
                        | SpecializedEnumRepr::NullNiche { .. }
                        | SpecializedEnumRepr::SentinelNiche { .. }
                )
        )
    ) {
        return Err(SemanticDecline::WrongReturnType);
    }
    let TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &result.kind
    else {
        return Err(SemanticDecline::WrongReturnType);
    };
    if variants.len() != 2 {
        return Err(SemanticDecline::WrongReturnType);
    }
    let mut none_idx = None;
    let mut some_info = None;
    for (index, variant) in variants.iter().enumerate() {
        match variant.fields.as_slice() {
            [] if none_idx.is_none() => none_idx = Some(index as u32),
            [field] if some_info.is_none() => {
                let field_ty = cx.table.peeled(field.ty);
                let matches = match expected {
                    ExpectedOptionPayload::Value(v_ty) => field_ty == v_ty,
                    ExpectedOptionPayload::Ref { pointee, mutable } => {
                        is_ref_to(cx.table, field_ty, pointee, mutable)
                    }
                    ExpectedOptionPayload::RefPair { first, second } => {
                        type_get(cx.table, field_ty).is_ok_and(|d| match &d.kind {
                            TypeKind::Tuple(elems) if elems.len() == 2 => {
                                is_shared_ref_to(cx.table, elems[0], first)
                                    && is_shared_ref_to(cx.table, elems[1], second)
                            }
                            _ => false,
                        })
                    }
                    ExpectedOptionPayload::RefMutPair { first, second } => {
                        type_get(cx.table, field_ty).is_ok_and(|d| match &d.kind {
                            TypeKind::Tuple(elems) if elems.len() == 2 => {
                                is_shared_ref_to(cx.table, elems[0], first)
                                    && is_ref_to(cx.table, elems[1], second, true)
                            }
                            _ => false,
                        })
                    }
                    ExpectedOptionPayload::ValuePair { first, second } => {
                        type_get(cx.table, field_ty).is_ok_and(|d| match &d.kind {
                            TypeKind::Tuple(elems) if elems.len() == 2 => {
                                cx.table.peeled(elems[0]) == first
                                    && cx.table.peeled(elems[1]) == second
                            }
                            _ => false,
                        })
                    }
                };
                if !matches {
                    return Err(SemanticDecline::WrongReturnType);
                }
                let field_name = match field.key {
                    FieldKey::Name(key_id) => cx
                        .interns
                        .str(key_id)
                        .ok_or(SemanticDecline::WrongReturnType)?
                        .to_owned(),
                    FieldKey::Index(idx) => format!("_{idx}"),
                    FieldKey::Transparent => return Err(SemanticDecline::WrongReturnType),
                };
                some_info = Some((index as u32, field_name));
            }
            _ => return Err(SemanticDecline::WrongReturnType),
        }
    }
    let (Some(none_idx), Some((some_idx, some_field))) = (none_idx, some_info) else {
        return Err(SemanticDecline::WrongReturnType);
    };
    Ok((none_idx, some_idx, some_field))
}

pub(super) fn option_layout(
    cx: &LowerCx<'_>,
    expected: ExpectedOptionPayload,
) -> Result<(u32, u32, String), SemanticDecline> {
    option_layout_for(cx, cx.sig.result, expected)
}

pub(super) fn none_expr_for(
    cx: &LowerCx<'_>,
    opt_ty: TypeId,
    none_idx: u32,
) -> Result<Expr, SemanticDecline> {
    crate::lower::js::value::enum_value(cx.table, cx.interns, opt_ty, none_idx, vec![])
        .ok_or(SemanticDecline::WrongReturnType)
}

pub(super) fn some_expr_for(
    cx: &LowerCx<'_>,
    opt_ty: TypeId,
    some_idx: u32,
    some_field: String,
    payload: Expr,
) -> Result<Expr, SemanticDecline> {
    crate::lower::js::value::enum_value(
        cx.table,
        cx.interns,
        opt_ty,
        some_idx,
        vec![(some_field, payload)],
    )
    .ok_or(SemanticDecline::WrongReturnType)
}

pub(super) fn none_expr(cx: &LowerCx<'_>, none_idx: u32) -> Result<Expr, SemanticDecline> {
    none_expr_for(cx, cx.sig.result, none_idx)
}

pub(super) fn some_expr(
    cx: &LowerCx<'_>,
    some_idx: u32,
    some_field: String,
    payload: Expr,
) -> Result<Expr, SemanticDecline> {
    some_expr_for(cx, cx.sig.result, some_idx, some_field, payload)
}

pub(super) fn check_usize_return(cx: &LowerCx<'_>) -> Result<(), SemanticDecline> {
    check_usize_ty(cx.table, cx.sig.result)
}

pub(super) fn size_hint_layout(cx: &LowerCx<'_>) -> Result<(TypeId, u32, String), SemanticDecline> {
    let ret = type_get(cx.table, cx.table.peeled(cx.sig.result))?;
    let TypeKind::Tuple(elems) = &ret.kind else {
        return Err(SemanticDecline::WrongReturnType);
    };
    if elems.len() != 2 {
        return Err(SemanticDecline::WrongReturnType);
    }
    let lo_ty = cx.table.peeled(elems[0]);
    let lo_desc = type_get(cx.table, lo_ty)?;
    let bits = unsigned_bits(lo_desc)?;
    if bits == 0 || bits > 32 {
        return Err(SemanticDecline::UnsupportedPointerWidth(bits));
    }
    let hi_ty = cx.table.peeled(elems[1]);
    let (_, some_idx, some_field) =
        option_layout_for(cx, hi_ty, ExpectedOptionPayload::Value(lo_ty))?;
    Ok((hi_ty, some_idx, some_field))
}

pub(super) fn check_iter_struct_return(
    cx: &LowerCx<'_>,
    k_id: TypeId,
    v_id: TypeId,
) -> Result<(), SemanticDecline> {
    let res = type_get(cx.table, cx.table.peeled(cx.sig.result))?;
    if !res.layout.is_sized() || res.layout.is_zst() {
        return Err(SemanticDecline::WrongReturnType);
    }
    let TypeKind::Adt {
        args,
        kind: AdtKind::Struct { .. },
        ..
    } = &res.kind
    else {
        return Err(SemanticDecline::WrongReturnType);
    };
    if args.len() < 2 || cx.table.peeled(args[0]) != k_id || cx.table.peeled(args[1]) != v_id {
        return Err(SemanticDecline::WrongReturnType);
    }
    Ok(())
}

pub(super) fn iter_family_of(op: StandardOperation) -> Option<IterFamily> {
    match op {
        StandardOperation::BTreeMapIter
        | StandardOperation::BTreeMapIterNext
        | StandardOperation::BTreeMapIterNextBack
        | StandardOperation::BTreeMapIterSizeHint
        | StandardOperation::BTreeMapIterLen
        | StandardOperation::BTreeMapIterClone
        | StandardOperation::BTreeMapIterDefault => Some(IterFamily::Iter),
        StandardOperation::BTreeMapKeys
        | StandardOperation::BTreeMapKeysNext
        | StandardOperation::BTreeMapKeysNextBack
        | StandardOperation::BTreeMapKeysSizeHint
        | StandardOperation::BTreeMapKeysLen
        | StandardOperation::BTreeMapKeysClone
        | StandardOperation::BTreeMapKeysDefault => Some(IterFamily::Keys),
        StandardOperation::BTreeMapValues
        | StandardOperation::BTreeMapValuesNext
        | StandardOperation::BTreeMapValuesNextBack
        | StandardOperation::BTreeMapValuesSizeHint
        | StandardOperation::BTreeMapValuesLen
        | StandardOperation::BTreeMapValuesClone
        | StandardOperation::BTreeMapValuesDefault => Some(IterFamily::Values),
        StandardOperation::BTreeMapIntoIter
        | StandardOperation::BTreeMapIntoIterNext
        | StandardOperation::BTreeMapIntoIterNextBack
        | StandardOperation::BTreeMapIntoIterSizeHint
        | StandardOperation::BTreeMapIntoIterLen
        | StandardOperation::BTreeMapIntoIterDrop
        | StandardOperation::BTreeMapIntoIterDefault => Some(IterFamily::IntoIter),
        _ => None,
    }
}

pub(super) fn expected_iter_item_payload(
    family: IterFamily,
    k_id: TypeId,
    v_id: TypeId,
) -> ExpectedOptionPayload {
    match family {
        IterFamily::Iter => ExpectedOptionPayload::RefPair {
            first: k_id,
            second: v_id,
        },
        IterFamily::Keys => ExpectedOptionPayload::Ref {
            pointee: k_id,
            mutable: false,
        },
        IterFamily::Values => ExpectedOptionPayload::Ref {
            pointee: v_id,
            mutable: false,
        },
        IterFamily::IntoIter => ExpectedOptionPayload::ValuePair {
            first: k_id,
            second: v_id,
        },
    }
}

pub(super) fn check_usize_ty(table: &TypeTable, ty: TypeId) -> Result<(), SemanticDecline> {
    let desc = type_get(table, table.peeled(ty))?;
    let bits = unsigned_bits(desc)?;
    if bits == 0 || bits > 32 {
        return Err(SemanticDecline::UnsupportedPointerWidth(bits));
    }
    Ok(())
}

pub(super) enum FromIterSource {
    Array { len: u64 },
    NativeVec,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum FromIterElem {
    Direct,
    NativeString,
}

/// Validates that `HashSet::from_iter` / `HashSet::from` takes a `[T; N]` array or native
/// `Vec<T, Global>` whose element type matches `k_desc` and can be copied directly into a native
/// `Set` / `AdaptiveStrMap` / `Tier1Set`.
pub(super) fn classify_from_iter_source(
    cx: &LowerCx<'_>,
    k_desc: &TypeDescriptor,
    k_kind: KeyKind,
) -> Result<(FromIterSource, FromIterElem), SemanticDecline> {
    let elem = match k_kind {
        KeyKind::StrRef if !cx.str_repr.is_fat() => FromIterElem::Direct,
        KeyKind::JsString => FromIterElem::Direct,
        KeyKind::OwnedString if cx.native_string_enabled => FromIterElem::NativeString,
        KeyKind::Primitive => match k_desc.kind {
            TypeKind::Char
            | TypeKind::Integer {
                width:
                    crate::jir::types::IntWidth::W8
                    | crate::jir::types::IntWidth::W16
                    | crate::jir::types::IntWidth::W32,
                ..
            } => FromIterElem::Direct,
            _ => return Err(SemanticDecline::WrongArgumentType(0)),
        },
        _ => return Err(SemanticDecline::WrongArgumentType(0)),
    };
    let arg0_ty = cx
        .table
        .peeled(slot_type(cx.sig, SignatureSlot::Argument(0))?);
    let arg0_desc = type_get(cx.table, arg0_ty)?;
    if let TypeKind::Array { element, length } = arg0_desc.kind {
        if cx.table.peeled(element) == k_desc.id {
            return Ok((FromIterSource::Array { len: length }, elem));
        }
    }
    if cx.native_vec_enabled
        && crate::analysis::heap::is_global_vec_ty(cx.table, arg0_ty)
        && crate::analysis::heap::global_vec_elem_ty(cx.table, arg0_ty).map(|e| cx.table.peeled(e))
            == Some(k_desc.id)
    {
        return Ok((FromIterSource::NativeVec, elem));
    }
    Err(SemanticDecline::WrongArgumentType(0))
}

pub(super) fn bind_receiver(recv: Expr, recv_is_ident: bool, stmts: &mut Vec<Stmt>) -> Expr {
    if recv_is_ident {
        recv
    } else {
        stmts.push(jsast::const_("$nm", recv));
        jsast::id("$nm")
    }
}
