//! Key encoding/lookup lowering, `Option` layout helpers, and iterator metadata validation.

use std::collections::BTreeSet;

use mires_runtime::rt_helper::ShimHelper;

use crate::jir::semantic::{BodySemantic, StandardOperation};
use crate::jir::types::{
    AdtKind, AllocatorIdentity, EnumRepr, FieldKey, NominalAbi, PinnedBoundary,
    RepresentationCandidate, TypeDescriptor, TypeId, TypeKind, TypeTable,
};
use crate::jsast::{self, Expr, Stmt};
use crate::lower::semantic_ops::{
    is_shared_str, is_trivial_clone_primitive, slot_type, type_get, unsigned_bits, LowerCx,
    SemanticDecline, SignatureSlot,
};
use crate::ptr;

use super::classify::{
    classify_key, is_u16_ty, is_u8_ty, native_vec_string_field, validate_kv, BaselineStringLayout,
    CloneValKind, IterFamily, IterReceiver, KeyKind, KeyLowering,
};
use super::{emit_rt_call, MapLowerConfig};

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
            // Exact Rust UTF-8 lexicographical `Ord` on JS strings holds ONLY under `js-str=bytes`
            // (Latin-1 code units 0x00..=0xFF) and without fat-slice `&str` promotion.
            if !cfg.bstr || cx.fat_str {
                return Err(SemanticDecline::WrongArgumentType(0));
            }
        }
        KeyKind::U16SliceRef | KeyKind::OwnedU16Vec | KeyKind::U8SliceRef | KeyKind::OwnedU8Vec => {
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
    v_desc: &TypeDescriptor,
    cfg: MapLowerConfig,
) -> Option<CloneValKind> {
    if !v_desc.js.is_indirect
        && (is_trivial_clone_primitive(v_desc)
            || (!cx.fat_str && is_shared_str(cx.table, v_desc.id)))
    {
        return Some(CloneValKind::DirectCopy);
    }
    if v_desc.js.is_indirect
        && v_desc.candidate() == RepresentationCandidate::String
        && v_desc.allocator() == AllocatorIdentity::Global
        && cx.native_string_enabled
        && cfg.bstr
        && !cx.fat_str
    {
        return Some(CloneValKind::NativeString);
    }
    None
}

pub(super) fn owned_key_lowering(
    cx: &LowerCx<'_>,
    k_desc: &TypeDescriptor,
) -> Result<KeyLowering, SemanticDecline> {
    let k_kind = classify_key(cx.table, k_desc).ok_or(SemanticDecline::WrongArgumentType(1))?;
    owned_key_lowering_for(cx, k_desc, k_kind)
}

pub(super) fn owned_key_lowering_for(
    cx: &LowerCx<'_>,
    k_desc: &TypeDescriptor,
    k_kind: KeyKind,
) -> Result<KeyLowering, SemanticDecline> {
    let arg_ty = cx
        .table
        .peeled(slot_type(cx.sig, SignatureSlot::Argument(1))?);
    if arg_ty != k_desc.id {
        return Err(SemanticDecline::WrongArgumentType(1));
    }
    match k_kind {
        KeyKind::Primitive => Ok(KeyLowering::Direct),
        KeyKind::StrRef => {
            if cx.fat_str {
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
        KeyKind::U16SliceRef => Ok(KeyLowering::U16SliceRef),
        KeyKind::OwnedU16Vec => {
            if cx.native_vec_enabled {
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

pub(super) fn lookup_key_lowering(
    cx: &LowerCx<'_>,
    k_desc: &TypeDescriptor,
) -> Result<KeyLowering, SemanticDecline> {
    let k_kind = classify_key(cx.table, k_desc).ok_or(SemanticDecline::WrongArgumentType(1))?;
    lookup_key_lowering_for(cx, k_desc, k_kind)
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
        KeyKind::Primitive => {
            if q_ty != k_desc.id {
                return Err(SemanticDecline::WrongArgumentType(1));
            }
            Ok(KeyLowering::SlotDeref)
        }
        KeyKind::StrRef => {
            if q_desc.kind == TypeKind::Str {
                if cx.fat_str {
                    Ok(KeyLowering::FatStrRef)
                } else {
                    Ok(KeyLowering::Direct)
                }
            } else if matches!(
                q_desc.kind,
                TypeKind::Reference { pointee: p, mutable: false }
                    if cx.table.get(cx.table.peeled(p)).is_some_and(|d| d.kind == TypeKind::Str)
            ) {
                if cx.fat_str {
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
                if cx.fat_str {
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
                Ok(KeyLowering::U16SliceRef)
            } else if matches!(
                q_desc.kind,
                TypeKind::Reference { pointee: p, mutable: false }
                    if matches!(
                        cx.table.get(cx.table.peeled(p)).map(|d| &d.kind),
                        Some(TypeKind::Slice(e)) if is_u16_ty(cx.table, *e)
                    )
            ) {
                Ok(KeyLowering::U16SliceSlotDeref)
            } else {
                Err(SemanticDecline::WrongArgumentType(1))
            }
        }
        KeyKind::OwnedU16Vec => {
            if matches!(q_desc.kind, TypeKind::Slice(e) if is_u16_ty(cx.table, e)) {
                Ok(KeyLowering::U16SliceRef)
            } else if q_ty == k_desc.id {
                if cx.native_vec_enabled {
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
    let arg = jsast::id("$native1");
    match lowering {
        KeyLowering::Direct => (None, arg),
        KeyLowering::SlotDeref => (None, ptr::slot_element(arg)),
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

pub(super) enum ExpectedOptionPayload {
    Value(TypeId),
    Ref { pointee: TypeId, mutable: bool },
    RefPair { first: TypeId, second: TypeId },
    ValuePair { first: TypeId, second: TypeId },
}

pub(super) fn is_shared_ref_to(table: &TypeTable, ty: TypeId, pointee: TypeId) -> bool {
    type_get(table, table.peeled(ty)).is_ok_and(|d| {
        matches!(
            d.kind,
            TypeKind::Reference {
                pointee: p,
                mutable: false,
            } if table.peeled(p) == pointee
        )
    })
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
            EnumRepr::Tag { fieldless: false }
                | EnumRepr::IntTag { fieldless: false }
                | EnumRepr::NullNiche { .. }
                | EnumRepr::SentinelNiche { .. }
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
                    ExpectedOptionPayload::Ref { pointee, mutable } => type_get(cx.table, field_ty)
                        .is_ok_and(|d| {
                            matches!(
                                d.kind,
                                TypeKind::Reference {
                                    pointee: p,
                                    mutable: m,
                                } if cx.table.peeled(p) == pointee && m == mutable
                            )
                        }),
                    ExpectedOptionPayload::RefPair { first, second } => {
                        type_get(cx.table, field_ty).is_ok_and(|d| match &d.kind {
                            TypeKind::Tuple(elems) if elems.len() == 2 => {
                                is_shared_ref_to(cx.table, elems[0], first)
                                    && is_shared_ref_to(cx.table, elems[1], second)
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

pub(super) fn bind_receiver(recv: Expr, recv_is_ident: bool, stmts: &mut Vec<Stmt>) -> Expr {
    if recv_is_ident {
        recv
    } else {
        stmts.push(jsast::const_("$nm", recv));
        jsast::id("$nm")
    }
}
