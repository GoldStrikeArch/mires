//! The `BTreeMap` family emitters: `new`, `len`, `is_empty`, `clear`, `contains_key`, `get`,
//! `get_mut`, `insert`, `remove`, and `drop`.
//!
//! The carrier is [`Carrier::NativeMap`]: a plain JavaScript `Map` object. Only order-unobserved,
//! default-allocator `BTreeMap<K, V>` values whose key type is a Rust built-in primitive
//! (`bool`, `char`, integer up to 64 bits), `&str`, or `String`, and whose value type has no
//! user-defined `Drop` implementation anywhere inside it, are admitted. Any map that observes
//! `Ord` order (`iter`, `keys`, `values`, `range`, `first_*`, `last_*`, `pop_*`, `into_iter`,
//! `Debug`, `PartialEq`, `Ord`, `Clone`, `Entry`, etc.) is not in the registry and stays on
//! baseline `alloc::collections::BTreeMap`.
//!
//! Direct (non-indirect) values `V` are stored inside a 1-element slot array `[v]` so that
//! `get` / `get_mut` can return `{ buf: box, off: 0 }` with stable address identity and in-place
//! mutability (`*map.get_mut(&k).unwrap() = new_v`). Indirect values `V` are stored directly in
//! the `Map` since `&V` / `&mut V` is already the object itself.

use std::collections::BTreeSet;

use crate::item::JsName;
use crate::jir::interns::Interns;
use crate::jir::repr::Carrier;
use crate::jir::semantic::{BodySemantic, StandardOperation};
use crate::jir::types::{
    AllocatorIdentity, EnumRepr, FieldKey, NominalAbi, NominalForm, PinnedBoundary,
    RepresentationCandidate, TypeDescriptor, TypeId, TypeKind, TypeTable,
};
use crate::jsast::{self, BinOp, Expr, Stmt};
use crate::ptr;

use super::drop::element_drop_is_trivially_nonthrowing;
use super::{slot_type, type_get, unsigned_bits, LowerCx, SemanticDecline, SignatureSlot};

fn receiver() -> Expr {
    jsast::id("$native0")
}

/// Recorded member paths from a baseline `String` value to its `{ buf, off }` pointer and length.
struct BaselineStringLayout {
    ptr: Vec<String>,
    len: Vec<String>,
}

impl BaselineStringLayout {
    fn of(table: &TypeTable, interns: &Interns, ty: TypeId) -> Option<Self> {
        let desc = table.get(ty)?;
        if desc.meta.candidate != RepresentationCandidate::String
            || desc.meta.allocator != AllocatorIdentity::Global
        {
            return None;
        }
        let vec_field = single_real_field(table, interns, ty)?;
        let vector = table.get(vec_field.1)?;
        let element_is_byte = match &vector.kind {
            TypeKind::Adt { args, .. } => args.first().is_some_and(|e| table.byte_element(*e)),
            _ => false,
        };
        if vector.meta.candidate != RepresentationCandidate::Vec || !element_is_byte {
            return None;
        }
        let mut len = None;
        let mut ptr = None;
        walk_string_leaves(
            table,
            interns,
            vec_field.1,
            &[vec_field.0],
            &mut |path, is_ptr| {
                if is_ptr {
                    ptr = Some(path.to_vec());
                } else if path.len() == 2 {
                    len = Some(path.to_vec());
                }
            },
        )?;
        Some(Self {
            ptr: ptr?,
            len: len?,
        })
    }

    fn member(&self, base: Expr, path: &[String]) -> Expr {
        path.iter()
            .fold(base, |expr, key| jsast::member(expr, key.clone()))
    }
}

fn struct_fields(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
) -> Option<Vec<(String, TypeId)>> {
    let TypeKind::Adt { variants, .. } = &table.get(ty)?.kind else {
        return None;
    };
    let [variant] = variants.as_slice() else {
        return None;
    };
    variant
        .fields
        .iter()
        .map(|field| {
            let key = match field.key {
                FieldKey::Name(id) => interns.str(id)?.to_owned(),
                FieldKey::Index(index) => format!("_{index}"),
                FieldKey::Transparent => return None,
            };
            Some((key, field.ty))
        })
        .collect()
}

fn single_real_field(table: &TypeTable, interns: &Interns, ty: TypeId) -> Option<(String, TypeId)> {
    let mut real = struct_fields(table, interns, ty)?
        .into_iter()
        .filter(|(_, field_ty)| !table.is_zst(*field_ty));
    let first = real.next()?;
    real.next().is_none().then_some(first)
}

fn walk_string_leaves(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    path: &[String],
    visit: &mut impl FnMut(&[String], bool),
) -> Option<()> {
    if path.len() > 8 {
        return None;
    }
    for (key, field_ty) in struct_fields(table, interns, ty)? {
        if table.is_zst(field_ty) {
            continue;
        }
        let mut at = path.to_vec();
        at.push(key);
        let peeled = table.peeled(field_ty);
        match table.get(peeled).map(|d| &d.kind) {
            Some(TypeKind::RawPointer { .. } | TypeKind::Reference { .. }) => visit(&at, true),
            Some(TypeKind::Integer { signed: false, .. }) => visit(&at, false),
            _ => walk_string_leaves(table, interns, field_ty, &at, visit)?,
        }
    }
    Some(())
}

enum KeyKind {
    /// Primitive key (`bool`, `char`, integer <= 64 bits).
    Primitive,
    /// `&str` key (always a plain JS string in both UTF-16 and `js-str=bytes` modes).
    StrRef,
    /// Canonical global `String` key (`{ s, cap }` when `native_string_enabled`, else baseline).
    OwnedString,
}

enum KeyLowering {
    /// Argument is already the JS Map key (`$native1`).
    Direct,
    /// Argument is a `{ buf, off }` slot reference to a primitive or `&str` (`$native1.buf[$native1.off]`).
    SlotDeref,
    /// Argument is a fat-slice `&str` (`{ $b, $o, $l }`) decoded via `__rt.bytes_str`.
    FatStrRef,
    /// Argument is a universal native `{ s, cap }` `String` or `&String` (`$native1.s`).
    NativeString,
    /// Argument is a `String` wrapping a universal flat `NativeVec<u8>` (`$native1.<vec>.buf/len`).
    NativeVecString(String),
    /// Argument is a baseline `Vec<u8>` `String` or `&String`.
    BaselineString(BaselineStringLayout),
}

fn native_vec_string_field(table: &TypeTable, interns: &Interns, ty: TypeId) -> Option<String> {
    let desc = table.get(ty)?;
    if desc.meta.candidate != RepresentationCandidate::String
        || desc.meta.allocator != AllocatorIdentity::Global
    {
        return None;
    }
    let (vec_key, vec_ty) = single_real_field(table, interns, ty)?;
    let vector = table.get(vec_ty)?;
    let element_is_byte = match &vector.kind {
        TypeKind::Adt { args, .. } => args.first().is_some_and(|e| table.byte_element(*e)),
        _ => false,
    };
    if vector.meta.candidate == RepresentationCandidate::Vec
        && vector.meta.allocator == AllocatorIdentity::Global
        && element_is_byte
    {
        Some(vec_key)
    } else {
        None
    }
}

fn classify_key(table: &TypeTable, desc: &TypeDescriptor, fat_str: bool) -> Option<KeyKind> {
    if !desc.layout.sized || desc.layout.zst {
        return None;
    }
    match desc.kind {
        TypeKind::Bool | TypeKind::Char => Some(KeyKind::Primitive),
        TypeKind::Integer { bits, .. } if bits <= 64 => Some(KeyKind::Primitive),
        TypeKind::Reference {
            pointee,
            mutable: false,
        } if !fat_str
            && table
                .get(table.peeled(pointee))
                .is_some_and(|p| p.kind == TypeKind::Str) =>
        {
            Some(KeyKind::StrRef)
        }
        _ if desc.meta.candidate == RepresentationCandidate::String
            && desc.meta.allocator == AllocatorIdentity::Global
            && !desc.layout.has_own_drop =>
        {
            Some(KeyKind::OwnedString)
        }
        _ => None,
    }
}

fn map_kv<'a>(
    cx: &LowerCx<'a>,
) -> Result<(&'a TypeDescriptor, &'a TypeDescriptor), SemanticDecline> {
    let mut map_ty = match cx.semantic {
        BodySemantic::DropGlue(dropped) => dropped,
        BodySemantic::Standard(StandardOperation::BTreeMapNew) => cx.sig.result,
        BodySemantic::Standard(
            StandardOperation::BTreeMapLen
            | StandardOperation::BTreeMapIsEmpty
            | StandardOperation::BTreeMapClear
            | StandardOperation::BTreeMapContainsKey
            | StandardOperation::BTreeMapGet
            | StandardOperation::BTreeMapGetMut
            | StandardOperation::BTreeMapInsert
            | StandardOperation::BTreeMapRemove
            | StandardOperation::BTreeMapDrop,
        ) => cx
            .sig
            .arguments
            .first()
            .copied()
            .ok_or(SemanticDecline::WrongArgumentType(0))?,
        BodySemantic::Standard(op) => return Err(SemanticDecline::UnsupportedOperation(op)),
        BodySemantic::Ordinary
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
    let map_desc = type_get(cx.table, map_ty)?;
    if map_desc.meta.candidate != RepresentationCandidate::BTreeMap
        || map_desc.meta.abi != NominalAbi::Rust
        || map_desc.meta.allocator != AllocatorIdentity::Global
        || map_desc.meta.boundary != PinnedBoundary::None
        || !map_desc.layout.sized
        || map_desc.layout.zst
    {
        return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
    }
    let TypeKind::Adt { args, .. } = &map_desc.kind else {
        return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
    };
    let (Some(&k_ty), Some(&v_ty)) = (args.first(), args.get(1)) else {
        return Err(SemanticDecline::UnknownElementLayout);
    };
    let k_desc = type_get(cx.table, cx.table.peeled(k_ty))?;
    if classify_key(cx.table, k_desc, cx.fat_str).is_none() {
        return Err(SemanticDecline::WrongArgumentType(1));
    }
    let v_desc = type_get(cx.table, cx.table.peeled(v_ty))?;
    if !v_desc.layout.sized || v_desc.layout.zst {
        return Err(SemanticDecline::ZeroSizedElement);
    }
    if v_desc.layout.size.is_none() || v_desc.layout.align.is_none() {
        return Err(SemanticDecline::UnknownElementLayout);
    }
    if !element_drop_is_trivially_nonthrowing(cx.table, v_desc.id) {
        return Err(SemanticDecline::ElementHasOwnDrop);
    }
    Ok((k_desc, v_desc))
}

fn owned_key_lowering(
    cx: &LowerCx<'_>,
    k_desc: &TypeDescriptor,
) -> Result<KeyLowering, SemanticDecline> {
    let arg_ty = cx
        .table
        .peeled(slot_type(cx.sig, SignatureSlot::Argument(1))?);
    if arg_ty != k_desc.id {
        return Err(SemanticDecline::WrongArgumentType(1));
    }
    match classify_key(cx.table, k_desc, cx.fat_str) {
        Some(KeyKind::Primitive | KeyKind::StrRef) => Ok(KeyLowering::Direct),
        Some(KeyKind::OwnedString) => {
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
        None => Err(SemanticDecline::WrongArgumentType(1)),
    }
}

fn lookup_key_lowering(
    cx: &LowerCx<'_>,
    k_desc: &TypeDescriptor,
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
    match classify_key(cx.table, k_desc, cx.fat_str) {
        Some(KeyKind::Primitive) => {
            if q_ty != k_desc.id {
                return Err(SemanticDecline::WrongArgumentType(1));
            }
            Ok(KeyLowering::SlotDeref)
        }
        Some(KeyKind::StrRef) => {
            if q_desc.kind == TypeKind::Str {
                Ok(KeyLowering::Direct)
            } else if matches!(
                q_desc.kind,
                TypeKind::Reference { pointee: p, mutable: false }
                    if cx.table.get(cx.table.peeled(p)).is_some_and(|d| d.kind == TypeKind::Str)
            ) {
                Ok(KeyLowering::SlotDeref)
            } else {
                Err(SemanticDecline::WrongArgumentType(1))
            }
        }
        Some(KeyKind::OwnedString) => {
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
        None => Err(SemanticDecline::WrongArgumentType(1)),
    }
}

fn emit_key_expr(lowering: &KeyLowering, helpers: &mut BTreeSet<&'static str>) -> Expr {
    let arg = jsast::id("$native1");
    match lowering {
        KeyLowering::Direct => arg,
        KeyLowering::SlotDeref => jsast::index(
            jsast::member(arg.clone(), rcgjs_object::ptr::BUF),
            jsast::member(arg, rcgjs_object::ptr::OFF),
        ),
        KeyLowering::FatStrRef => {
            helpers.insert("bytes_str");
            jsast::rt_call(
                "bytes_str",
                vec![
                    jsast::member(arg.clone(), rcgjs_object::ptr::BUF),
                    jsast::member(arg.clone(), rcgjs_object::ptr::OFF),
                    jsast::member(arg, rcgjs_object::ptr::LEN),
                ],
            )
        }
        KeyLowering::NativeString => jsast::member(arg, "s"),
        KeyLowering::NativeVecString(vec_key) => {
            helpers.insert("bytes_str");
            let vec_expr = jsast::member(arg, vec_key.clone());
            jsast::rt_call(
                "bytes_str",
                vec![
                    jsast::member(vec_expr.clone(), "buf"),
                    jsast::num(0),
                    jsast::member(vec_expr, "len"),
                ],
            )
        }
        KeyLowering::BaselineString(layout) => {
            helpers.insert("bytes_str");
            let ptr_expr = layout.member(arg.clone(), &layout.ptr);
            let len_expr = layout.member(arg, &layout.len);
            jsast::rt_call(
                "bytes_str",
                vec![
                    jsast::member(ptr_expr.clone(), rcgjs_object::ptr::BUF),
                    jsast::member(ptr_expr, rcgjs_object::ptr::OFF),
                    len_expr,
                ],
            )
        }
    }
}

enum ExpectedOptionPayload {
    Value(TypeId),
    Ref { pointee: TypeId, mutable: bool },
}

fn option_layout(
    cx: &LowerCx<'_>,
    expected: ExpectedOptionPayload,
) -> Result<(u32, u32, String), SemanticDecline> {
    let result = type_get(cx.table, cx.table.peeled(cx.sig.result))?;
    if !matches!(
        result.js.enum_repr,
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
        form: NominalForm::Enum,
        variants,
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
                };
                if !matches {
                    return Err(SemanticDecline::WrongReturnType);
                }
                let FieldKey::Name(key_id) = field.key else {
                    return Err(SemanticDecline::WrongReturnType);
                };
                let Some(field_name) = cx.interns.str(key_id) else {
                    return Err(SemanticDecline::WrongReturnType);
                };
                some_info = Some((index as u32, field_name.to_owned()));
            }
            _ => return Err(SemanticDecline::WrongReturnType),
        }
    }
    let (Some(none_idx), Some((some_idx, some_field))) = (none_idx, some_info) else {
        return Err(SemanticDecline::WrongReturnType);
    };
    Ok((none_idx, some_idx, some_field))
}

fn none_expr(cx: &LowerCx<'_>, none_idx: u32) -> Result<Expr, SemanticDecline> {
    crate::lower::js::value::enum_value(cx.table, cx.interns, cx.sig.result, none_idx, vec![])
        .ok_or(SemanticDecline::WrongReturnType)
}

fn some_expr(
    cx: &LowerCx<'_>,
    some_idx: u32,
    some_field: String,
    payload: Expr,
) -> Result<Expr, SemanticDecline> {
    crate::lower::js::value::enum_value(
        cx.table,
        cx.interns,
        cx.sig.result,
        some_idx,
        vec![(some_field, payload)],
    )
    .ok_or(SemanticDecline::WrongReturnType)
}

// -- Legality checks -------------------------------------------------------------------------

pub(super) fn legality_new(cx: &LowerCx<'_>) -> Result<(), SemanticDecline> {
    map_kv(cx)?;
    Ok(())
}

pub(super) fn legality_len(cx: &LowerCx<'_>) -> Result<(), SemanticDecline> {
    map_kv(cx)?;
    let ret = type_get(cx.table, cx.sig.result)?;
    let bits = unsigned_bits(ret)?;
    if bits == 0 || bits > 32 {
        return Err(SemanticDecline::UnsupportedPointerWidth(bits));
    }
    Ok(())
}

pub(super) fn legality_is_empty(cx: &LowerCx<'_>) -> Result<(), SemanticDecline> {
    map_kv(cx)?;
    if type_get(cx.table, cx.sig.result)?.kind != TypeKind::Bool {
        return Err(SemanticDecline::WrongReturnType);
    }
    Ok(())
}

pub(super) fn legality_unit(cx: &LowerCx<'_>) -> Result<(), SemanticDecline> {
    map_kv(cx)?;
    super::legality_unit_return(cx)
}

pub(super) fn legality_contains_key(cx: &LowerCx<'_>) -> Result<(), SemanticDecline> {
    let (k_desc, _) = map_kv(cx)?;
    lookup_key_lowering(cx, k_desc)?;
    if type_get(cx.table, cx.sig.result)?.kind != TypeKind::Bool {
        return Err(SemanticDecline::WrongReturnType);
    }
    Ok(())
}

pub(super) fn legality_get(cx: &LowerCx<'_>) -> Result<(), SemanticDecline> {
    let (k_desc, v_desc) = map_kv(cx)?;
    lookup_key_lowering(cx, k_desc)?;
    option_layout(
        cx,
        ExpectedOptionPayload::Ref {
            pointee: v_desc.id,
            mutable: false,
        },
    )?;
    Ok(())
}

pub(super) fn legality_get_mut(cx: &LowerCx<'_>) -> Result<(), SemanticDecline> {
    let (k_desc, v_desc) = map_kv(cx)?;
    lookup_key_lowering(cx, k_desc)?;
    option_layout(
        cx,
        ExpectedOptionPayload::Ref {
            pointee: v_desc.id,
            mutable: true,
        },
    )?;
    Ok(())
}

pub(super) fn legality_insert(cx: &LowerCx<'_>) -> Result<(), SemanticDecline> {
    let (k_desc, v_desc) = map_kv(cx)?;
    owned_key_lowering(cx, k_desc)?;
    let val_ty = cx
        .table
        .peeled(slot_type(cx.sig, SignatureSlot::Argument(2))?);
    if val_ty != v_desc.id {
        return Err(SemanticDecline::WrongArgumentType(2));
    }
    option_layout(cx, ExpectedOptionPayload::Value(v_desc.id))?;
    Ok(())
}

pub(super) fn legality_remove(cx: &LowerCx<'_>) -> Result<(), SemanticDecline> {
    let (k_desc, v_desc) = map_kv(cx)?;
    lookup_key_lowering(cx, k_desc)?;
    option_layout(cx, ExpectedOptionPayload::Value(v_desc.id))?;
    Ok(())
}

// -- Emitters --------------------------------------------------------------------------------

pub(super) fn btree_map_new(
    cx: &LowerCx<'_>,
    _carrier: Option<Carrier>,
    _helpers: &mut BTreeSet<&'static str>,
    _refs: &mut BTreeSet<JsName>,
) -> Result<Vec<Stmt>, SemanticDecline> {
    map_kv(cx)?;
    Ok(vec![jsast::ret(jsast::new(jsast::id("Map"), vec![]))])
}

pub(super) fn btree_map_len(
    cx: &LowerCx<'_>,
    _carrier: Option<Carrier>,
    _helpers: &mut BTreeSet<&'static str>,
    _refs: &mut BTreeSet<JsName>,
) -> Result<Vec<Stmt>, SemanticDecline> {
    map_kv(cx)?;
    Ok(vec![jsast::ret(jsast::member(receiver(), "size"))])
}

pub(super) fn btree_map_is_empty(
    cx: &LowerCx<'_>,
    _carrier: Option<Carrier>,
    _helpers: &mut BTreeSet<&'static str>,
    _refs: &mut BTreeSet<JsName>,
) -> Result<Vec<Stmt>, SemanticDecline> {
    map_kv(cx)?;
    Ok(vec![jsast::ret(jsast::binary(
        BinOp::StrictEq,
        jsast::member(receiver(), "size"),
        jsast::num(0),
    ))])
}

pub(super) fn btree_map_clear(
    cx: &LowerCx<'_>,
    _carrier: Option<Carrier>,
    _helpers: &mut BTreeSet<&'static str>,
    _refs: &mut BTreeSet<JsName>,
) -> Result<Vec<Stmt>, SemanticDecline> {
    map_kv(cx)?;
    // On drop, `map_kv` has already proven `V` has no user-defined `Drop`, and the host GC
    // reclaims the unreachable `Map` without needing an O(N) `clear()` walk.
    if matches!(
        cx.semantic,
        BodySemantic::DropGlue(_) | BodySemantic::Standard(StandardOperation::BTreeMapDrop)
    ) {
        return Ok(vec![jsast::ret_void()]);
    }
    Ok(vec![
        jsast::expr_stmt(jsast::method_call(receiver(), "clear", vec![])),
        jsast::ret_void(),
    ])
}

pub(super) fn btree_map_contains_key(
    cx: &LowerCx<'_>,
    _carrier: Option<Carrier>,
    helpers: &mut BTreeSet<&'static str>,
    _refs: &mut BTreeSet<JsName>,
) -> Result<Vec<Stmt>, SemanticDecline> {
    let (k_desc, _) = map_kv(cx)?;
    let key = emit_key_expr(&lookup_key_lowering(cx, k_desc)?, helpers);
    Ok(vec![jsast::ret(jsast::method_call(
        receiver(),
        "has",
        vec![key],
    ))])
}

pub(super) fn btree_map_get(
    cx: &LowerCx<'_>,
    _carrier: Option<Carrier>,
    helpers: &mut BTreeSet<&'static str>,
    _refs: &mut BTreeSet<JsName>,
) -> Result<Vec<Stmt>, SemanticDecline> {
    let (k_desc, v_desc) = map_kv(cx)?;
    let mutable = matches!(
        cx.semantic,
        BodySemantic::Standard(StandardOperation::BTreeMapGetMut)
    );
    let (none_idx, some_idx, some_field) = option_layout(
        cx,
        ExpectedOptionPayload::Ref {
            pointee: v_desc.id,
            mutable,
        },
    )?;
    let key = emit_key_expr(&lookup_key_lowering(cx, k_desc)?, helpers);
    let payload = if v_desc.js.is_indirect {
        jsast::id("$nmv")
    } else {
        ptr::slot(jsast::id("$nmv"), jsast::num(0))
    };
    Ok(vec![
        jsast::const_("$nmv", jsast::method_call(receiver(), "get", vec![key])),
        jsast::ret(jsast::cond(
            jsast::binary(BinOp::StrictEq, jsast::id("$nmv"), jsast::undefined()),
            none_expr(cx, none_idx)?,
            some_expr(cx, some_idx, some_field, payload)?,
        )),
    ])
}

pub(super) fn btree_map_insert(
    cx: &LowerCx<'_>,
    _carrier: Option<Carrier>,
    helpers: &mut BTreeSet<&'static str>,
    _refs: &mut BTreeSet<JsName>,
) -> Result<Vec<Stmt>, SemanticDecline> {
    let (k_desc, v_desc) = map_kv(cx)?;
    let (none_idx, some_idx, some_field) =
        option_layout(cx, ExpectedOptionPayload::Value(v_desc.id))?;
    let key = emit_key_expr(&owned_key_lowering(cx, k_desc)?, helpers);
    let unused_result_cond = jsast::binary(
        BinOp::Gt,
        jsast::member(jsast::id("arguments"), "length"),
        jsast::num(3),
    );
    if v_desc.js.is_indirect {
        Ok(vec![
            jsast::const_("$nmk", key),
            jsast::if_(
                unused_result_cond,
                vec![
                    jsast::expr_stmt(jsast::method_call(
                        receiver(),
                        "set",
                        vec![jsast::id("$nmk"), jsast::id("$native2")],
                    )),
                    jsast::ret_void(),
                ],
            ),
            jsast::const_(
                "$nmp",
                jsast::method_call(receiver(), "get", vec![jsast::id("$nmk")]),
            ),
            jsast::expr_stmt(jsast::method_call(
                receiver(),
                "set",
                vec![jsast::id("$nmk"), jsast::id("$native2")],
            )),
            jsast::ret(jsast::cond(
                jsast::binary(BinOp::StrictEq, jsast::id("$nmp"), jsast::undefined()),
                none_expr(cx, none_idx)?,
                some_expr(cx, some_idx, some_field, jsast::id("$nmp"))?,
            )),
        ])
    } else {
        Ok(vec![
            jsast::const_("$nmk", key),
            jsast::if_(
                unused_result_cond,
                vec![
                    jsast::expr_stmt(jsast::method_call(
                        receiver(),
                        "set",
                        vec![jsast::id("$nmk"), jsast::array(vec![jsast::id("$native2")])],
                    )),
                    jsast::ret_void(),
                ],
            ),
            jsast::const_(
                "$nmp",
                jsast::method_call(receiver(), "get", vec![jsast::id("$nmk")]),
            ),
            jsast::if_(
                jsast::binary(BinOp::StrictEq, jsast::id("$nmp"), jsast::undefined()),
                vec![
                    jsast::expr_stmt(jsast::method_call(
                        receiver(),
                        "set",
                        vec![jsast::id("$nmk"), jsast::array(vec![jsast::id("$native2")])],
                    )),
                    jsast::ret(none_expr(cx, none_idx)?),
                ],
            ),
            jsast::const_("$nmo", jsast::index(jsast::id("$nmp"), jsast::num(0))),
            jsast::assign_stmt(
                jsast::index(jsast::id("$nmp"), jsast::num(0)),
                jsast::id("$native2"),
            ),
            jsast::ret(some_expr(cx, some_idx, some_field, jsast::id("$nmo"))?),
        ])
    }
}

pub(super) fn btree_map_remove(
    cx: &LowerCx<'_>,
    _carrier: Option<Carrier>,
    helpers: &mut BTreeSet<&'static str>,
    _refs: &mut BTreeSet<JsName>,
) -> Result<Vec<Stmt>, SemanticDecline> {
    let (k_desc, v_desc) = map_kv(cx)?;
    let (none_idx, some_idx, some_field) =
        option_layout(cx, ExpectedOptionPayload::Value(v_desc.id))?;
    let key = emit_key_expr(&lookup_key_lowering(cx, k_desc)?, helpers);
    let payload = if v_desc.js.is_indirect {
        jsast::id("$nmp")
    } else {
        jsast::index(jsast::id("$nmp"), jsast::num(0))
    };
    let unused_result_cond = jsast::binary(
        BinOp::Gt,
        jsast::member(jsast::id("arguments"), "length"),
        jsast::num(2),
    );
    Ok(vec![
        jsast::const_("$nmk", key),
        jsast::if_(
            unused_result_cond,
            vec![
                jsast::expr_stmt(jsast::method_call(
                    receiver(),
                    "delete",
                    vec![jsast::id("$nmk")],
                )),
                jsast::ret_void(),
            ],
        ),
        jsast::const_(
            "$nmp",
            jsast::method_call(receiver(), "get", vec![jsast::id("$nmk")]),
        ),
        jsast::if_(
            jsast::binary(BinOp::StrictEq, jsast::id("$nmp"), jsast::undefined()),
            vec![jsast::ret(none_expr(cx, none_idx)?)],
        ),
        jsast::expr_stmt(jsast::method_call(
            receiver(),
            "delete",
            vec![jsast::id("$nmk")],
        )),
        jsast::ret(some_expr(cx, some_idx, some_field, payload)?),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jir::semantic::{AbiSignature, DefinitionId, Signature};
    use crate::jir::types::{
        FieldDescriptor, IntFacts, IntRepr, JsFacts, LayoutFacts, TypeMeta, VariantDescriptor,
    };

    fn mk_desc(id: u128, kind: TypeKind, size: u64, is_indirect: bool) -> TypeDescriptor {
        let tid = TypeId(id);
        let int = match kind {
            TypeKind::Integer { signed, bits } => Some(IntFacts {
                signed,
                bits,
                repr: if bits > 32 {
                    IntRepr::BigInt
                } else {
                    IntRepr::Number
                },
            }),
            _ => None,
        };
        TypeDescriptor {
            id: tid,
            name: None,
            kind,
            layout: LayoutFacts {
                size: Some(size),
                align: Some(size.max(1)),
                sized: true,
                zst: size == 0,
                ..LayoutFacts::default()
            },
            js: JsFacts {
                int,
                is_indirect,
                needs_clone: is_indirect,
                peeled: tid,
                transparent: None,
                crosses_transparent_union: false,
                enum_repr: None,
                is_primitive_enum: false,
                unsized_tail: None,
                byte_element: false,
                pointer_form: None,
                fields: Vec::new(),
            },
            meta: TypeMeta::default(),
        }
    }

    fn build_map_fixture(indirect_val: bool) -> (Interns, TypeId, TypeId, TypeId, TypeId, TypeId) {
        let mut interns = Interns::new();
        let none_name = interns.intern_str("None");
        let some_name = interns.intern_str("Some");
        let f0 = interns.intern_str("_0");
        let fx = interns.intern_str("x");

        let unit = TypeId(1);
        let u32_ty = TypeId(2);
        let val_ty = TypeId(3);
        let map_ty = TypeId(4);
        let mut_map_ref = TypeId(5);
        let opt_val = TypeId(6);
        let _key_ref = TypeId(7);

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                bits: 32,
            },
            4,
            false,
        ));
        if indirect_val {
            interns.types.insert(mk_desc(
                3,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 11,
                    },
                    form: NominalForm::Struct,
                    args: Vec::new(),
                    variants: vec![VariantDescriptor {
                        name: fx,
                        fields: vec![FieldDescriptor {
                            key: FieldKey::Name(fx),
                            ty: u32_ty,
                            offset: 0,
                        }],
                        logical_discr: 0,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    }],
                    niche: None,
                },
                4,
                true,
            ));
        } else {
            interns.types.insert(mk_desc(
                3,
                TypeKind::Integer {
                    signed: false,
                    bits: 32,
                },
                4,
                false,
            ));
        }
        let mut map_desc = mk_desc(
            4,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 99,
                },
                form: NominalForm::Struct,
                args: vec![u32_ty, val_ty],
                variants: Vec::new(),
                niche: None,
            },
            24,
            true,
        );
        map_desc.meta.candidate = RepresentationCandidate::BTreeMap;
        map_desc.meta.allocator = AllocatorIdentity::Global;
        interns.types.insert(map_desc);

        let mut mut_ref = mk_desc(
            5,
            TypeKind::Reference {
                pointee: map_ty,
                mutable: true,
            },
            4,
            false,
        );
        mut_ref.js.pointer_form = Some(crate::jir::types::PointerForm::Slot);
        interns.types.insert(mut_ref);

        let mut opt_desc = mk_desc(
            6,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 77,
                },
                form: NominalForm::Enum,
                args: vec![val_ty],
                variants: vec![
                    VariantDescriptor {
                        name: none_name,
                        fields: Vec::new(),
                        logical_discr: 0,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    },
                    VariantDescriptor {
                        name: some_name,
                        fields: vec![FieldDescriptor {
                            key: FieldKey::Name(f0),
                            ty: val_ty,
                            offset: 0,
                        }],
                        logical_discr: 1,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    },
                ],
                niche: None,
            },
            8,
            true,
        );
        opt_desc.js.enum_repr = Some(EnumRepr::Tag { fieldless: false });
        interns.types.insert(opt_desc);

        let mut kref = mk_desc(
            7,
            TypeKind::Reference {
                pointee: u32_ty,
                mutable: false,
            },
            4,
            false,
        );
        kref.js.pointer_form = Some(crate::jir::types::PointerForm::Slot);
        interns.types.insert(kref);

        (interns, unit, u32_ty, val_ty, mut_map_ref, opt_val)
    }

    fn render_stmts(stmts: Vec<Stmt>) -> String {
        jsast::stmt_to_string(&jsast::function("f", vec![], stmts))
    }

    #[test]
    fn btree_map_clear_elides_map_clear_on_drop_only() {
        let (interns, unit, _, _, mut_map_ref, _) = build_map_fixture(false);
        let sig = Signature {
            arguments: vec![mut_map_ref],
            result: unit,
            abi: AbiSignature::default(),
        };
        for (semantic, expect_clear) in [
            (
                BodySemantic::Standard(StandardOperation::BTreeMapClear),
                true,
            ),
            (
                BodySemantic::Standard(StandardOperation::BTreeMapDrop),
                false,
            ),
            (BodySemantic::DropGlue(TypeId(4)), false),
        ] {
            let cx = LowerCx {
                semantic,
                sig: &sig,
                table: &interns.types,
                interns: &interns,
                element_glue: None,
                native_string_enabled: false,
                native_vec_enabled: false,
                fat_str: false,
            };
            let mut helpers = BTreeSet::new();
            let mut refs = BTreeSet::new();
            let js = render_stmts(
                btree_map_clear(&cx, Some(Carrier::NativeMap), &mut helpers, &mut refs)
                    .expect("lower btree_map_clear"),
            );
            assert_eq!(
                js.contains(".clear()"),
                expect_clear,
                "unexpected clear emission for {semantic:?}:\n{js}"
            );
        }
    }

    #[test]
    fn btree_map_insert_and_remove_emit_unused_result_fast_paths() {
        for indirect_val in [false, true] {
            let (interns, _, u32_ty, val_ty, mut_map_ref, opt_val) =
                build_map_fixture(indirect_val);
            let insert_sig = Signature {
                arguments: vec![mut_map_ref, u32_ty, val_ty],
                result: opt_val,
                abi: AbiSignature::default(),
            };
            let insert_cx = LowerCx {
                semantic: BodySemantic::Standard(StandardOperation::BTreeMapInsert),
                sig: &insert_sig,
                table: &interns.types,
                interns: &interns,
                element_glue: None,
                native_string_enabled: false,
                native_vec_enabled: false,
                fat_str: false,
            };
            let mut helpers = BTreeSet::new();
            let mut refs = BTreeSet::new();
            let insert_js = render_stmts(
                btree_map_insert(
                    &insert_cx,
                    Some(Carrier::NativeMap),
                    &mut helpers,
                    &mut refs,
                )
                .expect("lower btree_map_insert"),
            );
            assert!(
                insert_js.contains("arguments.length > 3"),
                "expected unused-result insert guard (indirect={indirect_val}):\n{insert_js}"
            );
            let guard_pos = insert_js.find("arguments.length > 3").unwrap();
            let get_pos = insert_js.find(".get($nmk)").unwrap();
            assert!(
                guard_pos < get_pos,
                "unused-result guard must precede map.get($nmk):\n{insert_js}"
            );

            let remove_sig = Signature {
                arguments: vec![mut_map_ref, TypeId(7)],
                result: opt_val,
                abi: AbiSignature::default(),
            };
            let remove_cx = LowerCx {
                semantic: BodySemantic::Standard(StandardOperation::BTreeMapRemove),
                sig: &remove_sig,
                table: &interns.types,
                interns: &interns,
                element_glue: None,
                native_string_enabled: false,
                native_vec_enabled: false,
                fat_str: false,
            };
            let remove_js = render_stmts(
                btree_map_remove(
                    &remove_cx,
                    Some(Carrier::NativeMap),
                    &mut helpers,
                    &mut refs,
                )
                .expect("lower btree_map_remove"),
            );
            assert!(
                remove_js.contains("arguments.length > 2"),
                "expected unused-result remove guard:\n{remove_js}"
            );
            let del_pos = remove_js
                .find(".delete($nmk)")
                .or_else(|| remove_js.find("[\"delete\"]($nmk)"))
                .unwrap_or_else(|| panic!("expected delete call in:\n{remove_js}"));
            let rget_pos = remove_js
                .find(".get($nmk)")
                .unwrap_or_else(|| panic!("expected get call in:\n{remove_js}"));
            assert!(
                del_pos < rget_pos,
                "unused-result delete fast path must precede map.get($nmk):\n{remove_js}"
            );
        }
    }
}
