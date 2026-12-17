//! Collection-family classification, key-kind validation, and string-layout inspection.

use crate::jir::interns::Interns;
use crate::jir::semantic::BodySemantic;
use crate::jir::types::{
    AdtKind, AllocatorIdentity, BoundaryKind, EnumRepr, FieldKey, NominalAbi, PinnedBoundary,
    RepresentationCandidate, TypeDescriptor, TypeId, TypeKind, TypeTable,
};
use crate::jsast::{self, Expr};
use crate::lower::semantic_ops::{slot_type, type_get, LowerCx, SemanticDecline, SignatureSlot};

use super::{MapOp, NativeCollectionKind};

/// Classifies `ty` (after transparent peeling) as one of the native JS `Map`/`Set` families.
pub(crate) fn collection_kind_of(
    table: &TypeTable,
    ty: TypeId,
) -> Option<(NativeCollectionKind, TypeId)> {
    // Check unpeeled first because `mires_js::HashMap` is `#[repr(transparent)]` over `RawMap`.
    if let Some(raw_desc) = table.get(ty) {
        if raw_desc.boundary_kind() == BoundaryKind::HostHashMap {
            return Some((NativeCollectionKind::HostHashMap, ty));
        }
    }
    let peeled = table.peeled(ty);
    let desc = table.get(peeled)?;
    if desc.candidate() == RepresentationCandidate::BTreeMap {
        Some((NativeCollectionKind::BTreeMap, peeled))
    } else if desc.boundary_kind() == BoundaryKind::StdHashMap {
        Some((NativeCollectionKind::StdHashMap, peeled))
    } else if desc.boundary_kind() == BoundaryKind::StdHashSet {
        Some((NativeCollectionKind::StdHashSet, peeled))
    } else if desc.boundary_kind() == BoundaryKind::HostHashMap {
        Some((NativeCollectionKind::HostHashMap, peeled))
    } else {
        None
    }
}

/// Peels one reference/raw-pointer layer and classifies the pointee collection family.
pub(crate) fn deref_collection_kind(
    table: &TypeTable,
    ty: TypeId,
) -> Option<(NativeCollectionKind, TypeId)> {
    if let Some(found) = collection_kind_of(table, ty) {
        return Some(found);
    }
    let peeled = table.peeled(ty);
    let desc = table.get(peeled)?;
    match desc.kind {
        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
            collection_kind_of(table, pointee)
        }
        _ => None,
    }
}

/// True when `hasher_ty` is the standard `RandomState` defined in the same crate (`std` or
/// `mires_std`) as the `HashMap` / `HashSet` itself.
pub(crate) fn is_default_random_state(
    table: &TypeTable,
    interns: &Interns,
    map_crate_id: u64,
    hasher_ty: TypeId,
) -> bool {
    let peeled = table.peeled(hasher_ty);
    let Some(desc) = table.get(peeled) else {
        return false;
    };
    if !desc.layout.is_sized() || desc.layout.needs_drop() {
        return false;
    }
    let TypeKind::Adt {
        def,
        args,
        kind: AdtKind::Struct { name, .. },
        ..
    } = &desc.kind
    else {
        return false;
    };
    if def.crate_id != map_crate_id || !args.is_empty() {
        return false;
    }
    interns.str(*name) == Some("RandomState")
}

/// True when a direct value of Rust type `raw_ty` is provably never represented as JS `undefined`
/// at runtime, so `map.get(k) === undefined` unambiguously distinguishes absence from `Some(v)`.
pub(crate) fn value_is_provably_non_undefined(
    table: &TypeTable,
    raw_ty: TypeId,
    _fat_str: bool,
) -> bool {
    let Some(raw_desc) = table.get(raw_ty) else {
        return false;
    };
    if !raw_desc.layout.is_sized()
        || raw_desc.layout.is_zst()
        || raw_desc.js.crosses_transparent_union
    {
        return false;
    }
    if matches!(
        raw_desc.kind,
        TypeKind::Adt {
            kind: AdtKind::Union { .. },
            ..
        }
    ) {
        return false;
    }
    let peeled = table.peeled(raw_ty);
    let Some(desc) = table.get(peeled) else {
        return false;
    };
    if !desc.layout.is_sized() || desc.layout.is_zst() || desc.js.transparent.is_some() {
        return false;
    }
    match desc.kind {
        TypeKind::Bool | TypeKind::Char | TypeKind::Integer { .. } | TypeKind::Float(_) => true,
        TypeKind::Reference {
            pointee,
            mutable: false,
        } => table
            .get(table.peeled(pointee))
            .is_some_and(|p| p.kind == TypeKind::Str),
        TypeKind::Adt {
            kind: AdtKind::Enum { .. },
            ..
        } => matches!(
            table.enum_repr(peeled),
            Some(
                EnumRepr::Number { .. }
                    | EnumRepr::Tag { fieldless: true }
                    | EnumRepr::IntTag { fieldless: true }
            )
        ),
        _ => false,
    }
}

/// Returns the raw (unpeeled) value `TypeId` of a map collection, or `None` for a set or invalid
/// descriptor.
pub(crate) fn collection_value_ty(
    table: &TypeTable,
    kind: NativeCollectionKind,
    map_ty: TypeId,
) -> Option<TypeId> {
    if kind == NativeCollectionKind::StdHashSet {
        return None;
    }
    let desc = table.get(map_ty)?;
    let TypeKind::Adt { args, .. } = &desc.kind else {
        return None;
    };
    args.get(1).copied()
}

/// Returns `Ok(Some(v_ty))` when dropping/clearing this collection requires executing `DropGlue`
/// on each stored value, `Ok(None)` when element drops are trivially nonthrowing, or `Err` when
/// the value type cannot be dropped soundly in JS `Map` insertion order (e.g. `BTreeMap` with
/// custom `Drop`).
pub(crate) fn required_value_drop_ty(
    table: &TypeTable,
    interns: &Interns,
    kind: NativeCollectionKind,
    map_ty: TypeId,
) -> Result<Option<TypeId>, SemanticDecline> {
    let Some(raw_v_ty) = collection_value_ty(table, kind, map_ty) else {
        return Ok(None);
    };
    if crate::lower::semantic_ops::drop::element_drop_is_trivially_nonthrowing(
        table, interns, raw_v_ty,
    ) {
        return Ok(None);
    }
    match kind {
        // `BTreeMap` drops entries in sorted key order; custom `Drop` impls can observe that order.
        NativeCollectionKind::BTreeMap => Err(SemanticDecline::ElementHasOwnDrop),
        // `StdHashMap<K, V, RandomState>` has unspecified drop order; `HostHashMap` preserves
        // exact entry order matching Rust.
        NativeCollectionKind::StdHashMap | NativeCollectionKind::HostHashMap => Ok(Some(raw_v_ty)),
        NativeCollectionKind::StdHashSet => Ok(None),
    }
}

/// Recorded member paths from a baseline `String` value to its `{ buf, off }` pointer and length.
pub(super) struct BaselineStringLayout {
    pub(super) ptr: Vec<String>,
    pub(super) len: Vec<String>,
}

impl BaselineStringLayout {
    pub(super) fn of(table: &TypeTable, interns: &Interns, ty: TypeId) -> Option<Self> {
        let desc = table.get(ty)?;
        if desc.candidate() != RepresentationCandidate::String
            || desc.allocator() != AllocatorIdentity::Global
        {
            return None;
        }
        let vec_field = single_real_field(table, interns, ty)?;
        let vector = table.get(vec_field.1)?;
        let element_is_byte = match &vector.kind {
            TypeKind::Adt { args, .. } => args.first().is_some_and(|e| table.byte_element(*e)),
            _ => false,
        };
        if vector.candidate() != RepresentationCandidate::Vec || !element_is_byte {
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

    pub(super) fn of_vec(
        table: &TypeTable,
        interns: &Interns,
        ty: TypeId,
        elem_ok: impl Fn(&TypeTable, TypeId) -> bool,
    ) -> Option<Self> {
        let vector = table.get(ty)?;
        let element_ok = match &vector.kind {
            TypeKind::Adt { args, .. } => args.first().is_some_and(|e| elem_ok(table, *e)),
            _ => false,
        };
        if vector.candidate() != RepresentationCandidate::Vec
            || vector.allocator() != AllocatorIdentity::Global
            || !element_ok
        {
            return None;
        }
        let mut len = None;
        let mut ptr = None;
        walk_string_leaves(table, interns, ty, &[], &mut |path, is_ptr| {
            if is_ptr {
                ptr = Some(path.to_vec());
            } else if path.len() == 1 {
                len = Some(path.to_vec());
            }
        })?;
        Some(Self {
            ptr: ptr?,
            len: len?,
        })
    }

    pub(super) fn member(&self, base: Expr, path: &[String]) -> Expr {
        path.iter()
            .fold(base, |expr, key| jsast::member(expr, key.clone()))
    }
}

pub(super) fn struct_fields(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
) -> Option<Vec<(String, TypeId)>> {
    let fields = table.struct_fields(ty)?;
    fields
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

pub(super) fn single_real_field(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
) -> Option<(String, TypeId)> {
    let mut real = struct_fields(table, interns, ty)?
        .into_iter()
        .filter(|(_, field_ty)| !table.is_zst(*field_ty));
    let first = real.next()?;
    real.next().is_none().then_some(first)
}

pub(super) fn walk_string_leaves(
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

#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) enum KeyKind {
    /// Primitive key (`bool`, `char`, integer <= 64 bits).
    Primitive,
    /// `&str` key (plain JS string in UTF-16 mode, `{ $b, $o, $l }` fat slice in `js-str=bytes`).
    StrRef,
    /// Canonical global `String` key (`{ s, cap }` when `native_string_enabled`, else baseline).
    OwnedString,
    /// `&[u16]` slice key bijected losslessly to a JS UTF-16 string via `__rt.u16_key`.
    U16SliceRef,
    /// Canonical global `Vec<u16>` key bijected losslessly to a JS UTF-16 string via `__rt.u16_key`.
    OwnedU16Vec,
    /// `&[u8]` slice key bijected losslessly to a Latin-1 byte string via `__rt.bstr_of`.
    U8SliceRef,
    /// Canonical global `Vec<u8>` key bijected losslessly to a Latin-1 byte string via `__rt.bstr_of`.
    OwnedU8Vec,
}

#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) enum IterFamily {
    Iter,
    Keys,
    Values,
    IntoIter,
}

#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) enum IterReceiver {
    None,
    Shared,
    Mutable,
    MutableOrValue,
}

#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) enum CloneValKind {
    /// Primitive (`bool`, `char`, `Int`, `Uint`, `Float`) or `!fat_str` `&str`: direct JS value.
    DirectCopy,
    /// Universal native `{ s, cap }` `String` (`native_string_enabled && bstr && !fat_str`).
    NativeString,
}

pub(super) enum KeyLowering {
    /// Argument is already the JS Map/Set key (`$native1`).
    Direct,
    /// Argument is a `{ $b, $o }` slot reference to a primitive or `&str` (`$native1.$b[$native1.$o]`).
    SlotDeref,
    /// Argument is a fat-slice `&str` (`{ $b, $o, $l }`) decoded via `__rt.bytes_str`.
    FatStrRef,
    /// Argument is a `{ $b, $o }` slot holding a fat-slice `&str` (`&&str` under `fat_str`).
    FatStrSlotDeref,
    /// Argument is a universal native `{ s, cap }` `String` or `&String` (`$native1.s`).
    NativeString,
    /// Argument is a `String` wrapping a universal flat `NativeVec<u8>` (`$native1.<vec>.buf/len`).
    NativeVecString(String),
    /// Argument is a baseline `Vec<u8>` `String` or `&String`.
    BaselineString(BaselineStringLayout),
    /// Argument is `&[u16]` (`{ $b, $o, $l }`) encoded via `__rt.u16_key`.
    U16SliceRef,
    /// Argument is `&&[u16]` slot holding `{ $b, $o, $l }` encoded via `__rt.u16_key`.
    U16SliceSlotDeref,
    /// Argument is native `Vec<u16>` / `&Vec<u16>` (`{ buf, len }`) encoded via `__rt.u16_key`.
    NativeVecU16,
    /// Argument is baseline `Vec<u16>` / `&Vec<u16>` encoded via `__rt.u16_key`.
    BaselineVecU16(BaselineStringLayout),
    /// Argument is `&[u8]` (`{ $b, $o, $l }`) encoded via `__rt.bstr_of`.
    U8SliceRef,
    /// Argument is `&&[u8]` slot holding `{ $b, $o, $l }` encoded via `__rt.bstr_of`.
    U8SliceSlotDeref,
    /// Argument is native `Vec<u8>` / `&Vec<u8>` (`{ buf, len }`) encoded via `__rt.bstr_of`.
    NativeVecU8,
    /// Argument is baseline `Vec<u8>` / `&Vec<u8>` encoded via `__rt.bstr_of`.
    BaselineVecU8(BaselineStringLayout),
}

pub(super) fn native_vec_string_field(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
) -> Option<String> {
    let desc = table.get(ty)?;
    if desc.candidate() != RepresentationCandidate::String
        || desc.allocator() != AllocatorIdentity::Global
    {
        return None;
    }
    let (vec_key, vec_ty) = single_real_field(table, interns, ty)?;
    let vector = table.get(vec_ty)?;
    let element_is_byte = match &vector.kind {
        TypeKind::Adt { args, .. } => args.first().is_some_and(|e| table.byte_element(*e)),
        _ => false,
    };
    if vector.candidate() == RepresentationCandidate::Vec
        && vector.allocator() == AllocatorIdentity::Global
        && element_is_byte
    {
        Some(vec_key)
    } else {
        None
    }
}

pub(super) fn is_u16_ty(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Integer {
            signed: false,
            width: crate::jir::types::IntWidth::W16,
        })
    )
}

pub(super) fn is_u8_ty(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Integer {
            signed: false,
            width: crate::jir::types::IntWidth::W8,
        })
    )
}

pub(super) fn classify_key(table: &TypeTable, desc: &TypeDescriptor) -> Option<KeyKind> {
    if !desc.layout.is_sized() || desc.layout.is_zst() {
        return None;
    }
    match desc.kind {
        TypeKind::Bool | TypeKind::Char => Some(KeyKind::Primitive),
        TypeKind::Integer { width, .. } if width.bits() <= 64 => Some(KeyKind::Primitive),
        TypeKind::Reference {
            pointee,
            mutable: false,
        } if table
            .get(table.peeled(pointee))
            .is_some_and(|p| p.kind == TypeKind::Str) =>
        {
            Some(KeyKind::StrRef)
        }
        _ if desc.candidate() == RepresentationCandidate::String
            && desc.allocator() == AllocatorIdentity::Global
            && !desc.layout.has_own_drop() =>
        {
            Some(KeyKind::OwnedString)
        }
        _ => None,
    }
}

pub(super) fn classify_key_for(
    table: &TypeTable,
    kind: NativeCollectionKind,
    desc: &TypeDescriptor,
) -> Option<KeyKind> {
    if let Some(base) = classify_key(table, desc) {
        return Some(base);
    }
    if !matches!(
        kind,
        NativeCollectionKind::StdHashMap | NativeCollectionKind::StdHashSet
    ) {
        return None;
    }
    if !desc.layout.is_sized() || desc.layout.is_zst() {
        return None;
    }
    match &desc.kind {
        TypeKind::Reference {
            pointee,
            mutable: false,
        } => match table.get(table.peeled(*pointee)).map(|p| &p.kind) {
            Some(TypeKind::Slice(elem)) if is_u16_ty(table, *elem) => Some(KeyKind::U16SliceRef),
            Some(TypeKind::Slice(elem)) if is_u8_ty(table, *elem) => Some(KeyKind::U8SliceRef),
            _ => None,
        },
        TypeKind::Adt { args, .. }
            if desc.candidate() == RepresentationCandidate::Vec
                && desc.allocator() == AllocatorIdentity::Global =>
        {
            let elem = *args.first()?;
            if is_u16_ty(table, elem) {
                Some(KeyKind::OwnedU16Vec)
            } else if is_u8_ty(table, elem) {
                Some(KeyKind::OwnedU8Vec)
            } else {
                None
            }
        }
        _ => None,
    }
}

pub(super) struct ValidatedCollection<'a> {
    pub(super) k_desc: &'a TypeDescriptor,
    pub(super) k_kind: KeyKind,
    /// Raw (unpeeled) value `TypeId` and peeled value descriptor (`None` for `StdHashSet`).
    pub(super) val: Option<(TypeId, &'a TypeDescriptor)>,
    /// True when dropping `V` has no custom destructor anywhere inside it (always true for sets).
    pub(super) trivially_nonthrowing_drop: bool,
}

pub(super) fn validate_collection_desc<'a>(
    cx: &LowerCx<'a>,
    kind: NativeCollectionKind,
    map_ty: TypeId,
) -> Result<ValidatedCollection<'a>, SemanticDecline> {
    let map_desc = type_get(cx.table, map_ty)?;
    if map_desc.abi() != NominalAbi::Rust
        || map_desc.boundary() != PinnedBoundary::None
        || !map_desc.layout.is_sized()
        || map_desc.layout.is_zst()
    {
        return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
    }
    let TypeKind::Adt { def, args, .. } = &map_desc.kind else {
        return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
    };
    match kind {
        NativeCollectionKind::BTreeMap => {
            if map_desc.candidate() != RepresentationCandidate::BTreeMap
                || map_desc.allocator() != AllocatorIdentity::Global
            {
                return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
            }
        }
        NativeCollectionKind::StdHashMap => {
            if map_desc.boundary_kind() != BoundaryKind::StdHashMap
                || args.len() != 3
                || !is_default_random_state(cx.table, cx.interns, def.crate_id, args[2])
            {
                return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
            }
        }
        NativeCollectionKind::StdHashSet => {
            if map_desc.boundary_kind() != BoundaryKind::StdHashSet
                || args.len() != 2
                || !is_default_random_state(cx.table, cx.interns, def.crate_id, args[1])
            {
                return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
            }
        }
        NativeCollectionKind::HostHashMap => {
            if map_desc.boundary_kind() != BoundaryKind::HostHashMap || args.len() != 2 {
                return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
            }
        }
    }
    let Some(&k_ty) = args.first() else {
        return Err(SemanticDecline::UnknownElementLayout);
    };
    let k_desc = type_get(cx.table, cx.table.peeled(k_ty))?;
    let Some(k_kind) = classify_key_for(cx.table, kind, k_desc) else {
        return Err(SemanticDecline::WrongArgumentType(1));
    };
    if kind == NativeCollectionKind::StdHashSet {
        return Ok(ValidatedCollection {
            k_desc,
            k_kind,
            val: None,
            trivially_nonthrowing_drop: true,
        });
    }
    let Some(&raw_v_ty) = args.get(1) else {
        return Err(SemanticDecline::UnknownElementLayout);
    };
    let v_desc = type_get(cx.table, cx.table.peeled(raw_v_ty))?;
    if !v_desc.layout.is_sized() || v_desc.layout.is_zst() {
        return Err(SemanticDecline::ZeroSizedElement);
    }
    if v_desc.layout.size().is_none() || v_desc.layout.align().is_none() {
        return Err(SemanticDecline::UnknownElementLayout);
    }
    let drop_ty = required_value_drop_ty(cx.table, cx.interns, kind, map_ty)?;
    Ok(ValidatedCollection {
        k_desc,
        k_kind,
        val: Some((raw_v_ty, v_desc)),
        trivially_nonthrowing_drop: drop_ty.is_none() && cx.element_glue.is_none(),
    })
}

pub(super) fn collection_ty_from_sig(
    cx: &LowerCx<'_>,
    op: MapOp,
) -> Result<(TypeId, Option<bool>), SemanticDecline> {
    let raw = match op {
        MapOp::New | MapOp::WithCapacity | MapOp::WithHasher | MapOp::WithCapacityAndHasher => {
            cx.sig.result
        }
        MapOp::Drop => {
            if let BodySemantic::DropGlue { ty: dropped, .. } = cx.semantic {
                dropped
            } else {
                slot_type(cx.sig, SignatureSlot::Argument(0))?
            }
        }
        MapOp::Clone
        | MapOp::Len
        | MapOp::IsEmpty
        | MapOp::Clear
        | MapOp::ContainsKey
        | MapOp::Get
        | MapOp::GetMut
        | MapOp::Insert
        | MapOp::Remove
        | MapOp::Reserve
        | MapOp::ShrinkToFit
        | MapOp::ShrinkTo => slot_type(cx.sig, SignatureSlot::Argument(0))?,
    };
    let raw_desc = type_get(cx.table, raw)?;
    match raw_desc.kind {
        TypeKind::Reference { pointee, mutable } => Ok((pointee, Some(mutable))),
        _ => Ok((raw, None)),
    }
}

pub(super) fn validate_kv<'a>(
    cx: &LowerCx<'a>,
    args: &[TypeId],
) -> Result<(&'a TypeDescriptor, KeyKind, TypeId, &'a TypeDescriptor), SemanticDecline> {
    let (Some(&k_ty), Some(&raw_v_ty)) = (args.first(), args.get(1)) else {
        return Err(SemanticDecline::UnknownElementLayout);
    };
    let k_desc = type_get(cx.table, cx.table.peeled(k_ty))?;
    let Some(k_kind) = classify_key(cx.table, k_desc) else {
        return Err(SemanticDecline::WrongArgumentType(1));
    };
    let v_desc = type_get(cx.table, cx.table.peeled(raw_v_ty))?;
    if !v_desc.layout.is_sized() || v_desc.layout.is_zst() {
        return Err(SemanticDecline::ZeroSizedElement);
    }
    if v_desc.layout.size().is_none() || v_desc.layout.align().is_none() {
        return Err(SemanticDecline::UnknownElementLayout);
    }
    if !crate::lower::semantic_ops::drop::element_drop_is_trivially_nonthrowing(
        cx.table, cx.interns, raw_v_ty,
    ) {
        return Err(SemanticDecline::ElementHasOwnDrop);
    }
    Ok((k_desc, k_kind, raw_v_ty, v_desc))
}
