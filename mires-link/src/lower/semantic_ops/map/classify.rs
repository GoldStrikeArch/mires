//! Collection-family classification, key-kind validation, and string-layout inspection.

use std::collections::BTreeSet;

use crate::jir::interns::Interns;
use crate::jir::semantic::BodySemantic;
use crate::jir::types::{
    AdtKind, AllocatorIdentity, BoundaryKind, EnumRepr, FieldKey, IntWidth, NominalAbi,
    PinnedBoundary, RepresentationCandidate, SpecializedEnumRepr, TypeDescriptor, TypeId, TypeKind,
    TypeTable, WireEnumRepr,
};
use crate::jsast::{self, Expr};
use crate::lower::semantic_ops::{slot_type, type_get, LowerCx, SemanticDecline, SignatureSlot};

use super::{
    EntryKeyEncoding, EntryValLayout, MapEntryMeta, MapLowerConfig, MapOp, MapStorage,
    NativeCollectionKind, Tier1KeyKind, Tier1Layout, Tier1ValKind, TypedArrayKind,
};

/// Classifies `ty` (after transparent peeling) as one of the native JS `Map`/`Set` families.
pub(crate) fn collection_kind_of(
    table: &TypeTable,
    ty: TypeId,
) -> Option<(NativeCollectionKind, TypeId)> {
    // Peeling the transparent host map first would lose its collection identity.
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

/// True when `hasher_ty` is the standard side-effect-free `RandomState`.
///
/// Arbitrary user-defined `BuildHasher`s (even zero-sized ones) may observe hash calls via side
/// effects or panics, so native lowering fails closed to baseline for custom hashers.
pub(crate) fn is_supported_hasher_ty(
    table: &TypeTable,
    interns: &Interns,
    map_crate_id: u64,
    hasher_ty: TypeId,
) -> bool {
    is_default_random_state(table, interns, map_crate_id, hasher_ty)
}

/// True when a value of Rust type `raw_ty` is provably never represented as JS `undefined`
/// at runtime, so `map.get(k) === undefined` unambiguously distinguishes absence from `Some(v)`.
pub(crate) fn value_is_provably_non_undefined(
    table: &TypeTable,
    raw_ty: TypeId,
    str_repr: crate::lower::StrWireRepr,
) -> bool {
    let _ = str_repr;
    value_is_provably_non_undefined_rec(table, raw_ty, 8, false)
}

fn value_is_provably_non_undefined_rec(
    table: &TypeTable,
    raw_ty: TypeId,
    depth: u8,
    allow_indirect: bool,
) -> bool {
    if depth == 0 {
        return false;
    }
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
    if allow_indirect && desc.js.is_indirect {
        return true;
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
        } => match table.enum_repr(peeled) {
            Some(
                EnumRepr::Wire(WireEnumRepr::Number { .. } | WireEnumRepr::Tag { fieldless: true })
                | EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: true }),
            ) => true,
            Some(
                repr @ EnumRepr::Specialized(
                    SpecializedEnumRepr::NullNiche { .. }
                    | SpecializedEnumRepr::SentinelNiche { .. },
                ),
            ) => {
                let Some((_, some_variant, some_field)) = repr.niche_variants() else {
                    return false;
                };
                table
                    .variant(peeled, some_variant)
                    .and_then(|v| v.fields.get(some_field))
                    .is_some_and(|f| {
                        value_is_provably_non_undefined_rec(table, f.ty, depth - 1, true)
                    })
            }
            Some(repr @ EnumRepr::Specialized(SpecializedEnumRepr::ErrBox { .. })) => {
                let Some((ok_variant, ok_field, _, _)) = repr.err_box_variants() else {
                    return false;
                };
                table
                    .variant(peeled, ok_variant)
                    .and_then(|v| v.fields.get(ok_field))
                    .is_some_and(|f| {
                        value_is_provably_non_undefined_rec(table, f.ty, depth - 1, true)
                    })
            }
            _ => false,
        },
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
    required_value_drop_ty_with_rcfree(table, interns, kind, map_ty, &BTreeSet::new())
}

pub(crate) fn required_value_drop_ty_with_rcfree(
    table: &TypeTable,
    interns: &Interns,
    kind: NativeCollectionKind,
    map_ty: TypeId,
    committed_rcfree: &BTreeSet<TypeId>,
) -> Result<Option<TypeId>, SemanticDecline> {
    let Some(raw_v_ty) = collection_value_ty(table, kind, map_ty) else {
        return Ok(None);
    };
    if crate::lower::semantic_ops::drop::element_drop_is_trivially_nonthrowing_with_rcfree(
        table,
        interns,
        raw_v_ty,
        committed_rcfree,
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
pub(crate) struct BaselineStringLayout {
    pub(crate) ptr: Vec<String>,
    pub(crate) len: Vec<String>,
}

impl BaselineStringLayout {
    pub(crate) fn of(table: &TypeTable, interns: &Interns, ty: TypeId) -> Option<Self> {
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

    pub(crate) fn of_vec(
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

    pub(crate) fn member(&self, base: Expr, path: &[String]) -> Expr {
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

/// Signedness/boolean representation of one element inside a [`PackedTupleSpec`].
///
/// Replaces paired `(signed, is_bool)` flags so the impossible `(signed: true, is_bool: true)`
/// state is unrepresentable.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PackedElemKind {
    Bool,
    Unsigned,
    Signed,
}

/// Width and signedness metadata for one element of a [`PackedTupleSpec`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct PackedElemSpec {
    pub(crate) bits: u8,
    pub(crate) kind: PackedElemKind,
}

impl PackedElemSpec {
    #[inline]
    pub(crate) const fn is_bool(self) -> bool {
        matches!(self.kind, PackedElemKind::Bool)
    }

    #[inline]
    pub(crate) const fn is_signed(self) -> bool {
        matches!(self.kind, PackedElemKind::Signed)
    }
}

/// Bit-packing metadata for a 2-tuple of scalar integer/`char`/`bool` primitives whose total
/// bit width is at most 52 bits (bijective into an exact IEEE-754 non-negative integer).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct PackedTupleSpec {
    pub(crate) a: PackedElemSpec,
    pub(crate) b: PackedElemSpec,
}

impl PackedTupleSpec {
    #[inline]
    pub(super) const fn total_bits(self) -> u8 {
        self.a.bits + self.b.bits
    }

    #[inline]
    pub(super) const fn fits_u32(self) -> bool {
        self.total_bits() <= 32
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum KeyKind {
    /// Primitive key (`bool`, `char`, integer <= 64 bits).
    Primitive,
    /// Packed 2-tuple of integers/`char`/`bool` with total width <= 52 bits (e.g. `(usize, u16)`).
    PackedIntTuple(PackedTupleSpec),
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
    /// Zero-sized value (`()`, `SetValZST`): stored as sentinel `0`.
    Zst,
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
    /// Argument is a 2-tuple `(A, B)` or `&(A, B)` (indirect JS array `[a, b]`) packed into an exact integer.
    PackedTuple(PackedTupleSpec),
    /// Argument is a fat-slice `&str` (`{ $b, $o, $l }`) converted to a JS byte string via `__rt.bstr_of`.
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
    /// Argument is native `Vec<u16>` / `&Vec<u16>` (`{ buf: string, len }`) under `Utf16StrPlan`.
    NativeUtf16StrVec,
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

pub(crate) fn native_vec_string_field(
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

pub(crate) fn is_u16_ty(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(ty).map(|d| &d.kind),
        Some(TypeKind::Integer {
            signed: false,
            width: crate::jir::types::IntWidth::W16,
        })
    )
}

pub(crate) fn is_u8_ty(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(ty).map(|d| &d.kind),
        Some(TypeKind::Integer {
            signed: false,
            width: crate::jir::types::IntWidth::W8,
        })
    )
}

pub(super) fn classify_key(table: &TypeTable, desc: &TypeDescriptor) -> Option<KeyKind> {
    if !desc.layout.is_sized() || desc.layout.is_zst() || desc.layout.has_own_drop() {
        return None;
    }
    match desc.kind {
        TypeKind::Bool | TypeKind::Char => Some(KeyKind::Primitive),
        TypeKind::Integer { width, .. } if width.bits() <= 64 => Some(KeyKind::Primitive),
        TypeKind::Reference {
            pointee,
            mutable: false,
        } if table.get(pointee).is_some_and(|p| p.kind == TypeKind::Str) => Some(KeyKind::StrRef),
        _ if desc.candidate() == RepresentationCandidate::String
            && desc.allocator() == AllocatorIdentity::Global =>
        {
            Some(KeyKind::OwnedString)
        }
        _ => None,
    }
}

fn classify_packed_elem(table: &TypeTable, ty: TypeId) -> Option<PackedElemSpec> {
    let desc = table.get(ty)?;
    if !desc.layout.is_sized() || desc.layout.is_zst() || desc.layout.has_own_drop() {
        return None;
    }
    match desc.kind {
        TypeKind::Bool => Some(PackedElemSpec {
            bits: 1,
            kind: PackedElemKind::Bool,
        }),
        TypeKind::Char => Some(PackedElemSpec {
            bits: 21,
            kind: PackedElemKind::Unsigned,
        }),
        TypeKind::Integer { signed, width } => {
            let bits = match width {
                IntWidth::W8 => 8,
                IntWidth::W16 => 16,
                IntWidth::W32 => 32,
                _ => return None,
            };
            Some(PackedElemSpec {
                bits,
                kind: if signed {
                    PackedElemKind::Signed
                } else {
                    PackedElemKind::Unsigned
                },
            })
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
        TypeKind::Tuple(elems) if elems.len() == 2 => {
            let a = classify_packed_elem(table, elems[0])?;
            let b = classify_packed_elem(table, elems[1])?;
            let spec = PackedTupleSpec { a, b };
            if spec.total_bits() <= 52 {
                Some(KeyKind::PackedIntTuple(spec))
            } else {
                None
            }
        }
        TypeKind::Reference {
            pointee,
            mutable: false,
        } => match table.get(*pointee).map(|p| &p.kind) {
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

/// Determines whether a committed collection is eligible for a Tier-1 flat TypedArray
/// open-addressed hash table (beating V8's `Map`/`Set` on numeric and packed-tuple keys).
pub(crate) fn classify_tier1_layout(
    table: &TypeTable,
    interns: &Interns,
    kind: NativeCollectionKind,
    map_ty: TypeId,
    host_iter_reachable: bool,
) -> Option<Tier1Layout> {
    if kind == NativeCollectionKind::BTreeMap {
        return None;
    }
    // `mires::HashMap::iter` explicitly guarantees JS `Map` insertion order; keep it on Tier-2
    // whenever iteration is reachable, while non-iterated numeric `HostHashMap`s may use Tier-1.
    if kind == NativeCollectionKind::HostHashMap && host_iter_reachable {
        return None;
    }
    let desc = table.get(map_ty)?;
    let TypeKind::Adt { args, .. } = &desc.kind else {
        return None;
    };
    let k_desc = table.get(*args.first()?)?;
    let k_kind = classify_key_for(table, kind, k_desc)?;
    let (key, key_is_bool) = match k_kind {
        KeyKind::Primitive => match k_desc.kind {
            TypeKind::Bool => (Tier1KeyKind::U32, true),
            TypeKind::Char => (Tier1KeyKind::U32, false),
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8 | IntWidth::W16 | IntWidth::W32,
            } => (Tier1KeyKind::U32, false),
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W8 | IntWidth::W16 | IntWidth::W32,
            } => (Tier1KeyKind::I32, false),
            _ => return None,
        },
        KeyKind::PackedIntTuple(spec) => {
            if spec.fits_u32() {
                (Tier1KeyKind::U32, false)
            } else {
                (Tier1KeyKind::F64, false)
            }
        }
        _ => return None,
    };
    let val = if kind == NativeCollectionKind::StdHashSet {
        Tier1ValKind::None
    } else {
        let raw_v_ty = *args.get(1)?;
        let v_desc = table.get(table.peeled(raw_v_ty))?;
        if v_desc.layout.is_zst() {
            Tier1ValKind::None
        } else if let Some(ta) = crate::analysis::heap::native_vec_ta_kind(table, interns, raw_v_ty)
            .and_then(TypedArrayKind::from_raw_kind)
        {
            Tier1ValKind::Typed(ta)
        } else {
            Tier1ValKind::JsArray
        }
    };
    Some(Tier1Layout {
        key,
        val,
        key_is_bool,
    })
}

/// Builds Phase C non-escaping `entry()` scalarization metadata for a committed `StdHashMap::entry`
/// item, returning `None` if the key/value layout falls outside the zero-alloc scalarization set.
pub(crate) fn classify_entry_meta(
    cx: &LowerCx<'_>,
    kind: NativeCollectionKind,
    map_ty: TypeId,
    storage: MapStorage,
    cfg: MapLowerConfig,
) -> Option<MapEntryMeta> {
    if !matches!(
        kind,
        NativeCollectionKind::StdHashMap | NativeCollectionKind::BTreeMap
    ) {
        return None;
    }
    let validated = validate_collection_desc(cx, kind, map_ty).ok()?;
    let (_, v_desc) = validated.val?;
    let (occ_variant, _, _, vac_variant, _, _) =
        super::key_layout::entry_enum_layout(cx, cx.sig.result).ok()?;
    let key_encoding = match validated.k_kind {
        KeyKind::Primitive => EntryKeyEncoding::Direct {
            is_bool: validated.k_desc.kind == TypeKind::Bool,
        },
        KeyKind::PackedIntTuple(spec) => EntryKeyEncoding::PackedTuple(spec),
        KeyKind::StrRef if !cx.str_repr.is_fat() => EntryKeyEncoding::Direct { is_bool: false },
        KeyKind::OwnedString if cx.native_string_enabled => EntryKeyEncoding::NativeString,
        KeyKind::OwnedU16Vec if cx.utf16_str_enabled && cx.native_vec_enabled => {
            EntryKeyEncoding::NativeUtf16StrVec
        }
        KeyKind::OwnedU16Vec if cx.native_vec_enabled => EntryKeyEncoding::NativeVecU16,
        KeyKind::OwnedU8Vec if cx.native_vec_enabled => EntryKeyEncoding::NativeVecU8,
        KeyKind::U16SliceRef if cx.utf16_str_enabled => EntryKeyEncoding::Direct { is_bool: false },
        KeyKind::U16SliceRef => EntryKeyEncoding::U16SliceRef,
        KeyKind::U8SliceRef => EntryKeyEncoding::U8SliceRef,
        _ => return None,
    };
    let val_layout = if v_desc.layout.is_zst() {
        EntryValLayout::Zst {
            align: v_desc.layout.align().unwrap_or(1).max(1),
        }
    } else if v_desc.js.is_indirect {
        EntryValLayout::Indirect
    } else {
        EntryValLayout::Direct
    };
    Some(MapEntryMeta {
        map_ty,
        occ_variant,
        vac_variant,
        key_is_indirect: validated.k_desc.js.is_indirect,
        val_layout,
        preserve_key: cfg.preserve_key,
        key_encoding,
        tier1: storage.tier1_layout(),
    })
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
    validate_collection_desc_with_rcfree(cx, kind, map_ty, &BTreeSet::new())
}

pub(super) fn validate_collection_desc_with_rcfree<'a>(
    cx: &LowerCx<'a>,
    kind: NativeCollectionKind,
    map_ty: TypeId,
    committed_rcfree: &BTreeSet<TypeId>,
) -> Result<ValidatedCollection<'a>, SemanticDecline> {
    let map_desc = type_get(cx.table, map_ty)?;
    let abi_ok = map_desc.abi() == NominalAbi::Rust
        || (kind == NativeCollectionKind::HostHashMap && map_desc.abi() == NominalAbi::Transparent);
    let boundary_ok = map_desc.boundary() == PinnedBoundary::None
        || (kind == NativeCollectionKind::HostHashMap
            && map_desc.boundary() == PinnedBoundary::Host);
    if !abi_ok || !boundary_ok || !map_desc.layout.is_sized() || map_desc.layout.is_zst() {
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
                || !is_supported_hasher_ty(cx.table, cx.interns, def.crate_id, args[2])
            {
                return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
            }
        }
        NativeCollectionKind::StdHashSet => {
            if map_desc.boundary_kind() != BoundaryKind::StdHashSet
                || args.len() != 2
                || !is_supported_hasher_ty(cx.table, cx.interns, def.crate_id, args[1])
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
    // Never peel `k_ty`: newtype wrappers over primitives (e.g. `Droppable(usize)` or
    // `Reverse<u32>`) can have custom `Drop`, `Eq`, `Hash`, or `Ord` semantics.
    let k_desc = type_get(cx.table, k_ty)?;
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
    if !v_desc.layout.is_sized() {
        return Err(SemanticDecline::ZeroSizedElement);
    }
    if v_desc.layout.size().is_none() || v_desc.layout.align().is_none() {
        return Err(SemanticDecline::UnknownElementLayout);
    }
    let drop_ty =
        required_value_drop_ty_with_rcfree(cx.table, cx.interns, kind, map_ty, committed_rcfree)?;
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
        | MapOp::GetKeyValue
        | MapOp::GetMut
        | MapOp::Insert
        | MapOp::Remove
        | MapOp::RemoveEntry
        | MapOp::Entry
        | MapOp::Iter
        | MapOp::IterMut
        | MapOp::Keys
        | MapOp::Values
        | MapOp::ValuesMut
        | MapOp::IntoIter
        | MapOp::IntoKeys
        | MapOp::IntoValues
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
    let k_desc = type_get(cx.table, k_ty)?;
    let Some(k_kind) = classify_key(cx.table, k_desc) else {
        return Err(SemanticDecline::WrongArgumentType(1));
    };
    let v_desc = type_get(cx.table, cx.table.peeled(raw_v_ty))?;
    if !v_desc.layout.is_sized() {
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
