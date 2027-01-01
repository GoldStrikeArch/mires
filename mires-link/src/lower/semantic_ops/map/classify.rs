//! Collection-family classification, key-kind validation, and string-layout inspection.

use std::collections::BTreeSet;

use crate::jir::interns::Interns;
use crate::jir::semantic::BodySemantic;
use crate::jir::types::{
    AdtKind, AllocatorIdentity, BoundaryKind, EnumRepr, FieldKey, IntWidth, NominalAbi,
    PinnedBoundary, PointerForm, RepresentationCandidate, SpecializedEnumRepr, TypeDescriptor,
    TypeId, TypeKind, TypeTable, WireEnumRepr,
};
use crate::jsast::{self, Expr};
use crate::lower::semantic_ops::{slot_type, type_get, LowerCx, SemanticDecline, SignatureSlot};

use super::{
    EntryKeyEncoding, EntryValLayout, MapEntryMeta, MapLowerConfig, MapOp, MapProofs, MapStorage,
    NativeCollectionKind, NewtypeKeyLayout, ObjIdRawPtrMode, Tier1KeyKind, Tier1Layout,
    Tier1ValKind, TypedArrayKind, ValueClonePlan,
};

fn direct_collection_kind(desc: &TypeDescriptor) -> Option<NativeCollectionKind> {
    if desc.candidate() == RepresentationCandidate::BTreeMap {
        Some(NativeCollectionKind::BTreeMap)
    } else if desc.boundary_kind() == BoundaryKind::StdHashMap {
        Some(NativeCollectionKind::StdHashMap)
    } else if desc.boundary_kind() == BoundaryKind::StdHashSet {
        Some(NativeCollectionKind::StdHashSet)
    } else if desc.boundary_kind() == BoundaryKind::HostHashMap {
        Some(NativeCollectionKind::HostHashMap)
    } else {
        None
    }
}

/// Classifies `ty` (after transparent peeling) as one of the native JS `Map`/`Set` families.
pub(crate) fn collection_kind_of(
    table: &TypeTable,
    ty: TypeId,
) -> Option<(NativeCollectionKind, TypeId)> {
    // Step through transparent wrappers before consulting `table.peeled(ty)` so transparent
    // `HostHashMap` identity (including inside `UnsafeCell<HostHashMap>`) is never peeled away.
    let mut cur = ty;
    for _ in 0..8 {
        let Some(desc) = table.get(cur) else {
            break;
        };
        if let Some(kind) = direct_collection_kind(desc) {
            return Some((kind, cur));
        }
        let Some(tf) = desc.js.transparent else {
            break;
        };
        if tf.ty == cur {
            break;
        }
        cur = tf.ty;
    }
    let peeled = table.peeled(ty);
    let desc = table.get(peeled)?;
    direct_collection_kind(desc).map(|kind| (kind, peeled))
}

/// Classifies `ty` as a native collection whose `DropGlue` is semantically identical to dropping
/// the collection itself: either the collection directly, or zero or more drop-transparent
/// non-union struct wrappers (such as `UnsafeCell<HashMap<K, V, S>>`) that have no own `Drop`
/// impl (`!has_own_drop()`), preserve drop (`needs_drop()`, excluding `ManuallyDrop`), and have
/// no other fields needing drop.
pub(crate) fn drop_glue_collection_kind_of(
    table: &TypeTable,
    mut ty: TypeId,
) -> Option<(NativeCollectionKind, TypeId)> {
    for _ in 0..8 {
        let desc = table.get(ty)?;
        if let Some(kind) = direct_collection_kind(desc) {
            return Some((kind, ty));
        }
        let tf = desc.js.transparent?;
        if desc.js.crosses_transparent_union
            || !desc.layout.needs_drop()
            || desc.layout.has_own_drop()
        {
            return None;
        }
        match &desc.kind {
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                let other_needs_drop = fields.iter_enumerated().any(|(idx, f)| {
                    idx != tf.field && table.get(f.ty).is_none_or(|fd| fd.layout.needs_drop())
                });
                if other_needs_drop {
                    return None;
                }
            }
            _ => return None,
        }
        if tf.ty == ty {
            return None;
        }
        ty = tf.ty;
    }
    None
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

/// Variant of [`value_is_provably_non_undefined`] that optionally permits indirect (`is_indirect`)
/// non-host, non-union Rust aggregates (`String`, `Struct`, `Tuple`, `Array`, indirect `Enum`)
/// whose JS runtime representation is always an object/array and never `undefined`.
pub(crate) fn value_is_provably_non_undefined_with_indirect(
    table: &TypeTable,
    raw_ty: TypeId,
    str_repr: crate::lower::StrWireRepr,
    allow_indirect: bool,
) -> bool {
    let _ = str_repr;
    value_is_provably_non_undefined_rec(table, raw_ty, 8, allow_indirect)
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
    // `Rc<T>` / `Arc<T>` / `Box<T>` values are always non-`undefined` JS objects/strings/fat-slices
    // (or, when `rcfree` / unboxed-Box directly exposes `T`, non-`undefined` whenever `T` itself is
    // indirect, unsized, or provably non-`undefined`). Check before peeling transparent wrappers.
    if matches!(
        raw_desc.candidate(),
        RepresentationCandidate::Rc | RepresentationCandidate::Arc | RepresentationCandidate::Box
    ) {
        if let TypeKind::Adt { args, .. } = &raw_desc.kind {
            if let Some(&inner_ty) = args.first() {
                let inner_peeled = table.peeled(inner_ty);
                let Some(inner_desc) = table.get(inner_peeled) else {
                    return false;
                };
                if !inner_desc.layout.is_sized() {
                    return true;
                }
                return value_is_provably_non_undefined_rec(table, inner_ty, depth - 1, true);
            }
        }
    }
    let peeled = table.peeled(raw_ty);
    let Some(desc) = table.get(peeled) else {
        return false;
    };
    if !desc.layout.is_sized()
        || desc.layout.is_zst()
        || desc.js.transparent.is_some()
        || desc.boundary() == PinnedBoundary::Host
    {
        return false;
    }
    if allow_indirect && desc.js.is_indirect {
        return matches!(
            desc.kind,
            TypeKind::Adt {
                kind: AdtKind::Struct { .. } | AdtKind::Enum { .. },
                ..
            } | TypeKind::Tuple(_)
                | TypeKind::Array { .. }
        );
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
            Some(EnumRepr::Specialized(
                SpecializedEnumRepr::TypeofUnion(_)
                | SpecializedEnumRepr::ZeroNicheU32 { .. }
                | SpecializedEnumRepr::TaggedInt(_),
            )) => true,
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
pub(super) enum StrPairElem {
    OwnedString,
    StrRef,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct CowStrLayout {
    pub(super) tag_key: String,
    pub(super) borrowed_is_int: bool,
    pub(super) borrowed_idx: u32,
    pub(super) borrowed_field: String,
    pub(super) owned_field: String,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum SimpleTaggedEnumPayload {
    Unit,
    Bool,
    Char,
    UnsignedInt32,
    SignedInt32,
    BigInt64,
    StrRef,
    JsString,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct SimpleTaggedEnumVariant {
    pub(super) idx: u32,
    pub(super) name: String,
    pub(super) field: Option<String>,
    pub(super) payload: SimpleTaggedEnumPayload,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct SimpleTaggedEnumLayout {
    pub(super) tag_key: String,
    pub(super) tag_is_int: bool,
    pub(super) variants: Vec<SimpleTaggedEnumVariant>,
    /// True when every variant maps bijectively into disjoint JS primitive domains
    /// (`number` for unit/int, `boolean`, `bigint`, `string`) with zero string allocation.
    pub(super) type_disjoint: bool,
    /// True when any variant carries a borrowed `&str` (requires non-fat `&str` wire repr).
    pub(super) has_str_ref: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum KeyKind {
    /// Primitive key (`bool`, `char`, integer <= 64 bits).
    Primitive,
    /// Fieldless `#[derive(PartialEq, Eq, Hash)]` enum (`StructuralEqEnum`), represented as a
    /// direct JS integer (`IntTag` / `WireEnumRepr::Number`) or variant-name string (`Tag`).
    FieldlessEnum,
    /// Drop-free `#[derive(PartialEq, Eq, Hash)]` tagged enum (`StructuralEqEnum`) with 2..=16
    /// variants each carrying 0 or 1 immutable scalar/`BigInt`/`&str`/`JsString` payload.
    SimpleTaggedEnum,
    /// Packed 2-tuple of integers/`char`/`bool` with total width <= 52 bits (e.g. `(usize, u16)`).
    PackedIntTuple(PackedTupleSpec),
    /// 2-tuple of <=32-bit integers/`char`/`bool` with total width in 53..=64 bits (e.g.
    /// `(u32, u32)`, `(i32, i32)`, `(usize, usize)`), lowered to the 2-column `(kl, kh)`
    /// `Uint32Array`×2 Tier-1 flat SoA hash table with zero `BigInt` and zero f64 packing loss.
    IntPair64(PackedTupleSpec),
    /// 2-tuple of string keys `(String, String)` / `(&str, &str)` / `(String, &str)` /
    /// `(&str, String)`, lowered to a 2-level nested JS `Map<string, Map<string, V>>`.
    StrPair {
        a: StrPairElem,
        b: StrPairElem,
    },
    StrRef,
    /// Native JavaScript string handle (`mires::JsString`): bare JS string directly.
    JsString,
    /// Canonical global `String` key (`{ s, cap }` when `native_string_enabled`, else baseline).
    OwnedString,
    /// Global `Rc<str>` or `Arc<str>` key (`native_rc` or `rcfree`, non-fat `&str`).
    RcStr,
    /// `alloc::borrow::Cow<'_, str>` key (`Borrowed(&str)` | `Owned(String)` under `NativeString`).
    CowStr,
    /// Thin raw pointer (`*const T` / `*mut T` to `Sized` pointee `T`), keyed by canonical
    /// `__rt.addr(p, size, 0)` address identity (never fat pointers).
    ThinRawPtr {
        pointee_size: u64,
    },
    /// Proven canonical JS object-identity thin raw pointer (`*const T` / `*mut T` to sized,
    /// non-ZST, indirect JS object `T`), keyed directly in Tier-2 JS `Map`/`Set` without
    /// `__rt.addr` or `FinalizationRegistry`.
    ObjIdRawPtr(ObjIdRawPtrMode),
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

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) enum CloneValKind {
    /// Zero-sized value (`()`, `SetValZST`): stored as sentinel `0`.
    Zst,
    /// Primitive (`bool`, `char`, `Int`, `Uint`, `Float`) or `!fat_str` `&str`: direct JS value.
    DirectCopy,
    /// Universal native `{ s, cap }` `String` (`native_string_enabled && bstr && !fat_str`).
    NativeString,
    /// General value cloning plan resolved by `plan::native_types` (live `<V as Clone>::clone`,
    /// universal `NativeRc`, `rcfree`, or `rc_counted`).
    Plan(ValueClonePlan),
}

pub(super) enum KeyLowering {
    /// Argument is already the JS Map/Set key (`$native1`).
    Direct,
    /// Argument is a `{ $b, $o }` slot reference to a primitive or `&str` (`$native1.$b[$native1.$o]`).
    SlotDeref,
    /// Argument is a 2-tuple `(A, B)` or `&(A, B)` (indirect JS array `[a, b]`) packed into an exact integer.
    PackedTuple(PackedTupleSpec),
    /// Argument is a 2-tuple `(A, B)` or `&(A, B)` split directly into `(lo, hi)` `Uint32Array` columns.
    IntPair64,
    /// Argument is a global `Rc<str>` / `Arc<str>` (or `&Rc<str>` / `&Arc<str>`) under `native_rc` or `rcfree`.
    RcStr {
        ptr_field: Option<String>,
        is_slot_ref: bool,
    },
    /// Argument is a `Cow<'_, str>` (or `&Cow<'_, str>`) under `NativeString` + non-fat `&str`.
    CowStr(CowStrLayout),
    /// Argument is a drop-free `StructuralEqEnum` tagged enum (or `&Enum`) lowered to a bijective
    /// JS primitive/string key.
    SimpleTaggedEnum(SimpleTaggedEnumLayout),
    /// Argument is an owned thin `*const T` / `*mut T` keyed by `__rt.addr(p, pointee_size, 0)`.
    ThinRawPtr { pointee_size: u64 },
    /// Argument is a `{ $b, $o }` slot holding a thin `*const T` / `*mut T` (`&*const T`).
    ThinRawPtrSlotDeref { pointee_size: u64 },
    /// Argument is an owned `*const T` / `*mut T` keyed by canonical JS object identity.
    ObjIdRawPtr(ObjIdRawPtrMode),
    /// Argument is a `{ $b, $o }` slot holding a `*const T` / `*mut T` (`&*const T`) keyed by
    /// canonical JS object identity.
    ObjIdRawPtrSlotDeref(ObjIdRawPtrMode),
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
    /// Argument is a non-transparent indirect newtype struct `{ [prop]: inner }` (or `&Newtype`);
    /// extract `arg.<prop>` first and then apply `inner`.
    NewtypeWrap {
        prop: String,
        inner: Box<KeyLowering>,
    },
}

pub(crate) fn native_vec_string_field_with_ty(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
) -> Option<(String, TypeId)> {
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
        Some((vec_key, vec_ty))
    } else {
        None
    }
}

pub(crate) fn native_vec_string_field(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
) -> Option<String> {
    native_vec_string_field_with_ty(table, interns, ty).map(|(key, _)| key)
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
    classify_key_with_rcfree(table, desc, &BTreeSet::new())
}

/// Classifies a leaf map/set key type, additionally admitting global `Rc<str>` / `Arc<str>` as
/// [`KeyKind::RcStr`] ONLY when `committed_rcfree` proves the handle lowered to a plain JS string
/// (zero refcount/drop/custom-drop observability). Fails closed otherwise.
pub(super) fn classify_key_with_rcfree(
    table: &TypeTable,
    desc: &TypeDescriptor,
    committed_rcfree: &BTreeSet<TypeId>,
) -> Option<KeyKind> {
    if !desc.layout.is_sized() || desc.layout.is_zst() {
        return None;
    }
    if !desc.layout.has_own_drop() {
        match desc.kind {
            TypeKind::Bool | TypeKind::Char => return Some(KeyKind::Primitive),
            TypeKind::Integer { width, .. } if width.bits() <= 64 => {
                return Some(KeyKind::Primitive);
            }
            TypeKind::Reference {
                pointee,
                mutable: false,
            } if table.get(pointee).is_some_and(|p| p.kind == TypeKind::Str) => {
                return Some(KeyKind::StrRef);
            }
            _ if desc.candidate() == RepresentationCandidate::String
                && desc.allocator() == AllocatorIdentity::Global =>
            {
                return Some(KeyKind::OwnedString);
            }
            _ => {}
        }
    }
    if !desc.js.is_indirect
        && matches!(
            desc.candidate(),
            RepresentationCandidate::Rc | RepresentationCandidate::Arc
        )
        && desc.allocator() == AllocatorIdentity::Global
        && desc.abi() == NominalAbi::Rust
        && desc.boundary() == PinnedBoundary::None
        && (committed_rcfree.contains(&desc.id)
            || committed_rcfree.contains(&table.peeled(desc.id)))
    {
        if let TypeKind::Adt { args, .. } = &desc.kind {
            if args
                .first()
                .and_then(|&t| table.get(table.peeled(t)))
                .is_some_and(|p| p.kind == TypeKind::Str)
            {
                return Some(KeyKind::RcStr);
            }
        }
    }
    None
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

/// Classifies a single-non-ZST-field newtype struct `k_ty` wrapping a supported leaf key
/// (`bool`/`char`/`u8..u64`/`i8..i64`/`String`/`&str`). Does NOT prove `PartialEq`/`Hash`
/// forwarding — callers must pair this with a closed-world proof from `plan::native_types::audit`.
pub(crate) fn classify_newtype_key_shape(
    table: &TypeTable,
    interns: &Interns,
    kind: NativeCollectionKind,
    k_ty: TypeId,
) -> Option<NewtypeKeyLayout> {
    if !matches!(
        kind,
        NativeCollectionKind::StdHashMap | NativeCollectionKind::StdHashSet
    ) {
        return None;
    }
    let desc = table.get(k_ty)?;
    if !desc.layout.is_sized()
        || desc.layout.is_zst()
        || desc.layout.has_own_drop()
        || desc.js.crosses_transparent_union
    {
        return None;
    }
    if !matches!(desc.abi(), NominalAbi::Rust | NominalAbi::Transparent)
        || desc.boundary() != PinnedBoundary::None
        || desc.candidate() != RepresentationCandidate::None
    {
        return None;
    }
    // Already a direct leaf key: no newtype peeling needed.
    if classify_key(table, desc).is_some() {
        return None;
    }
    let TypeKind::Adt {
        kind: AdtKind::Struct { fields, .. },
        ..
    } = &desc.kind
    else {
        return None;
    };
    let mut non_zst = fields.iter().filter(|f| !table.is_zst(f.ty));
    let only = non_zst.next()?;
    if non_zst.next().is_some() {
        return None;
    }
    let inner_ty = only.ty;
    let inner_desc = table.get(inner_ty)?;
    classify_key(table, inner_desc)?;
    let wrapper_prop =
        if desc.js.transparent.is_some() && table.peeled(k_ty) == table.peeled(inner_ty) {
            None
        } else if desc.js.is_indirect {
            let prop_name = match only.key {
                FieldKey::Name(id) => interns.str(id)?.to_owned(),
                FieldKey::Index(i) => format!("_{i}"),
                FieldKey::Transparent => return None,
            };
            Some(prop_name)
        } else {
            return None;
        };
    Some(NewtypeKeyLayout {
        outer_ty: k_ty,
        inner_ty,
        wrapper_prop,
    })
}

fn classify_str_pair_elem(table: &TypeTable, ty: TypeId) -> Option<StrPairElem> {
    let desc = table.get(ty)?;
    match classify_key(table, desc)? {
        KeyKind::OwnedString => Some(StrPairElem::OwnedString),
        KeyKind::StrRef => Some(StrPairElem::StrRef),
        _ => None,
    }
}

/// Classifies a fieldless `StructuralEqEnum` (`#[derive(PartialEq, Eq, Hash)]`, non-indirect,
/// drop-free) for `StdHashMap`/`StdHashSet` native lowering.
///
/// Returns `Some(Some(Tier1KeyKind))` when the enum is represented as a <=32-bit JS integer
/// (`IntTag { fieldless: true }` or `WireEnumRepr::Number { width <= 32 }`), `Some(None)` when
/// represented as a 64-bit integer or variant-name string (`Tag { fieldless: true }`), or `None`
/// if ineligible.
pub(super) fn classify_fieldless_enum_key(
    table: &TypeTable,
    desc: &TypeDescriptor,
) -> Option<Option<Tier1KeyKind>> {
    if desc.candidate() != RepresentationCandidate::StructuralEqEnum
        || !desc.layout.is_sized()
        || desc.layout.is_zst()
        || desc.layout.needs_drop()
        || desc.layout.has_own_drop()
        || desc.js.is_indirect
        || desc.abi() != NominalAbi::Rust
        || desc.boundary() != PinnedBoundary::None
    {
        return None;
    }
    let TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &desc.kind
    else {
        return None;
    };
    if variants.len() < 2 {
        return None;
    }
    match table.enum_repr(desc.id)? {
        EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: true }) => {
            if variants.len() <= u32::MAX as usize {
                Some(Some(Tier1KeyKind::U32))
            } else {
                None
            }
        }
        EnumRepr::Wire(WireEnumRepr::Number { width, signed }) => match width {
            IntWidth::W8 | IntWidth::W16 | IntWidth::W32 => Some(Some(if signed {
                Tier1KeyKind::I32
            } else {
                Tier1KeyKind::U32
            })),
            IntWidth::W64 => Some(None),
            IntWidth::W128 => None,
        },
        EnumRepr::Wire(WireEnumRepr::Tag { fieldless: true }) => Some(None),
        _ => None,
    }
}

/// True when `desc` is a fieldless `StructuralEqEnum` eligible as a direct native hash key.
pub(crate) fn is_fieldless_structural_eq_enum(table: &TypeTable, desc: &TypeDescriptor) -> bool {
    classify_fieldless_enum_key(table, desc).is_some()
}

/// Classifies a drop-free `StructuralEqEnum` with 2..=16 variants each holding 0 or 1 immutable
/// scalar/`BigInt`/`&str`/`JsString` payload into a bijective JS `Map`/`Set` key layout.
pub(super) fn simple_tagged_enum_layout(
    table: &TypeTable,
    interns: &Interns,
    desc: &TypeDescriptor,
) -> Option<SimpleTaggedEnumLayout> {
    if desc.candidate() != RepresentationCandidate::StructuralEqEnum
        || !desc.layout.is_sized()
        || desc.layout.is_zst()
        || desc.layout.needs_drop()
        || desc.layout.has_own_drop()
        || !desc.js.is_indirect
        || desc.abi() != NominalAbi::Rust
        || desc.boundary() != PinnedBoundary::None
        || desc.tag_key().is_some()
    {
        return None;
    }
    let tag_is_int = match table.enum_repr(desc.id)? {
        EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false }) => false,
        EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: false }) => true,
        _ => return None,
    };
    let TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &desc.kind
    else {
        return None;
    };
    if variants.len() < 2 || variants.len() > 16 {
        return None;
    }
    let tag_key = crate::lower::js::value::TAG.to_owned();
    let mut out_variants = Vec::with_capacity(variants.len());
    let mut unit_count = 0usize;
    let mut bool_count = 0usize;
    let mut char_count = 0usize;
    let mut u32_count = 0usize;
    let mut i32_count = 0usize;
    let mut bigint_count = 0usize;
    let mut str_count = 0usize;
    let mut has_str_ref = false;
    let mut any_payload = false;

    for (idx, variant) in variants.iter().enumerate() {
        let vname = interns.str(variant.name)?.to_owned();
        let mut non_zst = variant.fields.iter().filter(|f| !table.is_zst(f.ty));
        let Some(field) = non_zst.next() else {
            unit_count += 1;
            out_variants.push(SimpleTaggedEnumVariant {
                idx: idx as u32,
                name: vname,
                field: None,
                payload: SimpleTaggedEnumPayload::Unit,
            });
            continue;
        };
        if non_zst.next().is_some() {
            return None;
        }
        any_payload = true;
        let fname = match field.key {
            FieldKey::Name(id) => interns.str(id)?.to_owned(),
            FieldKey::Index(i) => format!("_{i}"),
            FieldKey::Transparent => return None,
        };
        if fname.is_empty() || fname == "__proto__" || fname == tag_key {
            return None;
        }
        let fty = table.peeled(field.ty);
        let fdesc = table.get(fty)?;
        if !fdesc.layout.is_sized()
            || fdesc.layout.is_zst()
            || fdesc.layout.needs_drop()
            || fdesc.layout.has_own_drop()
            || fdesc.js.is_indirect
            || fdesc.js.crosses_transparent_union
        {
            return None;
        }
        let payload = if fdesc.boundary_kind() == BoundaryKind::JsString {
            str_count += 1;
            SimpleTaggedEnumPayload::JsString
        } else {
            match fdesc.kind {
                TypeKind::Bool => {
                    bool_count += 1;
                    SimpleTaggedEnumPayload::Bool
                }
                TypeKind::Char => {
                    char_count += 1;
                    SimpleTaggedEnumPayload::Char
                }
                TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W8 | IntWidth::W16 | IntWidth::W32,
                } if matches!(
                    table.int_repr(fty),
                    mires_object::jir::types::IntRepr::Number
                ) =>
                {
                    u32_count += 1;
                    SimpleTaggedEnumPayload::UnsignedInt32
                }
                TypeKind::Integer {
                    signed: true,
                    width: IntWidth::W8 | IntWidth::W16 | IntWidth::W32,
                } if matches!(
                    table.int_repr(fty),
                    mires_object::jir::types::IntRepr::Number
                ) =>
                {
                    i32_count += 1;
                    SimpleTaggedEnumPayload::SignedInt32
                }
                TypeKind::Integer {
                    width: IntWidth::W64,
                    ..
                } if matches!(
                    table.int_repr(fty),
                    mires_object::jir::types::IntRepr::BigInt
                ) =>
                {
                    bigint_count += 1;
                    SimpleTaggedEnumPayload::BigInt64
                }
                TypeKind::Reference {
                    pointee,
                    mutable: false,
                } if table
                    .get(table.peeled(pointee))
                    .is_some_and(|p| p.kind == TypeKind::Str) =>
                {
                    str_count += 1;
                    has_str_ref = true;
                    SimpleTaggedEnumPayload::StrRef
                }
                _ => return None,
            }
        };
        out_variants.push(SimpleTaggedEnumVariant {
            idx: idx as u32,
            name: vname,
            field: Some(fname),
            payload,
        });
    }
    if !any_payload {
        return None;
    }
    let num_payload_count = char_count + u32_count + i32_count;
    let num_domain_ok =
        num_payload_count == 0 || (num_payload_count == 1 && (unit_count == 0 || i32_count == 0));
    let type_disjoint = bool_count <= 1 && bigint_count <= 1 && str_count <= 1 && num_domain_ok;
    Some(SimpleTaggedEnumLayout {
        tag_key,
        tag_is_int,
        variants: out_variants,
        type_disjoint,
        has_str_ref,
    })
}

/// True when `ty` is a drop-free `SimpleTaggedEnum` eligible as an extended Tier-2 hash key.
pub(crate) fn ty_is_simple_tagged_enum_key(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
) -> bool {
    table
        .get(ty)
        .is_some_and(|desc| simple_tagged_enum_layout(table, interns, desc).is_some())
}

pub(super) fn cow_str_layout(
    table: &TypeTable,
    interns: &Interns,
    desc: &TypeDescriptor,
) -> Option<CowStrLayout> {
    if !desc.layout.is_sized()
        || desc.layout.is_zst()
        || desc.layout.has_own_drop()
        || !desc.js.is_indirect
        || desc.abi() != NominalAbi::Rust
        || desc.boundary() != PinnedBoundary::None
        || desc.tag_key().is_some()
    {
        return None;
    }
    let borrowed_is_int = match table.enum_repr(desc.id)? {
        EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false }) => false,
        EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: false }) => true,
        _ => return None,
    };
    let TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &desc.kind
    else {
        return None;
    };
    if variants.len() != 2 {
        return None;
    }
    let mut borrowed: Option<(u32, String)> = None;
    let mut owned: Option<String> = None;
    for (idx, variant) in variants.iter().enumerate() {
        let [field] = variant.fields.as_slice() else {
            return None;
        };
        let fname = match field.key {
            FieldKey::Name(id) => interns.str(id)?.to_owned(),
            FieldKey::Index(i) => format!("_{i}"),
            FieldKey::Transparent => return None,
        };
        let fty = table.peeled(field.ty);
        let fdesc = table.get(fty)?;
        match interns.str(variant.name) {
            Some("Borrowed") => {
                let TypeKind::Reference {
                    pointee,
                    mutable: false,
                } = fdesc.kind
                else {
                    return None;
                };
                if table.get(table.peeled(pointee)).map(|d| &d.kind) != Some(&TypeKind::Str) {
                    return None;
                }
                borrowed = Some((idx as u32, fname));
            }
            Some("Owned") => {
                if fdesc.candidate() != RepresentationCandidate::String
                    || fdesc.allocator() != AllocatorIdentity::Global
                    || fdesc.layout.has_own_drop()
                {
                    return None;
                }
                owned = Some(fname);
            }
            _ => return None,
        }
    }
    let ((borrowed_idx, borrowed_field), owned_field) = (borrowed?, owned?);
    Some(CowStrLayout {
        tag_key: crate::lower::js::value::TAG.to_owned(),
        borrowed_is_int,
        borrowed_idx,
        borrowed_field,
        owned_field,
    })
}

pub(super) fn rc_str_ptr_field(
    table: &TypeTable,
    interns: &Interns,
    desc: &TypeDescriptor,
) -> Option<Option<String>> {
    if !desc.js.is_indirect {
        Some(None)
    } else if table
        .struct_fields(desc.id)
        .is_some_and(|fields| fields.is_empty())
    {
        Some(Some("ptr".to_owned()))
    } else {
        single_real_field(table, interns, desc.id).map(|(field, _)| Some(field))
    }
}

pub(super) fn classify_key_for(
    table: &TypeTable,
    interns: &Interns,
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
    if desc.boundary_kind() == BoundaryKind::JsString
        && !desc.js.is_indirect
        && !desc.layout.has_own_drop()
    {
        return Some(KeyKind::JsString);
    }
    if matches!(
        desc.candidate(),
        RepresentationCandidate::Rc | RepresentationCandidate::Arc
    ) && desc.allocator() == AllocatorIdentity::Global
        && desc.abi() == NominalAbi::Rust
        && desc.boundary() == PinnedBoundary::None
    {
        if let TypeKind::Adt { args, .. } = &desc.kind {
            if args
                .first()
                .and_then(|&t| table.get(table.peeled(t)))
                .is_some_and(|p| p.kind == TypeKind::Str)
            {
                return Some(KeyKind::RcStr);
            }
        }
    }
    if classify_fieldless_enum_key(table, desc).is_some() {
        return Some(KeyKind::FieldlessEnum);
    }
    if cow_str_layout(table, interns, desc).is_some() {
        return Some(KeyKind::CowStr);
    }
    if simple_tagged_enum_layout(table, interns, desc).is_some() {
        return Some(KeyKind::SimpleTaggedEnum);
    }
    match &desc.kind {
        TypeKind::RawPointer { pointee, .. } => {
            if !matches!(
                table.pointer_form(desc.id),
                Some(PointerForm::Thin | PointerForm::Slot)
            ) {
                return None;
            }
            let p_desc = table.get(table.peeled(*pointee))?;
            if !p_desc.layout.is_sized() {
                return None;
            }
            let pointee_size = p_desc.layout.size()?;
            Some(KeyKind::ThinRawPtr { pointee_size })
        }
        TypeKind::Tuple(elems) if elems.len() == 2 => {
            if let (Some(a), Some(b)) = (
                classify_str_pair_elem(table, elems[0]),
                classify_str_pair_elem(table, elems[1]),
            ) {
                return Some(KeyKind::StrPair { a, b });
            }
            let a = classify_packed_elem(table, elems[0])?;
            let b = classify_packed_elem(table, elems[1])?;
            let spec = PackedTupleSpec { a, b };
            if spec.total_bits() <= 52 {
                Some(KeyKind::PackedIntTuple(spec))
            } else {
                Some(KeyKind::IntPair64(spec))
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

/// True when `map_ty` is a `StdHashMap`/`StdHashSet` keyed by a 2-tuple of `String`/`&str`,
/// eligible for a 2-level nested JS `Map<string, Map<string, V>>` (or `Map<string, Set<string>>`).
pub(crate) fn is_str_pair_key_map(
    table: &TypeTable,
    kind: NativeCollectionKind,
    map_ty: TypeId,
) -> bool {
    if !matches!(
        kind,
        NativeCollectionKind::StdHashMap | NativeCollectionKind::StdHashSet
    ) {
        return false;
    }
    let Some(desc) = table.get(map_ty) else {
        return false;
    };
    let TypeKind::Adt { args, .. } = &desc.kind else {
        return false;
    };
    let Some(k_desc) = args.first().and_then(|&t| table.get(t)) else {
        return false;
    };
    matches!(
        &k_desc.kind,
        TypeKind::Tuple(elems)
            if elems.len() == 2
                && classify_str_pair_elem(table, elems[0]).is_some()
                && classify_str_pair_elem(table, elems[1]).is_some()
    )
}

fn classify_tier1_val_kind(
    table: &TypeTable,
    interns: &Interns,
    kind: NativeCollectionKind,
    args: &[TypeId],
) -> Option<Tier1ValKind> {
    if kind == NativeCollectionKind::StdHashSet {
        return Some(Tier1ValKind::None);
    }
    let raw_v_ty = *args.get(1)?;
    let v_desc = table.get(table.peeled(raw_v_ty))?;
    if v_desc.layout.is_zst() {
        Some(Tier1ValKind::None)
    } else if let Some(ta) = crate::analysis::heap::native_vec_ta_kind(table, interns, raw_v_ty)
        .and_then(TypedArrayKind::from_raw_kind)
    {
        Some(Tier1ValKind::Typed(ta))
    } else {
        Some(Tier1ValKind::JsArray)
    }
}

fn resolve_key_desc_with_proofs<'a>(
    table: &'a TypeTable,
    k_ty: TypeId,
    proofs: &MapProofs,
) -> Option<&'a TypeDescriptor> {
    if let Some(nt) = &proofs.newtype_key {
        if nt.outer_ty == k_ty {
            return table.get(nt.inner_ty);
        }
    }
    table.get(k_ty)
}

/// Determines whether a committed collection is eligible for a Tier-1 flat TypedArray
/// open-addressed hash table (beating V8's `Map`/`Set` on numeric and packed-tuple keys).
#[cfg(test)]
pub(crate) fn classify_tier1_layout(
    table: &TypeTable,
    interns: &Interns,
    kind: NativeCollectionKind,
    map_ty: TypeId,
    host_iter_reachable: bool,
) -> Option<Tier1Layout> {
    classify_tier1_layout_with_proofs(
        table,
        interns,
        kind,
        map_ty,
        host_iter_reachable,
        &MapProofs::default(),
    )
}

/// Returns `Some(peeled_pointee_ty)` iff `k_desc` is a thin raw pointer (`*const T` / `*mut T`)
/// whose pointee `T` is a sized, non-ZST, indirect JS object whose runtime representation is
/// guaranteed to be a distinct JS object per instance (never a primitive, `null`, sentinel, or
/// shared fieldless enum constant).
pub(crate) fn ty_is_obj_id_raw_ptr_eligible(
    table: &TypeTable,
    k_desc: &TypeDescriptor,
) -> Option<TypeId> {
    let TypeKind::RawPointer { pointee, .. } = k_desc.kind else {
        return None;
    };
    if !matches!(
        table.pointer_form(k_desc.id),
        Some(PointerForm::Thin | PointerForm::Slot)
    ) {
        return None;
    }
    let p_peeled = table.peeled(pointee);
    let p_desc = table.get(p_peeled)?;
    if !p_desc.layout.is_sized() || p_desc.layout.is_zst() || !p_desc.js.is_indirect {
        return None;
    }
    if matches!(
        p_desc.candidate(),
        RepresentationCandidate::Box
            | RepresentationCandidate::Rc
            | RepresentationCandidate::Arc
            | RepresentationCandidate::String
    ) {
        return None;
    }
    match &p_desc.kind {
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } if !fields.is_empty() => Some(p_peeled),
        // Only admit >=3-variant enums where EVERY variant carries at least one non-ZST field,
        // ruling out NullNiche, SentinelNiche, ErrBox, TypeofUnion, and fieldless-const sharing.
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } if variants.len() >= 3
            && variants
                .iter()
                .all(|v| v.fields.iter().any(|f| !table.is_zst(f.ty))) =>
        {
            Some(p_peeled)
        }
        _ => None,
    }
}

/// Returns `true` iff a leaf key `TypeId` (`NativeMapMeta::key_ty` or unwrapped `k_desc.id`) uses
/// JS string keys eligible for [`MapStorage::AdaptiveStrMap`] on `StdHashMap` / `StdHashSet`.
pub(crate) fn key_ty_is_adaptive_str(table: &TypeTable, interns: &Interns, key_ty: TypeId) -> bool {
    let Some(k_desc) = table.get(table.peeled(key_ty)) else {
        return false;
    };
    matches!(
        classify_key_for(table, interns, NativeCollectionKind::StdHashMap, k_desc),
        Some(
            KeyKind::OwnedString
                | KeyKind::StrRef
                | KeyKind::JsString
                | KeyKind::RcStr
                | KeyKind::OwnedU16Vec
                | KeyKind::U16SliceRef
                | KeyKind::OwnedU8Vec
                | KeyKind::U8SliceRef
        )
    )
}

pub(crate) fn classify_tier1_layout_with_proofs(
    table: &TypeTable,
    interns: &Interns,
    kind: NativeCollectionKind,
    map_ty: TypeId,
    host_iter_reachable: bool,
    proofs: &MapProofs,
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
    let k_desc = resolve_key_desc_with_proofs(table, *args.first()?, proofs)?;
    if proofs.obj_id_raw_ptr.is_some()
        && matches!(
            kind,
            NativeCollectionKind::StdHashMap | NativeCollectionKind::StdHashSet
        )
        && ty_is_obj_id_raw_ptr_eligible(table, k_desc).is_some()
    {
        return None;
    }
    let k_kind = classify_key_for(table, interns, kind, k_desc)?;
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
        KeyKind::FieldlessEnum => {
            let t1_key = classify_fieldless_enum_key(table, k_desc)??;
            (t1_key, false)
        }
        KeyKind::PackedIntTuple(spec) => {
            if spec.fits_u32() {
                (Tier1KeyKind::U32, false)
            } else {
                (Tier1KeyKind::F64, false)
            }
        }
        KeyKind::ThinRawPtr { .. } => (Tier1KeyKind::U32, false),
        _ => return None,
    };
    let val = classify_tier1_val_kind(table, interns, kind, args)?;
    Some(Tier1Layout {
        key,
        val,
        key_is_bool,
    })
}

/// Determines whether a committed `u64`/`i64`-keyed collection (including proven newtypes like
/// `ClientId(u64)`) or 64-bit `(u32, u32)`/`(i32, i32)` tuple-keyed collection is eligible for
/// the split `(kl, kh)` `Uint32Array`×2 Tier-1 flat SoA hash table.
pub(crate) fn classify_tier1_i64_layout(
    table: &TypeTable,
    interns: &Interns,
    kind: NativeCollectionKind,
    map_ty: TypeId,
    host_iter_reachable: bool,
    proofs: &MapProofs,
) -> Option<(Tier1ValKind, bool)> {
    if kind == NativeCollectionKind::BTreeMap {
        return None;
    }
    if kind == NativeCollectionKind::HostHashMap && host_iter_reachable {
        return None;
    }
    let desc = table.get(map_ty)?;
    let TypeKind::Adt { args, .. } = &desc.kind else {
        return None;
    };
    let k_desc = resolve_key_desc_with_proofs(table, *args.first()?, proofs)?;
    let signed = match k_desc.kind {
        TypeKind::Integer {
            signed,
            width: IntWidth::W64,
        } => signed,
        _ => match classify_key_for(table, interns, kind, k_desc) {
            Some(KeyKind::IntPair64(_)) => false,
            _ => return None,
        },
    };
    let val = classify_tier1_val_kind(table, interns, kind, args)?;
    Some((val, signed))
}

/// Classifies an indirect, drop-free, `Freeze` composite type `ty` (struct, tuple, or fixed array)
/// whose transitive leaves are all direct immutable JS primitives, returning the exact
/// [`super::ShallowCopyPlan`] to clone a value without aliasing.
///
/// Callers MUST pair this with a MIR bitwise-copy proof from `plan::native_types` (to rule out
/// non-`Copy` structs with custom `impl Clone` side effects). Always fails closed (`None`) on
/// `needs_drop()`, `!is_freeze` (`UnsafeCell`/`Cell`/`RefCell`), unions, payload enums, `Rc`/`Vec`/
/// `String`/host boundaries, `"__proto__"` keys, or mixed 64-bit + nested indirect structs.
pub(crate) fn classify_shallow_copy_plan(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    fat_str: bool,
) -> Option<super::ShallowCopyPlan> {
    let peeled = table.peeled(ty);
    let desc = table.get(peeled)?;
    if !desc.js.is_indirect {
        return None;
    }
    let (plan, _) = classify_shallow_copy_inner(table, interns, peeled, fat_str, 0)?;
    if matches!(plan, super::ShallowCopyPlan::Leaf) {
        None
    } else {
        Some(plan)
    }
}

/// Returns `(plan, has_i64_or_u64_leaf)`.
fn classify_shallow_copy_inner(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    fat_str: bool,
    depth: u8,
) -> Option<(super::ShallowCopyPlan, bool)> {
    if depth >= 8 {
        return None;
    }
    let peeled = table.peeled(ty);
    let desc = table.get(peeled)?;
    if !desc.layout.is_sized()
        || desc.layout.needs_drop()
        || desc.layout.has_own_drop()
        || !desc.js.is_freeze
        || desc.js.crosses_transparent_union
        || !matches!(
            desc.candidate(),
            RepresentationCandidate::None | RepresentationCandidate::StructuralEqEnum
        )
        || !matches!(
            desc.boundary_kind(),
            BoundaryKind::None | BoundaryKind::Option | BoundaryKind::Result
        )
        || desc.boundary() != PinnedBoundary::None
    {
        return None;
    }
    if desc.layout.is_zst() {
        return Some((super::ShallowCopyPlan::Leaf, false));
    }
    if let TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &desc.kind
    {
        let repr = table.enum_repr(peeled)?;
        if repr.tagged_int().is_some()
            || matches!(
                repr,
                EnumRepr::Wire(WireEnumRepr::Number { .. } | WireEnumRepr::Tag { fieldless: true })
                    | EnumRepr::Specialized(
                        SpecializedEnumRepr::IntTag { fieldless: true }
                            | SpecializedEnumRepr::ZeroNicheU32 { .. }
                    )
            )
        {
            // Direct immutable primitive enum representation: verify every variant's non-ZST
            // fields are immutable leaves.
            let mut any_wide_int = false;
            for variant in variants {
                for f in &variant.fields {
                    if table.is_zst(f.ty) {
                        continue;
                    }
                    let (sub_plan, sub_wide) =
                        classify_shallow_copy_inner(table, interns, f.ty, fat_str, depth + 1)?;
                    if !matches!(sub_plan, super::ShallowCopyPlan::Leaf) {
                        return None;
                    }
                    any_wide_int |= sub_wide;
                }
            }
            return Some((super::ShallowCopyPlan::Leaf, any_wide_int));
        }
        if let EnumRepr::Specialized(SpecializedEnumRepr::SentinelNiche { some_variant, .. }) = repr
        {
            let var = variants.get(some_variant)?;
            let mut non_zst = var.fields.iter().filter(|f| !table.is_zst(f.ty));
            let payload = non_zst.next()?;
            if non_zst.next().is_some() {
                return None;
            }
            let (sub_plan, sub_wide) =
                classify_shallow_copy_inner(table, interns, payload.ty, fat_str, depth + 1)?;
            return matches!(sub_plan, super::ShallowCopyPlan::Leaf)
                .then_some((super::ShallowCopyPlan::Leaf, sub_wide));
        }
        if let EnumRepr::Specialized(SpecializedEnumRepr::NullNiche { some_variant, .. }) = repr {
            let var = variants.get(some_variant)?;
            let mut non_zst = var.fields.iter().filter(|f| !table.is_zst(f.ty));
            let payload = non_zst.next()?;
            if non_zst.next().is_some() {
                return None;
            }
            let (sub_plan, sub_wide) =
                classify_shallow_copy_inner(table, interns, payload.ty, fat_str, depth + 1)?;
            if matches!(sub_plan, super::ShallowCopyPlan::Leaf) {
                return Some((super::ShallowCopyPlan::Leaf, sub_wide));
            }
            return Some((
                super::ShallowCopyPlan::NullNiche(Box::new(sub_plan)),
                sub_wide,
            ));
        }
        if matches!(
            repr,
            EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false })
                | EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: false })
        ) {
            // Indirect flat `Copy` enum (`{ TAG, ... }`): `Object.assign({}, v)` clones every
            // variant without aliasing when every non-ZST variant field is an immutable `Leaf`
            // and no field key is `"__proto__"`.
            let mut any_wide_int = false;
            for variant in variants {
                for f in &variant.fields {
                    if table.is_zst(f.ty) {
                        continue;
                    }
                    match f.key {
                        FieldKey::Name(sym) => {
                            let name = interns.str(sym)?;
                            if name == "__proto__" || name.is_empty() {
                                return None;
                            }
                        }
                        FieldKey::Index(_) => {}
                        FieldKey::Transparent => return None,
                    }
                    let (sub_plan, sub_wide) =
                        classify_shallow_copy_inner(table, interns, f.ty, fat_str, depth + 1)?;
                    if !matches!(sub_plan, super::ShallowCopyPlan::Leaf) {
                        return None;
                    }
                    any_wide_int |= sub_wide;
                }
            }
            return Some((super::ShallowCopyPlan::FlatObjectAssign, any_wide_int));
        }
        return None;
    }
    if !desc.js.is_indirect {
        match &desc.kind {
            TypeKind::Bool | TypeKind::Char | TypeKind::Float(_) => {
                return Some((super::ShallowCopyPlan::Leaf, false));
            }
            TypeKind::Integer { width, .. } => {
                let is_wide_int = matches!(width, IntWidth::W64 | IntWidth::W128);
                return Some((super::ShallowCopyPlan::Leaf, is_wide_int));
            }
            TypeKind::Reference {
                pointee,
                mutable: false,
            } if !fat_str
                && table
                    .get(table.peeled(*pointee))
                    .is_some_and(|p| p.kind == TypeKind::Str) =>
            {
                return Some((super::ShallowCopyPlan::Leaf, false));
            }
            _ => return None,
        }
    }
    match &desc.kind {
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => {
            if fields.is_empty() || fields.len() > 24 {
                return None;
            }
            let omit_zst =
                crate::lower::js::value::can_omit_zst_struct_fields(table, interns, peeled);
            let mut out_fields = Vec::with_capacity(fields.len());
            let mut any_nested_indirect = false;
            let mut any_wide_int = false;
            let mut any_indexed_key = false;
            for f in fields {
                if table.is_zst(f.ty) {
                    if !omit_zst {
                        // Fail closed when a non-omitted ZST field exists in an indirect struct.
                        return None;
                    }
                    continue;
                }
                let key = match f.key {
                    crate::jir::types::FieldKey::Name(sym) => {
                        let name = interns.str(sym)?;
                        if name == "__proto__" || name.is_empty() {
                            return None;
                        }
                        super::ShallowFieldKey::Name(name.to_owned())
                    }
                    crate::jir::types::FieldKey::Index(i) => {
                        any_indexed_key = true;
                        super::ShallowFieldKey::Index(i)
                    }
                    crate::jir::types::FieldKey::Transparent => return None,
                };
                let (sub_plan, sub_wide) =
                    classify_shallow_copy_inner(table, interns, f.ty, fat_str, depth + 1)?;
                if !matches!(sub_plan, super::ShallowCopyPlan::Leaf) {
                    any_nested_indirect = true;
                }
                any_wide_int |= sub_wide;
                out_fields.push((key, sub_plan));
            }
            if out_fields.is_empty() {
                return None;
            }
            if any_wide_int {
                // `smi_fields` may split `i64`/`u64` fields on plain structs into `f$lo`/`f$hi`.
                // `Object.assign({}, v)` copies every own enumerable primitive property accurately
                // ONLY when there are zero nested indirect aggregates (which would alias) and no
                // `__proto__` keys (already rejected above).
                if any_nested_indirect || any_indexed_key {
                    return None;
                }
                Some((super::ShallowCopyPlan::FlatObjectAssign, true))
            } else {
                Some((super::ShallowCopyPlan::Struct(out_fields), false))
            }
        }
        TypeKind::Tuple(elems) => {
            if elems.is_empty() || elems.len() > 24 {
                return None;
            }
            let mut sub_plans = Vec::with_capacity(elems.len());
            let mut any_nested_indirect = false;
            let mut any_wide_int = false;
            for &elem_ty in elems {
                let (sub_plan, sub_wide) =
                    classify_shallow_copy_inner(table, interns, elem_ty, fat_str, depth + 1)?;
                if !matches!(sub_plan, super::ShallowCopyPlan::Leaf) {
                    any_nested_indirect = true;
                }
                any_wide_int |= sub_wide;
                sub_plans.push(sub_plan);
            }
            if !any_nested_indirect {
                Some((super::ShallowCopyPlan::ArraySlice, any_wide_int))
            } else {
                Some((super::ShallowCopyPlan::Tuple(sub_plans), any_wide_int))
            }
        }
        TypeKind::Array { element, length } => {
            if *length == 0 {
                return None;
            }
            let (elem_plan, elem_wide) =
                classify_shallow_copy_inner(table, interns, *element, fat_str, depth + 1)?;
            if matches!(elem_plan, super::ShallowCopyPlan::Leaf) {
                // Works identically across `Array`, `TypedArray`, and `i64_pair` flat `Int32Array`.
                Some((super::ShallowCopyPlan::ArraySlice, elem_wide))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Builds Phase C non-escaping `entry()` scalarization metadata for a committed `StdHashMap`,
/// `BTreeMap`, or `HostHashMap` `entry` item, returning `None` if the key/value layout falls
/// outside the zero-alloc scalarization set.
#[cfg(test)]
pub(crate) fn classify_entry_meta(
    cx: &LowerCx<'_>,
    kind: NativeCollectionKind,
    map_ty: TypeId,
    storage: MapStorage,
    cfg: MapLowerConfig,
) -> Option<MapEntryMeta> {
    classify_entry_meta_with_proofs(
        cx,
        kind,
        map_ty,
        storage,
        cfg,
        &BTreeSet::new(),
        &MapProofs::default(),
    )
}

#[derive(Clone, Copy)]
struct EntryKeyEnv {
    cfg: MapLowerConfig,
    native_string_enabled: bool,
    native_vec_enabled: bool,
    utf16_str_enabled: bool,
}

fn classify_entry_key_encoding(
    k_kind: KeyKind,
    k_desc: &TypeDescriptor,
    env: EntryKeyEnv,
) -> Option<EntryKeyEncoding> {
    match k_kind {
        KeyKind::Primitive => Some(EntryKeyEncoding::Direct {
            is_bool: k_desc.kind == TypeKind::Bool,
        }),
        KeyKind::FieldlessEnum | KeyKind::JsString => {
            Some(EntryKeyEncoding::Direct { is_bool: false })
        }
        KeyKind::PackedIntTuple(spec) => Some(EntryKeyEncoding::PackedTuple(spec)),
        KeyKind::StrRef if !env.cfg.str_repr.is_fat() => {
            Some(EntryKeyEncoding::Direct { is_bool: false })
        }
        KeyKind::RcStr
            if !env.cfg.str_repr.is_fat() && !env.cfg.preserve_key && !k_desc.js.is_indirect =>
        {
            Some(EntryKeyEncoding::Direct { is_bool: false })
        }
        KeyKind::OwnedString if env.native_string_enabled => Some(EntryKeyEncoding::NativeString),
        KeyKind::OwnedU16Vec if env.utf16_str_enabled && env.native_vec_enabled => {
            Some(EntryKeyEncoding::NativeUtf16StrVec)
        }
        KeyKind::OwnedU16Vec if env.native_vec_enabled => Some(EntryKeyEncoding::NativeVecU16),
        KeyKind::OwnedU8Vec if env.native_vec_enabled => Some(EntryKeyEncoding::NativeVecU8),
        KeyKind::U16SliceRef if env.utf16_str_enabled => {
            Some(EntryKeyEncoding::Direct { is_bool: false })
        }
        KeyKind::U16SliceRef => Some(EntryKeyEncoding::U16SliceRef),
        KeyKind::U8SliceRef => Some(EntryKeyEncoding::U8SliceRef),
        KeyKind::ObjIdRawPtr(ObjIdRawPtrMode::DirectObj) => {
            Some(EntryKeyEncoding::Direct { is_bool: false })
        }
        KeyKind::ObjIdRawPtr(ObjIdRawPtrMode::UnwrapSlotToObj) => {
            Some(EntryKeyEncoding::ObjIdUnwrapSlot)
        }
        _ => None,
    }
}

/// Returns `true` when a direct non-ZST value type `raw_v_ty` can be read/written directly through
/// a single JS scalar `$esN` local in Phase-C scalarized `EntryValLayout::UnboxedDirect` `&mut V`
/// (excluding `BigInt`/`I64Pair`/`I128Limbs` and `{ $b, $o }` slot pointers).
pub(crate) fn val_ty_supports_unboxed_mut_ref(table: &TypeTable, raw_v_ty: TypeId) -> bool {
    let peeled = table.peeled(raw_v_ty);
    let Some(desc) = table.get(peeled) else {
        return false;
    };
    if desc.js.is_indirect
        || desc.layout.is_zst()
        || crate::lower::js::value::is_slot(table, peeled)
    {
        return false;
    }
    match &desc.kind {
        TypeKind::Bool | TypeKind::Char | TypeKind::Float(_) => true,
        TypeKind::Integer { .. } => {
            matches!(
                table.int_repr(peeled),
                mires_object::jir::types::IntRepr::Number
            )
        }
        TypeKind::Adt {
            kind: AdtKind::Enum { .. },
            ..
        } => matches!(
            desc.js.shape,
            mires_object::jir::types::JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag {
                fieldless: true
            })
        ),
        _ => false,
    }
}

fn resolve_key_kind_for_audit<'a>(
    table: &'a TypeTable,
    interns: &Interns,
    kind: NativeCollectionKind,
    map_ty: TypeId,
    committed_rcfree: &BTreeSet<TypeId>,
    proofs: &MapProofs,
) -> Option<(&'a TypeDescriptor, KeyKind)> {
    let desc = table.get(map_ty)?;
    let TypeKind::Adt { args, .. } = &desc.kind else {
        return None;
    };
    let &k_ty = args.first()?;
    let k_outer_desc = table.get(k_ty)?;
    if let Some(nt) = proofs.newtype_key.as_ref().filter(|nt| nt.outer_ty == k_ty) {
        let verified = classify_newtype_key_shape(table, interns, kind, k_ty)?;
        if verified != *nt {
            return None;
        }
        let inner_desc = table.get(nt.inner_ty)?;
        let inner_kind = classify_key_with_rcfree(table, inner_desc, committed_rcfree)?;
        Some((inner_desc, inner_kind))
    } else {
        let mut k_kind = classify_key_for(table, interns, kind, k_outer_desc)?;
        if let Some(mode) = proofs.obj_id_raw_ptr {
            if matches!(k_kind, KeyKind::ThinRawPtr { .. })
                && matches!(
                    kind,
                    NativeCollectionKind::StdHashMap | NativeCollectionKind::StdHashSet
                )
                && ty_is_obj_id_raw_ptr_eligible(table, k_outer_desc).is_some()
            {
                k_kind = KeyKind::ObjIdRawPtr(mode);
            }
        }
        Some((k_outer_desc, k_kind))
    }
}

/// Returns `true` when `map_ty`'s key/config/proofs are supported by Phase-C zero-alloc
/// `HashMap::entry` scalarization (`classify_entry_meta_with_proofs`) under `UnboxedDirect`,
/// preventing fallback to `Object.defineProperty` accessor objects.
#[expect(
    clippy::too_many_arguments,
    reason = "pure key/config predicate mirroring classify_entry_meta_with_proofs without constructing a full LowerCx"
)]
pub(crate) fn entry_unboxed_scalarization_supported(
    table: &TypeTable,
    interns: &Interns,
    kind: NativeCollectionKind,
    map_ty: TypeId,
    cfg: MapLowerConfig,
    native_string_enabled: bool,
    native_vec_enabled: bool,
    utf16_str_enabled: bool,
    committed_rcfree: &BTreeSet<TypeId>,
    proofs: &MapProofs,
) -> bool {
    if !matches!(
        kind,
        NativeCollectionKind::StdHashMap | NativeCollectionKind::HostHashMap
    ) || cfg.preserve_key
        || proofs
            .newtype_key
            .as_ref()
            .is_some_and(|nt| nt.wrapper_prop.is_some())
    {
        return false;
    }
    let Some((k_desc, k_kind)) =
        resolve_key_kind_for_audit(table, interns, kind, map_ty, committed_rcfree, proofs)
    else {
        return false;
    };
    classify_entry_key_encoding(
        k_kind,
        k_desc,
        EntryKeyEnv {
            cfg,
            native_string_enabled,
            native_vec_enabled,
            utf16_str_enabled,
        },
    )
    .is_some()
}

/// Returns `true` when `map_ty`'s `MapOp::GetMut` lifts to SSA `OpKind::NativeMap` (so
/// `opt::native_map_fold` can fold local `SlotReadRef` without falling back to
/// `Object.defineProperty` accessor objects).
pub(crate) fn get_mut_unboxed_ssa_supported(
    table: &TypeTable,
    interns: &Interns,
    kind: NativeCollectionKind,
    map_ty: TypeId,
    cfg: MapLowerConfig,
    committed_rcfree: &BTreeSet<TypeId>,
    proofs: &MapProofs,
) -> bool {
    if !matches!(
        kind,
        NativeCollectionKind::StdHashMap
            | NativeCollectionKind::HostHashMap
            | NativeCollectionKind::BTreeMap
    ) || cfg.preserve_key
        || proofs
            .newtype_key
            .as_ref()
            .is_some_and(|nt| nt.wrapper_prop.is_some())
    {
        return false;
    }
    let Some((_, k_kind)) =
        resolve_key_kind_for_audit(table, interns, kind, map_ty, committed_rcfree, proofs)
    else {
        return false;
    };
    !matches!(
        k_kind,
        KeyKind::StrPair { .. }
            | KeyKind::IntPair64(_)
            | KeyKind::CowStr
            | KeyKind::SimpleTaggedEnum
            | KeyKind::ThinRawPtr { .. }
            | KeyKind::ObjIdRawPtr(ObjIdRawPtrMode::UnwrapSlotToObj)
    )
}

pub(crate) fn classify_entry_meta_with_proofs(
    cx: &LowerCx<'_>,
    kind: NativeCollectionKind,
    map_ty: TypeId,
    storage: MapStorage,
    cfg: MapLowerConfig,
    committed_rcfree: &BTreeSet<TypeId>,
    proofs: &MapProofs,
) -> Option<MapEntryMeta> {
    if !matches!(
        kind,
        NativeCollectionKind::StdHashMap
            | NativeCollectionKind::BTreeMap
            | NativeCollectionKind::HostHashMap
    ) {
        return None;
    }
    if kind == NativeCollectionKind::HostHashMap && cfg.preserve_key {
        return None;
    }
    if matches!(
        storage,
        MapStorage::Tier1I64 { .. } | MapStorage::NestedStrMap { .. }
    ) {
        return None;
    }
    if proofs
        .newtype_key
        .as_ref()
        .is_some_and(|nt| nt.wrapper_prop.is_some())
    {
        return None;
    }
    let validated =
        validate_collection_desc_with_proofs(cx, kind, map_ty, committed_rcfree, proofs).ok()?;
    let (raw_v_ty, v_desc) = validated.val?;
    let is_unboxed_direct = storage.js_map_value_mode().is_unboxed()
        && !v_desc.layout.is_zst()
        && !v_desc.js.is_indirect;
    if is_unboxed_direct
        && (kind == NativeCollectionKind::BTreeMap
            || cfg.preserve_key
            || storage.tier1_layout().is_some()
            || !value_is_provably_non_undefined(cx.table, raw_v_ty, cx.str_repr))
    {
        return None;
    }
    let (occ_variant, _, _, vac_variant, _, _) =
        super::key_layout::entry_enum_layout(cx, cx.sig.result).ok()?;
    let key_encoding = classify_entry_key_encoding(
        validated.k_kind,
        validated.k_desc,
        EntryKeyEnv {
            cfg: MapLowerConfig {
                str_repr: cx.str_repr,
                preserve_key: cfg.preserve_key,
            },
            native_string_enabled: cx.native_string_enabled,
            native_vec_enabled: cx.native_vec_enabled,
            utf16_str_enabled: cx.utf16_str_enabled,
        },
    )?;
    let val_layout = if v_desc.layout.is_zst() {
        EntryValLayout::Zst {
            align: v_desc.layout.align().unwrap_or(1).max(1),
        }
    } else if v_desc.js.is_indirect {
        EntryValLayout::Indirect
    } else if is_unboxed_direct {
        EntryValLayout::UnboxedDirect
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
        adaptive_str: storage.is_adaptive_str(),
    })
}

pub(super) struct ValidatedCollection<'a> {
    /// Leaf key descriptor (for proven newtypes, this is the inner leaf key descriptor).
    pub(super) k_desc: &'a TypeDescriptor,
    /// Outer key descriptor (differs from `k_desc` only for proven newtype keys).
    pub(super) k_outer_desc: &'a TypeDescriptor,
    /// Proven newtype wrapper metadata (`None` for ordinary non-newtype keys).
    pub(super) newtype: Option<NewtypeKeyLayout>,
    pub(super) k_kind: KeyKind,
    /// Raw (unpeeled) value `TypeId` and peeled value descriptor (`None` for `StdHashSet`).
    pub(super) val: Option<(TypeId, &'a TypeDescriptor)>,
    /// True when dropping `V` has no custom destructor anywhere inside it (always true for sets).
    pub(super) trivially_nonthrowing_drop: bool,
    /// True when `OwnedString` keys stored in a `NativeString` `StdHashSet` have unobserved
    /// `String::capacity` (and unobserved `&String` identity when `SetIter` is live).
    pub(super) string_key_cap_unobserved: bool,
}

impl ValidatedCollection<'_> {
    /// Peeled `TypeId` expected in Rust signatures (`Option<&K>`, `Option<K>`, `Option<(&K, &V)>`).
    #[inline]
    pub(super) fn k_sig_ty(&self, table: &TypeTable) -> TypeId {
        table.peeled(self.k_outer_desc.id)
    }

    /// Property name when `K` is a non-transparent indirect newtype struct `{ [prop]: inner }`.
    #[inline]
    pub(super) fn newtype_wrapper_prop(&self) -> Option<&str> {
        self.newtype
            .as_ref()
            .and_then(|nt| nt.wrapper_prop.as_deref())
    }
}

pub(super) fn validate_collection_desc<'a>(
    cx: &LowerCx<'a>,
    kind: NativeCollectionKind,
    map_ty: TypeId,
) -> Result<ValidatedCollection<'a>, SemanticDecline> {
    validate_collection_desc_with_proofs(cx, kind, map_ty, &BTreeSet::new(), &MapProofs::default())
}

pub(super) fn validate_collection_desc_with_proofs<'a>(
    cx: &LowerCx<'a>,
    kind: NativeCollectionKind,
    map_ty: TypeId,
    committed_rcfree: &BTreeSet<TypeId>,
    proofs: &MapProofs,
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
                || (!proofs.pure_custom_hasher
                    && !is_supported_hasher_ty(cx.table, cx.interns, def.crate_id, args[2]))
            {
                return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
            }
        }
        NativeCollectionKind::StdHashSet => {
            if map_desc.boundary_kind() != BoundaryKind::StdHashSet
                || args.len() != 2
                || (!proofs.pure_custom_hasher
                    && !is_supported_hasher_ty(cx.table, cx.interns, def.crate_id, args[1]))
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
    // Never silently peel `k_ty`: newtype wrappers over primitives (e.g. `Droppable(usize)` or
    // `Reverse<u32>`) can have custom `Drop`, `Eq`, `Hash`, or `Ord` semantics. Only peel when
    // `plan::native_types::audit` attached a verified `NewtypeKeyLayout` proof for `k_ty`.
    let k_outer_desc = type_get(cx.table, k_ty)?;
    let (k_desc, newtype, k_kind) = if let Some(nt) =
        proofs.newtype_key.as_ref().filter(|nt| nt.outer_ty == k_ty)
    {
        let verified_shape = classify_newtype_key_shape(cx.table, cx.interns, kind, k_ty)
            .ok_or(SemanticDecline::WrongArgumentType(1))?;
        if verified_shape != *nt {
            return Err(SemanticDecline::WrongArgumentType(1));
        }
        let inner_desc = type_get(cx.table, nt.inner_ty)?;
        let Some(inner_kind) = classify_key_with_rcfree(cx.table, inner_desc, committed_rcfree)
        else {
            return Err(SemanticDecline::WrongArgumentType(1));
        };
        (inner_desc, Some(nt.clone()), inner_kind)
    } else {
        let Some(mut k_kind) = classify_key_for(cx.table, cx.interns, kind, k_outer_desc) else {
            return Err(SemanticDecline::WrongArgumentType(1));
        };
        if let Some(mode) = proofs.obj_id_raw_ptr {
            if matches!(k_kind, KeyKind::ThinRawPtr { .. })
                && matches!(
                    kind,
                    NativeCollectionKind::StdHashMap | NativeCollectionKind::StdHashSet
                )
                && ty_is_obj_id_raw_ptr_eligible(cx.table, k_outer_desc).is_some()
            {
                k_kind = KeyKind::ObjIdRawPtr(mode);
            }
        }
        (k_outer_desc, None, k_kind)
    };
    if kind == NativeCollectionKind::StdHashSet {
        return Ok(ValidatedCollection {
            k_desc,
            k_outer_desc,
            newtype,
            k_kind,
            val: None,
            trivially_nonthrowing_drop: true,
            string_key_cap_unobserved: proofs.string_key_cap_unobserved,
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
        k_outer_desc,
        newtype,
        k_kind,
        val: Some((raw_v_ty, v_desc)),
        trivially_nonthrowing_drop: drop_ty.is_none() && cx.element_glue.is_none(),
        string_key_cap_unobserved: false,
    })
}

pub(super) fn collection_ty_from_sig(
    cx: &LowerCx<'_>,
    op: MapOp,
) -> Result<(TypeId, Option<bool>), SemanticDecline> {
    let raw = match op {
        MapOp::New
        | MapOp::WithCapacity
        | MapOp::WithHasher
        | MapOp::WithCapacityAndHasher
        | MapOp::FromIter => cx.sig.result,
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
    let (target, recv_mut) = match raw_desc.kind {
        TypeKind::Reference { pointee, mutable } => (pointee, Some(mutable)),
        _ => (raw, None),
    };
    if op == MapOp::Drop && matches!(cx.semantic, BodySemantic::DropGlue { .. }) {
        if let Some((_, map_ty)) = drop_glue_collection_kind_of(cx.table, target) {
            return Ok((map_ty, recv_mut));
        }
    }
    Ok((target, recv_mut))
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

#[cfg(test)]
mod w9b_tests {
    use super::*;
    use crate::jir::semantic::{AbiSignature, DefinitionId, Signature};
    use crate::jir::types::{
        EnumMeta, FieldDescriptor, IntFacts, JsFacts, JsShape, LayoutFacts, StructBoundaryKind,
        StructCandidate, StructMeta, VariantDescriptor,
    };
    use crate::lower::semantic_ops::map::{EntryKeyEncoding, EntryValLayout, JsMapValueMode};
    use mires_object::index_vec::IndexVec;

    fn mk_desc(id: u128, kind: TypeKind, size: u64, is_indirect: bool) -> TypeDescriptor {
        let tid = TypeId(id);
        let shape = match kind {
            TypeKind::Integer { signed, width } => JsShape::Int(IntFacts { signed, width }),
            _ => JsShape::Plain,
        };
        let mut js = JsFacts::plain(tid);
        js.is_indirect = is_indirect;
        js.needs_clone = is_indirect;
        js.shape = shape;
        TypeDescriptor {
            id: tid,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.max(1)).unwrap()),
            js,
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "builds HostHashMap<u32, u32> and HostHashMap<String, IndirectVal> Entry type descriptors and checks positive + fail-closed cases"
    )]
    fn classify_entry_meta_admits_host_hash_map_and_fails_closed() {
        let mut interns = Interns::new();
        let s_occ = interns.intern_str("Occupied");
        let s_vac = interns.intern_str("Vacant");
        let s_f0 = interns.intern_str("_0");
        let s_val = interns.intern_str("Val");
        let s_hm = interns.intern_str("HostHashMap");
        let s_str = interns.intern_str("String");
        let s_occ_st = interns.intern_str("OccupiedEntry");
        let s_vac_st = interns.intern_str("VacantEntry");

        let u32_ty = TypeId(1);
        let str_ty = TypeId(2);
        let indirect_val_ty = TypeId(3);
        let hm_u32_ty = TypeId(4);
        let hm_str_ty = TypeId(5);
        let occ_ty = TypeId(6);
        let vac_ty = TypeId(7);
        let entry_ty = TypeId(8);
        let hm_u32_ref = TypeId(9);
        let hm_str_ref = TypeId(10);

        interns.types.insert(mk_desc(
            1,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        let mut str_desc = mk_desc(
            2,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 10,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_str,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::String,
                        ..StructMeta::default()
                    },
                },
            },
            12,
            true,
        );
        str_desc.js.needs_clone = true;
        interns.types.insert(str_desc);
        interns.types.insert(mk_desc(
            3,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 11,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_val,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: u32_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            4,
            true,
        ));

        for (id, k_ty, v_ty) in [(4u128, u32_ty, u32_ty), (5, str_ty, indirect_val_ty)] {
            let mut hm_desc = mk_desc(
                id,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 20,
                    },
                    args: vec![k_ty, v_ty],
                    abi: NominalAbi::Transparent,
                    boundary: PinnedBoundary::Host,
                    kind: AdtKind::Struct {
                        name: s_hm,
                        fields: IndexVec::new(),
                        meta: StructMeta {
                            boundary_kind: StructBoundaryKind::HostHashMap,
                            ..StructMeta::default()
                        },
                    },
                },
                4,
                true,
            );
            hm_desc.js.is_indirect = true;
            interns.types.insert(hm_desc);
        }
        for (id, name, hash) in [(6u128, s_occ_st, 30u64), (7, s_vac_st, 31)] {
            interns.types.insert(mk_desc(
                id,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: hash,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name,
                        fields: IndexVec::new(),
                        meta: StructMeta::default(),
                    },
                },
                8,
                true,
            ));
        }
        let mut entry_desc = mk_desc(
            8,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 32,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_occ,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: occ_ty,
                                offset: 0,
                            }]),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_vac,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: vac_ty,
                                offset: 0,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: mires_object::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            12,
            true,
        );
        entry_desc.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        interns.types.insert(entry_desc);
        for (id, pointee) in [(9u128, hm_u32_ty), (10, hm_str_ty)] {
            let mut r = mk_desc(
                id,
                TypeKind::Reference {
                    pointee,
                    mutable: true,
                },
                4,
                false,
            );
            r.js.shape = JsShape::Pointer(crate::jir::types::PointerForm::Slot);
            interns.types.insert(r);
        }

        // 1. Positive: `HostHashMap<u32, u32>` with BoxedSlot -> Direct key & Direct val.
        let sig_u32 = Signature {
            arguments: vec![hm_u32_ref, u32_ty],
            result: entry_ty,
            abi: AbiSignature::default(),
        };
        let cx_u32 = LowerCx {
            semantic: BodySemantic::Ordinary,
            sig: &sig_u32,
            table: &interns.types,
            interns: &interns,
            element_glue: None,
            native_string_enabled: false,
            native_vec_enabled: false,
            str_repr: crate::lower::StrWireRepr::Bytes,
            utf16_str_enabled: false,
        };
        let meta_u32 = classify_entry_meta(
            &cx_u32,
            NativeCollectionKind::HostHashMap,
            hm_u32_ty,
            MapStorage::JsMap {
                values: JsMapValueMode::BoxedSlot,
                iter: super::super::JsMapIterMode::Live,
            },
            MapLowerConfig::default(),
        )
        .expect("HostHashMap<u32, u32> entry must classify");
        assert_eq!(
            meta_u32.key_encoding,
            EntryKeyEncoding::Direct { is_bool: false }
        );
        assert_eq!(meta_u32.val_layout, EntryValLayout::Direct);
        assert!(!meta_u32.preserve_key);

        // 2. Positive: `HostHashMap<String, IndirectVal>` with `native_string_enabled` + `UnboxedDirect`.
        let sig_str = Signature {
            arguments: vec![hm_str_ref, str_ty],
            result: entry_ty,
            abi: AbiSignature::default(),
        };
        let cx_str = LowerCx {
            semantic: BodySemantic::Ordinary,
            sig: &sig_str,
            table: &interns.types,
            interns: &interns,
            element_glue: None,
            native_string_enabled: true,
            native_vec_enabled: false,
            str_repr: crate::lower::StrWireRepr::Bytes,
            utf16_str_enabled: false,
        };
        let meta_str = classify_entry_meta(
            &cx_str,
            NativeCollectionKind::HostHashMap,
            hm_str_ty,
            MapStorage::JsMap {
                values: JsMapValueMode::UnboxedDirect,
                iter: super::super::JsMapIterMode::Live,
            },
            MapLowerConfig::default(),
        )
        .expect("HostHashMap<String, IndirectVal> entry must classify");
        assert_eq!(meta_str.key_encoding, EntryKeyEncoding::NativeString);
        assert_eq!(meta_str.val_layout, EntryValLayout::Indirect);

        // 3. Fail closed: `HostHashMap` rejects `preserve_key: true`.
        assert!(
            classify_entry_meta(
                &cx_str,
                NativeCollectionKind::HostHashMap,
                hm_str_ty,
                MapStorage::JsMap {
                    values: JsMapValueMode::BoxedSlot,
                    iter: super::super::JsMapIterMode::Live,
                },
                MapLowerConfig {
                    preserve_key: true,
                    ..MapLowerConfig::default()
                },
            )
            .is_none(),
            "HostHashMap entry must fail closed when preserve_key is true"
        );

        // 4. Positive: `UnboxedDirect` on direct provably-non-undefined primitive `V` (`u32`)
        //    classifies as `EntryValLayout::UnboxedDirect` for Phase-C scalarization (zero
        //    `Object.defineProperty`), while `BTreeMap` and `preserve_key` still fail closed.
        let unboxed_meta = classify_entry_meta(
            &cx_u32,
            NativeCollectionKind::HostHashMap,
            hm_u32_ty,
            MapStorage::JsMap {
                values: JsMapValueMode::UnboxedDirect,
                iter: super::super::JsMapIterMode::Live,
            },
            MapLowerConfig::default(),
        )
        .expect("UnboxedDirect on provably-non-undefined direct primitive V must classify");
        assert_eq!(unboxed_meta.val_layout, EntryValLayout::UnboxedDirect);
        assert!(
            classify_entry_meta(
                &cx_u32,
                NativeCollectionKind::HostHashMap,
                hm_u32_ty,
                MapStorage::JsMap {
                    values: JsMapValueMode::UnboxedDirect,
                    iter: super::super::JsMapIterMode::Live,
                },
                MapLowerConfig {
                    preserve_key: true,
                    ..MapLowerConfig::default()
                },
            )
            .is_none(),
            "UnboxedDirect with preserve_key must fail closed in classify_entry_meta"
        );

        // 4b. Transparent newtype struct with `FieldKey::Transparent` (e.g. `core::mem::Discriminant<T>`)
        //     must classify as a wrapper-free newtype key shape!
        let s_disc = interns.intern_str("Discriminant");
        let disc_ty = TypeId(15);
        let mut disc_desc = mk_desc(
            15,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 99,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_disc,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: u32_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            4,
            false,
        );
        disc_desc.js.transparent = Some(mires_object::jir::types::TransparentField {
            field: mires_object::jir::types::FieldIdx(0),
            ty: u32_ty,
        });
        disc_desc.js.peeled = u32_ty;
        interns.types.insert(disc_desc);
        assert_eq!(
            classify_newtype_key_shape(
                &interns.types,
                &interns,
                NativeCollectionKind::StdHashMap,
                disc_ty,
            ),
            Some(NewtypeKeyLayout {
                outer_ty: disc_ty,
                inner_ty: u32_ty,
                wrapper_prop: None,
            }),
            "FieldKey::Transparent single-field newtype (core::mem::Discriminant) must classify"
        );

        // 5. Positive: `StdHashMap<*const IndirectVal, IndirectVal>` with `ObjIdRawPtrMode`.
        let s_rs = interns.intern_str("RandomState");
        let ptr_val_ty = TypeId(11);
        let std_hm_ptr_ty = TypeId(12);
        let std_hm_ptr_ref = TypeId(13);
        let rs_ty = TypeId(14);
        let mut ptr_val_desc = mk_desc(
            11,
            TypeKind::RawPointer {
                pointee: indirect_val_ty,
                mutable: false,
            },
            4,
            false,
        );
        ptr_val_desc.js.shape = JsShape::Pointer(crate::jir::types::PointerForm::Slot);
        interns.types.insert(ptr_val_desc);
        interns.types.insert(mk_desc(
            14,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 22,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rs,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            16,
            true,
        ));
        interns.types.insert(mk_desc(
            12,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 21,
                },
                args: vec![ptr_val_ty, indirect_val_ty, rs_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_hm,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::StdHashMap,
                        ..StructMeta::default()
                    },
                },
            },
            8,
            true,
        ));
        let mut std_hm_ptr_ref_desc = mk_desc(
            13,
            TypeKind::Reference {
                pointee: std_hm_ptr_ty,
                mutable: true,
            },
            4,
            false,
        );
        std_hm_ptr_ref_desc.js.shape = JsShape::Pointer(crate::jir::types::PointerForm::Slot);
        interns.types.insert(std_hm_ptr_ref_desc);
        let sig_ptr = Signature {
            arguments: vec![std_hm_ptr_ref, ptr_val_ty],
            result: entry_ty,
            abi: AbiSignature::default(),
        };
        let cx_ptr = LowerCx {
            semantic: BodySemantic::Ordinary,
            sig: &sig_ptr,
            table: &interns.types,
            interns: &interns,
            element_glue: None,
            native_string_enabled: false,
            native_vec_enabled: false,
            str_repr: crate::lower::StrWireRepr::Bytes,
            utf16_str_enabled: false,
        };
        let meta_unwrap = classify_entry_meta_with_proofs(
            &cx_ptr,
            NativeCollectionKind::StdHashMap,
            std_hm_ptr_ty,
            MapStorage::JsMap {
                values: JsMapValueMode::UnboxedDirect,
                iter: super::super::JsMapIterMode::Live,
            },
            MapLowerConfig::default(),
            &BTreeSet::new(),
            &MapProofs {
                obj_id_raw_ptr: Some(ObjIdRawPtrMode::UnwrapSlotToObj),
                ..MapProofs::default()
            },
        )
        .expect(
            "StdHashMap<*const IndirectVal, IndirectVal> entry with UnwrapSlotToObj must classify",
        );
        assert_eq!(meta_unwrap.key_encoding, EntryKeyEncoding::ObjIdUnwrapSlot);

        let meta_direct = classify_entry_meta_with_proofs(
            &cx_ptr,
            NativeCollectionKind::StdHashMap,
            std_hm_ptr_ty,
            MapStorage::JsMap {
                values: JsMapValueMode::UnboxedDirect,
                iter: super::super::JsMapIterMode::Live,
            },
            MapLowerConfig::default(),
            &BTreeSet::new(),
            &MapProofs {
                obj_id_raw_ptr: Some(ObjIdRawPtrMode::DirectObj),
                ..MapProofs::default()
            },
        )
        .expect("StdHashMap<*const IndirectVal, IndirectVal> entry with DirectObj must classify");
        assert_eq!(
            meta_direct.key_encoding,
            EntryKeyEncoding::Direct { is_bool: false }
        );
    }
}
