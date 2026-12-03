//! Native JS `Map` / `Set` collection emitters for order-unobserved `BTreeMap<K, V, Global>`,
//! `std::collections::HashMap<K, V, RandomState>`, `std::collections::HashSet<T, RandomState>`,
//! and `mires_js::collections::HashMap<K, V>`.
//!
//! Direct (non-indirect) values `V` are stored inside a 1-element slot array `[v]` when `get_mut`
//! is reachable or `get` reference identity may be observed, so `get` / `get_mut` can return
//! `{ $b: box, $o: 0 }` with stable address identity and in-place mutability. When `get_mut` is
//! unreachable, `get` reference identity is unobserved, and `V` is provably never JS `undefined`,
//! `V` is stored directly (unboxed) in the JS `Map` with zero `[v]` array allocations.

use std::collections::BTreeSet;

use crate::item::JsName;
use crate::jir::interns::Interns;
use crate::jir::repr::Carrier;
use crate::jir::semantic::{BodySemantic, StandardOperation};
use crate::jir::types::{
    AllocatorIdentity, BoundaryKind, EnumRepr, FieldKey, NominalAbi, NominalForm, PinnedBoundary,
    RepresentationCandidate, TypeDescriptor, TypeId, TypeKind, TypeTable,
};
use crate::jsast::{self, BinOp, Expr, Stmt};
use crate::ptr;

use super::{slot_type, type_get, unsigned_bits, LowerCx, SemanticDecline, SignatureSlot};

/// Upper bound on 32-bit `HashMap` / `HashSet` item counts whose table capacity (`items * 4 / 3 + 1`
/// rounded up to a power of two) fits within `isize::MAX`.
const HASH_MAX_ITEMS_32: f64 = 0x2fff_ffffu32 as f64;

/// Which standard or host collection family a native JS `Map`/`Set` lowering targets.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum NativeCollectionKind {
    /// `alloc::collections::BTreeMap<K, V, Global>` -> JS `Map`.
    BTreeMap,
    /// `std::collections::HashMap<K, V, RandomState>` -> JS `Map`.
    StdHashMap,
    /// `std::collections::HashSet<T, RandomState>` -> JS `Set`.
    StdHashSet,
    /// `mires_js::collections::HashMap<K, V>` -> JS `Map` (without `MapEntry<V>` boxing).
    HostHashMap,
}

/// Canonical collection operations lowered to JS `Map` / `Set`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum MapOp {
    New,
    WithCapacity,
    Len,
    IsEmpty,
    Clear,
    ContainsKey,
    Get,
    GetMut,
    Insert,
    Remove,
    Reserve,
    ShrinkToFit,
    ShrinkTo,
    Drop,
}

/// Per-collection lowering policy selected by `plan::native_types`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct MapRewriteOpts {
    /// Store direct non-`undefined` values unboxed in JS `Map` instead of `[v]` slot arrays.
    /// Caller must prove `get_mut` is unreachable and `get` reference identity is unobserved.
    pub unboxed_values: bool,
}

/// Replacement body produced for a native JS `Map` / `Set` method.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct CollectionRewrite {
    pub parameters: Vec<String>,
    pub statements: Vec<Stmt>,
    pub runtime_helpers: BTreeSet<&'static str>,
    pub item_references: BTreeSet<JsName>,
}

fn receiver() -> Expr {
    jsast::id("$native0")
}

/// Extracts the JS `Map` / `Set` receiver expression and reports whether it is already a plain
/// identifier (`$native0`) or requires a slot dereference (`$native0.$b[$native0.$o]`, e.g. for
/// `&mires_js::HashMap` which is direct/transparent).
fn receiver_access(cx: &LowerCx<'_>) -> Result<(Expr, bool), SemanticDecline> {
    let arg0_ty = slot_type(cx.sig, SignatureSlot::Argument(0))?;
    if crate::lower::js::value::is_slot(cx.table, arg0_ty) {
        Ok((
            jsast::index(
                jsast::member(jsast::id("$native0"), rcgjs_object::ptr::BUF),
                jsast::member(jsast::id("$native0"), rcgjs_object::ptr::OFF),
            ),
            false,
        ))
    } else {
        Ok((receiver(), true))
    }
}

/// Classifies `ty` (after transparent peeling) as one of the native JS `Map`/`Set` families.
pub(crate) fn collection_kind_of(
    table: &TypeTable,
    ty: TypeId,
) -> Option<(NativeCollectionKind, TypeId)> {
    // Check unpeeled first because `mires_js::HashMap` is `#[repr(transparent)]` over `RawMap`.
    if let Some(raw_desc) = table.get(ty) {
        if raw_desc.meta.boundary_kind == BoundaryKind::HostHashMap {
            return Some((NativeCollectionKind::HostHashMap, ty));
        }
    }
    let peeled = table.peeled(ty);
    let desc = table.get(peeled)?;
    if desc.meta.candidate == RepresentationCandidate::BTreeMap {
        Some((NativeCollectionKind::BTreeMap, peeled))
    } else if desc.meta.boundary_kind == BoundaryKind::StdHashMap {
        Some((NativeCollectionKind::StdHashMap, peeled))
    } else if desc.meta.boundary_kind == BoundaryKind::StdHashSet {
        Some((NativeCollectionKind::StdHashSet, peeled))
    } else if desc.meta.boundary_kind == BoundaryKind::HostHashMap {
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
    if !desc.layout.sized || desc.layout.needs_drop {
        return false;
    }
    let TypeKind::Adt {
        def,
        form: NominalForm::Struct,
        args,
        variants,
        ..
    } = &desc.kind
    else {
        return false;
    };
    if def.crate_id != map_crate_id || !args.is_empty() {
        return false;
    }
    let [variant] = variants.as_slice() else {
        return false;
    };
    interns.str(variant.name) == Some("RandomState")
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
    if !raw_desc.layout.sized || raw_desc.layout.zst || raw_desc.js.crosses_transparent_union {
        return false;
    }
    if matches!(
        raw_desc.kind,
        TypeKind::Adt {
            form: NominalForm::Union,
            ..
        }
    ) {
        return false;
    }
    let peeled = table.peeled(raw_ty);
    let Some(desc) = table.get(peeled) else {
        return false;
    };
    if !desc.layout.sized || desc.layout.zst || desc.js.transparent.is_some() {
        return false;
    }
    match desc.kind {
        TypeKind::Bool | TypeKind::Char | TypeKind::Integer { .. } | TypeKind::Float { .. } => true,
        TypeKind::Reference {
            pointee,
            mutable: false,
        } => table
            .get(table.peeled(pointee))
            .is_some_and(|p| p.kind == TypeKind::Str),
        TypeKind::Adt {
            form: NominalForm::Enum,
            ..
        } => matches!(
            desc.js.enum_repr,
            Some(
                EnumRepr::Number { .. }
                    | EnumRepr::Tag { fieldless: true }
                    | EnumRepr::IntTag { fieldless: true }
            )
        ),
        _ => false,
    }
}

/// True when dropping `raw_ty` has no user-defined `Drop` side effects under the global allocator.
/// Extends `drop::element_drop_is_trivially_nonthrowing` to recognize standard `HashMap`/`HashSet`
/// (with default `RandomState`) and `mires_js::HashMap`/`HashSet`, and checks unpeeled transparent
/// wrappers so a `#[repr(transparent)]` newtype with `impl Drop` is never misclassified.
pub(crate) fn value_drop_is_trivially_nonthrowing(
    table: &TypeTable,
    interns: &Interns,
    raw_ty: TypeId,
) -> bool {
    let mut visited = BTreeSet::new();
    value_drop_is_trivially_nonthrowing_inner(table, interns, raw_ty, &mut visited)
}

fn value_drop_is_trivially_nonthrowing_inner(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    visited: &mut BTreeSet<TypeId>,
) -> bool {
    if !visited.insert(ty) {
        return true;
    }
    let Some(desc) = table.get(ty) else {
        return false;
    };
    if !desc.layout.needs_drop {
        return true;
    }
    if desc.layout.has_own_drop {
        match &desc.kind {
            TypeKind::Adt { def, args, .. } => {
                if desc.meta.allocator == AllocatorIdentity::Global {
                    match desc.meta.candidate {
                        RepresentationCandidate::String => return true,
                        RepresentationCandidate::Vec | RepresentationCandidate::Box => {
                            return args.first().is_some_and(|inner| {
                                value_drop_is_trivially_nonthrowing_inner(
                                    table, interns, *inner, visited,
                                )
                            });
                        }
                        RepresentationCandidate::BTreeMap => {
                            return args.first().is_some_and(|k| {
                                value_drop_is_trivially_nonthrowing_inner(
                                    table, interns, *k, visited,
                                )
                            }) && args.get(1).is_some_and(|v| {
                                value_drop_is_trivially_nonthrowing_inner(
                                    table, interns, *v, visited,
                                )
                            });
                        }
                        RepresentationCandidate::None => {}
                    }
                }
                match desc.meta.boundary_kind {
                    BoundaryKind::StdHashMap if args.len() == 3 => {
                        return is_default_random_state(table, interns, def.crate_id, args[2])
                            && value_drop_is_trivially_nonthrowing_inner(
                                table, interns, args[0], visited,
                            )
                            && value_drop_is_trivially_nonthrowing_inner(
                                table, interns, args[1], visited,
                            );
                    }
                    BoundaryKind::StdHashSet if args.len() == 2 => {
                        return is_default_random_state(table, interns, def.crate_id, args[1])
                            && value_drop_is_trivially_nonthrowing_inner(
                                table, interns, args[0], visited,
                            );
                    }
                    BoundaryKind::HostHashMap if args.len() == 2 => {
                        return value_drop_is_trivially_nonthrowing_inner(
                            table, interns, args[0], visited,
                        ) && value_drop_is_trivially_nonthrowing_inner(
                            table, interns, args[1], visited,
                        );
                    }
                    BoundaryKind::HostHashSet if args.len() == 1 => {
                        return value_drop_is_trivially_nonthrowing_inner(
                            table, interns, args[0], visited,
                        );
                    }
                    _ => return false,
                }
            }
            _ => return false,
        }
    }
    if let Some(inner) = desc.js.transparent {
        return value_drop_is_trivially_nonthrowing_inner(table, interns, inner.ty, visited);
    }
    match &desc.kind {
        TypeKind::Tuple(fields) => fields.iter().all(|field| {
            value_drop_is_trivially_nonthrowing_inner(table, interns, *field, visited)
        }),
        TypeKind::Array { element, .. } | TypeKind::Slice(element) => {
            value_drop_is_trivially_nonthrowing_inner(table, interns, *element, visited)
        }
        TypeKind::Adt {
            form: NominalForm::Struct | NominalForm::Enum,
            variants,
            ..
        } => variants.iter().all(|variant| {
            variant.fields.iter().all(|field| {
                value_drop_is_trivially_nonthrowing_inner(table, interns, field.ty, visited)
            })
        }),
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
    if value_drop_is_trivially_nonthrowing(table, interns, raw_v_ty) {
        return Ok(None);
    }
    match kind {
        // `BTreeMap` drops entries in sorted key order; custom `Drop` impls can observe that order.
        NativeCollectionKind::BTreeMap => Err(SemanticDecline::ElementHasOwnDrop),
        // `StdHashMap<K, V, RandomState>` has unspecified drop order; `HostHashMap` drops in JS
        // `Map` insertion order, matching `Array.from(map.values())`.
        NativeCollectionKind::StdHashMap | NativeCollectionKind::HostHashMap => Ok(Some(raw_v_ty)),
        NativeCollectionKind::StdHashSet => Ok(None),
    }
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
    /// `&str` key (plain JS string in UTF-16 mode, `{ $b, $o, $l }` fat slice in `js-str=bytes`).
    StrRef,
    /// Canonical global `String` key (`{ s, cap }` when `native_string_enabled`, else baseline).
    OwnedString,
}

enum KeyLowering {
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

fn classify_key(table: &TypeTable, desc: &TypeDescriptor) -> Option<KeyKind> {
    if !desc.layout.sized || desc.layout.zst {
        return None;
    }
    match desc.kind {
        TypeKind::Bool | TypeKind::Char => Some(KeyKind::Primitive),
        TypeKind::Integer { bits, .. } if bits <= 64 => Some(KeyKind::Primitive),
        TypeKind::Reference {
            pointee,
            mutable: false,
        } if table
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

struct ValidatedCollection<'a> {
    k_desc: &'a TypeDescriptor,
    /// Raw (unpeeled) value `TypeId` and peeled value descriptor (`None` for `StdHashSet`).
    val: Option<(TypeId, &'a TypeDescriptor)>,
    /// True when dropping `V` has no custom destructor anywhere inside it (always true for sets).
    trivially_nonthrowing_drop: bool,
}

fn validate_collection_desc<'a>(
    cx: &LowerCx<'a>,
    kind: NativeCollectionKind,
    map_ty: TypeId,
) -> Result<ValidatedCollection<'a>, SemanticDecline> {
    let map_desc = type_get(cx.table, map_ty)?;
    if map_desc.meta.abi != NominalAbi::Rust
        || map_desc.meta.boundary != PinnedBoundary::None
        || !map_desc.layout.sized
        || map_desc.layout.zst
    {
        return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
    }
    let TypeKind::Adt { def, args, .. } = &map_desc.kind else {
        return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
    };
    match kind {
        NativeCollectionKind::BTreeMap => {
            if map_desc.meta.candidate != RepresentationCandidate::BTreeMap
                || map_desc.meta.allocator != AllocatorIdentity::Global
            {
                return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
            }
        }
        NativeCollectionKind::StdHashMap => {
            if map_desc.meta.boundary_kind != BoundaryKind::StdHashMap
                || args.len() != 3
                || !is_default_random_state(cx.table, cx.interns, def.crate_id, args[2])
            {
                return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
            }
        }
        NativeCollectionKind::StdHashSet => {
            if map_desc.meta.boundary_kind != BoundaryKind::StdHashSet
                || args.len() != 2
                || !is_default_random_state(cx.table, cx.interns, def.crate_id, args[1])
            {
                return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
            }
        }
        NativeCollectionKind::HostHashMap => {
            if map_desc.meta.boundary_kind != BoundaryKind::HostHashMap || args.len() != 2 {
                return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
            }
        }
    }
    let Some(&k_ty) = args.first() else {
        return Err(SemanticDecline::UnknownElementLayout);
    };
    let k_desc = type_get(cx.table, cx.table.peeled(k_ty))?;
    if classify_key(cx.table, k_desc).is_none() {
        return Err(SemanticDecline::WrongArgumentType(1));
    }
    if kind == NativeCollectionKind::StdHashSet {
        return Ok(ValidatedCollection {
            k_desc,
            val: None,
            trivially_nonthrowing_drop: true,
        });
    }
    let Some(&raw_v_ty) = args.get(1) else {
        return Err(SemanticDecline::UnknownElementLayout);
    };
    let v_desc = type_get(cx.table, cx.table.peeled(raw_v_ty))?;
    if !v_desc.layout.sized || v_desc.layout.zst {
        return Err(SemanticDecline::ZeroSizedElement);
    }
    if v_desc.layout.size.is_none() || v_desc.layout.align.is_none() {
        return Err(SemanticDecline::UnknownElementLayout);
    }
    let drop_ty = required_value_drop_ty(cx.table, cx.interns, kind, map_ty)?;
    Ok(ValidatedCollection {
        k_desc,
        val: Some((raw_v_ty, v_desc)),
        trivially_nonthrowing_drop: drop_ty.is_none() && cx.element_glue.is_none(),
    })
}

fn collection_ty_from_sig(
    cx: &LowerCx<'_>,
    op: MapOp,
) -> Result<(TypeId, Option<bool>), SemanticDecline> {
    let raw = match op {
        MapOp::New | MapOp::WithCapacity => cx.sig.result,
        MapOp::Drop => {
            if let BodySemantic::DropGlue(dropped) = cx.semantic {
                dropped
            } else {
                slot_type(cx.sig, SignatureSlot::Argument(0))?
            }
        }
        MapOp::Len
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

fn map_kv<'a>(
    cx: &LowerCx<'a>,
) -> Result<(&'a TypeDescriptor, &'a TypeDescriptor), SemanticDecline> {
    let op = match cx.semantic {
        BodySemantic::DropGlue(_) => MapOp::Drop,
        BodySemantic::Standard(StandardOperation::BTreeMapNew) => MapOp::New,
        BodySemantic::Standard(StandardOperation::BTreeMapLen) => MapOp::Len,
        BodySemantic::Standard(StandardOperation::BTreeMapIsEmpty) => MapOp::IsEmpty,
        BodySemantic::Standard(StandardOperation::BTreeMapClear) => MapOp::Clear,
        BodySemantic::Standard(StandardOperation::BTreeMapContainsKey) => MapOp::ContainsKey,
        BodySemantic::Standard(StandardOperation::BTreeMapGet) => MapOp::Get,
        BodySemantic::Standard(StandardOperation::BTreeMapGetMut) => MapOp::GetMut,
        BodySemantic::Standard(StandardOperation::BTreeMapInsert) => MapOp::Insert,
        BodySemantic::Standard(StandardOperation::BTreeMapRemove) => MapOp::Remove,
        BodySemantic::Standard(StandardOperation::BTreeMapDrop) => MapOp::Drop,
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
    let (map_ty, _) = collection_ty_from_sig(cx, op)?;
    let validated = validate_collection_desc(cx, NativeCollectionKind::BTreeMap, map_ty)?;
    let Some((_, v_desc)) = validated.val else {
        return Err(SemanticDecline::UnknownElementLayout);
    };
    Ok((validated.k_desc, v_desc))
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
    match classify_key(cx.table, k_desc) {
        Some(KeyKind::Primitive) => Ok(KeyLowering::Direct),
        Some(KeyKind::StrRef) => {
            if cx.fat_str {
                Ok(KeyLowering::FatStrRef)
            } else {
                Ok(KeyLowering::Direct)
            }
        }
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
    match classify_key(cx.table, k_desc) {
        Some(KeyKind::Primitive) => {
            if q_ty != k_desc.id {
                return Err(SemanticDecline::WrongArgumentType(1));
            }
            Ok(KeyLowering::SlotDeref)
        }
        Some(KeyKind::StrRef) => {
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

fn emit_key(lowering: &KeyLowering, helpers: &mut BTreeSet<&'static str>) -> (Option<Stmt>, Expr) {
    let arg = jsast::id("$native1");
    match lowering {
        KeyLowering::Direct => (None, arg),
        KeyLowering::SlotDeref => (
            None,
            jsast::index(
                jsast::member(arg.clone(), rcgjs_object::ptr::BUF),
                jsast::member(arg, rcgjs_object::ptr::OFF),
            ),
        ),
        KeyLowering::FatStrRef => {
            helpers.insert("bytes_str");
            (
                None,
                jsast::rt_call(
                    "bytes_str",
                    vec![
                        jsast::member(arg.clone(), rcgjs_object::ptr::BUF),
                        jsast::member(arg.clone(), rcgjs_object::ptr::OFF),
                        jsast::member(arg, rcgjs_object::ptr::LEN),
                    ],
                ),
            )
        }
        KeyLowering::FatStrSlotDeref => {
            helpers.insert("bytes_str");
            let setup = jsast::const_(
                "$nms",
                jsast::index(
                    jsast::member(arg.clone(), rcgjs_object::ptr::BUF),
                    jsast::member(arg, rcgjs_object::ptr::OFF),
                ),
            );
            let s = jsast::id("$nms");
            let expr = jsast::rt_call(
                "bytes_str",
                vec![
                    jsast::member(s.clone(), rcgjs_object::ptr::BUF),
                    jsast::member(s.clone(), rcgjs_object::ptr::OFF),
                    jsast::member(s, rcgjs_object::ptr::LEN),
                ],
            );
            (Some(setup), expr)
        }
        KeyLowering::NativeString => (None, jsast::member(arg, "s")),
        KeyLowering::NativeVecString(vec_key) => {
            helpers.insert("bytes_str");
            let vec_expr = jsast::member(arg, vec_key.clone());
            (
                None,
                jsast::rt_call(
                    "bytes_str",
                    vec![
                        jsast::member(vec_expr.clone(), "buf"),
                        jsast::num(0),
                        jsast::member(vec_expr, "len"),
                    ],
                ),
            )
        }
        KeyLowering::BaselineString(layout) => {
            helpers.insert("bytes_str");
            let ptr_expr = layout.member(arg.clone(), &layout.ptr);
            let len_expr = layout.member(arg, &layout.len);
            (
                None,
                jsast::rt_call(
                    "bytes_str",
                    vec![
                        jsast::member(ptr_expr.clone(), rcgjs_object::ptr::BUF),
                        jsast::member(ptr_expr, rcgjs_object::ptr::OFF),
                        len_expr,
                    ],
                ),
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

fn check_usize_ty(table: &TypeTable, ty: TypeId) -> Result<(), SemanticDecline> {
    let desc = type_get(table, table.peeled(ty))?;
    let bits = unsigned_bits(desc)?;
    if bits == 0 || bits > 32 {
        return Err(SemanticDecline::UnsupportedPointerWidth(bits));
    }
    Ok(())
}

fn bind_receiver(recv: Expr, recv_is_ident: bool, stmts: &mut Vec<Stmt>) -> Expr {
    if recv_is_ident {
        recv
    } else {
        stmts.push(jsast::const_("$nm", recv));
        jsast::id("$nm")
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "drop loop emission needs receiver, value descriptor, storage policy, drop glue, and output sets"
)]
fn emit_drop_values_loop(
    recv: Expr,
    recv_is_ident: bool,
    v_desc: &TypeDescriptor,
    unboxed: bool,
    glue: &JsName,
    clear_map: bool,
    helpers: &mut BTreeSet<&'static str>,
    refs: &mut BTreeSet<JsName>,
) -> Vec<Stmt> {
    helpers.insert("js_abort");
    refs.insert(glue.clone());
    let mut stmts = Vec::new();
    let map_expr = bind_receiver(recv, recv_is_ident, &mut stmts);
    stmts.push(jsast::if_(
        jsast::binary(
            BinOp::StrictEq,
            jsast::member(map_expr.clone(), "size"),
            jsast::num(0),
        ),
        vec![jsast::ret_void()],
    ));
    stmts.push(jsast::const_(
        "$nma",
        jsast::method_call(
            jsast::id("Array"),
            "from",
            vec![jsast::method_call(map_expr.clone(), "values", vec![])],
        ),
    ));
    if clear_map {
        stmts.push(jsast::expr_stmt(jsast::method_call(
            map_expr,
            "clear",
            vec![],
        )));
    }
    stmts.push(jsast::let_("$nmi", jsast::num(0)));
    let make_loop = || {
        let glue_arg = if v_desc.js.is_indirect {
            jsast::id("$nmv")
        } else if unboxed {
            ptr::slot(jsast::array(vec![jsast::id("$nmv")]), jsast::num(0))
        } else {
            ptr::slot(jsast::id("$nmv"), jsast::num(0))
        };
        jsast::while_(
            jsast::binary(
                BinOp::Lt,
                jsast::id("$nmi"),
                jsast::member(jsast::id("$nma"), "length"),
            ),
            vec![
                jsast::const_("$nmv", jsast::index(jsast::id("$nma"), jsast::id("$nmi"))),
                jsast::assign_stmt(
                    jsast::id("$nmi"),
                    jsast::binary(BinOp::Add, jsast::id("$nmi"), jsast::num(1)),
                ),
                jsast::expr_stmt(jsast::call(jsast::id(glue.as_str()), vec![glue_arg])),
            ],
        )
    };
    stmts.push(Stmt::TryCatch {
        body: vec![make_loop()],
        binding: "$nme".to_owned(),
        handler: vec![
            Stmt::TryCatch {
                body: vec![make_loop()],
                binding: "$nme2".to_owned(),
                handler: vec![jsast::expr_stmt(jsast::rt_call(
                    "js_abort",
                    vec![jsast::string("panic in a destructor during cleanup")],
                ))],
            },
            jsast::throw(jsast::id("$nme")),
        ],
    });
    stmts.push(jsast::ret_void());
    stmts
}

fn expected_param_count(kind: NativeCollectionKind, op: MapOp) -> u16 {
    match op {
        MapOp::New => 0,
        MapOp::WithCapacity
        | MapOp::Len
        | MapOp::IsEmpty
        | MapOp::Clear
        | MapOp::ShrinkToFit
        | MapOp::Drop => 1,
        MapOp::ContainsKey
        | MapOp::Get
        | MapOp::GetMut
        | MapOp::Remove
        | MapOp::Reserve
        | MapOp::ShrinkTo => 2,
        MapOp::Insert => match kind {
            NativeCollectionKind::StdHashSet => 2,
            NativeCollectionKind::BTreeMap
            | NativeCollectionKind::StdHashMap
            | NativeCollectionKind::HostHashMap => 3,
        },
    }
}

/// Validates and lowers any supported `BTreeMap`, `StdHashMap`, `StdHashSet`, or `HostHashMap`
/// operation into a native JS `Map` / `Set` body.
pub(crate) fn rewrite_collection(
    cx: &LowerCx<'_>,
    kind: NativeCollectionKind,
    op: MapOp,
    opts: MapRewriteOpts,
) -> Result<CollectionRewrite, SemanticDecline> {
    if cx.sig.abi.spread.is_some() {
        return Err(SemanticDecline::SpreadAbi);
    }
    if cx.sig.abi.caller_location {
        return Err(SemanticDecline::CallerLocationAbi);
    }
    let expected_params = expected_param_count(kind, op);
    let actual_params = cx.sig.abi.parameters;
    if actual_params != expected_params {
        return Err(SemanticDecline::ParameterCount {
            expected: expected_params,
            actual: actual_params,
        });
    }
    if cx.sig.arguments.len() != expected_params as usize {
        return Err(SemanticDecline::SignatureArgumentCount {
            expected: expected_params,
            actual: cx.sig.arguments.len() as u16,
        });
    }

    let (map_ty, recv_mut) = collection_ty_from_sig(cx, op)?;
    if let BodySemantic::DropGlue(dropped) = cx.semantic {
        let arg0 = slot_type(cx.sig, SignatureSlot::Argument(0))?;
        let arg0_target = match type_get(cx.table, arg0)?.kind {
            TypeKind::Reference { pointee, mutable } => {
                if !mutable {
                    return Err(SemanticDecline::WrongReferenceKind(
                        SignatureSlot::Argument(0),
                    ));
                }
                pointee
            }
            _ => arg0,
        };
        if arg0_target != dropped {
            return Err(SemanticDecline::WrongArgumentType(0));
        }
    }
    // Verify receiver reference mutability matches the operation contract.
    match op {
        MapOp::New | MapOp::WithCapacity => {
            if recv_mut.is_some() {
                return Err(SemanticDecline::WrongReferenceKind(SignatureSlot::Result));
            }
        }
        MapOp::Len | MapOp::IsEmpty | MapOp::ContainsKey | MapOp::Get => {
            if recv_mut != Some(false) {
                return Err(SemanticDecline::WrongReferenceKind(
                    SignatureSlot::Argument(0),
                ));
            }
        }
        MapOp::Clear
        | MapOp::GetMut
        | MapOp::Insert
        | MapOp::Remove
        | MapOp::Reserve
        | MapOp::ShrinkToFit
        | MapOp::ShrinkTo => {
            if recv_mut != Some(true) {
                return Err(SemanticDecline::WrongReferenceKind(
                    SignatureSlot::Argument(0),
                ));
            }
        }
        MapOp::Drop => {
            // `Drop::drop` takes `&mut self`; `DropGlue` may pass value or `&mut` depending on carrier.
            if recv_mut == Some(false) {
                return Err(SemanticDecline::WrongReferenceKind(
                    SignatureSlot::Argument(0),
                ));
            }
        }
    }

    let validated = validate_collection_desc(cx, kind, map_ty)?;
    let mut helpers = BTreeSet::new();
    let mut refs = BTreeSet::new();
    let statements = emit_collection_op(cx, kind, op, opts, &validated, &mut helpers, &mut refs)?;
    let parameters = (0..expected_params)
        .map(|i| format!("$native{i}"))
        .collect();
    Ok(CollectionRewrite {
        parameters,
        statements,
        runtime_helpers: helpers,
        item_references: refs,
    })
}

#[allow(
    clippy::too_many_lines,
    reason = "single dispatch table covering all 14 native Map/Set operations in one place"
)]
fn emit_collection_op(
    cx: &LowerCx<'_>,
    kind: NativeCollectionKind,
    op: MapOp,
    opts: MapRewriteOpts,
    validated: &ValidatedCollection<'_>,
    helpers: &mut BTreeSet<&'static str>,
    refs: &mut BTreeSet<JsName>,
) -> Result<Vec<Stmt>, SemanticDecline> {
    let is_set = kind == NativeCollectionKind::StdHashSet;
    let ctor_name = if is_set { "Set" } else { "Map" };

    // Defense-in-depth check on `opts.unboxed_values` for direct values.
    if let Some((raw_v_ty, v_desc)) = validated.val {
        if opts.unboxed_values
            && !v_desc.js.is_indirect
            && !value_is_provably_non_undefined(cx.table, raw_v_ty, cx.fat_str)
        {
            return Err(SemanticDecline::WrongCarrier(SignatureSlot::Argument(0)));
        }
        if op == MapOp::GetMut && opts.unboxed_values && !v_desc.js.is_indirect {
            return Err(SemanticDecline::WrongCarrier(SignatureSlot::Argument(0)));
        }
    }

    match op {
        MapOp::New => Ok(vec![jsast::ret(jsast::new(jsast::id(ctor_name), vec![]))]),
        MapOp::WithCapacity => {
            check_usize_ty(cx.table, slot_type(cx.sig, SignatureSlot::Argument(0))?)?;
            helpers.insert("js_abort");
            Ok(vec![
                jsast::if_(
                    jsast::binary(
                        BinOp::Gt,
                        jsast::id("$native0"),
                        jsast::num(HASH_MAX_ITEMS_32),
                    ),
                    vec![jsast::expr_stmt(jsast::rt_call(
                        "js_abort",
                        vec![jsast::string("capacity overflow")],
                    ))],
                ),
                jsast::ret(jsast::new(jsast::id(ctor_name), vec![])),
            ])
        }
        MapOp::Len => {
            check_usize_ty(cx.table, cx.sig.result)?;
            let (recv, _) = receiver_access(cx)?;
            Ok(vec![jsast::ret(jsast::member(recv, "size"))])
        }
        MapOp::IsEmpty => {
            if type_get(cx.table, cx.sig.result)?.kind != TypeKind::Bool {
                return Err(SemanticDecline::WrongReturnType);
            }
            let (recv, _) = receiver_access(cx)?;
            Ok(vec![jsast::ret(jsast::binary(
                BinOp::StrictEq,
                jsast::member(recv, "size"),
                jsast::num(0),
            ))])
        }
        MapOp::ShrinkToFit => {
            super::legality_unit_return(cx)?;
            Ok(vec![jsast::ret_void()])
        }
        MapOp::ShrinkTo => {
            super::legality_unit_return(cx)?;
            check_usize_ty(cx.table, slot_type(cx.sig, SignatureSlot::Argument(1))?)?;
            Ok(vec![jsast::ret_void()])
        }
        MapOp::Reserve => {
            super::legality_unit_return(cx)?;
            check_usize_ty(cx.table, slot_type(cx.sig, SignatureSlot::Argument(1))?)?;
            helpers.insert("js_abort");
            let (recv, _) = receiver_access(cx)?;
            Ok(vec![
                jsast::if_(
                    jsast::binary(
                        BinOp::Gt,
                        jsast::binary(
                            BinOp::Add,
                            jsast::member(recv, "size"),
                            jsast::id("$native1"),
                        ),
                        jsast::num(HASH_MAX_ITEMS_32),
                    ),
                    vec![jsast::expr_stmt(jsast::rt_call(
                        "js_abort",
                        vec![jsast::string("capacity overflow")],
                    ))],
                ),
                jsast::ret_void(),
            ])
        }
        MapOp::Clear => {
            super::legality_unit_return(cx)?;
            let (recv, recv_is_ident) = receiver_access(cx)?;
            if validated.trivially_nonthrowing_drop {
                Ok(vec![
                    jsast::expr_stmt(jsast::method_call(recv, "clear", vec![])),
                    jsast::ret_void(),
                ])
            } else {
                let Some((_, v_desc)) = validated.val else {
                    return Err(SemanticDecline::UnknownElementLayout);
                };
                let glue = cx
                    .element_glue
                    .ok_or(SemanticDecline::ElementDropRequired)?;
                Ok(emit_drop_values_loop(
                    recv,
                    recv_is_ident,
                    v_desc,
                    opts.unboxed_values,
                    glue,
                    true,
                    helpers,
                    refs,
                ))
            }
        }
        MapOp::Drop => {
            super::legality_unit_return(cx)?;
            if validated.trivially_nonthrowing_drop {
                return Ok(vec![jsast::ret_void()]);
            }
            let Some((_, v_desc)) = validated.val else {
                return Err(SemanticDecline::UnknownElementLayout);
            };
            let glue = cx
                .element_glue
                .ok_or(SemanticDecline::ElementDropRequired)?;
            let (recv, recv_is_ident) = receiver_access(cx)?;
            Ok(emit_drop_values_loop(
                recv,
                recv_is_ident,
                v_desc,
                opts.unboxed_values,
                glue,
                false,
                helpers,
                refs,
            ))
        }
        MapOp::ContainsKey => {
            if type_get(cx.table, cx.sig.result)?.kind != TypeKind::Bool {
                return Err(SemanticDecline::WrongReturnType);
            }
            let (setup, key) = emit_key(&lookup_key_lowering(cx, validated.k_desc)?, helpers);
            let (recv, _) = receiver_access(cx)?;
            let mut stmts = Vec::new();
            if let Some(s) = setup {
                stmts.push(s);
            }
            stmts.push(jsast::ret(jsast::method_call(recv, "has", vec![key])));
            Ok(stmts)
        }
        MapOp::Get | MapOp::GetMut => {
            let Some((_, v_desc)) = validated.val else {
                return Err(SemanticDecline::WrongNativeType(SignatureSlot::Argument(0)));
            };
            let mutable = op == MapOp::GetMut;
            let (none_idx, some_idx, some_field) = option_layout(
                cx,
                ExpectedOptionPayload::Ref {
                    pointee: v_desc.id,
                    mutable,
                },
            )?;
            let (setup, key) = emit_key(&lookup_key_lowering(cx, validated.k_desc)?, helpers);
            let (recv, _) = receiver_access(cx)?;
            let payload = if v_desc.js.is_indirect {
                jsast::id("$nmv")
            } else if opts.unboxed_values {
                ptr::slot(jsast::array(vec![jsast::id("$nmv")]), jsast::num(0))
            } else {
                ptr::slot(jsast::id("$nmv"), jsast::num(0))
            };
            let mut stmts = Vec::new();
            if let Some(s) = setup {
                stmts.push(s);
            }
            stmts.push(jsast::const_(
                "$nmv",
                jsast::method_call(recv, "get", vec![key]),
            ));
            stmts.push(jsast::ret(jsast::cond(
                jsast::binary(BinOp::StrictEq, jsast::id("$nmv"), jsast::undefined()),
                none_expr(cx, none_idx)?,
                some_expr(cx, some_idx, some_field, payload)?,
            )));
            Ok(stmts)
        }
        MapOp::Insert if is_set => {
            if type_get(cx.table, cx.sig.result)?.kind != TypeKind::Bool {
                return Err(SemanticDecline::WrongReturnType);
            }
            let (setup, key) = emit_key(&owned_key_lowering(cx, validated.k_desc)?, helpers);
            let (recv, recv_is_ident) = receiver_access(cx)?;
            let mut stmts = Vec::new();
            let set_expr = bind_receiver(recv, recv_is_ident, &mut stmts);
            if let Some(s) = setup {
                stmts.push(s);
            }
            stmts.push(jsast::const_("$nmk", key));
            stmts.push(jsast::if_(
                jsast::method_call(set_expr.clone(), "has", vec![jsast::id("$nmk")]),
                vec![jsast::ret(jsast::boolean(false))],
            ));
            stmts.push(jsast::expr_stmt(jsast::method_call(
                set_expr,
                "add",
                vec![jsast::id("$nmk")],
            )));
            stmts.push(jsast::ret(jsast::boolean(true)));
            Ok(stmts)
        }
        MapOp::Insert => {
            let Some((_, v_desc)) = validated.val else {
                return Err(SemanticDecline::UnknownElementLayout);
            };
            let val_ty = cx
                .table
                .peeled(slot_type(cx.sig, SignatureSlot::Argument(2))?);
            if val_ty != v_desc.id {
                return Err(SemanticDecline::WrongArgumentType(2));
            }
            let (none_idx, some_idx, some_field) =
                option_layout(cx, ExpectedOptionPayload::Value(v_desc.id))?;
            let (setup, key) = emit_key(&owned_key_lowering(cx, validated.k_desc)?, helpers);
            let (recv, recv_is_ident) = receiver_access(cx)?;
            let store_direct = v_desc.js.is_indirect || opts.unboxed_values;
            let mut stmts = Vec::new();
            let map_expr = bind_receiver(recv, recv_is_ident, &mut stmts);
            if let Some(s) = setup {
                stmts.push(s);
            }
            stmts.push(jsast::const_("$nmk", key));
            if validated.trivially_nonthrowing_drop {
                let unused_result_cond = jsast::binary(
                    BinOp::Gt,
                    jsast::member(jsast::id("arguments"), "length"),
                    jsast::num(3),
                );
                let stored = if store_direct {
                    jsast::id("$native2")
                } else {
                    jsast::array(vec![jsast::id("$native2")])
                };
                stmts.push(jsast::if_(
                    unused_result_cond,
                    vec![
                        jsast::expr_stmt(jsast::method_call(
                            map_expr.clone(),
                            "set",
                            vec![jsast::id("$nmk"), stored],
                        )),
                        jsast::ret_void(),
                    ],
                ));
            }
            stmts.push(jsast::const_(
                "$nmp",
                jsast::method_call(map_expr.clone(), "get", vec![jsast::id("$nmk")]),
            ));
            if store_direct {
                stmts.push(jsast::expr_stmt(jsast::method_call(
                    map_expr,
                    "set",
                    vec![jsast::id("$nmk"), jsast::id("$native2")],
                )));
                stmts.push(jsast::ret(jsast::cond(
                    jsast::binary(BinOp::StrictEq, jsast::id("$nmp"), jsast::undefined()),
                    none_expr(cx, none_idx)?,
                    some_expr(cx, some_idx, some_field, jsast::id("$nmp"))?,
                )));
            } else {
                stmts.push(jsast::if_(
                    jsast::binary(BinOp::StrictEq, jsast::id("$nmp"), jsast::undefined()),
                    vec![
                        jsast::expr_stmt(jsast::method_call(
                            map_expr,
                            "set",
                            vec![jsast::id("$nmk"), jsast::array(vec![jsast::id("$native2")])],
                        )),
                        jsast::ret(none_expr(cx, none_idx)?),
                    ],
                ));
                stmts.push(jsast::const_(
                    "$nmo",
                    jsast::index(jsast::id("$nmp"), jsast::num(0)),
                ));
                stmts.push(jsast::assign_stmt(
                    jsast::index(jsast::id("$nmp"), jsast::num(0)),
                    jsast::id("$native2"),
                ));
                stmts.push(jsast::ret(some_expr(
                    cx,
                    some_idx,
                    some_field,
                    jsast::id("$nmo"),
                )?));
            }
            Ok(stmts)
        }
        MapOp::Remove if is_set => {
            if type_get(cx.table, cx.sig.result)?.kind != TypeKind::Bool {
                return Err(SemanticDecline::WrongReturnType);
            }
            let (setup, key) = emit_key(&lookup_key_lowering(cx, validated.k_desc)?, helpers);
            let (recv, _) = receiver_access(cx)?;
            let mut stmts = Vec::new();
            if let Some(s) = setup {
                stmts.push(s);
            }
            stmts.push(jsast::ret(jsast::method_call(recv, "delete", vec![key])));
            Ok(stmts)
        }
        MapOp::Remove => {
            let Some((_, v_desc)) = validated.val else {
                return Err(SemanticDecline::UnknownElementLayout);
            };
            let (none_idx, some_idx, some_field) =
                option_layout(cx, ExpectedOptionPayload::Value(v_desc.id))?;
            let (setup, key) = emit_key(&lookup_key_lowering(cx, validated.k_desc)?, helpers);
            let (recv, recv_is_ident) = receiver_access(cx)?;
            let store_direct = v_desc.js.is_indirect || opts.unboxed_values;
            let payload = if store_direct {
                jsast::id("$nmp")
            } else {
                jsast::index(jsast::id("$nmp"), jsast::num(0))
            };
            let mut stmts = Vec::new();
            let map_expr = bind_receiver(recv, recv_is_ident, &mut stmts);
            if let Some(s) = setup {
                stmts.push(s);
            }
            stmts.push(jsast::const_("$nmk", key));
            if validated.trivially_nonthrowing_drop {
                let unused_result_cond = jsast::binary(
                    BinOp::Gt,
                    jsast::member(jsast::id("arguments"), "length"),
                    jsast::num(2),
                );
                stmts.push(jsast::if_(
                    unused_result_cond,
                    vec![
                        jsast::expr_stmt(jsast::method_call(
                            map_expr.clone(),
                            "delete",
                            vec![jsast::id("$nmk")],
                        )),
                        jsast::ret_void(),
                    ],
                ));
            }
            stmts.push(jsast::const_(
                "$nmp",
                jsast::method_call(map_expr.clone(), "get", vec![jsast::id("$nmk")]),
            ));
            stmts.push(jsast::if_(
                jsast::binary(BinOp::StrictEq, jsast::id("$nmp"), jsast::undefined()),
                vec![jsast::ret(none_expr(cx, none_idx)?)],
            ));
            stmts.push(jsast::expr_stmt(jsast::method_call(
                map_expr,
                "delete",
                vec![jsast::id("$nmk")],
            )));
            stmts.push(jsast::ret(some_expr(cx, some_idx, some_field, payload)?));
            Ok(stmts)
        }
    }
}

// -- Legality checks (BTreeMap semantic_ops registry entry points) ---------------------------

pub(super) fn legality_new(cx: &LowerCx<'_>) -> Result<(), SemanticDecline> {
    map_kv(cx)?;
    Ok(())
}

pub(super) fn legality_len(cx: &LowerCx<'_>) -> Result<(), SemanticDecline> {
    map_kv(cx)?;
    check_usize_ty(cx.table, cx.sig.result)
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

// -- Emitters (BTreeMap semantic_ops registry entry points) ----------------------------------

fn emit_btree_registry_op(
    cx: &LowerCx<'_>,
    op: MapOp,
    helpers: &mut BTreeSet<&'static str>,
    refs: &mut BTreeSet<JsName>,
) -> Result<Vec<Stmt>, SemanticDecline> {
    let (map_ty, _) = collection_ty_from_sig(cx, op)?;
    let validated = validate_collection_desc(cx, NativeCollectionKind::BTreeMap, map_ty)?;
    emit_collection_op(
        cx,
        NativeCollectionKind::BTreeMap,
        op,
        MapRewriteOpts::default(),
        &validated,
        helpers,
        refs,
    )
}

pub(super) fn btree_map_new(
    cx: &LowerCx<'_>,
    _carrier: Option<Carrier>,
    helpers: &mut BTreeSet<&'static str>,
    refs: &mut BTreeSet<JsName>,
) -> Result<Vec<Stmt>, SemanticDecline> {
    emit_btree_registry_op(cx, MapOp::New, helpers, refs)
}

pub(super) fn btree_map_len(
    cx: &LowerCx<'_>,
    _carrier: Option<Carrier>,
    helpers: &mut BTreeSet<&'static str>,
    refs: &mut BTreeSet<JsName>,
) -> Result<Vec<Stmt>, SemanticDecline> {
    emit_btree_registry_op(cx, MapOp::Len, helpers, refs)
}

pub(super) fn btree_map_is_empty(
    cx: &LowerCx<'_>,
    _carrier: Option<Carrier>,
    helpers: &mut BTreeSet<&'static str>,
    refs: &mut BTreeSet<JsName>,
) -> Result<Vec<Stmt>, SemanticDecline> {
    emit_btree_registry_op(cx, MapOp::IsEmpty, helpers, refs)
}

pub(super) fn btree_map_clear(
    cx: &LowerCx<'_>,
    _carrier: Option<Carrier>,
    helpers: &mut BTreeSet<&'static str>,
    refs: &mut BTreeSet<JsName>,
) -> Result<Vec<Stmt>, SemanticDecline> {
    let op = if matches!(
        cx.semantic,
        BodySemantic::DropGlue(_) | BodySemantic::Standard(StandardOperation::BTreeMapDrop)
    ) {
        MapOp::Drop
    } else {
        MapOp::Clear
    };
    emit_btree_registry_op(cx, op, helpers, refs)
}

pub(super) fn btree_map_contains_key(
    cx: &LowerCx<'_>,
    _carrier: Option<Carrier>,
    helpers: &mut BTreeSet<&'static str>,
    refs: &mut BTreeSet<JsName>,
) -> Result<Vec<Stmt>, SemanticDecline> {
    emit_btree_registry_op(cx, MapOp::ContainsKey, helpers, refs)
}

pub(super) fn btree_map_get(
    cx: &LowerCx<'_>,
    _carrier: Option<Carrier>,
    helpers: &mut BTreeSet<&'static str>,
    refs: &mut BTreeSet<JsName>,
) -> Result<Vec<Stmt>, SemanticDecline> {
    let op = if matches!(
        cx.semantic,
        BodySemantic::Standard(StandardOperation::BTreeMapGetMut)
    ) {
        MapOp::GetMut
    } else {
        MapOp::Get
    };
    emit_btree_registry_op(cx, op, helpers, refs)
}

pub(super) fn btree_map_insert(
    cx: &LowerCx<'_>,
    _carrier: Option<Carrier>,
    helpers: &mut BTreeSet<&'static str>,
    refs: &mut BTreeSet<JsName>,
) -> Result<Vec<Stmt>, SemanticDecline> {
    emit_btree_registry_op(cx, MapOp::Insert, helpers, refs)
}

pub(super) fn btree_map_remove(
    cx: &LowerCx<'_>,
    _carrier: Option<Carrier>,
    helpers: &mut BTreeSet<&'static str>,
    refs: &mut BTreeSet<JsName>,
) -> Result<Vec<Stmt>, SemanticDecline> {
    emit_btree_registry_op(cx, MapOp::Remove, helpers, refs)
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

    fn render_rewrite(name: &str, rw: CollectionRewrite) -> String {
        jsast::stmt_to_string(&jsast::function(name, rw.parameters, rw.statements))
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "end-to-end Node.js test fixture covering unboxed Map, StdHashSet, HostHashMap, and unwind-safe Drop"
    )]
    fn unboxed_native_map_and_std_hash_set_execute_cleanly_in_node() {
        use test_node::Node;

        let (mut interns, unit, u32_ty, val_ty, mut_map_ref, opt_val) = build_map_fixture(false);
        let bool_ty = TypeId(8);
        interns.types.insert(mk_desc(8, TypeKind::Bool, 1, false));
        let mut imm_map_ref_desc = mk_desc(
            9,
            TypeKind::Reference {
                pointee: TypeId(4),
                mutable: false,
            },
            4,
            false,
        );
        imm_map_ref_desc.js.pointer_form = Some(crate::jir::types::PointerForm::Thin);
        interns.types.insert(imm_map_ref_desc);
        let imm_val_ref = TypeId(10);
        let mut imm_val_ref_desc = mk_desc(
            10,
            TypeKind::Reference {
                pointee: val_ty,
                mutable: false,
            },
            4,
            false,
        );
        imm_val_ref_desc.js.pointer_form = Some(crate::jir::types::PointerForm::Slot);
        interns.types.insert(imm_val_ref_desc);
        let none_name = interns.intern_str("None");
        let some_name = interns.intern_str("Some");
        let f0 = interns.intern_str("_0");
        let mut opt_ref_desc = mk_desc(
            11,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 78,
                },
                form: NominalForm::Enum,
                args: vec![imm_val_ref],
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
                            ty: imm_val_ref,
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
            false,
        );
        opt_ref_desc.js.enum_repr = Some(EnumRepr::NullNiche {
            none_variant: 0,
            some_variant: 1,
        });
        interns.types.insert(opt_ref_desc);

        // Also define a StdHashMap<u32, u32, RandomState> (TypeId 20) and StdHashSet<u32, RandomState> (TypeId 22).
        let rs_name = interns.intern_str("RandomState");
        interns.types.insert(mk_desc(
            19,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 1,
                },
                form: NominalForm::Struct,
                args: Vec::new(),
                variants: vec![VariantDescriptor {
                    name: rs_name,
                    fields: Vec::new(),
                    logical_discr: 0,
                    physical_tag: None,
                    result_ok: false,
                    saved_local_keys: Vec::new(),
                }],
                niche: None,
            },
            16,
            true,
        ));
        let mut hm_desc = mk_desc(
            20,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 2,
                },
                form: NominalForm::Struct,
                args: vec![u32_ty, val_ty, TypeId(19)],
                variants: Vec::new(),
                niche: None,
            },
            24,
            true,
        );
        hm_desc.meta.boundary = PinnedBoundary::None;
        hm_desc.meta.boundary_kind = BoundaryKind::StdHashMap;
        interns.types.insert(hm_desc);
        let hm_mut_ref = TypeId(21);
        let mut hm_mut_ref_desc = mk_desc(
            21,
            TypeKind::Reference {
                pointee: TypeId(20),
                mutable: true,
            },
            4,
            false,
        );
        hm_mut_ref_desc.js.pointer_form = Some(crate::jir::types::PointerForm::Thin);
        interns.types.insert(hm_mut_ref_desc);
        let hm_imm_ref = TypeId(26);
        let mut hm_imm_ref_desc = mk_desc(
            26,
            TypeKind::Reference {
                pointee: TypeId(20),
                mutable: false,
            },
            4,
            false,
        );
        hm_imm_ref_desc.js.pointer_form = Some(crate::jir::types::PointerForm::Thin);
        interns.types.insert(hm_imm_ref_desc);

        let mut hs_desc = mk_desc(
            22,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 3,
                },
                form: NominalForm::Struct,
                args: vec![u32_ty, TypeId(19)],
                variants: Vec::new(),
                niche: None,
            },
            24,
            true,
        );
        hs_desc.meta.boundary_kind = BoundaryKind::StdHashSet;
        interns.types.insert(hs_desc);
        let hs_mut_ref = TypeId(23);
        let mut hs_mut_ref_desc = mk_desc(
            23,
            TypeKind::Reference {
                pointee: TypeId(22),
                mutable: true,
            },
            4,
            false,
        );
        hs_mut_ref_desc.js.pointer_form = Some(crate::jir::types::PointerForm::Thin);
        interns.types.insert(hs_mut_ref_desc);
        let hs_imm_ref = TypeId(27);
        let mut hs_imm_ref_desc = mk_desc(
            27,
            TypeKind::Reference {
                pointee: TypeId(22),
                mutable: false,
            },
            4,
            false,
        );
        hs_imm_ref_desc.js.pointer_form = Some(crate::jir::types::PointerForm::Thin);
        interns.types.insert(hs_imm_ref_desc);

        // HostHashMap<u32, u32> (direct transparent handle -> &mut uses PointerForm::Slot).
        let mut host_hm = mk_desc(
            24,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 4,
                    local_hash: 4,
                },
                form: NominalForm::Struct,
                args: vec![u32_ty, val_ty],
                variants: Vec::new(),
                niche: None,
            },
            4,
            false,
        );
        host_hm.meta.boundary_kind = BoundaryKind::HostHashMap;
        interns.types.insert(host_hm);
        let host_hm_mut_ref = TypeId(25);
        let mut host_hm_mut_ref_desc = mk_desc(
            25,
            TypeKind::Reference {
                pointee: TypeId(24),
                mutable: true,
            },
            4,
            false,
        );
        host_hm_mut_ref_desc.js.pointer_form = Some(crate::jir::types::PointerForm::Slot);
        interns.types.insert(host_hm_mut_ref_desc);

        // Emit unboxed StdHashMap ops.
        let unboxed = MapRewriteOpts {
            unboxed_values: true,
        };
        let boxed = MapRewriteOpts {
            unboxed_values: false,
        };
        let drop_glue_name = JsName::new("drop_val".to_owned());
        let lower_op =
            |kind, op, args: Vec<TypeId>, result: TypeId, opts, glue: Option<&JsName>| {
                let sig = Signature {
                    abi: AbiSignature {
                        parameters: args.len() as u16,
                        ..AbiSignature::default()
                    },
                    arguments: args,
                    result,
                };
                let cx = LowerCx {
                    semantic: BodySemantic::Ordinary,
                    sig: &sig,
                    table: &interns.types,
                    interns: &interns,
                    element_glue: glue,
                    native_string_enabled: false,
                    native_vec_enabled: false,
                    fat_str: false,
                };
                rewrite_collection(&cx, kind, op, opts).expect("rewrite_collection")
            };

        let hm_new = lower_op(
            NativeCollectionKind::StdHashMap,
            MapOp::New,
            vec![],
            TypeId(20),
            unboxed,
            None,
        );
        let hm_ins = lower_op(
            NativeCollectionKind::StdHashMap,
            MapOp::Insert,
            vec![hm_mut_ref, u32_ty, val_ty],
            opt_val,
            unboxed,
            None,
        );
        let hm_get = lower_op(
            NativeCollectionKind::StdHashMap,
            MapOp::Get,
            vec![hm_imm_ref, TypeId(7)],
            TypeId(11),
            unboxed,
            None,
        );
        let hm_rem = lower_op(
            NativeCollectionKind::StdHashMap,
            MapOp::Remove,
            vec![hm_mut_ref, TypeId(7)],
            opt_val,
            unboxed,
            None,
        );
        let hm_len = lower_op(
            NativeCollectionKind::StdHashMap,
            MapOp::Len,
            vec![hm_imm_ref],
            u32_ty,
            unboxed,
            None,
        );
        let hm_ins_js = render_rewrite("hm_insert", hm_ins);
        assert!(
            !hm_ins_js.contains("[$native2]"),
            "unboxed map insert must NOT allocate a 1-element box array:\n{hm_ins_js}"
        );

        // Boxed insert DOES allocate a 1-element box array for direct values so get_mut works.
        let boxed_ins_js = render_rewrite(
            "bm_insert",
            lower_op(
                NativeCollectionKind::BTreeMap,
                MapOp::Insert,
                vec![mut_map_ref, u32_ty, val_ty],
                opt_val,
                boxed,
                None,
            ),
        );
        assert!(
            boxed_ins_js.contains("[$native2]"),
            "boxed map insert must store direct values in a 1-element slot array:\n{boxed_ins_js}"
        );

        // StdHashSet ops.
        let hs_new = render_rewrite(
            "hs_new",
            lower_op(
                NativeCollectionKind::StdHashSet,
                MapOp::New,
                vec![],
                TypeId(22),
                unboxed,
                None,
            ),
        );
        let hs_ins = render_rewrite(
            "hs_insert",
            lower_op(
                NativeCollectionKind::StdHashSet,
                MapOp::Insert,
                vec![hs_mut_ref, u32_ty],
                bool_ty,
                unboxed,
                None,
            ),
        );
        let hs_has = render_rewrite(
            "hs_contains",
            lower_op(
                NativeCollectionKind::StdHashSet,
                MapOp::ContainsKey,
                vec![hs_imm_ref, TypeId(7)],
                bool_ty,
                unboxed,
                None,
            ),
        );
        let hs_rem = render_rewrite(
            "hs_remove",
            lower_op(
                NativeCollectionKind::StdHashSet,
                MapOp::Remove,
                vec![hs_mut_ref, TypeId(7)],
                bool_ty,
                unboxed,
                None,
            ),
        );

        // HostHashMap slot-receiver insert & get.
        let host_ins = render_rewrite(
            "host_insert",
            lower_op(
                NativeCollectionKind::HostHashMap,
                MapOp::Insert,
                vec![host_hm_mut_ref, u32_ty, val_ty],
                opt_val,
                unboxed,
                None,
            ),
        );
        assert!(
            host_ins.contains("$native0.$b[$native0.$o]"),
            "HostHashMap slot receiver must dereference slot:\n{host_ins}"
        );

        // StdHashMap with Drop glue: unused-result shortcut must be disabled, and Drop must
        // drain all values with unwind-safe double-panic abort.
        let hm_drop_ins = render_rewrite(
            "hm_drop_insert",
            lower_op(
                NativeCollectionKind::StdHashMap,
                MapOp::Insert,
                vec![hm_mut_ref, u32_ty, val_ty],
                opt_val,
                unboxed,
                Some(&drop_glue_name),
            ),
        );
        assert!(
            !hm_drop_ins.contains("arguments.length"),
            "map with Drop values must not skip returning old value on insert:\n{hm_drop_ins}"
        );
        let hm_drop = render_rewrite(
            "hm_drop",
            lower_op(
                NativeCollectionKind::StdHashMap,
                MapOp::Drop,
                vec![hm_mut_ref],
                unit,
                unboxed,
                Some(&drop_glue_name),
            ),
        );
        assert!(
            hm_drop.contains("Array.from") && hm_drop.contains("__rt.js_abort"),
            "Drop map must emit unwind-safe value drop loop with double-panic abort:\n{hm_drop}"
        );

        let hm_new_js = render_rewrite("hm_new", hm_new);
        let hm_get_js = render_rewrite("hm_get", hm_get);
        let hm_rem_js = render_rewrite("hm_remove", hm_rem);
        let hm_len_js = render_rewrite("hm_len", hm_len);

        let script = format!(
            r#"'use strict';
const assert = require('node:assert/strict');
let aborted = null;
const __rt = {{
  js_abort(msg) {{ aborted = msg; const e = new Error('ABORT:' + msg); e._abort = true; throw e; }},
  is_abort(e) {{ return Boolean(e && e._abort); }},
}};
let dropped = [];
let panicOn = new Set();
function drop_val(slot) {{
  const v = slot.$b[slot.$o];
  dropped.push(v);
  if (panicOn.has(v)) throw new Error('boom:' + v);
}}
{hm_new_js}
{hm_ins_js}
{hm_get_js}
{hm_rem_js}
{hm_len_js}
{hs_new}
{hs_ins}
{hs_has}
{hs_rem}
{host_ins}
{hm_drop}

// 1. Unboxed StdHashMap lifecycle
const m = hm_new();
assert.deepEqual(hm_insert(m, 10, 100), {{ TAG: "None" }});
assert.equal(m.get(10), 100); // directly stored, unboxed!
assert.deepEqual(hm_insert(m, 10, 200), {{ TAG: "Some", _0: 100 }});
assert.equal(hm_get(m, {{ $b: [10], $o: 0 }}).$b[0], 200);
assert.equal(hm_get(m, {{ $b: [99], $o: 0 }}), null);
assert.equal(hm_len(m), 1);
hm_insert(m, 20, 300, 0); // unused-result fast path
assert.equal(hm_len(m), 2);
assert.deepEqual(hm_remove(m, {{ $b: [10], $o: 0 }}), {{ TAG: "Some", _0: 200 }});
assert.deepEqual(hm_remove(m, {{ $b: [10], $o: 0 }}), {{ TAG: "None" }});

// 2. StdHashSet lifecycle
const s = hs_new();
assert.equal(hs_insert(s, 7), true);
assert.equal(hs_insert(s, 7), false);
assert.equal(hs_contains(s, {{ $b: [7], $o: 0 }}), true);
assert.equal(hs_remove(s, {{ $b: [7], $o: 0 }}), true);
assert.equal(hs_contains(s, {{ $b: [7], $o: 0 }}), false);

// 3. HostHashMap slot receiver
const slot = {{ $b: [new Map()], $o: 0 }};
assert.deepEqual(host_insert(slot, 1, 42), {{ TAG: "None" }});
assert.equal(slot.$b[0].get(1), 42);

// 4. Drop-value unwind semantics: normal, single-panic cleanup, double-panic abort
const d1 = new Map([[1, 10], [2, 20], [3, 30]]);
dropped = []; panicOn = new Set();
hm_drop(d1);
assert.deepEqual(dropped, [10, 20, 30]);

const d2 = new Map([[1, 10], [2, 20], [3, 30]]);
dropped = []; panicOn = new Set([10]);
assert.throws(() => hm_drop(d2), /boom:10/);
assert.deepEqual(dropped, [10, 20, 30]); // remaining elements still dropped!

const d3 = new Map([[1, 10], [2, 20], [3, 30]]);
dropped = []; panicOn = new Set([10, 20]);
aborted = null;
assert.throws(() => hm_drop(d3), /ABORT:/);
assert.ok(aborted !== null);

console.log("NATIVE_MAP_SET_NODE_OK");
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
            "NATIVE_MAP_SET_NODE_OK"
        );
    }
}
