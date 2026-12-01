//! Single-source type classification for JS↔Rust export boundary marshaling.
//!
//! Every boundary type is classified once into [`MarshalPlan`] (and top-level returns into
//! [`ReturnPlan`]) so conversion predicates, [`super::MarshalPool`] cycle/reuse analysis,
//! JS→Rust emission ([`super::emit_in`]), and Rust→JS emission ([`super::emit_out`]) all
//! exhaustively match on one canonical ADT instead of maintaining parallel type switches.

use std::collections::BTreeSet;

use rcgjs_object::jir::interns::Interns;
use rcgjs_object::jir::types::{
    AllocatorIdentity, BoundaryKind, EnumRepr, FieldDescriptor, FieldKey, NominalForm,
    PinnedBoundary, PointerForm, TypeId, TypeKind, TypeTable, VariantDescriptor,
};
use rcgjs_object::jsast::{self, Expr};

use super::BoundaryCx;
use crate::lower::js::value;

/// Conversion direction across the JS↔Rust export boundary.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) enum Dir {
    JsToRust,
    RustToJs,
}

/// Direction and `&str` representation mode for a boundary conversion query.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct ConvertMode {
    pub(super) dir: Dir,
    /// Convert `&str` (`PointerForm::Str`) directly via `__rt.bstr_in` / `__rt.bstr_out` (or
    /// fat-slice `str_bytes` / `fstr_out`) when byte-string / fat-slice mode is active.
    pub(super) convert_str_refs: bool,
}

/// Canonical classification of a top-level `#[js_export]` or `#[js_export] async` return type.
pub(super) enum ReturnPlan {
    /// Zero-sized return (e.g. `()`), emitted as void / `undefined`.
    Zst,
    /// Top-level `core::result::Result<T, E>`: `Ok(v)` returns converted `v`; `Err(e)` throws a JS
    /// `Error`.
    Result(ResultInfo),
    /// Any other value return, marshaled via [`MarshalPlan`].
    Value(TypeId),
}

/// Canonical classification of how a Rust type crosses the JS↔Rust boundary in a given
/// [`ConvertMode`].
pub(super) enum MarshalPlan<'a> {
    /// Passes across the boundary unchanged (primitives, ZST, host handles, fieldless enums,
    /// identity aggregates, `&str` in UTF-16 mode, or Rust→JS-only `mires-std` maps/sets in
    /// JS→Rust mode).
    Identity,
    /// `&str` (`PointerForm::Str`) when `convert_str_refs` is active.
    StrRef,
    /// `alloc::string::String` (`BoundaryKind::String`).
    String { ty: TypeId },
    /// `alloc::vec::Vec<T>` with non-custom allocator (`BoundaryKind::Vec`).
    Vec {
        ty: TypeId,
        elem_ty: TypeId,
        is_global: bool,
    },
    /// `alloc::boxed::Box<T, Global>` with sized pointee (`BoundaryKind::Box`).
    Box(BoxInfo),
    /// `core::option::Option<T>` (`BoundaryKind::Option`).
    Option(OptionInfo),
    /// Immutable fat slice `&[T]` (`PointerForm::FatSlice`).
    Slice { elem_ty: TypeId },
    /// `JsMapEntries<K, V>` / `JsBTreeMapEntries<K, V>`.
    MapEntries(MapEntriesInfo),
    /// `JsSetEntries<T>` / `JsBTreeSetEntries<T>`.
    SetEntries(SetEntriesInfo),
    /// `mires-std` `HashMap<K, V, S>` (Rust→JS only).
    StdHashMap(StdHashMapInfo),
    /// `mires-std` `HashSet<T, S>` (Rust→JS only).
    StdHashSet(StdHashSetInfo),
    /// `mires_js::collections::HashMap<K, V>` (JS object / `Map` ↔ host `Map<K, MapEntry<V>>`).
    HostHashMap(MiresJsHashMapInfo),
    /// `mires_js::collections::HashSet<T>` (JS `Set` / iterable ↔ host `Map<T, true>`).
    HostHashSet(MiresJsHashSetInfo),
    /// Tuple `(T0, T1, ...)` with at least one converting element.
    Tuple(&'a [TypeId]),
    /// Fixed-length array `[T; N]` whose element type requires conversion.
    Array { elem_ty: TypeId },
    /// Nominal struct with at least one converting field.
    Struct { fields: &'a [FieldDescriptor] },
    /// Niche-encoded nominal enum (`NullNiche` / `SentinelNiche`) whose payload requires
    /// conversion.
    EnumNiche { repr: EnumRepr, payload_ty: TypeId },
    /// Tagged nominal enum (`Tag` / `IntTag`, non-fieldless) where at least one variant has a
    /// converting field (includes non-top-level `Result<T, E>`), or where a custom JS discriminant
    /// tag key (`#[js_export(tag = "..")]`) differs from internal `"TAG"`.
    EnumTagged {
        ty: TypeId,
        repr: EnumRepr,
        variants: &'a [VariantDescriptor],
        js_tag: &'a str,
    },
}

impl MarshalPlan<'_> {
    /// Whether this plan performs no conversion at the boundary.
    #[inline]
    pub(super) fn is_identity(&self) -> bool {
        matches!(self, Self::Identity)
    }

    /// Whether hoisting a non-cyclic type (with `uses >= 2`) into a named helper reduces emitted
    /// code size rather than wrapping an already tiny inline expression.
    pub(super) fn is_worth_hoisting(&self, cx: &BoundaryCx<'_>, dir: Dir) -> bool {
        match self {
            Self::Identity | Self::StrRef | Self::Option(_) => false,
            Self::String { .. } => match dir {
                Dir::JsToRust => true,
                Dir::RustToJs => !cx.heap.native_string_enabled,
            },
            Self::Box(_) => match dir {
                Dir::JsToRust => !cx.heap.typed_heap_enabled,
                Dir::RustToJs => false,
            },
            Self::Vec { .. }
            | Self::Slice { .. }
            | Self::MapEntries(_)
            | Self::SetEntries(_)
            | Self::StdHashMap(_)
            | Self::StdHashSet(_)
            | Self::HostHashMap(_)
            | Self::HostHashSet(_)
            | Self::Tuple(_)
            | Self::Array { .. }
            | Self::Struct { .. }
            | Self::EnumNiche { .. }
            | Self::EnumTagged { .. } => true,
        }
    }

    /// Exact child types that converting this plan in `mode` recursively invokes conversion on
    /// (used by [`super::MarshalPool`] Pass 1 cycle detection and reuse counting).
    pub(super) fn child_types(&self, cx: &BoundaryCx<'_>, mode: ConvertMode) -> Vec<TypeId> {
        match self {
            Self::Identity | Self::StrRef | Self::String { .. } | Self::HostHashSet(_) => {
                Vec::new()
            }
            Self::MapEntries(info) => match mode.dir {
                Dir::JsToRust => vec![info.pair_ty],
                Dir::RustToJs => vec![info.key_ty, info.val_ty],
            },
            Self::SetEntries(info) => vec![info.elem_ty],
            Self::HostHashMap(info) => (!cx.table.is_zst(info.val_ty))
                .then_some(info.val_ty)
                .into_iter()
                .collect(),
            Self::StdHashMap(info) => vec![info.key_ty, info.val_ty],
            Self::StdHashSet(info) => vec![info.map.key_ty],
            Self::Box(info) => (!info.is_zst)
                .then_some(info.inner_ty)
                .into_iter()
                .collect(),
            Self::Vec { elem_ty, .. } | Self::Slice { elem_ty } | Self::Array { elem_ty } => {
                (!cx.table.is_zst(*elem_ty))
                    .then_some(*elem_ty)
                    .into_iter()
                    .collect()
            }
            Self::Option(opt) => (!cx.table.is_zst(opt.inner_ty))
                .then_some(opt.inner_ty)
                .into_iter()
                .collect(),
            Self::Tuple(elems) => elems
                .iter()
                .copied()
                .filter(|&e| !cx.table.is_zst(e))
                .collect(),
            Self::Struct { fields } => fields
                .iter()
                .map(|f| f.ty)
                .filter(|&t| !cx.table.is_zst(t))
                .collect(),
            Self::EnumNiche { payload_ty, .. } => (!cx.table.is_zst(*payload_ty))
                .then_some(*payload_ty)
                .into_iter()
                .collect(),
            Self::EnumTagged { variants, .. } => {
                let mut out = Vec::new();
                for variant in *variants {
                    if variant
                        .fields
                        .iter()
                        .any(|f| needs_conversion(cx, f.ty, mode))
                    {
                        for field in &variant.fields {
                            if !cx.table.is_zst(field.ty) {
                                out.push(field.ty);
                            }
                        }
                    }
                }
                out
            }
        }
    }
}

/// Structural info extracted for `core::option::Option<T>`.
pub(super) struct OptionInfo {
    pub(super) ty: TypeId,
    pub(super) none_idx: u32,
    pub(super) some_idx: u32,
    pub(super) some_field_key: FieldKey,
    pub(super) inner_ty: TypeId,
    pub(super) repr: EnumRepr,
}

/// Structural info extracted for `core::result::Result<T, E>`.
pub(super) struct ResultInfo {
    pub(super) ty: TypeId,
    pub(super) ok_idx: u32,
    pub(super) err_idx: u32,
    pub(super) ok_field_key: FieldKey,
    pub(super) ok_ty: TypeId,
    pub(super) err_field_key: FieldKey,
    pub(super) err_ty: TypeId,
    pub(super) repr: EnumRepr,
}

/// Extracted `RawVec` field keys for non-native `Vec<T>` / `String`.
pub(super) struct RawVecLayout {
    pub(super) buf_key: String,
    pub(super) len_key: String,
    pub(super) vec_extra_keys: Vec<String>,
    pub(super) inner_key: Option<String>,
    pub(super) raw_extra_keys: Vec<String>,
    pub(super) ptr_key: String,
    pub(super) cap_key: String,
    pub(super) inner_extra_keys: Vec<String>,
}

/// Structural info for `JsMapEntries<K, V>` / `JsBTreeMapEntries<K, V>` transparent adapters.
pub(super) struct MapEntriesInfo {
    pub(super) vec_ty: TypeId,
    pub(super) pair_ty: TypeId,
    pub(super) key_ty: TypeId,
    pub(super) val_ty: TypeId,
    pub(super) is_global: bool,
}

/// Structural info for `JsSetEntries<T>` / `JsBTreeSetEntries<T>` transparent adapters.
pub(super) struct SetEntriesInfo {
    pub(super) vec_ty: TypeId,
    pub(super) elem_ty: TypeId,
    pub(super) is_global: bool,
}

/// Structural info for `alloc::boxed::Box<T, Global>` with sized pointee `T`.
pub(super) struct BoxInfo {
    pub(super) inner_ty: TypeId,
    pub(super) is_zst: bool,
    pub(super) elem_size: u64,
    pub(super) elem_align: u64,
    pub(super) array_len: Option<u64>,
}

/// Structural info for `mires-std`'s open-addressing `HashMap<K, V, S>`.
pub(super) struct StdHashMapInfo {
    pub(super) slots_field_key: FieldKey,
    pub(super) slots_vec_ty: TypeId,
    pub(super) slots_is_global: bool,
    pub(super) slot_ty: TypeId,
    pub(super) slot_repr: EnumRepr,
    pub(super) occupied_idx: u32,
    pub(super) key_field_key: FieldKey,
    pub(super) key_ty: TypeId,
    pub(super) val_field_key: FieldKey,
    pub(super) val_ty: TypeId,
}

/// Structural info for `mires-std`'s `HashSet<T, S>` wrapping `HashMap<T, (), S>`.
pub(super) struct StdHashSetInfo {
    pub(super) map_field_key: FieldKey,
    pub(super) map: StdHashMapInfo,
}

/// Structural info for `mires_js::collections::HashMap<K, V>`.
pub(super) struct MiresJsHashMapInfo {
    pub(super) key_ty: TypeId,
    pub(super) val_ty: TypeId,
}

/// Structural info for `mires_js::collections::HashSet<T>`.
pub(super) struct MiresJsHashSetInfo {
    pub(super) elem_ty: TypeId,
}

/// Classifies a top-level export return type into ZST, `Result<T, E>`, or ordinary value.
pub(super) fn classify_return(cx: &BoundaryCx<'_>, ret_ty: TypeId) -> ReturnPlan {
    if let Some(res) = result_info(cx.table, cx.interns, ret_ty) {
        ReturnPlan::Result(res)
    } else if cx.table.is_zst(ret_ty) {
        ReturnPlan::Zst
    } else {
        ReturnPlan::Value(ret_ty)
    }
}

/// Classifies `ty` in `mode`, returning `(canonical_key_ty, plan)` where `plan.is_identity()`
/// holds if and only if `!needs_conversion(cx, ty, mode)`.
pub(super) fn classify<'a>(
    cx: &'a BoundaryCx<'a>,
    ty: TypeId,
    mode: ConvertMode,
) -> (TypeId, MarshalPlan<'a>) {
    let key_ty = canonical_key(cx.table, ty);
    if cx.table.is_zst(ty) || cx.table.is_zst(key_ty) {
        return (key_ty, MarshalPlan::Identity);
    }
    let plan = classify_node(cx, key_ty, mode);
    let active = match &plan {
        MarshalPlan::Identity => false,
        MarshalPlan::StrRef
        | MarshalPlan::String { .. }
        | MarshalPlan::Vec { .. }
        | MarshalPlan::Box(_)
        | MarshalPlan::Option(_)
        | MarshalPlan::Slice { .. }
        | MarshalPlan::MapEntries(_)
        | MarshalPlan::SetEntries(_)
        | MarshalPlan::StdHashMap(_)
        | MarshalPlan::StdHashSet(_)
        | MarshalPlan::HostHashMap(_)
        | MarshalPlan::HostHashSet(_) => true,
        MarshalPlan::EnumTagged { js_tag, .. } if *js_tag != value::TAG => true,
        MarshalPlan::Tuple(_)
        | MarshalPlan::Array { .. }
        | MarshalPlan::Struct { .. }
        | MarshalPlan::EnumNiche { .. }
        | MarshalPlan::EnumTagged { .. } => needs_conversion(cx, key_ty, mode),
    };
    if active {
        (key_ty, plan)
    } else {
        (key_ty, MarshalPlan::Identity)
    }
}

/// Whether `ty` requires non-identity conversion in `mode`, computed via monotone graph
/// reachability over [`MarshalPlan`] with zero depth ceiling (handles arbitrary nesting and cyclic
/// ADTs in O(V+E)).
pub(super) fn needs_conversion(cx: &BoundaryCx<'_>, ty: TypeId, mode: ConvertMode) -> bool {
    let mut visited = BTreeSet::new();
    needs_conversion_inner(cx, ty, mode, &mut visited)
}

fn needs_conversion_inner(
    cx: &BoundaryCx<'_>,
    ty: TypeId,
    mode: ConvertMode,
    visited: &mut BTreeSet<TypeId>,
) -> bool {
    if cx.table.is_zst(ty) {
        return false;
    }
    let key_ty = canonical_key(cx.table, ty);
    if !visited.insert(key_ty) {
        return false;
    }
    match classify_node(cx, key_ty, mode) {
        MarshalPlan::Identity => false,
        MarshalPlan::StrRef
        | MarshalPlan::String { .. }
        | MarshalPlan::Vec { .. }
        | MarshalPlan::Box(_)
        | MarshalPlan::Option(_)
        | MarshalPlan::Slice { .. }
        | MarshalPlan::MapEntries(_)
        | MarshalPlan::SetEntries(_)
        | MarshalPlan::StdHashMap(_)
        | MarshalPlan::StdHashSet(_)
        | MarshalPlan::HostHashMap(_)
        | MarshalPlan::HostHashSet(_) => true,
        MarshalPlan::Tuple(elems) => elems
            .iter()
            .any(|&elem| needs_conversion_inner(cx, elem, mode, visited)),
        MarshalPlan::Array { elem_ty } => needs_conversion_inner(cx, elem_ty, mode, visited),
        MarshalPlan::Struct { fields } => fields
            .iter()
            .any(|f| needs_conversion_inner(cx, f.ty, mode, visited)),
        MarshalPlan::EnumNiche { payload_ty, .. } => {
            needs_conversion_inner(cx, payload_ty, mode, visited)
        }
        MarshalPlan::EnumTagged {
            variants, js_tag, ..
        } => {
            js_tag != value::TAG
                || variants.iter().any(|v| {
                    v.fields
                        .iter()
                        .any(|f| needs_conversion_inner(cx, f.ty, mode, visited))
                })
        }
    }
}

/// Single-node structural classifier for a canonicalized type `key_ty`.
///
/// For leaf and built-in boundary types this directly determines whether conversion occurs; for
/// compound containers (`Tuple`, `Array`, `Struct`, `EnumNiche`, `EnumTagged`) callers combine
/// this with cycle-safe reachability ([`needs_conversion`]) via [`classify`].
fn classify_node<'a>(cx: &'a BoundaryCx<'a>, key_ty: TypeId, mode: ConvertMode) -> MarshalPlan<'a> {
    if cx.table.is_zst(key_ty) {
        return MarshalPlan::Identity;
    }
    let Some(desc) = cx.table.get(key_ty) else {
        return MarshalPlan::Identity;
    };
    match desc.meta.boundary_kind {
        BoundaryKind::JsMapEntries | BoundaryKind::JsBTreeMapEntries => {
            return map_entries_info(cx.table, key_ty)
                .map_or(MarshalPlan::Identity, MarshalPlan::MapEntries);
        }
        BoundaryKind::JsSetEntries | BoundaryKind::JsBTreeSetEntries => {
            return set_entries_info(cx.table, key_ty)
                .map_or(MarshalPlan::Identity, MarshalPlan::SetEntries);
        }
        BoundaryKind::HostHashMap => {
            return mires_js_hashmap_info(cx.table, key_ty)
                .map_or(MarshalPlan::Identity, MarshalPlan::HostHashMap);
        }
        BoundaryKind::HostHashSet => {
            return mires_js_hashset_info(cx.table, key_ty)
                .map_or(MarshalPlan::Identity, MarshalPlan::HostHashSet);
        }
        BoundaryKind::StdHashMap => {
            if mode.dir == Dir::RustToJs {
                if let Some(info) = std_hashmap_info(cx.table, cx.interns, key_ty) {
                    return MarshalPlan::StdHashMap(info);
                }
            }
            return MarshalPlan::Identity;
        }
        BoundaryKind::StdHashSet => {
            if mode.dir == Dir::RustToJs {
                if let Some(info) = std_hashset_info(cx.table, cx.interns, key_ty) {
                    return MarshalPlan::StdHashSet(info);
                }
            }
            return MarshalPlan::Identity;
        }
        BoundaryKind::String => return MarshalPlan::String { ty: key_ty },
        BoundaryKind::Vec => {
            return vec_elem_and_global(cx.table, key_ty).map_or(
                MarshalPlan::Identity,
                |(elem_ty, is_global)| MarshalPlan::Vec {
                    ty: key_ty,
                    elem_ty,
                    is_global,
                },
            );
        }
        BoundaryKind::Box => {
            return box_info(cx.table, key_ty).map_or(MarshalPlan::Identity, MarshalPlan::Box);
        }
        BoundaryKind::Option => {
            return option_info(cx.table, cx.interns, key_ty)
                .map_or(MarshalPlan::Identity, MarshalPlan::Option);
        }
        BoundaryKind::BTreeMap
        | BoundaryKind::BTreeSet
        | BoundaryKind::HostAny
        | BoundaryKind::JsString
        | BoundaryKind::JsArray
        | BoundaryKind::JsUint8Array
        | BoundaryKind::JsFn
        | BoundaryKind::Promise
        | BoundaryKind::TypedPromise
        | BoundaryKind::Opaque => return MarshalPlan::Identity,
        BoundaryKind::None | BoundaryKind::Result => {}
    }
    if desc.meta.boundary == PinnedBoundary::Host || desc.js.crosses_transparent_union {
        return MarshalPlan::Identity;
    }
    match &desc.kind {
        TypeKind::Reference {
            pointee,
            mutable: false,
        } => match cx.table.pointer_form(key_ty) {
            Some(PointerForm::FatSlice) => {
                match cx.table.get(cx.table.peeled(*pointee)).map(|d| &d.kind) {
                    Some(TypeKind::Slice(elem)) => MarshalPlan::Slice { elem_ty: *elem },
                    _ => MarshalPlan::Identity,
                }
            }
            Some(PointerForm::Str) if mode.convert_str_refs => MarshalPlan::StrRef,
            _ => MarshalPlan::Identity,
        },
        TypeKind::Tuple(elems) => MarshalPlan::Tuple(elems),
        TypeKind::Array { element, .. } => MarshalPlan::Array { elem_ty: *element },
        TypeKind::Adt {
            form: NominalForm::Struct,
            variants,
            ..
        } => match variants.first() {
            Some(variant) => MarshalPlan::Struct {
                fields: &variant.fields,
            },
            None => MarshalPlan::Identity,
        },
        TypeKind::Adt {
            form: NominalForm::Enum,
            variants,
            ..
        } => classify_enum_node(cx, key_ty, variants),
        _ => MarshalPlan::Identity,
    }
}

fn classify_enum_node<'a>(
    cx: &'a BoundaryCx<'a>,
    key_ty: TypeId,
    variants: &'a [VariantDescriptor],
) -> MarshalPlan<'a> {
    let Some(repr) = cx.table.enum_repr(key_ty) else {
        return MarshalPlan::Identity;
    };
    match repr {
        EnumRepr::Number { .. }
        | EnumRepr::State
        | EnumRepr::Tag { fieldless: true }
        | EnumRepr::IntTag { fieldless: true } => MarshalPlan::Identity,
        EnumRepr::NullNiche { .. } | EnumRepr::SentinelNiche { .. } => {
            let Some((_, some_variant, some_field)) = repr.niche_variants() else {
                return MarshalPlan::Identity;
            };
            let Some(payload_ty) = variants
                .get(some_variant as usize)
                .and_then(|v| v.fields.get(some_field as usize))
                .map(|f| f.ty)
            else {
                return MarshalPlan::Identity;
            };
            MarshalPlan::EnumNiche { repr, payload_ty }
        }
        EnumRepr::Tag { fieldless: false } | EnumRepr::IntTag { fieldless: false } => {
            let js_tag = cx
                .table
                .get(key_ty)
                .and_then(|d| d.meta.tag_key)
                .and_then(|id| cx.interns.str(id))
                .filter(|tag| !tag.is_empty())
                .unwrap_or(value::TAG);
            MarshalPlan::EnumTagged {
                ty: key_ty,
                repr,
                variants,
                js_tag,
            }
        }
    }
}

/// Peels `TypeKind::Pattern`, non-special transparent wrappers, and immutable `Thin` references
/// to obtain the canonical `TypeId` key for [`super::MarshalPool`] helper lookup.
pub(super) fn canonical_key(table: &TypeTable, mut ty: TypeId) -> TypeId {
    let mut seen = BTreeSet::new();
    while seen.insert(ty) {
        let Some(desc) = table.get(ty) else {
            break;
        };
        if desc.meta.boundary_kind != BoundaryKind::None
            || desc.meta.boundary == PinnedBoundary::Host
            || desc.js.crosses_transparent_union
        {
            break;
        }
        if let TypeKind::Pattern(inner) = desc.kind {
            ty = inner;
            continue;
        }
        if let Some(transparent) = desc.js.transparent {
            ty = transparent.ty;
            continue;
        }
        if let TypeKind::Reference {
            pointee,
            mutable: false,
        } = desc.kind
        {
            if table.pointer_form(ty) == Some(PointerForm::Thin) {
                ty = pointee;
                continue;
            }
        }
        break;
    }
    ty
}

/// Whether `ty` is an ordinary user-defined nominal struct or enum (not a built-in boundary
/// container like `Box`, `Option`, `Vec`, `String`, map, or set).
pub(super) fn is_nominal_adt(table: &TypeTable, ty: TypeId) -> bool {
    let Some(desc) = table.get(ty) else {
        return false;
    };
    desc.meta.boundary_kind == BoundaryKind::None
        && matches!(
            desc.kind,
            TypeKind::Adt {
                form: NominalForm::Struct | NominalForm::Enum,
                ..
            }
        )
}

pub(super) fn is_str_ref_ty(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    match table.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Str) => true,
        Some(TypeKind::Reference {
            pointee,
            mutable: false,
        }) => {
            table.pointer_form(peeled) == Some(PointerForm::Str)
                || matches!(
                    table.get(table.peeled(*pointee)).map(|d| &d.kind),
                    Some(TypeKind::Str)
                )
        }
        _ => false,
    }
}

pub(super) fn is_string_key_ty(table: &TypeTable, ty: TypeId) -> bool {
    is_string_ty(table, ty) || is_str_ref_ty(table, ty)
}

fn is_string_ty(table: &TypeTable, ty: TypeId) -> bool {
    table
        .get(ty)
        .is_some_and(|desc| desc.meta.boundary_kind == BoundaryKind::String)
}

fn map_entries_info(table: &TypeTable, ty: TypeId) -> Option<MapEntriesInfo> {
    let desc = table.get(ty)?;
    if !matches!(
        desc.meta.boundary_kind,
        BoundaryKind::JsMapEntries | BoundaryKind::JsBTreeMapEntries
    ) {
        return None;
    }
    let TypeKind::Adt {
        form: NominalForm::Struct,
        args,
        ..
    } = &desc.kind
    else {
        return None;
    };
    if args.len() != 2 {
        return None;
    }
    let transparent = desc.js.transparent?;
    let (pair_ty, is_global) = vec_elem_and_global(table, transparent.ty)?;
    Some(MapEntriesInfo {
        vec_ty: transparent.ty,
        pair_ty,
        key_ty: args[0],
        val_ty: args[1],
        is_global,
    })
}

fn set_entries_info(table: &TypeTable, ty: TypeId) -> Option<SetEntriesInfo> {
    let desc = table.get(ty)?;
    if !matches!(
        desc.meta.boundary_kind,
        BoundaryKind::JsSetEntries | BoundaryKind::JsBTreeSetEntries
    ) {
        return None;
    }
    let TypeKind::Adt {
        form: NominalForm::Struct,
        args,
        ..
    } = &desc.kind
    else {
        return None;
    };
    if args.len() != 1 {
        return None;
    }
    let transparent = desc.js.transparent?;
    let (elem_ty, is_global) = vec_elem_and_global(table, transparent.ty)?;
    Some(SetEntriesInfo {
        vec_ty: transparent.ty,
        elem_ty,
        is_global,
    })
}

fn box_info(table: &TypeTable, ty: TypeId) -> Option<BoxInfo> {
    let desc = table.get(ty)?;
    if desc.meta.boundary_kind != BoundaryKind::Box {
        return None;
    }
    if desc.meta.allocator == AllocatorIdentity::Custom {
        return None;
    }
    let TypeKind::Adt { args, .. } = &desc.kind else {
        return None;
    };
    let inner_ty = *args.first()?;
    let inner_desc = table.get(inner_ty)?;
    if !inner_desc.layout.sized {
        return None;
    }
    let is_zst = inner_desc.layout.zst;
    let elem_size = inner_desc.layout.size.unwrap_or(1).max(1);
    let elem_align = inner_desc.layout.align.unwrap_or(1).max(1);
    let array_len = match table.get(table.peeled(inner_ty)).map(|d| &d.kind) {
        Some(TypeKind::Array { length, .. }) => Some(*length),
        _ => None,
    };
    Some(BoxInfo {
        inner_ty,
        is_zst,
        elem_size,
        elem_align,
        array_len,
    })
}

fn mires_js_hashmap_info(table: &TypeTable, ty: TypeId) -> Option<MiresJsHashMapInfo> {
    let desc = table.get(ty)?;
    if desc.meta.boundary_kind != BoundaryKind::HostHashMap {
        return None;
    }
    let TypeKind::Adt {
        form: NominalForm::Struct,
        args,
        ..
    } = &desc.kind
    else {
        return None;
    };
    if args.len() != 2 {
        return None;
    }
    Some(MiresJsHashMapInfo {
        key_ty: args[0],
        val_ty: args[1],
    })
}

fn mires_js_hashset_info(table: &TypeTable, ty: TypeId) -> Option<MiresJsHashSetInfo> {
    let desc = table.get(ty)?;
    if desc.meta.boundary_kind != BoundaryKind::HostHashSet {
        return None;
    }
    let TypeKind::Adt {
        form: NominalForm::Struct,
        args,
        ..
    } = &desc.kind
    else {
        return None;
    };
    if args.len() != 1 {
        return None;
    }
    Some(MiresJsHashSetInfo { elem_ty: args[0] })
}

fn std_hashmap_info(table: &TypeTable, interns: &Interns, ty: TypeId) -> Option<StdHashMapInfo> {
    let peeled = table.peeled(ty);
    let desc = table.get(peeled)?;
    if desc.meta.boundary_kind != BoundaryKind::StdHashMap {
        return None;
    }
    let TypeKind::Adt {
        form: NominalForm::Struct,
        variants,
        ..
    } = &desc.kind
    else {
        return None;
    };
    let [variant] = variants.as_slice() else {
        return None;
    };
    let mut slots_field = None;
    let mut has_len = false;
    let mut has_tombstones = false;
    for field in &variant.fields {
        match field_key_str(interns, field.key).as_deref() {
            Some("slots") => slots_field = Some((field.key, field.ty)),
            Some("len") => has_len = true,
            Some("tombstones") => has_tombstones = true,
            _ => {}
        }
    }
    if !has_len || !has_tombstones {
        return None;
    }
    let (slots_field_key, slots_vec_ty) = slots_field?;
    let (slot_ty_raw, slots_is_global) = vec_elem_and_global(table, slots_vec_ty)?;
    let slot_ty = table.peeled(slot_ty_raw);
    let slot_desc = table.get(slot_ty)?;
    let TypeKind::Adt {
        form: NominalForm::Enum,
        variants: slot_variants,
        ..
    } = &slot_desc.kind
    else {
        return None;
    };
    let slot_repr = table.enum_repr(slot_ty)?;
    let (occupied_idx, occupied_variant) = slot_variants
        .iter()
        .enumerate()
        .find(|(_, v)| interns.str(v.name) == Some("Occupied"))?;
    let mut key_field = None;
    let mut val_field = None;
    for field in &occupied_variant.fields {
        match field_key_str(interns, field.key).as_deref() {
            Some("key") => key_field = Some((field.key, field.ty)),
            Some("value") => val_field = Some((field.key, field.ty)),
            _ => {}
        }
    }
    let (key_field_key, key_ty) = key_field?;
    let (val_field_key, val_ty) = val_field?;
    Some(StdHashMapInfo {
        slots_field_key,
        slots_vec_ty,
        slots_is_global,
        slot_ty,
        slot_repr,
        occupied_idx: occupied_idx as u32,
        key_field_key,
        key_ty,
        val_field_key,
        val_ty,
    })
}

fn std_hashset_info(table: &TypeTable, interns: &Interns, ty: TypeId) -> Option<StdHashSetInfo> {
    let peeled = table.peeled(ty);
    let desc = table.get(peeled)?;
    if desc.meta.boundary_kind != BoundaryKind::StdHashSet {
        return None;
    }
    let TypeKind::Adt {
        form: NominalForm::Struct,
        variants,
        ..
    } = &desc.kind
    else {
        return None;
    };
    let [variant] = variants.as_slice() else {
        return None;
    };
    let map_field = variant
        .fields
        .iter()
        .find(|f| field_key_str(interns, f.key).as_deref() == Some("map"))
        .or_else(|| variant.fields.iter().find(|f| !table.is_zst(f.ty)))?;
    let map = std_hashmap_info(table, interns, map_field.ty)?;
    Some(StdHashSetInfo {
        map_field_key: map_field.key,
        map,
    })
}

/// Finds the exact `Option<val_ty>` descriptor used inside `mires_js::collections::map::MapEntry<V>`
/// when present in `table`.
pub(super) fn find_map_entry_option(
    table: &TypeTable,
    interns: &Interns,
    val_ty: TypeId,
) -> Option<OptionInfo> {
    for desc in table.descriptors() {
        if desc.meta.boundary != PinnedBoundary::Host {
            continue;
        }
        let TypeKind::Adt {
            form: NominalForm::Struct,
            args,
            variants,
            ..
        } = &desc.kind
        else {
            continue;
        };
        let [variant] = variants.as_slice() else {
            continue;
        };
        if interns.str(variant.name) == Some("MapEntry") && args.first().copied() == Some(val_ty) {
            if let Some(field) = variant
                .fields
                .iter()
                .find(|f| field_key_str(interns, f.key).as_deref() == Some("value"))
            {
                if let Some(opt) = option_info(table, interns, field.ty) {
                    return Some(opt);
                }
            }
        }
    }
    for desc in table.descriptors() {
        if let Some(opt) = option_info(table, interns, desc.id) {
            if opt.inner_ty == val_ty {
                return Some(opt);
            }
        }
    }
    None
}

fn vec_elem_and_global(table: &TypeTable, ty: TypeId) -> Option<(TypeId, bool)> {
    let desc = table.get(ty)?;
    if desc.meta.boundary_kind != BoundaryKind::Vec {
        return None;
    }
    if desc.meta.allocator == AllocatorIdentity::Custom {
        return None;
    }
    let TypeKind::Adt { args, .. } = &desc.kind else {
        return None;
    };
    let elem = *args.first()?;
    Some((elem, desc.meta.allocator == AllocatorIdentity::Global))
}

fn option_info(table: &TypeTable, interns: &Interns, ty: TypeId) -> Option<OptionInfo> {
    let peeled = table.peeled(ty);
    let desc = table.get(peeled)?;
    if desc.meta.boundary_kind != BoundaryKind::Option {
        return None;
    }
    let TypeKind::Adt {
        form: NominalForm::Enum,
        variants,
        ..
    } = &desc.kind
    else {
        return None;
    };
    if variants.len() != 2 {
        return None;
    }
    let mut none_idx = None;
    let mut some_idx = None;
    for (idx, variant) in variants.iter().enumerate() {
        match interns.str(variant.name) {
            Some("None") if variant.fields.is_empty() => none_idx = Some(idx as u32),
            Some("Some") if variant.fields.len() == 1 => some_idx = Some(idx as u32),
            _ => return None,
        }
    }
    let (none_idx, some_idx) = (none_idx?, some_idx?);
    let some_field = variants[some_idx as usize].fields.first()?;
    let repr = table.enum_repr(peeled)?;
    Some(OptionInfo {
        ty: peeled,
        none_idx,
        some_idx,
        some_field_key: some_field.key,
        inner_ty: some_field.ty,
        repr,
    })
}

fn result_info(table: &TypeTable, interns: &Interns, ty: TypeId) -> Option<ResultInfo> {
    let peeled = table.peeled(ty);
    let desc = table.get(peeled)?;
    if desc.meta.boundary_kind != BoundaryKind::Result {
        return None;
    }
    let TypeKind::Adt {
        form: NominalForm::Enum,
        variants,
        ..
    } = &desc.kind
    else {
        return None;
    };
    if variants.len() != 2 {
        return None;
    }
    let (ok_idx, err_idx) = if variants[0].result_ok {
        (0u32, 1u32)
    } else if variants[1].result_ok {
        (1u32, 0u32)
    } else {
        let n0 = interns.str(variants[0].name);
        let n1 = interns.str(variants[1].name);
        match (n0, n1) {
            (Some("Ok"), Some("Err")) => (0u32, 1u32),
            (Some("Err"), Some("Ok")) => (1u32, 0u32),
            _ => return None,
        }
    };
    let ok_field = variants[ok_idx as usize].fields.first()?;
    let err_field = variants[err_idx as usize].fields.first()?;
    let repr = table.enum_repr(peeled)?;
    Some(ResultInfo {
        ty: peeled,
        ok_idx,
        err_idx,
        ok_field_key: ok_field.key,
        ok_ty: ok_field.ty,
        err_field_key: err_field.key,
        err_ty: err_field.ty,
        repr,
    })
}

pub(super) fn struct_fields(table: &TypeTable, ty: TypeId) -> Option<&[FieldDescriptor]> {
    let desc = table.get(table.peeled(ty))?;
    let TypeKind::Adt {
        form: NominalForm::Struct,
        variants,
        ..
    } = &desc.kind
    else {
        return None;
    };
    let [variant] = variants.as_slice() else {
        return None;
    };
    Some(&variant.fields)
}

pub(super) fn field_key_str(interns: &Interns, key: FieldKey) -> Option<String> {
    match key {
        FieldKey::Name(id) => interns.str(id).map(str::to_owned),
        FieldKey::Index(i) => Some(format!("_{i}")),
        FieldKey::Transparent => None,
    }
}

/// Extracts `(vec_field_key, vec_ty, extra_zst_keys)` from an `alloc::string::String` descriptor.
pub(super) fn string_vec_field(
    table: &TypeTable,
    interns: &Interns,
    str_ty: TypeId,
) -> (String, Option<TypeId>, Vec<String>) {
    if let Some(fields) = struct_fields(table, str_ty) {
        let mut vec_field = None;
        let mut extras = Vec::new();
        for f in fields {
            let Some(name) = field_key_str(interns, f.key) else {
                continue;
            };
            if vec_field.is_none() && (name == "vec" || !table.is_zst(f.ty)) {
                vec_field = Some((name, f.ty));
            } else {
                extras.push(name);
            }
        }
        if let Some((name, vec_ty)) = vec_field {
            return (name, Some(vec_ty), extras);
        }
    }
    ("vec".to_owned(), None, Vec::new())
}

/// Inspects a `Vec<T>` type descriptor to discover the exact field keys of `Vec`, `RawVec`, and
/// `RawVecInner`, falling back to standard `alloc` names when simplified descriptors are used.
pub(super) fn raw_vec_layout(table: &TypeTable, interns: &Interns, vec_ty: TypeId) -> RawVecLayout {
    let default = || RawVecLayout {
        buf_key: "buf".to_owned(),
        len_key: "len".to_owned(),
        vec_extra_keys: Vec::new(),
        inner_key: Some("inner".to_owned()),
        raw_extra_keys: vec!["_marker".to_owned()],
        ptr_key: "ptr".to_owned(),
        cap_key: "cap".to_owned(),
        inner_extra_keys: vec!["alloc".to_owned()],
    };
    let Some(vec_fields) = struct_fields(table, vec_ty) else {
        return default();
    };
    let mut buf_field = None;
    let mut len_key = None;
    let mut vec_extra_keys = Vec::new();
    for field in vec_fields {
        let Some(name) = field_key_str(interns, field.key) else {
            continue;
        };
        if name == "len" {
            len_key = Some(name);
        } else if name == "buf" {
            buf_field = Some((name, field.ty));
        } else {
            vec_extra_keys.push(name);
        }
    }
    let (Some((buf_key, buf_ty)), Some(len_key)) = (buf_field, len_key) else {
        return default();
    };
    let Some(raw_fields) = struct_fields(table, buf_ty) else {
        return default();
    };
    // Check whether `RawVec` directly holds `{ ptr, cap }` or wraps `inner: RawVecInner`.
    let has_direct_ptr = raw_fields
        .iter()
        .any(|f| field_key_str(interns, f.key).as_deref() == Some("ptr"));
    if has_direct_ptr {
        let mut ptr_key = "ptr".to_owned();
        let mut cap_key = "cap".to_owned();
        let mut inner_extra_keys = Vec::new();
        for f in raw_fields {
            let Some(name) = field_key_str(interns, f.key) else {
                continue;
            };
            if name == "ptr" {
                ptr_key = name;
            } else if name == "cap" {
                cap_key = name;
            } else {
                inner_extra_keys.push(name);
            }
        }
        return RawVecLayout {
            buf_key,
            len_key,
            vec_extra_keys,
            inner_key: None,
            raw_extra_keys: Vec::new(),
            ptr_key,
            cap_key,
            inner_extra_keys,
        };
    }
    let mut inner_field = None;
    let mut raw_extra_keys = Vec::new();
    for f in raw_fields {
        let Some(name) = field_key_str(interns, f.key) else {
            continue;
        };
        if name == "inner" {
            inner_field = Some((name, f.ty));
        } else {
            raw_extra_keys.push(name);
        }
    }
    let Some((inner_key, inner_ty)) = inner_field else {
        return default();
    };
    let mut ptr_key = "ptr".to_owned();
    let mut cap_key = "cap".to_owned();
    let mut inner_extra_keys = Vec::new();
    if let Some(inner_fields) = struct_fields(table, inner_ty) {
        for f in inner_fields {
            let Some(name) = field_key_str(interns, f.key) else {
                continue;
            };
            if name == "ptr" {
                ptr_key = name;
            } else if name == "cap" {
                cap_key = name;
            } else {
                inner_extra_keys.push(name);
            }
        }
    }
    RawVecLayout {
        buf_key,
        len_key,
        vec_extra_keys,
        inner_key: Some(inner_key),
        raw_extra_keys,
        ptr_key,
        cap_key,
        inner_extra_keys,
    }
}

impl RawVecLayout {
    pub(super) fn build_object(&self, ptr: Expr, cap: Expr, len: Expr) -> Expr {
        let mut inner_entries = vec![(self.ptr_key.clone(), ptr), (self.cap_key.clone(), cap)];
        for key in &self.inner_extra_keys {
            inner_entries.push((key.clone(), jsast::undefined()));
        }
        let inner_obj = jsast::object(inner_entries);
        let buf_obj = match &self.inner_key {
            Some(inner_key) => {
                let mut raw_entries = vec![(inner_key.clone(), inner_obj)];
                for key in &self.raw_extra_keys {
                    raw_entries.push((key.clone(), jsast::undefined()));
                }
                jsast::object(raw_entries)
            }
            None => inner_obj,
        };
        let mut vec_entries = vec![(self.buf_key.clone(), buf_obj), (self.len_key.clone(), len)];
        for key in &self.vec_extra_keys {
            vec_entries.push((key.clone(), jsast::undefined()));
        }
        jsast::object(vec_entries)
    }

    pub(super) fn ptr_expr(&self, vec_expr: Expr) -> Expr {
        let buf = jsast::member(vec_expr, self.buf_key.clone());
        let inner = match &self.inner_key {
            Some(inner_key) => jsast::member(buf, inner_key.clone()),
            None => buf,
        };
        jsast::member(inner, self.ptr_key.clone())
    }

    pub(super) fn len_expr(&self, vec_expr: Expr) -> Expr {
        jsast::member(vec_expr, self.len_key.clone())
    }
}
