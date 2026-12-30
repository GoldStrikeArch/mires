//! Whole-program and per-function eligibility & boundary scanning for link-time enum
//! representation specialization, newtype erasure, deep-immutability, and Smi `u32` fields.

use std::collections::{BTreeMap, BTreeSet};

use mires_marker_abi::host::{HostIntrinsic, MapIntrinsic};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    BlockId, Body, BodySemantic, BorrowKind, Call, CallSemantic, Callee, CastKind, ConstTree,
    Constant, DropGlue, FnBody, GlobalReference, HostPayload, ItemId, LocalId, LocalRole, Operand,
    OperandKind, Place, Projection, Rvalue, StandardOperation, Statement, StatementKind, StaticRef,
    StaticStep, Terminator, TypeId, Unwind,
};
use mires_object::jir::types::{
    AdtKind, AllocatorIdentity, BoundaryKind, FieldKey, IntWidth, IteratorIdentity, NominalAbi,
    PinnedBoundary, PointerForm, TypeDescriptor, TypeKind, TypeTable, WireEnumRepr,
};
use mires_object::object::ItemKind;

use crate::analysis::type_escape::{
    child_escape_flags, descriptor_escape_flags, for_each_child_type, is_js_boundary_item,
    lookup_desc, peel_global, ChildTypeMode, TypeCycleGuard, TypeEscapeAudit, TypeEscapeFlags,
};
use crate::item::{JsName, LinkItem};
use crate::opt::pass_config::PassConfig;
use crate::opts::Opts;
use crate::plan::smi_fields::{
    check_smi_cast_safety, SmiCastSafety, SmiEscapeSink, SmiFuncScanner, SmiScanState,
};
use crate::ptr_key::InternsKey;

use super::analyze::{is_zst_global, single_non_zst_field};

const FLAG_BITS: [(u32, TypeEscapeFlags); 13] = [
    (1 << 0, TypeEscapeFlags::EXPORTED),
    (1 << 1, TypeEscapeFlags::HOST_BOUNDARY),
    (1 << 2, TypeEscapeFlags::REPR_C),
    (1 << 3, TypeEscapeFlags::VTABLE_CONCRETE),
    (1 << 4, TypeEscapeFlags::RAW_PTR_TAKEN),
    (1 << 5, TypeEscapeFlags::TRANSMUTED),
    (1 << 6, TypeEscapeFlags::UNSAFE_CELL),
    (1 << 7, TypeEscapeFlags::STATIC_INIT),
    (1 << 8, TypeEscapeFlags::UNLOWERED_REF),
    (1 << 9, TypeEscapeFlags::MUTATED),
    (1 << 10, TypeEscapeFlags::NEWTYPE_PINNED),
    (1 << 11, TypeEscapeFlags::TAGGED_INT_DISQUALIFIED),
    (1 << 12, TypeEscapeFlags::REF_ADDR_OBSERVED),
];

/// Encodes [`TypeEscapeFlags`] into a stable wire bitmask (`u32`).
pub(super) fn flags_to_bits(flags: TypeEscapeFlags) -> u32 {
    let mut bits = 0u32;
    for &(bit, flag) in &FLAG_BITS {
        if flags.contains(flag) {
            bits |= bit;
        }
    }
    bits
}

/// Decodes a wire bitmask (`u32`) back into [`TypeEscapeFlags`].
pub(super) fn bits_to_flags(bits: u32) -> TypeEscapeFlags {
    let mut flags = TypeEscapeFlags::NONE;
    for &(bit, flag) in &FLAG_BITS {
        if (bits & bit) != 0 {
            flags.insert(flag);
        }
    }
    flags
}

/// Builds `ItemId -> item name` from S2 `ItemSummary` metadata (falling back to decoded `Body`).
pub(super) fn build_items_by_id(table: &BTreeMap<JsName, LinkItem>) -> BTreeMap<ItemId, &str> {
    table
        .values()
        .filter_map(|item| {
            let id = item
                .jir
                .summary()
                .and_then(|s| s.key.item)
                .or_else(|| item.jir.body_item_id())?;
            Some((id, item.name.as_str()))
        })
        .collect()
}

/// Builds `dropped_ty -> drop_glue name` using S2 `ThinSummary::drop_glue_ty` when present
/// and falling back to decoded `BodySemantic::DropGlue`.
///
/// Indexes both raw `ty` and `peel_global(ty, global_types)`, preferring items in `offered_set`
/// so a non-offered dead drop glue never shadows an offered one for the same type.
pub(super) fn build_drop_glue_by_ty<'a>(
    table: &'a BTreeMap<JsName, LinkItem>,
    offered_set: &BTreeSet<&str>,
    global_types: &BTreeMap<TypeId, TypeDescriptor>,
) -> BTreeMap<TypeId, &'a str> {
    let mut out: BTreeMap<TypeId, &'a str> = BTreeMap::new();
    let mut insert_pref = |key: TypeId, name: &'a str, is_offered: bool| match out.get(&key) {
        Some(&prev) if offered_set.contains(prev) && !is_offered => {}
        _ => {
            out.insert(key, name);
        }
    };
    for item in table.values() {
        let Some(ty) = item
            .jir
            .summary()
            .and_then(|s| s.thin())
            .and_then(|t| t.drop_glue_ty())
            .or_else(|| {
                if let BodySemantic::DropGlue { ty, .. } = item.jir.semantic()? {
                    Some(ty)
                } else {
                    None
                }
            })
        else {
            continue;
        };
        let name = item.name.as_str();
        let is_offered = offered_set.contains(name);
        let peeled = peel_global(ty, global_types);
        insert_pref(peeled, name, is_offered);
        if ty != peeled {
            insert_pref(ty, name, is_offered);
        }
    }
    out
}

/// Extracts `(fn_ty -> [input_tys..., output_ty])` edges from every `FnDef`/`FnPtr` descriptor in
/// `interns` so global transitive closure propagation preserves signature edges without retaining
/// `SigId` tables.
pub(super) fn collect_interns_fn_sig_edges(
    interns: &Interns,
    out: &mut BTreeMap<TypeId, BTreeSet<TypeId>>,
) {
    for desc in interns.types.iter() {
        let (TypeKind::FnDef { sig, .. } | TypeKind::FnPtr { sig }) = desc.kind else {
            continue;
        };
        let Some(sig_desc) = interns.sig(sig) else {
            continue;
        };
        let entry = out.entry(desc.id).or_default();
        entry.extend(sig_desc.inputs.iter().copied());
        entry.insert(sig_desc.output);
    }
}

/// Extracts `(val_ty, option_ty)` pairs from `PinnedBoundary::Host` `MapEntry<V>` descriptors in
/// `interns`.
pub(super) fn collect_interns_map_entry_options(
    interns: &Interns,
    out: &mut BTreeSet<(TypeId, TypeId)>,
) {
    for desc in interns.types.iter() {
        if desc.boundary() != PinnedBoundary::Host {
            continue;
        }
        let TypeKind::Adt {
            args,
            kind: AdtKind::Struct { name, fields, .. },
            ..
        } = &desc.kind
        else {
            continue;
        };
        if interns.str(*name) != Some("MapEntry") {
            continue;
        }
        let Some(&val_ty) = args.first() else {
            continue;
        };
        if let Some(field) = fields
            .iter()
            .find(|f| matches!(f.key, FieldKey::Name(id) if interns.str(id) == Some("value")))
        {
            out.insert((val_ty, field.ty));
        }
    }
}

/// Returns the inner payload `TypeId` when `host_payload` is a valid `#[js(nullable)]` extern
/// descriptor (`ReturnKind::Nullable`) whose destination peels to a standard 2-variant
/// `Option<T>` (`BoundaryKind::Option` with `"Some"` and `"None"` variants).
///
/// `lower::js::host::nullable_with_guarantee` constructs the outer `Option<T>` through
/// `value::enum_value` (which supports `NullNiche`, `ZeroNicheU32`, and `Tag`) and only passes
/// the inner payload `T` through `boundary_value_with_guarantee`. Therefore the outer `Option<T>`
/// only needs `EXPORTED` (allowing `NullNiche`/`ZeroNicheU32` when `T` is eligible) while `T`
/// itself receives the full `HOST_BOUNDARY` closure. Any non-`Nullable` descriptor, malformed
/// descriptor, or non-`Option` destination returns `None` so callers fail closed to
/// `HOST_BOUNDARY`.
pub(super) fn nullable_extern_option_inner(
    host_payload: Option<&HostPayload>,
    dest_ty: TypeId,
    local: &TypeTable,
    global_types: &BTreeMap<TypeId, TypeDescriptor>,
    interns: &Interns,
) -> Option<TypeId> {
    let Some(HostPayload::Extern(bytes_id)) = host_payload else {
        return None;
    };
    let raw = interns.bytes(*bytes_id)?;
    let text = std::str::from_utf8(raw).ok()?;
    let desc = crate::descriptor::Descriptor::decode(text).ok()?;
    if desc.return_kind() != crate::descriptor::ReturnKind::Nullable {
        return None;
    }
    let mut peeled = dest_ty;
    let mut guard = TypeCycleGuard::default();
    while guard.insert(peeled) {
        let td = lookup_desc(peeled, local, global_types)?;
        if let Some(inner) = td.js.transparent {
            peeled = inner.ty;
        } else {
            break;
        }
    }
    let td = lookup_desc(peeled, local, global_types)?;
    if td.boundary_kind() != BoundaryKind::Option {
        return None;
    }
    let TypeKind::Adt {
        args,
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &td.kind
    else {
        return None;
    };
    if variants.len() != 2 {
        return None;
    }
    let has_some = variants.iter().any(|v| interns.str(v.name) == Some("Some"));
    let has_none = variants.iter().any(|v| interns.str(v.name) == Some("None"));
    if !has_some || !has_none {
        return None;
    }
    args.first().copied()
}

/// Bitmask summarizing single-payload `"_0"` JS key shape for a 2-variant
/// `WireEnumRepr::Tag { fieldless: false }` enum, computed while `Interns` strings are in hand:
/// - `ENUM_SHAPE_V0_SINGLE_IS_0` (`1 << 0`): variant 0's sole non-ZST field has JS key `"_0"`.
/// - `ENUM_SHAPE_V1_SINGLE_IS_0` (`1 << 1`): variant 1's sole non-ZST field has JS key `"_0"`.
pub(super) const ENUM_SHAPE_V0_SINGLE_IS_0: u8 = 1 << 0;
pub(super) const ENUM_SHAPE_V1_SINGLE_IS_0: u8 = 1 << 1;

/// Extracts the single-payload `"_0"` JS key shape of `desc` using `interns`, returning `None`
/// if any variant field descriptor is absent from `interns.types`.
pub(super) fn compute_enum_key_shape(desc: &TypeDescriptor, interns: &Interns) -> Option<u8> {
    if !matches!(
        desc.js.enum_repr(),
        Some(WireEnumRepr::Tag { fieldless: false })
    ) || desc.tag_key().is_some()
    {
        return Some(0);
    }
    let TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &desc.kind
    else {
        return Some(0);
    };
    if variants.len() != 2 {
        return Some(0);
    }
    for v in variants {
        for f in &v.fields {
            interns.types.get(f.ty)?;
        }
    }
    let mut shape = 0u8;
    for (vi, bit) in [
        (
            mires_object::jir::types::VariantIdx(0),
            ENUM_SHAPE_V0_SINGLE_IS_0,
        ),
        (
            mires_object::jir::types::VariantIdx(1),
            ENUM_SHAPE_V1_SINGLE_IS_0,
        ),
    ] {
        let mut single: Option<FieldKey> = None;
        let mut multi = false;
        for f in &variants[vi].fields {
            if interns.types.is_zst(f.ty) {
                continue;
            }
            if single.is_some() {
                multi = true;
                break;
            }
            single = Some(f.key);
        }
        if !multi {
            if let Some(FieldKey::Name(str_id)) = single {
                if interns.str(str_id) == Some("_0") {
                    shape |= bit;
                }
            }
        }
    }
    Some(shape)
}

/// Collects tuple-field JS key shapes for all eligible enums in `interns` (`0` conflicts fail
/// closed).
pub(super) fn collect_interns_enum_key_shapes(interns: &Interns, out: &mut BTreeMap<TypeId, u8>) {
    for desc in interns.types.iter() {
        let Some(shape) = compute_enum_key_shape(desc, interns) else {
            continue;
        };
        if shape == 0 {
            continue;
        }
        out.entry(desc.id)
            .and_modify(|prev| {
                if *prev != shape {
                    *prev = 0;
                }
            })
            .or_insert(shape);
    }
}

/// Collects tuple-field JS key shapes across all unique `Interns` in `table`.
pub(super) fn collect_table_enum_key_shapes(
    table: &BTreeMap<JsName, LinkItem>,
) -> BTreeMap<TypeId, u8> {
    let mut seen_interns: BTreeSet<InternsKey<'_>> = BTreeSet::new();
    let mut out = BTreeMap::new();
    for item in table.values() {
        let Some(interns) = item.jir.interns() else {
            continue;
        };
        if seen_interns.insert(InternsKey::of(interns)) {
            collect_interns_enum_key_shapes(interns, &mut out);
        }
    }
    out.retain(|_, v| *v != 0);
    out
}

/// Collects all `(val_ty, option_ty)` `MapEntry<V>` pairs across unique `Interns` in `table`.
pub(super) fn collect_table_map_entry_options(
    table: &BTreeMap<JsName, LinkItem>,
) -> Vec<(TypeId, TypeId)> {
    let mut seen_interns: BTreeSet<InternsKey<'_>> = BTreeSet::new();
    let mut out = BTreeSet::new();
    for item in table.values() {
        let Some(interns) = item.jir.interns() else {
            continue;
        };
        if seen_interns.insert(InternsKey::of(interns)) {
            collect_interns_map_entry_options(interns, &mut out);
        }
    }
    out.into_iter().collect()
}

/// Pins every compiler-recognized container, boundary kind, or iterator struct and its field types
/// against link-time newtype erasure so hardcoded lowering paths never lose expected field names.
pub(super) fn apply_global_descriptor_pins(
    global_types: &BTreeMap<TypeId, TypeDescriptor>,
    audit: &mut TypeEscapeAudit,
) {
    for desc in global_types.values() {
        if desc.candidate().is_special_repr()
            || desc.boundary_kind() != BoundaryKind::None
            || desc.iterator() != IteratorIdentity::None
        {
            audit.mark_direct(desc.id, TypeEscapeFlags::NEWTYPE_PINNED);
            if let TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } = &desc.kind
            {
                for f in fields {
                    audit.mark_direct(f.ty, TypeEscapeFlags::NEWTYPE_PINNED);
                    audit.mark_direct(
                        peel_global(f.ty, global_types),
                        TypeEscapeFlags::NEWTYPE_PINNED,
                    );
                }
            }
        }
    }
}

/// Whether `desc` is a representation-opaque host handle wrapper whose generic arguments /
/// `PhantomData` fields are never exposed across `EXPORTED` or `HOST_BOUNDARY` edges:
/// - `BoundaryKind::HostBox` (`mires::HostBox<T>`), or
/// - `BoundaryKind::Opaque` (`#[js_opaque]`, e.g. `Component<P>`, `Context<T>`, `NodeRef<T>`)
///   when `#[repr(transparent)]` over a `PinnedBoundary::Host` handle (`HostHandle`), so all
///   remaining fields and generic arguments are zero-sized phantom data.
#[inline]
pub(super) fn is_host_opaque_boundary(desc: &TypeDescriptor) -> bool {
    desc.boundary_kind() == BoundaryKind::HostBox
        || (desc.boundary_kind() == BoundaryKind::Opaque
            && desc.boundary() == PinnedBoundary::Host
            && desc.js.transparent.is_some())
}

/// Whether `item` is a non-exported, compiler-lowered JS codec/marshal body
/// (`#[derive(ToJs, FromJs)]` or `mires.export.{tojs,fromjs}.v1`) whose entire JS body is
/// synthesized directly by `export_boundary` from the active `TypeTable`.
///
/// Such items always convert `BoundaryKind::Option` via `option_rust_to_js` / `option_js_to_rust`
/// (`enum_variant_test` / `value::enum_value`), so seeding `EXPORTED` without `HOST_BOUNDARY`
/// keeps containing structs/newtypes/other enums pinned while letting internal `Option<T>` still
/// specialize to `NullNiche` / `ZeroNicheU32`.
#[inline]
pub(super) fn is_compiler_codec_only_item(
    item: &LinkItem,
    body: &Body,
    item_is_offered: bool,
) -> bool {
    item_is_offered
        && !item.linkage.is_exported()
        && item.kind != ItemKind::Import
        && item.dts.is_none()
        && matches!(
            body.semantic(),
            Some(
                BodySemantic::JsCodecToJs
                    | BodySemantic::JsCodecFromJs
                    | BodySemantic::JsMarshalToJs
                    | BodySemantic::JsMarshalFromJs
            )
        )
}

/// Whether `item` is an offered `#[js_export]` / `#[js_export(unchecked)]` function whose JS
/// boundary facade is synthesized by `link::facades` via `export_boundary`.
///
/// Matches the exact eligibility predicate in `link/facades.rs`: every argument and return
/// subtree that `export_boundary` actively marshals converts `BoundaryKind::Option` against the
/// active `TypeTable` (including `NullNiche` / `ZeroNicheU32`), so those subtrees only need
/// `EXPORTED` (not `HOST_BOUNDARY`). Any unmarshaled subtree (such as `&Option<T>`, `&mut T`,
/// raw pointers, incoming `StdHashMap`, `BTreeMap`, `JsCallback`, `Union`, `#[repr(C)]`, etc.)
/// still receives `HOST_BOUNDARY` via [`collect_unmarshaled_js_export_roots`], and the function's
/// MIR body is still scanned normally.
#[inline]
pub(super) fn is_marshaled_js_export_item(
    item: &LinkItem,
    body: &Body,
    item_is_offered: bool,
) -> bool {
    let Some(fn_body) = body.as_fn() else {
        return false;
    };
    let sig = &fn_body.signature;
    let expected_params = sig.arguments.len() + usize::from(sig.abi.caller_location);
    item_is_offered
        && item.linkage.is_exported()
        && item.kind != ItemKind::Import
        && fn_body.semantic.is_js_export()
        && sig.abi.spread.is_none()
        && usize::from(sig.abi.parameters) == expected_params
}

/// Whether `item` is a non-exported, compiler-lowered `BodySemantic::JsExportOut` async return
/// helper whose entire JS body is synthesized by `lower_export_out_body` (`export_boundary`
/// `RustToJs` on its single argument).
#[inline]
pub(super) fn is_marshaled_js_export_out_item(
    item: &LinkItem,
    body: &Body,
    item_is_offered: bool,
) -> bool {
    let Some(fn_body) = body.as_fn() else {
        return false;
    };
    let sig = &fn_body.signature;
    item_is_offered
        && !item.linkage.is_exported()
        && item.kind != ItemKind::Import
        && item.dts.is_none()
        && fn_body.semantic == BodySemantic::JsExportOut
        && sig.abi.spread.is_none()
        && sig.arguments.len() == 1
}

fn is_boundary_string_key_ty(local: &TypeTable, ty: TypeId) -> bool {
    let Some(desc) = local.get(ty) else {
        return false;
    };
    if desc.boundary_kind() == BoundaryKind::String {
        return true;
    }
    let peeled = local.peeled(ty);
    match local.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Str) => true,
        Some(TypeKind::Reference {
            pointee,
            mutable: false,
        }) => {
            local.pointer_form(peeled) == Some(PointerForm::Str)
                || local
                    .get(local.peeled(*pointee))
                    .is_some_and(|d| d.kind == TypeKind::Str)
        }
        _ => false,
    }
}

/// True when `&pointee` is guaranteed to remain `PointerForm::Thin` even after `enum_repr`
/// specialization so `export_boundary::classify::canonical_key_for` always peels it.
fn thin_ref_pointee_stays_indirect(local: &TypeTable, pointee: TypeId) -> bool {
    let peeled = local.peeled(pointee);
    let Some(desc) = local.get(peeled) else {
        return false;
    };
    if !desc.js.is_indirect || desc.js.transparent.is_some() || desc.abi() == NominalAbi::C {
        return false;
    }
    if matches!(
        desc.boundary_kind(),
        BoundaryKind::String
            | BoundaryKind::Vec
            | BoundaryKind::HostHashMap
            | BoundaryKind::HostHashSet
            | BoundaryKind::StdHashMap
            | BoundaryKind::StdHashSet
    ) {
        return true;
    }
    match &desc.kind {
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => fields.iter().filter(|f| !local.is_zst(f.ty)).count() >= 2,
        TypeKind::Tuple(elems) => elems.iter().filter(|&&e| !local.is_zst(e)).count() >= 2,
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Str
        | TypeKind::Never
        | TypeKind::Array { .. }
        | TypeKind::Slice(_)
        | TypeKind::Reference { .. }
        | TypeKind::RawPointer { .. }
        | TypeKind::Adt { .. }
        | TypeKind::Pattern(_)
        | TypeKind::Opaque
        | TypeKind::FnDef { .. }
        | TypeKind::FnPtr { .. }
        | TypeKind::Dynamic { .. }
        | TypeKind::Closure { .. }
        | TypeKind::Coroutine(_)
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Foreign(_) => false,
    }
}

/// Walks a `#[js_export]` signature type in direction `rust_to_js` and collects every subtree root
/// that `export_boundary` leaves as `MarshalPlan::Identity` (or cannot guarantee to convert
/// recursively), so callers can fail closed by seeding `HOST_BOUNDARY` on those subtrees.
#[expect(
    clippy::too_many_lines,
    reason = "exhaustive TypeKind and ADT boundary classification mirroring export_boundary::plan_type"
)]
pub(super) fn collect_unmarshaled_boundary_roots(
    root_ty: TypeId,
    rust_to_js: bool,
    local: &TypeTable,
    out: &mut Vec<TypeId>,
) {
    let mut visited = BTreeSet::new();
    let mut stack = vec![root_ty];
    while let Some(ty) = stack.pop() {
        if !visited.insert(ty) {
            continue;
        }
        let Some(desc) = local.get(ty) else {
            out.push(ty);
            continue;
        };
        if desc.layout.is_zst() {
            continue;
        }
        if is_host_opaque_boundary(desc) {
            continue;
        }
        if desc.js.crosses_transparent_union || desc.abi() == NominalAbi::C {
            out.push(ty);
            continue;
        }
        match desc.boundary_kind() {
            BoundaryKind::Option => {
                if let TypeKind::Adt {
                    kind: AdtKind::Enum { variants, .. },
                    ..
                } = &desc.kind
                {
                    if variants.len() == 2 {
                        let mut unit_count = 0usize;
                        let mut payload_ty = None;
                        for v in variants {
                            let mut non_zst = v.fields.iter().filter(|f| !local.is_zst(f.ty));
                            match (non_zst.next(), non_zst.next()) {
                                (None, _) => unit_count += 1,
                                (Some(only), None) => payload_ty = Some(only.ty),
                                _ => {}
                            }
                        }
                        if unit_count == 1 {
                            if let Some(p) = payload_ty {
                                stack.push(p);
                                continue;
                            }
                        }
                    }
                }
                out.push(ty);
                continue;
            }
            BoundaryKind::Vec => {
                if desc.allocator() == AllocatorIdentity::Global {
                    if let TypeKind::Adt { args, .. } = &desc.kind {
                        if let Some(&elem) = args.first() {
                            stack.push(elem);
                            continue;
                        }
                    }
                }
                out.push(ty);
                continue;
            }
            BoundaryKind::Box => {
                if desc.allocator() == AllocatorIdentity::Global {
                    if let TypeKind::Adt { args, .. } = &desc.kind {
                        if let Some(&inner) = args.first() {
                            let inner_peeled = local.peeled(inner);
                            if let Some(inner_desc) = local.get(inner_peeled) {
                                match &inner_desc.kind {
                                    TypeKind::Str => continue,
                                    TypeKind::Slice(elem) => {
                                        stack.push(*elem);
                                        continue;
                                    }
                                    TypeKind::Bool
                                    | TypeKind::Char
                                    | TypeKind::Integer { .. }
                                    | TypeKind::Float(_)
                                    | TypeKind::Never
                                    | TypeKind::Tuple(_)
                                    | TypeKind::Array { .. }
                                    | TypeKind::Reference { .. }
                                    | TypeKind::RawPointer { .. }
                                    | TypeKind::Adt { .. }
                                    | TypeKind::Pattern(_)
                                    | TypeKind::Opaque
                                    | TypeKind::FnDef { .. }
                                    | TypeKind::FnPtr { .. }
                                    | TypeKind::Dynamic { .. }
                                    | TypeKind::Closure { .. }
                                    | TypeKind::Coroutine(_)
                                    | TypeKind::CoroutineClosure { .. }
                                    | TypeKind::Foreign(_) => {
                                        if inner_desc.layout.is_sized() {
                                            stack.push(inner);
                                            continue;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                out.push(ty);
                continue;
            }
            BoundaryKind::String
            | BoundaryKind::JsString
            | BoundaryKind::JsObject
            | BoundaryKind::JsArray
            | BoundaryKind::JsUint8Array => continue,
            BoundaryKind::HostHashMap
            | BoundaryKind::JsMapEntries
            | BoundaryKind::JsBTreeMapEntries => {
                if let TypeKind::Adt { args, .. } = &desc.kind {
                    if args.len() >= 2 && is_boundary_string_key_ty(local, args[0]) {
                        stack.push(args[1]);
                        continue;
                    }
                }
                out.push(ty);
                continue;
            }
            BoundaryKind::HostHashSet
            | BoundaryKind::JsSetEntries
            | BoundaryKind::JsBTreeSetEntries => {
                if let TypeKind::Adt { args, .. } = &desc.kind {
                    if args
                        .first()
                        .is_some_and(|&k| is_boundary_string_key_ty(local, k))
                    {
                        continue;
                    }
                }
                out.push(ty);
                continue;
            }
            BoundaryKind::StdHashMap => {
                if rust_to_js {
                    if let TypeKind::Adt { args, .. } = &desc.kind {
                        if args.len() >= 2 && is_boundary_string_key_ty(local, args[0]) {
                            stack.push(args[1]);
                            continue;
                        }
                    }
                }
                out.push(ty);
                continue;
            }
            BoundaryKind::StdHashSet => {
                if rust_to_js {
                    if let TypeKind::Adt { args, .. } = &desc.kind {
                        if args
                            .first()
                            .is_some_and(|&k| is_boundary_string_key_ty(local, k))
                        {
                            continue;
                        }
                    }
                }
                out.push(ty);
                continue;
            }
            BoundaryKind::BTreeMap
            | BoundaryKind::BTreeSet
            | BoundaryKind::HostAny
            | BoundaryKind::Promise
            | BoundaryKind::TypedPromise
            | BoundaryKind::JsFn
            | BoundaryKind::DisposableCallback
            | BoundaryKind::JsCallback
            | BoundaryKind::Opaque
            | BoundaryKind::HostBox => {
                out.push(ty);
                continue;
            }
            BoundaryKind::None | BoundaryKind::Result => {}
        }
        if desc.boundary() == PinnedBoundary::Host {
            out.push(ty);
            continue;
        }
        if let TypeKind::Pattern(inner) = desc.kind {
            stack.push(inner);
            continue;
        }
        if let Some(tr) = desc.js.transparent {
            stack.push(tr.ty);
            continue;
        }
        match &desc.kind {
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Never
            | TypeKind::Str => {}
            TypeKind::Reference {
                pointee,
                mutable: false,
            } => match local.pointer_form(ty) {
                Some(PointerForm::Str) => {}
                Some(PointerForm::FatSlice) => {
                    if let Some(TypeKind::Slice(elem)) =
                        local.get(local.peeled(*pointee)).map(|d| &d.kind)
                    {
                        stack.push(*elem);
                    } else {
                        out.push(ty);
                    }
                }
                Some(PointerForm::Thin) if thin_ref_pointee_stays_indirect(local, *pointee) => {
                    stack.push(*pointee);
                }
                _ => out.push(ty),
            },
            TypeKind::Tuple(elems) => {
                for &elem in elems {
                    stack.push(elem);
                }
            }
            TypeKind::Array { element, .. } => stack.push(*element),
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                for field in fields {
                    stack.push(field.ty);
                }
            }
            TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } => {
                if matches!(desc.js.enum_repr(), Some(WireEnumRepr::State) | None) {
                    out.push(ty);
                } else {
                    for v in variants {
                        for field in &v.fields {
                            stack.push(field.ty);
                        }
                    }
                }
            }
            TypeKind::Reference { mutable: true, .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::Slice(_)
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Closure { .. }
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Coroutine { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Foreign(_)
            | TypeKind::Opaque
            | TypeKind::Pattern(_)
            | TypeKind::Adt {
                kind: AdtKind::Union { .. } | AdtKind::Opaque,
                ..
            } => out.push(ty),
        }
    }
}

/// Collects all unmarshaled signature subtree roots for a marshaled `#[js_export]` function.
pub(super) fn collect_unmarshaled_js_export_roots(
    fn_body: &FnBody,
    local: &TypeTable,
) -> Vec<TypeId> {
    let mut out = Vec::new();
    for &arg in &fn_body.signature.arguments {
        collect_unmarshaled_boundary_roots(arg, false, local, &mut out);
    }
    collect_unmarshaled_boundary_roots(fn_body.signature.result, true, local, &mut out);
    out
}

/// Propagates `seeds` transitively across `global_types` AND `fn_sig_edges`, populating both
/// `audit.flags` and `audit.closure_done` identically to ThinLTO `propagate_closure_seeds_dense`.
pub(super) fn propagate_closure_seeds(
    global_types: &BTreeMap<TypeId, TypeDescriptor>,
    fn_sig_edges: &BTreeMap<TypeId, BTreeSet<TypeId>>,
    seeds: &BTreeMap<TypeId, TypeEscapeFlags>,
    audit: &mut TypeEscapeAudit,
) {
    let mut visited_bits: BTreeMap<TypeId, u32> = BTreeMap::new();
    let mut stack: Vec<(TypeId, u32)> = seeds
        .iter()
        .filter_map(|(&ty, &flags)| {
            let bits = flags_to_bits(flags);
            (bits != 0).then_some((ty, bits))
        })
        .collect();

    while let Some((ty, bits)) = stack.pop() {
        let seen = visited_bits.entry(ty).or_insert(0);
        let new_bits = bits & !*seen;
        if new_bits == 0 {
            continue;
        }
        *seen |= new_bits;
        if let Some(desc) = global_types.get(&ty) {
            let new_flags = bits_to_flags(new_bits);
            let child_flags = if is_host_opaque_boundary(desc) {
                new_flags.difference(TypeEscapeFlags::HOST_BOX_OPAQUE_MASK)
            } else {
                child_escape_flags(desc, new_flags)
            };
            let child_bits = flags_to_bits(child_flags);
            if child_bits != 0 {
                for_each_child_type(desc, None, ChildTypeMode::Full, |child| {
                    let child_seen = visited_bits.get(&child).copied().unwrap_or(0);
                    if (child_bits & !child_seen) != 0 {
                        stack.push((child, child_bits));
                    }
                });
            }
        }
        if let Some(sig_children) = fn_sig_edges.get(&ty) {
            for &child in sig_children {
                let child_seen = visited_bits.get(&child).copied().unwrap_or(0);
                if (new_bits & !child_seen) != 0 {
                    stack.push((child, new_bits));
                }
            }
        }
    }

    for (ty, bits) in visited_bits {
        audit.mark_closure_with([ty], bits_to_flags(bits), |_| None, None);
    }
}

/// A host map exposed by one codegen unit can have its entries built in another.
/// Protect the layout expected by export conversion in both.
pub(super) fn exclude_boundary_host_hashmap_entry_options_from_facts(
    global_types: &BTreeMap<TypeId, TypeDescriptor>,
    map_entry_options: &[(TypeId, TypeId)],
    audit: &mut TypeEscapeAudit,
) {
    let mut val_tys: BTreeSet<TypeId> = BTreeSet::new();
    for ty in audit.types_with_closure_flags(TypeEscapeFlags::BOUNDARY_WALK) {
        let Some(desc) = global_types.get(&ty) else {
            continue;
        };
        if desc.boundary_kind() != BoundaryKind::HostHashMap {
            continue;
        }
        if let TypeKind::Adt { args, .. } = &desc.kind {
            if let Some(&val_ty) = args.get(1) {
                val_tys.insert(val_ty);
            }
        }
    }
    if val_tys.is_empty() {
        return;
    }

    for &(val_ty, opt_ty) in map_entry_options {
        if val_tys.contains(&val_ty) {
            audit.mark_direct(
                peel_global(opt_ty, global_types),
                TypeEscapeFlags::UNLOWERED_REF,
            );
        }
    }

    // Some codegen units describe `Option<V>` without describing `MapEntry<V>`.
    for (&id, desc) in global_types {
        if desc.boundary_kind() != BoundaryKind::Option {
            continue;
        }
        let TypeKind::Adt {
            args,
            kind: AdtKind::Enum { variants, .. },
            ..
        } = &desc.kind
        else {
            continue;
        };
        let matches_val = args.first().is_some_and(|t| val_tys.contains(t))
            || variants.iter().any(|v| {
                v.fields.len() == 1
                    && val_tys.contains(&v.fields[mires_object::jir::types::FieldIdx(0)].ty)
            });
        if matches_val {
            audit.mark_direct(
                peel_global(id, global_types),
                TypeEscapeFlags::UNLOWERED_REF,
            );
        }
    }
}

/// Whether `callee` is a pure representation-opaque sysroot runtime helper (memory/pointer/alloc/
/// string/byte/NativeVec primitive) that never inspects `.TAG` or struct field names and never
/// exposes Rust values across the JS host boundary.
///
/// Delegates to the canonical single-source registry in
/// [`mires_runtime::rt_helper::is_repr_opaque_sysroot_member`].
pub(crate) fn is_representation_opaque_runtime(callee: &Callee, interns: &Interns) -> bool {
    let Callee::Runtime {
        member,
        sysroot: true,
    } = callee
    else {
        return false;
    };
    interns
        .str(*member)
        .is_some_and(mires_runtime::rt_helper::is_repr_opaque_sysroot_member)
}

/// Classification of representation-opaque `mires.host.*` intrinsics whose JS wrappers store a
/// Rust value, closure environment, or coroutine future opaquely without inspecting its layout.
///
/// Exhaustive over [`HostIntrinsic`] so any newly added intrinsic fails closed (`None`, treated as
/// a JS host boundary) until explicitly classified here.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum OpaqueHostMarker {
    ModuleInit,
    ImportChunk,
    BoxNew,
    BoxBorrow,
    BoxVal,
    BoxUnary,
    OpaqueCarrier,
    HostTry,
    CallbackScoped,
    SingleClosure {
        closure_idx: usize,
        expected_args: usize,
        check_drop: bool,
    },
    AsyncDriver {
        is_promise: bool,
    },
}

pub(super) fn classify_opaque_host_intrinsic(intrinsic: HostIntrinsic) -> Option<OpaqueHostMarker> {
    use HostIntrinsic as H;
    match intrinsic {
        H::Init | H::Once => Some(OpaqueHostMarker::ModuleInit),
        H::ImportChunk => Some(OpaqueHostMarker::ImportChunk),
        H::BoxNew => Some(OpaqueHostMarker::BoxNew),
        H::BoxRef | H::BoxMut => Some(OpaqueHostMarker::BoxBorrow),
        H::BoxVal => Some(OpaqueHostMarker::BoxVal),
        H::BoxTake | H::BoxDrop | H::BoxAlive => Some(OpaqueHostMarker::BoxUnary),
        H::OpaqueToJs | H::OpaqueFromJs => Some(OpaqueHostMarker::OpaqueCarrier),
        H::Try => Some(OpaqueHostMarker::HostTry),
        H::CallbackScoped | H::CallbackScopedMut | H::CallbackScopedOnce => {
            Some(OpaqueHostMarker::CallbackScoped)
        }
        H::Callback0
        | H::Callback1
        | H::Callback2
        | H::Callback3
        | H::Callback4
        | H::CallbackOnce
        | H::CallbackDisposable => Some(OpaqueHostMarker::SingleClosure {
            closure_idx: 0,
            expected_args: 1,
            check_drop: true,
        }),
        H::CallbackMut | H::Task => Some(OpaqueHostMarker::SingleClosure {
            closure_idx: 0,
            expected_args: 1,
            check_drop: false,
        }),
        H::Settled => Some(OpaqueHostMarker::SingleClosure {
            closure_idx: 1,
            expected_args: 2,
            check_drop: false,
        }),
        H::FuturePromise => Some(OpaqueHostMarker::AsyncDriver { is_promise: true }),
        H::Spawn => Some(OpaqueHostMarker::AsyncDriver { is_promise: false }),
        // Non-opaque host intrinsics (including `RawToJs`/`RawFromJs`, which pass raw Rust values
        // directly as `JsValue` for JS inspection, and `Map(_)`, which is handled separately
        // above) fail closed.
        H::Undefined
        | H::Null
        | H::IsUndefined
        | H::IsNull
        | H::Truthy
        | H::StrictEq
        | H::SameCaptureIdentity
        | H::Add
        | H::IsBoolean
        | H::IsNumber
        | H::IsBigInt
        | H::IsString
        | H::IsFunction
        | H::IsObject
        | H::IsError
        | H::IsInteger
        | H::BigIntRange
        | H::Erase
        | H::Read
        | H::BadRead
        | H::Invoke
        | H::Construct
        | H::Throw
        | H::Abort
        | H::Uint8ArrayFromBytes
        | H::Uint8ArrayLength
        | H::Uint8ArrayIntoBytes
        | H::ObjLit
        | H::ArrLit
        | H::SlotGet
        | H::SlotSet
        | H::PropGet
        | H::PropSet
        | H::VecArr
        | H::RawToJs
        | H::RawFromJs
        | H::NoMemo
        | H::Map(_) => None,
    }
}

/// Immutable whole-program indexes shared across parallel chunk workers during
/// `specialize_table`.
pub(super) struct ScanSharedCtx<'a> {
    pub(super) table: &'a BTreeMap<JsName, LinkItem>,
    pub(super) offered_set: BTreeSet<&'a str>,
    pub(super) items_by_id: BTreeMap<ItemId, &'a str>,
    pub(super) drop_glue_by_ty: BTreeMap<TypeId, &'a str>,
    pub(super) global_types: &'a BTreeMap<TypeId, TypeDescriptor>,
    pub(super) opts: &'a Opts,
}

impl<'a> ScanSharedCtx<'a> {
    pub(super) fn new(
        table: &'a BTreeMap<JsName, LinkItem>,
        offered: &'a [JsName],
        global_types: &'a BTreeMap<TypeId, TypeDescriptor>,
        opts: &'a Opts,
    ) -> Self {
        let offered_set: BTreeSet<&'a str> = offered.iter().map(JsName::as_str).collect();
        let drop_glue_by_ty = build_drop_glue_by_ty(table, &offered_set, global_types);
        Self {
            table,
            offered_set,
            items_by_id: build_items_by_id(table),
            drop_glue_by_ty,
            global_types,
            opts,
        }
    }
}

/// Per-chunk scan facts merged deterministically across parallel chunks before global closure
/// propagation and selection.
#[derive(Default)]
pub(super) struct RawScanOutput {
    pub(super) direct_flags: BTreeMap<TypeId, TypeEscapeFlags>,
    pub(super) closure_seeds: BTreeMap<TypeId, TypeEscapeFlags>,
    pub(super) fn_sig_edges: BTreeMap<TypeId, BTreeSet<TypeId>>,
    pub(super) cast_pairs: Vec<(TypeId, TypeId)>,
    pub(super) ref_field_edges: BTreeSet<(TypeId, TypeId)>,
    pub(super) tagged_int_payload_refs: BTreeSet<(TypeId, TypeId)>,
    pub(super) smi: SmiScanState,
}

impl RawScanOutput {
    pub(super) fn merge(&mut self, other: Self) {
        for (ty, flags) in other.direct_flags {
            self.direct_flags.entry(ty).or_default().insert(flags);
        }
        for (ty, flags) in other.closure_seeds {
            self.closure_seeds.entry(ty).or_default().insert(flags);
        }
        for (fn_ty, children) in other.fn_sig_edges {
            self.fn_sig_edges.entry(fn_ty).or_default().extend(children);
        }
        self.cast_pairs.extend(other.cast_pairs);
        self.ref_field_edges.extend(other.ref_field_edges);
        self.tagged_int_payload_refs
            .extend(other.tagged_int_payload_refs);
        self.smi.merge(other.smi);
    }

    fn mark_direct(&mut self, ty: TypeId, flags: TypeEscapeFlags) {
        if !flags.is_empty() {
            self.direct_flags.entry(ty).or_default().insert(flags);
        }
    }

    fn seed_closure(&mut self, ty: TypeId, flags: TypeEscapeFlags) {
        if !flags.is_empty() {
            self.closure_seeds.entry(ty).or_default().insert(flags);
        }
    }
}

struct ChunkSmiSink<'a> {
    direct_flags: &'a mut BTreeMap<TypeId, TypeEscapeFlags>,
    closure_seeds: &'a mut BTreeMap<TypeId, TypeEscapeFlags>,
}

impl SmiEscapeSink for ChunkSmiSink<'_> {
    fn mark_direct_raw_ptr(&mut self, ty: TypeId) {
        self.direct_flags
            .entry(ty)
            .or_default()
            .insert(TypeEscapeFlags::RAW_PTR_TAKEN);
    }

    fn mark_transmuted_closure(
        &mut self,
        ty: TypeId,
        _interns: &Interns,
        _global_types: &BTreeMap<TypeId, TypeDescriptor>,
    ) {
        self.closure_seeds
            .entry(ty)
            .or_default()
            .insert(TypeEscapeFlags::TRANSMUTED);
    }
}

/// Scans one chunk of live items against `ctx` and returns raw per-chunk facts for deterministic
/// merge.
pub(super) fn scan_items_chunk<'a>(
    ctx: &'a ScanSharedCtx<'a>,
    items: &[&'a LinkItem],
) -> RawScanOutput {
    let mut out = RawScanOutput::default();
    let mut smi = SmiScanState::default();
    {
        let mut scanner = EnumBoundaryScanner {
            ctx,
            seen_interns: BTreeSet::new(),
            seen_sig_interns: BTreeSet::new(),
            out: &mut out,
        };
        for &item in items {
            scanner.scan_item(item, &mut smi);
        }
    }
    out.smi = smi;
    out
}

/// Scans every live item's descriptors, signatures, and reachable MIR blocks to record boundary
/// enum exclusions, host-boundary types, newtype exclusions, deep-immutability disqualifications,
/// and `smi_u32_fields` disqualifications.
struct EnumBoundaryScanner<'a, 'b> {
    ctx: &'a ScanSharedCtx<'a>,
    seen_interns: BTreeSet<InternsKey<'a>>,
    seen_sig_interns: BTreeSet<InternsKey<'a>>,
    out: &'b mut RawScanOutput,
}

impl<'a> EnumBoundaryScanner<'a, '_> {
    fn record_sig_edges(&mut self, interns: &'a Interns) {
        if self.seen_sig_interns.insert(InternsKey::of(interns)) {
            collect_interns_fn_sig_edges(interns, &mut self.out.fn_sig_edges);
        }
    }

    fn walk_mutated(&mut self, ty: TypeId, interns: &'a Interns) {
        self.record_sig_edges(interns);
        self.out.seed_closure(ty, TypeEscapeFlags::MUTATED);
    }

    fn mark_place_mutated(
        &mut self,
        place: &Place,
        locals: &[crate::jir::semantic::Local],
        interns: &'a Interns,
    ) {
        if let Some(local_def) = locals.get(place.local.0 as usize) {
            self.walk_mutated(local_def.ty, interns);
        }
        self.walk_mutated(place.ty, interns);
    }

    fn walk_excluded(&mut self, ty: TypeId, interns: &'a Interns) {
        self.record_sig_edges(interns);
        self.out.seed_closure(ty, TypeEscapeFlags::UNLOWERED_REF);
    }

    fn walk_both(&mut self, ty: TypeId, interns: &'a Interns) {
        self.record_sig_edges(interns);
        self.out.seed_closure(ty, TypeEscapeFlags::HOST_BOUNDARY);
    }

    fn seed_signature_closure(
        &mut self,
        body: &Body,
        flags: TypeEscapeFlags,
        interns: &'a Interns,
    ) {
        self.record_sig_edges(interns);
        match body {
            Body::Function(fn_body) => {
                for &arg in &fn_body.signature.arguments {
                    self.out.seed_closure(arg, flags);
                }
                self.out.seed_closure(fn_body.signature.result, flags);
            }
            Body::Static(static_body) => self.out.seed_closure(static_body.ty, flags),
            Body::Vtable(vtable) => self.out.seed_closure(vtable.concrete, flags),
        }
    }

    fn walk_signature_exported(&mut self, body: &Body, interns: &'a Interns) {
        self.seed_signature_closure(
            body,
            TypeEscapeFlags::EXPORTED | TypeEscapeFlags::HOST_BOUNDARY,
            interns,
        );
    }

    fn walk_signature_both(&mut self, body: &Body, interns: &'a Interns) {
        self.seed_signature_closure(body, TypeEscapeFlags::HOST_BOUNDARY, interns);
    }

    fn walk_signature_excluded(&mut self, body: &Body, interns: &'a Interns) {
        self.seed_signature_closure(body, TypeEscapeFlags::UNLOWERED_REF, interns);
    }

    fn scan_item(&mut self, item: &'a LinkItem, smi: &mut SmiScanState) {
        let Some(interns) = item.jir.interns() else {
            return;
        };
        let local = &interns.types;

        // 1. Pin `#[repr(C)]` and `PinnedBoundary::Host` descriptors themselves (never transitively
        // walking internal `#[repr(C)]` wrappers such as `alloc::sync::ArcInner<T>`, `RcInner<T>`,
        // or `#[repr(C, align(64))] CacheLine<T>`, which are pure internal Rust layout headers;
        // any `#[repr(C)]` type that actually crosses an export/import/host/unoffered boundary is
        // walked transitively by `walk_signature_exported` / `walk_signature_excluded` /
        // `is_host_boundary`). Also protect standard range/container helper structs whose field
        // keys (`start`/`end`/`inner`/`value`) are matched by name in lowering, and mark
        // `UnsafeCell` descriptors mutated for deep-immutability analysis.
        if self.seen_interns.insert(InternsKey::of(interns)) {
            self.record_sig_edges(interns);
            for desc in local.iter() {
                let dflags = descriptor_escape_flags(desc, interns);
                if dflags.contains(TypeEscapeFlags::REPR_C) {
                    self.out.mark_direct(
                        desc.id,
                        TypeEscapeFlags::REPR_C | TypeEscapeFlags::NEWTYPE_PINNED,
                    );
                }
                if dflags.contains(TypeEscapeFlags::HOST_BOUNDARY) {
                    self.out
                        .mark_direct(desc.id, TypeEscapeFlags::HOST_BOUNDARY);
                }
                if dflags.contains(TypeEscapeFlags::UNSAFE_CELL) {
                    self.out.mark_direct(
                        desc.id,
                        TypeEscapeFlags::UNSAFE_CELL | TypeEscapeFlags::NEWTYPE_PINNED,
                    );
                    self.walk_mutated(desc.id, interns);
                }
                if let TypeKind::Adt {
                    kind: AdtKind::Struct { name, .. },
                    ..
                } = &desc.kind
                {
                    if matches!(
                        interns.str(*name),
                        Some(
                            "RangeFrom"
                                | "RangeTo"
                                | "RangeToInclusive"
                                | "MapEntry"
                                | "RawVec"
                                | "RawVecInner"
                        )
                    ) {
                        self.out
                            .mark_direct(desc.id, TypeEscapeFlags::NEWTYPE_PINNED);
                    }
                }
            }
        }

        let Some(body) = item.jir.body() else {
            return;
        };

        match body {
            Body::Static(static_body) => {
                self.scan_const_tree(&static_body.init, static_body.ty, local, interns, 0);
                if static_body.mutable {
                    self.walk_mutated(static_body.ty, interns);
                }
                self.record_sig_edges(interns);
                self.out
                    .seed_closure(static_body.ty, TypeEscapeFlags::STATIC_INIT);
            }
            Body::Vtable(vtable) => {
                let peeled = peel_global(vtable.concrete, self.ctx.global_types);
                let vt_flags = TypeEscapeFlags::VTABLE_CONCRETE | TypeEscapeFlags::NEWTYPE_PINNED;
                self.out.mark_direct(vtable.concrete, vt_flags);
                self.out.mark_direct(peeled, vt_flags);
            }
            Body::Function(_) => {}
        }

        // 2. Exported / imported / DTS-bearing / async export-out items cross the JS boundary.
        let item_is_offered = self.ctx.offered_set.contains(item.name.as_str());
        if is_compiler_codec_only_item(item, body, item_is_offered) {
            self.seed_signature_closure(body, TypeEscapeFlags::EXPORTED, interns);
            return;
        }
        if is_marshaled_js_export_out_item(item, body, item_is_offered) {
            self.seed_signature_closure(body, TypeEscapeFlags::EXPORTED, interns);
            if let Some(fn_body) = body.as_fn() {
                let mut unmarshaled = Vec::new();
                collect_unmarshaled_boundary_roots(
                    fn_body.signature.arguments[0],
                    true,
                    local,
                    &mut unmarshaled,
                );
                for ty in unmarshaled {
                    self.out.seed_closure(ty, TypeEscapeFlags::HOST_BOUNDARY);
                }
            }
            return;
        }
        if is_marshaled_js_export_item(item, body, item_is_offered) {
            self.seed_signature_closure(body, TypeEscapeFlags::EXPORTED, interns);
            if let Some(fn_body) = body.as_fn() {
                for ty in collect_unmarshaled_js_export_roots(fn_body, local) {
                    self.out.seed_closure(ty, TypeEscapeFlags::HOST_BOUNDARY);
                }
            }
        } else if is_js_boundary_item(item) {
            self.walk_signature_exported(body, interns);
        } else if !item_is_offered {
            self.walk_signature_excluded(body, interns);
        }

        // 3. Scan reachable MIR blocks for calls, drops, and constant trees crossing boundaries.
        let reachable_blocks = reachable_mir_blocks(
            body,
            item_is_offered && PassConfig::from_opts(self.ctx.opts).fold_runtime_checks(),
        );
        let Some(fn_body) = body.as_fn() else {
            return;
        };
        let locals = &fn_body.locals;
        let blocks = &fn_body.blocks;
        for ty in collect_identity_mutated_local_types(fn_body) {
            self.walk_mutated(ty, interns);
        }
        let is_typed_alloc_hook = is_offered_typed_alloc_hook(item, item_is_offered);
        let is_vec_drop = is_offered_vec_drop_item(item, item_is_offered);
        let local_only_deref = compute_local_only_deref(fn_body);
        let mut smi_fn = smi.for_function(local, locals.as_slice());
        for (block_id, block) in blocks.iter_enumerated() {
            if !reachable_blocks.contains(&block_id) {
                continue;
            }
            for stmt in &block.statements {
                self.scan_stmt(
                    stmt,
                    is_typed_alloc_hook,
                    is_vec_drop,
                    locals.as_slice(),
                    &local_only_deref,
                    local,
                    interns,
                    &mut smi_fn,
                );
            }
            self.scan_terminator(
                &block.terminator,
                item_is_offered,
                locals.as_slice(),
                local,
                interns,
                &mut smi_fn,
            );
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "MIR statement scanner threads offered-hook flags, locals, type table, interns, and SMI scanner"
    )]
    fn scan_stmt(
        &mut self,
        stmt: &Statement,
        is_typed_alloc_hook: bool,
        is_vec_drop: bool,
        locals: &[crate::jir::semantic::Local],
        local_only_deref: &[bool],
        local: &TypeTable,
        interns: &'a Interns,
        smi: &mut SmiFuncScanner<'_>,
    ) {
        match &stmt.kind {
            StatementKind::Assign {
                destination: place,
                value: rv,
            } => {
                if !place.projection.is_empty() {
                    self.mark_place_mutated(place, locals, interns);
                }
                match rv {
                    Rvalue::Cast {
                        kind,
                        value: op,
                        result,
                    } => {
                        self.scan_operand_consts(op, local, interns);
                        self.record_sig_edges(interns);
                        let mut sink = ChunkSmiSink {
                            direct_flags: &mut self.out.direct_flags,
                            closure_seeds: &mut self.out.closure_seeds,
                        };
                        smi.record_cast(
                            *kind,
                            op,
                            *result,
                            interns,
                            self.ctx.global_types,
                            &mut sink,
                        );
                        let may_bit31 =
                            smi.cast_may_set_bit31(*kind, op.ty, *result, self.ctx.global_types);
                        smi.record_bit31_assign(place, may_bit31, self.ctx.global_types);
                        if matches!(
                            kind,
                            CastKind::PointerCoercion
                                | CastKind::DynUpcast { .. }
                                | CastKind::Transmute
                        ) {
                            self.out.cast_pairs.push((op.ty, *result));
                            let from_p = peel_global(op.ty, self.ctx.global_types);
                            let to_p = peel_global(*result, self.ctx.global_types);
                            if (from_p, to_p) != (op.ty, *result) {
                                self.out.cast_pairs.push((from_p, to_p));
                            }
                        }
                        if matches!(
                            kind,
                            CastKind::Transmute
                                | CastKind::PtrToPtr
                                | CastKind::PointerCoercion
                                | CastKind::PointerWithExposedProvenance
                        ) {
                            self.walk_mutated(op.ty, interns);
                            self.walk_mutated(*result, interns);
                        }
                        {
                            let mut ti_sink = ChunkTaggedIntSink {
                                out: self.out,
                                global_types: self.ctx.global_types,
                            };
                            scan_tagged_int_cast(
                                *kind,
                                op.ty,
                                *result,
                                is_typed_alloc_hook,
                                local,
                                self.ctx.global_types,
                                &mut ti_sink,
                            );
                        }
                    }
                    Rvalue::Use(op) => {
                        self.scan_operand_consts(op, local, interns);
                        smi.record_use_assign(place, op, self.ctx.global_types);
                    }
                    Rvalue::Repeat { value: op, .. } | Rvalue::WrapUnsafeBinder(op) => {
                        self.scan_operand_consts(op, local, interns);
                        smi.record_bit31_assign(place, false, self.ctx.global_types);
                    }
                    Rvalue::Unary { op: un, value: op } => {
                        self.scan_operand_consts(op, local, interns);
                        let may_bit31 = matches!(
                            un,
                            crate::jir::semantic::UnaryOp::Not | crate::jir::semantic::UnaryOp::Neg
                        );
                        smi.record_bit31_assign(place, may_bit31, self.ctx.global_types);
                    }
                    Rvalue::Binary {
                        op: bin,
                        left,
                        right,
                    } => {
                        self.scan_operand_consts(left, local, interns);
                        self.scan_operand_consts(right, local, interns);
                        let may_bit31 = matches!(
                            bin,
                            crate::jir::semantic::BinaryOp::Shl
                                | crate::jir::semantic::BinaryOp::ShlUnchecked
                                | crate::jir::semantic::BinaryOp::BitXor
                                | crate::jir::semantic::BinaryOp::BitOr
                                | crate::jir::semantic::BinaryOp::Mul
                                | crate::jir::semantic::BinaryOp::MulUnchecked
                        );
                        smi.record_bit31_assign(place, may_bit31, self.ctx.global_types);
                    }
                    Rvalue::Aggregate {
                        result, operands, ..
                    } => {
                        for op in operands {
                            self.scan_operand_consts(op, local, interns);
                            smi.record_aggregate_operand(*result, op, self.ctx.global_types);
                        }
                    }
                    Rvalue::Reference {
                        place: ref_place,
                        kind,
                    } => {
                        let is_shared = matches!(
                            kind,
                            BorrowKind::Shared | BorrowKind::FakeShallow | BorrowKind::FakeDeep
                        );
                        if !is_shared {
                            self.mark_place_mutated(ref_place, locals, interns);
                        }
                        let mut sink = ChunkSmiSink {
                            direct_flags: &mut self.out.direct_flags,
                            closure_seeds: &mut self.out.closure_seeds,
                        };
                        smi.record_ref_place(ref_place, self.ctx.global_types, &mut sink);
                        self.record_sig_edges(interns);
                        let mut ti_sink = ChunkTaggedIntSink {
                            out: self.out,
                            global_types: self.ctx.global_types,
                        };
                        scan_tagged_int_ref_place(
                            place,
                            ref_place,
                            if is_shared {
                                RefPlaceMode::SharedRef
                            } else {
                                RefPlaceMode::MutRef
                            },
                            false,
                            local_only_deref,
                            locals,
                            local,
                            self.ctx.global_types,
                            &mut ti_sink,
                        );
                    }
                    Rvalue::Reborrow {
                        place: ref_place,
                        mutable,
                    } => {
                        if *mutable {
                            self.mark_place_mutated(ref_place, locals, interns);
                        }
                        let mut sink = ChunkSmiSink {
                            direct_flags: &mut self.out.direct_flags,
                            closure_seeds: &mut self.out.closure_seeds,
                        };
                        smi.record_ref_place(ref_place, self.ctx.global_types, &mut sink);
                        self.record_sig_edges(interns);
                        let mut ti_sink = ChunkTaggedIntSink {
                            out: self.out,
                            global_types: self.ctx.global_types,
                        };
                        scan_tagged_int_ref_place(
                            place,
                            ref_place,
                            if *mutable {
                                RefPlaceMode::MutRef
                            } else {
                                RefPlaceMode::SharedRef
                            },
                            false,
                            local_only_deref,
                            locals,
                            local,
                            self.ctx.global_types,
                            &mut ti_sink,
                        );
                    }
                    Rvalue::RawPointer {
                        place: ref_place, ..
                    } => {
                        self.mark_place_mutated(ref_place, locals, interns);
                        let mut sink = ChunkSmiSink {
                            direct_flags: &mut self.out.direct_flags,
                            closure_seeds: &mut self.out.closure_seeds,
                        };
                        smi.record_ref_place(ref_place, self.ctx.global_types, &mut sink);
                        self.record_sig_edges(interns);
                        let mut ti_sink = ChunkTaggedIntSink {
                            out: self.out,
                            global_types: self.ctx.global_types,
                        };
                        scan_tagged_int_ref_place(
                            place,
                            ref_place,
                            RefPlaceMode::RawPointer,
                            is_vec_drop,
                            local_only_deref,
                            locals,
                            local,
                            self.ctx.global_types,
                            &mut ti_sink,
                        );
                    }
                    Rvalue::Discriminant(_) | Rvalue::CopyForDeref(_) => {}
                }
            }
            StatementKind::Assume(op) => self.scan_operand_consts(op, local, interns),
            StatementKind::CopyNonOverlapping {
                source,
                destination,
                count,
            } => {
                self.walk_mutated(destination.ty, interns);
                for op in [source, destination, count] {
                    self.scan_operand_consts(op, local, interns);
                }
            }
            StatementKind::SetDiscriminant { place, .. } => {
                self.mark_place_mutated(place, locals, interns);
            }
            StatementKind::StorageLive(_) | StatementKind::StorageDead(_) | StatementKind::Nop => {}
        }
    }

    fn scan_terminator(
        &mut self,
        term: &Terminator,
        item_is_offered: bool,
        locals: &[crate::jir::semantic::Local],
        local: &TypeTable,
        interns: &'a Interns,
        smi: &mut SmiFuncScanner<'_>,
    ) {
        match term {
            Terminator::Switch { discriminant, .. } => {
                self.scan_operand_consts(discriminant, local, interns);
            }
            Terminator::Assert { condition, .. } => {
                self.scan_operand_consts(condition, local, interns);
            }
            Terminator::Drop {
                place,
                glue: DropGlue::Direct(target),
                ..
            } => {
                let target_name = self
                    .ctx
                    .items_by_id
                    .get(&target.item)
                    .copied()
                    .or_else(|| interns.str(target.link_name));
                if !target_name.is_some_and(|n| self.ctx.offered_set.contains(n)) {
                    self.walk_excluded(place.ty, interns);
                }
            }
            Terminator::Call(call) => {
                if !call.destination.projection.is_empty() {
                    self.mark_place_mutated(&call.destination, locals, interns);
                }
                self.scan_call(call, item_is_offered, local, interns, smi);
            }
            Terminator::Drop {
                glue: DropGlue::None | DropGlue::Dynamic,
                ..
            }
            | Terminator::Goto(_)
            | Terminator::Return
            | Terminator::Unreachable
            | Terminator::UnwindResume
            | Terminator::UnwindTerminate(_)
            | Terminator::FalseEdge { .. }
            | Terminator::FalseUnwind { .. } => {}
        }
    }

    fn scan_call(
        &mut self,
        call: &Call,
        item_is_offered: bool,
        local: &TypeTable,
        interns: &'a Interns,
        smi: &mut SmiFuncScanner<'_>,
    ) {
        if let Some(function) = call.callee.indirect_function() {
            self.scan_operand_consts(function, local, interns);
        }
        for arg in &call.arguments {
            self.scan_operand_consts(arg, local, interns);
        }

        if let Callee::Intrinsic { name, types, .. } = &call.callee {
            if matches!(
                interns.str(*name),
                Some("transmute" | "transmute_unchecked")
            ) {
                for &ty in types {
                    self.walk_mutated(ty, interns);
                }
                for arg in &call.arguments {
                    self.walk_mutated(arg.ty, interns);
                }
                self.walk_mutated(call.destination.ty, interns);
            }
        }
        {
            self.record_sig_edges(interns);
            let mut ti_sink = ChunkTaggedIntSink {
                out: self.out,
                global_types: self.ctx.global_types,
            };
            scan_tagged_int_call_intrinsic(
                call,
                local,
                self.ctx.global_types,
                interns,
                &mut ti_sink,
            );
        }

        let host_payload = call.semantic.host_payload();
        let map_marker = match host_payload {
            Some(HostPayload::Map { marker }) => {
                interns.str(*marker).and_then(MapIntrinsic::from_marker)
            }
            Some(HostPayload::Marker { section, .. }) => {
                interns.str(*section).and_then(MapIntrinsic::from_section)
            }
            _ => None,
        };
        if let Some(marker) = map_marker {
            let stored_ty = match marker {
                MapIntrinsic::TryGet | MapIntrinsic::TryGetMut => {
                    option_ref_inner_pointee(local, self.ctx.global_types, call.destination.ty)
                }
                MapIntrinsic::Values => {
                    slice_of_ref_pointee(local, self.ctx.global_types, call.destination.ty)
                }
                MapIntrinsic::New
                | MapIntrinsic::Len
                | MapIntrinsic::Clear
                | MapIntrinsic::Has
                | MapIntrinsic::Set
                | MapIntrinsic::Del
                | MapIntrinsic::Keys => None,
            };
            if let Some(stored_ty) = stored_ty {
                let peeled = peel_global(stored_ty, self.ctx.global_types);
                if self
                    .ctx
                    .global_types
                    .get(&peeled)
                    .is_some_and(|d| d.js.enum_repr().is_some())
                {
                    self.out.mark_direct(peeled, TypeEscapeFlags::UNLOWERED_REF);
                }
            }
            return;
        }

        self.record_sig_edges(interns);
        {
            let mut sink = ChunkSmiSink {
                direct_flags: &mut self.out.direct_flags,
                closure_seeds: &mut self.out.closure_seeds,
            };
            smi.record_call(call, interns, self.ctx.global_types, &mut sink);
        }

        if item_is_offered {
            if let Some(HostPayload::Marker { section, .. }) = host_payload {
                if let Some(intrinsic) = interns.str(*section).and_then(HostIntrinsic::from_section)
                {
                    if self.handle_opaque_host_marker(intrinsic, call, interns) {
                        return;
                    }
                }
            }
        }

        let is_internal_foreign = if let Callee::Foreign { symbol, .. } = &call.callee {
            interns.str(*symbol).is_some_and(|sym| {
                self.ctx.table.get(sym).is_some_and(|target| {
                    target.kind == ItemKind::Alloc
                        || (target.kind == ItemKind::Fn
                            && self.ctx.offered_set.contains(sym)
                            && !target.linkage.is_exported()
                            && target.dts.is_none())
                })
            })
        } else {
            false
        };

        let is_host_boundary = matches!(call.semantic, CallSemantic::Host(_))
            || (matches!(call.callee, Callee::Foreign { .. }) && !is_internal_foreign)
            || (matches!(call.callee, Callee::Runtime { .. })
                && !is_representation_opaque_runtime(&call.callee, interns));

        let is_non_offered_direct = if let Callee::Direct(target) = &call.callee {
            let target_name = self
                .ctx
                .items_by_id
                .get(&target.item)
                .copied()
                .or_else(|| interns.str(target.link_name));
            !target_name.is_some_and(|n| {
                self.ctx.offered_set.contains(n)
                    || self
                        .ctx
                        .table
                        .get(n)
                        .is_some_and(|t| t.kind == ItemKind::Alloc)
            })
        } else {
            false
        };

        if is_host_boundary {
            for arg in &call.arguments {
                self.walk_both(arg.ty, interns);
            }
            if item_is_offered {
                if let Some(inner) = nullable_extern_option_inner(
                    host_payload,
                    call.destination.ty,
                    local,
                    self.ctx.global_types,
                    interns,
                ) {
                    self.record_sig_edges(interns);
                    self.out
                        .mark_direct(call.destination.ty, TypeEscapeFlags::EXPORTED);
                    let peeled = peel_global(call.destination.ty, self.ctx.global_types);
                    self.out.mark_direct(peeled, TypeEscapeFlags::EXPORTED);
                    self.walk_both(inner, interns);
                } else {
                    self.walk_both(call.destination.ty, interns);
                }
            } else {
                self.walk_both(call.destination.ty, interns);
            }
            if let Some(host) = host_payload {
                for (_, helper) in host.helpers() {
                    if let Some(&helper_name) = self.ctx.items_by_id.get(&helper.item) {
                        if let Some(helper_item) = self.ctx.table.get(helper_name) {
                            if let (Some(h_body), Some(h_interns)) =
                                (helper_item.jir.body(), helper_item.jir.interns())
                            {
                                self.walk_signature_both(h_body, h_interns);
                            }
                        }
                    }
                }
            }
        } else if is_non_offered_direct {
            for arg in &call.arguments {
                self.walk_excluded(arg.ty, interns);
            }
            self.walk_excluded(call.destination.ty, interns);
        }
    }

    fn resolve_offered_callable(
        &self,
        ty: TypeId,
        check_drop: bool,
        interns: &'a Interns,
    ) -> Option<(Vec<TypeId>, TypeId, &'a Interns, bool)> {
        let callable_peeled = peel_global(ty, self.ctx.global_types);
        let callable_desc = lookup_desc(callable_peeled, &interns.types, self.ctx.global_types)?;
        match &callable_desc.kind {
            TypeKind::Closure { def, .. } => {
                let closure_item_id = ItemId {
                    definition: *def,
                    instantiation: callable_peeled.0,
                };
                let &closure_name = self.ctx.items_by_id.get(&closure_item_id)?;
                if !self.ctx.offered_set.contains(closure_name) {
                    return None;
                }
                let closure_item = self.ctx.table.get(closure_name)?;
                let (Some(c_body), Some(c_interns)) = (
                    closure_item.jir.body().and_then(Body::as_fn),
                    closure_item.jir.interns(),
                ) else {
                    return None;
                };
                if check_drop && callable_desc.layout.needs_drop() {
                    let &glue_name = self
                        .ctx
                        .drop_glue_by_ty
                        .get(&callable_peeled)
                        .or_else(|| self.ctx.drop_glue_by_ty.get(&ty))?;
                    if !self.ctx.offered_set.contains(glue_name) {
                        return None;
                    }
                }
                Some((
                    c_body.signature.arguments.clone(),
                    c_body.signature.result,
                    c_interns,
                    true,
                ))
            }
            TypeKind::FnDef { def, sig, instance } => {
                let item_id = instance.map(|direct| direct.item).unwrap_or(ItemId {
                    definition: *def,
                    instantiation: callable_peeled.0,
                });
                let target_name = self.ctx.items_by_id.get(&item_id).copied().or_else(|| {
                    interns.types.get(callable_peeled).and_then(|local_desc| {
                        let TypeKind::FnDef {
                            instance: Some(direct),
                            ..
                        } = &local_desc.kind
                        else {
                            return None;
                        };
                        interns.str(direct.link_name)
                    })
                })?;
                if !self.ctx.offered_set.contains(target_name) {
                    return None;
                }
                if let Some(target_item) = self.ctx.table.get(target_name) {
                    if let (Some(fn_body), Some(fn_interns)) = (
                        target_item.jir.body().and_then(Body::as_fn),
                        target_item.jir.interns(),
                    ) {
                        return Some((
                            fn_body.signature.arguments.clone(),
                            fn_body.signature.result,
                            fn_interns,
                            false,
                        ));
                    }
                }
                let fn_sig = interns.sig(*sig)?;
                Some((fn_sig.inputs.clone(), fn_sig.output, interns, false))
            }
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Tuple(_)
            | TypeKind::Array { .. }
            | TypeKind::Slice(_)
            | TypeKind::Reference { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::Adt { .. }
            | TypeKind::Pattern(_)
            | TypeKind::Opaque
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Foreign(_) => None,
        }
    }

    fn resolve_offered_closure(&self, ty: TypeId, check_drop: bool, interns: &'a Interns) -> bool {
        let callable_peeled = peel_global(ty, self.ctx.global_types);
        let Some(callable_desc) =
            lookup_desc(callable_peeled, &interns.types, self.ctx.global_types)
        else {
            return false;
        };
        matches!(callable_desc.kind, TypeKind::Closure { .. })
            && self
                .resolve_offered_callable(ty, check_drop, interns)
                .is_some()
    }

    fn is_offered_module_init_callee(&self, ty: TypeId, interns: &'a Interns) -> bool {
        let peeled = peel_global(ty, self.ctx.global_types);
        let Some(desc) = lookup_desc(peeled, &interns.types, self.ctx.global_types) else {
            return false;
        };
        match &desc.kind {
            TypeKind::Closure { upvars, .. } => {
                upvars
                    .iter()
                    .all(|&u| is_zst_global(u, self.ctx.global_types))
                    && self.resolve_offered_closure(ty, false, interns)
            }
            TypeKind::FnDef { def, instance, .. } => {
                let item_id = instance.map(|direct| direct.item).unwrap_or(ItemId {
                    definition: *def,
                    instantiation: peeled.0,
                });
                let target_name = self.ctx.items_by_id.get(&item_id).copied().or_else(|| {
                    interns.types.get(peeled).and_then(|local_desc| {
                        let TypeKind::FnDef {
                            instance: Some(direct),
                            ..
                        } = &local_desc.kind
                        else {
                            return None;
                        };
                        interns.str(direct.link_name)
                    })
                });
                target_name.is_some_and(|name| self.ctx.offered_set.contains(name))
            }
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Tuple(_)
            | TypeKind::Array { .. }
            | TypeKind::Slice(_)
            | TypeKind::Reference { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::Adt { .. }
            | TypeKind::Pattern(_)
            | TypeKind::Opaque
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Foreign(_) => false,
        }
    }

    fn is_offered_box_borrow_callee(&self, ty: TypeId, interns: &'a Interns) -> bool {
        let peeled = peel_global(ty, self.ctx.global_types);
        let Some(desc) = lookup_desc(peeled, &interns.types, self.ctx.global_types) else {
            return false;
        };
        match &desc.kind {
            TypeKind::Closure { .. } => self.resolve_offered_closure(ty, false, interns),
            TypeKind::FnDef { def, instance, .. } => {
                let item_id = instance.map(|direct| direct.item).unwrap_or(ItemId {
                    definition: *def,
                    instantiation: peeled.0,
                });
                let target_name = self.ctx.items_by_id.get(&item_id).copied().or_else(|| {
                    interns.types.get(peeled).and_then(|local_desc| {
                        let TypeKind::FnDef {
                            instance: Some(direct),
                            ..
                        } = &local_desc.kind
                        else {
                            return None;
                        };
                        interns.str(direct.link_name)
                    })
                });
                target_name.is_some_and(|name| self.ctx.offered_set.contains(name))
            }
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Tuple(_)
            | TypeKind::Array { .. }
            | TypeKind::Slice(_)
            | TypeKind::Reference { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::Adt { .. }
            | TypeKind::Pattern(_)
            | TypeKind::Opaque
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Foreign(_) => false,
        }
    }

    fn check_host_box_new(&self, val_ty: TypeId, interns: &Interns) -> bool {
        let val_peeled = peel_global(val_ty, self.ctx.global_types);
        let Some(val_desc) = lookup_desc(val_ty, &interns.types, self.ctx.global_types)
            .or_else(|| self.ctx.global_types.get(&val_peeled))
        else {
            return false;
        };
        let peeled_needs_drop = self
            .ctx
            .global_types
            .get(&val_peeled)
            .is_some_and(|d| d.layout.needs_drop());
        if val_desc.layout.needs_drop() || peeled_needs_drop {
            let Some(&glue_name) = self
                .ctx
                .drop_glue_by_ty
                .get(&val_ty)
                .or_else(|| self.ctx.drop_glue_by_ty.get(&val_peeled))
            else {
                return false;
            };
            if !self.ctx.offered_set.contains(glue_name) {
                return false;
            }
        }
        true
    }

    fn check_host_box_val(&self, call: &Call, interns: &Interns) -> bool {
        if let Callee::Direct(target) = &call.callee {
            let target_name = self
                .ctx
                .items_by_id
                .get(&target.item)
                .copied()
                .or_else(|| interns.str(target.link_name));
            if target_name.is_some_and(|name| {
                self.ctx.table.contains_key(name) && !self.ctx.offered_set.contains(name)
            }) {
                return false;
            }
        }
        true
    }

    fn handle_host_try_marker(&mut self, call: &Call, interns: &'a Interns) -> bool {
        if self
            .resolve_offered_callable(call.arguments[0].ty, true, interns)
            .is_none()
        {
            return false;
        }
        // `__rt.host_try` wraps `f()` into `{ TAG: "Ok", _0: v }` / `{ TAG: "Err", _0: err }`
        // without inspecting `v` (`lower/js/host.rs`: `convert_result_out = false`). Pin only the
        // returned `Result<R, JsValue>` enum directly so `R` (e.g. `Rc<T>`) is not transitively
        // tainted with `HOST_BOUNDARY`.
        let dest_ty = call.destination.ty;
        let dest_peeled = peel_global(dest_ty, self.ctx.global_types);
        self.out
            .mark_direct(dest_ty, TypeEscapeFlags::HOST_BOUNDARY);
        self.out
            .mark_direct(dest_peeled, TypeEscapeFlags::HOST_BOUNDARY);
        true
    }

    fn handle_scoped_two_closure_marker(&mut self, call: &Call, interns: &'a Interns) -> bool {
        let Some((f_args, f_res, f_interns, f_has_env)) =
            self.resolve_offered_callable(call.arguments[0].ty, false, interns)
        else {
            return false;
        };
        let Some((s_args, _, s_interns, s_has_env)) =
            self.resolve_offered_callable(call.arguments[1].ty, false, interns)
        else {
            return false;
        };
        for &inp in f_args.iter().skip(usize::from(f_has_env)) {
            self.walk_both(inp, f_interns);
        }
        self.walk_both(f_res, f_interns);
        for &inp in s_args.iter().skip(usize::from(s_has_env)) {
            self.walk_both(inp, s_interns);
        }
        true
    }

    fn handle_single_closure_marker(
        &mut self,
        call: &Call,
        closure_idx: usize,
        check_drop: bool,
        interns: &'a Interns,
    ) -> bool {
        let Some((c_args, c_res, c_interns, has_env)) =
            self.resolve_offered_callable(call.arguments[closure_idx].ty, check_drop, interns)
        else {
            return false;
        };
        for (i, arg) in call.arguments.iter().enumerate() {
            if i != closure_idx {
                self.walk_both(arg.ty, interns);
            }
        }
        self.walk_both(call.destination.ty, interns);
        for &inp in c_args.iter().skip(usize::from(has_env)) {
            self.walk_both(inp, c_interns);
        }
        self.walk_both(c_res, c_interns);
        true
    }

    fn handle_async_driver_marker(
        &mut self,
        is_promise: bool,
        call: &Call,
        interns: &'a Interns,
    ) -> bool {
        if call.arguments.len() != 1 {
            return false;
        }
        let Some(host) = call.semantic.host_payload() else {
            return false;
        };
        let helper_key = if is_promise {
            "poll_result"
        } else {
            "poll_once"
        };
        let Some(helper_ref) = host.helper(interns, helper_key) else {
            return false;
        };
        let Some(helper_name) = self
            .ctx
            .items_by_id
            .get(&helper_ref.item)
            .copied()
            .or_else(|| interns.str(helper_ref.link_name))
        else {
            return false;
        };
        if !self.ctx.offered_set.contains(helper_name) {
            return false;
        }
        let Some(helper_item) = self.ctx.table.get(helper_name) else {
            return false;
        };
        let (Some(h_body), Some(h_interns)) = (
            helper_item.jir.body().and_then(Body::as_fn),
            helper_item.jir.interns(),
        ) else {
            return false;
        };
        let future_peeled = peel_global(call.arguments[0].ty, self.ctx.global_types);
        let Some(future_desc) = self.ctx.global_types.get(&future_peeled) else {
            return false;
        };
        if future_desc.layout.needs_drop() {
            let Some(&glue_name) = self
                .ctx
                .drop_glue_by_ty
                .get(&future_peeled)
                .or_else(|| self.ctx.drop_glue_by_ty.get(&call.arguments[0].ty))
            else {
                return false;
            };
            if !self.ctx.offered_set.contains(glue_name) {
                return false;
            }
        }

        for arg in call.arguments.iter().skip(1) {
            self.walk_both(arg.ty, interns);
        }
        self.walk_both(call.destination.ty, interns);
        for &inp in h_body.signature.arguments.iter().skip(1) {
            self.walk_both(inp, h_interns);
        }
        self.walk_both(h_body.signature.result, h_interns);
        true
    }

    /// Handles closure-taking, `HostBox<T>`, module-init, and async-driver `mires.host.*` markers
    /// whose JS host wrappers store a Rust value, closure environment, or coroutine future opaquely
    /// without inspecting its layout.
    fn handle_opaque_host_marker(
        &mut self,
        intrinsic: HostIntrinsic,
        call: &Call,
        interns: &'a Interns,
    ) -> bool {
        let Some(marker) = classify_opaque_host_intrinsic(intrinsic) else {
            return false;
        };
        match marker {
            OpaqueHostMarker::ModuleInit => {
                call.arguments.len() == 1
                    && self.is_offered_module_init_callee(call.arguments[0].ty, interns)
            }
            OpaqueHostMarker::ImportChunk => {
                if call.arguments.len() != 1 {
                    return false;
                }
                self.walk_both(call.arguments[0].ty, interns);
                self.walk_both(call.destination.ty, interns);
                true
            }
            OpaqueHostMarker::BoxNew => {
                matches!(call.arguments.len(), 1 | 2)
                    && self.check_host_box_new(call.arguments[0].ty, interns)
            }
            OpaqueHostMarker::BoxBorrow => {
                call.arguments.len() == 2
                    && self.is_offered_box_borrow_callee(call.arguments[1].ty, interns)
            }
            OpaqueHostMarker::BoxVal => {
                call.arguments.len() == 1 && self.check_host_box_val(call, interns)
            }
            OpaqueHostMarker::BoxUnary => call.arguments.len() == 1,
            OpaqueHostMarker::OpaqueCarrier => call.arguments.len() == 1,
            OpaqueHostMarker::HostTry => {
                call.arguments.len() == 1 && self.handle_host_try_marker(call, interns)
            }
            OpaqueHostMarker::CallbackScoped => {
                call.arguments.len() == 2 && self.handle_scoped_two_closure_marker(call, interns)
            }
            OpaqueHostMarker::SingleClosure {
                closure_idx,
                expected_args,
                check_drop,
            } => {
                call.arguments.len() == expected_args
                    && self.handle_single_closure_marker(call, closure_idx, check_drop, interns)
            }
            OpaqueHostMarker::AsyncDriver { is_promise } => {
                self.handle_async_driver_marker(is_promise, call, interns)
            }
        }
    }

    fn is_offered_internal_static(&self, target: &StaticRef, interns: &Interns) -> bool {
        let Some(name_str) = interns.str(target.link_name) else {
            return false;
        };
        self.ctx.offered_set.contains(name_str)
            && self
                .ctx
                .table
                .get(name_str)
                .is_some_and(|item| !item.linkage.is_exported() && item.dts.is_none())
    }

    fn scan_operand_consts(&mut self, op: &Operand, local: &TypeTable, interns: &'a Interns) {
        let OperandKind::Constant(constant) = &op.kind else {
            return;
        };
        match constant {
            Constant::Pointer {
                target: GlobalReference::Static(stat),
                ..
            } => {
                if !self.is_offered_internal_static(stat, interns) {
                    self.walk_excluded(op.ty, interns);
                }
            }
            Constant::Pointer {
                target: GlobalReference::Function(target),
                ..
            } => {
                let offered = interns
                    .str(target.link_name)
                    .is_some_and(|s| self.ctx.offered_set.contains(s));
                if !offered {
                    self.walk_excluded(op.ty, interns);
                }
            }
            Constant::Memory(tree) => {
                self.scan_const_tree(tree, op.ty, local, interns, 0);
            }
            Constant::Pointer {
                target: GlobalReference::Type(_),
                ..
            }
            | Constant::ZeroSized
            | Constant::Scalar { .. }
            | Constant::String(_) => {}
        }
    }

    /// Protects any struct whose field key is traversed by a `ConstTree::StaticField` /
    /// `StaticSlice` `StaticStep::Field` projection so link-time newtype erasure cannot erase
    /// a property that a static sub-pointer still reads by name.
    fn exclude_static_path_newtypes<'p>(
        &mut self,
        target: &StaticRef,
        path: impl IntoIterator<Item = &'p StaticStep>,
        interns: &Interns,
    ) {
        let Some(static_name) = interns.str(target.link_name) else {
            return;
        };
        let Some(static_item) = self.ctx.table.get(static_name) else {
            return;
        };
        let (Some(s_body), Some(s_interns)) = (
            static_item.jir.body().and_then(Body::as_static),
            static_item.jir.interns(),
        ) else {
            return;
        };
        let mut cur = s_body.ty;
        for step in path {
            let peeled = peel_global(cur, self.ctx.global_types);
            match step {
                StaticStep::Field(field_name) => {
                    self.out.mark_direct(cur, TypeEscapeFlags::NEWTYPE_PINNED);
                    self.out
                        .mark_direct(peeled, TypeEscapeFlags::NEWTYPE_PINNED);
                    let wanted = interns.str(*field_name);
                    let next =
                        lookup_desc(peeled, &s_interns.types, self.ctx.global_types).and_then(
                            |desc| {
                                let fields = match &desc.kind {
                                    TypeKind::Adt {
                                        kind:
                                            AdtKind::Struct { fields, .. }
                                            | AdtKind::Union { fields, .. },
                                        ..
                                    } => fields.as_slice(),
                                    TypeKind::Adt {
                                        kind: AdtKind::Enum { variants, .. },
                                        ..
                                    } => variants.first()?.fields.as_slice(),
                                    TypeKind::Adt {
                                        kind: AdtKind::Opaque,
                                        ..
                                    }
                                    | TypeKind::Bool
                                    | TypeKind::Char
                                    | TypeKind::Integer { .. }
                                    | TypeKind::Float(_)
                                    | TypeKind::Str
                                    | TypeKind::Never
                                    | TypeKind::Tuple(_)
                                    | TypeKind::Array { .. }
                                    | TypeKind::Slice(_)
                                    | TypeKind::Reference { .. }
                                    | TypeKind::RawPointer { .. }
                                    | TypeKind::Pattern(_)
                                    | TypeKind::Opaque
                                    | TypeKind::FnDef { .. }
                                    | TypeKind::FnPtr { .. }
                                    | TypeKind::Dynamic { .. }
                                    | TypeKind::Closure { .. }
                                    | TypeKind::Coroutine(_)
                                    | TypeKind::CoroutineClosure { .. }
                                    | TypeKind::Foreign(_) => return None,
                                };
                                fields.iter().find_map(|f| {
                                    let fname = match f.key {
                                        FieldKey::Name(id) => s_interns.str(id).map(str::to_owned),
                                        FieldKey::Index(i) => Some(format!("_{i}")),
                                        FieldKey::Transparent => None,
                                    };
                                    (fname.as_deref() == wanted).then_some(f.ty)
                                })
                            },
                        );
                    let Some(next_ty) = next else {
                        self.record_sig_edges(s_interns);
                        self.out
                            .seed_closure(s_body.ty, TypeEscapeFlags::NEWTYPE_PINNED);
                        return;
                    };
                    cur = next_ty;
                }
                StaticStep::Index(idx) => {
                    let next = lookup_desc(peeled, &s_interns.types, self.ctx.global_types)
                        .and_then(|desc| match &desc.kind {
                            TypeKind::Array { element, .. } | TypeKind::Slice(element) => {
                                Some(*element)
                            }
                            TypeKind::Tuple(elems) => elems.get(*idx as usize).copied(),
                            TypeKind::Bool
                            | TypeKind::Char
                            | TypeKind::Integer { .. }
                            | TypeKind::Float(_)
                            | TypeKind::Str
                            | TypeKind::Never
                            | TypeKind::Reference { .. }
                            | TypeKind::RawPointer { .. }
                            | TypeKind::Adt { .. }
                            | TypeKind::Pattern(_)
                            | TypeKind::Opaque
                            | TypeKind::FnDef { .. }
                            | TypeKind::FnPtr { .. }
                            | TypeKind::Dynamic { .. }
                            | TypeKind::Closure { .. }
                            | TypeKind::Coroutine(_)
                            | TypeKind::CoroutineClosure { .. }
                            | TypeKind::Foreign(_) => None,
                        });
                    let Some(next_ty) = next else {
                        self.record_sig_edges(s_interns);
                        self.out
                            .seed_closure(s_body.ty, TypeEscapeFlags::NEWTYPE_PINNED);
                        return;
                    };
                    cur = next_ty;
                }
            }
        }
    }

    fn scan_const_tree(
        &mut self,
        tree: &ConstTree,
        ty: TypeId,
        local: &TypeTable,
        interns: &'a Interns,
        depth: u32,
    ) {
        if depth > 64 {
            let peeled = peel_global(ty, self.ctx.global_types);
            self.out.mark_direct(ty, TypeEscapeFlags::NEWTYPE_PINNED);
            self.out
                .mark_direct(peeled, TypeEscapeFlags::NEWTYPE_PINNED);
            return;
        }
        match tree {
            ConstTree::Global {
                target: GlobalReference::Static(stat),
                ..
            } => {
                if !self.is_offered_internal_static(stat, interns) {
                    self.walk_excluded(ty, interns);
                }
            }
            ConstTree::StaticField { target, path } => {
                if !self.is_offered_internal_static(target, interns) {
                    self.walk_excluded(ty, interns);
                }
                self.exclude_static_path_newtypes(target, path.iter(), interns);
            }
            ConstTree::StaticSlice { target, path, .. } => {
                if !self.is_offered_internal_static(target, interns) {
                    self.walk_excluded(ty, interns);
                }
                self.exclude_static_path_newtypes(target, path.iter(), interns);
            }
            ConstTree::Global {
                target: GlobalReference::Function(target),
                ..
            } => {
                let offered = interns
                    .str(target.link_name)
                    .is_some_and(|s| self.ctx.offered_set.contains(s));
                if !offered {
                    self.walk_excluded(ty, interns);
                }
            }
            ConstTree::Reference(inner) => {
                let peeled = peel_global(ty, self.ctx.global_types);
                if let Some(desc) = lookup_desc(peeled, local, self.ctx.global_types) {
                    if let TypeKind::Reference { pointee, .. }
                    | TypeKind::RawPointer { pointee, .. } = desc.kind
                    {
                        self.scan_const_tree(inner, pointee, local, interns, depth + 1);
                    }
                }
            }
            ConstTree::Slice(elems) => {
                let peeled = peel_global(ty, self.ctx.global_types);
                if let Some(desc) = lookup_desc(peeled, local, self.ctx.global_types) {
                    let elem_ty = match desc.kind {
                        TypeKind::Slice(e) | TypeKind::Array { element: e, .. } => Some(e),
                        TypeKind::Reference { pointee, .. }
                        | TypeKind::RawPointer { pointee, .. } => match lookup_desc(
                            peel_global(pointee, self.ctx.global_types),
                            local,
                            self.ctx.global_types,
                        )
                        .map(|d| &d.kind)
                        {
                            Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) => {
                                Some(*e)
                            }
                            _ => Some(pointee),
                        },
                        TypeKind::Bool
                        | TypeKind::Char
                        | TypeKind::Integer { .. }
                        | TypeKind::Float(_)
                        | TypeKind::Str
                        | TypeKind::Never
                        | TypeKind::Tuple(_)
                        | TypeKind::Adt { .. }
                        | TypeKind::Pattern(_)
                        | TypeKind::Opaque
                        | TypeKind::FnDef { .. }
                        | TypeKind::FnPtr { .. }
                        | TypeKind::Dynamic { .. }
                        | TypeKind::Closure { .. }
                        | TypeKind::Coroutine(_)
                        | TypeKind::CoroutineClosure { .. }
                        | TypeKind::Foreign(_) => None,
                    };
                    if let Some(e) = elem_ty {
                        for elem in elems {
                            self.scan_const_tree(elem, e, local, interns, depth + 1);
                        }
                    }
                }
            }
            ConstTree::Aggregate(fields) => {
                self.scan_const_aggregate(fields, ty, local, interns, depth);
            }
            ConstTree::ConstSlot { elements, .. } => {
                let peeled = peel_global(ty, self.ctx.global_types);
                if let Some(desc) = lookup_desc(peeled, local, self.ctx.global_types) {
                    if let TypeKind::Reference { pointee, .. }
                    | TypeKind::RawPointer { pointee, .. } = desc.kind
                    {
                        for elem in elements {
                            self.scan_const_tree(elem, pointee, local, interns, depth + 1);
                        }
                    }
                }
            }
            ConstTree::Variant { variant, fields } => {
                let peeled = peel_global(ty, self.ctx.global_types);
                if let Some(desc) = lookup_desc(peeled, local, self.ctx.global_types) {
                    if let TypeKind::Adt {
                        kind: AdtKind::Enum { variants, .. },
                        ..
                    } = &desc.kind
                    {
                        if let Some(v) = variants.get(*variant) {
                            for (f, fd) in fields.iter().zip(&v.fields) {
                                self.scan_const_tree(f, fd.ty, local, interns, depth + 1);
                            }
                        }
                    }
                }
            }
            ConstTree::Dyn {
                data,
                concrete,
                vtable,
            } => {
                let peeled = peel_global(*concrete, self.ctx.global_types);
                self.out
                    .mark_direct(*concrete, TypeEscapeFlags::VTABLE_CONCRETE);
                self.out
                    .mark_direct(peeled, TypeEscapeFlags::VTABLE_CONCRETE);
                if let ConstTree::Reference(inner) = data.as_ref() {
                    self.scan_const_tree(inner, *concrete, local, interns, depth + 1);
                } else {
                    self.scan_const_tree(data, *concrete, local, interns, depth + 1);
                }
                if let Some(vt_name) = interns.str(*vtable) {
                    if let Some(vt_item) = self.ctx.table.get(vt_name) {
                        for r in &vt_item.refs {
                            if let Some(ref_item) = self.ctx.table.get(r) {
                                if ref_item.kind == ItemKind::Fn
                                    && !self.ctx.offered_set.contains(r.as_str())
                                {
                                    self.walk_excluded(*concrete, interns);
                                    if let (Some(rb), Some(ri)) =
                                        (ref_item.jir.body(), ref_item.jir.interns())
                                    {
                                        self.walk_signature_excluded(rb, ri);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            ConstTree::Unit
            | ConstTree::Scalar { .. }
            | ConstTree::Str(_)
            | ConstTree::Address(_)
            | ConstTree::SliceAddress { .. }
            | ConstTree::Global {
                target: GlobalReference::Type(_),
                ..
            } => {}
        }
    }

    fn scan_const_aggregate(
        &mut self,
        fields: &[ConstTree],
        ty: TypeId,
        local: &TypeTable,
        interns: &'a Interns,
        depth: u32,
    ) {
        let peeled = peel_global(ty, self.ctx.global_types);
        let Some(desc) = lookup_desc(peeled, local, self.ctx.global_types) else {
            self.out.mark_direct(ty, TypeEscapeFlags::NEWTYPE_PINNED);
            self.out
                .mark_direct(peeled, TypeEscapeFlags::NEWTYPE_PINNED);
            return;
        };
        let valid_erased_newtype = matches!(
            &desc.kind,
            TypeKind::Adt {
                kind: AdtKind::Struct {
                    fields: sfields, ..
                },
                ..
            } if fields.len() == sfields.len()
                && single_non_zst_field(sfields, self.ctx.global_types).is_some()
        );
        if !valid_erased_newtype {
            self.out.mark_direct(ty, TypeEscapeFlags::NEWTYPE_PINNED);
            self.out
                .mark_direct(peeled, TypeEscapeFlags::NEWTYPE_PINNED);
        }
        match &desc.kind {
            TypeKind::Array { element, .. } => {
                let elem = *element;
                for f in fields {
                    self.scan_const_tree(f, elem, local, interns, depth + 1);
                }
            }
            TypeKind::Tuple(elems) => {
                for (f, &e_ty) in fields.iter().zip(elems) {
                    self.scan_const_tree(f, e_ty, local, interns, depth + 1);
                }
            }
            TypeKind::Adt {
                kind: AdtKind::Struct { fields: af, .. } | AdtKind::Union { fields: af, .. },
                ..
            } => {
                for (f, fd) in fields.iter().zip(af) {
                    self.scan_const_tree(f, fd.ty, local, interns, depth + 1);
                }
            }
            TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } => {
                if let Some(v) = variants.first() {
                    for (f, fd) in fields.iter().zip(&v.fields) {
                        self.scan_const_tree(f, fd.ty, local, interns, depth + 1);
                    }
                }
            }
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                for (f, &u_ty) in fields.iter().zip(upvars) {
                    self.scan_const_tree(f, u_ty, local, interns, depth + 1);
                }
            }
            TypeKind::Adt {
                kind: AdtKind::Opaque,
                ..
            }
            | TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Slice(_)
            | TypeKind::Reference { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::Pattern(_)
            | TypeKind::Opaque
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::Foreign(_) => {}
        }
    }
}

pub(super) fn option_ref_inner_pointee(
    local: &TypeTable,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    ty: TypeId,
) -> Option<TypeId> {
    let desc = lookup_desc(peel_global(ty, global), local, global)?;
    let TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &desc.kind
    else {
        return None;
    };
    let some_field = variants.iter().find(|v| v.fields.len() == 1)?.fields
        [mires_object::jir::types::FieldIdx(0)]
    .ty;
    let ref_desc = lookup_desc(peel_global(some_field, global), local, global)?;
    let TypeKind::Reference { pointee, .. } = ref_desc.kind else {
        return None;
    };
    Some(pointee)
}

pub(super) fn slice_of_ref_pointee(
    local: &TypeTable,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    ty: TypeId,
) -> Option<TypeId> {
    let ref_desc = lookup_desc(peel_global(ty, global), local, global)?;
    let TypeKind::Reference { pointee, .. } = ref_desc.kind else {
        return None;
    };
    let slice_desc = lookup_desc(peel_global(pointee, global), local, global)?;
    let TypeKind::Slice(elem) = slice_desc.kind else {
        return None;
    };
    let elem_desc = lookup_desc(peel_global(elem, global), local, global)?;
    let TypeKind::Reference { pointee, .. } = elem_desc.kind else {
        return None;
    };
    Some(pointee)
}

pub(super) fn reachable_mir_blocks(body: &Body, fold_runtime_checks: bool) -> BTreeSet<BlockId> {
    let mut visited = BTreeSet::new();
    let Some(fn_body) = body.as_fn() else {
        return visited;
    };
    let blocks = &fn_body.blocks;
    if blocks.is_empty() {
        return visited;
    }
    let mut work = vec![BlockId(0)];
    while let Some(bid) = work.pop() {
        if !visited.insert(bid) {
            continue;
        }
        let Some(block) = blocks.get(bid) else {
            continue;
        };
        let mut const_locals: BTreeMap<LocalId, u128> = BTreeMap::new();
        if fold_runtime_checks {
            for stmt in &block.statements {
                match &stmt.kind {
                    StatementKind::Assign { destination, value } => {
                        if destination.projection.contains(&Projection::Deref) {
                            const_locals.clear();
                        } else if destination.projection.is_empty() {
                            match value {
                                Rvalue::Use(op) => match &op.kind {
                                    OperandKind::RuntimeCheck(v) => {
                                        const_locals.insert(destination.local, u128::from(*v));
                                    }
                                    OperandKind::Constant(Constant::Scalar { bits, .. }) => {
                                        const_locals.insert(destination.local, *bits);
                                    }
                                    OperandKind::Copy(_)
                                    | OperandKind::Move(_)
                                    | OperandKind::Constant(
                                        Constant::ZeroSized
                                        | Constant::String(_)
                                        | Constant::Pointer { .. }
                                        | Constant::Memory(_),
                                    ) => {
                                        const_locals.remove(&destination.local);
                                    }
                                },
                                Rvalue::Reference { place, .. }
                                | Rvalue::RawPointer { place, .. }
                                | Rvalue::Reborrow { place, .. } => {
                                    const_locals.remove(&destination.local);
                                    const_locals.remove(&place.local);
                                }
                                Rvalue::Repeat { .. }
                                | Rvalue::Cast { .. }
                                | Rvalue::Binary { .. }
                                | Rvalue::Unary { .. }
                                | Rvalue::Discriminant(_)
                                | Rvalue::Aggregate { .. }
                                | Rvalue::CopyForDeref(_)
                                | Rvalue::WrapUnsafeBinder(_) => {
                                    const_locals.remove(&destination.local);
                                }
                            }
                        } else {
                            const_locals.remove(&destination.local);
                        }
                    }
                    StatementKind::CopyNonOverlapping { .. } => {
                        const_locals.clear();
                    }
                    StatementKind::SetDiscriminant { .. }
                    | StatementKind::StorageLive(_)
                    | StatementKind::StorageDead(_)
                    | StatementKind::Assume(_)
                    | StatementKind::Nop => {}
                }
            }
        }
        let push_unwind = |u: Unwind, work: &mut Vec<BlockId>| {
            if let Unwind::Cleanup(b) = u {
                work.push(b);
            }
        };
        match &block.terminator {
            Terminator::Goto(b)
            | Terminator::FalseEdge { real: b, .. }
            | Terminator::FalseUnwind { real: b, .. } => {
                work.push(*b);
            }
            Terminator::Switch {
                discriminant,
                targets,
                otherwise,
            } => {
                let folded = if fold_runtime_checks {
                    match &discriminant.kind {
                        OperandKind::RuntimeCheck(v) => Some(u128::from(*v)),
                        OperandKind::Constant(Constant::Scalar { bits, .. }) => Some(*bits),
                        OperandKind::Copy(p) | OperandKind::Move(p) => {
                            if p.projection.is_empty() {
                                const_locals.get(&p.local).copied()
                            } else {
                                None
                            }
                        }
                        OperandKind::Constant(
                            Constant::ZeroSized
                            | Constant::String(_)
                            | Constant::Pointer { .. }
                            | Constant::Memory(_),
                        ) => None,
                    }
                } else {
                    None
                };
                if let Some(val) = folded {
                    let target = targets
                        .iter()
                        .find_map(|&(bits, b)| (bits == val).then_some(b))
                        .unwrap_or(*otherwise);
                    work.push(target);
                } else {
                    work.push(*otherwise);
                    for &(_, b) in targets {
                        work.push(b);
                    }
                }
            }
            Terminator::Call(call) => {
                if let Some(t) = call.target {
                    work.push(t);
                }
                push_unwind(call.unwind, &mut work);
            }
            Terminator::Drop {
                target,
                unwind,
                async_drop,
                ..
            } => {
                work.push(*target);
                push_unwind(*unwind, &mut work);
                if let Some(b) = async_drop {
                    work.push(*b);
                }
            }
            Terminator::Assert {
                condition,
                expected,
                target,
                unwind,
                ..
            } => {
                work.push(*target);
                let proven_ok = fold_runtime_checks
                    && match &condition.kind {
                        OperandKind::RuntimeCheck(v) => *v == *expected,
                        OperandKind::Copy(p) | OperandKind::Move(p) => {
                            p.projection.is_empty()
                                && const_locals
                                    .get(&p.local)
                                    .is_some_and(|&bits| (bits != 0) == *expected)
                        }
                        OperandKind::Constant(_) => false,
                    };
                if !proven_ok {
                    push_unwind(*unwind, &mut work);
                }
            }
            Terminator::Return
            | Terminator::Unreachable
            | Terminator::UnwindResume
            | Terminator::UnwindTerminate(_) => {}
        }
    }
    visited
}

struct IdentityLocalScan {
    bare_writes: Vec<u32>,
    single_write: Vec<Option<(BlockId, usize)>>,
    bare_borrowed: Vec<bool>,
    has_move: Vec<bool>,
    uses: Vec<Vec<(BlockId, usize)>>,
}

impl IdentityLocalScan {
    fn of(fn_body: &FnBody) -> Self {
        let n_locals = fn_body.locals.len();
        let mut scan = Self {
            bare_writes: fn_body
                .locals
                .iter()
                .map(|decl| u32::from(decl.role == LocalRole::Argument))
                .collect(),
            single_write: vec![None; n_locals],
            bare_borrowed: vec![false; n_locals],
            has_move: vec![false; n_locals],
            uses: vec![Vec::new(); n_locals],
        };
        for (bb, block) in fn_body.blocks.iter_enumerated() {
            for (stmt_idx, stmt) in block.statements.iter().enumerate() {
                scan.scan_stmt(stmt, bb, stmt_idx * 2);
            }
            scan.scan_terminator(&block.terminator, bb, block.statements.len() * 2);
        }
        scan
    }

    fn record_place_use(
        &mut self,
        place: &Place,
        bb: BlockId,
        pos: usize,
        is_borrow: bool,
        is_move: bool,
    ) {
        if place
            .projection
            .iter()
            .any(|p| matches!(p, Projection::Deref))
        {
            return;
        }
        let idx = place.local.0 as usize;
        if idx >= self.uses.len() {
            return;
        }
        if is_borrow {
            self.bare_borrowed[idx] = true;
        }
        if is_move {
            self.has_move[idx] = true;
        }
        self.uses[idx].push((bb, pos));
    }

    fn record_operand(&mut self, op: &Operand, bb: BlockId, pos: usize) {
        match &op.kind {
            OperandKind::Copy(place) => self.record_place_use(place, bb, pos, false, false),
            OperandKind::Move(place) => self.record_place_use(place, bb, pos, false, true),
            OperandKind::Constant(_) | OperandKind::RuntimeCheck(_) => {}
        }
    }

    fn record_bare_write(&mut self, dest: &Place, bb: BlockId, write_pos: usize) {
        if dest.projection.is_empty() {
            let idx = dest.local.0 as usize;
            if idx < self.bare_writes.len() {
                self.bare_writes[idx] = self.bare_writes[idx].saturating_add(1);
                if self.bare_writes[idx] == 1 {
                    self.single_write[idx] = Some((bb, write_pos));
                }
            }
        }
    }

    fn scan_stmt(&mut self, stmt: &Statement, bb: BlockId, read_pos: usize) {
        let write_pos = read_pos + 1;
        match &stmt.kind {
            StatementKind::Assign { destination, value } => {
                match value {
                    Rvalue::Use(op)
                    | Rvalue::Repeat { value: op, .. }
                    | Rvalue::Cast { value: op, .. }
                    | Rvalue::Unary { value: op, .. }
                    | Rvalue::WrapUnsafeBinder(op) => self.record_operand(op, bb, read_pos),
                    Rvalue::Binary { left, right, .. } => {
                        self.record_operand(left, bb, read_pos);
                        self.record_operand(right, bb, read_pos);
                    }
                    Rvalue::Aggregate { operands, .. } => {
                        for op in operands {
                            self.record_operand(op, bb, read_pos);
                        }
                    }
                    Rvalue::Reference { place, .. }
                    | Rvalue::RawPointer { place, .. }
                    | Rvalue::Reborrow { place, .. } => {
                        self.record_place_use(place, bb, read_pos, true, false);
                    }
                    Rvalue::Discriminant(place) | Rvalue::CopyForDeref(place) => {
                        self.record_place_use(place, bb, read_pos, false, false);
                    }
                }
                self.record_bare_write(destination, bb, write_pos);
            }
            StatementKind::Assume(op) => self.record_operand(op, bb, read_pos),
            StatementKind::CopyNonOverlapping {
                source,
                destination,
                count,
            } => {
                for op in [source, destination, count] {
                    self.record_operand(op, bb, read_pos);
                }
            }
            StatementKind::SetDiscriminant { place, .. } => {
                self.record_place_use(place, bb, read_pos, !place.projection.is_empty(), false);
            }
            StatementKind::StorageLive(_) | StatementKind::StorageDead(_) | StatementKind::Nop => {}
        }
    }

    fn scan_terminator(&mut self, term: &Terminator, bb: BlockId, read_pos: usize) {
        let write_pos = read_pos + 1;
        match term {
            Terminator::Call(call) => {
                if let Some(f) = call.callee.indirect_function() {
                    self.record_operand(f, bb, read_pos);
                }
                for arg in &call.arguments {
                    self.record_operand(arg, bb, read_pos);
                }
                self.record_bare_write(&call.destination, bb, write_pos);
            }
            Terminator::Drop { place, glue, .. } => {
                self.record_place_use(place, bb, read_pos, !matches!(glue, DropGlue::None), false);
            }
            Terminator::Switch { discriminant, .. } => {
                self.record_operand(discriminant, bb, read_pos);
            }
            Terminator::Assert { condition, .. } => {
                self.record_operand(condition, bb, read_pos);
            }
            Terminator::Goto(_)
            | Terminator::Return
            | Terminator::Unreachable
            | Terminator::UnwindResume
            | Terminator::UnwindTerminate(_)
            | Terminator::FalseEdge { .. }
            | Terminator::FalseUnwind { .. } => {}
        }
    }
}

fn push_mir_block_succs(fn_body: &FnBody, bb: BlockId, out: &mut Vec<BlockId>) {
    let Some(block) = fn_body.blocks.get(bb) else {
        return;
    };
    let push_unwind = |u: Unwind, out: &mut Vec<BlockId>| {
        if let Unwind::Cleanup(b) = u {
            out.push(b);
        }
    };
    match &block.terminator {
        Terminator::Goto(b)
        | Terminator::FalseEdge { real: b, .. }
        | Terminator::FalseUnwind { real: b, .. } => out.push(*b),
        Terminator::Switch {
            targets, otherwise, ..
        } => {
            out.push(*otherwise);
            for &(_, b) in targets {
                out.push(b);
            }
        }
        Terminator::Call(call) => {
            if let Some(t) = call.target {
                out.push(t);
            }
            push_unwind(call.unwind, out);
        }
        Terminator::Drop {
            target,
            unwind,
            async_drop,
            ..
        } => {
            out.push(*target);
            push_unwind(*unwind, out);
            if let Some(b) = async_drop {
                out.push(*b);
            }
        }
        Terminator::Assert { target, unwind, .. } => {
            out.push(*target);
            push_unwind(*unwind, out);
        }
        Terminator::Return
        | Terminator::Unreachable
        | Terminator::UnwindResume
        | Terminator::UnwindTerminate(_) => {}
    }
}

/// Collects local types that may undergo in-place identity-preserving overwrites
/// (`ssa::Analysis::identity_preserved_locals` or `emit/places.rs::cell_preserves_identity`)
/// despite only ever taking shared borrows (`&x`) and bare local reassignments (`x = ...`).
///
/// Both SSA construction (`Analysis::of`) and JS cell emission scan all blocks of `fn_body` and
/// may emit `StoreThrough` / `overwrite_indirect` in place whenever a bare-borrowed local is
/// written more than once or demoted to a `Cell` inside a loop. Shared between monolithic
/// `scan.rs` and ThinLTO `partition_facts.rs` so both pipelines fail closed identically.
pub(super) fn collect_identity_mutated_local_types(fn_body: &FnBody) -> Vec<TypeId> {
    if fn_body.locals.is_empty() {
        return Vec::new();
    }
    let scan = IdentityLocalScan::of(fn_body);
    let n_blocks = fn_body.blocks.len();
    let mut reach_avoid_cache: BTreeMap<BlockId, Vec<bool>> = BTreeMap::new();
    let mut in_cycle_cache: BTreeMap<BlockId, bool> = BTreeMap::new();
    let mut out = Vec::new();

    for (local_id, decl) in fn_body.locals.iter_enumerated() {
        let idx = local_id.0 as usize;
        if !scan.bare_borrowed[idx] {
            continue;
        }
        if scan.bare_writes[idx] != 1 {
            out.push(decl.ty);
            continue;
        }
        let Some((wb, wpos)) = scan.single_write[idx] else {
            // Argument with 0 MIR writes: entry-dominated and at most 1 store total.
            continue;
        };
        if scan.has_move[idx] {
            let in_cycle = *in_cycle_cache.entry(wb).or_insert_with(|| {
                let mut seen = vec![false; n_blocks];
                let mut work = Vec::new();
                push_mir_block_succs(fn_body, wb, &mut work);
                while let Some(b) = work.pop() {
                    if b == wb {
                        return true;
                    }
                    let bi = b.0 as usize;
                    if bi < seen.len() && !seen[bi] {
                        seen[bi] = true;
                        push_mir_block_succs(fn_body, b, &mut work);
                    }
                }
                false
            });
            if in_cycle {
                out.push(decl.ty);
                continue;
            }
        }
        let mut undominated = false;
        for &(ub, upos) in &scan.uses[idx] {
            if ub == wb {
                if upos < wpos {
                    undominated = true;
                    break;
                }
            } else {
                let reached_without_wb = reach_avoid_cache.entry(wb).or_insert_with(|| {
                    let mut seen = vec![false; n_blocks];
                    if wb != BlockId(0) && n_blocks > 0 {
                        let mut work = vec![BlockId(0)];
                        seen[0] = true;
                        while let Some(b) = work.pop() {
                            let mut succs = Vec::new();
                            push_mir_block_succs(fn_body, b, &mut succs);
                            for s in succs {
                                if s == wb {
                                    continue;
                                }
                                let si = s.0 as usize;
                                if si < seen.len() && !seen[si] {
                                    seen[si] = true;
                                    work.push(s);
                                }
                            }
                        }
                    }
                    seen
                });
                let ui = ub.0 as usize;
                if ui >= reached_without_wb.len() || reached_without_wb[ui] {
                    undominated = true;
                    break;
                }
            }
        }
        if undominated {
            out.push(decl.ty);
        }
    }

    out
}

#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) enum RefPlaceMode {
    SharedRef,
    MutRef,
    RawPointer,
}

/// Whether `item` is an offered typed-heap allocator hook (`mires_typed_alloc`,
/// `mires_typed_realloc`, `mires_typed_dealloc`, `mires_typed_dealloc_raw`, `mires_box_new`) or
/// an offered standard container drop (`BodySemantic::StdContainerDrop`: `alloc::{vec,raw_vec,boxed}::Drop`).
///
/// Their fallback bodies cast `*mut u8`/`NonNull<u8>`/`NonNull<[u8]>` <-> `*mut T` strictly for
/// allocator plumbing without observing or byte-reinterpreting `TaggedInt` payloads (and `pod_codec`
/// explicitly rejects `TaggedInt`, so fallback byte unscaling always allocates typed JS slots).
#[inline]
pub(super) fn is_offered_typed_alloc_hook(item: &LinkItem, item_is_offered: bool) -> bool {
    item_is_offered
        && matches!(
            item.jir.semantic(),
            Some(
                BodySemantic::StdContainerDrop
                    | BodySemantic::Standard(
                        StandardOperation::TypedAlloc
                            | StandardOperation::TypedRealloc
                            | StandardOperation::TypedDealloc
                            | StandardOperation::TypedDeallocRaw
                            | StandardOperation::BoxNew
                    )
            )
        )
}

/// Whether `item` is an offered `Vec<T>::drop` (`StandardOperation::VecDrop`).
///
/// `Vec::drop` takes `&raw mut (*slice)` solely to invoke `ptr::drop_in_place`, which is a no-op
/// for `!needs_drop()` `TaggedInt` enums (and replaced natively under `NativeVec`).
#[inline]
pub(super) fn is_offered_vec_drop_item(item: &LinkItem, item_is_offered: bool) -> bool {
    item_is_offered
        && matches!(
            item.jir.semantic(),
            Some(BodySemantic::Standard(StandardOperation::VecDrop))
        )
}

pub(super) trait TaggedIntScanSink {
    fn mark_tagged_int_disqualified(&mut self, ty: TypeId);
    fn seed_tagged_int_disqualified_closure(&mut self, ty: TypeId);
    fn seed_ref_addr_observed(&mut self, ty: TypeId);
    fn record_ref_field_edge(&mut self, owner: TypeId, field: TypeId);
    fn record_tagged_int_payload_ref(&mut self, enum_ty: TypeId, ref_ty: TypeId);
}

struct ChunkTaggedIntSink<'a> {
    out: &'a mut RawScanOutput,
    global_types: &'a BTreeMap<TypeId, TypeDescriptor>,
}

impl TaggedIntScanSink for ChunkTaggedIntSink<'_> {
    fn mark_tagged_int_disqualified(&mut self, ty: TypeId) {
        self.out
            .mark_direct(ty, TypeEscapeFlags::TAGGED_INT_DISQUALIFIED);
        let peeled = peel_global(ty, self.global_types);
        if peeled != ty {
            self.out
                .mark_direct(peeled, TypeEscapeFlags::TAGGED_INT_DISQUALIFIED);
        }
    }

    fn seed_tagged_int_disqualified_closure(&mut self, ty: TypeId) {
        self.out
            .seed_closure(ty, TypeEscapeFlags::TAGGED_INT_DISQUALIFIED);
    }

    fn seed_ref_addr_observed(&mut self, ty: TypeId) {
        self.out
            .seed_closure(ty, TypeEscapeFlags::REF_ADDR_OBSERVED);
    }

    fn record_ref_field_edge(&mut self, owner: TypeId, field: TypeId) {
        if owner != field {
            self.out.ref_field_edges.insert((owner, field));
        }
    }

    fn record_tagged_int_payload_ref(&mut self, enum_ty: TypeId, ref_ty: TypeId) {
        self.out.tagged_int_payload_refs.insert((enum_ty, ref_ty));
    }
}

/// Computes which locals in `fn_body` are single-assignment temporaries whose ONLY reads are
/// direct dereferences (`*local` or `(*local).field...`) without reborrowing, raw pointers,
/// calls, casts, returns, or writes through `*local`.
///
/// Shared between whole-program `scan.rs` and ThinLTO `partition_facts.rs`.
pub(super) fn compute_local_only_deref(fn_body: &FnBody) -> Vec<bool> {
    let n = fn_body.locals.len();
    let mut ok: Vec<bool> = fn_body
        .locals
        .iter()
        .map(|decl| !matches!(decl.role, LocalRole::Return | LocalRole::Argument))
        .collect();
    let mut writes: Vec<u32> = vec![0; n];

    let check_place = |place: &Place, allow_deref_read: bool, ok: &mut [bool]| {
        let idx = place.local.0 as usize;
        if idx < ok.len()
            && (!allow_deref_read || !matches!(place.projection.first(), Some(Projection::Deref)))
        {
            ok[idx] = false;
        }
        for step in &place.projection {
            if let Projection::Index(index_local) = step {
                if let Some(slot) = ok.get_mut(index_local.0 as usize) {
                    *slot = false;
                }
            }
        }
    };
    let check_operand = |op: &Operand, ok: &mut [bool]| match &op.kind {
        OperandKind::Copy(place) | OperandKind::Move(place) => check_place(place, true, ok),
        OperandKind::Constant(_) | OperandKind::RuntimeCheck(_) => {}
    };

    for block in &fn_body.blocks {
        for stmt in &block.statements {
            match &stmt.kind {
                StatementKind::Assign { destination, value } => {
                    match value {
                        Rvalue::Use(op)
                        | Rvalue::Repeat { value: op, .. }
                        | Rvalue::Cast { value: op, .. }
                        | Rvalue::Unary { value: op, .. }
                        | Rvalue::WrapUnsafeBinder(op) => check_operand(op, &mut ok),
                        Rvalue::Binary { left, right, .. } => {
                            check_operand(left, &mut ok);
                            check_operand(right, &mut ok);
                        }
                        Rvalue::Aggregate { operands, .. } => {
                            for op in operands {
                                check_operand(op, &mut ok);
                            }
                        }
                        Rvalue::Reference { place, .. }
                        | Rvalue::Reborrow { place, .. }
                        | Rvalue::RawPointer { place, .. } => check_place(place, false, &mut ok),
                        Rvalue::Discriminant(place) | Rvalue::CopyForDeref(place) => {
                            check_place(place, true, &mut ok);
                        }
                    }
                    if destination.projection.is_empty() {
                        let idx = destination.local.0 as usize;
                        if idx < writes.len() {
                            writes[idx] = writes[idx].saturating_add(1);
                            if writes[idx] > 1 {
                                ok[idx] = false;
                            }
                        }
                    } else {
                        check_place(destination, false, &mut ok);
                    }
                }
                StatementKind::Assume(op) => check_operand(op, &mut ok),
                StatementKind::CopyNonOverlapping {
                    source,
                    destination,
                    count,
                } => {
                    check_operand(source, &mut ok);
                    check_operand(destination, &mut ok);
                    check_operand(count, &mut ok);
                }
                StatementKind::SetDiscriminant { place, .. } => {
                    check_place(place, false, &mut ok);
                }
                StatementKind::StorageLive(_)
                | StatementKind::StorageDead(_)
                | StatementKind::Nop => {}
            }
        }
        match &block.terminator {
            Terminator::Call(call) => {
                if let Some(f) = call.callee.indirect_function() {
                    check_operand(f, &mut ok);
                }
                for arg in &call.arguments {
                    check_operand(arg, &mut ok);
                }
                check_place(&call.destination, false, &mut ok);
            }
            Terminator::Drop { place, glue, .. } => {
                check_place(place, matches!(glue, DropGlue::None), &mut ok);
            }
            Terminator::Switch { discriminant, .. } => check_operand(discriminant, &mut ok),
            Terminator::Assert { condition, .. } => check_operand(condition, &mut ok),
            Terminator::Goto(_)
            | Terminator::Return
            | Terminator::Unreachable
            | Terminator::UnwindResume
            | Terminator::UnwindTerminate(_)
            | Terminator::FalseEdge { .. }
            | Terminator::FalseUnwind { .. } => {}
        }
    }
    ok
}

fn peel_local_or_global_scan(
    mut ty: TypeId,
    local: &TypeTable,
    global: &BTreeMap<TypeId, TypeDescriptor>,
) -> TypeId {
    let mut seen = crate::analysis::type_escape::TypeCycleGuard::default();
    while seen.insert(ty) {
        let Some(desc) = lookup_desc(ty, local, global) else {
            break;
        };
        if desc.js.peeled == ty {
            break;
        }
        ty = desc.js.peeled;
    }
    ty
}

/// Audits `Reference`, `Reborrow`, and `RawPointer` places for `TaggedInt` eligibility:
/// - Any `RawPointer` targeting an enum or descending through `Downcast` disqualifies `TaggedInt`.
/// - Any mutable `Reference`/`Reborrow` descending through `Downcast` + non-ZST `Field`
///   disqualifies `TaggedInt`.
/// - A shared `Reference`/`Reborrow` descending through `Downcast` + non-ZST `Field` is allowed
///   unconditionally when assigned to a `local_only_deref` temp; otherwise records `(enum_ty,
///   place.ty)` so `resolve_tagged_int_payload_ref_disqualifications` fails closed if the
///   borrowed reference type's address is ever observed.
/// - Records `ref_field_edges` for `[Deref, Field...]` chains and `REF_ADDR_OBSERVED` when
///   `RawPointer` dereferences a Rust reference (`&raw const *r`).
#[expect(
    clippy::too_many_arguments,
    reason = "shared place auditor across whole-program and ThinLTO scanners"
)]
pub(super) fn scan_tagged_int_ref_place(
    dest: &Place,
    place: &Place,
    mode: RefPlaceMode,
    allow_whole_raw_ptr: bool,
    local_only_deref: &[bool],
    locals: &[crate::jir::semantic::Local],
    local: &TypeTable,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    sink: &mut impl TaggedIntScanSink,
) {
    if mode == RefPlaceMode::RawPointer
        && (!allow_whole_raw_ptr
            || place
                .projection
                .iter()
                .any(|step| matches!(step, Projection::Downcast { .. })))
    {
        sink.mark_tagged_int_disqualified(place.ty);
    }
    let Some(root_local) = locals.get(place.local.0 as usize) else {
        if mode == RefPlaceMode::RawPointer {
            sink.seed_ref_addr_observed(place.ty);
        }
        return;
    };
    let mut cur_ty = root_local.ty;
    let mut pending_downcast_enum: Option<TypeId> = None;
    let mut deref_pointee: Option<TypeId> = None;
    let mut passed_downcast_enum: Option<TypeId> = None;

    for step in &place.projection {
        match step {
            Projection::Deref => {
                if let Some(enum_ty) = pending_downcast_enum.take().or(passed_downcast_enum.take())
                {
                    sink.mark_tagged_int_disqualified(enum_ty);
                }
                let peeled = peel_local_or_global_scan(cur_ty, local, global);
                match lookup_desc(peeled, local, global).map(|d| &d.kind) {
                    Some(TypeKind::Reference { pointee, .. }) => {
                        if mode == RefPlaceMode::RawPointer {
                            sink.seed_ref_addr_observed(*pointee);
                        }
                        deref_pointee = Some(*pointee);
                        cur_ty = *pointee;
                    }
                    Some(TypeKind::RawPointer { pointee, .. }) => {
                        deref_pointee = None;
                        cur_ty = *pointee;
                    }
                    _ => {
                        if mode == RefPlaceMode::RawPointer {
                            sink.seed_ref_addr_observed(cur_ty);
                            sink.seed_ref_addr_observed(place.ty);
                        }
                        return;
                    }
                }
            }
            Projection::Downcast { .. } => {
                pending_downcast_enum = Some(cur_ty);
                if mode == RefPlaceMode::RawPointer {
                    sink.mark_tagged_int_disqualified(cur_ty);
                }
            }
            Projection::Field { ty: field_ty, .. } => {
                if let Some(enum_ty) = pending_downcast_enum.take() {
                    let known_zst =
                        lookup_desc(*field_ty, local, global).is_some_and(|d| d.layout.is_zst());
                    if !known_zst {
                        match mode {
                            RefPlaceMode::RawPointer | RefPlaceMode::MutRef => {
                                sink.mark_tagged_int_disqualified(enum_ty);
                            }
                            RefPlaceMode::SharedRef => {
                                let is_local_only = dest.projection.is_empty()
                                    && local_only_deref
                                        .get(dest.local.0 as usize)
                                        .copied()
                                        .unwrap_or(false);
                                if !is_local_only {
                                    sink.record_tagged_int_payload_ref(enum_ty, place.ty);
                                    if *field_ty != place.ty {
                                        sink.record_tagged_int_payload_ref(enum_ty, *field_ty);
                                    }
                                    passed_downcast_enum = Some(enum_ty);
                                }
                            }
                        }
                    }
                }
                if let Some(owner_ty) = deref_pointee {
                    sink.record_ref_field_edge(owner_ty, *field_ty);
                    deref_pointee = Some(*field_ty);
                }
                cur_ty = *field_ty;
            }
            Projection::Index(_)
            | Projection::ConstantIndex { .. }
            | Projection::Subslice { .. } => {
                if let Some(enum_ty) = pending_downcast_enum.take() {
                    sink.mark_tagged_int_disqualified(enum_ty);
                }
                let peeled = peel_local_or_global_scan(cur_ty, local, global);
                let elem_ty = match lookup_desc(peeled, local, global).map(|d| &d.kind) {
                    Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => {
                        Some(*element)
                    }
                    _ => None,
                };
                if let Some(elem) = elem_ty {
                    if let Some(owner_ty) = deref_pointee {
                        sink.record_ref_field_edge(owner_ty, elem);
                        deref_pointee = Some(elem);
                    }
                    cur_ty = elem;
                } else {
                    if mode == RefPlaceMode::RawPointer {
                        sink.seed_ref_addr_observed(place.ty);
                    }
                    return;
                }
            }
            Projection::OpaqueCast(ty) | Projection::UnwrapUnsafeBinder(ty) => {
                if let Some(enum_ty) = pending_downcast_enum.take() {
                    sink.mark_tagged_int_disqualified(enum_ty);
                }
                cur_ty = *ty;
            }
        }
    }
}

/// Returns `true` when `from_ty -> to_ty` is a raw/reference pointer cast where at least one
/// peeled pointee is `u8` or `[u8]` (used strictly inside offered typed-heap allocator hooks).
fn is_alloc_byte_ptr_cast(
    from_ty: TypeId,
    to_ty: TypeId,
    local: &TypeTable,
    global: &BTreeMap<TypeId, TypeDescriptor>,
) -> bool {
    let pointee = |ty: TypeId| -> Option<TypeId> {
        let p = peel_local_or_global_scan(ty, local, global);
        match lookup_desc(p, local, global).map(|d| &d.kind) {
            Some(TypeKind::RawPointer { pointee, .. } | TypeKind::Reference { pointee, .. }) => {
                Some(*pointee)
            }
            _ => None,
        }
    };
    let is_byte_pointee = |pt: TypeId| -> bool {
        let p = peel_local_or_global_scan(pt, local, global);
        match lookup_desc(p, local, global).map(|d| &d.kind) {
            Some(TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            }) => true,
            Some(TypeKind::Slice(el)) => {
                let ep = peel_local_or_global_scan(*el, local, global);
                matches!(
                    lookup_desc(ep, local, global).map(|d| &d.kind),
                    Some(TypeKind::Integer {
                        signed: false,
                        width: IntWidth::W8,
                    })
                )
            }
            _ => false,
        }
    };
    let (Some(fp), Some(tp)) = (pointee(from_ty), pointee(to_ty)) else {
        return false;
    };
    is_byte_pointee(fp) || is_byte_pointee(tp)
}

/// Audits `Rvalue::Cast` for pointer-address observation (`REF_ADDR_OBSERVED`) on `&T` pointees
/// and unsafe transmute / pointer-reinterpretation disqualification (`TAGGED_INT_DISQUALIFIED`).
pub(super) fn scan_tagged_int_cast(
    kind: CastKind,
    op_ty: TypeId,
    result_ty: TypeId,
    is_offered_typed_alloc_hook: bool,
    local: &TypeTable,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    sink: &mut impl TaggedIntScanSink,
) {
    if matches!(kind, CastKind::Transmute | CastKind::PtrToPtr) {
        let is_transmute = kind == CastKind::Transmute;
        let skip_alloc_byte_cast =
            is_offered_typed_alloc_hook && is_alloc_byte_ptr_cast(op_ty, result_ty, local, global);
        if !skip_alloc_byte_cast {
            match check_smi_cast_safety(is_transmute, op_ty, result_ty, local, global) {
                SmiCastSafety::Safe => {}
                SmiCastSafety::Unsafe => {
                    sink.seed_tagged_int_disqualified_closure(op_ty);
                    sink.seed_tagged_int_disqualified_closure(result_ty);
                }
                SmiCastSafety::MissingDescriptor => {
                    // When `global` is empty (ThinLTO partition scan), `smi.record_cast` defers
                    // the pair into `deferred_smi_casts`, which resolves both `BIT_TRANSMUTED`
                    // and `BIT_TAGGED_INT_DISQUALIFIED` once `DenseTypeGraph` is assembled.
                    if !global.is_empty() {
                        sink.seed_tagged_int_disqualified_closure(op_ty);
                        sink.seed_tagged_int_disqualified_closure(result_ty);
                    }
                }
            }
        }
    }
    match kind {
        CastKind::Transmute
        | CastKind::PointerExposeProvenance
        | CastKind::PointerWithExposedProvenance => {
            sink.seed_ref_addr_observed(op_ty);
            sink.seed_ref_addr_observed(result_ty);
        }
        CastKind::PtrToPtr
        | CastKind::PointerCoercion
        | CastKind::FnPtrToPtr
        | CastKind::DynUpcast { .. } => {
            let op_peeled = peel_local_or_global_scan(op_ty, local, global);
            match lookup_desc(op_peeled, local, global).map(|d| &d.kind) {
                Some(TypeKind::Reference { pointee, .. }) => {
                    sink.seed_ref_addr_observed(*pointee);
                }
                None => {
                    sink.seed_ref_addr_observed(op_ty);
                }
                _ => {}
            }
        }
        CastKind::IntToInt
        | CastKind::FloatToInt
        | CastKind::FloatToFloat
        | CastKind::IntToFloat
        | CastKind::Subtype => {}
    }
}

/// Audits `Callee::Intrinsic` calls for pointer-address observation (`REF_ADDR_OBSERVED`) on
/// reference arguments and unsafe `transmute`/`transmute_unchecked` disqualification.
pub(super) fn scan_tagged_int_call_intrinsic(
    call: &Call,
    local: &TypeTable,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    interns: &Interns,
    sink: &mut impl TaggedIntScanSink,
) {
    let Callee::Intrinsic { name, types, .. } = &call.callee else {
        return;
    };
    let intr = interns.str(*name);
    if matches!(intr, Some("transmute" | "transmute_unchecked")) {
        for &ty in types {
            sink.seed_ref_addr_observed(ty);
        }
        for arg in &call.arguments {
            sink.seed_ref_addr_observed(arg.ty);
        }
        sink.seed_ref_addr_observed(call.destination.ty);
        if call.arguments.len() != 1 {
            for &ty in types {
                sink.seed_tagged_int_disqualified_closure(ty);
            }
            for arg in &call.arguments {
                sink.seed_tagged_int_disqualified_closure(arg.ty);
            }
            sink.seed_tagged_int_disqualified_closure(call.destination.ty);
        } else {
            let from_ty = call.arguments[0].ty;
            let to_ty = call.destination.ty;
            match check_smi_cast_safety(true, from_ty, to_ty, local, global) {
                SmiCastSafety::Safe => {}
                SmiCastSafety::Unsafe => {
                    sink.seed_tagged_int_disqualified_closure(from_ty);
                    sink.seed_tagged_int_disqualified_closure(to_ty);
                }
                SmiCastSafety::MissingDescriptor => {
                    if !global.is_empty() {
                        sink.seed_tagged_int_disqualified_closure(from_ty);
                        sink.seed_tagged_int_disqualified_closure(to_ty);
                    }
                }
            }
        }
        return;
    }
    if matches!(
        intr,
        Some("size_of_val" | "min_align_of_val" | "likely" | "unlikely" | "assume")
    ) {
        return;
    }
    for arg in &call.arguments {
        let peeled = peel_local_or_global_scan(arg.ty, local, global);
        match lookup_desc(peeled, local, global).map(|d| &d.kind) {
            Some(TypeKind::Reference { pointee, .. }) => {
                sink.seed_ref_addr_observed(*pointee);
            }
            None => {
                sink.seed_ref_addr_observed(arg.ty);
            }
            _ => {}
        }
    }
}

/// Propagates `REF_ADDR_OBSERVED` backwards along `ref_field_edges` and marks any enum whose
/// non-local shared payload borrow reaches an address-observed / boundary-escaping type with
/// [`TypeEscapeFlags::TAGGED_INT_DISQUALIFIED`].
pub(super) fn resolve_tagged_int_payload_ref_disqualifications(
    global_types: &BTreeMap<TypeId, TypeDescriptor>,
    ref_field_edges: &BTreeSet<(TypeId, TypeId)>,
    tagged_int_payload_refs: &BTreeSet<(TypeId, TypeId)>,
    audit: &mut TypeEscapeAudit,
) {
    if tagged_int_payload_refs.is_empty() {
        return;
    }
    let bad_mask = TypeEscapeFlags::REF_ADDR_OBSERVED
        | TypeEscapeFlags::EXPORTED
        | TypeEscapeFlags::HOST_BOUNDARY
        | TypeEscapeFlags::UNLOWERED_REF;
    let mut rev_edges: BTreeMap<TypeId, Vec<TypeId>> = BTreeMap::new();
    let mut work: Vec<TypeId> = Vec::new();
    for &(owner, field) in ref_field_edges {
        rev_edges.entry(field).or_default().push(owner);
        if audit.intersects(field, bad_mask) {
            work.push(field);
        }
    }
    let mut observed: BTreeSet<TypeId> = work.iter().copied().collect();
    while let Some(child) = work.pop() {
        if let Some(owners) = rev_edges.get(&child) {
            for &owner in owners {
                if observed.insert(owner) {
                    audit.mark_direct(owner, TypeEscapeFlags::REF_ADDR_OBSERVED);
                    work.push(owner);
                }
            }
        }
    }
    for &(enum_ty, ref_ty) in tagged_int_payload_refs {
        if observed.contains(&ref_ty) || audit.intersects(ref_ty, bad_mask) {
            audit.mark_direct(enum_ty, TypeEscapeFlags::TAGGED_INT_DISQUALIFIED);
            let peeled = peel_global(enum_ty, global_types);
            if peeled != enum_ty {
                audit.mark_direct(peeled, TypeEscapeFlags::TAGGED_INT_DISQUALIFIED);
            }
        }
    }
}
