//! Whole-program and partitioned `HostUtf16` string region solver.
//!
//! When `fat_str` is inactive and universal `NativeString` (`{ s }` / `{ s, cap }`) is enabled
//! without observed `String::capacity`, functions that never rely on UTF-8 byte offsets or raw
//! byte-slicing can hold `&str` and `NativeString.s` directly as well-formed JavaScript UTF-16
//! strings (`StrWireRepr::HostUtf16`), using exact UTF-8 byte-length (`__rt.utf8_byte_len`) and
//! UTF-8 byte-order comparison (`__rt.hstr_cmp` / `__rt.utf8_cmp_utf16`) helpers where needed.
//!
//! Byte-offset-slicing kernels (such as parsers using `&s[i..j]`, `StrByteAt`, or `core::fmt`)
//! remain in `StrWireRepr::Bytes`, with one-way `$h2b` boundary adapters bridging cold direct
//! `HostUtf16 -> Bytes` calls that pass bare `&str` / `String` / `&String`.

use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::ControlFlow;

use mires_jir_ssa::repr::{
    Carrier, CellId, Func, Op, OpKind, Proj, RBlockId, RCallee, RTerm, Root, ValueId,
};
use mires_object::index_vec::{Idx, IndexVec};
use mires_object::item::JsName;
use mires_object::jir::interns::{Interns, SigId};
use mires_object::jir::origin::CallerLocation;
use mires_object::jir::semantic::{
    BinaryOp, Body, BodySemantic, CallSemantic, CastKind, ConstTree, DefinitionId, DropGlue,
    GlobalReference, HostPayload, ItemId, StandardOperation, UnaryOp, VtableMethod,
};
use mires_object::jir::types::{
    AdtKind, BoundaryKind, RepresentationCandidate, TypeId, TypeKind, TypeTable,
};

use crate::analysis::std_index::{visit_const_tree_refs, ConstTreeRef};
use crate::analysis::vocab::Mutability;
use crate::item::LinkItem;
use crate::jir::decline::Decline;
use crate::lower::js::host::{DropGlueIndex, ItemIndex};
use crate::lower::js::value;
use crate::plan::native_types::NativeBody;

/// How a direct `HostUtf16 -> Bytes` argument or return value is bridged by a `$h2b` adapter.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum HostBridgeKind {
    /// Non-string value: passed through unchanged.
    Pass,
    /// Shared `&str`: `HostUtf16 -> Bytes` via `__rt.bstr_in`, `Bytes -> HostUtf16` via `__rt.bstr_out`.
    StrRef,
    /// Owned `String` (`{ s, cap }`): converts `.s` into a fresh `{ s, cap: s.length }`.
    OwnedString,
    /// Shared `&String`: converts `.s` into a fresh `{ s, cap: s.length }` view for read-only callee.
    SharedStringRef,
}

/// Signature bridge specification for one direct `HostUtf16 -> Bytes` callee.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct HostToBytesAdapter {
    pub(crate) params: Vec<HostBridgeKind>,
    pub(crate) result: HostBridgeKind,
    pub(crate) caller_location: bool,
}

/// Partitioned `HostUtf16` plan: `host_items` lower with `StrWireRepr::HostUtf16`, while remaining
/// items lower with `StrWireRepr::Bytes` and direct `H -> B` edges route through `$h2b` adapters.
#[derive(Clone, Debug, Default)]
pub(crate) struct ActiveHostStrRegion {
    pub(crate) host_items: BTreeSet<JsName>,
    pub(crate) h2b_adapters: BTreeMap<JsName, HostToBytesAdapter>,
}

/// Result of whole-program / partitioned `HostUtf16` string representation planning.
#[derive(Clone, Debug, Default)]
pub(crate) enum HostStrRegion {
    #[default]
    Disabled,
    /// Every reachable item lowers with `StrWireRepr::HostUtf16` (no `$h2b` adapters needed).
    WholeProgram,
    /// `host_items` lower with `StrWireRepr::HostUtf16`; remaining items lower with `Bytes`.
    Partitioned(Box<ActiveHostStrRegion>),
}

/// Whether `HostUtf16` string region planning is enabled (`MIRES_HOST_STR` not explicitly off).
pub(crate) fn env_enabled() -> bool {
    crate::env::read_bool_knob(crate::env::EnvKnob::HostStr) != Some(false)
}

fn host_str_debug_enabled() -> bool {
    crate::env::knob_enabled(crate::env::EnvKnob::HostStrDebug)
}

fn host_str_debug_verbose() -> bool {
    crate::env::read_knob(crate::env::EnvKnob::HostStrDebug)
        .as_deref()
        .map(str::trim)
        == Some("2")
}

/// Whether `ty` is owned `alloc::string::String` (including transparent wrappers around it).
fn is_owned_string(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    table
        .get(peeled)
        .is_some_and(|d| d.candidate() == RepresentationCandidate::String)
}

/// Whether `ty` is `alloc::string::String` itself (NOT a transparent wrapper around `String`).
fn is_unpeeled_owned_string(table: &TypeTable, ty: TypeId) -> bool {
    table
        .get(ty)
        .is_some_and(|d| d.candidate() == RepresentationCandidate::String)
}

/// Whether `ty` is a non-union `#[repr(transparent)]` wrapper around `String` (such as
/// `HostOpaque<String>` or `ManuallyDrop<String>`), whose outer field projection/aggregate is a
/// pure JS identity and never exposes `String.vec: Vec<u8>`.
fn is_transparent_string_wrapper(table: &TypeTable, ty: TypeId) -> bool {
    !is_unpeeled_owned_string(table, ty)
        && is_owned_string(table, ty)
        && !table.crosses_transparent_union(ty)
        && table
            .transparent_field(ty)
            .is_some_and(|tf| is_owned_string(table, tf.ty))
}

/// Whether `Aggregate { ty, variant, active_field, fields }` constructs `String` internals (rather
/// than wrapping an already-valid `String` inside a transparent wrapper struct).
fn aggregate_touches_owned_string_internals(
    func: &Func,
    types: &TypeTable,
    ty: TypeId,
    variant: u32,
    active_field: Option<u32>,
    fields: &[ValueId],
) -> bool {
    if !is_owned_string(types, ty) {
        return false;
    }
    if !is_transparent_string_wrapper(types, ty) || variant != 0 || active_field.is_some() {
        return true;
    }
    let Some(tf) = types.transparent_field(ty) else {
        return true;
    };
    let inner_idx = tf.field.as_usize();
    let Some(&inner_v) = fields.get(inner_idx) else {
        return true;
    };
    if !is_owned_string(types, func.values[inner_v].ty) {
        return true;
    }
    !fields
        .iter()
        .enumerate()
        .all(|(i, &fv)| i == inner_idx || types.is_zst(func.values[fv].ty))
}

/// Whether `Field` / `SetField` on `base_ty` accesses `String` internals (rather than peeling a
/// transparent wrapper around `String` or a ZST sibling field).
fn field_access_touches_owned_string_internals(
    types: &TypeTable,
    base_ty: TypeId,
    variant: Option<u32>,
    field: u32,
    field_val_ty: Option<TypeId>,
) -> bool {
    if !is_owned_string(types, base_ty) {
        return false;
    }
    if !is_transparent_string_wrapper(types, base_ty) || variant.is_some() {
        return true;
    }
    if types
        .transparent_field(base_ty)
        .is_some_and(|tf| tf.field.as_u32() == field)
    {
        return field_val_ty.is_some_and(|ft| !is_owned_string(types, ft));
    }
    !field_val_ty.is_some_and(|ft| types.is_zst(ft))
}

/// Whether a projection `path` starting at `root_ty` steps into `alloc::string::String`'s internal
/// `vec: Vec<u8>` field (allowing transparent wrapper peels such as `ManuallyDrop<String>.0`).
fn proj_path_enters_owned_string_internals(
    types: &TypeTable,
    root_ty: TypeId,
    path: &[Proj],
) -> bool {
    let mut cur = root_ty;
    for proj in path {
        match proj {
            Proj::Deref => {
                if let Some(pt) = value::pointee_of(types, cur) {
                    cur = pt;
                } else {
                    return is_owned_string(types, cur);
                }
            }
            Proj::Field { field, ty } => {
                if is_owned_string(types, cur) {
                    if is_unpeeled_owned_string(types, cur)
                        || !is_transparent_string_wrapper(types, cur)
                    {
                        return true;
                    }
                    let is_inner = types
                        .transparent_field(cur)
                        .is_some_and(|tf| tf.field.as_u32() == *field);
                    if !is_inner && !types.is_zst(*ty) {
                        return true;
                    }
                }
                cur = *ty;
            }
            Proj::Downcast { .. } => {
                if is_owned_string(types, cur) {
                    return true;
                }
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } | Proj::Subslice { .. } => {
                if is_owned_string(types, cur) {
                    return true;
                }
                cur = match types.get(types.peeled(cur)).map(|d| &d.kind) {
                    Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) => *e,
                    _ => return false,
                };
            }
        }
    }
    false
}

/// Whether `ty` is `&String` (shared reference to owned `String`).
fn is_shared_string_ref(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    matches!(
        table.get(peeled).map(|d| &d.kind),
        Some(TypeKind::Reference {
            pointee,
            mutable,
        }) if !Mutability::from_bool(*mutable).is_mut() && is_owned_string(table, *pointee)
    )
}

/// If `ty` (after peeling transparent wrappers) is `core::str::iter::EncodeUtf16<'_>`, returns
/// its `(chars_ty, extra_ty)` field `TypeId`s.
fn encode_utf16_field_tys(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
) -> Option<(TypeId, TypeId)> {
    let cur = table.peeled(ty);
    match table.get(cur).map(|d| &d.kind) {
        Some(TypeKind::Adt {
            kind: AdtKind::Struct { name, fields, .. },
            ..
        }) if interns.str(*name) == Some("EncodeUtf16") => {
            let chars_ty = fields
                .iter()
                .find(|f| value::key_name(interns, f.key).as_deref() == Some("chars"))?
                .ty;
            let extra_ty = fields
                .iter()
                .find(|f| value::key_name(interns, f.key).as_deref() == Some("extra"))?
                .ty;
            Some((chars_ty, extra_ty))
        }
        _ => None,
    }
}

/// Whether `EncodeUtf16<'a>` uses the patched 3-field `Chars { s: &'a str, start: usize, end: usize }`
/// layout whose field names and JS scalar/string representations match `native_string.rs`'s
/// intercepted `EncodeUtf16` lowering one-for-one (`{ chars: { s, start, end }, extra }`), making
/// `abi_flat` recursive product / niche unpacking and repacking an exact identity.
fn encode_utf16_matches_patched_chars_layout(
    table: &TypeTable,
    interns: &Interns,
    chars_ty: TypeId,
    extra_ty: TypeId,
) -> bool {
    let extra_peeled = table.peeled(extra_ty);
    if !matches!(
        table.get(extra_peeled).map(|d| &d.kind),
        Some(TypeKind::Integer { .. })
    ) {
        return false;
    }
    let chars_peeled = table.peeled(chars_ty);
    let Some(chars_desc) = table.get(chars_peeled) else {
        return false;
    };
    if !chars_desc.js.is_indirect || chars_desc.js.transparent.is_some() {
        return false;
    }
    let TypeKind::Adt {
        kind: AdtKind::Struct { name, fields, .. },
        ..
    } = &chars_desc.kind
    else {
        return false;
    };
    if interns.str(*name) != Some("Chars") || fields.len() != 3 {
        return false;
    }
    let mut s_ty = None;
    let mut start_ty = None;
    let mut end_ty = None;
    for f in fields {
        match value::key_name(interns, f.key).as_deref() {
            Some("s") => s_ty = Some(f.ty),
            Some("start") => start_ty = Some(f.ty),
            Some("end") => end_ty = Some(f.ty),
            _ => return false,
        }
    }
    let (Some(s_ty), Some(start_ty), Some(end_ty)) = (s_ty, start_ty, end_ty) else {
        return false;
    };
    let s_ok = value::is_const_str_ptr(table, s_ty)
        && table.get(table.peeled(s_ty)).is_some_and(|d| {
            !d.layout.is_zst()
                && matches!(
                    d.js.pointer_form(),
                    None | Some(mires_object::jir::types::PointerForm::Str)
                )
        });
    let is_uint = |tid: TypeId| {
        matches!(
            table.get(table.peeled(tid)).map(|d| &d.kind),
            Some(TypeKind::Integer { signed: false, .. })
        )
    };
    s_ok && is_uint(start_ty) && is_uint(end_ty)
}

/// Element type of an intercepted `alloc::slice::Join::join` / `alloc::str::join_generic_copy`
/// string-slice join call.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum StrJoinElemKind {
    /// `&[alloc::string::String]` (unpeeled `String`).
    OwnedString,
    /// `&[&str]` (unpeeled shared `&str`).
    StrRef,
}

/// Classification of an authenticated stdlib string-slice join/concat call.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum StrJoinKind {
    /// `<[S] as alloc::slice::Join<&str>>::join(slice: &[S], sep: &str) -> String`
    /// or `alloc::slice::<impl [S]>::join(slice: &[S], sep: &str) -> String`.
    SliceJoinStr { elem: StrJoinElemKind },
    /// `<[S] as alloc::slice::Concat<str>>::concat(slice: &[S]) -> String`
    /// or `alloc::slice::<impl [S]>::concat(slice: &[S]) -> String`.
    SliceConcatStr { elem: StrJoinElemKind },
    /// Private stdlib helper `alloc::str::join_generic_copy(slice: &[S], sep: &[u8]) -> Vec<u8, Global>`
    /// produced when rustc inlines `<[S] as Join<&str>>::join` / `Concat::concat`. Only safe to
    /// intercept when fused with its consuming `StandardOperation::NativeStrFromVec`
    /// (`String::from_utf8_unchecked`).
    JoinGenericCopyBytes { elem: StrJoinElemKind },
}

/// Function-wide map of fused `NativeStrFromVec(alloc::str::join_generic_copy(slice, sep))`
/// pairs in one SSA function.
#[derive(Clone, Debug, Default)]
pub(crate) struct FusedStrJoins {
    /// Maps a fused `join_generic_copy` call result `ValueId` (`Vec<u8>`) to
    /// `(elem_kind, optional_sep_str_val)`. When `optional_sep_str_val` is `Some(sep_str)`,
    /// `sep` originated from a single-use same-block `&str -> &[u8]` cast recorded in
    /// `elided_sep_casts`.
    pub(crate) join_calls: BTreeMap<ValueId, (StrJoinElemKind, Option<ValueId>)>,
    /// `StandardOperation::NativeStrFromVec` call result `ValueId`s whose `Vec<u8>` operand comes
    /// from a fused `join_generic_copy` call -> the `join_generic_copy` callee `ItemId` (so
    /// lowering checks the exact same ABI gate on both halves of the fused pair).
    pub(crate) from_vec_calls: BTreeMap<ValueId, ItemId>,
    /// Single-use same-block `&str -> &[u8]` `OpKind::Cast` results feeding a fused
    /// `join_generic_copy` call -> the `join_generic_copy` callee `ItemId`.
    pub(crate) elided_sep_casts: BTreeMap<ValueId, ItemId>,
}

fn strip_mires_hash_suffix(name: &str) -> &str {
    if let Some((stem, suffix)) = name.rsplit_once("$h") {
        if suffix.len() == 16
            && suffix
                .bytes()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        {
            return stem;
        }
    }
    name
}

fn is_alloc_impl_join_stem(stem: &str) -> bool {
    let rest = stem
        .strip_prefix("alloc$str$impl_")
        .or_else(|| stem.strip_prefix("alloc$slice$impl_"));
    let Some(mid) = rest.and_then(|s| s.strip_suffix("_join")) else {
        return false;
    };
    !mid.is_empty() && mid.bytes().all(|b| b.is_ascii_digit())
}

fn is_alloc_impl_concat_stem(stem: &str) -> bool {
    let rest = stem
        .strip_prefix("alloc$str$impl_")
        .or_else(|| stem.strip_prefix("alloc$slice$impl_"));
    let Some(mid) = rest.and_then(|s| s.strip_suffix("_concat")) else {
        return false;
    };
    !mid.is_empty() && mid.bytes().all(|b| b.is_ascii_digit())
}

fn unpeeled_string_alloc_crate_id(types: &TypeTable, ty: TypeId) -> Option<u64> {
    let desc = types.get(ty)?;
    if desc.js.transparent.is_some() || desc.candidate() != RepresentationCandidate::String {
        return None;
    }
    match desc.kind {
        TypeKind::Adt { def, .. } => Some(def.crate_id),
        _ => None,
    }
}

fn unpeeled_u8_vec_alloc_crate_id(types: &TypeTable, ty: TypeId) -> Option<u64> {
    let desc = types.get(ty)?;
    if desc.js.transparent.is_some() {
        return None;
    }
    let elem_ty = crate::analysis::heap::global_vec_elem_ty(types, ty)?;
    let elem_desc = types.get(elem_ty)?;
    if elem_desc.js.transparent.is_some()
        || !matches!(
            elem_desc.kind,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W8,
            }
        )
    {
        return None;
    }
    match desc.kind {
        TypeKind::Adt { def, .. } => Some(def.crate_id),
        _ => None,
    }
}

fn is_unpeeled_const_str_ref(types: &TypeTable, ty: TypeId) -> bool {
    let Some(desc) = types.get(ty) else {
        return false;
    };
    if desc.js.transparent.is_some() {
        return false;
    }
    let TypeKind::Reference {
        pointee,
        mutable: false,
    } = desc.kind
    else {
        return false;
    };
    types
        .get(pointee)
        .is_some_and(|p| p.js.transparent.is_none() && matches!(p.kind, TypeKind::Str))
}

fn is_unpeeled_const_u8_slice_ref(types: &TypeTable, ty: TypeId) -> bool {
    let Some(desc) = types.get(ty) else {
        return false;
    };
    if desc.js.transparent.is_some() {
        return false;
    }
    let TypeKind::Reference {
        pointee,
        mutable: false,
    } = desc.kind
    else {
        return false;
    };
    let Some(TypeKind::Slice(elem)) = types
        .get(pointee)
        .and_then(|p| p.js.transparent.is_none().then_some(&p.kind))
    else {
        return false;
    };
    types.get(*elem).is_some_and(|e| {
        e.js.transparent.is_none()
            && matches!(
                e.kind,
                TypeKind::Integer {
                    signed: false,
                    width: mires_object::jir::types::IntWidth::W8,
                }
            )
    })
}

fn classify_str_join_slice_elem(types: &TypeTable, ty: TypeId) -> Option<StrJoinElemKind> {
    let desc = types.get(ty)?;
    if desc.js.transparent.is_some() {
        return None;
    }
    let TypeKind::Reference {
        pointee,
        mutable: false,
    } = desc.kind
    else {
        return None;
    };
    let Some(TypeKind::Slice(elem)) = types
        .get(pointee)
        .and_then(|p| p.js.transparent.is_none().then_some(&p.kind))
    else {
        return None;
    };
    if unpeeled_string_alloc_crate_id(types, *elem).is_some() {
        Some(StrJoinElemKind::OwnedString)
    } else if is_unpeeled_const_str_ref(types, *elem) {
        Some(StrJoinElemKind::StrRef)
    } else {
        None
    }
}

fn classify_str_join_parts(
    name: &str,
    callee_item: ItemId,
    slice_ty: TypeId,
    sep_ty: TypeId,
    res_ty: TypeId,
    types: &TypeTable,
) -> Option<StrJoinKind> {
    let elem = classify_str_join_slice_elem(types, slice_ty)?;
    let stem = strip_mires_hash_suffix(name);
    if stem == "alloc$str$join_generic_copy" {
        let alloc_crate = unpeeled_u8_vec_alloc_crate_id(types, res_ty)?;
        if callee_item.definition.crate_id != alloc_crate
            || !is_unpeeled_const_u8_slice_ref(types, sep_ty)
        {
            return None;
        }
        return Some(StrJoinKind::JoinGenericCopyBytes { elem });
    }
    if stem == "alloc$slice$Join$join" || is_alloc_impl_join_stem(stem) {
        let alloc_crate = unpeeled_string_alloc_crate_id(types, res_ty)?;
        if callee_item.definition.crate_id != alloc_crate
            || !is_unpeeled_const_str_ref(types, sep_ty)
        {
            return None;
        }
        return Some(StrJoinKind::SliceJoinStr { elem });
    }
    None
}

fn classify_str_concat_parts(
    name: &str,
    callee_item: ItemId,
    slice_ty: TypeId,
    res_ty: TypeId,
    types: &TypeTable,
) -> Option<StrJoinKind> {
    let elem = classify_str_join_slice_elem(types, slice_ty)?;
    let stem = strip_mires_hash_suffix(name);
    if stem == "alloc$slice$Concat$concat" || is_alloc_impl_concat_stem(stem) {
        let alloc_crate = unpeeled_string_alloc_crate_id(types, res_ty)?;
        if callee_item.definition.crate_id != alloc_crate {
            return None;
        }
        return Some(StrJoinKind::SliceConcatStr { elem });
    }
    None
}

/// Classifies an authenticated stdlib `alloc::slice::Join::join`, `alloc::slice::Concat::concat`,
/// or `alloc::str::join_generic_copy` call on `&[String]` or `&[&str]`.
///
/// Fails closed unless the callee's `crate_id` matches the unforgeable `alloc` `crate_id` of the
/// unpeeled `String`/`Vec<u8, Global>` return type and all argument/return types are unpeeled
/// stdlib types (rejecting user transparent newtypes with custom `Borrow<str>`).
pub(crate) fn classify_str_slice_join_call(
    callee: &RCallee,
    args: &[ValueId],
    result: Option<ValueId>,
    func: &Func,
    interns: &Interns,
) -> Option<StrJoinKind> {
    let RCallee::Direct { item, link_name } = callee else {
        return None;
    };
    let res_v = result?;
    let name = interns.str(*link_name)?;
    match args {
        [slice_v, sep_v] => classify_str_join_parts(
            name,
            *item,
            func.values[*slice_v].ty,
            func.values[*sep_v].ty,
            func.values[res_v].ty,
            &interns.types,
        ),
        [slice_v] => classify_str_concat_parts(
            name,
            *item,
            func.values[*slice_v].ty,
            func.values[res_v].ty,
            &interns.types,
        ),
        _ => None,
    }
}

/// Collects `ItemId`s of authenticated `alloc::slice::Join::join`, `alloc::slice::Concat::concat`,
/// and `alloc::str::join_generic_copy` string-slice join items so `abi_flat` never rewrites their
/// signatures away from the unflattened form expected by call-site lowering.
pub(crate) fn collect_str_join_abi_excluded_ids<'a>(
    items: impl IntoIterator<Item = &'a LinkItem>,
    out: &mut BTreeSet<ItemId>,
) {
    for item in items {
        let Some(sig) = item.jir.fn_signature() else {
            continue;
        };
        if sig.abi.spread.is_some()
            || sig.abi.caller_location
            || !matches!(sig.arguments.len(), 1 | 2)
        {
            continue;
        }
        let Some(interns) = item.jir.interns() else {
            continue;
        };
        let Some(item_id) = item
            .jir
            .body()
            .map(|b| b.item())
            .or_else(|| item.jir.summary().and_then(|s| s.key.item))
        else {
            continue;
        };
        let matched = match sig.arguments.as_slice() {
            [slice_ty, sep_ty] => classify_str_join_parts(
                item.name.as_str(),
                item_id,
                *slice_ty,
                *sep_ty,
                sig.result,
                &interns.types,
            )
            .is_some(),
            [slice_ty] => classify_str_concat_parts(
                item.name.as_str(),
                item_id,
                *slice_ty,
                sig.result,
                &interns.types,
            )
            .is_some(),
            _ => false,
        };
        if matched {
            out.insert(item_id);
        }
    }
}

/// Finds all fused `NativeStrFromVec(alloc::str::join_generic_copy(slice, sep))` pairs in `func`,
/// along with any single-use same-block `&str -> &[u8]` separator casts feeding them.
fn op_uses_val(op: &Op, target: ValueId) -> bool {
    let mut used = false;
    op.kind.for_each_use(|u| {
        if u == target {
            used = true;
        }
    });
    used
}

fn is_pure_read_only_std_op(op: StandardOperation) -> bool {
    matches!(
        op,
        StandardOperation::NativeStrAsStr
            | StandardOperation::StringAsStr
            | StandardOperation::VecAsSlice
            | StandardOperation::NativeVecAsSlice
            | StandardOperation::VecLen
            | StandardOperation::StrLen
            | StandardOperation::NativeStrLen
            | StandardOperation::StringLen
    )
}

fn is_immut_ref_ty(types: &TypeTable, ty: TypeId) -> bool {
    matches!(
        types.get(types.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Reference { mutable: false, .. })
    )
}

fn is_const_str_val(func: &Func, def_loc: &[Option<(RBlockId, usize)>], mut v: ValueId) -> bool {
    for _ in 0..8 {
        let Some((bb, oi)) = def_loc[v.0 as usize] else {
            return false;
        };
        let Some(op) = func.blocks[bb].all_ops().nth(oi) else {
            return false;
        };
        match &op.kind {
            OpKind::Copy(src)
            | OpKind::Move(src)
            | OpKind::Cast {
                kind: CastKind::Subtype,
                v: src,
                ..
            } => v = *src,
            OpKind::BorrowView {
                root: Root::Value(src),
                path,
                mutable: false,
            } if path.is_empty() => v = *src,
            OpKind::Const(tree) => {
                let mut cur = tree;
                while let ConstTree::Reference(inner) = cur {
                    cur = inner;
                }
                return matches!(cur, ConstTree::Str(_));
            }
            _ => return false,
        }
    }
    false
}

fn is_benign_between_sep(op: &Op, allow_cell_store: bool, func: &Func, types: &TypeTable) -> bool {
    match &op.kind {
        OpKind::Copy(_)
        | OpKind::Move(_)
        | OpKind::Const(_)
        | OpKind::CellAlloc(_)
        | OpKind::CellLoad(_)
        | OpKind::Aggregate { .. }
        | OpKind::Field { .. }
        | OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            ..
        }
        | OpKind::Cast {
            kind: CastKind::Subtype | CastKind::PointerCoercion,
            ..
        }
        | OpKind::Drop {
            glue: DropGlue::None,
            ..
        } => true,
        OpKind::Deref(ptr) => is_immut_ref_ty(types, func.values[*ptr].ty),
        OpKind::BorrowView {
            path,
            mutable: false,
            ..
        } => path.iter().all(|step| {
            matches!(
                step,
                Proj::Deref | Proj::Field { .. } | Proj::Downcast { .. }
            )
        }),
        OpKind::Call {
            track_caller,
            semantic: CallSemantic::Standard(std_op),
            ..
        } => !track_caller.is_tracked() && is_pure_read_only_std_op(*std_op),
        OpKind::CellStore { .. } => allow_cell_store,
        _ => false,
    }
}

fn is_benign_between_join(op: &Op, tracked: ValueId, func: &Func, types: &TypeTable) -> bool {
    match &op.kind {
        OpKind::Drop {
            glue: DropGlue::None,
            ..
        }
        | OpKind::CellAlloc(_)
        | OpKind::CellLoad(_) => true,
        OpKind::Copy(_)
        | OpKind::Move(_)
        | OpKind::Const(_)
        | OpKind::Aggregate { .. }
        | OpKind::Field { .. }
        | OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            ..
        }
        | OpKind::Cast {
            kind: CastKind::Subtype | CastKind::PointerCoercion,
            ..
        } => !op_uses_val(op, tracked),
        OpKind::Deref(ptr) => *ptr != tracked && is_immut_ref_ty(types, func.values[*ptr].ty),
        // Unrelated local cell writes (e.g. staging `&text` for `format!("{text} {}",
        // aliases.join(" "))`) cannot throw, call user code, or alias `tracked` (an SSA value
        // whose sole real consumer is `NativeStrFromVec` and which is never stored in a cell).
        OpKind::CellStore { v, .. } => *v != tracked,
        OpKind::BorrowView { path, .. } => {
            !op_uses_val(op, tracked)
                && path.iter().all(|step| {
                    matches!(
                        step,
                        Proj::Deref | Proj::Field { .. } | Proj::Downcast { .. }
                    )
                })
        }
        OpKind::Call {
            track_caller,
            semantic: CallSemantic::Standard(std_op),
            ..
        } => {
            !op_uses_val(op, tracked)
                && !track_caller.is_tracked()
                && is_pure_read_only_std_op(*std_op)
        }
        _ => false,
    }
}

#[derive(Clone, Copy)]
struct JoinOpLoc {
    bb: RBlockId,
    oi: usize,
    is_invoke: bool,
}

/// Verifies that every op along a unique single-predecessor `Goto` / `Invoke`-normal path from
/// `from` to `to` satisfies `pred`.
fn benign_path_between(
    func: &Func,
    pred_counts: &[usize],
    from: JoinOpLoc,
    to: JoinOpLoc,
    mut pred: impl FnMut(&Op) -> bool,
) -> bool {
    if from.bb == to.bb {
        return to.oi > from.oi
            && (from.oi + 1..to.oi)
                .all(|k| func.blocks[from.bb].all_ops().nth(k).is_some_and(&mut pred));
    }
    let mut bb = from.bb;
    let mut is_inv_start = from.is_invoke;
    let mut visited = BTreeSet::from([from.bb]);
    for _ in 0..4 {
        let blk = &func.blocks[bb];
        let total = blk.plain_ops.len() + usize::from(blk.invoke_op().is_some());
        if bb == from.bb {
            if !is_inv_start {
                if blk.invoke_op().is_some() {
                    return false;
                }
                if !(from.oi + 1..total).all(|k| blk.all_ops().nth(k).is_some_and(&mut pred)) {
                    return false;
                }
            }
        } else {
            if blk.invoke_op().is_some() {
                return false;
            }
            if !(0..total).all(|k| blk.all_ops().nth(k).is_some_and(&mut pred)) {
                return false;
            }
        }
        let next = match &blk.term {
            RTerm::Invoke { normal, .. }
                if is_inv_start
                    && normal.args.is_empty()
                    && pred_counts[normal.block.0 as usize] == 1 =>
            {
                Some(normal.block)
            }
            RTerm::Goto(t) if t.args.is_empty() && pred_counts[t.block.0 as usize] == 1 => {
                Some(t.block)
            }
            _ => None,
        };
        let Some(next_bb) = next else {
            return false;
        };
        if !visited.insert(next_bb) {
            return false;
        }
        if next_bb == to.bb {
            return (0..to.oi).all(|k| func.blocks[to.bb].all_ops().nth(k).is_some_and(&mut pred));
        }
        bb = next_bb;
        is_inv_start = false;
    }
    false
}

struct JoinGenericCopyCandidate {
    bb: RBlockId,
    oi: usize,
    is_invoke: bool,
    join_item: ItemId,
    join_res: ValueId,
    elem: StrJoinElemKind,
    sep_arg: ValueId,
}

fn collect_join_generic_copy_candidates(
    func: &Func,
    interns: &Interns,
) -> Vec<JoinGenericCopyCandidate> {
    let mut candidates = Vec::new();
    for (bi, block) in func.blocks.iter().enumerate() {
        let bb = RBlockId::new(bi);
        let plain_len = block.plain_ops.len();
        for (oi, op) in block.all_ops().enumerate() {
            if let OpKind::Call {
                callee,
                args,
                track_caller,
                ..
            } = &op.kind
            {
                if track_caller.is_tracked() {
                    continue;
                }
                let RCallee::Direct {
                    item: join_item, ..
                } = callee
                else {
                    continue;
                };
                if let Some(StrJoinKind::JoinGenericCopyBytes { elem }) =
                    classify_str_slice_join_call(callee, args, op.result, func, interns)
                {
                    if let Some(res) = op.result {
                        candidates.push(JoinGenericCopyCandidate {
                            bb,
                            oi,
                            is_invoke: oi >= plain_len,
                            join_item: *join_item,
                            join_res: res,
                            elem,
                            sep_arg: args[1],
                        });
                    }
                }
            }
        }
    }
    candidates
}

pub(crate) fn find_fused_str_joins(func: &Func, interns: &Interns) -> FusedStrJoins {
    let candidates = collect_join_generic_copy_candidates(func, interns);
    if candidates.is_empty() {
        return FusedStrJoins::default();
    }

    let n_vals = func.values.len();
    let mut def_loc: Vec<Option<(RBlockId, usize)>> = vec![None; n_vals];
    let mut op_uses: Vec<Vec<(RBlockId, usize)>> = vec![Vec::new(); n_vals];
    let mut term_uses: Vec<usize> = vec![0; n_vals];
    let mut pred_counts: Vec<usize> = vec![0; func.blocks.len()];

    for (bi, block) in func.blocks.iter().enumerate() {
        let bb = RBlockId::new(bi);
        for (oi, op) in block.all_ops().enumerate() {
            if let Some(res) = op.result {
                def_loc[res.0 as usize] = Some((bb, oi));
            }
            op.kind
                .for_each_use(|v| op_uses[v.0 as usize].push((bb, oi)));
        }
        match &block.term {
            RTerm::Return(Some(v)) | RTerm::Throw(Some(v)) => {
                term_uses[v.0 as usize] += 1;
            }
            RTerm::Switch { scrut, .. } => {
                term_uses[scrut.0 as usize] += 1;
            }
            _ => {}
        }
        block.term.for_each_target(|t| {
            pred_counts[t.block.0 as usize] += 1;
            for &arg in &t.args {
                term_uses[arg.0 as usize] += 1;
            }
        });
    }

    let op_at = |bb: RBlockId, oi: usize| -> Option<&Op> {
        let blk = &func.blocks[bb];
        blk.all_ops().nth(oi)
    };
    let single_real_consumer = |v: ValueId| -> Option<(RBlockId, usize)> {
        if term_uses[v.0 as usize] != 0 {
            return None;
        }
        let mut found = None;
        for &(ubb, uoi) in &op_uses[v.0 as usize] {
            let op = op_at(ubb, uoi)?;
            if matches!(
                op.kind,
                OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                }
            ) {
                continue;
            }
            if found.is_some() {
                return None;
            }
            found = Some((ubb, uoi));
        }
        found
    };

    let types = &interns.types;
    let mut fused = FusedStrJoins::default();

    for JoinGenericCopyCandidate {
        bb: join_bb,
        oi: join_oi,
        is_invoke,
        join_item,
        join_res,
        elem,
        sep_arg,
    } in candidates
    {
        let mut cur_val = join_res;
        let mut cur_bb = join_bb;
        let mut cur_oi = join_oi;
        let mut cur_is_invoke = is_invoke;
        let mut matched_from_vec: Option<ValueId> = None;

        for _ in 0..8 {
            let Some((ubb, uoi)) = single_real_consumer(cur_val) else {
                break;
            };
            let order_ok = benign_path_between(
                func,
                &pred_counts,
                JoinOpLoc {
                    bb: cur_bb,
                    oi: cur_oi,
                    is_invoke: cur_is_invoke,
                },
                JoinOpLoc {
                    bb: ubb,
                    oi: uoi,
                    is_invoke: false,
                },
                |op| is_benign_between_join(op, cur_val, func, types),
            );
            if !order_ok {
                break;
            }
            let Some(uop) = op_at(ubb, uoi) else {
                break;
            };
            match &uop.kind {
                OpKind::Move(src)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: src,
                    ..
                } if *src == cur_val => {
                    let Some(next_res) = uop.result else {
                        break;
                    };
                    cur_val = next_res;
                    cur_bb = ubb;
                    cur_oi = uoi;
                    cur_is_invoke = uoi >= func.blocks[ubb].plain_ops.len();
                }
                OpKind::Call {
                    args,
                    track_caller,
                    semantic: CallSemantic::Standard(StandardOperation::NativeStrFromVec),
                    ..
                } if !track_caller.is_tracked() && args.as_slice() == [cur_val] => {
                    if let Some(res) = uop.result {
                        if unpeeled_string_alloc_crate_id(types, func.values[res].ty).is_some() {
                            matched_from_vec = Some(res);
                        }
                    }
                    break;
                }
                _ => break,
            }
        }

        let Some(from_vec_res) = matched_from_vec else {
            continue;
        };

        // Optionally match a single-use `&str -> &[u8]` cast feeding `sep_arg` (either same-block
        // across benign staging ops, or across a single-predecessor `Goto` chain for constant
        // `&str` literals such as `" "` in `format!("{text} {}", aliases.join(" "))`).
        let mut sep_str_opt: Option<ValueId> = None;
        let mut sep_cast_opt: Option<ValueId> = None;
        let mut walk_v = sep_arg;
        let mut consumer_bb = join_bb;
        let mut consumer_oi = join_oi;
        for _ in 0..8 {
            let Some((dbb, doi)) = def_loc[walk_v.0 as usize] else {
                break;
            };
            if single_real_consumer(walk_v) != Some((consumer_bb, consumer_oi)) {
                break;
            }
            let Some(dop) = op_at(dbb, doi) else {
                break;
            };
            let is_const_sep = match &dop.kind {
                OpKind::Cast {
                    kind: CastKind::Transmute | CastKind::PtrToPtr,
                    v: src_str,
                    from,
                    to,
                } if is_unpeeled_const_str_ref(types, *from)
                    && is_unpeeled_const_u8_slice_ref(types, *to) =>
                {
                    is_const_str_val(func, &def_loc, *src_str)
                }
                _ => false,
            };
            if dbb != consumer_bb && !is_const_sep {
                break;
            }
            if !benign_path_between(
                func,
                &pred_counts,
                JoinOpLoc {
                    bb: dbb,
                    oi: doi,
                    is_invoke: false,
                },
                JoinOpLoc {
                    bb: consumer_bb,
                    oi: consumer_oi,
                    is_invoke: false,
                },
                |op| is_benign_between_sep(op, is_const_sep, func, types),
            ) {
                break;
            }
            match &dop.kind {
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: src,
                    ..
                } => {
                    walk_v = *src;
                    consumer_bb = dbb;
                    consumer_oi = doi;
                }
                OpKind::Cast {
                    kind: CastKind::Transmute | CastKind::PtrToPtr,
                    v: src_str,
                    from,
                    to,
                } if is_unpeeled_const_str_ref(types, *from)
                    && is_unpeeled_const_u8_slice_ref(types, *to) =>
                {
                    sep_str_opt = Some(*src_str);
                    sep_cast_opt = Some(walk_v);
                    break;
                }
                _ => break,
            }
        }

        if let Some(cast_v) = sep_cast_opt {
            fused.elided_sep_casts.insert(cast_v, join_item);
        }
        fused.join_calls.insert(join_res, (elem, sep_str_opt));
        fused.from_vec_calls.insert(from_vec_res, join_item);
    }

    fused
}

/// Collects `Chars` aggregate `ValueId`s whose sole real use is feeding a matched fresh
/// `EncodeUtf16` `OpKind::Aggregate` in `func`.
fn collect_matched_encode_utf16_chars(func: &Func, interns: &Interns) -> BTreeSet<ValueId> {
    let mut matched = BTreeSet::new();
    let types = &interns.types;
    let mut use_counts = vec![0usize; func.values.len()];
    for block in &func.blocks {
        for op in block.all_ops() {
            if matches!(
                op.kind,
                OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                }
            ) {
                continue;
            }
            op.kind.for_each_use(|v| use_counts[v.0 as usize] += 1);
        }
        match &block.term {
            RTerm::Return(Some(v)) | RTerm::Throw(Some(v)) => use_counts[v.0 as usize] += 1,
            RTerm::Switch { scrut, .. } => use_counts[scrut.0 as usize] += 1,
            _ => {}
        }
        block.term.for_each_target(|t| {
            for &arg in &t.args {
                use_counts[arg.0 as usize] += 1;
            }
        });
    }
    for block in &func.blocks {
        for op in block.all_ops() {
            let OpKind::Aggregate {
                ty,
                variant,
                fields,
                ..
            } = &op.kind
            else {
                continue;
            };
            if crate::analysis::utf16_str::match_func_str_encode_utf16_aggregate(
                func, interns, *ty, *variant, fields,
            )
            .is_none()
            {
                continue;
            }
            // Walk the `chars` field back through single-use Copy/Move/Subtype chains.
            let Some(TypeKind::Adt {
                kind: AdtKind::Struct { fields: fdefs, .. },
                ..
            }) = types.get(types.peeled(*ty)).map(|d| &d.kind)
            else {
                continue;
            };
            let Some(chars_idx) = fdefs
                .iter()
                .position(|f| value::key_name(interns, f.key).as_deref() == Some("chars"))
            else {
                continue;
            };
            let Some(&mut_cur) = fields.get(chars_idx) else {
                continue;
            };
            let mut cur = mut_cur;
            for _ in 0..8 {
                if use_counts[cur.0 as usize] != 1 {
                    break;
                }
                let def = func
                    .blocks
                    .iter()
                    .flat_map(|b| b.all_ops())
                    .find(|o| o.result == Some(cur));
                let Some(def) = def else {
                    break;
                };
                match &def.kind {
                    OpKind::Copy(src)
                    | OpKind::Move(src)
                    | OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: src,
                        ..
                    } => cur = *src,
                    OpKind::Aggregate { ty: cty, .. } if is_str_chars_ty(types, interns, *cty) => {
                        matched.insert(cur);
                        break;
                    }
                    _ => break,
                }
            }
        }
    }
    matched
}

/// Whether `ty` is `core::str::iter::EncodeUtf16<'_>` (or a reference/pointer to it).
fn is_encode_utf16_ty(table: &TypeTable, interns: &Interns, ty: TypeId) -> bool {
    let mut cur = table.peeled(ty);
    if let Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) =
        table.get(cur).map(|d| &d.kind)
    {
        cur = table.peeled(*pointee);
    }
    encode_utf16_field_tys(table, interns, cur).is_some()
}

/// Whether `ty` transitively contains `core::str::iter::EncodeUtf16<'_>`.
fn ty_contains_encode_utf16(table: &TypeTable, interns: &Interns, ty: TypeId) -> bool {
    fn walk(table: &TypeTable, interns: &Interns, ty: TypeId, seen: &mut BTreeSet<TypeId>) -> bool {
        let peeled = table.peeled(ty);
        if !seen.insert(peeled) {
            return false;
        }
        if encode_utf16_field_tys(table, interns, peeled).is_some() {
            return true;
        }
        let Some(desc) = table.get(peeled) else {
            return false;
        };
        match &desc.kind {
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                walk(table, interns, *pointee, seen)
            }
            TypeKind::Tuple(elems) => elems.iter().any(|e| walk(table, interns, *e, seen)),
            TypeKind::Array { element, .. } | TypeKind::Slice(element) => {
                walk(table, interns, *element, seen)
            }
            TypeKind::Adt { args, kind, .. } => {
                args.iter().any(|a| walk(table, interns, *a, seen))
                    || match kind {
                        AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                            fields.iter().any(|f| walk(table, interns, f.ty, seen))
                        }
                        AdtKind::Enum { variants, .. } => variants
                            .iter()
                            .any(|v| v.fields.iter().any(|f| walk(table, interns, f.ty, seen))),
                        AdtKind::Opaque => false,
                    }
            }
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                upvars.iter().any(|u| walk(table, interns, *u, seen))
            }
            TypeKind::Coroutine(coro) => coro
                .upvars
                .iter()
                .copied()
                .chain(coro.saved_locals.iter().map(|s| s.ty))
                .any(|u| walk(table, interns, u, seen)),
            _ => false,
        }
    }
    walk(table, interns, ty, &mut BTreeSet::new())
}

/// Whether `ty` carrying `EncodeUtf16` is ABI-safe under `abi_flat`:
/// - Raw pointers to `EncodeUtf16` always fail closed.
/// - When `EncodeUtf16` uses the patched 3-field `Chars { s: &str, start: usize, end: usize }`
///   layout, `native_string.rs` constructs the exact Rust field keys (`s`, `start`, `end`, `extra`)
///   with matching JS string/integer values, so `abi_flat` unpacking/repacking is exact identity.
/// - When `encode_utf16_opaque` is true (`Utf16StrPlan` active, so Phase B2 adds `EncodeUtf16` to
///   `abi_opaque_types`), `abi_flat` never expands `EncodeUtf16`.
/// - Otherwise: `&EncodeUtf16` / `&mut EncodeUtf16` only require `chars` to be indirect, by-value
///   outside enums requires `chars` to be indirect and transparent, and by-value inside enums fails
///   closed because `niche_product_node` can expand `EncodeUtf16` at `depth == 0`.
fn encode_utf16_sig_ty_is_abi_safe(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    encode_utf16_opaque: bool,
) -> bool {
    fn walk(
        table: &TypeTable,
        interns: &Interns,
        ty: TypeId,
        under_ref: bool,
        under_enum: bool,
        encode_utf16_opaque: bool,
        seen: &mut BTreeSet<(TypeId, bool, bool)>,
    ) -> bool {
        let peeled = table.peeled(ty);
        if !seen.insert((peeled, under_ref, under_enum)) {
            return true;
        }
        if let Some((chars_ty, extra_ty)) = encode_utf16_field_tys(table, interns, peeled) {
            if encode_utf16_opaque
                || encode_utf16_matches_patched_chars_layout(table, interns, chars_ty, extra_ty)
            {
                return true;
            }
            let Some(chars_desc) = table.get(chars_ty) else {
                return false;
            };
            return chars_desc.js.is_indirect
                && (under_ref || (!under_enum && chars_desc.js.transparent.is_some()));
        }
        let Some(desc) = table.get(peeled) else {
            return true;
        };
        match &desc.kind {
            TypeKind::Reference { pointee, .. } => walk(
                table,
                interns,
                *pointee,
                true,
                under_enum,
                encode_utf16_opaque,
                seen,
            ),
            TypeKind::RawPointer { pointee, .. } => {
                !ty_contains_encode_utf16(table, interns, *pointee)
            }
            TypeKind::Tuple(elems) => elems.iter().all(|e| {
                walk(
                    table,
                    interns,
                    *e,
                    under_ref,
                    under_enum,
                    encode_utf16_opaque,
                    seen,
                )
            }),
            TypeKind::Array { element, .. } | TypeKind::Slice(element) => walk(
                table,
                interns,
                *element,
                under_ref,
                under_enum,
                encode_utf16_opaque,
                seen,
            ),
            TypeKind::Adt { kind, .. } => match kind {
                AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                    fields.iter().all(|f| {
                        walk(
                            table,
                            interns,
                            f.ty,
                            under_ref,
                            under_enum,
                            encode_utf16_opaque,
                            seen,
                        )
                    })
                }
                AdtKind::Enum { variants, .. } => variants.iter().all(|v| {
                    v.fields.iter().all(|f| {
                        walk(
                            table,
                            interns,
                            f.ty,
                            under_ref,
                            true,
                            encode_utf16_opaque,
                            seen,
                        )
                    })
                }),
                AdtKind::Opaque => true,
            },
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                upvars.iter().all(|u| {
                    walk(
                        table,
                        interns,
                        *u,
                        under_ref,
                        under_enum,
                        encode_utf16_opaque,
                        seen,
                    )
                })
            }
            TypeKind::Coroutine(coro) => coro
                .upvars
                .iter()
                .copied()
                .chain(coro.saved_locals.iter().map(|s| s.ty))
                .all(|u| {
                    walk(
                        table,
                        interns,
                        u,
                        under_ref,
                        under_enum,
                        encode_utf16_opaque,
                        seen,
                    )
                }),
            _ => true,
        }
    }
    walk(
        table,
        interns,
        ty,
        false,
        false,
        encode_utf16_opaque,
        &mut BTreeSet::new(),
    )
}

/// Whether `ty` is `core::str::iter::Chars<'_>` (or a reference/raw pointer to it), recognizing
/// both upstream 1-field `Chars { iter }` and patched 3-field `Chars { s, start, end }`.
fn is_str_chars_ty(table: &TypeTable, interns: &Interns, ty: TypeId) -> bool {
    let mut cur = ty;
    if let Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) =
        table.get(table.peeled(cur)).map(|d| &d.kind)
    {
        cur = *pointee;
    }
    let check = |tid: TypeId| {
        matches!(
            table.get(tid).map(|d| &d.kind),
            Some(TypeKind::Adt {
                kind: AdtKind::Struct { name, fields, .. },
                ..
            }) if interns.str(*name) == Some("Chars")
                && ((fields.len() == 1
                    && value::key_name(interns, fields[mires_object::jir::types::FieldIdx(0)].key)
                        .as_deref()
                        == Some("iter"))
                    || (fields.len() == 3
                        && fields
                            .iter()
                            .any(|f| value::key_name(interns, f.key).as_deref() == Some("s"))
                        && fields
                            .iter()
                            .any(|f| value::key_name(interns, f.key).as_deref() == Some("start"))
                        && fields
                            .iter()
                            .any(|f| value::key_name(interns, f.key).as_deref() == Some("end"))))
        )
    };
    check(cur) || check(table.peeled(cur))
}

/// Whether `ty` (or its peeled pointee when behind a reference/raw pointer) is an indirect
/// `core::str::iter::Chars<'_>` struct, matching `native_string.rs`'s `is_indirect` interception
/// gate.
fn str_chars_pointee_is_indirect(table: &TypeTable, interns: &Interns, ty: TypeId) -> bool {
    let mut cur = ty;
    if let Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) =
        table.get(table.peeled(cur)).map(|d| &d.kind)
    {
        cur = *pointee;
    }
    is_str_chars_ty(table, interns, cur) && table.is_indirect(table.peeled(cur))
}

/// Whether `ty` is `core::str::iter::CharIndices<'_>` (or a reference/raw pointer to it).
/// `CharIndices` yields UTF-8 byte offsets via `iter.end - iter.start` and unconditionally
/// requires `StrWireRepr::Bytes`.
fn is_str_char_indices_ty(table: &TypeTable, interns: &Interns, ty: TypeId) -> bool {
    let mut cur = ty;
    if let Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) =
        table.get(table.peeled(cur)).map(|d| &d.kind)
    {
        cur = *pointee;
    }
    let check = |tid: TypeId| {
        matches!(
            table.get(tid).map(|d| &d.kind),
            Some(TypeKind::Adt {
                kind: AdtKind::Struct { name, fields, .. },
                ..
            }) if interns.str(*name) == Some("CharIndices")
                && fields.len() == 2
                && fields
                    .iter()
                    .any(|f| value::key_name(interns, f.key).as_deref() == Some("front_offset"))
                && fields.iter().any(|f| {
                    value::key_name(interns, f.key).as_deref() == Some("iter")
                        && is_str_chars_ty(table, interns, f.ty)
                })
        )
    };
    check(cur) || check(table.peeled(cur))
}

/// Whether `ty` transitively contains `core::str::iter::CharIndices<'_>` (e.g.
/// `CharPredicateSearcher`, `CharSliceSearcher`, `CharArraySearcher`, `MultiCharEqSearcher`).
fn ty_contains_str_char_indices(table: &TypeTable, interns: &Interns, ty: TypeId) -> bool {
    fn walk(table: &TypeTable, interns: &Interns, ty: TypeId, seen: &mut BTreeSet<TypeId>) -> bool {
        let peeled = table.peeled(ty);
        if !seen.insert(peeled) {
            return false;
        }
        if is_str_char_indices_ty(table, interns, ty) {
            return true;
        }
        let Some(desc) = table.get(peeled) else {
            return false;
        };
        match &desc.kind {
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                walk(table, interns, *pointee, seen)
            }
            TypeKind::Tuple(elems) => elems.iter().any(|e| walk(table, interns, *e, seen)),
            TypeKind::Array { element, .. } | TypeKind::Slice(element) => {
                walk(table, interns, *element, seen)
            }
            TypeKind::Adt { args, kind, .. } => {
                args.iter().any(|a| walk(table, interns, *a, seen))
                    || match kind {
                        AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                            fields.iter().any(|f| walk(table, interns, f.ty, seen))
                        }
                        AdtKind::Enum { variants, .. } => variants
                            .iter()
                            .any(|v| v.fields.iter().any(|f| walk(table, interns, f.ty, seen))),
                        AdtKind::Opaque => false,
                    }
            }
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                upvars.iter().any(|u| walk(table, interns, *u, seen))
            }
            TypeKind::Coroutine(coro) => coro
                .upvars
                .iter()
                .copied()
                .chain(coro.saved_locals.iter().map(|s| s.ty))
                .any(|u| walk(table, interns, u, seen)),
            _ => false,
        }
    }
    walk(table, interns, ty, &mut BTreeSet::new())
}

/// Matches a fresh MIR-inlined `core::str::iter::Chars<'_>` aggregate
/// `Chars { s, start: 0, end: len(s) }` (patched 3-field layout), returning the source `&str`
/// `ValueId` when strictly verified and `Chars` is indirect (matching `native_string.rs`'s
/// `{ s, i, e }` `HostUtf16` lowering).
///
/// Fails closed (`None`) on any non-zero `start`, partially-stepped or mismatched `end`,
/// direct (non-indirect) `Chars`, transparent wrapper, or non-`&str` `s`.
pub(crate) fn match_fresh_str_chars_aggregate(
    func: &Func,
    interns: &Interns,
    ty: TypeId,
    variant: u32,
    active_field: Option<u32>,
    fields: &[ValueId],
) -> Option<ValueId> {
    let types = &interns.types;
    if variant != 0
        || active_field.is_some()
        || fields.len() != 3
        || types.peeled(ty) != ty
        || !types.is_indirect(ty)
    {
        return None;
    }
    let TypeKind::Adt {
        kind:
            AdtKind::Struct {
                name,
                fields: desc_fields,
                ..
            },
        ..
    } = &types.get(ty)?.kind
    else {
        return None;
    };
    if interns.str(*name) != Some("Chars") || desc_fields.len() != 3 {
        return None;
    }
    let mut s_v = None;
    let mut start_v = None;
    let mut end_v = None;
    for (fd, &fv) in desc_fields.iter().zip(fields.iter()) {
        match value::key_name(interns, fd.key).as_deref() {
            Some("s") => s_v = Some(fv),
            Some("start") => start_v = Some(fv),
            Some("end") => end_v = Some(fv),
            Some(_) | None => return None,
        }
    }
    let (s_v, start_v, end_v) = (s_v?, start_v?, end_v?);
    let s_ty = func.values[s_v].ty;
    if !value::is_const_str_ptr(types, s_ty)
        || types.crosses_transparent_union(s_ty)
        || !is_const_zero(func, start_v)
    {
        return None;
    }
    let end_ok = is_str_len_of_val(func, types, end_v, s_v)
        || matches!(
            const_u32_in_func(func, end_v),
            Some(bits)
                if const_utf8_str_in_func(func, interns, s_v)
                    .is_some_and(|text| text.len() == bits as usize)
        );
    end_ok.then_some(s_v)
}

/// Returns `true` iff `meta_res` (produced by `UnaryOp::PtrMetadata` on a `&str` or
/// `&str -> &[u8]` slice cast) has at least one real consumer and EVERY transitive consumer is
/// the `end` field of a matched fresh `Aggregate(Chars { s, start: 0, end })` on the same
/// canonical `&str` (never escaping into any other op or terminator).
pub(crate) fn is_elided_fresh_chars_len_meta(
    func: &Func,
    interns: &Interns,
    meta_res: ValueId,
    meta_src: ValueId,
) -> bool {
    let types = &interns.types;
    // Recover the canonical source `&str` of `meta_src`.
    let mut src_cur = meta_src;
    let mut src_str = None;
    for _ in 0..8 {
        let cur_ty = func.values[src_cur].ty;
        if value::is_const_str_ptr(types, cur_ty) && !types.crosses_transparent_union(cur_ty) {
            src_str = Some(canonical_str_val(func, src_cur));
            break;
        }
        let Some(def) = find_def_op(func, src_cur) else {
            break;
        };
        match &def.kind {
            OpKind::Copy(s)
            | OpKind::Move(s)
            | OpKind::Cast {
                kind: CastKind::Subtype,
                v: s,
                ..
            } if *s != src_cur => src_cur = *s,
            OpKind::Cast {
                kind: CastKind::Transmute | CastKind::PtrToPtr,
                v: s,
                from,
                to,
            } if is_unpeeled_const_str_ref(types, *from)
                && is_unpeeled_const_u8_slice_ref(types, *to) =>
            {
                src_str = Some(canonical_str_val(func, *s));
                break;
            }
            _ => break,
        }
    }
    let Some(canon_src) = src_str else {
        return false;
    };

    let mut worklist = vec![meta_res];
    let mut seen = BTreeSet::from([meta_res]);
    let mut saw_matched_chars = false;
    while let Some(v) = worklist.pop() {
        for block in &func.blocks {
            let mut term_used = false;
            block.term.for_each_use(|u| {
                if u == v {
                    term_used = true;
                }
            });
            if term_used {
                return false;
            }
            for op in block.all_ops() {
                let mut uses_v = false;
                op.kind.for_each_use(|u| {
                    if u == v {
                        uses_v = true;
                    }
                });
                if !uses_v {
                    continue;
                }
                match &op.kind {
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    OpKind::Copy(src)
                    | OpKind::Move(src)
                    | OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: src,
                        ..
                    } if *src == v => {
                        let Some(res) = op.result else {
                            return false;
                        };
                        if seen.insert(res) {
                            worklist.push(res);
                        }
                    }
                    OpKind::Aggregate {
                        ty,
                        variant,
                        active_field,
                        fields,
                    } if match_fresh_str_chars_aggregate(
                        func,
                        interns,
                        *ty,
                        *variant,
                        *active_field,
                        fields,
                    )
                    .is_some_and(|s_v| canonical_str_val(func, s_v) == canon_src) =>
                    {
                        saw_matched_chars = true;
                    }
                    _ => return false,
                }
            }
        }
    }
    saw_matched_chars
}

/// Returns `true` iff `cast_res` (a `&str -> &[u8]` `Transmute`/`PtrToPtr` cast) has a single
/// real same-block consumer chain terminating in `UnaryOp::PtrMetadata` that satisfies
/// [`is_elided_fresh_chars_len_meta`].
pub(crate) fn is_elided_fresh_chars_len_cast(
    func: &Func,
    interns: &Interns,
    cast_res: ValueId,
) -> bool {
    let mut cur = cast_res;
    let mut cur_bb: Option<RBlockId> = None;
    for _ in 0..8 {
        let mut found: Option<(RBlockId, &Op)> = None;
        for (bi, block) in func.blocks.iter().enumerate() {
            let bb = RBlockId::new(bi);
            let mut term_used = false;
            block.term.for_each_use(|u| {
                if u == cur {
                    term_used = true;
                }
            });
            if term_used {
                return false;
            }
            for op in block.all_ops() {
                if op.result == Some(cur) && cur_bb.is_none() {
                    cur_bb = Some(bb);
                }
                let mut uses_cur = false;
                op.kind.for_each_use(|u| {
                    if u == cur {
                        uses_cur = true;
                    }
                });
                if !uses_cur
                    || matches!(
                        op.kind,
                        OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        }
                    )
                {
                    continue;
                }
                if found.is_some() {
                    return false;
                }
                found = Some((bb, op));
            }
        }
        let Some((ubb, uop)) = found else {
            return false;
        };
        if cur_bb.is_some_and(|dbb| dbb != ubb) {
            return false;
        }
        match &uop.kind {
            OpKind::Copy(src)
            | OpKind::Move(src)
            | OpKind::Cast {
                kind: CastKind::Subtype,
                v: src,
                ..
            } if *src == cur => {
                let Some(next) = uop.result else {
                    return false;
                };
                cur = next;
            }
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: src,
                ..
            } if *src == cur => {
                let Some(meta_res) = uop.result else {
                    return false;
                };
                return is_elided_fresh_chars_len_meta(func, interns, meta_res, *src);
            }
            _ => return false,
        }
    }
    false
}

/// Whether `ty` transitively contains `core::str::iter::Chars<'_>` outside `EncodeUtf16<'_>`.
/// Used to fail closed when `Chars` appears in signatures, non-intercepted calls, host ops,
/// constants, or casts (where `abi_flat` or Rust fallback bodies expect `{ s, start, end }` with
/// UTF-8 byte offsets instead of `HostUtf16`'s `{ s, i, e }` UTF-16 offsets).
fn ty_contains_str_chars_outside_encode_utf16(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
) -> bool {
    fn walk(table: &TypeTable, interns: &Interns, ty: TypeId, seen: &mut BTreeSet<TypeId>) -> bool {
        let peeled = table.peeled(ty);
        if !seen.insert(peeled) {
            return false;
        }
        if encode_utf16_field_tys(table, interns, peeled).is_some() {
            return false;
        }
        if is_str_chars_ty(table, interns, ty) {
            return true;
        }
        let Some(desc) = table.get(peeled) else {
            return false;
        };
        match &desc.kind {
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                walk(table, interns, *pointee, seen)
            }
            TypeKind::Tuple(elems) => elems.iter().any(|e| walk(table, interns, *e, seen)),
            TypeKind::Array { element, .. } | TypeKind::Slice(element) => {
                walk(table, interns, *element, seen)
            }
            TypeKind::Adt { args, kind, .. } => {
                args.iter().any(|a| walk(table, interns, *a, seen))
                    || match kind {
                        AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                            fields.iter().any(|f| walk(table, interns, f.ty, seen))
                        }
                        AdtKind::Enum { variants, .. } => variants
                            .iter()
                            .any(|v| v.fields.iter().any(|f| walk(table, interns, f.ty, seen))),
                        AdtKind::Opaque => false,
                    }
            }
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                upvars.iter().any(|u| walk(table, interns, *u, seen))
            }
            TypeKind::Coroutine(coro) => coro
                .upvars
                .iter()
                .copied()
                .chain(coro.saved_locals.iter().map(|s| s.ty))
                .any(|u| walk(table, interns, u, seen)),
            _ => false,
        }
    }
    walk(table, interns, ty, &mut BTreeSet::new())
}

/// True iff `BorrowView` producing `res: &[mut] Chars` neither projects into `Chars`'s internal
/// fields nor lets the borrow reach any non-intercepted op (`StoreThrough`, `Deref`, `Field`,
/// `RawView`, non-`is_str_chars_op` call, or terminator). Every transitive use must stay inside
/// `Copy`/`Move`/`Cast(Subtype)`/pure `[Proj::Deref]` reborrows/`Drop(None)` and intercepted
/// `Chars::{next, next_back, as_str, size_hint}` calls on an indirect `Chars` struct.
fn is_safe_str_chars_borrow(
    func: &Func,
    types: &TypeTable,
    interns: &Interns,
    root_ty: TypeId,
    path: &[Proj],
    res: ValueId,
) -> bool {
    let res_ty = func.values[res].ty;
    let Some(TypeKind::Reference { pointee, .. }) =
        types.get(types.peeled(res_ty)).map(|d| &d.kind)
    else {
        return false;
    };
    if !str_chars_pointee_is_indirect(types, interns, *pointee) {
        return false;
    }
    if is_str_chars_ty(types, interns, root_ty) {
        let root_is_ref = matches!(
            types.get(types.peeled(root_ty)).map(|d| &d.kind),
            Some(TypeKind::Reference { .. })
        );
        let safe_path = path.is_empty() || (root_is_ref && matches!(path, [Proj::Deref]));
        if !safe_path {
            return false;
        }
    }
    let mut worklist = vec![res];
    let mut seen = BTreeSet::new();
    seen.insert(res);
    while let Some(cur) = worklist.pop() {
        for block in &func.blocks {
            let mut term_used = false;
            block.term.for_each_use(|u| {
                if u == cur {
                    term_used = true;
                }
            });
            if term_used {
                return false;
            }
            for op in block.all_ops() {
                let mut uses_cur = false;
                op.kind.for_each_use(|u| {
                    if u == cur {
                        uses_cur = true;
                    }
                });
                if !uses_cur {
                    continue;
                }
                match &op.kind {
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    OpKind::Copy(src)
                    | OpKind::Move(src)
                    | OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: src,
                        ..
                    } if *src == cur => {
                        let Some(next) = op.result else {
                            return false;
                        };
                        if seen.insert(next) {
                            worklist.push(next);
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(src),
                        path: sub_path,
                        ..
                    } if *src == cur && matches!(sub_path.as_slice(), [Proj::Deref]) => {
                        let Some(next) = op.result else {
                            return false;
                        };
                        if seen.insert(next) {
                            worklist.push(next);
                        }
                    }
                    OpKind::Call {
                        args,
                        semantic:
                            CallSemantic::Standard(
                                StandardOperation::CharsNext
                                | StandardOperation::CharsNextBack
                                | StandardOperation::CharsAsStr
                                | StandardOperation::CharsSizeHint,
                            ),
                        ..
                    } if args.as_slice() == [cur] => {}
                    _ => return false,
                }
            }
        }
    }
    true
}

/// Classification of a `StandardOperation::StrByteAt(s, idx)` call that can lower directly
/// without UTF-8 byte materialization under `StrWireRepr::HostUtf16`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum HostStrByteAtKind {
    /// Haystack is a compile-time constant pure-ASCII `&str` (UTF-8 byte offsets == UTF-16).
    ConstAscii,
    /// Index is compile-time constant `0` (O(1) exact first UTF-8 byte of well-formed UTF-16).
    FirstByte,
    /// Index is `len(s) - 1` on the same `&str` (O(1) exact last UTF-8 byte of well-formed UTF-16).
    LastByte,
}

/// Classification of a `StandardOperation::BstrFindChar` / `BstrRfindChar` call that can lower
/// directly without forcing `Bytes` under `StrWireRepr::HostUtf16`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum HostBstrFindCharKind {
    /// Haystack is a compile-time constant pure-ASCII `&str` (UTF-8 byte offsets == UTF-16).
    ConstAsciiHaystack { len: usize },
    /// Full-string search (`start == 0`, `end == len(h)`) whose result is ONLY ever tested
    /// against `u32::MAX` (`4294967295`) for presence/absence (never exposing a byte offset).
    FullRangeExistsOnly,
    /// Internal UTF-8 byte search (e.g. `str::split(char)`) whose resulting byte offset never
    /// escapes the function (only compared against `u32::MAX`, stepped by char UTF-8 length,
    /// stored into a local searcher, or subtracted to compute a `SliceView` sub-slice length).
    /// Lowers via `__rt.bstr_in(h)` (zero-alloc ASCII fast path + exact UTF-8 byte fallback).
    InternalUtf8Search,
}

fn canonical_str_val(func: &Func, mut v: ValueId) -> ValueId {
    for _ in 0..8 {
        let Some(op) = find_def_op(func, v) else {
            break;
        };
        match &op.kind {
            OpKind::Copy(src)
            | OpKind::Move(src)
            | OpKind::Cast {
                kind: CastKind::Subtype,
                v: src,
                ..
            } if *src != v => v = *src,
            OpKind::BorrowView {
                root: Root::Value(src),
                path,
                mutable: false,
            } if path.is_empty() && *src != v => v = *src,
            _ => break,
        }
    }
    v
}

fn const_utf8_str_in_func<'a>(
    func: &Func,
    interns: &'a Interns,
    mut v: ValueId,
) -> Option<&'a str> {
    for _ in 0..8 {
        let op = find_def_op(func, v)?;
        match &op.kind {
            OpKind::Copy(src)
            | OpKind::Move(src)
            | OpKind::Cast {
                kind: CastKind::Subtype | CastKind::PointerCoercion,
                v: src,
                ..
            } if *src != v => v = *src,
            OpKind::BorrowView {
                root: Root::Value(src),
                path,
                mutable: false,
            } if path.is_empty() && *src != v => v = *src,
            OpKind::Const(tree) => {
                let mut cur = tree;
                while let ConstTree::Reference(inner) = cur {
                    cur = inner;
                }
                let ConstTree::Str(id) = cur else {
                    return None;
                };
                return interns.str(*id);
            }
            _ => return None,
        }
    }
    None
}

fn const_u32_in_func(func: &Func, mut v: ValueId) -> Option<u32> {
    for _ in 0..6 {
        let op = find_def_op(func, v)?;
        match &op.kind {
            OpKind::Copy(src)
            | OpKind::Move(src)
            | OpKind::Cast {
                kind: CastKind::Subtype,
                v: src,
                ..
            } if *src != v => v = *src,
            OpKind::Const(ConstTree::Scalar { bits, .. }) => return u32::try_from(*bits).ok(),
            _ => return None,
        }
    }
    None
}

fn is_str_len_of_val(
    func: &Func,
    types: &TypeTable,
    mut len_v: ValueId,
    target_s: ValueId,
) -> bool {
    let canon_target = canonical_str_val(func, target_s);
    for _ in 0..6 {
        let Some(op) = find_def_op(func, len_v) else {
            return false;
        };
        match &op.kind {
            OpKind::Copy(src)
            | OpKind::Move(src)
            | OpKind::Cast {
                kind: CastKind::Subtype,
                v: src,
                ..
            } if *src != len_v => len_v = *src,
            OpKind::Call {
                args,
                semantic: CallSemantic::Standard(StandardOperation::StrLen),
                ..
            } if args.len() == 1 => {
                return canonical_str_val(func, args[0]) == canon_target;
            }
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v,
                ..
            } => {
                let mut cur = *v;
                for _ in 0..6 {
                    if canonical_str_val(func, cur) == canon_target {
                        return true;
                    }
                    let Some(def) = find_def_op(func, cur) else {
                        return false;
                    };
                    match &def.kind {
                        OpKind::Copy(src)
                        | OpKind::Move(src)
                        | OpKind::Cast {
                            kind: CastKind::Subtype,
                            v: src,
                            ..
                        } if *src != cur => cur = *src,
                        OpKind::Cast {
                            kind: CastKind::Transmute | CastKind::PtrToPtr,
                            v: src,
                            from,
                            to,
                        } if is_unpeeled_const_str_ref(types, *from)
                            && is_unpeeled_const_u8_slice_ref(types, *to) =>
                        {
                            return canonical_str_val(func, *src) == canon_target;
                        }
                        _ => return false,
                    }
                }
                return false;
            }
            _ => return false,
        }
    }
    false
}

/// Classifies a `StandardOperation::StrByteAt(s, idx)` call for direct `HostUtf16` lowering.
/// Returns `None` (fail closed to `Bytes`) for non-ASCII arbitrary runtime byte offsets.
pub(crate) fn classify_host_str_byte_at(
    func: &Func,
    interns: &Interns,
    args: &[ValueId],
) -> Option<HostStrByteAtKind> {
    let [s, idx] = args else {
        return None;
    };
    let types = &interns.types;
    if !value::is_const_str_ptr(types, func.values[*s].ty) {
        return None;
    }
    if const_utf8_str_in_func(func, interns, *s).is_some_and(str::is_ascii) {
        return Some(HostStrByteAtKind::ConstAscii);
    }
    if is_const_zero(func, *idx) {
        return Some(HostStrByteAtKind::FirstByte);
    }
    let mut cur_idx = *idx;
    for _ in 0..6 {
        let op = find_def_op(func, cur_idx)?;
        match &op.kind {
            OpKind::Copy(src)
            | OpKind::Move(src)
            | OpKind::Cast {
                kind: CastKind::Subtype,
                v: src,
                ..
            } if *src != cur_idx => cur_idx = *src,
            OpKind::Binary {
                op: BinaryOp::Sub | BinaryOp::SubUnchecked,
                l,
                r,
                ..
            } if const_u32_in_func(func, *r) == Some(1)
                && is_str_len_of_val(func, types, *l, *s) =>
            {
                return Some(HostStrByteAtKind::LastByte);
            }
            _ => return None,
        }
    }
    None
}

fn result_used_only_for_u32_max_check(func: &Func, res: ValueId) -> bool {
    let mut worklist = vec![res];
    let mut seen = BTreeSet::from([res]);
    while let Some(v) = worklist.pop() {
        for block in func.blocks.iter() {
            for op in block.all_ops() {
                let mut uses_v = false;
                op.kind.for_each_use(|u| {
                    if u == v {
                        uses_v = true;
                    }
                });
                if !uses_v {
                    continue;
                }
                match &op.kind {
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    OpKind::Copy(src) | OpKind::Move(src) if *src == v => {
                        if let Some(next) = op.result {
                            if seen.insert(next) {
                                worklist.push(next);
                            }
                        }
                    }
                    OpKind::Binary {
                        op: BinaryOp::Eq | BinaryOp::Ne,
                        l,
                        r,
                        ..
                    } => {
                        let ok = (*l == v && const_u32_in_func(func, *r) == Some(u32::MAX))
                            || (*r == v && const_u32_in_func(func, *l) == Some(u32::MAX));
                        if !ok {
                            return false;
                        }
                    }
                    _ => return false,
                }
            }
            let mut term_uses_v = false;
            block.term.for_each_use(|u| {
                if u == v {
                    term_uses_v = true;
                }
            });
            if term_uses_v {
                match &block.term {
                    RTerm::Switch { scrut, cases, .. }
                        if *scrut == v
                            && cases.len() == 1
                            && cases[0].value == u128::from(u32::MAX) => {}
                    _ => return false,
                }
            }
        }
    }
    true
}

/// True iff `res` (UTF-8 byte offset from `BstrFindChar`/`BstrRfindChar`) never escapes `func`
/// as an observable integer: every transitive use stays inside `u32::MAX` sentinel checks,
/// `Add`/`AddUnchecked`/`Sub`/`SubUnchecked` offset arithmetic feeding `SliceView` lengths or
/// `BinaryOp::Offset` sub-slice pointer arithmetic, `BstrFindChar`/`BstrRfindChar` `start`/`end`
/// cursor arguments, SSA block-parameter phi edges (`Goto`/`Switch`/`Invoke` target args), or
/// local `StoreThrough` updates of a searcher state (never returned, thrown, passed to arbitrary
/// calls, or compared against non-sentinel constants).
fn result_used_only_for_internal_str_search(func: &Func, res: ValueId) -> bool {
    let mut worklist = vec![res];
    let mut seen = BTreeSet::from([res]);
    let enqueue_target_args = |target: &mires_jir_ssa::repr::BlockTarget,
                               v: ValueId,
                               seen: &mut BTreeSet<ValueId>,
                               worklist: &mut Vec<ValueId>|
     -> bool {
        let Some(dst_block) = func.blocks.get(target.block) else {
            return false;
        };
        for (i, &arg) in target.args.iter().enumerate() {
            if arg == v {
                let Some(&param) = dst_block.params.get(i) else {
                    return false;
                };
                if seen.insert(param) {
                    worklist.push(param);
                }
            }
        }
        true
    };
    while let Some(v) = worklist.pop() {
        if seen.len() > 64 {
            return false;
        }
        for block in func.blocks.iter() {
            for op in block.all_ops() {
                let mut uses_v = false;
                op.kind.for_each_use(|u| {
                    if u == v {
                        uses_v = true;
                    }
                });
                if !uses_v {
                    continue;
                }
                match &op.kind {
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    OpKind::Copy(src)
                    | OpKind::Move(src)
                    | OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: src,
                        ..
                    } if *src == v => {
                        if let Some(next) = op.result {
                            if seen.insert(next) {
                                worklist.push(next);
                            }
                        }
                    }
                    OpKind::Binary {
                        op: BinaryOp::Eq | BinaryOp::Ne,
                        l,
                        r,
                        ..
                    } => {
                        let ok = (*l == v && const_u32_in_func(func, *r) == Some(u32::MAX))
                            || (*r == v && const_u32_in_func(func, *l) == Some(u32::MAX));
                        if !ok {
                            return false;
                        }
                    }
                    OpKind::Binary {
                        op:
                            BinaryOp::Add
                            | BinaryOp::AddUnchecked
                            | BinaryOp::Sub
                            | BinaryOp::SubUnchecked,
                        ..
                    } => {
                        let Some(next) = op.result else {
                            return false;
                        };
                        if seen.insert(next) {
                            worklist.push(next);
                        }
                    }
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l,
                        r,
                        ..
                    } if *r == v && *l != v => {}
                    OpKind::SliceView { ptr, len, .. } if *len == v && *ptr != v => {}
                    OpKind::Call {
                        args,
                        semantic:
                            CallSemantic::Standard(
                                StandardOperation::BstrFindChar | StandardOperation::BstrRfindChar,
                            ),
                        ..
                    } if args.len() == 4
                        && args[0] != v
                        && args[3] != v
                        && (args[1] == v || args[2] == v) => {}
                    OpKind::StoreThrough { ptr, v: stored } if *stored == v && *ptr != v => {
                        // Allow storing updated cursor into a local searcher field (never a param
                        // or returned value).
                        let is_local_borrow = find_def_op(func, *ptr).is_some_and(|pdef| {
                            matches!(
                                pdef.kind,
                                OpKind::BorrowView {
                                    root: Root::Cell(_) | Root::Value(_),
                                    ..
                                }
                            )
                        });
                        if !is_local_borrow {
                            return false;
                        }
                    }
                    _ => return false,
                }
            }
            let mut term_uses_v = false;
            block.term.for_each_use(|u| {
                if u == v {
                    term_uses_v = true;
                }
            });
            if term_uses_v {
                match &block.term {
                    RTerm::Goto(target) => {
                        if !enqueue_target_args(target, v, &mut seen, &mut worklist) {
                            return false;
                        }
                    }
                    RTerm::Switch {
                        scrut,
                        cases,
                        default,
                        ..
                    } => {
                        if *scrut == v
                            && !(cases.len() == 1 && cases[0].value == u128::from(u32::MAX))
                        {
                            return false;
                        }
                        for case in cases {
                            if !enqueue_target_args(&case.target, v, &mut seen, &mut worklist) {
                                return false;
                            }
                        }
                        if !enqueue_target_args(default, v, &mut seen, &mut worklist) {
                            return false;
                        }
                    }
                    RTerm::Invoke { op, normal, unwind } => {
                        let mut op_uses_v = false;
                        op.kind.for_each_use(|u| {
                            if u == v {
                                op_uses_v = true;
                            }
                        });
                        if op_uses_v {
                            let ok = matches!(
                                &op.kind,
                                OpKind::Call {
                                    args,
                                    semantic: CallSemantic::Standard(
                                        StandardOperation::BstrFindChar
                                            | StandardOperation::BstrRfindChar,
                                    ),
                                    ..
                                } if args.len() == 4
                                    && args[0] != v
                                    && args[3] != v
                                    && (args[1] == v || args[2] == v)
                            );
                            if !ok {
                                return false;
                            }
                        }
                        if !enqueue_target_args(normal, v, &mut seen, &mut worklist)
                            || !enqueue_target_args(unwind, v, &mut seen, &mut worklist)
                        {
                            return false;
                        }
                    }
                    RTerm::Return(_) | RTerm::Throw(_) | RTerm::Unreachable => return false,
                }
            }
        }
    }
    true
}

/// Classifies a `StandardOperation::BstrFindChar` / `BstrRfindChar` call for direct `HostUtf16`
/// lowering. Returns `None` (fail closed to `Bytes`) whenever non-ASCII UTF-8 byte offsets could
/// be exposed.
pub(crate) fn classify_host_bstr_find_char(
    func: &Func,
    interns: &Interns,
    args: &[ValueId],
    result: Option<ValueId>,
) -> Option<HostBstrFindCharKind> {
    let ([h, start, end, ch], Some(res)) = (args, result) else {
        return None;
    };
    let types = &interns.types;
    if !value::is_const_str_ptr(types, func.values[*h].ty)
        || !matches!(
            value::kind(types, types.peeled(func.values[*ch].ty)),
            Some(TypeKind::Char)
        )
    {
        return None;
    }
    if let Some(lit) = const_utf8_str_in_func(func, interns, *h) {
        if lit.is_ascii() {
            return Some(HostBstrFindCharKind::ConstAsciiHaystack { len: lit.len() });
        }
        if is_const_zero(func, *start)
            && (const_u32_in_func(func, *end).is_some_and(|e| e as usize == lit.len())
                || is_str_len_of_val(func, types, *end, *h))
            && result_used_only_for_u32_max_check(func, res)
        {
            return Some(HostBstrFindCharKind::FullRangeExistsOnly);
        }
        if result_used_only_for_internal_str_search(func, res) {
            return Some(HostBstrFindCharKind::InternalUtf8Search);
        }
        return None;
    }
    if is_const_zero(func, *start)
        && is_str_len_of_val(func, types, *end, *h)
        && result_used_only_for_u32_max_check(func, res)
    {
        return Some(HostBstrFindCharKind::FullRangeExistsOnly);
    }
    if result_used_only_for_internal_str_search(func, res) {
        return Some(HostBstrFindCharKind::InternalUtf8Search);
    }
    None
}

/// Whether `len_val` (from `PtrMetadata(&str -> &[u8])`) is ONLY ever consumed by empty checks,
/// `LastByte` `StrByteAt(src_str, len - 1)`, `FullRangeExistsOnly` / `ConstAsciiHaystack`
/// `BstrFindChar`/`BstrRfindChar(src_str, 0, len, ch)`, or a non-escaping local `BstrFindChar`
/// searcher aggregate (e.g. `str::split(char)`).
#[expect(
    clippy::too_many_lines,
    reason = "worklist check verifying PtrMetadata length only feeds empty checks, last-byte lookup, or non-escaping local char searcher"
)]
fn len_used_only_for_host_safe_ops(
    func: &Func,
    interns: &Interns,
    len_val: ValueId,
    src_str: ValueId,
) -> bool {
    // Tighten `is_non_escaping_local_searcher_agg`: skip `Bool`/`&str` fields when walking
    // extracted fields, and allow `Switch` on `Bool` / `u32::MAX` inside local searchers.
    fn is_non_escaping_local_searcher_agg_typed(
        func: &Func,
        types: &TypeTable,
        agg_val: ValueId,
    ) -> bool {
        let mut worklist = vec![agg_val];
        let mut seen = BTreeSet::from([agg_val]);
        let mut saw_bstr_find = false;
        while let Some(v) = worklist.pop() {
            if seen.len() > 128 {
                return false;
            }
            for block in func.blocks.iter() {
                match &block.term {
                    RTerm::Return(Some(u)) | RTerm::Throw(Some(u)) if *u == v => return false,
                    RTerm::Switch { scrut, cases, .. } if *scrut == v => {
                        let v_is_bool = matches!(
                            value::kind(types, types.peeled(func.values[v].ty)),
                            Some(TypeKind::Bool)
                        );
                        let is_sentinel_switch =
                            cases.len() == 1 && cases[0].value == u128::from(u32::MAX);
                        if !v_is_bool && !is_sentinel_switch {
                            return false;
                        }
                    }
                    _ => {}
                }
                block.term.for_each_target(|t| {
                    for (ai, &arg) in t.args.iter().enumerate() {
                        if arg == v {
                            if let Some(&param) = func.blocks[t.block].params.get(ai) {
                                if seen.insert(param) {
                                    worklist.push(param);
                                }
                            }
                        }
                    }
                });
                for op in block.all_ops() {
                    let mut uses_v = false;
                    op.kind.for_each_use(|u| {
                        if u == v {
                            uses_v = true;
                        }
                    });
                    if !uses_v {
                        continue;
                    }
                    match &op.kind {
                        OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        }
                        | OpKind::Discriminant(_) => {}
                        OpKind::Copy(src) | OpKind::Move(src) if *src == v => {
                            let Some(res) = op.result else {
                                return false;
                            };
                            if seen.insert(res) {
                                worklist.push(res);
                            }
                        }
                        OpKind::Aggregate { .. } | OpKind::BorrowView { .. } | OpKind::Deref(_) => {
                            let Some(res) = op.result else {
                                return false;
                            };
                            if seen.insert(res) {
                                worklist.push(res);
                            }
                        }
                        OpKind::Field { .. } => {
                            if let Some(res) = op.result {
                                let rty = func.values[res].ty;
                                if types.is_zst(rty)
                                    || value::is_const_str_ptr(types, rty)
                                    || matches!(
                                        value::kind(types, types.peeled(rty)),
                                        Some(TypeKind::Bool | TypeKind::Char)
                                    )
                                {
                                    // Non-length field of the searcher (`haystack: &str`,
                                    // `finished: bool`, `needle: char`, or ZST closure).
                                    continue;
                                }
                                if seen.insert(res) {
                                    worklist.push(res);
                                }
                            }
                        }
                        OpKind::Binary {
                            op: BinaryOp::Offset,
                            r,
                            ..
                        } if *r == v => {
                            // Byte offset passed into `ptr.add(offset)` of a pure `&str` sub-slice
                            // (validated separately by `collect_pure_str_subslice_casts`).
                        }
                        OpKind::Cast {
                            kind: CastKind::IntToInt | CastKind::Subtype,
                            ..
                        }
                        | OpKind::Binary {
                            op:
                                BinaryOp::Add
                                | BinaryOp::AddUnchecked
                                | BinaryOp::Sub
                                | BinaryOp::SubUnchecked
                                | BinaryOp::Eq
                                | BinaryOp::Ne
                                | BinaryOp::Lt
                                | BinaryOp::Le
                                | BinaryOp::Gt
                                | BinaryOp::Ge,
                            ..
                        } => {
                            if let Some(res) = op.result {
                                if seen.insert(res) {
                                    worklist.push(res);
                                }
                            }
                        }
                        OpKind::StoreThrough { ptr, .. } => {
                            let ok = *ptr == v
                                || find_def_op(func, *ptr).is_some_and(|pdef| {
                                    matches!(pdef.kind, OpKind::BorrowView { .. })
                                });
                            if !ok {
                                return false;
                            }
                        }
                        OpKind::RawView { .. } | OpKind::SliceView { .. } => {}
                        OpKind::Call {
                            semantic:
                                CallSemantic::Standard(
                                    StandardOperation::BstrFindChar
                                    | StandardOperation::BstrRfindChar,
                                ),
                            ..
                        } => {
                            saw_bstr_find = true;
                        }
                        _ => return false,
                    }
                }
            }
        }
        saw_bstr_find
    }
    // For a compile-time pure-ASCII `&str`, UTF-8 byte length equals UTF-16 code-unit length so
    // `PtrMetadata(&str -> &[u8])` yields the exact same integer under `HostUtf16` and `Bytes`.
    if const_utf8_str_in_func(func, interns, src_str).is_some_and(str::is_ascii) {
        return true;
    }
    let types = &interns.types;
    let canon_src = canonical_str_val(func, src_str);
    let mut worklist = vec![len_val];
    let mut seen = BTreeSet::from([len_val]);
    while let Some(v) = worklist.pop() {
        for block in func.blocks.iter() {
            for op in block.all_ops() {
                let mut uses_v = false;
                op.kind.for_each_use(|u| {
                    if u == v {
                        uses_v = true;
                    }
                });
                if !uses_v {
                    continue;
                }
                match &op.kind {
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    OpKind::Copy(src)
                    | OpKind::Move(src)
                    | OpKind::Cast {
                        kind: CastKind::IntToInt,
                        v: src,
                        ..
                    } if *src == v => {
                        if let Some(res) = op.result {
                            if seen.insert(res) {
                                worklist.push(res);
                            }
                        }
                    }
                    OpKind::Aggregate {
                        ty,
                        variant,
                        active_field,
                        fields,
                    } if match_fresh_str_chars_aggregate(
                        func,
                        interns,
                        *ty,
                        *variant,
                        *active_field,
                        fields,
                    )
                    .is_some_and(|s_v| canonical_str_val(func, s_v) == canon_src)
                        || op.result.is_some_and(|r| {
                            is_non_escaping_local_searcher_agg_typed(func, types, r)
                        }) => {}
                    OpKind::Binary {
                        op: bin_op, l, r, ..
                    } => {
                        let empty_ok = match bin_op {
                            BinaryOp::Eq | BinaryOp::Ne => {
                                (*l == v && is_const_zero(func, *r))
                                    || (*r == v && is_const_zero(func, *l))
                            }
                            BinaryOp::Gt | BinaryOp::Le => *l == v && is_const_zero(func, *r),
                            BinaryOp::Lt | BinaryOp::Ge => *r == v && is_const_zero(func, *l),
                            _ => false,
                        };
                        if empty_ok {
                            continue;
                        }
                        // Allow `len - 1` ONLY when every use of the subtraction result is a
                        // `StrByteAt(src_str, sub_res)` call.
                        if matches!(bin_op, BinaryOp::Sub | BinaryOp::SubUnchecked)
                            && *l == v
                            && const_u32_in_func(func, *r) == Some(1)
                        {
                            let Some(sub_res) = op.result else {
                                return false;
                            };
                            let mut sub_ok = true;
                            for b2 in func.blocks.iter() {
                                b2.term.for_each_use(|u| {
                                    if u == sub_res {
                                        sub_ok = false;
                                    }
                                });
                                for op2 in b2.all_ops() {
                                    let mut uses_sub = false;
                                    op2.kind.for_each_use(|u| {
                                        if u == sub_res {
                                            uses_sub = true;
                                        }
                                    });
                                    if !uses_sub {
                                        continue;
                                    }
                                    let valid = matches!(
                                        &op2.kind,
                                        OpKind::Drop {
                                            glue: DropGlue::None,
                                            ..
                                        }
                                    ) || matches!(
                                        &op2.kind,
                                        OpKind::Call {
                                            args,
                                            semantic: CallSemantic::Standard(
                                                StandardOperation::StrByteAt,
                                            ),
                                            ..
                                        } if args.len() == 2
                                            && args[1] == sub_res
                                            && canonical_str_val(func, args[0]) == canon_src
                                    );
                                    if !valid {
                                        sub_ok = false;
                                    }
                                }
                            }
                            if sub_ok {
                                continue;
                            }
                        }
                        return false;
                    }
                    OpKind::Call {
                        args,
                        semantic:
                            CallSemantic::Standard(
                                StandardOperation::BstrFindChar | StandardOperation::BstrRfindChar,
                            ),
                        ..
                    } if args.len() == 4
                        && args[2] == v
                        && canonical_str_val(func, args[0]) == canon_src
                        && matches!(
                            classify_host_bstr_find_char(func, interns, args, op.result),
                            Some(
                                HostBstrFindCharKind::FullRangeExistsOnly
                                    | HostBstrFindCharKind::ConstAsciiHaystack { .. }
                                    | HostBstrFindCharKind::InternalUtf8Search
                            )
                        ) => {}
                    _ => return false,
                }
            }
            let mut term_uses_v = false;
            block.term.for_each_use(|u| {
                if u == v {
                    term_uses_v = true;
                }
            });
            if term_uses_v {
                match &block.term {
                    RTerm::Switch { scrut, cases, .. }
                        if *scrut == v && cases.len() == 1 && cases[0].value == 0 => {}
                    _ => return false,
                }
            }
        }
    }
    true
}

/// True iff `cast_res` (`&str -> &[u8]`) has a single real same-block consumer chain
/// (`Copy`/`Move`/`Cast(Subtype)` hops) terminating in `OpKind::Unary(UnaryOp::PtrMetadata)`
/// whose resulting length is only ever observed by `HostUtf16`-safe ops: emptiness checks
/// (`== 0`, `!= 0`, `> 0`, `<= 0`, or single-arm `Switch` on `0`), `LastByte` `StrByteAt(s, len - 1)`,
/// or `FullRangeExistsOnly` `BstrFindChar`/`BstrRfindChar(s, 0, len, ch)`.
fn is_single_use_str_is_empty_cast(
    func: &Func,
    interns: &Interns,
    cast_res: ValueId,
    src_str: ValueId,
) -> bool {
    let mut cur = cast_res;
    let mut cur_bb: Option<RBlockId> = None;
    for _ in 0..8 {
        let mut found: Option<(RBlockId, &Op)> = None;
        for (bi, block) in func.blocks.iter().enumerate() {
            let bb = RBlockId::new(bi);
            let mut term_used = false;
            block.term.for_each_use(|u| {
                if u == cur {
                    term_used = true;
                }
            });
            if term_used {
                return false;
            }
            for op in block.all_ops() {
                if op.result == Some(cur) && cur_bb.is_none() {
                    cur_bb = Some(bb);
                }
                let mut uses_cur = false;
                op.kind.for_each_use(|u| {
                    if u == cur {
                        uses_cur = true;
                    }
                });
                if !uses_cur {
                    continue;
                }
                if matches!(
                    op.kind,
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
                ) {
                    continue;
                }
                if found.is_some() {
                    return false;
                }
                found = Some((bb, op));
            }
        }
        let Some((ubb, uop)) = found else {
            return false;
        };
        if cur_bb.is_some_and(|dbb| dbb != ubb) {
            return false;
        }
        match &uop.kind {
            OpKind::Copy(src)
            | OpKind::Move(src)
            | OpKind::Cast {
                kind: CastKind::Subtype,
                v: src,
                ..
            } if *src == cur => {
                let Some(next) = uop.result else {
                    return false;
                };
                cur = next;
            }
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: src,
                ..
            } if *src == cur => {
                let Some(len_res) = uop.result else {
                    return false;
                };
                return len_used_only_for_host_safe_ops(func, interns, len_res, src_str);
            }
            _ => return false,
        }
    }
    false
}

/// Whether a `BorrowView` projection on `base_ty` stays outside `EncodeUtf16`'s internal
/// `.chars`/`.extra` fields (either a pure reborrow `[Proj::Deref]` or stepping through a
/// non-union transparent single-non-ZST-field wrapper such as `Map<EncodeUtf16<'_>, ZstClosure>`).
fn is_pure_encode_utf16_reborrow(
    table: &TypeTable,
    interns: &Interns,
    base_ty: TypeId,
    path: &[Proj],
) -> bool {
    crate::analysis::utf16_str::is_safe_encode_utf16_borrow_path(table, interns, base_ty, path)
}

/// Whether `ty` is `&mut [&str]` or `&mut [String]` (direct string slice sorted by `slice_sort_str`).
fn is_direct_str_slice_arg(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    let Some(TypeKind::Reference { pointee, .. }) = table.get(peeled).map(|d| &d.kind) else {
        return false;
    };
    let Some(TypeKind::Slice(elem)) = table.get(table.peeled(*pointee)).map(|d| &d.kind) else {
        return false;
    };
    value::is_const_str_ptr(table, *elem) || is_owned_string(table, *elem)
}

/// Whether `ty` transitively carries `&str` or `String` (anything whose representation changes
/// between `StrWireRepr::Bytes` and `StrWireRepr::HostUtf16`).
pub(crate) fn ty_carries_js_str(table: &TypeTable, ty: TypeId) -> bool {
    fn walk(table: &TypeTable, ty: TypeId, seen: &mut BTreeSet<TypeId>) -> bool {
        let peeled = table.peeled(ty);
        if !seen.insert(peeled) {
            return false;
        }
        if value::is_const_str_ptr(table, peeled)
            || value::is_mut_str_ptr(table, peeled)
            || is_owned_string(table, peeled)
        {
            return true;
        }
        let Some(desc) = table.get(peeled) else {
            return false;
        };
        match &desc.kind {
            TypeKind::Dynamic { .. } | TypeKind::FnPtr { .. } => true,
            TypeKind::Str => true,
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                walk(table, *pointee, seen)
            }
            TypeKind::Tuple(elems) => elems.iter().any(|e| walk(table, *e, seen)),
            TypeKind::Array { element, .. } | TypeKind::Slice(element) => {
                walk(table, *element, seen)
            }
            TypeKind::Adt { args, kind, .. } => {
                args.iter().any(|a| walk(table, *a, seen))
                    || match kind {
                        AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                            fields.iter().any(|f| walk(table, f.ty, seen))
                        }
                        AdtKind::Enum { variants, .. } => variants
                            .iter()
                            .any(|v| v.fields.iter().any(|f| walk(table, f.ty, seen))),
                        AdtKind::Opaque => false,
                    }
            }
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                upvars.iter().any(|u| walk(table, *u, seen))
            }
            TypeKind::Coroutine(coro) => coro
                .upvars
                .iter()
                .copied()
                .chain(coro.saved_locals.iter().map(|s| s.ty))
                .any(|u| walk(table, u, seen)),
            _ => false,
        }
    }
    walk(table, ty, &mut BTreeSet::new())
}

/// Conservative check for whether `ty` contains any raw pointer (`*const T` / `*mut T`) at any
/// nesting depth. Used alongside [`ty_carries_js_str`] to fail closed when deciding whether an
/// indirectly coupled helper/closure can transmit erased string pointers across a host boundary.
fn ty_contains_raw_pointer(table: &TypeTable, ty: TypeId) -> bool {
    fn walk(table: &TypeTable, ty: TypeId, seen: &mut BTreeSet<TypeId>) -> bool {
        let peeled = table.peeled(ty);
        if !seen.insert(peeled) {
            return false;
        }
        let Some(desc) = table.get(peeled) else {
            return true;
        };
        match &desc.kind {
            TypeKind::RawPointer { .. } => true,
            TypeKind::Reference { pointee, .. } => walk(table, *pointee, seen),
            TypeKind::Tuple(elems) => elems.iter().any(|&e| walk(table, e, seen)),
            TypeKind::Array { element, .. } | TypeKind::Slice(element) => {
                walk(table, *element, seen)
            }
            TypeKind::Adt { args, kind, .. } => {
                args.iter().any(|&a| walk(table, a, seen))
                    || match kind {
                        AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                            fields.iter().any(|f| walk(table, f.ty, seen))
                        }
                        AdtKind::Enum { variants, .. } => variants
                            .iter()
                            .any(|v| v.fields.iter().any(|f| walk(table, f.ty, seen))),
                        AdtKind::Opaque => false,
                    }
            }
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                upvars.iter().any(|&u| walk(table, u, seen))
            }
            TypeKind::Coroutine(coro) => coro
                .upvars
                .iter()
                .copied()
                .chain(coro.saved_locals.iter().map(|s| s.ty))
                .any(|u| walk(table, u, seen)),
            _ => false,
        }
    }
    walk(table, ty, &mut BTreeSet::new())
}

fn bridge_kind_for_ty(table: &TypeTable, ty: TypeId) -> Option<HostBridgeKind> {
    if !ty_carries_js_str(table, ty) {
        return Some(HostBridgeKind::Pass);
    }
    if value::is_const_str_ptr(table, ty) {
        return Some(HostBridgeKind::StrRef);
    }
    if is_owned_string(table, ty) {
        return Some(HostBridgeKind::OwnedString);
    }
    if is_shared_string_ref(table, ty) {
        return Some(HostBridgeKind::SharedStringRef);
    }
    None
}

/// Whether a direct call's signature can be bridged across a `HostUtf16 -> Bytes` boundary via a
/// `$h2b` adapter.
pub(crate) fn is_sig_h2b_bridgeable(
    sig: &mires_object::jir::semantic::Signature,
    types: &TypeTable,
) -> bool {
    sig.abi.spread.is_none()
        && sig
            .arguments
            .iter()
            .all(|&arg_ty| bridge_kind_for_ty(types, arg_ty).is_some())
        && bridge_kind_for_ty(types, sig.result).is_some()
}

/// Whether `func` directly benefits from `HostUtf16` (host/foreign string ops or host-accelerated
/// string transforms) or carries strings across a signature / native map that cannot be `$h2b`
/// bridged (so poisoning `func` to `Bytes` would propagate across its callers or shared containers).
pub(crate) fn func_has_host_win_or_non_bridgeable_str_sig(func: &Func, interns: &Interns) -> bool {
    let types = &interns.types;
    let non_bridgeable_sig = func
        .sig
        .arguments
        .iter()
        .chain(std::iter::once(&func.sig.result))
        .any(|&ty| {
            ty_contains_encode_utf16(types, interns, ty)
                || (ty_carries_js_str(types, ty) && bridge_kind_for_ty(types, ty).is_none())
        });
    if non_bridgeable_sig {
        return true;
    }
    let op_carries_str = |args: &[ValueId], result: Option<ValueId>| {
        args.iter()
            .any(|&a| ty_carries_js_str(types, func.values[a].ty))
            || result.is_some_and(|r| ty_carries_js_str(types, func.values[r].ty))
    };
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Host { args, .. } if op_carries_str(args, op.result) => return true,
                OpKind::NativeMap(m) if ty_carries_js_str(types, m.meta.map_ty) => {
                    return true;
                }
                OpKind::Call {
                    callee,
                    args,
                    track_caller,
                    semantic,
                } => {
                    if matches!(semantic, CallSemantic::Host(_)) && op_carries_str(args, op.result)
                    {
                        return true;
                    }
                    if matches!(callee, RCallee::Foreign { .. }) && op_carries_str(args, op.result)
                    {
                        return true;
                    }
                    if matches!(semantic, CallSemantic::Ordinary)
                        && !track_caller.is_tracked()
                        && args.len() == 2
                        && is_unpeeled_const_str_ref(types, func.values[args[0]].ty)
                        && op
                            .result
                            .is_some_and(|r| is_unpeeled_const_str_ref(types, func.values[r].ty))
                        && matches!(
                            callee,
                            RCallee::Direct { link_name, .. }
                                if interns
                                    .str(*link_name)
                                    .and_then(
                                        crate::lower::js::call::str_ops::is_core_str_trim_matches_link_name
                                    )
                                    .is_some()
                        )
                    {
                        let pred_ty = func.values[args[1]].ty;
                        let pred_peeled = types.peeled(pred_ty);
                        let supported_pred = match value::kind(types, pred_peeled) {
                            Some(TypeKind::Char) => true,
                            Some(TypeKind::FnDef { .. }) => types.is_zst(pred_ty),
                            Some(TypeKind::Closure { upvars, .. }) => {
                                upvars.is_empty() && types.is_zst(pred_ty)
                            }
                            _ => false,
                        };
                        if supported_pred {
                            return true;
                        }
                    }
                    if !track_caller.is_tracked()
                        && matches!(
                            classify_str_slice_join_call(callee, args, op.result, func, interns),
                            Some(
                                StrJoinKind::SliceJoinStr { .. }
                                    | StrJoinKind::SliceConcatStr { .. }
                            )
                        )
                    {
                        return true;
                    }
                    if let CallSemantic::Standard(std_op) = semantic {
                        if matches!(
                            std_op,
                            StandardOperation::StrToLowercase
                                | StandardOperation::StrToUppercase
                                | StandardOperation::StrFromUtf16
                                | StandardOperation::StrFromUtf16Lossy
                                | StandardOperation::StrEncodeUtf16
                                | StandardOperation::EncodeUtf16Next
                                | StandardOperation::EncodeUtf16SizeHint
                                | StandardOperation::EncodeUtf16Count
                                | StandardOperation::VecFromEncodeUtf16
                                | StandardOperation::VecExtendEncodeUtf16
                                | StandardOperation::StrReplace
                                | StandardOperation::StrReplacen
                        ) {
                            return true;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    false
}

fn static_item_ty(item: &LinkItem) -> Option<TypeId> {
    match item.jir.body()? {
        Body::Static(s) => Some(s.ty),
        _ => None,
    }
}

fn find_def_op(func: &Func, v: ValueId) -> Option<&mires_jir_ssa::repr::Op> {
    for block in func.blocks.iter() {
        for op in block.all_ops() {
            if op.result == Some(v) {
                return Some(op);
            }
        }
    }
    None
}

fn is_const_zero(func: &Func, v: ValueId) -> bool {
    let mut cur = v;
    for _ in 0..6 {
        let Some(op) = find_def_op(func, cur) else {
            return false;
        };
        match &op.kind {
            OpKind::Copy(src) | OpKind::Move(src) => cur = *src,
            OpKind::Const(ConstTree::Scalar { bits: 0, .. }) => return true,
            _ => return false,
        }
    }
    false
}

/// Whether `ty` concretely contains `&str`, `&mut str`, `str`, or `String` (excluding opaque
/// `dyn Trait` / `fn(...)` placeholders that might not carry strings in a string-free program).
fn ty_contains_real_str(table: &TypeTable, ty: TypeId) -> bool {
    fn walk(table: &TypeTable, ty: TypeId, seen: &mut BTreeSet<TypeId>) -> bool {
        let peeled = table.peeled(ty);
        if !seen.insert(peeled) {
            return false;
        }
        if value::is_const_str_ptr(table, peeled)
            || value::is_mut_str_ptr(table, peeled)
            || is_owned_string(table, peeled)
        {
            return true;
        }
        let Some(desc) = table.get(peeled) else {
            return false;
        };
        match &desc.kind {
            TypeKind::Str => true,
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                walk(table, *pointee, seen)
            }
            TypeKind::Tuple(elems) => elems.iter().any(|e| walk(table, *e, seen)),
            TypeKind::Array { element, .. } | TypeKind::Slice(element) => {
                walk(table, *element, seen)
            }
            TypeKind::Adt { args, kind, .. } => {
                args.iter().any(|a| walk(table, *a, seen))
                    || match kind {
                        AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                            fields.iter().any(|f| walk(table, f.ty, seen))
                        }
                        AdtKind::Enum { variants, .. } => variants
                            .iter()
                            .any(|v| v.fields.iter().any(|f| walk(table, f.ty, seen))),
                        AdtKind::Opaque => false,
                    }
            }
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                upvars.iter().any(|u| walk(table, *u, seen))
            }
            TypeKind::Coroutine(coro) => coro
                .upvars
                .iter()
                .copied()
                .chain(coro.saved_locals.iter().map(|s| s.ty))
                .any(|u| walk(table, u, seen)),
            _ => false,
        }
    }
    walk(table, ty, &mut BTreeSet::new())
}

/// Whether `ty` is a `BTreeMap<K, V>` / `BTreeSet<K>` whose **key** type `K` carries strings
/// (`BTreeMap<u32, String>` sorts by integer key, not string order, and returns `false`).
fn is_btree_str_key_ty(table: &TypeTable, ty: TypeId) -> bool {
    let mut cur = table.peeled(ty);
    if let Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) =
        table.get(cur).map(|d| &d.kind)
    {
        cur = table.peeled(*pointee);
    }
    let Some(desc) = table.get(cur) else {
        return false;
    };
    let is_btree = desc.candidate() == RepresentationCandidate::BTreeMap
        || matches!(
            desc.boundary_kind(),
            BoundaryKind::BTreeMap | BoundaryKind::BTreeSet
        );
    if !is_btree {
        return false;
    }
    match &desc.kind {
        TypeKind::Adt { args, .. } => args
            .first()
            .is_none_or(|&key_ty| ty_carries_js_str(table, key_ty)),
        _ => true,
    }
}

/// Whether `semantic` is a native JS-`Map`-backed `BTreeMap` operation that relies only on key
/// equality (`===`), never on UTF-8 ordered `<` sorting.
fn is_unordered_btree_repr_semantic(semantic: Option<BodySemantic>) -> bool {
    matches!(
        semantic,
        Some(BodySemantic::Standard(
            StandardOperation::BTreeMapNew
                | StandardOperation::BTreeMapLen
                | StandardOperation::BTreeMapIsEmpty
                | StandardOperation::BTreeMapClear
                | StandardOperation::BTreeMapContainsKey
                | StandardOperation::BTreeMapGet
                | StandardOperation::BTreeMapGetMut
                | StandardOperation::BTreeMapInsert
                | StandardOperation::BTreeMapRemove
                | StandardOperation::BTreeMapDrop
                | StandardOperation::BTreeMapClone
        ))
    )
}

/// Whether `semantic` is an ordered `BTreeMap` iterator `repr_body` operation whose string-keyed
/// lowering sorts keys via JS `<` over UTF-8 byte strings.
fn is_btree_iter_repr_semantic(semantic: Option<BodySemantic>) -> bool {
    use StandardOperation as S;
    matches!(
        semantic,
        Some(BodySemantic::Standard(
            S::BTreeMapIter
                | S::BTreeMapKeys
                | S::BTreeMapValues
                | S::BTreeMapIntoIter
                | S::BTreeMapIterNext
                | S::BTreeMapIterNextBack
                | S::BTreeMapKeysNext
                | S::BTreeMapKeysNextBack
                | S::BTreeMapValuesNext
                | S::BTreeMapValuesNextBack
                | S::BTreeMapIntoIterNext
                | S::BTreeMapIntoIterNextBack
                | S::BTreeMapIterSizeHint
                | S::BTreeMapKeysSizeHint
                | S::BTreeMapValuesSizeHint
                | S::BTreeMapIntoIterSizeHint
                | S::BTreeMapIterLen
                | S::BTreeMapKeysLen
                | S::BTreeMapValuesLen
                | S::BTreeMapIntoIterLen
                | S::BTreeMapIterClone
                | S::BTreeMapKeysClone
                | S::BTreeMapValuesClone
                | S::BTreeMapIterDefault
                | S::BTreeMapKeysDefault
                | S::BTreeMapValuesDefault
                | S::BTreeMapIntoIterDefault
                | S::BTreeMapIntoIterDrop
        ))
    )
}

/// Whether the first generic type argument `K` of an ADT (or ref/raw-ptr to ADT) carries strings
/// (fails closed when the ADT has no recorded generic args).
fn adt_first_arg_carries_str(table: &TypeTable, ty: TypeId) -> bool {
    let mut cur = table.peeled(ty);
    if let Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) =
        table.get(cur).map(|d| &d.kind)
    {
        cur = table.peeled(*pointee);
    }
    match table.get(cur).map(|d| &d.kind) {
        Some(TypeKind::Adt { args, .. }) => args
            .first()
            .is_none_or(|&key_ty| ty_carries_js_str(table, key_ty)),
        _ => true,
    }
}

/// Collects string-carrying nominal ADT `TypeId`s appearing in `item`'s signature (peeling one layer
/// of reference/raw pointer), so callers of methods on the same native container (`HashMap`,
/// `BTreeMap`, `Rc<str>`, `Arc<str>`) share one wire string representation.
fn repr_body_str_adts(item: &LinkItem) -> Vec<TypeId> {
    let mut out = Vec::new();
    let Some((sig, ci)) = item.jir.fn_signature().zip(item.jir.interns()) else {
        return out;
    };
    for &t in sig.arguments.iter().chain(std::iter::once(&sig.result)) {
        let mut p = ci.types.peeled(t);
        if let Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) =
            ci.types.get(p).map(|d| &d.kind)
        {
            p = ci.types.peeled(*pointee);
        }
        if ty_carries_js_str(&ci.types, p)
            && !is_owned_string(&ci.types, p)
            && ci
                .types
                .get(p)
                .is_some_and(|d| matches!(d.kind, TypeKind::Adt { .. }))
        {
            out.push(p);
        }
    }
    out
}

/// Whether `item` is a `RcFromBox` (`Rc::<str>::from(Box<str>)` / `Arc::<str>::from(Box<str>)`)
/// body whose `NativeBody` calls `__rt.bstr_of` (`Bytes`), while direct 1-arg calls lower inline
/// via `__rt.fstr_out` under `HostUtf16` (`lower/js/call/mod.rs::lower_rc_from_box`).
fn is_rc_from_box_str(item: &LinkItem) -> bool {
    let Some((sig, ci)) = item.jir.fn_signature().zip(item.jir.interns()) else {
        return false;
    };
    matches!(
        item.jir.semantic(),
        Some(BodySemantic::Standard(StandardOperation::RcFromBox))
    ) && sig
        .arguments
        .first()
        .is_some_and(|&a| has_direct_str_pointee(&ci.types, a))
}

/// Whether a committed `NativeBody` in `repr_bodies` hardcodes `StrWireRepr::Bytes` assumptions
/// (e.g., UTF-8 `<` ordering on string-keyed `BTreeMap` iterators, or `Rc::<str>::from(Box<str>)`
/// calling `__rt.bstr_of`).
fn repr_body_requires_bytes(item: &LinkItem) -> bool {
    let Some((sig, ci)) = item.jir.fn_signature().zip(item.jir.interns()) else {
        return true;
    };
    if is_rc_from_box_str(item) {
        return true;
    }
    let semantic = item.jir.semantic();
    if is_btree_iter_repr_semantic(semantic) {
        let owner_ty = sig.arguments.first().copied().unwrap_or(sig.result);
        return adt_first_arg_carries_str(&ci.types, owner_ty);
    }
    if is_unordered_btree_repr_semantic(semantic) {
        return false;
    }
    sig.arguments
        .iter()
        .chain(std::iter::once(&sig.result))
        .any(|&t| is_btree_str_key_ty(&ci.types, t))
}

/// Normalized function-pointer signature key `(peeled_inputs, peeled_output)` for partitioning
/// string-carrying `fn(...)` values without coupling unrelated signatures (e.g., `core::fmt`
/// formatters vs user `fn(&str) -> String` callbacks).
type FnPtrSigKey = (Vec<TypeId>, TypeId);

/// Normalized non-receiver method signature at a concrete vtable slot (`slot >= 3`).
///
/// Separates disjoint monomorphizations of generic traits (such as `dyn Fn(&PanicHookInfo)` in
/// `std::panicking::invoke_custom_hook` vs `dyn Fn(&str, &str, &[String]) -> f64` in user code)
/// while coupling auto-trait drops (`+ Send + Sync`) and `"rust-call"` spread-tuple unpacking.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct VirtualSlotSig {
    principal: DefinitionId,
    slot: u32,
    non_recv_args: Vec<Option<TypeId>>,
    result: Option<TypeId>,
}

fn normalize_virtual_slot_arg(types: &TypeTable, raw_ty: TypeId) -> Option<Option<TypeId>> {
    if types.crosses_transparent_union(raw_ty) {
        return None;
    }
    let peeled = types.peeled(raw_ty);
    let desc = types.get(peeled)?;
    if matches!(desc.kind, TypeKind::Opaque) {
        return None;
    }
    if types.is_zst(raw_ty) || types.is_zst(peeled) {
        Some(None)
    } else {
        Some(Some(peeled))
    }
}

fn normalize_virtual_slot_ret(types: &TypeTable, raw_ty: Option<TypeId>) -> Option<Option<TypeId>> {
    let Some(raw_ty) = raw_ty else {
        return Some(None);
    };
    if types.crosses_transparent_union(raw_ty) {
        return None;
    }
    let peeled = types.peeled(raw_ty);
    let desc = types.get(peeled)?;
    if matches!(desc.kind, TypeKind::Opaque) {
        return None;
    }
    if types.is_zst(raw_ty) || types.is_zst(peeled) || matches!(desc.kind, TypeKind::Never) {
        Some(None)
    } else {
        Some(Some(peeled))
    }
}

/// Unpacks a concrete `VtableMethod::Method` signature (including `"rust-call"` spread tuples)
/// into a [`VirtualSlotSig`]. Returns `None` (fail closed) on `#[track_caller]`, missing/opaque
/// types, or malformed spread metadata.
fn unpack_virtual_slot_sig(
    principal: DefinitionId,
    slot: u32,
    sig: &mires_object::jir::semantic::Signature,
    types: &TypeTable,
) -> Option<VirtualSlotSig> {
    if sig.abi.caller_location || sig.arguments.is_empty() {
        return None;
    }
    let mut non_recv_args = Vec::new();
    for (idx, &arg_ty) in sig.arguments.iter().enumerate().skip(1) {
        let is_spread = sig
            .abi
            .spread
            .is_some_and(|sp| sp.local.0 as usize == idx + 1);
        if is_spread {
            let sp = sig.abi.spread?;
            let peeled = types.peeled(arg_ty);
            let TypeKind::Tuple(elems) = &types.get(peeled)?.kind else {
                return None;
            };
            if elems.len() != usize::from(sp.arity) {
                return None;
            }
            for &elem in elems {
                non_recv_args.push(normalize_virtual_slot_arg(types, elem)?);
            }
        } else {
            non_recv_args.push(normalize_virtual_slot_arg(types, arg_ty)?);
        }
    }
    let result = normalize_virtual_slot_ret(types, Some(sig.result))?;
    Some(VirtualSlotSig {
        principal,
        slot,
        non_recv_args,
        result,
    })
}

/// Extracts a [`VirtualSlotSig`] from a `RCallee::Virtual { slot, .. }` call site (`slot >= 3`).
/// Returns `None` (fail closed to coarse principal coupling) when `#[track_caller]` is active or
/// any argument/result type is opaque/missing/transparent-union.
fn extract_virtual_call_slot_sig(
    func: &Func,
    types: &TypeTable,
    principal: DefinitionId,
    slot: u32,
    args: &[ValueId],
    result: Option<ValueId>,
    op: &Op,
) -> Option<VirtualSlotSig> {
    if slot < mires_object::jir::semantic::VtableBody::HEADER_SLOTS || args.is_empty() {
        return None;
    }
    if matches!(
        &op.kind,
        OpKind::Call { track_caller, .. } if track_caller.is_tracked()
    ) {
        return None;
    }
    let mut non_recv_args = Vec::with_capacity(args.len().saturating_sub(1));
    for &arg in args.iter().skip(1) {
        non_recv_args.push(normalize_virtual_slot_arg(types, func.values[arg].ty)?);
    }
    let result = normalize_virtual_slot_ret(types, result.map(|r| func.values[r].ty))?;
    Some(VirtualSlotSig {
        principal,
        slot,
        non_recv_args,
        result,
    })
}

/// Walks `from` and `to` in lockstep across smart-pointer/reference wrappers (`&T -> &dyn Tr`,
/// `Box<T> -> Box<dyn Tr>`, `Rc<T> -> Rc<dyn Tr>`) to extract the peeled concrete unsized type
/// corresponding to `VtableBody::concrete`. Returns `None` (fail closed) on any structural
/// ambiguity.
fn extract_unsize_concrete_ty(table: &TypeTable, from: TypeId, to: TypeId) -> Option<TypeId> {
    let mut cur_from = from;
    let mut cur_to = to;
    for _ in 0..8 {
        let from_p = table.peeled(cur_from);
        let to_p = table.peeled(cur_to);
        let from_desc = table.get(from_p)?;
        let to_desc = table.get(to_p)?;
        if matches!(to_desc.kind, TypeKind::Dynamic { .. }) {
            return (!matches!(from_desc.kind, TypeKind::Dynamic { .. })).then_some(from_p);
        }
        match (&from_desc.kind, &to_desc.kind) {
            (
                TypeKind::Reference { pointee: fp, .. } | TypeKind::RawPointer { pointee: fp, .. },
                TypeKind::Reference { pointee: tp, .. } | TypeKind::RawPointer { pointee: tp, .. },
            ) => {
                cur_from = *fp;
                cur_to = *tp;
            }
            (
                TypeKind::Adt {
                    def: f_def,
                    kind: AdtKind::Struct { fields: ff, .. },
                    ..
                },
                TypeKind::Adt {
                    def: t_def,
                    kind: AdtKind::Struct { fields: tf, .. },
                    ..
                },
            ) => {
                if let Some(tail) = table.unsized_tail(to_p) {
                    if f_def != t_def || ff.len() != tf.len() {
                        return None;
                    }
                    cur_from = ff.get(tail.field)?.ty;
                    cur_to = tail.ty;
                } else {
                    let mut f_nz = ff.iter().filter(|f| !table.is_zst(f.ty));
                    let mut t_nz = tf.iter().filter(|f| !table.is_zst(f.ty));
                    let (f0, t0) = (f_nz.next()?, t_nz.next()?);
                    if f_nz.next().is_some() || t_nz.next().is_some() {
                        return None;
                    }
                    cur_from = f0.ty;
                    cur_to = t0.ty;
                }
            }
            _ => return None,
        }
    }
    None
}

fn fn_sig_key_from_sig_id(
    types: &TypeTable,
    interns: &Interns,
    sig_id: SigId,
) -> Option<FnPtrSigKey> {
    let sig = interns.sig(sig_id)?;
    let inputs = sig.inputs.iter().map(|&t| types.peeled(t)).collect();
    Some((inputs, types.peeled(sig.output)))
}

fn fn_sig_key_of_ty(types: &TypeTable, interns: &Interns, ty: TypeId) -> Option<FnPtrSigKey> {
    match types.get(types.peeled(ty)).map(|d| &d.kind) {
        Some(TypeKind::FnPtr { sig } | TypeKind::FnDef { sig, .. }) => {
            fn_sig_key_from_sig_id(types, interns, *sig)
        }
        _ => None,
    }
}

fn fn_sig_key_of_item(item: &LinkItem) -> Option<FnPtrSigKey> {
    let (sig, ci) = item.jir.fn_signature().zip(item.jir.interns())?;
    let inputs = sig.arguments.iter().map(|&t| ci.types.peeled(t)).collect();
    Some((inputs, ci.types.peeled(sig.result)))
}

/// Resolves the `dyn Trait` principal of a dynamically dropped place (`DropGlue::Dynamic`), or
/// `None` (wildcard fail-closed) when dropping a principal-less trait object (`dyn Send`) or an
/// unresolved projection.
fn drop_place_dyn_principal(
    types: &TypeTable,
    func: &Func,
    root: &Root,
    path: &[Proj],
) -> Option<DefinitionId> {
    let mut cur = match root {
        Root::Value(v) => func.values[*v].ty,
        Root::Cell(c) => func.cells[*c].ty,
    };
    for proj in path {
        cur = types.peeled(cur);
        match proj {
            Proj::Deref => {
                if let Some(pt) = value::pointee_of(types, cur) {
                    cur = pt;
                } else if let Some(TypeKind::Adt {
                    kind: AdtKind::Struct { fields, .. },
                    ..
                }) = types.get(cur).map(|d| &d.kind)
                {
                    let non_zst: Vec<TypeId> = fields
                        .iter()
                        .filter(|f| !types.is_zst(f.ty))
                        .map(|f| f.ty)
                        .collect();
                    if let [only] = non_zst.as_slice() {
                        cur = value::pointee_of(types, *only).unwrap_or(*only);
                    } else {
                        return None;
                    }
                } else {
                    return None;
                }
            }
            Proj::Field { ty, .. } => cur = *ty,
            Proj::Downcast { .. } => {}
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                cur = match types.get(cur).map(|d| &d.kind) {
                    Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) => *e,
                    _ => return None,
                };
            }
            Proj::Subslice { .. } => return None,
        }
    }
    extract_dyn_principal(types, cur).flatten()
}

/// Extracts `Some(principal)` when `ty` is a trait-object pointer/smart-pointer (`&dyn T`,
/// `*const dyn T`, `Box<dyn T>`, `Rc<dyn T>`, `Arc<dyn T>`, or single-unsized-tail struct over
/// `dyn T`), or `None` otherwise.
fn extract_dyn_principal(table: &TypeTable, ty: TypeId) -> Option<Option<DefinitionId>> {
    let mut cur = ty;
    for _ in 0..8 {
        let peeled = table.peeled(cur);
        let desc = table.get(peeled)?;
        match &desc.kind {
            TypeKind::Dynamic { principal, .. } => return Some(*principal),
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                cur = *pointee;
            }
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                if let Some(tail) = table.unsized_tail(peeled) {
                    cur = tail.ty;
                } else if let Some(inner) = desc.js.transparent {
                    cur = inner.ty;
                } else {
                    let mut non_zst = fields.iter().filter(|f| !table.is_zst(f.ty));
                    let first = non_zst.next()?;
                    if non_zst.next().is_some() {
                        return None;
                    }
                    cur = first.ty;
                }
            }
            _ => return None,
        }
    }
    None
}

fn ty_contains_dyn(table: &TypeTable, ty: TypeId) -> bool {
    fn walk(table: &TypeTable, ty: TypeId, seen: &mut BTreeSet<TypeId>) -> bool {
        let peeled = table.peeled(ty);
        if !seen.insert(peeled) {
            return false;
        }
        let Some(desc) = table.get(peeled) else {
            return false;
        };
        match &desc.kind {
            TypeKind::Dynamic { .. } => true,
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                walk(table, *pointee, seen)
            }
            TypeKind::Tuple(elems) => elems.iter().any(|e| walk(table, *e, seen)),
            TypeKind::Array { element, .. } | TypeKind::Slice(element) => {
                walk(table, *element, seen)
            }
            TypeKind::Adt { args, kind, .. } => {
                args.iter().any(|a| walk(table, *a, seen))
                    || match kind {
                        AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                            fields.iter().any(|f| walk(table, f.ty, seen))
                        }
                        AdtKind::Enum { variants, .. } => variants
                            .iter()
                            .any(|v| v.fields.iter().any(|f| walk(table, f.ty, seen))),
                        AdtKind::Opaque => false,
                    }
            }
            _ => false,
        }
    }
    walk(table, ty, &mut BTreeSet::new())
}

fn has_direct_str_pointee(table: &TypeTable, ty: TypeId) -> bool {
    if value::is_const_str_ptr(table, ty) || value::is_mut_str_ptr(table, ty) {
        return true;
    }
    let mut cur = table.peeled(ty);
    if let Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) =
        table.get(cur).map(|d| &d.kind)
    {
        cur = table.peeled(*pointee);
    }
    for _ in 0..8 {
        match table.get(cur).map(|d| &d.kind) {
            Some(TypeKind::Str) => return true,
            _ => match table.unsized_tail(cur) {
                Some(tail) => cur = table.peeled(tail.ty),
                None => return false,
            },
        }
    }
    false
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PointerCoercionEffect {
    Agrees,
    UnsizeDyn(Option<DefinitionId>),
    DynToDyn(Option<DefinitionId>, Option<DefinitionId>),
    RequiresBytes,
}

/// Whether `from -> to` is an array-to-slice unsizing coercion (`&[T; N] -> &[T]`,
/// `*const [T; N] -> *const [T]`, `Box<[T; N]> -> Box<[T]>`, `Rc<[T; N]> -> Rc<[T]>`) with
/// identical peeled element type `T`. Such coercions never unsize to `dyn` and never observe or
/// alter string representation, even when `T` transitively contains a `dyn` field.
fn is_same_elem_array_to_slice_coercion(types: &TypeTable, from: TypeId, to: TypeId) -> bool {
    let mut cur_from = from;
    let mut cur_to = to;
    for _ in 0..4 {
        if types.crosses_transparent_union(cur_from) || types.crosses_transparent_union(cur_to) {
            return false;
        }
        let fp = types.peeled(cur_from);
        let tp = types.peeled(cur_to);
        let (Some(fd), Some(td)) = (types.get(fp), types.get(tp)) else {
            return false;
        };
        match (&fd.kind, &td.kind) {
            (TypeKind::Array { element: fe, .. }, TypeKind::Slice(te)) => {
                return types.peeled(*fe) == types.peeled(*te)
                    && is_owned_string(types, *fe) == is_owned_string(types, *te);
            }
            (
                TypeKind::Reference { pointee: fpt, .. }
                | TypeKind::RawPointer { pointee: fpt, .. },
                TypeKind::Reference { pointee: tpt, .. }
                | TypeKind::RawPointer { pointee: tpt, .. },
            ) => {
                cur_from = *fpt;
                cur_to = *tpt;
            }
            (
                TypeKind::Adt {
                    def: f_def,
                    args: f_args,
                    ..
                },
                TypeKind::Adt {
                    def: t_def,
                    args: t_args,
                    ..
                },
            ) if f_def == t_def
                && matches!(
                    fd.candidate(),
                    RepresentationCandidate::Rc | RepresentationCandidate::Arc
                )
                && fd.candidate() == td.candidate() =>
            {
                let (Some(&fi), Some(&ti)) = (f_args.first(), t_args.first()) else {
                    return false;
                };
                cur_from = fi;
                cur_to = ti;
            }
            _ => return false,
        }
    }
    false
}

/// Whether `from -> to` is a same-pointee pointer coercion (`&mut T -> *const T`,
/// `*mut T -> *const T`, `&T -> *const T`, `&mut T -> &T`) without unsizing or byte
/// reinterpretation, even when `T` transitively contains a `dyn` field.
fn is_same_pointee_ptr_coercion(types: &TypeTable, from: TypeId, to: TypeId) -> bool {
    if types.crosses_transparent_union(from) || types.crosses_transparent_union(to) {
        return false;
    }
    let (Some(fp), Some(tp)) = (value::pointee_of(types, from), value::pointee_of(types, to))
    else {
        return false;
    };
    types.peeled(fp) == types.peeled(tp) && is_owned_string(types, fp) == is_owned_string(types, tp)
}

fn classify_pointer_coercion(types: &TypeTable, from: TypeId, to: TypeId) -> PointerCoercionEffect {
    if has_direct_str_pointee(types, from) || has_direct_str_pointee(types, to) {
        if value::is_const_str_ptr(types, from) && value::is_const_str_ptr(types, to) {
            return PointerCoercionEffect::Agrees;
        }
        return PointerCoercionEffect::RequiresBytes;
    }
    if is_same_pointee_ptr_coercion(types, from, to)
        || is_same_elem_array_to_slice_coercion(types, from, to)
    {
        return PointerCoercionEffect::Agrees;
    }
    if let Some(to_principal) = extract_dyn_principal(types, to) {
        if let Some(from_principal) = extract_dyn_principal(types, from) {
            return PointerCoercionEffect::DynToDyn(from_principal, to_principal);
        }
        if ty_carries_js_str(types, from) {
            return PointerCoercionEffect::UnsizeDyn(to_principal);
        }
        return PointerCoercionEffect::Agrees;
    }
    if ty_contains_dyn(types, from) || ty_contains_dyn(types, to) {
        return PointerCoercionEffect::RequiresBytes;
    }
    // Non-`str`, non-`dyn` pointer coercions (`[&str; N] -> &[&str]`, `ArrayToPointer`,
    // `MutToConstPointer`, `FnDef`/`Closure -> FnPtr`) are identical in `Bytes` and `HostUtf16`.
    PointerCoercionEffect::Agrees
}

/// True when `len_val` (result of `StrLen`/`StringLen`/`NativeStrLen`/`PtrMetadata`) is ONLY ever
/// observed for emptiness (`== 0`, `!= 0`, `> 0`, `<= 0`, or single-arm `Switch` on `0`).
pub(crate) fn len_used_only_for_empty_check(func: &Func, len_val: ValueId) -> bool {
    let mut worklist = vec![len_val];
    let mut seen = BTreeSet::new();
    seen.insert(len_val);

    while let Some(v) = worklist.pop() {
        for block in func.blocks.iter() {
            for op in block.all_ops() {
                let mut uses_v = false;
                op.kind.for_each_use(|u| {
                    if u == v {
                        uses_v = true;
                    }
                });
                if !uses_v {
                    continue;
                }
                match &op.kind {
                    OpKind::Copy(src) | OpKind::Move(src) if *src == v => {
                        if let Some(res) = op.result {
                            if seen.insert(res) {
                                worklist.push(res);
                            }
                        }
                    }
                    OpKind::Binary {
                        op: bin_op, l, r, ..
                    } => {
                        let ok = match bin_op {
                            BinaryOp::Eq | BinaryOp::Ne => {
                                (*l == v && is_const_zero(func, *r))
                                    || (*r == v && is_const_zero(func, *l))
                            }
                            BinaryOp::Gt | BinaryOp::Le => *l == v && is_const_zero(func, *r),
                            BinaryOp::Lt | BinaryOp::Ge => *r == v && is_const_zero(func, *l),
                            _ => false,
                        };
                        if !ok {
                            return false;
                        }
                    }
                    _ => return false,
                }
            }
            let mut term_uses_v = false;
            block.term.for_each_use(|u| {
                if u == v {
                    term_uses_v = true;
                }
            });
            if term_uses_v {
                match &block.term {
                    RTerm::Switch { scrut, cases, .. }
                        if *scrut == v && cases.len() == 1 && cases[0].value == 0 => {}
                    _ => return false,
                }
            }
        }
    }
    true
}

/// Hotness classification of a direct call site for `HostUtf16 -> Bytes` boundary placement.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CallHotness {
    /// Outside any loop on a conditional or diverging path.
    Cold,
    /// Outside any loop, dominating every normal `Return` of the function (executes on 100% of
    /// non-panicking invocations, so calling this function unconditionally inside a loop runs its
    /// callees on every iteration).
    ColdUnconditional,
    /// Inside a loop, in a loop-varying conditional branch that does not dominate all backedge
    /// latches of any enclosing natural loop.
    ConditionalInLoop,
    /// Executes unconditionally on every iteration of an enclosing loop (including blocks guarded
    /// solely by loop-invariant conditions, or blocks in an irreducible cycle).
    UnconditionalInLoop,
}

struct LoopInvarianceCx<'a> {
    func: &'a Func,
    types: &'a TypeTable,
    nat: &'a BTreeSet<RBlockId>,
    mutated_cells: &'a BTreeSet<CellId>,
    def_block: &'a IndexVec<ValueId, Option<RBlockId>>,
    def_op: &'a IndexVec<ValueId, Option<(RBlockId, usize)>>,
}

impl LoopInvarianceCx<'_> {
    /// Whether `v` is loop-invariant with respect to the natural loop `nat`: either defined outside
    /// `nat`, or computed from loop-invariant operands via pure SSA ops, reads of cells not written
    /// inside `nat`, or shared-reference (`&T`) derefs of loop-invariant pointers.
    fn is_value_loop_invariant(&self, v: ValueId, depth: u8) -> bool {
        if depth > 12 {
            return false;
        }
        let Some(db) = self.def_block.get(v).copied().flatten() else {
            return false;
        };
        if !self.nat.contains(&db) {
            return true;
        }
        let Some((op_bb, op_idx)) = self.def_op.get(v).copied().flatten() else {
            return false;
        };
        let Some(op) = self.func.blocks[op_bb].op(op_idx) else {
            return false;
        };
        let rec = |u: ValueId| self.is_value_loop_invariant(u, depth + 1);
        match &op.kind {
            OpKind::Const(_) => true,
            OpKind::Copy(src)
            | OpKind::Move(src)
            | OpKind::Unary { v: src, .. }
            | OpKind::Cast { v: src, .. }
            | OpKind::Field { base: src, .. }
            | OpKind::Discriminant(src) => rec(*src),
            OpKind::Binary { l, r, .. } => rec(*l) && rec(*r),
            OpKind::CellLoad(cell) => !self.mutated_cells.contains(cell),
            OpKind::BorrowView {
                root,
                mutable: false,
                path,
                ..
            } => {
                let root_ok = match root {
                    Root::Value(base) => rec(*base),
                    Root::Cell(cell) => !self.mutated_cells.contains(cell),
                };
                root_ok
                    && path.iter().all(|proj| match proj {
                        Proj::Index(idx) => rec(*idx),
                        _ => true,
                    })
            }
            OpKind::Deref(ptr) => {
                if !rec(*ptr) {
                    return false;
                }
                let ptr_ty = self.types.peeled(self.func.values[*ptr].ty);
                if matches!(
                    self.types.get(ptr_ty).map(|d| &d.kind),
                    Some(TypeKind::Reference { mutable: false, .. })
                ) {
                    return true;
                }
                self.def_op
                    .get(*ptr)
                    .copied()
                    .flatten()
                    .and_then(|(pb, pi)| self.func.blocks[pb].op(pi))
                    .is_some_and(|pop| {
                        matches!(
                            &pop.kind,
                            OpKind::BorrowView {
                                root: Root::Cell(cell),
                                ..
                            } if !self.mutated_cells.contains(cell)
                        )
                    })
            }
            _ => false,
        }
    }
}

/// Whether `target` is reachable from `start` inside `nat` (avoiding `div_blocks`) and every
/// non-diverging path in `nat` from `start` to any loop latch in `latches` passes through `target`.
fn post_dominates_within_loop(
    func: &Func,
    nat: &BTreeSet<RBlockId>,
    latches: &[RBlockId],
    div_blocks: &BTreeSet<RBlockId>,
    start: RBlockId,
    target: RBlockId,
) -> bool {
    if start == target || latches.contains(&start) {
        return false;
    }
    let mut visited = BTreeSet::new();
    let mut stack = vec![start];
    let mut saw_target = false;
    while let Some(bb) = stack.pop() {
        if !visited.insert(bb) {
            continue;
        }
        if latches.contains(&bb) {
            return false;
        }
        func.blocks[bb].term.for_each_target(|edge| {
            let succ = edge.block;
            if succ == target {
                saw_target = true;
                return;
            }
            if nat.contains(&succ) && !div_blocks.contains(&succ) && !visited.contains(&succ) {
                stack.push(succ);
            }
        });
    }
    saw_target
}

/// Computes `(in_loop, unconditional_in_loop, unconditional_return)` for blocks in `func`.
///
/// A block `b` is in `unconditional_in_loop` when it dominates every backedge latch of at least
/// one enclosing natural loop, when it is guarded within that loop solely by loop-invariant
/// branch conditions (executing on 100% of iterations whenever the invariant guard holds), or
/// when it belongs to an irreducible cycle. `unconditional_return` contains non-diverging blocks
/// that dominate every `RTerm::Return` block in `func`.
fn loop_block_hotness(
    func: &Func,
    types: &TypeTable,
    div_blocks: &BTreeSet<RBlockId>,
) -> (BTreeSet<RBlockId>, BTreeSet<RBlockId>, BTreeSet<RBlockId>) {
    let mut in_loop = BTreeSet::new();
    let mut unconditional = BTreeSet::new();
    let mut unconditional_return = BTreeSet::new();
    if func.blocks.is_empty() {
        return (in_loop, unconditional, unconditional_return);
    }
    let mut def_block: IndexVec<ValueId, Option<RBlockId>> =
        IndexVec::from_elem(None, func.values.len());
    let mut def_op: IndexVec<ValueId, Option<(RBlockId, usize)>> =
        IndexVec::from_elem(None, func.values.len());
    for (bid, block) in func.blocks.iter_enumerated() {
        for &p in &block.params {
            def_block[p] = Some(bid);
        }
        for (oi, op) in block.all_ops().enumerate() {
            if let Some(res) = op.result {
                def_block[res] = Some(bid);
                def_op[res] = Some((bid, oi));
            }
        }
    }

    let cfg = crate::opt::cfg::Cfg::of(func);
    for &header in &cfg.doms.rpo {
        let mut latches = Vec::new();
        for pred in cfg.reachable_preds(header) {
            if cfg.doms.dominates(header, pred) {
                latches.push(pred);
            }
        }
        if latches.is_empty() {
            continue;
        }
        let nat = cfg.natural_loop(header);
        in_loop.extend(nat.iter().copied());
        let mut nat_uncond = BTreeSet::new();
        let mut lca = latches[0];
        let mut ok = true;
        for &latch in &latches[1..] {
            if let Some(next) = cfg.dom_lca(lca, latch) {
                lca = next;
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            let mut cur = Some(lca);
            while let Some(b) = cur {
                if nat.contains(&b) {
                    nat_uncond.insert(b);
                }
                if b == header {
                    break;
                }
                cur = cfg.doms.idom[b];
            }
        } else {
            nat_uncond.insert(header);
        }

        // Promote blocks inside `nat` that are guarded only by loop-invariant conditions (or
        // post-dominate such a block within `nat`): when the loop-invariant guard holds, those
        // blocks run on 100% of iterations and must not be relaxed into per-iteration `$h2b`
        // bridges by Pass 2.
        if nat_uncond.len() < nat.len() {
            let mut mutated_cells = BTreeSet::new();
            for &bb in &nat {
                for op in func.blocks[bb].all_ops() {
                    match &op.kind {
                        OpKind::CellStore { cell, .. }
                        | OpKind::BorrowView {
                            root: Root::Cell(cell),
                            mutable: true,
                            ..
                        }
                        | OpKind::RawView {
                            root: Root::Cell(cell),
                            ..
                        } => {
                            mutated_cells.insert(*cell);
                        }
                        _ => {}
                    }
                }
            }
            let inv_cx = LoopInvarianceCx {
                func,
                types,
                nat: &nat,
                mutated_cells: &mutated_cells,
                def_block: &def_block,
                def_op: &def_op,
            };
            loop {
                let mut changed = false;
                for &b in &nat {
                    if nat_uncond.contains(&b) || div_blocks.contains(&b) {
                        continue;
                    }
                    let Some(idom) = cfg.doms.idom[b] else {
                        continue;
                    };
                    if !nat_uncond.contains(&idom) {
                        continue;
                    }
                    let direct_invariant_edge = match &func.blocks[idom].term {
                        RTerm::Goto(t) => t.block == b,
                        RTerm::Invoke { normal, .. } => normal.block == b,
                        RTerm::Switch {
                            scrut,
                            cases,
                            default,
                            ..
                        } => {
                            let reaches_b =
                                default.block == b || cases.iter().any(|c| c.target.block == b);
                            reaches_b && inv_cx.is_value_loop_invariant(*scrut, 0)
                        }
                        _ => false,
                    };
                    if direct_invariant_edge
                        || post_dominates_within_loop(func, &nat, &latches, div_blocks, idom, b)
                    {
                        nat_uncond.insert(b);
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
        }
        unconditional.extend(nat_uncond);
    }
    for (idx, &cyclic) in cfg.looping_blocks().iter().enumerate() {
        if cyclic {
            let bid = RBlockId::new(idx);
            if in_loop.insert(bid) {
                unconditional.insert(bid);
            }
        }
    }
    let ret_blocks: Vec<RBlockId> = cfg
        .doms
        .rpo
        .iter()
        .copied()
        .filter(|&bid| matches!(func.blocks[bid].term, RTerm::Return(_)))
        .collect();
    if let Some(&first_ret) = ret_blocks.first() {
        let mut lca = first_ret;
        let mut ok = true;
        for &ret_bb in &ret_blocks[1..] {
            if let Some(next) = cfg.dom_lca(lca, ret_bb) {
                lca = next;
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            let mut cur = Some(lca);
            while let Some(b) = cur {
                if !div_blocks.contains(&b) {
                    unconditional_return.insert(b);
                }
                cur = cfg.doms.idom[b];
            }
        }
    }
    (in_loop, unconditional, unconditional_return)
}

/// Computes blocks that unconditionally diverge (`Throw` / `Unreachable` / all successors diverge).
fn diverging_blocks(func: &Func) -> BTreeSet<RBlockId> {
    let mut div = BTreeSet::new();
    for (idx, block) in func.blocks.iter().enumerate() {
        if matches!(block.term, RTerm::Throw(_) | RTerm::Unreachable) {
            div.insert(RBlockId::new(idx));
        }
    }
    loop {
        let mut changed = false;
        for (idx, block) in func.blocks.iter().enumerate() {
            let bid = RBlockId::new(idx);
            if div.contains(&bid) {
                continue;
            }
            let mut has_succ = false;
            let mut all_div = true;
            block.term.for_each_target(|t| {
                has_succ = true;
                if !div.contains(&t.block) {
                    all_div = false;
                }
            });
            if has_succ && all_div && !matches!(block.term, RTerm::Return(_)) {
                div.insert(bid);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    div
}

/// Whether `std_op` unconditionally requires `StrWireRepr::Bytes`.
fn std_op_requires_bytes(
    op: StandardOperation,
    args: &[ValueId],
    result: Option<ValueId>,
    func: &Func,
    interns: &Interns,
) -> bool {
    let table = &interns.types;
    use StandardOperation as S;
    match op {
        S::StrByteAt => classify_host_str_byte_at(func, interns, args).is_none(),
        S::BstrFindChar | S::BstrRfindChar => {
            classify_host_bstr_find_char(func, interns, args, result).is_none()
        }
        S::StrSliceUnchecked
        | S::StrIndex
        | S::StrGet
        | S::StrFind
        | S::StrRFind
        | S::BstrFindStr
        | S::BstrRfindStr
        | S::NativeStrTruncate
        | S::NativeStrExtendWithin
        | S::NativeStrFromVec
        | S::NativeStrIntoBytes
        | S::NativeStrCapacity
        | S::NativeStrRepeat
        | S::StringCapacity => true,

        S::StrIsCharBoundary => !args.get(1).is_some_and(|&idx| is_const_zero(func, idx)),

        S::NativeStrReplaceSlice => {
            !(args.len() >= 3 && is_const_zero(func, args[1]) && is_const_zero(func, args[2]))
        }

        // `StrLen`, `NativeStrLen`, and `StringLen` all lower to exact UTF-8 byte length
        // (`__rt.utf8_byte_len`, or `.length` on empty-checks / known-ASCII) under `HostUtf16`.
        S::StrLen | S::StringLen | S::NativeStrLen => false,

        // `slice::sort` on direct `&str`/`String` slices uses `slice_sort_str` (UTF-8 `<`).
        // Sorting structs that merely contain a string field (e.g. `Vec<Hit>::sort_by(...)`) uses
        // the Rust comparator directly and does not require `Bytes` unless that comparator does.
        S::SliceSort => args
            .first()
            .is_some_and(|&a| is_direct_str_slice_arg(table, func.values[a].ty)),

        // `core::fmt` ops not claimed by `Carrier::FmtKernel` execute byte-oriented formatting.
        S::FormatArgsNew
        | S::FormatArgsToString
        | S::StringFmtWriteFmt
        | S::StringFmtWriteStr
        | S::StringFmtWriteChar => {
            let is_fmt_kernel = result
                .is_some_and(|r| func.values[r].carrier == Carrier::FmtKernel)
                || args
                    .iter()
                    .any(|&a| func.values[a].carrier == Carrier::FmtKernel);
            !is_fmt_kernel
        }

        _ => false,
    }
}

/// Standard operations intercepted completely at the call site in `HostUtf16` mode (their Rust
/// fallback bodies are never entered when lowered in `HostUtf16`), plus pure-ASCII-returning
/// constructors whose wire representation is identical in `Bytes` and `HostUtf16`.
fn is_host_native_intercepted_op(
    op: StandardOperation,
    args: &[ValueId],
    result: Option<ValueId>,
    func: &Func,
    interns: &Interns,
    native_vec_enabled: bool,
) -> bool {
    let types = &interns.types;
    use StandardOperation as S;
    match op {
        S::StrByteAt => classify_host_str_byte_at(func, interns, args).is_some(),
        S::BstrFindChar | S::BstrRfindChar => {
            classify_host_bstr_find_char(func, interns, args, result).is_some()
        }
        S::NativeStrNew
        | S::NativeStrWithCapacity
        | S::NativeStrFromStr
        | S::NativeStrAsStr
        | S::NativeStrLen
        | S::NativeStrPushStr
        | S::NativeStrPush
        | S::NativeStrPop
        | S::NativeStrClear
        | S::NativeStrReserve
        | S::NativeStrShrinkTo
        | S::NativeStrCloneFrom
        | S::NativeStrToAsciiLowercase
        | S::NativeStrToAsciiUppercase
        | S::StringAsStr
        | S::StrToLowercase
        | S::StrToUppercase
        | S::StrFromUtf16
        | S::StrFromUtf16Lossy
        | S::StrEncodeUtf16
        | S::EncodeUtf16Next
        | S::EncodeUtf16SizeHint
        | S::EncodeUtf16Count
        | S::VecFromEncodeUtf16
        | S::VecExtendEncodeUtf16
        | S::StrEqIgnoreAsciiCase
        | S::StrTrimAscii
        | S::StrTrimAsciiStart
        | S::StrTrimAsciiEnd
        | S::StrReplace
        | S::StrReplacen
        | S::StrSplitOnce
        | S::StrRsplitOnce
        | S::StrChars
        | S::CharsNext
        | S::CharsNextBack
        | S::CharsCount
        | S::CharsAsStr
        | S::CharsSizeHint
        | S::SliceIsAscii
        | S::SliceContainsU8
        | S::SliceStartsWithU8
        | S::SliceEndsWithU8
        | S::BstrEq
        | S::BstrCmp
        | S::BstrStartsWith
        | S::BstrEndsWith
        | S::BstrContains
        | S::StrEq
        | S::StrCmp
        | S::StrPartialCmp
        | S::StrTrim
        | S::StrTrimStart
        | S::StrTrimEnd
        | S::StrIsAscii
        | S::StrStartsWith
        | S::StrEndsWith
        | S::StrContains
        | S::StrStripPrefix
        | S::StrStripSuffix
        | S::StrLen => true,
        // Pure-ASCII `String` constructors take zero string inputs and return only ASCII text
        // (`""`, decimal digits, `"true"`/`"false"`, float text), which is wire-identical in
        // `Bytes` and `HostUtf16` even if the call falls back to its stdlib body.
        S::StringNew => {
            args.is_empty() && result.is_none_or(|r| is_owned_string(types, func.values[r].ty))
        }
        S::IntToString | S::BoolToString | S::F64SpecToString => {
            args.len() == 1
                && !ty_carries_js_str(types, func.values[args[0]].ty)
                && result.is_none_or(|r| is_owned_string(types, func.values[r].ty))
        }
        S::StrIsCharBoundary => args.get(1).is_some_and(|&idx| is_const_zero(func, idx)),
        S::NativeStrReplaceSlice => {
            args.len() >= 3 && is_const_zero(func, args[1]) && is_const_zero(func, args[2])
        }
        S::FormatArgsNew | S::FormatArgsToString => {
            result.is_some_and(|r| func.values[r].carrier == Carrier::FmtKernel)
                || args
                    .iter()
                    .any(|&a| func.values[a].carrier == Carrier::FmtKernel)
        }
        _ if native_vec_enabled && op.is_native_vec() => {
            if matches!(op, S::NativeVecFromElemZeroed | S::NativeVecFromRawParts) {
                return false;
            }
            let vec_ty = match op {
                S::NativeVecNew | S::NativeVecWithCapacity | S::NativeVecFromArray => {
                    result.map(|r| func.values[r].ty)
                }
                S::NativeVecIntoBoxedSlice => args.first().map(|&a| func.values[a].ty),
                _ => args
                    .first()
                    .and_then(|&a| value::pointee_of(types, func.values[a].ty)),
            };
            vec_ty.is_some_and(|vt| crate::analysis::heap::global_vec_elem_ty(types, vt).is_some())
        }
        _ => false,
    }
}

fn is_encode_utf16_op(op: StandardOperation) -> bool {
    matches!(
        op,
        StandardOperation::StrEncodeUtf16
            | StandardOperation::EncodeUtf16Next
            | StandardOperation::EncodeUtf16SizeHint
            | StandardOperation::EncodeUtf16Count
            | StandardOperation::VecFromEncodeUtf16
            | StandardOperation::VecExtendEncodeUtf16
    )
}

fn is_str_chars_op(op: StandardOperation) -> bool {
    matches!(
        op,
        StandardOperation::StrChars
            | StandardOperation::CharsNext
            | StandardOperation::CharsNextBack
            | StandardOperation::CharsCount
            | StandardOperation::CharsAsStr
            | StandardOperation::CharsSizeHint
    )
}

fn cast_requires_bytes(types: &TypeTable, kind: CastKind, from: TypeId, to: TypeId) -> bool {
    if matches!(kind, CastKind::Subtype) {
        return false;
    }
    if matches!(kind, CastKind::PointerCoercion) {
        return !matches!(
            classify_pointer_coercion(types, from, to),
            PointerCoercionEffect::Agrees
        );
    }
    let touches = ty_carries_js_str(types, from) || ty_carries_js_str(types, to);
    if !touches {
        return false;
    }
    // Thin pointer/reference/`NonNull` casts whose peeled sized pointees are identical (e.g.
    // `*const UnsafeCell<T> -> *const T`, `NonNull<T> <-> *const T <-> &T`, `*mut T -> *const T`,
    // `*const MaybeUninit<T> -> *const T`, `*const ManuallyDrop<T> -> *const T`), as well as thin
    // slice-to-element data-pointer extraction (`*const [T] -> *const T`, `&[T] -> *const T`,
    // `NonNull<[T]> -> NonNull<T>` used by `core::slice::Iter<T>` for non-byte sized `T`), perform
    // no byte reinterpretation; every `String`/`&str` inside `T` keeps its identical wire
    // representation. `&str -> &[u8]`, `*const str -> *mut str`, `*const String -> *const Vec<u8>`,
    // and any mismatched/unsized/byte-reinterpreting cast still fail closed.
    if matches!(kind, CastKind::PtrToPtr | CastKind::Transmute) {
        if let (Some(fp), Some(tp)) = (value::pointee_of(types, from), value::pointee_of(types, to))
        {
            if !types.crosses_transparent_union(from) && !types.crosses_transparent_union(to) {
                let fp_peeled = types.peeled(fp);
                let tp_peeled = types.peeled(tp);
                if fp_peeled == tp_peeled
                    && !has_direct_str_pointee(types, from)
                    && !has_direct_str_pointee(types, to)
                    && is_owned_string(types, fp) == is_owned_string(types, tp)
                {
                    return false;
                }
                if let Some(TypeKind::Slice(elem)) = types.get(fp_peeled).map(|d| &d.kind) {
                    let elem_peeled = types.peeled(*elem);
                    if !types.byte_element(elem_peeled)
                        && types.get(elem_peeled).is_some_and(|d| d.layout.is_sized())
                        && (fp_peeled == tp_peeled
                            || (elem_peeled == tp_peeled
                                && is_owned_string(types, *elem) == is_owned_string(types, tp)))
                    {
                        return false;
                    }
                }
            }
        }
    }
    // Same-peeled non-pointer by-value transmutes (`MaybeUninit<T> -> T`, `ManuallyDrop<T> -> T`,
    // `T -> T`) lower as a pure JS identity in `unsize.rs::try_transmute` without byte
    // reinterpretation. Pointer casts (including transparent-union pointer wrappers) are handled
    // exclusively by the pointer branch above and continue to fail closed on transparent unions.
    if matches!(kind, CastKind::Transmute)
        && value::pointee_of(types, from).is_none()
        && value::pointee_of(types, to).is_none()
    {
        let fp = types.peeled(from);
        let tp = types.peeled(to);
        if fp == tp
            && !value::is_str(types, fp)
            && !has_direct_str_pointee(types, from)
            && !has_direct_str_pointee(types, to)
            && is_owned_string(types, from) == is_owned_string(types, to)
        {
            return false;
        }
    }
    let same_str_kind = (value::is_const_str_ptr(types, from)
        && value::is_const_str_ptr(types, to))
        || (is_owned_string(types, from) && is_owned_string(types, to));
    !same_str_kind
}

fn has_16_hex_hash(s: &str) -> bool {
    s.len() == 16 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

pub(crate) fn is_core_panic_fmt_link_name(name: &str) -> bool {
    for prefix in [
        "core$panicking$panic_fmt$h",
        "core$panicking$panic_nounwind_fmt$h",
    ] {
        if let Some(tail) = name.strip_prefix(prefix) {
            if has_16_hex_hash(tail) {
                return true;
            }
        }
    }
    false
}

/// Whether `payload` is unconditionally intercepted by `lower/js/host.rs::intercepts` (never
/// falling back to the Rust marker stub body). `boxval` and `vecarr` are conditional and return
/// `false`.
fn is_unconditionally_intercepted_host_payload(payload: &HostPayload, interns: &Interns) -> bool {
    match payload {
        HostPayload::Extern(_) | HostPayload::Block(_) | HostPayload::Map { .. } => true,
        HostPayload::Marker { section, .. } => {
            let Some(sec) = interns.str(*section) else {
                return false;
            };
            if sec.starts_with("mires.map.") {
                return true;
            }
            sec.strip_prefix("mires.host.")
                .is_some_and(|m| !matches!(m, "boxval" | "vecarr"))
        }
    }
}

/// Whether `v` is a compile-time constant string-free scalar/alignment value (`usize`,
/// `NonZero<usize>`, `core::ptr::Alignment`, `align_of::<T>()`) cast to a sized thin pointer
/// (`NonNull::dangling()`, `NonNull::without_provenance()`).
fn is_dangling_int_to_thin_ptr_cast(
    func: &Func,
    interns: &Interns,
    kind: CastKind,
    v: ValueId,
    from: TypeId,
    to: TypeId,
) -> bool {
    let types = &interns.types;
    if !matches!(
        kind,
        CastKind::Transmute | CastKind::PointerWithExposedProvenance
    ) || types.crosses_transparent_union(from)
        || types.crosses_transparent_union(to)
        || ty_carries_js_str(types, from)
        || value::pointee_of(types, from).is_some()
    {
        return false;
    }
    let Some(tp) = value::pointee_of(types, to) else {
        return false;
    };
    let tp_peeled = types.peeled(tp);
    if !types.get(tp_peeled).is_some_and(|d| d.layout.is_sized())
        || has_direct_str_pointee(types, to)
        || ty_contains_encode_utf16(types, interns, to)
        || ty_contains_str_chars_outside_encode_utf16(types, interns, to)
    {
        return false;
    }
    // Fieldless integer-repr enums (e.g. `core::ptr::Alignment` extracted from `Layout::align`
    // inside `RawVec::try_allocate_in`) only ever hold small power-of-two alignment discriminants,
    // never live pointer provenance or string bytes.
    let is_fieldless_enum = matches!(
        types.get(types.peeled(from)).map(|d| &d.kind),
        Some(TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        }) if !variants.is_empty() && variants.iter().all(|var| var.fields.is_empty())
    );
    if is_fieldless_enum {
        return true;
    }
    let mut cur = v;
    for _ in 0..8 {
        let Some(def) = find_def_op(func, cur) else {
            return false;
        };
        match &def.kind {
            OpKind::Copy(src)
            | OpKind::Move(src)
            | OpKind::Cast {
                kind: CastKind::Subtype | CastKind::Transmute | CastKind::IntToInt,
                v: src,
                ..
            } if *src != cur => cur = *src,
            OpKind::Aggregate {
                active_field: None,
                fields,
                ..
            } => {
                let mut non_zst = fields
                    .iter()
                    .copied()
                    .filter(|&fv| !types.is_zst(func.values[fv].ty));
                let Some(only) = non_zst.next() else {
                    return true;
                };
                if non_zst.next().is_some() || only == cur {
                    return false;
                }
                cur = only;
            }
            OpKind::Const(_) => return true,
            OpKind::Intrinsic { name, .. }
                if matches!(
                    interns.str(*name),
                    Some("align_of" | "min_align_of" | "size_of")
                ) =>
            {
                return true;
            }
            _ => return false,
        }
    }
    false
}

/// True when `addr_val` (an exposed pointer integer) is ONLY ever compared against compile-time
/// constant sentinels (such as `0` for null checks or `u32::MAX` for `Weak::new()` dangling
/// sentinels), never used in pointer arithmetic or escaped.
fn is_ptr_addr_sentinel_check(func: &Func, addr_val: ValueId) -> bool {
    let mut worklist = vec![addr_val];
    let mut seen = BTreeSet::from([addr_val]);
    while let Some(v) = worklist.pop() {
        for block in func.blocks.iter() {
            for op in block.all_ops() {
                let mut uses_v = false;
                op.kind.for_each_use(|u| {
                    if u == v {
                        uses_v = true;
                    }
                });
                if !uses_v {
                    continue;
                }
                match &op.kind {
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    OpKind::Copy(src) | OpKind::Move(src) if *src == v => {
                        if let Some(res) = op.result {
                            if seen.insert(res) {
                                worklist.push(res);
                            }
                        }
                    }
                    OpKind::Binary {
                        op: bin_op, l, r, ..
                    } => {
                        let ok = match bin_op {
                            BinaryOp::Eq | BinaryOp::Ne => {
                                (*l == v && const_u32_in_func(func, *r).is_some())
                                    || (*r == v && const_u32_in_func(func, *l).is_some())
                            }
                            BinaryOp::Gt | BinaryOp::Le => *l == v && is_const_zero(func, *r),
                            BinaryOp::Lt | BinaryOp::Ge => *r == v && is_const_zero(func, *l),
                            _ => false,
                        };
                        if !ok {
                            return false;
                        }
                    }
                    _ => return false,
                }
            }
            let mut term_uses_v = false;
            block.term.for_each_use(|u| {
                if u == v {
                    term_uses_v = true;
                }
            });
            if term_uses_v {
                match &block.term {
                    RTerm::Switch { scrut, cases, .. }
                        if *scrut == v
                            && cases.len() == 1
                            && (cases[0].value == 0 || cases[0].value == u128::from(u32::MAX)) => {}
                    _ => return false,
                }
            }
        }
    }
    true
}

/// Whether `cast` converts a sized thin pointer to `u32`/`usize` solely for a null/sentinel check
/// (`== 0`, `!= 0`, `== u32::MAX`, or single-arm `Switch` on `0`/`u32::MAX`).
fn is_thin_ptr_null_check_cast(
    func: &Func,
    interns: &Interns,
    kind: CastKind,
    from: TypeId,
    to: TypeId,
    cast_res: ValueId,
) -> bool {
    let types = &interns.types;
    if !matches!(
        kind,
        CastKind::Transmute | CastKind::PointerExposeProvenance
    ) || types.crosses_transparent_union(from)
        || types.int_info(types.peeled(to)) != Some((false, 32))
    {
        return false;
    }
    let Some(fp) = value::pointee_of(types, from) else {
        return false;
    };
    let fp_peeled = types.peeled(fp);
    types.get(fp_peeled).is_some_and(|d| d.layout.is_sized())
        && !has_direct_str_pointee(types, from)
        && !ty_contains_encode_utf16(types, interns, from)
        && !ty_contains_str_chars_outside_encode_utf16(types, interns, from)
        && is_ptr_addr_sentinel_check(func, cast_res)
}

fn find_block_param(func: &Func, v: ValueId) -> Option<(RBlockId, usize)> {
    for (bi, block) in func.blocks.iter().enumerate() {
        if let Some(pi) = block.params.iter().position(|&p| p == v) {
            return Some((RBlockId::new(bi), pi));
        }
    }
    None
}

fn is_unit_or_u8_pointee(types: &TypeTable, ty: TypeId) -> bool {
    let Some(pt) = value::pointee_of(types, ty) else {
        return false;
    };
    let p = types.peeled(pt);
    value::is_u8(types, p) || types.is_zst(p)
}

fn is_u8_or_u8_slice_pointee(types: &TypeTable, ty: TypeId) -> bool {
    let Some(pt) = value::pointee_of(types, ty) else {
        return false;
    };
    let p = types.peeled(pt);
    value::is_u8(types, p)
        || matches!(
            types.get(p).map(|d| &d.kind),
            Some(TypeKind::Slice(e)) if value::is_u8(types, types.peeled(*e))
        )
}

fn ty_contains_non_zst_ptr_or_slice(types: &TypeTable, ty: TypeId) -> bool {
    fn walk(types: &TypeTable, ty: TypeId, seen: &mut BTreeSet<TypeId>) -> bool {
        let p = types.peeled(ty);
        if !seen.insert(p) || types.is_zst(p) {
            return false;
        }
        let Some(desc) = types.get(p) else {
            return true;
        };
        match &desc.kind {
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                !types.is_zst(*pointee)
            }
            TypeKind::Slice(_)
            | TypeKind::Str
            | TypeKind::Dynamic { .. }
            | TypeKind::FnPtr { .. } => true,
            TypeKind::Tuple(elems) => elems.iter().any(|&e| walk(types, e, seen)),
            TypeKind::Array { element, .. } => walk(types, *element, seen),
            TypeKind::Adt { kind, .. } => match kind {
                AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                    fields.iter().any(|f| walk(types, f.ty, seen))
                }
                AdtKind::Enum { variants, .. } => variants
                    .iter()
                    .any(|v| v.fields.iter().any(|f| walk(types, f.ty, seen))),
                AdtKind::Opaque => true,
            },
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                upvars.iter().any(|&u| walk(types, u, seen))
            }
            _ => false,
        }
    }
    walk(types, ty, &mut BTreeSet::new())
}

fn is_sized_or_dyn_tailed(types: &TypeTable, ty: TypeId) -> bool {
    let mut cur = types.peeled(ty);
    for _ in 0..8 {
        let Some(desc) = types.get(cur) else {
            return false;
        };
        if desc.layout.is_sized() || matches!(desc.kind, TypeKind::Dynamic { .. }) {
            return true;
        }
        let Some(tail) = types.unsized_tail(cur) else {
            return false;
        };
        cur = types.peeled(tail.ty);
    }
    false
}

fn is_stdlib_alloc_dealloc_call(
    callee: &RCallee,
    args: &[ValueId],
    func: &Func,
    interns: &Interns,
) -> bool {
    match callee {
        RCallee::Foreign { symbol, .. } => {
            interns.str(*symbol).is_some_and(|sym| {
                matches!(
                    sym,
                    "__rust_dealloc" | "__rg_dealloc" | "__rust_realloc" | "__rg_realloc"
                ) || (crate::analysis::ptr_world::is_raw_alloc_shim_name(sym)
                    && (sym.contains("dealloc") || sym.contains("realloc")))
            }) && args
                .iter()
                .all(|&a| !ty_carries_js_str(&interns.types, func.values[a].ty))
        }
        RCallee::Direct { link_name, .. } => {
            let Some(name) = interns.str(*link_name) else {
                return false;
            };
            let is_alloc_dealloc = (name.starts_with("alloc$alloc$")
                || name.starts_with("core$alloc$"))
                && (name.contains("dealloc")
                    || name.contains("realloc")
                    || name.contains("grow")
                    || name.contains("shrink"));
            is_alloc_dealloc
                && args
                    .iter()
                    .all(|&a| !ty_carries_js_str(&interns.types, func.values[a].ty))
        }
        _ => false,
    }
}

fn is_stdlib_fresh_alloc_call(
    callee: &RCallee,
    args: &[ValueId],
    result: Option<ValueId>,
    func: &Func,
    interns: &Interns,
) -> bool {
    let types = &interns.types;
    match callee {
        RCallee::Foreign { symbol, .. } => {
            interns.str(*symbol).is_some_and(|sym| {
                matches!(
                    sym,
                    "__rust_alloc"
                        | "__rg_alloc"
                        | "__rust_alloc_zeroed"
                        | "__rg_alloc_zeroed"
                        | "__rust_realloc"
                        | "__rg_realloc"
                ) || (crate::analysis::ptr_world::is_raw_alloc_shim_name(sym)
                    && !sym.contains("dealloc"))
            }) && args
                .iter()
                .all(|&a| !ty_carries_js_str(types, func.values[a].ty))
                && result.is_some_and(|r| !ty_carries_js_str(types, func.values[r].ty))
        }
        RCallee::Direct { link_name, .. } => {
            let Some(name) = interns.str(*link_name) else {
                return false;
            };
            let is_alloc_fn = (name.starts_with("alloc$alloc$") || name.starts_with("core$alloc$"))
                && !name.contains("error")
                && !name.contains("panic")
                && (name.contains("alloc") || name.contains("grow") || name.contains("shrink"));
            if is_alloc_fn
                && args
                    .iter()
                    .all(|&a| !ty_carries_js_str(types, func.values[a].ty))
                && result.is_some_and(|r| !ty_carries_js_str(types, func.values[r].ty))
            {
                return true;
            }
            // Allocator closures in `alloc` (e.g. `UniqueRcUninit::new`'s `|layout| alloc.allocate(layout)`)
            // receive only ZST/layout/scalar args (zero aliasable non-ZST pointers) and return a
            // fresh non-string raw byte allocation (`Result<NonNull<[u8]>, AllocError>`).
            name.starts_with("alloc$")
                && !name.contains("error")
                && !name.contains("panic")
                && args.iter().all(|&a| {
                    let ty = func.values[a].ty;
                    !ty_carries_js_str(types, ty) && !ty_contains_non_zst_ptr_or_slice(types, ty)
                })
                && result.is_some_and(|r| !ty_carries_js_str(types, func.values[r].ty))
        }
        _ => false,
    }
}

/// Checks whether `cast` erases a sized or `dyn Trait` pointer `*const/*mut T` to `*const/*mut u8`
/// or `*const/*mut ()` solely to feed deallocation (`GlobalAllocator` / `TypedDealloc*` /
/// `ManagedDealloc` / `__rust_dealloc` / `alloc::alloc::Global::deallocate`), `size_of_val` /
/// `align_of_val`, null/sentinel checks (`== 0` / `== u32::MAX`), or a local same-type round-trip
/// cast back to `*const/*mut T` (`CloneToUninit` / `Rc::make_mut`). Returns `Some(roundtrip_res)`
/// containing any local back-cast `ValueId`s (empty if none), or `None` (fail closed).
fn check_erased_alloc_or_meta_ptr_cast(
    func: &Func,
    interns: &Interns,
    kind: CastKind,
    from: TypeId,
    to: TypeId,
    cast_res: ValueId,
) -> Option<Vec<ValueId>> {
    let types = &interns.types;
    if !matches!(kind, CastKind::PtrToPtr | CastKind::Transmute)
        || types.crosses_transparent_union(from)
        || types.crosses_transparent_union(to)
        || !is_unit_or_u8_pointee(types, to)
    {
        return None;
    }
    let fp = value::pointee_of(types, from)?;
    let fp_peeled = types.peeled(fp);
    let fp_sized = types.get(fp_peeled).is_some_and(|d| d.layout.is_sized());
    let fp_ok = fp_sized || is_sized_or_dyn_tailed(types, fp_peeled);
    if !fp_ok
        || has_direct_str_pointee(types, from)
        || ty_contains_encode_utf16(types, interns, from)
        || ty_contains_str_chars_outside_encode_utf16(types, interns, from)
    {
        return None;
    }
    let mut roundtrip_casts = Vec::new();
    let mut worklist = vec![cast_res];
    let mut seen = BTreeSet::from([cast_res]);
    while let Some(v) = worklist.pop() {
        if seen.len() > 32 {
            return None;
        }
        for block in func.blocks.iter() {
            match &block.term {
                RTerm::Return(Some(u)) | RTerm::Throw(Some(u)) if *u == v => return None,
                RTerm::Switch { scrut, .. } if *scrut == v => return None,
                _ => {}
            }
            let mut bad_edge = false;
            block.term.for_each_target(|t| {
                for (ai, &arg) in t.args.iter().enumerate() {
                    if arg == v {
                        if let Some(&param) = func.blocks[t.block].params.get(ai) {
                            if seen.insert(param) {
                                worklist.push(param);
                            }
                        } else {
                            bad_edge = true;
                        }
                    }
                }
            });
            if bad_edge {
                return None;
            }
            for op in block.all_ops() {
                let mut uses_v = false;
                op.kind.for_each_use(|u| {
                    if u == v {
                        uses_v = true;
                    }
                });
                if !uses_v {
                    continue;
                }
                match &op.kind {
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    OpKind::Copy(src) | OpKind::Move(src) if *src == v => {
                        let res = op.result?;
                        if seen.insert(res) {
                            worklist.push(res);
                        }
                    }
                    OpKind::Cast {
                        kind: ckind,
                        v: src,
                        to: cto,
                        ..
                    } if *src == v => {
                        let res = op.result?;
                        if matches!(ckind, CastKind::Subtype)
                            || (matches!(ckind, CastKind::PtrToPtr | CastKind::Transmute)
                                && is_unit_or_u8_pointee(types, *cto))
                        {
                            if seen.insert(res) {
                                worklist.push(res);
                            }
                        } else if fp_sized
                            && matches!(ckind, CastKind::PtrToPtr | CastKind::Transmute)
                            && !types.crosses_transparent_union(*cto)
                            && value::pointee_of(types, *cto).is_some_and(|tp| {
                                types.peeled(tp) == fp_peeled
                                    && is_owned_string(types, fp) == is_owned_string(types, tp)
                            })
                        {
                            // Local `*mut/*const T -> *mut/*const u8 -> *mut/*const T` round-trip
                            // (e.g. inlined `CloneToUninit` inside `Rc::make_mut`): `v` was never
                            // dereferenced as bytes and restores the exact original pointee `T`.
                            roundtrip_casts.push(res);
                        } else if matches!(
                            ckind,
                            CastKind::Transmute | CastKind::PointerExposeProvenance
                        ) && types.int_info(types.peeled(*cto)) == Some((false, 32))
                            && is_ptr_addr_sentinel_check(func, res)
                        {
                            // Null or dangling-sentinel check on erased pointer.
                        } else {
                            return None;
                        }
                    }
                    OpKind::Discriminant(src) if *src == v => {}
                    OpKind::Aggregate {
                        ty,
                        active_field: None,
                        fields,
                        ..
                    } if !types.crosses_transparent_union(*ty)
                        && !ty_carries_js_str(types, *ty) =>
                    {
                        let non_zst: Vec<ValueId> = fields
                            .iter()
                            .copied()
                            .filter(|&fv| !types.is_zst(func.values[fv].ty))
                            .collect();
                        let res = op.result?;
                        if non_zst.as_slice() != [v] {
                            return None;
                        }
                        if seen.insert(res) {
                            worklist.push(res);
                        }
                    }
                    OpKind::Field { base, .. } if *base == v => {
                        let bty = func.values[*base].ty;
                        let ok = !types.crosses_transparent_union(bty)
                            && op
                                .result
                                .is_some_and(|r| is_unit_or_u8_pointee(types, func.values[r].ty));
                        let res = op.result?;
                        if !ok {
                            return None;
                        }
                        if seen.insert(res) {
                            worklist.push(res);
                        }
                    }
                    OpKind::Intrinsic { name, .. }
                        if matches!(
                            interns.str(*name),
                            Some("size_of_val" | "align_of_val" | "min_align_of_val")
                        ) => {}
                    OpKind::Call {
                        callee,
                        args,
                        semantic,
                        ..
                    } if matches!(
                        semantic,
                        CallSemantic::GlobalAllocator
                            | CallSemantic::Standard(
                                StandardOperation::TypedDealloc
                                    | StandardOperation::TypedDeallocRaw
                                    | StandardOperation::ManagedDealloc
                                    | StandardOperation::TypedRealloc
                            )
                    ) || is_stdlib_alloc_dealloc_call(callee, args, func, interns) => {}
                    _ => return None,
                }
            }
        }
    }
    Some(roundtrip_casts)
}

/// Whether `cast` erases a `dyn Trait` pointer (`*const/*mut dyn Trait`) to a ZST unit raw
/// pointer (`*const/*mut ()`) solely for pointer-identity comparison (`core::ptr::addr_eq` /
/// `ptr::eq` / `ptr_guaranteed_cmp`) or null/sentinel checks without ever dereferencing, escaping,
/// or casting back to a non-ZST pointer.
fn is_dyn_addr_eq_unit_cast(
    func: &Func,
    interns: &Interns,
    kind: CastKind,
    from: TypeId,
    to: TypeId,
    cast_res: ValueId,
) -> bool {
    let types = &interns.types;
    if !matches!(kind, CastKind::PtrToPtr | CastKind::Transmute)
        || types.crosses_transparent_union(from)
        || types.crosses_transparent_union(to)
        || extract_dyn_principal(types, from).is_none()
    {
        return false;
    }
    let Some(TypeKind::RawPointer { pointee: tp, .. }) =
        types.get(types.peeled(to)).map(|d| &d.kind)
    else {
        return false;
    };
    if !types.is_zst(types.peeled(*tp)) {
        return false;
    }
    let mut worklist = vec![cast_res];
    let mut seen = BTreeSet::from([cast_res]);
    while let Some(v) = worklist.pop() {
        if seen.len() > 32 {
            return false;
        }
        for block in func.blocks.iter() {
            match &block.term {
                RTerm::Return(Some(u)) | RTerm::Throw(Some(u)) if *u == v => return false,
                RTerm::Switch { scrut, .. } if *scrut == v => return false,
                _ => {}
            }
            let mut bad_edge = false;
            block.term.for_each_target(|t| {
                for (ai, &arg) in t.args.iter().enumerate() {
                    if arg == v {
                        if let Some(&param) = func.blocks[t.block].params.get(ai) {
                            if seen.insert(param) {
                                worklist.push(param);
                            }
                        } else {
                            bad_edge = true;
                        }
                    }
                }
            });
            if bad_edge {
                return false;
            }
            for op in block.all_ops() {
                let mut uses_v = false;
                op.kind.for_each_use(|u| {
                    if u == v {
                        uses_v = true;
                    }
                });
                if !uses_v {
                    continue;
                }
                match &op.kind {
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    OpKind::Copy(src) | OpKind::Move(src) if *src == v => {
                        let Some(res) = op.result else {
                            return false;
                        };
                        if seen.insert(res) {
                            worklist.push(res);
                        }
                    }
                    OpKind::Cast {
                        kind: ckind,
                        v: src,
                        to: cto,
                        ..
                    } if *src == v => {
                        let Some(res) = op.result else {
                            return false;
                        };
                        let to_zst_ptr = matches!(
                            types.get(types.peeled(*cto)).map(|d| &d.kind),
                            Some(TypeKind::RawPointer { pointee: p, .. })
                                if types.is_zst(types.peeled(*p))
                        );
                        if matches!(ckind, CastKind::Subtype)
                            || (matches!(ckind, CastKind::PtrToPtr | CastKind::Transmute)
                                && to_zst_ptr)
                        {
                            if seen.insert(res) {
                                worklist.push(res);
                            }
                        } else if matches!(
                            ckind,
                            CastKind::Transmute | CastKind::PointerExposeProvenance
                        ) && types.int_info(types.peeled(*cto)) == Some((false, 32))
                            && is_ptr_addr_sentinel_check(func, res)
                        {
                            // Null or sentinel check on erased `*const ()`.
                        } else {
                            return false;
                        }
                    }
                    OpKind::Binary {
                        op:
                            BinaryOp::Eq
                            | BinaryOp::Ne
                            | BinaryOp::Lt
                            | BinaryOp::Le
                            | BinaryOp::Gt
                            | BinaryOp::Ge,
                        ..
                    } => {}
                    OpKind::Intrinsic { name, .. }
                        if matches!(interns.str(*name), Some("ptr_guaranteed_cmp")) => {}
                    _ => return false,
                }
            }
        }
    }
    true
}

/// Classifies a `CastKind::PtrToPtr` downcast from `*const/*mut dyn Trait` to a concrete sized
/// non-byte, non-`str`, non-`dyn` raw pointer `*const/*mut Concrete` (e.g. `Any::downcast_ref`),
/// returning `Some((from_principal, peeled_concrete))` so `FuncScanner` couples `(principal,
/// concrete)` rather than unconditionally forcing `Bytes`.
fn classify_dyn_downcast_ptr_cast(
    types: &TypeTable,
    interns: &Interns,
    kind: CastKind,
    from: TypeId,
    to: TypeId,
) -> Option<(Option<DefinitionId>, TypeId)> {
    if kind != CastKind::PtrToPtr
        || types.crosses_transparent_union(from)
        || types.crosses_transparent_union(to)
    {
        return None;
    }
    let Some(TypeKind::RawPointer { pointee: fp, .. }) =
        types.get(types.peeled(from)).map(|d| &d.kind)
    else {
        return None;
    };
    let Some(TypeKind::Dynamic { principal, .. }) = types.get(types.peeled(*fp)).map(|d| &d.kind)
    else {
        return None;
    };
    let Some(TypeKind::RawPointer { pointee: tp, .. }) =
        types.get(types.peeled(to)).map(|d| &d.kind)
    else {
        return None;
    };
    let tp_peeled = types.peeled(*tp);
    let tp_desc = types.get(tp_peeled)?;
    if !tp_desc.layout.is_sized()
        || matches!(
            &tp_desc.kind,
            TypeKind::Dynamic { .. }
                | TypeKind::Never
                | TypeKind::Integer {
                    width: crate::jir::types::IntWidth::W8,
                    ..
                }
                | TypeKind::Adt {
                    kind: AdtKind::Opaque,
                    ..
                }
        )
        || matches!(&tp_desc.kind, TypeKind::Tuple(elems) if elems.is_empty())
        || types.byte_element(tp_peeled)
        || has_direct_str_pointee(types, to)
        || ty_contains_encode_utf16(types, interns, to)
        || ty_contains_str_chars_outside_encode_utf16(types, interns, to)
    {
        return None;
    }
    Some((*principal, tp_peeled))
}

fn is_erased_alloc_or_meta_ptr_cast(
    func: &Func,
    interns: &Interns,
    kind: CastKind,
    from: TypeId,
    to: TypeId,
    cast_res: ValueId,
) -> bool {
    check_erased_alloc_or_meta_ptr_cast(func, interns, kind, from, to, cast_res).is_some()
}

/// Collects backward `*mut/*const u8 -> *mut/*const T` cast results proven to complete a local
/// `*mut/*const T -> *mut/*const u8 -> *mut/*const T` round-trip in `func` without byte reads,
/// plus paired single-use `*const/*mut T -> *const/*mut u8` casts feeding whole-value
/// `copy_nonoverlapping::<u8>` / `copy::<u8>(src, dst, size_of::<T>() | size_of_val::<T>())`
/// (e.g. `Rc::make_mut` / `mires_rc_detach_weak`), where `_copy_slow` copies the JS slot of `T`
/// directly via matching `$s = sizeof(T)` scale tags without reading string bytes.
fn collect_roundtrip_erased_ptr_casts(func: &Func, interns: &Interns) -> BTreeSet<ValueId> {
    let mut out = BTreeSet::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            if let (OpKind::Cast { kind, from, to, .. }, Some(res)) = (&op.kind, op.result) {
                if let Some(back) =
                    check_erased_alloc_or_meta_ptr_cast(func, interns, *kind, *from, *to, res)
                {
                    out.extend(back);
                }
            }
        }
    }

    let types = &interns.types;
    let use_counts = build_value_use_counts(func);
    let peel_u8_cast = |raw_arg: ValueId| -> Option<(ValueId, TypeId)> {
        let cast_v = peel_single_use_copies_with_counts(func, &use_counts, raw_arg)?;
        let Op {
            kind:
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Transmute,
                    from,
                    to,
                    ..
                },
            ..
        } = find_def_op(func, cast_v)?
        else {
            return None;
        };
        if types.crosses_transparent_union(*from) || types.crosses_transparent_union(*to) {
            return None;
        }
        let to_pt = value::pointee_of(types, *to)?;
        if !value::is_u8(types, types.peeled(to_pt)) {
            return None;
        }
        let from_pt = value::pointee_of(types, *from)?;
        if has_direct_str_pointee(types, *from)
            || ty_contains_encode_utf16(types, interns, *from)
            || ty_contains_str_chars_outside_encode_utf16(types, interns, *from)
        {
            return None;
        }
        Some((cast_v, from_pt))
    };

    for block in &func.blocks {
        for op in block.all_ops() {
            let OpKind::Intrinsic {
                name,
                types: intr_tys,
                args,
                ..
            } = &op.kind
            else {
                continue;
            };
            if !matches!(interns.str(*name), Some("copy_nonoverlapping" | "copy"))
                || args.len() != 3
                || !intr_tys
                    .first()
                    .is_some_and(|&t| value::is_u8(types, types.peeled(t)))
            {
                continue;
            }
            let (Some((src_cast, src_pt)), Some((dst_cast, dst_pt))) =
                (peel_u8_cast(args[0]), peel_u8_cast(args[1]))
            else {
                continue;
            };
            let pe_src = types.peeled(src_pt);
            let pe_dst = types.peeled(dst_pt);
            if pe_src != pe_dst
                || types.byte_element(pe_src)
                || is_owned_string(types, src_pt) != is_owned_string(types, dst_pt)
            {
                continue;
            }
            let Some(desc) = types.get(pe_src) else {
                continue;
            };
            if !desc.layout.is_sized() {
                continue;
            }
            let expected_size = desc.layout.size();
            let count_ok = if let Some(c) = const_u32_in_func(func, args[2]) {
                expected_size == Some(c as u64)
            } else {
                let mut cur = args[2];
                for _ in 0..4 {
                    match find_def_op(func, cur).map(|o| &o.kind) {
                        Some(OpKind::Copy(s) | OpKind::Move(s)) if *s != cur => cur = *s,
                        _ => break,
                    }
                }
                matches!(
                    find_def_op(func, cur).map(|o| &o.kind),
                    Some(OpKind::Intrinsic {
                        name: cname,
                        types: ctys,
                        ..
                    }) if matches!(interns.str(*cname), Some("size_of" | "size_of_val"))
                        && ctys.first().is_some_and(|&ct| types.peeled(ct) == pe_src)
                )
            };
            if count_ok {
                out.insert(src_cast);
                out.insert(dst_cast);
            }
        }
    }
    out
}

/// Collects pure `&str` sub-slice casts (`RawView(&str) -> *const u8 -> Offset -> SliceView ->
/// *const str -> &str`) and `char::encode_utf8` length-only `*mut [u8] -> *mut str -> &str ->
/// PtrMetadata` casts, neither of which ever reads or mutates raw `str` bytes.
fn collect_pure_str_subslice_casts(func: &Func, interns: &Interns) -> BTreeSet<ValueId> {
    let types = &interns.types;
    let mut out = BTreeSet::new();
    let mut use_counts = vec![0usize; func.values.len()];
    for block in &func.blocks {
        block.term.for_each_use(|u| use_counts[u.0 as usize] += 1);
        for op in block.all_ops() {
            if matches!(
                op.kind,
                OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                }
            ) {
                continue;
            }
            op.kind.for_each_use(|u| use_counts[u.0 as usize] += 1);
        }
    }
    let single_consumer = |v: ValueId| -> Option<&Op> {
        if use_counts[v.0 as usize] != 1 {
            return None;
        }
        for block in &func.blocks {
            for op in block.all_ops() {
                if matches!(
                    op.kind,
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
                ) {
                    continue;
                }
                let mut uses = false;
                op.kind.for_each_use(|u| {
                    if u == v {
                        uses = true;
                    }
                });
                if uses {
                    return Some(op);
                }
            }
        }
        None
    };

    for block in &func.blocks {
        for op in block.all_ops() {
            let (
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Transmute,
                    v,
                    from,
                    to,
                },
                Some(res),
            ) = (&op.kind, op.result)
            else {
                continue;
            };
            // Pattern A: `*const str -> *const u8 -> [Offset] -> SliceView -> *const str -> &str`.
            let from_const_str_raw = matches!(
                value::kind(types, *from),
                Some(TypeKind::RawPointer {
                    pointee,
                    mutable: false,
                }) if value::is_str(types, *pointee)
            );
            let to_const_u8_raw = matches!(
                value::kind(types, *to),
                Some(TypeKind::RawPointer {
                    pointee,
                    mutable: false,
                }) if value::is_u8(types, types.peeled(*pointee))
            );
            if from_const_str_raw && to_const_u8_raw {
                let mut cur = res;
                let mut saw_offset = false;
                let mut slice_v = None;
                for _ in 0..4 {
                    let Some(uop) = single_consumer(cur) else {
                        break;
                    };
                    match &uop.kind {
                        OpKind::Copy(s) | OpKind::Move(s) if *s == cur => {
                            let Some(next) = uop.result else { break };
                            cur = next;
                        }
                        OpKind::Binary {
                            op: BinaryOp::Offset,
                            l,
                            ..
                        } if *l == cur && !saw_offset => {
                            saw_offset = true;
                            let Some(next) = uop.result else { break };
                            cur = next;
                        }
                        OpKind::SliceView { ptr, .. } if *ptr == cur => {
                            slice_v = uop.result;
                            break;
                        }
                        _ => break,
                    }
                }
                if let Some(sv) = slice_v {
                    if let Some(cast_back_op) = single_consumer(sv) {
                        if let (
                            OpKind::Cast {
                                kind: CastKind::PtrToPtr | CastKind::Transmute,
                                v: cb_src,
                                from: cb_from,
                                to: cb_to,
                            },
                            Some(cb_res),
                        ) = (&cast_back_op.kind, cast_back_op.result)
                        {
                            let cb_from_u8_slice = matches!(
                                value::kind(types, *cb_from),
                                Some(TypeKind::RawPointer {
                                    pointee,
                                    mutable: false,
                                }) if matches!(
                                    value::kind(types, types.peeled(*pointee)),
                                    Some(TypeKind::Slice(e)) if value::is_u8(types, types.peeled(*e))
                                )
                            );
                            let cb_to_const_str = matches!(
                                value::kind(types, *cb_to),
                                Some(TypeKind::RawPointer {
                                    pointee,
                                    mutable: false,
                                }) if value::is_str(types, *pointee)
                            );
                            if *cb_src == sv
                                && cb_from_u8_slice
                                && cb_to_const_str
                                && single_consumer(cb_res).is_some_and(|bop| {
                                    matches!(
                                        &bop.kind,
                                        OpKind::BorrowView {
                                            root: Root::Value(rv),
                                            path,
                                            mutable: false,
                                        } if *rv == cb_res && matches!(path.as_slice(), [Proj::Deref])
                                    )
                                })
                            {
                                out.insert(res);
                                out.insert(cb_res);
                            }
                        }
                    }
                }
            }
            // Pattern B: `*mut [u8] -> *mut str` whose sole use is `BorrowView(&*ptr)` -> `&str`
            // -> single-use `&str -> &[u8]` -> `PtrMetadata` (e.g. `char::encode_utf8` length
            // inside `CharSearcher::new`, where `str_hybrid.rs` folds `str_len(fstr_out(s))` -> `s.$l`).
            let from_mut_u8_slice = matches!(
                value::kind(types, *from),
                Some(TypeKind::RawPointer {
                    pointee,
                    mutable: true,
                }) if matches!(
                    value::kind(types, types.peeled(*pointee)),
                    Some(TypeKind::Slice(e)) if value::is_u8(types, types.peeled(*e))
                )
            );
            let to_mut_str = matches!(
                value::kind(types, *to),
                Some(TypeKind::RawPointer {
                    pointee,
                    mutable: true,
                }) if value::is_str(types, *pointee)
            );
            if from_mut_u8_slice && to_mut_str {
                let _ = v;
                if let Some(Op {
                    kind:
                        OpKind::BorrowView {
                            root: Root::Value(rv),
                            path,
                            mutable: false,
                        },
                    result: Some(str_ref_v),
                    ..
                }) = single_consumer(res)
                {
                    if *rv == res && matches!(path.as_slice(), [Proj::Deref]) {
                        if let Some(Op {
                            kind:
                                OpKind::Cast {
                                    kind: CastKind::Transmute | CastKind::PtrToPtr,
                                    v: ssrc,
                                    from: sfrom,
                                    to: sto,
                                },
                            result: Some(bytes_ref_v),
                            ..
                        }) = single_consumer(*str_ref_v)
                        {
                            if *ssrc == *str_ref_v
                                && is_unpeeled_const_str_ref(types, *sfrom)
                                && is_unpeeled_const_u8_slice_ref(types, *sto)
                                && is_single_use_str_is_empty_cast(
                                    func,
                                    interns,
                                    *bytes_ref_v,
                                    *str_ref_v,
                                )
                            {
                                out.insert(res);
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

/// Whether `cast` converts a fresh raw allocator byte pointer (`GlobalAllocator` / `TypedAlloc` /
/// `TypedRealloc` / `BoxNew` / `__rust_alloc*` / `alloc` allocator closures) into a typed
/// non-byte sized pointer `*const/*mut T`, traversing non-entry SSA block parameters (phi nodes).
fn is_fresh_alloc_byte_ptr_cast(
    func: &Func,
    interns: &Interns,
    kind: CastKind,
    v: ValueId,
    from: TypeId,
    to: TypeId,
) -> bool {
    let types = &interns.types;
    if !matches!(kind, CastKind::PtrToPtr | CastKind::Transmute)
        || types.crosses_transparent_union(from)
        || types.crosses_transparent_union(to)
        || !is_u8_or_u8_slice_pointee(types, from)
    {
        return false;
    }
    let Some(tp) = value::pointee_of(types, to) else {
        return false;
    };
    let tp_peeled = types.peeled(tp);
    if !types.get(tp_peeled).is_some_and(|d| d.layout.is_sized())
        || types.byte_element(tp_peeled)
        || has_direct_str_pointee(types, to)
        || ty_contains_encode_utf16(types, interns, to)
        || ty_contains_str_chars_outside_encode_utf16(types, interns, to)
    {
        return false;
    }
    let mut worklist = vec![v];
    let mut seen = BTreeSet::from([v]);
    while let Some(cur) = worklist.pop() {
        if seen.len() > 32 {
            return false;
        }
        if let Some(def) = find_def_op(func, cur) {
            match &def.kind {
                OpKind::Copy(src) | OpKind::Move(src) if *src != cur => {
                    if seen.insert(*src) {
                        worklist.push(*src);
                    }
                }
                OpKind::Cast {
                    kind: ckind,
                    v: src,
                    from: cfrom,
                    ..
                } if *src != cur
                    && (matches!(ckind, CastKind::Subtype)
                        || (matches!(ckind, CastKind::PtrToPtr | CastKind::Transmute)
                            && is_u8_or_u8_slice_pointee(types, *cfrom))) =>
                {
                    if seen.insert(*src) {
                        worklist.push(*src);
                    }
                }
                OpKind::Aggregate {
                    ty,
                    variant: 0,
                    active_field: None,
                    fields,
                } if !types.crosses_transparent_union(*ty) => {
                    let non_zst: Vec<ValueId> = fields
                        .iter()
                        .copied()
                        .filter(|&fv| !types.is_zst(func.values[fv].ty))
                        .collect();
                    let [inner] = non_zst.as_slice() else {
                        return false;
                    };
                    if *inner == cur || !is_u8_or_u8_slice_pointee(types, func.values[*inner].ty) {
                        return false;
                    }
                    if seen.insert(*inner) {
                        worklist.push(*inner);
                    }
                }
                OpKind::Field { base, .. } if *base != cur => {
                    if seen.insert(*base) {
                        worklist.push(*base);
                    }
                }
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } if matches!(
                    semantic,
                    CallSemantic::GlobalAllocator
                        | CallSemantic::Standard(
                            StandardOperation::TypedAlloc
                                | StandardOperation::TypedRealloc
                                | StandardOperation::BoxNew
                        )
                ) || is_stdlib_fresh_alloc_call(callee, args, def.result, func, interns) => {}
                _ => return false,
            }
        } else if let Some((bb, pi)) = find_block_param(func, cur) {
            if bb == RBlockId::new(0) {
                return false;
            }
            let mut incoming = Vec::new();
            for pred in &func.blocks {
                pred.term.for_each_target(|t| {
                    if t.block == bb {
                        if let Some(&arg) = t.args.get(pi) {
                            incoming.push(arg);
                        }
                    }
                });
            }
            if incoming.is_empty() {
                return false;
            }
            for arg in incoming {
                if seen.insert(arg) {
                    worklist.push(arg);
                }
            }
        } else {
            return false;
        }
    }
    true
}

fn is_core_clone_to_uninit_name(name: &str) -> bool {
    let stem = strip_mires_hash_suffix(name);
    if stem == "core$clone$CloneToUninit$clone_to_uninit" {
        return true;
    }
    stem.strip_prefix("core$clone$impl_")
        .and_then(|s| s.strip_suffix("_clone_to_uninit"))
        .is_some_and(|mid| !mid.is_empty() && mid.bytes().all(|b| b.is_ascii_digit()))
}

fn traces_to_entry_param(func: &Func, mut v: ValueId, target_param: ValueId) -> bool {
    for _ in 0..8 {
        if v == target_param {
            return true;
        }
        let Some(def) = find_def_op(func, v) else {
            return false;
        };
        match &def.kind {
            OpKind::Copy(src)
            | OpKind::Move(src)
            | OpKind::Cast {
                kind: CastKind::Subtype,
                v: src,
                ..
            } if *src != v => v = *src,
            _ => return false,
        }
    }
    false
}

/// Whether `cast` is the `dst.cast::<Self>()` (`*mut u8 -> *mut T`) write-target cast inside
/// authenticated `core::clone::CloneToUninit::clone_to_uninit(&self, dst: *mut u8)` for a sized
/// non-byte `T` where `dst` is never read or byte-inspected.
fn is_stdlib_clone_to_uninit_dst_cast(
    func: &Func,
    interns: &Interns,
    item_index: &ItemIndex,
    kind: CastKind,
    v: ValueId,
    from: TypeId,
    to: TypeId,
) -> bool {
    let types = &interns.types;
    if kind != CastKind::PtrToPtr
        || types.crosses_transparent_union(from)
        || types.crosses_transparent_union(to)
        || func.sig.arguments.len() != 2
        || !types.is_zst(func.sig.result)
    {
        return false;
    }
    let Some(entry) = item_index.get(&func.item) else {
        return false;
    };
    if !entry.is_core || !is_core_clone_to_uninit_name(&entry.name) {
        return false;
    }
    let Some(entry_blk) = func.blocks.get(RBlockId::new(0)) else {
        return false;
    };
    if entry_blk.params.len() < 2 {
        return false;
    }
    let dst_param = entry_blk.params[1];
    let self_ref_ty = func.sig.arguments[0];
    let dst_ty = func.sig.arguments[1];
    let Some(TypeKind::Reference {
        pointee: self_pointee,
        mutable: false,
    }) = types.get(types.peeled(self_ref_ty)).map(|d| &d.kind)
    else {
        return false;
    };
    let Some(TypeKind::RawPointer {
        pointee: dst_pointee,
        mutable: true,
    }) = types.get(types.peeled(dst_ty)).map(|d| &d.kind)
    else {
        return false;
    };
    let Some(TypeKind::RawPointer {
        pointee: from_pointee,
        mutable: true,
    }) = types.get(types.peeled(from)).map(|d| &d.kind)
    else {
        return false;
    };
    let Some(TypeKind::RawPointer {
        pointee: to_pointee,
        mutable: true,
    }) = types.get(types.peeled(to)).map(|d| &d.kind)
    else {
        return false;
    };
    let self_peeled = types.peeled(*self_pointee);
    let to_peeled = types.peeled(*to_pointee);
    if !value::is_u8(types, types.peeled(*dst_pointee))
        || !value::is_u8(types, types.peeled(*from_pointee))
        || self_peeled != to_peeled
        || !types.get(to_peeled).is_some_and(|d| d.layout.is_sized())
        || types.byte_element(to_peeled)
        || has_direct_str_pointee(types, to)
        || ty_contains_encode_utf16(types, interns, to)
        || ty_contains_str_chars_outside_encode_utf16(types, interns, to)
        || !traces_to_entry_param(func, v, dst_param)
    {
        return false;
    }
    // Verify `dst_param` (and any `Copy`/`Move`/`Subtype` alias) is ONLY consumed by `*mut u8 ->
    // *mut Self` `PtrToPtr` casts (never loaded, byte-indexed, or leaked as `*mut u8`).
    let mut worklist = vec![dst_param];
    let mut seen = BTreeSet::from([dst_param]);
    while let Some(cur) = worklist.pop() {
        for block in func.blocks.iter() {
            for op in block.all_ops() {
                let mut uses_cur = false;
                op.kind.for_each_use(|u| {
                    if u == cur {
                        uses_cur = true;
                    }
                });
                if !uses_cur {
                    continue;
                }
                match &op.kind {
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    OpKind::Copy(src)
                    | OpKind::Move(src)
                    | OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: src,
                        ..
                    } if *src == cur => {
                        if let Some(res) = op.result {
                            if seen.insert(res) {
                                worklist.push(res);
                            }
                        }
                    }
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: src,
                        from: cfrom,
                        to: cto,
                        ..
                    } if *src == cur
                        && !types.crosses_transparent_union(*cfrom)
                        && !types.crosses_transparent_union(*cto)
                        && matches!(
                            types.get(types.peeled(*cto)).map(|d| &d.kind),
                            Some(TypeKind::RawPointer {
                                pointee: cp,
                                mutable: true,
                            }) if types.peeled(*cp) == self_peeled
                        ) => {}
                    _ => return false,
                }
            }
            let mut term_uses_cur = false;
            block.term.for_each_use(|u| {
                if u == cur {
                    term_uses_cur = true;
                }
            });
            if term_uses_cur {
                return false;
            }
        }
    }
    true
}

/// Exempt casts, diverging `panic_fmt` call sites, and `Bytes`-seeded formatters proven safe
/// inside `div_blocks` (both zero-arg `Arguments::from_str(const_str)` and formatted `panic_fmt`
/// whose non-string or strictly block-local `&str` cells are bridged at lowering time).
struct DivConstPanicFmtOps {
    exempt_cast_results: BTreeSet<ValueId>,
    exempt_panic_calls: BTreeSet<(RBlockId, usize)>,
    bytes_seed_formatters: BTreeSet<JsName>,
}

struct FormattedPanicFmtMatch {
    exempt_casts: Vec<ValueId>,
    str_cells: BTreeSet<CellId>,
    bytes_seed_formatters: BTreeSet<JsName>,
}

fn build_value_use_counts(func: &Func) -> Vec<usize> {
    let mut use_counts = vec![0usize; func.values.len()];
    for block in &func.blocks {
        block.term.for_each_use(|u| use_counts[u.0 as usize] += 1);
        for op in block.all_ops() {
            if matches!(
                op.kind,
                OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                }
            ) {
                continue;
            }
            op.kind.for_each_use(|u| use_counts[u.0 as usize] += 1);
        }
    }
    use_counts
}

fn peel_single_use_copies_with_counts(
    func: &Func,
    use_counts: &[usize],
    mut v: ValueId,
) -> Option<ValueId> {
    for _ in 0..8 {
        if use_counts[v.0 as usize] != 1 {
            return None;
        }
        let def = find_def_op(func, v)?;
        match &def.kind {
            OpKind::Copy(src)
            | OpKind::Move(src)
            | OpKind::Cast {
                kind: CastKind::Subtype,
                v: src,
                ..
            } if *src != v => v = *src,
            _ => return Some(v),
        }
    }
    None
}

/// Matches a diverging formatted `core::panicking::panic_fmt` / `panic_nounwind_fmt` call at
/// `(bb, oi)` whose `Arguments` holds a constant byte-array template and a local `[Argument; N]`
/// (`1 <= N <= 8`) of non-string values and/or strictly block-local boxed `&str` cells formatted
/// by `core` `FnDef` formatters.
#[expect(
    clippy::too_many_lines,
    reason = "fail-closed structural verifier for formatted diverging panic_fmt Arguments"
)]
fn match_div_formatted_panic_fmt_call(
    func: &Func,
    interns: &Interns,
    item_index: Option<&ItemIndex>,
    use_counts: &[usize],
    bb: RBlockId,
    oi: usize,
    op: &Op,
) -> Option<FormattedPanicFmtMatch> {
    let types = &interns.types;
    let OpKind::Call {
        callee: RCallee::Direct {
            item: cid,
            link_name,
        },
        args,
        track_caller,
        semantic: CallSemantic::Ordinary,
    } = &op.kind
    else {
        return None;
    };
    if args.len() != 1
        || !item_index.is_none_or(|idx| idx.get(cid).is_some_and(|e| e.is_core))
        || !interns
            .str(*link_name)
            .is_some_and(is_core_panic_fmt_link_name)
    {
        return None;
    }
    if op.result.is_some_and(|r| {
        !matches!(
            types.get(types.peeled(func.values[r].ty)).map(|d| &d.kind),
            Some(TypeKind::Never)
        )
    }) {
        return None;
    }
    let formatted_loc_ok = match track_caller {
        CallerLocation::NotTracked => true,
        CallerLocation::None => !func.sig.abi.caller_location,
        CallerLocation::Forward => false,
        CallerLocation::Site(fact_id) => interns
            .source_fact(*fact_id)
            .and_then(|f| interns.str(f.file))
            .is_some_and(str::is_ascii),
    };
    if !formatted_loc_ok {
        return None;
    }
    let args_agg_v = peel_single_use_copies_with_counts(func, use_counts, args[0])?;
    let Op {
        kind:
            OpKind::Aggregate {
                variant: 0,
                active_field: None,
                fields,
                ..
            },
        ..
    } = find_def_op(func, args_agg_v)?
    else {
        return None;
    };
    let non_zst: Vec<ValueId> = fields
        .iter()
        .copied()
        .filter(|&fv| !types.is_zst(func.values[fv].ty))
        .collect();
    let [f0, f1] = non_zst.as_slice() else {
        return None;
    };

    let try_match_pair = |template_in: ValueId,
                          args_ptr_in: ValueId|
     -> Option<FormattedPanicFmtMatch> {
        let mut exempt_casts = Vec::new();
        let mut str_cells = BTreeSet::new();
        let mut bytes_seed_formatters = BTreeSet::new();
        let mut matched_cell_borrows: BTreeMap<CellId, BTreeSet<ValueId>> = BTreeMap::new();

        // 1. Verify `template` casts a constant `&[u8; K]` (or `&[u8]`) to `*const u8`.
        let mut tcur = template_in;
        let mut template_ok = false;
        for _ in 0..8 {
            let next_t = peel_single_use_copies_with_counts(func, use_counts, tcur)?;
            let tdef = find_def_op(func, next_t)?;
            match &tdef.kind {
                OpKind::Aggregate {
                    ty,
                    variant: 0,
                    active_field: None,
                    fields: tfields,
                } if !types.crosses_transparent_union(*ty) => {
                    let t_non_zst: Vec<ValueId> = tfields
                        .iter()
                        .copied()
                        .filter(|&fv| !types.is_zst(func.values[fv].ty))
                        .collect();
                    let [inner] = t_non_zst.as_slice() else {
                        break;
                    };
                    tcur = *inner;
                }
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Transmute,
                    v: src,
                    from,
                    to,
                } => {
                    let from_is_const_u8_arr = !types.crosses_transparent_union(*from)
                        && matches!(
                            value::kind(types, *from),
                            Some(TypeKind::Reference {
                                pointee,
                                mutable: false,
                            }) if matches!(
                                value::kind(types, types.peeled(*pointee)),
                                Some(TypeKind::Array { element, .. } | TypeKind::Slice(element))
                                    if value::is_u8(types, types.peeled(*element))
                            )
                        );
                    if from_is_const_u8_arr && is_unit_or_u8_pointee(types, *to) {
                        let mut scur = *src;
                        for _ in 0..4 {
                            match find_def_op(func, scur).map(|o| &o.kind) {
                                Some(
                                    OpKind::Copy(s)
                                    | OpKind::Move(s)
                                    | OpKind::Cast {
                                        kind: CastKind::Subtype,
                                        v: s,
                                        ..
                                    },
                                ) if *s != scur => scur = *s,
                                _ => break,
                            }
                        }
                        if matches!(
                            find_def_op(func, scur).map(|o| &o.kind),
                            Some(OpKind::Const(_))
                        ) {
                            exempt_casts.push(next_t);
                            template_ok = true;
                        }
                        break;
                    } else if is_unit_or_u8_pointee(types, *from)
                        && is_unit_or_u8_pointee(types, *to)
                    {
                        exempt_casts.push(next_t);
                        tcur = *src;
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }
        if !template_ok {
            return None;
        }

        // 2. Verify `args` casts `&[Argument; N]` (1 <= N <= 8) to `*const Argument`.
        let args_cast_v = peel_single_use_copies_with_counts(func, use_counts, args_ptr_in)?;
        let Op {
            kind:
                OpKind::Cast {
                    kind: CastKind::Transmute | CastKind::PtrToPtr,
                    v: arr_ref_raw,
                    from: afrom,
                    to: ato,
                },
            ..
        } = find_def_op(func, args_cast_v)?
        else {
            return None;
        };
        if types.crosses_transparent_union(*afrom) || types.crosses_transparent_union(*ato) {
            return None;
        }
        let (arr_elem_ty, arr_len) = match value::kind(types, *afrom) {
            Some(
                TypeKind::Reference {
                    pointee,
                    mutable: false,
                }
                | TypeKind::RawPointer {
                    pointee,
                    mutable: false,
                },
            ) => match value::kind(types, types.peeled(*pointee)) {
                Some(TypeKind::Array { element, length })
                    if (1..=8).contains(&(*length as usize)) =>
                {
                    Some((*element, *length as usize))
                }
                _ => None,
            },
            _ => None,
        }?;
        let to_is_elem_ptr = matches!(
            value::kind(types, *ato),
            Some(TypeKind::RawPointer {
                pointee,
                mutable: false,
            }) if types.peeled(*pointee) == types.peeled(arr_elem_ty)
        );
        if !to_is_elem_ptr {
            return None;
        }
        exempt_casts.push(args_cast_v);

        let arr_ref_v = peel_single_use_copies_with_counts(func, use_counts, *arr_ref_raw)?;
        let arr_v_raw = match &find_def_op(func, arr_ref_v)?.kind {
            OpKind::BorrowView {
                root: Root::Value(rv),
                path,
                mutable: false,
            }
            | OpKind::RawView {
                root: Root::Value(rv),
                path,
                mutable: false,
            } if path.is_empty() => *rv,
            _ => return None,
        };
        let arr_v = peel_single_use_copies_with_counts(func, use_counts, arr_v_raw)?;
        let Op {
            kind:
                OpKind::Aggregate {
                    variant: 0,
                    active_field: None,
                    fields: arr_elems,
                    ..
                },
            ..
        } = find_def_op(func, arr_v)?
        else {
            return None;
        };
        if arr_elems.len() != arr_len {
            return None;
        }

        // 3. Verify every `Argument` element in `[Argument; N]`.
        for &elem_raw in arr_elems {
            let mut cur = elem_raw;
            let inner_fields = loop {
                let next = peel_single_use_copies_with_counts(func, use_counts, cur)?;
                let Op {
                    kind:
                        OpKind::Aggregate {
                            ty,
                            active_field: None,
                            fields: ef,
                            ..
                        },
                    ..
                } = find_def_op(func, next)?
                else {
                    return None;
                };
                if types.crosses_transparent_union(*ty) {
                    return None;
                }
                let nz: Vec<ValueId> = ef
                    .iter()
                    .copied()
                    .filter(|&fv| !types.is_zst(func.values[fv].ty))
                    .collect();
                if nz.len() == 1 {
                    let only = nz[0];
                    let only_ty = func.values[only].ty;
                    if matches!(
                        value::kind(types, types.peeled(only_ty)),
                        Some(TypeKind::Adt { .. })
                    ) {
                        cur = only;
                        continue;
                    }
                    if !ty_carries_js_str(types, only_ty)
                        && !ty_contains_encode_utf16(types, interns, only_ty)
                        && !ty_contains_str_chars_outside_encode_utf16(types, interns, only_ty)
                    {
                        break Vec::new();
                    }
                    return None;
                }
                if nz.len() == 2 {
                    break nz;
                }
                return None;
            };
            if inner_fields.is_empty() {
                continue;
            }
            let [p0, p1] = inner_fields.as_slice() else {
                return None;
            };
            let is_fn_ptr_val = |vid: ValueId| {
                matches!(
                    value::kind(types, types.peeled(func.values[vid].ty)),
                    Some(TypeKind::FnPtr { .. })
                )
            };
            let (val_in, fmt_in) = if is_fn_ptr_val(*p1) && !is_fn_ptr_val(*p0) {
                (*p0, *p1)
            } else if is_fn_ptr_val(*p0) && !is_fn_ptr_val(*p1) {
                (*p1, *p0)
            } else {
                return None;
            };

            // 3a. Verify formatter traces to a `core` `FnDef` (`PointerCoercion` + optional
            //     `FnPtr` `Transmute`).
            let mut fcur = peel_single_use_copies_with_counts(func, use_counts, fmt_in)?;
            if let OpKind::Cast {
                kind: CastKind::Transmute,
                v: fp_src,
                from: fp_from,
                to: fp_to,
            } = &find_def_op(func, fcur)?.kind
            {
                if !matches!(
                    value::kind(types, types.peeled(*fp_from)),
                    Some(TypeKind::FnPtr { .. })
                ) || !matches!(
                    value::kind(types, types.peeled(*fp_to)),
                    Some(TypeKind::FnPtr { .. })
                ) {
                    return None;
                }
                exempt_casts.push(fcur);
                fcur = peel_single_use_copies_with_counts(func, use_counts, *fp_src)?;
            }
            let Op {
                kind:
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        from: fd_from,
                        ..
                    },
                ..
            } = find_def_op(func, fcur)?
            else {
                return None;
            };
            let Some(TypeKind::FnDef {
                instance: Some(fmt_ref),
                ..
            }) = value::kind(types, types.peeled(*fd_from))
            else {
                return None;
            };
            if fmt_ref.item == func.item
                || !item_index.is_none_or(|idx| idx.get(&fmt_ref.item).is_some_and(|e| e.is_core))
            {
                return None;
            }
            exempt_casts.push(fcur);

            // 3b. Verify value pointer traces to `*const T -> *const ()` where `T` is either
            //     non-string or `&str` in a strictly block-local boxed `Cell`.
            let mut vcur = val_in;
            let (val_cast_v, raw_v, raw_from) = loop {
                let next = peel_single_use_copies_with_counts(func, use_counts, vcur)?;
                match &find_def_op(func, next)?.kind {
                    OpKind::Aggregate {
                        ty,
                        variant: 0,
                        active_field: None,
                        fields: vf,
                    } if !types.crosses_transparent_union(*ty) => {
                        let nz: Vec<ValueId> = vf
                            .iter()
                            .copied()
                            .filter(|&fv| !types.is_zst(func.values[fv].ty))
                            .collect();
                        let [only] = nz.as_slice() else {
                            return None;
                        };
                        vcur = *only;
                    }
                    OpKind::Cast {
                        kind: CastKind::Transmute | CastKind::PtrToPtr,
                        v: rv,
                        from: rf,
                        to: rt,
                    } if is_unit_or_u8_pointee(types, *rt)
                        && !types.crosses_transparent_union(*rf) =>
                    {
                        break (next, *rv, *rf);
                    }
                    _ => return None,
                }
            };
            let pointee = value::pointee_of(types, raw_from)?;
            if !ty_carries_js_str(types, pointee)
                && !ty_contains_encode_utf16(types, interns, pointee)
                && !ty_contains_str_chars_outside_encode_utf16(types, interns, pointee)
            {
                exempt_casts.push(val_cast_v);
                continue;
            }
            if !is_unpeeled_const_str_ref(types, pointee) {
                return None;
            }
            let fmt_name = item_index
                .and_then(|idx| idx.get(&fmt_ref.item).map(|e| JsName::new(e.name.clone())))
                .or_else(|| {
                    interns
                        .str(fmt_ref.link_name)
                        .map(|s| JsName::new(s.to_owned()))
                })?;
            let raw_def_v = peel_single_use_copies_with_counts(func, use_counts, raw_v)?;
            let (cell_id, borrow_val_id) = match &find_def_op(func, raw_def_v)?.kind {
                OpKind::RawView {
                    root: Root::Cell(c),
                    path,
                    mutable: false,
                } if path.is_empty() => (*c, raw_def_v),
                OpKind::RawView {
                    root: Root::Value(ref_v),
                    path,
                    mutable: false,
                } if matches!(path.as_slice(), [Proj::Deref]) => {
                    let ref_def_v = peel_single_use_copies_with_counts(func, use_counts, *ref_v)?;
                    match &find_def_op(func, ref_def_v)?.kind {
                        OpKind::BorrowView {
                            root: Root::Cell(c),
                            path: bpath,
                            mutable: false,
                        } if bpath.is_empty() => (*c, ref_def_v),
                        _ => return None,
                    }
                }
                _ => return None,
            };
            let cell_def = func.cells.get(cell_id)?;
            if !cell_def.boxed || !is_unpeeled_const_str_ref(types, cell_def.ty) {
                return None;
            }
            exempt_casts.push(val_cast_v);
            str_cells.insert(cell_id);
            bytes_seed_formatters.insert(fmt_name);
            matched_cell_borrows
                .entry(cell_id)
                .or_default()
                .insert(borrow_val_id);
        }

        // 4. Verify every `&str` cell is strictly local to diverging block `bb` before `oi`,
        //    written exactly once, never loaded, and never borrowed outside this `panic_fmt`.
        for &cell_id in &str_cells {
            let allowed_borrows = matched_cell_borrows.get(&cell_id)?;
            let mut stores = 0usize;
            for (bi, blk) in func.blocks.iter().enumerate() {
                let cur_bb = RBlockId::new(bi);
                for (cur_oi, cur_op) in blk.all_ops().enumerate() {
                    match &cur_op.kind {
                        OpKind::CellAlloc(c) if *c == cell_id => {
                            if cur_bb != bb || cur_oi >= oi {
                                return None;
                            }
                        }
                        OpKind::CellStore { cell: c, .. } if *c == cell_id => {
                            if cur_bb != bb || cur_oi >= oi {
                                return None;
                            }
                            stores += 1;
                        }
                        OpKind::CellLoad(c) if *c == cell_id => return None,
                        OpKind::BorrowView {
                            root: Root::Cell(c),
                            path,
                            mutable,
                        }
                        | OpKind::RawView {
                            root: Root::Cell(c),
                            path,
                            mutable,
                        } if *c == cell_id => {
                            if cur_bb != bb
                                || cur_oi >= oi
                                || *mutable
                                || !path.is_empty()
                                || !cur_op.result.is_some_and(|r| allowed_borrows.contains(&r))
                            {
                                return None;
                            }
                        }
                        OpKind::Drop {
                            root: Root::Cell(c),
                            glue,
                            ..
                        } if *c == cell_id && (cur_bb != bb || !matches!(glue, DropGlue::None)) => {
                            return None;
                        }
                        _ => {}
                    }
                }
            }
            if stores != 1 {
                return None;
            }
        }

        Some(FormattedPanicFmtMatch {
            exempt_casts,
            str_cells,
            bytes_seed_formatters,
        })
    };

    try_match_pair(*f0, *f1).or_else(|| try_match_pair(*f1, *f0))
}

/// Returns the deduplicated set of strictly block-local boxed `&str` cells that must be converted
/// via `__rt.bstr_in` immediately before calling a diverging formatted `core::panicking::panic_fmt`
/// under `HostUtf16`. Returns `None` if `call_op` does not require `&str` cell bridging.
pub(crate) fn match_host_div_panic_fmt_for_call(
    func: &Func,
    interns: &Interns,
    item_index: Option<&ItemIndex>,
    call_op: &Op,
) -> Option<BTreeSet<CellId>> {
    let div_blocks = diverging_blocks(func);
    if div_blocks.is_empty() {
        return None;
    }
    let mut loc = None;
    'outer: for &bb in &div_blocks {
        for (oi, op) in func.blocks[bb].all_ops().enumerate() {
            if std::ptr::eq(op, call_op) {
                loc = Some((bb, oi));
                break 'outer;
            }
        }
    }
    let (bb, oi) = loc?;
    let use_counts = build_value_use_counts(func);
    let matched = match_div_formatted_panic_fmt_call(
        func,
        interns,
        item_index,
        &use_counts,
        bb,
        oi,
        call_op,
    )?;
    (!matched.str_cells.is_empty()).then_some(matched.str_cells)
}

#[expect(
    clippy::too_many_lines,
    reason = "fail-closed matcher for zero-arg Arguments::from_str and formatted diverging panic_fmt"
)]
fn collect_div_const_panic_fmt_ops(
    func: &Func,
    interns: &Interns,
    item_index: Option<&ItemIndex>,
    div_blocks: &BTreeSet<RBlockId>,
) -> DivConstPanicFmtOps {
    let mut out = DivConstPanicFmtOps {
        exempt_cast_results: BTreeSet::new(),
        exempt_panic_calls: BTreeSet::new(),
        bytes_seed_formatters: BTreeSet::new(),
    };
    if div_blocks.is_empty() {
        return out;
    }
    let types = &interns.types;
    let use_counts = build_value_use_counts(func);

    let peel_single_use_copies =
        |v: ValueId| peel_single_use_copies_with_counts(func, &use_counts, v);

    for &bb in div_blocks {
        let block = &func.blocks[bb];
        for (oi, op) in block.all_ops().enumerate() {
            if let Some(formatted) = match_div_formatted_panic_fmt_call(
                func,
                interns,
                item_index,
                &use_counts,
                bb,
                oi,
                op,
            ) {
                out.exempt_cast_results.extend(formatted.exempt_casts);
                out.exempt_panic_calls.insert((bb, oi));
                out.bytes_seed_formatters
                    .extend(formatted.bytes_seed_formatters);
                continue;
            }
            let OpKind::Call {
                callee:
                    RCallee::Direct {
                        item: cid,
                        link_name,
                    },
                args,
                track_caller,
                semantic: CallSemantic::Ordinary,
            } = &op.kind
            else {
                continue;
            };
            if args.len() != 1
                || !item_index.is_none_or(|idx| idx.get(cid).is_some_and(|e| e.is_core))
                || !interns
                    .str(*link_name)
                    .is_some_and(is_core_panic_fmt_link_name)
            {
                continue;
            }
            if op.result.is_some_and(|r| {
                !matches!(
                    types.get(types.peeled(func.values[r].ty)).map(|d| &d.kind),
                    Some(TypeKind::Never)
                )
            }) {
                continue;
            }
            let loc_ok = match track_caller {
                CallerLocation::NotTracked | CallerLocation::None | CallerLocation::Forward => true,
                CallerLocation::Site(fact_id) => interns
                    .source_fact(*fact_id)
                    .and_then(|f| interns.str(f.file))
                    .is_some_and(str::is_ascii),
            };
            if !loc_ok {
                continue;
            }
            let Some(args_agg_v) = peel_single_use_copies(args[0]) else {
                continue;
            };
            let Some(Op {
                kind:
                    OpKind::Aggregate {
                        variant: 0,
                        active_field: None,
                        fields,
                        ..
                    },
                ..
            }) = find_def_op(func, args_agg_v)
            else {
                continue;
            };
            let non_zst: Vec<ValueId> = fields
                .iter()
                .copied()
                .filter(|&fv| !types.is_zst(func.values[fv].ty))
                .collect();
            let [f0, f1] = non_zst.as_slice() else {
                continue;
            };

            let try_match_pair = |template_in: ValueId,
                                  args_ptr_in: ValueId|
             -> Option<Vec<ValueId>> {
                // 1. Verify `template` traces through single-use ops to `*const str -> *const u8`
                //    from a compile-time string literal `lit_text` (lowered to UTF-8 `BstrBytesConst`).
                let mut local_exempt = Vec::new();
                let mut tcur = template_in;
                let mut template_lit: Option<&str> = None;
                for _ in 0..8 {
                    let next_t = peel_single_use_copies(tcur)?;
                    let tdef = find_def_op(func, next_t)?;
                    match &tdef.kind {
                        OpKind::Aggregate {
                            ty,
                            variant: 0,
                            active_field: None,
                            fields: tfields,
                        } if !types.crosses_transparent_union(*ty) => {
                            let t_non_zst: Vec<ValueId> = tfields
                                .iter()
                                .copied()
                                .filter(|&fv| !types.is_zst(func.values[fv].ty))
                                .collect();
                            let [inner] = t_non_zst.as_slice() else {
                                break;
                            };
                            tcur = *inner;
                        }
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr | CastKind::Transmute,
                            v: src,
                            from,
                            to,
                        } => {
                            let from_is_const_str = matches!(
                                value::kind(types, *from),
                                Some(
                                    TypeKind::Reference {
                                        pointee,
                                        mutable: false,
                                    } | TypeKind::RawPointer {
                                        pointee,
                                        mutable: false,
                                    }
                                ) if value::is_str(types, *pointee)
                            );
                            if from_is_const_str
                                && !types.crosses_transparent_union(*from)
                                && is_unit_or_u8_pointee(types, *to)
                            {
                                let mut scur = *src;
                                for _ in 0..4 {
                                    match find_def_op(func, scur).map(|o| &o.kind) {
                                        Some(
                                            OpKind::Copy(s)
                                            | OpKind::Move(s)
                                            | OpKind::Cast {
                                                kind: CastKind::Subtype,
                                                v: s,
                                                ..
                                            },
                                        ) if *s != scur => scur = *s,
                                        Some(OpKind::RawView {
                                            root: Root::Value(rv),
                                            path,
                                            ..
                                        }) if matches!(path.as_slice(), [] | [Proj::Deref])
                                            && *rv != scur =>
                                        {
                                            scur = *rv;
                                        }
                                        _ => break,
                                    }
                                }
                                if let Some(lit) = const_utf8_str_in_func(func, interns, scur) {
                                    local_exempt.push(next_t);
                                    template_lit = Some(lit);
                                }
                                break;
                            } else if is_unit_or_u8_pointee(types, *from)
                                && is_unit_or_u8_pointee(types, *to)
                            {
                                local_exempt.push(next_t);
                                tcur = *src;
                            } else {
                                break;
                            }
                        }
                        _ => break,
                    }
                }
                let lit_text = template_lit?;

                // 2. Verify `args` traces through single-use ops to `u32 -> *const Argument` where the
                //    integer is provably odd `(lit_text.len() << 1) | 1` (zero format placeholders).
                let args_cast_v = peel_single_use_copies(args_ptr_in)?;
                let Op {
                    kind:
                        OpKind::Cast {
                            kind: CastKind::Transmute | CastKind::PointerWithExposedProvenance,
                            v: tagged_v,
                            from: args_from,
                            to: args_to,
                        },
                    ..
                } = find_def_op(func, args_cast_v)?
                else {
                    return None;
                };
                if types.int_info(types.peeled(*args_from)) != Some((false, 32))
                    || value::pointee_of(types, *args_to).is_none()
                {
                    return None;
                }
                let expected_tagged = u32::try_from(lit_text.len())
                    .ok()
                    .and_then(|n| n.checked_shl(1))
                    .map(|n| n | 1);
                let mut tagged_ok = expected_tagged.is_some()
                    && const_u32_in_func(func, *tagged_v) == expected_tagged;
                if !tagged_ok {
                    // Match `(PtrMetadata(Cast(&str -> &[u8], lit)) << 1) | 1` (or `+ 1`, including
                    // checked-arithmetic `.0` projections).
                    let peel_arith_val = |mut av: ValueId| -> ValueId {
                        for _ in 0..6 {
                            match find_def_op(func, av).map(|o| &o.kind) {
                                Some(
                                    OpKind::Copy(s)
                                    | OpKind::Move(s)
                                    | OpKind::Field {
                                        base: s,
                                        variant: None,
                                        field: 0,
                                    }
                                    | OpKind::Cast {
                                        kind: CastKind::Subtype | CastKind::IntToInt,
                                        v: s,
                                        ..
                                    },
                                ) if *s != av => av = *s,
                                _ => break,
                            }
                        }
                        av
                    };
                    let cur_tag = peel_arith_val(*tagged_v);
                    if let Some(Op {
                        kind:
                            OpKind::Binary {
                                op:
                                    BinaryOp::BitOr
                                    | BinaryOp::Add
                                    | BinaryOp::AddUnchecked
                                    | BinaryOp::AddWithOverflow,
                                l,
                                r,
                                ..
                            },
                        ..
                    }) = find_def_op(func, cur_tag)
                    {
                        let shl_cand = if const_u32_in_func(func, *r) == Some(1) {
                            Some(*l)
                        } else if const_u32_in_func(func, *l) == Some(1) {
                            Some(*r)
                        } else {
                            None
                        };
                        if let Some(shl_raw) = shl_cand {
                            let shl_v = peel_arith_val(shl_raw);
                            let len_cand = match find_def_op(func, shl_v).map(|o| &o.kind) {
                                Some(OpKind::Binary {
                                    op: BinaryOp::Shl | BinaryOp::ShlUnchecked,
                                    l: sl,
                                    r: sr,
                                    ..
                                }) if const_u32_in_func(func, *sr) == Some(1) => Some(*sl),
                                Some(OpKind::Binary {
                                    op:
                                        BinaryOp::Mul
                                        | BinaryOp::MulUnchecked
                                        | BinaryOp::MulWithOverflow,
                                    l: sl,
                                    r: sr,
                                    ..
                                }) if const_u32_in_func(func, *sr) == Some(2) => Some(*sl),
                                Some(OpKind::Binary {
                                    op:
                                        BinaryOp::Mul
                                        | BinaryOp::MulUnchecked
                                        | BinaryOp::MulWithOverflow,
                                    l: sl,
                                    r: sr,
                                    ..
                                }) if const_u32_in_func(func, *sl) == Some(2) => Some(*sr),
                                _ => None,
                            };
                            if let Some(len_raw) = len_cand {
                                let len_v = peel_arith_val(len_raw);
                                if let Some(Op {
                                    kind:
                                        OpKind::Unary {
                                            op: UnaryOp::PtrMetadata,
                                            v: meta_arg,
                                            ..
                                        },
                                    ..
                                }) = find_def_op(func, len_v)
                                {
                                    if let Some(bytes_v) = peel_single_use_copies(*meta_arg) {
                                        if let Some(Op {
                                            kind:
                                                OpKind::Cast {
                                                    kind: CastKind::Transmute | CastKind::PtrToPtr,
                                                    v: str_src,
                                                    from: bfrom,
                                                    to: bto,
                                                },
                                            ..
                                        }) = find_def_op(func, bytes_v)
                                        {
                                            if is_unpeeled_const_str_ref(types, *bfrom)
                                                && is_unpeeled_const_u8_slice_ref(types, *bto)
                                                && const_utf8_str_in_func(func, interns, *str_src)
                                                    == Some(lit_text)
                                            {
                                                local_exempt.push(bytes_v);
                                                tagged_ok = true;
                                            }
                                        } else if const_utf8_str_in_func(func, interns, bytes_v)
                                            == Some(lit_text)
                                        {
                                            tagged_ok = true;
                                        }
                                    }
                                } else if let Some(Op {
                                    kind:
                                        OpKind::Call {
                                            args: largs,
                                            semantic:
                                                CallSemantic::Standard(StandardOperation::StrLen),
                                            ..
                                        },
                                    ..
                                }) = find_def_op(func, len_v)
                                {
                                    if largs.len() == 1
                                        && const_utf8_str_in_func(func, interns, largs[0])
                                            == Some(lit_text)
                                    {
                                        tagged_ok = true;
                                    }
                                }
                            }
                        }
                    }
                }
                if !tagged_ok {
                    return None;
                }
                local_exempt.push(args_cast_v);
                Some(local_exempt)
            };

            let Some(local_exempt) = try_match_pair(*f0, *f1).or_else(|| try_match_pair(*f1, *f0))
            else {
                continue;
            };
            out.exempt_cast_results.extend(local_exempt);
            out.exempt_panic_calls.insert((bb, oi));
        }
    }
    out
}

/// Whether an intrinsic is wire-representation-agnostic for `HostUtf16` (never inspects UTF-8
/// byte contents or byte offsets of strings, and never touches `EncodeUtf16` or `Chars`).
fn is_host_safe_intrinsic(
    func: &Func,
    interns: &Interns,
    iname: &str,
    args: &[ValueId],
    result: Option<ValueId>,
) -> bool {
    let types = &interns.types;
    let touches_iter = args.iter().any(|&a| {
        let ty = func.values[a].ty;
        ty_contains_encode_utf16(types, interns, ty)
            || ty_contains_str_chars_outside_encode_utf16(types, interns, ty)
    }) || result.is_some_and(|r| {
        let ty = func.values[r].ty;
        ty_contains_encode_utf16(types, interns, ty)
            || ty_contains_str_chars_outside_encode_utf16(types, interns, ty)
    });
    if touches_iter {
        return false;
    }
    match iname {
        "needs_drop" | "size_of" | "align_of" | "min_align_of" | "align_of_val"
        | "min_align_of_val" => true,
        "size_of_val" => args.len() == 1 && !has_direct_str_pointee(types, func.values[args[0]].ty),
        "copy_nonoverlapping" | "copy" => {
            if args.len() != 3 {
                return false;
            }
            let t0 = func.values[args[0]].ty;
            let t1 = func.values[args[1]].ty;
            if types.crosses_transparent_union(t0) || types.crosses_transparent_union(t1) {
                return false;
            }
            let (Some(p0), Some(p1)) = (value::pointee_of(types, t0), value::pointee_of(types, t1))
            else {
                return false;
            };
            let pe0 = types.peeled(p0);
            let pe1 = types.peeled(p1);
            pe0 == pe1
                && !types.byte_element(pe0)
                && types.get(pe0).is_some_and(|d| d.layout.is_sized())
                && is_owned_string(types, p0) == is_owned_string(types, p1)
        }
        "typed_swap_nonoverlapping" => {
            if args.len() != 2 {
                return false;
            }
            let t0 = func.values[args[0]].ty;
            let t1 = func.values[args[1]].ty;
            if types.crosses_transparent_union(t0) || types.crosses_transparent_union(t1) {
                return false;
            }
            let (Some(p0), Some(p1)) = (value::pointee_of(types, t0), value::pointee_of(types, t1))
            else {
                return false;
            };
            let pe0 = types.peeled(p0);
            let pe1 = types.peeled(p1);
            pe0 == pe1
                && !types.byte_element(pe0)
                && types.get(pe0).is_some_and(|d| d.layout.is_sized())
                && is_owned_string(types, p0) == is_owned_string(types, p1)
        }
        "write_via_move" => {
            if args.len() != 2 {
                return false;
            }
            let dst_ty = func.values[args[0]].ty;
            let val_ty = func.values[args[1]].ty;
            if types.crosses_transparent_union(dst_ty) || types.crosses_transparent_union(val_ty) {
                return false;
            }
            let Some(p0) = value::pointee_of(types, dst_ty) else {
                return false;
            };
            let pe0 = types.peeled(p0);
            pe0 == types.peeled(val_ty)
                && !types.byte_element(pe0)
                && types.get(pe0).is_some_and(|d| d.layout.is_sized())
                && is_owned_string(types, p0) == is_owned_string(types, val_ty)
        }
        _ => false,
    }
}

/// Fast local check for whether `func` unconditionally requires `StrWireRepr::Bytes`, used by
/// post-repr inlining so `Bytes`-only parsers do not keep `HostUtf16`-only `str::chars`/`replace`
/// callees outlined when their fallback bodies will run directly.
#[expect(
    clippy::too_many_lines,
    reason = "exhaustive fast local check mirroring scan_op for post-repr inlining"
)]
pub(crate) fn func_locally_requires_bytes(func: &Func, interns: &Interns) -> bool {
    let types = &interns.types;
    // `#[inline(never)]` functions carrying `Chars` across their signature cannot be inlined away
    // into a `HostUtf16` caller, so fail closed immediately. Inlinable `Chars` iterator adapters
    // (either `#[inline]` / `#[inline(always)]` like `Filter::fold` / `Filter::size_hint`, or
    // non-`#[inline(never)]` wrappers such as `SpecFromIter::from_iter` that directly invoke
    // `StandardOperation::Chars*`) keep `CharsNext`/`CharsSizeHint` protected until they inline
    // into their caller; post-inline `FuncScanCx` still fails closed on any surviving `Chars`
    // signature or un-inlined call. `CharIndices` always computes UTF-8 byte offsets and
    // unconditionally requires `Bytes`.
    let calls_str_chars_op = !func.sig.abi.inline.is_never()
        && func.blocks.iter().any(|b| {
            b.all_ops().any(|op| {
                matches!(
                    op.kind,
                    OpKind::Call {
                        semantic: CallSemantic::Standard(std_op),
                        ..
                    } if is_str_chars_op(std_op)
                )
            })
        });
    let sig_chars_requires_bytes = !(func.sig.abi.inline.wants_inline() || calls_str_chars_op)
        && (ty_contains_str_chars_outside_encode_utf16(types, interns, func.sig.result)
            || func
                .sig
                .arguments
                .iter()
                .any(|&t| ty_contains_str_chars_outside_encode_utf16(types, interns, t)));
    if sig_chars_requires_bytes
        || ty_contains_str_char_indices(types, interns, func.sig.result)
        || func
            .sig
            .arguments
            .iter()
            .any(|&t| ty_contains_str_char_indices(types, interns, t))
        || func
            .values
            .iter()
            .any(|v| ty_contains_str_char_indices(types, interns, v.ty))
        || (ty_contains_encode_utf16(types, interns, func.sig.result)
            && !encode_utf16_sig_ty_is_abi_safe(types, interns, func.sig.result, true))
        || func.sig.arguments.iter().any(|&t| {
            ty_contains_encode_utf16(types, interns, t)
                && !encode_utf16_sig_ty_is_abi_safe(types, interns, t, true)
        })
    {
        return true;
    }
    let div_blocks = diverging_blocks(func);
    let div_const_panics = collect_div_const_panic_fmt_ops(func, interns, None, &div_blocks);
    let fused_str_joins = find_fused_str_joins(func, interns);
    let matched_encode_chars = collect_matched_encode_utf16_chars(func, interns);
    let roundtrip_erased_ptr_casts = collect_roundtrip_erased_ptr_casts(func, interns);
    let pure_str_subslice_casts = collect_pure_str_subslice_casts(func, interns);
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Cast {
                    kind, v, from, to, ..
                } => {
                    if op.result.is_some_and(|r| {
                        fused_str_joins.elided_sep_casts.contains_key(&r)
                            || div_const_panics.exempt_cast_results.contains(&r)
                            || roundtrip_erased_ptr_casts.contains(&r)
                            || pure_str_subslice_casts.contains(&r)
                    }) {
                        continue;
                    }
                    if matches!(kind, CastKind::Transmute | CastKind::PtrToPtr)
                        && is_unpeeled_const_str_ref(types, *from)
                        && is_unpeeled_const_u8_slice_ref(types, *to)
                        && op
                            .result
                            .is_some_and(|r| is_single_use_str_is_empty_cast(func, interns, r, *v))
                    {
                        continue;
                    }
                    if op.result.is_some_and(|r| {
                        is_thin_ptr_null_check_cast(func, interns, *kind, *from, *to, r)
                            || is_erased_alloc_or_meta_ptr_cast(func, interns, *kind, *from, *to, r)
                            || is_dyn_addr_eq_unit_cast(func, interns, *kind, *from, *to, r)
                    }) || is_dangling_int_to_thin_ptr_cast(func, interns, *kind, *v, *from, *to)
                        || is_fresh_alloc_byte_ptr_cast(func, interns, *kind, *v, *from, *to)
                        || classify_dyn_downcast_ptr_cast(types, interns, *kind, *from, *to)
                            .is_some()
                    {
                        continue;
                    }
                    if cast_requires_bytes(types, *kind, *from, *to)
                        || (!matches!(kind, CastKind::Subtype)
                            && (ty_contains_encode_utf16(types, interns, *from)
                                || ty_contains_encode_utf16(types, interns, *to)
                                || ty_contains_str_chars_outside_encode_utf16(
                                    types, interns, *from,
                                )
                                || ty_contains_str_chars_outside_encode_utf16(types, interns, *to)))
                    {
                        return true;
                    }
                }
                OpKind::Aggregate {
                    ty,
                    variant,
                    active_field,
                    fields,
                } => {
                    if is_encode_utf16_ty(types, interns, *ty) {
                        if crate::analysis::utf16_str::match_encode_utf16_wrapper_aggregate(
                            func,
                            types,
                            interns,
                            *ty,
                            *variant,
                            *active_field,
                            fields,
                        )
                        .is_none()
                            && crate::analysis::utf16_str::match_func_str_encode_utf16_aggregate(
                                func, interns, *ty, *variant, fields,
                            )
                            .is_none()
                        {
                            return true;
                        }
                    } else if is_str_chars_ty(types, interns, *ty) {
                        if !op.result.is_some_and(|r| matched_encode_chars.contains(&r))
                            && match_fresh_str_chars_aggregate(
                                func,
                                interns,
                                *ty,
                                *variant,
                                *active_field,
                                fields,
                            )
                            .is_none()
                        {
                            return true;
                        }
                    } else if aggregate_touches_owned_string_internals(
                        func,
                        types,
                        *ty,
                        *variant,
                        *active_field,
                        fields,
                    ) {
                        return true;
                    }
                }
                OpKind::Field {
                    base,
                    variant,
                    field,
                } => {
                    let base_ty = func.values[*base].ty;
                    if field_access_touches_owned_string_internals(
                        types,
                        base_ty,
                        *variant,
                        *field,
                        op.result.map(|r| func.values[r].ty),
                    ) || is_str_chars_ty(types, interns, base_ty)
                        || (is_encode_utf16_ty(types, interns, base_ty)
                            && crate::analysis::utf16_str::classify_encode_utf16_wrapper_field(
                                types, interns, base_ty, *variant, *field,
                            )
                            .is_none())
                    {
                        return true;
                    }
                }
                OpKind::SetField {
                    base,
                    variant,
                    field,
                    v,
                } => {
                    let base_ty = func.values[*base].ty;
                    if field_access_touches_owned_string_internals(
                        types,
                        base_ty,
                        *variant,
                        *field,
                        Some(func.values[*v].ty),
                    ) || is_str_chars_ty(types, interns, base_ty)
                        || (is_encode_utf16_ty(types, interns, base_ty)
                            && !matches!(
                                crate::analysis::utf16_str::classify_encode_utf16_wrapper_field(
                                    types, interns, base_ty, *variant, *field,
                                ),
                                Some(
                                    crate::analysis::utf16_str::EncodeUtf16WrapperFieldKind::SiblingZst(
                                        _
                                    )
                                )
                            ))
                    {
                        return true;
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(base),
                    path,
                    ..
                } => {
                    let base_ty = func.values[*base].ty;
                    if op.result.is_some_and(|r| {
                        is_str_chars_ty(types, interns, func.values[r].ty)
                            && !is_safe_str_chars_borrow(func, types, interns, base_ty, path, r)
                    }) {
                        return true;
                    }
                    if proj_path_enters_owned_string_internals(types, base_ty, path)
                        || (!path.is_empty()
                            && (is_encode_utf16_ty(types, interns, base_ty)
                                || is_str_chars_ty(types, interns, base_ty))
                            && !is_pure_encode_utf16_reborrow(types, interns, base_ty, path)
                            && !op.result.is_some_and(|r| {
                                is_str_chars_ty(types, interns, func.values[r].ty)
                                    && is_safe_str_chars_borrow(
                                        func, types, interns, base_ty, path, r,
                                    )
                            }))
                    {
                        return true;
                    }
                }
                OpKind::RawView {
                    root: Root::Value(base),
                    path,
                    ..
                } => {
                    let base_ty = func.values[*base].ty;
                    if proj_path_enters_owned_string_internals(types, base_ty, path)
                        || is_encode_utf16_ty(types, interns, base_ty)
                        || is_str_chars_ty(types, interns, base_ty)
                    {
                        return true;
                    }
                }
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path,
                    ..
                } => {
                    let cell_ty = func.cells[*cell].ty;
                    if op.result.is_some_and(|r| {
                        is_str_chars_ty(types, interns, func.values[r].ty)
                            && !is_safe_str_chars_borrow(func, types, interns, cell_ty, path, r)
                    }) {
                        return true;
                    }
                    if proj_path_enters_owned_string_internals(types, cell_ty, path)
                        || (!path.is_empty()
                            && (is_encode_utf16_ty(types, interns, cell_ty)
                                || is_str_chars_ty(types, interns, cell_ty))
                            && !is_pure_encode_utf16_reborrow(types, interns, cell_ty, path)
                            && !op.result.is_some_and(|r| {
                                is_str_chars_ty(types, interns, func.values[r].ty)
                                    && is_safe_str_chars_borrow(
                                        func, types, interns, cell_ty, path, r,
                                    )
                            }))
                    {
                        return true;
                    }
                }
                OpKind::RawView {
                    root: Root::Cell(cell),
                    path,
                    ..
                } => {
                    let cell_ty = func.cells[*cell].ty;
                    if proj_path_enters_owned_string_internals(types, cell_ty, path)
                        || is_encode_utf16_ty(types, interns, cell_ty)
                        || is_str_chars_ty(types, interns, cell_ty)
                    {
                        return true;
                    }
                }
                OpKind::Call {
                    args,
                    semantic: CallSemantic::Standard(std_op),
                    ..
                } if std_op_requires_bytes(*std_op, args, op.result, func, interns) => {
                    if op
                        .result
                        .is_some_and(|r| fused_str_joins.from_vec_calls.contains_key(&r))
                    {
                        continue;
                    }
                    return true;
                }
                _ => {}
            }
        }
    }
    false
}

/// Whether a function touches string-carrying types (making the invalid `has_real_str &&
/// !touches_str` state unrepresentable).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum StrPresence {
    #[default]
    None,
    ErasedOnly,
    RealStr,
}

impl StrPresence {
    fn mark_erased(&mut self) {
        if *self == Self::None {
            *self = Self::ErasedOnly;
        }
    }

    fn mark_real(&mut self) {
        *self = Self::RealStr;
    }

    fn touches_str(self) -> bool {
        self != Self::None
    }

    fn has_real_str(self) -> bool {
        self == Self::RealStr
    }
}

struct FuncScan {
    requires_bytes: bool,
    req_reasons: Vec<String>,
    has_host_win: bool,
    str_presence: StrPresence,
    /// Direct calls `(callee_name, hotness)`.
    direct_calls: Vec<(JsName, CallHotness)>,
    /// Functions invoked indirectly through `HostPayload::helpers()`, `OpKind::Host` closures /
    /// coroutines (`try_catch`, `JsFn`, `future_to_promise`, `host_spawn`), or non-direct
    /// `item.refs` that share closure/coroutine representations and cannot be bridged by `$h2b`.
    coupled_items: BTreeSet<JsName>,
    /// String-carrying `repr_bodies` (`NativeBody`) callees called by this function.
    str_repr_callees: BTreeSet<JsName>,
    /// String-carrying nominal ADT `TypeId`s appearing in `repr_bodies` signatures or
    /// `OpKind::NativeMap` (e.g. `HashMap<String, V>`, `BTreeMap<String, V>`, `Rc<str>`), so
    /// callers of different methods on the same container share one consistent wire representation.
    str_repr_types: BTreeSet<TypeId>,
    /// String-carrying `TypeId`s transferred across `OpaqueToJs`/`OpaqueFromJs`/`RawToJs`/
    /// `RawFromJs`, coupled independently of `str_repr_types` so container ADTs never collide with
    /// unrelated opaque callbacks.
    opaque_transfer_types: BTreeSet<TypeId>,
    /// Direct callees referenced via unconditionally-intercepted `CallSemantic::Host` calls whose
    /// Rust stub bodies are never entered when no non-host reference exists.
    host_intercepted_callees: BTreeSet<JsName>,
    /// Function-pointer targets `(fn_name, normalized_fn_ptr_sig_key)` with string-carrying
    /// signatures referenced in constants/casts.
    str_fn_ptrs: BTreeMap<JsName, BTreeSet<Option<FnPtrSigKey>>>,
    /// Normalized `fn(...)` signature keys taken, transmuted, or called indirectly in this
    /// function (`None` = wildcard fail-closed).
    str_fn_ptr_sigs: BTreeSet<Option<FnPtrSigKey>>,
    /// Referenced statics that carry `str`/`String`.
    str_statics: BTreeSet<JsName>,
    /// Trait-object principals invoked via unresolved/`#[track_caller]` `RCallee::Virtual`.
    virtual_principals: BTreeSet<Option<DefinitionId>>,
    /// Per-slot signature-keyed `RCallee::Virtual` calls (`slot >= 3`) separating disjoint
    /// monomorphizations of generic traits (e.g. `dyn Fn(&PanicHookInfo)` vs `dyn Fn(&str, ...) -> f64`).
    virtual_slot_calls: BTreeSet<VirtualSlotSig>,
    /// Coarse trait-object principals unsized from unresolved concrete types or principal-less vtables.
    str_unsize_principals: BTreeSet<Option<DefinitionId>>,
    /// Concrete `(principal, peeled_concrete_ty)` trait-object unsizings / vtable references.
    str_concrete_unsizes: BTreeSet<(DefinitionId, TypeId)>,
    /// Trait-object principals dropped via `DropGlue::Dynamic` or `RCallee::Virtual { slot: 0 }`.
    dyn_drop_principals: BTreeSet<Option<DefinitionId>>,
    /// Trait-object supertrait upcasts `(sub_principal, super_principal)`.
    dyn_upcasts: Vec<(Option<DefinitionId>, Option<DefinitionId>)>,
    /// `core` formatter `FnDef`s referenced inside diverging formatted `&str` `panic_fmt` calls;
    /// seeded into `bytes_items` so the formatter is guaranteed to expect `Bytes` strings matching
    /// the `__rt.bstr_in` conversion emitted at the panic call site.
    div_panic_bytes_formatters: BTreeSet<JsName>,
}

/// Whether `item` is `core::ptr::drop_in_place::<String>`, which
/// `lower::js::function::try_lower_noop_drop_glue` unconditionally lowers to an empty
/// `function($p0) {}` whenever `native_string_enabled` is true (hence 100% invariant between
/// `Bytes` and `HostUtf16`).
fn is_noop_native_string_drop_glue(item: &LinkItem) -> bool {
    let Some(BodySemantic::DropGlue { ty, .. }) = item.jir.semantic() else {
        return false;
    };
    let Some(interns) = item.jir.interns() else {
        return false;
    };
    interns
        .types
        .get(ty)
        .is_some_and(|d| d.candidate() == RepresentationCandidate::String)
}

fn sig_carries_js_str(item: &LinkItem) -> bool {
    item.jir
        .fn_signature()
        .zip(item.jir.interns())
        .is_some_and(|(sig, ci)| {
            ty_carries_js_str(&ci.types, sig.result)
                || ty_contains_encode_utf16(&ci.types, ci, sig.result)
                || sig.arguments.iter().any(|&a| {
                    ty_carries_js_str(&ci.types, a) || ty_contains_encode_utf16(&ci.types, ci, a)
                })
        })
}

impl FuncScan {
    fn mark_requires_bytes(&mut self, reason: impl FnOnce() -> String) {
        self.requires_bytes = true;
        if host_str_debug_verbose() && self.req_reasons.len() < 4 {
            self.req_reasons.push(reason());
        }
    }
}

fn describe_ty(types: &TypeTable, ty: TypeId) -> String {
    let p = types.peeled(ty);
    match types.get(p).map(|d| (&d.kind, d.candidate())) {
        Some((TypeKind::Adt { args, .. }, cand)) => {
            format!("Adt({},cand={:?},args={})", p.0, cand, args.len())
        }
        Some((TypeKind::Reference { pointee, mutable }, _)) => format!(
            "&{}{}",
            if *mutable { "mut " } else { "" },
            describe_ty(types, *pointee)
        ),
        Some((TypeKind::RawPointer { pointee, mutable }, _)) => format!(
            "*{}{}",
            if *mutable { "mut " } else { "const " },
            describe_ty(types, *pointee)
        ),
        Some((k, cand)) => format!("{k:?}(cand={cand:?})"),
        None => format!("Unknown({})", p.0),
    }
}

struct FuncScanCx<'a> {
    func: &'a Func,
    interns: &'a Interns,
    types: &'a TypeTable,
    table_map: &'a BTreeMap<JsName, LinkItem>,
    repr_bodies: &'a BTreeMap<JsName, NativeBody>,
    item_index: &'a ItemIndex,
    drop_glue: &'a DropGlueIndex,
    native_vec_enabled: bool,
    encode_utf16_opaque: bool,
    fused_str_joins: FusedStrJoins,
    matched_encode_chars: BTreeSet<ValueId>,
    div_const_panics: DivConstPanicFmtOps,
    roundtrip_erased_ptr_casts: BTreeSet<ValueId>,
    pure_str_subslice_casts: BTreeSet<ValueId>,
}

impl FuncScanCx<'_> {
    /// True iff `cast_res` (`&str -> &[u8]`) has a single real same-block consumer chain
    /// (`Copy`/`Move`/`Cast(Subtype)` hops) terminating in `StandardOperation::SliceIsAscii` or an
    /// authenticated `core::slice::ascii::is_ascii{,::runtime,_simple}` call returning `bool`.
    fn is_single_use_core_is_ascii_cast(&self, cast_res: ValueId) -> bool {
        let mut cur = cast_res;
        let mut cur_bb: Option<RBlockId> = None;
        for _ in 0..8 {
            let mut found: Option<(RBlockId, &Op)> = None;
            for (bi, block) in self.func.blocks.iter().enumerate() {
                let bb = RBlockId::new(bi);
                let mut term_used = false;
                block.term.for_each_use(|u| {
                    if u == cur {
                        term_used = true;
                    }
                });
                if term_used {
                    return false;
                }
                for op in block.all_ops() {
                    if op.result == Some(cur) && cur_bb.is_none() {
                        cur_bb = Some(bb);
                    }
                    let mut uses_cur = false;
                    op.kind.for_each_use(|u| {
                        if u == cur {
                            uses_cur = true;
                        }
                    });
                    if !uses_cur {
                        continue;
                    }
                    if matches!(
                        op.kind,
                        OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        }
                    ) {
                        continue;
                    }
                    if found.is_some() {
                        return false;
                    }
                    found = Some((bb, op));
                }
            }
            let Some((ubb, uop)) = found else {
                return false;
            };
            if cur_bb.is_some_and(|dbb| dbb != ubb) {
                return false;
            }
            match &uop.kind {
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: src,
                    ..
                } if *src == cur => {
                    let Some(next) = uop.result else {
                        return false;
                    };
                    cur = next;
                }
                OpKind::Call {
                    callee,
                    args,
                    track_caller,
                    semantic,
                } if !track_caller.is_tracked() && args.as_slice() == [cur] => {
                    let Some(res) = uop.result else {
                        return false;
                    };
                    if !matches!(
                        value::kind(self.types, self.types.peeled(self.func.values[res].ty)),
                        Some(TypeKind::Bool)
                    ) {
                        return false;
                    }
                    if matches!(
                        semantic,
                        CallSemantic::Standard(StandardOperation::SliceIsAscii)
                    ) {
                        return true;
                    }
                    let RCallee::Direct { item, link_name } = callee else {
                        return false;
                    };
                    return self.item_index.get(item).is_some_and(|e| e.is_core)
                        && self.interns.str(*link_name).is_some_and(
                            crate::lower::js::call::str_ops::is_core_slice_is_ascii_link_name,
                        );
                }
                _ => return false,
            }
        }
        false
    }

    fn call_carries_js_str(&self, args: &[ValueId], result: Option<ValueId>) -> bool {
        args.iter()
            .any(|&a| ty_carries_js_str(self.types, self.func.values[a].ty))
            || result.is_some_and(|r| ty_carries_js_str(self.types, self.func.values[r].ty))
    }

    fn scan_host_payload(
        &self,
        op: &Op,
        payload: &HostPayload,
        args: &[ValueId],
        result: Option<ValueId>,
        scan: &mut FuncScan,
    ) {
        if args.iter().any(|&a| {
            let ty = self.func.values[a].ty;
            ty_contains_encode_utf16(self.types, self.interns, ty)
                || ty_contains_str_chars_outside_encode_utf16(self.types, self.interns, ty)
        }) || result.is_some_and(|r| {
            let ty = self.func.values[r].ty;
            ty_contains_encode_utf16(self.types, self.interns, ty)
                || ty_contains_str_chars_outside_encode_utf16(self.types, self.interns, ty)
        }) {
            scan.mark_requires_bytes(|| "host_payload_encode_or_chars".to_owned());
        }
        // Couple `OpaqueToJs`/`OpaqueFromJs`/`RawToJs`/`RawFromJs` transfers of string-carrying
        // types across functions (e.g., `Callback<String>` / `Callback<&str>` emit vs handler) so
        // producer and consumer always agree on `StrWireRepr`.
        let is_opaque_marker = matches!(
            payload,
            HostPayload::Marker { section, .. }
                if matches!(
                    self.interns.str(*section),
                    Some(
                        "mires.host.opaquetojs"
                            | "mires.host.opaquefromjs"
                            | "mires.host.rawtojs"
                            | "mires.host.rawfromjs"
                    )
                )
        );
        if is_opaque_marker {
            for ty in args
                .iter()
                .map(|&a| self.func.values[a].ty)
                .chain(result.map(|r| self.func.values[r].ty))
            {
                if ty_carries_js_str(self.types, ty) {
                    scan.opaque_transfer_types.insert(ty);
                    scan.opaque_transfer_types.insert(self.types.peeled(ty));
                }
            }
        }
        // Plain `opaquetojs`/`opaquefromjs`/`rawtojs`/`rawfromjs` (without `UnboxBoxMarker`
        // fallback to `boxnew`) never emit a `drop_glue` call; their producer/consumer coupling
        // is already captured by `opaque_transfer_types` above.
        let emits_drop_glue = !(is_opaque_marker
            && crate::lower::js::host_box::UnboxBoxMarker::from_op(op).is_none());
        for (_, helper) in payload.helpers() {
            if let Some(hname) = self.interns.str(helper.link_name) {
                scan.coupled_items.insert(JsName::new(hname.to_owned()));
            }
        }
        for &a in args {
            let raw_ty = self.func.values[a].ty;
            let peeled = self.types.peeled(raw_ty);
            let def = match value::kind(self.types, peeled) {
                Some(TypeKind::Closure { def, .. } | TypeKind::FnDef { def, .. }) => Some(*def),
                _ => None,
            };
            if let Some(definition) = def {
                let cid = ItemId {
                    definition,
                    instantiation: peeled.0,
                };
                if let Some(entry) = self.item_index.get(&cid) {
                    scan.coupled_items.insert(JsName::new(entry.name.clone()));
                }
            }
            if emits_drop_glue
                && (ty_carries_js_str(self.types, raw_ty)
                    || ty_contains_encode_utf16(self.types, self.interns, raw_ty)
                    || ty_contains_str_chars_outside_encode_utf16(self.types, self.interns, raw_ty))
            {
                if let Some(dg) = self
                    .drop_glue
                    .get(&raw_ty)
                    .or_else(|| self.drop_glue.get(&peeled))
                {
                    let dg_name = JsName::new(dg.clone());
                    if !self
                        .table_map
                        .get(&dg_name)
                        .is_some_and(is_noop_native_string_drop_glue)
                    {
                        scan.coupled_items.insert(dg_name);
                    }
                }
            }
        }
        if self.call_carries_js_str(args, result) {
            scan.str_presence.mark_erased();
            scan.has_host_win = true;
        }
    }

    fn scan_repr_body_call(&self, cname: &JsName, target_item: &LinkItem, scan: &mut FuncScan) {
        let repr_str_adts = repr_body_str_adts(target_item);
        if repr_body_requires_bytes(target_item) {
            scan.mark_requires_bytes(|| format!("repr_body({})", cname.as_str()));
            scan.str_repr_callees.insert(cname.clone());
            scan.str_repr_types.extend(repr_str_adts);
        } else if sig_carries_js_str(target_item) {
            scan.str_presence.mark_erased();
            scan.str_repr_callees.insert(cname.clone());
            scan.str_repr_types.extend(repr_str_adts);
        }
    }

    fn scan_call_op(
        &self,
        op: &Op,
        callee: &RCallee,
        args: &[ValueId],
        semantic: &CallSemantic,
        call_hotness: CallHotness,
        scan: &mut FuncScan,
    ) {
        let touches_encode_u16 = args
            .iter()
            .any(|&a| ty_contains_encode_utf16(self.types, self.interns, self.func.values[a].ty))
            || op.result.is_some_and(|r| {
                ty_contains_encode_utf16(self.types, self.interns, self.func.values[r].ty)
            });
        let is_known_encode_op = matches!(
            semantic,
            CallSemantic::Standard(std_op) if is_encode_utf16_op(*std_op)
        );
        let touches_chars = args.iter().any(|&a| {
            ty_contains_str_chars_outside_encode_utf16(
                self.types,
                self.interns,
                self.func.values[a].ty,
            )
        }) || op.result.is_some_and(|r| {
            ty_contains_str_chars_outside_encode_utf16(
                self.types,
                self.interns,
                self.func.values[r].ty,
            )
        });
        let is_known_chars_op = matches!(
            semantic,
            CallSemantic::Standard(std_op) if is_str_chars_op(*std_op)
        );
        if touches_chars {
            let chars_op_intercepted = is_known_chars_op
                && args
                    .iter()
                    .map(|&a| self.func.values[a].ty)
                    .chain(op.result.map(|r| self.func.values[r].ty))
                    .all(|ty| {
                        !ty_contains_str_chars_outside_encode_utf16(self.types, self.interns, ty)
                            || str_chars_pointee_is_indirect(self.types, self.interns, ty)
                    });
            if !chars_op_intercepted {
                scan.mark_requires_bytes(|| format!("call_chars({semantic:?})"));
            } else {
                scan.str_presence.mark_real();
            }
        }
        if touches_encode_u16 && !is_known_encode_op {
            let direct_abi_safe = matches!(callee, RCallee::Direct { .. })
                && !matches!(semantic, CallSemantic::Host(_))
                && args
                    .iter()
                    .map(|&a| self.func.values[a].ty)
                    .chain(op.result.map(|r| self.func.values[r].ty))
                    .all(|ty| {
                        !ty_contains_encode_utf16(self.types, self.interns, ty)
                            || encode_utf16_sig_ty_is_abi_safe(
                                self.types,
                                self.interns,
                                ty,
                                self.encode_utf16_opaque,
                            )
                    });
            if !direct_abi_safe {
                scan.mark_requires_bytes(|| format!("call_encode_u16({semantic:?})"));
            } else {
                scan.str_presence.mark_real();
            }
        }

        match callee {
            RCallee::Direct {
                item: cid,
                link_name,
            } => {
                let cname = self
                    .item_index
                    .get(cid)
                    .map(|e| JsName::new(e.name.clone()))
                    .or_else(|| {
                        self.interns
                            .str(*link_name)
                            .map(|s| JsName::new(s.to_owned()))
                    });
                let Some(cname) = cname else {
                    scan.requires_bytes = true;
                    return;
                };
                if op.result.is_some_and(|r| {
                    self.fused_str_joins.from_vec_calls.contains_key(&r)
                        || self.fused_str_joins.join_calls.contains_key(&r)
                }) {
                    scan.has_host_win = true;
                    scan.str_presence.mark_real();
                    return;
                }
                if !matches!(
                    &op.kind,
                    OpKind::Call { track_caller, .. } if track_caller.is_tracked()
                ) && matches!(
                    classify_str_slice_join_call(callee, args, op.result, self.func, self.interns),
                    Some(StrJoinKind::SliceJoinStr { .. } | StrJoinKind::SliceConcatStr { .. })
                ) {
                    scan.has_host_win = true;
                    scan.str_presence.mark_real();
                    return;
                }
                if self
                    .try_scan_core_slice_is_ascii_call(op, *cid, *link_name, args, semantic, scan)
                {
                    return;
                }
                if self.try_scan_host_trim_matches_call(
                    op,
                    *cid,
                    *link_name,
                    args,
                    semantic,
                    call_hotness,
                    scan,
                ) {
                    return;
                }
                if let CallSemantic::Standard(std_op) = semantic {
                    if std_op_requires_bytes(*std_op, args, op.result, self.func, self.interns) {
                        scan.mark_requires_bytes(|| format!("std_op({std_op:?})"));
                        return;
                    }
                    if matches!(
                        std_op,
                        StandardOperation::StrToLowercase
                            | StandardOperation::StrToUppercase
                            | StandardOperation::StrFromUtf16
                            | StandardOperation::StrFromUtf16Lossy
                            | StandardOperation::StrEncodeUtf16
                            | StandardOperation::EncodeUtf16Next
                            | StandardOperation::EncodeUtf16SizeHint
                            | StandardOperation::EncodeUtf16Count
                            | StandardOperation::VecFromEncodeUtf16
                            | StandardOperation::VecExtendEncodeUtf16
                            | StandardOperation::StrReplace
                            | StandardOperation::StrReplacen
                    ) {
                        scan.has_host_win = true;
                        scan.str_presence.mark_erased();
                    }
                    if is_host_native_intercepted_op(
                        *std_op,
                        args,
                        op.result,
                        self.func,
                        self.interns,
                        self.native_vec_enabled,
                    ) {
                        return;
                    }
                }
                if let CallSemantic::Host(payload) = semantic {
                    if is_unconditionally_intercepted_host_payload(payload, self.interns) {
                        scan.host_intercepted_callees.insert(cname);
                    }
                    self.scan_host_payload(op, payload, args, op.result, scan);
                    return;
                }
                if let Some(target_item) = self.table_map.get(&cname) {
                    if matches!(
                        target_item.jir.semantic(),
                        Some(
                            BodySemantic::JsExportOut
                                | BodySemantic::JsMarshalToJs
                                | BodySemantic::JsMarshalFromJs
                                | BodySemantic::JsCodecToJs
                                | BodySemantic::JsCodecFromJs
                        )
                    ) && self.call_carries_js_str(args, op.result)
                    {
                        scan.has_host_win = true;
                        scan.str_presence.mark_erased();
                    }
                    if self.repr_bodies.contains_key(&cname) {
                        if touches_encode_u16 {
                            scan.requires_bytes = true;
                            return;
                        }
                        if args.len() == 1 && is_rc_from_box_str(target_item) {
                            // Direct 1-arg calls to committed `rcfree` `RcFromBox(Box<str>)` lower
                            // inline via `__rt.fstr_out` under `HostUtf16` and `__rt.bstr_of` under
                            // `Bytes`, never entering the `Bytes`-only `NativeBody`. Keep `Rc<str>`
                            // coupled through `str_repr_types` so all `Rc<str>` callers agree on
                            // one wire representation.
                            scan.str_presence.mark_erased();
                            scan.str_repr_types.extend(repr_body_str_adts(target_item));
                            return;
                        }
                        self.scan_repr_body_call(&cname, target_item, scan);
                        return;
                    }
                }
                scan.direct_calls.push((cname, call_hotness));
            }
            RCallee::Virtual { slot, receiver } => {
                let recv_ty = *receiver;
                if self.call_carries_js_str(args, op.result)
                    || ty_carries_js_str(self.types, recv_ty)
                {
                    scan.str_presence.mark_erased();
                    let principal = extract_dyn_principal(self.types, recv_ty).flatten();
                    if *slot == 0 {
                        scan.dyn_drop_principals.insert(principal);
                    } else if let Some(sig) = principal.and_then(|p| {
                        extract_virtual_call_slot_sig(
                            self.func, self.types, p, *slot, args, op.result, op,
                        )
                    }) {
                        scan.virtual_slot_calls.insert(sig);
                    } else {
                        scan.virtual_principals.insert(principal);
                    }
                }
            }
            RCallee::Indirect {
                function,
                signature,
            } => {
                if self.call_carries_js_str(args, op.result) {
                    scan.str_presence.mark_erased();
                    let sig_key =
                        fn_sig_key_of_ty(self.types, self.interns, *signature).or_else(|| {
                            fn_sig_key_of_ty(
                                self.types,
                                self.interns,
                                self.func.values[*function].ty,
                            )
                        });
                    scan.str_fn_ptr_sigs.insert(sig_key);
                }
            }
            RCallee::Runtime { member, sysroot } => {
                if self.is_safe_sysroot_str_runtime_call(*member, *sysroot, args, op.result) {
                    scan.str_presence.mark_real();
                } else if self.call_carries_js_str(args, op.result) {
                    scan.mark_requires_bytes(|| {
                        format!(
                            "runtime({},sys={sysroot})",
                            self.interns.str(*member).unwrap_or("?")
                        )
                    });
                }
            }
            RCallee::Foreign { .. } => {
                if self.call_carries_js_str(args, op.result) {
                    scan.has_host_win = true;
                    scan.str_presence.mark_erased();
                }
            }
            RCallee::Nop => {}
        }
    }

    /// Authenticated `core::slice::ascii::is_ascii{,::runtime,_simple}(&[u8]) -> bool` is always
    /// intercepted at lowering time (directly to `__rt._bstr_is_ascii(s)` when fed by
    /// `&str -> &[u8]`, or `__rt.bytes_is_ascii(slice)` otherwise), so it never enters the
    /// `Bytes`-only `core` implementation.
    fn try_scan_core_slice_is_ascii_call(
        &self,
        op: &Op,
        cid: ItemId,
        link_name: mires_object::jir::interns::StrId,
        args: &[ValueId],
        semantic: &CallSemantic,
        scan: &mut FuncScan,
    ) -> bool {
        if !matches!(semantic, CallSemantic::Ordinary)
            || matches!(
                &op.kind,
                OpKind::Call { track_caller, .. } if track_caller.is_tracked()
            )
            || args.len() != 1
            || !is_unpeeled_const_u8_slice_ref(self.types, self.func.values[args[0]].ty)
            || !op.result.is_some_and(|r| {
                matches!(
                    self.types
                        .get(self.types.peeled(self.func.values[r].ty))
                        .map(|d| &d.kind),
                    Some(TypeKind::Bool)
                )
            })
            || !self.item_index.get(&cid).is_some_and(|entry| entry.is_core)
            || !self
                .interns
                .str(link_name)
                .is_some_and(crate::lower::js::call::str_ops::is_core_slice_is_ascii_link_name)
        {
            return false;
        }
        if self.is_single_use_core_is_ascii_cast(args[0]) {
            scan.has_host_win = true;
            scan.str_presence.mark_real();
        }
        true
    }

    /// Recognizes authenticated `core::str::<impl str>::trim{,_start,_end}_matches` with a `char`
    /// or callable zero-sized `FnDef`/`Closure` predicate, which lowers directly to a UTF-16
    /// code-point scan loop under `HostUtf16` without `CharIndices`/`Chars`.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper mirroring scan_call_op parameters to keep scan_call_op concise"
    )]
    fn try_scan_host_trim_matches_call(
        &self,
        op: &Op,
        cid: ItemId,
        link_name: mires_object::jir::interns::StrId,
        args: &[ValueId],
        semantic: &CallSemantic,
        call_hotness: CallHotness,
        scan: &mut FuncScan,
    ) -> bool {
        if !matches!(semantic, CallSemantic::Ordinary)
            || matches!(
                &op.kind,
                OpKind::Call { track_caller, .. } if track_caller.is_tracked()
            )
            || args.len() != 2
            || !is_unpeeled_const_str_ref(self.types, self.func.values[args[0]].ty)
            || !op
                .result
                .is_some_and(|r| is_unpeeled_const_str_ref(self.types, self.func.values[r].ty))
            || !self.item_index.get(&cid).is_some_and(|entry| entry.is_core)
            || self
                .interns
                .str(link_name)
                .and_then(crate::lower::js::call::str_ops::is_core_str_trim_matches_link_name)
                .is_none()
        {
            return false;
        }
        let Some(pred) = crate::lower::js::call::str_ops::classify_trim_matches_pred(
            self.types,
            self.func.values[args[1]].ty,
            self.item_index,
        ) else {
            return false;
        };
        scan.has_host_win = true;
        scan.str_presence.mark_real();
        if let crate::lower::js::call::str_ops::TrimMatchesPred::ZstFn { name, .. } = pred {
            scan.direct_calls.push((JsName::new(name), call_hotness));
        }
        true
    }

    /// Authenticated sysroot host-string runtime helpers (`js_abort`, `js_panic_error`,
    /// `js_eprint_str`, `host_str_to_lowercase`, `host_str_to_uppercase`) expect host UTF-16 JS
    /// strings directly (`emit_runtime_call` passes bare `&str` through without UTF-8 decoding in
    /// `HostUtf16` mode), so calling them does not force `Bytes`.
    fn is_safe_sysroot_str_runtime_call(
        &self,
        member: mires_object::jir::interns::StrId,
        sysroot: bool,
        args: &[ValueId],
        result: Option<ValueId>,
    ) -> bool {
        if !sysroot
            || args.len() != 1
            || !value::is_const_str_ptr(self.types, self.func.values[args[0]].ty)
            || self
                .types
                .crosses_transparent_union(self.func.values[args[0]].ty)
        {
            return false;
        }
        let Some(m) = self.interns.str(member) else {
            return false;
        };
        if m == crate::rt_helper::ShimHelper::JsAbort.js_name()
            || m == crate::rt_helper::ShimHelper::JsPanicError.js_name()
            || m == crate::rt_helper::ShimHelper::JsEprintStr.js_name()
        {
            return result.is_none_or(|r| !ty_carries_js_str(self.types, self.func.values[r].ty));
        }
        if m == crate::rt_helper::ShimHelper::HostStrToLowercase.js_name()
            || m == crate::rt_helper::ShimHelper::HostStrToUppercase.js_name()
        {
            return result.is_some_and(|r| {
                let rty = self.func.values[r].ty;
                value::is_const_str_ptr(self.types, rty)
                    && !self.types.crosses_transparent_union(rty)
            });
        }
        false
    }

    fn scan_cast_op(
        &self,
        kind: CastKind,
        v: ValueId,
        from: TypeId,
        to: TypeId,
        scan: &mut FuncScan,
    ) {
        match kind {
            CastKind::PointerCoercion => {
                match classify_pointer_coercion(self.types, from, to) {
                    PointerCoercionEffect::Agrees => {}
                    PointerCoercionEffect::UnsizeDyn(p) => {
                        if let Some((principal, concrete)) =
                            p.zip(extract_unsize_concrete_ty(self.types, from, to))
                        {
                            scan.str_concrete_unsizes.insert((principal, concrete));
                        } else {
                            scan.str_unsize_principals.insert(p);
                        }
                        scan.str_presence.mark_erased();
                    }
                    PointerCoercionEffect::DynToDyn(a, b) => {
                        scan.dyn_upcasts.push((a, b));
                        scan.str_presence.mark_erased();
                    }
                    PointerCoercionEffect::RequiresBytes => {
                        scan.mark_requires_bytes(|| {
                            format!(
                                "ptr_coercion({}->{})",
                                describe_ty(self.types, from),
                                describe_ty(self.types, to)
                            )
                        });
                    }
                }
                let peeled_src = self.types.peeled(self.func.values[v].ty);
                let shim = match self.types.get(peeled_src).map(|d| &d.kind) {
                    Some(TypeKind::FnDef { instance, .. }) => *instance,
                    Some(TypeKind::Closure {
                        fn_pointer_shim, ..
                    }) => *fn_pointer_shim,
                    _ => None,
                };
                if let Some(d) = shim {
                    if let Some(fname) = self.interns.str(d.link_name) {
                        let jn = JsName::new(fname.to_owned());
                        if let Some(target_item) =
                            self.table_map.get(&jn).filter(|i| sig_carries_js_str(i))
                        {
                            let to_key = fn_sig_key_of_ty(self.types, self.interns, to)
                                .or_else(|| fn_sig_key_of_item(target_item));
                            let entry = scan.str_fn_ptrs.entry(jn).or_default();
                            entry.insert(to_key.clone());
                            scan.str_fn_ptr_sigs.insert(to_key);
                            if let Some(item_key) = fn_sig_key_of_item(target_item) {
                                entry.insert(Some(item_key.clone()));
                                scan.str_fn_ptr_sigs.insert(Some(item_key));
                            }
                            scan.str_presence.mark_erased();
                        }
                    }
                }
            }
            CastKind::DynUpcast { .. } => {
                if ty_carries_js_str(self.types, from) || ty_carries_js_str(self.types, to) {
                    let from_p = extract_dyn_principal(self.types, from).flatten();
                    let to_p = extract_dyn_principal(self.types, to).flatten();
                    scan.dyn_upcasts.push((from_p, to_p));
                    scan.str_presence.mark_erased();
                }
            }
            _ => {
                if let Some((from_principal, concrete_peeled)) =
                    classify_dyn_downcast_ptr_cast(self.types, self.interns, kind, from, to)
                {
                    if ty_carries_js_str(self.types, concrete_peeled) {
                        if let Some(principal) = from_principal {
                            scan.str_concrete_unsizes
                                .insert((principal, concrete_peeled));
                        } else {
                            scan.str_unsize_principals.insert(None);
                        }
                        scan.str_presence.mark_erased();
                    }
                    return;
                }
                if cast_requires_bytes(self.types, kind, from, to)
                    || (!matches!(kind, CastKind::Subtype)
                        && (ty_contains_encode_utf16(self.types, self.interns, from)
                            || ty_contains_encode_utf16(self.types, self.interns, to)
                            || ty_contains_str_chars_outside_encode_utf16(
                                self.types,
                                self.interns,
                                from,
                            )
                            || ty_contains_str_chars_outside_encode_utf16(
                                self.types,
                                self.interns,
                                to,
                            )))
                {
                    scan.mark_requires_bytes(|| {
                        format!(
                            "cast({kind:?},{}->{})",
                            describe_ty(self.types, from),
                            describe_ty(self.types, to)
                        )
                    });
                    let from_is_fn = matches!(
                        self.types.get(self.types.peeled(from)).map(|d| &d.kind),
                        Some(TypeKind::FnPtr { .. })
                    );
                    let to_is_fn = matches!(
                        self.types.get(self.types.peeled(to)).map(|d| &d.kind),
                        Some(TypeKind::FnPtr { .. })
                    );
                    if from_is_fn || to_is_fn {
                        scan.str_fn_ptr_sigs.insert(if from_is_fn {
                            fn_sig_key_of_ty(self.types, self.interns, from)
                        } else {
                            None
                        });
                        scan.str_fn_ptr_sigs.insert(if to_is_fn {
                            fn_sig_key_of_ty(self.types, self.interns, to)
                        } else {
                            None
                        });
                    }
                }
            }
        }
    }

    fn scan_const_op(&self, tree: &ConstTree, scan: &mut FuncScan) {
        let _ = visit_const_tree_refs(tree, &mut |r| {
            match r {
                ConstTreeRef::Global(GlobalReference::Static(stat))
                | ConstTreeRef::StaticAccess(stat) => {
                    if let Some(s) = self.interns.str(stat.link_name) {
                        let sname = JsName::new(s.to_owned());
                        if let Some((sty, si)) = self
                            .table_map
                            .get(&sname)
                            .and_then(|si| static_item_ty(si).zip(si.jir.interns()))
                        {
                            if ty_carries_js_str(&si.types, sty) {
                                scan.str_statics.insert(sname);
                                if ty_contains_real_str(&si.types, sty) {
                                    scan.str_presence.mark_real();
                                } else {
                                    scan.str_presence.mark_erased();
                                }
                            }
                        }
                    }
                }
                ConstTreeRef::Global(GlobalReference::Function(target)) => {
                    if let Some(f) = self.interns.str(target.link_name) {
                        let fname = JsName::new(f.to_owned());
                        if let Some(target_item) =
                            self.table_map.get(&fname).filter(|i| sig_carries_js_str(i))
                        {
                            let sk = fn_sig_key_of_item(target_item);
                            scan.str_fn_ptrs
                                .entry(fname)
                                .or_default()
                                .insert(sk.clone());
                            scan.str_fn_ptr_sigs.insert(sk);
                            scan.str_presence.mark_erased();
                        }
                    }
                }
                ConstTreeRef::Vtable(vt_sym) => {
                    let Some(vt_str) = self.interns.str(vt_sym) else {
                        scan.requires_bytes = true;
                        return ControlFlow::<()>::Continue(());
                    };
                    let vt_name = JsName::new(vt_str.to_owned());
                    if let Some(vt_item) = self.table_map.get(&vt_name) {
                        if let (Some(Body::Vtable(vt)), Some(vci)) =
                            (vt_item.jir.body(), vt_item.jir.interns())
                        {
                            let concrete_has_str = ty_carries_js_str(&vci.types, vt.concrete);
                            let any_method_str = concrete_has_str
                                || vt.drop_in_place.as_ref().is_some_and(|dg| {
                                    vci.str(dg.link_name).is_some_and(|m| {
                                        self.table_map
                                            .get(&JsName::new(m.to_owned()))
                                            .is_some_and(sig_carries_js_str)
                                    })
                                })
                                || vt.methods.iter().any(|m| {
                                    matches!(m, VtableMethod::Method(target) if vci.str(target.link_name).is_some_and(|mn| {
                                        self.table_map
                                            .get(&JsName::new(mn.to_owned()))
                                            .is_some_and(sig_carries_js_str)
                                    }))
                                });
                            if any_method_str {
                                if let Some(principal) = vt.trait_ref {
                                    scan.str_concrete_unsizes
                                        .insert((principal, vci.types.peeled(vt.concrete)));
                                } else {
                                    scan.str_unsize_principals.insert(None);
                                }
                                scan.str_presence.mark_erased();
                            }
                        } else {
                            scan.requires_bytes = true;
                        }
                    } else {
                        scan.requires_bytes = true;
                    }
                }
                ConstTreeRef::Global(GlobalReference::Type(_)) => {}
            }
            ControlFlow::<()>::Continue(())
        });
    }

    #[expect(
        clippy::too_many_lines,
        reason = "exhaustive per-OpKind fail-closed scan for HostUtf16 region eligibility"
    )]
    fn scan_op(
        &self,
        bb: RBlockId,
        oi: usize,
        op: &Op,
        call_hotness: CallHotness,
        scan: &mut FuncScan,
    ) {
        match &op.kind {
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v,
                ..
            } => {
                let ty = self.func.values[*v].ty;
                if value::is_const_str_ptr(self.types, ty) || value::is_mut_str_ptr(self.types, ty)
                {
                    scan.str_presence.mark_real();
                }
            }
            OpKind::Cast {
                kind, v, from, to, ..
            } => {
                let is_elided_join_sep = op
                    .result
                    .is_some_and(|r| self.fused_str_joins.elided_sep_casts.contains_key(&r));
                let is_div_const_panic_cast = op
                    .result
                    .is_some_and(|r| self.div_const_panics.exempt_cast_results.contains(&r));
                let is_str_to_u8_slice_cast = !is_elided_join_sep
                    && !is_div_const_panic_cast
                    && matches!(kind, CastKind::Transmute | CastKind::PtrToPtr)
                    && is_unpeeled_const_str_ref(self.types, *from)
                    && is_unpeeled_const_u8_slice_ref(self.types, *to);
                let is_core_ascii_cast = is_str_to_u8_slice_cast
                    && op
                        .result
                        .is_some_and(|r| self.is_single_use_core_is_ascii_cast(r));
                let is_str_empty_cast = is_str_to_u8_slice_cast
                    && !is_core_ascii_cast
                    && op.result.is_some_and(|r| {
                        is_single_use_str_is_empty_cast(self.func, self.interns, r, *v)
                    });
                let is_pure_str_subslice_cast = op
                    .result
                    .is_some_and(|r| self.pure_str_subslice_casts.contains(&r));
                let is_safe_alloc_or_null_cast = !is_elided_join_sep
                    && !is_div_const_panic_cast
                    && !is_core_ascii_cast
                    && !is_str_empty_cast
                    && !is_pure_str_subslice_cast
                    && (op.result.is_some_and(|r| {
                        self.roundtrip_erased_ptr_casts.contains(&r)
                            || is_thin_ptr_null_check_cast(
                                self.func,
                                self.interns,
                                *kind,
                                *from,
                                *to,
                                r,
                            )
                            || is_erased_alloc_or_meta_ptr_cast(
                                self.func,
                                self.interns,
                                *kind,
                                *from,
                                *to,
                                r,
                            )
                            || is_dyn_addr_eq_unit_cast(
                                self.func,
                                self.interns,
                                *kind,
                                *from,
                                *to,
                                r,
                            )
                    }) || is_dangling_int_to_thin_ptr_cast(
                        self.func,
                        self.interns,
                        *kind,
                        *v,
                        *from,
                        *to,
                    ) || is_fresh_alloc_byte_ptr_cast(
                        self.func,
                        self.interns,
                        *kind,
                        *v,
                        *from,
                        *to,
                    ) || is_stdlib_clone_to_uninit_dst_cast(
                        self.func,
                        self.interns,
                        self.item_index,
                        *kind,
                        *v,
                        *from,
                        *to,
                    ));
                if is_str_empty_cast || is_pure_str_subslice_cast {
                    scan.str_presence.mark_real();
                } else if !is_elided_join_sep
                    && !is_div_const_panic_cast
                    && !is_core_ascii_cast
                    && !is_safe_alloc_or_null_cast
                {
                    self.scan_cast_op(*kind, *v, *from, *to, scan);
                }
            }
            OpKind::Aggregate {
                ty,
                variant,
                active_field,
                fields,
            } => {
                if is_encode_utf16_ty(self.types, self.interns, *ty) {
                    if crate::analysis::utf16_str::match_encode_utf16_wrapper_aggregate(
                        self.func,
                        self.types,
                        self.interns,
                        *ty,
                        *variant,
                        *active_field,
                        fields,
                    )
                    .is_some()
                    {
                        // Transparent single-non-ZST-field wrapper move (e.g. `Map<EncodeUtf16, ZST>`).
                    } else if crate::analysis::utf16_str::match_func_str_encode_utf16_aggregate(
                        self.func,
                        self.interns,
                        *ty,
                        *variant,
                        fields,
                    )
                    .is_some()
                    {
                        scan.has_host_win = true;
                        scan.str_presence.mark_real();
                    } else {
                        scan.mark_requires_bytes(|| "agg_encode_utf16".to_owned());
                    }
                } else if is_str_chars_ty(self.types, self.interns, *ty) {
                    if op
                        .result
                        .is_some_and(|r| self.matched_encode_chars.contains(&r))
                    {
                        // Consumed solely by a matched `EncodeUtf16` aggregate.
                    } else if match_fresh_str_chars_aggregate(
                        self.func,
                        self.interns,
                        *ty,
                        *variant,
                        *active_field,
                        fields,
                    )
                    .is_some()
                    {
                        scan.str_presence.mark_real();
                    } else {
                        scan.mark_requires_bytes(|| "agg_chars".to_owned());
                    }
                } else if aggregate_touches_owned_string_internals(
                    self.func,
                    self.types,
                    *ty,
                    *variant,
                    *active_field,
                    fields,
                ) {
                    scan.mark_requires_bytes(|| "agg_string".to_owned());
                }
            }
            OpKind::Field {
                base,
                variant,
                field,
            } => {
                let base_ty = self.func.values[*base].ty;
                if field_access_touches_owned_string_internals(
                    self.types,
                    base_ty,
                    *variant,
                    *field,
                    op.result.map(|r| self.func.values[r].ty),
                ) || is_str_chars_ty(self.types, self.interns, base_ty)
                    || (is_encode_utf16_ty(self.types, self.interns, base_ty)
                        && crate::analysis::utf16_str::classify_encode_utf16_wrapper_field(
                            self.types,
                            self.interns,
                            base_ty,
                            *variant,
                            *field,
                        )
                        .is_none())
                {
                    scan.mark_requires_bytes(|| {
                        format!("field({})", describe_ty(self.types, base_ty))
                    });
                }
            }
            OpKind::SetField {
                base,
                variant,
                field,
                v,
            } => {
                let base_ty = self.func.values[*base].ty;
                if field_access_touches_owned_string_internals(
                    self.types,
                    base_ty,
                    *variant,
                    *field,
                    Some(self.func.values[*v].ty),
                ) || is_str_chars_ty(self.types, self.interns, base_ty)
                    || (is_encode_utf16_ty(self.types, self.interns, base_ty)
                        && !matches!(
                            crate::analysis::utf16_str::classify_encode_utf16_wrapper_field(
                                self.types,
                                self.interns,
                                base_ty,
                                *variant,
                                *field,
                            ),
                            Some(
                                crate::analysis::utf16_str::EncodeUtf16WrapperFieldKind::SiblingZst(
                                    _
                                )
                            )
                        ))
                {
                    scan.mark_requires_bytes(|| {
                        format!("set_field({})", describe_ty(self.types, base_ty))
                    });
                }
            }
            OpKind::BorrowView { root, path, .. } => {
                let root_ty = match root {
                    Root::Value(base) => self.func.values[*base].ty,
                    Root::Cell(cell) => self.func.cells[*cell].ty,
                };
                let is_safe_chars = op.result.is_some_and(|r| {
                    is_str_chars_ty(self.types, self.interns, self.func.values[r].ty)
                        && is_safe_str_chars_borrow(
                            self.func,
                            self.types,
                            self.interns,
                            root_ty,
                            path,
                            r,
                        )
                });
                if proj_path_enters_owned_string_internals(self.types, root_ty, path)
                    || (!path.is_empty()
                        && (is_encode_utf16_ty(self.types, self.interns, root_ty)
                            || is_str_chars_ty(self.types, self.interns, root_ty))
                        && !is_pure_encode_utf16_reborrow(self.types, self.interns, root_ty, path)
                        && !is_safe_chars)
                {
                    scan.mark_requires_bytes(|| {
                        format!("borrow_view({})", describe_ty(self.types, root_ty))
                    });
                }
                if op.result.is_some_and(|r| {
                    is_str_chars_ty(self.types, self.interns, self.func.values[r].ty)
                }) && !is_safe_chars
                {
                    scan.mark_requires_bytes(|| "borrow_view_chars".to_owned());
                }
            }
            OpKind::RawView { root, path, .. } => {
                let root_ty = match root {
                    Root::Value(base) => self.func.values[*base].ty,
                    Root::Cell(cell) => self.func.cells[*cell].ty,
                };
                if proj_path_enters_owned_string_internals(self.types, root_ty, path)
                    || is_encode_utf16_ty(self.types, self.interns, root_ty)
                    || is_str_chars_ty(self.types, self.interns, root_ty)
                    || op.result.is_some_and(|r| {
                        let rty = self.func.values[r].ty;
                        is_encode_utf16_ty(self.types, self.interns, rty)
                            || is_str_chars_ty(self.types, self.interns, rty)
                    })
                {
                    scan.mark_requires_bytes(|| {
                        format!("raw_view({})", describe_ty(self.types, root_ty))
                    });
                }
            }
            OpKind::Const(tree) => {
                if op.result.is_some_and(|r| {
                    ty_contains_str_chars_outside_encode_utf16(
                        self.types,
                        self.interns,
                        self.func.values[r].ty,
                    )
                }) {
                    scan.mark_requires_bytes(|| "const_chars".to_owned());
                }
                self.scan_const_op(tree, scan);
            }
            OpKind::Host { payload, args, .. } => {
                self.scan_host_payload(op, payload, args, op.result, scan);
            }
            OpKind::NativeMap(m) => {
                if ty_carries_js_str(self.types, m.meta.map_ty) {
                    if ty_contains_real_str(self.types, m.meta.map_ty) {
                        scan.str_presence.mark_real();
                    } else {
                        scan.str_presence.mark_erased();
                    }
                    scan.str_repr_types.insert(m.meta.map_ty);
                }
            }
            OpKind::Call {
                callee,
                args,
                semantic,
                ..
            } => {
                if self.div_const_panics.exempt_panic_calls.contains(&(bb, oi)) {
                    return;
                }
                self.scan_call_op(op, callee, args, semantic, call_hotness, scan);
            }
            OpKind::Intrinsic {
                name: sym,
                args,
                fallback,
                ..
            } => {
                let iname = self.interns.str(*sym).unwrap_or("");
                let intr_touches_encode = args.iter().any(|&a| {
                    ty_contains_encode_utf16(self.types, self.interns, self.func.values[a].ty)
                }) || op.result.is_some_and(|r| {
                    ty_contains_encode_utf16(self.types, self.interns, self.func.values[r].ty)
                });
                let intr_touches_chars = args.iter().any(|&a| {
                    ty_contains_str_chars_outside_encode_utf16(
                        self.types,
                        self.interns,
                        self.func.values[a].ty,
                    )
                }) || op.result.is_some_and(|r| {
                    ty_contains_str_chars_outside_encode_utf16(
                        self.types,
                        self.interns,
                        self.func.values[r].ty,
                    )
                });
                if let Some(fb) = fallback {
                    if !crate::analysis::byte_views::intrinsic_never_uses_fallback(iname)
                        && (self.call_carries_js_str(args, op.result)
                            || intr_touches_encode
                            || intr_touches_chars)
                    {
                        if let Some(fname) = self.interns.str(fb.link_name) {
                            scan.coupled_items.insert(JsName::new(fname.to_owned()));
                        }
                    }
                }
                let harmless =
                    is_host_safe_intrinsic(self.func, self.interns, iname, args, op.result);
                if !harmless && (self.call_carries_js_str(args, op.result) || intr_touches_encode) {
                    scan.mark_requires_bytes(|| format!("intrinsic({iname})"));
                }
            }
            OpKind::Drop {
                root, path, glue, ..
            } => match glue {
                DropGlue::Direct(target) => {
                    if let Some(dn) = self.interns.str(target.link_name) {
                        let dname = JsName::new(dn.to_owned());
                        if !self.repr_bodies.contains_key(&dname) {
                            scan.direct_calls.push((dname, call_hotness));
                        }
                    }
                }
                DropGlue::Dynamic => {
                    let principal = drop_place_dyn_principal(self.types, self.func, root, path);
                    scan.dyn_drop_principals.insert(principal);
                    scan.str_presence.mark_erased();
                }
                DropGlue::None => {}
            },
            _ => {}
        }
    }
}

struct ScanEnv<'a> {
    table_map: &'a BTreeMap<JsName, LinkItem>,
    repr_bodies: &'a BTreeMap<JsName, NativeBody>,
    item_index: &'a ItemIndex,
    drop_glue: &'a DropGlueIndex,
    native_vec_enabled: bool,
    encode_utf16_opaque: bool,
}

fn scan_func(item: &LinkItem, func: &Func, env: &ScanEnv<'_>) -> FuncScan {
    let ScanEnv {
        table_map,
        repr_bodies,
        item_index,
        drop_glue,
        native_vec_enabled,
        encode_utf16_opaque,
    } = *env;
    let mut scan = FuncScan {
        requires_bytes: false,
        req_reasons: Vec::new(),
        has_host_win: false,
        str_presence: StrPresence::None,
        direct_calls: Vec::new(),
        coupled_items: BTreeSet::new(),
        str_repr_callees: BTreeSet::new(),
        str_repr_types: BTreeSet::new(),
        opaque_transfer_types: BTreeSet::new(),
        host_intercepted_callees: BTreeSet::new(),
        str_fn_ptrs: BTreeMap::new(),
        str_fn_ptr_sigs: BTreeSet::new(),
        str_statics: BTreeSet::new(),
        virtual_principals: BTreeSet::new(),
        virtual_slot_calls: BTreeSet::new(),
        str_unsize_principals: BTreeSet::new(),
        str_concrete_unsizes: BTreeSet::new(),
        dyn_drop_principals: BTreeSet::new(),
        dyn_upcasts: Vec::new(),
        div_panic_bytes_formatters: BTreeSet::new(),
    };
    let Some(interns) = item.jir.interns() else {
        scan.requires_bytes = true;
        return scan;
    };
    let types = &interns.types;

    // Exported JS functions with string params/returns directly benefit from HostUtf16, while
    // exported signatures exposing `EncodeUtf16` must stay in `Bytes` (host cannot see our custom
    // iterator layout).
    if item.linkage.is_exported() {
        let sig_has_str = ty_carries_js_str(types, func.sig.result)
            || func
                .sig
                .arguments
                .iter()
                .any(|&t| ty_carries_js_str(types, t));
        if sig_has_str {
            scan.str_presence.mark_erased();
            scan.has_host_win = true;
        }
        if ty_contains_encode_utf16(types, interns, func.sig.result)
            || func
                .sig
                .arguments
                .iter()
                .any(|&t| ty_contains_encode_utf16(types, interns, t))
        {
            scan.requires_bytes = true;
        }
    }
    // Functions taking or returning `Chars` (or structs containing `Chars` outside `EncodeUtf16`)
    // stay in `Bytes`; `EncodeUtf16` is allowed across direct Rust calls within `HostUtf16` as
    // long as its signature is ABI-safe (cannot be flattened into Rust fields by `abi_flat`) and
    // all callers/callees agree on `StrWireRepr`.
    if ty_contains_str_chars_outside_encode_utf16(types, interns, func.sig.result)
        || func
            .sig
            .arguments
            .iter()
            .any(|&t| ty_contains_str_chars_outside_encode_utf16(types, interns, t))
    {
        scan.requires_bytes = true;
    }
    for &sig_ty in func
        .sig
        .arguments
        .iter()
        .chain(std::iter::once(&func.sig.result))
    {
        if ty_contains_encode_utf16(types, interns, sig_ty) {
            if !encode_utf16_sig_ty_is_abi_safe(types, interns, sig_ty, encode_utf16_opaque) {
                scan.requires_bytes = true;
            } else {
                scan.str_presence.mark_real();
            }
        }
    }

    if func.sig.abi.caller_location
        || ty_contains_real_str(types, func.sig.result)
        || func
            .sig
            .arguments
            .iter()
            .any(|&t| ty_contains_real_str(types, t))
    {
        scan.str_presence.mark_real();
    }
    for v in func.values.iter() {
        if ty_contains_real_str(types, v.ty) || ty_contains_encode_utf16(types, interns, v.ty) {
            scan.str_presence.mark_real();
        } else if ty_carries_js_str(types, v.ty) {
            scan.str_presence.mark_erased();
        }
    }
    for c in func.cells.iter() {
        if ty_contains_real_str(types, c.ty) || ty_contains_encode_utf16(types, interns, c.ty) {
            scan.str_presence.mark_real();
        } else if ty_carries_js_str(types, c.ty) {
            scan.str_presence.mark_erased();
        }
    }

    let div_blocks = diverging_blocks(func);
    let (in_loop, unconditional_in_loop, unconditional_return) =
        loop_block_hotness(func, types, &div_blocks);
    let fused_str_joins = find_fused_str_joins(func, interns);
    let matched_encode_chars = collect_matched_encode_utf16_chars(func, interns);
    let div_const_panics =
        collect_div_const_panic_fmt_ops(func, interns, Some(item_index), &div_blocks);
    let roundtrip_erased_ptr_casts = collect_roundtrip_erased_ptr_casts(func, interns);
    let pure_str_subslice_casts = collect_pure_str_subslice_casts(func, interns);
    scan.div_panic_bytes_formatters
        .extend(div_const_panics.bytes_seed_formatters.iter().cloned());
    let cx = FuncScanCx {
        func,
        interns,
        types,
        table_map,
        repr_bodies,
        item_index,
        drop_glue,
        native_vec_enabled,
        encode_utf16_opaque,
        fused_str_joins,
        matched_encode_chars,
        div_const_panics,
        roundtrip_erased_ptr_casts,
        pure_str_subslice_casts,
    };

    for (b_idx, block) in func.blocks.iter().enumerate() {
        let bid = RBlockId::new(b_idx);
        let call_hotness = if div_blocks.contains(&bid) {
            CallHotness::Cold
        } else if !in_loop.contains(&bid) {
            if unconditional_return.contains(&bid) {
                CallHotness::ColdUnconditional
            } else {
                CallHotness::Cold
            }
        } else if unconditional_in_loop.contains(&bid) {
            CallHotness::UnconditionalInLoop
        } else {
            CallHotness::ConditionalInLoop
        };

        for (oi, op) in block.all_ops().enumerate() {
            cx.scan_op(bid, oi, op, call_hotness, &mut scan);
        }
    }

    scan
}

struct FixpointOutcome {
    bytes_items: BTreeSet<JsName>,
    host_items: BTreeSet<JsName>,
    has_any_win: bool,
    has_real_str_in_host: bool,
    any_bytes_marshal: bool,
    host_wins_preserved: usize,
}

/// Indexed string-carrying vtable metadata for per-slot signature matching.
struct VtableEntry {
    principal: Option<DefinitionId>,
    str_methods: Vec<JsName>,
    str_drop: Option<JsName>,
    /// Absolute vtable slot (`>= 3`) -> `Some(sig)` for a resolved concrete `VtableMethod::Method`
    /// signature, or `None` when unresolved/opaque/`#[track_caller]` (fails closed).
    slot_sigs: BTreeMap<u32, Option<VirtualSlotSig>>,
}

/// Whole-program coupling facts for statics, vtables, function pointers, and `repr_bodies`.
struct GlobalStrCoupling {
    static_str_items: BTreeSet<JsName>,
    seed_bytes_statics: BTreeSet<JsName>,
    seed_bytes_fns: BTreeSet<JsName>,
    seed_bytes_vtable_principals: BTreeSet<Option<DefinitionId>>,
    static_str_deps: BTreeMap<JsName, BTreeSet<JsName>>,
    static_fn_ptrs: BTreeMap<JsName, BTreeSet<JsName>>,
    static_fn_ptr_sigs: BTreeMap<JsName, BTreeSet<Option<FnPtrSigKey>>>,
    static_vtable_principals: BTreeMap<JsName, BTreeSet<Option<DefinitionId>>>,
    vtable_method_str_fns_by_principal: BTreeMap<Option<DefinitionId>, BTreeSet<JsName>>,
    vtable_drop_str_fns_by_principal: BTreeMap<Option<DefinitionId>, BTreeSet<JsName>>,
    all_vtable_method_str_fns: BTreeSet<JsName>,
    all_vtable_drop_str_fns: BTreeSet<JsName>,
    vtables: Vec<VtableEntry>,
    vtable_by_principal_concrete: BTreeMap<(DefinitionId, TypeId), Vec<usize>>,
    vtable_super_edges: Vec<(Option<DefinitionId>, Option<DefinitionId>)>,
    fn_ptr_str_fns_by_sig: BTreeMap<Option<FnPtrSigKey>, BTreeSet<JsName>>,
    fn_ptr_sigs_of_fn: BTreeMap<JsName, BTreeSet<Option<FnPtrSigKey>>>,
    all_fn_ptr_str_fns: BTreeSet<JsName>,
    seed_bytes_repr_callees: BTreeSet<JsName>,
    seed_bytes_repr_types: BTreeSet<TypeId>,
}

struct CouplingStep {
    changed: bool,
    vtable_principals: BTreeSet<Option<DefinitionId>>,
    virtual_slots: BTreeSet<VirtualSlotSig>,
    bytes_vtables: BTreeSet<usize>,
    bytes_vt_principals: BTreeSet<Option<DefinitionId>>,
    tainted_drop_principals: BTreeSet<Option<DefinitionId>>,
    fn_ptr_sigs: BTreeSet<Option<FnPtrSigKey>>,
}

#[derive(Clone, Copy)]
enum LoopTaintPolicy<'a> {
    /// Pass 1: taint both conditional and unconditional in-loop `$h2b` crossings.
    Strict,
    /// Pass 2: allow conditional in-loop `$h2b` crossings; taint unconditional in-loop ones.
    RelaxConditional,
    /// Pass 3: like `RelaxConditional`, plus allow in-loop `$h2b` crossings inside functions
    /// proven reachable only via cold conditional call edges.
    RelaxColdOnly(&'a BTreeSet<JsName>),
    /// Pass 4: like `RelaxColdOnly`, plus allow `$h2b` bridging at bridgeable stdlib string-hash
    /// callees (`Hasher::write_str`, `<str as Hash>::hash`, `hash_map::make_hash`) so `HashMap`
    /// lookups over string-bearing keys keep bit-exact UTF-8 hashes without poisoning `HostUtf16`
    /// callers back to `Bytes`.
    RelaxColdAndStrHash(&'a BTreeSet<JsName>),
}

impl LoopTaintPolicy<'_> {
    const fn taints_conditional_in_loop(self) -> bool {
        matches!(self, Self::Strict)
    }

    fn relaxes_uncond_loop_for(self, caller: &JsName) -> bool {
        matches!(
            self,
            Self::RelaxColdOnly(cold) | Self::RelaxColdAndStrHash(cold) if cold.contains(caller)
        )
    }

    const fn relaxes_str_hash_callee(self) -> bool {
        matches!(self, Self::RelaxColdAndStrHash(_))
    }

    const fn pass_num(self) -> u8 {
        match self {
            Self::Strict => 1,
            Self::RelaxConditional => 2,
            Self::RelaxColdOnly(_) => 3,
            Self::RelaxColdAndStrHash(_) => 4,
        }
    }
}

fn is_stdlib_str_hash_link_name(name: &str) -> bool {
    let stem = strip_mires_hash_suffix(name);
    stem == "core$hash$Hasher$write_str"
        || (stem.starts_with("core$hash$") && stem.ends_with("$write_str"))
        || (stem.starts_with("core$hash$impl_") && stem.ends_with("_hash"))
        || (stem.starts_with("core$str$traits$") && stem.ends_with("_hash"))
        || ((stem.starts_with("std$collections$hash_map$")
            || stem.starts_with("mires_std$collections$hash_map$"))
            && (stem.ends_with("$make_hash") || stem.ends_with("$write_str")))
}

struct RegionFixpointCx<'a> {
    table: &'a BTreeMap<JsName, LinkItem>,
    scans: &'a BTreeMap<JsName, FuncScan>,
    coupling: &'a GlobalStrCoupling,
}

impl RegionFixpointCx<'_> {
    fn bridge_spec(&self, callee: &JsName) -> Option<HostToBytesAdapter> {
        let item = self.table.get(callee)?;
        let sig = item.jir.fn_signature()?;
        let interns = item.jir.interns()?;
        let types = &interns.types;
        if sig.abi.spread.is_some() {
            return None;
        }
        let mut params = Vec::with_capacity(sig.arguments.len());
        for &arg_ty in &sig.arguments {
            if ty_contains_encode_utf16(types, interns, arg_ty) {
                return None;
            }
            params.push(bridge_kind_for_ty(types, arg_ty)?);
        }
        if ty_contains_encode_utf16(types, interns, sig.result) {
            return None;
        }
        let result = bridge_kind_for_ty(types, sig.result)?;
        Some(HostToBytesAdapter {
            params,
            result,
            caller_location: sig.abi.caller_location,
        })
    }

    fn callee_carries_str(&self, callee: &JsName) -> bool {
        self.table
            .get(callee)
            .filter(|item| !is_noop_native_string_drop_glue(item))
            .and_then(|item| item.jir.fn_signature().zip(item.jir.interns()))
            .is_some_and(|(sig, ci)| {
                sig.abi.caller_location
                    || ty_carries_js_str(&ci.types, sig.result)
                    || ty_contains_encode_utf16(&ci.types, ci, sig.result)
                    || sig.arguments.iter().any(|&a| {
                        ty_carries_js_str(&ci.types, a)
                            || ty_contains_encode_utf16(&ci.types, ci, a)
                    })
            })
    }

    /// Fail-closed check for whether an indirectly coupled helper/closure can exchange a Rust
    /// string representation (or type-erased raw pointer) across its call boundary. Returns `true`
    /// whenever the target's signature is missing or carries any string, `EncodeUtf16`, `Chars`,
    /// `#[track_caller]`, `dyn`, `fn(...)`, or raw pointer; returns `false` only for known
    /// string-free, raw-pointer-free helpers (e.g. `() -> ()` intrinsics or zero-capture
    /// `() -> JsValue` React element-type factories) or representation-invariant no-op
    /// `drop_in_place::<String>` stubs (`try_lower_noop_drop_glue` lowers them to `{}`).
    fn callee_carries_str_or_erased_ptr(&self, callee: &JsName) -> bool {
        let Some(item) = self.table.get(callee) else {
            return true;
        };
        if is_noop_native_string_drop_glue(item) {
            return false;
        }
        let Some((sig, ci)) = item.jir.fn_signature().zip(item.jir.interns()) else {
            return true;
        };
        let ty_coupled = |t: TypeId| {
            ty_carries_js_str(&ci.types, t)
                || ty_contains_encode_utf16(&ci.types, ci, t)
                || ty_contains_str_chars_outside_encode_utf16(&ci.types, ci, t)
                || ty_contains_raw_pointer(&ci.types, t)
        };
        sig.abi.caller_location
            || ty_coupled(sig.result)
            || sig.arguments.iter().copied().any(ty_coupled)
    }

    /// Keep all `#[js_export]` and marshal/codec items in one uniform `StrWireRepr` so
    /// `MarshalRecorder` (which keys hoisted helpers on `(TypeId, ConvertMode)`) never mixes
    /// `Bytes` and `HostUtf16` helpers across the same module.
    fn is_marshal_or_export(&self, name: &JsName) -> bool {
        self.table.get(name).is_some_and(|i| {
            matches!(
                i.jir.semantic(),
                Some(
                    BodySemantic::JsExport
                        | BodySemantic::JsExportUnchecked
                        | BodySemantic::JsExportOut
                        | BodySemantic::JsMarshalToJs
                        | BodySemantic::JsMarshalFromJs
                        | BodySemantic::JsCodecToJs
                        | BodySemantic::JsCodecFromJs
                )
            )
        })
    }

    /// Computes the set of internal functions reachable ONLY via cold conditional call edges
    /// (never exported/root, never address-taken/vtable/coupled, and never unconditionally called
    /// from any hot-reachable function). When `treat_conditional_loop_as_hot` is `true`, only
    /// non-loop `CallHotness::Cold` edges stay cold; when `false`, `ConditionalInLoop` edges are
    /// also treated as cold (for error-accumulating branches inside hot loops).
    fn cold_only_callees(&self, treat_conditional_loop_as_hot: bool) -> BTreeSet<JsName> {
        let mut hot_reached: BTreeSet<JsName> = BTreeSet::new();
        let mut queue: Vec<JsName> = Vec::new();
        let mut mark_hot = |name: &JsName| {
            if self.scans.contains_key(name) && hot_reached.insert(name.clone()) {
                queue.push(name.clone());
            }
        };
        for (name, item) in self.table {
            if item.linkage.is_exported() || item.linkage.is_root() {
                mark_hot(name);
            }
        }
        for name in self
            .coupling
            .all_vtable_method_str_fns
            .iter()
            .chain(self.coupling.all_vtable_drop_str_fns.iter())
            .chain(self.coupling.all_fn_ptr_str_fns.iter())
        {
            mark_hot(name);
        }
        for fns in self.coupling.static_fn_ptrs.values() {
            for name in fns {
                mark_hot(name);
            }
        }
        for scan in self.scans.values() {
            for name in scan.coupled_items.iter().chain(scan.str_fn_ptrs.keys()) {
                mark_hot(name);
            }
        }
        while let Some(caller) = queue.pop() {
            let Some(scan) = self.scans.get(&caller) else {
                continue;
            };
            for (callee, hotness) in &scan.direct_calls {
                let is_hot_edge = match hotness {
                    CallHotness::Cold => false,
                    CallHotness::ConditionalInLoop => treat_conditional_loop_as_hot,
                    CallHotness::ColdUnconditional | CallHotness::UnconditionalInLoop => true,
                };
                if is_hot_edge
                    && self.scans.contains_key(callee)
                    && hot_reached.insert(callee.clone())
                {
                    queue.push(callee.clone());
                }
            }
        }
        self.scans
            .iter()
            .filter(|(name, scan)| {
                !hot_reached.contains(*name)
                    && (treat_conditional_loop_as_hot || !scan.has_host_win)
            })
            .map(|(name, _)| name.clone())
            .collect()
    }

    fn is_bridgeable_str_hash_callee(&self, callee: &JsName) -> bool {
        let Some(spec) = self.bridge_spec(callee) else {
            return false;
        };
        !spec.caller_location
            && spec.result == HostBridgeKind::Pass
            && spec.params.iter().any(|&p| p != HostBridgeKind::Pass)
            && is_stdlib_str_hash_link_name(callee.as_str())
    }

    /// Propagate hotness across thin HostUtf16 wrappers: if a `HostUtf16` helper `mid`
    /// unconditionally executes a string-converting `$h2b` call on every invocation, and a
    /// `HostUtf16` loop calls `mid` unconditionally (or conditionally in Pass 1), keeping `mid`
    /// in `HostUtf16` still pays the `$h2b` crossing on every loop iteration.
    fn propagate_unconditional_h2b_helpers(
        &self,
        cur_bytes: &mut BTreeSet<JsName>,
        policy: LoopTaintPolicy<'_>,
    ) -> bool {
        let mut uncond_h2b_helpers: BTreeSet<JsName> = BTreeSet::new();
        let mut helper_changed = true;
        while helper_changed {
            helper_changed = false;
            for (name, scan) in self.scans {
                if cur_bytes.contains(name) || uncond_h2b_helpers.contains(name) {
                    continue;
                }
                let hits_h2b = scan.direct_calls.iter().any(|(callee, hotness)| {
                    matches!(
                        hotness,
                        CallHotness::ColdUnconditional | CallHotness::UnconditionalInLoop
                    ) && ((cur_bytes.contains(callee)
                        && self.callee_carries_str(callee)
                        && !(policy.relaxes_str_hash_callee()
                            && self.is_bridgeable_str_hash_callee(callee))
                        && self.bridge_spec(callee).is_none_or(|spec| {
                            spec.caller_location
                                || spec.result != HostBridgeKind::Pass
                                || spec.params.iter().any(|&p| p != HostBridgeKind::Pass)
                        }))
                        || uncond_h2b_helpers.contains(callee))
                });
                if hits_h2b {
                    uncond_h2b_helpers.insert(name.clone());
                    helper_changed = true;
                }
            }
        }
        let mut changed = false;
        if !uncond_h2b_helpers.is_empty() {
            for (caller, scan) in self.scans {
                if cur_bytes.contains(caller) || policy.relaxes_uncond_loop_for(caller) {
                    continue;
                }
                for (callee, hotness) in &scan.direct_calls {
                    let is_hot = *hotness == CallHotness::UnconditionalInLoop
                        || (policy.taints_conditional_in_loop()
                            && *hotness == CallHotness::ConditionalInLoop);
                    if is_hot && uncond_h2b_helpers.contains(callee) {
                        if host_str_debug_verbose() && policy.pass_num() == 1 {
                            eprintln!(
                                "[host-str]   taint-h2b-helper(pass=1) caller={} callee={}",
                                caller.as_str(),
                                callee.as_str()
                            );
                        }
                        cur_bytes.insert(caller.clone());
                        cur_bytes.insert(callee.clone());
                        changed = true;
                        break;
                    }
                }
            }
        }
        changed
    }

    fn close_principal_edges(
        set: &mut BTreeSet<Option<DefinitionId>>,
        edges: &[(Option<DefinitionId>, Option<DefinitionId>)],
    ) {
        let mut edge_changed = true;
        while edge_changed {
            edge_changed = false;
            for &(a, b) in edges {
                if set.contains(&a) && set.insert(b) {
                    edge_changed = true;
                }
                if set.contains(&b) && set.insert(a) {
                    edge_changed = true;
                }
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal fixpoint closure mutates the coupled vtable/slot/drop sets in lockstep"
    )]
    fn close_vtable_coupling(
        &self,
        cur_bytes: &mut BTreeSet<JsName>,
        all_upcasts: &[(Option<DefinitionId>, Option<DefinitionId>)],
        bytes_vtable_principals: &mut BTreeSet<Option<DefinitionId>>,
        bytes_virtual_slots: &mut BTreeSet<VirtualSlotSig>,
        bytes_vtables: &mut BTreeSet<usize>,
        bytes_drop_principals: &mut BTreeSet<Option<DefinitionId>>,
        tainted_drop_principals: &mut BTreeSet<Option<DefinitionId>>,
    ) -> bool {
        let c = self.coupling;
        let vtable_matches_slot = |vt: &VtableEntry, call: &VirtualSlotSig| -> bool {
            if vt.principal == Some(call.principal) {
                return match vt.slot_sigs.get(&call.slot) {
                    Some(Some(vt_sig)) => vt_sig == call,
                    // Unresolved, opaque, `#[track_caller]`, or non-method slot: fail closed.
                    Some(None) | None => true,
                };
            }
            // Supertrait upcast edge (`vt.principal -> call.principal` or wildcard `None`): fail closed.
            let mut closure = BTreeSet::from([vt.principal]);
            Self::close_principal_edges(&mut closure, all_upcasts);
            closure.contains(&None) || closure.contains(&Some(call.principal))
        };

        let mut changed = false;
        loop {
            let mut vt_changed = false;
            let prev_vp = bytes_vtable_principals.len();
            let prev_dp = bytes_drop_principals.len();
            Self::close_principal_edges(bytes_vtable_principals, all_upcasts);
            Self::close_principal_edges(bytes_drop_principals, all_upcasts);
            bytes_vtable_principals.extend(bytes_drop_principals.iter().copied());
            Self::close_principal_edges(bytes_vtable_principals, all_upcasts);
            if bytes_vtable_principals.len() != prev_vp || bytes_drop_principals.len() != prev_dp {
                vt_changed = true;
            }
            let vtable_wildcard = bytes_vtable_principals.contains(&None);
            for (vt_idx, vt) in c.vtables.iter().enumerate() {
                if bytes_vtables.contains(&vt_idx) {
                    continue;
                }
                let hit = vtable_wildcard
                    || bytes_vtable_principals.contains(&vt.principal)
                    || vt.str_methods.iter().any(|m| cur_bytes.contains(m))
                    || vt.str_drop.as_ref().is_some_and(|d| cur_bytes.contains(d))
                    || bytes_virtual_slots
                        .iter()
                        .any(|call| vtable_matches_slot(vt, call));
                if hit && bytes_vtables.insert(vt_idx) {
                    vt_changed = true;
                }
            }
            for &vt_idx in bytes_vtables.iter() {
                let vt = &c.vtables[vt_idx];
                for m in &vt.str_methods {
                    if cur_bytes.insert(m.clone()) {
                        if host_str_debug_verbose() {
                            eprintln!(
                                "[host-str]   taint-vtable-method principal={:?} method={}",
                                vt.principal,
                                m.as_str()
                            );
                        }
                        changed = true;
                        vt_changed = true;
                    }
                }
                if let Some(d) = &vt.str_drop {
                    if cur_bytes.insert(d.clone()) {
                        changed = true;
                        vt_changed = true;
                    }
                    if tainted_drop_principals.insert(vt.principal) {
                        vt_changed = true;
                    }
                }
                for slot_sig in vt.slot_sigs.values() {
                    match slot_sig {
                        Some(sig) => {
                            if bytes_virtual_slots.insert(sig.clone()) {
                                vt_changed = true;
                            }
                        }
                        None => {
                            if bytes_vtable_principals.insert(vt.principal) {
                                vt_changed = true;
                            }
                        }
                    }
                }
            }
            if !vt_changed {
                break;
            }
        }
        changed
    }

    fn propagate_global_coupling(
        &self,
        cur_bytes: &mut BTreeSet<JsName>,
        bytes_statics: &mut BTreeSet<JsName>,
        all_upcasts: &[(Option<DefinitionId>, Option<DefinitionId>)],
    ) -> CouplingStep {
        let mut changed = false;
        let c = self.coupling;

        // 1. Close `bytes_statics` across `static_str_deps` and `cur_bytes` static references.
        for b in cur_bytes.iter() {
            if let Some(s) = self.scans.get(b) {
                for st in &s.str_statics {
                    if bytes_statics.insert(st.clone()) {
                        changed = true;
                    }
                }
            }
        }
        loop {
            let mut st_changed = false;
            let snapshot: Vec<JsName> = bytes_statics.iter().cloned().collect();
            for st in snapshot {
                if let Some(deps) = c.static_str_deps.get(&st) {
                    for d in deps {
                        if bytes_statics.insert(d.clone()) {
                            st_changed = true;
                            changed = true;
                        }
                    }
                }
            }
            if !st_changed {
                break;
            }
        }

        // 2. Collect `Bytes`-coupled vtable principals (coarse unsizing/dynamic-drop/unresolved
        //    virtuals), per-slot virtual call signatures, concrete vtables, and `fn(...)` buckets.
        let mut bytes_vtable_principals: BTreeSet<Option<DefinitionId>> =
            c.seed_bytes_vtable_principals.clone();
        let mut bytes_virtual_slots: BTreeSet<VirtualSlotSig> = BTreeSet::new();
        let mut bytes_vtables: BTreeSet<usize> = BTreeSet::new();
        let mut bytes_drop_principals: BTreeSet<Option<DefinitionId>> = BTreeSet::new();
        let mut bytes_fn_ptr_sigs: BTreeSet<Option<FnPtrSigKey>> = BTreeSet::new();

        for f in &c.seed_bytes_fns {
            if cur_bytes.insert(f.clone()) {
                changed = true;
            }
        }
        for b in cur_bytes.iter() {
            if let Some(s) = self.scans.get(b) {
                bytes_vtable_principals.extend(s.virtual_principals.iter().copied());
                bytes_virtual_slots.extend(s.virtual_slot_calls.iter().cloned());
                bytes_vtable_principals.extend(s.str_unsize_principals.iter().copied());
                for &(p, concrete) in &s.str_concrete_unsizes {
                    if let Some(vt_indices) = c.vtable_by_principal_concrete.get(&(p, concrete)) {
                        bytes_vtables.extend(vt_indices.iter().copied());
                    } else {
                        // Missing `Body::Vtable` in table: fail closed to coarse principal.
                        bytes_vtable_principals.insert(Some(p));
                    }
                }
                bytes_vtable_principals.extend(s.dyn_drop_principals.iter().copied());
                bytes_drop_principals.extend(s.dyn_drop_principals.iter().copied());
                bytes_fn_ptr_sigs.extend(s.str_fn_ptr_sigs.iter().cloned());
                for f in s.str_fn_ptrs.keys() {
                    if let Some(sigs) = c.fn_ptr_sigs_of_fn.get(f) {
                        bytes_fn_ptr_sigs.extend(sigs.iter().cloned());
                    }
                }
            }
            if let Some(sigs) = c.fn_ptr_sigs_of_fn.get(b) {
                bytes_fn_ptr_sigs.extend(sigs.iter().cloned());
            }
        }
        for st in bytes_statics.iter() {
            if let Some(ps) = c.static_vtable_principals.get(st) {
                bytes_vtable_principals.extend(ps.iter().copied());
            }
            if let Some(sigs) = c.static_fn_ptr_sigs.get(st) {
                bytes_fn_ptr_sigs.extend(sigs.iter().cloned());
            }
            if let Some(fns) = c.static_fn_ptrs.get(st) {
                for f in fns {
                    if cur_bytes.insert(f.clone()) {
                        changed = true;
                    }
                    if let Some(sigs) = c.fn_ptr_sigs_of_fn.get(f) {
                        bytes_fn_ptr_sigs.extend(sigs.iter().cloned());
                    }
                }
            }
        }

        let mut tainted_drop_principals: BTreeSet<Option<DefinitionId>> =
            bytes_drop_principals.clone();

        // Inner closure across coarse principals, concrete vtables, and per-slot virtual calls.
        changed |= self.close_vtable_coupling(
            cur_bytes,
            all_upcasts,
            &mut bytes_vtable_principals,
            &mut bytes_virtual_slots,
            &mut bytes_vtables,
            &mut bytes_drop_principals,
            &mut tainted_drop_principals,
        );

        // 3. Push remaining coarse `Bytes` vtable methods / dynamic drops / statics / fn-ptr
        //    targets into `cur_bytes` and `bytes_statics`.
        let vtable_wildcard = bytes_vtable_principals.contains(&None);
        if vtable_wildcard {
            for m in &c.all_vtable_method_str_fns {
                if cur_bytes.insert(m.clone()) {
                    if host_str_debug_verbose() {
                        eprintln!("[host-str]   taint-vtable-wildcard method={}", m.as_str());
                    }
                    changed = true;
                }
            }
            for st in c.static_vtable_principals.keys() {
                if bytes_statics.insert(st.clone()) {
                    changed = true;
                }
            }
        } else {
            for p in &bytes_vtable_principals {
                if let Some(methods) = c.vtable_method_str_fns_by_principal.get(p) {
                    for m in methods {
                        if cur_bytes.insert(m.clone()) {
                            if host_str_debug_verbose() {
                                eprintln!(
                                    "[host-str]   taint-vtable-method principal={p:?} method={}",
                                    m.as_str()
                                );
                            }
                            changed = true;
                        }
                    }
                }
            }
            for (st, ps) in &c.static_vtable_principals {
                if ps
                    .iter()
                    .any(|p| p.is_none() || bytes_vtable_principals.contains(p))
                    && bytes_statics.insert(st.clone())
                {
                    changed = true;
                }
            }
        }

        let drop_wildcard = bytes_drop_principals.contains(&None);
        if drop_wildcard {
            for d in &c.all_vtable_drop_str_fns {
                if cur_bytes.insert(d.clone()) {
                    changed = true;
                }
            }
        } else {
            for p in &bytes_drop_principals {
                if let Some(drops) = c.vtable_drop_str_fns_by_principal.get(p) {
                    for d in drops {
                        if cur_bytes.insert(d.clone()) {
                            changed = true;
                        }
                    }
                }
            }
        }
        // Reverse dynamic-drop coupling: if any `drop_in_place` in a principal's vtable is in
        // `cur_bytes`, record that principal so callers performing `DropGlue::Dynamic` on it move
        // to `Bytes` (which in turn pulls the rest of that principal's vtable cleanly).
        tainted_drop_principals.extend(bytes_drop_principals.iter().copied());
        for (p, drops) in &c.vtable_drop_str_fns_by_principal {
            if drops.iter().any(|d| cur_bytes.contains(d)) {
                tainted_drop_principals.insert(*p);
            }
        }
        Self::close_principal_edges(&mut tainted_drop_principals, all_upcasts);

        let fn_ptr_wildcard = bytes_fn_ptr_sigs.contains(&None);
        if fn_ptr_wildcard {
            for f in &c.all_fn_ptr_str_fns {
                if cur_bytes.insert(f.clone()) {
                    changed = true;
                }
            }
            for st in c.static_fn_ptr_sigs.keys() {
                if bytes_statics.insert(st.clone()) {
                    changed = true;
                }
            }
        } else {
            for sig_key in &bytes_fn_ptr_sigs {
                if let Some(fns) = c.fn_ptr_str_fns_by_sig.get(sig_key) {
                    for f in fns {
                        if cur_bytes.insert(f.clone()) {
                            changed = true;
                        }
                    }
                }
            }
            for (st, sigs) in &c.static_fn_ptr_sigs {
                if sigs
                    .iter()
                    .any(|sk| sk.is_none() || bytes_fn_ptr_sigs.contains(sk))
                    && bytes_statics.insert(st.clone())
                {
                    changed = true;
                }
            }
        }

        let mut bytes_vt_principals: BTreeSet<Option<DefinitionId>> = BTreeSet::new();
        for &vt_idx in &bytes_vtables {
            bytes_vt_principals.insert(c.vtables[vt_idx].principal);
        }
        Self::close_principal_edges(&mut bytes_vt_principals, all_upcasts);

        CouplingStep {
            changed,
            vtable_principals: bytes_vtable_principals,
            virtual_slots: bytes_virtual_slots,
            bytes_vtables,
            bytes_vt_principals,
            tainted_drop_principals,
            fn_ptr_sigs: bytes_fn_ptr_sigs,
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "interprocedural host-str fixpoint closure over global coupling, direct/hot/loop/str-hash edges, and export/drop-glue uniformity"
    )]
    fn run_fixpoint(
        &self,
        seed: &BTreeSet<JsName>,
        policy: LoopTaintPolicy<'_>,
    ) -> FixpointOutcome {
        let mut cur_bytes = seed.clone();
        let mut bytes_statics = self.coupling.seed_bytes_statics.clone();
        let mut all_upcasts = self.coupling.vtable_super_edges.clone();
        for scan in self.scans.values() {
            all_upcasts.extend(scan.dyn_upcasts.iter().copied());
        }

        // Fixpoint closure enforcing one-way `H -> B`, uniform `JsExport`, static/repr/vtable/
        // fn-ptr consistency, and non-hot bridgeability.
        loop {
            let mut changed = false;

            let CouplingStep {
                changed: g_changed,
                vtable_principals: bytes_vtable_principals,
                virtual_slots: bytes_virtual_slots,
                bytes_vtables,
                bytes_vt_principals,
                tainted_drop_principals,
                fn_ptr_sigs: bytes_fn_ptr_sigs,
            } = self.propagate_global_coupling(&mut cur_bytes, &mut bytes_statics, &all_upcasts);
            changed |= g_changed;

            let vtable_wildcard = bytes_vtable_principals.contains(&None);
            let vt_principal_wildcard = bytes_vt_principals.contains(&None);
            let drop_wildcard = tainted_drop_principals.contains(&None);
            let fn_ptr_wildcard = bytes_fn_ptr_sigs.contains(&None);

            let mut bytes_repr_callees: BTreeSet<JsName> =
                self.coupling.seed_bytes_repr_callees.clone();
            let mut bytes_repr_types: BTreeSet<TypeId> =
                self.coupling.seed_bytes_repr_types.clone();
            let mut bytes_opaque_types: BTreeSet<TypeId> = BTreeSet::new();
            for b in &cur_bytes {
                if let Some(s) = self.scans.get(b) {
                    bytes_repr_callees.extend(s.str_repr_callees.iter().cloned());
                    bytes_repr_types.extend(s.str_repr_types.iter().copied());
                    bytes_opaque_types.extend(s.opaque_transfer_types.iter().copied());
                }
            }

            for (caller, scan) in self.scans {
                if !cur_bytes.contains(caller) {
                    let hit_vtable = if vtable_wildcard {
                        !scan.virtual_principals.is_empty()
                            || !scan.virtual_slot_calls.is_empty()
                            || !scan.str_unsize_principals.is_empty()
                            || !scan.str_concrete_unsizes.is_empty()
                            || !scan.dyn_drop_principals.is_empty()
                    } else {
                        ((vt_principal_wildcard
                            && (!scan.virtual_principals.is_empty()
                                || !scan.str_unsize_principals.is_empty()))
                            || scan
                                .virtual_principals
                                .iter()
                                .chain(scan.str_unsize_principals.iter())
                                .any(|p| {
                                    bytes_vtable_principals.contains(p)
                                        || bytes_vt_principals.contains(p)
                                })
                            || scan
                                .dyn_drop_principals
                                .iter()
                                .any(|p| bytes_vtable_principals.contains(p)))
                            || scan.virtual_slot_calls.iter().any(|call| {
                                bytes_vtable_principals.contains(&Some(call.principal))
                                    || bytes_virtual_slots.contains(call)
                            })
                            || scan.str_concrete_unsizes.iter().any(|&(p, concrete)| {
                                bytes_vtable_principals.contains(&Some(p))
                                    || match self
                                        .coupling
                                        .vtable_by_principal_concrete
                                        .get(&(p, concrete))
                                    {
                                        Some(vt_indices) => {
                                            vt_indices.iter().any(|idx| bytes_vtables.contains(idx))
                                        }
                                        None => {
                                            bytes_vt_principals.contains(&Some(p))
                                                || bytes_virtual_slots
                                                    .iter()
                                                    .any(|call| call.principal == p)
                                        }
                                    }
                            })
                    };
                    let hit_dyn_drop = if drop_wildcard {
                        !scan.dyn_drop_principals.is_empty()
                    } else {
                        scan.dyn_drop_principals
                            .iter()
                            .any(|p| p.is_none() || tainted_drop_principals.contains(p))
                    };
                    let hit_fn_ptr = if fn_ptr_wildcard {
                        !scan.str_fn_ptr_sigs.is_empty() || !scan.str_fn_ptrs.is_empty()
                    } else {
                        scan.str_fn_ptr_sigs
                            .iter()
                            .any(|sk| bytes_fn_ptr_sigs.contains(sk))
                            || scan.str_fn_ptrs.keys().any(|f| cur_bytes.contains(f))
                    };
                    if scan.str_statics.iter().any(|st| bytes_statics.contains(st))
                        || scan
                            .str_repr_callees
                            .iter()
                            .any(|rc| bytes_repr_callees.contains(rc))
                        || scan
                            .str_repr_types
                            .iter()
                            .any(|rt| bytes_repr_types.contains(rt))
                        || scan
                            .opaque_transfer_types
                            .iter()
                            .any(|ot| bytes_opaque_types.contains(ot))
                        || scan.coupled_items.iter().any(|ci| {
                            cur_bytes.contains(ci) && self.callee_carries_str_or_erased_ptr(ci)
                        })
                        || hit_vtable
                        || hit_dyn_drop
                        || hit_fn_ptr
                    {
                        if host_str_debug_verbose() {
                            eprintln!(
                                "[host-str]   taint(pass={}) {} via static={} repr_callee={} repr_ty={} opaque_ty={} coupled={} vtable={} dyn_drop={} fn_ptr={}",
                                policy.pass_num(),
                                caller.as_str(),
                                scan.str_statics.iter().any(|st| bytes_statics.contains(st)),
                                scan.str_repr_callees.iter().any(|rc| bytes_repr_callees.contains(rc)),
                                scan.str_repr_types.iter().any(|rt| bytes_repr_types.contains(rt)),
                                scan.opaque_transfer_types.iter().any(|ot| bytes_opaque_types.contains(ot)),
                                scan.coupled_items.iter().any(|ci| {
                                    cur_bytes.contains(ci) && self.callee_carries_str_or_erased_ptr(ci)
                                }),
                                hit_vtable,
                                hit_dyn_drop,
                                hit_fn_ptr,
                            );
                        }
                        cur_bytes.insert(caller.clone());
                        changed = true;
                        continue;
                    }
                    let relax_uncond_loop = policy.relaxes_uncond_loop_for(caller);
                    for (callee, hotness) in &scan.direct_calls {
                        if !cur_bytes.contains(callee) || !self.callee_carries_str(callee) {
                            continue;
                        }
                        let relax_hash_edge = policy.relaxes_str_hash_callee()
                            && self.is_bridgeable_str_hash_callee(callee);
                        let hot_taint = if relax_hash_edge {
                            false
                        } else {
                            match hotness {
                                CallHotness::Cold | CallHotness::ColdUnconditional => false,
                                CallHotness::ConditionalInLoop => {
                                    policy.taints_conditional_in_loop()
                                }
                                CallHotness::UnconditionalInLoop => !relax_uncond_loop,
                            }
                        };
                        if hot_taint || self.bridge_spec(callee).is_none() {
                            if host_str_debug_verbose() {
                                eprintln!(
                                    "[host-str]   taint(pass={}) {} via callee {} (hot={:?}, bridge={})",
                                    policy.pass_num(),
                                    caller.as_str(),
                                    callee.as_str(),
                                    hotness,
                                    self.bridge_spec(callee).is_some(),
                                );
                            }
                            cur_bytes.insert(caller.clone());
                            changed = true;
                            break;
                        }
                    }
                } else {
                    for coupled in &scan.coupled_items {
                        if !cur_bytes.contains(coupled)
                            && self.scans.contains_key(coupled)
                            && self.callee_carries_str_or_erased_ptr(coupled)
                        {
                            cur_bytes.insert(coupled.clone());
                            changed = true;
                        }
                    }
                    for (callee, _) in &scan.direct_calls {
                        if !cur_bytes.contains(callee)
                            && self.scans.contains_key(callee)
                            && self.callee_carries_str(callee)
                        {
                            if host_str_debug_verbose() && policy.pass_num() == 1 {
                                eprintln!(
                                    "[host-str]   taint-downward(pass=1) {} -> {}",
                                    caller.as_str(),
                                    callee.as_str()
                                );
                            }
                            cur_bytes.insert(callee.clone());
                            changed = true;
                        }
                    }
                }
            }

            if self.propagate_unconditional_h2b_helpers(&mut cur_bytes, policy) {
                changed = true;
            }

            let any_bytes_marshal = cur_bytes.iter().any(|n| self.is_marshal_or_export(n));
            if any_bytes_marshal {
                for name in self.scans.keys() {
                    if !cur_bytes.contains(name) && self.is_marshal_or_export(name) {
                        cur_bytes.insert(name.clone());
                        changed = true;
                    }
                }
            }

            if !changed {
                break;
            }
        }

        let mut host_items: BTreeSet<JsName> = BTreeSet::new();
        let mut has_any_win = false;
        let mut has_real_str_in_host = false;
        let mut host_wins_preserved = 0usize;
        for (name, scan) in self.scans {
            // Only assign `HostUtf16` to items that actually touch real strings (`&str`, `String`,
            // or `$loc`). String-free `&[u8]` parsers remain `Bytes` so `bstr_abi` /
            // `byte_view_analysis` keep firing on them even if they accept `dyn Fn` / `fn(...)`.
            if scan.str_presence.has_real_str() && !cur_bytes.contains(name) {
                host_items.insert(name.clone());
                has_real_str_in_host = true;
                if scan.has_host_win {
                    has_any_win = true;
                    host_wins_preserved += 1;
                }
            }
        }
        // Promote non-`Bytes` string statics reachable from `host_items` into `host_items` so
        // `lower_static` lowers their string initializers as `HostUtf16`.
        let mut pending_statics: Vec<JsName> = host_items
            .iter()
            .filter_map(|n| self.scans.get(n))
            .flat_map(|s| s.str_statics.iter().cloned())
            .filter(|st| self.coupling.static_str_items.contains(st) && !bytes_statics.contains(st))
            .collect();
        while let Some(st) = pending_statics.pop() {
            if host_items.insert(st.clone()) {
                if let Some(deps) = self.coupling.static_str_deps.get(&st) {
                    for dep in deps {
                        if !bytes_statics.contains(dep) && !host_items.contains(dep) {
                            pending_statics.push(dep.clone());
                        }
                    }
                }
            }
        }
        cur_bytes.extend(bytes_statics);

        let any_bytes_marshal = cur_bytes.iter().any(|n| self.is_marshal_or_export(n));
        FixpointOutcome {
            bytes_items: cur_bytes,
            host_items,
            has_any_win,
            has_real_str_in_host,
            any_bytes_marshal,
            host_wins_preserved,
        }
    }

    fn collect_h2b_adapters(
        &self,
        host_items: &BTreeSet<JsName>,
        bytes_items: &BTreeSet<JsName>,
    ) -> Option<BTreeMap<JsName, HostToBytesAdapter>> {
        let mut h2b_adapters: BTreeMap<JsName, HostToBytesAdapter> = BTreeMap::new();
        for name in host_items {
            let Some(scan) = self.scans.get(name) else {
                continue;
            };
            for (callee, _) in &scan.direct_calls {
                if bytes_items.contains(callee) && self.callee_carries_str(callee) {
                    let spec = self.bridge_spec(callee)?;
                    let needs_conv = spec.caller_location
                        || spec.result != HostBridgeKind::Pass
                        || spec.params.iter().any(|&p| p != HostBridgeKind::Pass);
                    if needs_conv {
                        h2b_adapters.insert(callee.clone(), spec);
                    }
                }
            }
        }
        Some(h2b_adapters)
    }
}

fn record_fn_ptr_target(
    coupling: &mut GlobalStrCoupling,
    fname: &JsName,
    sig_key: Option<FnPtrSigKey>,
) {
    coupling.all_fn_ptr_str_fns.insert(fname.clone());
    coupling
        .fn_ptr_str_fns_by_sig
        .entry(sig_key.clone())
        .or_default()
        .insert(fname.clone());
    coupling
        .fn_ptr_sigs_of_fn
        .entry(fname.clone())
        .or_default()
        .insert(sig_key);
}

fn collect_global_str_coupling(
    table: &BTreeMap<JsName, LinkItem>,
    repr_bodies: &BTreeMap<JsName, NativeBody>,
    scans: &BTreeMap<JsName, FuncScan>,
) -> GlobalStrCoupling {
    let mut c = GlobalStrCoupling {
        static_str_items: BTreeSet::new(),
        seed_bytes_statics: BTreeSet::new(),
        seed_bytes_fns: BTreeSet::new(),
        seed_bytes_vtable_principals: BTreeSet::new(),
        static_str_deps: BTreeMap::new(),
        static_fn_ptrs: BTreeMap::new(),
        static_fn_ptr_sigs: BTreeMap::new(),
        static_vtable_principals: BTreeMap::new(),
        vtable_method_str_fns_by_principal: BTreeMap::new(),
        vtable_drop_str_fns_by_principal: BTreeMap::new(),
        all_vtable_method_str_fns: BTreeSet::new(),
        all_vtable_drop_str_fns: BTreeSet::new(),
        vtables: Vec::new(),
        vtable_by_principal_concrete: BTreeMap::new(),
        vtable_super_edges: Vec::new(),
        fn_ptr_str_fns_by_sig: BTreeMap::new(),
        fn_ptr_sigs_of_fn: BTreeMap::new(),
        all_fn_ptr_str_fns: BTreeSet::new(),
        seed_bytes_repr_callees: BTreeSet::new(),
        seed_bytes_repr_types: BTreeSet::new(),
    };

    let mut rc_from_box_str_items: Vec<(&JsName, &LinkItem)> = Vec::new();

    // Pass A: identify all string-carrying statics, bytes-requiring repr bodies, and vtable entries.
    for (name, item) in table {
        if repr_bodies.contains_key(name) && repr_body_requires_bytes(item) {
            if is_rc_from_box_str(item) {
                rc_from_box_str_items.push((name, item));
            } else {
                c.seed_bytes_repr_callees.insert(name.clone());
                c.seed_bytes_repr_types.extend(repr_body_str_adts(item));
            }
        }
        if let Some(sty) = static_item_ty(item) {
            if item
                .jir
                .interns()
                .is_some_and(|si| ty_carries_js_str(&si.types, sty))
            {
                c.static_str_items.insert(name.clone());
                if item.linkage.is_exported() {
                    c.seed_bytes_statics.insert(name.clone());
                }
            }
        }
        if let Some(Body::Vtable(vt)) = item.jir.body() {
            if let Some(interns) = item.jir.interns() {
                let concrete_has_str = ty_carries_js_str(&interns.types, vt.concrete);
                let mut vt_str_methods = Vec::new();
                let mut vt_str_drop = None;
                let mut vt_slot_sigs = BTreeMap::new();
                if let Some(dg) = &vt.drop_in_place {
                    if let Some(mname) = interns.str(dg.link_name) {
                        let jn = JsName::new(mname.to_owned());
                        let is_noop_str_drop =
                            table.get(&jn).is_some_and(is_noop_native_string_drop_glue);
                        if !is_noop_str_drop
                            && (concrete_has_str || table.get(&jn).is_some_and(sig_carries_js_str))
                        {
                            c.all_vtable_drop_str_fns.insert(jn.clone());
                            c.vtable_drop_str_fns_by_principal
                                .entry(vt.trait_ref)
                                .or_default()
                                .insert(jn.clone());
                            vt_str_drop = Some(jn);
                        }
                    }
                }
                for (abs_slot, m) in vt.enumerated_methods() {
                    match m {
                        VtableMethod::Method(target) => {
                            if let Some(mname) = interns.str(target.link_name) {
                                let jn = JsName::new(mname.to_owned());
                                let method_item = table.get(&jn);
                                if concrete_has_str || method_item.is_some_and(sig_carries_js_str) {
                                    c.all_vtable_method_str_fns.insert(jn.clone());
                                    c.vtable_method_str_fns_by_principal
                                        .entry(vt.trait_ref)
                                        .or_default()
                                        .insert(jn.clone());
                                    vt_str_methods.push(jn);
                                }
                                if let Some(principal) = vt.trait_ref {
                                    let slot_sig = method_item
                                        .and_then(|it| it.jir.fn_signature().zip(it.jir.interns()))
                                        .and_then(|(sig, ci)| {
                                            unpack_virtual_slot_sig(
                                                principal, abs_slot, sig, &ci.types,
                                            )
                                        });
                                    vt_slot_sigs.insert(abs_slot, slot_sig);
                                }
                            }
                        }
                        VtableMethod::TraitVPtr(super_sym) => {
                            let super_p = interns
                                .str(*super_sym)
                                .and_then(|s| table.get(&JsName::new(s.to_owned())))
                                .and_then(|si| match si.jir.body() {
                                    Some(Body::Vtable(svt)) => Some(svt.trait_ref),
                                    _ => None,
                                });
                            if let Some(sp) = super_p {
                                c.vtable_super_edges.push((vt.trait_ref, sp));
                            } else {
                                c.vtable_super_edges.push((vt.trait_ref, None));
                                vt_slot_sigs.insert(abs_slot, None);
                            }
                        }
                        VtableMethod::Vacant => {}
                    }
                }
                if !vt_str_methods.is_empty() || vt_str_drop.is_some() {
                    let vt_idx = c.vtables.len();
                    let concrete_peeled = interns.types.peeled(vt.concrete);
                    c.vtables.push(VtableEntry {
                        principal: vt.trait_ref,
                        str_methods: vt_str_methods,
                        str_drop: vt_str_drop,
                        slot_sigs: vt_slot_sigs,
                    });
                    if let Some(principal) = vt.trait_ref {
                        c.vtable_by_principal_concrete
                            .entry((principal, concrete_peeled))
                            .or_default()
                            .push(vt_idx);
                    }
                }
            }
        }
    }

    // Pass B: walk static initializers for cross-static, fn-ptr, and vtable dependencies.
    for (name, item) in table {
        let Some(Body::Static(sb)) = item.jir.body() else {
            continue;
        };
        let Some(interns) = item.jir.interns() else {
            if c.static_str_items.contains(name) {
                c.seed_bytes_statics.insert(name.clone());
            }
            continue;
        };
        let is_str_static = c.static_str_items.contains(name);
        let _ = visit_const_tree_refs(&sb.init, &mut |r| {
            match r {
                ConstTreeRef::Global(GlobalReference::Static(dep))
                | ConstTreeRef::StaticAccess(dep) => {
                    if let Some(d) = interns.str(dep.link_name) {
                        let dname = JsName::new(d.to_owned());
                        if c.static_str_items.contains(&dname) {
                            if is_str_static {
                                c.static_str_deps
                                    .entry(name.clone())
                                    .or_default()
                                    .insert(dname.clone());
                                c.static_str_deps
                                    .entry(dname)
                                    .or_default()
                                    .insert(name.clone());
                            } else {
                                // Type-erased non-string static pointing at a string static:
                                // fail closed so the referenced static stays `Bytes`.
                                c.seed_bytes_statics.insert(dname);
                            }
                        }
                    }
                }
                ConstTreeRef::Global(GlobalReference::Function(target)) => {
                    if let Some(f) = interns.str(target.link_name) {
                        let fname = JsName::new(f.to_owned());
                        if let Some(titem) = table.get(&fname).filter(|i| sig_carries_js_str(i)) {
                            let sk = fn_sig_key_of_item(titem);
                            record_fn_ptr_target(&mut c, &fname, sk.clone());
                            if is_str_static {
                                c.static_fn_ptrs
                                    .entry(name.clone())
                                    .or_default()
                                    .insert(fname);
                                c.static_fn_ptr_sigs
                                    .entry(name.clone())
                                    .or_default()
                                    .insert(sk);
                            } else {
                                // Type-erased non-string static holding a string-carrying fn ptr:
                                // fail closed by seeding that fn target into Bytes.
                                c.seed_bytes_fns.insert(fname);
                            }
                        }
                    }
                }
                ConstTreeRef::Vtable(vt_sym) => {
                    let principal = interns
                        .str(vt_sym)
                        .and_then(|s| table.get(&JsName::new(s.to_owned())))
                        .and_then(|vi| match vi.jir.body() {
                            Some(Body::Vtable(vt)) => Some(vt.trait_ref),
                            _ => None,
                        });
                    if is_str_static {
                        if let Some(p) = principal {
                            c.static_vtable_principals
                                .entry(name.clone())
                                .or_default()
                                .insert(p);
                        } else {
                            c.seed_bytes_statics.insert(name.clone());
                        }
                    } else {
                        // Type-erased non-string static holding a vtable: fail closed on that
                        // vtable's principal (or wildcard `None` if unresolved).
                        c.seed_bytes_vtable_principals.insert(principal.flatten());
                    }
                }
                ConstTreeRef::Global(GlobalReference::Type(_)) => {}
            }
            ControlFlow::<()>::Continue(())
        });
    }

    // Pass C: index function-pointer targets with their own exact signature keys (never
    // cross-associating unrelated fn pointers taken in the same function).
    for scan in scans.values() {
        for (fname, sigs) in &scan.str_fn_ptrs {
            let item_key = table.get(fname).and_then(fn_sig_key_of_item);
            record_fn_ptr_target(&mut c, fname, item_key);
            for sk in sigs {
                record_fn_ptr_target(&mut c, fname, sk.clone());
            }
        }
    }

    // Fail closed for `RcFromBox(Box<str>)` whenever its `Bytes`-only `NativeBody` is reachable
    // indirectly (export, root, vtable, fn pointer, static fn pointer, coupled host helper, or
    // non-inlineable call). Direct 1-arg calls lower inline via `__rt.fstr_out` under `HostUtf16`.
    for (name, item) in rc_from_box_str_items {
        let native_body_live = item.linkage.is_exported()
            || item.linkage.is_root()
            || c.all_vtable_method_str_fns.contains(name)
            || c.all_vtable_drop_str_fns.contains(name)
            || c.all_fn_ptr_str_fns.contains(name)
            || c.static_fn_ptrs.values().any(|fns| fns.contains(name))
            || scans
                .values()
                .any(|s| s.coupled_items.contains(name) || s.str_repr_callees.contains(name));
        if native_body_live {
            c.seed_bytes_fns.insert(name.clone());
            c.seed_bytes_repr_callees.insert(name.clone());
            c.seed_bytes_repr_types.extend(repr_body_str_adts(item));
        }
    }

    c
}

/// Borrowed whole-program inputs for [`compute_host_str_region`].
pub(crate) struct HostStrRegionInput<'a, F> {
    pub(crate) table: &'a BTreeMap<JsName, LinkItem>,
    pub(crate) funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    pub(crate) repr_bodies: &'a BTreeMap<JsName, NativeBody>,
    pub(crate) item_index: &'a ItemIndex,
    pub(crate) drop_glue: &'a DropGlueIndex,
    pub(crate) native_string_enabled: bool,
    pub(crate) native_vec_enabled: bool,
    pub(crate) string_capacity_observed: bool,
}

/// Computes whether the program (or a cleanly partitioned region of it) can lower `&str` and
/// `NativeString.s` as well-formed JS UTF-16 strings (`StrWireRepr::HostUtf16`).
pub(crate) fn compute_host_str_region<F: Borrow<Func>>(
    input: HostStrRegionInput<'_, F>,
) -> HostStrRegion {
    let HostStrRegionInput {
        table,
        funcs,
        repr_bodies,
        item_index,
        drop_glue,
        native_string_enabled,
        native_vec_enabled,
        string_capacity_observed,
    } = input;
    if !native_string_enabled || string_capacity_observed || !env_enabled() {
        return HostStrRegion::Disabled;
    }

    let scan_env = ScanEnv {
        table_map: table,
        repr_bodies,
        item_index,
        drop_glue,
        native_vec_enabled,
        // `monolithic.rs` and `thin_lto/stage2/abi.rs` keep `EncodeUtf16` in `abi_opaque_types`
        // whenever `native_string_enabled && !fat_str`, even when whole-program `Utf16StrPlan`
        // declines.
        encode_utf16_opaque: true,
    };

    let mut scans: BTreeMap<JsName, FuncScan> = BTreeMap::new();
    let mut bytes_items: BTreeSet<JsName> = BTreeSet::new();

    for (name, res) in funcs {
        let Some(item) = table.get(name) else {
            continue;
        };
        if repr_bodies.contains_key(name) {
            continue;
        }
        match res {
            Ok(f) => {
                let scan = scan_func(item, f.borrow(), &scan_env);
                if scan.requires_bytes {
                    bytes_items.insert(name.clone());
                }
                scans.insert(name.clone(), scan);
            }
            Err(_) => {
                if sig_carries_js_str(item) {
                    bytes_items.insert(name.clone());
                }
            }
        }
    }

    // Exclude provably dead host/map marker stubs that are referenced ONLY by unconditionally
    // intercepted `CallSemantic::Host` calls (never exported/root, never called via ordinary or
    // standard semantics, never in vtables/statics/fn-ptrs/coupled helpers). Their unreachable
    // Rust stub bodies never run and must not seed `bytes_items` or `bytes_repr_types`.
    let mut all_host_intercepted: BTreeSet<JsName> = BTreeSet::new();
    let mut live_non_host_targets: BTreeSet<JsName> = BTreeSet::new();
    for (name, item) in table {
        if item.linkage.is_exported() || item.linkage.is_root() {
            live_non_host_targets.insert(name.clone());
        }
        if let (Some(Body::Vtable(vt)), Some(vci)) = (item.jir.body(), item.jir.interns()) {
            if let Some(dg) = &vt.drop_in_place {
                if let Some(m) = vci.str(dg.link_name) {
                    live_non_host_targets.insert(JsName::new(m.to_owned()));
                }
            }
            for m in &vt.methods {
                if let VtableMethod::Method(target) = m {
                    if let Some(mn) = vci.str(target.link_name) {
                        live_non_host_targets.insert(JsName::new(mn.to_owned()));
                    }
                }
            }
        } else if let (Some(Body::Static(stat)), Some(sci)) = (item.jir.body(), item.jir.interns())
        {
            let _ = visit_const_tree_refs(&stat.init, &mut |r| {
                if let ConstTreeRef::Global(GlobalReference::Function(target)) = r {
                    if let Some(f) = sci.str(target.link_name) {
                        live_non_host_targets.insert(JsName::new(f.to_owned()));
                    }
                }
                ControlFlow::<()>::Continue(())
            });
        }
    }
    for scan in scans.values() {
        all_host_intercepted.extend(scan.host_intercepted_callees.iter().cloned());
        for (callee, _) in &scan.direct_calls {
            live_non_host_targets.insert(callee.clone());
        }
        live_non_host_targets.extend(scan.coupled_items.iter().cloned());
        live_non_host_targets.extend(scan.str_fn_ptrs.keys().cloned());
    }
    for stub in all_host_intercepted {
        if !live_non_host_targets.contains(&stub) {
            scans.remove(&stub);
            bytes_items.remove(&stub);
        }
    }

    // Seed `core` formatters invoked from diverging formatted `&str` `panic_fmt` calls into
    // `bytes_items` so they always expect UTF-8 byte-strings matching `__rt.bstr_in`.
    for scan in scans.values() {
        bytes_items.extend(scan.div_panic_bytes_formatters.iter().cloned());
    }

    // If a `#[track_caller]` item is called by any string-free function (which stays `Bytes`),
    // keep that `#[track_caller]` item in `bytes_items` so `$loc.file` matches at every call site.
    let string_free_callers: BTreeSet<JsName> = scans
        .iter()
        .filter(|(_, s)| !s.str_presence.has_real_str())
        .map(|(n, _)| n.clone())
        .collect();
    for caller in &string_free_callers {
        if let Some(scan) = scans.get(caller) {
            for (callee, _) in &scan.direct_calls {
                if table
                    .get(callee)
                    .and_then(|i| i.jir.fn_signature())
                    .is_some_and(|sig| sig.abi.caller_location)
                {
                    bytes_items.insert(callee.clone());
                }
            }
        }
    }

    let coupling = collect_global_str_coupling(table, repr_bodies, &scans);
    let fp = RegionFixpointCx {
        table,
        scans: &scans,
        coupling: &coupling,
    };

    // Pass 1: strict non-hot `$h2b` bridging (taints both unconditional and conditional loop
    // calls). Pure-Rust programs activate directly on Pass 1 with zero in-loop `$h2b` bridges;
    // Pass 2/3 only run when strict taint poisoned a `JsExport`/host-win item so parser loops
    // without host wins never pay per-iteration `$h2b` conversions.
    let outcome_poisoned_win = |out: &FixpointOutcome| -> bool {
        out.any_bytes_marshal
            || scans
                .iter()
                .any(|(n, s)| s.has_host_win && !s.requires_bytes && out.bytes_items.contains(n))
    };
    let candidate_improves = |prev: &FixpointOutcome, cand: &FixpointOutcome| -> bool {
        cand.has_any_win
            && cand.has_real_str_in_host
            && !cand.host_items.is_empty()
            && ((!prev.has_any_win || !prev.has_real_str_in_host || prev.host_items.is_empty())
                || (prev.any_bytes_marshal && !cand.any_bytes_marshal)
                || cand.host_wins_preserved > prev.host_wins_preserved)
    };
    let mut outcome = fp.run_fixpoint(&bytes_items, LoopTaintPolicy::Strict);
    if outcome_poisoned_win(&outcome) {
        let pass2 = fp.run_fixpoint(&bytes_items, LoopTaintPolicy::RelaxConditional);
        if candidate_improves(&outcome, &pass2) {
            outcome = pass2;
        }
    }
    // Pass 3: when a `JsExport`/host-win item is still poisoned via a non-bridgeable signature
    // into a cold-only error-reporting helper that loops over a bridgeable `Bytes` formatter,
    // allow `$h2b` bridging inside that cold-only helper (first strictly `Cold`-only callees,
    // then `Cold`/`ConditionalInLoop`-only callees without host wins) so hot callers stay in
    // `HostUtf16` with zero `$h2b` overhead on the valid path.
    if outcome_poisoned_win(&outcome) {
        let cold_strict = fp.cold_only_callees(true);
        if !cold_strict.is_empty() {
            let pass3a =
                fp.run_fixpoint(&bytes_items, LoopTaintPolicy::RelaxColdOnly(&cold_strict));
            if candidate_improves(&outcome, &pass3a) {
                outcome = pass3a;
            }
        }
    }
    if outcome_poisoned_win(&outcome) {
        let cold_cond = fp.cold_only_callees(false);
        if !cold_cond.is_empty() {
            let pass3b = fp.run_fixpoint(&bytes_items, LoopTaintPolicy::RelaxColdOnly(&cold_cond));
            if candidate_improves(&outcome, &pass3b) {
                outcome = pass3b;
            }
        }
        // Pass 4: when a `JsExport`/host-win item is still poisoned via a loop-nested call into
        // `Hasher::write_str` / `<str as Hash>::hash` / `hash_map::make_hash`, allow a `$h2b`
        // adapter at that bridgeable string-hash boundary so hashing preserves exact UTF-8 byte
        // output while hot `HostUtf16` callers avoid host-boundary conversion churn.
        if outcome_poisoned_win(&outcome) {
            let pass4 = fp.run_fixpoint(
                &bytes_items,
                LoopTaintPolicy::RelaxColdAndStrHash(&cold_cond),
            );
            if candidate_improves(&outcome, &pass4) {
                outcome = pass4;
            }
        }
    }
    let FixpointOutcome {
        bytes_items,
        host_items,
        has_any_win,
        has_real_str_in_host,
        ..
    } = outcome;

    if host_items.is_empty() || !has_real_str_in_host {
        if host_str_debug_enabled() {
            eprintln!(
                "[host-str] disabled: host_items={} bytes_items={} has_win={has_any_win} has_real_str={has_real_str_in_host}",
                host_items.len(),
                bytes_items.len()
            );
        }
        return HostStrRegion::Disabled;
    }

    let Some(h2b_adapters) = fp.collect_h2b_adapters(&host_items, &bytes_items) else {
        return HostStrRegion::Disabled;
    };

    let any_bytes_str_item = bytes_items.iter().any(|b| {
        scans.get(b).is_some_and(|s| s.str_presence.touches_str())
            || table
                .get(b)
                .and_then(|i| static_item_ty(i).zip(i.jir.interns()))
                .is_some_and(|(sty, si)| ty_carries_js_str(&si.types, sty))
    });

    if !any_bytes_str_item
        && h2b_adapters.is_empty()
        && !scans.is_empty()
        && scans.keys().all(|k| host_items.contains(k))
    {
        if host_str_debug_enabled() {
            eprintln!(
                "[host-str] whole-program HostUtf16 ({} items)",
                host_items.len()
            );
        }
        return HostStrRegion::WholeProgram;
    }

    if host_str_debug_enabled() {
        eprintln!(
            "[host-str] partitioned HostUtf16: host_items={} bytes_items={} adapters={}",
            host_items.len(),
            bytes_items.len(),
            h2b_adapters.len()
        );
        if host_str_debug_verbose() {
            for name in &host_items {
                eprintln!("[host-str]   HOST: {}", name.as_str());
            }
            for (name, scan) in &scans {
                if scan.str_presence.touches_str() && bytes_items.contains(name) {
                    eprintln!(
                        "[host-str]   BYTES: {} (req={} reasons={:?} repr_tys={:?} coupled={:?} calls={})",
                        name.as_str(),
                        scan.requires_bytes,
                        scan.req_reasons,
                        scan.str_repr_types.iter().map(|t| t.0).collect::<Vec<_>>(),
                        scan.coupled_items
                            .iter()
                            .map(JsName::as_str)
                            .collect::<Vec<_>>(),
                        scan.direct_calls.len()
                    );
                }
            }
        }
    }

    HostStrRegion::Partitioned(Box::new(ActiveHostStrRegion {
        host_items,
        h2b_adapters,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::item::{ItemKind, ItemMap, Linkage};
    use crate::jir::origin::{CallerLocation, OriginId};
    use crate::jir::repr::{BlockTarget, FuncBuilder, SwitchCase};
    use crate::jir::semantic::{AbiSignature, DefinitionId, FnBody, InlineHint, Signature};
    use crate::jir::summary::ItemSummary;
    use crate::jir::types::{
        FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi,
        PinnedBoundary, StructCandidate, StructMeta, TypeDescriptor,
    };
    use mires_object::index_vec::IndexVec;
    use std::sync::Arc;

    fn mk_str_interns() -> (Interns, TypeId, TypeId, TypeId, TypeId, TypeId, TypeId) {
        let mut interns = Interns::new();
        let s_string = interns.intern_str("String");
        let s_len = interns.intern_str("len");

        let t_unit = TypeId(1);
        let t_u32 = TypeId(2);
        let t_bool = TypeId(3);
        let t_str = TypeId(4);
        let t_ref_str = TypeId(5);
        let t_string = TypeId(6);
        let t_ref_mut_string = TypeId(7);

        let mk = |id: TypeId, kind: TypeKind, size: u64, indirect: bool| {
            let int = matches!(kind, TypeKind::Integer { .. }).then_some(IntFacts {
                signed: false,
                width: IntWidth::W32,
            });
            TypeDescriptor {
                id,
                name: None,
                kind,
                layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.max(1)).unwrap()),
                js: JsFacts {
                    is_indirect: indirect,
                    shape: int.map_or(JsShape::Plain, JsShape::Int),
                    ..JsFacts::plain(id)
                },
            }
        };

        interns
            .types
            .insert(mk(t_unit, TypeKind::Tuple(Vec::new()), 0, false));
        interns.types.insert(mk(
            t_u32,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        interns.types.insert(mk(t_bool, TypeKind::Bool, 1, false));
        let mut str_d = mk(t_str, TypeKind::Str, 0, true);
        str_d.layout = LayoutFacts::unknown(false);
        interns.types.insert(str_d);
        interns.types.insert(mk(
            t_ref_str,
            TypeKind::Reference {
                pointee: t_str,
                mutable: false,
            },
            8,
            false,
        ));
        let string_d = mk(
            t_string,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_string,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_len),
                        ty: t_u32,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        candidate: StructCandidate::String,
                        ..StructMeta::default()
                    },
                },
            },
            12,
            true,
        );
        interns.types.insert(string_d);
        interns.types.insert(mk(
            t_ref_mut_string,
            TypeKind::Reference {
                pointee: t_string,
                mutable: true,
            },
            4,
            false,
        ));
        (
            interns,
            t_unit,
            t_u32,
            t_bool,
            t_ref_str,
            t_string,
            t_ref_mut_string,
        )
    }

    #[test]
    fn native_str_pop_and_const_zero_ops_stay_host_utf16_while_nonzero_requires_bytes() {
        let (mut interns, t_unit, t_u32, t_bool, t_ref_str, _t_string, t_ref_mut_string) =
            mk_str_interns();
        let sym = interns.intern_str("std_op");
        let callee_id = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 50,
            },
            instantiation: 0,
        };

        // 1. `NativeStrPop` stays HostUtf16.
        let mut pb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_ref_mut_string],
                result: t_unit,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let ps = pb.param(t_ref_mut_string, OriginId(0));
        pb.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: callee_id,
                    link_name: sym,
                },
                args: vec![ps],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeStrPop),
            },
            OriginId(0),
        );
        pb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let pop_fn = pb.finish();
        assert!(!func_locally_requires_bytes(&pop_fn, &interns));
        assert!(is_host_native_intercepted_op(
            StandardOperation::NativeStrPop,
            &[ps],
            None,
            &pop_fn,
            &interns,
            true,
        ));

        // 2. `StrIsCharBoundary(s, 0)` stays HostUtf16; `StrIsCharBoundary(s, 1)` requires Bytes.
        for (idx_bits, expect_bytes) in [(0u128, false), (1u128, true)] {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 2 + idx_bits as u64,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![t_ref_str],
                    result: t_bool,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let s = b.param(t_ref_str, OriginId(0));
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: idx_bits,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let res = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: callee_id,
                        link_name: sym,
                    },
                    args: vec![s, c],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::StrIsCharBoundary),
                },
                t_bool,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(res)));
            let f = b.finish();
            assert_eq!(func_locally_requires_bytes(&f, &interns), expect_bytes);
            assert_eq!(
                is_host_native_intercepted_op(
                    StandardOperation::StrIsCharBoundary,
                    &[s, c],
                    Some(res),
                    &f,
                    &interns,
                    true,
                ),
                !expect_bytes
            );
        }

        // 3. `NativeStrReplaceSlice(s, 0, 0, rep)` stays HostUtf16; `(0, 1)` requires Bytes.
        for (end_bits, expect_bytes) in [(0u128, false), (1u128, true)] {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 10 + end_bits as u64,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![t_ref_mut_string, t_ref_str],
                    result: t_unit,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let s = b.param(t_ref_mut_string, OriginId(0));
            let rep = b.param(t_ref_str, OriginId(0));
            let c0 = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let c1 = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: end_bits,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: callee_id,
                        link_name: sym,
                    },
                    args: vec![s, c0, c1, rep],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeStrReplaceSlice),
                },
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            let f = b.finish();
            assert_eq!(func_locally_requires_bytes(&f, &interns), expect_bytes);
            assert_eq!(
                is_host_native_intercepted_op(
                    StandardOperation::NativeStrReplaceSlice,
                    &[s, c0, c1, rep],
                    None,
                    &f,
                    &interns,
                    true,
                ),
                !expect_bytes
            );
        }
    }

    enum CallerBranchMode {
        LoopVaryingConditional,
        LoopInvariantConditional,
        Unconditional,
    }

    fn build_loop_h2b_caller(
        export_id: ItemId,
        helper_id: ItemId,
        sym_helper: mires_object::jir::interns::StrId,
        t_u32: TypeId,
        t_ref_str: TypeId,
        mode: CallerBranchMode,
    ) -> Func {
        let sig = Signature {
            arguments: vec![t_u32, t_ref_str],
            result: t_ref_str,
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
        };
        let mut cb = FuncBuilder::new(export_id, sig);
        let n = cb.param(t_u32, OriginId(0));
        let s = cb.param(t_ref_str, OriginId(0));
        let hdr = cb.block();
        let iter_v = cb.block_param(hdr, t_u32, OriginId(0));
        let body = cb.block();
        let cold = cb.block();
        let latch = cb.block();
        let exit = cb.block();
        cb.terminate(
            FuncBuilder::ENTRY,
            RTerm::Goto(BlockTarget::new(hdr, vec![n])),
        );
        cb.terminate(
            hdr,
            RTerm::Switch {
                scrut: iter_v,
                scrut_ty: t_u32,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(body),
            },
        );
        let (call_block, guard_scrut) = match mode {
            CallerBranchMode::LoopVaryingConditional => (cold, iter_v),
            CallerBranchMode::LoopInvariantConditional => (cold, n),
            CallerBranchMode::Unconditional => (body, iter_v),
        };
        let _res = cb.op(
            call_block,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: helper_id,
                    link_name: sym_helper,
                },
                args: vec![s],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            t_ref_str,
            OriginId(0),
        );
        cb.terminate(
            body,
            RTerm::Switch {
                scrut: guard_scrut,
                scrut_ty: t_u32,
                cases: vec![SwitchCase::bare(1, cold)],
                default: BlockTarget::bare(latch),
            },
        );
        cb.terminate(cold, RTerm::Goto(BlockTarget::bare(latch)));
        let one = cb.op(
            latch,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            t_u32,
            OriginId(0),
        );
        let next_v = cb.op(
            latch,
            OpKind::Binary {
                op: BinaryOp::Sub,
                l: iter_v,
                r: one,
                ty: t_u32,
            },
            t_u32,
            OriginId(0),
        );
        cb.terminate(latch, RTerm::Goto(BlockTarget::new(hdr, vec![next_v])));
        cb.terminate(exit, RTerm::Return(Some(s)));
        cb.finish()
    }

    fn mk_test_str_link_item(
        name: &str,
        id: ItemId,
        sig: Signature,
        shared: &Arc<Interns>,
        exported: bool,
    ) -> LinkItem {
        let mut it = LinkItem {
            name: JsName::new(name.to_owned()),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: if exported {
                Linkage::exported(JsName::new(name.to_owned()))
            } else {
                Linkage::internal()
            },
            debug_path: String::new(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        };
        let body = Body::Function(FnBody {
            item: id,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: if exported {
                BodySemantic::JsExport
            } else {
                BodySemantic::Ordinary
            },
            signature: sig,
        });
        let summary = ItemSummary::synthetic_available(JsName::from(name), Some(id));
        it.jir = crate::item::LinkJir::from_decoded(
            summary,
            body,
            crate::jir::origin::OriginTable::empty(mires_object::jir::interns::StrId(0)),
            shared.clone(),
        );
        it
    }

    #[test]
    fn conditional_loop_h2b_fallback_preserves_host_region_while_unconditional_taints() {
        let (mut interns, _t_unit, t_u32, _t_bool, t_ref_str, t_string, _t_ref_mut_string) =
            mk_str_interns();
        let sym_helper = interns.intern_str("bytes_helper");
        let sym_byte_at = interns.intern_str("str_byte_at");

        let helper_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 100,
            },
            instantiation: 0,
        };
        let export_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 101,
            },
            instantiation: 0,
        };
        let byte_at_id = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 102,
            },
            instantiation: 0,
        };

        // Bridgeable `bytes_helper(&str) -> &str` that internally calls `StrByteAt`.
        let helper_sig = Signature {
            arguments: vec![t_ref_str],
            result: t_ref_str,
            abi: AbiSignature {
                parameters: 1,
                inline: InlineHint::None,
                ..AbiSignature::default()
            },
        };
        let mut hb = FuncBuilder::new(helper_id, helper_sig.clone());
        let hs = hb.param(t_ref_str, OriginId(0));
        let idx = hb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            t_u32,
            OriginId(0),
        );
        let _b = hb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: byte_at_id,
                    link_name: sym_byte_at,
                },
                args: vec![hs, idx],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::StrByteAt),
            },
            t_u32,
            OriginId(0),
        );
        hb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(hs)));
        let helper_func = hb.finish();
        assert!(is_sig_h2b_bridgeable(&helper_sig, &interns.types));

        let shared = Arc::new(interns);
        let export_name = JsName::new("export_entry".to_owned());
        let helper_name = JsName::new("bytes_helper".to_owned());
        let _ = t_string;
        let run_region = |table: &BTreeMap<JsName, LinkItem>, caller: &Func| {
            let funcs = BTreeMap::from([
                (export_name.clone(), Ok(caller)),
                (helper_name.clone(), Ok(&helper_func)),
            ]);
            compute_host_str_region(HostStrRegionInput {
                table,
                funcs: &funcs,
                repr_bodies: &BTreeMap::new(),
                item_index: &ItemIndex::new(),
                drop_glue: &DropGlueIndex::new(),
                native_string_enabled: true,
                native_vec_enabled: true,
                string_capacity_observed: false,
            })
        };

        // 1. Loop-varying conditional in-loop call to bridgeable `bytes_helper`: Pass 2 keeps
        //    `export_entry` in `HostUtf16` with an `$h2b` adapter on `bytes_helper`!
        let cond_caller = build_loop_h2b_caller(
            export_id,
            helper_id,
            sym_helper,
            t_u32,
            t_ref_str,
            CallerBranchMode::LoopVaryingConditional,
        );
        let table = BTreeMap::from([
            (
                export_name.clone(),
                mk_test_str_link_item(
                    "export_entry",
                    export_id,
                    cond_caller.sig.clone(),
                    &shared,
                    true,
                ),
            ),
            (
                helper_name.clone(),
                mk_test_str_link_item(
                    "bytes_helper",
                    helper_id,
                    helper_func.sig.clone(),
                    &shared,
                    false,
                ),
            ),
        ]);
        match run_region(&table, &cond_caller) {
            HostStrRegion::Partitioned(active) => {
                assert!(active.host_items.contains(&export_name));
                assert!(!active.host_items.contains(&helper_name));
                assert!(active.h2b_adapters.contains_key(&helper_name));
            }
            other => panic!("expected Partitioned HostUtf16 via Pass 2 fallback, got {other:?}"),
        }

        // 2. Loop-invariant conditional in-loop call (`if n == 1` where `n` is defined outside the
        //    loop): executes on 100% of iterations when taken, so Pass 2 must NOT relax it into a
        //    per-iteration `$h2b` roundtrip -> taints caller back to `Bytes` (Disabled)!
        let inv_caller = build_loop_h2b_caller(
            export_id,
            helper_id,
            sym_helper,
            t_u32,
            t_ref_str,
            CallerBranchMode::LoopInvariantConditional,
        );
        let region_inv = run_region(&table, &inv_caller);
        assert!(
            matches!(region_inv, HostStrRegion::Disabled),
            "loop-invariant guarded in-loop Bytes call must taint caller even in Pass 2, got {region_inv:?}"
        );

        // 3. Unconditional in-loop call to `bytes_helper`: still taints `export_entry` -> Disabled!
        let uncond_caller = build_loop_h2b_caller(
            export_id,
            helper_id,
            sym_helper,
            t_u32,
            t_ref_str,
            CallerBranchMode::Unconditional,
        );
        let region_uncond = run_region(&table, &uncond_caller);
        assert!(
            matches!(region_uncond, HostStrRegion::Disabled),
            "unconditional in-loop Bytes call must still taint caller, got {region_uncond:?}"
        );
    }

    #[test]
    fn pointer_coercion_from_string_free_closure_or_fndef_does_not_require_bytes() {
        let (mut interns, _t_unit, t_u32, _t_bool, _t_str, _t_ref_str, t_string) = mk_str_interns();
        let mk_desc = |id: TypeId, kind: TypeKind, size: u64| TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.max(1)).unwrap()),
            js: JsFacts::plain(id),
        };

        let def_clos_u32 = DefinitionId {
            crate_id: 9,
            local_hash: 1,
        };
        let def_clos_str = DefinitionId {
            crate_id: 9,
            local_hash: 2,
        };
        let def_fndef = DefinitionId {
            crate_id: 9,
            local_hash: 3,
        };
        let t_clos_u32 = TypeId(40);
        let t_clos_str = TypeId(41);
        let t_dyn_fn = TypeId(42);
        let t_box_clos_u32 = TypeId(43);
        let t_box_clos_str = TypeId(44);
        let t_box_dyn_fn = TypeId(45);
        let t_fndef = TypeId(46);
        let t_fnptr = TypeId(47);

        let sig_id = mires_object::jir::interns::SigId(0);
        interns.types.insert(mk_desc(
            t_clos_u32,
            TypeKind::Closure {
                def: def_clos_u32,
                upvars: vec![t_u32],
                fn_pointer_shim: None,
            },
            4,
        ));
        interns.types.insert(mk_desc(
            t_clos_str,
            TypeKind::Closure {
                def: def_clos_str,
                upvars: vec![t_string],
                fn_pointer_shim: None,
            },
            12,
        ));
        interns.types.insert(mk_desc(
            t_dyn_fn,
            TypeKind::Dynamic {
                principal: None,
                auto: Vec::new(),
            },
            0,
        ));
        interns.types.insert(mk_desc(
            t_box_clos_u32,
            TypeKind::RawPointer {
                pointee: t_clos_u32,
                mutable: true,
            },
            4,
        ));
        interns.types.insert(mk_desc(
            t_box_clos_str,
            TypeKind::RawPointer {
                pointee: t_clos_str,
                mutable: true,
            },
            4,
        ));
        interns.types.insert(mk_desc(
            t_box_dyn_fn,
            TypeKind::RawPointer {
                pointee: t_dyn_fn,
                mutable: true,
            },
            8,
        ));
        interns.types.insert(mk_desc(
            t_fndef,
            TypeKind::FnDef {
                def: def_fndef,
                sig: sig_id,
                instance: None,
            },
            0,
        ));
        interns
            .types
            .insert(mk_desc(t_fnptr, TypeKind::FnPtr { sig: sig_id }, 4));

        let mk_cast_fn = |kind: CastKind, from: TypeId, to: TypeId| {
            let item = ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 99,
                },
                instantiation: 0,
            };
            let sig = Signature {
                arguments: vec![from],
                result: to,
                abi: AbiSignature {
                    parameters: 1,
                    ..Default::default()
                },
            };
            let mut b = FuncBuilder::new(item, sig);
            let p = b.param(from, OriginId(0));
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Cast {
                    kind,
                    v: p,
                    from,
                    to,
                },
                to,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(c)));
            b.finish()
        };

        // 1. Unsizing a string-free closure `Box<Closure([u32])> -> Box<dyn Fn>` must NOT require Bytes.
        let f_u32_dyn = mk_cast_fn(CastKind::PointerCoercion, t_box_clos_u32, t_box_dyn_fn);
        assert!(
            !func_locally_requires_bytes(&f_u32_dyn, &interns),
            "string-free closure unsizing to dyn Fn must not require Bytes"
        );

        // 2. Reifying a string-free `FnDef -> fn(...)` must NOT require Bytes.
        let f_fndef = mk_cast_fn(CastKind::PointerCoercion, t_fndef, t_fnptr);
        assert!(
            !func_locally_requires_bytes(&f_fndef, &interns),
            "FnDef -> FnPtr coercion must not require Bytes"
        );

        // 3. Unsizing a String-capturing closure MUST still require Bytes.
        let f_str_dyn = mk_cast_fn(CastKind::PointerCoercion, t_box_clos_str, t_box_dyn_fn);
        assert!(
            func_locally_requires_bytes(&f_str_dyn, &interns),
            "String-capturing closure unsizing to dyn Fn must still require Bytes"
        );

        // 4. Transmuting into `dyn Fn` MUST still require Bytes.
        let f_transmute = mk_cast_fn(CastKind::Transmute, t_box_clos_u32, t_box_dyn_fn);
        assert!(
            func_locally_requires_bytes(&f_transmute, &interns),
            "Transmute to dyn Fn must remain fail-closed (requires Bytes)"
        );
    }

    #[test]
    fn pure_rust_str_len_cmp_and_string_ops_activate_host_utf16_without_exports() {
        let (mut interns, _t_unit, t_u32, _t_bool, t_ref_str, t_string, _t_ref_mut_string) =
            mk_str_interns();
        let sym_cmp = interns.intern_str("str_cmp");
        let sym_from_str = interns.intern_str("nstr_from_str");
        let sym_nstr_len = interns.intern_str("nstr_len");
        let t_ref_string = TypeId(10);
        interns.types.insert(TypeDescriptor {
            id: t_ref_string,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_string,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(t_ref_string),
        });
        let std_id = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: h,
            },
            instantiation: 0,
        };
        let app_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 200,
            },
            instantiation: 0,
        };
        let sig = Signature {
            arguments: vec![t_ref_str, t_ref_str, t_ref_string],
            result: t_u32,
            abi: AbiSignature {
                parameters: 3,
                ..AbiSignature::default()
            },
        };
        let mut b = FuncBuilder::new(app_id, sig.clone());
        let a = b.param(t_ref_str, OriginId(0));
        let b_str = b.param(t_ref_str, OriginId(0));
        let sref = b.param(t_ref_string, OriginId(0));
        // 1. Direct `PtrMetadata(&str)` returned as usize (NOT empty-only!).
        let len_a = b.op(
            FuncBuilder::ENTRY,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: a,
                ty: t_u32,
            },
            t_u32,
            OriginId(0),
        );
        // 2. Direct `NativeStrLen(&String)` returned as usize.
        let len_s = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: std_id(1),
                    link_name: sym_nstr_len,
                },
                args: vec![sref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeStrLen),
            },
            t_u32,
            OriginId(0),
        );
        // 3. `StrCmp` and `NativeStrFromStr`.
        let cmp = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: std_id(2),
                    link_name: sym_cmp,
                },
                args: vec![a, b_str],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::StrCmp),
            },
            t_u32,
            OriginId(0),
        );
        let _owned = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: std_id(3),
                    link_name: sym_from_str,
                },
                args: vec![a],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeStrFromStr),
            },
            t_string,
            OriginId(0),
        );
        let sum1 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: len_a,
                r: len_s,
                ty: t_u32,
            },
            t_u32,
            OriginId(0),
        );
        let sum2 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: sum1,
                r: cmp,
                ty: t_u32,
            },
            t_u32,
            OriginId(0),
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(sum2)));
        let app_func = b.finish();
        assert!(!func_locally_requires_bytes(&app_func, &interns));

        // Pure-Rust non-exported function activates WholeProgram HostUtf16 without any host calls.
        let shared = Arc::new(interns);
        let app_name = JsName::new("pure_rust_app".to_owned());
        let table = BTreeMap::from([(
            app_name.clone(),
            mk_test_str_link_item("pure_rust_app", app_id, sig, &shared, false),
        )]);
        let funcs = BTreeMap::from([(app_name, Ok(&app_func))]);
        let region = compute_host_str_region(HostStrRegionInput {
            table: &table,
            funcs: &funcs,
            repr_bodies: &BTreeMap::new(),
            item_index: &ItemIndex::new(),
            drop_glue: &DropGlueIndex::new(),
            native_string_enabled: true,
            native_vec_enabled: true,
            string_capacity_observed: false,
        });
        assert!(
            matches!(region, HostStrRegion::WholeProgram),
            "pure-Rust str::len + str::cmp + String::from must activate WholeProgram HostUtf16, got {region:?}"
        );

        // String-free pure-Rust program (`fn(u32) -> u32`) stays Disabled.
        let sf_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 201,
            },
            instantiation: 0,
        };
        let sf_sig = Signature {
            arguments: vec![t_u32],
            result: t_u32,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        };
        let mut sfb = FuncBuilder::new(sf_id, sf_sig.clone());
        let x = sfb.param(t_u32, OriginId(0));
        sfb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(x)));
        let sf_func = sfb.finish();
        let sf_name = JsName::new("pure_int_fn".to_owned());
        let sf_table = BTreeMap::from([(
            sf_name.clone(),
            mk_test_str_link_item("pure_int_fn", sf_id, sf_sig, &shared, false),
        )]);
        let sf_funcs = BTreeMap::from([(sf_name, Ok(&sf_func))]);
        let sf_region = compute_host_str_region(HostStrRegionInput {
            table: &sf_table,
            funcs: &sf_funcs,
            repr_bodies: &BTreeMap::new(),
            item_index: &ItemIndex::new(),
            drop_glue: &DropGlueIndex::new(),
            native_string_enabled: true,
            native_vec_enabled: true,
            string_capacity_observed: false,
        });
        assert!(
            matches!(sf_region, HostStrRegion::Disabled),
            "string-free program must remain Disabled, got {sf_region:?}"
        );
    }

    #[test]
    fn pure_rust_byte_slicing_parser_stays_in_bytes_with_zero_in_loop_h2b() {
        let (mut interns, _t_unit, t_u32, _t_bool, t_ref_str, _t_string, _t_ref_mut_string) =
            mk_str_interns();
        let sym_scan = interns.intern_str("scan_byte");
        let sym_parser = interns.intern_str("parser_loop");
        let sym_byte_at = interns.intern_str("str_byte_at");

        let scan_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 300,
            },
            instantiation: 0,
        };
        let parser_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 301,
            },
            instantiation: 0,
        };
        let app_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 302,
            },
            instantiation: 0,
        };
        let byte_at_id = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 303,
            },
            instantiation: 0,
        };

        // 1. `scan_byte(&str) -> &str`: calls `StrByteAt` (must stay Bytes).
        let scan_sig = Signature {
            arguments: vec![t_ref_str],
            result: t_ref_str,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        };
        let mut sb = FuncBuilder::new(scan_id, scan_sig.clone());
        let ss = sb.param(t_ref_str, OriginId(0));
        let idx = sb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            t_u32,
            OriginId(0),
        );
        let _b = sb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: byte_at_id,
                    link_name: sym_byte_at,
                },
                args: vec![ss, idx],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::StrByteAt),
            },
            t_u32,
            OriginId(0),
        );
        sb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(ss)));
        let scan_func = sb.finish();

        // 2. `parser_loop(u32, &str) -> &str` (non-exported): calls `scan_byte` conditionally
        //    inside a loop (like `marked` / `diff::word_tokens` token dispatch). Must stay Bytes
        //    so Pass 2 does NOT inject per-iteration `$h2b` conversions!
        let parser_func = build_loop_h2b_caller(
            parser_id,
            scan_id,
            sym_scan,
            t_u32,
            t_ref_str,
            CallerBranchMode::LoopVaryingConditional,
        );

        // 3. `app_orchestrator(&str) -> u32` (non-exported): calls `parser_loop` once outside any
        //    loop (`ColdUnconditional`) and takes `str::len()` (`PtrMetadata`). Stays HostUtf16!
        let app_sig = Signature {
            arguments: vec![t_ref_str],
            result: t_u32,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        };
        let mut ab = FuncBuilder::new(app_id, app_sig.clone());
        let input_s = ab.param(t_ref_str, OriginId(0));
        let ten = ab.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 10,
                width: IntWidth::W32,
            }),
            t_u32,
            OriginId(0),
        );
        let parsed = ab.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: parser_id,
                    link_name: sym_parser,
                },
                args: vec![ten, input_s],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            t_ref_str,
            OriginId(0),
        );
        let len = ab.op(
            FuncBuilder::ENTRY,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: parsed,
                ty: t_u32,
            },
            t_u32,
            OriginId(0),
        );
        ab.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(len)));
        let app_func = ab.finish();

        let shared = Arc::new(interns);
        let scan_name = JsName::new("scan_byte".to_owned());
        let parser_name = JsName::new("parser_loop".to_owned());
        let app_name = JsName::new("app_orchestrator".to_owned());
        let table = BTreeMap::from([
            (
                scan_name.clone(),
                mk_test_str_link_item("scan_byte", scan_id, scan_sig, &shared, false),
            ),
            (
                parser_name.clone(),
                mk_test_str_link_item(
                    "parser_loop",
                    parser_id,
                    parser_func.sig.clone(),
                    &shared,
                    false,
                ),
            ),
            (
                app_name.clone(),
                mk_test_str_link_item("app_orchestrator", app_id, app_sig, &shared, false),
            ),
        ]);
        let funcs = BTreeMap::from([
            (scan_name.clone(), Ok(&scan_func)),
            (parser_name.clone(), Ok(&parser_func)),
            (app_name.clone(), Ok(&app_func)),
        ]);
        match compute_host_str_region(HostStrRegionInput {
            table: &table,
            funcs: &funcs,
            repr_bodies: &BTreeMap::new(),
            item_index: &ItemIndex::new(),
            drop_glue: &DropGlueIndex::new(),
            native_string_enabled: true,
            native_vec_enabled: true,
            string_capacity_observed: false,
        }) {
            HostStrRegion::Partitioned(active) => {
                assert!(
                    active.host_items.contains(&app_name),
                    "cold orchestrator must stay HostUtf16"
                );
                assert!(
                    !active.host_items.contains(&parser_name),
                    "pure-Rust parser loop calling StrByteAt must stay Bytes (zero in-loop $h2b)"
                );
                assert!(!active.host_items.contains(&scan_name));
                assert!(
                    active.h2b_adapters.contains_key(&parser_name),
                    "cold 1-shot call into parser_loop gets a single $h2b adapter"
                );
                assert!(
                    !active.h2b_adapters.contains_key(&scan_name),
                    "in-loop call to scan_byte must NOT cross an $h2b boundary"
                );
            }
            other => panic!("expected Partitioned HostUtf16, got {other:?}"),
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "builds BTreeMap<String, u32> and BTreeMap<u32, String> fixtures for unordered vs ordered partitioning"
    )]
    fn btree_map_allows_unordered_and_int_key_while_ordered_str_key_stays_bytes() {
        use mires_jir_ssa::repr::{NativeMapAction, NativeMapMeta, NativeMapOp, NativeMapStorage};

        let (mut interns, _t_unit, t_u32, _t_bool, _t_ref_str, t_string, _t_ref_mut_string) =
            mk_str_interns();
        let s_btree = interns.intern_str("BTreeMap");
        let s_iter = interns.intern_str("BTreeIter");
        let t_btree_str_u32 = TypeId(20);
        let t_ref_btree_str_u32 = TypeId(21);
        let t_iter_str_u32 = TypeId(22);
        let t_btree_u32_str = TypeId(23);
        let t_ref_btree_u32_str = TypeId(24);
        let t_iter_u32_str = TypeId(25);

        let mk_btree = |id: TypeId, k: TypeId, v: TypeId, hash: u64| TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: hash,
                },
                args: vec![k, v],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_btree,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::BTreeMap(
                            mires_object::jir::types::HeapAllocator::Global,
                        ),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(id)
            },
        };
        let mk_iter = |id: TypeId, k: TypeId, v: TypeId, hash: u64| TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: hash,
                },
                args: vec![k, v],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_iter,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(id),
        };
        let mk_ref = |id: TypeId, pointee: TypeId| TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference {
                pointee,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(id),
        };

        interns
            .types
            .insert(mk_btree(t_btree_str_u32, t_string, t_u32, 401));
        interns
            .types
            .insert(mk_ref(t_ref_btree_str_u32, t_btree_str_u32));
        interns
            .types
            .insert(mk_iter(t_iter_str_u32, t_string, t_u32, 402));
        interns
            .types
            .insert(mk_btree(t_btree_u32_str, t_u32, t_string, 403));
        interns
            .types
            .insert(mk_ref(t_ref_btree_u32_str, t_btree_u32_str));
        interns
            .types
            .insert(mk_iter(t_iter_u32_str, t_u32, t_string, 404));

        // Function using `OpKind::NativeMap` on `BTreeMap<String, u32>` (`is_btree_str: true`).
        let fn_str_map_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 410,
            },
            instantiation: 0,
        };
        let fn_str_map_sig = Signature {
            arguments: vec![t_ref_btree_str_u32],
            result: t_u32,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        };
        let mut b1 = FuncBuilder::new(fn_str_map_id, fn_str_map_sig.clone());
        let m1 = b1.param(t_ref_btree_str_u32, OriginId(0));
        let len1 = b1.op(
            FuncBuilder::ENTRY,
            OpKind::NativeMap(Box::new(NativeMapOp {
                meta: NativeMapMeta {
                    map_ty: t_btree_str_u32,
                    key_ty: t_string,
                    storage: NativeMapStorage::JsMap {
                        val_ty: t_u32,
                        unboxed_values: true,
                        preserve_key: false,
                        is_btree_str: true,
                    },
                    checks_hash_capacity: false,
                },
                action: NativeMapAction::Len { map: m1 },
            })),
            t_u32,
            OriginId(0),
        );
        b1.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(len1)));
        let fn_str_map = b1.finish();

        // Function calling ordered `BTreeMap<u32, String>::iter` (integer key, String value!).
        let sym_iter_u32 = interns.intern_str("btree_u32_str_iter");
        let iter_u32_id = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 411,
            },
            instantiation: 0,
        };
        let fn_u32_map_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 412,
            },
            instantiation: 0,
        };
        let fn_u32_map_sig = Signature {
            arguments: vec![t_ref_btree_u32_str],
            result: t_iter_u32_str,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        };
        let mut b2 = FuncBuilder::new(fn_u32_map_id, fn_u32_map_sig.clone());
        let m2 = b2.param(t_ref_btree_u32_str, OriginId(0));
        let it2 = b2.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: iter_u32_id,
                    link_name: sym_iter_u32,
                },
                args: vec![m2],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::BTreeMapIter),
            },
            t_iter_u32_str,
            OriginId(0),
        );
        b2.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(it2)));
        let fn_u32_map = b2.finish();

        let shared = Arc::new(interns);
        let mk_repr_item = |name: &str, id: ItemId, sig: Signature, op: StandardOperation| {
            let mut it = mk_test_str_link_item(name, id, sig.clone(), &shared, false);
            let body = Body::Function(FnBody {
                item: id,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Standard(op),
                signature: sig,
            });
            let summary = ItemSummary::synthetic_available(JsName::from(name), Some(id));
            it.jir = crate::item::LinkJir::from_decoded(
                summary,
                body,
                crate::jir::origin::OriginTable::empty(mires_object::jir::interns::StrId(0)),
                shared.clone(),
            );
            it
        };

        let n_str_map = JsName::new("fn_btree_str_u32".to_owned());
        let n_u32_map = JsName::new("fn_btree_u32_str".to_owned());
        let n_iter_u32 = JsName::new("btree_u32_str_iter".to_owned());
        let n_iter_str = JsName::new("btree_str_u32_iter".to_owned());

        let iter_u32_item = mk_repr_item(
            "btree_u32_str_iter",
            iter_u32_id,
            fn_u32_map_sig.clone(),
            StandardOperation::BTreeMapIter,
        );
        let empty_native_body = NativeBody {
            parameters: Vec::new(),
            statements: Vec::new(),
        };

        // Case 1: Unordered `BTreeMap<String, u32>` + ordered `BTreeMap<u32, String>::iter`:
        // BOTH stay HostUtf16 (WholeProgram)!
        let mut table = BTreeMap::from([
            (
                n_str_map.clone(),
                mk_test_str_link_item(
                    "fn_btree_str_u32",
                    fn_str_map_id,
                    fn_str_map_sig,
                    &shared,
                    false,
                ),
            ),
            (
                n_u32_map.clone(),
                mk_test_str_link_item(
                    "fn_btree_u32_str",
                    fn_u32_map_id,
                    fn_u32_map_sig,
                    &shared,
                    false,
                ),
            ),
            (n_iter_u32.clone(), iter_u32_item),
        ]);
        let funcs = BTreeMap::from([
            (n_str_map.clone(), Ok(&fn_str_map)),
            (n_u32_map.clone(), Ok(&fn_u32_map)),
        ]);
        let mut repr_bodies = BTreeMap::from([(n_iter_u32, empty_native_body.clone())]);
        let r1 = compute_host_str_region(HostStrRegionInput {
            table: &table,
            funcs: &funcs,
            repr_bodies: &repr_bodies,
            item_index: &ItemIndex::new(),
            drop_glue: &DropGlueIndex::new(),
            native_string_enabled: true,
            native_vec_enabled: true,
            string_capacity_observed: false,
        });
        assert!(
            matches!(r1, HostStrRegion::WholeProgram),
            "unordered BTreeMap<String, u32> and ordered BTreeMap<u32, String> must stay HostUtf16, got {r1:?}"
        );

        // Case 2: Adding an ordered `BTreeMap<String, u32>::iter` repr_body seeds
        // `t_btree_str_u32` into Bytes -> `fn_btree_str_u32` moves to Bytes, while
        // `fn_btree_u32_str` stays HostUtf16!
        let iter_str_id = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 413,
            },
            instantiation: 0,
        };
        let iter_str_sig = Signature {
            arguments: vec![t_ref_btree_str_u32],
            result: t_iter_str_u32,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        };
        table.insert(
            n_iter_str.clone(),
            mk_repr_item(
                "btree_str_u32_iter",
                iter_str_id,
                iter_str_sig,
                StandardOperation::BTreeMapIter,
            ),
        );
        repr_bodies.insert(n_iter_str, empty_native_body);
        match compute_host_str_region(HostStrRegionInput {
            table: &table,
            funcs: &funcs,
            repr_bodies: &repr_bodies,
            item_index: &ItemIndex::new(),
            drop_glue: &DropGlueIndex::new(),
            native_string_enabled: true,
            native_vec_enabled: true,
            string_capacity_observed: false,
        }) {
            HostStrRegion::Partitioned(active) => {
                assert!(
                    !active.host_items.contains(&n_str_map),
                    "ordered BTreeMap<String, u32> must force its NativeMap callers to Bytes"
                );
                assert!(
                    active.host_items.contains(&n_u32_map),
                    "unrelated BTreeMap<u32, String> must stay HostUtf16"
                );
            }
            other => panic!("expected Partitioned HostUtf16, got {other:?}"),
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end fixture verifying per-principal vtable, fn-ptr, array-to-slice, and static coupling"
    )]
    fn per_principal_vtable_fn_ptr_and_non_exported_static_stay_host_utf16() {
        use mires_object::jir::semantic::{DirectItemRef, StaticBody, StaticRef, VtableBody};
        use mires_object::jir::types::{SigAbi, SigDescriptor};

        let (mut interns, t_unit, t_u32, t_bool, t_ref_str, t_string, _t_ref_mut_string) =
            mk_str_interns();
        let def_fn = DefinitionId {
            crate_id: 2,
            local_hash: 500,
        };
        let def_debug = DefinitionId {
            crate_id: 2,
            local_hash: 501,
        };
        let def_any = DefinitionId {
            crate_id: 2,
            local_hash: 502,
        };
        let mk_plain = |id: TypeId, kind: TypeKind, size: u64| TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.max(1)).unwrap()),
            js: JsFacts::plain(id),
        };

        let t_dyn_fn = TypeId(30);
        let t_ref_dyn_fn = TypeId(31);
        let t_dyn_debug = TypeId(32);
        let t_ref_dyn_debug = TypeId(33);
        let t_dyn_any = TypeId(34);
        let t_ref_dyn_any = TypeId(35);
        let t_clos_str = TypeId(36);
        let t_ref_clos_str = TypeId(37);
        let t_arr_ref_str = TypeId(38);
        let t_ref_arr_ref_str = TypeId(39);
        let t_slice_ref_str = TypeId(40);
        let t_ref_slice_ref_str = TypeId(41);
        let t_fnptr_str_u32 = TypeId(42);
        let t_fnptr_fmt = TypeId(43);

        let sig_str_u32 = interns.intern_sig(SigDescriptor {
            inputs: vec![t_ref_str],
            output: t_u32,
            abi: SigAbi::Rust,
            track_caller: false,
            unwind: false,
        });
        let sig_fmt = interns.intern_sig(SigDescriptor {
            inputs: vec![t_string, t_u32],
            output: t_bool,
            abi: SigAbi::Rust,
            track_caller: false,
            unwind: false,
        });

        interns.types.insert(mk_plain(
            t_dyn_fn,
            TypeKind::Dynamic {
                principal: Some(def_fn),
                auto: Vec::new(),
            },
            0,
        ));
        interns.types.insert(mk_plain(
            t_ref_dyn_fn,
            TypeKind::Reference {
                pointee: t_dyn_fn,
                mutable: false,
            },
            8,
        ));
        interns.types.insert(mk_plain(
            t_dyn_debug,
            TypeKind::Dynamic {
                principal: Some(def_debug),
                auto: Vec::new(),
            },
            0,
        ));
        interns.types.insert(mk_plain(
            t_ref_dyn_debug,
            TypeKind::Reference {
                pointee: t_dyn_debug,
                mutable: false,
            },
            8,
        ));
        interns.types.insert(mk_plain(
            t_dyn_any,
            TypeKind::Dynamic {
                principal: Some(def_any),
                auto: Vec::new(),
            },
            0,
        ));
        interns.types.insert(mk_plain(
            t_ref_dyn_any,
            TypeKind::Reference {
                pointee: t_dyn_any,
                mutable: false,
            },
            8,
        ));
        interns.types.insert(mk_plain(
            t_clos_str,
            TypeKind::Closure {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 510,
                },
                upvars: vec![t_string],
                fn_pointer_shim: None,
            },
            12,
        ));
        interns.types.insert(mk_plain(
            t_ref_clos_str,
            TypeKind::Reference {
                pointee: t_clos_str,
                mutable: false,
            },
            4,
        ));
        interns.types.insert(mk_plain(
            t_arr_ref_str,
            TypeKind::Array {
                element: t_ref_str,
                length: 2,
            },
            16,
        ));
        interns.types.insert(mk_plain(
            t_ref_arr_ref_str,
            TypeKind::Reference {
                pointee: t_arr_ref_str,
                mutable: false,
            },
            4,
        ));
        interns
            .types
            .insert(mk_plain(t_slice_ref_str, TypeKind::Slice(t_ref_str), 0));
        interns.types.insert(mk_plain(
            t_ref_slice_ref_str,
            TypeKind::Reference {
                pointee: t_slice_ref_str,
                mutable: false,
            },
            8,
        ));
        interns.types.insert(mk_plain(
            t_fnptr_str_u32,
            TypeKind::FnPtr { sig: sig_str_u32 },
            4,
        ));
        interns
            .types
            .insert(mk_plain(t_fnptr_fmt, TypeKind::FnPtr { sig: sig_fmt }, 4));

        let sym_greeting = interns.intern_str("STATIC_GREETING");
        let sym_clos_call = interns.intern_str("clos_fn_call");
        let sym_clos_drop = interns.intern_str("clos_fn_drop");
        let sym_debug_fmt = interns.intern_str("debug_fmt_method");
        let sym_any_drop = interns.intern_str("any_drop_glue");
        let sym_cb_len = interns.intern_str("cb_str_len");
        let sym_fmt_fnptr = interns.intern_str("fmt_fnptr_target");
        let sym_byte_at = interns.intern_str("str_byte_at");

        let mk_id = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: h,
            },
            instantiation: 0,
        };
        let static_id = mk_id(520);
        let app_id = mk_id(521);
        let clos_call_id = mk_id(522);
        let clos_drop_id = mk_id(523);
        let cb_len_id = mk_id(524);
        let bytes_fmt_id = mk_id(525);
        let debug_fmt_id = mk_id(526);
        let any_drop_id = mk_id(527);
        let fmt_fnptr_id = mk_id(528);

        // 1. `cb_str_len(&str) -> u32`: pure HostUtf16 fn pointer target.
        let cb_len_sig = Signature {
            arguments: vec![t_ref_str],
            result: t_u32,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        };
        let cb_len_func = {
            let mut b = FuncBuilder::new(cb_len_id, cb_len_sig.clone());
            let s = b.param(t_ref_str, OriginId(0));
            let l = b.op(
                FuncBuilder::ENTRY,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: s,
                    ty: t_u32,
                },
                t_u32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(l)));
            b.finish()
        };

        // 2. `clos_fn_call(&Closure([String]), &str) -> u32` & `clos_fn_drop(&Closure([String]))`.
        let clos_call_sig = Signature {
            arguments: vec![t_ref_clos_str, t_ref_str],
            result: t_u32,
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
        };
        let clos_call_func = {
            let mut b = FuncBuilder::new(clos_call_id, clos_call_sig.clone());
            let _env = b.param(t_ref_clos_str, OriginId(0));
            let s = b.param(t_ref_str, OriginId(0));
            let l = b.op(
                FuncBuilder::ENTRY,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: s,
                    ty: t_u32,
                },
                t_u32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(l)));
            b.finish()
        };
        let clos_drop_sig = Signature {
            arguments: vec![t_ref_clos_str],
            result: t_unit,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        };
        let clos_drop_func = {
            let mut b = FuncBuilder::new(clos_drop_id, clos_drop_sig.clone());
            let _env = b.param(t_ref_clos_str, OriginId(0));
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish()
        };

        // 3. `app_dyn_fn`: unsizes Closure([String]) -> dyn Fn, calls Virtual on dyn Fn, drops
        //    dyn Fn, coerces &[&str; 2] -> &[&str], reads STATIC_GREETING, and calls fn(&str)->u32.
        let app_sig = Signature {
            arguments: vec![t_ref_clos_str, t_ref_arr_ref_str],
            result: t_u32,
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
        };
        let app_func = {
            let mut b = FuncBuilder::new(app_id, app_sig.clone());
            let clos = b.param(t_ref_clos_str, OriginId(0));
            let arr = b.param(t_ref_arr_ref_str, OriginId(0));
            let dyn_fn = b.op(
                FuncBuilder::ENTRY,
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: clos,
                    from: t_ref_clos_str,
                    to: t_ref_dyn_fn,
                },
                t_ref_dyn_fn,
                OriginId(0),
            );
            let _sl = b.op(
                FuncBuilder::ENTRY,
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: arr,
                    from: t_ref_arr_ref_str,
                    to: t_ref_slice_ref_str,
                },
                t_ref_slice_ref_str,
                OriginId(0),
            );
            let s_val = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Global {
                    target: GlobalReference::Static(StaticRef {
                        definition: static_id.definition,
                        link_name: sym_greeting,
                    }),
                    offset: 0,
                }),
                t_ref_str,
                OriginId(0),
            );
            let r1 = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Virtual {
                        slot: 1,
                        receiver: t_ref_dyn_fn,
                    },
                    args: vec![dyn_fn, s_val],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_u32,
                OriginId(0),
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Value(dyn_fn),
                    path: vec![Proj::Deref],
                    glue: DropGlue::Dynamic,
                },
                OriginId(0),
            );
            let fn_ptr = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Global {
                    target: GlobalReference::Function(DirectItemRef {
                        item: cb_len_id,
                        link_name: sym_cb_len,
                    }),
                    offset: 0,
                }),
                t_fnptr_str_u32,
                OriginId(0),
            );
            let r2 = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Indirect {
                        function: fn_ptr,
                        signature: t_fnptr_str_u32,
                    },
                    args: vec![s_val],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_u32,
                OriginId(0),
            );
            let sum = b.op(
                FuncBuilder::ENTRY,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: r1,
                    r: r2,
                    ty: t_u32,
                },
                t_u32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(sum)));
            b.finish()
        };

        // 4. Unrelated Bytes items: `bytes_fmt_fn` (StrByteAt + dyn Debug + dyn Any drop + fmt fnptr).
        let fmt_fnptr_sig = Signature {
            arguments: vec![t_string, t_u32],
            result: t_bool,
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
        };
        let fmt_fnptr_func = {
            let mut b = FuncBuilder::new(fmt_fnptr_id, fmt_fnptr_sig.clone());
            let _s = b.param(t_string, OriginId(0));
            let _n = b.param(t_u32, OriginId(0));
            let t = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W8,
                }),
                t_bool,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(t)));
            b.finish()
        };
        let debug_fmt_sig = Signature {
            arguments: vec![t_ref_str],
            result: t_bool,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        };
        let debug_fmt_func = {
            let mut b = FuncBuilder::new(debug_fmt_id, debug_fmt_sig.clone());
            let s = b.param(t_ref_str, OriginId(0));
            let idx = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let _byte = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(599),
                        link_name: sym_byte_at,
                    },
                    args: vec![s, idx],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::StrByteAt),
                },
                t_u32,
                OriginId(0),
            );
            let t = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W8,
                }),
                t_bool,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(t)));
            b.finish()
        };
        let any_drop_sig = Signature {
            arguments: vec![t_ref_str],
            result: t_unit,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        };
        let any_drop_func = {
            let mut b = FuncBuilder::new(any_drop_id, any_drop_sig.clone());
            let _s = b.param(t_ref_str, OriginId(0));
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish()
        };
        let bytes_fmt_sig = Signature {
            arguments: vec![t_ref_dyn_debug, t_ref_dyn_any, t_string],
            result: t_bool,
            abi: AbiSignature {
                parameters: 3,
                ..AbiSignature::default()
            },
        };
        let bytes_fmt_func = {
            let mut b = FuncBuilder::new(bytes_fmt_id, bytes_fmt_sig.clone());
            let dbg = b.param(t_ref_dyn_debug, OriginId(0));
            let any = b.param(t_ref_dyn_any, OriginId(0));
            let st = b.param(t_string, OriginId(0));
            let _r = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Virtual {
                        slot: 1,
                        receiver: t_ref_dyn_debug,
                    },
                    args: vec![dbg],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_bool,
                OriginId(0),
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Value(any),
                    path: vec![Proj::Deref],
                    glue: DropGlue::Dynamic,
                },
                OriginId(0),
            );
            let fp = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Global {
                    target: GlobalReference::Function(DirectItemRef {
                        item: fmt_fnptr_id,
                        link_name: sym_fmt_fnptr,
                    }),
                    offset: 0,
                }),
                t_fnptr_fmt,
                OriginId(0),
            );
            let zero = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let res = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Indirect {
                        function: fp,
                        signature: t_fnptr_fmt,
                    },
                    args: vec![st, zero],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_bool,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(res)));
            b.finish()
        };

        let shared = Arc::new(interns);
        let mk_raw_item = |name: &str, kind: ItemKind, body: Body| {
            let mut it = LinkItem {
                name: JsName::new(name.to_owned()),
                kind,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: String::new(),
                crate_name: "test".to_owned(),
                synthesized: None,
                map: ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir: Default::default(),
            };
            let summary = ItemSummary::synthetic_available(JsName::from(name), None);
            it.jir = crate::item::LinkJir::from_decoded(
                summary,
                body,
                crate::jir::origin::OriginTable::empty(mires_object::jir::interns::StrId(0)),
                shared.clone(),
            );
            it
        };

        let n_static = JsName::new("STATIC_GREETING".to_owned());
        let n_app = JsName::new("app_dyn_fn".to_owned());
        let n_clos_call = JsName::new("clos_fn_call".to_owned());
        let n_clos_drop = JsName::new("clos_fn_drop".to_owned());
        let n_cb_len = JsName::new("cb_str_len".to_owned());
        let n_bytes_fmt = JsName::new("bytes_fmt_fn".to_owned());
        let n_debug_fmt = JsName::new("debug_fmt_method".to_owned());
        let n_any_drop = JsName::new("any_drop_glue".to_owned());
        let n_fmt_fnptr = JsName::new("fmt_fnptr_target".to_owned());

        let static_item = mk_raw_item(
            "STATIC_GREETING",
            ItemKind::Static,
            Body::Static(StaticBody {
                item: static_id,
                ty: t_ref_str,
                init: ConstTree::Str(sym_greeting),
                mutable: false,
            }),
        );
        let vt_fn_item = mk_raw_item(
            "vt_clos_fn",
            ItemKind::Vtable,
            Body::Vtable(VtableBody {
                item: mk_id(530),
                concrete: t_clos_str,
                trait_ref: Some(def_fn),
                drop_in_place: Some(DirectItemRef {
                    item: clos_drop_id,
                    link_name: sym_clos_drop,
                }),
                size: 12,
                align: std::num::NonZeroU64::new(4).unwrap(),
                methods: vec![VtableMethod::Method(DirectItemRef {
                    item: clos_call_id,
                    link_name: sym_clos_call,
                })],
            }),
        );
        let vt_debug_item = mk_raw_item(
            "vt_debug",
            ItemKind::Vtable,
            Body::Vtable(VtableBody {
                item: mk_id(531),
                concrete: t_ref_str,
                trait_ref: Some(def_debug),
                drop_in_place: None,
                size: 8,
                align: std::num::NonZeroU64::new(4).unwrap(),
                methods: vec![VtableMethod::Method(DirectItemRef {
                    item: debug_fmt_id,
                    link_name: sym_debug_fmt,
                })],
            }),
        );
        let vt_any_item = mk_raw_item(
            "vt_any",
            ItemKind::Vtable,
            Body::Vtable(VtableBody {
                item: mk_id(532),
                concrete: t_ref_str,
                trait_ref: Some(def_any),
                drop_in_place: Some(DirectItemRef {
                    item: any_drop_id,
                    link_name: sym_any_drop,
                }),
                size: 8,
                align: std::num::NonZeroU64::new(4).unwrap(),
                methods: Vec::new(),
            }),
        );

        let table = BTreeMap::from([
            (n_static.clone(), static_item),
            (JsName::new("vt_clos_fn".to_owned()), vt_fn_item),
            (JsName::new("vt_debug".to_owned()), vt_debug_item),
            (JsName::new("vt_any".to_owned()), vt_any_item),
            (
                n_app.clone(),
                mk_test_str_link_item("app_dyn_fn", app_id, app_sig, &shared, false),
            ),
            (
                n_clos_call.clone(),
                mk_test_str_link_item("clos_fn_call", clos_call_id, clos_call_sig, &shared, false),
            ),
            (
                n_clos_drop.clone(),
                mk_test_str_link_item("clos_fn_drop", clos_drop_id, clos_drop_sig, &shared, false),
            ),
            (
                n_cb_len.clone(),
                mk_test_str_link_item("cb_str_len", cb_len_id, cb_len_sig, &shared, false),
            ),
            (
                n_bytes_fmt.clone(),
                mk_test_str_link_item("bytes_fmt_fn", bytes_fmt_id, bytes_fmt_sig, &shared, false),
            ),
            (
                n_debug_fmt.clone(),
                mk_test_str_link_item(
                    "debug_fmt_method",
                    debug_fmt_id,
                    debug_fmt_sig,
                    &shared,
                    false,
                ),
            ),
            (
                n_any_drop.clone(),
                mk_test_str_link_item("any_drop_glue", any_drop_id, any_drop_sig, &shared, false),
            ),
            (
                n_fmt_fnptr.clone(),
                mk_test_str_link_item(
                    "fmt_fnptr_target",
                    fmt_fnptr_id,
                    fmt_fnptr_sig,
                    &shared,
                    false,
                ),
            ),
        ]);
        let funcs = BTreeMap::from([
            (n_app.clone(), Ok(&app_func)),
            (n_clos_call.clone(), Ok(&clos_call_func)),
            (n_clos_drop.clone(), Ok(&clos_drop_func)),
            (n_cb_len.clone(), Ok(&cb_len_func)),
            (n_bytes_fmt.clone(), Ok(&bytes_fmt_func)),
            (n_debug_fmt.clone(), Ok(&debug_fmt_func)),
            (n_any_drop.clone(), Ok(&any_drop_func)),
            (n_fmt_fnptr.clone(), Ok(&fmt_fnptr_func)),
        ]);
        match compute_host_str_region(HostStrRegionInput {
            table: &table,
            funcs: &funcs,
            repr_bodies: &BTreeMap::new(),
            item_index: &ItemIndex::new(),
            drop_glue: &DropGlueIndex::new(),
            native_string_enabled: true,
            native_vec_enabled: true,
            string_capacity_observed: false,
        }) {
            HostStrRegion::Partitioned(active) => {
                assert!(
                    active.host_items.contains(&n_app),
                    "dyn Fn + array-to-slice + fn(&str)->u32 + static caller must stay HostUtf16"
                );
                assert!(active.host_items.contains(&n_clos_call));
                assert!(active.host_items.contains(&n_clos_drop));
                assert!(active.host_items.contains(&n_cb_len));
                assert!(
                    active.host_items.contains(&n_static),
                    "non-exported string static used only by HostUtf16 must be promoted to host_items"
                );
                assert!(!active.host_items.contains(&n_debug_fmt));
                assert!(!active.host_items.contains(&n_bytes_fmt));
                assert!(!active.host_items.contains(&n_any_drop));
                assert!(!active.host_items.contains(&n_fmt_fnptr));
            }
            other => panic!("expected Partitioned HostUtf16, got {other:?}"),
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "fixture constructs Box<str>/Rc<str> types and direct/indirect callers inline"
    )]
    #[test]
    fn rc_from_box_str_direct_call_stays_host_utf16_and_indirect_fails_closed() {
        use mires_object::jir::semantic::DirectItemRef;
        use mires_object::jir::types::{
            AdtKind, FieldDescriptor, FieldKey, HeapAllocator, PointerForm, SigAbi, SigDescriptor,
            StructBoundaryKind, StructCandidate, StructMeta,
        };

        let mut interns = Interns::new();
        let sym_from_box = interns.intern_str("rc_from_box_str");
        let sym_deref = interns.intern_str("rc_deref_str");
        let sym_box = interns.intern_str("Box");
        let sym_rc = interns.intern_str("Rc");
        let sym_ptr = interns.intern_str("ptr");

        let t_str = TypeId(1);
        let t_ref_str = TypeId(2);
        let t_raw_str = TypeId(3);
        let t_box_str = TypeId(4);
        let t_rc_str = TypeId(5);
        let t_ref_rc_str = TypeId(6);
        let t_fnptr = TypeId(7);

        let fnptr_sig = interns.intern_sig(SigDescriptor {
            inputs: vec![t_box_str],
            output: t_rc_str,
            abi: SigAbi::Rust,
            track_caller: false,
            unwind: false,
        });

        interns.intern_type(TypeDescriptor {
            id: t_str,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(t_str),
        });
        let mut ref_str_js = JsFacts::plain(t_ref_str);
        ref_str_js.shape = JsShape::Pointer(PointerForm::FatSlice);
        interns.intern_type(TypeDescriptor {
            id: t_ref_str,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_str,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: ref_str_js,
        });
        let mut raw_str_js = JsFacts::plain(t_raw_str);
        raw_str_js.shape = JsShape::Pointer(PointerForm::FatSlice);
        interns.intern_type(TypeDescriptor {
            id: t_raw_str,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: t_str,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: raw_str_js,
        });
        let mut box_js = JsFacts::plain(t_box_str);
        box_js.peeled = t_raw_str;
        box_js.shape = JsShape::Pointer(PointerForm::FatSlice);
        interns.intern_type(TypeDescriptor {
            id: t_box_str,
            name: Some(sym_box),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 601,
                },
                args: vec![t_str],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sym_box,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(sym_ptr),
                        ty: t_raw_str,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        candidate: StructCandidate::Box(HeapAllocator::Global),
                        boundary_kind: StructBoundaryKind::Box(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: box_js,
        });
        let mut rc_js = JsFacts::plain(t_rc_str);
        rc_js.is_indirect = true;
        interns.intern_type(TypeDescriptor {
            id: t_rc_str,
            name: Some(sym_rc),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 602,
                },
                args: vec![t_str],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sym_rc,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(sym_ptr),
                        ty: t_raw_str,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        candidate: StructCandidate::Rc(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: rc_js,
        });
        let mut ref_rc_js = JsFacts::plain(t_ref_rc_str);
        ref_rc_js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.intern_type(TypeDescriptor {
            id: t_ref_rc_str,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_rc_str,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: ref_rc_js,
        });
        interns.intern_type(TypeDescriptor {
            id: t_fnptr,
            name: None,
            kind: TypeKind::FnPtr { sig: fnptr_sig },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(t_fnptr),
        });
        let shared = Arc::new(interns);

        let mk_id = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: h,
            },
            instantiation: 0,
        };
        let caller_id = mk_id(610);
        let from_box_id = mk_id(611);
        let deref_id = mk_id(612);
        let take_fp_id = mk_id(613);

        let from_box_sig = Signature {
            arguments: vec![t_box_str],
            result: t_rc_str,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        };
        let deref_sig = Signature {
            arguments: vec![t_ref_rc_str],
            result: t_ref_str,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        };
        let caller_sig = Signature {
            arguments: vec![t_box_str],
            result: t_ref_str,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        };

        let caller_func = {
            let mut b = FuncBuilder::new(caller_id, caller_sig.clone());
            let boxed = b.param(t_box_str, OriginId(0));
            let rc = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: from_box_id,
                        link_name: sym_from_box,
                    },
                    args: vec![boxed],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RcFromBox),
                },
                t_rc_str,
                OriginId(0),
            );
            let rc_ref = b.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Value(rc),
                    path: Vec::new(),
                    mutable: false,
                },
                t_ref_rc_str,
                OriginId(0),
            );
            let out = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: deref_id,
                        link_name: sym_deref,
                    },
                    args: vec![rc_ref],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RcDeref),
                },
                t_ref_str,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
            b.finish()
        };

        let mk_repr_item = |name: &str, id: ItemId, sig: Signature, op: StandardOperation| {
            let mut it = mk_test_str_link_item(name, id, sig.clone(), &shared, false);
            let body = Body::Function(mires_object::jir::semantic::FnBody {
                item: id,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Standard(op),
                signature: sig,
            });
            it.jir = crate::item::LinkJir::from_decoded(
                ItemSummary::synthetic_available(JsName::from(name), Some(id)),
                body,
                crate::jir::origin::OriginTable::empty(mires_object::jir::interns::StrId(0)),
                shared.clone(),
            );
            it
        };

        let n_caller = JsName::new("exp_caller".to_owned());
        let n_from_box = JsName::new("rc_from_box_str".to_owned());
        let n_deref = JsName::new("rc_deref_str".to_owned());
        let empty_native_body = NativeBody {
            parameters: Vec::new(),
            statements: Vec::new(),
        };

        let mut table = BTreeMap::from([
            (
                n_caller.clone(),
                mk_test_str_link_item("exp_caller", caller_id, caller_sig, &shared, true),
            ),
            (
                n_from_box.clone(),
                mk_repr_item(
                    "rc_from_box_str",
                    from_box_id,
                    from_box_sig,
                    StandardOperation::RcFromBox,
                ),
            ),
            (
                n_deref.clone(),
                mk_repr_item(
                    "rc_deref_str",
                    deref_id,
                    deref_sig,
                    StandardOperation::RcDeref,
                ),
            ),
        ]);
        let mut funcs = BTreeMap::from([(n_caller.clone(), Ok(&caller_func))]);
        let repr_bodies = BTreeMap::from([
            (n_from_box, empty_native_body.clone()),
            (n_deref, empty_native_body),
        ]);

        // Direct 1-arg `RcFromBox(Box<str>)` call lowers inline via `__rt.fstr_out`, so `exp_caller`
        // qualifies for `HostUtf16` (WholeProgram or Partitioned containing `exp_caller`).
        let direct_region = compute_host_str_region(HostStrRegionInput {
            table: &table,
            funcs: &funcs,
            repr_bodies: &repr_bodies,
            item_index: &ItemIndex::new(),
            drop_glue: &DropGlueIndex::new(),
            native_string_enabled: true,
            native_vec_enabled: true,
            string_capacity_observed: false,
        });
        assert!(
            matches!(direct_region, HostStrRegion::WholeProgram)
                || matches!(&direct_region, HostStrRegion::Partitioned(a) if a.host_items.contains(&n_caller)),
            "direct 1-arg RcFromBox(Box<str>) must stay HostUtf16, got {direct_region:?}"
        );

        // Indirect function-pointer reference to `rc_from_box_str` exposes its `Bytes`-only
        // `NativeBody`, so `Rc<str>` callers must fail closed to `Bytes`.
        let take_fp_sig = Signature {
            arguments: Vec::new(),
            result: t_fnptr,
            abi: AbiSignature::default(),
        };
        let take_fp_func = {
            let mut b = FuncBuilder::new(take_fp_id, take_fp_sig.clone());
            let fp = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Global {
                    target: GlobalReference::Function(DirectItemRef {
                        item: from_box_id,
                        link_name: sym_from_box,
                    }),
                    offset: 0,
                }),
                t_fnptr,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(fp)));
            b.finish()
        };
        let n_take_fp = JsName::new("take_fp".to_owned());
        table.insert(
            n_take_fp.clone(),
            mk_test_str_link_item("take_fp", take_fp_id, take_fp_sig, &shared, false),
        );
        funcs.insert(n_take_fp, Ok(&take_fp_func));
        let indirect_region = compute_host_str_region(HostStrRegionInput {
            table: &table,
            funcs: &funcs,
            repr_bodies: &repr_bodies,
            item_index: &ItemIndex::new(),
            drop_glue: &DropGlueIndex::new(),
            native_string_enabled: true,
            native_vec_enabled: true,
            string_capacity_observed: false,
        });
        assert!(
            matches!(indirect_region, HostStrRegion::Disabled)
                || matches!(&indirect_region, HostStrRegion::Partitioned(a) if !a.host_items.contains(&n_caller)),
            "indirect fn-ptr to RcFromBox(Box<str>) must fail closed to Bytes, got {indirect_region:?}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "constructs synthetic EncodeUtf16/Chars types and helper funcs to test HostUtf16 region and Field fail-closed fallback"
    )]
    fn encode_utf16_stays_in_host_utf16_for_abi_safe_direct_calls_and_fails_closed_on_field_access()
    {
        let mut interns = Interns::default();
        let sym_chars = interns.intern_str("chars");
        let sym_extra = interns.intern_str("extra");
        let sym_iter = interns.intern_str("iter");
        let sym_enc_name = interns.intern_str("EncodeUtf16");
        let sym_chars_name = interns.intern_str("Chars");
        let sym_str_enc = interns.intern_str("std_str_encode_utf16");
        let sym_enc_next = interns.intern_str("std_encode_utf16_next");
        let sym_helper = interns.intern_str("helper_step");

        let t_u16 = TypeId(10);
        interns.intern_type(TypeDescriptor {
            id: t_u16,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W16,
            },
            layout: LayoutFacts::sized(2, std::num::NonZeroU64::new(2).unwrap()),
            js: JsFacts::plain(t_u16),
        });
        let t_str = TypeId(11);
        interns.intern_type(TypeDescriptor {
            id: t_str,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(t_str),
        });
        let t_ref_str = TypeId(12);
        interns.intern_type(TypeDescriptor {
            id: t_ref_str,
            name: None,
            kind: TypeKind::Reference {
                mutable: false,
                pointee: t_str,
            },
            layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(8).unwrap()),
            js: JsFacts::plain(t_ref_str),
        });
        let t_chars = TypeId(13);
        let mut chars_desc = TypeDescriptor {
            id: t_chars,
            name: Some(sym_chars_name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 13,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sym_chars_name,
                    fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(sym_iter),
                        ty: t_ref_str,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                transparent: Some(mires_object::jir::types::TransparentField {
                    field: mires_object::jir::types::FieldIdx(0),
                    ty: t_ref_str,
                }),
                peeled: t_chars,
                ..JsFacts::plain(t_chars)
            },
        };
        chars_desc.js.needs_clone = true;
        interns.intern_type(chars_desc);

        let t_enc = TypeId(14);
        interns.intern_type(TypeDescriptor {
            id: t_enc,
            name: Some(sym_enc_name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 14,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sym_enc_name,
                    fields: mires_object::index_vec::IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(sym_chars),
                            ty: t_chars,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(sym_extra),
                            ty: t_u16,
                            offset: 16,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(24, std::num::NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_enc)
            },
        });
        let t_mut_enc = TypeId(15);
        interns.intern_type(TypeDescriptor {
            id: t_mut_enc,
            name: None,
            kind: TypeKind::Reference {
                mutable: true,
                pointee: t_enc,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
            js: JsFacts::plain(t_mut_enc),
        });
        let t_opt_u16 = TypeId(16);
        interns.intern_type(TypeDescriptor {
            id: t_opt_u16,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(t_opt_u16),
        });

        let shared = Arc::new(interns);
        let mk_id = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: h,
            },
            instantiation: u128::from(h),
        };
        let root_id = mk_id(1);
        let helper_id = mk_id(2);
        let enc_call_id = mk_id(3);
        let next_call_id = mk_id(4);

        let helper_sig = Signature {
            arguments: vec![t_mut_enc],
            result: t_opt_u16,
            abi: AbiSignature::default(),
        };
        let helper_ok = {
            let mut b = FuncBuilder::new(helper_id, helper_sig.clone());
            let p_it = b.param(t_mut_enc, OriginId(0));
            let step = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: next_call_id,
                        link_name: sym_enc_next,
                    },
                    args: vec![p_it],
                    semantic: CallSemantic::Standard(StandardOperation::EncodeUtf16Next),
                    track_caller: CallerLocation::None,
                },
                t_opt_u16,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(step)));
            b.finish()
        };
        let root_sig = Signature {
            arguments: vec![t_ref_str],
            result: t_opt_u16,
            abi: AbiSignature::default(),
        };
        let root_func = {
            let mut b = FuncBuilder::new(root_id, root_sig.clone());
            let p_s = b.param(t_ref_str, OriginId(0));
            let it = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: enc_call_id,
                        link_name: sym_str_enc,
                    },
                    args: vec![p_s],
                    semantic: CallSemantic::Standard(StandardOperation::StrEncodeUtf16),
                    track_caller: CallerLocation::None,
                },
                t_enc,
                OriginId(0),
            );
            let c_it = b.cell(t_enc, false, OriginId(0));
            b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(c_it), OriginId(0));
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::CellStore { cell: c_it, v: it },
                OriginId(0),
            );
            let r_it = b.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Cell(c_it),
                    path: Vec::new(),
                    mutable: true,
                },
                t_mut_enc,
                OriginId(0),
            );
            let out = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: helper_id,
                        link_name: sym_helper,
                    },
                    args: vec![r_it],
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::None,
                },
                t_opt_u16,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
            b.finish()
        };

        let n_root = JsName::new("exp_root".to_owned());
        let n_helper = JsName::new("helper_step".to_owned());
        let table = BTreeMap::from([
            (
                n_root.clone(),
                mk_test_str_link_item("exp_root", root_id, root_sig, &shared, true),
            ),
            (
                n_helper.clone(),
                mk_test_str_link_item("helper_step", helper_id, helper_sig.clone(), &shared, false),
            ),
        ]);
        let funcs_ok = BTreeMap::from([
            (n_root.clone(), Ok(&root_func)),
            (n_helper.clone(), Ok(&helper_ok)),
        ]);
        let ok_region = compute_host_str_region(HostStrRegionInput {
            table: &table,
            funcs: &funcs_ok,
            repr_bodies: &BTreeMap::new(),
            item_index: &ItemIndex::new(),
            drop_glue: &DropGlueIndex::new(),
            native_string_enabled: true,
            native_vec_enabled: true,
            string_capacity_observed: false,
        });
        assert!(
            matches!(ok_region, HostStrRegion::WholeProgram)
                || matches!(&ok_region, HostStrRegion::Partitioned(a)
                    if a.host_items.contains(&n_root) && a.host_items.contains(&n_helper)),
            "ABI-safe EncodeUtf16 + EncodeUtf16Next helper must stay HostUtf16, got {ok_region:?}"
        );

        // Direct `OpKind::Field` access on `EncodeUtf16` inside `helper_step` must fail closed
        // for both `helper_step` and its coupled caller `exp_root`.
        let helper_bad = {
            let mut b = FuncBuilder::new(helper_id, helper_sig);
            let p_it = b.param(t_mut_enc, OriginId(0));
            let d_it = b.op(FuncBuilder::ENTRY, OpKind::Deref(p_it), t_enc, OriginId(0));
            let _extra = b.op(
                FuncBuilder::ENTRY,
                OpKind::Field {
                    base: d_it,
                    variant: None,
                    field: 1,
                },
                t_u16,
                OriginId(0),
            );
            let zero = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: mires_object::jir::types::IntWidth::W32,
                }),
                t_opt_u16,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(zero)));
            b.finish()
        };
        let funcs_bad = BTreeMap::from([
            (n_root.clone(), Ok(&root_func)),
            (n_helper.clone(), Ok(&helper_bad)),
        ]);
        let bad_region = compute_host_str_region(HostStrRegionInput {
            table: &table,
            funcs: &funcs_bad,
            repr_bodies: &BTreeMap::new(),
            item_index: &ItemIndex::new(),
            drop_glue: &DropGlueIndex::new(),
            native_string_enabled: true,
            native_vec_enabled: true,
            string_capacity_observed: false,
        });
        assert!(
            matches!(bad_region, HostStrRegion::Disabled)
                || matches!(&bad_region, HostStrRegion::Partitioned(a)
                    if !a.host_items.contains(&n_root) && !a.host_items.contains(&n_helper)),
            "direct Field access on EncodeUtf16 must fail closed to Bytes, got {bad_region:?}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests patched 3-field Chars by-value Map<EncodeUtf16, _>, pure [Deref] reborrow, Option<EncodeUtf16> without stubs, and direct Chars field fail-closed"
    )]
    fn encode_utf16_patched_3field_chars_by_value_and_reborrow_stay_host_utf16() {
        let mut interns = Interns::default();
        let sym_chars = interns.intern_str("chars");
        let sym_extra = interns.intern_str("extra");
        let sym_s = interns.intern_str("s");
        let sym_start = interns.intern_str("start");
        let sym_end = interns.intern_str("end");
        let sym_iter = interns.intern_str("iter");
        let sym_enc_name = interns.intern_str("EncodeUtf16");
        let sym_chars_name = interns.intern_str("Chars");
        let sym_map_name = interns.intern_str("Map");
        let sym_str_enc = interns.intern_str("std_str_encode_utf16");
        let sym_enc_next = interns.intern_str("std_encode_utf16_next");
        let sym_enc_hint = interns.intern_str("std_encode_utf16_size_hint");
        let sym_map_from = interns.intern_str("collect_map");

        let sized = |size: u64, align: u64| {
            LayoutFacts::sized(size, std::num::NonZeroU64::new(align).unwrap())
        };
        let t_u16 = TypeId(10);
        interns.intern_type(TypeDescriptor {
            id: t_u16,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W16,
            },
            layout: sized(2, 2),
            js: JsFacts::plain(t_u16),
        });
        let t_usize = TypeId(11);
        interns.intern_type(TypeDescriptor {
            id: t_usize,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: sized(4, 4),
            js: JsFacts::plain(t_usize),
        });
        let t_str = TypeId(12);
        interns.intern_type(TypeDescriptor {
            id: t_str,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(t_str),
        });
        let t_ref_str = TypeId(13);
        let mut ref_str_desc = TypeDescriptor {
            id: t_ref_str,
            name: None,
            kind: TypeKind::Reference {
                mutable: false,
                pointee: t_str,
            },
            layout: sized(16, 8),
            js: JsFacts::plain(t_ref_str),
        };
        ref_str_desc.js.shape = JsShape::Pointer(mires_object::jir::types::PointerForm::Str);
        interns.intern_type(ref_str_desc);

        // Patched 3-field `Chars { s: &str, start: usize, end: usize }` (`transparent == None`).
        let t_chars = TypeId(14);
        interns.intern_type(TypeDescriptor {
            id: t_chars,
            name: Some(sym_chars_name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 14,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sym_chars_name,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(sym_s),
                            ty: t_ref_str,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(sym_start),
                            ty: t_usize,
                            offset: 16,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(sym_end),
                            ty: t_usize,
                            offset: 20,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(24, 8),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_chars)
            },
        });
        assert!(
            is_str_chars_ty(&interns.types, &interns, t_chars),
            "patched 3-field Chars must be recognized by is_str_chars_ty"
        );

        let t_enc = TypeId(15);
        interns.intern_type(TypeDescriptor {
            id: t_enc,
            name: Some(sym_enc_name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 15,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sym_enc_name,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(sym_chars),
                            ty: t_chars,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(sym_extra),
                            ty: t_u16,
                            offset: 24,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(32, 8),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_enc)
            },
        });
        let t_map = TypeId(16);
        interns.intern_type(TypeDescriptor {
            id: t_map,
            name: Some(sym_map_name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 16,
                },
                args: vec![t_enc],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sym_map_name,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(sym_iter),
                        ty: t_enc,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(32, 8),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_map)
            },
        });
        let t_mut_enc = TypeId(17);
        interns.intern_type(TypeDescriptor {
            id: t_mut_enc,
            name: None,
            kind: TypeKind::Reference {
                mutable: true,
                pointee: t_enc,
            },
            layout: sized(8, 8),
            js: JsFacts::plain(t_mut_enc),
        });
        let t_ref_enc = TypeId(18);
        interns.intern_type(TypeDescriptor {
            id: t_ref_enc,
            name: None,
            kind: TypeKind::Reference {
                mutable: false,
                pointee: t_enc,
            },
            layout: sized(8, 8),
            js: JsFacts::plain(t_ref_enc),
        });

        let shared = Arc::new(interns);
        let mk_id = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: h,
            },
            instantiation: u128::from(h),
        };
        let root_id = mk_id(101);
        let map_id = mk_id(102);

        // `collect_map(Map<EncodeUtf16>)` takes `Map<EncodeUtf16>` by value, projects `&mut m.iter`,
        // reborrows via `BorrowView([Proj::Deref])`, and calls `EncodeUtf16SizeHint` + `EncodeUtf16Next`.
        let map_sig = Signature {
            arguments: vec![t_map],
            result: t_usize,
            abi: AbiSignature::default(),
        };
        let map_func = {
            let mut b = FuncBuilder::new(map_id, map_sig.clone());
            let p_map = b.param(t_map, OriginId(0));
            let c_map = b.cell(t_map, false, OriginId(0));
            b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(c_map), OriginId(0));
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::CellStore {
                    cell: c_map,
                    v: p_map,
                },
                OriginId(0),
            );
            let r_iter = b.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Cell(c_map),
                    path: vec![Proj::Field {
                        field: 0,
                        ty: t_enc,
                    }],
                    mutable: true,
                },
                t_mut_enc,
                OriginId(0),
            );
            // Pure reborrow `&*r_iter` (`[Proj::Deref]`) must NOT taint into Bytes.
            let r_shared = b.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Value(r_iter),
                    path: vec![Proj::Deref],
                    mutable: false,
                },
                t_ref_enc,
                OriginId(0),
            );
            let _hint = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(103),
                        link_name: sym_enc_hint,
                    },
                    args: vec![r_shared],
                    semantic: CallSemantic::Standard(StandardOperation::EncodeUtf16SizeHint),
                    track_caller: CallerLocation::None,
                },
                t_usize,
                OriginId(0),
            );
            let r_mut2 = b.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Value(r_iter),
                    path: vec![Proj::Deref],
                    mutable: true,
                },
                t_mut_enc,
                OriginId(0),
            );
            let step = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(104),
                        link_name: sym_enc_next,
                    },
                    args: vec![r_mut2],
                    semantic: CallSemantic::Standard(StandardOperation::EncodeUtf16Next),
                    track_caller: CallerLocation::None,
                },
                t_usize,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(step)));
            b.finish()
        };

        let root_sig = Signature {
            arguments: vec![t_ref_str],
            result: t_usize,
            abi: AbiSignature::default(),
        };
        let root_func = {
            let mut b = FuncBuilder::new(root_id, root_sig.clone());
            let p_s = b.param(t_ref_str, OriginId(0));
            let it = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(105),
                        link_name: sym_str_enc,
                    },
                    args: vec![p_s],
                    semantic: CallSemantic::Standard(StandardOperation::StrEncodeUtf16),
                    track_caller: CallerLocation::None,
                },
                t_enc,
                OriginId(0),
            );
            let mapped = b.op(
                FuncBuilder::ENTRY,
                OpKind::Aggregate {
                    ty: t_map,
                    variant: 0,
                    active_field: None,
                    fields: vec![it],
                },
                t_map,
                OriginId(0),
            );
            let out = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: map_id,
                        link_name: sym_map_from,
                    },
                    args: vec![mapped],
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::None,
                },
                t_usize,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
            b.finish()
        };

        let n_root = JsName::new("format_input".to_owned());
        let n_map = JsName::new("collect_map".to_owned());
        let table = BTreeMap::from([
            (
                n_root.clone(),
                mk_test_str_link_item("format_input", root_id, root_sig, &shared, true),
            ),
            (
                n_map.clone(),
                mk_test_str_link_item("collect_map", map_id, map_sig, &shared, false),
            ),
        ]);
        let funcs = BTreeMap::from([
            (n_root.clone(), Ok(&root_func)),
            (n_map.clone(), Ok(&map_func)),
        ]);
        let region = compute_host_str_region(HostStrRegionInput {
            table: &table,
            funcs: &funcs,
            repr_bodies: &BTreeMap::new(),
            item_index: &ItemIndex::new(),
            drop_glue: &DropGlueIndex::new(),
            native_string_enabled: true,
            native_vec_enabled: true,
            string_capacity_observed: false,
        });
        assert!(
            matches!(region, HostStrRegion::WholeProgram)
                || matches!(&region, HostStrRegion::Partitioned(a)
                    if a.host_items.contains(&n_root) && a.host_items.contains(&n_map)),
            "by-value Map<EncodeUtf16> with patched 3-field Chars + reborrow must stay HostUtf16, got {region:?}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests Join::join, fused NativeStrFromVec(join_generic_copy) + sep cast, and fail-closed spoofed/transparent/unfused negatives"
    )]
    fn str_slice_join_and_fused_join_generic_copy_stay_host_utf16_and_fail_closed() {
        use mires_jir_ssa::repr::BlockTarget;
        use mires_object::jir::types::{
            FieldDescriptor, FieldKey, HeapAllocator, IntWidth, JsFacts, JsShape, LayoutFacts,
            NominalAbi, PinnedBoundary, PointerForm, StructCandidate, StructMeta, TransparentField,
            TypeDescriptor,
        };

        let mut interns = Interns::new();
        let alloc_crate = 8888u64;
        let user_crate = 9999u64;
        let sym_string = interns.intern_str("String");
        let sym_vec = interns.intern_str("Vec");
        let sym_wrap = interns.intern_str("BadNewtype");
        let sym_inner = interns.intern_str("_0");
        let sym_join = interns.intern_str("alloc$str$impl_7_join$h0123456789abcdef");
        let sym_jgc = interns.intern_str("alloc$str$join_generic_copy$h9dae5ad3a620cc0b");
        let sym_from_vec = interns.intern_str("alloc$string$mires_str_from_vec");

        let mk_td = |id: TypeId, kind: TypeKind, is_indirect: bool| TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect,
                ..JsFacts::plain(id)
            },
        };

        let t_u8 = TypeId(10);
        let t_str = TypeId(11);
        let t_ref_str = TypeId(12);
        let t_slice_u8 = TypeId(13);
        let t_ref_u8_slice = TypeId(14);
        let t_string = TypeId(15);
        let t_vec_u8 = TypeId(16);
        let t_slice_string = TypeId(17);
        let t_ref_slice_string = TypeId(18);
        let t_slice_rstr = TypeId(19);
        let t_ref_slice_rstr = TypeId(20);
        let t_bad_wrap = TypeId(21);
        let t_slice_bad = TypeId(22);
        let t_ref_slice_bad = TypeId(23);

        interns.intern_type(mk_td(
            t_u8,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            false,
        ));
        let mut d_str = mk_td(t_str, TypeKind::Str, true);
        d_str.layout = LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap());
        interns.intern_type(d_str);
        let mut d_rstr = mk_td(
            t_ref_str,
            TypeKind::Reference {
                pointee: t_str,
                mutable: false,
            },
            false,
        );
        d_rstr.js.shape = JsShape::Pointer(PointerForm::Str);
        interns.intern_type(d_rstr);
        let mut d_su8 = mk_td(t_slice_u8, TypeKind::Slice(t_u8), true);
        d_su8.layout = LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap());
        interns.intern_type(d_su8);
        let mut d_rsu8 = mk_td(
            t_ref_u8_slice,
            TypeKind::Reference {
                pointee: t_slice_u8,
                mutable: false,
            },
            false,
        );
        d_rsu8.js.shape = JsShape::Pointer(PointerForm::FatSlice);
        interns.intern_type(d_rsu8);
        interns.intern_type(mk_td(
            t_string,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sym_string,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::String,
                        ..StructMeta::default()
                    },
                },
            },
            true,
        ));
        interns.intern_type(mk_td(
            t_vec_u8,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: 2,
                },
                args: vec![t_u8],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sym_vec,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            true,
        ));
        let mut d_ss = mk_td(t_slice_string, TypeKind::Slice(t_string), true);
        d_ss.layout = LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(4).unwrap());
        interns.intern_type(d_ss);
        let mut d_rss = mk_td(
            t_ref_slice_string,
            TypeKind::Reference {
                pointee: t_slice_string,
                mutable: false,
            },
            false,
        );
        d_rss.js.shape = JsShape::Pointer(PointerForm::FatSlice);
        interns.intern_type(d_rss);
        let mut d_sr = mk_td(t_slice_rstr, TypeKind::Slice(t_ref_str), true);
        d_sr.layout = LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(4).unwrap());
        interns.intern_type(d_sr);
        let mut d_rsr = mk_td(
            t_ref_slice_rstr,
            TypeKind::Reference {
                pointee: t_slice_rstr,
                mutable: false,
            },
            false,
        );
        d_rsr.js.shape = JsShape::Pointer(PointerForm::FatSlice);
        interns.intern_type(d_rsr);

        // User transparent newtype `#[repr(transparent)] struct BadNewtype(String)`.
        let mut d_bad = mk_td(
            t_bad_wrap,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: user_crate,
                    local_hash: 9,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sym_wrap,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(sym_inner),
                        ty: t_string,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            true,
        );
        d_bad.js.transparent = Some(TransparentField {
            field: mires_object::jir::types::FieldIdx(0),
            ty: t_string,
        });
        d_bad.js.peeled = t_string;
        interns.intern_type(d_bad);
        let mut d_sb = mk_td(t_slice_bad, TypeKind::Slice(t_bad_wrap), true);
        d_sb.layout = LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(4).unwrap());
        interns.intern_type(d_sb);
        let mut d_rsb = mk_td(
            t_ref_slice_bad,
            TypeKind::Reference {
                pointee: t_slice_bad,
                mutable: false,
            },
            false,
        );
        d_rsb.js.shape = JsShape::Pointer(PointerForm::FatSlice);
        interns.intern_type(d_rsb);

        let alloc_callee = |local_hash: u64, link_name| RCallee::Direct {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash,
                },
                instantiation: 0,
            },
            link_name,
        };
        let spoof_callee = |local_hash: u64, link_name| RCallee::Direct {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: user_crate,
                    local_hash,
                },
                instantiation: 0,
            },
            link_name,
        };

        // 1. Positive: Fused `NativeStrFromVec(Invoke(join_generic_copy(&[String], sep as &[u8])))`.
        let sig_fused = Signature {
            arguments: vec![t_ref_slice_string, t_ref_str],
            result: t_string,
            abi: AbiSignature::default(),
        };
        let f_fused = {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: user_crate,
                        local_hash: 1,
                    },
                    instantiation: 0,
                },
                sig_fused.clone(),
            );
            let p_sl = b.param(t_ref_slice_string, OriginId(0));
            let p_sep = b.param(t_ref_str, OriginId(0));
            let bb_norm = b.block();
            let bb_unw = b.block();
            let sep_bytes = b.op(
                FuncBuilder::ENTRY,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: p_sep,
                    from: t_ref_str,
                    to: t_ref_u8_slice,
                },
                t_ref_u8_slice,
                OriginId(0),
            );
            let vec_res = b.invoke_op(
                FuncBuilder::ENTRY,
                mires_jir_ssa::repr::CallLikeThrowingOpKind::Call {
                    callee: alloc_callee(10, sym_jgc),
                    args: vec![p_sl, sep_bytes],
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::None,
                },
                t_vec_u8,
                OriginId(0),
                BlockTarget::bare(bb_norm),
                BlockTarget::bare(bb_unw),
            );
            let str_res = b.op(
                bb_norm,
                OpKind::Call {
                    callee: alloc_callee(11, sym_from_vec),
                    args: vec![vec_res],
                    semantic: CallSemantic::Standard(StandardOperation::NativeStrFromVec),
                    track_caller: CallerLocation::None,
                },
                t_string,
                OriginId(0),
            );
            b.terminate(bb_norm, RTerm::Return(Some(str_res)));
            b.terminate(bb_unw, RTerm::Throw(None));
            b.finish()
        };
        assert!(
            !func_locally_requires_bytes(&f_fused, &interns),
            "fused Invoke(join_generic_copy) + sep cast + NativeStrFromVec must stay HostUtf16"
        );
        let fused = find_fused_str_joins(&f_fused, &interns);
        assert_eq!(fused.join_calls.len(), 1);
        assert_eq!(fused.from_vec_calls.len(), 1);
        assert_eq!(fused.elided_sep_casts.len(), 1);

        // 2. Positive: Direct `<[&str] as Join<&str>>::join` stays HostUtf16.
        let sig_direct = Signature {
            arguments: vec![t_ref_slice_rstr, t_ref_str],
            result: t_string,
            abi: AbiSignature::default(),
        };
        let f_direct = {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: user_crate,
                        local_hash: 2,
                    },
                    instantiation: 0,
                },
                sig_direct.clone(),
            );
            let p_sl = b.param(t_ref_slice_rstr, OriginId(0));
            let p_sep = b.param(t_ref_str, OriginId(0));
            let res = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: alloc_callee(12, sym_join),
                    args: vec![p_sl, p_sep],
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::None,
                },
                t_string,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(res)));
            b.finish()
        };
        assert!(!func_locally_requires_bytes(&f_direct, &interns));
        let OpKind::Call { callee, args, .. } =
            &f_direct.blocks[FuncBuilder::ENTRY].plain_ops[0].kind
        else {
            unreachable!()
        };
        assert_eq!(
            classify_str_slice_join_call(
                callee,
                args,
                f_direct.blocks[FuncBuilder::ENTRY].plain_ops[0].result,
                &f_direct,
                &interns,
            ),
            Some(StrJoinKind::SliceJoinStr {
                elem: StrJoinElemKind::StrRef
            })
        );

        // 3. Negative: Spoofed user crate_id with stdlib link_name MUST fail closed.
        assert_eq!(
            classify_str_slice_join_call(
                &spoof_callee(12, sym_join),
                args,
                f_direct.blocks[FuncBuilder::ENTRY].plain_ops[0].result,
                &f_direct,
                &interns,
            ),
            None,
            "spoofed non-alloc crate_id must be rejected"
        );

        // 4. Negative: Transparent user newtype slice `&[BadNewtype]` MUST fail closed.
        let f_bad_elem = {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: user_crate,
                        local_hash: 3,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![t_ref_slice_bad, t_ref_str],
                    result: t_string,
                    abi: AbiSignature::default(),
                },
            );
            let p_sl = b.param(t_ref_slice_bad, OriginId(0));
            let p_sep = b.param(t_ref_str, OriginId(0));
            let res = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: alloc_callee(13, sym_join),
                    args: vec![p_sl, p_sep],
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::None,
                },
                t_string,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(res)));
            b.finish()
        };
        let OpKind::Call { callee, args, .. } =
            &f_bad_elem.blocks[FuncBuilder::ENTRY].plain_ops[0].kind
        else {
            unreachable!()
        };
        assert_eq!(
            classify_str_slice_join_call(
                callee,
                args,
                f_bad_elem.blocks[FuncBuilder::ENTRY].plain_ops[0].result,
                &f_bad_elem,
                &interns,
            ),
            None,
            "transparent user newtype over String must be rejected"
        );

        // 5. Negative: Unfused `join_generic_copy` (returns `Vec<u8>` directly) MUST NOT fuse.
        let f_unfused = {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: user_crate,
                        local_hash: 4,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![t_ref_slice_string, t_ref_u8_slice],
                    result: t_vec_u8,
                    abi: AbiSignature::default(),
                },
            );
            let p_sl = b.param(t_ref_slice_string, OriginId(0));
            let p_sep = b.param(t_ref_u8_slice, OriginId(0));
            let vec_res = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: alloc_callee(10, sym_jgc),
                    args: vec![p_sl, p_sep],
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::None,
                },
                t_vec_u8,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(vec_res)));
            b.finish()
        };
        assert!(
            find_fused_str_joins(&f_unfused, &interns)
                .join_calls
                .is_empty(),
            "unfused join_generic_copy must not be fused"
        );

        // 6. Region check: `f_fused` and `f_direct` stay HostUtf16 even when `join_generic_copy`'s
        //    own body is in `bytes_items`!
        let shared = std::sync::Arc::new(interns);
        let n_fused = JsName::new("exp_fused".to_owned());
        let n_direct = JsName::new("exp_direct".to_owned());
        let table = BTreeMap::from([
            (
                n_fused.clone(),
                mk_test_str_link_item("exp_fused", f_fused.item, sig_fused, &shared, true),
            ),
            (
                n_direct.clone(),
                mk_test_str_link_item("exp_direct", f_direct.item, sig_direct, &shared, true),
            ),
        ]);
        let funcs = BTreeMap::from([
            (n_fused.clone(), Ok(&f_fused)),
            (n_direct.clone(), Ok(&f_direct)),
        ]);
        let region = compute_host_str_region(HostStrRegionInput {
            table: &table,
            funcs: &funcs,
            repr_bodies: &BTreeMap::new(),
            item_index: &ItemIndex::new(),
            drop_glue: &DropGlueIndex::new(),
            native_string_enabled: true,
            native_vec_enabled: true,
            string_capacity_observed: false,
        });
        assert!(
            matches!(region, HostStrRegion::WholeProgram)
                || matches!(&region, HostStrRegion::Partitioned(a)
                    if a.host_items.contains(&n_fused) && a.host_items.contains(&n_direct)),
            "StrJoin callers must stay in HostUtf16 region, got {region:?}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests Gate 1A Map<EncodeUtf16,ZST>, Gate 1B fused join CellAlloc/CellStore staging, and Gate 3 core::slice::ascii::is_ascii in HostStrRegion"
    )]
    fn host_str_region_map_encode_utf16_fused_join_cell_staging_and_core_is_ascii() {
        use mires_jir_ssa::repr::{BlockTarget, FuncBuilder};
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{AbiSignature, Signature};
        use mires_object::jir::types::{
            AdtKind, FieldDescriptor, FieldIdx, FieldKey, HeapAllocator, IntFacts, IntWidth,
            JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary, PointerForm,
            StructCandidate, StructMeta, TransparentField, TypeDescriptor, TypeKind,
        };

        let mut interns = Interns::new();
        let alloc_crate = 7u64;
        let core_crate = 1u64;
        let user_crate = 99u64;

        let sym_str_name = interns.intern_str("String");
        let sym_vec_name = interns.intern_str("Vec");
        let sym_enc = interns.intern_str("EncodeUtf16");
        let sym_map = interns.intern_str("Map");
        let sym_chars = interns.intern_str("chars");
        let sym_extra = interns.intern_str("extra");
        let sym_iter = interns.intern_str("iter");
        let sym_f = interns.intern_str("f");
        let sym_jgc = interns.intern_str("alloc$str$join_generic_copy$h0123456789abcdef");
        let sym_from_vec = interns.intern_str("alloc$string$mires_str_from_vec");
        let sym_str_enc = interns.intern_str("core$str$encode_utf16");
        let sym_enc_next = interns.intern_str("core$str$EncodeUtf16$next");
        let sym_core_ascii =
            interns.intern_str("core$slice$ascii$is_ascii$runtime$h0123456789abcdef");
        let sym_other_call = interns.intern_str("user$side_effect");

        let mk_td = |id: TypeId, kind: TypeKind, indirect: bool, zst: bool| TypeDescriptor {
            id,
            name: None,
            kind,
            layout: if zst {
                LayoutFacts::sized(0, std::num::NonZeroU64::new(1).unwrap())
            } else {
                LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap())
            },
            js: JsFacts {
                is_indirect: indirect,
                ..JsFacts::plain(id)
            },
        };

        let t_u8 = TypeId(1);
        let t_bool = TypeId(2);
        let t_u16 = TypeId(3);
        let t_str = TypeId(4);
        let t_ref_str = TypeId(5);
        let t_u8_slice = TypeId(6);
        let t_ref_u8_slice = TypeId(7);
        let t_vec_u8 = TypeId(8);
        let t_string = TypeId(9);
        let t_slice_string = TypeId(10);
        let t_ref_slice_string = TypeId(11);
        let t_chars = TypeId(12);
        let t_enc = TypeId(13);
        let t_zst = TypeId(14);
        let t_map = TypeId(15);
        let t_mut_map = TypeId(16);
        let t_mut_enc = TypeId(17);
        let t_ref_ref_str = TypeId(18);

        let mut d_u8 = mk_td(
            t_u8,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            false,
            false,
        );
        d_u8.js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W8,
        });
        interns.intern_type(d_u8);
        interns.intern_type(mk_td(t_bool, TypeKind::Bool, false, false));
        let mut d_u16 = mk_td(
            t_u16,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W16,
            },
            false,
            false,
        );
        d_u16.js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W16,
        });
        interns.intern_type(d_u16);
        interns.intern_type(mk_td(t_str, TypeKind::Str, true, false));
        let mut d_ref_str = mk_td(
            t_ref_str,
            TypeKind::Reference {
                pointee: t_str,
                mutable: false,
            },
            false,
            false,
        );
        d_ref_str.js.shape = JsShape::Pointer(PointerForm::Str);
        interns.intern_type(d_ref_str);
        interns.intern_type(mk_td(t_u8_slice, TypeKind::Slice(t_u8), true, false));
        let mut d_ref_u8 = mk_td(
            t_ref_u8_slice,
            TypeKind::Reference {
                pointee: t_u8_slice,
                mutable: false,
            },
            false,
            false,
        );
        d_ref_u8.js.shape = JsShape::Pointer(PointerForm::FatSlice);
        interns.intern_type(d_ref_u8);
        interns.intern_type(mk_td(
            t_vec_u8,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: 20,
                },
                args: vec![t_u8],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sym_vec_name,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            true,
            false,
        ));
        interns.intern_type(mk_td(
            t_string,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: 21,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sym_str_name,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::String,
                        ..StructMeta::default()
                    },
                },
            },
            true,
            false,
        ));
        interns.intern_type(mk_td(
            t_slice_string,
            TypeKind::Slice(t_string),
            true,
            false,
        ));
        let mut d_ref_sl_str = mk_td(
            t_ref_slice_string,
            TypeKind::Reference {
                pointee: t_slice_string,
                mutable: false,
            },
            false,
            false,
        );
        d_ref_sl_str.js.shape = JsShape::Pointer(PointerForm::FatSlice);
        interns.intern_type(d_ref_sl_str);

        interns.intern_type(mk_td(
            t_chars,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: core_crate,
                    local_hash: 22,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sym_chars,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            true,
            false,
        ));
        interns.intern_type(mk_td(
            t_enc,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: core_crate,
                    local_hash: 23,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sym_enc,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(sym_chars),
                            ty: t_chars,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(sym_extra),
                            ty: t_u16,
                            offset: 8,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            true,
            false,
        ));
        interns.intern_type(mk_td(t_zst, TypeKind::Tuple(Vec::new()), false, true));
        let mut d_map = mk_td(
            t_map,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: core_crate,
                    local_hash: 24,
                },
                args: vec![t_enc, t_zst],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sym_map,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(sym_iter),
                            ty: t_enc,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(sym_f),
                            ty: t_zst,
                            offset: 16,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            true,
            false,
        );
        d_map.js.peeled = t_enc;
        d_map.js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: t_enc,
        });
        interns.intern_type(d_map);
        let mut d_mut_map = mk_td(
            t_mut_map,
            TypeKind::Reference {
                pointee: t_map,
                mutable: true,
            },
            false,
            false,
        );
        d_mut_map.js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.intern_type(d_mut_map);
        let mut d_mut_enc = mk_td(
            t_mut_enc,
            TypeKind::Reference {
                pointee: t_enc,
                mutable: true,
            },
            false,
            false,
        );
        d_mut_enc.js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.intern_type(d_mut_enc);
        let mut d_rr_str = mk_td(
            t_ref_ref_str,
            TypeKind::Reference {
                pointee: t_ref_str,
                mutable: false,
            },
            false,
            false,
        );
        d_rr_str.js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.intern_type(d_rr_str);

        // Gate 1A: `Map<EncodeUtf16, ZST>` stays in `HostUtf16` (does NOT require `Bytes`).
        let f_map = {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: user_crate,
                        local_hash: 1,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![t_ref_str],
                    result: t_zst,
                    abi: AbiSignature::default(),
                },
            );
            let p_s = b.param(t_ref_str, OriginId(0));
            let e = FuncBuilder::ENTRY;
            let enc = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: core_crate,
                                local_hash: 50,
                            },
                            instantiation: 0,
                        },
                        link_name: sym_str_enc,
                    },
                    args: vec![p_s],
                    semantic: CallSemantic::Standard(StandardOperation::StrEncodeUtf16),
                    track_caller: CallerLocation::None,
                },
                t_enc,
                OriginId(0),
            );
            let zst = b.op(e, OpKind::Const(ConstTree::Unit), t_zst, OriginId(0));
            let mv = b.op(
                e,
                OpKind::Aggregate {
                    ty: t_map,
                    variant: 0,
                    active_field: None,
                    fields: vec![enc, zst],
                },
                t_map,
                OriginId(0),
            );
            let ref_map = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(mv),
                    path: Vec::new(),
                    mutable: true,
                },
                t_mut_map,
                OriginId(0),
            );
            let ref_enc = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(ref_map),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: t_enc,
                        },
                    ],
                    mutable: true,
                },
                t_mut_enc,
                OriginId(0),
            );
            b.effect(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: core_crate,
                                local_hash: 51,
                            },
                            instantiation: 0,
                        },
                        link_name: sym_enc_next,
                    },
                    args: vec![ref_enc],
                    semantic: CallSemantic::Standard(StandardOperation::EncodeUtf16Next),
                    track_caller: CallerLocation::None,
                },
                OriginId(0),
            );
            b.terminate(e, RTerm::Return(Some(zst)));
            b.finish()
        };
        assert!(
            !func_locally_requires_bytes(&f_map, &interns),
            "Map<EncodeUtf16, ZST> wrapper must not force Bytes mode"
        );

        // Gate 1B: `Invoke(join_generic_copy)` -> `normal_sole_succ` with unrelated
        // `CellAlloc` + `CellStore` + `BorrowView` before `Move` + `NativeStrFromVec`.
        let build_join_case = |store_vec_in_cell: bool, insert_call: bool| {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: user_crate,
                        local_hash: 2,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![t_ref_slice_string, t_ref_str, t_ref_str],
                    result: t_string,
                    abi: AbiSignature::default(),
                },
            );
            let p_sl = b.param(t_ref_slice_string, OriginId(0));
            let p_sep = b.param(t_ref_str, OriginId(0));
            let p_text = b.param(t_ref_str, OriginId(0));
            let bb_norm = b.block();
            let bb_unw = b.block();
            let sep_bytes = b.op(
                FuncBuilder::ENTRY,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: p_sep,
                    from: t_ref_str,
                    to: t_ref_u8_slice,
                },
                t_ref_u8_slice,
                OriginId(0),
            );
            let vec_res = b.invoke_op(
                FuncBuilder::ENTRY,
                mires_jir_ssa::repr::CallLikeThrowingOpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: alloc_crate,
                                local_hash: 10,
                            },
                            instantiation: 0,
                        },
                        link_name: sym_jgc,
                    },
                    args: vec![p_sl, sep_bytes],
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::None,
                },
                t_vec_u8,
                OriginId(0),
                BlockTarget::bare(bb_norm),
                BlockTarget::bare(bb_unw),
            );
            let c_text = b.cell(
                if store_vec_in_cell {
                    t_vec_u8
                } else {
                    t_ref_str
                },
                false,
                OriginId(0),
            );
            b.effect(bb_norm, OpKind::CellAlloc(c_text), OriginId(0));
            b.effect(
                bb_norm,
                OpKind::CellStore {
                    cell: c_text,
                    v: if store_vec_in_cell { vec_res } else { p_text },
                },
                OriginId(0),
            );
            let _ref_text = b.op(
                bb_norm,
                OpKind::BorrowView {
                    root: Root::Cell(c_text),
                    path: Vec::new(),
                    mutable: false,
                },
                t_ref_ref_str,
                OriginId(0),
            );
            if insert_call {
                b.effect(
                    bb_norm,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: user_crate,
                                    local_hash: 99,
                                },
                                instantiation: 0,
                            },
                            link_name: sym_other_call,
                        },
                        args: Vec::new(),
                        semantic: CallSemantic::Ordinary,
                        track_caller: CallerLocation::None,
                    },
                    OriginId(0),
                );
            }
            let moved = b.op(bb_norm, OpKind::Move(vec_res), t_vec_u8, OriginId(0));
            let str_res = b.op(
                bb_norm,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: alloc_crate,
                                local_hash: 11,
                            },
                            instantiation: 0,
                        },
                        link_name: sym_from_vec,
                    },
                    args: vec![moved],
                    semantic: CallSemantic::Standard(StandardOperation::NativeStrFromVec),
                    track_caller: CallerLocation::None,
                },
                t_string,
                OriginId(0),
            );
            b.terminate(bb_norm, RTerm::Return(Some(str_res)));
            b.terminate(bb_unw, RTerm::Throw(None));
            b.finish()
        };

        let f_join_ok = build_join_case(false, false);
        assert_eq!(
            find_fused_str_joins(&f_join_ok, &interns).join_calls.len(),
            1,
            "unrelated CellAlloc/CellStore/BorrowView before NativeStrFromVec must fuse"
        );
        assert!(!func_locally_requires_bytes(&f_join_ok, &interns));

        // Negative 1B-a: storing `vec_res` into a cell MUST fail closed.
        let f_join_leak = build_join_case(true, false);
        assert!(
            find_fused_str_joins(&f_join_leak, &interns)
                .join_calls
                .is_empty(),
            "CellStore of join_generic_copy result MUST fail closed"
        );

        // Negative 1B-b: intervening arbitrary `Call` MUST fail closed.
        let f_join_call = build_join_case(false, true);
        assert!(
            find_fused_str_joins(&f_join_call, &interns)
                .join_calls
                .is_empty(),
            "intervening Call between join_generic_copy and NativeStrFromVec MUST fail closed"
        );

        // Gate 3: MIR-inlined `s.is_ascii()` (`Cast(&str -> &[u8])` + `core::slice::ascii::is_ascii::runtime`)
        // stays in `HostUtf16` when authenticated `is_core`, and fails closed when spoofed!
        let core_ascii_item = ItemId {
            definition: DefinitionId {
                crate_id: core_crate,
                local_hash: 77,
            },
            instantiation: 0,
        };
        let spoof_ascii_item = ItemId {
            definition: DefinitionId {
                crate_id: user_crate,
                local_hash: 77,
            },
            instantiation: 0,
        };
        let build_ascii_fn = |local_hash: u64, callee_item: ItemId| {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: user_crate,
                        local_hash,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![t_ref_str],
                    result: t_bool,
                    abi: AbiSignature::default(),
                },
            );
            let p_s = b.param(t_ref_str, OriginId(0));
            let bytes = b.op(
                FuncBuilder::ENTRY,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: p_s,
                    from: t_ref_str,
                    to: t_ref_u8_slice,
                },
                t_ref_u8_slice,
                OriginId(0),
            );
            let res = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: callee_item,
                        link_name: sym_core_ascii,
                    },
                    args: vec![bytes],
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::None,
                },
                t_bool,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(res)));
            b.finish()
        };
        let f_ascii_ok = build_ascii_fn(3, core_ascii_item);
        let f_ascii_spoof = build_ascii_fn(4, spoof_ascii_item);
        let mut item_index = ItemIndex::new();
        item_index.insert(
            core_ascii_item,
            crate::lower::js::host::ItemEntry {
                name: "core$slice$ascii$is_ascii$runtime$h0123456789abcdef".to_owned(),
                params: Some(1),
                result: None,
                arguments: Vec::new(),
                caller_location: false,
                caller_location_def: None,
                is_core: true,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
        item_index.insert(
            spoof_ascii_item,
            crate::lower::js::host::ItemEntry {
                name: "core$slice$ascii$is_ascii$runtime$h0123456789abcdef".to_owned(),
                params: Some(1),
                result: None,
                arguments: Vec::new(),
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
        let shared = std::sync::Arc::new(interns);
        let n_ok = JsName::new("exp_ascii_ok".to_owned());
        let n_spoof = JsName::new("internal_ascii_spoof".to_owned());
        let table = BTreeMap::from([
            (
                n_ok.clone(),
                mk_test_str_link_item(
                    "exp_ascii_ok",
                    f_ascii_ok.item,
                    f_ascii_ok.sig.clone(),
                    &shared,
                    true,
                ),
            ),
            (
                n_spoof.clone(),
                mk_test_str_link_item(
                    "internal_ascii_spoof",
                    f_ascii_spoof.item,
                    f_ascii_spoof.sig.clone(),
                    &shared,
                    false,
                ),
            ),
        ]);
        let funcs = BTreeMap::from([
            (n_ok.clone(), Ok(&f_ascii_ok)),
            (n_spoof.clone(), Ok(&f_ascii_spoof)),
        ]);
        let region = compute_host_str_region(HostStrRegionInput {
            table: &table,
            funcs: &funcs,
            repr_bodies: &BTreeMap::new(),
            item_index: &item_index,
            drop_glue: &DropGlueIndex::new(),
            native_string_enabled: true,
            native_vec_enabled: true,
            string_capacity_observed: false,
        });
        assert!(
            matches!(&region, HostStrRegion::Partitioned(a)
                if a.host_items.contains(&n_ok) && !a.host_items.contains(&n_spoof)),
            "authenticated core is_ascii::runtime must stay HostUtf16 while spoofed user item must require Bytes, got {region:?}"
        );
        // Standalone spoofed export must fail closed to `Disabled`.
        let n_spoof_exp = JsName::new("exp_ascii_spoof".to_owned());
        let spoof_table = BTreeMap::from([(
            n_spoof_exp.clone(),
            mk_test_str_link_item(
                "exp_ascii_spoof",
                f_ascii_spoof.item,
                f_ascii_spoof.sig.clone(),
                &shared,
                true,
            ),
        )]);
        let spoof_funcs = BTreeMap::from([(n_spoof_exp, Ok(&f_ascii_spoof))]);
        let spoof_region = compute_host_str_region(HostStrRegionInput {
            table: &spoof_table,
            funcs: &spoof_funcs,
            repr_bodies: &BTreeMap::new(),
            item_index: &item_index,
            drop_glue: &DropGlueIndex::new(),
            native_string_enabled: true,
            native_vec_enabled: true,
            string_capacity_observed: false,
        });
        assert!(
            matches!(spoof_region, HostStrRegion::Disabled),
            "spoofed user is_ascii::runtime export MUST fail closed to Disabled, got {spoof_region:?}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "builds transparent wrapper, string, and pointer type fixtures for cast_requires_bytes positive and negative checks"
    )]
    fn cast_requires_bytes_allows_same_peeled_thin_ptr_and_rejects_reinterp() {
        use std::num::NonZeroU64;

        use mires_object::jir::types::{
            AdtKind, FieldDescriptor, FieldIdx, FieldKey, HeapAllocator, NominalAbi,
            PinnedBoundary, PointerForm, StructCandidate, StructMeta, TransparentField,
        };

        let mut interns = Interns::default();
        let sized = |s: u64, a: u64| LayoutFacts::sized(s, std::num::NonZeroU64::new(a).unwrap());
        let t_u8 = TypeId(1);
        let t_str = TypeId(2);
        let t_ref_str = TypeId(3);
        let t_with_str = TypeId(4);
        let t_unsafe_cell = TypeId(5);
        let t_maybe_uninit = TypeId(6);
        let t_manually_drop = TypeId(7);
        let t_string = TypeId(8);
        let t_vec_u8 = TypeId(9);
        let t_const_with = TypeId(10);
        let t_mut_with = TypeId(11);
        let t_const_uc = TypeId(12);
        let t_const_mu = TypeId(13);
        let t_const_md = TypeId(14);
        let t_const_str = TypeId(15);
        let t_mut_str = TypeId(16);
        let t_const_string = TypeId(17);
        let t_const_vec = TypeId(18);
        let t_const_u8 = TypeId(19);

        let s_with = interns.intern_str("WithStr");
        let s_uc = interns.intern_str("UnsafeCell");
        let s_mu = interns.intern_str("MaybeUninit");
        let s_md = interns.intern_str("ManuallyDrop");
        let s_str_ty = interns.intern_str("String");
        let s_vec = interns.intern_str("Vec");
        let s_f0 = interns.intern_str("f0");

        interns.types.insert(TypeDescriptor {
            id: t_u8,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: sized(1, 1),
            js: JsFacts::plain(t_u8),
        });
        interns.types.insert(TypeDescriptor {
            id: t_str,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(t_str),
        });
        interns.types.insert(TypeDescriptor {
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
        interns.types.insert(TypeDescriptor {
            id: t_with_str,
            name: Some(s_with),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_with,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: t_ref_str,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(8, 4),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_with_str)
            },
        });
        let mk_transparent =
            |id: TypeId, name: mires_object::jir::StrId, hash: u64| TypeDescriptor {
                id,
                name: Some(name),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: hash,
                    },
                    args: vec![t_with_str],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: t_with_str,
                            offset: 0,
                        }]),
                        meta: StructMeta::default(),
                    },
                },
                layout: sized(8, 4),
                js: JsFacts {
                    is_indirect: true,
                    transparent: Some(TransparentField {
                        field: FieldIdx(0),
                        ty: t_with_str,
                    }),
                    peeled: t_with_str,
                    ..JsFacts::plain(id)
                },
            };
        interns.types.insert(mk_transparent(t_unsafe_cell, s_uc, 2));
        interns
            .types
            .insert(mk_transparent(t_maybe_uninit, s_mu, 3));
        interns
            .types
            .insert(mk_transparent(t_manually_drop, s_md, 4));
        interns.types.insert(TypeDescriptor {
            id: t_string,
            name: Some(s_str_ty),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 5,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_str_ty,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::String,
                        ..StructMeta::default()
                    },
                },
            },
            layout: sized(12, 4),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_string)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_vec_u8,
            name: Some(s_vec),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 6,
                },
                args: vec![t_u8],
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
            layout: sized(12, 4),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_vec_u8)
            },
        });

        let mk_raw =
            |id: TypeId, pointee: TypeId, mutable: bool, form: PointerForm| TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::RawPointer { pointee, mutable },
                layout: sized(4, 4),
                js: JsFacts {
                    shape: JsShape::Pointer(form),
                    ..JsFacts::plain(id)
                },
            };
        interns
            .types
            .insert(mk_raw(t_const_with, t_with_str, false, PointerForm::Thin));
        interns
            .types
            .insert(mk_raw(t_mut_with, t_with_str, true, PointerForm::Thin));
        interns
            .types
            .insert(mk_raw(t_const_uc, t_unsafe_cell, false, PointerForm::Thin));
        interns
            .types
            .insert(mk_raw(t_const_mu, t_maybe_uninit, false, PointerForm::Thin));
        interns.types.insert(mk_raw(
            t_const_md,
            t_manually_drop,
            false,
            PointerForm::Thin,
        ));
        interns
            .types
            .insert(mk_raw(t_const_str, t_str, false, PointerForm::Str));
        interns
            .types
            .insert(mk_raw(t_mut_str, t_str, true, PointerForm::Str));
        interns
            .types
            .insert(mk_raw(t_const_string, t_string, false, PointerForm::Thin));
        interns
            .types
            .insert(mk_raw(t_const_vec, t_vec_u8, false, PointerForm::Thin));
        interns
            .types
            .insert(mk_raw(t_const_u8, t_u8, false, PointerForm::Thin));

        let t_ref_with = TypeId(30);
        let t_nonnull_with = TypeId(31);
        let t_slice_with = TypeId(32);
        let t_const_slice_with = TypeId(33);
        let t_slice_string = TypeId(34);
        let t_const_slice_string = TypeId(35);
        let t_ref_str_only = TypeId(36);
        let t_slice_u8 = TypeId(37);
        let t_ref_slice_u8 = TypeId(38);
        interns.types.insert(TypeDescriptor {
            id: t_ref_with,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_with_str,
                mutable: false,
            },
            layout: sized(4, 4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(t_ref_with)
            },
        });
        let s_nonnull = interns.intern_str("NonNull");
        let s_pointer = interns.intern_str("pointer");
        interns.types.insert(TypeDescriptor {
            id: t_nonnull_with,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 0x101,
                },
                args: vec![t_with_str],
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_nonnull,
                    fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_pointer),
                        ty: t_const_with,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(4, 4),
            js: JsFacts {
                transparent: Some(TransparentField {
                    field: mires_object::jir::types::FieldIdx(0),
                    ty: t_const_with,
                }),
                peeled: t_const_with,
                shape: JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(t_nonnull_with)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_slice_with,
            name: None,
            kind: TypeKind::Slice(t_with_str),
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(t_slice_with),
        });
        interns.types.insert(mk_raw(
            t_const_slice_with,
            t_slice_with,
            false,
            PointerForm::FatSlice,
        ));
        interns.types.insert(TypeDescriptor {
            id: t_slice_string,
            name: None,
            kind: TypeKind::Slice(t_string),
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(t_slice_string),
        });
        interns.types.insert(mk_raw(
            t_const_slice_string,
            t_slice_string,
            false,
            PointerForm::FatSlice,
        ));
        interns.types.insert(TypeDescriptor {
            id: t_ref_str_only,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_str,
                mutable: false,
            },
            layout: sized(8, 4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Str),
                ..JsFacts::plain(t_ref_str_only)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_slice_u8,
            name: None,
            kind: TypeKind::Slice(t_u8),
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(t_slice_u8),
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_slice_u8,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_slice_u8,
                mutable: false,
            },
            layout: sized(8, 4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::FatSlice),
                ..JsFacts::plain(t_ref_slice_u8)
            },
        });

        let types = &interns.types;
        // Positive: thin PtrToPtr & Transmute with identical sized peeled pointee (including
        // `NonNull<T> <-> *const T <-> &T`) and thin slice-to-element extraction (`*const [T] -> *const T`)
        // require NO bytes.
        assert!(!cast_requires_bytes(
            types,
            CastKind::PtrToPtr,
            t_const_uc,
            t_const_with
        ));
        assert!(!cast_requires_bytes(
            types,
            CastKind::PtrToPtr,
            t_mut_with,
            t_const_with
        ));
        assert!(!cast_requires_bytes(
            types,
            CastKind::PtrToPtr,
            t_const_mu,
            t_const_with
        ));
        assert!(!cast_requires_bytes(
            types,
            CastKind::PtrToPtr,
            t_const_md,
            t_const_with
        ));
        assert!(!cast_requires_bytes(
            types,
            CastKind::Transmute,
            t_const_uc,
            t_const_with
        ));
        assert!(!cast_requires_bytes(
            types,
            CastKind::Transmute,
            t_nonnull_with,
            t_const_with
        ));
        assert!(!cast_requires_bytes(
            types,
            CastKind::Transmute,
            t_nonnull_with,
            t_ref_with
        ));
        assert!(!cast_requires_bytes(
            types,
            CastKind::Transmute,
            t_const_slice_with,
            t_const_with
        ));
        assert!(!cast_requires_bytes(
            types,
            CastKind::PtrToPtr,
            t_const_slice_string,
            t_const_string
        ));

        // Negative (fail closed): unsized `*const str -> *mut str`, `&str -> &[u8]`, distinct
        // peeled pointees (`*const String -> *const Vec<u8>`, `*const WithStr -> *const u8`), and
        // byte-reinterpreting or string/vec-crossing slice-to-elem Transmutes.
        assert!(cast_requires_bytes(
            types,
            CastKind::PtrToPtr,
            t_const_str,
            t_mut_str
        ));
        assert!(cast_requires_bytes(
            types,
            CastKind::Transmute,
            t_ref_str_only,
            t_ref_slice_u8
        ));
        assert!(cast_requires_bytes(
            types,
            CastKind::PtrToPtr,
            t_const_string,
            t_const_vec
        ));
        assert!(cast_requires_bytes(
            types,
            CastKind::Transmute,
            t_const_string,
            t_const_vec
        ));
        assert!(cast_requires_bytes(
            types,
            CastKind::PtrToPtr,
            t_const_with,
            t_const_u8
        ));
        assert!(cast_requires_bytes(
            types,
            CastKind::Transmute,
            t_const_slice_with,
            t_const_u8
        ));
        assert!(cast_requires_bytes(
            types,
            CastKind::Transmute,
            t_const_slice_string,
            t_const_vec
        ));
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "constructs full join_generic_copy + NativeStrFromVec SSA fixtures for benign staging and fail-closed call checks"
    )]
    fn find_fused_str_joins_accepts_benign_staging_and_fails_closed_on_calls() {
        use std::num::NonZeroU64;

        use mires_object::jir::types::{
            AdtKind, FieldDescriptor, FieldKey, HeapAllocator, NominalAbi, PinnedBoundary,
            PointerForm, StructCandidate, StructMeta,
        };

        let mut interns = Interns::default();
        let sized = |s: u64, a: u64| LayoutFacts::sized(s, std::num::NonZeroU64::new(a).unwrap());
        let t_u8 = TypeId(1);
        let t_str = TypeId(2);
        let t_ref_str = TypeId(3);
        let t_slice_u8 = TypeId(4);
        let t_ref_u8 = TypeId(5);
        let t_string = TypeId(6);
        let t_vec_u8 = TypeId(7);
        let t_slice_str = TypeId(8);
        let t_ref_slice_str = TypeId(9);
        let t_vec_str = TypeId(10);
        let t_ref_vec_str = TypeId(11);
        let t_wrap = TypeId(12);

        let s_str_ty = interns.intern_str("String");
        let s_vec = interns.intern_str("Vec");
        let s_wrap = interns.intern_str("Wrap");
        let s_f0 = interns.intern_str("v");
        let sym_join = interns.intern_str("alloc$str$join_generic_copy$h9dae5ad3a620cc0b");
        let sym_from_vec = interns.intern_str("mires_str_from_vec");
        let sym_vec_as_slice = interns.intern_str("mires_vec_as_slice");
        let sym_user = interns.intern_str("user_side_effect");

        interns.types.insert(TypeDescriptor {
            id: t_u8,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: sized(1, 1),
            js: JsFacts::plain(t_u8),
        });
        interns.types.insert(TypeDescriptor {
            id: t_str,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(t_str),
        });
        interns.types.insert(TypeDescriptor {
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
        interns.types.insert(TypeDescriptor {
            id: t_slice_u8,
            name: None,
            kind: TypeKind::Slice(t_u8),
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(t_slice_u8),
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_u8,
            name: None,
            kind: TypeKind::Reference {
                mutable: false,
                pointee: t_slice_u8,
            },
            layout: sized(8, 4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::FatSlice),
                ..JsFacts::plain(t_ref_u8)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_string,
            name: Some(s_str_ty),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 10,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_str_ty,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::String,
                        ..StructMeta::default()
                    },
                },
            },
            layout: sized(12, 4),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_string)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_vec_u8,
            name: Some(s_vec),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 11,
                },
                args: vec![t_u8],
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
            layout: sized(12, 4),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_vec_u8)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_slice_str,
            name: None,
            kind: TypeKind::Slice(t_string),
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(t_slice_str),
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_slice_str,
            name: None,
            kind: TypeKind::Reference {
                mutable: false,
                pointee: t_slice_str,
            },
            layout: sized(8, 4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::FatSlice),
                ..JsFacts::plain(t_ref_slice_str)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_vec_str,
            name: Some(s_vec),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 12,
                },
                args: vec![t_string],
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
            layout: sized(12, 4),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_vec_str)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_vec_str,
            name: None,
            kind: TypeKind::Reference {
                mutable: false,
                pointee: t_vec_str,
            },
            layout: sized(4, 4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(t_ref_vec_str)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_wrap,
            name: Some(s_wrap),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 13,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_wrap,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: t_ref_slice_str,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(8, 4),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_wrap)
            },
        });

        let sym_space = interns.intern_str(" ");
        let build = |with_user_call: bool| -> Func {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 3,
                        local_hash: if with_user_call { 2 } else { 1 },
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![t_ref_vec_str],
                    result: t_string,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let p_vec = b.param(t_ref_vec_str, OriginId(0));
            let e = FuncBuilder::ENTRY;
            let bb1 = b.block();
            let sep_lit = b.op(
                e,
                OpKind::Const(ConstTree::Str(sym_space)),
                t_ref_str,
                OriginId(0),
            );
            let sep_bytes = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: sep_lit,
                    from: t_ref_str,
                    to: t_ref_u8,
                },
                t_ref_u8,
                OriginId(0),
            );
            // Benign staging ops between sep_bytes and join_generic_copy.
            let slice_v = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 30,
                            },
                            instantiation: 0,
                        },
                        link_name: sym_vec_as_slice,
                    },
                    args: vec![p_vec],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
                },
                t_ref_slice_str,
                OriginId(0),
            );
            let wrap = b.op(
                e,
                OpKind::Aggregate {
                    ty: t_wrap,
                    variant: 0,
                    active_field: None,
                    fields: vec![slice_v],
                },
                t_wrap,
                OriginId(0),
            );
            let slice_f = b.op(
                e,
                OpKind::Field {
                    base: wrap,
                    variant: None,
                    field: 0,
                },
                t_ref_slice_str,
                OriginId(0),
            );
            let join_vec = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 31,
                            },
                            instantiation: 0,
                        },
                        link_name: sym_join,
                    },
                    args: vec![slice_f, sep_bytes],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_vec_u8,
                OriginId(0),
            );
            b.terminate(e, RTerm::Goto(BlockTarget::bare(bb1)));
            if with_user_call {
                b.effect(
                    bb1,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 3,
                                    local_hash: 32,
                                },
                                instantiation: 0,
                            },
                            link_name: sym_user,
                        },
                        args: Vec::new(),
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    OriginId(0),
                );
            }
            let out = b.op(
                bb1,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 33,
                            },
                            instantiation: 0,
                        },
                        link_name: sym_from_vec,
                    },
                    args: vec![join_vec],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeStrFromVec),
                },
                t_string,
                OriginId(0),
            );
            b.terminate(bb1, RTerm::Return(Some(out)));
            b.finish()
        };

        let f_ok = build(false);
        let plan_ok = find_fused_str_joins(&f_ok, &interns);
        assert_eq!(plan_ok.join_calls.len(), 1);
        assert_eq!(plan_ok.elided_sep_casts.len(), 1);

        let f_bad = build(true);
        let plan_bad = find_fused_str_joins(&f_bad, &interns);
        assert!(
            plan_bad.join_calls.is_empty(),
            "ordinary call between join_generic_copy and NativeStrFromVec MUST fail closed"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "constructs 3-function cold error helper + hot export SSA fixtures verifying Pass 3a cold-only bridging and hot-loop fail-closed behavior"
    )]
    fn cold_error_loop_h2b_keeps_hot_caller_in_host_utf16_and_fails_closed_on_hot_loop() {
        use std::num::NonZeroU64;

        use mires_object::jir::types::{
            AdtKind, FieldDescriptor, FieldKey, NominalAbi, PinnedBoundary, PointerForm,
            StructCandidate, StructMeta,
        };

        let mut interns = Interns::default();
        let sized = |s: u64, a: u64| LayoutFacts::sized(s, std::num::NonZeroU64::new(a).unwrap());
        let t_bool = TypeId(1);
        let t_u8 = TypeId(2);
        let t_str = TypeId(3);
        let t_ref_str = TypeId(4);
        let t_slice_u8 = TypeId(5);
        let t_ref_u8 = TypeId(6);
        let t_string = TypeId(7);
        let t_err = TypeId(8);
        let t_mut_err = TypeId(9);

        let s_str_ty = interns.intern_str("String");
        let s_err = interns.intern_str("IssueBuf");
        let s_f0 = interns.intern_str("msg");
        let sym_cold = interns.intern_str("finalize_err");
        let sym_bytes = interns.intern_str("format_bytes_msg");

        interns.types.insert(TypeDescriptor {
            id: t_bool,
            name: None,
            kind: TypeKind::Bool,
            layout: sized(1, 1),
            js: JsFacts::plain(t_bool),
        });
        interns.types.insert(TypeDescriptor {
            id: t_u8,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: sized(1, 1),
            js: JsFacts::plain(t_u8),
        });
        interns.types.insert(TypeDescriptor {
            id: t_str,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(t_str),
        });
        interns.types.insert(TypeDescriptor {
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
        interns.types.insert(TypeDescriptor {
            id: t_slice_u8,
            name: None,
            kind: TypeKind::Slice(t_u8),
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(t_slice_u8),
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_u8,
            name: None,
            kind: TypeKind::Reference {
                mutable: false,
                pointee: t_slice_u8,
            },
            layout: sized(8, 4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::FatSlice),
                ..JsFacts::plain(t_ref_u8)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_string,
            name: Some(s_str_ty),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 20,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_str_ty,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::String,
                        ..StructMeta::default()
                    },
                },
            },
            layout: sized(12, 4),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_string)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_err,
            name: Some(s_err),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 21,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_err,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: t_string,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(12, 4),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_err)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_mut_err,
            name: None,
            kind: TypeKind::Reference {
                mutable: true,
                pointee: t_err,
            },
            layout: sized(4, 4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(t_mut_err)
            },
        });

        let id_parse = ItemId {
            definition: DefinitionId {
                crate_id: 3,
                local_hash: 1,
            },
            instantiation: 0,
        };
        let id_cold = ItemId {
            definition: DefinitionId {
                crate_id: 3,
                local_hash: 2,
            },
            instantiation: 0,
        };
        let id_bytes = ItemId {
            definition: DefinitionId {
                crate_id: 3,
                local_hash: 3,
            },
            instantiation: 0,
        };

        // `format_bytes_msg(&str) -> String`: forces `Bytes` via `&str -> &[u8]` transmute.
        let f_bytes = {
            let mut b = FuncBuilder::new(
                id_bytes,
                Signature {
                    arguments: vec![t_ref_str],
                    result: t_string,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let s = b.param(t_ref_str, OriginId(0));
            let _raw = b.op(
                FuncBuilder::ENTRY,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: s,
                    from: t_ref_str,
                    to: t_ref_u8,
                },
                t_ref_u8,
                OriginId(0),
            );
            let out = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 90,
                            },
                            instantiation: 0,
                        },
                        link_name: interns.intern_str("mires_str_from_str"),
                    },
                    args: vec![s],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeStrFromStr),
                },
                t_string,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
            b.finish()
        };

        // `finalize_err(&mut IssueBuf, &str, bool) -> String`: non-bridgeable (`&mut IssueBuf`)
        // cold error helper that loops calling `format_bytes_msg`.
        let f_cold = {
            let mut b = FuncBuilder::new(
                id_cold,
                Signature {
                    arguments: vec![t_mut_err, t_ref_str, t_bool],
                    result: t_string,
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                },
            );
            let _err = b.param(t_mut_err, OriginId(0));
            let s = b.param(t_ref_str, OriginId(0));
            let cond = b.param(t_bool, OriginId(0));
            let e = FuncBuilder::ENTRY;
            let lp = b.block();
            let exit = b.block();
            b.terminate(e, RTerm::Goto(BlockTarget::bare(lp)));
            let res = b.op(
                lp,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: id_bytes,
                        link_name: sym_bytes,
                    },
                    args: vec![s],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_string,
                OriginId(0),
            );
            b.terminate(
                lp,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: t_bool,
                    cases: vec![SwitchCase::bare(1, lp)],
                    default: BlockTarget::bare(exit),
                },
            );
            b.terminate(exit, RTerm::Return(Some(res)));
            b.finish()
        };

        // `parse_obj(&mut IssueBuf, &str, bool) -> String` (exported JsExport): hot path returns
        // host string; cold error branch calls `finalize_err`.
        let f_parse = {
            let mut b = FuncBuilder::new(
                id_parse,
                Signature {
                    arguments: vec![t_mut_err, t_ref_str, t_bool],
                    result: t_string,
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                },
            );
            let err = b.param(t_mut_err, OriginId(0));
            let s = b.param(t_ref_str, OriginId(0));
            let is_err = b.param(t_bool, OriginId(0));
            let e = FuncBuilder::ENTRY;
            let bb_ok = b.block();
            let bb_err = b.block();
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: is_err,
                    scrut_ty: t_bool,
                    cases: vec![SwitchCase::bare(1, bb_err)],
                    default: BlockTarget::bare(bb_ok),
                },
            );
            let ok_s = b.op(
                bb_ok,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 91,
                            },
                            instantiation: 0,
                        },
                        link_name: interns.intern_str("mires_str_from_str"),
                    },
                    args: vec![s],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeStrFromStr),
                },
                t_string,
                OriginId(0),
            );
            b.terminate(bb_ok, RTerm::Return(Some(ok_s)));
            let err_s = b.op(
                bb_err,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: id_cold,
                        link_name: sym_cold,
                    },
                    args: vec![err, s, is_err],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_string,
                OriginId(0),
            );
            b.terminate(bb_err, RTerm::Return(Some(err_s)));
            b.finish()
        };

        let shared = Arc::new(interns);
        let n_parse = JsName::new("parse_obj".to_owned());
        let n_cold = JsName::new("finalize_err".to_owned());
        let n_bytes = JsName::new("format_bytes_msg".to_owned());
        let table = BTreeMap::from([
            (
                n_parse.clone(),
                mk_test_str_link_item("parse_obj", id_parse, f_parse.sig.clone(), &shared, true),
            ),
            (
                n_cold.clone(),
                mk_test_str_link_item("finalize_err", id_cold, f_cold.sig.clone(), &shared, false),
            ),
            (
                n_bytes.clone(),
                mk_test_str_link_item(
                    "format_bytes_msg",
                    id_bytes,
                    f_bytes.sig.clone(),
                    &shared,
                    false,
                ),
            ),
        ]);
        let funcs = BTreeMap::from([
            (n_parse.clone(), Ok(&f_parse)),
            (n_cold.clone(), Ok(&f_cold)),
            (n_bytes.clone(), Ok(&f_bytes)),
        ]);
        let region = compute_host_str_region(HostStrRegionInput {
            table: &table,
            funcs: &funcs,
            repr_bodies: &BTreeMap::new(),
            item_index: &ItemIndex::new(),
            drop_glue: &DropGlueIndex::new(),
            native_string_enabled: true,
            native_vec_enabled: true,
            string_capacity_observed: false,
        });
        assert!(
            matches!(&region, HostStrRegion::Partitioned(a)
                if a.host_items.contains(&n_parse)
                    && a.host_items.contains(&n_cold)
                    && !a.host_items.contains(&n_bytes)),
            "cold-only error helper looping over bridgeable Bytes callee must bridge at cold site and keep parse_obj in HostUtf16, got {region:?}"
        );

        // Negative: when `finalize_err` itself is exported (not cold-only), unconditional in-loop
        // `format_bytes_msg` call MUST NOT be bridged (taints `finalize_err` to `Bytes` / `Disabled`).
        let hot_table = BTreeMap::from([
            (
                n_cold.clone(),
                mk_test_str_link_item("finalize_err", id_cold, f_cold.sig.clone(), &shared, true),
            ),
            (
                n_bytes.clone(),
                mk_test_str_link_item(
                    "format_bytes_msg",
                    id_bytes,
                    f_bytes.sig.clone(),
                    &shared,
                    false,
                ),
            ),
        ]);
        let hot_funcs = BTreeMap::from([(n_cold, Ok(&f_cold)), (n_bytes, Ok(&f_bytes))]);
        let hot_region = compute_host_str_region(HostStrRegionInput {
            table: &hot_table,
            funcs: &hot_funcs,
            repr_bodies: &BTreeMap::new(),
            item_index: &ItemIndex::new(),
            drop_glue: &DropGlueIndex::new(),
            native_string_enabled: true,
            native_vec_enabled: true,
            string_capacity_observed: false,
        });
        assert!(
            matches!(hot_region, HostStrRegion::Disabled),
            "exported hot loop calling Bytes callee unconditionally MUST fail closed to Disabled, got {hot_region:?}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "builds synthetic str::is_empty and Chars SSA fixtures testing positive HostUtf16 unlocking and fail-closed negatives"
    )]
    fn host_utf16_unlocks_str_is_empty_cast_and_safe_chars_borrow_and_fails_closed() {
        use std::num::NonZeroU64;

        use mires_jir_ssa::repr::FuncBuilder;
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::semantic::{AbiSignature, BinaryOp, ConstTree, Signature, UnaryOp};
        use mires_object::jir::types::{
            AdtKind, FieldDescriptor, FieldKey, IntWidth, NominalAbi, PinnedBoundary, PointerForm,
            StructMeta,
        };

        let mut interns = Interns::default();
        let sized = |s: u64, a: u64| LayoutFacts::sized(s, std::num::NonZeroU64::new(a).unwrap());
        let t_u8 = TypeId(1);
        let t_u32 = TypeId(2);
        let t_bool = TypeId(3);
        let t_str = TypeId(4);
        let t_ref_str = TypeId(5);
        let t_slice_u8 = TypeId(6);
        let t_ref_u8 = TypeId(7);
        let t_chars = TypeId(8);
        let t_mut_chars = TypeId(9);
        let t_opt_char = TypeId(10);
        let t_char = TypeId(11);
        let t_wrapper = TypeId(12);
        let t_chars_direct = TypeId(13);
        let t_mut_chars_direct = TypeId(14);

        let sym_chars = interns.intern_str("Chars");
        let sym_s = interns.intern_str("s");
        let sym_start = interns.intern_str("start");
        let sym_end = interns.intern_str("end");
        let sym_wrapper = interns.intern_str("CharIndices");
        let sym_iter = interns.intern_str("iter");
        let sym_str_chars = interns.intern_str("core$str$chars");
        let sym_chars_next = interns.intern_str("core$str$iter$Chars$next");
        let sym_chars_as_str = interns.intern_str("core$str$iter$Chars$as_str");
        let sym_unknown_fn = interns.intern_str("unknown$consume_chars");

        interns.types.insert(TypeDescriptor {
            id: t_u8,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: sized(1, 1),
            js: JsFacts {
                byte_element: true,
                ..JsFacts::plain(t_u8)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: sized(4, 4),
            js: JsFacts::plain(t_u32),
        });
        interns.types.insert(TypeDescriptor {
            id: t_bool,
            name: None,
            kind: TypeKind::Bool,
            layout: sized(1, 1),
            js: JsFacts::plain(t_bool),
        });
        interns.types.insert(TypeDescriptor {
            id: t_char,
            name: None,
            kind: TypeKind::Char,
            layout: sized(4, 4),
            js: JsFacts::plain(t_char),
        });
        interns.types.insert(TypeDescriptor {
            id: t_str,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(t_str),
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_str,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_str,
                mutable: false,
            },
            layout: sized(8, 4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Str),
                ..JsFacts::plain(t_ref_str)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_slice_u8,
            name: None,
            kind: TypeKind::Slice(t_u8),
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(t_slice_u8),
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_u8,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_slice_u8,
                mutable: false,
            },
            layout: sized(8, 4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::FatSlice),
                ..JsFacts::plain(t_ref_u8)
            },
        });
        let chars_fields = || {
            IndexVec::from(vec![
                FieldDescriptor {
                    key: FieldKey::Name(sym_s),
                    ty: t_ref_str,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Name(sym_start),
                    ty: t_u32,
                    offset: 8,
                },
                FieldDescriptor {
                    key: FieldKey::Name(sym_end),
                    ty: t_u32,
                    offset: 12,
                },
            ])
        };
        interns.types.insert(TypeDescriptor {
            id: t_chars,
            name: Some(sym_chars),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 0x201,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sym_chars,
                    fields: chars_fields(),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(16, 4),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_chars)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_mut_chars,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_chars,
                mutable: true,
            },
            layout: sized(4, 4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(t_mut_chars)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_chars_direct,
            name: Some(sym_chars),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 0x202,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sym_chars,
                    fields: chars_fields(),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(16, 4),
            js: JsFacts {
                is_indirect: false,
                ..JsFacts::plain(t_chars_direct)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_mut_chars_direct,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_chars_direct,
                mutable: true,
            },
            layout: sized(4, 4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(t_mut_chars_direct)
            },
        });
        let s_opt_char = interns.intern_str("OptChar");
        interns.types.insert(TypeDescriptor {
            id: t_opt_char,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 0x203,
                },
                args: vec![t_char],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_opt_char,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: t_char,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(4, 4),
            js: JsFacts::plain(t_opt_char),
        });
        interns.types.insert(TypeDescriptor {
            id: t_wrapper,
            name: Some(sym_wrapper),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 0x204,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sym_wrapper,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(sym_iter),
                        ty: t_chars,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(16, 4),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_wrapper)
            },
        });
        let shared = Arc::new(interns);
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 1,
            },
            instantiation: 0,
        };
        let run_single = |name: &str, func: &Func| -> HostStrRegion {
            let jn = JsName::new(name.to_owned());
            let table = BTreeMap::from([(
                jn.clone(),
                mk_test_str_link_item(name, item_id, func.sig.clone(), &shared, true),
            )]);
            let funcs = BTreeMap::from([(jn, Ok(func))]);
            compute_host_str_region(HostStrRegionInput {
                table: &table,
                funcs: &funcs,
                repr_bodies: &BTreeMap::new(),
                item_index: &ItemIndex::new(),
                drop_glue: &DropGlueIndex::new(),
                native_string_enabled: true,
                native_vec_enabled: true,
                string_capacity_observed: false,
            })
        };

        // 1a Positive: `Cast(Transmute, &str -> &[u8]) -> PtrMetadata -> Eq(_, 0)` (`str::is_empty`).
        let mk_is_empty = |rhs_bits: u128, bin_op: BinaryOp| -> Func {
            let sig = Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![t_ref_str],
                result: t_bool,
            };
            let mut b = FuncBuilder::new(item_id, sig);
            let e = FuncBuilder::ENTRY;
            let s = b.param(t_ref_str, OriginId(0));
            let bytes = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: s,
                    from: t_ref_str,
                    to: t_ref_u8,
                },
                t_ref_u8,
                OriginId(0),
            );
            let len = b.op(
                e,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: bytes,
                    ty: t_ref_u8,
                },
                t_u32,
                OriginId(0),
            );
            let rhs = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: rhs_bits,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let cmp = b.op(
                e,
                OpKind::Binary {
                    op: bin_op,
                    l: len,
                    r: rhs,
                    ty: t_u32,
                },
                t_bool,
                OriginId(0),
            );
            b.terminate(e, RTerm::Return(Some(cmp)));
            b.finish()
        };
        let is_in_host = |name: &str, region: HostStrRegion| -> bool {
            match region {
                HostStrRegion::WholeProgram => true,
                HostStrRegion::Partitioned(a) => a.host_items.contains(name),
                HostStrRegion::Disabled => false,
            }
        };
        let f_empty_eq = mk_is_empty(0, BinaryOp::Eq);
        assert!(
            !func_locally_requires_bytes(&f_empty_eq, &shared),
            "str::is_empty (Eq 0) must not locally require Bytes"
        );
        assert!(
            is_in_host("is_empty_eq", run_single("is_empty_eq", &f_empty_eq)),
            "str::is_empty (Eq 0) must stay in HostUtf16"
        );
        let f_empty_gt = mk_is_empty(0, BinaryOp::Gt);
        assert!(
            is_in_host("is_empty_gt", run_single("is_empty_gt", &f_empty_gt)),
            "str::len() > 0 via &str->&[u8] PtrMetadata must stay in HostUtf16"
        );

        // 1a Negative (fail closed): non-zero comparison `len == 5` MUST stay in Bytes.
        let f_len_5 = mk_is_empty(5, BinaryOp::Eq);
        assert!(
            func_locally_requires_bytes(&f_len_5, &shared),
            "len == 5 via &str->&[u8] must fail closed in func_locally_requires_bytes"
        );
        assert!(
            matches!(run_single("len_eq_5", &f_len_5), HostStrRegion::Disabled),
            "len == 5 via &str->&[u8] must fail closed to Bytes"
        );

        // 1c Positive: local `s.chars()` -> Cell -> `BorrowView(&mut Chars)` -> `CharsNext` + `CharsAsStr`.
        let mk_chars_fn = |chars_ty: TypeId, mut_chars_ty: TypeId, bad_op: Option<&str>| -> Func {
            let sig = Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![t_ref_str],
                result: t_ref_str,
            };
            let mut b = FuncBuilder::new(item_id, sig);
            let e = FuncBuilder::ENTRY;
            let s = b.param(t_ref_str, OriginId(0));
            let ch = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 1,
                            },
                            instantiation: 0,
                        },
                        link_name: sym_str_chars,
                    },
                    args: vec![s],
                    semantic: CallSemantic::Standard(StandardOperation::StrChars),
                    track_caller: CallerLocation::None,
                },
                chars_ty,
                OriginId(0),
            );
            let cell = b.cell(chars_ty, false, OriginId(0));
            b.effect(e, OpKind::CellAlloc(cell), OriginId(0));
            b.effect(e, OpKind::CellStore { cell, v: ch }, OriginId(0));
            let mref = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: true,
                },
                mut_chars_ty,
                OriginId(0),
            );
            let _ = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 2,
                            },
                            instantiation: 0,
                        },
                        link_name: sym_chars_next,
                    },
                    args: vec![mref],
                    semantic: CallSemantic::Standard(StandardOperation::CharsNext),
                    track_caller: CallerLocation::None,
                },
                t_opt_char,
                OriginId(0),
            );
            match bad_op {
                Some("store_through") => {
                    b.effect(e, OpKind::StoreThrough { ptr: mref, v: ch }, OriginId(0));
                }
                Some("field") => {
                    let loaded = b.op(e, OpKind::CellLoad(cell), chars_ty, OriginId(0));
                    let _ = b.op(
                        e,
                        OpKind::Field {
                            base: loaded,
                            variant: None,
                            field: 1,
                        },
                        t_u32,
                        OriginId(0),
                    );
                }
                Some("unknown_call") => {
                    let _ = b.op(
                        e,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: ItemId {
                                    definition: DefinitionId {
                                        crate_id: 2,
                                        local_hash: 99,
                                    },
                                    instantiation: 0,
                                },
                                link_name: sym_unknown_fn,
                            },
                            args: vec![mref],
                            semantic: CallSemantic::Ordinary,
                            track_caller: CallerLocation::None,
                        },
                        t_u32,
                        OriginId(0),
                    );
                }
                _ => {}
            }
            let tail = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 3,
                            },
                            instantiation: 0,
                        },
                        link_name: sym_chars_as_str,
                    },
                    args: vec![mref],
                    semantic: CallSemantic::Standard(StandardOperation::CharsAsStr),
                    track_caller: CallerLocation::None,
                },
                t_ref_str,
                OriginId(0),
            );
            b.terminate(e, RTerm::Return(Some(tail)));
            b.finish()
        };

        let f_chars_ok = mk_chars_fn(t_chars, t_mut_chars, None);
        assert!(
            !func_locally_requires_bytes(&f_chars_ok, &shared),
            "safe local s.chars() + CharsNext + CharsAsStr must not locally require Bytes"
        );
        assert!(
            is_in_host("chars_ok", run_single("chars_ok", &f_chars_ok)),
            "safe local s.chars() + CharsNext + CharsAsStr must stay in HostUtf16"
        );

        // 1c Negatives (fail closed): StoreThrough, Field (CharIndices), unknown call, direct (non-indirect) Chars, struct-containing-Chars in sig.
        assert!(matches!(
            run_single(
                "chars_store",
                &mk_chars_fn(t_chars, t_mut_chars, Some("store_through"))
            ),
            HostStrRegion::Disabled
        ));
        assert!(matches!(
            run_single(
                "chars_field",
                &mk_chars_fn(t_chars, t_mut_chars, Some("field"))
            ),
            HostStrRegion::Disabled
        ));
        assert!(matches!(
            run_single(
                "chars_call",
                &mk_chars_fn(t_chars, t_mut_chars, Some("unknown_call"))
            ),
            HostStrRegion::Disabled
        ));
        assert!(matches!(
            run_single(
                "chars_direct",
                &mk_chars_fn(t_chars_direct, t_mut_chars_direct, None)
            ),
            HostStrRegion::Disabled
        ));
        let mut b_wrap = FuncBuilder::new(
            item_id,
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![t_wrapper],
                result: t_u32,
            },
        );
        let _p_wrap = b_wrap.param(t_wrapper, OriginId(0));
        let z = b_wrap.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            t_u32,
            OriginId(0),
        );
        b_wrap.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(z)));
        let f_wrap = b_wrap.finish();
        assert!(
            func_locally_requires_bytes(&f_wrap, &shared),
            "signature containing Chars inside a wrapper struct must fail closed to Bytes"
        );
        assert!(matches!(
            run_single("chars_wrapper_sig", &f_wrap),
            HostStrRegion::Disabled
        ));
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests Wave 7A HostUtf16 unlock gates 1a (non-byte slice casts), 1b (sysroot panic/abort Runtime), 1c (StrByteAt/BstrFindChar/trim_matches), and fused join synergy"
    )]
    fn wave7a_slice_casts_sysroot_runtime_str_ops_and_trim_matches_host_utf16() {
        use std::num::NonZeroU64;

        use mires_object::jir::semantic::BinaryOp;
        use mires_object::jir::types::{
            AdtKind, FieldDescriptor, FieldIdx, FieldKey, HeapAllocator, NominalAbi,
            PinnedBoundary, PointerForm, SigAbi, SigDescriptor, StructCandidate, StructMeta,
            TransparentField,
        };

        let mut interns = Interns::default();
        let sized = |s: u64, a: u64| LayoutFacts::sized(s, std::num::NonZeroU64::new(a).unwrap());
        let unsized_l = |a: u64| LayoutFacts::unsized_layout(0, NonZeroU64::new(a).unwrap());

        let t_bool = TypeId(1);
        let t_u8 = TypeId(2);
        let t_u32 = TypeId(3);
        let t_char = TypeId(4);
        let t_str = TypeId(5);
        let t_ref_str = TypeId(6);
        let t_const_str = TypeId(7);
        let t_mut_str = TypeId(8);
        let t_string = TypeId(9);
        let t_slice_string = TypeId(10);
        let t_const_slice_string = TypeId(11);
        let t_nonnull_slice_string = TypeId(12);
        let t_ref_slice_string = TypeId(13);
        let t_slice_ref_str = TypeId(14);
        let t_mut_slice_ref_str = TypeId(15);
        let t_ref_slice_ref_str = TypeId(16);
        let t_slice_u8 = TypeId(17);
        let t_const_slice_u8 = TypeId(18);
        let t_nonnull_slice_u8 = TypeId(19);
        let t_ref_slice_u8 = TypeId(20);
        let t_slice_u32 = TypeId(21);
        let t_const_slice_u32 = TypeId(22);
        let t_union_wrap_slice_string = TypeId(23);
        let t_fndef_pred = TypeId(24);
        let t_clos_zst_pred = TypeId(25);
        let t_clos_cap_pred = TypeId(26);
        let t_fndef_missing = TypeId(27);
        let t_ref_mut_clos_zst = TypeId(28);
        let t_unit = TypeId(29);
        let t_vec_u8 = TypeId(30);

        let s_string = interns.intern_str("String");
        let s_nonnull = interns.intern_str("NonNull");
        let s_vec = interns.intern_str("Vec");
        let s_f0 = interns.intern_str("0");
        let s_js_abort = interns.intern_str("js_abort");
        let s_js_panic_error = interns.intern_str("js_panic_error");
        let s_js_eprint_str = interns.intern_str("js_eprint_str");
        let s_rt_unknown = interns.intern_str("custom_rt_str");
        let s_byte_at = interns.intern_str("core$str$bstr_byte_at");
        let s_find_char = interns.intern_str("core$str$bstr_find_char");
        let s_rfind_char = interns.intern_str("core$str$bstr_rfind_char");
        let s_trim_both = interns.intern_str("core$str$impl_0_trim_matches$h0123456789abcdef");
        let s_trim_start =
            interns.intern_str("core$str$impl_0_trim_start_matches$h0123456789abcdef");
        let s_trim_end = interns.intern_str("core$str$impl_0_trim_end_matches$h0123456789abcdef");
        let s_join_generic = interns.intern_str("alloc$str$join_generic_copy$h0123456789abcdef");
        let s_from_vec = interns.intern_str("alloc$string$from_utf8_unchecked");
        let s_str_len = interns.intern_str("core$str$len");

        interns.types.insert(TypeDescriptor {
            id: t_bool,
            name: None,
            kind: TypeKind::Bool,
            layout: sized(1, 1),
            js: JsFacts::plain(t_bool),
        });
        interns.types.insert(TypeDescriptor {
            id: t_u8,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: sized(1, 1),
            js: JsFacts {
                byte_element: true,
                ..JsFacts::plain(t_u8)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: sized(4, 4),
            js: JsFacts::plain(t_u32),
        });
        interns.types.insert(TypeDescriptor {
            id: t_char,
            name: None,
            kind: TypeKind::Char,
            layout: sized(4, 4),
            js: JsFacts::plain(t_char),
        });
        interns.types.insert(TypeDescriptor {
            id: t_unit,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: sized(0, 1),
            js: JsFacts::plain(t_unit),
        });
        interns.types.insert(TypeDescriptor {
            id: t_str,
            name: None,
            kind: TypeKind::Str,
            layout: unsized_l(1),
            js: JsFacts::plain(t_str),
        });
        interns.types.insert(TypeDescriptor {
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
        interns.types.insert(TypeDescriptor {
            id: t_const_str,
            name: None,
            kind: TypeKind::RawPointer {
                mutable: false,
                pointee: t_str,
            },
            layout: sized(8, 4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::FatSlice),
                ..JsFacts::plain(t_const_str)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_mut_str,
            name: None,
            kind: TypeKind::RawPointer {
                mutable: true,
                pointee: t_str,
            },
            layout: sized(8, 4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::FatSlice),
                ..JsFacts::plain(t_mut_str)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_string,
            name: Some(s_string),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 100,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_string,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::String,
                        ..StructMeta::default()
                    },
                },
            },
            layout: sized(12, 4),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_string)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_vec_u8,
            name: Some(s_vec),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 101,
                },
                args: vec![t_u8],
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
            layout: sized(12, 4),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_vec_u8)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_slice_string,
            name: None,
            kind: TypeKind::Slice(t_string),
            layout: unsized_l(4),
            js: JsFacts::plain(t_slice_string),
        });
        interns.types.insert(TypeDescriptor {
            id: t_const_slice_string,
            name: None,
            kind: TypeKind::RawPointer {
                mutable: false,
                pointee: t_slice_string,
            },
            layout: sized(8, 4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::FatSlice),
                ..JsFacts::plain(t_const_slice_string)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_nonnull_slice_string,
            name: Some(s_nonnull),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 102,
                },
                args: vec![t_slice_string],
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_nonnull,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: t_const_slice_string,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(8, 4),
            js: JsFacts {
                peeled: t_const_slice_string,
                transparent: Some(TransparentField {
                    field: FieldIdx(0),
                    ty: t_const_slice_string,
                }),
                shape: JsShape::Pointer(PointerForm::FatSlice),
                ..JsFacts::plain(t_nonnull_slice_string)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_slice_string,
            name: None,
            kind: TypeKind::Reference {
                mutable: false,
                pointee: t_slice_string,
            },
            layout: sized(8, 4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::FatSlice),
                ..JsFacts::plain(t_ref_slice_string)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_slice_ref_str,
            name: None,
            kind: TypeKind::Slice(t_ref_str),
            layout: unsized_l(4),
            js: JsFacts::plain(t_slice_ref_str),
        });
        interns.types.insert(TypeDescriptor {
            id: t_mut_slice_ref_str,
            name: None,
            kind: TypeKind::RawPointer {
                mutable: true,
                pointee: t_slice_ref_str,
            },
            layout: sized(8, 4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::FatSlice),
                ..JsFacts::plain(t_mut_slice_ref_str)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_slice_ref_str,
            name: None,
            kind: TypeKind::Reference {
                mutable: false,
                pointee: t_slice_ref_str,
            },
            layout: sized(8, 4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::FatSlice),
                ..JsFacts::plain(t_ref_slice_ref_str)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_slice_u8,
            name: None,
            kind: TypeKind::Slice(t_u8),
            layout: unsized_l(1),
            js: JsFacts::plain(t_slice_u8),
        });
        interns.types.insert(TypeDescriptor {
            id: t_const_slice_u8,
            name: None,
            kind: TypeKind::RawPointer {
                mutable: false,
                pointee: t_slice_u8,
            },
            layout: sized(8, 4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::FatSlice),
                ..JsFacts::plain(t_const_slice_u8)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_nonnull_slice_u8,
            name: Some(s_nonnull),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 103,
                },
                args: vec![t_slice_u8],
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_nonnull,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: t_const_slice_u8,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(8, 4),
            js: JsFacts {
                peeled: t_const_slice_u8,
                transparent: Some(TransparentField {
                    field: FieldIdx(0),
                    ty: t_const_slice_u8,
                }),
                shape: JsShape::Pointer(PointerForm::FatSlice),
                ..JsFacts::plain(t_nonnull_slice_u8)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_slice_u8,
            name: None,
            kind: TypeKind::Reference {
                mutable: false,
                pointee: t_slice_u8,
            },
            layout: sized(8, 4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::FatSlice),
                ..JsFacts::plain(t_ref_slice_u8)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_slice_u32,
            name: None,
            kind: TypeKind::Slice(t_u32),
            layout: unsized_l(4),
            js: JsFacts::plain(t_slice_u32),
        });
        interns.types.insert(TypeDescriptor {
            id: t_const_slice_u32,
            name: None,
            kind: TypeKind::RawPointer {
                mutable: false,
                pointee: t_slice_u32,
            },
            layout: sized(8, 4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::FatSlice),
                ..JsFacts::plain(t_const_slice_u32)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_union_wrap_slice_string,
            name: Some(s_nonnull),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 104,
                },
                args: vec![t_slice_string],
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_nonnull,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: t_const_slice_string,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(8, 4),
            js: JsFacts {
                peeled: t_const_slice_string,
                transparent: Some(TransparentField {
                    field: FieldIdx(0),
                    ty: t_const_slice_string,
                }),
                crosses_transparent_union: true,
                shape: JsShape::Pointer(PointerForm::FatSlice),
                ..JsFacts::plain(t_union_wrap_slice_string)
            },
        });

        let pred_fn_def = DefinitionId {
            crate_id: 2,
            local_hash: 301,
        };
        let pred_clos_def = DefinitionId {
            crate_id: 2,
            local_hash: 302,
        };
        let pred_cap_def = DefinitionId {
            crate_id: 2,
            local_hash: 303,
        };
        let pred_missing_def = DefinitionId {
            crate_id: 2,
            local_hash: 304,
        };
        let pred_sig = interns.intern_sig(SigDescriptor {
            inputs: vec![t_char],
            output: t_bool,
            abi: SigAbi::Rust,
            track_caller: false,
            unwind: false,
        });
        interns.types.insert(TypeDescriptor {
            id: t_fndef_pred,
            name: None,
            kind: TypeKind::FnDef {
                def: pred_fn_def,
                sig: pred_sig,
                instance: None,
            },
            layout: sized(0, 1),
            js: JsFacts::plain(t_fndef_pred),
        });
        interns.types.insert(TypeDescriptor {
            id: t_fndef_missing,
            name: None,
            kind: TypeKind::FnDef {
                def: pred_missing_def,
                sig: pred_sig,
                instance: None,
            },
            layout: sized(0, 1),
            js: JsFacts::plain(t_fndef_missing),
        });
        interns.types.insert(TypeDescriptor {
            id: t_clos_zst_pred,
            name: None,
            kind: TypeKind::Closure {
                def: pred_clos_def,
                upvars: Vec::new(),
                fn_pointer_shim: None,
            },
            layout: sized(0, 1),
            js: JsFacts::plain(t_clos_zst_pred),
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_mut_clos_zst,
            name: None,
            kind: TypeKind::Reference {
                mutable: true,
                pointee: t_clos_zst_pred,
            },
            layout: sized(4, 4),
            js: JsFacts::plain(t_ref_mut_clos_zst),
        });
        interns.types.insert(TypeDescriptor {
            id: t_clos_cap_pred,
            name: None,
            kind: TypeKind::Closure {
                def: pred_cap_def,
                upvars: vec![t_u32],
                fn_pointer_shim: None,
            },
            layout: sized(4, 4),
            js: JsFacts::plain(t_clos_cap_pred),
        });

        // === 1a: cast_requires_bytes on non-byte slice fat-pointer identity casts ===
        assert!(
            !cast_requires_bytes(
                &interns.types,
                CastKind::Transmute,
                t_const_slice_string,
                t_nonnull_slice_string,
            ),
            "1a: *const [String] -> NonNull<[String]> (core::slice::Iter) must stay HostUtf16"
        );
        assert!(
            !cast_requires_bytes(
                &interns.types,
                CastKind::Transmute,
                t_nonnull_slice_string,
                t_const_slice_string,
            ),
            "1a: NonNull<[String]> -> *const [String] must stay HostUtf16"
        );
        assert!(
            !cast_requires_bytes(
                &interns.types,
                CastKind::PtrToPtr,
                t_ref_slice_string,
                t_const_slice_string,
            ),
            "1a: &[String] -> *const [String] must stay HostUtf16"
        );
        assert!(
            !cast_requires_bytes(
                &interns.types,
                CastKind::Transmute,
                t_mut_slice_ref_str,
                t_ref_slice_ref_str,
            ),
            "1a: *mut [&str] -> &[&str] must stay HostUtf16"
        );
        // 1a Fail-closed negatives:
        assert!(
            cast_requires_bytes(
                &interns.types,
                CastKind::Transmute,
                t_ref_str,
                t_ref_slice_u8
            ),
            "1a neg: &str -> &[u8] MUST require Bytes"
        );
        assert!(
            cast_requires_bytes(
                &interns.types,
                CastKind::Transmute,
                t_const_slice_string,
                t_nonnull_slice_u8,
            ),
            "1a neg: *const [String] -> NonNull<[u8]> (byte slice reinterp) MUST require Bytes"
        );
        assert!(
            cast_requires_bytes(
                &interns.types,
                CastKind::PtrToPtr,
                t_const_slice_string,
                t_const_slice_u8,
            ),
            "1a neg: *const [String] -> *const [u8] MUST require Bytes"
        );
        assert!(
            cast_requires_bytes(&interns.types, CastKind::PtrToPtr, t_const_str, t_mut_str),
            "1a neg: *const str -> *mut str MUST require Bytes"
        );
        assert!(
            cast_requires_bytes(
                &interns.types,
                CastKind::Transmute,
                t_const_slice_string,
                t_const_slice_u32,
            ),
            "1a neg: cross-element slice cast *const [String] -> *const [u32] MUST require Bytes"
        );
        assert!(
            cast_requires_bytes(
                &interns.types,
                CastKind::Transmute,
                t_const_slice_string,
                t_union_wrap_slice_string,
            ),
            "1a neg: transparent union crossing MUST require Bytes"
        );

        let shared = Arc::new(interns);
        let core_trim_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 400,
            },
            instantiation: 0,
        };
        let spoof_trim_id = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 401,
            },
            instantiation: 0,
        };
        let mut item_index = ItemIndex::new();
        item_index.insert(
            core_trim_id,
            crate::lower::js::host::ItemEntry {
                name: "core$str$impl_0_trim_matches$h0123456789abcdef".to_owned(),
                params: Some(2),
                result: Some(t_ref_str),
                arguments: vec![t_ref_str, t_char],
                caller_location: false,
                caller_location_def: None,
                is_core: true,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
        item_index.insert(
            spoof_trim_id,
            crate::lower::js::host::ItemEntry {
                name: "core$str$impl_0_trim_matches$h0123456789abcdef".to_owned(),
                params: Some(2),
                result: Some(t_ref_str),
                arguments: vec![t_ref_str, t_char],
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
        item_index.insert(
            ItemId {
                definition: pred_fn_def,
                instantiation: t_fndef_pred.0,
            },
            crate::lower::js::host::ItemEntry {
                name: "user$is_space_fn".to_owned(),
                params: Some(1),
                result: Some(t_bool),
                arguments: vec![t_char],
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
        item_index.insert(
            ItemId {
                definition: pred_clos_def,
                instantiation: t_clos_zst_pred.0,
            },
            crate::lower::js::host::ItemEntry {
                name: "user$is_space_clos".to_owned(),
                params: Some(2),
                result: Some(t_bool),
                arguments: vec![t_ref_mut_clos_zst, t_char],
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: true,
                standard: None,
            },
        );

        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 500,
            },
            instantiation: 0,
        };
        let run_export = |name: &str, f: &Func| -> HostStrRegion {
            let mut table = BTreeMap::new();
            let mut funcs = BTreeMap::new();
            let jn = JsName::from(name);
            let item = mk_test_str_link_item(name, item_id, f.sig.clone(), &shared, true);
            table.insert(jn.clone(), item);
            funcs.insert(jn, Ok(f));
            compute_host_str_region(HostStrRegionInput {
                table: &table,
                funcs: &funcs,
                repr_bodies: &BTreeMap::new(),
                item_index: &item_index,
                drop_glue: &DropGlueIndex::new(),
                native_string_enabled: true,
                native_vec_enabled: true,
                string_capacity_observed: false,
            })
        };
        let is_in_host = |name: &str, region: HostStrRegion| -> bool {
            match region {
                HostStrRegion::WholeProgram => true,
                HostStrRegion::Partitioned(a) => a.host_items.contains(name),
                HostStrRegion::Disabled => false,
            }
        };

        // === 1b: RCallee::Runtime sysroot panic/abort/eprint exemption & fail-closed negatives ===
        let mk_rt_fn = |member: mires_object::jir::interns::StrId,
                        sysroot: bool,
                        arg_ty: TypeId,
                        ret_ty: TypeId| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![arg_ty],
                    result: ret_ty,
                },
            );
            let e = FuncBuilder::ENTRY;
            let p = b.param(arg_ty, OriginId(0));
            let res = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Runtime { member, sysroot },
                    args: vec![p],
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::None,
                },
                ret_ty,
                OriginId(0),
            );
            b.terminate(e, RTerm::Return(Some(res)));
            b.finish()
        };
        for (label, sym) in [
            ("rt_abort", s_js_abort),
            ("rt_panic", s_js_panic_error),
            ("rt_eprint", s_js_eprint_str),
        ] {
            let f = mk_rt_fn(sym, true, t_ref_str, t_unit);
            assert!(
                is_in_host(label, run_export(label, &f)),
                "1b: sysroot {label}(&str) must stay HostUtf16"
            );
        }
        assert!(
            matches!(
                run_export(
                    "rt_non_sysroot",
                    &mk_rt_fn(s_js_abort, false, t_ref_str, t_unit)
                ),
                HostStrRegion::Disabled
            ),
            "1b neg: sysroot:false js_abort MUST fail closed to Bytes"
        );
        assert!(
            matches!(
                run_export(
                    "rt_unknown",
                    &mk_rt_fn(s_rt_unknown, true, t_ref_str, t_unit)
                ),
                HostStrRegion::Disabled
            ),
            "1b neg: unknown sysroot runtime helper MUST fail closed to Bytes"
        );
        assert!(
            matches!(
                run_export(
                    "rt_owned_string",
                    &mk_rt_fn(s_js_abort, true, t_string, t_unit)
                ),
                HostStrRegion::Disabled
            ),
            "1b neg: owned String arg to js_abort MUST fail closed to Bytes"
        );
        assert!(
            matches!(
                run_export(
                    "rt_str_ret",
                    &mk_rt_fn(s_js_abort, true, t_ref_str, t_ref_str)
                ),
                HostStrRegion::Disabled
            ),
            "1b neg: string-returning runtime helper MUST fail closed to Bytes"
        );

        // === 1c: StrByteAt (ConstAscii / FirstByte / LastByte vs arbitrary runtime index) ===
        {
            // FirstByte: StrByteAt(s, 0)
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_ref_str],
                    result: t_u8,
                },
            );
            let e = FuncBuilder::ENTRY;
            let s = b.param(t_ref_str, OriginId(0));
            let c0 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let byte = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id,
                        link_name: s_byte_at,
                    },
                    args: vec![s, c0],
                    semantic: CallSemantic::Standard(StandardOperation::StrByteAt),
                    track_caller: CallerLocation::None,
                },
                t_u8,
                OriginId(0),
            );
            b.terminate(e, RTerm::Return(Some(byte)));
            let f_first = b.finish();
            assert!(!func_locally_requires_bytes(&f_first, &shared));
            assert!(is_in_host(
                "byte_at_first",
                run_export("byte_at_first", &f_first)
            ));

            // LastByte: StrByteAt(s, StrLen(s) - 1)
            let mut b2 = FuncBuilder::new(
                item_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_ref_str],
                    result: t_u8,
                },
            );
            let e2 = FuncBuilder::ENTRY;
            let s2 = b2.param(t_ref_str, OriginId(0));
            let slen = b2.op(
                e2,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id,
                        link_name: s_str_len,
                    },
                    args: vec![s2],
                    semantic: CallSemantic::Standard(StandardOperation::StrLen),
                    track_caller: CallerLocation::None,
                },
                t_u32,
                OriginId(0),
            );
            let one = b2.op(
                e2,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let last_idx = b2.op(
                e2,
                OpKind::Binary {
                    op: BinaryOp::Sub,
                    l: slen,
                    r: one,
                    ty: t_u32,
                },
                t_u32,
                OriginId(0),
            );
            let last_b = b2.op(
                e2,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id,
                        link_name: s_byte_at,
                    },
                    args: vec![s2, last_idx],
                    semantic: CallSemantic::Standard(StandardOperation::StrByteAt),
                    track_caller: CallerLocation::None,
                },
                t_u8,
                OriginId(0),
            );
            b2.terminate(e2, RTerm::Return(Some(last_b)));
            let f_last = b2.finish();
            assert!(!func_locally_requires_bytes(&f_last, &shared));
            assert!(is_in_host(
                "byte_at_last",
                run_export("byte_at_last", &f_last)
            ));

            // Fail-closed negative: StrByteAt(s, runtime_idx)
            let mut b3 = FuncBuilder::new(
                item_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_ref_str, t_u32],
                    result: t_u8,
                },
            );
            let e3 = FuncBuilder::ENTRY;
            let s3 = b3.param(t_ref_str, OriginId(0));
            let i3 = b3.param(t_u32, OriginId(0));
            let dyn_b = b3.op(
                e3,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id,
                        link_name: s_byte_at,
                    },
                    args: vec![s3, i3],
                    semantic: CallSemantic::Standard(StandardOperation::StrByteAt),
                    track_caller: CallerLocation::None,
                },
                t_u8,
                OriginId(0),
            );
            b3.terminate(e3, RTerm::Return(Some(dyn_b)));
            let f_dyn = b3.finish();
            assert!(func_locally_requires_bytes(&f_dyn, &shared));
            assert!(matches!(
                run_export("byte_at_dyn", &f_dyn),
                HostStrRegion::Disabled
            ));
        }

        // === 1c: BstrFindChar / BstrRfindChar (ConstAsciiHaystack & FullRangeExistsOnly vs offset) ===
        {
            let ascii_sym = shared.str(s_f0).map(|_| s_f0).unwrap();
            let _ = ascii_sym;
            let mut b_const = FuncBuilder::new(
                item_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_char],
                    result: t_u32,
                },
            );
            let ec = FuncBuilder::ENTRY;
            let ch = b_const.param(t_char, OriginId(0));
            let hay = b_const.op(
                ec,
                OpKind::Const(ConstTree::Str(s_f0)),
                t_ref_str,
                OriginId(0),
            );
            let c0 = b_const.op(
                ec,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let c1 = b_const.op(
                ec,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let pos = b_const.op(
                ec,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id,
                        link_name: s_find_char,
                    },
                    args: vec![hay, c0, c1, ch],
                    semantic: CallSemantic::Standard(StandardOperation::BstrFindChar),
                    track_caller: CallerLocation::None,
                },
                t_u32,
                OriginId(0),
            );
            b_const.terminate(ec, RTerm::Return(Some(pos)));
            let f_const_hay = b_const.finish();
            assert!(!func_locally_requires_bytes(&f_const_hay, &shared));

            // FullRangeExistsOnly: BstrRfindChar(s, 0, StrLen(s), ch) != u32::MAX
            let mut b_ex = FuncBuilder::new(
                item_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_ref_str, t_char],
                    result: t_bool,
                },
            );
            let ee = FuncBuilder::ENTRY;
            let s = b_ex.param(t_ref_str, OriginId(0));
            let c = b_ex.param(t_char, OriginId(0));
            let z = b_ex.op(
                ee,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let len = b_ex.op(
                ee,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id,
                        link_name: s_str_len,
                    },
                    args: vec![s],
                    semantic: CallSemantic::Standard(StandardOperation::StrLen),
                    track_caller: CallerLocation::None,
                },
                t_u32,
                OriginId(0),
            );
            let found = b_ex.op(
                ee,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id,
                        link_name: s_rfind_char,
                    },
                    args: vec![s, z, len, c],
                    semantic: CallSemantic::Standard(StandardOperation::BstrRfindChar),
                    track_caller: CallerLocation::None,
                },
                t_u32,
                OriginId(0),
            );
            let sent = b_ex.op(
                ee,
                OpKind::Const(ConstTree::Scalar {
                    bits: u128::from(u32::MAX),
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let ok = b_ex.op(
                ee,
                OpKind::Binary {
                    op: BinaryOp::Ne,
                    l: found,
                    r: sent,
                    ty: t_u32,
                },
                t_bool,
                OriginId(0),
            );
            b_ex.terminate(ee, RTerm::Return(Some(ok)));
            let f_exists = b_ex.finish();
            assert!(!func_locally_requires_bytes(&f_exists, &shared));
            assert!(is_in_host(
                "rfind_exists",
                run_export("rfind_exists", &f_exists)
            ));

            // Fail-closed negative: returning raw byte offset of BstrFindChar on non-ASCII param.
            let mut b_off = FuncBuilder::new(
                item_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_ref_str, t_char],
                    result: t_u32,
                },
            );
            let eo = FuncBuilder::ENTRY;
            let s = b_off.param(t_ref_str, OriginId(0));
            let c = b_off.param(t_char, OriginId(0));
            let z = b_off.op(
                eo,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let len = b_off.op(
                eo,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id,
                        link_name: s_str_len,
                    },
                    args: vec![s],
                    semantic: CallSemantic::Standard(StandardOperation::StrLen),
                    track_caller: CallerLocation::None,
                },
                t_u32,
                OriginId(0),
            );
            let raw_pos = b_off.op(
                eo,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id,
                        link_name: s_find_char,
                    },
                    args: vec![s, z, len, c],
                    semantic: CallSemantic::Standard(StandardOperation::BstrFindChar),
                    track_caller: CallerLocation::None,
                },
                t_u32,
                OriginId(0),
            );
            b_off.terminate(eo, RTerm::Return(Some(raw_pos)));
            let f_off = b_off.finish();
            assert!(func_locally_requires_bytes(&f_off, &shared));
            assert!(matches!(
                run_export("find_offset", &f_off),
                HostStrRegion::Disabled
            ));
        }

        // === 1c: core::str::trim{,_start,_end}_matches positive & fail-closed negative ===
        let mk_trim_fn =
            |callee_id: ItemId, sym: mires_object::jir::interns::StrId, pred_ty: TypeId| {
                let mut b = FuncBuilder::new(
                    item_id,
                    Signature {
                        abi: AbiSignature {
                            parameters: 2,
                            ..AbiSignature::default()
                        },
                        arguments: vec![t_ref_str, pred_ty],
                        result: t_ref_str,
                    },
                );
                let e = FuncBuilder::ENTRY;
                let s = b.param(t_ref_str, OriginId(0));
                let p = b.param(pred_ty, OriginId(0));
                let res = b.op(
                    e,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: callee_id,
                            link_name: sym,
                        },
                        args: vec![s, p],
                        semantic: CallSemantic::Ordinary,
                        track_caller: CallerLocation::None,
                    },
                    t_ref_str,
                    OriginId(0),
                );
                b.terminate(e, RTerm::Return(Some(res)));
                b.finish()
            };
        for (label, sym, pred_ty) in [
            ("trim_char", s_trim_both, t_char),
            ("trim_start_fndef", s_trim_start, t_fndef_pred),
            ("trim_end_zst_clos", s_trim_end, t_clos_zst_pred),
        ] {
            let f = mk_trim_fn(core_trim_id, sym, pred_ty);
            let mut table = BTreeMap::new();
            let mut funcs = BTreeMap::new();
            let jn = JsName::from(label);
            let item = mk_test_str_link_item(label, item_id, f.sig.clone(), &shared, true);
            table.insert(jn.clone(), item);
            funcs.insert(jn, Ok(&f));
            // Add a Bytes-only `core$str$impl_0_trim_matches` callee item to confirm interception
            // avoids recording a direct call to the Bytes fallback!
            let trim_callee_jn = JsName::from("core$str$impl_0_trim_matches$h0123456789abcdef");
            let mut trim_body_b = FuncBuilder::new(
                core_trim_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_ref_str, t_char],
                    result: t_ref_str,
                },
            );
            let te = FuncBuilder::ENTRY;
            let ts = trim_body_b.param(t_ref_str, OriginId(0));
            let _tp = trim_body_b.param(t_char, OriginId(0));
            let _bad = trim_body_b.op(
                te,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: ts,
                    from: t_ref_str,
                    to: t_ref_slice_u8,
                },
                t_ref_slice_u8,
                OriginId(0),
            );
            trim_body_b.terminate(te, RTerm::Return(Some(ts)));
            let trim_bytes_fn = trim_body_b.finish();
            table.insert(
                trim_callee_jn.clone(),
                mk_test_str_link_item(
                    "core$str$impl_0_trim_matches$h0123456789abcdef",
                    core_trim_id,
                    trim_bytes_fn.sig.clone(),
                    &shared,
                    false,
                ),
            );
            funcs.insert(trim_callee_jn, Ok(&trim_bytes_fn));

            let region = compute_host_str_region(HostStrRegionInput {
                table: &table,
                funcs: &funcs,
                repr_bodies: &BTreeMap::new(),
                item_index: &item_index,
                drop_glue: &DropGlueIndex::new(),
                native_string_enabled: true,
                native_vec_enabled: true,
                string_capacity_observed: false,
            });
            assert!(
                is_in_host(label, region),
                "1c: authenticated core {label} must stay in HostUtf16 without tainting from Bytes fallback"
            );
        }

        // Fail-closed negatives: spoofed non-core trim_matches, capturing closure, missing FnDef.
        for (label, cid, pred_ty) in [
            ("trim_spoof", spoof_trim_id, t_char),
            ("trim_cap_clos", core_trim_id, t_clos_cap_pred),
            ("trim_missing_fndef", core_trim_id, t_fndef_missing),
        ] {
            let f = mk_trim_fn(cid, s_trim_both, pred_ty);
            let mut table = BTreeMap::new();
            let jn = JsName::from(label);
            let item = mk_test_str_link_item(label, item_id, f.sig.clone(), &shared, true);
            table.insert(jn, item);
            // Make callee require Bytes via `&str -> &[u8]`; because interception fails closed,
            // caller records a direct call to it and gets pulled into Bytes when inside a loop!
            let trim_callee_jn = JsName::from("core$str$impl_0_trim_matches$h0123456789abcdef");
            let mut trim_body_b = FuncBuilder::new(
                cid,
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_ref_str, pred_ty],
                    result: t_ref_str,
                },
            );
            let te = FuncBuilder::ENTRY;
            let ts = trim_body_b.param(t_ref_str, OriginId(0));
            let _tp = trim_body_b.param(pred_ty, OriginId(0));
            let _bad = trim_body_b.op(
                te,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: ts,
                    from: t_ref_str,
                    to: t_ref_slice_u8,
                },
                t_ref_slice_u8,
                OriginId(0),
            );
            trim_body_b.terminate(te, RTerm::Return(Some(ts)));
            let trim_bytes_fn = trim_body_b.finish();
            table.insert(
                trim_callee_jn,
                mk_test_str_link_item(
                    "core$str$impl_0_trim_matches$h0123456789abcdef",
                    cid,
                    trim_bytes_fn.sig,
                    &shared,
                    false,
                ),
            );
            let scan_env = ScanEnv {
                table_map: &table,
                repr_bodies: &BTreeMap::new(),
                item_index: &item_index,
                drop_glue: &DropGlueIndex::new(),
                native_vec_enabled: true,
                encode_utf16_opaque: true,
            };
            let scan = scan_func(&table[&JsName::from(label)], &f, &scan_env);
            assert!(
                scan.direct_calls
                    .iter()
                    .any(|(c, _)| c.as_str() == "core$str$impl_0_trim_matches$h0123456789abcdef"),
                "1c neg: {label} MUST fail closed and record direct call to trim_matches fallback"
            );
        }

        // === Synergy: slice::Iter (*const [String] <-> NonNull<[String]>) + aliases.join(" ") ===
        {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_ref_slice_string, t_ref_str],
                    result: t_string,
                },
            );
            let e = FuncBuilder::ENTRY;
            let aliases = b.param(t_ref_slice_string, OriginId(0));
            let sep = b.param(t_ref_str, OriginId(0));
            let raw = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: aliases,
                    from: t_ref_slice_string,
                    to: t_const_slice_string,
                },
                t_const_slice_string,
                OriginId(0),
            );
            let _nn = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: raw,
                    from: t_const_slice_string,
                    to: t_nonnull_slice_string,
                },
                t_nonnull_slice_string,
                OriginId(0),
            );
            let sep_bytes = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: sep,
                    from: t_ref_str,
                    to: t_ref_slice_u8,
                },
                t_ref_slice_u8,
                OriginId(0),
            );
            let joined_vec = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 601,
                            },
                            instantiation: 0,
                        },
                        link_name: s_join_generic,
                    },
                    args: vec![aliases, sep_bytes],
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::None,
                },
                t_vec_u8,
                OriginId(0),
            );
            let joined_str = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 602,
                            },
                            instantiation: 0,
                        },
                        link_name: s_from_vec,
                    },
                    args: vec![joined_vec],
                    semantic: CallSemantic::Standard(StandardOperation::NativeStrFromVec),
                    track_caller: CallerLocation::None,
                },
                t_string,
                OriginId(0),
            );
            b.terminate(e, RTerm::Return(Some(joined_str)));
            let f_join_iter = b.finish();
            assert_eq!(
                find_fused_str_joins(&f_join_iter, &shared).join_calls.len(),
                1,
                "aliases.join(\" \") must fuse in find_fused_str_joins"
            );
            assert!(
                !func_locally_requires_bytes(&f_join_iter, &shared),
                "slice::Iter cast + fused join must not locally require Bytes"
            );
            assert!(
                is_in_host("rate_join_iter", run_export("rate_join_iter", &f_join_iter)),
                "slice::Iter cast + fused join must enter HostUtf16"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "comprehensive positive and fail-closed negative test suite for Wave 7B HostUtf16 unlocks (H1-H7)"
    )]
    fn wave7b_host_str_unlocks_and_fail_closed_negatives() {
        use std::num::NonZeroU64;
        use std::sync::Arc;

        use mires_jir_ssa::repr::{BlockTarget, FuncBuilder};
        use mires_object::jir::origin::{CallerLocation, OriginId, SourceFact};
        use mires_object::jir::semantic::{AbiSignature, Signature};
        use mires_object::jir::types::{
            AdtKind, FieldDescriptor, FieldIdx, FieldKey, HeapAllocator, IntWidth, JsFacts,
            JsShape, LayoutFacts, NominalAbi, PinnedBoundary, PointerForm, StructCandidate,
            StructMeta, TransparentField, TypeDescriptor,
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
        let t_unit = TypeId(1);
        let t_bool = TypeId(2);
        let t_u8 = TypeId(3);
        let t_u32 = TypeId(4);
        let t_char = TypeId(5);
        let t_never = TypeId(6);
        let t_str = TypeId(7);
        let t_ref_str = TypeId(8);
        let t_const_str = TypeId(9);
        let t_mut_str = TypeId(10);
        let t_slice_u8 = TypeId(11);
        let t_ref_slice_u8 = TypeId(12);
        let t_const_u8 = TypeId(13);
        let t_mut_u8 = TypeId(14);
        let t_vec_u8 = TypeId(15);
        let t_string = TypeId(16);
        let t_wrap_string = TypeId(17);
        let t_const_string = TypeId(18);
        let t_mut_string = TypeId(19);
        let t_ref_wrap_string = TypeId(20);
        let t_ref_string = TypeId(21);
        let t_ref_vec_u8 = TypeId(22);
        let t_mut_vec_u8 = TypeId(23);
        let t_with_str = TypeId(24);
        let t_const_with_str = TypeId(25);
        let t_mut_with_str = TypeId(26);
        let t_fmt_arg = TypeId(27);
        let t_const_fmt_arg = TypeId(28);
        let t_nonnull_u8 = TypeId(29);
        let t_fmt_args = TypeId(30);
        let t_hashmap_str = TypeId(31);
        let t_js_val = TypeId(32);
        let t_dyn_fn = TypeId(33);
        let t_rc_inner_dyn = TypeId(34);
        let t_const_rc_dyn = TypeId(35);
        let t_nonnull_rc_dyn = TypeId(36);

        interns.types.insert(TypeDescriptor {
            id: t_unit,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(t_unit),
        });
        interns.types.insert(TypeDescriptor {
            id: t_bool,
            name: None,
            kind: TypeKind::Bool,
            layout: sized(1, 1),
            js: JsFacts::plain(t_bool),
        });
        interns.types.insert(TypeDescriptor {
            id: t_u8,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: sized(1, 1),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W8,
                }),
                ..JsFacts::plain(t_u8)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: sized(4, 4),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(t_u32)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_char,
            name: None,
            kind: TypeKind::Char,
            layout: sized(4, 4),
            js: JsFacts::plain(t_char),
        });
        interns.types.insert(TypeDescriptor {
            id: t_never,
            name: None,
            kind: TypeKind::Never,
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(t_never),
        });
        interns.types.insert(TypeDescriptor {
            id: t_str,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(t_str),
        });
        interns.types.insert(TypeDescriptor {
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
        interns.types.insert(TypeDescriptor {
            id: t_const_str,
            name: None,
            kind: TypeKind::RawPointer {
                mutable: false,
                pointee: t_str,
            },
            layout: sized(8, 4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Str),
                ..JsFacts::plain(t_const_str)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_mut_str,
            name: None,
            kind: TypeKind::RawPointer {
                mutable: true,
                pointee: t_str,
            },
            layout: sized(8, 4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::FatSlice),
                ..JsFacts::plain(t_mut_str)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_slice_u8,
            name: None,
            kind: TypeKind::Slice(t_u8),
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(t_slice_u8),
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_slice_u8,
            name: None,
            kind: TypeKind::Reference {
                mutable: false,
                pointee: t_slice_u8,
            },
            layout: sized(8, 4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::FatSlice),
                ..JsFacts::plain(t_ref_slice_u8)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_const_u8,
            name: None,
            kind: TypeKind::RawPointer {
                mutable: false,
                pointee: t_u8,
            },
            layout: sized(4, 4),
            js: JsFacts::plain(t_const_u8),
        });
        interns.types.insert(TypeDescriptor {
            id: t_mut_u8,
            name: None,
            kind: TypeKind::RawPointer {
                mutable: true,
                pointee: t_u8,
            },
            layout: sized(4, 4),
            js: JsFacts::plain(t_mut_u8),
        });

        let s_vec = interns.intern_str("Vec");
        let s_str_ty = interns.intern_str("String");
        let s_wrap = interns.intern_str("HostOpaque");
        let s_with_str = interns.intern_str("WithStr");
        let s_fmt_arg = interns.intern_str("Argument");
        let s_fmt_args = interns.intern_str("Arguments");
        let s_nn = interns.intern_str("NonNull");
        let s_hmap = interns.intern_str("HashMap");
        let s_jsval = interns.intern_str("JsValue");
        let s_rc_inner = interns.intern_str("RcInner");
        let s_f0 = interns.intern_str("0");
        let s_f1 = interns.intern_str("1");

        interns.types.insert(TypeDescriptor {
            id: t_vec_u8,
            name: Some(s_vec),
            kind: TypeKind::Adt {
                def: def(10),
                args: vec![t_u8],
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
            layout: sized(12, 4),
            js: JsFacts::plain(t_vec_u8),
        });
        interns.types.insert(TypeDescriptor {
            id: t_string,
            name: Some(s_str_ty),
            kind: TypeKind::Adt {
                def: def(11),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_str_ty,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: t_vec_u8,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        candidate: StructCandidate::String,
                        ..StructMeta::default()
                    },
                },
            },
            layout: sized(12, 4),
            js: JsFacts::plain(t_string),
        });
        interns.types.insert(TypeDescriptor {
            id: t_wrap_string,
            name: Some(s_wrap),
            kind: TypeKind::Adt {
                def: def(12),
                args: vec![t_string],
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_wrap,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: t_string,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(12, 4),
            js: JsFacts {
                peeled: t_string,
                transparent: Some(TransparentField {
                    field: FieldIdx(0),
                    ty: t_string,
                }),
                ..JsFacts::plain(t_wrap_string)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_const_string,
            name: None,
            kind: TypeKind::RawPointer {
                mutable: false,
                pointee: t_string,
            },
            layout: sized(4, 4),
            js: JsFacts::plain(t_const_string),
        });
        interns.types.insert(TypeDescriptor {
            id: t_mut_string,
            name: None,
            kind: TypeKind::RawPointer {
                mutable: true,
                pointee: t_string,
            },
            layout: sized(4, 4),
            js: JsFacts::plain(t_mut_string),
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_wrap_string,
            name: None,
            kind: TypeKind::Reference {
                mutable: false,
                pointee: t_wrap_string,
            },
            layout: sized(4, 4),
            js: JsFacts::plain(t_ref_wrap_string),
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_string,
            name: None,
            kind: TypeKind::Reference {
                mutable: false,
                pointee: t_string,
            },
            layout: sized(4, 4),
            js: JsFacts::plain(t_ref_string),
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_vec_u8,
            name: None,
            kind: TypeKind::Reference {
                mutable: false,
                pointee: t_vec_u8,
            },
            layout: sized(4, 4),
            js: JsFacts::plain(t_ref_vec_u8),
        });
        interns.types.insert(TypeDescriptor {
            id: t_mut_vec_u8,
            name: None,
            kind: TypeKind::RawPointer {
                mutable: true,
                pointee: t_vec_u8,
            },
            layout: sized(4, 4),
            js: JsFacts::plain(t_mut_vec_u8),
        });
        interns.types.insert(TypeDescriptor {
            id: t_with_str,
            name: Some(s_with_str),
            kind: TypeKind::Adt {
                def: def(13),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_with_str,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: t_string,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(12, 4),
            js: JsFacts::plain(t_with_str),
        });
        interns.types.insert(TypeDescriptor {
            id: t_const_with_str,
            name: None,
            kind: TypeKind::RawPointer {
                mutable: false,
                pointee: t_with_str,
            },
            layout: sized(4, 4),
            js: JsFacts::plain(t_const_with_str),
        });
        interns.types.insert(TypeDescriptor {
            id: t_mut_with_str,
            name: None,
            kind: TypeKind::RawPointer {
                mutable: true,
                pointee: t_with_str,
            },
            layout: sized(4, 4),
            js: JsFacts::plain(t_mut_with_str),
        });
        interns.types.insert(TypeDescriptor {
            id: t_fmt_arg,
            name: Some(s_fmt_arg),
            kind: TypeKind::Adt {
                def: def(14),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_fmt_arg,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: t_ref_str,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(8, 4),
            js: JsFacts::plain(t_fmt_arg),
        });
        interns.types.insert(TypeDescriptor {
            id: t_const_fmt_arg,
            name: None,
            kind: TypeKind::RawPointer {
                mutable: false,
                pointee: t_fmt_arg,
            },
            layout: sized(4, 4),
            js: JsFacts::plain(t_const_fmt_arg),
        });
        interns.types.insert(TypeDescriptor {
            id: t_nonnull_u8,
            name: Some(s_nn),
            kind: TypeKind::Adt {
                def: def(15),
                args: vec![t_u8],
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_nn,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: t_const_u8,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(4, 4),
            js: JsFacts {
                peeled: t_const_u8,
                transparent: Some(TransparentField {
                    field: FieldIdx(0),
                    ty: t_const_u8,
                }),
                ..JsFacts::plain(t_nonnull_u8)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_fmt_args,
            name: Some(s_fmt_args),
            kind: TypeKind::Adt {
                def: def(16),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_fmt_args,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: t_nonnull_u8,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_f1),
                            ty: t_const_fmt_arg,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(8, 4),
            js: JsFacts::plain(t_fmt_args),
        });
        interns.types.insert(TypeDescriptor {
            id: t_hashmap_str,
            name: Some(s_hmap),
            kind: TypeKind::Adt {
                def: def(17),
                args: vec![t_string, t_u32],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_hmap,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(16, 4),
            js: JsFacts::plain(t_hashmap_str),
        });
        interns.types.insert(TypeDescriptor {
            id: t_js_val,
            name: Some(s_jsval),
            kind: TypeKind::Adt {
                def: def(18),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::Host,
                kind: AdtKind::Struct {
                    name: s_jsval,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(4, 4),
            js: JsFacts::plain(t_js_val),
        });
        interns.types.insert(TypeDescriptor {
            id: t_dyn_fn,
            name: None,
            kind: TypeKind::Dynamic {
                principal: Some(def(88)),
                auto: Vec::new(),
            },
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(t_dyn_fn),
        });
        interns.types.insert(TypeDescriptor {
            id: t_rc_inner_dyn,
            name: Some(s_rc_inner),
            kind: TypeKind::Adt {
                def: def(19),
                args: vec![t_dyn_fn],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc_inner,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: t_u32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_f1),
                            ty: t_dyn_fn,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::unsized_layout(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::UnsizedTail(TransparentField {
                    field: FieldIdx(1),
                    ty: t_dyn_fn,
                }),
                ..JsFacts::plain(t_rc_inner_dyn)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_const_rc_dyn,
            name: None,
            kind: TypeKind::RawPointer {
                mutable: false,
                pointee: t_rc_inner_dyn,
            },
            layout: sized(8, 4),
            js: JsFacts::plain(t_const_rc_dyn),
        });
        interns.types.insert(TypeDescriptor {
            id: t_nonnull_rc_dyn,
            name: Some(s_nn),
            kind: TypeKind::Adt {
                def: def(20),
                args: vec![t_rc_inner_dyn],
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_nn,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: t_const_rc_dyn,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(8, 4),
            js: JsFacts {
                peeled: t_const_rc_dyn,
                transparent: Some(TransparentField {
                    field: FieldIdx(0),
                    ty: t_const_rc_dyn,
                }),
                ..JsFacts::plain(t_nonnull_rc_dyn)
            },
        });

        let s_boxref = interns.intern_str("mires.host.boxref");
        let s_boxval = interns.intern_str("mires.host.boxval");
        let s_opaque_from = interns.intern_str("mires.host.opaquefromjs");
        let s_opaque_to = interns.intern_str("mires.host.opaquetojs");
        let s_panic_fmt = interns.intern_str("core$panicking$panic_fmt$h0123456789abcdef");
        let s_ascii_msg = interns.intern_str("unreachable branch");
        let s_ascii_gap = interns.intern_str("\\/_+.#");
        let s_nonascii_msg = interns.intern_str("café");
        let s_file_ascii = interns.intern_str("src/lib.rs");
        let s_file_nonascii = interns.intern_str("src/café.rs");
        let fact_ascii = interns.intern_source_fact(SourceFact {
            file: s_file_ascii,
            line: 10,
            col: 4,
        });
        let fact_nonascii = interns.intern_source_fact(SourceFact {
            file: s_file_nonascii,
            line: 10,
            col: 4,
        });
        let s_intr_copy = interns.intern_str("copy_nonoverlapping");
        let s_intr_size_val = interns.intern_str("size_of_val");
        let s_intr_align_val = interns.intern_str("align_of_val");
        let s_intr_swap = interns.intern_str("typed_swap_nonoverlapping");
        let s_intr_write = interns.intern_str("write_via_move");
        let s_alloc = interns.intern_str("__rust_alloc");
        let s_dealloc = interns.intern_str("alloc$alloc$mires_typed_dealloc_raw");
        let s_find_char = interns.intern_str("core$str$bstr_find_char");
        let s_hmap_get = interns.intern_str("std$collections$hash_map$get");

        let core_panic_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 901,
            },
            instantiation: 0,
        };
        let spoof_panic_id = ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 901,
            },
            instantiation: 0,
        };
        let mut item_index = ItemIndex::new();
        item_index.insert(
            core_panic_id,
            crate::lower::js::host::ItemEntry {
                name: "core$panicking$panic_fmt$h0123456789abcdef".to_owned(),
                params: Some(1),
                caller_location: true,
                caller_location_def: None,
                is_core: true,
                is_zst_closure_receiver: false,
                standard: None,
                arguments: vec![t_fmt_args],
                result: Some(t_never),
            },
        );
        item_index.insert(
            spoof_panic_id,
            crate::lower::js::host::ItemEntry {
                name: "core$panicking$panic_fmt$h0123456789abcdef".to_owned(),
                params: Some(1),
                caller_location: true,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
                arguments: vec![t_fmt_args],
                result: Some(t_never),
            },
        );

        let shared = Arc::new(interns);
        let run_export = |name: &str, f: &Func| -> HostStrRegion {
            let mut table = BTreeMap::new();
            let mut funcs = BTreeMap::new();
            let jn = JsName::from(name);
            table.insert(
                jn.clone(),
                mk_test_str_link_item(name, item(1), f.sig.clone(), &shared, true),
            );
            funcs.insert(jn, Ok(f));
            compute_host_str_region(HostStrRegionInput {
                table: &table,
                funcs: &funcs,
                repr_bodies: &BTreeMap::new(),
                item_index: &item_index,
                drop_glue: &DropGlueIndex::new(),
                native_string_enabled: true,
                native_vec_enabled: true,
                string_capacity_observed: false,
            })
        };
        let is_in_host = |name: &str, region: HostStrRegion| match region {
            HostStrRegion::WholeProgram => true,
            HostStrRegion::Partitioned(p) => p.host_items.contains(&JsName::from(name)),
            HostStrRegion::Disabled => false,
        };

        // --- H2: Transparent wrapper around String vs String internals ---
        {
            let mut b = FuncBuilder::new(
                item(100),
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_string, t_ref_wrap_string],
                    result: t_string,
                },
            );
            let e = FuncBuilder::ENTRY;
            let p_s = b.param(t_string, OriginId(0));
            let p_rw = b.param(t_ref_wrap_string, OriginId(0));
            let wrapped = b.op(
                e,
                OpKind::Aggregate {
                    ty: t_wrap_string,
                    variant: 0,
                    active_field: None,
                    fields: vec![p_s],
                },
                t_wrap_string,
                OriginId(0),
            );
            let unwrapped = b.op(
                e,
                OpKind::Field {
                    base: wrapped,
                    variant: None,
                    field: 0,
                },
                t_string,
                OriginId(0),
            );
            let _bv_ok = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(p_rw),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: t_string,
                        },
                    ],
                    mutable: false,
                },
                t_ref_string,
                OriginId(0),
            );
            b.terminate(e, RTerm::Return(Some(unwrapped)));
            let f_ok = b.finish();
            assert!(!func_locally_requires_bytes(&f_ok, &shared));
            assert!(is_in_host("h2_wrap_ok", run_export("h2_wrap_ok", &f_ok)));

            // Negative 1: Field(String, 0) accesses Vec<u8> internals -> MUST fail closed.
            let mut bn1 = FuncBuilder::new(
                item(101),
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_string],
                    result: t_vec_u8,
                },
            );
            let ne1 = FuncBuilder::ENTRY;
            let ps1 = bn1.param(t_string, OriginId(0));
            let vec_f = bn1.op(
                ne1,
                OpKind::Field {
                    base: ps1,
                    variant: None,
                    field: 0,
                },
                t_vec_u8,
                OriginId(0),
            );
            bn1.terminate(ne1, RTerm::Return(Some(vec_f)));
            assert!(func_locally_requires_bytes(&bn1.finish(), &shared));

            // Negative 2: BorrowView stepping through HostOpaque<String> into String.vec -> MUST fail closed.
            let mut bn2 = FuncBuilder::new(
                item(102),
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_ref_wrap_string],
                    result: t_ref_vec_u8,
                },
            );
            let ne2 = FuncBuilder::ENTRY;
            let prw2 = bn2.param(t_ref_wrap_string, OriginId(0));
            let bv_bad = bn2.op(
                ne2,
                OpKind::BorrowView {
                    root: Root::Value(prw2),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: t_string,
                        },
                        Proj::Field {
                            field: 0,
                            ty: t_vec_u8,
                        },
                    ],
                    mutable: false,
                },
                t_ref_vec_u8,
                OriginId(0),
            );
            bn2.terminate(ne2, RTerm::Return(Some(bv_bad)));
            assert!(func_locally_requires_bytes(&bn2.finish(), &shared));
        }

        // --- H4: Arguments::from_str(const_str) inside div_blocks calling core panic_fmt ---
        let mk_panic_fn = |diverging: bool,
                           cid: ItemId,
                           loc: CallerLocation,
                           runtime_str: bool,
                           even_tag: bool|
         -> Func {
            let mut b = FuncBuilder::new(
                item(110),
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_bool, t_ref_str],
                    result: t_ref_str,
                },
            );
            let e = FuncBuilder::ENTRY;
            let cond = b.param(t_bool, OriginId(0));
            let s_in = b.param(t_ref_str, OriginId(0));
            let bb_ok = b.block();
            let bb_panic = b.block();
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: t_bool,
                    cases: vec![mires_jir_ssa::repr::SwitchCase::bare(1, bb_ok)],
                    default: BlockTarget::bare(bb_panic),
                },
            );
            b.terminate(bb_ok, RTerm::Return(Some(s_in)));

            let msg = if runtime_str {
                s_in
            } else {
                b.op(
                    bb_panic,
                    OpKind::Const(ConstTree::Str(s_ascii_msg)),
                    t_ref_str,
                    OriginId(0),
                )
            };
            let raw_s = b.op(
                bb_panic,
                OpKind::RawView {
                    root: Root::Value(msg),
                    path: vec![Proj::Deref],
                    mutable: false,
                },
                t_const_str,
                OriginId(0),
            );
            let ptr_u8 = b.op(
                bb_panic,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: raw_s,
                    from: t_const_str,
                    to: t_const_u8,
                },
                t_const_u8,
                OriginId(0),
            );
            let nn = b.op(
                bb_panic,
                OpKind::Aggregate {
                    ty: t_nonnull_u8,
                    variant: 0,
                    active_field: None,
                    fields: vec![ptr_u8],
                },
                t_nonnull_u8,
                OriginId(0),
            );
            let as_bytes = b.op(
                bb_panic,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: msg,
                    from: t_ref_str,
                    to: t_ref_slice_u8,
                },
                t_ref_slice_u8,
                OriginId(0),
            );
            let len = b.op(
                bb_panic,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: as_bytes,
                    ty: t_u32,
                },
                t_u32,
                OriginId(0),
            );
            let one = b.op(
                bb_panic,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let shl = b.op(
                bb_panic,
                OpKind::Binary {
                    op: BinaryOp::Shl,
                    l: len,
                    r: one,
                    ty: t_u32,
                },
                t_u32,
                OriginId(0),
            );
            let tagged = if even_tag {
                shl
            } else {
                b.op(
                    bb_panic,
                    OpKind::Binary {
                        op: BinaryOp::BitOr,
                        l: shl,
                        r: one,
                        ty: t_u32,
                    },
                    t_u32,
                    OriginId(0),
                )
            };
            let args_ptr = b.op(
                bb_panic,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: tagged,
                    from: t_u32,
                    to: t_const_fmt_arg,
                },
                t_const_fmt_arg,
                OriginId(0),
            );
            let fmt_args = b.op(
                bb_panic,
                OpKind::Aggregate {
                    ty: t_fmt_args,
                    variant: 0,
                    active_field: None,
                    fields: vec![nn, args_ptr],
                },
                t_fmt_args,
                OriginId(0),
            );
            let _ = b.op(
                bb_panic,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: cid,
                        link_name: s_panic_fmt,
                    },
                    args: vec![fmt_args],
                    semantic: CallSemantic::Ordinary,
                    track_caller: loc,
                },
                t_never,
                OriginId(0),
            );
            if diverging {
                b.terminate(bb_panic, RTerm::Unreachable);
            } else {
                b.terminate(bb_panic, RTerm::Return(Some(s_in)));
            }
            b.finish()
        };

        let f_div_panic_ok = mk_panic_fn(
            true,
            core_panic_id,
            CallerLocation::Site(fact_ascii),
            false,
            false,
        );
        assert!(
            is_in_host("h4_div_panic_ok", run_export("h4_div_panic_ok", &f_div_panic_ok)),
            "H4: diverging const Arguments::from_str -> core panic_fmt with ASCII site must stay HostUtf16"
        );
        for (label, f_neg) in [
            (
                "non-diverging block",
                mk_panic_fn(
                    false,
                    core_panic_id,
                    CallerLocation::NotTracked,
                    false,
                    false,
                ),
            ),
            (
                "spoofed non-core panic_fmt",
                mk_panic_fn(
                    true,
                    spoof_panic_id,
                    CallerLocation::NotTracked,
                    false,
                    false,
                ),
            ),
            (
                "runtime &str message",
                mk_panic_fn(true, core_panic_id, CallerLocation::NotTracked, true, false),
            ),
            (
                "even/untagged args ptr",
                mk_panic_fn(true, core_panic_id, CallerLocation::NotTracked, false, true),
            ),
            (
                "non-ASCII CallerLocation::Site file",
                mk_panic_fn(
                    true,
                    core_panic_id,
                    CallerLocation::Site(fact_nonascii),
                    false,
                    false,
                ),
            ),
        ] {
            assert!(
                matches!(run_export("h4_neg", &f_neg), HostStrRegion::Disabled),
                "H4 neg: {label} MUST fail closed to Bytes"
            );
        }

        // --- H5: Wire-repr-agnostic intrinsics (positive + fail-closed negatives) ---
        {
            let mut b = FuncBuilder::new(
                item(120),
                Signature {
                    abi: AbiSignature {
                        parameters: 6,
                        ..AbiSignature::default()
                    },
                    arguments: vec![
                        t_const_with_str,
                        t_mut_with_str,
                        t_u32,
                        t_mut_string,
                        t_string,
                        t_ref_str,
                    ],
                    result: t_u32,
                },
            );
            let e = FuncBuilder::ENTRY;
            let p_c = b.param(t_const_with_str, OriginId(0));
            let p_m = b.param(t_mut_with_str, OriginId(0));
            let p_n = b.param(t_u32, OriginId(0));
            let p_ms = b.param(t_mut_string, OriginId(0));
            let p_s = b.param(t_string, OriginId(0));
            let p_rstr = b.param(t_ref_str, OriginId(0));
            b.effect(
                e,
                OpKind::Intrinsic {
                    name: s_intr_copy,
                    types: vec![t_with_str],
                    args: vec![p_c, p_m, p_n],
                    fallback: None,
                    track_caller: CallerLocation::None,
                },
                OriginId(0),
            );
            b.effect(
                e,
                OpKind::Intrinsic {
                    name: s_intr_swap,
                    types: vec![t_with_str],
                    args: vec![p_m, p_m],
                    fallback: None,
                    track_caller: CallerLocation::None,
                },
                OriginId(0),
            );
            b.effect(
                e,
                OpKind::Intrinsic {
                    name: s_intr_write,
                    types: vec![t_string],
                    args: vec![p_ms, p_s],
                    fallback: None,
                    track_caller: CallerLocation::None,
                },
                OriginId(0),
            );
            let sz = b.op(
                e,
                OpKind::Intrinsic {
                    name: s_intr_size_val,
                    types: vec![t_with_str],
                    args: vec![p_c],
                    fallback: None,
                    track_caller: CallerLocation::None,
                },
                t_u32,
                OriginId(0),
            );
            let _al = b.op(
                e,
                OpKind::Intrinsic {
                    name: s_intr_align_val,
                    types: vec![t_str],
                    args: vec![p_rstr],
                    fallback: None,
                    track_caller: CallerLocation::None,
                },
                t_u32,
                OriginId(0),
            );
            b.terminate(e, RTerm::Return(Some(sz)));
            let f_ok = b.finish();
            assert!(
                is_in_host("h5_intr_ok", run_export("h5_intr_ok", &f_ok)),
                "H5: sized non-byte copy/swap/write/size_of_val + align_of_val must stay HostUtf16"
            );

            // Fail-closed negative: size_of_val(&str) + mismatched copy_nonoverlapping(String -> Vec<u8>).
            let mut bn1 = FuncBuilder::new(
                item(121),
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_ref_str],
                    result: t_u32,
                },
            );
            let ne1 = FuncBuilder::ENTRY;
            let ps = bn1.param(t_ref_str, OriginId(0));
            let bad_sz = bn1.op(
                ne1,
                OpKind::Intrinsic {
                    name: s_intr_size_val,
                    types: vec![t_str],
                    args: vec![ps],
                    fallback: None,
                    track_caller: CallerLocation::None,
                },
                t_u32,
                OriginId(0),
            );
            bn1.terminate(ne1, RTerm::Return(Some(bad_sz)));
            assert!(matches!(
                run_export("h5_size_str_neg", &bn1.finish()),
                HostStrRegion::Disabled
            ));

            let mut bn2 = FuncBuilder::new(
                item(122),
                Signature {
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_const_string, t_mut_vec_u8, t_u32],
                    result: t_u32,
                },
            );
            let ne2 = FuncBuilder::ENTRY;
            let a0 = bn2.param(t_const_string, OriginId(0));
            let a1 = bn2.param(t_mut_vec_u8, OriginId(0));
            let a2 = bn2.param(t_u32, OriginId(0));
            bn2.effect(
                ne2,
                OpKind::Intrinsic {
                    name: s_intr_copy,
                    types: vec![t_string],
                    args: vec![a0, a1, a2],
                    fallback: None,
                    track_caller: CallerLocation::None,
                },
                OriginId(0),
            );
            bn2.terminate(ne2, RTerm::Return(Some(a2)));
            assert!(matches!(
                run_export("h5_copy_mismatch_neg", &bn2.finish()),
                HostStrRegion::Disabled
            ));
        }

        // --- H6: Allocator & null-check thin pointer casts + unsized NonNull<RcInner<dyn>> ---
        {
            assert!(
                !cast_requires_bytes(&shared.types, CastKind::Transmute, t_nonnull_rc_dyn, t_const_rc_dyn),
                "H6a: NonNull<RcInner<dyn>> -> *const RcInner<dyn> (same peeled non-str pointee) must agree"
            );
            assert!(
                cast_requires_bytes(&shared.types, CastKind::PtrToPtr, t_const_str, t_mut_str),
                "H6a neg: *const str -> *mut str MUST still fail closed"
            );

            let mut b = FuncBuilder::new(
                item(130),
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_mut_string, t_mut_with_str],
                    result: t_bool,
                },
            );
            let e = FuncBuilder::ENTRY;
            let p_ms = b.param(t_mut_string, OriginId(0));
            let p_mw = b.param(t_mut_with_str, OriginId(0));
            // Null-check cast `*mut String -> u32 == 0`
            let as_int = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: p_ms,
                    from: t_mut_string,
                    to: t_u32,
                },
                t_u32,
                OriginId(0),
            );
            let zero = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let is_null = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: as_int,
                    r: zero,
                    ty: t_u32,
                },
                t_bool,
                OriginId(0),
            );
            // Dangling alignment cast `const 4u32 -> *const String`
            let align = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 4,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let _dangling = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: align,
                    from: t_u32,
                    to: t_const_string,
                },
                t_const_string,
                OriginId(0),
            );
            // Fresh allocator `*mut u8 -> *mut WithStr`
            let raw_alloc = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(131),
                        link_name: s_alloc,
                    },
                    args: Vec::new(),
                    semantic: CallSemantic::GlobalAllocator,
                    track_caller: CallerLocation::None,
                },
                t_mut_u8,
                OriginId(0),
            );
            let _typed_alloc = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: raw_alloc,
                    from: t_mut_u8,
                    to: t_mut_with_str,
                },
                t_mut_with_str,
                OriginId(0),
            );
            // Erased dealloc cast `*mut WithStr -> *mut u8 -> TypedDeallocRaw`
            let erased_dealloc = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: p_mw,
                    from: t_mut_with_str,
                    to: t_mut_u8,
                },
                t_mut_u8,
                OriginId(0),
            );
            b.effect(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(132),
                        link_name: s_dealloc,
                    },
                    args: vec![erased_dealloc],
                    semantic: CallSemantic::Standard(StandardOperation::TypedDeallocRaw),
                    track_caller: CallerLocation::None,
                },
                OriginId(0),
            );
            b.terminate(e, RTerm::Return(Some(is_null)));
            let f_h6 = b.finish();
            assert!(!func_locally_requires_bytes(&f_h6, &shared));
            assert!(is_in_host("h6_alloc_ok", run_export("h6_alloc_ok", &f_h6)));

            // Fail-closed negatives: returned ptr-to-int, dynamic int-to-ptr, param u8->WithStr.
            let mut bn_ret = FuncBuilder::new(
                item(133),
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_mut_string],
                    result: t_u32,
                },
            );
            let ne = FuncBuilder::ENTRY;
            let pm = bn_ret.param(t_mut_string, OriginId(0));
            let leaked = bn_ret.op(
                ne,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: pm,
                    from: t_mut_string,
                    to: t_u32,
                },
                t_u32,
                OriginId(0),
            );
            bn_ret.terminate(ne, RTerm::Return(Some(leaked)));
            assert!(func_locally_requires_bytes(&bn_ret.finish(), &shared));

            let mut bn_param_u8 = FuncBuilder::new(
                item(134),
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_const_u8],
                    result: t_mut_with_str,
                },
            );
            let ne = FuncBuilder::ENTRY;
            let pu8 = bn_param_u8.param(t_const_u8, OriginId(0));
            let bad_cast = bn_param_u8.op(
                ne,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: pu8,
                    from: t_const_u8,
                    to: t_mut_with_str,
                },
                t_mut_with_str,
                OriginId(0),
            );
            bn_param_u8.terminate(ne, RTerm::Return(Some(bad_cast)));
            assert!(func_locally_requires_bytes(&bn_param_u8.finish(), &shared));
        }

        // --- H7: ConstAsciiHaystack PtrMetadata(&str -> &[u8]) -> BstrFindChar ---
        {
            let mut b = FuncBuilder::new(
                item(140),
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_char],
                    result: t_bool,
                },
            );
            let e = FuncBuilder::ENTRY;
            let ch = b.param(t_char, OriginId(0));
            let gap = b.op(
                e,
                OpKind::Const(ConstTree::Str(s_ascii_gap)),
                t_ref_str,
                OriginId(0),
            );
            let gap_bytes = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: gap,
                    from: t_ref_str,
                    to: t_ref_slice_u8,
                },
                t_ref_slice_u8,
                OriginId(0),
            );
            let len = b.op(
                e,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: gap_bytes,
                    ty: t_u32,
                },
                t_u32,
                OriginId(0),
            );
            let zero = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let idx = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(141),
                        link_name: s_find_char,
                    },
                    args: vec![gap, zero, len, ch],
                    semantic: CallSemantic::Standard(StandardOperation::BstrFindChar),
                    track_caller: CallerLocation::None,
                },
                t_u32,
                OriginId(0),
            );
            let umax = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: u128::from(u32::MAX),
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let found = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Ne,
                    l: idx,
                    r: umax,
                    ty: t_u32,
                },
                t_bool,
                OriginId(0),
            );
            b.terminate(e, RTerm::Return(Some(found)));
            let f_gap = b.finish();
            assert!(!func_locally_requires_bytes(&f_gap, &shared));
            assert!(is_in_host(
                "h7_const_ascii_gap",
                run_export("h7_const_ascii_gap", &f_gap)
            ));

            // Fail-closed negative: non-ASCII literal `&str -> &[u8]` returning raw byte length.
            let mut bn = FuncBuilder::new(
                item(142),
                Signature {
                    abi: AbiSignature::default(),
                    arguments: Vec::new(),
                    result: t_u32,
                },
            );
            let ne = FuncBuilder::ENTRY;
            let non_ascii = bn.op(
                ne,
                OpKind::Const(ConstTree::Str(s_nonascii_msg)),
                t_ref_str,
                OriginId(0),
            );
            let nb = bn.op(
                ne,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: non_ascii,
                    from: t_ref_str,
                    to: t_ref_slice_u8,
                },
                t_ref_slice_u8,
                OriginId(0),
            );
            let nlen = bn.op(
                ne,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: nb,
                    ty: t_u32,
                },
                t_u32,
                OriginId(0),
            );
            bn.terminate(ne, RTerm::Return(Some(nlen)));
            assert!(func_locally_requires_bytes(&bn.finish(), &shared));
        }

        // --- H1 & H3: Dead unconditionally-intercepted host stub + opaque_transfer_types split ---
        {
            // `dead_stub` has Bytes-only body & mentions `t_with_str` via `mires.host.opaquefromjs`.
            let mut b_stub = FuncBuilder::new(
                item(150),
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_ref_str],
                    result: t_string,
                },
            );
            let se = FuncBuilder::ENTRY;
            let sp = b_stub.param(t_ref_str, OriginId(0));
            let _bad = b_stub.op(
                se,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: sp,
                    from: t_ref_str,
                    to: t_ref_slice_u8,
                },
                t_ref_slice_u8,
                OriginId(0),
            );
            let stub_res = b_stub.op(
                se,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(151),
                        link_name: s_opaque_from,
                    },
                    args: vec![sp],
                    semantic: CallSemantic::Host(HostPayload::Marker {
                        section: s_opaque_from,
                        def: def(151),
                        helpers: Vec::new(),
                    }),
                    track_caller: CallerLocation::None,
                },
                t_string,
                OriginId(0),
            );
            b_stub.terminate(se, RTerm::Return(Some(stub_res)));
            let f_stub = b_stub.finish();

            // `host_caller` calls `dead_stub` ONLY via `mires.host.boxref` (unconditionally intercepted)
            // and also calls `repr_body` `HashMap<String, u32>::get` (bare String NOT in str_repr_types).
            let mut b_caller = FuncBuilder::new(
                item(152),
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_hashmap_str, t_string],
                    result: t_string,
                },
            );
            let ce = FuncBuilder::ENTRY;
            let hm = b_caller.param(t_hashmap_str, OriginId(0));
            let ks = b_caller.param(t_string, OriginId(0));
            let _got = b_caller.op(
                ce,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(153),
                        link_name: s_hmap_get,
                    },
                    args: vec![hm, ks],
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::None,
                },
                t_u32,
                OriginId(0),
            );
            let _boxref_call = b_caller.op(
                ce,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(150),
                        link_name: s_boxref,
                    },
                    args: vec![ks],
                    semantic: CallSemantic::Host(HostPayload::Marker {
                        section: s_boxref,
                        def: def(150),
                        helpers: Vec::new(),
                    }),
                    track_caller: CallerLocation::None,
                },
                t_string,
                OriginId(0),
            );
            b_caller.terminate(ce, RTerm::Return(Some(ks)));
            let f_caller = b_caller.finish();

            // `bytes_opaque_user` requires Bytes AND transfers `String` via `mires.host.opaquefromjs`.
            let mut b_opq = FuncBuilder::new(
                item(154),
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_js_val, t_ref_str],
                    result: t_string,
                },
            );
            let oe = FuncBuilder::ENTRY;
            let jv = b_opq.param(t_js_val, OriginId(0));
            let rs = b_opq.param(t_ref_str, OriginId(0));
            let _bad_cast = b_opq.op(
                oe,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: rs,
                    from: t_ref_str,
                    to: t_ref_slice_u8,
                },
                t_ref_slice_u8,
                OriginId(0),
            );
            let out_s = b_opq.op(
                oe,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(155),
                        link_name: s_opaque_from,
                    },
                    args: vec![jv],
                    semantic: CallSemantic::Host(HostPayload::Marker {
                        section: s_opaque_from,
                        def: def(155),
                        helpers: Vec::new(),
                    }),
                    track_caller: CallerLocation::None,
                },
                t_string,
                OriginId(0),
            );
            b_opq.terminate(oe, RTerm::Return(Some(out_s)));
            let f_opq = b_opq.finish();

            // `coupled_opaque_sender` transfers `String` via `mires.host.opaquetojs` -> MUST be coupled
            // to `bytes_opaque_user` via `opaque_transfer_types`!
            let mut b_snd = FuncBuilder::new(
                item(156),
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_string],
                    result: t_js_val,
                },
            );
            let ne = FuncBuilder::ENTRY;
            let ps = b_snd.param(t_string, OriginId(0));
            let out_jv = b_snd.op(
                ne,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(157),
                        link_name: s_opaque_to,
                    },
                    args: vec![ps],
                    semantic: CallSemantic::Host(HostPayload::Marker {
                        section: s_opaque_to,
                        def: def(157),
                        helpers: Vec::new(),
                    }),
                    track_caller: CallerLocation::None,
                },
                t_js_val,
                OriginId(0),
            );
            b_snd.terminate(ne, RTerm::Return(Some(out_jv)));
            let f_snd = b_snd.finish();

            let mut table = BTreeMap::new();
            let mut funcs = BTreeMap::new();
            let mut repr_bodies = BTreeMap::new();
            let jn_stub = JsName::from("mires.host.boxref");
            let jn_caller = JsName::from("h1_h3_caller");
            let jn_opq = JsName::from("h3_bytes_opaque");
            let jn_snd = JsName::from("h3_coupled_sender");
            let jn_hmap = JsName::from("std$collections$hash_map$get");
            table.insert(
                jn_stub.clone(),
                mk_test_str_link_item(
                    "mires.host.boxref",
                    item(150),
                    f_stub.sig.clone(),
                    &shared,
                    false,
                ),
            );
            table.insert(
                jn_caller.clone(),
                mk_test_str_link_item(
                    "h1_h3_caller",
                    item(152),
                    f_caller.sig.clone(),
                    &shared,
                    true,
                ),
            );
            table.insert(
                jn_opq.clone(),
                mk_test_str_link_item(
                    "h3_bytes_opaque",
                    item(154),
                    f_opq.sig.clone(),
                    &shared,
                    false,
                ),
            );
            table.insert(
                jn_snd.clone(),
                mk_test_str_link_item(
                    "h3_coupled_sender",
                    item(156),
                    f_snd.sig.clone(),
                    &shared,
                    false,
                ),
            );
            table.insert(
                jn_hmap.clone(),
                mk_test_str_link_item(
                    "std$collections$hash_map$get",
                    item(153),
                    Signature {
                        abi: AbiSignature {
                            parameters: 2,
                            ..AbiSignature::default()
                        },
                        arguments: vec![t_hashmap_str, t_string],
                        result: t_u32,
                    },
                    &shared,
                    false,
                ),
            );
            repr_bodies.insert(
                jn_hmap,
                NativeBody {
                    parameters: vec!["m".to_owned(), "k".to_owned()],
                    statements: Vec::new(),
                },
            );
            funcs.insert(jn_stub, Ok(&f_stub));
            funcs.insert(jn_caller.clone(), Ok(&f_caller));
            funcs.insert(jn_opq, Ok(&f_opq));
            funcs.insert(jn_snd.clone(), Ok(&f_snd));

            let region = compute_host_str_region(HostStrRegionInput {
                table: &table,
                funcs: &funcs,
                repr_bodies: &repr_bodies,
                item_index: &item_index,
                drop_glue: &DropGlueIndex::new(),
                native_string_enabled: true,
                native_vec_enabled: true,
                string_capacity_observed: false,
            });
            let HostStrRegion::Partitioned(active) = region else {
                panic!("expected Partitioned HostUtf16 region for H1/H3 test");
            };
            assert!(
                active.host_items.contains(&jn_caller),
                "H1/H3: caller using HashMap<String, u32> + dead boxref stub must stay HostUtf16 despite unrelated Bytes OpaqueFromJs(String)"
            );
            assert!(
                !active.host_items.contains(&jn_snd),
                "H3 neg: OpaqueToJs(String) MUST remain coupled to Bytes OpaqueFromJs(String)"
            );

            // H1 fail-closed negative: conditional `boxval` marker MUST NOT be treated as unconditionally dead.
            let boxval_payload = HostPayload::Marker {
                section: s_boxval,
                def: def(150),
                helpers: Vec::new(),
            };
            assert!(
                !is_unconditionally_intercepted_host_payload(&boxval_payload, &shared),
                "H1 neg: conditional mires.host.boxval MUST fail closed"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "comprehensive positive and fail-closed negative unit tests for Wave 7B H8/H9/H10"
    )]
    fn wave7b_h8_h9_h10_host_str_unlocks_and_fail_closed_negatives() {
        use std::num::NonZeroU64;
        use std::sync::Arc;

        use mires_jir_ssa::repr::{BlockTarget, FuncBuilder, SwitchCase};
        use mires_object::jir::origin::{CallerLocation, OriginId, SourceFact};
        use mires_object::jir::semantic::{AbiSignature, DirectItemRef, Signature};
        use mires_object::jir::types::{
            AdtKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldIdx, FieldKey, IntFacts,
            IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary, PointerForm,
            SigAbi, SigDescriptor, StructCandidate, StructMeta, TransparentField, TypeDescriptor,
            VariantDescriptor,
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
        let t_unit = TypeId(1);
        let t_bool = TypeId(2);
        let t_u8 = TypeId(3);
        let t_u32 = TypeId(4);
        let t_char = TypeId(5);
        let t_never = TypeId(6);
        let t_str = TypeId(7);
        let t_ref_str = TypeId(8);
        let t_const_str = TypeId(9);
        let t_ref_ref_str = TypeId(10);
        let t_const_ref_str = TypeId(11);
        let t_const_unit = TypeId(12);
        let t_slice_u8 = TypeId(13);
        let t_ref_slice_u8 = TypeId(14);
        let t_const_slice_u8 = TypeId(15);
        let t_const_u8 = TypeId(16);
        let t_mut_u8 = TypeId(17);
        let t_string = TypeId(18);
        let t_catalog = TypeId(19);
        let t_maybe_catalog = TypeId(20);
        let t_const_catalog = TypeId(21);
        let t_mut_catalog = TypeId(22);
        let t_other_adt = TypeId(23);
        let t_mut_other = TypeId(24);
        let t_tuple_mut_u8 = TypeId(25);
        let t_align_enum = TypeId(26);
        let t_payload_enum = TypeId(27);
        let t_layout = TypeId(28);
        let t_dyn_fn = TypeId(29);
        let t_rc_inner_dyn = TypeId(30);
        let t_const_rc_dyn = TypeId(31);
        let t_mut_rc_dyn = TypeId(32);
        let t_rc_inner_slice = TypeId(33);
        let t_mut_rc_slice = TypeId(34);
        let t_arr_u8_16 = TypeId(35);
        let t_ref_arr_u8_16 = TypeId(36);
        let t_fndef_disp_core = TypeId(37);
        let t_fndef_disp_spoof = TypeId(38);
        let t_fnptr_disp = TypeId(39);
        let t_fnptr_erased = TypeId(40);
        let t_arg_type = TypeId(41);
        let t_argument = TypeId(42);
        let t_arr_arg_1 = TypeId(43);
        let t_ref_arr_arg_1 = TypeId(44);
        let t_arr_arg_2 = TypeId(45);
        let t_ref_arr_arg_2 = TypeId(46);
        let t_const_argument = TypeId(47);
        let t_arguments = TypeId(48);
        let t_searcher = TypeId(49);
        let t_mut_searcher = TypeId(50);

        let s_f0 = interns.intern_str("0");
        let s_f1 = interns.intern_str("1");
        let s_f2 = interns.intern_str("2");
        let s_string = interns.intern_str("String");
        let s_catalog = interns.intern_str("Catalog");
        let s_mu = interns.intern_str("MaybeUninit");
        let s_other = interns.intern_str("Other");
        let s_align = interns.intern_str("Alignment");
        let s_a1 = interns.intern_str("A1");
        let s_a4 = interns.intern_str("A4");
        let s_pay = interns.intern_str("PayloadEnum");
        let s_layout = interns.intern_str("Layout");
        let s_rc_dyn = interns.intern_str("RcInnerDyn");
        let s_rc_slice = interns.intern_str("RcInnerSlice");
        let s_arg_type = interns.intern_str("ArgumentType");
        let s_argument = interns.intern_str("Argument");
        let s_arguments = interns.intern_str("Arguments");
        let s_searcher = interns.intern_str("CharSearcher");
        let s_file_ascii = interns.intern_str("src/app.rs");
        let s_file_nonascii = interns.intern_str("src/café.rs");
        let fact_ascii = interns.intern_source_fact(SourceFact {
            file: s_file_ascii,
            line: 7,
            col: 1,
        });
        let fact_nonascii = interns.intern_source_fact(SourceFact {
            file: s_file_nonascii,
            line: 7,
            col: 1,
        });

        let s_panic_fmt = interns.intern_str("core$panicking$panic_fmt$h0123456789abcdef");
        let s_disp_core = interns.intern_str("core$fmt$impl_82_fmt$had4f12404cb275a9");
        let s_disp_spoof = interns.intern_str("evil$fmt$fake_disp$h0123456789abcdef");
        let s_rust_alloc = interns.intern_str("_RNvCs4s8WHiLhFPb_7___rustc12__rust_alloc");
        let s_rust_dealloc = interns.intern_str("_RNvCs4s8WHiLhFPb_7___rustc14__rust_dealloc");
        let s_copy = interns.intern_str("copy_nonoverlapping");
        let s_size_val = interns.intern_str("size_of_val");
        let s_find_char = interns.intern_str("core$str$bstr_find_char");

        let core_panic_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 910,
            },
            instantiation: 0,
        };
        let spoof_panic_id = ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 910,
            },
            instantiation: 0,
        };
        let core_disp_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 911,
            },
            instantiation: 0,
        };
        let spoof_disp_id = ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 911,
            },
            instantiation: 0,
        };

        interns.types.insert(TypeDescriptor {
            id: t_unit,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(t_unit),
        });
        interns.types.insert(TypeDescriptor {
            id: t_bool,
            name: None,
            kind: TypeKind::Bool,
            layout: sized(1, 1),
            js: JsFacts::plain(t_bool),
        });
        interns.types.insert(TypeDescriptor {
            id: t_u8,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: sized(1, 1),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W8,
                }),
                ..JsFacts::plain(t_u8)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: sized(4, 4),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(t_u32)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_char,
            name: None,
            kind: TypeKind::Char,
            layout: sized(4, 4),
            js: JsFacts::plain(t_char),
        });
        interns.types.insert(TypeDescriptor {
            id: t_never,
            name: None,
            kind: TypeKind::Never,
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(t_never),
        });
        interns.types.insert(TypeDescriptor {
            id: t_str,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(t_str),
        });
        interns.types.insert(TypeDescriptor {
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
        interns.types.insert(TypeDescriptor {
            id: t_const_str,
            name: None,
            kind: TypeKind::RawPointer {
                mutable: false,
                pointee: t_str,
            },
            layout: sized(8, 4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Str),
                ..JsFacts::plain(t_const_str)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_ref_str,
            name: None,
            kind: TypeKind::Reference {
                mutable: false,
                pointee: t_ref_str,
            },
            layout: sized(4, 4),
            js: JsFacts::plain(t_ref_ref_str),
        });
        interns.types.insert(TypeDescriptor {
            id: t_const_ref_str,
            name: None,
            kind: TypeKind::RawPointer {
                mutable: false,
                pointee: t_ref_str,
            },
            layout: sized(4, 4),
            js: JsFacts::plain(t_const_ref_str),
        });
        interns.types.insert(TypeDescriptor {
            id: t_const_unit,
            name: None,
            kind: TypeKind::RawPointer {
                mutable: false,
                pointee: t_unit,
            },
            layout: sized(4, 4),
            js: JsFacts::plain(t_const_unit),
        });
        interns.types.insert(TypeDescriptor {
            id: t_slice_u8,
            name: None,
            kind: TypeKind::Slice(t_u8),
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(t_slice_u8),
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_slice_u8,
            name: None,
            kind: TypeKind::Reference {
                mutable: false,
                pointee: t_slice_u8,
            },
            layout: sized(8, 4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::FatSlice),
                ..JsFacts::plain(t_ref_slice_u8)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_const_slice_u8,
            name: None,
            kind: TypeKind::RawPointer {
                mutable: false,
                pointee: t_slice_u8,
            },
            layout: sized(8, 4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::FatSlice),
                ..JsFacts::plain(t_const_slice_u8)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_const_u8,
            name: None,
            kind: TypeKind::RawPointer {
                mutable: false,
                pointee: t_u8,
            },
            layout: sized(4, 4),
            js: JsFacts::plain(t_const_u8),
        });
        interns.types.insert(TypeDescriptor {
            id: t_mut_u8,
            name: None,
            kind: TypeKind::RawPointer {
                mutable: true,
                pointee: t_u8,
            },
            layout: sized(4, 4),
            js: JsFacts::plain(t_mut_u8),
        });
        interns.types.insert(TypeDescriptor {
            id: t_string,
            name: Some(s_string),
            kind: TypeKind::Adt {
                def: def(1),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_string,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::String,
                        ..StructMeta::default()
                    },
                },
            },
            layout: sized(12, 4),
            js: JsFacts::plain(t_string),
        });
        interns.types.insert(TypeDescriptor {
            id: t_catalog,
            name: Some(s_catalog),
            kind: TypeKind::Adt {
                def: def(2),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_catalog,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: t_string,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(12, 4),
            js: JsFacts::plain(t_catalog),
        });
        interns.types.insert(TypeDescriptor {
            id: t_maybe_catalog,
            name: Some(s_mu),
            kind: TypeKind::Adt {
                def: def(3),
                args: vec![t_catalog],
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Union {
                    name: s_mu,
                    opaque: false,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: t_unit,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_f1),
                            ty: t_catalog,
                            offset: 0,
                        },
                    ]),
                },
            },
            layout: sized(12, 4),
            js: JsFacts {
                peeled: t_catalog,
                transparent: Some(TransparentField {
                    field: FieldIdx(1),
                    ty: t_catalog,
                }),
                crosses_transparent_union: true,
                ..JsFacts::plain(t_maybe_catalog)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_const_catalog,
            name: None,
            kind: TypeKind::RawPointer {
                mutable: false,
                pointee: t_catalog,
            },
            layout: sized(4, 4),
            js: JsFacts::plain(t_const_catalog),
        });
        interns.types.insert(TypeDescriptor {
            id: t_mut_catalog,
            name: None,
            kind: TypeKind::RawPointer {
                mutable: true,
                pointee: t_catalog,
            },
            layout: sized(4, 4),
            js: JsFacts::plain(t_mut_catalog),
        });
        interns.types.insert(TypeDescriptor {
            id: t_other_adt,
            name: Some(s_other),
            kind: TypeKind::Adt {
                def: def(4),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_other,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: t_u32,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(12, 4),
            js: JsFacts::plain(t_other_adt),
        });
        interns.types.insert(TypeDescriptor {
            id: t_mut_other,
            name: None,
            kind: TypeKind::RawPointer {
                mutable: true,
                pointee: t_other_adt,
            },
            layout: sized(4, 4),
            js: JsFacts::plain(t_mut_other),
        });
        interns.types.insert(TypeDescriptor {
            id: t_tuple_mut_u8,
            name: None,
            kind: TypeKind::Tuple(vec![t_mut_u8]),
            layout: sized(4, 4),
            js: JsFacts::plain(t_tuple_mut_u8),
        });
        interns.types.insert(TypeDescriptor {
            id: t_align_enum,
            name: Some(s_align),
            kind: TypeKind::Adt {
                def: def(5),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_a1,
                            logical_discr: 1,
                            fields: IndexVec::new(),
                        },
                        VariantDescriptor {
                            name: s_a4,
                            logical_discr: 4,
                            fields: IndexVec::new(),
                        },
                    ]),
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: sized(4, 4),
            js: JsFacts::plain(t_align_enum),
        });
        interns.types.insert(TypeDescriptor {
            id: t_payload_enum,
            name: Some(s_pay),
            kind: TypeKind::Adt {
                def: def(6),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![VariantDescriptor {
                        name: s_a1,
                        logical_discr: 0,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: t_u32,
                            offset: 0,
                        }]),
                    }]),
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: sized(4, 4),
            js: JsFacts::plain(t_payload_enum),
        });
        interns.types.insert(TypeDescriptor {
            id: t_layout,
            name: Some(s_layout),
            kind: TypeKind::Adt {
                def: def(7),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_layout,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: t_u32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_f1),
                            ty: t_align_enum,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(8, 4),
            js: JsFacts::plain(t_layout),
        });
        interns.types.insert(TypeDescriptor {
            id: t_dyn_fn,
            name: None,
            kind: TypeKind::Dynamic {
                principal: Some(def(99)),
                auto: Vec::new(),
            },
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(t_dyn_fn),
        });
        interns.types.insert(TypeDescriptor {
            id: t_rc_inner_dyn,
            name: Some(s_rc_dyn),
            kind: TypeKind::Adt {
                def: def(8),
                args: vec![t_dyn_fn],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc_dyn,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: t_u32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_f1),
                            ty: t_dyn_fn,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::unsized_layout(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::UnsizedTail(TransparentField {
                    field: FieldIdx(1),
                    ty: t_dyn_fn,
                }),
                ..JsFacts::plain(t_rc_inner_dyn)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_const_rc_dyn,
            name: None,
            kind: TypeKind::RawPointer {
                mutable: false,
                pointee: t_rc_inner_dyn,
            },
            layout: sized(8, 4),
            js: JsFacts::plain(t_const_rc_dyn),
        });
        interns.types.insert(TypeDescriptor {
            id: t_mut_rc_dyn,
            name: None,
            kind: TypeKind::RawPointer {
                mutable: true,
                pointee: t_rc_inner_dyn,
            },
            layout: sized(8, 4),
            js: JsFacts::plain(t_mut_rc_dyn),
        });
        interns.types.insert(TypeDescriptor {
            id: t_rc_inner_slice,
            name: Some(s_rc_slice),
            kind: TypeKind::Adt {
                def: def(9),
                args: vec![t_slice_u8],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc_slice,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: t_u32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_f1),
                            ty: t_slice_u8,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::unsized_layout(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::UnsizedTail(TransparentField {
                    field: FieldIdx(1),
                    ty: t_slice_u8,
                }),
                ..JsFacts::plain(t_rc_inner_slice)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_mut_rc_slice,
            name: None,
            kind: TypeKind::RawPointer {
                mutable: true,
                pointee: t_rc_inner_slice,
            },
            layout: sized(8, 4),
            js: JsFacts::plain(t_mut_rc_slice),
        });
        interns.types.insert(TypeDescriptor {
            id: t_arr_u8_16,
            name: None,
            kind: TypeKind::Array {
                element: t_u8,
                length: 16,
            },
            layout: sized(16, 1),
            js: JsFacts::plain(t_arr_u8_16),
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_arr_u8_16,
            name: None,
            kind: TypeKind::Reference {
                mutable: false,
                pointee: t_arr_u8_16,
            },
            layout: sized(4, 4),
            js: JsFacts::plain(t_ref_arr_u8_16),
        });
        let sig_disp = interns.intern_sig(SigDescriptor {
            inputs: vec![t_ref_ref_str],
            output: t_bool,
            abi: SigAbi::Rust,
            track_caller: false,
            unwind: false,
        });
        let sig_erased = interns.intern_sig(SigDescriptor {
            inputs: vec![t_const_unit],
            output: t_bool,
            abi: SigAbi::Rust,
            track_caller: false,
            unwind: false,
        });
        interns.types.insert(TypeDescriptor {
            id: t_fndef_disp_core,
            name: None,
            kind: TypeKind::FnDef {
                def: core_disp_id.definition,
                sig: sig_disp,
                instance: Some(DirectItemRef {
                    item: core_disp_id,
                    link_name: s_disp_core,
                }),
            },
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(t_fndef_disp_core),
        });
        interns.types.insert(TypeDescriptor {
            id: t_fndef_disp_spoof,
            name: None,
            kind: TypeKind::FnDef {
                def: spoof_disp_id.definition,
                sig: sig_disp,
                instance: Some(DirectItemRef {
                    item: spoof_disp_id,
                    link_name: s_disp_spoof,
                }),
            },
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(t_fndef_disp_spoof),
        });
        interns.types.insert(TypeDescriptor {
            id: t_fnptr_disp,
            name: None,
            kind: TypeKind::FnPtr { sig: sig_disp },
            layout: sized(4, 4),
            js: JsFacts::plain(t_fnptr_disp),
        });
        interns.types.insert(TypeDescriptor {
            id: t_fnptr_erased,
            name: None,
            kind: TypeKind::FnPtr { sig: sig_erased },
            layout: sized(4, 4),
            js: JsFacts::plain(t_fnptr_erased),
        });
        interns.types.insert(TypeDescriptor {
            id: t_arg_type,
            name: Some(s_arg_type),
            kind: TypeKind::Adt {
                def: def(10),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_arg_type,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: t_const_unit,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_f1),
                            ty: t_fnptr_erased,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(8, 4),
            js: JsFacts::plain(t_arg_type),
        });
        interns.types.insert(TypeDescriptor {
            id: t_argument,
            name: Some(s_argument),
            kind: TypeKind::Adt {
                def: def(11),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_argument,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: t_arg_type,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(8, 4),
            js: JsFacts::plain(t_argument),
        });
        interns.types.insert(TypeDescriptor {
            id: t_arr_arg_1,
            name: None,
            kind: TypeKind::Array {
                element: t_argument,
                length: 1,
            },
            layout: sized(8, 4),
            js: JsFacts::plain(t_arr_arg_1),
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_arr_arg_1,
            name: None,
            kind: TypeKind::Reference {
                mutable: false,
                pointee: t_arr_arg_1,
            },
            layout: sized(4, 4),
            js: JsFacts::plain(t_ref_arr_arg_1),
        });
        interns.types.insert(TypeDescriptor {
            id: t_arr_arg_2,
            name: None,
            kind: TypeKind::Array {
                element: t_argument,
                length: 2,
            },
            layout: sized(16, 4),
            js: JsFacts::plain(t_arr_arg_2),
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_arr_arg_2,
            name: None,
            kind: TypeKind::Reference {
                mutable: false,
                pointee: t_arr_arg_2,
            },
            layout: sized(4, 4),
            js: JsFacts::plain(t_ref_arr_arg_2),
        });
        interns.types.insert(TypeDescriptor {
            id: t_const_argument,
            name: None,
            kind: TypeKind::RawPointer {
                mutable: false,
                pointee: t_argument,
            },
            layout: sized(4, 4),
            js: JsFacts::plain(t_const_argument),
        });
        interns.types.insert(TypeDescriptor {
            id: t_arguments,
            name: Some(s_arguments),
            kind: TypeKind::Adt {
                def: def(12),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_arguments,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: t_const_u8,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_f1),
                            ty: t_const_argument,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(8, 4),
            js: JsFacts::plain(t_arguments),
        });
        interns.types.insert(TypeDescriptor {
            id: t_searcher,
            name: Some(s_searcher),
            kind: TypeKind::Adt {
                def: def(13),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_searcher,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: t_ref_str,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_f1),
                            ty: t_u32,
                            offset: 8,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_f2),
                            ty: t_u32,
                            offset: 12,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(16, 4),
            js: JsFacts::plain(t_searcher),
        });
        interns.types.insert(TypeDescriptor {
            id: t_mut_searcher,
            name: None,
            kind: TypeKind::Reference {
                mutable: true,
                pointee: t_searcher,
            },
            layout: sized(4, 4),
            js: JsFacts::plain(t_mut_searcher),
        });

        let mut item_index = ItemIndex::new();
        item_index.insert(
            core_panic_id,
            crate::lower::js::host::ItemEntry {
                name: "core$panicking$panic_fmt$h0123456789abcdef".to_owned(),
                params: Some(1),
                caller_location: true,
                caller_location_def: None,
                is_core: true,
                is_zst_closure_receiver: false,
                standard: None,
                arguments: vec![t_arguments],
                result: Some(t_never),
            },
        );
        item_index.insert(
            spoof_panic_id,
            crate::lower::js::host::ItemEntry {
                name: "core$panicking$panic_fmt$h0123456789abcdef".to_owned(),
                params: Some(1),
                caller_location: true,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
                arguments: vec![t_arguments],
                result: Some(t_never),
            },
        );
        item_index.insert(
            core_disp_id,
            crate::lower::js::host::ItemEntry {
                name: "core$fmt$impl_82_fmt$had4f12404cb275a9".to_owned(),
                params: Some(1),
                caller_location: false,
                caller_location_def: None,
                is_core: true,
                is_zst_closure_receiver: false,
                standard: None,
                arguments: vec![t_ref_ref_str],
                result: Some(t_bool),
            },
        );
        item_index.insert(
            spoof_disp_id,
            crate::lower::js::host::ItemEntry {
                name: "evil$fmt$fake_disp$h0123456789abcdef".to_owned(),
                params: Some(1),
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
                arguments: vec![t_ref_ref_str],
                result: Some(t_bool),
            },
        );

        let shared = Arc::new(interns);
        let run_export = |name: &str, f: &Func| -> HostStrRegion {
            let mut table = BTreeMap::new();
            let mut funcs = BTreeMap::new();
            let jn = JsName::from(name);
            table.insert(
                jn.clone(),
                mk_test_str_link_item(name, f.item, f.sig.clone(), &shared, true),
            );
            funcs.insert(jn, Ok(f));
            compute_host_str_region(HostStrRegionInput {
                table: &table,
                funcs: &funcs,
                repr_bodies: &BTreeMap::new(),
                item_index: &item_index,
                drop_glue: &DropGlueIndex::new(),
                native_string_enabled: true,
                native_vec_enabled: true,
                string_capacity_observed: false,
            })
        };
        let is_in_host = |name: &str, region: &HostStrRegion| match region {
            HostStrRegion::WholeProgram => true,
            HostStrRegion::Partitioned(p) => p.host_items.contains(&JsName::from(name)),
            HostStrRegion::Disabled => false,
        };

        // --- H8a: Same-peeled by-value MaybeUninit<Catalog> -> Catalog ---
        assert!(
            !cast_requires_bytes(
                &shared.types,
                CastKind::Transmute,
                t_maybe_catalog,
                t_catalog
            ),
            "H8a: by-value MaybeUninit<Catalog> -> Catalog must stay HostUtf16"
        );
        assert!(
            cast_requires_bytes(
                &shared.types,
                CastKind::Transmute,
                t_maybe_catalog,
                t_other_adt
            ),
            "H8a neg: cross-type MaybeUninit<Catalog> -> Other MUST fail closed"
        );

        // --- H8b: SSA block-param (phi) fresh alloc + 1-tuple wrapper vs entry param ---
        {
            let mut b = FuncBuilder::new(
                item(200),
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_bool, t_u32],
                    result: t_mut_catalog,
                },
            );
            let e = FuncBuilder::ENTRY;
            let cond = b.param(t_bool, OriginId(0));
            let sz = b.param(t_u32, OriginId(0));
            let bb_a = b.block();
            let bb_b = b.block();
            let bb_join = b.block();
            let phi_ptr = b.block_param(bb_join, t_mut_u8, OriginId(0));
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: t_bool,
                    cases: vec![SwitchCase::bare(1, bb_a)],
                    default: BlockTarget::bare(bb_b),
                },
            );
            let p1 = b.op(
                bb_a,
                OpKind::Call {
                    callee: RCallee::Foreign {
                        definition: def(800),
                        symbol: s_rust_alloc,
                    },
                    args: vec![sz],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_mut_u8,
                OriginId(0),
            );
            b.terminate(bb_a, RTerm::Goto(BlockTarget::new(bb_join, vec![p1])));
            let p2 = b.op(
                bb_b,
                OpKind::Call {
                    callee: RCallee::Foreign {
                        definition: def(800),
                        symbol: s_rust_alloc,
                    },
                    args: vec![sz],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_mut_u8,
                OriginId(0),
            );
            let tup = b.op(
                bb_b,
                OpKind::Aggregate {
                    ty: t_tuple_mut_u8,
                    variant: 0,
                    active_field: None,
                    fields: vec![p2],
                },
                t_tuple_mut_u8,
                OriginId(0),
            );
            let p2_unw = b.op(
                bb_b,
                OpKind::Field {
                    base: tup,
                    variant: None,
                    field: 0,
                },
                t_mut_u8,
                OriginId(0),
            );
            b.terminate(bb_b, RTerm::Goto(BlockTarget::new(bb_join, vec![p2_unw])));
            let typed_ptr = b.op(
                bb_join,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: phi_ptr,
                    from: t_mut_u8,
                    to: t_mut_catalog,
                },
                t_mut_catalog,
                OriginId(0),
            );
            b.terminate(bb_join, RTerm::Return(Some(typed_ptr)));
            let f_phi_alloc = b.finish();
            assert!(
                is_in_host("h8b_phi_alloc", &run_export("h8b_phi_alloc", &f_phi_alloc)),
                "H8b: fresh alloc merged via SSA block param and 1-tuple wrapper must stay HostUtf16"
            );

            // Fail-closed negative: entry-block `*mut u8` param cast to `*mut Catalog`.
            let mut bn = FuncBuilder::new(
                item(201),
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_mut_u8],
                    result: t_mut_catalog,
                },
            );
            let ne = FuncBuilder::ENTRY;
            let raw = bn.param(t_mut_u8, OriginId(0));
            let bad = bn.op(
                ne,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: raw,
                    from: t_mut_u8,
                    to: t_mut_catalog,
                },
                t_mut_catalog,
                OriginId(0),
            );
            bn.terminate(ne, RTerm::Return(Some(bad)));
            assert!(
                matches!(
                    run_export("h8b_entry_param_neg", &bn.finish()),
                    HostStrRegion::Disabled
                ),
                "H8b neg: entry-block *mut u8 -> *mut Catalog MUST fail closed"
            );
        }

        // --- H8c: Erased allocator ptr (Goto phi, mangled __rust_dealloc, u32::MAX sentinel,
        //          RcInner<dyn>, round-trip, paired copy_nonoverlapping::<u8>) + negatives ---
        {
            // Positive 1: Goto phi -> mangled __rust_dealloc + u32::MAX sentinel + unsized RcInner<dyn>.
            let mut b = FuncBuilder::new(
                item(210),
                Signature {
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_mut_rc_dyn, t_mut_catalog, t_ref_str],
                    result: t_ref_str,
                },
            );
            let e = FuncBuilder::ENTRY;
            let p_dyn = b.param(t_mut_rc_dyn, OriginId(0));
            let p_cat = b.param(t_mut_catalog, OriginId(0));
            let p_s = b.param(t_ref_str, OriginId(0));
            let bb_dealloc = b.block();
            let bb_done = b.block();
            let phi_u8 = b.block_param(bb_dealloc, t_mut_u8, OriginId(0));

            let dyn_u8 = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: p_dyn,
                    from: t_mut_rc_dyn,
                    to: t_mut_u8,
                },
                t_mut_u8,
                OriginId(0),
            );
            let dyn_unit = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: p_dyn,
                    from: t_mut_rc_dyn,
                    to: t_const_unit,
                },
                t_const_unit,
                OriginId(0),
            );
            let addr = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: dyn_unit,
                    from: t_const_unit,
                    to: t_u32,
                },
                t_u32,
                OriginId(0),
            );
            // Local `*mut Catalog -> *mut u8 -> *mut Catalog` round-trip.
            let cat_u8 = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: p_cat,
                    from: t_mut_catalog,
                    to: t_mut_u8,
                },
                t_mut_u8,
                OriginId(0),
            );
            let _cat_back = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: cat_u8,
                    from: t_mut_u8,
                    to: t_mut_catalog,
                },
                t_mut_catalog,
                OriginId(0),
            );
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: addr,
                    scrut_ty: t_u32,
                    cases: vec![SwitchCase::bare(u128::from(u32::MAX), bb_done)],
                    default: BlockTarget::new(bb_dealloc, vec![dyn_u8]),
                },
            );
            b.effect(
                bb_dealloc,
                OpKind::Call {
                    callee: RCallee::Foreign {
                        definition: def(801),
                        symbol: s_rust_dealloc,
                    },
                    args: vec![phi_u8],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                OriginId(0),
            );
            b.terminate(bb_dealloc, RTerm::Goto(BlockTarget::bare(bb_done)));
            b.terminate(bb_done, RTerm::Return(Some(p_s)));
            let f_h8c = b.finish();
            assert!(
                is_in_host("h8c_erased_ok", &run_export("h8c_erased_ok", &f_h8c)),
                "H8c: RcInner<dyn> dealloc via Goto phi + u32::MAX sentinel + round-trip must stay HostUtf16"
            );

            // Positive 2: Paired single-use copy_nonoverlapping::<u8>(*const Catalog -> *const u8, *mut Catalog -> *mut u8, size_of_val(Catalog)).
            let mut bc = FuncBuilder::new(
                item(211),
                Signature {
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_const_catalog, t_mut_catalog, t_ref_str],
                    result: t_ref_str,
                },
            );
            let ce = FuncBuilder::ENTRY;
            let c_src = bc.param(t_const_catalog, OriginId(0));
            let c_dst = bc.param(t_mut_catalog, OriginId(0));
            let c_s = bc.param(t_ref_str, OriginId(0));
            let c_src_u8 = bc.op(
                ce,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: c_src,
                    from: t_const_catalog,
                    to: t_const_u8,
                },
                t_const_u8,
                OriginId(0),
            );
            let c_dst_u8 = bc.op(
                ce,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: c_dst,
                    from: t_mut_catalog,
                    to: t_mut_u8,
                },
                t_mut_u8,
                OriginId(0),
            );
            let c_sz = bc.op(
                ce,
                OpKind::Intrinsic {
                    name: s_size_val,
                    types: vec![t_catalog],
                    args: vec![c_src],
                    fallback: None,
                    track_caller: CallerLocation::None,
                },
                t_u32,
                OriginId(0),
            );
            bc.effect(
                ce,
                OpKind::Intrinsic {
                    name: s_copy,
                    types: vec![t_u8],
                    args: vec![c_src_u8, c_dst_u8, c_sz],
                    fallback: None,
                    track_caller: CallerLocation::None,
                },
                OriginId(0),
            );
            bc.terminate(ce, RTerm::Return(Some(c_s)));
            let f_copy_ok = bc.finish();
            assert!(
                is_in_host("h8c_byte_copy_ok", &run_export("h8c_byte_copy_ok", &f_copy_ok)),
                "H8c: paired copy_nonoverlapping::<u8> of same-typed Catalog with size_of_val(Catalog) must stay HostUtf16"
            );

            // Fail-closed negative 1: mismatched dst type (`*const Catalog` -> `*mut Other`).
            let mut bcn = FuncBuilder::new(
                item(212),
                Signature {
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_const_catalog, t_mut_other, t_ref_str],
                    result: t_ref_str,
                },
            );
            let cne = FuncBuilder::ENTRY;
            let ns = bcn.param(t_const_catalog, OriginId(0));
            let nd = bcn.param(t_mut_other, OriginId(0));
            let nstr = bcn.param(t_ref_str, OriginId(0));
            let ns_u8 = bcn.op(
                cne,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ns,
                    from: t_const_catalog,
                    to: t_const_u8,
                },
                t_const_u8,
                OriginId(0),
            );
            let nd_u8 = bcn.op(
                cne,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: nd,
                    from: t_mut_other,
                    to: t_mut_u8,
                },
                t_mut_u8,
                OriginId(0),
            );
            let nsz = bcn.op(
                cne,
                OpKind::Intrinsic {
                    name: s_size_val,
                    types: vec![t_catalog],
                    args: vec![ns],
                    fallback: None,
                    track_caller: CallerLocation::None,
                },
                t_u32,
                OriginId(0),
            );
            bcn.effect(
                cne,
                OpKind::Intrinsic {
                    name: s_copy,
                    types: vec![t_u8],
                    args: vec![ns_u8, nd_u8, nsz],
                    fallback: None,
                    track_caller: CallerLocation::None,
                },
                OriginId(0),
            );
            bcn.terminate(cne, RTerm::Return(Some(nstr)));
            assert!(
                matches!(
                    run_export("h8c_byte_copy_mismatch_neg", &bcn.finish()),
                    HostStrRegion::Disabled
                ),
                "H8c neg: mismatched-type copy_nonoverlapping::<u8> MUST fail closed"
            );

            // Fail-closed negative 2: unsized `[u8]`-tailed struct `RcInner<[u8]>` MUST fail closed.
            let mut bsn = FuncBuilder::new(
                item(213),
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_mut_rc_slice, t_ref_str],
                    result: t_ref_str,
                },
            );
            let sne = FuncBuilder::ENTRY;
            let p_sl = bsn.param(t_mut_rc_slice, OriginId(0));
            let p_s2 = bsn.param(t_ref_str, OriginId(0));
            let sl_u8 = bsn.op(
                sne,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: p_sl,
                    from: t_mut_rc_slice,
                    to: t_mut_u8,
                },
                t_mut_u8,
                OriginId(0),
            );
            bsn.effect(
                sne,
                OpKind::Call {
                    callee: RCallee::Foreign {
                        definition: def(801),
                        symbol: s_rust_dealloc,
                    },
                    args: vec![sl_u8],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                OriginId(0),
            );
            bsn.terminate(sne, RTerm::Return(Some(p_s2)));
            assert!(
                !is_sized_or_dyn_tailed(&shared.types, t_rc_inner_slice),
                "H8c neg: slice-tailed unsized ADT MUST NOT pass is_sized_or_dyn_tailed"
            );
        }

        // --- H8d: Fieldless enum Alignment -> *mut Catalog vs payload enum negative ---
        {
            let mut b = FuncBuilder::new(
                item(220),
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_layout],
                    result: t_mut_catalog,
                },
            );
            let e = FuncBuilder::ENTRY;
            let lay = b.param(t_layout, OriginId(0));
            let al = b.op(
                e,
                OpKind::Field {
                    base: lay,
                    variant: None,
                    field: 1,
                },
                t_align_enum,
                OriginId(0),
            );
            let dangling = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: al,
                    from: t_align_enum,
                    to: t_mut_catalog,
                },
                t_mut_catalog,
                OriginId(0),
            );
            b.terminate(e, RTerm::Return(Some(dangling)));
            assert!(
                is_in_host("h8d_align_ok", &run_export("h8d_align_ok", &b.finish())),
                "H8d: fieldless Alignment enum -> *mut Catalog must stay HostUtf16"
            );

            let mut bn = FuncBuilder::new(
                item(221),
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_payload_enum],
                    result: t_mut_catalog,
                },
            );
            let ne = FuncBuilder::ENTRY;
            let pay = bn.param(t_payload_enum, OriginId(0));
            let bad = bn.op(
                ne,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: pay,
                    from: t_payload_enum,
                    to: t_mut_catalog,
                },
                t_mut_catalog,
                OriginId(0),
            );
            bn.terminate(ne, RTerm::Return(Some(bad)));
            assert!(
                matches!(
                    run_export("h8d_payload_neg", &bn.finish()),
                    HostStrRegion::Disabled
                ),
                "H8d neg: payload enum -> *mut Catalog MUST fail closed"
            );
        }

        // --- H9: Diverging formatted `&str` `core::panicking::panic_fmt` + fail-closed negatives ---
        let mk_fmt_panic = |diverging: bool,
                            panic_cid: ItemId,
                            fndef_ty: TypeId,
                            loc: CallerLocation,
                            dup_placeholder: bool,
                            boxed_cell: bool,
                            escape_cell_load: bool|
         -> Func {
            let mut b = FuncBuilder::new(
                item(230),
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        caller_location: matches!(loc, CallerLocation::Forward),
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_bool, t_ref_str],
                    result: t_ref_str,
                },
            );
            let e = FuncBuilder::ENTRY;
            let cond = b.param(t_bool, OriginId(0));
            let op_str = b.param(t_ref_str, OriginId(0));
            let bb_ok = b.block();
            let bb_panic = b.block();
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: t_bool,
                    cases: vec![SwitchCase::bare(1, bb_ok)],
                    default: BlockTarget::bare(bb_panic),
                },
            );
            b.terminate(bb_ok, RTerm::Return(Some(op_str)));

            let cell = b.cell(t_ref_str, boxed_cell, OriginId(0));
            b.effect(bb_panic, OpKind::CellAlloc(cell), OriginId(0));
            b.effect(bb_panic, OpKind::CellStore { cell, v: op_str }, OriginId(0));
            if escape_cell_load {
                let _leaked = b.op(bb_panic, OpKind::CellLoad(cell), t_ref_str, OriginId(0));
            }
            let mk_arg_elem = |b: &mut FuncBuilder| -> ValueId {
                let ref_cell = b.op(
                    bb_panic,
                    OpKind::BorrowView {
                        root: Root::Cell(cell),
                        path: Vec::new(),
                        mutable: false,
                    },
                    t_ref_ref_str,
                    OriginId(0),
                );
                let raw_cell = b.op(
                    bb_panic,
                    OpKind::RawView {
                        root: Root::Value(ref_cell),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                    t_const_ref_str,
                    OriginId(0),
                );
                let erased_val = b.op(
                    bb_panic,
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: raw_cell,
                        from: t_const_ref_str,
                        to: t_const_unit,
                    },
                    t_const_unit,
                    OriginId(0),
                );
                let fd = b.op(
                    bb_panic,
                    OpKind::Const(ConstTree::Unit),
                    fndef_ty,
                    OriginId(0),
                );
                let fp = b.op(
                    bb_panic,
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: fd,
                        from: fndef_ty,
                        to: t_fnptr_disp,
                    },
                    t_fnptr_disp,
                    OriginId(0),
                );
                let fp_erased = b.op(
                    bb_panic,
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: fp,
                        from: t_fnptr_disp,
                        to: t_fnptr_erased,
                    },
                    t_fnptr_erased,
                    OriginId(0),
                );
                let arg_ty_v = b.op(
                    bb_panic,
                    OpKind::Aggregate {
                        ty: t_arg_type,
                        variant: 0,
                        active_field: None,
                        fields: vec![erased_val, fp_erased],
                    },
                    t_arg_type,
                    OriginId(0),
                );
                b.op(
                    bb_panic,
                    OpKind::Aggregate {
                        ty: t_argument,
                        variant: 0,
                        active_field: None,
                        fields: vec![arg_ty_v],
                    },
                    t_argument,
                    OriginId(0),
                )
            };
            let (arr_ty, ref_arr_ty, elems) = if dup_placeholder {
                let a0 = mk_arg_elem(&mut b);
                let a1 = mk_arg_elem(&mut b);
                (t_arr_arg_2, t_ref_arr_arg_2, vec![a0, a1])
            } else {
                let a0 = mk_arg_elem(&mut b);
                (t_arr_arg_1, t_ref_arr_arg_1, vec![a0])
            };
            let arr_v = b.op(
                bb_panic,
                OpKind::Aggregate {
                    ty: arr_ty,
                    variant: 0,
                    active_field: None,
                    fields: elems,
                },
                arr_ty,
                OriginId(0),
            );
            let ref_arr = b.op(
                bb_panic,
                OpKind::BorrowView {
                    root: Root::Value(arr_v),
                    path: Vec::new(),
                    mutable: false,
                },
                ref_arr_ty,
                OriginId(0),
            );
            let tmpl_const = b.op(
                bb_panic,
                OpKind::Const(ConstTree::Reference(Box::new(ConstTree::Aggregate(vec![
                        ConstTree::Scalar {
                            bits: 65,
                            width: IntWidth::W8,
                        };
                        16
                    ])))),
                t_ref_arr_u8_16,
                OriginId(0),
            );
            let tmpl_ptr = b.op(
                bb_panic,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: tmpl_const,
                    from: t_ref_arr_u8_16,
                    to: t_const_u8,
                },
                t_const_u8,
                OriginId(0),
            );
            let args_ptr = b.op(
                bb_panic,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: ref_arr,
                    from: ref_arr_ty,
                    to: t_const_argument,
                },
                t_const_argument,
                OriginId(0),
            );
            let fmt_args = b.op(
                bb_panic,
                OpKind::Aggregate {
                    ty: t_arguments,
                    variant: 0,
                    active_field: None,
                    fields: vec![tmpl_ptr, args_ptr],
                },
                t_arguments,
                OriginId(0),
            );
            b.effect(
                bb_panic,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: panic_cid,
                        link_name: s_panic_fmt,
                    },
                    args: vec![fmt_args],
                    semantic: CallSemantic::Ordinary,
                    track_caller: loc,
                },
                OriginId(0),
            );
            if diverging {
                b.terminate(bb_panic, RTerm::Unreachable);
            } else {
                b.terminate(bb_panic, RTerm::Return(Some(op_str)));
            }
            b.finish()
        };

        {
            let f_ok = mk_fmt_panic(
                true,
                core_panic_id,
                t_fndef_disp_core,
                CallerLocation::Site(fact_ascii),
                true,
                true,
                false,
            );
            // Verify the formatter is explicitly seeded into `bytes_items` even if it were otherwise clean!
            let mut b_disp = FuncBuilder::new(
                core_disp_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_ref_ref_str],
                    result: t_bool,
                },
            );
            let de = FuncBuilder::ENTRY;
            let _dp = b_disp.param(t_ref_ref_str, OriginId(0));
            let dtrue = b_disp.op(
                de,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W8,
                }),
                t_bool,
                OriginId(0),
            );
            b_disp.terminate(de, RTerm::Return(Some(dtrue)));
            let f_disp = b_disp.finish();

            let mut table = BTreeMap::new();
            let mut funcs = BTreeMap::new();
            let jn_ok = JsName::from("h9_fmt_panic_ok");
            let jn_disp = JsName::from("core$fmt$impl_82_fmt$had4f12404cb275a9");
            table.insert(
                jn_ok.clone(),
                mk_test_str_link_item(
                    "h9_fmt_panic_ok",
                    f_ok.item,
                    f_ok.sig.clone(),
                    &shared,
                    true,
                ),
            );
            table.insert(
                jn_disp.clone(),
                mk_test_str_link_item(
                    "core$fmt$impl_82_fmt$had4f12404cb275a9",
                    f_disp.item,
                    f_disp.sig.clone(),
                    &shared,
                    false,
                ),
            );
            funcs.insert(jn_ok.clone(), Ok(&f_ok));
            funcs.insert(jn_disp.clone(), Ok(&f_disp));
            let region = compute_host_str_region(HostStrRegionInput {
                table: &table,
                funcs: &funcs,
                repr_bodies: &BTreeMap::new(),
                item_index: &item_index,
                drop_glue: &DropGlueIndex::new(),
                native_string_enabled: true,
                native_vec_enabled: true,
                string_capacity_observed: false,
            });
            let HostStrRegion::Partitioned(active) = region else {
                panic!("H9: expected Partitioned region with caller in HostUtf16 and formatter seeded in Bytes");
            };
            assert!(
                active.host_items.contains(&jn_ok),
                "H9: diverging formatted &str panic_fmt caller must stay HostUtf16"
            );
            assert!(
                !active.host_items.contains(&jn_disp),
                "H9: referenced core Display::fmt formatter MUST be seeded into Bytes"
            );
            let panic_call = f_ok.blocks[RBlockId::new(2)]
                .all_ops()
                .next_back()
                .expect("panic call");
            let matched_cells =
                match_host_div_panic_fmt_for_call(&f_ok, &shared, Some(&item_index), panic_call)
                    .expect("H9: call matcher must match duplicate-placeholder panic_fmt");
            assert_eq!(
                matched_cells.len(),
                1,
                "H9: duplicate placeholders referencing same CellId must deduplicate to 1 cell"
            );

            // Fail-closed negatives:
            for (label, f_neg) in [
                (
                    "non-diverging block",
                    mk_fmt_panic(
                        false,
                        core_panic_id,
                        t_fndef_disp_core,
                        CallerLocation::NotTracked,
                        false,
                        true,
                        false,
                    ),
                ),
                (
                    "spoofed non-core panic_fmt",
                    mk_fmt_panic(
                        true,
                        spoof_panic_id,
                        t_fndef_disp_core,
                        CallerLocation::NotTracked,
                        false,
                        true,
                        false,
                    ),
                ),
                (
                    "spoofed non-core formatter",
                    mk_fmt_panic(
                        true,
                        core_panic_id,
                        t_fndef_disp_spoof,
                        CallerLocation::NotTracked,
                        false,
                        true,
                        false,
                    ),
                ),
                (
                    "unboxed cell",
                    mk_fmt_panic(
                        true,
                        core_panic_id,
                        t_fndef_disp_core,
                        CallerLocation::NotTracked,
                        false,
                        false,
                        false,
                    ),
                ),
                (
                    "loaded cell",
                    mk_fmt_panic(
                        true,
                        core_panic_id,
                        t_fndef_disp_core,
                        CallerLocation::NotTracked,
                        false,
                        true,
                        true,
                    ),
                ),
                (
                    "non-ASCII site location",
                    mk_fmt_panic(
                        true,
                        core_panic_id,
                        t_fndef_disp_core,
                        CallerLocation::Site(fact_nonascii),
                        false,
                        true,
                        false,
                    ),
                ),
                (
                    "forwarded CallerLocation",
                    mk_fmt_panic(
                        true,
                        core_panic_id,
                        t_fndef_disp_core,
                        CallerLocation::Forward,
                        false,
                        true,
                        false,
                    ),
                ),
            ] {
                assert!(
                    matches!(run_export("h9_neg", &f_neg), HostStrRegion::Disabled),
                    "H9 neg ({label}): MUST fail closed"
                );
            }
        }

        // --- H10: InternalUtf8Search + pure `&str` sub-slice vs raw byte-offset escape ---
        {
            let mut b = FuncBuilder::new(
                item(240),
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_ref_str],
                    result: t_ref_str,
                },
            );
            let e = FuncBuilder::ENTRY;
            let s = b.param(t_ref_str, OriginId(0));
            let bb_hit = b.block();
            let bb_miss = b.block();
            let as_bytes = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: s,
                    from: t_ref_str,
                    to: t_ref_slice_u8,
                },
                t_ref_slice_u8,
                OriginId(0),
            );
            let slen = b.op(
                e,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: as_bytes,
                    ty: t_ref_slice_u8,
                },
                t_u32,
                OriginId(0),
            );
            let zero = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let searcher = b.op(
                e,
                OpKind::Aggregate {
                    ty: t_searcher,
                    variant: 0,
                    active_field: None,
                    fields: vec![s, zero, slen],
                },
                t_searcher,
                OriginId(0),
            );
            let r_searcher = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(searcher),
                    path: Vec::new(),
                    mutable: true,
                },
                t_mut_searcher,
                OriginId(0),
            );
            let d_searcher = b.op(e, OpKind::Deref(r_searcher), t_searcher, OriginId(0));
            let start = b.op(
                e,
                OpKind::Field {
                    base: d_searcher,
                    variant: None,
                    field: 1,
                },
                t_u32,
                OriginId(0),
            );
            let end = b.op(
                e,
                OpKind::Field {
                    base: d_searcher,
                    variant: None,
                    field: 2,
                },
                t_u32,
                OriginId(0),
            );
            let ch = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: u128::from(' ' as u32),
                    width: IntWidth::W32,
                }),
                t_char,
                OriginId(0),
            );
            let found = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(805),
                        link_name: s_find_char,
                    },
                    args: vec![s, start, end, ch],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::BstrFindChar),
                },
                t_u32,
                OriginId(0),
            );
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: found,
                    scrut_ty: t_u32,
                    cases: vec![SwitchCase::bare(u128::from(u32::MAX), bb_miss)],
                    default: BlockTarget::bare(bb_hit),
                },
            );
            let raw_s = b.op(
                bb_hit,
                OpKind::RawView {
                    root: Root::Value(s),
                    path: vec![Proj::Deref],
                    mutable: false,
                },
                t_const_str,
                OriginId(0),
            );
            let raw_u8 = b.op(
                bb_hit,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: raw_s,
                    from: t_const_str,
                    to: t_const_u8,
                },
                t_const_u8,
                OriginId(0),
            );
            let off_u8 = b.op(
                bb_hit,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: raw_u8,
                    r: start,
                    ty: t_const_u8,
                },
                t_const_u8,
                OriginId(0),
            );
            let sub_len = b.op(
                bb_hit,
                OpKind::Binary {
                    op: BinaryOp::SubUnchecked,
                    l: found,
                    r: start,
                    ty: t_u32,
                },
                t_u32,
                OriginId(0),
            );
            let sv = b.op(
                bb_hit,
                OpKind::SliceView {
                    ptr: off_u8,
                    len: sub_len,
                },
                t_const_slice_u8,
                OriginId(0),
            );
            let back_str = b.op(
                bb_hit,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: sv,
                    from: t_const_slice_u8,
                    to: t_const_str,
                },
                t_const_str,
                OriginId(0),
            );
            let res_str = b.op(
                bb_hit,
                OpKind::BorrowView {
                    root: Root::Value(back_str),
                    path: vec![Proj::Deref],
                    mutable: false,
                },
                t_ref_str,
                OriginId(0),
            );
            b.terminate(bb_hit, RTerm::Return(Some(res_str)));
            b.terminate(bb_miss, RTerm::Return(Some(s)));
            let f_split = b.finish();
            assert!(
                is_in_host("h10_split_ok", &run_export("h10_split_ok", &f_split)),
                "H10: InternalUtf8Search + pure &str sub-slice must stay HostUtf16"
            );

            // Fail-closed negative: raw `*const u8` dereferenced directly instead of pure `&str` sub-slice.
            let mut bn = FuncBuilder::new(
                item(241),
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_ref_str],
                    result: t_u8,
                },
            );
            let ne = FuncBuilder::ENTRY;
            let ns = bn.param(t_ref_str, OriginId(0));
            let nr = bn.op(
                ne,
                OpKind::RawView {
                    root: Root::Value(ns),
                    path: vec![Proj::Deref],
                    mutable: false,
                },
                t_const_str,
                OriginId(0),
            );
            let nu8 = bn.op(
                ne,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: nr,
                    from: t_const_str,
                    to: t_const_u8,
                },
                t_const_u8,
                OriginId(0),
            );
            let byte = bn.op(ne, OpKind::Deref(nu8), t_u8, OriginId(0));
            bn.terminate(ne, RTerm::Return(Some(byte)));
            assert!(
                matches!(
                    run_export("h10_raw_deref_neg", &bn.finish()),
                    HostStrRegion::Disabled
                ),
                "H10 neg: raw byte deref of *const str -> *const u8 MUST fail closed"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests Wave 8 MIR-inlined Chars aggregate, elided len ops, #[inline] Chars adapters, CharIndices, and trim_matches host preservation"
    )]
    fn wave8_mir_inlined_chars_aggregate_inline_adapters_and_trim_matches_preserve_host_utf16() {
        use std::num::NonZeroU64;

        use mires_object::jir::semantic::BinaryOp;
        use mires_object::jir::types::{
            EnumMeta, EnumTagLayout, NominalAbi, PinnedBoundary, PointerForm, VariantDescriptor,
        };

        let mut interns = Interns::new();
        let nz4 = NonZeroU64::new(4).expect("non-zero");
        let nz1 = NonZeroU64::new(1).expect("non-zero");
        let t_bool = TypeId(2);
        let t_u8 = TypeId(3);
        let t_u32 = TypeId(4);
        let t_char = TypeId(5);
        let t_str = TypeId(10);
        let t_ref_str = TypeId(11);
        let t_slice_u8 = TypeId(12);
        let t_ref_u8 = TypeId(13);
        let t_chars = TypeId(20);
        let t_mut_chars = TypeId(21);
        let t_ref_chars = TypeId(22);
        let t_chars_direct = TypeId(23);
        let t_filter_chars = TypeId(24);
        let t_ref_filter_chars = TypeId(25);
        let t_char_indices = TypeId(26);
        let t_opt_char = TypeId(27);
        let t_opt_u32 = TypeId(28);
        let t_size_hint = TypeId(29);
        let t_zst_pred = TypeId(30);
        let t_cap_closure = TypeId(31);

        let s_chars = interns.intern_str("Chars");
        let s_filter = interns.intern_str("Filter");
        let s_char_indices = interns.intern_str("CharIndices");
        let s_s = interns.intern_str("s");
        let s_start = interns.intern_str("start");
        let s_end = interns.intern_str("end");
        let s_iter = interns.intern_str("iter");
        let s_pred = interns.intern_str("predicate");
        let s_front_off = interns.intern_str("front_offset");
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_next_back = interns.intern_str("core$str$iter$impl_2_next_back$h0123456789abcdef");
        let s_size_hint = interns.intern_str("core$str$iter$impl_0_size_hint$h0123456789abcdef");
        let s_trim = interns.intern_str("core$str$impl_0_trim_matches$h0123456789abcdef");
        let sig_pred = interns.intern_sig(mires_object::jir::types::SigDescriptor {
            inputs: vec![t_char],
            output: t_bool,
            abi: mires_object::jir::types::SigAbi::Rust,
            track_caller: false,
            unwind: false,
        });

        let item = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: h,
            },
            instantiation: 0,
        };
        let adt_def = |h: u64| DefinitionId {
            crate_id: 1,
            local_hash: h,
        };

        interns.types.insert(TypeDescriptor {
            id: t_bool,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, nz1),
            js: JsFacts::plain(t_bool),
        });
        interns.types.insert(TypeDescriptor {
            id: t_u8,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: LayoutFacts::sized(1, nz1),
            js: JsFacts {
                byte_element: true,
                ..JsFacts::plain(t_u8)
            },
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
            id: t_char,
            name: None,
            kind: TypeKind::Char,
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(t_char),
        });
        interns.types.insert(TypeDescriptor {
            id: t_str,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unsized_layout(0, nz1),
            js: JsFacts::plain(t_str),
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_str,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_str,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, nz4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Str),
                ..JsFacts::plain(t_ref_str)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_slice_u8,
            name: None,
            kind: TypeKind::Slice(t_u8),
            layout: LayoutFacts::unsized_layout(0, nz1),
            js: JsFacts::plain(t_slice_u8),
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_u8,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_slice_u8,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, nz4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::FatSlice),
                ..JsFacts::plain(t_ref_u8)
            },
        });
        let chars_fields = || {
            IndexVec::from(vec![
                FieldDescriptor {
                    key: FieldKey::Name(s_s),
                    ty: t_ref_str,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_start),
                    ty: t_u32,
                    offset: 8,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_end),
                    ty: t_u32,
                    offset: 12,
                },
            ])
        };
        interns.types.insert(TypeDescriptor {
            id: t_chars,
            name: Some(s_chars),
            kind: TypeKind::Adt {
                def: adt_def(20),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_chars,
                    fields: chars_fields(),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, nz4),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_chars)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_chars_direct,
            name: Some(s_chars),
            kind: TypeKind::Adt {
                def: adt_def(21),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_chars,
                    fields: chars_fields(),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, nz4),
            js: JsFacts {
                is_indirect: false,
                ..JsFacts::plain(t_chars_direct)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_mut_chars,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_chars,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(t_mut_chars)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_chars,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_chars,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(t_ref_chars)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_zst_pred,
            name: None,
            kind: TypeKind::FnDef {
                def: adt_def(30),
                sig: sig_pred,
                instance: None,
            },
            layout: LayoutFacts::sized(0, nz1),
            js: JsFacts::plain(t_zst_pred),
        });
        interns.types.insert(TypeDescriptor {
            id: t_cap_closure,
            name: None,
            kind: TypeKind::Closure {
                def: adt_def(31),
                upvars: vec![t_u32],
                fn_pointer_shim: None,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(t_cap_closure),
        });
        interns.types.insert(TypeDescriptor {
            id: t_filter_chars,
            name: Some(s_filter),
            kind: TypeKind::Adt {
                def: adt_def(24),
                args: vec![t_chars, t_zst_pred],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_filter,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_iter),
                            ty: t_chars,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_pred),
                            ty: t_zst_pred,
                            offset: 16,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, nz4),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_filter_chars)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_filter_chars,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_filter_chars,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(t_ref_filter_chars)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_char_indices,
            name: Some(s_char_indices),
            kind: TypeKind::Adt {
                def: adt_def(26),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_char_indices,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_front_off),
                            ty: t_u32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_iter),
                            ty: t_chars,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(20, nz4),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_char_indices)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_opt_char,
            name: None,
            kind: TypeKind::Adt {
                def: adt_def(27),
                args: vec![t_char],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    tag_key: None,
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_none,
                            logical_discr: 0,
                            fields: IndexVec::new(),
                        },
                        VariantDescriptor {
                            name: s_some,
                            logical_discr: 1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: t_char,
                                offset: 0,
                            }]),
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(t_opt_char),
        });
        interns.types.insert(TypeDescriptor {
            id: t_opt_u32,
            name: None,
            kind: TypeKind::Adt {
                def: adt_def(28),
                args: vec![t_u32],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    tag_key: None,
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_none,
                            logical_discr: 0,
                            fields: IndexVec::new(),
                        },
                        VariantDescriptor {
                            name: s_some,
                            logical_discr: 1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: t_u32,
                                offset: 0,
                            }]),
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, nz4),
            js: JsFacts::plain(t_opt_u32),
        });
        interns.types.insert(TypeDescriptor {
            id: t_size_hint,
            name: None,
            kind: TypeKind::Tuple(vec![t_u32, t_opt_u32]),
            layout: LayoutFacts::sized(12, nz4),
            js: JsFacts::plain(t_size_hint),
        });
        let shared = Arc::new(interns);
        let run_export = |name: &str, f: &Func| -> HostStrRegion {
            let jn = JsName::new(name.to_owned());
            let tbl = BTreeMap::from([(
                jn.clone(),
                mk_test_str_link_item(name, f.item, f.sig.clone(), &shared, true),
            )]);
            let funcs = BTreeMap::from([(jn, Ok(f))]);
            compute_host_str_region(HostStrRegionInput {
                table: &tbl,
                funcs: &funcs,
                repr_bodies: &BTreeMap::new(),
                item_index: &ItemIndex::new(),
                drop_glue: &DropGlueIndex::new(),
                native_string_enabled: true,
                native_vec_enabled: true,
                string_capacity_observed: false,
            })
        };
        let is_in_host = |name: &str, region: &HostStrRegion| -> bool {
            match region {
                HostStrRegion::WholeProgram => true,
                HostStrRegion::Partitioned(active) => {
                    active.host_items.contains(&JsName::new(name.to_owned()))
                }
                HostStrRegion::Disabled => false,
            }
        };

        // 1. Positive: MIR-inlined `s.chars().next_back()` (`Cast(&str->&[u8]) -> PtrMetadata ->
        //    Aggregate(Chars { s, start: 0, end }) -> Cell -> CharsNextBack`).
        let mk_mir_chars_fn = |chars_ty: TypeId,
                               start_bits: u128,
                               extra_end_use: Option<&str>|
         -> (Func, ValueId, ValueId, ValueId) {
            let mut b = FuncBuilder::new(
                item(100),
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_ref_str, t_ref_str],
                    result: t_opt_char,
                },
            );
            let e = FuncBuilder::ENTRY;
            let s0 = b.param(t_ref_str, OriginId(0));
            let s1 = b.param(t_ref_str, OriginId(0));
            let cast_src = if extra_end_use == Some("other_str") {
                s1
            } else {
                s0
            };
            let bytes = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: cast_src,
                    from: t_ref_str,
                    to: t_ref_u8,
                },
                t_ref_u8,
                OriginId(0),
            );
            let meta = b.op(
                e,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: bytes,
                    ty: t_u32,
                },
                t_u32,
                OriginId(0),
            );
            let zero = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: start_bits,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let end_v = if extra_end_use == Some("sub_one") {
                let one = b.op(
                    e,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 1,
                        width: IntWidth::W32,
                    }),
                    t_u32,
                    OriginId(0),
                );
                b.op(
                    e,
                    OpKind::Binary {
                        op: BinaryOp::Sub,
                        l: meta,
                        r: one,
                        ty: t_u32,
                    },
                    t_u32,
                    OriginId(0),
                )
            } else {
                meta
            };
            if extra_end_use == Some("also_cmp_zero") {
                let z0 = b.op(
                    e,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 0,
                        width: IntWidth::W32,
                    }),
                    t_u32,
                    OriginId(0),
                );
                let _ = b.op(
                    e,
                    OpKind::Binary {
                        op: BinaryOp::Eq,
                        l: meta,
                        r: z0,
                        ty: t_bool,
                    },
                    t_bool,
                    OriginId(0),
                );
            } else if extra_end_use == Some("also_cmp_five") {
                let five = b.op(
                    e,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 5,
                        width: IntWidth::W32,
                    }),
                    t_u32,
                    OriginId(0),
                );
                let _ = b.op(
                    e,
                    OpKind::Binary {
                        op: BinaryOp::Eq,
                        l: meta,
                        r: five,
                        ty: t_bool,
                    },
                    t_bool,
                    OriginId(0),
                );
            }
            let chars_v = b.op(
                e,
                OpKind::Aggregate {
                    ty: chars_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![s0, zero, end_v],
                },
                chars_ty,
                OriginId(0),
            );
            let cell = b.cell(chars_ty, false, OriginId(0));
            b.effect(e, OpKind::CellAlloc(cell), OriginId(0));
            b.effect(e, OpKind::CellStore { cell, v: chars_v }, OriginId(0));
            let c_mut = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: true,
                },
                t_mut_chars,
                OriginId(0),
            );
            let ch = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(101),
                        link_name: s_next_back,
                    },
                    args: vec![c_mut],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::CharsNextBack),
                },
                t_opt_char,
                OriginId(0),
            );
            b.terminate(e, RTerm::Return(Some(ch)));
            (b.finish(), bytes, meta, chars_v)
        };

        let (f_ok, bytes_ok, meta_ok, _) = mk_mir_chars_fn(t_chars, 0, None);
        assert!(
            is_elided_fresh_chars_len_cast(&f_ok, &shared, bytes_ok),
            "single-use &str->&[u8] cast feeding fresh Chars aggregate must be elidable"
        );
        assert!(
            is_elided_fresh_chars_len_meta(&f_ok, &shared, meta_ok, bytes_ok),
            "PtrMetadata feeding only fresh Chars aggregate must be elidable"
        );
        assert!(
            !func_locally_requires_bytes(&f_ok, &shared),
            "MIR-inlined s.chars().next_back() must not locally require Bytes"
        );
        assert!(
            is_in_host("mir_chars_ok", &run_export("mir_chars_ok", &f_ok)),
            "MIR-inlined s.chars().next_back() must stay in HostUtf16"
        );

        // Shared PtrMetadata used by BOTH fresh Chars aggregate AND `== 0` stays HostUtf16
        // WITHOUT eliding the cast/meta (so `== 0` is never corrupted).
        let (f_shared_zero, bytes_sz, meta_sz, _) =
            mk_mir_chars_fn(t_chars, 0, Some("also_cmp_zero"));
        assert!(
            !is_elided_fresh_chars_len_cast(&f_shared_zero, &shared, bytes_sz)
                && !is_elided_fresh_chars_len_meta(&f_shared_zero, &shared, meta_sz, bytes_sz),
            "shared PtrMetadata also used by `== 0` MUST NOT be elided"
        );
        assert!(
            !func_locally_requires_bytes(&f_shared_zero, &shared)
                && is_in_host(
                    "mir_chars_shared_zero",
                    &run_export("mir_chars_shared_zero", &f_shared_zero)
                ),
            "shared PtrMetadata used by fresh Chars + `== 0` stays HostUtf16"
        );

        // Fail-closed negatives: non-zero start, mismatched str len, sub_one end, direct Chars,
        // and non-zero byte-length escape (`== 5`).
        for (label, cty, start_bits, extra) in [
            ("nonzero_start", t_chars, 1u128, None),
            ("other_str_len", t_chars, 0, Some("other_str")),
            ("sub_one_end", t_chars, 0, Some("sub_one")),
            ("direct_chars", t_chars_direct, 0, None),
            ("cmp_five_escape", t_chars, 0, Some("also_cmp_five")),
        ] {
            let (f_neg, b_neg, m_neg, _) = mk_mir_chars_fn(cty, start_bits, extra);
            assert!(
                !is_elided_fresh_chars_len_cast(&f_neg, &shared, b_neg)
                    && !is_elided_fresh_chars_len_meta(&f_neg, &shared, m_neg, b_neg),
                "{label}: MUST NOT elide cast/meta"
            );
            assert!(
                func_locally_requires_bytes(&f_neg, &shared),
                "{label}: MUST locally require Bytes"
            );
            assert!(
                matches!(run_export(label, &f_neg), HostStrRegion::Disabled),
                "{label}: MUST fail closed in HostStrRegion"
            );
        }

        // 2. #[inline] Filter<Chars> adapter keeps CharsSizeHint protected during Phase O
        //    (`!func_locally_requires_bytes`), while post-inline solver STILL fails closed if not
        //    inlined away; non-inline adapter and any `CharIndices` user fail closed immediately.
        let mk_filter_size_hint = |hint: mires_object::jir::semantic::InlineHint| -> Func {
            let mut b = FuncBuilder::new(
                item(200),
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        inline: hint,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_ref_filter_chars],
                    result: t_size_hint,
                },
            );
            let e = FuncBuilder::ENTRY;
            let r_flt = b.param(t_ref_filter_chars, OriginId(0));
            let r_ch = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(r_flt),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: t_chars,
                        },
                    ],
                    mutable: false,
                },
                t_ref_chars,
                OriginId(0),
            );
            let sh = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(201),
                        link_name: s_size_hint,
                    },
                    args: vec![r_ch],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::CharsSizeHint),
                },
                t_size_hint,
                OriginId(0),
            );
            b.terminate(e, RTerm::Return(Some(sh)));
            b.finish()
        };
        let f_adapter_inline = mk_filter_size_hint(mires_object::jir::semantic::InlineHint::Hint);
        let f_adapter_spec_from_iter =
            mk_filter_size_hint(mires_object::jir::semantic::InlineHint::None);
        let f_adapter_never = mk_filter_size_hint(mires_object::jir::semantic::InlineHint::Never);
        assert!(
            !func_locally_requires_bytes(&f_adapter_inline, &shared),
            "#[inline] Filter<Chars>::size_hint adapter must keep CharsSizeHint protected during Phase O"
        );
        assert!(
            matches!(
                run_export("un_inlined_adapter", &f_adapter_inline),
                HostStrRegion::Disabled
            ),
            "un-inlined Chars-signature adapter MUST still fail closed in post-inline HostStrRegion"
        );
        assert!(
            !func_locally_requires_bytes(&f_adapter_spec_from_iter, &shared),
            "non-#[inline(never)] SpecFromIter-style Filter<Chars> adapter calling CharsSizeHint must keep Chars ops protected during Phase O"
        );
        assert!(
            matches!(
                run_export("un_inlined_spec_from_iter", &f_adapter_spec_from_iter),
                HostStrRegion::Disabled
            ),
            "un-inlined SpecFromIter-style Filter<Chars> adapter MUST still fail closed in post-inline HostStrRegion"
        );
        assert!(
            func_locally_requires_bytes(&f_adapter_never, &shared),
            "#[inline(never)] Filter<Chars> function must fail closed immediately in func_locally_requires_bytes"
        );
        let mut b_no_chars_op = FuncBuilder::new(
            item(205),
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    inline: mires_object::jir::semantic::InlineHint::None,
                    ..AbiSignature::default()
                },
                arguments: vec![t_ref_filter_chars],
                result: t_u32,
            },
        );
        let _r_flt_unused = b_no_chars_op.param(t_ref_filter_chars, OriginId(0));
        let z0 = b_no_chars_op.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            t_u32,
            OriginId(0),
        );
        b_no_chars_op.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(z0)));
        assert!(
            func_locally_requires_bytes(&b_no_chars_op.finish(), &shared),
            "non-inline Filter<Chars> function without Chars* standard ops must fail closed immediately"
        );

        // 3. `CharIndices` unconditionally requires Bytes even on #[inline] functions.
        let mut b_ci = FuncBuilder::new(
            item(210),
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    inline: mires_object::jir::semantic::InlineHint::Hint,
                    ..AbiSignature::default()
                },
                arguments: vec![t_char_indices],
                result: t_u32,
            },
        );
        let _ci = b_ci.param(t_char_indices, OriginId(0));
        let z = b_ci.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            t_u32,
            OriginId(0),
        );
        b_ci.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(z)));
        assert!(
            func_locally_requires_bytes(&b_ci.finish(), &shared),
            "CharIndices always computes UTF-8 byte offsets and MUST require Bytes even when #[inline]"
        );

        // 4. `func_has_host_win_or_non_bridgeable_str_sig` preserves `trim_matches` callers with
        //    char/ZST predicates while failing closed on capturing closures.
        let mk_trim_caller = |pred_ty: TypeId| -> Func {
            let mut b = FuncBuilder::new(
                item(220),
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_ref_str, pred_ty],
                    result: t_ref_str,
                },
            );
            let e = FuncBuilder::ENTRY;
            let s = b.param(t_ref_str, OriginId(0));
            let p = b.param(pred_ty, OriginId(0));
            let res = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(221),
                        link_name: s_trim,
                    },
                    args: vec![s, p],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_ref_str,
                OriginId(0),
            );
            b.terminate(e, RTerm::Return(Some(res)));
            b.finish()
        };
        assert!(
            func_has_host_win_or_non_bridgeable_str_sig(&mk_trim_caller(t_zst_pred), &shared),
            "trim_matches(zst_fn) caller must preserve HostUtf16 across Phase O inlining"
        );
        assert!(
            func_has_host_win_or_non_bridgeable_str_sig(&mk_trim_caller(t_char), &shared),
            "trim_matches(char) caller must preserve HostUtf16 across Phase O inlining"
        );
        assert!(
            !func_has_host_win_or_non_bridgeable_str_sig(&mk_trim_caller(t_cap_closure), &shared),
            "trim_matches with capturing closure MUST NOT trigger host_win preservation"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "covers sysroot case ops, string-free coupled items, clone_to_uninit, and noop String drop_glue positives + fail-closed negatives"
    )]
    fn wave8_sysroot_case_string_free_coupled_clone_to_uninit_and_noop_string_drop_glue() {
        use std::num::NonZeroU64;
        use std::sync::Arc;

        use mires_jir_ssa::repr::FuncBuilder;
        use mires_object::jir::interns::StrId;
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{
            AbiSignature, BodySemantic, DirectItemRef, DropGlueLoop, HostPayload, Signature,
        };
        use mires_object::jir::types::{
            AdtKind, FieldDescriptor, FieldKey, IntWidth, JsFacts, LayoutFacts, NominalAbi,
            PinnedBoundary, StructCandidate, StructMeta, TypeDescriptor,
        };
        use mires_object::jir::{Body, FnBody, VtableBody, VtableMethod};

        let def = |c: u64, h: u64| DefinitionId {
            crate_id: c,
            local_hash: h,
        };
        let item = |c: u64, h: u64| ItemId {
            definition: def(c, h),
            instantiation: 0,
        };
        let mk_plain = |id: TypeId, kind: TypeKind, size: u64| TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, NonZeroU64::new(size.max(1)).unwrap()),
            js: JsFacts::plain(id),
        };

        let mut interns = Interns::default();
        let t_unit = TypeId(1);
        let t_u8 = TypeId(2);
        let t_u32 = TypeId(3);
        let t_str = TypeId(4);
        let t_ref_str = TypeId(5);
        let t_mut_u8 = TypeId(6);
        let t_string = TypeId(7);
        let t_mut_string = TypeId(8);
        let t_item = TypeId(9);
        let t_ref_item = TypeId(10);
        let t_mut_item = TypeId(11);
        let t_other = TypeId(12);
        let t_mut_other = TypeId(13);
        let t_mut_str = TypeId(14);
        let t_jsval = TypeId(15);

        let s_string = interns.intern_str("String");
        let s_item = interns.intern_str("Row");
        let s_other = interns.intern_str("Other");
        let s_jsval = interns.intern_str("JsValue");
        let s_byte_at = interns.intern_str("str_byte_at");
        let s_cold_intr = interns.intern_str("cold_path");
        let s_cold_path = interns.intern_str("core$intrinsics$cold_path");
        let s_js_helper = interns.intern_str("react_elem_type");
        let s_ptr_helper = interns.intern_str("raw_ptr_helper");
        let s_drop_string = interns.intern_str("core$ptr$drop_glue$string");
        let s_write_str = interns.intern_str("alloc$string$write_str");
        let s_opaquetojs = interns.intern_str("mires.host.opaquetojs");
        let s_opaquefromjs = interns.intern_str("mires.host.opaquefromjs");
        let s_boxnew = interns.intern_str("mires.host.boxnew");
        let s_to_lower =
            interns.intern_str(crate::rt_helper::ShimHelper::HostStrToLowercase.js_name());
        let s_to_upper =
            interns.intern_str(crate::rt_helper::ShimHelper::HostStrToUppercase.js_name());

        interns.types.insert(TypeDescriptor {
            id: t_unit,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(t_unit),
        });
        interns.types.insert(mk_plain(
            t_u8,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
        ));
        interns.types.insert(mk_plain(
            t_u32,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        ));
        interns.types.insert(TypeDescriptor {
            id: t_str,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(t_str),
        });
        interns.types.insert(mk_plain(
            t_ref_str,
            TypeKind::Reference {
                pointee: t_str,
                mutable: false,
            },
            8,
        ));
        interns.types.insert(mk_plain(
            t_mut_u8,
            TypeKind::RawPointer {
                pointee: t_u8,
                mutable: true,
            },
            4,
        ));
        interns.types.insert(mk_plain(
            t_string,
            TypeKind::Adt {
                def: def(1, 10),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_string,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: t_u32,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        candidate: StructCandidate::String,
                        ..StructMeta::default()
                    },
                },
            },
            12,
        ));
        interns.types.insert(mk_plain(
            t_mut_string,
            TypeKind::RawPointer {
                pointee: t_string,
                mutable: true,
            },
            4,
        ));
        interns.types.insert(mk_plain(
            t_item,
            TypeKind::Adt {
                def: def(2, 20),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_item,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: t_string,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            12,
        ));
        interns.types.insert(mk_plain(
            t_ref_item,
            TypeKind::Reference {
                pointee: t_item,
                mutable: false,
            },
            4,
        ));
        interns.types.insert(mk_plain(
            t_mut_item,
            TypeKind::RawPointer {
                pointee: t_item,
                mutable: true,
            },
            4,
        ));
        interns.types.insert(mk_plain(
            t_other,
            TypeKind::Adt {
                def: def(2, 21),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_other,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: t_string,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            12,
        ));
        interns.types.insert(mk_plain(
            t_mut_other,
            TypeKind::RawPointer {
                pointee: t_other,
                mutable: true,
            },
            4,
        ));
        interns.types.insert(mk_plain(
            t_mut_str,
            TypeKind::RawPointer {
                pointee: t_str,
                mutable: true,
            },
            8,
        ));
        interns.types.insert(mk_plain(
            t_jsval,
            TypeKind::Adt {
                def: def(3, 30),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_jsval,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            4,
        ));

        let shared = Arc::new(interns);
        let mk_drop_item = |name: &str, id: ItemId, drop_ty: TypeId, arg_ty: TypeId| {
            let mut it = LinkItem {
                name: JsName::new(name.to_owned()),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: String::new(),
                crate_name: "core".to_owned(),
                synthesized: None,
                map: ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir: Default::default(),
            };
            let sig = Signature {
                arguments: vec![arg_ty],
                result: t_unit,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            };
            let body = Body::Function(FnBody {
                item: id,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::DropGlue {
                    ty: drop_ty,
                    loop_bound: DropGlueLoop::General,
                },
                signature: sig,
            });
            let summary = ItemSummary::synthetic_available(JsName::from(name), Some(id));
            it.jir = crate::item::LinkJir::from_decoded(
                summary,
                body,
                crate::jir::origin::OriginTable::empty(mires_object::jir::interns::StrId(0)),
                shared.clone(),
            );
            it
        };

        // 1. Sysroot `HostStrToLowercase`/`HostStrToUppercase`: sysroot=true stays HostUtf16;
        //    sysroot=false fails closed to Bytes.
        let mk_case_fn = |id: ItemId, member: StrId, sysroot: bool| {
            let sig = Signature {
                arguments: vec![t_ref_str],
                result: t_ref_str,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            };
            let mut b = FuncBuilder::new(id, sig);
            let s = b.param(t_ref_str, OriginId(0));
            let out = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Runtime { member, sysroot },
                    args: vec![s],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_ref_str,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
            b.finish()
        };
        let f_lower_ok = mk_case_fn(item(1, 101), s_to_lower, true);
        let f_upper_ok = mk_case_fn(item(1, 102), s_to_upper, true);
        let f_lower_spoof = mk_case_fn(item(2, 103), s_to_lower, false);

        // 2. `clone_to_uninit`: authenticated `core` `&T, *mut u8 -> *mut T` stays HostUtf16;
        //    non-core, mismatched pointee `*mut Other`, or `*mut str` fails closed.
        let mk_clone_uninit = |id: ItemId, self_ty: TypeId, dst_cast_ty: TypeId| {
            let sig = Signature {
                arguments: vec![self_ty, t_mut_u8],
                result: t_unit,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            };
            let mut b = FuncBuilder::new(id, sig);
            let _self_v = b.param(self_ty, OriginId(0));
            let dst = b.param(t_mut_u8, OriginId(0));
            let _cast = b.op(
                FuncBuilder::ENTRY,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: dst,
                    from: t_mut_u8,
                    to: dst_cast_ty,
                },
                dst_cast_ty,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish()
        };
        let id_ctu_ok = item(1, 201);
        let id_ctu_noncore = item(2, 202);
        let id_ctu_mismatch = item(1, 203);
        let id_ctu_str = item(1, 204);
        let f_ctu_ok = mk_clone_uninit(id_ctu_ok, t_ref_item, t_mut_item);
        let f_ctu_noncore = mk_clone_uninit(id_ctu_noncore, t_ref_item, t_mut_item);
        let f_ctu_mismatch = mk_clone_uninit(id_ctu_mismatch, t_ref_item, t_mut_other);
        let f_ctu_str = mk_clone_uninit(id_ctu_str, t_ref_str, t_mut_str);

        // 3. String-free `coupled_items` vs raw-pointer `coupled_items` + noop `drop_in_place::<String>`
        //    vs non-noop `drop_in_place::<Row>` and `opaque_transfer_types`.
        let id_cold = item(1, 300);
        let f_cold = {
            let mut b = FuncBuilder::new(
                id_cold,
                Signature {
                    arguments: Vec::new(),
                    result: t_unit,
                    abi: AbiSignature::default(),
                },
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish()
        };
        let id_js_helper = item(3, 301);
        let f_js_helper = {
            let mut b = FuncBuilder::new(
                id_js_helper,
                Signature {
                    arguments: Vec::new(),
                    result: t_jsval,
                    abi: AbiSignature::default(),
                },
            );
            let u = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                t_jsval,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(u)));
            b.finish()
        };
        let id_ptr_helper = item(3, 302);
        let f_ptr_helper = {
            let mut b = FuncBuilder::new(
                id_ptr_helper,
                Signature {
                    arguments: vec![t_mut_u8],
                    result: t_unit,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let _p = b.param(t_mut_u8, OriginId(0));
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish()
        };
        let id_drop_string = item(1, 303);
        let f_drop_string = {
            let mut b = FuncBuilder::new(
                id_drop_string,
                Signature {
                    arguments: vec![t_mut_string],
                    result: t_unit,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let _p = b.param(t_mut_string, OriginId(0));
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish()
        };
        let id_drop_item = item(1, 304);
        let f_drop_item = {
            let mut b = FuncBuilder::new(
                id_drop_item,
                Signature {
                    arguments: vec![t_mut_item],
                    result: t_unit,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let _p = b.param(t_mut_item, OriginId(0));
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish()
        };
        let id_write_str = item(1, 305);
        let f_write_str = {
            let mut b = FuncBuilder::new(
                id_write_str,
                Signature {
                    arguments: vec![t_mut_string, t_ref_str],
                    result: t_u32,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let _m = b.param(t_mut_string, OriginId(0));
            let s = b.param(t_ref_str, OriginId(0));
            let idx = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let byte = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(1, 599),
                        link_name: s_byte_at,
                    },
                    args: vec![s, idx],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::StrByteAt),
                },
                t_u32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(byte)));
            b.finish()
        };

        // Bytes function invoking string-free `cold_path`, string-free host helper, AND raw-ptr
        // host helper (only the raw-ptr helper should propagate Bytes!).
        let id_bytes_caller = item(2, 310);
        let f_bytes_caller = {
            let mut b = FuncBuilder::new(
                id_bytes_caller,
                Signature {
                    arguments: vec![t_ref_str, t_mut_u8, t_item],
                    result: t_u32,
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                },
            );
            let s = b.param(t_ref_str, OriginId(0));
            let _p = b.param(t_mut_u8, OriginId(0));
            let row = b.param(t_item, OriginId(0));
            let idx = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let byte = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(1, 599),
                        link_name: s_byte_at,
                    },
                    args: vec![s, idx],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::StrByteAt),
                },
                t_u32,
                OriginId(0),
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Intrinsic {
                    name: s_cold_intr,
                    types: Vec::new(),
                    args: Vec::new(),
                    fallback: Some(DirectItemRef {
                        item: id_cold,
                        link_name: s_cold_path,
                    }),
                    track_caller: CallerLocation::None,
                },
                OriginId(0),
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Host {
                    payload: HostPayload::Marker {
                        section: s_boxnew,
                        def: def(3, 800),
                        helpers: vec![
                            (
                                s_js_helper,
                                DirectItemRef {
                                    item: id_js_helper,
                                    link_name: s_js_helper,
                                },
                            ),
                            (
                                s_ptr_helper,
                                DirectItemRef {
                                    item: id_ptr_helper,
                                    link_name: s_ptr_helper,
                                },
                            ),
                        ],
                    },
                    args: vec![row],
                },
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(byte)));
            b.finish()
        };

        // HostUtf16 caller sharing string-free `cold_path`, `react_elem_type`, and emitting
        // `Callback<String>` (`opaquetojs(String)`) + `HostBox<String>` (`boxnew(String)`).
        let id_host_app = item(2, 311);
        let f_host_app = {
            let mut b = FuncBuilder::new(
                id_host_app,
                Signature {
                    arguments: vec![t_string],
                    result: t_jsval,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let s = b.param(t_string, OriginId(0));
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Intrinsic {
                    name: s_cold_intr,
                    types: Vec::new(),
                    args: Vec::new(),
                    fallback: Some(DirectItemRef {
                        item: id_cold,
                        link_name: s_cold_path,
                    }),
                    track_caller: CallerLocation::None,
                },
                OriginId(0),
            );
            let _emit = b.op(
                FuncBuilder::ENTRY,
                OpKind::Host {
                    payload: HostPayload::Marker {
                        section: s_opaquetojs,
                        def: def(3, 801),
                        helpers: Vec::new(),
                    },
                    args: vec![s],
                },
                t_jsval,
                OriginId(0),
            );
            let boxed = b.op(
                FuncBuilder::ENTRY,
                OpKind::Host {
                    payload: HostPayload::Marker {
                        section: s_boxnew,
                        def: def(3, 800),
                        helpers: vec![(
                            s_js_helper,
                            DirectItemRef {
                                item: id_js_helper,
                                link_name: s_js_helper,
                            },
                        )],
                    },
                    args: vec![s],
                },
                t_jsval,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(boxed)));
            b.finish()
        };

        // Host caller sharing the raw-pointer helper MUST fail closed to Bytes.
        let id_host_ptr_coupled = item(2, 312);
        let f_host_ptr_coupled = {
            let mut b = FuncBuilder::new(
                id_host_ptr_coupled,
                Signature {
                    arguments: vec![t_ref_str],
                    result: t_jsval,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let s = b.param(t_ref_str, OriginId(0));
            let res = b.op(
                FuncBuilder::ENTRY,
                OpKind::Host {
                    payload: HostPayload::Marker {
                        section: s_boxnew,
                        def: def(3, 800),
                        helpers: vec![(
                            s_ptr_helper,
                            DirectItemRef {
                                item: id_ptr_helper,
                                link_name: s_ptr_helper,
                            },
                        )],
                    },
                    args: vec![s],
                },
                t_jsval,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(res)));
            b.finish()
        };

        // Host caller boxing `Row` (whose `DropGlue` is non-noop and coupled to `bytes_caller`)
        // MUST fail closed to Bytes.
        let id_host_row_box = item(2, 313);
        let f_host_row_box = {
            let mut b = FuncBuilder::new(
                id_host_row_box,
                Signature {
                    arguments: vec![t_item],
                    result: t_jsval,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let r = b.param(t_item, OriginId(0));
            let res = b.op(
                FuncBuilder::ENTRY,
                OpKind::Host {
                    payload: HostPayload::Marker {
                        section: s_boxnew,
                        def: def(3, 800),
                        helpers: Vec::new(),
                    },
                    args: vec![r],
                },
                t_jsval,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(res)));
            b.finish()
        };

        // Vtable `<String as fmt::Write>` carrying Bytes `write_str` AND noop `drop_glue::<String>`.
        let mut vt_write_item = LinkItem {
            name: JsName::new("vt_string_write".to_owned()),
            kind: ItemKind::Vtable,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: String::new(),
            crate_name: "alloc".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        };
        let vt_body = Body::Vtable(VtableBody {
            item: item(1, 600),
            concrete: t_string,
            trait_ref: Some(def(1, 700)),
            drop_in_place: Some(DirectItemRef {
                item: id_drop_string,
                link_name: s_drop_string,
            }),
            size: 12,
            align: NonZeroU64::new(4).unwrap(),
            methods: vec![VtableMethod::Method(DirectItemRef {
                item: id_write_str,
                link_name: s_write_str,
            })],
        });
        vt_write_item.jir = crate::item::LinkJir::from_decoded(
            ItemSummary::synthetic_available(JsName::from("vt_string_write"), Some(item(1, 600))),
            vt_body,
            crate::jir::origin::OriginTable::empty(mires_object::jir::interns::StrId(0)),
            shared.clone(),
        );

        let n_lower_ok = JsName::new("alloc_to_lower".to_owned());
        let n_upper_ok = JsName::new("alloc_to_upper".to_owned());
        let n_lower_spoof = JsName::new("user_to_lower".to_owned());
        let n_ctu_ok =
            JsName::new("core$clone$impl_0_clone_to_uninit$h0000000000000001".to_owned());
        let n_ctu_noncore =
            JsName::new("core$clone$impl_0_clone_to_uninit$h0000000000000002".to_owned());
        let n_ctu_mismatch =
            JsName::new("core$clone$impl_0_clone_to_uninit$h0000000000000003".to_owned());
        let n_ctu_str =
            JsName::new("core$clone$impl_0_clone_to_uninit$h0000000000000004".to_owned());
        let n_cold = JsName::new("core$intrinsics$cold_path".to_owned());
        let n_js_helper = JsName::new("react_elem_type".to_owned());
        let n_ptr_helper = JsName::new("raw_ptr_helper".to_owned());
        let n_drop_string = JsName::new("core$ptr$drop_glue$string".to_owned());
        let n_drop_item = JsName::new("core$ptr$drop_glue$row".to_owned());
        let n_write_str = JsName::new("alloc$string$write_str".to_owned());
        let n_bytes_caller = JsName::new("bytes_caller".to_owned());
        let n_host_app = JsName::new("host_app".to_owned());
        let n_host_ptr_coupled = JsName::new("host_ptr_coupled".to_owned());
        let n_host_row_box = JsName::new("host_row_box".to_owned());

        let mut item_index = ItemIndex::new();
        let mk_entry = |name: &str, is_core: bool| crate::lower::js::host::ItemEntry {
            name: name.to_owned(),
            params: Some(2),
            result: Some(t_unit),
            arguments: Vec::new(),
            caller_location: false,
            caller_location_def: None,
            is_core,
            is_zst_closure_receiver: false,
            standard: None,
        };
        item_index.insert(id_ctu_ok, mk_entry(n_ctu_ok.as_str(), true));
        item_index.insert(id_ctu_noncore, mk_entry(n_ctu_noncore.as_str(), false));
        item_index.insert(id_ctu_mismatch, mk_entry(n_ctu_mismatch.as_str(), true));
        item_index.insert(id_ctu_str, mk_entry(n_ctu_str.as_str(), true));

        let mut drop_glue = DropGlueIndex::new();
        drop_glue.insert(t_string, n_drop_string.as_str().to_owned());
        drop_glue.insert(t_item, n_drop_item.as_str().to_owned());

        let base_table = BTreeMap::from([
            (JsName::new("vt_string_write".to_owned()), vt_write_item),
            (
                n_lower_ok.clone(),
                mk_test_str_link_item(
                    n_lower_ok.as_str(),
                    f_lower_ok.item,
                    f_lower_ok.sig.clone(),
                    &shared,
                    true,
                ),
            ),
            (
                n_upper_ok.clone(),
                mk_test_str_link_item(
                    n_upper_ok.as_str(),
                    f_upper_ok.item,
                    f_upper_ok.sig.clone(),
                    &shared,
                    false,
                ),
            ),
            (
                n_lower_spoof.clone(),
                mk_test_str_link_item(
                    n_lower_spoof.as_str(),
                    f_lower_spoof.item,
                    f_lower_spoof.sig.clone(),
                    &shared,
                    false,
                ),
            ),
            (
                n_ctu_ok.clone(),
                mk_test_str_link_item(
                    n_ctu_ok.as_str(),
                    f_ctu_ok.item,
                    f_ctu_ok.sig.clone(),
                    &shared,
                    false,
                ),
            ),
            (
                n_ctu_noncore.clone(),
                mk_test_str_link_item(
                    n_ctu_noncore.as_str(),
                    f_ctu_noncore.item,
                    f_ctu_noncore.sig.clone(),
                    &shared,
                    false,
                ),
            ),
            (
                n_ctu_mismatch.clone(),
                mk_test_str_link_item(
                    n_ctu_mismatch.as_str(),
                    f_ctu_mismatch.item,
                    f_ctu_mismatch.sig.clone(),
                    &shared,
                    false,
                ),
            ),
            (
                n_ctu_str.clone(),
                mk_test_str_link_item(
                    n_ctu_str.as_str(),
                    f_ctu_str.item,
                    f_ctu_str.sig.clone(),
                    &shared,
                    false,
                ),
            ),
            (
                n_cold.clone(),
                mk_test_str_link_item(
                    n_cold.as_str(),
                    f_cold.item,
                    f_cold.sig.clone(),
                    &shared,
                    false,
                ),
            ),
            (
                n_js_helper.clone(),
                mk_test_str_link_item(
                    n_js_helper.as_str(),
                    f_js_helper.item,
                    f_js_helper.sig.clone(),
                    &shared,
                    false,
                ),
            ),
            (
                n_ptr_helper.clone(),
                mk_test_str_link_item(
                    n_ptr_helper.as_str(),
                    f_ptr_helper.item,
                    f_ptr_helper.sig.clone(),
                    &shared,
                    false,
                ),
            ),
            (
                n_drop_string.clone(),
                mk_drop_item(
                    n_drop_string.as_str(),
                    id_drop_string,
                    t_string,
                    t_mut_string,
                ),
            ),
            (
                n_drop_item.clone(),
                mk_drop_item(n_drop_item.as_str(), id_drop_item, t_item, t_mut_item),
            ),
            (
                n_write_str.clone(),
                mk_test_str_link_item(
                    n_write_str.as_str(),
                    f_write_str.item,
                    f_write_str.sig.clone(),
                    &shared,
                    false,
                ),
            ),
            (
                n_bytes_caller.clone(),
                mk_test_str_link_item(
                    n_bytes_caller.as_str(),
                    f_bytes_caller.item,
                    f_bytes_caller.sig.clone(),
                    &shared,
                    false,
                ),
            ),
            (
                n_host_app.clone(),
                mk_test_str_link_item(
                    n_host_app.as_str(),
                    f_host_app.item,
                    f_host_app.sig.clone(),
                    &shared,
                    false,
                ),
            ),
            (
                n_host_ptr_coupled.clone(),
                mk_test_str_link_item(
                    n_host_ptr_coupled.as_str(),
                    f_host_ptr_coupled.item,
                    f_host_ptr_coupled.sig.clone(),
                    &shared,
                    false,
                ),
            ),
            (
                n_host_row_box.clone(),
                mk_test_str_link_item(
                    n_host_row_box.as_str(),
                    f_host_row_box.item,
                    f_host_row_box.sig.clone(),
                    &shared,
                    false,
                ),
            ),
        ]);
        let base_funcs = BTreeMap::from([
            (n_lower_ok.clone(), Ok(&f_lower_ok)),
            (n_upper_ok.clone(), Ok(&f_upper_ok)),
            (n_lower_spoof.clone(), Ok(&f_lower_spoof)),
            (n_ctu_ok.clone(), Ok(&f_ctu_ok)),
            (n_ctu_noncore.clone(), Ok(&f_ctu_noncore)),
            (n_ctu_mismatch.clone(), Ok(&f_ctu_mismatch)),
            (n_ctu_str.clone(), Ok(&f_ctu_str)),
            (n_cold, Ok(&f_cold)),
            (n_js_helper, Ok(&f_js_helper)),
            (n_ptr_helper, Ok(&f_ptr_helper)),
            (n_drop_string, Ok(&f_drop_string)),
            (n_drop_item, Ok(&f_drop_item)),
            (n_write_str, Ok(&f_write_str)),
            (n_bytes_caller, Ok(&f_bytes_caller)),
            (n_host_app.clone(), Ok(&f_host_app)),
            (n_host_ptr_coupled.clone(), Ok(&f_host_ptr_coupled)),
            (n_host_row_box.clone(), Ok(&f_host_row_box)),
        ]);

        match compute_host_str_region(HostStrRegionInput {
            table: &base_table,
            funcs: &base_funcs,
            repr_bodies: &BTreeMap::new(),
            item_index: &item_index,
            drop_glue: &drop_glue,
            native_string_enabled: true,
            native_vec_enabled: true,
            string_capacity_observed: false,
        }) {
            HostStrRegion::Partitioned(active) => {
                assert!(
                    active.host_items.contains(&n_lower_ok),
                    "sysroot HostStrToLowercase stays HostUtf16"
                );
                assert!(
                    active.host_items.contains(&n_upper_ok),
                    "sysroot HostStrToUppercase stays HostUtf16"
                );
                assert!(
                    !active.host_items.contains(&n_lower_spoof),
                    "non-sysroot HostStrToLowercase must fail closed"
                );
                assert!(
                    active.host_items.contains(&n_ctu_ok),
                    "authenticated core clone_to_uninit stays HostUtf16"
                );
                assert!(
                    !active.host_items.contains(&n_ctu_noncore),
                    "non-core clone_to_uninit must fail closed"
                );
                assert!(
                    !active.host_items.contains(&n_ctu_mismatch),
                    "mismatched pointee clone_to_uninit must fail closed"
                );
                assert!(
                    !active.host_items.contains(&n_ctu_str),
                    "direct *mut str clone_to_uninit must fail closed"
                );
                assert!(
                    active.host_items.contains(&n_host_app),
                    "string-free cold_path/react_elem_type and noop String drop_glue must NOT taint HostUtf16 app"
                );
                assert!(
                    !active.host_items.contains(&n_host_ptr_coupled),
                    "raw-pointer coupled helper MUST still taint HostUtf16 caller into Bytes"
                );
                assert!(
                    !active.host_items.contains(&n_host_row_box),
                    "non-noop Row drop_glue MUST still taint HostUtf16 boxnew caller into Bytes"
                );
            }
            other => panic!("expected Partitioned HostUtf16, got {other:?}"),
        }

        // Fail-closed negative: adding a Bytes `opaquefromjs(String)` consumer MUST couple
        // `host_app`'s `opaquetojs(String)` into `Bytes` via `opaque_transfer_types`.
        let id_bytes_from_js = item(2, 320);
        let f_bytes_from_js = {
            let mut b = FuncBuilder::new(
                id_bytes_from_js,
                Signature {
                    arguments: vec![t_jsval, t_ref_str],
                    result: t_u32,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let raw = b.param(t_jsval, OriginId(0));
            let s = b.param(t_ref_str, OriginId(0));
            let _recovered = b.op(
                FuncBuilder::ENTRY,
                OpKind::Host {
                    payload: HostPayload::Marker {
                        section: s_opaquefromjs,
                        def: def(3, 802),
                        helpers: Vec::new(),
                    },
                    args: vec![raw],
                },
                t_string,
                OriginId(0),
            );
            let idx = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let byte = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(1, 599),
                        link_name: s_byte_at,
                    },
                    args: vec![s, idx],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::StrByteAt),
                },
                t_u32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(byte)));
            b.finish()
        };
        let n_bytes_from_js = JsName::new("bytes_opaque_from_js".to_owned());
        let mut neg_table = base_table;
        neg_table.insert(
            n_bytes_from_js.clone(),
            mk_test_str_link_item(
                n_bytes_from_js.as_str(),
                f_bytes_from_js.item,
                f_bytes_from_js.sig.clone(),
                &shared,
                false,
            ),
        );
        let mut neg_funcs = base_funcs;
        neg_funcs.insert(n_bytes_from_js, Ok(&f_bytes_from_js));
        match compute_host_str_region(HostStrRegionInput {
            table: &neg_table,
            funcs: &neg_funcs,
            repr_bodies: &BTreeMap::new(),
            item_index: &item_index,
            drop_glue: &drop_glue,
            native_string_enabled: true,
            native_vec_enabled: true,
            string_capacity_observed: false,
        }) {
            HostStrRegion::Partitioned(active) => {
                assert!(
                    !active.host_items.contains(&n_host_app),
                    "Bytes opaquefromjs(String) MUST couple HostUtf16 opaquetojs(String) into Bytes"
                );
            }
            other => panic!("expected Partitioned HostUtf16, got {other:?}"),
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests per-slot VirtualSlotSig separation (including rust-call spread) and all fail-closed negatives"
    )]
    fn wave8_per_slot_virtual_sig_coupling_and_fail_closed_negatives() {
        use std::num::NonZeroU64;
        use std::sync::Arc;

        use mires_jir_ssa::repr::FuncBuilder;
        use mires_object::jir::origin::{CallerLocation, OriginId, SourceFactId};
        use mires_object::jir::semantic::{
            AbiSignature, DirectItemRef, LocalId, Signature, SpreadArgument,
        };
        use mires_object::jir::types::{
            AdtKind, FieldDescriptor, FieldKey, IntWidth, JsFacts, LayoutFacts, NominalAbi,
            PinnedBoundary, StructMeta, TypeDescriptor,
        };
        use mires_object::jir::{Body, VtableBody, VtableMethod};

        let def = |c: u64, h: u64| DefinitionId {
            crate_id: c,
            local_hash: h,
        };
        let item = |c: u64, h: u64| ItemId {
            definition: def(c, h),
            instantiation: 0,
        };
        let mk_plain = |id: TypeId, kind: TypeKind, size: u64| TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, NonZeroU64::new(size.max(1)).unwrap()),
            js: JsFacts::plain(id),
        };

        let def_fn = def(1, 900);
        let def_fn_mut = def(1, 901);

        let mut interns = Interns::default();
        let t_unit = TypeId(1);
        let t_u32 = TypeId(2);
        let t_str = TypeId(3);
        let t_ref_str = TypeId(4);
        let t_panic_info = TypeId(5);
        let t_ref_panic = TypeId(6);
        let t_tuple_ref_str = TypeId(7);
        let t_clos_wf = TypeId(9);
        let t_ref_clos_wf = TypeId(10);
        let t_clos_missing = TypeId(11);
        let t_ref_clos_missing = TypeId(12);
        let t_dyn_fn = TypeId(13);
        let t_ref_dyn_fn = TypeId(14);
        let t_dyn_fn_mut = TypeId(15);
        let t_ref_dyn_fn_mut = TypeId(16);

        let s_panic = interns.intern_str("PanicHookInfo");
        let s_byte_at = interns.intern_str("str_byte_at");
        let s_wf_call = interns.intern_str("word_filter_fn_call");
        let s_wf_bytes_call = interns.intern_str("word_filter_bytes_call");
        let s_vt_fn_mut = interns.intern_str("vt_wf_fn_mut");

        interns.types.insert(TypeDescriptor {
            id: t_unit,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(t_unit),
        });
        interns.types.insert(mk_plain(
            t_u32,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        ));
        interns.types.insert(TypeDescriptor {
            id: t_str,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(t_str),
        });
        interns.types.insert(mk_plain(
            t_ref_str,
            TypeKind::Reference {
                pointee: t_str,
                mutable: false,
            },
            8,
        ));
        interns.types.insert(mk_plain(
            t_panic_info,
            TypeKind::Adt {
                def: def(1, 50),
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_panic,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: t_u32,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            4,
        ));
        interns.types.insert(mk_plain(
            t_ref_panic,
            TypeKind::Reference {
                pointee: t_panic_info,
                mutable: false,
            },
            4,
        ));
        interns.types.insert(mk_plain(
            t_tuple_ref_str,
            TypeKind::Tuple(vec![t_ref_str]),
            8,
        ));
        interns.types.insert(mk_plain(
            t_clos_wf,
            TypeKind::Closure {
                def: def(2, 60),
                upvars: vec![t_ref_str],
                fn_pointer_shim: None,
            },
            8,
        ));
        interns.types.insert(mk_plain(
            t_ref_clos_wf,
            TypeKind::Reference {
                pointee: t_clos_wf,
                mutable: false,
            },
            4,
        ));
        interns.types.insert(mk_plain(
            t_clos_missing,
            TypeKind::Closure {
                def: def(2, 61),
                upvars: vec![t_ref_str],
                fn_pointer_shim: None,
            },
            8,
        ));
        interns.types.insert(mk_plain(
            t_ref_clos_missing,
            TypeKind::Reference {
                pointee: t_clos_missing,
                mutable: false,
            },
            4,
        ));
        interns.types.insert(mk_plain(
            t_dyn_fn,
            TypeKind::Dynamic {
                principal: Some(def_fn),
                auto: Vec::new(),
            },
            0,
        ));
        interns.types.insert(mk_plain(
            t_ref_dyn_fn,
            TypeKind::Reference {
                pointee: t_dyn_fn,
                mutable: false,
            },
            8,
        ));
        interns.types.insert(mk_plain(
            t_dyn_fn_mut,
            TypeKind::Dynamic {
                principal: Some(def_fn_mut),
                auto: Vec::new(),
            },
            0,
        ));
        interns.types.insert(mk_plain(
            t_ref_dyn_fn_mut,
            TypeKind::Reference {
                pointee: t_dyn_fn_mut,
                mutable: false,
            },
            8,
        ));

        let shared = Arc::new(interns);
        let mk_vtable = |name: &str, id: ItemId, vt: VtableBody| {
            let mut it = LinkItem {
                name: JsName::new(name.to_owned()),
                kind: ItemKind::Vtable,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: String::new(),
                crate_name: "test".to_owned(),
                synthesized: None,
                map: ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir: Default::default(),
            };
            it.jir = crate::item::LinkJir::from_decoded(
                ItemSummary::synthetic_available(JsName::from(name), Some(id)),
                Body::Vtable(vt),
                crate::jir::origin::OriginTable::empty(mires_object::jir::interns::StrId(0)),
                shared.clone(),
            );
            it
        };

        // Concrete `Fn::call` for `word_filter` using `"rust-call"` spread tuple `(&str,) -> u32`.
        let id_wf_call = item(2, 100);
        let wf_call_sig = Signature {
            arguments: vec![t_ref_clos_wf, t_tuple_ref_str],
            result: t_u32,
            abi: AbiSignature {
                parameters: 2,
                spread: Some(SpreadArgument {
                    local: LocalId(2),
                    arity: 1,
                }),
                ..AbiSignature::default()
            },
        };
        let f_wf_call = {
            let mut b = FuncBuilder::new(id_wf_call, wf_call_sig.clone());
            let _env = b.param(t_ref_clos_wf, OriginId(0));
            let _arg = b.param(t_ref_str, OriginId(0));
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 7,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(c)));
            b.finish()
        };

        // HostUtf16 unsizer: `&clos_wf -> &dyn Fn` (with concrete `Body::Vtable` in table).
        let id_host_unsize = item(2, 101);
        let f_host_unsize = {
            let mut b = FuncBuilder::new(
                id_host_unsize,
                Signature {
                    arguments: vec![t_ref_clos_wf],
                    result: t_ref_dyn_fn,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let c = b.param(t_ref_clos_wf, OriginId(0));
            let d = b.op(
                FuncBuilder::ENTRY,
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: c,
                    from: t_ref_clos_wf,
                    to: t_ref_dyn_fn,
                },
                t_ref_dyn_fn,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(d)));
            b.finish()
        };

        // HostUtf16 virtual caller: `dyn Fn(&str) -> u32` at slot 3 (spread already splatted).
        let id_host_caller = item(2, 102);
        let f_host_caller = {
            let mut b = FuncBuilder::new(
                id_host_caller,
                Signature {
                    arguments: vec![t_ref_dyn_fn, t_ref_str],
                    result: t_u32,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let f = b.param(t_ref_dyn_fn, OriginId(0));
            let s = b.param(t_ref_str, OriginId(0));
            let r = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Virtual {
                        slot: 3,
                        receiver: t_ref_dyn_fn,
                    },
                    args: vec![f, s],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_u32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
            b.finish()
        };

        // Bytes panic hook caller: `dyn Fn(&PanicHookInfo) -> ()` at slot 3 (disjoint signature!).
        let id_bytes_panic_hook = item(1, 103);
        let f_bytes_panic_hook = {
            let mut b = FuncBuilder::new(
                id_bytes_panic_hook,
                Signature {
                    arguments: vec![t_ref_dyn_fn, t_ref_panic, t_ref_str],
                    result: t_u32,
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                },
            );
            let hook = b.param(t_ref_dyn_fn, OriginId(0));
            let info = b.param(t_ref_panic, OriginId(0));
            let s = b.param(t_ref_str, OriginId(0));
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Virtual {
                        slot: 3,
                        receiver: t_ref_dyn_fn,
                    },
                    args: vec![hook, info],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                OriginId(0),
            );
            let idx = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let byte = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(1, 599),
                        link_name: s_byte_at,
                    },
                    args: vec![s, idx],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::StrByteAt),
                },
                t_u32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(byte)));
            b.finish()
        };

        // Concrete unsizer whose `Body::Vtable` is missing from `table`: MUST fail closed!
        let id_missing_vt_unsize = item(2, 104);
        let f_missing_vt_unsize = {
            let mut b = FuncBuilder::new(
                id_missing_vt_unsize,
                Signature {
                    arguments: vec![t_ref_clos_missing],
                    result: t_ref_dyn_fn,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let c = b.param(t_ref_clos_missing, OriginId(0));
            let d = b.op(
                FuncBuilder::ENTRY,
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: c,
                    from: t_ref_clos_missing,
                    to: t_ref_dyn_fn,
                },
                t_ref_dyn_fn,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(d)));
            b.finish()
        };

        let n_wf_call = JsName::new("word_filter_fn_call".to_owned());
        let n_host_unsize = JsName::new("host_unsize_wf".to_owned());
        let n_host_caller = JsName::new("host_call_wf".to_owned());
        let n_bytes_panic_hook = JsName::new("std_invoke_custom_hook".to_owned());
        let n_missing_vt_unsize = JsName::new("host_unsize_missing_vtable".to_owned());

        let vt_wf = mk_vtable(
            "vt_wf_fn",
            item(2, 700),
            VtableBody {
                item: item(2, 700),
                concrete: t_clos_wf,
                trait_ref: Some(def_fn),
                drop_in_place: None,
                size: 8,
                align: NonZeroU64::new(4).unwrap(),
                methods: vec![VtableMethod::Method(DirectItemRef {
                    item: id_wf_call,
                    link_name: s_wf_call,
                })],
            },
        );

        let base_table = BTreeMap::from([
            (JsName::new("vt_wf_fn".to_owned()), vt_wf),
            (
                n_wf_call.clone(),
                mk_test_str_link_item(
                    n_wf_call.as_str(),
                    id_wf_call,
                    wf_call_sig.clone(),
                    &shared,
                    false,
                ),
            ),
            (
                n_host_unsize.clone(),
                mk_test_str_link_item(
                    n_host_unsize.as_str(),
                    id_host_unsize,
                    f_host_unsize.sig.clone(),
                    &shared,
                    false,
                ),
            ),
            (
                n_host_caller.clone(),
                mk_test_str_link_item(
                    n_host_caller.as_str(),
                    id_host_caller,
                    f_host_caller.sig.clone(),
                    &shared,
                    true,
                ),
            ),
            (
                n_bytes_panic_hook.clone(),
                mk_test_str_link_item(
                    n_bytes_panic_hook.as_str(),
                    id_bytes_panic_hook,
                    f_bytes_panic_hook.sig.clone(),
                    &shared,
                    false,
                ),
            ),
        ]);
        let base_funcs = BTreeMap::from([
            (n_wf_call.clone(), Ok(&f_wf_call)),
            (n_host_unsize.clone(), Ok(&f_host_unsize)),
            (n_host_caller.clone(), Ok(&f_host_caller)),
            (n_bytes_panic_hook.clone(), Ok(&f_bytes_panic_hook)),
        ]);

        // Case 1 (positive): disjoint `dyn Fn(&PanicHookInfo)` does NOT taint `dyn Fn(&str) -> u32`.
        match compute_host_str_region(HostStrRegionInput {
            table: &base_table,
            funcs: &base_funcs,
            repr_bodies: &BTreeMap::new(),
            item_index: &ItemIndex::new(),
            drop_glue: &DropGlueIndex::new(),
            native_string_enabled: true,
            native_vec_enabled: true,
            string_capacity_observed: false,
        }) {
            HostStrRegion::Partitioned(active) => {
                assert!(active.host_items.contains(&n_wf_call));
                assert!(active.host_items.contains(&n_host_unsize));
                assert!(active.host_items.contains(&n_host_caller));
                assert!(!active.host_items.contains(&n_bytes_panic_hook));
            }
            other => panic!("expected Partitioned HostUtf16, got {other:?}"),
        }

        // Case 1b (fail-closed negative): adding an unsizer whose concrete `Body::Vtable` is
        // missing from `table` MUST fail closed on that unsizer (and on `Fn` since the missing
        // vtable's slot signatures are unknown).
        let mut missing_table = base_table.clone();
        missing_table.insert(
            n_missing_vt_unsize.clone(),
            mk_test_str_link_item(
                n_missing_vt_unsize.as_str(),
                id_missing_vt_unsize,
                f_missing_vt_unsize.sig.clone(),
                &shared,
                false,
            ),
        );
        let mut missing_funcs = base_funcs.clone();
        missing_funcs.insert(n_missing_vt_unsize.clone(), Ok(&f_missing_vt_unsize));
        if let HostStrRegion::Partitioned(active) = compute_host_str_region(HostStrRegionInput {
            table: &missing_table,
            funcs: &missing_funcs,
            repr_bodies: &BTreeMap::new(),
            item_index: &ItemIndex::new(),
            drop_glue: &DropGlueIndex::new(),
            native_string_enabled: true,
            native_vec_enabled: true,
            string_capacity_observed: false,
        }) {
            assert!(
                !active.host_items.contains(&n_missing_vt_unsize),
                "unsizer whose concrete Body::Vtable is missing must fail closed to Bytes"
            );
            assert!(
                !active.host_items.contains(&n_host_caller),
                "missing Body::Vtable on Bytes-reached Fn must fail closed to coarse principal"
            );
        }

        // Case 2 (fail-closed negative): a Bytes caller invoking the MATCHING `dyn Fn(&str) -> u32`
        // slot 3 signature MUST taint `wf_call`, `host_unsize_wf`, and `host_call_wf`.
        let id_bytes_same_sig = item(2, 110);
        let f_bytes_same_sig = {
            let mut b = FuncBuilder::new(
                id_bytes_same_sig,
                Signature {
                    arguments: vec![t_ref_dyn_fn, t_ref_str],
                    result: t_u32,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let f = b.param(t_ref_dyn_fn, OriginId(0));
            let s = b.param(t_ref_str, OriginId(0));
            let _r = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Virtual {
                        slot: 3,
                        receiver: t_ref_dyn_fn,
                    },
                    args: vec![f, s],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_u32,
                OriginId(0),
            );
            let idx = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let byte = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(1, 599),
                        link_name: s_byte_at,
                    },
                    args: vec![s, idx],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::StrByteAt),
                },
                t_u32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(byte)));
            b.finish()
        };
        let n_bytes_same_sig = JsName::new("bytes_same_slot_sig".to_owned());
        let mut same_table = base_table.clone();
        same_table.insert(
            n_bytes_same_sig.clone(),
            mk_test_str_link_item(
                n_bytes_same_sig.as_str(),
                id_bytes_same_sig,
                f_bytes_same_sig.sig.clone(),
                &shared,
                false,
            ),
        );
        let mut same_funcs = base_funcs.clone();
        same_funcs.insert(n_bytes_same_sig, Ok(&f_bytes_same_sig));
        if let HostStrRegion::Partitioned(active) = compute_host_str_region(HostStrRegionInput {
            table: &same_table,
            funcs: &same_funcs,
            repr_bodies: &BTreeMap::new(),
            item_index: &ItemIndex::new(),
            drop_glue: &DropGlueIndex::new(),
            native_string_enabled: true,
            native_vec_enabled: true,
            string_capacity_observed: false,
        }) {
            assert!(!active.host_items.contains(&n_wf_call));
            assert!(!active.host_items.contains(&n_host_unsize));
            assert!(!active.host_items.contains(&n_host_caller));
        }

        // Case 3 (fail-closed negative): Bytes vtable method MUST taint exact-sig caller,
        // concrete unsizer, AND coarse `#[track_caller]` virtual caller on `Fn`.
        let id_wf_bytes = item(2, 120);
        let f_wf_bytes = {
            let mut b = FuncBuilder::new(id_wf_bytes, wf_call_sig.clone());
            let _env = b.param(t_ref_clos_wf, OriginId(0));
            let s = b.param(t_ref_str, OriginId(0));
            let idx = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let byte = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(1, 599),
                        link_name: s_byte_at,
                    },
                    args: vec![s, idx],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::StrByteAt),
                },
                t_u32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(byte)));
            b.finish()
        };
        let id_coarse_caller = item(2, 121);
        let f_coarse_caller = {
            let mut b = FuncBuilder::new(
                id_coarse_caller,
                Signature {
                    arguments: vec![t_ref_dyn_fn, t_ref_panic],
                    result: t_unit,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let f = b.param(t_ref_dyn_fn, OriginId(0));
            let p = b.param(t_ref_panic, OriginId(0));
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Virtual {
                        slot: 3,
                        receiver: t_ref_dyn_fn,
                    },
                    args: vec![f, p],
                    track_caller: CallerLocation::Site(SourceFactId(0)),
                    semantic: CallSemantic::Ordinary,
                },
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish()
        };
        let n_wf_bytes = JsName::new("word_filter_bytes_call".to_owned());
        let n_coarse_caller = JsName::new("coarse_track_caller_virtual".to_owned());
        let mut bmeth_table = base_table.clone();
        bmeth_table.insert(
            JsName::new("vt_wf_fn".to_owned()),
            mk_vtable(
                "vt_wf_fn",
                item(2, 700),
                VtableBody {
                    item: item(2, 700),
                    concrete: t_clos_wf,
                    trait_ref: Some(def_fn),
                    drop_in_place: None,
                    size: 8,
                    align: NonZeroU64::new(4).unwrap(),
                    methods: vec![VtableMethod::Method(DirectItemRef {
                        item: id_wf_bytes,
                        link_name: s_wf_bytes_call,
                    })],
                },
            ),
        );
        bmeth_table.insert(
            n_wf_bytes.clone(),
            mk_test_str_link_item(
                n_wf_bytes.as_str(),
                id_wf_bytes,
                wf_call_sig,
                &shared,
                false,
            ),
        );
        bmeth_table.insert(
            n_coarse_caller.clone(),
            mk_test_str_link_item(
                n_coarse_caller.as_str(),
                id_coarse_caller,
                f_coarse_caller.sig.clone(),
                &shared,
                false,
            ),
        );
        let mut bmeth_funcs = base_funcs.clone();
        bmeth_funcs.insert(n_wf_bytes, Ok(&f_wf_bytes));
        bmeth_funcs.insert(n_coarse_caller.clone(), Ok(&f_coarse_caller));
        if let HostStrRegion::Partitioned(active) = compute_host_str_region(HostStrRegionInput {
            table: &bmeth_table,
            funcs: &bmeth_funcs,
            repr_bodies: &BTreeMap::new(),
            item_index: &ItemIndex::new(),
            drop_glue: &DropGlueIndex::new(),
            native_string_enabled: true,
            native_vec_enabled: true,
            string_capacity_observed: false,
        }) {
            assert!(!active.host_items.contains(&n_host_unsize));
            assert!(!active.host_items.contains(&n_host_caller));
            assert!(
                !active.host_items.contains(&n_coarse_caller),
                "coarse #[track_caller] virtual caller on Fn MUST fail closed when a Fn vtable is Bytes"
            );
        }

        // Case 4 (fail-closed negative): supertrait `TraitVPtr` upcast edge (`Fn -> FnMut`) with
        // a Bytes `FnMut` virtual call MUST fail closed and taint `vt_wf_fn` + `host_call_wf`.
        let id_bytes_fn_mut = item(1, 130);
        let f_bytes_fn_mut = {
            let mut b = FuncBuilder::new(
                id_bytes_fn_mut,
                Signature {
                    arguments: vec![t_ref_dyn_fn_mut, t_ref_panic, t_ref_str],
                    result: t_u32,
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                },
            );
            let f = b.param(t_ref_dyn_fn_mut, OriginId(0));
            let p = b.param(t_ref_panic, OriginId(0));
            let s = b.param(t_ref_str, OriginId(0));
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Virtual {
                        slot: 3,
                        receiver: t_ref_dyn_fn_mut,
                    },
                    args: vec![f, p],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                OriginId(0),
            );
            let idx = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let byte = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(1, 599),
                        link_name: s_byte_at,
                    },
                    args: vec![s, idx],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::StrByteAt),
                },
                t_u32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(byte)));
            b.finish()
        };
        let n_bytes_fn_mut = JsName::new("bytes_supertrait_fn_mut_caller".to_owned());
        let mut upcast_table = base_table;
        upcast_table.insert(
            JsName::new("vt_wf_fn_mut".to_owned()),
            mk_vtable(
                "vt_wf_fn_mut",
                item(2, 701),
                VtableBody {
                    item: item(2, 701),
                    concrete: t_clos_wf,
                    trait_ref: Some(def_fn_mut),
                    drop_in_place: None,
                    size: 8,
                    align: NonZeroU64::new(4).unwrap(),
                    methods: Vec::new(),
                },
            ),
        );
        upcast_table.insert(
            JsName::new("vt_wf_fn".to_owned()),
            mk_vtable(
                "vt_wf_fn",
                item(2, 700),
                VtableBody {
                    item: item(2, 700),
                    concrete: t_clos_wf,
                    trait_ref: Some(def_fn),
                    drop_in_place: None,
                    size: 8,
                    align: NonZeroU64::new(4).unwrap(),
                    methods: vec![
                        VtableMethod::Method(DirectItemRef {
                            item: id_wf_call,
                            link_name: s_wf_call,
                        }),
                        VtableMethod::TraitVPtr(s_vt_fn_mut),
                    ],
                },
            ),
        );
        upcast_table.insert(
            n_bytes_fn_mut.clone(),
            mk_test_str_link_item(
                n_bytes_fn_mut.as_str(),
                id_bytes_fn_mut,
                f_bytes_fn_mut.sig.clone(),
                &shared,
                false,
            ),
        );
        let mut upcast_funcs = base_funcs;
        upcast_funcs.insert(n_bytes_fn_mut, Ok(&f_bytes_fn_mut));
        if let HostStrRegion::Partitioned(active) = compute_host_str_region(HostStrRegionInput {
            table: &upcast_table,
            funcs: &upcast_funcs,
            repr_bodies: &BTreeMap::new(),
            item_index: &ItemIndex::new(),
            drop_glue: &DropGlueIndex::new(),
            native_string_enabled: true,
            native_vec_enabled: true,
            string_capacity_observed: false,
        }) {
            assert!(!active.host_items.contains(&n_wf_call));
            assert!(!active.host_items.contains(&n_host_unsize));
            assert!(!active.host_items.contains(&n_host_caller));
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "builds post-Phase-O SSA loop with block-parameter cursor phis and negative return-escape variant"
    )]
    fn classify_host_bstr_find_char_survives_ssa_block_param_phis_and_fails_closed_on_escape() {
        use mires_jir_ssa::repr::{BlockTarget, SwitchCase};
        use mires_object::jir::semantic::BinaryOp;

        let mut interns = Interns::default();
        let sized = |s: u64, a: u64| LayoutFacts::sized(s, std::num::NonZeroU64::new(a).unwrap());
        let plain = |id: TypeId, kind: TypeKind, s: u64, a: u64| TypeDescriptor {
            id,
            name: None,
            kind,
            layout: sized(s, a),
            js: JsFacts::plain(id),
        };
        let t_u8 = TypeId(1);
        let t_u32 = TypeId(2);
        let t_char = TypeId(3);
        let t_str = TypeId(4);
        let t_ref_str = TypeId(5);
        let t_raw_u8 = TypeId(6);
        let t_slice_u8 = TypeId(7);
        let t_raw_slice_u8 = TypeId(8);
        let t_unit = TypeId(9);
        interns.types.insert(plain(
            t_u8,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
            1,
        ));
        interns.types.insert(plain(
            t_u32,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            4,
        ));
        interns.types.insert(plain(t_char, TypeKind::Char, 4, 4));
        interns.types.insert(plain(t_str, TypeKind::Str, 0, 1));
        interns.types.insert(plain(
            t_ref_str,
            TypeKind::Reference {
                pointee: t_str,
                mutable: false,
            },
            8,
            4,
        ));
        interns.types.insert(plain(
            t_raw_u8,
            TypeKind::RawPointer {
                pointee: t_u8,
                mutable: false,
            },
            4,
            4,
        ));
        interns
            .types
            .insert(plain(t_slice_u8, TypeKind::Slice(t_u8), 0, 1));
        interns.types.insert(plain(
            t_raw_slice_u8,
            TypeKind::RawPointer {
                pointee: t_slice_u8,
                mutable: false,
            },
            8,
            4,
        ));
        interns
            .types
            .insert(plain(t_unit, TypeKind::Tuple(Vec::new()), 0, 1));

        let s_find_char = interns.intern_str("core$str$pattern$mires_str_find_char");
        let callee_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 901,
            },
            instantiation: 901,
        };

        let build_loop = |escape_cursor: bool| -> (Func, Vec<ValueId>, Option<ValueId>) {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: if escape_cursor { 903 } else { 902 },
                    },
                    instantiation: if escape_cursor { 903 } else { 902 },
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                    arguments: vec![t_ref_str, t_raw_u8, t_u32],
                    result: if escape_cursor { t_u32 } else { t_unit },
                },
            );
            let s = b.param(t_ref_str, OriginId(0));
            let base_ptr = b.param(t_raw_u8, OriginId(0));
            let total_len = b.param(t_u32, OriginId(0));
            let bb_loop = b.block();
            let bb_found = b.block();
            let bb_done = b.block();
            let c0 = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let c1 = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let space = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: u128::from(b' '),
                    width: IntWidth::W32,
                }),
                t_char,
                OriginId(0),
            );
            b.terminate(
                FuncBuilder::ENTRY,
                RTerm::Goto(BlockTarget::new(bb_loop, vec![c0, c0])),
            );

            // Loop header with SSA block params (search_start, slice_start) matching post-Phase-O
            // `str::split(' ')` after `mem2reg` eliminates the local searcher cell.
            let p_search = b.block_param(bb_loop, t_u32, OriginId(0));
            let p_start = b.block_param(bb_loop, t_u32, OriginId(0));
            let call_args = vec![s, p_search, total_len, space];
            let found = b.op(
                bb_loop,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: callee_id,
                        link_name: s_find_char,
                    },
                    args: call_args.clone(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::BstrFindChar),
                },
                t_u32,
                OriginId(0),
            );
            b.terminate(
                bb_loop,
                RTerm::Switch {
                    scrut: found,
                    scrut_ty: t_u32,
                    cases: vec![SwitchCase::new(
                        u128::from(u32::MAX),
                        BlockTarget::new(bb_done, vec![p_start]),
                    )],
                    default: BlockTarget::bare(bb_found),
                },
            );

            // Found branch: step cursor `next = found + 1`, slice `base_ptr.offset(p_start)` of
            // length `found - p_start`, and loop back passing `(next, next)` via `Goto` args.
            let next = b.op(
                bb_found,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: found,
                    r: c1,
                    ty: t_u32,
                },
                t_u32,
                OriginId(0),
            );
            let seg_len = b.op(
                bb_found,
                OpKind::Binary {
                    op: BinaryOp::Sub,
                    l: found,
                    r: p_start,
                    ty: t_u32,
                },
                t_u32,
                OriginId(0),
            );
            let seg_ptr = b.op(
                bb_found,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: base_ptr,
                    r: p_start,
                    ty: t_raw_u8,
                },
                t_raw_u8,
                OriginId(0),
            );
            let _seg = b.op(
                bb_found,
                OpKind::SliceView {
                    ptr: seg_ptr,
                    len: seg_len,
                },
                t_raw_slice_u8,
                OriginId(0),
            );
            b.terminate(
                bb_found,
                RTerm::Goto(BlockTarget::new(bb_loop, vec![next, next])),
            );

            let p_done_start = b.block_param(bb_done, t_u32, OriginId(0));
            if escape_cursor {
                b.terminate(bb_done, RTerm::Return(Some(p_done_start)));
            } else {
                let tail_len = b.op(
                    bb_done,
                    OpKind::Binary {
                        op: BinaryOp::Sub,
                        l: total_len,
                        r: p_done_start,
                        ty: t_u32,
                    },
                    t_u32,
                    OriginId(0),
                );
                let tail_ptr = b.op(
                    bb_done,
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: base_ptr,
                        r: p_done_start,
                        ty: t_raw_u8,
                    },
                    t_raw_u8,
                    OriginId(0),
                );
                let _tail = b.op(
                    bb_done,
                    OpKind::SliceView {
                        ptr: tail_ptr,
                        len: tail_len,
                    },
                    t_raw_slice_u8,
                    OriginId(0),
                );
                b.terminate(bb_done, RTerm::Return(None));
            }
            (b.finish(), call_args, Some(found))
        };

        let (f_ok, args_ok, res_ok) = build_loop(false);
        assert_eq!(
            classify_host_bstr_find_char(&f_ok, &interns, &args_ok, res_ok),
            Some(HostBstrFindCharKind::InternalUtf8Search),
            "post-Phase-O SSA block-param loop cursor must remain InternalUtf8Search"
        );

        let (f_escape, args_escape, res_escape) = build_loop(true);
        assert_eq!(
            classify_host_bstr_find_char(&f_escape, &interns, &args_escape, res_escape),
            None,
            "returning block-param UTF-8 byte cursor MUST fail closed to None"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies array-to-slice, same-pointee, dyn addr_eq/downcast PtrToPtr, and Pass 4 str-hash bridging with fail-closed negatives"
    )]
    fn wave9a_dyn_coercions_downcast_addr_eq_and_str_hash_bridging_fail_closed() {
        let (mut interns, t_unit, t_u32, t_bool, t_ref_str, _t_string, _t_ref_mut_string) =
            mk_str_interns();
        let sized = |s: u64, a: u64| LayoutFacts::sized(s, std::num::NonZeroU64::new(a).unwrap());
        let plain = |id: TypeId, kind: TypeKind, s: u64, a: u64| TypeDescriptor {
            id,
            name: None,
            kind,
            layout: sized(s, a),
            js: JsFacts::plain(id),
        };
        let s_vnode = interns.intern_str("VNode");
        let s_cb = interns.intern_str("cb");
        let s_rc = interns.intern_str("Rc");
        let s_ptr = interns.intern_str("ptr");
        let s_concrete = interns.intern_str("ConcreteStr");
        let s_text = interns.intern_str("text");

        let def_any = DefinitionId {
            crate_id: 2,
            local_hash: 700,
        };
        let def_vnode = DefinitionId {
            crate_id: 9,
            local_hash: 701,
        };
        let def_rc = DefinitionId {
            crate_id: 2,
            local_hash: 702,
        };
        let def_concrete = DefinitionId {
            crate_id: 9,
            local_hash: 703,
        };

        let t_u8 = TypeId(20);
        let t_dyn_any = TypeId(21);
        let t_ref_dyn_any = TypeId(22);
        let t_raw_dyn_any = TypeId(23);
        let t_raw_unit = TypeId(24);
        let t_raw_u8 = TypeId(25);
        let t_raw_str = TypeId(26);
        let t_vnode = TypeId(27);
        let t_arr_vnode = TypeId(28);
        let t_slice_vnode = TypeId(29);
        let t_ref_arr_vnode = TypeId(30);
        let t_ref_slice_vnode = TypeId(31);
        let t_raw_arr_vnode = TypeId(32);
        let t_raw_slice_vnode = TypeId(33);
        let t_rc_arr_vnode = TypeId(34);
        let t_rc_slice_vnode = TypeId(35);
        let t_mut_vnode = TypeId(36);
        let t_raw_vnode = TypeId(37);
        let t_concrete = TypeId(38);
        let t_raw_concrete = TypeId(39);
        let t_slice_u8 = TypeId(40);
        let t_ref_slice_u8 = TypeId(41);

        interns.types.insert(plain(
            t_u8,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
            1,
        ));
        interns.types.insert(TypeDescriptor {
            id: t_dyn_any,
            name: None,
            kind: TypeKind::Dynamic {
                principal: Some(def_any),
                auto: Vec::new(),
            },
            layout: LayoutFacts::unknown(false),
            js: JsFacts::plain(t_dyn_any),
        });
        interns.types.insert(plain(
            t_ref_dyn_any,
            TypeKind::Reference {
                pointee: t_dyn_any,
                mutable: false,
            },
            8,
            4,
        ));
        interns.types.insert(plain(
            t_raw_dyn_any,
            TypeKind::RawPointer {
                pointee: t_dyn_any,
                mutable: false,
            },
            8,
            4,
        ));
        interns.types.insert(plain(
            t_raw_unit,
            TypeKind::RawPointer {
                pointee: t_unit,
                mutable: false,
            },
            4,
            4,
        ));
        interns.types.insert(plain(
            t_raw_u8,
            TypeKind::RawPointer {
                pointee: t_u8,
                mutable: false,
            },
            4,
            4,
        ));
        interns.types.insert(plain(
            t_raw_str,
            TypeKind::RawPointer {
                pointee: TypeId(4),
                mutable: false,
            },
            8,
            4,
        ));
        interns.types.insert(plain(
            t_vnode,
            TypeKind::Adt {
                def: def_vnode,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_vnode,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_cb),
                        ty: t_ref_dyn_any,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            8,
            4,
        ));
        interns.types.insert(plain(
            t_arr_vnode,
            TypeKind::Array {
                element: t_vnode,
                length: 2,
            },
            16,
            4,
        ));
        interns.types.insert(TypeDescriptor {
            id: t_slice_vnode,
            name: None,
            kind: TypeKind::Slice(t_vnode),
            layout: LayoutFacts::unknown(false),
            js: JsFacts::plain(t_slice_vnode),
        });
        interns.types.insert(plain(
            t_ref_arr_vnode,
            TypeKind::Reference {
                pointee: t_arr_vnode,
                mutable: false,
            },
            4,
            4,
        ));
        interns.types.insert(plain(
            t_ref_slice_vnode,
            TypeKind::Reference {
                pointee: t_slice_vnode,
                mutable: false,
            },
            8,
            4,
        ));
        interns.types.insert(plain(
            t_raw_arr_vnode,
            TypeKind::RawPointer {
                pointee: t_arr_vnode,
                mutable: false,
            },
            4,
            4,
        ));
        interns.types.insert(plain(
            t_raw_slice_vnode,
            TypeKind::RawPointer {
                pointee: t_slice_vnode,
                mutable: false,
            },
            8,
            4,
        ));
        let mk_rc = |id: TypeId, inner: TypeId| {
            plain(
                id,
                TypeKind::Adt {
                    def: def_rc,
                    args: vec![inner],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_rc,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_ptr),
                            ty: t_raw_unit,
                            offset: 0,
                        }]),
                        meta: StructMeta {
                            candidate: StructCandidate::Rc(
                                mires_object::jir::types::HeapAllocator::Global,
                            ),
                            ..StructMeta::default()
                        },
                    },
                },
                8,
                4,
            )
        };
        interns.types.insert(mk_rc(t_rc_arr_vnode, t_arr_vnode));
        interns.types.insert(mk_rc(t_rc_slice_vnode, t_slice_vnode));
        interns.types.insert(plain(
            t_mut_vnode,
            TypeKind::Reference {
                pointee: t_vnode,
                mutable: true,
            },
            4,
            4,
        ));
        interns.types.insert(plain(
            t_raw_vnode,
            TypeKind::RawPointer {
                pointee: t_vnode,
                mutable: false,
            },
            4,
            4,
        ));
        interns.types.insert(plain(
            t_concrete,
            TypeKind::Adt {
                def: def_concrete,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_concrete,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_text),
                        ty: t_ref_str,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            8,
            4,
        ));
        interns.types.insert(plain(
            t_raw_concrete,
            TypeKind::RawPointer {
                pointee: t_concrete,
                mutable: false,
            },
            4,
            4,
        ));
        interns.types.insert(TypeDescriptor {
            id: t_slice_u8,
            name: None,
            kind: TypeKind::Slice(t_u8),
            layout: LayoutFacts::unknown(false),
            js: JsFacts::plain(t_slice_u8),
        });
        interns.types.insert(plain(
            t_ref_slice_u8,
            TypeKind::Reference {
                pointee: t_slice_u8,
                mutable: false,
            },
            8,
            4,
        ));

        // 1. Array-to-slice and same-pointee coercions on types transitively containing `dyn`
        //    must stay `Agrees`, while unrelated `dyn`-mentioning coercions still fail closed.
        assert_eq!(
            classify_pointer_coercion(&interns.types, t_ref_arr_vnode, t_ref_slice_vnode),
            PointerCoercionEffect::Agrees,
            "&[VNode; 2] -> &[VNode] must not taint to Bytes"
        );
        assert_eq!(
            classify_pointer_coercion(&interns.types, t_raw_arr_vnode, t_raw_slice_vnode),
            PointerCoercionEffect::Agrees,
            "*const [VNode; 2] -> *const [VNode] must not taint to Bytes"
        );
        assert_eq!(
            classify_pointer_coercion(&interns.types, t_rc_arr_vnode, t_rc_slice_vnode),
            PointerCoercionEffect::Agrees,
            "Rc<[VNode; 2]> -> Rc<[VNode]> must not taint to Bytes"
        );
        assert_eq!(
            classify_pointer_coercion(&interns.types, t_mut_vnode, t_raw_vnode),
            PointerCoercionEffect::Agrees,
            "&mut VNode -> *const VNode must not taint to Bytes"
        );
        assert_eq!(
            classify_pointer_coercion(&interns.types, t_ref_arr_vnode, t_ref_slice_u8),
            PointerCoercionEffect::RequiresBytes,
            "mismatched-element &[VNode; 2] -> &[u8] mentioning dyn must still fail closed"
        );
        assert_eq!(
            classify_pointer_coercion(&interns.types, t_raw_vnode, t_raw_u8),
            PointerCoercionEffect::RequiresBytes,
            "mismatched-pointee *const VNode -> *const u8 mentioning dyn must still fail closed"
        );

        // 2. `*const dyn Any -> *const ()` (`core::ptr::addr_eq`) stays HostUtf16 only when
        //    strictly compared, and fails closed when returned or cast to `*const u8`.
        let mk_item = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: h,
            },
            instantiation: 0,
        };
        let f_addr_eq = {
            let mut b = FuncBuilder::new(
                mk_item(801),
                Signature {
                    arguments: vec![t_raw_dyn_any, t_raw_dyn_any],
                    result: t_bool,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let a = b.param(t_raw_dyn_any, OriginId(0));
            let c = b.param(t_raw_dyn_any, OriginId(0));
            let pa = b.op(
                FuncBuilder::ENTRY,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: a,
                    from: t_raw_dyn_any,
                    to: t_raw_unit,
                },
                t_raw_unit,
                OriginId(0),
            );
            let pc = b.op(
                FuncBuilder::ENTRY,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: c,
                    from: t_raw_dyn_any,
                    to: t_raw_unit,
                },
                t_raw_unit,
                OriginId(0),
            );
            let eq = b.op(
                FuncBuilder::ENTRY,
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: pa,
                    r: pc,
                    ty: t_raw_unit,
                },
                t_bool,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(eq)));
            b.finish()
        };
        assert!(
            !func_locally_requires_bytes(&f_addr_eq, &interns),
            "addr_eq (*const dyn Any -> *const () compared by Eq) must not require Bytes"
        );

        let f_escape_unit = {
            let mut b = FuncBuilder::new(
                mk_item(802),
                Signature {
                    arguments: vec![t_raw_dyn_any],
                    result: t_raw_unit,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let a = b.param(t_raw_dyn_any, OriginId(0));
            let pa = b.op(
                FuncBuilder::ENTRY,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: a,
                    from: t_raw_dyn_any,
                    to: t_raw_unit,
                },
                t_raw_unit,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(pa)));
            b.finish()
        };
        assert!(
            func_locally_requires_bytes(&f_escape_unit, &interns),
            "escaping *const dyn Any -> *const () MUST fail closed to Bytes"
        );

        // 3. `*const dyn Any -> *const Concrete` (`Any::downcast_ref`) couples `(Any, Concrete)`
        //    without unconditionally forcing Bytes, while byte/str pointees fail closed.
        assert_eq!(
            classify_dyn_downcast_ptr_cast(
                &interns.types,
                &interns,
                CastKind::PtrToPtr,
                t_raw_dyn_any,
                t_raw_concrete
            ),
            Some((Some(def_any), t_concrete))
        );
        assert_eq!(
            classify_dyn_downcast_ptr_cast(
                &interns.types,
                &interns,
                CastKind::PtrToPtr,
                t_raw_dyn_any,
                t_raw_u8
            ),
            None
        );
        assert_eq!(
            classify_dyn_downcast_ptr_cast(
                &interns.types,
                &interns,
                CastKind::PtrToPtr,
                t_raw_dyn_any,
                t_raw_str
            ),
            None
        );
        let f_downcast = {
            let mut b = FuncBuilder::new(
                mk_item(803),
                Signature {
                    arguments: vec![t_raw_dyn_any],
                    result: t_raw_concrete,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let a = b.param(t_raw_dyn_any, OriginId(0));
            let p = b.op(
                FuncBuilder::ENTRY,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: a,
                    from: t_raw_dyn_any,
                    to: t_raw_concrete,
                },
                t_raw_concrete,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(p)));
            b.finish()
        };
        assert!(
            !func_locally_requires_bytes(&f_downcast, &interns),
            "Any::downcast_ref (*const dyn Any -> *const Concrete) must not unconditionally require Bytes"
        );

        let f_bad_byte_cast = {
            let mut b = FuncBuilder::new(
                mk_item(804),
                Signature {
                    arguments: vec![t_raw_dyn_any],
                    result: t_raw_u8,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let a = b.param(t_raw_dyn_any, OriginId(0));
            let p = b.op(
                FuncBuilder::ENTRY,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: a,
                    from: t_raw_dyn_any,
                    to: t_raw_u8,
                },
                t_raw_u8,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(p)));
            b.finish()
        };
        assert!(
            func_locally_requires_bytes(&f_bad_byte_cast, &interns),
            "*const dyn Any -> *const u8 MUST fail closed to Bytes"
        );

        // 4. Pass 4 stdlib `Hasher::write_str` `$h2b` bridging preserves HostUtf16 in a looping
        //    exported caller while non-hash callees or `&str`-returning hash names still taint.
        let sym_hash = interns.intern_str("core$hash$Hasher$write_str$h0123456789abcdef");
        let sym_non_hash = interns.intern_str("user$bytes_sink");
        let sym_byte_at = interns.intern_str("str_byte_at");
        let hash_id = mk_item(810);
        let non_hash_id = mk_item(811);
        let export_id = mk_item(812);
        let byte_at_id = mk_item(813);

        let mk_sink_fn = |id: ItemId, ret_ty: TypeId| {
            let sig = Signature {
                arguments: vec![t_ref_str],
                result: ret_ty,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            };
            let mut hb = FuncBuilder::new(id, sig);
            let hs = hb.param(t_ref_str, OriginId(0));
            let idx = hb.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let _ = hb.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: byte_at_id,
                        link_name: sym_byte_at,
                    },
                    args: vec![hs, idx],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::StrByteAt),
                },
                t_u32,
                OriginId(0),
            );
            let ret = if ret_ty == t_ref_str { Some(hs) } else { None };
            hb.terminate(FuncBuilder::ENTRY, RTerm::Return(ret));
            hb.finish()
        };

        let hash_func = mk_sink_fn(hash_id, t_unit);
        let hash_str_ret_func = mk_sink_fn(hash_id, t_ref_str);
        let non_hash_func = mk_sink_fn(non_hash_id, t_unit);

        let mk_loop_caller = |callee_id: ItemId,
                              callee_sym: mires_object::jir::interns::StrId,
                              callee_ret: TypeId| {
            let sig = Signature {
                arguments: vec![t_u32, t_ref_str],
                result: t_ref_str,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            };
            let mut cb = FuncBuilder::new(export_id, sig);
            let n = cb.param(t_u32, OriginId(0));
            let s = cb.param(t_ref_str, OriginId(0));
            let hdr = cb.block();
            let iter_v = cb.block_param(hdr, t_u32, OriginId(0));
            let body = cb.block();
            let exit = cb.block();
            cb.terminate(
                FuncBuilder::ENTRY,
                RTerm::Goto(BlockTarget::new(hdr, vec![n])),
            );
            cb.terminate(
                hdr,
                RTerm::Switch {
                    scrut: iter_v,
                    scrut_ty: t_u32,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::bare(body),
                },
            );
            let _ = cb.op(
                body,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: callee_id,
                        link_name: callee_sym,
                    },
                    args: vec![s],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                callee_ret,
                OriginId(0),
            );
            let one = cb.op(
                body,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let next = cb.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Sub,
                    l: iter_v,
                    r: one,
                    ty: t_u32,
                },
                t_u32,
                OriginId(0),
            );
            cb.terminate(body, RTerm::Goto(BlockTarget::new(hdr, vec![next])));
            cb.terminate(exit, RTerm::Return(Some(s)));
            cb.finish()
        };

        let caller_hash = mk_loop_caller(hash_id, sym_hash, t_unit);
        let caller_hash_str_ret = mk_loop_caller(hash_id, sym_hash, t_ref_str);
        let caller_non_hash = mk_loop_caller(non_hash_id, sym_non_hash, t_unit);
        let shared = Arc::new(interns);
        let export_name = JsName::new("export_parse".to_owned());
        let hash_name = JsName::new("core$hash$Hasher$write_str$h0123456789abcdef".to_owned());
        let non_hash_name = JsName::new("user$bytes_sink".to_owned());

        let run_case = |callee_name: &JsName, callee_func: &Func, caller: &Func| {
            let table = BTreeMap::from([
                (
                    export_name.clone(),
                    mk_test_str_link_item(
                        export_name.as_str(),
                        caller.item,
                        caller.sig.clone(),
                        &shared,
                        true,
                    ),
                ),
                (
                    callee_name.clone(),
                    mk_test_str_link_item(
                        callee_name.as_str(),
                        callee_func.item,
                        callee_func.sig.clone(),
                        &shared,
                        false,
                    ),
                ),
            ]);
            let funcs = BTreeMap::from([
                (export_name.clone(), Ok(caller)),
                (callee_name.clone(), Ok(callee_func)),
            ]);
            compute_host_str_region(HostStrRegionInput {
                table: &table,
                funcs: &funcs,
                repr_bodies: &BTreeMap::new(),
                item_index: &ItemIndex::new(),
                drop_glue: &DropGlueIndex::new(),
                native_string_enabled: true,
                native_vec_enabled: true,
                string_capacity_observed: false,
            })
        };

        match run_case(&hash_name, &hash_func, &caller_hash) {
            HostStrRegion::Partitioned(active) => {
                assert!(
                    active.host_items.contains(&export_name),
                    "Pass 4 must keep looping export in HostUtf16 via $h2b on Hasher::write_str"
                );
                assert!(!active.host_items.contains(&hash_name));
                assert!(active.h2b_adapters.contains_key(&hash_name));
            }
            other => panic!("expected Pass 4 Partitioned HostUtf16, got {other:?}"),
        }
        assert!(
            matches!(
                run_case(&non_hash_name, &non_hash_func, &caller_non_hash),
                HostStrRegion::Disabled
            ),
            "unconditional loop call to non-hash Bytes callee must still fail closed"
        );
        assert!(
            matches!(
                run_case(&hash_name, &hash_str_ret_func, &caller_hash_str_ret),
                HostStrRegion::Disabled
            ),
            "str-returning hash-named callee must fail closed (requires Pass result)"
        );
    }
}
