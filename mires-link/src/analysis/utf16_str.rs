//! Whole-program fail-closed analysis and per-function chain recognition for lossless UTF-16
//! JS-string representation (`Utf16StrPlan`) of `Vec<u16, Global>`, `Box<[u16], Global>`,
//! `Rc<[u16], Global>`, `Arc<[u16], Global>`, and `&[u16]`.
//!
//! When enabled (`HeapPlan::utf16_str_enabled`), immutable `u16` slices (`&[u16]`, `Box<[u16]>`,
//! `Rc<[u16]>`, `Arc<[u16]>`) lower as bare JavaScript `string`s (1-lane direct in `abi_flat`),
//! and `Vec<u16, Global>` lowers as `{ buf: string, len: number }` maintaining `buf.length === len`.
//! Every possible UTF-16 code unit (including lone surrogates `0xD800..=0xDFFF`) round-trips
//! bit-for-bit via JS UTF-16 code units (`charCodeAt`, `String.fromCharCode`, `.slice`,
//! `.startsWith`, `.endsWith`, `===`, `<` / `>`).

#![deny(clippy::wildcard_enum_match_arm)]

use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

use mires_jir_ssa::repr::{
    CellId, Func, NativeRcOp, NativeVecAction, NativeVecOp, NativeVecStorage, Op, OpKind, Proj,
    RBlockId, RCallee, RTerm, Root, SoaVecAction, SoaVecOp, TypedArrayKind, ValueId,
};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    BinaryOp, Body, BodySemantic, CallSemantic, CastKind, ConstTree, DropGlue, ItemId, Signature,
    StandardOperation, UnaryOp, VtableMethod,
};
use mires_object::jir::types::{
    AdtKind, AllocatorIdentity, FieldIdx, FieldKey, IntWidth, IteratorIdentity, NominalAbi,
    PinnedBoundary, RepresentationCandidate, TypeId, TypeKind, TypeTable, VariantIdx, WellKnownAdt,
};
use mires_object::opts::Opts;

use crate::analysis::byte_views::{
    build_vtable_ref_map, collect_unsize_vtables_with, intrinsic_never_uses_fallback,
};
use crate::analysis::heap::{global_vec_elem_ty, is_direct_global_vec_ty, HeapPlan, World2Mode};
use crate::analysis::reach::root_seeds;
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::lower::js::value;
use crate::plan::native_types::ReprOutcome;
use crate::ptr_key::TypeTableKey;

/// Whole-program decision for lossless JS-string UTF-16 container lowering.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Utf16StrPlan {
    pub enabled: bool,
    /// Exact set of `live` items reachable under active `Utf16StrPlan` interceptions (all audited).
    pub reachable: BTreeSet<JsName>,
    /// `DropGlue` items for `Vec<u16>` / `Box<[u16]>` / `Rc<[u16]>` / `Arc<[u16]>` that become
    /// zero-cost no-ops under `Utf16StrPlan`.
    pub noop_u16_drops: BTreeSet<JsName>,
}

/// Installs no-op `NativeBody` replacements for `Vec<u16>`/`Box<[u16]>`/`Rc<[u16]>` drop glues and
/// fail-closed unreachable traps for provably unreachable fallback bodies outside `plan.reachable`,
/// so Phase C never attempts to lower dead fallback bodies that intentionally fail closed under
/// `Utf16StrPlan` (e.g. `Vec::<u16>::extend`, `mires_vec_push`, `encode_utf16_raw`).
pub(crate) fn install_utf16_str_stub_bodies<F: Borrow<Func>>(
    plan: &Utf16StrPlan,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    live: &BTreeSet<JsName>,
    repr: &mut ReprOutcome,
) {
    use crate::jsast;
    use crate::plan::native_types::NativeBody;

    for name in &plan.noop_u16_drops {
        repr.noop_drop_glues.insert(name.clone());
        if !repr.bodies.contains_key(name) {
            repr.touched.insert(name.clone());
            repr.bodies.insert(
                name.clone(),
                NativeBody {
                    parameters: vec!["p0".to_owned()],
                    statements: Vec::new(),
                },
            );
        }
    }
    for name in live {
        if plan.reachable.contains(name)
            || plan.noop_u16_drops.contains(name)
            || repr.bodies.contains_key(name)
            || !funcs.contains_key(name)
        {
            continue;
        }
        repr.touched.insert(name.clone());
        repr.bodies.insert(
            name.clone(),
            NativeBody {
                parameters: Vec::new(),
                statements: vec![jsast::throw(jsast::new(
                    jsast::id("Error"),
                    vec![jsast::string(
                        "mires: unreachable Utf16Str fallback body called",
                    )],
                ))],
            },
        );
    }
}

/// Returns `true` when any decision already committed in `repr` depends on
/// `HeapPlan::utf16_str_enabled` (so enabling `Utf16StrPlan` requires a compatible post-O
/// `plan_and_commit_post_o` upgrade), or when any referenced item/type cannot be resolved
/// (fail closed).
///
/// Dependencies across `plan::native_types`, `plan::rc_cell`, and `lower::semantic_ops::map`:
/// - `Rc<[u16], Global>` / `Arc<[u16], Global>` (`is_u16_rc_slice_ty`), which `rc_cell` and
///   `native_rc` yield to `Utf16StrPlan` once enabled;
/// - committed native collections whose key type (`args[0]`) mentions any `[u16]` container or
///   `EncodeUtf16`, or whose value type (`args[1]`) is a `[u16]` slice/box/rc handle or mentions
///   `Rc<[u16]>` / `Arc<[u16]>`;
/// - non-noop `DropGlue` bodies in `repr.bodies` (not in `repr.noop_drop_glues` and not in
///   `utf16_plan.noop_u16_drops`) whose dropped type mentions a `[u16]` container or `EncodeUtf16`.
pub(crate) fn repr_needs_utf16_str_upgrade(
    table: &BTreeMap<JsName, LinkItem>,
    repr: &ReprOutcome,
    utf16_plan: &Utf16StrPlan,
) -> bool {
    let ty_mentions_u16_rc_slice = |types: &TypeTable, root: TypeId| {
        ty_contains_matching(types, root, |ty| is_u16_rc_slice_ty(types, ty))
    };

    for name in repr
        .bodies
        .keys()
        .chain(repr.ssa_bodies.keys())
        .chain(repr.rc_cell_ops.keys())
        .chain(repr.map_inline_ops.keys())
    {
        let Some(item) = table.get(name) else {
            return true;
        };
        let Some(interns) = item.jir.interns() else {
            return true;
        };
        let types = &interns.types;
        if let Some(sig) = item.jir.fn_signature() {
            if sig
                .arguments
                .iter()
                .copied()
                .chain(std::iter::once(sig.result))
                .any(|ty| ty_mentions_u16_rc_slice(types, ty))
            {
                return true;
            }
        }
        if repr.bodies.contains_key(name) {
            if let Some(BodySemantic::DropGlue { ty, .. }) = item.jir.semantic() {
                if ty_mentions_u16_rc_slice(types, ty) {
                    return true;
                }
                if !repr.noop_drop_glues.contains(name)
                    && !utf16_plan.noop_u16_drops.contains(name)
                    && (ty_contains_u16_container_with_repr(types, ty, repr)
                        || ty_contains_encode_utf16_with_repr(types, interns, ty, repr))
                {
                    return true;
                }
            }
        }
    }

    let mut seen_tables: BTreeSet<TypeTableKey<'_>> = BTreeSet::new();
    let mut distinct_interns: Vec<&Interns> = Vec::new();
    for item in table.values() {
        if let Some(interns) = item.jir.interns() {
            if seen_tables.insert(TypeTableKey::of(&interns.types)) {
                distinct_interns.push(interns);
            }
        }
    }
    let find_ty = |ty: TypeId| -> Option<&Interns> {
        distinct_interns
            .iter()
            .copied()
            .find(|interns| interns.types.get(ty).is_some())
    };

    for &map_ty in repr
        .committed_collections()
        .keys()
        .chain(repr.committed_map_configs.keys())
    {
        let Some(interns) = find_ty(map_ty) else {
            return true;
        };
        let types = &interns.types;
        let Some(desc) = types.get(map_ty) else {
            return true;
        };
        let TypeKind::Adt { args, .. } = &desc.kind else {
            return true;
        };
        let Some(&key_ty) = args.first() else {
            return true;
        };
        if ty_contains_u16_container_with_repr(types, key_ty, repr)
            || ty_contains_encode_utf16_with_repr(types, interns, key_ty, repr)
        {
            return true;
        }
        if let Some(&val_ty) = args.get(1) {
            if is_u16_shared_slice_ref(types, val_ty)
                || is_u16_box_slice_ty(types, val_ty)
                || ty_mentions_u16_rc_slice(types, val_ty)
            {
                return true;
            }
        }
    }

    for &ty in repr
        .committed_rc_cell_types
        .iter()
        .chain(repr.committed_rcfree_types.iter())
        .chain(repr.committed_rc_counted_types.iter())
        .chain(repr.committed_native_types.iter())
    {
        let Some(interns) = find_ty(ty) else {
            return true;
        };
        if ty_mentions_u16_rc_slice(&interns.types, ty) {
            return true;
        }
    }

    false
}

/// Env kill-switch (`MIRES_UTF16_STR=0|false|off|no` disables).
pub fn env_enabled() -> bool {
    crate::env::read_bool_knob(crate::env::EnvKnob::Utf16Str) != Some(false)
}

pub(crate) fn debug_enabled() -> bool {
    crate::env::read_bool_knob(crate::env::EnvKnob::Utf16StrDebug) == Some(true)
}

/// Recognized immutable `&[u16]` subslice chain ending at `OpKind::SliceView`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Utf16SubsliceChain {
    /// Root `&[u16]` / `Box<[u16]>` / `Rc<[u16]>` / `Arc<[u16]>` value (a JS string).
    pub root: ValueId,
    /// Optional start code-unit offset (`None` means `0`).
    pub start: Option<ValueId>,
    /// Length in UTF-16 code units.
    pub len: ValueId,
}

/// Range specification for an in-place `&mut [u16]::reverse()` over `&mut Vec<u16, Global>`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Utf16ReverseRange {
    /// Whole vector (`vec.reverse()`).
    Whole,
    /// Dynamic `SliceView` (`start` optional, `len` code units).
    Dynamic {
        start: Option<ValueId>,
        len: ValueId,
    },
    /// Constant `Proj::Subslice` (`from`, `to`, `from_end`).
    ConstSubslice { from: u64, to: u64, from_end: bool },
}

/// Recognized in-place `SliceReverse` chain mutating `&mut Vec<u16, Global>`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Utf16ReverseChain {
    /// Target `&mut Vec<u16, Global>` value.
    pub vec_ref: ValueId,
    /// Range within `vec_ref.buf` to reverse.
    pub range: Utf16ReverseRange,
}

/// Per-function chain map shared between fail-closed legality analysis and Phase C lowering.
#[derive(Clone, Debug, Default)]
pub struct Utf16FuncChains {
    /// `SliceView` result `ValueId` -> immutable `&[u16]` string `.slice(...)` chain.
    pub subslice_chains: BTreeMap<ValueId, Utf16SubsliceChain>,
    /// `ms_arg` (`&mut [u16]`) passed to `Call(SliceReverse)` -> mutable `&mut Vec<u16>` reverse chain.
    pub reverse_chains: BTreeMap<ValueId, Utf16ReverseChain>,
    /// `NativeVecAsMutSlice` result `ValueId` -> `&mut Vec<u16>` root (for `PtrMetadata` -> `vec.len`).
    pub as_mut_slice_len_roots: BTreeMap<ValueId, ValueId>,
    /// Chain-internal raw/mut-slice intermediate `ValueId`s whose definitions emit `undefined`.
    pub skipped_values: BTreeSet<ValueId>,
    /// Local, non-escaping, loop-pushed numeric `Vec<u16, Global>` cells classified to stay on
    /// `Uint16Array` (`{ buf: Uint16Array, len }`) instead of `Utf16Str` ConsStrings.
    pub typed_array_u16_cells: BTreeSet<CellId>,
    /// `Vec<u16, Global>` and `&[mut] Vec<u16, Global>` values belonging to `typed_array_u16_cells`
    /// equivalence classes.
    pub typed_array_u16_values: BTreeSet<ValueId>,
    /// `NativeVecAsSlice` / `VecAsSlice` results on `typed_array_u16` vecs that are consumed
    /// solely by `StrFromUtf16` / `StrFromUtf16Lossy` and therefore elided to `undefined`.
    pub typed_array_as_slice_elided: BTreeSet<ValueId>,
    /// Final `&[u16]` argument passed to `StrFromUtf16` / `StrFromUtf16Lossy` -> `&Vec<u16>`
    /// receiver of its elided `typed_array_u16` `NativeVecAsSlice` / `VecAsSlice`.
    pub typed_array_as_slice_vec_refs: BTreeMap<ValueId, ValueId>,
    /// Dominating `NativeVecPush(&mut cell, c)` op locations on `Utf16Str` `Vec<u16>` cells whose
    /// pre-push `buf` and pushed `c` are saved into `$u16pb{id}` / `$u16pc{id}` for direct O(1)
    /// restoration at matching `NativeVecPop` / `VecTruncate` sites (avoiding `.slice(0, len-1)`).
    pub push_saves: BTreeMap<(RBlockId, u32), u32>,
    /// `NativeVecPop(&mut cell)` op locations strictly dominated by a matching `push_saves` op
    /// with zero intervening mutation on `cell` -> shared `pair_id`.
    pub pop_restores: BTreeMap<(RBlockId, u32), u32>,
    /// `VecTruncate(&mut cell, n)` op locations strictly dominated by a matching `push_saves` op
    /// with zero intervening mutation on `cell` -> shared `pair_id`.
    pub trunc_restores: BTreeMap<(RBlockId, u32), u32>,
    /// `OpKind::Aggregate` values constructing a provably empty `Vec<u16, Global>` (`len == 0`
    /// constant with pure non-length fields), lowered directly to `{ buf: "", len: 0 }` (or
    /// `{ buf: __rt.nv_et(U16), len: 0 }` when in `typed_array_u16_values`).
    pub empty_u16_vec_aggs: BTreeSet<ValueId>,
    /// `OpKind::Aggregate` values constructing `core::str::iter::EncodeUtf16<'_>` from a fresh
    /// `str::chars()` / patched 3-field `Chars { s, start: 0, end: len(s) }` and `extra == 0`,
    /// mapped to the source `&str` `ValueId`.
    pub encode_utf16_aggs: BTreeMap<ValueId, ValueId>,
    /// First legality violation found in this function, if any.
    pub illegal_reason: Option<&'static str>,
    /// Optional diagnostic detail populated only when `MIRES_UTF16_STR_DEBUG=1`.
    pub illegal_detail: Option<String>,
}

/// Whether `ty` (after peeling transparent wrappers) is `u16`.
#[inline]
pub fn is_u16_ty(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Integer {
            signed: false,
            width: IntWidth::W16,
        })
    )
}

/// Whether `ty` (after peeling transparent wrappers) is `[u16]`.
#[inline]
pub fn is_u16_slice_ty(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Slice(elem)) if is_u16_ty(table, *elem)
    )
}

/// Whether `ty` (after peeling transparent wrappers) is `&[u16]`.
#[inline]
pub fn is_u16_shared_slice_ref(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Reference {
            mutable: false,
            pointee,
        }) if is_u16_slice_ty(table, *pointee)
    )
}

/// Whether `ty` (after peeling transparent wrappers) is `&mut [u16]`.
#[inline]
pub fn is_u16_mut_slice_ref(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Reference {
            mutable: true,
            pointee,
        }) if is_u16_slice_ty(table, *pointee)
    )
}

/// Whether `ty` is `Box<[u16], Global>` with default Rust ABI.
#[inline]
pub fn is_u16_box_slice_ty(table: &TypeTable, ty: TypeId) -> bool {
    let Some(desc) = table.get(ty) else {
        return false;
    };
    if desc.candidate() != RepresentationCandidate::Box
        || desc.abi() != NominalAbi::Rust
        || desc.allocator() != AllocatorIdentity::Global
        || desc.boundary() != PinnedBoundary::None
    {
        return false;
    }
    matches!(
        &desc.kind,
        TypeKind::Adt { args, .. } if args.first().is_some_and(|&p| is_u16_slice_ty(table, p))
    )
}

/// Whether `ty` is `Rc<[u16], Global>` or `Arc<[u16], Global>` with default Rust ABI.
#[inline]
pub fn is_u16_rc_slice_ty(table: &TypeTable, ty: TypeId) -> bool {
    let Some(desc) = table.get(ty) else {
        return false;
    };
    if !matches!(
        desc.candidate(),
        RepresentationCandidate::Rc | RepresentationCandidate::Arc
    ) || desc.abi() != NominalAbi::Rust
        || desc.allocator() != AllocatorIdentity::Global
        || desc.boundary() != PinnedBoundary::None
    {
        return false;
    }
    matches!(
        &desc.kind,
        TypeKind::Adt { args, .. } if args.first().is_some_and(|&p| is_u16_slice_ty(table, p))
    )
}

/// Whether `ty` is `Vec<u16, Global>` (peeling transparent newtype wrappers).
#[inline]
pub fn is_u16_vec_ty(table: &TypeTable, ty: TypeId) -> bool {
    global_vec_elem_ty(table, ty).is_some_and(|e| is_u16_ty(table, e))
}

/// Whether `ty` is directly `Vec<u16, Global>` (NOT a transparent newtype wrapping `Vec<u16>`).
#[inline]
pub fn is_direct_u16_vec_ty(table: &TypeTable, ty: TypeId) -> bool {
    is_direct_global_vec_ty(table, ty) && is_u16_vec_ty(table, ty)
}

/// Whether `ty` is a raw pointer to `[u16]` (`*const [u16]`, `*mut [u16]`, `NonNull<[u16]>`,
/// `Unique<[u16]>`), excluding `Box<[u16]>` / `Rc<[u16]>` / `Arc<[u16]>`.
#[inline]
pub fn is_u16_raw_slice_ptr_ty(table: &TypeTable, ty: TypeId) -> bool {
    if is_u16_box_slice_ty(table, ty) || is_u16_rc_slice_ty(table, ty) {
        return false;
    }
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::RawPointer { pointee, .. }) if is_u16_slice_ty(table, *pointee)
    )
}

/// Whether `ty` is a raw pointer to `u16` (`*const u16`, `*mut u16`, `NonNull<u16>`, `Unique<u16>`).
#[inline]
pub fn is_u16_raw_elem_ptr_ty(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::RawPointer { pointee, .. }) if is_u16_ty(table, *pointee)
    )
}

/// Whether `ty` lowers to a bare JavaScript `string` under `Utf16StrPlan`
/// (`&[u16]`, `Box<[u16]>`, `Rc<[u16]>`, `Arc<[u16]>`, or read-only `*const [u16]` /
/// `*mut [u16]` / `NonNull<[u16]>` / `Unique<[u16]>`).
#[inline]
pub fn is_utf16_str_slice_carrier(table: &TypeTable, ty: TypeId) -> bool {
    is_u16_shared_slice_ref(table, ty)
        || is_u16_box_slice_ty(table, ty)
        || is_u16_rc_slice_ty(table, ty)
        || is_u16_raw_slice_ptr_ty(table, ty)
}

/// Whether `ty` is a raw pointer to `u16` or `[u16]` (`*const u16`, `*mut u16`, `*const [u16]`,
/// `*mut [u16]`), excluding `Box<[u16]>` / `Rc<[u16]>` / `Arc<[u16]>` which peel transparently to
/// `*const [u16]`.
#[inline]
pub fn is_u16_raw_ptr_ty(table: &TypeTable, ty: TypeId) -> bool {
    is_u16_raw_elem_ptr_ty(table, ty) || is_u16_raw_slice_ptr_ty(table, ty)
}

/// Whether `ty` is an unsigned integer type (`usize`/`u32`) used as a `NonNull::dangling()`
/// alignment address before transmuting to `NonNull<u16>`.
#[inline]
fn is_usize_or_u32_ty(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        })
    )
}

/// Whether `ty` is `&mut u16`.
#[inline]
fn is_u16_mut_elem_ref(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Reference {
            mutable: true,
            pointee,
        }) if is_u16_ty(table, *pointee)
    )
}

/// Whether `ty` is `&Vec<u16, Global>` or `&mut Vec<u16, Global>`.
#[inline]
fn is_u16_vec_ref_ty(table: &TypeTable, ty: TypeId) -> bool {
    table.pointee(ty).is_some_and(|p| is_u16_vec_ty(table, p))
}

/// Whether `ty` is `&mut Vec<u16, Global>`.
#[inline]
fn is_u16_mut_vec_ref_ty(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Reference {
            mutable: true,
            pointee,
        }) if is_u16_vec_ty(table, *pointee)
    )
}

/// Structural field indices of `alloc::vec::into_iter::IntoIter<u16, Global>`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct U16IntoIterFields {
    buf_idx: u32,
    cap_idx: u32,
}

/// Whether `ty` (after peeling transparent wrappers) is `alloc::alloc::Global` from
/// `alloc_crate_id`.
fn is_alloc_global_ty(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    alloc_crate_id: u64,
) -> bool {
    let peeled = table.peeled(ty);
    let Some(desc) = table.get(peeled) else {
        return false;
    };
    if !desc.layout.is_zst() {
        return false;
    }
    matches!(
        &desc.kind,
        TypeKind::Adt {
            def,
            kind: AdtKind::Struct { name, fields, .. },
            ..
        } if def.crate_id == alloc_crate_id
            && fields.is_empty()
            && interns.str(*name) == Some("Global")
    )
}

/// Returns the `alloc` `crate_id` of `Vec<u16, Global>` when `vec_ty` is `Vec<u16, Global>`.
fn vec_u16_alloc_crate_id(table: &TypeTable, vec_ty: TypeId) -> Option<u64> {
    if !is_u16_vec_ty(table, vec_ty) {
        return None;
    }
    let peeled = table.peeled(vec_ty);
    match &table.get(peeled)?.kind {
        TypeKind::Adt { def, .. } => Some(def.crate_id),
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Str
        | TypeKind::Never
        | TypeKind::Opaque
        | TypeKind::Reference { .. }
        | TypeKind::RawPointer { .. }
        | TypeKind::Slice(_)
        | TypeKind::Pattern(_)
        | TypeKind::Array { .. }
        | TypeKind::Tuple(_)
        | TypeKind::FnDef { .. }
        | TypeKind::FnPtr { .. }
        | TypeKind::Closure { .. }
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Coroutine(_)
        | TypeKind::Dynamic { .. }
        | TypeKind::Foreign(_) => None,
    }
}

/// Returns `Some(U16IntoIterFields)` when `ty` (after peeling transparent wrappers) is
/// `alloc::vec::into_iter::IntoIter<u16, Global>`.
///
/// Requires exact structural fields (`buf`, `cap`, `end`, and `pos` or `ptr`), `u16` element type,
/// and `Global` allocator from the same crate (optionally pinned to `alloc_crate_id`), so custom
/// allocators and unrelated `IntoIter` structs never match.
fn vec_u16_into_iter_fields(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    alloc_crate_id: Option<u64>,
) -> Option<U16IntoIterFields> {
    let peeled = table.peeled(ty);
    let TypeKind::Adt {
        def,
        args,
        kind: AdtKind::Struct { name, fields, .. },
        ..
    } = &table.get(peeled)?.kind
    else {
        return None;
    };
    if interns.str(*name) != Some("IntoIter") {
        return None;
    }
    if alloc_crate_id.is_some_and(|cid| def.crate_id != cid) {
        return None;
    }
    if args.len() != 2
        || !is_u16_ty(table, args[0])
        || !is_alloc_global_ty(table, interns, args[1], def.crate_id)
    {
        return None;
    }
    let mut buf_idx = None;
    let mut cap_idx = None;
    let mut has_cursor = false;
    let mut has_end = false;
    for (idx, field) in fields.iter().enumerate() {
        let FieldKey::Name(sym) = field.key else {
            continue;
        };
        match interns.str(sym) {
            Some("buf") if is_u16_raw_elem_ptr_ty(table, field.ty) => buf_idx = Some(idx as u32),
            Some("cap") => cap_idx = Some(idx as u32),
            Some("pos" | "ptr") => has_cursor = true,
            Some("end") => has_end = true,
            Some(_) | None => {}
        }
    }
    if !has_cursor || !has_end {
        return None;
    }
    Some(U16IntoIterFields {
        buf_idx: buf_idx?,
        cap_idx: cap_idx?,
    })
}

/// Whether `ty` (after peeling transparent wrappers) is `alloc::vec::into_iter::IntoIter<u16, Global>`.
#[inline]
fn is_u16_vec_into_iter_ty(table: &TypeTable, interns: &Interns, ty: TypeId) -> bool {
    vec_u16_into_iter_fields(table, interns, ty, None).is_some()
}

/// Whether `ty` is `alloc::vec::into_iter::DropGuard<'_, u16, Global>` wrapping
/// `&mut IntoIter<u16, Global>`.
fn is_u16_into_iter_drop_guard_ty(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    alloc_crate_id: Option<u64>,
) -> bool {
    let Some(desc) = table.get(ty) else {
        return false;
    };
    if desc.js.transparent.is_none() {
        return false;
    }
    let TypeKind::Adt {
        def,
        kind: AdtKind::Struct { name, .. },
        ..
    } = &desc.kind
    else {
        return false;
    };
    if interns.str(*name) != Some("DropGuard")
        || alloc_crate_id.is_some_and(|cid| def.crate_id != cid)
    {
        return false;
    }
    table
        .pointee(desc.js.peeled)
        .is_some_and(|p| vec_u16_into_iter_fields(table, interns, p, Some(def.crate_id)).is_some())
}

/// Whether `ty` (after peeling transparent wrappers) is `alloc::raw_vec::{RawVec, RawVecInner, Cap}`.
fn is_alloc_raw_vec_ty(table: &TypeTable, ty: TypeId) -> bool {
    let Some(wk) = table
        .get(table.peeled(ty))
        .and_then(mires_object::jir::types::TypeDescriptor::well_known)
    else {
        return false;
    };
    match wk {
        WellKnownAdt::RawVec | WellKnownAdt::RawVecInner => true,
        WellKnownAdt::PanicInfo | WellKnownAdt::TwoWaySearcher => false,
    }
}

/// Whether `ty` (after peeling transparent wrappers) is `core::alloc::Layout`.
fn is_core_layout_ty(table: &TypeTable, interns: &Interns, ty: TypeId) -> bool {
    let Some(TypeKind::Adt {
        kind: AdtKind::Struct { name, fields, .. },
        ..
    }) = table.get(table.peeled(ty)).map(|d| &d.kind)
    else {
        return false;
    };
    interns.str(*name) == Some("Layout")
        && fields
            .iter()
            .any(|f| value::key_name(interns, f.key).as_deref() == Some("size"))
        && fields
            .iter()
            .any(|f| value::key_name(interns, f.key).as_deref() == Some("align"))
}

/// Whether `ty` is a raw pointer to a ZST (`*const ()`, `*mut ()`, `NonNull<()>`), excluding
/// `Box`/`Rc`/`Arc`.
fn is_raw_unit_ptr_ty(table: &TypeTable, ty: TypeId) -> bool {
    if is_u16_box_slice_ty(table, ty) || is_u16_rc_slice_ty(table, ty) {
        return false;
    }
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::RawPointer { pointee, .. }) if table.is_zst(*pointee)
    )
}

/// Whether `ty` is a raw byte pointer (`*const u8`, `*mut u8`, `NonNull<u8>`), excluding
/// `Box`/`Rc`/`Arc`.
fn is_raw_u8_ptr_ty(table: &TypeTable, ty: TypeId) -> bool {
    if is_u16_box_slice_ty(table, ty) || is_u16_rc_slice_ty(table, ty) {
        return false;
    }
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::RawPointer { pointee, .. })
            if matches!(
                table.get(table.peeled(*pointee)).map(|d| &d.kind),
                Some(TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W8,
                })
            )
    )
}

/// Whether `ty` is an internal deallocation metadata carrier (`RawVec`, `RawVecInner`, `Cap`,
/// `Layout`, `(NonNull<u16>, Layout)`, `(NonNull<u16>, usize, Layout)`, or
/// `Option<(NonNull<u16>, Layout)>`).
fn is_dealloc_carrier_ty(table: &TypeTable, interns: &Interns, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    if is_alloc_raw_vec_ty(table, peeled) || is_core_layout_ty(table, interns, peeled) {
        return true;
    }
    let Some(desc) = table.get(peeled) else {
        return false;
    };
    match &desc.kind {
        TypeKind::Tuple(elems) => {
            !elems.is_empty()
                && elems.iter().any(|&e| {
                    is_u16_raw_elem_ptr_ty(table, e)
                        || is_core_layout_ty(table, interns, e)
                        || is_alloc_raw_vec_ty(table, e)
                })
                && elems.iter().all(|&e| {
                    is_u16_raw_elem_ptr_ty(table, e)
                        || is_raw_u8_ptr_ty(table, e)
                        || is_core_layout_ty(table, interns, e)
                        || is_usize_or_u32_ty(table, e)
                        || is_alloc_raw_vec_ty(table, e)
                        || table.is_zst(e)
                })
        }
        TypeKind::Adt {
            args,
            kind: AdtKind::Enum { variants, .. },
            ..
        } => {
            args.len() == 1
                && variants
                    .iter()
                    .any(|v| value::variant_name(interns, v) == "None")
                && variants
                    .iter()
                    .any(|v| value::variant_name(interns, v) == "Some")
                && (is_dealloc_carrier_ty(table, interns, args[0])
                    || is_u16_raw_elem_ptr_ty(table, args[0]))
        }
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Str
        | TypeKind::Never
        | TypeKind::Opaque
        | TypeKind::Reference { .. }
        | TypeKind::RawPointer { .. }
        | TypeKind::Slice(_)
        | TypeKind::Pattern(_)
        | TypeKind::Array { .. }
        | TypeKind::Adt { .. }
        | TypeKind::FnDef { .. }
        | TypeKind::FnPtr { .. }
        | TypeKind::Closure { .. }
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Coroutine(_)
        | TypeKind::Dynamic { .. }
        | TypeKind::Foreign(_) => false,
    }
}

/// Returns the [`CellId`] referenced directly by `kind`, if any.
fn op_cell_id(kind: &OpKind) -> Option<CellId> {
    match kind {
        OpKind::CellAlloc(c)
        | OpKind::CellLoad(c)
        | OpKind::CellStore { cell: c, .. }
        | OpKind::BorrowView {
            root: Root::Cell(c),
            ..
        }
        | OpKind::RawView {
            root: Root::Cell(c),
            ..
        }
        | OpKind::Drop {
            root: Root::Cell(c),
            ..
        } => Some(*c),
        OpKind::Const(_)
        | OpKind::Copy(_)
        | OpKind::Move(_)
        | OpKind::Aggregate { .. }
        | OpKind::Repeat { .. }
        | OpKind::Field { .. }
        | OpKind::SetField { .. }
        | OpKind::Discriminant(_)
        | OpKind::SetDiscriminant { .. }
        | OpKind::BorrowView {
            root: Root::Value(_),
            ..
        }
        | OpKind::RawView {
            root: Root::Value(_),
            ..
        }
        | OpKind::SliceView { .. }
        | OpKind::Deref(_)
        | OpKind::StoreThrough { .. }
        | OpKind::Binary { .. }
        | OpKind::Unary { .. }
        | OpKind::Cast { .. }
        | OpKind::Call { .. }
        | OpKind::Intrinsic { .. }
        | OpKind::Host { .. }
        | OpKind::Drop {
            root: Root::Value(_),
            ..
        }
        | OpKind::Assert { .. }
        | OpKind::SpillRead(_)
        | OpKind::SpillWrite { .. }
        | OpKind::NativeMap(_)
        | OpKind::NativeRc(_)
        | OpKind::NativeVec(_)
        | OpKind::SoaVec(_)
        | OpKind::VtableEq { .. } => None,
    }
}

/// Result of classifying a place projection rooted at `IntoIter<u16, Global>` (or a reference /
/// `DropGuard` wrapping it).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum IntoIterProjResult {
    WholeIter,
    BufField,
    CapField,
    OtherField,
    Unsupported,
}

/// Kind of local cell tracked during read-only `u16` raw-pointer verification.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum U16CellKind {
    ElemPtr,
    IntoIter,
    IntoIterRef,
    DeallocOnly,
}

/// Typed worklist item for [`Utf16FuncChainAnalyzer::is_read_only_u16_raw_ptr`].
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum U16RawPtrItem {
    ElemPtr(ValueId),
    SlicePtr(ValueId),
    IntoIterVal(ValueId),
    IntoIterRef(ValueId),
    ElemPtrSlotRef(ValueId),
    DeallocOnly(ValueId),
    DeallocSlotRef(ValueId),
    Cell(CellId, U16CellKind),
}

/// If `ty` (after peeling transparent wrappers) is `[u16; N]`, returns `Some(N)`.
#[inline]
pub fn is_u16_array_ty(table: &TypeTable, ty: TypeId) -> Option<u64> {
    if let Some(TypeKind::Array { element, length }) = table.get(table.peeled(ty)).map(|d| &d.kind)
    {
        if is_u16_ty(table, *element) {
            return Some(*length);
        }
    }
    None
}

/// Whether `ty` (after peeling transparent wrappers) is an immutable `&[u16; N]` reference.
#[inline]
fn is_u16_shared_array_ref(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Reference {
            mutable: false,
            pointee,
        }) if is_u16_array_ty(table, *pointee).is_some()
    )
}

/// Whether `ty` is an immutable raw pointer `*const [u16; N]` with `N > 0` (excluding `Box`/`Rc`/`Arc`).
#[inline]
fn is_u16_ro_raw_array_ptr(table: &TypeTable, ty: TypeId) -> bool {
    if matches!(
        table.get(ty).map(|d| d.candidate()),
        Some(
            RepresentationCandidate::Box
                | RepresentationCandidate::Rc
                | RepresentationCandidate::Arc
        )
    ) {
        return false;
    }
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::RawPointer {
            mutable: false,
            pointee,
        }) if is_u16_array_ty(table, *pointee).is_some_and(|n| n > 0)
    )
}

/// Whether `ty` is an immutable `[u16]` or `u16` reference or raw pointer (`&[u16]`,
/// `*const [u16]`, `&u16`, `*const u16`), strictly rejecting `&mut` and `*mut`.
#[inline]
fn is_immut_u16_slice_or_elem_ptr(table: &TypeTable, ty: TypeId) -> bool {
    if is_u16_box_slice_ty(table, ty) || is_u16_rc_slice_ty(table, ty) {
        return false;
    }
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(
            TypeKind::Reference {
                mutable: false,
                pointee,
            } | TypeKind::RawPointer {
                mutable: false,
                pointee,
            }
        ) if is_u16_slice_ty(table, *pointee) || is_u16_ty(table, *pointee)
    )
}

/// Whether `ty` (after peeling transparent wrappers) is `core::str::iter::EncodeUtf16<'_>`
/// with its expected `chars` and `extra` fields.
pub fn is_encode_utf16_struct_ty(table: &TypeTable, interns: &Interns, ty: TypeId) -> bool {
    if let Some(TypeKind::Adt {
        kind: AdtKind::Struct { name, fields, .. },
        ..
    }) = table.get(table.peeled(ty)).map(|d| &d.kind)
    {
        return interns.str(*name) == Some("EncodeUtf16")
            && fields
                .iter()
                .any(|f| value::key_name(interns, f.key).as_deref() == Some("chars"))
            && fields
                .iter()
                .any(|f| value::key_name(interns, f.key).as_deref() == Some("extra"));
    }
    false
}

/// Classification of a field access on a non-union transparent single-non-ZST-field wrapper
/// around `EncodeUtf16<'_>` (e.g. `core::iter::Map<EncodeUtf16<'_>, ZstClosure>`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum EncodeUtf16WrapperFieldKind {
    /// Stepping through the sole non-ZST transparent field toward `EncodeUtf16<'_>`.
    TransparentInner(TypeId),
    /// Accessing a sibling ZST field (such as a non-capturing closure `self.f`).
    SiblingZst(TypeId),
}

/// If `ty` is a non-union transparent single-non-ZST-field wrapper struct/tuple whose peeled type
/// is `EncodeUtf16<'_>` (e.g. `Map<EncodeUtf16<'_>, ZstClosure>`), returns its sole non-ZST
/// transparent field descriptor.
///
/// Fails closed (`None`) on raw `EncodeUtf16<'_>` itself (`table.peeled(ty) == ty`), transparent
/// unions (`MaybeUninit<EncodeUtf16<'_>>`), enums, and multi-non-ZST structs.
pub(crate) fn transparent_encode_utf16_wrapper_field(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
) -> Option<mires_object::jir::types::TransparentField> {
    if table.peeled(ty) == ty || table.crosses_transparent_union(ty) {
        return None;
    }
    let desc = table.get(ty)?;
    let tf = desc.js.transparent?;
    if !is_encode_utf16_struct_ty(table, interns, tf.ty) || table.crosses_transparent_union(tf.ty) {
        return None;
    }
    let sole_non_zst_ok = match &desc.kind {
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => {
            tf.field.as_usize() < fields.len()
                && fields.iter().enumerate().all(|(i, f)| {
                    if i == tf.field.as_usize() {
                        f.ty == tf.ty
                    } else {
                        table.is_zst(f.ty)
                    }
                })
        }
        TypeKind::Tuple(elems) => {
            tf.field.as_usize() < elems.len()
                && elems.iter().enumerate().all(|(i, &elem_ty)| {
                    if i == tf.field.as_usize() {
                        elem_ty == tf.ty
                    } else {
                        table.is_zst(elem_ty)
                    }
                })
        }
        TypeKind::Adt {
            kind: AdtKind::Enum { .. } | AdtKind::Union { .. } | AdtKind::Opaque,
            ..
        }
        | TypeKind::Never
        | TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Str
        | TypeKind::Slice(_)
        | TypeKind::Array { .. }
        | TypeKind::Reference { .. }
        | TypeKind::RawPointer { .. }
        | TypeKind::FnPtr { .. }
        | TypeKind::FnDef { .. }
        | TypeKind::Closure { .. }
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Coroutine(_)
        | TypeKind::Dynamic { .. }
        | TypeKind::Foreign(_)
        | TypeKind::Opaque
        | TypeKind::Pattern { .. } => false,
    };
    sole_non_zst_ok.then_some(tf)
}

/// Matches an `OpKind::Aggregate` constructing a non-union transparent single-non-ZST-field
/// wrapper around `EncodeUtf16<'_>` (e.g. `Map { iter: encode_utf16, f: zst_closure }`),
/// returning the wrapped `EncodeUtf16` `ValueId`.
///
/// Fails closed on raw `EncodeUtf16`, unions, non-zero variants, `active_field.is_some()`, or
/// any non-ZST sibling field.
pub(crate) fn match_encode_utf16_wrapper_aggregate(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    variant: u32,
    active_field: Option<u32>,
    fields: &[ValueId],
) -> Option<ValueId> {
    if variant != 0 || active_field.is_some() {
        return None;
    }
    let tf = transparent_encode_utf16_wrapper_field(table, interns, ty)?;
    let expected_len = match &table.get(ty)?.kind {
        TypeKind::Adt {
            kind:
                AdtKind::Struct {
                    fields: desc_fields,
                    ..
                },
            ..
        } => desc_fields.len(),
        TypeKind::Tuple(elems) => elems.len(),
        TypeKind::Adt {
            kind: AdtKind::Enum { .. } | AdtKind::Union { .. } | AdtKind::Opaque,
            ..
        }
        | TypeKind::Never
        | TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Str
        | TypeKind::Slice(_)
        | TypeKind::Array { .. }
        | TypeKind::Reference { .. }
        | TypeKind::RawPointer { .. }
        | TypeKind::FnPtr { .. }
        | TypeKind::FnDef { .. }
        | TypeKind::Closure { .. }
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Coroutine(_)
        | TypeKind::Dynamic { .. }
        | TypeKind::Foreign(_)
        | TypeKind::Opaque
        | TypeKind::Pattern { .. } => return None,
    };
    if fields.len() != expected_len {
        return None;
    }
    let inner_idx = tf.field.as_usize();
    let inner_v = *fields.get(inner_idx)?;
    let inner_ty = func.values[inner_v].ty;
    if !is_encode_utf16_struct_ty(table, interns, inner_ty)
        || table.crosses_transparent_union(inner_ty)
    {
        return None;
    }
    if !fields
        .iter()
        .enumerate()
        .all(|(i, &fv)| i == inner_idx || table.is_zst(func.values[fv].ty))
    {
        return None;
    }
    Some(inner_v)
}

/// Classifies a field projection (`variant`, `field`) on a non-union transparent wrapper around
/// `EncodeUtf16<'_>`, returning `None` (failing closed) on raw `EncodeUtf16`, unions, enums, or
/// any non-transparent / non-ZST field.
pub(crate) fn classify_encode_utf16_wrapper_field(
    table: &TypeTable,
    interns: &Interns,
    base_ty: TypeId,
    variant: Option<u32>,
    field: u32,
) -> Option<EncodeUtf16WrapperFieldKind> {
    if variant.is_some() {
        return None;
    }
    let tf = transparent_encode_utf16_wrapper_field(table, interns, base_ty)?;
    if field == tf.field.as_u32() {
        return Some(EncodeUtf16WrapperFieldKind::TransparentInner(tf.ty));
    }
    let sibling_ty = match &table.get(base_ty)?.kind {
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => fields.get(FieldIdx(field)).map(|f| f.ty)?,
        TypeKind::Tuple(elems) => *elems.get(field as usize)?,
        TypeKind::Adt {
            kind: AdtKind::Enum { .. } | AdtKind::Union { .. } | AdtKind::Opaque,
            ..
        }
        | TypeKind::Never
        | TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Integer { .. }
        | TypeKind::Float(_)
        | TypeKind::Str
        | TypeKind::Slice(_)
        | TypeKind::Array { .. }
        | TypeKind::Reference { .. }
        | TypeKind::RawPointer { .. }
        | TypeKind::FnPtr { .. }
        | TypeKind::FnDef { .. }
        | TypeKind::Closure { .. }
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Coroutine(_)
        | TypeKind::Dynamic { .. }
        | TypeKind::Foreign(_)
        | TypeKind::Opaque
        | TypeKind::Pattern { .. } => return None,
    };
    table
        .is_zst(sibling_ty)
        .then_some(EncodeUtf16WrapperFieldKind::SiblingZst(sibling_ty))
}

/// Whether a non-empty `BorrowView` projection `path` on `root_ty` stays outside `EncodeUtf16`'s
/// internal `.chars`/`.extra` fields:
/// - `&EncodeUtf16` / `&mut EncodeUtf16` (or ref to a non-union transparent wrapper around it)
///   with `[Proj::Deref]` followed by zero or more transparent-wrapper `Proj::Field` steps down
///   to `EncodeUtf16` (or terminating in a sibling ZST field);
/// - A by-value non-union transparent wrapper around `EncodeUtf16` with one or more
///   transparent-wrapper `Proj::Field` steps down to `EncodeUtf16` (or terminating in a sibling
///   ZST field).
///
/// Fails closed on raw pointers, unions (`MaybeUninit`), multi-non-ZST structs, and any field
/// projection into raw `EncodeUtf16` itself.
pub(crate) fn is_safe_encode_utf16_borrow_path(
    table: &TypeTable,
    interns: &Interns,
    root_ty: TypeId,
    path: &[Proj],
) -> bool {
    if path.is_empty() {
        return true;
    }
    let (mut cur_ty, rest) = if let Some(TypeKind::Reference { pointee, .. }) =
        table.get(table.peeled(root_ty)).map(|d| &d.kind)
    {
        if !is_encode_utf16_struct_ty(table, interns, *pointee)
            || table.crosses_transparent_union(*pointee)
        {
            return false;
        }
        let [Proj::Deref, tail @ ..] = path else {
            return false;
        };
        (*pointee, tail)
    } else if transparent_encode_utf16_wrapper_field(table, interns, root_ty).is_some() {
        (root_ty, path)
    } else {
        return false;
    };

    for (idx, step) in rest.iter().enumerate() {
        let Proj::Field { field, ty } = step else {
            return false;
        };
        match classify_encode_utf16_wrapper_field(table, interns, cur_ty, None, *field) {
            Some(EncodeUtf16WrapperFieldKind::TransparentInner(next_ty))
                if table.peeled(next_ty) == table.peeled(*ty)
                    && !table.crosses_transparent_union(*ty) =>
            {
                cur_ty = next_ty;
            }
            Some(EncodeUtf16WrapperFieldKind::SiblingZst(_))
                if table.is_zst(*ty)
                    && rest[idx + 1..].iter().all(
                        |s| matches!(s, Proj::Field { ty: sub_ty, .. } if table.is_zst(*sub_ty)),
                    ) =>
            {
                return true;
            }
            Some(
                EncodeUtf16WrapperFieldKind::TransparentInner(_)
                | EncodeUtf16WrapperFieldKind::SiblingZst(_),
            )
            | None => return false,
        }
    }
    true
}

/// Peels local `Copy` / `Move` / `Cast(Subtype)` hops to the root SSA value using `def_of`.
fn peel_local_copy_move_with<'a>(
    mut v: ValueId,
    def_of: &impl Fn(ValueId) -> Option<&'a mires_jir_ssa::repr::Op>,
) -> ValueId {
    for _ in 0..8 {
        let Some(dop) = def_of(v) else {
            break;
        };
        if let OpKind::Copy(src)
        | OpKind::Move(src)
        | OpKind::Cast {
            kind: CastKind::Subtype,
            v: src,
            ..
        } = &dop.kind
        {
            if *src != v {
                v = *src;
                continue;
            }
        }
        break;
    }
    v
}

/// Whether `v` resolves through local `Copy`/`Move`/`Cast(Subtype)` hops to scalar constant `0`.
fn is_local_const_zero_with<'a>(
    v: ValueId,
    def_of: &impl Fn(ValueId) -> Option<&'a mires_jir_ssa::repr::Op>,
) -> bool {
    let root = peel_local_copy_move_with(v, def_of);
    matches!(
        def_of(root).map(|op| &op.kind),
        Some(OpKind::Const(ConstTree::Scalar { bits: 0, .. }))
    )
}

/// Peels an optional `&str -> &[u8]` `Transmute` / `PtrToPtr` cast (from inlined `str::as_bytes`)
/// after peeling local `Copy` / `Move` / `Cast(Subtype)` hops.
fn peel_str_or_as_bytes_root_with<'a>(
    table: &TypeTable,
    v: ValueId,
    def_of: &impl Fn(ValueId) -> Option<&'a mires_jir_ssa::repr::Op>,
) -> ValueId {
    let root = peel_local_copy_move_with(v, def_of);
    if let Some(OpKind::Cast {
        kind: CastKind::Transmute | CastKind::PtrToPtr,
        v: src,
        from,
        ..
    }) = def_of(root).map(|op| &op.kind)
    {
        if value::is_const_str_ptr(table, *from) {
            return peel_local_copy_move_with(*src, def_of);
        }
    }
    root
}

/// Matches a raw `OpKind::Aggregate` constructing `core::str::iter::EncodeUtf16<'_>` directly
/// from `chars: self.chars()` (either `Call(StrChars, [s])` or patched 3-field
/// `Aggregate(Chars { s, start: 0, end: len(s) })`) and `extra: 0u16`.
///
/// Returns `Some((source_str_val, chars_field_val))` when strictly verified, or `None`
/// (failing closed on any non-zero `extra`, partially-stepped `Chars`, or unknown `chars` source).
fn match_encode_utf16_aggregate_with<'a>(
    func: &'a Func,
    interns: &Interns,
    ty: TypeId,
    variant: u32,
    fields: &[ValueId],
    def_of: &impl Fn(ValueId) -> Option<&'a mires_jir_ssa::repr::Op>,
) -> Option<(ValueId, ValueId)> {
    let table = &interns.types;
    if variant != 0
        || fields.len() != 2
        || table.peeled(ty) != ty
        || !is_encode_utf16_struct_ty(table, interns, ty)
    {
        return None;
    }
    let TypeKind::Adt {
        kind: AdtKind::Struct {
            fields: desc_fields,
            ..
        },
        ..
    } = &table.get(table.peeled(ty))?.kind
    else {
        return None;
    };
    let mut chars_v = None;
    let mut extra_v = None;
    for (fd, &fv) in desc_fields.iter().zip(fields.iter()) {
        match value::key_name(interns, fd.key).as_deref() {
            Some("chars") => chars_v = Some(fv),
            Some("extra") => extra_v = Some(fv),
            Some(_) | None => return None,
        }
    }
    let (chars_v, extra_v) = (chars_v?, extra_v?);
    if !is_local_const_zero_with(extra_v, def_of) {
        return None;
    }
    let chars_root = peel_local_copy_move_with(chars_v, def_of);
    let chars_op = def_of(chars_root)?;
    if let OpKind::Call {
        args,
        semantic: CallSemantic::Standard(StandardOperation::StrChars),
        ..
    } = &chars_op.kind
    {
        let [s_v] = args.as_slice() else {
            return None;
        };
        return value::is_const_str_ptr(table, func.values[*s_v].ty).then_some((*s_v, chars_v));
    }
    if let OpKind::Aggregate {
        ty: c_ty,
        variant: 0,
        fields: c_fields,
        ..
    } = &chars_op.kind
    {
        if c_fields.len() != 3 {
            return None;
        }
        let TypeKind::Adt {
            kind:
                AdtKind::Struct {
                    name: c_name,
                    fields: c_desc_fields,
                    ..
                },
            ..
        } = &table.get(table.peeled(*c_ty))?.kind
        else {
            return None;
        };
        if interns.str(*c_name) != Some("Chars") || c_desc_fields.len() != 3 {
            return None;
        }
        let mut s_v = None;
        let mut start_v = None;
        let mut end_v = None;
        for (fd, &fv) in c_desc_fields.iter().zip(c_fields.iter()) {
            match value::key_name(interns, fd.key).as_deref() {
                Some("s") => s_v = Some(fv),
                Some("start") => start_v = Some(fv),
                Some("end") => end_v = Some(fv),
                Some(_) | None => return None,
            }
        }
        let (s_v, start_v, end_v) = (s_v?, start_v?, end_v?);
        if !value::is_const_str_ptr(table, func.values[s_v].ty)
            || !is_local_const_zero_with(start_v, def_of)
        {
            return None;
        }
        let s_root = peel_local_copy_move_with(s_v, def_of);
        let end_root = peel_local_copy_move_with(end_v, def_of);
        let end_ok = if let Some(OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: len_src,
            ..
        }) = def_of(end_root).map(|op| &op.kind)
        {
            peel_str_or_as_bytes_root_with(table, *len_src, def_of) == s_root
        } else if let Some(OpKind::Call {
            args,
            semantic: CallSemantic::Standard(StandardOperation::StrLen),
            ..
        }) = def_of(end_root).map(|op| &op.kind)
        {
            args.len() == 1 && peel_local_copy_move_with(args[0], def_of) == s_root
        } else if let Some(OpKind::Const(ConstTree::Scalar { bits, .. })) =
            def_of(end_root).map(|op| &op.kind)
        {
            matches!(
                def_of(s_root).map(|op| &op.kind),
                Some(OpKind::Const(ConstTree::Str(sid)))
                    if interns
                        .str(*sid)
                        .is_some_and(|text| text.len() as u128 == *bits)
            )
        } else {
            false
        };
        return end_ok.then_some((s_v, chars_v));
    }
    None
}

/// Standalone fail-closed matcher for `OpKind::Aggregate` constructing `EncodeUtf16<'_>` from a
/// fresh `str::chars()` / patched 3-field `Chars { s, start: 0, end: len(s) }` and `extra == 0`,
/// returning the source `&str` `ValueId`.
pub(crate) fn match_func_str_encode_utf16_aggregate(
    func: &Func,
    interns: &Interns,
    ty: TypeId,
    variant: u32,
    fields: &[ValueId],
) -> Option<ValueId> {
    if variant != 0 || fields.len() != 2 || !is_encode_utf16_struct_ty(&interns.types, interns, ty)
    {
        return None;
    }
    let def_of = |v: ValueId| -> Option<&mires_jir_ssa::repr::Op> {
        func.blocks
            .iter()
            .find_map(|b| b.all_ops().find(|op| op.result == Some(v)))
    };
    match_encode_utf16_aggregate_with(func, interns, ty, variant, fields, &def_of).map(|(s, _)| s)
}

/// Whether `ty` is a raw pointer to `EncodeUtf16<'_>` (including `Box`/`Rc`/`Arc` which peel to
/// `*const EncodeUtf16`).
#[inline]
fn is_encode_utf16_raw_ptr_ty(table: &TypeTable, interns: &Interns, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::RawPointer { pointee, .. })
            if is_encode_utf16_struct_ty(table, interns, *pointee)
    )
}

/// Whether `ty` is `EncodeUtf16<'_>` by value or a reference/raw pointer to it.
#[inline]
fn is_encode_utf16_or_ptr_ty(table: &TypeTable, interns: &Interns, ty: TypeId) -> bool {
    is_encode_utf16_struct_ty(table, interns, ty)
        || table
            .pointee(ty)
            .is_some_and(|p| is_encode_utf16_struct_ty(table, interns, p))
}

/// Whether `ty` is `EncodeUtf16<'_>` by value or a Rust reference `&EncodeUtf16` / `&mut EncodeUtf16`
/// (matching `peel_ref_pointee` in `lower_encode_utf16_{next,size_hint}`).
#[inline]
fn is_encode_utf16_val_or_ref(table: &TypeTable, interns: &Interns, ty: TypeId) -> bool {
    if is_encode_utf16_struct_ty(table, interns, ty) {
        return true;
    }
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Reference { pointee, .. })
            if is_encode_utf16_struct_ty(table, interns, *pointee)
    )
}

/// Whether `ty` has an `Option<T>` layout constructible by `lower_encode_utf16_next`.
fn has_option_variant_layout(table: &TypeTable, interns: &Interns, ty: TypeId) -> bool {
    let variants = table.variants(table.peeled(ty));
    let Some(none_idx) = variants
        .iter()
        .position(|v| value::variant_name(interns, v) == "None")
    else {
        return false;
    };
    let Some(some_idx) = variants
        .iter()
        .position(|v| value::variant_name(interns, v) == "Some")
    else {
        return false;
    };
    let Some(some_key) = variants[some_idx]
        .fields
        .first()
        .and_then(|f| value::key_name(interns, f.key))
    else {
        return false;
    };
    value::enum_value(table, interns, ty, none_idx as u32, Vec::new()).is_some()
        && value::enum_value(
            table,
            interns,
            ty,
            some_idx as u32,
            vec![(some_key, crate::jsast::num(0))],
        )
        .is_some()
}

/// Whether `ty` has a `(usize, Option<usize>)` layout constructible by `lower_encode_utf16_size_hint`.
fn has_size_hint_tuple_layout(table: &TypeTable, interns: &Interns, ty: TypeId) -> bool {
    let Some(TypeKind::Tuple(elems)) = table.get(table.peeled(ty)).map(|d| &d.kind) else {
        return false;
    };
    if elems.len() != 2 {
        return false;
    }
    let opt_ty = elems[1];
    let variants = table.variants(table.peeled(opt_ty));
    let Some(some_idx) = variants
        .iter()
        .position(|v| value::variant_name(interns, v) == "Some")
    else {
        return false;
    };
    let Some(some_key) = variants[some_idx]
        .fields
        .first()
        .and_then(|f| value::key_name(interns, f.key))
    else {
        return false;
    };
    value::enum_value(
        table,
        interns,
        opt_ty,
        some_idx as u32,
        vec![(some_key, crate::jsast::num(0))],
    )
    .is_some()
}

/// Whether `ty` (or its peeled form) is a committed native JS collection (`HashMap`/`HashSet`/
/// `BTreeMap`/`BTreeSet`) whose internal Rust storage struct fields (`keys: Vec<K>`, `values:
/// Vec<V>`, etc.) are completely replaced at runtime by native JS `Map`/`Set`/dict storage.
fn is_committed_native_collection(table: &TypeTable, ty: TypeId, repr: &ReprOutcome) -> bool {
    let peeled = table.peeled(ty);
    repr.committed_collections().contains_key(&ty)
        || repr.committed_collections().contains_key(&peeled)
        || repr.committed_map_configs.contains_key(&ty)
        || repr.committed_map_configs.contains_key(&peeled)
}

/// Whether `sig` directly operates on a committed native collection whose key type (`args[0]`)
/// is `Vec<u16, Global>` or `&[u16]` (used to upgrade `win_signal` on reachable non-inlined
/// `repr.bodies` collection methods).
fn fn_sig_uses_u16_key_collection(types: &TypeTable, sig: &Signature, repr: &ReprOutcome) -> bool {
    sig.arguments
        .iter()
        .copied()
        .chain(std::iter::once(sig.result))
        .any(|raw_ty| {
            let mut cur = raw_ty;
            for _ in 0..4 {
                if is_committed_native_collection(types, cur, repr) {
                    if let Some(TypeKind::Adt { args, .. }) =
                        types.get(types.peeled(cur)).map(|d| &d.kind)
                    {
                        if let Some(&key_ty) = args.first() {
                            if is_u16_vec_ty(types, key_ty)
                                || is_u16_shared_slice_ref(types, key_ty)
                            {
                                return true;
                            }
                        }
                    }
                    break;
                }
                if let Some(pt) = types.pointee(cur) {
                    cur = pt;
                } else {
                    break;
                }
            }
            false
        })
}

fn ty_contains_matching(table: &TypeTable, root: TypeId, pred: impl FnMut(TypeId) -> bool) -> bool {
    ty_contains_matching_with_repr(table, root, None, pred)
}

fn ty_contains_matching_with_repr(
    table: &TypeTable,
    root: TypeId,
    repr: Option<&ReprOutcome>,
    mut pred: impl FnMut(TypeId) -> bool,
) -> bool {
    let mut visited: BTreeSet<TypeId> = BTreeSet::new();
    let mut stack: Vec<TypeId> = vec![root];
    while let Some(ty) = stack.pop() {
        if !visited.insert(ty) {
            continue;
        }
        if pred(ty) {
            return true;
        }
        let Some(desc) = table.get(ty) else {
            continue;
        };
        // Committed native JS collections (`HashMap`/`HashSet`/`BTreeMap`/`BTreeSet`) replace
        // their internal Rust struct fields (`keys: Vec<K>`, `values: Vec<V>`, etc.) with native
        // JS storage; only their generic arguments (`K`, `V`, ...) remain live at runtime.
        if repr.is_some_and(|r| is_committed_native_collection(table, ty, r)) {
            if let TypeKind::Adt { args, .. } = &desc.kind {
                stack.extend(args.iter().copied());
                continue;
            }
        }
        if desc.js.peeled != ty {
            stack.push(desc.js.peeled);
        }
        match &desc.kind {
            TypeKind::Reference { pointee, .. }
            | TypeKind::RawPointer { pointee, .. }
            | TypeKind::Slice(pointee)
            | TypeKind::Pattern(pointee)
            | TypeKind::Array {
                element: pointee, ..
            } => stack.push(*pointee),
            TypeKind::Tuple(elems) => stack.extend(elems.iter().copied()),
            TypeKind::Adt { args, kind, .. } => {
                stack.extend(args.iter().copied());
                match kind {
                    AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                        for f in fields {
                            stack.push(f.ty);
                        }
                    }
                    AdtKind::Enum { variants, .. } => {
                        for v in variants {
                            for f in &v.fields {
                                stack.push(f.ty);
                            }
                        }
                    }
                    AdtKind::Opaque => {}
                }
            }
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                stack.extend(upvars.iter().copied());
            }
            TypeKind::Coroutine(desc) => {
                stack.extend(desc.upvars.iter().copied());
                for local in &desc.saved_locals {
                    stack.push(local.ty);
                }
            }
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Opaque
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Foreign(_) => {}
        }
        for f in desc.aggregate_fields() {
            stack.push(f.ty);
        }
    }
    false
}

/// Recursively checks (iteratively, cycle-safe) whether `ty` mentions any `[u16]` container
/// (`Vec<u16>`, `Box<[u16]>`, `Rc<[u16]>`, `Arc<[u16]>`, `&[u16]`, `&mut [u16]`, `*const/*mut [u16]`,
/// `[u16]`) anywhere inside its type graph.
pub fn ty_contains_u16_container(table: &TypeTable, root: TypeId) -> bool {
    ty_contains_matching(table, root, |ty| {
        is_u16_slice_ty(table, ty)
            || is_u16_vec_ty(table, ty)
            || is_u16_box_slice_ty(table, ty)
            || is_u16_rc_slice_ty(table, ty)
            || is_u16_shared_slice_ref(table, ty)
            || is_u16_mut_slice_ref(table, ty)
            || is_u16_raw_ptr_ty(table, ty)
    })
}

/// Like [`ty_contains_u16_container`], but for committed native JS collections in `repr`
/// (`HashMap<u16, u16>`, `HashSet<u16>`, etc.) walks only generic type arguments (`K`, `V`)
/// instead of replaced internal Rust `Vec<K>`/`Vec<V>` fields.
fn ty_contains_u16_container_with_repr(
    table: &TypeTable,
    root: TypeId,
    repr: &ReprOutcome,
) -> bool {
    ty_contains_matching_with_repr(table, root, Some(repr), |ty| {
        is_u16_slice_ty(table, ty)
            || is_u16_vec_ty(table, ty)
            || is_u16_box_slice_ty(table, ty)
            || is_u16_rc_slice_ty(table, ty)
            || is_u16_shared_slice_ref(table, ty)
            || is_u16_mut_slice_ref(table, ty)
            || is_u16_raw_ptr_ty(table, ty)
    })
}

/// Recursively checks whether `ty` mentions `core::str::iter::EncodeUtf16<'_>` anywhere inside
/// its type graph.
fn ty_contains_encode_utf16(table: &TypeTable, interns: &Interns, root: TypeId) -> bool {
    ty_contains_matching(table, root, |ty| {
        is_encode_utf16_struct_ty(table, interns, ty)
    })
}

/// Like [`ty_contains_encode_utf16`], ignoring dead internal fields of committed native JS
/// collections in `repr`.
fn ty_contains_encode_utf16_with_repr(
    table: &TypeTable,
    interns: &Interns,
    root: TypeId,
    repr: &ReprOutcome,
) -> bool {
    ty_contains_matching_with_repr(table, root, Some(repr), |ty| {
        is_encode_utf16_struct_ty(table, interns, ty)
    })
}

/// Whether `ty` (after peeling transparent wrappers) is `core::str::Chars<'_>`.
fn is_str_chars_struct_ty(table: &TypeTable, interns: &Interns, ty: TypeId) -> bool {
    let Some(TypeKind::Adt {
        kind: AdtKind::Struct { name, fields, .. },
        ..
    }) = table.get(table.peeled(ty)).map(|d| &d.kind)
    else {
        return false;
    };
    if interns.str(*name) != Some("Chars") {
        return false;
    }
    let has_mires_fields = fields.len() == 3
        && fields
            .iter()
            .any(|f| value::key_name(interns, f.key).as_deref() == Some("s"))
        && fields
            .iter()
            .any(|f| value::key_name(interns, f.key).as_deref() == Some("start"))
        && fields
            .iter()
            .any(|f| value::key_name(interns, f.key).as_deref() == Some("end"));
    let has_slice_iter_field = fields.iter().any(|f| {
        value::key_name(interns, f.key).as_deref() == Some("iter")
            && table
                .get(table.peeled(f.ty))
                .is_some_and(|d| d.iterator() == IteratorIdentity::Slice)
    });
    has_mires_fields || has_slice_iter_field
}

/// Recursively checks whether `ty` mentions `core::str::Chars<'_>` anywhere inside its type graph.
fn ty_contains_str_chars(table: &TypeTable, interns: &Interns, root: TypeId) -> bool {
    ty_contains_matching(table, root, |ty| is_str_chars_struct_ty(table, interns, ty))
}

/// Whether the cyclic CFG strongly connected component `scc` is driven by a UTF-16 / Unicode
/// text iterator (`EncodeUtf16` or `str::Chars`, directly via `EncodeUtf16Next` / `CharsNext` or
/// through an iterator adapter like `Map<EncodeUtf16<'_>, F>`).
///
/// Text-transform loops such as `s.encode_utf16().map(...).collect::<Vec<u16>>()` build a
/// string-length `Vec<u16>` directly from JS UTF-16 code units and do not represent arbitrary
/// numeric `Vec<u16>` accumulators that regress under `Utf16StrPlan`.
fn scc_is_utf16_text_transform_loop(
    func: &Func,
    types: &TypeTable,
    interns: &Interns,
    scc: &[usize],
) -> bool {
    let is_text_iter_ty = |ty: TypeId| {
        ty_contains_encode_utf16(types, interns, ty) || ty_contains_str_chars(types, interns, ty)
    };
    for &bi in scc {
        let block = &func.blocks[RBlockId(bi as u32)];
        if block
            .params
            .iter()
            .any(|&p| is_text_iter_ty(func.values[p].ty))
        {
            return true;
        }
        for op in block.all_ops() {
            if matches!(
                op.kind,
                OpKind::Call {
                    semantic: CallSemantic::Standard(
                        StandardOperation::EncodeUtf16Next
                            | StandardOperation::CharsNext
                            | StandardOperation::CharsNextBack
                    ),
                    ..
                }
            ) {
                return true;
            }
            if op
                .result
                .is_some_and(|res| is_text_iter_ty(func.values[res].ty))
            {
                return true;
            }
            let mut uses_text_iter = false;
            op.kind.for_each_use(|u| {
                if !uses_text_iter && is_text_iter_ty(func.values[u].ty) {
                    uses_text_iter = true;
                }
            });
            if uses_text_iter {
                return true;
            }
            if let OpKind::CellLoad(c)
            | OpKind::CellStore { cell: c, .. }
            | OpKind::BorrowView {
                root: Root::Cell(c),
                ..
            } = &op.kind
            {
                if is_text_iter_ty(func.cells[*c].ty) {
                    return true;
                }
            }
        }
    }
    false
}

/// Classification of every [`StandardOperation`] with respect to `Utf16StrPlan`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Utf16StdOpClass {
    /// Unconditionally intercepted at the call site under `Utf16StrPlan`.
    InterceptAlways,
    /// Intercepted at the call site only when `native_string` is enabled (not `fat_str` / raw
    /// `String`), matching `lower_str_from_utf16` / `lower_str_from_utf16_lossy`.
    InterceptNativeString,
    /// Intercepted when arg 0 is `&mut [u16]`.
    InterceptArg0MutSlice,
    /// Intercepted when arg 0 is `&[u16]`.
    InterceptArg0SharedSlice,
    /// Intercepted when arg 0 is `&Vec<u16, Global>` or `&mut Vec<u16, Global>`.
    InterceptArg0VecRef,
    /// Intercepted when arg 0 is `&mut Vec<u16, Global>` and arg 1 is `Vec<u16, Global>`.
    InterceptVecExtendFromVec,
    /// Intercepted when result is `Rc<[u16], Global>` or `Arc<[u16], Global>`.
    InterceptResRcSlice,
    /// Intercepted when arg 0's pointee is `Rc<[u16], Global>` or `Arc<[u16], Global>`.
    InterceptArg0PointeeRcSlice,
    /// Intercepted when result is `Vec<u16, Global>`.
    InterceptResVec,
    /// Intercepted when arg 0 is `Vec<u16, Global>`.
    InterceptArg0Vec,
    /// `str::encode_utf16` intercepted whole-program under `Utf16StrPlan`.
    InterceptStrEncodeUtf16,
    /// `EncodeUtf16::next` intercepted whole-program under `Utf16StrPlan`.
    InterceptEncodeUtf16Next,
    /// `EncodeUtf16::size_hint` intercepted whole-program under `Utf16StrPlan`.
    InterceptEncodeUtf16SizeHint,
    /// `EncodeUtf16::count` intercepted whole-program under `Utf16StrPlan`.
    InterceptEncodeUtf16Count,
    /// Forbidden when arg 0 is `&Vec<u16, Global>` or `&mut Vec<u16, Global>`.
    ForbidArg0VecRef,
    /// Forbidden when result is `Vec<u16, Global>`.
    ForbidResVec,
    /// Forbidden when arg 0 is `&mut [u16]`.
    ForbidArg0MutSlice,
    /// Forbidden when result mentions any `[u16]` container.
    ForbidResContainer,
    /// Neither intercepted nor forbidden by `Utf16StrPlan`.
    Other,
}

fn classify_utf16_std_op(op: StandardOperation) -> Utf16StdOpClass {
    use StandardOperation as S;
    use Utf16StdOpClass as C;
    match op {
        S::SliceStartsWithU16
        | S::SliceEndsWithU16
        | S::SliceEqU16
        | S::SliceCmpU16
        | S::VecFromEncodeUtf16
        | S::VecExtendEncodeUtf16 => C::InterceptAlways,
        S::StrFromUtf16 | S::StrFromUtf16Lossy => C::InterceptNativeString,
        S::SliceReverse => C::InterceptArg0MutSlice,
        S::SliceToVec => C::InterceptArg0SharedSlice,
        S::VecTruncate
        | S::VecClear
        | S::VecShrinkToFit
        | S::VecExtendFromSlice
        | S::VecClone
        | S::VecResize
        | S::NativeVecAsSlice
        | S::NativeVecAsMutSlice
        | S::NativeVecReserve
        | S::NativeVecReserveExact
        | S::NativeVecTryReserve
        | S::NativeVecTryReserveExact
        | S::NativeVecShrinkTo
        | S::NativeVecTryShrinkTo
        | S::NativeVecGrowOne
        | S::NativeVecPush
        | S::NativeVecPop
        | S::VecAsSlice
        | S::VecLen
        | S::VecIsEmpty => C::InterceptArg0VecRef,
        S::VecExtendFromVec => C::InterceptVecExtendFromVec,
        S::RcFromVec | S::RcFromSliceCopy | S::RcFromBox => C::InterceptResRcSlice,
        S::RcClone | S::RcDeref | S::RcDrop | S::RcSameAlloc => C::InterceptArg0PointeeRcSlice,
        S::NativeVecNew
        | S::NativeVecWithCapacity
        | S::NativeVecFromElemZeroed
        | S::NativeVecFromArray => C::InterceptResVec,
        S::NativeVecIntoBoxedSlice => C::InterceptArg0Vec,
        S::NativeVecCapacity
        | S::VecCapacity
        | S::NativeVecAsPtr
        | S::NativeVecAsMutPtr
        | S::NativeVecPushMut
        | S::VecPushMut
        | S::VecRemove
        | S::VecSwapRemove
        | S::VecInsert
        | S::VecSplitOff
        | S::VecAppend
        | S::VecIterMut
        | S::VecIndexMut
        | S::VecRangeIndexMut
        | S::VecAsMutSlice => C::ForbidArg0VecRef,
        S::NativeVecFromRawParts => C::ForbidResVec,
        S::SliceSwap | S::SliceCopyFromSlice | S::SliceSort | S::SliceSortCmp => {
            C::ForbidArg0MutSlice
        }
        S::TypedAlloc | S::TypedRealloc | S::RcAllocSlice | S::ArcAllocSlice => {
            C::ForbidResContainer
        }
        // Unrelated string/map/sync/format ops or ops whose MIR bodies remain reachable and audited.
        S::VecNew | S::VecWithCapacity | S::VecPush | S::VecReserve | S::VecPop => C::Other,
        S::VecIndex | S::VecDrop | S::VecReserveExact => C::Other,
        S::VecFromElem | S::VecRangeIndex | S::VecFromBoxArray | S::VecIter => C::Other,
        S::VecReplace | S::VecMemSwap | S::CellSwap | S::BoxNew | S::BoxDrop => C::Other,
        S::RcStrongCount | S::RcGetMut | S::RcMakeMut | S::RcTryUnwrap => C::Other,
        S::TypedDealloc
        | S::TypedDeallocRaw
        | S::ManagedDealloc
        | S::DropInPlace
        | S::NoAllocShimMarker
        | S::TypeIdEq => C::Other,
        S::TypeIdPartialEq | S::TypeIdPartialNe => C::Other,
        S::StringNew | S::StringWithCapacity | S::StringLen | S::StringCapacity => C::Other,
        S::StringPush | S::StringPushStr | S::StringClear | S::StringAsStr => C::Other,
        S::StringDrop | S::StringFmtWriteStr | S::StringFmtWriteChar => C::Other,
        S::StringFmtWriteFmt | S::F64SpecToString | S::IntToString => C::Other,
        S::BoolToString | S::CharToString | S::FormatArgumentNewDisplay => C::Other,
        S::FormatArgumentNewLowerHex | S::FormatArgumentNewUpperHex => C::Other,
        S::FormatArgsNew | S::FormatArgsToString | S::F64FromStr | S::F32FromStr => C::Other,
        S::StrLen | S::StrIsCharBoundary | S::StrStartsWith | S::StrEndsWith => C::Other,
        S::StrFind | S::StrRFind | S::StrContains | S::StrIndex | S::StrEq => C::Other,
        S::StrCmp | S::StrStripPrefix | S::StrStripSuffix | S::StrTrim => C::Other,
        S::StrTrimStart | S::StrTrimEnd | S::StrGet | S::StrPartialCmp => C::Other,
        S::StrIsAscii | S::StrToLowercase | S::StrToUppercase | S::StrByteAt => C::Other,
        S::StrSliceUnchecked | S::StrEqIgnoreAsciiCase | S::StrTrimAscii => C::Other,
        S::StrTrimAsciiStart | S::StrTrimAsciiEnd | S::StrReplace => C::Other,
        S::StrReplacen | S::StrSplitOnce | S::StrRsplitOnce | S::StrChars => C::Other,
        S::CharsNext | S::CharsNextBack | S::CharsCount | S::CharsAsStr => C::Other,
        S::CharsSizeHint | S::SliceIsAscii | S::SliceContainsU8 => C::Other,
        S::SliceStartsWithU8 | S::SliceEndsWithU8 => C::Other,
        S::StrEncodeUtf16 => C::InterceptStrEncodeUtf16,
        S::EncodeUtf16Next => C::InterceptEncodeUtf16Next,
        S::EncodeUtf16SizeHint => C::InterceptEncodeUtf16SizeHint,
        S::EncodeUtf16Count => C::InterceptEncodeUtf16Count,
        S::NativeStrNew | S::NativeStrWithCapacity | S::NativeStrFromStr => C::Other,
        S::NativeStrAsStr | S::NativeStrLen | S::NativeStrCapacity => C::Other,
        S::NativeStrPushStr | S::NativeStrPush | S::NativeStrClear => C::Other,
        S::NativeStrTruncate | S::NativeStrReserve | S::NativeStrShrinkTo => C::Other,
        S::NativeStrFromVec | S::NativeStrIntoBytes | S::NativeStrReplaceSlice => C::Other,
        S::NativeStrExtendWithin | S::NativeStrCloneFrom | S::NativeStrPop => C::Other,
        S::NativeStrToAsciiLowercase | S::NativeStrToAsciiUppercase => C::Other,
        S::NativeStrRepeat => C::Other,
        S::BstrEq | S::BstrCmp | S::BstrStartsWith | S::BstrEndsWith => C::Other,
        S::BstrContains | S::BstrFindChar | S::BstrRfindChar | S::BstrFindStr => C::Other,
        S::BstrRfindStr => C::Other,
        S::BTreeMapNew | S::BTreeMapLen | S::BTreeMapIsEmpty | S::BTreeMapClear => C::Other,
        S::BTreeMapContainsKey | S::BTreeMapGet | S::BTreeMapGetMut => C::Other,
        S::BTreeMapInsert | S::BTreeMapRemove | S::BTreeMapDrop | S::BTreeMapClone => C::Other,
        S::BTreeMapIter | S::BTreeMapIterNext | S::BTreeMapIterNextBack => C::Other,
        S::BTreeMapIterSizeHint | S::BTreeMapIterLen | S::BTreeMapIterClone => C::Other,
        S::BTreeMapIterDefault | S::BTreeMapKeys | S::BTreeMapKeysNext => C::Other,
        S::BTreeMapKeysNextBack | S::BTreeMapKeysSizeHint | S::BTreeMapKeysLen => C::Other,
        S::BTreeMapKeysClone | S::BTreeMapKeysDefault | S::BTreeMapValues => C::Other,
        S::BTreeMapValuesNext | S::BTreeMapValuesNextBack => C::Other,
        S::BTreeMapValuesSizeHint | S::BTreeMapValuesLen | S::BTreeMapValuesClone => C::Other,
        S::BTreeMapValuesDefault | S::BTreeMapIntoIter | S::BTreeMapIntoIterNext => C::Other,
        S::BTreeMapIntoIterNextBack | S::BTreeMapIntoIterSizeHint => C::Other,
        S::BTreeMapIntoIterLen | S::BTreeMapIntoIterDrop => C::Other,
        S::BTreeMapIntoIterDefault => C::Other,
        S::RcNew | S::RcFromStr | S::RcFromString | S::RefCellNew => C::Other,
        S::RefCellBorrow | S::RefCellBorrowMut | S::RefCellIntoInner => C::Other,
        S::RefCellGetMut | S::RefCellReplace | S::RefCellRefDeref => C::Other,
        S::RefCellRefMutDeref | S::RefCellRefMutDerefMut => C::Other,
        S::MutexNew | S::MutexLock | S::MutexTryLock | S::MutexIntoInner => C::Other,
        S::MutexGetMut | S::MutexIsPoisoned | S::MutexClearPoison => C::Other,
        S::MutexGuardDeref | S::MutexGuardDerefMut => C::Other,
        S::RwLockNew | S::RwLockRead | S::RwLockTryRead | S::RwLockWrite => C::Other,
        S::RwLockTryWrite | S::RwLockIntoInner | S::RwLockGetMut => C::Other,
        S::RwLockIsPoisoned | S::RwLockClearPoison | S::RwLockReadGuardDeref => C::Other,
        S::RwLockWriteGuardDeref | S::RwLockWriteGuardDerefMut => C::Other,
        S::PanicHasCustomHook
        | S::PanicHookInstall
        | S::SliceRevSwap
        | S::SliceAlignTo
        | S::SliceCmp
        | S::PtrSwapNonOverlapping
        | S::PartialOrdLt
        | S::ZipNew
        | S::RcPtrEq
        | S::NativeRcNew
        | S::NativeRcClone
        | S::NativeRcDeref
        | S::NativeRcDrop
        | S::NativeRcStrongCount
        | S::NativeRcWeakCount
        | S::NativeRcDowngrade
        | S::NativeRcGetMutUnchecked
        | S::NativeRcIsUnique
        | S::NativeRcDetachWeak
        | S::NativeRcTryTake
        | S::NativeRcFromVec
        | S::NativeRcFromSliceCopy
        | S::NativeRcFromStr
        | S::NativeRcFromString
        | S::NativeRcAsPtr
        | S::NativeRcIntoRaw
        | S::NativeRcFromRaw
        | S::NativeRcIncStrong
        | S::NativeRcDecStrong
        | S::NativeRcNewCyclicAlloc
        | S::NativeRcNewCyclicInit
        | S::NativeRcDowncastUnchecked
        | S::NativeWeakNew
        | S::NativeWeakClone
        | S::NativeWeakDrop
        | S::NativeWeakUpgrade
        | S::NativeWeakStrongCount
        | S::NativeWeakWeakCount
        | S::NativeWeakPtrEq
        | S::NativeWeakAsPtr
        | S::NativeWeakIntoRaw
        | S::NativeWeakFromRaw => C::Other,
    }
}

/// Whether a direct call with `(op, args, result)` is unconditionally intercepted at the call site
/// when `Utf16StrPlan` is active (so its Rust fallback body is never entered).
pub fn is_utf16_str_intercepted_call(
    op: StandardOperation,
    args: &[ValueId],
    result: Option<ValueId>,
    func: &Func,
    table: &TypeTable,
    native_string_enabled: bool,
) -> bool {
    use Utf16StdOpClass as C;
    let first_arg_ty = args.first().map(|&a| func.values[a].ty);
    let res_ty = result.map(|r| func.values[r].ty);
    match classify_utf16_std_op(op) {
        C::InterceptAlways => true,
        C::InterceptNativeString => native_string_enabled,
        C::InterceptArg0MutSlice => first_arg_ty.is_some_and(|ty| is_u16_mut_slice_ref(table, ty)),
        C::InterceptArg0SharedSlice => {
            first_arg_ty.is_some_and(|ty| is_u16_shared_slice_ref(table, ty))
        }
        C::InterceptArg0VecRef => first_arg_ty.is_some_and(|ty| is_u16_vec_ref_ty(table, ty)),
        C::InterceptVecExtendFromVec => {
            first_arg_ty.is_some_and(|ty| is_u16_vec_ref_ty(table, ty))
                && args
                    .get(1)
                    .is_some_and(|&a| is_u16_vec_ty(table, func.values[a].ty))
        }
        C::InterceptResRcSlice => res_ty.is_some_and(|ty| is_u16_rc_slice_ty(table, ty)),
        C::InterceptArg0PointeeRcSlice => first_arg_ty
            .and_then(|ty| table.pointee(ty))
            .is_some_and(|p| is_u16_rc_slice_ty(table, p)),
        C::InterceptResVec => res_ty.is_some_and(|ty| is_u16_vec_ty(table, ty)),
        C::InterceptArg0Vec => first_arg_ty.is_some_and(|ty| is_u16_vec_ty(table, ty)),
        C::InterceptStrEncodeUtf16
        | C::InterceptEncodeUtf16Next
        | C::InterceptEncodeUtf16SizeHint
        | C::InterceptEncodeUtf16Count
        | C::ForbidArg0VecRef
        | C::ForbidResVec
        | C::ForbidArg0MutSlice
        | C::ForbidResContainer
        | C::Other => false,
    }
}

/// Whether `op` is a `str::encode_utf16` / `EncodeUtf16::{next, size_hint, count}` call that
/// `lower_utf16_str_call` unconditionally intercepts under `Utf16StrPlan` (in both `HostUtf16`
/// and `Bytes` modes), so its Rust fallback body (`EncodeUtf16::next` -> `encode_utf16_raw`)
/// is never entered.
fn is_utf16_str_encode_utf16_intercepted(
    op: StandardOperation,
    args: &[ValueId],
    result: Option<ValueId>,
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
) -> bool {
    use Utf16StdOpClass as C;
    match classify_utf16_std_op(op) {
        C::InterceptStrEncodeUtf16 => {
            args.len() == 1
                && result
                    .is_none_or(|r| is_encode_utf16_struct_ty(table, interns, func.values[r].ty))
        }
        C::InterceptEncodeUtf16Next => {
            args.len() == 1
                && is_encode_utf16_val_or_ref(table, interns, func.values[args[0]].ty)
                && result
                    .is_none_or(|r| has_option_variant_layout(table, interns, func.values[r].ty))
        }
        C::InterceptEncodeUtf16SizeHint => {
            args.len() == 1
                && is_encode_utf16_val_or_ref(table, interns, func.values[args[0]].ty)
                && result
                    .is_none_or(|r| has_size_hint_tuple_layout(table, interns, func.values[r].ty))
        }
        C::InterceptEncodeUtf16Count => {
            args.len() == 1 && is_encode_utf16_struct_ty(table, interns, func.values[args[0]].ty)
        }
        C::InterceptAlways
        | C::InterceptNativeString
        | C::InterceptArg0MutSlice
        | C::InterceptArg0SharedSlice
        | C::InterceptArg0VecRef
        | C::InterceptVecExtendFromVec
        | C::InterceptResRcSlice
        | C::InterceptArg0PointeeRcSlice
        | C::InterceptResVec
        | C::InterceptArg0Vec
        | C::ForbidArg0VecRef
        | C::ForbidResVec
        | C::ForbidArg0MutSlice
        | C::ForbidResContainer
        | C::Other => false,
    }
}

/// Whether `op` is a `NativeVec` / `Vec` / `Slice` standard operation that is forbidden on `[u16]`
/// under `Utf16StrPlan` (e.g. capacity observation, raw pointer extraction, in-place mutation).
fn is_forbidden_u16_std_op(
    op: StandardOperation,
    args: &[ValueId],
    result: Option<ValueId>,
    func: &Func,
    table: &TypeTable,
) -> bool {
    use Utf16StdOpClass as C;
    let first_arg_ty = args.first().map(|&a| func.values[a].ty);
    let res_ty = result.map(|r| func.values[r].ty);
    match classify_utf16_std_op(op) {
        C::ForbidArg0VecRef => first_arg_ty.is_some_and(|ty| is_u16_vec_ref_ty(table, ty)),
        C::ForbidResVec => res_ty.is_some_and(|ty| is_u16_vec_ty(table, ty)),
        C::ForbidArg0MutSlice => first_arg_ty.is_some_and(|ty| is_u16_mut_slice_ref(table, ty)),
        C::ForbidResContainer => res_ty.is_some_and(|ty| ty_contains_u16_container(table, ty)),
        C::InterceptAlways
        | C::InterceptNativeString
        | C::InterceptArg0MutSlice
        | C::InterceptArg0SharedSlice
        | C::InterceptArg0VecRef
        | C::InterceptVecExtendFromVec
        | C::InterceptResRcSlice
        | C::InterceptArg0PointeeRcSlice
        | C::InterceptResVec
        | C::InterceptArg0Vec
        | C::InterceptStrEncodeUtf16
        | C::InterceptEncodeUtf16Next
        | C::InterceptEncodeUtf16SizeHint
        | C::InterceptEncodeUtf16Count
        | C::Other => false,
    }
}

/// Stateful per-function chain recognizer and fail-closed legality auditor for [`Utf16StrPlan`].
struct Utf16FuncChainAnalyzer<'a> {
    func: &'a Func,
    table: &'a TypeTable,
    interns: &'a Interns,
    native_string_enabled: bool,
    def_site: Vec<Option<(RBlockId, usize)>>,
    uses: Vec<Vec<(RBlockId, usize)>>,
    cell_uses: Vec<Vec<(RBlockId, usize)>>,
    term_used: BTreeSet<ValueId>,
    mut_slice_to_vec: BTreeMap<ValueId, (ValueId, RBlockId, usize)>,
    candidate_skips: BTreeSet<ValueId>,
    reverse_chain_skips: BTreeSet<ValueId>,
    accounted_uses: BTreeSet<(ValueId, RBlockId, usize)>,
    out: Utf16FuncChains,
    debug: bool,
}

impl<'a> Utf16FuncChainAnalyzer<'a> {
    fn new(
        func: &'a Func,
        table: &'a TypeTable,
        interns: &'a Interns,
        native_string_enabled: bool,
    ) -> Self {
        let mut def_site: Vec<Option<(RBlockId, usize)>> = vec![None; func.values.len()];
        let mut uses: Vec<Vec<(RBlockId, usize)>> = vec![Vec::new(); func.values.len()];
        let mut cell_uses: Vec<Vec<(RBlockId, usize)>> = vec![Vec::new(); func.cells.len()];
        let mut term_used: BTreeSet<ValueId> = BTreeSet::new();
        for (bi, block) in func.blocks.iter().enumerate() {
            let blk = RBlockId(bi as u32);
            for (oi, op) in block.all_ops().enumerate() {
                if let Some(res) = op.result {
                    def_site[res.0 as usize] = Some((blk, oi));
                }
                op.kind.for_each_use(|v| uses[v.0 as usize].push((blk, oi)));
                if let Some(c) = op_cell_id(&op.kind) {
                    cell_uses[c.0 as usize].push((blk, oi));
                }
            }
            block.term.for_each_use(|v| {
                term_used.insert(v);
            });
        }
        Self {
            func,
            table,
            interns,
            native_string_enabled,
            def_site,
            uses,
            cell_uses,
            term_used,
            mut_slice_to_vec: BTreeMap::new(),
            candidate_skips: BTreeSet::new(),
            reverse_chain_skips: BTreeSet::new(),
            accounted_uses: BTreeSet::new(),
            out: Utf16FuncChains::default(),
            debug: debug_enabled(),
        }
    }

    fn op_at(&self, blk: RBlockId, oi: usize) -> Option<&'a mires_jir_ssa::repr::Op> {
        self.func.blocks[blk].all_ops().nth(oi)
    }

    fn def_of(&self, v: ValueId) -> Option<&'a mires_jir_ssa::repr::Op> {
        let (blk, oi) = self.def_site.get(v.0 as usize).copied().flatten()?;
        self.op_at(blk, oi)
    }

    fn fail(&mut self, reason: &'static str) -> bool {
        self.out.illegal_reason = Some(reason);
        false
    }

    /// Traces pointer `cur` back through `Copy`/`Move`, optional single `Offset(start)`,
    /// `Cast::PtrToPtr`/`Subtype`, and `RawView([Deref])`/`BorrowView([Deref])` to a root
    /// satisfying `is_root`. Returns `(root, optional_start, intermediate_vals_to_skip)`.
    fn trace_slice_ptr(
        &self,
        mut cur: ValueId,
        is_root: &dyn Fn(ValueId) -> bool,
    ) -> Option<(ValueId, Option<ValueId>, Vec<ValueId>)> {
        let mut start: Option<ValueId> = None;
        let mut intermediates: Vec<ValueId> = Vec::new();
        for _ in 0..12 {
            if is_root(cur) {
                return Some((cur, start, intermediates));
            }
            let op = self.def_of(cur)?;
            intermediates.push(cur);
            match &op.kind {
                OpKind::Copy(src) | OpKind::Move(src) => cur = *src,
                OpKind::Cast { kind, v: src, .. } => {
                    if matches!(kind, CastKind::PtrToPtr | CastKind::Subtype) {
                        cur = *src;
                    } else {
                        return None;
                    }
                }
                OpKind::RawView { root, path, .. } | OpKind::BorrowView { root, path, .. } => {
                    if let Root::Value(src) = root {
                        if path.is_empty() || matches!(path.as_slice(), [Proj::Deref]) {
                            cur = *src;
                        } else {
                            return None;
                        }
                    } else {
                        return None;
                    }
                }
                OpKind::Binary { op: bop, l, r, .. } => {
                    if *bop == BinaryOp::Offset && start.is_none() {
                        start = Some(*r);
                        cur = *l;
                    } else {
                        return None;
                    }
                }
                OpKind::Intrinsic { name, args, .. } => {
                    if start.is_none()
                        && args.len() == 2
                        && matches!(self.interns.str(*name), Some("offset" | "arith_offset"))
                    {
                        start = Some(args[1]);
                        cur = args[0];
                    } else {
                        return None;
                    }
                }
                // Any other defining op breaks the slice-pointer chain (fail closed).
                OpKind::Const(_)
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
                | OpKind::SetField { .. }
                | OpKind::Discriminant(_)
                | OpKind::SetDiscriminant { .. }
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::SliceView { .. }
                | OpKind::Deref(_)
                | OpKind::StoreThrough { .. }
                | OpKind::Unary { .. }
                | OpKind::Call { .. }
                | OpKind::Host { .. }
                | OpKind::Drop { .. }
                | OpKind::Assert { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. }
                | OpKind::NativeMap(_)
                | OpKind::NativeRc(_)
                | OpKind::NativeVec(_)
                | OpKind::SoaVec(_)
                | OpKind::VtableEq { .. } => return None,
            }
        }
        None
    }

    fn record_chain_intermediates(&mut self, intermediates: Vec<ValueId>, is_reverse: bool) {
        for iv in intermediates {
            self.candidate_skips.insert(iv);
            if is_reverse {
                self.reverse_chain_skips.insert(iv);
            }
            if let Some((ib, io)) = self.def_site[iv.0 as usize] {
                if let Some(iop) = self.op_at(ib, io) {
                    iop.kind.for_each_use(|child| {
                        if is_u16_raw_ptr_ty(self.table, self.func.values[child].ty)
                            || is_u16_mut_slice_ref(self.table, self.func.values[child].ty)
                        {
                            self.accounted_uses.insert((child, ib, io));
                        }
                    });
                }
            }
        }
    }

    /// Pass 1: Identify `NativeVecAsMutSlice(&mut Vec<u16>)` producers.
    fn collect_mut_slice_producers(&mut self) {
        for (bi, block) in self.func.blocks.iter().enumerate() {
            let blk = RBlockId(bi as u32);
            for (oi, op) in block.all_ops().enumerate() {
                let Some(res) = op.result else { continue };
                let vec_ref = match &op.kind {
                    OpKind::Call {
                        semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutSlice),
                        args,
                        ..
                    } => match args.as_slice() {
                        [vec_ref] => Some(*vec_ref),
                        _ => None,
                    },
                    OpKind::NativeVec(nv) => {
                        if let NativeVecAction::AsMutSlice { vec } = nv.action {
                            Some(vec)
                        } else {
                            None
                        }
                    }
                    OpKind::SoaVec(soa) => {
                        if let SoaVecAction::AsMutSlice { vec } = soa.action {
                            Some(vec)
                        } else {
                            None
                        }
                    }
                    OpKind::Const(_)
                    | OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Aggregate { .. }
                    | OpKind::Repeat { .. }
                    | OpKind::Field { .. }
                    | OpKind::SetField { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::CellAlloc(_)
                    | OpKind::CellLoad(_)
                    | OpKind::CellStore { .. }
                    | OpKind::BorrowView { .. }
                    | OpKind::RawView { .. }
                    | OpKind::SliceView { .. }
                    | OpKind::Deref(_)
                    | OpKind::StoreThrough { .. }
                    | OpKind::Binary { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Cast { .. }
                    | OpKind::Call { .. }
                    | OpKind::Intrinsic { .. }
                    | OpKind::Host { .. }
                    | OpKind::Drop { .. }
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::NativeRc(_)
                    | OpKind::VtableEq { .. } => None,
                };
                if let Some(vec_ref) = vec_ref {
                    if is_u16_mut_vec_ref_ty(self.table, self.func.values[vec_ref].ty) {
                        self.mut_slice_to_vec.insert(res, (vec_ref, blk, oi));
                    }
                }
            }
        }
    }

    fn try_recognize_subslice_chain(
        &mut self,
        blk: RBlockId,
        oi: usize,
        res: ValueId,
        ptr: ValueId,
        len: ValueId,
    ) {
        let rty = self.func.values[res].ty;
        if !(is_u16_shared_slice_ref(self.table, rty) || is_u16_raw_slice_ptr_ty(self.table, rty)) {
            return;
        }
        let table = self.table;
        let func = self.func;
        let is_root = |v: ValueId| {
            let ty = func.values[v].ty;
            is_u16_shared_slice_ref(table, ty)
                || is_u16_box_slice_ty(table, ty)
                || is_u16_rc_slice_ty(table, ty)
        };
        if let Some((root, start, intermediates)) = self.trace_slice_ptr(ptr, &is_root) {
            self.out
                .subslice_chains
                .insert(res, Utf16SubsliceChain { root, start, len });
            self.accounted_uses.insert((ptr, blk, oi));
            self.record_chain_intermediates(intermediates, false);
        }
    }

    fn try_recognize_reverse_chain(&mut self, blk: RBlockId, oi: usize, ms_arg: ValueId) -> bool {
        if !is_u16_mut_slice_ref(self.table, self.func.values[ms_arg].ty) {
            return true;
        }
        // Peel Copy/Move/reborrow on `ms_arg` to either `ms0` directly, `SliceView`,
        // or `BorrowView([Deref, Subslice])`.
        let mut cur = ms_arg;
        let mut local_skips: Vec<ValueId> = Vec::new();
        let mut found: Option<(ValueId, ValueId, Utf16ReverseRange)> = None;
        for _ in 0..8 {
            if let Some(&(vec_ref, _, _)) = self.mut_slice_to_vec.get(&cur) {
                found = Some((cur, vec_ref, Utf16ReverseRange::Whole));
                break;
            }
            let Some(cop) = self.def_of(cur) else { break };
            local_skips.push(cur);
            match &cop.kind {
                OpKind::Copy(src) | OpKind::Move(src) => cur = *src,
                OpKind::BorrowView {
                    root,
                    path,
                    mutable,
                } => {
                    if !*mutable {
                        break;
                    }
                    let Root::Value(src) = root else {
                        break;
                    };
                    if matches!(path.as_slice(), [Proj::Deref]) {
                        cur = *src;
                    } else {
                        if let [Proj::Deref, Proj::Subslice { from, to, from_end }] =
                            path.as_slice()
                        {
                            if let Some(&(vec_ref, _, _)) = self.mut_slice_to_vec.get(src) {
                                found = Some((
                                    *src,
                                    vec_ref,
                                    Utf16ReverseRange::ConstSubslice {
                                        from: *from,
                                        to: *to,
                                        from_end: *from_end,
                                    },
                                ));
                            }
                        }
                        break;
                    }
                }
                OpKind::SliceView { ptr, len } => {
                    let is_ms0 = |v: ValueId| self.mut_slice_to_vec.contains_key(&v);
                    if let Some((ms0, start, ptr_skips)) = self.trace_slice_ptr(*ptr, &is_ms0) {
                        let &(vec_ref, _, _) = &self.mut_slice_to_vec[&ms0];
                        local_skips.extend(ptr_skips);
                        found = Some((
                            ms0,
                            vec_ref,
                            Utf16ReverseRange::Dynamic { start, len: *len },
                        ));
                    }
                    break;
                }
                // Any other defining op stops reverse-target chain recognition.
                OpKind::Const(_)
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
                | OpKind::SetField { .. }
                | OpKind::Discriminant(_)
                | OpKind::SetDiscriminant { .. }
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::RawView { .. }
                | OpKind::Deref(_)
                | OpKind::StoreThrough { .. }
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Cast { .. }
                | OpKind::Call { .. }
                | OpKind::Intrinsic { .. }
                | OpKind::Host { .. }
                | OpKind::Drop { .. }
                | OpKind::Assert { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. }
                | OpKind::NativeMap(_)
                | OpKind::NativeRc(_)
                | OpKind::NativeVec(_)
                | OpKind::SoaVec(_)
                | OpKind::VtableEq { .. } => break,
            }
        }
        let Some((ms0, vec_ref, range)) = found else {
            return self.fail("unrecognized &[u16] SliceReverse target");
        };
        self.out
            .reverse_chains
            .insert(ms_arg, Utf16ReverseChain { vec_ref, range });
        self.out.as_mut_slice_len_roots.insert(ms0, vec_ref);
        self.accounted_uses.insert((ms_arg, blk, oi));
        self.candidate_skips.insert(ms0);
        self.reverse_chain_skips.insert(ms0);
        self.record_chain_intermediates(local_skips, true);
        true
    }

    /// Pass 2: Recognize immutable `&[u16]` `SliceView` subslice chains, `&mut [u16]`
    /// `SliceReverse` chains, and `PtrMetadata(ms0)` uses of `as_mut_slice_len_roots`.
    fn recognize_chains(&mut self) -> bool {
        for (bi, block) in self.func.blocks.iter().enumerate() {
            let blk = RBlockId(bi as u32);
            for (oi, op) in block.all_ops().enumerate() {
                if let (Some(res), OpKind::SliceView { ptr, len }) = (op.result, &op.kind) {
                    self.try_recognize_subslice_chain(blk, oi, res, *ptr, *len);
                }
                if let OpKind::Call {
                    semantic: CallSemantic::Standard(StandardOperation::SliceReverse),
                    args,
                    ..
                } = &op.kind
                {
                    if let [ms_arg] = args.as_slice() {
                        if !self.try_recognize_reverse_chain(blk, oi, *ms_arg) {
                            return false;
                        }
                    }
                }
            }
        }
        for (bi, block) in self.func.blocks.iter().enumerate() {
            let blk = RBlockId(bi as u32);
            for (oi, op) in block.all_ops().enumerate() {
                if let OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v,
                    ..
                } = &op.kind
                {
                    if self.out.as_mut_slice_len_roots.contains_key(v) {
                        self.accounted_uses.insert((*v, blk, oi));
                    }
                }
            }
        }
        true
    }

    /// Finalizes `skipped_values`: only skips values whose every use is accounted for and never
    /// crosses a terminator, failing closed if any mutable reverse-chain value escapes.
    fn finalize_skipped_values(&mut self) -> bool {
        let candidates: Vec<ValueId> = self.candidate_skips.iter().copied().collect();
        for v in candidates {
            let is_rev = self.reverse_chain_skips.contains(&v);
            if self.term_used.contains(&v) {
                if is_rev {
                    return self.fail("mut u16 slice/raw chain value escapes through terminator");
                }
                continue;
            }
            let all_ok = self.uses[v.0 as usize]
                .iter()
                .all(|&(ub, uo)| self.accounted_uses.contains(&(v, ub, uo)));
            if all_ok {
                self.out.skipped_values.insert(v);
            } else if is_rev {
                return self.fail("mut u16 slice/raw chain value has unaccounted use");
            }
        }
        true
    }

    /// Pass 3a: Fail-closed legality audit over all cells and block parameters.
    fn audit_cells_and_params(&mut self) -> bool {
        for (ci, cell) in self.func.cells.iter().enumerate() {
            if is_encode_utf16_raw_ptr_ty(self.table, self.interns, cell.ty) {
                return self.fail("cell holds raw pointer to EncodeUtf16");
            }
            if is_u16_mut_slice_ref(self.table, cell.ty) || is_u16_mut_elem_ref(self.table, cell.ty)
            {
                self.out.illegal_reason = Some("cell holds mut u16 slice or elem ref");
                if self.debug {
                    self.out.illegal_detail = Some(format!(
                        "cell c{ci} ty={:?}",
                        self.table.get(self.table.peeled(cell.ty)).map(|d| &d.kind)
                    ));
                }
                return false;
            }
        }
        for (bi, block) in self.func.blocks.iter().enumerate() {
            for &p in &block.params {
                let pty = self.func.values[p].ty;
                if is_encode_utf16_raw_ptr_ty(self.table, self.interns, pty) {
                    return self.fail("param carries raw pointer to EncodeUtf16");
                }
                if is_u16_mut_slice_ref(self.table, pty) || is_u16_mut_elem_ref(self.table, pty) {
                    self.out.illegal_reason = Some(if bi == 0 {
                        "param carries mut u16 slice or elem ref"
                    } else {
                        "block param carries mut u16 slice or elem ref"
                    });
                    if self.debug {
                        let mut incoming = Vec::new();
                        for (pbi, pblk) in self.func.blocks.iter().enumerate() {
                            pblk.term.for_each_target(|t| {
                                if t.block == RBlockId(bi as u32) {
                                    if let Some(pos) = block.params.iter().position(|&q| q == p) {
                                        if let Some(&arg) = t.args.get(pos) {
                                            incoming.push(format!(
                                                "bb{pbi}->v{}={:?}",
                                                arg.0,
                                                self.def_of(arg).map(|o| &o.kind)
                                            ));
                                        }
                                    }
                                }
                            });
                        }
                        self.out.illegal_detail = Some(format!(
                            "bb{bi} param v{} ty={:?} in=[{}]",
                            p.0,
                            self.table.get(self.table.peeled(pty)).map(|d| &d.kind),
                            incoming.join(", ")
                        ));
                    }
                    return false;
                }
            }
        }
        true
    }

    fn audit_borrow_view(
        &mut self,
        root: Root,
        path: &[Proj],
        mutable: bool,
        result: Option<ValueId>,
    ) -> bool {
        let root_ty = match root {
            Root::Value(v) => self.func.values[v].ty,
            Root::Cell(c) => self.func.cells[c].ty,
        };
        let root_is_u16_carrier = is_utf16_str_slice_carrier(self.table, root_ty)
            || is_u16_mut_slice_ref(self.table, root_ty)
            || is_u16_raw_elem_ptr_ty(self.table, root_ty);
        if root_is_u16_carrier && mutable {
            return self.fail("mutable BorrowView of [u16] carrier");
        }
        if is_encode_utf16_struct_ty(self.table, self.interns, root_ty)
            && !path.is_empty()
            && !is_safe_encode_utf16_borrow_path(self.table, self.interns, root_ty, path)
        {
            return self.fail("BorrowView into EncodeUtf16 internal field");
        }
        if is_direct_u16_vec_ty(self.table, root_ty) && !path.is_empty() {
            // Only `len` field projection on `Vec<u16>` is legal (never `.buf`).
            let only_len_field = matches!(
                path,
                [Proj::Field { field, .. }]
                    if crate::analysis::heap::is_vec_len_field(self.table, self.interns, root_ty, *field)
            );
            if !only_len_field {
                return self.fail("non-len BorrowView into Vec<u16>");
            }
        }
        if self.resolve_into_iter_proj(root_ty, path, None) == IntoIterProjResult::CapField {
            if mutable {
                return self.fail("mutable BorrowView of IntoIter<u16> capacity");
            }
            if !result.is_none_or(|res| self.is_dead_or_dealloc_only_u16_cap_ref(res)) {
                return self.fail("observed IntoIter<u16> capacity");
            }
        }
        // Also reject if any deeper projection step projects a non-len field of `Vec<u16>`
        // (e.g. `&(*vec_ref).buf`).
        let mut cur_ty = root_ty;
        for step in path {
            match step {
                Proj::Deref => {
                    if let Some(p) = self.table.pointee(cur_ty) {
                        cur_ty = p;
                    } else {
                        break;
                    }
                }
                Proj::Field { field, ty } => {
                    if is_encode_utf16_struct_ty(self.table, self.interns, cur_ty)
                        && classify_encode_utf16_wrapper_field(
                            self.table,
                            self.interns,
                            cur_ty,
                            None,
                            *field,
                        )
                        .is_none()
                    {
                        return self.fail("nested BorrowView into EncodeUtf16 internal field");
                    }
                    if is_direct_u16_vec_ty(self.table, cur_ty)
                        && !crate::analysis::heap::is_vec_len_field(
                            self.table,
                            self.interns,
                            cur_ty,
                            *field,
                        )
                    {
                        return self.fail("non-len nested BorrowView into Vec<u16>");
                    }
                    if vec_u16_into_iter_fields(self.table, self.interns, cur_ty, None)
                        .is_some_and(|info| *field == info.cap_idx)
                    {
                        if mutable {
                            return self.fail("mutable BorrowView of IntoIter<u16> capacity");
                        }
                        if !result.is_none_or(|res| self.is_dead_or_dealloc_only_u16_cap_ref(res)) {
                            return self.fail("observed IntoIter<u16> capacity");
                        }
                    }
                    cur_ty = *ty;
                }
                Proj::Index(_) | Proj::ConstantIndex { .. } => {
                    if let Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) =
                        self.table.get(self.table.peeled(cur_ty)).map(|d| &d.kind)
                    {
                        cur_ty = *e;
                    } else {
                        break;
                    }
                }
                Proj::Subslice { .. } | Proj::Downcast { .. } => {}
            }
        }
        true
    }

    fn audit_raw_view(
        &mut self,
        root: Root,
        path: &[Proj],
        mutable: bool,
        result: Option<ValueId>,
    ) -> bool {
        let root_ty = match root {
            Root::Value(v) => self.func.values[v].ty,
            Root::Cell(c) => self.func.cells[c].ty,
        };
        if is_encode_utf16_or_ptr_ty(self.table, self.interns, root_ty) {
            return self.fail("RawView of EncodeUtf16");
        }
        if is_u16_mut_slice_ref(self.table, root_ty) {
            return self.fail("unskipped RawView of mut/[u16] vec");
        }
        if is_direct_u16_vec_ty(self.table, root_ty) || is_u16_vec_ref_ty(self.table, root_ty) {
            let immut_len_only = !mutable
                && match path {
                    [Proj::Field { field, .. }] => {
                        is_direct_u16_vec_ty(self.table, root_ty)
                            && crate::analysis::heap::is_vec_len_field(
                                self.table,
                                self.interns,
                                root_ty,
                                *field,
                            )
                    }
                    [Proj::Deref, Proj::Field { field, .. }] => {
                        self.table.pointee(root_ty).is_some_and(|p| {
                            is_direct_u16_vec_ty(self.table, p)
                                && crate::analysis::heap::is_vec_len_field(
                                    self.table,
                                    self.interns,
                                    p,
                                    *field,
                                )
                        })
                    }
                    _ => false,
                };
            if !immut_len_only {
                return self.fail("unskipped RawView of mut/[u16] vec");
            }
        }
        if self.resolve_into_iter_proj(root_ty, path, None) == IntoIterProjResult::CapField {
            if mutable {
                return self.fail("mutable RawView of IntoIter<u16> capacity");
            }
            if !result.is_none_or(|res| self.is_dead_or_dealloc_only_u16_cap_ref(res)) {
                return self.fail("observed IntoIter<u16> capacity");
            }
        }
        let mut cur_ty = root_ty;
        for step in path {
            match step {
                Proj::Deref => {
                    if let Some(p) = self.table.pointee(cur_ty) {
                        cur_ty = p;
                    } else {
                        break;
                    }
                }
                Proj::Field { field, ty } => {
                    if vec_u16_into_iter_fields(self.table, self.interns, cur_ty, None)
                        .is_some_and(|info| *field == info.cap_idx)
                    {
                        if mutable {
                            return self.fail("mutable RawView of IntoIter<u16> capacity");
                        }
                        if !result.is_none_or(|res| self.is_dead_or_dealloc_only_u16_cap_ref(res)) {
                            return self.fail("observed IntoIter<u16> capacity");
                        }
                    }
                    cur_ty = *ty;
                }
                Proj::Index(_) | Proj::ConstantIndex { .. } => {
                    if let Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) =
                        self.table.get(self.table.peeled(cur_ty)).map(|d| &d.kind)
                    {
                        cur_ty = *e;
                    } else {
                        break;
                    }
                }
                Proj::Subslice { .. } | Proj::Downcast { .. } => {}
            }
        }
        if is_utf16_str_slice_carrier(self.table, root_ty) {
            let allowed_immut = !mutable && (path.is_empty() || matches!(path, [Proj::Deref]));
            if !allowed_immut {
                return self.fail("unsupported RawView of [u16] carrier");
            }
        }
        true
    }

    fn audit_cast(
        &mut self,
        kind: CastKind,
        from: TypeId,
        to: TypeId,
        result: Option<ValueId>,
    ) -> bool {
        let table = self.table;
        if is_encode_utf16_or_ptr_ty(table, self.interns, from)
            || is_encode_utf16_or_ptr_ty(table, self.interns, to)
        {
            let allowed_enc = matches!(kind, CastKind::Subtype)
                && is_encode_utf16_val_or_ref(table, self.interns, from)
                && is_encode_utf16_val_or_ref(table, self.interns, to);
            if !allowed_enc {
                return self.fail("unsupported Cast on EncodeUtf16");
            }
        }
        let is_ro_u16_ptr = |ty: TypeId| {
            is_utf16_str_slice_carrier(table, ty)
                || is_u16_raw_elem_ptr_ty(table, ty)
                || matches!(
                    table.get(table.peeled(ty)).map(|d| &d.kind),
                    Some(TypeKind::Reference {
                        mutable: false,
                        pointee,
                    }) if is_u16_ty(table, *pointee)
                )
        };
        let touches = is_utf16_str_slice_carrier(table, from)
            || is_utf16_str_slice_carrier(table, to)
            || is_direct_u16_vec_ty(table, from)
            || is_direct_u16_vec_ty(table, to)
            || is_u16_raw_ptr_ty(table, from)
            || is_u16_raw_ptr_ty(table, to)
            || is_u16_mut_slice_ref(table, from)
            || is_u16_mut_slice_ref(table, to)
            || is_u16_mut_elem_ref(table, from)
            || is_u16_mut_elem_ref(table, to);
        if !touches {
            return true;
        }
        let allowed = match kind {
            CastKind::Subtype => is_ro_u16_ptr(from) && is_ro_u16_ptr(to),
            CastKind::PtrToPtr => {
                (is_ro_u16_ptr(from) && is_ro_u16_ptr(to))
                    || (is_immut_u16_slice_or_elem_ptr(table, from)
                        && is_u16_ro_raw_array_ptr(table, to))
                    || (is_u16_raw_elem_ptr_ty(table, from)
                        && is_raw_unit_ptr_ty(table, to)
                        && result.is_none_or(|r| self.is_null_check_or_dealloc_only_unit_ptr(r)))
                    || (is_u16_raw_elem_ptr_ty(table, from)
                        && is_raw_u8_ptr_ty(table, to)
                        && result.is_none_or(|r| self.is_dealloc_only_u8_ptr(r)))
            }
            CastKind::PointerCoercion => {
                is_u16_shared_array_ref(table, from) && is_u16_shared_slice_ref(table, to)
            }
            CastKind::Transmute => {
                is_ro_u16_ptr(to) && (is_ro_u16_ptr(from) || is_usize_or_u32_ty(table, from))
            }
            CastKind::PointerWithExposedProvenance => {
                is_u16_raw_elem_ptr_ty(table, to) && is_usize_or_u32_ty(table, from)
            }
            // Fail closed on provenance exposure, numeric/fn-ptr casts, and trait-object upcasts
            // touching `[u16]`.
            CastKind::PointerExposeProvenance
            | CastKind::IntToInt
            | CastKind::FloatToInt
            | CastKind::FloatToFloat
            | CastKind::IntToFloat
            | CastKind::FnPtrToPtr
            | CastKind::DynUpcast { .. } => false,
        };
        if !allowed {
            self.out.illegal_reason = Some("unsupported Cast on u16 container");
            if self.debug {
                self.out.illegal_detail = Some(format!(
                    "Cast({kind:?}, from={:?}, to={:?})",
                    table.get(table.peeled(from)).map(|d| &d.kind),
                    table.get(table.peeled(to)).map(|d| &d.kind),
                ));
            }
            return false;
        }
        true
    }

    fn audit_binary(&mut self, bin_op: BinaryOp, l: ValueId, r: ValueId, ty: TypeId) -> bool {
        if !matches!(
            bin_op,
            BinaryOp::Offset
                | BinaryOp::Eq
                | BinaryOp::Ne
                | BinaryOp::Lt
                | BinaryOp::Le
                | BinaryOp::Gt
                | BinaryOp::Ge
        ) {
            return true;
        }
        let table = self.table;
        let touches_slice = is_utf16_str_slice_carrier(table, ty)
            || is_utf16_str_slice_carrier(table, self.func.values[l].ty)
            || is_utf16_str_slice_carrier(table, self.func.values[r].ty)
            || is_u16_mut_slice_ref(table, ty)
            || is_u16_mut_slice_ref(table, self.func.values[l].ty)
            || is_u16_mut_slice_ref(table, self.func.values[r].ty);
        let touches_elem_ref = matches!(
            table.get(table.peeled(ty)).map(|d| &d.kind),
            Some(TypeKind::Reference { pointee, .. }) if is_u16_ty(table, *pointee)
        );
        if touches_slice || touches_elem_ref {
            return self.fail("pointer arithmetic/comparison on u16 slice/ref");
        }
        let touches_raw_elem = is_u16_raw_elem_ptr_ty(table, ty)
            || is_u16_raw_elem_ptr_ty(table, self.func.values[l].ty)
            || is_u16_raw_elem_ptr_ty(table, self.func.values[r].ty);
        if touches_raw_elem {
            if bin_op == BinaryOp::Offset {
                // Allowed: pointer arithmetic within a string-backed slice.
            } else if matches!(bin_op, BinaryOp::Eq | BinaryOp::Ne) {
                if !is_proven_same_slice_u16_ptr_cmp(
                    self.func,
                    table,
                    self.interns,
                    &self.def_site,
                    l,
                    r,
                ) {
                    return self.fail("cross-slice u16 pointer equality");
                }
            } else {
                return self.fail("ordered comparison on u16 raw pointer");
            }
        }
        true
    }

    fn audit_intrinsic(
        &mut self,
        op: &mires_jir_ssa::repr::Op,
        name: mires_object::jir::interns::StrId,
        args: &[ValueId],
    ) -> bool {
        let iname = self.interns.str(name).unwrap_or("");
        let touches_enc = args
            .iter()
            .any(|&a| is_encode_utf16_or_ptr_ty(self.table, self.interns, self.func.values[a].ty))
            || op.result.is_some_and(|r| {
                is_encode_utf16_or_ptr_ty(self.table, self.interns, self.func.values[r].ty)
            });
        if touches_enc {
            return self.fail("intrinsic on EncodeUtf16");
        }
        let touches_ro = args.iter().any(|&a| {
            let aty = self.func.values[a].ty;
            is_utf16_str_slice_carrier(self.table, aty) || is_u16_raw_elem_ptr_ty(self.table, aty)
        }) || op.result.is_some_and(|r| {
            let rty = self.func.values[r].ty;
            is_utf16_str_slice_carrier(self.table, rty) || is_u16_raw_elem_ptr_ty(self.table, rty)
        });
        let touches_mut_or_vec = args.iter().any(|&a| {
            let aty = self.func.values[a].ty;
            is_u16_mut_slice_ref(self.table, aty)
                || is_u16_mut_elem_ref(self.table, aty)
                || is_u16_vec_ty(self.table, aty)
                || is_u16_vec_ref_ty(self.table, aty)
        }) || op.result.is_some_and(|r| {
            let rty = self.func.values[r].ty;
            is_u16_mut_slice_ref(self.table, rty)
                || is_u16_mut_elem_ref(self.table, rty)
                || is_u16_vec_ty(self.table, rty)
        });
        if touches_mut_or_vec {
            self.out.illegal_reason = Some("intrinsic on mut/vec u16 container");
            if self.debug {
                self.out.illegal_detail = Some(format!("intrinsic {iname}"));
            }
            return false;
        }
        if touches_ro
            && !matches!(
                iname,
                "ptr_metadata"
                    | "offset"
                    | "arith_offset"
                    | "ptr_offset_from"
                    | "ptr_offset_from_unsigned"
                    | "read_via_copy"
            )
        {
            self.out.illegal_reason = Some("unsupported intrinsic on u16 ptr/slice");
            if self.debug {
                self.out.illegal_detail = Some(format!("intrinsic {iname}"));
            }
            return false;
        }
        true
    }

    fn is_zero_int_const(&self, v: ValueId) -> bool {
        matches!(
            self.def_of(v).map(|o| &o.kind),
            Some(OpKind::Const(ConstTree::Scalar { bits: 0, .. }))
        )
    }

    /// Whether `v` is a constant null pointer (`0` scalar, `Address(0)`, or cast thereof).
    fn is_null_ptr_const(&self, mut v: ValueId) -> bool {
        for _ in 0..6 {
            let Some(op) = self.def_of(v) else {
                return false;
            };
            match &op.kind {
                OpKind::Const(ConstTree::Scalar { bits: 0, .. } | ConstTree::Address(0)) => {
                    return true;
                }
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind:
                        CastKind::PtrToPtr
                        | CastKind::Subtype
                        | CastKind::Transmute
                        | CastKind::PointerWithExposedProvenance,
                    v: src,
                    ..
                } => v = *src,
                OpKind::Const(_)
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
                | OpKind::SetField { .. }
                | OpKind::Discriminant(_)
                | OpKind::SetDiscriminant { .. }
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. }
                | OpKind::SliceView { .. }
                | OpKind::Deref(_)
                | OpKind::StoreThrough { .. }
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Cast { .. }
                | OpKind::Call { .. }
                | OpKind::Intrinsic { .. }
                | OpKind::Host { .. }
                | OpKind::Drop { .. }
                | OpKind::Assert { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. }
                | OpKind::NativeMap(_)
                | OpKind::NativeRc(_)
                | OpKind::NativeVec(_)
                | OpKind::SoaVec(_)
                | OpKind::VtableEq { .. } => return false,
            }
        }
        false
    }

    /// Classifies a place projection `path` rooted at `start_ty` when `start_ty` is (or points to
    /// / transparently wraps) `alloc::vec::into_iter::IntoIter<u16, Global>`.
    fn resolve_into_iter_proj(
        &self,
        start_ty: TypeId,
        path: &[Proj],
        alloc_crate_id: Option<u64>,
    ) -> IntoIterProjResult {
        let mut cur_ty = start_ty;
        for (idx, step) in path.iter().enumerate() {
            match step {
                Proj::Deref => {
                    let Some(p) = self.table.pointee(cur_ty) else {
                        return IntoIterProjResult::Unsupported;
                    };
                    cur_ty = p;
                }
                Proj::Field { field, ty } => {
                    let is_transparent = self
                        .table
                        .field(cur_ty, None, FieldIdx(*field))
                        .is_some_and(|f| matches!(f.key, FieldKey::Transparent));
                    if is_transparent {
                        cur_ty = *ty;
                        continue;
                    }
                    let Some(info) =
                        vec_u16_into_iter_fields(self.table, self.interns, cur_ty, alloc_crate_id)
                    else {
                        return IntoIterProjResult::Unsupported;
                    };
                    let mut tail_ty = *ty;
                    let tail_transparent_only = path[idx + 1..].iter().all(|rest| match rest {
                        Proj::Field { field: rf, ty: rty } => {
                            let ok = self
                                .table
                                .field(tail_ty, None, FieldIdx(*rf))
                                .is_some_and(|f| matches!(f.key, FieldKey::Transparent));
                            tail_ty = *rty;
                            ok
                        }
                        Proj::Deref
                        | Proj::Index(_)
                        | Proj::ConstantIndex { .. }
                        | Proj::Subslice { .. }
                        | Proj::Downcast { .. } => false,
                    });
                    if *field == info.buf_idx {
                        return if tail_transparent_only {
                            IntoIterProjResult::BufField
                        } else {
                            IntoIterProjResult::Unsupported
                        };
                    }
                    if *field == info.cap_idx {
                        return if tail_transparent_only {
                            IntoIterProjResult::CapField
                        } else {
                            IntoIterProjResult::Unsupported
                        };
                    }
                    return IntoIterProjResult::OtherField;
                }
                Proj::Index(_)
                | Proj::ConstantIndex { .. }
                | Proj::Subslice { .. }
                | Proj::Downcast { .. } => return IntoIterProjResult::Unsupported,
            }
        }
        if vec_u16_into_iter_fields(self.table, self.interns, cur_ty, alloc_crate_id).is_some()
            || self.table.pointee(cur_ty).is_some_and(|p| {
                vec_u16_into_iter_fields(self.table, self.interns, p, alloc_crate_id).is_some()
            })
        {
            IntoIterProjResult::WholeIter
        } else {
            IntoIterProjResult::Unsupported
        }
    }

    /// Whether a `*const/*mut ()` produced by casting `*const/*mut u16` is used strictly for
    /// null-pointer precondition checks (`ptr == null` / `Assert`) or no-op deallocation, never
    /// cast back to another pointee type or escaped.
    fn is_null_check_or_dealloc_only_unit_ptr(&self, root: ValueId) -> bool {
        let mut visited = BTreeSet::new();
        let mut worklist = vec![root];
        while let Some(v) = worklist.pop() {
            if !visited.insert(v) {
                continue;
            }
            if !self.collect_term_param_flow(v, &mut worklist) {
                return false;
            }
            for &(blk, oi) in &self.uses[v.0 as usize] {
                let Some(op) = self.op_at(blk, oi) else {
                    return false;
                };
                match &op.kind {
                    OpKind::Copy(_) | OpKind::Move(_) => {
                        if let Some(res) = op.result {
                            worklist.push(res);
                        }
                    }
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::Transmute,
                        to,
                        ..
                    } if is_raw_unit_ptr_ty(self.table, *to) => {
                        if let Some(res) = op.result {
                            worklist.push(res);
                        }
                    }
                    OpKind::Binary {
                        op: BinaryOp::Eq | BinaryOp::Ne,
                        l,
                        r,
                        ..
                    } if (*l == v && self.is_null_ptr_const(*r))
                        || (*r == v && self.is_null_ptr_const(*l)) => {}
                    OpKind::Call {
                        semantic:
                            CallSemantic::Standard(
                                StandardOperation::TypedDealloc
                                | StandardOperation::TypedDeallocRaw
                                | StandardOperation::ManagedDealloc,
                            ),
                        ..
                    }
                    | OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
                    | OpKind::Assert { .. } => {}
                    OpKind::Const(_)
                    | OpKind::Aggregate { .. }
                    | OpKind::Repeat { .. }
                    | OpKind::Field { .. }
                    | OpKind::SetField { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::CellAlloc(_)
                    | OpKind::CellLoad(_)
                    | OpKind::CellStore { .. }
                    | OpKind::BorrowView { .. }
                    | OpKind::RawView { .. }
                    | OpKind::SliceView { .. }
                    | OpKind::Deref(_)
                    | OpKind::StoreThrough { .. }
                    | OpKind::Binary { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Cast { .. }
                    | OpKind::Call { .. }
                    | OpKind::Intrinsic { .. }
                    | OpKind::Host { .. }
                    | OpKind::Drop { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::NativeRc(_)
                    | OpKind::NativeVec(_)
                    | OpKind::SoaVec(_)
                    | OpKind::VtableEq { .. } => return false,
                }
            }
        }
        true
    }

    /// Whether a `*const/*mut u8` produced by casting `*const/*mut u16` is used strictly for
    /// deallocation (`TypedDealloc`/`TypedDeallocRaw`/`ManagedDealloc`), never dereferenced,
    /// offset, written, compared, or escaped.
    fn is_dealloc_only_u8_ptr(&self, root: ValueId) -> bool {
        let mut visited = BTreeSet::new();
        let mut worklist = vec![root];
        while let Some(v) = worklist.pop() {
            if !visited.insert(v) {
                continue;
            }
            if !self.collect_term_param_flow(v, &mut worklist) {
                return false;
            }
            for &(blk, oi) in &self.uses[v.0 as usize] {
                let Some(op) = self.op_at(blk, oi) else {
                    return false;
                };
                match &op.kind {
                    OpKind::Copy(_) | OpKind::Move(_) => {
                        if let Some(res) = op.result {
                            worklist.push(res);
                        }
                    }
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::Transmute,
                        to,
                        ..
                    } if is_raw_u8_ptr_ty(self.table, *to) => {
                        if let Some(res) = op.result {
                            worklist.push(res);
                        }
                    }
                    OpKind::Aggregate { ty, .. } if is_raw_u8_ptr_ty(self.table, *ty) => {
                        if let Some(res) = op.result {
                            worklist.push(res);
                        }
                    }
                    OpKind::Field {
                        base,
                        variant,
                        field,
                    } if self
                        .table
                        .field(
                            self.func.values[*base].ty,
                            variant.map(VariantIdx),
                            FieldIdx(*field),
                        )
                        .is_some_and(|f| matches!(f.key, FieldKey::Transparent)) =>
                    {
                        if let Some(res) = op.result {
                            if !is_raw_u8_ptr_ty(self.table, self.func.values[res].ty) {
                                return false;
                            }
                            worklist.push(res);
                        }
                    }
                    OpKind::Call {
                        semantic:
                            CallSemantic::Standard(
                                StandardOperation::TypedDealloc
                                | StandardOperation::TypedDeallocRaw
                                | StandardOperation::ManagedDealloc,
                            ),
                        ..
                    }
                    | OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    OpKind::Const(_)
                    | OpKind::Aggregate { .. }
                    | OpKind::Repeat { .. }
                    | OpKind::Field { .. }
                    | OpKind::SetField { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::CellAlloc(_)
                    | OpKind::CellLoad(_)
                    | OpKind::CellStore { .. }
                    | OpKind::BorrowView { .. }
                    | OpKind::RawView { .. }
                    | OpKind::SliceView { .. }
                    | OpKind::Deref(_)
                    | OpKind::StoreThrough { .. }
                    | OpKind::Binary { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Cast { .. }
                    | OpKind::Call { .. }
                    | OpKind::Intrinsic { .. }
                    | OpKind::Host { .. }
                    | OpKind::Drop { .. }
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::NativeRc(_)
                    | OpKind::NativeVec(_)
                    | OpKind::SoaVec(_)
                    | OpKind::VtableEq { .. } => return false,
                }
            }
        }
        true
    }

    fn is_dealloc_arm_op(&self, op: &mires_jir_ssa::repr::Op) -> bool {
        matches!(
            &op.kind,
            OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Const(_)
                | OpKind::Cast { .. }
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Field { .. }
                | OpKind::Discriminant(_)
                | OpKind::Aggregate { .. }
                | OpKind::CellLoad(_)
                | OpKind::BorrowView { mutable: false, .. }
                | OpKind::RawView { mutable: false, .. }
                | OpKind::Deref(_)
                | OpKind::Drop { .. }
                | OpKind::Call {
                    semantic: CallSemantic::Standard(
                        StandardOperation::TypedDealloc
                            | StandardOperation::TypedDeallocRaw
                            | StandardOperation::ManagedDealloc,
                    ),
                    ..
                }
        ) || matches!(
            &op.kind,
            OpKind::Intrinsic { name, .. }
                if matches!(
                    self.interns.str(*name),
                    Some("unchecked_mul" | "read_via_copy")
                )
        )
    }

    fn arm_is_dealloc_only_to(&self, start_bb: RBlockId, join_bb: RBlockId) -> bool {
        let mut cur = start_bb;
        for _ in 0..4 {
            if cur == join_bb {
                return true;
            }
            let arm = &self.func.blocks[cur];
            if !arm.params.is_empty() || !arm.plain_ops.iter().all(|op| self.is_dealloc_arm_op(op))
            {
                return false;
            }
            match &arm.term {
                RTerm::Goto(t) if t.args.is_empty() => cur = t.block,
                RTerm::Goto(_)
                | RTerm::Switch { .. }
                | RTerm::Return(_)
                | RTerm::Unreachable
                | RTerm::Throw(_)
                | RTerm::Invoke { .. } => return false,
            }
        }
        cur == join_bb
    }

    /// Recognizes a two-arm `RawVecInner::current_memory` diamond where both arms are pure/dealloc
    /// blocks converging on `join_bb(opt)` (`Option<(NonNull<u16>, Layout)>`) whose sole switch is
    /// itself a direct dealloc-only diamond.
    fn is_dealloc_option_convergence(&self, t0: RBlockId, t1: RBlockId) -> bool {
        let (b0, b1) = (&self.func.blocks[t0], &self.func.blocks[t1]);
        if !b0.params.is_empty()
            || !b1.params.is_empty()
            || !b0.plain_ops.iter().all(|op| self.is_dealloc_arm_op(op))
            || !b1.plain_ops.iter().all(|op| self.is_dealloc_arm_op(op))
        {
            return false;
        }
        let (RTerm::Goto(g0), RTerm::Goto(g1)) = (&b0.term, &b1.term) else {
            return false;
        };
        if g0.block != g1.block || g0.args.len() != 1 || g1.args.len() != 1 {
            return false;
        }
        let join = &self.func.blocks[g0.block];
        let [opt_param] = join.params.as_slice() else {
            return false;
        };
        if !is_dealloc_carrier_ty(self.table, self.interns, self.func.values[*opt_param].ty) {
            return false;
        }
        let RTerm::Switch {
            scrut,
            cases,
            default,
            ..
        } = &join.term
        else {
            return false;
        };
        if cases.len() != 1 || !cases[0].target.args.is_empty() || !default.args.is_empty() {
            return false;
        }
        let scrut_is_discr = self
            .def_of(*scrut)
            .is_some_and(|op| matches!(op.kind, OpKind::Discriminant(base) if base == *opt_param));
        if !scrut_is_discr {
            return false;
        }
        let (dt0, dt1) = (cases[0].target.block, default.block);
        self.arm_is_dealloc_only_to(dt0, dt1) || self.arm_is_dealloc_only_to(dt1, dt0)
    }

    /// Whether `v` (a boolean or integer flag) is only used as the condition of a `Switch`
    /// forming a pure deallocation-only diamond (`if cap != 0 { dealloc(...); }`) whose cleanup
    /// arm performs no observable side effects and jumps to the other branch target.
    fn is_dealloc_only_diamond(&self, flag: ValueId) -> bool {
        if !self.uses[flag.0 as usize].is_empty() {
            return false;
        }
        let mut saw_switch = false;
        for block in &self.func.blocks {
            let mut other_use = false;
            match &block.term {
                RTerm::Switch {
                    scrut,
                    cases,
                    default,
                    ..
                } if *scrut == flag => {
                    if cases.len() != 1
                        || !cases[0].target.args.is_empty()
                        || !default.args.is_empty()
                    {
                        return false;
                    }
                    let t0 = cases[0].target.block;
                    let t1 = default.block;
                    if !(self.arm_is_dealloc_only_to(t0, t1)
                        || self.arm_is_dealloc_only_to(t1, t0)
                        || self.is_dealloc_option_convergence(t0, t1))
                    {
                        return false;
                    }
                    saw_switch = true;
                }
                RTerm::Goto(_)
                | RTerm::Switch { .. }
                | RTerm::Return(_)
                | RTerm::Unreachable
                | RTerm::Throw(_)
                | RTerm::Invoke { .. } => {
                    block.term.for_each_use(|u| {
                        if u == flag {
                            other_use = true;
                        }
                    });
                }
            }
            if other_use {
                return false;
            }
        }
        saw_switch
    }

    /// Collects destination block parameters reached by `v` in CFG jump arguments, mapping each
    /// parameter through `map_param`. Returns `false` if `v` escapes through `Return` (unless
    /// `allow_return` is true), `Throw`, or `Switch` scrutinee.
    fn collect_term_param_flow_mapped<T>(
        &self,
        v: ValueId,
        allow_return: bool,
        worklist: &mut Vec<T>,
        mut map_param: impl FnMut(ValueId) -> T,
    ) -> bool {
        if !self.term_used.contains(&v) {
            return true;
        }
        for block in &self.func.blocks {
            match &block.term {
                RTerm::Return(Some(r)) if *r == v => {
                    if !allow_return {
                        return false;
                    }
                }
                RTerm::Throw(Some(t)) if *t == v => return false,
                RTerm::Switch { scrut, .. } if *scrut == v => return false,
                RTerm::Goto(_)
                | RTerm::Switch { .. }
                | RTerm::Return(_)
                | RTerm::Unreachable
                | RTerm::Throw(_)
                | RTerm::Invoke { .. } => {}
            }
            let mut ok = true;
            block.term.for_each_target(|t| {
                if !ok {
                    return;
                }
                for (idx, &arg) in t.args.iter().enumerate() {
                    if arg == v {
                        if let Some(&param) = self.func.blocks[t.block].params.get(idx) {
                            worklist.push(map_param(param));
                        } else {
                            ok = false;
                        }
                    }
                }
            });
            if !ok {
                return false;
            }
        }
        true
    }

    /// Collects destination block parameters reached by `v` in CFG jump arguments, returning
    /// `false` if `v` escapes through `Return`, `Throw`, or `Switch` scrutinee.
    fn collect_term_param_flow(&self, v: ValueId, worklist: &mut Vec<ValueId>) -> bool {
        self.collect_term_param_flow_mapped(v, false, worklist, |p| p)
    }

    fn check_raw_elem_ptr_cast(
        &self,
        kind: CastKind,
        to: TypeId,
        result: Option<ValueId>,
        worklist: &mut Vec<U16RawPtrItem>,
    ) -> bool {
        if !matches!(
            kind,
            CastKind::PtrToPtr | CastKind::Subtype | CastKind::Transmute
        ) {
            return false;
        }
        if is_u16_raw_elem_ptr_ty(self.table, to) {
            if let Some(res) = result {
                worklist.push(U16RawPtrItem::ElemPtr(res));
            }
            return true;
        }
        if kind == CastKind::PtrToPtr && is_raw_unit_ptr_ty(self.table, to) {
            return result.is_none_or(|r| self.is_null_check_or_dealloc_only_unit_ptr(r));
        }
        if kind == CastKind::PtrToPtr && is_raw_u8_ptr_ty(self.table, to) {
            return result.is_none_or(|r| self.is_dealloc_only_u8_ptr(r));
        }
        matches!(
            self.table.get(self.table.peeled(to)).map(|d| &d.kind),
            Some(TypeKind::Reference {
                mutable: false,
                pointee,
            }) if is_u16_ty(self.table, *pointee)
        )
    }

    fn check_raw_elem_ptr_aggregate(
        &self,
        ty: TypeId,
        fields: &[ValueId],
        v: ValueId,
        result: Option<ValueId>,
        alloc_crate_id: Option<u64>,
        worklist: &mut Vec<U16RawPtrItem>,
    ) -> bool {
        if is_u16_raw_elem_ptr_ty(self.table, ty) {
            if let Some(res) = result {
                worklist.push(U16RawPtrItem::ElemPtr(res));
            }
            return true;
        }
        if let Some(info) = vec_u16_into_iter_fields(self.table, self.interns, ty, alloc_crate_id) {
            let only_buf = fields
                .iter()
                .enumerate()
                .all(|(idx, &f)| f != v || idx == info.buf_idx as usize);
            if !only_buf {
                return false;
            }
            if let Some(res) = result {
                worklist.push(U16RawPtrItem::IntoIterVal(res));
            }
            return true;
        }
        if is_dealloc_carrier_ty(self.table, self.interns, ty) {
            if let Some(res) = result {
                worklist.push(U16RawPtrItem::DeallocOnly(res));
            }
            return true;
        }
        false
    }

    fn check_raw_elem_ptr_set_field(
        &self,
        base: ValueId,
        field: u32,
        result: Option<ValueId>,
        alloc_crate_id: Option<u64>,
        worklist: &mut Vec<U16RawPtrItem>,
    ) -> bool {
        let base_ty = self.func.values[base].ty;
        let target_ty = self.table.pointee(base_ty).unwrap_or(base_ty);
        if vec_u16_into_iter_fields(self.table, self.interns, target_ty, alloc_crate_id)
            .is_some_and(|info| field == info.buf_idx)
        {
            if self.table.pointee(base_ty).is_some() {
                worklist.push(U16RawPtrItem::IntoIterRef(base));
            } else {
                worklist.push(U16RawPtrItem::IntoIterVal(base));
            }
            if let Some(res) = result {
                worklist.push(U16RawPtrItem::IntoIterVal(res));
            }
            return true;
        }
        if is_alloc_raw_vec_ty(self.table, target_ty) {
            if self.table.pointee(base_ty).is_some() {
                worklist.push(U16RawPtrItem::DeallocSlotRef(base));
            } else {
                worklist.push(U16RawPtrItem::DeallocOnly(base));
            }
            if let Some(res) = result {
                worklist.push(U16RawPtrItem::DeallocOnly(res));
            }
            return true;
        }
        false
    }

    fn check_raw_elem_ptr_view(
        &self,
        is_raw: bool,
        path: &[Proj],
        result: Option<ValueId>,
        worklist: &mut Vec<U16RawPtrItem>,
    ) -> bool {
        let Some(res) = result else {
            return true;
        };
        let rty = self.func.values[res].ty;
        if is_raw {
            if is_u16_raw_elem_ptr_ty(self.table, rty)
                && (path.is_empty() || matches!(path, [Proj::Deref]))
            {
                worklist.push(U16RawPtrItem::ElemPtr(res));
                return true;
            }
            if path.is_empty()
                && self
                    .table
                    .pointee(rty)
                    .is_some_and(|p| is_u16_raw_elem_ptr_ty(self.table, p))
            {
                worklist.push(U16RawPtrItem::ElemPtrSlotRef(res));
                return true;
            }
            return false;
        }
        let shared_u16 = matches!(
            self.table.get(self.table.peeled(rty)).map(|d| &d.kind),
            Some(TypeKind::Reference {
                mutable: false,
                pointee,
            }) if is_u16_ty(self.table, *pointee)
        );
        if shared_u16 && matches!(path, [Proj::Deref]) {
            return true;
        }
        if path.is_empty()
            && self
                .table
                .pointee(rty)
                .is_some_and(|p| is_u16_raw_elem_ptr_ty(self.table, p))
        {
            worklist.push(U16RawPtrItem::ElemPtrSlotRef(res));
            return true;
        }
        false
    }

    fn check_raw_elem_ptr_use(
        &self,
        op: &mires_jir_ssa::repr::Op,
        v: ValueId,
        alloc_crate_id: Option<u64>,
        worklist: &mut Vec<U16RawPtrItem>,
    ) -> bool {
        match &op.kind {
            OpKind::Copy(_) | OpKind::Move(_) => {
                if let Some(res) = op.result {
                    worklist.push(U16RawPtrItem::ElemPtr(res));
                }
            }
            OpKind::Cast { kind, to, .. } => {
                return self.check_raw_elem_ptr_cast(*kind, *to, op.result, worklist);
            }
            OpKind::Aggregate { ty, fields, .. } => {
                return self.check_raw_elem_ptr_aggregate(
                    *ty,
                    fields,
                    v,
                    op.result,
                    alloc_crate_id,
                    worklist,
                );
            }
            OpKind::Field {
                base,
                variant,
                field,
            } => {
                let is_transparent = self
                    .table
                    .field(
                        self.func.values[*base].ty,
                        variant.map(VariantIdx),
                        FieldIdx(*field),
                    )
                    .is_some_and(|f| matches!(f.key, FieldKey::Transparent));
                if !is_transparent {
                    return false;
                }
                if let Some(res) = op.result {
                    if !is_u16_raw_elem_ptr_ty(self.table, self.func.values[res].ty) {
                        return false;
                    }
                    worklist.push(U16RawPtrItem::ElemPtr(res));
                }
            }
            OpKind::SetField {
                base,
                field,
                v: val,
                ..
            } if *val == v && *base != v => {
                return self.check_raw_elem_ptr_set_field(
                    *base,
                    *field,
                    op.result,
                    alloc_crate_id,
                    worklist,
                );
            }
            OpKind::CellStore { cell, v: val } if *val == v => {
                worklist.push(U16RawPtrItem::Cell(*cell, U16CellKind::ElemPtr));
            }
            OpKind::Binary { op: bop, l, r, .. } => match bop {
                BinaryOp::Offset if *l == v && *r != v => {
                    if let Some(res) = op.result {
                        worklist.push(U16RawPtrItem::ElemPtr(res));
                    }
                }
                BinaryOp::Eq | BinaryOp::Ne => {
                    // Same-slice / dangling equality is still verified by `audit_binary`.
                }
                BinaryOp::Add
                | BinaryOp::AddUnchecked
                | BinaryOp::AddWithOverflow
                | BinaryOp::Sub
                | BinaryOp::SubUnchecked
                | BinaryOp::SubWithOverflow
                | BinaryOp::Mul
                | BinaryOp::MulUnchecked
                | BinaryOp::MulWithOverflow
                | BinaryOp::Div
                | BinaryOp::Rem
                | BinaryOp::BitXor
                | BinaryOp::BitAnd
                | BinaryOp::BitOr
                | BinaryOp::Shl
                | BinaryOp::ShlUnchecked
                | BinaryOp::Shr
                | BinaryOp::ShrUnchecked
                | BinaryOp::Lt
                | BinaryOp::Le
                | BinaryOp::Ge
                | BinaryOp::Gt
                | BinaryOp::Cmp
                | BinaryOp::Offset => return false,
            },
            OpKind::Deref(_) => {}
            OpKind::BorrowView {
                root: Root::Value(r),
                path,
                mutable: false,
            } if *r == v => {
                return self.check_raw_elem_ptr_view(false, path, op.result, worklist);
            }
            OpKind::RawView {
                root: Root::Value(r),
                path,
                mutable: false,
            } if *r == v => {
                return self.check_raw_elem_ptr_view(true, path, op.result, worklist);
            }
            OpKind::SliceView { ptr, len } if *ptr == v && *len != v => {
                let Some(res) = op.result else {
                    return true;
                };
                let rty = self.func.values[res].ty;
                if is_u16_shared_slice_ref(self.table, rty) {
                    // Immutable `&[u16]` snapshot (`IntoIter::as_slice`).
                } else if is_u16_raw_slice_ptr_ty(self.table, rty) {
                    worklist.push(U16RawPtrItem::SlicePtr(res));
                } else {
                    return false;
                }
            }
            OpKind::Intrinsic { name, args, .. } => match self.interns.str(*name) {
                Some("offset" | "arith_offset") if args.first() == Some(&v) => {
                    if let Some(res) = op.result {
                        worklist.push(U16RawPtrItem::ElemPtr(res));
                    }
                }
                Some("read_via_copy" | "ptr_offset_from" | "ptr_offset_from_unsigned") => {}
                Some(_) | None => return false,
            },
            OpKind::Call {
                semantic:
                    CallSemantic::Standard(
                        StandardOperation::TypedDealloc
                        | StandardOperation::TypedDeallocRaw
                        | StandardOperation::ManagedDealloc,
                    ),
                ..
            }
            | OpKind::Drop {
                glue: DropGlue::None,
                ..
            }
            | OpKind::Assert { .. } => {}
            OpKind::Const(_)
            | OpKind::Repeat { .. }
            | OpKind::SetField { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellLoad(_)
            | OpKind::CellStore { .. }
            | OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
            | OpKind::StoreThrough { .. }
            | OpKind::Unary { .. }
            | OpKind::Call { .. }
            | OpKind::Host { .. }
            | OpKind::Drop { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_)
            | OpKind::VtableEq { .. } => return false,
        }
        true
    }

    fn check_raw_slice_ptr_use(
        &self,
        op: &mires_jir_ssa::repr::Op,
        v: ValueId,
        worklist: &mut Vec<U16RawPtrItem>,
    ) -> bool {
        match &op.kind {
            OpKind::Copy(_) | OpKind::Move(_) => {
                if let Some(res) = op.result {
                    worklist.push(U16RawPtrItem::SlicePtr(res));
                }
            }
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::Subtype,
                to,
                ..
            } => {
                if is_u16_raw_slice_ptr_ty(self.table, *to) {
                    if let Some(res) = op.result {
                        worklist.push(U16RawPtrItem::SlicePtr(res));
                    }
                } else if !is_u16_shared_slice_ref(self.table, *to) {
                    return false;
                }
            }
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                ..
            }
            | OpKind::Drop {
                glue: DropGlue::None,
                ..
            } => {}
            OpKind::Call {
                semantic: CallSemantic::Standard(StandardOperation::DropInPlace),
                args,
                ..
            } if args.as_slice() == [v] => {
                // `drop_in_place::<[u16]>` is a complete no-op (`u16: Copy`).
            }
            OpKind::BorrowView {
                root: Root::Value(r),
                path,
                mutable: false,
            } if *r == v
                && matches!(path.as_slice(), [Proj::Deref])
                && op.result.is_some_and(|res| {
                    is_u16_shared_slice_ref(self.table, self.func.values[res].ty)
                }) => {}
            OpKind::Const(_)
            | OpKind::Aggregate { .. }
            | OpKind::Repeat { .. }
            | OpKind::Field { .. }
            | OpKind::SetField { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellLoad(_)
            | OpKind::CellStore { .. }
            | OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
            | OpKind::Deref(_)
            | OpKind::StoreThrough { .. }
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Cast { .. }
            | OpKind::Call { .. }
            | OpKind::Intrinsic { .. }
            | OpKind::Host { .. }
            | OpKind::Drop { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_)
            | OpKind::VtableEq { .. } => return false,
        }
        true
    }

    fn check_into_iter_call_result(
        &self,
        op: &mires_jir_ssa::repr::Op,
        callee: &RCallee,
        args: &[ValueId],
        semantic: &CallSemantic,
        alloc_crate_id: Option<u64>,
        worklist: &mut Vec<U16RawPtrItem>,
    ) -> bool {
        if !matches!(callee, RCallee::Direct { .. } | RCallee::Nop) {
            return false;
        }
        match semantic {
            CallSemantic::Ordinary => {}
            CallSemantic::Standard(std_op) => {
                if is_forbidden_u16_std_op(*std_op, args, op.result, self.func, self.table) {
                    return false;
                }
            }
            CallSemantic::GlobalAllocator | CallSemantic::RawParts | CallSemantic::Host(_) => {
                return false;
            }
        }
        let Some(res) = op.result else {
            return true;
        };
        let rty = self.func.values[res].ty;
        if is_u16_mut_slice_ref(self.table, rty) || is_u16_mut_elem_ref(self.table, rty) {
            return false;
        }
        if is_u16_shared_slice_ref(self.table, rty) {
            return true;
        }
        if is_u16_raw_elem_ptr_ty(self.table, rty) {
            worklist.push(U16RawPtrItem::ElemPtr(res));
            return true;
        }
        if is_u16_raw_slice_ptr_ty(self.table, rty) {
            worklist.push(U16RawPtrItem::SlicePtr(res));
            return true;
        }
        if vec_u16_into_iter_fields(self.table, self.interns, rty, alloc_crate_id).is_some() {
            worklist.push(U16RawPtrItem::IntoIterVal(res));
            return true;
        }
        if self.table.pointee(rty).is_some_and(|p| {
            vec_u16_into_iter_fields(self.table, self.interns, p, alloc_crate_id).is_some()
        }) {
            worklist.push(U16RawPtrItem::IntoIterRef(res));
            return true;
        }
        if is_dealloc_carrier_ty(self.table, self.interns, rty) {
            worklist.push(U16RawPtrItem::DeallocOnly(res));
            return true;
        }
        !ty_contains_u16_container(self.table, rty)
    }

    fn check_into_iter_val_use(
        &self,
        op: &mires_jir_ssa::repr::Op,
        v: ValueId,
        alloc_crate_id: Option<u64>,
        worklist: &mut Vec<U16RawPtrItem>,
    ) -> bool {
        let v_ty = self.func.values[v].ty;
        let Some(info) = vec_u16_into_iter_fields(self.table, self.interns, v_ty, alloc_crate_id)
        else {
            return false;
        };
        match &op.kind {
            OpKind::Copy(_) | OpKind::Move(_) => {
                if let Some(res) = op.result {
                    worklist.push(U16RawPtrItem::IntoIterVal(res));
                }
            }
            OpKind::Cast {
                kind: CastKind::Subtype,
                to,
                ..
            } if vec_u16_into_iter_fields(self.table, self.interns, *to, alloc_crate_id)
                .is_some() =>
            {
                if let Some(res) = op.result {
                    worklist.push(U16RawPtrItem::IntoIterVal(res));
                }
            }
            OpKind::Aggregate { ty, fields, .. }
                if vec_u16_into_iter_fields(self.table, self.interns, *ty, alloc_crate_id)
                    .is_some()
                    && fields.iter().filter(|&&f| f == v).count() == 1 =>
            {
                if let Some(res) = op.result {
                    worklist.push(U16RawPtrItem::IntoIterVal(res));
                }
            }
            OpKind::Field {
                base,
                variant: None,
                field,
            } if *base == v => {
                let is_transparent = self
                    .table
                    .field(v_ty, None, FieldIdx(*field))
                    .is_some_and(|f| matches!(f.key, FieldKey::Transparent));
                if let Some(res) = op.result {
                    if is_transparent {
                        worklist.push(U16RawPtrItem::IntoIterVal(res));
                    } else if *field == info.buf_idx {
                        worklist.push(U16RawPtrItem::ElemPtr(res));
                    }
                    // Other fields (`pos`, `end`, `cap`, `alloc`, `phantom`) do not carry `buf`
                    // (and `cap` reads are audited separately by `audit_op`).
                }
            }
            OpKind::SetField { base, v: val, .. } if *base == v && *val != v => {
                if let Some(res) = op.result {
                    worklist.push(U16RawPtrItem::IntoIterVal(res));
                }
            }
            OpKind::CellStore { cell, v: val } if *val == v => {
                worklist.push(U16RawPtrItem::Cell(*cell, U16CellKind::IntoIter));
            }
            OpKind::BorrowView {
                root: Root::Value(r),
                path,
                mutable,
            }
            | OpKind::RawView {
                root: Root::Value(r),
                path,
                mutable,
            } if *r == v => match self.resolve_into_iter_proj(v_ty, path, alloc_crate_id) {
                IntoIterProjResult::WholeIter => {
                    if let Some(res) = op.result {
                        worklist.push(U16RawPtrItem::IntoIterRef(res));
                    }
                }
                IntoIterProjResult::BufField if !*mutable => {
                    if let Some(res) = op.result {
                        worklist.push(U16RawPtrItem::ElemPtrSlotRef(res));
                    }
                }
                IntoIterProjResult::CapField | IntoIterProjResult::OtherField => {}
                IntoIterProjResult::BufField | IntoIterProjResult::Unsupported => return false,
            },
            OpKind::Drop {
                root: Root::Value(r),
                path,
                glue,
            } if *r == v => match glue {
                DropGlue::None | DropGlue::Direct(_) if path.is_empty() => {}
                DropGlue::None | DropGlue::Direct(_) | DropGlue::Dynamic => return false,
            },
            OpKind::Call {
                callee,
                args,
                semantic,
                ..
            } => {
                return self.check_into_iter_call_result(
                    op,
                    callee,
                    args,
                    semantic,
                    alloc_crate_id,
                    worklist,
                );
            }
            OpKind::Const(_)
            | OpKind::Aggregate { .. }
            | OpKind::Repeat { .. }
            | OpKind::Field { .. }
            | OpKind::SetField { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellLoad(_)
            | OpKind::CellStore { .. }
            | OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
            | OpKind::Deref(_)
            | OpKind::StoreThrough { .. }
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Cast { .. }
            | OpKind::Intrinsic { .. }
            | OpKind::Host { .. }
            | OpKind::Drop { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_)
            | OpKind::VtableEq { .. } => return false,
        }
        true
    }

    fn check_into_iter_ref_use(
        &self,
        op: &mires_jir_ssa::repr::Op,
        v: ValueId,
        alloc_crate_id: Option<u64>,
        worklist: &mut Vec<U16RawPtrItem>,
    ) -> bool {
        let v_ty = self.func.values[v].ty;
        match &op.kind {
            OpKind::Copy(_) | OpKind::Move(_) => {
                if let Some(res) = op.result {
                    worklist.push(U16RawPtrItem::IntoIterRef(res));
                }
            }
            OpKind::Cast {
                kind: CastKind::Subtype | CastKind::PtrToPtr,
                to,
                ..
            } if self.table.pointee(*to).is_some_and(|p| {
                vec_u16_into_iter_fields(self.table, self.interns, p, alloc_crate_id).is_some()
                    || is_u16_into_iter_drop_guard_ty(self.table, self.interns, p, alloc_crate_id)
            }) =>
            {
                if let Some(res) = op.result {
                    worklist.push(U16RawPtrItem::IntoIterRef(res));
                }
            }
            OpKind::Aggregate { ty, fields, .. }
                if is_u16_into_iter_drop_guard_ty(
                    self.table,
                    self.interns,
                    *ty,
                    alloc_crate_id,
                ) && fields.iter().filter(|&&f| f == v).count() == 1 =>
            {
                if let Some(res) = op.result {
                    worklist.push(U16RawPtrItem::IntoIterRef(res));
                }
            }
            OpKind::Field {
                base,
                variant: None,
                field,
            } if *base == v
                && self
                    .table
                    .field(v_ty, None, FieldIdx(*field))
                    .is_some_and(|f| matches!(f.key, FieldKey::Transparent)) =>
            {
                if let Some(res) = op.result {
                    worklist.push(U16RawPtrItem::IntoIterRef(res));
                }
            }
            OpKind::CellStore { cell, v: val } if *val == v => {
                worklist.push(U16RawPtrItem::Cell(*cell, U16CellKind::IntoIterRef));
            }
            OpKind::Deref(ptr) if *ptr == v => {
                if let Some(res) = op.result {
                    let rty = self.func.values[res].ty;
                    if vec_u16_into_iter_fields(self.table, self.interns, rty, alloc_crate_id)
                        .is_some()
                    {
                        worklist.push(U16RawPtrItem::IntoIterVal(res));
                    } else if self.table.pointee(rty).is_some_and(|p| {
                        vec_u16_into_iter_fields(self.table, self.interns, p, alloc_crate_id)
                            .is_some()
                    }) {
                        worklist.push(U16RawPtrItem::IntoIterRef(res));
                    } else {
                        return false;
                    }
                }
            }
            OpKind::BorrowView {
                root: Root::Value(r),
                path,
                mutable,
            }
            | OpKind::RawView {
                root: Root::Value(r),
                path,
                mutable,
            } if *r == v => match self.resolve_into_iter_proj(v_ty, path, alloc_crate_id) {
                IntoIterProjResult::WholeIter => {
                    if let Some(res) = op.result {
                        worklist.push(U16RawPtrItem::IntoIterRef(res));
                    }
                }
                IntoIterProjResult::BufField if !*mutable => {
                    if let Some(res) = op.result {
                        worklist.push(U16RawPtrItem::ElemPtrSlotRef(res));
                    }
                }
                IntoIterProjResult::CapField | IntoIterProjResult::OtherField => {}
                IntoIterProjResult::BufField | IntoIterProjResult::Unsupported => return false,
            },
            OpKind::Drop {
                root: Root::Value(r),
                path,
                glue,
            } if *r == v && path.is_empty() => match glue {
                DropGlue::None => {}
                DropGlue::Direct(_)
                    if is_u16_into_iter_drop_guard_ty(
                        self.table,
                        self.interns,
                        v_ty,
                        alloc_crate_id,
                    ) => {}
                DropGlue::Direct(_) | DropGlue::Dynamic => return false,
            },
            OpKind::Call {
                callee,
                args,
                semantic,
                ..
            } => {
                return self.check_into_iter_call_result(
                    op,
                    callee,
                    args,
                    semantic,
                    alloc_crate_id,
                    worklist,
                );
            }
            OpKind::Const(_)
            | OpKind::Aggregate { .. }
            | OpKind::Repeat { .. }
            | OpKind::Field { .. }
            | OpKind::SetField { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellLoad(_)
            | OpKind::CellStore { .. }
            | OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
            | OpKind::Deref(_)
            | OpKind::StoreThrough { .. }
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Cast { .. }
            | OpKind::Intrinsic { .. }
            | OpKind::Host { .. }
            | OpKind::Drop { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_)
            | OpKind::VtableEq { .. } => return false,
        }
        true
    }

    fn check_elem_ptr_slot_ref_use(
        &self,
        op: &mires_jir_ssa::repr::Op,
        v: ValueId,
        worklist: &mut Vec<U16RawPtrItem>,
    ) -> bool {
        match &op.kind {
            OpKind::Copy(_) | OpKind::Move(_) => {
                if let Some(res) = op.result {
                    worklist.push(U16RawPtrItem::ElemPtrSlotRef(res));
                }
            }
            OpKind::Cast {
                kind: CastKind::Subtype | CastKind::PtrToPtr,
                to,
                ..
            } if self
                .table
                .pointee(*to)
                .is_some_and(|p| is_u16_raw_elem_ptr_ty(self.table, p)) =>
            {
                if let Some(res) = op.result {
                    worklist.push(U16RawPtrItem::ElemPtrSlotRef(res));
                }
            }
            OpKind::Deref(ptr) if *ptr == v => {
                if let Some(res) = op.result {
                    if !is_u16_raw_elem_ptr_ty(self.table, self.func.values[res].ty) {
                        return false;
                    }
                    worklist.push(U16RawPtrItem::ElemPtr(res));
                }
            }
            OpKind::Intrinsic { name, args, .. }
                if self.interns.str(*name) == Some("read_via_copy") && args.as_slice() == [v] =>
            {
                if let Some(res) = op.result {
                    if !is_u16_raw_elem_ptr_ty(self.table, self.func.values[res].ty) {
                        return false;
                    }
                    worklist.push(U16RawPtrItem::ElemPtr(res));
                }
            }
            OpKind::BorrowView {
                root: Root::Value(r),
                path,
                mutable: false,
            }
            | OpKind::RawView {
                root: Root::Value(r),
                path,
                mutable: false,
            } if *r == v && (path.is_empty() || matches!(path.as_slice(), [Proj::Deref])) => {
                if let Some(res) = op.result {
                    if !self
                        .table
                        .pointee(self.func.values[res].ty)
                        .is_some_and(|p| is_u16_raw_elem_ptr_ty(self.table, p))
                    {
                        return false;
                    }
                    worklist.push(U16RawPtrItem::ElemPtrSlotRef(res));
                }
            }
            OpKind::Drop {
                glue: DropGlue::None,
                ..
            } => {}
            OpKind::Const(_)
            | OpKind::Aggregate { .. }
            | OpKind::Repeat { .. }
            | OpKind::Field { .. }
            | OpKind::SetField { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellLoad(_)
            | OpKind::CellStore { .. }
            | OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
            | OpKind::Deref(_)
            | OpKind::StoreThrough { .. }
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Cast { .. }
            | OpKind::Call { .. }
            | OpKind::Intrinsic { .. }
            | OpKind::Host { .. }
            | OpKind::Drop { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_)
            | OpKind::VtableEq { .. } => return false,
        }
        true
    }

    fn check_dealloc_only_use(
        &self,
        op: &mires_jir_ssa::repr::Op,
        v: ValueId,
        worklist: &mut Vec<U16RawPtrItem>,
    ) -> bool {
        let carries_ptr = |ty: TypeId| {
            ty_contains_u16_container(self.table, ty)
                || is_raw_u8_ptr_ty(self.table, ty)
                || is_raw_unit_ptr_ty(self.table, ty)
        };
        match &op.kind {
            OpKind::Copy(_) | OpKind::Move(_) => {
                if let Some(res) = op.result {
                    worklist.push(U16RawPtrItem::DeallocOnly(res));
                }
            }
            OpKind::Cast {
                kind: CastKind::Subtype | CastKind::PtrToPtr | CastKind::Transmute,
                ..
            } => {
                if let Some(res) = op.result {
                    worklist.push(U16RawPtrItem::DeallocOnly(res));
                }
            }
            OpKind::Aggregate { ty, .. }
                if is_dealloc_carrier_ty(self.table, self.interns, *ty)
                    || is_u16_raw_elem_ptr_ty(self.table, *ty)
                    || is_raw_u8_ptr_ty(self.table, *ty) =>
            {
                if let Some(res) = op.result {
                    worklist.push(U16RawPtrItem::DeallocOnly(res));
                }
            }
            OpKind::Field { base, .. } if *base == v => {
                if let Some(res) = op.result {
                    if carries_ptr(self.func.values[res].ty) {
                        worklist.push(U16RawPtrItem::DeallocOnly(res));
                    }
                }
            }
            OpKind::Discriminant(_) => {}
            OpKind::CellStore { cell, v: val } if *val == v => {
                worklist.push(U16RawPtrItem::Cell(*cell, U16CellKind::DeallocOnly));
            }
            OpKind::BorrowView {
                root: Root::Value(r),
                ..
            }
            | OpKind::RawView {
                root: Root::Value(r),
                ..
            } if *r == v => {
                if let Some(res) = op.result {
                    if self
                        .table
                        .pointee(self.func.values[res].ty)
                        .is_some_and(carries_ptr)
                    {
                        worklist.push(U16RawPtrItem::DeallocSlotRef(res));
                    }
                }
            }
            OpKind::Drop {
                root: Root::Value(r),
                glue,
                ..
            } if *r == v => match glue {
                DropGlue::None => {}
                DropGlue::Direct(_) if is_alloc_raw_vec_ty(self.table, self.func.values[v].ty) => {}
                DropGlue::Direct(_) | DropGlue::Dynamic => return false,
            },
            OpKind::Call {
                semantic:
                    CallSemantic::Standard(
                        StandardOperation::TypedDealloc
                        | StandardOperation::TypedDeallocRaw
                        | StandardOperation::ManagedDealloc,
                    ),
                ..
            } => {}
            OpKind::Call {
                semantic: CallSemantic::Standard(StandardOperation::DropInPlace),
                args,
                ..
            } if args.as_slice() == [v]
                && is_alloc_raw_vec_ty(self.table, self.func.values[v].ty) => {}
            OpKind::Intrinsic { name, args, .. }
                if self.interns.str(*name) == Some("const_eval_select")
                    && args.first() == Some(&v)
                    && args.len() == 3
                    && op
                        .result
                        .is_none_or(|r| self.table.is_zst(self.func.values[r].ty))
                    && matches!(
                        self.table
                            .get(self.table.peeled(self.func.values[args[2]].ty))
                            .map(|d| &d.kind),
                        Some(TypeKind::FnDef {
                            instance: Some(_),
                            ..
                        })
                    ) => {}
            OpKind::Const(_)
            | OpKind::Aggregate { .. }
            | OpKind::Repeat { .. }
            | OpKind::Field { .. }
            | OpKind::SetField { .. }
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellLoad(_)
            | OpKind::CellStore { .. }
            | OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
            | OpKind::Deref(_)
            | OpKind::StoreThrough { .. }
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Cast { .. }
            | OpKind::Call { .. }
            | OpKind::Intrinsic { .. }
            | OpKind::Host { .. }
            | OpKind::Drop { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_)
            | OpKind::VtableEq { .. } => return false,
        }
        true
    }

    fn check_dealloc_slot_ref_use(
        &self,
        op: &mires_jir_ssa::repr::Op,
        v: ValueId,
        worklist: &mut Vec<U16RawPtrItem>,
    ) -> bool {
        let carries_ptr = |ty: TypeId| {
            ty_contains_u16_container(self.table, ty)
                || is_raw_u8_ptr_ty(self.table, ty)
                || is_raw_unit_ptr_ty(self.table, ty)
        };
        match &op.kind {
            OpKind::Copy(_) | OpKind::Move(_) => {
                if let Some(res) = op.result {
                    worklist.push(U16RawPtrItem::DeallocSlotRef(res));
                }
            }
            OpKind::Cast {
                kind: CastKind::Subtype | CastKind::PtrToPtr,
                ..
            } => {
                if let Some(res) = op.result {
                    worklist.push(U16RawPtrItem::DeallocSlotRef(res));
                }
            }
            OpKind::Deref(ptr) if *ptr == v => {
                if let Some(res) = op.result {
                    if carries_ptr(self.func.values[res].ty) {
                        worklist.push(U16RawPtrItem::DeallocOnly(res));
                    }
                }
            }
            OpKind::Intrinsic { name, args, .. }
                if self.interns.str(*name) == Some("read_via_copy") && args.as_slice() == [v] =>
            {
                if let Some(res) = op.result {
                    if carries_ptr(self.func.values[res].ty) {
                        worklist.push(U16RawPtrItem::DeallocOnly(res));
                    }
                }
            }
            OpKind::Discriminant(_) => {}
            OpKind::BorrowView {
                root: Root::Value(r),
                ..
            }
            | OpKind::RawView {
                root: Root::Value(r),
                ..
            } if *r == v => {
                if let Some(res) = op.result {
                    if self
                        .table
                        .pointee(self.func.values[res].ty)
                        .is_some_and(carries_ptr)
                    {
                        worklist.push(U16RawPtrItem::DeallocSlotRef(res));
                    }
                }
            }
            OpKind::Call {
                semantic: CallSemantic::Standard(StandardOperation::DropInPlace),
                args,
                ..
            } if args.as_slice() == [v]
                && self
                    .table
                    .pointee(self.func.values[v].ty)
                    .is_some_and(|p| is_alloc_raw_vec_ty(self.table, p)) => {}
            OpKind::Drop {
                root: Root::Value(r),
                glue,
                ..
            } if *r == v => match glue {
                DropGlue::None => {}
                DropGlue::Direct(_)
                    if self
                        .table
                        .pointee(self.func.values[v].ty)
                        .is_some_and(|p| is_alloc_raw_vec_ty(self.table, p)) => {}
                DropGlue::Direct(_) | DropGlue::Dynamic => return false,
            },
            OpKind::Const(_)
            | OpKind::Aggregate { .. }
            | OpKind::Repeat { .. }
            | OpKind::Field { .. }
            | OpKind::SetField { .. }
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellLoad(_)
            | OpKind::CellStore { .. }
            | OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
            | OpKind::Deref(_)
            | OpKind::StoreThrough { .. }
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Cast { .. }
            | OpKind::Call { .. }
            | OpKind::Intrinsic { .. }
            | OpKind::Host { .. }
            | OpKind::Drop { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_)
            | OpKind::VtableEq { .. } => return false,
        }
        true
    }

    fn check_raw_ptr_cell_uses(
        &self,
        cell: CellId,
        kind: U16CellKind,
        alloc_crate_id: Option<u64>,
        worklist: &mut Vec<U16RawPtrItem>,
    ) -> bool {
        let cell_ty = self.func.cells[cell].ty;
        let carries_ptr = |ty: TypeId| {
            ty_contains_u16_container(self.table, ty)
                || is_raw_u8_ptr_ty(self.table, ty)
                || is_raw_unit_ptr_ty(self.table, ty)
        };
        for &(blk, oi) in &self.cell_uses[cell.0 as usize] {
            let Some(op) = self.op_at(blk, oi) else {
                return false;
            };
            match &op.kind {
                OpKind::CellAlloc(_) | OpKind::CellStore { .. } => {}
                OpKind::CellLoad(_) => {
                    if let Some(res) = op.result {
                        match kind {
                            U16CellKind::ElemPtr => worklist.push(U16RawPtrItem::ElemPtr(res)),
                            U16CellKind::IntoIter => worklist.push(U16RawPtrItem::IntoIterVal(res)),
                            U16CellKind::IntoIterRef => {
                                worklist.push(U16RawPtrItem::IntoIterRef(res));
                            }
                            U16CellKind::DeallocOnly => {
                                worklist.push(U16RawPtrItem::DeallocOnly(res));
                            }
                        }
                    }
                }
                OpKind::BorrowView { path, mutable, .. }
                | OpKind::RawView { path, mutable, .. } => match kind {
                    U16CellKind::ElemPtr => {
                        if *mutable {
                            return false;
                        }
                        if let Some(res) = op.result {
                            if !self
                                .table
                                .pointee(self.func.values[res].ty)
                                .is_some_and(|p| is_u16_raw_elem_ptr_ty(self.table, p))
                            {
                                return false;
                            }
                            worklist.push(U16RawPtrItem::ElemPtrSlotRef(res));
                        }
                    }
                    U16CellKind::IntoIter | U16CellKind::IntoIterRef => {
                        match self.resolve_into_iter_proj(cell_ty, path, alloc_crate_id) {
                            IntoIterProjResult::WholeIter => {
                                if let Some(res) = op.result {
                                    worklist.push(U16RawPtrItem::IntoIterRef(res));
                                }
                            }
                            IntoIterProjResult::BufField if !*mutable => {
                                if let Some(res) = op.result {
                                    worklist.push(U16RawPtrItem::ElemPtrSlotRef(res));
                                }
                            }
                            IntoIterProjResult::CapField | IntoIterProjResult::OtherField => {}
                            IntoIterProjResult::BufField | IntoIterProjResult::Unsupported => {
                                return false;
                            }
                        }
                    }
                    U16CellKind::DeallocOnly => {
                        if let Some(res) = op.result {
                            if self
                                .table
                                .pointee(self.func.values[res].ty)
                                .is_some_and(carries_ptr)
                            {
                                worklist.push(U16RawPtrItem::DeallocSlotRef(res));
                            }
                        }
                    }
                },
                OpKind::Drop { path, glue, .. } => match (kind, glue) {
                    (U16CellKind::ElemPtr, DropGlue::None) => {}
                    (U16CellKind::IntoIter, DropGlue::None | DropGlue::Direct(_))
                        if path.is_empty()
                            || matches!(
                                self.resolve_into_iter_proj(cell_ty, path, alloc_crate_id),
                                IntoIterProjResult::OtherField | IntoIterProjResult::CapField
                            ) => {}
                    (U16CellKind::IntoIterRef, DropGlue::None) if path.is_empty() => {}
                    (U16CellKind::IntoIterRef, DropGlue::Direct(_))
                        if path.is_empty()
                            && is_u16_into_iter_drop_guard_ty(
                                self.table,
                                self.interns,
                                cell_ty,
                                alloc_crate_id,
                            ) => {}
                    (U16CellKind::DeallocOnly, DropGlue::None) => {}
                    (U16CellKind::DeallocOnly, DropGlue::Direct(_))
                        if is_alloc_raw_vec_ty(self.table, cell_ty) => {}
                    (
                        U16CellKind::ElemPtr
                        | U16CellKind::IntoIter
                        | U16CellKind::IntoIterRef
                        | U16CellKind::DeallocOnly,
                        DropGlue::None | DropGlue::Direct(_) | DropGlue::Dynamic,
                    ) => return false,
                },
                OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
                | OpKind::SetField { .. }
                | OpKind::Discriminant(_)
                | OpKind::SetDiscriminant { .. }
                | OpKind::SliceView { .. }
                | OpKind::Deref(_)
                | OpKind::StoreThrough { .. }
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Cast { .. }
                | OpKind::Call { .. }
                | OpKind::Intrinsic { .. }
                | OpKind::Host { .. }
                | OpKind::Assert { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. }
                | OpKind::NativeMap(_)
                | OpKind::NativeRc(_)
                | OpKind::NativeVec(_)
                | OpKind::SoaVec(_)
                | OpKind::VtableEq { .. } => return false,
            }
        }
        true
    }

    /// Proves that `root` (the raw element pointer produced by `NativeVecAsPtr` /
    /// `NativeVecAsMutPtr` on a `Vec<u16>`) is strictly read-only and never escapes or mutates
    /// the backing buffer (covering both scalarized and aggregate/cell-backed
    /// `Vec::<u16>::into_iter` iteration and deallocation cleanup).
    fn is_read_only_u16_raw_ptr(&self, root: ValueId, vec_ty: TypeId) -> bool {
        let alloc_crate_id = vec_u16_alloc_crate_id(self.table, vec_ty);
        let allow_into_iter_return = vec_u16_into_iter_fields(
            self.table,
            self.interns,
            self.func.sig.result,
            alloc_crate_id,
        )
        .is_some();
        let mut visited = BTreeSet::new();
        let mut worklist = vec![U16RawPtrItem::ElemPtr(root)];
        while let Some(item) = worklist.pop() {
            if !visited.insert(item) {
                continue;
            }
            match item {
                U16RawPtrItem::Cell(cell, kind) => {
                    if !self.check_raw_ptr_cell_uses(cell, kind, alloc_crate_id, &mut worklist) {
                        return false;
                    }
                }
                U16RawPtrItem::ElemPtr(v) => {
                    if !self.collect_term_param_flow_mapped(
                        v,
                        false,
                        &mut worklist,
                        U16RawPtrItem::ElemPtr,
                    ) {
                        return false;
                    }
                    for &(blk, oi) in &self.uses[v.0 as usize] {
                        let Some(op) = self.op_at(blk, oi) else {
                            return false;
                        };
                        if !self.check_raw_elem_ptr_use(op, v, alloc_crate_id, &mut worklist) {
                            return false;
                        }
                    }
                }
                U16RawPtrItem::SlicePtr(v) => {
                    if !self.collect_term_param_flow_mapped(
                        v,
                        false,
                        &mut worklist,
                        U16RawPtrItem::SlicePtr,
                    ) {
                        return false;
                    }
                    for &(blk, oi) in &self.uses[v.0 as usize] {
                        let Some(op) = self.op_at(blk, oi) else {
                            return false;
                        };
                        if !self.check_raw_slice_ptr_use(op, v, &mut worklist) {
                            return false;
                        }
                    }
                }
                U16RawPtrItem::IntoIterVal(v) => {
                    if !self.collect_term_param_flow_mapped(
                        v,
                        allow_into_iter_return,
                        &mut worklist,
                        U16RawPtrItem::IntoIterVal,
                    ) {
                        return false;
                    }
                    for &(blk, oi) in &self.uses[v.0 as usize] {
                        let Some(op) = self.op_at(blk, oi) else {
                            return false;
                        };
                        if !self.check_into_iter_val_use(op, v, alloc_crate_id, &mut worklist) {
                            return false;
                        }
                    }
                }
                U16RawPtrItem::IntoIterRef(v) => {
                    if !self.collect_term_param_flow_mapped(
                        v,
                        false,
                        &mut worklist,
                        U16RawPtrItem::IntoIterRef,
                    ) {
                        return false;
                    }
                    for &(blk, oi) in &self.uses[v.0 as usize] {
                        let Some(op) = self.op_at(blk, oi) else {
                            return false;
                        };
                        if !self.check_into_iter_ref_use(op, v, alloc_crate_id, &mut worklist) {
                            return false;
                        }
                    }
                }
                U16RawPtrItem::ElemPtrSlotRef(v) => {
                    if !self.collect_term_param_flow_mapped(
                        v,
                        false,
                        &mut worklist,
                        U16RawPtrItem::ElemPtrSlotRef,
                    ) {
                        return false;
                    }
                    for &(blk, oi) in &self.uses[v.0 as usize] {
                        let Some(op) = self.op_at(blk, oi) else {
                            return false;
                        };
                        if !self.check_elem_ptr_slot_ref_use(op, v, &mut worklist) {
                            return false;
                        }
                    }
                }
                U16RawPtrItem::DeallocOnly(v) => {
                    if !self.collect_term_param_flow_mapped(
                        v,
                        false,
                        &mut worklist,
                        U16RawPtrItem::DeallocOnly,
                    ) {
                        return false;
                    }
                    for &(blk, oi) in &self.uses[v.0 as usize] {
                        let Some(op) = self.op_at(blk, oi) else {
                            return false;
                        };
                        if !self.check_dealloc_only_use(op, v, &mut worklist) {
                            return false;
                        }
                    }
                }
                U16RawPtrItem::DeallocSlotRef(v) => {
                    if !self.collect_term_param_flow_mapped(
                        v,
                        false,
                        &mut worklist,
                        U16RawPtrItem::DeallocSlotRef,
                    ) {
                        return false;
                    }
                    for &(blk, oi) in &self.uses[v.0 as usize] {
                        let Some(op) = self.op_at(blk, oi) else {
                            return false;
                        };
                        if !self.check_dealloc_slot_ref_use(op, v, &mut worklist) {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }

    /// Verifies that an immutable reference/raw pointer to `IntoIter<u16, Global>.cap` only feeds
    /// `Deref` / `read_via_copy` loads whose results satisfy
    /// [`Self::is_dead_or_dealloc_only_u16_capacity`].
    fn is_dead_or_dealloc_only_u16_cap_ref(&self, root: ValueId) -> bool {
        let mut visited = BTreeSet::new();
        let mut worklist = vec![root];
        while let Some(v) = worklist.pop() {
            if !visited.insert(v) {
                continue;
            }
            if !self.collect_term_param_flow(v, &mut worklist) {
                return false;
            }
            for &(blk, oi) in &self.uses[v.0 as usize] {
                let Some(op) = self.op_at(blk, oi) else {
                    return false;
                };
                match &op.kind {
                    OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Cast {
                        kind: CastKind::Subtype | CastKind::PtrToPtr,
                        ..
                    }
                    | OpKind::BorrowView { mutable: false, .. }
                    | OpKind::RawView { mutable: false, .. } => {
                        if let Some(res) = op.result {
                            worklist.push(res);
                        }
                    }
                    OpKind::Deref(ptr) if *ptr == v => {
                        if !op
                            .result
                            .is_none_or(|res| self.is_dead_or_dealloc_only_u16_capacity(res, None))
                        {
                            return false;
                        }
                    }
                    OpKind::Intrinsic { name, args, .. }
                        if self.interns.str(*name) == Some("read_via_copy")
                            && args.as_slice() == [v] =>
                    {
                        if !op
                            .result
                            .is_none_or(|res| self.is_dead_or_dealloc_only_u16_capacity(res, None))
                        {
                            return false;
                        }
                    }
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    OpKind::Const(_)
                    | OpKind::Aggregate { .. }
                    | OpKind::Repeat { .. }
                    | OpKind::Field { .. }
                    | OpKind::SetField { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::CellAlloc(_)
                    | OpKind::CellLoad(_)
                    | OpKind::CellStore { .. }
                    | OpKind::BorrowView { .. }
                    | OpKind::RawView { .. }
                    | OpKind::SliceView { .. }
                    | OpKind::Deref(_)
                    | OpKind::StoreThrough { .. }
                    | OpKind::Binary { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Cast { .. }
                    | OpKind::Call { .. }
                    | OpKind::Intrinsic { .. }
                    | OpKind::Host { .. }
                    | OpKind::Drop { .. }
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::NativeRc(_)
                    | OpKind::NativeVec(_)
                    | OpKind::SoaVec(_)
                    | OpKind::VtableEq { .. } => return false,
                }
            }
        }
        true
    }

    fn check_u16_cap_cell_uses(&self, cell: CellId, worklist: &mut Vec<ValueId>) -> bool {
        for &(cblk, coi) in &self.cell_uses[cell.0 as usize] {
            let Some(cop) = self.op_at(cblk, coi) else {
                return false;
            };
            match &cop.kind {
                OpKind::CellAlloc(_) | OpKind::CellStore { .. } => {}
                OpKind::CellLoad(_) => {
                    if let Some(res) = cop.result {
                        worklist.push(res);
                    }
                }
                OpKind::BorrowView { mutable: false, .. }
                | OpKind::RawView { mutable: false, .. } => {
                    if !cop
                        .result
                        .is_none_or(|res| self.is_dead_or_dealloc_only_u16_cap_ref(res))
                    {
                        return false;
                    }
                }
                OpKind::Drop { glue, .. } => match glue {
                    DropGlue::None => {}
                    DropGlue::Direct(_)
                        if is_alloc_raw_vec_ty(self.table, self.func.cells[cell].ty) => {}
                    DropGlue::Direct(_) | DropGlue::Dynamic => return false,
                },
                OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
                | OpKind::SetField { .. }
                | OpKind::Discriminant(_)
                | OpKind::SetDiscriminant { .. }
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. }
                | OpKind::SliceView { .. }
                | OpKind::Deref(_)
                | OpKind::StoreThrough { .. }
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Cast { .. }
                | OpKind::Call { .. }
                | OpKind::Intrinsic { .. }
                | OpKind::Host { .. }
                | OpKind::Assert { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. }
                | OpKind::NativeMap(_)
                | OpKind::NativeRc(_)
                | OpKind::NativeVec(_)
                | OpKind::SoaVec(_)
                | OpKind::VtableEq { .. } => return false,
            }
        }
        true
    }

    fn check_u16_cap_op_use(
        &self,
        op: &mires_jir_ssa::repr::Op,
        v: ValueId,
        alloc_crate_id: Option<u64>,
        visited_cells: &mut BTreeSet<CellId>,
        worklist: &mut Vec<ValueId>,
    ) -> bool {
        let can_carry_cap = |ty: TypeId| {
            !self.table.is_zst(ty)
                && !is_u16_raw_elem_ptr_ty(self.table, ty)
                && !is_raw_u8_ptr_ty(self.table, ty)
                && !is_raw_unit_ptr_ty(self.table, ty)
        };
        match &op.kind {
            OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Cast {
                kind: CastKind::IntToInt | CastKind::Subtype,
                ..
            }
            | OpKind::Binary {
                op: BinaryOp::Mul | BinaryOp::MulUnchecked | BinaryOp::Shl | BinaryOp::ShlUnchecked,
                ..
            } => {
                if let Some(res) = op.result {
                    worklist.push(res);
                }
            }
            OpKind::Cast {
                kind: CastKind::Transmute,
                to,
                ..
            } if can_carry_cap(*to) => {
                if let Some(res) = op.result {
                    worklist.push(res);
                }
            }
            OpKind::Binary {
                op: BinaryOp::Eq | BinaryOp::Ne,
                l,
                r,
                ..
            } if (*l == v && self.is_zero_int_const(*r))
                || (*r == v && self.is_zero_int_const(*l)) =>
            {
                if let Some(res) = op.result {
                    if !self.is_dealloc_only_diamond(res) {
                        return false;
                    }
                }
            }
            OpKind::Aggregate { ty, fields, .. } => {
                if let Some(info) =
                    vec_u16_into_iter_fields(self.table, self.interns, *ty, alloc_crate_id)
                {
                    let only_cap = fields
                        .iter()
                        .enumerate()
                        .all(|(idx, &f)| f != v || idx == info.cap_idx as usize);
                    if !only_cap {
                        return false;
                    }
                } else if is_dealloc_carrier_ty(self.table, self.interns, *ty)
                    || (self
                        .table
                        .get(*ty)
                        .is_some_and(|d| d.js.transparent.is_some())
                        && fields.iter().filter(|&&f| f == v).count() == 1)
                {
                    if let Some(res) = op.result {
                        worklist.push(res);
                    }
                } else {
                    return false;
                }
            }
            OpKind::SetField {
                base,
                field,
                v: val,
                ..
            } if *val == v && *base != v => {
                let base_ty = self.func.values[*base].ty;
                let target_ty = self.table.pointee(base_ty).unwrap_or(base_ty);
                if !vec_u16_into_iter_fields(self.table, self.interns, target_ty, alloc_crate_id)
                    .is_some_and(|info| *field == info.cap_idx)
                {
                    return false;
                }
            }
            OpKind::Field { base, .. }
                if *base == v
                    && (is_dealloc_carrier_ty(
                        self.table,
                        self.interns,
                        self.func.values[*base].ty,
                    ) || self
                        .table
                        .get(self.func.values[*base].ty)
                        .is_some_and(|d| d.js.transparent.is_some())) =>
            {
                if let Some(res) = op.result {
                    if can_carry_cap(self.func.values[res].ty) {
                        worklist.push(res);
                    }
                }
            }
            OpKind::Discriminant(base)
                if *base == v
                    && is_dealloc_carrier_ty(
                        self.table,
                        self.interns,
                        self.func.values[*base].ty,
                    ) =>
            {
                if let Some(res) = op.result {
                    if !self.is_dealloc_only_diamond(res) {
                        return false;
                    }
                }
            }
            OpKind::CellStore { cell, v: val } if *val == v => {
                if visited_cells.insert(*cell) && !self.check_u16_cap_cell_uses(*cell, worklist) {
                    return false;
                }
            }
            OpKind::Intrinsic { name, args, .. } => match self.interns.str(*name) {
                Some("unchecked_mul") => {
                    if let Some(res) = op.result {
                        worklist.push(res);
                    }
                }
                Some("const_eval_select")
                    if args.first() == Some(&v)
                        && args.len() == 3
                        && is_dealloc_carrier_ty(
                            self.table,
                            self.interns,
                            self.func.values[v].ty,
                        )
                        && op
                            .result
                            .is_none_or(|r| self.table.is_zst(self.func.values[r].ty))
                        && matches!(
                            self.table
                                .get(self.table.peeled(self.func.values[args[2]].ty))
                                .map(|d| &d.kind),
                            Some(TypeKind::FnDef {
                                instance: Some(_),
                                ..
                            })
                        ) => {}
                Some(_) | None => return false,
            },
            OpKind::Call {
                semantic:
                    CallSemantic::Standard(
                        StandardOperation::TypedDealloc
                        | StandardOperation::TypedDeallocRaw
                        | StandardOperation::ManagedDealloc,
                    ),
                ..
            } => {}
            OpKind::Call {
                semantic: CallSemantic::Standard(StandardOperation::DropInPlace),
                args,
                ..
            } if args.as_slice() == [v]
                && is_alloc_raw_vec_ty(self.table, self.func.values[v].ty) => {}
            OpKind::Drop { glue, .. } => match glue {
                DropGlue::None => {}
                DropGlue::Direct(_) if is_alloc_raw_vec_ty(self.table, self.func.values[v].ty) => {}
                DropGlue::Direct(_) | DropGlue::Dynamic => return false,
            },
            OpKind::Const(_)
            | OpKind::Repeat { .. }
            | OpKind::Field { .. }
            | OpKind::SetField { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellLoad(_)
            | OpKind::CellStore { .. }
            | OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
            | OpKind::Deref(_)
            | OpKind::StoreThrough { .. }
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Cast { .. }
            | OpKind::Call { .. }
            | OpKind::Host { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_)
            | OpKind::VtableEq { .. } => return false,
        }
        true
    }

    /// Proves that `root` (the capacity returned by `NativeVecCapacity` / `VecCapacity` on a
    /// `Vec<u16>`, or loaded from `IntoIter<u16, Global>.cap`) is completely dead, stored solely
    /// into `IntoIter<u16, Global>.cap` (whose reads are independently audited), or only feeds
    /// GC-no-op deallocation cleanup (`RawVec` / `if cap != 0 { dealloc(buf, cap) }`), so user
    /// code can never observe `capacity()`.
    fn is_dead_or_dealloc_only_u16_capacity(
        &self,
        root: ValueId,
        alloc_crate_id: Option<u64>,
    ) -> bool {
        let mut visited = BTreeSet::new();
        let mut visited_cells = BTreeSet::new();
        let mut worklist = vec![root];
        while let Some(v) = worklist.pop() {
            if !visited.insert(v) {
                continue;
            }
            if self.term_used.contains(&v) {
                if self.is_dealloc_only_diamond(v) {
                    continue;
                }
                if !self.collect_term_param_flow(v, &mut worklist) {
                    return false;
                }
            }
            for &(blk, oi) in &self.uses[v.0 as usize] {
                let Some(op) = self.op_at(blk, oi) else {
                    return false;
                };
                if !self.check_u16_cap_op_use(
                    op,
                    v,
                    alloc_crate_id,
                    &mut visited_cells,
                    &mut worklist,
                ) {
                    return false;
                }
            }
        }
        true
    }

    fn audit_call(
        &mut self,
        is_invoke: bool,
        op: &mires_jir_ssa::repr::Op,
        callee: &RCallee,
        args: &[ValueId],
        semantic: &CallSemantic,
    ) -> bool {
        if matches!(callee, RCallee::Foreign { .. })
            && (args.iter().any(|&a| {
                let aty = self.func.values[a].ty;
                ty_contains_u16_container(self.table, aty)
                    || ty_contains_encode_utf16(self.table, self.interns, aty)
            }) || op.result.is_some_and(|r| {
                let rty = self.func.values[r].ty;
                ty_contains_u16_container(self.table, rty)
                    || ty_contains_encode_utf16(self.table, self.interns, rty)
            }))
        {
            return self.fail("foreign call with u16 container");
        }
        if let CallSemantic::Standard(std_op) = semantic {
            return self.audit_std_op(is_invoke, op, *std_op, args);
        }
        true
    }

    fn audit_std_op(
        &mut self,
        is_invoke: bool,
        op: &mires_jir_ssa::repr::Op,
        std_op: StandardOperation,
        args: &[ValueId],
    ) -> bool {
        if std_op == StandardOperation::SliceReverse
            && args
                .first()
                .is_some_and(|&a| is_u16_mut_slice_ref(self.table, self.func.values[a].ty))
        {
            if is_invoke
                || !args
                    .first()
                    .is_some_and(|a| self.out.reverse_chains.contains_key(a))
            {
                return self.fail("unmatched u16 SliceReverse");
            }
        } else if matches!(
            std_op,
            StandardOperation::NativeVecAsPtr | StandardOperation::NativeVecAsMutPtr
        ) && args
            .first()
            .is_some_and(|&a| is_u16_vec_ref_ty(self.table, self.func.values[a].ty))
        {
            let vec_ty = self
                .table
                .pointee(self.func.values[args[0]].ty)
                .unwrap_or(self.func.values[args[0]].ty);
            if !op
                .result
                .is_none_or(|res| self.is_read_only_u16_raw_ptr(res, vec_ty))
            {
                if self.debug {
                    self.out.illegal_detail = Some(format!(
                        "std_op={std_op:?} (mutating or escaping u16 raw ptr)"
                    ));
                }
                return self.fail("forbidden std op on u16 container");
            }
        } else if matches!(
            std_op,
            StandardOperation::NativeVecCapacity | StandardOperation::VecCapacity
        ) && args
            .first()
            .is_some_and(|&a| is_u16_vec_ref_ty(self.table, self.func.values[a].ty))
        {
            let alloc_cid = self
                .table
                .pointee(self.func.values[args[0]].ty)
                .and_then(|vt| vec_u16_alloc_crate_id(self.table, vt));
            if !op
                .result
                .is_none_or(|res| self.is_dead_or_dealloc_only_u16_capacity(res, alloc_cid))
            {
                if self.debug {
                    self.out.illegal_detail =
                        Some(format!("std_op={std_op:?} (observed u16 Vec capacity)"));
                }
                return self.fail("forbidden std op on u16 container");
            }
        } else if is_forbidden_u16_std_op(std_op, args, op.result, self.func, self.table) {
            if self.debug {
                self.out.illegal_detail = Some(format!("std_op={std_op:?}"));
            }
            return self.fail("forbidden std op on u16 container");
        }
        true
    }

    fn audit_native_vec(&mut self, is_invoke: bool, op: &Op, nv: &NativeVecOp) -> bool {
        let mut buf = [ValueId(0); 3];
        let args = nv.action.args_buf(&mut buf);
        self.audit_std_op(is_invoke, op, nv.action.std_op(), args)
    }

    fn audit_soa_vec(&mut self, is_invoke: bool, op: &Op, soa: &SoaVecOp) -> bool {
        let mut buf = [ValueId(0); 3];
        let args = soa.action.args_buf(&mut buf);
        if let Some(std_op) = soa.action.std_op() {
            return self.audit_std_op(is_invoke, op, std_op, args);
        }
        let mut touches_u16 = false;
        soa.for_each_type(|ty| {
            if ty_contains_u16_container(self.table, ty)
                || ty_contains_encode_utf16(self.table, self.interns, ty)
            {
                touches_u16 = true;
            }
        });
        for &a in args {
            let aty = self.func.values[a].ty;
            if ty_contains_u16_container(self.table, aty)
                || ty_contains_encode_utf16(self.table, self.interns, aty)
            {
                touches_u16 = true;
            }
        }
        if op.result.is_some_and(|r| {
            let rty = self.func.values[r].ty;
            ty_contains_u16_container(self.table, rty)
                || ty_contains_encode_utf16(self.table, self.interns, rty)
        }) {
            touches_u16 = true;
        }
        if touches_u16 {
            return self.fail("SoaVec intrinsic op crosses u16 container");
        }
        true
    }

    fn audit_op(&mut self, is_invoke: bool, op: &mires_jir_ssa::repr::Op) -> bool {
        if let Some(res) = op.result {
            if self.out.skipped_values.contains(&res) {
                return true;
            }
            let rty = self.func.values[res].ty;
            if is_encode_utf16_raw_ptr_ty(self.table, self.interns, rty) {
                return self.fail("raw pointer to EncodeUtf16");
            }
            if is_u16_mut_slice_ref(self.table, rty) || is_u16_mut_elem_ref(self.table, rty) {
                self.out.illegal_reason = Some("unskipped mut u16 slice or elem ref op");
                if self.debug {
                    self.out.illegal_detail = Some(format!(
                        "v{} = {:?} (ty={:?})",
                        res.0,
                        op.kind,
                        self.table.get(self.table.peeled(rty)).map(|d| &d.kind)
                    ));
                }
                return false;
            }
        }
        match &op.kind {
            OpKind::StoreThrough { ptr, .. } => {
                let pty = self.func.values[*ptr].ty;
                if is_u16_raw_ptr_ty(self.table, pty)
                    || is_u16_mut_slice_ref(self.table, pty)
                    || is_u16_mut_elem_ref(self.table, pty)
                    || is_encode_utf16_raw_ptr_ty(self.table, self.interns, pty)
                {
                    return self.fail("StoreThrough into u16 slice/element");
                }
            }
            OpKind::SetField {
                base,
                variant,
                field,
                ..
            } => {
                let bty = self.func.values[*base].ty;
                if is_encode_utf16_struct_ty(self.table, self.interns, bty)
                    && !matches!(
                        classify_encode_utf16_wrapper_field(
                            self.table,
                            self.interns,
                            bty,
                            *variant,
                            *field,
                        ),
                        Some(EncodeUtf16WrapperFieldKind::SiblingZst(_))
                    )
                {
                    return self.fail("SetField on EncodeUtf16");
                }
                if (is_direct_u16_vec_ty(self.table, bty)
                    && !crate::analysis::heap::is_vec_len_field(
                        self.table,
                        self.interns,
                        bty,
                        *field,
                    ))
                    || is_u16_slice_ty(self.table, bty)
                {
                    return self.fail("SetField on Vec<u16> buffer or [u16]");
                }
            }
            OpKind::BorrowView {
                root,
                path,
                mutable,
            } => return self.audit_borrow_view(*root, path, *mutable, op.result),
            OpKind::RawView {
                root,
                path,
                mutable,
            } => return self.audit_raw_view(*root, path, *mutable, op.result),
            OpKind::Field {
                base,
                variant,
                field,
            } => {
                let bty = self.func.values[*base].ty;
                if is_encode_utf16_struct_ty(self.table, self.interns, bty)
                    && classify_encode_utf16_wrapper_field(
                        self.table,
                        self.interns,
                        bty,
                        *variant,
                        *field,
                    )
                    .is_none()
                {
                    return self.fail("Field access on EncodeUtf16");
                }
                if is_direct_u16_vec_ty(self.table, bty)
                    && !crate::analysis::heap::is_vec_len_field(
                        self.table,
                        self.interns,
                        bty,
                        *field,
                    )
                {
                    return self.fail("non-len Field access on Vec<u16>");
                }
                if vec_u16_into_iter_fields(self.table, self.interns, bty, None)
                    .is_some_and(|info| *field == info.cap_idx)
                    && !op
                        .result
                        .is_none_or(|res| self.is_dead_or_dealloc_only_u16_capacity(res, None))
                {
                    return self.fail("observed IntoIter<u16> capacity");
                }
            }
            OpKind::Aggregate {
                ty,
                variant,
                active_field,
                fields,
            } => {
                if let Some(res) = op.result {
                    let rty = self.func.values[res].ty;
                    if is_direct_u16_vec_ty(self.table, rty)
                        || is_u16_box_slice_ty(self.table, rty)
                        || is_u16_rc_slice_ty(self.table, rty)
                        || is_encode_utf16_struct_ty(self.table, self.interns, rty)
                    {
                        if self.uses[res.0 as usize].is_empty() && !self.term_used.contains(&res) {
                            self.out.skipped_values.insert(res);
                            return true;
                        }
                        if is_direct_u16_vec_ty(self.table, rty)
                            && self.is_provably_empty_u16_vec_aggregate(rty, *variant, fields)
                        {
                            self.out.empty_u16_vec_aggs.insert(res);
                            return true;
                        }
                        if is_encode_utf16_struct_ty(self.table, self.interns, rty)
                            && (match_encode_utf16_wrapper_aggregate(
                                self.func,
                                self.table,
                                self.interns,
                                rty,
                                *variant,
                                *active_field,
                                fields,
                            )
                            .is_some()
                                || self
                                    .try_accept_encode_utf16_aggregate(res, rty, *variant, fields))
                        {
                            return true;
                        }
                        if self.debug {
                            let empty_vec =
                                self.is_provably_empty_u16_vec_aggregate(rty, *variant, fields);
                            self.out.illegal_detail = Some(format!(
                                "v{} = Aggregate(ty={:?}, empty_u16_vec={empty_vec})",
                                res.0,
                                self.table.get(self.table.peeled(*ty)).map(|d| &d.kind)
                            ));
                        }
                        return self.fail("raw Aggregate construction of u16 container");
                    }
                }
            }
            OpKind::Const(tree) => {
                if let Some(res) = op.result {
                    let rty = self.func.values[res].ty;
                    if ty_contains_encode_utf16(self.table, self.interns, rty) {
                        return self.fail("const EncodeUtf16");
                    }
                    if is_direct_u16_vec_ty(self.table, rty) {
                        // `Vec::<u16>::new()` is const-constructible (empty `ConstTree::Aggregate`).
                        if !matches!(tree, ConstTree::Aggregate(_)) {
                            return self.fail("non-aggregate const Vec<u16>");
                        }
                    } else if is_u16_box_slice_ty(self.table, rty)
                        || is_u16_rc_slice_ty(self.table, rty)
                    {
                        return self.fail("const Box/Rc of [u16]");
                    }
                    if is_u16_shared_slice_ref(self.table, rty)
                        && !is_supported_const_u16_slice(tree)
                    {
                        return self.fail("unsupported const &[u16] tree");
                    }
                }
            }
            OpKind::Cast {
                kind,
                v: _,
                from,
                to,
            } => return self.audit_cast(*kind, *from, *to, op.result),
            OpKind::Binary {
                op: bin_op,
                l,
                r,
                ty,
            } => return self.audit_binary(*bin_op, *l, *r, *ty),
            OpKind::Intrinsic { name, args, .. } => return self.audit_intrinsic(op, *name, args),
            OpKind::Host { args, .. } => {
                if args.iter().any(|&a| {
                    let aty = self.func.values[a].ty;
                    ty_contains_u16_container(self.table, aty)
                        || ty_contains_encode_utf16(self.table, self.interns, aty)
                }) || op.result.is_some_and(|r| {
                    let rty = self.func.values[r].ty;
                    ty_contains_u16_container(self.table, rty)
                        || ty_contains_encode_utf16(self.table, self.interns, rty)
                }) {
                    return self.fail("Host call crosses u16 container");
                }
            }
            OpKind::Call {
                callee,
                args,
                semantic,
                ..
            } => return self.audit_call(is_invoke, op, callee, args, semantic),
            OpKind::NativeRc(rc) => return self.audit_native_rc(op, rc),
            OpKind::NativeVec(nv) => return self.audit_native_vec(is_invoke, op, nv),
            OpKind::SoaVec(soa) => return self.audit_soa_vec(is_invoke, op, soa),
            // Value forwarding, cells (types audited above), read-only `SliceView` (handled by
            // `emit_slice_view_op`), reads, unary/discriminant/drop/assert/spill/vtable ops,
            // and `NativeMap` (whose lowering handles `utf16_str_enabled`) are compatible with
            // JS-string `[u16]` representation.
            OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Repeat { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellLoad(_)
            | OpKind::CellStore { .. }
            | OpKind::SliceView { .. }
            | OpKind::Deref(_)
            | OpKind::Unary { .. }
            | OpKind::Drop { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::VtableEq { .. } => {}
        }
        true
    }

    fn audit_native_rc(&mut self, op: &Op, rc: &NativeRcOp) -> bool {
        let mut touches_u16 = false;
        rc.for_each_type(|ty| {
            if ty_contains_u16_container(self.table, ty)
                || ty_contains_encode_utf16(self.table, self.interns, ty)
            {
                touches_u16 = true;
            }
        });
        rc.for_each_use(|a| {
            let aty = self.func.values[a].ty;
            if ty_contains_u16_container(self.table, aty)
                || ty_contains_encode_utf16(self.table, self.interns, aty)
            {
                touches_u16 = true;
            }
        });
        if op.result.is_some_and(|r| {
            let rty = self.func.values[r].ty;
            ty_contains_u16_container(self.table, rty)
                || ty_contains_encode_utf16(self.table, self.interns, rty)
        }) {
            touches_u16 = true;
        }
        if touches_u16 {
            return self.fail("NativeRc op crosses u16 container");
        }
        true
    }

    fn try_accept_encode_utf16_aggregate(
        &mut self,
        res: ValueId,
        rty: TypeId,
        variant: u32,
        fields: &[ValueId],
    ) -> bool {
        let def_of = |v: ValueId| {
            let (dblk, doi) = self.def_site[v.0 as usize]?;
            self.op_at(dblk, doi)
        };
        let Some((s_val, chars_field)) = match_encode_utf16_aggregate_with(
            self.func,
            self.interns,
            rty,
            variant,
            fields,
            &def_of,
        ) else {
            return false;
        };
        let mut chain = Vec::new();
        let mut cur = chars_field;
        let mut all_single = true;
        for _ in 0..8 {
            if self.uses[cur.0 as usize].len() != 1 || self.term_used.contains(&cur) {
                all_single = false;
                break;
            }
            chain.push(cur);
            let Some(dop) = def_of(cur) else {
                all_single = false;
                break;
            };
            if let OpKind::Copy(src)
            | OpKind::Move(src)
            | OpKind::Cast {
                kind: CastKind::Subtype,
                v: src,
                ..
            } = &dop.kind
            {
                if *src != cur {
                    cur = *src;
                    continue;
                }
            }
            break;
        }
        self.out.encode_utf16_aggs.insert(res, s_val);
        if all_single {
            self.out.skipped_values.extend(chain);
        }
        true
    }

    /// Whether `v` is a pure, side-effect-free backing field expression for an empty `Vec<u16>`
    /// aggregate (e.g. `Const` `RawVec::NEW`, `Aggregate` of pure dangling-ptr/zero-cap/ZST
    /// fields, or `Copy`/`Move`/pure `Cast`), so replacing the `Aggregate` with `{ buf: "", len: 0 }`
    /// cannot drop observable side effects.
    fn is_pure_empty_vec_field(&self, v: ValueId, depth: u8) -> bool {
        if depth >= 6 {
            return false;
        }
        let Some((dblk, doi)) = self.def_site[v.0 as usize] else {
            return false;
        };
        let Some(dop) = self.op_at(dblk, doi) else {
            return false;
        };
        match &dop.kind {
            OpKind::Const(_) => true,
            OpKind::Copy(src) | OpKind::Move(src) => self.is_pure_empty_vec_field(*src, depth + 1),
            OpKind::Cast {
                kind:
                    CastKind::Subtype
                    | CastKind::Transmute
                    | CastKind::PtrToPtr
                    | CastKind::PointerWithExposedProvenance
                    | CastKind::IntToInt,
                v: src,
                ..
            } => self.is_pure_empty_vec_field(*src, depth + 1),
            OpKind::Aggregate { fields, .. } => fields
                .iter()
                .all(|&f| self.is_pure_empty_vec_field(f, depth + 1)),
            OpKind::Repeat { v: elem, .. } => self.is_pure_empty_vec_field(*elem, depth + 1),
            OpKind::Cast { .. }
            | OpKind::Field { .. }
            | OpKind::SetField { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellLoad(_)
            | OpKind::CellStore { .. }
            | OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
            | OpKind::Deref(_)
            | OpKind::StoreThrough { .. }
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Call { .. }
            | OpKind::Intrinsic { .. }
            | OpKind::Host { .. }
            | OpKind::Drop { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_)
            | OpKind::VtableEq { .. } => false,
        }
    }

    /// Whether `OpKind::Aggregate` constructs a provably empty `Vec<u16, Global>` (`len == 0`
    /// constant, pure non-length fields such as dangling/ZST `RawVec::NEW`, no observed backing
    /// data). Accepted by `audit_op` and lowered directly in `emit/ops.rs`.
    fn is_provably_empty_u16_vec_aggregate(
        &self,
        rty: TypeId,
        variant: u32,
        fields: &[ValueId],
    ) -> bool {
        if variant != 0 || !is_direct_u16_vec_ty(self.table, rty) {
            return false;
        }
        let mut saw_len = false;
        for (fi, &fv) in fields.iter().enumerate() {
            if crate::analysis::heap::is_vec_len_field(self.table, self.interns, rty, fi as u32) {
                saw_len = true;
                let mut cur = fv;
                let mut is_zero = false;
                for _ in 0..8 {
                    let Some((dblk, doi)) = self.def_site[cur.0 as usize] else {
                        break;
                    };
                    let Some(dop) = self.op_at(dblk, doi) else {
                        break;
                    };
                    match &dop.kind {
                        OpKind::Copy(src)
                        | OpKind::Move(src)
                        | OpKind::Cast {
                            kind: CastKind::Subtype,
                            v: src,
                            ..
                        } => cur = *src,
                        OpKind::Const(ConstTree::Scalar { bits: 0, .. }) => {
                            is_zero = true;
                            break;
                        }
                        OpKind::Const(_)
                        | OpKind::Aggregate { .. }
                        | OpKind::Repeat { .. }
                        | OpKind::Field { .. }
                        | OpKind::SetField { .. }
                        | OpKind::Discriminant(_)
                        | OpKind::SetDiscriminant { .. }
                        | OpKind::CellAlloc(_)
                        | OpKind::CellLoad(_)
                        | OpKind::CellStore { .. }
                        | OpKind::BorrowView { .. }
                        | OpKind::RawView { .. }
                        | OpKind::SliceView { .. }
                        | OpKind::Deref(_)
                        | OpKind::StoreThrough { .. }
                        | OpKind::Binary { .. }
                        | OpKind::Unary { .. }
                        | OpKind::Cast { .. }
                        | OpKind::Call { .. }
                        | OpKind::Intrinsic { .. }
                        | OpKind::Host { .. }
                        | OpKind::Drop { .. }
                        | OpKind::Assert { .. }
                        | OpKind::SpillRead(_)
                        | OpKind::SpillWrite { .. }
                        | OpKind::NativeMap(_)
                        | OpKind::NativeRc(_)
                        | OpKind::NativeVec(_)
                        | OpKind::SoaVec(_)
                        | OpKind::VtableEq { .. } => break,
                    }
                }
                if !is_zero {
                    return false;
                }
            } else if !self.is_pure_empty_vec_field(fv, 0) {
                return false;
            }
        }
        saw_len
    }

    fn reachable_blocks(&self) -> Vec<bool> {
        let block_count = self.func.blocks.len();
        let mut reachable = vec![false; block_count];
        if block_count == 0 {
            return reachable;
        }
        let mut worklist = vec![0usize];
        reachable[0] = true;
        while let Some(bi) = worklist.pop() {
            self.func.blocks[RBlockId(bi as u32)]
                .term
                .for_each_target(|t| {
                    let dst = t.block.0 as usize;
                    if dst < block_count && !reachable[dst] {
                        reachable[dst] = true;
                        worklist.push(dst);
                    }
                });
        }
        reachable
    }

    fn audit_ops(&mut self) -> bool {
        let reachable = self.reachable_blocks();
        for (bi, block) in self.func.blocks.iter().enumerate() {
            if !reachable[bi] {
                continue;
            }
            for (oi, op) in block.all_ops().enumerate() {
                if !self.audit_op(block.is_invoke_op(oi), op) {
                    return false;
                }
            }
        }
        true
    }

    fn analyze(mut self) -> Utf16FuncChains {
        self.collect_mut_slice_producers();
        if !self.recognize_chains()
            || !self.finalize_skipped_values()
            || !self.audit_cells_and_params()
            || !self.audit_ops()
        {
            return self.out;
        }
        self.collect_typed_array_u16_vecs();
        self.collect_push_pop_identities();
        self.out
    }

    fn cyclic_blocks(&self) -> Vec<bool> {
        let block_count = self.func.blocks.len();
        let mut succs: Vec<Vec<usize>> = vec![Vec::new(); block_count];
        for (bi, block) in self.func.blocks.iter().enumerate() {
            block.term.for_each_target(|t| {
                let dst = t.block.0 as usize;
                if dst < block_count && !succs[bi].contains(&dst) {
                    succs[bi].push(dst);
                }
            });
        }
        crate::analysis::graph::cyclic_nodes(block_count, |bi| succs[bi].iter().copied())
    }

    /// Computes natural loops (`(header, body_blocks)`) via dominator backedges, plus the set of
    /// cyclic blocks belonging to irreducible cycles (fail closed).
    fn natural_loops_and_irreducible(
        &self,
        cyclic: &[bool],
    ) -> (crate::opt::cfg::Cfg, Vec<BTreeSet<RBlockId>>, Vec<bool>) {
        let cfg = crate::opt::cfg::Cfg::of(self.func);
        let block_count = self.func.blocks.len();
        let mut loops_by_header: BTreeMap<RBlockId, BTreeSet<RBlockId>> = BTreeMap::new();
        for (bi, block) in self.func.blocks.iter().enumerate() {
            let latch = RBlockId(bi as u32);
            block.term.for_each_target(|t| {
                let header = t.block;
                if (header.0 as usize) < block_count && cfg.doms.dominates(header, latch) {
                    let body = loops_by_header.entry(header).or_default();
                    body.insert(header);
                    if body.insert(latch) {
                        let mut work = vec![latch];
                        while let Some(cur) = work.pop() {
                            if cur == header {
                                continue;
                            }
                            for &pred in &cfg.preds[cur] {
                                if body.insert(pred) {
                                    work.push(pred);
                                }
                            }
                        }
                    }
                }
            });
        }
        let loops: Vec<BTreeSet<RBlockId>> = loops_by_header.into_values().collect();
        let mut in_natural_loop = vec![false; block_count];
        for lp in &loops {
            for &b in lp {
                in_natural_loop[b.0 as usize] = true;
            }
        }
        let mut irreducible = vec![false; block_count];
        for bi in 0..block_count {
            if cyclic[bi] && !in_natural_loop[bi] {
                irreducible[bi] = true;
            }
        }
        (cfg, loops, irreducible)
    }

    /// Classifies local, non-escaping, loop-pushed numeric `Vec<u16, Global>` equivalence classes
    /// (including `Vec<u16, Global>` fields of non-escaping local struct cells) to lower as
    /// `NativeVecStorage::TypedArray(TypedArrayKind::U16)` (`{ buf: Uint16Array, len }`) instead
    /// of `Utf16Str` (`{ buf: string, len }`), eliminating O(N) ConsString chains on numeric push
    /// loops while preserving `Utf16Str` for all string/map/cloned/escaped vectors.
    #[expect(
        clippy::too_many_lines,
        reason = "fail-closed union-find + full def/use/cell/struct-field equivalence-class audit in one pass"
    )]
    fn collect_typed_array_u16_vecs(&mut self) {
        let num_cells = self.func.cells.len();
        let num_vals = self.func.values.len();
        let base_total = num_cells + num_vals;
        if base_total == 0 {
            return;
        }
        let cell_idx = |c: CellId| -> usize { c.0 as usize };
        let val_idx = |v: ValueId| -> usize { num_cells + v.0 as usize };

        // Discover non-escaping local struct cells carrying one or more `Vec<u16, Global>` fields
        // so field accumulators (e.g. a local writer struct with `words: Vec<u16>`) can promote
        // their `Vec<u16>` field independently whenever the enclosing struct never escapes.
        let mut struct_field_nodes: BTreeMap<(CellId, u32), usize> = BTreeMap::new();
        let mut struct_field_tys: BTreeMap<(CellId, u32), TypeId> = BTreeMap::new();
        let mut splittable_struct_aggs: BTreeMap<ValueId, CellId> = BTreeMap::new();
        let mut splittable_struct_loads: BTreeMap<ValueId, CellId> = BTreeMap::new();
        let mut next_extra_node = base_total;

        for (ci, cell) in self.func.cells.iter().enumerate() {
            if is_u16_vec_ty(self.table, cell.ty) {
                continue;
            }
            let peeled = self.table.peeled(cell.ty);
            let Some(desc) = self.table.get(peeled) else {
                continue;
            };
            if desc.js.transparent.is_some() {
                continue;
            }
            let (field_count, u16_fields): (usize, BTreeMap<u32, TypeId>) = match &desc.kind {
                TypeKind::Adt {
                    kind: AdtKind::Struct { fields, .. },
                    ..
                } => (
                    fields.len(),
                    fields
                        .iter()
                        .enumerate()
                        .filter_map(|(fi, f)| {
                            is_u16_vec_ty(self.table, f.ty).then_some((fi as u32, f.ty))
                        })
                        .collect(),
                ),
                TypeKind::Tuple(elems) => (
                    elems.len(),
                    elems
                        .iter()
                        .enumerate()
                        .filter_map(|(fi, &ft)| {
                            is_u16_vec_ty(self.table, ft).then_some((fi as u32, ft))
                        })
                        .collect(),
                ),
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
                | TypeKind::Foreign(_) => continue,
            };
            if u16_fields.is_empty() {
                continue;
            }
            let c_id = CellId(ci as u32);
            let mut local_aggs = Vec::new();
            let mut local_loads = Vec::new();
            let mut cell_splittable = true;
            for &(blk, oi) in &self.cell_uses[ci] {
                let Some(op) = self.op_at(blk, oi) else {
                    cell_splittable = false;
                    break;
                };
                match &op.kind {
                    OpKind::CellAlloc(_) => {}
                    OpKind::Drop { path, glue, .. } => {
                        // Only no-op drops or field-projected drops are safe; whole-struct
                        // `DropGlue::Direct` could run custom `Drop::drop` observing `Utf16Str`.
                        let safe_drop = matches!(glue, DropGlue::None)
                            || matches!(path.first(), Some(Proj::Field { .. }));
                        if !safe_drop {
                            cell_splittable = false;
                            break;
                        }
                    }
                    OpKind::CellStore { cell, v } if *cell == c_id => {
                        let mut cur = *v;
                        let mut agg_res = None;
                        for _ in 0..8 {
                            if self.term_used.contains(&cur) || self.uses[cur.0 as usize].len() != 1
                            {
                                break;
                            }
                            let Some((dblk, doi)) = self.def_site[cur.0 as usize] else {
                                break;
                            };
                            let Some(dop) = self.op_at(dblk, doi) else {
                                break;
                            };
                            match &dop.kind {
                                OpKind::Copy(src)
                                | OpKind::Move(src)
                                | OpKind::Cast {
                                    kind: CastKind::Subtype,
                                    v: src,
                                    ..
                                } => cur = *src,
                                OpKind::Aggregate {
                                    ty,
                                    variant: 0,
                                    active_field: None,
                                    fields: agg_fields,
                                } if self.table.peeled(*ty) == peeled
                                    && agg_fields.len() == field_count =>
                                {
                                    agg_res = Some(cur);
                                    break;
                                }
                                OpKind::Const(_)
                                | OpKind::Aggregate { .. }
                                | OpKind::Repeat { .. }
                                | OpKind::Field { .. }
                                | OpKind::SetField { .. }
                                | OpKind::Discriminant(_)
                                | OpKind::SetDiscriminant { .. }
                                | OpKind::CellAlloc(_)
                                | OpKind::CellLoad(_)
                                | OpKind::CellStore { .. }
                                | OpKind::BorrowView { .. }
                                | OpKind::RawView { .. }
                                | OpKind::SliceView { .. }
                                | OpKind::Deref(_)
                                | OpKind::StoreThrough { .. }
                                | OpKind::Binary { .. }
                                | OpKind::Unary { .. }
                                | OpKind::Cast { .. }
                                | OpKind::Call { .. }
                                | OpKind::Intrinsic { .. }
                                | OpKind::Host { .. }
                                | OpKind::Drop { .. }
                                | OpKind::Assert { .. }
                                | OpKind::SpillRead(_)
                                | OpKind::SpillWrite { .. }
                                | OpKind::NativeMap(_)
                                | OpKind::NativeRc(_)
                                | OpKind::NativeVec(_)
                                | OpKind::SoaVec(_)
                                | OpKind::VtableEq { .. } => break,
                            }
                        }
                        if let Some(ar) = agg_res {
                            local_aggs.push(ar);
                        } else {
                            cell_splittable = false;
                            break;
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Cell(rc),
                        path,
                        ..
                    } if *rc == c_id => {
                        let Some(Proj::Field { field: fi, .. }) = path.first() else {
                            cell_splittable = false;
                            break;
                        };
                        if let Some(&fty) = u16_fields.get(fi) {
                            let ok = path.len() == 1
                                || (path.len() == 2
                                    && matches!(
                                        path[1],
                                        Proj::Field { field: lf, .. }
                                            if crate::analysis::heap::is_vec_len_field(
                                                self.table,
                                                self.interns,
                                                fty,
                                                lf
                                            )
                                    ));
                            if !ok {
                                cell_splittable = false;
                                break;
                            }
                        }
                    }
                    OpKind::CellLoad(rc) if *rc == c_id => {
                        if let Some(s_val) = op.result {
                            if self.term_used.contains(&s_val) {
                                cell_splittable = false;
                                break;
                            }
                            let uses_ok = self.uses[s_val.0 as usize].iter().all(|&(ub, uo)| {
                                self.op_at(ub, uo).is_some_and(|uop| {
                                    matches!(
                                        &uop.kind,
                                        OpKind::Field {
                                            base,
                                            variant: None,
                                            ..
                                        } if *base == s_val
                                    ) || matches!(
                                        &uop.kind,
                                        OpKind::Drop {
                                            glue: DropGlue::None,
                                            ..
                                        }
                                    )
                                })
                            });
                            if uses_ok {
                                local_loads.push(s_val);
                            } else {
                                cell_splittable = false;
                                break;
                            }
                        }
                    }
                    OpKind::Const(_)
                    | OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Aggregate { .. }
                    | OpKind::Repeat { .. }
                    | OpKind::Field { .. }
                    | OpKind::SetField { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::CellLoad(_)
                    | OpKind::CellStore { .. }
                    | OpKind::BorrowView { .. }
                    | OpKind::RawView { .. }
                    | OpKind::SliceView { .. }
                    | OpKind::Deref(_)
                    | OpKind::StoreThrough { .. }
                    | OpKind::Binary { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Cast { .. }
                    | OpKind::Call { .. }
                    | OpKind::Intrinsic { .. }
                    | OpKind::Host { .. }
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::NativeRc(_)
                    | OpKind::NativeVec(_)
                    | OpKind::SoaVec(_)
                    | OpKind::VtableEq { .. } => {
                        cell_splittable = false;
                        break;
                    }
                }
            }
            if cell_splittable {
                for (&fi, &fty) in &u16_fields {
                    struct_field_nodes.insert((c_id, fi), next_extra_node);
                    struct_field_tys.insert((c_id, fi), fty);
                    next_extra_node += 1;
                }
                for ar in local_aggs {
                    splittable_struct_aggs.insert(ar, c_id);
                }
                for lv in local_loads {
                    splittable_struct_loads.insert(lv, c_id);
                }
            }
        }

        let total = next_extra_node;
        let mut is_vec_node = vec![false; total];
        let mut any_u16_vec = false;
        for (ci, cell) in self.func.cells.iter().enumerate() {
            if is_u16_vec_ty(self.table, cell.ty) {
                is_vec_node[ci] = true;
                any_u16_vec = true;
            }
        }
        for (vi, val) in self.func.values.iter().enumerate() {
            if is_u16_vec_ty(self.table, val.ty) || is_u16_vec_ref_ty(self.table, val.ty) {
                is_vec_node[num_cells + vi] = true;
                any_u16_vec = true;
            }
        }
        for &node_idx in struct_field_nodes.values() {
            is_vec_node[node_idx] = true;
            any_u16_vec = true;
        }
        if !any_u16_vec {
            return;
        }

        let mut parent: Vec<usize> = (0..total).collect();
        let find = |parent: &mut [usize], mut x: usize| -> usize {
            while parent[x] != x {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            x
        };
        let union = |parent: &mut [usize], a: usize, b: usize| {
            let ra = find(parent, a);
            let rb = find(parent, b);
            if ra != rb {
                if ra < rb {
                    parent[rb] = ra;
                } else {
                    parent[ra] = rb;
                }
            }
        };

        let mut disqualified = vec![false; total];
        let mut has_loop_push = vec![false; total];
        let mut committed_ta_u16 = vec![false; total];
        let mut init_blocks: Vec<Vec<RBlockId>> = vec![Vec::new(); total];
        let mut materialize_blocks: Vec<Vec<RBlockId>> = vec![Vec::new(); total];
        let cyclic = self.cyclic_blocks();
        let (cfg, natural_loops, irreducible) = self.natural_loops_and_irreducible(&cyclic);

        // Phase 1: Union equivalence-class edges across values, cells, struct fields, borrows, and block params.
        for block in &self.func.blocks {
            for op in block.all_ops() {
                let res_node = op.result.map(val_idx).filter(|&i| is_vec_node[i]);
                match &op.kind {
                    OpKind::Copy(src) | OpKind::Move(src) => {
                        let s = val_idx(*src);
                        if let Some(r) = res_node {
                            if is_vec_node[s] {
                                union(&mut parent, r, s);
                            } else {
                                disqualified[r] = true;
                            }
                        } else if is_vec_node[s] {
                            disqualified[s] = true;
                        }
                    }
                    OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: src,
                        ..
                    } => {
                        let s = val_idx(*src);
                        if let Some(r) = res_node {
                            if is_vec_node[s] {
                                union(&mut parent, r, s);
                            } else {
                                disqualified[r] = true;
                            }
                        } else if is_vec_node[s] {
                            disqualified[s] = true;
                        }
                    }
                    OpKind::CellLoad(c) => {
                        let cn = cell_idx(*c);
                        if let Some(r) = res_node {
                            if is_vec_node[cn] {
                                union(&mut parent, r, cn);
                            } else {
                                disqualified[r] = true;
                            }
                        } else if is_vec_node[cn] {
                            disqualified[cn] = true;
                        }
                    }
                    OpKind::CellStore { cell, v } => {
                        let cn = cell_idx(*cell);
                        let vn = val_idx(*v);
                        if is_vec_node[cn] && is_vec_node[vn] {
                            union(&mut parent, cn, vn);
                        } else {
                            if is_vec_node[cn] {
                                disqualified[cn] = true;
                            }
                            if is_vec_node[vn] {
                                disqualified[vn] = true;
                            }
                        }
                    }
                    OpKind::Aggregate {
                        variant: 0, fields, ..
                    } => {
                        if let Some(c_id) = op
                            .result
                            .and_then(|res| splittable_struct_aggs.get(&res).copied())
                        {
                            for (fi, &fv) in fields.iter().enumerate() {
                                if let Some(&fnode) = struct_field_nodes.get(&(c_id, fi as u32)) {
                                    let vn = val_idx(fv);
                                    if is_vec_node[vn] {
                                        union(&mut parent, vn, fnode);
                                    } else {
                                        disqualified[fnode] = true;
                                    }
                                }
                            }
                        }
                    }
                    OpKind::Field {
                        base,
                        variant: None,
                        field,
                    } => {
                        if let Some(c_id) = splittable_struct_loads.get(base).copied() {
                            if let Some(&fnode) = struct_field_nodes.get(&(c_id, *field)) {
                                if let Some(r) = res_node {
                                    union(&mut parent, r, fnode);
                                } else {
                                    disqualified[fnode] = true;
                                }
                            }
                        }
                    }
                    OpKind::BorrowView { root, path, .. } => {
                        let root_node = match *root {
                            Root::Cell(c) => cell_idx(c),
                            Root::Value(v) => val_idx(v),
                        };
                        if is_vec_node[root_node] {
                            if path.is_empty()
                                || (matches!(*root, Root::Value(_))
                                    && matches!(path.as_slice(), [Proj::Deref]))
                            {
                                if let Some(r) = res_node {
                                    union(&mut parent, r, root_node);
                                } else {
                                    disqualified[root_node] = true;
                                }
                            } else {
                                let root_ty = match *root {
                                    Root::Cell(c) => self.func.cells[c].ty,
                                    Root::Value(v) => self.func.values[v].ty,
                                };
                                let len_field_ok = match path.as_slice() {
                                    [Proj::Field { field: f, .. }] => {
                                        crate::analysis::heap::is_vec_len_field(
                                            self.table,
                                            self.interns,
                                            root_ty,
                                            *f,
                                        )
                                    }
                                    [Proj::Deref, Proj::Field { field: f, .. }] => {
                                        self.table.pointee(root_ty).is_some_and(|pt| {
                                            crate::analysis::heap::is_vec_len_field(
                                                self.table,
                                                self.interns,
                                                pt,
                                                *f,
                                            )
                                        })
                                    }
                                    _ => false,
                                };
                                if !len_field_ok {
                                    disqualified[root_node] = true;
                                }
                            }
                        } else if let Root::Cell(c) = *root {
                            if let Some(Proj::Field { field: fi, .. }) = path.first() {
                                if let Some(&fnode) = struct_field_nodes.get(&(c, *fi)) {
                                    if path.len() == 1 {
                                        if let Some(r) = res_node {
                                            union(&mut parent, r, fnode);
                                        } else {
                                            disqualified[fnode] = true;
                                        }
                                    } else {
                                        let len_ok = path.len() == 2
                                            && struct_field_tys.get(&(c, *fi)).is_some_and(
                                                |&fty| {
                                                    matches!(
                                                        path[1],
                                                        Proj::Field { field: lf, .. }
                                                            if crate::analysis::heap::is_vec_len_field(
                                                                self.table,
                                                                self.interns,
                                                                fty,
                                                                lf
                                                            )
                                                    )
                                                },
                                            );
                                        if !len_ok {
                                            disqualified[fnode] = true;
                                        }
                                    }
                                } else if let Some(r) = res_node {
                                    disqualified[r] = true;
                                }
                            } else if let Some(r) = res_node {
                                disqualified[r] = true;
                            }
                        } else if let Some(r) = res_node {
                            disqualified[r] = true;
                        }
                    }
                    OpKind::Const(_)
                    | OpKind::Aggregate { .. }
                    | OpKind::Repeat { .. }
                    | OpKind::Field { .. }
                    | OpKind::SetField { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::CellAlloc(_)
                    | OpKind::RawView { .. }
                    | OpKind::SliceView { .. }
                    | OpKind::Deref(_)
                    | OpKind::StoreThrough { .. }
                    | OpKind::Binary { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Cast { .. }
                    | OpKind::Call { .. }
                    | OpKind::Intrinsic { .. }
                    | OpKind::Host { .. }
                    | OpKind::Drop { .. }
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::NativeRc(_)
                    | OpKind::NativeVec(_)
                    | OpKind::SoaVec(_)
                    | OpKind::VtableEq { .. } => {}
                }
            }
            block.term.for_each_target(|t| {
                let dst_params = &self.func.blocks[t.block].params;
                for (&arg, &param) in t.args.iter().zip(dst_params.iter()) {
                    let an = val_idx(arg);
                    let pn = val_idx(param);
                    if is_vec_node[an] && is_vec_node[pn] {
                        union(&mut parent, an, pn);
                    } else {
                        if is_vec_node[an] {
                            disqualified[an] = true;
                        }
                        if is_vec_node[pn] {
                            disqualified[pn] = true;
                        }
                    }
                }
            });
            match &block.term {
                RTerm::Return(Some(v)) => {
                    let vn = val_idx(*v);
                    if is_vec_node[vn] {
                        disqualified[vn] = true;
                    }
                }
                RTerm::Throw(Some(v)) => {
                    let vn = val_idx(*v);
                    if is_vec_node[vn] {
                        disqualified[vn] = true;
                    }
                }
                RTerm::Switch { scrut, .. } => {
                    let vn = val_idx(*scrut);
                    if is_vec_node[vn] {
                        disqualified[vn] = true;
                    }
                }
                RTerm::Goto(_)
                | RTerm::Return(None)
                | RTerm::Throw(None)
                | RTerm::Unreachable
                | RTerm::Invoke { .. } => {}
            }
        }

        // Phase 2: Audit every cell and value def/use in every vec equivalence class.
        let mut incoming_param_seen = vec![false; num_vals];
        for block in &self.func.blocks {
            block.term.for_each_target(|t| {
                for &p in self.func.blocks[t.block].params.iter().take(t.args.len()) {
                    incoming_param_seen[p.0 as usize] = true;
                }
            });
        }

        // Entry params always use whole-program `Utf16Str` ABI.
        for &p in &self.func.blocks[RBlockId(0)].params {
            let pn = val_idx(p);
            if is_vec_node[pn] {
                disqualified[pn] = true;
            }
        }

        // Audit cell uses.
        for ci in 0..num_cells {
            if !is_vec_node[ci] {
                continue;
            }
            for &(blk, oi) in &self.cell_uses[ci] {
                let Some(op) = self.op_at(blk, oi) else {
                    disqualified[ci] = true;
                    break;
                };
                match &op.kind {
                    OpKind::CellAlloc(_)
                    | OpKind::CellLoad(_)
                    | OpKind::CellStore { .. }
                    | OpKind::BorrowView { .. }
                    | OpKind::Drop { .. } => {}
                    OpKind::Const(_)
                    | OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Aggregate { .. }
                    | OpKind::Repeat { .. }
                    | OpKind::Field { .. }
                    | OpKind::SetField { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::RawView { .. }
                    | OpKind::SliceView { .. }
                    | OpKind::Deref(_)
                    | OpKind::StoreThrough { .. }
                    | OpKind::Binary { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Cast { .. }
                    | OpKind::Call { .. }
                    | OpKind::Intrinsic { .. }
                    | OpKind::Host { .. }
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::NativeRc(_)
                    | OpKind::NativeVec(_)
                    | OpKind::SoaVec(_)
                    | OpKind::VtableEq { .. } => {
                        disqualified[ci] = true;
                    }
                }
            }
        }

        // Collect direct `StrFromUtf16`/`StrFromUtf16Lossy` elision candidates per root.
        let mut slice_elisions_by_node: Vec<Vec<(ValueId, ValueId, ValueId)>> =
            vec![Vec::new(); total];

        // Audit value defs and uses.
        for vi in 0..num_vals {
            let vn = num_cells + vi;
            if !is_vec_node[vn] {
                continue;
            }
            let v = ValueId(vi as u32);
            // 2a. Check defining op.
            match self.def_site[vi] {
                None => {
                    if !incoming_param_seen[vi] {
                        disqualified[vn] = true;
                    }
                }
                Some((blk, oi)) => {
                    let Some(op) = self.op_at(blk, oi) else {
                        disqualified[vn] = true;
                        continue;
                    };
                    let def_ok = match &op.kind {
                        OpKind::Copy(_)
                        | OpKind::Move(_)
                        | OpKind::CellLoad(_)
                        | OpKind::BorrowView { .. }
                        | OpKind::Cast {
                            kind: CastKind::Subtype,
                            ..
                        } => true,
                        OpKind::Field {
                            base,
                            variant: None,
                            field,
                        } => splittable_struct_loads
                            .get(base)
                            .is_some_and(|&c_id| struct_field_nodes.contains_key(&(c_id, *field))),
                        OpKind::Call {
                            semantic: CallSemantic::Standard(std_op),
                            ..
                        } => {
                            let is_init = matches!(
                                *std_op,
                                StandardOperation::NativeVecNew
                                    | StandardOperation::NativeVecWithCapacity
                                    | StandardOperation::NativeVecFromElemZeroed
                                    | StandardOperation::NativeVecFromArray
                                    | StandardOperation::VecFromElem
                                    | StandardOperation::VecFromEncodeUtf16
                            );
                            if is_init {
                                init_blocks[vn].push(blk);
                            }
                            is_init
                        }
                        OpKind::NativeVec(nv) => {
                            let is_init = matches!(
                                nv.action.std_op(),
                                StandardOperation::NativeVecNew
                                    | StandardOperation::NativeVecWithCapacity
                                    | StandardOperation::NativeVecFromElemZeroed
                                    | StandardOperation::NativeVecFromArray
                                    | StandardOperation::VecFromElem
                            );
                            if is_init {
                                init_blocks[vn].push(blk);
                            }
                            if nv.meta.storage == NativeVecStorage::TypedArray(TypedArrayKind::U16)
                            {
                                has_loop_push[vn] = true;
                                committed_ta_u16[vn] = true;
                            } else if nv.meta.storage == NativeVecStorage::Utf16Str {
                                disqualified[vn] = true;
                            }
                            is_init
                        }
                        OpKind::Aggregate { .. } if self.out.empty_u16_vec_aggs.contains(&v) => {
                            init_blocks[vn].push(blk);
                            true
                        }
                        OpKind::Const(_)
                        | OpKind::Aggregate { .. }
                        | OpKind::Repeat { .. }
                        | OpKind::Field { .. }
                        | OpKind::SetField { .. }
                        | OpKind::Discriminant(_)
                        | OpKind::SetDiscriminant { .. }
                        | OpKind::CellAlloc(_)
                        | OpKind::CellStore { .. }
                        | OpKind::RawView { .. }
                        | OpKind::SliceView { .. }
                        | OpKind::Deref(_)
                        | OpKind::StoreThrough { .. }
                        | OpKind::Binary { .. }
                        | OpKind::Unary { .. }
                        | OpKind::Cast { .. }
                        | OpKind::Call { .. }
                        | OpKind::Intrinsic { .. }
                        | OpKind::Host { .. }
                        | OpKind::Drop { .. }
                        | OpKind::Assert { .. }
                        | OpKind::SpillRead(_)
                        | OpKind::SpillWrite { .. }
                        | OpKind::NativeMap(_)
                        | OpKind::NativeRc(_)
                        | OpKind::SoaVec(_)
                        | OpKind::VtableEq { .. } => false,
                    };
                    if !def_ok {
                        disqualified[vn] = true;
                    }
                }
            }

            // 2b. Check every op use of `v`.
            for &(blk, oi) in &self.uses[vi] {
                let Some(op) = self.op_at(blk, oi) else {
                    disqualified[vn] = true;
                    break;
                };
                match &op.kind {
                    OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::CellStore { .. }
                    | OpKind::BorrowView { .. }
                    | OpKind::Drop { .. }
                    | OpKind::Cast {
                        kind: CastKind::Subtype,
                        ..
                    } => {}
                    OpKind::Aggregate {
                        variant: 0, fields, ..
                    } if op
                        .result
                        .and_then(|res| splittable_struct_aggs.get(&res).copied())
                        .is_some_and(|c_id| {
                            fields.iter().enumerate().all(|(fi, &fv)| {
                                fv != v || struct_field_nodes.contains_key(&(c_id, fi as u32))
                            })
                        }) => {}
                    OpKind::Field { base, field, .. }
                        if *base == v
                            && crate::analysis::heap::is_vec_len_field(
                                self.table,
                                self.interns,
                                self.func.values[v].ty,
                                *field,
                            ) => {}
                    OpKind::Call {
                        semantic: CallSemantic::Standard(std_op),
                        args,
                        ..
                    } if args.first() == Some(&v) && !args[1..].contains(&v) => {
                        const TA_U16_ALLOWED_NOOP_OR_MUT: &[StandardOperation] = &[
                            StandardOperation::NativeVecPop,
                            StandardOperation::NativeVecReserve,
                            StandardOperation::NativeVecReserveExact,
                            StandardOperation::NativeVecTryReserve,
                            StandardOperation::NativeVecTryReserveExact,
                            StandardOperation::NativeVecShrinkTo,
                            StandardOperation::NativeVecTryShrinkTo,
                            StandardOperation::NativeVecGrowOne,
                            StandardOperation::NativeVecCapacity,
                            StandardOperation::VecCapacity,
                            StandardOperation::VecLen,
                            StandardOperation::VecIsEmpty,
                            StandardOperation::VecShrinkToFit,
                            StandardOperation::VecTruncate,
                            StandardOperation::VecClear,
                            StandardOperation::VecResize,
                            StandardOperation::VecExtendFromSlice,
                            StandardOperation::VecExtendEncodeUtf16,
                        ];
                        if *std_op == StandardOperation::NativeVecPush {
                            if cyclic[blk.0 as usize] {
                                has_loop_push[vn] = true;
                            }
                        } else if TA_U16_ALLOWED_NOOP_OR_MUT.contains(std_op) {
                            // Supported directly on `NativeVecStorage::TypedArray(U16)`.
                            if *std_op == StandardOperation::VecClear {
                                init_blocks[vn].push(blk);
                            }
                        } else if *std_op == StandardOperation::NativeVecAsPtr
                            || *std_op == StandardOperation::NativeVecAsMutPtr
                        {
                            if !op
                                .result
                                .is_none_or(|res| self.is_direct_ta_u16_ptr_only(res))
                            {
                                disqualified[vn] = true;
                            }
                        } else if *std_op == StandardOperation::NativeVecIntoBoxedSlice {
                            if cyclic[blk.0 as usize] {
                                materialize_blocks[vn].push(blk);
                            }
                        } else if *std_op == StandardOperation::NativeVecAsSlice
                            || *std_op == StandardOperation::VecAsSlice
                        {
                            if let Some(raw_slice_v) = op.result {
                                if let Some(final_arg_v) =
                                    self.direct_from_utf16_slice_target(raw_slice_v, blk, oi)
                                {
                                    slice_elisions_by_node[vn].push((raw_slice_v, final_arg_v, v));
                                } else if cyclic[blk.0 as usize] {
                                    materialize_blocks[vn].push(blk);
                                }
                            }
                        } else {
                            disqualified[vn] = true;
                        }
                    }
                    OpKind::NativeVec(nv) => {
                        const TA_U16_ALLOWED_NOOP_OR_MUT: &[StandardOperation] = &[
                            StandardOperation::NativeVecPop,
                            StandardOperation::NativeVecReserve,
                            StandardOperation::NativeVecReserveExact,
                            StandardOperation::NativeVecTryReserve,
                            StandardOperation::NativeVecTryReserveExact,
                            StandardOperation::NativeVecShrinkTo,
                            StandardOperation::NativeVecTryShrinkTo,
                            StandardOperation::NativeVecGrowOne,
                            StandardOperation::NativeVecCapacity,
                            StandardOperation::VecCapacity,
                            StandardOperation::VecLen,
                            StandardOperation::VecIsEmpty,
                            StandardOperation::VecShrinkToFit,
                            StandardOperation::VecTruncate,
                            StandardOperation::VecClear,
                            StandardOperation::VecResize,
                            StandardOperation::VecExtendFromSlice,
                        ];
                        let mut buf = [ValueId(0); 3];
                        let args = nv.action.args_buf(&mut buf);
                        if args.first() == Some(&v) && !args[1..].contains(&v) {
                            if nv.meta.storage == NativeVecStorage::TypedArray(TypedArrayKind::U16)
                            {
                                has_loop_push[vn] = true;
                                committed_ta_u16[vn] = true;
                            } else if nv.meta.storage == NativeVecStorage::Utf16Str {
                                disqualified[vn] = true;
                            }
                            let std_op = nv.action.std_op();
                            if std_op == StandardOperation::NativeVecPush {
                                if cyclic[blk.0 as usize] {
                                    has_loop_push[vn] = true;
                                }
                            } else if TA_U16_ALLOWED_NOOP_OR_MUT.contains(&std_op) {
                                if std_op == StandardOperation::VecClear {
                                    init_blocks[vn].push(blk);
                                }
                            } else if std_op == StandardOperation::NativeVecAsPtr
                                || std_op == StandardOperation::NativeVecAsMutPtr
                            {
                                if !op
                                    .result
                                    .is_none_or(|res| self.is_direct_ta_u16_ptr_only(res))
                                {
                                    disqualified[vn] = true;
                                }
                            } else if std_op == StandardOperation::NativeVecIntoBoxedSlice {
                                if cyclic[blk.0 as usize] {
                                    materialize_blocks[vn].push(blk);
                                }
                            } else if std_op == StandardOperation::NativeVecAsSlice
                                || std_op == StandardOperation::VecAsSlice
                            {
                                if let Some(raw_slice_v) = op.result {
                                    if let Some(final_arg_v) =
                                        self.direct_from_utf16_slice_target(raw_slice_v, blk, oi)
                                    {
                                        slice_elisions_by_node[vn].push((
                                            raw_slice_v,
                                            final_arg_v,
                                            v,
                                        ));
                                    } else if cyclic[blk.0 as usize] {
                                        materialize_blocks[vn].push(blk);
                                    }
                                }
                            } else {
                                disqualified[vn] = true;
                            }
                        } else {
                            disqualified[vn] = true;
                        }
                    }
                    OpKind::Const(_)
                    | OpKind::Aggregate { .. }
                    | OpKind::Repeat { .. }
                    | OpKind::Field { .. }
                    | OpKind::SetField { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::CellAlloc(_)
                    | OpKind::CellLoad(_)
                    | OpKind::RawView { .. }
                    | OpKind::SliceView { .. }
                    | OpKind::Deref(_)
                    | OpKind::StoreThrough { .. }
                    | OpKind::Binary { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Cast { .. }
                    | OpKind::Call { .. }
                    | OpKind::Intrinsic { .. }
                    | OpKind::Host { .. }
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::NativeRc(_)
                    | OpKind::SoaVec(_)
                    | OpKind::VtableEq { .. } => {
                        disqualified[vn] = true;
                    }
                }
            }
        }

        // Phase 3: Aggregate per-component flags and commit qualifying components.
        let mut comp_disqualified = vec![false; total];
        let mut comp_has_loop_push = vec![false; total];
        let mut comp_committed_ta_u16 = vec![false; total];
        let mut comp_inits: Vec<Vec<RBlockId>> = vec![Vec::new(); total];
        let mut comp_materializes: Vec<Vec<RBlockId>> = vec![Vec::new(); total];
        for i in 0..total {
            if !is_vec_node[i] {
                continue;
            }
            let r = find(&mut parent, i);
            if disqualified[i] {
                comp_disqualified[r] = true;
            }
            if has_loop_push[i] {
                comp_has_loop_push[r] = true;
            }
            if committed_ta_u16[i] {
                comp_committed_ta_u16[r] = true;
            }
            if !init_blocks[i].is_empty() {
                comp_inits[r].extend_from_slice(&init_blocks[i]);
            }
            if !materialize_blocks[i].is_empty() {
                comp_materializes[r].extend_from_slice(&materialize_blocks[i]);
            }
        }
        // A cyclic `NativeVecAsSlice`/`VecAsSlice`/`NativeVecIntoBoxedSlice` is safe (O(N), once
        // per Vec lifetime rather than O(N^2) per push) iff it is NOT in an irreducible cycle and
        // every enclosing natural loop contains a dominating fresh init/clear of this component
        // (e.g. an outer loop creates a fresh `Vec<u16>`, an inner loop pushes into it, and the
        // outer loop calls `as_slice()` once after the inner loop finishes).
        for r in 0..total {
            if comp_disqualified[r]
                || !comp_has_loop_push[r]
                || comp_committed_ta_u16[r]
                || comp_materializes[r].is_empty()
            {
                continue;
            }
            for &m_blk in &comp_materializes[r] {
                if irreducible[m_blk.0 as usize] {
                    comp_disqualified[r] = true;
                    break;
                }
                let ok_all_enclosing_loops = natural_loops
                    .iter()
                    .filter(|lp| lp.contains(&m_blk))
                    .all(|lp| {
                        comp_inits[r]
                            .iter()
                            .any(|&ib| lp.contains(&ib) && cfg.doms.dominates(ib, m_blk))
                    });
                if !ok_all_enclosing_loops {
                    comp_disqualified[r] = true;
                    break;
                }
            }
        }

        for (ci, &is_vec) in is_vec_node.iter().take(num_cells).enumerate() {
            if !is_vec {
                continue;
            }
            let r = find(&mut parent, ci);
            if !comp_disqualified[r] && comp_has_loop_push[r] {
                self.out.typed_array_u16_cells.insert(CellId(ci as u32));
            }
        }
        for vi in 0..num_vals {
            let vn = num_cells + vi;
            if !is_vec_node[vn] {
                continue;
            }
            let r = find(&mut parent, vn);
            if !comp_disqualified[r] && comp_has_loop_push[r] {
                self.out.typed_array_u16_values.insert(ValueId(vi as u32));
                for &(raw_slice_v, final_arg_v, vec_ref_v) in &slice_elisions_by_node[vn] {
                    self.out.typed_array_as_slice_elided.insert(raw_slice_v);
                    self.out
                        .typed_array_as_slice_vec_refs
                        .insert(final_arg_v, vec_ref_v);
                }
            }
        }
    }

    /// True if `ptr_v` (from `NativeVecAsPtr` / `NativeVecAsMutPtr` on a candidate `typed_array_u16`
    /// vec) is used strictly for direct scalar `u16` offset/deref/comparison operations (never
    /// flowing into `SliceView`, array-pointer casts, cells, aggregates, or calls).
    fn is_direct_ta_u16_ptr_only(&self, root: ValueId) -> bool {
        let mut visited = BTreeSet::new();
        let mut worklist = vec![root];
        while let Some(v) = worklist.pop() {
            if !visited.insert(v) {
                continue;
            }
            if self.term_used.contains(&v) && !self.collect_term_param_flow(v, &mut worklist) {
                return false;
            }
            for &(blk, oi) in &self.uses[v.0 as usize] {
                let Some(op) = self.op_at(blk, oi) else {
                    return false;
                };
                match &op.kind {
                    OpKind::Copy(_) | OpKind::Move(_) => {
                        if let Some(res) = op.result {
                            worklist.push(res);
                        }
                    }
                    OpKind::Cast { kind, from, to, .. } => {
                        if matches!(
                            kind,
                            CastKind::PtrToPtr | CastKind::Transmute | CastKind::Subtype
                        ) && is_u16_raw_elem_ptr_ty(self.table, *from)
                            && is_u16_raw_elem_ptr_ty(self.table, *to)
                        {
                            if let Some(res) = op.result {
                                worklist.push(res);
                            }
                        } else {
                            return false;
                        }
                    }
                    OpKind::Binary { op: bop, .. } => match bop {
                        BinaryOp::Offset => {
                            if let Some(res) = op.result {
                                worklist.push(res);
                            }
                        }
                        BinaryOp::Eq
                        | BinaryOp::Ne
                        | BinaryOp::Lt
                        | BinaryOp::Le
                        | BinaryOp::Gt
                        | BinaryOp::Ge => {}
                        BinaryOp::Add
                        | BinaryOp::AddUnchecked
                        | BinaryOp::AddWithOverflow
                        | BinaryOp::Sub
                        | BinaryOp::SubUnchecked
                        | BinaryOp::SubWithOverflow
                        | BinaryOp::Mul
                        | BinaryOp::MulUnchecked
                        | BinaryOp::MulWithOverflow
                        | BinaryOp::Div
                        | BinaryOp::Rem
                        | BinaryOp::BitXor
                        | BinaryOp::BitAnd
                        | BinaryOp::BitOr
                        | BinaryOp::Shl
                        | BinaryOp::ShlUnchecked
                        | BinaryOp::Shr
                        | BinaryOp::ShrUnchecked
                        | BinaryOp::Cmp => return false,
                    },
                    OpKind::Intrinsic { name, args, .. } => {
                        if args.len() == 2
                            && args[0] == v
                            && matches!(self.interns.str(*name), Some("offset" | "arith_offset"))
                        {
                            if let Some(res) = op.result {
                                worklist.push(res);
                            }
                        } else {
                            return false;
                        }
                    }
                    OpKind::Deref(p) if *p == v => {}
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    OpKind::Const(_)
                    | OpKind::Aggregate { .. }
                    | OpKind::Repeat { .. }
                    | OpKind::Field { .. }
                    | OpKind::SetField { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::CellAlloc(_)
                    | OpKind::CellLoad(_)
                    | OpKind::CellStore { .. }
                    | OpKind::BorrowView { .. }
                    | OpKind::RawView { .. }
                    | OpKind::SliceView { .. }
                    | OpKind::Deref(_)
                    | OpKind::StoreThrough { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Call { .. }
                    | OpKind::Host { .. }
                    | OpKind::Drop { .. }
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::NativeRc(_)
                    | OpKind::NativeVec(_)
                    | OpKind::SoaVec(_)
                    | OpKind::VtableEq { .. } => return false,
                }
            }
        }
        true
    }

    /// If `raw_slice_v` (produced by `NativeVecAsSlice` / `VecAsSlice` at `(blk, def_oi)`) is
    /// consumed solely by a single `StrFromUtf16` or `StrFromUtf16Lossy` in the same basic block
    /// (with no intervening side-effecting call/store), returns the final `&[u16]` argument
    /// `ValueId` passed to `StrFromUtf16` / `StrFromUtf16Lossy`.
    fn direct_from_utf16_slice_target(
        &self,
        raw_slice_v: ValueId,
        blk: RBlockId,
        def_oi: usize,
    ) -> Option<ValueId> {
        if !self.native_string_enabled {
            return None;
        }
        let mut cur = raw_slice_v;
        let mut last_oi = def_oi;
        for _ in 0..8 {
            if self.term_used.contains(&cur) {
                return None;
            }
            let cur_uses = &self.uses[cur.0 as usize];
            if cur_uses.len() != 1 {
                return None;
            }
            let (ublk, uoi) = cur_uses[0];
            if ublk != blk || uoi <= last_oi {
                return None;
            }
            for mid in (last_oi + 1)..uoi {
                let mop = self.op_at(blk, mid)?;
                match &mop.kind {
                    OpKind::Const(_)
                    | OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Cast { .. }
                    | OpKind::BorrowView { .. }
                    | OpKind::Field { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::CellLoad(_)
                    | OpKind::Unary { .. }
                    | OpKind::Binary { .. }
                    | OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    OpKind::Aggregate { .. }
                    | OpKind::Repeat { .. }
                    | OpKind::SetField { .. }
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::CellAlloc(_)
                    | OpKind::CellStore { .. }
                    | OpKind::RawView { .. }
                    | OpKind::SliceView { .. }
                    | OpKind::Deref(_)
                    | OpKind::StoreThrough { .. }
                    | OpKind::Call { .. }
                    | OpKind::Intrinsic { .. }
                    | OpKind::Host { .. }
                    | OpKind::Drop { .. }
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::NativeRc(_)
                    | OpKind::NativeVec(_)
                    | OpKind::SoaVec(_)
                    | OpKind::VtableEq { .. } => return None,
                }
            }
            let uop = self.op_at(ublk, uoi)?;
            match &uop.kind {
                OpKind::Copy(src) | OpKind::Move(src) if *src == cur => {
                    cur = uop.result?;
                    last_oi = uoi;
                }
                OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: src,
                    ..
                } if *src == cur => {
                    cur = uop.result?;
                    last_oi = uoi;
                }
                OpKind::Call {
                    semantic:
                        CallSemantic::Standard(
                            StandardOperation::StrFromUtf16 | StandardOperation::StrFromUtf16Lossy,
                        ),
                    args,
                    ..
                } if args.as_slice() == [cur] => {
                    return Some(cur);
                }
                OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
                | OpKind::SetField { .. }
                | OpKind::Discriminant(_)
                | OpKind::SetDiscriminant { .. }
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. }
                | OpKind::SliceView { .. }
                | OpKind::Deref(_)
                | OpKind::StoreThrough { .. }
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Cast { .. }
                | OpKind::Call { .. }
                | OpKind::Intrinsic { .. }
                | OpKind::Host { .. }
                | OpKind::Drop { .. }
                | OpKind::Assert { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. }
                | OpKind::NativeMap(_)
                | OpKind::NativeRc(_)
                | OpKind::NativeVec(_)
                | OpKind::SoaVec(_)
                | OpKind::VtableEq { .. } => return None,
            }
        }
        None
    }

    /// Recognizes `NativeVecPush(&mut cell, c)` strictly dominating `NativeVecPop(&mut cell)` or
    /// `VecTruncate(&mut cell, n)` on a non-escaping `Utf16Str` `Vec<u16, Global>` cell with zero
    /// intervening mutation along any path, so pop/truncate(len-1) can restore the pre-push string
    /// reference directly without `v.buf.slice(0, len - 1)`.
    #[expect(
        clippy::too_many_lines,
        reason = "audits mutable borrows of each Vec<u16> cell and runs reverse-CFG dominance for push-pop/truncate restoration"
    )]
    fn collect_push_pop_identities(&mut self) {
        let block_count = self.func.blocks.len();
        if block_count == 0 {
            return;
        }
        let mut preds: Vec<Vec<RBlockId>> = vec![Vec::new(); block_count];
        for (bi, block) in self.func.blocks.iter().enumerate() {
            let src = RBlockId(bi as u32);
            block.term.for_each_target(|t| {
                let dst = t.block.0 as usize;
                if dst < block_count && !preds[dst].contains(&src) {
                    preds[dst].push(src);
                }
            });
        }

        let mut next_pair_id: u32 = 0;

        for (ci, cell) in self.func.cells.iter().enumerate() {
            let cell_id = CellId(ci as u32);
            if !is_u16_vec_ty(self.table, cell.ty)
                || self.out.typed_array_u16_cells.contains(&cell_id)
            {
                continue;
            }
            // Audit every use of `cell_id` and its mutable borrows; collect all possible mutators,
            // plus candidate `NativeVecPush`, `NativeVecPop`, and `VecTruncate` sites.
            let mut mut_locs: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
            let mut push_locs: Vec<(RBlockId, usize)> = Vec::new();
            let mut pop_locs: Vec<(RBlockId, usize)> = Vec::new();
            let mut trunc_locs: Vec<(RBlockId, usize)> = Vec::new();
            let mut mut_ref_worklist: Vec<ValueId> = Vec::new();
            let mut cell_safe = true;

            for &(blk, oi) in &self.cell_uses[ci] {
                let Some(op) = self.op_at(blk, oi) else {
                    cell_safe = false;
                    break;
                };
                match &op.kind {
                    OpKind::CellAlloc(_) | OpKind::CellStore { .. } | OpKind::CellLoad(_) => {
                        mut_locs.insert((blk, oi));
                    }
                    OpKind::Drop { .. } => {
                        mut_locs.insert((blk, oi));
                    }
                    OpKind::BorrowView {
                        root: Root::Cell(_),
                        path,
                        mutable,
                    } => {
                        if *mutable {
                            if !path.is_empty() {
                                cell_safe = false;
                                break;
                            }
                            if let Some(res) = op.result {
                                mut_ref_worklist.push(res);
                            }
                        }
                    }
                    OpKind::Const(_)
                    | OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Aggregate { .. }
                    | OpKind::Repeat { .. }
                    | OpKind::Field { .. }
                    | OpKind::SetField { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::BorrowView { .. }
                    | OpKind::RawView { .. }
                    | OpKind::SliceView { .. }
                    | OpKind::Deref(_)
                    | OpKind::StoreThrough { .. }
                    | OpKind::Binary { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Cast { .. }
                    | OpKind::Call { .. }
                    | OpKind::Intrinsic { .. }
                    | OpKind::Host { .. }
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::NativeRc(_)
                    | OpKind::NativeVec(_)
                    | OpKind::SoaVec(_)
                    | OpKind::VtableEq { .. } => {
                        cell_safe = false;
                        break;
                    }
                }
            }
            if !cell_safe {
                continue;
            }

            let mut visited_refs: BTreeSet<ValueId> = BTreeSet::new();
            while let Some(rv) = mut_ref_worklist.pop() {
                if !visited_refs.insert(rv) {
                    continue;
                }
                if self.term_used.contains(&rv) {
                    cell_safe = false;
                    break;
                }
                for &(blk, oi) in &self.uses[rv.0 as usize] {
                    let Some(op) = self.op_at(blk, oi) else {
                        cell_safe = false;
                        break;
                    };
                    match &op.kind {
                        OpKind::Copy(_)
                        | OpKind::Move(_)
                        | OpKind::Cast {
                            kind: CastKind::Subtype,
                            ..
                        } => {
                            if let Some(res) = op.result {
                                mut_ref_worklist.push(res);
                            }
                        }
                        OpKind::BorrowView {
                            root: Root::Value(_),
                            path,
                            mutable,
                        } if path.is_empty() || matches!(path.as_slice(), [Proj::Deref]) => {
                            if *mutable {
                                if let Some(res) = op.result {
                                    mut_ref_worklist.push(res);
                                }
                            }
                        }
                        OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        } => {}
                        OpKind::Call {
                            semantic: CallSemantic::Standard(std_op),
                            args,
                            ..
                        } if args.first() == Some(&rv) && !args[1..].contains(&rv) => {
                            const NON_MUTATING_U16_VEC_OPS: &[StandardOperation] = &[
                                StandardOperation::VecLen,
                                StandardOperation::VecIsEmpty,
                                StandardOperation::VecCapacity,
                                StandardOperation::NativeVecCapacity,
                                StandardOperation::NativeVecAsSlice,
                                StandardOperation::VecAsSlice,
                                StandardOperation::VecClone,
                                StandardOperation::VecShrinkToFit,
                                StandardOperation::NativeVecReserve,
                                StandardOperation::NativeVecReserveExact,
                                StandardOperation::NativeVecTryReserve,
                                StandardOperation::NativeVecTryReserveExact,
                                StandardOperation::NativeVecShrinkTo,
                                StandardOperation::NativeVecTryShrinkTo,
                                StandardOperation::NativeVecGrowOne,
                            ];
                            let is_invoke = self.func.blocks[blk].is_invoke_op(oi);
                            if *std_op == StandardOperation::NativeVecPush {
                                mut_locs.insert((blk, oi));
                                if !is_invoke {
                                    push_locs.push((blk, oi));
                                }
                            } else if *std_op == StandardOperation::NativeVecPop {
                                mut_locs.insert((blk, oi));
                                if !is_invoke && op.result.is_some() {
                                    pop_locs.push((blk, oi));
                                }
                            } else if *std_op == StandardOperation::VecTruncate {
                                mut_locs.insert((blk, oi));
                                if !is_invoke {
                                    trunc_locs.push((blk, oi));
                                }
                            } else if !NON_MUTATING_U16_VEC_OPS.contains(std_op) {
                                mut_locs.insert((blk, oi));
                            }
                        }
                        OpKind::NativeVec(nv) => {
                            const NON_MUTATING_U16_VEC_OPS: &[StandardOperation] = &[
                                StandardOperation::VecLen,
                                StandardOperation::VecIsEmpty,
                                StandardOperation::VecCapacity,
                                StandardOperation::NativeVecCapacity,
                                StandardOperation::NativeVecAsSlice,
                                StandardOperation::VecAsSlice,
                                StandardOperation::VecClone,
                                StandardOperation::VecShrinkToFit,
                                StandardOperation::NativeVecReserve,
                                StandardOperation::NativeVecReserveExact,
                                StandardOperation::NativeVecTryReserve,
                                StandardOperation::NativeVecTryReserveExact,
                                StandardOperation::NativeVecShrinkTo,
                                StandardOperation::NativeVecTryShrinkTo,
                                StandardOperation::NativeVecGrowOne,
                            ];
                            let mut buf = [ValueId(0); 3];
                            let args = nv.action.args_buf(&mut buf);
                            if nv.meta.storage == NativeVecStorage::Utf16Str
                                && args.first() == Some(&rv)
                                && !args[1..].contains(&rv)
                            {
                                let std_op = nv.action.std_op();
                                let is_invoke = self.func.blocks[blk].is_invoke_op(oi);
                                if std_op == StandardOperation::NativeVecPush {
                                    mut_locs.insert((blk, oi));
                                    if !is_invoke {
                                        push_locs.push((blk, oi));
                                    }
                                } else if std_op == StandardOperation::NativeVecPop {
                                    mut_locs.insert((blk, oi));
                                    if !is_invoke && op.result.is_some() {
                                        pop_locs.push((blk, oi));
                                    }
                                } else if std_op == StandardOperation::VecTruncate {
                                    mut_locs.insert((blk, oi));
                                    if !is_invoke {
                                        trunc_locs.push((blk, oi));
                                    }
                                } else if !NON_MUTATING_U16_VEC_OPS.contains(&std_op) {
                                    mut_locs.insert((blk, oi));
                                }
                            } else {
                                cell_safe = false;
                                break;
                            }
                        }
                        OpKind::Const(_)
                        | OpKind::Aggregate { .. }
                        | OpKind::Repeat { .. }
                        | OpKind::Field { .. }
                        | OpKind::SetField { .. }
                        | OpKind::Discriminant(_)
                        | OpKind::SetDiscriminant { .. }
                        | OpKind::CellAlloc(_)
                        | OpKind::CellLoad(_)
                        | OpKind::CellStore { .. }
                        | OpKind::BorrowView { .. }
                        | OpKind::RawView { .. }
                        | OpKind::SliceView { .. }
                        | OpKind::Deref(_)
                        | OpKind::StoreThrough { .. }
                        | OpKind::Binary { .. }
                        | OpKind::Unary { .. }
                        | OpKind::Cast { .. }
                        | OpKind::Call { .. }
                        | OpKind::Intrinsic { .. }
                        | OpKind::Host { .. }
                        | OpKind::Drop { .. }
                        | OpKind::Assert { .. }
                        | OpKind::SpillRead(_)
                        | OpKind::SpillWrite { .. }
                        | OpKind::NativeMap(_)
                        | OpKind::NativeRc(_)
                        | OpKind::SoaVec(_)
                        | OpKind::VtableEq { .. } => {
                            cell_safe = false;
                            break;
                        }
                    }
                }
                if !cell_safe {
                    break;
                }
            }
            if !cell_safe || push_locs.is_empty() || (pop_locs.is_empty() && trunc_locs.is_empty())
            {
                continue;
            }

            let push_set: BTreeSet<(RBlockId, usize)> = push_locs.iter().copied().collect();
            let find_dominating_push = |target: (RBlockId, usize)| -> Option<(RBlockId, usize)> {
                let mut found_push: Option<(RBlockId, usize)> = None;
                let mut visited_pred_end: BTreeSet<RBlockId> = BTreeSet::new();
                let mut worklist: Vec<(RBlockId, usize)> = vec![target];
                while let Some((blk, end_oi)) = worklist.pop() {
                    let mut hit_push = false;
                    for oi in (0..end_oi).rev() {
                        let loc = (blk, oi);
                        if push_set.contains(&loc) {
                            if let Some(prev) = found_push {
                                if prev != loc {
                                    return None;
                                }
                            } else {
                                found_push = Some(loc);
                            }
                            hit_push = true;
                            break;
                        }
                        if mut_locs.contains(&loc) {
                            return None;
                        }
                    }
                    if hit_push {
                        continue;
                    }
                    if blk == RBlockId(0) {
                        return None;
                    }
                    for &p in &preds[blk.0 as usize] {
                        if visited_pred_end.insert(p) {
                            let op_count = self.func.blocks[p].all_ops().count();
                            worklist.push((p, op_count));
                        }
                    }
                }
                found_push
            };

            for pop_loc in pop_locs {
                if let Some((pblk, poi)) = find_dominating_push(pop_loc) {
                    let push_key = (pblk, poi as u32);
                    let pair_id = *self.out.push_saves.entry(push_key).or_insert_with(|| {
                        let id = next_pair_id;
                        next_pair_id += 1;
                        id
                    });
                    self.out
                        .pop_restores
                        .insert((pop_loc.0, pop_loc.1 as u32), pair_id);
                }
            }
            for trunc_loc in trunc_locs {
                if let Some((pblk, poi)) = find_dominating_push(trunc_loc) {
                    let push_key = (pblk, poi as u32);
                    let pair_id = *self.out.push_saves.entry(push_key).or_insert_with(|| {
                        let id = next_pair_id;
                        next_pair_id += 1;
                        id
                    });
                    self.out
                        .trunc_restores
                        .insert((trunc_loc.0, trunc_loc.1 as u32), pair_id);
                }
            }
        }
    }
}

/// Analyzes one SSA [`Func`] for `Utf16StrPlan` chains and fail-closed legality violations.
#[cfg(test)]
pub fn analyze_func_utf16_chains(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
) -> Utf16FuncChains {
    analyze_func_utf16_chains_with_native_string(func, table, interns, true)
}

/// Analyzes one SSA [`Func`] for `Utf16StrPlan` chains with explicit `native_string` gating for
/// `StrFromUtf16` / `StrFromUtf16Lossy` elisions.
pub fn analyze_func_utf16_chains_with_native_string(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    native_string_enabled: bool,
) -> Utf16FuncChains {
    Utf16FuncChainAnalyzer::new(func, table, interns, native_string_enabled).analyze()
}

fn is_supported_const_u16_slice(tree: &ConstTree) -> bool {
    match tree {
        ConstTree::Slice(elems) => elems.iter().all(|e| {
            matches!(
                e,
                ConstTree::Scalar {
                    width: IntWidth::W16,
                    ..
                }
            )
        }),
        ConstTree::Reference(inner) => is_supported_const_u16_slice(inner),
        ConstTree::SliceAddress { length, .. } => *length == 0,
        ConstTree::Unit
        | ConstTree::Scalar { .. }
        | ConstTree::Str(_)
        | ConstTree::Aggregate(_)
        | ConstTree::Variant { .. }
        | ConstTree::Global { .. }
        | ConstTree::Address(_)
        | ConstTree::Dyn { .. }
        | ConstTree::StaticField { .. }
        | ConstTree::StaticSlice { .. }
        | ConstTree::ConstSlot { .. } => false,
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum U16PtrOrigin {
    Value(ValueId),
    Cell(CellId),
    DanglingOrConst,
}

fn is_slice_iter_ty(table: &TypeTable, ty: TypeId) -> bool {
    table
        .get(table.peeled(ty))
        .is_some_and(|d| d.iterator() == IteratorIdentity::Slice)
}

fn trace_u16_ptr_origin(
    start: ValueId,
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    def_site: &[Option<(RBlockId, usize)>],
    visiting: &mut BTreeSet<ValueId>,
    depth: u32,
) -> Option<U16PtrOrigin> {
    if depth >= 16 {
        return None;
    }
    let mut cur = start;
    for _ in 0..16 {
        let Some((blk, oi)) = def_site.get(cur.0 as usize).copied().flatten() else {
            // `cur` is a block parameter.
            if func.blocks[RBlockId(0)].params.contains(&cur) {
                return Some(U16PtrOrigin::Value(cur));
            }
            if !visiting.insert(cur) {
                return None;
            }
            let Some((owner_bb, param_idx)) = func.blocks.iter().enumerate().find_map(|(bi, b)| {
                b.params
                    .iter()
                    .position(|&p| p == cur)
                    .map(|idx| (RBlockId(bi as u32), idx))
            }) else {
                visiting.remove(&cur);
                return None;
            };
            let mut merged: Option<U16PtrOrigin> = None;
            let mut saw_incoming = false;
            for pblk in &func.blocks {
                let mut ok = true;
                pblk.term.for_each_target(|t| {
                    if !ok || t.block != owner_bb {
                        return;
                    }
                    let Some(&arg) = t.args.get(param_idx) else {
                        ok = false;
                        return;
                    };
                    if steps_from_param(arg, cur, func, table, interns, def_site) {
                        return;
                    }
                    saw_incoming = true;
                    match trace_u16_ptr_origin(
                        arg,
                        func,
                        table,
                        interns,
                        def_site,
                        visiting,
                        depth + 1,
                    ) {
                        Some(orig) => {
                            if let Some(prev) = merged {
                                if prev != orig {
                                    ok = false;
                                }
                            } else {
                                merged = Some(orig);
                            }
                        }
                        None => ok = false,
                    }
                });
                if !ok {
                    visiting.remove(&cur);
                    return None;
                }
            }
            visiting.remove(&cur);
            return if saw_incoming { merged } else { None };
        };
        let op = func.blocks[blk].all_ops().nth(oi)?;
        match &op.kind {
            OpKind::Copy(src) | OpKind::Move(src) => cur = *src,
            OpKind::Cast {
                kind,
                v: src,
                from,
                to,
            } => match kind {
                CastKind::PtrToPtr | CastKind::Transmute | CastKind::Subtype => {
                    if is_usize_or_u32_ty(table, *from) {
                        return Some(U16PtrOrigin::DanglingOrConst);
                    }
                    // Cross-representation cast (`*const [u16]`/`*const u16` <-> `*const [u16; N]`)
                    // materializes a detached `Uint16Array`, so it cannot share pointer identity.
                    if is_u16_ro_raw_array_ptr(table, *from) || is_u16_ro_raw_array_ptr(table, *to)
                    {
                        return Some(U16PtrOrigin::Value(cur));
                    }
                    cur = *src;
                }
                CastKind::PointerWithExposedProvenance => {
                    return Some(U16PtrOrigin::DanglingOrConst);
                }
                CastKind::PointerExposeProvenance
                | CastKind::PointerCoercion
                | CastKind::IntToInt
                | CastKind::FloatToInt
                | CastKind::FloatToFloat
                | CastKind::IntToFloat
                | CastKind::FnPtrToPtr
                | CastKind::DynUpcast { .. } => return Some(U16PtrOrigin::Value(cur)),
            },
            OpKind::Const(_) => return Some(U16PtrOrigin::DanglingOrConst),
            OpKind::Binary { op: bop, l, .. } => {
                if *bop == BinaryOp::Offset {
                    cur = *l;
                } else {
                    return Some(U16PtrOrigin::Value(cur));
                }
            }
            OpKind::Intrinsic { name, args, .. } => {
                if args.len() == 2 && matches!(interns.str(*name), Some("offset" | "arith_offset"))
                {
                    cur = args[0];
                } else {
                    return Some(U16PtrOrigin::Value(cur));
                }
            }
            OpKind::RawView { root, path, .. } | OpKind::BorrowView { root, path, .. } => {
                if let Root::Value(src) = root {
                    if path.is_empty() || matches!(path.as_slice(), [Proj::Deref]) {
                        cur = *src;
                    } else {
                        return Some(U16PtrOrigin::Value(cur));
                    }
                } else {
                    return Some(U16PtrOrigin::Value(cur));
                }
            }
            OpKind::Field {
                base,
                variant,
                field,
            } => {
                let bty = func.values[*base].ty;
                if is_slice_iter_ty(table, bty) || is_u16_vec_into_iter_ty(table, interns, bty) {
                    return trace_iter_container(*base, func, def_site);
                }
                if table
                    .field(bty, variant.map(VariantIdx), FieldIdx(*field))
                    .is_some_and(|f| matches!(f.key, FieldKey::Transparent))
                {
                    cur = *base;
                } else {
                    return None;
                }
            }
            OpKind::Deref(ptr) => {
                // `core::slice::Iter` / `vec::IntoIter<u16, Global>` fields read through a
                // `&[mut] Iter` field BorrowView/Deref.
                let Some((pb, po)) = def_site.get(ptr.0 as usize).copied().flatten() else {
                    return Some(U16PtrOrigin::Value(*ptr));
                };
                if let Some(pop) = func.blocks[pb].all_ops().nth(po) {
                    if let OpKind::BorrowView { root, path, .. } = &pop.kind {
                        match root {
                            Root::Cell(c) => {
                                let cty = func.cells[*c].ty;
                                if is_slice_iter_ty(table, cty)
                                    || is_u16_vec_into_iter_ty(table, interns, cty)
                                {
                                    return Some(U16PtrOrigin::Cell(*c));
                                }
                            }
                            Root::Value(v) => {
                                let vty = func.values[*v].ty;
                                let is_iter = |t| {
                                    is_slice_iter_ty(table, t)
                                        || is_u16_vec_into_iter_ty(table, interns, t)
                                };
                                if is_iter(vty)
                                    || (matches!(path.first(), Some(Proj::Deref))
                                        && table.pointee(vty).is_some_and(is_iter))
                                {
                                    return trace_iter_container(*v, func, def_site);
                                }
                            }
                        }
                    }
                }
                return Some(U16PtrOrigin::Value(cur));
            }
            // Any other defining op acts as its own distinct SSA origin root.
            OpKind::Aggregate { .. }
            | OpKind::Repeat { .. }
            | OpKind::SetField { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellLoad(_)
            | OpKind::CellStore { .. }
            | OpKind::SliceView { .. }
            | OpKind::StoreThrough { .. }
            | OpKind::Unary { .. }
            | OpKind::Call { .. }
            | OpKind::Host { .. }
            | OpKind::Drop { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_)
            | OpKind::VtableEq { .. } => return Some(U16PtrOrigin::Value(cur)),
        }
    }
    None
}

fn trace_iter_container(
    mut v: ValueId,
    func: &Func,
    def_site: &[Option<(RBlockId, usize)>],
) -> Option<U16PtrOrigin> {
    for _ in 0..8 {
        let Some((blk, oi)) = def_site.get(v.0 as usize).copied().flatten() else {
            return Some(U16PtrOrigin::Value(v));
        };
        let op = func.blocks[blk].all_ops().nth(oi)?;
        match &op.kind {
            OpKind::Copy(src) | OpKind::Move(src) | OpKind::Deref(src) => v = *src,
            OpKind::CellLoad(c) => return Some(U16PtrOrigin::Cell(*c)),
            OpKind::BorrowView { root, path, .. } => match root {
                Root::Cell(c) => {
                    if path.is_empty() {
                        return Some(U16PtrOrigin::Cell(*c));
                    }
                    return Some(U16PtrOrigin::Value(v));
                }
                Root::Value(src) => {
                    if path.is_empty() || matches!(path.as_slice(), [Proj::Deref]) {
                        v = *src;
                    } else {
                        return Some(U16PtrOrigin::Value(v));
                    }
                }
            },
            OpKind::Const(_)
            | OpKind::Aggregate { .. }
            | OpKind::Repeat { .. }
            | OpKind::Field { .. }
            | OpKind::SetField { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellStore { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
            | OpKind::StoreThrough { .. }
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Cast { .. }
            | OpKind::Call { .. }
            | OpKind::Intrinsic { .. }
            | OpKind::Host { .. }
            | OpKind::Drop { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_)
            | OpKind::VtableEq { .. } => return Some(U16PtrOrigin::Value(v)),
        }
    }
    Some(U16PtrOrigin::Value(v))
}

fn steps_from_param(
    mut v: ValueId,
    target_param: ValueId,
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    def_site: &[Option<(RBlockId, usize)>],
) -> bool {
    for _ in 0..12 {
        if v == target_param {
            return true;
        }
        let Some((blk, oi)) = def_site.get(v.0 as usize).copied().flatten() else {
            return false;
        };
        let Some(op) = func.blocks[blk].all_ops().nth(oi) else {
            return false;
        };
        match &op.kind {
            OpKind::Copy(src) | OpKind::Move(src) => v = *src,
            OpKind::Cast {
                kind,
                v: src,
                from,
                to,
            } => {
                if matches!(
                    kind,
                    CastKind::PtrToPtr | CastKind::Transmute | CastKind::Subtype
                ) && !is_u16_ro_raw_array_ptr(table, *from)
                    && !is_u16_ro_raw_array_ptr(table, *to)
                {
                    v = *src;
                } else {
                    return false;
                }
            }
            OpKind::Binary { op: bop, l, .. } => {
                if *bop == BinaryOp::Offset {
                    v = *l;
                } else {
                    return false;
                }
            }
            OpKind::Intrinsic { name, args, .. } => {
                if args.len() == 2 && matches!(interns.str(*name), Some("offset" | "arith_offset"))
                {
                    v = args[0];
                } else {
                    return false;
                }
            }
            OpKind::Field {
                base,
                variant,
                field,
            } => {
                if table
                    .field(
                        func.values[*base].ty,
                        variant.map(mires_object::jir::types::VariantIdx),
                        mires_object::jir::types::FieldIdx(*field),
                    )
                    .is_some_and(|f| matches!(f.key, FieldKey::Transparent))
                {
                    v = *base;
                } else {
                    return false;
                }
            }
            OpKind::Const(_)
            | OpKind::Aggregate { .. }
            | OpKind::Repeat { .. }
            | OpKind::SetField { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellLoad(_)
            | OpKind::CellStore { .. }
            | OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
            | OpKind::Deref(_)
            | OpKind::StoreThrough { .. }
            | OpKind::Unary { .. }
            | OpKind::Call { .. }
            | OpKind::Host { .. }
            | OpKind::Drop { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_)
            | OpKind::VtableEq { .. } => return false,
        }
    }
    false
}

fn is_proven_same_slice_u16_ptr_cmp(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    def_site: &[Option<(RBlockId, usize)>],
    l: ValueId,
    r: ValueId,
) -> bool {
    let mut visiting = BTreeSet::new();
    let ol = trace_u16_ptr_origin(l, func, table, interns, def_site, &mut visiting, 0);
    visiting.clear();
    let or = trace_u16_ptr_origin(r, func, table, interns, def_site, &mut visiting, 0);
    matches!(ol, Some(U16PtrOrigin::DanglingOrConst))
        || matches!(or, Some(U16PtrOrigin::DanglingOrConst))
        || (ol.is_some() && ol == or)
}

/// Highest whole-program profitability signal seen for [`Utf16StrPlan`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Utf16WinSignal {
    None,
    EncodeOnly,
    Strong,
}

impl Utf16WinSignal {
    fn upgrade(&mut self, next: Self) {
        match (*self, next) {
            (Self::Strong, _) | (_, Self::None) => {}
            (_, Self::Strong) => *self = Self::Strong,
            (Self::None, Self::EncodeOnly) => *self = Self::EncodeOnly,
            (Self::EncodeOnly, Self::EncodeOnly) => {}
        }
    }
}

/// Stateful whole-program reachability walker and legality/profitability planner for
/// [`Utf16StrPlan`].
struct Utf16StrPlanner<'a, F> {
    table: &'a BTreeMap<JsName, LinkItem>,
    funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    repr: &'a ReprOutcome,
    live: &'a BTreeSet<JsName>,
    heap: &'a HeapPlan,
    fat_str: bool,
    opts: &'a Opts,
    vtable_map: BTreeMap<(TypeId, Option<mires_object::jir::semantic::TraitRefKey>), &'a JsName>,
    item_id_to_name: BTreeMap<ItemId, JsName>,
    drop_glue_by_ty: BTreeMap<TypeId, JsName>,
    visited: BTreeSet<JsName>,
    queue: VecDeque<JsName>,
    enqueued_assert_lang_fns: BTreeSet<&'static str>,
    win_signal: Utf16WinSignal,
    has_unpromoted_loop_push: bool,
    rejected_any: bool,
    noop_u16_drops: BTreeSet<JsName>,
}

impl<'a, F: Borrow<Func>> Utf16StrPlanner<'a, F> {
    fn reject(reason: &str) -> Utf16StrPlan {
        if debug_enabled() {
            eprintln!("[utf16_str] disabled: {reason}");
        }
        Utf16StrPlan::default()
    }

    fn check_preconditions(&self) -> Result<Vec<JsName>, &'static str> {
        let u16_world_ok = self.heap.ptr_world().map_or(
            !self.heap.non_rc_raw_alloc_reachable() && self.heap.world2_mode() == World2Mode::Off,
            |pw| pw.u16_component_is_pure_world1() && self.heap.u16_is_free_of_raw_alloc(),
        );
        if !env_enabled()
            || !self.opts.is_optimized()
            || self.fat_str
            || !self.heap.native_vec_enabled()
            || !u16_world_ok
        {
            return Err("preconditions (env/opt/fat_str/native_vec/u16_world)");
        }
        let mut seen_tables: BTreeSet<TypeTableKey<'_>> = BTreeSet::new();
        let mut any_u16_container_or_bridge = false;
        for name in self.live {
            let Some(item) = self.table.get(name) else {
                continue;
            };
            let str_from_utf16_intercepted = self.heap.native_string_enabled() && !self.fat_str;
            if matches!(
                item.jir.semantic(),
                Some(BodySemantic::Standard(
                    StandardOperation::VecFromEncodeUtf16 | StandardOperation::VecExtendEncodeUtf16
                ))
            ) || (str_from_utf16_intercepted
                && matches!(
                    item.jir.semantic(),
                    Some(BodySemantic::Standard(
                        StandardOperation::StrFromUtf16 | StandardOperation::StrFromUtf16Lossy
                    ))
                ))
            {
                any_u16_container_or_bridge = true;
            }
            if let Some(interns) = item.jir.interns() {
                if seen_tables.insert(TypeTableKey::of(&interns.types)) {
                    for desc in interns.types.iter() {
                        if self.heap.has_disqualified_vecs()
                            && is_u16_vec_ty(&interns.types, desc.id)
                            && !self.heap.is_native_vec_ty(&interns.types, desc.id)
                        {
                            return Err("Vec<u16> disqualified from native_vec");
                        }
                        if !any_u16_container_or_bridge
                            && (is_u16_slice_ty(&interns.types, desc.id)
                                || is_u16_vec_ty(&interns.types, desc.id)
                                || is_u16_box_slice_ty(&interns.types, desc.id)
                                || is_u16_rc_slice_ty(&interns.types, desc.id)
                                || is_encode_utf16_struct_ty(&interns.types, interns, desc.id))
                        {
                            any_u16_container_or_bridge = true;
                        }
                    }
                }
            }
        }
        if !any_u16_container_or_bridge {
            return Err("no [u16] or Vec<u16> containers in live types");
        }

        // 1. Reject if any export/root signature exposes a `[u16]` container directly.
        let seeds: Vec<JsName> = root_seeds(self.table, self.opts.roots(), true)
            .into_iter()
            .filter(|n| self.live.contains(n))
            .collect();
        if seeds.is_empty() {
            return Err("no live roots");
        }
        for seed in &seeds {
            let Some(item) = self.table.get(seed) else {
                continue;
            };
            if item.linkage.is_exported() {
                if let (Some(sig), Some(interns)) = (item.jir.fn_signature(), item.jir.interns()) {
                    if sig
                        .arguments
                        .iter()
                        .copied()
                        .chain(std::iter::once(sig.result))
                        .any(|ty| {
                            ty_contains_u16_container_with_repr(&interns.types, ty, self.repr)
                                || ty_contains_encode_utf16_with_repr(
                                    &interns.types,
                                    interns,
                                    ty,
                                    self.repr,
                                )
                        })
                    {
                        return Err("exported signature exposes [u16] container");
                    }
                }
            }
        }

        // 2. Reject if any live static holds a `[u16]` container (except simple `&[u16]` consts
        //    or committed native JS collections like `LazyLock<HashMap<u16, u16>>` whose dead
        //    internal Rust `Vec<u16>` fields are replaced by native JS storage).
        for name in self.live {
            let Some(item) = self.table.get(name) else {
                continue;
            };
            if let Some(Body::Static(s)) = item.jir.body() {
                if let Some(interns) = item.jir.interns() {
                    if ty_contains_u16_container_with_repr(&interns.types, s.ty, self.repr)
                        || ty_contains_encode_utf16_with_repr(
                            &interns.types,
                            interns,
                            s.ty,
                            self.repr,
                        )
                    {
                        return Err("static holds [u16] container");
                    }
                }
            }
        }
        Ok(seeds)
    }

    fn init_indices(&mut self) {
        self.vtable_map = build_vtable_ref_map(self.table);
        for name in self.live {
            if let Some(item) = self.table.get(name) {
                if let Some(id) = item.jir.body_item_id() {
                    self.item_id_to_name.insert(id, name.clone());
                }
                if let Some(BodySemantic::DropGlue { ty, .. }) = item.jir.semantic() {
                    self.drop_glue_by_ty
                        .entry(ty)
                        .or_insert_with(|| name.clone());
                    if let Some(interns) = item.jir.interns() {
                        let peeled = interns.types.peeled(ty);
                        self.drop_glue_by_ty
                            .entry(peeled)
                            .or_insert_with(|| name.clone());
                    }
                }
            }
        }
    }

    fn enqueue_str(&mut self, sym: &str) {
        if let Some(ln) = self.live.get(sym) {
            if self.visited.insert(ln.clone()) {
                self.queue.push_back(ln.clone());
            }
        }
    }

    fn enqueue_call_arg_callables(
        &mut self,
        func: &Func,
        types: &TypeTable,
        interns: &Interns,
        args: &[ValueId],
        include_drop_glue: bool,
    ) {
        let mut seen: BTreeSet<TypeId> = BTreeSet::new();
        let mut stack: Vec<TypeId> = Vec::new();
        for &a in args {
            let raw_ty = func.values[a].ty;
            if seen.insert(raw_ty) {
                stack.push(raw_ty);
            }
        }
        while let Some(ty) = stack.pop() {
            if include_drop_glue {
                if let Some(dg) = self.drop_glue_by_ty.get(&ty).cloned() {
                    self.enqueue_str(dg.as_str());
                }
            }
            let peeled = types.peeled(ty);
            if peeled != ty && seen.insert(peeled) {
                stack.push(peeled);
            }
            let Some(desc) = types.get(ty) else {
                continue;
            };
            match &desc.kind {
                TypeKind::Closure {
                    def,
                    fn_pointer_shim,
                    upvars,
                } => {
                    let id = ItemId {
                        definition: *def,
                        instantiation: ty.0,
                    };
                    if let Some(ln) = self.item_id_to_name.get(&id).cloned() {
                        self.enqueue_str(ln.as_str());
                    }
                    if include_drop_glue {
                        if let Some(shim) = fn_pointer_shim {
                            if let Some(s) = interns.str(shim.link_name) {
                                self.enqueue_str(s);
                            }
                        }
                    }
                    for &uv in upvars {
                        if seen.insert(uv) {
                            stack.push(uv);
                        }
                    }
                }
                TypeKind::FnDef { def, instance, .. } => {
                    let id = ItemId {
                        definition: *def,
                        instantiation: ty.0,
                    };
                    if let Some(ln) = self.item_id_to_name.get(&id).cloned() {
                        self.enqueue_str(ln.as_str());
                    }
                    if let Some(inst) = instance {
                        if let Some(ln) = self.item_id_to_name.get(&inst.item).cloned() {
                            self.enqueue_str(ln.as_str());
                        }
                        if let Some(s) = interns.str(inst.link_name) {
                            self.enqueue_str(s);
                        }
                    }
                }
                TypeKind::Reference { pointee, .. }
                | TypeKind::RawPointer { pointee, .. }
                | TypeKind::Slice(pointee)
                | TypeKind::Array {
                    element: pointee, ..
                }
                | TypeKind::Pattern(pointee) => {
                    if seen.insert(*pointee) {
                        stack.push(*pointee);
                    }
                }
                TypeKind::Tuple(elems) => {
                    for &e in elems {
                        if seen.insert(e) {
                            stack.push(e);
                        }
                    }
                }
                TypeKind::Adt { kind, args, .. } => {
                    for &ta in args {
                        if seen.insert(ta) {
                            stack.push(ta);
                        }
                    }
                    match kind {
                        AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                            for f in fields {
                                if seen.insert(f.ty) {
                                    stack.push(f.ty);
                                }
                            }
                        }
                        AdtKind::Enum { variants, .. } => {
                            for v in variants {
                                for f in &v.fields {
                                    if seen.insert(f.ty) {
                                        stack.push(f.ty);
                                    }
                                }
                            }
                        }
                        AdtKind::Opaque => {}
                    }
                }
                TypeKind::Coroutine(coro) => {
                    for &c in &coro.upvars {
                        if seen.insert(c) {
                            stack.push(c);
                        }
                    }
                    for sl in &coro.saved_locals {
                        if seen.insert(sl.ty) {
                            stack.push(sl.ty);
                        }
                    }
                }
                TypeKind::CoroutineClosure { def, upvars } => {
                    let id = ItemId {
                        definition: *def,
                        instantiation: ty.0,
                    };
                    if let Some(ln) = self.item_id_to_name.get(&id).cloned() {
                        self.enqueue_str(ln.as_str());
                    }
                    for &uv in upvars {
                        if seen.insert(uv) {
                            stack.push(uv);
                        }
                    }
                }
                TypeKind::Bool
                | TypeKind::Char
                | TypeKind::Integer { .. }
                | TypeKind::Float { .. }
                | TypeKind::Str
                | TypeKind::Never
                | TypeKind::FnPtr { .. }
                | TypeKind::Dynamic { .. }
                | TypeKind::Foreign(_)
                | TypeKind::Opaque => {}
            }
        }
    }

    fn visit_vtable(
        &mut self,
        vt: &mires_object::jir::semantic::VtableBody,
        interns: &Interns,
    ) -> Result<(), &'static str> {
        if ty_contains_u16_container_with_repr(&interns.types, vt.concrete, self.repr)
            || ty_contains_encode_utf16_with_repr(&interns.types, interns, vt.concrete, self.repr)
        {
            return Err("vtable concrete type contains [u16] container");
        }
        if let Some(dg) = &vt.drop_in_place {
            if let Some(s) = interns.str(dg.link_name) {
                self.enqueue_str(s);
            }
        }
        for m in &vt.methods {
            match m {
                VtableMethod::Method(target) => {
                    if let Some(s) = interns.str(target.link_name) {
                        self.enqueue_str(s);
                    }
                }
                VtableMethod::TraitVPtr(vptr) => {
                    if let Some(s) = interns.str(*vptr) {
                        self.enqueue_str(s);
                    }
                }
                VtableMethod::Vacant => {}
            }
        }
        Ok(())
    }

    fn is_strong_utf16_str_profitability_op(
        std_op: StandardOperation,
        args: &[ValueId],
        func: &Func,
        types: &TypeTable,
        native_string_enabled: bool,
    ) -> bool {
        (native_string_enabled
            && matches!(
                std_op,
                StandardOperation::StrFromUtf16 | StandardOperation::StrFromUtf16Lossy
            ))
            || (matches!(
                std_op,
                StandardOperation::VecClone
                    | StandardOperation::VecExtendFromSlice
                    | StandardOperation::VecExtendFromVec
            ) && args
                .first()
                .is_some_and(|&a| is_u16_vec_ref_ty(types, func.values[a].ty)))
            || (std_op == StandardOperation::SliceToVec
                && args
                    .first()
                    .is_some_and(|&a| is_u16_shared_slice_ref(types, func.values[a].ty)))
    }

    fn is_encode_utf16_profitability_op(std_op: StandardOperation) -> bool {
        matches!(
            std_op,
            StandardOperation::VecFromEncodeUtf16 | StandardOperation::VecExtendEncodeUtf16
        )
    }

    fn scan_native_rc_op(
        &mut self,
        func: &Func,
        types: &TypeTable,
        interns: &Interns,
        rc: &NativeRcOp,
    ) -> Result<(), &'static str> {
        let mut uses = Vec::new();
        rc.for_each_use(|u| uses.push(u));
        self.enqueue_call_arg_callables(func, types, interns, &uses, false);
        if rc.effects().calls_unknown() {
            return Err("NativeRc non-noop drop glue not indexed in utf16 reachability");
        }
        Ok(())
    }

    fn scan_native_vec_op(
        &mut self,
        func: &Func,
        types: &TypeTable,
        interns: &Interns,
        nv: &NativeVecOp,
    ) -> Result<(), &'static str> {
        let mut buf = [ValueId(0); 3];
        let args = nv.action.args_buf(&mut buf);
        self.enqueue_call_arg_callables(func, types, interns, args, false);
        let str_from_utf16_enabled = self.heap.native_string_enabled() && !self.fat_str;
        if Self::is_strong_utf16_str_profitability_op(
            nv.action.std_op(),
            args,
            func,
            types,
            str_from_utf16_enabled,
        ) {
            self.win_signal.upgrade(Utf16WinSignal::Strong);
        }
        if nv.effects().calls_unknown() {
            return Err("NativeVec non-noop drop glue not indexed in utf16 reachability");
        }
        Ok(())
    }

    fn scan_soa_vec_op(
        &mut self,
        func: &Func,
        types: &TypeTable,
        interns: &Interns,
        soa: &SoaVecOp,
    ) -> Result<(), &'static str> {
        let mut buf = [ValueId(0); 3];
        let args = soa.action.args_buf(&mut buf);
        self.enqueue_call_arg_callables(func, types, interns, args, false);
        let str_from_utf16_enabled = self.heap.native_string_enabled() && !self.fat_str;
        if let Some(std_op) = soa.action.std_op() {
            if Self::is_strong_utf16_str_profitability_op(
                std_op,
                args,
                func,
                types,
                str_from_utf16_enabled,
            ) {
                self.win_signal.upgrade(Utf16WinSignal::Strong);
            }
        }
        if soa.effects().calls_unknown() {
            return Err("SoaVec non-noop drop glue not indexed in utf16 reachability");
        }
        Ok(())
    }

    fn scan_func_ops(
        &mut self,
        func: &Func,
        types: &TypeTable,
        interns: &Interns,
    ) -> Result<(), &'static str> {
        let mut assert_lang_fns: BTreeSet<&'static str> = BTreeSet::new();
        for block in &func.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::Call {
                        callee,
                        args,
                        semantic,
                        ..
                    } => {
                        if let CallSemantic::Host(payload) = semantic {
                            for (_, helper) in payload.helpers() {
                                if let Some(s) = interns.str(helper.link_name) {
                                    self.enqueue_str(s);
                                }
                            }
                            self.enqueue_call_arg_callables(func, types, interns, args, true);
                        } else {
                            // Any call (intercepted `StandardOperation`, Phase-C specialized
                            // `Ordinary` stdlib call like `core::str::trim_matches(pred)`, or
                            // declined/inlined callee) may emit direct calls to `FnDef`/`Closure`
                            // operands passed in `args`. Always enqueue them so they stay in
                            // `plan.reachable` (never replaced with unreachable fallback traps)
                            // and are audited for `[u16]` safety.
                            self.enqueue_call_arg_callables(func, types, interns, args, false);
                        }
                        if let CallSemantic::Standard(std_op) = semantic {
                            let str_from_utf16_enabled =
                                self.heap.native_string_enabled() && !self.fat_str;
                            if Self::is_strong_utf16_str_profitability_op(
                                *std_op,
                                args,
                                func,
                                types,
                                str_from_utf16_enabled,
                            ) {
                                self.win_signal.upgrade(Utf16WinSignal::Strong);
                            } else if Self::is_encode_utf16_profitability_op(*std_op) {
                                self.win_signal.upgrade(Utf16WinSignal::EncodeOnly);
                            }
                            let vec_call_native = if std_op.is_native_vec()
                                || *std_op == StandardOperation::VecAsSlice
                            {
                                let vty = op
                                    .result
                                    .and_then(|r| func.ty(r))
                                    .filter(|&t| crate::analysis::heap::is_global_vec_ty(types, t))
                                    .or_else(|| {
                                        args.first().and_then(|&a| func.ty(a)).map(|t| {
                                            value::pointee_of(types, types.peeled(t)).unwrap_or(t)
                                        })
                                    });
                                vty.map_or(self.heap.native_vec_enabled(), |vt| {
                                    self.heap.is_native_vec_ty(types, vt)
                                })
                            } else {
                                false
                            };
                            let u16_vec_cap_intercepted = *std_op == StandardOperation::VecCapacity
                                && args
                                    .first()
                                    .is_some_and(|&a| is_u16_vec_ref_ty(types, func.values[a].ty));
                            if is_utf16_str_intercepted_call(
                                *std_op,
                                args,
                                op.result,
                                func,
                                types,
                                str_from_utf16_enabled,
                            ) || is_utf16_str_encode_utf16_intercepted(
                                *std_op, args, op.result, func, types, interns,
                            ) || u16_vec_cap_intercepted
                                || vec_call_native
                                || (self.heap.native_string_enabled() && std_op.is_native_string())
                                || (self.heap.has_typed_heap() && std_op.is_typed_heap())
                            {
                                continue;
                            }
                        }
                        match callee {
                            RCallee::Direct { link_name, .. } => {
                                if let Some(s) = interns.str(*link_name) {
                                    self.enqueue_str(s);
                                }
                            }
                            RCallee::Foreign { symbol, .. } => {
                                if let Some(s) = interns.str(*symbol) {
                                    self.enqueue_str(s);
                                }
                            }
                            RCallee::Indirect { .. }
                            | RCallee::Virtual { .. }
                            | RCallee::Runtime { .. }
                            | RCallee::Nop => {}
                        }
                    }
                    OpKind::NativeMap(m) => {
                        if is_u16_shared_slice_ref(types, m.meta.key_ty)
                            || is_u16_vec_ty(types, m.meta.key_ty)
                        {
                            self.win_signal.upgrade(Utf16WinSignal::Strong);
                        }
                    }
                    OpKind::NativeRc(rc) => self.scan_native_rc_op(func, types, interns, rc)?,
                    OpKind::NativeVec(nv) => self.scan_native_vec_op(func, types, interns, nv)?,
                    OpKind::SoaVec(soa) => self.scan_soa_vec_op(func, types, interns, soa)?,
                    OpKind::Drop { glue, .. } => {
                        if let DropGlue::Direct(target) = glue {
                            if let Some(s) = interns.str(target.link_name) {
                                self.enqueue_str(s);
                            }
                        }
                    }
                    OpKind::Assert { msg, .. } => {
                        let lang_fn = crate::lower::js::emit::panic_function(msg);
                        if !self.enqueued_assert_lang_fns.contains(lang_fn) {
                            assert_lang_fns.insert(lang_fn);
                        }
                    }
                    OpKind::Intrinsic {
                        name: intr_id,
                        fallback,
                        args,
                        ..
                    } => {
                        let intr_name = interns.str(*intr_id);
                        if intr_name == Some("const_eval_select") {
                            if let Some(&rt_arg) = args.get(2) {
                                let ty = func.values[rt_arg].ty;
                                if let Some(TypeKind::FnDef {
                                    instance: Some(d), ..
                                }) = types.get(types.peeled(ty)).map(|d| &d.kind)
                                {
                                    if let Some(s) = interns.str(d.link_name) {
                                        self.enqueue_str(s);
                                    }
                                }
                            }
                        }
                        if !intr_name.is_some_and(intrinsic_never_uses_fallback) {
                            if let Some(d) = fallback {
                                if let Some(s) = interns.str(d.link_name) {
                                    self.enqueue_str(s);
                                }
                            }
                        }
                    }
                    OpKind::Cast { kind, from, to, .. } => {
                        if let Some(TypeKind::FnDef {
                            instance: Some(d), ..
                        }) = types.get(types.peeled(*from)).map(|d| &d.kind)
                        {
                            if let Some(s) = interns.str(d.link_name) {
                                self.enqueue_str(s);
                            }
                        } else if let Some(TypeKind::Closure {
                            fn_pointer_shim, ..
                        }) = types.get(types.peeled(*from)).map(|d| &d.kind)
                        {
                            if let Some(shim) = fn_pointer_shim {
                                if let Some(s) = interns.str(shim.link_name) {
                                    self.enqueue_str(s);
                                }
                            } else if matches!(
                                types.get(types.peeled(*to)).map(|d| &d.kind),
                                Some(TypeKind::FnPtr { .. })
                            ) {
                                return Err("closure-to-fnptr coercion without fn_pointer_shim");
                            }
                        }
                        if *kind == CastKind::PointerCoercion {
                            let mut vt_refs: BTreeSet<&str> = BTreeSet::new();
                            collect_unsize_vtables_with(
                                types,
                                *from,
                                *to,
                                &mut |concrete, principal| {
                                    self.vtable_map
                                        .get(&(concrete, principal))
                                        .map(|n| n.as_str())
                                },
                                &mut vt_refs,
                                0,
                            );
                            for vt_name in vt_refs {
                                self.enqueue_str(vt_name);
                            }
                        }
                    }
                    OpKind::Const(tree) => {
                        let mut syms = Vec::new();
                        visit_const_globals(tree, interns, &mut |s| syms.push(s.to_owned()));
                        for s in syms {
                            self.enqueue_str(&s);
                        }
                    }
                    OpKind::VtableEq { vtable, .. } => {
                        if let Some(s) = interns.str(*vtable) {
                            self.enqueue_str(s);
                        }
                    }
                    OpKind::Host { payload, args } => {
                        for (_, helper) in payload.helpers() {
                            if let Some(s) = interns.str(helper.link_name) {
                                self.enqueue_str(s);
                            }
                        }
                        self.enqueue_call_arg_callables(func, types, interns, args, true);
                    }
                    // Pure value, place, cell, memory, arithmetic, and spill ops carry no symbol,
                    // vtable, or item references.
                    OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Aggregate { .. }
                    | OpKind::Repeat { .. }
                    | OpKind::Field { .. }
                    | OpKind::SetField { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::CellAlloc(_)
                    | OpKind::CellLoad(_)
                    | OpKind::CellStore { .. }
                    | OpKind::BorrowView { .. }
                    | OpKind::RawView { .. }
                    | OpKind::SliceView { .. }
                    | OpKind::Deref(_)
                    | OpKind::StoreThrough { .. }
                    | OpKind::Binary { .. }
                    | OpKind::Unary { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. } => {}
                }
            }
        }
        if !assert_lang_fns.is_empty() {
            self.enqueued_assert_lang_fns
                .extend(assert_lang_fns.iter().copied());
            for ln in self.live {
                if assert_lang_fns
                    .iter()
                    .any(|&lang_fn| crate::lower::js::emit::names_lang_fn(ln.as_str(), lang_fn))
                    && self.visited.insert(ln.clone())
                {
                    self.queue.push_back(ln.clone());
                }
            }
        }
        Ok(())
    }

    fn visit_func(
        &mut self,
        name: &JsName,
        item: &LinkItem,
        func: &Func,
        interns: &Interns,
    ) -> Result<bool, &'static str> {
        let types = &interns.types;
        // Every reachable `Rc<[u16]>` / `Arc<[u16]>` MUST be committed to `rcfree`.
        for val in &func.values {
            if is_u16_rc_slice_ty(types, val.ty)
                && !self.repr.committed_rcfree_types.contains(&val.ty)
            {
                return Err("Rc<[u16]>/Arc<[u16]> not committed to rcfree");
            }
        }
        for cell in &func.cells {
            if is_u16_rc_slice_ty(types, cell.ty)
                && !self.repr.committed_rcfree_types.contains(&cell.ty)
            {
                return Err("Rc<[u16]>/Arc<[u16]> cell not committed to rcfree");
            }
        }

        // Run per-function chain and legality check.
        let chains = analyze_func_utf16_chains_with_native_string(
            func,
            types,
            interns,
            self.heap.native_string_enabled() && !self.fat_str,
        );
        if let Some(reason) = chains.illegal_reason {
            if debug_enabled() {
                if let Some(detail) = &chains.illegal_detail {
                    eprintln!(
                        "[utf16_str] rejected in {}: {reason} ({detail})",
                        name.as_str()
                    );
                } else {
                    eprintln!("[utf16_str] rejected in {}: {reason}", name.as_str());
                }
                self.rejected_any = true;
            } else {
                return Ok(false);
            }
        }

        if !self.has_unpromoted_loop_push {
            let block_count = func.blocks.len();
            let mut succs: Vec<Vec<usize>> = vec![Vec::new(); block_count];
            for (bi, block) in func.blocks.iter().enumerate() {
                block.term.for_each_target(|t| {
                    let dst = t.block.0 as usize;
                    if dst < block_count && !succs[bi].contains(&dst) {
                        succs[bi].push(dst);
                    }
                });
            }
            let sccs =
                crate::analysis::graph::tarjan_scc(block_count, |bi| succs[bi].iter().copied());
            'scan_scc: for scc in &sccs {
                let is_cyclic =
                    scc.len() > 1 || scc.first().is_some_and(|&node| succs[node].contains(&node));
                if !is_cyclic {
                    continue;
                }
                let has_unpromoted_push = scc.iter().any(|&bi| {
                    let blk = RBlockId(bi as u32);
                    func.blocks[blk].all_ops().enumerate().any(|(oi, op)| {
                        let vec_ref = if let OpKind::Call {
                            semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
                            args,
                            ..
                        } = &op.kind
                        {
                            args.first().copied()
                        } else if let OpKind::NativeVec(nv) = &op.kind {
                            if let NativeVecAction::Push { vec, .. } = nv.action {
                                Some(vec)
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        vec_ref.is_some_and(|vec_ref| {
                            is_u16_vec_ref_ty(types, func.values[vec_ref].ty)
                                && !chains.typed_array_u16_values.contains(&vec_ref)
                                && !chains.push_saves.contains_key(&(blk, oi as u32))
                        })
                    })
                });
                if has_unpromoted_push
                    && !scc_is_utf16_text_transform_loop(func, types, interns, scc)
                {
                    self.has_unpromoted_loop_push = true;
                    break 'scan_scc;
                }
            }
        }

        // Boundary marshal/codec stubs are replaced wholesale in Phase C using `item.refs`.
        if matches!(
            item.jir.semantic(),
            Some(
                BodySemantic::JsExportOut
                    | BodySemantic::JsMarshalToJs
                    | BodySemantic::JsMarshalFromJs
                    | BodySemantic::JsCodecToJs
                    | BodySemantic::JsCodecFromJs
            )
        ) {
            for r in &item.refs {
                self.enqueue_str(r.as_str());
            }
        }

        self.scan_func_ops(func, types, interns)?;
        Ok(true)
    }

    fn run(mut self) -> Utf16StrPlan {
        let seeds = match self.check_preconditions() {
            Ok(seeds) => seeds,
            Err(reason) => return Self::reject(reason),
        };
        self.init_indices();
        for seed in seeds {
            if self.visited.insert(seed.clone()) {
                self.queue.push_back(seed);
            }
        }

        // Walk reachable functions, skipping `repr.bodies` (while following their JS refs) and
        // unconditionally intercepted call edges.
        while let Some(name) = self.queue.pop_front() {
            let Some(item) = self.table.get(&name) else {
                continue;
            };
            if let Some(body) = self.repr.bodies.get(&name) {
                if let (Some(sig), Some(interns)) = (item.jir.fn_signature(), item.jir.interns()) {
                    if fn_sig_uses_u16_key_collection(&interns.types, sig, self.repr) {
                        self.win_signal.upgrade(Utf16WinSignal::Strong);
                    }
                }
                for ident in crate::analysis::reach::native_body_idents(body) {
                    self.enqueue_str(ident.as_str());
                }
                continue;
            }
            if let (Some(BodySemantic::DropGlue { ty, .. }), Some(interns)) =
                (item.jir.semantic(), item.jir.interns())
            {
                if is_u16_box_slice_ty(&interns.types, ty)
                    || is_u16_vec_ty(&interns.types, ty)
                    || is_u16_rc_slice_ty(&interns.types, ty)
                    || is_u16_vec_into_iter_ty(&interns.types, interns, ty)
                {
                    self.noop_u16_drops.insert(name);
                    continue;
                }
            }
            if let Some(Body::Static(s)) = item.jir.body() {
                if let Some(interns) = item.jir.interns() {
                    let mut syms = Vec::new();
                    visit_const_globals(&s.init, interns, &mut |sym| syms.push(sym.to_owned()));
                    for sym in syms {
                        self.enqueue_str(&sym);
                    }
                }
                continue;
            }
            if let Some(Body::Vtable(vt)) = item.jir.body() {
                if let Some(interns) = item.jir.interns() {
                    if let Err(reason) = self.visit_vtable(vt, interns) {
                        return Self::reject(reason);
                    }
                }
                continue;
            }
            let Some(res) = self.funcs.get(&name) else {
                continue;
            };
            let Ok(func_ref) = res else {
                // Declined function: fail closed if its signature mentions a [u16] container.
                if let (Some(sig), Some(interns)) = (item.jir.fn_signature(), item.jir.interns()) {
                    if sig
                        .arguments
                        .iter()
                        .copied()
                        .chain(std::iter::once(sig.result))
                        .any(|ty| {
                            ty_contains_u16_container_with_repr(&interns.types, ty, self.repr)
                                || ty_contains_encode_utf16_with_repr(
                                    &interns.types,
                                    interns,
                                    ty,
                                    self.repr,
                                )
                        })
                    {
                        return Self::reject("declined function touches [u16] container");
                    }
                }
                continue;
            };
            let Some(interns) = item.jir.interns() else {
                continue;
            };
            match self.visit_func(&name, item, func_ref.borrow(), interns) {
                Ok(true) => {}
                Ok(false) => return Utf16StrPlan::default(),
                Err(reason) => return Self::reject(reason),
            }
        }

        if self.rejected_any {
            return Utf16StrPlan::default();
        }
        match self.win_signal {
            Utf16WinSignal::None => {
                return Self::reject(
                    "no UTF-16 text bridge, U16 map key, or U16 clone/extend rope profitability signal",
                );
            }
            Utf16WinSignal::EncodeOnly if self.has_unpromoted_loop_push => {
                return Self::reject(
                    "escaping loop-pushed Vec<u16> without strong Utf16Str map/rope/from_utf16 win",
                );
            }
            Utf16WinSignal::EncodeOnly | Utf16WinSignal::Strong => {}
        }
        if debug_enabled() {
            eprintln!(
                "[utf16_str] ENABLED! (reachable={} items, noop_u16_drops={})",
                self.visited.len(),
                self.noop_u16_drops.len()
            );
        }
        Utf16StrPlan {
            enabled: true,
            reachable: self.visited,
            noop_u16_drops: self.noop_u16_drops,
        }
    }
}

/// Computes the whole-program [`Utf16StrPlan`] right before `host_str_region`.
pub fn compute_utf16_str_plan<F: Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    repr: &ReprOutcome,
    live: &BTreeSet<JsName>,
    heap: &HeapPlan,
    fat_str: bool,
    opts: &Opts,
) -> Utf16StrPlan {
    Utf16StrPlanner {
        table,
        funcs,
        repr,
        live,
        heap,
        fat_str,
        opts,
        vtable_map: BTreeMap::new(),
        item_id_to_name: BTreeMap::new(),
        drop_glue_by_ty: BTreeMap::new(),
        visited: BTreeSet::new(),
        queue: VecDeque::new(),
        enqueued_assert_lang_fns: BTreeSet::new(),
        win_signal: Utf16WinSignal::None,
        has_unpromoted_loop_push: false,
        rejected_any: false,
        noop_u16_drops: BTreeSet::new(),
    }
    .run()
}

/// Collects all `[u16]` slice carrier `TypeId`s (`&[u16]`, `&mut [u16]`, `Box<[u16]>`, `Rc<[u16]>`,
/// `Arc<[u16]>`) across `items` into `out` so Phase B2 `abi_flat` keeps them as 1-lane opaque
/// JS string values instead of expanding them into 3-lane `(buf, off, len)` slice triples.
pub fn collect_abi_opaque_types<'a>(
    items: impl Iterator<Item = &'a LinkItem>,
    out: &mut BTreeSet<TypeId>,
) {
    let mut seen_tables: BTreeSet<TypeTableKey<'a>> = BTreeSet::new();
    for item in items {
        let Some(interns) = item.jir.interns() else {
            continue;
        };
        if !seen_tables.insert(TypeTableKey::of(&interns.types)) {
            continue;
        }
        for ty in interns.types.ids() {
            if is_utf16_str_slice_carrier(&interns.types, ty)
                || is_u16_mut_slice_ref(&interns.types, ty)
                || is_encode_utf16_struct_ty(&interns.types, interns, ty)
            {
                out.insert(ty);
            }
        }
    }
}

/// Collects all `core::str::iter::EncodeUtf16<'_>` `TypeId`s across `items` into `out` so Phase B2
/// `abi_flat` keeps `EncodeUtf16` opaque (never flattening `str::encode_utf16`'s return value)
/// whenever `HostUtf16` or local `EncodeUtf16` interception applies, even when whole-program
/// `Utf16StrPlan` declined.
pub fn collect_encode_utf16_abi_opaque_types<'a>(
    items: impl Iterator<Item = &'a LinkItem>,
    out: &mut BTreeSet<TypeId>,
) {
    let mut seen_tables: BTreeSet<TypeTableKey<'a>> = BTreeSet::new();
    for item in items {
        let Some(interns) = item.jir.interns() else {
            continue;
        };
        if !seen_tables.insert(TypeTableKey::of(&interns.types)) {
            continue;
        }
        for ty in interns.types.ids() {
            if is_encode_utf16_struct_ty(&interns.types, interns, ty) {
                out.insert(ty);
            }
        }
    }
}

fn visit_const_globals(tree: &ConstTree, interns: &Interns, emit: &mut impl FnMut(&str)) {
    let mut stack = vec![tree];
    while let Some(cur) = stack.pop() {
        match cur {
            ConstTree::Global { target, .. } => {
                if let Some(link_name) = target.link_name() {
                    if let Some(s) = interns.str(link_name) {
                        emit(s);
                    }
                }
            }
            ConstTree::StaticField { target, .. } | ConstTree::StaticSlice { target, .. } => {
                if let Some(s) = interns.str(target.link_name) {
                    emit(s);
                }
            }
            ConstTree::Aggregate(xs)
            | ConstTree::Slice(xs)
            | ConstTree::Variant { fields: xs, .. }
            | ConstTree::ConstSlot { elements: xs, .. } => {
                stack.extend(xs.iter());
            }
            ConstTree::Reference(inner) => stack.push(inner),
            ConstTree::Dyn { data, vtable, .. } => {
                stack.push(data);
                if let Some(s) = interns.str(*vtable) {
                    emit(s);
                }
            }
            ConstTree::Unit
            | ConstTree::Scalar { .. }
            | ConstTree::Str(_)
            | ConstTree::Address(_)
            | ConstTree::SliceAddress { .. } => {}
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum LocalSlotRoot {
    Cell(CellId),
    Value(ValueId),
}

struct LocalStore {
    blk: RBlockId,
    val: ValueId,
    root: LocalSlotRoot,
    path: Vec<u32>,
}

#[derive(Default)]
struct CollectSites {
    len_call: Option<(RBlockId, ValueId)>,
    char_call: Option<(RBlockId, ValueId, ValueId)>,
    vec_init: Option<(RBlockId, ValueId)>,
    push_call: Option<(RBlockId, ValueId, ValueId)>,
}

struct ResolvedCollectSites {
    len_bb: RBlockId,
    len_val: ValueId,
    char_bb: RBlockId,
    idx_arg: ValueId,
    ch_val: ValueId,
    vec_bb: RBlockId,
    vec_init_val: ValueId,
    push_bb: RBlockId,
    push_vec_ref: ValueId,
    push_elem: ValueId,
}

struct InductionInfo {
    idx_val: ValueId,
    hdr_bb: RBlockId,
    back_edge_check_param: Option<usize>,
    slot_init_root: Option<LocalSlotRoot>,
}

/// Checked acyclic entry DAG from `RBlockId(0)` converging into the loop header `hdr_bb`.
///
/// Privately constructible only by [`HostCodeUnitsCollectorAudit::verify_entry_region`], ensuring
/// no cycles, no early returns/traps/invokes, mandatory dominance of `len_bb`/`vec_bb`, bounded
/// capacity/reserve arguments, and entry-confined loop-counter initialization.
struct VerifiedEntryRegion {
    blocks: BTreeSet<RBlockId>,
}

/// One reverse-order field/variant projection step used when tracing bounded capacity expressions.
#[derive(Clone, Copy, Eq, PartialEq, Ord, PartialOrd)]
struct CapFieldStep {
    variant: Option<u32>,
    field: u32,
}

type CapTraceKey = (ValueId, Vec<CapFieldStep>);

/// Stateful fail-closed verifier for pure `fn(JsValue) -> Vec<u16, Global>` loops collecting
/// `0..text.length` via `#[js(get = "length")]` and `#[js(method = "charCodeAt")]`.
struct HostCodeUnitsCollectorAudit<'a> {
    func: &'a Func,
    table: &'a TypeTable,
    interns: &'a Interns,
    p0: ValueId,
    def_site: Vec<Option<(RBlockId, usize)>>,
    param_block: Vec<Option<RBlockId>>,
    param_incoming: BTreeMap<ValueId, Vec<(RBlockId, ValueId)>>,
    cell_stores: BTreeMap<CellId, Vec<ValueId>>,
    mut_borrowed_cells: BTreeSet<CellId>,
    local_stores: Vec<LocalStore>,
    mutated_slots: BTreeSet<(LocalSlotRoot, Vec<u32>)>,
}

impl<'a> HostCodeUnitsCollectorAudit<'a> {
    fn new(func: &'a Func, table: &'a TypeTable, interns: &'a Interns) -> Option<Self> {
        use mires_object::jir::types::BoundaryKind;

        if func.blocks.is_empty()
            || func.blocks[RBlockId(0)].params.len() != 1
            || func.sig.arguments.len() != 1
            || !is_u16_vec_ty(table, func.sig.result)
        {
            return None;
        }
        let p0 = func.blocks[RBlockId(0)].params[0];
        let p0_ty = func.values[p0].ty;
        let is_host_kind =
            |k: BoundaryKind| matches!(k, BoundaryKind::HostAny | BoundaryKind::JsString);
        let is_host_param = table
            .get(p0_ty)
            .is_some_and(|d| is_host_kind(d.boundary_kind()))
            || table
                .get(table.peeled(p0_ty))
                .is_some_and(|d| is_host_kind(d.boundary_kind()));
        if !is_host_param {
            return None;
        }

        // Index defining sites for op-defined SSA values and owning blocks for block parameters.
        let mut def_site: Vec<Option<(RBlockId, usize)>> = vec![None; func.values.len()];
        let mut param_block: Vec<Option<RBlockId>> = vec![None; func.values.len()];
        for (bi, block) in func.blocks.iter().enumerate() {
            let blk = RBlockId(bi as u32);
            for &param in &block.params {
                param_block[param.0 as usize] = Some(blk);
            }
            for (oi, op) in block.all_ops().enumerate() {
                if let Some(res) = op.result {
                    def_site[res.0 as usize] = Some((blk, oi));
                }
            }
        }

        // Build incoming-edge maps for every block parameter.
        let mut param_incoming: BTreeMap<ValueId, Vec<(RBlockId, ValueId)>> = BTreeMap::new();
        for (bi, block) in func.blocks.iter().enumerate() {
            let src_bb = RBlockId(bi as u32);
            block.term.for_each_target(|t| {
                let Some(dst_blk) = func.blocks.get(t.block) else {
                    return;
                };
                for (&param, &arg) in dst_blk.params.iter().zip(t.args.iter()) {
                    param_incoming.entry(param).or_default().push((src_bb, arg));
                }
            });
        }

        // Collect all `CellStore`s per `CellId` and note cells mutably borrowed (excluding `Vec<u16>`).
        let mut cell_stores: BTreeMap<CellId, Vec<ValueId>> = BTreeMap::new();
        let mut mut_borrowed_cells: BTreeSet<CellId> = BTreeSet::new();
        for block in &func.blocks {
            for op in block.all_ops() {
                if let OpKind::CellStore { cell, v } = &op.kind {
                    cell_stores.entry(*cell).or_default().push(*v);
                } else if let OpKind::BorrowView {
                    root: Root::Cell(c),
                    mutable: true,
                    ..
                } = &op.kind
                {
                    if !is_u16_vec_ty(table, func.cells[*c].ty) {
                        mut_borrowed_cells.insert(*c);
                    }
                }
            }
        }

        let mut audit = Self {
            func,
            table,
            interns,
            p0,
            def_site,
            param_block,
            param_incoming,
            cell_stores,
            mut_borrowed_cells,
            local_stores: Vec::new(),
            mutated_slots: BTreeSet::new(),
        };

        // Pass 1: Collect all `StoreThrough` ops first so `mutated_slots` is known for alias tracing.
        for (bi, block) in func.blocks.iter().enumerate() {
            let blk = RBlockId(bi as u32);
            for op in block.all_ops() {
                if let OpKind::StoreThrough { ptr, v } = &op.kind {
                    let (root, path) = audit.resolve_local_slot(*ptr)?;
                    audit.mutated_slots.insert((root, path.clone()));
                    audit.local_stores.push(LocalStore {
                        blk,
                        val: *v,
                        root,
                        path,
                    });
                }
            }
        }

        Some(audit)
    }

    /// Resolves a pointer to `(LocalSlotRoot, field_path)` when it borrows a local cell or local
    /// SSA value (never `p0`). Stops at the outermost mutated container (`ValueId` or `CellId`).
    fn resolve_local_slot(&self, mut ptr: ValueId) -> Option<(LocalSlotRoot, Vec<u32>)> {
        let mut fields_rev = Vec::new();
        for _ in 0..12 {
            let Some((b, o)) = self.def_site.get(ptr.0 as usize).copied().flatten() else {
                if ptr == self.p0 {
                    return None;
                }
                fields_rev.reverse();
                return Some((LocalSlotRoot::Value(ptr), fields_rev));
            };
            let op = self.func.blocks[b].all_ops().nth(o)?;
            if let OpKind::Copy(s) | OpKind::Move(s) = &op.kind {
                ptr = *s;
            } else if let OpKind::BorrowView { root, path, .. }
            | OpKind::RawView { root, path, .. } = &op.kind
            {
                for step in path.iter().rev() {
                    match step {
                        Proj::Deref => {}
                        Proj::Field { field, .. } => fields_rev.push(*field),
                        Proj::Index(_)
                        | Proj::ConstantIndex { .. }
                        | Proj::Subslice { .. }
                        | Proj::Downcast { .. } => return None,
                    }
                }
                match root {
                    Root::Cell(c) => {
                        fields_rev.reverse();
                        return Some((LocalSlotRoot::Cell(*c), fields_rev));
                    }
                    Root::Value(s) => ptr = *s,
                }
            } else {
                fields_rev.reverse();
                return Some((LocalSlotRoot::Value(ptr), fields_rev));
            }
        }
        None
    }

    /// Unified backward path-sensitive value tracer: checks whether `v` (followed by optional
    /// nested field projections `fields_rev`, deepest last) unconditionally evaluates to a value
    /// matching `pred` (never crossing any slot in `mutated_slots` when `respect_mutated` is true).
    fn traces_to(
        &self,
        v: ValueId,
        fields_rev: &[u32],
        pred: &dyn Fn(ValueId) -> bool,
        respect_mutated: bool,
        visiting: &mut BTreeSet<(ValueId, Vec<u32>)>,
        depth: u32,
    ) -> bool {
        if depth >= 32 {
            return false;
        }
        if fields_rev.is_empty() && pred(v) {
            return true;
        }
        if respect_mutated {
            let mut fwd_path = fields_rev.to_vec();
            fwd_path.reverse();
            if self.mutated_slots.iter().any(|(sr, sp)| {
                *sr == LocalSlotRoot::Value(v) && (sp == &fwd_path || fwd_path.starts_with(sp))
            }) {
                return false;
            }
        }
        let key = (v, fields_rev.to_vec());
        if !visiting.insert(key.clone()) {
            return false;
        }
        let ok = match self.def_site.get(v.0 as usize).copied().flatten() {
            None => {
                if let Some(edges) = self.param_incoming.get(&v) {
                    !edges.is_empty()
                        && edges.iter().any(|&(_, a)| a != v)
                        && edges.iter().all(|&(_, a)| {
                            a == v
                                || self.traces_to(
                                    a,
                                    fields_rev,
                                    pred,
                                    respect_mutated,
                                    visiting,
                                    depth + 1,
                                )
                        })
                } else {
                    false
                }
            }
            Some((blk, oi)) => {
                let op = self.func.blocks[blk].all_ops().nth(oi).unwrap();
                match &op.kind {
                    OpKind::Copy(s) | OpKind::Move(s) | OpKind::Cast { v: s, .. } => {
                        self.traces_to(*s, fields_rev, pred, respect_mutated, visiting, depth + 1)
                    }
                    OpKind::Deref(ptr) => {
                        self.traces_to(*ptr, fields_rev, pred, respect_mutated, visiting, depth + 1)
                    }
                    OpKind::Field {
                        base,
                        variant,
                        field,
                    } => {
                        if variant.is_some() {
                            false
                        } else {
                            let mut next = fields_rev.to_vec();
                            next.push(*field);
                            self.traces_to(*base, &next, pred, respect_mutated, visiting, depth + 1)
                        }
                    }
                    OpKind::Aggregate {
                        variant,
                        active_field,
                        fields,
                        ..
                    } => {
                        if *variant != 0 || active_field.is_some() {
                            false
                        } else if let Some((&fidx, rest)) = fields_rev.split_last() {
                            fields.get(fidx as usize).is_some_and(|&fv| {
                                self.traces_to(fv, rest, pred, respect_mutated, visiting, depth + 1)
                            })
                        } else {
                            false
                        }
                    }
                    OpKind::CellLoad(c) => {
                        !self.mut_borrowed_cells.contains(c)
                            && self.cell_stores.get(c).is_some_and(|vals| {
                                !vals.is_empty()
                                    && vals.iter().all(|&sv| {
                                        self.traces_to(
                                            sv,
                                            fields_rev,
                                            pred,
                                            respect_mutated,
                                            visiting,
                                            depth + 1,
                                        )
                                    })
                            })
                    }
                    OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                        let mut next = fields_rev.to_vec();
                        let mut path_ok = true;
                        for step in path.iter().rev() {
                            match step {
                                Proj::Deref => {}
                                Proj::Field { field, .. } => next.push(*field),
                                Proj::Index(_)
                                | Proj::ConstantIndex { .. }
                                | Proj::Subslice { .. }
                                | Proj::Downcast { .. } => {
                                    path_ok = false;
                                    break;
                                }
                            }
                        }
                        if !path_ok {
                            false
                        } else {
                            match root {
                                Root::Value(s) => self.traces_to(
                                    *s,
                                    &next,
                                    pred,
                                    respect_mutated,
                                    visiting,
                                    depth + 1,
                                ),
                                Root::Cell(c) => {
                                    !self.mut_borrowed_cells.contains(c)
                                        && self.cell_stores.get(c).is_some_and(|vals| {
                                            !vals.is_empty()
                                                && vals.iter().all(|&sv| {
                                                    self.traces_to(
                                                        sv,
                                                        &next,
                                                        pred,
                                                        respect_mutated,
                                                        visiting,
                                                        depth + 1,
                                                    )
                                                })
                                        })
                                }
                            }
                        }
                    }
                    // Fail closed: any other op does not transparently alias a tracked value.
                    OpKind::Const(_)
                    | OpKind::Repeat { .. }
                    | OpKind::SetField { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::CellAlloc(_)
                    | OpKind::CellStore { .. }
                    | OpKind::SliceView { .. }
                    | OpKind::StoreThrough { .. }
                    | OpKind::Binary { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Call { .. }
                    | OpKind::Intrinsic { .. }
                    | OpKind::Host { .. }
                    | OpKind::Drop { .. }
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::NativeRc(_)
                    | OpKind::NativeVec(_)
                    | OpKind::SoaVec(_)
                    | OpKind::VtableEq { .. } => false,
                }
            }
        };
        visiting.remove(&key);
        ok
    }

    fn value_traces_to(&self, v: ValueId, pred: &dyn Fn(ValueId) -> bool) -> bool {
        let mut visiting = BTreeSet::new();
        self.traces_to(v, &[], pred, true, &mut visiting, 0)
    }

    fn is_p0(&self, v: ValueId) -> bool {
        let p0 = self.p0;
        self.value_traces_to(v, &|x| x == p0)
    }

    fn decode_extern(
        &self,
        payload: &mires_object::jir::semantic::HostPayload,
    ) -> Option<crate::descriptor::Descriptor> {
        let mires_object::jir::semantic::HostPayload::Extern(bytes_id) = payload else {
            return None;
        };
        let bytes = self.interns.bytes(*bytes_id)?;
        let text = std::str::from_utf8(bytes).ok()?;
        crate::descriptor::Descriptor::decode(text).ok()
    }

    fn peel_cm(&self, mut v: ValueId) -> ValueId {
        for _ in 0..8 {
            let Some((b, o)) = self.def_site[v.0 as usize] else {
                break;
            };
            if let OpKind::Copy(s) | OpKind::Move(s) =
                &self.func.blocks[b].all_ops().nth(o).unwrap().kind
            {
                v = *s;
            } else {
                break;
            }
        }
        v
    }

    fn is_const_u(&self, v: ValueId, expected: u128) -> bool {
        let v = self.peel_cm(v);
        let Some((b, o)) = self.def_site[v.0 as usize] else {
            return false;
        };
        matches!(
            &self.func.blocks[b].all_ops().nth(o).unwrap().kind,
            OpKind::Const(ConstTree::Scalar { bits, .. }) if *bits == expected
        )
    }

    fn is_val_plus_one(&self, v: ValueId, base_idx: ValueId) -> bool {
        let v = self.peel_cm(v);
        let Some((b, o)) = self.def_site[v.0 as usize] else {
            return false;
        };
        match &self.func.blocks[b].all_ops().nth(o).unwrap().kind {
            OpKind::Binary {
                op: BinaryOp::Add | BinaryOp::AddUnchecked,
                l,
                r,
                ..
            } => {
                (self.peel_cm(*l) == base_idx && self.is_const_u(*r, 1))
                    || (self.peel_cm(*r) == base_idx && self.is_const_u(*l, 1))
            }
            OpKind::Intrinsic { name, args, .. } => {
                self.interns.str(*name) == Some("unchecked_add")
                    && args.len() == 2
                    && ((self.peel_cm(args[0]) == base_idx && self.is_const_u(args[1], 1))
                        || (self.peel_cm(args[1]) == base_idx && self.is_const_u(args[0], 1)))
            }
            OpKind::Binary { .. }
            | OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Const(_)
            | OpKind::Aggregate { .. }
            | OpKind::Repeat { .. }
            | OpKind::Field { .. }
            | OpKind::SetField { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellLoad(_)
            | OpKind::CellStore { .. }
            | OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
            | OpKind::Deref(_)
            | OpKind::StoreThrough { .. }
            | OpKind::Unary { .. }
            | OpKind::Cast { .. }
            | OpKind::Call { .. }
            | OpKind::Host { .. }
            | OpKind::Drop { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_)
            | OpKind::VtableEq { .. } => false,
        }
    }

    /// Follows a straight-line chain of unconditional `Goto`s from `start` until reaching a
    /// non-`Goto` block or `stop_at`, returning all blocks visited in order.
    fn follow_goto_chain(
        &self,
        start: RBlockId,
        stop_at: Option<RBlockId>,
    ) -> Option<Vec<RBlockId>> {
        use mires_jir_ssa::repr::RTerm;

        let mut chain = Vec::new();
        let mut cur = start;
        for _ in 0..24 {
            if chain.contains(&cur) {
                return None;
            }
            chain.push(cur);
            match &self.func.blocks[cur].term {
                RTerm::Goto(t) => {
                    if stop_at == Some(t.block) {
                        return Some(chain);
                    }
                    cur = t.block;
                }
                RTerm::Switch { .. }
                | RTerm::Return(_)
                | RTerm::Unreachable
                | RTerm::Throw(_)
                | RTerm::Invoke { .. } => {
                    return if stop_at.is_none() { Some(chain) } else { None };
                }
            }
        }
        None
    }

    fn audit_host_call(
        &self,
        blk: RBlockId,
        result: Option<ValueId>,
        payload: &mires_object::jir::semantic::HostPayload,
        args: &[ValueId],
        sites: &mut CollectSites,
    ) -> bool {
        use crate::descriptor::{JsOp, ReturnKind};

        let Some(desc) = self.decode_extern(payload) else {
            return false;
        };
        if matches!(desc.op, JsOp::Get { .. })
            && desc.return_kind() == ReturnKind::Plain
            && !desc.is_variadic()
            && desc.acts_on_argument()
            && desc.segments() == ["length"]
            && args.len() == 1
            && self.is_p0(args[0])
        {
            let Some(res) = result else {
                return false;
            };
            if sites.len_call.is_some() {
                return false;
            }
            sites.len_call = Some((blk, res));
            true
        } else if matches!(desc.op, JsOp::Method { .. })
            && desc.return_kind() == ReturnKind::Plain
            && !desc.is_variadic()
            && desc.acts_on_argument()
            && desc.segments() == ["charCodeAt"]
            && args.len() == 2
            && self.is_p0(args[0])
        {
            let Some(res) = result else {
                return false;
            };
            if !is_u16_ty(self.table, self.func.values[res].ty) || sites.char_call.is_some() {
                return false;
            }
            sites.char_call = Some((blk, args[1], res));
            true
        } else {
            false
        }
    }

    fn audit_std_vec_op(
        &self,
        blk: RBlockId,
        op: &Op,
        std_op: StandardOperation,
        args: &[ValueId],
        sites: &mut CollectSites,
    ) -> bool {
        if matches!(
            std_op,
            StandardOperation::NativeVecNew | StandardOperation::NativeVecWithCapacity
        ) {
            let Some(res) = op.result else {
                return false;
            };
            if !is_u16_vec_ty(self.table, self.func.values[res].ty) || sites.vec_init.is_some() {
                return false;
            }
            sites.vec_init = Some((blk, res));
            true
        } else if matches!(
            std_op,
            StandardOperation::NativeVecReserve
                | StandardOperation::NativeVecReserveExact
                | StandardOperation::NativeVecTryReserve
                | StandardOperation::NativeVecTryReserveExact
                | StandardOperation::VecLen
                | StandardOperation::VecIsEmpty
        ) {
            args.first()
                .is_some_and(|&a| is_u16_vec_ref_ty(self.table, self.func.values[a].ty))
        } else if std_op == StandardOperation::NativeVecPush {
            let [v_ref, elem] = args else {
                return false;
            };
            if !is_u16_mut_vec_ref_ty(self.table, self.func.values[*v_ref].ty)
                || sites.push_call.is_some()
            {
                return false;
            }
            sites.push_call = Some((blk, *v_ref, *elem));
            true
        } else {
            false
        }
    }

    /// Pass 2: Audits every op in `func`, locating the single `length`, `charCodeAt`, `Vec` init,
    /// and `NativeVecPush`.
    fn audit_ops_and_locate_sites(&self) -> Option<ResolvedCollectSites> {
        let mut sites = CollectSites::default();
        for (bi, block) in self.func.blocks.iter().enumerate() {
            let blk = RBlockId(bi as u32);
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::Host { payload, args } => {
                        if !self.audit_host_call(blk, op.result, payload, args, &mut sites) {
                            return None;
                        }
                    }
                    OpKind::Call { semantic, args, .. } => match semantic {
                        CallSemantic::Host(payload) => {
                            if !self.audit_host_call(blk, op.result, payload, args, &mut sites) {
                                return None;
                            }
                        }
                        CallSemantic::Standard(std_op) => {
                            if !self.audit_std_vec_op(blk, op, *std_op, args, &mut sites) {
                                return None;
                            }
                        }
                        CallSemantic::Ordinary
                        | CallSemantic::GlobalAllocator
                        | CallSemantic::RawParts => return None,
                    },
                    OpKind::NativeVec(nv) => {
                        if nv.meta.storage != NativeVecStorage::Utf16Str {
                            return None;
                        }
                        let mut buf = [ValueId(0); 3];
                        let args = nv.action.args_buf(&mut buf);
                        if !self.audit_std_vec_op(blk, op, nv.action.std_op(), args, &mut sites) {
                            return None;
                        }
                    }
                    OpKind::SoaVec(_) => return None,
                    OpKind::Intrinsic { name, .. } => {
                        if !matches!(
                            self.interns.str(*name),
                            Some(
                                "unchecked_add"
                                    | "unchecked_sub"
                                    | "assume"
                                    | "likely"
                                    | "unlikely"
                                    | "black_box"
                            )
                        ) {
                            return None;
                        }
                    }
                    OpKind::StoreThrough { .. } => {}
                    // Fail closed on in-place aggregate mutations (`SetField`/`SetDiscriminant` are
                    // not tracked by `mutated_slots`), spills, assertions, and native map ops.
                    OpKind::SetField { .. }
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::Assert { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::NativeRc(_) => return None,
                    OpKind::Drop { glue, .. } => {
                        if !matches!(glue, DropGlue::None) {
                            return None;
                        }
                    }
                    OpKind::Const(tree) => {
                        if matches!(tree, ConstTree::Aggregate(_)) {
                            if let Some(res) = op.result {
                                if is_direct_u16_vec_ty(self.table, self.func.values[res].ty) {
                                    if sites.vec_init.is_some() {
                                        return None;
                                    }
                                    sites.vec_init = Some((blk, res));
                                }
                            }
                        }
                    }
                    // Pure value, local cell, place-view, read, arithmetic, cast, and vtable-eq ops
                    // have no external side effects.
                    OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Aggregate { .. }
                    | OpKind::Repeat { .. }
                    | OpKind::Field { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::CellAlloc(_)
                    | OpKind::CellLoad(_)
                    | OpKind::CellStore { .. }
                    | OpKind::BorrowView { .. }
                    | OpKind::RawView { .. }
                    | OpKind::SliceView { .. }
                    | OpKind::Deref(_)
                    | OpKind::Binary { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Cast { .. }
                    | OpKind::VtableEq { .. } => {}
                }
            }
        }

        let (
            Some((len_bb, len_val)),
            Some((char_bb, idx_arg, ch_val)),
            Some((vec_bb, vec_init_val)),
            Some((push_bb, push_vec_ref, push_elem)),
        ) = (
            sites.len_call,
            sites.char_call,
            sites.vec_init,
            sites.push_call,
        )
        else {
            return None;
        };

        // Pushed element must be the exact `charCodeAt` result, and receiver must alias `vec_init_val`.
        if self.peel_cm(push_elem) != ch_val
            || !self.value_traces_to(push_vec_ref, &|x| x == vec_init_val)
        {
            return None;
        }
        // No `StoreThrough` may overwrite `vec_init_val` directly.
        if self
            .local_stores
            .iter()
            .any(|s| s.root == LocalSlotRoot::Value(vec_init_val))
        {
            return None;
        }

        Some(ResolvedCollectSites {
            len_bb,
            len_val,
            char_bb,
            idx_arg,
            ch_val,
            vec_bb,
            vec_init_val,
            push_bb,
            push_vec_ref,
            push_elem,
        })
    }

    /// Determines loop header `hdr_bb` and verifies `0..len` induction:
    /// - Case A: SSA block parameter `idx_val` on `hdr_bb`, entering at `0` and looping back at `idx + 1`.
    /// - Case B: Local slot (`Range.start`) read in `hdr_bb` via `Deref(ptr)` / `CellLoad`,
    ///   initialized to `0`, and incremented `+ 1` by the unique `StoreThrough` on the body chain.
    fn verify_induction(&self, sites: &ResolvedCollectSites) -> Option<InductionInfo> {
        let idx_val = self.peel_cm(sites.idx_arg);
        if let Some((hdr_bb, idx_pos)) = self.func.blocks.iter().enumerate().find_map(|(bi, b)| {
            b.params
                .iter()
                .position(|&p| p == idx_val)
                .map(|pos| (RBlockId(bi as u32), pos))
        }) {
            if !self.local_stores.is_empty() || hdr_bb == RBlockId(0) || sites.len_bb == hdr_bb {
                return None;
            }
            let edges = self.param_incoming.get(&idx_val)?;
            let mut saw_zero = false;
            let mut saw_step = false;
            for &(_, arg) in edges {
                if self.is_const_u(arg, 0) {
                    saw_zero = true;
                } else if self.is_val_plus_one(arg, idx_val) {
                    saw_step = true;
                } else {
                    return None;
                }
            }
            if !saw_zero || !saw_step {
                return None;
            }
            return Some(InductionInfo {
                idx_val,
                hdr_bb,
                back_edge_check_param: Some(idx_pos),
                slot_init_root: None,
            });
        }

        let (idx_bb, idx_oi) = self.def_site[idx_val.0 as usize]?;
        let idx_slot = match &self.func.blocks[idx_bb].all_ops().nth(idx_oi).unwrap().kind {
            OpKind::Deref(p) => self.resolve_local_slot(*p),
            OpKind::CellLoad(c) => Some((LocalSlotRoot::Cell(*c), Vec::new())),
            OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Const(_)
            | OpKind::Aggregate { .. }
            | OpKind::Repeat { .. }
            | OpKind::Field { .. }
            | OpKind::SetField { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellStore { .. }
            | OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
            | OpKind::StoreThrough { .. }
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Cast { .. }
            | OpKind::Call { .. }
            | OpKind::Intrinsic { .. }
            | OpKind::Host { .. }
            | OpKind::Drop { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_)
            | OpKind::VtableEq { .. } => None,
        };
        let (idx_root, idx_path) = idx_slot?;

        // Initial value at `(idx_root, idx_path)` (ignoring the loop's own self-mutation) must be `0`.
        let mut fields_rev = idx_path.clone();
        fields_rev.reverse();
        let mut visiting = BTreeSet::new();
        let init_is_zero = match idx_root {
            LocalSlotRoot::Value(rv) => self.traces_to(
                rv,
                &fields_rev,
                &|x| self.is_const_u(x, 0),
                false,
                &mut visiting,
                0,
            ),
            LocalSlotRoot::Cell(c) => self.cell_stores.get(&c).is_some_and(|vals| {
                vals.len() == 1
                    && self.traces_to(
                        vals[0],
                        &fields_rev,
                        &|x| self.is_const_u(x, 0),
                        false,
                        &mut visiting,
                        0,
                    )
            }),
        };
        if !init_is_zero || idx_bb == RBlockId(0) || sites.len_bb == idx_bb {
            return None;
        }
        // There must be EXACTLY ONE `StoreThrough` in the whole function, writing `idx_val + 1`
        // back to `(idx_root, idx_path)`.
        if self.local_stores.len() != 1 {
            return None;
        }
        let store = &self.local_stores[0];
        if store.root != idx_root
            || store.path != idx_path
            || !self.is_val_plus_one(store.val, idx_val)
        {
            return None;
        }
        Some(InductionInfo {
            idx_val,
            hdr_bb: idx_bb,
            back_edge_check_param: None,
            slot_init_root: Some(idx_root),
        })
    }

    /// Verifies that `RBlockId(0)` reaches `ind.hdr_bb` via a finite acyclic entry DAG (allowing
    /// pure size-hint diamonds such as `Range::size_hint()` feeding `Vec::with_capacity` /
    /// `Vec::reserve`), with no early exits/traps/invokes, mandatory dominance of `len_bb` and
    /// `vec_bb`, bounded pre-allocation counts, and entry-confined loop-counter initialization.
    fn verify_entry_region(
        &self,
        sites: &ResolvedCollectSites,
        ind: &InductionInfo,
    ) -> Option<VerifiedEntryRegion> {
        use mires_jir_ssa::repr::RTerm;

        const MAX_ENTRY_BLOCKS: usize = 64;
        if ind.hdr_bb == RBlockId(0) {
            return None;
        }

        // 1. Collect all blocks reachable from `RBlockId(0)` without crossing `ind.hdr_bb`.
        let mut blocks = BTreeSet::new();
        let mut work = vec![RBlockId(0)];
        let mut saw_hdr = false;
        while let Some(bb) = work.pop() {
            if !blocks.insert(bb) {
                continue;
            }
            if blocks.len() > MAX_ENTRY_BLOCKS {
                return None;
            }
            let block = self.func.blocks.get(bb)?;
            let mut check_target =
                |t: &mires_jir_ssa::repr::BlockTarget| -> bool {
                    if t.block == ind.hdr_bb {
                        saw_hdr = true;
                        if let Some(idx_pos) = ind.back_edge_check_param {
                            if !t.args.get(idx_pos).is_some_and(|&a| {
                                self.value_traces_to(a, &|x| self.is_const_u(x, 0))
                            }) {
                                return false;
                            }
                        }
                    } else {
                        work.push(t.block);
                    }
                    true
                };
            match &block.term {
                RTerm::Goto(t) => {
                    if !check_target(t) {
                        return None;
                    }
                }
                RTerm::Switch { cases, default, .. } => {
                    for case in cases {
                        if !check_target(&case.target) {
                            return None;
                        }
                    }
                    if !check_target(default) {
                        return None;
                    }
                }
                RTerm::Return(_) | RTerm::Unreachable | RTerm::Throw(_) | RTerm::Invoke { .. } => {
                    return None;
                }
            }
        }
        if !saw_hdr || !self.entry_region_is_acyclic(&blocks) {
            return None;
        }

        // 2. `len_bb` and `vec_bb` must both lie inside the entry DAG and dominate `ind.hdr_bb`,
        //    and loop-body sites / stores must be disjoint from the entry DAG.
        if !blocks.contains(&sites.len_bb)
            || !blocks.contains(&sites.vec_bb)
            || blocks.contains(&sites.char_bb)
            || blocks.contains(&sites.push_bb)
            || self.local_stores.iter().any(|s| blocks.contains(&s.blk))
            || !self.entry_block_dominates_hdr(&blocks, sites.len_bb, ind.hdr_bb)
            || !self.entry_block_dominates_hdr(&blocks, sites.vec_bb, ind.hdr_bb)
        {
            return None;
        }

        // 3. Every `Vec::with_capacity` / `Vec::reserve*` in the entry DAG must target
        //    `vec_init_val` (for reserve) with a count provably bounded so no capacity-overflow
        //    panic can be bypassed by the fast path.
        if !self.verify_entry_capacities(&blocks, sites) {
            return None;
        }

        // 4. Case B: initial loop-counter slot/cell must be initialized strictly inside `blocks`
        //    along every path to `ind.hdr_bb` (supporting both op-defined values and entry block
        //    parameters whose incoming edges all stay within `blocks`).
        if let Some(idx_root) = ind.slot_init_root {
            if !self.verify_entry_slot_init(&blocks, idx_root, ind.hdr_bb) {
                return None;
            }
        }

        Some(VerifiedEntryRegion { blocks })
    }

    fn entry_region_is_acyclic(&self, blocks: &BTreeSet<RBlockId>) -> bool {
        let mut indeg: BTreeMap<RBlockId, usize> = blocks.iter().map(|&bb| (bb, 0)).collect();
        for &bb in blocks {
            self.func.blocks[bb].term.for_each_target(|t| {
                if let Some(d) = indeg.get_mut(&t.block) {
                    *d += 1;
                }
            });
        }
        let mut ready: Vec<RBlockId> = indeg
            .iter()
            .filter_map(|(&bb, &d)| (d == 0).then_some(bb))
            .collect();
        let mut visited = 0usize;
        while let Some(bb) = ready.pop() {
            visited += 1;
            self.func.blocks[bb].term.for_each_target(|t| {
                if let Some(d) = indeg.get_mut(&t.block) {
                    *d -= 1;
                    if *d == 0 {
                        ready.push(t.block);
                    }
                }
            });
        }
        visited == blocks.len()
    }

    fn entry_block_dominates_hdr(
        &self,
        blocks: &BTreeSet<RBlockId>,
        candidate: RBlockId,
        hdr_bb: RBlockId,
    ) -> bool {
        if candidate == RBlockId(0) {
            return true;
        }
        let mut seen = BTreeSet::new();
        let mut work = vec![RBlockId(0)];
        while let Some(bb) = work.pop() {
            if bb == candidate || !seen.insert(bb) {
                continue;
            }
            if bb == hdr_bb {
                return false;
            }
            if !blocks.contains(&bb) {
                continue;
            }
            self.func.blocks[bb].term.for_each_target(|t| {
                work.push(t.block);
            });
        }
        true
    }

    fn verify_entry_slot_init(
        &self,
        blocks: &BTreeSet<RBlockId>,
        idx_root: LocalSlotRoot,
        hdr_bb: RBlockId,
    ) -> bool {
        match idx_root {
            LocalSlotRoot::Value(rv) => {
                if let Some((def_bb, _)) = self.def_site[rv.0 as usize] {
                    blocks.contains(&def_bb)
                        && self.entry_block_dominates_hdr(blocks, def_bb, hdr_bb)
                } else if let Some(param_bb) = self.param_block[rv.0 as usize] {
                    blocks.contains(&param_bb)
                        && self.entry_block_dominates_hdr(blocks, param_bb, hdr_bb)
                        && self.param_incoming.get(&rv).is_some_and(|edges| {
                            !edges.is_empty() && edges.iter().all(|&(src, _)| blocks.contains(&src))
                        })
                } else {
                    false
                }
            }
            LocalSlotRoot::Cell(c) => {
                let mut store_blocks = BTreeSet::new();
                for (bi, blk) in self.func.blocks.iter().enumerate() {
                    let bb = RBlockId(bi as u32);
                    let has_store = blk
                        .all_ops()
                        .any(|op| matches!(op.kind, OpKind::CellStore { cell, .. } if cell == c));
                    if has_store {
                        if !blocks.contains(&bb) {
                            return false;
                        }
                        store_blocks.insert(bb);
                    }
                }
                if store_blocks.is_empty() {
                    return false;
                }
                // Every path from `RBlockId(0)` to `hdr_bb` must pass through a `CellStore` to `c`.
                let mut seen = BTreeSet::new();
                let mut work = vec![RBlockId(0)];
                while let Some(bb) = work.pop() {
                    if store_blocks.contains(&bb) || !seen.insert(bb) {
                        continue;
                    }
                    if bb == hdr_bb {
                        return false;
                    }
                    if !blocks.contains(&bb) {
                        continue;
                    }
                    self.func.blocks[bb].term.for_each_target(|t| {
                        work.push(t.block);
                    });
                }
                true
            }
        }
    }

    fn verify_entry_capacities(
        &self,
        blocks: &BTreeSet<RBlockId>,
        sites: &ResolvedCollectSites,
    ) -> bool {
        for &bb in blocks {
            for op in self.func.blocks[bb].all_ops() {
                let mut nv_buf = [ValueId(0); 3];
                let (std_op, args): (StandardOperation, &[ValueId]) = match &op.kind {
                    OpKind::Call {
                        semantic: CallSemantic::Standard(std_op),
                        args,
                        ..
                    } => (*std_op, args.as_slice()),
                    OpKind::NativeVec(nv) => (nv.action.std_op(), nv.action.args_buf(&mut nv_buf)),
                    OpKind::SoaVec(soa) => {
                        let Some(std_op) = soa.action.std_op() else {
                            continue;
                        };
                        (std_op, soa.action.args_buf(&mut nv_buf))
                    }
                    OpKind::Const(_)
                    | OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Aggregate { .. }
                    | OpKind::Repeat { .. }
                    | OpKind::Field { .. }
                    | OpKind::SetField { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::CellAlloc(_)
                    | OpKind::CellLoad(_)
                    | OpKind::CellStore { .. }
                    | OpKind::BorrowView { .. }
                    | OpKind::RawView { .. }
                    | OpKind::SliceView { .. }
                    | OpKind::Deref(_)
                    | OpKind::StoreThrough { .. }
                    | OpKind::Binary { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Cast { .. }
                    | OpKind::Call { .. }
                    | OpKind::Intrinsic { .. }
                    | OpKind::Host { .. }
                    | OpKind::Drop { .. }
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::NativeRc(_)
                    | OpKind::VtableEq { .. } => continue,
                };
                if std_op == StandardOperation::NativeVecWithCapacity {
                    let [cap] = args else {
                        return false;
                    };
                    if !self.is_bounded_entry_capacity(*cap, blocks, sites) {
                        return false;
                    }
                } else if matches!(
                    std_op,
                    StandardOperation::NativeVecReserve
                        | StandardOperation::NativeVecReserveExact
                        | StandardOperation::NativeVecTryReserve
                        | StandardOperation::NativeVecTryReserveExact
                ) {
                    let Some(&vec_ref) = args.first() else {
                        return false;
                    };
                    if !self.value_traces_to(vec_ref, &|x| x == sites.vec_init_val) {
                        return false;
                    }
                    match args {
                        [_, additional] => {
                            if !self.is_bounded_entry_capacity(*additional, blocks, sites) {
                                return false;
                            }
                        }
                        [_, used, additional] => {
                            if !self.is_entry_zero(*used, sites.vec_init_val)
                                || !self.is_bounded_entry_capacity(*additional, blocks, sites)
                            {
                                return false;
                            }
                        }
                        _ => return false,
                    }
                } else if !matches!(
                    std_op,
                    StandardOperation::NativeVecNew
                        | StandardOperation::NativeVecPush
                        | StandardOperation::VecLen
                        | StandardOperation::VecIsEmpty
                ) {
                    return false;
                }
            }
        }
        true
    }

    /// Returns `true` iff `v` evaluates to `0` inside the entry DAG (before any loop-body
    /// `StoreThrough` executes), including `VecLen` calls and inlined `.len` field loads on the
    /// still-empty `vec_init_val`.
    fn is_entry_zero(&self, v: ValueId, vec_init_val: ValueId) -> bool {
        let vec_ty = self.table.peeled(self.func.values[vec_init_val].ty);
        let mut visiting = BTreeSet::new();
        self.traces_to(
            v,
            &[],
            &|x| {
                if self.is_const_u(x, 0) {
                    return true;
                }
                self.def_site[x.0 as usize].is_some_and(|(b, o)| {
                    match &self.func.blocks[b].all_ops().nth(o).unwrap().kind {
                        OpKind::Call {
                            semantic: CallSemantic::Standard(StandardOperation::VecLen),
                            args,
                            ..
                        } => args
                            .first()
                            .is_some_and(|&a| self.value_traces_to(a, &|y| y == vec_init_val)),
                        OpKind::NativeVec(nv) => {
                            if let NativeVecAction::Len { vec } = nv.action {
                                self.value_traces_to(vec, &|y| y == vec_init_val)
                            } else {
                                false
                            }
                        }
                        OpKind::Field {
                            base,
                            variant: None,
                            field,
                        } => {
                            crate::analysis::heap::is_vec_len_field(
                                self.table,
                                self.interns,
                                vec_ty,
                                *field,
                            ) && self.value_traces_to(*base, &|y| y == vec_init_val)
                        }
                        OpKind::Deref(ptr) => self.resolve_local_slot(*ptr).is_some_and(
                            |(root, path)| {
                                matches!(root, LocalSlotRoot::Value(rv) if self.value_traces_to(rv, &|y| y == vec_init_val))
                                    && matches!(path.as_slice(), [field] if crate::analysis::heap::is_vec_len_field(
                                        self.table,
                                        self.interns,
                                        vec_ty,
                                        *field,
                                    ))
                            },
                        ),
                        OpKind::Copy(_)
                        | OpKind::Move(_)
                        | OpKind::Const(_)
                        | OpKind::Aggregate { .. }
                        | OpKind::Repeat { .. }
                        | OpKind::Field { .. }
                        | OpKind::SetField { .. }
                        | OpKind::Discriminant(_)
                        | OpKind::SetDiscriminant { .. }
                        | OpKind::CellAlloc(_)
                        | OpKind::CellLoad(_)
                        | OpKind::CellStore { .. }
                        | OpKind::BorrowView { .. }
                        | OpKind::RawView { .. }
                        | OpKind::SliceView { .. }
                        | OpKind::StoreThrough { .. }
                        | OpKind::Binary { .. }
                        | OpKind::Unary { .. }
                        | OpKind::Cast { .. }
                        | OpKind::Call { .. }
                        | OpKind::Intrinsic { .. }
                        | OpKind::Host { .. }
                        | OpKind::Drop { .. }
                        | OpKind::Assert { .. }
                        | OpKind::SpillRead(_)
                        | OpKind::SpillWrite { .. }
                        | OpKind::NativeMap(_)
                        | OpKind::NativeRc(_)
                        | OpKind::SoaVec(_)
                        | OpKind::VtableEq { .. } => false,
                    }
                })
            },
            false,
            &mut visiting,
            0,
        )
    }

    /// Proves that a pre-allocation capacity/reserve count `v` inside the entry DAG is bounded by
    /// `<= max(len_val, 1024)` (for instance `0`, `len_val`, `len_val - 0`, or an `Option`/`tuple`
    /// size-hint projection from `Range::size_hint()`), preventing the fast path from bypassing an
    /// out-of-range capacity overflow panic.
    fn is_bounded_entry_capacity(
        &self,
        v: ValueId,
        entry_blocks: &BTreeSet<RBlockId>,
        sites: &ResolvedCollectSites,
    ) -> bool {
        let mut visiting = BTreeSet::new();
        self.traces_bounded_cap(v, &[], entry_blocks, sites, &mut visiting, 0)
    }

    fn traces_bounded_cap(
        &self,
        v: ValueId,
        fields_rev: &[CapFieldStep],
        entry_blocks: &BTreeSet<RBlockId>,
        sites: &ResolvedCollectSites,
        visiting: &mut BTreeSet<CapTraceKey>,
        depth: u32,
    ) -> bool {
        if depth >= 32 {
            return false;
        }
        if fields_rev.is_empty()
            && (v == sites.len_val || self.is_entry_zero(v, sites.vec_init_val))
        {
            return true;
        }
        let key = (v, fields_rev.to_vec());
        if !visiting.insert(key.clone()) {
            return false;
        }
        let ok = match self.def_site.get(v.0 as usize).copied().flatten() {
            None => {
                self.traces_bounded_cap_param(v, fields_rev, entry_blocks, sites, visiting, depth)
            }
            Some((blk, oi)) => {
                entry_blocks.contains(&blk)
                    && self.traces_bounded_cap_op(
                        self.func.blocks[blk].all_ops().nth(oi).unwrap(),
                        fields_rev,
                        entry_blocks,
                        sites,
                        visiting,
                        depth,
                    )
            }
        };
        visiting.remove(&key);
        ok
    }

    fn traces_bounded_cap_param(
        &self,
        v: ValueId,
        fields_rev: &[CapFieldStep],
        entry_blocks: &BTreeSet<RBlockId>,
        sites: &ResolvedCollectSites,
        visiting: &mut BTreeSet<CapTraceKey>,
        depth: u32,
    ) -> bool {
        self.param_block[v.0 as usize].is_some_and(|pbb| {
            entry_blocks.contains(&pbb)
                && self.param_incoming.get(&v).is_some_and(|edges| {
                    let mut matched_any = false;
                    for &(src_bb, arg) in edges {
                        if !entry_blocks.contains(&src_bb) {
                            return false;
                        }
                        if arg == v {
                            continue;
                        }
                        // When projecting a downcast variant (e.g. `Option::Some(cap)`), an
                        // incoming arm constructing a *different* variant (`Option::None`) is
                        // unreachable on the downcast branch.
                        if let Some(CapFieldStep {
                            variant: Some(want_var),
                            ..
                        }) = fields_rev.last()
                        {
                            if self.is_aggregate_of_other_variant(arg, *want_var) {
                                continue;
                            }
                        }
                        matched_any = true;
                        if !self.traces_bounded_cap(
                            arg,
                            fields_rev,
                            entry_blocks,
                            sites,
                            visiting,
                            depth + 1,
                        ) {
                            return false;
                        }
                    }
                    matched_any
                })
        })
    }

    fn traces_bounded_cap_cell(
        &self,
        cell: CellId,
        fields_rev: &[CapFieldStep],
        entry_blocks: &BTreeSet<RBlockId>,
        sites: &ResolvedCollectSites,
        visiting: &mut BTreeSet<CapTraceKey>,
        depth: u32,
    ) -> bool {
        !self.mut_borrowed_cells.contains(&cell)
            && self.cell_stores.get(&cell).is_some_and(|vals| {
                !vals.is_empty()
                    && vals.iter().all(|&sv| {
                        self.traces_bounded_cap(
                            sv,
                            fields_rev,
                            entry_blocks,
                            sites,
                            visiting,
                            depth + 1,
                        )
                    })
            })
    }

    fn traces_bounded_cap_op(
        &self,
        op: &mires_jir_ssa::repr::Op,
        fields_rev: &[CapFieldStep],
        entry_blocks: &BTreeSet<RBlockId>,
        sites: &ResolvedCollectSites,
        visiting: &mut BTreeSet<CapTraceKey>,
        depth: u32,
    ) -> bool {
        const MAX_SAFE_CONST_CAP: u128 = 1024;
        match &op.kind {
            OpKind::Const(tree) => {
                Self::const_tree_bounded_cap(tree, fields_rev, MAX_SAFE_CONST_CAP)
            }
            OpKind::Copy(s) | OpKind::Move(s) | OpKind::Deref(s) => {
                self.traces_bounded_cap(*s, fields_rev, entry_blocks, sites, visiting, depth + 1)
            }
            OpKind::Cast {
                kind,
                v: s,
                from,
                to,
            } => match kind {
                CastKind::Subtype => self.traces_bounded_cap(
                    *s,
                    fields_rev,
                    entry_blocks,
                    sites,
                    visiting,
                    depth + 1,
                ),
                CastKind::IntToInt => {
                    let widening_unsigned = matches!(
                        (
                            self.table.int_info(self.table.peeled(*from)),
                            self.table.int_info(self.table.peeled(*to)),
                        ),
                        (Some((false, fw)), Some((false, tw))) if tw >= fw
                    );
                    widening_unsigned
                        && self.traces_bounded_cap(
                            *s,
                            fields_rev,
                            entry_blocks,
                            sites,
                            visiting,
                            depth + 1,
                        )
                }
                CastKind::PointerExposeProvenance
                | CastKind::PointerWithExposedProvenance
                | CastKind::PointerCoercion
                | CastKind::FloatToInt
                | CastKind::FloatToFloat
                | CastKind::IntToFloat
                | CastKind::PtrToPtr
                | CastKind::FnPtrToPtr
                | CastKind::Transmute
                | CastKind::DynUpcast { .. } => false,
            },
            OpKind::Field {
                base,
                variant,
                field,
            } => {
                let mut next = fields_rev.to_vec();
                next.push(CapFieldStep {
                    variant: *variant,
                    field: *field,
                });
                self.traces_bounded_cap(*base, &next, entry_blocks, sites, visiting, depth + 1)
            }
            OpKind::Aggregate {
                variant,
                active_field,
                fields,
                ..
            } => {
                if active_field.is_some() {
                    return false;
                }
                let Some((step, rest)) = fields_rev.split_last() else {
                    return false;
                };
                let var_ok = step.variant.map_or(*variant == 0, |w| w == *variant);
                var_ok
                    && fields.get(step.field as usize).is_some_and(|&fv| {
                        self.traces_bounded_cap(fv, rest, entry_blocks, sites, visiting, depth + 1)
                    })
            }
            OpKind::Binary {
                op: BinaryOp::Sub | BinaryOp::SubUnchecked,
                l,
                r,
                ..
            } => {
                fields_rev.is_empty()
                    && self.is_entry_zero(*r, sites.vec_init_val)
                    && self.traces_bounded_cap(*l, &[], entry_blocks, sites, visiting, depth + 1)
            }
            OpKind::Binary {
                op: BinaryOp::SubWithOverflow,
                l,
                r,
                ..
            } => {
                fields_rev
                    == [CapFieldStep {
                        variant: None,
                        field: 0,
                    }]
                    && self.is_entry_zero(*r, sites.vec_init_val)
                    && self.traces_bounded_cap(*l, &[], entry_blocks, sites, visiting, depth + 1)
            }
            OpKind::Intrinsic { name, args, .. } => {
                fields_rev.is_empty()
                    && self.interns.str(*name) == Some("unchecked_sub")
                    && args.len() == 2
                    && self.is_entry_zero(args[1], sites.vec_init_val)
                    && self.traces_bounded_cap(
                        args[0],
                        &[],
                        entry_blocks,
                        sites,
                        visiting,
                        depth + 1,
                    )
            }
            OpKind::CellLoad(c) => {
                self.traces_bounded_cap_cell(*c, fields_rev, entry_blocks, sites, visiting, depth)
            }
            OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                let mut next = fields_rev.to_vec();
                for step in path.iter().rev() {
                    match step {
                        Proj::Deref => {}
                        Proj::Field { field, .. } => next.push(CapFieldStep {
                            variant: None,
                            field: *field,
                        }),
                        Proj::Downcast { .. }
                        | Proj::Index(_)
                        | Proj::ConstantIndex { .. }
                        | Proj::Subslice { .. } => return false,
                    }
                }
                match root {
                    Root::Value(s) => {
                        self.traces_bounded_cap(*s, &next, entry_blocks, sites, visiting, depth + 1)
                    }
                    Root::Cell(c) => self.traces_bounded_cap_cell(
                        *c,
                        &next,
                        entry_blocks,
                        sites,
                        visiting,
                        depth,
                    ),
                }
            }
            OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Repeat { .. }
            | OpKind::SetField { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellStore { .. }
            | OpKind::SliceView { .. }
            | OpKind::StoreThrough { .. }
            | OpKind::Call { .. }
            | OpKind::Host { .. }
            | OpKind::Drop { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_)
            | OpKind::VtableEq { .. } => false,
        }
    }

    fn const_tree_bounded_cap(
        mut tree: &ConstTree,
        fields_rev: &[CapFieldStep],
        max_cap: u128,
    ) -> bool {
        for &step in fields_rev.iter().rev() {
            match tree {
                ConstTree::Aggregate(elems) if step.variant.is_none_or(|w| w == 0) => {
                    let Some(next) = elems.get(step.field as usize) else {
                        return false;
                    };
                    tree = next;
                }
                ConstTree::Variant { variant, fields }
                    if step.variant.map_or(variant.0 == 0, |w| w == variant.0) =>
                {
                    let Some(next) = fields.get(step.field as usize) else {
                        return false;
                    };
                    tree = next;
                }
                ConstTree::Unit
                | ConstTree::Scalar { .. }
                | ConstTree::Str(_)
                | ConstTree::Aggregate(_)
                | ConstTree::Slice(_)
                | ConstTree::Variant { .. }
                | ConstTree::Reference(_)
                | ConstTree::Address(_)
                | ConstTree::SliceAddress { .. }
                | ConstTree::Dyn { .. }
                | ConstTree::ConstSlot { .. }
                | ConstTree::Global { .. }
                | ConstTree::StaticField { .. }
                | ConstTree::StaticSlice { .. } => return false,
            }
        }
        matches!(tree, ConstTree::Scalar { bits, .. } if *bits <= max_cap)
    }

    fn is_aggregate_of_other_variant(&self, v: ValueId, expected_variant: u32) -> bool {
        let v = self.peel_cm(v);
        let Some((b, o)) = self.def_site[v.0 as usize] else {
            return false;
        };
        match &self.func.blocks[b].all_ops().nth(o).unwrap().kind {
            OpKind::Aggregate {
                variant,
                active_field: None,
                ..
            } => *variant != expected_variant,
            OpKind::Const(ConstTree::Variant { variant, .. }) => variant.0 != expected_variant,
            OpKind::Const(_)
            | OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Aggregate { .. }
            | OpKind::Repeat { .. }
            | OpKind::Field { .. }
            | OpKind::SetField { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellLoad(_)
            | OpKind::CellStore { .. }
            | OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
            | OpKind::Deref(_)
            | OpKind::StoreThrough { .. }
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Cast { .. }
            | OpKind::Call { .. }
            | OpKind::Intrinsic { .. }
            | OpKind::Host { .. }
            | OpKind::Drop { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_)
            | OpKind::VtableEq { .. } => false,
        }
    }

    /// Verifies the four CFG regions (checked acyclic entry DAG, header chain, body chain, exit
    /// chain) and proves they are pairwise disjoint and cover EVERY block and terminator reachable
    /// from `RBlockId(0)`.
    fn verify_cfg_and_chains(&self, sites: &ResolvedCollectSites, ind: &InductionInfo) -> bool {
        use mires_jir_ssa::repr::RTerm;

        let _ = (sites.ch_val, sites.push_vec_ref, sites.push_elem);

        let Some(entry_region) = self.verify_entry_region(sites, ind) else {
            return false;
        };

        // Follow straight-line `Goto`s from `hdr_bb` to its `Switch` block.
        let Some(hdr_chain) = self.follow_goto_chain(ind.hdr_bb, None) else {
            return false;
        };
        let switch_bb = *hdr_chain.last().unwrap();
        let RTerm::Switch {
            scrut,
            cases,
            default,
            ..
        } = &self.func.blocks[switch_bb].term
        else {
            return false;
        };
        let scrut_v = self.peel_cm(*scrut);
        let Some((sb, so)) = self.def_site[scrut_v.0 as usize] else {
            return false;
        };
        if !hdr_chain.contains(&sb) {
            return false;
        }
        let is_len = |v: ValueId| self.value_traces_to(v, &|x| x == sites.len_val);
        let is_lt_len = match &self.func.blocks[sb].all_ops().nth(so).unwrap().kind {
            OpKind::Binary {
                op: BinaryOp::Lt,
                l,
                r,
                ..
            } => self.peel_cm(*l) == ind.idx_val && is_len(*r),
            OpKind::Binary {
                op: BinaryOp::Gt,
                l,
                r,
                ..
            } => is_len(*l) && self.peel_cm(*r) == ind.idx_val,
            OpKind::Binary { .. }
            | OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Const(_)
            | OpKind::Aggregate { .. }
            | OpKind::Repeat { .. }
            | OpKind::Field { .. }
            | OpKind::SetField { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellLoad(_)
            | OpKind::CellStore { .. }
            | OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
            | OpKind::Deref(_)
            | OpKind::StoreThrough { .. }
            | OpKind::Unary { .. }
            | OpKind::Cast { .. }
            | OpKind::Call { .. }
            | OpKind::Intrinsic { .. }
            | OpKind::Host { .. }
            | OpKind::Drop { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_)
            | OpKind::VtableEq { .. } => false,
        };
        if !is_lt_len || cases.len() != 1 {
            return false;
        }
        let (true_bb, false_bb) = match cases[0].value {
            0 => (default.block, cases[0].target.block),
            1 => (cases[0].target.block, default.block),
            _ => return false,
        };

        // True branch must form a single straight-line `Goto` chain back to `hdr_bb` containing
        // `char_bb`, `push_bb` (in order `char_bb <= push_bb`), and any single `idx_val + 1` store.
        let Some(body_chain) = self.follow_goto_chain(true_bb, Some(ind.hdr_bb)) else {
            return false;
        };
        let Some(char_pos) = body_chain.iter().position(|&b| b == sites.char_bb) else {
            return false;
        };
        let Some(push_pos) = body_chain.iter().position(|&b| b == sites.push_bb) else {
            return false;
        };
        if char_pos > push_pos || body_chain.contains(&sites.len_bb) {
            return false;
        }
        if let Some(store) = self.local_stores.first() {
            if !body_chain.contains(&store.blk) {
                return false;
            }
        }
        if let Some(idx_pos) = ind.back_edge_check_param {
            let latch_bb = *body_chain.last().unwrap();
            let RTerm::Goto(t) = &self.func.blocks[latch_bb].term else {
                return false;
            };
            if t.block != ind.hdr_bb
                || !t
                    .args
                    .get(idx_pos)
                    .is_some_and(|&a| self.is_val_plus_one(a, ind.idx_val))
            {
                return false;
            }
        }

        // False branch must form a straight-line chain to `Return(vec_init_val)` with zero side effects.
        let Some(exit_chain) = self.follow_goto_chain(false_bb, None) else {
            return false;
        };
        for &ebb in &exit_chain {
            if self.func.blocks[ebb].all_ops().any(|op| {
                matches!(
                    op.kind,
                    OpKind::Call { .. }
                        | OpKind::Host { .. }
                        | OpKind::Intrinsic { .. }
                        | OpKind::StoreThrough { .. }
                )
            }) {
                return false;
            }
        }
        let exit_bb = *exit_chain.last().unwrap();
        if !matches!(
            &self.func.blocks[exit_bb].term,
            RTerm::Return(Some(v)) if self.value_traces_to(*v, &|x| x == sites.vec_init_val)
        ) {
            return false;
        }

        // Verify all four CFG regions are pairwise disjoint and account for EVERY block and
        // terminator reachable from `RBlockId(0)` (fail closed on any extra switch/invoke/throw/return).
        let mut allowed_blocks = BTreeSet::new();
        for &bb in entry_region
            .blocks
            .iter()
            .chain(hdr_chain.iter())
            .chain(body_chain.iter())
            .chain(exit_chain.iter())
        {
            if !allowed_blocks.insert(bb) {
                return false;
            }
        }
        let mut reachable = BTreeSet::new();
        let mut worklist = vec![RBlockId(0)];
        while let Some(bb) = worklist.pop() {
            if !reachable.insert(bb) {
                continue;
            }
            if !allowed_blocks.contains(&bb) {
                return false;
            }
            let Some(block) = self.func.blocks.get(bb) else {
                return false;
            };
            match &block.term {
                RTerm::Goto(t) => {
                    if bb == switch_bb || bb == exit_bb {
                        return false;
                    }
                    worklist.push(t.block);
                }
                RTerm::Switch { cases, default, .. } => {
                    if bb != switch_bb && !entry_region.blocks.contains(&bb) {
                        return false;
                    }
                    for case in cases {
                        worklist.push(case.target.block);
                    }
                    worklist.push(default.block);
                }
                RTerm::Return(Some(v)) => {
                    if bb != exit_bb || !self.value_traces_to(*v, &|x| x == sites.vec_init_val) {
                        return false;
                    }
                }
                RTerm::Return(None)
                | RTerm::Unreachable
                | RTerm::Throw(_)
                | RTerm::Invoke { .. } => {
                    return false;
                }
            }
        }
        reachable == allowed_blocks
    }

    fn check(self) -> bool {
        let Some(sites) = self.audit_ops_and_locate_sites() else {
            return false;
        };
        let Some(ind) = self.verify_induction(&sites) else {
            return false;
        };
        self.verify_cfg_and_chains(&sites, &ind)
    }
}

/// Checks whether `func` is a pure single-parameter `fn(JsValue) -> Vec<u16, Global>` loop that
/// reads `0..text.length` via `#[js(get = "length")]` and `#[js(method = "charCodeAt")]` on the
/// exact same parameter and pushes every code unit in order into a fresh `Vec<u16, Global>`.
///
/// Under active `Utf16StrPlan`, for any JS `string` `s` with `s.length <= 1_073_741_823` (the
/// `isize::MAX / 2` capacity cap for `Vec<u16>` on 32-bit targets), `{ buf: s, len: s.length }`
/// is bit-for-bit identical (including lone surrogates) to pushing `s.charCodeAt(i)` for
/// `i = 0..s.length`. Non-string host values fall through to the unmodified Rust loop.
pub fn is_host_string_code_units_collect(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
) -> bool {
    HostCodeUnitsCollectorAudit::new(func, table, interns)
        .is_some_and(HostCodeUnitsCollectorAudit::check)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::descriptor::{Descriptor, JsOp, MemberRoot, ReturnKind, PREFIX};
    use mires_jir_ssa::repr::{BlockTarget, FuncBuilder, RTerm, SwitchCase};
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{AbiSignature, DefinitionId, DirectItemRef, HostPayload};
    use mires_object::jir::types::{
        HeapAllocator, IntFacts, JsFacts, JsShape, LayoutFacts, PinnedBoundary, PointerForm,
        StructBoundaryKind, StructCandidate, StructMeta, TypeDescriptor,
    };

    fn test_item(hash: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: hash,
            },
            instantiation: 0,
        }
    }

    fn test_sig(arguments: Vec<TypeId>, result: TypeId) -> Signature {
        Signature {
            abi: AbiSignature {
                parameters: arguments.len() as u16,
                ..AbiSignature::default()
            },
            arguments,
            result,
        }
    }

    fn mk_desc(
        id: TypeId,
        kind: TypeKind,
        size: u64,
        indirect: bool,
        pointer_form: Option<PointerForm>,
    ) -> TypeDescriptor {
        let int = if let TypeKind::Integer { signed, width } = kind {
            Some(IntFacts { signed, width })
        } else {
            None
        };
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.max(1)).unwrap()),
            js: JsFacts {
                is_indirect: indirect,
                shape: match (int, pointer_form) {
                    (Some(i), None) => JsShape::Int(i),
                    (None, Some(p)) => JsShape::Pointer(p),
                    (None, None) => JsShape::Plain,
                    (Some(_), Some(_)) => {
                        unreachable!("type cannot be both integer and pointer")
                    }
                },
                ..JsFacts::plain(id)
            },
        }
    }

    fn make_u16_types(interns: &mut Interns) -> (TypeId, TypeId, TypeId, TypeId, TypeId, TypeId) {
        let u16_ty = TypeId(10);
        let usize_ty = TypeId(11);
        let bool_ty = TypeId(12);
        let slice_u16 = TypeId(13);
        let ref_slice_u16 = TypeId(14);
        let ptr_u16 = TypeId(15);

        interns.types.insert(mk_desc(
            u16_ty,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W16,
            },
            2,
            false,
            None,
        ));
        interns.types.insert(mk_desc(
            usize_ty,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
            None,
        ));
        interns
            .types
            .insert(mk_desc(bool_ty, TypeKind::Bool, 1, false, None));
        let mut sl = mk_desc(slice_u16, TypeKind::Slice(u16_ty), 0, true, None);
        sl.layout = LayoutFacts::unknown(false);
        interns.types.insert(sl);
        interns.types.insert(mk_desc(
            ref_slice_u16,
            TypeKind::Reference {
                mutable: false,
                pointee: slice_u16,
            },
            8,
            false,
            Some(PointerForm::FatSlice),
        ));
        interns.types.insert(mk_desc(
            ptr_u16,
            TypeKind::RawPointer {
                mutable: false,
                pointee: u16_ty,
            },
            4,
            false,
            Some(PointerForm::Slot),
        ));
        (u16_ty, usize_ty, bool_ty, slice_u16, ref_slice_u16, ptr_u16)
    }

    fn make_mut_ref_slice_u16(interns: &mut Interns, slice_u16: TypeId) -> TypeId {
        let id = TypeId(16);
        interns.types.insert(mk_desc(
            id,
            TypeKind::Reference {
                mutable: true,
                pointee: slice_u16,
            },
            8,
            false,
            Some(PointerForm::FatSlice),
        ));
        id
    }

    fn make_mut_ptr_u16(interns: &mut Interns, u16_ty: TypeId) -> TypeId {
        let id = TypeId(17);
        interns.types.insert(mk_desc(
            id,
            TypeKind::RawPointer {
                mutable: true,
                pointee: u16_ty,
            },
            4,
            false,
            Some(PointerForm::Slot),
        ));
        id
    }

    #[test]
    fn utf16_chains_accept_same_slice_iter_and_reject_cross_slice_ptr_eq() {
        let mut interns = Interns::new();
        let (u16_ty, usize_ty, bool_ty, _slice_u16, ref_slice_u16, ptr_u16) =
            make_u16_types(&mut interns);
        let mut_ptr_u16 = make_mut_ptr_u16(&mut interns, u16_ty);
        let o0 = OriginId(0);

        // Positive: same-slice pointer equality (as in `core::slice::Iter<u16>`).
        let mut fb = FuncBuilder::new(test_item(1), test_sig(vec![ref_slice_u16], bool_ty));
        let bb0 = FuncBuilder::ENTRY;
        let s = fb.param(ref_slice_u16, o0);
        let p_mut = fb.op(
            bb0,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: s,
                from: ref_slice_u16,
                to: mut_ptr_u16,
            },
            mut_ptr_u16,
            o0,
        );
        let one = fb.op(
            bb0,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            usize_ty,
            o0,
        );
        let end = fb.op(
            bb0,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l: p_mut,
                r: one,
                ty: mut_ptr_u16,
            },
            mut_ptr_u16,
            o0,
        );
        let eq = fb.op(
            bb0,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: p_mut,
                r: end,
                ty: mut_ptr_u16,
            },
            bool_ty,
            o0,
        );
        fb.terminate(bb0, RTerm::Return(Some(eq)));
        let func_same = fb.finish();
        let chains_same = analyze_func_utf16_chains(&func_same, &interns.types, &interns);
        assert_eq!(chains_same.illegal_reason, None);

        // Negative: cross-slice pointer equality must fail closed (two distinct slices with equal
        // JS string contents would alias under `===`).
        let mut fb2 = FuncBuilder::new(
            test_item(2),
            test_sig(vec![ref_slice_u16, ref_slice_u16], bool_ty),
        );
        let b0 = FuncBuilder::ENTRY;
        let s1 = fb2.param(ref_slice_u16, o0);
        let s2 = fb2.param(ref_slice_u16, o0);
        let p1 = fb2.op(
            b0,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: s1,
                from: ref_slice_u16,
                to: ptr_u16,
            },
            ptr_u16,
            o0,
        );
        let p2 = fb2.op(
            b0,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: s2,
                from: ref_slice_u16,
                to: ptr_u16,
            },
            ptr_u16,
            o0,
        );
        let eq2 = fb2.op(
            b0,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: p1,
                r: p2,
                ty: ptr_u16,
            },
            bool_ty,
            o0,
        );
        fb2.terminate(b0, RTerm::Return(Some(eq2)));
        let func_cross = fb2.finish();
        let chains_cross = analyze_func_utf16_chains(&func_cross, &interns.types, &interns);
        assert_eq!(
            chains_cross.illegal_reason,
            Some("cross-slice u16 pointer equality")
        );
    }

    #[test]
    fn utf16_chains_reject_store_through_mut_u16_and_mut_slice_param() {
        let mut interns = Interns::new();
        let (u16_ty, _usize_ty, _bool_ty, slice_u16, ref_slice_u16, _ptr_u16) =
            make_u16_types(&mut interns);
        let mut_ptr_u16 = make_mut_ptr_u16(&mut interns, u16_ty);
        let mut_slice_ref = make_mut_ref_slice_u16(&mut interns, slice_u16);
        let unit_ty = TypeId(18);
        interns.types.insert(mk_desc(
            unit_ty,
            TypeKind::Tuple(Vec::new()),
            0,
            false,
            None,
        ));
        let o0 = OriginId(0);

        // Negative 1: StoreThrough on `*mut u16` must fail closed.
        let mut fb = FuncBuilder::new(test_item(3), test_sig(vec![ref_slice_u16, u16_ty], unit_ty));
        let b0 = FuncBuilder::ENTRY;
        let s = fb.param(ref_slice_u16, o0);
        let val = fb.param(u16_ty, o0);
        let p = fb.op(
            b0,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: s,
                from: ref_slice_u16,
                to: mut_ptr_u16,
            },
            mut_ptr_u16,
            o0,
        );
        fb.effect(b0, OpKind::StoreThrough { ptr: p, v: val }, o0);
        fb.terminate(b0, RTerm::Return(None));
        let func_store = fb.finish();
        let chains = analyze_func_utf16_chains(&func_store, &interns.types, &interns);
        assert_eq!(
            chains.illegal_reason,
            Some("StoreThrough into u16 slice/element")
        );

        // Negative 2: `&mut [u16]` parameter must fail closed.
        let mut fb2 = FuncBuilder::new(test_item(4), test_sig(vec![mut_slice_ref], unit_ty));
        let bb0 = FuncBuilder::ENTRY;
        let _ms = fb2.param(mut_slice_ref, o0);
        fb2.terminate(bb0, RTerm::Return(None));
        let func_mut_param = fb2.finish();
        let chains2 = analyze_func_utf16_chains(&func_mut_param, &interns.types, &interns);
        assert_eq!(
            chains2.illegal_reason,
            Some("param carries mut u16 slice or elem ref")
        );
    }

    #[test]
    fn host_string_code_units_collect_recognizes_pure_loop_and_rejects_extra_effects() {
        let mut interns = Interns::new();
        let (u16_ty, usize_ty, bool_ty, _slice_u16, _ref_slice_u16, _ptr_u16) =
            make_u16_types(&mut interns);
        let o0 = OriginId(0);
        let s_jsval = interns.intern_str("JsValue");
        let s_vec = interns.intern_str("Vec");
        let js_val_ty = TypeId(20);
        let vec_u16_ty = TypeId(21);
        let mut_ref_vec = TypeId(22);

        let js_d = mk_desc(
            js_val_ty,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_jsval,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::HostAny,
                        ..StructMeta::default()
                    },
                },
            },
            4,
            false,
            None,
        );
        interns.types.insert(js_d);

        let vec_d = mk_desc(
            vec_u16_ty,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 2,
                },
                args: vec![u16_ty],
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
            12,
            true,
            None,
        );
        interns.types.insert(vec_d);

        interns.types.insert(mk_desc(
            mut_ref_vec,
            TypeKind::Reference {
                mutable: true,
                pointee: vec_u16_ty,
            },
            4,
            false,
            Some(PointerForm::Thin),
        ));

        let len_encoded = Descriptor {
            op: JsOp::Get {
                root: MemberRoot::Argument,
                return_kind: ReturnKind::Plain,
            },
            name: "length".to_owned(),
            slots: BTreeMap::new(),
        }
        .encode();
        let cc_encoded = Descriptor {
            op: JsOp::Method {
                root: MemberRoot::Argument,
                return_kind: ReturnKind::Plain,
                variadic: false,
            },
            name: "charCodeAt".to_owned(),
            slots: BTreeMap::new(),
        }
        .encode();
        let len_desc = interns.intern_bytes(len_encoded.strip_prefix(PREFIX).unwrap().as_bytes());
        let cc_desc = interns.intern_bytes(cc_encoded.strip_prefix(PREFIX).unwrap().as_bytes());
        let dummy_ref = DirectItemRef {
            item: test_item(99),
            link_name: interns.intern_str("dummy"),
        };

        let mut fb = FuncBuilder::new(test_item(5), test_sig(vec![js_val_ty], vec_u16_ty));
        let bb0 = FuncBuilder::ENTRY;
        let hdr = fb.block();
        let body = fb.block();
        let exit = fb.block();

        let p0 = fb.param(js_val_ty, o0);
        let len_v = fb.op(
            bb0,
            OpKind::Host {
                payload: HostPayload::Extern(len_desc),
                args: vec![p0],
            },
            usize_ty,
            o0,
        );
        let vec_v = fb.op(
            bb0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: dummy_ref.item,
                    link_name: dummy_ref.link_name,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecNew),
            },
            vec_u16_ty,
            o0,
        );
        let zero = fb.op(
            bb0,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            usize_ty,
            o0,
        );
        fb.terminate(bb0, RTerm::Goto(BlockTarget::new(hdr, vec![zero, len_v])));

        let idx = fb.block_param(hdr, usize_ty, o0);
        let end = fb.block_param(hdr, usize_ty, o0);
        let cmp = fb.op(
            hdr,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: idx,
                r: end,
                ty: usize_ty,
            },
            bool_ty,
            o0,
        );
        fb.terminate(
            hdr,
            RTerm::Switch {
                scrut: cmp,
                scrut_ty: bool_ty,
                cases: vec![SwitchCase {
                    value: 0,
                    target: BlockTarget::new(exit, Vec::new()),
                }],
                default: BlockTarget::new(body, Vec::new()),
            },
        );

        let one = fb.op(
            body,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            usize_ty,
            o0,
        );
        let next_idx = fb.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: idx,
                r: one,
                ty: usize_ty,
            },
            usize_ty,
            o0,
        );
        let unit = fb.op(
            body,
            OpKind::Host {
                payload: HostPayload::Extern(cc_desc),
                args: vec![p0, idx],
            },
            u16_ty,
            o0,
        );
        let vref = fb.op(
            body,
            OpKind::BorrowView {
                root: Root::Value(vec_v),
                path: Vec::new(),
                mutable: true,
            },
            mut_ref_vec,
            o0,
        );
        fb.effect(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: dummy_ref.item,
                    link_name: dummy_ref.link_name,
                },
                args: vec![vref, unit],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
            },
            o0,
        );
        fb.terminate(
            body,
            RTerm::Goto(BlockTarget::new(hdr, vec![next_idx, end])),
        );
        fb.terminate(exit, RTerm::Return(Some(vec_v)));

        let func_ok = fb.finish();
        assert!(is_host_string_code_units_collect(
            &func_ok,
            &interns.types,
            &interns
        ));

        // Negative: mutating step (+ 2 instead of + 1) must be rejected.
        let mut func_bad = func_ok;
        for op in &mut func_bad.blocks[body].plain_ops {
            if let OpKind::Const(ConstTree::Scalar { bits, .. }) = &mut op.kind {
                *bits = 2;
            }
        }
        assert!(!is_host_string_code_units_collect(
            &func_bad,
            &interns.types,
            &interns
        ));
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "synthetic CFG fixture testing early-return rejection in host_string_code_units_collect"
    )]
    fn host_string_code_units_collect_rejects_early_return_before_loop() {
        let mut interns = Interns::new();
        let (u16_ty, usize_ty, bool_ty, _slice_u16, _ref_slice_u16, _ptr_u16) =
            make_u16_types(&mut interns);
        let o0 = OriginId(0);
        let s_jsval = interns.intern_str("JsValue");
        let s_vec = interns.intern_str("Vec");
        let js_val_ty = TypeId(20);
        let vec_u16_ty = TypeId(21);
        let mut_ref_vec = TypeId(22);

        let js_d = mk_desc(
            js_val_ty,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_jsval,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::HostAny,
                        ..StructMeta::default()
                    },
                },
            },
            4,
            false,
            None,
        );
        interns.types.insert(js_d);

        let vec_d = mk_desc(
            vec_u16_ty,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 2,
                },
                args: vec![u16_ty],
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
            12,
            true,
            None,
        );
        interns.types.insert(vec_d);

        interns.types.insert(mk_desc(
            mut_ref_vec,
            TypeKind::Reference {
                mutable: true,
                pointee: vec_u16_ty,
            },
            4,
            false,
            Some(PointerForm::Thin),
        ));

        let len_encoded = Descriptor {
            op: JsOp::Get {
                root: MemberRoot::Argument,
                return_kind: ReturnKind::Plain,
            },
            name: "length".to_owned(),
            slots: BTreeMap::new(),
        }
        .encode();
        let cc_encoded = Descriptor {
            op: JsOp::Method {
                root: MemberRoot::Argument,
                return_kind: ReturnKind::Plain,
                variadic: false,
            },
            name: "charCodeAt".to_owned(),
            slots: BTreeMap::new(),
        }
        .encode();
        let len_desc = interns.intern_bytes(len_encoded.strip_prefix(PREFIX).unwrap().as_bytes());
        let cc_desc = interns.intern_bytes(cc_encoded.strip_prefix(PREFIX).unwrap().as_bytes());
        let dummy_ref = DirectItemRef {
            item: test_item(100),
            link_name: interns.intern_str("dummy"),
        };

        // `if len > 5 { return vec_init; }` before the `0..len` `charCodeAt` loop must be
        // rejected: every `Return` still returns `vec_init`, so only entry-chain / full-CFG
        // coverage catches the early-return branch.
        let mut fb = FuncBuilder::new(test_item(6), test_sig(vec![js_val_ty], vec_u16_ty));
        let bb0 = FuncBuilder::ENTRY;
        let early_ret = fb.block();
        let hdr = fb.block();
        let body = fb.block();
        let exit = fb.block();

        let p0 = fb.param(js_val_ty, o0);
        let len_v = fb.op(
            bb0,
            OpKind::Host {
                payload: HostPayload::Extern(len_desc),
                args: vec![p0],
            },
            usize_ty,
            o0,
        );
        let vec_v = fb.op(
            bb0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: dummy_ref.item,
                    link_name: dummy_ref.link_name,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecNew),
            },
            vec_u16_ty,
            o0,
        );
        let zero = fb.op(
            bb0,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            usize_ty,
            o0,
        );
        let five = fb.op(
            bb0,
            OpKind::Const(ConstTree::Scalar {
                bits: 5,
                width: IntWidth::W32,
            }),
            usize_ty,
            o0,
        );
        let too_long = fb.op(
            bb0,
            OpKind::Binary {
                op: BinaryOp::Gt,
                l: len_v,
                r: five,
                ty: usize_ty,
            },
            bool_ty,
            o0,
        );
        fb.terminate(
            bb0,
            RTerm::Switch {
                scrut: too_long,
                scrut_ty: bool_ty,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::new(early_ret, Vec::new()),
                }],
                default: BlockTarget::new(hdr, vec![zero, len_v]),
            },
        );
        fb.terminate(early_ret, RTerm::Return(Some(vec_v)));

        let idx = fb.block_param(hdr, usize_ty, o0);
        let end = fb.block_param(hdr, usize_ty, o0);
        let cmp = fb.op(
            hdr,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: idx,
                r: end,
                ty: usize_ty,
            },
            bool_ty,
            o0,
        );
        fb.terminate(
            hdr,
            RTerm::Switch {
                scrut: cmp,
                scrut_ty: bool_ty,
                cases: vec![SwitchCase {
                    value: 0,
                    target: BlockTarget::new(exit, Vec::new()),
                }],
                default: BlockTarget::new(body, Vec::new()),
            },
        );

        let one = fb.op(
            body,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            usize_ty,
            o0,
        );
        let next_idx = fb.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: idx,
                r: one,
                ty: usize_ty,
            },
            usize_ty,
            o0,
        );
        let unit = fb.op(
            body,
            OpKind::Host {
                payload: HostPayload::Extern(cc_desc),
                args: vec![p0, idx],
            },
            u16_ty,
            o0,
        );
        let vref = fb.op(
            body,
            OpKind::BorrowView {
                root: Root::Value(vec_v),
                path: Vec::new(),
                mutable: true,
            },
            mut_ref_vec,
            o0,
        );
        fb.effect(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: dummy_ref.item,
                    link_name: dummy_ref.link_name,
                },
                args: vec![vref, unit],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
            },
            o0,
        );
        fb.terminate(
            body,
            RTerm::Goto(BlockTarget::new(hdr, vec![next_idx, end])),
        );
        fb.terminate(exit, RTerm::Return(Some(vec_v)));

        let func_early_ret = fb.finish();
        assert!(
            !is_host_string_code_units_collect(&func_early_ret, &interns.types, &interns),
            "early-return branch (`if len > 5 {{ return vec_init; }}`) before loop must fail closed"
        );
    }

    struct EntryDagCollectorFixture {
        interns: Interns,
        u16_ty: TypeId,
        usize_ty: TypeId,
        bool_ty: TypeId,
        js_val_ty: TypeId,
        vec_u16_ty: TypeId,
        mut_ref_vec: TypeId,
        range_ty: TypeId,
        mut_ref_usize: TypeId,
        opt_usize_ty: TypeId,
        len_desc: mires_object::jir::interns::BytesId,
        cc_desc: mires_object::jir::interns::BytesId,
        dummy_ref: mires_object::jir::semantic::DirectItemRef,
    }

    impl EntryDagCollectorFixture {
        fn new() -> Self {
            use crate::descriptor::{Descriptor, JsOp, MemberRoot, ReturnKind, PREFIX};
            use mires_object::index_vec::IndexVec;
            use mires_object::jir::semantic::DirectItemRef;
            use mires_object::jir::types::{
                EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, HeapAllocator, PointerForm,
                StructBoundaryKind, StructCandidate, StructMeta, VariantDescriptor,
            };

            let mut interns = Interns::new();
            let (u16_ty, usize_ty, bool_ty, _slice_u16, _ref_slice_u16, _ptr_u16) =
                make_u16_types(&mut interns);
            let s_jsval = interns.intern_str("JsValue");
            let s_vec = interns.intern_str("Vec");
            let s_buf = interns.intern_str("buf");
            let s_len = interns.intern_str("len");
            let s_range = interns.intern_str("Range");
            let s_none = interns.intern_str("None");
            let s_some = interns.intern_str("Some");
            let (js_val_ty, vec_u16_ty, mut_ref_vec, range_ty, mut_ref_usize, opt_usize_ty) = (
                TypeId(30),
                TypeId(31),
                TypeId(32),
                TypeId(33),
                TypeId(34),
                TypeId(35),
            );

            interns.types.insert(mk_desc(
                js_val_ty,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: 1,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_jsval,
                        fields: IndexVec::new(),
                        meta: StructMeta {
                            boundary_kind: StructBoundaryKind::HostAny,
                            ..StructMeta::default()
                        },
                    },
                },
                4,
                false,
                None,
            ));
            interns.types.insert(mk_desc(
                vec_u16_ty,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 2,
                    },
                    args: vec![u16_ty],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_vec,
                        fields: IndexVec::from(vec![
                            FieldDescriptor {
                                key: FieldKey::Name(s_buf),
                                ty: usize_ty,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(s_len),
                                ty: usize_ty,
                                offset: 8,
                            },
                        ]),
                        meta: StructMeta {
                            candidate: StructCandidate::Vec(HeapAllocator::Global),
                            ..StructMeta::default()
                        },
                    },
                },
                12,
                true,
                None,
            ));
            interns.types.insert(mk_desc(
                mut_ref_vec,
                TypeKind::Reference {
                    mutable: true,
                    pointee: vec_u16_ty,
                },
                4,
                false,
                Some(PointerForm::Thin),
            ));
            interns.types.insert(mk_desc(
                range_ty,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 3,
                        local_hash: 3,
                    },
                    args: vec![usize_ty],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_range,
                        fields: IndexVec::from(vec![
                            FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: usize_ty,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Index(1),
                                ty: usize_ty,
                                offset: 4,
                            },
                        ]),
                        meta: StructMeta::default(),
                    },
                },
                8,
                false,
                None,
            ));
            interns.types.insert(mk_desc(
                mut_ref_usize,
                TypeKind::Reference {
                    mutable: true,
                    pointee: usize_ty,
                },
                4,
                false,
                Some(PointerForm::Thin),
            ));
            interns.types.insert(mk_desc(
                opt_usize_ty,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 4,
                        local_hash: 4,
                    },
                    args: vec![usize_ty],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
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
                                    ty: usize_ty,
                                    offset: 4,
                                }]),
                            },
                        ]),
                        tag_layout: EnumTagLayout::None,
                        result_ok_variant: None,
                        tag_key: None,
                        meta: EnumMeta::default(),
                    },
                },
                8,
                false,
                None,
            ));

            let len_encoded = Descriptor {
                op: JsOp::Get {
                    root: MemberRoot::Argument,
                    return_kind: ReturnKind::Plain,
                },
                name: "length".to_owned(),
                slots: BTreeMap::new(),
            }
            .encode();
            let cc_encoded = Descriptor {
                op: JsOp::Method {
                    root: MemberRoot::Argument,
                    return_kind: ReturnKind::Plain,
                    variadic: false,
                },
                name: "charCodeAt".to_owned(),
                slots: BTreeMap::new(),
            }
            .encode();
            let len_desc =
                interns.intern_bytes(len_encoded.strip_prefix(PREFIX).unwrap().as_bytes());
            let cc_desc = interns.intern_bytes(cc_encoded.strip_prefix(PREFIX).unwrap().as_bytes());
            let dummy_ref = DirectItemRef {
                item: test_item(100),
                link_name: interns.intern_str("dummy"),
            };
            Self {
                interns,
                u16_ty,
                usize_ty,
                bool_ty,
                js_val_ty,
                vec_u16_ty,
                mut_ref_vec,
                range_ty,
                mut_ref_usize,
                opt_usize_ty,
                len_desc,
                cc_desc,
                dummy_ref,
            }
        }
    }

    #[derive(Clone, Copy)]
    enum EntryDagCase {
        Valid,
        ValidInlinedVecLen,
        UnboundedCap,
        UnboundedReserve,
        NonZeroArmStart,
        EntryCycle,
    }

    fn emit_entry_dag_loop(
        fx: &EntryDagCollectorFixture,
        fb: &mut FuncBuilder,
        (hdr, body, exit): (RBlockId, RBlockId, RBlockId),
        p0: ValueId,
        vec_v: ValueId,
        range_param: ValueId,
    ) {
        use mires_jir_ssa::repr::{BlockTarget, RTerm, SwitchCase};
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::HostPayload;

        let o0 = OriginId(0);
        let start_ptr = fb.op(
            hdr,
            OpKind::BorrowView {
                root: Root::Value(range_param),
                path: vec![Proj::Field {
                    field: 0,
                    ty: fx.usize_ty,
                }],
                mutable: true,
            },
            fx.mut_ref_usize,
            o0,
        );
        let idx = fb.op(hdr, OpKind::Deref(start_ptr), fx.usize_ty, o0);
        let end = fb.op(
            hdr,
            OpKind::Field {
                base: range_param,
                variant: None,
                field: 1,
            },
            fx.usize_ty,
            o0,
        );
        let loop_cmp = fb.op(
            hdr,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: idx,
                r: end,
                ty: fx.usize_ty,
            },
            fx.bool_ty,
            o0,
        );
        fb.terminate(
            hdr,
            RTerm::Switch {
                scrut: loop_cmp,
                scrut_ty: fx.bool_ty,
                cases: vec![SwitchCase {
                    value: 0,
                    target: BlockTarget::new(exit, Vec::new()),
                }],
                default: BlockTarget::new(body, Vec::new()),
            },
        );

        let one = fb.op(
            body,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            fx.usize_ty,
            o0,
        );
        let next_idx = fb.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: idx,
                r: one,
                ty: fx.usize_ty,
            },
            fx.usize_ty,
            o0,
        );
        fb.effect(
            body,
            OpKind::StoreThrough {
                ptr: start_ptr,
                v: next_idx,
            },
            o0,
        );
        let unit = fb.op(
            body,
            OpKind::Host {
                payload: HostPayload::Extern(fx.cc_desc),
                args: vec![p0, idx],
            },
            fx.u16_ty,
            o0,
        );
        let vref_push = fb.op(
            body,
            OpKind::BorrowView {
                root: Root::Value(vec_v),
                path: Vec::new(),
                mutable: true,
            },
            fx.mut_ref_vec,
            o0,
        );
        fb.effect(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: fx.dummy_ref.item,
                    link_name: fx.dummy_ref.link_name,
                },
                args: vec![vref_push, unit],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
            },
            o0,
        );
        fb.terminate(body, RTerm::Goto(BlockTarget::new(hdr, Vec::new())));
        fb.terminate(exit, RTerm::Return(Some(vec_v)));
    }

    #[expect(
        clippy::too_many_lines,
        reason = "synthetic two-diamond SSA fixture for size-hint entry-region collector tests"
    )]
    fn build_entry_dag_collector(fx: &EntryDagCollectorFixture, case: EntryDagCase) -> Func {
        use mires_jir_ssa::repr::{BlockTarget, RTerm, SwitchCase};
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::HostPayload;

        let o0 = OriginId(0);
        let mut fb = FuncBuilder::new(test_item(7), test_sig(vec![fx.js_val_ty], fx.vec_u16_ty));
        let b0 = FuncBuilder::ENTRY;
        let b_lt1 = fb.block();
        let b_ge1 = fb.block();
        let b_join1 = fb.block();
        let b_lt2 = fb.block();
        let b_ge2 = fb.block();
        let b_join2 = fb.block();
        let hdr = fb.block();
        let body = fb.block();
        let exit = fb.block();

        let p0 = fb.param(fx.js_val_ty, o0);
        let len_v = fb.op(
            b0,
            OpKind::Host {
                payload: HostPayload::Extern(fx.len_desc),
                args: vec![p0],
            },
            fx.usize_ty,
            o0,
        );
        let zero = fb.op(
            b0,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            fx.usize_ty,
            o0,
        );
        let one_b0 = fb.op(
            b0,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            fx.usize_ty,
            o0,
        );
        let range_init = fb.op(
            b0,
            OpKind::Aggregate {
                ty: fx.range_ty,
                variant: 0,
                active_field: None,
                fields: vec![zero, len_v],
            },
            fx.range_ty,
            o0,
        );
        let cmp1 = fb.op(
            b0,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: zero,
                r: len_v,
                ty: fx.usize_ty,
            },
            fx.bool_ty,
            o0,
        );
        fb.terminate(
            b0,
            RTerm::Switch {
                scrut: cmp1,
                scrut_ty: fx.bool_ty,
                cases: vec![SwitchCase {
                    value: 0,
                    target: BlockTarget::new(b_ge1, Vec::new()),
                }],
                default: BlockTarget::new(b_lt1, Vec::new()),
            },
        );

        // Diamond 1: `Some(len - 0)` vs `Some(0)` -> `Vec::with_capacity(hint1)`.
        let diff1 = fb.op(
            b_lt1,
            OpKind::Binary {
                op: BinaryOp::Sub,
                l: len_v,
                r: zero,
                ty: fx.usize_ty,
            },
            fx.usize_ty,
            o0,
        );
        let some1 = fb.op(
            b_lt1,
            OpKind::Aggregate {
                ty: fx.opt_usize_ty,
                variant: 1,
                active_field: None,
                fields: vec![diff1],
            },
            fx.opt_usize_ty,
            o0,
        );
        fb.terminate(
            b_lt1,
            RTerm::Goto(BlockTarget::new(b_join1, vec![some1, range_init])),
        );

        let alt_range = if matches!(case, EntryDagCase::NonZeroArmStart) {
            fb.op(
                b_ge1,
                OpKind::Aggregate {
                    ty: fx.range_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![one_b0, len_v],
                },
                fx.range_ty,
                o0,
            )
        } else {
            range_init
        };
        let some0 = fb.op(
            b_ge1,
            OpKind::Aggregate {
                ty: fx.opt_usize_ty,
                variant: 1,
                active_field: None,
                fields: vec![zero],
            },
            fx.opt_usize_ty,
            o0,
        );
        fb.terminate(
            b_ge1,
            RTerm::Goto(BlockTarget::new(b_join1, vec![some0, alt_range])),
        );

        let hint1_opt = fb.block_param(b_join1, fx.opt_usize_ty, o0);
        let range_param = fb.block_param(b_join1, fx.range_ty, o0);
        let hint1 = fb.op(
            b_join1,
            OpKind::Field {
                base: hint1_opt,
                variant: Some(1),
                field: 0,
            },
            fx.usize_ty,
            o0,
        );
        let cap_arg = if matches!(case, EntryDagCase::UnboundedCap) {
            fb.op(
                b_join1,
                OpKind::Const(ConstTree::Scalar {
                    bits: u128::from(u32::MAX),
                    width: IntWidth::W32,
                }),
                fx.usize_ty,
                o0,
            )
        } else {
            hint1
        };
        let vec_v = fb.op(
            b_join1,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: fx.dummy_ref.item,
                    link_name: fx.dummy_ref.link_name,
                },
                args: vec![cap_arg],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecWithCapacity),
            },
            fx.vec_u16_ty,
            o0,
        );

        // Diamond 2: second size-hint branch feeding `NativeVecReserve(&mut vec, vec_len, hint2)`.
        let r_start = fb.op(
            b_join1,
            OpKind::Field {
                base: range_param,
                variant: None,
                field: 0,
            },
            fx.usize_ty,
            o0,
        );
        let r_end = fb.op(
            b_join1,
            OpKind::Field {
                base: range_param,
                variant: None,
                field: 1,
            },
            fx.usize_ty,
            o0,
        );
        let cmp2 = fb.op(
            b_join1,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: r_start,
                r: r_end,
                ty: fx.usize_ty,
            },
            fx.bool_ty,
            o0,
        );
        fb.terminate(
            b_join1,
            RTerm::Switch {
                scrut: cmp2,
                scrut_ty: fx.bool_ty,
                cases: vec![SwitchCase {
                    value: 0,
                    target: BlockTarget::new(b_ge2, Vec::new()),
                }],
                default: BlockTarget::new(b_lt2, Vec::new()),
            },
        );

        let diff2 = fb.op(
            b_lt2,
            OpKind::Binary {
                op: BinaryOp::SubUnchecked,
                l: r_end,
                r: r_start,
                ty: fx.usize_ty,
            },
            fx.usize_ty,
            o0,
        );
        fb.terminate(b_lt2, RTerm::Goto(BlockTarget::new(b_join2, vec![diff2])));
        if matches!(case, EntryDagCase::EntryCycle) {
            fb.terminate(b_ge2, RTerm::Goto(BlockTarget::new(b_ge2, Vec::new())));
        } else {
            fb.terminate(b_ge2, RTerm::Goto(BlockTarget::new(b_join2, vec![zero])));
        }

        let hint2 = fb.block_param(b_join2, fx.usize_ty, o0);
        let reserve_add = if matches!(case, EntryDagCase::UnboundedReserve) {
            fb.op(
                b_join2,
                OpKind::Const(ConstTree::Scalar {
                    bits: u128::from(u32::MAX),
                    width: IntWidth::W32,
                }),
                fx.usize_ty,
                o0,
            )
        } else {
            hint2
        };
        let vref_res = fb.op(
            b_join2,
            OpKind::BorrowView {
                root: Root::Value(vec_v),
                path: Vec::new(),
                mutable: true,
            },
            fx.mut_ref_vec,
            o0,
        );
        let cur_len = if matches!(case, EntryDagCase::ValidInlinedVecLen) {
            let vec_deref = fb.op(b_join2, OpKind::Deref(vref_res), fx.vec_u16_ty, o0);
            fb.op(
                b_join2,
                OpKind::Field {
                    base: vec_deref,
                    variant: None,
                    field: 1,
                },
                fx.usize_ty,
                o0,
            )
        } else {
            fb.op(
                b_join2,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: fx.dummy_ref.item,
                        link_name: fx.dummy_ref.link_name,
                    },
                    args: vec![vref_res],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::VecLen),
                },
                fx.usize_ty,
                o0,
            )
        };
        fb.effect(
            b_join2,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: fx.dummy_ref.item,
                    link_name: fx.dummy_ref.link_name,
                },
                args: vec![vref_res, cur_len, reserve_add],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecReserve),
            },
            o0,
        );
        fb.terminate(b_join2, RTerm::Goto(BlockTarget::new(hdr, Vec::new())));

        emit_entry_dag_loop(fx, &mut fb, (hdr, body, exit), p0, vec_v, range_param);
        fb.finish()
    }

    #[test]
    fn host_string_code_units_collect_handles_entry_size_hint_diamonds_and_rejects_unsafe_entries()
    {
        let fx = EntryDagCollectorFixture::new();
        assert!(
            is_host_string_code_units_collect(
                &build_entry_dag_collector(&fx, EntryDagCase::Valid),
                &fx.interns.types,
                &fx.interns,
            ),
            "size-hint diamonds + entry block-param Range slot must be recognized"
        );
        assert!(
            is_host_string_code_units_collect(
                &build_entry_dag_collector(&fx, EntryDagCase::ValidInlinedVecLen),
                &fx.interns.types,
                &fx.interns,
            ),
            "inlined Vec.len field read feeding NativeVecReserve must be recognized"
        );
        assert!(
            !is_host_string_code_units_collect(
                &build_entry_dag_collector(&fx, EntryDagCase::UnboundedCap),
                &fx.interns.types,
                &fx.interns,
            ),
            "unbounded Vec::with_capacity(u32::MAX) must fail closed"
        );
        assert!(
            !is_host_string_code_units_collect(
                &build_entry_dag_collector(&fx, EntryDagCase::UnboundedReserve),
                &fx.interns.types,
                &fx.interns,
            ),
            "unbounded Vec::reserve(u32::MAX) must fail closed"
        );
        assert!(
            !is_host_string_code_units_collect(
                &build_entry_dag_collector(&fx, EntryDagCase::NonZeroArmStart),
                &fx.interns.types,
                &fx.interns,
            ),
            "entry diamond arm initializing Range.start to 1 must fail closed"
        );
        assert!(
            !is_host_string_code_units_collect(
                &build_entry_dag_collector(&fx, EntryDagCase::EntryCycle),
                &fx.interns.types,
                &fx.interns,
            ),
            "entry-region cycle must fail closed"
        );
    }

    #[test]
    fn compute_utf16_str_plan_enqueues_host_owned_closure_drop_glue() {
        use crate::analysis::heap::HeapPlan;
        use crate::item::{LinkItem, LinkJir};
        use crate::opts::Opts;
        use crate::plan::native_types::ReprOutcome;
        use mires_object::index_vec::IndexVec;
        use mires_object::item::{AllocatorProvider, ItemKind, ItemMap, Linkage, OptimizationInfo};
        use mires_object::jir::interns::StrId;
        use mires_object::jir::summary::ItemSummary;
        use mires_object::jir::types::DropKind;
        use mires_object::jir::FnBody;
        use std::sync::Arc;

        let mut interns = Interns::new();
        let o0 = OriginId(0);
        let unit_ty = TypeId(1);
        let u16_ty = TypeId(2);
        let slice_u16 = TypeId(3);
        let ref_slice_u16 = TypeId(4);
        let js_val_ty = TypeId(5);
        let closure_ty = TypeId(6);
        let mut_ref_closure = TypeId(7);
        let str_ty = TypeId(8);
        let ref_str = TypeId(9);

        let closure_def = DefinitionId {
            crate_id: 1,
            local_hash: 77,
        };
        let closure_item = ItemId {
            definition: closure_def,
            instantiation: closure_ty.0,
        };

        interns.types.insert(mk_desc(
            unit_ty,
            TypeKind::Tuple(Vec::new()),
            0,
            false,
            None,
        ));
        interns.types.insert(mk_desc(
            u16_ty,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W16,
            },
            2,
            false,
            None,
        ));
        interns
            .types
            .insert(mk_desc(slice_u16, TypeKind::Slice(u16_ty), 0, true, None));
        interns.types.insert(mk_desc(
            ref_slice_u16,
            TypeKind::Reference {
                pointee: slice_u16,
                mutable: false,
            },
            8,
            false,
            Some(PointerForm::FatSlice),
        ));
        let js_desc = mk_desc(js_val_ty, TypeKind::Opaque, 4, false, None);
        interns.types.insert(js_desc);
        let mut closure_desc = mk_desc(
            closure_ty,
            TypeKind::Closure {
                def: closure_def,
                upvars: Vec::new(),
                fn_pointer_shim: None,
            },
            4,
            true,
            None,
        );
        closure_desc.layout = LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap())
            .with_drop(DropKind::Structural);
        interns.types.insert(closure_desc);
        interns.types.insert(mk_desc(
            mut_ref_closure,
            TypeKind::Reference {
                pointee: closure_ty,
                mutable: true,
            },
            4,
            false,
            Some(PointerForm::Slot),
        ));
        interns
            .types
            .insert(mk_desc(str_ty, TypeKind::Str, 0, true, None));
        interns.types.insert(mk_desc(
            ref_str,
            TypeKind::Reference {
                pointee: str_ty,
                mutable: false,
            },
            8,
            false,
            Some(PointerForm::FatSlice),
        ));

        let marker_section = interns.intern_str("mires.host.fnmut");
        let str_from_utf16_name = interns.intern_str("std_str_from_utf16");

        // Root function: triggers profitability win (`StrFromUtf16`) and passes a droppable
        // closure to a `Host` marker (`mires.host.fnmut`).
        let mut root_fb = FuncBuilder::new(test_item(10), test_sig(vec![], js_val_ty));
        let b0 = FuncBuilder::ENTRY;
        let cl = root_fb.op(
            b0,
            OpKind::Aggregate {
                ty: closure_ty,
                variant: 0,
                active_field: None,
                fields: Vec::new(),
            },
            closure_ty,
            o0,
        );
        let empty_u16 = root_fb.op(
            b0,
            OpKind::Const(ConstTree::Slice(Vec::new())),
            ref_slice_u16,
            o0,
        );
        let _ = root_fb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: test_item(11),
                    link_name: str_from_utf16_name,
                },
                args: vec![empty_u16],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::StrFromUtf16),
            },
            ref_str,
            o0,
        );
        let cb = root_fb.op(
            b0,
            OpKind::Host {
                payload: HostPayload::Marker {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: 88,
                    },
                    section: marker_section,
                    helpers: Vec::new(),
                },
                args: vec![cl],
            },
            js_val_ty,
            o0,
        );
        root_fb.terminate(b0, RTerm::Return(Some(cb)));
        let root_func = root_fb.finish();

        // Closure body and closure drop glue (referenced ONLY through the host marker!).
        let mut cl_fb = FuncBuilder::new(closure_item, test_sig(vec![mut_ref_closure], unit_ty));
        let _ = cl_fb.param(mut_ref_closure, o0);
        cl_fb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let cl_func = cl_fb.finish();

        let mut dg_fb = FuncBuilder::new(test_item(12), test_sig(vec![mut_ref_closure], unit_ty));
        let _ = dg_fb.param(mut_ref_closure, o0);
        dg_fb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let dg_func = dg_fb.finish();

        let interns_arc = Arc::new(interns);
        let mk_item =
            |name: &str, func: &Func, linkage: Linkage, semantic: BodySemantic| -> LinkItem {
                let fb = FnBody {
                    item: func.item,
                    signature: func.sig.clone(),
                    semantic,
                    locals: IndexVec::new(),
                    blocks: IndexVec::new(),
                };
                let summary = ItemSummary::synthetic_available(JsName::from(name), Some(func.item))
                    .with_linkage(linkage.clone());
                LinkItem {
                    name: JsName::from(name),
                    kind: ItemKind::Fn,
                    js: String::new(),
                    refs: BTreeSet::new(),
                    zombies: Vec::new(),
                    linkage,
                    debug_path: name.to_owned(),
                    crate_name: "test".to_owned(),
                    map: ItemMap::default(),
                    dts: None,
                    optimization: OptimizationInfo::default(),
                    allocator_provider: AllocatorProvider::Default,
                    synthesized: None,
                    jir: LinkJir::from_decoded(
                        summary,
                        Body::Function(fb),
                        mires_object::jir::origin::OriginTable::empty(StrId(0)),
                        Arc::clone(&interns_arc),
                    ),
                }
            };

        let root_name = JsName::from("root_fn");
        let cl_name = JsName::from("closure_body");
        let dg_name = JsName::from("closure_drop_glue");

        let mut table = BTreeMap::new();
        table.insert(
            root_name.clone(),
            mk_item(
                "root_fn",
                &root_func,
                Linkage::rooted(root_name.clone()),
                BodySemantic::Ordinary,
            ),
        );
        table.insert(
            cl_name.clone(),
            mk_item(
                "closure_body",
                &cl_func,
                Linkage::internal(),
                BodySemantic::Ordinary,
            ),
        );
        table.insert(
            dg_name.clone(),
            mk_item(
                "closure_drop_glue",
                &dg_func,
                Linkage::internal(),
                BodySemantic::DropGlue {
                    ty: closure_ty,
                    loop_bound: mires_object::jir::semantic::DropGlueLoop::General,
                },
            ),
        );

        let mut funcs: BTreeMap<JsName, Result<&Func, Decline>> = BTreeMap::new();
        funcs.insert(root_name, Ok(&root_func));
        funcs.insert(cl_name, Ok(&cl_func));
        funcs.insert(dg_name.clone(), Ok(&dg_func));
        let live: BTreeSet<JsName> = table.keys().cloned().collect();

        let heap = HeapPlan::default()
            .with_native_vec(true)
            .with_native_string(true)
            .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::None);
        let opts = Opts::default().with_optimized();
        let mut repr = ReprOutcome::default();

        let plan = compute_utf16_str_plan(&table, &funcs, &repr, &live, &heap, false, &opts);
        assert!(plan.enabled, "Utf16StrPlan should enable on StrFromUtf16");
        assert!(
            plan.reachable.contains(&dg_name),
            "host marker drop glue must be enqueued in Utf16StrPlan reachability"
        );
        install_utf16_str_stub_bodies(&plan, &funcs, &live, &mut repr);
        assert!(
            !repr.bodies.contains_key(&dg_name),
            "reachable host marker drop glue must NOT be overwritten with unreachable Utf16Str trap"
        );
    }

    fn insert_u16_array_types(
        interns: &mut Interns,
        u16_ty: TypeId,
        base_id: u128,
        length: u64,
    ) -> (TypeId, TypeId, TypeId, TypeId, TypeId) {
        let arr_ty = TypeId(base_id);
        let ref_arr = TypeId(base_id + 1);
        let mut_ref_arr = TypeId(base_id + 2);
        let raw_const_arr = TypeId(base_id + 3);
        let raw_mut_arr = TypeId(base_id + 4);
        interns.types.insert(mk_desc(
            arr_ty,
            TypeKind::Array {
                element: u16_ty,
                length,
            },
            length * 2,
            true,
            None,
        ));
        interns.types.insert(mk_desc(
            ref_arr,
            TypeKind::Reference {
                mutable: false,
                pointee: arr_ty,
            },
            4,
            false,
            Some(PointerForm::Thin),
        ));
        interns.types.insert(mk_desc(
            mut_ref_arr,
            TypeKind::Reference {
                mutable: true,
                pointee: arr_ty,
            },
            4,
            false,
            Some(PointerForm::Thin),
        ));
        interns.types.insert(mk_desc(
            raw_const_arr,
            TypeKind::RawPointer {
                mutable: false,
                pointee: arr_ty,
            },
            4,
            false,
            Some(PointerForm::Slot),
        ));
        interns.types.insert(mk_desc(
            raw_mut_arr,
            TypeKind::RawPointer {
                mutable: true,
                pointee: arr_ty,
            },
            4,
            false,
            Some(PointerForm::Slot),
        ));
        (arr_ty, ref_arr, mut_ref_arr, raw_const_arr, raw_mut_arr)
    }

    #[test]
    fn utf16_chains_allow_ro_array_unsize_and_as_chunks_and_reject_mut_forms() {
        let mut interns = Interns::new();
        let (u16_ty, usize_ty, bool_ty, slice_u16, ref_slice_u16, ptr_u16) =
            make_u16_types(&mut interns);
        let mut_ref_slice_u16 = make_mut_ref_slice_u16(&mut interns, slice_u16);
        let o0 = OriginId(0);

        let (_, ref_arr0_u16, _, raw_const_arr0_u16, _) =
            insert_u16_array_types(&mut interns, u16_ty, 40, 0);
        let (_, ref_arr1_u16, _, _, _) = insert_u16_array_types(&mut interns, u16_ty, 50, 1);
        let (_, _, mut_ref_arr2_u16, raw_const_arr2_u16, raw_mut_arr2_u16) =
            insert_u16_array_types(&mut interns, u16_ty, 60, 2);

        let raw_const_slice_u16 = TypeId(70);
        let raw_mut_slice_u16 = TypeId(71);
        interns.types.insert(mk_desc(
            raw_const_slice_u16,
            TypeKind::RawPointer {
                mutable: false,
                pointee: slice_u16,
            },
            8,
            false,
            Some(PointerForm::FatSlice),
        ));
        interns.types.insert(mk_desc(
            raw_mut_slice_u16,
            TypeKind::RawPointer {
                mutable: true,
                pointee: slice_u16,
            },
            8,
            false,
            Some(PointerForm::FatSlice),
        ));

        let check_cast = |from_ty: TypeId, to_ty: TypeId, kind: CastKind| {
            let mut fb = FuncBuilder::new(test_item(200), test_sig(vec![from_ty], usize_ty));
            let b0 = FuncBuilder::ENTRY;
            let p0 = fb.param(from_ty, o0);
            let _ = fb.op(
                b0,
                OpKind::Cast {
                    kind,
                    v: p0,
                    from: from_ty,
                    to: to_ty,
                },
                to_ty,
                o0,
            );
            let z = fb.op(
                b0,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                usize_ty,
                o0,
            );
            fb.terminate(b0, RTerm::Return(Some(z)));
            analyze_func_utf16_chains(&fb.finish(), &interns.types, &interns)
        };

        // Positive: immutable `&[u16; 1] -> &[u16]` and `&[u16; 0] -> &[u16]` array unsizing.
        assert_eq!(
            check_cast(ref_arr1_u16, ref_slice_u16, CastKind::PointerCoercion).illegal_reason,
            None,
            "immutable &[u16; 1] -> &[u16] PointerCoercion must be accepted"
        );
        assert_eq!(
            check_cast(ref_arr0_u16, ref_slice_u16, CastKind::PointerCoercion).illegal_reason,
            None,
            "immutable &[u16; 0] -> &[u16] PointerCoercion must be accepted"
        );

        // Positive: read-only `as_chunks::<2>()` casts (`*const [u16] -> *const [u16; 2]` and
        // `*const u16 -> *const [u16; 2]`).
        assert_eq!(
            check_cast(raw_const_slice_u16, raw_const_arr2_u16, CastKind::PtrToPtr).illegal_reason,
            None,
            "read-only *const [u16] -> *const [u16; 2] (as_chunks) must be accepted"
        );
        assert_eq!(
            check_cast(ptr_u16, raw_const_arr2_u16, CastKind::PtrToPtr).illegal_reason,
            None,
            "read-only *const u16 -> *const [u16; 2] must be accepted"
        );

        // Negative: mutable array-to-slice unsizing and mutable/zero-width chunk casts fail closed.
        for (label, from_ty, to_ty, kind) in [
            (
                "&mut [u16; 2] -> &mut [u16]",
                mut_ref_arr2_u16,
                mut_ref_slice_u16,
                CastKind::PointerCoercion,
            ),
            (
                "*const [u16] -> *mut [u16; 2]",
                raw_const_slice_u16,
                raw_mut_arr2_u16,
                CastKind::PtrToPtr,
            ),
            (
                "*mut [u16] -> *const [u16; 2]",
                raw_mut_slice_u16,
                raw_const_arr2_u16,
                CastKind::PtrToPtr,
            ),
            (
                "*mut [u16] -> *mut [u16; 2]",
                raw_mut_slice_u16,
                raw_mut_arr2_u16,
                CastKind::PtrToPtr,
            ),
            (
                "*const [u16] -> *const [u16; 0]",
                raw_const_slice_u16,
                raw_const_arr0_u16,
                CastKind::PtrToPtr,
            ),
        ] {
            assert!(
                check_cast(from_ty, to_ty, kind).illegal_reason.is_some(),
                "{label} must fail closed"
            );
        }

        // Negative: comparing raw pointers across a `*const [u16; 2]` boundary must fail closed.
        let mut eq_fb = FuncBuilder::new(test_item(201), test_sig(vec![ref_slice_u16], bool_ty));
        let b0 = FuncBuilder::ENTRY;
        let sl = eq_fb.param(ref_slice_u16, o0);
        let p_a = eq_fb.op(
            b0,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: sl,
                from: ref_slice_u16,
                to: ptr_u16,
            },
            ptr_u16,
            o0,
        );
        let p_chunk = eq_fb.op(
            b0,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: p_a,
                from: ptr_u16,
                to: raw_const_arr2_u16,
            },
            raw_const_arr2_u16,
            o0,
        );
        let p_b = eq_fb.op(
            b0,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: p_chunk,
                from: raw_const_arr2_u16,
                to: ptr_u16,
            },
            ptr_u16,
            o0,
        );
        let cmp = eq_fb.op(
            b0,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: p_a,
                r: p_b,
                ty: ptr_u16,
            },
            bool_ty,
            o0,
        );
        eq_fb.terminate(b0, RTerm::Return(Some(cmp)));
        assert!(
            analyze_func_utf16_chains(&eq_fb.finish(), &interns.types, &interns)
                .illegal_reason
                .is_some(),
            "cross-representation pointer cast back from *const [u16; 2] must fail closed"
        );
    }

    struct AppendOnlyUtf16Fixture {
        interns: Interns,
        u16_ty: TypeId,
        usize_ty: TypeId,
        bool_ty: TypeId,
        unit_ty: TypeId,
        ref_slice_u16: TypeId,
        mut_ref_slice_u16: TypeId,
        vec_u16_ty: TypeId,
        ref_vec_u16: TypeId,
        mut_ref_vec_u16: TypeId,
        vec_vec_u16_ty: TypeId,
        map_ty: TypeId,
        set_ty: TypeId,
        arr1_u16: TypeId,
        ref_arr1_u16: TypeId,
        raw_const_slice_u16: TypeId,
        raw_const_arr2_u16: TypeId,
        ref_str: TypeId,
        encode_utf16_ty: TypeId,
        mut_ref_encode_utf16: TypeId,
        raw_encode_utf16: TypeId,
        opt_u16_ty: TypeId,
        mut_ref_u16: TypeId,
        sym_vec_new: mires_object::jir::interns::StrId,
        sym_vec_push: mires_object::jir::interns::StrId,
        sym_vec_as_slice: mires_object::jir::interns::StrId,
        sym_vec_clone: mires_object::jir::interns::StrId,
        sym_vec_from_elem: mires_object::jir::interns::StrId,
        sym_str_encode_utf16: mires_object::jir::interns::StrId,
        sym_encode_utf16_next: mires_object::jir::interns::StrId,
        sym_encode_utf16_clone: mires_object::jir::interns::StrId,
        sym_vec_index_mut: mires_object::jir::interns::StrId,
        sym_vec_as_mut_slice: mires_object::jir::interns::StrId,
        sym_proto: mires_object::jir::interns::StrId,
    }

    impl AppendOnlyUtf16Fixture {
        fn new() -> Self {
            use mires_object::jir::types::FieldDescriptor;

            let mut interns = Interns::new();
            let (u16_ty, usize_ty, bool_ty, slice_u16, ref_slice_u16, _ptr_u16) =
                make_u16_types(&mut interns);
            let mut_ref_slice_u16 = make_mut_ref_slice_u16(&mut interns, slice_u16);
            let (arr1_u16, ref_arr1_u16, _, _, _) =
                insert_u16_array_types(&mut interns, u16_ty, 80, 1);
            let (_, _, _, raw_const_arr2_u16, _) =
                insert_u16_array_types(&mut interns, u16_ty, 90, 2);

            let (
                unit_ty,
                vec_u16_ty,
                ref_vec_u16,
                mut_ref_vec_u16,
                vec_vec_u16_ty,
                map_ty,
                set_ty,
                raw_const_slice_u16,
                str_ty,
                ref_str,
                encode_utf16_ty,
                mut_ref_encode_utf16,
                raw_encode_utf16,
                opt_u16_ty,
                mut_ref_u16,
            ) = (
                TypeId(100),
                TypeId(101),
                TypeId(102),
                TypeId(103),
                TypeId(104),
                TypeId(105),
                TypeId(106),
                TypeId(107),
                TypeId(108),
                TypeId(109),
                TypeId(110),
                TypeId(111),
                TypeId(112),
                TypeId(113),
                TypeId(114),
            );

            let s_vec = interns.intern_str("Vec");
            let s_buf = interns.intern_str("buf");
            let s_len = interns.intern_str("len");

            interns.types.insert(mk_desc(
                unit_ty,
                TypeKind::Tuple(Vec::new()),
                0,
                false,
                None,
            ));
            for (tid, elem, hash) in [(vec_u16_ty, u16_ty, 10), (vec_vec_u16_ty, vec_u16_ty, 11)] {
                interns.types.insert(mk_desc(
                    tid,
                    TypeKind::Adt {
                        def: DefinitionId {
                            crate_id: 2,
                            local_hash: hash,
                        },
                        args: vec![elem],
                        abi: NominalAbi::Rust,
                        boundary: PinnedBoundary::None,
                        kind: AdtKind::Struct {
                            name: s_vec,
                            fields: IndexVec::from(vec![
                                FieldDescriptor {
                                    key: FieldKey::Name(s_buf),
                                    ty: usize_ty,
                                    offset: 0,
                                },
                                FieldDescriptor {
                                    key: FieldKey::Name(s_len),
                                    ty: usize_ty,
                                    offset: 8,
                                },
                            ]),
                            meta: StructMeta {
                                candidate: StructCandidate::Vec(HeapAllocator::Global),
                                ..StructMeta::default()
                            },
                        },
                    },
                    12,
                    true,
                    None,
                ));
            }
            for (tid, mutable, pointee, form) in [
                (ref_vec_u16, false, vec_u16_ty, PointerForm::Thin),
                (mut_ref_vec_u16, true, vec_u16_ty, PointerForm::Thin),
                (ref_str, false, str_ty, PointerForm::FatSlice),
                (
                    mut_ref_encode_utf16,
                    true,
                    encode_utf16_ty,
                    PointerForm::Thin,
                ),
                (mut_ref_u16, true, u16_ty, PointerForm::Slot),
            ] {
                interns.types.insert(mk_desc(
                    tid,
                    TypeKind::Reference { mutable, pointee },
                    if form == PointerForm::FatSlice { 8 } else { 4 },
                    false,
                    Some(form),
                ));
            }
            interns
                .types
                .insert(mk_desc(map_ty, TypeKind::Opaque, 4, true, None));
            interns
                .types
                .insert(mk_desc(set_ty, TypeKind::Opaque, 4, true, None));
            interns.types.insert(mk_desc(
                raw_const_slice_u16,
                TypeKind::RawPointer {
                    mutable: false,
                    pointee: slice_u16,
                },
                8,
                false,
                Some(PointerForm::FatSlice),
            ));
            interns
                .types
                .insert(mk_desc(str_ty, TypeKind::Str, 0, true, None));
            Self::insert_encode_utf16_and_opt_types(
                &mut interns,
                u16_ty,
                usize_ty,
                encode_utf16_ty,
                raw_encode_utf16,
                opt_u16_ty,
            );

            let sym_vec_new = interns.intern_str("std_vec_u16_new");
            let sym_vec_push = interns.intern_str("std_vec_u16_push");
            let sym_vec_as_slice = interns.intern_str("std_vec_u16_as_slice");
            let sym_vec_clone = interns.intern_str("std_vec_u16_clone");
            let sym_vec_from_elem = interns.intern_str("std_vec_vec_u16_from_elem");
            let sym_str_encode_utf16 = interns.intern_str("std_str_encode_utf16");
            let sym_encode_utf16_next = interns.intern_str("std_encode_utf16_next_fallback");
            let sym_encode_utf16_clone = interns.intern_str("std_encode_utf16_clone");
            let sym_vec_index_mut = interns.intern_str("std_vec_u16_index_mut");
            let sym_vec_as_mut_slice = interns.intern_str("std_vec_u16_as_mut_slice");
            let sym_proto = interns.intern_str("__proto__");

            Self {
                interns,
                u16_ty,
                usize_ty,
                bool_ty,
                unit_ty,
                ref_slice_u16,
                mut_ref_slice_u16,
                vec_u16_ty,
                ref_vec_u16,
                mut_ref_vec_u16,
                vec_vec_u16_ty,
                map_ty,
                set_ty,
                arr1_u16,
                ref_arr1_u16,
                raw_const_slice_u16,
                raw_const_arr2_u16,
                ref_str,
                encode_utf16_ty,
                mut_ref_encode_utf16,
                raw_encode_utf16,
                opt_u16_ty,
                mut_ref_u16,
                sym_vec_new,
                sym_vec_push,
                sym_vec_as_slice,
                sym_vec_clone,
                sym_vec_from_elem,
                sym_str_encode_utf16,
                sym_encode_utf16_next,
                sym_encode_utf16_clone,
                sym_vec_index_mut,
                sym_vec_as_mut_slice,
                sym_proto,
            }
        }

        fn insert_encode_utf16_and_opt_types(
            interns: &mut Interns,
            u16_ty: TypeId,
            usize_ty: TypeId,
            encode_utf16_ty: TypeId,
            raw_encode_utf16: TypeId,
            opt_u16_ty: TypeId,
        ) {
            use mires_object::jir::types::{
                EnumMeta, EnumTagLayout, FieldDescriptor, VariantDescriptor, WireEnumRepr,
            };

            let s_encode_utf16 = interns.intern_str("EncodeUtf16");
            let s_chars = interns.intern_str("chars");
            let s_extra = interns.intern_str("extra");
            let s_none = interns.intern_str("None");
            let s_some = interns.intern_str("Some");
            let s_0 = interns.intern_str("_0");

            interns.types.insert(mk_desc(
                encode_utf16_ty,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 3,
                        local_hash: 20,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_encode_utf16,
                        fields: IndexVec::from(vec![
                            FieldDescriptor {
                                key: FieldKey::Name(s_chars),
                                ty: usize_ty,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(s_extra),
                                ty: u16_ty,
                                offset: 4,
                            },
                        ]),
                        meta: StructMeta::default(),
                    },
                },
                8,
                true,
                None,
            ));
            interns.types.insert(mk_desc(
                raw_encode_utf16,
                TypeKind::RawPointer {
                    mutable: false,
                    pointee: encode_utf16_ty,
                },
                4,
                false,
                Some(PointerForm::Thin),
            ));
            let mut opt_u16_desc = mk_desc(
                opt_u16_ty,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 4,
                        local_hash: 21,
                    },
                    args: vec![u16_ty],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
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
                                    key: FieldKey::Name(s_0),
                                    ty: u16_ty,
                                    offset: 2,
                                }]),
                            },
                        ]),
                        tag_layout: EnumTagLayout::None,
                        result_ok_variant: None,
                        tag_key: None,
                        meta: EnumMeta::default(),
                    },
                },
                4,
                true,
                None,
            );
            opt_u16_desc.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
            interns.types.insert(opt_u16_desc);
        }
    }

    #[derive(Clone, Copy)]
    enum AppendOnlyRootVariant {
        Valid,
        MutVecIndexMut,
        MutVecAsMutSlice,
        CallEncodeUtf16Clone,
        RawViewEncodeUtf16,
    }

    fn build_append_only_helpers(fx: &AppendOnlyUtf16Fixture) -> (Func, Func, Func) {
        let o0 = OriginId(0);
        // Fallback body for `EncodeUtf16::next` carrying `&mut [u16]` (simulating `encode_utf16_raw`).
        let mut next_fb = FuncBuilder::new(
            test_item(301),
            test_sig(
                vec![fx.mut_ref_encode_utf16, fx.mut_ref_slice_u16],
                fx.opt_u16_ty,
            ),
        );
        let _ = next_fb.param(fx.mut_ref_encode_utf16, o0);
        let _ = next_fb.param(fx.mut_ref_slice_u16, o0);
        next_fb.terminate(FuncBuilder::ENTRY, RTerm::Unreachable);

        // Fallback body for `vec![Vec::new(); 3]` (`Vec::<Vec<u16>>::from_elem`) cloning `&Vec<u16>`.
        let mut fe_fb = FuncBuilder::new(
            test_item(302),
            test_sig(vec![fx.vec_u16_ty, fx.usize_ty], fx.vec_vec_u16_ty),
        );
        let fe_b0 = FuncBuilder::ENTRY;
        let elem_v = fe_fb.param(fx.vec_u16_ty, o0);
        let _cnt = fe_fb.param(fx.usize_ty, o0);
        let elem_ref = fe_fb.op(
            fe_b0,
            OpKind::BorrowView {
                root: Root::Value(elem_v),
                path: Vec::new(),
                mutable: false,
            },
            fx.ref_vec_u16,
            o0,
        );
        let _cloned = fe_fb.op(
            fe_b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: test_item(303),
                    link_name: fx.sym_vec_clone,
                },
                args: vec![elem_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::VecClone),
            },
            fx.vec_u16_ty,
            o0,
        );
        fe_fb.terminate(fe_b0, RTerm::Unreachable);

        // Non-intercepted `EncodeUtf16::clone` body reading internal `.extra` field.
        let mut ce_fb = FuncBuilder::new(
            test_item(304),
            test_sig(vec![fx.mut_ref_encode_utf16], fx.u16_ty),
        );
        let ce_b0 = FuncBuilder::ENTRY;
        let ce_p0 = ce_fb.param(fx.mut_ref_encode_utf16, o0);
        let ce_deref = ce_fb.op(ce_b0, OpKind::Deref(ce_p0), fx.encode_utf16_ty, o0);
        let ce_extra = ce_fb.op(
            ce_b0,
            OpKind::Field {
                base: ce_deref,
                variant: None,
                field: 1,
            },
            fx.u16_ty,
            o0,
        );
        ce_fb.terminate(ce_b0, RTerm::Return(Some(ce_extra)));

        (next_fb.finish(), fe_fb.finish(), ce_fb.finish())
    }

    fn build_append_only_root(fx: &AppendOnlyUtf16Fixture, variant: AppendOnlyRootVariant) -> Func {
        use mires_jir_ssa::repr::{
            NativeMapAction, NativeMapKey, NativeMapMeta, NativeMapOp, NativeMapStorage,
        };

        let o0 = OriginId(0);
        let mut fb = FuncBuilder::new(test_item(300), test_sig(vec![], fx.unit_ty));
        let b0 = FuncBuilder::ENTRY;
        let vec_v = fb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: test_item(310),
                    link_name: fx.sym_vec_new,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecNew),
            },
            fx.vec_u16_ty,
            o0,
        );
        let vec_mut_ref = fb.op(
            b0,
            OpKind::BorrowView {
                root: Root::Value(vec_v),
                path: Vec::new(),
                mutable: true,
            },
            fx.mut_ref_vec_u16,
            o0,
        );
        let unit_42 = fb.op(
            b0,
            OpKind::Const(ConstTree::Scalar {
                bits: 42,
                width: IntWidth::W16,
            }),
            fx.u16_ty,
            o0,
        );
        fb.effect(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: test_item(311),
                    link_name: fx.sym_vec_push,
                },
                args: vec![vec_mut_ref, unit_42],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
            },
            o0,
        );
        let map_meta = NativeMapMeta {
            map_ty: fx.map_ty,
            key_ty: fx.vec_u16_ty,
            storage: NativeMapStorage::JsMap {
                val_ty: fx.usize_ty,
                unboxed_values: true,
                preserve_key: false,
                is_btree_str: false,
            },
            checks_hash_capacity: false,
        };
        let set_meta = NativeMapMeta {
            map_ty: fx.set_ty,
            key_ty: fx.vec_u16_ty,
            storage: NativeMapStorage::JsSet,
            checks_hash_capacity: false,
        };
        let map_v = fb.op(
            b0,
            OpKind::NativeMap(Box::new(NativeMapOp {
                meta: map_meta,
                action: NativeMapAction::New,
            })),
            fx.map_ty,
            o0,
        );
        let set_v = fb.op(
            b0,
            OpKind::NativeMap(Box::new(NativeMapOp {
                meta: set_meta,
                action: NativeMapAction::New,
            })),
            fx.set_ty,
            o0,
        );
        let _ = fb.op(
            b0,
            OpKind::NativeMap(Box::new(NativeMapOp {
                meta: set_meta,
                action: NativeMapAction::Has {
                    map: set_v,
                    key: NativeMapKey::OwnedU16Vec {
                        val: vec_v,
                        preserve_orig: None,
                    },
                },
            })),
            fx.bool_ty,
            o0,
        );
        // `&[unit][..]` (`Cast(PointerCoercion, &[u16; 1] -> &[u16])`) + map lookup.
        let arr1_v = fb.op(
            b0,
            OpKind::Aggregate {
                ty: fx.arr1_u16,
                variant: 0,
                active_field: None,
                fields: vec![unit_42],
            },
            fx.arr1_u16,
            o0,
        );
        let arr1_ref = fb.op(
            b0,
            OpKind::BorrowView {
                root: Root::Value(arr1_v),
                path: Vec::new(),
                mutable: false,
            },
            fx.ref_arr1_u16,
            o0,
        );
        let single_slice = fb.op(
            b0,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: arr1_ref,
                from: fx.ref_arr1_u16,
                to: fx.ref_slice_u16,
            },
            fx.ref_slice_u16,
            o0,
        );
        let _ = fb.op(
            b0,
            OpKind::NativeMap(Box::new(NativeMapOp {
                meta: map_meta,
                action: NativeMapAction::Has {
                    map: map_v,
                    key: NativeMapKey::U16SliceRef { val: single_slice },
                },
            })),
            fx.bool_ty,
            o0,
        );
        emit_append_only_root_tail(fx, &mut fb, b0, vec_v, vec_mut_ref, variant);
        fb.terminate(b0, RTerm::Return(None));
        fb.finish()
    }

    fn emit_append_only_root_tail(
        fx: &AppendOnlyUtf16Fixture,
        fb: &mut FuncBuilder,
        b0: RBlockId,
        vec_v: ValueId,
        vec_mut_ref: ValueId,
        variant: AppendOnlyRootVariant,
    ) {
        let o0 = OriginId(0);
        // Read-only `as_chunks::<2>()` (`*const [u16] -> *const [u16; 2]`).
        let vec_ref = fb.op(
            b0,
            OpKind::BorrowView {
                root: Root::Value(vec_v),
                path: Vec::new(),
                mutable: false,
            },
            fx.ref_vec_u16,
            o0,
        );
        let sl = fb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: test_item(312),
                    link_name: fx.sym_vec_as_slice,
                },
                args: vec![vec_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
            },
            fx.ref_slice_u16,
            o0,
        );
        let raw_sl = fb.op(
            b0,
            OpKind::RawView {
                root: Root::Value(sl),
                path: vec![Proj::Deref],
                mutable: false,
            },
            fx.raw_const_slice_u16,
            o0,
        );
        let _ = fb.op(
            b0,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: raw_sl,
                from: fx.raw_const_slice_u16,
                to: fx.raw_const_arr2_u16,
            },
            fx.raw_const_arr2_u16,
            o0,
        );
        // `vec![Vec::new(); 3]` (`VecFromElem` of `Vec<u16>`).
        let three = fb.op(
            b0,
            OpKind::Const(ConstTree::Scalar {
                bits: 3,
                width: IntWidth::W32,
            }),
            fx.usize_ty,
            o0,
        );
        let _ = fb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: test_item(302),
                    link_name: fx.sym_vec_from_elem,
                },
                args: vec![vec_v, three],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::VecFromElem),
            },
            fx.vec_vec_u16_ty,
            o0,
        );
        // `"__proto__".encode_utf16().next()`.
        let proto_str = fb.op(
            b0,
            OpKind::Const(ConstTree::Str(fx.sym_proto)),
            fx.ref_str,
            o0,
        );
        let enc = fb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: test_item(313),
                    link_name: fx.sym_str_encode_utf16,
                },
                args: vec![proto_str],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::StrEncodeUtf16),
            },
            fx.encode_utf16_ty,
            o0,
        );
        let enc_mut = fb.op(
            b0,
            OpKind::BorrowView {
                root: Root::Value(enc),
                path: Vec::new(),
                mutable: true,
            },
            fx.mut_ref_encode_utf16,
            o0,
        );
        let _ = fb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: test_item(301),
                    link_name: fx.sym_encode_utf16_next,
                },
                args: vec![enc_mut],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::EncodeUtf16Next),
            },
            fx.opt_u16_ty,
            o0,
        );

        match variant {
            AppendOnlyRootVariant::Valid => {}
            AppendOnlyRootVariant::MutVecIndexMut => {
                let _ = fb.op(
                    b0,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: test_item(314),
                            link_name: fx.sym_vec_index_mut,
                        },
                        args: vec![vec_mut_ref, three],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::VecIndexMut),
                    },
                    fx.mut_ref_u16,
                    o0,
                );
            }
            AppendOnlyRootVariant::MutVecAsMutSlice => {
                let _ = fb.op(
                    b0,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: test_item(315),
                            link_name: fx.sym_vec_as_mut_slice,
                        },
                        args: vec![vec_mut_ref],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::VecAsMutSlice),
                    },
                    fx.mut_ref_slice_u16,
                    o0,
                );
            }
            AppendOnlyRootVariant::CallEncodeUtf16Clone => {
                let _ = fb.op(
                    b0,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: test_item(304),
                            link_name: fx.sym_encode_utf16_clone,
                        },
                        args: vec![enc_mut],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    fx.u16_ty,
                    o0,
                );
            }
            AppendOnlyRootVariant::RawViewEncodeUtf16 => {
                let _ = fb.op(
                    b0,
                    OpKind::RawView {
                        root: Root::Value(enc),
                        path: Vec::new(),
                        mutable: false,
                    },
                    fx.raw_encode_utf16,
                    o0,
                );
            }
        }
    }

    #[test]
    fn compute_utf16_str_plan_commits_append_only_lz_patterns_and_guards_mut_and_encode_utf16() {
        use crate::analysis::heap::HeapPlan;
        use crate::item::{LinkItem, LinkJir};
        use crate::opts::Opts;
        use crate::plan::native_types::ReprOutcome;
        use mires_object::index_vec::IndexVec;
        use mires_object::item::{AllocatorProvider, ItemKind, ItemMap, Linkage, OptimizationInfo};
        use mires_object::jir::interns::StrId;
        use mires_object::jir::summary::ItemSummary;
        use mires_object::jir::FnBody;
        use std::sync::Arc;

        let fx = AppendOnlyUtf16Fixture::new();
        let (next_fallback_func, from_elem_func, clone_enc_func) = build_append_only_helpers(&fx);
        let encode_utf16_ty = fx.encode_utf16_ty;
        let root_valid = build_append_only_root(&fx, AppendOnlyRootVariant::Valid);
        let root_index_mut = build_append_only_root(&fx, AppendOnlyRootVariant::MutVecIndexMut);
        let root_as_mut = build_append_only_root(&fx, AppendOnlyRootVariant::MutVecAsMutSlice);
        let root_clone_enc =
            build_append_only_root(&fx, AppendOnlyRootVariant::CallEncodeUtf16Clone);
        let root_raw_enc = build_append_only_root(&fx, AppendOnlyRootVariant::RawViewEncodeUtf16);
        let interns_arc = Arc::new(fx.interns);

        let mk_item = |name: &str, func: &Func, linkage: Linkage| -> LinkItem {
            let fb = FnBody {
                item: func.item,
                signature: func.sig.clone(),
                semantic: BodySemantic::Ordinary,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
            };
            let summary = ItemSummary::synthetic_available(JsName::from(name), Some(func.item))
                .with_linkage(linkage.clone());
            LinkItem {
                name: JsName::from(name),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage,
                debug_path: name.to_owned(),
                crate_name: "test".to_owned(),
                map: ItemMap::default(),
                dts: None,
                optimization: OptimizationInfo::default(),
                allocator_provider: AllocatorProvider::Default,
                synthesized: None,
                jir: LinkJir::from_decoded(
                    summary,
                    Body::Function(fb),
                    mires_object::jir::origin::OriginTable::empty(StrId(0)),
                    Arc::clone(&interns_arc),
                ),
            }
        };

        let run_plan = |root_func: &Func| -> (Utf16StrPlan, BTreeSet<TypeId>) {
            let root_name = JsName::from("root_fn");
            let next_name = JsName::from("std_encode_utf16_next_fallback");
            let fe_name = JsName::from("std_vec_vec_u16_from_elem");
            let ce_name = JsName::from("std_encode_utf16_clone");

            let mut table = BTreeMap::new();
            table.insert(
                root_name.clone(),
                mk_item("root_fn", root_func, Linkage::rooted(root_name.clone())),
            );
            table.insert(
                next_name.clone(),
                mk_item(
                    "std_encode_utf16_next_fallback",
                    &next_fallback_func,
                    Linkage::internal(),
                ),
            );
            table.insert(
                fe_name.clone(),
                mk_item(
                    "std_vec_vec_u16_from_elem",
                    &from_elem_func,
                    Linkage::internal(),
                ),
            );
            table.insert(
                ce_name.clone(),
                mk_item(
                    "std_encode_utf16_clone",
                    &clone_enc_func,
                    Linkage::internal(),
                ),
            );

            let mut funcs: BTreeMap<JsName, Result<&Func, Decline>> = BTreeMap::new();
            funcs.insert(root_name, Ok(root_func));
            funcs.insert(next_name, Ok(&next_fallback_func));
            funcs.insert(fe_name, Ok(&from_elem_func));
            funcs.insert(ce_name, Ok(&clone_enc_func));

            let live: BTreeSet<JsName> = table.keys().cloned().collect();
            let heap = HeapPlan::default()
                .with_native_vec(true)
                .with_native_string(true)
                .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::None);
            let opts = Opts::default().with_optimized();
            let repr = ReprOutcome::default();
            let plan = compute_utf16_str_plan(&table, &funcs, &repr, &live, &heap, false, &opts);
            let mut opaque = BTreeSet::new();
            collect_abi_opaque_types(table.values(), &mut opaque);
            (plan, opaque)
        };

        let (valid_plan, opaque) = run_plan(&root_valid);
        assert!(
            valid_plan.enabled,
            "append-only Vec<u16> + HashMap/HashSet<Vec<u16>> + &[u16; 1] unsize + as_chunks::<2>() + vec![Vec::new(); 3] + EncodeUtf16::next must commit to Utf16StrPlan"
        );
        assert!(
            !valid_plan
                .reachable
                .contains(&JsName::from("std_encode_utf16_next_fallback")),
            "intercepted EncodeUtf16::next fallback body must not be reachable"
        );
        assert!(
            opaque.contains(&encode_utf16_ty),
            "EncodeUtf16 must be marked ABI-opaque under Utf16StrPlan"
        );

        assert!(
            !run_plan(&root_index_mut).0.enabled,
            "VecIndexMut on &mut Vec<u16> must decline Utf16StrPlan"
        );
        assert!(
            !run_plan(&root_as_mut).0.enabled,
            "VecAsMutSlice on &mut Vec<u16> must decline Utf16StrPlan"
        );
        assert!(
            !run_plan(&root_clone_enc).0.enabled,
            "non-intercepted helper accessing EncodeUtf16 fields must decline Utf16StrPlan"
        );
        assert!(
            !run_plan(&root_raw_enc).0.enabled,
            "RawView on EncodeUtf16 must decline Utf16StrPlan"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "6-case positive and negative unit test for Utf16Str IntoIter raw ptr & capacity proofs"
    )]
    fn utf16_str_plan_allows_read_only_vec_into_iter_ptr_and_dead_cap_while_forbidding_mut_or_escape(
    ) {
        use mires_jir_ssa::repr::{BlockTarget, SwitchCase};

        let mut fx = AppendOnlyUtf16Fixture::new();
        let sym_as_mut_ptr = fx.interns.intern_str("std_vec_u16_as_mut_ptr");
        let sym_cap = fx.interns.intern_str("std_vec_u16_cap");
        let sym_dealloc = fx.interns.intern_str("std_dealloc_raw");
        let sym_push_mut = fx.interns.intern_str("std_vec_u16_push_mut");

        let raw_mut_u16 = TypeId(120);
        fx.interns.types.insert(mk_desc(
            raw_mut_u16,
            TypeKind::RawPointer {
                mutable: true,
                pointee: fx.u16_ty,
            },
            4,
            false,
            Some(PointerForm::Slot),
        ));

        let unit_ty = fx.unit_ty;
        let u16_ty = fx.u16_ty;
        let usize_ty = fx.usize_ty;
        let bool_ty = fx.bool_ty;
        let vec_u16_ty = fx.vec_u16_ty;
        let mut_ref_vec_u16 = fx.mut_ref_vec_u16;
        let ref_vec_u16 = fx.ref_vec_u16;
        let mut_ref_u16 = fx.mut_ref_u16;
        let sym_new = fx.sym_vec_new;
        let sym_push = fx.sym_vec_push;

        let o0 = OriginId(0);
        let build_base = |ret_ty: TypeId| {
            let mut fb = FuncBuilder::new(test_item(400), test_sig(vec![], ret_ty));
            let b0 = FuncBuilder::ENTRY;
            let vec_v = fb.op(
                b0,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: test_item(401),
                        link_name: sym_new,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecNew),
                },
                vec_u16_ty,
                o0,
            );
            let vec_mut = fb.op(
                b0,
                OpKind::BorrowView {
                    root: Root::Value(vec_v),
                    path: Vec::new(),
                    mutable: true,
                },
                mut_ref_vec_u16,
                o0,
            );
            let vec_ref = fb.op(
                b0,
                OpKind::BorrowView {
                    root: Root::Value(vec_v),
                    path: Vec::new(),
                    mutable: false,
                },
                ref_vec_u16,
                o0,
            );
            let word = fb.op(
                b0,
                OpKind::Const(ConstTree::Scalar {
                    bits: 7,
                    width: IntWidth::W16,
                }),
                u16_ty,
                o0,
            );
            fb.effect(
                b0,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: test_item(402),
                        link_name: sym_push,
                    },
                    args: vec![vec_mut, word],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
                },
                o0,
            );
            (fb, b0, vec_mut, vec_ref, word)
        };

        // 1. Read-only `NativeVecAsMutPtr` + `Offset` + `Deref` + same-slice `Eq` + dead
        //    `NativeVecCapacity` (inlined `for word in writer.words`) must pass legality.
        let (mut fb, b0, vec_mut, vec_ref, _) = build_base(u16_ty);
        let p0 = fb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: test_item(403),
                    link_name: sym_as_mut_ptr,
                },
                args: vec![vec_mut],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutPtr),
            },
            raw_mut_u16,
            o0,
        );
        let _dead_cap = fb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: test_item(404),
                    link_name: sym_cap,
                },
                args: vec![vec_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecCapacity),
            },
            usize_ty,
            o0,
        );
        let one = fb.op(
            b0,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            usize_ty,
            o0,
        );
        let end = fb.op(
            b0,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l: p0,
                r: one,
                ty: raw_mut_u16,
            },
            raw_mut_u16,
            o0,
        );
        let _eq = fb.op(
            b0,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: p0,
                r: end,
                ty: raw_mut_u16,
            },
            bool_ty,
            o0,
        );
        let loaded = fb.op(b0, OpKind::Deref(p0), u16_ty, o0);
        fb.terminate(b0, RTerm::Return(Some(loaded)));
        let ro_func = fb.finish();
        let ro_chains = analyze_func_utf16_chains(&ro_func, &fx.interns.types, &fx.interns);
        assert!(
            ro_chains.illegal_reason.is_none(),
            "read-only NativeVecAsMutPtr + dead NativeVecCapacity must be legal, got {:?}",
            ro_chains.illegal_reason
        );

        // 2. `NativeVecCapacity` guarding a pure `if cap != 0 { dealloc(p0, cap) }` diamond
        //    (inlined `IntoIter::drop`) must also pass legality.
        let (mut fb, b0, vec_mut, vec_ref, _) = build_base(u16_ty);
        let p0 = fb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: test_item(403),
                    link_name: sym_as_mut_ptr,
                },
                args: vec![vec_mut],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutPtr),
            },
            raw_mut_u16,
            o0,
        );
        let cap = fb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: test_item(404),
                    link_name: sym_cap,
                },
                args: vec![vec_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecCapacity),
            },
            usize_ty,
            o0,
        );
        let loaded = fb.op(b0, OpKind::Deref(p0), u16_ty, o0);
        let zero = fb.op(
            b0,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            usize_ty,
            o0,
        );
        let is_zero = fb.op(
            b0,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: cap,
                r: zero,
                ty: usize_ty,
            },
            bool_ty,
            o0,
        );
        let b_dealloc = fb.block();
        let b_join = fb.block();
        fb.terminate(
            b0,
            RTerm::Switch {
                scrut: is_zero,
                scrut_ty: bool_ty,
                cases: vec![SwitchCase {
                    value: 0,
                    target: BlockTarget {
                        block: b_dealloc,
                        args: Vec::new(),
                    },
                }],
                default: BlockTarget {
                    block: b_join,
                    args: Vec::new(),
                },
            },
        );
        fb.effect(
            b_dealloc,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: test_item(405),
                    link_name: sym_dealloc,
                },
                args: vec![p0, cap],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::TypedDeallocRaw),
            },
            o0,
        );
        fb.terminate(
            b_dealloc,
            RTerm::Goto(BlockTarget {
                block: b_join,
                args: Vec::new(),
            }),
        );
        fb.terminate(b_join, RTerm::Return(Some(loaded)));
        let diamond_func = fb.finish();
        let diamond_chains =
            analyze_func_utf16_chains(&diamond_func, &fx.interns.types, &fx.interns);
        assert!(
            diamond_chains.illegal_reason.is_none(),
            "dealloc-only NativeVecCapacity diamond must be legal, got {:?}",
            diamond_chains.illegal_reason
        );

        // 3. Mutating through `NativeVecAsMutPtr` (`StoreThrough`) MUST still be rejected.
        let (mut fb, b0, vec_mut, _, word) = build_base(unit_ty);
        let p0 = fb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: test_item(403),
                    link_name: sym_as_mut_ptr,
                },
                args: vec![vec_mut],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutPtr),
            },
            raw_mut_u16,
            o0,
        );
        fb.effect(b0, OpKind::StoreThrough { ptr: p0, v: word }, o0);
        fb.terminate(b0, RTerm::Return(None));
        let mut_func = fb.finish();
        assert!(
            analyze_func_utf16_chains(&mut_func, &fx.interns.types, &fx.interns)
                .illegal_reason
                .is_some(),
            "StoreThrough on NativeVecAsMutPtr MUST be rejected"
        );

        // 4. Escaping `NativeVecAsMutPtr` through `Return` MUST be rejected.
        let (mut fb, b0, vec_mut, _, _) = build_base(raw_mut_u16);
        let p0 = fb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: test_item(403),
                    link_name: sym_as_mut_ptr,
                },
                args: vec![vec_mut],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutPtr),
            },
            raw_mut_u16,
            o0,
        );
        fb.terminate(b0, RTerm::Return(Some(p0)));
        let esc_func = fb.finish();
        assert!(
            analyze_func_utf16_chains(&esc_func, &fx.interns.types, &fx.interns)
                .illegal_reason
                .is_some(),
            "escaping NativeVecAsMutPtr MUST be rejected"
        );

        // 5. Observed `NativeVecCapacity` (returned) MUST be rejected.
        let (mut fb, b0, _, vec_ref, _) = build_base(usize_ty);
        let cap = fb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: test_item(404),
                    link_name: sym_cap,
                },
                args: vec![vec_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecCapacity),
            },
            usize_ty,
            o0,
        );
        fb.terminate(b0, RTerm::Return(Some(cap)));
        let obs_cap_func = fb.finish();
        assert!(
            analyze_func_utf16_chains(&obs_cap_func, &fx.interns.types, &fx.interns)
                .illegal_reason
                .is_some(),
            "observed NativeVecCapacity MUST be rejected"
        );

        // 6. `NativeVecPushMut` returning `&mut u16` MUST remain hard-forbidden.
        let (mut fb, b0, vec_mut, _, word) = build_base(unit_ty);
        let _ = fb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: test_item(406),
                    link_name: sym_push_mut,
                },
                args: vec![vec_mut, word],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecPushMut),
            },
            mut_ref_u16,
            o0,
        );
        fb.terminate(b0, RTerm::Return(None));
        let push_mut_func = fb.finish();
        assert!(
            analyze_func_utf16_chains(&push_mut_func, &fx.interns.types, &fx.interns)
                .illegal_reason
                .is_some(),
            "NativeVecPushMut MUST remain hard-forbidden"
        );
    }

    struct IntoIterU16TestTypes {
        fx: AppendOnlyUtf16Fixture,
        u8_ty: TypeId,
        raw_mut_u16: TypeId,
        raw_const_u16: TypeId,
        non_null_u16: TypeId,
        ref_non_null_u16: TypeId,
        mut_ref_non_null_u16: TypeId,
        into_iter_u16: TypeId,
        mut_ref_into_iter_u16: TypeId,
        custom_into_iter_u16: TypeId,
        user_holder_ty: TypeId,
        raw_vec_u16: TypeId,
        raw_mut_u8: TypeId,
        raw_mut_unit: TypeId,
        ref_usize: TypeId,
        mut_ref_usize: TypeId,
        sym_as_mut_ptr: mires_object::jir::interns::StrId,
        sym_cap: mires_object::jir::interns::StrId,
        sym_dealloc_raw: mires_object::jir::interns::StrId,
        sym_dealloc: mires_object::jir::interns::StrId,
        sym_read_via_copy: mires_object::jir::interns::StrId,
        sym_drop_into_iter: mires_object::jir::interns::StrId,
        sym_into_iter_next: mires_object::jir::interns::StrId,
        sym_into_iter_as_mut_slice: mires_object::jir::interns::StrId,
        sym_extend_from_slice: mires_object::jir::interns::StrId,
    }

    impl IntoIterU16TestTypes {
        fn new() -> Self {
            use mires_object::jir::types::{FieldDescriptor, TransparentField};

            let mut fx = AppendOnlyUtf16Fixture::new();
            let (
                u8_ty,
                raw_mut_u16,
                raw_const_u16,
                non_null_u16,
                ref_non_null_u16,
                mut_ref_non_null_u16,
                global_ty,
                custom_alloc_ty,
                into_iter_u16,
                mut_ref_into_iter_u16,
                custom_into_iter_u16,
                user_holder_ty,
                raw_vec_u16,
                raw_mut_u8,
                raw_mut_unit,
                ref_usize,
                mut_ref_usize,
            ) = (
                TypeId(200),
                TypeId(201),
                TypeId(202),
                TypeId(203),
                TypeId(204),
                TypeId(205),
                TypeId(206),
                TypeId(207),
                TypeId(208),
                TypeId(209),
                TypeId(210),
                TypeId(211),
                TypeId(212),
                TypeId(213),
                TypeId(214),
                TypeId(215),
                TypeId(216),
            );

            let s_non_null = fx.interns.intern_str("NonNull");

            fx.interns.types.insert(mk_desc(
                u8_ty,
                TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W8,
                },
                1,
                false,
                None,
            ));
            for (tid, mutable, pointee) in [
                (raw_mut_u16, true, fx.u16_ty),
                (raw_const_u16, false, fx.u16_ty),
                (raw_mut_u8, true, u8_ty),
                (raw_mut_unit, true, fx.unit_ty),
            ] {
                fx.interns.types.insert(mk_desc(
                    tid,
                    TypeKind::RawPointer { mutable, pointee },
                    4,
                    false,
                    Some(PointerForm::Slot),
                ));
            }
            let mut nn_desc = mk_desc(
                non_null_u16,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 200,
                    },
                    args: vec![fx.u16_ty],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_non_null,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Transparent,
                            ty: raw_const_u16,
                            offset: 0,
                        }]),
                        meta: StructMeta::default(),
                    },
                },
                4,
                false,
                Some(PointerForm::Slot),
            );
            nn_desc.js.transparent = Some(TransparentField {
                field: FieldIdx(0),
                ty: raw_const_u16,
            });
            nn_desc.js.peeled = raw_const_u16;
            fx.interns.types.insert(nn_desc);

            for (tid, mutable, pointee, form) in [
                (ref_non_null_u16, false, non_null_u16, PointerForm::Slot),
                (mut_ref_non_null_u16, true, non_null_u16, PointerForm::Slot),
                (ref_usize, false, fx.usize_ty, PointerForm::Slot),
                (mut_ref_usize, true, fx.usize_ty, PointerForm::Slot),
                (
                    mut_ref_into_iter_u16,
                    true,
                    into_iter_u16,
                    PointerForm::Thin,
                ),
            ] {
                fx.interns.types.insert(mk_desc(
                    tid,
                    TypeKind::Reference { mutable, pointee },
                    4,
                    false,
                    Some(form),
                ));
            }
            Self::insert_adts(
                &mut fx,
                [
                    non_null_u16,
                    global_ty,
                    custom_alloc_ty,
                    into_iter_u16,
                    custom_into_iter_u16,
                    user_holder_ty,
                    raw_vec_u16,
                ],
            );

            let sym_as_mut_ptr = fx.interns.intern_str("std_vec_u16_as_mut_ptr");
            let sym_cap = fx.interns.intern_str("std_vec_u16_cap");
            let sym_dealloc_raw = fx.interns.intern_str("std_dealloc_raw");
            let sym_dealloc = fx.interns.intern_str("std_dealloc_typed");
            let sym_read_via_copy = fx.interns.intern_str("read_via_copy");
            let sym_drop_into_iter = fx.interns.intern_str("drop_into_iter_u16");
            let sym_into_iter_next = fx.interns.intern_str("into_iter_u16_next");
            let sym_into_iter_as_mut_slice = fx.interns.intern_str("into_iter_u16_as_mut_slice");
            let sym_extend_from_slice = fx.interns.intern_str("std_vec_u16_extend_from_slice");

            Self {
                fx,
                u8_ty,
                raw_mut_u16,
                raw_const_u16,
                non_null_u16,
                ref_non_null_u16,
                mut_ref_non_null_u16,
                into_iter_u16,
                mut_ref_into_iter_u16,
                custom_into_iter_u16,
                user_holder_ty,
                raw_vec_u16,
                raw_mut_u8,
                raw_mut_unit,
                ref_usize,
                mut_ref_usize,
                sym_as_mut_ptr,
                sym_cap,
                sym_dealloc_raw,
                sym_dealloc,
                sym_read_via_copy,
                sym_drop_into_iter,
                sym_into_iter_next,
                sym_into_iter_as_mut_slice,
                sym_extend_from_slice,
            }
        }

        fn insert_adts(fx: &mut AppendOnlyUtf16Fixture, ids: [TypeId; 7]) {
            use mires_object::jir::types::FieldDescriptor;

            let [non_null_u16, global_ty, custom_alloc_ty, into_iter_u16, custom_into_iter_u16, user_holder_ty, raw_vec_u16] =
                ids;

            let s_global = fx.interns.intern_str("Global");
            let s_custom_alloc = fx.interns.intern_str("CustomAlloc");
            let s_into_iter = fx.interns.intern_str("IntoIter");
            let s_user_holder = fx.interns.intern_str("UserHolder");
            let s_raw_vec = fx.interns.intern_str("RawVec");
            let s_buf = fx.interns.intern_str("buf");
            let s_cap = fx.interns.intern_str("cap");
            let s_pos = fx.interns.intern_str("pos");
            let s_end = fx.interns.intern_str("end");
            let s_ptr = fx.interns.intern_str("ptr");

            for (tid, crate_id, hash, name) in [
                (global_ty, 2, 201, s_global),
                (custom_alloc_ty, 9, 202, s_custom_alloc),
            ] {
                fx.interns.types.insert(mk_desc(
                    tid,
                    TypeKind::Adt {
                        def: DefinitionId {
                            crate_id,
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
                    0,
                    false,
                    None,
                ));
            }
            for (tid, alloc_ty, hash) in [
                (into_iter_u16, global_ty, 203),
                (custom_into_iter_u16, custom_alloc_ty, 204),
            ] {
                fx.interns.types.insert(mk_desc(
                    tid,
                    TypeKind::Adt {
                        def: DefinitionId {
                            crate_id: 2,
                            local_hash: hash,
                        },
                        args: vec![fx.u16_ty, alloc_ty],
                        abi: NominalAbi::Rust,
                        boundary: PinnedBoundary::None,
                        kind: AdtKind::Struct {
                            name: s_into_iter,
                            fields: IndexVec::from(vec![
                                FieldDescriptor {
                                    key: FieldKey::Name(s_buf),
                                    ty: non_null_u16,
                                    offset: 0,
                                },
                                FieldDescriptor {
                                    key: FieldKey::Name(s_cap),
                                    ty: fx.usize_ty,
                                    offset: 4,
                                },
                                FieldDescriptor {
                                    key: FieldKey::Name(s_pos),
                                    ty: fx.usize_ty,
                                    offset: 8,
                                },
                                FieldDescriptor {
                                    key: FieldKey::Name(s_end),
                                    ty: fx.usize_ty,
                                    offset: 12,
                                },
                            ]),
                            meta: StructMeta::default(),
                        },
                    },
                    16,
                    true,
                    None,
                ));
            }
            fx.interns.types.insert(mk_desc(
                user_holder_ty,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: 205,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_user_holder,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_ptr),
                            ty: non_null_u16,
                            offset: 0,
                        }]),
                        meta: StructMeta::default(),
                    },
                },
                4,
                true,
                None,
            ));
            fx.interns.types.insert(mk_desc(
                raw_vec_u16,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 206,
                    },
                    args: vec![fx.u16_ty, global_ty],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_raw_vec,
                        fields: IndexVec::from(vec![
                            FieldDescriptor {
                                key: FieldKey::Name(s_ptr),
                                ty: non_null_u16,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(s_cap),
                                ty: fx.usize_ty,
                                offset: 4,
                            },
                        ]),
                        meta: StructMeta {
                            well_known: Some(WellKnownAdt::RawVec),
                            ..StructMeta::default()
                        },
                    },
                },
                8,
                true,
                None,
            ));
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "comprehensive positive and fail-closed negative coverage for IntoIter<u16, Global> aggregate/cell/dealloc/UB-cast and Utf16StrPlan rope profitability"
    )]
    fn utf16_str_plan_allows_aggregate_and_cell_into_iter_and_forbids_mut_or_cap_leak() {
        use crate::analysis::heap::HeapPlan;
        use crate::item::{LinkItem, LinkJir};
        use crate::opts::Opts;
        use crate::plan::native_types::ReprOutcome;
        use mires_object::item::{AllocatorProvider, ItemKind, ItemMap, Linkage, OptimizationInfo};
        use mires_object::jir::interns::StrId;
        use mires_object::jir::summary::ItemSummary;
        use mires_object::jir::FnBody;
        use std::sync::Arc;

        let t = IntoIterU16TestTypes::new();
        let o0 = OriginId(0);

        // Helper emitting `Vec::new() + push(7) + NativeVecAsMutPtr + NonNull + NativeVecCapacity`.
        let build_into_iter_prefix = |ret_ty: TypeId| {
            let mut fb = FuncBuilder::new(test_item(500), test_sig(vec![], ret_ty));
            let b0 = FuncBuilder::ENTRY;
            let vec_v = fb.op(
                b0,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: test_item(501),
                        link_name: t.fx.sym_vec_new,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecNew),
                },
                t.fx.vec_u16_ty,
                o0,
            );
            let vec_mut = fb.op(
                b0,
                OpKind::BorrowView {
                    root: Root::Value(vec_v),
                    path: Vec::new(),
                    mutable: true,
                },
                t.fx.mut_ref_vec_u16,
                o0,
            );
            let vec_ref = fb.op(
                b0,
                OpKind::BorrowView {
                    root: Root::Value(vec_v),
                    path: Vec::new(),
                    mutable: false,
                },
                t.fx.ref_vec_u16,
                o0,
            );
            let word = fb.op(
                b0,
                OpKind::Const(ConstTree::Scalar {
                    bits: 7,
                    width: IntWidth::W16,
                }),
                t.fx.u16_ty,
                o0,
            );
            fb.effect(
                b0,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: test_item(502),
                        link_name: t.fx.sym_vec_push,
                    },
                    args: vec![vec_mut, word],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
                },
                o0,
            );
            let p0 = fb.op(
                b0,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: test_item(503),
                        link_name: t.sym_as_mut_ptr,
                    },
                    args: vec![vec_mut],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutPtr),
                },
                t.raw_mut_u16,
                o0,
            );
            let p0_c = fb.op(
                b0,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: p0,
                    from: t.raw_mut_u16,
                    to: t.raw_const_u16,
                },
                t.raw_const_u16,
                o0,
            );
            let nn = fb.op(
                b0,
                OpKind::Aggregate {
                    ty: t.non_null_u16,
                    variant: 0,
                    active_field: None,
                    fields: vec![p0_c],
                },
                t.non_null_u16,
                o0,
            );
            let cap = fb.op(
                b0,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: test_item(504),
                        link_name: t.sym_cap,
                    },
                    args: vec![vec_ref],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecCapacity),
                },
                t.fx.usize_ty,
                o0,
            );
            let zero = fb.op(
                b0,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                t.fx.usize_ty,
                o0,
            );
            let one = fb.op(
                b0,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                t.fx.usize_ty,
                o0,
            );
            (
                fb, b0, vec_v, vec_mut, vec_ref, word, p0, nn, cap, zero, one,
            )
        };

        // 1. Positive: `IntoIter<u16, Global>` aggregate + local `Cell` + mutable `pos` update +
        //    immutable `buf` borrow + `Offset` + `read_via_copy` + `Drop(Cell, Direct)`.
        let (mut fb, b0, _, _, _, _, _, nn, cap, zero, one) = build_into_iter_prefix(t.fx.u16_ty);
        let iter_agg = fb.op(
            b0,
            OpKind::Aggregate {
                ty: t.into_iter_u16,
                variant: 0,
                active_field: None,
                fields: vec![nn, cap, zero, one],
            },
            t.into_iter_u16,
            o0,
        );
        let c_iter = fb.cell(t.into_iter_u16, false, o0);
        fb.effect(b0, OpKind::CellAlloc(c_iter), o0);
        fb.effect(
            b0,
            OpKind::CellStore {
                cell: c_iter,
                v: iter_agg,
            },
            o0,
        );
        let r_pos = fb.op(
            b0,
            OpKind::BorrowView {
                root: Root::Cell(c_iter),
                path: vec![Proj::Field {
                    field: 2,
                    ty: t.fx.usize_ty,
                }],
                mutable: true,
            },
            t.mut_ref_usize,
            o0,
        );
        let cur_pos = fb.op(b0, OpKind::Deref(r_pos), t.fx.usize_ty, o0);
        fb.effect(b0, OpKind::StoreThrough { ptr: r_pos, v: one }, o0);
        let r_buf = fb.op(
            b0,
            OpKind::BorrowView {
                root: Root::Cell(c_iter),
                path: vec![Proj::Field {
                    field: 0,
                    ty: t.non_null_u16,
                }],
                mutable: false,
            },
            t.ref_non_null_u16,
            o0,
        );
        let loaded_nn = fb.op(b0, OpKind::Deref(r_buf), t.non_null_u16, o0);
        let raw_p = fb.op(
            b0,
            OpKind::Field {
                base: loaded_nn,
                variant: None,
                field: 0,
            },
            t.raw_const_u16,
            o0,
        );
        let elem_p = fb.op(
            b0,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l: raw_p,
                r: cur_pos,
                ty: t.raw_const_u16,
            },
            t.raw_const_u16,
            o0,
        );
        let loaded = fb.op(
            b0,
            OpKind::Intrinsic {
                name: t.sym_read_via_copy,
                types: vec![t.fx.u16_ty],
                args: vec![elem_p],
                fallback: None,
                track_caller: CallerLocation::None,
            },
            t.fx.u16_ty,
            o0,
        );
        fb.effect(
            b0,
            OpKind::Drop {
                root: Root::Cell(c_iter),
                path: Vec::new(),
                glue: DropGlue::Direct(DirectItemRef {
                    item: test_item(505),
                    link_name: t.sym_drop_into_iter,
                }),
            },
            o0,
        );
        fb.terminate(b0, RTerm::Return(Some(loaded)));
        let cell_iter_func = fb.finish();
        let cell_iter_chains =
            analyze_func_utf16_chains(&cell_iter_func, &t.fx.interns.types, &t.fx.interns);
        assert_eq!(
            cell_iter_chains.illegal_reason, None,
            "aggregate/cell IntoIter<u16, Global> loop with read_via_copy must pass legality"
        );

        // 2. Positive: `NonNull::new_unchecked` UB null-check (`*mut u16 -> *mut ()` vs `0`) +
        //    inlined `RawVec<u16, Global>` dealloc (`*mut u16 -> *mut u8` into `TypedDeallocRaw`).
        let (mut fb, b0, _, _, _, _, p0, nn, cap, zero, _) = build_into_iter_prefix(t.fx.u16_ty);
        let erased = fb.op(
            b0,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: p0,
                from: t.raw_mut_u16,
                to: t.raw_mut_unit,
            },
            t.raw_mut_unit,
            o0,
        );
        let null_u = fb.op(
            b0,
            OpKind::Cast {
                kind: CastKind::PointerWithExposedProvenance,
                v: zero,
                from: t.fx.usize_ty,
                to: t.raw_mut_unit,
            },
            t.raw_mut_unit,
            o0,
        );
        let _is_non_null = fb.op(
            b0,
            OpKind::Binary {
                op: BinaryOp::Ne,
                l: erased,
                r: null_u,
                ty: t.raw_mut_unit,
            },
            t.fx.bool_ty,
            o0,
        );
        let loaded = fb.op(b0, OpKind::Deref(p0), t.fx.u16_ty, o0);
        let rv = fb.op(
            b0,
            OpKind::Aggregate {
                ty: t.raw_vec_u16,
                variant: 0,
                active_field: None,
                fields: vec![nn, cap],
            },
            t.raw_vec_u16,
            o0,
        );
        let rv_ptr = fb.op(
            b0,
            OpKind::Field {
                base: rv,
                variant: None,
                field: 0,
            },
            t.non_null_u16,
            o0,
        );
        let rv_u8 = fb.op(
            b0,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: rv_ptr,
                from: t.non_null_u16,
                to: t.raw_mut_u8,
            },
            t.raw_mut_u8,
            o0,
        );
        fb.effect(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: test_item(506),
                    link_name: t.sym_dealloc_raw,
                },
                args: vec![rv_u8, cap],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::TypedDeallocRaw),
            },
            o0,
        );
        fb.terminate(b0, RTerm::Return(Some(loaded)));
        let ub_dealloc_func = fb.finish();
        assert_eq!(
            analyze_func_utf16_chains(&ub_dealloc_func, &t.fx.interns.types, &t.fx.interns)
                .illegal_reason,
            None,
            "null-check *mut () cast and RawVec dealloc-only *mut u8 cast must pass legality"
        );

        // 3. Negative: mutating through `IntoIter.buf` (`StoreThrough`) MUST be rejected.
        let (mut fb, b0, _, _, _, word, _, nn, cap, zero, one) =
            build_into_iter_prefix(t.fx.unit_ty);
        let iter_agg = fb.op(
            b0,
            OpKind::Aggregate {
                ty: t.into_iter_u16,
                variant: 0,
                active_field: None,
                fields: vec![nn, cap, zero, one],
            },
            t.into_iter_u16,
            o0,
        );
        let buf_f = fb.op(
            b0,
            OpKind::Field {
                base: iter_agg,
                variant: None,
                field: 0,
            },
            t.non_null_u16,
            o0,
        );
        fb.effect(
            b0,
            OpKind::StoreThrough {
                ptr: buf_f,
                v: word,
            },
            o0,
        );
        fb.terminate(b0, RTerm::Return(None));
        assert!(
            analyze_func_utf16_chains(&fb.finish(), &t.fx.interns.types, &t.fx.interns)
                .illegal_reason
                .is_some(),
            "StoreThrough on IntoIter.buf MUST be rejected"
        );

        // 4. Negative: mutable borrow of `IntoIter.buf` MUST be rejected.
        let (mut fb, b0, _, _, _, _, _, nn, cap, zero, one) = build_into_iter_prefix(t.fx.unit_ty);
        let iter_agg = fb.op(
            b0,
            OpKind::Aggregate {
                ty: t.into_iter_u16,
                variant: 0,
                active_field: None,
                fields: vec![nn, cap, zero, one],
            },
            t.into_iter_u16,
            o0,
        );
        let c_iter = fb.cell(t.into_iter_u16, false, o0);
        fb.effect(b0, OpKind::CellAlloc(c_iter), o0);
        fb.effect(
            b0,
            OpKind::CellStore {
                cell: c_iter,
                v: iter_agg,
            },
            o0,
        );
        let _mut_buf = fb.op(
            b0,
            OpKind::BorrowView {
                root: Root::Cell(c_iter),
                path: vec![Proj::Field {
                    field: 0,
                    ty: t.non_null_u16,
                }],
                mutable: true,
            },
            t.mut_ref_non_null_u16,
            o0,
        );
        fb.terminate(b0, RTerm::Return(None));
        assert!(
            analyze_func_utf16_chains(&fb.finish(), &t.fx.interns.types, &t.fx.interns)
                .illegal_reason
                .is_some(),
            "mutable BorrowView of IntoIter.buf MUST be rejected"
        );

        // 5. Negative: observing `IntoIter.cap` via `Field` or `BorrowView` MUST be rejected.
        let (mut fb, b0, _, _, _, _, _, nn, cap, zero, one) = build_into_iter_prefix(t.fx.usize_ty);
        let iter_agg = fb.op(
            b0,
            OpKind::Aggregate {
                ty: t.into_iter_u16,
                variant: 0,
                active_field: None,
                fields: vec![nn, cap, zero, one],
            },
            t.into_iter_u16,
            o0,
        );
        let leaked_cap = fb.op(
            b0,
            OpKind::Field {
                base: iter_agg,
                variant: None,
                field: 1,
            },
            t.fx.usize_ty,
            o0,
        );
        fb.terminate(b0, RTerm::Return(Some(leaked_cap)));
        assert!(
            analyze_func_utf16_chains(&fb.finish(), &t.fx.interns.types, &t.fx.interns)
                .illegal_reason
                .is_some(),
            "observing IntoIter.cap via Field MUST be rejected"
        );

        let (mut fb, b0, _, _, _, _, _, nn, cap, zero, one) = build_into_iter_prefix(t.fx.usize_ty);
        let iter_agg = fb.op(
            b0,
            OpKind::Aggregate {
                ty: t.into_iter_u16,
                variant: 0,
                active_field: None,
                fields: vec![nn, cap, zero, one],
            },
            t.into_iter_u16,
            o0,
        );
        let c_iter = fb.cell(t.into_iter_u16, false, o0);
        fb.effect(b0, OpKind::CellAlloc(c_iter), o0);
        fb.effect(
            b0,
            OpKind::CellStore {
                cell: c_iter,
                v: iter_agg,
            },
            o0,
        );
        let r_cap = fb.op(
            b0,
            OpKind::BorrowView {
                root: Root::Cell(c_iter),
                path: vec![Proj::Field {
                    field: 1,
                    ty: t.fx.usize_ty,
                }],
                mutable: false,
            },
            t.ref_usize,
            o0,
        );
        let leaked_cap = fb.op(b0, OpKind::Deref(r_cap), t.fx.usize_ty, o0);
        fb.terminate(b0, RTerm::Return(Some(leaked_cap)));
        assert!(
            analyze_func_utf16_chains(&fb.finish(), &t.fx.interns.types, &t.fx.interns)
                .illegal_reason
                .is_some(),
            "observing IntoIter.cap via BorrowView+Deref MUST be rejected"
        );

        // 6. Negative: non-`Global` `IntoIter<u16, CustomAlloc>` MUST be rejected.
        let (mut fb, b0, _, _, _, _, _, nn, cap, zero, one) = build_into_iter_prefix(t.fx.unit_ty);
        let _custom_iter = fb.op(
            b0,
            OpKind::Aggregate {
                ty: t.custom_into_iter_u16,
                variant: 0,
                active_field: None,
                fields: vec![nn, cap, zero, one],
            },
            t.custom_into_iter_u16,
            o0,
        );
        fb.terminate(b0, RTerm::Return(None));
        assert!(
            analyze_func_utf16_chains(&fb.finish(), &t.fx.interns.types, &t.fx.interns)
                .illegal_reason
                .is_some(),
            "IntoIter<u16, CustomAlloc> MUST be rejected"
        );

        // 7. Negative: storing `NonNull<u16>` into unrelated user struct MUST be rejected.
        let (mut fb, b0, _, _, _, _, _, nn, _, _, _) = build_into_iter_prefix(t.fx.unit_ty);
        let _holder = fb.op(
            b0,
            OpKind::Aggregate {
                ty: t.user_holder_ty,
                variant: 0,
                active_field: None,
                fields: vec![nn],
            },
            t.user_holder_ty,
            o0,
        );
        fb.terminate(b0, RTerm::Return(None));
        assert!(
            analyze_func_utf16_chains(&fb.finish(), &t.fx.interns.types, &t.fx.interns)
                .illegal_reason
                .is_some(),
            "storing NativeVecAsMutPtr into unrelated struct MUST be rejected"
        );

        // 8. Negative: `*mut u16 -> *mut u8` followed by `Deref` (byte view) and `*mut u16 -> *mut () -> *mut u8` MUST be rejected.
        let (mut fb, b0, _, _, _, _, p0, _, _, _, _) = build_into_iter_prefix(t.u8_ty);
        let p_u8 = fb.op(
            b0,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: p0,
                from: t.raw_mut_u16,
                to: t.raw_mut_u8,
            },
            t.raw_mut_u8,
            o0,
        );
        let b_val = fb.op(b0, OpKind::Deref(p_u8), t.u8_ty, o0);
        fb.terminate(b0, RTerm::Return(Some(b_val)));
        assert!(
            analyze_func_utf16_chains(&fb.finish(), &t.fx.interns.types, &t.fx.interns)
                .illegal_reason
                .is_some(),
            "byte-view Deref through *mut u16 -> *mut u8 MUST be rejected"
        );

        let (mut fb, b0, _, _, _, _, p0, _, _, _, _) = build_into_iter_prefix(t.fx.unit_ty);
        let p_unit = fb.op(
            b0,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: p0,
                from: t.raw_mut_u16,
                to: t.raw_mut_unit,
            },
            t.raw_mut_unit,
            o0,
        );
        let _p_u8_2 = fb.op(
            b0,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: p_unit,
                from: t.raw_mut_unit,
                to: t.raw_mut_u8,
            },
            t.raw_mut_u8,
            o0,
        );
        fb.terminate(b0, RTerm::Return(None));
        assert!(
            analyze_func_utf16_chains(&fb.finish(), &t.fx.interns.types, &t.fx.interns)
                .illegal_reason
                .is_some(),
            "chained *mut u16 -> *mut () -> *mut u8 MUST be rejected"
        );

        // 9. Whole-program `compute_utf16_str_plan`: `Vec<u16>::into_iter` + out-of-line
        //    `IntoIter::next` + `VecClone` + `VecExtendFromSlice` (no `StrFromUtf16` or
        //    `HashMap<Vec<u16>>`) commits cleanly and marks `DropGlue(IntoIter<u16, Global>)` no-op;
        //    calling `IntoIter::as_mut_slice` declines.
        let build_whole_program_root = |call_as_mut_slice: bool| {
            let (mut fb, b0, _, vec_mut, vec_ref, _, _, nn, cap, zero, one) =
                build_into_iter_prefix(t.fx.unit_ty);
            let cloned = fb.op(
                b0,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: test_item(510),
                        link_name: t.fx.sym_vec_clone,
                    },
                    args: vec![vec_ref],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::VecClone),
                },
                t.fx.vec_u16_ty,
                o0,
            );
            let cloned_ref = fb.op(
                b0,
                OpKind::BorrowView {
                    root: Root::Value(cloned),
                    path: Vec::new(),
                    mutable: false,
                },
                t.fx.ref_vec_u16,
                o0,
            );
            let cloned_slice = fb.op(
                b0,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: test_item(511),
                        link_name: t.fx.sym_vec_as_slice,
                    },
                    args: vec![cloned_ref],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
                },
                t.fx.ref_slice_u16,
                o0,
            );
            fb.effect(
                b0,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: test_item(512),
                        link_name: t.sym_extend_from_slice,
                    },
                    args: vec![vec_mut, cloned_slice],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::VecExtendFromSlice),
                },
                o0,
            );
            let iter_agg = fb.op(
                b0,
                OpKind::Aggregate {
                    ty: t.into_iter_u16,
                    variant: 0,
                    active_field: None,
                    fields: vec![nn, cap, zero, one],
                },
                t.into_iter_u16,
                o0,
            );
            let c_iter = fb.cell(t.into_iter_u16, false, o0);
            fb.effect(b0, OpKind::CellAlloc(c_iter), o0);
            fb.effect(
                b0,
                OpKind::CellStore {
                    cell: c_iter,
                    v: iter_agg,
                },
                o0,
            );
            let r_iter = fb.op(
                b0,
                OpKind::BorrowView {
                    root: Root::Cell(c_iter),
                    path: Vec::new(),
                    mutable: true,
                },
                t.mut_ref_into_iter_u16,
                o0,
            );
            if call_as_mut_slice {
                let _ = fb.op(
                    b0,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: test_item(514),
                            link_name: t.sym_into_iter_as_mut_slice,
                        },
                        args: vec![r_iter],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    t.fx.mut_ref_slice_u16,
                    o0,
                );
            } else {
                let _ = fb.op(
                    b0,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: test_item(513),
                            link_name: t.sym_into_iter_next,
                        },
                        args: vec![r_iter],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    t.fx.opt_u16_ty,
                    o0,
                );
            }
            fb.effect(
                b0,
                OpKind::Drop {
                    root: Root::Cell(c_iter),
                    path: Vec::new(),
                    glue: DropGlue::Direct(DirectItemRef {
                        item: test_item(505),
                        link_name: t.sym_drop_into_iter,
                    }),
                },
                o0,
            );
            fb.terminate(b0, RTerm::Return(None));
            fb.finish()
        };

        let root_ok = build_whole_program_root(false);
        let root_mut_slice = build_whole_program_root(true);

        // Out-of-line `IntoIter::next(&mut IntoIter<u16, Global>) -> Option<u16>`.
        let mut next_fb = FuncBuilder::new(
            test_item(513),
            test_sig(vec![t.mut_ref_into_iter_u16], t.fx.opt_u16_ty),
        );
        let nb0 = FuncBuilder::ENTRY;
        let self_ref = next_fb.param(t.mut_ref_into_iter_u16, o0);
        let r_buf = next_fb.op(
            nb0,
            OpKind::BorrowView {
                root: Root::Value(self_ref),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: t.non_null_u16,
                    },
                ],
                mutable: false,
            },
            t.ref_non_null_u16,
            o0,
        );
        let loaded_nn = next_fb.op(nb0, OpKind::Deref(r_buf), t.non_null_u16, o0);
        let _w = next_fb.op(
            nb0,
            OpKind::Intrinsic {
                name: t.sym_read_via_copy,
                types: vec![t.fx.u16_ty],
                args: vec![loaded_nn],
                fallback: None,
                track_caller: CallerLocation::None,
            },
            t.fx.u16_ty,
            o0,
        );
        next_fb.terminate(nb0, RTerm::Unreachable);
        let next_func = next_fb.finish();

        // Out-of-line `IntoIter::as_mut_slice(&mut IntoIter<u16, Global>) -> &mut [u16]`.
        let mut mut_sl_fb = FuncBuilder::new(
            test_item(514),
            test_sig(vec![t.mut_ref_into_iter_u16], t.fx.mut_ref_slice_u16),
        );
        let _ = mut_sl_fb.param(t.mut_ref_into_iter_u16, o0);
        mut_sl_fb.terminate(FuncBuilder::ENTRY, RTerm::Unreachable);
        let mut_sl_func = mut_sl_fb.finish();

        // `DropGlue` for `IntoIter<u16, Global>` calling `TypedDealloc`.
        let mut dg_fb = FuncBuilder::new(
            test_item(505),
            test_sig(vec![t.mut_ref_into_iter_u16], t.fx.unit_ty),
        );
        let db0 = FuncBuilder::ENTRY;
        let dg_self = dg_fb.param(t.mut_ref_into_iter_u16, o0);
        let dg_buf_r = dg_fb.op(
            db0,
            OpKind::BorrowView {
                root: Root::Value(dg_self),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: t.non_null_u16,
                    },
                ],
                mutable: false,
            },
            t.ref_non_null_u16,
            o0,
        );
        let dg_buf = dg_fb.op(db0, OpKind::Deref(dg_buf_r), t.non_null_u16, o0);
        let dg_cap_r = dg_fb.op(
            db0,
            OpKind::BorrowView {
                root: Root::Value(dg_self),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 1,
                        ty: t.fx.usize_ty,
                    },
                ],
                mutable: false,
            },
            t.ref_usize,
            o0,
        );
        let dg_cap = dg_fb.op(db0, OpKind::Deref(dg_cap_r), t.fx.usize_ty, o0);
        dg_fb.effect(
            db0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: test_item(507),
                    link_name: t.sym_dealloc,
                },
                args: vec![dg_buf, dg_cap],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::TypedDealloc),
            },
            o0,
        );
        dg_fb.terminate(db0, RTerm::Return(None));
        let dg_func = dg_fb.finish();

        let interns_arc = Arc::new(t.fx.interns);
        let mk_item =
            |name: &str, func: &Func, linkage: Linkage, semantic: BodySemantic| -> LinkItem {
                let fb = FnBody {
                    item: func.item,
                    signature: func.sig.clone(),
                    semantic,
                    locals: IndexVec::new(),
                    blocks: IndexVec::new(),
                };
                let summary = ItemSummary::synthetic_available(JsName::from(name), Some(func.item))
                    .with_linkage(linkage.clone());
                LinkItem {
                    name: JsName::from(name),
                    kind: ItemKind::Fn,
                    js: String::new(),
                    refs: BTreeSet::new(),
                    zombies: Vec::new(),
                    linkage,
                    debug_path: name.to_owned(),
                    crate_name: "test".to_owned(),
                    map: ItemMap::default(),
                    dts: None,
                    optimization: OptimizationInfo::default(),
                    allocator_provider: AllocatorProvider::Default,
                    synthesized: None,
                    jir: LinkJir::from_decoded(
                        summary,
                        Body::Function(fb),
                        mires_object::jir::origin::OriginTable::empty(StrId(0)),
                        Arc::clone(&interns_arc),
                    ),
                }
            };

        let run_plan = |root_func: &Func| -> Utf16StrPlan {
            let root_name = JsName::from("root_fn");
            let next_name = JsName::from("into_iter_u16_next");
            let mut_sl_name = JsName::from("into_iter_u16_as_mut_slice");
            let dg_name = JsName::from("drop_into_iter_u16");

            let mut table = BTreeMap::new();
            table.insert(
                root_name.clone(),
                mk_item(
                    "root_fn",
                    root_func,
                    Linkage::rooted(root_name.clone()),
                    BodySemantic::Ordinary,
                ),
            );
            table.insert(
                next_name.clone(),
                mk_item(
                    "into_iter_u16_next",
                    &next_func,
                    Linkage::internal(),
                    BodySemantic::Ordinary,
                ),
            );
            table.insert(
                mut_sl_name.clone(),
                mk_item(
                    "into_iter_u16_as_mut_slice",
                    &mut_sl_func,
                    Linkage::internal(),
                    BodySemantic::Ordinary,
                ),
            );
            table.insert(
                dg_name.clone(),
                mk_item(
                    "drop_into_iter_u16",
                    &dg_func,
                    Linkage::internal(),
                    BodySemantic::DropGlue {
                        ty: t.into_iter_u16,
                        loop_bound: mires_object::jir::semantic::DropGlueLoop::BoundedStd,
                    },
                ),
            );

            let mut funcs: BTreeMap<JsName, Result<&Func, Decline>> = BTreeMap::new();
            funcs.insert(root_name, Ok(root_func));
            funcs.insert(next_name, Ok(&next_func));
            funcs.insert(mut_sl_name, Ok(&mut_sl_func));
            funcs.insert(dg_name, Ok(&dg_func));

            let live: BTreeSet<JsName> = table.keys().cloned().collect();
            let heap = HeapPlan::default()
                .with_native_vec(true)
                .with_native_string(true)
                .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::None);
            let opts = Opts::default().with_optimized();
            let repr = ReprOutcome::default();
            compute_utf16_str_plan(&table, &funcs, &repr, &live, &heap, false, &opts)
        };

        let ok_plan = run_plan(&root_ok);
        assert!(
            ok_plan.enabled,
            "IntoIter<u16, Global> + VecClone + VecExtendFromSlice must commit to Utf16StrPlan"
        );
        assert!(
            ok_plan
                .noop_u16_drops
                .contains(&JsName::from("drop_into_iter_u16")),
            "DropGlue for IntoIter<u16, Global> must be recorded as a no-op drop"
        );
        assert!(
            ok_plan
                .reachable
                .contains(&JsName::from("into_iter_u16_next")),
            "out-of-line IntoIter::next callee must be audited and kept reachable"
        );

        assert!(
            !run_plan(&root_mut_slice).enabled,
            "IntoIter::as_mut_slice returning &mut [u16] MUST decline Utf16StrPlan"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "builds two synthetic SSA functions covering typed_array_u16 classification and push-pop/truncate identities"
    )]
    fn selective_typed_array_u16_and_push_pop_identities_are_fail_closed() {
        let mut interns = Interns::default();
        let t_u16 = TypeId(10);
        let t_usize = TypeId(11);
        let t_bool = TypeId(12);
        let t_unit = TypeId(13);
        let t_slice_u16 = TypeId(14);
        let t_ref_slice_u16 = TypeId(15);
        let t_vec_u16 = TypeId(16);
        let t_ref_vec_u16 = TypeId(17);
        let t_mut_vec_u16 = TypeId(18);
        let t_opt_u16 = TypeId(19);
        let t_res_str = TypeId(20);

        let sized =
            |sz: u64, al: u64| LayoutFacts::sized(sz, std::num::NonZeroU64::new(al).unwrap());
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
        interns.intern_type(TypeDescriptor {
            id: t_bool,
            name: None,
            kind: TypeKind::Bool,
            layout: sized(1, 1),
            js: JsFacts::plain(t_bool),
        });
        interns.intern_type(TypeDescriptor {
            id: t_unit,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(t_unit),
        });
        interns.intern_type(TypeDescriptor {
            id: t_slice_u16,
            name: None,
            kind: TypeKind::Slice(t_u16),
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(2).unwrap()),
            js: JsFacts::plain(t_slice_u16),
        });
        interns.intern_type(TypeDescriptor {
            id: t_ref_slice_u16,
            name: None,
            kind: TypeKind::Reference {
                mutable: false,
                pointee: t_slice_u16,
            },
            layout: sized(16, 8),
            js: JsFacts::plain(t_ref_slice_u16),
        });
        let sym_vec = interns.intern_str("alloc::vec::Vec");
        interns.intern_type(TypeDescriptor {
            id: t_vec_u16,
            name: Some(sym_vec),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 16,
                },
                args: vec![t_u16],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sym_vec,
                    fields: IndexVec::new(),
                    meta: mires_object::jir::types::StructMeta {
                        candidate: mires_object::jir::types::StructCandidate::Vec(
                            mires_object::jir::types::HeapAllocator::Global,
                        ),
                        ..mires_object::jir::types::StructMeta::default()
                    },
                },
            },
            layout: sized(24, 8),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_vec_u16)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: t_ref_vec_u16,
            name: None,
            kind: TypeKind::Reference {
                mutable: false,
                pointee: t_vec_u16,
            },
            layout: sized(8, 8),
            js: JsFacts::plain(t_ref_vec_u16),
        });
        interns.intern_type(TypeDescriptor {
            id: t_mut_vec_u16,
            name: None,
            kind: TypeKind::Reference {
                mutable: true,
                pointee: t_vec_u16,
            },
            layout: sized(8, 8),
            js: JsFacts::plain(t_mut_vec_u16),
        });
        interns.intern_type(TypeDescriptor {
            id: t_opt_u16,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: sized(4, 4),
            js: JsFacts::plain(t_opt_u16),
        });
        interns.intern_type(TypeDescriptor {
            id: t_res_str,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: sized(4, 4),
            js: JsFacts::plain(t_res_str),
        });

        let sym_new = interns.intern_str("vec_new");
        let sym_push = interns.intern_str("vec_push");
        let sym_pop = interns.intern_str("vec_pop");
        let sym_trunc = interns.intern_str("vec_trunc");
        let sym_clone = interns.intern_str("vec_clone");
        let sym_as_slice = interns.intern_str("vec_as_slice");
        let sym_from_utf16 = interns.intern_str("str_from_utf16");

        let mk_std =
            |sym: mires_object::jir::StrId, std_op: StandardOperation, args: Vec<ValueId>| {
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: u64::from(sym.0),
                            },
                            instantiation: 0,
                        },
                        link_name: sym,
                    },
                    args,
                    semantic: CallSemantic::Standard(std_op),
                    track_caller: mires_object::jir::origin::CallerLocation::None,
                }
            };

        // Case 1: Loop-pushed numeric `Vec<u16>` + `StrFromUtf16(&v)` classifies as
        // `typed_array_u16` and elides `NativeVecAsSlice` directly into `StrFromUtf16`.
        let mut fb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_bool, t_u16],
                result: t_res_str,
                abi: AbiSignature::default(),
            },
        );
        let b0 = FuncBuilder::ENTRY;
        let b_loop = fb.block();
        let b_exit = fb.block();
        let p_cond = fb.param(t_bool, OriginId(0));
        let p_ch = fb.param(t_u16, OriginId(0));
        let c_num = fb.cell(t_vec_u16, false, OriginId(0));
        fb.effect(b0, OpKind::CellAlloc(c_num), OriginId(0));
        let v_init = fb.op(
            b0,
            mk_std(sym_new, StandardOperation::NativeVecNew, Vec::new()),
            t_vec_u16,
            OriginId(0),
        );
        fb.effect(
            b0,
            OpKind::CellStore {
                cell: c_num,
                v: v_init,
            },
            OriginId(0),
        );
        fb.terminate(b0, RTerm::Goto(BlockTarget::new(b_loop, Vec::new())));

        let r_mut = fb.op(
            b_loop,
            OpKind::BorrowView {
                root: Root::Cell(c_num),
                path: Vec::new(),
                mutable: true,
            },
            t_mut_vec_u16,
            OriginId(0),
        );
        fb.effect(
            b_loop,
            mk_std(
                sym_push,
                StandardOperation::NativeVecPush,
                vec![r_mut, p_ch],
            ),
            OriginId(0),
        );
        fb.terminate(
            b_loop,
            RTerm::Switch {
                scrut: p_cond,
                scrut_ty: t_bool,
                cases: vec![mires_jir_ssa::repr::SwitchCase::bare(1, b_loop)],
                default: BlockTarget::bare(b_exit),
            },
        );

        let r_ref = fb.op(
            b_exit,
            OpKind::BorrowView {
                root: Root::Cell(c_num),
                path: Vec::new(),
                mutable: false,
            },
            t_ref_vec_u16,
            OriginId(0),
        );
        let sl = fb.op(
            b_exit,
            mk_std(
                sym_as_slice,
                StandardOperation::NativeVecAsSlice,
                vec![r_ref],
            ),
            t_ref_slice_u16,
            OriginId(0),
        );
        let res = fb.op(
            b_exit,
            mk_std(sym_from_utf16, StandardOperation::StrFromUtf16, vec![sl]),
            t_res_str,
            OriginId(0),
        );
        fb.terminate(b_exit, RTerm::Return(Some(res)));
        let chains = analyze_func_utf16_chains(&fb.finish(), &interns.types, &interns);
        assert!(
            chains.illegal_reason.is_none(),
            "{:?}",
            chains.illegal_reason
        );
        assert!(
            chains.typed_array_u16_cells.contains(&c_num),
            "loop-pushed numeric Vec<u16> must classify as typed_array_u16"
        );
        assert!(
            chains.typed_array_as_slice_elided.contains(&sl)
                && chains.typed_array_as_slice_vec_refs.get(&sl) == Some(&r_ref),
            "StrFromUtf16(&v) must elide NativeVecAsSlice directly to &v"
        );

        // Case 2: Cloned `Vec<u16>` with dominating `NativeVecPush` -> `NativeVecPop` & `VecTruncate`
        // stays `Utf16Str` (NOT `typed_array_u16`) and records push-pop/push-truncate identity pairs.
        let mut fb2 = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 2,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_bool, t_u16, t_usize],
                result: t_vec_u16,
                abi: AbiSignature::default(),
            },
        );
        let e0 = FuncBuilder::ENTRY;
        let e_pop = fb2.block();
        let e_trunc = fb2.block();
        let e_ret = fb2.block();
        let q_cond = fb2.param(t_bool, OriginId(0));
        let q_ch = fb2.param(t_u16, OriginId(0));
        let q_n = fb2.param(t_usize, OriginId(0));
        let c_str = fb2.cell(t_vec_u16, false, OriginId(0));
        fb2.effect(e0, OpKind::CellAlloc(c_str), OriginId(0));
        let w0 = fb2.op(
            e0,
            mk_std(sym_new, StandardOperation::NativeVecNew, Vec::new()),
            t_vec_u16,
            OriginId(0),
        );
        fb2.effect(e0, OpKind::CellStore { cell: c_str, v: w0 }, OriginId(0));
        let rm0 = fb2.op(
            e0,
            OpKind::BorrowView {
                root: Root::Cell(c_str),
                path: Vec::new(),
                mutable: true,
            },
            t_mut_vec_u16,
            OriginId(0),
        );
        fb2.effect(
            e0,
            mk_std(sym_push, StandardOperation::NativeVecPush, vec![rm0, q_ch]),
            OriginId(0),
        );
        let rr0 = fb2.op(
            e0,
            OpKind::BorrowView {
                root: Root::Cell(c_str),
                path: Vec::new(),
                mutable: false,
            },
            t_ref_vec_u16,
            OriginId(0),
        );
        let _cloned = fb2.op(
            e0,
            mk_std(sym_clone, StandardOperation::VecClone, vec![rr0]),
            t_vec_u16,
            OriginId(0),
        );
        fb2.terminate(
            e0,
            RTerm::Switch {
                scrut: q_cond,
                scrut_ty: t_bool,
                cases: vec![mires_jir_ssa::repr::SwitchCase::bare(1, e_pop)],
                default: BlockTarget::bare(e_trunc),
            },
        );
        let rm1 = fb2.op(
            e_pop,
            OpKind::BorrowView {
                root: Root::Cell(c_str),
                path: Vec::new(),
                mutable: true,
            },
            t_mut_vec_u16,
            OriginId(0),
        );
        let _popped = fb2.op(
            e_pop,
            mk_std(sym_pop, StandardOperation::NativeVecPop, vec![rm1]),
            t_opt_u16,
            OriginId(0),
        );
        fb2.terminate(e_pop, RTerm::Goto(BlockTarget::bare(e_ret)));

        let rm2 = fb2.op(
            e_trunc,
            OpKind::BorrowView {
                root: Root::Cell(c_str),
                path: Vec::new(),
                mutable: true,
            },
            t_mut_vec_u16,
            OriginId(0),
        );
        fb2.effect(
            e_trunc,
            mk_std(sym_trunc, StandardOperation::VecTruncate, vec![rm2, q_n]),
            OriginId(0),
        );
        fb2.terminate(e_trunc, RTerm::Goto(BlockTarget::bare(e_ret)));

        let final_v = fb2.op(e_ret, OpKind::CellLoad(c_str), t_vec_u16, OriginId(0));
        fb2.terminate(e_ret, RTerm::Return(Some(final_v)));

        let chains2 = analyze_func_utf16_chains(&fb2.finish(), &interns.types, &interns);
        assert!(
            chains2.illegal_reason.is_none(),
            "{:?}",
            chains2.illegal_reason
        );
        assert!(
            !chains2.typed_array_u16_cells.contains(&c_str),
            "cloned/returned Vec<u16> must stay Utf16Str"
        );
        assert_eq!(chains2.push_saves.len(), 1, "push site must be saved once");
        assert_eq!(
            chains2.pop_restores.len(),
            1,
            "dominated pop must restore pre-push buf"
        );
        assert_eq!(
            chains2.trunc_restores.len(),
            1,
            "dominated truncate must restore pre-push buf"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests unreachable/dead Vec<u16> Aggregate skipping vs live Aggregate fail-closed and non-escaping vs escaping struct-field typed_array_u16 promotion"
    )]
    fn utf16_str_dead_aggregate_and_struct_field_typed_array_u16() {
        use mires_object::jir::types::{FieldDescriptor, HeapAllocator};
        use mires_object::jir::StrId;
        let mut interns = Interns::default();
        let sym_vec = interns.intern_str("Vec");
        let sym_global = interns.intern_str("Global");
        let sym_writer = interns.intern_str("Writer");
        let sym_buf = interns.intern_str("buf");
        let sym_len = interns.intern_str("len");
        let sym_width = interns.intern_str("width");
        let sym_words = interns.intern_str("words");
        let sym_new = interns.intern_str("mires_vec_new");
        let sym_push = interns.intern_str("mires_vec_push");
        let sym_as_slice = interns.intern_str("mires_vec_as_slice");
        let sym_escape = interns.intern_str("escape_writer");

        let sized = |size: u64, align: u64| {
            LayoutFacts::sized(size, std::num::NonZeroU64::new(align).unwrap())
        };
        let t_unit = TypeId(1);
        interns.intern_type(TypeDescriptor {
            id: t_unit,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: sized(0, 1),
            js: JsFacts::plain(t_unit),
        });
        let t_bool = TypeId(2);
        interns.intern_type(TypeDescriptor {
            id: t_bool,
            name: None,
            kind: TypeKind::Bool,
            layout: sized(1, 1),
            js: JsFacts::plain(t_bool),
        });
        let t_u16 = TypeId(3);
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
        let t_usize = TypeId(4);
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
        let t_global = TypeId(5);
        interns.intern_type(TypeDescriptor {
            id: t_global,
            name: Some(sym_global),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 5,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sym_global,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(0, 1),
            js: JsFacts::plain(t_global),
        });
        let t_vec_u16 = TypeId(6);
        interns.intern_type(TypeDescriptor {
            id: t_vec_u16,
            name: Some(sym_vec),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 6,
                },
                args: vec![t_u16, t_global],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sym_vec,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(sym_buf),
                            ty: t_usize,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(sym_len),
                            ty: t_usize,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: sized(16, 8),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_vec_u16)
            },
        });
        let t_mut_vec_u16 = TypeId(7);
        interns.intern_type(TypeDescriptor {
            id: t_mut_vec_u16,
            name: None,
            kind: TypeKind::Reference {
                mutable: true,
                pointee: t_vec_u16,
            },
            layout: sized(8, 8),
            js: JsFacts::plain(t_mut_vec_u16),
        });
        let t_ref_vec_u16 = TypeId(8);
        interns.intern_type(TypeDescriptor {
            id: t_ref_vec_u16,
            name: None,
            kind: TypeKind::Reference {
                mutable: false,
                pointee: t_vec_u16,
            },
            layout: sized(8, 8),
            js: JsFacts::plain(t_ref_vec_u16),
        });
        let t_slice_u16 = TypeId(9);
        interns.intern_type(TypeDescriptor {
            id: t_slice_u16,
            name: None,
            kind: TypeKind::Slice(t_u16),
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(2).unwrap()),
            js: JsFacts::plain(t_slice_u16),
        });
        let t_ref_slice_u16 = TypeId(10);
        interns.intern_type(TypeDescriptor {
            id: t_ref_slice_u16,
            name: None,
            kind: TypeKind::Reference {
                mutable: false,
                pointee: t_slice_u16,
            },
            layout: sized(16, 8),
            js: JsFacts::plain(t_ref_slice_u16),
        });
        let t_writer = TypeId(11);
        interns.intern_type(TypeDescriptor {
            id: t_writer,
            name: Some(sym_writer),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 11,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sym_writer,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(sym_width),
                            ty: t_usize,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(sym_words),
                            ty: t_vec_u16,
                            offset: 8,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: sized(24, 8),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_writer)
            },
        });
        let t_mut_writer = TypeId(12);
        interns.intern_type(TypeDescriptor {
            id: t_mut_writer,
            name: None,
            kind: TypeKind::Reference {
                mutable: true,
                pointee: t_writer,
            },
            layout: sized(8, 8),
            js: JsFacts::plain(t_mut_writer),
        });

        let mk_std = |sym: StrId, op: StandardOperation, args: Vec<ValueId>| OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: op as u64,
                    },
                    instantiation: 0,
                },
                link_name: sym,
            },
            args,
            semantic: CallSemantic::Standard(op),
            track_caller: CallerLocation::None,
        };

        // 1. Dead (zero-use) and CFG-unreachable `OpKind::Aggregate` of `Vec<u16>` must be allowed
        // (dead one skipped), while live reachable `OpKind::Aggregate` MUST fail closed.
        let mut fb_dead = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 10,
                },
                instantiation: 0,
            },
            Signature {
                arguments: Vec::new(),
                result: t_unit,
                abi: AbiSignature::default(),
            },
        );
        let e0 = FuncBuilder::ENTRY;
        let dead_blk = fb_dead.block();
        let z0 = fb_dead.op(
            e0,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            t_usize,
            OriginId(0),
        );
        let dead_agg = fb_dead.op(
            e0,
            OpKind::Aggregate {
                ty: t_vec_u16,
                variant: 0,
                active_field: None,
                fields: vec![z0, z0],
            },
            t_vec_u16,
            OriginId(0),
        );
        fb_dead.terminate(e0, RTerm::Return(None));
        let z1 = fb_dead.op(
            dead_blk,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            t_usize,
            OriginId(0),
        );
        let unreach_agg = fb_dead.op(
            dead_blk,
            OpKind::Aggregate {
                ty: t_vec_u16,
                variant: 0,
                active_field: None,
                fields: vec![z1, z1],
            },
            t_vec_u16,
            OriginId(0),
        );
        fb_dead.terminate(dead_blk, RTerm::Return(Some(unreach_agg)));
        let chains_dead = analyze_func_utf16_chains(&fb_dead.finish(), &interns.types, &interns);
        assert!(
            chains_dead.illegal_reason.is_none(),
            "dead + unreachable Vec<u16> Aggregate should pass, got {:?}",
            chains_dead.illegal_reason
        );
        assert!(
            chains_dead.skipped_values.contains(&dead_agg),
            "dead Vec<u16> Aggregate must be recorded in skipped_values"
        );

        let mut fb_live = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 11,
                },
                instantiation: 0,
            },
            Signature {
                arguments: Vec::new(),
                result: t_vec_u16,
                abi: AbiSignature::default(),
            },
        );
        let z2 = fb_live.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            t_usize,
            OriginId(0),
        );
        let len1 = fb_live.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            t_usize,
            OriginId(0),
        );
        let live_agg = fb_live.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: t_vec_u16,
                variant: 0,
                active_field: None,
                fields: vec![z2, len1],
            },
            t_vec_u16,
            OriginId(0),
        );
        fb_live.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(live_agg)));
        let chains_live = analyze_func_utf16_chains(&fb_live.finish(), &interns.types, &interns);
        assert_eq!(
            chains_live.illegal_reason,
            Some("raw Aggregate construction of u16 container"),
            "live reachable non-empty Vec<u16> Aggregate must fail closed"
        );

        // 2. Non-escaping local `Writer { width, words: Vec<u16> }` struct cell with loop push
        // promotes `words` to `typed_array_u16_values`; escaping `&mut Writer` fails closed.
        let build_writer = |escape: bool| -> (Func, ValueId, ValueId) {
            let mut fb = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: if escape { 13 } else { 12 },
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![t_bool, t_u16],
                    result: t_unit,
                    abi: AbiSignature::default(),
                },
            );
            let entry = FuncBuilder::ENTRY;
            let b_loop = fb.block();
            let b_exit = fb.block();
            let p_cond = fb.param(t_bool, OriginId(0));
            let p_ch = fb.param(t_u16, OriginId(0));
            let w0 = fb.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: 16,
                    width: IntWidth::W32,
                }),
                t_usize,
                OriginId(0),
            );
            let v_new = fb.op(
                entry,
                mk_std(sym_new, StandardOperation::NativeVecNew, Vec::new()),
                t_vec_u16,
                OriginId(0),
            );
            let writer_agg = fb.op(
                entry,
                OpKind::Aggregate {
                    ty: t_writer,
                    variant: 0,
                    active_field: None,
                    fields: vec![w0, v_new],
                },
                t_writer,
                OriginId(0),
            );
            let c_writer = fb.cell(t_writer, false, OriginId(0));
            fb.effect(entry, OpKind::CellAlloc(c_writer), OriginId(0));
            fb.effect(
                entry,
                OpKind::CellStore {
                    cell: c_writer,
                    v: writer_agg,
                },
                OriginId(0),
            );
            fb.terminate(entry, RTerm::Goto(BlockTarget::bare(b_loop)));

            let r_words = fb.op(
                b_loop,
                OpKind::BorrowView {
                    root: Root::Cell(c_writer),
                    path: vec![Proj::Field {
                        field: 1,
                        ty: t_vec_u16,
                    }],
                    mutable: true,
                },
                t_mut_vec_u16,
                OriginId(0),
            );
            fb.effect(
                b_loop,
                mk_std(
                    sym_push,
                    StandardOperation::NativeVecPush,
                    vec![r_words, p_ch],
                ),
                OriginId(0),
            );
            if escape {
                let r_whole = fb.op(
                    b_loop,
                    OpKind::BorrowView {
                        root: Root::Cell(c_writer),
                        path: Vec::new(),
                        mutable: true,
                    },
                    t_mut_writer,
                    OriginId(0),
                );
                fb.effect(
                    b_loop,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 3,
                                    local_hash: 99,
                                },
                                instantiation: 0,
                            },
                            link_name: sym_escape,
                        },
                        args: vec![r_whole],
                        semantic: CallSemantic::Ordinary,
                        track_caller: CallerLocation::None,
                    },
                    OriginId(0),
                );
            }
            fb.terminate(
                b_loop,
                RTerm::Switch {
                    scrut: p_cond,
                    scrut_ty: t_bool,
                    cases: vec![mires_jir_ssa::repr::SwitchCase::bare(1, b_loop)],
                    default: BlockTarget::bare(b_exit),
                },
            );
            let r_words_exit = fb.op(
                b_exit,
                OpKind::BorrowView {
                    root: Root::Cell(c_writer),
                    path: vec![Proj::Field {
                        field: 1,
                        ty: t_vec_u16,
                    }],
                    mutable: false,
                },
                t_ref_vec_u16,
                OriginId(0),
            );
            let _sl = fb.op(
                b_exit,
                mk_std(
                    sym_as_slice,
                    StandardOperation::NativeVecAsSlice,
                    vec![r_words_exit],
                ),
                t_ref_slice_u16,
                OriginId(0),
            );
            fb.effect(
                b_exit,
                OpKind::Drop {
                    root: Root::Cell(c_writer),
                    path: Vec::new(),
                    glue: DropGlue::None,
                },
                OriginId(0),
            );
            fb.terminate(b_exit, RTerm::Return(None));
            (fb.finish(), v_new, r_words)
        };

        let (f_local, v_new_local, r_words_local) = build_writer(false);
        let c_local = analyze_func_utf16_chains(&f_local, &interns.types, &interns);
        assert!(
            c_local.illegal_reason.is_none(),
            "{:?}",
            c_local.illegal_reason
        );
        assert!(
            c_local.typed_array_u16_values.contains(&v_new_local)
                && c_local.typed_array_u16_values.contains(&r_words_local),
            "non-escaping local struct-field Vec<u16> accumulator must promote to typed_array_u16"
        );

        let (f_esc, v_new_esc, r_words_esc) = build_writer(true);
        let c_esc = analyze_func_utf16_chains(&f_esc, &interns.types, &interns);
        assert!(
            !c_esc.typed_array_u16_values.contains(&v_new_esc)
                && !c_esc.typed_array_u16_values.contains(&r_words_esc),
            "escaping local struct cell MUST fail closed and stay Utf16Str"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests empty Vec<u16> Aggregate, fresh EncodeUtf16 Aggregate, fail-closed negatives, and collect_encode_utf16_abi_opaque_types"
    )]
    fn empty_u16_vec_and_encode_utf16_aggregates_and_abi_opaque_collection() {
        use mires_object::index_vec::IndexVec;
        use mires_object::item::Linkage;
        use mires_object::jir::semantic::{Body, BodySemantic, FnBody};
        use mires_object::jir::types::{
            FieldDescriptor, FieldKey, HeapAllocator, IntWidth, JsFacts, JsShape, LayoutFacts,
            NominalAbi, PinnedBoundary, PointerForm, StructCandidate, StructMeta, TypeDescriptor,
        };

        let mut interns = Interns::new();
        let sym_raw_vec = interns.intern_str("RawVec");
        let sym_buf = interns.intern_str("buf");
        let sym_len = interns.intern_str("len");
        let sym_vec = interns.intern_str("Vec");
        let sym_chars = interns.intern_str("Chars");
        let sym_enc = interns.intern_str("EncodeUtf16");
        let sym_f_chars = interns.intern_str("chars");
        let sym_f_extra = interns.intern_str("extra");
        let sym_str_chars = interns.intern_str("core$str$chars");
        let sym_enc_next = interns.intern_str("core$str$iter$EncodeUtf16$next");
        let sym_none = interns.intern_str("None");
        let sym_some = interns.intern_str("Some");
        let sym_f0 = interns.intern_str("0");

        let mk_td = |id: TypeId, kind: TypeKind, is_indirect: bool| TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect,
                ..JsFacts::plain(id)
            },
        };

        let t_u16 = TypeId(10);
        let t_usize = TypeId(11);
        let t_raw_vec = TypeId(12);
        let t_vec_u16 = TypeId(13);
        let t_str = TypeId(14);
        let t_ref_str = TypeId(15);
        let t_chars = TypeId(16);
        let t_enc = TypeId(17);
        let t_slice_u16 = TypeId(18);
        let t_ref_slice_u16 = TypeId(19);
        let t_mut_enc = TypeId(20);
        let t_opt_u16 = TypeId(21);

        interns.intern_type(mk_td(
            t_u16,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W16,
            },
            false,
        ));
        interns.intern_type(mk_td(
            t_usize,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            false,
        ));
        interns.intern_type(mk_td(
            t_raw_vec,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 1,
                },
                args: vec![t_u16],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sym_raw_vec,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            false,
        ));
        interns.intern_type(mk_td(
            t_vec_u16,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 2,
                },
                args: vec![t_u16],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sym_vec,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(sym_buf),
                            ty: t_raw_vec,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(sym_len),
                            ty: t_usize,
                            offset: 8,
                        },
                    ]),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            true,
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
        interns.intern_type(mk_td(
            t_chars,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 3,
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
        ));
        interns.intern_type(mk_td(
            t_enc,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 4,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sym_enc,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(sym_f_chars),
                            ty: t_chars,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(sym_f_extra),
                            ty: t_u16,
                            offset: 16,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            true,
        ));
        let mut d_su16 = mk_td(t_slice_u16, TypeKind::Slice(t_u16), true);
        d_su16.layout = LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(2).unwrap());
        interns.intern_type(d_su16);
        let mut d_rsu16 = mk_td(
            t_ref_slice_u16,
            TypeKind::Reference {
                pointee: t_slice_u16,
                mutable: false,
            },
            false,
        );
        d_rsu16.js.shape = JsShape::Pointer(PointerForm::FatSlice);
        interns.intern_type(d_rsu16);
        let mut d_mut_enc = mk_td(
            t_mut_enc,
            TypeKind::Reference {
                pointee: t_enc,
                mutable: true,
            },
            false,
        );
        d_mut_enc.js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.intern_type(d_mut_enc);
        interns.intern_type(mk_td(
            t_opt_u16,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 5,
                },
                args: vec![t_u16],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        mires_object::jir::types::VariantDescriptor {
                            name: sym_none,
                            logical_discr: 0,
                            fields: IndexVec::new(),
                        },
                        mires_object::jir::types::VariantDescriptor {
                            name: sym_some,
                            logical_discr: 1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(sym_f0),
                                ty: t_u16,
                                offset: 0,
                            }]),
                        },
                    ]),
                    tag_layout: mires_object::jir::types::EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: mires_object::jir::types::EnumMeta {
                        boundary_kind: mires_object::jir::types::EnumBoundaryKind::Option,
                        ..mires_object::jir::types::EnumMeta::default()
                    },
                },
            },
            true,
        ));

        let build_case = |vec_len: u128, enc_extra: u128| {
            let mut fb = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 3,
                        local_hash: 1,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![t_ref_str],
                    result: t_vec_u16,
                    abi: AbiSignature::default(),
                },
            );
            let p_s = fb.param(t_ref_str, OriginId(0));
            let e = FuncBuilder::ENTRY;
            let raw_buf = fb.op(
                e,
                OpKind::Const(ConstTree::Aggregate(Vec::new())),
                t_raw_vec,
                OriginId(0),
            );
            let len_c = fb.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: vec_len,
                    width: IntWidth::W32,
                }),
                t_usize,
                OriginId(0),
            );
            let vec_agg = fb.op(
                e,
                OpKind::Aggregate {
                    ty: t_vec_u16,
                    variant: 0,
                    active_field: None,
                    fields: vec![raw_buf, len_c],
                },
                t_vec_u16,
                OriginId(0),
            );
            let ch = fb.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 50,
                            },
                            instantiation: 0,
                        },
                        link_name: sym_str_chars,
                    },
                    args: vec![p_s],
                    semantic: CallSemantic::Standard(StandardOperation::StrChars),
                    track_caller: CallerLocation::None,
                },
                t_chars,
                OriginId(0),
            );
            let extra_c = fb.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: enc_extra,
                    width: IntWidth::W16,
                }),
                t_u16,
                OriginId(0),
            );
            let enc_agg = fb.op(
                e,
                OpKind::Aggregate {
                    ty: t_enc,
                    variant: 0,
                    active_field: None,
                    fields: vec![ch, extra_c],
                },
                t_enc,
                OriginId(0),
            );
            let enc_mut = fb.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(enc_agg),
                    path: Vec::new(),
                    mutable: true,
                },
                t_mut_enc,
                OriginId(0),
            );
            let _next = fb.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 51,
                            },
                            instantiation: 0,
                        },
                        link_name: sym_enc_next,
                    },
                    args: vec![enc_mut],
                    semantic: CallSemantic::Standard(StandardOperation::EncodeUtf16Next),
                    track_caller: CallerLocation::None,
                },
                t_opt_u16,
                OriginId(0),
            );
            fb.terminate(e, RTerm::Return(Some(vec_agg)));
            (fb.finish(), vec_agg, enc_agg, p_s)
        };

        // Positive: len == 0 && extra == 0 accepted!
        let (f_ok, v_vec_ok, v_enc_ok, p_s_ok) = build_case(0, 0);
        let chains_ok = analyze_func_utf16_chains(&f_ok, &interns.types, &interns);
        assert!(
            chains_ok.illegal_reason.is_none(),
            "empty Vec<u16> + fresh EncodeUtf16 aggregates must be accepted, got {:?}",
            chains_ok.illegal_reason
        );
        assert!(chains_ok.empty_u16_vec_aggs.contains(&v_vec_ok));
        assert_eq!(chains_ok.encode_utf16_aggs.get(&v_enc_ok), Some(&p_s_ok));

        // Negative 1: non-zero Vec<u16> len MUST fail closed.
        let (f_bad_len, _, _, _) = build_case(1, 0);
        let chains_bad_len = analyze_func_utf16_chains(&f_bad_len, &interns.types, &interns);
        assert!(
            chains_bad_len.illegal_reason.is_some(),
            "Vec<u16> Aggregate with len != 0 must fail closed"
        );

        // Negative 2: non-zero EncodeUtf16 extra MUST fail closed.
        let (f_bad_extra, _, _, _) = build_case(0, 0xDC00);
        let chains_bad_extra = analyze_func_utf16_chains(&f_bad_extra, &interns.types, &interns);
        assert!(
            chains_bad_extra.illegal_reason.is_some(),
            "EncodeUtf16 Aggregate with extra != 0 must fail closed"
        );

        // Task 1.3: `collect_encode_utf16_abi_opaque_types` collects `EncodeUtf16` ONLY.
        let shared = std::sync::Arc::new(interns);
        let summary = crate::jir::summary::ItemSummary::synthetic_available(
            JsName::new("test_enc_opaque".to_owned()),
            None,
        );
        let link_item = crate::item::LinkItem {
            name: JsName::new("test_enc_opaque".to_owned()),
            kind: crate::item::ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: String::new(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: Default::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: crate::item::LinkJir::from_decoded(
                summary,
                Body::Function(FnBody {
                    item: f_ok.item,
                    locals: IndexVec::new(),
                    blocks: IndexVec::new(),
                    semantic: BodySemantic::Ordinary,
                    signature: f_ok.sig,
                }),
                crate::jir::origin::OriginTable::empty(mires_object::jir::interns::StrId(0)),
                shared,
            ),
        };
        let mut opaque = BTreeSet::new();
        collect_encode_utf16_abi_opaque_types(std::iter::once(&link_item), &mut opaque);
        assert!(
            opaque.contains(&t_enc),
            "EncodeUtf16 must be collected as abi_opaque"
        );
        assert!(
            !opaque.contains(&t_ref_slice_u16) && !opaque.contains(&t_vec_u16),
            "collect_encode_utf16_abi_opaque_types must not mark &[u16] or Vec<u16> opaque"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "constructs Map<EncodeUtf16, ZST>, MaybeUninit<EncodeUtf16>, and multi-field negative cases"
    )]
    fn transparent_map_encode_utf16_wrapper_accepted_and_adversarial_rejected() {
        use mires_jir_ssa::repr::FuncBuilder;
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{AbiSignature, Signature};
        use mires_object::jir::types::{
            AdtKind, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts,
            NominalAbi, PinnedBoundary, PointerForm, StructMeta, TransparentField, TypeDescriptor,
            TypeKind,
        };

        let mut interns = Interns::new();
        let sym_enc = interns.intern_str("EncodeUtf16");
        let sym_map = interns.intern_str("Map");
        let sym_mu = interns.intern_str("MaybeUninit");
        let sym_chars = interns.intern_str("chars");
        let sym_extra = interns.intern_str("extra");
        let sym_iter = interns.intern_str("iter");
        let sym_f = interns.intern_str("f");
        let sym_str_enc = interns.intern_str("core::str::encode_utf16");
        let sym_enc_next = interns.intern_str("EncodeUtf16::next");
        let sym_none = interns.intern_str("None");
        let sym_some = interns.intern_str("Some");
        let sym_f0 = interns.intern_str("_0");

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

        let t_str = TypeId(1);
        let t_ref_str = TypeId(2);
        let t_u16 = TypeId(3);
        let t_chars = TypeId(4);
        let t_enc = TypeId(5);
        let t_zst = TypeId(6);
        let t_map = TypeId(7);
        let t_mut_map = TypeId(8);
        let t_mut_enc = TypeId(9);
        let t_mut_zst = TypeId(10);
        let t_mut_chars = TypeId(11);
        let t_opt_u16 = TypeId(12);
        let t_mu_enc = TypeId(13);
        let t_mut_mu = TypeId(14);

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
        interns.intern_type(mk_td(
            t_chars,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 10,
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
                    crate_id: 1,
                    local_hash: 11,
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

        // Transparent wrapper `Map<EncodeUtf16<'_>, ZstClosure>` peeling to `t_enc`.
        let mut d_map = mk_td(
            t_map,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 12,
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

        let mut d_mut_zst = mk_td(
            t_mut_zst,
            TypeKind::Reference {
                pointee: t_zst,
                mutable: true,
            },
            false,
            false,
        );
        d_mut_zst.js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.intern_type(d_mut_zst);

        let mut d_mut_chars = mk_td(
            t_mut_chars,
            TypeKind::Reference {
                pointee: t_chars,
                mutable: true,
            },
            false,
            false,
        );
        d_mut_chars.js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.intern_type(d_mut_chars);

        interns.intern_type(mk_td(
            t_opt_u16,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 13,
                },
                args: vec![t_u16],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        mires_object::jir::types::VariantDescriptor {
                            name: sym_none,
                            logical_discr: 0,
                            fields: IndexVec::new(),
                        },
                        mires_object::jir::types::VariantDescriptor {
                            name: sym_some,
                            logical_discr: 1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(sym_f0),
                                ty: t_u16,
                                offset: 0,
                            }]),
                        },
                    ]),
                    tag_layout: mires_object::jir::types::EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: mires_object::jir::types::EnumMeta {
                        boundary_kind: mires_object::jir::types::EnumBoundaryKind::Option,
                        ..mires_object::jir::types::EnumMeta::default()
                    },
                },
            },
            true,
            false,
        ));

        // Transparent union `MaybeUninit<EncodeUtf16<'_>>` MUST fail closed.
        let mut d_mu = mk_td(
            t_mu_enc,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 14,
                },
                args: vec![t_enc],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Union {
                    name: sym_mu,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(sym_f),
                            ty: t_zst,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(sym_iter),
                            ty: t_enc,
                            offset: 0,
                        },
                    ]),
                    opaque: false,
                },
            },
            true,
            false,
        );
        d_mu.js.peeled = t_enc;
        d_mu.js.transparent = Some(TransparentField {
            field: FieldIdx(1),
            ty: t_enc,
        });
        d_mu.js.crosses_transparent_union = true;
        interns.intern_type(d_mu);

        let mut d_mut_mu = mk_td(
            t_mut_mu,
            TypeKind::Reference {
                pointee: t_mu_enc,
                mutable: true,
            },
            false,
            false,
        );
        d_mut_mu.js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.intern_type(d_mut_mu);

        // Positive: `Map<EncodeUtf16, ZstClosure>` Aggregate + `[Deref, Field(0)]` + `[Deref, Field(1)]`.
        let f_ok = {
            let mut fb = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 3,
                        local_hash: 100,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![t_ref_str],
                    result: t_opt_u16,
                    abi: AbiSignature::default(),
                },
            );
            let p_s = fb.param(t_ref_str, OriginId(0));
            let e = FuncBuilder::ENTRY;
            let enc = fb.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 1,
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
            let zst = fb.op(e, OpKind::Const(ConstTree::Unit), t_zst, OriginId(0));
            let map_v = fb.op(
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
            let c_map = fb.cell(t_map, false, OriginId(0));
            fb.effect(e, OpKind::CellAlloc(c_map), OriginId(0));
            fb.effect(
                e,
                OpKind::CellStore {
                    cell: c_map,
                    v: map_v,
                },
                OriginId(0),
            );
            let ref_map = fb.op(
                e,
                OpKind::BorrowView {
                    root: Root::Cell(c_map),
                    path: Vec::new(),
                    mutable: true,
                },
                t_mut_map,
                OriginId(0),
            );
            let ref_enc = fb.op(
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
            let _ref_zst = fb.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(ref_map),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 1,
                            ty: t_zst,
                        },
                    ],
                    mutable: true,
                },
                t_mut_zst,
                OriginId(0),
            );
            let next_v = fb.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 1,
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
                t_opt_u16,
                OriginId(0),
            );
            fb.terminate(e, RTerm::Return(Some(next_v)));
            fb.finish()
        };
        let chains_ok = analyze_func_utf16_chains(&f_ok, &interns.types, &interns);
        assert!(
            chains_ok.illegal_reason.is_none(),
            "Map<EncodeUtf16, ZST> wrapper Aggregate + transparent field borrows must succeed, got {:?}",
            chains_ok.illegal_reason
        );

        // Negative 1: stepping past `Map.iter` into `EncodeUtf16.chars` MUST fail closed.
        assert!(!is_safe_encode_utf16_borrow_path(
            &interns.types,
            &interns,
            t_mut_map,
            &[
                Proj::Deref,
                Proj::Field {
                    field: 0,
                    ty: t_enc,
                },
                Proj::Field {
                    field: 0,
                    ty: t_chars,
                },
            ],
        ));
        // Negative 2: raw `&mut EncodeUtf16` field borrow MUST fail closed.
        assert!(!is_safe_encode_utf16_borrow_path(
            &interns.types,
            &interns,
            t_mut_enc,
            &[
                Proj::Deref,
                Proj::Field {
                    field: 0,
                    ty: t_chars,
                },
            ],
        ));
        // Negative 3: transparent union `MaybeUninit<EncodeUtf16>` MUST fail closed.
        assert!(
            transparent_encode_utf16_wrapper_field(&interns.types, &interns, t_mu_enc).is_none()
        );
        assert!(!is_safe_encode_utf16_borrow_path(
            &interns.types,
            &interns,
            t_mut_mu,
            &[
                Proj::Deref,
                Proj::Field {
                    field: 1,
                    ty: t_enc,
                },
            ],
        ));

        // Negative 4: full chain audit rejects nested BorrowView into `EncodeUtf16.chars`.
        let f_bad_chars = {
            let mut fb = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 3,
                        local_hash: 101,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![t_mut_map],
                    result: t_zst,
                    abi: AbiSignature::default(),
                },
            );
            let p_map = fb.param(t_mut_map, OriginId(0));
            let e = FuncBuilder::ENTRY;
            let _bad = fb.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(p_map),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: t_enc,
                        },
                        Proj::Field {
                            field: 0,
                            ty: t_chars,
                        },
                    ],
                    mutable: true,
                },
                t_mut_chars,
                OriginId(0),
            );
            let unit = fb.op(e, OpKind::Const(ConstTree::Unit), t_zst, OriginId(0));
            fb.terminate(e, RTerm::Return(Some(unit)));
            fb.finish()
        };
        let chains_bad = analyze_func_utf16_chains(&f_bad_chars, &interns.types, &interns);
        assert!(
            chains_bad.illegal_reason.is_some(),
            "BorrowView into EncodeUtf16.chars through Map wrapper MUST fail closed"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "constructs Rc, HashMap, and DropGlue repr fixtures verifying utf16_str_enabled upgrade detection and fail-closed checks"
    )]
    fn repr_needs_utf16_str_upgrade_discriminates_u16_deps_and_fails_closed() {
        use crate::item::{ItemKind, ItemMap, LinkJir, Linkage};
        use crate::lower::semantic_ops::map::{JsMapIterMode, JsMapValueMode, MapStorage};
        use crate::lower::semantic_ops::MapLowerConfig;
        use crate::plan::native_types::NativeBody;
        use mires_object::item::{AllocatorProvider, OptimizationInfo};
        use mires_object::jir::semantic::FnBody;
        use mires_object::jir::summary::ItemSummary;
        use mires_object::jir::types::FieldDescriptor;
        use std::sync::Arc;

        let mut interns = Interns::default();
        let (u16_ty, _usize_ty, _bool_ty, slice_u16, _ref_slice_u16, _ptr_u16) =
            make_u16_types(&mut interns);
        let vec_u16 = TypeId(40);
        let state_ty = TypeId(41);
        let rc_state = TypeId(42);
        let rc_slice_u16 = TypeId(43);
        let string_ty = TypeId(44);
        let map_str_state = TypeId(45);
        let map_vec_u16 = TypeId(46);
        let unit_ty = TypeId(47);

        let s_vec = interns.intern_str("Vec");
        let s_state = interns.intern_str("State");
        let s_rc = interns.intern_str("Rc");
        let s_str = interns.intern_str("String");
        let s_map = interns.intern_str("HashMap");
        let s_f0 = interns.intern_str("label");

        interns.types.insert(mk_desc(
            unit_ty,
            TypeKind::Tuple(Vec::new()),
            0,
            false,
            None,
        ));
        let mut vec_d = mk_desc(
            vec_u16,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 1,
                },
                args: vec![u16_ty],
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
            12,
            true,
            None,
        );
        vec_d.name = Some(s_vec);
        interns.types.insert(vec_d);

        interns.types.insert(mk_desc(
            state_ty,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 2,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_state,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: vec_u16,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            12,
            true,
            None,
        ));
        let mk_rc = |id: TypeId, inner: TypeId| {
            let mut d = mk_desc(
                id,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 3,
                    },
                    args: vec![inner],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_rc,
                        fields: IndexVec::new(),
                        meta: StructMeta {
                            candidate: StructCandidate::Rc(HeapAllocator::Global),
                            ..StructMeta::default()
                        },
                    },
                },
                4,
                false,
                None,
            );
            d.name = Some(s_rc);
            d
        };
        interns.types.insert(mk_rc(rc_state, state_ty));
        interns.types.insert(mk_rc(rc_slice_u16, slice_u16));
        interns.types.insert(mk_desc(
            string_ty,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 4,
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
            None,
        ));
        let mk_map = |id: TypeId, k: TypeId, v: TypeId| {
            mk_desc(
                id,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 5,
                    },
                    args: vec![k, v],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_map,
                        fields: IndexVec::new(),
                        meta: StructMeta::default(),
                    },
                },
                16,
                true,
                None,
            )
        };
        interns
            .types
            .insert(mk_map(map_str_state, string_ty, state_ty));
        interns.types.insert(mk_map(map_vec_u16, vec_u16, u16_ty));

        let shared = Arc::new(interns);
        let mk_item = |name: &str, hash: u64, semantic: BodySemantic| -> LinkItem {
            let id = test_item(hash);
            let summary = ItemSummary::synthetic_available(JsName::from(name), Some(id));
            LinkItem {
                name: JsName::new(name.to_owned()),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: String::new(),
                crate_name: "test".to_owned(),
                synthesized: None,
                map: ItemMap::default(),
                dts: None,
                optimization: OptimizationInfo::default(),
                allocator_provider: AllocatorProvider::Default,
                jir: LinkJir::from_decoded(
                    summary,
                    Body::Function(FnBody {
                        item: id,
                        locals: IndexVec::new(),
                        blocks: IndexVec::new(),
                        semantic,
                        signature: test_sig(vec![], unit_ty),
                    }),
                    crate::jir::origin::OriginTable::empty(mires_object::jir::interns::StrId(0)),
                    Arc::clone(&shared),
                ),
            }
        };

        let n_drop_vec = JsName::new("drop_vec_u16".to_owned());
        let n_drop_state = JsName::new("drop_state".to_owned());
        let table = BTreeMap::from([
            (
                n_drop_vec.clone(),
                mk_item(
                    "drop_vec_u16",
                    10,
                    BodySemantic::DropGlue {
                        ty: vec_u16,
                        loop_bound: mires_object::jir::semantic::DropGlueLoop::General,
                    },
                ),
            ),
            (
                n_drop_state.clone(),
                mk_item(
                    "drop_state",
                    11,
                    BodySemantic::DropGlue {
                        ty: state_ty,
                        loop_bound: mires_object::jir::semantic::DropGlueLoop::General,
                    },
                ),
            ),
        ]);
        let noop_body = NativeBody {
            parameters: vec!["p0".to_owned()],
            statements: Vec::new(),
        };
        let utf16_plan = Utf16StrPlan {
            enabled: true,
            reachable: BTreeSet::new(),
            noop_u16_drops: BTreeSet::from([n_drop_vec.clone()]),
        };
        let storage = MapStorage::JsMap {
            values: JsMapValueMode::BoxedSlot,
            iter: JsMapIterMode::Live,
        };

        // Positive: `Rc<StateWithVecU16>`, `HashMap<String, StateWithVecU16>`, and a `noop_u16_drops`
        // `DropGlue(Vec<u16>)` have ZERO `utf16_str_enabled` repr dependencies -> `false`.
        let mut repr_ok = ReprOutcome::default();
        repr_ok.committed_rcfree_types.insert(rc_state);
        repr_ok
            .committed_map_configs
            .insert(map_str_state, (storage, MapLowerConfig::default()));
        repr_ok.bodies.insert(n_drop_vec, noop_body.clone());
        assert!(
            !repr_needs_utf16_str_upgrade(&table, &repr_ok, &utf16_plan),
            "unrelated Rc<StateWithVecU16> + HashMap<String, StateWithVecU16> must NOT require repr upgrade"
        );

        // Negative 1: `Rc<[u16]>` committed to `rcfree` MUST require upgrade (`true`).
        let mut repr_rc_u16 = ReprOutcome::default();
        repr_rc_u16.committed_rcfree_types.insert(rc_slice_u16);
        assert!(repr_needs_utf16_str_upgrade(
            &table,
            &repr_rc_u16,
            &utf16_plan
        ));

        // Negative 2: `HashMap<Vec<u16>, u16>` key MUST require upgrade (`true`).
        let mut repr_map_u16 = ReprOutcome::default();
        repr_map_u16
            .committed_map_configs
            .insert(map_vec_u16, (storage, MapLowerConfig::default()));
        assert!(repr_needs_utf16_str_upgrade(
            &table,
            &repr_map_u16,
            &utf16_plan
        ));

        // Negative 3: non-noop `DropGlue(StateWithVecU16)` in `repr.bodies` MUST require upgrade.
        let mut repr_drop_state = ReprOutcome::default();
        repr_drop_state
            .bodies
            .insert(n_drop_state, noop_body.clone());
        assert!(repr_needs_utf16_str_upgrade(
            &table,
            &repr_drop_state,
            &utf16_plan
        ));

        // Negative 4 (fail closed): missing item in `table` MUST return `true`.
        let mut repr_missing = ReprOutcome::default();
        repr_missing
            .bodies
            .insert(JsName::new("missing_fn".to_owned()), noop_body);
        assert!(repr_needs_utf16_str_upgrade(
            &table,
            &repr_missing,
            &utf16_plan
        ));
    }

    #[test]
    fn encode_utf16_collect_readonly_stays_utf16_str_and_mut_slice_fails_closed() {
        let mut interns = Interns::default();
        let (u16_ty, usize_ty, _bool_ty, slice_u16, ref_slice_u16, _ptr_u16) =
            make_u16_types(&mut interns);
        let mut_slice_u16 = make_mut_ref_slice_u16(&mut interns, slice_u16);
        let str_ty = TypeId(50);
        let ref_str = TypeId(51);
        let enc_ty = TypeId(52);
        let vec_u16 = TypeId(53);
        let ref_vec_u16 = TypeId(54);
        let mut_vec_u16 = TypeId(55);

        let s_vec = interns.intern_str("Vec");
        let s_enc = interns.intern_str("EncodeUtf16");
        let s_chars = interns.intern_str("chars");
        let s_extra = interns.intern_str("extra");
        let sym_enc = interns.intern_str("str::encode_utf16");
        let sym_collect = interns.intern_str("vec_from_encode_utf16");
        let sym_len = interns.intern_str("vec_len");
        let sym_as_slice = interns.intern_str("vec_as_slice");
        let sym_as_mut_slice = interns.intern_str("vec_as_mut_slice");

        let mut str_d = mk_desc(str_ty, TypeKind::Str, 0, true, None);
        str_d.layout = LayoutFacts::unknown(false);
        interns.types.insert(str_d);
        interns.types.insert(mk_desc(
            ref_str,
            TypeKind::Reference {
                mutable: false,
                pointee: str_ty,
            },
            8,
            false,
            Some(PointerForm::Str),
        ));
        interns.types.insert(mk_desc(
            enc_ty,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 60,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_enc,
                    fields: IndexVec::from(vec![
                        mires_object::jir::types::FieldDescriptor {
                            key: FieldKey::Name(s_chars),
                            ty: ref_str,
                            offset: 0,
                        },
                        mires_object::jir::types::FieldDescriptor {
                            key: FieldKey::Name(s_extra),
                            ty: u16_ty,
                            offset: 8,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            16,
            true,
            None,
        ));
        let mut vec_d = mk_desc(
            vec_u16,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 61,
                },
                args: vec![u16_ty],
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
            12,
            true,
            None,
        );
        vec_d.name = Some(s_vec);
        interns.types.insert(vec_d);
        interns.types.insert(mk_desc(
            ref_vec_u16,
            TypeKind::Reference {
                mutable: false,
                pointee: vec_u16,
            },
            4,
            false,
            Some(PointerForm::Thin),
        ));
        interns.types.insert(mk_desc(
            mut_vec_u16,
            TypeKind::Reference {
                mutable: true,
                pointee: vec_u16,
            },
            4,
            false,
            Some(PointerForm::Thin),
        ));

        // Positive: `s.encode_utf16().collect::<Vec<u16>>()` read via `.len()` and `.as_slice()`
        // stays on `Utf16Str` (not demoted to `typed_array_u16_values` and zero illegal reasons).
        let f_ro = {
            let mut fb = FuncBuilder::new(test_item(70), test_sig(vec![ref_str], usize_ty));
            let p_s = fb.param(ref_str, OriginId(0));
            let e = FuncBuilder::ENTRY;
            let enc = fb.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: test_item(71),
                        link_name: sym_enc,
                    },
                    args: vec![p_s],
                    semantic: CallSemantic::Standard(StandardOperation::StrEncodeUtf16),
                    track_caller: CallerLocation::None,
                },
                enc_ty,
                OriginId(0),
            );
            let vec_v = fb.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: test_item(72),
                        link_name: sym_collect,
                    },
                    args: vec![enc],
                    semantic: CallSemantic::Standard(StandardOperation::VecFromEncodeUtf16),
                    track_caller: CallerLocation::None,
                },
                vec_u16,
                OriginId(0),
            );
            let ref_v = fb.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(vec_v),
                    path: Vec::new(),
                    mutable: false,
                },
                ref_vec_u16,
                OriginId(0),
            );
            let _sl = fb.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: test_item(73),
                        link_name: sym_as_slice,
                    },
                    args: vec![ref_v],
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
                    track_caller: CallerLocation::None,
                },
                ref_slice_u16,
                OriginId(0),
            );
            let len_v = fb.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: test_item(74),
                        link_name: sym_len,
                    },
                    args: vec![ref_v],
                    semantic: CallSemantic::Standard(StandardOperation::VecLen),
                    track_caller: CallerLocation::None,
                },
                usize_ty,
                OriginId(0),
            );
            fb.terminate(e, RTerm::Return(Some(len_v)));
            fb.finish()
        };
        let chains_ro = analyze_func_utf16_chains(&f_ro, &interns.types, &interns);
        assert!(
            chains_ro.illegal_reason.is_none(),
            "read-only encode_utf16().collect::<Vec<u16>>() must be legal under Utf16Str, got {:?}",
            chains_ro.illegal_reason
        );
        assert!(
            chains_ro.typed_array_u16_values.is_empty(),
            "read-only encode_utf16().collect::<Vec<u16>>() must stay Utf16Str, not TypedArray(U16)"
        );

        // Negative: escaping `&mut [u16]` via `NativeVecAsMutSlice` MUST fail closed.
        let f_mut = {
            let mut fb =
                FuncBuilder::new(test_item(75), test_sig(vec![mut_vec_u16], mut_slice_u16));
            let p_v = fb.param(mut_vec_u16, OriginId(0));
            let e = FuncBuilder::ENTRY;
            let ms = fb.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: test_item(76),
                        link_name: sym_as_mut_slice,
                    },
                    args: vec![p_v],
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutSlice),
                    track_caller: CallerLocation::None,
                },
                mut_slice_u16,
                OriginId(0),
            );
            fb.terminate(e, RTerm::Return(Some(ms)));
            fb.finish()
        };
        let chains_mut = analyze_func_utf16_chains(&f_mut, &interns.types, &interns);
        assert!(
            chains_mut.illegal_reason.is_some(),
            "escaping &mut [u16] from Vec<u16> MUST fail closed under Utf16Str"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests outer-loop typed_array_u16 promotion, same-loop as_slice fail-closed disqualification, and whole-program unpromoted loop-push decline"
    )]
    fn utf16_str_outer_loop_typed_array_u16_and_unpromoted_loop_push_guard() {
        use crate::item::{
            AllocatorProvider, ItemKind, LinkItem, LinkJir, Linkage, OptimizationInfo,
        };
        use mires_jir_ssa::repr::{BlockTarget, FuncBuilder, RBlockId, RTerm, SwitchCase};
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{BinaryOp, ConstTree};
        use mires_object::jir::StrId;
        use mires_object::object::ItemMap;
        use std::sync::Arc;

        let mut interns = Interns::default();
        let (u16_ty, usize_ty, bool_ty, slice_u16, ref_slice_u16, _ptr_u16) =
            make_u16_types(&mut interns);
        let unit_ty = TypeId(70);
        let vec_u16 = TypeId(71);
        let ref_vec_u16 = TypeId(72);
        let mut_vec_u16 = TypeId(73);
        let s_vec = interns.intern_str("Vec");
        interns.types.insert(mk_desc(
            unit_ty,
            TypeKind::Tuple(Vec::new()),
            0,
            false,
            None,
        ));
        let mut vec_d = mk_desc(
            vec_u16,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 91,
                },
                args: vec![u16_ty],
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
            12,
            true,
            None,
        );
        vec_d.name = Some(s_vec);
        interns.types.insert(vec_d);
        interns.types.insert(mk_desc(
            ref_vec_u16,
            TypeKind::Reference {
                mutable: false,
                pointee: vec_u16,
            },
            4,
            false,
            Some(PointerForm::Thin),
        ));
        interns.types.insert(mk_desc(
            mut_vec_u16,
            TypeKind::Reference {
                mutable: true,
                pointee: vec_u16,
            },
            4,
            false,
            Some(PointerForm::Thin),
        ));
        let _ = slice_u16;

        let sym_new = interns.intern_str("alloc$vec$new");
        let sym_push = interns.intern_str("alloc$vec$push");
        let sym_as_slice = interns.intern_str("alloc$vec$as_slice");

        let mk_std = |sym, std_op, args| OpKind::Call {
            callee: RCallee::Direct {
                item: test_item(910),
                link_name: sym,
            },
            args,
            semantic: CallSemantic::Standard(std_op),
            track_caller: CallerLocation::None,
        };

        // 1. Positive: outer loop creates fresh `Vec<u16>`, inner loop calls `NativeVecPush`,
        //    outer loop calls `NativeVecAsSlice` once per outer iteration -> MUST stay `Uint16Array`
        //    (`typed_array_u16_cells` contains `c`).
        let (f_outer_ok, c_outer) = {
            let mut fb =
                FuncBuilder::new(test_item(911), test_sig(vec![usize_ty, u16_ty], usize_ty));
            let n = fb.param(usize_ty, OriginId(0));
            let ch = fb.param(u16_ty, OriginId(0));
            let e = FuncBuilder::ENTRY;
            let outer = fb.block();
            let inner = fb.block();
            let after_inner = fb.block();
            let exit = fb.block();

            let c = fb.cell(vec_u16, false, OriginId(0));
            fb.effect(e, OpKind::CellAlloc(c), OriginId(0));
            let zero = fb.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                usize_ty,
                OriginId(0),
            );
            fb.terminate(e, RTerm::Goto(BlockTarget::new(outer, vec![zero])));

            let i = fb.block_param(outer, usize_ty, OriginId(0));
            let fresh = fb.op(
                outer,
                mk_std(sym_new, StandardOperation::NativeVecNew, vec![]),
                vec_u16,
                OriginId(0),
            );
            fb.effect(outer, OpKind::CellStore { cell: c, v: fresh }, OriginId(0));
            fb.terminate(outer, RTerm::Goto(BlockTarget::new(inner, vec![zero])));

            let j = fb.block_param(inner, usize_ty, OriginId(0));
            let mref = fb.op(
                inner,
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    path: vec![],
                    mutable: true,
                },
                mut_vec_u16,
                OriginId(0),
            );
            fb.effect(
                inner,
                mk_std(sym_push, StandardOperation::NativeVecPush, vec![mref, ch]),
                OriginId(0),
            );
            let one = fb.op(
                inner,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                usize_ty,
                OriginId(0),
            );
            let j1 = fb.op(
                inner,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: j,
                    r: one,
                    ty: usize_ty,
                },
                usize_ty,
                OriginId(0),
            );
            let inner_cond = fb.op(
                inner,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: j1,
                    r: n,
                    ty: usize_ty,
                },
                bool_ty,
                OriginId(0),
            );
            fb.terminate(
                inner,
                RTerm::Switch {
                    scrut: inner_cond,
                    scrut_ty: bool_ty,
                    cases: vec![SwitchCase {
                        value: 1,
                        target: BlockTarget::new(inner, vec![j1]),
                    }],
                    default: BlockTarget::bare(after_inner),
                },
            );

            let sref = fb.op(
                after_inner,
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    path: vec![],
                    mutable: false,
                },
                ref_vec_u16,
                OriginId(0),
            );
            let sl = fb.op(
                after_inner,
                mk_std(
                    sym_as_slice,
                    StandardOperation::NativeVecAsSlice,
                    vec![sref],
                ),
                ref_slice_u16,
                OriginId(0),
            );
            let sl_len = fb.op(
                after_inner,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: sl,
                    ty: ref_slice_u16,
                },
                usize_ty,
                OriginId(0),
            );
            let i1 = fb.op(
                after_inner,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: i,
                    r: one,
                    ty: usize_ty,
                },
                usize_ty,
                OriginId(0),
            );
            let outer_cond = fb.op(
                after_inner,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: i1,
                    r: n,
                    ty: usize_ty,
                },
                bool_ty,
                OriginId(0),
            );
            fb.terminate(
                after_inner,
                RTerm::Switch {
                    scrut: outer_cond,
                    scrut_ty: bool_ty,
                    cases: vec![SwitchCase {
                        value: 1,
                        target: BlockTarget::new(outer, vec![i1]),
                    }],
                    default: BlockTarget::new(exit, vec![sl_len]),
                },
            );

            let ret_v = fb.block_param(exit, usize_ty, OriginId(0));
            fb.terminate(exit, RTerm::Return(Some(ret_v)));
            (fb.finish(), c)
        };
        let chains_outer = analyze_func_utf16_chains(&f_outer_ok, &interns.types, &interns);
        assert!(
            chains_outer.illegal_reason.is_none(),
            "outer-loop fresh Vec<u16> must be legal, got {:?}",
            chains_outer.illegal_reason
        );
        assert!(
            chains_outer.typed_array_u16_cells.contains(&c_outer),
            "fresh Vec<u16> built in inner loop and materialized once per outer iteration MUST promote to typed_array_u16"
        );

        // 2. Negative (fail closed): `Vec<u16>` created BEFORE loop, with both `NativeVecPush`
        //    AND non-elided `NativeVecAsSlice` inside the same loop -> MUST NOT promote (O(N^2)).
        let (f_same_loop_bad, c_bad) = {
            let mut fb =
                FuncBuilder::new(test_item(912), test_sig(vec![usize_ty, u16_ty], usize_ty));
            let n = fb.param(usize_ty, OriginId(0));
            let ch = fb.param(u16_ty, OriginId(0));
            let e = FuncBuilder::ENTRY;
            let lp = fb.block();
            let exit = fb.block();
            let c = fb.cell(vec_u16, false, OriginId(0));
            fb.effect(e, OpKind::CellAlloc(c), OriginId(0));
            let fresh = fb.op(
                e,
                mk_std(sym_new, StandardOperation::NativeVecNew, vec![]),
                vec_u16,
                OriginId(0),
            );
            fb.effect(e, OpKind::CellStore { cell: c, v: fresh }, OriginId(0));
            let zero = fb.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                usize_ty,
                OriginId(0),
            );
            fb.terminate(e, RTerm::Goto(BlockTarget::new(lp, vec![zero])));

            let i = fb.block_param(lp, usize_ty, OriginId(0));
            let mref = fb.op(
                lp,
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    path: vec![],
                    mutable: true,
                },
                mut_vec_u16,
                OriginId(0),
            );
            fb.effect(
                lp,
                mk_std(sym_push, StandardOperation::NativeVecPush, vec![mref, ch]),
                OriginId(0),
            );
            let sref = fb.op(
                lp,
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    path: vec![],
                    mutable: false,
                },
                ref_vec_u16,
                OriginId(0),
            );
            let sl = fb.op(
                lp,
                mk_std(
                    sym_as_slice,
                    StandardOperation::NativeVecAsSlice,
                    vec![sref],
                ),
                ref_slice_u16,
                OriginId(0),
            );
            let sl_len = fb.op(
                lp,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: sl,
                    ty: ref_slice_u16,
                },
                usize_ty,
                OriginId(0),
            );
            let one = fb.op(
                lp,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                usize_ty,
                OriginId(0),
            );
            let i1 = fb.op(
                lp,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: i,
                    r: one,
                    ty: usize_ty,
                },
                usize_ty,
                OriginId(0),
            );
            let cond = fb.op(
                lp,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: i1,
                    r: n,
                    ty: usize_ty,
                },
                bool_ty,
                OriginId(0),
            );
            fb.terminate(
                lp,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: bool_ty,
                    cases: vec![SwitchCase {
                        value: 1,
                        target: BlockTarget::new(lp, vec![i1]),
                    }],
                    default: BlockTarget::new(exit, vec![sl_len]),
                },
            );
            let ret_v = fb.block_param(exit, usize_ty, OriginId(0));
            fb.terminate(exit, RTerm::Return(Some(ret_v)));
            (fb.finish(), c)
        };
        let chains_bad = analyze_func_utf16_chains(&f_same_loop_bad, &interns.types, &interns);
        assert!(
            !chains_bad.typed_array_u16_cells.contains(&c_bad),
            "same-loop push + non-elided as_slice MUST fail closed (not promote to typed_array_u16)"
        );

        // 3. Whole-program guard: escaping loop-pushed `Vec<u16>` + `VecFromEncodeUtf16` (no strong
        //    map/rope/from_utf16 win) MUST reject `Utf16StrPlan` to prevent ConsString regression,
        //    while `VecFromEncodeUtf16` WITHOUT an unpromoted loop push commits cleanly.
        let sym_enc = interns.intern_str("alloc$vec$from_encode_utf16");
        let sym_helper = interns.intern_str("build_loop_vec_u16");
        let helper_id = test_item(913);
        let root_id = test_item(914);
        let f_escape_loop_push = {
            let mut fb = FuncBuilder::new(helper_id, test_sig(vec![usize_ty, u16_ty], vec_u16));
            let n = fb.param(usize_ty, OriginId(0));
            let ch = fb.param(u16_ty, OriginId(0));
            let e = FuncBuilder::ENTRY;
            let lp = fb.block();
            let exit = fb.block();
            let c = fb.cell(vec_u16, false, OriginId(0));
            fb.effect(e, OpKind::CellAlloc(c), OriginId(0));
            let fresh = fb.op(
                e,
                mk_std(sym_new, StandardOperation::NativeVecNew, vec![]),
                vec_u16,
                OriginId(0),
            );
            fb.effect(e, OpKind::CellStore { cell: c, v: fresh }, OriginId(0));
            let zero = fb.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                usize_ty,
                OriginId(0),
            );
            fb.terminate(e, RTerm::Goto(BlockTarget::new(lp, vec![zero])));
            let i = fb.block_param(lp, usize_ty, OriginId(0));
            let mref = fb.op(
                lp,
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    path: vec![],
                    mutable: true,
                },
                mut_vec_u16,
                OriginId(0),
            );
            fb.effect(
                lp,
                mk_std(sym_push, StandardOperation::NativeVecPush, vec![mref, ch]),
                OriginId(0),
            );
            let one = fb.op(
                lp,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                usize_ty,
                OriginId(0),
            );
            let i1 = fb.op(
                lp,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: i,
                    r: one,
                    ty: usize_ty,
                },
                usize_ty,
                OriginId(0),
            );
            let cond = fb.op(
                lp,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: i1,
                    r: n,
                    ty: usize_ty,
                },
                bool_ty,
                OriginId(0),
            );
            fb.terminate(
                lp,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: bool_ty,
                    cases: vec![SwitchCase {
                        value: 1,
                        target: BlockTarget::new(lp, vec![i1]),
                    }],
                    default: BlockTarget::bare(exit),
                },
            );
            let ret_vec = fb.op(exit, OpKind::CellLoad(c), vec_u16, OriginId(0));
            fb.terminate(exit, RTerm::Return(Some(ret_vec)));
            fb.finish()
        };
        let build_root = |call_helper: bool| -> Func {
            let mut fb = FuncBuilder::new(root_id, test_sig(vec![usize_ty, u16_ty], unit_ty));
            let n = fb.param(usize_ty, OriginId(0));
            let ch = fb.param(u16_ty, OriginId(0));
            let e = FuncBuilder::ENTRY;
            let _enc = fb.op(
                e,
                mk_std(sym_enc, StandardOperation::VecFromEncodeUtf16, vec![]),
                vec_u16,
                OriginId(0),
            );
            if call_helper {
                let _v = fb.op(
                    e,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: helper_id,
                            link_name: sym_helper,
                        },
                        args: vec![n, ch],
                        semantic: CallSemantic::Ordinary,
                        track_caller: CallerLocation::None,
                    },
                    vec_u16,
                    OriginId(0),
                );
            }
            fb.terminate(e, RTerm::Return(None));
            fb.finish()
        };
        let root_with_push = build_root(true);
        let root_no_push = build_root(false);
        let interns_arc = Arc::new(interns);
        let mk_item = |name: &str, func: &Func, linkage: Linkage| -> LinkItem {
            let fb = mires_object::jir::semantic::FnBody {
                item: func.item,
                signature: func.sig.clone(),
                semantic: BodySemantic::Ordinary,
                locals: mires_object::index_vec::IndexVec::new(),
                blocks: mires_object::index_vec::IndexVec::new(),
            };
            let summary = mires_object::item::ItemSummary::synthetic_available(
                JsName::from(name),
                Some(func.item),
            )
            .with_linkage(linkage.clone());
            LinkItem {
                name: JsName::from(name),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage,
                debug_path: name.to_owned(),
                crate_name: "test".to_owned(),
                map: ItemMap::default(),
                dts: None,
                optimization: OptimizationInfo::default(),
                allocator_provider: AllocatorProvider::Default,
                synthesized: None,
                jir: LinkJir::from_decoded(
                    summary,
                    Body::Function(fb),
                    mires_object::jir::origin::OriginTable::empty(StrId(0)),
                    Arc::clone(&interns_arc),
                ),
            }
        };
        let opts = Opts::default().with_optimized();
        let heap = HeapPlan::default()
            .with_native_vec(true)
            .with_native_string(true)
            .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::None);
        let repr = ReprOutcome::default();
        let root_name = JsName::from("entry_root");
        let helper_name = JsName::from("build_loop_vec_u16");

        let table_push = BTreeMap::from([
            (
                root_name.clone(),
                mk_item(
                    "entry_root",
                    &root_with_push,
                    Linkage::rooted(root_name.clone()),
                ),
            ),
            (
                helper_name.clone(),
                mk_item(
                    "build_loop_vec_u16",
                    &f_escape_loop_push,
                    Linkage::internal(),
                ),
            ),
        ]);
        let funcs_push: BTreeMap<JsName, Result<&Func, Decline>> = BTreeMap::from([
            (root_name.clone(), Ok(&root_with_push)),
            (helper_name.clone(), Ok(&f_escape_loop_push)),
        ]);
        let live_push = BTreeSet::from([root_name.clone(), helper_name]);
        let plan_push = compute_utf16_str_plan(
            &table_push,
            &funcs_push,
            &repr,
            &live_push,
            &heap,
            false,
            &opts,
        );
        assert!(
            !plan_push.enabled,
            "escaping loop-pushed Vec<u16> with encode-only win MUST decline Utf16StrPlan"
        );

        let table_ok = BTreeMap::from([(
            root_name.clone(),
            mk_item(
                "entry_root",
                &root_no_push,
                Linkage::rooted(root_name.clone()),
            ),
        )]);
        let funcs_ok: BTreeMap<JsName, Result<&Func, Decline>> =
            BTreeMap::from([(root_name.clone(), Ok(&root_no_push))]);
        let live_ok = BTreeSet::from([root_name]);
        let plan_ok =
            compute_utf16_str_plan(&table_ok, &funcs_ok, &repr, &live_ok, &heap, false, &opts);
        assert!(
            plan_ok.enabled,
            "VecFromEncodeUtf16 without unpromoted loop push MUST still commit Utf16StrPlan"
        );
        let _ = RBlockId(0);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests SCC-scoped EncodeUtf16 text-transform loop acceptance and separate-SCC numeric push fail-closed rejection"
    )]
    fn utf16_str_text_transform_loop_commits_while_separate_numeric_scc_declines() {
        use crate::item::{
            AllocatorProvider, ItemKind, LinkItem, LinkJir, Linkage, OptimizationInfo,
        };
        use mires_jir_ssa::repr::{BlockTarget, FuncBuilder, RTerm, SwitchCase};
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{BinaryOp, ConstTree};
        use mires_object::jir::types::{FieldDescriptor, FieldKey, TransparentField};
        use mires_object::jir::StrId;
        use mires_object::object::ItemMap;
        use std::sync::Arc;

        let mut interns = Interns::default();
        let (u16_ty, usize_ty, bool_ty, _slice_u16, _ref_slice_u16, _ptr_u16) =
            make_u16_types(&mut interns);
        let unit_ty = TypeId(70);
        let vec_u16 = TypeId(71);
        let mut_vec_u16 = TypeId(72);
        let str_ty = TypeId(73);
        let ref_str = TypeId(74);
        let enc_ty = TypeId(75);
        let mut_enc_ty = TypeId(76);
        let map_enc_ty = TypeId(77);
        let mut_map_enc_ty = TypeId(78);

        let s_vec = interns.intern_str("Vec");
        let s_enc = interns.intern_str("EncodeUtf16");
        let s_chars = interns.intern_str("chars");
        let s_extra = interns.intern_str("extra");
        let s_map = interns.intern_str("Map");
        let s_iter = interns.intern_str("iter");
        let s_f = interns.intern_str("f");

        interns.types.insert(mk_desc(
            unit_ty,
            TypeKind::Tuple(Vec::new()),
            0,
            false,
            None,
        ));
        let mut vec_d = mk_desc(
            vec_u16,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 95,
                },
                args: vec![u16_ty],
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
            12,
            true,
            None,
        );
        vec_d.name = Some(s_vec);
        interns.types.insert(vec_d);
        interns.types.insert(mk_desc(
            mut_vec_u16,
            TypeKind::Reference {
                mutable: true,
                pointee: vec_u16,
            },
            4,
            false,
            Some(PointerForm::Thin),
        ));
        interns
            .types
            .insert(mk_desc(str_ty, TypeKind::Str, 0, false, None));
        interns.types.insert(mk_desc(
            ref_str,
            TypeKind::Reference {
                mutable: false,
                pointee: str_ty,
            },
            8,
            false,
            Some(PointerForm::FatSlice),
        ));
        let mut enc_d = mk_desc(
            enc_ty,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 96,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_enc,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_chars),
                            ty: ref_str,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_extra),
                            ty: u16_ty,
                            offset: 8,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            12,
            true,
            None,
        );
        enc_d.name = Some(s_enc);
        interns.types.insert(enc_d);
        interns.types.insert(mk_desc(
            mut_enc_ty,
            TypeKind::Reference {
                mutable: true,
                pointee: enc_ty,
            },
            4,
            false,
            Some(PointerForm::Thin),
        ));
        let mut map_d = mk_desc(
            map_enc_ty,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 97,
                },
                args: vec![enc_ty, unit_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_map,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_iter),
                            ty: enc_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_f),
                            ty: unit_ty,
                            offset: 12,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            12,
            true,
            None,
        );
        map_d.js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: enc_ty,
        });
        map_d.js.peeled = enc_ty;
        interns.types.insert(map_d);
        interns.types.insert(mk_desc(
            mut_map_enc_ty,
            TypeKind::Reference {
                mutable: true,
                pointee: map_enc_ty,
            },
            4,
            false,
            Some(PointerForm::Thin),
        ));

        let sym_new = interns.intern_str("alloc$vec$new");
        let sym_push = interns.intern_str("alloc$vec$push");
        let sym_from_enc = interns.intern_str("alloc$vec$from_encode_utf16");
        let sym_str_enc = interns.intern_str("core$str$encode_utf16");
        let sym_enc_next = interns.intern_str("core$str$iter$EncodeUtf16$next");
        let sym_map_next = interns.intern_str("core$iter$Map$next");
        let sym_helper = interns.intern_str("format_input");

        let mk_std = |sym, std_op, args| OpKind::Call {
            callee: RCallee::Direct {
                item: test_item(920),
                link_name: sym,
            },
            args,
            semantic: CallSemantic::Standard(std_op),
            track_caller: CallerLocation::None,
        };

        let helper_id = test_item(921);
        let root_id = test_item(922);
        let map_next_id = test_item(923);

        // Positive 1: `format_input(&str) -> Vec<u16>` pushing in a loop driven by `EncodeUtf16Next`.
        let f_encode_loop = {
            let mut fb = FuncBuilder::new(helper_id, test_sig(vec![ref_str, usize_ty], vec_u16));
            let s = fb.param(ref_str, OriginId(0));
            let n = fb.param(usize_ty, OriginId(0));
            let e = FuncBuilder::ENTRY;
            let lp = fb.block();
            let exit = fb.block();
            let c_vec = fb.cell(vec_u16, false, OriginId(0));
            let c_enc = fb.cell(enc_ty, false, OriginId(0));
            fb.effect(e, OpKind::CellAlloc(c_vec), OriginId(0));
            fb.effect(e, OpKind::CellAlloc(c_enc), OriginId(0));
            let v0 = fb.op(
                e,
                mk_std(sym_new, StandardOperation::NativeVecNew, vec![]),
                vec_u16,
                OriginId(0),
            );
            fb.effect(e, OpKind::CellStore { cell: c_vec, v: v0 }, OriginId(0));
            let enc = fb.op(
                e,
                mk_std(sym_str_enc, StandardOperation::StrEncodeUtf16, vec![s]),
                enc_ty,
                OriginId(0),
            );
            fb.effect(
                e,
                OpKind::CellStore {
                    cell: c_enc,
                    v: enc,
                },
                OriginId(0),
            );
            let zero = fb.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                usize_ty,
                OriginId(0),
            );
            fb.terminate(e, RTerm::Goto(BlockTarget::new(lp, vec![zero])));

            let i = fb.block_param(lp, usize_ty, OriginId(0));
            let eref = fb.op(
                lp,
                OpKind::BorrowView {
                    root: Root::Cell(c_enc),
                    path: vec![],
                    mutable: true,
                },
                mut_enc_ty,
                OriginId(0),
            );
            let ch = fb.op(
                lp,
                mk_std(sym_enc_next, StandardOperation::EncodeUtf16Next, vec![eref]),
                u16_ty,
                OriginId(0),
            );
            let vref = fb.op(
                lp,
                OpKind::BorrowView {
                    root: Root::Cell(c_vec),
                    path: vec![],
                    mutable: true,
                },
                mut_vec_u16,
                OriginId(0),
            );
            fb.effect(
                lp,
                mk_std(sym_push, StandardOperation::NativeVecPush, vec![vref, ch]),
                OriginId(0),
            );
            let one = fb.op(
                lp,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                usize_ty,
                OriginId(0),
            );
            let i1 = fb.op(
                lp,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: i,
                    r: one,
                    ty: usize_ty,
                },
                usize_ty,
                OriginId(0),
            );
            let cond = fb.op(
                lp,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: i1,
                    r: n,
                    ty: usize_ty,
                },
                bool_ty,
                OriginId(0),
            );
            fb.terminate(
                lp,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: bool_ty,
                    cases: vec![SwitchCase {
                        value: 1,
                        target: BlockTarget::new(lp, vec![i1]),
                    }],
                    default: BlockTarget::bare(exit),
                },
            );
            let ret = fb.op(exit, OpKind::CellLoad(c_vec), vec_u16, OriginId(0));
            fb.terminate(exit, RTerm::Return(Some(ret)));
            fb.finish()
        };

        // Positive 2: non-inlined `Map::<EncodeUtf16, F>::next(&mut iter)` inside push loop SCC.
        let f_map_next = {
            let mut fb = FuncBuilder::new(map_next_id, test_sig(vec![mut_map_enc_ty], u16_ty));
            let mref = fb.param(mut_map_enc_ty, OriginId(0));
            let e = FuncBuilder::ENTRY;
            let eref = fb.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(mref),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: enc_ty,
                        },
                    ],
                    mutable: true,
                },
                mut_enc_ty,
                OriginId(0),
            );
            let ch = fb.op(
                e,
                mk_std(sym_enc_next, StandardOperation::EncodeUtf16Next, vec![eref]),
                u16_ty,
                OriginId(0),
            );
            fb.terminate(e, RTerm::Return(Some(ch)));
            fb.finish()
        };
        let f_map_loop = {
            let mut fb = FuncBuilder::new(helper_id, test_sig(vec![ref_str, usize_ty], vec_u16));
            let s = fb.param(ref_str, OriginId(0));
            let n = fb.param(usize_ty, OriginId(0));
            let e = FuncBuilder::ENTRY;
            let lp = fb.block();
            let exit = fb.block();
            let c_vec = fb.cell(vec_u16, false, OriginId(0));
            let c_map = fb.cell(map_enc_ty, false, OriginId(0));
            fb.effect(e, OpKind::CellAlloc(c_vec), OriginId(0));
            fb.effect(e, OpKind::CellAlloc(c_map), OriginId(0));
            let v0 = fb.op(
                e,
                mk_std(sym_new, StandardOperation::NativeVecNew, vec![]),
                vec_u16,
                OriginId(0),
            );
            fb.effect(e, OpKind::CellStore { cell: c_vec, v: v0 }, OriginId(0));
            let enc = fb.op(
                e,
                mk_std(sym_str_enc, StandardOperation::StrEncodeUtf16, vec![s]),
                enc_ty,
                OriginId(0),
            );
            let u = fb.op(e, OpKind::Const(ConstTree::Unit), unit_ty, OriginId(0));
            let map_v = fb.op(
                e,
                OpKind::Aggregate {
                    ty: map_enc_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![enc, u],
                },
                map_enc_ty,
                OriginId(0),
            );
            fb.effect(
                e,
                OpKind::CellStore {
                    cell: c_map,
                    v: map_v,
                },
                OriginId(0),
            );
            let zero = fb.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                usize_ty,
                OriginId(0),
            );
            fb.terminate(e, RTerm::Goto(BlockTarget::new(lp, vec![zero])));

            let i = fb.block_param(lp, usize_ty, OriginId(0));
            let mref = fb.op(
                lp,
                OpKind::BorrowView {
                    root: Root::Cell(c_map),
                    path: vec![],
                    mutable: true,
                },
                mut_map_enc_ty,
                OriginId(0),
            );
            let ch = fb.op(
                lp,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: map_next_id,
                        link_name: sym_map_next,
                    },
                    args: vec![mref],
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::None,
                },
                u16_ty,
                OriginId(0),
            );
            let vref = fb.op(
                lp,
                OpKind::BorrowView {
                    root: Root::Cell(c_vec),
                    path: vec![],
                    mutable: true,
                },
                mut_vec_u16,
                OriginId(0),
            );
            fb.effect(
                lp,
                mk_std(sym_push, StandardOperation::NativeVecPush, vec![vref, ch]),
                OriginId(0),
            );
            let one = fb.op(
                lp,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                usize_ty,
                OriginId(0),
            );
            let i1 = fb.op(
                lp,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: i,
                    r: one,
                    ty: usize_ty,
                },
                usize_ty,
                OriginId(0),
            );
            let cond = fb.op(
                lp,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: i1,
                    r: n,
                    ty: usize_ty,
                },
                bool_ty,
                OriginId(0),
            );
            fb.terminate(
                lp,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: bool_ty,
                    cases: vec![SwitchCase {
                        value: 1,
                        target: BlockTarget::new(lp, vec![i1]),
                    }],
                    default: BlockTarget::bare(exit),
                },
            );
            let ret = fb.op(exit, OpKind::CellLoad(c_vec), vec_u16, OriginId(0));
            fb.terminate(exit, RTerm::Return(Some(ret)));
            fb.finish()
        };

        // Negative: calls `StrEncodeUtf16` in entry block (outside loop), then runs an unrelated
        // numeric push loop SCC with NO `EncodeUtf16`/`Chars` -> MUST STILL DECLINE.
        let f_separate_numeric_scc = {
            let mut fb = FuncBuilder::new(helper_id, test_sig(vec![ref_str, usize_ty], vec_u16));
            let s = fb.param(ref_str, OriginId(0));
            let n = fb.param(usize_ty, OriginId(0));
            let e = FuncBuilder::ENTRY;
            let lp = fb.block();
            let exit = fb.block();
            let _enc = fb.op(
                e,
                mk_std(sym_str_enc, StandardOperation::StrEncodeUtf16, vec![s]),
                enc_ty,
                OriginId(0),
            );
            let c_vec = fb.cell(vec_u16, false, OriginId(0));
            fb.effect(e, OpKind::CellAlloc(c_vec), OriginId(0));
            let v0 = fb.op(
                e,
                mk_std(sym_new, StandardOperation::NativeVecNew, vec![]),
                vec_u16,
                OriginId(0),
            );
            fb.effect(e, OpKind::CellStore { cell: c_vec, v: v0 }, OriginId(0));
            let zero = fb.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                usize_ty,
                OriginId(0),
            );
            let ch = fb.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 65,
                    width: IntWidth::W16,
                }),
                u16_ty,
                OriginId(0),
            );
            fb.terminate(e, RTerm::Goto(BlockTarget::new(lp, vec![zero])));

            let i = fb.block_param(lp, usize_ty, OriginId(0));
            let vref = fb.op(
                lp,
                OpKind::BorrowView {
                    root: Root::Cell(c_vec),
                    path: vec![],
                    mutable: true,
                },
                mut_vec_u16,
                OriginId(0),
            );
            fb.effect(
                lp,
                mk_std(sym_push, StandardOperation::NativeVecPush, vec![vref, ch]),
                OriginId(0),
            );
            let one = fb.op(
                lp,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                usize_ty,
                OriginId(0),
            );
            let i1 = fb.op(
                lp,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: i,
                    r: one,
                    ty: usize_ty,
                },
                usize_ty,
                OriginId(0),
            );
            let cond = fb.op(
                lp,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: i1,
                    r: n,
                    ty: usize_ty,
                },
                bool_ty,
                OriginId(0),
            );
            fb.terminate(
                lp,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: bool_ty,
                    cases: vec![SwitchCase {
                        value: 1,
                        target: BlockTarget::new(lp, vec![i1]),
                    }],
                    default: BlockTarget::bare(exit),
                },
            );
            let ret = fb.op(exit, OpKind::CellLoad(c_vec), vec_u16, OriginId(0));
            fb.terminate(exit, RTerm::Return(Some(ret)));
            fb.finish()
        };

        let root_fn = {
            let mut fb = FuncBuilder::new(root_id, test_sig(vec![ref_str, usize_ty], unit_ty));
            let s = fb.param(ref_str, OriginId(0));
            let n = fb.param(usize_ty, OriginId(0));
            let e = FuncBuilder::ENTRY;
            let _enc = fb.op(
                e,
                mk_std(sym_from_enc, StandardOperation::VecFromEncodeUtf16, vec![]),
                vec_u16,
                OriginId(0),
            );
            let _fmt = fb.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: helper_id,
                        link_name: sym_helper,
                    },
                    args: vec![s, n],
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::None,
                },
                vec_u16,
                OriginId(0),
            );
            fb.terminate(e, RTerm::Return(None));
            fb.finish()
        };

        let interns_arc = Arc::new(interns);
        let mk_item = |name: &str, func: &Func, linkage: Linkage| -> LinkItem {
            let fb = mires_object::jir::semantic::FnBody {
                item: func.item,
                signature: func.sig.clone(),
                semantic: BodySemantic::Ordinary,
                locals: mires_object::index_vec::IndexVec::new(),
                blocks: mires_object::index_vec::IndexVec::new(),
            };
            let summary = mires_object::item::ItemSummary::synthetic_available(
                JsName::from(name),
                Some(func.item),
            )
            .with_linkage(linkage.clone());
            LinkItem {
                name: JsName::from(name),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage,
                debug_path: name.to_owned(),
                crate_name: "test".to_owned(),
                map: ItemMap::default(),
                dts: None,
                optimization: OptimizationInfo::default(),
                allocator_provider: AllocatorProvider::Default,
                synthesized: None,
                jir: LinkJir::from_decoded(
                    summary,
                    Body::Function(fb),
                    mires_object::jir::origin::OriginTable::empty(StrId(0)),
                    Arc::clone(&interns_arc),
                ),
            }
        };
        let opts = Opts::default().with_optimized();
        let heap = HeapPlan::default()
            .with_native_vec(true)
            .with_native_string(true)
            .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::None);
        let repr = ReprOutcome::default();
        let root_name = JsName::from("entry_root");
        let helper_name = JsName::from("format_input");
        let map_next_name = JsName::from("core$iter$Map$next");

        let run_case = |helper: &Func, with_map_next: bool| {
            let mut table = BTreeMap::from([
                (
                    root_name.clone(),
                    mk_item("entry_root", &root_fn, Linkage::rooted(root_name.clone())),
                ),
                (
                    helper_name.clone(),
                    mk_item("format_input", helper, Linkage::internal()),
                ),
            ]);
            let mut funcs: BTreeMap<JsName, Result<&Func, Decline>> = BTreeMap::from([
                (root_name.clone(), Ok(&root_fn)),
                (helper_name.clone(), Ok(helper)),
            ]);
            let mut live = BTreeSet::from([root_name.clone(), helper_name.clone()]);
            if with_map_next {
                table.insert(
                    map_next_name.clone(),
                    mk_item("core$iter$Map$next", &f_map_next, Linkage::internal()),
                );
                funcs.insert(map_next_name.clone(), Ok(&f_map_next));
                live.insert(map_next_name.clone());
            }
            compute_utf16_str_plan(&table, &funcs, &repr, &live, &heap, false, &opts)
        };

        assert!(
            run_case(&f_encode_loop, false).enabled,
            "EncodeUtf16Next-driven text-transform loop + VecFromEncodeUtf16 MUST commit Utf16StrPlan"
        );
        assert!(
            run_case(&f_map_loop, true).enabled,
            "Map<EncodeUtf16, F>-driven text-transform loop + VecFromEncodeUtf16 MUST commit Utf16StrPlan"
        );
        assert!(
            !run_case(&f_separate_numeric_scc, false).enabled,
            "separate numeric push SCC outside StrEncodeUtf16 MUST fail closed and decline Utf16StrPlan"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "synthetic JIR fixtures testing ordinary and intercepted StandardOperation FnDef predicates plus fail-closed negative"
    )]
    fn utf16_str_intercepted_std_op_enqueues_fndef_and_wrapped_predicates_and_fails_closed() {
        use crate::item::{
            AllocatorProvider, ItemKind, LinkItem, LinkJir, Linkage, OptimizationInfo,
        };
        use mires_jir_ssa::repr::{FuncBuilder, RTerm};
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{ConstTree, DirectItemRef};
        use mires_object::jir::types::{FieldDescriptor, FieldKey};
        use mires_object::jir::{SigId, StrId};
        use mires_object::object::ItemMap;
        use std::sync::Arc;

        let mut interns = Interns::default();
        let (u16_ty, _usize_ty, bool_ty, slice_u16, _ref_slice_u16, _ptr_u16) =
            make_u16_types(&mut interns);
        let unit_ty = TypeId(70);
        let vec_u16 = TypeId(71);
        let str_ty = TypeId(72);
        let ref_str = TypeId(73);
        let char_ty = TypeId(74);
        let fndef_bare = TypeId(75);
        let fndef_inner = TypeId(76);
        let wrap_ty = TypeId(77);
        let mut_slice_u16 = TypeId(78);

        let s_vec = interns.intern_str("Vec");
        let s_wrap = interns.intern_str("PredWrap");
        let s_f0 = interns.intern_str("0");
        let sym_from_enc = interns.intern_str("alloc$vec$from_encode_utf16");
        let sym_trim = interns.intern_str("core$str$trim_matches");
        let sym_pred_bare = interns.intern_str("pred_is_space");
        let sym_pred_wrapped = interns.intern_str("pred_wrapped_space");

        let pred_bare_id = test_item(960);
        let pred_wrap_id = test_item(961);
        let root_id = test_item(962);

        interns.types.insert(mk_desc(
            unit_ty,
            TypeKind::Tuple(Vec::new()),
            0,
            false,
            None,
        ));
        let mut vec_d = mk_desc(
            vec_u16,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 96,
                },
                args: vec![u16_ty],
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
            12,
            true,
            None,
        );
        vec_d.name = Some(s_vec);
        interns.types.insert(vec_d);
        interns
            .types
            .insert(mk_desc(str_ty, TypeKind::Str, 0, false, None));
        interns.types.insert(mk_desc(
            ref_str,
            TypeKind::Reference {
                mutable: false,
                pointee: str_ty,
            },
            8,
            false,
            Some(PointerForm::FatSlice),
        ));
        interns
            .types
            .insert(mk_desc(char_ty, TypeKind::Char, 4, false, None));
        interns.types.insert(mk_desc(
            fndef_bare,
            TypeKind::FnDef {
                def: pred_bare_id.definition,
                sig: SigId(0),
                instance: Some(DirectItemRef {
                    item: pred_bare_id,
                    link_name: sym_pred_bare,
                }),
            },
            0,
            false,
            None,
        ));
        interns.types.insert(mk_desc(
            fndef_inner,
            TypeKind::FnDef {
                def: pred_wrap_id.definition,
                sig: SigId(0),
                instance: Some(DirectItemRef {
                    item: pred_wrap_id,
                    link_name: sym_pred_wrapped,
                }),
            },
            0,
            false,
            None,
        ));
        interns.types.insert(mk_desc(
            wrap_ty,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 963,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_wrap,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: fndef_inner,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            0,
            false,
            None,
        ));
        interns.types.insert(mk_desc(
            mut_slice_u16,
            TypeKind::Reference {
                mutable: true,
                pointee: slice_u16,
            },
            8,
            false,
            Some(PointerForm::FatSlice),
        ));

        let mk_pred_ok = |item| {
            let mut fb = FuncBuilder::new(item, test_sig(vec![char_ty], bool_ty));
            let _c = fb.param(char_ty, OriginId(0));
            let b = fb.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W8,
                }),
                bool_ty,
                OriginId(0),
            );
            fb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(b)));
            fb.finish()
        };
        let f_pred_bare_ok = mk_pred_ok(pred_bare_id);
        let f_pred_wrap_ok = mk_pred_ok(pred_wrap_id);

        // Adversarial predicate that illegally mutates `&mut [u16]` (must force Utf16StrPlan to decline).
        let f_pred_bare_illegal = {
            let mut fb = FuncBuilder::new(pred_bare_id, test_sig(vec![mut_slice_u16], bool_ty));
            let _ms = fb.param(mut_slice_u16, OriginId(0));
            let b = fb.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W8,
                }),
                bool_ty,
                OriginId(0),
            );
            fb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(b)));
            fb.finish()
        };

        let f_root = {
            let mut fb = FuncBuilder::new(root_id, test_sig(vec![ref_str], ref_str));
            let s = fb.param(ref_str, OriginId(0));
            let e = FuncBuilder::ENTRY;
            let _v = fb.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: test_item(965),
                        link_name: sym_from_enc,
                    },
                    args: vec![s],
                    semantic: CallSemantic::Standard(StandardOperation::VecFromEncodeUtf16),
                    track_caller: CallerLocation::None,
                },
                vec_u16,
                OriginId(0),
            );
            let p1 = fb.op(e, OpKind::Const(ConstTree::Unit), fndef_bare, OriginId(0));
            // Phase-C specialized `Ordinary` stdlib call (`core::str::trim_matches(s, is_space)`),
            // whose direct callee is replaced at the call site and never called at runtime.
            let s1 = fb.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: test_item(966),
                        link_name: sym_trim,
                    },
                    args: vec![s, p1],
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::None,
                },
                ref_str,
                OriginId(0),
            );
            // Intercepted `StandardOperation` (early `continue;` via `is_native_string()`) passing
            // a struct-wrapped `FnDef` predicate.
            let p2 = fb.op(e, OpKind::Const(ConstTree::Unit), wrap_ty, OriginId(0));
            let s2 = fb.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: test_item(967),
                        link_name: sym_trim,
                    },
                    args: vec![s1, p2],
                    semantic: CallSemantic::Standard(StandardOperation::NativeStrFromStr),
                    track_caller: CallerLocation::None,
                },
                ref_str,
                OriginId(0),
            );
            fb.terminate(e, RTerm::Return(Some(s2)));
            fb.finish()
        };

        let interns_arc = Arc::new(interns);
        let mk_item = |name: &str, func: &Func, linkage: Linkage| -> LinkItem {
            let fb = mires_object::jir::semantic::FnBody {
                item: func.item,
                signature: func.sig.clone(),
                semantic: BodySemantic::Ordinary,
                locals: mires_object::index_vec::IndexVec::new(),
                blocks: mires_object::index_vec::IndexVec::new(),
            };
            let summary = mires_object::item::ItemSummary::synthetic_available(
                JsName::from(name),
                Some(func.item),
            )
            .with_linkage(linkage.clone());
            LinkItem {
                name: JsName::from(name),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage,
                debug_path: name.to_owned(),
                crate_name: "test".to_owned(),
                map: ItemMap::default(),
                dts: None,
                optimization: OptimizationInfo::default(),
                allocator_provider: AllocatorProvider::Default,
                synthesized: None,
                jir: LinkJir::from_decoded(
                    summary,
                    Body::Function(fb),
                    mires_object::jir::origin::OriginTable::empty(StrId(0)),
                    Arc::clone(&interns_arc),
                ),
            }
        };
        let opts = Opts::default().with_optimized();
        let heap = HeapPlan::default()
            .with_native_vec(true)
            .with_native_string(true)
            .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::None);
        let root_name = JsName::from("entry_root");
        let bare_name = JsName::from("pred_is_space");
        let wrap_name = JsName::from("pred_wrapped_space");
        let live = BTreeSet::from([root_name.clone(), bare_name.clone(), wrap_name.clone()]);

        // Positive: both bare and struct-wrapped FnDef predicates stay reachable and unstubbed.
        let table_ok = BTreeMap::from([
            (
                root_name.clone(),
                mk_item("entry_root", &f_root, Linkage::rooted(root_name.clone())),
            ),
            (
                bare_name.clone(),
                mk_item("pred_is_space", &f_pred_bare_ok, Linkage::internal()),
            ),
            (
                wrap_name.clone(),
                mk_item("pred_wrapped_space", &f_pred_wrap_ok, Linkage::internal()),
            ),
        ]);
        let funcs_ok: BTreeMap<JsName, Result<&Func, Decline>> = BTreeMap::from([
            (root_name.clone(), Ok(&f_root)),
            (bare_name.clone(), Ok(&f_pred_bare_ok)),
            (wrap_name.clone(), Ok(&f_pred_wrap_ok)),
        ]);
        let mut repr = ReprOutcome::default();
        let plan_ok =
            compute_utf16_str_plan(&table_ok, &funcs_ok, &repr, &live, &heap, false, &opts);
        assert!(plan_ok.enabled, "clean predicates MUST commit Utf16StrPlan");
        assert!(
            plan_ok.reachable.contains(&bare_name) && plan_ok.reachable.contains(&wrap_name),
            "bare and wrapped FnDef predicates passed to intercepted StandardOperation MUST stay reachable"
        );
        install_utf16_str_stub_bodies(&plan_ok, &funcs_ok, &live, &mut repr);
        assert!(
            !repr.bodies.contains_key(&bare_name) && !repr.bodies.contains_key(&wrap_name),
            "reachable FnDef predicates MUST NOT be overwritten with unreachable Utf16Str traps"
        );

        // Negative (fail-closed): illegal `[u16]` mutation inside predicate forces decline.
        let table_bad = BTreeMap::from([
            (
                root_name.clone(),
                mk_item("entry_root", &f_root, Linkage::rooted(root_name.clone())),
            ),
            (
                bare_name.clone(),
                mk_item("pred_is_space", &f_pred_bare_illegal, Linkage::internal()),
            ),
            (
                wrap_name.clone(),
                mk_item("pred_wrapped_space", &f_pred_wrap_ok, Linkage::internal()),
            ),
        ]);
        let funcs_bad: BTreeMap<JsName, Result<&Func, Decline>> = BTreeMap::from([
            (root_name, Ok(&f_root)),
            (bare_name, Ok(&f_pred_bare_illegal)),
            (wrap_name, Ok(&f_pred_wrap_ok)),
        ]);
        let plan_bad = compute_utf16_str_plan(
            &table_bad,
            &funcs_bad,
            &ReprOutcome::default(),
            &live,
            &heap,
            false,
            &opts,
        );
        assert!(
            !plan_bad.enabled,
            "illegal &mut [u16] inside FnDef predicate passed to intercepted StandardOperation MUST fail closed"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies committed native HashMap<u16, u16> statics, repr.bodies HashMap<Vec<u16>, usize> win_signal, and component-scoped raw-alloc isolation"
    )]
    fn committed_native_u16_map_in_static_and_repr_body_u16_vec_key_signal() {
        use crate::analysis::byte_views::ByteViewMode;
        use crate::analysis::ptr_world::{
            ComponentByteView, ComponentSummary, PtrComponentId, PtrWorldKind, PtrWorldPlan,
            PtrWorldSolveConfig,
        };
        use crate::item::{ItemKind, ItemMap, LinkJir, Linkage};
        use crate::lower::semantic_ops::map::{JsMapIterMode, JsMapValueMode, MapStorage};
        use crate::lower::semantic_ops::MapLowerConfig;
        use crate::plan::native_types::NativeBody;
        use mires_object::item::{AllocatorProvider, OptimizationInfo};
        use mires_object::jir::interns::StrId;
        use mires_object::jir::semantic::{FnBody, StaticBody};
        use mires_object::jir::summary::ItemSummary;
        use mires_object::jir::types::FieldDescriptor;
        use std::sync::Arc;

        let mut interns = Interns::default();
        let (u16_ty, usize_ty, bool_ty, slice_u16, ref_slice_u16, _ptr_u16) =
            make_u16_types(&mut interns);
        let unit_ty = TypeId(40);
        let vec_u16 = TypeId(41);
        let map_u16_u16 = TypeId(42);
        let lazy_map_u16 = TypeId(43);
        let map_vec_u16 = TypeId(44);
        let ref_map_vec_u16 = TypeId(45);
        let ref_vec_u16 = TypeId(46);

        let s_vec = interns.intern_str("Vec");
        let s_map = interns.intern_str("HashMap");
        let s_lazy = interns.intern_str("LazyLock");
        let s_keys = interns.intern_str("keys");
        let s_values = interns.intern_str("values");
        let s_inner = interns.intern_str("inner");
        let sym_contains = interns.intern_str("hashmap_vec_u16_contains_key");
        let sym_shrink = interns.intern_str("vec_u16_shrink_to_fit");

        interns.types.insert(mk_desc(
            unit_ty,
            TypeKind::Tuple(Vec::new()),
            0,
            false,
            None,
        ));
        interns.types.insert(mk_desc(
            vec_u16,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 100,
                },
                args: vec![u16_ty],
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
            12,
            true,
            None,
        ));
        // `HashMap<u16, u16>` carries dead Rust storage fields `keys: Vec<u16>` and
        // `values: Vec<u16>` (matching `mires-std/src/collections/hash_map.rs`).
        interns.types.insert(mk_desc(
            map_u16_u16,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 200,
                },
                args: vec![u16_ty, u16_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_map,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_keys),
                            ty: vec_u16,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_values),
                            ty: vec_u16,
                            offset: 12,
                        },
                    ]),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::StdHashMap,
                        ..StructMeta::default()
                    },
                },
            },
            24,
            true,
            None,
        ));
        interns.types.insert(mk_desc(
            lazy_map_u16,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 201,
                },
                args: vec![map_u16_u16],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_lazy,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_inner),
                        ty: map_u16_u16,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            24,
            true,
            None,
        ));
        interns.types.insert(mk_desc(
            map_vec_u16,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 202,
                },
                args: vec![vec_u16, usize_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_map,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::StdHashMap,
                        ..StructMeta::default()
                    },
                },
            },
            24,
            true,
            None,
        ));
        interns.types.insert(mk_desc(
            ref_map_vec_u16,
            TypeKind::Reference {
                pointee: map_vec_u16,
                mutable: false,
            },
            4,
            false,
            Some(PointerForm::Slot),
        ));
        interns.types.insert(mk_desc(
            ref_vec_u16,
            TypeKind::Reference {
                pointee: vec_u16,
                mutable: true,
            },
            4,
            false,
            Some(PointerForm::Slot),
        ));
        let _ = slice_u16;

        let map_item_id = test_item(901);
        let root_item_id = test_item(902);
        let static_item_id = test_item(903);
        let shrink_item_id = test_item(904);

        // Root calls `hashmap_vec_u16_contains_key(&map, key)` (a `repr.bodies` item — no
        // `OpKind::NativeMap`!) and `VecShrinkToFit(&mut v)`.
        let f_root = {
            let mut fb = FuncBuilder::new(
                root_item_id,
                test_sig(vec![ref_map_vec_u16, ref_slice_u16, ref_vec_u16], bool_ty),
            );
            let e = FuncBuilder::ENTRY;
            let p_map = fb.param(ref_map_vec_u16, OriginId(0));
            let p_key = fb.param(ref_slice_u16, OriginId(0));
            let p_vec = fb.param(ref_vec_u16, OriginId(0));
            let _ = fb.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: shrink_item_id,
                        link_name: sym_shrink,
                    },
                    args: vec![p_vec],
                    semantic: CallSemantic::Standard(StandardOperation::VecShrinkToFit),
                    track_caller: CallerLocation::None,
                },
                unit_ty,
                OriginId(0),
            );
            let hit = fb.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: map_item_id,
                        link_name: sym_contains,
                    },
                    args: vec![p_map, p_key],
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::None,
                },
                bool_ty,
                OriginId(0),
            );
            fb.terminate(e, RTerm::Return(Some(hit)));
            fb.finish()
        };

        let f_map_contains = {
            let mut fb = FuncBuilder::new(
                map_item_id,
                test_sig(vec![ref_map_vec_u16, ref_slice_u16], bool_ty),
            );
            let e = FuncBuilder::ENTRY;
            let _ = fb.param(ref_map_vec_u16, OriginId(0));
            let _ = fb.param(ref_slice_u16, OriginId(0));
            let c = fb.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W8,
                }),
                bool_ty,
                OriginId(0),
            );
            fb.terminate(e, RTerm::Return(Some(c)));
            fb.finish()
        };

        let interns_arc = Arc::new(interns);
        let mk_fn_item = |name: &str, func: &Func, linkage: Linkage| -> LinkItem {
            let fb = FnBody {
                item: func.item,
                signature: func.sig.clone(),
                semantic: BodySemantic::Ordinary,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
            };
            let summary = ItemSummary::synthetic_available(JsName::from(name), Some(func.item))
                .with_linkage(linkage.clone());
            LinkItem {
                name: JsName::from(name),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage,
                debug_path: name.to_owned(),
                crate_name: "test".to_owned(),
                map: ItemMap::default(),
                dts: None,
                optimization: OptimizationInfo::default(),
                allocator_provider: AllocatorProvider::Default,
                synthesized: None,
                jir: LinkJir::from_decoded(
                    summary,
                    Body::Function(fb),
                    mires_object::jir::origin::OriginTable::empty(StrId(0)),
                    Arc::clone(&interns_arc),
                ),
            }
        };
        let mk_static_item = |name: &str, ty: TypeId| -> LinkItem {
            let sb = StaticBody {
                item: static_item_id,
                ty,
                init: ConstTree::Unit,
                mutable: false,
            };
            let summary =
                ItemSummary::synthetic_available(JsName::from(name), Some(static_item_id));
            LinkItem {
                name: JsName::from(name),
                kind: ItemKind::Static,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: name.to_owned(),
                crate_name: "test".to_owned(),
                map: ItemMap::default(),
                dts: None,
                optimization: OptimizationInfo::default(),
                allocator_provider: AllocatorProvider::Default,
                synthesized: None,
                jir: LinkJir::from_decoded(
                    summary,
                    Body::Static(sb),
                    mires_object::jir::origin::OriginTable::empty(StrId(0)),
                    Arc::clone(&interns_arc),
                ),
            }
        };

        let root_name = JsName::from("root_fn");
        let map_name = JsName::from("hashmap_vec_u16_contains_key");
        let static_name = JsName::from("BASE64_VALUES");
        let table = BTreeMap::from([
            (
                root_name.clone(),
                mk_fn_item("root_fn", &f_root, Linkage::rooted(root_name.clone())),
            ),
            (
                map_name.clone(),
                mk_fn_item(
                    "hashmap_vec_u16_contains_key",
                    &f_map_contains,
                    Linkage::internal(),
                ),
            ),
            (
                static_name.clone(),
                mk_static_item("BASE64_VALUES", lazy_map_u16),
            ),
        ]);
        let funcs: BTreeMap<JsName, Result<&Func, Decline>> = BTreeMap::from([
            (root_name, Ok(&f_root)),
            (map_name.clone(), Ok(&f_map_contains)),
        ]);
        let live: BTreeSet<JsName> = table.keys().cloned().collect();
        let storage = MapStorage::JsMap {
            values: JsMapValueMode::BoxedSlot,
            iter: JsMapIterMode::Live,
        };
        let mut repr = ReprOutcome::default();
        repr.committed_map_configs
            .insert(map_u16_u16, (storage, MapLowerConfig::default()));
        repr.committed_map_configs
            .insert(map_vec_u16, (storage, MapLowerConfig::default()));
        repr.bodies.insert(
            map_name,
            NativeBody {
                parameters: vec!["m".to_owned(), "k".to_owned()],
                statements: Vec::new(),
            },
        );
        let opts = Opts::default().with_optimized();

        // 1. Committed `LazyLock<HashMap<u16, u16>>` static + `repr.bodies` `HashMap<Vec<u16>, usize>`
        //    + unrelated raw-alloc component (`u16_pure_world1 == true`) MUST commit!
        let mk_heap = |u16_pure_world1: bool| -> HeapPlan {
            let mut heap = HeapPlan::default()
                .with_native_vec(true)
                .with_native_string(true)
                .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::General);
            heap.set_ptr_world(PtrWorldPlan {
                components: IndexVec::from(vec![ComponentSummary {
                    world: PtrWorldKind::MixedStraddling {
                        needs_w2_guard: false,
                        needs_blk_check: true,
                    },
                    byte_view: ComponentByteView::ProxyFreeElideScalar,
                    may_be_raw_alloc: true,
                    has_int_to_ptr: false,
                    touches_raw_bytes: true,
                    scalar_only_raw_alloc: false,
                }]),
                node_to_component: BTreeMap::new(),
                item_summaries: BTreeMap::new(),
                escaped_raw_byte_structs: BTreeSet::new(),
                u16_pure_world1,
                any_world2_linear: false,
                opaque_component: PtrComponentId(0),
                config: PtrWorldSolveConfig::from_modes(
                    true,
                    true,
                    World2Mode::Off,
                    ByteViewMode::ProxyFreeElideScalar,
                    true,
                    false,
                ),
            });
            heap
        };

        let plan_ok =
            compute_utf16_str_plan(&table, &funcs, &repr, &live, &mk_heap(true), false, &opts);
        assert!(
            plan_ok.enabled,
            "committed native HashMap<u16, u16> static + repr.bodies HashMap<Vec<u16>, usize> + isolated raw alloc MUST commit to Utf16StrPlan"
        );

        // 2. Fail-closed: if `u16_pure_world1 == false` (connected raw alloc on u16), MUST decline.
        let plan_raw_u16 =
            compute_utf16_str_plan(&table, &funcs, &repr, &live, &mk_heap(false), false, &opts);
        assert!(
            !plan_raw_u16.enabled,
            "connected raw alloc on u16 component MUST decline Utf16StrPlan"
        );

        // 3. Fail-closed: uncommitted fallback `HashMap<u16, u16>` in a static STILL holds dead
        //    Rust `Vec<u16>` fields and MUST decline.
        let mut repr_uncommitted = repr.clone();
        repr_uncommitted.committed_map_configs.remove(&map_u16_u16);
        let plan_uncommitted = compute_utf16_str_plan(
            &table,
            &funcs,
            &repr_uncommitted,
            &live,
            &mk_heap(true),
            false,
            &opts,
        );
        assert!(
            !plan_uncommitted.enabled,
            "uncommitted fallback HashMap<u16, u16> static holding Vec<u16> fields MUST decline"
        );

        // 4. Fail-closed: committed `HashMap<Vec<u16>, usize>` directly in a static MUST decline.
        let mut table_vec_static = table;
        table_vec_static.insert(static_name, mk_static_item("BASE64_VALUES", map_vec_u16));
        let plan_vec_static = compute_utf16_str_plan(
            &table_vec_static,
            &funcs,
            &repr,
            &live,
            &mk_heap(true),
            false,
            &opts,
        );
        assert!(
            !plan_vec_static.enabled,
            "committed HashMap<Vec<u16>, usize> in a static MUST still fail closed"
        );
    }
}
