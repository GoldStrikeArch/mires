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

use mires_jir_ssa::repr::{CellId, Func, OpKind, Proj, RBlockId, RCallee, Root, ValueId};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    BinaryOp, Body, BodySemantic, CallSemantic, CastKind, ConstTree, DropGlue, ItemId,
    StandardOperation, UnaryOp, VtableMethod,
};
use mires_object::jir::types::{
    AdtKind, AllocatorIdentity, FieldKey, IntWidth, IteratorIdentity, NominalAbi, PinnedBoundary,
    RepresentationCandidate, TypeId, TypeKind, TypeTable,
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

/// Env kill-switch (`MIRES_UTF16_STR=0|false|off|no` disables).
pub fn env_enabled() -> bool {
    crate::env::read_bool_knob(crate::env::EnvKnob::Utf16Str) != Some(false)
}

fn debug_enabled() -> bool {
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

/// Recursively checks (iteratively, cycle-safe) whether `ty` mentions any `[u16]` container
/// (`Vec<u16>`, `Box<[u16]>`, `Rc<[u16]>`, `Arc<[u16]>`, `&[u16]`, `&mut [u16]`, `*const/*mut [u16]`,
/// `[u16]`) anywhere inside its type graph.
pub fn ty_contains_u16_container(table: &TypeTable, root: TypeId) -> bool {
    let mut visited: BTreeSet<TypeId> = BTreeSet::new();
    let mut stack: Vec<TypeId> = vec![root];
    while let Some(ty) = stack.pop() {
        if !visited.insert(ty) {
            continue;
        }
        if is_u16_slice_ty(table, ty)
            || is_u16_vec_ty(table, ty)
            || is_u16_box_slice_ty(table, ty)
            || is_u16_rc_slice_ty(table, ty)
            || is_u16_shared_slice_ref(table, ty)
            || is_u16_mut_slice_ref(table, ty)
            || is_u16_raw_ptr_ty(table, ty)
        {
            return true;
        }
        let Some(desc) = table.get(ty) else {
            continue;
        };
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
        for f in &desc.js.fields {
            stack.push(f.ty);
        }
    }
    false
}

/// Whether a direct call with `(op, args, result)` is unconditionally intercepted at the call site
/// when `Utf16StrPlan` is active (so its Rust fallback body is never entered).
#[expect(
    clippy::too_many_lines,
    reason = "exhaustive StandardOperation match required by wildcard_enum_match_arm"
)]
pub fn is_utf16_str_intercepted_call(
    op: StandardOperation,
    args: &[ValueId],
    result: Option<ValueId>,
    func: &Func,
    table: &TypeTable,
) -> bool {
    use StandardOperation as S;
    let first_arg_ty = args.first().map(|&a| func.values[a].ty);
    let res_ty = result.map(|r| func.values[r].ty);
    match op {
        S::SliceStartsWithU16 | S::SliceEndsWithU16 | S::SliceEqU16 | S::SliceCmpU16 => true,
        S::StrFromUtf16
        | S::StrFromUtf16Lossy
        | S::VecFromEncodeUtf16
        | S::VecExtendEncodeUtf16 => true,
        S::SliceReverse => first_arg_ty.is_some_and(|ty| is_u16_mut_slice_ref(table, ty)),
        S::SliceToVec => first_arg_ty.is_some_and(|ty| is_u16_shared_slice_ref(table, ty)),
        S::VecTruncate | S::VecClear | S::VecExtendFromSlice | S::VecClone | S::VecResize => {
            first_arg_ty.is_some_and(|ty| is_u16_vec_ref_ty(table, ty))
        }
        S::VecExtendFromVec => {
            first_arg_ty.is_some_and(|ty| is_u16_vec_ref_ty(table, ty))
                && args
                    .get(1)
                    .is_some_and(|&a| is_u16_vec_ty(table, func.values[a].ty))
        }
        S::RcFromVec | S::RcFromSliceCopy | S::RcFromBox => {
            res_ty.is_some_and(|ty| is_u16_rc_slice_ty(table, ty))
        }
        S::RcClone | S::RcDeref | S::RcDrop | S::RcSameAlloc => first_arg_ty
            .and_then(|ty| table.pointee(ty))
            .is_some_and(|p| is_u16_rc_slice_ty(table, p)),
        S::NativeVecNew
        | S::NativeVecWithCapacity
        | S::NativeVecFromElemZeroed
        | S::NativeVecFromArray => res_ty.is_some_and(|ty| is_u16_vec_ty(table, ty)),
        S::NativeVecIntoBoxedSlice => first_arg_ty.is_some_and(|ty| is_u16_vec_ty(table, ty)),
        S::NativeVecAsSlice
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
        | S::VecIsEmpty => first_arg_ty.is_some_and(|ty| is_u16_vec_ref_ty(table, ty)),
        // All other standard operations are not intercepted by `Utf16StrPlan` (their bodies are
        // audited or handled by their own plans/forbidden checks).
        S::VecNew
        | S::VecWithCapacity
        | S::VecCapacity
        | S::VecPush
        | S::VecReserve
        | S::VecAsMutSlice
        | S::VecPop
        | S::VecRemove
        | S::VecIndex
        | S::VecIndexMut
        | S::VecDrop
        | S::StringNew
        | S::StringWithCapacity
        | S::StringLen
        | S::StringCapacity
        | S::StringPush
        | S::StringPushStr
        | S::StringClear
        | S::StringAsStr
        | S::StringDrop
        | S::SliceSwap
        | S::StringFmtWriteStr
        | S::StringFmtWriteChar
        | S::StringFmtWriteFmt
        | S::F64SpecToString
        | S::IntToString
        | S::BoolToString
        | S::CharToString
        | S::FormatArgumentNewDisplay
        | S::FormatArgsNew
        | S::FormatArgsToString
        | S::BoxDrop
        | S::StrLen
        | S::StrIsCharBoundary
        | S::StrStartsWith
        | S::StrEndsWith
        | S::StrFind
        | S::StrRFind
        | S::StrContains
        | S::StrIndex
        | S::StrEq
        | S::StrCmp
        | S::StrStripPrefix
        | S::StrStripSuffix
        | S::StrTrim
        | S::StrTrimStart
        | S::StrTrimEnd
        | S::StrGet
        | S::StrPartialCmp
        | S::StrIsAscii
        | S::SliceIsAscii
        | S::FormatArgumentNewLowerHex
        | S::FormatArgumentNewUpperHex
        | S::F64FromStr
        | S::F32FromStr
        | S::SliceSort
        | S::SliceSortCmp
        | S::StrToLowercase
        | S::StrToUppercase
        | S::StrByteAt
        | S::StrSliceUnchecked
        | S::VecPushMut
        | S::VecReserveExact
        | S::VecShrinkToFit
        | S::VecSwapRemove
        | S::VecFromElem
        | S::VecRangeIndex
        | S::VecRangeIndexMut
        | S::VecFromBoxArray
        | S::VecIter
        | S::VecIterMut
        | S::VecReplace
        | S::VecMemSwap
        | S::BTreeMapNew
        | S::BTreeMapLen
        | S::BTreeMapIsEmpty
        | S::BTreeMapClear
        | S::BTreeMapContainsKey
        | S::BTreeMapGet
        | S::BTreeMapGetMut
        | S::BTreeMapInsert
        | S::BTreeMapRemove
        | S::BTreeMapDrop
        | S::TypedAlloc
        | S::TypedRealloc
        | S::TypedDealloc
        | S::BoxNew
        | S::TypedDeallocRaw
        | S::NativeStrNew
        | S::NativeStrWithCapacity
        | S::NativeStrFromStr
        | S::NativeStrAsStr
        | S::NativeStrLen
        | S::NativeStrCapacity
        | S::NativeStrPushStr
        | S::NativeStrPush
        | S::NativeStrClear
        | S::NativeStrTruncate
        | S::NativeStrReserve
        | S::NativeStrShrinkTo
        | S::NativeStrFromVec
        | S::NativeStrIntoBytes
        | S::NativeStrReplaceSlice
        | S::NativeStrExtendWithin
        | S::NativeStrCloneFrom
        | S::NativeStrToAsciiLowercase
        | S::NativeStrToAsciiUppercase
        | S::NativeStrRepeat
        | S::BstrEq
        | S::BstrCmp
        | S::BstrStartsWith
        | S::BstrEndsWith
        | S::BstrContains
        | S::BstrFindChar
        | S::BstrRfindChar
        | S::BstrFindStr
        | S::BstrRfindStr
        | S::RcAllocSlice
        | S::ArcAllocSlice
        | S::NativeVecFromRawParts
        | S::NativeVecCapacity
        | S::NativeVecAsPtr
        | S::NativeVecAsMutPtr
        | S::NativeVecPushMut
        | S::BTreeMapIter
        | S::BTreeMapIterNext
        | S::BTreeMapIterNextBack
        | S::BTreeMapIterSizeHint
        | S::BTreeMapIterLen
        | S::BTreeMapIterClone
        | S::BTreeMapIterDefault
        | S::BTreeMapKeys
        | S::BTreeMapKeysNext
        | S::BTreeMapKeysNextBack
        | S::BTreeMapKeysSizeHint
        | S::BTreeMapKeysLen
        | S::BTreeMapKeysClone
        | S::BTreeMapKeysDefault
        | S::BTreeMapValues
        | S::BTreeMapValuesNext
        | S::BTreeMapValuesNextBack
        | S::BTreeMapValuesSizeHint
        | S::BTreeMapValuesLen
        | S::BTreeMapValuesClone
        | S::BTreeMapValuesDefault
        | S::BTreeMapIntoIter
        | S::BTreeMapIntoIterNext
        | S::BTreeMapIntoIterNextBack
        | S::BTreeMapIntoIterSizeHint
        | S::BTreeMapIntoIterLen
        | S::BTreeMapIntoIterDrop
        | S::BTreeMapIntoIterDefault
        | S::BTreeMapClone
        | S::TypeIdEq
        | S::TypeIdPartialEq
        | S::TypeIdPartialNe
        | S::RcNew
        | S::RefCellNew
        | S::RefCellBorrow
        | S::RefCellBorrowMut
        | S::RefCellIntoInner
        | S::RefCellGetMut
        | S::RefCellReplace
        | S::RefCellRefDeref
        | S::RefCellRefMutDeref
        | S::RefCellRefMutDerefMut
        | S::StrEncodeUtf16
        | S::EncodeUtf16Next
        | S::EncodeUtf16SizeHint
        | S::EncodeUtf16Count
        | S::MutexNew
        | S::MutexLock
        | S::MutexTryLock
        | S::MutexIntoInner
        | S::MutexGetMut
        | S::MutexIsPoisoned
        | S::MutexClearPoison
        | S::MutexGuardDeref
        | S::MutexGuardDerefMut
        | S::RwLockNew
        | S::RwLockRead
        | S::RwLockTryRead
        | S::RwLockWrite
        | S::RwLockTryWrite
        | S::RwLockIntoInner
        | S::RwLockGetMut
        | S::RwLockIsPoisoned
        | S::RwLockClearPoison
        | S::RwLockReadGuardDeref
        | S::RwLockWriteGuardDeref
        | S::RwLockWriteGuardDerefMut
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
        | S::SliceContainsU8
        | S::SliceStartsWithU8
        | S::SliceEndsWithU8
        | S::RcFromStr
        | S::RcFromString
        | S::NativeStrPop => false,
    }
}

/// Whether `op` is a `NativeVec` / `Vec` / `Slice` standard operation that is forbidden on `[u16]`
/// under `Utf16StrPlan` (e.g. capacity observation, raw pointer extraction, in-place mutation).
#[expect(
    clippy::too_many_lines,
    reason = "exhaustive StandardOperation match required by wildcard_enum_match_arm"
)]
fn is_forbidden_u16_std_op(
    op: StandardOperation,
    args: &[ValueId],
    result: Option<ValueId>,
    func: &Func,
    table: &TypeTable,
) -> bool {
    use StandardOperation as S;
    let first_arg_ty = args.first().map(|&a| func.values[a].ty);
    let res_ty = result.map(|r| func.values[r].ty);
    match op {
        S::NativeVecCapacity
        | S::VecCapacity
        | S::NativeVecAsPtr
        | S::NativeVecAsMutPtr
        | S::NativeVecPushMut
        | S::VecPushMut
        | S::VecRemove
        | S::VecSwapRemove
        | S::VecIterMut
        | S::VecIndexMut
        | S::VecRangeIndexMut
        | S::VecAsMutSlice => first_arg_ty.is_some_and(|ty| is_u16_vec_ref_ty(table, ty)),
        S::NativeVecFromRawParts => res_ty.is_some_and(|ty| is_u16_vec_ty(table, ty)),
        S::SliceSwap | S::SliceSort | S::SliceSortCmp => {
            first_arg_ty.is_some_and(|ty| is_u16_mut_slice_ref(table, ty))
        }
        S::TypedAlloc | S::TypedRealloc | S::RcAllocSlice | S::ArcAllocSlice => {
            res_ty.is_some_and(|ty| ty_contains_u16_container(table, ty))
        }
        // Supported/intercepted `[u16]` operations, unrelated string/map/sync/format ops, or ops
        // whose MIR bodies remain reachable and audited in the BFS.
        S::VecNew
        | S::VecWithCapacity
        | S::VecLen
        | S::VecPush
        | S::VecClear
        | S::VecReserve
        | S::VecAsSlice
        | S::VecPop
        | S::VecIsEmpty
        | S::VecIndex
        | S::VecDrop
        | S::StringNew
        | S::StringWithCapacity
        | S::StringLen
        | S::StringCapacity
        | S::StringPush
        | S::StringPushStr
        | S::StringClear
        | S::StringAsStr
        | S::StringDrop
        | S::StringFmtWriteStr
        | S::StringFmtWriteChar
        | S::StringFmtWriteFmt
        | S::F64SpecToString
        | S::IntToString
        | S::BoolToString
        | S::CharToString
        | S::FormatArgumentNewDisplay
        | S::FormatArgsNew
        | S::FormatArgsToString
        | S::BoxDrop
        | S::StrLen
        | S::StrIsCharBoundary
        | S::StrStartsWith
        | S::StrEndsWith
        | S::StrFind
        | S::StrRFind
        | S::StrContains
        | S::StrIndex
        | S::StrEq
        | S::StrCmp
        | S::StrStripPrefix
        | S::StrStripSuffix
        | S::StrTrim
        | S::StrTrimStart
        | S::StrTrimEnd
        | S::StrGet
        | S::StrPartialCmp
        | S::StrIsAscii
        | S::SliceIsAscii
        | S::FormatArgumentNewLowerHex
        | S::FormatArgumentNewUpperHex
        | S::F64FromStr
        | S::F32FromStr
        | S::StrToLowercase
        | S::StrToUppercase
        | S::StrByteAt
        | S::StrSliceUnchecked
        | S::VecReserveExact
        | S::VecShrinkToFit
        | S::VecTruncate
        | S::VecResize
        | S::VecFromElem
        | S::VecExtendFromSlice
        | S::VecClone
        | S::SliceToVec
        | S::VecRangeIndex
        | S::VecFromBoxArray
        | S::VecIter
        | S::VecReplace
        | S::VecMemSwap
        | S::BTreeMapNew
        | S::BTreeMapLen
        | S::BTreeMapIsEmpty
        | S::BTreeMapClear
        | S::BTreeMapContainsKey
        | S::BTreeMapGet
        | S::BTreeMapGetMut
        | S::BTreeMapInsert
        | S::BTreeMapRemove
        | S::BTreeMapDrop
        | S::TypedDealloc
        | S::BoxNew
        | S::TypedDeallocRaw
        | S::NativeStrNew
        | S::NativeStrWithCapacity
        | S::NativeStrFromStr
        | S::NativeStrAsStr
        | S::NativeStrLen
        | S::NativeStrCapacity
        | S::NativeStrPushStr
        | S::NativeStrPush
        | S::NativeStrClear
        | S::NativeStrTruncate
        | S::NativeStrReserve
        | S::NativeStrShrinkTo
        | S::NativeStrFromVec
        | S::NativeStrIntoBytes
        | S::NativeStrReplaceSlice
        | S::NativeStrExtendWithin
        | S::NativeStrCloneFrom
        | S::NativeStrToAsciiLowercase
        | S::NativeStrToAsciiUppercase
        | S::NativeStrRepeat
        | S::BstrEq
        | S::BstrCmp
        | S::BstrStartsWith
        | S::BstrEndsWith
        | S::BstrContains
        | S::BstrFindChar
        | S::BstrRfindChar
        | S::BstrFindStr
        | S::BstrRfindStr
        | S::NativeVecNew
        | S::NativeVecWithCapacity
        | S::NativeVecFromElemZeroed
        | S::NativeVecFromArray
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
        | S::NativeVecIntoBoxedSlice
        | S::BTreeMapIter
        | S::BTreeMapIterNext
        | S::BTreeMapIterNextBack
        | S::BTreeMapIterSizeHint
        | S::BTreeMapIterLen
        | S::BTreeMapIterClone
        | S::BTreeMapIterDefault
        | S::BTreeMapKeys
        | S::BTreeMapKeysNext
        | S::BTreeMapKeysNextBack
        | S::BTreeMapKeysSizeHint
        | S::BTreeMapKeysLen
        | S::BTreeMapKeysClone
        | S::BTreeMapKeysDefault
        | S::BTreeMapValues
        | S::BTreeMapValuesNext
        | S::BTreeMapValuesNextBack
        | S::BTreeMapValuesSizeHint
        | S::BTreeMapValuesLen
        | S::BTreeMapValuesClone
        | S::BTreeMapValuesDefault
        | S::BTreeMapIntoIter
        | S::BTreeMapIntoIterNext
        | S::BTreeMapIntoIterNextBack
        | S::BTreeMapIntoIterSizeHint
        | S::BTreeMapIntoIterLen
        | S::BTreeMapIntoIterDrop
        | S::BTreeMapIntoIterDefault
        | S::BTreeMapClone
        | S::TypeIdEq
        | S::TypeIdPartialEq
        | S::TypeIdPartialNe
        | S::RcNew
        | S::RcClone
        | S::RcDeref
        | S::RcDrop
        | S::RefCellNew
        | S::RefCellBorrow
        | S::RefCellBorrowMut
        | S::RefCellIntoInner
        | S::RefCellGetMut
        | S::RefCellReplace
        | S::RefCellRefDeref
        | S::RefCellRefMutDeref
        | S::RefCellRefMutDerefMut
        | S::StrFromUtf16
        | S::StrEncodeUtf16
        | S::EncodeUtf16Next
        | S::EncodeUtf16SizeHint
        | S::EncodeUtf16Count
        | S::VecFromEncodeUtf16
        | S::VecExtendEncodeUtf16
        | S::MutexNew
        | S::MutexLock
        | S::MutexTryLock
        | S::MutexIntoInner
        | S::MutexGetMut
        | S::MutexIsPoisoned
        | S::MutexClearPoison
        | S::MutexGuardDeref
        | S::MutexGuardDerefMut
        | S::RwLockNew
        | S::RwLockRead
        | S::RwLockTryRead
        | S::RwLockWrite
        | S::RwLockTryWrite
        | S::RwLockIntoInner
        | S::RwLockGetMut
        | S::RwLockIsPoisoned
        | S::RwLockClearPoison
        | S::RwLockReadGuardDeref
        | S::RwLockWriteGuardDeref
        | S::RwLockWriteGuardDerefMut
        | S::StrFromUtf16Lossy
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
        | S::SliceContainsU8
        | S::SliceStartsWithU8
        | S::SliceEndsWithU8
        | S::RcFromVec
        | S::RcFromSliceCopy
        | S::RcFromBox
        | S::RcFromStr
        | S::RcFromString
        | S::RcSameAlloc
        | S::NativeStrPop
        | S::SliceReverse
        | S::SliceStartsWithU16
        | S::SliceEndsWithU16
        | S::SliceEqU16
        | S::SliceCmpU16
        | S::VecExtendFromVec => false,
    }
}

/// Analyzes one SSA [`Func`] for `Utf16StrPlan` chains and fail-closed legality violations.
#[expect(
    clippy::too_many_lines,
    reason = "single-pass chain recognizer and fail-closed legality audit over all SSA ops"
)]
pub fn analyze_func_utf16_chains(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
) -> Utf16FuncChains {
    let mut out = Utf16FuncChains::default();

    // Index defining site and all uses of every SSA value.
    let mut def_site: Vec<Option<(RBlockId, usize)>> = vec![None; func.values.len()];
    let mut uses: Vec<Vec<(RBlockId, usize)>> = vec![Vec::new(); func.values.len()];
    let mut term_used: BTreeSet<ValueId> = BTreeSet::new();
    for (bi, block) in func.blocks.iter().enumerate() {
        let blk = RBlockId(bi as u32);
        for (oi, op) in block.all_ops().enumerate() {
            if let Some(res) = op.result {
                def_site[res.0 as usize] = Some((blk, oi));
            }
            op.kind.for_each_use(|v| uses[v.0 as usize].push((blk, oi)));
        }
        block.term.for_each_use(|v| {
            term_used.insert(v);
        });
    }

    let op_at = |blk: RBlockId, oi: usize| -> Option<&mires_jir_ssa::repr::Op> {
        func.blocks[blk].all_ops().nth(oi)
    };
    let def_of = |v: ValueId| -> Option<&mires_jir_ssa::repr::Op> {
        let (blk, oi) = def_site.get(v.0 as usize).copied().flatten()?;
        op_at(blk, oi)
    };

    // Helper: trace pointer `p` back through `Copy`/`Move`, optional single `Offset(start)`,
    // `Cast::PtrToPtr`/`Subtype`, and `RawView([Deref])`/`BorrowView([Deref])` to a root satisfying
    // `is_root`. Returns `(root, optional_start, intermediate_vals_to_skip)`.
    let trace_slice_ptr = |mut cur: ValueId,
                           is_root: &dyn Fn(ValueId) -> bool|
     -> Option<(ValueId, Option<ValueId>, Vec<ValueId>)> {
        let mut start: Option<ValueId> = None;
        let mut intermediates: Vec<ValueId> = Vec::new();
        for _ in 0..12 {
            if is_root(cur) {
                return Some((cur, start, intermediates));
            }
            let op = def_of(cur)?;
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
                        && matches!(interns.str(*name), Some("offset" | "arith_offset"))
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
                | OpKind::VtableEq { .. } => return None,
            }
        }
        None
    };

    // Pass 1: Identify `NativeVecAsMutSlice(&mut Vec<u16>)` producers.
    let mut mut_slice_to_vec: BTreeMap<ValueId, (ValueId, RBlockId, usize)> = BTreeMap::new();
    for (bi, block) in func.blocks.iter().enumerate() {
        let blk = RBlockId(bi as u32);
        for (oi, op) in block.all_ops().enumerate() {
            if let (
                Some(res),
                OpKind::Call {
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutSlice),
                    args,
                    ..
                },
            ) = (op.result, &op.kind)
            {
                if let [vec_ref] = args.as_slice() {
                    if is_u16_mut_vec_ref_ty(table, func.values[*vec_ref].ty) {
                        mut_slice_to_vec.insert(res, (*vec_ref, blk, oi));
                    }
                }
            }
        }
    }

    // Track all chain-internal intermediate values and which uses are accounted for by chains.
    let mut candidate_skips: BTreeSet<ValueId> = BTreeSet::new();
    let mut reverse_chain_skips: BTreeSet<ValueId> = BTreeSet::new();
    let mut accounted_uses: BTreeSet<(ValueId, RBlockId, usize)> = BTreeSet::new();

    // Pass 2: Recognize immutable `&[u16]` `SliceView` subslice chains and `&mut [u16]` `SliceReverse` chains.
    for (bi, block) in func.blocks.iter().enumerate() {
        let blk = RBlockId(bi as u32);
        for (oi, op) in block.all_ops().enumerate() {
            if let (Some(res), OpKind::SliceView { ptr, len }) = (op.result, &op.kind) {
                if is_u16_shared_slice_ref(table, func.values[res].ty)
                    || is_u16_raw_slice_ptr_ty(table, func.values[res].ty)
                {
                    let is_root = |v: ValueId| {
                        is_u16_shared_slice_ref(table, func.values[v].ty)
                            || is_u16_box_slice_ty(table, func.values[v].ty)
                            || is_u16_rc_slice_ty(table, func.values[v].ty)
                    };
                    if let Some((root, start, intermediates)) = trace_slice_ptr(*ptr, &is_root) {
                        out.subslice_chains.insert(
                            res,
                            Utf16SubsliceChain {
                                root,
                                start,
                                len: *len,
                            },
                        );
                        accounted_uses.insert((*ptr, blk, oi));
                        for iv in intermediates {
                            candidate_skips.insert(iv);
                            if let Some((ib, io)) = def_site[iv.0 as usize] {
                                if let Some(iop) = op_at(ib, io) {
                                    iop.kind.for_each_use(|child| {
                                        if is_u16_raw_ptr_ty(table, func.values[child].ty)
                                            || is_u16_mut_slice_ref(table, func.values[child].ty)
                                        {
                                            accounted_uses.insert((child, ib, io));
                                        }
                                    });
                                }
                            }
                        }
                    }
                }
            }

            if let OpKind::Call {
                semantic: CallSemantic::Standard(StandardOperation::SliceReverse),
                args,
                ..
            } = &op.kind
            {
                if let [ms_arg] = args.as_slice() {
                    if is_u16_mut_slice_ref(table, func.values[*ms_arg].ty) {
                        // Peel Copy/Move/reborrow on `ms_arg` to either `ms0` directly, `SliceView`,
                        // or `BorrowView([Deref, Subslice])`.
                        let mut cur = *ms_arg;
                        let mut local_skips: Vec<ValueId> = Vec::new();
                        let mut found: Option<(ValueId, ValueId, Utf16ReverseRange)> = None;
                        for _ in 0..8 {
                            if let Some(&(vec_ref, _, _)) = mut_slice_to_vec.get(&cur) {
                                found = Some((cur, vec_ref, Utf16ReverseRange::Whole));
                                break;
                            }
                            let Some(cop) = def_of(cur) else { break };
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
                                            if let Some(&(vec_ref, _, _)) =
                                                mut_slice_to_vec.get(src)
                                            {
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
                                    let is_ms0 = |v: ValueId| mut_slice_to_vec.contains_key(&v);
                                    if let Some((ms0, start, ptr_skips)) =
                                        trace_slice_ptr(*ptr, &is_ms0)
                                    {
                                        let &(vec_ref, _, _) = &mut_slice_to_vec[&ms0];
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
                                | OpKind::VtableEq { .. } => break,
                            }
                        }
                        let Some((ms0, vec_ref, range)) = found else {
                            out.illegal_reason = Some("unrecognized &[u16] SliceReverse target");
                            return out;
                        };
                        out.reverse_chains
                            .insert(*ms_arg, Utf16ReverseChain { vec_ref, range });
                        out.as_mut_slice_len_roots.insert(ms0, vec_ref);
                        accounted_uses.insert((*ms_arg, blk, oi));
                        candidate_skips.insert(ms0);
                        reverse_chain_skips.insert(ms0);
                        for iv in local_skips {
                            candidate_skips.insert(iv);
                            reverse_chain_skips.insert(iv);
                            if let Some((ib, io)) = def_site[iv.0 as usize] {
                                if let Some(iop) = op_at(ib, io) {
                                    iop.kind.for_each_use(|child| {
                                        if is_u16_raw_ptr_ty(table, func.values[child].ty)
                                            || is_u16_mut_slice_ref(table, func.values[child].ty)
                                        {
                                            accounted_uses.insert((child, ib, io));
                                        }
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Account for `PtrMetadata(ms0)` uses of `as_mut_slice_len_roots`.
    for (bi, block) in func.blocks.iter().enumerate() {
        let blk = RBlockId(bi as u32);
        for (oi, op) in block.all_ops().enumerate() {
            if let OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v,
                ..
            } = &op.kind
            {
                if out.as_mut_slice_len_roots.contains_key(v) {
                    accounted_uses.insert((*v, blk, oi));
                }
            }
        }
    }

    // Only skip candidate values whose EVERY use is accounted for and never crosses a terminator.
    // Values derived from a mutable `NativeVecAsMutSlice` (`reverse_chain_skips`) MUST be fully
    // consumed inside their reverse chain (never escaping); read-only subslice intermediates with
    // extra uses simply remain unskipped and lower cleanly as JS strings/slots.
    for &v in &candidate_skips {
        let is_rev = reverse_chain_skips.contains(&v);
        if term_used.contains(&v) {
            if is_rev {
                out.illegal_reason =
                    Some("mut u16 slice/raw chain value escapes through terminator");
                return out;
            }
            continue;
        }
        let all_ok = uses[v.0 as usize]
            .iter()
            .all(|&(ub, uo)| accounted_uses.contains(&(v, ub, uo)));
        if all_ok {
            out.skipped_values.insert(v);
        } else if is_rev {
            out.illegal_reason = Some("mut u16 slice/raw chain value has unaccounted use");
            return out;
        }
    }

    // Pass 3: Fail-closed legality audit over all cells, parameters, values, and ops.
    let debug = debug_enabled();
    for (ci, cell) in func.cells.iter().enumerate() {
        if is_u16_mut_slice_ref(table, cell.ty) || is_u16_mut_elem_ref(table, cell.ty) {
            out.illegal_reason = Some("cell holds mut u16 slice or elem ref");
            if debug {
                out.illegal_detail = Some(format!(
                    "cell c{ci} ty={:?}",
                    table.get(table.peeled(cell.ty)).map(|d| &d.kind)
                ));
            }
            return out;
        }
    }
    for (bi, block) in func.blocks.iter().enumerate() {
        for &p in &block.params {
            let pty = func.values[p].ty;
            if is_u16_mut_slice_ref(table, pty) || is_u16_mut_elem_ref(table, pty) {
                out.illegal_reason = Some(if bi == 0 {
                    "param carries mut u16 slice or elem ref"
                } else {
                    "block param carries mut u16 slice or elem ref"
                });
                if debug {
                    let mut incoming = Vec::new();
                    for (pbi, pblk) in func.blocks.iter().enumerate() {
                        pblk.term.for_each_target(|t| {
                            if t.block == RBlockId(bi as u32) {
                                if let Some(pos) = block.params.iter().position(|&q| q == p) {
                                    if let Some(&arg) = t.args.get(pos) {
                                        incoming.push(format!(
                                            "bb{pbi}->v{}={:?}",
                                            arg.0,
                                            def_of(arg).map(|o| &o.kind)
                                        ));
                                    }
                                }
                            }
                        });
                    }
                    out.illegal_detail = Some(format!(
                        "bb{bi} param v{} ty={:?} in=[{}]",
                        p.0,
                        table.get(table.peeled(pty)).map(|d| &d.kind),
                        incoming.join(", ")
                    ));
                }
                return out;
            }
        }
    }

    for block in &func.blocks {
        for (oi, op) in block.all_ops().enumerate() {
            if let Some(res) = op.result {
                if out.skipped_values.contains(&res) {
                    continue;
                }
                let rty = func.values[res].ty;
                if is_u16_mut_slice_ref(table, rty) || is_u16_mut_elem_ref(table, rty) {
                    out.illegal_reason = Some("unskipped mut u16 slice or elem ref op");
                    if debug {
                        out.illegal_detail = Some(format!(
                            "v{} = {:?} (ty={:?})",
                            res.0,
                            op.kind,
                            table.get(table.peeled(rty)).map(|d| &d.kind)
                        ));
                    }
                    return out;
                }
            }
            match &op.kind {
                OpKind::StoreThrough { ptr, .. } => {
                    let pty = func.values[*ptr].ty;
                    if is_u16_raw_ptr_ty(table, pty)
                        || is_u16_mut_slice_ref(table, pty)
                        || is_u16_mut_elem_ref(table, pty)
                    {
                        out.illegal_reason = Some("StoreThrough into u16 slice/element");
                        return out;
                    }
                }
                OpKind::SetField { base, field, .. } => {
                    let bty = func.values[*base].ty;
                    if (is_direct_u16_vec_ty(table, bty)
                        && !crate::analysis::heap::is_vec_len_field(table, interns, bty, *field))
                        || is_u16_slice_ty(table, bty)
                    {
                        out.illegal_reason = Some("SetField on Vec<u16> buffer or [u16]");
                        return out;
                    }
                }
                OpKind::BorrowView {
                    root,
                    path,
                    mutable,
                } => {
                    let root_ty = match root {
                        Root::Value(v) => func.values[*v].ty,
                        Root::Cell(c) => func.cells[*c].ty,
                    };
                    let root_is_u16_carrier = is_utf16_str_slice_carrier(table, root_ty)
                        || is_u16_mut_slice_ref(table, root_ty)
                        || is_u16_raw_elem_ptr_ty(table, root_ty);
                    if root_is_u16_carrier && *mutable {
                        out.illegal_reason = Some("mutable BorrowView of [u16] carrier");
                        return out;
                    }
                    if is_direct_u16_vec_ty(table, root_ty) && !path.is_empty() {
                        // Only `len` field projection on `Vec<u16>` is legal (never `.buf`).
                        let only_len_field = matches!(
                            path.as_slice(),
                            [Proj::Field { field, .. }]
                                if crate::analysis::heap::is_vec_len_field(table, interns, root_ty, *field)
                        );
                        if !only_len_field {
                            out.illegal_reason = Some("non-len BorrowView into Vec<u16>");
                            return out;
                        }
                    }
                    // Also reject if any deeper projection step projects a non-len field of `Vec<u16>`
                    // (e.g. `&(*vec_ref).buf`).
                    let mut cur_ty = root_ty;
                    for step in path {
                        match step {
                            Proj::Deref => {
                                if let Some(p) = table.pointee(cur_ty) {
                                    cur_ty = p;
                                } else {
                                    break;
                                }
                            }
                            Proj::Field { field, ty } => {
                                if is_direct_u16_vec_ty(table, cur_ty)
                                    && !crate::analysis::heap::is_vec_len_field(
                                        table, interns, cur_ty, *field,
                                    )
                                {
                                    out.illegal_reason =
                                        Some("non-len nested BorrowView into Vec<u16>");
                                    return out;
                                }
                                cur_ty = *ty;
                            }
                            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                                if let Some(
                                    TypeKind::Slice(e) | TypeKind::Array { element: e, .. },
                                ) = table.get(table.peeled(cur_ty)).map(|d| &d.kind)
                                {
                                    cur_ty = *e;
                                } else {
                                    break;
                                }
                            }
                            Proj::Subslice { .. } | Proj::Downcast { .. } => {}
                        }
                    }
                }
                OpKind::RawView {
                    root,
                    path,
                    mutable,
                } => {
                    let root_ty = match root {
                        Root::Value(v) => func.values[*v].ty,
                        Root::Cell(c) => func.cells[*c].ty,
                    };
                    if is_u16_mut_slice_ref(table, root_ty)
                        || is_direct_u16_vec_ty(table, root_ty)
                        || is_u16_vec_ref_ty(table, root_ty)
                    {
                        out.illegal_reason = Some("unskipped RawView of mut/[u16] vec");
                        return out;
                    }
                    if is_utf16_str_slice_carrier(table, root_ty) {
                        let allowed_immut = !*mutable
                            && (path.is_empty() || matches!(path.as_slice(), [Proj::Deref]));
                        if !allowed_immut {
                            out.illegal_reason = Some("unsupported RawView of [u16] carrier");
                            return out;
                        }
                    }
                }
                OpKind::Field { base, field, .. } => {
                    let bty = func.values[*base].ty;
                    if is_direct_u16_vec_ty(table, bty)
                        && !crate::analysis::heap::is_vec_len_field(table, interns, bty, *field)
                    {
                        out.illegal_reason = Some("non-len Field access on Vec<u16>");
                        return out;
                    }
                }
                OpKind::Aggregate { .. } => {
                    if let Some(res) = op.result {
                        let rty = func.values[res].ty;
                        if is_direct_u16_vec_ty(table, rty)
                            || is_u16_box_slice_ty(table, rty)
                            || is_u16_rc_slice_ty(table, rty)
                        {
                            out.illegal_reason =
                                Some("raw Aggregate construction of u16 container");
                            return out;
                        }
                    }
                }
                OpKind::Const(tree) => {
                    if let Some(res) = op.result {
                        let rty = func.values[res].ty;
                        if is_direct_u16_vec_ty(table, rty) {
                            // `Vec::<u16>::new()` is const-constructible (empty `ConstTree::Aggregate`).
                            if !matches!(tree, ConstTree::Aggregate(_)) {
                                out.illegal_reason = Some("non-aggregate const Vec<u16>");
                                return out;
                            }
                        } else if is_u16_box_slice_ty(table, rty) || is_u16_rc_slice_ty(table, rty)
                        {
                            out.illegal_reason = Some("const Box/Rc of [u16]");
                            return out;
                        }
                        if is_u16_shared_slice_ref(table, rty)
                            && !is_supported_const_u16_slice(tree)
                        {
                            out.illegal_reason = Some("unsupported const &[u16] tree");
                            return out;
                        }
                    }
                }
                OpKind::Cast { kind, v, from, to } => {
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
                    let touches = is_utf16_str_slice_carrier(table, *from)
                        || is_utf16_str_slice_carrier(table, *to)
                        || is_direct_u16_vec_ty(table, *from)
                        || is_direct_u16_vec_ty(table, *to)
                        || is_u16_raw_ptr_ty(table, *from)
                        || is_u16_raw_ptr_ty(table, *to)
                        || is_u16_mut_slice_ref(table, *from)
                        || is_u16_mut_slice_ref(table, *to)
                        || is_u16_mut_elem_ref(table, *from)
                        || is_u16_mut_elem_ref(table, *to);
                    if touches {
                        let allowed = match kind {
                            CastKind::Subtype | CastKind::PtrToPtr => {
                                is_ro_u16_ptr(*from) && is_ro_u16_ptr(*to)
                            }
                            CastKind::Transmute => {
                                is_ro_u16_ptr(*to)
                                    && (is_ro_u16_ptr(*from) || is_usize_or_u32_ty(table, *from))
                            }
                            CastKind::PointerWithExposedProvenance => {
                                is_u16_raw_elem_ptr_ty(table, *to)
                                    && is_usize_or_u32_ty(table, *from)
                            }
                            // Fail closed on provenance exposure, pointer coercion (e.g. unsizing),
                            // numeric/fn-ptr casts, and trait-object upcasts touching `[u16]`.
                            CastKind::PointerExposeProvenance
                            | CastKind::PointerCoercion
                            | CastKind::IntToInt
                            | CastKind::FloatToInt
                            | CastKind::FloatToFloat
                            | CastKind::IntToFloat
                            | CastKind::FnPtrToPtr
                            | CastKind::DynUpcast { .. } => false,
                        };
                        if !allowed {
                            let _ = v;
                            out.illegal_reason = Some("unsupported Cast on u16 container");
                            if debug {
                                out.illegal_detail = Some(format!(
                                    "Cast({kind:?}, from={:?}, to={:?})",
                                    table.get(table.peeled(*from)).map(|d| &d.kind),
                                    table.get(table.peeled(*to)).map(|d| &d.kind),
                                ));
                            }
                            return out;
                        }
                    }
                }
                OpKind::Binary {
                    op: bin_op,
                    l,
                    r,
                    ty,
                } => {
                    if matches!(
                        bin_op,
                        BinaryOp::Offset
                            | BinaryOp::Eq
                            | BinaryOp::Ne
                            | BinaryOp::Lt
                            | BinaryOp::Le
                            | BinaryOp::Gt
                            | BinaryOp::Ge
                    ) {
                        let touches_slice = is_utf16_str_slice_carrier(table, *ty)
                            || is_utf16_str_slice_carrier(table, func.values[*l].ty)
                            || is_utf16_str_slice_carrier(table, func.values[*r].ty)
                            || is_u16_mut_slice_ref(table, *ty)
                            || is_u16_mut_slice_ref(table, func.values[*l].ty)
                            || is_u16_mut_slice_ref(table, func.values[*r].ty);
                        let touches_elem_ref = matches!(
                            table.get(table.peeled(*ty)).map(|d| &d.kind),
                            Some(TypeKind::Reference { pointee, .. }) if is_u16_ty(table, *pointee)
                        );
                        if touches_slice || touches_elem_ref {
                            out.illegal_reason =
                                Some("pointer arithmetic/comparison on u16 slice/ref");
                            return out;
                        }
                        let touches_raw_elem = is_u16_raw_elem_ptr_ty(table, *ty)
                            || is_u16_raw_elem_ptr_ty(table, func.values[*l].ty)
                            || is_u16_raw_elem_ptr_ty(table, func.values[*r].ty);
                        if touches_raw_elem {
                            if *bin_op == BinaryOp::Offset {
                                // Allowed: pointer arithmetic within a string-backed slice.
                            } else if matches!(bin_op, BinaryOp::Eq | BinaryOp::Ne) {
                                if !is_proven_same_slice_u16_ptr_cmp(
                                    func, table, interns, &def_site, *l, *r,
                                ) {
                                    out.illegal_reason = Some("cross-slice u16 pointer equality");
                                    return out;
                                }
                            } else {
                                out.illegal_reason = Some("ordered comparison on u16 raw pointer");
                                return out;
                            }
                        }
                    }
                }
                OpKind::Intrinsic { name, args, .. } => {
                    let iname = interns.str(*name).unwrap_or("");
                    let touches_ro = args.iter().any(|&a| {
                        let aty = func.values[a].ty;
                        is_utf16_str_slice_carrier(table, aty) || is_u16_raw_elem_ptr_ty(table, aty)
                    }) || op.result.is_some_and(|r| {
                        let rty = func.values[r].ty;
                        is_utf16_str_slice_carrier(table, rty) || is_u16_raw_elem_ptr_ty(table, rty)
                    });
                    let touches_mut_or_vec = args.iter().any(|&a| {
                        let aty = func.values[a].ty;
                        is_u16_mut_slice_ref(table, aty)
                            || is_u16_mut_elem_ref(table, aty)
                            || is_u16_vec_ty(table, aty)
                            || is_u16_vec_ref_ty(table, aty)
                    }) || op.result.is_some_and(|r| {
                        let rty = func.values[r].ty;
                        is_u16_mut_slice_ref(table, rty)
                            || is_u16_mut_elem_ref(table, rty)
                            || is_u16_vec_ty(table, rty)
                    });
                    if touches_mut_or_vec {
                        out.illegal_reason = Some("intrinsic on mut/vec u16 container");
                        if debug {
                            out.illegal_detail = Some(format!("intrinsic {iname}"));
                        }
                        return out;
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
                        out.illegal_reason = Some("unsupported intrinsic on u16 ptr/slice");
                        if debug {
                            out.illegal_detail = Some(format!("intrinsic {iname}"));
                        }
                        return out;
                    }
                }
                OpKind::Host { args, .. } => {
                    if args
                        .iter()
                        .any(|&a| ty_contains_u16_container(table, func.values[a].ty))
                        || op
                            .result
                            .is_some_and(|r| ty_contains_u16_container(table, func.values[r].ty))
                    {
                        out.illegal_reason = Some("Host call crosses u16 container");
                        return out;
                    }
                }
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    if matches!(callee, RCallee::Foreign { .. })
                        && (args
                            .iter()
                            .any(|&a| ty_contains_u16_container(table, func.values[a].ty))
                            || op.result.is_some_and(|r| {
                                ty_contains_u16_container(table, func.values[r].ty)
                            }))
                    {
                        out.illegal_reason = Some("foreign call with u16 container");
                        return out;
                    }
                    if let CallSemantic::Standard(std_op) = semantic {
                        if *std_op == StandardOperation::SliceReverse
                            && args
                                .first()
                                .is_some_and(|&a| is_u16_mut_slice_ref(table, func.values[a].ty))
                        {
                            if block.is_invoke_op(oi)
                                || !args
                                    .first()
                                    .is_some_and(|a| out.reverse_chains.contains_key(a))
                            {
                                out.illegal_reason = Some("unmatched u16 SliceReverse");
                                return out;
                            }
                        } else if is_forbidden_u16_std_op(*std_op, args, op.result, func, table) {
                            out.illegal_reason = Some("forbidden std op on u16 container");
                            return out;
                        }
                    }
                }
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
        }
    }

    out
}

fn is_supported_const_u16_slice(tree: &ConstTree) -> bool {
    match tree {
        ConstTree::Slice(elems) => elems
            .iter()
            .all(|e| matches!(e, ConstTree::Scalar { bytes: 2, .. })),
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
                kind, v: src, from, ..
            } => match kind {
                CastKind::PtrToPtr | CastKind::Transmute | CastKind::Subtype => {
                    if is_usize_or_u32_ty(table, *from) {
                        return Some(U16PtrOrigin::DanglingOrConst);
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
                if is_slice_iter_ty(table, bty) {
                    return trace_iter_container(*base, func, def_site);
                }
                if table
                    .field(bty, *variant, *field)
                    .is_some_and(|f| matches!(f.key, FieldKey::Transparent))
                {
                    cur = *base;
                } else {
                    return None;
                }
            }
            OpKind::Deref(ptr) => {
                // `core::slice::Iter` fields read through a `&mut Iter` field BorrowView/Deref.
                let Some((pb, po)) = def_site.get(ptr.0 as usize).copied().flatten() else {
                    return Some(U16PtrOrigin::Value(*ptr));
                };
                if let Some(pop) = func.blocks[pb].all_ops().nth(po) {
                    if let OpKind::BorrowView { root, path, .. } = &pop.kind {
                        match root {
                            Root::Cell(c) => {
                                if is_slice_iter_ty(table, func.cells[*c].ty) {
                                    return Some(U16PtrOrigin::Cell(*c));
                                }
                            }
                            Root::Value(v) => {
                                let vty = func.values[*v].ty;
                                if is_slice_iter_ty(table, vty)
                                    || (matches!(path.first(), Some(Proj::Deref))
                                        && table
                                            .pointee(vty)
                                            .is_some_and(|p| is_slice_iter_ty(table, p)))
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
            OpKind::Cast { kind, v: src, .. } => {
                if matches!(
                    kind,
                    CastKind::PtrToPtr | CastKind::Transmute | CastKind::Subtype
                ) {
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
                    .field(func.values[*base].ty, *variant, *field)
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

/// Computes the whole-program [`Utf16StrPlan`] right before `host_str_region`.
#[expect(
    clippy::too_many_lines,
    reason = "whole-program reachability walk and legality/profitability check"
)]
pub fn compute_utf16_str_plan<F: Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    repr: &ReprOutcome,
    live: &BTreeSet<JsName>,
    heap: &HeapPlan,
    fat_str: bool,
    opts: &Opts,
) -> Utf16StrPlan {
    let reject = |reason: &str| {
        if debug_enabled() {
            eprintln!("[utf16_str] disabled: {reason}");
        }
        Utf16StrPlan::default()
    };

    let u16_world_ok = heap.ptr_world().map_or(
        !heap.non_rc_raw_alloc_reachable && heap.world2_mode == World2Mode::Off,
        |pw| pw.u16_component_is_pure_world1(),
    );
    if !env_enabled()
        || !opts.is_optimized()
        || fat_str
        || !heap.native_vec_enabled
        || !u16_world_ok
    {
        return reject("preconditions (env/opt/fat_str/native_vec/u16_world)");
    }
    if heap.has_disqualified_vecs() {
        for name in live {
            if let Some(interns) = table.get(name).and_then(|i| i.jir.interns()) {
                for desc in interns.types.iter() {
                    if is_u16_vec_ty(&interns.types, desc.id)
                        && !heap.is_native_vec_ty(&interns.types, desc.id)
                    {
                        return reject("Vec<u16> disqualified from native_vec");
                    }
                }
            }
        }
    }

    // 1. Reject if any export/root signature exposes a `[u16]` container directly.
    let seeds: Vec<JsName> = root_seeds(table, &opts.roots, true)
        .into_iter()
        .filter(|n| live.contains(n))
        .collect();
    if seeds.is_empty() {
        return reject("no live roots");
    }
    for seed in &seeds {
        let Some(item) = table.get(seed) else {
            continue;
        };
        if item.linkage.is_exported() {
            if let (Some(sig), Some(interns)) = (item.jir.fn_signature(), item.jir.interns()) {
                if sig
                    .arguments
                    .iter()
                    .copied()
                    .chain(std::iter::once(sig.result))
                    .any(|ty| ty_contains_u16_container(&interns.types, ty))
                {
                    return reject("exported signature exposes [u16] container");
                }
            }
        }
    }

    // 2. Reject if any live static holds a `[u16]` container (except simple `&[u16]` consts).
    for name in live {
        let Some(item) = table.get(name) else {
            continue;
        };
        if let Some(Body::Static(s)) = item.jir.body() {
            if let Some(interns) = item.jir.interns() {
                if ty_contains_u16_container(&interns.types, s.ty) {
                    return reject("static holds [u16] container");
                }
            }
        }
    }

    // Build vtable map, ItemId -> JsName index (for host closure targets), TypeId -> DropGlue
    // index (for host markers taking ownership of droppable closures/values/futures), and BFS.
    let vtable_map = build_vtable_ref_map(table);
    let mut item_id_to_name: BTreeMap<ItemId, JsName> = BTreeMap::new();
    let mut drop_glue_by_ty: BTreeMap<TypeId, JsName> = BTreeMap::new();
    for name in live {
        if let Some(item) = table.get(name) {
            if let Some(id) = item.jir.body_item_id() {
                item_id_to_name.insert(id, name.clone());
            }
            if let Some(BodySemantic::DropGlue { ty, .. }) = item.jir.semantic() {
                drop_glue_by_ty.entry(ty).or_insert_with(|| name.clone());
                if let Some(interns) = item.jir.interns() {
                    let peeled = interns.types.peeled(ty);
                    drop_glue_by_ty
                        .entry(peeled)
                        .or_insert_with(|| name.clone());
                }
            }
        }
    }
    let mut visited: BTreeSet<JsName> = BTreeSet::new();
    let mut queue: VecDeque<JsName> = VecDeque::new();
    for seed in &seeds {
        if visited.insert(seed.clone()) {
            queue.push_back(seed.clone());
        }
    }

    let mut has_utf16_str_win = false;
    let mut rejected_any = false;
    let mut noop_u16_drops: BTreeSet<JsName> = BTreeSet::new();

    // Walk reachable functions, skipping `repr.bodies` (while following their JS refs) and
    // unconditionally intercepted call edges.
    while let Some(name) = queue.pop_front() {
        let Some(item) = table.get(&name) else {
            continue;
        };
        if let Some(body) = repr.bodies.get(&name) {
            for ident in crate::analysis::reach::native_body_idents(body) {
                if let Some(ln) = live.get(ident.as_str()) {
                    if visited.insert(ln.clone()) {
                        queue.push_back(ln.clone());
                    }
                }
            }
            continue;
        }
        if let (Some(BodySemantic::DropGlue { ty, .. }), Some(interns)) =
            (item.jir.semantic(), item.jir.interns())
        {
            if is_u16_box_slice_ty(&interns.types, ty)
                || is_u16_vec_ty(&interns.types, ty)
                || is_u16_rc_slice_ty(&interns.types, ty)
            {
                noop_u16_drops.insert(name);
                continue;
            }
        }
        if let Some(Body::Static(s)) = item.jir.body() {
            if let Some(interns) = item.jir.interns() {
                let mut enqueue_static = |sym: &str| {
                    if let Some(ln) = live.get(sym) {
                        if visited.insert(ln.clone()) {
                            queue.push_back(ln.clone());
                        }
                    }
                };
                visit_const_globals(&s.init, interns, &mut enqueue_static);
            }
            continue;
        }
        if let Some(Body::Vtable(vt)) = item.jir.body() {
            if let Some(interns) = item.jir.interns() {
                if ty_contains_u16_container(&interns.types, vt.concrete) {
                    return reject("vtable concrete type contains [u16] container");
                }
                if let Some(dg) = &vt.drop_in_place {
                    if let Some(s) = interns.str(dg.link_name) {
                        if let Some(ln) = live.get(s) {
                            if visited.insert(ln.clone()) {
                                queue.push_back(ln.clone());
                            }
                        }
                    }
                }
                for m in &vt.methods {
                    match m {
                        VtableMethod::Method(target) => {
                            if let Some(s) = interns.str(target.link_name) {
                                if let Some(ln) = live.get(s) {
                                    if visited.insert(ln.clone()) {
                                        queue.push_back(ln.clone());
                                    }
                                }
                            }
                        }
                        VtableMethod::TraitVPtr(vptr) => {
                            if let Some(s) = interns.str(*vptr) {
                                if let Some(ln) = live.get(s) {
                                    if visited.insert(ln.clone()) {
                                        queue.push_back(ln.clone());
                                    }
                                }
                            }
                        }
                        VtableMethod::Vacant => {}
                    }
                }
            }
            continue;
        }
        let Some(res) = funcs.get(&name) else {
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
                    .any(|ty| ty_contains_u16_container(&interns.types, ty))
                {
                    return reject("declined function touches [u16] container");
                }
            }
            continue;
        };
        let Some(interns) = item.jir.interns() else {
            continue;
        };
        let func = func_ref.borrow();
        let types = &interns.types;

        // Every reachable `Rc<[u16]>` / `Arc<[u16]>` MUST be committed to `rcfree`.
        for val in &func.values {
            if is_u16_rc_slice_ty(types, val.ty) && !repr.committed_rcfree_types.contains(&val.ty) {
                return reject("Rc<[u16]>/Arc<[u16]> not committed to rcfree");
            }
        }
        for cell in &func.cells {
            if is_u16_rc_slice_ty(types, cell.ty) && !repr.committed_rcfree_types.contains(&cell.ty)
            {
                return reject("Rc<[u16]>/Arc<[u16]> cell not committed to rcfree");
            }
        }

        // Run per-function chain and legality check.
        let chains = analyze_func_utf16_chains(func, types, interns);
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
                rejected_any = true;
            } else {
                return Utf16StrPlan::default();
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
                if let Some(ln) = live.get(r.as_str()) {
                    if visited.insert(ln.clone()) {
                        queue.push_back(ln.clone());
                    }
                }
            }
        }

        // Enqueue non-intercepted direct/foreign call targets, host helpers & closure bodies,
        // assert panic lang fns, global const refs, and drop glues; also detect profitability wins.
        let mut assert_lang_fns: BTreeSet<&'static str> = BTreeSet::new();
        let mut enqueue_str = |sym: &str| {
            if let Some(ln) = live.get(sym) {
                if visited.insert(ln.clone()) {
                    queue.push_back(ln.clone());
                }
            }
        };
        let enqueue_host_callables = |args: &[ValueId], enqueue: &mut dyn FnMut(&str)| {
            for &a in args {
                let raw_ty = func.values[a].ty;
                let peeled_raw = types.peeled(raw_ty);
                let mut ty = peeled_raw;
                if let Some(p) = types.pointee(ty) {
                    ty = types.peeled(p);
                }
                for cand in [raw_ty, peeled_raw, ty] {
                    if let Some(dg) = drop_glue_by_ty.get(&cand) {
                        enqueue(dg.as_str());
                    }
                }
                if let Some(TypeKind::Closure {
                    def,
                    fn_pointer_shim,
                    ..
                }) = types.get(ty).map(|d| &d.kind)
                {
                    let id = ItemId {
                        definition: *def,
                        instantiation: ty.0,
                    };
                    if let Some(ln) = item_id_to_name.get(&id) {
                        enqueue(ln.as_str());
                    }
                    if let Some(shim) = fn_pointer_shim {
                        if let Some(s) = interns.str(shim.link_name) {
                            enqueue(s);
                        }
                    }
                } else if let Some(TypeKind::FnDef { def, instance, .. }) =
                    types.get(ty).map(|d| &d.kind)
                {
                    let id = ItemId {
                        definition: *def,
                        instantiation: ty.0,
                    };
                    if let Some(ln) = item_id_to_name.get(&id) {
                        enqueue(ln.as_str());
                    }
                    if let Some(inst) = instance {
                        if let Some(s) = interns.str(inst.link_name) {
                            enqueue(s);
                        }
                    }
                }
            }
        };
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
                                    enqueue_str(s);
                                }
                            }
                            enqueue_host_callables(args, &mut enqueue_str);
                        }
                        if let CallSemantic::Standard(std_op) = semantic {
                            if matches!(
                                std_op,
                                StandardOperation::StrFromUtf16
                                    | StandardOperation::StrFromUtf16Lossy
                                    | StandardOperation::VecFromEncodeUtf16
                                    | StandardOperation::VecExtendEncodeUtf16
                            ) {
                                has_utf16_str_win = true;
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
                                vty.map_or(heap.native_vec_enabled, |vt| {
                                    heap.is_native_vec_ty(types, vt)
                                })
                            } else {
                                false
                            };
                            if is_utf16_str_intercepted_call(*std_op, args, op.result, func, types)
                                || vec_call_native
                                || (heap.native_string_enabled && std_op.is_native_string())
                                || (heap.has_typed_heap() && std_op.is_typed_heap())
                            {
                                continue;
                            }
                        }
                        match callee {
                            RCallee::Direct { link_name, .. } => {
                                if let Some(s) = interns.str(*link_name) {
                                    enqueue_str(s);
                                }
                            }
                            RCallee::Foreign { symbol, .. } => {
                                if let Some(s) = interns.str(*symbol) {
                                    enqueue_str(s);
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
                            has_utf16_str_win = true;
                        }
                    }
                    OpKind::Drop { glue, .. } => {
                        if let DropGlue::Direct(target) = glue {
                            if let Some(s) = interns.str(target.link_name) {
                                enqueue_str(s);
                            }
                        }
                    }
                    OpKind::Assert { msg, .. } => {
                        assert_lang_fns.insert(crate::lower::js::emit::panic_function(msg));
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
                                        enqueue_str(s);
                                    }
                                }
                            }
                        }
                        if !intr_name.is_some_and(intrinsic_never_uses_fallback) {
                            if let Some(d) = fallback {
                                if let Some(s) = interns.str(d.link_name) {
                                    enqueue_str(s);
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
                                enqueue_str(s);
                            }
                        } else if let Some(TypeKind::Closure {
                            fn_pointer_shim, ..
                        }) = types.get(types.peeled(*from)).map(|d| &d.kind)
                        {
                            if let Some(shim) = fn_pointer_shim {
                                if let Some(s) = interns.str(shim.link_name) {
                                    enqueue_str(s);
                                }
                            } else if matches!(
                                types.get(types.peeled(*to)).map(|d| &d.kind),
                                Some(TypeKind::FnPtr { .. })
                            ) {
                                return reject("closure-to-fnptr coercion without fn_pointer_shim");
                            }
                        }
                        if *kind == CastKind::PointerCoercion {
                            let mut vt_refs: BTreeSet<&str> = BTreeSet::new();
                            collect_unsize_vtables_with(
                                types,
                                *from,
                                *to,
                                &mut |concrete, principal| {
                                    vtable_map.get(&(concrete, principal)).map(|n| n.as_str())
                                },
                                &mut vt_refs,
                                0,
                            );
                            for vt_name in vt_refs {
                                enqueue_str(vt_name);
                            }
                        }
                    }
                    OpKind::Const(tree) => {
                        visit_const_globals(tree, interns, &mut enqueue_str);
                    }
                    OpKind::VtableEq { vtable, .. } => {
                        if let Some(s) = interns.str(*vtable) {
                            enqueue_str(s);
                        }
                    }
                    OpKind::Host { payload, args } => {
                        for (_, helper) in payload.helpers() {
                            if let Some(s) = interns.str(helper.link_name) {
                                enqueue_str(s);
                            }
                        }
                        enqueue_host_callables(args, &mut enqueue_str);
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
            for ln in live {
                if assert_lang_fns
                    .iter()
                    .any(|&lang_fn| crate::lower::js::emit::names_lang_fn(ln.as_str(), lang_fn))
                    && visited.insert(ln.clone())
                {
                    queue.push_back(ln.clone());
                }
            }
        }
    }

    if rejected_any {
        return Utf16StrPlan::default();
    }
    if !has_utf16_str_win {
        return reject("no UTF-16 text bridge or U16 map key profitability signal");
    }
    if debug_enabled() {
        eprintln!(
            "[utf16_str] ENABLED! (reachable={} items, noop_u16_drops={})",
            visited.len(),
            noop_u16_drops.len()
        );
    }
    Utf16StrPlan {
        enabled: true,
        reachable: visited,
        noop_u16_drops,
    }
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
            {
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

/// Checks whether `func` is a pure single-parameter `fn(JsValue) -> Vec<u16, Global>` loop that
/// reads `0..text.length` via `#[js(get = "length")]` and `#[js(method = "charCodeAt")]` on the
/// exact same parameter and pushes every code unit in order into a fresh `Vec<u16, Global>`.
///
/// Under active `Utf16StrPlan`, for any JS `string` `s` with `s.length <= 1_073_741_823` (the
/// `isize::MAX / 2` capacity cap for `Vec<u16>` on 32-bit targets), `{ buf: s, len: s.length }`
/// is bit-for-bit identical (including lone surrogates) to pushing `s.charCodeAt(i)` for
/// `i = 0..s.length`. Non-string host values fall through to the unmodified Rust loop.
#[expect(
    clippy::too_many_lines,
    reason = "fail-closed SSA verification of host-string code-unit collection loops"
)]
pub fn is_host_string_code_units_collect(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
) -> bool {
    use crate::descriptor::{Descriptor, JsOp, ReturnKind};
    use mires_jir_ssa::repr::RTerm;
    use mires_object::jir::semantic::HostPayload;
    use mires_object::jir::types::BoundaryKind;

    if func.blocks.is_empty()
        || func.blocks[RBlockId(0)].params.len() != 1
        || func.sig.arguments.len() != 1
        || !is_u16_vec_ty(table, func.sig.result)
    {
        return false;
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
        return false;
    }

    // Index defining sites for SSA values.
    let mut def_site: Vec<Option<(RBlockId, usize)>> = vec![None; func.values.len()];
    for (bi, block) in func.blocks.iter().enumerate() {
        let blk = RBlockId(bi as u32);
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

    #[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
    enum LocalSlotRoot {
        Cell(CellId),
        Value(ValueId),
    }

    // Resolves a pointer to `(LocalSlotRoot, field_path)` when it borrows a local cell or local
    // SSA value (never `p0`). Stops at the outermost mutated container (`ValueId` or `CellId`).
    let resolve_local_slot = |mut ptr: ValueId| -> Option<(LocalSlotRoot, Vec<u32>)> {
        let mut fields_rev = Vec::new();
        for _ in 0..12 {
            let Some((b, o)) = def_site.get(ptr.0 as usize).copied().flatten() else {
                if ptr == p0 {
                    return None;
                }
                fields_rev.reverse();
                return Some((LocalSlotRoot::Value(ptr), fields_rev));
            };
            let op = func.blocks[b].all_ops().nth(o)?;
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
    };

    // Unified backward path-sensitive value tracer: checks whether `v` (followed by optional
    // nested field projections `fields_rev`, deepest last) unconditionally evaluates to a value
    // matching `pred` (never crossing any slot in `mutated_slots`).
    #[expect(
        clippy::too_many_arguments,
        reason = "path-sensitive backward alias tracer over SSA graphs"
    )]
    fn traces_to(
        v: ValueId,
        fields_rev: &[u32],
        pred: &dyn Fn(ValueId) -> bool,
        func: &Func,
        def_site: &[Option<(RBlockId, usize)>],
        param_incoming: &BTreeMap<ValueId, Vec<(RBlockId, ValueId)>>,
        cell_stores: &BTreeMap<CellId, Vec<ValueId>>,
        mut_borrowed_cells: &BTreeSet<CellId>,
        mutated_slots: &BTreeSet<(LocalSlotRoot, Vec<u32>)>,
        visiting: &mut BTreeSet<(ValueId, Vec<u32>)>,
        depth: u32,
    ) -> bool {
        if depth >= 32 {
            return false;
        }
        if fields_rev.is_empty() && pred(v) {
            return true;
        }
        // Reject if this `(Value(v), fields)` is overwritten inside a loop.
        let mut fwd_path = fields_rev.to_vec();
        fwd_path.reverse();
        if mutated_slots.iter().any(|(sr, sp)| {
            *sr == LocalSlotRoot::Value(v) && (sp == &fwd_path || fwd_path.starts_with(sp))
        }) {
            return false;
        }
        let key = (v, fields_rev.to_vec());
        if !visiting.insert(key.clone()) {
            return false;
        }
        let ok = match def_site.get(v.0 as usize).copied().flatten() {
            None => {
                if let Some(edges) = param_incoming.get(&v) {
                    !edges.is_empty()
                        && edges.iter().any(|&(_, a)| a != v)
                        && edges.iter().all(|&(_, a)| {
                            a == v
                                || traces_to(
                                    a,
                                    fields_rev,
                                    pred,
                                    func,
                                    def_site,
                                    param_incoming,
                                    cell_stores,
                                    mut_borrowed_cells,
                                    mutated_slots,
                                    visiting,
                                    depth + 1,
                                )
                        })
                } else {
                    false
                }
            }
            Some((blk, oi)) => {
                let op = func.blocks[blk].all_ops().nth(oi).unwrap();
                match &op.kind {
                    OpKind::Copy(s) | OpKind::Move(s) | OpKind::Cast { v: s, .. } => traces_to(
                        *s,
                        fields_rev,
                        pred,
                        func,
                        def_site,
                        param_incoming,
                        cell_stores,
                        mut_borrowed_cells,
                        mutated_slots,
                        visiting,
                        depth + 1,
                    ),
                    OpKind::Deref(ptr) => traces_to(
                        *ptr,
                        fields_rev,
                        pred,
                        func,
                        def_site,
                        param_incoming,
                        cell_stores,
                        mut_borrowed_cells,
                        mutated_slots,
                        visiting,
                        depth + 1,
                    ),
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
                            traces_to(
                                *base,
                                &next,
                                pred,
                                func,
                                def_site,
                                param_incoming,
                                cell_stores,
                                mut_borrowed_cells,
                                mutated_slots,
                                visiting,
                                depth + 1,
                            )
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
                                traces_to(
                                    fv,
                                    rest,
                                    pred,
                                    func,
                                    def_site,
                                    param_incoming,
                                    cell_stores,
                                    mut_borrowed_cells,
                                    mutated_slots,
                                    visiting,
                                    depth + 1,
                                )
                            })
                        } else {
                            false
                        }
                    }
                    OpKind::CellLoad(c) => {
                        !mut_borrowed_cells.contains(c)
                            && cell_stores.get(c).is_some_and(|vals| {
                                !vals.is_empty()
                                    && vals.iter().all(|&sv| {
                                        traces_to(
                                            sv,
                                            fields_rev,
                                            pred,
                                            func,
                                            def_site,
                                            param_incoming,
                                            cell_stores,
                                            mut_borrowed_cells,
                                            mutated_slots,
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
                                Root::Value(s) => traces_to(
                                    *s,
                                    &next,
                                    pred,
                                    func,
                                    def_site,
                                    param_incoming,
                                    cell_stores,
                                    mut_borrowed_cells,
                                    mutated_slots,
                                    visiting,
                                    depth + 1,
                                ),
                                Root::Cell(c) => {
                                    !mut_borrowed_cells.contains(c)
                                        && cell_stores.get(c).is_some_and(|vals| {
                                            !vals.is_empty()
                                                && vals.iter().all(|&sv| {
                                                    traces_to(
                                                        sv,
                                                        &next,
                                                        pred,
                                                        func,
                                                        def_site,
                                                        param_incoming,
                                                        cell_stores,
                                                        mut_borrowed_cells,
                                                        mutated_slots,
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
                    | OpKind::VtableEq { .. } => false,
                }
            }
        };
        visiting.remove(&key);
        ok
    }

    let decode_extern = |payload: &HostPayload| -> Option<Descriptor> {
        let HostPayload::Extern(bytes_id) = payload else {
            return None;
        };
        let bytes = interns.bytes(*bytes_id)?;
        let text = std::str::from_utf8(bytes).ok()?;
        Descriptor::decode(text).ok()
    };

    // Pass 1: Collect all `StoreThrough` ops first so `mutated_slots` is known for alias tracing.
    let mut local_stores: Vec<(RBlockId, ValueId, ValueId, LocalSlotRoot, Vec<u32>)> = Vec::new();
    let mut mutated_slots: BTreeSet<(LocalSlotRoot, Vec<u32>)> = BTreeSet::new();
    for (bi, block) in func.blocks.iter().enumerate() {
        let blk = RBlockId(bi as u32);
        for op in block.all_ops() {
            if let OpKind::StoreThrough { ptr, v } = &op.kind {
                let Some((root, path)) = resolve_local_slot(*ptr) else {
                    return false;
                };
                mutated_slots.insert((root, path.clone()));
                local_stores.push((blk, *ptr, *v, root, path));
            }
        }
    }

    let value_traces_to = |v: ValueId, pred: &dyn Fn(ValueId) -> bool| -> bool {
        let mut visiting = BTreeSet::new();
        traces_to(
            v,
            &[],
            pred,
            func,
            &def_site,
            &param_incoming,
            &cell_stores,
            &mut_borrowed_cells,
            &mutated_slots,
            &mut visiting,
            0,
        )
    };
    let is_p0 = |v: ValueId| value_traces_to(v, &|x| x == p0);

    // Pass 2: Audit every op in `func`, locating the single `length`, `charCodeAt`, `Vec` init,
    // and `NativeVecPush`.
    let mut len_call: Option<(RBlockId, ValueId)> = None;
    let mut char_call: Option<(RBlockId, ValueId, ValueId)> = None; // (bb, idx_arg, res)
    let mut vec_init: Option<(RBlockId, ValueId)> = None;
    let mut push_call: Option<(RBlockId, ValueId, ValueId)> = None; // (bb, vec_ref, val_arg)

    for (bi, block) in func.blocks.iter().enumerate() {
        let blk = RBlockId(bi as u32);
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Host { payload, args } => {
                    let Some(desc) = decode_extern(payload) else {
                        return false;
                    };
                    if matches!(desc.op, JsOp::Get { .. })
                        && desc.return_kind() == ReturnKind::Plain
                        && !desc.is_variadic()
                        && desc.acts_on_argument()
                        && desc.segments() == ["length"]
                        && args.len() == 1
                        && is_p0(args[0])
                    {
                        let Some(res) = op.result else {
                            return false;
                        };
                        if len_call.is_some() {
                            return false;
                        }
                        len_call = Some((blk, res));
                    } else if matches!(desc.op, JsOp::Method { .. })
                        && desc.return_kind() == ReturnKind::Plain
                        && !desc.is_variadic()
                        && desc.acts_on_argument()
                        && desc.segments() == ["charCodeAt"]
                        && args.len() == 2
                        && is_p0(args[0])
                    {
                        let Some(res) = op.result else {
                            return false;
                        };
                        if !is_u16_ty(table, func.values[res].ty) || char_call.is_some() {
                            return false;
                        }
                        char_call = Some((blk, args[1], res));
                    } else {
                        return false;
                    }
                }
                OpKind::Call { semantic, args, .. } => match semantic {
                    CallSemantic::Host(payload) => {
                        let Some(desc) = decode_extern(payload) else {
                            return false;
                        };
                        if matches!(desc.op, JsOp::Get { .. })
                            && desc.return_kind() == ReturnKind::Plain
                            && !desc.is_variadic()
                            && desc.acts_on_argument()
                            && desc.segments() == ["length"]
                            && args.len() == 1
                            && is_p0(args[0])
                        {
                            let Some(res) = op.result else {
                                return false;
                            };
                            if len_call.is_some() {
                                return false;
                            }
                            len_call = Some((blk, res));
                        } else if matches!(desc.op, JsOp::Method { .. })
                            && desc.return_kind() == ReturnKind::Plain
                            && !desc.is_variadic()
                            && desc.acts_on_argument()
                            && desc.segments() == ["charCodeAt"]
                            && args.len() == 2
                            && is_p0(args[0])
                        {
                            let Some(res) = op.result else {
                                return false;
                            };
                            if !is_u16_ty(table, func.values[res].ty) || char_call.is_some() {
                                return false;
                            }
                            char_call = Some((blk, args[1], res));
                        } else {
                            return false;
                        }
                    }
                    CallSemantic::Standard(std_op) => {
                        if matches!(
                            std_op,
                            StandardOperation::NativeVecNew
                                | StandardOperation::NativeVecWithCapacity
                        ) {
                            let Some(res) = op.result else {
                                return false;
                            };
                            if !is_u16_vec_ty(table, func.values[res].ty) || vec_init.is_some() {
                                return false;
                            }
                            vec_init = Some((blk, res));
                        } else if matches!(
                            std_op,
                            StandardOperation::NativeVecReserve
                                | StandardOperation::NativeVecReserveExact
                                | StandardOperation::NativeVecTryReserve
                                | StandardOperation::NativeVecTryReserveExact
                                | StandardOperation::VecLen
                                | StandardOperation::VecIsEmpty
                        ) {
                            if !args
                                .first()
                                .is_some_and(|&a| is_u16_vec_ref_ty(table, func.values[a].ty))
                            {
                                return false;
                            }
                        } else if *std_op == StandardOperation::NativeVecPush {
                            let [v_ref, elem] = args.as_slice() else {
                                return false;
                            };
                            if !is_u16_mut_vec_ref_ty(table, func.values[*v_ref].ty)
                                || push_call.is_some()
                            {
                                return false;
                            }
                            push_call = Some((blk, *v_ref, *elem));
                        } else {
                            return false;
                        }
                    }
                    CallSemantic::Ordinary
                    | CallSemantic::GlobalAllocator
                    | CallSemantic::RawParts => return false,
                },
                OpKind::Intrinsic { name, .. } => {
                    if !matches!(
                        interns.str(*name),
                        Some(
                            "unchecked_add"
                                | "unchecked_sub"
                                | "assume"
                                | "likely"
                                | "unlikely"
                                | "black_box"
                        )
                    ) {
                        return false;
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
                | OpKind::NativeMap(_) => return false,
                OpKind::Drop { glue, .. } => {
                    if !matches!(glue, DropGlue::None) {
                        return false;
                    }
                }
                OpKind::Const(tree) => {
                    if matches!(tree, ConstTree::Aggregate(_)) {
                        if let Some(res) = op.result {
                            if is_direct_u16_vec_ty(table, func.values[res].ty) {
                                if vec_init.is_some() {
                                    return false;
                                }
                                vec_init = Some((blk, res));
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
    ) = (len_call, char_call, vec_init, push_call)
    else {
        return false;
    };

    let peel_cm = |mut v: ValueId| -> ValueId {
        for _ in 0..8 {
            let Some((b, o)) = def_site[v.0 as usize] else {
                break;
            };
            if let OpKind::Copy(s) | OpKind::Move(s) =
                &func.blocks[b].all_ops().nth(o).unwrap().kind
            {
                v = *s;
            } else {
                break;
            }
        }
        v
    };

    // Pushed element must be the exact `charCodeAt` result, and receiver must alias `vec_init_val`.
    if peel_cm(push_elem) != ch_val || !value_traces_to(push_vec_ref, &|x| x == vec_init_val) {
        return false;
    }

    // No `StoreThrough` may overwrite `vec_init_val` directly.
    for &(_, _, _, root, _) in &local_stores {
        if root == LocalSlotRoot::Value(vec_init_val) {
            return false;
        }
    }

    let is_const_u = |v: ValueId, expected: u128| -> bool {
        let v = peel_cm(v);
        let Some((b, o)) = def_site[v.0 as usize] else {
            return false;
        };
        matches!(
            &func.blocks[b].all_ops().nth(o).unwrap().kind,
            OpKind::Const(ConstTree::Scalar { bits, .. }) if *bits == expected
        )
    };
    let is_val_plus_one = |v: ValueId, base_idx: ValueId| -> bool {
        let v = peel_cm(v);
        let Some((b, o)) = def_site[v.0 as usize] else {
            return false;
        };
        if let OpKind::Binary {
            op: BinaryOp::Add | BinaryOp::AddUnchecked,
            l,
            r,
            ..
        } = &func.blocks[b].all_ops().nth(o).unwrap().kind
        {
            (peel_cm(*l) == base_idx && is_const_u(*r, 1))
                || (peel_cm(*r) == base_idx && is_const_u(*l, 1))
        } else if let OpKind::Intrinsic { name, args, .. } =
            &func.blocks[b].all_ops().nth(o).unwrap().kind
        {
            interns.str(*name) == Some("unchecked_add")
                && args.len() == 2
                && ((peel_cm(args[0]) == base_idx && is_const_u(args[1], 1))
                    || (peel_cm(args[1]) == base_idx && is_const_u(args[0], 1)))
        } else {
            false
        }
    };

    // Follow a straight-line chain of unconditional `Goto`s from `start` until reaching a
    // non-`Goto` block or `stop_at`, returning all blocks visited in order.
    let follow_goto_chain = |start: RBlockId, stop_at: Option<RBlockId>| -> Option<Vec<RBlockId>> {
        let mut chain = Vec::new();
        let mut cur = start;
        for _ in 0..24 {
            if chain.contains(&cur) {
                return None;
            }
            chain.push(cur);
            match &func.blocks[cur].term {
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
    };

    // Determine loop header `hdr_bb` and verify `0..len` induction:
    // - Case A: SSA block parameter `idx_val` on `hdr_bb`, entering at `0` and looping back at `idx + 1`.
    // - Case B: Local slot (`Range.start`) read in `hdr_bb` via `Deref(ptr)` / `CellLoad`,
    //   initialized to `0`, and incremented `+ 1` by the unique `StoreThrough` on the body chain.
    let idx_val = peel_cm(idx_arg);
    let (hdr_bb, back_edge_check_param, slot_init_root): (
        RBlockId,
        Option<usize>,
        Option<LocalSlotRoot>,
    ) = if let Some((hdr_bb, idx_pos)) = func.blocks.iter().enumerate().find_map(|(bi, b)| {
        b.params
            .iter()
            .position(|&p| p == idx_val)
            .map(|pos| (RBlockId(bi as u32), pos))
    }) {
        if !local_stores.is_empty() || hdr_bb == RBlockId(0) || len_bb == hdr_bb {
            return false;
        }
        let Some(edges) = param_incoming.get(&idx_val) else {
            return false;
        };
        let mut saw_zero = false;
        let mut saw_step = false;
        for &(_, arg) in edges {
            if is_const_u(arg, 0) {
                saw_zero = true;
            } else if is_val_plus_one(arg, idx_val) {
                saw_step = true;
            } else {
                return false;
            }
        }
        if !saw_zero || !saw_step {
            return false;
        }
        (hdr_bb, Some(idx_pos), None)
    } else {
        let Some((idx_bb, idx_oi)) = def_site[idx_val.0 as usize] else {
            return false;
        };
        let idx_slot = if let OpKind::Deref(p) =
            &func.blocks[idx_bb].all_ops().nth(idx_oi).unwrap().kind
        {
            resolve_local_slot(*p)
        } else if let OpKind::CellLoad(c) = &func.blocks[idx_bb].all_ops().nth(idx_oi).unwrap().kind
        {
            Some((LocalSlotRoot::Cell(*c), Vec::new()))
        } else {
            None
        };
        let Some((idx_root, idx_path)) = idx_slot else {
            return false;
        };
        // Initial value at `(idx_root, idx_path)` (ignoring the loop's own self-mutation) must be `0`.
        let mut fields_rev = idx_path.clone();
        fields_rev.reverse();
        let empty_mut = BTreeSet::new();
        let mut visiting = BTreeSet::new();
        let init_is_zero = match idx_root {
            LocalSlotRoot::Value(rv) => traces_to(
                rv,
                &fields_rev,
                &|x| is_const_u(x, 0),
                func,
                &def_site,
                &param_incoming,
                &cell_stores,
                &mut_borrowed_cells,
                &empty_mut,
                &mut visiting,
                0,
            ),
            LocalSlotRoot::Cell(c) => cell_stores.get(&c).is_some_and(|vals| {
                vals.len() == 1
                    && traces_to(
                        vals[0],
                        &fields_rev,
                        &|x| is_const_u(x, 0),
                        func,
                        &def_site,
                        &param_incoming,
                        &cell_stores,
                        &mut_borrowed_cells,
                        &empty_mut,
                        &mut visiting,
                        0,
                    )
            }),
        };
        if !init_is_zero || idx_bb == RBlockId(0) || len_bb == idx_bb {
            return false;
        }
        // There must be EXACTLY ONE `StoreThrough` in the whole function, writing `idx_val + 1`
        // back to `(idx_root, idx_path)`.
        if local_stores.len() != 1 {
            return false;
        }
        let &(_, _, sval, sroot, ref spath) = &local_stores[0];
        if sroot != idx_root || spath != &idx_path || !is_val_plus_one(sval, idx_val) {
            return false;
        }
        (idx_bb, None, Some(idx_root))
    };

    // Entry block `RBlockId(0)` must reach `hdr_bb` via a single straight-line `Goto` chain
    // containing both `len_bb` and `vec_bb` (and any loop-counter initialization) with no early
    // branches or returns.
    let Some(entry_chain) = follow_goto_chain(RBlockId(0), Some(hdr_bb)) else {
        return false;
    };
    if !entry_chain.contains(&len_bb) || !entry_chain.contains(&vec_bb) {
        return false;
    }
    if let Some(idx_pos) = back_edge_check_param {
        let entry_tail = *entry_chain.last().unwrap();
        let RTerm::Goto(t) = &func.blocks[entry_tail].term else {
            return false;
        };
        if t.block != hdr_bb || !t.args.get(idx_pos).is_some_and(|&a| is_const_u(a, 0)) {
            return false;
        }
    }
    if let Some(idx_root) = slot_init_root {
        let init_in_entry = match idx_root {
            LocalSlotRoot::Value(rv) => {
                def_site[rv.0 as usize].is_some_and(|(def_bb, _)| entry_chain.contains(&def_bb))
            }
            LocalSlotRoot::Cell(c) => entry_chain.iter().any(|&bb| {
                func.blocks[bb]
                    .all_ops()
                    .any(|op| matches!(op.kind, OpKind::CellStore { cell, .. } if cell == c))
            }),
        };
        if !init_in_entry {
            return false;
        }
    }

    // Follow straight-line `Goto`s from `hdr_bb` to its `Switch` block.
    let Some(hdr_chain) = follow_goto_chain(hdr_bb, None) else {
        return false;
    };
    let switch_bb = *hdr_chain.last().unwrap();
    let RTerm::Switch {
        scrut,
        cases,
        default,
        ..
    } = &func.blocks[switch_bb].term
    else {
        return false;
    };
    let scrut_v = peel_cm(*scrut);
    let Some((sb, so)) = def_site[scrut_v.0 as usize] else {
        return false;
    };
    if !hdr_chain.contains(&sb) {
        return false;
    }
    let is_len = |v: ValueId| value_traces_to(v, &|x| x == len_val);
    let is_lt_len = if let OpKind::Binary {
        op: BinaryOp::Lt,
        l,
        r,
        ..
    } = &func.blocks[sb].all_ops().nth(so).unwrap().kind
    {
        peel_cm(*l) == idx_val && is_len(*r)
    } else if let OpKind::Binary {
        op: BinaryOp::Gt,
        l,
        r,
        ..
    } = &func.blocks[sb].all_ops().nth(so).unwrap().kind
    {
        is_len(*l) && peel_cm(*r) == idx_val
    } else {
        false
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
    let Some(body_chain) = follow_goto_chain(true_bb, Some(hdr_bb)) else {
        return false;
    };
    let Some(char_pos) = body_chain.iter().position(|&b| b == char_bb) else {
        return false;
    };
    let Some(push_pos) = body_chain.iter().position(|&b| b == push_bb) else {
        return false;
    };
    if char_pos > push_pos || body_chain.contains(&len_bb) {
        return false;
    }
    if let Some(&(_, _, _, _, _)) = local_stores.first() {
        let store_bb = local_stores[0].0;
        if !body_chain.contains(&store_bb) {
            return false;
        }
    }
    if let Some(idx_pos) = back_edge_check_param {
        let latch_bb = *body_chain.last().unwrap();
        let RTerm::Goto(t) = &func.blocks[latch_bb].term else {
            return false;
        };
        if t.block != hdr_bb
            || !t
                .args
                .get(idx_pos)
                .is_some_and(|&a| is_val_plus_one(a, idx_val))
        {
            return false;
        }
    }

    // False branch must form a straight-line chain to `Return(vec_init_val)` with zero side effects.
    let Some(exit_chain) = follow_goto_chain(false_bb, None) else {
        return false;
    };
    for &ebb in &exit_chain {
        if func.blocks[ebb].all_ops().any(|op| {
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
        &func.blocks[exit_bb].term,
        RTerm::Return(Some(v)) if value_traces_to(*v, &|x| x == vec_init_val)
    ) {
        return false;
    }

    // Verify all four CFG regions are pairwise disjoint and account for EVERY block and
    // terminator reachable from `RBlockId(0)` (fail closed on any extra switch/invoke/throw/return).
    let mut allowed_blocks = BTreeSet::new();
    for &bb in entry_chain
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
        let Some(block) = func.blocks.get(bb) else {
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
                if bb != switch_bb {
                    return false;
                }
                for case in cases {
                    worklist.push(case.target.block);
                }
                worklist.push(default.block);
            }
            RTerm::Return(Some(v)) => {
                if bb != exit_bb || !value_traces_to(*v, &|x| x == vec_init_val) {
                    return false;
                }
            }
            RTerm::Return(None) | RTerm::Unreachable | RTerm::Throw(_) | RTerm::Invoke { .. } => {
                return false
            }
        }
    }
    reachable == allowed_blocks
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::descriptor::{Descriptor, JsOp, MemberRoot, ReturnKind, PREFIX};
    use mires_jir_ssa::repr::{BlockTarget, FuncBuilder, RTerm, SwitchCase};
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{
        AbiSignature, DefinitionId, DirectItemRef, HostPayload, Signature,
    };
    use mires_object::jir::types::{
        AdtMeta, BoundaryKind, IntFacts, JsFacts, LayoutFacts, PointerForm, TypeDescriptor,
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
                int,
                is_indirect: indirect,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                unsized_tail: None,
                enum_repr: None,
                pointer_form,
                byte_element: false,
                fields: Vec::new(),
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
            OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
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

        let mut js_d = mk_desc(
            js_val_ty,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: s_jsval,
                    fields: Vec::new(),
                },
                meta: AdtMeta::default(),
            },
            4,
            false,
            None,
        );
        js_d.adt_meta_mut().unwrap().boundary_kind = BoundaryKind::HostAny;
        interns.types.insert(js_d);

        let mut vec_d = mk_desc(
            vec_u16_ty,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 2,
                },
                args: vec![u16_ty],
                kind: AdtKind::Struct {
                    name: s_vec,
                    fields: Vec::new(),
                },
                meta: AdtMeta::default(),
            },
            12,
            true,
            None,
        );
        let vm = vec_d.adt_meta_mut().unwrap();
        vm.candidate = RepresentationCandidate::Vec;
        vm.abi = NominalAbi::Rust;
        vm.allocator = AllocatorIdentity::Global;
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
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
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
            OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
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

        let mut js_d = mk_desc(
            js_val_ty,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: s_jsval,
                    fields: Vec::new(),
                },
                meta: AdtMeta::default(),
            },
            4,
            false,
            None,
        );
        js_d.adt_meta_mut().unwrap().boundary_kind = BoundaryKind::HostAny;
        interns.types.insert(js_d);

        let mut vec_d = mk_desc(
            vec_u16_ty,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 2,
                },
                args: vec![u16_ty],
                kind: AdtKind::Struct {
                    name: s_vec,
                    fields: Vec::new(),
                },
                meta: AdtMeta::default(),
            },
            12,
            true,
            None,
        );
        let vm = vec_d.adt_meta_mut().unwrap();
        vm.candidate = RepresentationCandidate::Vec;
        vm.abi = NominalAbi::Rust;
        vm.allocator = AllocatorIdentity::Global;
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
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
            usize_ty,
            o0,
        );
        let five = fb.op(
            bb0,
            OpKind::Const(ConstTree::Scalar { bits: 5, bytes: 4 }),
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
            OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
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

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "synthetic whole-program fixture testing host-owned closure drop glue reachability"
    )]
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

        let heap = HeapPlan {
            native_vec_enabled: true,
            native_string_enabled: true,
            non_rc_raw_alloc_reachable: false,
            ..HeapPlan::default()
        };
        let opts = Opts {
            optimizer: crate::opts::OptimizerConfig::on(),
            ..Opts::default()
        };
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
}
