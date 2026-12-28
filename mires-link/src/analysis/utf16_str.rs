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
        for f in desc.aggregate_fields() {
            stack.push(f.ty);
        }
    }
    false
}

/// Classification of every [`StandardOperation`] with respect to `Utf16StrPlan`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Utf16StdOpClass {
    /// Unconditionally intercepted at the call site under `Utf16StrPlan`.
    InterceptAlways,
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
        | S::StrFromUtf16
        | S::StrFromUtf16Lossy
        | S::VecFromEncodeUtf16
        | S::VecExtendEncodeUtf16 => C::InterceptAlways,
        S::SliceReverse => C::InterceptArg0MutSlice,
        S::SliceToVec => C::InterceptArg0SharedSlice,
        S::VecTruncate
        | S::VecClear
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
        S::VecIndex | S::VecDrop | S::VecReserveExact | S::VecShrinkToFit => C::Other,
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
        S::StrEncodeUtf16 | S::EncodeUtf16Next | S::EncodeUtf16SizeHint => C::Other,
        S::EncodeUtf16Count => C::Other,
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
        | S::RcPtrEq => C::Other,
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
) -> bool {
    use Utf16StdOpClass as C;
    let first_arg_ty = args.first().map(|&a| func.values[a].ty);
    let res_ty = result.map(|r| func.values[r].ty);
    match classify_utf16_std_op(op) {
        C::InterceptAlways => true,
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
        C::ForbidArg0VecRef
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
        | C::InterceptArg0MutSlice
        | C::InterceptArg0SharedSlice
        | C::InterceptArg0VecRef
        | C::InterceptVecExtendFromVec
        | C::InterceptResRcSlice
        | C::InterceptArg0PointeeRcSlice
        | C::InterceptResVec
        | C::InterceptArg0Vec
        | C::Other => false,
    }
}

/// Stateful per-function chain recognizer and fail-closed legality auditor for [`Utf16StrPlan`].
struct Utf16FuncChainAnalyzer<'a> {
    func: &'a Func,
    table: &'a TypeTable,
    interns: &'a Interns,
    def_site: Vec<Option<(RBlockId, usize)>>,
    uses: Vec<Vec<(RBlockId, usize)>>,
    term_used: BTreeSet<ValueId>,
    mut_slice_to_vec: BTreeMap<ValueId, (ValueId, RBlockId, usize)>,
    candidate_skips: BTreeSet<ValueId>,
    reverse_chain_skips: BTreeSet<ValueId>,
    accounted_uses: BTreeSet<(ValueId, RBlockId, usize)>,
    out: Utf16FuncChains,
    debug: bool,
}

impl<'a> Utf16FuncChainAnalyzer<'a> {
    fn new(func: &'a Func, table: &'a TypeTable, interns: &'a Interns) -> Self {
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
        Self {
            func,
            table,
            interns,
            def_site,
            uses,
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
                        if is_u16_mut_vec_ref_ty(self.table, self.func.values[*vec_ref].ty) {
                            self.mut_slice_to_vec.insert(res, (*vec_ref, blk, oi));
                        }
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

    fn audit_borrow_view(&mut self, root: Root, path: &[Proj], mutable: bool) -> bool {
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

    fn audit_raw_view(&mut self, root: Root, path: &[Proj], mutable: bool) -> bool {
        let root_ty = match root {
            Root::Value(v) => self.func.values[v].ty,
            Root::Cell(c) => self.func.cells[c].ty,
        };
        if is_u16_mut_slice_ref(self.table, root_ty)
            || is_direct_u16_vec_ty(self.table, root_ty)
            || is_u16_vec_ref_ty(self.table, root_ty)
        {
            return self.fail("unskipped RawView of mut/[u16] vec");
        }
        if is_utf16_str_slice_carrier(self.table, root_ty) {
            let allowed_immut = !mutable && (path.is_empty() || matches!(path, [Proj::Deref]));
            if !allowed_immut {
                return self.fail("unsupported RawView of [u16] carrier");
            }
        }
        true
    }

    fn audit_cast(&mut self, kind: CastKind, from: TypeId, to: TypeId) -> bool {
        let table = self.table;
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
            CastKind::Subtype | CastKind::PtrToPtr => is_ro_u16_ptr(from) && is_ro_u16_ptr(to),
            CastKind::Transmute => {
                is_ro_u16_ptr(to) && (is_ro_u16_ptr(from) || is_usize_or_u32_ty(table, from))
            }
            CastKind::PointerWithExposedProvenance => {
                is_u16_raw_elem_ptr_ty(table, to) && is_usize_or_u32_ty(table, from)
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

    fn audit_call(
        &mut self,
        is_invoke: bool,
        op: &mires_jir_ssa::repr::Op,
        callee: &RCallee,
        args: &[ValueId],
        semantic: &CallSemantic,
    ) -> bool {
        if matches!(callee, RCallee::Foreign { .. })
            && (args
                .iter()
                .any(|&a| ty_contains_u16_container(self.table, self.func.values[a].ty))
                || op
                    .result
                    .is_some_and(|r| ty_contains_u16_container(self.table, self.func.values[r].ty)))
        {
            return self.fail("foreign call with u16 container");
        }
        if let CallSemantic::Standard(std_op) = semantic {
            if *std_op == StandardOperation::SliceReverse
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
            } else if is_forbidden_u16_std_op(*std_op, args, op.result, self.func, self.table) {
                return self.fail("forbidden std op on u16 container");
            }
        }
        true
    }

    fn audit_op(&mut self, is_invoke: bool, op: &mires_jir_ssa::repr::Op) -> bool {
        if let Some(res) = op.result {
            if self.out.skipped_values.contains(&res) {
                return true;
            }
            let rty = self.func.values[res].ty;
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
                {
                    return self.fail("StoreThrough into u16 slice/element");
                }
            }
            OpKind::SetField { base, field, .. } => {
                let bty = self.func.values[*base].ty;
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
            } => return self.audit_borrow_view(*root, path, *mutable),
            OpKind::RawView {
                root,
                path,
                mutable,
            } => return self.audit_raw_view(*root, path, *mutable),
            OpKind::Field { base, field, .. } => {
                let bty = self.func.values[*base].ty;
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
            }
            OpKind::Aggregate { .. } => {
                if let Some(res) = op.result {
                    let rty = self.func.values[res].ty;
                    if is_direct_u16_vec_ty(self.table, rty)
                        || is_u16_box_slice_ty(self.table, rty)
                        || is_u16_rc_slice_ty(self.table, rty)
                    {
                        return self.fail("raw Aggregate construction of u16 container");
                    }
                }
            }
            OpKind::Const(tree) => {
                if let Some(res) = op.result {
                    let rty = self.func.values[res].ty;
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
            } => return self.audit_cast(*kind, *from, *to),
            OpKind::Binary {
                op: bin_op,
                l,
                r,
                ty,
            } => return self.audit_binary(*bin_op, *l, *r, *ty),
            OpKind::Intrinsic { name, args, .. } => return self.audit_intrinsic(op, *name, args),
            OpKind::Host { args, .. } => {
                if args
                    .iter()
                    .any(|&a| ty_contains_u16_container(self.table, self.func.values[a].ty))
                    || op.result.is_some_and(|r| {
                        ty_contains_u16_container(self.table, self.func.values[r].ty)
                    })
                {
                    return self.fail("Host call crosses u16 container");
                }
            }
            OpKind::Call {
                callee,
                args,
                semantic,
                ..
            } => return self.audit_call(is_invoke, op, callee, args, semantic),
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

    fn audit_ops(&mut self) -> bool {
        for block in &self.func.blocks {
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
        self.out
    }
}

/// Analyzes one SSA [`Func`] for `Utf16StrPlan` chains and fail-closed legality violations.
pub fn analyze_func_utf16_chains(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
) -> Utf16FuncChains {
    Utf16FuncChainAnalyzer::new(func, table, interns).analyze()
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
                    .field(
                        bty,
                        variant.map(mires_object::jir::types::VariantIdx),
                        mires_object::jir::types::FieldIdx(*field),
                    )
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
    vtable_map: BTreeMap<(TypeId, Option<mires_object::jir::semantic::DefinitionId>), &'a JsName>,
    item_id_to_name: BTreeMap<ItemId, JsName>,
    drop_glue_by_ty: BTreeMap<TypeId, JsName>,
    visited: BTreeSet<JsName>,
    queue: VecDeque<JsName>,
    enqueued_assert_lang_fns: BTreeSet<&'static str>,
    has_utf16_str_win: bool,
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
            |pw| pw.u16_component_is_pure_world1(),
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
            if matches!(
                item.jir.semantic(),
                Some(BodySemantic::Standard(
                    StandardOperation::StrFromUtf16
                        | StandardOperation::StrFromUtf16Lossy
                        | StandardOperation::VecFromEncodeUtf16
                        | StandardOperation::VecExtendEncodeUtf16
                ))
            ) {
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
                                || is_u16_rc_slice_ty(&interns.types, desc.id))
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
                        .any(|ty| ty_contains_u16_container(&interns.types, ty))
                    {
                        return Err("exported signature exposes [u16] container");
                    }
                }
            }
        }

        // 2. Reject if any live static holds a `[u16]` container (except simple `&[u16]` consts).
        for name in self.live {
            let Some(item) = self.table.get(name) else {
                continue;
            };
            if let Some(Body::Static(s)) = item.jir.body() {
                if let Some(interns) = item.jir.interns() {
                    if ty_contains_u16_container(&interns.types, s.ty) {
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

    fn enqueue_host_callables(
        &mut self,
        func: &Func,
        types: &TypeTable,
        interns: &Interns,
        args: &[ValueId],
    ) {
        for &a in args {
            let raw_ty = func.values[a].ty;
            let peeled_raw = types.peeled(raw_ty);
            let mut ty = peeled_raw;
            if let Some(p) = types.pointee(ty) {
                ty = types.peeled(p);
            }
            for cand in [raw_ty, peeled_raw, ty] {
                if let Some(dg) = self.drop_glue_by_ty.get(&cand).cloned() {
                    self.enqueue_str(dg.as_str());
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
                if let Some(ln) = self.item_id_to_name.get(&id).cloned() {
                    self.enqueue_str(ln.as_str());
                }
                if let Some(shim) = fn_pointer_shim {
                    if let Some(s) = interns.str(shim.link_name) {
                        self.enqueue_str(s);
                    }
                }
            } else if let Some(TypeKind::FnDef { def, instance, .. }) =
                types.get(ty).map(|d| &d.kind)
            {
                let id = ItemId {
                    definition: *def,
                    instantiation: ty.0,
                };
                if let Some(ln) = self.item_id_to_name.get(&id).cloned() {
                    self.enqueue_str(ln.as_str());
                }
                if let Some(inst) = instance {
                    if let Some(s) = interns.str(inst.link_name) {
                        self.enqueue_str(s);
                    }
                }
            }
        }
    }

    fn visit_vtable(
        &mut self,
        vt: &mires_object::jir::semantic::VtableBody,
        interns: &Interns,
    ) -> Result<(), &'static str> {
        if ty_contains_u16_container(&interns.types, vt.concrete) {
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
                            self.enqueue_host_callables(func, types, interns, args);
                        }
                        if let CallSemantic::Standard(std_op) = semantic {
                            if matches!(
                                std_op,
                                StandardOperation::StrFromUtf16
                                    | StandardOperation::StrFromUtf16Lossy
                                    | StandardOperation::VecFromEncodeUtf16
                                    | StandardOperation::VecExtendEncodeUtf16
                            ) {
                                self.has_utf16_str_win = true;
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
                            if is_utf16_str_intercepted_call(*std_op, args, op.result, func, types)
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
                            self.has_utf16_str_win = true;
                        }
                    }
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
                        self.enqueue_host_callables(func, types, interns, args);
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
                self.rejected_any = true;
            } else {
                return Ok(false);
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
                        .any(|ty| ty_contains_u16_container(&interns.types, ty))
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
        if !self.has_utf16_str_win {
            return Self::reject("no UTF-16 text bridge or U16 map key profitability signal");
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
        has_utf16_str_win: false,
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
                            if matches!(
                                std_op,
                                StandardOperation::NativeVecNew
                                    | StandardOperation::NativeVecWithCapacity
                            ) {
                                let res = op.result?;
                                if !is_u16_vec_ty(self.table, self.func.values[res].ty)
                                    || sites.vec_init.is_some()
                                {
                                    return None;
                                }
                                sites.vec_init = Some((blk, res));
                            } else if matches!(
                                std_op,
                                StandardOperation::NativeVecReserve
                                    | StandardOperation::NativeVecReserveExact
                                    | StandardOperation::NativeVecTryReserve
                                    | StandardOperation::NativeVecTryReserveExact
                                    | StandardOperation::VecLen
                                    | StandardOperation::VecIsEmpty
                            ) {
                                if !args.first().is_some_and(|&a| {
                                    is_u16_vec_ref_ty(self.table, self.func.values[a].ty)
                                }) {
                                    return None;
                                }
                            } else if *std_op == StandardOperation::NativeVecPush {
                                let [v_ref, elem] = args.as_slice() else {
                                    return None;
                                };
                                if !is_u16_mut_vec_ref_ty(self.table, self.func.values[*v_ref].ty)
                                    || sites.push_call.is_some()
                                {
                                    return None;
                                }
                                sites.push_call = Some((blk, *v_ref, *elem));
                            } else {
                                return None;
                            }
                        }
                        CallSemantic::Ordinary
                        | CallSemantic::GlobalAllocator
                        | CallSemantic::RawParts => return None,
                    },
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
                    | OpKind::NativeMap(_) => return None,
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
                let OpKind::Call {
                    semantic: CallSemantic::Standard(std_op),
                    args,
                    ..
                } = &op.kind
                else {
                    continue;
                };
                if *std_op == StandardOperation::NativeVecWithCapacity {
                    let [cap] = args.as_slice() else {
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
                    match args.as_slice() {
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
    use mires_object::jir::semantic::{
        AbiSignature, DefinitionId, DirectItemRef, HostPayload, Signature,
    };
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
}
