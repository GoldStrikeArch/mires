//! Whole-program inter-procedural address-free reference/pointer parameter analysis.
//!
//! Proves which function parameters (and `StandardOperation` call arguments) never observe their
//! pointer address, identity, ordering, alignment, pointer-arithmetic offset, or enclosing
//! `_boxes` parent-slot metadata—allowing `lower/js/place.rs` to elide `__rt._track_field` /
//! `__rt._track_elem` and field-address metadata on hot borrows while preserving exact linear
//! sub-object/element addresses everywhere addresses are actually observed.

use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::repr::{CellId, Func, OpKind, Proj, RCallee, Root, ValueId};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    BinaryOp, BodySemantic, CallSemantic, CastKind, DropGlue, StandardOperation, UnaryOp,
};
use mires_object::jir::types::{AdtKind, IntWidth, TypeId, TypeKind, TypeTable, TypeWalk};
use mires_object::object::ItemKind;

use crate::analysis::reach::InterceptedOpPolicy;
use crate::item::{JsName, LinkItem};
use crate::lower::js::value;

use super::boxes::{
    canonicalize_field_ref_deps, solve_safe_field_ref_params_from_summaries, FieldRefCallDep,
    FieldRefParamSummary, FieldRefUse, FnRefUses,
};
pub(crate) use super::boxes::{path_uses_value, target_is_dynamic};

/// Single-argument address-observation classification for direct calls and [`StandardOperation`]s.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StdOpArgAddrMode {
    /// Argument is never address-observed, never escapes, and never flows into the return value.
    NoAddrNoRet,
    /// Argument is never address-observed or escaped, though it (or an inline projection /
    /// by-value aggregate carrying it) may flow into the return value.
    NoAddrMayRet,
    /// Fail closed: argument may observe address/identity, perform pointer arithmetic, or escape.
    MayObserveOrEscape,
}

/// Virtual parameter bit (`63`) in [`AddrFreeRefParams`] recording that pre-ABI `param 0` (a
/// reference/pointer whose pointee may contain pointers, e.g. `&mut Guard` in `drop_in_place` or
/// `&Guard` in `Deref::deref`) is **deeply** address-free: neither `param 0` nor any
/// reference/pointer loaded through `*param 0` can ever observe its address or escape.
///
/// Ordinary function parameters occupy bits `0..DEEP_PARAM0_SLOT` (`0..63`), so slot `63` flows
/// through ThinLTO `partition_facts` bitmasks with zero wire-format changes.
pub(crate) const DEEP_PARAM0_SLOT: usize = 63;

/// Whole-program inter-procedural summary of reference/pointer parameters (`0..63`, plus virtual
/// deep-pointee `param 0` slot `63`) proven never to observe their pointer address, identity,
/// ordering, arithmetic offset, or parent `_boxes` metadata.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AddrFreeRefParams {
    /// Bitmask of parameters proven address-free AND never flowing into the return value.
    pub no_addr_no_ret: BTreeMap<JsName, u64>,
    /// Bitmask of parameters proven address-free internally, though they may flow into the return.
    pub no_addr_may_ret: BTreeMap<JsName, u64>,
}

impl AddrFreeRefParams {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.no_addr_no_ret.is_empty() && self.no_addr_may_ret.is_empty()
    }

    /// Queries the address-observation mode for `callee` at pre-ABI parameter index `arg_idx`.
    #[inline]
    pub(crate) fn lookup(&self, callee: &str, arg_idx: usize) -> StdOpArgAddrMode {
        if arg_idx >= 64 {
            return StdOpArgAddrMode::MayObserveOrEscape;
        }
        let bit = 1u64 << arg_idx;
        if (self.no_addr_no_ret.get(callee).copied().unwrap_or(0) & bit) != 0 {
            StdOpArgAddrMode::NoAddrNoRet
        } else if (self.no_addr_may_ret.get(callee).copied().unwrap_or(0) & bit) != 0 {
            StdOpArgAddrMode::NoAddrMayRet
        } else {
            StdOpArgAddrMode::MayObserveOrEscape
        }
    }
}

/// Whether `op` can be intercepted at call sites under any `InterceptedOpPolicy` configuration.
pub(crate) const fn is_ever_intercepted_std_op(op: StandardOperation) -> bool {
    const ALL_INTERCEPTED: InterceptedOpPolicy = InterceptedOpPolicy {
        typed_heap: true,
        rc_alloc_slice: true,
        native_string: true,
        native_vec: true,
        fat_str: false,
        skip_fast_str_hooks: true,
    };
    ALL_INTERCEPTED.is_intercepted_call_site(op)
}

/// Exhaustive single-source address-observation table for [`StandardOperation`] arguments.
///
/// Only operations whose lowered JS/runtime implementation is guaranteed never to read `_boxes`
/// or `$bo`/`$ps`/`$f`/`$es` on `arg_idx` (and never to store `arg_idx` into escaping memory)
/// return `NoAddrNoRet` / `NoAddrMayRet`. Every other operation fails closed.
#[expect(
    clippy::too_many_lines,
    reason = "exhaustive single-source StandardOperation address-observation dispatch table"
)]
pub(crate) const fn std_op_addr_free_arg_mode(
    op: StandardOperation,
    arg_idx: usize,
) -> StdOpArgAddrMode {
    use StandardOperation as S;
    use StdOpArgAddrMode as M;
    match op {
        // Receiver-only Vec / NativeVec operations: arg 0 is `&Vec` / `&mut Vec` (the header
        // struct, whose buffer/slice/ptr returns point into the separate heap allocation, never
        // into the `Vec` header itself). Element/slice arguments (`arg_idx >= 1`) may carry
        // references that escape into the Vec, so they fail closed.
        S::NativeVecCapacity
        | S::NativeVecAsPtr
        | S::NativeVecAsMutPtr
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
        | S::NativeVecPushMut
        | S::NativeVecPop
        | S::NativeVecIntoBoxedSlice
        | S::VecAsSlice
        | S::VecResize
        | S::VecLen
        | S::VecCapacity
        | S::VecPush
        | S::VecPushMut
        | S::VecClear
        | S::VecReserve
        | S::VecReserveExact
        | S::VecAsMutSlice
        | S::VecPop
        | S::VecIsEmpty
        | S::VecRemove
        | S::VecIndex
        | S::VecIndexMut
        | S::VecDrop
        | S::VecShrinkToFit
        | S::VecTruncate
        | S::VecSwapRemove
        | S::VecExtendFromSlice
        | S::VecExtendFromVec
        | S::VecClone
        | S::VecRangeIndex
        | S::VecRangeIndexMut
        | S::VecIter
        | S::VecIterMut
        | S::VecReplace
        | S::SliceSwap => {
            if arg_idx == 0 {
                M::NoAddrNoRet
            } else {
                M::MayObserveOrEscape
            }
        }

        // Swaps two `Vec` headers in place without observing either header's address.
        S::VecMemSwap => {
            if arg_idx <= 1 {
                M::NoAddrNoRet
            } else {
                M::MayObserveOrEscape
            }
        }

        // Receiver-only String / NativeString operations (arg 0 is `&String`/`&mut String`).
        S::NativeStrAsStr
        | S::NativeStrLen
        | S::NativeStrCapacity
        | S::NativeStrClear
        | S::NativeStrTruncate
        | S::NativeStrPop
        | S::NativeStrReserve
        | S::NativeStrShrinkTo
        | S::NativeStrPush
        | S::NativeStrToAsciiLowercase
        | S::NativeStrToAsciiUppercase
        | S::NativeStrRepeat
        | S::NativeStrExtendWithin
        | S::NativeStrFromStr
        | S::StringAsStr
        | S::StringLen
        | S::StringCapacity
        | S::StringPush
        | S::StringClear
        | S::StringDrop
        | S::StringFmtWriteChar
        | S::F64FromStr
        | S::F32FromStr
        | S::F64SpecToString
        | S::IntToString
        | S::BoolToString
        | S::CharToString => {
            if arg_idx == 0 {
                M::NoAddrNoRet
            } else {
                M::MayObserveOrEscape
            }
        }

        // String/str mutations copying bytes from a `&str` source without retaining its pointer.
        S::NativeStrPushStr | S::NativeStrCloneFrom | S::StringPushStr | S::StringFmtWriteStr => {
            if arg_idx <= 1 {
                M::NoAddrNoRet
            } else {
                M::MayObserveOrEscape
            }
        }
        S::NativeStrReplaceSlice => {
            if arg_idx == 0 || arg_idx == 3 {
                M::NoAddrNoRet
            } else {
                M::MayObserveOrEscape
            }
        }

        // Read-only str/byte-slice inspections and allocations copying bytes out.
        S::StrToLowercase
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
        | S::SliceContainsU8
        | S::SliceStartsWithU8
        | S::SliceEndsWithU8
        | S::SliceStartsWithU16
        | S::SliceEndsWithU16
        | S::SliceEqU16
        | S::SliceCmpU16
        | S::StrLen
        | S::StrIsCharBoundary
        | S::StrStartsWith
        | S::StrEndsWith
        | S::StrFind
        | S::StrRFind
        | S::StrContains
        | S::StrEq
        | S::StrCmp
        | S::StrPartialCmp
        | S::StrIsAscii
        | S::SliceIsAscii
        | S::StrByteAt
        | S::BstrEq
        | S::BstrCmp
        | S::BstrStartsWith
        | S::BstrEndsWith
        | S::BstrContains
        | S::BstrFindChar
        | S::BstrRfindChar
        | S::BstrFindStr
        | S::BstrRfindStr => {
            if arg_idx <= 1 {
                M::NoAddrNoRet
            } else {
                M::MayObserveOrEscape
            }
        }

        // Subslice str ops: may return a subslice carrying arg 0's provenance under `fat_str`.
        S::StrTrim
        | S::StrTrimStart
        | S::StrTrimEnd
        | S::StrIndex
        | S::StrGet
        | S::StrSliceUnchecked => {
            if arg_idx == 0 {
                M::NoAddrMayRet
            } else {
                M::MayObserveOrEscape
            }
        }
        S::StrStripPrefix | S::StrStripSuffix => match arg_idx {
            0 => M::NoAddrMayRet,
            1 => M::NoAddrNoRet,
            _ => M::MayObserveOrEscape,
        },

        // Native BTreeMap and iterator receivers: arg 0 is `&self`/`&mut self` (header struct;
        // returned `&K`/`&V` point into heap map nodes, never into the map/iterator header).
        // Key/value arguments fail closed so custom `Ord` impls or stored refs stay tracked.
        S::BTreeMapLen
        | S::BTreeMapIsEmpty
        | S::BTreeMapClear
        | S::BTreeMapContainsKey
        | S::BTreeMapGet
        | S::BTreeMapGetMut
        | S::BTreeMapInsert
        | S::BTreeMapRemove
        | S::BTreeMapDrop
        | S::BTreeMapIter
        | S::BTreeMapKeys
        | S::BTreeMapValues
        | S::BTreeMapIntoIter
        | S::BTreeMapClone
        | S::BTreeMapIterNext
        | S::BTreeMapIterNextBack
        | S::BTreeMapIterSizeHint
        | S::BTreeMapIterLen
        | S::BTreeMapIterClone
        | S::BTreeMapKeysNext
        | S::BTreeMapKeysNextBack
        | S::BTreeMapKeysSizeHint
        | S::BTreeMapKeysLen
        | S::BTreeMapKeysClone
        | S::BTreeMapValuesNext
        | S::BTreeMapValuesNextBack
        | S::BTreeMapValuesSizeHint
        | S::BTreeMapValuesLen
        | S::BTreeMapValuesClone
        | S::BTreeMapIntoIterNext
        | S::BTreeMapIntoIterNextBack
        | S::BTreeMapIntoIterSizeHint
        | S::BTreeMapIntoIterLen
        | S::BTreeMapIntoIterDrop => {
            if arg_idx == 0 {
                M::NoAddrNoRet
            } else {
                M::MayObserveOrEscape
            }
        }

        // Receiver-only `RefCell`/`Mutex`/`RwLock` borrow/lock/get_mut ops: never observe
        // `&self`'s address and only return a guard or reference carrying `&self`.
        S::RefCellBorrow
        | S::RefCellBorrowMut
        | S::RefCellGetMut
        | S::MutexLock
        | S::MutexTryLock
        | S::MutexGetMut
        | S::RwLockRead
        | S::RwLockTryRead
        | S::RwLockWrite
        | S::RwLockTryWrite
        | S::RwLockGetMut => {
            if arg_idx == 0 {
                M::NoAddrMayRet
            } else {
                M::MayObserveOrEscape
            }
        }

        // Read/clear poison flags on `mires-std` `Mutex`/`RwLock`: scalar only, never return ref.
        S::MutexIsPoisoned | S::MutexClearPoison | S::RwLockIsPoisoned | S::RwLockClearPoison => {
            if arg_idx == 0 {
                M::NoAddrNoRet
            } else {
                M::MayObserveOrEscape
            }
        }

        // Everything else fails closed (allocators, raw-parts conversions, formatters, sorts,
        // `SliceToVec`, `BoxDrop`, `TypeId`, constructors with no ref args).
        S::TypedAlloc
        | S::TypedRealloc
        | S::TypedDealloc
        | S::BoxNew
        | S::TypedDeallocRaw
        | S::RcAllocSlice
        | S::ArcAllocSlice
        | S::NativeVecNew
        | S::NativeVecWithCapacity
        | S::NativeVecFromElemZeroed
        | S::NativeVecFromArray
        | S::NativeVecFromRawParts
        | S::NativeStrNew
        | S::NativeStrWithCapacity
        | S::NativeStrFromVec
        | S::NativeStrIntoBytes
        | S::VecNew
        | S::VecWithCapacity
        | S::VecFromElem
        | S::VecFromBoxArray
        | S::SliceToVec
        | S::StringNew
        | S::StringWithCapacity
        | S::BTreeMapNew
        | S::BTreeMapIterDefault
        | S::BTreeMapKeysDefault
        | S::BTreeMapValuesDefault
        | S::BTreeMapIntoIterDefault
        | S::FormatArgsNew
        | S::FormatArgumentNewDisplay
        | S::FormatArgumentNewLowerHex
        | S::FormatArgumentNewUpperHex
        | S::FormatArgsToString
        | S::StringFmtWriteFmt
        | S::SliceSort
        | S::SliceSortCmp
        | S::SliceReverse
        | S::BoxDrop
        | S::RcNew
        | S::RcClone
        | S::RcDeref
        | S::RcDrop
        | S::RcFromVec
        | S::RcFromSliceCopy
        | S::RcFromBox
        | S::RcFromStr
        | S::RcFromString
        | S::RcSameAlloc
        | S::RefCellNew
        | S::RefCellIntoInner
        | S::RefCellReplace
        | S::RefCellRefDeref
        | S::RefCellRefMutDeref
        | S::RefCellRefMutDerefMut
        | S::MutexNew
        | S::MutexIntoInner
        | S::MutexGuardDeref
        | S::MutexGuardDerefMut
        | S::RwLockNew
        | S::RwLockIntoInner
        | S::RwLockReadGuardDeref
        | S::RwLockWriteGuardDeref
        | S::RwLockWriteGuardDerefMut
        | S::TypeIdEq
        | S::TypeIdPartialEq
        | S::TypeIdPartialNe => M::MayObserveOrEscape,
    }
}

/// Deep-pointee `param 0` address-observation mode for [`StandardOperation`] guard deref ops
/// receiving `&Guard` / `&mut Guard` in `AddrTrackState::RefToWrappedAgg`.
pub(crate) const fn std_op_deep_param0_addr_mode(op: StandardOperation) -> StdOpArgAddrMode {
    use StandardOperation as S;
    use StdOpArgAddrMode as M;
    match op {
        S::RefCellRefDeref
        | S::RefCellRefMutDeref
        | S::RefCellRefMutDerefMut
        | S::MutexGuardDeref
        | S::MutexGuardDerefMut
        | S::RwLockReadGuardDeref
        | S::RwLockWriteGuardDeref
        | S::RwLockWriteGuardDerefMut => M::NoAddrMayRet,
        _ => M::MayObserveOrEscape,
    }
}

/// Whether `ty` (after peeling transparent wrappers) is a reference or raw pointer.
#[inline]
pub(crate) fn is_ref_or_raw_ptr(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        value::kind(table, table.peeled(ty)),
        Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. })
    )
}

/// Whether a by-value `ty` may transitively contain a reference, raw pointer, function pointer,
/// or opaque type (failing closed on missing descriptors or opaque ADTs).
pub(crate) fn ty_may_contain_ptr(table: &TypeTable, ty: TypeId) -> bool {
    let mut found = false;
    table.visit_types(ty, TypeWalk::ByValue, &mut |cur| {
        if found {
            return;
        }
        match table.get(cur).map(|d| &d.kind) {
            Some(
                TypeKind::Integer { .. }
                | TypeKind::Float(_)
                | TypeKind::Bool
                | TypeKind::Char
                | TypeKind::Str
                | TypeKind::Never
                | TypeKind::FnDef { .. },
            ) => {}
            Some(
                TypeKind::Tuple(_)
                | TypeKind::Array { .. }
                | TypeKind::Slice(_)
                | TypeKind::Pattern(_)
                | TypeKind::Closure { .. }
                | TypeKind::Coroutine(_)
                | TypeKind::CoroutineClosure { .. },
            ) => {}
            Some(TypeKind::Adt { kind, .. }) => {
                if matches!(kind, mires_object::jir::types::AdtKind::Opaque) {
                    found = true;
                }
            }
            Some(
                TypeKind::Reference { .. }
                | TypeKind::RawPointer { .. }
                | TypeKind::FnPtr { .. }
                | TypeKind::Dynamic { .. }
                | TypeKind::Opaque
                | TypeKind::Foreign(_),
            )
            | None => {
                found = true;
            }
        }
    });
    found
}

/// Whether `from -> to` is an array-reference/pointer to slice-reference/pointer unsizing
/// coercion preserving rawness and element type `T`.
pub(crate) fn is_array_to_slice_coercion(table: &TypeTable, from: TypeId, to: TypeId) -> bool {
    let (Some(fp), Some(tp)) = (
        value::pointee_of(table, table.peeled(from)),
        value::pointee_of(table, table.peeled(to)),
    ) else {
        return false;
    };
    matches!(
        (
            value::kind(table, table.peeled(fp)),
            value::kind(table, table.peeled(tp)),
        ),
        (
            Some(TypeKind::Array { element: fe, .. }),
            Some(TypeKind::Slice(te)),
        ) if same_repr_pointee(table, *fe, *te)
    )
}

/// Unwraps a single-non-ZST-field union wrapper (e.g. `core::mem::MaybeUninit<T>`), returning
/// the peeled type of that unique payload field.
fn single_payload_union_field(table: &TypeTable, ty: TypeId) -> Option<TypeId> {
    let peeled = table.peeled(ty);
    let TypeKind::Adt {
        kind: AdtKind::Union { fields, .. },
        ..
    } = value::kind(table, peeled)?
    else {
        return None;
    };
    let mut payload: Option<TypeId> = None;
    for f in fields {
        if table.is_zst(f.ty) {
            continue;
        }
        if payload.is_some() {
            return None;
        }
        payload = Some(table.peeled(f.ty));
    }
    payload
}

/// Peels zero-offset single-non-ZST-field `AdtKind::Struct` wrappers (`UnsafeCell<T>`,
/// `AtomicUsize`, `Cell<T>`, `ManuallyDrop<T>`) when their layout size matches the wrapped field
/// and they carry no unsized tail.
pub(crate) fn peel_single_field_struct(table: &TypeTable, mut ty: TypeId) -> TypeId {
    for _ in 0..8 {
        ty = table.peeled(ty);
        if table.unsized_tail(ty).is_some() {
            break;
        }
        let Some(TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        }) = value::kind(table, ty)
        else {
            break;
        };
        let Some(total_size) = value::size_of(table, ty) else {
            break;
        };
        let mut payload = None;
        let mut valid = true;
        for f in fields {
            if table.is_zst(f.ty) {
                continue;
            }
            if payload.is_some() || f.offset != 0 || value::size_of(table, f.ty) != Some(total_size)
            {
                valid = false;
                break;
            }
            payload = Some(table.peeled(f.ty));
        }
        if !valid {
            break;
        }
        let Some(next) = payload else {
            break;
        };
        if next == ty {
            break;
        }
        ty = next;
    }
    ty
}

/// Whether `a` and `b` are representationally identical pointees for address-free pointer casts:
/// same peeled type, `str <-> [u8]`, single-payload union wrapper (`MaybeUninit<T> <-> T`),
/// single-field offset-0 struct wrapper (`UnsafeCell<T> <-> T`, `AtomicUsize <-> usize`), or
/// slices/same-length arrays of such pointees.
pub(crate) fn same_repr_pointee(table: &TypeTable, a: TypeId, b: TypeId) -> bool {
    let ap = table.peeled(a);
    let bp = table.peeled(b);
    if ap == bp {
        return true;
    }
    if single_payload_union_field(table, ap) == Some(bp)
        || single_payload_union_field(table, bp) == Some(ap)
    {
        return true;
    }
    if peel_single_field_struct(table, ap) == peel_single_field_struct(table, bp) {
        return true;
    }
    match (value::kind(table, ap), value::kind(table, bp)) {
        (Some(TypeKind::Str), Some(TypeKind::Slice(e)))
        | (Some(TypeKind::Slice(e)), Some(TypeKind::Str)) => matches!(
            value::kind(table, table.peeled(*e)),
            Some(TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            })
        ),
        (Some(TypeKind::Slice(ea)), Some(TypeKind::Slice(eb))) => {
            same_repr_pointee(table, *ea, *eb)
        }
        (
            Some(TypeKind::Array {
                element: ea,
                length: la,
            }),
            Some(TypeKind::Array {
                element: eb,
                length: lb,
            }),
        ) if la == lb => same_repr_pointee(table, *ea, *eb),
        _ => false,
    }
}

/// Whether a pointer/ref `PtrToPtr`, `PointerCoercion`, or `Transmute` cast `from -> to` is
/// address-free without touching `_boxes` (same-rawness same-repr casts, direct non-indirect
/// ref<->raw identity casts such as `&mut isize -> *mut isize` in `mem::replace`, direct 1-step
/// `&UnsafeCell<T> -> *mut T` field-peel casts, and raw-only array/slice/str element decays).
pub(crate) fn is_addr_free_same_raw_ptr_cast(table: &TypeTable, from: TypeId, to: TypeId) -> bool {
    let from_p = table.peeled(from);
    let to_p = table.peeled(to);
    if !is_ref_or_raw_ptr(table, from_p)
        || !is_ref_or_raw_ptr(table, to_p)
        || target_is_dynamic(table, to_p)
    {
        return false;
    }
    let (Some(fp), Some(tp)) = (
        value::pointee_of(table, from_p),
        value::pointee_of(table, to_p),
    ) else {
        return false;
    };
    let from_raw = value::is_raw(table, from_p);
    let to_raw = value::is_raw(table, to_p);
    if from_raw != to_raw {
        let fp_p = table.peeled(fp);
        let tp_p = table.peeled(tp);
        if !table.is_indirect(fp_p)
            && !table.is_indirect(tp_p)
            && table.unsized_tail(fp_p).is_none()
            && table.unsized_tail(tp_p).is_none()
            && same_repr_pointee(table, fp_p, tp_p)
        {
            return true;
        }
        // Direct 1-step `&UnsafeCell<T> -> *const/mut T` peels into `{ $b: uc, $o: "value" }`.
        if !from_raw
            && to_raw
            && fp_p != tp_p
            && peel_single_field_struct(table, fp_p) == peel_single_field_struct(table, tp_p)
        {
            return true;
        }
        return false;
    }
    if same_repr_pointee(table, fp, tp) {
        return true;
    }
    if from_raw {
        match value::kind(table, table.peeled(fp)) {
            Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => {
                return same_repr_pointee(table, *element, tp);
            }
            Some(TypeKind::Str) => {
                return matches!(
                    value::kind(table, table.peeled(tp)),
                    Some(TypeKind::Integer {
                        signed: false,
                        width: IntWidth::W8,
                    })
                );
            }
            _ => {}
        }
    }
    false
}

/// Recognizes the first step of `UnsafeCell::get` (`&S -> *const/mut S`) where `S` is a
/// single-non-ZST-field offset-0 struct of matching size (`peel_single_field_struct(S) != S`).
/// Sound ONLY when every use of the cast result immediately peels `*const/mut S -> *const/mut T`
/// (`T != S`, matching peeled inner type) without ever dereferencing, storing through, or
/// exposing `*const/mut S` itself.
pub(crate) fn single_field_ref_to_raw_wrapper(
    table: &TypeTable,
    from: TypeId,
    to: TypeId,
) -> Option<TypeId> {
    let from_p = table.peeled(from);
    let to_p = table.peeled(to);
    if !is_ref_or_raw_ptr(table, from_p)
        || !is_ref_or_raw_ptr(table, to_p)
        || target_is_dynamic(table, to_p)
        || value::is_raw(table, from_p)
        || !value::is_raw(table, to_p)
    {
        return None;
    }
    let fp = table.peeled(value::pointee_of(table, from_p)?);
    let tp = table.peeled(value::pointee_of(table, to_p)?);
    if fp == tp && peel_single_field_struct(table, fp) != fp {
        Some(fp)
    } else {
        None
    }
}

/// Computes the resulting type of projecting `path` from `root` (used to audit `OpKind::Drop`
/// targets on `WrappedInAgg` / `RefToWrappedAgg`). Returns `None` on any unknown projection.
pub(crate) fn projected_place_ty(
    func: &Func,
    table: &TypeTable,
    root: Root,
    path: &[Proj],
) -> Option<TypeId> {
    let mut cur = func.root_ty(root)?;
    for proj in path {
        match proj {
            Proj::Deref => {
                cur = value::pointee_of(table, table.peeled(cur))?;
            }
            Proj::Field { ty, .. } => {
                cur = *ty;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                cur = match value::kind(table, table.peeled(cur)) {
                    Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => *element,
                    _ => return None,
                };
            }
            Proj::Downcast { .. } | Proj::Subslice { .. } => {}
        }
    }
    Some(cur)
}

/// Classifies an `OpKind::Aggregate { ty, .. }` construction containing a tracked value.
/// Returns `None` for fat-pointer constructors (`RawPointer` / `Reference`) and other opaque kinds.
#[inline]
pub(crate) fn aggregate_track_state(
    table: &TypeTable,
    ty: TypeId,
    input_state: AddrTrackState,
) -> Option<AddrTrackState> {
    match table.get(ty).map(|d| &d.kind) {
        Some(TypeKind::Adt { .. }) => {
            if input_state == AddrTrackState::DirectRef && is_ref_or_raw_ptr(table, ty) {
                Some(AddrTrackState::DirectRef)
            } else {
                Some(AddrTrackState::WrappedInAgg)
            }
        }
        Some(TypeKind::Tuple(_) | TypeKind::Closure { .. }) => Some(AddrTrackState::WrappedInAgg),
        _ => None,
    }
}

/// Whether `name(args)` is `select_unpredictable(cond, a, b)` selecting `cur` as a branch value.
#[inline]
pub(crate) fn is_select_unpredictable_branch(
    interns: &Interns,
    name: mires_object::jir::interns::StrId,
    args: &[ValueId],
    cur: ValueId,
) -> bool {
    interns.str(name) == Some("select_unpredictable")
        && args.len() == 3
        && args[0] != cur
        && (args[1] == cur || args[2] == cur)
}

/// Whether `op` is a safe single-element/metadata/atomic intrinsic that never reads `_boxes` or
/// `$bo` on `cur` and never escapes `cur`.
pub(crate) fn is_addr_free_intrinsic(
    interns: &Interns,
    name: mires_object::jir::interns::StrId,
    args: &[ValueId],
    cur: ValueId,
) -> bool {
    const ATOMIC_ORDERINGS: &[&str] = &["seqcst", "acquire", "release", "acqrel", "relaxed"];
    let Some(s) = interns.str(name) else {
        return false;
    };
    if let Some(mut atomic) = s.strip_prefix("atomic_") {
        while let Some(stripped) = ATOMIC_ORDERINGS.iter().find_map(|ord| {
            atomic
                .strip_suffix(ord)
                .and_then(|rest| rest.strip_suffix('_'))
        }) {
            atomic = stripped;
        }
        return match atomic {
            "fence" | "singlethreadfence" => true,
            "load" => args.len() == 1 && args[0] == cur,
            "store" | "xchg" | "xadd" | "xsub" | "and" | "nand" | "or" | "xor" | "max" | "min"
            | "umax" | "umin" => args.len() == 2 && args[0] == cur && args[1] != cur,
            "cxchg" | "cxchgweak" => {
                args.len() == 3 && args[0] == cur && args[1] != cur && args[2] != cur
            }
            _ => false,
        };
    }
    match s {
        "typed_swap_nonoverlapping" => args.len() >= 2 && !args[2..].contains(&cur),
        "read_via_copy" | "volatile_load" | "unaligned_volatile_load" => {
            args.len() == 1 && args[0] == cur
        }
        "write_via_move" | "volatile_store" | "unaligned_volatile_store" | "nontemporal_store" => {
            args.len() == 2 && args[0] == cur && args[1] != cur
        }
        "forget"
        | "needs_drop"
        | "discriminant_value"
        | "size_of_val"
        | "align_of_val"
        | "raw_eq"
        | "prefetch_read_data"
        | "prefetch_write_data"
        | "prefetch_read_instruction"
        | "prefetch_write_instruction" => true,
        _ => false,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum AddrTrackState {
    /// Value is directly a reference/pointer into the tracked place (or an inline sub-place).
    DirectRef,
    /// Value is a by-value aggregate (`Option<&T>`, `Ref<'_, T>`, `RwLockReadGuard`, tuple)
    /// carrying a tracked ref.
    WrappedInAgg,
    /// Value is a reference/pointer whose pointee is a `WrappedInAgg` (e.g. `&mut Guard` passed
    /// to `drop_in_place` or `&Guard` passed to `Deref::deref`); loading through `*v` recovers
    /// the inner tracked `DirectRef` / `WrappedInAgg`.
    RefToWrappedAgg,
}

impl AddrTrackState {
    #[inline]
    pub(crate) const fn bit(self) -> u8 {
        match self {
            Self::DirectRef => 1,
            Self::WrappedInAgg => 2,
            Self::RefToWrappedAgg => 4,
        }
    }
}

/// Checks whether a `&S -> *const/mut S` wrapper cast result `start` (`UnsafeCell::get` step 1)
/// is used strictly by `Copy`/`Move` feeding `*const/mut S -> *const/mut T` peels (`T != S`,
/// matching peeled inner type), returning all peeled `ValueId`s on success.
fn collect_wrapper_peel_uses(
    uses: &FnRefUses<'_>,
    table: &TypeTable,
    start: ValueId,
    wrapper_ty: TypeId,
) -> Option<Vec<ValueId>> {
    let peeled_inner = peel_single_field_struct(table, wrapper_ty);
    let mut stack = vec![start];
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    while let Some(v) = stack.pop() {
        if !seen.insert(v) {
            continue;
        }
        let v_uses = uses.val_uses.get(v.0 as usize)?;
        for &site in v_uses {
            match site {
                FieldRefUse::Op(op) => match &op.kind {
                    OpKind::Copy(u) | OpKind::Move(u) if *u == v => {
                        stack.push(op.result?);
                    }
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr | CastKind::PointerCoercion,
                        v: u,
                        from,
                        to,
                    } if *u == v
                        && !target_is_dynamic(table, *to)
                        && value::is_raw(table, *from)
                        && value::is_raw(table, *to) =>
                    {
                        let tp = table.peeled(value::pointee_of(table, table.peeled(*to))?);
                        if tp == wrapper_ty {
                            stack.push(op.result?);
                        } else if peel_single_field_struct(table, tp) == peeled_inner {
                            out.push(op.result?);
                        } else {
                            return None;
                        }
                    }
                    _ => return None,
                },
                FieldRefUse::EdgeArg(_) | FieldRefUse::Return | FieldRefUse::Escape => {
                    return None;
                }
            }
        }
    }
    Some(out)
}

const MAX_SPECULATIVE_CALL_DEPTH: u8 = 4;

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "exhaustive two-state SSA worklist transfer function over OpKind variants"
)]
fn collect_addr_free_ref_deps(
    uses: &FnRefUses<'_>,
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    seed: ValueId,
    seed_state: AddrTrackState,
    allow_return: bool,
    depth: u8,
    deps: &mut BTreeSet<FieldRefCallDep>,
) -> bool {
    let mut seen: Vec<u8> = vec![0; func.values.len()];
    let mut seen_cells_direct: BTreeSet<CellId> = BTreeSet::new();
    let mut seen_cells_wrapped: BTreeSet<CellId> = BTreeSet::new();
    let mut seen_cells_ref_wrapped: BTreeSet<CellId> = BTreeSet::new();
    let mut queue: Vec<(ValueId, AddrTrackState)> = vec![(seed, seed_state)];

    while let Some((v, state)) = queue.pop() {
        let Some(slot) = seen.get_mut(v.0 as usize) else {
            return false;
        };
        let mask = state.bit();
        if (*slot & mask) != 0 {
            continue;
        }
        *slot |= mask;

        let Some(v_uses) = uses.val_uses.get(v.0 as usize) else {
            return false;
        };
        for &use_site in v_uses {
            match use_site {
                FieldRefUse::EdgeArg(param) => queue.push((param, state)),
                FieldRefUse::Return => {
                    if !allow_return {
                        return false;
                    }
                }
                FieldRefUse::Escape => return false,
                FieldRefUse::Op(op) => match state {
                    AddrTrackState::WrappedInAgg => match &op.kind {
                        OpKind::Copy(u) | OpKind::Move(u) if *u == v => {
                            if let Some(r) = op.result {
                                queue.push((r, AddrTrackState::WrappedInAgg));
                            }
                        }
                        OpKind::Discriminant(base) if *base == v => {}
                        OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        } => {}
                        OpKind::Drop {
                            root: root @ Root::Value(rv),
                            path,
                            glue: DropGlue::Direct(drop_ref),
                        } if *rv == v && !path_uses_value(path, v) => {
                            let derefs = path.iter().filter(|p| matches!(p, Proj::Deref)).count();
                            if derefs >= 2 {
                                // Drops an inner loaded pointer target (separate allocation).
                            } else if derefs == 1 {
                                let Some(callee_str) = interns.str(drop_ref.link_name) else {
                                    return false;
                                };
                                deps.insert(FieldRefCallDep {
                                    callee: JsName::new(callee_str.to_owned()),
                                    arg_idx: 0,
                                    needs_no_ret: false,
                                });
                            } else {
                                let need_deep = match projected_place_ty(func, table, *root, path) {
                                    Some(dt) => ty_may_contain_ptr(table, dt),
                                    None => true,
                                };
                                if need_deep {
                                    let Some(callee_str) = interns.str(drop_ref.link_name) else {
                                        return false;
                                    };
                                    deps.insert(FieldRefCallDep {
                                        callee: JsName::new(callee_str.to_owned()),
                                        arg_idx: DEEP_PARAM0_SLOT as u8,
                                        needs_no_ret: false,
                                    });
                                }
                            }
                        }
                        OpKind::BorrowView {
                            root: Root::Value(rv),
                            path,
                            ..
                        }
                        | OpKind::RawView {
                            root: Root::Value(rv),
                            path,
                            ..
                        } if *rv == v && !path_uses_value(path, v) => {
                            let derefs = path.iter().filter(|p| matches!(p, Proj::Deref)).count();
                            if derefs >= 2 {
                                // Dereferences an inner loaded pointer (separate allocation).
                            } else if derefs == 1 {
                                if let Some(r) = op.result {
                                    queue.push((r, AddrTrackState::DirectRef));
                                }
                            } else if let Some(r) = op.result {
                                let Some(r_ty) = func.ty(r) else {
                                    return false;
                                };
                                let needs_track = value::pointee_of(table, table.peeled(r_ty))
                                    .is_none_or(|pt| ty_may_contain_ptr(table, pt));
                                if needs_track {
                                    queue.push((r, AddrTrackState::RefToWrappedAgg));
                                }
                            }
                        }
                        OpKind::CellStore { cell, v: val } if *val == v => {
                            let Some(Some(loads)) = uses.cell_safe_loads.get(cell.0 as usize)
                            else {
                                return false;
                            };
                            if seen_cells_wrapped.insert(*cell) {
                                queue.extend(
                                    loads.iter().map(|&l| (l, AddrTrackState::WrappedInAgg)),
                                );
                            }
                        }
                        OpKind::Aggregate { ty, .. } => {
                            let Some(next) =
                                aggregate_track_state(table, *ty, AddrTrackState::WrappedInAgg)
                            else {
                                return false;
                            };
                            if let Some(r) = op.result {
                                queue.push((r, next));
                            }
                        }
                        OpKind::Intrinsic { name, args, .. }
                            if is_select_unpredictable_branch(interns, *name, args, v) =>
                        {
                            if let Some(r) = op.result {
                                queue.push((r, AddrTrackState::WrappedInAgg));
                            }
                        }
                        OpKind::Field { base, .. } if *base == v => {
                            if let Some(r) = op.result {
                                let Some(r_ty) = func.ty(r) else {
                                    return false;
                                };
                                if is_ref_or_raw_ptr(table, r_ty) {
                                    queue.push((r, AddrTrackState::DirectRef));
                                } else if ty_may_contain_ptr(table, r_ty) {
                                    queue.push((r, AddrTrackState::WrappedInAgg));
                                }
                            }
                        }
                        OpKind::Call {
                            callee,
                            args,
                            semantic,
                            ..
                        } => {
                            if !handle_call_dep(
                                uses,
                                func,
                                table,
                                interns,
                                op.result,
                                callee,
                                args,
                                semantic,
                                v,
                                AddrTrackState::WrappedInAgg,
                                allow_return,
                                depth,
                                deps,
                                &mut queue,
                            ) {
                                return false;
                            }
                        }
                        _ => return false,
                    },
                    AddrTrackState::DirectRef => match &op.kind {
                        OpKind::Copy(u) | OpKind::Move(u) if *u == v => {
                            if let Some(r) = op.result {
                                queue.push((r, AddrTrackState::DirectRef));
                            }
                        }
                        OpKind::Deref(ptr) if *ptr == v => {}
                        OpKind::StoreThrough { ptr, v: val } if *ptr == v && *val != v => {}
                        OpKind::Discriminant(base) | OpKind::SetDiscriminant { base, .. }
                            if *base == v => {}
                        OpKind::Unary {
                            op: UnaryOp::PtrMetadata,
                            v: u,
                            ..
                        } if *u == v => {}
                        OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        } => {}
                        OpKind::Drop {
                            root: root @ Root::Value(rv),
                            path,
                            glue: DropGlue::Direct(drop_ref),
                        } if *rv == v && !path_uses_value(path, v) => {
                            let derefs = path.iter().filter(|p| matches!(p, Proj::Deref)).count();
                            if derefs >= 2 {
                                // Drops an inner loaded pointer target (separate allocation).
                            } else if derefs == 1 {
                                let Some(callee_str) = interns.str(drop_ref.link_name) else {
                                    return false;
                                };
                                deps.insert(FieldRefCallDep {
                                    callee: JsName::new(callee_str.to_owned()),
                                    arg_idx: 0,
                                    needs_no_ret: false,
                                });
                            } else {
                                let need_deep = match projected_place_ty(func, table, *root, path) {
                                    Some(dt) => ty_may_contain_ptr(table, dt),
                                    None => true,
                                };
                                if need_deep {
                                    let Some(callee_str) = interns.str(drop_ref.link_name) else {
                                        return false;
                                    };
                                    deps.insert(FieldRefCallDep {
                                        callee: JsName::new(callee_str.to_owned()),
                                        arg_idx: DEEP_PARAM0_SLOT as u8,
                                        needs_no_ret: false,
                                    });
                                }
                            }
                        }
                        OpKind::BorrowView {
                            root: Root::Value(rv),
                            path,
                            ..
                        }
                        | OpKind::RawView {
                            root: Root::Value(rv),
                            path,
                            ..
                        } if *rv == v && !path_uses_value(path, v) => {
                            let derefs = path.iter().filter(|p| matches!(p, Proj::Deref)).count();
                            if derefs >= 2 {
                                // Dereferences an inner loaded pointer (separate allocation).
                            } else if derefs == 1 {
                                if let Some(r) = op.result {
                                    queue.push((r, AddrTrackState::DirectRef));
                                }
                            } else if let Some(r) = op.result {
                                let Some(r_ty) = func.ty(r) else {
                                    return false;
                                };
                                let needs_track = value::pointee_of(table, table.peeled(r_ty))
                                    .is_none_or(|pt| ty_may_contain_ptr(table, pt));
                                if needs_track {
                                    queue.push((r, AddrTrackState::RefToWrappedAgg));
                                }
                            }
                        }
                        OpKind::Drop {
                            root: Root::Value(rv),
                            path,
                            glue: DropGlue::Direct(drop_ref),
                        } if *rv == v
                            && path.first() == Some(&Proj::Deref)
                            && !path_uses_value(path, v) =>
                        {
                            if path[1..].iter().any(|p| matches!(p, Proj::Deref)) {
                                // Drops an inner loaded pointer target (separate allocation).
                            } else if let Some(callee_str) = interns.str(drop_ref.link_name) {
                                deps.insert(FieldRefCallDep {
                                    callee: JsName::new(callee_str.to_owned()),
                                    arg_idx: 0,
                                    needs_no_ret: false,
                                });
                            } else {
                                return false;
                            }
                        }
                        OpKind::CellStore { cell, v: val } if *val == v => {
                            let Some(Some(reads)) =
                                uses.cell_safe_direct_reads.get(cell.0 as usize)
                            else {
                                return false;
                            };
                            if seen_cells_direct.insert(*cell) {
                                queue.extend(reads.iter().map(|&l| (l, AddrTrackState::DirectRef)));
                            }
                        }
                        OpKind::BorrowView {
                            root: Root::Value(rv),
                            path,
                            ..
                        }
                        | OpKind::RawView {
                            root: Root::Value(rv),
                            path,
                            ..
                        } if *rv == v
                            && path.first() == Some(&Proj::Deref)
                            && !path_uses_value(path, v) =>
                        {
                            if path[1..].iter().any(|p| matches!(p, Proj::Deref)) {
                                // Dereferences an inner loaded pointer (separate allocation).
                            } else if let Some(r) = op.result {
                                queue.push((r, AddrTrackState::DirectRef));
                            }
                        }
                        OpKind::Field { base, .. }
                            if *base == v
                                && matches!(
                                    func.ty(v).and_then(|t| table.get(t)).map(|d| &d.kind),
                                    Some(TypeKind::Adt { .. })
                                ) =>
                        {
                            if let Some(r) = op.result {
                                let Some(r_ty) = func.ty(r) else {
                                    return false;
                                };
                                if is_ref_or_raw_ptr(table, r_ty) {
                                    queue.push((r, AddrTrackState::DirectRef));
                                } else if ty_may_contain_ptr(table, r_ty) {
                                    queue.push((r, AddrTrackState::WrappedInAgg));
                                }
                            }
                        }
                        OpKind::Aggregate { ty, .. } => {
                            let Some(next) =
                                aggregate_track_state(table, *ty, AddrTrackState::DirectRef)
                            else {
                                return false;
                            };
                            if let Some(r) = op.result {
                                queue.push((r, next));
                            }
                        }
                        OpKind::Binary {
                            op: BinaryOp::Offset,
                            l,
                            r: rhs,
                            ..
                        } if *l == v
                            && *rhs != v
                            && func.ty(v).is_some_and(|ty| value::is_raw(table, ty)) =>
                        {
                            if let Some(r) = op.result {
                                queue.push((r, AddrTrackState::DirectRef));
                            }
                        }
                        OpKind::SliceView { ptr, len }
                            if *ptr == v
                                && *len != v
                                && func.ty(v).is_some_and(|ty| value::is_raw(table, ty)) =>
                        {
                            if let Some(r) = op.result {
                                queue.push((r, AddrTrackState::DirectRef));
                            }
                        }
                        OpKind::Cast {
                            kind: CastKind::Subtype,
                            v: u,
                            ..
                        } if *u == v => {
                            if let Some(r) = op.result {
                                queue.push((r, AddrTrackState::DirectRef));
                            }
                        }
                        OpKind::Cast {
                            kind: CastKind::PointerCoercion,
                            v: u,
                            from,
                            to,
                        } if *u == v
                            && !target_is_dynamic(table, *to)
                            && (is_addr_free_same_raw_ptr_cast(table, *from, *to)
                                || (value::is_raw(table, *from) == value::is_raw(table, *to)
                                    && is_array_to_slice_coercion(table, *from, *to))) =>
                        {
                            if let Some(r) = op.result {
                                queue.push((r, AddrTrackState::DirectRef));
                            }
                        }
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr | CastKind::PointerCoercion,
                            v: u,
                            from,
                            to,
                        } if *u == v
                            && single_field_ref_to_raw_wrapper(table, *from, *to).is_some() =>
                        {
                            let Some(wrapper_ty) =
                                single_field_ref_to_raw_wrapper(table, *from, *to)
                            else {
                                return false;
                            };
                            let Some(r) = op.result else {
                                return false;
                            };
                            let Some(peeled_uses) =
                                collect_wrapper_peel_uses(uses, table, r, wrapper_ty)
                            else {
                                return false;
                            };
                            for pr in peeled_uses {
                                queue.push((pr, AddrTrackState::DirectRef));
                            }
                        }
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr | CastKind::Transmute,
                            v: u,
                            from,
                            to,
                        } if *u == v && is_addr_free_same_raw_ptr_cast(table, *from, *to) => {
                            if let Some(r) = op.result {
                                queue.push((r, AddrTrackState::DirectRef));
                            }
                        }
                        OpKind::Intrinsic { name, args, .. }
                            if is_select_unpredictable_branch(interns, *name, args, v) =>
                        {
                            if let Some(r) = op.result {
                                queue.push((r, AddrTrackState::DirectRef));
                            }
                        }
                        OpKind::Intrinsic { name, args, .. }
                            if is_addr_free_intrinsic(interns, *name, args, v) => {}
                        OpKind::Call {
                            callee,
                            args,
                            semantic,
                            ..
                        } => {
                            if !handle_call_dep(
                                uses,
                                func,
                                table,
                                interns,
                                op.result,
                                callee,
                                args,
                                semantic,
                                v,
                                AddrTrackState::DirectRef,
                                allow_return,
                                depth,
                                deps,
                                &mut queue,
                            ) {
                                return false;
                            }
                        }
                        _ => return false,
                    },
                    AddrTrackState::RefToWrappedAgg => match &op.kind {
                        OpKind::Copy(u) | OpKind::Move(u) if *u == v => {
                            if let Some(r) = op.result {
                                queue.push((r, AddrTrackState::RefToWrappedAgg));
                            }
                        }
                        OpKind::Deref(ptr) if *ptr == v => {
                            if let Some(r) = op.result {
                                let Some(r_ty) = func.ty(r) else {
                                    return false;
                                };
                                if is_ref_or_raw_ptr(table, r_ty) {
                                    queue.push((r, AddrTrackState::DirectRef));
                                } else if ty_may_contain_ptr(table, r_ty) {
                                    queue.push((r, AddrTrackState::WrappedInAgg));
                                }
                            }
                        }
                        OpKind::StoreThrough { ptr, v: val } if *ptr == v && *val != v => {}
                        OpKind::Discriminant(base) | OpKind::SetDiscriminant { base, .. }
                            if *base == v => {}
                        OpKind::Unary {
                            op: UnaryOp::PtrMetadata,
                            v: u,
                            ..
                        } if *u == v => {}
                        OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        } => {}
                        OpKind::Drop {
                            root: root @ Root::Value(rv),
                            path,
                            glue: DropGlue::Direct(drop_ref),
                        } if *rv == v && !path_uses_value(path, v) => {
                            let derefs = path.iter().filter(|p| matches!(p, Proj::Deref)).count();
                            if derefs == 0 || derefs >= 3 {
                                // 0 derefs drops the reference itself (no-op); >= 3 drops a
                                // separate allocation loaded through the tracked reference.
                            } else if derefs == 2 {
                                let Some(callee_str) = interns.str(drop_ref.link_name) else {
                                    return false;
                                };
                                deps.insert(FieldRefCallDep {
                                    callee: JsName::new(callee_str.to_owned()),
                                    arg_idx: 0,
                                    needs_no_ret: false,
                                });
                            } else {
                                let need_deep = match projected_place_ty(func, table, *root, path) {
                                    Some(dt) => ty_may_contain_ptr(table, dt),
                                    None => true,
                                };
                                if need_deep {
                                    let Some(callee_str) = interns.str(drop_ref.link_name) else {
                                        return false;
                                    };
                                    deps.insert(FieldRefCallDep {
                                        callee: JsName::new(callee_str.to_owned()),
                                        arg_idx: DEEP_PARAM0_SLOT as u8,
                                        needs_no_ret: false,
                                    });
                                }
                            }
                        }
                        OpKind::CellStore { cell, v: val } if *val == v => {
                            let Some(Some(reads)) =
                                uses.cell_safe_direct_reads.get(cell.0 as usize)
                            else {
                                return false;
                            };
                            if seen_cells_ref_wrapped.insert(*cell) {
                                queue.extend(
                                    reads.iter().map(|&l| (l, AddrTrackState::RefToWrappedAgg)),
                                );
                            }
                        }
                        OpKind::BorrowView {
                            root: Root::Value(rv),
                            path,
                            ..
                        }
                        | OpKind::RawView {
                            root: Root::Value(rv),
                            path,
                            ..
                        } if *rv == v
                            && path.first() == Some(&Proj::Deref)
                            && !path_uses_value(path, v) =>
                        {
                            let derefs = path.iter().filter(|p| matches!(p, Proj::Deref)).count();
                            if derefs >= 3 {
                                // Dereferences a separate allocation beyond the tracked ref.
                            } else if derefs == 2 {
                                if let Some(r) = op.result {
                                    queue.push((r, AddrTrackState::DirectRef));
                                }
                            } else if let Some(r) = op.result {
                                let Some(r_ty) = func.ty(r) else {
                                    return false;
                                };
                                let needs_track = value::pointee_of(table, table.peeled(r_ty))
                                    .is_none_or(|pt| ty_may_contain_ptr(table, pt));
                                if needs_track {
                                    queue.push((r, AddrTrackState::RefToWrappedAgg));
                                }
                            }
                        }
                        OpKind::Cast {
                            kind: CastKind::Subtype,
                            v: u,
                            ..
                        } if *u == v => {
                            if let Some(r) = op.result {
                                queue.push((r, AddrTrackState::RefToWrappedAgg));
                            }
                        }
                        OpKind::Cast {
                            kind:
                                CastKind::PointerCoercion | CastKind::PtrToPtr | CastKind::Transmute,
                            v: u,
                            from,
                            to,
                        } if *u == v
                            && !target_is_dynamic(table, *to)
                            && is_ref_or_raw_ptr(table, *from)
                            && is_ref_or_raw_ptr(table, *to)
                            && value::pointee_of(table, table.peeled(*from))
                                .zip(value::pointee_of(table, table.peeled(*to)))
                                .is_some_and(|(fp, tp)| same_repr_pointee(table, fp, tp)) =>
                        {
                            if let Some(r) = op.result {
                                queue.push((r, AddrTrackState::RefToWrappedAgg));
                            }
                        }
                        OpKind::Intrinsic { name, args, .. }
                            if is_select_unpredictable_branch(interns, *name, args, v) =>
                        {
                            if let Some(r) = op.result {
                                queue.push((r, AddrTrackState::RefToWrappedAgg));
                            }
                        }
                        OpKind::Intrinsic { name, args, .. }
                            if matches!(
                                interns.str(*name),
                                Some("read_via_copy" | "volatile_load" | "unaligned_volatile_load")
                            ) && args.len() == 1
                                && args[0] == v =>
                        {
                            if let Some(r) = op.result {
                                let Some(r_ty) = func.ty(r) else {
                                    return false;
                                };
                                if is_ref_or_raw_ptr(table, r_ty) {
                                    queue.push((r, AddrTrackState::DirectRef));
                                } else if ty_may_contain_ptr(table, r_ty) {
                                    queue.push((r, AddrTrackState::WrappedInAgg));
                                }
                            }
                        }
                        OpKind::Intrinsic { name, .. }
                            if matches!(
                                interns.str(*name),
                                Some(
                                    "forget"
                                        | "needs_drop"
                                        | "discriminant_value"
                                        | "size_of_val"
                                        | "align_of_val"
                                )
                            ) => {}
                        OpKind::Call {
                            callee,
                            args,
                            semantic,
                            ..
                        } => {
                            if !handle_call_dep(
                                uses,
                                func,
                                table,
                                interns,
                                op.result,
                                callee,
                                args,
                                semantic,
                                v,
                                AddrTrackState::RefToWrappedAgg,
                                allow_return,
                                depth,
                                deps,
                                &mut queue,
                            ) {
                                return false;
                            }
                        }
                        _ => return false,
                    },
                },
            }
        }
    }
    true
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal worklist helper threading per-function use tables, call operands, and dependency accumulator"
)]
fn handle_call_dep(
    uses: &FnRefUses<'_>,
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    result: Option<ValueId>,
    callee: &RCallee,
    args: &[ValueId],
    semantic: &CallSemantic,
    v: ValueId,
    input_state: AddrTrackState,
    allow_return: bool,
    depth: u8,
    deps: &mut BTreeSet<FieldRefCallDep>,
    queue: &mut Vec<(ValueId, AddrTrackState)>,
) -> bool {
    if matches!(callee, RCallee::Indirect { function, .. } if *function == v) {
        return false;
    }
    let mut std_may_ret = false;
    let mut direct_arg_indices: Vec<u8> = Vec::new();
    let mut matched_arg = false;
    for (arg_idx, &arg) in args.iter().enumerate() {
        if arg != v {
            continue;
        }
        matched_arg = true;
        match semantic {
            CallSemantic::Standard(std_op) => {
                let mode = match input_state {
                    AddrTrackState::DirectRef => std_op_addr_free_arg_mode(*std_op, arg_idx),
                    AddrTrackState::RefToWrappedAgg if arg_idx == 0 => {
                        std_op_deep_param0_addr_mode(*std_op)
                    }
                    AddrTrackState::WrappedInAgg | AddrTrackState::RefToWrappedAgg => {
                        StdOpArgAddrMode::MayObserveOrEscape
                    }
                };
                match mode {
                    StdOpArgAddrMode::NoAddrNoRet => {}
                    StdOpArgAddrMode::NoAddrMayRet => {
                        std_may_ret = true;
                    }
                    StdOpArgAddrMode::MayObserveOrEscape => {
                        if is_ever_intercepted_std_op(*std_op) {
                            return false;
                        }
                        if input_state == AddrTrackState::RefToWrappedAgg {
                            if arg_idx != 0 {
                                return false;
                            }
                            direct_arg_indices.push(DEEP_PARAM0_SLOT as u8);
                        } else {
                            if arg_idx >= DEEP_PARAM0_SLOT {
                                return false;
                            }
                            direct_arg_indices.push(arg_idx as u8);
                        }
                    }
                }
            }
            CallSemantic::Ordinary => {
                if input_state == AddrTrackState::RefToWrappedAgg {
                    if arg_idx != 0 {
                        return false;
                    }
                    direct_arg_indices.push(DEEP_PARAM0_SLOT as u8);
                } else {
                    if arg_idx >= DEEP_PARAM0_SLOT {
                        return false;
                    }
                    direct_arg_indices.push(arg_idx as u8);
                }
            }
            CallSemantic::GlobalAllocator | CallSemantic::RawParts | CallSemantic::Host(_) => {
                return false;
            }
        }
    }
    if !matched_arg {
        return false;
    }

    let result_state = match result {
        None => None,
        Some(r) => {
            let Some(r_ty) = func.ty(r) else {
                return false;
            };
            if is_ref_or_raw_ptr(table, r_ty) {
                Some((r, AddrTrackState::DirectRef))
            } else if ty_may_contain_ptr(table, r_ty) {
                Some((r, AddrTrackState::WrappedInAgg))
            } else {
                None
            }
        }
    };

    if std_may_ret {
        if let Some((r, st)) = result_state {
            queue.push((r, st));
        }
    }

    if direct_arg_indices.is_empty() {
        return true;
    }

    let RCallee::Direct { link_name, .. } = callee else {
        return false;
    };
    let Some(callee_str) = interns.str(*link_name) else {
        return false;
    };

    let needs_no_ret = match result_state {
        None => false,
        Some((r, st)) => {
            if depth < MAX_SPECULATIVE_CALL_DEPTH {
                let mut sub_deps = BTreeSet::new();
                if collect_addr_free_ref_deps(
                    uses,
                    func,
                    table,
                    interns,
                    r,
                    st,
                    allow_return,
                    depth + 1,
                    &mut sub_deps,
                ) {
                    deps.extend(sub_deps);
                    false
                } else {
                    true
                }
            } else {
                true
            }
        }
    };

    for arg_idx in direct_arg_indices {
        deps.insert(FieldRefCallDep {
            callee: JsName::new(callee_str.to_owned()),
            arg_idx,
            needs_no_ret,
        });
    }
    true
}

fn extract_addr_free_ref_deps(
    uses: &FnRefUses<'_>,
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    seed: ValueId,
    seed_state: AddrTrackState,
    allow_return: bool,
) -> Option<Vec<FieldRefCallDep>> {
    let mut deps = BTreeSet::new();
    collect_addr_free_ref_deps(
        uses,
        func,
        table,
        interns,
        seed,
        seed_state,
        allow_return,
        0,
        &mut deps,
    )
    .then(|| canonicalize_field_ref_deps(deps))
}

/// Extracts partition-serializable address-free parameter summaries for a single JIR function.
pub(super) fn extract_func_addr_free_ref_param_summaries(
    item: &LinkItem,
    func: &Func,
    interns: &Interns,
) -> Vec<FieldRefParamSummary> {
    if item.kind != ItemKind::Fn {
        return Vec::new();
    }
    if matches!(
        item.jir.semantic(),
        Some(BodySemantic::Standard(op)) if is_ever_intercepted_std_op(op)
    ) {
        return Vec::new();
    }
    let table = &interns.types;
    let mut candidate_params: Vec<(usize, ValueId, AddrTrackState)> = Vec::new();
    for (i, &param) in func.params().iter().take(DEEP_PARAM0_SLOT).enumerate() {
        let Some(ty) = func.ty(param) else {
            continue;
        };
        if is_ref_or_raw_ptr(table, ty) {
            candidate_params.push((i, param, AddrTrackState::DirectRef));
            if i == 0
                && value::pointee_of(table, table.peeled(ty))
                    .is_some_and(|pt| ty_may_contain_ptr(table, pt))
            {
                candidate_params.push((DEEP_PARAM0_SLOT, param, AddrTrackState::RefToWrappedAgg));
            }
        } else if ty_may_contain_ptr(table, ty) {
            candidate_params.push((i, param, AddrTrackState::WrappedInAgg));
        }
    }
    if candidate_params.is_empty() {
        return Vec::new();
    }
    let uses = FnRefUses::build(func);
    let mut out = Vec::new();
    for (slot_idx, param, seed_state) in candidate_params {
        let Some(deps_may_ret) =
            extract_addr_free_ref_deps(&uses, func, table, interns, param, seed_state, true)
        else {
            continue;
        };
        let deps_no_ret =
            extract_addr_free_ref_deps(&uses, func, table, interns, param, seed_state, false);
        out.push(FieldRefParamSummary {
            param_idx: slot_idx as u8,
            deps_may_ret,
            deps_no_ret,
        });
    }
    out
}

/// Solves the whole-program monotone greatest fixpoint over extracted per-function summaries.
pub(super) fn solve_addr_free_ref_params_from_summaries<'a>(
    items: impl IntoIterator<Item = (&'a JsName, &'a [FieldRefParamSummary])>,
) -> AddrFreeRefParams {
    let solved = solve_safe_field_ref_params_from_summaries(items);
    AddrFreeRefParams {
        no_addr_no_ret: solved.no_raw_no_ret,
        no_addr_may_ret: solved.no_raw_may_ret,
    }
}

/// Computes the whole-program [`AddrFreeRefParams`] over reachable JIR items in parallel, using
/// the exact same summary extractor and greatest-fixpoint solver as ThinLTO `partition_facts`.
pub(super) fn compute_addr_free_ref_params(
    jir_items: &[(&JsName, &LinkItem, &Func, &Interns)],
) -> AddrFreeRefParams {
    if jir_items.is_empty() {
        return AddrFreeRefParams::default();
    }
    let n_chunks = (crate::par::num_threads() * 4).clamp(1, jir_items.len());
    let chunk_size = jir_items.len().div_ceil(n_chunks);
    let chunks: Vec<std::ops::Range<usize>> = (0..jir_items.len())
        .step_by(chunk_size)
        .map(|start| start..(start + chunk_size).min(jir_items.len()))
        .collect();
    let partials: Vec<Vec<(&JsName, Vec<FieldRefParamSummary>)>> = crate::par::map(&chunks, |r| {
        let mut local = Vec::new();
        for &(name, item, func, interns) in &jir_items[r.clone()] {
            let params = extract_func_addr_free_ref_param_summaries(item, func, interns);
            if !params.is_empty() {
                local.push((name, params));
            }
        }
        local
    });
    let extracted: Vec<(&JsName, Vec<FieldRefParamSummary>)> =
        partials.into_iter().flatten().collect();
    solve_addr_free_ref_params_from_summaries(
        extracted.iter().map(|(name, ps)| (*name, ps.as_slice())),
    )
}

#[cfg(test)]
#[expect(
    clippy::too_many_lines,
    reason = "unit test builds synthetic multi-function JIR fixture covering positive and adversarial cases"
)]
mod tests {
    use std::num::NonZeroU64;
    use std::sync::Arc;

    use mires_jir_ssa::repr::{
        Carrier, CellDef, CellId, Func, Op, OpKind, Proj, RBlock, RCallee, RTerm, Root, ValueDef,
        ValueId,
    };
    use mires_object::index_vec::IndexVec;
    use mires_object::item::AllocatorProvider;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::{CallerLocation, OriginId, OriginTable};
    use mires_object::jir::semantic::{
        AbiSignature, BinaryOp, Body, BodySemantic, CallSemantic, CastKind, DefinitionId, FnBody,
        ItemId, Signature, StandardOperation,
    };
    use mires_object::jir::summary::ItemSummary;
    use mires_object::jir::types::{
        AdtKind, AdtMeta, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, LayoutFacts,
        PointerForm, TypeDescriptor, TypeId, TypeKind,
    };
    use mires_object::object::{ItemKind, Linkage};

    use super::*;
    use crate::item::LinkJir;

    const O: OriginId = OriginId(0);

    fn vdef(ty: TypeId) -> ValueDef {
        ValueDef {
            ty,
            origin: O,
            carrier: Carrier::Baseline,
        }
    }

    fn mk_item(name: &str, interns: Arc<Interns>, local_hash: u64) -> LinkItem {
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 7,
                local_hash,
            },
            instantiation: 0,
        };
        let body = Body::Function(FnBody {
            item: item_id,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: Vec::new(),
                result: TypeId(1),
                abi: AbiSignature::default(),
            },
        });
        let summary = ItemSummary::synthetic_available(JsName::from(name), Some(item_id));
        let jir = LinkJir::from_decoded(
            summary,
            body,
            OriginTable::empty(mires_object::jir::interns::StrId(0)),
            interns,
        );
        LinkItem {
            name: JsName::from(name),
            kind: ItemKind::Fn,
            crate_name: "app".to_owned(),
            debug_path: format!("app::{name}"),
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            synthesized: None,
            map: Default::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: AllocatorProvider::Default,
            jir,
        }
    }

    fn mk_fn(
        local_hash: u64,
        args: Vec<TypeId>,
        result: TypeId,
        cells: Vec<CellDef>,
        values: Vec<ValueDef>,
        ops: Vec<Op>,
        term: RTerm,
    ) -> Func {
        let params: Vec<ValueId> = (0..args.len()).map(|i| ValueId(i as u32)).collect();
        Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 7,
                    local_hash,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: args,
                result,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::from(cells),
            values: IndexVec::from(values),
            blocks: IndexVec::from(vec![RBlock {
                params,
                plain_ops: ops,
                term,
            }]),
        }
    }

    #[test]
    fn addr_free_ref_params_soundness_and_precision_matrix() {
        let mut interns = Interns::default();
        let s_inner = interns.intern_str("Inner");
        let s_wrap = interns.intern_str("Wrap");
        let s_x = interns.intern_str("x");
        let s_r = interns.intern_str("r");
        let s_fn_pure = interns.intern_str("pure_read");
        let s_fn_addr = interns.intern_str("obs_addr");
        let s_fn_rec_ok = interns.intern_str("rec_ok");
        let s_fn_rec_bad = interns.intern_str("rec_bad");

        let t_unit = TypeId(1);
        let t_u32 = TypeId(2);
        let t_usize = TypeId(3);
        let t_u8 = TypeId(4);
        let t_inner = TypeId(10);
        let t_ref_inner = TypeId(11);
        let t_raw_inner = TypeId(12);
        let t_raw_u8 = TypeId(13);
        let t_arr_u32 = TypeId(14);
        let t_raw_arr_u32 = TypeId(15);
        let t_raw_u32 = TypeId(16);
        let t_wrap_ref = TypeId(17);
        let t_ref_ref_inner = TypeId(18);

        let desc = |id, kind: TypeKind, size: u64, align: u64, indirect, peeled, ptr_form| {
            let int = match &kind {
                TypeKind::Integer { signed, width } => Some(IntFacts {
                    signed: *signed,
                    width: *width,
                }),
                _ => None,
            };
            TypeDescriptor {
                id,
                name: None,
                kind,
                layout: LayoutFacts::sized(size, NonZeroU64::new(align.max(1)).unwrap()),
                js: JsFacts {
                    int,
                    is_indirect: indirect,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled,
                    unsized_tail: None,
                    enum_repr: None,
                    pointer_form: ptr_form,
                    byte_element: false,
                    fields: Vec::new(),
                },
            }
        };

        interns.types.insert(desc(
            t_unit,
            TypeKind::Tuple(Vec::new()),
            0,
            1,
            false,
            t_unit,
            None,
        ));
        interns.types.insert(desc(
            t_u32,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            4,
            false,
            t_u32,
            None,
        ));
        interns.types.insert(desc(
            t_usize,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            4,
            false,
            t_usize,
            None,
        ));
        interns.types.insert(desc(
            t_u8,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
            1,
            false,
            t_u8,
            None,
        ));
        interns.types.insert(desc(
            t_inner,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: 1,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: s_inner,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Name(s_x),
                        ty: t_u32,
                        offset: 0,
                    }],
                },
                meta: AdtMeta::default(),
            },
            8,
            4,
            true,
            t_inner,
            None,
        ));
        interns.types.insert(desc(
            t_ref_inner,
            TypeKind::Reference {
                pointee: t_inner,
                mutable: false,
            },
            4,
            4,
            false,
            t_ref_inner,
            Some(PointerForm::Slot),
        ));
        interns.types.insert(desc(
            t_raw_inner,
            TypeKind::RawPointer {
                pointee: t_inner,
                mutable: false,
            },
            4,
            4,
            false,
            t_raw_inner,
            Some(PointerForm::Slot),
        ));
        interns.types.insert(desc(
            t_raw_u8,
            TypeKind::RawPointer {
                pointee: t_u8,
                mutable: false,
            },
            4,
            4,
            false,
            t_raw_u8,
            Some(PointerForm::Slot),
        ));
        interns.types.insert(desc(
            t_arr_u32,
            TypeKind::Array {
                element: t_u32,
                length: 4,
            },
            16,
            4,
            true,
            t_arr_u32,
            None,
        ));
        interns.types.insert(desc(
            t_raw_arr_u32,
            TypeKind::RawPointer {
                pointee: t_arr_u32,
                mutable: false,
            },
            4,
            4,
            false,
            t_raw_arr_u32,
            Some(PointerForm::Slot),
        ));
        interns.types.insert(desc(
            t_raw_u32,
            TypeKind::RawPointer {
                pointee: t_u32,
                mutable: false,
            },
            4,
            4,
            false,
            t_raw_u32,
            Some(PointerForm::Slot),
        ));
        interns.types.insert(desc(
            t_wrap_ref,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: 2,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: s_wrap,
                    fields: vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_r),
                            ty: t_ref_inner,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_x),
                            ty: t_u32,
                            offset: 4,
                        },
                    ],
                },
                meta: AdtMeta::default(),
            },
            8,
            4,
            true,
            t_wrap_ref,
            None,
        ));
        interns.types.insert(desc(
            t_ref_ref_inner,
            TypeKind::Reference {
                pointee: t_ref_inner,
                mutable: true,
            },
            4,
            4,
            false,
            t_ref_ref_inner,
            Some(PointerForm::Slot),
        ));

        let shared = Arc::new(interns);
        let direct_callee = |local_hash, link_name| RCallee::Direct {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 7,
                    local_hash,
                },
                instantiation: 0,
            },
            link_name,
        };

        // 1. pure_read(p: &Inner) -> u32: Deref only => NoAddrNoRet
        let f_pure = mk_fn(
            1,
            vec![t_ref_inner],
            t_unit,
            Vec::new(),
            vec![vdef(t_ref_inner), vdef(t_inner)],
            vec![Op::value(ValueId(1), O, OpKind::Deref(ValueId(0)))],
            RTerm::Return(None),
        );
        // 2. ret_ref(p: &Inner) -> &Inner: returns p => NoAddrMayRet (NOT NoAddrNoRet)
        let f_ret = mk_fn(
            2,
            vec![t_ref_inner],
            t_ref_inner,
            Vec::new(),
            vec![vdef(t_ref_inner)],
            Vec::new(),
            RTerm::Return(Some(ValueId(0))),
        );
        // 3. obs_addr(p: &Inner) -> usize: PtrToInt => MayObserveOrEscape
        let f_addr = mk_fn(
            3,
            vec![t_ref_inner],
            t_usize,
            Vec::new(),
            vec![vdef(t_ref_inner), vdef(t_usize)],
            vec![Op::value(
                ValueId(1),
                O,
                OpKind::Cast {
                    kind: CastKind::PointerExposeProvenance,
                    v: ValueId(0),
                    from: t_ref_inner,
                    to: t_usize,
                },
            )],
            RTerm::Return(Some(ValueId(1))),
        );
        // 4. ref_to_raw_fail(p: &Inner): Cast(&Inner -> *const Inner) => MayObserveOrEscape
        let f_ref_to_raw = mk_fn(
            4,
            vec![t_ref_inner],
            t_unit,
            Vec::new(),
            vec![vdef(t_ref_inner), vdef(t_raw_inner), vdef(t_inner)],
            vec![
                Op::value(
                    ValueId(1),
                    O,
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(0),
                        from: t_ref_inner,
                        to: t_raw_inner,
                    },
                ),
                Op::value(ValueId(2), O, OpKind::Deref(ValueId(1))),
            ],
            RTerm::Return(None),
        );
        // 5. store_escape(dst: &mut &Inner, src: &Inner): *dst = src => dst is NoAddrNoRet, src fails
        let f_store_escape = mk_fn(
            5,
            vec![t_ref_ref_inner, t_ref_inner],
            t_unit,
            Vec::new(),
            vec![vdef(t_ref_ref_inner), vdef(t_ref_inner)],
            vec![Op::effect(
                O,
                OpKind::StoreThrough {
                    ptr: ValueId(0),
                    v: ValueId(1),
                },
            )],
            RTerm::Return(None),
        );
        // 6. cell_deref_ok(p: &Inner): CellStore + BorrowView(Cell(0), [Deref]) + Deref => NoAddrNoRet
        let f_cell_deref_ok = mk_fn(
            6,
            vec![t_ref_inner],
            t_unit,
            vec![CellDef {
                ty: t_ref_inner,
                origin: O,
                boxed: false,
            }],
            vec![vdef(t_ref_inner), vdef(t_ref_inner), vdef(t_inner)],
            vec![
                Op::effect(O, OpKind::CellAlloc(CellId(0))),
                Op::effect(
                    O,
                    OpKind::CellStore {
                        cell: CellId(0),
                        v: ValueId(0),
                    },
                ),
                Op::value(
                    ValueId(1),
                    O,
                    OpKind::BorrowView {
                        root: Root::Cell(CellId(0)),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                ),
                Op::value(ValueId(2), O, OpKind::Deref(ValueId(1))),
            ],
            RTerm::Return(None),
        );
        // 7. cell_addr_taken(p: &Inner): CellStore + BorrowView(Cell(0), []) => MayObserveOrEscape
        let f_cell_addr_taken = mk_fn(
            7,
            vec![t_ref_inner],
            t_unit,
            vec![CellDef {
                ty: t_ref_inner,
                origin: O,
                boxed: false,
            }],
            vec![vdef(t_ref_inner), vdef(t_ref_ref_inner)],
            vec![
                Op::effect(O, OpKind::CellAlloc(CellId(0))),
                Op::effect(
                    O,
                    OpKind::CellStore {
                        cell: CellId(0),
                        v: ValueId(0),
                    },
                ),
                Op::value(
                    ValueId(1),
                    O,
                    OpKind::BorrowView {
                        root: Root::Cell(CellId(0)),
                        path: Vec::new(),
                        mutable: false,
                    },
                ),
            ],
            RTerm::Return(None),
        );
        // 8. wrap_ok(w: Wrap) -> WrappedInAgg field 0 passed to pure_read => NoAddrNoRet
        let f_wrap_ok = mk_fn(
            8,
            vec![t_wrap_ref],
            t_unit,
            Vec::new(),
            vec![vdef(t_wrap_ref), vdef(t_ref_inner)],
            vec![
                Op::value(
                    ValueId(1),
                    O,
                    OpKind::Field {
                        base: ValueId(0),
                        variant: None,
                        field: 0,
                    },
                ),
                Op::effect(
                    O,
                    OpKind::Call {
                        callee: direct_callee(1, s_fn_pure),
                        args: vec![ValueId(1)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ),
            ],
            RTerm::Return(None),
        );
        // 9. wrap_bad(w: Wrap) -> WrappedInAgg field 0 passed to obs_addr => MayObserveOrEscape
        let f_wrap_bad = mk_fn(
            9,
            vec![t_wrap_ref],
            t_unit,
            Vec::new(),
            vec![vdef(t_wrap_ref), vdef(t_ref_inner), vdef(t_usize)],
            vec![
                Op::value(
                    ValueId(1),
                    O,
                    OpKind::Field {
                        base: ValueId(0),
                        variant: None,
                        field: 0,
                    },
                ),
                Op::value(
                    ValueId(2),
                    O,
                    OpKind::Call {
                        callee: direct_callee(3, s_fn_addr),
                        args: vec![ValueId(1)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ),
            ],
            RTerm::Return(None),
        );
        // 10. raw_arr_offset_ok(p: *const [u32; 4], idx: usize): PtrToPtr(*[u32;4]->*u32) + Offset + Deref => NoAddrNoRet
        let f_raw_arr_ok = mk_fn(
            10,
            vec![t_raw_arr_u32, t_usize],
            t_unit,
            Vec::new(),
            vec![
                vdef(t_raw_arr_u32),
                vdef(t_usize),
                vdef(t_raw_u32),
                vdef(t_raw_u32),
                vdef(t_u32),
            ],
            vec![
                Op::value(
                    ValueId(2),
                    O,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: t_raw_arr_u32,
                        to: t_raw_u32,
                    },
                ),
                Op::value(
                    ValueId(3),
                    O,
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: ValueId(2),
                        r: ValueId(1),
                        ty: t_raw_u32,
                    },
                ),
                Op::value(ValueId(4), O, OpKind::Deref(ValueId(3))),
            ],
            RTerm::Return(None),
        );
        // 11. raw_cross_type_fail(p: *const Inner): PtrToPtr(*const Inner -> *const u8) => MayObserveOrEscape
        let f_raw_cross_fail = mk_fn(
            11,
            vec![t_raw_inner],
            t_unit,
            Vec::new(),
            vec![vdef(t_raw_inner), vdef(t_raw_u8), vdef(t_u8)],
            vec![
                Op::value(
                    ValueId(1),
                    O,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: t_raw_inner,
                        to: t_raw_u8,
                    },
                ),
                Op::value(ValueId(2), O, OpKind::Deref(ValueId(1))),
            ],
            RTerm::Return(None),
        );
        // 12 & 13. Self-recursive pure vs self-recursive addr-observing
        let f_rec_ok = mk_fn(
            12,
            vec![t_ref_inner],
            t_unit,
            Vec::new(),
            vec![vdef(t_ref_inner)],
            vec![Op::effect(
                O,
                OpKind::Call {
                    callee: direct_callee(12, s_fn_rec_ok),
                    args: vec![ValueId(0)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            )],
            RTerm::Return(None),
        );
        let f_rec_bad = mk_fn(
            13,
            vec![t_ref_inner],
            t_unit,
            Vec::new(),
            vec![vdef(t_ref_inner), vdef(t_usize)],
            vec![
                Op::effect(
                    O,
                    OpKind::Call {
                        callee: direct_callee(13, s_fn_rec_bad),
                        args: vec![ValueId(0)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ),
                Op::value(
                    ValueId(1),
                    O,
                    OpKind::Call {
                        callee: direct_callee(3, s_fn_addr),
                        args: vec![ValueId(0)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ),
            ],
            RTerm::Return(None),
        );

        let entries: Vec<(JsName, LinkItem, Func)> = vec![
            (
                JsName::from("pure_read"),
                mk_item("pure_read", shared.clone(), 1),
                f_pure,
            ),
            (
                JsName::from("ret_ref"),
                mk_item("ret_ref", shared.clone(), 2),
                f_ret,
            ),
            (
                JsName::from("obs_addr"),
                mk_item("obs_addr", shared.clone(), 3),
                f_addr,
            ),
            (
                JsName::from("ref_to_raw_fail"),
                mk_item("ref_to_raw_fail", shared.clone(), 4),
                f_ref_to_raw,
            ),
            (
                JsName::from("store_escape"),
                mk_item("store_escape", shared.clone(), 5),
                f_store_escape,
            ),
            (
                JsName::from("cell_deref_ok"),
                mk_item("cell_deref_ok", shared.clone(), 6),
                f_cell_deref_ok,
            ),
            (
                JsName::from("cell_addr_taken"),
                mk_item("cell_addr_taken", shared.clone(), 7),
                f_cell_addr_taken,
            ),
            (
                JsName::from("wrap_ok"),
                mk_item("wrap_ok", shared.clone(), 8),
                f_wrap_ok,
            ),
            (
                JsName::from("wrap_bad"),
                mk_item("wrap_bad", shared.clone(), 9),
                f_wrap_bad,
            ),
            (
                JsName::from("raw_arr_ok"),
                mk_item("raw_arr_ok", shared.clone(), 10),
                f_raw_arr_ok,
            ),
            (
                JsName::from("raw_cross_fail"),
                mk_item("raw_cross_fail", shared.clone(), 11),
                f_raw_cross_fail,
            ),
            (
                JsName::from("rec_ok"),
                mk_item("rec_ok", shared.clone(), 12),
                f_rec_ok,
            ),
            (
                JsName::from("rec_bad"),
                mk_item("rec_bad", shared.clone(), 13),
                f_rec_bad,
            ),
        ];
        let refs: Vec<(&JsName, &LinkItem, &Func, &Interns)> = entries
            .iter()
            .map(|(n, it, f)| (n, it, f, shared.as_ref()))
            .collect();
        let solved = compute_addr_free_ref_params(&refs);

        assert_eq!(solved.lookup("pure_read", 0), StdOpArgAddrMode::NoAddrNoRet);
        assert_eq!(solved.lookup("ret_ref", 0), StdOpArgAddrMode::NoAddrMayRet);
        assert_eq!(
            solved.lookup("obs_addr", 0),
            StdOpArgAddrMode::MayObserveOrEscape
        );
        assert_eq!(
            solved.lookup("ref_to_raw_fail", 0),
            StdOpArgAddrMode::MayObserveOrEscape
        );
        assert_eq!(
            solved.lookup("store_escape", 0),
            StdOpArgAddrMode::NoAddrNoRet
        );
        assert_eq!(
            solved.lookup("store_escape", 1),
            StdOpArgAddrMode::MayObserveOrEscape
        );
        assert_eq!(
            solved.lookup("cell_deref_ok", 0),
            StdOpArgAddrMode::NoAddrNoRet
        );
        assert_eq!(
            solved.lookup("cell_addr_taken", 0),
            StdOpArgAddrMode::MayObserveOrEscape
        );
        assert_eq!(solved.lookup("wrap_ok", 0), StdOpArgAddrMode::NoAddrNoRet);
        assert_eq!(
            solved.lookup("wrap_bad", 0),
            StdOpArgAddrMode::MayObserveOrEscape
        );
        assert_eq!(
            solved.lookup("raw_arr_ok", 0),
            StdOpArgAddrMode::NoAddrNoRet
        );
        assert_eq!(
            solved.lookup("raw_cross_fail", 0),
            StdOpArgAddrMode::MayObserveOrEscape
        );
        assert_eq!(solved.lookup("rec_ok", 0), StdOpArgAddrMode::NoAddrNoRet);
        assert_eq!(
            solved.lookup("rec_bad", 0),
            StdOpArgAddrMode::MayObserveOrEscape
        );
        assert_eq!(
            solved.lookup("unknown_fn", 0),
            StdOpArgAddrMode::MayObserveOrEscape
        );

        // Spot-check single-source StandardOperation table boundaries.
        assert_eq!(
            std_op_addr_free_arg_mode(StandardOperation::VecLen, 0),
            StdOpArgAddrMode::NoAddrNoRet
        );
        assert_eq!(
            std_op_addr_free_arg_mode(StandardOperation::VecPush, 0),
            StdOpArgAddrMode::NoAddrNoRet
        );
        assert_eq!(
            std_op_addr_free_arg_mode(StandardOperation::VecPush, 1),
            StdOpArgAddrMode::MayObserveOrEscape
        );
        assert_eq!(
            std_op_addr_free_arg_mode(StandardOperation::StrTrim, 0),
            StdOpArgAddrMode::NoAddrMayRet
        );
        assert_eq!(
            std_op_addr_free_arg_mode(StandardOperation::TypedAlloc, 0),
            StdOpArgAddrMode::MayObserveOrEscape
        );
    }

    #[test]
    fn atomic_intrinsics_and_unsafe_cell_casts_preserve_addr_free_soundness() {
        let mut interns = Interns::default();
        let u32_ty = TypeId(1);
        let unsafe_cell_u32 = TypeId(2);
        let raw_cell_ptr = TypeId(3);
        let raw_u32_ptr = TypeId(4);
        let raw_ptr_ptr = TypeId(5);
        let unit_ty = TypeId(6);
        let val_name = interns.intern_str("value");
        let load_name = interns.intern_str("atomic_load_relaxed");
        let xadd_name = interns.intern_str("atomic_xadd_seqcst");
        let cxchg_name = interns.intern_str("atomic_cxchg_acqrel_relaxed");
        let store_name = interns.intern_str("atomic_store_release");

        let desc = |id, kind: TypeKind, size: u64, align: u64, indirect, ptr_form| {
            let int = match &kind {
                TypeKind::Integer { signed, width } => Some(IntFacts {
                    signed: *signed,
                    width: *width,
                }),
                _ => None,
            };
            TypeDescriptor {
                id,
                name: None,
                kind,
                layout: LayoutFacts::sized(size, NonZeroU64::new(align.max(1)).unwrap()),
                js: JsFacts {
                    int,
                    is_indirect: indirect,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: id,
                    unsized_tail: None,
                    enum_repr: None,
                    pointer_form: ptr_form,
                    byte_element: false,
                    fields: Vec::new(),
                },
            }
        };

        interns.types.insert(desc(
            u32_ty,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            4,
            false,
            None,
        ));
        interns.types.insert(desc(
            unsafe_cell_u32,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 10,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: val_name,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Name(val_name),
                        ty: u32_ty,
                        offset: 0,
                    }],
                },
                meta: AdtMeta::default(),
            },
            4,
            4,
            true,
            None,
        ));
        interns.types.insert(desc(
            raw_cell_ptr,
            TypeKind::RawPointer {
                pointee: unsafe_cell_u32,
                mutable: true,
            },
            4,
            4,
            false,
            Some(PointerForm::Slot),
        ));
        interns.types.insert(desc(
            raw_u32_ptr,
            TypeKind::RawPointer {
                pointee: u32_ty,
                mutable: true,
            },
            4,
            4,
            false,
            Some(PointerForm::Slot),
        ));
        interns.types.insert(desc(
            raw_ptr_ptr,
            TypeKind::RawPointer {
                pointee: raw_u32_ptr,
                mutable: true,
            },
            4,
            4,
            false,
            Some(PointerForm::Slot),
        ));
        interns.types.insert(desc(
            unit_ty,
            TypeKind::Tuple(Vec::new()),
            0,
            1,
            false,
            None,
        ));

        assert!(is_addr_free_same_raw_ptr_cast(
            &interns.types,
            raw_cell_ptr,
            raw_u32_ptr
        ));
        assert!(is_addr_free_intrinsic(
            &interns,
            load_name,
            &[ValueId(0)],
            ValueId(0)
        ));
        assert!(is_addr_free_intrinsic(
            &interns,
            xadd_name,
            &[ValueId(0), ValueId(1)],
            ValueId(0)
        ));
        assert!(!is_addr_free_intrinsic(
            &interns,
            store_name,
            &[ValueId(1), ValueId(0)],
            ValueId(0)
        ));
        assert!(is_addr_free_intrinsic(
            &interns,
            cxchg_name,
            &[ValueId(0), ValueId(1), ValueId(2)],
            ValueId(0)
        ));
        assert!(!is_addr_free_intrinsic(
            &interns,
            cxchg_name,
            &[ValueId(1), ValueId(0), ValueId(2)],
            ValueId(0)
        ));

        let shared = Arc::new(interns);
        // Cast `*mut UnsafeCell<u32> -> *mut u32` then `atomic_xadd_seqcst(p, 1)` -> NoAddrNoRet.
        let f_ok = mk_fn(
            101,
            vec![raw_cell_ptr, u32_ty],
            u32_ty,
            vec![],
            vec![
                vdef(raw_cell_ptr),
                vdef(u32_ty),
                vdef(raw_u32_ptr),
                vdef(u32_ty),
            ],
            vec![
                Op {
                    result: Some(ValueId(2)),
                    kind: OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: raw_cell_ptr,
                        to: raw_u32_ptr,
                    },
                    origin: O,
                },
                Op {
                    result: Some(ValueId(3)),
                    kind: OpKind::Intrinsic {
                        name: xadd_name,
                        args: vec![ValueId(2), ValueId(1)],
                        types: vec![u32_ty],
                        fallback: None,
                        track_caller: CallerLocation::None,
                    },
                    origin: O,
                },
            ],
            RTerm::Return(Some(ValueId(3))),
        );
        // Storing tracked pointer as value via `atomic_store_release(dst, tracked)` -> fails closed.
        let f_escape = mk_fn(
            102,
            vec![raw_ptr_ptr, raw_u32_ptr],
            unit_ty,
            vec![],
            vec![vdef(raw_ptr_ptr), vdef(raw_u32_ptr)],
            vec![Op {
                result: None,
                kind: OpKind::Intrinsic {
                    name: store_name,
                    args: vec![ValueId(0), ValueId(1)],
                    types: vec![raw_u32_ptr],
                    fallback: None,
                    track_caller: CallerLocation::None,
                },
                origin: O,
            }],
            RTerm::Return(None),
        );
        let entries = [
            (
                JsName::from("atomic_ok"),
                mk_item("atomic_ok", shared.clone(), 101),
                f_ok,
            ),
            (
                JsName::from("atomic_escape"),
                mk_item("atomic_escape", shared.clone(), 102),
                f_escape,
            ),
        ];
        let refs: Vec<(&JsName, &LinkItem, &Func, &Interns)> = entries
            .iter()
            .map(|(n, it, f)| (n, it, f, shared.as_ref()))
            .collect();
        let solved = compute_addr_free_ref_params(&refs);
        assert_eq!(solved.lookup("atomic_ok", 0), StdOpArgAddrMode::NoAddrNoRet);
        assert_eq!(
            solved.lookup("atomic_escape", 0),
            StdOpArgAddrMode::NoAddrNoRet
        );
        assert_eq!(
            solved.lookup("atomic_escape", 1),
            StdOpArgAddrMode::MayObserveOrEscape
        );
    }

    #[test]
    fn deep_param0_drop_glue_two_step_unsafe_cell_and_sync_std_ops() {
        use mires_object::jir::semantic::ConstTree;

        let mut interns = Interns::new();
        let unit_ty = TypeId(0);
        let u32_ty = TypeId(1);
        let isize_ty = TypeId(2);
        let cell_u32_ty = TypeId(3);
        let ref_cell_u32 = TypeId(4);
        let const_cell_u32 = TypeId(5);
        let mut_u32_ptr = TypeId(6);
        let ref_mut_isize = TypeId(7);
        let mut_isize_ptr = TypeId(8);
        let ref_u32 = TypeId(9);
        let const_u32_ptr = TypeId(10);
        let guard_safe_ty = TypeId(11);
        let ref_mut_guard_safe = TypeId(12);
        let guard_evil_ty = TypeId(13);
        let ref_mut_guard_evil = TypeId(14);
        let rwlock_ty = TypeId(15);
        let ref_rwlock = TypeId(16);

        let k_val = interns.intern_str("value");
        let k_inner = interns.intern_str("inner");
        let k_uc = interns.intern_str("UnsafeCell");
        let k_gs = interns.intern_str("SafeGuard");
        let k_ge = interns.intern_str("EvilGuard");
        let k_rw = interns.intern_str("RwLock");
        let s_cxchg = interns.intern_str("atomic_cxchg_acqrel");
        let s_read = interns.intern_str("read_via_copy");
        let s_write = interns.intern_str("write_via_move");
        let s_rw_read = interns.intern_str("std_rwlock_read");

        let mk_desc =
            |id: TypeId, kind: TypeKind, size: u64, indirect: bool, pf: Option<PointerForm>| {
                let int = match &kind {
                    TypeKind::Integer { signed, width } => Some(IntFacts {
                        signed: *signed,
                        width: *width,
                    }),
                    _ => None,
                };
                let fields = match &kind {
                    TypeKind::Adt {
                        kind: AdtKind::Struct { fields, .. },
                        ..
                    } => fields.clone(),
                    _ => Vec::new(),
                };
                TypeDescriptor {
                    id,
                    name: None,
                    kind,
                    layout: LayoutFacts::sized(
                        size,
                        std::num::NonZeroU64::new(size.clamp(1, 8)).unwrap(),
                    ),
                    js: JsFacts {
                        int,
                        is_indirect: indirect,
                        needs_clone: indirect,
                        crosses_transparent_union: false,
                        transparent: None,
                        peeled: id,
                        unsized_tail: None,
                        enum_repr: None,
                        pointer_form: pf,
                        byte_element: false,
                        fields,
                    },
                }
            };
        let mk_struct = |id: TypeId, hash: u64, name, field_name, field_ty: TypeId, sz: u64| {
            mk_desc(
                id,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: hash,
                    },
                    args: Vec::new(),
                    kind: AdtKind::Struct {
                        name,
                        fields: vec![FieldDescriptor {
                            key: FieldKey::Name(field_name),
                            ty: field_ty,
                            offset: 0,
                        }],
                    },
                    meta: AdtMeta::default(),
                },
                sz,
                true,
                None,
            )
        };
        let mk_ptr = |id: TypeId, pointee: TypeId, raw: bool, mutable: bool| {
            let kind = if raw {
                TypeKind::RawPointer { pointee, mutable }
            } else {
                TypeKind::Reference { pointee, mutable }
            };
            mk_desc(
                id,
                kind,
                4,
                false,
                Some(if raw {
                    PointerForm::Slot
                } else {
                    PointerForm::Thin
                }),
            )
        };

        interns.types.insert(mk_desc(
            unit_ty,
            TypeKind::Tuple(Vec::new()),
            0,
            false,
            None,
        ));
        interns.types.insert(mk_desc(
            u32_ty,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
            None,
        ));
        interns.types.insert(mk_desc(
            isize_ty,
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            4,
            false,
            None,
        ));
        interns
            .types
            .insert(mk_struct(cell_u32_ty, 11, k_uc, k_val, u32_ty, 4));
        interns
            .types
            .insert(mk_ptr(ref_cell_u32, cell_u32_ty, false, false));
        interns
            .types
            .insert(mk_ptr(const_cell_u32, cell_u32_ty, true, false));
        interns
            .types
            .insert(mk_ptr(mut_u32_ptr, u32_ty, true, true));
        interns
            .types
            .insert(mk_ptr(ref_mut_isize, isize_ty, false, true));
        interns
            .types
            .insert(mk_ptr(mut_isize_ptr, isize_ty, true, true));
        interns.types.insert(mk_ptr(ref_u32, u32_ty, false, false));
        interns
            .types
            .insert(mk_ptr(const_u32_ptr, u32_ty, true, false));
        interns.types.insert(mk_struct(
            guard_safe_ty,
            12,
            k_gs,
            k_inner,
            ref_mut_isize,
            4,
        ));
        interns
            .types
            .insert(mk_ptr(ref_mut_guard_safe, guard_safe_ty, false, true));
        interns
            .types
            .insert(mk_struct(guard_evil_ty, 13, k_ge, k_inner, ref_u32, 4));
        interns
            .types
            .insert(mk_ptr(ref_mut_guard_evil, guard_evil_ty, false, true));
        interns
            .types
            .insert(mk_struct(rwlock_ty, 14, k_rw, k_val, u32_ty, 4));
        interns
            .types
            .insert(mk_ptr(ref_rwlock, rwlock_ty, false, false));

        let shared = Arc::new(interns);
        let mk_item_sem = |name: &str, hash: u64, sem: BodySemantic| {
            let item_id = ItemId {
                definition: DefinitionId {
                    crate_id: 7,
                    local_hash: hash,
                },
                instantiation: 0,
            };
            let body = Body::Function(FnBody {
                item: item_id,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: sem,
                signature: Signature {
                    arguments: Vec::new(),
                    result: unit_ty,
                    abi: AbiSignature::default(),
                },
            });
            let summary = ItemSummary::synthetic_available(JsName::from(name), Some(item_id));
            let jir = LinkJir::from_decoded(
                summary,
                body,
                OriginTable::empty(mires_object::jir::interns::StrId(0)),
                shared.clone(),
            );
            LinkItem {
                name: JsName::from(name),
                kind: ItemKind::Fn,
                crate_name: "app".to_owned(),
                debug_path: format!("app::{name}"),
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                synthesized: None,
                map: Default::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: AllocatorProvider::Default,
                jir,
            }
        };

        // 1. Two-step `UnsafeCell::get` (`&UnsafeCell<u32> -> *const UnsafeCell<u32> -> *mut u32`)
        //    feeding `atomic_cxchg_acqrel` -> `NoAddrNoRet` on param 0.
        let f_uc_two_step = mk_fn(
            201,
            vec![ref_cell_u32, u32_ty, u32_ty],
            u32_ty,
            vec![],
            vec![
                vdef(ref_cell_u32),
                vdef(u32_ty),
                vdef(u32_ty),
                vdef(const_cell_u32),
                vdef(mut_u32_ptr),
                vdef(u32_ty),
            ],
            vec![
                Op {
                    result: Some(ValueId(3)),
                    kind: OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: ref_cell_u32,
                        to: const_cell_u32,
                    },
                    origin: O,
                },
                Op {
                    result: Some(ValueId(4)),
                    kind: OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(3),
                        from: const_cell_u32,
                        to: mut_u32_ptr,
                    },
                    origin: O,
                },
                Op {
                    result: Some(ValueId(5)),
                    kind: OpKind::Intrinsic {
                        name: s_cxchg,
                        args: vec![ValueId(4), ValueId(1), ValueId(2)],
                        types: vec![u32_ty],
                        fallback: None,
                        track_caller: CallerLocation::None,
                    },
                    origin: O,
                },
            ],
            RTerm::Return(Some(ValueId(5))),
        );

        // 2. Adversarial two-step cast whose intermediate `*const UnsafeCell<u32>` exposes addr ->
        //    MUST fail closed (`MayObserveOrEscape`).
        let f_uc_two_step_bad = mk_fn(
            202,
            vec![ref_cell_u32],
            u32_ty,
            vec![],
            vec![vdef(ref_cell_u32), vdef(const_cell_u32), vdef(u32_ty)],
            vec![
                Op {
                    result: Some(ValueId(1)),
                    kind: OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: ref_cell_u32,
                        to: const_cell_u32,
                    },
                    origin: O,
                },
                Op {
                    result: Some(ValueId(2)),
                    kind: OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ValueId(1),
                        from: const_cell_u32,
                        to: u32_ty,
                    },
                    origin: O,
                },
            ],
            RTerm::Return(Some(ValueId(2))),
        );

        // 3. Identity direct ref<->raw cast (`&mut isize -> *mut isize` + read/write) ->
        //    `NoAddrNoRet` on param 0 (mirrors `Cell::replace` / `mem::replace`).
        let f_mem_replace = mk_fn(
            203,
            vec![ref_mut_isize, isize_ty],
            isize_ty,
            vec![],
            vec![
                vdef(ref_mut_isize),
                vdef(isize_ty),
                vdef(mut_isize_ptr),
                vdef(isize_ty),
            ],
            vec![
                Op {
                    result: Some(ValueId(2)),
                    kind: OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: ref_mut_isize,
                        to: mut_isize_ptr,
                    },
                    origin: O,
                },
                Op {
                    result: Some(ValueId(3)),
                    kind: OpKind::Intrinsic {
                        name: s_read,
                        args: vec![ValueId(2)],
                        types: vec![isize_ty],
                        fallback: None,
                        track_caller: CallerLocation::None,
                    },
                    origin: O,
                },
                Op {
                    result: None,
                    kind: OpKind::Intrinsic {
                        name: s_write,
                        args: vec![ValueId(2), ValueId(1)],
                        types: vec![isize_ty],
                        fallback: None,
                        track_caller: CallerLocation::None,
                    },
                    origin: O,
                },
            ],
            RTerm::Return(Some(ValueId(3))),
        );

        // 4. `SafeGuard::drop(&mut SafeGuard<'_>)`: derefs `self`, loads `self.inner: &mut isize`,
        //    and writes through it -> BOTH param 0 AND `DEEP_PARAM0_SLOT` must be `NoAddrNoRet`.
        let f_safe_drop = mk_fn(
            204,
            vec![ref_mut_guard_safe],
            unit_ty,
            vec![],
            vec![
                vdef(ref_mut_guard_safe),
                vdef(guard_safe_ty),
                vdef(ref_mut_isize),
                vdef(isize_ty),
            ],
            vec![
                Op {
                    result: Some(ValueId(1)),
                    kind: OpKind::Deref(ValueId(0)),
                    origin: O,
                },
                Op {
                    result: Some(ValueId(2)),
                    kind: OpKind::Field {
                        base: ValueId(1),
                        variant: None,
                        field: 0,
                    },
                    origin: O,
                },
                Op {
                    result: Some(ValueId(3)),
                    kind: OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
                    origin: O,
                },
                Op {
                    result: None,
                    kind: OpKind::StoreThrough {
                        ptr: ValueId(2),
                        v: ValueId(3),
                    },
                    origin: O,
                },
            ],
            RTerm::Return(None),
        );

        // 5. Adversarial `EvilGuard::drop(&mut EvilGuard<'_>)`: loads `self.inner: &u32` and
        //    exposes its address (`self.inner as *const u32 as usize`). Param 0 itself is only
        //    dereferenced (`DirectRef`), BUT `DEEP_PARAM0_SLOT` (63) MUST fail closed!
        let f_evil_drop = mk_fn(
            205,
            vec![ref_mut_guard_evil],
            unit_ty,
            vec![],
            vec![
                vdef(ref_mut_guard_evil),
                vdef(guard_evil_ty),
                vdef(ref_u32),
                vdef(const_u32_ptr),
                vdef(u32_ty),
            ],
            vec![
                Op {
                    result: Some(ValueId(1)),
                    kind: OpKind::Deref(ValueId(0)),
                    origin: O,
                },
                Op {
                    result: Some(ValueId(2)),
                    kind: OpKind::Field {
                        base: ValueId(1),
                        variant: None,
                        field: 0,
                    },
                    origin: O,
                },
                Op {
                    result: Some(ValueId(3)),
                    kind: OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(2),
                        from: ref_u32,
                        to: const_u32_ptr,
                    },
                    origin: O,
                },
                Op {
                    result: Some(ValueId(4)),
                    kind: OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ValueId(3),
                        from: const_u32_ptr,
                        to: u32_ty,
                    },
                    origin: O,
                },
            ],
            RTerm::Return(None),
        );

        // 6. Wrapper calling `StandardOperation::RwLockRead` -> `NoAddrMayRet` on param 0.
        let f_rw_wrapper = mk_fn(
            206,
            vec![ref_rwlock],
            guard_safe_ty,
            vec![],
            vec![vdef(ref_rwlock), vdef(guard_safe_ty)],
            vec![Op {
                result: Some(ValueId(1)),
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 7,
                                local_hash: 207,
                            },
                            instantiation: 0,
                        },
                        link_name: s_rw_read,
                    },
                    args: vec![ValueId(0)],
                    semantic: CallSemantic::Standard(StandardOperation::RwLockRead),
                    track_caller: CallerLocation::None,
                },
                origin: O,
            }],
            RTerm::Return(Some(ValueId(1))),
        );
        let f_rw_std = mk_fn(
            207,
            vec![ref_rwlock],
            guard_safe_ty,
            vec![],
            vec![vdef(ref_rwlock)],
            vec![],
            RTerm::Unreachable,
        );

        let entries = [
            (
                JsName::from("uc_two_step"),
                mk_item_sem("uc_two_step", 201, BodySemantic::Ordinary),
                f_uc_two_step,
            ),
            (
                JsName::from("uc_two_step_bad"),
                mk_item_sem("uc_two_step_bad", 202, BodySemantic::Ordinary),
                f_uc_two_step_bad,
            ),
            (
                JsName::from("mem_replace_isize"),
                mk_item_sem("mem_replace_isize", 203, BodySemantic::Ordinary),
                f_mem_replace,
            ),
            (
                JsName::from("safe_guard_drop"),
                mk_item_sem("safe_guard_drop", 204, BodySemantic::Ordinary),
                f_safe_drop,
            ),
            (
                JsName::from("evil_guard_drop"),
                mk_item_sem("evil_guard_drop", 205, BodySemantic::Ordinary),
                f_evil_drop,
            ),
            (
                JsName::from("rw_wrapper"),
                mk_item_sem("rw_wrapper", 206, BodySemantic::Ordinary),
                f_rw_wrapper,
            ),
            (
                JsName::from("std_rwlock_read"),
                mk_item_sem(
                    "std_rwlock_read",
                    207,
                    BodySemantic::Standard(StandardOperation::RwLockRead),
                ),
                f_rw_std,
            ),
        ];
        let refs: Vec<(&JsName, &LinkItem, &Func, &Interns)> = entries
            .iter()
            .map(|(n, it, f)| (n, it, f, shared.as_ref()))
            .collect();
        let solved = compute_addr_free_ref_params(&refs);

        assert_eq!(
            solved.lookup("uc_two_step", 0),
            StdOpArgAddrMode::NoAddrNoRet
        );
        assert_eq!(
            solved.lookup("uc_two_step_bad", 0),
            StdOpArgAddrMode::MayObserveOrEscape
        );
        assert_eq!(
            solved.lookup("mem_replace_isize", 0),
            StdOpArgAddrMode::NoAddrNoRet
        );
        assert_eq!(
            solved.lookup("safe_guard_drop", 0),
            StdOpArgAddrMode::NoAddrNoRet
        );
        assert_eq!(
            solved.lookup("safe_guard_drop", DEEP_PARAM0_SLOT),
            StdOpArgAddrMode::NoAddrNoRet
        );
        assert_eq!(
            solved.lookup("evil_guard_drop", DEEP_PARAM0_SLOT),
            StdOpArgAddrMode::MayObserveOrEscape,
            "EvilGuard::drop observing inner ref address MUST fail closed on DEEP_PARAM0_SLOT"
        );
        assert_eq!(
            solved.lookup("rw_wrapper", 0),
            StdOpArgAddrMode::NoAddrMayRet
        );
    }
}
