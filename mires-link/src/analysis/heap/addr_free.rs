//! Whole-program inter-procedural address-free reference/pointer parameter analysis.
//!
//! Proves which function parameters (and `StandardOperation` call arguments) never observe their
//! pointer address, identity, ordering, alignment, pointer-arithmetic offset, or enclosing
//! `_boxes` parent-slot metadata—allowing `lower/js/place.rs` to elide `__rt._track_field` /
//! `__rt._track_elem` and field-address metadata on hot borrows while preserving exact linear
//! sub-object/element addresses everywhere addresses are actually observed.

use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::repr::{CellId, Func, Op, OpKind, Proj, RCallee, Root, ValueId};
use mires_object::jir::interns::{Interns, StrId};
use mires_object::jir::semantic::{
    BinaryOp, Body, BodySemantic, CallSemantic, CastKind, ConstTree, DefinitionId, DropGlue,
    GlobalReference, StandardOperation, UnaryOp, VtableMethod,
};
use mires_object::jir::types::{
    AdtKind, FieldKey, IntWidth, TypeId, TypeKind, TypeTable, TypeWalk,
};
use mires_object::object::ItemKind;

use crate::analysis::reach::InterceptedOpPolicy;
use crate::item::{JsName, LinkItem};
use crate::lower::js::value;

use super::boxes::{canonicalize_field_ref_deps, FieldRefCallDep, FieldRefUse, FnRefUses};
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

/// Vtable bitmask flag proving every method in a concrete vtable is `NoAddrNoRet` on `param 0`.
pub(crate) const UNSIZE_VTABLE_DIRECT_BIT: u8 = 1 << 0;

/// Vtable bitmask flag proving every method in a concrete vtable is `NoAddrNoRet` on
/// `DEEP_PARAM0_SLOT` (`63`).
pub(crate) const UNSIZE_VTABLE_DEEP_BIT: u8 = 1 << 1;

/// Concrete `&T -> &dyn Trait` unsize-vtable obligation collected during per-function summary
/// extraction and resolved across partitions during the whole-program fixpoint.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) struct AddrFreeUnsizeDep {
    pub(super) concrete: TypeId,
    pub(super) peeled: TypeId,
    pub(super) principal: DefinitionId,
    pub(super) is_deep: bool,
}

/// Partition-serializable per-parameter address-free summary (direct call dependencies plus
/// concrete unsize-vtable obligations).
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct AddrFreeParamSummary {
    pub(super) param_idx: u8,
    pub(super) deps_may_ret: Vec<FieldRefCallDep>,
    pub(super) deps_no_ret: Option<Vec<FieldRefCallDep>>,
    pub(super) unsize_deps_may_ret: Vec<AddrFreeUnsizeDep>,
    pub(super) unsize_deps_no_ret: Option<Vec<AddrFreeUnsizeDep>>,
}

/// Canonical lookup key `(concrete_type, trait_principal)` for concrete unsize vtable summaries.
pub(super) type UnsizeVtableKey = (TypeId, Option<DefinitionId>);

/// Direct-call dependency for [`Offset0ParamSummary`]: caller's offset-0-only pointer parameter
/// is passed to `callee` at `arg_idx`.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) struct Offset0CallDep {
    pub(super) callee: JsName,
    pub(super) arg_idx: u8,
}

/// Partition-serializable per-parameter summary proving a pointer parameter only undergoes
/// offset-0 single-element derefs / loads / stores / `atomic_*` intrinsics (zero pointer
/// arithmetic, zero slice formation, zero address observation, zero escape).
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct Offset0ParamSummary {
    pub(super) param_idx: u8,
    pub(super) writes: bool,
    pub(super) deps: Vec<Offset0CallDep>,
}

/// Solved whole-program address-free function parameters, concrete unsize vtables,
/// offset-0-only pointer parameters, and discovered stdlib crate IDs.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct SolvedAddrFreeRefParams {
    pub(super) params: AddrFreeRefParams,
    pub(super) unsize_vtables: BTreeMap<UnsizeVtableKey, u8>,
    pub(super) offset0_only_read: BTreeMap<JsName, u64>,
    pub(super) offset0_only_rw: BTreeMap<JsName, u64>,
    pub(super) std_crate_ids: BTreeSet<u64>,
}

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

/// Whether `op` is a global-allocator `Rc`/`Arc`/`RefCell`/`Mutex`/`RwLock` op that may be
/// lowered via `rc_cell` promotion or stdlib MIR whose address-observation contract is governed
/// by the audited [`std_op_addr_free_arg_mode`] / [`std_op_deep_param0_addr_mode`] tables.
const fn is_rc_cell_std_op(op: StandardOperation) -> bool {
    use StandardOperation as S;
    matches!(
        op,
        S::RcNew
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
            | S::RefCellBorrow
            | S::RefCellBorrowMut
            | S::RefCellIntoInner
            | S::RefCellGetMut
            | S::RefCellReplace
            | S::RefCellRefDeref
            | S::RefCellRefMutDeref
            | S::RefCellRefMutDerefMut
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
    )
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

        // Global-allocator `Rc`/`Arc` clone, deref, and drop (`backend/src/jir/classify.rs::rc_op`
        // guarantees ZST `Global` allocator): reads the inner `NonNull<RcInner<T>>` without
        // observing the outer `&Rc`/`&mut Rc` slot address and never returns a reference into
        // `&Rc` itself. `std_op_deep_param0_addr_mode` stays fail-closed for `RefToWrappedAgg`.
        S::RcClone | S::RcDeref | S::RcDrop => {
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
        | S::RcNew
        | S::RcFromVec
        | S::RcFromSliceCopy
        | S::RcFromBox
        | S::RcFromStr
        | S::RcFromString
        | S::RefCellNew
        | S::RefCellIntoInner
        | S::MutexNew
        | S::MutexIntoInner
        | S::RwLockNew
        | S::RwLockIntoInner
        | S::TypeIdEq
        | S::TypeIdPartialEq
        | S::TypeIdPartialNe => M::MayObserveOrEscape,
        S::BoxDrop | S::RefCellReplace => {
            if arg_idx == 0 {
                M::NoAddrNoRet
            } else {
                M::MayObserveOrEscape
            }
        }
        S::RcSameAlloc => {
            if arg_idx <= 1 {
                M::NoAddrNoRet
            } else {
                M::MayObserveOrEscape
            }
        }
        S::RefCellRefDeref
        | S::RefCellRefMutDeref
        | S::RefCellRefMutDerefMut
        | S::MutexGuardDeref
        | S::MutexGuardDerefMut
        | S::RwLockReadGuardDeref
        | S::RwLockWriteGuardDeref
        | S::RwLockWriteGuardDerefMut => {
            if arg_idx == 0 {
                M::NoAddrMayRet
            } else {
                M::MayObserveOrEscape
            }
        }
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
        let fp_p = table.peeled(fp);
        let tp_p = table.peeled(tp);
        match value::kind(table, fp_p) {
            Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => {
                return same_repr_pointee(table, *element, tp);
            }
            Some(TypeKind::Str) => {
                return matches!(
                    value::kind(table, tp_p),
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
        "read_via_copy" | "volatile_load" | "unaligned_volatile_load" | "ptr_metadata" => {
            args.len() == 1 && args[0] == cur
        }
        "write_via_move" | "volatile_store" | "unaligned_volatile_store" | "nontemporal_store" => {
            args.len() == 2 && args[0] == cur && args[1] != cur
        }
        "write_bytes" => args.len() == 3 && args[0] == cur && args[1] != cur && args[2] != cur,
        "compare_bytes" => args.len() == 3 && args[2] != cur,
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
                    OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: u,
                        ..
                    } if *u == v => {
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

/// Returns `(concrete_pointee, peeled_pointee, principal_trait_def)` when `from -> to` is a
/// reference unsize coercion (`&T -> &dyn Trait`, `&mut T -> &mut dyn Trait`, or `&mut T -> &dyn Trait`)
/// with a concrete principal trait and non-dynamic, non-DST-tail concrete pointee `T`.
pub(crate) fn shared_dyn_unsize_target(
    table: &TypeTable,
    from: TypeId,
    to: TypeId,
) -> Option<(TypeId, TypeId, DefinitionId)> {
    let TypeKind::Reference {
        pointee: from_pt,
        mutable: from_mut,
    } = value::kind(table, table.peeled(from))?
    else {
        return None;
    };
    let TypeKind::Reference {
        pointee: to_pt,
        mutable: to_mut,
    } = value::kind(table, table.peeled(to))?
    else {
        return None;
    };
    if !*from_mut && *to_mut {
        return None;
    }
    if target_is_dynamic(table, from) || table.unsized_tail(*from_pt).is_some() {
        return None;
    }
    let TypeKind::Dynamic {
        principal: Some(principal),
        ..
    } = value::kind(table, table.peeled(*to_pt))?
    else {
        return None;
    };
    Some((*from_pt, table.peeled(*from_pt), *principal))
}

/// True iff `ty` (after peeling transparent wrappers) is a trait-object reference
/// `&dyn Trait` or `&mut dyn Trait` with a principal trait.
pub(crate) fn is_shared_dyn_ref_ty(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        value::kind(table, table.peeled(ty)),
        Some(TypeKind::Reference { pointee, .. }) if matches!(
            value::kind(table, table.peeled(*pointee)),
            Some(TypeKind::Dynamic { principal: Some(_), .. })
        )
    )
}

pub(crate) fn is_raw_ptr_or_non_null(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        value::kind(table, table.peeled(ty)),
        Some(TypeKind::RawPointer { .. })
    )
}

fn is_core_fmt_placeholder(
    table: &TypeTable,
    interns: &Interns,
    std_crate_ids: &BTreeSet<u64>,
    ty: TypeId,
    variant: u32,
) -> Option<(usize, usize)> {
    if variant != 0 {
        return None;
    }
    let TypeKind::Adt {
        def,
        kind: AdtKind::Enum { variants, .. },
        ..
    } = value::kind(table, table.peeled(ty))?
    else {
        return None;
    };
    if !std_crate_ids.contains(&def.crate_id) || variants.len() != 2 {
        return None;
    }
    if interns.str(variants[0].name) != Some("Placeholder")
        || interns.str(variants[1].name) != Some("Count")
    {
        return None;
    }
    let mut value_idx = None;
    let mut formatter_idx = None;
    for (idx, field) in variants[0].fields.iter().enumerate() {
        match field.key {
            FieldKey::Name(name) if interns.str(name) == Some("value") => {
                if !is_raw_ptr_or_non_null(table, field.ty) {
                    return None;
                }
                value_idx = Some(idx);
            }
            FieldKey::Name(name) if interns.str(name) == Some("formatter") => {
                if !matches!(
                    value::kind(table, table.peeled(field.ty)),
                    Some(TypeKind::FnPtr { .. })
                ) {
                    return None;
                }
                formatter_idx = Some(idx);
            }
            _ => {
                if !table.is_zst(field.ty) {
                    return None;
                }
            }
        }
    }
    Some((value_idx?, formatter_idx?))
}

#[derive(Clone, Copy)]
enum CellDropRef {
    Direct {
        link_name: StrId,
        derefs: usize,
        need_deep: bool,
    },
    Indirect,
}

#[derive(Default)]
struct CellAddrUses {
    loads: Vec<ValueId>,
    views: Vec<(ValueId, usize, bool)>,
    drops: Vec<CellDropRef>,
}

struct FuncAddrAux<'a> {
    cell_uses: Vec<CellAddrUses>,
    defs: Vec<Option<&'a Op>>,
}

impl<'a> FuncAddrAux<'a> {
    fn build(func: &'a Func, table: &TypeTable) -> Self {
        let mut cell_uses: Vec<CellAddrUses> = (0..func.cells.len())
            .map(|_| CellAddrUses::default())
            .collect();
        let mut defs: Vec<Option<&'a Op>> = vec![None; func.values.len()];
        for block in &func.blocks {
            for op in block.all_ops() {
                if let Some(res) = op.result {
                    if let Some(slot) = defs.get_mut(res.0 as usize) {
                        *slot = Some(op);
                    }
                }
                match &op.kind {
                    OpKind::CellLoad(cell) => {
                        if let (Some(res), Some(cu)) =
                            (op.result, cell_uses.get_mut(cell.0 as usize))
                        {
                            cu.loads.push(res);
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Cell(cell),
                        path,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(cell),
                        path,
                        ..
                    } => {
                        if let (Some(res), Some(cu)) =
                            (op.result, cell_uses.get_mut(cell.0 as usize))
                        {
                            let derefs = path.iter().filter(|p| matches!(p, Proj::Deref)).count();
                            let needs_track = func.ty(res).is_none_or(|r_ty| {
                                value::pointee_of(table, table.peeled(r_ty))
                                    .is_none_or(|pt| ty_may_contain_ptr(table, pt))
                            });
                            cu.views.push((res, derefs, needs_track));
                        }
                    }
                    OpKind::Drop {
                        root: root @ Root::Cell(cell),
                        path,
                        glue,
                    } => {
                        if let Some(cu) = cell_uses.get_mut(cell.0 as usize) {
                            match glue {
                                DropGlue::None => {}
                                DropGlue::Direct(drop_ref) => {
                                    let derefs =
                                        path.iter().filter(|p| matches!(p, Proj::Deref)).count();
                                    let need_deep = if derefs == 0 {
                                        match projected_place_ty(func, table, *root, path) {
                                            Some(dt) => ty_may_contain_ptr(table, dt),
                                            None => true,
                                        }
                                    } else {
                                        false
                                    };
                                    cu.drops.push(CellDropRef::Direct {
                                        link_name: drop_ref.link_name,
                                        derefs,
                                        need_deep,
                                    });
                                }
                                DropGlue::Dynamic => cu.drops.push(CellDropRef::Indirect),
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        Self { cell_uses, defs }
    }
}

fn resolve_formatter_fn_name(
    aux: &FuncAddrAux<'_>,
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    mut v: ValueId,
) -> Option<JsName> {
    for _ in 0..16 {
        if let Some(ty) = func.ty(v) {
            if let Some(TypeKind::FnDef {
                instance: Some(fn_ref),
                ..
            }) = value::kind(table, table.peeled(ty))
            {
                return interns
                    .str(fn_ref.link_name)
                    .map(|s| JsName::new(s.to_owned()));
            }
        }
        let op = aux.defs.get(v.0 as usize).copied().flatten()?;
        match &op.kind {
            OpKind::Copy(src) | OpKind::Move(src) => v = *src,
            OpKind::Cast {
                kind:
                    CastKind::Transmute
                    | CastKind::PointerCoercion
                    | CastKind::FnPtrToPtr
                    | CastKind::PtrToPtr
                    | CastKind::Subtype,
                v: src,
                ..
            } => v = *src,
            OpKind::Intrinsic { name, args, .. }
                if args.len() == 1
                    && matches!(
                        interns.str(*name),
                        Some("transmute" | "transmute_unchecked")
                    ) =>
            {
                v = args[0];
            }
            OpKind::Const(ConstTree::Global {
                target: GlobalReference::Function(fn_ref),
                offset: 0,
            }) => {
                return interns
                    .str(fn_ref.link_name)
                    .map(|s| JsName::new(s.to_owned()));
            }
            _ => return None,
        }
    }
    None
}

/// Public entry point for `ptr_to_int.rs::view_may_observe_addr` to verify that an erased
/// pointer `start` flows solely into `core::fmt::rt::ArgumentType::Placeholder` with concrete
/// formatter functions, returning all formatter link names on success.
pub(crate) fn collect_fmt_placeholder_formatters_for_val(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    std_crate_ids: &BTreeSet<u64>,
    start: ValueId,
    out_callees: &mut Vec<JsName>,
) -> bool {
    if std_crate_ids.is_empty() {
        return false;
    }
    let uses = FnRefUses::build(func);
    let aux = FuncAddrAux::build(func, table);
    collect_fmt_placeholder_formatters(
        &uses,
        &aux,
        func,
        table,
        interns,
        std_crate_ids,
        start,
        out_callees,
    )
}

/// Verifies `start` (an erased raw pointer / `NonNull<Opaque>` derived from `&T`) flows solely
/// into `core::fmt::rt::ArgumentType::Placeholder { value, formatter }` with concrete `FnDef`
/// formatters, collecting all formatter link names into `out_callees`.
#[expect(
    clippy::too_many_arguments,
    reason = "verifies erased pointer reaches only core::fmt::rt::ArgumentType::Placeholder sinks"
)]
fn collect_fmt_placeholder_formatters(
    uses: &FnRefUses<'_>,
    aux: &FuncAddrAux<'_>,
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    std_crate_ids: &BTreeSet<u64>,
    start: ValueId,
    out_callees: &mut Vec<JsName>,
) -> bool {
    if std_crate_ids.is_empty() {
        return false;
    }
    let mut stack = vec![start];
    let mut seen = BTreeSet::new();
    let mut seen_cells = BTreeSet::new();
    let mut saw_placeholder = false;
    while let Some(v) = stack.pop() {
        if !seen.insert(v) {
            continue;
        }
        let Some(v_uses) = uses.val_uses.get(v.0 as usize) else {
            return false;
        };
        for &site in v_uses {
            match site {
                FieldRefUse::EdgeArg(param) => stack.push(param),
                FieldRefUse::Return | FieldRefUse::Escape => return false,
                FieldRefUse::Op(op) => match &op.kind {
                    OpKind::Copy(u) | OpKind::Move(u) if *u == v => {
                        let Some(r) = op.result else { return false };
                        stack.push(r);
                    }
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    OpKind::Cast {
                        kind:
                            CastKind::PtrToPtr
                            | CastKind::PointerCoercion
                            | CastKind::Subtype
                            | CastKind::Transmute,
                        v: u,
                        to,
                        ..
                    } if *u == v
                        && !target_is_dynamic(table, *to)
                        && is_raw_ptr_or_non_null(table, *to) =>
                    {
                        let Some(r) = op.result else { return false };
                        stack.push(r);
                    }
                    OpKind::Intrinsic { name, args, .. }
                        if args.len() == 1
                            && args[0] == v
                            && matches!(
                                interns.str(*name),
                                Some("transmute" | "transmute_unchecked")
                            )
                            && op
                                .result
                                .and_then(|r| func.ty(r))
                                .is_some_and(|t| is_raw_ptr_or_non_null(table, t)) =>
                    {
                        let Some(r) = op.result else { return false };
                        stack.push(r);
                    }
                    OpKind::Field { base, .. }
                        if *base == v
                            && func.ty(v).is_some_and(|t| is_raw_ptr_or_non_null(table, t))
                            && op
                                .result
                                .and_then(|r| func.ty(r))
                                .is_some_and(|t| is_raw_ptr_or_non_null(table, t)) =>
                    {
                        let Some(r) = op.result else { return false };
                        stack.push(r);
                    }
                    OpKind::Aggregate { ty, .. } if is_raw_ptr_or_non_null(table, *ty) => {
                        let Some(r) = op.result else { return false };
                        stack.push(r);
                    }
                    OpKind::CellStore { cell, v: val } if *val == v => {
                        let Some(cu) = aux.cell_uses.get(cell.0 as usize) else {
                            return false;
                        };
                        if !cu.views.is_empty() || !cu.drops.is_empty() {
                            return false;
                        }
                        if seen_cells.insert(*cell) {
                            stack.extend(cu.loads.iter().copied());
                        }
                    }
                    OpKind::Aggregate {
                        ty,
                        variant,
                        fields,
                        ..
                    } => {
                        let Some((value_idx, formatter_idx)) =
                            is_core_fmt_placeholder(table, interns, std_crate_ids, *ty, *variant)
                        else {
                            return false;
                        };
                        if fields.get(value_idx) != Some(&v)
                            || fields.get(formatter_idx) == Some(&v)
                            || fields
                                .iter()
                                .enumerate()
                                .any(|(i, &f)| i != value_idx && f == v)
                        {
                            return false;
                        }
                        let Some(fmt_name) = resolve_formatter_fn_name(
                            aux,
                            func,
                            table,
                            interns,
                            fields[formatter_idx],
                        ) else {
                            return false;
                        };
                        out_callees.push(fmt_name);
                        saw_placeholder = true;
                    }
                    _ => return false,
                },
            }
        }
    }
    saw_placeholder
}

const MAX_SPECULATIVE_CALL_DEPTH: u8 = 4;

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "exhaustive three-state SSA worklist transfer function over OpKind variants"
)]
fn collect_addr_free_ref_deps(
    uses: &FnRefUses<'_>,
    aux: &FuncAddrAux<'_>,
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    std_crate_ids: &BTreeSet<u64>,
    seed: ValueId,
    seed_state: AddrTrackState,
    allow_return: bool,
    depth: u8,
    deps: &mut BTreeSet<FieldRefCallDep>,
    unsize_deps: &mut BTreeSet<AddrFreeUnsizeDep>,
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
                    if !allow_return || state == AddrTrackState::RefToWrappedAgg {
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
                            let Some(cu) = aux.cell_uses.get(cell.0 as usize) else {
                                return false;
                            };
                            if seen_cells_wrapped.insert(*cell) {
                                queue.extend(
                                    cu.loads.iter().map(|&l| (l, AddrTrackState::WrappedInAgg)),
                                );
                                for &(res, derefs, needs_track) in &cu.views {
                                    if derefs == 0 {
                                        if needs_track {
                                            queue.push((res, AddrTrackState::RefToWrappedAgg));
                                        }
                                    } else if derefs == 1 {
                                        queue.push((res, AddrTrackState::DirectRef));
                                    }
                                }
                                for &drop_ref in &cu.drops {
                                    match drop_ref {
                                        CellDropRef::Indirect => return false,
                                        CellDropRef::Direct {
                                            link_name,
                                            derefs,
                                            need_deep,
                                        } => {
                                            if derefs == 1 {
                                                let Some(callee_str) = interns.str(link_name)
                                                else {
                                                    return false;
                                                };
                                                deps.insert(FieldRefCallDep {
                                                    callee: JsName::new(callee_str.to_owned()),
                                                    arg_idx: 0,
                                                    needs_no_ret: false,
                                                });
                                            } else if derefs == 0 && need_deep {
                                                let Some(callee_str) = interns.str(link_name)
                                                else {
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
                                }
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
                                aux,
                                func,
                                table,
                                interns,
                                std_crate_ids,
                                op.result,
                                callee,
                                args,
                                semantic,
                                v,
                                AddrTrackState::WrappedInAgg,
                                allow_return,
                                depth,
                                deps,
                                unsize_deps,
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
                            let Some(cu) = aux.cell_uses.get(cell.0 as usize) else {
                                return false;
                            };
                            if seen_cells_direct.insert(*cell) {
                                queue.extend(
                                    cu.loads.iter().map(|&l| (l, AddrTrackState::DirectRef)),
                                );
                                for &(res, derefs, needs_track) in &cu.views {
                                    if derefs == 0 {
                                        if needs_track {
                                            queue.push((res, AddrTrackState::RefToWrappedAgg));
                                        }
                                    } else if derefs == 1 {
                                        queue.push((res, AddrTrackState::DirectRef));
                                    }
                                }
                                for &drop_ref in &cu.drops {
                                    match drop_ref {
                                        CellDropRef::Indirect => return false,
                                        CellDropRef::Direct {
                                            link_name,
                                            derefs,
                                            need_deep,
                                        } => {
                                            if derefs == 1 {
                                                let Some(callee_str) = interns.str(link_name)
                                                else {
                                                    return false;
                                                };
                                                deps.insert(FieldRefCallDep {
                                                    callee: JsName::new(callee_str.to_owned()),
                                                    arg_idx: 0,
                                                    needs_no_ret: false,
                                                });
                                            } else if derefs == 0 && need_deep {
                                                let Some(callee_str) = interns.str(link_name)
                                                else {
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
                            kind: CastKind::PointerCoercion,
                            v: u,
                            from,
                            to,
                        } if *u == v && shared_dyn_unsize_target(table, *from, *to).is_some() => {
                            let Some((concrete, peeled, principal)) =
                                shared_dyn_unsize_target(table, *from, *to)
                            else {
                                return false;
                            };
                            unsize_deps.insert(AddrFreeUnsizeDep {
                                concrete,
                                peeled,
                                principal,
                                is_deep: false,
                            });
                            if let Some(r) = op.result {
                                queue.push((r, AddrTrackState::DirectRef));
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
                        OpKind::Cast {
                            kind:
                                CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                            v: u,
                            to,
                            ..
                        } if *u == v
                            && !target_is_dynamic(table, *to)
                            && is_raw_ptr_or_non_null(table, *to) =>
                        {
                            let Some(r) = op.result else {
                                return false;
                            };
                            let mut fmts = Vec::new();
                            if !collect_fmt_placeholder_formatters(
                                uses,
                                aux,
                                func,
                                table,
                                interns,
                                std_crate_ids,
                                r,
                                &mut fmts,
                            ) {
                                return false;
                            }
                            for callee in fmts {
                                deps.insert(FieldRefCallDep {
                                    callee,
                                    arg_idx: 0,
                                    needs_no_ret: true,
                                });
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
                                aux,
                                func,
                                table,
                                interns,
                                std_crate_ids,
                                op.result,
                                callee,
                                args,
                                semantic,
                                v,
                                AddrTrackState::DirectRef,
                                allow_return,
                                depth,
                                deps,
                                unsize_deps,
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
                            kind: CastKind::PointerCoercion,
                            v: u,
                            from,
                            to,
                        } if *u == v && shared_dyn_unsize_target(table, *from, *to).is_some() => {
                            let Some((concrete, peeled, principal)) =
                                shared_dyn_unsize_target(table, *from, *to)
                            else {
                                return false;
                            };
                            unsize_deps.insert(AddrFreeUnsizeDep {
                                concrete,
                                peeled,
                                principal,
                                is_deep: true,
                            });
                            if let Some(r) = op.result {
                                queue.push((r, AddrTrackState::DirectRef));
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
                        OpKind::Cast {
                            kind:
                                CastKind::PointerCoercion | CastKind::PtrToPtr | CastKind::Transmute,
                            v: u,
                            to,
                            ..
                        } if *u == v
                            && !target_is_dynamic(table, *to)
                            && is_raw_ptr_or_non_null(table, *to) =>
                        {
                            let Some(r) = op.result else {
                                return false;
                            };
                            let mut fmts = Vec::new();
                            if !collect_fmt_placeholder_formatters(
                                uses,
                                aux,
                                func,
                                table,
                                interns,
                                std_crate_ids,
                                r,
                                &mut fmts,
                            ) {
                                return false;
                            }
                            for callee in fmts {
                                deps.insert(FieldRefCallDep {
                                    callee,
                                    arg_idx: DEEP_PARAM0_SLOT as u8,
                                    needs_no_ret: true,
                                });
                            }
                        }
                        OpKind::Aggregate { ty, .. } if is_raw_ptr_or_non_null(table, *ty) => {
                            let Some(r) = op.result else {
                                return false;
                            };
                            let mut fmts = Vec::new();
                            if !collect_fmt_placeholder_formatters(
                                uses,
                                aux,
                                func,
                                table,
                                interns,
                                std_crate_ids,
                                r,
                                &mut fmts,
                            ) {
                                return false;
                            }
                            for callee in fmts {
                                deps.insert(FieldRefCallDep {
                                    callee,
                                    arg_idx: DEEP_PARAM0_SLOT as u8,
                                    needs_no_ret: true,
                                });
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
                                aux,
                                func,
                                table,
                                interns,
                                std_crate_ids,
                                op.result,
                                callee,
                                args,
                                semantic,
                                v,
                                AddrTrackState::RefToWrappedAgg,
                                allow_return,
                                depth,
                                deps,
                                unsize_deps,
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
    aux: &FuncAddrAux<'_>,
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    std_crate_ids: &BTreeSet<u64>,
    result: Option<ValueId>,
    callee: &RCallee,
    args: &[ValueId],
    semantic: &CallSemantic,
    v: ValueId,
    input_state: AddrTrackState,
    allow_return: bool,
    depth: u8,
    deps: &mut BTreeSet<FieldRefCallDep>,
    unsize_deps: &mut BTreeSet<AddrFreeUnsizeDep>,
    queue: &mut Vec<(ValueId, AddrTrackState)>,
) -> bool {
    if matches!(callee, RCallee::Indirect { function, .. } if *function == v) {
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

    // `&dyn Trait` / `&mut dyn Trait` virtual dispatch on a `DirectRef` receiver: every creation
    // site (`Cast(PointerCoercion, &T -> &dyn Trait | &mut T -> &mut dyn Trait)`) proves all
    // concrete vtable methods are `NoAddrNoRet` on `param 0`, so dispatching on the receiver
    // cannot observe its address or return it (even when the method returns a pointer-bearing
    // type such as `io::Result<usize>`).
    if matches!(callee, RCallee::Virtual { .. })
        && matches!(semantic, CallSemantic::Ordinary)
        && input_state == AddrTrackState::DirectRef
        && args.first() == Some(&v)
        && !args[1..].contains(&v)
        && func.ty(v).is_some_and(|t| is_shared_dyn_ref_ty(table, t))
    {
        return true;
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
                let mut sub_unsize_deps = BTreeSet::new();
                if collect_addr_free_ref_deps(
                    uses,
                    aux,
                    func,
                    table,
                    interns,
                    std_crate_ids,
                    r,
                    st,
                    allow_return,
                    depth + 1,
                    &mut sub_deps,
                    &mut sub_unsize_deps,
                ) {
                    deps.extend(sub_deps);
                    unsize_deps.extend(sub_unsize_deps);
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

#[expect(
    clippy::too_many_arguments,
    reason = "extracts both direct call deps and unsize-vtable deps for one parameter slot"
)]
fn extract_addr_free_ref_deps(
    uses: &FnRefUses<'_>,
    aux: &FuncAddrAux<'_>,
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    std_crate_ids: &BTreeSet<u64>,
    seed: ValueId,
    seed_state: AddrTrackState,
    allow_return: bool,
) -> Option<(Vec<FieldRefCallDep>, Vec<AddrFreeUnsizeDep>)> {
    let mut deps = BTreeSet::new();
    let mut unsize_deps = BTreeSet::new();
    collect_addr_free_ref_deps(
        uses,
        aux,
        func,
        table,
        interns,
        std_crate_ids,
        seed,
        seed_state,
        allow_return,
        0,
        &mut deps,
        &mut unsize_deps,
    )
    .then(|| {
        (
            canonicalize_field_ref_deps(deps),
            unsize_deps.into_iter().collect(),
        )
    })
}

/// Extracts partition-serializable address-free summaries for a [`ItemKind::Vtable`] item:
/// slot `0` requires every concrete vtable method to be `NoAddrNoRet` on `param 0`; slot
/// `DEEP_PARAM0_SLOT` requires every method to be `NoAddrNoRet` on `DEEP_PARAM0_SLOT`.
/// Fails closed (returns empty) if the vtable contains any supertrait upcast entry (`TraitVPtr`)
/// or an unresolved method link name.
pub(super) fn extract_vtable_addr_free_param_summaries(
    item: &LinkItem,
) -> Vec<AddrFreeParamSummary> {
    if item.kind != ItemKind::Vtable {
        return Vec::new();
    }
    let (Some(vtable), Some(interns)) = (
        item.jir.body().and_then(Body::as_vtable),
        item.jir.interns(),
    ) else {
        return Vec::new();
    };
    let mut direct_deps = BTreeSet::new();
    let mut deep_deps = BTreeSet::new();
    for entry in &vtable.methods {
        match entry {
            VtableMethod::Method(method) => {
                let Some(link_name) = interns.str(method.link_name) else {
                    return Vec::new();
                };
                let callee = JsName::new(link_name.to_owned());
                direct_deps.insert(FieldRefCallDep {
                    callee: callee.clone(),
                    arg_idx: 0,
                    needs_no_ret: true,
                });
                deep_deps.insert(FieldRefCallDep {
                    callee,
                    arg_idx: DEEP_PARAM0_SLOT as u8,
                    needs_no_ret: true,
                });
            }
            VtableMethod::Vacant => {}
            VtableMethod::TraitVPtr(_) => return Vec::new(),
        }
    }
    let direct = canonicalize_field_ref_deps(direct_deps);
    let deep = canonicalize_field_ref_deps(deep_deps);
    vec![
        AddrFreeParamSummary {
            param_idx: 0,
            deps_may_ret: direct.clone(),
            deps_no_ret: Some(direct),
            unsize_deps_may_ret: Vec::new(),
            unsize_deps_no_ret: Some(Vec::new()),
        },
        AddrFreeParamSummary {
            param_idx: DEEP_PARAM0_SLOT as u8,
            deps_may_ret: deep.clone(),
            deps_no_ret: Some(deep),
            unsize_deps_may_ret: Vec::new(),
            unsize_deps_no_ret: Some(Vec::new()),
        },
    ]
}

/// Extracts partition-serializable address-free parameter summaries for a single JIR function.
pub(super) fn extract_func_addr_free_ref_param_summaries(
    item: &LinkItem,
    func: &Func,
    interns: &Interns,
    std_crate_ids: &BTreeSet<u64>,
) -> Vec<AddrFreeParamSummary> {
    if item.kind != ItemKind::Fn {
        return Vec::new();
    }
    if let Some(BodySemantic::Standard(op)) = item.jir.semantic() {
        if is_ever_intercepted_std_op(op) || is_rc_cell_std_op(op) {
            let mut out = Vec::new();
            for i in 0..func.params().len().min(DEEP_PARAM0_SLOT) {
                match std_op_addr_free_arg_mode(op, i) {
                    StdOpArgAddrMode::NoAddrNoRet => out.push(AddrFreeParamSummary {
                        param_idx: i as u8,
                        deps_may_ret: Vec::new(),
                        deps_no_ret: Some(Vec::new()),
                        unsize_deps_may_ret: Vec::new(),
                        unsize_deps_no_ret: Some(Vec::new()),
                    }),
                    StdOpArgAddrMode::NoAddrMayRet => out.push(AddrFreeParamSummary {
                        param_idx: i as u8,
                        deps_may_ret: Vec::new(),
                        deps_no_ret: None,
                        unsize_deps_may_ret: Vec::new(),
                        unsize_deps_no_ret: None,
                    }),
                    StdOpArgAddrMode::MayObserveOrEscape => {}
                }
            }
            if !func.params().is_empty() {
                match std_op_deep_param0_addr_mode(op) {
                    StdOpArgAddrMode::NoAddrNoRet => out.push(AddrFreeParamSummary {
                        param_idx: DEEP_PARAM0_SLOT as u8,
                        deps_may_ret: Vec::new(),
                        deps_no_ret: Some(Vec::new()),
                        unsize_deps_may_ret: Vec::new(),
                        unsize_deps_no_ret: Some(Vec::new()),
                    }),
                    StdOpArgAddrMode::NoAddrMayRet => out.push(AddrFreeParamSummary {
                        param_idx: DEEP_PARAM0_SLOT as u8,
                        deps_may_ret: Vec::new(),
                        deps_no_ret: None,
                        unsize_deps_may_ret: Vec::new(),
                        unsize_deps_no_ret: None,
                    }),
                    StdOpArgAddrMode::MayObserveOrEscape => {}
                }
            }
            return out;
        }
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
    let aux = FuncAddrAux::build(func, table);
    let mut out = Vec::new();
    for (slot_idx, param, seed_state) in candidate_params {
        let Some((deps_may_ret, unsize_deps_may_ret)) = extract_addr_free_ref_deps(
            &uses,
            &aux,
            func,
            table,
            interns,
            std_crate_ids,
            param,
            seed_state,
            true,
        ) else {
            continue;
        };
        let (deps_no_ret, unsize_deps_no_ret) = match extract_addr_free_ref_deps(
            &uses,
            &aux,
            func,
            table,
            interns,
            std_crate_ids,
            param,
            seed_state,
            false,
        ) {
            Some((d, u)) => (Some(d), Some(u)),
            None => (None, None),
        };
        out.push(AddrFreeParamSummary {
            param_idx: slot_idx as u8,
            deps_may_ret,
            deps_no_ret,
            unsize_deps_may_ret,
            unsize_deps_no_ret,
        });
    }
    out
}

/// Solves the whole-program monotone greatest fixpoint over extracted per-function and vtable
/// summaries.
pub(super) fn solve_addr_free_ref_params_from_summaries_with_vtables<'a>(
    fn_items: impl IntoIterator<Item = (&'a JsName, &'a [AddrFreeParamSummary])>,
    vtable_items: impl IntoIterator<Item = ((TypeId, Option<DefinitionId>), &'a [AddrFreeParamSummary])>,
) -> SolvedAddrFreeRefParams {
    let mut fns: Vec<(&'a JsName, &'a [AddrFreeParamSummary])> = Vec::new();
    let mut no_addr_may_ret: BTreeMap<JsName, u64> = BTreeMap::new();
    let mut no_addr_no_ret: BTreeMap<JsName, u64> = BTreeMap::new();
    for (name, params) in fn_items {
        if params.is_empty() {
            continue;
        }
        let mut init_may = 0u64;
        let mut init_no = 0u64;
        for p in params {
            if p.param_idx >= 64 {
                continue;
            }
            let bit = 1u64 << p.param_idx;
            init_may |= bit;
            if p.deps_no_ret.is_some() && p.unsize_deps_no_ret.is_some() {
                init_no |= bit;
            }
        }
        if init_may != 0 || init_no != 0 {
            no_addr_may_ret.insert(name.clone(), init_may);
            if init_no != 0 {
                no_addr_no_ret.insert(name.clone(), init_no);
            }
            fns.push((name, params));
        }
    }

    let mut vtables: Vec<(UnsizeVtableKey, &'a [AddrFreeParamSummary])> = Vec::new();
    let mut vtable_bits: BTreeMap<UnsizeVtableKey, u8> = BTreeMap::new();
    for (key, params) in vtable_items {
        if params.is_empty() {
            continue;
        }
        let mut init = 0u8;
        for p in params {
            if p.param_idx == 0 && p.deps_no_ret.is_some() {
                init |= UNSIZE_VTABLE_DIRECT_BIT;
            } else if p.param_idx as usize == DEEP_PARAM0_SLOT && p.deps_no_ret.is_some() {
                init |= UNSIZE_VTABLE_DEEP_BIT;
            }
        }
        if init != 0 {
            vtable_bits.insert(key, init);
            vtables.push((key, params));
        }
    }

    let dep_satisfied = |dep: &FieldRefCallDep,
                         no_ret_map: &BTreeMap<JsName, u64>,
                         may_ret_map: &BTreeMap<JsName, u64>|
     -> bool {
        if dep.arg_idx >= 64 {
            return false;
        }
        let bit = 1u64 << dep.arg_idx;
        let mask = if dep.needs_no_ret {
            no_ret_map.get(&dep.callee).copied().unwrap_or(0)
        } else {
            may_ret_map.get(&dep.callee).copied().unwrap_or(0)
        };
        (mask & bit) != 0
    };

    let unsize_dep_satisfied =
        |dep: &AddrFreeUnsizeDep, vt_map: &BTreeMap<(TypeId, Option<DefinitionId>), u8>| -> bool {
            let bit = if dep.is_deep {
                UNSIZE_VTABLE_DEEP_BIT
            } else {
                UNSIZE_VTABLE_DIRECT_BIT
            };
            if let Some(&mask) = vt_map.get(&(dep.concrete, Some(dep.principal))) {
                return (mask & bit) != 0;
            }
            if dep.peeled != dep.concrete {
                if let Some(&mask) = vt_map.get(&(dep.peeled, Some(dep.principal))) {
                    return (mask & bit) != 0;
                }
            }
            false
        };

    loop {
        let mut changed = false;
        for &(key, params) in &vtables {
            let cur = vtable_bits.get(&key).copied().unwrap_or(0);
            if cur == 0 {
                continue;
            }
            let mut next = cur;
            for p in params {
                let bit = if p.param_idx == 0 {
                    UNSIZE_VTABLE_DIRECT_BIT
                } else if p.param_idx as usize == DEEP_PARAM0_SLOT {
                    UNSIZE_VTABLE_DEEP_BIT
                } else {
                    continue;
                };
                if (cur & bit) != 0
                    && !p.deps_no_ret.as_ref().is_some_and(|ds| {
                        ds.iter()
                            .all(|d| dep_satisfied(d, &no_addr_no_ret, &no_addr_may_ret))
                    })
                {
                    next &= !bit;
                }
            }
            if next != cur {
                if next == 0 {
                    vtable_bits.remove(&key);
                } else {
                    vtable_bits.insert(key, next);
                }
                changed = true;
            }
        }
        for &(name, params) in &fns {
            let cur_may = no_addr_may_ret.get(name).copied().unwrap_or(0);
            let cur_no = no_addr_no_ret.get(name).copied().unwrap_or(0);
            if cur_may == 0 && cur_no == 0 {
                continue;
            }
            let mut next_may = cur_may;
            let mut next_no = cur_no;
            for p in params {
                if p.param_idx >= 64 {
                    continue;
                }
                let bit = 1u64 << p.param_idx;
                let may_ok = p
                    .deps_may_ret
                    .iter()
                    .all(|d| dep_satisfied(d, &no_addr_no_ret, &no_addr_may_ret))
                    && p.unsize_deps_may_ret
                        .iter()
                        .all(|u| unsize_dep_satisfied(u, &vtable_bits));
                if (cur_may & bit) != 0 && !may_ok {
                    next_may &= !bit;
                    next_no &= !bit;
                } else if (cur_no & bit) != 0 {
                    let no_ok = p.deps_no_ret.as_ref().is_some_and(|ds| {
                        ds.iter()
                            .all(|d| dep_satisfied(d, &no_addr_no_ret, &no_addr_may_ret))
                    }) && p
                        .unsize_deps_no_ret
                        .as_ref()
                        .is_some_and(|us| us.iter().all(|u| unsize_dep_satisfied(u, &vtable_bits)));
                    if !no_ok {
                        next_no &= !bit;
                    }
                }
            }
            if next_may != cur_may {
                if next_may == 0 {
                    no_addr_may_ret.remove(name);
                } else {
                    no_addr_may_ret.insert(name.clone(), next_may);
                }
                changed = true;
            }
            if next_no != cur_no {
                if next_no == 0 {
                    no_addr_no_ret.remove(name);
                } else {
                    no_addr_no_ret.insert(name.clone(), next_no);
                }
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    SolvedAddrFreeRefParams {
        params: AddrFreeRefParams {
            no_addr_no_ret,
            no_addr_may_ret,
        },
        unsize_vtables: vtable_bits,
        offset0_only_read: BTreeMap::new(),
        offset0_only_rw: BTreeMap::new(),
        std_crate_ids: BTreeSet::new(),
    }
}

/// Extracts partition-serializable offset-0-only pointer parameter summaries for a single JIR
/// function (e.g. out-of-line `core::sync::atomic::atomic_*` wrappers and pure single-element
/// load/store helpers).
pub(super) fn extract_func_offset0_only_param_summaries(
    item: &LinkItem,
    func: &Func,
    interns: &Interns,
) -> Vec<Offset0ParamSummary> {
    if item.kind != ItemKind::Fn {
        return Vec::new();
    }
    if let Some(BodySemantic::Standard(op)) = item.jir.semantic() {
        if is_ever_intercepted_std_op(op) || is_rc_cell_std_op(op) {
            return Vec::new();
        }
    }
    let table = &interns.types;
    let mut candidates: Vec<(usize, ValueId, TypeId)> = Vec::new();
    for (i, &param) in func.params().iter().take(64).enumerate() {
        let Some(ty) = func.ty(param) else {
            continue;
        };
        if !is_ref_or_raw_ptr(table, ty) {
            continue;
        }
        let Some(pt) = value::pointee_of(table, table.peeled(ty)) else {
            continue;
        };
        let pt_p = table.peeled(pt);
        if table.is_zst(pt_p)
            || !table.get(pt_p).is_some_and(|d| d.layout.is_sized())
            || table.unsized_tail(pt_p).is_some()
        {
            continue;
        }
        candidates.push((i, param, pt_p));
    }
    if candidates.is_empty() {
        return Vec::new();
    }
    let uses = FnRefUses::build(func);
    let mut out = Vec::new();
    'cand: for (param_idx, param, root_pt) in candidates {
        let mut queue = vec![param];
        let mut seen = BTreeSet::new();
        let mut writes = false;
        let mut deps: BTreeSet<Offset0CallDep> = BTreeSet::new();
        while let Some(cur) = queue.pop() {
            if !seen.insert(cur) {
                continue;
            }
            let Some(cur_uses) = uses.val_uses.get(cur.0 as usize) else {
                continue 'cand;
            };
            for &site in cur_uses {
                match site {
                    FieldRefUse::EdgeArg(phi) => queue.push(phi),
                    FieldRefUse::Return | FieldRefUse::Escape => continue 'cand,
                    FieldRefUse::Op(op) => match &op.kind {
                        OpKind::Copy(_) | OpKind::Move(_) => {
                            let Some(r) = op.result else {
                                continue 'cand;
                            };
                            queue.push(r);
                        }
                        OpKind::Cast {
                            kind: CastKind::Subtype,
                            ..
                        } => {
                            let Some(r) = op.result else {
                                continue 'cand;
                            };
                            queue.push(r);
                        }
                        OpKind::Cast {
                            kind:
                                CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                            to,
                            ..
                        } => {
                            let Some(next_pt_raw) = value::pointee_of(table, table.peeled(*to))
                            else {
                                continue 'cand;
                            };
                            let next_pt = table.peeled(next_pt_raw);
                            if next_pt != root_pt
                                || table.is_zst(next_pt)
                                || !table.get(next_pt).is_some_and(|d| d.layout.is_sized())
                                || table.unsized_tail(next_pt).is_some()
                            {
                                continue 'cand;
                            }
                            let Some(r) = op.result else {
                                continue 'cand;
                            };
                            queue.push(r);
                        }
                        OpKind::Aggregate {
                            variant: 0,
                            active_field: None,
                            fields,
                            ..
                        } => {
                            let non_zst_count = fields
                                .iter()
                                .filter(|&&f| func.ty(f).is_some_and(|t| !table.is_zst(t)))
                                .count();
                            if non_zst_count != 1 {
                                continue 'cand;
                            }
                            let Some(r) = op.result else {
                                continue 'cand;
                            };
                            queue.push(r);
                        }
                        OpKind::Field { base, .. } if *base == cur => {
                            let Some(r) = op.result else {
                                continue 'cand;
                            };
                            queue.push(r);
                        }
                        OpKind::Deref(p) if *p == cur => {}
                        OpKind::StoreThrough { ptr, v } if *ptr == cur && *v != cur => {
                            writes = true;
                        }
                        OpKind::Intrinsic { name, args, .. }
                            if args.first() == Some(&cur) && !args[1..].contains(&cur) =>
                        {
                            let Some(n) = interns.str(*name) else {
                                continue 'cand;
                            };
                            if matches!(
                                n,
                                "read_via_copy" | "volatile_load" | "unaligned_volatile_load"
                            ) || n.starts_with("atomic_load")
                            {
                                // Read-only offset-0 access.
                            } else if matches!(
                                n,
                                "write_via_move"
                                    | "volatile_store"
                                    | "unaligned_volatile_store"
                                    | "nontemporal_store"
                            ) || n.starts_with("atomic_")
                            {
                                writes = true;
                            } else {
                                continue 'cand;
                            }
                        }
                        OpKind::Call {
                            callee: RCallee::Direct { link_name, .. },
                            args,
                            semantic: CallSemantic::Ordinary,
                            ..
                        } => {
                            let Some(cname) = interns.str(*link_name) else {
                                continue 'cand;
                            };
                            let mut matched = false;
                            for (arg_idx, &arg) in args.iter().enumerate() {
                                if arg == cur {
                                    if arg_idx >= 64 {
                                        continue 'cand;
                                    }
                                    matched = true;
                                    deps.insert(Offset0CallDep {
                                        callee: JsName::new(cname.to_owned()),
                                        arg_idx: arg_idx as u8,
                                    });
                                }
                            }
                            if !matched {
                                continue 'cand;
                            }
                        }
                        OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        } => {}
                        _ => continue 'cand,
                    },
                }
            }
        }
        out.push(Offset0ParamSummary {
            param_idx: param_idx as u8,
            writes,
            deps: deps.into_iter().collect(),
        });
    }
    out
}

/// Solves the whole-program monotone greatest fixpoint for offset-0-only pointer parameters,
/// returning `(offset0_only_read, offset0_only_rw)`.
pub(super) fn solve_offset0_only_params_from_summaries<'a>(
    fn_items: impl IntoIterator<Item = (&'a JsName, &'a [Offset0ParamSummary])>,
) -> (BTreeMap<JsName, u64>, BTreeMap<JsName, u64>) {
    let mut fns: Vec<(&'a JsName, &'a [Offset0ParamSummary])> = Vec::new();
    let mut read_map: BTreeMap<JsName, u64> = BTreeMap::new();
    let mut rw_map: BTreeMap<JsName, u64> = BTreeMap::new();
    for (name, params) in fn_items {
        if params.is_empty() {
            continue;
        }
        let mut init_read = 0u64;
        let mut init_rw = 0u64;
        for p in params {
            if p.param_idx >= 64 {
                continue;
            }
            let bit = 1u64 << p.param_idx;
            init_rw |= bit;
            if !p.writes {
                init_read |= bit;
            }
        }
        if init_rw != 0 {
            rw_map.insert(name.clone(), init_rw);
            if init_read != 0 {
                read_map.insert(name.clone(), init_read);
            }
            fns.push((name, params));
        }
    }
    loop {
        let mut changed = false;
        for &(name, params) in &fns {
            let cur_rw = rw_map.get(name).copied().unwrap_or(0);
            let cur_read = read_map.get(name).copied().unwrap_or(0);
            if cur_rw == 0 {
                continue;
            }
            let mut next_rw = cur_rw;
            let mut next_read = cur_read;
            for p in params {
                if p.param_idx >= 64 {
                    continue;
                }
                let bit = 1u64 << p.param_idx;
                if (cur_rw & bit) == 0 {
                    continue;
                }
                let rw_ok = p.deps.iter().all(|d| {
                    d.arg_idx < 64
                        && (rw_map.get(&d.callee).copied().unwrap_or(0) & (1u64 << d.arg_idx)) != 0
                });
                if !rw_ok {
                    next_rw &= !bit;
                    next_read &= !bit;
                } else if (cur_read & bit) != 0 {
                    let read_ok = p.deps.iter().all(|d| {
                        d.arg_idx < 64
                            && (read_map.get(&d.callee).copied().unwrap_or(0) & (1u64 << d.arg_idx))
                                != 0
                    });
                    if !read_ok {
                        next_read &= !bit;
                    }
                }
            }
            if next_rw != cur_rw {
                if next_rw == 0 {
                    rw_map.remove(name);
                } else {
                    rw_map.insert(name.clone(), next_rw);
                }
                changed = true;
            }
            if next_read != cur_read {
                if next_read == 0 {
                    read_map.remove(name);
                } else {
                    read_map.insert(name.clone(), next_read);
                }
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    (read_map, rw_map)
}

/// Computes the whole-program [`SolvedAddrFreeRefParams`] over reachable JIR functions and
/// reachable vtables in parallel, using the exact same summary extractor and greatest-fixpoint
/// solver as ThinLTO `partition_facts`.
pub(super) fn compute_addr_free_ref_params_with_vtables(
    jir_items: &[(&JsName, &LinkItem, &Func, &Interns)],
    reachable_vtables: &[((TypeId, Option<DefinitionId>), &LinkItem)],
    std_crate_ids: &BTreeSet<u64>,
) -> SolvedAddrFreeRefParams {
    if jir_items.is_empty() && reachable_vtables.is_empty() {
        return SolvedAddrFreeRefParams {
            std_crate_ids: std_crate_ids.clone(),
            ..SolvedAddrFreeRefParams::default()
        };
    }
    let extracted: Vec<(&JsName, Vec<AddrFreeParamSummary>, Vec<Offset0ParamSummary>)> =
        if jir_items.is_empty() {
            Vec::new()
        } else {
            let n_chunks = (crate::par::num_threads() * 4).clamp(1, jir_items.len());
            let chunk_size = jir_items.len().div_ceil(n_chunks);
            let chunks: Vec<std::ops::Range<usize>> = (0..jir_items.len())
                .step_by(chunk_size)
                .map(|start| start..(start + chunk_size).min(jir_items.len()))
                .collect();
            type FuncParamSummaries<'b> = (
                &'b JsName,
                Vec<AddrFreeParamSummary>,
                Vec<Offset0ParamSummary>,
            );
            let partials: Vec<Vec<FuncParamSummaries<'_>>> = crate::par::map(&chunks, |r| {
                let mut local = Vec::new();
                for &(name, item, func, interns) in &jir_items[r.clone()] {
                    let params = extract_func_addr_free_ref_param_summaries(
                        item,
                        func,
                        interns,
                        std_crate_ids,
                    );
                    let off0 = extract_func_offset0_only_param_summaries(item, func, interns);
                    if !params.is_empty() || !off0.is_empty() {
                        local.push((name, params, off0));
                    }
                }
                local
            });
            partials.into_iter().flatten().collect()
        };
    let extracted_vtables: Vec<(UnsizeVtableKey, Vec<AddrFreeParamSummary>)> = reachable_vtables
        .iter()
        .filter_map(|&(key, item)| {
            let params = extract_vtable_addr_free_param_summaries(item);
            (!params.is_empty()).then_some((key, params))
        })
        .collect();
    let mut solved = solve_addr_free_ref_params_from_summaries_with_vtables(
        extracted.iter().map(|(name, ps, _)| (*name, ps.as_slice())),
        extracted_vtables
            .iter()
            .map(|(key, ps)| (*key, ps.as_slice())),
    );
    let (offset0_only_read, offset0_only_rw) = solve_offset0_only_params_from_summaries(
        extracted
            .iter()
            .map(|(name, _, off0)| (*name, off0.as_slice())),
    );
    solved.offset0_only_read = offset0_only_read;
    solved.offset0_only_rw = offset0_only_rw;
    solved.std_crate_ids = std_crate_ids.clone();
    solved
}

/// Computes the whole-program [`AddrFreeRefParams`] over reachable JIR items without vtables.
#[cfg(test)]
pub(super) fn compute_addr_free_ref_params(
    jir_items: &[(&JsName, &LinkItem, &Func, &Interns)],
) -> AddrFreeRefParams {
    compute_addr_free_ref_params_with_vtables(jir_items, &[], &BTreeSet::new()).params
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
        AbiSignature, BinaryOp, Body, BodySemantic, CallSemantic, CastKind, DefinitionId,
        DirectItemRef, FnBody, ItemId, Signature, StandardOperation,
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
        // 7. cell_addr_taken(p: &Inner): CellStore + BorrowView(Cell(0), []) passed to
        //    address-observing deref => MayObserveOrEscape (sound fail-closed through cell ref).
        let f_cell_addr_taken = mk_fn(
            7,
            vec![t_ref_inner],
            t_unit,
            vec![CellDef {
                ty: t_ref_inner,
                origin: O,
                boxed: false,
            }],
            vec![vdef(t_ref_inner), vdef(t_ref_ref_inner), vdef(t_usize)],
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
                Op::value(
                    ValueId(2),
                    O,
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ValueId(1),
                        from: t_ref_ref_inner,
                        to: t_usize,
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

    #[test]
    fn rc_drop_clone_deref_are_addr_free_direct_and_fail_closed_deep() {
        for op in [
            StandardOperation::RcDrop,
            StandardOperation::RcClone,
            StandardOperation::RcDeref,
        ] {
            assert_eq!(
                std_op_addr_free_arg_mode(op, 0),
                StdOpArgAddrMode::NoAddrNoRet,
                "{op:?} arg 0 must be NoAddrNoRet"
            );
            assert_eq!(
                std_op_addr_free_arg_mode(op, 1),
                StdOpArgAddrMode::MayObserveOrEscape,
                "{op:?} arg 1 must fail closed"
            );
            assert_eq!(
                std_op_deep_param0_addr_mode(op),
                StdOpArgAddrMode::MayObserveOrEscape,
                "{op:?} deep param 0 must fail closed"
            );
        }

        let mut interns = Interns::new();
        let unit_ty = TypeId(1);
        let u32_ty = TypeId(2);
        let ptr_u32_ty = TypeId(3);
        let rc_ty = TypeId(4);
        let ref_mut_rc = TypeId(5);
        let s_rc = interns.intern_str("Rc");
        let s_ptr = interns.intern_str("ptr");
        let s_rc_drop = interns.intern_str("alloc$rc$drop");

        interns.types.insert(TypeDescriptor {
            id: unit_ty,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::sized(0, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                peeled: unit_ty,
                transparent: None,
                crosses_transparent_union: false,
                enum_repr: None,
                unsized_tail: None,
                byte_element: false,
                pointer_form: None,
                fields: Vec::new(),
            },
        });
        interns.types.insert(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                peeled: u32_ty,
                transparent: None,
                crosses_transparent_union: false,
                enum_repr: None,
                unsized_tail: None,
                byte_element: false,
                pointer_form: None,
                fields: Vec::new(),
            },
        });
        interns.types.insert(TypeDescriptor {
            id: ptr_u32_ty,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: u32_ty,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                peeled: ptr_u32_ty,
                transparent: None,
                crosses_transparent_union: false,
                enum_repr: None,
                unsized_tail: None,
                byte_element: false,
                pointer_form: None,
                fields: Vec::new(),
            },
        });
        interns.types.insert(TypeDescriptor {
            id: rc_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 500,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: s_rc,
                    fields: vec![mires_object::jir::types::FieldDescriptor {
                        key: FieldKey::Name(s_ptr),
                        ty: ptr_u32_ty,
                        offset: 0,
                    }],
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                int: None,
                is_indirect: true,
                needs_clone: false,
                peeled: rc_ty,
                transparent: None,
                crosses_transparent_union: false,
                enum_repr: None,
                unsized_tail: None,
                byte_element: false,
                pointer_form: None,
                fields: Vec::new(),
            },
        });
        interns.types.insert(TypeDescriptor {
            id: ref_mut_rc,
            name: None,
            kind: TypeKind::Reference {
                pointee: rc_ty,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                peeled: ref_mut_rc,
                transparent: None,
                crosses_transparent_union: false,
                enum_repr: None,
                unsized_tail: None,
                byte_element: false,
                pointer_form: None,
                fields: Vec::new(),
            },
        });

        let shared = std::sync::Arc::new(interns);
        let mk_item = |name: &str, hash: u64, sem: BodySemantic| {
            let item_id = ItemId {
                definition: DefinitionId {
                    crate_id: 2,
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
                    arguments: vec![ref_mut_rc],
                    result: unit_ty,
                    abi: AbiSignature::default(),
                },
            });
            let summary = ItemSummary::synthetic_available(JsName::from(name), Some(item_id));
            LinkItem {
                name: JsName::from(name),
                kind: ItemKind::Fn,
                crate_name: "alloc".to_owned(),
                debug_path: format!("alloc::{name}"),
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                synthesized: None,
                map: Default::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: AllocatorProvider::Default,
                jir: LinkJir::from_decoded(
                    summary,
                    body,
                    OriginTable::empty(StrId(0)),
                    shared.clone(),
                ),
            }
        };
        const O: OriginId = OriginId(0);
        let vdef = |ty: TypeId| ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin: O,
        };
        let f_rc_drop_std = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 2,
                    local_hash: 501,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: vec![ref_mut_rc],
                result: unit_ty,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![vdef(ref_mut_rc)]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                // Realistic MIR body invoking GlobalAllocator (like `Rc::drop_slow` -> `Weak::drop`):
                // audited `StandardOperation::RcDrop` table must still prove arg 0 `NoAddrNoRet`
                // while keeping `DEEP_PARAM0_SLOT` fail-closed.
                plain_ops: vec![Op {
                    result: None,
                    kind: OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 2,
                                    local_hash: 999,
                                },
                                instantiation: 0,
                            },
                            link_name: s_rc_drop,
                        },
                        args: vec![ValueId(0)],
                        semantic: CallSemantic::GlobalAllocator,
                        track_caller: CallerLocation::None,
                    },
                    origin: O,
                }],
                term: RTerm::Return(None),
            }]),
        };
        // `drop_in_place` calling `Rc::drop` via `DropGlue::Direct`!
        let f_drop_in_place = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 2,
                    local_hash: 502,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: vec![ref_mut_rc],
                result: unit_ty,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![vdef(ref_mut_rc)]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![Op {
                    result: None,
                    kind: OpKind::Drop {
                        root: Root::Value(ValueId(0)),
                        path: vec![Proj::Deref],
                        glue: DropGlue::Direct(DirectItemRef {
                            item: f_rc_drop_std.item,
                            link_name: s_rc_drop,
                        }),
                    },
                    origin: O,
                }],
                term: RTerm::Return(None),
            }]),
        };

        let it_rc_drop = mk_item(
            "alloc$rc$drop",
            501,
            BodySemantic::Standard(StandardOperation::RcDrop),
        );
        let it_dip = mk_item("drop_in_place_rc", 502, BodySemantic::Ordinary);
        let n_rc = JsName::from("alloc$rc$drop");
        let n_dip = JsName::from("drop_in_place_rc");
        let solved = compute_addr_free_ref_params(&[
            (&n_rc, &it_rc_drop, &f_rc_drop_std, shared.as_ref()),
            (&n_dip, &it_dip, &f_drop_in_place, shared.as_ref()),
        ]);

        assert_eq!(
            solved.lookup("alloc$rc$drop", 0),
            StdOpArgAddrMode::NoAddrNoRet
        );
        assert_eq!(
            solved.lookup("alloc$rc$drop", DEEP_PARAM0_SLOT),
            StdOpArgAddrMode::MayObserveOrEscape,
            "RcDrop must stay fail-closed on DEEP_PARAM0_SLOT"
        );
        assert_eq!(
            solved.lookup("drop_in_place_rc", 0),
            StdOpArgAddrMode::NoAddrNoRet
        );
        assert_eq!(
            solved.lookup("drop_in_place_rc", DEEP_PARAM0_SLOT),
            StdOpArgAddrMode::MayObserveOrEscape,
            "drop_in_place::<Rc<T>> must stay fail-closed on DEEP_PARAM0_SLOT"
        );
    }

    #[test]
    fn dyn_debug_unsize_vtable_and_fmt_placeholder_soundness() {
        use mires_object::jir::semantic::VtableBody;
        use mires_object::jir::types::{EnumTagLayout, SigAbi, SigDescriptor, VariantDescriptor};

        let mut interns = Interns::new();
        const CORE_CRATE: u64 = 1;
        const USER_CRATE: u64 = 9;
        let std_crate_ids: BTreeSet<u64> = [CORE_CRATE].into_iter().collect();

        let trait_debug = DefinitionId {
            crate_id: CORE_CRATE,
            local_hash: 1001,
        };
        let trait_sub = DefinitionId {
            crate_id: USER_CRATE,
            local_hash: 1002,
        };

        let s_lock = interns.intern_str("Lock");
        let s_guard = interns.intern_str("Guard");
        let s_poison = interns.intern_str("PoisonError");
        let s_evil_poison = interns.intern_str("EvilPoisonError");
        let s_evil_self = interns.intern_str("EvilSelf");
        let s_f0 = interns.intern_str("_0");
        let s_placeholder = interns.intern_str("Placeholder");
        let s_count = interns.intern_str("Count");
        let s_value = interns.intern_str("value");
        let s_formatter = interns.intern_str("formatter");
        let s_lifetime = interns.intern_str("_lifetime");
        let s_poison_fmt = interns.intern_str("poison_fmt");
        let s_evil_guard_fmt = interns.intern_str("evil_guard_fmt");
        let s_evil_self_fmt = interns.intern_str("evil_self_fmt");
        let s_dyn_ref_fmt = interns.intern_str("dyn_ref_fmt");
        let s_unwrap_failed = interns.intern_str("unwrap_failed");
        let s_rw_read = interns.intern_str("rw_read");
        let s_super_vtable = interns.intern_str("vtable$super");

        let t_unit = TypeId(1);
        let t_u32 = TypeId(2);
        let t_lock = TypeId(3);
        let t_ref_lock = TypeId(4);
        let t_guard = TypeId(5);
        let t_poison = TypeId(6);
        let t_ref_poison = TypeId(7);
        let t_evil_poison = TypeId(8);
        let t_ref_evil_poison = TypeId(9);
        let t_evil_self = TypeId(10);
        let t_ref_evil_self = TypeId(11);
        let t_dyn_debug = TypeId(12);
        let t_ref_dyn_debug = TypeId(13);
        let t_ref_ref_dyn_debug = TypeId(14);
        let t_ptr_ref_dyn_debug = TypeId(15);
        let t_ptr_opaque = TypeId(16);
        let t_fn_ptr_fmt = TypeId(17);
        let t_fndef_dyn_ref_fmt = TypeId(18);
        let t_core_arg_type = TypeId(19);
        let t_user_arg_type = TypeId(20);
        let t_dyn_sub = TypeId(21);
        let t_ref_dyn_sub = TypeId(22);
        let t_ptr_lock = TypeId(23);
        let t_ptr_evil_self = TypeId(24);
        let t_ref_u32 = TypeId(25);
        let t_ptr_u32 = TypeId(26);

        let mk_plain = |id: TypeId, kind: TypeKind, size: u64, is_indirect: bool| TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.max(1)).unwrap()),
            js: JsFacts {
                int: None,
                is_indirect,
                needs_clone: false,
                peeled: id,
                transparent: None,
                crosses_transparent_union: false,
                enum_repr: None,
                unsized_tail: None,
                byte_element: false,
                pointer_form: None,
                fields: Vec::new(),
            },
        };
        let mk_struct = |id: TypeId, crate_id: u64, hash: u64, name: StrId, field_ty: TypeId| {
            mk_plain(
                id,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id,
                        local_hash: hash,
                    },
                    args: Vec::new(),
                    kind: AdtKind::Struct {
                        name,
                        fields: vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: field_ty,
                            offset: 0,
                        }],
                    },
                    meta: mires_object::jir::types::AdtMeta::default(),
                },
                4,
                true,
            )
        };

        let sig_fmt = interns.intern_sig(SigDescriptor {
            inputs: vec![t_ptr_opaque],
            output: t_unit,
            abi: SigAbi::Rust,
            track_caller: false,
            unwind: false,
        });
        let item_dyn_ref_fmt = ItemId {
            definition: DefinitionId {
                crate_id: CORE_CRATE,
                local_hash: 604,
            },
            instantiation: 0,
        };
        let item_poison_fmt = ItemId {
            definition: DefinitionId {
                crate_id: CORE_CRATE,
                local_hash: 601,
            },
            instantiation: 0,
        };
        let item_evil_guard_fmt = ItemId {
            definition: DefinitionId {
                crate_id: USER_CRATE,
                local_hash: 602,
            },
            instantiation: 0,
        };
        let item_evil_self_fmt = ItemId {
            definition: DefinitionId {
                crate_id: USER_CRATE,
                local_hash: 603,
            },
            instantiation: 0,
        };
        let item_unwrap_failed = ItemId {
            definition: DefinitionId {
                crate_id: CORE_CRATE,
                local_hash: 605,
            },
            instantiation: 0,
        };
        let item_rw_read = ItemId {
            definition: DefinitionId {
                crate_id: CORE_CRATE,
                local_hash: 606,
            },
            instantiation: 0,
        };

        interns
            .types
            .insert(mk_plain(t_unit, TypeKind::Tuple(Vec::new()), 0, false));
        interns.types.insert(mk_plain(
            t_u32,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        interns
            .types
            .insert(mk_struct(t_lock, CORE_CRATE, 701, s_lock, t_u32));
        interns.types.insert(mk_plain(
            t_ref_lock,
            TypeKind::Reference {
                pointee: t_lock,
                mutable: false,
            },
            4,
            false,
        ));
        interns
            .types
            .insert(mk_struct(t_guard, CORE_CRATE, 702, s_guard, t_ref_lock));
        interns
            .types
            .insert(mk_struct(t_poison, CORE_CRATE, 703, s_poison, t_guard));
        interns.types.insert(mk_plain(
            t_ref_poison,
            TypeKind::Reference {
                pointee: t_poison,
                mutable: false,
            },
            4,
            false,
        ));
        interns.types.insert(mk_struct(
            t_evil_poison,
            USER_CRATE,
            704,
            s_evil_poison,
            t_guard,
        ));
        interns.types.insert(mk_plain(
            t_ref_evil_poison,
            TypeKind::Reference {
                pointee: t_evil_poison,
                mutable: false,
            },
            4,
            false,
        ));
        interns
            .types
            .insert(mk_struct(t_evil_self, USER_CRATE, 705, s_evil_self, t_u32));
        interns.types.insert(mk_plain(
            t_ref_evil_self,
            TypeKind::Reference {
                pointee: t_evil_self,
                mutable: false,
            },
            4,
            false,
        ));
        interns.types.insert(TypeDescriptor {
            id: t_dyn_debug,
            name: None,
            kind: TypeKind::Dynamic {
                principal: Some(trait_debug),
                auto: Vec::new(),
            },
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::MIN),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                peeled: t_dyn_debug,
                transparent: None,
                crosses_transparent_union: false,
                enum_repr: None,
                unsized_tail: None,
                byte_element: false,
                pointer_form: None,
                fields: Vec::new(),
            },
        });
        interns.types.insert(mk_plain(
            t_ref_dyn_debug,
            TypeKind::Reference {
                pointee: t_dyn_debug,
                mutable: false,
            },
            8,
            false,
        ));
        interns.types.insert(mk_plain(
            t_ref_ref_dyn_debug,
            TypeKind::Reference {
                pointee: t_ref_dyn_debug,
                mutable: false,
            },
            4,
            false,
        ));
        interns.types.insert(mk_plain(
            t_ptr_ref_dyn_debug,
            TypeKind::RawPointer {
                pointee: t_ref_dyn_debug,
                mutable: false,
            },
            4,
            false,
        ));
        interns.types.insert(mk_plain(
            t_ptr_opaque,
            TypeKind::RawPointer {
                pointee: t_unit,
                mutable: false,
            },
            4,
            false,
        ));
        interns.types.insert(mk_plain(
            t_fn_ptr_fmt,
            TypeKind::FnPtr { sig: sig_fmt },
            4,
            false,
        ));
        interns.types.insert(mk_plain(
            t_fndef_dyn_ref_fmt,
            TypeKind::FnDef {
                def: item_dyn_ref_fmt.definition,
                instance: Some(DirectItemRef {
                    item: item_dyn_ref_fmt,
                    link_name: s_dyn_ref_fmt,
                }),
                sig: sig_fmt,
            },
            0,
            false,
        ));
        let mk_arg_enum = |id: TypeId, crate_id: u64, hash: u64| {
            mk_plain(
                id,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id,
                        local_hash: hash,
                    },
                    args: Vec::new(),
                    kind: AdtKind::Enum {
                        variants: vec![
                            VariantDescriptor {
                                name: s_placeholder,
                                logical_discr: 0,
                                fields: vec![
                                    FieldDescriptor {
                                        key: FieldKey::Name(s_value),
                                        ty: t_ptr_opaque,
                                        offset: 0,
                                    },
                                    FieldDescriptor {
                                        key: FieldKey::Name(s_formatter),
                                        ty: t_fn_ptr_fmt,
                                        offset: 4,
                                    },
                                    FieldDescriptor {
                                        key: FieldKey::Name(s_lifetime),
                                        ty: t_unit,
                                        offset: 8,
                                    },
                                ],
                            },
                            VariantDescriptor {
                                name: s_count,
                                logical_discr: 1,
                                fields: vec![FieldDescriptor {
                                    key: FieldKey::Index(0),
                                    ty: t_u32,
                                    offset: 0,
                                }],
                            },
                        ],
                        tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                        result_ok_variant: None,
                        tag_key: None,
                    },
                    meta: mires_object::jir::types::AdtMeta::default(),
                },
                8,
                true,
            )
        };
        interns
            .types
            .insert(mk_arg_enum(t_core_arg_type, CORE_CRATE, 706));
        interns
            .types
            .insert(mk_arg_enum(t_user_arg_type, USER_CRATE, 707));
        interns.types.insert(TypeDescriptor {
            id: t_dyn_sub,
            name: None,
            kind: TypeKind::Dynamic {
                principal: Some(trait_sub),
                auto: Vec::new(),
            },
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::MIN),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                peeled: t_dyn_sub,
                transparent: None,
                crosses_transparent_union: false,
                enum_repr: None,
                unsized_tail: None,
                byte_element: false,
                pointer_form: None,
                fields: Vec::new(),
            },
        });
        interns.types.insert(mk_plain(
            t_ref_dyn_sub,
            TypeKind::Reference {
                pointee: t_dyn_sub,
                mutable: false,
            },
            8,
            false,
        ));
        interns.types.insert(mk_plain(
            t_ptr_lock,
            TypeKind::RawPointer {
                pointee: t_lock,
                mutable: false,
            },
            4,
            false,
        ));
        interns.types.insert(mk_plain(
            t_ptr_evil_self,
            TypeKind::RawPointer {
                pointee: t_evil_self,
                mutable: false,
            },
            4,
            false,
        ));
        interns.types.insert(mk_plain(
            t_ref_u32,
            TypeKind::Reference {
                pointee: t_u32,
                mutable: false,
            },
            4,
            false,
        ));
        interns.types.insert(mk_plain(
            t_ptr_u32,
            TypeKind::RawPointer {
                pointee: t_u32,
                mutable: false,
            },
            4,
            false,
        ));

        let shared = std::sync::Arc::new(interns);
        const O: OriginId = OriginId(0);
        let vdef = |ty: TypeId| ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin: O,
        };
        let mk_fn_item = |name: &str, item_id: ItemId, sem: BodySemantic, sig: Signature| {
            let body = Body::Function(FnBody {
                item: item_id,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: sem,
                signature: sig,
            });
            let summary = ItemSummary::synthetic_available(JsName::from(name), Some(item_id));
            LinkItem {
                name: JsName::from(name),
                kind: ItemKind::Fn,
                crate_name: "test".to_owned(),
                debug_path: format!("test::{name}"),
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                synthesized: None,
                map: Default::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: AllocatorProvider::Default,
                jir: LinkJir::from_decoded(
                    summary,
                    body,
                    OriginTable::empty(StrId(0)),
                    shared.clone(),
                ),
            }
        };
        let mk_vtable_item = |name: &str,
                              hash: u64,
                              concrete: TypeId,
                              trait_ref: DefinitionId,
                              methods: Vec<VtableMethod>| {
            let item_id = ItemId {
                definition: DefinitionId {
                    crate_id: USER_CRATE,
                    local_hash: hash,
                },
                instantiation: 0,
            };
            let body = Body::Vtable(VtableBody {
                item: item_id,
                concrete,
                trait_ref: Some(trait_ref),
                drop_in_place: None,
                size: 4,
                align: std::num::NonZeroU64::new(4).unwrap(),
                methods,
            });
            let summary = ItemSummary::synthetic_available(JsName::from(name), Some(item_id));
            LinkItem {
                name: JsName::from(name),
                kind: ItemKind::Vtable,
                crate_name: "test".to_owned(),
                debug_path: format!("test::{name}"),
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                synthesized: None,
                map: Default::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: AllocatorProvider::Default,
                jir: LinkJir::from_decoded(
                    summary,
                    body,
                    OriginTable::empty(StrId(0)),
                    shared.clone(),
                ),
            }
        };

        // 1. `poison_fmt(&PoisonError<Guard>) -> ()`: ignores `self` -> NoAddrNoRet on 0 AND 63.
        let f_poison_fmt = Func {
            item: item_poison_fmt,
            sig: Signature {
                arguments: vec![t_ref_poison],
                result: t_unit,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![vdef(t_ref_poison)]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: Vec::new(),
                term: RTerm::Return(None),
            }]),
        };

        // 2. `evil_guard_fmt(&EvilPoisonError<Guard>) -> ()`: reads `self.0.0` (`&Lock`) and
        //    exposes its address -> passes slot 0, FAILS CLOSED on DEEP_PARAM0_SLOT (63)!
        let f_evil_guard_fmt = Func {
            item: item_evil_guard_fmt,
            sig: Signature {
                arguments: vec![t_ref_evil_poison],
                result: t_unit,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                vdef(t_ref_evil_poison),
                vdef(t_evil_poison),
                vdef(t_guard),
                vdef(t_ref_lock),
                vdef(t_ptr_lock),
                vdef(t_u32),
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![
                    Op::value(ValueId(1), O, OpKind::Deref(ValueId(0))),
                    Op::value(
                        ValueId(2),
                        O,
                        OpKind::Field {
                            base: ValueId(1),
                            variant: None,
                            field: 0,
                        },
                    ),
                    Op::value(
                        ValueId(3),
                        O,
                        OpKind::Field {
                            base: ValueId(2),
                            variant: None,
                            field: 0,
                        },
                    ),
                    Op::value(
                        ValueId(4),
                        O,
                        OpKind::Cast {
                            kind: CastKind::PointerCoercion,
                            v: ValueId(3),
                            from: t_ref_lock,
                            to: t_ptr_lock,
                        },
                    ),
                    Op::value(
                        ValueId(5),
                        O,
                        OpKind::Cast {
                            kind: CastKind::PointerExposeProvenance,
                            v: ValueId(4),
                            from: t_ptr_lock,
                            to: t_u32,
                        },
                    ),
                ],
                term: RTerm::Return(None),
            }]),
        };

        // 3. `evil_self_fmt(&EvilSelf) -> ()`: exposes `&self`'s own address -> FAILS CLOSED on 0!
        let f_evil_self_fmt = Func {
            item: item_evil_self_fmt,
            sig: Signature {
                arguments: vec![t_ref_evil_self],
                result: t_unit,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                vdef(t_ref_evil_self),
                vdef(t_ptr_evil_self),
                vdef(t_u32),
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![
                    Op::value(
                        ValueId(1),
                        O,
                        OpKind::Cast {
                            kind: CastKind::PointerCoercion,
                            v: ValueId(0),
                            from: t_ref_evil_self,
                            to: t_ptr_evil_self,
                        },
                    ),
                    Op::value(
                        ValueId(2),
                        O,
                        OpKind::Cast {
                            kind: CastKind::PointerExposeProvenance,
                            v: ValueId(1),
                            from: t_ptr_evil_self,
                            to: t_u32,
                        },
                    ),
                ],
                term: RTerm::Return(None),
            }]),
        };

        // 4. `<&dyn Debug as Debug>::fmt(&&dyn Debug) -> ()`: Deref + Virtual dispatch.
        let f_dyn_ref_fmt = Func {
            item: item_dyn_ref_fmt,
            sig: Signature {
                arguments: vec![t_ref_ref_dyn_debug],
                result: t_unit,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![vdef(t_ref_ref_dyn_debug), vdef(t_ref_dyn_debug)]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![
                    Op::value(ValueId(1), O, OpKind::Deref(ValueId(0))),
                    Op {
                        result: None,
                        origin: O,
                        kind: OpKind::Call {
                            callee: RCallee::Virtual {
                                slot: 3,
                                receiver: t_ref_dyn_debug,
                            },
                            args: vec![ValueId(1)],
                            semantic: CallSemantic::Ordinary,
                            track_caller: CallerLocation::None,
                        },
                    },
                ],
                term: RTerm::Return(None),
            }]),
        };

        // 5. `unwrap_failed(msg: u32, error: &dyn Debug) -> !`: stores `error` in a cell, borrows
        //    `&&dyn Debug`, erases to `*const Opaque`, builds core `ArgumentType::Placeholder` with
        //    `formatter = dyn_ref_fmt`.
        let f_unwrap_failed = Func {
            item: item_unwrap_failed,
            sig: Signature {
                arguments: vec![t_u32, t_ref_dyn_debug],
                result: t_unit,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::from(vec![mires_jir_ssa::repr::CellDef {
                ty: t_ref_dyn_debug,
                boxed: false,
                origin: O,
            }]),
            values: IndexVec::from(vec![
                vdef(t_u32),               // 0: msg
                vdef(t_ref_dyn_debug),     // 1: error
                vdef(t_ref_ref_dyn_debug), // 2: &cell(error)
                vdef(t_ptr_ref_dyn_debug), // 3: *const &dyn Debug
                vdef(t_ptr_opaque),        // 4: *const Opaque
                vdef(t_fndef_dyn_ref_fmt), // 5: FnDef(dyn_ref_fmt)
                vdef(t_fn_ptr_fmt),        // 6: FnPtr
                vdef(t_unit),              // 7: _lifetime
                vdef(t_core_arg_type),     // 8: Placeholder
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1)],
                plain_ops: vec![
                    Op {
                        result: None,
                        origin: O,
                        kind: OpKind::CellAlloc(CellId(0)),
                    },
                    Op {
                        result: None,
                        origin: O,
                        kind: OpKind::CellStore {
                            cell: CellId(0),
                            v: ValueId(1),
                        },
                    },
                    Op::value(
                        ValueId(2),
                        O,
                        OpKind::BorrowView {
                            root: Root::Cell(CellId(0)),
                            path: Vec::new(),
                            mutable: false,
                        },
                    ),
                    Op::value(
                        ValueId(3),
                        O,
                        OpKind::Cast {
                            kind: CastKind::PointerCoercion,
                            v: ValueId(2),
                            from: t_ref_ref_dyn_debug,
                            to: t_ptr_ref_dyn_debug,
                        },
                    ),
                    Op::value(
                        ValueId(4),
                        O,
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(3),
                            from: t_ptr_ref_dyn_debug,
                            to: t_ptr_opaque,
                        },
                    ),
                    Op::value(ValueId(5), O, OpKind::Const(ConstTree::Unit)),
                    Op::value(
                        ValueId(6),
                        O,
                        OpKind::Cast {
                            kind: CastKind::PointerCoercion,
                            v: ValueId(5),
                            from: t_fndef_dyn_ref_fmt,
                            to: t_fn_ptr_fmt,
                        },
                    ),
                    Op::value(ValueId(7), O, OpKind::Const(ConstTree::Unit)),
                    Op::value(
                        ValueId(8),
                        O,
                        OpKind::Aggregate {
                            ty: t_core_arg_type,
                            variant: 0,
                            fields: vec![ValueId(4), ValueId(6), ValueId(7)],
                            active_field: None,
                        },
                    ),
                ],
                term: RTerm::Unreachable,
            }]),
        };

        // 6. Fake user-crate `Placeholder` enum: MUST FAIL CLOSED (`def.crate_id` not in std!).
        let f_fake_placeholder = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: USER_CRATE,
                    local_hash: 607,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: vec![t_ref_u32],
                result: t_unit,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                vdef(t_ref_u32),
                vdef(t_ptr_u32),
                vdef(t_ptr_opaque),
                vdef(t_fndef_dyn_ref_fmt),
                vdef(t_fn_ptr_fmt),
                vdef(t_unit),
                vdef(t_user_arg_type),
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![
                    Op::value(
                        ValueId(1),
                        O,
                        OpKind::Cast {
                            kind: CastKind::PointerCoercion,
                            v: ValueId(0),
                            from: t_ref_u32,
                            to: t_ptr_u32,
                        },
                    ),
                    Op::value(
                        ValueId(2),
                        O,
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(1),
                            from: t_ptr_u32,
                            to: t_ptr_opaque,
                        },
                    ),
                    Op::value(ValueId(3), O, OpKind::Const(ConstTree::Unit)),
                    Op::value(
                        ValueId(4),
                        O,
                        OpKind::Cast {
                            kind: CastKind::PointerCoercion,
                            v: ValueId(3),
                            from: t_fndef_dyn_ref_fmt,
                            to: t_fn_ptr_fmt,
                        },
                    ),
                    Op::value(ValueId(5), O, OpKind::Const(ConstTree::Unit)),
                    Op::value(
                        ValueId(6),
                        O,
                        OpKind::Aggregate {
                            ty: t_user_arg_type,
                            variant: 0,
                            fields: vec![ValueId(2), ValueId(4), ValueId(5)],
                            active_field: None,
                        },
                    ),
                ],
                term: RTerm::Return(None),
            }]),
        };

        // 7. `caller_ok(&Lock)`: RwLockRead -> PoisonError<Guard> -> &dyn Debug -> unwrap_failed.
        let mk_lock_caller = |hash: u64, err_ty: TypeId, ref_err_ty: TypeId, target_dyn: TypeId| {
            Func {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: USER_CRATE,
                        local_hash: hash,
                    },
                    instantiation: 0,
                },
                sig: Signature {
                    arguments: vec![t_ref_lock],
                    result: t_unit,
                    abi: AbiSignature::default(),
                },
                cells: IndexVec::from(vec![mires_jir_ssa::repr::CellDef {
                    ty: err_ty,
                    boxed: false,
                    origin: O,
                }]),
                values: IndexVec::from(vec![
                    vdef(t_ref_lock), // 0: &Lock
                    vdef(t_guard),    // 1: Guard from RwLockRead
                    vdef(err_ty),     // 2: PoisonError(Guard)
                    vdef(ref_err_ty), // 3: &PoisonError(Guard)
                    vdef(target_dyn), // 4: &dyn Debug / &dyn Sub
                    vdef(t_u32),      // 5: msg
                ]),
                blocks: IndexVec::from(vec![RBlock {
                    params: vec![ValueId(0)],
                    plain_ops: vec![
                        Op::value(
                            ValueId(1),
                            O,
                            OpKind::Call {
                                callee: RCallee::Direct {
                                    item: item_rw_read,
                                    link_name: s_rw_read,
                                },
                                args: vec![ValueId(0)],
                                semantic: CallSemantic::Standard(StandardOperation::RwLockRead),
                                track_caller: CallerLocation::None,
                            },
                        ),
                        Op::value(
                            ValueId(2),
                            O,
                            OpKind::Aggregate {
                                ty: err_ty,
                                variant: 0,
                                fields: vec![ValueId(1)],
                                active_field: None,
                            },
                        ),
                        Op {
                            result: None,
                            origin: O,
                            kind: OpKind::CellAlloc(CellId(0)),
                        },
                        Op {
                            result: None,
                            origin: O,
                            kind: OpKind::CellStore {
                                cell: CellId(0),
                                v: ValueId(2),
                            },
                        },
                        Op::value(
                            ValueId(3),
                            O,
                            OpKind::BorrowView {
                                root: Root::Cell(CellId(0)),
                                path: Vec::new(),
                                mutable: false,
                            },
                        ),
                        Op::value(
                            ValueId(4),
                            O,
                            OpKind::Cast {
                                kind: CastKind::PointerCoercion,
                                v: ValueId(3),
                                from: ref_err_ty,
                                to: target_dyn,
                            },
                        ),
                        Op::value(
                            ValueId(5),
                            O,
                            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
                        ),
                        Op {
                            result: None,
                            origin: O,
                            kind: OpKind::Call {
                                callee: RCallee::Direct {
                                    item: item_unwrap_failed,
                                    link_name: s_unwrap_failed,
                                },
                                args: vec![ValueId(5), ValueId(4)],
                                semantic: CallSemantic::Ordinary,
                                track_caller: CallerLocation::None,
                            },
                        },
                    ],
                    term: RTerm::Return(None),
                }]),
            }
        };
        let f_caller_ok = mk_lock_caller(608, t_poison, t_ref_poison, t_ref_dyn_debug);
        let f_caller_evil_guard =
            mk_lock_caller(609, t_evil_poison, t_ref_evil_poison, t_ref_dyn_debug);
        let f_caller_supertrait = mk_lock_caller(610, t_poison, t_ref_poison, t_ref_dyn_sub);

        // 8. `caller_evil_self(&EvilSelf)` -> unsize `&EvilSelf -> &dyn Debug` -> unwrap_failed.
        let f_caller_evil_self = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: USER_CRATE,
                    local_hash: 611,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: vec![t_ref_evil_self],
                result: t_unit,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                vdef(t_ref_evil_self),
                vdef(t_ref_dyn_debug),
                vdef(t_u32),
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![
                    Op::value(
                        ValueId(1),
                        O,
                        OpKind::Cast {
                            kind: CastKind::PointerCoercion,
                            v: ValueId(0),
                            from: t_ref_evil_self,
                            to: t_ref_dyn_debug,
                        },
                    ),
                    Op::value(
                        ValueId(2),
                        O,
                        OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
                    ),
                    Op {
                        result: None,
                        origin: O,
                        kind: OpKind::Call {
                            callee: RCallee::Direct {
                                item: item_unwrap_failed,
                                link_name: s_unwrap_failed,
                            },
                            args: vec![ValueId(2), ValueId(1)],
                            semantic: CallSemantic::Ordinary,
                            track_caller: CallerLocation::None,
                        },
                    },
                ],
                term: RTerm::Return(None),
            }]),
        };

        let fn_entries = [
            (
                JsName::from("poison_fmt"),
                mk_fn_item(
                    "poison_fmt",
                    item_poison_fmt,
                    BodySemantic::Ordinary,
                    f_poison_fmt.sig.clone(),
                ),
                f_poison_fmt,
            ),
            (
                JsName::from("evil_guard_fmt"),
                mk_fn_item(
                    "evil_guard_fmt",
                    item_evil_guard_fmt,
                    BodySemantic::Ordinary,
                    f_evil_guard_fmt.sig.clone(),
                ),
                f_evil_guard_fmt,
            ),
            (
                JsName::from("evil_self_fmt"),
                mk_fn_item(
                    "evil_self_fmt",
                    item_evil_self_fmt,
                    BodySemantic::Ordinary,
                    f_evil_self_fmt.sig.clone(),
                ),
                f_evil_self_fmt,
            ),
            (
                JsName::from("dyn_ref_fmt"),
                mk_fn_item(
                    "dyn_ref_fmt",
                    item_dyn_ref_fmt,
                    BodySemantic::Ordinary,
                    f_dyn_ref_fmt.sig.clone(),
                ),
                f_dyn_ref_fmt,
            ),
            (
                JsName::from("unwrap_failed"),
                mk_fn_item(
                    "unwrap_failed",
                    item_unwrap_failed,
                    BodySemantic::Ordinary,
                    f_unwrap_failed.sig.clone(),
                ),
                f_unwrap_failed,
            ),
            (
                JsName::from("fake_placeholder"),
                mk_fn_item(
                    "fake_placeholder",
                    f_fake_placeholder.item,
                    BodySemantic::Ordinary,
                    f_fake_placeholder.sig.clone(),
                ),
                f_fake_placeholder,
            ),
            (
                JsName::from("caller_ok"),
                mk_fn_item(
                    "caller_ok",
                    f_caller_ok.item,
                    BodySemantic::Ordinary,
                    f_caller_ok.sig.clone(),
                ),
                f_caller_ok,
            ),
            (
                JsName::from("caller_evil_guard"),
                mk_fn_item(
                    "caller_evil_guard",
                    f_caller_evil_guard.item,
                    BodySemantic::Ordinary,
                    f_caller_evil_guard.sig.clone(),
                ),
                f_caller_evil_guard,
            ),
            (
                JsName::from("caller_supertrait"),
                mk_fn_item(
                    "caller_supertrait",
                    f_caller_supertrait.item,
                    BodySemantic::Ordinary,
                    f_caller_supertrait.sig.clone(),
                ),
                f_caller_supertrait,
            ),
            (
                JsName::from("caller_evil_self"),
                mk_fn_item(
                    "caller_evil_self",
                    f_caller_evil_self.item,
                    BodySemantic::Ordinary,
                    f_caller_evil_self.sig.clone(),
                ),
                f_caller_evil_self,
            ),
        ];

        let vt_poison = mk_vtable_item(
            "vtable$poison_debug",
            801,
            t_poison,
            trait_debug,
            vec![VtableMethod::Method(DirectItemRef {
                item: item_poison_fmt,
                link_name: s_poison_fmt,
            })],
        );
        let vt_evil_guard = mk_vtable_item(
            "vtable$evil_guard_debug",
            802,
            t_evil_poison,
            trait_debug,
            vec![VtableMethod::Method(DirectItemRef {
                item: item_evil_guard_fmt,
                link_name: s_evil_guard_fmt,
            })],
        );
        let vt_evil_self = mk_vtable_item(
            "vtable$evil_self_debug",
            803,
            t_evil_self,
            trait_debug,
            vec![VtableMethod::Method(DirectItemRef {
                item: item_evil_self_fmt,
                link_name: s_evil_self_fmt,
            })],
        );
        let vt_supertrait = mk_vtable_item(
            "vtable$poison_sub",
            804,
            t_poison,
            trait_sub,
            vec![
                VtableMethod::Method(DirectItemRef {
                    item: item_poison_fmt,
                    link_name: s_poison_fmt,
                }),
                VtableMethod::TraitVPtr(s_super_vtable),
            ],
        );

        let fn_refs: Vec<(&JsName, &LinkItem, &Func, &Interns)> = fn_entries
            .iter()
            .map(|(n, it, f)| (n, it, f, shared.as_ref()))
            .collect();
        let vt_refs = [
            ((t_poison, Some(trait_debug)), &vt_poison),
            ((t_evil_poison, Some(trait_debug)), &vt_evil_guard),
            ((t_evil_self, Some(trait_debug)), &vt_evil_self),
            ((t_poison, Some(trait_sub)), &vt_supertrait),
        ];
        let solved = compute_addr_free_ref_params_with_vtables(&fn_refs, &vt_refs, &std_crate_ids);

        assert_eq!(
            solved.params.lookup("dyn_ref_fmt", DEEP_PARAM0_SLOT),
            StdOpArgAddrMode::NoAddrNoRet,
            "<&dyn Debug as Debug>::fmt must be NoAddrNoRet on DEEP_PARAM0_SLOT"
        );
        assert_eq!(
            solved.params.lookup("unwrap_failed", 1),
            StdOpArgAddrMode::NoAddrNoRet,
            "unwrap_failed(msg, &dyn Debug) must be NoAddrNoRet on param 1"
        );
        assert_eq!(
            solved
                .unsize_vtables
                .get(&(t_poison, Some(trait_debug)))
                .copied(),
            Some(UNSIZE_VTABLE_DIRECT_BIT | UNSIZE_VTABLE_DEEP_BIT)
        );
        assert_eq!(
            solved
                .unsize_vtables
                .get(&(t_evil_poison, Some(trait_debug)))
                .copied(),
            Some(UNSIZE_VTABLE_DIRECT_BIT),
            "EvilGuard::fmt observing inner ref must NOT earn DEEP_BIT"
        );
        assert_eq!(
            solved
                .unsize_vtables
                .get(&(t_evil_self, Some(trait_debug)))
                .copied(),
            None,
            "EvilSelf::fmt observing &self must NOT earn any vtable bit"
        );
        assert_eq!(
            solved
                .unsize_vtables
                .get(&(t_poison, Some(trait_sub)))
                .copied(),
            None,
            "TraitVPtr supertrait vtable MUST fail closed"
        );
        assert_eq!(
            solved.params.lookup("caller_ok", 0),
            StdOpArgAddrMode::NoAddrNoRet,
            "RwLock::read().unwrap() with address-free PoisonError::fmt must be NoAddrNoRet"
        );
        assert_eq!(
            solved.params.lookup("caller_evil_guard", 0),
            StdOpArgAddrMode::MayObserveOrEscape,
            "RwLock::read().unwrap() with EvilGuard::fmt observing &Lock MUST fail closed"
        );
        assert_eq!(
            solved.params.lookup("caller_evil_self", 0),
            StdOpArgAddrMode::MayObserveOrEscape,
            "unsize to EvilSelf::fmt observing &self MUST fail closed"
        );
        assert_eq!(
            solved.params.lookup("caller_supertrait", 0),
            StdOpArgAddrMode::MayObserveOrEscape,
            "unsize through TraitVPtr supertrait vtable MUST fail closed"
        );
        assert_eq!(
            solved.params.lookup("fake_placeholder", 0),
            StdOpArgAddrMode::MayObserveOrEscape,
            "user-crate fake Placeholder enum MUST fail closed"
        );
    }

    #[test]
    fn raw_single_field_cast_std_ops_offset0_only_and_copy_maps_soundness() {
        use crate::analysis::heap::HeapPlan;
        use mires_object::jir::origin::CallerLocation;
        use mires_object::jir::semantic::{BinaryOp, StandardOperation as S};
        use mires_object::jir::types::{
            AdtKind, AdtMeta, FieldDescriptor, FieldKey, IntWidth, JsFacts, LayoutFacts,
            TransparentField, TypeDescriptor, TypeId, TypeKind,
        };
        use std::num::NonZeroU64;

        // 1. `std_op_addr_free_arg_mode` for newly added BoxDrop / RefCellReplace / RcSameAlloc / guard derefs.
        assert_eq!(
            std_op_addr_free_arg_mode(S::BoxDrop, 0),
            StdOpArgAddrMode::NoAddrNoRet
        );
        assert_eq!(
            std_op_addr_free_arg_mode(S::RefCellReplace, 0),
            StdOpArgAddrMode::NoAddrNoRet
        );
        assert_eq!(
            std_op_addr_free_arg_mode(S::RefCellReplace, 1),
            StdOpArgAddrMode::MayObserveOrEscape
        );
        assert_eq!(
            std_op_addr_free_arg_mode(S::RcSameAlloc, 0),
            StdOpArgAddrMode::NoAddrNoRet
        );
        assert_eq!(
            std_op_addr_free_arg_mode(S::RcSameAlloc, 1),
            StdOpArgAddrMode::NoAddrNoRet
        );
        assert_eq!(
            std_op_addr_free_arg_mode(S::RwLockReadGuardDeref, 0),
            StdOpArgAddrMode::NoAddrMayRet
        );
        assert_eq!(
            std_op_addr_free_arg_mode(S::RefCellRefMutDerefMut, 0),
            StdOpArgAddrMode::NoAddrMayRet
        );

        // 2. `is_addr_free_same_raw_ptr_cast`: single-field scalar peel positive + negative.
        let mut interns = Interns::new();
        let s_align = interns.intern_str("Align4");
        let s_pair = interns.intern_str("Pair");
        let s_mu = interns.intern_str("MaybeUninit");
        let s_load = interns.intern_str("atomic_load_relaxed");
        let s_add = interns.intern_str("atomic_xadd_relaxed");
        let s_read_wrap = interns.intern_str("read_wrap");
        let s_rw_wrap = interns.intern_str("rw_wrap");

        let t_u32 = TypeId(1);
        let t_isize = TypeId(2);
        let t_align4 = TypeId(3);
        let t_pair = TypeId(4);
        let t_mu_align4 = TypeId(5);
        let t_ptr_u32 = TypeId(6);
        let t_ptr_align4 = TypeId(7);
        let t_ptr_pair = TypeId(8);
        let t_ptr_mu_align4 = TypeId(9);

        let sized = |sz: u64, al: u64| LayoutFacts::sized(sz, NonZeroU64::new(al).unwrap());
        let plain_js = |peeled: TypeId, is_indirect: bool| JsFacts {
            int: None,
            is_indirect,
            needs_clone: is_indirect,
            crosses_transparent_union: false,
            transparent: None,
            peeled,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        };
        let mk_int = |id: TypeId, signed: bool| TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Integer {
                signed,
                width: IntWidth::W32,
            },
            layout: sized(4, 4),
            js: JsFacts {
                int: Some(mires_object::jir::types::IntFacts {
                    signed,
                    width: IntWidth::W32,
                }),
                ..plain_js(id, false)
            },
        };
        interns.intern_type(mk_int(t_u32, false));
        interns.intern_type(mk_int(t_isize, true));

        let align_fields = vec![FieldDescriptor {
            key: FieldKey::Index(0),
            ty: t_u32,
            offset: 0,
        }];
        interns.intern_type(TypeDescriptor {
            id: t_align4,
            name: Some(s_align),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: s_align,
                    fields: align_fields.clone(),
                },
                meta: AdtMeta::default(),
            },
            layout: sized(4, 4),
            js: JsFacts {
                fields: align_fields,
                ..plain_js(t_align4, true)
            },
        });
        let pair_fields = vec![
            FieldDescriptor {
                key: FieldKey::Index(0),
                ty: t_u32,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Index(1),
                ty: t_u32,
                offset: 4,
            },
        ];
        interns.intern_type(TypeDescriptor {
            id: t_pair,
            name: Some(s_pair),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 2,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: s_pair,
                    fields: pair_fields.clone(),
                },
                meta: AdtMeta::default(),
            },
            layout: sized(8, 4),
            js: JsFacts {
                fields: pair_fields,
                ..plain_js(t_pair, true)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: t_mu_align4,
            name: Some(s_mu),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 3,
                },
                args: vec![t_align4],
                kind: AdtKind::Union {
                    name: s_mu,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: t_align4,
                        offset: 0,
                    }],
                },
                meta: AdtMeta::default(),
            },
            layout: sized(4, 4),
            js: JsFacts {
                crosses_transparent_union: true,
                transparent: Some(TransparentField {
                    field: 0,
                    ty: t_align4,
                }),
                ..plain_js(t_align4, true)
            },
        });
        for (id, pt) in [
            (t_ptr_u32, t_u32),
            (t_ptr_align4, t_align4),
            (t_ptr_pair, t_pair),
            (t_ptr_mu_align4, t_mu_align4),
        ] {
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::RawPointer {
                    pointee: pt,
                    mutable: true,
                },
                layout: sized(4, 4),
                js: JsFacts {
                    pointer_form: Some(mires_object::jir::types::PointerForm::Slot),
                    ..plain_js(id, false)
                },
            });
        }

        assert!(
            is_addr_free_same_raw_ptr_cast(&interns.types, t_ptr_align4, t_ptr_u32),
            "*mut Align4<u32> -> *mut u32 must be addr-free"
        );
        assert!(
            !is_addr_free_same_raw_ptr_cast(&interns.types, t_ptr_pair, t_ptr_u32),
            "multi-field *mut Pair -> *mut u32 MUST fail closed"
        );
        let _ = t_ptr_mu_align4;

        // 3. Whole-program `offset0_only` parameter analysis: positive (read, rw, transitive wrapper)
        //    and negative (pointer arithmetic / escaping return).
        const O: OriginId = OriginId(0);
        let vdef = |ty: TypeId| ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin: O,
        };
        let mk_fn = |lh: u64,
                     args: Vec<TypeId>,
                     ret: TypeId,
                     vals: Vec<ValueDef>,
                     params: Vec<ValueId>,
                     ops: Vec<Op>,
                     ret_v: Option<ValueId>| Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 2,
                    local_hash: lh,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: args,
                result: ret,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vals),
            blocks: IndexVec::from(vec![RBlock {
                params,
                plain_ops: ops,
                term: RTerm::Return(ret_v),
            }]),
        };

        let f_read = mk_fn(
            1,
            vec![t_ptr_u32],
            t_u32,
            vec![vdef(t_ptr_u32), vdef(t_u32)],
            vec![ValueId(0)],
            vec![Op::value(
                ValueId(1),
                O,
                OpKind::Intrinsic {
                    name: s_load,
                    types: vec![t_u32],
                    fallback: None,
                    args: vec![ValueId(0)],
                    track_caller: CallerLocation::None,
                },
            )],
            Some(ValueId(1)),
        );
        let f_rw = mk_fn(
            2,
            vec![t_ptr_u32, t_u32],
            t_u32,
            vec![vdef(t_ptr_u32), vdef(t_u32), vdef(t_u32)],
            vec![ValueId(0), ValueId(1)],
            vec![Op::value(
                ValueId(2),
                O,
                OpKind::Intrinsic {
                    name: s_add,
                    types: vec![t_u32],
                    fallback: None,
                    args: vec![ValueId(0), ValueId(1)],
                    track_caller: CallerLocation::None,
                },
            )],
            Some(ValueId(2)),
        );
        let f_read_chain = mk_fn(
            3,
            vec![t_ptr_u32],
            t_u32,
            vec![vdef(t_ptr_u32), vdef(t_u32)],
            vec![ValueId(0)],
            vec![Op::value(
                ValueId(1),
                O,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: f_read.item,
                        link_name: s_read_wrap,
                    },
                    args: vec![ValueId(0)],
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::None,
                },
            )],
            Some(ValueId(1)),
        );
        let f_rw_chain = mk_fn(
            4,
            vec![t_ptr_u32, t_u32],
            t_u32,
            vec![vdef(t_ptr_u32), vdef(t_u32), vdef(t_u32)],
            vec![ValueId(0), ValueId(1)],
            vec![Op::value(
                ValueId(2),
                O,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: f_rw.item,
                        link_name: s_rw_wrap,
                    },
                    args: vec![ValueId(0), ValueId(1)],
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::None,
                },
            )],
            Some(ValueId(2)),
        );
        // Negative: pointer arithmetic (`BinaryOp::Offset`) -> MUST fail closed!
        let f_offset = mk_fn(
            5,
            vec![t_ptr_u32, t_isize],
            t_u32,
            vec![vdef(t_ptr_u32), vdef(t_isize), vdef(t_ptr_u32), vdef(t_u32)],
            vec![ValueId(0), ValueId(1)],
            vec![
                Op::value(
                    ValueId(2),
                    O,
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: ValueId(0),
                        r: ValueId(1),
                        ty: t_ptr_u32,
                    },
                ),
                Op::value(ValueId(3), O, OpKind::Deref(ValueId(2))),
            ],
            Some(ValueId(3)),
        );
        // Negative: returns pointer -> MUST fail closed!
        let f_escape = mk_fn(
            6,
            vec![t_ptr_u32],
            t_ptr_u32,
            vec![vdef(t_ptr_u32)],
            vec![ValueId(0)],
            Vec::new(),
            Some(ValueId(0)),
        );

        let mk_item = |name: &str| LinkItem {
            name: JsName::from(name),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: String::new(),
            crate_name: "core".to_owned(),
            synthesized: None,
            map: Default::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        };
        let names = [
            (JsName::from("read_wrap"), &f_read),
            (JsName::from("rw_wrap"), &f_rw),
            (JsName::from("read_chain"), &f_read_chain),
            (JsName::from("rw_chain"), &f_rw_chain),
            (JsName::from("bad_offset"), &f_offset),
            (JsName::from("bad_escape"), &f_escape),
        ];
        let summaries: Vec<(JsName, Vec<Offset0ParamSummary>)> = names
            .iter()
            .map(|(n, f)| {
                let li = mk_item(n.as_str());
                (
                    n.clone(),
                    extract_func_offset0_only_param_summaries(&li, f, &interns),
                )
            })
            .collect();
        let (off0_read, off0_rw) = solve_offset0_only_params_from_summaries(
            summaries.iter().map(|(n, ps)| (n, ps.as_slice())),
        );
        assert_eq!(off0_read.get("read_wrap").copied(), Some(1));
        assert_eq!(off0_rw.get("read_wrap").copied(), Some(1));
        assert_eq!(off0_read.get("read_chain").copied(), Some(1));
        assert_eq!(off0_rw.get("read_chain").copied(), Some(1));
        assert_eq!(off0_read.get("rw_wrap"), None, "atomic_xadd writes");
        assert_eq!(off0_rw.get("rw_wrap").copied(), Some(1));
        assert_eq!(off0_read.get("rw_chain"), None, "rw_chain writes");
        assert_eq!(off0_rw.get("rw_chain").copied(), Some(1));
        assert_eq!(
            off0_rw.get("bad_offset"),
            None,
            "pointer offset MUST fail closed"
        );
        assert_eq!(
            off0_rw.get("bad_escape"),
            None,
            "escaping pointer MUST fail closed"
        );

        // 4. `HeapPlan::copy_addr_free_maps_from` must copy `unsize_vtables`, `offset0_only_*`,
        //    and `std_crate_ids` (ThinLTO Stage-2 soundness).
        let mut src = HeapPlan::default();
        src.addr_free_ref_params
            .unsize_vtables
            .insert((t_align4, None), UNSIZE_VTABLE_DIRECT_BIT);
        src.addr_free_ref_params.offset0_only_read = off0_read;
        src.addr_free_ref_params.offset0_only_rw = off0_rw;
        src.addr_free_ref_params.std_crate_ids.insert(777);

        let mut dst = HeapPlan::default();
        dst.copy_addr_free_maps_from(&src);
        assert_eq!(
            dst.addr_free_ref_params
                .unsize_vtables
                .get(&(t_align4, None))
                .copied(),
            Some(UNSIZE_VTABLE_DIRECT_BIT)
        );
        assert_eq!(
            dst.addr_free_ref_params
                .lookup_offset0_only("read_chain", 0),
            Some(false)
        );
        assert_eq!(
            dst.addr_free_ref_params.lookup_offset0_only("rw_chain", 0),
            Some(true)
        );
        assert!(dst.addr_free_ref_params.std_crate_ids().contains(&777));
    }
}
