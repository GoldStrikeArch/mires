//! Exhaustive single-source `StandardOperation` and `HostIntrinsic` address-observation dispatch
//! tables.

use mires_marker_abi::host::{HostIntrinsic, MapIntrinsic};
use mires_object::jir::semantic::StandardOperation;
use mires_object::jir::types::{TypeId, TypeKind, TypeTable};

use crate::analysis::reach::InterceptedOpPolicy;

use super::StdOpArgAddrMode;

/// Whether `op` can be intercepted at call sites under any `InterceptedOpPolicy` configuration
/// with semantics that diverge from its JIR body for address-observation purposes.
///
/// `FormatArgumentNewDisplay` / `FormatArgumentNewLowerHex` / `FormatArgumentNewUpperHex` are
/// excluded because when intercepted (`Carrier != Baseline` under `fmt_kernel`), they format
/// `arg 0` by value without observing `_boxes`/`$bo` or returning the reference (`NoAddrNoRet`),
/// whereas when left on `Carrier::Baseline` they execute their monomorphized `core::fmt::rt` JIR
/// body (`ArgumentType::Placeholder { value, formatter }`). Analyzing their JIR body therefore
/// yields a summary that is conservatively sound under both `fmt_kernel` and baseline lowering.
pub(crate) const fn is_ever_intercepted_std_op(op: StandardOperation) -> bool {
    if matches!(
        op,
        StandardOperation::FormatArgumentNewDisplay
            | StandardOperation::FormatArgumentNewLowerHex
            | StandardOperation::FormatArgumentNewUpperHex
    ) {
        return false;
    }
    InterceptedOpPolicy::all_intercepted().is_intercepted_call_site(op)
}

/// Whether `op` is a global-allocator `Rc`/`Arc`/`RefCell`/`Mutex`/`RwLock` op that may be
/// lowered via `rc_cell` promotion or stdlib MIR whose address-observation contract is governed
/// by the audited [`std_op_addr_free_arg_mode`] / [`std_op_deep_param0_addr_mode`] tables.
pub(super) const fn is_rc_cell_std_op(op: StandardOperation) -> bool {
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
            | S::RcStrongCount
            | S::RcGetMut
            | S::RcMakeMut
            | S::RcTryUnwrap
            | S::RcSameAlloc
            | S::RcPtrEq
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
        | S::VecInsert
        | S::VecSplitOff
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
        | S::SliceSwap
        | S::SliceCopyFromSlice => {
            if arg_idx == 0 {
                M::NoAddrNoRet
            } else {
                M::MayObserveOrEscape
            }
        }

        // Appends one `Vec` into another without observing the `Vec` header addresses.
        // (`Cell::swap` and `mem::swap(&mut Vec, &mut Vec)` fall back to stdlib `ptr::swap` /
        // `ub_checks::maybe_is_nonoverlapping` whenever not intercepted—including in `dev` mode—
        // which compares the byte addresses of both arguments, so they must remain `MayObserveOrEscape`.)
        S::VecAppend => {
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
        | S::StringFmtWriteFmt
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
        // guarantees ZST `Global` allocator), plus universal `NativeRc*`/`NativeWeak*` receiver
        // hooks: read the inner `NonNull`/cell handle without observing the outer `&Rc`/`&mut Rc`/
        // `&Weak`/`&mut Weak` slot address and never return a reference into the outer handle slot.
        // `std_op_deep_param0_addr_mode` stays fail-closed for `RefToWrappedAgg`.
        S::RcClone
        | S::RcDeref
        | S::RcDrop
        | S::NativeRcClone
        | S::NativeRcDeref
        | S::NativeRcDrop
        | S::NativeRcStrongCount
        | S::NativeRcWeakCount
        | S::NativeRcDowngrade
        | S::NativeRcGetMutUnchecked
        | S::NativeRcIsUnique
        | S::NativeRcFromStr
        | S::NativeWeakClone
        | S::NativeWeakDrop
        | S::NativeWeakUpgrade
        | S::NativeWeakStrongCount
        | S::NativeWeakWeakCount => {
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
        | S::SliceSort
        | S::SliceSortCmp
        | S::SliceReverse
        | S::RcNew
        | S::RcFromVec
        | S::RcFromSliceCopy
        | S::RcFromBox
        | S::RcFromStr
        | S::RcFromString
        | S::RcStrongCount
        | S::RcGetMut
        | S::RcMakeMut
        | S::RcTryUnwrap
        | S::RefCellNew
        | S::RefCellIntoInner
        | S::MutexNew
        | S::MutexIntoInner
        | S::RwLockNew
        | S::RwLockIntoInner
        | S::TypeIdEq
        | S::TypeIdPartialEq
        | S::TypeIdPartialNe
        | S::PanicHasCustomHook
        | S::PanicHookInstall
        | S::SliceRevSwap
        | S::SliceAlignTo
        | S::SliceCmp
        | S::PtrSwapNonOverlapping
        | S::PartialOrdLt
        | S::ZipNew
        | S::CellSwap
        | S::VecMemSwap
        | S::ManagedDealloc
        | S::DropInPlace
        | S::NoAllocShimMarker
        | S::NativeRcNew
        | S::NativeRcDetachWeak
        | S::NativeRcTryTake
        | S::NativeRcFromVec
        | S::NativeRcFromSliceCopy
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
        | S::NativeWeakAsPtr
        | S::NativeWeakIntoRaw
        | S::NativeWeakFromRaw => M::MayObserveOrEscape,
        S::BoxDrop | S::RefCellReplace => {
            if arg_idx == 0 {
                M::NoAddrNoRet
            } else {
                M::MayObserveOrEscape
            }
        }
        S::RcSameAlloc | S::RcPtrEq | S::NativeWeakPtrEq => {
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

/// Exhaustive single-source address-observation table for [`HostIntrinsic`] arguments.
///
/// Only host markers whose lowered JS/runtime implementation is guaranteed never to read
/// `_boxes` or `$bo`/`$ps`/`$f`/`$es` on `arg_idx` (and never to store or return `arg_idx`)
/// return `NoAddrNoRet`. Every other host intrinsic fails closed to `MayObserveOrEscape`.
pub(crate) const fn host_intrinsic_addr_free_arg_mode(
    intrinsic: HostIntrinsic,
    arg_idx: usize,
) -> StdOpArgAddrMode {
    use HostIntrinsic as H;
    use MapIntrinsic as Map;
    use StdOpArgAddrMode as M;
    match intrinsic {
        // `mires.map.*` host JavaScript `Map` collection markers (`lower/js/host.rs::map_marker`).
        // - `arg 0` (`RawMap` handle): never observes `_boxes`/`$bo`/`$ps`/`$f`/`$es` or returns
        //   `arg 0` itself.
        // - `arg 1` (`key: &Q` for `Has`/`Del`/`TryGet`/`TryGetMut`/`Set`): `map_key_class`
        //   enforces `Q` is `bool | char | Integer | str`, and `map_marker` always unboxes `key`
        //   (`bytes_to_str` or `slot.$b[slot.$o]`) into a detached JS primitive before touching
        //   the `Map`, never observing pointer address metadata or storing the `&Q` slot itself.
        // - `arg 2` (`value: V` on `Set`): stored directly into the `Map` -> fails closed.
        H::Map(Map::New) => M::MayObserveOrEscape,
        H::Map(Map::Len | Map::Clear | Map::Keys | Map::Values) => {
            if arg_idx == 0 {
                M::NoAddrNoRet
            } else {
                M::MayObserveOrEscape
            }
        }
        H::Map(Map::Has | Map::Del | Map::TryGet | Map::TryGetMut | Map::Set) => {
            if arg_idx <= 1 {
                M::NoAddrNoRet
            } else {
                M::MayObserveOrEscape
            }
        }

        // Pure unary JS type/value predicates returning `bool`: inspect value/typeof only,
        // never read `_boxes`/`$bo`/`$ps`/`$f`/`$es`, and never escape or return `arg 0`.
        H::IsUndefined
        | H::IsNull
        | H::Truthy
        | H::IsBoolean
        | H::IsNumber
        | H::IsBigInt
        | H::IsString
        | H::IsFunction
        | H::IsObject
        | H::IsError
        | H::IsInteger => {
            if arg_idx == 0 {
                M::NoAddrNoRet
            } else {
                M::MayObserveOrEscape
            }
        }

        // Byte-slice host crossings (`runtime/shim/09_host_async.js`): copy bytes / read
        // `Uint8Array` internal length only; never read `_boxes`/`$bo`/`$ps`/`$f`/`$es` or
        // retain/return the slice pointer.
        H::Uint8ArrayFromBytes | H::Uint8ArrayLength => {
            if arg_idx == 0 {
                M::NoAddrNoRet
            } else {
                M::MayObserveOrEscape
            }
        }
        H::Uint8ArrayIntoBytes => {
            if arg_idx <= 1 {
                M::NoAddrNoRet
            } else {
                M::MayObserveOrEscape
            }
        }

        // Everything else fails closed: identity checks (`StrictEq`), dynamic host ops
        // (`Invoke`/`Construct`/`Try`/`Add`/`BigIntRange`/`Erase`/`Read`/`BadRead`/`Throw`/
        // `Abort`), structural builders/accessors (`ObjLit`/`ArrLit`/`Slot*`/`Prop*`/`VecArr`),
        // callbacks/async drivers, `HostBox`/`Raw*`/`Opaque*` carriers, and module ops.
        H::Undefined
        | H::Null
        | H::StrictEq
        | H::SameCaptureIdentity
        | H::Add
        | H::BigIntRange
        | H::Erase
        | H::Read
        | H::BadRead
        | H::Invoke
        | H::Construct
        | H::Try
        | H::Throw
        | H::Abort
        | H::ObjLit
        | H::ArrLit
        | H::SlotGet
        | H::SlotSet
        | H::PropGet
        | H::PropSet
        | H::VecArr
        | H::Callback0
        | H::Callback1
        | H::Callback2
        | H::Callback3
        | H::Callback4
        | H::CallbackMut
        | H::CallbackOnce
        | H::CallbackDisposable
        | H::CallbackScoped
        | H::CallbackScopedMut
        | H::CallbackScopedOnce
        | H::Settled
        | H::Task
        | H::Spawn
        | H::FuturePromise
        | H::BoxNew
        | H::BoxRef
        | H::BoxMut
        | H::BoxVal
        | H::BoxTake
        | H::BoxDrop
        | H::BoxAlive
        | H::RawToJs
        | H::RawFromJs
        | H::OpaqueToJs
        | H::OpaqueFromJs
        | H::Init
        | H::Once
        | H::ImportChunk
        | H::NoMemo => M::MayObserveOrEscape,
    }
}

/// Whether `ty` is value-copied into a detached JS primitive (`boolean`, `number`, `bigint`, or
/// `string`) by `lower/js/host.rs::host_argument` without ever reading `_boxes`/`$bo`/`$ps`/`$f`/
/// `$es` or retaining/returning a Rust pointer or slice carrier.
///
/// Includes `bool | char | Integer | Float` and immutable `&str` (both non-fat `HostUtf16`/`Bytes`
/// and fat-slice `fstr_out` decode to a detached JS `string` primitive without observing pointer
/// identity). Fails closed on `&mut str`, `&T` for non-`str` `T`, raw pointers, and aggregates.
pub(crate) fn is_value_copied_host_arg_ty(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    match table.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Bool | TypeKind::Char | TypeKind::Integer { .. } | TypeKind::Float(_)) => {
            true
        }
        Some(TypeKind::Reference {
            pointee,
            mutable: false,
        }) => matches!(
            table.get(table.peeled(*pointee)).map(|d| &d.kind),
            Some(TypeKind::Str)
        ),
        Some(
            TypeKind::Reference { mutable: true, .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Tuple(_)
            | TypeKind::Array { .. }
            | TypeKind::Slice(_)
            | TypeKind::Adt { .. }
            | TypeKind::Pattern(_)
            | TypeKind::Opaque
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Closure { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Foreign(_),
        )
        | None => false,
    }
}

/// Whether `intrinsic` passes `arg_idx` through `lower/js/host.rs::host_argument` (converting
/// `bool | char | Integer | Float | &str` into a detached JS primitive), rather than passing raw
/// Rust carrier objects verbatim (`RawToJs`, `OpaqueToJs`, `BoxNew`, `VecArr`, callbacks).
const fn host_intrinsic_value_copies_arg(intrinsic: HostIntrinsic, arg_idx: usize) -> bool {
    use HostIntrinsic as H;
    match intrinsic {
        H::Erase | H::Throw => arg_idx == 0,
        H::StrictEq | H::Add | H::PropGet | H::SlotGet | H::Construct => arg_idx <= 1,
        H::BigIntRange | H::PropSet | H::SlotSet | H::Invoke => arg_idx <= 2,
        H::ObjLit | H::ArrLit => true,
        H::Map(_)
        | H::Undefined
        | H::Null
        | H::IsUndefined
        | H::IsNull
        | H::Truthy
        | H::IsBoolean
        | H::IsNumber
        | H::IsBigInt
        | H::IsString
        | H::IsFunction
        | H::IsObject
        | H::IsError
        | H::IsInteger
        | H::Read
        | H::BadRead
        | H::Try
        | H::Abort
        | H::Uint8ArrayFromBytes
        | H::Uint8ArrayLength
        | H::Uint8ArrayIntoBytes
        | H::VecArr
        | H::Callback0
        | H::Callback1
        | H::Callback2
        | H::Callback3
        | H::Callback4
        | H::CallbackMut
        | H::CallbackOnce
        | H::CallbackDisposable
        | H::CallbackScoped
        | H::CallbackScopedMut
        | H::CallbackScopedOnce
        | H::Settled
        | H::Task
        | H::Spawn
        | H::FuturePromise
        | H::BoxNew
        | H::BoxRef
        | H::BoxMut
        | H::BoxVal
        | H::BoxTake
        | H::BoxDrop
        | H::BoxAlive
        | H::RawToJs
        | H::RawFromJs
        | H::OpaqueToJs
        | H::OpaqueFromJs
        | H::Init
        | H::Once
        | H::ImportChunk
        | H::NoMemo
        | H::SameCaptureIdentity => false,
    }
}

/// Type-aware extension of [`host_intrinsic_addr_free_arg_mode`]: admits value-copied host
/// arguments (`bool | char | Integer | Float | &str`) to [`HostIntrinsic::Erase`] and other
/// `host_argument`-marshaled host intrinsics as [`StdOpArgAddrMode::NoAddrNoRet`], while failing
/// closed on raw/opaque carriers and non-`str` pointer/reference arguments.
pub(crate) fn host_intrinsic_addr_free_arg_mode_for_ty(
    table: &TypeTable,
    intrinsic: HostIntrinsic,
    arg_idx: usize,
    arg_ty: Option<TypeId>,
) -> StdOpArgAddrMode {
    let base = host_intrinsic_addr_free_arg_mode(intrinsic, arg_idx);
    if base != StdOpArgAddrMode::MayObserveOrEscape {
        return base;
    }
    if host_intrinsic_value_copies_arg(intrinsic, arg_idx)
        && arg_ty.is_some_and(|ty| is_value_copied_host_arg_ty(table, ty))
    {
        return StdOpArgAddrMode::NoAddrNoRet;
    }
    StdOpArgAddrMode::MayObserveOrEscape
}
