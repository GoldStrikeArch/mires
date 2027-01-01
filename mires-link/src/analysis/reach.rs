//! Shared whole-program reachability BFS utilities and canonical intercepted-op policy.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use mires_jsast::jsast;
use mires_object::jir::semantic::{BodySemantic, StandardOperation};

use crate::analysis::heap::HeapPlan;
use crate::item::{JsName, LinkItem};
use crate::plan::native_types::NativeBody;

/// Canonical interception family for every [`StandardOperation`] variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OpInterception {
    /// Unconditional host-delegated float parser body replacement (`<f64/f32 as FromStr>::from_str`).
    HostDelegatedFloatParse,
    /// Tier-A typed-heap `Global` allocator hooks (`TypedAlloc`, `TypedRealloc`, `TypedDealloc`,
    /// `BoxNew`, `TypedDeallocRaw`).
    TypedHeapHook,
    /// Tier-A unregistered `Rc<[T]>` / `Arc<[T]>` slice-allocation hooks (`RcAllocSlice`,
    /// `ArcAllocSlice`), disabled whenever `retype_rc` (`Rc::from_raw` / `Arc::from_raw`) is
    /// reachable so contiguous `[hdr, ...]` heap blocks preserve header recovery.
    RcAllocSliceHook,
    /// Universal native `{ s, cap }` `String` hooks (`mires_str_*`).
    NativeStringHook,
    /// High-level `String` / `str` operations lowered at call sites only when `native_string` is
    /// active, whose Rust bodies are not dead hook items themselves.
    NativeStringCallSite,
    /// Universal flat `Vec<T, Global>` hooks (`mires_vec_*`).
    NativeVecHook,
    /// High-level `Vec` operations lowered at call sites when `native_vec` is active.
    NativeVecCallSite,
    /// Universal GC-native `Rc<T, Global>` / `Arc<T, Global>` / `Weak<T, Global>` hooks
    /// (`mires_rc_*` / `mires_arc_*` / `mires_weak_*`).
    NativeRcHook,
    /// `core::str` fast comparison/search hooks (`Bstr*`).
    FastStrHook,
    StrCallSite,
    /// Native `BTreeMap` and iterator operations (`BTreeMap*`).
    BTreeMapOp,
    /// Format-kernel machinery (`FormatArgs*`, `FormatArgument*`, `StringFmtWriteFmt`).
    FormatMachinery,
    /// Unconditionally intercepted slice sort (`SliceSort`, `SliceSortCmp`).
    SliceSort,
    /// Default-allocator `Box<T>` drop glue (`BoxDrop`).
    BoxDrop,
    /// Whole-type `Rc`/`Arc` (`rcfree`) and `RefCell`/`Ref`/`RefMut` (`cell_form`) operations.
    RcCellOp,
    /// Ordinary standard-library operations not intercepted by any policy mode.
    Ordinary,
}

/// Single canonical whole-program policy answering every "is this [`StandardOperation`]
/// intercepted / host-delegated / skipped in reachability / dead?" query across `mires-link`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct InterceptedOpPolicy {
    bits: u8,
}

impl InterceptedOpPolicy {
    pub(crate) const TYPED_HEAP: u8 = 1 << 0;
    pub(crate) const RC_ALLOC_SLICE: u8 = 1 << 1;
    pub(crate) const NATIVE_STRING: u8 = 1 << 2;
    pub(crate) const NATIVE_VEC: u8 = 1 << 3;
    pub(crate) const FAT_STR: u8 = 1 << 4;
    pub(crate) const SKIP_FAST_STR_HOOKS: u8 = 1 << 5;
    pub(crate) const NATIVE_RC: u8 = 1 << 6;
    pub(crate) const ALL_VECS_NATIVE: u8 = 1 << 7;

    /// Pre-heap baseline policy: all Tier-A native heap/string/vec/rc hooks disabled, `fat_str = false`.
    pub(crate) const fn baseline() -> Self {
        Self { bits: 0 }
    }

    /// Maximal interception policy: all Tier-A hooks enabled, `fat_str = false`.
    pub(crate) const fn all_intercepted() -> Self {
        Self {
            bits: Self::TYPED_HEAP
                | Self::RC_ALLOC_SLICE
                | Self::NATIVE_STRING
                | Self::NATIVE_VEC
                | Self::NATIVE_RC
                | Self::SKIP_FAST_STR_HOOKS
                | Self::ALL_VECS_NATIVE,
        }
    }

    #[inline]
    const fn has(self, mask: u8) -> bool {
        (self.bits & mask) != 0
    }

    #[inline]
    pub(crate) const fn with_flag(mut self, mask: u8, enabled: bool) -> Self {
        if enabled {
            self.bits |= mask;
        } else {
            self.bits &= !mask;
        }
        self
    }

    #[inline]
    pub(crate) const fn typed_heap(self) -> bool {
        self.has(Self::TYPED_HEAP)
    }

    #[inline]
    pub(crate) const fn rc_alloc_slice(self) -> bool {
        self.has(Self::RC_ALLOC_SLICE)
    }

    #[inline]
    pub(crate) const fn native_string(self) -> bool {
        self.has(Self::NATIVE_STRING)
    }

    #[inline]
    pub(crate) const fn native_vec(self) -> bool {
        self.has(Self::NATIVE_VEC)
    }

    /// True iff `native_vec` is enabled AND zero `Vec<T, Global>` types were per-type disqualified.
    #[inline]
    pub(crate) const fn all_global_vecs_are_native(self) -> bool {
        self.has(Self::ALL_VECS_NATIVE)
    }

    #[inline]
    pub(crate) const fn native_rc(self) -> bool {
        self.has(Self::NATIVE_RC)
    }

    #[inline]
    pub(crate) const fn fat_str(self) -> bool {
        self.has(Self::FAT_STR)
    }

    #[inline]
    pub(crate) const fn skip_fast_str_hooks(self) -> bool {
        self.has(Self::SKIP_FAST_STR_HOOKS)
    }

    /// Policy derived from a computed [`HeapPlan`] and active `fat_str` mode.
    pub(crate) fn from_heap(heap: &HeapPlan, fat_str: bool) -> Self {
        let typed_heap = heap.typed_heap_enabled();
        Self::baseline()
            .with_flag(Self::TYPED_HEAP, typed_heap)
            .with_flag(Self::RC_ALLOC_SLICE, heap.rc_alloc_slice_enabled())
            .with_flag(Self::NATIVE_STRING, heap.native_string_enabled())
            .with_flag(Self::NATIVE_VEC, heap.native_vec_enabled())
            .with_flag(Self::NATIVE_RC, heap.native_rc_enabled())
            .with_flag(Self::FAT_STR, fat_str)
            .with_flag(Self::SKIP_FAST_STR_HOOKS, typed_heap && !fat_str)
            .with_flag(Self::ALL_VECS_NATIVE, heap.all_global_vecs_are_native())
    }

    /// Returns a copy with `typed_heap` and `rc_alloc_slice` set to `enabled`, keeping
    /// `skip_fast_str_hooks` consistent (`enabled && !self.fat_str()`, matching [`Self::from_heap`]).
    pub(crate) const fn with_typed_heap(self, enabled: bool) -> Self {
        let skip_fast = enabled && !self.fat_str();
        self.with_flag(Self::TYPED_HEAP, enabled)
            .with_flag(Self::RC_ALLOC_SLICE, enabled)
            .with_flag(Self::SKIP_FAST_STR_HOOKS, skip_fast)
    }

    /// Returns a copy with `skip_fast_str_hooks` set to `enabled`.
    pub(crate) const fn with_skip_fast_str_hooks(self, enabled: bool) -> Self {
        self.with_flag(Self::SKIP_FAST_STR_HOOKS, enabled)
    }

    /// Returns a copy with `fat_str` set to `enabled`.
    #[cfg(test)]
    pub(crate) const fn with_fat_str(self, enabled: bool) -> Self {
        self.with_flag(Self::FAT_STR, enabled)
    }

    /// Single exhaustive classification table for every [`StandardOperation`] variant.
    #[expect(
        clippy::too_many_lines,
        reason = "single exhaustive classification table over all StandardOperation variants"
    )]
    const fn classify(op: StandardOperation) -> OpInterception {
        use StandardOperation as S;
        match op {
            S::F64FromStr | S::F32FromStr => OpInterception::HostDelegatedFloatParse,

            S::TypedAlloc | S::TypedRealloc | S::TypedDealloc | S::BoxNew | S::TypedDeallocRaw => {
                OpInterception::TypedHeapHook
            }

            S::RcAllocSlice | S::ArcAllocSlice => OpInterception::RcAllocSliceHook,

            S::NativeStrNew
            | S::NativeStrWithCapacity
            | S::NativeStrFromStr
            | S::NativeStrAsStr
            | S::NativeStrLen
            | S::NativeStrCapacity
            | S::NativeStrPushStr
            | S::NativeStrPush
            | S::NativeStrClear
            | S::NativeStrTruncate
            | S::NativeStrPop
            | S::NativeStrReserve
            | S::NativeStrShrinkTo
            | S::NativeStrFromVec
            | S::NativeStrIntoBytes
            | S::NativeStrReplaceSlice
            | S::NativeStrExtendWithin
            | S::NativeStrCloneFrom
            | S::NativeStrToAsciiLowercase
            | S::NativeStrToAsciiUppercase
            | S::NativeStrRepeat => OpInterception::NativeStringHook,

            S::StringAsStr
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
            | S::StrReplace
            | S::StrReplacen
            | S::StrChars
            | S::CharsNext
            | S::CharsNextBack
            | S::CharsCount
            | S::CharsAsStr
            | S::CharsSizeHint => OpInterception::NativeStringCallSite,

            S::NativeVecNew
            | S::NativeVecWithCapacity
            | S::NativeVecFromElemZeroed
            | S::NativeVecFromArray
            | S::NativeVecFromRawParts
            | S::NativeVecCapacity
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
            | S::NativeVecIntoBoxedSlice => OpInterception::NativeVecHook,

            S::VecAsSlice
            | S::VecResize
            | S::VecClear
            | S::VecTruncate
            | S::VecRemove
            | S::VecSwapRemove
            | S::VecInsert
            | S::VecSplitOff
            | S::VecExtendFromSlice
            | S::VecAppend
            | S::VecClone
            | S::SliceToVec => OpInterception::NativeVecCallSite,

            S::BstrEq
            | S::BstrCmp
            | S::BstrStartsWith
            | S::BstrEndsWith
            | S::BstrContains
            | S::BstrFindChar
            | S::BstrRfindChar
            | S::BstrFindStr
            | S::BstrRfindStr => OpInterception::FastStrHook,

            S::StrLen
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
            | S::StrByteAt
            | S::StrSliceUnchecked
            | S::StrEqIgnoreAsciiCase
            | S::StrTrimAscii
            | S::StrTrimAsciiStart
            | S::StrTrimAsciiEnd
            | S::StrSplitOnce
            | S::StrRsplitOnce
            | S::SliceContainsU8
            | S::SliceStartsWithU8
            | S::SliceEndsWithU8 => OpInterception::StrCallSite,

            S::BTreeMapNew
            | S::BTreeMapLen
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
            | S::BTreeMapIterDefault
            | S::BTreeMapKeysNext
            | S::BTreeMapKeysNextBack
            | S::BTreeMapKeysSizeHint
            | S::BTreeMapKeysLen
            | S::BTreeMapKeysClone
            | S::BTreeMapKeysDefault
            | S::BTreeMapValuesNext
            | S::BTreeMapValuesNextBack
            | S::BTreeMapValuesSizeHint
            | S::BTreeMapValuesLen
            | S::BTreeMapValuesClone
            | S::BTreeMapValuesDefault
            | S::BTreeMapIntoIterNext
            | S::BTreeMapIntoIterNextBack
            | S::BTreeMapIntoIterSizeHint
            | S::BTreeMapIntoIterLen
            | S::BTreeMapIntoIterDrop
            | S::BTreeMapIntoIterDefault => OpInterception::BTreeMapOp,

            S::FormatArgsNew
            | S::FormatArgumentNewDisplay
            | S::FormatArgumentNewLowerHex
            | S::FormatArgumentNewUpperHex
            | S::FormatArgsToString
            | S::StringFmtWriteFmt => OpInterception::FormatMachinery,

            S::SliceSort | S::SliceSortCmp => OpInterception::SliceSort,

            S::BoxDrop => OpInterception::BoxDrop,

            S::VecNew
            | S::VecWithCapacity
            | S::VecLen
            | S::VecCapacity
            | S::VecPush
            | S::VecReserve
            | S::VecAsMutSlice
            | S::VecPop
            | S::VecIsEmpty
            | S::VecIndex
            | S::VecIndexMut
            | S::VecDrop
            | S::VecPushMut
            | S::VecReserveExact
            | S::VecShrinkToFit
            | S::VecFromElem
            | S::VecRangeIndex
            | S::VecRangeIndexMut
            | S::VecFromBoxArray
            | S::VecIter
            | S::VecIterMut
            | S::VecReplace
            | S::VecMemSwap
            | S::StringNew
            | S::StringWithCapacity
            | S::StringLen
            | S::StringCapacity
            | S::StringPush
            | S::StringPushStr
            | S::StringClear
            | S::StringDrop
            | S::SliceSwap
            | S::StringFmtWriteStr
            | S::StringFmtWriteChar
            | S::F64SpecToString
            | S::IntToString
            | S::BoolToString
            | S::CharToString
            | S::TypeIdEq
            | S::TypeIdPartialEq
            | S::TypeIdPartialNe
            | S::VecExtendFromVec
            | S::SliceReverse
            | S::SliceStartsWithU16
            | S::SliceEndsWithU16
            | S::SliceEqU16
            | S::SliceCmpU16
            | S::PanicHasCustomHook
            | S::PanicHookInstall
            | S::SliceRevSwap
            | S::SliceAlignTo
            | S::SliceCmp
            | S::PtrSwapNonOverlapping
            | S::CellSwap
            | S::SliceCopyFromSlice
            | S::PartialOrdLt
            | S::ZipNew
            | S::ManagedDealloc
            | S::DropInPlace
            | S::NoAllocShimMarker => OpInterception::Ordinary,

            S::NativeRcNew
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
            | S::NativeWeakFromRaw => OpInterception::NativeRcHook,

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
            | S::RcPtrEq
            | S::RcStrongCount
            | S::RcGetMut
            | S::RcMakeMut
            | S::RcTryUnwrap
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
            | S::RwLockWriteGuardDerefMut => OpInterception::RcCellOp,
        }
    }

    /// Whether `op` is unconditionally replaced whole by a pure host-delegated body with no
    /// outgoing Rust calls or byte views (`lower/semantic_ops/num.rs`).
    pub(crate) const fn is_host_delegated(op: StandardOperation) -> bool {
        matches!(Self::classify(op), OpInterception::HostDelegatedFloatParse)
    }

    /// Whether calls to `op` are unconditionally intercepted at call sites (excluding `SliceSort`,
    /// whose closure capture parameter `abi_flat` intentionally flattens). Used by `abi_flat`'s
    /// call-site scan so ops tagged only on `CallSemantic` (such as backend `str_op` /
    /// `SliceStartsWithU8`) are never flattened away from call-site lowering.
    pub(crate) const fn is_unconditionally_intercepted_call_site(op: StandardOperation) -> bool {
        matches!(
            Self::classify(op),
            OpInterception::HostDelegatedFloatParse
                | OpInterception::StrCallSite
                | OpInterception::BTreeMapOp
                | OpInterception::FormatMachinery
                | OpInterception::BoxDrop
        )
    }

    /// Whether calls to `op` are intercepted at call sites or replaced by a special lowering
    /// under this policy (used by flat-ABI planning to keep sentinel returns off intercepted ops).
    pub(crate) const fn is_intercepted_call_site(&self, op: StandardOperation) -> bool {
        match Self::classify(op) {
            OpInterception::HostDelegatedFloatParse
            | OpInterception::StrCallSite
            | OpInterception::BTreeMapOp
            | OpInterception::FormatMachinery
            | OpInterception::SliceSort
            | OpInterception::BoxDrop => true,
            OpInterception::TypedHeapHook => self.typed_heap(),
            OpInterception::RcAllocSliceHook => self.rc_alloc_slice(),
            OpInterception::NativeStringHook | OpInterception::NativeStringCallSite => {
                self.native_string()
            }
            OpInterception::NativeVecHook | OpInterception::NativeVecCallSite => self.native_vec(),
            OpInterception::NativeRcHook => self.native_rc(),
            OpInterception::FastStrHook => !self.fat_str(),
            OpInterception::RcCellOp | OpInterception::Ordinary => false,
        }
    }

    /// Whether reachability analysis skips expanding `op`'s Rust fallback body (and skips
    /// following call edges tagged with `op`) under this policy.
    pub(crate) const fn skips_hook_in_reachability(&self, op: StandardOperation) -> bool {
        match Self::classify(op) {
            OpInterception::HostDelegatedFloatParse => true,
            OpInterception::TypedHeapHook => self.typed_heap(),
            OpInterception::RcAllocSliceHook => self.rc_alloc_slice(),
            OpInterception::NativeStringHook => self.native_string(),
            OpInterception::NativeVecHook => self.native_vec(),
            OpInterception::NativeRcHook => self.native_rc(),
            OpInterception::FastStrHook => self.skip_fast_str_hooks(),
            OpInterception::NativeStringCallSite
            | OpInterception::NativeVecCallSite
            | OpInterception::StrCallSite
            | OpInterception::BTreeMapOp
            | OpInterception::FormatMachinery
            | OpInterception::SliceSort
            | OpInterception::BoxDrop
            | OpInterception::RcCellOp
            | OpInterception::Ordinary => false,
        }
    }

    /// Whether `op` is a dead Tier-A fallback hook item that will never execute under this policy
    /// (discarded by reachability filters and native-container audits).
    pub(crate) const fn is_dead_hook_item(&self, op: StandardOperation) -> bool {
        match Self::classify(op) {
            OpInterception::TypedHeapHook => self.typed_heap(),
            OpInterception::RcAllocSliceHook => self.rc_alloc_slice(),
            OpInterception::NativeStringHook => self.native_string(),
            OpInterception::NativeVecHook => self.native_vec(),
            OpInterception::NativeRcHook => self.native_rc(),
            OpInterception::HostDelegatedFloatParse
            | OpInterception::NativeStringCallSite
            | OpInterception::NativeVecCallSite
            | OpInterception::FastStrHook
            | OpInterception::StrCallSite
            | OpInterception::BTreeMapOp
            | OpInterception::FormatMachinery
            | OpInterception::SliceSort
            | OpInterception::BoxDrop
            | OpInterception::RcCellOp
            | OpInterception::Ordinary => false,
        }
    }

    /// Whether `op` is an intercepted universal `Vec<T, Global>` hook body under this policy.
    pub(crate) const fn is_intercepted_native_vec(&self, op: StandardOperation) -> bool {
        self.native_vec() && matches!(Self::classify(op), OpInterception::NativeVecHook)
    }

    /// Whether `op` is structurally pinned to the canonical calling convention and must never
    /// have its signature flattened by `plan/abi_flat`.
    ///
    /// `SliceSort` / `SliceSortCmp` are NOT globally pinned here: `plan/abi_flat` allows
    /// flattening only their read-only comparator capture parameter (`SliceSort` param 1 /
    /// `SliceSortCmp` param 0) while keeping the slice/element parameters canonical.
    pub(crate) const fn is_abi_flat_pinned(op: StandardOperation) -> bool {
        matches!(
            Self::classify(op),
            OpInterception::HostDelegatedFloatParse
                | OpInterception::FormatMachinery
                | OpInterception::TypedHeapHook
                | OpInterception::RcAllocSliceHook
        )
    }
}

/// Extracts the [`StandardOperation`] tag from `item`'s decoded JIR body, if any.
pub(crate) fn item_standard_op(item: &LinkItem) -> Option<StandardOperation> {
    match item.jir.semantic()? {
        BodySemantic::Standard(op) => Some(op),
        _ => None,
    }
}

/// Whether `item` is replaced whole during lowering by a pure host-delegated body with no
/// outgoing Rust calls or byte views (`lower/semantic_ops/num.rs`), and optionally (when
/// `include_typed_heap` is `true`) a Tier-A typed-heap `Global` allocator hook whose fallback
/// body only performs `Global` allocate/grow/shrink/deallocate without byte dereferences or
/// escaping byte views.
pub(crate) fn is_host_delegated_body(item: &LinkItem, include_typed_heap: bool) -> bool {
    const TYPED_HEAP_ONLY: InterceptedOpPolicy =
        InterceptedOpPolicy::baseline().with_typed_heap(true);
    item_standard_op(item).is_some_and(|op| {
        InterceptedOpPolicy::is_host_delegated(op)
            || (include_typed_heap && TYPED_HEAP_ONLY.is_dead_hook_item(op))
    })
}

/// Extracts every identifier referenced by a [`NativeBody`]'s JavaScript statements, deduplicated
/// in deterministic order.
pub(crate) fn native_body_idents(body: &NativeBody) -> BTreeSet<String> {
    let mut idents = BTreeSet::new();
    for stmt in &body.statements {
        jsast::visit_idents(stmt, &mut |id| {
            idents.insert(id.to_owned());
        });
    }
    idents
}

/// Collects the seed root names from `table` matching `item.linkage.root`, optionally
/// `item.linkage.exported`, or explicit `extra_roots`.
pub(crate) fn root_seeds(
    table: &BTreeMap<JsName, LinkItem>,
    extra_roots: &[String],
    include_exported: bool,
) -> Vec<JsName> {
    table
        .iter()
        .filter_map(|(name, item)| {
            let is_seed = item.linkage.is_root()
                || (include_exported && item.linkage.is_exported())
                || extra_roots.iter().any(|r| r == name.as_str());
            is_seed.then(|| name.clone())
        })
        .collect()
}

/// Policy driving [`walk_reachable`] over a graph of `K` nodes.
pub(crate) trait ReachPolicy<K> {
    /// Expands `node`, passing each outgoing neighbor to `enqueue`.
    fn expand(&mut self, node: &K, enqueue: &mut dyn FnMut(K));
}

/// Runs a deterministic breadth-first search starting from `seeds` according to `policy`,
/// returning the set of all visited nodes.
pub(crate) fn walk_reachable<K, P>(
    seeds: impl IntoIterator<Item = K>,
    policy: &mut P,
) -> BTreeSet<K>
where
    K: Ord + Clone,
    P: ReachPolicy<K>,
{
    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    for seed in seeds {
        if visited.insert(seed.clone()) {
            queue.push_back(seed);
        }
    }
    while let Some(node) = queue.pop_front() {
        let mut enqueue = |next: K| {
            if visited.insert(next.clone()) {
                queue.push_back(next);
            }
        };
        policy.expand(&node, &mut enqueue);
    }
    visited
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Representative operations covering every [`OpInterception`] family.
    const FAMILY_SAMPLES: &[StandardOperation] = &[
        StandardOperation::F64FromStr,
        StandardOperation::F32FromStr,
        StandardOperation::TypedAlloc,
        StandardOperation::BoxNew,
        StandardOperation::RcAllocSlice,
        StandardOperation::ArcAllocSlice,
        StandardOperation::NativeStrNew,
        StandardOperation::NativeStrPushStr,
        StandardOperation::NativeStrIntoBytes,
        StandardOperation::StringAsStr,
        StandardOperation::StrToLowercase,
        StandardOperation::StrToUppercase,
        StandardOperation::NativeVecNew,
        StandardOperation::NativeVecPush,
        StandardOperation::NativeVecIntoBoxedSlice,
        StandardOperation::NativeRcNew,
        StandardOperation::NativeRcDeref,
        StandardOperation::NativeRcDrop,
        StandardOperation::NativeWeakUpgrade,
        StandardOperation::VecAsSlice,
        StandardOperation::VecResize,
        StandardOperation::VecClear,
        StandardOperation::VecTruncate,
        StandardOperation::VecRemove,
        StandardOperation::VecSwapRemove,
        StandardOperation::VecInsert,
        StandardOperation::VecSplitOff,
        StandardOperation::VecExtendFromSlice,
        StandardOperation::VecClone,
        StandardOperation::SliceToVec,
        StandardOperation::BstrEq,
        StandardOperation::BstrFindStr,
        StandardOperation::StrLen,
        StandardOperation::SliceIsAscii,
        StandardOperation::BTreeMapNew,
        StandardOperation::BTreeMapIterNext,
        StandardOperation::FormatArgsNew,
        StandardOperation::StringFmtWriteFmt,
        StandardOperation::SliceSort,
        StandardOperation::SliceSortCmp,
        StandardOperation::BoxDrop,
        StandardOperation::VecPush,
        StandardOperation::StringPush,
        StandardOperation::SliceSwap,
        StandardOperation::IntToString,
    ];

    #[test]
    fn policy_matrix_covers_all_heap_and_fat_str_combinations() {
        for typed_heap in [false, true] {
            for native_string in [false, true] {
                for native_vec in [false, true] {
                    for native_rc in [false, true] {
                        for fat_str in [false, true] {
                            let heap = HeapPlan::default()
                                .with_typed_heap_mode(if typed_heap {
                                    crate::analysis::heap::TypedHeapMode::Unregistered
                                } else {
                                    crate::analysis::heap::TypedHeapMode::Off
                                })
                                .with_native_string(native_string)
                                .with_native_vec(native_vec)
                                .with_native_rc(native_rc)
                                .with_fat_str(fat_str);
                            let policy = InterceptedOpPolicy::from_heap(&heap, fat_str);
                            assert_eq!(policy.typed_heap(), typed_heap);
                            assert_eq!(policy.native_string(), native_string);
                            assert_eq!(policy.native_vec(), native_vec);
                            assert_eq!(policy.native_rc(), native_rc);
                            assert_eq!(policy.fat_str(), fat_str);
                            assert_eq!(policy.skip_fast_str_hooks(), typed_heap && !fat_str);

                            for &op in FAMILY_SAMPLES {
                                let is_float = matches!(
                                    op,
                                    StandardOperation::F64FromStr | StandardOperation::F32FromStr
                                );
                                let is_str_call = matches!(
                                    op,
                                    StandardOperation::StringAsStr
                                        | StandardOperation::StrToLowercase
                                        | StandardOperation::StrToUppercase
                                );
                                let is_vec_call = matches!(
                                    op,
                                    StandardOperation::VecAsSlice
                                        | StandardOperation::VecResize
                                        | StandardOperation::VecClear
                                        | StandardOperation::VecTruncate
                                        | StandardOperation::VecRemove
                                        | StandardOperation::VecSwapRemove
                                        | StandardOperation::VecInsert
                                        | StandardOperation::VecSplitOff
                                        | StandardOperation::VecExtendFromSlice
                                        | StandardOperation::VecClone
                                        | StandardOperation::SliceToVec
                                );
                                let is_fmt =
                                    crate::lower::semantic_ops::fmt_kernel::is_format_machinery(op);
                                let is_sort = matches!(
                                    op,
                                    StandardOperation::SliceSort | StandardOperation::SliceSortCmp
                                );
                                let is_box_drop = op == StandardOperation::BoxDrop;

                                assert_eq!(
                                    InterceptedOpPolicy::is_host_delegated(op),
                                    is_float,
                                    "is_host_delegated({op:?})"
                                );
                                assert_eq!(
                                    policy.is_intercepted_call_site(op),
                                    op.is_str()
                                        || (!fat_str && op.is_fast_str_op())
                                        || (native_string
                                            && (op.is_native_string() || is_str_call))
                                        || (native_vec && (op.is_native_vec() || is_vec_call))
                                        || (native_rc && op.is_native_rc_or_weak())
                                        || (typed_heap && op.is_typed_heap())
                                        || op.is_btree_map_op()
                                        || is_box_drop
                                        || is_sort
                                        || is_fmt
                                        || is_float,
                                    "is_intercepted_call_site({op:?}) under ({typed_heap}, {native_string}, {native_vec}, {native_rc}, {fat_str})"
                                );
                                assert_eq!(
                                    policy.skips_hook_in_reachability(op),
                                    is_float
                                        || (typed_heap && op.is_typed_heap())
                                        || (native_string && op.is_native_string())
                                        || (native_vec && op.is_native_vec())
                                        || (native_rc && op.is_native_rc_or_weak())
                                        || (typed_heap && !fat_str && op.is_fast_str_op()),
                                    "skips_hook_in_reachability({op:?}) under ({typed_heap}, {native_string}, {native_vec}, {native_rc}, {fat_str})"
                                );
                                assert_eq!(
                                    policy.is_dead_hook_item(op),
                                    (typed_heap && op.is_typed_heap())
                                        || (native_string && op.is_native_string())
                                        || (native_vec && op.is_native_vec())
                                        || (native_rc && op.is_native_rc_or_weak()),
                                    "is_dead_hook_item({op:?}) under ({typed_heap}, {native_string}, {native_vec}, {native_rc}, {fat_str})"
                                );
                                assert_eq!(
                                    policy.is_intercepted_native_vec(op),
                                    native_vec && op.is_native_vec(),
                                    "is_intercepted_native_vec({op:?}) under ({typed_heap}, {native_string}, {native_vec}, {native_rc}, {fat_str})"
                                );
                                assert_eq!(
                                    InterceptedOpPolicy::is_abi_flat_pinned(op),
                                    is_float || is_fmt || op.is_typed_heap(),
                                    "is_abi_flat_pinned({op:?})"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn baseline_and_fat_str_body_override_policies() {
        let base = InterceptedOpPolicy::baseline();
        assert!(base.skips_hook_in_reachability(StandardOperation::F64FromStr));
        assert!(!base.skips_hook_in_reachability(StandardOperation::TypedAlloc));
        assert!(!base.skips_hook_in_reachability(StandardOperation::NativeStrNew));
        assert!(!base.skips_hook_in_reachability(StandardOperation::NativeVecNew));
        assert!(!base.skips_hook_in_reachability(StandardOperation::NativeRcNew));
        assert!(!base.skips_hook_in_reachability(StandardOperation::BstrEq));
        assert!(!base.is_dead_hook_item(StandardOperation::F64FromStr));
        assert!(!base.is_dead_hook_item(StandardOperation::TypedAlloc));
        assert!(base.is_intercepted_call_site(StandardOperation::BstrEq));
        assert!(!base
            .with_fat_str(true)
            .is_intercepted_call_site(StandardOperation::BstrEq));

        // Enabling `typed_heap` on baseline keeps `skip_fast_str_hooks` consistent with
        // `from_heap` (`typed_heap && !fat_str`); explicit overrides use `with_skip_fast_str_hooks`.
        let pre_heap_typed = base.with_typed_heap(true);
        assert!(pre_heap_typed.skips_hook_in_reachability(StandardOperation::F32FromStr));
        assert!(pre_heap_typed.skips_hook_in_reachability(StandardOperation::TypedAlloc));
        assert!(pre_heap_typed.skips_hook_in_reachability(StandardOperation::BstrEq));
        assert!(!pre_heap_typed.is_dead_hook_item(StandardOperation::BstrEq));
        assert!(!pre_heap_typed
            .with_skip_fast_str_hooks(false)
            .skips_hook_in_reachability(StandardOperation::BstrEq));

        // Fat-slice replacements keep their symbols live even when reachability
        // skips expansion of the original bodies.
        let fat_heap = HeapPlan::default()
            .with_typed_heap_mode(crate::analysis::heap::TypedHeapMode::Unregistered)
            .with_native_string(true)
            .with_native_vec(true)
            .with_fat_str(true);
        let fat_bstr =
            InterceptedOpPolicy::from_heap(&fat_heap, true).with_skip_fast_str_hooks(true);
        assert!(fat_bstr.skips_hook_in_reachability(StandardOperation::BstrEq));
        assert!(!fat_bstr.is_intercepted_call_site(StandardOperation::BstrEq));
        assert!(!fat_bstr.is_dead_hook_item(StandardOperation::BstrEq));

        // Under `BlkRegistered` (`typed_heap_enabled == false`, `typed_heap_mode == BlkRegistered`),
        // fallback typed-heap hooks and raw allocator shims must stay live in reachability.
        let blk_heap = HeapPlan::default()
            .with_typed_heap_mode(crate::analysis::heap::TypedHeapMode::BlkRegistered)
            .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::General);
        assert!(blk_heap.has_typed_heap());
        assert!(blk_heap.is_blk_registered_typed_heap());
        assert!(!blk_heap.is_unregistered_typed_heap());
        let blk_policy = InterceptedOpPolicy::from_heap(&blk_heap, false);
        assert!(!blk_policy.typed_heap());
        assert!(!blk_policy.is_dead_hook_item(StandardOperation::TypedAlloc));
        assert!(!blk_policy.is_dead_hook_item(StandardOperation::TypedDealloc));
        assert!(!blk_policy.is_dead_hook_item(StandardOperation::RcAllocSlice));
        assert!(!blk_policy.skips_hook_in_reachability(StandardOperation::TypedAlloc));

        // When `rc_retype_reachable` is true under `Unregistered`, `RcAllocSlice`/`ArcAllocSlice`
        // must decline back to the Rust `retype_rc` fallback while other typed-heap hooks remain active.
        let rc_retype_heap = HeapPlan::default()
            .with_typed_heap_mode(crate::analysis::heap::TypedHeapMode::Unregistered)
            .with_rc_retype_reachable(true);
        assert!(!rc_retype_heap.rc_alloc_slice_enabled());
        let rc_retype_policy = InterceptedOpPolicy::from_heap(&rc_retype_heap, false);
        assert!(rc_retype_policy.typed_heap());
        assert!(!rc_retype_policy.rc_alloc_slice());
        assert!(rc_retype_policy.is_dead_hook_item(StandardOperation::TypedAlloc));
        assert!(!rc_retype_policy.is_dead_hook_item(StandardOperation::RcAllocSlice));
        assert!(!rc_retype_policy.is_dead_hook_item(StandardOperation::ArcAllocSlice));
        assert!(!rc_retype_policy.skips_hook_in_reachability(StandardOperation::RcAllocSlice));
        assert!(!rc_retype_policy.is_intercepted_call_site(StandardOperation::ArcAllocSlice));
    }

    #[test]
    fn classify_matches_standard_operation_family_predicates() {
        for &op in FAMILY_SAMPLES {
            let class = InterceptedOpPolicy::classify(op);
            assert_eq!(
                matches!(class, OpInterception::HostDelegatedFloatParse),
                crate::lower::semantic_ops::num::is_float_from_str(op),
                "float mismatch for {op:?}"
            );
            assert_eq!(
                matches!(
                    class,
                    OpInterception::TypedHeapHook | OpInterception::RcAllocSliceHook
                ),
                op.is_typed_heap(),
                "typed_heap mismatch for {op:?}"
            );
            assert_eq!(
                matches!(class, OpInterception::NativeStringHook),
                op.is_native_string(),
                "native_string mismatch for {op:?}"
            );
            assert_eq!(
                matches!(class, OpInterception::NativeVecHook),
                op.is_native_vec(),
                "native_vec mismatch for {op:?}"
            );
            assert_eq!(
                matches!(class, OpInterception::NativeRcHook),
                op.is_native_rc_or_weak(),
                "native_rc mismatch for {op:?}"
            );
            assert_eq!(
                matches!(class, OpInterception::FastStrHook),
                op.is_fast_str_op(),
                "fast_str mismatch for {op:?}"
            );
            assert_eq!(
                matches!(class, OpInterception::StrCallSite),
                op.is_str(),
                "str mismatch for {op:?}"
            );
            assert_eq!(
                matches!(class, OpInterception::BTreeMapOp),
                op.is_btree_map_op(),
                "btree_map mismatch for {op:?}"
            );
            assert_eq!(
                matches!(class, OpInterception::FormatMachinery),
                crate::lower::semantic_ops::fmt_kernel::is_format_machinery(op),
                "fmt mismatch for {op:?}"
            );
        }
    }

    #[test]
    fn with_typed_heap_keeps_skip_fast_str_hooks_consistent() {
        let base = InterceptedOpPolicy::baseline();
        let enabled_bstr = base.with_typed_heap(true);
        assert!(enabled_bstr.typed_heap());
        assert!(enabled_bstr.rc_alloc_slice());
        assert!(enabled_bstr.skip_fast_str_hooks());
        assert!(enabled_bstr.skips_hook_in_reachability(StandardOperation::BstrEq));

        let enabled_fat = base.with_fat_str(true).with_typed_heap(true);
        assert!(enabled_fat.typed_heap());
        assert!(enabled_fat.rc_alloc_slice());
        assert!(!enabled_fat.skip_fast_str_hooks());
        assert!(!enabled_fat.skips_hook_in_reachability(StandardOperation::BstrEq));

        let heap = HeapPlan::default()
            .with_typed_heap_mode(crate::analysis::heap::TypedHeapMode::Unregistered)
            .with_native_string(true)
            .with_native_vec(true);
        let disabled_from_bstr =
            InterceptedOpPolicy::from_heap(&heap, false).with_typed_heap(false);
        assert!(!disabled_from_bstr.typed_heap());
        assert!(!disabled_from_bstr.rc_alloc_slice());
        assert!(!disabled_from_bstr.skip_fast_str_hooks());
        assert!(!disabled_from_bstr.skips_hook_in_reachability(StandardOperation::BstrEq));
        assert!(!disabled_from_bstr.skips_hook_in_reachability(StandardOperation::TypedAlloc));

        let disabled_from_override = InterceptedOpPolicy::from_heap(&heap, true)
            .with_skip_fast_str_hooks(true)
            .with_typed_heap(false);
        assert!(!disabled_from_override.typed_heap());
        assert!(!disabled_from_override.rc_alloc_slice());
        assert!(!disabled_from_override.skip_fast_str_hooks());
        assert!(!disabled_from_override.skips_hook_in_reachability(StandardOperation::BstrEq));
    }
}
