//! Structural profitability filter for SoA `Vec<T, Global>` candidates.
//!
//! Structure-of-Arrays trades higher fixed per-`Vec` construction cost (1 `ArrayBuffer` + `K`
//! `TypedArray` views + wrapper objects) for zero per-element JS object allocations and dense
//! numeric locality. That trade-off is strongly positive for bulk or long-lived vectors, but
//! regresses badly when a type churns short-lived small constant-sized vectors (e.g., `vec![a]`,
//! `vec![a, b, c]`, or `Vec::with_capacity(const <= 8)`) inside loops or hot loop callees.
//!
//! This pass runs after Phase 2 soundness auditing over the surviving candidates and inspects
//! every reachable `Vec<T>` constructor and growth site along with its intra-procedural and
//! inter-procedural loop nesting depth.

use std::collections::{BTreeMap, BTreeSet};

use mires_object::opts::Profile;

use crate::analysis::alloc_sites;
use crate::analysis::graph::cyclic_nodes;
use crate::item::JsName;
use crate::jir::interns::Interns;
use crate::jir::repr::{Func, Op, OpKind, RBlockId, RCallee, ValueId};
use crate::jir::semantic::{CallSemantic, ConstTree, StandardOperation};
use crate::jir::types::{TypeId, TypeKind, TypeTable};
use crate::lower::js::value;
use crate::opts::Opts;

use super::discover::{call_vec_ty, is_soa_vec};
use super::{soa_explain, CandidateSet, SMALL_CONST_VEC_MAX};

/// Upper bound on propagated inter-procedural loop nesting depth so worklist propagation over
/// arbitrary cyclic call graphs terminates in linear time.
const MAX_PROP_DEPTH: u32 = 8;

/// Per-candidate `Vec<T>` construction, growth, and pop profile across reachable live IR.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct SoaProfitabilityStats {
    pub(super) small_const_total: u32,
    pub(super) small_const_in_local_loop: u32,
    pub(super) small_const_hot: u32,
    pub(super) small_const_max_eff_depth: u32,
    pub(super) bulk_total: u32,
    pub(super) bulk_min_eff_depth: u32,
    pub(super) empty_new_total: u32,
    pub(super) empty_new_in_local_loop: u32,
    pub(super) empty_new_in_loop: u32,
    pub(super) empty_new_cold: u32,
    pub(super) empty_new_max_eff_depth: u32,
    pub(super) growth_in_local_loop: u32,
    pub(super) growth_max_eff_depth: u32,
    pub(super) pop_count: u32,
    pub(super) pop_in_loop: u32,
}

impl Default for SoaProfitabilityStats {
    fn default() -> Self {
        Self {
            small_const_total: 0,
            small_const_in_local_loop: 0,
            small_const_hot: 0,
            small_const_max_eff_depth: 0,
            bulk_total: 0,
            bulk_min_eff_depth: u32::MAX,
            empty_new_total: 0,
            empty_new_in_local_loop: 0,
            empty_new_in_loop: 0,
            empty_new_cold: 0,
            empty_new_max_eff_depth: 0,
            growth_in_local_loop: 0,
            growth_max_eff_depth: 0,
            pop_count: 0,
            pop_in_loop: 0,
        }
    }
}

impl SoaProfitabilityStats {
    fn record_empty_new(&mut self, local_depth: u32, eff_depth: u32) {
        self.empty_new_total = self.empty_new_total.saturating_add(1);
        if local_depth > 0 {
            self.empty_new_in_local_loop = self.empty_new_in_local_loop.saturating_add(1);
        }
        if eff_depth > 0 {
            self.empty_new_in_loop = self.empty_new_in_loop.saturating_add(1);
        } else {
            self.empty_new_cold = self.empty_new_cold.saturating_add(1);
        }
        self.empty_new_max_eff_depth = self.empty_new_max_eff_depth.max(eff_depth);
    }

    fn record_small_const(&mut self, local_depth: u32, eff_depth: u32) {
        self.small_const_total = self.small_const_total.saturating_add(1);
        if local_depth > 0 {
            self.small_const_in_local_loop = self.small_const_in_local_loop.saturating_add(1);
        }
        if eff_depth > 0 {
            self.small_const_hot = self.small_const_hot.saturating_add(1);
        }
        self.small_const_max_eff_depth = self.small_const_max_eff_depth.max(eff_depth);
    }

    fn record_bulk(&mut self, eff_depth: u32) {
        self.bulk_total = self.bulk_total.saturating_add(1);
        self.bulk_min_eff_depth = self.bulk_min_eff_depth.min(eff_depth);
    }

    fn record_growth(&mut self, local_depth: u32, eff_depth: u32) {
        if local_depth > 0 {
            self.growth_in_local_loop = self.growth_in_local_loop.saturating_add(1);
        }
        self.growth_max_eff_depth = self.growth_max_eff_depth.max(eff_depth);
    }

    fn record_pop(&mut self, eff_depth: u32) {
        self.pop_count = self.pop_count.saturating_add(1);
        if eff_depth > 0 {
            self.pop_in_loop = self.pop_in_loop.saturating_add(1);
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ProfitabilityVerdict {
    Profitable,
    RejectLoopStackChurn,
    RejectSmallVecChurn,
    RejectSmallConstOnly,
    RejectSmallConstSize,
}

impl ProfitabilityVerdict {
    pub(super) const fn reason(self) -> Option<&'static str> {
        match self {
            Self::Profitable => None,
            Self::RejectLoopStackChurn => Some("profitability.loop-stack-churn"),
            Self::RejectSmallVecChurn => Some("profitability.small-vec-churn"),
            Self::RejectSmallConstOnly => Some("profitability.small-const-only"),
            Self::RejectSmallConstSize => Some("profitability.small-const-size"),
        }
    }
}

/// Evaluates whether a soundness-passing SoA candidate is structurally profitable to store as
/// multi-column TypedArrays instead of canonical AoS `JsArray`.
pub(super) fn evaluate_profitability(
    stats: &SoaProfitabilityStats,
    has_js_ref_cols: bool,
    opts: &Opts,
) -> ProfitabilityVerdict {
    // 0. Short-lived per-iteration loop-stack / `JsRef` `Vec::new()` churn:
    //    Without any bulk constructor (`Vec::with_capacity(n)` / large array / zeroed), creating
    //    a fresh `Vec<T>` inside a loop or loop-callee (`eff_depth > 0`) allocates a new
    //    `ArrayBuffer` + `K` TypedArrays on every outer iteration once it grows from 0 -> min_cap.
    //    - When `Vec::pop` is also used (`pop_count > 0`) and no non-loop `EmptyNew` exists (or an
    //      `EmptyNew` / `SmallConst` sits inside a loop), every `pop()` STILL allocates a canonical
    //      JS object `{ f0, f1, ... }`, defeating SoA object elimination while paying full setup
    //      cost on every iteration.
    //    - When the layout has `JsRef` columns (`has_js_ref_cols`) and no non-loop `EmptyNew`
    //      exists, loop-local `EmptyNew` (or loop-callee `EmptyNew` without strictly deeper
    //      inner-loop growth) pays TypedArray allocation + `JsRef` length-sync branches without
    //      amortizing over a persistent buffer.
    if stats.bulk_total == 0 {
        let loop_empty = stats.empty_new_in_loop > 0
            && (stats.empty_new_cold == 0 || stats.empty_new_in_local_loop > 0);
        let loop_small_const = stats.small_const_hot > 0;
        if stats.pop_count > 0 && (loop_empty || loop_small_const) {
            return ProfitabilityVerdict::RejectLoopStackChurn;
        }
        if has_js_ref_cols
            && stats.empty_new_in_loop > 0
            && stats.empty_new_cold == 0
            && (stats.empty_new_in_local_loop > 0
                || stats.growth_max_eff_depth <= stats.empty_new_max_eff_depth)
        {
            return ProfitabilityVerdict::RejectLoopStackChurn;
        }
    }

    if stats.small_const_total == 0 {
        return ProfitabilityVerdict::Profitable;
    }

    // 1. Small constant-size constructors directly inside a local loop:
    //    - With bulk constructors -> reject when small-const churn sits strictly deeper in the
    //      loop/call nest than bulk construction, outnumbers bulk sites, or occurs at >= 2
    //      looped sites.
    //    - Without bulk constructors -> reject unless there is a single constructor that grows
    //      inside a strictly deeper loop (e.g. an outer loop seeding a DFS stack `vec![root]`
    //      that pushes inside an inner `while` loop).
    if stats.small_const_in_local_loop > 0 {
        if stats.bulk_total > 0 {
            if stats.small_const_max_eff_depth > stats.bulk_min_eff_depth
                || stats.small_const_total > stats.bulk_total
                || stats.small_const_in_local_loop >= 2
            {
                return ProfitabilityVerdict::RejectSmallVecChurn;
            }
        } else if stats.growth_max_eff_depth <= stats.small_const_max_eff_depth
            || stats.small_const_in_local_loop >= 2
        {
            return ProfitabilityVerdict::RejectSmallVecChurn;
        }
    }

    // 2. Small constant-size constructors inside functions transitively called from a loop or
    //    recursion cycle:
    //    - With bulk constructors -> reject when small-const sites sit strictly deeper in the
    //      loop/call nest than bulk construction (O(N) tiny Vecs per 1 bulk Vec), while keeping
    //      O(1) cold setup literals inside an outer driver/benchmark loop alongside bulk
    //      construction at the same depth.
    //    - Without bulk constructors -> reject unless the vector grows inside a strictly deeper
    //      loop (e.g., an outer driver calling a function that seeds one `vec![sentinel]` and
    //      pushes inside an inner loop).
    if stats.small_const_hot > 0 {
        if stats.bulk_total > 0 {
            if stats.small_const_max_eff_depth > stats.bulk_min_eff_depth {
                return ProfitabilityVerdict::RejectSmallVecChurn;
            }
        } else if stats.growth_max_eff_depth <= stats.small_const_max_eff_depth
            || stats.small_const_hot >= 2
        {
            return ProfitabilityVerdict::RejectSmallVecChurn;
        }
    }

    // 3. Cold-only small constant-size constructors with no bulk construction, no `Vec::new()`,
    //    and no loop-driven growth never amortize `ArrayBuffer` + K TypedArray setup.
    if stats.bulk_total == 0 && stats.empty_new_total == 0 && stats.growth_in_local_loop == 0 {
        return ProfitabilityVerdict::RejectSmallConstOnly;
    }

    // 4. Under `release-size`, skip emitting per-type SoA helpers when small constant literals
    //    outnumber bulk constructors and there is no loop-driven growth.
    if opts.profile() == Some(Profile::ReleaseSize)
        && stats.small_const_total > stats.bulk_total
        && stats.growth_in_local_loop == 0
    {
        return ProfitabilityVerdict::RejectSmallConstSize;
    }

    ProfitabilityVerdict::Profitable
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum VecOpClass {
    EmptyNew,
    SmallConst,
    Bulk,
    Growth,
    Pop,
}

fn build_value_defs(func: &Func) -> Vec<Option<&Op>> {
    let mut defs = vec![None; func.values.len()];
    for block in &func.blocks {
        for op in block.all_ops() {
            if let Some(res) = op.result {
                if let Some(slot) = defs.get_mut(res.0 as usize) {
                    *slot = Some(op);
                }
            }
        }
    }
    defs
}

fn resolve_const_u64(defs: &[Option<&Op>], mut cur: ValueId) -> Option<u64> {
    for _ in 0..16 {
        let op = defs.get(cur.0 as usize).copied().flatten()?;
        if let OpKind::Const(ConstTree::Scalar { bits, .. }) = &op.kind {
            return u64::try_from(*bits).ok();
        }
        if let OpKind::Copy(inner) | OpKind::Move(inner) = &op.kind {
            cur = *inner;
        } else {
            return None;
        }
    }
    None
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum VecStdOpKind {
    EmptyNew,
    FromArray,
    WithCapacityOrZeroed,
    Growth,
    Pop,
}

#[expect(
    clippy::too_many_lines,
    reason = "exhaustive StandardOperation match required by wildcard_enum_match_arm"
)]
fn classify_vec_std_op(std_op: StandardOperation) -> Option<VecStdOpKind> {
    use StandardOperation as S;
    match std_op {
        S::NativeVecNew => Some(VecStdOpKind::EmptyNew),
        S::NativeVecFromArray => Some(VecStdOpKind::FromArray),
        S::NativeVecWithCapacity | S::NativeVecFromElemZeroed => {
            Some(VecStdOpKind::WithCapacityOrZeroed)
        }
        S::NativeVecPush
        | S::NativeVecPushMut
        | S::NativeVecReserve
        | S::NativeVecReserveExact
        | S::NativeVecTryReserve
        | S::NativeVecTryReserveExact
        | S::NativeVecGrowOne
        | S::VecResize => Some(VecStdOpKind::Growth),
        S::NativeVecPop | S::VecPop => Some(VecStdOpKind::Pop),
        S::VecNew
        | S::VecWithCapacity
        | S::VecLen
        | S::VecCapacity
        | S::VecPush
        | S::VecClear
        | S::VecReserve
        | S::VecAsSlice
        | S::VecAsMutSlice
        | S::VecIsEmpty
        | S::VecRemove
        | S::VecInsert
        | S::VecSplitOff
        | S::VecAppend
        | S::CellSwap
        | S::SliceCopyFromSlice
        | S::ManagedDealloc
        | S::DropInPlace
        | S::NoAllocShimMarker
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
        | S::NativeWeakFromRaw
        | S::RcStrongCount
        | S::RcGetMut
        | S::RcMakeMut
        | S::RcTryUnwrap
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
        | S::VecTruncate
        | S::VecSwapRemove
        | S::VecFromElem
        | S::VecExtendFromSlice
        | S::VecClone
        | S::SliceToVec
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
        | S::NativeVecAsSlice
        | S::NativeVecAsMutSlice
        | S::NativeVecShrinkTo
        | S::NativeVecTryShrinkTo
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
        | S::RcPtrEq
        | S::NativeStrPop
        | S::SliceReverse
        | S::SliceStartsWithU16
        | S::SliceEndsWithU16
        | S::SliceEqU16
        | S::SliceCmpU16
        | S::VecExtendFromVec
        | S::PanicHasCustomHook
        | S::PanicHookInstall
        | S::SliceRevSwap
        | S::SliceAlignTo
        | S::SliceCmp
        | S::PtrSwapNonOverlapping
        | S::PartialOrdLt
        | S::ZipNew => None,
    }
}

fn classify_vec_op<'a>(
    func: &'a Func,
    types: &TypeTable,
    defs_cache: &mut Option<Vec<Option<&'a Op>>>,
    std_op: StandardOperation,
    args: &[ValueId],
) -> Option<VecOpClass> {
    match classify_vec_std_op(std_op)? {
        VecStdOpKind::EmptyNew => Some(VecOpClass::EmptyNew),
        VecStdOpKind::FromArray => {
            let arr_len = args
                .first()
                .and_then(|&v| func.values.get(v))
                .and_then(|d| match value::kind(types, types.peeled(d.ty)) {
                    Some(TypeKind::Array { length, .. }) => Some(*length),
                    _ => None,
                });
            Some(match arr_len {
                Some(0) => VecOpClass::EmptyNew,
                Some(n) if n <= SMALL_CONST_VEC_MAX => VecOpClass::SmallConst,
                _ => VecOpClass::Bulk,
            })
        }
        VecStdOpKind::WithCapacityOrZeroed => {
            let defs = defs_cache.get_or_insert_with(|| build_value_defs(func));
            let cap = args.first().and_then(|&v| resolve_const_u64(defs, v));
            Some(match cap {
                Some(0) => VecOpClass::EmptyNew,
                Some(n) if n <= SMALL_CONST_VEC_MAX => VecOpClass::SmallConst,
                _ => VecOpClass::Bulk,
            })
        }
        VecStdOpKind::Growth => Some(VecOpClass::Growth),
        VecStdOpKind::Pop => Some(VecOpClass::Pop),
    }
}

fn classify_op_for_profitability<'a>(
    func: &'a Func,
    types: &TypeTable,
    defs_cache: &mut Option<Vec<Option<&'a Op>>>,
    op: &Op,
    candidates: &BTreeMap<TypeId, super::CandidateShape>,
) -> Option<(TypeId, VecOpClass)> {
    if let OpKind::Call {
        semantic: CallSemantic::Standard(std_op),
        args,
        ..
    } = &op.kind
    {
        let vec_ty = call_vec_ty(func, types, op, *std_op, args)?;
        let elem_ty = is_soa_vec(types, vec_ty, candidates)?;
        let cls = classify_vec_op(func, types, defs_cache, *std_op, args)?;
        Some((elem_ty, cls))
    } else if let OpKind::Const(_) = &op.kind {
        let res = op.result?;
        let res_ty = func.values.get(res)?.ty;
        let elem_ty = is_soa_vec(types, res_ty, candidates)?;
        Some((elem_ty, VecOpClass::EmptyNew))
    } else {
        None
    }
}

fn reachable_blocks(func: &Func) -> Vec<bool> {
    let n = func.blocks.len();
    let mut visited = vec![false; n];
    if n == 0 {
        return visited;
    }
    let mut stack = Vec::with_capacity(n.min(32));
    visited[0] = true;
    stack.push(RBlockId(0));
    while let Some(bb) = stack.pop() {
        func.blocks[bb].term.for_each_succ(|succ| {
            let idx = succ.0 as usize;
            if idx < n && !visited[idx] {
                visited[idx] = true;
                stack.push(succ);
            }
        });
    }
    visited
}

fn resolve_type_label(universes: &[(&Interns, &JsName)], ty: TypeId) -> String {
    for &(interns, _) in universes {
        if interns.types.get(ty).is_some() {
            return alloc_sites::type_name(interns, ty);
        }
    }
    format!("#{:08x}", ty.0 as u32)
}

fn prescan_profitability_candidates<'a>(
    to_audit: &[(&'a JsName, &Func, &Interns, usize)],
    candidates: &BTreeMap<TypeId, super::CandidateShape>,
) -> (BTreeSet<TypeId>, Vec<&'a str>) {
    let mut flagged: BTreeSet<TypeId> = BTreeSet::new();
    let mut vec_op_fn_names: Vec<&'a str> = Vec::new();
    for &(name, func, interns, _) in to_audit {
        let types = &interns.types;
        let mut defs_cache = None;
        let mut saw_any_vec_op = false;
        for block in &func.blocks {
            for op in block.all_ops() {
                let Some((elem_ty, cls)) =
                    classify_op_for_profitability(func, types, &mut defs_cache, op, candidates)
                else {
                    continue;
                };
                saw_any_vec_op = true;
                if matches!(cls, VecOpClass::SmallConst | VecOpClass::EmptyNew) {
                    flagged.insert(elem_ty);
                }
            }
        }
        if saw_any_vec_op {
            vec_op_fn_names.push(name.as_str());
        }
    }
    (flagged, vec_op_fn_names)
}

struct CallLoopContext {
    global_to_sub: Vec<Option<usize>>,
    sub_reach: Vec<Vec<bool>>,
    sub_depths: Vec<mires_object::index_vec::IndexVec<RBlockId, u32>>,
    outer_depth: Vec<u32>,
}

fn compute_call_loop_context(
    fn_items: &[(&JsName, &Func, &Interns, usize)],
    name_to_idx: &BTreeMap<&str, usize>,
    seed_indices: &BTreeSet<usize>,
) -> CallLoopContext {
    let mut rev_callers: Vec<Vec<usize>> = vec![Vec::new(); fn_items.len()];
    for (caller_idx, &(_, func, interns, _)) in fn_items.iter().enumerate() {
        for block in &func.blocks {
            for op in block.all_ops() {
                if let OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    ..
                } = &op.kind
                {
                    if let Some(target_idx) = interns
                        .str(*link_name)
                        .and_then(|s| name_to_idx.get(s).copied())
                    {
                        rev_callers[target_idx].push(caller_idx);
                    }
                }
            }
        }
    }

    let mut relevant = vec![false; fn_items.len()];
    let mut stack: Vec<usize> = seed_indices.iter().copied().collect();
    for &idx in seed_indices {
        relevant[idx] = true;
    }
    while let Some(cur) = stack.pop() {
        for &caller in &rev_callers[cur] {
            if !relevant[caller] {
                relevant[caller] = true;
                stack.push(caller);
            }
        }
    }

    let relevant_list: Vec<usize> = relevant
        .iter()
        .enumerate()
        .filter_map(|(idx, &keep)| keep.then_some(idx))
        .collect();
    let mut global_to_sub: Vec<Option<usize>> = vec![None; fn_items.len()];
    for (sub_i, &global_i) in relevant_list.iter().enumerate() {
        global_to_sub[global_i] = Some(sub_i);
    }

    let sub_n = relevant_list.len();
    let mut sub_reach: Vec<Vec<bool>> = Vec::with_capacity(sub_n);
    let mut sub_depths: Vec<mires_object::index_vec::IndexVec<RBlockId, u32>> =
        Vec::with_capacity(sub_n);
    let mut sub_edges: Vec<BTreeMap<usize, u32>> = vec![BTreeMap::new(); sub_n];

    for (sub_u, &global_u) in relevant_list.iter().enumerate() {
        let (_, func, interns, _) = fn_items[global_u];
        let reach = reachable_blocks(func);
        let depths = alloc_sites::loop_depths(func);
        let edges = &mut sub_edges[sub_u];
        for (bb, block) in func.blocks.iter_enumerated() {
            if !reach.get(bb.0 as usize).copied().unwrap_or(false) {
                continue;
            }
            let local_d = depths.get(bb).copied().unwrap_or(0);
            for op in block.all_ops() {
                if let OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    ..
                } = &op.kind
                {
                    if let Some(sub_v) = interns
                        .str(*link_name)
                        .and_then(|s| name_to_idx.get(s).copied())
                        .and_then(|g| global_to_sub[g])
                    {
                        edges
                            .entry(sub_v)
                            .and_modify(|prev| *prev = (*prev).max(local_d))
                            .or_insert(local_d);
                    }
                }
            }
        }
        sub_reach.push(reach);
        sub_depths.push(depths);
    }

    let in_call_cycle = cyclic_nodes(sub_n, |u| sub_edges[u].keys().copied());
    let mut caller_loop_depth = vec![0u32; sub_n];
    let mut worklist: Vec<usize> = Vec::new();
    let mut in_work = vec![false; sub_n];
    for (u, edges) in sub_edges.iter().enumerate() {
        if edges.values().any(|&d| d > 0) {
            worklist.push(u);
            in_work[u] = true;
        }
    }
    while let Some(u) = worklist.pop() {
        in_work[u] = false;
        let base_d = caller_loop_depth[u];
        for (&v, &edge_local_d) in &sub_edges[u] {
            let next_d = base_d.saturating_add(edge_local_d).min(MAX_PROP_DEPTH);
            if next_d > caller_loop_depth[v] {
                caller_loop_depth[v] = next_d;
                if !in_work[v] {
                    in_work[v] = true;
                    worklist.push(v);
                }
            }
        }
    }

    let outer_depth = (0..sub_n)
        .map(|u| {
            caller_loop_depth[u]
                .saturating_add(u32::from(in_call_cycle[u]))
                .min(MAX_PROP_DEPTH)
        })
        .collect();

    CallLoopContext {
        global_to_sub,
        sub_reach,
        sub_depths,
        outer_depth,
    }
}

fn collect_profitability_stats(
    fn_items: &[(&JsName, &Func, &Interns, usize)],
    seed_indices: &BTreeSet<usize>,
    ctx: &CallLoopContext,
    flagged: &BTreeSet<TypeId>,
    candidates: &BTreeMap<TypeId, super::CandidateShape>,
) -> BTreeMap<TypeId, SoaProfitabilityStats> {
    let mut stats_by_ty: BTreeMap<TypeId, SoaProfitabilityStats> = flagged
        .iter()
        .map(|&ty| (ty, SoaProfitabilityStats::default()))
        .collect();

    for &global_idx in seed_indices {
        let Some(sub_u) = ctx.global_to_sub[global_idx] else {
            continue;
        };
        let (_, func, interns, _) = fn_items[global_idx];
        let types = &interns.types;
        let reach = &ctx.sub_reach[sub_u];
        let depths = &ctx.sub_depths[sub_u];
        let outer_d = ctx.outer_depth[sub_u];
        let mut defs_cache = None;

        for (bb, block) in func.blocks.iter_enumerated() {
            if !reach.get(bb.0 as usize).copied().unwrap_or(false) {
                continue;
            }
            let local_d = depths.get(bb).copied().unwrap_or(0);
            let eff_d = local_d.saturating_add(outer_d).min(MAX_PROP_DEPTH);
            for op in block.all_ops() {
                let Some((elem_ty, cls)) =
                    classify_op_for_profitability(func, types, &mut defs_cache, op, candidates)
                else {
                    continue;
                };
                let Some(stats) = stats_by_ty.get_mut(&elem_ty) else {
                    continue;
                };
                match cls {
                    VecOpClass::EmptyNew => stats.record_empty_new(local_d, eff_d),
                    VecOpClass::SmallConst => stats.record_small_const(local_d, eff_d),
                    VecOpClass::Bulk => stats.record_bulk(eff_d),
                    VecOpClass::Growth => stats.record_growth(local_d, eff_d),
                    VecOpClass::Pop => stats.record_pop(eff_d),
                }
            }
        }
    }

    stats_by_ty
}

/// Phase 2.5: disqualifies soundness-passing SoA candidates whose `Vec<T>` construction profile
/// indicates unprofitable small-vector or loop-stack churn.
pub(super) fn filter_profitable_candidates(
    fn_items: &[(&JsName, &Func, &Interns, usize)],
    to_audit: &[(&JsName, &Func, &Interns, usize)],
    universes: &[(&Interns, &JsName)],
    opts: &Opts,
    state: &mut CandidateSet,
) {
    if state.candidates.is_empty() || to_audit.is_empty() {
        return;
    }

    let (flagged, vec_op_fn_names) = prescan_profitability_candidates(to_audit, &state.candidates);
    if flagged.is_empty() {
        return;
    }

    let name_to_idx: BTreeMap<&str, usize> = fn_items
        .iter()
        .enumerate()
        .map(|(i, &(name, ..))| (name.as_str(), i))
        .collect();
    let seed_indices: BTreeSet<usize> = vec_op_fn_names
        .into_iter()
        .filter_map(|name| name_to_idx.get(name).copied())
        .collect();

    let ctx = compute_call_loop_context(fn_items, &name_to_idx, &seed_indices);
    let stats_by_ty =
        collect_profitability_stats(fn_items, &seed_indices, &ctx, &flagged, &state.candidates);

    let explain = soa_explain();
    for (ty, stats) in stats_by_ty {
        let has_js_ref_cols = state
            .candidates
            .get(&ty)
            .is_some_and(super::CandidateShape::has_js_ref_cols);
        let verdict = evaluate_profitability(&stats, has_js_ref_cols, opts);
        if let Some(reason) = verdict.reason() {
            if explain {
                let ty_name = resolve_type_label(universes, ty);
                let bulk_min = if stats.bulk_total == 0 {
                    "none".to_owned()
                } else {
                    stats.bulk_min_eff_depth.to_string()
                };
                eprintln!(
                    "[soa] disqualify {ty_name} ({ty:?}) ({reason}: small_const={} [local_loop={}, hot={}, max_eff_depth={}], bulk={} [min_eff_depth={bulk_min}], empty_new={} [local_loop={}, in_loop={}, cold={}, max_eff_depth={}], pop={} [in_loop={}], has_js_ref={has_js_ref_cols}, growth_in_loop={}, max_growth_eff_depth={})",
                    stats.small_const_total,
                    stats.small_const_in_local_loop,
                    stats.small_const_hot,
                    stats.small_const_max_eff_depth,
                    stats.bulk_total,
                    stats.empty_new_total,
                    stats.empty_new_in_local_loop,
                    stats.empty_new_in_loop,
                    stats.empty_new_cold,
                    stats.empty_new_max_eff_depth,
                    stats.pop_count,
                    stats.pop_in_loop,
                    stats.growth_in_local_loop,
                    stats.growth_max_eff_depth,
                );
            }
            state.disqualify(ty);
        }
    }
}
