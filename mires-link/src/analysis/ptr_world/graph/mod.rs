//! Per-function and per-partition pointer-world graph extraction and Phase-C local resolution.

use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::ControlFlow;

use mires_jir_ssa::repr::{CellId, Func, Op, OpKind, RCallee, ValueId};
use mires_object::index_vec::{Idx, IndexVec};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    Body, BodySemantic, CallSemantic, ConstTree, GlobalReference, ItemId, StandardOperation,
    VtableMethod,
};
use mires_object::jir::types::{AdtKind, TypeId, TypeKind, TypeTable};
use mires_object::object::ItemKind;

use crate::analysis::heap::{is_raw_alloc_shim_name, item_std_op, HeapPlan};
use crate::analysis::reach::InterceptedOpPolicy;
use crate::analysis::std_index::{visit_const_tree_refs, ConstTreeRef};
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::lower::js::value;

use super::solve::{apply_int_to_ptr_w2_guard, classify_flags, propagate_non_world2};
use super::{
    ComponentByteView, ComponentFlags, ComponentSummary, FnPtrWorld, IndirectSlot, PtrNode,
    PtrWorldKind, PtrWorldPartitionSummary, PtrWorldPlan,
};

mod builder;
mod types;
mod uf;

use builder::LocalUfBuilder;
use types::{collect_struct_defs_in_ty, leaf_unsized_tail_ty};
use uf::{LocalNodeId, LocalUf};

pub(crate) use types::{
    const_slot_static_hash, encode_w2_static_bytes, field_node_for_type, is_byte_scalar_ty,
    static_name_hash, static_path_w2_byte_offset, w2_byte_array_shape,
};

pub(super) use types::{
    const_tree_is_pure_scalar, deref_view_is_numeric_raw_u8_safe, is_direct_ptr_or_ref,
    is_w2_direct_scalar_ref, is_w2_metadata_or_addr_only_byte_slice_ref, ptr_world_tuple_def,
    single_ptr_field_enum, single_ptr_field_tuple, ty_is_linear_storable_pointee,
    ty_is_numeric_raw_u8_pointee, ty_is_thin_raw_ptr, ty_is_w2_byte_slice_raw_ptr,
    ty_may_carry_ptr, type_structural_hash,
};

/// Context describing which Tier-A / native hooks are intercepted (and therefore represent pure
/// World-1 managed allocations rather than calling their raw-alloc fallback bodies).
#[derive(Clone, Copy)]
pub struct PtrSkipContext<'a> {
    pub op_policy: InterceptedOpPolicy,
    pub heap: Option<&'a HeapPlan>,
}

/// Abstraction over item lookup tables so [`LocalUfBuilder`] and [`resolve_func_ptr_world`]
/// work uniformly against both whole-program `BTreeMap<JsName, LinkItem>` maps (Stage 1 /
/// monolithic / verifier) and Phase-C [`crate::lower::js::host::ItemIndex`] tables.
pub trait PtrItemLookup {
    fn standard_op(&self, item: Option<ItemId>, link_name: &str) -> Option<StandardOperation>;
    fn fn_sig_by_name<'a>(
        &'a self,
        link_name: &str,
        fallback_table: &'a TypeTable,
    ) -> Option<(&'a TypeTable, &'a [TypeId], TypeId)>;
    fn fn_sig_by_id<'a>(
        &'a self,
        item: ItemId,
        fallback_table: &'a TypeTable,
    ) -> Option<(&'a TypeTable, &'a [TypeId], TypeId)>;
}

impl PtrItemLookup for BTreeMap<JsName, LinkItem> {
    fn standard_op(&self, _item: Option<ItemId>, link_name: &str) -> Option<StandardOperation> {
        self.get(link_name).and_then(|it| item_std_op(Some(it)))
    }

    fn fn_sig_by_name<'a>(
        &'a self,
        link_name: &str,
        fallback_table: &'a TypeTable,
    ) -> Option<(&'a TypeTable, &'a [TypeId], TypeId)> {
        let it = self.get(link_name)?;
        let sig = it.jir.fn_signature()?;
        let t = it.jir.interns().map_or(fallback_table, |i| &i.types);
        Some((t, &sig.arguments, sig.result))
    }

    fn fn_sig_by_id<'a>(
        &'a self,
        item: ItemId,
        fallback_table: &'a TypeTable,
    ) -> Option<(&'a TypeTable, &'a [TypeId], TypeId)> {
        let it = self
            .values()
            .find(|it| it.jir.is_function() && it.jir.body_item_id() == Some(item))?;
        let sig = it.jir.fn_signature()?;
        let t = it.jir.interns().map_or(fallback_table, |i| &i.types);
        Some((t, &sig.arguments, sig.result))
    }
}

impl PtrItemLookup for crate::lower::js::host::ItemIndex {
    fn standard_op(&self, item: Option<ItemId>, _link_name: &str) -> Option<StandardOperation> {
        item.and_then(|id| self.get(&id)).and_then(|e| e.standard)
    }

    fn fn_sig_by_name<'a>(
        &'a self,
        _link_name: &str,
        _fallback_table: &'a TypeTable,
    ) -> Option<(&'a TypeTable, &'a [TypeId], TypeId)> {
        None
    }

    fn fn_sig_by_id<'a>(
        &'a self,
        item: ItemId,
        fallback_table: &'a TypeTable,
    ) -> Option<(&'a TypeTable, &'a [TypeId], TypeId)> {
        let entry = self.get(&item)?;
        Some((fallback_table, &entry.arguments, entry.result?))
    }
}

impl<'a> PtrSkipContext<'a> {
    pub fn from_heap(heap: &'a HeapPlan) -> Self {
        Self {
            op_policy: InterceptedOpPolicy::from_heap(heap, heap.fat_str()),
            heap: Some(heap),
        }
    }

    pub const fn baseline() -> Self {
        Self {
            op_policy: InterceptedOpPolicy::baseline(),
            heap: None,
        }
    }

    pub(super) fn call_is_intercepted<I: PtrItemLookup>(
        &self,
        op: &Op,
        func: &Func,
        interns: &Interns,
        items: &I,
    ) -> bool {
        let OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } = &op.kind
        else {
            return false;
        };
        let table = &interns.types;
        let std_op = match semantic {
            CallSemantic::Standard(std_op) => Some(*std_op),
            CallSemantic::Ordinary | CallSemantic::GlobalAllocator | CallSemantic::RawParts => {
                match callee {
                    RCallee::Direct { item, link_name } => interns
                        .str(*link_name)
                        .and_then(|n| items.standard_op(Some(*item), n)),
                    RCallee::Foreign { .. }
                    | RCallee::Indirect { .. }
                    | RCallee::Virtual { .. }
                    | RCallee::Runtime { .. }
                    | RCallee::Nop => None,
                }
            }
            CallSemantic::Host(_) => return false,
        };
        let Some(std_op) = std_op else {
            return false;
        };
        if !self.op_policy.skips_hook_in_reachability(std_op) {
            return false;
        }
        if let Some(heap) = self.heap {
            if let Some(source) = classify_vec_std_op(std_op) {
                if let Some(vec_ty) = call_vec_ty(source, table, func, args, op.result) {
                    return heap.is_native_vec_ty(table, vec_ty);
                }
            }
            if std_op.is_native_rc_or_weak() {
                return crate::analysis::heap::native_rc::classify_native_rc_call_target(
                    func, table, op.result, std_op, args,
                )
                .is_some_and(|target| heap.is_native_rc_hook_target_active(table, target));
            }
            if matches!(
                std_op,
                StandardOperation::RcAllocSlice | StandardOperation::ArcAllocSlice
            ) {
                if let Some(rc_inner_ty) = op
                    .result
                    .and_then(|r| func.ty(r))
                    .and_then(|ty| value::pointee_of(table, ty))
                {
                    if heap.is_rc_retyped(table.peeled(rc_inner_ty)) {
                        return false;
                    }
                    if let Some(tail) = leaf_unsized_tail_ty(table, rc_inner_ty) {
                        if heap.is_rc_retyped(table.peeled(tail)) {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }
}

#[derive(Clone, Copy)]
enum VecOpSource {
    Result,
    FirstArg,
}

#[expect(
    clippy::too_many_lines,
    reason = "exhaustive StandardOperation match required by wildcard_enum_match_arm"
)]
fn classify_vec_std_op(op: StandardOperation) -> Option<VecOpSource> {
    use StandardOperation as S;
    match op {
        S::VecNew
        | S::VecWithCapacity
        | S::VecFromElem
        | S::VecFromBoxArray
        | S::VecFromEncodeUtf16
        | S::NativeVecNew
        | S::NativeVecWithCapacity
        | S::NativeVecFromElemZeroed
        | S::NativeVecFromArray
        | S::NativeVecFromRawParts => Some(VecOpSource::Result),
        S::VecLen
        | S::VecCapacity
        | S::VecPush
        | S::VecPushMut
        | S::VecClear
        | S::VecReserve
        | S::VecReserveExact
        | S::VecShrinkToFit
        | S::VecTruncate
        | S::VecResize
        | S::VecAsSlice
        | S::VecAsMutSlice
        | S::VecPop
        | S::VecIsEmpty
        | S::VecRemove
        | S::VecInsert
        | S::VecSplitOff
        | S::VecSwapRemove
        | S::VecAppend
        | S::VecExtendFromSlice
        | S::VecExtendFromVec
        | S::VecClone
        | S::VecIndex
        | S::VecIndexMut
        | S::VecRangeIndex
        | S::VecRangeIndexMut
        | S::VecIter
        | S::VecIterMut
        | S::VecReplace
        | S::VecMemSwap
        | S::VecDrop
        | S::VecExtendEncodeUtf16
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
        | S::NativeVecIntoBoxedSlice => Some(VecOpSource::FirstArg),
        S::StringNew
        | S::StringWithCapacity
        | S::StringLen
        | S::StringCapacity
        | S::StringPush
        | S::StringPushStr
        | S::StringClear
        | S::StringAsStr
        | S::StringDrop
        | S::SliceSwap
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
        | S::RcStrongCount
        | S::RcGetMut
        | S::RcMakeMut
        | S::RcTryUnwrap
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
        | S::SliceToVec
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

pub(super) fn is_vec_std_op(op: StandardOperation) -> bool {
    classify_vec_std_op(op).is_some()
}

fn call_vec_ty(
    source: VecOpSource,
    table: &TypeTable,
    func: &Func,
    args: &[ValueId],
    result: Option<ValueId>,
) -> Option<TypeId> {
    match source {
        VecOpSource::Result => result.and_then(|r| func.ty(r)),
        VecOpSource::FirstArg => args
            .first()
            .and_then(|&a| func.ty(a))
            .map(|ty| value::pointee_of(table, table.peeled(ty)).unwrap_or(ty)),
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum RawAllocOpKind {
    Alloc,
    AllocZeroed,
    Realloc,
    Dealloc,
}

/// Recognizes leaf raw allocator shims (`__rust_alloc*` / `__rg_alloc*` / `alloc*` / `w2_alloc*`),
/// matching `lower/js/call/mod.rs::try_specialized_raw_alloc_helper` 1:1 (including exact arity).
///
/// Rust wrapper functions with JIR bodies (`alloc::alloc::alloc`, `Global::alloc_impl`, etc.) are
/// intentionally NOT matched here so callers link normally through `FnParam`/`FnRet` to the
/// wrapper's inner leaf allocator site (keeping Stage 1, witness verification, and Phase C identical).
pub(super) fn classify_raw_alloc_call(
    callee: &RCallee,
    interns: &Interns,
    arg_count: usize,
) -> Option<RawAllocOpKind> {
    let classify_by_name = |s: &str| {
        if s.contains("dealloc") {
            RawAllocOpKind::Dealloc
        } else if s.contains("realloc") {
            RawAllocOpKind::Realloc
        } else if s.contains("zeroed") {
            RawAllocOpKind::AllocZeroed
        } else {
            RawAllocOpKind::Alloc
        }
    };
    let classify_sym = |sym: &str| match sym {
        "__rust_alloc" | "__rg_alloc" | "alloc" | "w2_alloc" => Some(RawAllocOpKind::Alloc),
        "__rust_alloc_zeroed" | "__rg_alloc_zeroed" | "alloc_zeroed" | "w2_alloc_zeroed" => {
            Some(RawAllocOpKind::AllocZeroed)
        }
        "__rust_realloc" | "__rg_realloc" | "realloc" | "w2_realloc" => {
            Some(RawAllocOpKind::Realloc)
        }
        "__rust_dealloc" | "__rg_dealloc" | "dealloc" | "w2_dealloc" => {
            Some(RawAllocOpKind::Dealloc)
        }
        _ if is_raw_alloc_shim_name(sym) => Some(classify_by_name(sym)),
        _ => None,
    };
    let kind = match callee {
        RCallee::Foreign { symbol, .. } => interns.str(*symbol).and_then(classify_sym),
        RCallee::Runtime { member, .. } => interns.str(*member).and_then(classify_sym),
        RCallee::Direct { link_name, .. } => interns.str(*link_name).and_then(classify_sym),
        RCallee::Indirect { .. } | RCallee::Virtual { .. } | RCallee::Nop => None,
    }?;
    let expected_arity = match kind {
        RawAllocOpKind::Alloc | RawAllocOpKind::AllocZeroed => 2,
        RawAllocOpKind::Realloc => 4,
        RawAllocOpKind::Dealloc => 3,
    };
    (arg_count == expected_arity).then_some(kind)
}

/// Extracts the canonical [`PtrWorldPartitionSummary`] contribution of one single item.
pub fn extract_single_item_ptr_world<F: Borrow<Func>>(
    name: &JsName,
    items: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    roots: &BTreeSet<JsName>,
    skip: &PtrSkipContext<'_>,
) -> PtrWorldPartitionSummary {
    let mut summary = PtrWorldPartitionSummary::default();
    let func_opt = funcs
        .get(name)
        .and_then(|r| r.as_ref().ok())
        .map(Borrow::borrow);
    extract_one_item_resolved_into(name, items, func_opt, roots, skip, &mut summary);
    summary
}

/// Extracts the canonical, partition-local [`PtrWorldPartitionSummary`] for `reachable` items.
///
/// Used identically by both monolithic linking and ThinLTO Stage 1.
pub fn extract_partition_ptr_world<F: Borrow<Func>>(
    items: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    reachable: &BTreeSet<JsName>,
    roots: &BTreeSet<JsName>,
    skip: &PtrSkipContext<'_>,
) -> PtrWorldPartitionSummary {
    let workers = crate::par::num_threads();
    if workers <= 1 || reachable.len() <= 1 {
        let mut summary = PtrWorldPartitionSummary::default();
        for name in reachable {
            let func_opt = funcs
                .get(name)
                .and_then(|r| r.as_ref().ok())
                .map(Borrow::borrow);
            extract_one_item_resolved_into(name, items, func_opt, roots, skip, &mut summary);
        }
        return summary;
    }

    let mut work: Vec<(&JsName, Option<&Func>)> = reachable
        .iter()
        .map(|name| {
            let func_opt = funcs
                .get(name)
                .and_then(|r| r.as_ref().ok())
                .map(Borrow::borrow);
            (name, func_opt)
        })
        .collect();
    work.sort_by(|a, b| {
        let weight = |f: Option<&Func>| -> usize {
            f.map_or(0, |func| {
                func.blocks.iter().map(|blk| blk.plain_ops.len() + 2).sum()
            })
        };
        weight(b.1).cmp(&weight(a.1)).then_with(|| a.0.cmp(b.0))
    });
    let n_chunks = (workers * 4).clamp(1, work.len());
    let mut chunks: Vec<Vec<(&JsName, Option<&Func>)>> =
        (0..n_chunks).map(|_| Vec::new()).collect();
    for (i, entry) in work.into_iter().enumerate() {
        chunks[i % n_chunks].push(entry);
    }
    let partials = crate::par::map(&chunks, |chunk| {
        let mut local = PtrWorldPartitionSummary::default();
        for &(name, func_opt) in chunk {
            extract_one_item_resolved_into(name, items, func_opt, roots, skip, &mut local);
        }
        local
    });
    let mut summary = PtrWorldPartitionSummary::default();
    for partial in &partials {
        summary.merge(partial);
    }
    summary
}

fn extract_one_item_resolved_into(
    name: &JsName,
    items: &BTreeMap<JsName, LinkItem>,
    func_opt: Option<&Func>,
    roots: &BTreeSet<JsName>,
    skip: &PtrSkipContext<'_>,
    summary: &mut PtrWorldPartitionSummary,
) {
    let Some(item) = items.get(name) else {
        return;
    };
    if let Some(heap) = skip.heap {
        if heap.skips_hook(Some(item)) {
            return;
        }
    }
    match item.kind {
        ItemKind::Vtable => extract_vtable_into(item, summary),
        ItemKind::Static => extract_static_into(name, item, items, summary),
        ItemKind::Fn => extract_fn_into(name, item, items, func_opt, roots, skip, summary),
        ItemKind::Alloc | ItemKind::Const | ItemKind::Import => {}
    }
}

fn extract_vtable_into(item: &LinkItem, summary: &mut PtrWorldPartitionSummary) {
    let Some(Body::Vtable(vt)) = item.jir.body() else {
        return;
    };
    if let Some(drop_ref) = vt.drop_in_place {
        summary.add_edge(
            PtrNode::FnParam {
                item: drop_ref.item,
                param_idx: 0,
            },
            PtrNode::DynVtableSlot {
                trait_def: vt.trait_def(),
                vtable_slot: 0,
                slot: IndirectSlot::Param(0),
            },
        );
    }
    for (idx, method) in vt.methods.iter().enumerate() {
        if let VtableMethod::Method(mref) = method {
            let vslot = 3 + idx as u32;
            summary
                .vtable_methods
                .insert((vt.trait_def(), vslot, mref.item));
        }
    }
}

fn extract_static_into(
    name: &JsName,
    item: &LinkItem,
    items: &BTreeMap<JsName, LinkItem>,
    summary: &mut PtrWorldPartitionSummary,
) {
    let snode = PtrNode::Static {
        name_hash: static_name_hash(name.as_str()),
    };
    let (Some(Body::Static(sb)), Some(interns)) = (item.jir.body(), item.jir.interns()) else {
        summary.add_flags(
            snode,
            ComponentFlags::from_bits(ComponentFlags::HAS_W1_SOURCE),
        );
        return;
    };
    let table = &interns.types;
    let w2_eligible = !sb.mutable
        && table.is_indirect(sb.ty)
        && encode_w2_static_bytes(table, &sb.init, sb.ty).is_some();
    if w2_eligible {
        summary.add_flags(
            snode,
            ComponentFlags::from_bits(ComponentFlags::W2_ELIGIBLE_STATIC),
        );
    } else {
        summary.add_flags(
            snode,
            ComponentFlags::from_bits(ComponentFlags::HAS_W1_SOURCE),
        );
    }
    let mut sdefs = BTreeSet::new();
    collect_struct_defs_in_ty(table, sb.ty, &mut sdefs);
    for d in sdefs {
        summary.record_struct_node(d, snode);
    }
    let _ = visit_const_tree_refs(&sb.init, &mut |cref| {
        if let ConstTreeRef::Global(GlobalReference::Static(sref))
        | ConstTreeRef::StaticAccess(sref) = cref
        {
            if let Some(sname) = interns.str(sref.link_name) {
                summary.add_edge(
                    snode,
                    PtrNode::Static {
                        name_hash: static_name_hash(sname),
                    },
                );
            }
        }
        ControlFlow::<()>::Continue(())
    });
    wire_static_const_fn_ptrs(&sb.init, sb.ty, interns, items, summary);
}

fn summary_connect_fn_own_sig(
    fn_item: ItemId,
    target_table: &TypeTable,
    sig_args: &[TypeId],
    sig_ret: TypeId,
    summary: &mut PtrWorldPartitionSummary,
) {
    let mut own_memo = BTreeMap::new();
    let sh = types::sig_types_structural_hash(target_table, sig_args, sig_ret);
    for (pi, &arg_ty) in sig_args.iter().enumerate() {
        if ty_may_carry_ptr(target_table, arg_ty, &mut own_memo) {
            if let Ok(idx) = u16::try_from(pi) {
                summary.add_edge(
                    PtrNode::FnParam {
                        item: fn_item,
                        param_idx: idx,
                    },
                    PtrNode::IndirectSig {
                        sig_hash: sh,
                        slot: IndirectSlot::Param(idx),
                    },
                );
            }
        }
    }
    if ty_may_carry_ptr(target_table, sig_ret, &mut own_memo) {
        summary.add_edge(
            PtrNode::FnRet { item: fn_item },
            PtrNode::IndirectSig {
                sig_hash: sh,
                slot: IndirectSlot::Ret,
            },
        );
    }
}

fn summary_taint_fn_item_opaque(
    fn_item: ItemId,
    target_table: &TypeTable,
    sig_args: &[TypeId],
    sig_ret: TypeId,
    summary: &mut PtrWorldPartitionSummary,
) {
    let mut own_memo = BTreeMap::new();
    for (pi, &arg_ty) in sig_args.iter().enumerate() {
        if ty_may_carry_ptr(target_table, arg_ty, &mut own_memo) {
            if let Ok(idx) = u16::try_from(pi) {
                summary.add_edge(
                    PtrNode::FnParam {
                        item: fn_item,
                        param_idx: idx,
                    },
                    PtrNode::OpaqueExternal,
                );
            }
        }
    }
    if ty_may_carry_ptr(target_table, sig_ret, &mut own_memo) {
        summary.add_edge(PtrNode::FnRet { item: fn_item }, PtrNode::OpaqueExternal);
    }
}

fn wire_static_const_fn_ref(
    fref: &mires_object::jir::DirectItemRef,
    cur_ty_opt: Option<TypeId>,
    interns: &Interns,
    items: &BTreeMap<JsName, LinkItem>,
    memo: &mut BTreeMap<TypeId, bool>,
    summary: &mut PtrWorldPartitionSummary,
) {
    let table = &interns.types;
    let own_sig = interns
        .str(fref.link_name)
        .and_then(|n| items.fn_sig_by_name(n, table))
        .or_else(|| items.fn_sig_by_id(fref.item, table));
    if let Some((ft, fa, fr)) = own_sig {
        summary_connect_fn_own_sig(fref.item, ft, fa, fr, summary);
    }
    let matched_fn_ty = cur_ty_opt
        .and_then(|cur_ty| table.get(table.peeled(cur_ty)))
        .and_then(|d| match &d.kind {
            TypeKind::FnPtr { sig } | TypeKind::FnDef { sig, .. } => interns.sig(*sig),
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
            | TypeKind::Dynamic { .. }
            | TypeKind::Closure { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Foreign(_) => None,
        });
    if let Some(call_sig) = matched_fn_ty {
        let call_sh = types::sig_structural_hash(table, call_sig);
        let mut own_memo = BTreeMap::new();
        let max_params = own_sig
            .map_or(0, |(_, fa, _)| fa.len())
            .max(call_sig.inputs.len());
        for pi in 0..max_params {
            let Ok(idx) = u16::try_from(pi) else { break };
            let call_carries = call_sig
                .inputs
                .get(pi)
                .is_some_and(|&t| ty_may_carry_ptr(table, t, memo));
            match own_sig {
                Some((ft, fa, _)) => {
                    let own_carries = fa
                        .get(pi)
                        .is_some_and(|&t| ty_may_carry_ptr(ft, t, &mut own_memo));
                    match (own_carries, call_carries) {
                        (true, true) => summary.add_edge(
                            PtrNode::FnParam {
                                item: fref.item,
                                param_idx: idx,
                            },
                            PtrNode::IndirectSig {
                                sig_hash: call_sh,
                                slot: IndirectSlot::Param(idx),
                            },
                        ),
                        (true, false) => summary.add_edge(
                            PtrNode::FnParam {
                                item: fref.item,
                                param_idx: idx,
                            },
                            PtrNode::OpaqueExternal,
                        ),
                        (false, true) => summary.add_edge(
                            PtrNode::IndirectSig {
                                sig_hash: call_sh,
                                slot: IndirectSlot::Param(idx),
                            },
                            PtrNode::OpaqueExternal,
                        ),
                        (false, false) => {}
                    }
                }
                None => {
                    if call_carries {
                        summary.add_edge(
                            PtrNode::FnParam {
                                item: fref.item,
                                param_idx: idx,
                            },
                            PtrNode::IndirectSig {
                                sig_hash: call_sh,
                                slot: IndirectSlot::Param(idx),
                            },
                        );
                    }
                }
            }
        }
        let call_ret_carries = ty_may_carry_ptr(table, call_sig.output, memo);
        match own_sig {
            Some((ft, _, fr)) => {
                let own_ret_carries = ty_may_carry_ptr(ft, fr, &mut own_memo);
                match (own_ret_carries, call_ret_carries) {
                    (true, true) => summary.add_edge(
                        PtrNode::FnRet { item: fref.item },
                        PtrNode::IndirectSig {
                            sig_hash: call_sh,
                            slot: IndirectSlot::Ret,
                        },
                    ),
                    (true, false) => summary
                        .add_edge(PtrNode::FnRet { item: fref.item }, PtrNode::OpaqueExternal),
                    (false, true) => summary.add_edge(
                        PtrNode::IndirectSig {
                            sig_hash: call_sh,
                            slot: IndirectSlot::Ret,
                        },
                        PtrNode::OpaqueExternal,
                    ),
                    (false, false) => {}
                }
            }
            None => {
                if call_ret_carries {
                    summary.add_edge(
                        PtrNode::FnRet { item: fref.item },
                        PtrNode::IndirectSig {
                            sig_hash: call_sh,
                            slot: IndirectSlot::Ret,
                        },
                    );
                }
            }
        }
    } else if let Some((ft, fa, fr)) = own_sig {
        // Static holds a function pointer inside an untyped/union/transmuted slot:
        // fail closed so World-2 pointers cannot cross an untracked signature.
        summary_taint_fn_item_opaque(fref.item, ft, fa, fr, summary);
    }
}

/// Connects any function references embedded inside a static initializer to the `IndirectSig`
/// of their declared `FnPtr` slot type (matching `LocalUfBuilder::wire_const_fn_ptrs`).
fn wire_static_const_fn_ptrs(
    init: &ConstTree,
    root_ty: TypeId,
    interns: &Interns,
    items: &BTreeMap<JsName, LinkItem>,
    summary: &mut PtrWorldPartitionSummary,
) {
    let table = &interns.types;
    let mut memo = BTreeMap::new();
    let mut stack: Vec<(&ConstTree, Option<TypeId>, u8)> = vec![(init, Some(root_ty), 0)];
    while let Some((cur_tree, cur_ty_opt, depth)) = stack.pop() {
        if depth > 24 {
            let _ = visit_const_tree_refs(cur_tree, &mut |cref| {
                if let ConstTreeRef::Global(GlobalReference::Function(fref)) = cref {
                    let own_sig = interns
                        .str(fref.link_name)
                        .and_then(|n| items.fn_sig_by_name(n, table))
                        .or_else(|| items.fn_sig_by_id(fref.item, table));
                    if let Some((ft, fa, fr)) = own_sig {
                        summary_connect_fn_own_sig(fref.item, ft, fa, fr, summary);
                        summary_taint_fn_item_opaque(fref.item, ft, fa, fr, summary);
                    }
                }
                ControlFlow::<()>::Continue(())
            });
            continue;
        }
        match cur_tree {
            ConstTree::Global {
                target: GlobalReference::Function(fref),
                ..
            } => {
                wire_static_const_fn_ref(fref, cur_ty_opt, interns, items, &mut memo, summary);
            }
            ConstTree::Aggregate(fields) => {
                if let Some(cur_ty) = cur_ty_opt {
                    if let Some(desc) = table.get(cur_ty) {
                        if let Some(inner) = desc.js.transparent {
                            if let TypeKind::Adt {
                                kind:
                                    AdtKind::Struct {
                                        fields: sfields, ..
                                    },
                                ..
                            } = &desc.kind
                            {
                                if fields.len() == sfields.len() {
                                    if let Some(sub) = fields.get(inner.field.as_usize()) {
                                        stack.push((sub, Some(inner.ty), depth + 1));
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                    if let Some(desc) = table.get(table.peeled(cur_ty)) {
                        match &desc.kind {
                            TypeKind::Adt {
                                kind:
                                    AdtKind::Struct {
                                        fields: sfields, ..
                                    },
                                ..
                            } if fields.len() == sfields.len() => {
                                for (ftree, sf) in fields.iter().zip(sfields) {
                                    stack.push((ftree, Some(sf.ty), depth + 1));
                                }
                                continue;
                            }
                            TypeKind::Tuple(elems) if fields.len() == elems.len() => {
                                for (ftree, &fty) in fields.iter().zip(elems) {
                                    stack.push((ftree, Some(fty), depth + 1));
                                }
                                continue;
                            }
                            TypeKind::Array { element, .. } => {
                                for ftree in fields {
                                    stack.push((ftree, Some(*element), depth + 1));
                                }
                                continue;
                            }
                            TypeKind::Closure { upvars, .. }
                            | TypeKind::CoroutineClosure { upvars, .. }
                                if fields.len() == upvars.len() =>
                            {
                                for (ftree, &uty) in fields.iter().zip(upvars) {
                                    stack.push((ftree, Some(uty), depth + 1));
                                }
                                continue;
                            }
                            TypeKind::Adt { .. }
                            | TypeKind::Tuple(_)
                            | TypeKind::Closure { .. }
                            | TypeKind::CoroutineClosure { .. }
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
                for ftree in fields {
                    stack.push((ftree, None, depth + 1));
                }
            }
            ConstTree::Variant { variant, fields } => {
                if let Some(cur_ty) = cur_ty_opt {
                    if let Some(TypeKind::Adt {
                        kind: AdtKind::Enum { variants, .. },
                        ..
                    }) = table.get(table.peeled(cur_ty)).map(|d| &d.kind)
                    {
                        if let Some(vdesc) = variants.get(*variant) {
                            if fields.len() == vdesc.fields.len() {
                                for (ftree, sf) in fields.iter().zip(&vdesc.fields) {
                                    stack.push((ftree, Some(sf.ty), depth + 1));
                                }
                                continue;
                            }
                        }
                    }
                }
                for ftree in fields {
                    stack.push((ftree, None, depth + 1));
                }
            }
            ConstTree::Reference(inner) => {
                let pt = cur_ty_opt.and_then(|ty| value::pointee_of(table, ty));
                stack.push((inner, pt, depth + 1));
            }
            ConstTree::Slice(elems) => {
                let el_ty = cur_ty_opt
                    .and_then(|ty| value::pointee_of(table, ty))
                    .and_then(|pt| {
                        if let Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) =
                            table.get(table.peeled(pt)).map(|d| &d.kind)
                        {
                            Some(*e)
                        } else {
                            None
                        }
                    });
                for e in elems {
                    stack.push((e, el_ty, depth + 1));
                }
            }
            ConstTree::ConstSlot { elements, .. } => {
                let pt = cur_ty_opt.and_then(|ty| value::pointee_of(table, ty));
                for e in elements {
                    stack.push((e, pt, depth + 1));
                }
            }
            ConstTree::Dyn { data, concrete, .. } => stack.push((data, Some(*concrete), depth + 1)),
            ConstTree::Unit
            | ConstTree::Scalar { .. }
            | ConstTree::Str(_)
            | ConstTree::Address(_)
            | ConstTree::SliceAddress { .. }
            | ConstTree::StaticField { .. }
            | ConstTree::StaticSlice { .. }
            | ConstTree::Global {
                target: GlobalReference::Static(_) | GlobalReference::Type(_),
                ..
            } => {}
        }
    }
}

fn extract_fn_into(
    name: &JsName,
    item: &LinkItem,
    items: &BTreeMap<JsName, LinkItem>,
    func_opt: Option<&Func>,
    roots: &BTreeSet<JsName>,
    skip: &PtrSkipContext<'_>,
    summary: &mut PtrWorldPartitionSummary,
) {
    let (Some(func), Some(interns)) = (func_opt, item.jir.interns()) else {
        // Non-JIR JS fallback body or declined function: mark opaque fallback if live.
        if !item.js.is_empty() || item.synthesized.is_some() {
            if let (Some(item_id), Some(sig)) = (item.jir.body_item_id(), item.jir.fn_signature()) {
                summary.has_opaque_fallback = true;
                for pi in 0..sig.arguments.len() {
                    if let Ok(idx) = u16::try_from(pi) {
                        summary.add_edge(
                            PtrNode::FnParam {
                                item: item_id,
                                param_idx: idx,
                            },
                            PtrNode::OpaqueExternal,
                        );
                    }
                }
                summary.add_edge(PtrNode::FnRet { item: item_id }, PtrNode::OpaqueExternal);
            }
        }
        return;
    };

    let table = &interns.types;
    let mut memo = BTreeMap::new();
    let item_id = func.item;
    let param_count = u16::try_from(func.params().len()).unwrap_or(u16::MAX);
    summary.record_item(item_id, param_count);

    let out = LocalUfBuilder::build(item_id, func, interns, items, skip, &mut memo, true);
    let mut uf = out.uf;
    let stored_ptr_deps = out.stored_ptr_deps;
    let w2_const_slot_statics = out.w2_const_slot_statics;

    // Exported / root functions expose pointer-typed params and return to the host.
    let is_export_or_root = roots.contains(name)
        || matches!(
            item.jir.semantic(),
            Some(
                BodySemantic::JsExport
                    | BodySemantic::JsExportUnchecked
                    | BodySemantic::JsExportOut
                    | BodySemantic::JsMarshalToJs
                    | BodySemantic::JsMarshalFromJs
            )
        );
    if is_export_or_root {
        taint_export_or_root_fn(item_id, func, table, &mut memo, &mut uf);
    }

    emit_local_uf_summary(
        item_id,
        param_count,
        &mut uf,
        &stored_ptr_deps,
        &w2_const_slot_statics,
        summary,
    );
}

fn taint_export_or_root_fn(
    item_id: ItemId,
    func: &Func,
    table: &TypeTable,
    memo: &mut BTreeMap<TypeId, bool>,
    uf: &mut LocalUf,
) {
    for (pi, &p) in func.params().iter().enumerate() {
        if func.ty(p).is_some_and(|t| ty_may_carry_ptr(table, t, memo)) {
            if let Ok(idx) = u16::try_from(pi) {
                uf.link_node(
                    uf.val(p),
                    PtrNode::FnParam {
                        item: item_id,
                        param_idx: idx,
                    },
                );
                uf.link_node(uf.val(p), PtrNode::OpaqueExternal);
            }
        }
    }
    if ty_may_carry_ptr(table, func.sig.result, memo) {
        let ret_id = uf.canonical(PtrNode::FnRet { item: item_id });
        let opq_id = uf.canonical(PtrNode::OpaqueExternal);
        uf.union(ret_id, opq_id);
    }
}

fn emit_local_uf_summary(
    item_id: ItemId,
    param_count: u16,
    uf: &mut LocalUf,
    stored_ptr_deps: &[(LocalNodeId, LocalNodeId)],
    w2_const_slot_statics: &BTreeSet<PtrNode>,
    summary: &mut PtrWorldPartitionSummary,
) {
    let mut dep_roots: BTreeSet<LocalNodeId> = BTreeSet::new();
    for &(outer_id, inner_id) in stored_ptr_deps {
        dep_roots.insert(uf.find(outer_id));
        dep_roots.insert(uf.find(inner_id));
    }
    let mut class_roots: BTreeSet<LocalNodeId> = BTreeSet::new();
    for idx in uf.indices() {
        class_roots.insert(uf.find(idx));
    }
    let mut next_local_id = 0u32;
    let mut root_to_rep: BTreeMap<LocalNodeId, PtrNode> = BTreeMap::new();
    for root in class_roots {
        let (flags, mut cnodes, structs) = uf.take_class_data(root);
        cnodes.sort();
        cnodes.dedup();
        let rep = if let Some(&first) = cnodes.first() {
            for &other in &cnodes[1..] {
                summary.add_edge(first, other);
            }
            first
        } else if !flags.is_empty() || !structs.is_empty() || dep_roots.contains(&root) {
            let lid = next_local_id;
            next_local_id += 1;
            PtrNode::LocalClass {
                item: item_id,
                local_id: lid,
            }
        } else {
            continue;
        };
        root_to_rep.insert(root, rep);
        summary.add_flags(rep, flags);
        summary.record_item_node(item_id, param_count, rep);
        for def in structs {
            summary.record_struct_node(def, rep);
        }
    }
    for &(outer_id, inner_id) in stored_ptr_deps {
        let outer_r = uf.find(outer_id);
        let inner_r = uf.find(inner_id);
        if let (Some(&outer_rep), Some(&inner_rep)) =
            (root_to_rep.get(&outer_r), root_to_rep.get(&inner_r))
        {
            summary.add_stored_ptr_dep(outer_rep, inner_rep);
        }
    }
    for &snode in w2_const_slot_statics {
        summary.add_flags(
            snode,
            ComponentFlags::from_bits(ComponentFlags::W2_ELIGIBLE_STATIC),
        );
    }
}

/// Dense index of a function-local equivalence class during Phase-C resolution.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
struct LocalClassId(u32);

impl Idx for LocalClassId {
    fn new(idx: usize) -> Self {
        Self(u32::try_from(idx).expect("LocalClassId overflows u32"))
    }

    fn index(self) -> usize {
        self.0 as usize
    }
}

/// Resolves per-`ValueId` and per-alloc-site summaries for `func` during Phase C lowering.
///
/// Works identically before or after Phase O (`inline`, `sroa`, `abi_flat`).
pub(super) fn resolve_func_ptr_world<I: PtrItemLookup>(
    plan: &PtrWorldPlan,
    item_id: ItemId,
    func: &Func,
    interns: &Interns,
    items: &I,
    heap: &HeapPlan,
) -> FnPtrWorld {
    let table = &interns.types;
    let mut memo = BTreeMap::new();
    let skip = PtrSkipContext::from_heap(heap);

    let known_item = plan.item_summaries.get(&item_id).copied();
    let param_nodes_aligned =
        known_item.is_some_and(|(pc, _)| usize::from(pc) == func.params().len());

    let out = LocalUfBuilder::build(
        item_id,
        func,
        interns,
        items,
        &skip,
        &mut memo,
        param_nodes_aligned,
    );
    let mut uf = out.uf;
    let stored_ptr_deps = out.stored_ptr_deps;

    let mut class_roots: BTreeSet<LocalNodeId> = BTreeSet::new();
    for idx in uf.indices() {
        class_roots.insert(uf.find(idx));
    }

    // If `abi_flat` changed parameter arity (or `item_id` is a synthetic clone), seed pointer
    // params with the item's pre-flattening join summary (or `opaque_summary` if unknown).
    let fallback_param_summary = known_item
        .map(|(_, s)| s)
        .unwrap_or_else(|| plan.opaque_summary());

    let mut unaligned_param_roots: BTreeSet<LocalNodeId> = BTreeSet::new();
    if !param_nodes_aligned {
        for &p in func.params() {
            if func
                .ty(p)
                .is_some_and(|t| ty_may_carry_ptr(table, t, &mut memo))
            {
                unaligned_param_roots.insert(uf.find(uf.val(p)));
            }
        }
    }

    let mut root_to_class: IndexVec<LocalNodeId, Option<LocalClassId>> =
        IndexVec::from_elem(None, uf.len());
    let mut class_to_root: IndexVec<LocalClassId, LocalNodeId> =
        IndexVec::with_capacity(class_roots.len());
    let mut class_summaries: IndexVec<LocalClassId, ComponentSummary> =
        IndexVec::with_capacity(class_roots.len());

    for root in class_roots {
        let mut final_s = resolve_local_class_summary(
            plan,
            &uf,
            root,
            unaligned_param_roots.contains(&root),
            fallback_param_summary,
        );
        apply_int_to_ptr_w2_guard(&mut final_s, plan.any_world2_linear, plan.config);
        let cid = class_summaries.push(final_s);
        let rcid = class_to_root.push(root);
        debug_assert_eq!(cid, rcid);
        root_to_class[root] = Some(cid);
    }

    if !stored_ptr_deps.is_empty() {
        let initial_not_w2: IndexVec<LocalClassId, bool> = class_summaries
            .iter()
            .map(|s| !s.world.is_world2_linear())
            .collect();
        let class_deps = stored_ptr_deps.iter().filter_map(|&(outer_id, inner_id)| {
            let outer_r = uf.find(outer_id);
            let inner_r = uf.find(inner_id);
            Some((root_to_class[outer_r]?, root_to_class[inner_r]?))
        });
        let final_not_w2 = propagate_non_world2(initial_not_w2, class_deps);
        for (cid, &is_not_w2) in final_not_w2.iter_enumerated() {
            if is_not_w2 && class_summaries[cid].world.is_world2_linear() {
                let root = class_to_root[cid];
                let s = &mut class_summaries[cid];
                let mut downgraded_flags = uf.flags_of(root);
                downgraded_flags.set(ComponentFlags::HAS_UNSUPPORTED_W2_OP);
                downgraded_flags.set_if(ComponentFlags::MAY_BE_RAW_ALLOC, s.may_be_raw_alloc);
                downgraded_flags.set_if(ComponentFlags::HAS_INT_TO_PTR, s.has_int_to_ptr);
                downgraded_flags.set_if(ComponentFlags::TOUCHES_RAW_BYTES, s.touches_raw_bytes);
                let touched_opaque = uf
                    .nodes_of(root)
                    .iter()
                    .any(|n| matches!(n, PtrNode::OpaqueExternal));
                *s = classify_flags(downgraded_flags, touched_opaque, plan.config, false);
                apply_int_to_ptr_w2_guard(s, plan.any_world2_linear, plan.config);
            }
        }
    }

    let mut val_summaries = IndexVec::with_capacity(func.values.len());
    let mut func_join = ComponentSummary::pure_world1();
    for v_idx in 0..func.values.len() {
        let vid = ValueId::new(v_idx);
        let root = uf.find(uf.val(vid));
        let s = root_to_class[root]
            .map(|cid| class_summaries[cid])
            .unwrap_or_else(ComponentSummary::pure_world1);
        val_summaries.push(s);
        if func
            .ty(vid)
            .is_some_and(|t| ty_may_carry_ptr(table, t, &mut memo))
        {
            func_join = func_join.join(s);
        }
    }
    let mut cell_summaries = IndexVec::with_capacity(func.cells.len());
    for c_idx in 0..func.cells.len() {
        let cid = CellId::new(c_idx);
        let root = uf.find(uf.cell(cid));
        let s = root_to_class[root]
            .map(|lcid| class_summaries[lcid])
            .unwrap_or_else(ComponentSummary::pure_world1);
        cell_summaries.push(s);
        if ty_may_carry_ptr(table, func.cells[cid].ty, &mut memo) {
            func_join = func_join.join(s);
        }
    }
    if let Some((_, item_s)) = known_item {
        func_join = func_join.join(item_s);
    }

    FnPtrWorld {
        val_summaries,
        cell_summaries,
        func_join,
        default_summary: func_join,
    }
}

fn resolve_local_class_summary(
    plan: &PtrWorldPlan,
    uf: &LocalUf,
    root: LocalNodeId,
    is_unaligned_param: bool,
    fallback_param_summary: ComponentSummary,
) -> ComponentSummary {
    let flags = uf.flags_of(root);
    let mut acc: Option<ComponentSummary> = None;
    let mut touched_opaque = false;
    for node in uf.nodes_of(root) {
        if matches!(node, PtrNode::OpaqueExternal) {
            touched_opaque = true;
        }
        if let Some(s) = plan.node_summary(node) {
            acc = Some(match acc {
                Some(prev) => prev.join(s),
                None => s,
            });
        }
    }
    if is_unaligned_param {
        acc = Some(match acc {
            Some(prev) => prev.join(fallback_param_summary),
            None => fallback_param_summary,
        });
    }
    let mut local_s = classify_flags(flags, touched_opaque, plan.config, false);
    match acc {
        Some(prev) => {
            // A callee receiving a solved `World2Linear` or `scalar_only_raw_alloc` parameter
            // has no local raw-alloc site, so `local_s` classifies as `World1Managed`. Joining
            // `World2Linear` with `World1Managed` would spuriously downgrade it to
            // `MixedStraddling`. Only degrade when a disqualifying local flag appeared.
            let keep_w2 = prev.world.is_world2_linear()
                && !touched_opaque
                && !flags.has(
                    ComponentFlags::HAS_W1_SOURCE
                        | ComponentFlags::HAS_NON_LINEAR_POINTEE
                        | ComponentFlags::HAS_UNSUPPORTED_W2_OP,
                )
                && (!flags.has(ComponentFlags::HAS_BYTE_DEREF)
                    || plan.config.global_byte_view.raw_byte_derefs());
            let keep_raw_u8 = prev.scalar_only_raw_alloc
                && !touched_opaque
                && !flags.has(ComponentFlags::HAS_NON_NUMERIC_RAW_U8_POINTEE);
            // Conversely, if the whole-program solver already downgraded `prev` out of
            // `World2Linear` (e.g. via cross-component `stored_ptr_deps` or cross-function
            // `has_w1_source`), a purely local `World2Linear` classification must not inject
            // `needs_w2_guard: true` into `prev` under `World2Mode::Off`.
            if !prev.world.is_world2_linear() && local_s.world.is_world2_linear() {
                let mut downgraded = flags;
                downgraded.set(ComponentFlags::HAS_UNSUPPORTED_W2_OP);
                local_s = classify_flags(downgraded, touched_opaque, plan.config, false);
            }
            let mut merged = prev.join(local_s);
            if keep_w2 {
                merged.world = PtrWorldKind::World2Linear;
                merged.byte_view = ComponentByteView::ProxyFreeElideScalar;
                merged.scalar_only_raw_alloc = false;
            } else if keep_raw_u8 {
                merged.scalar_only_raw_alloc = true;
            }
            merged
        }
        None => local_s,
    }
}
