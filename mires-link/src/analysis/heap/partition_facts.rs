//! Partition-cacheable per-partition heap & byte-view facts and deterministic whole-program
//! solver for [`ByteViewPlan`] and [`HeapAnalysis`].
//!
//! Each partition scans ONLY its own items (without decoding sibling partitions' JIR bodies or
//! `Func`s) into a compact, deterministic, postcard-serializable [`PartitionHeapFacts`] blob.
//! Merging all partitions' facts in [`solve_heap_and_byte_views_from_partition_facts`] reproduces
//! whole-program [`crate::analysis::byte_views::analyze_reachable`] and
//! [`super::analyze_reachable_with_str_prov_and_pod_flat_ex`] decisions, while flagging
//! `needs_tier_a_isolation` when exact inter-procedural Tier-A isolation verification is needed.

use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::hash::{BuildHasher, Hash, Hasher};
use std::ops::ControlFlow;

use crate::jir::decline::Decline;
use mires_jir_ssa::repr::{Func, OpKind, RCallee};
use mires_object::item::AllocatorProvider;
use mires_object::jir::hash::Hasher128;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    Body, BodySemantic, CallSemantic, CastKind, ConstTree, DefinitionId, DropGlue,
    StandardOperation,
};
use mires_object::jir::types::{
    AdtKind, BoundaryKind, FloatWidth, IntWidth, RepresentationCandidate, TypeId, TypeKind,
};
use mires_object::object::ItemKind;

use crate::analysis::byte_views::{
    analyze_func_for_partition_with_raw_alloc, collect_unsize_vtable_keys,
    intrinsic_never_uses_fallback, reachable_blocks, solve_catch_unwind_trampolines,
    solve_raw_alloc_initialized, ByteViewHazard, ByteViewPlan, CallSiteHandling, RawAllocCallSite,
    RawAllocCarrier, RawAllocFnSummary,
};
use crate::analysis::ptr_world::{
    extract_single_item_ptr_world, solve_ptr_world, PtrNode, PtrSkipContext,
    PtrWorldPartitionSummary, PtrWorldSolveConfig,
};
use crate::analysis::reach::{self, InterceptedOpPolicy};
use crate::analysis::std_index::{visit_const_tree_refs, ConstTreeRef};
use crate::analysis::type_escape::{InternsKey, TrackedSet, TypeTableKey};
use crate::item::{JsName, LinkItem};
use crate::lower::js::value;
use crate::opts::Opts;
use crate::plan::native_types::NativeBody;
use crate::plan::pod_flat::PodFlatPlan;

use super::addr_free::{
    extract_func_addr_free_ref_param_summaries, extract_func_offset0_only_param_summaries,
    extract_vtable_addr_free_param_summaries,
    solve_addr_free_ref_params_from_summaries_with_vtables,
    solve_offset0_only_params_from_summaries, AddrFreeParamSummary, AddrFreeUnsizeDep,
    Offset0CallDep, Offset0ParamSummary, SolvedAddrFreeRefParams, DEEP_PARAM0_SLOT,
    UNSIZE_VTABLE_DEEP_BIT, UNSIZE_VTABLE_DIRECT_BIT,
};
use super::boxes::{
    apply_pending_field_slot_borrows, extract_func_field_ref_param_summaries,
    scan_func_for_boxes_partition, solve_safe_field_ref_params_from_summaries, zst_key_of,
    BoxFinalizeCtx, BoxScanAcc, BoxedSet, FieldRefCallDep, FieldRefParamSummary, FieldSlotKey,
    PendingFieldSlotBorrow,
};
use super::containers::{
    arr_global_vec_ty, collect_embedded_arr_vecs, collect_unowned_vec_consumers,
    collect_vec_internals_uses, drop_targets_native_string, drop_targets_noop_native_vec,
    func_uses_string_internals, is_global_vec_drop_glue, is_noop_global_vec_drop_glue,
    is_raw_vec_drop_glue, is_string_drop_glue, rc_alloc_slice_item_tys,
    scan_func_for_packed_arr_vecs_cached, vec_item_ty, vec_resize_is_ta, EmbeddedArrVecCache,
};
use super::isolation::{collect_func_rc_retyped_types, func_has_byte_retype_candidate};
use super::{
    dead_inline_intrinsic_fallbacks, debug_enabled, debug_verbose, is_global_alloc_impl_item,
    is_raw_alloc_shim_name, is_rc_or_sync_item, item_std_op, non_adt_box_key,
    scan_func_for_int_to_ptr, scan_func_for_world2_flags, AddrFreeRefParams, HeapAnalysis,
    HeapPlan, HeapPlanExt, NonAdtBoxKey, NonAdtElemKey, RawAllocReach, TypedHeapMode, World2Demand,
    World2FuncFlags, World2Mode, ZstKey,
};

const FAST_HASH_K: u64 = 0x517c_c1b7_2722_0a95;

#[derive(Clone, Copy, Default)]
struct FastBuildHasher;

struct FastHasher(u64);

impl BuildHasher for FastBuildHasher {
    type Hasher = FastHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FastHasher(0)
    }
}

impl FastHasher {
    #[inline]
    fn mix(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(FAST_HASH_K);
    }
}

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let (chunks, rem) = bytes.as_chunks::<8>();
        for &chunk in chunks {
            self.mix(u64::from_le_bytes(chunk));
        }
        if !rem.is_empty() {
            let mut tail = 0u64;
            for (i, &b) in rem.iter().enumerate() {
                tail |= u64::from(b) << (i * 8);
            }
            self.mix(tail);
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.mix(u64::from(i));
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.mix(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.mix(i);
    }

    #[inline]
    fn write_u128(&mut self, i: u128) {
        self.mix(i as u64);
        self.mix((i >> 64) as u64);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.mix(i as u64);
    }
}

/// Lookup-only deterministic hash map (never iterated for ordered output; materialized into sorted
/// `BTreeMap`/`BTreeSet`/`Vec` before any ordered traversal).
type FastMap<K, V> = HashMap<K, V, FastBuildHasher>;
/// Lookup-only deterministic hash set (never iterated for ordered output; materialized into sorted
/// `BTreeSet`/`Vec` before any ordered traversal).
type FastSet<K> = HashSet<K, FastBuildHasher>;

#[derive(Clone, Copy, Eq, PartialEq)]
struct HashZstKey(ZstKey);

impl Hash for HashZstKey {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        match self.0 {
            ZstKey::Unit => state.write_u8(0),
            ZstKey::Adt(d) => {
                state.write_u8(1);
                d.hash(state);
            }
            ZstKey::Array0 => state.write_u8(2),
            ZstKey::Other => state.write_u8(3),
        }
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
struct HashFieldSlotKey(FieldSlotKey);

impl Hash for HashFieldSlotKey {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        match self.0 {
            FieldSlotKey::Int(w, signed) => {
                state.write_u8(if signed { 1 } else { 0 });
                state.write_u32(encode_int_width(w));
            }
            FieldSlotKey::Float(w) => {
                state.write_u8(2);
                state.write_u32(encode_float_width(w));
            }
            FieldSlotKey::Bool => state.write_u8(3),
            FieldSlotKey::Char => state.write_u8(4),
            FieldSlotKey::Adt(d) => {
                state.write_u8(5);
                d.hash(state);
            }
            FieldSlotKey::PtrStr => state.write_u8(6),
            FieldSlotKey::PtrSlice => state.write_u8(7),
            FieldSlotKey::PtrDyn => state.write_u8(8),
            FieldSlotKey::PtrOther => state.write_u8(9),
            FieldSlotKey::FnPtr => state.write_u8(10),
            FieldSlotKey::Tuple(n) => {
                state.write_u8(11);
                state.write_usize(n);
            }
            FieldSlotKey::Array(len) => {
                state.write_u8(12);
                state.write_u64(len);
            }
            FieldSlotKey::Other => state.write_u8(13),
        }
    }
}

#[inline]
fn try_map_vec<T, U>(src: Vec<T>, mut f: impl FnMut(T) -> Option<U>) -> Option<Vec<U>> {
    let mut out = Vec::with_capacity(src.len());
    for item in src {
        out.push(f(item)?);
    }
    Some(out)
}

/// Wire schema version embedded in [`PartitionHeapFacts::to_wire_bytes`].
pub const PARTITION_HEAP_FACTS_SCHEMA: u32 = 11;

// Bitflags packed into `ItemHeapFact::flags`.
const FLAG_IS_ROOT: u32 = 1 << 0;
const FLAG_HAS_FUNC_ENTRY: u32 = 1 << 1;
const FLAG_IS_JIR_FUNC: u32 = 1 << 2;
const FLAG_IS_RC_OR_SYNC: u32 = 1 << 3;
const FLAG_IS_GLOBAL_ALLOC_IMPL: u32 = 1 << 4;
const FLAG_IS_DROP_GLUE: u32 = 1 << 5;
const FLAG_IS_STRING_DROP_GLUE: u32 = 1 << 6;
const FLAG_IS_GLOBAL_VEC_DROP_GLUE: u32 = 1 << 7;
const FLAG_IS_RAW_VEC_DROP_GLUE: u32 = 1 << 8;
const FLAG_IS_NOOP_VEC_DROP_NSTR_FALSE: u32 = 1 << 9;
const FLAG_IS_NOOP_VEC_DROP_NSTR_TRUE: u32 = 1 << 10;
const FLAG_BV_RAW_BYTE_DEREFS: u32 = 1 << 11;
const FLAG_BV_SCALAR_BYTE_VIEWS: u32 = 1 << 12;
const FLAG_HAS_INT_TO_PTR: u32 = 1 << 13;
const FLAG_USES_STRING_INTERNALS: u32 = 1 << 14;
const FLAG_USES_VEC_INTERNALS: u32 = 1 << 15;
const FLAG_HAS_BYTE_RETYPE_CANDIDATE: u32 = 1 << 16;
const FLAG_NATIVE_VEC_FROM_RAW_PARTS: u32 = 1 << 17;
const FLAG_NATIVE_STR_INTO_BYTES: u32 = 1 << 18;
const FLAG_NATIVE_STR_FROM_VEC: u32 = 1 << 19;
const FLAG_FB_BYTE_RETYPE: u32 = 1 << 20;
const FLAG_FB_RAW_ALLOC: u32 = 1 << 21;
const FLAG_FB_BOXES: u32 = 1 << 22;
const FLAG_FB_SATURATE_PACKED_ARR: u32 = 1 << 23;
const FLAG_NATIVE_STR_CAPACITY: u32 = 1 << 24;
const FLAG_HAS_RC_RETYPE: u32 = 1 << 25;
const FLAG_BV_RAW_ALLOC_CANDIDATE: u32 = 1 << 26;
const FLAG_HAS_PTR_MASK_OR_BITOP: u32 = 1 << 27;
const FLAG_HAS_OVER_ALIGNED: u32 = 1 << 28;
const FLAG_HAS_MIXED_SCALAR_RETYPE: u32 = 1 << 29;
const FLAG_BV_CATCH_UNWIND_CHECKS: u32 = 1 << 30;
const ALL_VALID_FLAGS: u32 = (1 << 31) - 1;

const DROP_SKIP_NSTR: u8 = 1 << 0;
const DROP_SKIP_NVEC: u8 = 1 << 1;
const DROP_SKIP_NVEC_NSTR: u8 = 1 << 2;
const ALL_DROP_SKIP_BITS: u8 = DROP_SKIP_NSTR | DROP_SKIP_NVEC | DROP_SKIP_NVEC_NSTR;

/// Policy condition guarding one direct/foreign/drop callee edge extracted from a JIR function.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum HeapCalleeGuard {
    /// Always followed during heap reachability regardless of active native modes.
    Always,
    /// `CallSemantic::Standard(op)` skipped when `policy.skips_hook_in_reachability(op)`.
    StandardCall(StandardOperation),
    /// `StandardOperation::VecResize` on a TypedArray element, skipped when `policy.native_vec`.
    VecResizeTa,
    /// `OpKind::Drop` skipped according to [`DROP_SKIP_NSTR`] / [`DROP_SKIP_NVEC`] /
    /// [`DROP_SKIP_NVEC_NSTR`].
    DropMask(u8),
}

impl HeapCalleeGuard {
    const fn is_skipped(self, policy: InterceptedOpPolicy) -> bool {
        match self {
            Self::Always => false,
            Self::StandardCall(op) => policy.skips_hook_in_reachability(op),
            Self::VecResizeTa => policy.native_vec,
            Self::DropMask(mask) => {
                ((mask & DROP_SKIP_NSTR) != 0 && policy.native_string)
                    || ((mask & DROP_SKIP_NVEC) != 0 && policy.native_vec)
                    || ((mask & DROP_SKIP_NVEC_NSTR) != 0
                        && policy.native_vec
                        && policy.native_string)
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct HeapCalleeEdge {
    callee: u32,
    guard: HeapCalleeGuard,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct PartFieldRefCallDep {
    callee: u32,
    arg_idx: u8,
    needs_no_ret: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct PartFieldRefParamSummary {
    param_idx: u8,
    deps_may_ret: Vec<PartFieldRefCallDep>,
    deps_no_ret: Option<Vec<PartFieldRefCallDep>>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct PartOffset0ParamSummary {
    param_idx: u8,
    writes: bool,
    deps: Vec<(u32, u8)>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct PartAddrFreeParamSummary {
    param_idx: u8,
    deps_may_ret: Vec<PartFieldRefCallDep>,
    deps_no_ret: Option<Vec<PartFieldRefCallDep>>,
    unsize_deps_may_ret: Vec<AddrFreeUnsizeDep>,
    unsize_deps_no_ret: Option<Vec<AddrFreeUnsizeDep>>,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
struct CompactBoxedSet {
    boxed_defs: Vec<DefinitionId>,
    boxed_non_adt_keys: Vec<NonAdtBoxKey>,
    boxed_array_elems: Vec<NonAdtElemKey>,
    all_arrays_boxed: bool,
    all_non_adt_boxed: bool,
    all_adts_boxed: bool,
}

impl CompactBoxedSet {
    fn from_boxed_set(set: &BoxedSet) -> Self {
        Self {
            boxed_defs: set.boxed_defs.iter().copied().collect(),
            boxed_non_adt_keys: set.boxed_non_adt_keys.iter().cloned().collect(),
            boxed_array_elems: set.boxed_array_elems.iter().copied().collect(),
            all_arrays_boxed: set.all_arrays_boxed,
            all_non_adt_boxed: set.all_non_adt_boxed,
            all_adts_boxed: set.all_adts_boxed,
        }
    }

    fn to_boxed_set(&self) -> BoxedSet {
        BoxedSet {
            boxed_defs: self.boxed_defs.iter().copied().collect(),
            boxed_non_adt_keys: self.boxed_non_adt_keys.iter().cloned().collect(),
            boxed_array_elems: self.boxed_array_elems.iter().copied().collect(),
            all_arrays_boxed: self.all_arrays_boxed,
            all_non_adt_boxed: self.all_non_adt_boxed,
            all_adts_boxed: self.all_adts_boxed,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct PartPendingFieldSlotBorrow {
    key: FieldSlotKey,
    containers: CompactBoxedSet,
    deps: Vec<PartFieldRefCallDep>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum CompactTrackedZsts {
    Specific(Vec<ZstKey>),
    All,
}

/// Flat `Vec`-backed representation of [`BoxScanAcc`] stored per item in [`PartitionHeapFacts`] so
/// wire decoding never allocates per-item B-tree nodes.
#[derive(Clone, Debug, Eq, PartialEq)]
struct CompactBoxScanAcc {
    boxed: CompactBoxedSet,
    copy_one_boxed: CompactBoxedSet,
    tail_adts: CompactBoxedSet,
    dyn_unsized: CompactBoxedSet,
    dyn_unsized_zsts: CompactTrackedZsts,
    any_dyn_unref: bool,
    zst_erased_refs: Vec<(ZstKey, CompactBoxedSet)>,
    zst_ptr_edges: Vec<(ZstKey, ZstKey)>,
    observed_zst_ptrs: Vec<ZstKey>,
    zst_field_containers: Vec<(ZstKey, CompactBoxedSet)>,
    ref_to_raw_zst_ptrs: Vec<ZstKey>,
    field_slot_containers: Vec<(FieldSlotKey, CompactBoxedSet)>,
    slot_ptr_edges: Vec<(FieldSlotKey, FieldSlotKey)>,
    slot_to_zst_edges: Vec<(FieldSlotKey, ZstKey)>,
    observed_slot_ptrs: Vec<FieldSlotKey>,
    ref_to_raw_slot_ptrs: Vec<FieldSlotKey>,
    needs_weakmap_box: Vec<DefinitionId>,
    raw_field_projected: CompactBoxedSet,
}

impl CompactBoxScanAcc {
    fn from_box_acc(acc: &BoxScanAcc) -> Self {
        let dyn_unsized_zsts = match &acc.dyn_unsized_zsts {
            TrackedSet::All => CompactTrackedZsts::All,
            TrackedSet::Specific(s) => CompactTrackedZsts::Specific(s.iter().copied().collect()),
        };
        Self {
            boxed: CompactBoxedSet::from_boxed_set(&acc.boxed),
            copy_one_boxed: CompactBoxedSet::from_boxed_set(&acc.copy_one_boxed),
            tail_adts: CompactBoxedSet::from_boxed_set(&acc.tail_adts),
            dyn_unsized: CompactBoxedSet::from_boxed_set(&acc.dyn_unsized),
            dyn_unsized_zsts,
            any_dyn_unref: acc.any_dyn_unref,
            zst_erased_refs: acc
                .zst_erased_refs
                .iter()
                .map(|(&k, v)| (k, CompactBoxedSet::from_boxed_set(v)))
                .collect(),
            zst_ptr_edges: acc.zst_ptr_edges.iter().copied().collect(),
            observed_zst_ptrs: acc.observed_zst_ptrs.iter().copied().collect(),
            zst_field_containers: acc
                .zst_field_containers
                .iter()
                .map(|(&k, v)| (k, CompactBoxedSet::from_boxed_set(v)))
                .collect(),
            ref_to_raw_zst_ptrs: acc.ref_to_raw_zst_ptrs.iter().copied().collect(),
            field_slot_containers: acc
                .field_slot_containers
                .iter()
                .map(|(&k, v)| (k, CompactBoxedSet::from_boxed_set(v)))
                .collect(),
            slot_ptr_edges: acc.slot_ptr_edges.iter().copied().collect(),
            slot_to_zst_edges: acc.slot_to_zst_edges.iter().copied().collect(),
            observed_slot_ptrs: acc.observed_slot_ptrs.iter().copied().collect(),
            ref_to_raw_slot_ptrs: acc.ref_to_raw_slot_ptrs.iter().copied().collect(),
            needs_weakmap_box: acc.needs_weakmap_box.iter().copied().collect(),
            raw_field_projected: CompactBoxedSet::from_boxed_set(&acc.raw_field_projected),
        }
    }

    fn to_box_acc(&self) -> BoxScanAcc {
        let dyn_unsized_zsts = match &self.dyn_unsized_zsts {
            CompactTrackedZsts::All => TrackedSet::All,
            CompactTrackedZsts::Specific(v) => TrackedSet::Specific(v.iter().copied().collect()),
        };
        BoxScanAcc {
            boxed: self.boxed.to_boxed_set(),
            copy_one_boxed: self.copy_one_boxed.to_boxed_set(),
            tail_adts: self.tail_adts.to_boxed_set(),
            dyn_unsized: self.dyn_unsized.to_boxed_set(),
            dyn_unsized_zsts,
            any_dyn_unref: self.any_dyn_unref,
            zst_erased_refs: self
                .zst_erased_refs
                .iter()
                .map(|(k, v)| (*k, v.to_boxed_set()))
                .collect(),
            zst_ptr_edges: self.zst_ptr_edges.iter().copied().collect(),
            observed_zst_ptrs: self.observed_zst_ptrs.iter().copied().collect(),
            zst_field_containers: self
                .zst_field_containers
                .iter()
                .map(|(k, v)| (*k, v.to_boxed_set()))
                .collect(),
            ref_to_raw_zst_ptrs: self.ref_to_raw_zst_ptrs.iter().copied().collect(),
            field_slot_containers: self
                .field_slot_containers
                .iter()
                .map(|(k, v)| (*k, v.to_boxed_set()))
                .collect(),
            slot_ptr_edges: self.slot_ptr_edges.iter().copied().collect(),
            slot_to_zst_edges: self.slot_to_zst_edges.iter().copied().collect(),
            observed_slot_ptrs: self.observed_slot_ptrs.iter().copied().collect(),
            ref_to_raw_slot_ptrs: self.ref_to_raw_slot_ptrs.iter().copied().collect(),
            needs_weakmap_box: self.needs_weakmap_box.iter().copied().collect(),
            raw_field_projected: self.raw_field_projected.to_boxed_set(),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct PartRawAllocCallSite {
    callee: u32,
    if_direct_ptr: CallSiteHandling,
    if_struct_fields: Vec<(DefinitionId, u32, CallSiteHandling)>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct PartRawAllocSummary {
    direct_return_carrier: Option<RawAllocCarrier>,
    has_locally_initialized_alloc: bool,
    call_sites: Vec<PartRawAllocCallSite>,
    addr_taken_callees: Vec<u32>,
    param0_non_scalar_unscale_size: Option<u64>,
    catch_unwind_checks: Vec<(u32, u64)>,
}

impl PartRawAllocSummary {
    fn from_summary(summary: RawAllocFnSummary, str_pool: &mut StrPoolBuilder) -> Self {
        Self {
            direct_return_carrier: summary.direct_return_carrier,
            has_locally_initialized_alloc: summary.has_locally_initialized_alloc,
            call_sites: summary
                .call_sites
                .into_iter()
                .map(|site| PartRawAllocCallSite {
                    callee: str_pool.intern_name(&site.callee),
                    if_direct_ptr: site.if_direct_ptr,
                    if_struct_fields: site.if_struct_fields,
                })
                .collect(),
            addr_taken_callees: summary
                .addr_taken_callees
                .into_iter()
                .map(|n| str_pool.intern_name(&n))
                .collect(),
            param0_non_scalar_unscale_size: summary.param0_non_scalar_unscale_size,
            catch_unwind_checks: summary
                .catch_unwind_checks
                .into_iter()
                .map(|(n, sz)| (str_pool.intern_name(&n), sz))
                .collect(),
        }
    }

    fn to_summary(&self, str_pool: &[JsName]) -> RawAllocFnSummary {
        RawAllocFnSummary {
            direct_return_carrier: self.direct_return_carrier,
            has_locally_initialized_alloc: self.has_locally_initialized_alloc,
            call_sites: self
                .call_sites
                .iter()
                .map(|site| RawAllocCallSite {
                    callee: str_pool[site.callee as usize].clone(),
                    if_direct_ptr: site.if_direct_ptr,
                    if_struct_fields: site.if_struct_fields.clone(),
                })
                .collect(),
            addr_taken_callees: self
                .addr_taken_callees
                .iter()
                .map(|&idx| str_pool[idx as usize].clone())
                .collect(),
            param0_non_scalar_unscale_size: self.param0_non_scalar_unscale_size,
            catch_unwind_checks: self
                .catch_unwind_checks
                .iter()
                .map(|&(idx, sz)| (str_pool[idx as usize].clone(), sz))
                .collect(),
        }
    }
}

/// Per-item summary captured from one partition without decoding sibling partitions.
/// All symbol references are `u32` indices into the owning [`PartitionHeapFacts::str_pool`].
#[derive(Clone, Debug, Eq, PartialEq)]
struct ItemHeapFact {
    name: u32,
    kind: ItemKind,
    flags: u32,
    std_op: Option<StandardOperation>,
    item_refs: Vec<u32>,
    dead_intrinsic_fallbacks: Vec<u32>,
    bv_direct_refs: Vec<u32>,
    unsize_vtable_queries: Vec<(TypeId, Option<DefinitionId>)>,
    jir_callees: Vec<HeapCalleeEdge>,
    packed_arr_candidates: Vec<TypeId>,
    packed_arr_disqualified: Vec<TypeId>,
    box_acc: Option<Box<CompactBoxScanAcc>>,
    field_ref_params: Vec<PartFieldRefParamSummary>,
    addr_free_ref_params: Vec<PartAddrFreeParamSummary>,
    pending_field_slot_borrows: Vec<PartPendingFieldSlotBorrow>,
    raw_alloc: Option<Box<PartRawAllocSummary>>,
}

impl ItemHeapFact {
    #[inline]
    const fn has_flag(&self, bit: u32) -> bool {
        (self.flags & bit) != 0
    }

    #[inline]
    const fn is_root(&self) -> bool {
        self.has_flag(FLAG_IS_ROOT)
    }

    #[inline]
    const fn has_func_entry(&self) -> bool {
        self.has_flag(FLAG_HAS_FUNC_ENTRY)
    }

    #[inline]
    const fn is_jir_func(&self) -> bool {
        self.has_flag(FLAG_IS_JIR_FUNC)
    }

    #[inline]
    const fn is_rc_or_sync(&self) -> bool {
        self.has_flag(FLAG_IS_RC_OR_SYNC)
    }

    #[inline]
    const fn is_global_alloc_impl(&self) -> bool {
        self.has_flag(FLAG_IS_GLOBAL_ALLOC_IMPL)
    }

    #[inline]
    const fn is_drop_glue(&self) -> bool {
        self.has_flag(FLAG_IS_DROP_GLUE)
    }

    #[inline]
    const fn is_string_drop_glue(&self) -> bool {
        self.has_flag(FLAG_IS_STRING_DROP_GLUE)
    }

    #[inline]
    const fn is_global_vec_drop_glue(&self) -> bool {
        self.has_flag(FLAG_IS_GLOBAL_VEC_DROP_GLUE)
    }

    #[inline]
    const fn is_raw_vec_drop_glue(&self) -> bool {
        self.has_flag(FLAG_IS_RAW_VEC_DROP_GLUE)
    }

    #[inline]
    const fn is_noop_vec_drop(&self, native_string: bool) -> bool {
        if native_string {
            self.has_flag(FLAG_IS_NOOP_VEC_DROP_NSTR_TRUE)
        } else {
            self.has_flag(FLAG_IS_NOOP_VEC_DROP_NSTR_FALSE)
        }
    }

    #[inline]
    const fn is_bv_host_delegated(&self) -> bool {
        const TYPED_HEAP_ONLY: InterceptedOpPolicy =
            InterceptedOpPolicy::baseline().with_typed_heap(true);
        match self.std_op {
            Some(op) => {
                InterceptedOpPolicy::is_host_delegated(op) || TYPED_HEAP_ONLY.is_dead_hook_item(op)
            }
            None => false,
        }
    }

    #[inline]
    const fn bv_hazard(&self) -> ByteViewHazard {
        ByteViewHazard {
            raw_byte_derefs: self.has_flag(FLAG_BV_RAW_BYTE_DEREFS),
            scalar_byte_views: self.has_flag(FLAG_BV_SCALAR_BYTE_VIEWS),
            raw_alloc_candidate: self.has_flag(FLAG_BV_RAW_ALLOC_CANDIDATE),
            has_catch_unwind_checks: self.has_flag(FLAG_BV_CATCH_UNWIND_CHECKS),
        }
    }
}

/// Compact, deterministic, postcard-serializable per-partition facts for whole-program
/// [`ByteViewPlan`] and [`HeapAnalysis`] solving.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct PartitionHeapFacts {
    pub allocator_provider: AllocatorProvider,
    pub has_native_type_candidate: bool,
    str_pool: Vec<JsName>,
    items: Vec<ItemHeapFact>,
    vtables: Vec<(TypeId, Option<DefinitionId>, u32)>,
    pub referenced_adt_defs: Vec<DefinitionId>,
    pub referenced_adt_types: Vec<TypeId>,
    pub referenced_non_adt_keys: Vec<NonAdtBoxKey>,
    pub referenced_zst_keys: Vec<ZstKey>,
    pub referenced_arr_vec_types: Vec<TypeId>,
    /// Per-item `(specific Vec<T, Global> types, all_vecs_flag)` whose internals are accessed.
    vec_int_types: BTreeMap<u32, (Vec<TypeId>, bool)>,
    /// Per-item peeled `RcInner<[T]>`/`[T]`/`str` types targeted by `retype_rc`.
    rc_retype_types: BTreeMap<u32, Vec<TypeId>>,
    /// Per-item `Vec<T, Global>` types crossing unowned global `native_vec_enabled` consumers.
    unowned_vec_consumers: BTreeMap<u32, Vec<TypeId>>,
    /// Per-item peeled `Vec<T, Global>` target type for Vec hooks / `DropGlue(Vec<T, Global>)`.
    item_vec_tys: BTreeMap<u32, TypeId>,
    /// Per-item peeled `(RcInner, leaf_tail)` for `RcAllocSlice`/`ArcAllocSlice` hooks.
    item_rc_slice_tys: BTreeMap<u32, (TypeId, Option<TypeId>)>,
    /// Per-item pointer-world subgraphs keyed by item index in `self.items` so Stage 1 merges
    /// ONLY whole-program reachable, non-skipped items (bit-for-bit monolithic parity).
    pub ptr_world_items: BTreeMap<u32, PtrWorldPartitionSummary>,
    /// Per-item offset-0-only pointer parameter summaries keyed by item index in `self.items`.
    offset0_only_params: BTreeMap<u32, Vec<PartOffset0ParamSummary>>,
    /// Discovered stdlib (`core`/`alloc`/`std`) crate IDs for `core::fmt::rt::ArgumentType`.
    std_crate_ids: Vec<u64>,
}

/// Result of whole-program [`ByteViewPlan`] and [`HeapAnalysis`] solving from merged
/// [`PartitionHeapFacts`].
///
/// `reachable_jir` is materialized only when `needs_tier_a_isolation` is `true`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PartitionHeapSolveResult {
    pub byte_views: ByteViewPlan,
    pub analysis: HeapAnalysis,
    pub needs_tier_a_isolation: bool,
    pub reachable_jir: BTreeSet<JsName>,
    pub raw_alloc_non_rc_pre_iso: bool,
    pub any_byte_retype_candidate: bool,
}

// -------------------------------------------------------------------------------------------
// Postcard tuple wire codec (no direct `serde` dependency in `mires-link`)
// -------------------------------------------------------------------------------------------

type WireNonAdtElemKey = (u8, u32, u64);
type WireNonAdtBoxKey = (u8, u32, Vec<WireNonAdtElemKey>);
type WireZstKey = (u8, u32);
type WireFieldSlotKey = (u8, u32, u64);
type WireBoxedSet = (
    Vec<u32>,
    Vec<WireNonAdtBoxKey>,
    Vec<WireNonAdtElemKey>,
    bool,
    bool,
    bool,
);
type WireTrackedZsts = (bool, Vec<WireZstKey>);
type WireBoxScanAccPart1 = (
    WireBoxedSet,
    WireBoxedSet,
    WireBoxedSet,
    WireBoxedSet,
    WireTrackedZsts,
    bool,
    Vec<(WireZstKey, WireBoxedSet)>,
    Vec<(WireZstKey, WireZstKey)>,
    Vec<WireZstKey>,
);
type WireBoxScanAccPart2 = (
    Vec<(WireZstKey, WireBoxedSet)>,
    Vec<WireZstKey>,
    Vec<(WireFieldSlotKey, WireBoxedSet)>,
    Vec<(WireFieldSlotKey, WireFieldSlotKey)>,
    Vec<(WireFieldSlotKey, WireZstKey)>,
    Vec<WireFieldSlotKey>,
    Vec<WireFieldSlotKey>,
    Vec<u32>,
    WireBoxedSet,
);
type WireBoxScanAcc = (WireBoxScanAccPart1, WireBoxScanAccPart2);
type WireFieldRefCallDep = (u32, u8, bool);
type WireFieldRefParamSummary = (
    u8,
    Vec<WireFieldRefCallDep>,
    Option<Vec<WireFieldRefCallDep>>,
);
type WireAddrFreeUnsizeDep = (u32, u32, u32, bool);
type WireAddrFreeParamSummary = (
    u8,
    Vec<WireFieldRefCallDep>,
    Option<Vec<WireFieldRefCallDep>>,
    Vec<WireAddrFreeUnsizeDep>,
    Option<Vec<WireAddrFreeUnsizeDep>>,
);
type WirePendingFieldSlotBorrow = (WireFieldSlotKey, WireBoxedSet, Vec<WireFieldRefCallDep>);
type WireRawAllocCarrier = (u8, u32, u32);
type WireCallSiteHandling = (u8, u32, u32);
type WireRawAllocCallSite = (
    u32,
    WireCallSiteHandling,
    Vec<(u32, u32, WireCallSiteHandling)>,
);
type WireRawAllocSummary = (
    Option<WireRawAllocCarrier>,
    bool,
    Vec<WireRawAllocCallSite>,
    Vec<u32>,
    Option<u64>,
    Vec<(u32, u64)>,
);
type WireCalleeEdge = (u32, u8, Option<StandardOperation>, u8);
type WireItemCore = (
    u32,
    ItemKind,
    u32,
    Option<StandardOperation>,
    Vec<u32>,
    Vec<u32>,
    Vec<u32>,
    Vec<(u32, Option<u32>)>,
);
type WireItemExtra = (
    Vec<WireCalleeEdge>,
    Vec<u32>,
    Vec<u32>,
    Option<WireBoxScanAcc>,
    Vec<WireFieldRefParamSummary>,
    Vec<WireAddrFreeParamSummary>,
    Vec<WirePendingFieldSlotBorrow>,
    Option<WireRawAllocSummary>,
);
type WireItemHeapFact = (WireItemCore, WireItemExtra);
type WirePools = (Vec<JsName>, Vec<DefinitionId>, Vec<TypeId>);
type WireVtable = (u32, Option<u32>, u32);
type WireRefs = (
    Vec<u32>,
    Vec<u32>,
    Vec<WireNonAdtBoxKey>,
    Vec<WireZstKey>,
    Vec<u32>,
);
type WirePartitionHeapFacts = (
    u32,
    AllocatorProvider,
    bool,
    WirePools,
    Vec<WireItemHeapFact>,
    Vec<WireVtable>,
    WireRefs,
    Vec<u8>,
);

type WireItemCoreRef<'a> = (
    u32,
    ItemKind,
    u32,
    Option<StandardOperation>,
    &'a [u32],
    &'a [u32],
    &'a [u32],
    Vec<(u32, Option<u32>)>,
);
type WireItemHeapFactRef<'a> = (WireItemCoreRef<'a>, WireItemExtra);
type WirePoolsRef<'a> = (&'a [JsName], Vec<DefinitionId>, Vec<TypeId>);
type WirePartitionHeapFactsRef<'a> = (
    u32,
    AllocatorProvider,
    bool,
    WirePoolsRef<'a>,
    Vec<WireItemHeapFactRef<'a>>,
    Vec<WireVtable>,
    WireRefs,
    Vec<u8>,
);

#[derive(Default)]
struct WirePoolsBuilder {
    def_index: FastMap<DefinitionId, u32>,
    defs: Vec<DefinitionId>,
    type_index: FastMap<TypeId, u32>,
    types: Vec<TypeId>,
}

impl WirePoolsBuilder {
    #[inline]
    fn intern_def(&mut self, def: DefinitionId) -> u32 {
        if let Some(&idx) = self.def_index.get(&def) {
            return idx;
        }
        let idx = self.defs.len() as u32;
        self.defs.push(def);
        self.def_index.insert(def, idx);
        idx
    }

    #[inline]
    fn intern_type(&mut self, ty: TypeId) -> u32 {
        if let Some(&idx) = self.type_index.get(&ty) {
            return idx;
        }
        let idx = self.types.len() as u32;
        self.types.push(ty);
        self.type_index.insert(ty, idx);
        idx
    }
}

struct WirePoolsResolver<'a> {
    str_len: usize,
    defs: &'a [DefinitionId],
    types: &'a [TypeId],
}

impl WirePoolsResolver<'_> {
    #[inline]
    fn check_str(&self, idx: u32) -> Option<u32> {
        ((idx as usize) < self.str_len).then_some(idx)
    }

    #[inline]
    fn check_strs(&self, indices: &[u32]) -> bool {
        indices.iter().all(|&idx| (idx as usize) < self.str_len)
    }

    #[inline]
    fn def(&self, idx: u32) -> Option<DefinitionId> {
        self.defs.get(idx as usize).copied()
    }

    #[inline]
    fn ty(&self, idx: u32) -> Option<TypeId> {
        self.types.get(idx as usize).copied()
    }
}

const fn encode_int_width(w: IntWidth) -> u32 {
    match w {
        IntWidth::W8 => 0,
        IntWidth::W16 => 1,
        IntWidth::W32 => 2,
        IntWidth::W64 => 3,
        IntWidth::W128 => 4,
    }
}

const fn decode_int_width(code: u32) -> Option<IntWidth> {
    match code {
        0 => Some(IntWidth::W8),
        1 => Some(IntWidth::W16),
        2 => Some(IntWidth::W32),
        3 => Some(IntWidth::W64),
        4 => Some(IntWidth::W128),
        _ => None,
    }
}

const fn encode_float_width(w: FloatWidth) -> u32 {
    match w {
        FloatWidth::F16 => 0,
        FloatWidth::F32 => 1,
        FloatWidth::F64 => 2,
        FloatWidth::F128 => 3,
    }
}

const fn decode_float_width(code: u32) -> Option<FloatWidth> {
    match code {
        0 => Some(FloatWidth::F16),
        1 => Some(FloatWidth::F32),
        2 => Some(FloatWidth::F64),
        3 => Some(FloatWidth::F128),
        _ => None,
    }
}

fn encode_non_adt_elem(elem: &NonAdtElemKey, pools: &mut WirePoolsBuilder) -> WireNonAdtElemKey {
    match elem {
        NonAdtElemKey::Adt(d) => (0, pools.intern_def(*d), 0),
        NonAdtElemKey::Int(false, w) => (1, encode_int_width(*w), 0),
        NonAdtElemKey::Int(true, w) => (2, encode_int_width(*w), 0),
        NonAdtElemKey::Float(w) => (3, encode_float_width(*w), 0),
        NonAdtElemKey::Bool => (4, 0, 0),
        NonAdtElemKey::Char => (5, 0, 0),
        NonAdtElemKey::Str => (6, 0, 0),
        NonAdtElemKey::Ref => (7, 0, 0),
        NonAdtElemKey::Raw => (8, 0, 0),
        NonAdtElemKey::Array(len) => (9, 0, *len),
        NonAdtElemKey::Slice => (10, 0, 0),
        NonAdtElemKey::Tuple(n) => (11, 0, *n as u64),
        NonAdtElemKey::Closure(d) => (12, pools.intern_def(*d), 0),
        NonAdtElemKey::Coroutine(d) => (13, pools.intern_def(*d), 0),
        NonAdtElemKey::CoroutineClosure(d) => (14, pools.intern_def(*d), 0),
        NonAdtElemKey::Other => (15, 0, 0),
    }
}

fn decode_non_adt_elem(
    raw: WireNonAdtElemKey,
    resolver: &WirePoolsResolver<'_>,
) -> Option<NonAdtElemKey> {
    let (tag, a, b) = raw;
    match tag {
        0 => Some(NonAdtElemKey::Adt(resolver.def(a)?)),
        1 => Some(NonAdtElemKey::Int(false, decode_int_width(a)?)),
        2 => Some(NonAdtElemKey::Int(true, decode_int_width(a)?)),
        3 => Some(NonAdtElemKey::Float(decode_float_width(a)?)),
        4 => Some(NonAdtElemKey::Bool),
        5 => Some(NonAdtElemKey::Char),
        6 => Some(NonAdtElemKey::Str),
        7 => Some(NonAdtElemKey::Ref),
        8 => Some(NonAdtElemKey::Raw),
        9 => Some(NonAdtElemKey::Array(b)),
        10 => Some(NonAdtElemKey::Slice),
        11 => Some(NonAdtElemKey::Tuple(usize::try_from(b).ok()?)),
        12 => Some(NonAdtElemKey::Closure(resolver.def(a)?)),
        13 => Some(NonAdtElemKey::Coroutine(resolver.def(a)?)),
        14 => Some(NonAdtElemKey::CoroutineClosure(resolver.def(a)?)),
        15 => Some(NonAdtElemKey::Other),
        _ => None,
    }
}

fn encode_non_adt_box_key(key: &NonAdtBoxKey, pools: &mut WirePoolsBuilder) -> WireNonAdtBoxKey {
    match key {
        NonAdtBoxKey::Tuple(elems) => (
            0,
            0,
            elems
                .iter()
                .map(|e| encode_non_adt_elem(e, pools))
                .collect(),
        ),
        NonAdtBoxKey::Closure(d) => (1, pools.intern_def(*d), Vec::new()),
        NonAdtBoxKey::Coroutine(d) => (2, pools.intern_def(*d), Vec::new()),
        NonAdtBoxKey::CoroutineClosure(d) => (3, pools.intern_def(*d), Vec::new()),
        NonAdtBoxKey::Other => (4, 0, Vec::new()),
    }
}

fn decode_non_adt_box_key(
    raw: WireNonAdtBoxKey,
    resolver: &WirePoolsResolver<'_>,
) -> Option<NonAdtBoxKey> {
    let (tag, d, elems) = raw;
    match tag {
        0 => Some(NonAdtBoxKey::Tuple(try_map_vec(elems, |e| {
            decode_non_adt_elem(e, resolver)
        })?)),
        1 => Some(NonAdtBoxKey::Closure(resolver.def(d)?)),
        2 => Some(NonAdtBoxKey::Coroutine(resolver.def(d)?)),
        3 => Some(NonAdtBoxKey::CoroutineClosure(resolver.def(d)?)),
        4 => Some(NonAdtBoxKey::Other),
        _ => None,
    }
}

fn encode_zst_key(key: ZstKey, pools: &mut WirePoolsBuilder) -> WireZstKey {
    match key {
        ZstKey::Unit => (0, 0),
        ZstKey::Adt(d) => (1, pools.intern_def(d)),
        ZstKey::Array0 => (2, 0),
        ZstKey::Other => (3, 0),
    }
}

fn decode_zst_key(raw: WireZstKey, resolver: &WirePoolsResolver<'_>) -> Option<ZstKey> {
    match raw {
        (0, 0) => Some(ZstKey::Unit),
        (1, d) => Some(ZstKey::Adt(resolver.def(d)?)),
        (2, 0) => Some(ZstKey::Array0),
        (3, 0) => Some(ZstKey::Other),
        _ => None,
    }
}

fn encode_field_slot_key(key: FieldSlotKey, pools: &mut WirePoolsBuilder) -> WireFieldSlotKey {
    match key {
        FieldSlotKey::Int(w, false) => (0, encode_int_width(w), 0),
        FieldSlotKey::Int(w, true) => (1, encode_int_width(w), 0),
        FieldSlotKey::Float(w) => (2, encode_float_width(w), 0),
        FieldSlotKey::Bool => (3, 0, 0),
        FieldSlotKey::Char => (4, 0, 0),
        FieldSlotKey::Adt(d) => (5, pools.intern_def(d), 0),
        FieldSlotKey::PtrStr => (6, 0, 0),
        FieldSlotKey::PtrSlice => (7, 0, 0),
        FieldSlotKey::PtrDyn => (8, 0, 0),
        FieldSlotKey::PtrOther => (9, 0, 0),
        FieldSlotKey::FnPtr => (10, 0, 0),
        FieldSlotKey::Tuple(n) => (11, 0, n as u64),
        FieldSlotKey::Array(len) => (12, 0, len),
        FieldSlotKey::Other => (13, 0, 0),
    }
}

fn decode_field_slot_key(
    raw: WireFieldSlotKey,
    resolver: &WirePoolsResolver<'_>,
) -> Option<FieldSlotKey> {
    let (tag, a, b) = raw;
    match tag {
        0 => Some(FieldSlotKey::Int(decode_int_width(a)?, false)),
        1 => Some(FieldSlotKey::Int(decode_int_width(a)?, true)),
        2 => Some(FieldSlotKey::Float(decode_float_width(a)?)),
        3 => Some(FieldSlotKey::Bool),
        4 => Some(FieldSlotKey::Char),
        5 => Some(FieldSlotKey::Adt(resolver.def(a)?)),
        6 => Some(FieldSlotKey::PtrStr),
        7 => Some(FieldSlotKey::PtrSlice),
        8 => Some(FieldSlotKey::PtrDyn),
        9 => Some(FieldSlotKey::PtrOther),
        10 => Some(FieldSlotKey::FnPtr),
        11 => Some(FieldSlotKey::Tuple(usize::try_from(b).ok()?)),
        12 => Some(FieldSlotKey::Array(b)),
        13 => Some(FieldSlotKey::Other),
        _ => None,
    }
}

fn encode_boxed_set(set: &CompactBoxedSet, pools: &mut WirePoolsBuilder) -> WireBoxedSet {
    (
        set.boxed_defs
            .iter()
            .map(|&d| pools.intern_def(d))
            .collect(),
        set.boxed_non_adt_keys
            .iter()
            .map(|k| encode_non_adt_box_key(k, pools))
            .collect(),
        set.boxed_array_elems
            .iter()
            .map(|e| encode_non_adt_elem(e, pools))
            .collect(),
        set.all_arrays_boxed,
        set.all_non_adt_boxed,
        set.all_adts_boxed,
    )
}

fn decode_boxed_set(
    raw: WireBoxedSet,
    resolver: &WirePoolsResolver<'_>,
) -> Option<CompactBoxedSet> {
    let (defs, keys, arr_elems, all_arrays_boxed, all_non_adt_boxed, all_adts_boxed) = raw;
    let boxed_defs = try_map_vec(defs, |d| resolver.def(d))?;
    let boxed_non_adt_keys = try_map_vec(keys, |k| decode_non_adt_box_key(k, resolver))?;
    let boxed_array_elems = try_map_vec(arr_elems, |e| decode_non_adt_elem(e, resolver))?;
    Some(CompactBoxedSet {
        boxed_defs,
        boxed_non_adt_keys,
        boxed_array_elems,
        all_arrays_boxed,
        all_non_adt_boxed,
        all_adts_boxed,
    })
}

fn encode_box_acc(acc: &CompactBoxScanAcc, pools: &mut WirePoolsBuilder) -> WireBoxScanAcc {
    let dyn_zsts: WireTrackedZsts = match &acc.dyn_unsized_zsts {
        CompactTrackedZsts::All => (true, Vec::new()),
        CompactTrackedZsts::Specific(set) => (
            false,
            set.iter().map(|&z| encode_zst_key(z, pools)).collect(),
        ),
    };
    let part1: WireBoxScanAccPart1 = (
        encode_boxed_set(&acc.boxed, pools),
        encode_boxed_set(&acc.copy_one_boxed, pools),
        encode_boxed_set(&acc.tail_adts, pools),
        encode_boxed_set(&acc.dyn_unsized, pools),
        dyn_zsts,
        acc.any_dyn_unref,
        acc.zst_erased_refs
            .iter()
            .map(|(k, v)| (encode_zst_key(*k, pools), encode_boxed_set(v, pools)))
            .collect(),
        acc.zst_ptr_edges
            .iter()
            .map(|&(a, b)| (encode_zst_key(a, pools), encode_zst_key(b, pools)))
            .collect(),
        acc.observed_zst_ptrs
            .iter()
            .map(|&z| encode_zst_key(z, pools))
            .collect(),
    );
    let part2: WireBoxScanAccPart2 = (
        acc.zst_field_containers
            .iter()
            .map(|(k, v)| (encode_zst_key(*k, pools), encode_boxed_set(v, pools)))
            .collect(),
        acc.ref_to_raw_zst_ptrs
            .iter()
            .map(|&z| encode_zst_key(z, pools))
            .collect(),
        acc.field_slot_containers
            .iter()
            .map(|(k, v)| (encode_field_slot_key(*k, pools), encode_boxed_set(v, pools)))
            .collect(),
        acc.slot_ptr_edges
            .iter()
            .map(|&(a, b)| {
                (
                    encode_field_slot_key(a, pools),
                    encode_field_slot_key(b, pools),
                )
            })
            .collect(),
        acc.slot_to_zst_edges
            .iter()
            .map(|&(f, z)| (encode_field_slot_key(f, pools), encode_zst_key(z, pools)))
            .collect(),
        acc.observed_slot_ptrs
            .iter()
            .map(|&f| encode_field_slot_key(f, pools))
            .collect(),
        acc.ref_to_raw_slot_ptrs
            .iter()
            .map(|&f| encode_field_slot_key(f, pools))
            .collect(),
        acc.needs_weakmap_box
            .iter()
            .map(|&d| pools.intern_def(d))
            .collect(),
        encode_boxed_set(&acc.raw_field_projected, pools),
    );
    (part1, part2)
}

fn decode_box_acc(
    raw: WireBoxScanAcc,
    resolver: &WirePoolsResolver<'_>,
) -> Option<CompactBoxScanAcc> {
    let (
        (
            boxed_raw,
            copy_one_raw,
            tail_raw,
            dyn_raw,
            (dyn_zst_all, dyn_zst_vec),
            any_dyn_unref,
            zst_erased_raw,
            zst_edges_raw,
            obs_zst_raw,
        ),
        (
            zst_field_raw,
            ref_raw_zst_raw,
            field_slot_raw,
            slot_edges_raw,
            slot_to_zst_raw,
            obs_slot_raw,
            ref_raw_slot_raw,
            weakmap_raw,
            raw_field_proj_raw,
        ),
    ) = raw;
    let dyn_unsized_zsts = if dyn_zst_all {
        CompactTrackedZsts::All
    } else {
        CompactTrackedZsts::Specific(try_map_vec(dyn_zst_vec, |z| decode_zst_key(z, resolver))?)
    };
    Some(CompactBoxScanAcc {
        boxed: decode_boxed_set(boxed_raw, resolver)?,
        copy_one_boxed: decode_boxed_set(copy_one_raw, resolver)?,
        tail_adts: decode_boxed_set(tail_raw, resolver)?,
        dyn_unsized: decode_boxed_set(dyn_raw, resolver)?,
        dyn_unsized_zsts,
        any_dyn_unref,
        zst_erased_refs: try_map_vec(zst_erased_raw, |(k, v)| {
            Some((decode_zst_key(k, resolver)?, decode_boxed_set(v, resolver)?))
        })?,
        zst_ptr_edges: try_map_vec(zst_edges_raw, |(a, b)| {
            Some((decode_zst_key(a, resolver)?, decode_zst_key(b, resolver)?))
        })?,
        observed_zst_ptrs: try_map_vec(obs_zst_raw, |z| decode_zst_key(z, resolver))?,
        zst_field_containers: try_map_vec(zst_field_raw, |(k, v)| {
            Some((decode_zst_key(k, resolver)?, decode_boxed_set(v, resolver)?))
        })?,
        ref_to_raw_zst_ptrs: try_map_vec(ref_raw_zst_raw, |z| decode_zst_key(z, resolver))?,
        field_slot_containers: try_map_vec(field_slot_raw, |(k, v)| {
            Some((
                decode_field_slot_key(k, resolver)?,
                decode_boxed_set(v, resolver)?,
            ))
        })?,
        slot_ptr_edges: try_map_vec(slot_edges_raw, |(a, b)| {
            Some((
                decode_field_slot_key(a, resolver)?,
                decode_field_slot_key(b, resolver)?,
            ))
        })?,
        slot_to_zst_edges: try_map_vec(slot_to_zst_raw, |(f, z)| {
            Some((
                decode_field_slot_key(f, resolver)?,
                decode_zst_key(z, resolver)?,
            ))
        })?,
        observed_slot_ptrs: try_map_vec(obs_slot_raw, |f| decode_field_slot_key(f, resolver))?,
        ref_to_raw_slot_ptrs: try_map_vec(ref_raw_slot_raw, |f| {
            decode_field_slot_key(f, resolver)
        })?,
        needs_weakmap_box: try_map_vec(weakmap_raw, |d| resolver.def(d))?,
        raw_field_projected: decode_boxed_set(raw_field_proj_raw, resolver)?,
    })
}

#[inline]
const fn encode_field_ref_dep(dep: PartFieldRefCallDep) -> WireFieldRefCallDep {
    (dep.callee, dep.arg_idx, dep.needs_no_ret)
}

#[inline]
fn decode_field_ref_dep(
    raw: WireFieldRefCallDep,
    resolver: &WirePoolsResolver<'_>,
) -> Option<PartFieldRefCallDep> {
    let (callee_idx, arg_idx, needs_no_ret) = raw;
    if arg_idx >= 64 {
        return None;
    }
    Some(PartFieldRefCallDep {
        callee: resolver.check_str(callee_idx)?,
        arg_idx,
        needs_no_ret,
    })
}

fn encode_param_summaries(params: &[PartFieldRefParamSummary]) -> Vec<WireFieldRefParamSummary> {
    params
        .iter()
        .map(|p| {
            (
                p.param_idx,
                p.deps_may_ret
                    .iter()
                    .map(|&d| encode_field_ref_dep(d))
                    .collect(),
                p.deps_no_ret
                    .as_ref()
                    .map(|deps| deps.iter().map(|&d| encode_field_ref_dep(d)).collect()),
            )
        })
        .collect()
}

fn decode_param_summaries(
    raw: Vec<WireFieldRefParamSummary>,
    resolver: &WirePoolsResolver<'_>,
) -> Option<Vec<PartFieldRefParamSummary>> {
    try_map_vec(raw, |(param_idx, may_raw, no_raw)| {
        if param_idx >= 64 {
            return None;
        }
        let deps_may_ret = try_map_vec(may_raw, |d| decode_field_ref_dep(d, resolver))?;
        let deps_no_ret = match no_raw {
            Some(v) => Some(try_map_vec(v, |d| decode_field_ref_dep(d, resolver))?),
            None => None,
        };
        Some(PartFieldRefParamSummary {
            param_idx,
            deps_may_ret,
            deps_no_ret,
        })
    })
}

fn encode_addr_free_unsize_dep(
    dep: AddrFreeUnsizeDep,
    pools: &mut WirePoolsBuilder,
) -> WireAddrFreeUnsizeDep {
    (
        pools.intern_type(dep.concrete),
        pools.intern_type(dep.peeled),
        pools.intern_def(dep.principal),
        dep.is_deep,
    )
}

fn decode_addr_free_unsize_dep(
    raw: WireAddrFreeUnsizeDep,
    resolver: &WirePoolsResolver<'_>,
) -> Option<AddrFreeUnsizeDep> {
    let (concrete_idx, peeled_idx, principal_idx, is_deep) = raw;
    Some(AddrFreeUnsizeDep {
        concrete: resolver.ty(concrete_idx)?,
        peeled: resolver.ty(peeled_idx)?,
        principal: resolver.def(principal_idx)?,
        is_deep,
    })
}

fn encode_addr_free_param_summaries(
    params: &[PartAddrFreeParamSummary],
    pools: &mut WirePoolsBuilder,
) -> Vec<WireAddrFreeParamSummary> {
    params
        .iter()
        .map(|p| {
            (
                p.param_idx,
                p.deps_may_ret
                    .iter()
                    .map(|&d| encode_field_ref_dep(d))
                    .collect(),
                p.deps_no_ret
                    .as_ref()
                    .map(|deps| deps.iter().map(|&d| encode_field_ref_dep(d)).collect()),
                p.unsize_deps_may_ret
                    .iter()
                    .map(|&u| encode_addr_free_unsize_dep(u, pools))
                    .collect(),
                p.unsize_deps_no_ret.as_ref().map(|us| {
                    us.iter()
                        .map(|&u| encode_addr_free_unsize_dep(u, pools))
                        .collect()
                }),
            )
        })
        .collect()
}

fn decode_addr_free_param_summaries(
    raw: Vec<WireAddrFreeParamSummary>,
    resolver: &WirePoolsResolver<'_>,
) -> Option<Vec<PartAddrFreeParamSummary>> {
    try_map_vec(raw, |(param_idx, may_raw, no_raw, umay_raw, uno_raw)| {
        if param_idx >= 64 {
            return None;
        }
        let deps_may_ret = try_map_vec(may_raw, |d| decode_field_ref_dep(d, resolver))?;
        let deps_no_ret = match no_raw {
            Some(v) => Some(try_map_vec(v, |d| decode_field_ref_dep(d, resolver))?),
            None => None,
        };
        let unsize_deps_may_ret =
            try_map_vec(umay_raw, |u| decode_addr_free_unsize_dep(u, resolver))?;
        let unsize_deps_no_ret = match uno_raw {
            Some(v) => Some(try_map_vec(v, |u| {
                decode_addr_free_unsize_dep(u, resolver)
            })?),
            None => None,
        };
        Some(PartAddrFreeParamSummary {
            param_idx,
            deps_may_ret,
            deps_no_ret,
            unsize_deps_may_ret,
            unsize_deps_no_ret,
        })
    })
}

impl PartitionHeapFacts {
    /// Serializes these partition heap/byte-view facts into a compact, deterministic postcard byte
    /// vector.
    pub fn to_wire_bytes(&self) -> Vec<u8> {
        let mut pools = WirePoolsBuilder::default();
        let items: Vec<WireItemHeapFactRef<'_>> = self
            .items
            .iter()
            .map(|item| {
                let core: WireItemCoreRef<'_> = (
                    item.name,
                    item.kind,
                    item.flags,
                    item.std_op,
                    item.item_refs.as_slice(),
                    item.dead_intrinsic_fallbacks.as_slice(),
                    item.bv_direct_refs.as_slice(),
                    item.unsize_vtable_queries
                        .iter()
                        .map(|&(ty, def)| (pools.intern_type(ty), def.map(|d| pools.intern_def(d))))
                        .collect(),
                );
                let extra: WireItemExtra = (
                    item.jir_callees
                        .iter()
                        .map(|&edge| match edge.guard {
                            HeapCalleeGuard::Always => (edge.callee, 0, None, 0),
                            HeapCalleeGuard::StandardCall(op) => (edge.callee, 1, Some(op), 0),
                            HeapCalleeGuard::VecResizeTa => (edge.callee, 2, None, 0),
                            HeapCalleeGuard::DropMask(mask) => (edge.callee, 3, None, mask),
                        })
                        .collect(),
                    item.packed_arr_candidates
                        .iter()
                        .map(|&t| pools.intern_type(t))
                        .collect(),
                    item.packed_arr_disqualified
                        .iter()
                        .map(|&t| pools.intern_type(t))
                        .collect(),
                    item.box_acc
                        .as_deref()
                        .map(|acc| encode_box_acc(acc, &mut pools)),
                    encode_param_summaries(&item.field_ref_params),
                    encode_addr_free_param_summaries(&item.addr_free_ref_params, &mut pools),
                    item.pending_field_slot_borrows
                        .iter()
                        .map(|b| {
                            (
                                encode_field_slot_key(b.key, &mut pools),
                                encode_boxed_set(&b.containers, &mut pools),
                                b.deps.iter().map(|&d| encode_field_ref_dep(d)).collect(),
                            )
                        })
                        .collect(),
                    item.raw_alloc
                        .as_deref()
                        .map(|s| encode_raw_alloc_summary(s, &mut pools)),
                );
                (core, extra)
            })
            .collect();

        let vtables: Vec<WireVtable> = self
            .vtables
            .iter()
            .map(|&(concrete, principal, name_idx)| {
                (
                    pools.intern_type(concrete),
                    principal.map(|d| pools.intern_def(d)),
                    name_idx,
                )
            })
            .collect();

        let refs: WireRefs = (
            self.referenced_adt_defs
                .iter()
                .map(|&d| pools.intern_def(d))
                .collect(),
            self.referenced_adt_types
                .iter()
                .map(|&t| pools.intern_type(t))
                .collect(),
            self.referenced_non_adt_keys
                .iter()
                .map(|k| encode_non_adt_box_key(k, &mut pools))
                .collect(),
            self.referenced_zst_keys
                .iter()
                .map(|&z| encode_zst_key(z, &mut pools))
                .collect(),
            self.referenced_arr_vec_types
                .iter()
                .map(|&t| pools.intern_type(t))
                .collect(),
        );

        let v9_extra_wire = (
            self.ptr_world_items
                .iter()
                .map(|(&idx, pw)| (idx, pw.to_wire_bytes()))
                .collect::<Vec<_>>(),
            self.vec_int_types
                .iter()
                .map(|(&idx, (tys, all))| {
                    (
                        idx,
                        tys.iter()
                            .map(|&t| pools.intern_type(t))
                            .collect::<Vec<_>>(),
                        *all,
                    )
                })
                .collect::<Vec<_>>(),
            self.rc_retype_types
                .iter()
                .map(|(&idx, tys)| {
                    (
                        idx,
                        tys.iter()
                            .map(|&t| pools.intern_type(t))
                            .collect::<Vec<_>>(),
                    )
                })
                .collect::<Vec<_>>(),
            self.unowned_vec_consumers
                .iter()
                .map(|(&idx, tys)| {
                    (
                        idx,
                        tys.iter()
                            .map(|&t| pools.intern_type(t))
                            .collect::<Vec<_>>(),
                    )
                })
                .collect::<Vec<_>>(),
            self.item_vec_tys
                .iter()
                .map(|(&idx, &t)| (idx, pools.intern_type(t)))
                .collect::<Vec<_>>(),
            self.item_rc_slice_tys
                .iter()
                .map(|(&idx, &(rc_in, tail))| {
                    (
                        idx,
                        pools.intern_type(rc_in),
                        tail.map(|t| pools.intern_type(t)),
                    )
                })
                .collect::<Vec<_>>(),
            self.offset0_only_params
                .iter()
                .map(|(&idx, ps)| {
                    (
                        idx,
                        ps.iter()
                            .map(|p| (p.param_idx, p.writes, p.deps.clone()))
                            .collect::<Vec<_>>(),
                    )
                })
                .collect::<Vec<_>>(),
            self.std_crate_ids.as_slice(),
        );
        let v9_extra_bytes = postcard::to_allocvec(&v9_extra_wire)
            .expect("invariant: PartitionHeapFacts v9 extra serialization is infallible");

        let wire: WirePartitionHeapFactsRef<'_> = (
            PARTITION_HEAP_FACTS_SCHEMA,
            self.allocator_provider,
            self.has_native_type_candidate,
            (self.str_pool.as_slice(), pools.defs, pools.types),
            items,
            vtables,
            refs,
            v9_extra_bytes,
        );
        postcard::to_allocvec(&wire)
            .expect("invariant: PartitionHeapFacts postcard serialization is infallible")
    }

    /// Decodes a [`PartitionHeapFacts`] blob, failing closed (`None`) on any schema mismatch,
    /// trailing bytes, corrupt enum tag, invalid bitflag, or out-of-bounds pool index.
    pub fn from_wire_bytes(bytes: &[u8]) -> Option<Self> {
        crate::profile::time("heap_facts.decode", || Self::from_wire_bytes_inner(bytes))
    }

    fn from_wire_bytes_inner(bytes: &[u8]) -> Option<Self> {
        let (
            (
                schema,
                allocator_provider,
                has_native_type_candidate,
                (strs, defs, types),
                items_raw,
                vtables_raw,
                (ref_defs_raw, ref_adt_tys_raw, ref_non_adt_raw, ref_zst_raw, ref_arr_vec_raw),
                v9_extra_bytes,
            ),
            rest,
        ) = postcard::take_from_bytes::<WirePartitionHeapFacts>(bytes).ok()?;
        if !rest.is_empty() || schema != PARTITION_HEAP_FACTS_SCHEMA {
            return None;
        }
        let resolver = WirePoolsResolver {
            str_len: strs.len(),
            defs: &defs,
            types: &types,
        };

        let items = try_map_vec(items_raw, |(core, extra)| {
            decode_item_heap_fact(core, extra, &resolver)
        })?;

        let vtables = try_map_vec(vtables_raw, |(ty_idx, def_idx, name_idx)| {
            let concrete = resolver.ty(ty_idx)?;
            let principal = match def_idx {
                Some(d) => Some(resolver.def(d)?),
                None => None,
            };
            let name = resolver.check_str(name_idx)?;
            Some((concrete, principal, name))
        })?;

        let referenced_adt_defs = try_map_vec(ref_defs_raw, |d| resolver.def(d))?;
        let referenced_adt_types = try_map_vec(ref_adt_tys_raw, |t| resolver.ty(t))?;
        let referenced_non_adt_keys =
            try_map_vec(ref_non_adt_raw, |k| decode_non_adt_box_key(k, &resolver))?;
        let referenced_zst_keys = try_map_vec(ref_zst_raw, |z| decode_zst_key(z, &resolver))?;
        let referenced_arr_vec_types = try_map_vec(ref_arr_vec_raw, |t| resolver.ty(t))?;

        type WireOffset0Raw = Vec<(u32, Vec<(u8, bool, Vec<(u32, u8)>)>)>;
        type WireV9Extra = (
            Vec<(u32, Vec<u8>)>,
            Vec<(u32, Vec<u32>, bool)>,
            Vec<(u32, Vec<u32>)>,
            Vec<(u32, Vec<u32>)>,
            Vec<(u32, u32)>,
            Vec<(u32, u32, Option<u32>)>,
            WireOffset0Raw,
            Vec<u64>,
        );
        let (
            (
                pw_items_raw,
                vec_int_raw,
                rc_retype_raw,
                unowned_vec_raw,
                item_vec_raw,
                item_rc_raw,
                offset0_raw,
                std_crate_ids,
            ),
            v9_rest,
        ) = postcard::take_from_bytes::<WireV9Extra>(&v9_extra_bytes).ok()?;
        if !v9_rest.is_empty() {
            return None;
        }
        let mut ptr_world_items = BTreeMap::new();
        for (idx, pw_bytes) in pw_items_raw {
            ptr_world_items.insert(idx, PtrWorldPartitionSummary::from_wire_bytes(&pw_bytes)?);
        }
        let mut vec_int_types = BTreeMap::new();
        for (idx, tys, all) in vec_int_raw {
            vec_int_types.insert(idx, (try_map_vec(tys, |t| resolver.ty(t))?, all));
        }
        let mut rc_retype_types = BTreeMap::new();
        for (idx, tys) in rc_retype_raw {
            rc_retype_types.insert(idx, try_map_vec(tys, |t| resolver.ty(t))?);
        }
        let mut unowned_vec_consumers = BTreeMap::new();
        for (idx, tys) in unowned_vec_raw {
            unowned_vec_consumers.insert(idx, try_map_vec(tys, |t| resolver.ty(t))?);
        }
        let mut item_vec_tys = BTreeMap::new();
        for (idx, t) in item_vec_raw {
            item_vec_tys.insert(idx, resolver.ty(t)?);
        }
        let mut item_rc_slice_tys = BTreeMap::new();
        for (idx, rc_in, tail) in item_rc_raw {
            let tail_ty = match tail {
                Some(t) => Some(resolver.ty(t)?),
                None => None,
            };
            item_rc_slice_tys.insert(idx, (resolver.ty(rc_in)?, tail_ty));
        }
        let mut offset0_only_params = BTreeMap::new();
        for (idx, ps_raw) in offset0_raw {
            let mut ps = Vec::with_capacity(ps_raw.len());
            for (param_idx, writes, deps_raw) in ps_raw {
                let mut deps = Vec::with_capacity(deps_raw.len());
                for (callee_idx, arg_idx) in deps_raw {
                    deps.push((resolver.check_str(callee_idx)?, arg_idx));
                }
                ps.push(PartOffset0ParamSummary {
                    param_idx,
                    writes,
                    deps,
                });
            }
            offset0_only_params.insert(idx, ps);
        }

        Some(Self {
            allocator_provider,
            has_native_type_candidate,
            str_pool: strs,
            items,
            vtables,
            referenced_adt_defs,
            referenced_adt_types,
            referenced_non_adt_keys,
            referenced_zst_keys,
            referenced_arr_vec_types,
            vec_int_types,
            rc_retype_types,
            unowned_vec_consumers,
            item_vec_tys,
            item_rc_slice_tys,
            ptr_world_items,
            offset0_only_params,
            std_crate_ids,
        })
    }
}

fn decode_item_heap_fact(
    core: WireItemCore,
    extra: WireItemExtra,
    resolver: &WirePoolsResolver<'_>,
) -> Option<ItemHeapFact> {
    let (
        name_idx,
        kind,
        flags,
        std_op,
        item_refs,
        dead_intrinsic_fallbacks,
        bv_direct_refs,
        vtable_queries_raw,
    ) = core;
    if (flags & !ALL_VALID_FLAGS) != 0 {
        return None;
    }
    let name = resolver.check_str(name_idx)?;
    if !resolver.check_strs(&item_refs)
        || !resolver.check_strs(&dead_intrinsic_fallbacks)
        || !resolver.check_strs(&bv_direct_refs)
    {
        return None;
    }

    let (
        callees_raw,
        packed_cand_raw,
        packed_disq_raw,
        box_acc_raw,
        field_params_raw,
        addr_free_params_raw,
        pending_borrows_raw,
        raw_alloc_raw,
    ) = extra;

    let unsize_vtable_queries = try_map_vec(vtable_queries_raw, |(ty_idx, def_idx)| {
        let ty = resolver.ty(ty_idx)?;
        let def = match def_idx {
            Some(d) => Some(resolver.def(d)?),
            None => None,
        };
        Some((ty, def))
    })?;

    let jir_callees = try_map_vec(callees_raw, |(callee_idx, tag, op_opt, mask)| {
        let callee = resolver.check_str(callee_idx)?;
        let guard = match (tag, op_opt, mask) {
            (0, None, 0) => HeapCalleeGuard::Always,
            (1, Some(op), 0) => HeapCalleeGuard::StandardCall(op),
            (2, None, 0) => HeapCalleeGuard::VecResizeTa,
            (3, None, m) if m != 0 && (m & !ALL_DROP_SKIP_BITS) == 0 => {
                HeapCalleeGuard::DropMask(m)
            }
            _ => return None,
        };
        Some(HeapCalleeEdge { callee, guard })
    })?;

    let packed_arr_candidates = try_map_vec(packed_cand_raw, |i| resolver.ty(i))?;
    let packed_arr_disqualified = try_map_vec(packed_disq_raw, |i| resolver.ty(i))?;
    let box_acc = match box_acc_raw {
        Some(raw) => Some(Box::new(decode_box_acc(raw, resolver)?)),
        None => None,
    };
    let field_ref_params = decode_param_summaries(field_params_raw, resolver)?;
    let addr_free_ref_params = decode_addr_free_param_summaries(addr_free_params_raw, resolver)?;
    let pending_field_slot_borrows =
        try_map_vec(pending_borrows_raw, |(key_raw, cont_raw, deps_raw)| {
            let key = decode_field_slot_key(key_raw, resolver)?;
            let containers = decode_boxed_set(cont_raw, resolver)?;
            let deps = try_map_vec(deps_raw, |d| decode_field_ref_dep(d, resolver))?;
            Some(PartPendingFieldSlotBorrow {
                key,
                containers,
                deps,
            })
        })?;

    let raw_alloc = match raw_alloc_raw {
        Some(raw) => Some(Box::new(decode_raw_alloc_summary(raw, resolver)?)),
        None => None,
    };

    Some(ItemHeapFact {
        name,
        kind,
        flags,
        std_op,
        item_refs,
        dead_intrinsic_fallbacks,
        bv_direct_refs,
        unsize_vtable_queries,
        jir_callees,
        packed_arr_candidates,
        packed_arr_disqualified,
        box_acc,
        field_ref_params,
        addr_free_ref_params,
        pending_field_slot_borrows,
        raw_alloc,
    })
}

fn encode_raw_alloc_carrier(
    carrier: RawAllocCarrier,
    pools: &mut WirePoolsBuilder,
) -> WireRawAllocCarrier {
    match carrier {
        RawAllocCarrier::DirectPtr => (0, 0, 0),
        RawAllocCarrier::StructField { adt_def, field_idx } => {
            (1, pools.intern_def(adt_def), field_idx)
        }
    }
}

fn decode_raw_alloc_carrier(
    raw: WireRawAllocCarrier,
    resolver: &WirePoolsResolver<'_>,
) -> Option<RawAllocCarrier> {
    match raw {
        (0, 0, 0) => Some(RawAllocCarrier::DirectPtr),
        (1, def_idx, field_idx) => Some(RawAllocCarrier::StructField {
            adt_def: resolver.def(def_idx)?,
            field_idx,
        }),
        _ => None,
    }
}

fn encode_call_site_handling(
    h: CallSiteHandling,
    pools: &mut WirePoolsBuilder,
) -> WireCallSiteHandling {
    match h {
        CallSiteHandling::ByteInitialized => (0, 0, 0),
        CallSiteHandling::Forwards(RawAllocCarrier::DirectPtr) => (1, 0, 0),
        CallSiteHandling::Forwards(RawAllocCarrier::StructField { adt_def, field_idx }) => {
            (2, pools.intern_def(adt_def), field_idx)
        }
        CallSiteHandling::EscapesUninitialized => (3, 0, 0),
    }
}

fn decode_call_site_handling(
    raw: WireCallSiteHandling,
    resolver: &WirePoolsResolver<'_>,
) -> Option<CallSiteHandling> {
    match raw {
        (0, 0, 0) => Some(CallSiteHandling::ByteInitialized),
        (1, 0, 0) => Some(CallSiteHandling::Forwards(RawAllocCarrier::DirectPtr)),
        (2, def_idx, field_idx) => Some(CallSiteHandling::Forwards(RawAllocCarrier::StructField {
            adt_def: resolver.def(def_idx)?,
            field_idx,
        })),
        (3, 0, 0) => Some(CallSiteHandling::EscapesUninitialized),
        _ => None,
    }
}

fn encode_raw_alloc_summary(
    summary: &PartRawAllocSummary,
    pools: &mut WirePoolsBuilder,
) -> WireRawAllocSummary {
    (
        summary
            .direct_return_carrier
            .map(|c| encode_raw_alloc_carrier(c, pools)),
        summary.has_locally_initialized_alloc,
        summary
            .call_sites
            .iter()
            .map(|site| {
                (
                    site.callee,
                    encode_call_site_handling(site.if_direct_ptr, pools),
                    site.if_struct_fields
                        .iter()
                        .map(|&(d, f, h)| {
                            (pools.intern_def(d), f, encode_call_site_handling(h, pools))
                        })
                        .collect(),
                )
            })
            .collect(),
        summary.addr_taken_callees.clone(),
        summary.param0_non_scalar_unscale_size,
        summary.catch_unwind_checks.clone(),
    )
}

fn decode_raw_alloc_summary(
    raw: WireRawAllocSummary,
    resolver: &WirePoolsResolver<'_>,
) -> Option<PartRawAllocSummary> {
    let (direct_raw, has_local, sites_raw, addr_taken, param0_unscale, catch_checks) = raw;
    if !resolver.check_strs(&addr_taken) {
        return None;
    }
    for &(callee_idx, _) in &catch_checks {
        resolver.check_str(callee_idx)?;
    }
    let direct_return_carrier = match direct_raw {
        Some(c) => Some(decode_raw_alloc_carrier(c, resolver)?),
        None => None,
    };
    let call_sites = try_map_vec(sites_raw, |(callee_idx, direct_h, fields_raw)| {
        let callee = resolver.check_str(callee_idx)?;
        let if_direct_ptr = decode_call_site_handling(direct_h, resolver)?;
        let if_struct_fields = try_map_vec(fields_raw, |(def_idx, field_idx, h_raw)| {
            Some((
                resolver.def(def_idx)?,
                field_idx,
                decode_call_site_handling(h_raw, resolver)?,
            ))
        })?;
        Some(PartRawAllocCallSite {
            callee,
            if_direct_ptr,
            if_struct_fields,
        })
    })?;
    Some(PartRawAllocSummary {
        direct_return_carrier,
        has_locally_initialized_alloc: has_local,
        call_sites,
        addr_taken_callees: addr_taken,
        param0_non_scalar_unscale_size: param0_unscale,
        catch_unwind_checks: catch_checks,
    })
}

// -------------------------------------------------------------------------------------------
// Per-partition scanner (zero sibling body decoding)
// -------------------------------------------------------------------------------------------

fn collect_const_refs<'a>(c: &ConstTree, interns: &'a Interns, out: &mut BTreeSet<&'a str>) {
    let _ = visit_const_tree_refs(c, &mut |r| {
        let str_id = match r {
            ConstTreeRef::Global(target) => target.link_name(),
            ConstTreeRef::StaticAccess(stat) => Some(stat.link_name),
            ConstTreeRef::Vtable(vtable) => Some(vtable),
        };
        if let Some(s) = str_id.and_then(|id| interns.str(id)) {
            out.insert(s);
        }
        ControlFlow::<()>::Continue(())
    });
}

#[derive(Default)]
struct StrPoolBuilder {
    index: FastMap<JsName, u32>,
    strs: Vec<JsName>,
}

impl StrPoolBuilder {
    fn intern_str(&mut self, s: &str) -> u32 {
        if let Some(&idx) = self.index.get(s) {
            return idx;
        }
        let idx = self.strs.len() as u32;
        let name = JsName::new(s.to_owned());
        self.strs.push(name.clone());
        self.index.insert(name, idx);
        idx
    }

    fn intern_name(&mut self, name: &JsName) -> u32 {
        if let Some(&idx) = self.index.get(name.as_str()) {
            return idx;
        }
        let idx = self.strs.len() as u32;
        self.strs.push(name.clone());
        self.index.insert(name.clone(), idx);
        idx
    }
}

struct ExtractedJirEdges {
    bv_direct_refs: Vec<u32>,
    unsize_vtable_queries: Vec<(TypeId, Option<DefinitionId>)>,
    jir_callees: Vec<HeapCalleeEdge>,
    conv_flags: u32,
}

fn extract_jir_edges_and_refs(
    item: &LinkItem,
    func: &Func,
    interns: &Interns,
    str_pool: &mut StrPoolBuilder,
) -> ExtractedJirEdges {
    let ty_table = &interns.types;
    let reached = reachable_blocks(func, ty_table);
    let mut bv_refs: BTreeSet<&str> = BTreeSet::new();
    let mut unsize_queries: BTreeSet<(TypeId, Option<DefinitionId>)> = BTreeSet::new();
    let mut heap_edges: BTreeSet<(&str, HeapCalleeGuard)> = BTreeSet::new();
    let mut always_callees: BTreeSet<&str> = BTreeSet::new();
    let mut has_closure_coercion = false;
    let mut has_host = false;
    let mut conv_flags = 0u32;

    for b_id in reached {
        let Some(block) = func.blocks.get(b_id) else {
            continue;
        };
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    if semantic.is_host() {
                        has_host = true;
                    }
                    if let CallSemantic::Standard(std_op) = semantic {
                        match *std_op {
                            StandardOperation::NativeVecFromRawParts => {
                                conv_flags |= FLAG_NATIVE_VEC_FROM_RAW_PARTS;
                            }
                            StandardOperation::NativeStrIntoBytes => {
                                conv_flags |= FLAG_NATIVE_STR_INTO_BYTES;
                            }
                            StandardOperation::NativeStrFromVec => {
                                conv_flags |= FLAG_NATIVE_STR_FROM_VEC;
                            }
                            StandardOperation::NativeStrCapacity => {
                                conv_flags |= FLAG_NATIVE_STR_CAPACITY;
                            }
                            _ => {}
                        }
                    }
                    let callee_str = match callee {
                        RCallee::Direct { link_name, .. } => interns.str(*link_name),
                        RCallee::Foreign { symbol, .. } => interns.str(*symbol),
                        _ => None,
                    };
                    if let Some(s) = callee_str {
                        bv_refs.insert(s);
                        let guard = match semantic {
                            CallSemantic::Standard(std_op) => {
                                if *std_op == StandardOperation::VecResize
                                    && vec_resize_is_ta(func, ty_table, interns, args)
                                {
                                    HeapCalleeGuard::VecResizeTa
                                } else if std_op_ever_skipped_in_reachability(*std_op) {
                                    HeapCalleeGuard::StandardCall(*std_op)
                                } else {
                                    HeapCalleeGuard::Always
                                }
                            }
                            _ => HeapCalleeGuard::Always,
                        };
                        if guard == HeapCalleeGuard::Always {
                            always_callees.insert(s);
                        }
                        heap_edges.insert((s, guard));
                    }
                }
                OpKind::Intrinsic {
                    name,
                    fallback,
                    args,
                    ..
                } => {
                    let intr_name = interns.str(*name);
                    if intr_name == Some("const_eval_select") {
                        if let Some(rt_arg) = args.get(2) {
                            let ty = func.values[*rt_arg].ty;
                            if let Some(TypeKind::FnDef {
                                instance: Some(d), ..
                            }) = value::kind(ty_table, ty_table.peeled(ty))
                            {
                                if let Some(s) = interns.str(d.link_name) {
                                    bv_refs.insert(s);
                                }
                            }
                        }
                    }
                    if !intr_name.is_some_and(intrinsic_never_uses_fallback) {
                        if let Some(d) = fallback {
                            if let Some(s) = interns.str(d.link_name) {
                                if item.refs.contains(s) {
                                    bv_refs.insert(s);
                                }
                                always_callees.insert(s);
                                heap_edges.insert((s, HeapCalleeGuard::Always));
                            }
                        }
                    }
                }
                OpKind::Drop {
                    root,
                    path,
                    glue: DropGlue::Direct(target),
                } => {
                    if let Some(s) = interns.str(target.link_name) {
                        bv_refs.insert(s);
                        let mut drop_mask = 0u8;
                        if drop_targets_native_string(func, ty_table, root, path) {
                            drop_mask |= DROP_SKIP_NSTR;
                        }
                        if drop_targets_noop_native_vec(
                            func, ty_table, interns, root, path, false, true,
                        ) {
                            drop_mask |= DROP_SKIP_NVEC;
                        } else if drop_targets_noop_native_vec(
                            func, ty_table, interns, root, path, true, true,
                        ) {
                            drop_mask |= DROP_SKIP_NVEC_NSTR;
                        }
                        let guard = if drop_mask == 0 {
                            HeapCalleeGuard::Always
                        } else {
                            HeapCalleeGuard::DropMask(drop_mask)
                        };
                        if guard == HeapCalleeGuard::Always {
                            always_callees.insert(s);
                        }
                        heap_edges.insert((s, guard));
                    }
                }
                OpKind::Const(c) => {
                    collect_const_refs(c, interns, &mut bv_refs);
                }
                OpKind::VtableEq { vtable, .. } => {
                    if let Some(s) = interns.str(*vtable) {
                        bv_refs.insert(s);
                    }
                }
                OpKind::Cast { kind, from, to, .. } => {
                    match value::kind(ty_table, ty_table.peeled(*from)) {
                        Some(TypeKind::FnDef {
                            instance: Some(d), ..
                        }) => {
                            if let Some(s) = interns.str(d.link_name) {
                                bv_refs.insert(s);
                            }
                        }
                        Some(TypeKind::Closure { .. }) => {
                            has_closure_coercion = true;
                        }
                        _ => {}
                    }
                    if *kind == CastKind::PointerCoercion {
                        collect_unsize_vtable_keys(ty_table, *from, *to, &mut unsize_queries);
                    }
                }
                OpKind::Host { .. } => {
                    has_host = true;
                }
                _ => {}
            }
        }
    }

    for r in &item.refs {
        let s = r.as_str();
        if has_host || s.starts_with("vtable$") || (has_closure_coercion && s.contains("closure")) {
            bv_refs.insert(s);
        }
    }

    // If a callee already has an unconditional edge, redundant conditional edges to the same
    // callee cannot change reachability.
    let jir_callees: Vec<HeapCalleeEdge> = heap_edges
        .into_iter()
        .filter(|&(s, guard)| guard == HeapCalleeGuard::Always || !always_callees.contains(s))
        .map(|(s, guard)| HeapCalleeEdge {
            callee: str_pool.intern_str(s),
            guard,
        })
        .collect();

    let bv_direct_refs: Vec<u32> = bv_refs
        .into_iter()
        .map(|s| str_pool.intern_str(s))
        .collect();
    let unsize_vtable_queries: Vec<(TypeId, Option<DefinitionId>)> =
        unsize_queries.into_iter().collect();

    ExtractedJirEdges {
        bv_direct_refs,
        unsize_vtable_queries,
        jir_callees,
        conv_flags,
    }
}

const fn std_op_ever_skipped_in_reachability(op: StandardOperation) -> bool {
    const ALL_ON: InterceptedOpPolicy = InterceptedOpPolicy {
        typed_heap: true,
        rc_alloc_slice: true,
        native_string: true,
        native_vec: true,
        fat_str: false,
        skip_fast_str_hooks: true,
    };
    ALL_ON.skips_hook_in_reachability(op)
}

fn fallback_item_flags(item: &LinkItem) -> u32 {
    let mut flags = 0u32;
    if item.kind == ItemKind::Fn {
        if item.js.contains("__rt.unscale(")
            || item.js.contains("__rt.unscale_uninit(")
            || item.js.contains("__rt.unscale_1_ind(")
            || item.js.contains("__rt.pod_unbyte_view(")
            || item.js.contains("__rt.retype(")
        {
            flags |= FLAG_FB_BYTE_RETYPE;
        }
        if item.js.contains("__rt.nstr_into_vec(")
            || item.js.contains("mires_str_into_bytes")
            || item
                .refs
                .iter()
                .any(|r| r.as_str().contains("mires_str_into_bytes"))
        {
            flags |= FLAG_NATIVE_STR_INTO_BYTES;
        }
        if item.js.contains("mires_str_from_vec_unchecked")
            || item
                .refs
                .iter()
                .any(|r| r.as_str().contains("mires_str_from_vec_unchecked"))
        {
            flags |= FLAG_NATIVE_STR_FROM_VEC;
        }
        if item.js.contains("mires_str_capacity")
            || item
                .refs
                .iter()
                .any(|r| r.as_str().contains("mires_str_capacity"))
        {
            flags |= FLAG_NATIVE_STR_CAPACITY;
        }
        if item.js.contains("__rt.nv_from_raw_parts(")
            || item.js.contains("mires_vec_from_raw_parts")
            || item
                .refs
                .iter()
                .any(|r| r.as_str().contains("mires_vec_from_raw_parts"))
        {
            flags |= FLAG_NATIVE_VEC_FROM_RAW_PARTS;
        }
        if item.debug_path.contains("alloc::string")
            || item.name.as_str().contains("alloc$string$")
            || item.js.contains(".vec")
        {
            flags |= FLAG_USES_STRING_INTERNALS;
        }
        if item.debug_path.contains("alloc::vec")
            || item.name.as_str().contains("alloc$vec$")
            || item.js.contains(".buf")
        {
            flags |= FLAG_USES_VEC_INTERNALS;
        }
        if item.js.contains("__rt.retype_rc(") {
            flags |= FLAG_HAS_RC_RETYPE;
        }
        flags |= FLAG_FB_SATURATE_PACKED_ARR;
    } else if item.kind == ItemKind::Static
        && (item.jir.body().and_then(Body::as_static).is_none() || item.jir.interns().is_none())
        && (item.js.contains("_nv_ea") || item.js.contains(".buf"))
    {
        if item.js.contains("__rt.retype_rc(") {
            flags |= FLAG_HAS_RC_RETYPE;
        }
        flags |= FLAG_FB_SATURATE_PACKED_ARR;
    }
    if item.js.contains("__rt.resolve_addr(") {
        flags |= FLAG_HAS_INT_TO_PTR;
    }
    if item.js.contains("__rt.ptr_mask(") || item.js.contains("__rt.ptr_bitop(") {
        flags |= FLAG_HAS_PTR_MASK_OR_BITOP;
    }
    if item.js.contains("__rt.alloc(")
        || item.js.contains("__rt.alloc_zeroed(")
        || item.js.contains("__rt.realloc(")
        || item.js.contains("__rt.dealloc(")
    {
        flags |= FLAG_FB_RAW_ALLOC;
    }
    if item.js.contains("__rt.box(")
        || item.js.contains("__rt.unref(")
        || item.js.contains("__rt.tail_ref(")
        || item.js.contains("__rt.tail_slice(")
    {
        flags |= FLAG_FB_BOXES;
    }
    flags
}

fn collect_partition_referenced_types(
    interns: &Interns,
    adt_defs: &mut BTreeSet<DefinitionId>,
    adt_types: &mut BTreeSet<TypeId>,
    non_adt_keys: &mut BTreeSet<NonAdtBoxKey>,
    zst_keys: &mut BTreeSet<ZstKey>,
    arr_vec_types: &mut BTreeSet<TypeId>,
    has_native_type_candidate: &mut bool,
) {
    let ty_table = &interns.types;
    for desc in ty_table.iter() {
        if matches!(
            desc.candidate(),
            RepresentationCandidate::Box
                | RepresentationCandidate::BTreeMap
                | RepresentationCandidate::Rc
                | RepresentationCandidate::Arc
                | RepresentationCandidate::RefCell
                | RepresentationCandidate::Mutex
                | RepresentationCandidate::RwLock
        ) || matches!(
            desc.boundary_kind(),
            BoundaryKind::StdHashMap | BoundaryKind::StdHashSet | BoundaryKind::HostHashMap
        ) {
            *has_native_type_candidate = true;
        }
        let peeled = ty_table.peeled(desc.id);
        match &desc.kind {
            TypeKind::Adt { def, kind, .. } => {
                adt_defs.insert(*def);
                if matches!(kind, AdtKind::Struct { .. }) {
                    adt_types.insert(peeled);
                }
            }
            TypeKind::Array { .. } => {}
            _ => {
                if ty_table.is_indirect(peeled) {
                    if let Some(key) = non_adt_box_key(ty_table, peeled) {
                        non_adt_keys.insert(key);
                    }
                }
            }
        }
        if ty_table.is_zst(desc.id) {
            zst_keys.insert(zst_key_of(ty_table, desc.id));
        }
        if let Some(vec_ty) = arr_global_vec_ty(ty_table, interns, desc.id) {
            arr_vec_types.insert(vec_ty);
        }
    }
}

fn intern_field_ref_params(
    raw: Vec<FieldRefParamSummary>,
    str_pool: &mut StrPoolBuilder,
) -> Vec<PartFieldRefParamSummary> {
    raw.into_iter()
        .map(|p| PartFieldRefParamSummary {
            param_idx: p.param_idx,
            deps_may_ret: p
                .deps_may_ret
                .into_iter()
                .map(|d| PartFieldRefCallDep {
                    callee: str_pool.intern_name(&d.callee),
                    arg_idx: d.arg_idx,
                    needs_no_ret: d.needs_no_ret,
                })
                .collect(),
            deps_no_ret: p.deps_no_ret.map(|deps| {
                deps.into_iter()
                    .map(|d| PartFieldRefCallDep {
                        callee: str_pool.intern_name(&d.callee),
                        arg_idx: d.arg_idx,
                        needs_no_ret: d.needs_no_ret,
                    })
                    .collect()
            }),
        })
        .collect()
}

fn intern_addr_free_params(
    raw: Vec<AddrFreeParamSummary>,
    str_pool: &mut StrPoolBuilder,
) -> Vec<PartAddrFreeParamSummary> {
    raw.into_iter()
        .map(|p| PartAddrFreeParamSummary {
            param_idx: p.param_idx,
            deps_may_ret: p
                .deps_may_ret
                .into_iter()
                .map(|d| PartFieldRefCallDep {
                    callee: str_pool.intern_name(&d.callee),
                    arg_idx: d.arg_idx,
                    needs_no_ret: d.needs_no_ret,
                })
                .collect(),
            deps_no_ret: p.deps_no_ret.map(|deps| {
                deps.into_iter()
                    .map(|d| PartFieldRefCallDep {
                        callee: str_pool.intern_name(&d.callee),
                        arg_idx: d.arg_idx,
                        needs_no_ret: d.needs_no_ret,
                    })
                    .collect()
            }),
            unsize_deps_may_ret: p.unsize_deps_may_ret,
            unsize_deps_no_ret: p.unsize_deps_no_ret,
        })
        .collect()
}

fn intern_pending_field_slot_borrows(
    raw: Vec<PendingFieldSlotBorrow>,
    str_pool: &mut StrPoolBuilder,
) -> Vec<PartPendingFieldSlotBorrow> {
    raw.into_iter()
        .map(|b| PartPendingFieldSlotBorrow {
            key: b.key,
            containers: CompactBoxedSet::from_boxed_set(&b.containers),
            deps: b
                .deps
                .into_iter()
                .map(|d| PartFieldRefCallDep {
                    callee: str_pool.intern_name(&d.callee),
                    arg_idx: d.arg_idx,
                    needs_no_ret: d.needs_no_ret,
                })
                .collect(),
        })
        .collect()
}

fn scan_bv_hazard_and_raw_alloc(
    item: &LinkItem,
    func: &Func,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    std_crate_ids: &BTreeSet<u64>,
    pod_flat: Option<&PodFlatPlan>,
    str_pool: &mut StrPoolBuilder,
) -> (u32, Option<Box<PartRawAllocSummary>>) {
    let (bv_haz, raw_alloc_summary) = analyze_func_for_partition_with_raw_alloc(
        item,
        func,
        interns,
        table,
        std_crate_ids,
        pod_flat,
    );
    let mut bv_flags = 0u32;
    if bv_haz.raw_byte_derefs {
        bv_flags |= FLAG_BV_RAW_BYTE_DEREFS;
    }
    if bv_haz.scalar_byte_views {
        bv_flags |= FLAG_BV_SCALAR_BYTE_VIEWS;
    }
    if bv_haz.raw_alloc_candidate {
        bv_flags |= FLAG_BV_RAW_ALLOC_CANDIDATE;
    }
    if bv_haz.has_catch_unwind_checks {
        bv_flags |= FLAG_BV_CATCH_UNWIND_CHECKS;
    }
    let raw_alloc = (!raw_alloc_summary.is_empty()).then(|| {
        Box::new(PartRawAllocSummary::from_summary(
            raw_alloc_summary,
            str_pool,
        ))
    });
    (bv_flags, raw_alloc)
}

fn world2_func_flags_bits(
    func: &Func,
    ty_table: &mires_object::jir::types::TypeTable,
    interns: &Interns,
) -> u32 {
    let w2 = scan_func_for_world2_flags(func, ty_table, interns);
    let mut bits = 0u32;
    if w2.has_ptr_mask_or_bitop {
        bits |= FLAG_HAS_PTR_MASK_OR_BITOP;
    }
    if w2.has_over_aligned {
        bits |= FLAG_HAS_OVER_ALIGNED;
    }
    if w2.has_mixed_scalar_retype {
        bits |= FLAG_HAS_MIXED_SCALAR_RETYPE;
    }
    bits
}

/// Scans ONLY `partition_items` (never requiring sibling partitions' bodies or `Func`s to be
/// decoded) into a compact, deterministic [`PartitionHeapFacts`] summary.
#[expect(
    clippy::too_many_lines,
    reason = "single-pass partition scanner accumulating alloc, string, vec, and escape facts"
)]
pub fn scan_partition_heap_facts<F: Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    partition_items: &[JsName],
    std_crate_ids: &BTreeSet<u64>,
    pod_flat: Option<&PodFlatPlan>,
) -> PartitionHeapFacts {
    let mut sorted_names: Vec<&JsName> = partition_items.iter().collect();
    sorted_names.sort_unstable();
    sorted_names.dedup();

    let mut allocator_provider = AllocatorProvider::Unknown;
    let mut has_native_type_candidate = false;
    let mut tail_ptr_maps: HashMap<TypeTableKey, HashMap<TypeId, TypeId>> = HashMap::new();
    let mut seen_interns: BTreeSet<InternsKey> = BTreeSet::new();
    let mut ref_adt_defs: BTreeSet<DefinitionId> = BTreeSet::new();
    let mut ref_adt_types: BTreeSet<TypeId> = BTreeSet::new();
    let mut ref_non_adt_keys: BTreeSet<NonAdtBoxKey> = BTreeSet::new();
    let mut ref_zst_keys: BTreeSet<ZstKey> = BTreeSet::new();
    let mut ref_arr_vec_types: BTreeSet<TypeId> = BTreeSet::new();
    let mut vtables_set: BTreeSet<(TypeId, Option<DefinitionId>, JsName)> = BTreeSet::new();
    let mut embedded_arr_vec_cache = EmbeddedArrVecCache::default();
    let mut str_pool = StrPoolBuilder::default();
    let mut items: Vec<ItemHeapFact> = Vec::with_capacity(sorted_names.len());
    let mut vec_int_types: BTreeMap<u32, (Vec<TypeId>, bool)> = BTreeMap::new();
    let mut rc_retype_types: BTreeMap<u32, Vec<TypeId>> = BTreeMap::new();
    let mut unowned_vec_consumers: BTreeMap<u32, Vec<TypeId>> = BTreeMap::new();
    let mut item_vec_tys: BTreeMap<u32, TypeId> = BTreeMap::new();
    let mut item_rc_slice_tys: BTreeMap<u32, (TypeId, Option<TypeId>)> = BTreeMap::new();
    let mut ptr_world_items: BTreeMap<u32, PtrWorldPartitionSummary> = BTreeMap::new();
    let mut offset0_only_params: BTreeMap<u32, Vec<PartOffset0ParamSummary>> = BTreeMap::new();
    let part_roots: BTreeSet<JsName> = sorted_names
        .iter()
        .filter(|&&n| table.get(n).is_some_and(|i| i.linkage.is_root()))
        .map(|&n| n.clone())
        .collect();

    for name in sorted_names {
        let Some(item) = table.get(name) else {
            continue;
        };
        allocator_provider = allocator_provider.merge(item.allocator_provider);

        if let Some(interns) = item.jir.interns() {
            if seen_interns.insert(InternsKey::of(interns)) {
                collect_partition_referenced_types(
                    interns,
                    &mut ref_adt_defs,
                    &mut ref_adt_types,
                    &mut ref_non_adt_keys,
                    &mut ref_zst_keys,
                    &mut ref_arr_vec_types,
                    &mut has_native_type_candidate,
                );
            }
            let tkey = TypeTableKey::of(&interns.types);
            tail_ptr_maps.entry(tkey).or_insert_with(|| {
                let ty_table = &interns.types;
                let mut map = HashMap::new();
                for desc in ty_table.iter() {
                    if let Some(pt) = value::pointee_of(ty_table, desc.id) {
                        if ty_table.unsized_tail(pt).is_some() {
                            map.insert(desc.id, pt);
                        }
                    }
                }
                map
            });
        }

        if let Some(vt) = item.jir.body().and_then(Body::as_vtable) {
            vtables_set.insert((vt.concrete, vt.trait_ref, name.clone()));
        } else if let Some(vt) = item
            .jir
            .summary()
            .and_then(|s| s.thin())
            .and_then(|t| t.vtable_fact.as_ref())
        {
            vtables_set.insert((vt.concrete, vt.trait_ref, name.clone()));
        }

        let mut flags = 0u32;
        if item.linkage.is_root() {
            flags |= FLAG_IS_ROOT;
        }
        if funcs.contains_key(name) {
            flags |= FLAG_HAS_FUNC_ENTRY;
        }
        if is_rc_or_sync_item(item) {
            flags |= FLAG_IS_RC_OR_SYNC;
        }
        if is_global_alloc_impl_item(item) {
            flags |= FLAG_IS_GLOBAL_ALLOC_IMPL;
        }
        let is_drop_glue = matches!(item.jir.semantic(), Some(BodySemantic::DropGlue { .. }));
        if is_drop_glue {
            flags |= FLAG_IS_DROP_GLUE;
        }
        if is_string_drop_glue(Some(item)) {
            flags |= FLAG_IS_STRING_DROP_GLUE;
        }
        if is_global_vec_drop_glue(Some(item)) {
            flags |= FLAG_IS_GLOBAL_VEC_DROP_GLUE;
        }
        if is_raw_vec_drop_glue(Some(item)) {
            flags |= FLAG_IS_RAW_VEC_DROP_GLUE;
        }
        if is_noop_global_vec_drop_glue(Some(item), false, true) {
            flags |= FLAG_IS_NOOP_VEC_DROP_NSTR_FALSE;
        }
        if is_noop_global_vec_drop_glue(Some(item), true, true) {
            flags |= FLAG_IS_NOOP_VEC_DROP_NSTR_TRUE;
        }

        let std_op = item_std_op(Some(item));
        let name_idx = str_pool.intern_name(name);
        let item_refs: Vec<u32> = item.refs.iter().map(|r| str_pool.intern_name(r)).collect();

        let func_opt = funcs
            .get(name)
            .and_then(|r| r.as_ref().ok())
            .map(Borrow::borrow);
        if let (Some(func), Some(interns)) = (func_opt, item.jir.interns()) {
            flags |= FLAG_IS_JIR_FUNC;
            let ty_table = &interns.types;

            let (bv_flags, raw_alloc) = scan_bv_hazard_and_raw_alloc(
                item,
                func,
                interns,
                table,
                std_crate_ids,
                pod_flat,
                &mut str_pool,
            );
            flags |= bv_flags;

            let ExtractedJirEdges {
                bv_direct_refs,
                unsize_vtable_queries,
                jir_callees,
                conv_flags,
            } = extract_jir_edges_and_refs(item, func, interns, &mut str_pool);
            flags |= conv_flags;

            let dead_fallbacks: Vec<u32> = dead_inline_intrinsic_fallbacks(func, interns)
                .into_iter()
                .map(|s| str_pool.intern_str(s))
                .collect();

            if scan_func_for_int_to_ptr(func, ty_table, interns) {
                flags |= FLAG_HAS_INT_TO_PTR;
            }
            flags |= world2_func_flags_bits(func, ty_table, interns);
            let is_typed_heap_alloc_hook = matches!(
                item_std_op(Some(item)),
                Some(
                    StandardOperation::BoxNew
                        | StandardOperation::TypedAlloc
                        | StandardOperation::TypedRealloc
                        | StandardOperation::TypedDealloc
                )
            );
            if !is_typed_heap_alloc_hook && func_uses_string_internals(func, ty_table, interns) {
                flags |= FLAG_USES_STRING_INTERNALS;
            }
            let cur_item_idx = items.len() as u32;
            if let Some(vt) = vec_item_ty(Some(item)) {
                item_vec_tys.insert(cur_item_idx, vt);
            }
            if let Some(rc_tys) = rc_alloc_slice_item_tys(Some(item)) {
                item_rc_slice_tys.insert(cur_item_idx, rc_tys);
            }
            let mut vtypes = BTreeSet::new();
            let mut vall = false;
            collect_vec_internals_uses(func, ty_table, interns, &mut vtypes, &mut vall);
            if vall || !vtypes.is_empty() {
                flags |= FLAG_USES_VEC_INTERNALS;
                vec_int_types.insert(cur_item_idx, (vtypes.into_iter().collect(), vall));
            }
            let mut unowned_vecs = BTreeSet::new();
            collect_unowned_vec_consumers(item, func, ty_table, interns, &mut unowned_vecs);
            if !unowned_vecs.is_empty() {
                unowned_vec_consumers.insert(cur_item_idx, unowned_vecs.into_iter().collect());
            }
            if func_has_byte_retype_candidate(func, ty_table, pod_flat) {
                flags |= FLAG_HAS_BYTE_RETYPE_CANDIDATE;
            }
            let mut rc_tys = BTreeSet::new();
            if collect_func_rc_retyped_types(func, ty_table, interns, &mut rc_tys) {
                flags |= FLAG_HAS_RC_RETYPE;
                rc_retype_types.insert(cur_item_idx, rc_tys.into_iter().collect());
            }

            let mut packed_cands = BTreeSet::new();
            let mut packed_disq = BTreeSet::new();
            scan_func_for_packed_arr_vecs_cached(
                func,
                ty_table,
                interns,
                &mut packed_cands,
                &mut packed_disq,
                &mut embedded_arr_vec_cache,
            );

            let mut acc = BoxScanAcc::default();
            let mut pending_borrows = Vec::new();
            let tail_map = tail_ptr_maps.get(&TypeTableKey::of(ty_table));
            scan_func_for_boxes_partition(
                func,
                ty_table,
                interns,
                is_drop_glue,
                tail_map,
                pod_flat,
                &mut acc,
                &mut pending_borrows,
            );
            let field_ref_params = intern_field_ref_params(
                extract_func_field_ref_param_summaries(item, func, interns),
                &mut str_pool,
            );
            let addr_free_ref_params = intern_addr_free_params(
                extract_func_addr_free_ref_param_summaries(item, func, interns, std_crate_ids),
                &mut str_pool,
            );
            let off0_params: Vec<PartOffset0ParamSummary> =
                extract_func_offset0_only_param_summaries(item, func, interns)
                    .into_iter()
                    .map(|p| PartOffset0ParamSummary {
                        param_idx: p.param_idx,
                        writes: p.writes,
                        deps: p
                            .deps
                            .into_iter()
                            .map(|d| (str_pool.intern_name(&d.callee), d.arg_idx))
                            .collect(),
                    })
                    .collect();
            if !off0_params.is_empty() {
                offset0_only_params.insert(items.len() as u32, off0_params);
            }
            let pending_field_slot_borrows =
                intern_pending_field_slot_borrows(pending_borrows, &mut str_pool);

            items.push(ItemHeapFact {
                name: name_idx,
                kind: item.kind,
                flags,
                std_op,
                item_refs,
                dead_intrinsic_fallbacks: dead_fallbacks,
                bv_direct_refs,
                unsize_vtable_queries,
                jir_callees,
                packed_arr_candidates: packed_cands.into_iter().collect(),
                packed_arr_disqualified: packed_disq.into_iter().collect(),
                box_acc: (!acc.is_empty()).then(|| Box::new(CompactBoxScanAcc::from_box_acc(&acc))),
                field_ref_params,
                addr_free_ref_params,
                pending_field_slot_borrows,
                raw_alloc,
            });
        } else {
            flags |= fallback_item_flags(item);
            let mut packed_disq = BTreeSet::new();
            if item.kind == ItemKind::Static {
                if let (Some(static_body), Some(interns)) = (
                    item.jir.body().and_then(Body::as_static),
                    item.jir.interns(),
                ) {
                    collect_embedded_arr_vecs(
                        &interns.types,
                        interns,
                        static_body.ty,
                        &mut packed_disq,
                    );
                }
            }
            let vtable_addr_free = if item.kind == ItemKind::Vtable {
                intern_addr_free_params(
                    extract_vtable_addr_free_param_summaries(item),
                    &mut str_pool,
                )
            } else {
                Vec::new()
            };
            items.push(ItemHeapFact {
                name: name_idx,
                kind: item.kind,
                flags,
                std_op,
                item_refs,
                dead_intrinsic_fallbacks: Vec::new(),
                bv_direct_refs: Vec::new(),
                unsize_vtable_queries: Vec::new(),
                jir_callees: Vec::new(),
                packed_arr_candidates: Vec::new(),
                packed_arr_disqualified: packed_disq.into_iter().collect(),
                box_acc: None,
                field_ref_params: Vec::new(),
                addr_free_ref_params: vtable_addr_free,
                pending_field_slot_borrows: Vec::new(),
                raw_alloc: None,
            });
        }
        let item_idx = (items.len() - 1) as u32;
        let item_pw = extract_single_item_ptr_world(
            name,
            table,
            funcs,
            &part_roots,
            &PtrSkipContext::baseline(),
        );
        if !item_pw.is_empty() {
            ptr_world_items.insert(item_idx, item_pw);
        }
    }

    let vtables: Vec<(TypeId, Option<DefinitionId>, u32)> = vtables_set
        .into_iter()
        .map(|(concrete, principal, vname)| (concrete, principal, str_pool.intern_name(&vname)))
        .collect();

    PartitionHeapFacts {
        allocator_provider,
        has_native_type_candidate,
        str_pool: str_pool.strs,
        items,
        vtables,
        referenced_adt_defs: ref_adt_defs.into_iter().collect(),
        referenced_adt_types: ref_adt_types.into_iter().collect(),
        referenced_non_adt_keys: ref_non_adt_keys.into_iter().collect(),
        referenced_zst_keys: ref_zst_keys.into_iter().collect(),
        referenced_arr_vec_types: ref_arr_vec_types.into_iter().collect(),
        vec_int_types,
        rc_retype_types,
        unowned_vec_consumers,
        item_vec_tys,
        item_rc_slice_tys,
        ptr_world_items,
        offset0_only_params,
        std_crate_ids: std_crate_ids.iter().copied().collect(),
    }
}

// -------------------------------------------------------------------------------------------
// Whole-program deterministic solver from merged PartitionHeapFacts (dense u32 indexing)
// -------------------------------------------------------------------------------------------

const TARGET_NONE: u32 = 0x7FFF_FFFF;
const TARGET_RAW_ALLOC_BIT: u32 = 1 << 31;
const TARGET_IDX_MASK: u32 = 0x7FFF_FFFF;

#[inline]
fn is_raw_alloc_shim_fast(name: &str) -> bool {
    name.contains("__rust_") && is_raw_alloc_shim_name(name)
}

struct IndexedItem<'a> {
    name: &'a JsName,
    fact: &'a ItemHeapFact,
    part_idx: u32,
    local_idx: u32,
    is_raw_alloc_shim: bool,
}

struct NativeBodyResolved {
    has_resolve_addr: bool,
    has_ptr_mask_or_bitop: bool,
    targets: Vec<u32>,
}

struct DenseHeapIndex<'a> {
    items: Vec<IndexedItem<'a>>,
    seeds: Vec<u32>,
    vtables: FastMap<(TypeId, Option<DefinitionId>), u32>,
    part_str_maps: Vec<Vec<u32>>,
    part_str_pools: Vec<&'a [JsName]>,
    native_bodies: FastMap<u32, NativeBodyResolved>,
}

impl<'a> DenseHeapIndex<'a> {
    fn build(
        facts: &[&'a PartitionHeapFacts],
        native_bodies: &BTreeMap<JsName, NativeBody>,
        opts: &Opts,
    ) -> Self {
        let total_items: usize = facts.iter().map(|p| p.items.len()).sum();
        let total_vtables: usize = facts.iter().map(|p| p.vtables.len()).sum();
        assert!(
            total_items < TARGET_NONE as usize,
            "invariant: PartitionHeapFacts item count must fit in 31-bit dense index"
        );

        let mut items: Vec<IndexedItem<'a>> = Vec::with_capacity(total_items);
        let mut name_to_item: FastMap<&'a str, u32> =
            FastMap::with_capacity_and_hasher(total_items, FastBuildHasher);
        let extra_roots: FastSet<&str> = if opts.roots.is_empty() {
            FastSet::default()
        } else {
            let mut set = FastSet::with_capacity_and_hasher(opts.roots.len(), FastBuildHasher);
            set.extend(opts.roots.iter().map(String::as_str));
            set
        };
        let mut seeds: Vec<u32> = Vec::new();

        for (part_idx, &part) in facts.iter().enumerate() {
            let str_pool = &part.str_pool;
            let part_idx_u32 = part_idx as u32;
            for (local_i, fact) in part.items.iter().enumerate() {
                let name = &str_pool[fact.name as usize];
                let key = name.as_str();
                let next_idx = items.len() as u32;
                if let std::collections::hash_map::Entry::Vacant(e) = name_to_item.entry(key) {
                    e.insert(next_idx);
                    let is_raw_alloc_shim =
                        fact.kind == ItemKind::Alloc && is_raw_alloc_shim_fast(key);
                    if fact.is_root() || (!extra_roots.is_empty() && extra_roots.contains(key)) {
                        seeds.push(next_idx);
                    }
                    items.push(IndexedItem {
                        name,
                        fact,
                        part_idx: part_idx_u32,
                        local_idx: local_i as u32,
                        is_raw_alloc_shim,
                    });
                }
            }
        }

        let mut vtables: FastMap<(TypeId, Option<DefinitionId>), u32> =
            FastMap::with_capacity_and_hasher(total_vtables, FastBuildHasher);
        for &part in facts {
            let str_pool = &part.str_pool;
            for &(concrete, principal, vname_idx) in &part.vtables {
                vtables.entry((concrete, principal)).or_insert_with(|| {
                    let vname = str_pool[vname_idx as usize].as_str();
                    name_to_item.get(vname).copied().unwrap_or(TARGET_NONE)
                });
            }
        }

        let resolve_part_strs = |part: &PartitionHeapFacts| -> Vec<u32> {
            let mut map = Vec::with_capacity(part.str_pool.len());
            for name in &part.str_pool {
                let s = name.as_str();
                let idx = name_to_item.get(s).copied().unwrap_or(TARGET_NONE);
                let raw_bit = if is_raw_alloc_shim_fast(s) {
                    TARGET_RAW_ALLOC_BIT
                } else {
                    0
                };
                map.push(idx | raw_bit);
            }
            map
        };
        let part_str_maps: Vec<Vec<u32>> = if facts.len() >= 16 && crate::par::num_threads() > 1 {
            crate::par::map(facts, |&part| resolve_part_strs(part))
        } else {
            facts.iter().map(|&part| resolve_part_strs(part)).collect()
        };

        let mut resolved_native: FastMap<u32, NativeBodyResolved> = FastMap::default();
        if !native_bodies.is_empty() {
            resolved_native.reserve(native_bodies.len());
            for (nb_name, body) in native_bodies {
                if let Some(&item_idx) = name_to_item.get(nb_name.as_str()) {
                    let mut has_resolve_addr = false;
                    let mut has_ptr_mask_or_bitop = false;
                    let mut targets = Vec::new();
                    for ident in reach::native_body_idents(body) {
                        if ident == "resolve_addr" {
                            has_resolve_addr = true;
                        }
                        if ident == "ptr_mask" || ident == "ptr_bitop" {
                            has_ptr_mask_or_bitop = true;
                        }
                        if let Some(&target_idx) = name_to_item.get(ident.as_str()) {
                            targets.push(target_idx);
                        }
                    }
                    resolved_native.insert(
                        item_idx,
                        NativeBodyResolved {
                            has_resolve_addr,
                            has_ptr_mask_or_bitop,
                            targets,
                        },
                    );
                }
            }
        }

        let part_str_pools: Vec<&'a [JsName]> =
            facts.iter().map(|part| part.str_pool.as_slice()).collect();

        Self {
            items,
            seeds,
            vtables,
            part_str_maps,
            part_str_pools,
            native_bodies: resolved_native,
        }
    }
}

fn solve_byte_views_from_index(index: &DenseHeapIndex<'_>) -> ByteViewPlan {
    let n_items = index.items.len();
    let mut visited: Vec<bool> = vec![false; n_items];
    let mut queue: VecDeque<u32> = VecDeque::with_capacity(index.seeds.len().max(64));
    for &seed in &index.seeds {
        if !visited[seed as usize] {
            visited[seed as usize] = true;
            queue.push_back(seed);
        }
    }

    let has_native = !index.native_bodies.is_empty();
    let mut hazards = ByteViewHazard::default();
    while let Some(idx) = queue.pop_front() {
        if has_native {
            if let Some(nb) = index.native_bodies.get(&idx) {
                for &target in &nb.targets {
                    if !visited[target as usize] {
                        visited[target as usize] = true;
                        queue.push_back(target);
                    }
                }
                continue;
            }
        }
        let item = &index.items[idx as usize];
        let fact = item.fact;
        if fact.is_bv_host_delegated() {
            continue;
        }
        if fact.has_func_entry() {
            if !fact.is_jir_func() {
                return ByteViewPlan::RawByteDerefs;
            }
            hazards.merge(fact.bv_hazard());
            if hazards.raw_byte_derefs {
                return ByteViewPlan::RawByteDerefs;
            }
        }
        let str_map = &index.part_str_maps[item.part_idx as usize];
        if fact.is_jir_func() {
            for &r_str in &fact.bv_direct_refs {
                let target = str_map[r_str as usize] & TARGET_IDX_MASK;
                if target != TARGET_NONE && !visited[target as usize] {
                    visited[target as usize] = true;
                    queue.push_back(target);
                }
            }
            for query in &fact.unsize_vtable_queries {
                if let Some(&target) = index.vtables.get(query) {
                    if target != TARGET_NONE && !visited[target as usize] {
                        visited[target as usize] = true;
                        queue.push_back(target);
                    }
                }
            }
            for &r_str in &fact.item_refs {
                let target = str_map[r_str as usize] & TARGET_IDX_MASK;
                if target != TARGET_NONE
                    && !visited[target as usize]
                    && !index.items[target as usize].fact.has_func_entry()
                {
                    visited[target as usize] = true;
                    queue.push_back(target);
                }
            }
        } else {
            for &r_str in &fact.item_refs {
                let target = str_map[r_str as usize] & TARGET_IDX_MASK;
                if target != TARGET_NONE && !visited[target as usize] {
                    visited[target as usize] = true;
                    queue.push_back(target);
                }
            }
        }
    }

    if !hazards.raw_alloc_candidate && !hazards.has_catch_unwind_checks {
        return hazards.into_plan();
    }
    if hazards.raw_alloc_candidate && hazards.scalar_byte_views {
        return ByteViewPlan::RawByteDerefs;
    }

    // Solve interprocedural `js_catch_unwind` trampoline unscales and raw-alloc byte
    // initialization using the exact same solvers as whole-program `byte_views::analyze_reachable`.
    let mut blocked: BTreeSet<JsName> = index
        .seeds
        .iter()
        .map(|&s| index.items[s as usize].name.clone())
        .collect();
    let mut summaries: Vec<(&JsName, RawAllocFnSummary)> = Vec::new();
    for (idx_usize, &is_vis) in visited.iter().enumerate() {
        if !is_vis {
            continue;
        }
        let idx = idx_usize as u32;
        if has_native {
            if let Some(nb) = index.native_bodies.get(&idx) {
                for &target in &nb.targets {
                    blocked.insert(index.items[target as usize].name.clone());
                }
                continue;
            }
        }
        let item = &index.items[idx_usize];
        let fact = item.fact;
        let pool = index.part_str_pools[item.part_idx as usize];
        if !fact.has_func_entry() || fact.is_bv_host_delegated() {
            for &r_str in &fact.item_refs {
                blocked.insert(pool[r_str as usize].clone());
            }
            continue;
        }
        if let Some(raw) = fact.raw_alloc.as_deref() {
            summaries.push((item.name, raw.to_summary(pool)));
        }
    }

    if hazards.has_catch_unwind_checks
        && !solve_catch_unwind_trampolines(summaries.iter().map(|(n, s)| (*n, s)))
    {
        return ByteViewPlan::RawByteDerefs;
    }
    if !hazards.raw_alloc_candidate {
        return hazards.into_plan();
    }

    if solve_raw_alloc_initialized(summaries.iter().map(|(n, s)| (*n, s)), &blocked) {
        ByteViewPlan::RawByteInitialized
    } else {
        ByteViewPlan::RawByteDerefs
    }
}

struct DenseReachScratch {
    color: Vec<u8>,
    reachable_jir: Vec<u8>,
    scanned_fallbacks: Vec<bool>,
    queue: VecDeque<(u32, bool)>,
    reachable_jir_list: Vec<u32>,
    fallback_items_list: Vec<u32>,
}

impl DenseReachScratch {
    fn new(n_items: usize, seed_cap: usize) -> Self {
        Self {
            color: vec![0; n_items],
            reachable_jir: vec![0; n_items],
            scanned_fallbacks: vec![false; n_items],
            queue: VecDeque::with_capacity(seed_cap.max(64)),
            reachable_jir_list: Vec::with_capacity(n_items / 2),
            fallback_items_list: Vec::new(),
        }
    }

    fn reset(&mut self) {
        self.color.fill(0);
        self.reachable_jir.fill(0);
        self.scanned_fallbacks.fill(false);
        self.queue.clear();
        self.reachable_jir_list.clear();
        self.fallback_items_list.clear();
    }
}

#[inline]
fn enqueue_two_color(color: &mut [u8], queue: &mut VecDeque<(u32, bool)>, idx: u32, non_rc: bool) {
    let slot = &mut color[idx as usize];
    if non_rc {
        if *slot < 2 {
            *slot = 2;
            queue.push_back((idx, true));
        }
    } else if *slot == 0 {
        *slot = 1;
        queue.push_back((idx, false));
    }
}

struct DenseReachFlags {
    raw_alloc_reach: RawAllocReach,
    string_internally_accessed: bool,
    vec_internally_accessed: bool,
    native_vec_from_raw_parts_reachable: bool,
    native_str_into_bytes_reachable: bool,
    native_str_from_vec_reachable: bool,
    native_str_capacity_reachable: bool,
    rc_retype_reachable: bool,
    has_fallback_fn: bool,
    has_fallback_byte_retype: bool,
    has_fallback_boxes: bool,
    has_int_to_ptr: bool,
    world2_flags: World2FuncFlags,
    any_byte_retype_candidate: bool,
}

fn dense_item_vec_disqualified(
    facts: &[&PartitionHeapFacts],
    item: &IndexedItem<'_>,
    disqualified_vecs: &BTreeSet<TypeId>,
) -> bool {
    !disqualified_vecs.is_empty()
        && facts[item.part_idx as usize]
            .item_vec_tys
            .get(&item.local_idx)
            .is_some_and(|vt| disqualified_vecs.contains(vt))
}

fn dense_item_rc_retyped(
    facts: &[&PartitionHeapFacts],
    item: &IndexedItem<'_>,
    retyped_rc_types: &BTreeSet<TypeId>,
) -> bool {
    !retyped_rc_types.is_empty()
        && facts[item.part_idx as usize]
            .item_rc_slice_tys
            .get(&item.local_idx)
            .is_some_and(|&(rc_in, tail)| {
                retyped_rc_types.contains(&rc_in)
                    || tail.is_some_and(|t| retyped_rc_types.contains(&t))
            })
}

fn dense_skips_hook_item(
    facts: &[&PartitionHeapFacts],
    item: &IndexedItem<'_>,
    policy: InterceptedOpPolicy,
    disqualified_vecs: &BTreeSet<TypeId>,
    retyped_rc_types: &BTreeSet<TypeId>,
) -> bool {
    let Some(op) = item.fact.std_op else {
        return false;
    };
    if !policy.is_dead_hook_item(op) {
        return false;
    }
    if crate::analysis::ptr_world::is_vec_op_for_heap(op)
        && dense_item_vec_disqualified(facts, item, disqualified_vecs)
    {
        return false;
    }
    if matches!(
        op,
        StandardOperation::RcAllocSlice | StandardOperation::ArcAllocSlice
    ) && dense_item_rc_retyped(facts, item, retyped_rc_types)
    {
        return false;
    }
    true
}

#[expect(
    clippy::too_many_arguments,
    reason = "dense fallback reachability visitor threads partition facts, index, policy, per-type disqualification sets, and mutable scratch"
)]
fn visit_fallback_item_dense(
    facts: &[&PartitionHeapFacts],
    index: &DenseHeapIndex<'_>,
    idx: u32,
    next_non_rc: bool,
    policy: InterceptedOpPolicy,
    disqualified_vecs: &BTreeSet<TypeId>,
    retyped_rc_types: &BTreeSet<TypeId>,
    scratch: &mut DenseReachScratch,
    flags: &mut DenseReachFlags,
) {
    let item = &index.items[idx as usize];
    let fact = item.fact;
    let str_map = &index.part_str_maps[item.part_idx as usize];
    if fact.has_flag(FLAG_FB_RAW_ALLOC) {
        flags.raw_alloc_reach.record(next_non_rc);
    }
    if !scratch.scanned_fallbacks[idx as usize] {
        scratch.scanned_fallbacks[idx as usize] = true;
        scratch.fallback_items_list.push(idx);
        if fact.kind == ItemKind::Fn {
            flags.has_fallback_fn = true;
            if fact.has_flag(FLAG_FB_BYTE_RETYPE) {
                flags.has_fallback_byte_retype = true;
            }
            if fact.has_flag(FLAG_NATIVE_STR_INTO_BYTES) {
                flags.native_str_into_bytes_reachable = true;
            }
            if fact.has_flag(FLAG_NATIVE_STR_FROM_VEC) {
                flags.native_str_from_vec_reachable = true;
            }
            if fact.has_flag(FLAG_NATIVE_STR_CAPACITY) {
                flags.native_str_capacity_reachable = true;
            }
            if fact.has_flag(FLAG_NATIVE_VEC_FROM_RAW_PARTS) {
                flags.native_vec_from_raw_parts_reachable = true;
            }
            if fact.has_flag(FLAG_HAS_RC_RETYPE) {
                flags.rc_retype_reachable = true;
            }
        }
        if fact.has_flag(FLAG_HAS_INT_TO_PTR) {
            flags.has_int_to_ptr = true;
        }
        if fact.has_flag(FLAG_HAS_PTR_MASK_OR_BITOP) {
            flags.world2_flags.has_ptr_mask_or_bitop = true;
        }
        if fact.has_flag(FLAG_HAS_OVER_ALIGNED) {
            flags.world2_flags.has_over_aligned = true;
        }
        if fact.has_flag(FLAG_HAS_MIXED_SCALAR_RETYPE) {
            flags.world2_flags.has_mixed_scalar_retype = true;
        }
        if fact.has_flag(FLAG_FB_BOXES) {
            flags.has_fallback_boxes = true;
        }
        if policy.native_string
            && fact.kind == ItemKind::Fn
            && fact.has_flag(FLAG_USES_STRING_INTERNALS)
        {
            flags.string_internally_accessed = true;
        }
        if policy.native_vec && fact.kind == ItemKind::Fn && fact.has_flag(FLAG_USES_VEC_INTERNALS)
        {
            flags.vec_internally_accessed = true;
        }
    }
    let fallback_policy = policy.with_typed_heap(false);
    for &r_str in &fact.item_refs {
        let target = str_map[r_str as usize] & TARGET_IDX_MASK;
        if target == TARGET_NONE {
            continue;
        }
        let ref_item = &index.items[target as usize];
        let ref_fact = ref_item.fact;
        if dense_skips_hook_item(
            facts,
            ref_item,
            fallback_policy,
            disqualified_vecs,
            retyped_rc_types,
        ) {
            continue;
        }
        if policy.native_string && ref_fact.is_string_drop_glue() {
            continue;
        }
        if policy.native_vec
            && ref_fact.is_noop_vec_drop(policy.native_string)
            && !dense_item_vec_disqualified(facts, ref_item, disqualified_vecs)
        {
            continue;
        }
        enqueue_two_color(&mut scratch.color, &mut scratch.queue, target, next_non_rc);
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "dense two-color reachability BFS over intercepted ops, per-type vec/rc tracking, and fallback hooks"
)]
fn run_partition_heap_reachability_dense(
    facts: &[&PartitionHeapFacts],
    index: &DenseHeapIndex<'_>,
    policy: InterceptedOpPolicy,
    disqualified_vecs: &BTreeSet<TypeId>,
    retyped_rc_types: &BTreeSet<TypeId>,
    scratch: &mut DenseReachScratch,
) -> DenseReachFlags {
    for &seed in &index.seeds {
        enqueue_two_color(&mut scratch.color, &mut scratch.queue, seed, true);
    }

    let has_native = !index.native_bodies.is_empty();
    let pop_policy = policy.with_typed_heap(false);

    let mut flags = DenseReachFlags {
        raw_alloc_reach: RawAllocReach::None,
        string_internally_accessed: false,
        vec_internally_accessed: false,
        native_vec_from_raw_parts_reachable: false,
        native_str_into_bytes_reachable: false,
        native_str_from_vec_reachable: false,
        native_str_capacity_reachable: false,
        rc_retype_reachable: false,
        has_fallback_fn: false,
        has_fallback_byte_retype: false,
        has_fallback_boxes: false,
        has_int_to_ptr: false,
        world2_flags: World2FuncFlags::default(),
        any_byte_retype_candidate: false,
    };

    while let Some((idx, from_non_rc)) = scratch.queue.pop_front() {
        if has_native {
            if let Some(nb) = index.native_bodies.get(&idx) {
                if nb.has_resolve_addr {
                    flags.has_int_to_ptr = true;
                }
                if nb.has_ptr_mask_or_bitop {
                    flags.world2_flags.has_ptr_mask_or_bitop = true;
                }
                for &target in &nb.targets {
                    enqueue_two_color(&mut scratch.color, &mut scratch.queue, target, from_non_rc);
                }
                continue;
            }
        }
        let item = &index.items[idx as usize];
        let fact = item.fact;
        if fact.kind == ItemKind::Alloc {
            if item.is_raw_alloc_shim {
                flags.raw_alloc_reach.record(from_non_rc);
            }
            continue;
        }
        if dense_skips_hook_item(facts, item, pop_policy, disqualified_vecs, retyped_rc_types)
            || (policy.native_string && fact.is_string_drop_glue())
            || (policy.native_vec
                && fact.is_noop_vec_drop(policy.native_string)
                && !dense_item_vec_disqualified(facts, item, disqualified_vecs))
        {
            continue;
        }

        let in_rc_or_sync = fact.is_rc_or_sync();
        let in_alloc_global_impl = fact.is_global_alloc_impl();
        let is_drop_glue = fact.is_drop_glue();
        let next_non_rc = if in_rc_or_sync {
            false
        } else if in_alloc_global_impl || is_drop_glue {
            from_non_rc
        } else {
            true
        };
        let str_map = &index.part_str_maps[item.part_idx as usize];

        if fact.is_jir_func() {
            let jir_slot = &mut scratch.reachable_jir[idx as usize];
            let is_first_jir_visit = *jir_slot == 0;
            if is_first_jir_visit {
                scratch.reachable_jir_list.push(idx);
                if fact.has_flag(FLAG_NATIVE_VEC_FROM_RAW_PARTS) {
                    flags.native_vec_from_raw_parts_reachable = true;
                }
                if fact.has_flag(FLAG_NATIVE_STR_INTO_BYTES) {
                    flags.native_str_into_bytes_reachable = true;
                }
                if fact.has_flag(FLAG_NATIVE_STR_FROM_VEC) {
                    flags.native_str_from_vec_reachable = true;
                }
                if fact.has_flag(FLAG_NATIVE_STR_CAPACITY) {
                    flags.native_str_capacity_reachable = true;
                }
                if fact.has_flag(FLAG_HAS_RC_RETYPE) {
                    flags.rc_retype_reachable = true;
                }
                if fact.has_flag(FLAG_HAS_INT_TO_PTR) {
                    flags.has_int_to_ptr = true;
                }
                if fact.has_flag(FLAG_HAS_PTR_MASK_OR_BITOP) {
                    flags.world2_flags.has_ptr_mask_or_bitop = true;
                }
                if fact.has_flag(FLAG_HAS_OVER_ALIGNED) {
                    flags.world2_flags.has_over_aligned = true;
                }
                if fact.has_flag(FLAG_HAS_MIXED_SCALAR_RETYPE) {
                    flags.world2_flags.has_mixed_scalar_retype = true;
                }
                if policy.native_string && fact.has_flag(FLAG_USES_STRING_INTERNALS) {
                    if debug_verbose() {
                        eprintln!("[heap.part.str_int] name={}", item.name.as_str());
                    }
                    flags.string_internally_accessed = true;
                }
                if policy.native_vec && fact.has_flag(FLAG_USES_VEC_INTERNALS) {
                    if debug_verbose() {
                        eprintln!("[heap.part.vec_int] name={}", item.name.as_str());
                    }
                    flags.vec_internally_accessed = true;
                }
            }
            if next_non_rc {
                *jir_slot = 2;
                if fact.has_flag(FLAG_HAS_BYTE_RETYPE_CANDIDATE) {
                    flags.any_byte_retype_candidate = true;
                }
            } else if is_first_jir_visit {
                *jir_slot = 1;
            }

            for &edge in &fact.jir_callees {
                let resolved = str_map[edge.callee as usize];
                let target = resolved & TARGET_IDX_MASK;
                if is_first_jir_visit
                    && edge.guard == HeapCalleeGuard::Always
                    && target != TARGET_NONE
                {
                    if let Some(std_op) = index.items[target as usize].fact.std_op {
                        match std_op {
                            StandardOperation::NativeVecFromRawParts => {
                                flags.native_vec_from_raw_parts_reachable = true;
                            }
                            StandardOperation::NativeStrIntoBytes => {
                                flags.native_str_into_bytes_reachable = true;
                            }
                            StandardOperation::NativeStrFromVec => {
                                flags.native_str_from_vec_reachable = true;
                            }
                            StandardOperation::NativeStrCapacity => {
                                flags.native_str_capacity_reachable = true;
                            }
                            _ => {}
                        }
                    }
                }
                let edge_skipped = if target != TARGET_NONE {
                    let target_item = &index.items[target as usize];
                    match edge.guard {
                        HeapCalleeGuard::StandardCall(op) => {
                            policy.skips_hook_in_reachability(op)
                                && !(crate::analysis::ptr_world::is_vec_op_for_heap(op)
                                    && dense_item_vec_disqualified(
                                        facts,
                                        target_item,
                                        disqualified_vecs,
                                    ))
                                && !(matches!(
                                    op,
                                    StandardOperation::RcAllocSlice
                                        | StandardOperation::ArcAllocSlice
                                ) && dense_item_rc_retyped(
                                    facts,
                                    target_item,
                                    retyped_rc_types,
                                ))
                        }
                        HeapCalleeGuard::VecResizeTa => {
                            policy.native_vec
                                && !dense_item_vec_disqualified(
                                    facts,
                                    target_item,
                                    disqualified_vecs,
                                )
                        }
                        HeapCalleeGuard::DropMask(_) => {
                            edge.guard.is_skipped(policy)
                                && !dense_item_vec_disqualified(
                                    facts,
                                    target_item,
                                    disqualified_vecs,
                                )
                        }
                        HeapCalleeGuard::Always => false,
                    }
                } else {
                    edge.guard.is_skipped(policy)
                };
                if edge_skipped {
                    continue;
                }
                if target != TARGET_NONE {
                    let target_item = &index.items[target as usize];
                    let target_fact = target_item.fact;
                    if policy.native_string && target_fact.is_string_drop_glue() {
                        continue;
                    }
                    if policy.native_vec
                        && target_fact.is_noop_vec_drop(policy.native_string)
                        && !dense_item_vec_disqualified(facts, target_item, disqualified_vecs)
                    {
                        continue;
                    }
                }
                if (resolved & TARGET_RAW_ALLOC_BIT) != 0 {
                    flags.raw_alloc_reach.record(next_non_rc);
                }
                if target != TARGET_NONE {
                    enqueue_two_color(&mut scratch.color, &mut scratch.queue, target, next_non_rc);
                }
            }
            for query in &fact.unsize_vtable_queries {
                if let Some(&target) = index.vtables.get(query) {
                    if target != TARGET_NONE {
                        enqueue_two_color(
                            &mut scratch.color,
                            &mut scratch.queue,
                            target,
                            next_non_rc,
                        );
                    }
                }
            }
            let has_dead_fb = !fact.dead_intrinsic_fallbacks.is_empty();
            for &r_str in &fact.item_refs {
                if has_dead_fb && fact.dead_intrinsic_fallbacks.contains(&r_str) {
                    continue;
                }
                let resolved = str_map[r_str as usize];
                let target = resolved & TARGET_IDX_MASK;
                if target == TARGET_NONE {
                    continue;
                }
                let ref_item = &index.items[target as usize];
                let ref_fact = ref_item.fact;
                if dense_skips_hook_item(
                    facts,
                    ref_item,
                    policy,
                    disqualified_vecs,
                    retyped_rc_types,
                ) {
                    continue;
                }
                if policy.native_string && ref_fact.is_string_drop_glue() {
                    continue;
                }
                if policy.native_vec
                    && ((ref_fact.is_noop_vec_drop(policy.native_string)
                        && !dense_item_vec_disqualified(facts, ref_item, disqualified_vecs))
                        || (fact.is_global_vec_drop_glue()
                            && !dense_item_vec_disqualified(facts, item, disqualified_vecs)
                            && ref_fact.is_raw_vec_drop_glue()))
                {
                    continue;
                }
                if policy.typed_heap
                    && ref_fact.is_global_alloc_impl()
                    && !in_rc_or_sync
                    && !in_alloc_global_impl
                {
                    continue;
                }
                if policy.typed_heap && (resolved & TARGET_RAW_ALLOC_BIT) != 0 {
                    continue;
                }
                enqueue_two_color(&mut scratch.color, &mut scratch.queue, target, next_non_rc);
            }
        } else {
            visit_fallback_item_dense(
                facts,
                index,
                idx,
                next_non_rc,
                policy,
                disqualified_vecs,
                retyped_rc_types,
                scratch,
                &mut flags,
            );
        }
    }

    flags
}

#[derive(Default)]
struct FastBoxedSet {
    boxed_defs: FastSet<DefinitionId>,
    boxed_non_adt_keys: BTreeSet<NonAdtBoxKey>,
    boxed_array_elems: BTreeSet<NonAdtElemKey>,
    all_arrays_boxed: bool,
    all_non_adt_boxed: bool,
    all_adts_boxed: bool,
}

impl FastBoxedSet {
    fn merge_compact(&mut self, other: &CompactBoxedSet) {
        self.boxed_defs.extend(other.boxed_defs.iter().copied());
        if !other.boxed_non_adt_keys.is_empty() {
            self.boxed_non_adt_keys
                .extend(other.boxed_non_adt_keys.iter().cloned());
        }
        if !other.boxed_array_elems.is_empty() {
            self.boxed_array_elems
                .extend(other.boxed_array_elems.iter().copied());
        }
        self.all_arrays_boxed |= other.all_arrays_boxed;
        self.all_non_adt_boxed |= other.all_non_adt_boxed;
        self.all_adts_boxed |= other.all_adts_boxed;
    }

    fn into_boxed_set(self) -> BoxedSet {
        BoxedSet {
            boxed_defs: self.boxed_defs.into_iter().collect(),
            boxed_non_adt_keys: self.boxed_non_adt_keys,
            boxed_array_elems: self.boxed_array_elems,
            all_arrays_boxed: self.all_arrays_boxed,
            all_non_adt_boxed: self.all_non_adt_boxed,
            all_adts_boxed: self.all_adts_boxed,
        }
    }
}

#[derive(Default)]
struct FastBoxScanAcc {
    boxed: FastBoxedSet,
    copy_one_boxed: FastBoxedSet,
    tail_adts: FastBoxedSet,
    dyn_unsized: FastBoxedSet,
    dyn_unsized_zsts_all: bool,
    dyn_unsized_zsts: FastSet<HashZstKey>,
    any_dyn_unref: bool,
    zst_erased_refs: FastMap<HashZstKey, FastBoxedSet>,
    zst_ptr_edges: FastSet<(HashZstKey, HashZstKey)>,
    observed_zst_ptrs: FastSet<HashZstKey>,
    zst_field_containers: FastMap<HashZstKey, FastBoxedSet>,
    ref_to_raw_zst_ptrs: FastSet<HashZstKey>,
    field_slot_containers: FastMap<HashFieldSlotKey, FastBoxedSet>,
    slot_ptr_edges: FastSet<(HashFieldSlotKey, HashFieldSlotKey)>,
    slot_to_zst_edges: FastSet<(HashFieldSlotKey, HashZstKey)>,
    observed_slot_ptrs: FastSet<HashFieldSlotKey>,
    ref_to_raw_slot_ptrs: FastSet<HashFieldSlotKey>,
    needs_weakmap_box: FastSet<DefinitionId>,
    raw_field_projected: FastBoxedSet,
}

impl FastBoxScanAcc {
    fn merge_compact(&mut self, other: &CompactBoxScanAcc) {
        self.boxed.merge_compact(&other.boxed);
        self.copy_one_boxed.merge_compact(&other.copy_one_boxed);
        self.tail_adts.merge_compact(&other.tail_adts);
        self.dyn_unsized.merge_compact(&other.dyn_unsized);
        match &other.dyn_unsized_zsts {
            CompactTrackedZsts::All => self.dyn_unsized_zsts_all = true,
            CompactTrackedZsts::Specific(v) if !self.dyn_unsized_zsts_all => {
                self.dyn_unsized_zsts
                    .extend(v.iter().map(|&z| HashZstKey(z)));
            }
            CompactTrackedZsts::Specific(_) => {}
        }
        self.any_dyn_unref |= other.any_dyn_unref;
        for (k, v) in &other.zst_erased_refs {
            self.zst_erased_refs
                .entry(HashZstKey(*k))
                .or_default()
                .merge_compact(v);
        }
        self.zst_ptr_edges.extend(
            other
                .zst_ptr_edges
                .iter()
                .map(|&(a, b)| (HashZstKey(a), HashZstKey(b))),
        );
        self.observed_zst_ptrs
            .extend(other.observed_zst_ptrs.iter().map(|&z| HashZstKey(z)));
        for (k, v) in &other.zst_field_containers {
            self.zst_field_containers
                .entry(HashZstKey(*k))
                .or_default()
                .merge_compact(v);
        }
        self.ref_to_raw_zst_ptrs
            .extend(other.ref_to_raw_zst_ptrs.iter().map(|&z| HashZstKey(z)));
        for (k, v) in &other.field_slot_containers {
            self.field_slot_containers
                .entry(HashFieldSlotKey(*k))
                .or_default()
                .merge_compact(v);
        }
        self.slot_ptr_edges.extend(
            other
                .slot_ptr_edges
                .iter()
                .map(|&(a, b)| (HashFieldSlotKey(a), HashFieldSlotKey(b))),
        );
        self.slot_to_zst_edges.extend(
            other
                .slot_to_zst_edges
                .iter()
                .map(|&(f, z)| (HashFieldSlotKey(f), HashZstKey(z))),
        );
        self.observed_slot_ptrs.extend(
            other
                .observed_slot_ptrs
                .iter()
                .map(|&f| HashFieldSlotKey(f)),
        );
        self.ref_to_raw_slot_ptrs.extend(
            other
                .ref_to_raw_slot_ptrs
                .iter()
                .map(|&f| HashFieldSlotKey(f)),
        );
        self.needs_weakmap_box
            .extend(other.needs_weakmap_box.iter().copied());
        self.raw_field_projected
            .merge_compact(&other.raw_field_projected);
    }

    fn into_box_scan_acc(self) -> BoxScanAcc {
        let dyn_unsized_zsts = if self.dyn_unsized_zsts_all {
            TrackedSet::All
        } else {
            TrackedSet::Specific(self.dyn_unsized_zsts.into_iter().map(|z| z.0).collect())
        };
        BoxScanAcc {
            boxed: self.boxed.into_boxed_set(),
            copy_one_boxed: self.copy_one_boxed.into_boxed_set(),
            tail_adts: self.tail_adts.into_boxed_set(),
            dyn_unsized: self.dyn_unsized.into_boxed_set(),
            dyn_unsized_zsts,
            any_dyn_unref: self.any_dyn_unref,
            zst_erased_refs: self
                .zst_erased_refs
                .into_iter()
                .map(|(k, v)| (k.0, v.into_boxed_set()))
                .collect(),
            zst_ptr_edges: self
                .zst_ptr_edges
                .into_iter()
                .map(|(a, b)| (a.0, b.0))
                .collect(),
            observed_zst_ptrs: self.observed_zst_ptrs.into_iter().map(|z| z.0).collect(),
            zst_field_containers: self
                .zst_field_containers
                .into_iter()
                .map(|(k, v)| (k.0, v.into_boxed_set()))
                .collect(),
            ref_to_raw_zst_ptrs: self.ref_to_raw_zst_ptrs.into_iter().map(|z| z.0).collect(),
            field_slot_containers: self
                .field_slot_containers
                .into_iter()
                .map(|(k, v)| (k.0, v.into_boxed_set()))
                .collect(),
            slot_ptr_edges: self
                .slot_ptr_edges
                .into_iter()
                .map(|(a, b)| (a.0, b.0))
                .collect(),
            slot_to_zst_edges: self
                .slot_to_zst_edges
                .into_iter()
                .map(|(f, z)| (f.0, z.0))
                .collect(),
            observed_slot_ptrs: self.observed_slot_ptrs.into_iter().map(|f| f.0).collect(),
            ref_to_raw_slot_ptrs: self.ref_to_raw_slot_ptrs.into_iter().map(|f| f.0).collect(),
            needs_weakmap_box: self.needs_weakmap_box.into_iter().collect(),
            raw_field_projected: self.raw_field_projected.into_boxed_set(),
        }
    }
}

#[inline]
fn dep_satisfied_dense(
    dep: PartFieldRefCallDep,
    str_map: &[u32],
    no_raw_no_ret: &[u64],
    no_raw_may_ret: &[u64],
) -> bool {
    if dep.arg_idx >= 64 {
        return false;
    }
    let target = str_map[dep.callee as usize] & TARGET_IDX_MASK;
    if target == TARGET_NONE {
        return false;
    }
    let bit = 1u64 << dep.arg_idx;
    let mask = if dep.needs_no_ret {
        no_raw_no_ret[target as usize]
    } else {
        no_raw_may_ret[target as usize]
    };
    (mask & bit) != 0
}

fn solve_param_summaries_dense(
    index: &DenseHeapIndex<'_>,
    reachable_jir_list: &[u32],
    params_of: impl Fn(&ItemHeapFact) -> &[PartFieldRefParamSummary],
) -> (Vec<u64>, Vec<u64>) {
    let n = index.items.len();
    let mut no_raw_no_ret: Vec<u64> = vec![0; n];
    let mut no_raw_may_ret: Vec<u64> = vec![0; n];
    let mut active_fns: Vec<u32> = Vec::new();

    for &idx in reachable_jir_list {
        let params = params_of(index.items[idx as usize].fact);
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
            if p.deps_no_ret.is_some() {
                init_no |= bit;
            }
        }
        if init_may != 0 || init_no != 0 {
            no_raw_may_ret[idx as usize] = init_may;
            no_raw_no_ret[idx as usize] = init_no;
            active_fns.push(idx);
        }
    }

    if active_fns.is_empty() {
        return (no_raw_no_ret, no_raw_may_ret);
    }

    loop {
        let mut changed = false;
        for &idx in &active_fns {
            let cur_may = no_raw_may_ret[idx as usize];
            let cur_no = no_raw_no_ret[idx as usize];
            if cur_may == 0 && cur_no == 0 {
                continue;
            }
            let item = &index.items[idx as usize];
            let str_map = &index.part_str_maps[item.part_idx as usize];
            let mut next_may = cur_may;
            let mut next_no = cur_no;
            for p in params_of(item.fact) {
                if p.param_idx >= 64 {
                    continue;
                }
                let bit = 1u64 << p.param_idx;
                if (cur_may & bit) != 0
                    && !p
                        .deps_may_ret
                        .iter()
                        .all(|&d| dep_satisfied_dense(d, str_map, &no_raw_no_ret, &no_raw_may_ret))
                {
                    next_may &= !bit;
                    next_no &= !bit;
                } else if (cur_no & bit) != 0
                    && !p.deps_no_ret.as_ref().is_some_and(|deps| {
                        deps.iter().all(|&d| {
                            dep_satisfied_dense(d, str_map, &no_raw_no_ret, &no_raw_may_ret)
                        })
                    })
                {
                    next_no &= !bit;
                }
            }
            if next_may != cur_may || next_no != cur_no {
                no_raw_may_ret[idx as usize] = next_may;
                no_raw_no_ret[idx as usize] = next_no;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    (no_raw_no_ret, no_raw_may_ret)
}

fn solve_safe_field_ref_params_dense(
    index: &DenseHeapIndex<'_>,
    reachable_jir_list: &[u32],
) -> (Vec<u64>, Vec<u64>) {
    solve_param_summaries_dense(index, reachable_jir_list, |f| &f.field_ref_params)
}

#[inline]
fn unsize_dep_satisfied_dense(
    dep: AddrFreeUnsizeDep,
    index: &DenseHeapIndex<'_>,
    vtable_bits: &[u8],
) -> bool {
    let bit = if dep.is_deep {
        UNSIZE_VTABLE_DEEP_BIT
    } else {
        UNSIZE_VTABLE_DIRECT_BIT
    };
    if let Some(&target) = index.vtables.get(&(dep.concrete, Some(dep.principal))) {
        if target != TARGET_NONE {
            return (vtable_bits[target as usize] & bit) != 0;
        }
    }
    if dep.peeled != dep.concrete {
        if let Some(&target) = index.vtables.get(&(dep.peeled, Some(dep.principal))) {
            if target != TARGET_NONE {
                return (vtable_bits[target as usize] & bit) != 0;
            }
        }
    }
    false
}

fn solve_addr_free_ref_params_dense(
    facts: &[&PartitionHeapFacts],
    index: &DenseHeapIndex<'_>,
    reachable_jir_list: &[u32],
    color: &[u8],
) -> AddrFreeRefParams {
    let n = index.items.len();
    let mut no_addr_no_ret_vec: Vec<u64> = vec![0; n];
    let mut no_addr_may_ret_vec: Vec<u64> = vec![0; n];
    let mut vtable_bits_vec: Vec<u8> = vec![0; n];
    let mut active_fns: Vec<u32> = Vec::new();
    let mut active_vtables: Vec<((TypeId, Option<DefinitionId>), u32)> = Vec::new();

    for &idx in reachable_jir_list {
        let params = &index.items[idx as usize].fact.addr_free_ref_params;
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
            no_addr_may_ret_vec[idx as usize] = init_may;
            no_addr_no_ret_vec[idx as usize] = init_no;
            active_fns.push(idx);
        }
    }

    for (&key, &vidx) in &index.vtables {
        if vidx == TARGET_NONE || color[vidx as usize] == 0 {
            continue;
        }
        let params = &index.items[vidx as usize].fact.addr_free_ref_params;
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
            vtable_bits_vec[vidx as usize] = init;
            active_vtables.push((key, vidx));
        }
    }

    if !active_fns.is_empty() || !active_vtables.is_empty() {
        loop {
            let mut changed = false;
            for &(_, vidx) in &active_vtables {
                let cur = vtable_bits_vec[vidx as usize];
                if cur == 0 {
                    continue;
                }
                let item = &index.items[vidx as usize];
                let str_map = &index.part_str_maps[item.part_idx as usize];
                let mut next = cur;
                for p in &item.fact.addr_free_ref_params {
                    let bit = if p.param_idx == 0 {
                        UNSIZE_VTABLE_DIRECT_BIT
                    } else if p.param_idx as usize == DEEP_PARAM0_SLOT {
                        UNSIZE_VTABLE_DEEP_BIT
                    } else {
                        continue;
                    };
                    if (cur & bit) != 0
                        && !p.deps_no_ret.as_ref().is_some_and(|deps| {
                            deps.iter().all(|&d| {
                                dep_satisfied_dense(
                                    d,
                                    str_map,
                                    &no_addr_no_ret_vec,
                                    &no_addr_may_ret_vec,
                                )
                            })
                        })
                    {
                        next &= !bit;
                    }
                }
                if next != cur {
                    vtable_bits_vec[vidx as usize] = next;
                    changed = true;
                }
            }
            for &idx in &active_fns {
                let cur_may = no_addr_may_ret_vec[idx as usize];
                let cur_no = no_addr_no_ret_vec[idx as usize];
                if cur_may == 0 && cur_no == 0 {
                    continue;
                }
                let item = &index.items[idx as usize];
                let str_map = &index.part_str_maps[item.part_idx as usize];
                let mut next_may = cur_may;
                let mut next_no = cur_no;
                for p in &item.fact.addr_free_ref_params {
                    if p.param_idx >= 64 {
                        continue;
                    }
                    let bit = 1u64 << p.param_idx;
                    let may_ok = p.deps_may_ret.iter().all(|&d| {
                        dep_satisfied_dense(d, str_map, &no_addr_no_ret_vec, &no_addr_may_ret_vec)
                    }) && p
                        .unsize_deps_may_ret
                        .iter()
                        .all(|&u| unsize_dep_satisfied_dense(u, index, &vtable_bits_vec));
                    if (cur_may & bit) != 0 && !may_ok {
                        next_may &= !bit;
                        next_no &= !bit;
                    } else if (cur_no & bit) != 0 {
                        let no_ok = p.deps_no_ret.as_ref().is_some_and(|deps| {
                            deps.iter().all(|&d| {
                                dep_satisfied_dense(
                                    d,
                                    str_map,
                                    &no_addr_no_ret_vec,
                                    &no_addr_may_ret_vec,
                                )
                            })
                        }) && p.unsize_deps_no_ret.as_ref().is_some_and(|us| {
                            us.iter()
                                .all(|&u| unsize_dep_satisfied_dense(u, index, &vtable_bits_vec))
                        });
                        if !no_ok {
                            next_no &= !bit;
                        }
                    }
                }
                if next_may != cur_may || next_no != cur_no {
                    no_addr_may_ret_vec[idx as usize] = next_may;
                    no_addr_no_ret_vec[idx as usize] = next_no;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }

    let mut no_addr_no_ret = BTreeMap::new();
    let mut no_addr_may_ret = BTreeMap::new();
    for &idx in reachable_jir_list {
        let no_mask = no_addr_no_ret_vec[idx as usize];
        let may_mask = no_addr_may_ret_vec[idx as usize];
        if no_mask != 0 || may_mask != 0 {
            let name = index.items[idx as usize].name;
            if no_mask != 0 {
                no_addr_no_ret.insert(name.clone(), no_mask);
            }
            if may_mask != 0 {
                no_addr_may_ret.insert(name.clone(), may_mask);
            }
        }
    }
    let mut unsize_vtables = BTreeMap::new();
    for &(key, vidx) in &active_vtables {
        let bits = vtable_bits_vec[vidx as usize];
        if bits != 0 {
            unsize_vtables.insert(key, bits);
        }
    }

    let mut merged_std_crate_ids: BTreeSet<u64> = BTreeSet::new();
    for fact in facts {
        merged_std_crate_ids.extend(fact.std_crate_ids.iter().copied());
    }

    let (offset0_only_read, offset0_only_rw) =
        solve_offset0_only_params_dense(facts, index, reachable_jir_list);

    let result = AddrFreeRefParams::from(SolvedAddrFreeRefParams {
        params: super::addr_free::AddrFreeRefParams {
            no_addr_no_ret,
            no_addr_may_ret,
        },
        unsize_vtables,
        offset0_only_read,
        offset0_only_rw,
        std_crate_ids: merged_std_crate_ids.clone(),
    });

    if cfg!(debug_assertions) && reachable_jir_list.len() <= 16 {
        debug_verify_addr_free_ref_params_dense(
            facts,
            index,
            reachable_jir_list,
            &active_vtables,
            merged_std_crate_ids,
            &result,
        );
    }

    result
}

fn debug_verify_addr_free_ref_params_dense(
    facts: &[&PartitionHeapFacts],
    index: &DenseHeapIndex<'_>,
    reachable_jir_list: &[u32],
    active_vtables: &[(super::addr_free::UnsizeVtableKey, u32)],
    merged_std_crate_ids: BTreeSet<u64>,
    result: &AddrFreeRefParams,
) {
    let materialize_params = |item: &IndexedItem<'_>| -> Vec<AddrFreeParamSummary> {
        let pool = &facts[item.part_idx as usize].str_pool;
        let to_dep = |d: PartFieldRefCallDep| FieldRefCallDep {
            callee: pool[d.callee as usize].clone(),
            arg_idx: d.arg_idx,
            needs_no_ret: d.needs_no_ret,
        };
        item.fact
            .addr_free_ref_params
            .iter()
            .map(|p| AddrFreeParamSummary {
                param_idx: p.param_idx,
                deps_may_ret: p.deps_may_ret.iter().copied().map(to_dep).collect(),
                deps_no_ret: p
                    .deps_no_ret
                    .as_ref()
                    .map(|ds| ds.iter().copied().map(to_dep).collect()),
                unsize_deps_may_ret: p.unsize_deps_may_ret.clone(),
                unsize_deps_no_ret: p.unsize_deps_no_ret.clone(),
            })
            .collect()
    };
    let mut owned_summaries: Vec<(&JsName, Vec<AddrFreeParamSummary>)> = Vec::new();
    let mut owned_off0: Vec<(&JsName, Vec<Offset0ParamSummary>)> = Vec::new();
    for &idx in reachable_jir_list {
        let item = &index.items[idx as usize];
        if !item.fact.addr_free_ref_params.is_empty() {
            owned_summaries.push((item.name, materialize_params(item)));
        }
        if let Some(ps) = facts[item.part_idx as usize]
            .offset0_only_params
            .get(&item.local_idx)
        {
            let pool = &facts[item.part_idx as usize].str_pool;
            let mat = ps
                .iter()
                .map(|p| Offset0ParamSummary {
                    param_idx: p.param_idx,
                    writes: p.writes,
                    deps: p
                        .deps
                        .iter()
                        .map(|&(c, a)| Offset0CallDep {
                            callee: pool[c as usize].clone(),
                            arg_idx: a,
                        })
                        .collect(),
                })
                .collect();
            owned_off0.push((item.name, mat));
        }
    }
    let mut owned_vtables: Vec<(super::addr_free::UnsizeVtableKey, Vec<AddrFreeParamSummary>)> =
        Vec::new();
    for &(key, vidx) in active_vtables {
        let item = &index.items[vidx as usize];
        owned_vtables.push((key, materialize_params(item)));
    }
    let mut solved_ref = solve_addr_free_ref_params_from_summaries_with_vtables(
        owned_summaries.iter().map(|(n, ps)| (*n, ps.as_slice())),
        owned_vtables.iter().map(|(k, ps)| (*k, ps.as_slice())),
    );
    let (ref_r, ref_rw) = solve_offset0_only_params_from_summaries(
        owned_off0.iter().map(|(n, ps)| (*n, ps.as_slice())),
    );
    solved_ref.offset0_only_read = ref_r;
    solved_ref.offset0_only_rw = ref_rw;
    solved_ref.std_crate_ids = merged_std_crate_ids;
    let ref_result = AddrFreeRefParams::from(solved_ref);
    debug_assert_eq!(
        result, &ref_result,
        "invariant: dense AddrFreeRefParams solve must match reference addr_free.rs solver"
    );
}

fn solve_offset0_only_params_dense(
    facts: &[&PartitionHeapFacts],
    index: &DenseHeapIndex<'_>,
    reachable_jir_list: &[u32],
) -> (BTreeMap<JsName, u64>, BTreeMap<JsName, u64>) {
    let n = index.items.len();
    let mut off0_read_vec: Vec<u64> = vec![0; n];
    let mut off0_rw_vec: Vec<u64> = vec![0; n];
    let mut active_off0: Vec<u32> = Vec::new();
    for &idx in reachable_jir_list {
        let item = &index.items[idx as usize];
        let Some(params) = facts[item.part_idx as usize]
            .offset0_only_params
            .get(&item.local_idx)
        else {
            continue;
        };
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
            off0_rw_vec[idx as usize] = init_rw;
            off0_read_vec[idx as usize] = init_read;
            active_off0.push(idx);
        }
    }
    if !active_off0.is_empty() {
        loop {
            let mut changed = false;
            for &idx in &active_off0 {
                let cur_rw = off0_rw_vec[idx as usize];
                let cur_read = off0_read_vec[idx as usize];
                if cur_rw == 0 {
                    continue;
                }
                let item = &index.items[idx as usize];
                let str_map = &index.part_str_maps[item.part_idx as usize];
                let params = &facts[item.part_idx as usize].offset0_only_params[&item.local_idx];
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
                    let rw_ok = p.deps.iter().all(|&(callee_str, arg_idx)| {
                        if arg_idx >= 64 {
                            return false;
                        }
                        let target = str_map[callee_str as usize] & TARGET_IDX_MASK;
                        target != TARGET_NONE
                            && (off0_rw_vec[target as usize] & (1u64 << arg_idx)) != 0
                    });
                    if !rw_ok {
                        next_rw &= !bit;
                        next_read &= !bit;
                    } else if (cur_read & bit) != 0 {
                        let read_ok = p.deps.iter().all(|&(callee_str, arg_idx)| {
                            if arg_idx >= 64 {
                                return false;
                            }
                            let target = str_map[callee_str as usize] & TARGET_IDX_MASK;
                            target != TARGET_NONE
                                && (off0_read_vec[target as usize] & (1u64 << arg_idx)) != 0
                        });
                        if !read_ok {
                            next_read &= !bit;
                        }
                    }
                }
                if next_rw != cur_rw || next_read != cur_read {
                    off0_rw_vec[idx as usize] = next_rw;
                    off0_read_vec[idx as usize] = next_read;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }
    let mut offset0_only_read = BTreeMap::new();
    let mut offset0_only_rw = BTreeMap::new();
    for &idx in &active_off0 {
        let r_mask = off0_read_vec[idx as usize];
        let rw_mask = off0_rw_vec[idx as usize];
        if r_mask != 0 || rw_mask != 0 {
            let name = index.items[idx as usize].name;
            if r_mask != 0 {
                offset0_only_read.insert(name.clone(), r_mask);
            }
            if rw_mask != 0 {
                offset0_only_rw.insert(name.clone(), rw_mask);
            }
        }
    }
    (offset0_only_read, offset0_only_rw)
}

fn aggregate_box_acc_dense(
    facts: &[&PartitionHeapFacts],
    index: &DenseHeapIndex<'_>,
    reachable_jir_list: &[u32],
    has_fallback_boxes: bool,
) -> BoxScanAcc {
    let mut fast_acc = FastBoxScanAcc::default();
    if has_fallback_boxes {
        fast_acc.boxed.all_adts_boxed = true;
        fast_acc.boxed.all_non_adt_boxed = true;
    }
    if !reachable_jir_list.is_empty() {
        let (no_raw_no_ret, no_raw_may_ret) =
            solve_safe_field_ref_params_dense(index, reachable_jir_list);
        for &idx in reachable_jir_list {
            let item = &index.items[idx as usize];
            let fact = item.fact;
            if let Some(acc) = fact.box_acc.as_deref() {
                fast_acc.merge_compact(acc);
            }
            if !fact.pending_field_slot_borrows.is_empty() {
                let str_map = &index.part_str_maps[item.part_idx as usize];
                for borrow in &fact.pending_field_slot_borrows {
                    if !borrow
                        .deps
                        .iter()
                        .all(|&d| dep_satisfied_dense(d, str_map, &no_raw_no_ret, &no_raw_may_ret))
                    {
                        fast_acc
                            .field_slot_containers
                            .entry(HashFieldSlotKey(borrow.key))
                            .or_default()
                            .merge_compact(&borrow.containers);
                    }
                }
            }
        }
    }
    let box_acc = fast_acc.into_box_scan_acc();

    // Debug-build differential cross-check on small graphs against the canonical `boxes.rs`
    // reference helpers (compiled out in release builds; zero cost on large graphs).
    if cfg!(debug_assertions) && reachable_jir_list.len() <= 16 {
        let mut owned_summaries: Vec<(&JsName, Vec<FieldRefParamSummary>)> = Vec::new();
        for &idx in reachable_jir_list {
            let item = &index.items[idx as usize];
            if item.fact.field_ref_params.is_empty() {
                continue;
            }
            let pool = &facts[item.part_idx as usize].str_pool;
            let to_dep = |d: PartFieldRefCallDep| FieldRefCallDep {
                callee: pool[d.callee as usize].clone(),
                arg_idx: d.arg_idx,
                needs_no_ret: d.needs_no_ret,
            };
            let params = item
                .fact
                .field_ref_params
                .iter()
                .map(|p| FieldRefParamSummary {
                    param_idx: p.param_idx,
                    deps_may_ret: p.deps_may_ret.iter().copied().map(to_dep).collect(),
                    deps_no_ret: p
                        .deps_no_ret
                        .as_ref()
                        .map(|ds| ds.iter().copied().map(to_dep).collect()),
                })
                .collect();
            owned_summaries.push((item.name, params));
        }
        let ref_safe = solve_safe_field_ref_params_from_summaries(
            owned_summaries.iter().map(|(n, ps)| (*n, ps.as_slice())),
        );
        let mut ref_acc = BoxScanAcc::default();
        if has_fallback_boxes {
            ref_acc.mark_all_boxed();
        }
        for &idx in reachable_jir_list {
            let item = &index.items[idx as usize];
            let pool = &facts[item.part_idx as usize].str_pool;
            if let Some(acc) = item.fact.box_acc.as_deref() {
                let full = acc.to_box_acc();
                ref_acc.merge_ref(&full);
            }
            if !item.fact.pending_field_slot_borrows.is_empty() {
                let pending: Vec<PendingFieldSlotBorrow> = item
                    .fact
                    .pending_field_slot_borrows
                    .iter()
                    .map(|b| PendingFieldSlotBorrow {
                        key: b.key,
                        containers: b.containers.to_boxed_set(),
                        deps: b
                            .deps
                            .iter()
                            .map(|&d| FieldRefCallDep {
                                callee: pool[d.callee as usize].clone(),
                                arg_idx: d.arg_idx,
                                needs_no_ret: d.needs_no_ret,
                            })
                            .collect(),
                    })
                    .collect();
                apply_pending_field_slot_borrows(&pending, &ref_safe, &mut ref_acc);
            }
        }
        debug_assert_eq!(
            box_acc, ref_acc,
            "invariant: dense BoxScanAcc aggregation must match reference boxes.rs solver"
        );
    }

    box_acc
}

fn solve_packed_arr_vec_types_dense(
    index: &DenseHeapIndex<'_>,
    reachable_jir_list: &[u32],
    fallback_items_list: &[u32],
) -> BTreeSet<TypeId> {
    let mut disq: FastSet<TypeId> = FastSet::default();
    for &idx in fallback_items_list {
        let fact = index.items[idx as usize].fact;
        if fact.kind == ItemKind::Fn {
            return BTreeSet::new();
        }
        if fact.kind == ItemKind::Static {
            if fact.has_flag(FLAG_FB_SATURATE_PACKED_ARR) {
                return BTreeSet::new();
            }
            disq.extend(fact.packed_arr_disqualified.iter().copied());
        }
    }
    let mut cands: FastSet<TypeId> = FastSet::default();
    for &idx in reachable_jir_list {
        let fact = index.items[idx as usize].fact;
        cands.extend(fact.packed_arr_candidates.iter().copied());
        disq.extend(fact.packed_arr_disqualified.iter().copied());
    }
    cands.into_iter().filter(|ty| !disq.contains(ty)).collect()
}

/// Deterministically solves whole-program [`ByteViewPlan`] and [`HeapAnalysis`] from merged
/// per-partition [`PartitionHeapFacts`], folding `allocator_provider` across `facts`.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "consumed by ThinLTO Stage 1 heap/byte-views solver"
    )
)]
pub fn solve_heap_and_byte_views_from_partition_facts(
    facts: &[&PartitionHeapFacts],
    opts: &Opts,
    fat_str: bool,
    string_provenance_observed: bool,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    isolation_override: Option<(bool, bool)>,
) -> PartitionHeapSolveResult {
    let allocator_provider = facts.iter().fold(AllocatorProvider::Unknown, |acc, part| {
        acc.merge(part.allocator_provider)
    });
    solve_heap_and_byte_views_from_partition_facts_with_allocator(
        facts,
        allocator_provider,
        opts,
        fat_str,
        string_provenance_observed,
        native_bodies,
        isolation_override,
    )
}

/// Deterministically solves whole-program [`ByteViewPlan`] and [`HeapAnalysis`] from merged
/// per-partition [`PartitionHeapFacts`] using an explicit whole-table [`AllocatorProvider`].
///
/// Use this overload when the crate graph's allocator marker item (`__rust_no_alloc_shim_is_unstable`)
/// may live outside all reachable partitions.
#[expect(
    clippy::too_many_lines,
    reason = "staged whole-program ThinLTO heap, byte-view, per-type container, and ptr_world solver"
)]
pub fn solve_heap_and_byte_views_from_partition_facts_with_allocator(
    facts: &[&PartitionHeapFacts],
    allocator_provider: AllocatorProvider,
    opts: &Opts,
    fat_str: bool,
    string_provenance_observed: bool,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    isolation_override: Option<(bool, bool)>,
) -> PartitionHeapSolveResult {
    let index = crate::profile::time("heap_solve.index", || {
        DenseHeapIndex::build(facts, native_bodies, opts)
    });

    let byte_views = crate::profile::time("heap_solve.bv", || solve_byte_views_from_index(&index));

    let default_allocator = allocator_provider == AllocatorProvider::Default;
    let default_opt = opts.is_optimized() && default_allocator;
    let mut typed_heap_enabled = default_opt;
    let mut skip_rc_alloc_slice = typed_heap_enabled;
    let mut skip_native_string = default_opt && (!fat_str || !string_provenance_observed);
    let mut skip_native_vec = typed_heap_enabled;
    let mut observed_tier_a_byte_retype = false;
    let mut needs_tier_a_isolation = false;
    let mut raw_alloc_non_rc_pre_iso = false;
    let mut any_byte_retype_candidate = false;

    let mut scratch = DenseReachScratch::new(index.items.len(), index.seeds.len());
    let mut disqualified_vecs: BTreeSet<TypeId> = BTreeSet::new();
    let mut retyped_rc_types: BTreeSet<TypeId> = BTreeSet::new();
    let mut first_iter = true;

    loop {
        if !first_iter {
            scratch.reset();
        }
        first_iter = false;

        let policy = InterceptedOpPolicy {
            typed_heap: typed_heap_enabled,
            rc_alloc_slice: skip_rc_alloc_slice,
            native_string: skip_native_string,
            native_vec: skip_native_vec,
            fat_str,
            skip_fast_str_hooks: typed_heap_enabled,
        };
        let reach = crate::profile::time("heap_solve.bfs", || {
            run_partition_heap_reachability_dense(
                facts,
                &index,
                policy,
                &disqualified_vecs,
                &retyped_rc_types,
                &mut scratch,
            )
        });

        let (eff_non_rc_raw_alloc, byte_buf_retyped_on_tier_a) = if typed_heap_enabled {
            raw_alloc_non_rc_pre_iso |= reach.raw_alloc_reach.non_rc();
            any_byte_retype_candidate |= reach.any_byte_retype_candidate;
            let (non_rc, retype) = match isolation_override {
                Some((iso_non_rc, iso_retype)) => (iso_non_rc, iso_retype),
                None => {
                    let raw_alloc_isolatable =
                        reach.raw_alloc_reach.non_rc() && !reach.has_fallback_fn;
                    let retype_isolatable =
                        reach.any_byte_retype_candidate && !reach.has_fallback_byte_retype;
                    if default_opt && (raw_alloc_isolatable || retype_isolatable) {
                        needs_tier_a_isolation = true;
                    }
                    (
                        reach.raw_alloc_reach.non_rc(),
                        reach.any_byte_retype_candidate || reach.has_fallback_byte_retype,
                    )
                }
            };
            observed_tier_a_byte_retype |= retype;
            (non_rc, retype)
        } else {
            (
                reach.raw_alloc_reach.non_rc(),
                observed_tier_a_byte_retype || reach.has_fallback_byte_retype,
            )
        };

        let mut next_disq_vecs = disqualified_vecs.clone();
        let mut all_vecs_int = reach.has_fallback_fn && reach.vec_internally_accessed;
        let mut unowned_vec_consumers = BTreeSet::new();
        let mut next_rc_retyped = retyped_rc_types.clone();
        for &idx in &scratch.reachable_jir_list {
            let item = &index.items[idx as usize];
            let part = facts[item.part_idx as usize];
            if let Some((tys, all)) = part.vec_int_types.get(&item.local_idx) {
                next_disq_vecs.extend(tys.iter().copied());
                all_vecs_int |= *all;
            }
            if let Some(tys) = part.rc_retype_types.get(&item.local_idx) {
                next_rc_retyped.extend(tys.iter().copied());
            }
            if let Some(tys) = part.unowned_vec_consumers.get(&item.local_idx) {
                unowned_vec_consumers.extend(tys.iter().copied());
            }
        }
        if next_disq_vecs
            .iter()
            .any(|v| unowned_vec_consumers.contains(v))
        {
            all_vecs_int = true;
        }
        let all_rc_retyped = reach.has_fallback_fn;

        let next_typed = typed_heap_enabled && !eff_non_rc_raw_alloc && !byte_buf_retyped_on_tier_a;
        let next_rc_alloc_slice = next_typed && skip_rc_alloc_slice && !all_rc_retyped;
        let next_vec = next_typed && skip_native_vec && !all_vecs_int && !eff_non_rc_raw_alloc;
        let next_string = skip_native_string && !reach.string_internally_accessed;

        if next_typed == typed_heap_enabled
            && next_rc_alloc_slice == skip_rc_alloc_slice
            && next_string == skip_native_string
            && next_vec == skip_native_vec
            && next_disq_vecs == disqualified_vecs
            && next_rc_retyped == retyped_rc_types
        {
            return crate::profile::time("heap_solve.finalize", || {
                if !default_opt {
                    raw_alloc_non_rc_pre_iso = reach.raw_alloc_reach.non_rc();
                    any_byte_retype_candidate = reach.any_byte_retype_candidate;
                }
                let typed_heap_mode = if next_typed {
                    TypedHeapMode::Unregistered
                } else if default_opt
                    && eff_non_rc_raw_alloc
                    && !byte_buf_retyped_on_tier_a
                    && !byte_views.raw_byte_derefs()
                {
                    TypedHeapMode::BlkRegistered
                } else {
                    TypedHeapMode::Off
                };
                if debug_enabled() {
                    eprintln!(
                        "[heap.part] typed={} typed_mode={:?} nvec={} nstr={} raw_alloc={} non_rc_raw={} raw_non_rc_pre_iso={} retype_block={} needs_iso={} str_int={} vec_int={} str_into_bytes={} str_from_vec={} vec_from_raw={} bv_raw={} bv_elide_scalar={} fat_str={} str_prov_obs={}",
                        typed_heap_enabled,
                        typed_heap_mode,
                        next_vec,
                        next_string,
                        reach.raw_alloc_reach.any(),
                        eff_non_rc_raw_alloc,
                        raw_alloc_non_rc_pre_iso,
                        byte_buf_retyped_on_tier_a,
                        needs_tier_a_isolation,
                        reach.string_internally_accessed,
                        reach.vec_internally_accessed,
                        reach.native_str_into_bytes_reachable,
                        reach.native_str_from_vec_reachable,
                        reach.native_vec_from_raw_parts_reachable,
                        byte_views.raw_byte_derefs(),
                        byte_views.elide_scale_scalar(),
                        fat_str,
                        string_provenance_observed,
                    );
                }
                let effective_raw_alloc =
                    RawAllocReach::from_flags(reach.raw_alloc_reach.any(), eff_non_rc_raw_alloc);
                let box_acc = aggregate_box_acc_dense(
                    facts,
                    &index,
                    &scratch.reachable_jir_list,
                    reach.has_fallback_boxes,
                );
                let boxes = box_acc.finalize(BoxFinalizeCtx {
                    typed_heap_enabled,
                    raw_alloc_reach: effective_raw_alloc,
                    byte_views,
                    has_fallback_fn: reach.has_fallback_fn,
                });
                let packed_arr_vec_types = if next_vec {
                    solve_packed_arr_vec_types_dense(
                        &index,
                        &scratch.reachable_jir_list,
                        &scratch.fallback_items_list,
                    )
                    .into_iter()
                    .filter(|ty| !next_disq_vecs.contains(ty))
                    .collect()
                } else {
                    BTreeSet::new()
                };
                let addr_free_ref_params = solve_addr_free_ref_params_dense(
                    facts,
                    &index,
                    &scratch.reachable_jir_list,
                    &scratch.color,
                );
                let (all_adts_boxed, boxed_defs) = boxes.boxed_defs.into_parts();
                let (all_non_adt_boxed, boxed_non_adt_keys) = boxes.boxed_non_adt_keys.into_parts();
                let (all_arrays_boxed, boxed_array_elems) = boxes.boxed_array_elems.into_parts();
                let (all_zst_fields_observed, observed_zst_fields) =
                    boxes.observed_zst_fields.into_parts();
                let reachable_jir = if needs_tier_a_isolation {
                    let mut names: Vec<&JsName> = scratch
                        .reachable_jir_list
                        .iter()
                        .map(|&idx| index.items[idx as usize].name)
                        .collect();
                    names.sort_unstable();
                    names.into_iter().cloned().collect()
                } else {
                    BTreeSet::new()
                };
                let has_int_to_ptr = reach.has_int_to_ptr || reach.has_fallback_fn;
                // Collect per-type Vec/Rc facts across reachable JIR items.
                let mut vec_internally_accessed_types = BTreeSet::new();
                let mut all_vecs_internally_accessed =
                    reach.has_fallback_fn && reach.vec_internally_accessed;
                let mut rc_retyped_types = BTreeSet::new();
                let all_rc_retyped = reach.has_fallback_fn;
                let mut unowned_vec_consumers = BTreeSet::new();
                for &idx in &scratch.reachable_jir_list {
                    let item = &index.items[idx as usize];
                    let part = facts[item.part_idx as usize];
                    if let Some((tys, all)) = part.vec_int_types.get(&item.local_idx) {
                        vec_internally_accessed_types.extend(tys.iter().copied());
                        all_vecs_internally_accessed |= *all;
                    }
                    if let Some(tys) = part.rc_retype_types.get(&item.local_idx) {
                        rc_retyped_types.extend(tys.iter().copied());
                    }
                    if let Some(tys) = part.unowned_vec_consumers.get(&item.local_idx) {
                        unowned_vec_consumers.extend(tys.iter().copied());
                    }
                }
                if vec_internally_accessed_types
                    .iter()
                    .any(|v| unowned_vec_consumers.contains(v))
                {
                    all_vecs_internally_accessed = true;
                }
                // Use pre-isolation `reach.raw_alloc_reach.non_rc()` matching monolithic
                // `ReachOutcome::finalize_plan`.
                let world2_mode = World2Mode::compute(World2Demand {
                    default_allocator,
                    raw_alloc_non_rc: reach.raw_alloc_reach.non_rc(),
                    has_int_to_ptr,
                    has_ptr_mask_or_bitop: reach.world2_flags.has_ptr_mask_or_bitop,
                    has_over_aligned: reach.world2_flags.has_over_aligned,
                    has_mixed_scalar_retype: reach.world2_flags.has_mixed_scalar_retype,
                });
                if debug_enabled() {
                    eprintln!("[heap.part.w2] world2_mode={world2_mode:?}");
                }
                let isolated_raw_alloc_needs_byte_slice_ref = reach.raw_alloc_reach.non_rc()
                    && !eff_non_rc_raw_alloc
                    && !byte_views.raw_byte_derefs();
                let mut merged_ptr_world = PtrWorldPartitionSummary::default();
                let final_op_policy = InterceptedOpPolicy {
                    typed_heap: !matches!(typed_heap_mode, TypedHeapMode::Off),
                    native_string: next_string,
                    native_vec: next_vec && !all_vecs_internally_accessed,
                    fat_str,
                    rc_alloc_slice: typed_heap_mode.is_unregistered() && !all_rc_retyped,
                    skip_fast_str_hooks: false,
                };
                let cli_roots: BTreeSet<&str> = opts.roots.iter().map(String::as_str).collect();
                for (idx, item) in index.items.iter().enumerate() {
                    if scratch.color[idx] == 0 {
                        continue;
                    }
                    if dense_skips_hook_item(
                        facts,
                        item,
                        final_op_policy,
                        &vec_internally_accessed_types,
                        &rc_retyped_types,
                    ) {
                        continue;
                    }
                    if let Some(pw) = facts[item.part_idx as usize]
                        .ptr_world_items
                        .get(&item.local_idx)
                    {
                        merged_ptr_world.merge(pw);
                        if cli_roots.contains(item.name.as_str()) {
                            for (&item_id, &(pc, _)) in &pw.item_nodes {
                                for pi in 0..pc {
                                    merged_ptr_world.add_edge(
                                        PtrNode::FnParam {
                                            item: item_id,
                                            param_idx: pi,
                                        },
                                        PtrNode::OpaqueExternal,
                                    );
                                }
                                merged_ptr_world.add_edge(
                                    PtrNode::FnRet { item: item_id },
                                    PtrNode::OpaqueExternal,
                                );
                            }
                        }
                    }
                }
                let ptr_world = solve_ptr_world(
                    &merged_ptr_world,
                    PtrWorldSolveConfig::from_modes(
                        default_allocator,
                        opts.is_optimized(),
                        world2_mode,
                        byte_views.mode(),
                        effective_raw_alloc.any(),
                        has_int_to_ptr,
                    ),
                );
                let world2_mode =
                    if world2_mode == World2Mode::Off && ptr_world.should_auto_enable_world2() {
                        World2Mode::Active { all_raw: false }
                    } else {
                        world2_mode
                    };
                let mut plan = HeapPlan {
                    typed_heap_enabled: typed_heap_mode.is_unregistered(),
                    typed_heap_mode,
                    world2_mode,
                    native_string_enabled: next_string,
                    string_capacity_observed: reach.native_str_capacity_reachable
                        || reach.native_str_into_bytes_reachable
                        || reach.has_fallback_fn,
                    native_vec_enabled: next_vec && !all_vecs_internally_accessed,
                    utf16_str_enabled: false,
                    rc_retype_reachable: reach.rc_retype_reachable || reach.has_fallback_fn,
                    raw_alloc_reachable: effective_raw_alloc.any(),
                    non_rc_raw_alloc_reachable: effective_raw_alloc.non_rc(),
                    any_boxed: boxes.any_boxed,
                    boxed_defs,
                    boxed_non_adt_keys,
                    all_non_adt_boxed,
                    all_adts_boxed,
                    raw_field_projected_defs: boxes.raw_field_projected_defs,
                    raw_field_projected_non_adt_keys: boxes.raw_field_projected_non_adt_keys,
                    smi_u32_fields: BTreeSet::new(),
                    split_i64_fields: BTreeSet::new(),
                    packed_arr_vec_types,
                    fat_str,
                    identity_free_array_params: BTreeMap::new(),
                    addr_free_ref_params,
                    observed_zst_fields,
                    all_zst_fields_observed,
                };
                plan.set_ext(HeapPlanExt {
                    vec_internally_accessed_types,
                    all_vecs_internally_accessed,
                    vec_from_raw_disqualified_types: BTreeSet::new(),
                    all_vecs_from_raw_disqualified: false,
                    rc_retyped_types,
                    all_rc_retyped,
                    boxed_array_elems,
                    all_arrays_boxed,
                    isolated_raw_alloc_needs_byte_slice_ref,
                    ptr_world: Some(ptr_world),
                });
                let analysis = HeapAnalysis {
                    plan,
                    typed_heap_mode,
                    plain_box_only: boxes.plain_box_only,
                    windowed_chunk_slice_params: BTreeMap::new(),
                    has_int_to_ptr,
                };
                PartitionHeapSolveResult {
                    byte_views,
                    analysis,
                    needs_tier_a_isolation,
                    reachable_jir,
                    raw_alloc_non_rc_pre_iso,
                    any_byte_retype_candidate,
                }
            });
        }

        typed_heap_enabled = next_typed;
        skip_rc_alloc_slice = next_rc_alloc_slice;
        skip_native_string = next_string;
        skip_native_vec = next_vec;
        disqualified_vecs = next_disq_vecs;
        retyped_rc_types = next_rc_retyped;
    }
}

// -------------------------------------------------------------------------------------------
// Narrow per-partition Stage 2 cache-slice hashing
// -------------------------------------------------------------------------------------------

fn hash_def_id(hasher: &mut Hasher128, def: DefinitionId) {
    hasher.write(&def.crate_id.to_le_bytes());
    hasher.write(&def.local_hash.to_le_bytes());
}

fn hash_non_adt_elem_key(hasher: &mut Hasher128, elem: &NonAdtElemKey) {
    match elem {
        NonAdtElemKey::Adt(d) => {
            hasher.write(&[0]);
            hash_def_id(hasher, *d);
        }
        NonAdtElemKey::Int(signed, w) => {
            hasher.write(&[1, u8::from(*signed), encode_int_width(*w) as u8]);
        }
        NonAdtElemKey::Float(w) => {
            hasher.write(&[2, encode_float_width(*w) as u8]);
        }
        NonAdtElemKey::Bool => hasher.write(&[3]),
        NonAdtElemKey::Char => hasher.write(&[4]),
        NonAdtElemKey::Str => hasher.write(&[5]),
        NonAdtElemKey::Ref => hasher.write(&[6]),
        NonAdtElemKey::Raw => hasher.write(&[7]),
        NonAdtElemKey::Array(len) => {
            hasher.write(&[8]);
            hasher.write(&len.to_le_bytes());
        }
        NonAdtElemKey::Slice => hasher.write(&[9]),
        NonAdtElemKey::Tuple(n) => {
            hasher.write(&[10]);
            hasher.write(&(*n as u64).to_le_bytes());
        }
        NonAdtElemKey::Closure(d) => {
            hasher.write(&[11]);
            hash_def_id(hasher, *d);
        }
        NonAdtElemKey::Coroutine(d) => {
            hasher.write(&[12]);
            hash_def_id(hasher, *d);
        }
        NonAdtElemKey::CoroutineClosure(d) => {
            hasher.write(&[13]);
            hash_def_id(hasher, *d);
        }
        NonAdtElemKey::Other => hasher.write(&[14]),
    }
}

fn hash_non_adt_box_key(hasher: &mut Hasher128, key: &NonAdtBoxKey) {
    match key {
        NonAdtBoxKey::Tuple(elems) => {
            hasher.write(&[0]);
            hasher.write(&(elems.len() as u32).to_le_bytes());
            for elem in elems {
                hash_non_adt_elem_key(hasher, elem);
            }
        }
        NonAdtBoxKey::Closure(d) => {
            hasher.write(&[1]);
            hash_def_id(hasher, *d);
        }
        NonAdtBoxKey::Coroutine(d) => {
            hasher.write(&[2]);
            hash_def_id(hasher, *d);
        }
        NonAdtBoxKey::CoroutineClosure(d) => {
            hasher.write(&[3]);
            hash_def_id(hasher, *d);
        }
        NonAdtBoxKey::Other => hasher.write(&[4]),
    }
}

fn hash_zst_key(hasher: &mut Hasher128, key: ZstKey) {
    match key {
        ZstKey::Unit => hasher.write(&[0]),
        ZstKey::Adt(d) => {
            hasher.write(&[1]);
            hash_def_id(hasher, d);
        }
        ZstKey::Array0 => hasher.write(&[2]),
        ZstKey::Other => hasher.write(&[3]),
    }
}

/// Hashes ONLY the global heap/byte-view flags and the partition-relevant slices of [`HeapPlan`]
/// referenced by `facts` into `hasher`, so adding an unrelated boxed ADT, raw-projected ADT, ZST
/// marker, or packed `Vec` in another crate never invalidates this partition's Stage 2 cache key.
#[expect(
    clippy::too_many_lines,
    reason = "exhaustively hashes every HeapPlan section to keep Stage 2 cache keys sound"
)]
pub(crate) fn hash_partition_heap_slice(
    hasher: &mut Hasher128,
    facts: &PartitionHeapFacts,
    heap: &HeapPlan,
    byte_views: ByteViewPlan,
    plain_box_only: bool,
    has_int_to_ptr: bool,
) {
    hasher.write(b"mires.heap_slice.v1\0");

    // Exhaustively destructure `HeapPlan` so adding any future field forces classifying it here.
    let HeapPlan {
        typed_heap_enabled,
        typed_heap_mode: _,
        world2_mode,
        native_string_enabled,
        string_capacity_observed,
        native_vec_enabled,
        utf16_str_enabled,
        rc_retype_reachable,
        raw_alloc_reachable,
        non_rc_raw_alloc_reachable,
        any_boxed,
        boxed_defs,
        boxed_non_adt_keys,
        all_non_adt_boxed,
        all_adts_boxed,
        raw_field_projected_defs,
        raw_field_projected_non_adt_keys,
        smi_u32_fields,
        split_i64_fields,
        packed_arr_vec_types,
        fat_str,
        identity_free_array_params,
        addr_free_ref_params,
        observed_zst_fields,
        all_zst_fields_observed,
    } = heap;

    let bv_tag = match byte_views {
        ByteViewPlan::ProxyFreeElideScalar => 0u8,
        ByteViewPlan::DirectInline => 1u8,
        ByteViewPlan::RawByteDerefs => 2u8,
        ByteViewPlan::RawByteInitialized => 3u8,
    };
    let mode_tag = match heap.typed_heap_mode() {
        TypedHeapMode::Off => 0u8,
        TypedHeapMode::BlkRegistered => 1u8,
        TypedHeapMode::Unregistered => 2u8,
    };
    hasher.write(&[
        bv_tag,
        u8::from(plain_box_only),
        u8::from(has_int_to_ptr),
        u8::from(*typed_heap_enabled),
        mode_tag,
        world2_mode.tag(),
        u8::from(*native_string_enabled),
        u8::from(*string_capacity_observed),
        u8::from(*native_vec_enabled),
        u8::from(*utf16_str_enabled),
        u8::from(*rc_retype_reachable),
        u8::from(*raw_alloc_reachable),
        u8::from(*non_rc_raw_alloc_reachable),
        u8::from(*any_boxed),
        u8::from(*all_non_adt_boxed),
        u8::from(*all_adts_boxed),
        u8::from(*fat_str),
        u8::from(*all_zst_fields_observed),
    ]);

    fn dedup_sorted<T: Copy + Ord>(slice: &[T]) -> std::borrow::Cow<'_, [T]> {
        if slice.windows(2).all(|w| w[0] < w[1]) {
            std::borrow::Cow::Borrowed(slice)
        } else {
            let mut sorted: Vec<T> = slice.to_vec();
            sorted.sort_unstable();
            sorted.dedup();
            std::borrow::Cow::Owned(sorted)
        }
    }

    // Section 1: Partition-referenced `boxed_defs` (omitted when `!any_boxed || all_adts_boxed`).
    hasher.write(&[1]);
    if *any_boxed && !*all_adts_boxed && !boxed_defs.is_empty() {
        for &def in dedup_sorted(&facts.referenced_adt_defs).as_ref() {
            if boxed_defs.contains(&def) {
                hasher.write(&[1]);
                hash_def_id(hasher, def);
            }
        }
    }

    // Section 2: Partition-referenced `raw_field_projected_defs`.
    hasher.write(&[2]);
    if !raw_field_projected_defs.is_empty() {
        for &def in dedup_sorted(&facts.referenced_adt_defs).as_ref() {
            if raw_field_projected_defs.contains(&def) {
                hasher.write(&[1]);
                hash_def_id(hasher, def);
            }
        }
    }

    let non_adt_sorted = facts
        .referenced_non_adt_keys
        .windows(2)
        .all(|w| w[0] < w[1]);

    // Section 3: Partition-referenced `boxed_non_adt_keys`.
    hasher.write(&[3]);
    if *any_boxed && !*all_non_adt_boxed && !boxed_non_adt_keys.is_empty() {
        if non_adt_sorted {
            for key in &facts.referenced_non_adt_keys {
                if boxed_non_adt_keys.contains(key) {
                    hasher.write(&[1]);
                    hash_non_adt_box_key(hasher, key);
                }
            }
        } else {
            let mut sorted: Vec<&NonAdtBoxKey> = facts.referenced_non_adt_keys.iter().collect();
            sorted.sort();
            sorted.dedup();
            for key in sorted {
                if boxed_non_adt_keys.contains(key) {
                    hasher.write(&[1]);
                    hash_non_adt_box_key(hasher, key);
                }
            }
        }
    }

    // Section 4: Partition-referenced `raw_field_projected_non_adt_keys`.
    hasher.write(&[4]);
    if !raw_field_projected_non_adt_keys.is_empty() {
        if non_adt_sorted {
            for key in &facts.referenced_non_adt_keys {
                if raw_field_projected_non_adt_keys.contains(key) {
                    hasher.write(&[1]);
                    hash_non_adt_box_key(hasher, key);
                }
            }
        } else {
            let mut sorted: Vec<&NonAdtBoxKey> = facts.referenced_non_adt_keys.iter().collect();
            sorted.sort();
            sorted.dedup();
            for key in sorted {
                if raw_field_projected_non_adt_keys.contains(key) {
                    hasher.write(&[1]);
                    hash_non_adt_box_key(hasher, key);
                }
            }
        }
    }

    // Section 5: Partition-referenced `observed_zst_fields`.
    hasher.write(&[5]);
    if !*all_zst_fields_observed && !observed_zst_fields.is_empty() {
        if facts.referenced_zst_keys.windows(2).all(|w| w[0] < w[1]) {
            for &key in &facts.referenced_zst_keys {
                if observed_zst_fields.contains(&key) {
                    hasher.write(&[1]);
                    hash_zst_key(hasher, key);
                }
            }
        } else {
            let mut sorted: Vec<ZstKey> = facts.referenced_zst_keys.clone();
            sorted.sort_unstable();
            sorted.dedup();
            for key in sorted {
                if observed_zst_fields.contains(&key) {
                    hasher.write(&[1]);
                    hash_zst_key(hasher, key);
                }
            }
        }
    }

    // Section 6: Partition-referenced `packed_arr_vec_types`.
    hasher.write(&[6]);
    if *native_vec_enabled && !packed_arr_vec_types.is_empty() {
        for &ty in dedup_sorted(&facts.referenced_arr_vec_types).as_ref() {
            if packed_arr_vec_types.contains(&ty) {
                hasher.write(&[1]);
                hasher.write(&ty.0.to_le_bytes());
            }
        }
    }

    // Section 7: Partition-referenced `smi_u32_fields`.
    hasher.write(&[7]);
    if !smi_u32_fields.is_empty() {
        for &ty in dedup_sorted(&facts.referenced_adt_types).as_ref() {
            for &(_, field_idx) in smi_u32_fields.range((ty, 0)..=(ty, u32::MAX)) {
                hasher.write(&[1]);
                hasher.write(&ty.0.to_le_bytes());
                hasher.write(&field_idx.to_le_bytes());
            }
        }
    }

    // Section 10: Partition-referenced `split_i64_fields`.
    hasher.write(&[10]);
    if !split_i64_fields.is_empty() {
        for &ty in dedup_sorted(&facts.referenced_adt_types).as_ref() {
            for &(_, field_idx) in split_i64_fields.range((ty, 0)..=(ty, u32::MAX)) {
                hasher.write(&[1]);
                hasher.write(&ty.0.to_le_bytes());
                hasher.write(&field_idx.to_le_bytes());
            }
        }
    }

    // Sections 8 & 9 share the partition-relevant symbol mask over `facts.str_pool`.
    let rel_symbols = (!identity_free_array_params.is_empty() || !addr_free_ref_params.is_empty())
        .then(|| {
            let mut seen: Vec<bool> = vec![false; facts.str_pool.len()];
            for item in &facts.items {
                seen[item.name as usize] = true;
                for edge in &item.jir_callees {
                    seen[edge.callee as usize] = true;
                }
                for &r in &item.item_refs {
                    seen[r as usize] = true;
                }
            }
            seen
        });

    // Section 8: Partition-referenced `identity_free_array_params`.
    hasher.write(&[8]);
    if !identity_free_array_params.is_empty() {
        let seen = rel_symbols
            .as_ref()
            .expect("invariant: rel_symbols populated when map is non-empty");
        let mut matched: Vec<(&JsName, u64)> = Vec::new();
        for (idx, &is_rel) in seen.iter().enumerate() {
            if is_rel {
                let name = &facts.str_pool[idx];
                if let Some(&mask) = identity_free_array_params.get(name) {
                    matched.push((name, mask));
                }
            }
        }
        matched.sort_unstable_by(|a, b| a.0.cmp(b.0));
        for (name, mask) in matched {
            let bytes = name.as_str().as_bytes();
            hasher.write(&[1]);
            hasher.write(&(bytes.len() as u32).to_le_bytes());
            hasher.write(bytes);
            hasher.write(&mask.to_le_bytes());
        }
    }

    // Section 9: Partition-referenced `addr_free_ref_params`.
    hasher.write(&[9]);
    if !addr_free_ref_params.is_empty() {
        let seen = rel_symbols
            .as_ref()
            .expect("invariant: rel_symbols populated when map is non-empty");
        let mut matched: Vec<(&JsName, u64, u64, u64, u64)> = Vec::new();
        for (idx, &is_rel) in seen.iter().enumerate() {
            if is_rel {
                let name = &facts.str_pool[idx];
                let no_ret = addr_free_ref_params
                    .no_addr_no_ret
                    .get(name)
                    .copied()
                    .unwrap_or(0);
                let may_ret = addr_free_ref_params
                    .no_addr_may_ret
                    .get(name)
                    .copied()
                    .unwrap_or(0);
                let off0_r = addr_free_ref_params
                    .offset0_only_read
                    .get(name)
                    .copied()
                    .unwrap_or(0);
                let off0_rw = addr_free_ref_params
                    .offset0_only_rw
                    .get(name)
                    .copied()
                    .unwrap_or(0);
                if no_ret != 0 || may_ret != 0 || off0_r != 0 || off0_rw != 0 {
                    matched.push((name, no_ret, may_ret, off0_r, off0_rw));
                }
            }
        }
        matched.sort_unstable_by(|a, b| a.0.cmp(b.0));
        for (name, no_ret, may_ret, off0_r, off0_rw) in matched {
            let bytes = name.as_str().as_bytes();
            hasher.write(&[1]);
            hasher.write(&(bytes.len() as u32).to_le_bytes());
            hasher.write(bytes);
            hasher.write(&no_ret.to_le_bytes());
            hasher.write(&may_ret.to_le_bytes());
            hasher.write(&off0_r.to_le_bytes());
            hasher.write(&off0_rw.to_le_bytes());
        }
        for &cid in &addr_free_ref_params.std_crate_ids {
            hasher.write(&[3]);
            hasher.write(&cid.to_le_bytes());
        }
        if !addr_free_ref_params.unsize_vtables.is_empty() {
            let mut matched_vtables: Vec<(TypeId, Option<DefinitionId>, u8)> = Vec::new();
            for item in &facts.items {
                for &query in &item.unsize_vtable_queries {
                    if let Some(&mask) = addr_free_ref_params.unsize_vtables.get(&query) {
                        matched_vtables.push((query.0, query.1, mask));
                    }
                }
            }
            matched_vtables.sort_unstable();
            matched_vtables.dedup();
            for (concrete, principal, mask) in matched_vtables {
                hasher.write(&[2]);
                hasher.write(&concrete.0.to_le_bytes());
                match principal {
                    Some(d) => {
                        hasher.write(&[1]);
                        hash_def_id(hasher, d);
                    }
                    None => hasher.write(&[0]),
                }
                hasher.write(&[mask]);
            }
        }
    }

    // Section 11: Narrow partition-referenced extended per-type container, box-array, and
    // PtrWorldPlan state (so unrelated partitions never bust this partition's cache key).
    hasher.write(&[11]);
    if let Some(ext) = heap.ext() {
        hasher.write(&[
            1,
            u8::from(ext.all_vecs_internally_accessed),
            u8::from(ext.all_vecs_from_raw_disqualified),
            u8::from(ext.all_rc_retyped),
            u8::from(ext.all_arrays_boxed),
            u8::from(ext.isolated_raw_alloc_needs_byte_slice_ref),
        ]);
        let need_vec_types = (!ext.all_vecs_internally_accessed
            && !ext.vec_internally_accessed_types.is_empty())
            || (!ext.all_vecs_from_raw_disqualified
                && !ext.vec_from_raw_disqualified_types.is_empty());
        let rel_vec_tys: BTreeSet<TypeId> = if need_vec_types {
            let mut s: BTreeSet<TypeId> = facts.referenced_adt_types.iter().copied().collect();
            for &ty in facts.item_vec_tys.values() {
                s.insert(ty);
            }
            for (tys, _) in facts.vec_int_types.values() {
                s.extend(tys.iter().copied());
            }
            s
        } else {
            BTreeSet::new()
        };
        if !ext.all_vecs_internally_accessed && !ext.vec_internally_accessed_types.is_empty() {
            for &ty in &rel_vec_tys {
                if ext.vec_internally_accessed_types.contains(&ty) {
                    hasher.write(&[1]);
                    hasher.write(&ty.0.to_le_bytes());
                }
            }
        }
        hasher.write(&[0]);
        if !ext.all_vecs_from_raw_disqualified && !ext.vec_from_raw_disqualified_types.is_empty() {
            for &ty in &rel_vec_tys {
                if ext.vec_from_raw_disqualified_types.contains(&ty) {
                    hasher.write(&[1]);
                    hasher.write(&ty.0.to_le_bytes());
                }
            }
        }
        hasher.write(&[0]);
        if !ext.all_rc_retyped && !ext.rc_retyped_types.is_empty() {
            let mut rel_rc_tys: BTreeSet<TypeId> =
                facts.referenced_adt_types.iter().copied().collect();
            for &(tail_ty, elem_ty) in facts.item_rc_slice_tys.values() {
                rel_rc_tys.insert(tail_ty);
                if let Some(e) = elem_ty {
                    rel_rc_tys.insert(e);
                }
            }
            for tys in facts.rc_retype_types.values() {
                rel_rc_tys.extend(tys.iter().copied());
            }
            for &ty in &rel_rc_tys {
                if ext.rc_retyped_types.contains(&ty) {
                    hasher.write(&[1]);
                    hasher.write(&ty.0.to_le_bytes());
                }
            }
        }
        hasher.write(&[0]);
        if !ext.all_arrays_boxed && !ext.boxed_array_elems.is_empty() {
            let rel_defs = dedup_sorted(&facts.referenced_adt_defs);
            for elem in &ext.boxed_array_elems {
                let relevant = match elem {
                    NonAdtElemKey::Adt(def) => rel_defs.binary_search(def).is_ok(),
                    _ => true,
                };
                if relevant {
                    hasher.write(&[1]);
                    hash_non_adt_elem_key(hasher, elem);
                }
            }
        }
        hasher.write(&[0]);
        if let Some(pw) = &ext.ptr_world {
            hasher.write(&[1]);
            pw.update_partition_hash(
                hasher,
                facts.ptr_world_items.values(),
                &facts.referenced_adt_defs,
            );
        } else {
            hasher.write(&[0]);
        }
    } else {
        hasher.write(&[0]);
    }
}

#[cfg(test)]
#[expect(
    clippy::too_many_lines,
    reason = "unit tests build multi-partition JIR fixtures inline"
)]
mod tests {
    use std::num::NonZeroU64;
    use std::sync::Arc;

    use mires_jir_ssa::repr::{
        Carrier, Func, Op, OpKind, Proj, RBlock, RCallee, RTerm, Root, ValueDef, ValueId,
    };
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::interns::StrId;
    use mires_object::jir::origin::{CallerLocation, OriginId, OriginTable};
    use mires_object::jir::semantic::{
        AbiSignature, BinaryOp, Body, BodySemantic, CallSemantic, CastKind, DefinitionId,
        DirectItemRef, FnBody, ItemId, Signature, StandardOperation, VtableBody, VtableMethod,
    };
    use mires_object::jir::summary::ItemSummary;
    use mires_object::jir::types::{
        AdtKind, AdtMeta, AllocatorIdentity, FieldDescriptor, FieldKey, FloatWidth, IntFacts,
        IntWidth, JsFacts, LayoutFacts, PointerForm, RepresentationCandidate, TypeDescriptor,
        TypeKind,
    };
    use mires_object::object::Linkage;

    use super::*;
    use crate::analysis::byte_views::{
        analyze_reachable as bv_analyze_reachable, collect_std_crate_ids,
    };
    use crate::analysis::heap::array_identity::compute_partition_array_params;
    use crate::analysis::heap::{
        analyze_reachable_with_str_prov_and_pod_flat_ex, run_exact_tier_a_isolation,
    };
    use crate::item::LinkJir;
    use crate::opts::{OptimizerConfig, Profile};
    use crate::plan::pod_flat::{PodFlatElem, PodFlatFieldKind, PodFlatLayout, PodFlatPlan};

    const NO_ORIGIN: OriginId = OriginId(0);

    fn speed_opts() -> Opts {
        Opts {
            optimizer: OptimizerConfig::on(),
            profile: Some(Profile::ReleaseSpeed),
            ..Opts::default()
        }
    }

    fn mk_desc(id: u128, kind: TypeKind, size: u64, is_indirect: bool) -> TypeDescriptor {
        let tid = TypeId(id);
        let int = match kind {
            TypeKind::Integer { signed, width } => Some(IntFacts { signed, width }),
            _ => None,
        };
        let layout = if size == 0 {
            LayoutFacts::zst()
        } else {
            LayoutFacts::sized(size, NonZeroU64::new(size).unwrap())
        };
        TypeDescriptor {
            id: tid,
            name: None,
            kind,
            layout,
            js: JsFacts {
                int,
                is_indirect,
                needs_clone: is_indirect,
                peeled: tid,
                transparent: None,
                crosses_transparent_union: false,
                enum_repr: None,
                unsized_tail: None,
                byte_element: false,
                pointer_form: None,
                fields: Vec::new(),
            },
        }
    }

    fn mk_ptr_desc(
        id: u128,
        pointee: TypeId,
        raw: bool,
        mutable: bool,
        form: PointerForm,
    ) -> TypeDescriptor {
        let kind = if raw {
            TypeKind::RawPointer { pointee, mutable }
        } else {
            TypeKind::Reference { pointee, mutable }
        };
        let mut d = mk_desc(id, kind, 4, false);
        d.js.pointer_form = Some(form);
        d
    }

    fn mk_struct_desc(
        id: u128,
        def: DefinitionId,
        name: StrId,
        fields: Vec<FieldDescriptor>,
        size: u64,
        meta: AdtMeta,
    ) -> TypeDescriptor {
        let mut d = mk_desc(
            id,
            TypeKind::Adt {
                def,
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name,
                    fields: fields.clone(),
                },
                meta,
            },
            size,
            size > 0,
        );
        d.js.fields = fields;
        d
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "synthetic LinkItem fixture builder for multi-partition parity unit tests"
    )]
    fn mk_fn_item(
        name: &str,
        crate_name: &str,
        debug_path: &str,
        root: bool,
        provider: AllocatorProvider,
        interns: Arc<Interns>,
        semantic: BodySemantic,
        refs: &[&str],
        crate_id: u64,
        local_hash: u64,
    ) -> LinkItem {
        let linkage = if root {
            Linkage::rooted(JsName::from(name))
        } else {
            Linkage::internal()
        };
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id,
                local_hash,
            },
            instantiation: 0,
        };
        let body = Body::Function(FnBody {
            item: item_id,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic,
            signature: Signature {
                arguments: Vec::new(),
                result: TypeId(1),
                abi: AbiSignature::default(),
            },
        });
        let summary = ItemSummary::synthetic_available(JsName::from(name), Some(item_id))
            .with_kind(ItemKind::Fn)
            .with_linkage(linkage.clone());
        let jir = LinkJir::from_decoded(summary, body, OriginTable::empty(StrId(0)), interns);
        LinkItem {
            name: JsName::from(name),
            kind: ItemKind::Fn,
            crate_name: crate_name.to_owned(),
            debug_path: debug_path.to_owned(),
            js: String::new(),
            refs: refs.iter().map(|s| JsName::from(*s)).collect(),
            zombies: Vec::new(),
            linkage,
            synthesized: None,
            map: Default::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: provider,
            jir,
        }
    }

    fn mk_alloc_item(name: &str, provider: AllocatorProvider) -> LinkItem {
        LinkItem {
            name: JsName::from(name),
            kind: ItemKind::Alloc,
            crate_name: "alloc".to_owned(),
            debug_path: format!("__rustc::{name}"),
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::fixed(JsName::from(name)),
            synthesized: None,
            map: Default::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: provider,
            jir: LinkJir::Synthesized,
        }
    }

    fn mk_func(
        local_hash: u64,
        params: Vec<ValueId>,
        param_tys: Vec<TypeId>,
        result_ty: TypeId,
        ops: Vec<Op>,
        values: Vec<ValueDef>,
        term: RTerm,
    ) -> Func {
        Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 10,
                    local_hash,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: param_tys,
                result: result_ty,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(values),
            blocks: IndexVec::from(vec![RBlock {
                params,
                plain_ops: ops,
                term,
            }]),
        }
    }

    /// Strips sibling partitions' items in `table` down to `LinkJir::SummaryOnly` (NO decoded
    /// `Body`, NO `Interns`) and removes sibling entries from `funcs` so tests prove
    /// `scan_partition_heap_facts` NEVER requires sibling decoding.
    fn scan_partitions_isolated(
        full_table: &BTreeMap<JsName, LinkItem>,
        full_funcs: &BTreeMap<JsName, Result<Func, Decline>>,
        partitions: &[Vec<JsName>],
        std_crate_ids: &BTreeSet<u64>,
        pod_flat: Option<&PodFlatPlan>,
    ) -> Vec<PartitionHeapFacts> {
        partitions
            .iter()
            .map(|part_items| {
                let own_set: BTreeSet<&JsName> = part_items.iter().collect();
                let mut part_table = BTreeMap::new();
                for (name, item) in full_table {
                    if own_set.contains(name) {
                        part_table.insert(name.clone(), item.clone());
                    } else {
                        let mut stripped = item.clone();
                        stripped.jir = match item.jir.summary() {
                            Some(summary) => LinkJir::from_summary(summary.clone()),
                            None => LinkJir::Synthesized,
                        };
                        part_table.insert(name.clone(), stripped);
                    }
                }
                let mut part_funcs: BTreeMap<JsName, Result<&Func, Decline>> = BTreeMap::new();
                for name in part_items {
                    if let Some(entry) = full_funcs.get(name) {
                        let borrowed = match entry {
                            Ok(f) => Ok(f),
                            Err(e) => Err(e.clone()),
                        };
                        part_funcs.insert(name.clone(), borrowed);
                    }
                }
                let facts = scan_partition_heap_facts(
                    &part_table,
                    &part_funcs,
                    part_items,
                    std_crate_ids,
                    pod_flat,
                );
                let bytes = facts.to_wire_bytes();
                let decoded = PartitionHeapFacts::from_wire_bytes(&bytes)
                    .expect("freshly serialized PartitionHeapFacts must decode cleanly");
                assert_eq!(decoded, facts, "wire round-trip must be lossless");
                decoded
            })
            .collect()
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "parity test harness threading monolithic and partition solver inputs"
    )]
    fn assert_full_parity(
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<Func, Decline>>,
        partitions: &[Vec<JsName>],
        opts: &Opts,
        fat_str: bool,
        string_provenance_observed: bool,
        pod_flat: Option<&PodFlatPlan>,
        run_exact_iso_if_needed: bool,
    ) -> PartitionHeapSolveResult {
        let native_bodies = BTreeMap::new();
        let std_crate_ids = collect_std_crate_ids(table);
        let mono_bv = bv_analyze_reachable(table, funcs, &native_bodies, &opts.roots, pod_flat);
        let mono_heap = analyze_reachable_with_str_prov_and_pod_flat_ex(
            table,
            funcs,
            &native_bodies,
            opts,
            mono_bv,
            fat_str,
            string_provenance_observed,
            pod_flat,
        );

        let part_facts =
            scan_partitions_isolated(table, funcs, partitions, &std_crate_ids, pod_flat);
        let refs: Vec<&PartitionHeapFacts> = part_facts.iter().collect();
        let mut solved = solve_heap_and_byte_views_from_partition_facts(
            &refs,
            opts,
            fat_str,
            string_provenance_observed,
            &native_bodies,
            None,
        );
        if run_exact_iso_if_needed && solved.needs_tier_a_isolation {
            let iso = run_exact_tier_a_isolation(
                table,
                funcs,
                &native_bodies,
                opts,
                solved.byte_views,
                fat_str,
                string_provenance_observed,
                pod_flat,
            );
            solved = solve_heap_and_byte_views_from_partition_facts(
                &refs,
                opts,
                fat_str,
                string_provenance_observed,
                &native_bodies,
                Some(iso),
            );
            assert!(
                !solved.needs_tier_a_isolation,
                "isolation_override must clear needs_tier_a_isolation"
            );
        }

        assert_eq!(solved.byte_views, mono_bv, "ByteViewPlan parity mismatch");
        // Monolithic populates `identity_free_array_params` & `windowed_chunk_slice_params`
        // (computed partition-locally in ThinLTO Stage 2 via `compute_partition_array_params`).
        let mut expected = mono_heap;
        expected.plan.identity_free_array_params.clear();
        expected.windowed_chunk_slice_params.clear();
        assert_eq!(solved.analysis, expected, "HeapAnalysis parity mismatch");
        solved
    }

    #[test]
    fn wire_round_trip_and_fail_closed_corruption() {
        let def_a = DefinitionId {
            crate_id: 1,
            local_hash: 101,
        };
        let def_b = DefinitionId {
            crate_id: 2,
            local_hash: 202,
        };
        let def_c = DefinitionId {
            crate_id: 3,
            local_hash: 303,
        };
        let non_adt_tuple = NonAdtBoxKey::Tuple(vec![
            NonAdtElemKey::Adt(def_a),
            NonAdtElemKey::Int(false, IntWidth::W8),
            NonAdtElemKey::Int(true, IntWidth::W128),
            NonAdtElemKey::Float(FloatWidth::F64),
            NonAdtElemKey::Bool,
            NonAdtElemKey::Char,
            NonAdtElemKey::Str,
            NonAdtElemKey::Ref,
            NonAdtElemKey::Raw,
            NonAdtElemKey::Array(16),
            NonAdtElemKey::Slice,
            NonAdtElemKey::Tuple(2),
            NonAdtElemKey::Closure(def_b),
            NonAdtElemKey::Coroutine(def_c),
            NonAdtElemKey::CoroutineClosure(def_a),
            NonAdtElemKey::Other,
        ]);
        let mut boxed_set = BoxedSet::default();
        boxed_set.boxed_defs.insert(def_a);
        boxed_set.boxed_non_adt_keys.insert(non_adt_tuple.clone());
        boxed_set
            .boxed_non_adt_keys
            .insert(NonAdtBoxKey::Closure(def_b));
        boxed_set
            .boxed_non_adt_keys
            .insert(NonAdtBoxKey::Coroutine(def_c));
        boxed_set
            .boxed_non_adt_keys
            .insert(NonAdtBoxKey::CoroutineClosure(def_a));
        boxed_set.boxed_non_adt_keys.insert(NonAdtBoxKey::Other);

        let mut acc = BoxScanAcc {
            boxed: boxed_set.clone(),
            copy_one_boxed: boxed_set.clone(),
            tail_adts: BoxedSet {
                all_adts_boxed: true,
                ..BoxedSet::default()
            },
            dyn_unsized: boxed_set.clone(),
            dyn_unsized_zsts: TrackedSet::Specific(BTreeSet::from([
                ZstKey::Unit,
                ZstKey::Adt(def_a),
                ZstKey::Array0,
                ZstKey::Other,
            ])),
            any_dyn_unref: true,
            zst_erased_refs: BTreeMap::from([(ZstKey::Adt(def_b), boxed_set.clone())]),
            zst_ptr_edges: BTreeSet::from([(ZstKey::Unit, ZstKey::Adt(def_a))]),
            observed_zst_ptrs: BTreeSet::from([ZstKey::Array0]),
            zst_field_containers: BTreeMap::from([(ZstKey::Other, boxed_set.clone())]),
            ref_to_raw_zst_ptrs: BTreeSet::from([ZstKey::Unit]),
            field_slot_containers: BTreeMap::from([
                (FieldSlotKey::Int(IntWidth::W32, true), boxed_set.clone()),
                (FieldSlotKey::Float(FloatWidth::F32), BoxedSet::default()),
            ]),
            slot_ptr_edges: BTreeSet::from([(
                FieldSlotKey::Int(IntWidth::W16, false),
                FieldSlotKey::Bool,
            )]),
            slot_to_zst_edges: BTreeSet::from([(FieldSlotKey::Char, ZstKey::Unit)]),
            observed_slot_ptrs: BTreeSet::from([
                FieldSlotKey::Adt(def_a),
                FieldSlotKey::PtrStr,
                FieldSlotKey::PtrSlice,
                FieldSlotKey::PtrDyn,
                FieldSlotKey::PtrOther,
                FieldSlotKey::FnPtr,
                FieldSlotKey::Tuple(3),
                FieldSlotKey::Array(8),
                FieldSlotKey::Other,
            ]),
            ref_to_raw_slot_ptrs: BTreeSet::from([FieldSlotKey::Int(IntWidth::W64, true)]),
            needs_weakmap_box: BTreeSet::from([def_a, def_c]),
            raw_field_projected: boxed_set.clone(),
        };
        assert!(!acc.is_empty());

        let mut pool = StrPoolBuilder::default();
        let s_entry = pool.intern_str("entry_fn");
        let s_helper = pool.intern_str("helper_fn");
        let s_vt_a = pool.intern_str("vtable$A");
        let s_dead_swap = pool.intern_str("dead_swap");
        let s_typed_alloc = pool.intern_str("mires_typed_alloc");
        let s_vec_resize = pool.intern_str("vec_resize");
        let s_drop_vec = pool.intern_str("drop_vec");
        let s_zst_all = pool.intern_str("zst_all_fn");
        let s_vt_send = pool.intern_str("vtable$Send");

        let dep = PartFieldRefCallDep {
            callee: s_helper,
            arg_idx: 2,
            needs_no_ret: true,
        };
        let item_full = ItemHeapFact {
            name: s_entry,
            kind: ItemKind::Fn,
            flags: FLAG_IS_ROOT | FLAG_HAS_FUNC_ENTRY | FLAG_IS_JIR_FUNC | FLAG_HAS_INT_TO_PTR,
            std_op: Some(StandardOperation::TypedAlloc),
            item_refs: vec![s_helper, s_vt_a],
            dead_intrinsic_fallbacks: vec![s_dead_swap],
            bv_direct_refs: vec![s_helper],
            unsize_vtable_queries: vec![(TypeId(7), Some(def_b)), (TypeId(8), None)],
            jir_callees: vec![
                HeapCalleeEdge {
                    callee: s_helper,
                    guard: HeapCalleeGuard::Always,
                },
                HeapCalleeEdge {
                    callee: s_typed_alloc,
                    guard: HeapCalleeGuard::StandardCall(StandardOperation::TypedAlloc),
                },
                HeapCalleeEdge {
                    callee: s_vec_resize,
                    guard: HeapCalleeGuard::VecResizeTa,
                },
                HeapCalleeEdge {
                    callee: s_drop_vec,
                    guard: HeapCalleeGuard::DropMask(DROP_SKIP_NSTR | DROP_SKIP_NVEC),
                },
            ],
            packed_arr_candidates: vec![TypeId(10)],
            packed_arr_disqualified: vec![TypeId(11)],
            box_acc: Some(Box::new(CompactBoxScanAcc::from_box_acc(&acc))),
            field_ref_params: vec![PartFieldRefParamSummary {
                param_idx: 0,
                deps_may_ret: vec![dep],
                deps_no_ret: Some(vec![dep]),
            }],
            addr_free_ref_params: vec![PartAddrFreeParamSummary {
                param_idx: 1,
                deps_may_ret: vec![dep],
                deps_no_ret: None,
                unsize_deps_may_ret: vec![AddrFreeUnsizeDep {
                    concrete: TypeId(7),
                    peeled: TypeId(7),
                    principal: def_b,
                    is_deep: true,
                }],
                unsize_deps_no_ret: None,
            }],
            pending_field_slot_borrows: vec![PartPendingFieldSlotBorrow {
                key: FieldSlotKey::Int(IntWidth::W32, false),
                containers: CompactBoxedSet::from_boxed_set(&boxed_set),
                deps: vec![dep],
            }],
            raw_alloc: Some(Box::new(PartRawAllocSummary {
                direct_return_carrier: Some(RawAllocCarrier::StructField {
                    adt_def: def_a,
                    field_idx: 2,
                }),
                has_locally_initialized_alloc: true,
                call_sites: vec![PartRawAllocCallSite {
                    callee: s_helper,
                    if_direct_ptr: CallSiteHandling::ByteInitialized,
                    if_struct_fields: vec![
                        (
                            def_b,
                            0,
                            CallSiteHandling::Forwards(RawAllocCarrier::DirectPtr),
                        ),
                        (def_c, 1, CallSiteHandling::EscapesUninitialized),
                    ],
                }],
                addr_taken_callees: vec![s_vt_a],
                param0_non_scalar_unscale_size: Some(24),
                catch_unwind_checks: vec![(s_helper, 24)],
            })),
        };
        acc.dyn_unsized_zsts = TrackedSet::All;
        let item_all_zst = ItemHeapFact {
            name: s_zst_all,
            kind: ItemKind::Fn,
            flags: FLAG_HAS_FUNC_ENTRY | FLAG_IS_JIR_FUNC,
            std_op: None,
            item_refs: Vec::new(),
            dead_intrinsic_fallbacks: Vec::new(),
            bv_direct_refs: Vec::new(),
            unsize_vtable_queries: Vec::new(),
            jir_callees: Vec::new(),
            packed_arr_candidates: Vec::new(),
            packed_arr_disqualified: Vec::new(),
            box_acc: Some(Box::new(CompactBoxScanAcc::from_box_acc(&acc))),
            field_ref_params: Vec::new(),
            addr_free_ref_params: Vec::new(),
            pending_field_slot_borrows: Vec::new(),
            raw_alloc: None,
        };

        let facts = PartitionHeapFacts {
            allocator_provider: AllocatorProvider::Default,
            has_native_type_candidate: false,
            str_pool: pool.strs,
            items: vec![item_full, item_all_zst],
            vtables: vec![
                (TypeId(7), Some(def_b), s_vt_a),
                (TypeId(8), None, s_vt_send),
            ],
            referenced_adt_defs: vec![def_a, def_b, def_c],
            referenced_adt_types: vec![TypeId(7), TypeId(8)],
            referenced_non_adt_keys: vec![non_adt_tuple],
            referenced_zst_keys: vec![ZstKey::Unit, ZstKey::Adt(def_a)],
            referenced_arr_vec_types: vec![TypeId(10)],
            ptr_world_items: BTreeMap::new(),
            vec_int_types: BTreeMap::new(),
            rc_retype_types: BTreeMap::new(),
            unowned_vec_consumers: BTreeMap::new(),
            item_vec_tys: BTreeMap::new(),
            item_rc_slice_tys: BTreeMap::new(),
            offset0_only_params: BTreeMap::from([(
                0,
                vec![PartOffset0ParamSummary {
                    param_idx: 0,
                    writes: true,
                    deps: vec![(s_vt_a, 0)],
                }],
            )]),
            std_crate_ids: vec![1, 2],
        };

        let bytes1 = facts.to_wire_bytes();
        let bytes2 = facts.to_wire_bytes();
        assert_eq!(bytes1, bytes2, "serialization must be deterministic");
        assert_eq!(PartitionHeapFacts::from_wire_bytes(&bytes1), Some(facts));

        // Fail-closed corruption checks.
        assert_eq!(PartitionHeapFacts::from_wire_bytes(&[]), None);
        assert_eq!(
            PartitionHeapFacts::from_wire_bytes(&bytes1[..bytes1.len() / 2]),
            None
        );
        let mut trailing = bytes1.clone();
        trailing.push(0xAA);
        assert_eq!(PartitionHeapFacts::from_wire_bytes(&trailing), None);

        // Wrong schema version.
        let mut wrong_schema = bytes1;
        wrong_schema[0] = (PARTITION_HEAP_FACTS_SCHEMA + 1) as u8;
        assert_eq!(PartitionHeapFacts::from_wire_bytes(&wrong_schema), None);

        // Corrupt unknown flag bit / invalid DropMask / out-of-bounds pool index.
        let bad_flag_wire: WirePartitionHeapFacts = (
            PARTITION_HEAP_FACTS_SCHEMA,
            AllocatorProvider::Default,
            false,
            (vec![JsName::from("x")], Vec::new(), Vec::new()),
            vec![(
                (
                    0,
                    ItemKind::Fn,
                    !ALL_VALID_FLAGS,
                    None,
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                ),
                (
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    None,
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    None,
                ),
            )],
            Vec::new(),
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()),
            Vec::new(),
        );
        let bad_flag_bytes = postcard::to_allocvec(&bad_flag_wire).unwrap();
        assert_eq!(PartitionHeapFacts::from_wire_bytes(&bad_flag_bytes), None);

        let bad_drop_wire: WirePartitionHeapFacts = (
            PARTITION_HEAP_FACTS_SCHEMA,
            AllocatorProvider::Default,
            false,
            (vec![JsName::from("x")], Vec::new(), Vec::new()),
            vec![(
                (
                    0,
                    ItemKind::Fn,
                    0,
                    None,
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                ),
                (
                    vec![(0, 3, None, 0x08)],
                    Vec::new(),
                    Vec::new(),
                    None,
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    None,
                ),
            )],
            Vec::new(),
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()),
            Vec::new(),
        );
        let bad_drop_bytes = postcard::to_allocvec(&bad_drop_wire).unwrap();
        assert_eq!(PartitionHeapFacts::from_wire_bytes(&bad_drop_bytes), None);

        let oob_pool_wire: WirePartitionHeapFacts = (
            PARTITION_HEAP_FACTS_SCHEMA,
            AllocatorProvider::Default,
            false,
            (Vec::new(), Vec::new(), Vec::new()),
            vec![(
                (
                    99,
                    ItemKind::Fn,
                    0,
                    None,
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                ),
                (
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    None,
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    None,
                ),
            )],
            Vec::new(),
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()),
            Vec::new(),
        );
        let oob_pool_bytes = postcard::to_allocvec(&oob_pool_wire).unwrap();
        assert_eq!(PartitionHeapFacts::from_wire_bytes(&oob_pool_bytes), None);

        let bad_raw_alloc_wire: WirePartitionHeapFacts = (
            PARTITION_HEAP_FACTS_SCHEMA,
            AllocatorProvider::Default,
            false,
            (vec![JsName::from("x")], Vec::new(), Vec::new()),
            vec![(
                (
                    0,
                    ItemKind::Fn,
                    0,
                    None,
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                ),
                (
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    None,
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Some((
                        Some((9, 0, 0)),
                        false,
                        Vec::new(),
                        Vec::new(),
                        None,
                        Vec::new(),
                    )),
                ),
            )],
            Vec::new(),
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()),
            Vec::new(),
        );
        let bad_raw_alloc_bytes = postcard::to_allocvec(&bad_raw_alloc_wire).unwrap();
        assert_eq!(
            PartitionHeapFacts::from_wire_bytes(&bad_raw_alloc_bytes),
            None
        );
    }

    #[test]
    fn parity_clean_tier_a_multi_partition_without_sibling_decoding() {
        let mut interns = Interns::new();
        let unit_ty = TypeId(1);
        let u8_ty = TypeId(2);
        let str_def = DefinitionId {
            crate_id: 2,
            local_hash: 10,
        };
        let vec_def = DefinitionId {
            crate_id: 2,
            local_hash: 11,
        };
        let str_ty = TypeId(3);
        let vec_ty = TypeId(4);
        let p_u8_ty = TypeId(5);
        let s_str = interns.intern_str("String");
        let s_vec = interns.intern_str("Vec");
        let f_vec = interns.intern_str("vec");
        let f_buf = interns.intern_str("buf");
        let hook_alloc = interns.intern_str("alloc$alloc$mires_typed_alloc");
        let hook_str = interns.intern_str("alloc$string$mires_str_new");
        let hook_vec = interns.intern_str("alloc$vec$mires_vec_new");
        let rc_alloc = interns.intern_str("alloc$rc$Rc$alloc_slice");
        let raw_alloc = interns.intern_str("__rustc$__rust_alloc");

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
            false,
        ));
        interns.types.insert(mk_struct_desc(
            3,
            str_def,
            s_str,
            vec![FieldDescriptor {
                key: FieldKey::Name(f_vec),
                ty: vec_ty,
                offset: 0,
            }],
            12,
            AdtMeta {
                candidate: RepresentationCandidate::String,
                ..AdtMeta::default()
            },
        ));
        interns.types.insert(mk_struct_desc(
            4,
            vec_def,
            s_vec,
            vec![FieldDescriptor {
                key: FieldKey::Name(f_buf),
                ty: u8_ty,
                offset: 0,
            }],
            12,
            AdtMeta {
                candidate: RepresentationCandidate::Vec,
                allocator: AllocatorIdentity::Global,
                ..AdtMeta::default()
            },
        ));
        interns
            .types
            .insert(mk_ptr_desc(5, u8_ty, true, true, PointerForm::Slot));
        let interns = Arc::new(interns);

        // Partition 0: entry calls intercepted typed-heap, native-String, and native-Vec hooks.
        let mk_direct_call = |link: StrId, sem: CallSemantic| Op {
            result: None,
            origin: NO_ORIGIN,
            kind: OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 2,
                            local_hash: 1,
                        },
                        instantiation: 0,
                    },
                    link_name: link,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: sem,
            },
        };
        let entry_clean_func = mk_func(
            1,
            Vec::new(),
            Vec::new(),
            unit_ty,
            vec![
                mk_direct_call(
                    hook_alloc,
                    CallSemantic::Standard(StandardOperation::TypedAlloc),
                ),
                mk_direct_call(
                    hook_str,
                    CallSemantic::Standard(StandardOperation::NativeStrNew),
                ),
                mk_direct_call(
                    hook_vec,
                    CallSemantic::Standard(StandardOperation::NativeVecNew),
                ),
            ],
            Vec::new(),
            RTerm::Return(None),
        );
        let entry_with_rc_func = mk_func(
            1,
            Vec::new(),
            Vec::new(),
            unit_ty,
            vec![
                mk_direct_call(
                    hook_alloc,
                    CallSemantic::Standard(StandardOperation::TypedAlloc),
                ),
                mk_direct_call(
                    hook_str,
                    CallSemantic::Standard(StandardOperation::NativeStrNew),
                ),
                mk_direct_call(
                    hook_vec,
                    CallSemantic::Standard(StandardOperation::NativeVecNew),
                ),
                mk_direct_call(rc_alloc, CallSemantic::Ordinary),
            ],
            Vec::new(),
            RTerm::Return(None),
        );
        // Partition 1: `alloc::rc` calls raw `__rust_alloc` -> `*mut u8` (RC-only -> non_rc stays
        // false, while `raw_alloc_reachable` becomes true!).
        let rc_func = mk_func(
            2,
            Vec::new(),
            Vec::new(),
            unit_ty,
            vec![Op {
                result: Some(ValueId(0)),
                origin: NO_ORIGIN,
                kind: OpKind::Call {
                    callee: RCallee::Foreign {
                        definition: DefinitionId {
                            crate_id: 2,
                            local_hash: 99,
                        },
                        symbol: raw_alloc,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            }],
            vec![ValueDef {
                ty: p_u8_ty,
                origin: NO_ORIGIN,
                carrier: Carrier::Baseline,
            }],
            RTerm::Return(None),
        );
        // Partition 2: fallback bodies for intercepted hooks (dead under Tier A; if wrongly
        // followed, they would poison `non_rc_raw_alloc`, `string_internally_accessed`, and
        // `vec_internally_accessed`!).
        let hook_alloc_func = rc_func.clone();
        let hook_str_func = mk_func(
            4,
            vec![ValueId(0)],
            vec![str_ty],
            unit_ty,
            vec![Op {
                result: Some(ValueId(1)),
                origin: NO_ORIGIN,
                kind: OpKind::Field {
                    base: ValueId(0),
                    variant: None,
                    field: 0,
                },
            }],
            vec![
                ValueDef {
                    ty: str_ty,
                    origin: NO_ORIGIN,
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: vec_ty,
                    origin: NO_ORIGIN,
                    carrier: Carrier::Baseline,
                },
            ],
            RTerm::Return(None),
        );
        let hook_vec_func = mk_func(
            5,
            vec![ValueId(0)],
            vec![vec_ty],
            unit_ty,
            vec![Op {
                result: Some(ValueId(1)),
                origin: NO_ORIGIN,
                kind: OpKind::Field {
                    base: ValueId(0),
                    variant: None,
                    field: 0,
                },
            }],
            vec![
                ValueDef {
                    ty: vec_ty,
                    origin: NO_ORIGIN,
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: u8_ty,
                    origin: NO_ORIGIN,
                    carrier: Carrier::Baseline,
                },
            ],
            RTerm::Return(None),
        );

        let mut table = BTreeMap::new();
        table.insert(
            JsName::from("entry"),
            mk_fn_item(
                "entry",
                "app",
                "app::entry",
                true,
                AllocatorProvider::Default,
                interns.clone(),
                BodySemantic::Ordinary,
                &[
                    "alloc$alloc$mires_typed_alloc",
                    "alloc$string$mires_str_new",
                    "alloc$vec$mires_vec_new",
                ],
                10,
                1,
            ),
        );
        table.insert(
            JsName::from("alloc$rc$Rc$alloc_slice"),
            mk_fn_item(
                "alloc$rc$Rc$alloc_slice",
                "alloc",
                "alloc::rc::Rc::alloc_slice",
                false,
                AllocatorProvider::Default,
                interns.clone(),
                BodySemantic::Ordinary,
                &["__rustc$__rust_alloc"],
                2,
                2,
            ),
        );
        table.insert(
            JsName::from("alloc$alloc$mires_typed_alloc"),
            mk_fn_item(
                "alloc$alloc$mires_typed_alloc",
                "alloc",
                "alloc::alloc::mires_typed_alloc",
                false,
                AllocatorProvider::Default,
                interns.clone(),
                BodySemantic::Standard(StandardOperation::TypedAlloc),
                &["__rustc$__rust_alloc"],
                2,
                3,
            ),
        );
        table.insert(
            JsName::from("alloc$string$mires_str_new"),
            mk_fn_item(
                "alloc$string$mires_str_new",
                "alloc",
                "alloc::string::mires_str_new",
                false,
                AllocatorProvider::Default,
                interns.clone(),
                BodySemantic::Standard(StandardOperation::NativeStrNew),
                &[],
                2,
                4,
            ),
        );
        table.insert(
            JsName::from("alloc$vec$mires_vec_new"),
            mk_fn_item(
                "alloc$vec$mires_vec_new",
                "alloc",
                "alloc::vec::mires_vec_new",
                false,
                AllocatorProvider::Default,
                interns,
                BodySemantic::Standard(StandardOperation::NativeVecNew),
                &[],
                2,
                5,
            ),
        );
        table.insert(
            JsName::from("__rustc$__rust_alloc"),
            mk_alloc_item("__rustc$__rust_alloc", AllocatorProvider::Default),
        );

        let mut funcs = BTreeMap::new();
        funcs.insert(JsName::from("entry"), Ok(entry_clean_func));
        funcs.insert(JsName::from("alloc$rc$Rc$alloc_slice"), Ok(rc_func));
        funcs.insert(
            JsName::from("alloc$alloc$mires_typed_alloc"),
            Ok(hook_alloc_func),
        );
        funcs.insert(
            JsName::from("alloc$string$mires_str_new"),
            Ok(hook_str_func),
        );
        funcs.insert(JsName::from("alloc$vec$mires_vec_new"), Ok(hook_vec_func));

        let partitions = vec![
            vec![JsName::from("entry")],
            vec![JsName::from("alloc$rc$Rc$alloc_slice")],
            vec![
                JsName::from("alloc$alloc$mires_typed_alloc"),
                JsName::from("alloc$string$mires_str_new"),
                JsName::from("alloc$vec$mires_vec_new"),
                JsName::from("__rustc$__rust_alloc"),
            ],
        ];
        // Variant 1: Pure Tier-A (all hooks intercepted, no raw alloc reachable -> plain_box_only).
        let solved = assert_full_parity(
            &table,
            &funcs,
            &partitions,
            &speed_opts(),
            false,
            false,
            None,
            true,
        );
        assert_eq!(solved.byte_views, ByteViewPlan::ProxyFreeElideScalar);
        assert_eq!(solved.analysis.typed_heap_mode, TypedHeapMode::Unregistered);
        assert!(solved.analysis.plan.typed_heap_enabled);
        assert!(solved.analysis.plan.native_vec_enabled);
        assert!(solved.analysis.plan.native_string_enabled);
        assert!(!solved.analysis.plan.raw_alloc_reachable);
        assert!(!solved.analysis.plan.non_rc_raw_alloc_reachable);
        assert!(solved.analysis.plain_box_only);
        assert!(!solved.analysis.plan.any_boxed);
        assert!(solved.analysis.plan.boxed_defs.is_empty());
        assert!(!solved.needs_tier_a_isolation);

        // Variant 2: RC-only raw alloc (`alloc::rc` calls `__rust_alloc`) keeps `Unregistered` and
        // `non_rc_raw_alloc_reachable = false` without needing Tier-A isolation.
        table
            .get_mut(&JsName::from("entry"))
            .unwrap()
            .refs
            .insert(JsName::from("alloc$rc$Rc$alloc_slice"));
        funcs.insert(JsName::from("entry"), Ok(entry_with_rc_func));
        let solved_rc = assert_full_parity(
            &table,
            &funcs,
            &partitions,
            &speed_opts(),
            false,
            false,
            None,
            true,
        );
        assert_eq!(solved_rc.byte_views, ByteViewPlan::ProxyFreeElideScalar);
        assert_eq!(
            solved_rc.analysis.typed_heap_mode,
            TypedHeapMode::Unregistered
        );
        assert!(solved_rc.analysis.plan.typed_heap_enabled);
        assert!(solved_rc.analysis.plan.native_vec_enabled);
        assert!(solved_rc.analysis.plan.native_string_enabled);
        assert!(solved_rc.analysis.plan.raw_alloc_reachable);
        assert!(!solved_rc.analysis.plan.non_rc_raw_alloc_reachable);
        assert!(!solved_rc.analysis.plain_box_only);
        assert!(!solved_rc.needs_tier_a_isolation);
    }

    #[test]
    fn parity_specific_boxed_adts_cross_partition_field_ref_and_narrow_slice_hash() {
        let mut interns = Interns::new();
        let unit_ty = TypeId(1);
        let i32_ty = TypeId(2);
        let usize_ty = TypeId(3);
        let adt_a_ty = TypeId(4);
        let adt_b_ty = TypeId(5);
        let adt_c_ty = TypeId(6);
        let ref_a_ty = TypeId(7);
        let raw_a_ty = TypeId(8);
        let ref_b_ty = TypeId(9);
        let ref_c_ty = TypeId(10);
        let ref_i32_ty = TypeId(11);
        let raw_i32_ty = TypeId(12);
        let bool_ty = TypeId(13);

        let def_a = DefinitionId {
            crate_id: 10,
            local_hash: 100,
        };
        let def_b = DefinitionId {
            crate_id: 10,
            local_hash: 101,
        };
        let def_c = DefinitionId {
            crate_id: 11,
            local_hash: 102,
        };
        let s_a = interns.intern_str("AdtA");
        let s_b = interns.intern_str("AdtB");
        let s_c = interns.intern_str("AdtC");
        let f_x = interns.intern_str("x");
        let f_y = interns.intern_str("y");
        let safe_reader_sym = interns.intern_str("safe_read_i32");
        let part1_entry_sym = interns.intern_str("part1_observe");

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            3,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(13, TypeKind::Bool, 1, false));
        for (tid, def, sname) in [(4, def_a, s_a), (5, def_b, s_b), (6, def_c, s_c)] {
            interns.types.insert(mk_struct_desc(
                tid,
                def,
                sname,
                vec![
                    FieldDescriptor {
                        key: FieldKey::Name(f_x),
                        ty: i32_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(f_y),
                        ty: i32_ty,
                        offset: 4,
                    },
                ],
                8,
                AdtMeta::default(),
            ));
        }
        interns
            .types
            .insert(mk_ptr_desc(7, adt_a_ty, false, false, PointerForm::Thin));
        interns
            .types
            .insert(mk_ptr_desc(8, adt_a_ty, true, false, PointerForm::Slot));
        interns
            .types
            .insert(mk_ptr_desc(9, adt_b_ty, false, false, PointerForm::Thin));
        interns
            .types
            .insert(mk_ptr_desc(10, adt_c_ty, false, false, PointerForm::Thin));
        interns
            .types
            .insert(mk_ptr_desc(11, i32_ty, false, false, PointerForm::Slot));
        interns
            .types
            .insert(mk_ptr_desc(12, i32_ty, true, false, PointerForm::Slot));

        // Build two distinct Interns so Partition 1 does NOT reference `def_a` (for cache-slice test).
        let mut interns_p0 = interns.clone();
        interns_p0.types = interns.types.clone();
        let mut interns_p1 = Interns::new();
        let _ = interns_p1.intern_str("AdtC");
        let f_x_p1 = interns_p1.intern_str("x");
        let f_y_p1 = interns_p1.intern_str("y");
        let s_c_p1 = interns_p1.intern_str("AdtC");
        interns_p1
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
        interns_p1.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        interns_p1
            .types
            .insert(mk_desc(13, TypeKind::Bool, 1, false));
        interns_p1.types.insert(mk_struct_desc(
            6,
            def_c,
            s_c_p1,
            vec![
                FieldDescriptor {
                    key: FieldKey::Name(f_x_p1),
                    ty: i32_ty,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Name(f_y_p1),
                    ty: i32_ty,
                    offset: 4,
                },
            ],
            8,
            AdtMeta::default(),
        ));
        interns_p1
            .types
            .insert(mk_ptr_desc(10, adt_c_ty, false, false, PointerForm::Thin));
        interns_p1
            .types
            .insert(mk_ptr_desc(11, i32_ty, false, false, PointerForm::Slot));
        interns_p1
            .types
            .insert(mk_ptr_desc(12, i32_ty, true, false, PointerForm::Slot));

        let interns_p0 = Arc::new(interns_p0);
        let interns_p1 = Arc::new(interns_p1);

        // Partition 0 (`entry`):
        // 1. Casts `&AdtA -> *const AdtA -> usize` (exposes address => `def_a` boxed).
        // 2. Borrows `&(*b).x` (`&i32`) and passes it to cross-partition `safe_read_i32(&i32) -> i32`.
        //    Because `safe_read_i32` only derefs its `&i32` param and returns `i32` (not the ref),
        //    `def_b` must NOT become boxed even though Partition 1 observes `*const i32` ordering!
        // 3. Calls `part1_observe(&AdtC)`.
        let entry_func = mk_func(
            1,
            vec![ValueId(0), ValueId(1), ValueId(2)],
            vec![ref_a_ty, ref_b_ty, ref_c_ty],
            unit_ty,
            vec![
                Op {
                    result: Some(ValueId(3)),
                    origin: NO_ORIGIN,
                    kind: OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: ref_a_ty,
                        to: raw_a_ty,
                    },
                },
                Op {
                    result: Some(ValueId(4)),
                    origin: NO_ORIGIN,
                    kind: OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ValueId(3),
                        from: raw_a_ty,
                        to: usize_ty,
                    },
                },
                Op {
                    result: Some(ValueId(5)),
                    origin: NO_ORIGIN,
                    kind: OpKind::BorrowView {
                        root: Root::Value(ValueId(1)),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: i32_ty,
                            },
                        ],
                        mutable: false,
                    },
                },
                Op {
                    result: Some(ValueId(6)),
                    origin: NO_ORIGIN,
                    kind: OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 11,
                                    local_hash: 2,
                                },
                                instantiation: 0,
                            },
                            link_name: safe_reader_sym,
                        },
                        args: vec![ValueId(5)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                },
                Op {
                    result: None,
                    origin: NO_ORIGIN,
                    kind: OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 11,
                                    local_hash: 3,
                                },
                                instantiation: 0,
                            },
                            link_name: part1_entry_sym,
                        },
                        args: vec![ValueId(2)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                },
            ],
            vec![
                ValueDef {
                    ty: ref_a_ty,
                    origin: NO_ORIGIN,
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: ref_b_ty,
                    origin: NO_ORIGIN,
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: ref_c_ty,
                    origin: NO_ORIGIN,
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: raw_a_ty,
                    origin: NO_ORIGIN,
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: usize_ty,
                    origin: NO_ORIGIN,
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: ref_i32_ty,
                    origin: NO_ORIGIN,
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: i32_ty,
                    origin: NO_ORIGIN,
                    carrier: Carrier::Baseline,
                },
            ],
            RTerm::Return(None),
        );

        // Partition 1 (`safe_read_i32`): only derefs `&i32` and returns `i32`.
        let safe_read_func = mk_func(
            2,
            vec![ValueId(0)],
            vec![ref_i32_ty],
            i32_ty,
            vec![Op {
                result: Some(ValueId(1)),
                origin: NO_ORIGIN,
                kind: OpKind::Deref(ValueId(0)),
            }],
            vec![
                ValueDef {
                    ty: ref_i32_ty,
                    origin: NO_ORIGIN,
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: i32_ty,
                    origin: NO_ORIGIN,
                    carrier: Carrier::Baseline,
                },
            ],
            RTerm::Return(Some(ValueId(1))),
        );

        // Partition 1 (`part1_observe`): takes `&raw const (*c).x` and compares `<` (observing
        // `FieldSlotKey::Int(W32, true)` -> marks `def_c` boxed, NOT `def_b`!).
        let part1_observe_func = mk_func(
            3,
            vec![ValueId(0)],
            vec![ref_c_ty],
            bool_ty,
            vec![
                Op {
                    result: Some(ValueId(1)),
                    origin: NO_ORIGIN,
                    kind: OpKind::RawView {
                        root: Root::Value(ValueId(0)),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: i32_ty,
                            },
                        ],
                        mutable: false,
                    },
                },
                Op {
                    result: Some(ValueId(2)),
                    origin: NO_ORIGIN,
                    kind: OpKind::Binary {
                        op: BinaryOp::Lt,
                        l: ValueId(1),
                        r: ValueId(1),
                        ty: raw_i32_ty,
                    },
                },
            ],
            vec![
                ValueDef {
                    ty: ref_c_ty,
                    origin: NO_ORIGIN,
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: raw_i32_ty,
                    origin: NO_ORIGIN,
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: bool_ty,
                    origin: NO_ORIGIN,
                    carrier: Carrier::Baseline,
                },
            ],
            RTerm::Return(Some(ValueId(2))),
        );

        let mut table = BTreeMap::new();
        table.insert(
            JsName::from("entry"),
            mk_fn_item(
                "entry",
                "crate_a",
                "crate_a::entry",
                true,
                AllocatorProvider::Default,
                interns_p0,
                BodySemantic::Ordinary,
                &["safe_read_i32", "part1_observe"],
                10,
                1,
            ),
        );
        table.insert(
            JsName::from("safe_read_i32"),
            mk_fn_item(
                "safe_read_i32",
                "crate_b",
                "crate_b::safe_read_i32",
                false,
                AllocatorProvider::Default,
                interns_p1.clone(),
                BodySemantic::Ordinary,
                &[],
                11,
                2,
            ),
        );
        table.insert(
            JsName::from("part1_observe"),
            mk_fn_item(
                "part1_observe",
                "crate_b",
                "crate_b::part1_observe",
                false,
                AllocatorProvider::Default,
                interns_p1,
                BodySemantic::Ordinary,
                &[],
                11,
                3,
            ),
        );

        let mut funcs = BTreeMap::new();
        funcs.insert(JsName::from("entry"), Ok(entry_func));
        funcs.insert(JsName::from("safe_read_i32"), Ok(safe_read_func));
        funcs.insert(JsName::from("part1_observe"), Ok(part1_observe_func));

        let partitions = vec![
            vec![JsName::from("entry")],
            vec![JsName::from("safe_read_i32"), JsName::from("part1_observe")],
        ];
        let solved = assert_full_parity(
            &table,
            &funcs,
            &partitions,
            &speed_opts(),
            false,
            false,
            None,
            true,
        );
        assert!(!solved.analysis.plan.all_adts_boxed);
        assert!(solved.analysis.plan.any_boxed);
        assert!(solved.analysis.plan.boxed_defs.contains(&def_a));
        assert!(solved.analysis.plan.boxed_defs.contains(&def_c));
        assert!(
            !solved.analysis.plan.boxed_defs.contains(&def_b),
            "cross-partition safe_read_i32 must keep AdtB out of boxed_defs: {:?}",
            solved.analysis.plan.boxed_defs
        );

        // Narrow Stage 2 cache-slice hashing isolation check:
        // Mutating an ADT in `boxed_defs` that Partition 1 does NOT reference (`def_a` or `def_x`)
        // must NOT change Partition 1's slice hash, while mutating `def_c` MUST change it.
        let std_crate_ids = collect_std_crate_ids(&table);
        let pfacts = scan_partitions_isolated(&table, &funcs, &partitions, &std_crate_ids, None);
        let p1_facts = &pfacts[1];
        let hash_of = |plan: &HeapPlan| {
            let mut h = Hasher128::new();
            hash_partition_heap_slice(
                &mut h,
                p1_facts,
                plan,
                solved.byte_views,
                solved.analysis.plain_box_only,
                solved.analysis.has_int_to_ptr,
            );
            h.finish()
        };
        let base_hash = hash_of(&solved.analysis.plan);

        let mut with_unrelated = solved.analysis.plan.clone();
        with_unrelated.boxed_defs.insert(DefinitionId {
            crate_id: 999,
            local_hash: 42,
        });
        assert_eq!(
            hash_of(&with_unrelated),
            base_hash,
            "adding an unrelated boxed ADT in crate A must not invalidate crate B's slice key"
        );

        let mut without_def_c = solved.analysis.plan.clone();
        without_def_c.boxed_defs.remove(&def_c);
        assert_ne!(
            hash_of(&without_def_c),
            base_hash,
            "changing a boxed ADT referenced by crate B must invalidate crate B's slice key"
        );
    }

    #[test]
    fn parity_fat_str_decoupled_native_string() {
        let mut interns = Interns::new();
        let unit_ty = TypeId(1);
        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
        let interns = Arc::new(interns);

        let mut table = BTreeMap::new();
        table.insert(
            JsName::from("entry"),
            mk_fn_item(
                "entry",
                "app",
                "app::entry",
                true,
                AllocatorProvider::Default,
                interns,
                BodySemantic::Ordinary,
                &[],
                10,
                1,
            ),
        );
        let mut funcs = BTreeMap::new();
        funcs.insert(
            JsName::from("entry"),
            Ok(mk_func(
                1,
                Vec::new(),
                Vec::new(),
                unit_ty,
                Vec::new(),
                Vec::new(),
                RTerm::Return(None),
            )),
        );
        let partitions = vec![vec![JsName::from("entry")]];

        let decoupled = assert_full_parity(
            &table,
            &funcs,
            &partitions,
            &speed_opts(),
            true,
            false,
            None,
            true,
        );
        assert!(decoupled.analysis.plan.fat_str);
        assert!(
            decoupled.analysis.plan.native_string_enabled,
            "fat_str=true with string_provenance_observed=false must keep native_string_enabled=true"
        );

        let observed = assert_full_parity(
            &table,
            &funcs,
            &partitions,
            &speed_opts(),
            true,
            true,
            None,
            true,
        );
        assert!(observed.analysis.plan.fat_str);
        assert!(
            !observed.analysis.plan.native_string_enabled,
            "fat_str=true with string_provenance_observed=true must disable native_string_enabled"
        );
    }

    #[test]
    fn parity_non_rc_raw_alloc_blk_registered_vs_off() {
        let mut interns = Interns::new();
        let unit_ty = TypeId(1);
        let u8_ty = TypeId(2);
        let u32_ty = TypeId(3);
        let s_wide = interns.intern_str("Wide");
        let f0 = interns.intern_str("a");
        let wide_ty = TypeId(4);
        let p_wide_ty = TypeId(5);
        let p_u8_ty = TypeId(6);
        let raw_alloc_sym = interns.intern_str("__rustc$__rust_alloc");
        let raw_dealloc_sym = interns.intern_str("__rustc$__rust_dealloc");
        let helper_sym = interns.intern_str("part1_helper");

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
            false,
        ));
        interns.types.insert(mk_desc(
            3,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        interns.types.insert(mk_struct_desc(
            4,
            DefinitionId {
                crate_id: 10,
                local_hash: 50,
            },
            s_wide,
            vec![FieldDescriptor {
                key: FieldKey::Name(f0),
                ty: u32_ty,
                offset: 0,
            }],
            4,
            AdtMeta::default(),
        ));
        interns
            .types
            .insert(mk_ptr_desc(5, wide_ty, true, true, PointerForm::Slot));
        interns
            .types
            .insert(mk_ptr_desc(6, u8_ty, true, true, PointerForm::Slot));
        let interns = Arc::new(interns);

        // Entry passing an unknown-provenance parameter pointer to `__rust_dealloc`:
        // unisolated non-RC raw dealloc (fails `verify_tier_a_isolation` cleanly!).
        let entry_dealloc_param = mk_func(
            1,
            vec![ValueId(0), ValueId(1)],
            vec![p_wide_ty, p_u8_ty],
            p_u8_ty,
            vec![
                Op {
                    result: None,
                    origin: NO_ORIGIN,
                    kind: OpKind::Call {
                        callee: RCallee::Foreign {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 98,
                            },
                            symbol: raw_dealloc_sym,
                        },
                        args: vec![ValueId(1)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                },
                Op {
                    result: Some(ValueId(2)),
                    origin: NO_ORIGIN,
                    kind: OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 11,
                                    local_hash: 2,
                                },
                                instantiation: 0,
                            },
                            link_name: helper_sym,
                        },
                        args: vec![ValueId(0)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                },
            ],
            vec![
                ValueDef {
                    ty: p_wide_ty,
                    origin: NO_ORIGIN,
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: p_u8_ty,
                    origin: NO_ORIGIN,
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: p_u8_ty,
                    origin: NO_ORIGIN,
                    carrier: Carrier::Baseline,
                },
            ],
            RTerm::Return(Some(ValueId(2))),
        );
        // Entry whose raw alloc is completely isolated (`__rust_alloc() -> p`, `__rust_dealloc(p)`):
        // conservative solve without isolation fails closed to `BlkRegistered` with
        // `needs_tier_a_isolation = true`, while exact isolation upgrades to `Unregistered`.
        let entry_isolated_alloc = mk_func(
            1,
            vec![ValueId(0)],
            vec![p_wide_ty],
            p_u8_ty,
            vec![
                Op {
                    result: Some(ValueId(1)),
                    origin: NO_ORIGIN,
                    kind: OpKind::Call {
                        callee: RCallee::Foreign {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 99,
                            },
                            symbol: raw_alloc_sym,
                        },
                        args: Vec::new(),
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                },
                Op {
                    result: None,
                    origin: NO_ORIGIN,
                    kind: OpKind::Call {
                        callee: RCallee::Foreign {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 98,
                            },
                            symbol: raw_dealloc_sym,
                        },
                        args: vec![ValueId(1)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                },
                Op {
                    result: Some(ValueId(2)),
                    origin: NO_ORIGIN,
                    kind: OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 11,
                                    local_hash: 2,
                                },
                                instantiation: 0,
                            },
                            link_name: helper_sym,
                        },
                        args: vec![ValueId(0)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                },
            ],
            vec![
                ValueDef {
                    ty: p_wide_ty,
                    origin: NO_ORIGIN,
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: p_u8_ty,
                    origin: NO_ORIGIN,
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: p_u8_ty,
                    origin: NO_ORIGIN,
                    carrier: Carrier::Baseline,
                },
            ],
            RTerm::Return(Some(ValueId(2))),
        );
        let clean_helper = mk_func(
            2,
            vec![ValueId(0)],
            vec![p_wide_ty],
            p_u8_ty,
            Vec::new(),
            vec![ValueDef {
                ty: p_wide_ty,
                origin: NO_ORIGIN,
                carrier: Carrier::Baseline,
            }],
            RTerm::Return(None),
        );
        // Case B helper: non-scalar `*mut Wide -> *mut u8` escaping to return -> `RawByteDerefs`
        // + non-RC raw alloc -> `TypedHeapMode::Off`!
        let dirty_helper = mk_func(
            2,
            vec![ValueId(0)],
            vec![p_wide_ty],
            p_u8_ty,
            vec![Op {
                result: Some(ValueId(1)),
                origin: NO_ORIGIN,
                kind: OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(0),
                    from: p_wide_ty,
                    to: p_u8_ty,
                },
            }],
            vec![
                ValueDef {
                    ty: p_wide_ty,
                    origin: NO_ORIGIN,
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: p_u8_ty,
                    origin: NO_ORIGIN,
                    carrier: Carrier::Baseline,
                },
            ],
            RTerm::Return(Some(ValueId(1))),
        );

        let mut table = BTreeMap::new();
        table.insert(
            JsName::from("entry"),
            mk_fn_item(
                "entry",
                "app",
                "app::entry",
                true,
                AllocatorProvider::Default,
                interns.clone(),
                BodySemantic::Ordinary,
                &[
                    "__rustc$__rust_alloc",
                    "__rustc$__rust_dealloc",
                    "part1_helper",
                ],
                10,
                1,
            ),
        );
        table.insert(
            JsName::from("part1_helper"),
            mk_fn_item(
                "part1_helper",
                "lib_b",
                "lib_b::part1_helper",
                false,
                AllocatorProvider::Default,
                interns,
                BodySemantic::Ordinary,
                &[],
                11,
                2,
            ),
        );
        table.insert(
            JsName::from("__rustc$__rust_alloc"),
            mk_alloc_item("__rustc$__rust_alloc", AllocatorProvider::Default),
        );
        table.insert(
            JsName::from("__rustc$__rust_dealloc"),
            mk_alloc_item("__rustc$__rust_dealloc", AllocatorProvider::Default),
        );
        let partitions = vec![
            vec![JsName::from("entry")],
            vec![
                JsName::from("part1_helper"),
                JsName::from("__rustc$__rust_alloc"),
                JsName::from("__rustc$__rust_dealloc"),
            ],
        ];

        // Case A: Unisolated non-RC raw dealloc + clean byte views -> Stage 1 requests exact
        // Tier-A isolation (no Catch-22 bailout on `!raw_byte_derefs`), and exact isolation still
        // fails closed to `BlkRegistered` for an unisolated raw dealloc parameter.
        let mut funcs_clean = BTreeMap::new();
        funcs_clean.insert(JsName::from("entry"), Ok(entry_dealloc_param.clone()));
        funcs_clean.insert(JsName::from("part1_helper"), Ok(clean_helper));
        let solved_blk = assert_full_parity(
            &table,
            &funcs_clean,
            &partitions,
            &speed_opts(),
            false,
            false,
            None,
            false,
        );
        assert!(solved_blk.needs_tier_a_isolation);
        assert!(solved_blk.raw_alloc_non_rc_pre_iso);
        assert_eq!(solved_blk.byte_views, ByteViewPlan::ProxyFreeElideScalar);
        assert_eq!(
            solved_blk.analysis.typed_heap_mode,
            TypedHeapMode::BlkRegistered
        );
        assert!(!solved_blk.analysis.plan.typed_heap_enabled);
        assert!(!solved_blk.analysis.plan.native_vec_enabled);
        assert!(solved_blk.analysis.plan.native_string_enabled);

        // Case B: Unisolated non-RC raw dealloc + `RawByteDerefs` -> `TypedHeapMode::Off` (both
        // conservative and exact parity with monolithic).
        let mut funcs_dirty = BTreeMap::new();
        funcs_dirty.insert(JsName::from("entry"), Ok(entry_dealloc_param));
        funcs_dirty.insert(JsName::from("part1_helper"), Ok(dirty_helper.clone()));
        let solved_off = assert_full_parity(
            &table,
            &funcs_dirty,
            &partitions,
            &speed_opts(),
            false,
            false,
            None,
            true,
        );
        assert_eq!(solved_off.byte_views, ByteViewPlan::RawByteDerefs);
        assert_eq!(solved_off.analysis.typed_heap_mode, TypedHeapMode::Off);
        assert!(!solved_off.analysis.plan.typed_heap_enabled);
        assert!(!solved_off.analysis.plan.native_vec_enabled);
        assert!(solved_off.analysis.plan.native_string_enabled);

        // Case C: Isolated non-RC raw alloc+dealloc with `RawByteDerefs` -> conservative `None`
        // fails closed to `Off` with `needs_tier_a_isolation = true`, while exact isolation proves
        // `(false, false)` and upgrades to `Unregistered` matching monolithic 100%.
        let mut funcs_iso = BTreeMap::new();
        funcs_iso.insert(JsName::from("entry"), Ok(entry_isolated_alloc));
        funcs_iso.insert(JsName::from("part1_helper"), Ok(dirty_helper));
        let std_crate_ids = collect_std_crate_ids(&table);
        let pfacts =
            scan_partitions_isolated(&table, &funcs_iso, &partitions, &std_crate_ids, None);
        let pref: Vec<&PartitionHeapFacts> = pfacts.iter().collect();
        let conservative = solve_heap_and_byte_views_from_partition_facts(
            &pref,
            &speed_opts(),
            false,
            false,
            &BTreeMap::new(),
            None,
        );
        assert!(conservative.needs_tier_a_isolation);
        assert_eq!(conservative.byte_views, ByteViewPlan::RawByteDerefs);
        assert_eq!(conservative.analysis.typed_heap_mode, TypedHeapMode::Off);
        let exact = assert_full_parity(
            &table,
            &funcs_iso,
            &partitions,
            &speed_opts(),
            false,
            false,
            None,
            true,
        );
        assert_eq!(exact.byte_views, ByteViewPlan::RawByteDerefs);
        assert_eq!(exact.analysis.typed_heap_mode, TypedHeapMode::Unregistered);
        let _ = unit_ty;
    }

    #[test]
    fn parity_pod_flat_eliminates_byte_retype_and_raw_byte_derefs() {
        let mut interns = Interns::new();
        let unit_ty = TypeId(1);
        let u8_ty = TypeId(2);
        let pod_ty = TypeId(3);
        let p_u8 = TypeId(4);
        let p_pod = TypeId(5);
        let helper_sym = interns.intern_str("pod_cast_helper");

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
            false,
        ));
        interns.types.insert(mk_desc(
            3,
            TypeKind::Tuple(vec![u8_ty, u8_ty, u8_ty, u8_ty]),
            4,
            true,
        ));
        interns
            .types
            .insert(mk_ptr_desc(4, u8_ty, true, true, PointerForm::Slot));
        interns
            .types
            .insert(mk_ptr_desc(5, pod_ty, true, true, PointerForm::Slot));
        let interns = Arc::new(interns);

        let entry_func = mk_func(
            1,
            vec![ValueId(0)],
            vec![p_u8],
            p_u8,
            vec![Op {
                result: Some(ValueId(1)),
                origin: NO_ORIGIN,
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 11,
                                local_hash: 2,
                            },
                            instantiation: 0,
                        },
                        link_name: helper_sym,
                    },
                    args: vec![ValueId(0)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            }],
            vec![
                ValueDef {
                    ty: p_u8,
                    origin: NO_ORIGIN,
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: p_u8,
                    origin: NO_ORIGIN,
                    carrier: Carrier::Baseline,
                },
            ],
            RTerm::Return(Some(ValueId(1))),
        );
        // Partition 1 casts `*mut u8 -> *mut (u8,u8,u8,u8)` and back to `*mut u8` (escaping to ret).
        let helper_func = mk_func(
            2,
            vec![ValueId(0)],
            vec![p_u8],
            p_u8,
            vec![
                Op {
                    result: Some(ValueId(1)),
                    origin: NO_ORIGIN,
                    kind: OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: p_u8,
                        to: p_pod,
                    },
                },
                Op {
                    result: Some(ValueId(2)),
                    origin: NO_ORIGIN,
                    kind: OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(1),
                        from: p_pod,
                        to: p_u8,
                    },
                },
            ],
            vec![
                ValueDef {
                    ty: p_u8,
                    origin: NO_ORIGIN,
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: p_pod,
                    origin: NO_ORIGIN,
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: p_u8,
                    origin: NO_ORIGIN,
                    carrier: Carrier::Baseline,
                },
            ],
            RTerm::Return(Some(ValueId(2))),
        );

        let mut table = BTreeMap::new();
        table.insert(
            JsName::from("entry"),
            mk_fn_item(
                "entry",
                "app",
                "app::entry",
                true,
                AllocatorProvider::Default,
                interns.clone(),
                BodySemantic::Ordinary,
                &["pod_cast_helper"],
                10,
                1,
            ),
        );
        table.insert(
            JsName::from("pod_cast_helper"),
            mk_fn_item(
                "pod_cast_helper",
                "lib_b",
                "lib_b::pod_cast_helper",
                false,
                AllocatorProvider::Default,
                interns,
                BodySemantic::Ordinary,
                &[],
                11,
                2,
            ),
        );
        let mut funcs = BTreeMap::new();
        funcs.insert(JsName::from("entry"), Ok(entry_func));
        funcs.insert(JsName::from("pod_cast_helper"), Ok(helper_func));
        let partitions = vec![
            vec![JsName::from("entry")],
            vec![JsName::from("pod_cast_helper")],
        ];

        // Without PodFlat: RawByteDerefs + byte-retype candidate disables Tier A (`Off`).
        let without_pod = assert_full_parity(
            &table,
            &funcs,
            &partitions,
            &speed_opts(),
            false,
            false,
            None,
            true,
        );
        assert_eq!(without_pod.byte_views, ByteViewPlan::RawByteDerefs);
        assert!(without_pod.any_byte_retype_candidate);
        assert_eq!(without_pod.analysis.typed_heap_mode, TypedHeapMode::Off);

        // With PodFlat selecting `pod_ty`: eliminates BOTH RawByteDerefs AND byte-retype!
        let mut layouts = BTreeMap::new();
        layouts.insert(
            pod_ty,
            PodFlatLayout {
                elem: PodFlatElem::U8,
                len: 4,
                depth: 1,
                fields: (0..4)
                    .map(|offset| PodFlatFieldKind::ByteLeaf { offset })
                    .collect(),
                nested_pod_flat: Vec::new(),
            },
        );
        let pod_flat = PodFlatPlan::from_layouts(layouts);
        let with_pod = assert_full_parity(
            &table,
            &funcs,
            &partitions,
            &speed_opts(),
            false,
            false,
            Some(&pod_flat),
            true,
        );
        assert_eq!(with_pod.byte_views, ByteViewPlan::ProxyFreeElideScalar);
        assert!(!with_pod.any_byte_retype_candidate);
        assert!(!with_pod.needs_tier_a_isolation);
        assert_eq!(
            with_pod.analysis.typed_heap_mode,
            TypedHeapMode::Unregistered
        );
        assert!(with_pod.analysis.plan.native_vec_enabled);
        assert!(with_pod.analysis.plan.native_string_enabled);
        let _ = unit_ty;
    }

    #[test]
    fn parity_cross_partition_vtable_unsize_and_partition_array_params() {
        let mut interns = Interns::new();
        let unit_ty = TypeId(1);
        let u8_ty = TypeId(2);
        let conc_def = DefinitionId {
            crate_id: 10,
            local_hash: 60,
        };
        let trait_def = DefinitionId {
            crate_id: 11,
            local_hash: 70,
        };
        let conc_ty = TypeId(3);
        let dyn_ty = TypeId(4);
        let ref_conc = TypeId(5);
        let ref_dyn = TypeId(6);
        let arr_ty = TypeId(7);
        let ref_arr = TypeId(8);
        let p_u8 = TypeId(9);
        let s_conc = interns.intern_str("Impl");
        let f_v = interns.intern_str("v");
        let method_sym = interns.intern_str("trait_method_alloc");
        let raw_dealloc_sym = interns.intern_str("__rustc$__rust_dealloc");
        let unknown_callee = interns.intern_str("cross_part_callee");

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
            false,
        ));
        interns.types.insert(mk_struct_desc(
            3,
            conc_def,
            s_conc,
            vec![FieldDescriptor {
                key: FieldKey::Name(f_v),
                ty: u8_ty,
                offset: 0,
            }],
            1,
            AdtMeta::default(),
        ));
        interns.types.insert(TypeDescriptor {
            id: dyn_ty,
            name: None,
            kind: TypeKind::Dynamic {
                principal: Some(trait_def),
                auto: Vec::new(),
            },
            layout: LayoutFacts::unknown(false),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                peeled: dyn_ty,
                transparent: None,
                crosses_transparent_union: false,
                enum_repr: None,
                unsized_tail: None,
                byte_element: false,
                pointer_form: None,
                fields: Vec::new(),
            },
        });
        interns
            .types
            .insert(mk_ptr_desc(5, conc_ty, false, false, PointerForm::Thin));
        interns
            .types
            .insert(mk_ptr_desc(6, dyn_ty, false, false, PointerForm::FatDyn));
        interns.types.insert(mk_desc(
            7,
            TypeKind::Array {
                element: u8_ty,
                length: 8,
            },
            8,
            true,
        ));
        interns
            .types
            .insert(mk_ptr_desc(8, arr_ty, false, false, PointerForm::Thin));
        interns
            .types
            .insert(mk_ptr_desc(9, u8_ty, true, true, PointerForm::Slot));
        let interns = Arc::new(interns);

        // Partition 0: unsizes `&Impl -> &dyn Trait` WITHOUT listing `vtable$Impl` in `item.refs`!
        let entry_func = mk_func(
            1,
            vec![ValueId(0)],
            vec![ref_conc],
            ref_dyn,
            vec![Op {
                result: Some(ValueId(1)),
                origin: NO_ORIGIN,
                kind: OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: ValueId(0),
                    from: ref_conc,
                    to: ref_dyn,
                },
            }],
            vec![
                ValueDef {
                    ty: ref_conc,
                    origin: NO_ORIGIN,
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: ref_dyn,
                    origin: NO_ORIGIN,
                    carrier: Carrier::Baseline,
                },
            ],
            RTerm::Return(Some(ValueId(1))),
        );
        // Partition 2: trait method calls `__rust_dealloc(param)` (unisolated non-RC raw dealloc
        // with clean byte views -> `TypedHeapMode::BlkRegistered`).
        let method_func = mk_func(
            2,
            vec![ValueId(0)],
            vec![p_u8],
            unit_ty,
            vec![Op {
                result: None,
                origin: NO_ORIGIN,
                kind: OpKind::Call {
                    callee: RCallee::Foreign {
                        definition: DefinitionId {
                            crate_id: 2,
                            local_hash: 98,
                        },
                        symbol: raw_dealloc_sym,
                    },
                    args: vec![ValueId(0)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            }],
            vec![ValueDef {
                ty: p_u8,
                origin: NO_ORIGIN,
                carrier: Carrier::Baseline,
            }],
            RTerm::Return(None),
        );

        // Partition 1: `Body::Vtable` referencing `trait_method_alloc`.
        let vtable_id = ItemId {
            definition: DefinitionId {
                crate_id: 11,
                local_hash: 71,
            },
            instantiation: 0,
        };
        let vtable_body = Body::Vtable(VtableBody {
            item: vtable_id,
            concrete: conc_ty,
            trait_ref: Some(trait_def),
            drop_in_place: None,
            size: 1,
            align: NonZeroU64::new(1).unwrap(),
            methods: vec![VtableMethod::Method(DirectItemRef {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 12,
                        local_hash: 2,
                    },
                    instantiation: 0,
                },
                link_name: method_sym,
            })],
        });
        let vtable_summary =
            ItemSummary::synthetic_available(JsName::from("vtable$Impl"), Some(vtable_id))
                .with_kind(ItemKind::Vtable)
                .with_linkage(Linkage::internal());
        let vtable_item = LinkItem {
            name: JsName::from("vtable$Impl"),
            kind: ItemKind::Vtable,
            crate_name: "lib_vt".to_owned(),
            debug_path: "vtable<Impl as Trait>".to_owned(),
            js: String::new(),
            refs: BTreeSet::from([JsName::from("trait_method_alloc")]),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            synthesized: None,
            map: Default::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: AllocatorProvider::Default,
            jir: LinkJir::from_decoded(
                vtable_summary,
                vtable_body,
                OriginTable::empty(StrId(0)),
                interns.clone(),
            ),
        };

        let mut table = BTreeMap::new();
        table.insert(
            JsName::from("entry"),
            mk_fn_item(
                "entry",
                "app",
                "app::entry",
                true,
                AllocatorProvider::Default,
                interns.clone(),
                BodySemantic::Ordinary,
                &[],
                10,
                1,
            ),
        );
        table.insert(JsName::from("vtable$Impl"), vtable_item);
        table.insert(
            JsName::from("trait_method_alloc"),
            mk_fn_item(
                "trait_method_alloc",
                "lib_impl",
                "lib_impl::method",
                false,
                AllocatorProvider::Default,
                interns.clone(),
                BodySemantic::Ordinary,
                &["__rustc$__rust_dealloc"],
                12,
                2,
            ),
        );
        table.insert(
            JsName::from("__rustc$__rust_dealloc"),
            mk_alloc_item("__rustc$__rust_dealloc", AllocatorProvider::Default),
        );
        let mut funcs = BTreeMap::new();
        funcs.insert(JsName::from("entry"), Ok(entry_func));
        funcs.insert(JsName::from("trait_method_alloc"), Ok(method_func));

        let partitions = vec![
            vec![JsName::from("entry")],
            vec![JsName::from("vtable$Impl")],
            vec![
                JsName::from("trait_method_alloc"),
                JsName::from("__rustc$__rust_dealloc"),
            ],
        ];
        let solved = assert_full_parity(
            &table,
            &funcs,
            &partitions,
            &speed_opts(),
            false,
            false,
            None,
            true,
        );
        assert!(
            solved.raw_alloc_non_rc_pre_iso,
            "cross-partition PointerCoercion vtable must pull trait_method_alloc's raw dealloc"
        );
        assert_eq!(solved.byte_views, ByteViewPlan::ProxyFreeElideScalar);
        assert_eq!(
            solved.analysis.typed_heap_mode,
            TypedHeapMode::BlkRegistered
        );

        // Also verify `compute_partition_array_params` treats unknown cross-partition callees
        // conservatively (`0`).
        let pure_leaf = mk_func(
            10,
            vec![ValueId(0)],
            vec![ref_arr],
            unit_ty,
            Vec::new(),
            vec![ValueDef {
                ty: ref_arr,
                origin: NO_ORIGIN,
                carrier: Carrier::Baseline,
            }],
            RTerm::Return(None),
        );
        let calls_unknown = mk_func(
            11,
            vec![ValueId(0)],
            vec![ref_arr],
            unit_ty,
            vec![Op {
                result: None,
                origin: NO_ORIGIN,
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 99,
                                local_hash: 1,
                            },
                            instantiation: 0,
                        },
                        link_name: unknown_callee,
                    },
                    args: vec![ValueId(0)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            }],
            vec![ValueDef {
                ty: ref_arr,
                origin: NO_ORIGIN,
                carrier: Carrier::Baseline,
            }],
            RTerm::Return(None),
        );
        table.insert(
            JsName::from("pure_leaf"),
            mk_fn_item(
                "pure_leaf",
                "app",
                "app::pure_leaf",
                false,
                AllocatorProvider::Default,
                interns.clone(),
                BodySemantic::Ordinary,
                &[],
                10,
                10,
            ),
        );
        table.insert(
            JsName::from("calls_unknown"),
            mk_fn_item(
                "calls_unknown",
                "app",
                "app::calls_unknown",
                false,
                AllocatorProvider::Default,
                interns,
                BodySemantic::Ordinary,
                &[],
                10,
                11,
            ),
        );
        funcs.insert(JsName::from("pure_leaf"), Ok(pure_leaf));
        funcs.insert(JsName::from("calls_unknown"), Ok(calls_unknown));
        let own = BTreeSet::from([JsName::from("pure_leaf"), JsName::from("calls_unknown")]);
        let (id_free, _win) = compute_partition_array_params(&table, &funcs, &own, None);
        assert_eq!(id_free.get("pure_leaf").copied(), Some(1u64));
        assert!(
            !id_free.contains_key("calls_unknown"),
            "unknown cross-partition callee must conservatively disqualify array param: {id_free:?}"
        );
    }

    #[test]
    fn addr_free_ref_params_slice_hash_tracks_relevant_and_ignores_unrelated() {
        let mut pool = StrPoolBuilder::default();
        let s_entry = pool.intern_str("app$entry");
        let s_callee = pool.intern_str("app$callee");
        let facts = PartitionHeapFacts {
            allocator_provider: AllocatorProvider::Default,
            has_native_type_candidate: false,
            str_pool: pool.strs,
            items: vec![ItemHeapFact {
                name: s_entry,
                kind: ItemKind::Fn,
                flags: FLAG_IS_ROOT | FLAG_HAS_FUNC_ENTRY | FLAG_IS_JIR_FUNC,
                std_op: None,
                item_refs: vec![s_callee],
                dead_intrinsic_fallbacks: Vec::new(),
                bv_direct_refs: Vec::new(),
                unsize_vtable_queries: Vec::new(),
                jir_callees: vec![HeapCalleeEdge {
                    callee: s_callee,
                    guard: HeapCalleeGuard::Always,
                }],
                packed_arr_candidates: Vec::new(),
                packed_arr_disqualified: Vec::new(),
                box_acc: None,
                field_ref_params: Vec::new(),
                addr_free_ref_params: Vec::new(),
                pending_field_slot_borrows: Vec::new(),
                raw_alloc: None,
            }],
            vtables: Vec::new(),
            referenced_adt_defs: Vec::new(),
            referenced_adt_types: Vec::new(),
            referenced_non_adt_keys: Vec::new(),
            referenced_zst_keys: Vec::new(),
            referenced_arr_vec_types: Vec::new(),
            ptr_world_items: BTreeMap::new(),
            vec_int_types: BTreeMap::new(),
            rc_retype_types: BTreeMap::new(),
            unowned_vec_consumers: BTreeMap::new(),
            item_vec_tys: BTreeMap::new(),
            item_rc_slice_tys: BTreeMap::new(),
            offset0_only_params: BTreeMap::new(),
            std_crate_ids: Vec::new(),
        };

        let hash_of = |heap: &HeapPlan| {
            let mut h = Hasher128::new();
            hash_partition_heap_slice(&mut h, &facts, heap, ByteViewPlan::default(), false, false);
            h.finish()
        };

        let base = HeapPlan::default();
        let h_base = hash_of(&base);

        let mut unrelated = base.clone();
        unrelated
            .addr_free_ref_params
            .no_addr_no_ret
            .insert(JsName::from("other_crate$unrelated"), 0b11);
        assert_eq!(
            hash_of(&unrelated),
            h_base,
            "unrelated callee in addr_free_ref_params must not invalidate partition cache key"
        );

        let mut relevant = base.clone();
        relevant
            .addr_free_ref_params
            .no_addr_no_ret
            .insert(JsName::from("app$callee"), 0b1);
        assert_ne!(
            hash_of(&relevant),
            h_base,
            "partition-referenced callee in addr_free_ref_params must invalidate partition cache key"
        );

        let mut unrelated_off0 = base.clone();
        unrelated_off0
            .addr_free_ref_params
            .offset0_only_rw
            .insert(JsName::from("other_crate$unrelated"), 0b1);
        assert_eq!(
            hash_of(&unrelated_off0),
            h_base,
            "unrelated callee in offset0_only_rw must not invalidate partition cache key"
        );

        let mut relevant_off0 = base.clone();
        relevant_off0
            .addr_free_ref_params
            .offset0_only_rw
            .insert(JsName::from("app$callee"), 0b1);
        assert_ne!(
            hash_of(&relevant_off0),
            h_base,
            "partition-referenced callee in offset0_only_rw must invalidate partition cache key"
        );

        let mut with_std_crate = base;
        with_std_crate.addr_free_ref_params.std_crate_ids.insert(42);
        assert_ne!(
            hash_of(&with_std_crate),
            h_base,
            "std_crate_ids change must invalidate partition cache key"
        );
    }

    #[test]
    fn parity_raw_byte_initialized_cross_partition_wire_round_trip_and_fail_closed() {
        let mut interns = Interns::new();
        let s_alloc = interns.intern_str("_RNvCs1_7___rustc12___rust_alloc");
        let s_write_bytes = interns.intern_str("write_bytes");
        let s_alloc_wrap = interns.intern_str("app$alloc_wrap");
        let s_table = interns.intern_str("Table");
        let s_ctrl = interns.intern_str("ctrl");

        let t_unit = TypeId(1);
        let t_u8 = TypeId(2);
        let t_usize = TypeId(3);
        let t_u64 = TypeId(4);
        let t_u8_mut = TypeId(5);
        let t_u64_mut = TypeId(6);
        let t_u8_slice = TypeId(7);
        let t_u8_slice_mut = TypeId(8);
        let t_table = TypeId(9);

        let table_def = DefinitionId {
            crate_id: 10,
            local_hash: 90,
        };
        let wrap_def = DefinitionId {
            crate_id: 10,
            local_hash: 2,
        };
        let alloc_def = DefinitionId {
            crate_id: 1,
            local_hash: 1,
        };

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
            false,
        ));
        interns.types.insert(mk_desc(
            3,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            4,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W64,
            },
            8,
            false,
        ));
        interns
            .types
            .insert(mk_ptr_desc(5, t_u8, true, true, PointerForm::Slot));
        interns
            .types
            .insert(mk_ptr_desc(6, t_u64, true, true, PointerForm::Slot));
        let mut d_slice = mk_desc(7, TypeKind::Slice(t_u8), 0, true);
        d_slice.layout = LayoutFacts::unsized_layout(0, NonZeroU64::new(1).unwrap());
        interns.types.insert(d_slice);
        interns.types.insert(mk_ptr_desc(
            8,
            t_u8_slice,
            true,
            true,
            PointerForm::FatSlice,
        ));
        interns.types.insert(mk_struct_desc(
            9,
            table_def,
            s_table,
            vec![FieldDescriptor {
                key: FieldKey::Name(s_ctrl),
                ty: t_u8_mut,
                offset: 0,
            }],
            4,
            AdtMeta::default(),
        ));
        let interns = Arc::new(interns);

        let vdef = |ty: TypeId| ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin: NO_ORIGIN,
        };
        let mk_op = |res: Option<u32>, kind: OpKind| Op {
            result: res.map(ValueId),
            kind,
            origin: NO_ORIGIN,
        };

        // Partition 1: `app$alloc_wrap` allocates via `__rust_alloc` and returns `Table { ctrl }`.
        let f_wrap = mk_func(
            2,
            vec![],
            vec![],
            t_table,
            vec![
                mk_op(
                    Some(0),
                    OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar {
                        bits: 64,
                        bytes: 4,
                    }),
                ),
                mk_op(
                    Some(1),
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: alloc_def,
                                instantiation: 0,
                            },
                            link_name: s_alloc,
                        },
                        args: vec![ValueId(0)],
                        semantic: CallSemantic::Ordinary,
                        track_caller: CallerLocation::None,
                    },
                ),
                mk_op(
                    Some(2),
                    OpKind::Aggregate {
                        ty: t_table,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(1)],
                    },
                ),
            ],
            vec![vdef(t_usize), vdef(t_u8_mut), vdef(t_table)],
            RTerm::Return(Some(ValueId(2))),
        );

        // Partition 2: `app$entry` calls `app$alloc_wrap`, writes 16 ctrl bytes via `write_bytes`,
        // then casts `ctrl` to `*mut u64`.
        let f_entry_init = mk_func(
            1,
            vec![],
            vec![],
            t_u64_mut,
            vec![
                mk_op(
                    Some(0),
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: wrap_def,
                                instantiation: 0,
                            },
                            link_name: s_alloc_wrap,
                        },
                        args: vec![],
                        semantic: CallSemantic::Ordinary,
                        track_caller: CallerLocation::None,
                    },
                ),
                mk_op(
                    Some(1),
                    OpKind::Field {
                        base: ValueId(0),
                        variant: None,
                        field: 0,
                    },
                ),
                mk_op(
                    Some(2),
                    OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar {
                        bits: 0xff,
                        bytes: 1,
                    }),
                ),
                mk_op(
                    Some(3),
                    OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar {
                        bits: 16,
                        bytes: 4,
                    }),
                ),
                mk_op(
                    None,
                    OpKind::Intrinsic {
                        name: s_write_bytes,
                        types: Vec::new(),
                        args: vec![ValueId(1), ValueId(2), ValueId(3)],
                        fallback: None,
                        track_caller: CallerLocation::None,
                    },
                ),
                mk_op(
                    Some(4),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(1),
                        from: t_u8_mut,
                        to: t_u64_mut,
                    },
                ),
            ],
            vec![
                vdef(t_table),
                vdef(t_u8_mut),
                vdef(t_u8),
                vdef(t_usize),
                vdef(t_u64_mut),
            ],
            RTerm::Return(Some(ValueId(4))),
        );

        let mut table = BTreeMap::new();
        table.insert(
            JsName::from("app$alloc_wrap"),
            mk_fn_item(
                "app$alloc_wrap",
                "app",
                "app::alloc_wrap",
                false,
                AllocatorProvider::Default,
                Arc::clone(&interns),
                BodySemantic::Ordinary,
                &["_RNvCs1_7___rustc12___rust_alloc"],
                10,
                2,
            ),
        );
        table.insert(
            JsName::from("app$entry"),
            mk_fn_item(
                "app$entry",
                "app",
                "app::entry",
                true,
                AllocatorProvider::Default,
                Arc::clone(&interns),
                BodySemantic::Ordinary,
                &["app$alloc_wrap"],
                10,
                1,
            ),
        );
        table.insert(
            JsName::from("_RNvCs1_7___rustc12___rust_alloc"),
            mk_alloc_item(
                "_RNvCs1_7___rustc12___rust_alloc",
                AllocatorProvider::Default,
            ),
        );

        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(JsName::from("app$alloc_wrap"), Ok(f_wrap));
        funcs.insert(JsName::from("app$entry"), Ok(f_entry_init));

        let partitions = vec![
            vec![
                JsName::from("app$alloc_wrap"),
                JsName::from("_RNvCs1_7___rustc12___rust_alloc"),
            ],
            vec![JsName::from("app$entry")],
        ];
        let std_crate_ids = collect_std_crate_ids(&table);
        let opts = speed_opts();
        let native_bodies = BTreeMap::new();

        // 1. Positive cross-partition parity (with full wire encode/decode round-trip!).
        let part_facts =
            scan_partitions_isolated(&table, &funcs, &partitions, &std_crate_ids, None);
        let round_tripped: Vec<PartitionHeapFacts> = part_facts
            .iter()
            .map(|pf| {
                let wire = pf.to_wire_bytes();
                PartitionHeapFacts::from_wire_bytes(&wire).expect("wire round-trip")
            })
            .collect();
        let fact_refs: Vec<&PartitionHeapFacts> = round_tripped.iter().collect();
        let solved = solve_heap_and_byte_views_from_partition_facts(
            &fact_refs,
            &opts,
            false,
            false,
            &native_bodies,
            None,
        );
        let mono_bv = bv_analyze_reachable(&table, &funcs, &native_bodies, &opts.roots, None);
        assert_eq!(mono_bv, ByteViewPlan::RawByteInitialized);
        assert_eq!(
            solved.byte_views, mono_bv,
            "ThinLTO cross-partition RawByteInitialized must match whole-program 1:1"
        );

        // 2. Partition cache hash must distinguish `RawByteInitialized` from `RawByteDerefs`.
        let mut h_init = Hasher128::new();
        let mut h_full = Hasher128::new();
        hash_partition_heap_slice(
            &mut h_init,
            &round_tripped[1],
            &solved.analysis.plan,
            ByteViewPlan::RawByteInitialized,
            false,
            false,
        );
        hash_partition_heap_slice(
            &mut h_full,
            &round_tripped[1],
            &solved.analysis.plan,
            ByteViewPlan::RawByteDerefs,
            false,
            false,
        );
        assert_ne!(
            h_init.finish(),
            h_full.finish(),
            "Stage 2 slice hash must distinguish RawByteInitialized vs RawByteDerefs"
        );

        // 3. Negative cross-partition fail-closed parity: casting to `*mut u64` BEFORE writing bytes
        //    must fail closed to `ByteViewPlan::RawByteDerefs` in BOTH whole-program and ThinLTO.
        let f_entry_uninit = mk_func(
            1,
            vec![],
            vec![],
            t_u64_mut,
            vec![
                mk_op(
                    Some(0),
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: wrap_def,
                                instantiation: 0,
                            },
                            link_name: s_alloc_wrap,
                        },
                        args: vec![],
                        semantic: CallSemantic::Ordinary,
                        track_caller: CallerLocation::None,
                    },
                ),
                mk_op(
                    Some(1),
                    OpKind::Field {
                        base: ValueId(0),
                        variant: None,
                        field: 0,
                    },
                ),
                mk_op(
                    Some(2),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(1),
                        from: t_u8_mut,
                        to: t_u64_mut,
                    },
                ),
            ],
            vec![vdef(t_table), vdef(t_u8_mut), vdef(t_u64_mut)],
            RTerm::Return(Some(ValueId(2))),
        );
        funcs.insert(JsName::from("app$entry"), Ok(f_entry_uninit));
        let part_facts_neg =
            scan_partitions_isolated(&table, &funcs, &partitions, &std_crate_ids, None);
        let rt_neg: Vec<PartitionHeapFacts> = part_facts_neg
            .iter()
            .map(|pf| PartitionHeapFacts::from_wire_bytes(&pf.to_wire_bytes()).expect("wire"))
            .collect();
        let ref_neg: Vec<&PartitionHeapFacts> = rt_neg.iter().collect();
        let solved_neg = solve_heap_and_byte_views_from_partition_facts(
            &ref_neg,
            &opts,
            false,
            false,
            &native_bodies,
            None,
        );
        let mono_neg = bv_analyze_reachable(&table, &funcs, &native_bodies, &opts.roots, None);
        assert_eq!(mono_neg, ByteViewPlan::RawByteDerefs);
        assert_eq!(solved_neg.byte_views, ByteViewPlan::RawByteDerefs);
        let _ = (t_unit, t_u8_slice_mut);
    }
}
