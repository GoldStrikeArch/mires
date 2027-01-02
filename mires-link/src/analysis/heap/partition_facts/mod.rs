//! Partition-cacheable per-partition heap & byte-view facts and deterministic whole-program
//! solver for [`ByteViewPlan`] and [`HeapAnalysis`].
//!
//! Each partition scans ONLY its own items (without decoding sibling partitions' JIR bodies or
//! `Func`s) into a compact, deterministic, postcard-serializable [`PartitionHeapFacts`] blob.
//! Merging all partitions' facts in [`solve_heap_and_byte_views_from_partition_facts`] reproduces
//! whole-program [`crate::analysis::byte_views::analyze_reachable`] and
//! [`super::analyze_reachable_with_str_prov_and_pod_flat_ex`] decisions, while flagging
//! `needs_tier_a_isolation` when exact inter-procedural Tier-A isolation verification is needed.

mod dense_index;
mod hash;
mod scan;
mod solve;
#[cfg(test)]
mod tests;
mod wire;

use std::collections::{BTreeMap, BTreeSet};
use std::hash::{Hash, Hasher};

use mires_object::item::AllocatorProvider;
use mires_object::jir::semantic::{DefinitionId, StandardOperation, TraitRefKey};
use mires_object::jir::types::TypeId;
use mires_object::object::ItemKind;

use crate::analysis::byte_views::{
    ByteViewHazard, ByteViewPlan, CallSiteHandling, RawAllocCallSite, RawAllocCarrier,
    RawAllocFnSummary,
};
use crate::analysis::ptr_world::PtrWorldPartitionSummary;
use crate::analysis::reach::InterceptedOpPolicy;
use crate::item::JsName;

use scan::StrPoolBuilder;
use wire::{encode_float_width, encode_int_width};

use super::addr_free::AddrFreeUnsizeDep;
use super::boxes::{BoxScanAcc, BoxedSet, FieldSlotKey, SlotArgKey};
use super::containers::{DynDropFuncFacts, DynDropVtableFact};
use super::native_rc::{NativeRcAuditAcc, RcFamilyEntry};
use super::unboxed_box::UnboxedBoxMeta;
use super::{HeapAnalysis, NonAdtBoxKey, NonAdtElemKey, TrackedSet, ZstKey};

pub(crate) use hash::{hash_partition_heap_slice, hash_partition_heap_slice_filtered};
#[cfg(test)]
pub use scan::scan_partition_heap_facts;
pub(crate) use scan::{
    scan_partition_heap_facts_with_cache, ItemHeapCacheLookup, ScannedItemHeapFact,
};
pub use solve::solve_heap_and_byte_views_from_partition_facts_with_allocator;

/// Deterministically solves whole-program [`ByteViewPlan`] and [`HeapAnalysis`] from merged
/// per-partition [`PartitionHeapFacts`] without decoding any partition's JIR bodies or `Func`s.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "consumed by ThinLTO Stage 1 heap/byte-views solver"
    )
)]
pub fn solve_heap_and_byte_views_from_partition_facts(
    facts: &[&PartitionHeapFacts],
    opts: &crate::opts::Opts,
    fat_str: bool,
    string_provenance_observed: bool,
    native_bodies: &BTreeMap<JsName, crate::plan::native_types::NativeBody>,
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

#[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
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

fn hash_slot_arg_key<H: Hasher>(arg: SlotArgKey, state: &mut H) {
    match arg {
        SlotArgKey::None => state.write_u8(0),
        SlotArgKey::Int(w, signed) => {
            state.write_u8(if signed { 2 } else { 1 });
            state.write_u32(encode_int_width(w));
        }
        SlotArgKey::Float(w) => {
            state.write_u8(3);
            state.write_u32(encode_float_width(w));
        }
        SlotArgKey::Bool => state.write_u8(4),
        SlotArgKey::Char => state.write_u8(5),
        SlotArgKey::Str => state.write_u8(6),
        SlotArgKey::Slice => state.write_u8(7),
        SlotArgKey::Dyn(principal) => {
            state.write_u8(8);
            principal.hash(state);
        }
        SlotArgKey::Adt(d, inner) => {
            state.write_u8(9);
            d.hash(state);
            inner.hash(state);
        }
        SlotArgKey::Ptr => state.write_u8(10),
        SlotArgKey::Fn => state.write_u8(11),
        SlotArgKey::Tuple(n) => {
            state.write_u8(12);
            state.write_usize(n);
        }
        SlotArgKey::Array(len) => {
            state.write_u8(13);
            state.write_u64(len);
        }
        SlotArgKey::Closure(d) => {
            state.write_u8(14);
            d.hash(state);
        }
        SlotArgKey::Foreign(d) => {
            state.write_u8(15);
            d.hash(state);
        }
        SlotArgKey::Opaque => state.write_u8(16),
    }
}

#[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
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
            FieldSlotKey::Adt(d, arg) => {
                state.write_u8(5);
                d.hash(state);
                hash_slot_arg_key(arg, state);
            }
            FieldSlotKey::PtrStr => state.write_u8(6),
            FieldSlotKey::PtrSlice => state.write_u8(7),
            FieldSlotKey::PtrDyn => state.write_u8(8),
            FieldSlotKey::PtrAdt(d, arg) => {
                state.write_u8(9);
                d.hash(state);
                hash_slot_arg_key(arg, state);
            }
            FieldSlotKey::PtrInt(w, signed) => {
                state.write_u8(if signed { 15 } else { 14 });
                state.write_u32(encode_int_width(w));
            }
            FieldSlotKey::PtrFloat(w) => {
                state.write_u8(16);
                state.write_u32(encode_float_width(w));
            }
            FieldSlotKey::PtrBool => state.write_u8(17),
            FieldSlotKey::PtrChar => state.write_u8(18),
            FieldSlotKey::PtrFn => state.write_u8(19),
            FieldSlotKey::PtrTuple(n) => {
                state.write_u8(20);
                state.write_usize(n);
            }
            FieldSlotKey::PtrArray(len) => {
                state.write_u8(21);
                state.write_u64(len);
            }
            FieldSlotKey::PtrPtr => state.write_u8(22),
            FieldSlotKey::PtrClosure(d) => {
                state.write_u8(23);
                d.hash(state);
            }
            FieldSlotKey::PtrForeign(d) => {
                state.write_u8(24);
                d.hash(state);
            }
            FieldSlotKey::PtrOpaque => state.write_u8(25),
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
pub const PARTITION_HEAP_FACTS_SCHEMA: u32 = 28;

// Bitflags packed into `ItemHeapFact::flags`.
const FLAG_IS_ROOT: u64 = 1 << 0;
const FLAG_HAS_FUNC_ENTRY: u64 = 1 << 1;
const FLAG_IS_JIR_FUNC: u64 = 1 << 2;
const FLAG_IS_RC_OR_SYNC: u64 = 1 << 3;
const FLAG_IS_GLOBAL_ALLOC_IMPL: u64 = 1 << 4;
const FLAG_IS_DROP_GLUE: u64 = 1 << 5;
const FLAG_IS_STRING_DROP_GLUE: u64 = 1 << 6;
const FLAG_IS_GLOBAL_VEC_DROP_GLUE: u64 = 1 << 7;
const FLAG_IS_RAW_VEC_DROP_GLUE: u64 = 1 << 8;
const FLAG_IS_NOOP_VEC_DROP_NSTR_FALSE: u64 = 1 << 9;
const FLAG_IS_NOOP_VEC_DROP_NSTR_TRUE: u64 = 1 << 10;
const FLAG_BV_RAW_BYTE_DEREFS: u64 = 1 << 11;
const FLAG_BV_SCALAR_BYTE_VIEWS: u64 = 1 << 12;
const FLAG_HAS_INT_TO_PTR: u64 = 1 << 13;
const FLAG_USES_STRING_INTERNALS: u64 = 1 << 14;
const FLAG_USES_VEC_INTERNALS: u64 = 1 << 15;
const FLAG_HAS_BYTE_RETYPE_CANDIDATE: u64 = 1 << 16;
const FLAG_NATIVE_VEC_FROM_RAW_PARTS: u64 = 1 << 17;
const FLAG_NATIVE_STR_INTO_BYTES: u64 = 1 << 18;
const FLAG_NATIVE_STR_FROM_VEC: u64 = 1 << 19;
const FLAG_FB_BYTE_RETYPE: u64 = 1 << 20;
const FLAG_FB_RAW_ALLOC: u64 = 1 << 21;
const FLAG_FB_BOXES: u64 = 1 << 22;
const FLAG_FB_SATURATE_PACKED_ARR: u64 = 1 << 23;
const FLAG_NATIVE_STR_CAPACITY: u64 = 1 << 24;
const FLAG_HAS_RC_RETYPE: u64 = 1 << 25;
const FLAG_BV_RAW_ALLOC_CANDIDATE: u64 = 1 << 26;
const FLAG_HAS_PTR_MASK_OR_BITOP: u64 = 1 << 27;
const FLAG_HAS_OVER_ALIGNED: u64 = 1 << 28;
const FLAG_HAS_MIXED_SCALAR_RETYPE: u64 = 1 << 29;
const FLAG_BV_CATCH_UNWIND_CHECKS: u64 = 1 << 30;
const FLAG_WEAK_GETRANDOM_FALLBACK: u64 = 1 << 31;
const FLAG_FB_SATURATE_UNBOXED_BOX: u64 = 1 << 32;
const FLAG_HAS_REACT_MEMO_ANCHOR: u64 = 1 << 33;
const FLAG_FB_SATURATE_NATIVE_RC: u64 = 1 << 34;
const FLAG_BV_BYTE_UNSCALE_CAST: u64 = 1 << 35;
const ALL_VALID_FLAGS: u64 = (1u64 << 36) - 1;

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
            Self::VecResizeTa => policy.native_vec(),
            Self::DropMask(mask) => {
                ((mask & DROP_SKIP_NSTR) != 0 && policy.native_string())
                    || ((mask & DROP_SKIP_NVEC) != 0 && policy.native_vec())
                    || ((mask & DROP_SKIP_NVEC_NSTR) != 0
                        && policy.native_vec()
                        && policy.native_string())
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
    dyn_unsized_by_principal: Vec<(TypeId, CompactBoxedSet)>,
    dyn_unsized_zsts_by_principal: Vec<(TypeId, CompactTrackedZsts)>,
    dyn_unref_principals: Vec<TypeId>,
    dyn_upcast_edges: Vec<(TypeId, TypeId)>,
    any_opaque_dyn_unref: bool,
    has_identity_only_raw_ptrs: bool,
    identity_map_key_ptrs: CompactBoxedSet,
    identity_eq_ptrs: Vec<DefinitionId>,
    slot_mutated: CompactBoxedSet,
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
    has_prefix_or_field_raw_ptrs: bool,
    adt_inline_embeds_known: Vec<(DefinitionId, Vec<DefinitionId>)>,
    adt_inline_embeds_opaque: Vec<DefinitionId>,
}

impl CompactBoxScanAcc {
    fn from_tracked_zsts(zsts: &TrackedSet<ZstKey>) -> CompactTrackedZsts {
        match zsts {
            TrackedSet::All => CompactTrackedZsts::All,
            TrackedSet::Exact(s) => CompactTrackedZsts::Specific(s.iter().copied().collect()),
        }
    }

    fn to_tracked_zsts(zsts: &CompactTrackedZsts) -> TrackedSet<ZstKey> {
        match zsts {
            CompactTrackedZsts::All => TrackedSet::All,
            CompactTrackedZsts::Specific(v) => TrackedSet::Exact(v.iter().copied().collect()),
        }
    }

    fn from_box_acc(acc: &BoxScanAcc) -> Self {
        Self {
            boxed: CompactBoxedSet::from_boxed_set(&acc.boxed),
            copy_one_boxed: CompactBoxedSet::from_boxed_set(&acc.copy_one_boxed),
            tail_adts: CompactBoxedSet::from_boxed_set(&acc.tail_adts),
            dyn_unsized: CompactBoxedSet::from_boxed_set(&acc.dyn_unsized),
            dyn_unsized_zsts: Self::from_tracked_zsts(&acc.dyn_unsized_zsts),
            dyn_unsized_by_principal: acc
                .dyn_unsized_by_principal
                .iter()
                .map(|(&p, v)| (p, CompactBoxedSet::from_boxed_set(v)))
                .collect(),
            dyn_unsized_zsts_by_principal: acc
                .dyn_unsized_zsts_by_principal
                .iter()
                .map(|(&p, z)| (p, Self::from_tracked_zsts(z)))
                .collect(),
            dyn_unref_principals: acc.dyn_unref_principals.iter().copied().collect(),
            dyn_upcast_edges: acc.dyn_upcast_edges.iter().copied().collect(),
            any_opaque_dyn_unref: acc.any_opaque_dyn_unref,
            has_identity_only_raw_ptrs: acc.has_identity_only_raw_ptrs,
            identity_map_key_ptrs: CompactBoxedSet::from_boxed_set(&acc.identity_map_key_ptrs),
            identity_eq_ptrs: acc.identity_eq_ptrs.iter().copied().collect(),
            slot_mutated: CompactBoxedSet::from_boxed_set(&acc.slot_mutated),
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
            has_prefix_or_field_raw_ptrs: acc.has_prefix_or_field_raw_ptrs,
            adt_inline_embeds_known: acc
                .adt_inline_embeds
                .known
                .iter()
                .map(|(&d, s)| (d, s.iter().copied().collect()))
                .collect(),
            adt_inline_embeds_opaque: acc.adt_inline_embeds.opaque.iter().copied().collect(),
        }
    }

    fn to_box_acc(&self) -> BoxScanAcc {
        BoxScanAcc {
            boxed: self.boxed.to_boxed_set(),
            copy_one_boxed: self.copy_one_boxed.to_boxed_set(),
            tail_adts: self.tail_adts.to_boxed_set(),
            dyn_unsized: self.dyn_unsized.to_boxed_set(),
            dyn_unsized_zsts: Self::to_tracked_zsts(&self.dyn_unsized_zsts),
            dyn_unsized_by_principal: self
                .dyn_unsized_by_principal
                .iter()
                .map(|(p, v)| (*p, v.to_boxed_set()))
                .collect(),
            dyn_unsized_zsts_by_principal: self
                .dyn_unsized_zsts_by_principal
                .iter()
                .map(|(p, z)| (*p, Self::to_tracked_zsts(z)))
                .collect(),
            dyn_unref_principals: self.dyn_unref_principals.iter().copied().collect(),
            dyn_upcast_edges: self.dyn_upcast_edges.iter().copied().collect(),
            any_opaque_dyn_unref: self.any_opaque_dyn_unref,
            has_identity_only_raw_ptrs: self.has_identity_only_raw_ptrs,
            identity_map_key_ptrs: self.identity_map_key_ptrs.to_boxed_set(),
            identity_eq_ptrs: self.identity_eq_ptrs.iter().copied().collect(),
            slot_mutated: self.slot_mutated.to_boxed_set(),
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
            has_prefix_or_field_raw_ptrs: self.has_prefix_or_field_raw_ptrs,
            adt_inline_embeds: super::boxes::AdtInlineEmbeds {
                known: self
                    .adt_inline_embeds_known
                    .iter()
                    .map(|(d, s)| (*d, s.iter().copied().collect()))
                    .collect(),
                opaque: self.adt_inline_embeds_opaque.iter().copied().collect(),
            },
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
    flags: u64,
    std_op: Option<StandardOperation>,
    item_refs: Vec<u32>,
    dead_intrinsic_fallbacks: Vec<u32>,
    bv_direct_refs: Vec<u32>,
    unsize_vtable_queries: Vec<(TypeId, Option<TraitRefKey>)>,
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
    const fn has_flag(&self, bit: u64) -> bool {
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
        ByteViewHazard::new()
            .with_if(
                ByteViewHazard::RAW_BYTE_DEREFS,
                self.has_flag(FLAG_BV_RAW_BYTE_DEREFS),
            )
            .with_if(
                ByteViewHazard::SCALAR_BYTE_VIEWS,
                self.has_flag(FLAG_BV_SCALAR_BYTE_VIEWS),
            )
            .with_if(
                ByteViewHazard::RAW_ALLOC_CANDIDATE,
                self.has_flag(FLAG_BV_RAW_ALLOC_CANDIDATE),
            )
            .with_if(
                ByteViewHazard::HAS_CATCH_UNWIND_CHECKS,
                self.has_flag(FLAG_BV_CATCH_UNWIND_CHECKS),
            )
            .with_if(
                ByteViewHazard::BYTE_UNSCALE_CAST,
                self.has_flag(FLAG_BV_BYTE_UNSCALE_CAST),
            )
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum PartRcHookTarget {
    Handle(TypeId),
    Pointee {
        pointee_ty: TypeId,
        peeled_pointee_ty: TypeId,
        elig_non_fat: bool,
        elig_fat: bool,
    },
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct PartRcHookItem {
    target: PartRcHookTarget,
    drop_tys: Vec<TypeId>,
    is_dyn_pointee: bool,
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct PartRcCallEdge {
    callee: u32,
    target: PartRcHookTarget,
    drop_tys: Vec<TypeId>,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "four independent TrackedSet::All / saturation booleans mirroring NativeRcAuditAcc"
)]
struct PartNativeRcAudit {
    all: bool,
    handles: Vec<TypeId>,
    inners: Vec<TypeId>,
    equiv_edges: Vec<(TypeId, TypeId)>,
    from_vec_deps: Vec<(Option<TypeId>, TypeId)>,
    from_string_deps: Vec<TypeId>,
    raw_map_all: bool,
    raw_map_handles: Vec<TypeId>,
    raw_map_pointees: Vec<TypeId>,
    raw_ptr_cast_edges: Vec<(TypeId, TypeId)>,
    raw_int_to_ptr_pointees: Vec<TypeId>,
    count_obs_all: bool,
    count_obs_handles: Vec<TypeId>,
    count_obs_pointees: Vec<TypeId>,
    intrusive_disq_all: bool,
    intrusive_disq_handles: Vec<TypeId>,
    intrusive_disq_pointees: Vec<TypeId>,
    intrusive_raw_ptr_pointees: Vec<TypeId>,
    whole_struct_mutated_pointees: Vec<TypeId>,
    non_zst_raw_ptr_cast_pointees: Vec<TypeId>,
}

impl PartNativeRcAudit {
    fn from_acc(acc: NativeRcAuditAcc) -> Option<Self> {
        if acc.is_empty() {
            return None;
        }
        let (all, handles) = match acc.disqualified_handles {
            TrackedSet::All => (true, Vec::new()),
            TrackedSet::Exact(s) => (false, s.into_iter().collect()),
        };
        let (raw_map_all, raw_map_handles) = match acc.raw_map_handles {
            TrackedSet::All => (true, Vec::new()),
            TrackedSet::Exact(s) => (false, s.into_iter().collect()),
        };
        let (count_obs_all, count_obs_handles) = match acc.count_observed_handles {
            TrackedSet::All => (true, Vec::new()),
            TrackedSet::Exact(s) => (false, s.into_iter().collect()),
        };
        Some(Self {
            all,
            handles,
            inners: acc.disqualified_inners.into_iter().collect(),
            equiv_edges: acc.equiv_edges.into_iter().collect(),
            from_vec_deps: acc.from_vec_deps.into_iter().collect(),
            from_string_deps: acc.from_string_deps.into_iter().collect(),
            raw_map_all,
            raw_map_handles,
            raw_map_pointees: acc.raw_map_pointees.into_iter().collect(),
            raw_ptr_cast_edges: acc.raw_ptr_cast_edges.into_iter().collect(),
            raw_int_to_ptr_pointees: acc.raw_int_to_ptr_pointees.into_iter().collect(),
            count_obs_all,
            count_obs_handles,
            count_obs_pointees: acc.count_observed_pointees.into_iter().collect(),
            intrusive_disq_all: acc.intrusive_disq_all,
            intrusive_disq_handles: acc.intrusive_disq_handles.into_iter().collect(),
            intrusive_disq_pointees: acc.intrusive_disq_pointees.into_iter().collect(),
            intrusive_raw_ptr_pointees: acc.intrusive_raw_ptr_pointees.into_iter().collect(),
            whole_struct_mutated_pointees: acc.whole_struct_mutated_pointees.into_iter().collect(),
            non_zst_raw_ptr_cast_pointees: acc.non_zst_raw_ptr_cast_pointees.into_iter().collect(),
        })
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
    vtables: Vec<(TypeId, Option<TraitRefKey>, u32)>,
    pub referenced_adt_defs: Vec<DefinitionId>,
    pub referenced_adt_types: Vec<TypeId>,
    pub referenced_non_adt_keys: Vec<NonAdtBoxKey>,
    pub referenced_zst_keys: Vec<ZstKey>,
    pub referenced_arr_vec_types: Vec<TypeId>,
    pub referenced_smi_vec_types: Vec<TypeId>,
    pub referenced_unboxed_box_types: Vec<TypeId>,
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
    /// Per-item `Vec<i32>`/`Vec<u32>` types contained in recursive or `Rc`/`Arc`-shared ADTs
    /// discovered in the item's `TypeTable`.
    smi_arr_adt_contained: BTreeMap<u32, Vec<TypeId>>,
    /// Per-item `Vec<i32>`/`Vec<u32>` types cloned via `Vec::clone`/`[T]::to_vec`.
    smi_arr_cloned: BTreeMap<u32, Vec<TypeId>>,
    /// Per-item `Vec<i32>`/`Vec<u32>` types disqualified from `PACKED_SMI` JS `Array` storage.
    smi_arr_disqualified: BTreeMap<u32, Vec<TypeId>>,
    /// Per-item eligible unboxed `Box<T, Global>` candidates and static drop/pointee metadata.
    unboxed_box_candidates: BTreeMap<u32, Vec<(TypeId, UnboxedBoxMeta)>>,
    /// Per-item `Box<T, Global>` types disqualified from unboxed bare-object lowering.
    unboxed_box_disqualified: BTreeMap<u32, Vec<TypeId>>,
    /// Per-item `Vec<T, Global>` types disqualified from bare JS `Array` erasure.
    bare_arr_disqualified: BTreeMap<u32, Vec<TypeId>>,
    /// `BodySemantic::DropGlue { ty }` items in this partition (`(ty_or_peeled, str_idx)`) so
    /// skipping active `NativeRcDrop` / `NativeRcDecStrong` hooks forwards pointee drop glues.
    drop_glues: Vec<(TypeId, u32)>,
    /// Deduplicated per-`TypeTable` global `Rc`/`Arc`/`Weak` family catalogs in this partition.
    rc_tables: Vec<Vec<RcFamilyEntry>>,
    /// Maps `local_item_idx` -> index into `self.rc_tables` for items whose `TypeTable` contains
    /// at least one global `Rc`/`Arc`/`Weak` handle.
    item_rc_table: BTreeMap<u32, u32>,
    /// Per-item `NativeRc*`/`NativeWeak*` hook classification and forwarded drop-glue types.
    item_rc_hooks: BTreeMap<u32, PartRcHookItem>,
    /// Per-item JIR call edges invoking `NativeRc*`/`NativeWeak*` hooks.
    item_rc_call_edges: BTreeMap<u32, Vec<PartRcCallEdge>>,
    /// Per-item `NativeRc` layout-escape disqualifications, coercion equivalence edges, and
    /// deferred `NativeRcFromVec` / `NativeRcFromString` dependencies.
    native_rc_audit: BTreeMap<u32, PartNativeRcAudit>,
    /// Trait-object principal `DefinitionId`s referenced anywhere in this partition's `TypeTable`s
    /// (for narrow Stage 2 cache hashing of `HeapPlanExt::noop_drop_dyn_principals`).
    pub referenced_dyn_principals: Vec<DefinitionId>,
    /// Monomorphized `TypeKind::Dynamic` `TypeId`s referenced anywhere in this partition's
    /// `TypeTable`s (for narrow Stage 2 cache hashing of `HeapPlanExt::noop_drop_dyn_tys`).
    pub referenced_dyn_tys: Vec<TypeId>,
    /// Per-item closed-world `dyn Trait` drop-freeness hazard facts for JIR functions and statics.
    dyn_drop_funcs: BTreeMap<u32, DynDropFuncFacts>,
    /// Per-item closed-world `dyn Trait` vtable drop dependencies and supertrait vtable names
    /// (indexed into `self.str_pool`).
    dyn_drop_vtables: BTreeMap<u32, DynDropVtableFact<u32>>,
    /// Per-item identity-free array parameter summaries keyed by item index in `self.items`.
    id_free_array_params: BTreeMap<u32, Vec<PartFieldRefParamSummary>>,
}

impl PartitionHeapFacts {
    /// Approximate heap memory footprint for bounded daemon RAM LRU accounting.
    pub(crate) fn estimated_bytes(&self) -> usize {
        let mut total = std::mem::size_of::<Self>()
            .saturating_add(self.str_pool.len().saturating_mul(48))
            .saturating_add(
                self.items
                    .len()
                    .saturating_mul(std::mem::size_of::<ItemHeapFact>() + 128),
            )
            .saturating_add(self.vtables.len().saturating_mul(32))
            .saturating_add(self.referenced_adt_defs.len().saturating_mul(16))
            .saturating_add(self.referenced_adt_types.len().saturating_mul(8))
            .saturating_add(self.referenced_non_adt_keys.len().saturating_mul(48))
            .saturating_add(self.referenced_zst_keys.len().saturating_mul(24))
            .saturating_add(self.referenced_arr_vec_types.len().saturating_mul(8))
            .saturating_add(self.referenced_smi_vec_types.len().saturating_mul(8))
            .saturating_add(self.referenced_unboxed_box_types.len().saturating_mul(8))
            .saturating_add(self.ptr_world_items.len().saturating_mul(256));
        for s in &self.str_pool {
            total = total.saturating_add(s.as_str().len());
        }
        total.max(1)
    }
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
