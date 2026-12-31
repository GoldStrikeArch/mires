//! Dense u32-indexed whole-program reachability graph and byte-view solver over merged
//! [`PartitionHeapFacts`].

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use mires_object::jir::semantic::{DefinitionId, StandardOperation};
use mires_object::jir::types::TypeId;
use mires_object::object::ItemKind;

use crate::analysis::byte_views::{
    solve_catch_unwind_trampolines, solve_raw_alloc_initialized, ByteViewHazard, ByteViewPlan,
    RawAllocFnSummary,
};
use crate::analysis::reach::{self, InterceptedOpPolicy};
use crate::fast_hash::{LookupMap, LookupSet};
use crate::item::JsName;
use crate::opts::Opts;
use crate::plan::native_types::NativeBody;

use super::{
    HeapCalleeGuard, ItemHeapFact, PartRcHookTarget, PartitionHeapFacts, FLAG_FB_BOXES,
    FLAG_FB_BYTE_RETYPE, FLAG_FB_RAW_ALLOC, FLAG_HAS_BYTE_RETYPE_CANDIDATE, FLAG_HAS_INT_TO_PTR,
    FLAG_HAS_MIXED_SCALAR_RETYPE, FLAG_HAS_OVER_ALIGNED, FLAG_HAS_PTR_MASK_OR_BITOP,
    FLAG_HAS_RC_RETYPE, FLAG_NATIVE_STR_CAPACITY, FLAG_NATIVE_STR_FROM_VEC,
    FLAG_NATIVE_STR_INTO_BYTES, FLAG_NATIVE_VEC_FROM_RAW_PARTS, FLAG_USES_STRING_INTERNALS,
    FLAG_USES_VEC_INTERNALS, FLAG_WEAK_GETRANDOM_FALLBACK,
};
use crate::analysis::heap::native_rc::RcFamilyEntry;
use crate::analysis::heap::{debug_verbose, is_raw_alloc_shim_name, HeapReachFlags};

/// Immutable dense reachability context shared across JIR and fallback item visitors.
struct DenseReachEnv<'a> {
    facts: &'a [&'a PartitionHeapFacts],
    index: &'a DenseHeapIndex<'a>,
    policy: InterceptedOpPolicy,
    disqualified_vecs: &'a BTreeSet<TypeId>,
    disqualified_rcs: &'a BTreeSet<TypeId>,
    retyped_rc_types: &'a BTreeSet<TypeId>,
}

impl<'a> DenseReachEnv<'a> {
    fn visit_fallback_item(
        &self,
        idx: u32,
        next_non_rc: bool,
        scratch: &mut DenseReachScratch,
        flags: &mut HeapReachFlags,
    ) {
        let item = &self.index.items[idx as usize];
        let fact = item.fact;
        let str_map = &self.index.part_str_maps[item.part_idx as usize];
        if fact.has_flag(FLAG_WEAK_GETRANDOM_FALLBACK) {
            return;
        }
        if fact.has_flag(FLAG_FB_RAW_ALLOC) {
            flags.raw_alloc_reach.record(next_non_rc);
        }
        if !scratch.scanned_fallbacks[idx as usize] {
            scratch.scanned_fallbacks[idx as usize] = true;
            scratch.fallback_items_list.push(idx);
            if fact.kind == ItemKind::Fn {
                flags.set(HeapReachFlags::HAS_FALLBACK_FN);
                flags.set_if(
                    HeapReachFlags::HAS_FALLBACK_BYTE_RETYPE,
                    fact.has_flag(FLAG_FB_BYTE_RETYPE),
                );
                flags.set_if(
                    HeapReachFlags::NATIVE_STR_INTO_BYTES,
                    fact.has_flag(FLAG_NATIVE_STR_INTO_BYTES),
                );
                flags.set_if(
                    HeapReachFlags::NATIVE_STR_FROM_VEC,
                    fact.has_flag(FLAG_NATIVE_STR_FROM_VEC),
                );
                flags.set_if(
                    HeapReachFlags::NATIVE_STR_CAPACITY,
                    fact.has_flag(FLAG_NATIVE_STR_CAPACITY),
                );
                flags.set_if(
                    HeapReachFlags::NATIVE_VEC_FROM_RAW_PARTS,
                    fact.has_flag(FLAG_NATIVE_VEC_FROM_RAW_PARTS),
                );
                flags.set_if(
                    HeapReachFlags::RC_RETYPE_REACHABLE,
                    fact.has_flag(FLAG_HAS_RC_RETYPE),
                );
            }
            flags.set_if(
                HeapReachFlags::HAS_INT_TO_PTR,
                fact.has_flag(FLAG_HAS_INT_TO_PTR),
            );
            flags.set_if(
                HeapReachFlags::W2_PTR_MASK_OR_BITOP,
                fact.has_flag(FLAG_HAS_PTR_MASK_OR_BITOP),
            );
            flags.set_if(
                HeapReachFlags::W2_OVER_ALIGNED,
                fact.has_flag(FLAG_HAS_OVER_ALIGNED),
            );
            flags.set_if(
                HeapReachFlags::W2_MIXED_SCALAR_RETYPE,
                fact.has_flag(FLAG_HAS_MIXED_SCALAR_RETYPE),
            );
            flags.set_if(
                HeapReachFlags::HAS_FALLBACK_BOXES,
                fact.has_flag(FLAG_FB_BOXES),
            );
            if self.policy.native_string()
                && fact.kind == ItemKind::Fn
                && fact.has_flag(FLAG_USES_STRING_INTERNALS)
            {
                flags.set(HeapReachFlags::STRING_INTERNALLY_ACCESSED);
            }
            if self.policy.native_vec()
                && fact.kind == ItemKind::Fn
                && fact.has_flag(FLAG_USES_VEC_INTERNALS)
            {
                flags.set(HeapReachFlags::VEC_INTERNALLY_ACCESSED);
            }
        }
        let fallback_policy = self.policy.with_typed_heap(false);
        for &r_str in &fact.item_refs {
            let target = str_map[r_str as usize] & TARGET_IDX_MASK;
            if target == TARGET_NONE {
                continue;
            }
            let ref_item = &self.index.items[target as usize];
            let ref_fact = ref_item.fact;
            if dense_skips_hook_item(
                self.facts,
                self.index,
                ref_item,
                fallback_policy,
                self.disqualified_vecs,
                Some(self.disqualified_rcs),
                self.retyped_rc_types,
            ) {
                enqueue_skipped_rc_drop_item_glues(self.facts, self.index, ref_item, scratch);
                continue;
            }
            if self.policy.native_string() && ref_fact.is_string_drop_glue() {
                continue;
            }
            if self.policy.native_vec()
                && ref_fact.is_noop_vec_drop(self.policy.native_string())
                && !dense_item_vec_disqualified(self.facts, ref_item, self.disqualified_vecs)
            {
                continue;
            }
            enqueue_two_color(&mut scratch.color, &mut scratch.queue, target, next_non_rc);
        }
    }

    fn record_first_jir_visit_flags(
        &self,
        item: &IndexedItem<'_>,
        fact: &ItemHeapFact,
        flags: &mut HeapReachFlags,
    ) {
        flags.set_if(
            HeapReachFlags::NATIVE_VEC_FROM_RAW_PARTS,
            fact.has_flag(FLAG_NATIVE_VEC_FROM_RAW_PARTS),
        );
        flags.set_if(
            HeapReachFlags::NATIVE_STR_INTO_BYTES,
            fact.has_flag(FLAG_NATIVE_STR_INTO_BYTES),
        );
        flags.set_if(
            HeapReachFlags::NATIVE_STR_FROM_VEC,
            fact.has_flag(FLAG_NATIVE_STR_FROM_VEC),
        );
        flags.set_if(
            HeapReachFlags::NATIVE_STR_CAPACITY,
            fact.has_flag(FLAG_NATIVE_STR_CAPACITY),
        );
        flags.set_if(
            HeapReachFlags::RC_RETYPE_REACHABLE,
            fact.has_flag(FLAG_HAS_RC_RETYPE),
        );
        flags.set_if(
            HeapReachFlags::HAS_INT_TO_PTR,
            fact.has_flag(FLAG_HAS_INT_TO_PTR),
        );
        flags.set_if(
            HeapReachFlags::HAS_FALLBACK_BYTE_RETYPE,
            fact.has_flag(FLAG_FB_BYTE_RETYPE),
        );
        flags.set_if(
            HeapReachFlags::W2_PTR_MASK_OR_BITOP,
            fact.has_flag(FLAG_HAS_PTR_MASK_OR_BITOP),
        );
        flags.set_if(
            HeapReachFlags::W2_OVER_ALIGNED,
            fact.has_flag(FLAG_HAS_OVER_ALIGNED),
        );
        flags.set_if(
            HeapReachFlags::W2_MIXED_SCALAR_RETYPE,
            fact.has_flag(FLAG_HAS_MIXED_SCALAR_RETYPE),
        );
        if self.policy.native_string() && fact.has_flag(FLAG_USES_STRING_INTERNALS) {
            if debug_verbose() {
                eprintln!("[heap.part.str_int] name={}", item.name.as_str());
            }
            flags.set(HeapReachFlags::STRING_INTERNALLY_ACCESSED);
        }
        if self.policy.native_vec() && fact.has_flag(FLAG_USES_VEC_INTERNALS) {
            if debug_verbose() {
                eprintln!("[heap.part.vec_int] name={}", item.name.as_str());
            }
            flags.set(HeapReachFlags::VEC_INTERNALLY_ACCESSED);
        }
    }

    fn visit_jir_func_item(
        &self,
        idx: u32,
        item: &IndexedItem<'_>,
        next_non_rc: bool,
        scratch: &mut DenseReachScratch,
        flags: &mut HeapReachFlags,
    ) {
        let fact = item.fact;
        let str_map = &self.index.part_str_maps[item.part_idx as usize];
        let jir_slot = &mut scratch.reachable_jir[idx as usize];
        let is_first_jir_visit = *jir_slot == 0;
        if is_first_jir_visit {
            scratch.reachable_jir_list.push(idx);
            self.record_first_jir_visit_flags(item, fact, flags);
        }
        if next_non_rc {
            *jir_slot = 2;
            flags.set_if(
                HeapReachFlags::ANY_BYTE_RETYPE_CANDIDATE,
                fact.has_flag(FLAG_HAS_BYTE_RETYPE_CANDIDATE),
            );
        } else if is_first_jir_visit {
            *jir_slot = 1;
        }

        for &edge in &fact.jir_callees {
            let resolved = str_map[edge.callee as usize];
            let target = resolved & TARGET_IDX_MASK;
            if is_first_jir_visit && edge.guard == HeapCalleeGuard::Always && target != TARGET_NONE
            {
                if let Some(std_op) = self.index.items[target as usize].fact.std_op {
                    match std_op {
                        StandardOperation::NativeVecFromRawParts => {
                            flags.set(HeapReachFlags::NATIVE_VEC_FROM_RAW_PARTS);
                        }
                        StandardOperation::NativeStrIntoBytes => {
                            flags.set(HeapReachFlags::NATIVE_STR_INTO_BYTES);
                        }
                        StandardOperation::NativeStrFromVec => {
                            flags.set(HeapReachFlags::NATIVE_STR_FROM_VEC);
                        }
                        StandardOperation::NativeStrCapacity => {
                            flags.set(HeapReachFlags::NATIVE_STR_CAPACITY);
                        }
                        _ => {}
                    }
                }
            }
            let edge_skipped = if target != TARGET_NONE {
                let target_item = &self.index.items[target as usize];
                match edge.guard {
                    HeapCalleeGuard::StandardCall(op) => {
                        self.policy.skips_hook_in_reachability(op)
                            && !(crate::analysis::ptr_world::is_vec_op_for_heap(op)
                                && dense_item_vec_disqualified(
                                    self.facts,
                                    target_item,
                                    self.disqualified_vecs,
                                ))
                            && !(matches!(
                                op,
                                StandardOperation::RcAllocSlice | StandardOperation::ArcAllocSlice
                            ) && dense_item_rc_retyped(
                                self.facts,
                                target_item,
                                self.retyped_rc_types,
                            ))
                    }
                    HeapCalleeGuard::VecResizeTa => {
                        self.policy.native_vec()
                            && !dense_item_vec_disqualified(
                                self.facts,
                                target_item,
                                self.disqualified_vecs,
                            )
                    }
                    HeapCalleeGuard::DropMask(_) => {
                        edge.guard.is_skipped(self.policy)
                            && !dense_item_vec_disqualified(
                                self.facts,
                                target_item,
                                self.disqualified_vecs,
                            )
                    }
                    HeapCalleeGuard::Always => false,
                }
            } else {
                edge.guard.is_skipped(self.policy)
            };
            if edge_skipped {
                continue;
            }
            if target != TARGET_NONE {
                let target_item = &self.index.items[target as usize];
                let target_fact = target_item.fact;
                if self.policy.native_string() && target_fact.is_string_drop_glue() {
                    continue;
                }
                if self.policy.native_vec()
                    && target_fact.is_noop_vec_drop(self.policy.native_string())
                    && !dense_item_vec_disqualified(self.facts, target_item, self.disqualified_vecs)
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
        if let Some(rc_edges) = self.facts[item.part_idx as usize]
            .item_rc_call_edges
            .get(&item.local_idx)
        {
            for edge in rc_edges {
                if self.policy.native_rc()
                    && dense_hook_target_is_native_rc(
                        self.index,
                        edge.target,
                        self.policy.fat_str(),
                        Some(self.disqualified_rcs),
                    )
                {
                    enqueue_rc_drop_tys(self.index, &edge.drop_tys, scratch);
                    continue;
                }
                let resolved = str_map[edge.callee as usize];
                let target = resolved & TARGET_IDX_MASK;
                if target != TARGET_NONE {
                    let target_item = &self.index.items[target as usize];
                    let target_fact = target_item.fact;
                    if self.policy.native_string() && target_fact.is_string_drop_glue() {
                        continue;
                    }
                    if self.policy.native_vec()
                        && target_fact.is_noop_vec_drop(self.policy.native_string())
                        && !dense_item_vec_disqualified(
                            self.facts,
                            target_item,
                            self.disqualified_vecs,
                        )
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
        }
        for query in &fact.unsize_vtable_queries {
            if let Some(&target) = self.index.vtables.get(query) {
                if target != TARGET_NONE {
                    enqueue_two_color(&mut scratch.color, &mut scratch.queue, target, next_non_rc);
                }
            }
        }
        self.enqueue_jir_item_refs(item, str_map, next_non_rc, scratch);
    }

    fn enqueue_jir_item_refs(
        &self,
        item: &IndexedItem<'_>,
        str_map: &[u32],
        next_non_rc: bool,
        scratch: &mut DenseReachScratch,
    ) {
        let fact = item.fact;
        let in_rc_or_sync = fact.is_rc_or_sync();
        let in_alloc_global_impl = fact.is_global_alloc_impl();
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
            let ref_item = &self.index.items[target as usize];
            let ref_fact = ref_item.fact;
            if dense_skips_hook_item(
                self.facts,
                self.index,
                ref_item,
                self.policy,
                self.disqualified_vecs,
                Some(self.disqualified_rcs),
                self.retyped_rc_types,
            ) {
                enqueue_skipped_rc_drop_item_glues(self.facts, self.index, ref_item, scratch);
                continue;
            }
            if self.policy.native_string() && ref_fact.is_string_drop_glue() {
                continue;
            }
            if self.policy.native_vec()
                && ((ref_fact.is_noop_vec_drop(self.policy.native_string())
                    && !dense_item_vec_disqualified(self.facts, ref_item, self.disqualified_vecs))
                    || (fact.is_global_vec_drop_glue()
                        && !dense_item_vec_disqualified(self.facts, item, self.disqualified_vecs)
                        && ref_fact.is_raw_vec_drop_glue()))
            {
                continue;
            }
            if self.policy.typed_heap()
                && ref_fact.is_global_alloc_impl()
                && !in_rc_or_sync
                && !in_alloc_global_impl
            {
                continue;
            }
            if self.policy.typed_heap() && (resolved & TARGET_RAW_ALLOC_BIT) != 0 {
                continue;
            }
            enqueue_two_color(&mut scratch.color, &mut scratch.queue, target, next_non_rc);
        }
    }

    fn run(&self, scratch: &mut DenseReachScratch) -> HeapReachFlags {
        for &seed in &self.index.seeds {
            enqueue_two_color(&mut scratch.color, &mut scratch.queue, seed, true);
        }
        let has_native = !self.index.native_bodies.is_empty();
        let pop_policy = self.policy.with_typed_heap(false);
        let mut flags = HeapReachFlags::default();

        while let Some((idx, from_non_rc)) = scratch.queue.pop_front() {
            if has_native {
                if let Some(nb) = self.index.native_bodies.get(&idx) {
                    flags.set_if(HeapReachFlags::HAS_INT_TO_PTR, nb.has_resolve_addr);
                    flags.set_if(
                        HeapReachFlags::W2_PTR_MASK_OR_BITOP,
                        nb.has_ptr_mask_or_bitop,
                    );
                    for &target in &nb.targets {
                        enqueue_two_color(
                            &mut scratch.color,
                            &mut scratch.queue,
                            target,
                            from_non_rc,
                        );
                    }
                    continue;
                }
            }
            let item = &self.index.items[idx as usize];
            let fact = item.fact;
            if fact.kind == ItemKind::Alloc {
                if item.is_raw_alloc_shim {
                    flags.raw_alloc_reach.record(from_non_rc);
                }
                continue;
            }
            if dense_skips_hook_item(
                self.facts,
                self.index,
                item,
                pop_policy,
                self.disqualified_vecs,
                Some(self.disqualified_rcs),
                self.retyped_rc_types,
            ) {
                enqueue_skipped_rc_drop_item_glues(self.facts, self.index, item, scratch);
                continue;
            }
            if (self.policy.native_string() && fact.is_string_drop_glue())
                || (self.policy.native_vec()
                    && fact.is_noop_vec_drop(self.policy.native_string())
                    && !dense_item_vec_disqualified(self.facts, item, self.disqualified_vecs))
            {
                continue;
            }

            let next_non_rc = if fact.is_rc_or_sync() {
                false
            } else if fact.is_global_alloc_impl() || fact.is_drop_glue() {
                from_non_rc
            } else {
                true
            };
            if fact.is_jir_func() {
                self.visit_jir_func_item(idx, item, next_non_rc, scratch, &mut flags);
            } else {
                self.visit_fallback_item(idx, next_non_rc, scratch, &mut flags);
            }
        }
        flags
    }
}

pub(super) fn run_partition_heap_reachability_dense(
    facts: &[&PartitionHeapFacts],
    index: &DenseHeapIndex<'_>,
    policy: InterceptedOpPolicy,
    disqualified_vecs: &BTreeSet<TypeId>,
    disqualified_rcs: &BTreeSet<TypeId>,
    retyped_rc_types: &BTreeSet<TypeId>,
    scratch: &mut DenseReachScratch,
) -> HeapReachFlags {
    DenseReachEnv {
        facts,
        index,
        policy,
        disqualified_vecs,
        disqualified_rcs,
        retyped_rc_types,
    }
    .run(scratch)
}

// -------------------------------------------------------------------------------------------
// Whole-program deterministic solver from merged PartitionHeapFacts (dense u32 indexing)
// -------------------------------------------------------------------------------------------

pub(super) const TARGET_NONE: u32 = 0x7FFF_FFFF;
pub(super) const TARGET_RAW_ALLOC_BIT: u32 = 1 << 31;
pub(super) const TARGET_IDX_MASK: u32 = 0x7FFF_FFFF;

#[inline]
fn is_raw_alloc_shim_fast(name: &str) -> bool {
    name.contains("__rust_") && is_raw_alloc_shim_name(name)
}

pub(super) struct IndexedItem<'a> {
    pub(super) name: &'a JsName,
    pub(super) fact: &'a ItemHeapFact,
    pub(super) part_idx: u32,
    pub(super) local_idx: u32,
    pub(super) is_raw_alloc_shim: bool,
}

pub(super) struct NativeBodyResolved {
    has_resolve_addr: bool,
    has_ptr_mask_or_bitop: bool,
    targets: Vec<u32>,
}

pub(super) struct DenseHeapIndex<'a> {
    pub(super) items: Vec<IndexedItem<'a>>,
    pub(super) seeds: Vec<u32>,
    pub(super) vtables: LookupMap<(TypeId, Option<mires_object::jir::semantic::TraitRefKey>), u32>,
    pub(super) addr_free_vtables: LookupMap<(TypeId, Option<DefinitionId>), u32>,
    pub(super) drop_glue_by_ty: LookupMap<TypeId, u32>,
    pub(super) rc_catalog: LookupMap<TypeId, RcFamilyEntry>,
    pub(super) rc_handles_by_pointee: LookupMap<TypeId, Vec<TypeId>>,
    pub(super) part_str_maps: Vec<Vec<u32>>,
    part_str_pools: Vec<&'a [JsName]>,
    pub(super) native_bodies: LookupMap<u32, NativeBodyResolved>,
}

impl<'a> DenseHeapIndex<'a> {
    pub(super) fn build(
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
        let mut name_to_item: LookupMap<&'a str, u32> = LookupMap::with_capacity(total_items);
        let extra_roots: LookupSet<&str> = if opts.roots().is_empty() {
            LookupSet::new()
        } else {
            let mut set = LookupSet::with_capacity(opts.roots().len());
            set.extend(opts.roots().iter().map(String::as_str));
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

        let mut vtables: LookupMap<
            (TypeId, Option<mires_object::jir::semantic::TraitRefKey>),
            u32,
        > = LookupMap::with_capacity(total_vtables);
        let mut addr_free_vtables: LookupMap<(TypeId, Option<DefinitionId>), u32> =
            LookupMap::with_capacity(total_vtables);
        for &part in facts {
            let str_pool = &part.str_pool;
            for &(concrete, principal, vname_idx) in &part.vtables {
                let vname = str_pool[vname_idx as usize].as_str();
                let resolved = name_to_item.get(vname).copied().unwrap_or(TARGET_NONE);
                vtables.entry((concrete, principal)).or_insert(resolved);
                let coarse_principal = principal.map(mires_object::jir::semantic::TraitRefKey::def);
                addr_free_vtables
                    .entry((concrete, coarse_principal))
                    .and_modify(|existing| {
                        // Multiple distinct generic-trait vtables sharing `(concrete, def)`
                        // fail closed strictly for coarse `DefinitionId`-keyed `addr_free`
                        // queries, without dropping exact `TraitRefKey` reachability in `vtables`.
                        if *existing != resolved {
                            *existing = TARGET_NONE;
                        }
                    })
                    .or_insert(resolved);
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

        let mut resolved_native: LookupMap<u32, NativeBodyResolved> = LookupMap::new();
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

        let mut drop_glue_by_ty: LookupMap<TypeId, u32> = LookupMap::new();
        let mut rc_catalog: LookupMap<TypeId, RcFamilyEntry> = LookupMap::new();
        let mut rc_handles_by_pointee: LookupMap<TypeId, Vec<TypeId>> = LookupMap::new();
        for &part in facts {
            let str_pool = &part.str_pool;
            for &(ty, gname_idx) in &part.drop_glues {
                let gname = str_pool[gname_idx as usize].as_str();
                if let Some(&gidx) = name_to_item.get(gname) {
                    drop_glue_by_ty.entry(ty).or_insert(gidx);
                }
            }
            for entries in &part.rc_tables {
                for &entry in entries {
                    if let std::collections::hash_map::Entry::Vacant(e) =
                        rc_catalog.entry(entry.handle_ty)
                    {
                        e.insert(entry);
                        rc_handles_by_pointee
                            .entry(entry.pointee_ty)
                            .or_default()
                            .push(entry.handle_ty);
                        if entry.peeled_pointee_ty != entry.pointee_ty {
                            rc_handles_by_pointee
                                .entry(entry.peeled_pointee_ty)
                                .or_default()
                                .push(entry.handle_ty);
                        }
                    }
                }
            }
        }

        let part_str_pools: Vec<&'a [JsName]> =
            facts.iter().map(|part| part.str_pool.as_slice()).collect();

        Self {
            items,
            seeds,
            vtables,
            addr_free_vtables,
            drop_glue_by_ty,
            rc_catalog,
            rc_handles_by_pointee,
            part_str_maps,
            part_str_pools,
            native_bodies: resolved_native,
        }
    }
}

pub(super) fn solve_byte_views_from_index(index: &DenseHeapIndex<'_>) -> ByteViewPlan {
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
            if hazards.raw_byte_derefs() {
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

    if !hazards.raw_alloc_candidate() && !hazards.has_catch_unwind_checks() {
        return hazards.into_plan();
    }
    if hazards.raw_alloc_candidate() && hazards.scalar_byte_views() {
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

    if hazards.has_catch_unwind_checks()
        && !solve_catch_unwind_trampolines(summaries.iter().map(|(n, s)| (*n, s)))
    {
        return ByteViewPlan::RawByteDerefs;
    }
    if !hazards.raw_alloc_candidate() {
        return hazards.into_plan();
    }

    if solve_raw_alloc_initialized(summaries.iter().map(|(n, s)| (*n, s)), &blocked) {
        ByteViewPlan::RawByteInitialized
    } else {
        ByteViewPlan::RawByteDerefs
    }
}

pub(super) struct DenseReachScratch {
    pub(super) color: Vec<u8>,
    pub(super) reachable_jir: Vec<u8>,
    pub(super) scanned_fallbacks: Vec<bool>,
    pub(super) queue: VecDeque<(u32, bool)>,
    pub(super) reachable_jir_list: Vec<u32>,
    pub(super) fallback_items_list: Vec<u32>,
}

impl DenseReachScratch {
    pub(super) fn new(n_items: usize, seed_cap: usize) -> Self {
        Self {
            color: vec![0; n_items],
            reachable_jir: vec![0; n_items],
            scanned_fallbacks: vec![false; n_items],
            queue: VecDeque::with_capacity(seed_cap.max(64)),
            reachable_jir_list: Vec::with_capacity(n_items / 2),
            fallback_items_list: Vec::new(),
        }
    }

    pub(super) fn reset(&mut self) {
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

fn dense_hook_target_is_native_rc(
    index: &DenseHeapIndex<'_>,
    target: PartRcHookTarget,
    fat_str: bool,
    disqualified_rcs: Option<&BTreeSet<TypeId>>,
) -> bool {
    let Some(exact) = disqualified_rcs else {
        return false;
    };
    match target {
        PartRcHookTarget::Handle(handle_ty) => {
            if exact.contains(&handle_ty) {
                return false;
            }
            index
                .rc_catalog
                .get(&handle_ty)
                .is_some_and(|e| e.is_eligible(fat_str))
        }
        PartRcHookTarget::Pointee {
            pointee_ty,
            peeled_pointee_ty,
            elig_non_fat,
            elig_fat,
        } => {
            if !(if fat_str { elig_fat } else { elig_non_fat }) {
                return false;
            }
            if exact.is_empty() {
                return true;
            }
            if let Some(handles) = index.rc_handles_by_pointee.get(&pointee_ty) {
                if handles.iter().any(|h| exact.contains(h)) {
                    return false;
                }
            }
            if peeled_pointee_ty != pointee_ty {
                if let Some(handles) = index.rc_handles_by_pointee.get(&peeled_pointee_ty) {
                    if handles.iter().any(|h| exact.contains(h)) {
                        return false;
                    }
                }
            }
            true
        }
    }
}

fn enqueue_rc_drop_tys(
    index: &DenseHeapIndex<'_>,
    drop_tys: &[TypeId],
    scratch: &mut DenseReachScratch,
) {
    for &ty in drop_tys {
        if let Some(&glue_idx) = index.drop_glue_by_ty.get(&ty) {
            enqueue_two_color(&mut scratch.color, &mut scratch.queue, glue_idx, true);
        }
    }
}

fn enqueue_skipped_rc_drop_item_glues(
    facts: &[&PartitionHeapFacts],
    index: &DenseHeapIndex<'_>,
    item: &IndexedItem<'_>,
    scratch: &mut DenseReachScratch,
) {
    if let Some(hook) = facts[item.part_idx as usize]
        .item_rc_hooks
        .get(&item.local_idx)
    {
        enqueue_rc_drop_tys(index, &hook.drop_tys, scratch);
    }
}

pub(super) fn dense_skips_hook_item(
    facts: &[&PartitionHeapFacts],
    index: &DenseHeapIndex<'_>,
    item: &IndexedItem<'_>,
    policy: InterceptedOpPolicy,
    disqualified_vecs: &BTreeSet<TypeId>,
    disqualified_rcs: Option<&BTreeSet<TypeId>>,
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
    if op.is_native_rc_or_weak() {
        let Some(hook) = facts[item.part_idx as usize]
            .item_rc_hooks
            .get(&item.local_idx)
        else {
            return false;
        };
        return dense_hook_target_is_native_rc(
            index,
            hook.target,
            policy.fat_str(),
            disqualified_rcs,
        );
    }
    !(matches!(
        op,
        StandardOperation::RcAllocSlice | StandardOperation::ArcAllocSlice
    ) && dense_item_rc_retyped(facts, item, retyped_rc_types))
}
