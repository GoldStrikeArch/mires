//! Per-partition item scanner producing [`PartitionHeapFacts`] without decoding sibling partitions.

use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::ControlFlow;
use std::sync::Arc;

use crate::jir::decline::Decline;
use mires_jir_ssa::repr::{Func, OpKind, RCallee};
use mires_object::item::AllocatorProvider;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    Body, BodySemantic, CallSemantic, CastKind, ConstTree, DefinitionId, DropGlue,
    StandardOperation,
};
use mires_object::jir::types::{AdtKind, BoundaryKind, RepresentationCandidate, TypeId, TypeKind};
use mires_object::object::ItemKind;

use crate::analysis::byte_views::{
    analyze_func_for_partition_with_raw_alloc, collect_unsize_vtable_keys,
    intrinsic_never_uses_fallback, reachable_blocks,
};
use crate::analysis::ptr_world::{
    extract_single_item_ptr_world, PtrSkipContext, PtrWorldPartitionSummary,
};
use crate::analysis::reach::InterceptedOpPolicy;
use crate::analysis::std_index::{visit_const_tree_refs, ConstTreeRef};
use crate::fast_hash::LookupMap;
use crate::item::{JsName, LinkItem};
use crate::lower::js::value;
use crate::plan::pod_flat::PodFlatPlan;
use crate::ptr_key::{InternsKey, TypeTableKey};

use super::{
    CompactBoxScanAcc, CompactBoxedSet, HeapCalleeEdge, HeapCalleeGuard, ItemHeapFact,
    PartAddrFreeParamSummary, PartFieldRefCallDep, PartFieldRefParamSummary, PartNativeRcAudit,
    PartOffset0ParamSummary, PartPendingFieldSlotBorrow, PartRawAllocSummary, PartRcCallEdge,
    PartRcHookItem, PartRcHookTarget, PartitionHeapFacts, DROP_SKIP_NSTR, DROP_SKIP_NVEC,
    DROP_SKIP_NVEC_NSTR, FLAG_BV_BYTE_UNSCALE_CAST, FLAG_BV_CATCH_UNWIND_CHECKS,
    FLAG_BV_RAW_ALLOC_CANDIDATE, FLAG_BV_RAW_BYTE_DEREFS, FLAG_BV_SCALAR_BYTE_VIEWS, FLAG_FB_BOXES,
    FLAG_FB_BYTE_RETYPE, FLAG_FB_RAW_ALLOC, FLAG_FB_SATURATE_NATIVE_RC,
    FLAG_FB_SATURATE_PACKED_ARR, FLAG_FB_SATURATE_UNBOXED_BOX, FLAG_HAS_BYTE_RETYPE_CANDIDATE,
    FLAG_HAS_FUNC_ENTRY, FLAG_HAS_INT_TO_PTR, FLAG_HAS_MIXED_SCALAR_RETYPE, FLAG_HAS_OVER_ALIGNED,
    FLAG_HAS_PTR_MASK_OR_BITOP, FLAG_HAS_RC_RETYPE, FLAG_HAS_REACT_MEMO_ANCHOR, FLAG_IS_DROP_GLUE,
    FLAG_IS_GLOBAL_ALLOC_IMPL, FLAG_IS_GLOBAL_VEC_DROP_GLUE, FLAG_IS_JIR_FUNC,
    FLAG_IS_NOOP_VEC_DROP_NSTR_FALSE, FLAG_IS_NOOP_VEC_DROP_NSTR_TRUE, FLAG_IS_RAW_VEC_DROP_GLUE,
    FLAG_IS_RC_OR_SYNC, FLAG_IS_ROOT, FLAG_IS_STRING_DROP_GLUE, FLAG_NATIVE_STR_CAPACITY,
    FLAG_NATIVE_STR_FROM_VEC, FLAG_NATIVE_STR_INTO_BYTES, FLAG_NATIVE_VEC_FROM_RAW_PARTS,
    FLAG_USES_STRING_INTERNALS, FLAG_USES_VEC_INTERNALS, FLAG_WEAK_GETRANDOM_FALLBACK,
};
use crate::analysis::heap::addr_free::{
    extract_func_addr_free_ref_param_summaries, extract_func_offset0_only_param_summaries,
    extract_vtable_addr_free_param_summaries, AddrFreeParamSummary,
};
use crate::analysis::heap::boxes::{
    extract_func_field_ref_param_summaries, scan_func_for_boxes_partition, zst_key_of, BoxScanAcc,
    BoxScanEnv, FieldRefParamSummary, PendingFieldSlotBorrow,
};
use crate::analysis::heap::containers::{
    arr_global_vec_ty, bare_eligible_vec_ty, collect_adt_contained_smi_vecs,
    collect_embedded_arr_vecs, collect_embedded_smi_vecs, collect_unowned_vec_consumers,
    collect_vec_internals_uses, drop_targets_native_string, drop_targets_noop_native_vec,
    func_uses_string_internals, is_global_vec_drop_glue, is_noop_global_vec_drop_glue,
    is_raw_vec_drop_glue, is_string_drop_glue, rc_alloc_slice_item_tys, scan_func_dyn_drop_facts,
    scan_func_for_bare_arr_vecs_cached, scan_func_for_packed_arr_vecs_cached,
    scan_func_for_smi_arr_vecs_cached, scan_static_dyn_drop_facts, scan_vtable_dyn_drop_fact,
    smi_i32_u32_vec_ty, vec_item_ty, vec_method_intercept, DynDropFuncFacts, DynDropVtableFact,
    EmbeddedArrVecCache, EmbeddedSmiVecCache, VecMethodIntercept,
};
use crate::analysis::heap::isolation::{
    collect_func_rc_retyped_types, func_has_byte_retype_candidate, func_has_unsized_dyn_byte_access,
};
use crate::analysis::heap::native_rc::{
    classify_native_rc_call_target, classify_native_rc_hook_item, collect_rc_family_entries,
    native_rc_drop_elem_tys, native_rc_drop_item_elem_tys, pointee_is_native_rc_eligible,
    scan_const_tree_for_native_rc, scan_func_for_native_rc_core, NativeRcAuditAcc,
    NativeRcHookTarget, RcFamilyEntry,
};
use crate::analysis::heap::unboxed_box::{
    collect_embedded_global_boxes, is_global_box_ty, scan_func_for_unboxed_boxes_cached,
    EmbeddedGlobalBoxCache, UnboxedBoxMeta, UnboxedBoxScanOut,
};
use crate::analysis::heap::{
    dead_inline_intrinsic_fallbacks, is_global_alloc_impl_item, is_rc_or_sync_item, item_std_op,
    non_adt_box_key, scan_func_for_int_to_ptr, scan_func_for_world2_flags, NonAdtBoxKey,
    TrackedSet, ZstKey,
};

struct PartitionFactsScanner<'a, F> {
    table: &'a BTreeMap<JsName, LinkItem>,
    funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    std_crate_ids: &'a BTreeSet<u64>,
    pod_flat: Option<&'a PodFlatPlan>,
    part_roots: BTreeSet<JsName>,
    allocator_provider: AllocatorProvider,
    has_native_type_candidate: bool,
    tail_ptr_maps: LookupMap<TypeTableKey<'a>, HashMap<TypeId, TypeId>>,
    smi_adt_by_table: LookupMap<TypeTableKey<'a>, Vec<TypeId>>,
    seen_interns: BTreeSet<InternsKey<'a>>,
    ref_adt_defs: BTreeSet<DefinitionId>,
    ref_adt_types: BTreeSet<TypeId>,
    ref_non_adt_keys: BTreeSet<NonAdtBoxKey>,
    ref_zst_keys: BTreeSet<ZstKey>,
    ref_arr_vec_types: BTreeSet<TypeId>,
    ref_smi_vec_types: BTreeSet<TypeId>,
    ref_unboxed_box_types: BTreeSet<TypeId>,
    ref_dyn_principals: BTreeSet<DefinitionId>,
    ref_dyn_tys: BTreeSet<TypeId>,
    vtables_set: BTreeSet<(
        TypeId,
        Option<mires_object::jir::semantic::TraitRefKey>,
        JsName,
    )>,
    embedded_arr_vec_cache: EmbeddedArrVecCache<'a>,
    embedded_smi_vec_cache: EmbeddedSmiVecCache<'a>,
    embedded_box_cache: EmbeddedGlobalBoxCache<'a>,
    str_pool: StrPoolBuilder,
    items: Vec<ItemHeapFact>,
    vec_int_types: BTreeMap<u32, (Vec<TypeId>, bool)>,
    rc_retype_types: BTreeMap<u32, Vec<TypeId>>,
    unowned_vec_consumers: BTreeMap<u32, Vec<TypeId>>,
    item_vec_tys: BTreeMap<u32, TypeId>,
    item_rc_slice_tys: BTreeMap<u32, (TypeId, Option<TypeId>)>,
    ptr_world_items: BTreeMap<u32, PtrWorldPartitionSummary>,
    offset0_only_params: BTreeMap<u32, Vec<PartOffset0ParamSummary>>,
    smi_arr_adt_contained: BTreeMap<u32, Vec<TypeId>>,
    smi_arr_cloned: BTreeMap<u32, Vec<TypeId>>,
    smi_arr_disqualified: BTreeMap<u32, Vec<TypeId>>,
    unboxed_box_candidates: BTreeMap<u32, Vec<(TypeId, UnboxedBoxMeta)>>,
    unboxed_box_disqualified: BTreeMap<u32, Vec<TypeId>>,
    bare_arr_disqualified: BTreeMap<u32, Vec<TypeId>>,
    drop_glues_map: BTreeMap<TypeId, JsName>,
    rc_table_by_key: LookupMap<TypeTableKey<'a>, Option<u32>>,
    rc_table_dedup: BTreeMap<Vec<RcFamilyEntry>, u32>,
    rc_tables: Vec<Vec<RcFamilyEntry>>,
    item_rc_table: BTreeMap<u32, u32>,
    item_rc_hooks: BTreeMap<u32, PartRcHookItem>,
    item_rc_call_edges: BTreeMap<u32, Vec<PartRcCallEdge>>,
    native_rc_audit: BTreeMap<u32, PartNativeRcAudit>,
    dyn_drop_funcs: BTreeMap<u32, DynDropFuncFacts>,
    dyn_drop_vtables: BTreeMap<u32, DynDropVtableFact<u32>>,
    id_free_array_params: BTreeMap<u32, Vec<PartFieldRefParamSummary>>,
}

impl<'a, F: Borrow<Func>> PartitionFactsScanner<'a, F> {
    fn new(
        table: &'a BTreeMap<JsName, LinkItem>,
        funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
        sorted_names: &[&JsName],
        std_crate_ids: &'a BTreeSet<u64>,
        pod_flat: Option<&'a PodFlatPlan>,
    ) -> Self {
        let part_roots: BTreeSet<JsName> = sorted_names
            .iter()
            .filter(|&&n| table.get(n).is_some_and(|i| i.linkage.is_root()))
            .map(|&n| n.clone())
            .collect();
        Self {
            table,
            funcs,
            std_crate_ids,
            pod_flat,
            part_roots,
            allocator_provider: AllocatorProvider::Unknown,
            has_native_type_candidate: false,
            tail_ptr_maps: LookupMap::new(),
            smi_adt_by_table: LookupMap::new(),
            seen_interns: BTreeSet::new(),
            ref_adt_defs: BTreeSet::new(),
            ref_adt_types: BTreeSet::new(),
            ref_non_adt_keys: BTreeSet::new(),
            ref_zst_keys: BTreeSet::new(),
            ref_arr_vec_types: BTreeSet::new(),
            ref_smi_vec_types: BTreeSet::new(),
            ref_unboxed_box_types: BTreeSet::new(),
            ref_dyn_principals: BTreeSet::new(),
            ref_dyn_tys: BTreeSet::new(),
            vtables_set: BTreeSet::new(),
            embedded_arr_vec_cache: EmbeddedArrVecCache::default(),
            embedded_smi_vec_cache: EmbeddedSmiVecCache::default(),
            embedded_box_cache: EmbeddedGlobalBoxCache::default(),
            str_pool: StrPoolBuilder::default(),
            items: Vec::with_capacity(sorted_names.len()),
            vec_int_types: BTreeMap::new(),
            rc_retype_types: BTreeMap::new(),
            unowned_vec_consumers: BTreeMap::new(),
            item_vec_tys: BTreeMap::new(),
            item_rc_slice_tys: BTreeMap::new(),
            ptr_world_items: BTreeMap::new(),
            offset0_only_params: BTreeMap::new(),
            smi_arr_adt_contained: BTreeMap::new(),
            smi_arr_cloned: BTreeMap::new(),
            smi_arr_disqualified: BTreeMap::new(),
            unboxed_box_candidates: BTreeMap::new(),
            unboxed_box_disqualified: BTreeMap::new(),
            bare_arr_disqualified: BTreeMap::new(),
            drop_glues_map: BTreeMap::new(),
            rc_table_by_key: LookupMap::new(),
            rc_table_dedup: BTreeMap::new(),
            rc_tables: Vec::new(),
            item_rc_table: BTreeMap::new(),
            item_rc_hooks: BTreeMap::new(),
            item_rc_call_edges: BTreeMap::new(),
            native_rc_audit: BTreeMap::new(),
            dyn_drop_funcs: BTreeMap::new(),
            dyn_drop_vtables: BTreeMap::new(),
            id_free_array_params: BTreeMap::new(),
        }
    }

    fn record_item_metadata(&mut self, name: &JsName, item: &'a LinkItem) {
        self.allocator_provider = self.allocator_provider.merge(item.allocator_provider);
        // Skip raw unspecialized `object.interns()` on undecoded `LinkJir::Encoded { linked_interns: None }`
        // items: Stage 1c supplies enum-specialized `linked_interns` on decoded/evicted items or
        // temporary object representatives (`temp_interns_items`), so skipping unspecialized backing
        // interns prevents mixing raw and specialized `TypeTable`s into `PartitionHeapFacts`.
        let interns_for_types = if matches!(
            item.jir,
            crate::item::LinkJir::Encoded {
                linked_interns: None,
                ..
            }
        ) {
            None
        } else {
            item.jir.interns()
        };
        if let Some(interns) = interns_for_types {
            if self.seen_interns.insert(InternsKey::of(interns)) {
                collect_partition_referenced_types(
                    interns,
                    PartitionRefTypesOut {
                        adt_defs: &mut self.ref_adt_defs,
                        adt_types: &mut self.ref_adt_types,
                        non_adt_keys: &mut self.ref_non_adt_keys,
                        zst_keys: &mut self.ref_zst_keys,
                        arr_vec_types: &mut self.ref_arr_vec_types,
                        smi_vec_types: &mut self.ref_smi_vec_types,
                        unboxed_box_types: &mut self.ref_unboxed_box_types,
                        dyn_principals: &mut self.ref_dyn_principals,
                        dyn_tys: &mut self.ref_dyn_tys,
                        has_native_type_candidate: &mut self.has_native_type_candidate,
                    },
                );
            }
            let tkey = TypeTableKey::of(&interns.types);
            self.tail_ptr_maps.entry(tkey).or_insert_with(|| {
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
            self.smi_adt_by_table.entry(tkey).or_insert_with(|| {
                let mut contained = BTreeSet::new();
                collect_adt_contained_smi_vecs(&interns.types, interns, &mut contained);
                contained.into_iter().collect()
            });
            let std_crate_ids = self.std_crate_ids;
            let rc_tables = &mut self.rc_tables;
            let rc_table_dedup = &mut self.rc_table_dedup;
            self.rc_table_by_key.entry(tkey).or_insert_with(|| {
                let entries = collect_rc_family_entries(&interns.types, interns, std_crate_ids);
                if entries.is_empty() {
                    None
                } else if let Some(&existing) = rc_table_dedup.get(&entries) {
                    Some(existing)
                } else {
                    let idx = rc_tables.len() as u32;
                    rc_table_dedup.insert(entries.clone(), idx);
                    rc_tables.push(entries);
                    Some(idx)
                }
            });
        }
        if let Some(BodySemantic::DropGlue { ty, .. }) = item.jir.semantic() {
            self.drop_glues_map
                .entry(ty)
                .or_insert_with(|| name.clone());
            if let Some(interns) = item.jir.interns() {
                let peeled = interns.types.peeled(ty);
                self.drop_glues_map
                    .entry(peeled)
                    .or_insert_with(|| name.clone());
            }
        }
        if let Some(vt) = item.jir.body().and_then(Body::as_vtable) {
            self.vtables_set
                .insert((vt.concrete, vt.trait_ref, name.clone()));
        } else if let Some(vt) = item
            .jir
            .summary()
            .and_then(|s| s.thin())
            .and_then(mires_object::jir::summary::ThinSummary::as_vtable)
        {
            self.vtables_set
                .insert((vt.concrete, vt.trait_ref, name.clone()));
        }
    }

    fn base_item_flags(&self, name: &JsName, item: &LinkItem) -> (u64, bool) {
        let mut flags = 0u64;
        if item.linkage.is_root() {
            flags |= FLAG_IS_ROOT;
        }
        if self.funcs.contains_key(name) {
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
        (flags, is_drop_glue)
    }

    fn scan_jir_func_item(
        &mut self,
        item: &'a LinkItem,
        func: &Func,
        interns: &'a Interns,
        name_idx: u32,
        item_refs: Vec<u32>,
        mut flags: u64,
    ) -> ItemHeapFact {
        let is_drop_glue = (flags & FLAG_IS_DROP_GLUE) != 0;
        flags |= FLAG_IS_JIR_FUNC;
        let ty_table = &interns.types;
        let std_op = item_std_op(Some(item));

        let (bv_flags, raw_alloc) = scan_bv_hazard_and_raw_alloc(
            item,
            func,
            interns,
            self.table,
            self.std_crate_ids,
            self.pod_flat,
            &mut self.str_pool,
        );
        flags |= bv_flags;

        let ExtractedJirEdges {
            bv_direct_refs,
            unsize_vtable_queries,
            jir_callees,
            rc_call_edges,
            conv_flags,
        } = extract_jir_edges_and_refs(item, func, interns, &mut self.str_pool);
        flags |= conv_flags;

        let dead_fallbacks: Vec<u32> = dead_inline_intrinsic_fallbacks(func, interns)
            .into_iter()
            .map(|s| self.str_pool.intern_str(s))
            .collect();

        if scan_func_for_int_to_ptr(func, ty_table, interns) {
            flags |= FLAG_HAS_INT_TO_PTR;
        }
        flags |= world2_func_flags_bits(func, ty_table, interns);
        let is_typed_heap_alloc_hook = matches!(
            std_op,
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
        let cur_item_idx = self.items.len() as u32;
        if !rc_call_edges.is_empty() {
            self.item_rc_call_edges.insert(cur_item_idx, rc_call_edges);
        }
        let mut rc_acc = NativeRcAuditAcc::default();
        scan_func_for_native_rc_core(
            item,
            func,
            interns,
            self.table,
            self.std_crate_ids,
            None,
            &mut rc_acc,
        );
        if let Some(audit) = PartNativeRcAudit::from_acc(rc_acc) {
            self.native_rc_audit.insert(cur_item_idx, audit);
        }
        if let Some(vt) = vec_item_ty(Some(item)) {
            self.item_vec_tys.insert(cur_item_idx, vt);
        }
        if let Some(rc_tys) = rc_alloc_slice_item_tys(Some(item)) {
            self.item_rc_slice_tys.insert(cur_item_idx, rc_tys);
        }
        let mut vec_int = TrackedSet::empty();
        collect_vec_internals_uses(func, ty_table, interns, &mut vec_int);
        if !vec_int.is_empty() {
            flags |= FLAG_USES_VEC_INTERNALS;
            match vec_int {
                TrackedSet::All => {
                    self.vec_int_types.insert(cur_item_idx, (Vec::new(), true));
                }
                TrackedSet::Exact(vtypes) => {
                    self.vec_int_types
                        .insert(cur_item_idx, (vtypes.into_iter().collect(), false));
                }
            }
        }
        let mut unowned_vecs = BTreeSet::new();
        collect_unowned_vec_consumers(item, func, ty_table, interns, &mut unowned_vecs);
        if !unowned_vecs.is_empty() {
            self.unowned_vec_consumers
                .insert(cur_item_idx, unowned_vecs.into_iter().collect());
        }
        if func_has_byte_retype_candidate(func, ty_table, self.pod_flat) {
            flags |= FLAG_HAS_BYTE_RETYPE_CANDIDATE;
        }
        if func_has_unsized_dyn_byte_access(func, ty_table, interns) {
            flags |= FLAG_FB_BYTE_RETYPE;
        }
        let mut rc_tys = BTreeSet::new();
        if collect_func_rc_retyped_types(func, ty_table, interns, &mut rc_tys) {
            flags |= FLAG_HAS_RC_RETYPE;
            self.rc_retype_types
                .insert(cur_item_idx, rc_tys.into_iter().collect());
        }

        let mut packed_cands = BTreeSet::new();
        let mut packed_disq = BTreeSet::new();
        scan_func_for_packed_arr_vecs_cached(
            func,
            ty_table,
            interns,
            &mut packed_cands,
            &mut packed_disq,
            &mut self.embedded_arr_vec_cache,
        );
        if let Some(adt_contained) = self.smi_adt_by_table.get(&TypeTableKey::of(ty_table)) {
            if !adt_contained.is_empty() {
                self.smi_arr_adt_contained
                    .insert(cur_item_idx, adt_contained.clone());
            }
        }
        let mut smi_cloned = BTreeSet::new();
        let mut smi_disq = BTreeSet::new();
        scan_func_for_smi_arr_vecs_cached(
            item,
            func,
            ty_table,
            interns,
            &mut smi_cloned,
            &mut smi_disq,
            &mut self.embedded_smi_vec_cache,
        );
        if !smi_cloned.is_empty() {
            self.smi_arr_cloned
                .insert(cur_item_idx, smi_cloned.into_iter().collect());
        }
        if !smi_disq.is_empty() {
            self.smi_arr_disqualified
                .insert(cur_item_idx, smi_disq.into_iter().collect());
        }
        let mut bare_disq = BTreeSet::new();
        let mut has_react_memo_anchor = false;
        scan_func_for_bare_arr_vecs_cached(
            item,
            func,
            ty_table,
            interns,
            &mut bare_disq,
            &mut has_react_memo_anchor,
            &mut self.embedded_arr_vec_cache,
            &mut self.embedded_smi_vec_cache,
        );
        if has_react_memo_anchor {
            flags |= FLAG_HAS_REACT_MEMO_ANCHOR;
        }
        if !bare_disq.is_empty() {
            self.bare_arr_disqualified
                .insert(cur_item_idx, bare_disq.into_iter().collect());
        }
        let mut box_cands = BTreeMap::new();
        let mut box_disq = BTreeSet::new();
        scan_func_for_unboxed_boxes_cached(
            item,
            func,
            ty_table,
            interns,
            self.pod_flat,
            &mut UnboxedBoxScanOut {
                candidates: &mut box_cands,
                disqualified: &mut box_disq,
                cache: &mut self.embedded_box_cache,
            },
        );
        if !box_cands.is_empty() {
            self.unboxed_box_candidates
                .insert(cur_item_idx, box_cands.into_iter().collect());
        }
        if !box_disq.is_empty() {
            self.unboxed_box_disqualified
                .insert(cur_item_idx, box_disq.into_iter().collect());
        }
        let dyn_facts = scan_func_dyn_drop_facts(item, func, interns);
        if !dyn_facts.is_empty() {
            self.dyn_drop_funcs.insert(cur_item_idx, dyn_facts);
        }

        let mut acc = BoxScanAcc::default();
        let mut pending_borrows = Vec::new();
        let tail_map = self.tail_ptr_maps.get(&TypeTableKey::of(ty_table));
        scan_func_for_boxes_partition(
            BoxScanEnv {
                func,
                table: ty_table,
                interns,
                is_drop_glue,
                tail_ptrs: tail_map,
                pod_flat: self.pod_flat,
            },
            &mut acc,
            &mut pending_borrows,
        );
        let field_ref_params = intern_field_ref_params(
            extract_func_field_ref_param_summaries(item, func, interns),
            &mut self.str_pool,
        );
        let addr_free_ref_params = intern_addr_free_params(
            extract_func_addr_free_ref_param_summaries(item, func, interns, self.std_crate_ids),
            &mut self.str_pool,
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
                        .map(|d| (self.str_pool.intern_name(&d.callee), d.arg_idx))
                        .collect(),
                })
                .collect();
        if !off0_params.is_empty() {
            self.offset0_only_params.insert(cur_item_idx, off0_params);
        }
        let id_free_params = intern_field_ref_params(
            super::super::array_identity::extract_func_identity_free_param_summaries(
                func,
                interns,
                self.pod_flat,
            ),
            &mut self.str_pool,
        );
        if !id_free_params.is_empty() {
            self.id_free_array_params
                .insert(cur_item_idx, id_free_params);
        }
        let pending_field_slot_borrows =
            intern_pending_field_slot_borrows(pending_borrows, &mut self.str_pool);

        ItemHeapFact {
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
        }
    }

    fn scan_fallback_item(
        &mut self,
        item: &LinkItem,
        name_idx: u32,
        item_refs: Vec<u32>,
        mut flags: u64,
    ) -> ItemHeapFact {
        flags |= fallback_item_flags(item);
        let mut packed_disq = BTreeSet::new();
        let mut smi_disq = BTreeSet::new();
        let mut bare_disq = BTreeSet::new();
        let mut box_disq = BTreeSet::new();
        let cur_item_idx = self.items.len() as u32;
        match item.kind {
            ItemKind::Fn => {
                if !crate::link::compile::is_weak_getrandom_fallback(item) {
                    flags |= FLAG_FB_SATURATE_UNBOXED_BOX | FLAG_FB_SATURATE_NATIVE_RC;
                }
            }
            ItemKind::Static => {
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
                    collect_embedded_smi_vecs(
                        &interns.types,
                        interns,
                        static_body.ty,
                        &mut smi_disq,
                    );
                    collect_embedded_global_boxes(&interns.types, static_body.ty, &mut box_disq);
                    let mut rc_acc = NativeRcAuditAcc::default();
                    scan_const_tree_for_native_rc(
                        &static_body.init,
                        static_body.ty,
                        &interns.types,
                        self.std_crate_ids,
                        item.name.as_str(),
                        Some(interns),
                        &mut rc_acc,
                    );
                    if let Some(audit) = PartNativeRcAudit::from_acc(rc_acc) {
                        self.native_rc_audit.insert(cur_item_idx, audit);
                    }
                } else {
                    flags |= FLAG_FB_SATURATE_UNBOXED_BOX | FLAG_FB_SATURATE_NATIVE_RC;
                }
                let dyn_facts = scan_static_dyn_drop_facts(item);
                if !dyn_facts.is_empty() {
                    self.dyn_drop_funcs.insert(cur_item_idx, dyn_facts);
                }
            }
            ItemKind::Vtable => {
                if let (Some(vt), Some(interns)) = (
                    item.jir.body().and_then(Body::as_vtable),
                    item.jir.interns(),
                ) {
                    if is_global_box_ty(&interns.types, vt.concrete) {
                        box_disq.insert(vt.concrete);
                    }
                    if let Some(vec_ty) = bare_eligible_vec_ty(&interns.types, interns, vt.concrete)
                    {
                        bare_disq.insert(vec_ty);
                    }
                }
                let raw_vt = scan_vtable_dyn_drop_fact(item);
                let super_vtables = raw_vt
                    .super_vtables
                    .iter()
                    .map(|n| self.str_pool.intern_name(n))
                    .collect();
                self.dyn_drop_vtables.insert(
                    cur_item_idx,
                    DynDropVtableFact {
                        concrete: raw_vt.concrete,
                        trait_ref: raw_vt.trait_ref,
                        opaque: raw_vt.opaque,
                        drop_deps: raw_vt.drop_deps,
                        super_vtables,
                    },
                );
            }
            ItemKind::Alloc | ItemKind::Const | ItemKind::Import => {}
        }
        if !smi_disq.is_empty() {
            self.smi_arr_disqualified
                .insert(cur_item_idx, smi_disq.into_iter().collect());
        }
        if !box_disq.is_empty() {
            self.unboxed_box_disqualified
                .insert(cur_item_idx, box_disq.into_iter().collect());
        }
        if !bare_disq.is_empty() {
            self.bare_arr_disqualified
                .insert(cur_item_idx, bare_disq.into_iter().collect());
        }
        let vtable_addr_free = if item.kind == ItemKind::Vtable {
            intern_addr_free_params(
                extract_vtable_addr_free_param_summaries(item),
                &mut self.str_pool,
            )
        } else {
            Vec::new()
        };
        ItemHeapFact {
            name: name_idx,
            kind: item.kind,
            flags,
            std_op: item_std_op(Some(item)),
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
        }
    }

    fn scan_item(&mut self, name: &JsName) {
        let Some(item) = self.table.get(name) else {
            return;
        };
        self.record_item_metadata(name, item);
        let cur_item_idx = self.items.len() as u32;
        if let Some(interns) = item.jir.interns() {
            if let Some(Some(tbl_idx)) = self
                .rc_table_by_key
                .get(&TypeTableKey::of(&interns.types))
                .copied()
            {
                self.item_rc_table.insert(cur_item_idx, tbl_idx);
            }
            if let Some(hook) = extract_item_rc_hook(item, interns, self.std_crate_ids) {
                self.item_rc_hooks.insert(cur_item_idx, hook);
            }
        }
        let (flags, _is_drop_glue) = self.base_item_flags(name, item);
        let name_idx = self.str_pool.intern_name(name);
        let item_refs: Vec<u32> = item
            .refs
            .iter()
            .map(|r| self.str_pool.intern_name(r))
            .collect();

        let func_opt = self
            .funcs
            .get(name)
            .and_then(|r| r.as_ref().ok())
            .map(Borrow::borrow);
        let fact = if let (Some(func), Some(interns)) = (func_opt, item.jir.interns()) {
            self.scan_jir_func_item(item, func, interns, name_idx, item_refs, flags)
        } else {
            self.scan_fallback_item(item, name_idx, item_refs, flags)
        };
        self.items.push(fact);

        let item_idx = (self.items.len() - 1) as u32;
        let item_pw = extract_single_item_ptr_world(
            name,
            self.table,
            self.funcs,
            &self.part_roots,
            &PtrSkipContext::baseline(),
        );
        if !item_pw.is_empty() {
            self.ptr_world_items.insert(item_idx, item_pw);
        }
    }

    fn finish(mut self) -> PartitionHeapFacts {
        let vtables: Vec<(
            TypeId,
            Option<mires_object::jir::semantic::TraitRefKey>,
            u32,
        )> = self
            .vtables_set
            .into_iter()
            .map(|(concrete, principal, vname)| {
                (concrete, principal, self.str_pool.intern_name(&vname))
            })
            .collect();
        let drop_glues: Vec<(TypeId, u32)> = self
            .drop_glues_map
            .into_iter()
            .map(|(ty, gname)| (ty, self.str_pool.intern_name(&gname)))
            .collect();
        PartitionHeapFacts {
            allocator_provider: self.allocator_provider,
            has_native_type_candidate: self.has_native_type_candidate,
            str_pool: self.str_pool.strs,
            items: self.items,
            vtables,
            referenced_adt_defs: self.ref_adt_defs.into_iter().collect(),
            referenced_adt_types: self.ref_adt_types.into_iter().collect(),
            referenced_non_adt_keys: self.ref_non_adt_keys.into_iter().collect(),
            referenced_zst_keys: self.ref_zst_keys.into_iter().collect(),
            referenced_arr_vec_types: self.ref_arr_vec_types.into_iter().collect(),
            referenced_smi_vec_types: self.ref_smi_vec_types.into_iter().collect(),
            referenced_unboxed_box_types: self.ref_unboxed_box_types.into_iter().collect(),
            vec_int_types: self.vec_int_types,
            rc_retype_types: self.rc_retype_types,
            unowned_vec_consumers: self.unowned_vec_consumers,
            item_vec_tys: self.item_vec_tys,
            item_rc_slice_tys: self.item_rc_slice_tys,
            ptr_world_items: self.ptr_world_items,
            offset0_only_params: self.offset0_only_params,
            std_crate_ids: self.std_crate_ids.iter().copied().collect(),
            smi_arr_adt_contained: self.smi_arr_adt_contained,
            smi_arr_cloned: self.smi_arr_cloned,
            smi_arr_disqualified: self.smi_arr_disqualified,
            unboxed_box_candidates: self.unboxed_box_candidates,
            unboxed_box_disqualified: self.unboxed_box_disqualified,
            bare_arr_disqualified: self.bare_arr_disqualified,
            drop_glues,
            rc_tables: self.rc_tables,
            item_rc_table: self.item_rc_table,
            item_rc_hooks: self.item_rc_hooks,
            item_rc_call_edges: self.item_rc_call_edges,
            native_rc_audit: self.native_rc_audit,
            referenced_dyn_principals: self.ref_dyn_principals.into_iter().collect(),
            referenced_dyn_tys: self.ref_dyn_tys.into_iter().collect(),
            dyn_drop_funcs: self.dyn_drop_funcs,
            dyn_drop_vtables: self.dyn_drop_vtables,
            id_free_array_params: self.id_free_array_params,
        }
    }
}

/// Self-contained, cacheable per-item heap scan output with item-local string pool indices.
///
/// Remapping `local_strs` into a partition's `StrPoolBuilder` in sorted item order reproduces
/// bit-for-bit identical [`PartitionHeapFacts`] to serial scanning while enabling both intra-
/// partition parallelism and daemon-RAM per-item reuse across 1-line edits inside large crates.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct ScannedItemHeapFact {
    local_strs: Vec<JsName>,
    fact: ItemHeapFact,
    vec_int_types: Option<(Vec<TypeId>, bool)>,
    rc_retype_types: Vec<TypeId>,
    unowned_vec_consumers: Vec<TypeId>,
    item_vec_ty: Option<TypeId>,
    item_rc_slice_ty: Option<(TypeId, Option<TypeId>)>,
    ptr_world_item: Option<PtrWorldPartitionSummary>,
    offset0_only_params: Vec<PartOffset0ParamSummary>,
    smi_arr_adt_contained: Vec<TypeId>,
    smi_arr_cloned: Vec<TypeId>,
    smi_arr_disqualified: Vec<TypeId>,
    unboxed_box_candidates: Vec<(TypeId, UnboxedBoxMeta)>,
    unboxed_box_disqualified: Vec<TypeId>,
    bare_arr_disqualified: Vec<TypeId>,
    drop_glue_tys: Vec<TypeId>,
    rc_family_entries: Option<Arc<Vec<RcFamilyEntry>>>,
    item_rc_hook: Option<PartRcHookItem>,
    rc_call_edges: Vec<PartRcCallEdge>,
    native_rc_audit: Option<Box<PartNativeRcAudit>>,
    dyn_drop_func: Option<Box<DynDropFuncFacts>>,
    dyn_drop_vtable: Option<DynDropVtableFact<u32>>,
    id_free_array_params: Vec<PartFieldRefParamSummary>,
}

impl ScannedItemHeapFact {
    #[cfg(test)]
    pub(crate) fn empty_for_test() -> Self {
        Self {
            local_strs: Vec::new(),
            fact: ItemHeapFact {
                name: 0,
                kind: ItemKind::Fn,
                flags: 0,
                std_op: None,
                item_refs: Vec::new(),
                dead_intrinsic_fallbacks: Vec::new(),
                bv_direct_refs: Vec::new(),
                unsize_vtable_queries: Vec::new(),
                jir_callees: Vec::new(),
                packed_arr_candidates: Vec::new(),
                packed_arr_disqualified: Vec::new(),
                box_acc: None,
                field_ref_params: Vec::new(),
                addr_free_ref_params: Vec::new(),
                pending_field_slot_borrows: Vec::new(),
                raw_alloc: None,
            },
            vec_int_types: None,
            rc_retype_types: Vec::new(),
            unowned_vec_consumers: Vec::new(),
            item_vec_ty: None,
            item_rc_slice_ty: None,
            ptr_world_item: None,
            offset0_only_params: Vec::new(),
            smi_arr_adt_contained: Vec::new(),
            smi_arr_cloned: Vec::new(),
            smi_arr_disqualified: Vec::new(),
            unboxed_box_candidates: Vec::new(),
            unboxed_box_disqualified: Vec::new(),
            bare_arr_disqualified: Vec::new(),
            drop_glue_tys: Vec::new(),
            rc_family_entries: None,
            item_rc_hook: None,
            rc_call_edges: Vec::new(),
            native_rc_audit: None,
            dyn_drop_func: None,
            dyn_drop_vtable: None,
            id_free_array_params: Vec::new(),
        }
    }

    /// Approximate heap memory footprint for bounded daemon RAM LRU accounting.
    pub(crate) fn estimated_bytes(&self) -> usize {
        let mut total = std::mem::size_of::<Self>()
            .saturating_add(self.local_strs.len().saturating_mul(32))
            .saturating_add(self.fact.item_refs.len().saturating_mul(4))
            .saturating_add(self.fact.bv_direct_refs.len().saturating_mul(4))
            .saturating_add(self.fact.jir_callees.len().saturating_mul(12))
            .saturating_add(self.fact.field_ref_params.len().saturating_mul(48))
            .saturating_add(self.fact.addr_free_ref_params.len().saturating_mul(64))
            .saturating_add(self.offset0_only_params.len().saturating_mul(32))
            .saturating_add(self.rc_call_edges.len().saturating_mul(48))
            .saturating_add(self.id_free_array_params.len().saturating_mul(48));
        for s in &self.local_strs {
            total = total.saturating_add(s.as_str().len());
        }
        if self.fact.box_acc.is_some() {
            total = total.saturating_add(512);
        }
        if self.fact.raw_alloc.is_some() {
            total = total.saturating_add(256);
        }
        if self.native_rc_audit.is_some() {
            total = total.saturating_add(256);
        }
        if self.dyn_drop_func.is_some() {
            total = total.saturating_add(192);
        }
        if self.dyn_drop_vtable.is_some() {
            total = total.saturating_add(128);
        }
        if let Some(pw) = &self.ptr_world_item {
            total = total.saturating_add(
                pw.edges
                    .len()
                    .saturating_mul(48)
                    .saturating_add(pw.node_flags.len().saturating_mul(40))
                    .saturating_add(128),
            );
        }
        total.max(1)
    }
}

/// Optional daemon-RAM per-item cache hook passed into [`scan_partition_heap_facts_with_cache`].
pub(crate) struct ItemHeapCacheLookup<'a> {
    pub(crate) cache: &'a crate::daemon::ItemHeapFactsMemCache,
    pub(crate) key_fn:
        &'a (dyn Fn(&JsName, &LinkItem) -> Option<crate::daemon::ItemHeapFactKey> + Sync),
}

struct SharedTypeTableMaps<'a> {
    tail_ptr_maps: LookupMap<TypeTableKey<'a>, HashMap<TypeId, TypeId>>,
    smi_adt_by_table: LookupMap<TypeTableKey<'a>, Vec<TypeId>>,
    rc_entries_by_table: LookupMap<TypeTableKey<'a>, Option<Arc<Vec<RcFamilyEntry>>>>,
}

fn extract_item_rc_hook(
    item: &LinkItem,
    interns: &Interns,
    std_crate_ids: &BTreeSet<u64>,
) -> Option<PartRcHookItem> {
    let (_, target) = classify_native_rc_hook_item(Some(item))?;
    let part_target = to_part_rc_hook_target(&interns.types, target);
    let is_dyn_pointee = match target {
        NativeRcHookTarget::Handle(h) => {
            crate::analysis::heap::native_rc::global_rc_or_weak_pointee_and_inner(
                &interns.types,
                h,
                std_crate_ids,
            )
            .is_some_and(|(pt, _)| {
                matches!(
                    interns.types.get(interns.types.peeled(pt)).map(|d| &d.kind),
                    Some(TypeKind::Dynamic { .. })
                )
            })
        }
        NativeRcHookTarget::Pointee(pt) => matches!(
            interns.types.get(interns.types.peeled(pt)).map(|d| &d.kind),
            Some(TypeKind::Dynamic { .. })
        ),
    };
    let drop_tys = collect_rc_drop_tys(&interns.types, native_rc_drop_item_elem_tys(item));
    Some(PartRcHookItem {
        target: part_target,
        drop_tys,
        is_dyn_pointee,
    })
}

#[derive(Default)]
struct ItemScanCaches<'a> {
    embedded_arr_vec_cache: EmbeddedArrVecCache<'a>,
    embedded_smi_vec_cache: EmbeddedSmiVecCache<'a>,
    embedded_box_cache: EmbeddedGlobalBoxCache<'a>,
}

struct ItemScanEnv<'a, F> {
    table: &'a BTreeMap<JsName, LinkItem>,
    funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    std_crate_ids: &'a BTreeSet<u64>,
    pod_flat: Option<&'a PodFlatPlan>,
    type_maps: &'a SharedTypeTableMaps<'a>,
}

fn base_item_flags<F>(
    name: &JsName,
    item: &LinkItem,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
) -> (u64, bool) {
    let mut flags = 0u64;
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
    (flags, is_drop_glue)
}

#[expect(
    clippy::too_many_lines,
    reason = "extracts all partition heap facts for one item in a single pass matching PartitionFactsScanner::scan_item"
)]
fn scan_single_item<'a, F: Borrow<Func>>(
    env: &ItemScanEnv<'a, F>,
    caches: &mut ItemScanCaches<'a>,
    name: &JsName,
    item: &'a LinkItem,
) -> ScannedItemHeapFact {
    let (mut flags, _is_drop_glue) = base_item_flags(name, item, env.funcs);
    let mut str_pool = StrPoolBuilder::default();
    let name_idx = str_pool.intern_name(name);
    let item_refs: Vec<u32> = item.refs.iter().map(|r| str_pool.intern_name(r)).collect();

    let mut vec_int_types: Option<(Vec<TypeId>, bool)> = None;
    let mut rc_retype_types: Vec<TypeId> = Vec::new();
    let mut unowned_vec_consumers: Vec<TypeId> = Vec::new();
    let mut item_vec_ty: Option<TypeId> = None;
    let mut item_rc_slice_ty: Option<(TypeId, Option<TypeId>)> = None;
    let mut offset0_only_params: Vec<PartOffset0ParamSummary> = Vec::new();
    let mut smi_arr_adt_contained: Vec<TypeId> = Vec::new();
    let mut smi_arr_cloned: Vec<TypeId> = Vec::new();
    let mut smi_arr_disqualified: Vec<TypeId> = Vec::new();
    let mut unboxed_box_candidates: Vec<(TypeId, UnboxedBoxMeta)> = Vec::new();
    let mut unboxed_box_disqualified: Vec<TypeId> = Vec::new();
    let mut bare_arr_disqualified: Vec<TypeId> = Vec::new();
    let mut drop_glue_tys: Vec<TypeId> = Vec::new();
    if let Some(BodySemantic::DropGlue { ty, .. }) = item.jir.semantic() {
        drop_glue_tys.push(ty);
        if let Some(interns) = item.jir.interns() {
            let peeled = interns.types.peeled(ty);
            if peeled != ty {
                drop_glue_tys.push(peeled);
            }
        }
    }
    let rc_family_entries = item.jir.interns().and_then(|interns| {
        env.type_maps
            .rc_entries_by_table
            .get(&TypeTableKey::of(&interns.types))
            .and_then(Option::as_ref)
            .map(Arc::clone)
    });
    let item_rc_hook = item
        .jir
        .interns()
        .and_then(|interns| extract_item_rc_hook(item, interns, env.std_crate_ids));
    let mut rc_call_edges: Vec<PartRcCallEdge> = Vec::new();
    let mut native_rc_audit: Option<Box<PartNativeRcAudit>> = None;
    let mut dyn_drop_func: Option<Box<DynDropFuncFacts>> = None;
    let mut dyn_drop_vtable: Option<DynDropVtableFact<u32>> = None;
    let mut id_free_array_params: Vec<PartFieldRefParamSummary> = Vec::new();

    let func_opt = env
        .funcs
        .get(name)
        .and_then(|r| r.as_ref().ok())
        .map(Borrow::borrow);
    let fact = if let (Some(func), Some(interns)) = (func_opt, item.jir.interns()) {
        let is_drop_glue = (flags & FLAG_IS_DROP_GLUE) != 0;
        flags |= FLAG_IS_JIR_FUNC;
        let ty_table = &interns.types;
        let std_op = item_std_op(Some(item));

        let (bv_flags, raw_alloc) = scan_bv_hazard_and_raw_alloc(
            item,
            func,
            interns,
            env.table,
            env.std_crate_ids,
            env.pod_flat,
            &mut str_pool,
        );
        flags |= bv_flags;

        let ExtractedJirEdges {
            bv_direct_refs,
            unsize_vtable_queries,
            jir_callees,
            rc_call_edges: extracted_rc_call_edges,
            conv_flags,
        } = extract_jir_edges_and_refs(item, func, interns, &mut str_pool);
        flags |= conv_flags;
        rc_call_edges = extracted_rc_call_edges;

        let dead_fallbacks: Vec<u32> = dead_inline_intrinsic_fallbacks(func, interns)
            .into_iter()
            .map(|s| str_pool.intern_str(s))
            .collect();

        if scan_func_for_int_to_ptr(func, ty_table, interns) {
            flags |= FLAG_HAS_INT_TO_PTR;
        }
        flags |= world2_func_flags_bits(func, ty_table, interns);
        let is_typed_heap_alloc_hook = matches!(
            std_op,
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
        let mut rc_acc = NativeRcAuditAcc::default();
        scan_func_for_native_rc_core(
            item,
            func,
            interns,
            env.table,
            env.std_crate_ids,
            None,
            &mut rc_acc,
        );
        native_rc_audit = PartNativeRcAudit::from_acc(rc_acc).map(Box::new);
        item_vec_ty = vec_item_ty(Some(item));
        item_rc_slice_ty = rc_alloc_slice_item_tys(Some(item));
        let mut vec_int = TrackedSet::empty();
        collect_vec_internals_uses(func, ty_table, interns, &mut vec_int);
        if !vec_int.is_empty() {
            flags |= FLAG_USES_VEC_INTERNALS;
            vec_int_types = Some(match vec_int {
                TrackedSet::All => (Vec::new(), true),
                TrackedSet::Exact(vtypes) => (vtypes.into_iter().collect(), false),
            });
        }
        let mut unowned_vecs = BTreeSet::new();
        collect_unowned_vec_consumers(item, func, ty_table, interns, &mut unowned_vecs);
        if !unowned_vecs.is_empty() {
            unowned_vec_consumers = unowned_vecs.into_iter().collect();
        }
        if func_has_byte_retype_candidate(func, ty_table, env.pod_flat) {
            flags |= FLAG_HAS_BYTE_RETYPE_CANDIDATE;
        }
        if func_has_unsized_dyn_byte_access(func, ty_table, interns) {
            flags |= FLAG_FB_BYTE_RETYPE;
        }
        let mut rc_tys = BTreeSet::new();
        if collect_func_rc_retyped_types(func, ty_table, interns, &mut rc_tys) {
            flags |= FLAG_HAS_RC_RETYPE;
            rc_retype_types = rc_tys.into_iter().collect();
        }

        let mut packed_cands = BTreeSet::new();
        let mut packed_disq = BTreeSet::new();
        scan_func_for_packed_arr_vecs_cached(
            func,
            ty_table,
            interns,
            &mut packed_cands,
            &mut packed_disq,
            &mut caches.embedded_arr_vec_cache,
        );
        if let Some(adt_contained) = env
            .type_maps
            .smi_adt_by_table
            .get(&TypeTableKey::of(ty_table))
        {
            if !adt_contained.is_empty() {
                smi_arr_adt_contained = adt_contained.clone();
            }
        }
        let mut smi_cloned = BTreeSet::new();
        let mut smi_disq = BTreeSet::new();
        scan_func_for_smi_arr_vecs_cached(
            item,
            func,
            ty_table,
            interns,
            &mut smi_cloned,
            &mut smi_disq,
            &mut caches.embedded_smi_vec_cache,
        );
        if !smi_cloned.is_empty() {
            smi_arr_cloned = smi_cloned.into_iter().collect();
        }
        if !smi_disq.is_empty() {
            smi_arr_disqualified = smi_disq.into_iter().collect();
        }
        let mut bare_disq = BTreeSet::new();
        let mut has_react_memo_anchor = false;
        scan_func_for_bare_arr_vecs_cached(
            item,
            func,
            ty_table,
            interns,
            &mut bare_disq,
            &mut has_react_memo_anchor,
            &mut caches.embedded_arr_vec_cache,
            &mut caches.embedded_smi_vec_cache,
        );
        if has_react_memo_anchor {
            flags |= FLAG_HAS_REACT_MEMO_ANCHOR;
        }
        if !bare_disq.is_empty() {
            bare_arr_disqualified = bare_disq.into_iter().collect();
        }
        let mut box_cands = BTreeMap::new();
        let mut box_disq = BTreeSet::new();
        scan_func_for_unboxed_boxes_cached(
            item,
            func,
            ty_table,
            interns,
            env.pod_flat,
            &mut UnboxedBoxScanOut {
                candidates: &mut box_cands,
                disqualified: &mut box_disq,
                cache: &mut caches.embedded_box_cache,
            },
        );
        if !box_cands.is_empty() {
            unboxed_box_candidates = box_cands.into_iter().collect();
        }
        if !box_disq.is_empty() {
            unboxed_box_disqualified = box_disq.into_iter().collect();
        }
        let dyn_facts = scan_func_dyn_drop_facts(item, func, interns);
        if !dyn_facts.is_empty() {
            dyn_drop_func = Some(Box::new(dyn_facts));
        }

        let mut acc = BoxScanAcc::default();
        let mut pending_borrows = Vec::new();
        let tail_map = env.type_maps.tail_ptr_maps.get(&TypeTableKey::of(ty_table));
        scan_func_for_boxes_partition(
            BoxScanEnv {
                func,
                table: ty_table,
                interns,
                is_drop_glue,
                tail_ptrs: tail_map,
                pod_flat: env.pod_flat,
            },
            &mut acc,
            &mut pending_borrows,
        );
        let field_ref_params = intern_field_ref_params(
            extract_func_field_ref_param_summaries(item, func, interns),
            &mut str_pool,
        );
        let addr_free_ref_params = intern_addr_free_params(
            extract_func_addr_free_ref_param_summaries(item, func, interns, env.std_crate_ids),
            &mut str_pool,
        );
        offset0_only_params = extract_func_offset0_only_param_summaries(item, func, interns)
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
        id_free_array_params = intern_field_ref_params(
            super::super::array_identity::extract_func_identity_free_param_summaries(
                func,
                interns,
                env.pod_flat,
            ),
            &mut str_pool,
        );
        let pending_field_slot_borrows =
            intern_pending_field_slot_borrows(pending_borrows, &mut str_pool);

        ItemHeapFact {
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
        }
    } else {
        flags |= fallback_item_flags(item);
        let mut packed_disq = BTreeSet::new();
        let mut smi_disq = BTreeSet::new();
        let mut bare_disq = BTreeSet::new();
        let mut box_disq = BTreeSet::new();
        match item.kind {
            ItemKind::Fn => {
                if !crate::link::compile::is_weak_getrandom_fallback(item) {
                    flags |= FLAG_FB_SATURATE_UNBOXED_BOX | FLAG_FB_SATURATE_NATIVE_RC;
                }
            }
            ItemKind::Static => {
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
                    collect_embedded_smi_vecs(
                        &interns.types,
                        interns,
                        static_body.ty,
                        &mut smi_disq,
                    );
                    collect_embedded_global_boxes(&interns.types, static_body.ty, &mut box_disq);
                    let mut rc_acc = NativeRcAuditAcc::default();
                    scan_const_tree_for_native_rc(
                        &static_body.init,
                        static_body.ty,
                        &interns.types,
                        env.std_crate_ids,
                        item.name.as_str(),
                        Some(interns),
                        &mut rc_acc,
                    );
                    native_rc_audit = PartNativeRcAudit::from_acc(rc_acc).map(Box::new);
                } else {
                    flags |= FLAG_FB_SATURATE_UNBOXED_BOX | FLAG_FB_SATURATE_NATIVE_RC;
                }
                let dyn_facts = scan_static_dyn_drop_facts(item);
                if !dyn_facts.is_empty() {
                    dyn_drop_func = Some(Box::new(dyn_facts));
                }
            }
            ItemKind::Vtable => {
                if let (Some(vt), Some(interns)) = (
                    item.jir.body().and_then(Body::as_vtable),
                    item.jir.interns(),
                ) {
                    if is_global_box_ty(&interns.types, vt.concrete) {
                        box_disq.insert(vt.concrete);
                    }
                    if let Some(vec_ty) = bare_eligible_vec_ty(&interns.types, interns, vt.concrete)
                    {
                        bare_disq.insert(vec_ty);
                    }
                }
                let raw_vt = scan_vtable_dyn_drop_fact(item);
                let super_vtables = raw_vt
                    .super_vtables
                    .iter()
                    .map(|n| str_pool.intern_name(n))
                    .collect();
                dyn_drop_vtable = Some(DynDropVtableFact {
                    concrete: raw_vt.concrete,
                    trait_ref: raw_vt.trait_ref,
                    opaque: raw_vt.opaque,
                    drop_deps: raw_vt.drop_deps,
                    super_vtables,
                });
            }
            ItemKind::Alloc | ItemKind::Const | ItemKind::Import => {}
        }
        if !smi_disq.is_empty() {
            smi_arr_disqualified = smi_disq.into_iter().collect();
        }
        if !box_disq.is_empty() {
            unboxed_box_disqualified = box_disq.into_iter().collect();
        }
        if !bare_disq.is_empty() {
            bare_arr_disqualified = bare_disq.into_iter().collect();
        }
        let vtable_addr_free = if item.kind == ItemKind::Vtable {
            intern_addr_free_params(
                extract_vtable_addr_free_param_summaries(item),
                &mut str_pool,
            )
        } else {
            Vec::new()
        };
        ItemHeapFact {
            name: name_idx,
            kind: item.kind,
            flags,
            std_op: item_std_op(Some(item)),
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
        }
    };

    let mut single_root = BTreeSet::new();
    if item.linkage.is_root() {
        single_root.insert(name.clone());
    }
    let item_pw = extract_single_item_ptr_world(
        name,
        env.table,
        env.funcs,
        &single_root,
        &PtrSkipContext::baseline(),
    );

    ScannedItemHeapFact {
        local_strs: str_pool.strs,
        fact,
        vec_int_types,
        rc_retype_types,
        unowned_vec_consumers,
        item_vec_ty,
        item_rc_slice_ty,
        ptr_world_item: (!item_pw.is_empty()).then_some(item_pw),
        offset0_only_params,
        smi_arr_adt_contained,
        smi_arr_cloned,
        smi_arr_disqualified,
        unboxed_box_candidates,
        unboxed_box_disqualified,
        bare_arr_disqualified,
        drop_glue_tys,
        rc_family_entries,
        item_rc_hook,
        rc_call_edges,
        native_rc_audit,
        dyn_drop_func,
        dyn_drop_vtable,
        id_free_array_params,
    }
}

fn remap_field_ref_deps(deps: &[PartFieldRefCallDep], map: &[u32]) -> Vec<PartFieldRefCallDep> {
    deps.iter()
        .map(|d| PartFieldRefCallDep {
            callee: map[d.callee as usize],
            arg_idx: d.arg_idx,
            needs_no_ret: d.needs_no_ret,
        })
        .collect()
}

fn remap_field_ref_param_summaries(
    params: &[PartFieldRefParamSummary],
    map: &[u32],
) -> Vec<PartFieldRefParamSummary> {
    params
        .iter()
        .map(|p| PartFieldRefParamSummary {
            param_idx: p.param_idx,
            deps_may_ret: remap_field_ref_deps(&p.deps_may_ret, map),
            deps_no_ret: p
                .deps_no_ret
                .as_ref()
                .map(|deps| remap_field_ref_deps(deps, map)),
        })
        .collect()
}

fn remap_item_heap_fact(src: &ItemHeapFact, map: &[u32]) -> ItemHeapFact {
    ItemHeapFact {
        name: map[src.name as usize],
        kind: src.kind,
        flags: src.flags,
        std_op: src.std_op,
        item_refs: src.item_refs.iter().map(|&i| map[i as usize]).collect(),
        dead_intrinsic_fallbacks: src
            .dead_intrinsic_fallbacks
            .iter()
            .map(|&i| map[i as usize])
            .collect(),
        bv_direct_refs: src
            .bv_direct_refs
            .iter()
            .map(|&i| map[i as usize])
            .collect(),
        unsize_vtable_queries: src.unsize_vtable_queries.clone(),
        jir_callees: src
            .jir_callees
            .iter()
            .map(|e| HeapCalleeEdge {
                callee: map[e.callee as usize],
                guard: e.guard,
            })
            .collect(),
        packed_arr_candidates: src.packed_arr_candidates.clone(),
        packed_arr_disqualified: src.packed_arr_disqualified.clone(),
        box_acc: src.box_acc.clone(),
        field_ref_params: remap_field_ref_param_summaries(&src.field_ref_params, map),
        addr_free_ref_params: src
            .addr_free_ref_params
            .iter()
            .map(|p| PartAddrFreeParamSummary {
                param_idx: p.param_idx,
                deps_may_ret: remap_field_ref_deps(&p.deps_may_ret, map),
                deps_no_ret: p
                    .deps_no_ret
                    .as_ref()
                    .map(|deps| remap_field_ref_deps(deps, map)),
                unsize_deps_may_ret: p.unsize_deps_may_ret.clone(),
                unsize_deps_no_ret: p.unsize_deps_no_ret.clone(),
            })
            .collect(),
        pending_field_slot_borrows: src
            .pending_field_slot_borrows
            .iter()
            .map(|b| PartPendingFieldSlotBorrow {
                key: b.key,
                containers: b.containers.clone(),
                deps: remap_field_ref_deps(&b.deps, map),
            })
            .collect(),
        raw_alloc: src.raw_alloc.as_deref().map(|ra| {
            Box::new(PartRawAllocSummary {
                direct_return_carrier: ra.direct_return_carrier,
                has_locally_initialized_alloc: ra.has_locally_initialized_alloc,
                call_sites: ra
                    .call_sites
                    .iter()
                    .map(|s| super::PartRawAllocCallSite {
                        callee: map[s.callee as usize],
                        if_direct_ptr: s.if_direct_ptr,
                        if_struct_fields: s.if_struct_fields.clone(),
                    })
                    .collect(),
                addr_taken_callees: ra
                    .addr_taken_callees
                    .iter()
                    .map(|&i| map[i as usize])
                    .collect(),
                param0_non_scalar_unscale_size: ra.param0_non_scalar_unscale_size,
                catch_unwind_checks: ra
                    .catch_unwind_checks
                    .iter()
                    .map(|&(i, sz)| (map[i as usize], sz))
                    .collect(),
            })
        }),
    }
}

/// Scans ONLY `partition_items` (never requiring sibling partitions' bodies or `Func`s to be
/// decoded) into a compact, deterministic [`PartitionHeapFacts`] summary, optionally exploiting
/// intra-partition parallelism and daemon-RAM per-item caching.
#[expect(
    clippy::too_many_lines,
    reason = "orchestrates cached/parallel per-item extraction and deterministic string-pool remapping into PartitionHeapFacts"
)]
pub(crate) fn scan_partition_heap_facts_with_cache<F: Borrow<Func> + Sync>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    partition_items: &[JsName],
    std_crate_ids: &BTreeSet<u64>,
    pod_flat: Option<&PodFlatPlan>,
    allow_inner_par: bool,
    item_cache: Option<ItemHeapCacheLookup<'_>>,
) -> PartitionHeapFacts {
    let mut sorted_names: Vec<&JsName> = partition_items.iter().collect();
    sorted_names.sort_unstable();
    sorted_names.dedup();

    let present_items: Vec<(&JsName, &LinkItem)> = sorted_names
        .iter()
        .filter_map(|&name| table.get(name).map(|item| (name, item)))
        .collect();

    // Fast path when neither inner parallelism nor per-item RAM caching is active.
    if !allow_inner_par && item_cache.is_none() {
        let mut scanner =
            PartitionFactsScanner::new(table, funcs, &sorted_names, std_crate_ids, pod_flat);
        for name in sorted_names {
            scanner.scan_item(name);
        }
        return scanner.finish();
    }

    let mut allocator_provider = AllocatorProvider::Unknown;
    let mut has_native_type_candidate = false;
    let mut seen_interns: BTreeSet<InternsKey<'_>> = BTreeSet::new();
    let mut ref_adt_defs: BTreeSet<DefinitionId> = BTreeSet::new();
    let mut ref_adt_types: BTreeSet<TypeId> = BTreeSet::new();
    let mut ref_non_adt_keys: BTreeSet<NonAdtBoxKey> = BTreeSet::new();
    let mut ref_zst_keys: BTreeSet<ZstKey> = BTreeSet::new();
    let mut ref_arr_vec_types: BTreeSet<TypeId> = BTreeSet::new();
    let mut ref_smi_vec_types: BTreeSet<TypeId> = BTreeSet::new();
    let mut ref_unboxed_box_types: BTreeSet<TypeId> = BTreeSet::new();
    let mut ref_dyn_principals: BTreeSet<DefinitionId> = BTreeSet::new();
    let mut ref_dyn_tys: BTreeSet<TypeId> = BTreeSet::new();
    let mut vtables_set: BTreeSet<(
        TypeId,
        Option<mires_object::jir::semantic::TraitRefKey>,
        JsName,
    )> = BTreeSet::new();

    for &(name, item) in &present_items {
        allocator_provider = allocator_provider.merge(item.allocator_provider);
        let interns_for_types = if matches!(
            item.jir,
            crate::item::LinkJir::Encoded {
                linked_interns: None,
                ..
            }
        ) {
            None
        } else {
            item.jir.interns()
        };
        if let Some(interns) = interns_for_types {
            if seen_interns.insert(InternsKey::of(interns)) {
                collect_partition_referenced_types(
                    interns,
                    PartitionRefTypesOut {
                        adt_defs: &mut ref_adt_defs,
                        adt_types: &mut ref_adt_types,
                        non_adt_keys: &mut ref_non_adt_keys,
                        zst_keys: &mut ref_zst_keys,
                        arr_vec_types: &mut ref_arr_vec_types,
                        smi_vec_types: &mut ref_smi_vec_types,
                        unboxed_box_types: &mut ref_unboxed_box_types,
                        dyn_principals: &mut ref_dyn_principals,
                        dyn_tys: &mut ref_dyn_tys,
                        has_native_type_candidate: &mut has_native_type_candidate,
                    },
                );
            }
        }
        if let Some(vt) = item.jir.body().and_then(Body::as_vtable) {
            vtables_set.insert((vt.concrete, vt.trait_ref, name.clone()));
        } else if let Some(vt) = item
            .jir
            .summary()
            .and_then(|s| s.thin())
            .and_then(mires_object::jir::summary::ThinSummary::as_vtable)
        {
            vtables_set.insert((vt.concrete, vt.trait_ref, name.clone()));
        }
    }

    // Probe per-item RAM cache first (parallel when partition is large).
    let mut slots: Vec<Option<Arc<ScannedItemHeapFact>>> = vec![None; present_items.len()];
    let mut miss_entries: Vec<(usize, Option<crate::daemon::ItemHeapFactKey>)> = Vec::new();
    if let Some(ref lookup) = item_cache {
        let indices: Vec<usize> = (0..present_items.len()).collect();
        let probed: Vec<(
            Option<crate::daemon::ItemHeapFactKey>,
            Option<Arc<ScannedItemHeapFact>>,
        )> = if allow_inner_par && indices.len() >= 128 && crate::par::num_threads() > 1 {
            crate::par::map(&indices, |&i| {
                let (name, item) = present_items[i];
                let key = (lookup.key_fn)(name, item);
                let hit = key.and_then(|k| lookup.cache.get(k));
                (key, hit)
            })
        } else {
            indices
                .into_iter()
                .map(|i| {
                    let (name, item) = present_items[i];
                    let key = (lookup.key_fn)(name, item);
                    let hit = key.and_then(|k| lookup.cache.get(k));
                    (key, hit)
                })
                .collect()
        };
        for (i, (key, hit)) in probed.into_iter().enumerate() {
            if let Some(cached) = hit {
                slots[i] = Some(cached);
            } else {
                miss_entries.push((i, key));
            }
        }
    } else {
        for i in 0..present_items.len() {
            miss_entries.push((i, None));
        }
    }

    if !miss_entries.is_empty() {
        // Build `tail_ptr_maps`, `smi_adt_by_table`, and `rc_entries_by_table` ONLY for
        // `TypeTable`s touched by misses.
        let mut type_maps = SharedTypeTableMaps {
            tail_ptr_maps: LookupMap::new(),
            smi_adt_by_table: LookupMap::new(),
            rc_entries_by_table: LookupMap::new(),
        };
        for &(i, _) in &miss_entries {
            let item = present_items[i].1;
            let Some(interns) = item.jir.interns() else {
                continue;
            };
            let tkey = TypeTableKey::of(&interns.types);
            type_maps.tail_ptr_maps.entry(tkey).or_insert_with(|| {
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
            type_maps.smi_adt_by_table.entry(tkey).or_insert_with(|| {
                let mut contained = BTreeSet::new();
                collect_adt_contained_smi_vecs(&interns.types, interns, &mut contained);
                contained.into_iter().collect()
            });
            if !matches!(
                item.jir,
                crate::item::LinkJir::Encoded {
                    linked_interns: None,
                    ..
                }
            ) {
                type_maps
                    .rc_entries_by_table
                    .entry(tkey)
                    .or_insert_with(|| {
                        let entries =
                            collect_rc_family_entries(&interns.types, interns, std_crate_ids);
                        (!entries.is_empty()).then(|| Arc::new(entries))
                    });
            }
        }

        let env = ItemScanEnv {
            table,
            funcs,
            std_crate_ids,
            pod_flat,
            type_maps: &type_maps,
        };

        let workers = crate::par::num_threads();
        let scanned_misses: Vec<(
            usize,
            Option<crate::daemon::ItemHeapFactKey>,
            Arc<ScannedItemHeapFact>,
        )> = if allow_inner_par && miss_entries.len() >= 32 && workers > 1 {
            let mut weighted: Vec<(usize, usize, Option<crate::daemon::ItemHeapFactKey>)> =
                miss_entries
                    .into_iter()
                    .map(|(i, key)| {
                        let (name, _) = present_items[i];
                        let w = funcs
                            .get(name)
                            .and_then(|r| r.as_ref().ok())
                            .map_or(1, |f| {
                                f.borrow()
                                    .blocks
                                    .iter()
                                    .map(|blk| blk.plain_ops.len() + 2)
                                    .sum()
                            });
                        (w, i, key)
                    })
                    .collect();
            weighted.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let n_chunks = (workers * 4).clamp(1, weighted.len());
            let mut chunks: Vec<Vec<(usize, Option<crate::daemon::ItemHeapFactKey>)>> =
                (0..n_chunks).map(|_| Vec::new()).collect();
            for (pos, (_, i, key)) in weighted.into_iter().enumerate() {
                chunks[pos % n_chunks].push((i, key));
            }
            crate::par::map(&chunks, |chunk| {
                let mut caches = ItemScanCaches::default();
                let mut out = Vec::with_capacity(chunk.len());
                for &(i, key) in chunk {
                    let (name, item) = present_items[i];
                    let scanned = Arc::new(scan_single_item(&env, &mut caches, name, item));
                    out.push((i, key, scanned));
                }
                out
            })
            .into_iter()
            .flatten()
            .collect()
        } else {
            let mut caches = ItemScanCaches::default();
            miss_entries
                .into_iter()
                .map(|(i, key)| {
                    let (name, item) = present_items[i];
                    let scanned = Arc::new(scan_single_item(&env, &mut caches, name, item));
                    (i, key, scanned)
                })
                .collect()
        };

        for (i, key, scanned) in scanned_misses {
            if let (Some(ref lookup), Some(k)) = (&item_cache, key) {
                lookup.cache.insert(k, Arc::clone(&scanned));
            }
            slots[i] = Some(scanned);
        }
    }

    // Deterministically assemble `PartitionHeapFacts` in exact `sorted_names` order.
    let mut str_pool = StrPoolBuilder::default();
    let mut items = Vec::with_capacity(slots.len());
    let mut vec_int_types: BTreeMap<u32, (Vec<TypeId>, bool)> = BTreeMap::new();
    let mut rc_retype_types: BTreeMap<u32, Vec<TypeId>> = BTreeMap::new();
    let mut unowned_vec_consumers: BTreeMap<u32, Vec<TypeId>> = BTreeMap::new();
    let mut item_vec_tys: BTreeMap<u32, TypeId> = BTreeMap::new();
    let mut item_rc_slice_tys: BTreeMap<u32, (TypeId, Option<TypeId>)> = BTreeMap::new();
    let mut ptr_world_items: BTreeMap<u32, PtrWorldPartitionSummary> = BTreeMap::new();
    let mut offset0_only_params: BTreeMap<u32, Vec<PartOffset0ParamSummary>> = BTreeMap::new();
    let mut smi_arr_adt_contained: BTreeMap<u32, Vec<TypeId>> = BTreeMap::new();
    let mut smi_arr_cloned: BTreeMap<u32, Vec<TypeId>> = BTreeMap::new();
    let mut smi_arr_disqualified: BTreeMap<u32, Vec<TypeId>> = BTreeMap::new();
    let mut unboxed_box_candidates: BTreeMap<u32, Vec<(TypeId, UnboxedBoxMeta)>> = BTreeMap::new();
    let mut unboxed_box_disqualified: BTreeMap<u32, Vec<TypeId>> = BTreeMap::new();
    let mut bare_arr_disqualified: BTreeMap<u32, Vec<TypeId>> = BTreeMap::new();
    let mut drop_glues_map: BTreeMap<TypeId, JsName> = BTreeMap::new();
    let mut rc_tables: Vec<Vec<RcFamilyEntry>> = Vec::new();
    let mut rc_table_dedup: BTreeMap<Vec<RcFamilyEntry>, u32> = BTreeMap::new();
    let mut item_rc_table: BTreeMap<u32, u32> = BTreeMap::new();
    let mut item_rc_hooks: BTreeMap<u32, PartRcHookItem> = BTreeMap::new();
    let mut item_rc_call_edges: BTreeMap<u32, Vec<PartRcCallEdge>> = BTreeMap::new();
    let mut native_rc_audit: BTreeMap<u32, PartNativeRcAudit> = BTreeMap::new();
    let mut dyn_drop_funcs: BTreeMap<u32, DynDropFuncFacts> = BTreeMap::new();
    let mut dyn_drop_vtables: BTreeMap<u32, DynDropVtableFact<u32>> = BTreeMap::new();
    let mut id_free_array_params: BTreeMap<u32, Vec<PartFieldRefParamSummary>> = BTreeMap::new();

    for (idx, slot) in slots.into_iter().enumerate() {
        let scanned = slot.expect("invariant: every present item was cached or scanned");
        let item_idx = idx as u32;
        let item_name = present_items[idx].0;
        let map: Vec<u32> = scanned
            .local_strs
            .iter()
            .map(|s| str_pool.intern_name(s))
            .collect();
        items.push(remap_item_heap_fact(&scanned.fact, &map));
        for &ty in &scanned.drop_glue_tys {
            drop_glues_map
                .entry(ty)
                .or_insert_with(|| item_name.clone());
        }
        if let Some(entries) = &scanned.rc_family_entries {
            let tbl_idx = if let Some(&existing) = rc_table_dedup.get(entries.as_ref()) {
                existing
            } else {
                let next = rc_tables.len() as u32;
                rc_table_dedup.insert((**entries).clone(), next);
                rc_tables.push((**entries).clone());
                next
            };
            item_rc_table.insert(item_idx, tbl_idx);
        }
        if let Some(hook) = &scanned.item_rc_hook {
            item_rc_hooks.insert(item_idx, hook.clone());
        }
        if !scanned.rc_call_edges.is_empty() {
            let remapped: Vec<PartRcCallEdge> = scanned
                .rc_call_edges
                .iter()
                .map(|e| PartRcCallEdge {
                    callee: map[e.callee as usize],
                    target: e.target,
                    drop_tys: e.drop_tys.clone(),
                })
                .collect();
            item_rc_call_edges.insert(item_idx, remapped);
        }
        if let Some(audit) = &scanned.native_rc_audit {
            native_rc_audit.insert(item_idx, (**audit).clone());
        }
        if let Some(df) = &scanned.dyn_drop_func {
            dyn_drop_funcs.insert(item_idx, (**df).clone());
        }
        if let Some(vt) = &scanned.dyn_drop_vtable {
            dyn_drop_vtables.insert(
                item_idx,
                DynDropVtableFact {
                    concrete: vt.concrete,
                    trait_ref: vt.trait_ref,
                    opaque: vt.opaque,
                    drop_deps: vt.drop_deps.clone(),
                    super_vtables: vt.super_vtables.iter().map(|&s| map[s as usize]).collect(),
                },
            );
        }
        if !scanned.id_free_array_params.is_empty() {
            id_free_array_params.insert(
                item_idx,
                remap_field_ref_param_summaries(&scanned.id_free_array_params, &map),
            );
        }
        if let Some(v) = &scanned.vec_int_types {
            vec_int_types.insert(item_idx, v.clone());
        }
        if !scanned.rc_retype_types.is_empty() {
            rc_retype_types.insert(item_idx, scanned.rc_retype_types.clone());
        }
        if !scanned.unowned_vec_consumers.is_empty() {
            unowned_vec_consumers.insert(item_idx, scanned.unowned_vec_consumers.clone());
        }
        if let Some(vt) = scanned.item_vec_ty {
            item_vec_tys.insert(item_idx, vt);
        }
        if let Some(rc) = scanned.item_rc_slice_ty {
            item_rc_slice_tys.insert(item_idx, rc);
        }
        if let Some(pw) = &scanned.ptr_world_item {
            ptr_world_items.insert(item_idx, pw.clone());
        }
        if !scanned.offset0_only_params.is_empty() {
            let remapped: Vec<PartOffset0ParamSummary> = scanned
                .offset0_only_params
                .iter()
                .map(|p| PartOffset0ParamSummary {
                    param_idx: p.param_idx,
                    writes: p.writes,
                    deps: p
                        .deps
                        .iter()
                        .map(|&(callee, arg_idx)| (map[callee as usize], arg_idx))
                        .collect(),
                })
                .collect();
            offset0_only_params.insert(item_idx, remapped);
        }
        if !scanned.smi_arr_adt_contained.is_empty() {
            smi_arr_adt_contained.insert(item_idx, scanned.smi_arr_adt_contained.clone());
        }
        if !scanned.smi_arr_cloned.is_empty() {
            smi_arr_cloned.insert(item_idx, scanned.smi_arr_cloned.clone());
        }
        if !scanned.smi_arr_disqualified.is_empty() {
            smi_arr_disqualified.insert(item_idx, scanned.smi_arr_disqualified.clone());
        }
        if !scanned.unboxed_box_candidates.is_empty() {
            unboxed_box_candidates.insert(item_idx, scanned.unboxed_box_candidates.clone());
        }
        if !scanned.unboxed_box_disqualified.is_empty() {
            unboxed_box_disqualified.insert(item_idx, scanned.unboxed_box_disqualified.clone());
        }
        if !scanned.bare_arr_disqualified.is_empty() {
            bare_arr_disqualified.insert(item_idx, scanned.bare_arr_disqualified.clone());
        }
    }

    let vtables: Vec<(
        TypeId,
        Option<mires_object::jir::semantic::TraitRefKey>,
        u32,
    )> = vtables_set
        .into_iter()
        .map(|(concrete, principal, vname)| (concrete, principal, str_pool.intern_name(&vname)))
        .collect();
    let drop_glues: Vec<(TypeId, u32)> = drop_glues_map
        .into_iter()
        .map(|(ty, gname)| (ty, str_pool.intern_name(&gname)))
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
        referenced_smi_vec_types: ref_smi_vec_types.into_iter().collect(),
        referenced_unboxed_box_types: ref_unboxed_box_types.into_iter().collect(),
        vec_int_types,
        rc_retype_types,
        unowned_vec_consumers,
        item_vec_tys,
        item_rc_slice_tys,
        ptr_world_items,
        offset0_only_params,
        std_crate_ids: std_crate_ids.iter().copied().collect(),
        smi_arr_adt_contained,
        smi_arr_cloned,
        smi_arr_disqualified,
        unboxed_box_candidates,
        unboxed_box_disqualified,
        bare_arr_disqualified,
        drop_glues,
        rc_tables,
        item_rc_table,
        item_rc_hooks,
        item_rc_call_edges,
        native_rc_audit,
        referenced_dyn_principals: ref_dyn_principals.into_iter().collect(),
        referenced_dyn_tys: ref_dyn_tys.into_iter().collect(),
        dyn_drop_funcs,
        dyn_drop_vtables,
        id_free_array_params,
    }
}

/// Scans ONLY `partition_items` (never requiring sibling partitions' bodies or `Func`s to be
/// decoded) into a compact, deterministic [`PartitionHeapFacts`] summary.
#[cfg(test)]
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
    let mut scanner =
        PartitionFactsScanner::new(table, funcs, &sorted_names, std_crate_ids, pod_flat);
    for name in sorted_names {
        scanner.scan_item(name);
    }
    scanner.finish()
}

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
pub(super) struct StrPoolBuilder {
    index: LookupMap<JsName, u32>,
    pub(super) strs: Vec<JsName>,
}

impl StrPoolBuilder {
    pub(super) fn intern_str(&mut self, s: &str) -> u32 {
        if let Some(&idx) = self.index.get(s) {
            return idx;
        }
        let idx = self.strs.len() as u32;
        let name = JsName::new(s.to_owned());
        self.strs.push(name.clone());
        self.index.insert(name, idx);
        idx
    }

    pub(super) fn intern_name(&mut self, name: &JsName) -> u32 {
        if let Some(&idx) = self.index.get(name.as_str()) {
            return idx;
        }
        let idx = self.strs.len() as u32;
        self.strs.push(name.clone());
        self.index.insert(name.clone(), idx);
        idx
    }
}

fn to_part_rc_hook_target(
    ty_table: &mires_object::jir::types::TypeTable,
    target: NativeRcHookTarget,
) -> PartRcHookTarget {
    match target {
        NativeRcHookTarget::Handle(h) => PartRcHookTarget::Handle(h),
        NativeRcHookTarget::Pointee(pointee_ty) => PartRcHookTarget::Pointee {
            pointee_ty,
            peeled_pointee_ty: ty_table.peeled(pointee_ty),
            elig_non_fat: pointee_is_native_rc_eligible(ty_table, pointee_ty, false, false),
            elig_fat: pointee_is_native_rc_eligible(ty_table, pointee_ty, true, false),
        },
    }
}

fn collect_rc_drop_tys(
    ty_table: &mires_object::jir::types::TypeTable,
    elem_tys: Option<(TypeId, Option<TypeId>)>,
) -> Vec<TypeId> {
    let Some((pointee, slice_elem)) = elem_tys else {
        return Vec::new();
    };
    let mut out = vec![pointee, ty_table.peeled(pointee)];
    if let Some(elem) = slice_elem {
        out.push(elem);
        out.push(ty_table.peeled(elem));
    }
    out.sort_unstable();
    out.dedup();
    out
}

struct ExtractedJirEdges {
    bv_direct_refs: Vec<u32>,
    unsize_vtable_queries: Vec<(TypeId, Option<mires_object::jir::semantic::TraitRefKey>)>,
    jir_callees: Vec<HeapCalleeEdge>,
    rc_call_edges: Vec<PartRcCallEdge>,
    conv_flags: u64,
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
    let mut unsize_queries: BTreeSet<(TypeId, Option<mires_object::jir::semantic::TraitRefKey>)> =
        BTreeSet::new();
    let mut heap_edges: BTreeSet<(&str, HeapCalleeGuard)> = BTreeSet::new();
    let mut rc_edges_set: BTreeSet<(&str, PartRcHookTarget, Vec<TypeId>)> = BTreeSet::new();
    let mut always_callees: BTreeSet<&str> = BTreeSet::new();
    let mut has_closure_coercion = false;
    let mut has_host = false;
    let mut conv_flags = 0u64;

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
                        if let CallSemantic::Standard(std_op) = semantic {
                            if std_op.is_native_rc_or_weak() {
                                if let Some(target) = classify_native_rc_call_target(
                                    func, ty_table, op.result, *std_op, args,
                                ) {
                                    let part_target = to_part_rc_hook_target(ty_table, target);
                                    let drop_tys = collect_rc_drop_tys(
                                        ty_table,
                                        native_rc_drop_elem_tys(
                                            ty_table,
                                            *std_op,
                                            args.first().and_then(|&a| func.ty(a)),
                                        ),
                                    );
                                    rc_edges_set.insert((s, part_target, drop_tys));
                                    continue;
                                }
                            }
                        }
                        let guard = match semantic {
                            CallSemantic::Standard(std_op) => {
                                if std_op.is_native_rc_or_weak() {
                                    HeapCalleeGuard::Always
                                } else if let Some((_, intercept)) = vec_method_intercept(
                                    func, ty_table, interns, op.result, *std_op, args,
                                ) {
                                    match intercept {
                                        VecMethodIntercept::NativeVec => {
                                            HeapCalleeGuard::VecResizeTa
                                        }
                                        VecMethodIntercept::NativeVecAndString => {
                                            HeapCalleeGuard::DropMask(DROP_SKIP_NVEC_NSTR)
                                        }
                                    }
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

    let rc_call_edges: Vec<PartRcCallEdge> = rc_edges_set
        .into_iter()
        .map(|(s, target, drop_tys)| PartRcCallEdge {
            callee: str_pool.intern_str(s),
            target,
            drop_tys,
        })
        .collect();

    let bv_direct_refs: Vec<u32> = bv_refs
        .into_iter()
        .map(|s| str_pool.intern_str(s))
        .collect();
    let unsize_vtable_queries: Vec<(TypeId, Option<mires_object::jir::semantic::TraitRefKey>)> =
        unsize_queries
            .into_iter()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();

    ExtractedJirEdges {
        bv_direct_refs,
        unsize_vtable_queries,
        jir_callees,
        rc_call_edges,
        conv_flags,
    }
}

const fn std_op_ever_skipped_in_reachability(op: StandardOperation) -> bool {
    InterceptedOpPolicy::all_intercepted().skips_hook_in_reachability(op)
}

fn fallback_item_flags(item: &LinkItem) -> u64 {
    if crate::link::compile::is_weak_getrandom_fallback(item) {
        return FLAG_WEAK_GETRANDOM_FALLBACK;
    }
    let mut flags = 0u64;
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

struct PartitionRefTypesOut<'a> {
    adt_defs: &'a mut BTreeSet<DefinitionId>,
    adt_types: &'a mut BTreeSet<TypeId>,
    non_adt_keys: &'a mut BTreeSet<NonAdtBoxKey>,
    zst_keys: &'a mut BTreeSet<ZstKey>,
    arr_vec_types: &'a mut BTreeSet<TypeId>,
    smi_vec_types: &'a mut BTreeSet<TypeId>,
    unboxed_box_types: &'a mut BTreeSet<TypeId>,
    dyn_principals: &'a mut BTreeSet<DefinitionId>,
    dyn_tys: &'a mut BTreeSet<TypeId>,
    has_native_type_candidate: &'a mut bool,
}

fn collect_partition_referenced_types(interns: &Interns, out: PartitionRefTypesOut<'_>) {
    let PartitionRefTypesOut {
        adt_defs,
        adt_types,
        non_adt_keys,
        zst_keys,
        arr_vec_types,
        smi_vec_types,
        unboxed_box_types,
        dyn_principals,
        dyn_tys,
        has_native_type_candidate,
    } = out;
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
        if let Some(vec_ty) = smi_i32_u32_vec_ty(ty_table, interns, desc.id) {
            smi_vec_types.insert(vec_ty);
        }
        if is_global_box_ty(ty_table, desc.id) {
            unboxed_box_types.insert(desc.id);
        }
        if let TypeKind::Dynamic {
            principal: Some(key),
            ..
        } = &desc.kind
        {
            dyn_principals.insert(key.def);
            dyn_tys.insert(peeled);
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
) -> (u64, Option<Box<PartRawAllocSummary>>) {
    let (bv_haz, raw_alloc_summary) = analyze_func_for_partition_with_raw_alloc(
        item,
        func,
        interns,
        table,
        std_crate_ids,
        pod_flat,
    );
    let mut bv_flags = 0u64;
    if bv_haz.raw_byte_derefs() {
        bv_flags |= FLAG_BV_RAW_BYTE_DEREFS;
    }
    if bv_haz.scalar_byte_views() {
        bv_flags |= FLAG_BV_SCALAR_BYTE_VIEWS;
    }
    if bv_haz.raw_alloc_candidate() {
        bv_flags |= FLAG_BV_RAW_ALLOC_CANDIDATE;
    }
    if bv_haz.has_catch_unwind_checks() {
        bv_flags |= FLAG_BV_CATCH_UNWIND_CHECKS;
    }
    if bv_haz.byte_unscale_cast() {
        bv_flags |= FLAG_BV_BYTE_UNSCALE_CAST;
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
) -> u64 {
    let w2 = scan_func_for_world2_flags(func, ty_table, interns);
    let mut bits = 0u64;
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
