//! Narrow per-partition Stage 2 cache-slice hashing over [`HeapPlan`] and [`PartitionHeapFacts`].

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use mires_object::jir::hash::Hasher128;
use mires_object::jir::semantic::DefinitionId;
use mires_object::jir::types::TypeId;

use crate::analysis::byte_views::ByteViewPlan;
use crate::item::JsName;

use super::wire::{encode_float_width, encode_int_width};
use super::{PartRcHookTarget, PartitionHeapFacts};
use crate::analysis::heap::native_rc::NativeRcPlan;
use crate::analysis::heap::{
    AddrFreeRefParams, HeapPlan, HeapPlanExt, NonAdtBoxKey, NonAdtElemKey, TrackedSet,
    TypedHeapMode, ZstKey,
};

fn dedup_sorted<T: Copy + Ord>(slice: &[T]) -> Cow<'_, [T]> {
    if slice.windows(2).all(|w| w[0] < w[1]) {
        Cow::Borrowed(slice)
    } else {
        let mut sorted: Vec<T> = slice.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        Cow::Owned(sorted)
    }
}

fn hash_non_adt_key_slice(
    hasher: &mut Hasher128,
    referenced: &[NonAdtBoxKey],
    non_adt_sorted: bool,
    contains: impl Fn(&NonAdtBoxKey) -> bool,
) {
    if non_adt_sorted {
        for key in referenced {
            if contains(key) {
                hasher.write(&[1]);
                hash_non_adt_box_key(hasher, key);
            }
        }
    } else {
        let mut sorted: Vec<&NonAdtBoxKey> = referenced.iter().collect();
        sorted.sort();
        sorted.dedup();
        for key in sorted {
            if contains(key) {
                hasher.write(&[1]);
                hash_non_adt_box_key(hasher, key);
            }
        }
    }
}

fn hash_field_pair_slice(
    hasher: &mut Hasher128,
    section: u8,
    referenced_adt_types: &[TypeId],
    fields: &BTreeSet<(TypeId, u32)>,
) {
    hasher.write(&[section]);
    if !fields.is_empty() {
        for &ty in dedup_sorted(referenced_adt_types).as_ref() {
            for &(_, field_idx) in fields.range((ty, 0)..=(ty, u32::MAX)) {
                hasher.write(&[1]);
                hasher.write(&ty.0.to_le_bytes());
                hasher.write(&field_idx.to_le_bytes());
            }
        }
    }
}

fn hash_symbol_param_slices(
    hasher: &mut Hasher128,
    facts: &PartitionHeapFacts,
    item_filter: Option<&BTreeSet<&str>>,
    identity_free_array_params: &BTreeMap<JsName, u64>,
    addr_free_ref_params: &AddrFreeRefParams,
    std_crate_ids: &BTreeSet<u64>,
    unsize_vtables: &BTreeMap<(TypeId, Option<DefinitionId>), u8>,
) {
    // Sections 8 & 9 share the partition-relevant symbol mask over `facts.str_pool`.
    let rel_symbols = (!identity_free_array_params.is_empty() || !addr_free_ref_params.is_empty())
        .then(|| {
            let mut seen: Vec<bool> = vec![false; facts.str_pool.len()];
            for item in &facts.items {
                if item_filter
                    .is_some_and(|set| !set.contains(facts.str_pool[item.name as usize].as_str()))
                {
                    continue;
                }
                seen[item.name as usize] = true;
                for edge in &item.jir_callees {
                    seen[edge.callee as usize] = true;
                }
                for &r in &item.item_refs {
                    seen[r as usize] = true;
                }
            }
            for edges in facts.item_rc_call_edges.values() {
                for edge in edges {
                    seen[edge.callee as usize] = true;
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

    // Section 9: Partition-referenced `addr_free_ref_params`, `std_crate_ids`, and `unsize_vtables`.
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
    }
    for &cid in std_crate_ids {
        hasher.write(&[3]);
        hasher.write(&cid.to_le_bytes());
    }
    if !unsize_vtables.is_empty() {
        let mut matched_vtables: Vec<(TypeId, Option<DefinitionId>, u8)> = Vec::new();
        for item in &facts.items {
            if item_filter
                .is_some_and(|set| !set.contains(facts.str_pool[item.name as usize].as_str()))
            {
                continue;
            }
            for &query in &item.unsize_vtable_queries {
                let coarse = (
                    query.0,
                    query.1.map(mires_object::jir::semantic::TraitRefKey::def),
                );
                if let Some(&mask) = unsize_vtables.get(&coarse) {
                    matched_vtables.push((coarse.0, coarse.1, mask));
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

fn collect_partition_rel_rc_tys(
    facts: &PartitionHeapFacts,
    item_filter: Option<&BTreeSet<&str>>,
) -> BTreeSet<TypeId> {
    let item_included = |item_idx: u32| -> bool {
        let Some(set) = item_filter else {
            return true;
        };
        facts
            .items
            .get(item_idx as usize)
            .is_some_and(|it| set.contains(facts.str_pool[it.name as usize].as_str()))
    };
    let mut rel_rc_tys: BTreeSet<TypeId> = facts.referenced_adt_types.iter().copied().collect();
    for (&idx, &(tail_ty, elem_ty)) in &facts.item_rc_slice_tys {
        if item_included(idx) {
            rel_rc_tys.insert(tail_ty);
            if let Some(e) = elem_ty {
                rel_rc_tys.insert(e);
            }
        }
    }
    for (&idx, tys) in &facts.rc_retype_types {
        if item_included(idx) {
            rel_rc_tys.extend(tys.iter().copied());
        }
    }
    if item_filter.is_some() {
        for (&idx, &tbl_idx) in &facts.item_rc_table {
            if item_included(idx) {
                if let Some(entries) = facts.rc_tables.get(tbl_idx as usize) {
                    for e in entries {
                        rel_rc_tys.insert(e.handle_ty);
                        rel_rc_tys.insert(e.peeled_pointee_ty);
                    }
                }
            }
        }
    } else {
        for entries in &facts.rc_tables {
            for e in entries {
                rel_rc_tys.insert(e.handle_ty);
                rel_rc_tys.insert(e.peeled_pointee_ty);
            }
        }
    }
    for (&idx, hook) in &facts.item_rc_hooks {
        if !item_included(idx) {
            continue;
        }
        match hook.target {
            PartRcHookTarget::Handle(h) => {
                rel_rc_tys.insert(h);
            }
            PartRcHookTarget::Pointee {
                pointee_ty,
                peeled_pointee_ty,
                ..
            } => {
                rel_rc_tys.insert(pointee_ty);
                rel_rc_tys.insert(peeled_pointee_ty);
            }
        }
    }
    for (&idx, edges) in &facts.item_rc_call_edges {
        if !item_included(idx) {
            continue;
        }
        for edge in edges {
            match edge.target {
                PartRcHookTarget::Handle(h) => {
                    rel_rc_tys.insert(h);
                }
                PartRcHookTarget::Pointee {
                    pointee_ty,
                    peeled_pointee_ty,
                    ..
                } => {
                    rel_rc_tys.insert(pointee_ty);
                    rel_rc_tys.insert(peeled_pointee_ty);
                }
            }
        }
    }
    for (&idx, audit) in &facts.native_rc_audit {
        if !item_included(idx) {
            continue;
        }
        rel_rc_tys.extend(audit.handles.iter().copied());
        rel_rc_tys.extend(audit.from_vec_deps.iter().map(|&(_, r)| r));
        rel_rc_tys.extend(audit.from_string_deps.iter().copied());
        rel_rc_tys.extend(audit.raw_map_handles.iter().copied());
        rel_rc_tys.extend(audit.count_obs_handles.iter().copied());
        rel_rc_tys.extend(audit.intrusive_disq_handles.iter().copied());
        rel_rc_tys.extend(audit.intrusive_disq_pointees.iter().copied());
    }
    rel_rc_tys
}

/// Hashes the partition-relevant slice of [`NativeRcPlan`] (`raw_map_handles` and
/// `count_observed_handles`) into `hasher` so changes to an unrelated crate's `Rc` family never
/// invalidate this partition's Stage 2 cache key.
#[cfg(test)]
pub(super) fn hash_native_rc_plan_slice(
    hasher: &mut Hasher128,
    facts: &PartitionHeapFacts,
    plan: Option<&NativeRcPlan>,
) {
    hash_native_rc_plan_slice_filtered(hasher, facts, None, plan);
}

fn hash_native_rc_plan_slice_filtered(
    hasher: &mut Hasher128,
    facts: &PartitionHeapFacts,
    item_filter: Option<&BTreeSet<&str>>,
    plan: Option<&NativeRcPlan>,
) {
    hasher.write(&[15]);
    let Some(plan) = plan else {
        hasher.write(&[0]);
        return;
    };
    hasher.write(&[
        1,
        u8::from(plan.raw_map_handles.is_all()),
        u8::from(plan.count_observed_handles.is_all()),
    ]);
    let raw_exact = plan.raw_map_handles.exact().filter(|s| !s.is_empty());
    let obs_exact = plan
        .count_observed_handles
        .exact()
        .filter(|s| !s.is_empty());
    if raw_exact.is_some() || obs_exact.is_some() {
        let rel_rc_tys = collect_partition_rel_rc_tys(facts, item_filter);
        if let Some(exact) = raw_exact {
            for &ty in &rel_rc_tys {
                if exact.contains(&ty) {
                    hasher.write(&[1]);
                    hasher.write(&ty.0.to_le_bytes());
                }
            }
        }
        hasher.write(&[0]);
        if let Some(exact) = obs_exact {
            for &ty in &rel_rc_tys {
                if exact.contains(&ty) {
                    hasher.write(&[1]);
                    hasher.write(&ty.0.to_le_bytes());
                }
            }
        }
        hasher.write(&[0]);
    }
}

fn hash_ext_slice(
    hasher: &mut Hasher128,
    facts: &PartitionHeapFacts,
    item_filter: Option<&BTreeSet<&str>>,
    ext: Option<&HeapPlanExt>,
) {
    let item_included = |item_idx: u32| -> bool {
        let Some(set) = item_filter else {
            return true;
        };
        facts
            .items
            .get(item_idx as usize)
            .is_some_and(|it| set.contains(facts.str_pool[it.name as usize].as_str()))
    };
    // Section 11: Narrow partition-referenced extended per-type container, box-array, and
    // PtrWorldPlan state (so unrelated partitions never bust this partition's cache key).
    hasher.write(&[11]);
    let Some(ext) = ext else {
        hasher.write(&[0]);
        return;
    };
    hasher.write(&[
        1,
        u8::from(ext.vec_internally_accessed.is_all()),
        u8::from(ext.vec_from_raw_disqualified.is_all()),
        u8::from(ext.rc_retyped.is_all()),
        u8::from(ext.native_rc.disqualified_pointees.is_all()),
        u8::from(ext.boxed_array_elems.is_all()),
        u8::from(ext.isolated_raw_alloc_needs_byte_slice_ref),
    ]);
    if let Some(exact) = ext
        .native_rc
        .disqualified_pointees
        .exact()
        .filter(|s| !s.is_empty())
    {
        hasher.write(&(exact.len() as u64).to_le_bytes());
        for &ty in exact {
            hasher.write(&ty.0.to_le_bytes());
        }
    }
    hasher.write(&[0]);
    let vec_int_exact = ext
        .vec_internally_accessed
        .exact()
        .filter(|s| !s.is_empty());
    let vec_raw_exact = ext
        .vec_from_raw_disqualified
        .exact()
        .filter(|s| !s.is_empty());
    let rel_vec_tys: BTreeSet<TypeId> = if vec_int_exact.is_some() || vec_raw_exact.is_some() {
        let mut s: BTreeSet<TypeId> = facts.referenced_adt_types.iter().copied().collect();
        for (&idx, &ty) in &facts.item_vec_tys {
            if item_included(idx) {
                s.insert(ty);
            }
        }
        for (&idx, (tys, _)) in &facts.vec_int_types {
            if item_included(idx) {
                s.extend(tys.iter().copied());
            }
        }
        s
    } else {
        BTreeSet::new()
    };
    if let Some(exact) = vec_int_exact {
        for &ty in &rel_vec_tys {
            if exact.contains(&ty) {
                hasher.write(&[1]);
                hasher.write(&ty.0.to_le_bytes());
            }
        }
    }
    hasher.write(&[0]);
    if let Some(exact) = vec_raw_exact {
        for &ty in &rel_vec_tys {
            if exact.contains(&ty) {
                hasher.write(&[1]);
                hasher.write(&ty.0.to_le_bytes());
            }
        }
    }
    hasher.write(&[0]);
    if let Some(exact) = ext.rc_retyped.exact().filter(|s| !s.is_empty()) {
        let rel_rc_tys = collect_partition_rel_rc_tys(facts, item_filter);
        for &ty in &rel_rc_tys {
            if exact.contains(&ty) {
                hasher.write(&[1]);
                hasher.write(&ty.0.to_le_bytes());
            }
        }
    }
    hasher.write(&[0]);
    if let Some(exact) = ext.boxed_array_elems.exact().filter(|s| !s.is_empty()) {
        let rel_defs = dedup_sorted(&facts.referenced_adt_defs);
        for elem in exact {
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
            facts
                .ptr_world_items
                .iter()
                .filter_map(|(&idx, summary)| item_included(idx).then_some(summary)),
            &facts.referenced_adt_defs,
        );
    } else {
        hasher.write(&[0]);
    }
}

fn hash_zst_slice(
    hasher: &mut Hasher128,
    facts: &PartitionHeapFacts,
    observed_zst_fields: &TrackedSet<ZstKey>,
) {
    hasher.write(&[5]);
    let Some(exact) = observed_zst_fields.exact() else {
        return;
    };
    if exact.is_empty() {
        return;
    }
    for &key in dedup_sorted(&facts.referenced_zst_keys).as_ref() {
        if exact.contains(&key) {
            hasher.write(&[1]);
            hash_zst_key(hasher, key);
        }
    }
}

fn hash_adt_def_slice(
    hasher: &mut Hasher128,
    tag: u8,
    referenced_adt_defs: &[DefinitionId],
    defs: &BTreeSet<DefinitionId>,
) {
    hasher.write(&[tag]);
    if !defs.is_empty() {
        for &def in dedup_sorted(referenced_adt_defs).as_ref() {
            if defs.contains(&def) {
                hasher.write(&[1]);
                hash_def_id(hasher, def);
            }
        }
    }
}

/// Hashes ONLY the global heap/byte-view flags and the partition-relevant slices of [`HeapPlan`]
/// referenced by `facts` into `hasher`, so adding an unrelated boxed ADT, raw-projected ADT, ZST
/// marker, or packed `Vec` in another crate never invalidates this partition's Stage 2 cache key.
pub(crate) fn hash_partition_heap_slice(
    hasher: &mut Hasher128,
    facts: &PartitionHeapFacts,
    heap: &HeapPlan,
    byte_views: ByteViewPlan,
    plain_box_only: bool,
    has_int_to_ptr: bool,
) {
    hash_partition_heap_slice_filtered(
        hasher,
        facts,
        None,
        heap,
        byte_views,
        plain_box_only,
        has_int_to_ptr,
    );
}

/// Like [`hash_partition_heap_slice`], optionally restricting per-item sections (array/addr-free
/// params, unsize vtables, per-item container/Rc refs, and `PtrWorld` item summaries) to the exact
/// `item_filter` subset imported or devirtualized from `facts`'s partition. Partition-wide
/// `referenced_*` type sets remain hashed as a sound superset of the filtered items' types.
pub(crate) fn hash_partition_heap_slice_filtered(
    hasher: &mut Hasher128,
    facts: &PartitionHeapFacts,
    item_filter: Option<&BTreeSet<&str>>,
    heap: &HeapPlan,
    byte_views: ByteViewPlan,
    plain_box_only: bool,
    has_int_to_ptr: bool,
) {
    hasher.write(b"mires.heap_slice.v1\0");

    // Exhaustively destructure `HeapPlan` so adding any future field forces classifying it here.
    let HeapPlan {
        typed_heap_mode,
        world2_mode,
        flags,
        raw_alloc_reach,
        boxed_defs,
        boxed_non_adt_keys,
        raw_field_projected_defs,
        raw_field_projected_non_adt_keys,
        slot_mutated_boxed_defs,
        smi_u32_fields,
        split_i64_fields,
        packed_arr_vec_types,
        smi_arr_vec_types,
        bare_arr_vec_types,
        unboxed_box_types,
        identity_free_array_params,
        addr_free_ref_params,
        unsize_vtables,
        std_crate_ids,
        observed_zst_fields,
        ext,
    } = heap;

    let any_boxed = heap.any_boxed();
    let bv_tag = match byte_views {
        ByteViewPlan::ProxyFreeElideScalar => 0u8,
        ByteViewPlan::DirectInline => 1u8,
        ByteViewPlan::RawByteDerefs => 2u8,
        ByteViewPlan::RawByteInitialized => 3u8,
    };
    let mode_tag = match typed_heap_mode {
        TypedHeapMode::Off => 0u8,
        TypedHeapMode::BlkRegistered => 1u8,
        TypedHeapMode::Unregistered => 2u8,
    };
    use crate::analysis::heap::HeapPlanFlags;
    hasher.write(&[
        bv_tag,
        u8::from(plain_box_only),
        u8::from(has_int_to_ptr),
        u8::from(typed_heap_mode.is_unregistered()),
        mode_tag,
        world2_mode.tag(),
        u8::from(flags.has(HeapPlanFlags::NATIVE_STRING)),
        u8::from(flags.has(HeapPlanFlags::STRING_CAPACITY_OBSERVED)),
        u8::from(flags.has(HeapPlanFlags::NATIVE_VEC)),
        u8::from(flags.has(HeapPlanFlags::NATIVE_RC)),
        u8::from(flags.has(HeapPlanFlags::UTF16_STR)),
        u8::from(flags.has(HeapPlanFlags::RC_RETYPE_REACHABLE)),
        u8::from(raw_alloc_reach.any()),
        u8::from(raw_alloc_reach.non_rc()),
        u8::from(any_boxed),
        u8::from(boxed_non_adt_keys.is_all()),
        u8::from(boxed_defs.is_all()),
        u8::from(flags.has(HeapPlanFlags::FAT_STR)),
        u8::from(flags.has(HeapPlanFlags::ESCAPING_FIELD_SLOT_PTRS)),
        u8::from(observed_zst_fields.is_all()),
    ]);

    // Section 1: Partition-referenced `boxed_defs` (omitted when `All` or empty).
    if let Some(exact) = boxed_defs.exact() {
        hash_adt_def_slice(hasher, 1, &facts.referenced_adt_defs, exact);
    } else {
        hasher.write(&[1]);
    }

    // Section 2: Partition-referenced `raw_field_projected_defs`.
    hash_adt_def_slice(
        hasher,
        2,
        &facts.referenced_adt_defs,
        raw_field_projected_defs,
    );

    let non_adt_sorted = facts
        .referenced_non_adt_keys
        .windows(2)
        .all(|w| w[0] < w[1]);

    // Section 3: Partition-referenced `boxed_non_adt_keys`.
    hasher.write(&[3]);
    if let Some(exact) = boxed_non_adt_keys.exact() {
        if !exact.is_empty() {
            hash_non_adt_key_slice(
                hasher,
                &facts.referenced_non_adt_keys,
                non_adt_sorted,
                |k| exact.contains(k),
            );
        }
    }

    // Section 4: Partition-referenced `raw_field_projected_non_adt_keys`.
    hasher.write(&[4]);
    if !raw_field_projected_non_adt_keys.is_empty() {
        hash_non_adt_key_slice(
            hasher,
            &facts.referenced_non_adt_keys,
            non_adt_sorted,
            |k| raw_field_projected_non_adt_keys.contains(k),
        );
    }

    // Section 5: Partition-referenced `observed_zst_fields`.
    hash_zst_slice(hasher, facts, observed_zst_fields);

    // Section 6: Partition-referenced `packed_arr_vec_types`.
    hasher.write(&[6]);
    if flags.has(HeapPlanFlags::NATIVE_VEC) && !packed_arr_vec_types.is_empty() {
        for &ty in dedup_sorted(&facts.referenced_arr_vec_types).as_ref() {
            if packed_arr_vec_types.contains(&ty) {
                hasher.write(&[1]);
                hasher.write(&ty.0.to_le_bytes());
            }
        }
    }

    // Section 7 & 10: Partition-referenced `smi_u32_fields` and `split_i64_fields`.
    hash_field_pair_slice(hasher, 7, &facts.referenced_adt_types, smi_u32_fields);
    hash_field_pair_slice(hasher, 10, &facts.referenced_adt_types, split_i64_fields);

    // Section 8 & 9: Partition-referenced array/addr-free params, std crate IDs, and unsize vtables.
    hash_symbol_param_slices(
        hasher,
        facts,
        item_filter,
        identity_free_array_params,
        addr_free_ref_params,
        std_crate_ids,
        unsize_vtables,
    );

    // Section 11: Partition-referenced extended `HeapPlanExt` slice.
    hash_ext_slice(hasher, facts, item_filter, ext.as_deref());

    // Section 12: Partition-referenced `smi_arr_vec_types`.
    hasher.write(&[12]);
    if flags.has(HeapPlanFlags::NATIVE_VEC) && !smi_arr_vec_types.is_empty() {
        for &ty in dedup_sorted(&facts.referenced_smi_vec_types).as_ref() {
            if smi_arr_vec_types.contains(&ty) {
                hasher.write(&[1]);
                hasher.write(&ty.0.to_le_bytes());
            }
        }
    }

    // Section 13: Partition-referenced `unboxed_box_types`.
    hasher.write(&[13]);
    if typed_heap_mode.is_unregistered() && !unboxed_box_types.is_empty() {
        for &ty in dedup_sorted(&facts.referenced_unboxed_box_types).as_ref() {
            if unboxed_box_types.contains(&ty) {
                hasher.write(&[1]);
                hasher.write(&ty.0.to_le_bytes());
            }
        }
    }

    // Section 14: Partition-referenced `bare_arr_vec_types`.
    hasher.write(&[14]);
    if flags.has(HeapPlanFlags::NATIVE_VEC) && !bare_arr_vec_types.is_empty() {
        for &ty in dedup_sorted(&facts.referenced_arr_vec_types).as_ref() {
            if bare_arr_vec_types.contains(&ty) {
                hasher.write(&[1]);
                hasher.write(&ty.0.to_le_bytes());
            }
        }
        hasher.write(&[0]);
        for &ty in dedup_sorted(&facts.referenced_smi_vec_types).as_ref() {
            if bare_arr_vec_types.contains(&ty) {
                hasher.write(&[1]);
                hasher.write(&ty.0.to_le_bytes());
            }
        }
    }

    // Section 15: Partition-referenced `NativeRcPlan` (`raw_map_handles`, `count_observed_handles`).
    if flags.has(HeapPlanFlags::NATIVE_RC) {
        hash_native_rc_plan_slice_filtered(hasher, facts, item_filter, heap.native_rc_plan());
    } else {
        hasher.write(&[15, 0]);
    }

    // Section 16: Partition-referenced closed-world `noop_drop_dyn_principals` &
    // `noop_drop_dyn_tys`.
    hasher.write(&[16]);
    if let Some(ext) = ext.as_deref() {
        if !ext.noop_drop_dyn_principals.is_empty() && !facts.referenced_dyn_principals.is_empty() {
            for &def in dedup_sorted(&facts.referenced_dyn_principals).as_ref() {
                if ext.noop_drop_dyn_principals.contains(&def) {
                    hasher.write(&[1]);
                    hash_def_id(hasher, def);
                }
            }
        }
        hasher.write(&[0]);
        if !ext.noop_drop_dyn_tys.is_empty() && !facts.referenced_dyn_tys.is_empty() {
            for &ty in dedup_sorted(&facts.referenced_dyn_tys).as_ref() {
                if ext.noop_drop_dyn_tys.contains(&ty) {
                    hasher.write(&[2]);
                    hasher.write(&ty.0.to_le_bytes());
                }
            }
        }
    }

    // Section 17: Partition-referenced intrusive `NativeRc` handle and payload pointee sets.
    hasher.write(&[17]);
    if flags.has(HeapPlanFlags::NATIVE_RC) {
        if let Some(ext) = ext.as_deref() {
            if !ext.intrusive_native_rc_types.is_empty()
                || !ext.intrusive_native_rc_pointees.is_empty()
            {
                let rel_rc_tys = collect_partition_rel_rc_tys(facts, item_filter);
                for &ty in &rel_rc_tys {
                    if ext.intrusive_native_rc_types.contains(&ty) {
                        hasher.write(&[1]);
                        hasher.write(&ty.0.to_le_bytes());
                    }
                }
                hasher.write(&[0]);
                for &ty in &rel_rc_tys {
                    if ext.intrusive_native_rc_pointees.contains(&ty) {
                        hasher.write(&[2]);
                        hasher.write(&ty.0.to_le_bytes());
                    }
                }
            }
        }
    }

    // Section 18: Partition-referenced `slot_mutated_boxed_defs`.
    hash_adt_def_slice(
        hasher,
        18,
        &facts.referenced_adt_defs,
        slot_mutated_boxed_defs,
    );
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
