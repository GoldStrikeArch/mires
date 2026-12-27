//! Stage 1b per-partition representation facts (`EnumReprPlan` + `PodFlatPlan` + `SmiFields`)
//! probing, caching, and miss fallback.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use mires_jir_ssa::repr::{PreAbi, VerifiedFunc};
use mires_object::item::AllocatorProvider;
use mires_object::jir::hash::{Hash128, Hasher128};
use mires_object::jir::semantic::{Body, BodySemantic, StandardOperation};
use mires_object::object::{ItemKind, SectionId};
use mires_object::opts::DiscoverChunks;

use crate::daemon::{CachedPreAbiFn, LinkCaches};
use crate::diag::Sink;
use crate::fast_hash::{LookupMap, LookupSet};
use crate::item::{JsName, LinkItem, LinkJir};
use crate::jir::decline::Decline;
use crate::jir::summary::{ItemClass, ItemSummary, ThinFlags};
use crate::link::compile::phase_c_cache::PhaseCAnalysesMemCache;
use crate::link::partition;
use crate::link::partition::cache::{exe_fingerprint, PartitionCache, ReprFactsKey};
use crate::opt::pass_config::{PassConfig, PassGroup};
use crate::opts::Opts;
use crate::plan::enum_repr::partition_facts::{
    self, DeferredOpaqueMarker, DeferredSigQuery, ItemSigFact, PartitionReprFacts, StaticPathFact,
    PARTITION_REPR_FACTS_SCHEMA,
};
use crate::plan::enum_repr::EnumReprPlan;
use crate::plan::pod_flat::{descriptors_structurally_agree, PodFlatPlan, PodReinterpKind};
use mires_object::jir::types::{SpecializedEnumRepr, TypeDescriptor, TypeId};
use mires_object::object::Object;

use super::super::stage2::{
    build_cached_evicted_fn_header, compute_pre_abi_fn_key, hash_enum_repr_slice_for_types,
    object_section_checksum, ObjectEnumReprHashCache, ZERO_HASH,
};
use super::keys::{
    backing_object, hash_item_kind, hash_linkage, hash_opt_abi, hash_opt_hash, hash_opt_type_id,
    hash_semantic_key, hash_str, hash_type_id, section_checksum,
};
use super::slices::is_offered_item;
use super::summary::{valid_physical, valid_thin};
use super::{Stage1PrebuiltState, Stage1ProgramView};

// -------------------------------------------------------------------------------------------
// Cached & parallel `PartitionReprFacts` (`EnumReprPlan` + `PodFlatPlan` + `SmiFields`)
// -------------------------------------------------------------------------------------------

/// Fixed edit-stable micro-shard count for per-partition `PartitionReprFacts` RAM caching.
///
/// Bucketing by `Hash128::of(name) & 63` keeps unchanged shards invariant when items are added,
/// removed, or edited, so 1-function edits decode and scan only ~1/64th of a missed partition.
const REPR_MICRO_SHARDS: usize = 64;

/// Minimum partition item count before enabling micro-shard splitting.
const REPR_MICRO_SHARD_MIN_ITEMS: usize = 8;

/// Stable content digest of every [`EnumReprPlan`] field observed by
/// [`hash_enum_repr_slice_for_types`], enabling cross-link RAM memoization of per-CGU
/// `(enum_repr_digest, object_content_key) -> enum_repr_hash` lookups.
pub(super) fn compute_enum_repr_plan_digest(enum_repr: &EnumReprPlan) -> Hash128 {
    let mut h = Hasher128::new();
    h.write(b"mires.thin_lto.enum_repr_plan_digest.v1\0");
    match &enum_repr.sentinel_none {
        Some(s) => {
            h.write(&[1]);
            hash_str(&mut h, s.as_str());
        }
        None => h.write(&[0]),
    }
    match &enum_repr.err_box_ctor {
        Some(s) => {
            h.write(&[1]);
            hash_str(&mut h, s.as_str());
        }
        None => h.write(&[0]),
    }
    h.write(&(enum_repr.newtype_erasures.len() as u64).to_le_bytes());
    for (&ty, tf) in &enum_repr.newtype_erasures {
        h.write(&ty.0.to_le_bytes());
        h.write(&tf.field.as_u32().to_le_bytes());
        h.write(&tf.ty.0.to_le_bytes());
    }
    h.write(&(enum_repr.decisions.len() as u64).to_le_bytes());
    for (&ty, &spec) in &enum_repr.decisions {
        h.write(&ty.0.to_le_bytes());
        match spec {
            SpecializedEnumRepr::NullNiche {
                none_variant,
                some_variant,
            } => {
                h.write(&[1]);
                h.write(&none_variant.as_u32().to_le_bytes());
                h.write(&some_variant.as_u32().to_le_bytes());
            }
            SpecializedEnumRepr::IntTag { fieldless } => {
                h.write(&[2, u8::from(fieldless)]);
            }
            SpecializedEnumRepr::SentinelNiche {
                none_variant,
                some_variant,
                some_field,
            } => {
                h.write(&[3]);
                h.write(&none_variant.as_u32().to_le_bytes());
                h.write(&some_variant.as_u32().to_le_bytes());
                h.write(&some_field.as_u32().to_le_bytes());
            }
            SpecializedEnumRepr::ErrBox {
                ok_variant,
                ok_field,
                err_variant,
                err_field,
            } => {
                h.write(&[4]);
                h.write(&ok_variant.as_u32().to_le_bytes());
                h.write(&ok_field.as_u32().to_le_bytes());
                h.write(&err_variant.as_u32().to_le_bytes());
                h.write(&err_field.as_u32().to_le_bytes());
            }
            SpecializedEnumRepr::TypeofUnion(tu) => {
                h.write(&[5, tu.len() as u8]);
                for tv in tu.variants() {
                    h.write(&[tv.tag.to_u8()]);
                    h.write(&tv.raw_field().to_le_bytes());
                }
            }
            SpecializedEnumRepr::ZeroNicheU32 {
                none_variant,
                some_variant,
                some_field,
            } => {
                h.write(&[6]);
                h.write(&none_variant.as_u32().to_le_bytes());
                h.write(&some_variant.as_u32().to_le_bytes());
                h.write(&some_field.as_u32().to_le_bytes());
            }
            SpecializedEnumRepr::TaggedInt(ti) => {
                h.write(&[7, ti.len() as u8, u8::from(ti.is_wide32())]);
                for tv in ti.variants() {
                    h.write(&[tv.kind.to_u8()]);
                    h.write(&tv.raw_field().to_le_bytes());
                }
            }
        }
    }
    h.write(&(enum_repr.immutable_int_tag_enums.len() as u64).to_le_bytes());
    for &ty in &enum_repr.immutable_int_tag_enums {
        h.write(&ty.0.to_le_bytes());
    }
    h.write(&(enum_repr.immutable_structs.len() as u64).to_le_bytes());
    for &ty in &enum_repr.immutable_structs {
        h.write(&ty.0.to_le_bytes());
    }
    h.finish()
}

pub(super) type ObjSectionKey = (Option<Hash128>, Option<Hash128>);

#[inline]
fn compute_obj_enum_cache_key(enum_repr_digest: Hash128, obj_key: ObjSectionKey) -> Hash128 {
    let mut h = Hasher128::new();
    h.write(b"mires.thin_lto.obj_enum_repr_hash.v1\0");
    h.write(&enum_repr_digest.to_bytes());
    hash_opt_hash(&mut h, obj_key.0);
    hash_opt_hash(&mut h, obj_key.1);
    h.finish()
}

/// Resolves per-`Object` `EnumReprPlan` slice hashes across `unique_objects` using
/// [`PhaseCAnalysesMemCache::object_enum_repr_hashes`] on hits and parallel per-object
/// `TypeTable` scanning on misses. Produces bit-identical hashes to
/// [`ObjectEnumReprHashCache::hash_for_object`].
pub(super) fn resolve_object_enum_repr_hashes(
    unique_objects: &[(ObjSectionKey, &Object)],
    enum_repr: &EnumReprPlan,
    enum_repr_digest: Hash128,
    phase_c: Option<&PhaseCAnalysesMemCache>,
) -> LookupMap<ObjSectionKey, Hash128> {
    let mut out: LookupMap<ObjSectionKey, Hash128> = LookupMap::with_capacity(unique_objects.len());
    if unique_objects.is_empty() {
        return out;
    }
    let empty_plan = enum_repr.decisions.is_empty()
        && enum_repr.newtype_erasures.is_empty()
        && enum_repr.immutable_int_tag_enums.is_empty()
        && enum_repr.immutable_structs.is_empty()
        && enum_repr.sentinel_none.is_none()
        && enum_repr.err_box_ctor.is_none();
    if empty_plan {
        for &(obj_key, _) in unique_objects {
            out.insert(obj_key, ZERO_HASH);
        }
        return out;
    }

    let mut misses: Vec<(ObjSectionKey, &Object, Option<Hash128>)> = Vec::new();
    if let Some(pc) = phase_c {
        let query_keys: Vec<Hash128> = unique_objects
            .iter()
            .map(|&(k, _)| compute_obj_enum_cache_key(enum_repr_digest, k))
            .collect();
        let hits = pc.get_object_enum_repr_hashes_batch(&query_keys);
        for ((&(obj_key, obj), cache_key), hit) in unique_objects.iter().zip(query_keys).zip(hits) {
            if let Some(h) = hit {
                out.insert(obj_key, h);
            } else {
                misses.push((obj_key, obj, Some(cache_key)));
            }
        }
    } else {
        for &(obj_key, obj) in unique_objects {
            misses.push((obj_key, obj, None));
        }
    }

    if !misses.is_empty() {
        let compute_one =
            |&(obj_key, obj, cache_key): &(ObjSectionKey, &Object, Option<Hash128>)| {
                let digest = obj
                    .interns()
                    .ok()
                    .map(|ins| hash_enum_repr_slice_for_types(enum_repr, &ins.types));
                (obj_key, cache_key, digest)
            };
        let computed: Vec<(ObjSectionKey, Option<Hash128>, Option<Hash128>)> =
            if misses.len() > 1 && crate::par::num_threads() > 1 {
                crate::par::map(&misses, compute_one)
            } else {
                misses.iter().map(compute_one).collect()
            };
        let mut to_cache: Vec<(Hash128, Hash128)> = Vec::new();
        for (obj_key, cache_key, digest_opt) in computed {
            if let Some(digest) = digest_opt {
                out.insert(obj_key, digest);
                if let Some(ck) = cache_key {
                    to_cache.push((ck, digest));
                }
            }
        }
        if let Some(pc) = phase_c {
            if !to_cache.is_empty() {
                pc.insert_object_enum_repr_hashes_batch(to_cache);
            }
        }
    }
    out
}

#[inline]
fn repr_micro_shard_bucket(name: &str) -> usize {
    (Hash128::of(name.as_bytes()).lo as usize) & (REPR_MICRO_SHARDS - 1)
}

pub(super) struct ReprMicroShardEntry {
    pub(super) key: Hash128,
    pub(super) item_names: Vec<JsName>,
    pub(super) hit: Option<Arc<PartitionReprFacts>>,
}

pub(super) struct ReprMissPartition {
    pub(super) part_idx: usize,
    pub(super) repr_key: ReprFactsKey,
    pub(super) cacheable: bool,
    pub(super) item_names: Vec<JsName>,
    pub(super) micro_shards: Option<Vec<ReprMicroShardEntry>>,
}

pub(super) struct PartitionReprProbe {
    pub(super) hits: Vec<Option<Arc<PartitionReprFacts>>>,
    pub(super) content_hashes: Vec<Option<Hash128>>,
    pub(super) part_keys: Vec<ReprFactsKey>,
    pub(super) part_cacheable: Vec<bool>,
    pub(super) repr_opts_digest: Hash128,
    pub(super) miss_parts: Vec<ReprMissPartition>,
    pub(super) miss_decode_names: Vec<JsName>,
}

pub(super) fn compute_stage1_repr_solve_key(
    repr_opts_digest: Hash128,
    opts: &Opts,
    content_hashes: &[Hash128],
) -> Hash128 {
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.thin_lto.stage1_repr_solve.v2\0");
    hasher.write(&repr_opts_digest.to_bytes());
    let i64_pair = PassConfig::from_opts(opts).group_enabled(PassGroup::I64Pair);
    hasher.write(&[u8::from(i64_pair)]);
    hasher.write(&(content_hashes.len() as u64).to_le_bytes());
    for hash in content_hashes {
        hasher.write(&hash.to_bytes());
    }
    hasher.finish()
}

fn compute_repr_micro_shard_key(
    view: &Stage1ProgramView<'_>,
    part_idx: u32,
    shard_bucket: usize,
    shard_items: &[u32],
    repr_opts_digest: Hash128,
    extra_roots: &BTreeSet<&str>,
    any_non_offered_drop_glue: bool,
) -> Hash128 {
    let table = view.table;
    let entries = view.entries;
    let reach_index = view.reach_index;
    let item_part = view.item_part;
    let opts = view.opts;
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.thin_lto.repr_micro_shard.v1\0");
    hasher.write(&repr_opts_digest.to_bytes());

    let mut shard_has_host = false;
    let mut ext_reach: Vec<u32> = Vec::new();
    let mut ext_non_reach: Vec<&JsName> = Vec::new();

    hasher.write(&(shard_items.len() as u64).to_le_bytes());
    for &idx in shard_items {
        let (name, item) = entries[idx as usize];
        let offered = is_offered_item(item, opts);
        let has_body = item.jir.has_body();
        shard_has_host |= item_has_host_boundary_marker(item);

        hash_str(&mut hasher, name.as_str());
        hash_item_kind(&mut hasher, item.kind);
        hash_linkage(&mut hasher, &item.linkage);
        hasher.write(&[
            u8::from(item.dts.is_some()),
            u8::from(extra_roots.contains(name.as_str())),
            u8::from(offered),
            u8::from(has_body),
        ]);
        match item.jir.summary() {
            Some(summary) => {
                hasher.write(&[1]);
                hash_semantic_key(&mut hasher, &summary.key);
                hash_opt_hash(&mut hasher, summary.semantic_hash());
                hasher.write(&summary.class().0.to_le_bytes());
            }
            None => hasher.write(&[0]),
        }
        if has_body {
            if let Some(thin) = item
                .jir
                .summary()
                .and_then(ItemSummary::thin)
                .filter(|t| t.has_canonical_hashes())
            {
                hasher.write(&[1]);
                hasher.write(&thin.types_hash.to_bytes());
            } else {
                hasher.write(&[0]);
                let interns_hash =
                    backing_object(&item.jir).and_then(|o| section_checksum(o, SectionId::Interns));
                hash_opt_hash(&mut hasher, interns_hash);
            }
        }
        hasher.write(&(item.refs.len() as u64).to_le_bytes());
        for dep in &item.refs {
            hash_str(&mut hasher, dep.as_str());
            if let Some(&dep_idx) = reach_index.get(dep.as_str()) {
                let in_same_shard = item_part[dep_idx as usize] == part_idx
                    && repr_micro_shard_bucket(entries[dep_idx as usize].0.as_str())
                        == shard_bucket;
                if !in_same_shard {
                    ext_reach.push(dep_idx);
                }
            } else if table.contains_key(dep) {
                ext_non_reach.push(dep);
            }
        }
    }

    hasher.write(&[u8::from(shard_has_host)]);
    if shard_has_host {
        hasher.write(&[u8::from(any_non_offered_drop_glue)]);
    }

    ext_reach.sort_unstable();
    ext_reach.dedup();
    ext_non_reach.sort_unstable();
    ext_non_reach.dedup();
    hasher.write(&((ext_reach.len() + ext_non_reach.len()) as u64).to_le_bytes());
    let mut r_pos = 0usize;
    let mut nr_pos = 0usize;
    let hash_ext_dep = |hasher: &mut Hasher128, dep: &LinkItem| {
        // Also cover signature/semantic metadata for non-offered external functions even when
        // `!shard_has_host` so vtable/`ConstTree::Dyn` eager lookups stay fail-closed if a sibling
        // shard was decoded on an earlier cold scan.
        let need_sig = shard_has_host || (dep.kind == ItemKind::Fn && !is_offered_item(dep, opts));
        hash_repr_dep_interface(hasher, table, dep, opts, need_sig);
    };
    while r_pos < ext_reach.len() || nr_pos < ext_non_reach.len() {
        let take_reach = match (ext_reach.get(r_pos), ext_non_reach.get(nr_pos)) {
            (Some(&r_idx), Some(&nr_name)) => entries[r_idx as usize].0 <= nr_name,
            (Some(_), None) => true,
            (None, Some(_)) => false,
            (None, None) => break,
        };
        if take_reach {
            let (dep_name, dep) = entries[ext_reach[r_pos] as usize];
            hash_str(&mut hasher, dep_name.as_str());
            hash_ext_dep(&mut hasher, dep);
            r_pos += 1;
        } else {
            let dep_name = ext_non_reach[nr_pos];
            hash_str(&mut hasher, dep_name.as_str());
            match table.get(dep_name) {
                Some(dep) => hash_ext_dep(&mut hasher, dep),
                None => hasher.write(&[0]),
            }
            nr_pos += 1;
        }
    }
    hasher.finish()
}

/// Deterministically merges micro-sharded [`PartitionReprFacts`] slices into one canonical
/// [`PartitionReprFacts`] matching [`partition_facts::scan_partition_repr_facts`] semantics.
pub(super) fn merge_partition_repr_facts(shards: &[Arc<PartitionReprFacts>]) -> PartitionReprFacts {
    if shards.is_empty() {
        return PartitionReprFacts::default();
    }
    if shards.len() == 1 {
        return (*shards[0]).clone();
    }

    let mut referenced_types: LookupSet<TypeId> = LookupSet::new();
    let mut descriptors: LookupMap<TypeId, &TypeDescriptor> = LookupMap::new();
    let mut direct_flags: LookupMap<TypeId, u32> = LookupMap::new();
    let mut peeled_direct_flags: LookupMap<TypeId, u32> = LookupMap::new();
    let mut closure_seeds: LookupMap<TypeId, u32> = LookupMap::new();
    let mut fn_sig_edges: LookupMap<TypeId, LookupSet<TypeId>> = LookupMap::new();
    let mut cast_pairs: LookupSet<(TypeId, TypeId)> = LookupSet::new();
    let mut ref_field_edges: LookupSet<(TypeId, TypeId)> = LookupSet::new();
    let mut tagged_int_payload_refs: LookupSet<(TypeId, TypeId)> = LookupSet::new();
    let mut smi_high_bit_structs: LookupSet<TypeId> = LookupSet::new();
    let mut smi_bad_fields: LookupSet<(TypeId, u32)> = LookupSet::new();
    let mut deferred_smi_casts: LookupSet<(bool, TypeId, TypeId)> = LookupSet::new();
    let mut deferred_const_aggregates: LookupSet<(TypeId, u32)> = LookupSet::new();
    let mut map_entry_options: LookupSet<(TypeId, TypeId)> = LookupSet::new();
    let mut map_stored_dest_tys: LookupSet<(bool, TypeId)> = LookupSet::new();
    let mut static_path_refs: BTreeSet<StaticPathFact> = BTreeSet::new();
    let mut static_defs: BTreeMap<JsName, TypeId> = BTreeMap::new();
    let mut static_field_names: BTreeMap<TypeId, BTreeMap<u32, String>> = BTreeMap::new();
    let mut item_signatures: BTreeMap<Hash128, &ItemSigFact> = BTreeMap::new();
    let mut deferred_sig_queries: BTreeMap<Hash128, u32> = BTreeMap::new();
    let mut deferred_opaque_markers: BTreeSet<DeferredOpaqueMarker> = BTreeSet::new();
    let mut conservative_pod_flat = false;
    let mut pod_flat_disqualified: LookupSet<TypeId> = LookupSet::new();
    let mut pod_flat_boundary_seeds: LookupSet<TypeId> = LookupSet::new();
    let mut pod_flat_reinterp_ops: BTreeSet<(PodReinterpKind, TypeId, TypeId)> = BTreeSet::new();
    let mut has_discovered_chunk = false;
    let mut taken_sentinel_names: BTreeSet<String> = BTreeSet::new();
    let mut enum_key_shapes: LookupMap<TypeId, u8> = LookupMap::new();

    for shard in shards {
        let p = shard.as_ref();
        referenced_types.extend(p.referenced_types.iter().copied());
        for desc in &p.descriptors {
            match descriptors.entry(desc.id) {
                std::collections::hash_map::Entry::Occupied(entry) => {
                    let existing = *entry.get();
                    if !std::ptr::eq(existing, desc)
                        && !pod_flat_disqualified.contains(&desc.id)
                        && !descriptors_structurally_agree(existing, desc)
                    {
                        pod_flat_disqualified.insert(desc.id);
                    }
                }
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(desc);
                }
            }
        }
        for &(ty, bits) in &p.direct_flags {
            if bits != 0 {
                *direct_flags.entry(ty).or_insert(0) |= bits;
            }
        }
        for &(ty, bits) in &p.peeled_direct_flags {
            if bits != 0 {
                *peeled_direct_flags.entry(ty).or_insert(0) |= bits;
            }
        }
        for &(ty, bits) in &p.closure_seeds {
            if bits != 0 {
                *closure_seeds.entry(ty).or_insert(0) |= bits;
            }
        }
        for (fn_ty, children) in &p.fn_sig_edges {
            fn_sig_edges
                .entry(*fn_ty)
                .or_default()
                .extend(children.iter().copied());
        }
        cast_pairs.extend(p.cast_pairs.iter().copied());
        ref_field_edges.extend(p.ref_field_edges.iter().copied());
        tagged_int_payload_refs.extend(p.tagged_int_payload_refs.iter().copied());
        smi_high_bit_structs.extend(p.smi_high_bit_structs.iter().copied());
        smi_bad_fields.extend(p.smi_bad_fields.iter().copied());
        deferred_smi_casts.extend(p.deferred_smi_casts.iter().copied());
        deferred_const_aggregates.extend(p.deferred_const_aggregates.iter().copied());
        map_entry_options.extend(p.map_entry_options.iter().copied());
        map_stored_dest_tys.extend(p.map_stored_dest_tys.iter().copied());
        for sp in &p.static_path_refs {
            static_path_refs.insert(sp.clone());
        }
        for (name, ty) in &p.static_defs {
            static_defs.entry(name.clone()).or_insert(*ty);
        }
        for (ty, fields) in &p.static_field_names {
            let entry = static_field_names.entry(*ty).or_default();
            for (idx, fname) in fields {
                entry.entry(*idx).or_insert_with(|| fname.clone());
            }
        }
        for sig in &p.item_signatures {
            item_signatures.entry(sig.name_hash).or_insert(sig);
        }
        for dq in &p.deferred_sig_queries {
            *deferred_sig_queries.entry(dq.item_name_hash).or_insert(0) |= dq.flags_bits;
        }
        for om in &p.deferred_opaque_markers {
            deferred_opaque_markers.insert(om.clone());
        }
        conservative_pod_flat |= p.conservative_pod_flat;
        pod_flat_disqualified.extend(p.pod_flat_disqualified.iter().copied());
        pod_flat_boundary_seeds.extend(p.pod_flat_boundary_seeds.iter().copied());
        pod_flat_reinterp_ops.extend(p.pod_flat_reinterp_ops.iter().copied());
        has_discovered_chunk |= p.has_discovered_chunk;
        for name in &p.taken_sentinel_names {
            taken_sentinel_names.insert(name.clone());
        }
        for &(ty, shape) in &p.enum_key_shapes {
            enum_key_shapes
                .entry(ty)
                .and_modify(|prev| {
                    if *prev != shape {
                        *prev = 0;
                    }
                })
                .or_insert(shape);
        }
    }

    let descriptors_vec: Vec<TypeDescriptor> = descriptors
        .into_sorted_vec()
        .into_iter()
        .map(|(_, desc)| desc.clone())
        .collect();
    let fn_sig_edges_vec: Vec<(TypeId, Vec<TypeId>)> = fn_sig_edges
        .into_sorted_vec()
        .into_iter()
        .map(|(ty, cs)| (ty, cs.into_sorted_vec()))
        .collect();
    let static_field_names_vec: Vec<(TypeId, Vec<(u32, String)>)> = static_field_names
        .into_iter()
        .map(|(ty, fields)| (ty, fields.into_iter().collect()))
        .collect();

    PartitionReprFacts {
        referenced_types: referenced_types.into_sorted_vec(),
        descriptors: descriptors_vec,
        direct_flags: direct_flags.into_sorted_vec(),
        peeled_direct_flags: peeled_direct_flags.into_sorted_vec(),
        closure_seeds: closure_seeds.into_sorted_vec(),
        fn_sig_edges: fn_sig_edges_vec,
        cast_pairs: cast_pairs.into_sorted_vec(),
        ref_field_edges: ref_field_edges.into_sorted_vec(),
        tagged_int_payload_refs: tagged_int_payload_refs.into_sorted_vec(),
        smi_high_bit_structs: smi_high_bit_structs.into_sorted_vec(),
        smi_bad_fields: smi_bad_fields.into_sorted_vec(),
        deferred_smi_casts: deferred_smi_casts.into_sorted_vec(),
        deferred_const_aggregates: deferred_const_aggregates.into_sorted_vec(),
        map_entry_options: map_entry_options.into_sorted_vec(),
        map_stored_dest_tys: map_stored_dest_tys.into_sorted_vec(),
        static_path_refs: static_path_refs.into_iter().collect(),
        static_defs: static_defs.into_iter().collect(),
        static_field_names: static_field_names_vec,
        item_signatures: item_signatures.into_values().cloned().collect(),
        deferred_sig_queries: deferred_sig_queries
            .into_iter()
            .map(|(item_name_hash, flags_bits)| DeferredSigQuery {
                item_name_hash,
                flags_bits,
            })
            .collect(),
        deferred_opaque_markers: deferred_opaque_markers.into_iter().collect(),
        conservative_pod_flat,
        pod_flat_disqualified: pod_flat_disqualified.into_sorted_vec(),
        pod_flat_boundary_seeds: pod_flat_boundary_seeds.into_sorted_vec(),
        pod_flat_reinterp_ops: pod_flat_reinterp_ops.into_iter().collect(),
        has_discovered_chunk,
        taken_sentinel_names: taken_sentinel_names.into_iter().collect(),
        enum_key_shapes: enum_key_shapes.into_sorted_vec(),
    }
}

fn resolve_repr_content_hashes(
    part_keys: &[ReprFactsKey],
    part_cacheable: &[bool],
    mut content_hashes: Vec<Option<Hash128>>,
    all_facts: &[Arc<PartitionReprFacts>],
    phase_c: &PhaseCAnalysesMemCache,
) -> Vec<Hash128> {
    let missing_idx: Vec<usize> = content_hashes
        .iter()
        .enumerate()
        .filter_map(|(i, h)| (h.is_none() && part_cacheable[i]).then_some(i))
        .collect();
    if !missing_idx.is_empty() {
        let query_keys: Vec<ReprFactsKey> = missing_idx.iter().map(|&i| part_keys[i]).collect();
        let hits = phase_c.get_repr_content_hashes_batch(&query_keys);
        for (i, h_opt) in missing_idx.into_iter().zip(hits) {
            if let Some(h) = h_opt {
                content_hashes[i] = Some(h);
            }
        }
    }

    let still_missing: Vec<usize> = content_hashes
        .iter()
        .enumerate()
        .filter_map(|(i, h)| h.is_none().then_some(i))
        .collect();
    if !still_missing.is_empty() {
        let computed: Vec<(usize, Hash128)> =
            if still_missing.len() > 4 && crate::par::num_threads() > 1 {
                crate::par::map(&still_missing, |&i| {
                    let bytes = all_facts[i].to_wire_bytes();
                    (i, Hash128::of(&bytes))
                })
            } else {
                still_missing
                    .iter()
                    .map(|&i| {
                        let bytes = all_facts[i].to_wire_bytes();
                        (i, Hash128::of(&bytes))
                    })
                    .collect()
            };
        let mut to_memo: Vec<(ReprFactsKey, Hash128)> = Vec::new();
        for (i, h) in computed {
            content_hashes[i] = Some(h);
            if part_cacheable[i] {
                to_memo.push((part_keys[i], h));
            }
        }
        if !to_memo.is_empty() {
            phase_c.insert_repr_content_hashes_batch(to_memo);
        }
    }

    content_hashes
        .into_iter()
        .map(|h| h.expect("invariant: every repr partition has a resolved content hash"))
        .collect()
}

pub(super) fn repr_facts_opts_digest(opts: &Opts) -> Hash128 {
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.thin_lto.repr_opts.v1\0");
    hasher.write(&exe_fingerprint().to_bytes());
    hasher.write(&PARTITION_REPR_FACTS_SCHEMA.to_le_bytes());
    let discover_tag: u8 = match opts.discover_chunks() {
        DiscoverChunks::Off => 1,
        DiscoverChunks::Auto => 2,
        DiscoverChunks::On => 3,
    };
    let passes = PassConfig::from_opts(opts);
    hasher.write(&[
        u8::from(passes.is_optimized()),
        u8::from(passes.ast_dce()),
        u8::from(passes.native_representations()),
        u8::from(opts.chunks().is_empty()),
        discover_tag,
        u8::from(!passes.pod_flat()),
        u8::from(!passes.enum_repr()),
    ]);
    hasher.finish()
}

pub(super) fn item_has_host_boundary_marker(item: &LinkItem) -> bool {
    item.jir
        .summary()
        .is_some_and(|s| s.class().contains(ItemClass::HOST))
        || valid_thin(item).is_some_and(|t| t.flags.contains(ThinFlags::HAS_HOST_OR_ZOMBIE))
}

pub(super) fn hash_repr_dep_interface(
    hasher: &mut Hasher128,
    table: &BTreeMap<JsName, LinkItem>,
    dep: &LinkItem,
    opts: &Opts,
    part_has_host: bool,
) {
    hasher.write(&[1]);
    hash_item_kind(hasher, dep.kind);
    hasher.write(&[
        u8::from(dep.linkage.is_exported()),
        u8::from(dep.dts.is_some()),
        u8::from(is_offered_item(dep, opts)),
    ]);
    if dep.kind == ItemKind::Vtable {
        hasher.write(&(dep.refs.len() as u64).to_le_bytes());
        for r in &dep.refs {
            hash_str(hasher, r.as_str());
            match table.get(r) {
                Some(ref_item) => {
                    let ref_offered = is_offered_item(ref_item, opts);
                    hasher.write(&[1]);
                    hash_item_kind(hasher, ref_item.kind);
                    hasher.write(&[u8::from(ref_offered)]);
                    if !ref_offered {
                        hash_opt_hash(
                            hasher,
                            ref_item.jir.summary().and_then(ItemSummary::semantic_hash),
                        );
                    }
                }
                None => hasher.write(&[0]),
            }
        }
    }
    if part_has_host {
        match dep.jir.summary() {
            Some(summary) => {
                hasher.write(&[1]);
                hash_opt_abi(hasher, summary.abi());
                hash_opt_type_id(hasher, summary.thin().and_then(|t| t.drop_glue_ty()));
                if let Some(phys) = valid_physical(summary) {
                    hasher.write(&[1]);
                    hash_type_id(hasher, phys.result.ty);
                    hasher.write(&(phys.parameters.len() as u64).to_le_bytes());
                    for param in &phys.parameters {
                        hash_type_id(hasher, param.ty);
                    }
                } else {
                    hasher.write(&[2]);
                    hash_opt_hash(hasher, summary.semantic_hash());
                }
            }
            None => hasher.write(&[0]),
        }
        if !is_offered_item(dep, opts) {
            hash_str(hasher, &dep.js);
        }
    }
}

pub(super) fn compute_repr_facts_key(
    view: &Stage1ProgramView<'_>,
    part_idx: u32,
    repr_opts_digest: Hash128,
    extra_roots: &BTreeSet<&str>,
    any_non_offered_drop_glue: bool,
) -> (ReprFactsKey, bool, bool) {
    let table = view.table;
    let entries = view.entries;
    let reach_index = view.reach_index;
    let item_part = view.item_part;
    let pid = &view.part_ids[part_idx as usize];
    let part_items = &view.part_items[part_idx as usize];
    let opts = view.opts;
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.thin_lto.repr_facts.v3\0");
    hasher.write(&repr_opts_digest.to_bytes());
    hash_str(&mut hasher, &pid.crate_name);
    hasher.write(&pid.bucket.to_le_bytes());

    let mut has_any_body = false;
    let mut all_bodies_pinned = true;
    let mut part_has_host = false;
    let mut ext_reach: Vec<u32> = Vec::new();
    let mut ext_non_reach: Vec<&JsName> = Vec::new();

    hasher.write(&(part_items.len() as u64).to_le_bytes());
    for &idx in part_items {
        let (name, item) = entries[idx as usize];
        let offered = is_offered_item(item, opts);
        let has_body = item.jir.has_body();
        has_any_body |= has_body;
        part_has_host |= item_has_host_boundary_marker(item);

        hash_str(&mut hasher, name.as_str());
        hash_item_kind(&mut hasher, item.kind);
        hash_linkage(&mut hasher, &item.linkage);
        hasher.write(&[
            u8::from(item.dts.is_some()),
            u8::from(extra_roots.contains(name.as_str())),
            u8::from(offered),
            u8::from(has_body),
        ]);
        match item.jir.summary() {
            Some(summary) => {
                hasher.write(&[1]);
                hash_semantic_key(&mut hasher, &summary.key);
                let sem_hash = summary.semantic_hash();
                hash_opt_hash(&mut hasher, sem_hash);
                hasher.write(&summary.class().0.to_le_bytes());
                if has_body && sem_hash.is_none() {
                    all_bodies_pinned = false;
                }
            }
            None => {
                hasher.write(&[0]);
                if has_body {
                    all_bodies_pinned = false;
                }
            }
        }
        if has_body {
            if let Some(thin) = item
                .jir
                .summary()
                .and_then(ItemSummary::thin)
                .filter(|t| t.has_canonical_hashes())
            {
                hasher.write(&[1]);
                hasher.write(&thin.types_hash.to_bytes());
            } else {
                hasher.write(&[0]);
                let interns_hash =
                    backing_object(&item.jir).and_then(|o| section_checksum(o, SectionId::Interns));
                hash_opt_hash(&mut hasher, interns_hash);
                if interns_hash.is_none() {
                    all_bodies_pinned = false;
                }
            }
        }
        hasher.write(&(item.refs.len() as u64).to_le_bytes());
        for dep in &item.refs {
            hash_str(&mut hasher, dep.as_str());
            if let Some(&dep_idx) = reach_index.get(dep.as_str()) {
                if item_part[dep_idx as usize] != part_idx {
                    ext_reach.push(dep_idx);
                }
            } else if table.contains_key(dep) {
                ext_non_reach.push(dep);
            }
        }
    }

    hasher.write(&[u8::from(part_has_host)]);
    if part_has_host {
        hasher.write(&[u8::from(any_non_offered_drop_glue)]);
    }

    ext_reach.sort_unstable();
    ext_reach.dedup();
    ext_non_reach.sort_unstable();
    ext_non_reach.dedup();
    hasher.write(&((ext_reach.len() + ext_non_reach.len()) as u64).to_le_bytes());
    let mut r_pos = 0usize;
    let mut nr_pos = 0usize;
    let hash_ext_dep = |hasher: &mut Hasher128, dep: &LinkItem| {
        // Mirror `compute_repr_micro_shard_key`: cover signature/semantic metadata for
        // non-offered external functions even when `!part_has_host` so vtable/`ConstTree::Dyn`
        // eager lookups stay fail-closed.
        let need_sig = part_has_host || (dep.kind == ItemKind::Fn && !is_offered_item(dep, opts));
        hash_repr_dep_interface(hasher, table, dep, opts, need_sig);
    };
    while r_pos < ext_reach.len() || nr_pos < ext_non_reach.len() {
        let take_reach = match (ext_reach.get(r_pos), ext_non_reach.get(nr_pos)) {
            (Some(&r_idx), Some(&nr_name)) => entries[r_idx as usize].0 <= nr_name,
            (Some(_), None) => true,
            (None, Some(_)) => false,
            (None, None) => break,
        };
        if take_reach {
            let (dep_name, dep) = entries[ext_reach[r_pos] as usize];
            hash_str(&mut hasher, dep_name.as_str());
            hash_ext_dep(&mut hasher, dep);
            r_pos += 1;
        } else {
            let dep_name = ext_non_reach[nr_pos];
            hash_str(&mut hasher, dep_name.as_str());
            match table.get(dep_name) {
                Some(dep) => hash_ext_dep(&mut hasher, dep),
                None => hasher.write(&[0]),
            }
            nr_pos += 1;
        }
    }

    let cacheable = has_any_body && all_bodies_pinned;
    (
        ReprFactsKey::from_hash(hasher.finish()),
        has_any_body,
        cacheable,
    )
}

pub(super) fn probe_partition_repr_facts_s2(
    view: &Stage1ProgramView<'_>,
    cache: Option<&PartitionCache>,
    ram_caches: Option<&LinkCaches>,
) -> PartitionReprProbe {
    let entries = view.entries;
    let part_ids = view.part_ids;
    let part_items = view.part_items;
    let opts = view.opts;
    let repr_opts_digest = repr_facts_opts_digest(opts);
    let extra_roots: BTreeSet<&str> = opts.roots().iter().map(String::as_str).collect();
    let any_non_offered_drop_glue = entries.iter().any(|&(_, item)| {
        item.jir
            .summary()
            .and_then(ItemSummary::thin)
            .and_then(|t| t.drop_glue_ty())
            .is_some()
            && !is_offered_item(item, opts)
    });
    let ram_enabled = ram_caches.filter(|_| crate::daemon::ram_ir_cache_enabled(opts));
    let stage1_ram = ram_enabled.map(|c| &c.stage1_facts);
    let phase_c_ram = ram_enabled.map(|c| &c.phase_c_analyses);

    let mut part_indices: Vec<usize> = (0..part_ids.len()).collect();
    let probe_one = |p_idx: usize| -> (
        usize,
        ReprFactsKey,
        bool,
        bool,
        Option<Arc<PartitionReprFacts>>,
        Option<Hash128>,
    ) {
        let (repr_key, has_any_body, cacheable) = compute_repr_facts_key(
            view,
            p_idx as u32,
            repr_opts_digest,
            &extra_roots,
            any_non_offered_drop_glue,
        );
        let mut disk_content_hash = None;
        let cached = if cacheable {
            if let Some(hit) = stage1_ram.and_then(|ram| ram.get_repr(repr_key)) {
                Some(hit)
            } else if let Some(bytes) = cache.and_then(|c| c.read_repr_facts(repr_key)) {
                let wire_len = bytes.len();
                let parsed = PartitionReprFacts::from_wire_bytes(&bytes).map(Arc::new);
                if let Some(ref arc) = parsed {
                    disk_content_hash = Some(Hash128::of(&bytes));
                    if let Some(ram) = stage1_ram {
                        ram.insert_repr(repr_key, Arc::clone(arc), wire_len.saturating_mul(2));
                    }
                }
                parsed
            } else {
                None
            }
        } else {
            None
        };
        (
            p_idx,
            repr_key,
            has_any_body,
            cacheable,
            cached,
            disk_content_hash,
        )
    };

    let mut probed = if part_indices.len() > 1 && crate::par::num_threads() > 1 {
        part_indices.sort_unstable_by_key(|&p| (std::cmp::Reverse(part_items[p].len()), p));
        let mut out = crate::par::map(&part_indices, |&p_idx| probe_one(p_idx));
        out.sort_unstable_by_key(|entry| entry.0);
        out
    } else {
        part_indices.into_iter().map(probe_one).collect()
    };
    let _ = &mut probed;

    let mut hits: Vec<Option<Arc<PartitionReprFacts>>> = Vec::with_capacity(part_ids.len());
    let mut content_hashes: Vec<Option<Hash128>> = Vec::with_capacity(part_ids.len());
    let mut part_keys: Vec<ReprFactsKey> = Vec::with_capacity(part_ids.len());
    let mut part_cacheable: Vec<bool> = Vec::with_capacity(part_ids.len());
    let mut miss_parts: Vec<ReprMissPartition> = Vec::new();
    let mut miss_decode_names: Vec<JsName> = Vec::new();
    let mut disk_memo_hashes: Vec<(ReprFactsKey, Hash128)> = Vec::new();

    for (p_idx, repr_key, has_any_body, cacheable, cached, disk_hash) in probed {
        part_keys.push(repr_key);
        part_cacheable.push(cacheable);
        if let Some(h) = disk_hash {
            if cacheable {
                disk_memo_hashes.push((repr_key, h));
            }
        }
        content_hashes.push(disk_hash);
        match cached {
            Some(facts) => hits.push(Some(facts)),
            None => {
                hits.push(None);
                let p_items = &part_items[p_idx];
                if let (Some(phase_c), true) = (
                    phase_c_ram,
                    cacheable && has_any_body && p_items.len() >= REPR_MICRO_SHARD_MIN_ITEMS,
                ) {
                    let mut buckets: [Vec<u32>; REPR_MICRO_SHARDS] =
                        std::array::from_fn(|_| Vec::new());
                    for &idx in p_items {
                        let b = repr_micro_shard_bucket(entries[idx as usize].0.as_str());
                        buckets[b].push(idx);
                    }
                    let non_empty: Vec<(usize, Vec<u32>)> = buckets
                        .into_iter()
                        .enumerate()
                        .filter(|(_, items)| !items.is_empty())
                        .collect();
                    let shard_keys: Vec<Hash128> =
                        if non_empty.len() > 8 && crate::par::num_threads() > 1 {
                            crate::par::map(&non_empty, |(b, s_items)| {
                                compute_repr_micro_shard_key(
                                    view,
                                    p_idx as u32,
                                    *b,
                                    s_items,
                                    repr_opts_digest,
                                    &extra_roots,
                                    any_non_offered_drop_glue,
                                )
                            })
                        } else {
                            non_empty
                                .iter()
                                .map(|(b, s_items)| {
                                    compute_repr_micro_shard_key(
                                        view,
                                        p_idx as u32,
                                        *b,
                                        s_items,
                                        repr_opts_digest,
                                        &extra_roots,
                                        any_non_offered_drop_glue,
                                    )
                                })
                                .collect()
                        };
                    let shard_hits = phase_c.get_repr_micro_shards_batch(&shard_keys);
                    let mut micro_shards = Vec::with_capacity(non_empty.len());
                    for (((_, s_items), key), hit) in
                        non_empty.into_iter().zip(shard_keys).zip(shard_hits)
                    {
                        if hit.is_none() {
                            for &idx in &s_items {
                                let (name, item) = entries[idx as usize];
                                if item.jir.has_body() && item.jir.body().is_none() {
                                    miss_decode_names.push(name.clone());
                                }
                            }
                        }
                        let shard_item_names: Vec<JsName> = if hit.is_none() {
                            s_items
                                .iter()
                                .map(|&idx| entries[idx as usize].0.clone())
                                .collect()
                        } else {
                            Vec::new()
                        };
                        micro_shards.push(ReprMicroShardEntry {
                            key,
                            item_names: shard_item_names,
                            hit,
                        });
                    }
                    miss_parts.push(ReprMissPartition {
                        part_idx: p_idx,
                        repr_key,
                        cacheable,
                        item_names: Vec::new(),
                        micro_shards: Some(micro_shards),
                    });
                } else {
                    let item_names: Vec<JsName> = p_items
                        .iter()
                        .map(|&idx| entries[idx as usize].0.clone())
                        .collect();
                    if has_any_body {
                        for &idx in p_items {
                            let (name, item) = entries[idx as usize];
                            if item.jir.has_body() && item.jir.body().is_none() {
                                miss_decode_names.push(name.clone());
                            }
                        }
                    }
                    miss_parts.push(ReprMissPartition {
                        part_idx: p_idx,
                        repr_key,
                        cacheable,
                        item_names,
                        micro_shards: None,
                    });
                }
            }
        }
    }

    if let Some(phase_c) = phase_c_ram {
        if !disk_memo_hashes.is_empty() {
            phase_c.insert_repr_content_hashes_batch(disk_memo_hashes);
        }
    }

    PartitionReprProbe {
        hits,
        content_hashes,
        part_keys,
        part_cacheable,
        repr_opts_digest,
        miss_parts,
        miss_decode_names,
    }
}

pub(super) fn solve_repr_plans_from_all_hits(
    probe: PartitionReprProbe,
    opts: &Opts,
    ram_caches: Option<&LinkCaches>,
) -> (
    EnumReprPlan,
    PodFlatPlan,
    Option<Vec<Arc<PartitionReprFacts>>>,
) {
    let all_facts: Vec<Arc<PartitionReprFacts>> = probe
        .hits
        .into_iter()
        .map(|slot| slot.expect("invariant: all repr partitions hit cache"))
        .collect();
    let solve_cache = ram_caches
        .filter(|_| crate::daemon::ram_ir_cache_enabled(opts))
        .map(|c| &c.phase_c_analyses);
    let solve_key = solve_cache.map(|cache| {
        let content_hashes = resolve_repr_content_hashes(
            &probe.part_keys,
            &probe.part_cacheable,
            probe.content_hashes,
            &all_facts,
            cache,
        );
        compute_stage1_repr_solve_key(probe.repr_opts_digest, opts, &content_hashes)
    });
    if let (Some(cache), Some(key)) = (solve_cache, solve_key) {
        if let Some(hit) = cache.get_stage1_repr_solve(key) {
            return (hit.0.clone(), hit.1.clone(), Some(all_facts));
        }
    }
    let fact_refs: Vec<&PartitionReprFacts> = all_facts.iter().map(Arc::as_ref).collect();
    let (enum_repr, pod_flat) =
        partition_facts::solve_repr_plans_from_partition_facts(&fact_refs, &BTreeSet::new(), opts);
    if let (Some(cache), Some(key)) = (solve_cache, solve_key) {
        cache.insert_stage1_repr_solve(key, Arc::new((enum_repr.clone(), pod_flat.clone())));
    }
    (enum_repr, pod_flat, Some(all_facts))
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Stage 1a miss-path solver coordinating decode, micro-shard merge, deferred disk writes, and RAM solve cache"
)]
pub(super) fn finish_repr_plans_with_misses(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    mut probe: PartitionReprProbe,
    opts: &Opts,
    cache: Option<&PartitionCache>,
    ram_caches: Option<&LinkCaches>,
    mut pending_disk_writes: Option<&mut Vec<(ReprFactsKey, Vec<u8>)>>,
) -> (
    EnumReprPlan,
    PodFlatPlan,
    Option<Vec<Arc<PartitionReprFacts>>>,
) {
    if !probe.miss_decode_names.is_empty() {
        crate::profile::time("thin_lto.stage1_repr.decode", || {
            partition::decode_name_set(dcx, table, &probe.miss_decode_names, opts);
        });
    }

    // Fail closed if any miss body-bearing item that needs scanning failed to decode.
    let item_decode_failed = |name: &JsName| {
        table.get(name).is_some_and(|it| {
            it.jir.has_body() && (it.jir.body().is_none() || it.jir.interns().is_none())
        })
    };
    let decode_failed = probe
        .miss_parts
        .iter()
        .any(|miss| match &miss.micro_shards {
            Some(shards) => shards
                .iter()
                .filter(|s| s.hit.is_none())
                .any(|s| s.item_names.iter().any(item_decode_failed)),
            None => miss.item_names.iter().any(item_decode_failed),
        });
    if decode_failed {
        return (EnumReprPlan::default(), PodFlatPlan::default(), None);
    }

    let ram_enabled = ram_caches.filter(|_| crate::daemon::ram_ir_cache_enabled(opts));
    let stage1_ram = ram_enabled.map(|c| &c.stage1_facts);
    let phase_c_ram = ram_enabled.map(|c| &c.phase_c_analyses);

    // Flatten missed whole partitions and missed micro-shards into one parallel scan worklist so
    // even a single-crate cold build scans its micro-shards across all CPU cores.
    enum ReprScanTask {
        WholePart { m_idx: usize },
        MicroShard { m_idx: usize, s_idx: usize },
    }
    let mut scan_tasks: Vec<(usize, ReprScanTask)> = Vec::new();
    for (m_idx, miss) in probe.miss_parts.iter().enumerate() {
        match &miss.micro_shards {
            Some(shards) => {
                for (s_idx, shard) in shards.iter().enumerate() {
                    if shard.hit.is_none() {
                        scan_tasks.push((
                            shard.item_names.len(),
                            ReprScanTask::MicroShard { m_idx, s_idx },
                        ));
                    }
                }
            }
            None => {
                scan_tasks.push((miss.item_names.len(), ReprScanTask::WholePart { m_idx }));
            }
        }
    }

    let scanned_results: Vec<(ReprScanTask, Arc<PartitionReprFacts>)> = if scan_tasks.is_empty() {
        Vec::new()
    } else {
        crate::profile::time("thin_lto.stage1_repr.scan", || {
            let (offered_set, items_by_id, drop_glue_by_ty) =
                if table.len() >= 256 && crate::par::num_threads() > 1 {
                    std::thread::scope(|s| {
                        let h_items = s.spawn(|| partition_facts::build_items_by_id(table));
                        let h_drops = s.spawn(|| partition_facts::build_drop_glue_by_ty(table));
                        let offered: BTreeSet<&str> = reachable
                            .iter()
                            .filter_map(|name| {
                                let item = table.get(name)?;
                                is_offered_item(item, opts).then_some(name.as_str())
                            })
                            .collect();
                        (
                            offered,
                            h_items.join().expect("stage1_repr items_by_id panicked"),
                            h_drops
                                .join()
                                .expect("stage1_repr drop_glue_by_ty panicked"),
                        )
                    })
                } else {
                    let offered_set: BTreeSet<&str> = reachable
                        .iter()
                        .filter_map(|name| {
                            let item = table.get(name)?;
                            is_offered_item(item, opts).then_some(name.as_str())
                        })
                        .collect();
                    let items_by_id = partition_facts::build_items_by_id(table);
                    let drop_glue_by_ty = partition_facts::build_drop_glue_by_ty(table);
                    (offered_set, items_by_id, drop_glue_by_ty)
                };

            let scan_one = |task: ReprScanTask| {
                let names: &[JsName] = match task {
                    ReprScanTask::WholePart { m_idx } => &probe.miss_parts[m_idx].item_names,
                    ReprScanTask::MicroShard { m_idx, s_idx } => {
                        &probe.miss_parts[m_idx]
                            .micro_shards
                            .as_ref()
                            .expect("invariant: sharded miss partition")[s_idx]
                            .item_names
                    }
                };
                let facts = partition_facts::scan_partition_repr_facts(
                    table,
                    names,
                    &offered_set,
                    &items_by_id,
                    &drop_glue_by_ty,
                    opts,
                );
                (task, Arc::new(facts))
            };

            if scan_tasks.len() > 2 && crate::par::num_threads() > 1 {
                scan_tasks.sort_unstable_by_key(|(len, _)| std::cmp::Reverse(*len));
                let ordered: Vec<ReprScanTask> =
                    scan_tasks.into_iter().map(|(_, task)| task).collect();
                crate::par::map_owned(ordered, scan_one)
            } else {
                scan_tasks
                    .into_iter()
                    .map(|(_, task)| scan_one(task))
                    .collect()
            }
        })
    };

    let mut whole_scanned: Vec<(usize, Arc<PartitionReprFacts>)> = Vec::new();
    let mut new_shards_to_cache: Vec<(Hash128, Arc<PartitionReprFacts>)> = Vec::new();
    for (task, arc) in scanned_results {
        match task {
            ReprScanTask::WholePart { m_idx } => whole_scanned.push((m_idx, arc)),
            ReprScanTask::MicroShard { m_idx, s_idx } => {
                let shard = &mut probe.miss_parts[m_idx]
                    .micro_shards
                    .as_mut()
                    .expect("invariant: sharded miss partition")[s_idx];
                new_shards_to_cache.push((shard.key, Arc::clone(&arc)));
                shard.hit = Some(arc);
            }
        }
    }
    if let Some(phase_c) = phase_c_ram {
        if !new_shards_to_cache.is_empty() {
            phase_c.insert_repr_micro_shards_batch(new_shards_to_cache);
        }
    }

    let sharded_indices: Vec<usize> = probe
        .miss_parts
        .iter()
        .enumerate()
        .filter_map(|(m_idx, m)| m.micro_shards.is_some().then_some(m_idx))
        .collect();
    if !sharded_indices.is_empty() {
        let merged_sharded: Vec<(usize, Arc<PartitionReprFacts>)> =
            crate::profile::time("thin_lto.stage1_repr.merge_shards", || {
                let merge_one = |m_idx: usize| {
                    let shards: Vec<Arc<PartitionReprFacts>> = probe.miss_parts[m_idx]
                        .micro_shards
                        .as_ref()
                        .expect("invariant: sharded miss partition")
                        .iter()
                        .map(|s| {
                            s.hit
                                .as_ref()
                                .expect("invariant: every micro-shard hit or scanned")
                                .clone()
                        })
                        .collect();
                    (m_idx, Arc::new(merge_partition_repr_facts(&shards)))
                };
                if sharded_indices.len() > 2 && crate::par::num_threads() > 1 {
                    crate::par::map(&sharded_indices, |&m_idx| merge_one(m_idx))
                } else {
                    sharded_indices.into_iter().map(merge_one).collect()
                }
            });
        whole_scanned.extend(merged_sharded);
    }

    let mut missed_to_serialize: Vec<(ReprFactsKey, usize, bool)> = Vec::new();
    for (m_idx, arc) in whole_scanned {
        let miss = &probe.miss_parts[m_idx];
        if miss.cacheable {
            if let Some(ram) = stage1_ram {
                let est = std::mem::size_of::<PartitionReprFacts>()
                    .saturating_add(arc.descriptors.len().saturating_mul(192))
                    .saturating_add(arc.referenced_types.len().saturating_mul(16));
                ram.insert_repr(miss.repr_key, Arc::clone(&arc), est);
            }
        }
        if cache.is_some() && miss.cacheable || phase_c_ram.is_some() {
            missed_to_serialize.push((miss.repr_key, miss.part_idx, miss.cacheable));
        }
        probe.hits[miss.part_idx] = Some(arc);
    }

    let all_facts: Vec<Arc<PartitionReprFacts>> = probe
        .hits
        .into_iter()
        .map(|slot| slot.expect("invariant: every partition has PartitionReprFacts"))
        .collect();

    // Serialize each newly computed partition ONCE to both compute its canonical content hash and
    // either enqueue or immediately write the disk cache entry (zero duplicate serialization).
    if !missed_to_serialize.is_empty() {
        struct SerializedReprPart {
            key: ReprFactsKey,
            part_idx: usize,
            cacheable: bool,
            content_hash: Hash128,
            deferred: Option<Vec<u8>>,
        }
        let defer_disk_write = pending_disk_writes.is_some();
        let serialized_hashes: Vec<SerializedReprPart> =
            crate::profile::time("thin_lto.stage1_repr.write", || {
                let work = |&(key, part_idx, cacheable): &(ReprFactsKey, usize, bool)| {
                    let bytes = all_facts[part_idx].to_wire_bytes();
                    let content_hash = Hash128::of(&bytes);
                    let deferred = if cacheable && cache.is_some() {
                        if defer_disk_write {
                            Some(bytes)
                        } else {
                            if let Some(c) = cache {
                                if c.write_repr_facts(key, &bytes).is_err() {
                                    // Non-fatal cache write error; next link recomputes cleanly.
                                }
                            }
                            None
                        }
                    } else {
                        None
                    };
                    SerializedReprPart {
                        key,
                        part_idx,
                        cacheable,
                        content_hash,
                        deferred,
                    }
                };
                if missed_to_serialize.len() > 1 && crate::par::num_threads() > 1 {
                    crate::par::map(&missed_to_serialize, work)
                } else {
                    missed_to_serialize.iter().map(work).collect()
                }
            });
        let mut to_memo: Vec<(ReprFactsKey, Hash128)> = Vec::new();
        for item in serialized_hashes {
            probe.content_hashes[item.part_idx] = Some(item.content_hash);
            if item.cacheable {
                to_memo.push((item.key, item.content_hash));
            }
            if let (Some(bytes), Some(pending)) =
                (item.deferred, pending_disk_writes.as_deref_mut())
            {
                pending.push((item.key, bytes));
            }
        }
        if let Some(phase_c) = phase_c_ram {
            if !to_memo.is_empty() {
                phase_c.insert_repr_content_hashes_batch(to_memo);
            }
        }
    }

    let solve_key = phase_c_ram.map(|phase_c| {
        let content_hashes = resolve_repr_content_hashes(
            &probe.part_keys,
            &probe.part_cacheable,
            probe.content_hashes,
            &all_facts,
            phase_c,
        );
        compute_stage1_repr_solve_key(probe.repr_opts_digest, opts, &content_hashes)
    });
    if let (Some(phase_c), Some(key)) = (phase_c_ram, solve_key) {
        if let Some(hit) = phase_c.get_stage1_repr_solve(key) {
            return (hit.0.clone(), hit.1.clone(), Some(all_facts));
        }
    }

    let fact_refs: Vec<&PartitionReprFacts> = all_facts.iter().map(Arc::as_ref).collect();
    let (enum_repr, pod_flat) =
        partition_facts::solve_repr_plans_from_partition_facts(&fact_refs, &BTreeSet::new(), opts);
    if let (Some(phase_c), Some(key)) = (phase_c_ram, solve_key) {
        phase_c.insert_stage1_repr_solve(key, Arc::new((enum_repr.clone(), pod_flat.clone())));
    }
    (enum_repr, pod_flat, Some(all_facts))
}

// -------------------------------------------------------------------------------------------
// Stage 1 helpers: enum specialization, prebuilt VerifiedFunc<PreAbi>, panic-hook detection
// -------------------------------------------------------------------------------------------

pub(super) fn is_panic_has_custom_hook(item: &LinkItem) -> bool {
    valid_thin(item).is_some_and(|t| t.flags.contains(ThinFlags::IS_PANIC_HAS_CUSTOM_HOOK))
        || item.jir.semantic()
            == Some(mires_object::jir::semantic::BodySemantic::Standard(
                mires_object::jir::semantic::StandardOperation::PanicHasCustomHook,
            ))
}

pub(crate) fn specialize_enum_subset_once(
    table: &mut BTreeMap<JsName, LinkItem>,
    enum_repr: &EnumReprPlan,
    candidates: &[JsName],
    specialized_items: &mut BTreeSet<JsName>,
) {
    if enum_repr.decisions.is_empty()
        && enum_repr.newtype_erasures.is_empty()
        && enum_repr.immutable_int_tag_enums.is_empty()
    {
        return;
    }
    let mut seen: BTreeSet<&JsName> = BTreeSet::new();
    let todo: Vec<JsName> = candidates
        .iter()
        .filter(|name| {
            // Never specialize or mark undecoded `LinkJir::Encoded` items as specialized:
            // `LinkJir::Encoded::interns()` returns `Some(object.interns())` before decoding, so
            // specializing it would install enum-specialized `linked_interns` while skipping
            // `ConstTree` rewriting on its undecoded body (`Body::Static` / `Body::Function`).
            seen.insert(*name)
                && !specialized_items.contains(*name)
                && table
                    .get(*name)
                    .is_some_and(|it| it.jir.has_body_or_header() && it.jir.interns().is_some())
        })
        .cloned()
        .collect();
    if todo.is_empty() {
        return;
    }
    partition_facts::apply_enum_plan_to_subset(table, &todo, enum_repr);
    specialized_items.extend(todo);
}

pub(super) fn build_stage1_funcs_into(
    table: &BTreeMap<JsName, LinkItem>,
    names: &[JsName],
    opts: &Opts,
    out: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
) {
    let mut seen: BTreeSet<&JsName> = BTreeSet::new();
    let mut eligible: Vec<(&JsName, &LinkItem)> = names
        .iter()
        .filter_map(|name| {
            if !seen.insert(name) || out.contains_key(name) {
                return None;
            }
            let item = table.get(name)?;
            let body = item.jir.body()?;
            if item.jir.summary().is_none() || item.jir.interns().is_none() || !body.is_function() {
                return None;
            }
            Some((name, item))
        })
        .collect();
    if eligible.is_empty() {
        return;
    }
    eligible.sort_by(|(a_name, a_item), (b_name, b_item)| {
        let blocks = |item: &LinkItem| {
            item.jir
                .body()
                .and_then(mires_object::jir::semantic::Body::as_fn)
                .map_or(0, |fn_body| fn_body.blocks.len())
        };
        blocks(b_item)
            .cmp(&blocks(a_item))
            .then_with(|| a_name.cmp(b_name))
    });
    let built = crate::par::map(&eligible, |&(name, item)| {
        let summary = item.jir.summary().expect("eligible item has summary");
        let body = item.jir.body().expect("eligible item has body");
        let interns = item.jir.interns().expect("eligible item has interns");
        let input = crate::lower::LowerInput {
            name,
            summary,
            body: mires_object::item::BodyRef::Decoded(body),
            interns,
            table: &interns.types,
            origins: item.jir.origins(),
            origin_object: None,
            opts,
            plans: &crate::lower::DEFAULT_WHOLE_PROGRAM_PLANS,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::Bytes,
            ascii: None,
        };
        crate::lower::build_func(&input)
    });
    for ((name, _), res) in eligible.into_iter().zip(built) {
        out.insert(name.clone(), res);
    }
}

pub(super) fn hash_allocator_provider(hasher: &mut Hasher128, prov: AllocatorProvider) {
    let tag: u8 = match prov {
        AllocatorProvider::Unknown => 0,
        AllocatorProvider::Default => 1,
        AllocatorProvider::Custom => 2,
        AllocatorProvider::Conflict => 3,
    };
    hasher.write(&[tag]);
}

fn is_vec_oob_assert_semantic(semantic: BodySemantic) -> bool {
    matches!(
        semantic,
        BodySemantic::Standard(
            StandardOperation::VecRemove
                | StandardOperation::VecSwapRemove
                | StandardOperation::VecInsert
                | StandardOperation::VecSplitOff
        )
    )
}

/// Satisfies `Encoded` JIR function items in `names` directly from daemon `PreAbiFuncMemCache`,
/// installing `LinkJir::EvictedFn` with its enum-specialized `Arc<Interns>` and recording hits
/// in `prebuilt` so S3 decoding, enum specialization, and `build_func` are all skipped.
///
/// Returns the subset of `names` that still need S3 body decoding from disk.
pub(super) fn hydrate_stage1_pre_abi_hits(
    table: &mut BTreeMap<JsName, LinkItem>,
    names: &[JsName],
    enum_repr: &EnumReprPlan,
    opts: &Opts,
    ram_caches: Option<&LinkCaches>,
    prebuilt: &mut Stage1PrebuiltState,
) -> Vec<JsName> {
    let pre_abi_cache = ram_caches
        .filter(|_| crate::daemon::ram_ir_cache_enabled(opts))
        .map(|c| &c.pre_abi_fns);
    let Some(pre_abi_cache) = pre_abi_cache else {
        return names
            .iter()
            .filter(|name| {
                table
                    .get(*name)
                    .is_some_and(|it| it.jir.has_body() && !it.jir.has_body_or_header())
            })
            .cloned()
            .collect();
    };

    let mut enum_cache = ObjectEnumReprHashCache::new(enum_repr);
    let mut still_to_decode = Vec::new();
    let mut hits: Vec<(JsName, Arc<CachedPreAbiFn>)> = Vec::new();
    for name in names {
        let Some(item) = table.get(name) else {
            continue;
        };
        if !item.jir.has_body() || item.jir.has_body_or_header() {
            continue;
        }
        let Some(key) = compute_pre_abi_fn_key(item, opts, &mut enum_cache) else {
            still_to_decode.push(name.clone());
            continue;
        };
        let Some(cached) = pre_abi_cache.get(key) else {
            still_to_decode.push(name.clone());
            continue;
        };
        if key.requires_origins() && cached.origins.is_none() {
            still_to_decode.push(name.clone());
            continue;
        }
        if is_vec_oob_assert_semantic(cached.base_header.semantic) {
            still_to_decode.push(name.clone());
            continue;
        }
        hits.push((name.clone(), cached));
    }

    let clone_one = |(name, cached): (JsName, Arc<CachedPreAbiFn>)| {
        let header = Box::new(cached.base_header.clone());
        let origins = cached.origins.as_ref().map(|o| Box::new((**o).clone()));
        let func = cached.func.clone();
        (name, cached, header, origins, func)
    };
    let hydrated = if hits.len() > 16 && crate::par::num_threads() > 1 {
        crate::par::map_owned(hits, clone_one)
    } else {
        hits.into_iter().map(clone_one).collect()
    };

    for (name, cached, header, origins, func) in hydrated {
        let item = table
            .get_mut(&name)
            .expect("invariant: item present after immutable lookup");
        let prev = std::mem::take(&mut item.jir);
        let LinkJir::Encoded {
            summary, object, ..
        } = prev
        else {
            item.jir = prev;
            still_to_decode.push(name);
            continue;
        };
        item.jir = LinkJir::EvictedFn {
            summary,
            object,
            linked_interns: Some(Arc::clone(&cached.interns)),
            header,
            origins,
        };
        prebuilt.specialized_items.insert(name.clone());
        prebuilt
            .prebuilt_funcs
            .entry(name.clone())
            .or_insert_with(|| Ok(func));
        prebuilt.stage1_pre_abi_hits.insert(name, cached);
    }
    still_to_decode
}

/// Populates daemon `PreAbiFuncMemCache` with pure, enum-specialized Stage 1 `VerifiedFunc<PreAbi>`
/// items BEFORE any `type_id_fold` or `fold_unused_custom_panic_hook` mutations run.
pub(super) fn populate_stage1_pre_abi_cache(
    table: &BTreeMap<JsName, LinkItem>,
    newly_built_names: &[JsName],
    prebuilt_funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    enum_repr: &EnumReprPlan,
    opts: &Opts,
    ram_caches: Option<&LinkCaches>,
    skip_names: &BTreeSet<JsName>,
) {
    let Some(pre_abi_cache) = ram_caches
        .filter(|_| crate::daemon::ram_ir_cache_enabled(opts))
        .map(|c| &c.pre_abi_fns)
    else {
        return;
    };
    if newly_built_names.is_empty() {
        return;
    }
    let mut enum_cache = ObjectEnumReprHashCache::new(enum_repr);
    let load_origins = partition::needs_origins(opts);
    let mut shared_obj_interns: BTreeMap<
        (Option<Hash128>, Option<Hash128>),
        Arc<mires_object::jir::interns::Interns>,
    > = BTreeMap::new();
    for name in newly_built_names {
        if skip_names.contains(name) {
            continue;
        }
        let Some(Ok(vf)) = prebuilt_funcs.get(name) else {
            continue;
        };
        let Some(item) = table.get(name) else {
            continue;
        };
        let Some(fn_body) = item.jir.body().and_then(Body::as_fn) else {
            continue;
        };
        if is_vec_oob_assert_semantic(fn_body.semantic) {
            continue;
        }
        let Some(key) = compute_pre_abi_fn_key(item, opts, &mut enum_cache) else {
            continue;
        };
        let interns = match &item.jir {
            LinkJir::Decoded {
                linked_interns: Some(arc),
                ..
            }
            | LinkJir::Encoded {
                linked_interns: Some(arc),
                ..
            }
            | LinkJir::EvictedFn {
                linked_interns: Some(arc),
                ..
            } => Arc::clone(arc),
            _ => {
                let Some(obj) = partition::backing_object(&item.jir) else {
                    continue;
                };
                let obj_key = (
                    object_section_checksum(obj, SectionId::Interns),
                    object_section_checksum(obj, SectionId::Summaries),
                );
                if let Some(existing) = shared_obj_interns.get(&obj_key) {
                    Arc::clone(existing)
                } else if let Ok(ins) = obj.interns() {
                    let arc = Arc::new(ins.clone());
                    shared_obj_interns.insert(obj_key, Arc::clone(&arc));
                    arc
                } else {
                    continue;
                }
            }
        };
        let (base_header, direct_call_boundary_tys) =
            build_cached_evicted_fn_header(fn_body, Some(interns.as_ref()));
        let jir_link_deps = crate::link::collect_jir_link_dependencies(&item.jir);
        let origins = if load_origins || key.requires_origins() {
            if let Some(o) = item.jir.origins() {
                Some(Arc::new(o.clone()))
            } else if key.requires_origins() {
                let Some(summary) = item.jir.summary() else {
                    continue;
                };
                let Some(obj) = partition::backing_object(&item.jir) else {
                    continue;
                };
                match obj.origins(summary) {
                    Ok(Some(origin_table)) => Some(Arc::new(origin_table)),
                    Ok(None) | Err(_) => continue,
                }
            } else {
                None
            }
        } else {
            None
        };
        pre_abi_cache.insert(
            key,
            Arc::new(CachedPreAbiFn {
                func: vf.clone(),
                interns,
                origins,
                base_header,
                direct_call_boundary_tys,
                jir_link_deps,
            }),
        );
    }
}
