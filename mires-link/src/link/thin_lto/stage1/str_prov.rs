//! Stage 1 `&str` provenance hint/witness cache probing, cold probe target selection,
//! and whole-program fallback.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use mires_object::jir::hash::{Hash128, Hasher128};
use mires_object::object::{ItemKind, SectionId};

use crate::analysis::str_provenance;
use crate::daemon::{LinkCaches, StrProvSnapshotCtxKey};
use crate::diag::Sink;
use crate::item::{JsName, LinkItem};
use crate::jir::summary::{ItemSummary, ThinFlags};
use crate::link::compile::StrProvState;
use crate::link::partition::cache::{
    exe_fingerprint, ContentKey, PartitionCache, StrProvProgramKey, StrProvWitnessKey,
};
use crate::link::partition::{self, PartitionId};
use crate::opt::pass_config::PassConfig;
use crate::opts::Opts;
use crate::plan::enum_repr::EnumReprPlan;

use super::super::stage2::{object_section_checksum, ThinLtoStrProvProbeInput};
use super::buckets::{build_reachable_index, collect_entries_from_sorted, FastStrMap};
use super::keys::{
    backing_object, hash_item_kind, hash_linkage, hash_opt_abi, hash_opt_hash, hash_opt_type_id,
    hash_semantic_key, hash_str, section_checksum,
};
use super::repr_probe::{
    build_stage1_funcs_into, hydrate_stage1_pre_abi_hits, is_panic_has_custom_hook,
    populate_stage1_pre_abi_cache, resolve_object_enum_repr_hashes, specialize_enum_subset_once,
    ObjSectionKey,
};
use super::slices::is_offered_item;
use super::summary::{valid_thin, SummaryScan};
use super::{
    thin_lto_opts_hash_for_policy, Stage1PrebuiltState, Stage1ProgramView, ThinLtoLowerer,
    MAX_WITNESS_PARTITIONS,
};

// -------------------------------------------------------------------------------------------
// Stage 1b: Exact 3-state `&str` provenance (`StrProvState`) hint / witness / probe / exact
// -------------------------------------------------------------------------------------------

pub(super) struct ThinLtoProbePlan {
    pub(super) probe_names: Vec<JsName>,
    pub(super) complete_candidates: BTreeSet<JsName>,
}

pub(super) struct Stage1StrProvProbe {
    pub(super) resolved_str_prov: Option<StrProvState>,
    pub(super) program_key: StrProvProgramKey,
    pub(super) witness_context_key: StrProvWitnessKey,
    pub(super) fat_observed_witness_context_key: StrProvWitnessKey,
    pub(super) part_keys: Vec<ContentKey>,
    pub(super) part_key_map: BTreeMap<(String, u32), ContentKey>,
    pub(super) probe_plan: Option<ThinLtoProbePlan>,
}

pub(super) fn compute_all_part_strprov_keys(
    entries: &[(&JsName, &LinkItem)],
    part_ids: &[PartitionId],
    part_items: &[Vec<u32>],
    opts: &Opts,
) -> Vec<ContentKey> {
    let mut part_indices: Vec<usize> = (0..part_ids.len()).collect();
    if part_indices.len() > 1 && crate::par::num_threads() > 1 {
        part_indices.sort_unstable_by_key(|&p| (std::cmp::Reverse(part_items[p].len()), p));
        let mut computed: Vec<(usize, ContentKey)> = crate::par::map(&part_indices, |&p_idx| {
            (
                p_idx,
                compute_part_strprov_key(entries, &part_ids[p_idx], &part_items[p_idx], opts),
            )
        });
        computed.sort_unstable_by_key(|&(p_idx, _)| p_idx);
        computed.into_iter().map(|(_, k)| k).collect()
    } else {
        part_indices
            .into_iter()
            .map(|p_idx| {
                compute_part_strprov_key(entries, &part_ids[p_idx], &part_items[p_idx], opts)
            })
            .collect()
    }
}

pub(super) fn compute_program_b1_key(
    part_ids: &[PartitionId],
    part_keys: &[ContentKey],
    opts: &Opts,
    devirt_policy: crate::link::DevirtWorldPolicy,
) -> Hash128 {
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.thin_lto.b1_prog.v3\0");
    hasher.write(&exe_fingerprint().to_bytes());
    hasher.write(&thin_lto_opts_hash_for_policy(opts, devirt_policy).to_bytes());
    let mut roots: Vec<&str> = opts.roots().iter().map(String::as_str).collect();
    roots.sort_unstable();
    roots.dedup();
    hasher.write(&(roots.len() as u64).to_le_bytes());
    for root in roots {
        hash_str(&mut hasher, root);
    }
    hasher.write(&(part_ids.len() as u64).to_le_bytes());
    for (pid, key) in part_ids.iter().zip(part_keys) {
        hash_str(&mut hasher, &pid.crate_name);
        hasher.write(&pid.bucket.to_le_bytes());
        hasher.write(&key.to_bytes());
    }
    hasher.finish()
}

pub(super) fn compute_part_strprov_key(
    entries: &[(&JsName, &LinkItem)],
    pid: &PartitionId,
    part_items: &[u32],
    opts: &Opts,
) -> ContentKey {
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.thin_lto.strprov.part.v2\0");
    hasher.write(&exe_fingerprint().to_bytes());
    hash_str(&mut hasher, &pid.crate_name);
    hasher.write(&pid.bucket.to_le_bytes());
    hasher.write(&(part_items.len() as u64).to_le_bytes());
    for &idx in part_items {
        let (name, item) = entries[idx as usize];
        let offered = is_offered_item(item, opts);
        hash_str(&mut hasher, name.as_str());
        hash_item_kind(&mut hasher, item.kind);
        hash_str(&mut hasher, &item.crate_name);
        hash_str(&mut hasher, &item.debug_path);
        hash_linkage(&mut hasher, &item.linkage);
        hasher.write(&[u8::from(item.dts.is_some()), u8::from(offered)]);
        hasher.write(&(item.refs.len() as u64).to_le_bytes());
        for r in &item.refs {
            hash_str(&mut hasher, r.as_str());
        }
        match item.jir.summary() {
            Some(summary) => {
                hasher.write(&[1]);
                hash_semantic_key(&mut hasher, &summary.key);
                hash_opt_hash(&mut hasher, summary.semantic_hash());
                hash_opt_abi(&mut hasher, summary.abi());
                hasher.write(&summary.class().0.to_le_bytes());
                hash_opt_type_id(&mut hasher, summary.thin().and_then(|t| t.drop_glue_ty()));
            }
            None => hasher.write(&[0]),
        }
        if offered && item.jir.has_body() {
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
        } else {
            hash_str(&mut hasher, &item.js);
        }
    }
    ContentKey::from_hash(hasher.finish())
}

pub(super) fn compute_thin_program_strprov_key(
    part_ids: &[PartitionId],
    part_keys: &[ContentKey],
    core_and_alloc_ids: &BTreeSet<u64>,
    opts: &Opts,
) -> StrProvProgramKey {
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.thin_lto.strprov.prog.v1\0");
    hasher.write(&exe_fingerprint().to_bytes());
    hasher.write(&[u8::from(opts.is_optimized())]);
    let mut roots: Vec<&str> = opts.roots().iter().map(String::as_str).collect();
    roots.sort_unstable();
    hasher.write(&(roots.len() as u64).to_le_bytes());
    for root in roots {
        hash_str(&mut hasher, root);
    }
    hasher.write(&(core_and_alloc_ids.len() as u64).to_le_bytes());
    for &cid in core_and_alloc_ids {
        hasher.write(&cid.to_le_bytes());
    }
    hasher.write(&(part_ids.len() as u64).to_le_bytes());
    for (pid, key) in part_ids.iter().zip(part_keys) {
        hash_str(&mut hasher, &pid.crate_name);
        hasher.write(&pid.bucket.to_le_bytes());
        hasher.write(&key.to_bytes());
    }
    StrProvProgramKey::from_hash(hasher.finish())
}

pub(super) fn compute_thin_strprov_witness_context_key(
    opts: &Opts,
    core_and_alloc_ids: &BTreeSet<u64>,
    has_type_id: bool,
    hook_install_reachable: bool,
) -> StrProvWitnessKey {
    compute_thin_strprov_witness_context_key_with_domain(
        b"mires.thin_lto.strprov.witness_ctx.v1\0",
        opts,
        core_and_alloc_ids,
        has_type_id,
        hook_install_reachable,
    )
}

pub(super) fn compute_thin_strprov_fat_observed_witness_context_key(
    opts: &Opts,
    core_and_alloc_ids: &BTreeSet<u64>,
    has_type_id: bool,
    hook_install_reachable: bool,
) -> StrProvWitnessKey {
    compute_thin_strprov_witness_context_key_with_domain(
        b"mires.thin_lto.strprov.fat_obs_witness_ctx.v1\0",
        opts,
        core_and_alloc_ids,
        has_type_id,
        hook_install_reachable,
    )
}

fn compute_thin_strprov_witness_context_key_with_domain(
    domain: &[u8],
    opts: &Opts,
    core_and_alloc_ids: &BTreeSet<u64>,
    has_type_id: bool,
    hook_install_reachable: bool,
) -> StrProvWitnessKey {
    let mut hasher = Hasher128::new();
    hasher.write(domain);
    hasher.write(&exe_fingerprint().to_bytes());
    hasher.write(&[
        u8::from(opts.is_optimized()),
        u8::from(has_type_id),
        u8::from(hook_install_reachable),
    ]);
    let mut roots: Vec<&str> = opts.roots().iter().map(String::as_str).collect();
    roots.sort_unstable();
    hasher.write(&(roots.len() as u64).to_le_bytes());
    for root in roots {
        hash_str(&mut hasher, root);
    }
    hasher.write(&(core_and_alloc_ids.len() as u64).to_le_bytes());
    for &cid in core_and_alloc_ids {
        hasher.write(&cid.to_le_bytes());
    }
    StrProvWitnessKey::from_hash(hasher.finish())
}

pub(super) fn match_thin_strprov_witness(
    cache: &PartitionCache,
    context_key: StrProvWitnessKey,
    part_key_map: &BTreeMap<(String, u32), ContentKey>,
) -> bool {
    let Some(set) = cache.read_strprov_witnesses(context_key) else {
        return false;
    };
    set.entries.iter().any(|entry| {
        !entry.is_empty()
            && entry.iter().all(|(crate_name, bucket, expected_key)| {
                part_key_map
                    .get(&(crate_name.clone(), *bucket))
                    .is_some_and(|k| k == expected_key)
            })
    })
}

/// Resolves each witness function to its actual (possibly sub-split) `(crate_name, bucket)` via
/// `reach_index` + `item_part` + `part_ids` rather than recomputing `partition_id_for_with_cgu`.
pub(super) fn witness_funcs_to_thin_partitions(
    witness_funcs: &BTreeSet<JsName>,
    table: &BTreeMap<JsName, LinkItem>,
    reach_index: &FastStrMap<'_, u32>,
    part_ids: &[PartitionId],
    item_part: &[u32],
    part_key_map: &BTreeMap<(String, u32), ContentKey>,
    has_type_id: bool,
) -> Option<Vec<(String, u32, ContentKey)>> {
    if witness_funcs.is_empty() {
        return None;
    }
    let mut expanded = witness_funcs.clone();
    if has_type_id {
        let seeds: Vec<JsName> = witness_funcs.iter().cloned().collect();
        expanded.extend(partition::collect_zero_arg_callees(table, &seeds));
    }
    let mut parts: BTreeMap<(String, u32), ContentKey> = BTreeMap::new();
    for name in &expanded {
        let &item_idx = reach_index.get(name.as_str())?;
        let pid = part_ids.get(item_part[item_idx as usize] as usize)?;
        let &key = part_key_map.get(&(pid.crate_name.clone(), pid.bucket))?;
        parts.insert((pid.crate_name.clone(), pid.bucket), key);
    }
    if parts.is_empty() || parts.len() > MAX_WITNESS_PARTITIONS {
        return None;
    }
    Some(
        parts
            .into_iter()
            .map(|((crate_name, bucket), key)| (crate_name, bucket, key))
            .collect(),
    )
}

pub(super) fn write_thin_strprov_state_hint(
    cache: &PartitionCache,
    key: StrProvProgramKey,
    fat_str: bool,
    string_prov_obs: bool,
) {
    if cache
        .write_strprov_state_hint(key, fat_str, string_prov_obs)
        .is_err()
    {
        // Non-fatal cache write error; next link recomputes cleanly.
    }
}

pub(super) fn write_thin_strprov_witnesses(
    cache: &PartitionCache,
    context_key: StrProvWitnessKey,
    entries: Vec<Vec<(String, u32, ContentKey)>>,
) {
    if entries.is_empty() {
        return;
    }
    if cache
        .record_strprov_witnesses(context_key, entries)
        .is_err()
    {
        // Non-fatal cache write error; next link recomputes cleanly.
    }
}

pub(super) fn probe_stage1_strprov_s2(
    view: &Stage1ProgramView<'_>,
    core_and_alloc_ids: &BTreeSet<u64>,
    scan: &SummaryScan,
    cache: Option<&PartitionCache>,
    max_full_strprov_items: usize,
) -> Stage1StrProvProbe {
    let Stage1ProgramView {
        table,
        entries,
        reach_index,
        part_ids,
        part_items,
        item_part,
        opts,
    } = *view;
    let part_keys = compute_all_part_strprov_keys(entries, part_ids, part_items, opts);

    let program_key =
        compute_thin_program_strprov_key(part_ids, &part_keys, core_and_alloc_ids, opts);
    let witness_context_key = compute_thin_strprov_witness_context_key(
        opts,
        core_and_alloc_ids,
        scan.flags.any_type_id(),
        scan.flags.hook_install_reachable(),
    );
    let fat_observed_witness_context_key = compute_thin_strprov_fat_observed_witness_context_key(
        opts,
        core_and_alloc_ids,
        scan.flags.any_type_id(),
        scan.flags.hook_install_reachable(),
    );

    let part_key_map: BTreeMap<(String, u32), ContentKey> = part_ids
        .iter()
        .zip(part_keys.iter())
        .map(|(pid, &key)| ((pid.crate_name.clone(), pid.bucket), key))
        .collect();

    let allow_imprecise_witness = entries.len() > max_full_strprov_items || !opts.is_optimized();

    if let Some(cache) = cache {
        if let Some((fat_str, string_prov_obs)) = cache.read_strprov_state_hint(program_key) {
            return Stage1StrProvProbe {
                resolved_str_prov: Some(StrProvState::from_flags(fat_str, string_prov_obs)),
                program_key,
                witness_context_key,
                fat_observed_witness_context_key,
                part_keys,
                part_key_map,
                probe_plan: None,
            };
        }
        if !scan.flags.any_type_id() || scan.flags.all_have_abi() {
            // Exact `FatObserved` (`fat_str = true, string_prov_obs = true`) is the top of the
            // lattice (`Primitive < FatDecoupled < FatObserved`), so a matching `FatObserved`
            // monotonic witness short-circuits even for `<= MAX_FULL_STRPROV_ITEMS` optimized
            // builds. Imprecise `fat_str = true` witnesses only short-circuit above the cutoff or
            // when unoptimized so `FatDecoupled` programs still preserve `NativeString`.
            let witness_matched =
                match_thin_strprov_witness(cache, fat_observed_witness_context_key, &part_key_map)
                    || (allow_imprecise_witness
                        && match_thin_strprov_witness(cache, witness_context_key, &part_key_map));
            if witness_matched {
                write_thin_strprov_state_hint(cache, program_key, true, true);
                return Stage1StrProvProbe {
                    resolved_str_prov: Some(StrProvState::FatObserved),
                    program_key,
                    witness_context_key,
                    fat_observed_witness_context_key,
                    part_keys,
                    part_key_map,
                    probe_plan: None,
                };
            }
        }
    }

    let probe_plan = if allow_imprecise_witness
        && scan.flags.all_have_abi()
        && !scan.str_prov_sink_candidates.is_empty()
    {
        plan_thin_lto_strprov_probe(
            table,
            entries,
            reach_index,
            item_part,
            core_and_alloc_ids,
            scan,
            opts.roots(),
        )
    } else {
        None
    };

    Stage1StrProvProbe {
        resolved_str_prov: None,
        program_key,
        witness_context_key,
        fat_observed_witness_context_key,
        part_keys,
        part_key_map,
        probe_plan,
    }
}

pub(super) struct Stage1StrProvMissInput<'a> {
    pub(super) dcx: &'a Sink,
    pub(super) reachable: &'a [JsName],
    pub(super) sorted_names: &'a [JsName],
    pub(super) entries_len: usize,
    pub(super) max_full_strprov_items: usize,
    pub(super) probe: Stage1StrProvProbe,
    pub(super) part_ids: &'a [PartitionId],
    pub(super) item_part: &'a [u32],
    pub(super) core_and_alloc_ids: &'a BTreeSet<u64>,
    pub(super) scan: &'a SummaryScan,
    pub(super) enum_repr: &'a EnumReprPlan,
    pub(super) enum_repr_digest: Hash128,
    pub(super) opts: &'a Opts,
    pub(super) cache: Option<&'a PartitionCache>,
    pub(super) ram_caches: Option<&'a LinkCaches>,
}

const MAX_INCREMENTAL_STRPROV_CHANGED_ITEMS: usize = 64;

pub(super) fn compute_strprov_snapshot_ctx_key(
    opts: &Opts,
    core_and_alloc_ids: &BTreeSet<u64>,
    has_type_id: bool,
    hook_install_reachable: bool,
) -> StrProvSnapshotCtxKey {
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.daemon.strprov_snapshot_ctx.v2\0");
    hasher.write(&exe_fingerprint().to_bytes());
    let passes = PassConfig::from_opts(opts);
    let opt_tuple = (opts.optimizer(), opts.profile());
    let opt_bytes = postcard::to_allocvec(&opt_tuple)
        .expect("postcard serialization of strprov optimizer opts is infallible");
    hasher.write(&(opt_bytes.len() as u64).to_le_bytes());
    hasher.write(&opt_bytes);
    passes.hash_env_into(&mut hasher);
    hasher.write(&[
        u8::from(opts.is_optimized()),
        u8::from(passes.is_optimized()),
        u8::from(passes.ast_dce()),
        u8::from(passes.bstr_opt()),
        u8::from(passes.enum_repr()),
        u8::from(has_type_id),
        u8::from(hook_install_reachable),
    ]);
    let mut roots: Vec<&str> = opts.roots().iter().map(String::as_str).collect();
    roots.sort_unstable();
    hasher.write(&(roots.len() as u64).to_le_bytes());
    for root in roots {
        hash_str(&mut hasher, root);
    }
    hasher.write(&(core_and_alloc_ids.len() as u64).to_le_bytes());
    for &cid in core_and_alloc_ids {
        hasher.write(&cid.to_le_bytes());
    }
    StrProvSnapshotCtxKey::from_hash(hasher.finish())
}

fn hash_strprov_s2_item(
    name: &JsName,
    item: &LinkItem,
    obj_enum_hashes: &crate::fast_hash::LookupMap<ObjSectionKey, Hash128>,
    opts: &Opts,
) -> Hash128 {
    let offered = is_offered_item(item, opts);
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.daemon.strprov_s2_item.v1\0");
    hash_str(&mut hasher, name.as_str());
    hash_item_kind(&mut hasher, item.kind);
    hash_str(&mut hasher, &item.crate_name);
    hash_str(&mut hasher, &item.debug_path);
    hash_linkage(&mut hasher, &item.linkage);
    hasher.write(&[u8::from(item.dts.is_some()), u8::from(offered)]);
    hasher.write(&(item.refs.len() as u64).to_le_bytes());
    for r in &item.refs {
        hash_str(&mut hasher, r.as_str());
    }
    match item.jir.summary() {
        Some(summary) => {
            hasher.write(&[1]);
            hash_semantic_key(&mut hasher, &summary.key);
            hash_opt_hash(&mut hasher, summary.semantic_hash());
            hash_opt_abi(&mut hasher, summary.abi());
            hasher.write(&summary.class().0.to_le_bytes());
            hash_opt_type_id(&mut hasher, summary.thin().and_then(|t| t.drop_glue_ty()));
        }
        None => hasher.write(&[0]),
    }
    if offered && item.jir.has_body() {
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
        if let Some(obj) = backing_object(&item.jir) {
            let obj_key = (
                object_section_checksum(obj, SectionId::Interns),
                object_section_checksum(obj, SectionId::Summaries),
            );
            hash_opt_hash(&mut hasher, obj_enum_hashes.get(&obj_key).copied());
        } else {
            hasher.write(&[0]);
        }
    } else {
        hash_str(&mut hasher, &item.js);
    }
    hasher.finish()
}

/// Computes per-item Stage 1b S2 digests in parallel over sorted `entries`, resolving per-CGU
/// `EnumReprPlan` slice hashes via [`PhaseCAnalysesMemCache::object_enum_repr_hashes`].
///
/// Output vector aligns 1:1 with `sorted_names` (exact ascending `JsName` order), avoiding
/// `JsName` clones and `BTreeMap` insertions on incremental snapshot hits.
fn compute_strprov_s2_item_hashes_parallel(
    table: &BTreeMap<JsName, LinkItem>,
    sorted_names: &[JsName],
    enum_repr: &EnumReprPlan,
    enum_repr_digest: Hash128,
    ram_caches: Option<&LinkCaches>,
    opts: &Opts,
) -> Vec<Hash128> {
    let entries = collect_entries_from_sorted(table, sorted_names);
    let mut seen_objs: crate::fast_hash::LookupSet<ObjSectionKey> =
        crate::fast_hash::LookupSet::new();
    let mut unique_objects: Vec<(ObjSectionKey, &mires_object::object::Object)> = Vec::new();
    for &(_, item) in &entries {
        if is_offered_item(item, opts) && item.jir.has_body() {
            if let Some(obj) = backing_object(&item.jir) {
                let obj_key = (
                    object_section_checksum(obj, SectionId::Interns),
                    object_section_checksum(obj, SectionId::Summaries),
                );
                if seen_objs.insert(obj_key) {
                    unique_objects.push((obj_key, obj));
                }
            }
        }
    }
    let phase_c = ram_caches.map(|c| &c.phase_c_analyses);
    let obj_enum_hashes =
        resolve_object_enum_repr_hashes(&unique_objects, enum_repr, enum_repr_digest, phase_c);

    let n = entries.len();
    let n_threads = crate::par::num_threads();
    if n >= 256 && n_threads > 1 {
        let n_chunks = (n_threads * 4).clamp(1, n);
        let chunk_size = n.div_ceil(n_chunks).max(1);
        let chunks: Vec<&[(&JsName, &LinkItem)]> = entries.chunks(chunk_size).collect();
        crate::par::map(&chunks, |chunk| {
            let mut out = Vec::with_capacity(chunk.len());
            for &(name, item) in *chunk {
                out.push(hash_strprov_s2_item(name, item, &obj_enum_hashes, opts));
            }
            out
        })
        .into_iter()
        .flatten()
        .collect()
    } else {
        entries
            .iter()
            .map(|&(name, item)| hash_strprov_s2_item(name, item, &obj_enum_hashes, opts))
            .collect()
    }
}

struct IncrementalStrProvCtx<'a> {
    dcx: &'a Sink,
    sorted_names: &'a [JsName],
    scan: &'a SummaryScan,
    enum_repr: &'a EnumReprPlan,
    opts: &'a Opts,
    ram_caches: &'a LinkCaches,
    fold_unused_panic_hook: bool,
}

fn try_incremental_strprov_from_ram_snapshot(
    table: &mut BTreeMap<JsName, LinkItem>,
    ctx: &IncrementalStrProvCtx<'_>,
    snapshot: &str_provenance::StrProvSnapshot,
    cur_s2_hashes: &[Hash128],
    prebuilt: &mut Stage1PrebuiltState,
) -> Option<str_provenance::StrProvSnapshot> {
    if ctx.sorted_names.len() != snapshot.s2_item_keys.len()
        || cur_s2_hashes.len() != ctx.sorted_names.len()
    {
        return None;
    }
    let mut changed_entries: Vec<(JsName, Hash128)> = Vec::new();
    for ((name, &cur_hash), (old_name, &old_hash)) in ctx
        .sorted_names
        .iter()
        .zip(cur_s2_hashes.iter())
        .zip(snapshot.s2_item_keys.iter())
    {
        if name != old_name {
            return None;
        }
        if cur_hash != old_hash {
            changed_entries.push((name.clone(), cur_hash));
            if changed_entries.len() > MAX_INCREMENTAL_STRPROV_CHANGED_ITEMS {
                return None;
            }
        }
    }
    if changed_entries.is_empty() {
        return Some(snapshot.clone());
    }

    let extra_roots: BTreeSet<&str> = ctx.opts.roots().iter().map(String::as_str).collect();
    let tid_blocked: BTreeSet<JsName> = if ctx.scan.flags.any_type_id() {
        let mut blocked: BTreeSet<JsName> = BTreeSet::new();
        let mut seeds: Vec<JsName> = Vec::new();
        for name in ctx.sorted_names {
            if let Some(it) = table.get(name) {
                if valid_thin(it).is_some_and(|t| t.flags.contains(ThinFlags::HAS_TYPE_ID)) {
                    blocked.insert(name.clone());
                    seeds.push(name.clone());
                }
            }
        }
        blocked.extend(partition::collect_zero_arg_callees(table, &seeds));
        blocked
    } else {
        BTreeSet::new()
    };

    let mut changed_reachable_fns: Vec<JsName> = Vec::new();
    for (name, _) in &changed_entries {
        let item = table.get(name)?;
        if item.kind == ItemKind::Vtable || item.kind == ItemKind::Static {
            return None;
        }
        if tid_blocked.contains(name)
            || (ctx.fold_unused_panic_hook && is_panic_has_custom_hook(item))
        {
            return None;
        }
        if let Some(rec) = snapshot.reachable_records.get(name) {
            if !rec.is_active_fn() || item.kind != ItemKind::Fn || !item.jir.has_body() {
                return None;
            }
            changed_reachable_fns.push(name.clone());
        } else if item.linkage.is_root() || extra_roots.contains(name.as_str()) {
            return None;
        }
    }

    let mut updated_s2_keys = snapshot.s2_item_keys.clone();
    for (name, h) in changed_entries {
        updated_s2_keys.insert(name, h);
    }

    if changed_reachable_fns.is_empty() {
        let mut updated = snapshot.clone();
        updated.s2_item_keys = updated_s2_keys;
        return Some(updated);
    }

    // Decode, enum-specialize, and build ONLY the 1..=64 changed reachable functions (reusing
    // them in Stage 1c and Stage 2).
    let to_decode = hydrate_stage1_pre_abi_hits(
        table,
        &changed_reachable_fns,
        ctx.enum_repr,
        ctx.opts,
        Some(ctx.ram_caches),
        prebuilt,
    );
    if !to_decode.is_empty() {
        partition::decode_name_set(ctx.dcx, table, &to_decode, ctx.opts);
    }
    let newly_built: Vec<JsName> = changed_reachable_fns
        .iter()
        .filter(|n| !prebuilt.prebuilt_funcs.contains_key(*n))
        .cloned()
        .collect();
    specialize_enum_subset_once(
        table,
        ctx.enum_repr,
        &changed_reachable_fns,
        &mut prebuilt.specialized_items,
    );
    build_stage1_funcs_into(
        table,
        &changed_reachable_fns,
        ctx.opts,
        &mut prebuilt.prebuilt_funcs,
    );
    if !newly_built.is_empty() {
        populate_stage1_pre_abi_cache(
            table,
            &newly_built,
            &prebuilt.prebuilt_funcs,
            ctx.enum_repr,
            ctx.opts,
            Some(ctx.ram_caches),
            &BTreeSet::new(),
        );
    }

    str_provenance::try_verify_incremental_snapshot(
        table,
        &prebuilt.prebuilt_funcs,
        &changed_reachable_fns,
        snapshot,
        updated_s2_keys,
    )
}

#[expect(
    clippy::too_many_lines,
    reason = "orchestrates cold probe, daemon-RAM incremental snapshot verification, and full wave-based str_provenance analysis"
)]
pub(super) fn finish_stage1_strprov_on_miss(
    table: &mut BTreeMap<JsName, LinkItem>,
    input: Stage1StrProvMissInput<'_>,
    prebuilt: &mut Stage1PrebuiltState,
    runner: &dyn ThinLtoLowerer,
) -> (StrProvState, bool) {
    let Stage1StrProvMissInput {
        dcx,
        reachable,
        sorted_names,
        entries_len,
        max_full_strprov_items,
        probe,
        part_ids,
        item_part,
        core_and_alloc_ids,
        scan,
        enum_repr,
        enum_repr_digest,
        opts,
        cache,
        ram_caches,
    } = input;
    if let Some(resolved) = probe.resolved_str_prov {
        return (resolved, false);
    }

    let fold_unused_panic_hook = opts.is_optimized() && !scan.flags.hook_install_reachable();
    let run_exact_directly = entries_len <= max_full_strprov_items && opts.is_optimized();

    // 1. Fast cold probe (huge > threshold or unoptimized builds): prove `fat_str = true` from a
    //    small subset of sink candidates without decoding or building SSA for the whole program.
    if !run_exact_directly {
        if let Some(plan) = probe.probe_plan {
            partition::decode_name_set(dcx, table, &plan.probe_names, opts);
            let probe_thin_type_id_fns = plan
                .probe_names
                .iter()
                .filter(|name| {
                    table
                        .get(*name)
                        .and_then(valid_thin)
                        .is_some_and(|t| t.flags.contains(ThinFlags::HAS_TYPE_ID))
                })
                .count();
            if let Some(witness_sets) = runner.probe_stage1_fat_str(ThinLtoStrProvProbeInput {
                table,
                probe_names: &plan.probe_names,
                complete_candidates: &plan.complete_candidates,
                s2_core_and_alloc_ids: core_and_alloc_ids,
                need_type_id_fold: scan.flags.any_type_id(),
                total_thin_type_id_fns: scan.flags.total_type_id_fns,
                probe_thin_type_id_fns,
                fold_unused_panic_hook,
                opts,
            }) {
                if !witness_sets.is_empty() {
                    if let Some(cache) = cache {
                        let (_, reach_index, _) = build_reachable_index(table, reachable);
                        let entries_vec: Vec<Vec<(String, u32, ContentKey)>> = witness_sets
                            .iter()
                            .filter_map(|w| {
                                witness_funcs_to_thin_partitions(
                                    w,
                                    table,
                                    &reach_index,
                                    part_ids,
                                    item_part,
                                    &probe.part_key_map,
                                    scan.flags.any_type_id(),
                                )
                            })
                            .collect();
                        write_thin_strprov_witnesses(cache, probe.witness_context_key, entries_vec);
                        write_thin_strprov_state_hint(cache, probe.program_key, true, true);
                    }
                    return (StrProvState::FatObserved, false);
                }
            }
        }
    }

    // 2. Small / medium programs: first attempt sound incremental verification against daemon RAM
    //    `StrProvSnapshot` (decoding only the 1..=64 changed functions); on miss or structural
    //    change, hydrate unchanged functions from `PreAbiFuncMemCache` and run exact whole-program
    //    `analyze_plan_with_witnesses`.
    if entries_len <= max_full_strprov_items {
        let ram_strprov_enabled = ram_caches.is_some()
            && crate::daemon::ram_ir_cache_enabled(opts)
            && str_provenance::env_mode() == str_provenance::StrProvenanceMode::Auto;
        let snapshot_ctx_and_hashes = ram_strprov_enabled.then(|| {
            crate::profile::time("thin_lto.stage1_strprov.s2_keys", || {
                let ctx_key = compute_strprov_snapshot_ctx_key(
                    opts,
                    core_and_alloc_ids,
                    scan.flags.any_type_id(),
                    scan.flags.hook_install_reachable(),
                );
                let s2_hashes = compute_strprov_s2_item_hashes_parallel(
                    table,
                    sorted_names,
                    enum_repr,
                    enum_repr_digest,
                    ram_caches,
                    opts,
                );
                (ctx_key, s2_hashes)
            })
        });
        if let (Some(ram), Some((ctx_key, ref cur_s2_hashes))) =
            (ram_caches, &snapshot_ctx_and_hashes)
        {
            if let Some(prev_snapshot) = ram.str_prov_snapshots.get(*ctx_key) {
                let inc_ctx = IncrementalStrProvCtx {
                    dcx,
                    sorted_names,
                    scan,
                    enum_repr,
                    opts,
                    ram_caches: ram,
                    fold_unused_panic_hook,
                };
                let verified = crate::profile::time("thin_lto.stage1_strprov.inc_verify", || {
                    try_incremental_strprov_from_ram_snapshot(
                        table,
                        &inc_ctx,
                        &prev_snapshot,
                        cur_s2_hashes,
                        prebuilt,
                    )
                });
                if let Some(updated_snapshot) = verified {
                    let fat_str = !matches!(
                        updated_snapshot.plan,
                        str_provenance::StrProvenancePlan::Primitive
                    );
                    let string_prov_obs = updated_snapshot.plan.string_provenance_observed();
                    let state = StrProvState::from_flags(fat_str, string_prov_obs);
                    if let Some(cache) = cache {
                        write_thin_strprov_state_hint(
                            cache,
                            probe.program_key,
                            fat_str,
                            string_prov_obs,
                        );
                    }
                    ram.str_prov_snapshots
                        .insert(*ctx_key, Arc::new(updated_snapshot));
                    return (state, false);
                }
            }
        }

        let mut live: BTreeSet<JsName> = reachable.iter().cloned().collect();
        let mut offered_set: BTreeSet<JsName> = BTreeSet::new();
        let mut offered_queue: Vec<JsName> = Vec::new();
        for name in reachable {
            if table.get(name).is_some_and(|it| is_offered_item(it, opts))
                && offered_set.insert(name.clone())
            {
                offered_queue.push(name.clone());
            }
        }
        let mut cursor = 0usize;
        while cursor < offered_queue.len() {
            let wave_end = offered_queue.len();
            let wave: Vec<JsName> = offered_queue[cursor..wave_end].to_vec();
            let to_decode =
                hydrate_stage1_pre_abi_hits(table, &wave, enum_repr, opts, ram_caches, prebuilt);
            if !to_decode.is_empty() {
                partition::decode_name_set(dcx, table, &to_decode, opts);
            }
            let mut dep_queue: VecDeque<JsName> = VecDeque::new();
            for name in &wave {
                if let Some(cached) = prebuilt.stage1_pre_abi_hits.get(name) {
                    for dep in &cached.jir_link_deps {
                        if table.contains_key(dep) && live.insert(dep.clone()) {
                            dep_queue.push_back(dep.clone());
                        }
                    }
                    continue;
                }
                let Some(item) = table.get(name) else {
                    continue;
                };
                for dep in crate::link::collect_jir_link_dependencies(&item.jir) {
                    if table.contains_key(&dep) && live.insert(dep.clone()) {
                        dep_queue.push_back(dep);
                    }
                }
            }
            while let Some(dep) = dep_queue.pop_front() {
                if let Some(item) = table.get(&dep) {
                    if is_offered_item(item, opts) && offered_set.insert(dep.clone()) {
                        offered_queue.push(dep.clone());
                    }
                    for next in &item.refs {
                        if table.contains_key(next) && live.insert(next.clone()) {
                            dep_queue.push_back(next.clone());
                        }
                    }
                }
            }
            cursor = wave_end;
        }
        offered_queue.sort();
        offered_queue.dedup();

        // Specialize enum repr BEFORE building funcs so prebuilt funcs are valid for Stage 1c + 2.
        let spec_candidates: Vec<JsName> = live.iter().cloned().collect();
        specialize_enum_subset_once(
            table,
            enum_repr,
            &spec_candidates,
            &mut prebuilt.specialized_items,
        );

        let analysis = if let (Some(ram), Some((ctx_key, cur_s2_hashes))) =
            (ram_caches, snapshot_ctx_and_hashes)
        {
            let cur_s2_keys: BTreeMap<JsName, Hash128> =
                sorted_names.iter().cloned().zip(cur_s2_hashes).collect();
            let newly_built: Vec<JsName> = offered_queue
                .iter()
                .filter(|n| !prebuilt.prebuilt_funcs.contains_key(*n))
                .cloned()
                .collect();
            let panic_hook_skip: BTreeSet<JsName> = live
                .iter()
                .filter(|n| table.get(*n).is_some_and(is_panic_has_custom_hook))
                .cloned()
                .collect();
            if !newly_built.is_empty() {
                build_stage1_funcs_into(table, &newly_built, opts, &mut prebuilt.prebuilt_funcs);
                populate_stage1_pre_abi_cache(
                    table,
                    &newly_built,
                    &prebuilt.prebuilt_funcs,
                    enum_repr,
                    opts,
                    Some(ram),
                    &panic_hook_skip,
                );
            }
            crate::opt::type_id_fold::fold_const_type_id_branches(
                table,
                &live,
                &mut prebuilt.prebuilt_funcs,
            );
            if fold_unused_panic_hook && opts.is_optimized() && !panic_hook_skip.is_empty() {
                let _folded = crate::link::compile::fold_unused_custom_panic_hook_in_funcs_for(
                    table,
                    &panic_hook_skip,
                    &mut prebuilt.prebuilt_funcs,
                );
            }
            let empty_native_bodies = BTreeMap::new();
            let result = str_provenance::analyze_plan_with_witnesses_and_snapshot(
                table,
                &prebuilt.prebuilt_funcs,
                &empty_native_bodies,
                opts.roots(),
                cur_s2_keys,
            );
            ram.str_prov_snapshots
                .insert(ctx_key, Arc::new(result.snapshot));
            super::super::stage2::ThinLtoStrProvAnalysis {
                fat_str: !matches!(result.plan, str_provenance::StrProvenancePlan::Primitive),
                string_provenance_observed: result.plan.string_provenance_observed(),
                witnesses: result.witnesses,
            }
        } else {
            runner.analyze_stage1_fat_str(
                table,
                &live,
                &offered_queue,
                fold_unused_panic_hook,
                opts,
                &mut prebuilt.prebuilt_funcs,
            )
        };
        let state = StrProvState::from_flags(analysis.fat_str, analysis.string_provenance_observed);
        if let Some(cache) = cache {
            write_thin_strprov_state_hint(
                cache,
                probe.program_key,
                analysis.fat_str,
                analysis.string_provenance_observed,
            );
            if analysis.fat_str
                && !analysis.witnesses.is_empty()
                && (!scan.flags.any_type_id() || scan.flags.all_have_abi())
            {
                let (_, reach_index, _) = build_reachable_index(table, reachable);
                let entries_vec: Vec<Vec<(String, u32, ContentKey)>> = analysis
                    .witnesses
                    .iter()
                    .filter_map(|w| {
                        witness_funcs_to_thin_partitions(
                            w,
                            table,
                            &reach_index,
                            part_ids,
                            item_part,
                            &probe.part_key_map,
                            scan.flags.any_type_id(),
                        )
                    })
                    .collect();
                if analysis.string_provenance_observed {
                    write_thin_strprov_witnesses(
                        cache,
                        probe.fat_observed_witness_context_key,
                        entries_vec.clone(),
                    );
                }
                write_thin_strprov_witnesses(cache, probe.witness_context_key, entries_vec);
            }
        }
        return (state, true);
    }

    // 3. Huge programs (> max_full_strprov_items) without cached witness/hint or probe match:
    //    fail closed to conservative `StrProvState::FatObserved`.
    (StrProvState::FatObserved, false)
}

const PROBE_UNREACHED: u32 = u32::MAX;
const PROBE_ROOT_PARENT: u32 = u32::MAX;
const PROBE_NO_SLOT: u32 = u32::MAX;
const MAX_PROBE_CANDIDATES: usize = 64;
const MAX_PROBE_CALLEE_CLOSURE: usize = 48;
const MAX_CALLER_OWN_CLOSURE: usize = 24;
const MAX_CALLER_TINY_CLOSURE: usize = 12;
const MAX_CALLERS_PER_SINK: usize = 6;
const MAX_TINY_CALLEES_PER_CALLER: usize = 12;
const MAX_PROBE_SINK_BUDGET: usize = 1024;
const MAX_PROBE_TOTAL_NAMES: usize = 1800;
const MAX_PROBE_TYPE_ID_ANCHORS: usize = 16;
const HARD_PROBE_CAP: usize = 3072;

type ProbeSinkKey = (bool, usize, u16, u32, u32);
type ProbeSinkEntry = (bool, usize, u16, u32, u32, usize);

struct StrProvBfsGraph {
    is_fn_body: Vec<bool>,
    is_diverging: Vec<bool>,
    op_count: Vec<u16>,
    sink_indices: Vec<u32>,
    dist: Vec<u32>,
    parent: Vec<u32>,
    callers_by_sink: Vec<Vec<u32>>,
}

impl StrProvBfsGraph {
    fn root_chain(&self, start: u32) -> Vec<u32> {
        let mut chain = Vec::new();
        let mut cur = start;
        while cur != PROBE_ROOT_PARENT {
            let u = cur as usize;
            if self.is_fn_body[u] {
                chain.push(cur);
            }
            cur = self.parent[u];
        }
        chain
    }
}

fn build_strprov_bfs_graph(
    entries: &[(&JsName, &LinkItem)],
    reach_index: &FastStrMap<'_, u32>,
    core_and_alloc_ids: &BTreeSet<u64>,
    scan: &SummaryScan,
    extra_roots: &[String],
) -> Option<StrProvBfsGraph> {
    let n = entries.len();
    let mut is_fn_body = Vec::with_capacity(n);
    let mut is_diverging = Vec::with_capacity(n);
    let mut is_non_std_fn = Vec::with_capacity(n);
    let mut op_count = Vec::with_capacity(n);
    for &(_, item) in entries {
        let fn_body = item.kind == ItemKind::Fn && item.jir.has_body();
        let thin = valid_thin(item);
        is_fn_body.push(fn_body);
        is_diverging
            .push(fn_body && thin.is_some_and(|t| t.flags.contains(ThinFlags::IS_DIVERGING)));
        is_non_std_fn.push(fn_body && !partition::is_core_or_alloc_item(item, core_and_alloc_ids));
        op_count.push(thin.map_or(u16::MAX, |t| t.op_count()));
    }

    let mut sink_slot_of = vec![PROBE_NO_SLOT; n];
    let mut sink_indices: Vec<u32> = Vec::new();
    for &idx in &scan.str_prov_sink_candidates {
        let u = idx as usize;
        if is_fn_body[u] && sink_slot_of[u] == PROBE_NO_SLOT {
            sink_slot_of[u] = sink_indices.len() as u32;
            sink_indices.push(idx);
        }
    }
    if sink_indices.is_empty() {
        return None;
    }

    let extra_root_set: BTreeSet<&str> = extra_roots.iter().map(String::as_str).collect();
    let mut dist = vec![PROBE_UNREACHED; n];
    let mut parent = vec![PROBE_ROOT_PARENT; n];
    let mut queue: VecDeque<u32> = VecDeque::new();
    for (idx, &(name, item)) in entries.iter().enumerate() {
        if item.linkage.is_root() || extra_root_set.contains(name.as_str()) {
            dist[idx] = 0;
            queue.push_back(idx as u32);
        }
    }
    if queue.is_empty() {
        return None;
    }

    let mut callers_by_sink: Vec<Vec<u32>> = vec![Vec::new(); sink_indices.len()];
    while let Some(cur) = queue.pop_front() {
        let cur_u = cur as usize;
        let cur_dist = dist[cur_u];
        let cur_non_std = is_non_std_fn[cur_u];
        let (_, item) = entries[cur_u];
        for dep in &item.refs {
            let Some(&dep_idx) = reach_index.get(dep.as_str()) else {
                continue;
            };
            let dep_u = dep_idx as usize;
            if cur_non_std {
                let slot = sink_slot_of[dep_u];
                if slot != PROBE_NO_SLOT && cur != dep_idx {
                    callers_by_sink[slot as usize].push(cur);
                }
            }
            if dist[dep_u] == PROBE_UNREACHED {
                dist[dep_u] = cur_dist.saturating_add(1);
                parent[dep_u] = cur;
                queue.push_back(dep_idx);
            }
        }
    }

    Some(StrProvBfsGraph {
        is_fn_body,
        is_diverging,
        op_count,
        sink_indices,
        dist,
        parent,
        callers_by_sink,
    })
}

struct ClosureExpander<'a> {
    table: &'a BTreeMap<JsName, LinkItem>,
    entries: &'a [(&'a JsName, &'a LinkItem)],
    reach_index: &'a FastStrMap<'a, u32>,
    is_fn_body: &'a [bool],
    is_diverging: &'a [bool],
    stamp: Vec<u32>,
    stamp_gen: u32,
    bfs_q: VecDeque<u32>,
}

impl ClosureExpander<'_> {
    fn expand(&mut self, seed: u32, limit: usize) -> Option<Vec<u32>> {
        self.stamp_gen = self.stamp_gen.wrapping_add(1);
        if self.stamp_gen == 0 {
            self.stamp.fill(0);
            self.stamp_gen = 1;
        }
        let g = self.stamp_gen;
        self.bfs_q.clear();
        let mut visited = Vec::with_capacity(limit.min(16));
        self.stamp[seed as usize] = g;
        visited.push(seed);
        if visited.len() > limit {
            return None;
        }
        self.bfs_q.push_back(seed);
        while let Some(cur) = self.bfs_q.pop_front() {
            let (_, item) = self.entries[cur as usize];
            for dep in &item.refs {
                if let Some(&dep_idx) = self.reach_index.get(dep.as_str()) {
                    let dep_u = dep_idx as usize;
                    if !self.is_fn_body[dep_u] || self.is_diverging[dep_u] {
                        continue;
                    }
                    if self.stamp[dep_u] != g {
                        self.stamp[dep_u] = g;
                        visited.push(dep_idx);
                        if visited.len() > limit {
                            return None;
                        }
                        self.bfs_q.push_back(dep_idx);
                    }
                } else if self
                    .table
                    .get(dep)
                    .is_some_and(|it| it.kind == ItemKind::Fn && it.jir.has_body())
                {
                    return None;
                }
            }
        }
        Some(visited)
    }
}

struct ProbeCommitState {
    probe_in: Vec<bool>,
    probe_list: Vec<u32>,
    complete_in: Vec<bool>,
    complete_list: Vec<u32>,
}

impl ProbeCommitState {
    fn new(n: usize) -> Self {
        Self {
            probe_in: vec![false; n],
            probe_list: Vec::new(),
            complete_in: vec![false; n],
            complete_list: Vec::new(),
        }
    }

    fn try_commit(&mut self, probe_add: &[u32], complete_add: &[u32], budget: usize) -> bool {
        let mut marginal = 0usize;
        let mut seen_local: BTreeSet<u32> = BTreeSet::new();
        for &idx in probe_add.iter().chain(complete_add.iter()) {
            if !self.probe_in[idx as usize] && seen_local.insert(idx) {
                marginal += 1;
            }
        }
        if self.probe_list.len() + marginal > budget {
            return false;
        }
        for &idx in probe_add {
            let u = idx as usize;
            if !self.probe_in[u] {
                self.probe_in[u] = true;
                self.probe_list.push(idx);
            }
        }
        for &idx in complete_add {
            let u = idx as usize;
            if !self.probe_in[u] {
                self.probe_in[u] = true;
                self.probe_list.push(idx);
            }
            if !self.complete_in[u] {
                self.complete_in[u] = true;
                self.complete_list.push(idx);
            }
        }
        true
    }
}

fn select_diverse_probe_sinks(
    graph: &StrProvBfsGraph,
    item_part: &[u32],
    expander: &mut ClosureExpander<'_>,
) -> Vec<ProbeSinkEntry> {
    let mut by_part: BTreeMap<u32, Vec<ProbeSinkEntry>> = BTreeMap::new();
    for (slot, &sink_idx) in graph.sink_indices.iter().enumerate() {
        let u = sink_idx as usize;
        if graph.dist[u] == PROBE_UNREACHED {
            continue;
        }
        let closure_len = expander
            .expand(sink_idx, MAX_PROBE_CALLEE_CLOSURE)
            .map(|c| c.len());
        by_part.entry(item_part[u]).or_default().push((
            closure_len.is_none(),
            closure_len.unwrap_or(usize::MAX),
            graph.op_count[u],
            graph.dist[u],
            sink_idx,
            slot,
        ));
    }
    let mut part_queues: Vec<(ProbeSinkKey, VecDeque<ProbeSinkEntry>)> =
        Vec::with_capacity(by_part.len());
    for mut list in by_part.into_values() {
        list.sort_unstable();
        let best = (list[0].0, list[0].1, list[0].2, list[0].3, list[0].4);
        part_queues.push((best, VecDeque::from(list)));
    }
    part_queues.sort_unstable_by_key(|(best, _)| *best);

    let mut selected_sinks = Vec::with_capacity(MAX_PROBE_CANDIDATES);
    loop {
        let mut any = false;
        for (_, pq) in &mut part_queues {
            if let Some(sink) = pq.pop_front() {
                selected_sinks.push(sink);
                any = true;
                if selected_sinks.len() >= MAX_PROBE_CANDIDATES {
                    break;
                }
            }
        }
        if !any || selected_sinks.len() >= MAX_PROBE_CANDIDATES {
            break;
        }
    }
    selected_sinks
}

fn commit_probe_sinks_and_callers(
    entries: &[(&JsName, &LinkItem)],
    reach_index: &FastStrMap<'_, u32>,
    graph: &StrProvBfsGraph,
    selected_sinks: Vec<ProbeSinkEntry>,
    expander: &mut ClosureExpander<'_>,
    commit: &mut ProbeCommitState,
) {
    let any_small = selected_sinks.iter().any(|s| !s.0);
    let sink_budget = if any_small {
        MAX_PROBE_SINK_BUDGET
    } else {
        MAX_PROBE_TOTAL_NAMES
    };

    let mut committed_small_sinks: Vec<(u32, Vec<u32>)> = Vec::new();
    for (no_small, _, _, _, sink_idx, slot) in selected_sinks {
        let chain = graph.root_chain(sink_idx);
        if !no_small {
            let Some(closure) = expander.expand(sink_idx, MAX_PROBE_CALLEE_CLOSURE) else {
                continue;
            };
            if commit.try_commit(&chain, &closure, sink_budget) {
                let mut callers = graph.callers_by_sink[slot].clone();
                callers.sort_unstable_by_key(|&c| {
                    (graph.op_count[c as usize], graph.dist[c as usize], c)
                });
                callers.dedup();
                callers.truncate(MAX_CALLERS_PER_SINK);
                if !callers.is_empty() {
                    committed_small_sinks.push((sink_idx, callers));
                }
            }
        } else {
            let _committed = commit.try_commit(&chain, &[], sink_budget);
        }
    }

    for round in 0..MAX_CALLERS_PER_SINK {
        for (_, callers) in &committed_small_sinks {
            let Some(&caller_idx) = callers.get(round) else {
                continue;
            };
            let chain = graph.root_chain(caller_idx);
            let committed_own = expander
                .expand(caller_idx, MAX_CALLER_OWN_CLOSURE)
                .is_some_and(|c| commit.try_commit(&chain, &c, MAX_PROBE_TOTAL_NAMES));
            if !committed_own && commit.try_commit(&chain, &[], MAX_PROBE_TOTAL_NAMES) {
                let (_, item) = entries[caller_idx as usize];
                let mut tiny: Vec<(usize, u16, u32, Vec<u32>)> = Vec::new();
                for dep in &item.refs {
                    let Some(&dep_idx) = reach_index.get(dep.as_str()) else {
                        continue;
                    };
                    let dep_u = dep_idx as usize;
                    if !graph.is_fn_body[dep_u] || commit.complete_in[dep_u] {
                        continue;
                    }
                    if let Some(c) = expander.expand(dep_idx, MAX_CALLER_TINY_CLOSURE) {
                        tiny.push((c.len(), graph.op_count[dep_u], dep_idx, c));
                    }
                }
                tiny.sort_unstable_by_key(|&(len, ops, idx, _)| (len, ops, idx));
                let mut added = 0usize;
                for (_, _, _, c) in tiny {
                    if added >= MAX_TINY_CALLEES_PER_CALLER {
                        break;
                    }
                    if commit.try_commit(&[], &c, MAX_PROBE_TOTAL_NAMES) {
                        added += 1;
                    }
                }
            }
        }
    }
}

pub(super) fn plan_thin_lto_strprov_probe(
    table: &BTreeMap<JsName, LinkItem>,
    entries: &[(&JsName, &LinkItem)],
    reach_index: &FastStrMap<'_, u32>,
    item_part: &[u32],
    core_and_alloc_ids: &BTreeSet<u64>,
    scan: &SummaryScan,
    extra_roots: &[String],
) -> Option<ThinLtoProbePlan> {
    let n = entries.len();
    if n == 0 || scan.str_prov_sink_candidates.is_empty() {
        return None;
    }

    let graph =
        build_strprov_bfs_graph(entries, reach_index, core_and_alloc_ids, scan, extra_roots)?;
    let mut expander = ClosureExpander {
        table,
        entries,
        reach_index,
        is_fn_body: &graph.is_fn_body,
        is_diverging: &graph.is_diverging,
        stamp: vec![0u32; n],
        stamp_gen: 0,
        bfs_q: VecDeque::new(),
    };

    let selected_sinks = select_diverse_probe_sinks(&graph, item_part, &mut expander);
    if selected_sinks.is_empty() {
        return None;
    }

    let mut commit = ProbeCommitState::new(n);
    commit_probe_sinks_and_callers(
        entries,
        reach_index,
        &graph,
        selected_sinks,
        &mut expander,
        &mut commit,
    );

    if scan.flags.any_type_id() {
        let mut tid_fns: Vec<(u16, u32, u32)> = entries
            .iter()
            .enumerate()
            .filter_map(|(idx, &(_, item))| {
                (graph.is_fn_body[idx]
                    && graph.dist[idx] != PROBE_UNREACHED
                    && valid_thin(item).is_some_and(|t| t.flags.contains(ThinFlags::HAS_TYPE_ID)))
                .then_some((graph.op_count[idx], graph.dist[idx], idx as u32))
            })
            .collect();
        tid_fns.sort_unstable();
        for (_, _, idx) in tid_fns.into_iter().take(MAX_PROBE_TYPE_ID_ANCHORS) {
            for r_idx in graph.root_chain(idx) {
                let u = r_idx as usize;
                if !commit.probe_in[u] {
                    commit.probe_in[u] = true;
                    commit.probe_list.push(r_idx);
                }
            }
        }
    }

    let mut probe_names: Vec<JsName> = commit
        .probe_list
        .into_iter()
        .map(|idx| entries[idx as usize].0.clone())
        .collect();
    if !scan.flags.hook_install_reachable() {
        for &(name, item) in entries {
            if is_panic_has_custom_hook(item) {
                probe_names.push(name.clone());
            }
        }
    }
    if scan.flags.any_type_id() {
        let zero_arg = partition::collect_zero_arg_callees(table, &probe_names);
        probe_names.extend(zero_arg);
    }
    probe_names.sort();
    probe_names.dedup();
    if probe_names.is_empty() || probe_names.len() > HARD_PROBE_CAP {
        return None;
    }

    let complete_candidates: BTreeSet<JsName> = commit
        .complete_list
        .into_iter()
        .map(|idx| entries[idx as usize].0.clone())
        .collect();
    Some(ThinLtoProbePlan {
        probe_names,
        complete_candidates,
    })
}
