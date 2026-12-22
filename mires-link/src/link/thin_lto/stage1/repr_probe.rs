//! Stage 1b per-partition representation facts (`EnumReprPlan` + `PodFlatPlan` + `SmiFields`)
//! probing, caching, and miss fallback.

use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::repr::{PreAbi, VerifiedFunc};
use mires_object::item::AllocatorProvider;
use mires_object::jir::hash::{Hash128, Hasher128};
use mires_object::object::{ItemKind, SectionId};
use mires_object::opts::DiscoverChunks;

use crate::diag::Sink;
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::summary::{ItemClass, ItemSummary, ThinFlags};
use crate::link::partition;
use crate::link::partition::cache::{exe_fingerprint, PartitionCache, ReprFactsKey};
use crate::opt::pass_config::PassConfig;
use crate::opts::Opts;
use crate::plan::enum_repr::partition_facts::{
    self, PartitionReprFacts, PARTITION_REPR_FACTS_SCHEMA,
};
use crate::plan::enum_repr::EnumReprPlan;
use crate::plan::pod_flat::PodFlatPlan;

use super::keys::{
    backing_object, hash_item_kind, hash_linkage, hash_opt_hash, hash_opt_type_id,
    hash_semantic_key, hash_str, hash_type_id, section_checksum,
};
use super::slices::is_offered_item;
use super::summary::{valid_physical, valid_thin};
use super::Stage1ProgramView;

// -------------------------------------------------------------------------------------------
// Cached & parallel `PartitionReprFacts` (`EnumReprPlan` + `PodFlatPlan` + `SmiFields`)
// -------------------------------------------------------------------------------------------

pub(super) struct ReprMissPartition {
    pub(super) part_idx: usize,
    pub(super) repr_key: ReprFactsKey,
    pub(super) cacheable: bool,
    pub(super) item_names: Vec<JsName>,
}

pub(super) struct PartitionReprProbe {
    pub(super) hits: Vec<Option<PartitionReprFacts>>,
    pub(super) miss_parts: Vec<ReprMissPartition>,
    pub(super) miss_decode_names: Vec<JsName>,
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
    hasher.write(b"mires.thin_lto.repr_facts.v1\0");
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
            let interns_hash =
                backing_object(&item.jir).and_then(|o| section_checksum(o, SectionId::Interns));
            hash_opt_hash(&mut hasher, interns_hash);
            if interns_hash.is_none() {
                all_bodies_pinned = false;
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
            hash_repr_dep_interface(&mut hasher, table, dep, opts, part_has_host);
            r_pos += 1;
        } else {
            let dep_name = ext_non_reach[nr_pos];
            hash_str(&mut hasher, dep_name.as_str());
            match table.get(dep_name) {
                Some(dep) => hash_repr_dep_interface(&mut hasher, table, dep, opts, part_has_host),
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

    let part_indices: Vec<usize> = (0..part_ids.len()).collect();
    let probe_one = |p_idx: usize| -> (ReprFactsKey, bool, bool, Option<PartitionReprFacts>) {
        let (repr_key, has_any_body, cacheable) = compute_repr_facts_key(
            view,
            p_idx as u32,
            repr_opts_digest,
            &extra_roots,
            any_non_offered_drop_glue,
        );
        let cached = if cacheable {
            cache
                .and_then(|c| c.read_repr_facts(repr_key))
                .and_then(|bytes| PartitionReprFacts::from_wire_bytes(&bytes))
        } else {
            None
        };
        (repr_key, has_any_body, cacheable, cached)
    };

    let probed: Vec<(ReprFactsKey, bool, bool, Option<PartitionReprFacts>)> =
        if part_indices.len() > 4 && crate::par::num_threads() > 1 {
            crate::par::map(&part_indices, |&p_idx| probe_one(p_idx))
        } else {
            part_indices.into_iter().map(probe_one).collect()
        };

    let mut hits: Vec<Option<PartitionReprFacts>> = Vec::with_capacity(part_ids.len());
    let mut miss_parts: Vec<ReprMissPartition> = Vec::new();
    let mut miss_decode_names: Vec<JsName> = Vec::new();

    for (p_idx, (repr_key, has_any_body, cacheable, cached)) in probed.into_iter().enumerate() {
        match cached {
            Some(facts) => hits.push(Some(facts)),
            None => {
                hits.push(None);
                let item_names: Vec<JsName> = part_items[p_idx]
                    .iter()
                    .map(|&idx| entries[idx as usize].0.clone())
                    .collect();
                if has_any_body {
                    for &idx in &part_items[p_idx] {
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
                });
            }
        }
    }

    PartitionReprProbe {
        hits,
        miss_parts,
        miss_decode_names,
    }
}

pub(super) fn solve_repr_plans_from_all_hits(
    probe: PartitionReprProbe,
    opts: &Opts,
) -> (EnumReprPlan, PodFlatPlan, Option<Vec<PartitionReprFacts>>) {
    let all_facts: Vec<PartitionReprFacts> = probe
        .hits
        .into_iter()
        .map(|slot| slot.expect("invariant: all repr partitions hit cache"))
        .collect();
    let fact_refs: Vec<&PartitionReprFacts> = all_facts.iter().collect();
    let (enum_repr, pod_flat) =
        partition_facts::solve_repr_plans_from_partition_facts(&fact_refs, &BTreeSet::new(), opts);
    (enum_repr, pod_flat, Some(all_facts))
}

pub(super) fn finish_repr_plans_with_misses(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    mut probe: PartitionReprProbe,
    opts: &Opts,
    cache: Option<&PartitionCache>,
) -> (EnumReprPlan, PodFlatPlan, Option<Vec<PartitionReprFacts>>) {
    if !probe.miss_decode_names.is_empty() {
        crate::profile::time("thin_lto.stage1_repr.decode", || {
            partition::decode_name_set(dcx, table, &probe.miss_decode_names, opts);
        });
    }

    // Fail closed if any miss body-bearing item failed to decode.
    let decode_failed = probe.miss_parts.iter().any(|miss| {
        miss.item_names.iter().any(|name| {
            table.get(name).is_some_and(|it| {
                it.jir.has_body() && (it.jir.body().is_none() || it.jir.interns().is_none())
            })
        })
    });
    if decode_failed {
        return (EnumReprPlan::default(), PodFlatPlan::default(), None);
    }

    let scanned: Vec<(usize, PartitionReprFacts)> =
        crate::profile::time("thin_lto.stage1_repr.scan", || {
            let offered_set: BTreeSet<&str> = reachable
                .iter()
                .filter_map(|name| {
                    let item = table.get(name)?;
                    is_offered_item(item, opts).then_some(name.as_str())
                })
                .collect();
            let items_by_id = partition_facts::build_items_by_id(table);
            let drop_glue_by_ty = partition_facts::build_drop_glue_by_ty(table);

            let mut miss_order: Vec<usize> = (0..probe.miss_parts.len()).collect();
            if miss_order.len() > 2 && crate::par::num_threads() > 1 {
                miss_order.sort_unstable_by_key(|&i| {
                    (std::cmp::Reverse(probe.miss_parts[i].item_names.len()), i)
                });
                crate::par::map(&miss_order, |&m_idx| {
                    let miss = &probe.miss_parts[m_idx];
                    let facts = partition_facts::scan_partition_repr_facts(
                        table,
                        &miss.item_names,
                        &offered_set,
                        &items_by_id,
                        &drop_glue_by_ty,
                        opts,
                    );
                    (m_idx, facts)
                })
            } else {
                miss_order
                    .into_iter()
                    .map(|m_idx| {
                        let miss = &probe.miss_parts[m_idx];
                        let facts = partition_facts::scan_partition_repr_facts(
                            table,
                            &miss.item_names,
                            &offered_set,
                            &items_by_id,
                            &drop_glue_by_ty,
                            opts,
                        );
                        (m_idx, facts)
                    })
                    .collect()
            }
        });

    let mut to_persist: Vec<(ReprFactsKey, usize)> = Vec::new();
    for (m_idx, facts) in scanned {
        let miss = &probe.miss_parts[m_idx];
        if miss.cacheable && cache.is_some() {
            to_persist.push((miss.repr_key, miss.part_idx));
        }
        probe.hits[miss.part_idx] = Some(facts);
    }

    let all_facts: Vec<PartitionReprFacts> = probe
        .hits
        .into_iter()
        .map(|slot| slot.expect("invariant: every partition has PartitionReprFacts"))
        .collect();

    if let Some(cache) = cache {
        if !to_persist.is_empty() {
            crate::profile::time("thin_lto.stage1_repr.write", || {
                if to_persist.len() > 2 && crate::par::num_threads() > 1 {
                    let _written = crate::par::map(&to_persist, |&(repr_key, part_idx)| {
                        let bytes = all_facts[part_idx].to_wire_bytes();
                        cache.write_repr_facts(repr_key, &bytes).is_ok()
                    });
                } else {
                    for &(repr_key, part_idx) in &to_persist {
                        let bytes = all_facts[part_idx].to_wire_bytes();
                        if cache.write_repr_facts(repr_key, &bytes).is_err() {
                            // Non-fatal cache write error; next link recomputes cleanly.
                        }
                    }
                }
            });
        }
    }

    let fact_refs: Vec<&PartitionReprFacts> = all_facts.iter().collect();
    let (enum_repr, pod_flat) =
        partition_facts::solve_repr_plans_from_partition_facts(&fact_refs, &BTreeSet::new(), opts);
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
            seen.insert(*name)
                && !specialized_items.contains(*name)
                && table
                    .get(*name)
                    .is_some_and(|it| it.jir.interns().is_some())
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
