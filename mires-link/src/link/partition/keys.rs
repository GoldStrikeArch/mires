//! Content keys, full partition keys, options digests, and zero-arg callee collection.

use std::collections::{BTreeMap, BTreeSet};

use mires_object::jir::hash::{Hash128, Hasher128};
use mires_object::jir::summary::{
    ItemSummary, PhysicalSummary, ThinFlags, PHYSICAL_SUMMARY_FORMAT,
};
use mires_object::object::{ItemKind, Object, SectionId};

use crate::analysis::heap::native_rc::NativeRcPlan;
use crate::analysis::heap::{HeapPlanExt, NonAdtElemKey, TrackedSet};
use crate::item::{JsName, LinkItem, LinkJir};
use crate::opt::pass_config::PassConfig;
use crate::opts::{EcmaTarget, Opts};

use super::cache::{exe_fingerprint, ContentKey, FullKey, StrProvProgramKey, StrProvWitnessKey};
use super::{is_core_or_alloc_item, is_offered_item, GlobalPlan, PartitionId};

/// Controls how per-item origin metadata enters cache keys.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum OriginHashMode {
    /// Omit origin metadata (external dependencies, `TypeId` zero-arg callees, repr/heap/strprov
    /// probes).
    Skip,
    /// Hash canonical per-item origin digests according to `opts` (or fail closed to S4 blob ref +
    /// `SectionId::Origins` when `ThinSummary` is absent).
    FromOpts { source_map: bool, minified: bool },
}

impl OriginHashMode {
    #[inline]
    pub(crate) fn from_opts(opts: &Opts) -> Self {
        Self::FromOpts {
            source_map: opts.source_map(),
            minified: opts.minify().is_enabled(),
        }
    }
}

fn section_checksum(object: &Object, section: SectionId) -> Option<Hash128> {
    let target_id = section as u16;
    object
        .sections
        .iter()
        .find(|entry| entry.id == target_id)
        .map(|entry| entry.checksum)
}

pub(crate) fn backing_object(jir: &LinkJir) -> Option<&Object> {
    match jir {
        LinkJir::Encoded { object, .. } | LinkJir::EvictedFn { object, .. } => {
            Some(object.as_ref())
        }
        LinkJir::Decoded {
            object: Some(object),
            ..
        } => Some(object.as_ref()),
        LinkJir::Synthesized
        | LinkJir::SummaryOnly { .. }
        | LinkJir::Decoded { object: None, .. } => None,
    }
}

fn hash_bytes(hasher: &mut Hasher128, bytes: &[u8]) {
    hasher.write(&(bytes.len() as u64).to_le_bytes());
    hasher.write(bytes);
}

pub(super) fn hash_str(hasher: &mut Hasher128, s: &str) {
    hash_bytes(hasher, s.as_bytes());
}

fn hash_opt_hash(hasher: &mut Hasher128, digest: Option<Hash128>) {
    match digest {
        Some(h) => {
            hasher.write(&[1]);
            hasher.write(&h.to_bytes());
        }
        None => hasher.write(&[0]),
    }
}

/// Deterministic digest of every [`Opts`], [`PassConfig`], and [`crate::env::LinkEnv`] codegen
/// knob setting that can affect partitioned lowering, optimization, AST rewriting, local
/// shortening, source maps, or JS printing.
pub(crate) fn opts_hash(opts: &Opts) -> Hash128 {
    opts_hash_with_env(opts, &crate::env::LinkEnv::capture())
}

/// Deterministic [`opts_hash`] parameterized by an explicit [`crate::env::LinkEnv`] snapshot.
pub(crate) fn opts_hash_with_env(opts: &Opts, env: &crate::env::LinkEnv) -> Hash128 {
    use mires_object::opts::DiscoverChunks;

    let mut hasher = Hasher128::new();
    hasher.write(b"mires.partition.opts.v9\0");
    let link_tuple = (
        opts.comments(),
        opts.source_map(),
        opts.minify(),
        opts.ecma_target(),
        opts.profile(),
        opts.boundary_checks(),
        opts.optimizer(),
        crate::link::thin_lto_enabled(opts),
        opts.use_fast_dev(),
        opts.runtime_mode(),
    );
    let link_bytes = postcard::to_allocvec(&link_tuple)
        .expect("postcard serialization of lowering opts is infallible");
    hash_bytes(&mut hasher, &link_bytes);
    let discover_tag: u8 = match opts.discover_chunks() {
        DiscoverChunks::Auto => 0,
        DiscoverChunks::On => 1,
        DiscoverChunks::Off => 2,
    };
    hasher.write(&[discover_tag]);
    let mut chunks: Vec<(&str, &str)> = opts
        .chunks()
        .iter()
        .map(|(name, entry)| (name.as_str(), entry.as_str()))
        .collect();
    chunks.sort_unstable();
    hasher.write(&(chunks.len() as u64).to_le_bytes());
    for (name, entry) in chunks {
        hash_bytes(&mut hasher, name.as_bytes());
        hash_bytes(&mut hasher, entry.as_bytes());
    }
    let mut roots: Vec<&str> = opts.roots().iter().map(String::as_str).collect();
    roots.sort_unstable();
    roots.dedup();
    hasher.write(&(roots.len() as u64).to_le_bytes());
    for root in roots {
        hash_bytes(&mut hasher, root.as_bytes());
    }
    PassConfig::from_opts(opts).hash_env_into(&mut hasher);
    env.hash_codegen_into(&mut hasher);
    hasher.finish()
}

/// Alias for [`opts_hash`] shared with `link/thin_lto`.
pub(crate) fn compute_opts_hash(opts: &Opts) -> Hash128 {
    opts_hash(opts)
}

fn valid_physical(summary: &ItemSummary) -> Option<&PhysicalSummary> {
    summary.physical().filter(|phys| {
        phys.format == PHYSICAL_SUMMARY_FORMAT
            && Some(phys.semantic_hash) == summary.semantic_hash()
    })
}

fn plain_fn_interface<'a>(
    dep: &'a LinkItem,
    core_and_alloc_ids: &BTreeSet<u64>,
) -> Option<(&'a ItemSummary, &'a PhysicalSummary)> {
    if dep.kind != ItemKind::Fn || dep.debug_path.contains("{{closure}}") {
        return None;
    }
    let is_stdlib = matches!(dep.crate_name.as_str(), "std" | "mires_std")
        || is_core_or_alloc_item(dep, core_and_alloc_ids);
    if is_stdlib {
        return None;
    }
    let summary = dep.jir.summary()?;
    if !summary.has_body() || !summary.abi().is_some_and(|abi| !abi.caller_location) {
        return None;
    }
    let phys = valid_physical(summary)?;
    Some((summary, phys))
}

fn hash_external_dep_for_baseline(
    hasher: &mut Hasher128,
    dep: &LinkItem,
    core_and_alloc_ids: &BTreeSet<u64>,
) {
    let kind_bytes =
        postcard::to_allocvec(&dep.kind).expect("ItemKind serialization is infallible");
    hash_bytes(hasher, &kind_bytes);
    hash_str(hasher, &dep.crate_name);
    let linkage_bytes =
        postcard::to_allocvec(&dep.linkage).expect("Linkage serialization is infallible");
    hash_bytes(hasher, &linkage_bytes);

    if let Some((summary, phys)) = plain_fn_interface(dep, core_and_alloc_ids) {
        // Baseline `dev` lowering performs zero inlining; callers observe only interface facts
        // (`key`, `abi`, `drop_glue_ty`, parameter/result `TypeId`s) for plain non-stdlib
        // functions, so body-only edits and CGU `Interns` churn need not invalidate callers in
        // other CGUs or downstream crates.
        hasher.write(&[1]);
        let key_bytes =
            postcard::to_allocvec(&summary.key).expect("SemanticKey serialization is infallible");
        hash_bytes(hasher, &key_bytes);
        hasher.write(&[1]);
        let abi_bytes = postcard::to_allocvec(&summary.abi())
            .expect("AbiSignature serialization is infallible");
        hash_bytes(hasher, &abi_bytes);
        match summary.thin().and_then(|thin| thin.drop_glue_ty()) {
            Some(ty) => {
                hasher.write(&[1]);
                hasher.write(&ty.0.to_le_bytes());
            }
            None => hasher.write(&[0]),
        }
        hasher.write(&phys.result.ty.0.to_le_bytes());
        hasher.write(&(phys.parameters.len() as u64).to_le_bytes());
        for param in &phys.parameters {
            hasher.write(&param.ty.0.to_le_bytes());
        }
        return;
    }

    hasher.write(&[2]);
    hash_item_summary_and_sections(hasher, dep, OriginHashMode::Skip, false);
    if dep.kind == ItemKind::Const || !dep.jir.has_body() {
        hash_str(hasher, &dep.js);
    }
}

/// Keep cache lookup independent of body decoding and intern table decompression.
pub(crate) fn compute_content_key(
    pid: &PartitionId,
    item_names: &[JsName],
    table: &BTreeMap<JsName, LinkItem>,
    opts: &Opts,
    opts_digest: Hash128,
    core_and_alloc_ids: &BTreeSet<u64>,
) -> ContentKey {
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.partition.content.v3\0");
    hasher.write(&exe_fingerprint().to_bytes());
    hasher.write(&opts_digest.to_bytes());
    hash_str(&mut hasher, &pid.crate_name);
    hasher.write(&pid.bucket.to_le_bytes());

    let own_set: BTreeSet<&JsName> = item_names.iter().collect();
    let mut ext_deps: BTreeSet<&JsName> = BTreeSet::new();

    hasher.write(&(item_names.len() as u64).to_le_bytes());
    for name in item_names {
        let Some(item) = table.get(name) else {
            continue;
        };
        hash_str(&mut hasher, name.as_str());
        let kind_bytes =
            postcard::to_allocvec(&item.kind).expect("ItemKind serialization is infallible");
        hash_bytes(&mut hasher, &kind_bytes);
        hash_str(&mut hasher, &item.crate_name);
        hash_str(&mut hasher, &item.debug_path);
        let linkage_bytes =
            postcard::to_allocvec(&item.linkage).expect("Linkage serialization is infallible");
        hash_bytes(&mut hasher, &linkage_bytes);

        hasher.write(&(item.refs.len() as u64).to_le_bytes());
        for r in &item.refs {
            hash_str(&mut hasher, r.as_str());
            if !own_set.contains(r) && table.contains_key(r) {
                ext_deps.insert(r);
            }
        }

        let offered = is_offered_item(item, opts);
        hasher.write(&[u8::from(offered)]);
        hash_item_summary_and_sections(&mut hasher, item, OriginHashMode::from_opts(opts), true);
        if !offered {
            hash_str(&mut hasher, &item.js);
        }
    }

    hasher.write(&(ext_deps.len() as u64).to_le_bytes());
    for dep_name in ext_deps {
        let Some(dep) = table.get(dep_name) else {
            continue;
        };
        hash_str(&mut hasher, dep_name.as_str());
        hash_external_dep_for_baseline(&mut hasher, dep, core_and_alloc_ids);
    }

    ContentKey::from_hash(hasher.finish())
}

/// Hashes per-item type-closure and origin digests from `ThinSummary` when available (avoiding
/// CGU-wide `SectionId::Interns` / `SectionId::Origins` / `origin_blob()` S4 offset churn), and
/// fails closed to CGU section checksums + `origin_blob()` when `ThinSummary` is missing or lacks
/// canonical hashes.
pub(crate) fn hash_item_types_and_origins(
    hasher: &mut Hasher128,
    item: &LinkItem,
    origin_mode: OriginHashMode,
) {
    if let Some(thin) = item
        .jir
        .summary()
        .and_then(ItemSummary::thin)
        .filter(|thin| thin.has_canonical_hashes())
    {
        hasher.write(&[1]);
        hasher.write(&thin.types_hash.to_bytes());
        match origin_mode {
            OriginHashMode::Skip => hasher.write(&[0]),
            OriginHashMode::FromOpts {
                source_map,
                minified,
            } => {
                if source_map {
                    hasher.write(&[1]);
                    hasher.write(&thin.origin_full_hash.to_bytes());
                } else if !minified {
                    hasher.write(&[2]);
                    hasher.write(&thin.origin_locals_hash.to_bytes());
                    if thin.flags.contains(ThinFlags::MAY_READ_ORIGIN_SPANS) {
                        hasher.write(&[1]);
                        hasher.write(&thin.origin_full_hash.to_bytes());
                    } else {
                        hasher.write(&[0]);
                    }
                } else if thin.flags.contains(ThinFlags::MAY_READ_ORIGIN_SPANS) {
                    hasher.write(&[3]);
                    hasher.write(&thin.origin_full_hash.to_bytes());
                } else {
                    hasher.write(&[0]);
                }
            }
        }
        return;
    }

    // Fail closed when `ThinSummary` is missing, stale, or lacks canonical hashes.
    hasher.write(&[0]);
    let obj = backing_object(&item.jir);
    hash_opt_hash(
        hasher,
        obj.and_then(|o| section_checksum(o, SectionId::Interns)),
    );
    if matches!(origin_mode, OriginHashMode::FromOpts { .. }) {
        let origin_bytes =
            postcard::to_allocvec(&item.jir.summary().and_then(ItemSummary::origin_blob))
                .expect("BlobRef serialization is infallible");
        hash_bytes(hasher, &origin_bytes);
        hash_opt_hash(
            hasher,
            obj.and_then(|o| section_checksum(o, SectionId::Origins)),
        );
    }
}

pub(crate) fn hash_item_summary_and_sections(
    hasher: &mut Hasher128,
    item: &LinkItem,
    origin_mode: OriginHashMode,
    include_decline: bool,
) {
    match item.jir.summary() {
        Some(summary) => {
            hasher.write(&[1]);
            let key_bytes = postcard::to_allocvec(&summary.key)
                .expect("SemanticKey serialization is infallible");
            hash_bytes(hasher, &key_bytes);
            hash_opt_hash(hasher, summary.semantic_hash());
            let abi_bytes = postcard::to_allocvec(&summary.abi())
                .expect("AbiSignature serialization is infallible");
            hash_bytes(hasher, &abi_bytes);
            hasher.write(&summary.class().0.to_le_bytes());
            if include_decline {
                let decline_bytes = postcard::to_allocvec(&summary.decline())
                    .expect("Decline serialization is infallible");
                hash_bytes(hasher, &decline_bytes);
            }
        }
        None => hasher.write(&[0]),
    }
    hash_item_types_and_origins(hasher, item, origin_mode);
}

fn hash_non_adt_elem_key(hasher: &mut Hasher128, elem: NonAdtElemKey) {
    match elem {
        NonAdtElemKey::Adt(def) => {
            hasher.write(&[0]);
            hasher.write(&def.crate_id.to_le_bytes());
            hasher.write(&def.local_hash.to_le_bytes());
        }
        NonAdtElemKey::Int(signed, width) => {
            hasher.write(&[1, u8::from(signed), width.bytes()]);
        }
        NonAdtElemKey::Float(width) => {
            hasher.write(&[2, width.bytes()]);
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
        NonAdtElemKey::Tuple(arity) => {
            hasher.write(&[10]);
            hasher.write(&(arity as u64).to_le_bytes());
        }
        NonAdtElemKey::Closure(def) => {
            hasher.write(&[11]);
            hasher.write(&def.crate_id.to_le_bytes());
            hasher.write(&def.local_hash.to_le_bytes());
        }
        NonAdtElemKey::Coroutine(def) => {
            hasher.write(&[12]);
            hasher.write(&def.crate_id.to_le_bytes());
            hasher.write(&def.local_hash.to_le_bytes());
        }
        NonAdtElemKey::CoroutineClosure(def) => {
            hasher.write(&[13]);
            hasher.write(&def.crate_id.to_le_bytes());
            hasher.write(&def.local_hash.to_le_bytes());
        }
        NonAdtElemKey::Other => hasher.write(&[14]),
    }
}

fn hash_heap_plan_ext(hasher: &mut Hasher128, ext: Option<&HeapPlanExt>) {
    match ext {
        None => hasher.write(&[0]),
        Some(HeapPlanExt {
            vec_internally_accessed,
            vec_from_raw_disqualified,
            rc_retyped,
            boxed_array_elems,
            isolated_raw_alloc_needs_byte_slice_ref,
            ptr_world,
            native_rc:
                NativeRcPlan {
                    raw_map_handles,
                    count_observed_handles,
                    disqualified_pointees,
                },
            intrusive_native_rc_types,
            intrusive_native_rc_pointees,
            noop_drop_dyn_principals,
            noop_drop_dyn_tys,
        }) => {
            hasher.write(&[1, u8::from(*isolated_raw_alloc_needs_byte_slice_ref)]);
            for ts in [
                vec_internally_accessed,
                vec_from_raw_disqualified,
                rc_retyped,
                raw_map_handles,
                count_observed_handles,
                disqualified_pointees,
            ] {
                match ts {
                    TrackedSet::All => hasher.write(&[1]),
                    TrackedSet::Exact(set) => {
                        hasher.write(&[0]);
                        hasher.write(&(set.len() as u64).to_le_bytes());
                        for &ty in set {
                            hasher.write(&ty.0.to_le_bytes());
                        }
                    }
                }
            }
            for set in [
                intrusive_native_rc_types,
                intrusive_native_rc_pointees,
                noop_drop_dyn_tys,
            ] {
                hasher.write(&(set.len() as u64).to_le_bytes());
                for &ty in set {
                    hasher.write(&ty.0.to_le_bytes());
                }
            }
            hasher.write(&(noop_drop_dyn_principals.len() as u64).to_le_bytes());
            for def in noop_drop_dyn_principals {
                hasher.write(&def.crate_id.to_le_bytes());
                hasher.write(&def.local_hash.to_le_bytes());
            }
            match boxed_array_elems {
                TrackedSet::All => hasher.write(&[1]),
                TrackedSet::Exact(set) => {
                    hasher.write(&[0]);
                    hasher.write(&(set.len() as u64).to_le_bytes());
                    for &elem in set {
                        hash_non_adt_elem_key(hasher, elem);
                    }
                }
            }
            match ptr_world {
                None => hasher.write(&[0]),
                Some(pw) => {
                    hasher.write(&[1]);
                    hasher.write(
                        &crate::link::compile::fn_cache::compute_ptr_world_plan_digest(pw)
                            .to_bytes(),
                    );
                }
            }
        }
    }
}

/// Computes a partition's final `full_key` combining its `content_key`, the active [`GlobalPlan`],
/// and any optional `TypeId`-folding epoch.
pub(crate) fn compute_full_key(
    content_key: ContentKey,
    plan: &GlobalPlan,
    type_id_epoch: Option<Hash128>,
) -> FullKey {
    let mut hasher = Hasher128::new();
    match plan {
        GlobalPlan::Baseline(bp) => {
            hasher.write(b"mires.partition.full.baseline.v2\0");
            hasher.write(&content_key.to_bytes());
            hasher.write(&[
                u8::from(bp.fat_str),
                u8::from(bp.track_panic_unwind),
                u8::from(bp.bstr_bytes_enabled),
                match bp.ecma_target {
                    EcmaTarget::Es2018 => 0,
                    EcmaTarget::Es2020 => 1,
                    EcmaTarget::Latest => 2,
                },
            ]);
            match &bp.bigint_prefix {
                Some(prefix) => {
                    hasher.write(&[1]);
                    hash_str(&mut hasher, prefix);
                }
                None => hasher.write(&[0]),
            }
            hash_opt_hash(&mut hasher, type_id_epoch);
        }
        GlobalPlan::ThinLto(tp) => {
            hasher.write(b"mires.partition.full.thin_lto.v2\0");
            hasher.write(&content_key.to_bytes());
            let bv_tag = match tp.byte_views {
                crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar => 0u8,
                crate::analysis::byte_views::ByteViewPlan::DirectInline => 1u8,
                crate::analysis::byte_views::ByteViewPlan::RawByteDerefs => 2u8,
                crate::analysis::byte_views::ByteViewPlan::RawByteInitialized => 3u8,
            };
            hasher.write(&[
                u8::from(tp.fat_str()),
                u8::from(tp.track_panic_unwind()),
                bv_tag,
            ]);
            let heap_obs = tp.heap.cache_observable();
            heap_obs.hash_into(&mut hasher);
            hash_heap_plan_ext(&mut hasher, heap_obs.ext);
            hash_opt_hash(&mut hasher, type_id_epoch);
        }
    }
    FullKey::from_hash(hasher.finish())
}

pub(super) fn compute_program_strprov_key(
    partition_keys: &[(PartitionId, ContentKey)],
    opts: &Opts,
) -> StrProvProgramKey {
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.partition.strprov.v3\0");
    hasher.write(&exe_fingerprint().to_bytes());
    let mut roots: Vec<&str> = opts.roots().iter().map(String::as_str).collect();
    roots.sort_unstable();
    hasher.write(&(roots.len() as u64).to_le_bytes());
    for root in roots {
        hash_str(&mut hasher, root);
    }
    hasher.write(&(partition_keys.len() as u64).to_le_bytes());
    for (pid, content_key) in partition_keys {
        hash_str(&mut hasher, &pid.crate_name);
        hasher.write(&pid.bucket.to_le_bytes());
        hasher.write(&content_key.to_bytes());
    }
    StrProvProgramKey::from_hash(hasher.finish())
}

pub(super) fn compute_strprov_witness_context_key(
    opts_digest: Hash128,
    opts: &Opts,
    core_and_alloc_ids: &BTreeSet<u64>,
    has_type_id: bool,
) -> StrProvWitnessKey {
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.partition.strprov.witness_ctx.v1\0");
    hasher.write(&exe_fingerprint().to_bytes());
    hasher.write(&opts_digest.to_bytes());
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
    hasher.write(&[u8::from(has_type_id)]);
    StrProvWitnessKey::from_hash(hasher.finish())
}

/// Collects reachable zero-argument callee functions up to 6 hops from `seeds` solely from S2
/// `item.refs` and `ItemSummary::abi` metadata (zero body decoding), matching
/// `opt::type_id_fold::MAX_WHOLE_PROGRAM_ROUNDS`.
pub(crate) fn collect_zero_arg_callees(
    table: &BTreeMap<JsName, LinkItem>,
    seeds: &[JsName],
) -> Vec<JsName> {
    let mut frontier: Vec<JsName> = seeds.to_vec();
    let mut visited: BTreeSet<JsName> = seeds.iter().cloned().collect();
    let mut zero_arg: BTreeSet<JsName> = BTreeSet::new();
    for _ in 0..6 {
        let mut next_frontier = Vec::new();
        for name in frontier {
            let Some(item) = table.get(&name) else {
                continue;
            };
            for dep in &item.refs {
                if !visited.insert(dep.clone()) {
                    continue;
                }
                let Some(dep_item) = table.get(dep) else {
                    continue;
                };
                if dep_item.kind == ItemKind::Fn
                    && dep_item
                        .jir
                        .summary()
                        .is_some_and(|s| s.has_body() && s.abi().is_some_and(|a| a.parameters == 0))
                {
                    zero_arg.insert(dep.clone());
                    next_frontier.push(dep.clone());
                }
            }
        }
        if next_frontier.is_empty() {
            break;
        }
        frontier = next_frontier;
    }
    zero_arg.into_iter().collect()
}

pub(super) fn build_zero_arg_fn_index(table: &BTreeMap<JsName, LinkItem>) -> BTreeSet<&JsName> {
    table
        .iter()
        .filter_map(|(name, item)| {
            (item.kind == ItemKind::Fn
                && item
                    .jir
                    .summary()
                    .is_some_and(|s| s.has_body() && s.abi().is_some_and(|a| a.parameters == 0)))
            .then_some(name)
        })
        .collect()
}

pub(super) fn collect_zero_arg_callees_with_index<'a>(
    table: &'a BTreeMap<JsName, LinkItem>,
    seeds: &[JsName],
    zero_arg_fns: &BTreeSet<&'a JsName>,
) -> Vec<&'a JsName> {
    let mut frontier: Vec<&'a JsName> = seeds
        .iter()
        .filter_map(|name| table.get_key_value(name).map(|(k, _)| k))
        .collect();
    let mut visited: BTreeSet<&'a JsName> = frontier.iter().copied().collect();
    let mut zero_arg: BTreeSet<&'a JsName> = BTreeSet::new();
    for _ in 0..6 {
        let mut next_frontier: Vec<&'a JsName> = Vec::new();
        for name in frontier {
            let Some(item) = table.get(name) else {
                continue;
            };
            for dep in &item.refs {
                let Some(&dep_key) = zero_arg_fns.get(dep) else {
                    continue;
                };
                if visited.insert(dep_key) {
                    zero_arg.insert(dep_key);
                    next_frontier.push(dep_key);
                }
            }
        }
        if next_frontier.is_empty() {
            break;
        }
        frontier = next_frontier;
    }
    zero_arg.into_iter().collect()
}
