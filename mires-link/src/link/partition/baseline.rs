//! Partitioned-baseline (unoptimized dev-cache) 3-stage pipeline built on [`super::lane::PartitionLane`].

use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};
use std::path::Path;
use std::sync::Arc;

use mires_jir_ssa::repr::{PreAbi, VerifiedFunc};
use mires_object::index_vec::IndexVec;
use mires_object::jir::hash::{Hash128, Hasher128};
use mires_object::jir::semantic::{Body, BodySemantic};
use mires_object::jir::summary::{ItemClass, ItemSummary, ThinFlags};
use mires_object::object::ItemKind;

use crate::analysis::str_provenance::{self, StrProvenanceMode};
use crate::diag::Sink;
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::lower::bigint::BigIntNames;
use crate::opts::Opts;

use super::cache::{
    CachedItem, CachedPartition, CachedSynthesizedItem, ContentKey, FullKey, ItemLexFacts,
    PartitionCache, PartitionMeta, ProgramStrProvHint, StrProvProgramKey, StrProvWitnessKey,
    PARTITION_CACHE_SCHEMA,
};
use super::decode::{
    decode_all_reachable_bodies, decode_for_miss_batch, decode_name_set,
    ensure_core_and_location_decoded,
};
use super::keys::{
    build_zero_arg_fn_index, collect_zero_arg_callees, collect_zero_arg_callees_with_index,
    compute_content_key, compute_full_key, compute_opts_hash, compute_program_strprov_key,
    compute_strprov_witness_context_key, hash_item_summary_and_sections, hash_str, OriginHashMode,
};
use super::lane::{
    collect_extra_hit_misses, install_global_bigints_on_all_hit, install_needed_i64_pair_helpers,
    lookup_cached_partitions, splice_hit_partitions, HitLiveTracker, PartitionLane,
};
use super::meta::{compute_item_meta_facts, func_has_local_str_prov_op};
use super::probe;
use super::{
    discover_core_and_alloc_crate_ids, is_core_or_alloc_item, is_offered_item, partition_id_for,
    partition_items, BaselineItemOutcome, BaselineLowerer, BaselinePlan, BaselineRunResult,
    CguPartitionMap, GlobalPlan, GlobalPlanSlice, MissBatchInput, MissBatchOutput, PartIdx,
    PartitionId, MAX_WITNESS_PARTITIONS,
};

/// Inputs to [`run_baseline_with_cgu`].
pub(crate) struct BaselineRunInput<'a> {
    pub(crate) dcx: &'a Sink,
    pub(crate) reachable: &'a [JsName],
    pub(crate) opts: &'a Opts,
    pub(crate) cache_dir: &'a Path,
    pub(crate) cgu_map: &'a CguPartitionMap,
    pub(crate) caches: Option<&'a crate::daemon::LinkCaches>,
}

/// Entry point for [`GlobalPlan::Baseline`] partitioned caching using CGU-aligned partitioning.
pub(crate) fn run_baseline_with_cgu(
    table: &mut BTreeMap<JsName, LinkItem>,
    input: BaselineRunInput<'_>,
    runner: &dyn BaselineLowerer,
) -> BaselineRunResult {
    let _total_scope = crate::profile::scope("partition.total");
    PartitionedSession::new_with_mem_cache(
        input.dcx,
        table,
        input.reachable,
        input.opts,
        input.cache_dir,
        input.cgu_map,
        input.caches.map(crate::daemon::LinkCaches::partitions_arc),
    )
    .plan_stage1(runner)
    .execute_stage2(runner)
    .splice_stage3()
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PartitionTypeIdEpoch {
    /// Exact per-partition S2 zero-arg callee dependency epoch already finalized in Stage 1.
    Exact(Option<Hash128>),
    /// Fallback for synthetic inputs missing `ThinSummary` or `AbiSignature`: Stage 2 recomputes
    /// the legacy meta-based global epoch once cache-miss metas are known.
    LegacyGlobal,
}

pub(super) struct PartitionRecord {
    pub(super) slice: GlobalPlanSlice,
    offered_items: Vec<JsName>,
    pub(super) meta: Option<PartitionMeta>,
    /// `Some(b)` when every reachable item carries a valid `ThinSummary`, giving an exact
    /// S2-level `HAS_TYPE_ID` predicate without needing `PartitionMeta`. `None` falls back to
    /// `PartitionMeta::uses_type_id`.
    thin_uses_type_id: Option<bool>,
    type_id_epoch: PartitionTypeIdEpoch,
    /// Exact S2 transitive drop-glue TCO dependency epoch (`1..=MAX_DROP_WRAPPER_HOPS` wrapper
    /// drop glues, their direct callees, and `has_custom_allocator`) for any partition containing
    /// a drop-glue item. `None` for partitions containing no drop glues.
    drop_glue_epoch: Option<Hash128>,
}

pub(super) struct PartitionedSession<'a> {
    dcx: &'a Sink,
    table: &'a mut BTreeMap<JsName, LinkItem>,
    reachable: Vec<JsName>,
    opts: &'a Opts,
    cache: PartitionCache,
}

pub(super) struct Stage1Planned<'a> {
    dcx: &'a Sink,
    table: &'a mut BTreeMap<JsName, LinkItem>,
    reachable: Vec<JsName>,
    opts: &'a Opts,
    cache: PartitionCache,
    pub(super) plan: BaselinePlan,
    bigint_names: Option<BigIntNames>,
    pub(super) partitions: IndexVec<PartIdx, PartitionRecord>,
    pre_built_funcs: Option<BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>>,
    pub(super) need_type_id_fold: bool,
}

pub(super) struct Stage2Executed<'a> {
    dcx: &'a Sink,
    table: &'a mut BTreeMap<JsName, LinkItem>,
    reachable: Vec<JsName>,
    opts: &'a Opts,
    pub(super) plan: BaselinePlan,
    bigint_names: Option<BigIntNames>,
    all_bigints: BTreeSet<String>,
    outcomes: BTreeMap<JsName, BaselineItemOutcome>,
    lex_facts: BTreeMap<JsName, ItemLexFacts>,
    root_item_ids: BTreeMap<JsName, crate::jir::ItemId>,
    added_items: bool,
    had_misses: bool,
}

impl<'a> PartitionedSession<'a> {
    #[cfg(test)]
    pub(super) fn new(
        dcx: &'a Sink,
        table: &'a mut BTreeMap<JsName, LinkItem>,
        reachable: &[JsName],
        opts: &'a Opts,
        cache_dir: &Path,
        cgu_map: &'a CguPartitionMap,
    ) -> Self {
        Self::new_with_mem_cache(dcx, table, reachable, opts, cache_dir, cgu_map, None)
    }

    fn new_with_mem_cache(
        dcx: &'a Sink,
        table: &'a mut BTreeMap<JsName, LinkItem>,
        reachable: &[JsName],
        opts: &'a Opts,
        cache_dir: &Path,
        _cgu_map: &'a CguPartitionMap,
        mem_cache: Option<Arc<crate::daemon::PartitionMemCache>>,
    ) -> Self {
        Self {
            dcx,
            table,
            reachable: reachable.to_vec(),
            opts,
            cache: PartitionCache::with_mem_cache(cache_dir.to_path_buf(), mem_cache),
        }
    }

    /// Stage 1: partition reachable items, compute `content_key`s from S2 summaries, check exact
    /// hints and monotonic `fat_str = true` witnesses, run small cold probe if needed, and
    /// determine [`BaselinePlan`] plus per-partition `full_key`s.
    pub(super) fn plan_stage1(mut self, runner: &dyn BaselineLowerer) -> Stage1Planned<'a> {
        let _scope = crate::profile::scope("partition.stage1");
        let opts_digest = compute_opts_hash(self.opts);
        let bigint_names = if !self.opts.ecma_target().supports_bigint_literals() {
            BigIntNames::allocate(self.table, &[])
        } else {
            None
        };
        let bigint_prefix = bigint_names.as_ref().map(BigIntNames::ok);
        let bstr_bytes_enabled = true;

        let core_and_alloc_ids = discover_core_and_alloc_crate_ids(self.table);
        let mut raw_partitions: IndexVec<PartIdx, (PartitionId, Vec<JsName>)> =
            partition_items(self.table, &self.reachable)
                .into_iter()
                .collect();
        let mut content_keys: IndexVec<PartIdx, ContentKey> =
            crate::profile::time("partition.keys", || {
                let table: &BTreeMap<JsName, LinkItem> = self.table;
                let opts = self.opts;
                let core_and_alloc_ids = &core_and_alloc_ids;
                IndexVec::from(crate::par::map(
                    raw_partitions.as_slice(),
                    |(pid, names)| {
                        compute_content_key(
                            pid,
                            names,
                            table,
                            opts,
                            opts_digest,
                            core_and_alloc_ids,
                        )
                    },
                ))
            });

        let mut thin_scan =
            scan_stage1_thin_summaries(self.table, &self.reachable, core_and_alloc_ids, true);
        let resolved = resolve_stage1_str_prov_and_panic(
            &mut self,
            &mut raw_partitions,
            &mut content_keys,
            &mut thin_scan,
            opts_digest,
            runner,
        );

        let baseline_plan = BaselinePlan {
            fat_str: resolved.fat_str,
            track_panic_unwind: resolved.track_panic_unwind,
            ecma_target: self.opts.ecma_target(),
            bigint_prefix,
            bstr_bytes_enabled,
        };
        let (partitions, need_type_id_fold) = build_stage1_partition_records(
            self.table,
            self.opts,
            &baseline_plan,
            &thin_scan,
            raw_partitions,
            content_keys,
            resolved.metas,
        );

        Stage1Planned {
            dcx: self.dcx,
            table: self.table,
            reachable: self.reachable,
            opts: self.opts,
            cache: self.cache,
            plan: baseline_plan,
            bigint_names,
            partitions,
            pre_built_funcs: resolved.pre_built_funcs,
            need_type_id_fold,
        }
    }
}

struct Stage1Resolved {
    fat_str: bool,
    track_panic_unwind: bool,
    metas: IndexVec<PartIdx, Option<PartitionMeta>>,
    pre_built_funcs: Option<BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>>,
}

fn resolve_stage1_str_prov_and_panic(
    session: &mut PartitionedSession<'_>,
    raw_partitions: &mut IndexVec<PartIdx, (PartitionId, Vec<JsName>)>,
    content_keys: &mut IndexVec<PartIdx, ContentKey>,
    thin_scan: &mut Stage1ThinScan,
    opts_digest: Hash128,
    runner: &dyn BaselineLowerer,
) -> Stage1Resolved {
    let str_prov_mode = str_provenance::env_mode();
    let prog_key = compute_program_strprov_key(
        &raw_partitions
            .iter()
            .zip(content_keys.iter())
            .map(|((pid, _), &k)| (pid.clone(), k))
            .collect::<Vec<_>>(),
        session.opts,
    );
    let hint_fat_str = (str_prov_mode == StrProvenanceMode::Auto)
        .then(|| session.cache.read_strprov_hint(prog_key))
        .flatten()
        .map(|h| h.fat_str);

    let part_key_map: BTreeMap<(&str, u32), ContentKey> = raw_partitions
        .iter()
        .zip(content_keys.iter())
        .map(|((pid, _), &k)| ((pid.crate_name.as_str(), pid.bucket), k))
        .collect();

    let s2_witness_matched = str_prov_mode == StrProvenanceMode::Auto
        && hint_fat_str.is_none()
        && thin_scan.all_valid_thin()
        && thin_scan.any_non_std_str_prov_sink()
        && (!thin_scan.any_type_id() || thin_scan.all_have_abi())
        && {
            let ctx_key = compute_strprov_witness_context_key(
                opts_digest,
                session.opts,
                &thin_scan.core_and_alloc_ids,
                thin_scan.any_type_id(),
            );
            match_strprov_witness(&session.cache, ctx_key, &part_key_map)
        };

    let mut s2_fast_fat_str: Option<bool> = match str_prov_mode {
        StrProvenanceMode::Fat => Some(true),
        StrProvenanceMode::Off => Some(false),
        StrProvenanceMode::Auto => {
            if thin_scan.all_valid_thin() && !thin_scan.any_non_std_str_prov_sink() {
                Some(false)
            } else if let Some(fat) = hint_fat_str {
                Some(fat)
            } else if s2_witness_matched {
                Some(true)
            } else {
                None
            }
        }
    };

    // Cold/invalidated fast probe: try proving `fat_str = true` from a small subset of
    // `HAS_STR_PROV_SINK` candidates + shortest root paths + small complete-closure callees
    // BEFORE reading/probing per-partition `.meta` sidecars or falling back to whole-program
    // SSA construction (`stage1_full`).
    let mut resolved_by_probe = false;
    if s2_fast_fat_str.is_none()
        && str_prov_mode == StrProvenanceMode::Auto
        && thin_scan.all_valid_thin()
        && thin_scan.all_have_abi()
        && !thin_scan.sink_candidates.is_empty()
        && try_stage1_fat_str_probe(
            session,
            thin_scan,
            &part_key_map,
            opts_digest,
            prog_key,
            runner,
        )
    {
        s2_fast_fat_str = Some(true);
        resolved_by_probe = true;
    }

    // When S2 summaries + ABI metadata already resolve every Stage 1 fact (including exact
    // per-partition `type_id_epoch`), skip reading/probing per-partition `.meta` sidecars.
    let s2_resolves_all =
        thin_scan.all_valid_thin() && thin_scan.all_have_abi() && s2_fast_fat_str.is_some();

    let mut metas = if s2_resolves_all {
        IndexVec::from_elem(None, raw_partitions.len())
    } else {
        load_partition_metas(
            &session.cache,
            raw_partitions,
            content_keys,
            session.table,
            session.opts,
        )
    };

    // On incremental warm edits without complete S2 resolution, probe ONLY the edited
    // partitions' metadata when at least one *offered* partition already has a cached `.meta`
    // sidecar (never on cold builds where only trivially-empty non-offered partitions are `Some`).
    let thin_resolves_meta = thin_scan.all_valid_thin()
        && thin_scan.all_have_abi()
        && (str_prov_mode != StrProvenanceMode::Auto || !thin_scan.any_non_std_str_prov_sink());
    let any_cached_offered_meta = !s2_resolves_all
        && !thin_resolves_meta
        && raw_partitions
            .iter()
            .zip(metas.iter())
            .any(|((_, names), m)| {
                m.is_some()
                    && names.iter().any(|name| {
                        session
                            .table
                            .get(name)
                            .is_some_and(|item| is_offered_item(item, session.opts))
                    })
            });
    if any_cached_offered_meta && metas.iter().any(Option::is_none) {
        probe_missing_metas_incremental(session, raw_partitions, content_keys, &mut metas, runner);
    }

    let all_have_meta = !s2_resolves_all && metas.iter().all(Option::is_some);
    let any_meta_sink = metas
        .iter()
        .any(|m| m.is_some_and(|meta| meta.has_non_std_str_prov_sink));
    let any_meta_direct_demand = metas
        .iter()
        .any(|m| m.is_some_and(|meta| meta.direct_str_prov_demand));
    let any_meta_type_id = metas
        .iter()
        .any(|m| m.is_some_and(|meta| meta.uses_type_id));

    let meta_witness_matched = s2_fast_fat_str.is_none()
        && str_prov_mode == StrProvenanceMode::Auto
        && !thin_scan.all_valid_thin()
        && all_have_meta
        && any_meta_sink
        && (!any_meta_type_id || thin_scan.all_have_abi())
        && {
            let ctx_key = compute_strprov_witness_context_key(
                opts_digest,
                session.opts,
                &thin_scan.core_and_alloc_ids,
                any_meta_type_id,
            );
            match_strprov_witness(&session.cache, ctx_key, &part_key_map)
        };

    let fast_fat_str = s2_fast_fat_str.or_else(|| {
        if str_prov_mode != StrProvenanceMode::Auto {
            return None;
        }
        if all_have_meta && !any_meta_sink {
            Some(false)
        } else if any_meta_direct_demand || meta_witness_matched {
            Some(true)
        } else {
            None
        }
    });
    drop(part_key_map);

    if let Some(fat_str) = fast_fat_str {
        if str_prov_mode == StrProvenanceMode::Auto
            && hint_fat_str.is_none()
            && !resolved_by_probe
            && ((thin_scan.all_valid_thin() && !thin_scan.any_non_std_str_prov_sink())
                || (all_have_meta && !any_meta_sink))
        {
            write_strprov_hint_best_effort(&session.cache, prog_key, false);
        }
        let track_panic_unwind = if thin_scan.all_valid_thin() {
            thin_scan.any_panic_error()
        } else {
            resolve_track_panic_unwind_fast(session, raw_partitions, &metas, runner)
        };
        Stage1Resolved {
            fat_str,
            track_panic_unwind,
            metas,
            pre_built_funcs: None,
        }
    } else {
        let prev_len = session.reachable.len();
        let full_outcome = run_stage1_full_analysis(
            session,
            raw_partitions,
            content_keys,
            &thin_scan.core_and_alloc_ids,
            opts_digest,
            str_prov_mode,
            runner,
        );
        if session.reachable.len() != prev_len {
            let core_and_alloc_ids = std::mem::take(&mut thin_scan.core_and_alloc_ids);
            *thin_scan = scan_stage1_thin_summaries(
                session.table,
                &session.reachable,
                core_and_alloc_ids,
                false,
            );
        }
        Stage1Resolved {
            fat_str: full_outcome.fat_str,
            track_panic_unwind: full_outcome.track_panic_unwind,
            metas: full_outcome.metas,
            pre_built_funcs: Some(full_outcome.funcs),
        }
    }
}

/// Bitset of whole-program boolean summary properties collected in [`Stage1ThinScan`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct Stage1ThinFlags(u8);

impl Stage1ThinFlags {
    pub(super) const EMPTY: Self = Self(0);
    pub(super) const ALL_VALID_THIN: Self = Self(1 << 0);
    pub(super) const ALL_HAVE_ABI: Self = Self(1 << 1);
    pub(super) const ANY_PANIC_ERROR: Self = Self(1 << 2);
    pub(super) const ANY_NON_STD_STR_PROV_SINK: Self = Self(1 << 3);
    pub(super) const ANY_TYPE_ID: Self = Self(1 << 4);

    #[inline]
    pub(super) const fn contains(self, flag: Self) -> bool {
        (self.0 & flag.0) == flag.0
    }

    #[inline]
    pub(super) fn set(&mut self, flag: Self, enabled: bool) {
        if enabled {
            self.0 |= flag.0;
        } else {
            self.0 &= !flag.0;
        }
    }
}

pub(super) struct Stage1ThinScan {
    pub(super) core_and_alloc_ids: BTreeSet<u64>,
    pub(super) flags: Stage1ThinFlags,
    pub(super) total_type_id_fns: usize,
    pub(super) sink_candidates: Vec<JsName>,
}

impl Stage1ThinScan {
    #[inline]
    pub(super) const fn all_valid_thin(&self) -> bool {
        self.flags.contains(Stage1ThinFlags::ALL_VALID_THIN)
    }

    #[inline]
    pub(super) const fn all_have_abi(&self) -> bool {
        self.flags.contains(Stage1ThinFlags::ALL_HAVE_ABI)
    }

    #[inline]
    pub(super) const fn any_panic_error(&self) -> bool {
        self.flags.contains(Stage1ThinFlags::ANY_PANIC_ERROR)
    }

    #[inline]
    pub(super) const fn any_non_std_str_prov_sink(&self) -> bool {
        self.flags
            .contains(Stage1ThinFlags::ANY_NON_STD_STR_PROV_SINK)
    }

    #[inline]
    pub(super) const fn any_type_id(&self) -> bool {
        self.flags.contains(Stage1ThinFlags::ANY_TYPE_ID)
    }
}

/// Fast S2 `ThinSummary` & `AbiSignature` whole-program summary scan (zero body decoding / zero S1
/// inflation).
fn scan_stage1_thin_summaries(
    table: &BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    core_and_alloc_ids: BTreeSet<u64>,
    log_debug: bool,
) -> Stage1ThinScan {
    let str_prov_debug = log_debug && crate::env::knob_enabled(crate::env::EnvKnob::StrProvDebug);
    let mut str_prov_debug_shown = 0usize;
    let mut all_valid_thin = true;
    let mut all_have_abi = true;
    let mut any_panic_error = false;
    let mut any_non_std_str_prov_sink = false;
    let mut any_type_id = false;
    let mut total_type_id_fns = 0usize;
    let mut sink_candidates: Vec<JsName> = Vec::new();

    for name in reachable {
        let Some(item) = table.get(name) else {
            all_valid_thin = false;
            all_have_abi = false;
            continue;
        };
        if !item.jir.has_body() {
            continue;
        }
        let summary = item.jir.summary();
        if item.kind == ItemKind::Fn && summary.and_then(ItemSummary::abi).is_none() {
            all_have_abi = false;
        }
        if !all_valid_thin {
            continue;
        }
        let Some(thin) = summary.and_then(ItemSummary::thin) else {
            if str_prov_debug {
                eprintln!(
                    "[part-str-prov] missing thin summary on crate={} name={} path={}",
                    item.crate_name,
                    name.as_str(),
                    item.debug_path
                );
            }
            all_valid_thin = false;
            sink_candidates.clear();
            continue;
        };
        let flags = thin.flags;
        any_panic_error |= flags.contains(ThinFlags::USES_JS_PANIC_ERROR);
        if !is_core_or_alloc_item(item, &core_and_alloc_ids) {
            let sink = flags.contains(ThinFlags::HAS_STR_PROV_SINK);
            if sink {
                if str_prov_debug && str_prov_debug_shown < 25 {
                    str_prov_debug_shown += 1;
                    let cid = summary
                        .and_then(|s| s.key.item)
                        .map(|id| id.definition.crate_id);
                    eprintln!(
                        "[part-str-prov] sink #{str_prov_debug_shown}: crate={} cid={cid:?} name={} path={}",
                        item.crate_name,
                        name.as_str(),
                        item.debug_path
                    );
                }
                if item.kind == ItemKind::Fn {
                    sink_candidates.push(name.clone());
                }
            }
            any_non_std_str_prov_sink |= sink;
        }
        if flags.contains(ThinFlags::HAS_TYPE_ID) {
            any_type_id = true;
            if item.kind == ItemKind::Fn {
                total_type_id_fns += 1;
            }
        }
    }
    if str_prov_debug {
        eprintln!(
            "[part-str-prov] summary: all_valid_thin={all_valid_thin} all_have_abi={all_have_abi} any_sink={any_non_std_str_prov_sink} any_type_id={any_type_id} core_and_alloc_ids={core_and_alloc_ids:?}"
        );
    }
    let mut scan_flags = Stage1ThinFlags::EMPTY;
    scan_flags.set(Stage1ThinFlags::ALL_VALID_THIN, all_valid_thin);
    scan_flags.set(Stage1ThinFlags::ALL_HAVE_ABI, all_have_abi);
    scan_flags.set(Stage1ThinFlags::ANY_PANIC_ERROR, any_panic_error);
    scan_flags.set(
        Stage1ThinFlags::ANY_NON_STD_STR_PROV_SINK,
        any_non_std_str_prov_sink,
    );
    scan_flags.set(Stage1ThinFlags::ANY_TYPE_ID, any_type_id);
    Stage1ThinScan {
        core_and_alloc_ids,
        flags: scan_flags,
        total_type_id_fns,
        sink_candidates,
    }
}

fn build_stage1_partition_records(
    table: &BTreeMap<JsName, LinkItem>,
    opts: &Opts,
    baseline_plan: &BaselinePlan,
    thin_scan: &Stage1ThinScan,
    raw_partitions: IndexVec<PartIdx, (PartitionId, Vec<JsName>)>,
    content_keys: IndexVec<PartIdx, ContentKey>,
    metas: IndexVec<PartIdx, Option<PartitionMeta>>,
) -> (IndexVec<PartIdx, PartitionRecord>, bool) {
    let global_plan = GlobalPlan::Baseline(baseline_plan.clone());
    let has_custom_allocator = crate::opt::tail_call::table_has_custom_allocator(table);
    let all_have_meta = metas.iter().all(Option::is_some);
    let use_exact_s2_type_id =
        thin_scan.all_have_abi() && (thin_scan.all_valid_thin() || all_have_meta);

    if use_exact_s2_type_id {
        let any_uses_type_id = if thin_scan.all_valid_thin() {
            thin_scan.any_type_id()
        } else {
            metas
                .iter()
                .any(|m| m.is_some_and(|meta| meta.uses_type_id))
        };
        let zero_arg_fns = any_uses_type_id.then(|| build_zero_arg_fn_index(table));
        let entries: Vec<(PartitionId, Vec<JsName>, ContentKey, Option<PartitionMeta>)> =
            raw_partitions
                .into_iter()
                .zip(content_keys)
                .zip(metas)
                .map(|(((pid, all_items), content_key), meta)| (pid, all_items, content_key, meta))
                .collect();
        let records = IndexVec::from(crate::par::map_owned(
            entries,
            |(pid, all_items, content_key, meta)| {
                let offered_items: Vec<JsName> = all_items
                    .iter()
                    .filter(|name| {
                        table
                            .get(*name)
                            .is_some_and(|item| is_offered_item(item, opts))
                    })
                    .cloned()
                    .collect();
                let thin_uses_type_id = thin_scan.all_valid_thin().then(|| {
                    all_items.iter().any(|name| {
                        table
                            .get(name)
                            .and_then(|item| item.jir.summary())
                            .and_then(ItemSummary::thin)
                            .is_some_and(|thin| thin.flags.contains(ThinFlags::HAS_TYPE_ID))
                    })
                });
                let part_uses_type_id =
                    thin_uses_type_id.unwrap_or_else(|| meta.is_none_or(|m| m.uses_type_id));
                let epoch = if let Some(ref z_idx) = zero_arg_fns {
                    compute_partition_type_id_deps_epoch(
                        table,
                        &offered_items,
                        part_uses_type_id,
                        z_idx,
                    )
                } else {
                    None
                };
                let drop_glue_epoch =
                    compute_partition_drop_glue_epoch(table, &offered_items, has_custom_allocator);
                let full_key = compute_full_key(
                    content_key,
                    &global_plan,
                    combine_partition_epochs(epoch, drop_glue_epoch),
                );
                PartitionRecord {
                    slice: GlobalPlanSlice {
                        partition: pid,
                        content_key,
                        full_key,
                    },
                    offered_items,
                    meta,
                    thin_uses_type_id,
                    type_id_epoch: PartitionTypeIdEpoch::Exact(epoch),
                    drop_glue_epoch,
                }
            },
        ));
        return (records, any_uses_type_id);
    }

    let type_id_epoch = if thin_scan.all_valid_thin() && !thin_scan.any_type_id() {
        None
    } else {
        compute_type_id_epoch(&raw_partitions, &content_keys, &metas)
    };
    let need_type_id_fold = if thin_scan.all_valid_thin() && !thin_scan.any_type_id() {
        false
    } else {
        type_id_epoch.is_some() || metas.iter().any(Option::is_none)
    };
    let records: IndexVec<PartIdx, PartitionRecord> = raw_partitions
        .into_iter()
        .zip(content_keys)
        .zip(metas)
        .map(|(((pid, all_items), content_key), meta)| {
            let offered_items: Vec<JsName> = all_items
                .iter()
                .filter(|name| {
                    table
                        .get(*name)
                        .is_some_and(|item| is_offered_item(item, opts))
                })
                .cloned()
                .collect();
            let thin_uses_type_id = thin_scan.all_valid_thin().then(|| {
                all_items.iter().any(|name| {
                    table
                        .get(name)
                        .and_then(|item| item.jir.summary())
                        .and_then(ItemSummary::thin)
                        .is_some_and(|thin| thin.flags.contains(ThinFlags::HAS_TYPE_ID))
                })
            });
            let part_uses_type_id =
                thin_uses_type_id.unwrap_or_else(|| meta.is_none_or(|m| m.uses_type_id));
            let part_epoch = part_uses_type_id.then_some(type_id_epoch).flatten();
            let drop_glue_epoch =
                compute_partition_drop_glue_epoch(table, &offered_items, has_custom_allocator);
            let full_key = compute_full_key(
                content_key,
                &global_plan,
                combine_partition_epochs(part_epoch, drop_glue_epoch),
            );
            PartitionRecord {
                slice: GlobalPlanSlice {
                    partition: pid,
                    content_key,
                    full_key,
                },
                offered_items,
                meta,
                thin_uses_type_id,
                type_id_epoch: PartitionTypeIdEpoch::LegacyGlobal,
                drop_glue_epoch,
            }
        })
        .collect();
    (records, need_type_id_fold)
}

fn is_potential_drop_glue_item(item: &LinkItem) -> bool {
    if item.kind != ItemKind::Fn {
        return false;
    }
    if let Some(sem) = item.jir.semantic() {
        return matches!(sem, BodySemantic::DropGlue { .. });
    }
    if let Some(thin) = item.jir.summary().and_then(ItemSummary::thin) {
        return thin.drop_glue_ty().is_some();
    }
    false
}

fn combine_partition_epochs(
    type_id_epoch: Option<Hash128>,
    drop_glue_epoch: Option<Hash128>,
) -> Option<Hash128> {
    match (type_id_epoch, drop_glue_epoch) {
        (None, None) => None,
        (Some(tid), None) => Some(tid),
        (tid_opt, Some(dg)) => {
            let mut hasher = Hasher128::new();
            hasher.write(b"mires.partition.combined_epoch.v1\0");
            match tid_opt {
                Some(tid) => {
                    hasher.write(&[1]);
                    hasher.write(&tid.to_bytes());
                }
                None => hasher.write(&[0]),
            }
            hasher.write(&dg.to_bytes());
            Some(hasher.finish())
        }
    }
}

/// Computes an exact S2-only dependency epoch covering `has_custom_allocator` and every
/// `1..=MAX_DROP_WRAPPER_HOPS` transitive drop-glue wrapper (plus its direct callees) reachable
/// from any drop-glue item in `offered_items`.
///
/// Because `eliminate_recursive_drop_glue` splices up to `MAX_DROP_WRAPPER_HOPS` wrapper drop
/// glues across partition/CGU/crate boundaries into `DropGlue(Box<T, Global>)`, any edit to a
/// partner drop glue or to the global allocator must invalidate the `DropGlue(Box<T>)` partition.
fn compute_partition_drop_glue_epoch(
    table: &BTreeMap<JsName, LinkItem>,
    offered_items: &[JsName],
    has_custom_allocator: bool,
) -> Option<Hash128> {
    let mut frontier: VecDeque<(&JsName, usize)> = VecDeque::new();
    let mut seen: BTreeSet<&JsName> = BTreeSet::new();
    let mut wrapper_glues: BTreeSet<&JsName> = BTreeSet::new();

    for name in offered_items {
        let Some((key, item)) = table.get_key_value(name) else {
            continue;
        };
        if is_potential_drop_glue_item(item) && seen.insert(key) {
            frontier.push_back((key, 0));
        }
    }
    if frontier.is_empty() {
        return None;
    }

    while let Some((cur, depth)) = frontier.pop_front() {
        if depth >= crate::opt::tail_call::MAX_DROP_WRAPPER_HOPS {
            continue;
        }
        let Some(item) = table.get(cur) else {
            continue;
        };
        for dep in &item.refs {
            let Some((dep_key, dep_item)) = table.get_key_value(dep) else {
                continue;
            };
            if !is_potential_drop_glue_item(dep_item) {
                continue;
            }
            if seen.insert(dep_key) {
                wrapper_glues.insert(dep_key);
                if depth + 1 < crate::opt::tail_call::MAX_DROP_WRAPPER_HOPS {
                    frontier.push_back((dep_key, depth + 1));
                }
            }
        }
    }

    let mut spliced_callees: BTreeSet<&JsName> = BTreeSet::new();
    for &w in &wrapper_glues {
        if let Some(w_item) = table.get(w) {
            for r in &w_item.refs {
                if let Some((rk, _)) = table.get_key_value(r) {
                    if !wrapper_glues.contains(rk) {
                        spliced_callees.insert(rk);
                    }
                }
            }
        }
    }

    let mut hasher = Hasher128::new();
    hasher.write(b"mires.partition.drop_glue_tco.v1\0");
    hasher.write(&[u8::from(has_custom_allocator)]);
    hasher.write(&(wrapper_glues.len() as u64).to_le_bytes());
    for dep_name in &wrapper_glues {
        hash_str(&mut hasher, dep_name.as_str());
        if let Some(dep) = table.get(*dep_name) {
            hash_item_summary_and_sections(&mut hasher, dep, OriginHashMode::Skip, true);
            hasher.write(&(dep.refs.len() as u64).to_le_bytes());
            for r in &dep.refs {
                hash_str(&mut hasher, r.as_str());
            }
        }
    }
    hasher.write(&(spliced_callees.len() as u64).to_le_bytes());
    for dep_name in spliced_callees {
        hash_str(&mut hasher, dep_name.as_str());
        if let Some(dep) = table.get(dep_name) {
            hash_item_summary_and_sections(&mut hasher, dep, OriginHashMode::Skip, false);
        }
    }
    Some(hasher.finish())
}

fn compute_partition_type_id_deps_epoch(
    table: &BTreeMap<JsName, LinkItem>,
    offered_items: &[JsName],
    part_uses_type_id: bool,
    zero_arg_fns: &BTreeSet<&JsName>,
) -> Option<Hash128> {
    let callees = collect_zero_arg_callees_with_index(table, offered_items, zero_arg_fns);
    if !part_uses_type_id && callees.is_empty() {
        return None;
    }
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.partition.type_id_deps.v1\0");
    hasher.write(&(callees.len() as u64).to_le_bytes());
    for dep_name in callees {
        hash_str(&mut hasher, dep_name.as_str());
        if let Some(dep) = table.get(dep_name) {
            hash_item_summary_and_sections(&mut hasher, dep, OriginHashMode::Skip, false);
        }
    }
    Some(hasher.finish())
}

fn match_strprov_witness(
    cache: &PartitionCache,
    context_key: StrProvWitnessKey,
    part_key_map: &BTreeMap<(&str, u32), ContentKey>,
) -> bool {
    let Some(set) = cache.read_strprov_witnesses(context_key) else {
        return false;
    };
    set.entries.iter().any(|entry| {
        !entry.is_empty()
            && entry.iter().all(|(crate_name, bucket, expected_key)| {
                part_key_map.get(&(crate_name.as_str(), *bucket)) == Some(expected_key)
            })
    })
}

fn witness_funcs_to_partitions(
    witness_funcs: &BTreeSet<JsName>,
    table: &BTreeMap<JsName, LinkItem>,
    part_key_map: &BTreeMap<(&str, u32), ContentKey>,
    has_type_id: bool,
) -> Option<Vec<(String, u32, ContentKey)>> {
    if witness_funcs.is_empty() {
        return None;
    }
    let mut expanded_funcs = witness_funcs.clone();
    if has_type_id {
        let seeds: Vec<JsName> = witness_funcs.iter().cloned().collect();
        expanded_funcs.extend(collect_zero_arg_callees(table, &seeds));
    }
    let mut parts: BTreeMap<(String, u32), ContentKey> = BTreeMap::new();
    for name in &expanded_funcs {
        let item = table.get(name)?;
        let pid = partition_id_for(item);
        let &content_key = part_key_map.get(&(pid.crate_name.as_str(), pid.bucket))?;
        parts.insert((pid.crate_name, pid.bucket), content_key);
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

fn write_strprov_witnesses_best_effort(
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
        // Cache write failure is non-fatal; next link recomputes cleanly.
    }
}

fn try_stage1_fat_str_probe(
    session: &mut PartitionedSession<'_>,
    thin_scan: &Stage1ThinScan,
    part_key_map: &BTreeMap<(&str, u32), ContentKey>,
    opts_digest: Hash128,
    prog_key: StrProvProgramKey,
    runner: &dyn BaselineLowerer,
) -> bool {
    let _scope = crate::profile::scope("partition.stage1_probe");
    let Some(witness_func_sets) = probe::run_stage1_fat_str_probe(
        session.dcx,
        session.table,
        &session.reachable,
        session.opts,
        thin_scan,
        runner,
        partition_id_for,
    ) else {
        return false;
    };

    let witness_entries: Vec<Vec<(String, u32, ContentKey)>> = witness_func_sets
        .iter()
        .filter_map(|w| {
            witness_funcs_to_partitions(w, session.table, part_key_map, thin_scan.any_type_id())
        })
        .collect();
    let ctx_key = compute_strprov_witness_context_key(
        opts_digest,
        session.opts,
        &thin_scan.core_and_alloc_ids,
        thin_scan.any_type_id(),
    );
    write_strprov_witnesses_best_effort(&session.cache, ctx_key, witness_entries);
    write_strprov_hint_best_effort(&session.cache, prog_key, true);
    true
}

fn load_partition_metas(
    cache: &PartitionCache,
    raw_partitions: &IndexVec<PartIdx, (PartitionId, Vec<JsName>)>,
    content_keys: &IndexVec<PartIdx, ContentKey>,
    table: &BTreeMap<JsName, LinkItem>,
    opts: &Opts,
) -> IndexVec<PartIdx, Option<PartitionMeta>> {
    crate::profile::time("partition.meta_read", || {
        let pairs: Vec<(bool, ContentKey)> = raw_partitions
            .iter()
            .zip(content_keys.iter())
            .map(|((_, names), &key)| {
                let has_offered = names
                    .iter()
                    .any(|n| table.get(n).is_some_and(|it| is_offered_item(it, opts)));
                (has_offered, key)
            })
            .collect();
        IndexVec::from(crate::par::map(&pairs, |&(has_offered, key)| {
            if has_offered {
                cache.read_meta(key)
            } else {
                Some(PartitionMeta {
                    schema: PARTITION_CACHE_SCHEMA,
                    content_key: key,
                    uses_js_panic_error: false,
                    has_non_std_str_prov_sink: false,
                    direct_str_prov_demand: false,
                    uses_type_id: false,
                    has_zero_arg_bool_or_tid: false,
                })
            }
        }))
    })
}

fn probe_missing_metas_incremental(
    session: &mut PartitionedSession<'_>,
    raw_partitions: &IndexVec<PartIdx, (PartitionId, Vec<JsName>)>,
    content_keys: &IndexVec<PartIdx, ContentKey>,
    metas: &mut IndexVec<PartIdx, Option<PartitionMeta>>,
    runner: &dyn BaselineLowerer,
) {
    let mut missing_offered: Vec<JsName> = Vec::new();
    for ((_, names), meta) in raw_partitions.iter().zip(metas.iter()) {
        if meta.is_some() {
            continue;
        }
        for name in names {
            if session
                .table
                .get(name)
                .is_some_and(|item| is_offered_item(item, session.opts))
            {
                missing_offered.push(name.clone());
            }
        }
    }
    if missing_offered.is_empty() {
        return;
    }
    missing_offered.sort();
    missing_offered.dedup();
    decode_name_set(session.dcx, session.table, &missing_offered, session.opts);

    // Fail closed if any decoded missing item introduces a semantic link dependency outside the
    // initial `reachable` set; Stage 1 full analysis will expand `reachable` completely.
    let known: BTreeSet<&JsName> = session.reachable.iter().collect();
    for name in &missing_offered {
        let Some(item) = session.table.get(name) else {
            continue;
        };
        if crate::link::collect_jir_link_dependencies(&item.jir)
            .into_iter()
            .any(|dep| session.table.contains_key(&dep) && !known.contains(&dep))
        {
            return;
        }
    }

    let facts_map = runner.probe_item_meta_facts(session.table, &missing_offered, session.opts);
    for idx in raw_partitions.indices() {
        if metas[idx].is_some() {
            continue;
        }
        let (_, names) = &raw_partitions[idx];
        let content_key = content_keys[idx];
        let mut part_facts = super::ItemMetaFacts::EMPTY;
        let mut all_built = true;
        for name in names {
            let Some(item) = session.table.get(name) else {
                continue;
            };
            if !is_offered_item(item, session.opts) {
                continue;
            }
            if !item.jir.body().is_some_and(Body::is_function) {
                continue;
            }
            match facts_map.get(name).copied().flatten() {
                Some(facts) => {
                    part_facts = part_facts.union(facts);
                }
                None => {
                    all_built = false;
                    break;
                }
            }
        }
        if all_built {
            metas[idx] = Some(PartitionMeta {
                schema: PARTITION_CACHE_SCHEMA,
                content_key,
                uses_js_panic_error: part_facts.uses_js_panic_error(),
                has_non_std_str_prov_sink: part_facts.has_non_std_str_prov_sink(),
                direct_str_prov_demand: false,
                uses_type_id: part_facts.uses_type_id(),
                has_zero_arg_bool_or_tid: part_facts.has_zero_arg_bool_or_tid(),
            });
        }
    }
}

fn write_strprov_hint_best_effort(
    cache: &PartitionCache,
    prog_key: StrProvProgramKey,
    fat_str: bool,
) {
    let hint = ProgramStrProvHint {
        schema: PARTITION_CACHE_SCHEMA,
        key: prog_key,
        fat_str,
    };
    if cache.write_strprov_hint(&hint).is_err() {
        // Cache write failure is non-fatal; next link recomputes cleanly.
    }
}

struct Stage1FullOutcome {
    fat_str: bool,
    track_panic_unwind: bool,
    metas: IndexVec<PartIdx, Option<PartitionMeta>>,
    funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
}

fn run_stage1_full_analysis(
    session: &mut PartitionedSession<'_>,
    raw_partitions: &mut IndexVec<PartIdx, (PartitionId, Vec<JsName>)>,
    content_keys: &mut IndexVec<PartIdx, ContentKey>,
    core_and_alloc_ids: &BTreeSet<u64>,
    opts_digest: Hash128,
    str_prov_mode: StrProvenanceMode,
    runner: &dyn BaselineLowerer,
) -> Stage1FullOutcome {
    let _str_scope = crate::profile::scope("partition.stage1_full");
    let prev_len = session.reachable.len();
    decode_all_reachable_bodies(
        session.dcx,
        session.table,
        &mut session.reachable,
        session.opts,
    );
    if session.reachable.len() != prev_len {
        *raw_partitions = partition_items(session.table, &session.reachable)
            .into_iter()
            .collect();
        let table: &BTreeMap<JsName, LinkItem> = session.table;
        let opts = session.opts;
        *content_keys = IndexVec::from(crate::par::map(
            raw_partitions.as_slice(),
            |(pid, names)| {
                compute_content_key(pid, names, table, opts, opts_digest, core_and_alloc_ids)
            },
        ));
    }
    let live: BTreeSet<JsName> = session.reachable.iter().cloned().collect();
    let mut offered_all: Vec<JsName> = session
        .reachable
        .iter()
        .filter(|name| {
            session
                .table
                .get(*name)
                .is_some_and(|item| is_offered_item(item, session.opts))
        })
        .cloned()
        .collect();
    offered_all.sort();
    offered_all.dedup();
    let full = runner.analyze_stage1_full(session.table, &live, &offered_all, session.opts);

    let computed_metas: IndexVec<PartIdx, Option<PartitionMeta>> = raw_partitions
        .iter()
        .zip(content_keys.iter())
        .map(|((_, names), &content_key)| {
            let mut part_facts = super::ItemMetaFacts::EMPTY;
            let mut direct_str_prov_demand = false;
            for name in names {
                let Some(item) = session.table.get(name) else {
                    continue;
                };
                let (Some(Ok(func)), Some(interns)) = (full.funcs.get(name), item.jir.interns())
                else {
                    continue;
                };
                let facts = compute_item_meta_facts(item, func, interns);
                part_facts = part_facts.union(facts);
                if full.trigger_funcs.contains(name) && func_has_local_str_prov_op(func, interns) {
                    direct_str_prov_demand = true;
                }
            }
            Some(PartitionMeta {
                schema: PARTITION_CACHE_SCHEMA,
                content_key,
                uses_js_panic_error: part_facts.uses_js_panic_error(),
                has_non_std_str_prov_sink: part_facts.has_non_std_str_prov_sink(),
                direct_str_prov_demand,
                uses_type_id: part_facts.uses_type_id(),
                has_zero_arg_bool_or_tid: part_facts.has_zero_arg_bool_or_tid(),
            })
        })
        .collect();

    if str_prov_mode == StrProvenanceMode::Auto {
        let final_prog_key = compute_program_strprov_key(
            &raw_partitions
                .iter()
                .zip(content_keys.iter())
                .map(|((pid, _), &k)| (pid.clone(), k))
                .collect::<Vec<_>>(),
            session.opts,
        );
        write_strprov_hint_best_effort(&session.cache, final_prog_key, full.fat_str);
        if full.fat_str && !full.str_prov_witnesses.is_empty() {
            let final_thin = scan_stage1_thin_summaries(
                session.table,
                &session.reachable,
                core_and_alloc_ids.clone(),
                false,
            );
            let meta_any_type_id = computed_metas
                .iter()
                .any(|m| m.is_some_and(|meta| meta.uses_type_id));
            let witness_has_type_id = if final_thin.all_valid_thin() {
                final_thin.any_type_id()
            } else {
                meta_any_type_id
            };
            if !witness_has_type_id || final_thin.all_have_abi() {
                let final_part_key_map: BTreeMap<(&str, u32), ContentKey> = raw_partitions
                    .iter()
                    .zip(content_keys.iter())
                    .map(|((pid, _), &k)| ((pid.crate_name.as_str(), pid.bucket), k))
                    .collect();
                let witness_entries: Vec<Vec<(String, u32, ContentKey)>> = full
                    .str_prov_witnesses
                    .iter()
                    .filter_map(|w| {
                        witness_funcs_to_partitions(
                            w,
                            session.table,
                            &final_part_key_map,
                            witness_has_type_id,
                        )
                    })
                    .collect();
                let ctx_key = compute_strprov_witness_context_key(
                    opts_digest,
                    session.opts,
                    &final_thin.core_and_alloc_ids,
                    witness_has_type_id,
                );
                write_strprov_witnesses_best_effort(&session.cache, ctx_key, witness_entries);
            }
        }
    }
    Stage1FullOutcome {
        fat_str: full.fat_str,
        track_panic_unwind: full.track_panic_unwind,
        metas: computed_metas,
        funcs: full.funcs,
    }
}

fn compute_type_id_epoch(
    raw_partitions: &IndexVec<PartIdx, (PartitionId, Vec<JsName>)>,
    content_keys: &IndexVec<PartIdx, ContentKey>,
    metas: &IndexVec<PartIdx, Option<PartitionMeta>>,
) -> Option<Hash128> {
    let any_uses_type_id = metas
        .iter()
        .any(|m| m.is_some_and(|meta| meta.uses_type_id));
    if !any_uses_type_id {
        return None;
    }
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.partition.type_id_epoch.v3\0");
    for idx in raw_partitions.indices() {
        let (pid, _) = &raw_partitions[idx];
        let key = content_keys[idx];
        let meta = metas[idx];
        if meta.is_none_or(|m| m.has_zero_arg_bool_or_tid) {
            hash_str(&mut hasher, &pid.crate_name);
            hasher.write(&pid.bucket.to_le_bytes());
            hasher.write(&key.to_bytes());
        }
    }
    Some(hasher.finish())
}

fn compute_type_id_epoch_for_records(
    partitions: &IndexVec<PartIdx, PartitionRecord>,
    metas: &IndexVec<PartIdx, Option<PartitionMeta>>,
) -> Option<Hash128> {
    let any_uses_type_id = metas
        .iter()
        .any(|m| m.is_some_and(|meta| meta.uses_type_id));
    if !any_uses_type_id {
        return None;
    }
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.partition.type_id_epoch.v3\0");
    for idx in partitions.indices() {
        let record = &partitions[idx];
        let meta = metas[idx];
        if meta.is_none_or(|m| m.has_zero_arg_bool_or_tid) {
            hash_str(&mut hasher, &record.slice.partition.crate_name);
            hasher.write(&record.slice.partition.bucket.to_le_bytes());
            hasher.write(&record.slice.content_key.to_bytes());
        }
    }
    Some(hasher.finish())
}

fn resolve_track_panic_unwind_fast(
    session: &mut PartitionedSession<'_>,
    raw_partitions: &IndexVec<PartIdx, (PartitionId, Vec<JsName>)>,
    metas: &IndexVec<PartIdx, Option<PartitionMeta>>,
    runner: &dyn BaselineLowerer,
) -> bool {
    if metas
        .iter()
        .any(|m| m.is_some_and(|meta| meta.uses_js_panic_error))
    {
        return true;
    }
    // Only uncached partitions that contain at least one `ItemClass::HOST` item can call
    // `__rt.js_panic_error`.
    let mut host_candidates: Vec<JsName> = Vec::new();
    for idx in raw_partitions.indices() {
        if metas[idx].is_some() {
            continue;
        }
        for name in &raw_partitions[idx].1 {
            if session.table.get(name).is_some_and(|item| {
                is_offered_item(item, session.opts)
                    && item
                        .jir
                        .summary()
                        .is_some_and(|s| s.class().contains(ItemClass::HOST))
            }) {
                host_candidates.push(name.clone());
            }
        }
    }
    if host_candidates.is_empty() {
        return false;
    }
    decode_name_set(session.dcx, session.table, &host_candidates, session.opts);
    runner
        .probe_item_meta_facts(session.table, &host_candidates, session.opts)
        .values()
        .any(|facts| facts.is_some_and(super::ItemMetaFacts::uses_js_panic_error))
}

struct BaselinePartitionLane;

impl PartitionLane for BaselinePartitionLane {
    type Partition = PartitionRecord;
    type ItemOutcome = BaselineItemOutcome;

    fn full_key(part: &Self::Partition) -> FullKey {
        part.slice.full_key
    }

    fn offered_items(part: &Self::Partition) -> &[JsName] {
        &part.offered_items
    }

    fn read_profile_label() -> &'static str {
        "partition.part_read"
    }

    fn make_applied_outcome(
        class: ItemClass,
        bytes_jir: usize,
        refs_changed: bool,
    ) -> Self::ItemOutcome {
        BaselineItemOutcome::Applied {
            class,
            bytes_jir,
            refs_changed,
        }
    }
}

impl<'a> Stage1Planned<'a> {
    /// Stage 2: look up every partition in parallel, splice cache hits directly into `table`
    /// without decoding their bodies or S1 interns, lower only cache-miss partitions, and persist
    /// clean miss partitions atomically.
    pub(super) fn execute_stage2(mut self, runner: &dyn BaselineLowerer) -> Stage2Executed<'a> {
        let _scope = crate::profile::scope("partition.stage2");
        let part_lookups =
            lookup_cached_partitions::<BaselinePartitionLane>(&self.cache, &self.partitions);

        let (mut spliced, extra_miss_offered, extra_live, extra_reachable) = {
            let initial_live: HashSet<&str> = self.reachable.iter().map(JsName::as_str).collect();
            let mut extra_live: HashSet<JsName> = HashSet::new();
            let mut extra_reachable: Vec<JsName> = Vec::new();
            let mut spliced = splice_hit_partitions::<BaselinePartitionLane>(
                self.table,
                &initial_live,
                &mut extra_live,
                &self.partitions,
                part_lookups,
            );
            let mut tracker = HitLiveTracker {
                initial_live: &initial_live,
                extra_live: &mut extra_live,
                extra_reachable: &mut extra_reachable,
            };
            let extra_miss_offered = collect_extra_hit_misses(
                self.table,
                &mut tracker,
                &spliced.outcomes,
                std::mem::take(&mut spliced.hit_extra_refs),
                self.opts,
            );
            (spliced, extra_miss_offered, extra_live, extra_reachable)
        };
        self.reachable.extend(extra_reachable);

        let had_misses = !spliced.miss_indices.is_empty() || !extra_miss_offered.is_empty();
        if !had_misses {
            return Stage2Executed {
                dcx: self.dcx,
                table: self.table,
                reachable: self.reachable,
                opts: self.opts,
                plan: self.plan,
                bigint_names: self.bigint_names,
                all_bigints: spliced.all_bigints,
                outcomes: spliced.outcomes,
                lex_facts: spliced.lex_facts,
                root_item_ids: spliced.root_item_ids,
                added_items: spliced.added_items,
                had_misses: false,
            };
        }

        let mut defined: BTreeSet<JsName> = self.table.keys().cloned().collect();
        let mut live: BTreeSet<JsName> = self.reachable.iter().cloned().chain(extra_live).collect();

        let mut miss_offered: Vec<JsName> = Vec::new();
        for &idx in &spliced.miss_indices {
            miss_offered.extend(self.partitions[idx].offered_items.iter().cloned());
        }
        miss_offered.extend(extra_miss_offered);
        miss_offered.sort();
        miss_offered.dedup();

        // Decode ONLY what cache-miss partitions need (skipped when Stage 1 already decoded all).
        if self.pre_built_funcs.is_none() {
            crate::profile::time("partition.miss_decode", || {
                decode_for_miss_batch(
                    self.dcx,
                    self.table,
                    &mut self.reachable,
                    &mut live,
                    &mut miss_offered,
                    self.opts,
                );
            });
        }

        let miss_out = crate::profile::time("partition.miss_lower", || {
            runner.lower_miss_batch(MissBatchInput {
                dcx: self.dcx,
                table: self.table,
                defined: &mut defined,
                live: &mut live,
                miss_offered: &miss_offered,
                opts: self.opts,
                plan: &self.plan,
                bigint_names: self.bigint_names.as_ref(),
                pre_built_funcs: self.pre_built_funcs,
                all_bigints: &mut spliced.all_bigints,
                need_type_id_fold: self.need_type_id_fold,
            })
        });

        let mut all_known_synth = spliced.hit_synth_names;
        all_known_synth.extend(miss_out.synthesized_names.iter().cloned());
        persist_clean_miss_partitions(
            &self.cache,
            self.table,
            &self.partitions,
            &spliced.miss_indices,
            &self.plan,
            &miss_out,
            &all_known_synth,
        );

        spliced.added_items |= miss_out.added_items;
        for (name, cached) in &miss_out.cached_items {
            spliced
                .lex_facts
                .insert(name.clone(), cached.lex_facts.clone());
        }
        spliced.outcomes.extend(miss_out.outcomes);

        Stage2Executed {
            dcx: self.dcx,
            table: self.table,
            reachable: self.reachable,
            opts: self.opts,
            plan: self.plan,
            bigint_names: self.bigint_names,
            all_bigints: spliced.all_bigints,
            outcomes: spliced.outcomes,
            lex_facts: spliced.lex_facts,
            root_item_ids: spliced.root_item_ids,
            added_items: spliced.added_items,
            had_misses: true,
        }
    }
}

fn persist_clean_miss_partitions(
    cache: &PartitionCache,
    table: &BTreeMap<JsName, LinkItem>,
    partitions: &IndexVec<PartIdx, PartitionRecord>,
    miss_indices: &[PartIdx],
    plan: &BaselinePlan,
    miss_out: &MissBatchOutput,
    all_known_synth: &BTreeSet<JsName>,
) {
    let mut final_metas: IndexVec<PartIdx, Option<PartitionMeta>> =
        partitions.iter().map(|record| record.meta).collect();
    for &idx in miss_indices {
        let record = &partitions[idx];
        if record.offered_items.is_empty() || final_metas[idx].is_some() {
            continue;
        }
        let declined_any = record.offered_items.iter().any(|name| {
            miss_out.declined_items.contains(name) || !miss_out.cached_items.contains_key(name)
        });
        if declined_any {
            continue;
        }
        let mut part_facts = super::ItemMetaFacts::EMPTY;
        for name in &record.offered_items {
            if let Some(&facts) = miss_out.meta_by_item.get(name) {
                part_facts = part_facts.union(facts);
            }
        }
        final_metas[idx] = Some(PartitionMeta {
            schema: PARTITION_CACHE_SCHEMA,
            content_key: record.slice.content_key,
            uses_js_panic_error: part_facts.uses_js_panic_error(),
            has_non_std_str_prov_sink: part_facts.has_non_std_str_prov_sink(),
            direct_str_prov_demand: false,
            uses_type_id: part_facts.uses_type_id(),
            has_zero_arg_bool_or_tid: part_facts.has_zero_arg_bool_or_tid(),
        });
    }

    let final_type_id_epoch = partitions
        .iter()
        .any(|record| record.type_id_epoch == PartitionTypeIdEpoch::LegacyGlobal)
        .then(|| compute_type_id_epoch_for_records(partitions, &final_metas))
        .flatten();
    let global_plan = GlobalPlan::Baseline(plan.clone());
    let mut to_write: Vec<(CachedPartition, PartitionMeta)> = Vec::new();
    for &idx in miss_indices {
        let record = &partitions[idx];
        if record.offered_items.is_empty() {
            continue;
        }
        let declined_any = record.offered_items.iter().any(|name| {
            miss_out.declined_items.contains(name) || !miss_out.cached_items.contains_key(name)
        });
        if declined_any {
            continue;
        }
        let Some(meta) = final_metas[idx] else {
            continue;
        };

        let mut part_items: Vec<CachedItem> = Vec::with_capacity(record.offered_items.len());
        let mut synth_seeds: VecDeque<JsName> = VecDeque::new();
        let mut seen_synth: BTreeSet<JsName> = BTreeSet::new();
        for name in &record.offered_items {
            if let Some(cached_item) = miss_out.cached_items.get(name) {
                for r in &cached_item.refs {
                    if all_known_synth.contains(r) && seen_synth.insert(r.clone()) {
                        synth_seeds.push_back(r.clone());
                    }
                }
                part_items.push(cached_item.clone());
            }
            if let Some(consts) = miss_out.hoisted_consts_by_item.get(name) {
                for c in consts {
                    if seen_synth.insert(c.clone()) {
                        synth_seeds.push_back(c.clone());
                    }
                }
            }
        }

        let mut part_synth: BTreeMap<JsName, CachedSynthesizedItem> = BTreeMap::new();
        while let Some(synth_name) = synth_seeds.pop_front() {
            let Some(synth_item) = table.get(&synth_name) else {
                continue;
            };
            for r in &synth_item.refs {
                if all_known_synth.contains(r) && seen_synth.insert(r.clone()) {
                    synth_seeds.push_back(r.clone());
                }
            }
            let lex_facts =
                ItemLexFacts::compute(synth_name.as_str(), &synth_item.js, &synth_item.refs);
            part_synth.insert(
                synth_name.clone(),
                CachedSynthesizedItem {
                    name: synth_name,
                    kind: synth_item.kind,
                    js: synth_item.js.clone(),
                    refs: synth_item.refs.iter().cloned().collect(),
                    map: synth_item.map.clone(),
                    debug_path: synth_item.debug_path.clone(),
                    root_item_id: synth_item.jir.summary().and_then(|s| s.key.item),
                    lex_facts,
                },
            );
        }

        let part_epoch = match record.type_id_epoch {
            PartitionTypeIdEpoch::Exact(epoch) => epoch,
            PartitionTypeIdEpoch::LegacyGlobal => {
                let part_uses_type_id = record.thin_uses_type_id.unwrap_or(meta.uses_type_id);
                part_uses_type_id.then_some(final_type_id_epoch).flatten()
            }
        };
        let full_key = compute_full_key(
            record.slice.content_key,
            &global_plan,
            combine_partition_epochs(part_epoch, record.drop_glue_epoch),
        );
        let cached_part = CachedPartition {
            schema: PARTITION_CACHE_SCHEMA,
            key: full_key,
            items: part_items,
            uses_js_panic_error: meta.uses_js_panic_error,
            has_non_std_str_prov_sink: meta.has_non_std_str_prov_sink,
            direct_str_prov_demand: meta.direct_str_prov_demand,
            hoisted_consts: part_synth.into_values().collect(),
            declined_any: false,
            witnesses_recorded: 0,
            witnesses_failed: 0,
            spills_used: 0,
            uses_sentinel_err: false,
        };
        to_write.push((cached_part, meta));
    }

    if !to_write.is_empty() {
        crate::profile::time("partition.cache_write", || {
            let _results = crate::par::map(&to_write, |(part, meta)| {
                let part_ok = cache.write_partition(part).is_ok();
                let meta_ok = cache.write_meta(meta).is_ok();
                part_ok && meta_ok
            });
        });
    }
}

impl Stage2Executed<'_> {
    /// Stage 3: splice global `BigInt`, `bs$h*`, and `i64_pair` helper items, decode minimal
    /// panic-location metadata for export facades, and return [`BaselineRunResult`].
    pub(super) fn splice_stage3(mut self) -> BaselineRunResult {
        let _scope = crate::profile::scope("partition.splice");
        if !self.had_misses {
            install_global_bigints_on_all_hit(
                self.dcx,
                self.table,
                self.opts,
                self.bigint_names.as_ref(),
                &self.all_bigints,
                &mut self.added_items,
            );
        }

        // Install `i64_pair` scalar-pair helpers referenced across both HIT and MISS items.
        install_needed_i64_pair_helpers(self.table, &mut self.added_items);

        // Ensure `link/facades.rs::collect_panic_location_context` sees exact `core` crate IDs
        // and `core::panic::Location` definition IDs even on a 100% cache-HIT warm link.
        ensure_core_and_location_decoded(self.dcx, self.table, &self.reachable, self.opts);

        BaselineRunResult {
            outcomes: self.outcomes,
            lex_facts: self.lex_facts,
            root_item_ids: self.root_item_ids,
            added_items: self.added_items,
            fat_str: self.plan.fat_str,
        }
    }
}

#[cfg(test)]
mod drop_glue_epoch_tests {
    use super::*;
    use crate::item::{ItemMap, LinkJir, Linkage};
    use mires_object::item::AllocatorProvider;
    use mires_object::jir::semantic::{InlineHint, TypeId};
    use mires_object::jir::summary::{
        ItemSummary, ThinFlags, ThinFnSummary, ThinSummary, ThinSummaryKind,
    };

    fn mk_item(
        name: &str,
        refs: &[&str],
        hash_tag: &[u8],
        drop_glue_ty: Option<TypeId>,
    ) -> LinkItem {
        let js_name = JsName::new(name.to_owned());
        let h = Hash128::of(hash_tag);
        let thin = ThinSummary::new(
            ThinFlags::empty(),
            16,
            ThinSummaryKind::Function(ThinFnSummary {
                inline_hint: InlineHint::None,
                block_count: 1,
                op_count: 1,
                param_count: 1,
                call_edges: Vec::new(),
                dyn_disqualified_traits: Vec::new(),
                enum_escape_types: Vec::new(),
                drop_glue_ty,
            }),
        );
        let summary = ItemSummary::synthetic_available(js_name.clone(), None)
            .with_hashes(h, h)
            .with_thin(Some(thin));
        LinkItem {
            name: js_name,
            kind: ItemKind::Fn,
            js: String::new(),
            refs: refs.iter().map(|r| JsName::new((*r).to_owned())).collect(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: name.to_owned(),
            crate_name: "app".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: AllocatorProvider::Default,
            jir: LinkJir::from_summary(summary),
        }
    }

    #[test]
    fn drop_glue_epoch_invalidates_box_drop_partition_on_transitive_wrapper_edit_and_custom_allocator(
    ) {
        let d_box = JsName::new("core$ptr$drop_glue$box_n".to_owned());
        let d_n = JsName::new("core$ptr$drop_glue$n".to_owned());
        let d_inner = JsName::new("core$ptr$drop_glue$inner".to_owned());
        let plain = JsName::new("app$ordinary_fn".to_owned());

        let mut table = BTreeMap::new();
        table.insert(
            d_box.clone(),
            mk_item(d_box.as_str(), &[d_n.as_str()], b"box_v1", Some(TypeId(1))),
        );
        table.insert(
            d_n.clone(),
            mk_item(d_n.as_str(), &[d_inner.as_str()], b"n_v1", Some(TypeId(2))),
        );
        table.insert(
            d_inner.clone(),
            mk_item(
                d_inner.as_str(),
                &[d_box.as_str()],
                b"inner_v1",
                Some(TypeId(3)),
            ),
        );
        table.insert(
            plain.clone(),
            mk_item(plain.as_str(), &[], b"plain_v1", None),
        );

        // Non-drop-glue partitions incur zero drop-glue epoch overhead.
        assert_eq!(
            compute_partition_drop_glue_epoch(&table, std::slice::from_ref(&plain), false),
            None
        );

        let e_v1 = compute_partition_drop_glue_epoch(&table, std::slice::from_ref(&d_box), false)
            .expect("drop-glue partition must produce a drop_glue_epoch");

        // Flipping `has_custom_allocator` MUST invalidate the drop-glue partition's epoch.
        let e_custom_alloc =
            compute_partition_drop_glue_epoch(&table, std::slice::from_ref(&d_box), true)
                .expect("custom allocator epoch");
        assert_ne!(e_v1, e_custom_alloc);

        // Editing the 2-hop wrapper `d_inner` (not a direct ref of `d_box`) MUST invalidate `d_box`!
        table.insert(
            d_inner.clone(),
            mk_item(
                d_inner.as_str(),
                &[d_box.as_str()],
                b"inner_v2",
                Some(TypeId(3)),
            ),
        );
        let e_v2 = compute_partition_drop_glue_epoch(&table, std::slice::from_ref(&d_box), false)
            .expect("2-hop edit epoch");
        assert_ne!(
            e_v1, e_v2,
            "2-hop wrapper drop-glue change must invalidate DropGlue(Box<T>) partition epoch"
        );
    }
}
