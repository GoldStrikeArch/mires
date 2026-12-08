//! Stage 1 → Stage 2 Partition Runner + Content-Addressed Disk Cache → Stage 3 Splice spine.
//!
//! Currently wired to [`GlobalPlan::Baseline`] (`!opts.is_optimized()`, i.e. `dev` builds) and
//! structured with move-consumed phase typestates (`PartitionedSession -> Stage1Planned ->
//! Stage2Executed -> BaselineRunResult`) so Slice 3 (`GlobalPlan::ThinLto`) plugs directly into
//! the same partitioning, cache keying, and Stage 2/3 runner.

pub(crate) mod cache;

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};

use mires_jir_ssa::repr::{Func, OpKind, PreAbi, RCallee, VerifiedFunc};
use rcgjs_object::jir::decline::Decline;
use rcgjs_object::jir::hash::{Hash128, Hasher128};
use rcgjs_object::jir::interns::Interns;
use rcgjs_object::jir::semantic::{
    BinaryOp, Body, BodySemantic, CallSemantic, CastKind, ConstTree, GlobalReference, HostPayload,
    Terminator,
};
use rcgjs_object::jir::summary::ItemClass;
use rcgjs_object::jir::types::{AdtKind, RepresentationCandidate, TypeId, TypeKind, TypeTable};
use rcgjs_object::object::{ItemKind, Object, SectionId};

use crate::analysis::str_provenance::{self, StrProvenanceMode};
use crate::diag::Sink;
use crate::item::{JsName, LinkItem, LinkJir, Linkage};
use crate::lower::bigint::BigIntNames;
use crate::lower::js::PassGroup;
use crate::opts::{EcmaTarget, Opts};
use crate::rt_helper::RtHelper;

pub(crate) use self::cache::PartitionCache;

use self::cache::{
    exe_fingerprint, CachedItem, CachedPartition, CachedSynthesizedItem, PartitionMeta,
    ProgramStrProvHint, PARTITION_CACHE_SCHEMA,
};

/// Number of edit-stable module hash buckets per crate.
const PARTITION_BUCKETS: u8 = 16;

/// Stable partition identity derived purely from `(crate_name, module_prefix(debug_path))`.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(crate) struct PartitionId {
    pub(crate) crate_name: String,
    pub(crate) bucket: u8,
}

/// Whole-program lowering plan computed in Stage 1 and sliced per partition in Stage 2.
///
/// Modeled as an exhaustive algebraic enum (`AGENTS.md` Pattern 4) unifying baseline (`dev`) and
/// ThinLTO (`release-fast`) partitioned pipelines.
#[derive(Clone, Debug)]
pub(crate) enum GlobalPlan {
    Baseline(BaselinePlan),
    ThinLto(Box<crate::link::thin_lto::ThinLtoPlan>),
}

/// Whole-program inputs that affect every lowered item under [`GlobalPlan::Baseline`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct BaselinePlan {
    pub(crate) fat_str: bool,
    pub(crate) track_panic_unwind: bool,
    pub(crate) ecma_target: EcmaTarget,
    pub(crate) bigint_prefix: Option<String>,
    pub(crate) bstr_bytes_enabled: bool,
}

/// Per-partition deterministic cache-key slice of a [`GlobalPlan`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct GlobalPlanSlice {
    pub(crate) partition: PartitionId,
    pub(crate) content_key: Hash128,
    pub(crate) full_key: Hash128,
}

/// Per-item lane outcome returned by [`run_baseline`] to `lane/driver.rs` for [`LaneRun`]
/// assembly.
#[derive(Clone, Debug)]
pub(crate) enum BaselineItemOutcome {
    Applied {
        class: ItemClass,
        bytes_baseline: usize,
        bytes_jir: usize,
        refs_changed: bool,
    },
    Declined {
        class: ItemClass,
        bytes_baseline: usize,
        decline: Decline,
        refs_equal: bool,
    },
}

/// Final Stage 3 result installed into `table` and converted to `LaneRun` by `lane/driver.rs`.
#[derive(Clone, Debug)]
pub(crate) struct BaselineRunResult {
    pub(crate) outcomes: BTreeMap<JsName, BaselineItemOutcome>,
    pub(crate) added_items: bool,
    pub(crate) fat_str: bool,
}

/// Output of full-program Stage 1 analysis when Stage 1 fast paths cannot resolve `fat_str`.
pub(crate) struct Stage1FullAnalysis {
    pub(crate) funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    pub(crate) fat_str: bool,
    pub(crate) trigger_funcs: BTreeSet<JsName>,
    pub(crate) track_panic_unwind: bool,
}

/// Per-item metadata facts collected from built [`Func`]s to populate [`PartitionMeta`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ItemMetaFacts {
    pub(crate) uses_js_panic_error: bool,
    pub(crate) has_non_std_str_prov_sink: bool,
    pub(crate) uses_type_id: bool,
    pub(crate) has_zero_arg_bool_or_tid: bool,
}

/// Inputs passed to [`BaselineLowerer::lower_miss_batch`] for all cache-miss offered items.
pub(crate) struct MissBatchInput<'a> {
    pub(crate) dcx: &'a Sink,
    pub(crate) table: &'a mut BTreeMap<JsName, LinkItem>,
    pub(crate) defined: &'a mut BTreeSet<JsName>,
    pub(crate) live: &'a mut BTreeSet<JsName>,
    pub(crate) miss_offered: &'a [JsName],
    pub(crate) opts: &'a Opts,
    pub(crate) plan: &'a BaselinePlan,
    pub(crate) bigint_names: Option<&'a BigIntNames>,
    pub(crate) bstr_const_items: Vec<LinkItem>,
    pub(crate) pre_built_funcs: Option<BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>>,
    pub(crate) all_bigints: &'a mut BTreeSet<String>,
    pub(crate) need_type_id_fold: bool,
}

/// Output of [`BaselineLowerer::lower_miss_batch`] installed into `table` and persisted per clean
/// partition.
pub(crate) struct MissBatchOutput {
    pub(crate) cached_items: BTreeMap<JsName, CachedItem>,
    pub(crate) outcomes: BTreeMap<JsName, BaselineItemOutcome>,
    pub(crate) declined_items: BTreeSet<JsName>,
    pub(crate) synthesized_names: BTreeSet<JsName>,
    pub(crate) hoisted_consts_by_item: BTreeMap<JsName, Vec<JsName>>,
    pub(crate) meta_by_item: BTreeMap<JsName, ItemMetaFacts>,
    pub(crate) added_items: bool,
}

/// Callback boundary implemented by `link/lane/driver.rs` so the partition runner reuses the
/// driver's exact Phase A / Phase C / Stage 6 / Stage 7 lowering without duplicating code.
pub(crate) trait BaselineLowerer {
    fn analyze_stage1_full(
        &self,
        table: &BTreeMap<JsName, LinkItem>,
        live: &BTreeSet<JsName>,
        offered_names: &[JsName],
        opts: &Opts,
    ) -> Stage1FullAnalysis;

    fn probe_item_meta_facts(
        &self,
        table: &BTreeMap<JsName, LinkItem>,
        names: &[JsName],
        opts: &Opts,
    ) -> BTreeMap<JsName, Option<ItemMetaFacts>>;

    fn lower_miss_batch(&self, input: MissBatchInput<'_>) -> MissBatchOutput;
}

fn cache_disabled_by_env() -> bool {
    std::env::var_os("MIRES_CACHE_DISABLE")
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

/// Reads the configured cache directory from `MIRES_CACHE_DIR` unless `MIRES_CACHE_DISABLE=1` is
/// set.
pub(crate) fn env_cache_dir() -> Option<PathBuf> {
    if cache_disabled_by_env() {
        return None;
    }
    std::env::var_os("MIRES_CACHE_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

fn disk_cache_bypassed(opts: &Opts) -> bool {
    if !opts.link.lane_only.is_empty() {
        return true;
    }
    let wants_detailed_lane_telemetry = opts.link.lane_sidecar
        || opts.link.lane_report.is_some()
        || opts.link.optimization_report.is_some()
        || std::env::var_os("RCGJS_LANE_SIDECAR").is_some_and(|v| v == "1");
    if wants_detailed_lane_telemetry {
        return true;
    }
    std::env::var_os("JSC_JIR_ABI_FAULT").is_some_and(|v| !v.is_empty())
        || std::env::var_os("RCGJS_OPT_DEBUG_FUNC").is_some_and(|v| !v.is_empty())
        || std::env::var_os("JSC_JIR_SELFCHECK").is_some_and(|v| v == "1")
        || std::env::var_os("RCGJS_SUMMARY_REPORT").is_some_and(|v| v == "1")
        || crate::opt::witness::strict_zero_failures()
        || crate::opt::witness::env_witness_fault().is_some()
}

fn configured_cache_dir(opts: &Opts) -> Option<PathBuf> {
    if cache_disabled_by_env() {
        return None;
    }
    opts.link
        .cache_dir
        .clone()
        .filter(|p| !p.as_os_str().is_empty())
        .or_else(env_cache_dir)
}

/// Whether the partitioned baseline (`dev`) cache path is eligible for `opts` and `cache_dir`.
///
/// Automatically bypassed for optimized builds, detailed lane telemetry reports, bisection/debug
/// hooks (`lane_only`, `JSC_JIR_ABI_FAULT`, `RCGJS_OPT_DEBUG_FUNC`, `JSC_JIR_SELFCHECK=1`,
/// `RCGJS_SUMMARY_REPORT=1`), strict witness assertions, or when caching is disabled/unconfigured.
pub(crate) fn is_enabled(opts: &Opts, cache_dir: Option<&Path>) -> bool {
    cache_dir.is_some() && !opts.is_optimized() && !disk_cache_bypassed(opts)
}

/// Returns the active cache directory when partitioned baseline caching is enabled for `opts`.
pub(crate) fn active_cache_dir(opts: &Opts) -> Option<PathBuf> {
    let dir = configured_cache_dir(opts)?;
    is_enabled(opts, Some(dir.as_path())).then_some(dir)
}

/// Returns the active cache directory when partitioned ThinLTO disk caching is enabled for `opts`.
///
/// Unlike baseline (`dev`) builds, ThinLTO still executes its Stage 1 -> Stage 2 partitioned
/// pipeline when this returns `None`, skipping only disk cache reads and writes.
pub(crate) fn active_cache_dir_for_thin_lto(opts: &Opts) -> Option<PathBuf> {
    if !opts.use_thin_lto() || disk_cache_bypassed(opts) {
        return None;
    }
    configured_cache_dir(opts)
}

/// Whether JIR decoding for `opts` requires S5 origin tables (`OriginTable`).
///
/// Unminified output uses `OriginTable::locals` for readable local names; minified builds only
/// need origins when emitting source maps, lane telemetry, or optimization warnings.
pub(crate) fn needs_origins(opts: &Opts) -> bool {
    !opts.link.minify.is_enabled()
        || opts.link.source_map
        || opts.needs_lane_telemetry()
        || opts.optimization_warnings()
}

/// Extracts up to the first two `::`-separated path segments of `debug_path` (e.g.
/// `"sqlparser::parser::Parser::parse_expr"` → `"sqlparser::parser"`).
pub(crate) fn module_prefix(debug_path: &str) -> &str {
    let bytes = debug_path.as_bytes();
    let mut colons_seen = 0u8;
    let mut i = 0usize;
    while i + 1 < bytes.len() {
        if bytes[i] == b':' && bytes[i + 1] == b':' {
            colons_seen += 1;
            if colons_seen == 2 {
                return &debug_path[..i];
            }
            i += 2;
            continue;
        }
        i += 1;
    }
    debug_path
}

/// Derives an edit-stable [`PartitionId`] purely from `(item.crate_name, module_prefix)` without
/// depending on total item count.
pub(crate) fn partition_id_for(item: &LinkItem) -> PartitionId {
    let prefix = module_prefix(&item.debug_path);
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.partition.id.v1\0");
    hasher.write(item.crate_name.as_bytes());
    hasher.write(&[0xff]);
    hasher.write(prefix.as_bytes());
    let digest = hasher.finish();
    let bucket = (digest.lo % u64::from(PARTITION_BUCKETS)) as u8;
    PartitionId {
        crate_name: item.crate_name.clone(),
        bucket,
    }
}

/// Discovers `core` and `alloc` defining `DefinitionId::crate_id`s solely from S2
/// `ItemSummary` metadata (zero S3 body decoding / zero S1 `Interns` inflation).
///
/// Matches `StdCrateIndex::discover(table).core_and_alloc` so monomorphizations of `core::*` and
/// `alloc::*` emitted inside downstream `.rlib`s (e.g. `core::str::*` in `libsqlparser.rlib`)
/// are recognized as stdlib by their defining crate ID rather than their emitting `crate_name`.
/// Excludes `crate_id == 0` and any ID also claimed by a non-`core`/non-`alloc` item whose
/// `debug_path` does not mention `core::`/`alloc::`, preventing collisions in synthetic tests.
pub(crate) fn discover_core_and_alloc_crate_ids(
    table: &BTreeMap<JsName, LinkItem>,
) -> BTreeSet<u64> {
    let mut core_and_alloc_ids = BTreeSet::new();
    let mut non_std_ids = BTreeSet::new();
    for item in table.values() {
        if !matches!(item.kind, ItemKind::Fn | ItemKind::Static) {
            continue;
        }
        let Some(cid) = item
            .jir
            .summary()
            .and_then(|s| s.key.item)
            .map(|id| id.definition.crate_id)
        else {
            continue;
        };
        if cid == 0 {
            continue;
        }
        if item.crate_name == "core" || item.crate_name == "alloc" {
            core_and_alloc_ids.insert(cid);
        } else if !debug_path_mentions_std_facade(&item.debug_path)
            && !item.name.as_str().starts_with("core$")
            && !item.name.as_str().starts_with("alloc$")
        {
            non_std_ids.insert(cid);
        }
    }
    for cid in non_std_ids {
        core_and_alloc_ids.remove(&cid);
    }
    core_and_alloc_ids
}

/// Whether `item` is defined in Rust's `core` or `alloc` crates, using S2 `ItemSummary`
/// defining-crate IDs discovered by [`discover_core_and_alloc_crate_ids`].
pub(crate) fn is_core_or_alloc_item(item: &LinkItem, core_and_alloc_ids: &BTreeSet<u64>) -> bool {
    item.crate_name == "core"
        || item.crate_name == "alloc"
        || item
            .jir
            .summary()
            .and_then(|s| s.key.item)
            .is_some_and(|id| core_and_alloc_ids.contains(&id.definition.crate_id))
}

fn debug_path_mentions_std_facade(path: &str) -> bool {
    for prefix in ["core::", "alloc::", "std::"] {
        let mut rest = path;
        while let Some(pos) = rest.find(prefix) {
            let boundary_ok = pos == 0 || {
                let prev = rest.as_bytes()[pos - 1];
                !prev.is_ascii_alphanumeric() && prev != b'_' && prev != b':'
            };
            if boundary_ok {
                return true;
            }
            rest = &rest[pos + prefix.len()..];
        }
    }
    false
}

/// Partitions `reachable` items deterministically by [`PartitionId`], sorting and deduplicating
/// item names inside each partition.
pub(crate) fn partition_items(
    table: &BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
) -> BTreeMap<PartitionId, Vec<JsName>> {
    let mut parts: BTreeMap<PartitionId, Vec<JsName>> = BTreeMap::new();
    for name in reachable {
        let Some(item) = table.get(name) else {
            continue;
        };
        let pid = partition_id_for(item);
        parts.entry(pid).or_default().push(name.clone());
    }
    for names in parts.values_mut() {
        names.sort();
        names.dedup();
    }
    parts
}

pub(crate) fn is_offered_item(item: &LinkItem, opts: &Opts) -> bool {
    item.jir
        .summary()
        .is_some_and(|s| s.has_body() && opts.link.lane_classes.contains(s.class()))
}

fn section_checksum(object: &Object, section: SectionId) -> Option<Hash128> {
    let target_id = section as u16;
    object
        .sections
        .iter()
        .find(|entry| entry.id == target_id)
        .map(|entry| entry.checksum)
}

fn backing_object(jir: &LinkJir) -> Option<&Object> {
    match jir {
        LinkJir::Encoded { object, .. } => Some(object.as_ref()),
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

fn hash_str(hasher: &mut Hasher128, s: &str) {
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

/// Deterministic digest of every [`Opts`], `PassGroup`, and `RCGJS_JIR_PASSES` setting that can
/// affect partitioned lowering, optimization, AST rewriting, local shortening, source maps, or JS
/// printing.
pub(crate) fn opts_hash(opts: &Opts) -> Hash128 {
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.partition.opts.v2\0");
    let emit_bytes = postcard::to_allocvec(&opts.emit)
        .expect("postcard serialization of EmitOpts is infallible");
    hash_bytes(&mut hasher, &emit_bytes);
    let link_tuple = (
        opts.link.structure,
        opts.link.queue,
        opts.link.comments,
        opts.link.source_map,
        opts.link.minify,
        opts.link.ecma_target,
        opts.link.str_repr,
        opts.link.lane_classes,
        opts.link.profile,
        opts.link.boundary_checks,
        opts.link.optimizer,
        opts.use_thin_lto(),
        opts.use_fast_dev(),
        opts.is_esm(),
        opts.runtime_mode(),
    );
    let link_bytes = postcard::to_allocvec(&link_tuple)
        .expect("postcard serialization of lowering opts is infallible");
    hash_bytes(&mut hasher, &link_bytes);
    for &group in PassGroup::ALL {
        hasher.write(&[u8::from(group.is_disabled())]);
    }
    match std::env::var("RCGJS_JIR_PASSES") {
        Ok(passes) => {
            hasher.write(&[1]);
            hash_str(&mut hasher, &passes);
        }
        Err(_) => hasher.write(&[0]),
    }
    hasher.finish()
}

/// Alias for [`opts_hash`] shared with `link/thin_lto`.
pub(crate) fn compute_opts_hash(opts: &Opts) -> Hash128 {
    opts_hash(opts)
}

/// Computes a partition's plan-independent `content_key` using ONLY S2 summaries, S1/S5 section
/// checksums, and baseline text (ZERO JIR body decoding or S1 interns decompression).
pub(crate) fn compute_content_key(
    pid: &PartitionId,
    item_names: &[JsName],
    table: &BTreeMap<JsName, LinkItem>,
    opts: &Opts,
    opts_digest: Hash128,
) -> Hash128 {
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.partition.content.v1\0");
    hasher.write(&exe_fingerprint().to_bytes());
    hasher.write(&opts_digest.to_bytes());
    hash_str(&mut hasher, &pid.crate_name);
    hasher.write(&[pid.bucket]);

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
        hash_item_summary_and_sections(&mut hasher, item, needs_origins(opts), true);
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
        let kind_bytes =
            postcard::to_allocvec(&dep.kind).expect("ItemKind serialization is infallible");
        hash_bytes(&mut hasher, &kind_bytes);
        hash_str(&mut hasher, &dep.crate_name);
        let linkage_bytes =
            postcard::to_allocvec(&dep.linkage).expect("Linkage serialization is infallible");
        hash_bytes(&mut hasher, &linkage_bytes);
        hash_item_summary_and_sections(&mut hasher, dep, false, false);
        if dep.kind == ItemKind::Const || !dep.jir.has_body() {
            hash_str(&mut hasher, &dep.js);
        }
    }

    hasher.finish()
}

pub(crate) fn hash_item_summary_and_sections(
    hasher: &mut Hasher128,
    item: &LinkItem,
    include_origins: bool,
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
            if include_origins {
                let origin_bytes = postcard::to_allocvec(&summary.origin_blob())
                    .expect("BlobRef serialization is infallible");
                hash_bytes(hasher, &origin_bytes);
            }
        }
        None => hasher.write(&[0]),
    }
    // Pin S1 interns checksum (and S5 origins checksum when source maps are enabled) without
    // decompressing S1/S5, so struct field renames or layout edits invalidate affected CGUs.
    let obj = backing_object(&item.jir);
    hash_opt_hash(
        hasher,
        obj.and_then(|o| section_checksum(o, SectionId::Interns)),
    );
    if include_origins {
        hash_opt_hash(
            hasher,
            obj.and_then(|o| section_checksum(o, SectionId::Origins)),
        );
    }
}

/// Computes a partition's final `full_key` combining its `content_key`, the active [`GlobalPlan`],
/// and any optional `TypeId`-folding epoch.
pub(crate) fn compute_full_key(
    content_key: Hash128,
    plan: &GlobalPlan,
    type_id_epoch: Option<Hash128>,
) -> Hash128 {
    let mut hasher = Hasher128::new();
    match plan {
        GlobalPlan::Baseline(bp) => {
            hasher.write(b"mires.partition.full.baseline.v1\0");
            hasher.write(&content_key.to_bytes());
            hasher.write(&[
                u8::from(bp.fat_str),
                u8::from(bp.track_panic_unwind),
                u8::from(bp.bstr_bytes_enabled),
                match bp.ecma_target {
                    EcmaTarget::Es2018 => 0,
                    EcmaTarget::Latest => 1,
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
            hasher.write(b"mires.partition.full.thin_lto.v1\0");
            hasher.write(&content_key.to_bytes());
            let bv_tag = match tp.byte_views {
                crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar => 0u8,
                crate::analysis::byte_views::ByteViewPlan::DirectInline => 1u8,
                crate::analysis::byte_views::ByteViewPlan::RawByteDerefs => 2u8,
            };
            hasher.write(&[
                u8::from(tp.fat_str),
                u8::from(tp.track_panic_unwind),
                bv_tag,
                u8::from(tp.heap.typed_heap_enabled),
                u8::from(tp.heap.native_vec_enabled),
                u8::from(tp.heap.native_string_enabled),
                u8::from(tp.heap.any_boxed),
            ]);
            hash_opt_hash(&mut hasher, type_id_epoch);
        }
    }
    hasher.finish()
}

fn compute_program_strprov_key(partition_keys: &[(PartitionId, Hash128)], opts: &Opts) -> Hash128 {
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.partition.strprov.v1\0");
    hasher.write(&exe_fingerprint().to_bytes());
    hasher.write(&[match opts.link.str_repr {
        crate::opts::StrRepr::Utf16 => 0,
        crate::opts::StrRepr::Bytes => 1,
    }]);
    let mut roots: Vec<&str> = opts.link.roots.iter().map(String::as_str).collect();
    roots.sort_unstable();
    hasher.write(&(roots.len() as u64).to_le_bytes());
    for root in roots {
        hash_str(&mut hasher, root);
    }
    hasher.write(&(partition_keys.len() as u64).to_le_bytes());
    for (pid, content_key) in partition_keys {
        hash_str(&mut hasher, &pid.crate_name);
        hasher.write(&[pid.bucket]);
        hasher.write(&content_key.to_bytes());
    }
    hasher.finish()
}

// -------------------------------------------------------------------------------------------
// Per-function metadata scanners (shared by Stage 1 & Stage 2)
// -------------------------------------------------------------------------------------------

/// Exact per-function predicate matching `opt::prune_invoke::program_uses_js_panic_error`.
pub(crate) fn func_uses_js_panic_error(func: &Func, interns: &Interns) -> bool {
    func.blocks.iter().any(|block| {
        block.all_ops().any(|op| {
            let OpKind::Call { callee, .. } = &op.kind else {
                return false;
            };
            match callee {
                RCallee::Runtime { member, .. } => {
                    interns.str(*member) == Some(RtHelper::JsPanicError.js_name())
                }
                RCallee::Foreign { symbol, .. } => {
                    interns.str(*symbol) == Some(RtHelper::JsPanicError.js_name())
                }
                _ => false,
            }
        })
    })
}

/// Whether `func` directly contains a pointer-provenance observing operation.
pub(crate) fn func_has_local_str_prov_op(func: &Func, interns: &Interns) -> bool {
    let types = &interns.types;
    func.blocks.iter().any(|block| {
        block.all_ops().any(|op| match &op.kind {
            OpKind::Cast {
                kind: CastKind::PointerExposeProvenance | CastKind::Transmute,
                ..
            } => true,
            OpKind::Binary { op: bop, ty, .. }
                if matches!(
                    bop,
                    BinaryOp::Eq
                        | BinaryOp::Ne
                        | BinaryOp::Lt
                        | BinaryOp::Le
                        | BinaryOp::Gt
                        | BinaryOp::Ge
                        | BinaryOp::Cmp
                ) && matches!(
                    types.get(types.peeled(*ty)).map(|d| &d.kind),
                    Some(TypeKind::RawPointer { .. })
                ) =>
            {
                true
            }
            OpKind::Intrinsic { name, .. } => matches!(
                interns.str(*name),
                Some("ptr_offset_from" | "ptr_offset_from_unsigned" | "sub_ptr" | "transmute")
            ),
            _ => false,
        })
    })
}

fn type_reaches_str_or_raw_ptr(types: &TypeTable, root: TypeId) -> bool {
    let mut visited: BTreeSet<TypeId> = BTreeSet::new();
    let mut stack: Vec<TypeId> = vec![root];
    while let Some(ty) = stack.pop() {
        let peeled = types.peeled(ty);
        if !visited.insert(peeled) {
            continue;
        }
        let Some(desc) = types.get(peeled) else {
            return true;
        };
        if desc.candidate() == RepresentationCandidate::String {
            return true;
        }
        match &desc.kind {
            TypeKind::Str | TypeKind::RawPointer { .. } | TypeKind::Dynamic { .. } => return true,
            TypeKind::Slice(elem) => {
                if types.byte_element(*elem) {
                    return true;
                }
                stack.push(*elem);
            }
            TypeKind::Reference { pointee, .. } => stack.push(*pointee),
            TypeKind::Array { element, .. } => stack.push(*element),
            TypeKind::Tuple(elems) => stack.extend(elems.iter().copied()),
            TypeKind::Closure { upvars, .. } => stack.extend(upvars.iter().copied()),
            TypeKind::Coroutine(coro) => {
                stack.extend(coro.upvars.iter().copied());
                stack.extend(coro.saved_locals.iter().map(|saved| saved.ty));
            }
            TypeKind::CoroutineClosure { upvars, .. } => stack.extend(upvars.iter().copied()),
            TypeKind::Adt { kind, args, .. } => match kind {
                AdtKind::Opaque => return true,
                AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                    stack.extend(fields.iter().map(|f| f.ty));
                }
                AdtKind::Enum { variants, .. } => {
                    if variants.is_empty() {
                        stack.extend(args.iter().copied());
                    } else {
                        for v in variants {
                            stack.extend(v.fields.iter().map(|f| f.ty));
                        }
                    }
                }
            },
            _ => {}
        }
    }
    false
}

/// Conservative sound check: returns `false` only when `item`/`func` cannot trigger `&str`
/// pointer/offset provenance under any external callee summary.
pub(crate) fn func_has_non_std_str_prov_sink(
    item: &LinkItem,
    func: &Func,
    interns: &Interns,
) -> bool {
    if item.crate_name == "core" || item.crate_name == "alloc" {
        return false;
    }
    if func_has_local_str_prov_op(func, interns) {
        return true;
    }
    let types = &interns.types;
    let mut checked: BTreeSet<TypeId> = BTreeSet::new();
    for val in func.values.iter() {
        let peeled = types.peeled(val.ty);
        if checked.insert(peeled) && type_reaches_str_or_raw_ptr(types, peeled) {
            return true;
        }
    }
    for cell in func.cells.iter() {
        let peeled = types.peeled(cell.ty);
        if checked.insert(peeled) && type_reaches_str_or_raw_ptr(types, peeled) {
            return true;
        }
    }
    false
}

fn const_tree_has_type_id(root: &ConstTree) -> bool {
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        match node {
            ConstTree::Global {
                target: GlobalReference::Type(_),
                ..
            } => return true,
            ConstTree::Reference(inner) => stack.push(inner),
            ConstTree::Aggregate(fields) | ConstTree::Variant { fields, .. } => {
                stack.extend(fields.iter());
            }
            _ => {}
        }
    }
    false
}

/// Whether `func` directly mentions a `TypeId` constant, intrinsic, or comparison helper.
pub(crate) fn func_uses_type_id(func: &Func, interns: &Interns) -> bool {
    func.blocks.iter().any(|block| {
        block.all_ops().any(|op| match &op.kind {
            OpKind::Const(tree) => const_tree_has_type_id(tree),
            OpKind::Intrinsic { name, .. } => {
                matches!(interns.str(*name), Some("type_id" | "type_id_eq"))
            }
            OpKind::Call {
                semantic: CallSemantic::Standard(std_op),
                ..
            } => std_op.is_type_id_cmp(),
            _ => false,
        })
    })
}

/// Whether `func` is a 0-arg candidate that `opt::type_id_fold` can summarize to a constant
/// `bool` or `TypeId`.
pub(crate) fn func_is_zero_arg_bool_or_tid(func: &Func, interns: &Interns) -> bool {
    if !func.params().is_empty() {
        return false;
    }
    let peeled = interns.types.peeled(func.sig.result);
    matches!(
        interns.types.get(peeled).map(|d| &d.kind),
        Some(TypeKind::Bool | TypeKind::Adt { .. })
    )
}

/// Computes [`ItemMetaFacts`] for one built function.
pub(crate) fn compute_item_meta_facts(
    item: &LinkItem,
    func: &Func,
    interns: &Interns,
) -> ItemMetaFacts {
    ItemMetaFacts {
        uses_js_panic_error: func_uses_js_panic_error(func, interns),
        has_non_std_str_prov_sink: func_has_non_std_str_prov_sink(item, func, interns),
        uses_type_id: func_uses_type_id(func, interns),
        has_zero_arg_bool_or_tid: func_is_zero_arg_bool_or_tid(func, interns),
    }
}

/// Computes [`ItemMetaFacts`] directly from JIR-S [`rcgjs_object::jir::semantic::FnBody`] for
/// functions eligible for `fast_dev` lowering, avoiding SSA construction.
pub(crate) fn compute_fn_body_meta_facts(
    item: &LinkItem,
    body: &rcgjs_object::jir::semantic::FnBody,
    interns: &Interns,
) -> ItemMetaFacts {
    use rcgjs_object::jir::semantic::{
        Callee, Constant, Operand, OperandKind, Rvalue, StatementKind,
    };

    let operand_uses_type_id = |op: &Operand| match &op.kind {
        OperandKind::Constant(Constant::Pointer {
            target: GlobalReference::Type(_),
            ..
        }) => true,
        OperandKind::Constant(Constant::Memory(tree)) => const_tree_has_type_id(tree),
        _ => false,
    };

    let mut uses_js_panic_error = false;
    let mut uses_type_id = false;
    for block in &body.blocks {
        for stmt in &block.statements {
            if let StatementKind::Assign { value, .. } = &stmt.kind {
                match value {
                    Rvalue::Use(op)
                    | Rvalue::Unary { value: op, .. }
                    | Rvalue::Cast { value: op, .. }
                    | Rvalue::Repeat { value: op, .. }
                    | Rvalue::WrapUnsafeBinder(op) => {
                        uses_type_id |= operand_uses_type_id(op);
                    }
                    Rvalue::Binary { left, right, .. } => {
                        uses_type_id |= operand_uses_type_id(left);
                        uses_type_id |= operand_uses_type_id(right);
                    }
                    Rvalue::Aggregate { operands, .. } => {
                        for op in operands {
                            uses_type_id |= operand_uses_type_id(op);
                        }
                    }
                    _ => {}
                }
            }
        }
        if let Terminator::Call(call) = &block.terminator {
            match &call.callee {
                Callee::Runtime { member, .. } => {
                    if interns.str(*member) == Some(RtHelper::JsPanicError.js_name()) {
                        uses_js_panic_error = true;
                    }
                }
                Callee::Foreign { symbol, .. } => {
                    if interns.str(*symbol) == Some(RtHelper::JsPanicError.js_name()) {
                        uses_js_panic_error = true;
                    }
                }
                Callee::Intrinsic { name, .. } => {
                    if matches!(interns.str(*name), Some("type_id" | "type_id_eq")) {
                        uses_type_id = true;
                    }
                }
                _ => {}
            }
            if let CallSemantic::Standard(std_op) = call.semantic {
                uses_type_id |= std_op.is_type_id_cmp();
            }
            for arg in &call.arguments {
                uses_type_id |= operand_uses_type_id(arg);
            }
        }
    }

    let has_non_std_str_prov_sink = if item.crate_name == "core" || item.crate_name == "alloc" {
        false
    } else {
        let types = &interns.types;
        let mut checked: BTreeSet<TypeId> = BTreeSet::new();
        body.locals.iter().any(|local| {
            let peeled = types.peeled(local.ty);
            checked.insert(peeled) && type_reaches_str_or_raw_ptr(types, peeled)
        })
    };

    let has_zero_arg_bool_or_tid = body.signature.arguments.is_empty()
        && matches!(
            interns
                .types
                .get(interns.types.peeled(body.signature.result))
                .map(|d| &d.kind),
            Some(TypeKind::Bool | TypeKind::Adt { .. })
        );

    ItemMetaFacts {
        uses_js_panic_error,
        has_non_std_str_prov_sink,
        uses_type_id,
        has_zero_arg_bool_or_tid,
    }
}

/// Whether `body` forces [`crate::runtime_emit::BoxSymMode::NonEnumerable`] (mirrors
/// `link/emit.rs::select_box_sym_mode`).
pub(crate) fn body_needs_box_sym_non_enum(body: Option<&Body>) -> bool {
    let Some(body) = body else {
        return false;
    };
    if matches!(
        body.semantic(),
        Some(BodySemantic::JsMarshalToJs | BodySemantic::JsExportOut)
    ) {
        return true;
    }
    body.as_fn().is_some_and(|fn_body| {
        fn_body.blocks.iter().any(|block| {
            matches!(
                &block.terminator,
                Terminator::Call(call)
                    if matches!(
                        call.semantic,
                        CallSemantic::Host(HostPayload::Block(_) | HostPayload::Extern(_))
                    )
            )
        })
    })
}

// -------------------------------------------------------------------------------------------
// Move-consumed Stage 1 → Stage 2 → Stage 3 pipeline (AGENTS.md Pattern 1)
// -------------------------------------------------------------------------------------------

/// Entry point for [`GlobalPlan::Baseline`] partitioned caching.
pub(crate) fn run_baseline(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    opts: &Opts,
    cache_dir: &Path,
    runner: &dyn BaselineLowerer,
) -> BaselineRunResult {
    let _total_scope = crate::profile::scope("partition.total");
    PartitionedSession::new(dcx, table, reachable, opts, cache_dir)
        .plan_stage1(runner)
        .execute_stage2(runner)
        .splice_stage3()
}

struct PartitionRecord {
    slice: GlobalPlanSlice,
    offered_items: Vec<JsName>,
    meta: Option<PartitionMeta>,
    /// `Some(b)` when every reachable item carries a valid `ThinSummary`, giving an exact
    /// S2-level `HAS_TYPE_ID` predicate without needing `PartitionMeta`. `None` falls back to
    /// `PartitionMeta::uses_type_id`.
    thin_uses_type_id: Option<bool>,
}

struct PartitionedSession<'a> {
    dcx: &'a Sink,
    table: &'a mut BTreeMap<JsName, LinkItem>,
    reachable: Vec<JsName>,
    opts: &'a Opts,
    cache: PartitionCache,
}

struct Stage1Planned<'a> {
    dcx: &'a Sink,
    table: &'a mut BTreeMap<JsName, LinkItem>,
    reachable: Vec<JsName>,
    opts: &'a Opts,
    cache: PartitionCache,
    plan: BaselinePlan,
    bigint_names: Option<BigIntNames>,
    partitions: Vec<PartitionRecord>,
    pre_built_funcs: Option<BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>>,
    need_type_id_fold: bool,
}

struct Stage2Executed<'a> {
    dcx: &'a Sink,
    table: &'a mut BTreeMap<JsName, LinkItem>,
    reachable: Vec<JsName>,
    opts: &'a Opts,
    plan: BaselinePlan,
    bigint_names: Option<BigIntNames>,
    bstr_const_items_pending: Vec<LinkItem>,
    all_bigints: BTreeSet<String>,
    outcomes: BTreeMap<JsName, BaselineItemOutcome>,
    added_items: bool,
    had_misses: bool,
}

impl<'a> PartitionedSession<'a> {
    fn new(
        dcx: &'a Sink,
        table: &'a mut BTreeMap<JsName, LinkItem>,
        reachable: &[JsName],
        opts: &'a Opts,
        cache_dir: &Path,
    ) -> Self {
        Self {
            dcx,
            table,
            reachable: reachable.to_vec(),
            opts,
            cache: PartitionCache::new(cache_dir.to_path_buf()),
        }
    }

    /// Stage 1: partition reachable items, compute `content_key`s from S2 summaries, load
    /// `PartitionMeta` and `ProgramStrProvHint`, and determine [`BaselinePlan`].
    fn plan_stage1(mut self, runner: &dyn BaselineLowerer) -> Stage1Planned<'a> {
        let _scope = crate::profile::scope("partition.stage1");
        let opts_digest = compute_opts_hash(self.opts);
        let bigint_names = if self.opts.link.ecma_target == EcmaTarget::Es2018 {
            BigIntNames::allocate(self.table, &[])
        } else {
            None
        };
        let bigint_prefix = bigint_names.as_ref().map(BigIntNames::ok);
        let bstr_bytes_enabled = crate::lower::bstr::enabled_for(self.opts);

        let mut raw_partitions: Vec<(PartitionId, Vec<JsName>)> =
            partition_items(self.table, &self.reachable)
                .into_iter()
                .collect();
        let mut content_keys = crate::profile::time("partition.keys", || {
            let table: &BTreeMap<JsName, LinkItem> = self.table;
            let opts = self.opts;
            crate::par::map(&raw_partitions, |(pid, names)| {
                compute_content_key(pid, names, table, opts, opts_digest)
            })
        });
        let mut metas = load_partition_metas(
            &self.cache,
            &raw_partitions,
            &content_keys,
            self.table,
            self.opts,
        );

        let str_prov_mode = str_provenance::env_mode();
        let prog_key = compute_program_strprov_key(
            &raw_partitions
                .iter()
                .zip(&content_keys)
                .map(|((pid, _), &k)| (pid.clone(), k))
                .collect::<Vec<_>>(),
            self.opts,
        );
        let hint_fat_str = (str_prov_mode == StrProvenanceMode::Auto)
            .then(|| self.cache.read_strprov_hint(prog_key))
            .flatten()
            .map(|h| h.fat_str);

        // Fast S2 `ThinSummary` whole-program summary scan (zero body decoding / zero S1 inflation)
        // resolves `fat_str = false`, `track_panic_unwind`, and `uses_type_id` in ~2 ms whenever
        // every reachable item with a body carries a valid `ThinSummary`.
        let core_and_alloc_ids = discover_core_and_alloc_crate_ids(self.table);
        let str_prov_debug =
            std::env::var_os("RCGJS_STR_PROV_DEBUG").is_some_and(|v| !v.is_empty() && v != "0");
        let mut str_prov_debug_shown = 0usize;
        let mut all_valid_thin = true;
        let mut thin_any_panic_error = false;
        let mut thin_any_non_std_str_prov_sink = false;
        let mut thin_any_type_id = false;
        for name in &self.reachable {
            let Some(item) = self.table.get(name) else {
                all_valid_thin = false;
                break;
            };
            if !item.jir.has_body() {
                continue;
            }
            let Some(thin) = item
                .jir
                .summary()
                .and_then(rcgjs_object::jir::summary::ItemSummary::thin)
                .filter(|t| t.format == rcgjs_object::jir::summary::THIN_SUMMARY_FORMAT)
            else {
                if str_prov_debug {
                    eprintln!(
                        "[part-str-prov] missing thin summary on crate={} name={} path={}",
                        item.crate_name,
                        name.as_str(),
                        item.debug_path
                    );
                }
                all_valid_thin = false;
                break;
            };
            let flags = thin.flags;
            thin_any_panic_error |=
                flags.contains(rcgjs_object::jir::summary::ThinFlags::USES_JS_PANIC_ERROR);
            if !is_core_or_alloc_item(item, &core_and_alloc_ids) {
                let sink = flags.contains(rcgjs_object::jir::summary::ThinFlags::HAS_STR_PROV_SINK);
                if sink && str_prov_debug && str_prov_debug_shown < 25 {
                    str_prov_debug_shown += 1;
                    let cid = item
                        .jir
                        .summary()
                        .and_then(|s| s.key.item)
                        .map(|id| id.definition.crate_id);
                    eprintln!(
                        "[part-str-prov] sink #{str_prov_debug_shown}: crate={} cid={cid:?} name={} path={}",
                        item.crate_name,
                        name.as_str(),
                        item.debug_path
                    );
                }
                thin_any_non_std_str_prov_sink |= sink;
            }
            thin_any_type_id |= flags.contains(rcgjs_object::jir::summary::ThinFlags::HAS_TYPE_ID);
        }
        if str_prov_debug {
            eprintln!(
                "[part-str-prov] summary: all_valid_thin={all_valid_thin} any_sink={thin_any_non_std_str_prov_sink} any_type_id={thin_any_type_id} core_and_alloc_ids={core_and_alloc_ids:?}"
            );
        }

        // On incremental warm edits (some partitions cached, some edited), probe ONLY the edited
        // partitions' metadata when S2 summaries cannot already answer Stage 1 directly.
        let thin_resolves_stage1 = all_valid_thin
            && !thin_any_type_id
            && (str_prov_mode != StrProvenanceMode::Auto || !thin_any_non_std_str_prov_sink);
        if !thin_resolves_stage1
            && metas.iter().any(Option::is_some)
            && metas.iter().any(Option::is_none)
        {
            probe_missing_metas_incremental(
                &mut self,
                &raw_partitions,
                &content_keys,
                &mut metas,
                runner,
            );
        }

        let all_have_meta = metas.iter().all(Option::is_some);
        let any_meta_sink = metas
            .iter()
            .any(|m| m.is_some_and(|meta| meta.has_non_std_str_prov_sink));
        let any_meta_direct_demand = metas
            .iter()
            .any(|m| m.is_some_and(|meta| meta.direct_str_prov_demand));

        let fast_fat_str: Option<bool> = match str_prov_mode {
            StrProvenanceMode::Fat => Some(true),
            StrProvenanceMode::Off => Some(false),
            StrProvenanceMode::Auto => {
                if all_valid_thin && !thin_any_non_std_str_prov_sink {
                    Some(false)
                } else if let Some(fat) = hint_fat_str {
                    Some(fat)
                } else if all_have_meta && !any_meta_sink {
                    Some(false)
                } else if any_meta_direct_demand {
                    Some(true)
                } else {
                    None
                }
            }
        };

        let (fat_str, track_panic_unwind, pre_built_funcs) = if let Some(fat_str) = fast_fat_str {
            if str_prov_mode == StrProvenanceMode::Auto
                && hint_fat_str.is_none()
                && ((all_valid_thin && !thin_any_non_std_str_prov_sink)
                    || (all_have_meta && !any_meta_sink))
            {
                write_strprov_hint_best_effort(&self.cache, prog_key, false);
            }
            let track_panic_unwind = if all_valid_thin {
                thin_any_panic_error
            } else {
                resolve_track_panic_unwind_fast(&mut self, &raw_partitions, &metas, runner)
            };
            (fat_str, track_panic_unwind, None)
        } else {
            let full_outcome = run_stage1_full_analysis(
                &mut self,
                &mut raw_partitions,
                &mut content_keys,
                opts_digest,
                str_prov_mode,
                runner,
            );
            metas = full_outcome.metas;
            (
                full_outcome.fat_str,
                full_outcome.track_panic_unwind,
                Some(full_outcome.funcs),
            )
        };

        let type_id_epoch = if all_valid_thin && !thin_any_type_id {
            None
        } else {
            compute_type_id_epoch(&raw_partitions, &content_keys, &metas)
        };
        let need_type_id_fold = if all_valid_thin && !thin_any_type_id {
            false
        } else {
            type_id_epoch.is_some() || metas.iter().any(Option::is_none)
        };

        let baseline_plan = BaselinePlan {
            fat_str,
            track_panic_unwind,
            ecma_target: self.opts.link.ecma_target,
            bigint_prefix,
            bstr_bytes_enabled,
        };
        let global_plan = GlobalPlan::Baseline(baseline_plan.clone());

        let partitions: Vec<PartitionRecord> = raw_partitions
            .into_iter()
            .zip(content_keys)
            .zip(metas)
            .map(|(((pid, all_items), content_key), meta)| {
                let offered_items: Vec<JsName> = all_items
                    .iter()
                    .filter(|name| {
                        self.table
                            .get(*name)
                            .is_some_and(|item| is_offered_item(item, self.opts))
                    })
                    .cloned()
                    .collect();
                let thin_uses_type_id = all_valid_thin.then(|| {
                    all_items.iter().any(|name| {
                        self.table
                            .get(name)
                            .and_then(|item| item.jir.summary())
                            .and_then(rcgjs_object::jir::summary::ItemSummary::thin)
                            .is_some_and(|thin| {
                                thin.flags
                                    .contains(rcgjs_object::jir::summary::ThinFlags::HAS_TYPE_ID)
                            })
                    })
                });
                let part_uses_type_id =
                    thin_uses_type_id.unwrap_or_else(|| meta.is_none_or(|m| m.uses_type_id));
                let part_epoch = part_uses_type_id.then_some(type_id_epoch).flatten();
                let full_key = compute_full_key(content_key, &global_plan, part_epoch);
                PartitionRecord {
                    slice: GlobalPlanSlice {
                        partition: pid,
                        content_key,
                        full_key,
                    },
                    offered_items,
                    meta,
                    thin_uses_type_id,
                }
            })
            .collect();

        Stage1Planned {
            dcx: self.dcx,
            table: self.table,
            reachable: self.reachable,
            opts: self.opts,
            cache: self.cache,
            plan: baseline_plan,
            bigint_names,
            partitions,
            pre_built_funcs,
            need_type_id_fold,
        }
    }
}

fn load_partition_metas(
    cache: &PartitionCache,
    raw_partitions: &[(PartitionId, Vec<JsName>)],
    content_keys: &[Hash128],
    table: &BTreeMap<JsName, LinkItem>,
    opts: &Opts,
) -> Vec<Option<PartitionMeta>> {
    crate::profile::time("partition.meta_read", || {
        let pairs: Vec<(bool, Hash128)> = raw_partitions
            .iter()
            .zip(content_keys)
            .map(|((_, names), &key)| {
                let has_offered = names
                    .iter()
                    .any(|n| table.get(n).is_some_and(|it| is_offered_item(it, opts)));
                (has_offered, key)
            })
            .collect();
        crate::par::map(&pairs, |&(has_offered, key)| {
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
        })
    })
}

fn probe_missing_metas_incremental(
    session: &mut PartitionedSession<'_>,
    raw_partitions: &[(PartitionId, Vec<JsName>)],
    content_keys: &[Hash128],
    metas: &mut [Option<PartitionMeta>],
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
    for (idx, ((_, names), &content_key)) in raw_partitions.iter().zip(content_keys).enumerate() {
        if metas[idx].is_some() {
            continue;
        }
        let mut uses_js_panic_error = false;
        let mut has_non_std_str_prov_sink = false;
        let mut uses_type_id = false;
        let mut has_zero_arg_bool_or_tid = false;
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
                    uses_js_panic_error |= facts.uses_js_panic_error;
                    has_non_std_str_prov_sink |= facts.has_non_std_str_prov_sink;
                    uses_type_id |= facts.uses_type_id;
                    has_zero_arg_bool_or_tid |= facts.has_zero_arg_bool_or_tid;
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
                uses_js_panic_error,
                has_non_std_str_prov_sink,
                direct_str_prov_demand: false,
                uses_type_id,
                has_zero_arg_bool_or_tid,
            });
        }
    }
}

fn write_strprov_hint_best_effort(cache: &PartitionCache, prog_key: Hash128, fat_str: bool) {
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
    metas: Vec<Option<PartitionMeta>>,
    funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
}

fn run_stage1_full_analysis(
    session: &mut PartitionedSession<'_>,
    raw_partitions: &mut Vec<(PartitionId, Vec<JsName>)>,
    content_keys: &mut Vec<Hash128>,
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
        *content_keys = crate::par::map(raw_partitions, |(pid, names)| {
            compute_content_key(pid, names, table, opts, opts_digest)
        });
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

    let computed_metas: Vec<Option<PartitionMeta>> = raw_partitions
        .iter()
        .zip(content_keys.iter())
        .map(|((_, names), &content_key)| {
            let mut uses_js_panic_error = false;
            let mut has_non_std_str_prov_sink = false;
            let mut direct_str_prov_demand = false;
            let mut uses_type_id = false;
            let mut has_zero_arg_bool_or_tid = false;
            for name in names {
                let Some(item) = session.table.get(name) else {
                    continue;
                };
                let (Some(Ok(func)), Some(interns)) = (full.funcs.get(name), item.jir.interns())
                else {
                    continue;
                };
                let facts = compute_item_meta_facts(item, func, interns);
                uses_js_panic_error |= facts.uses_js_panic_error;
                has_non_std_str_prov_sink |= facts.has_non_std_str_prov_sink;
                uses_type_id |= facts.uses_type_id;
                has_zero_arg_bool_or_tid |= facts.has_zero_arg_bool_or_tid;
                if full.trigger_funcs.contains(name) && func_has_local_str_prov_op(func, interns) {
                    direct_str_prov_demand = true;
                }
            }
            Some(PartitionMeta {
                schema: PARTITION_CACHE_SCHEMA,
                content_key,
                uses_js_panic_error,
                has_non_std_str_prov_sink,
                direct_str_prov_demand,
                uses_type_id,
                has_zero_arg_bool_or_tid,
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
    }
    Stage1FullOutcome {
        fat_str: full.fat_str,
        track_panic_unwind: full.track_panic_unwind,
        metas: computed_metas,
        funcs: full.funcs,
    }
}

fn compute_type_id_epoch(
    raw_partitions: &[(PartitionId, Vec<JsName>)],
    content_keys: &[Hash128],
    metas: &[Option<PartitionMeta>],
) -> Option<Hash128> {
    let any_uses_type_id = metas
        .iter()
        .any(|m| m.is_some_and(|meta| meta.uses_type_id));
    if !any_uses_type_id {
        return None;
    }
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.partition.type_id_epoch.v1\0");
    for (((pid, _), &key), meta) in raw_partitions.iter().zip(content_keys).zip(metas) {
        if meta.is_none_or(|m| m.uses_type_id || m.has_zero_arg_bool_or_tid) {
            hash_str(&mut hasher, &pid.crate_name);
            hasher.write(&[pid.bucket]);
            hasher.write(&key.to_bytes());
        }
    }
    Some(hasher.finish())
}

fn compute_type_id_epoch_for_records(
    partitions: &[PartitionRecord],
    metas: &[Option<PartitionMeta>],
) -> Option<Hash128> {
    let any_uses_type_id = metas
        .iter()
        .any(|m| m.is_some_and(|meta| meta.uses_type_id));
    if !any_uses_type_id {
        return None;
    }
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.partition.type_id_epoch.v1\0");
    for (record, meta) in partitions.iter().zip(metas) {
        if meta.is_none_or(|m| m.uses_type_id || m.has_zero_arg_bool_or_tid) {
            hash_str(&mut hasher, &record.slice.partition.crate_name);
            hasher.write(&[record.slice.partition.bucket]);
            hasher.write(&record.slice.content_key.to_bytes());
        }
    }
    Some(hasher.finish())
}

fn resolve_track_panic_unwind_fast(
    session: &mut PartitionedSession<'_>,
    raw_partitions: &[(PartitionId, Vec<JsName>)],
    metas: &[Option<PartitionMeta>],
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
    for ((_, names), meta) in raw_partitions.iter().zip(metas) {
        if meta.is_some() {
            continue;
        }
        for name in names {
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
        .any(|facts| facts.is_some_and(|m| m.uses_js_panic_error))
}

struct HitSpliceState {
    outcomes: BTreeMap<JsName, BaselineItemOutcome>,
    all_bigints: BTreeSet<String>,
    hit_synth_names: BTreeSet<JsName>,
    hit_extra_refs: Vec<JsName>,
    miss_indices: Vec<usize>,
    added_items: bool,
}

impl<'a> Stage1Planned<'a> {
    /// Stage 2: look up every partition in parallel, splice cache hits directly into `table`
    /// without decoding their bodies or S1 interns, lower only cache-miss partitions, and persist
    /// clean miss partitions atomically.
    fn execute_stage2(mut self, runner: &dyn BaselineLowerer) -> Stage2Executed<'a> {
        let _scope = crate::profile::scope("partition.stage2");
        let part_lookups = lookup_cached_partitions(&self.cache, &self.partitions);

        let mut defined: BTreeSet<JsName> = self.table.keys().cloned().collect();
        let mut live: BTreeSet<JsName> = self.reachable.iter().cloned().collect();

        // Rewrite `loc$h*` and prepare `bs$h*` items identically to `prepare_synthetic_names`
        // before installing HIT items or lowering MISS partitions.
        let bstr_const_items = prepare_bstr_const_items(
            self.table,
            &mut defined,
            &mut live,
            self.opts,
            self.plan.fat_str,
        );

        let mut spliced = splice_hit_partitions(
            self.table,
            &mut defined,
            &mut live,
            &self.partitions,
            part_lookups,
        );
        let extra_miss_offered = collect_extra_hit_misses(
            self.table,
            &mut self.reachable,
            &mut live,
            &spliced.outcomes,
            std::mem::take(&mut spliced.hit_extra_refs),
            self.opts,
        );

        let had_misses = !spliced.miss_indices.is_empty() || !extra_miss_offered.is_empty();
        if !had_misses {
            return Stage2Executed {
                dcx: self.dcx,
                table: self.table,
                reachable: self.reachable,
                opts: self.opts,
                plan: self.plan,
                bigint_names: self.bigint_names,
                bstr_const_items_pending: bstr_const_items,
                all_bigints: spliced.all_bigints,
                outcomes: spliced.outcomes,
                added_items: spliced.added_items,
                had_misses: false,
            };
        }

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
                bstr_const_items,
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
        spliced.outcomes.extend(miss_out.outcomes);

        Stage2Executed {
            dcx: self.dcx,
            table: self.table,
            reachable: self.reachable,
            opts: self.opts,
            plan: self.plan,
            bigint_names: self.bigint_names,
            bstr_const_items_pending: Vec::new(),
            all_bigints: spliced.all_bigints,
            outcomes: spliced.outcomes,
            added_items: spliced.added_items,
            had_misses: true,
        }
    }
}

fn lookup_cached_partitions(
    cache: &PartitionCache,
    partitions: &[PartitionRecord],
) -> Vec<Option<CachedPartition>> {
    crate::profile::time("partition.part_read", || {
        crate::par::map(partitions, |record| {
            if record.offered_items.is_empty() {
                return None;
            }
            let cached = cache.read_partition(record.slice.full_key)?;
            if cached.declined_any || cached.items.len() != record.offered_items.len() {
                return None;
            }
            let names_match = cached
                .items
                .iter()
                .zip(&record.offered_items)
                .all(|(c, expected)| &c.name == expected);
            names_match.then_some(cached)
        })
    })
}

fn splice_hit_partitions(
    table: &mut BTreeMap<JsName, LinkItem>,
    defined: &mut BTreeSet<JsName>,
    live: &mut BTreeSet<JsName>,
    partitions: &[PartitionRecord],
    part_lookups: Vec<Option<CachedPartition>>,
) -> HitSpliceState {
    let mut state = HitSpliceState {
        outcomes: BTreeMap::new(),
        all_bigints: BTreeSet::new(),
        hit_synth_names: BTreeSet::new(),
        hit_extra_refs: Vec::new(),
        miss_indices: Vec::new(),
        added_items: false,
    };

    for (idx, (record, cached_opt)) in partitions.iter().zip(part_lookups).enumerate() {
        if record.offered_items.is_empty() {
            continue;
        }
        match cached_opt {
            Some(cached) => {
                for item_cache in cached.items {
                    let Some(item) = table.get_mut(&item_cache.name) else {
                        continue;
                    };
                    let class = item.jir.summary().map(|s| s.class()).unwrap_or_default();
                    let bytes_baseline = item.js.len();
                    let bytes_jir = item_cache.js.len();
                    let refs_set: BTreeSet<JsName> = item_cache.refs.into_iter().collect();
                    for r in &refs_set {
                        if !live.contains(r) {
                            state.hit_extra_refs.push(r.clone());
                        }
                    }
                    item.js = item_cache.js;
                    item.refs = refs_set;
                    item.map = item_cache.map;
                    if item_cache.dts.is_some() {
                        item.dts = item_cache.dts;
                    }
                    item.zombies = item_cache.zombies.into_iter().map(Into::into).collect();
                    state.all_bigints.extend(item_cache.bigints);
                    state.outcomes.insert(
                        item_cache.name,
                        BaselineItemOutcome::Applied {
                            class,
                            bytes_baseline,
                            bytes_jir,
                            refs_changed: item_cache.refs_changed,
                        },
                    );
                }
                for synth in cached.hoisted_consts {
                    state.hit_synth_names.insert(synth.name.clone());
                    defined.insert(synth.name.clone());
                    live.insert(synth.name.clone());
                    if !table.contains_key(&synth.name) {
                        let refs_set: BTreeSet<JsName> = synth.refs.into_iter().collect();
                        for r in &refs_set {
                            if !live.contains(r) {
                                state.hit_extra_refs.push(r.clone());
                            }
                        }
                        table.insert(
                            synth.name.clone(),
                            LinkItem {
                                name: synth.name,
                                kind: synth.kind,
                                js: synth.js,
                                refs: refs_set,
                                zombies: Vec::new(),
                                linkage: Linkage::internal(),
                                debug_path: synth.debug_path,
                                crate_name: "generated".to_owned(),
                                order: None,
                                map: synth.map,
                                dts: None,
                                optimization: Default::default(),
                                allocator_provider: Default::default(),
                                jir: Default::default(),
                            },
                        );
                        state.added_items = true;
                    }
                }
            }
            None => state.miss_indices.push(idx),
        }
    }
    state
}

fn collect_extra_hit_misses(
    table: &BTreeMap<JsName, LinkItem>,
    reachable: &mut Vec<JsName>,
    live: &mut BTreeSet<JsName>,
    outcomes: &BTreeMap<JsName, BaselineItemOutcome>,
    hit_extra_refs: Vec<JsName>,
    opts: &Opts,
) -> Vec<JsName> {
    // Follow any table item referenced by a cache HIT that wasn't in the initial S2 BFS
    // (e.g. a `#[js_export(default = "...")]` helper referenced by a non-exported codec).
    let mut extra_miss_offered: Vec<JsName> = Vec::new();
    let mut extra_queue: VecDeque<JsName> = hit_extra_refs
        .into_iter()
        .filter(|r| table.contains_key(r) && live.insert(r.clone()))
        .collect();
    while let Some(name) = extra_queue.pop_front() {
        reachable.push(name.clone());
        if let Some(item) = table.get(&name) {
            if is_offered_item(item, opts) && !outcomes.contains_key(&name) {
                extra_miss_offered.push(name.clone());
            }
            for dep in &item.refs {
                if table.contains_key(dep) && live.insert(dep.clone()) {
                    extra_queue.push_back(dep.clone());
                }
            }
        }
    }
    extra_miss_offered
}

fn persist_clean_miss_partitions(
    cache: &PartitionCache,
    table: &BTreeMap<JsName, LinkItem>,
    partitions: &[PartitionRecord],
    miss_indices: &[usize],
    plan: &BaselinePlan,
    miss_out: &MissBatchOutput,
    all_known_synth: &BTreeSet<JsName>,
) {
    let mut final_metas: Vec<Option<PartitionMeta>> =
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
        let mut uses_js_panic_error = false;
        let mut has_non_std_str_prov_sink = false;
        let mut uses_type_id = false;
        let mut has_zero_arg_bool_or_tid = false;
        for name in &record.offered_items {
            if let Some(facts) = miss_out.meta_by_item.get(name) {
                uses_js_panic_error |= facts.uses_js_panic_error;
                has_non_std_str_prov_sink |= facts.has_non_std_str_prov_sink;
                uses_type_id |= facts.uses_type_id;
                has_zero_arg_bool_or_tid |= facts.has_zero_arg_bool_or_tid;
            }
        }
        final_metas[idx] = Some(PartitionMeta {
            schema: PARTITION_CACHE_SCHEMA,
            content_key: record.slice.content_key,
            uses_js_panic_error,
            has_non_std_str_prov_sink,
            direct_str_prov_demand: false,
            uses_type_id,
            has_zero_arg_bool_or_tid,
        });
    }

    let final_type_id_epoch = compute_type_id_epoch_for_records(partitions, &final_metas);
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
            part_synth.insert(
                synth_name.clone(),
                CachedSynthesizedItem {
                    name: synth_name,
                    kind: synth_item.kind,
                    js: synth_item.js.clone(),
                    refs: synth_item.refs.iter().cloned().collect(),
                    map: synth_item.map.clone(),
                    debug_path: synth_item.debug_path.clone(),
                },
            );
        }

        let part_uses_type_id = record.thin_uses_type_id.unwrap_or(meta.uses_type_id);
        let part_epoch = part_uses_type_id.then_some(final_type_id_epoch).flatten();
        let full_key = compute_full_key(record.slice.content_key, &global_plan, part_epoch);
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
    fn splice_stage3(mut self) -> BaselineRunResult {
        let _scope = crate::profile::scope("partition.splice");
        if !self.had_misses {
            if let Some(names) = &self.bigint_names {
                if !self.all_bigints.is_empty() {
                    for constant in names.support(self.opts).into_iter().chain(
                        self.all_bigints
                            .iter()
                            .filter_map(|digits| names.item(digits, self.opts)),
                    ) {
                        match self.table.entry(constant.name.clone()) {
                            std::collections::btree_map::Entry::Vacant(slot) => {
                                slot.insert(constant);
                                self.added_items = true;
                            }
                            std::collections::btree_map::Entry::Occupied(slot) => {
                                self.dcx.err(format!(
                                    "rustc_codegen_js: the BigInt constant hoist allocated the \
                                     name `{}`, which the program already defines; this is a \
                                     compiler bug, please report it",
                                    slot.key().as_str()
                                ));
                            }
                        }
                    }
                }
            }
            for bs_item in self.bstr_const_items_pending {
                if let std::collections::btree_map::Entry::Vacant(slot) =
                    self.table.entry(bs_item.name.clone())
                {
                    slot.insert(bs_item);
                    self.added_items = true;
                }
            }
        }

        // Install `i64_pair` scalar-pair helpers referenced across both HIT and MISS items.
        let referenced: BTreeSet<JsName> = self
            .table
            .values()
            .flat_map(|item| item.refs.iter().cloned())
            .collect();
        let existing: BTreeSet<JsName> = self.table.keys().cloned().collect();
        let helper_items = crate::lower::js::i64_pair::needed_helper_items(&referenced, &existing);
        if !helper_items.is_empty() {
            self.added_items = true;
            for helper in helper_items {
                if let std::collections::btree_map::Entry::Vacant(slot) =
                    self.table.entry(helper.name.clone())
                {
                    slot.insert(helper);
                }
            }
        }

        // Ensure `link/facades.rs::collect_panic_location_context` sees exact `core` crate IDs
        // and `core::panic::Location` definition IDs even on a 100% cache-HIT warm link.
        ensure_core_and_location_decoded(self.dcx, self.table, &self.reachable, self.opts);

        BaselineRunResult {
            outcomes: self.outcomes,
            added_items: self.added_items,
            fat_str: self.plan.fat_str,
        }
    }
}

// -------------------------------------------------------------------------------------------
// Targeted decoding and byte-string const helpers
// -------------------------------------------------------------------------------------------

pub(crate) fn prepare_bstr_const_items(
    table: &mut BTreeMap<JsName, LinkItem>,
    defined: &mut BTreeSet<JsName>,
    live: &mut BTreeSet<JsName>,
    opts: &Opts,
    fat_str: bool,
) -> Vec<LinkItem> {
    let mut bstr_const_items = Vec::new();
    if !fat_str && crate::lower::bstr::enabled_for(opts) && !PassGroup::BstrOpt.is_disabled() {
        for (name, item) in table.iter_mut() {
            if item.kind == ItemKind::Const
                && name.as_str().starts_with("loc$h")
                && live.contains(name)
            {
                if let Some(rewritten) =
                    crate::link::hoist_consts::rewrite_bstr_location_const_item(&item.js)
                {
                    item.js = rewritten;
                }
            }
        }
        for (name, item) in table.iter() {
            if item.kind == ItemKind::Const
                && name.as_str().starts_with("s$h")
                && live.contains(name)
            {
                if let Some(bs_item) = crate::link::hoist_consts::synthesize_bstr_const_item(
                    name.as_str(),
                    &item.js,
                    opts,
                ) {
                    if !table.contains_key(&bs_item.name) && !defined.contains(&bs_item.name) {
                        bstr_const_items.push(bs_item);
                    }
                }
            }
        }
        for bs_item in &bstr_const_items {
            defined.insert(bs_item.name.clone());
            live.insert(bs_item.name.clone());
        }
    }
    bstr_const_items
}

pub(crate) fn decode_name_set(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    names: &[JsName],
    opts: &Opts,
) {
    let str_repr = opts.link.str_repr;
    let load_origins = needs_origins(opts);
    let mut to_decode_names: Vec<JsName> = Vec::new();
    let mut seen: BTreeSet<JsName> = BTreeSet::new();
    for name in names {
        let Some(item) = table.get(name) else {
            continue;
        };
        let needs_decode = match &item.jir {
            LinkJir::Encoded { summary, .. } => summary.has_body(),
            LinkJir::Decoded {
                str_repr: prev,
                origins,
                ..
            } => *prev != str_repr || (load_origins && origins.is_none()),
            LinkJir::Synthesized | LinkJir::SummaryOnly { .. } => false,
        };
        if needs_decode && seen.insert(name.clone()) {
            to_decode_names.push(name.clone());
        }
    }
    if to_decode_names.is_empty() {
        return;
    }
    if crate::par::num_threads() > 1 && to_decode_names.len() > 1 {
        let to_decode: Vec<(JsName, LinkJir)> = to_decode_names
            .into_iter()
            .filter_map(|name| {
                let item = table.get_mut(&name)?;
                Some((name, std::mem::take(&mut item.jir)))
            })
            .collect();
        let decoded = crate::par::map_owned(to_decode, |(name, mut jir)| {
            let res = jir.decode_for_with_origins(str_repr, load_origins);
            (name, jir, res)
        });
        for (name, jir, res) in decoded {
            if let Some(item) = table.get_mut(&name) {
                item.jir = jir;
            }
            if let Err(err) = res {
                dcx.err(format!(
                    "rustc_codegen_js: {err}; rebuild the sysroot and dependencies \
                     (`scripts/build_sysroot.sh --clean`)"
                ));
            }
        }
    } else {
        for name in to_decode_names {
            let Some(item) = table.get_mut(&name) else {
                continue;
            };
            if let Err(err) = item.jir.decode_for_with_origins(str_repr, load_origins) {
                dcx.err(format!(
                    "rustc_codegen_js: {err}; rebuild the sysroot and dependencies \
                     (`scripts/build_sysroot.sh --clean`)"
                ));
            }
        }
    }
}

fn decode_all_reachable_bodies(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &mut Vec<JsName>,
    opts: &Opts,
) {
    let mut prepared: BTreeSet<JsName> = reachable.iter().cloned().collect();
    let mut cursor = 0usize;
    while cursor < reachable.len() {
        let wave_end = reachable.len();
        let wave: Vec<JsName> = reachable[cursor..wave_end].to_vec();
        decode_name_set(dcx, table, &wave, opts);
        while cursor < wave_end {
            let name = reachable[cursor].clone();
            cursor += 1;
            let Some(item) = table.get(&name) else {
                continue;
            };
            let mut deps: Vec<JsName> = item.refs.iter().cloned().collect();
            deps.extend(crate::link::collect_jir_link_dependencies(&item.jir));
            for dep in deps {
                if table.contains_key(&dep) && prepared.insert(dep.clone()) {
                    reachable.push(dep);
                }
            }
        }
    }
}

/// Decodes ONLY the items required to lower `miss_offered` with 100% exact `ItemIndex`,
/// `VtableIndex`, `DropGlueIndex`, and `StdCrateIndex`:
/// 1. Every item in `miss_offered` (expanding `miss_offered` & `reachable` if any decoded body
///    reveals new `collect_jir_link_dependencies`).
/// 2. Direct external deps (`item.refs`) of `miss_offered`.
/// 3. All reachable `ItemKind::Vtable` items.
/// 4. When any miss item carries `ItemClass::HOST`, all reachable `drop_in_place` items.
/// 5. Minimal `core` + `Location::caller` items for `StdCrateIndex` / panic locations.
fn decode_for_miss_batch(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &mut Vec<JsName>,
    live: &mut BTreeSet<JsName>,
    miss_offered: &mut Vec<JsName>,
    opts: &Opts,
) {
    // 1. Decode `miss_offered` to a fixpoint if any body reveals new semantic link dependencies.
    let mut cursor = 0usize;
    let mut miss_set: BTreeSet<JsName> = miss_offered.iter().cloned().collect();
    while cursor < miss_offered.len() {
        let wave_end = miss_offered.len();
        let wave: Vec<JsName> = miss_offered[cursor..wave_end].to_vec();
        decode_name_set(dcx, table, &wave, opts);
        let mut s2_queue: VecDeque<JsName> = VecDeque::new();
        for name in &wave {
            let Some(item) = table.get(name) else {
                continue;
            };
            for dep in crate::link::collect_jir_link_dependencies(&item.jir) {
                if table.contains_key(&dep) && live.insert(dep.clone()) {
                    reachable.push(dep.clone());
                    s2_queue.push_back(dep);
                }
            }
        }
        while let Some(dep) = s2_queue.pop_front() {
            if let Some(item) = table.get(&dep) {
                if is_offered_item(item, opts) && miss_set.insert(dep.clone()) {
                    miss_offered.push(dep.clone());
                }
                for next in &item.refs {
                    if table.contains_key(next) && live.insert(next.clone()) {
                        reachable.push(next.clone());
                        s2_queue.push_back(next.clone());
                    }
                }
            }
        }
        cursor = wave_end;
    }
    miss_offered.sort();
    miss_offered.dedup();

    // 2. Collect direct external deps + reachable vtables + host drop glues.
    let any_miss_host = miss_offered.iter().any(|name| {
        table.get(name).is_some_and(|item| {
            item.jir
                .summary()
                .is_some_and(|s| s.class().contains(ItemClass::HOST))
        })
    });
    let mut extra_to_decode: Vec<JsName> = Vec::new();
    for name in miss_offered.iter() {
        if let Some(item) = table.get(name) {
            for dep in &item.refs {
                if table.contains_key(dep) && !miss_set.contains(dep) {
                    extra_to_decode.push(dep.clone());
                }
            }
        }
    }
    for name in reachable.iter() {
        let Some(item) = table.get(name) else {
            continue;
        };
        if item.kind == ItemKind::Vtable
            || (any_miss_host && item.debug_path.contains("drop_in_place"))
        {
            extra_to_decode.push(name.clone());
        }
    }
    decode_name_set(dcx, table, &extra_to_decode, opts);
    ensure_core_and_location_decoded(dcx, table, reachable, opts);
}

pub(crate) fn ensure_core_and_location_decoded(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    opts: &Opts,
) {
    let mut needed: Vec<JsName> = Vec::new();
    let mut saw_core = false;
    for name in reachable {
        let Some(item) = table.get(name) else {
            continue;
        };
        if !item.jir.has_body() {
            continue;
        }
        if item.crate_name == "core" && !saw_core {
            saw_core = true;
            needed.push(name.clone());
        }
        if item.debug_path.contains("Location::caller") || item.linkage.is_exported() {
            needed.push(name.clone());
        }
    }
    if !needed.is_empty() {
        decode_name_set(dcx, table, &needed, opts);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::item::{ItemMap, Linkage};
    use crate::jir::summary::ItemSummary;

    fn synthetic_summary_item(
        name: &str,
        crate_name: &str,
        debug_path: &str,
        refs: &[&str],
        semantic_hash: Hash128,
    ) -> LinkItem {
        let js_name = JsName::new(name.to_owned());
        let summary = ItemSummary::synthetic_available(js_name.clone(), None)
            .with_hashes(semantic_hash, semantic_hash);
        LinkItem {
            name: js_name,
            kind: ItemKind::Fn,
            js: String::new(),
            refs: refs.iter().map(|r| JsName::new((*r).to_owned())).collect(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: debug_path.to_owned(),
            crate_name: crate_name.to_owned(),
            order: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: LinkJir::from_summary(summary),
        }
    }

    #[test]
    fn module_prefix_extracts_first_two_segments() {
        assert_eq!(
            module_prefix("sqlparser::parser::Parser::parse_expr"),
            "sqlparser::parser"
        );
        assert_eq!(module_prefix("sqlparser::parser"), "sqlparser::parser");
        assert_eq!(module_prefix("main"), "main");
        assert_eq!(module_prefix(""), "");
    }

    #[test]
    fn partition_id_and_content_key_are_edit_stable_across_unrelated_modules_and_crates() {
        let opts = Opts::default();
        let opts_digest = opts_hash(&opts);

        // Pick two module names in `crate_a` that land in distinct buckets, plus `crate_b`.
        let mod_x = "crate_a::alpha";
        let mod_y = (0..64)
            .map(|i| format!("crate_a::mod_y_{i}"))
            .find(|candidate| {
                let a = synthetic_summary_item(
                    "a",
                    "crate_a",
                    &format!("{mod_x}::f1"),
                    &[],
                    Hash128::of(b"a"),
                );
                let b = synthetic_summary_item(
                    "b",
                    "crate_a",
                    &format!("{candidate}::g1"),
                    &[],
                    Hash128::of(b"b"),
                );
                partition_id_for(&a) != partition_id_for(&b)
            })
            .expect("distinct bucket exists within 64 candidates");

        let mut table_before = BTreeMap::new();
        let x1 = synthetic_summary_item(
            "x1$h1",
            "crate_a",
            &format!("{mod_x}::f1"),
            &["b1$h3"],
            Hash128::of(b"x1"),
        );
        let y1 = synthetic_summary_item(
            "y1$h2",
            "crate_a",
            &format!("{mod_y}::g1"),
            &["b1$h3"],
            Hash128::of(b"y1"),
        );
        let b1 = synthetic_summary_item(
            "b1$h3",
            "crate_b",
            "crate_b::util::helper",
            &[],
            Hash128::of(b"b1"),
        );
        let pid_x = partition_id_for(&x1);
        let pid_y = partition_id_for(&y1);
        let pid_b = partition_id_for(&b1);
        assert_ne!(pid_x, pid_y);
        assert_ne!(pid_x, pid_b);

        for item in [x1, y1, b1] {
            table_before.insert(item.name.clone(), item);
        }
        let reach_before: Vec<JsName> = table_before.keys().cloned().collect();
        let parts_before = partition_items(&table_before, &reach_before);
        let key_y_before = compute_content_key(
            &pid_y,
            &parts_before[&pid_y],
            &table_before,
            &opts,
            opts_digest,
        );
        let key_b_before = compute_content_key(
            &pid_b,
            &parts_before[&pid_b],
            &table_before,
            &opts,
            opts_digest,
        );

        // Add and remove items in crate_a::mod_x; neither crate_a::mod_y nor crate_b may shift.
        let mut table_after = table_before.clone();
        let x2 = synthetic_summary_item(
            "x2$h4",
            "crate_a",
            &format!("{mod_x}::f2"),
            &[],
            Hash128::of(b"x2"),
        );
        table_after.insert(x2.name.clone(), x2);
        let reach_after: Vec<JsName> = table_after.keys().cloned().collect();
        let parts_after = partition_items(&table_after, &reach_after);

        assert_eq!(parts_before[&pid_y], parts_after[&pid_y]);
        assert_eq!(parts_before[&pid_b], parts_after[&pid_b]);
        assert_eq!(
            compute_content_key(
                &pid_y,
                &parts_after[&pid_y],
                &table_after,
                &opts,
                opts_digest
            ),
            key_y_before,
            "adding item in crate_a::mod_x must not change crate_a::mod_y content_key"
        );
        assert_eq!(
            compute_content_key(
                &pid_b,
                &parts_after[&pid_b],
                &table_after,
                &opts,
                opts_digest
            ),
            key_b_before,
            "adding item in crate_a::mod_x must not change crate_b content_key"
        );
    }

    #[test]
    fn keys_invalidate_on_semantic_hash_opts_and_fat_str_changes() {
        let opts = Opts::default();
        let opts_digest = opts_hash(&opts);

        let mut table = BTreeMap::new();
        let f1 = synthetic_summary_item(
            "f1$h1",
            "app",
            "app::core::run",
            &[],
            Hash128::of(b"body-v1"),
        );
        let pid = partition_id_for(&f1);
        let names = vec![f1.name.clone()];
        table.insert(f1.name.clone(), f1);

        let key_v1 = compute_content_key(&pid, &names, &table, &opts, opts_digest);

        // 1. Semantic hash change invalidates `content_key`.
        let mut table_v2 = table.clone();
        table_v2.insert(
            JsName::new("f1$h1".to_owned()),
            synthetic_summary_item(
                "f1$h1",
                "app",
                "app::core::run",
                &[],
                Hash128::of(b"body-v2"),
            ),
        );
        let key_v2 = compute_content_key(&pid, &names, &table_v2, &opts, opts_digest);
        assert_ne!(key_v1, key_v2);

        // 2. Lowering-affecting option change invalidates `content_key`.
        let mut opts_utf16 = opts;
        opts_utf16.link.str_repr = crate::opts::StrRepr::Utf16;
        let key_utf16 =
            compute_content_key(&pid, &names, &table, &opts_utf16, opts_hash(&opts_utf16));
        assert_ne!(key_v1, key_utf16);

        // 3. `fat_str` / `track_panic_unwind` change invalidates `full_key`.
        let plan_prim = GlobalPlan::Baseline(BaselinePlan {
            fat_str: false,
            track_panic_unwind: false,
            ecma_target: EcmaTarget::Latest,
            bigint_prefix: None,
            bstr_bytes_enabled: true,
        });
        let plan_fat = GlobalPlan::Baseline(BaselinePlan {
            fat_str: true,
            track_panic_unwind: false,
            ecma_target: EcmaTarget::Latest,
            bigint_prefix: None,
            bstr_bytes_enabled: true,
        });
        let plan_unwind = GlobalPlan::Baseline(BaselinePlan {
            fat_str: false,
            track_panic_unwind: true,
            ecma_target: EcmaTarget::Latest,
            bigint_prefix: None,
            bstr_bytes_enabled: true,
        });
        let full_prim = compute_full_key(key_v1, &plan_prim, None);
        let full_fat = compute_full_key(key_v1, &plan_fat, None);
        let full_unwind = compute_full_key(key_v1, &plan_unwind, None);
        assert_ne!(full_prim, full_fat);
        assert_ne!(full_prim, full_unwind);
        assert_ne!(full_fat, full_unwind);
    }

    #[test]
    fn stage1_thin_summary_ignores_core_alloc_monos_in_downstream_crate_and_triggers_on_user_sink()
    {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use rcgjs_object::jir::semantic::{DefinitionId, InlineHint, ItemId};
        use rcgjs_object::jir::summary::{ThinFlags, ThinSummary, THIN_SUMMARY_FORMAT};

        const CORE_CRATE_ID: u64 = 0x1010_2020_3030_4040;
        const ALLOC_CRATE_ID: u64 = 0x5050_6060_7070_8080;
        const SQLPARSER_CRATE_ID: u64 = 0x9090_a0a0_b0b0_c0c0;

        struct CountingLowerer {
            full_calls: AtomicUsize,
            full_fat_str: bool,
        }

        impl BaselineLowerer for CountingLowerer {
            fn analyze_stage1_full(
                &self,
                _table: &BTreeMap<JsName, LinkItem>,
                _live: &BTreeSet<JsName>,
                _offered_names: &[JsName],
                _opts: &Opts,
            ) -> Stage1FullAnalysis {
                self.full_calls.fetch_add(1, Ordering::Relaxed);
                Stage1FullAnalysis {
                    funcs: BTreeMap::new(),
                    fat_str: self.full_fat_str,
                    trigger_funcs: BTreeSet::new(),
                    track_panic_unwind: false,
                }
            }

            fn probe_item_meta_facts(
                &self,
                _table: &BTreeMap<JsName, LinkItem>,
                _names: &[JsName],
                _opts: &Opts,
            ) -> BTreeMap<JsName, Option<ItemMetaFacts>> {
                BTreeMap::new()
            }

            fn lower_miss_batch(&self, _input: MissBatchInput<'_>) -> MissBatchOutput {
                MissBatchOutput {
                    cached_items: BTreeMap::new(),
                    outcomes: BTreeMap::new(),
                    declined_items: BTreeSet::new(),
                    synthesized_names: BTreeSet::new(),
                    hoisted_consts_by_item: BTreeMap::new(),
                    meta_by_item: BTreeMap::new(),
                    added_items: false,
                }
            }
        }

        let mk_thin_item = |name: &str,
                            emitting_crate: &str,
                            defining_crate_id: u64,
                            local_hash: u64,
                            debug_path: &str,
                            flags: ThinFlags| {
            let js_name = JsName::new(name.to_owned());
            let h = Hash128::of(name.as_bytes());
            let thin = ThinSummary {
                format: THIN_SUMMARY_FORMAT,
                flags,
                inline_hint: InlineHint::None,
                block_count: 1,
                op_count: 2,
                est_bytes: 32,
                param_count: 0,
                call_edges: Vec::new(),
                dyn_disqualified_traits: Vec::new(),
                vtable_fact: None,
                enum_escape_types: Vec::new(),
                drop_glue_ty: None,
            };
            let summary = ItemSummary::synthetic_available(
                js_name.clone(),
                Some(ItemId {
                    definition: DefinitionId {
                        crate_id: defining_crate_id,
                        local_hash,
                    },
                    instantiation: u128::from(local_hash),
                }),
            )
            .with_hashes(h, h)
            .with_class(ItemClass::SCALAR_LEAF)
            .with_thin(Some(thin));
            LinkItem {
                name: js_name,
                kind: ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: debug_path.to_owned(),
                crate_name: emitting_crate.to_owned(),
                order: None,
                map: ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir: LinkJir::from_summary(summary),
            }
        };

        let mut table = BTreeMap::new();
        for it in [
            mk_thin_item(
                "core_anchor",
                "core",
                CORE_CRATE_ID,
                1,
                "core::panicking::panic",
                ThinFlags::EMPTY,
            ),
            mk_thin_item(
                "alloc_anchor",
                "alloc",
                ALLOC_CRATE_ID,
                2,
                "alloc::raw_vec::capacity_overflow",
                ThinFlags::EMPTY,
            ),
            mk_thin_item(
                "core_str_mono",
                "sqlparser",
                CORE_CRATE_ID,
                3,
                "core::str::<impl str>::as_ptr",
                ThinFlags::HAS_STR_PROV_SINK,
            ),
            mk_thin_item(
                "alloc_to_string_mono",
                "sqlparser",
                ALLOC_CRATE_ID,
                4,
                "<T as alloc::string::ToString>::to_string",
                ThinFlags::HAS_STR_PROV_SINK,
            ),
            mk_thin_item(
                "sqlparser_parse",
                "sqlparser",
                SQLPARSER_CRATE_ID,
                5,
                "sqlparser::parser::Parser::parse_sql",
                ThinFlags::EMPTY,
            ),
        ] {
            table.insert(it.name.clone(), it);
        }

        let ids = discover_core_and_alloc_crate_ids(&table);
        assert!(ids.contains(&CORE_CRATE_ID));
        assert!(ids.contains(&ALLOC_CRATE_ID));
        assert!(!ids.contains(&SQLPARSER_CRATE_ID));
        assert!(is_core_or_alloc_item(
            &table[&JsName::new("core_str_mono".to_owned())],
            &ids
        ));
        assert!(is_core_or_alloc_item(
            &table[&JsName::new("alloc_to_string_mono".to_owned())],
            &ids
        ));
        assert!(!is_core_or_alloc_item(
            &table[&JsName::new("sqlparser_parse".to_owned())],
            &ids
        ));

        let cache_dir = std::env::temp_dir().join(format!(
            "mires_partition_s2_core_alloc_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&cache_dir);
        let opts = Opts::default();
        let dcx = Sink::new();

        // 1. Clean user code + stdlib monomorphizations in `sqlparser` resolves `fat_str = false`
        // directly from S2 without ever running `stage1_full`.
        let reachable_clean: Vec<JsName> = table.keys().cloned().collect();
        let runner_clean = CountingLowerer {
            full_calls: AtomicUsize::new(0),
            full_fat_str: true,
        };
        let mut table_clean = table.clone();
        let planned_clean =
            PartitionedSession::new(&dcx, &mut table_clean, &reachable_clean, &opts, &cache_dir)
                .plan_stage1(&runner_clean);
        assert!(!planned_clean.plan.fat_str);
        assert_eq!(
            runner_clean.full_calls.load(Ordering::Relaxed),
            0,
            "core/alloc monomorphizations in sqlparser must NOT trigger stage1_full"
        );

        // 2. Non-stdlib user function with `HAS_STR_PROV_SINK` MUST fall through to `stage1_full`.
        let mut table_sink = table;
        let user_sink = mk_thin_item(
            "sqlparser_user_sink",
            "sqlparser",
            SQLPARSER_CRATE_ID,
            6,
            "sqlparser::tokenizer::span_offset",
            ThinFlags::HAS_STR_PROV_SINK,
        );
        table_sink.insert(user_sink.name.clone(), user_sink);
        let reachable_sink: Vec<JsName> = table_sink.keys().cloned().collect();
        let runner_sink = CountingLowerer {
            full_calls: AtomicUsize::new(0),
            full_fat_str: true,
        };
        let planned_sink =
            PartitionedSession::new(&dcx, &mut table_sink, &reachable_sink, &opts, &cache_dir)
                .plan_stage1(&runner_sink);
        assert!(planned_sink.plan.fat_str);
        assert_eq!(
            runner_sink.full_calls.load(Ordering::Relaxed),
            1,
            "non-stdlib user function with HAS_STR_PROV_SINK must trigger stage1_full"
        );

        // 3. Colliding fake crate_id (`0` or shared `1`) must never classify non-stdlib items as std.
        let mut colliding = BTreeMap::new();
        colliding.insert(
            JsName::new("fake_core".to_owned()),
            mk_thin_item(
                "fake_core",
                "core",
                1,
                10,
                "core::str::len",
                ThinFlags::EMPTY,
            ),
        );
        colliding.insert(
            JsName::new("fake_app".to_owned()),
            mk_thin_item(
                "fake_app",
                "app",
                1,
                11,
                "app::core::run",
                ThinFlags::HAS_STR_PROV_SINK,
            ),
        );
        let colliding_ids = discover_core_and_alloc_crate_ids(&colliding);
        assert!(
            !colliding_ids.contains(&1),
            "colliding crate_id claimed by app::core::run must be excluded"
        );

        let _ = std::fs::remove_dir_all(&cache_dir);
    }
}
