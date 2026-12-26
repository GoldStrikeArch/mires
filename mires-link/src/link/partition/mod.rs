//! Stage 1 → Stage 2 Partition Runner + Content-Addressed Disk Cache → Stage 3 Splice spine.
//!
//! Currently wired to [`GlobalPlan::Baseline`] (`!opts.is_optimized()`, i.e. `dev` builds) and
//! structured with move-consumed phase typestates (`PartitionedSession -> Stage1Planned ->
//! Stage2Executed -> BaselineRunResult`) so Slice 3 (`GlobalPlan::ThinLto`) plugs directly into
//! the same partitioning, cache keying, and Stage 2/3 runner.

mod baseline;
pub(crate) mod cache;
mod decode;
mod keys;
pub(crate) mod lane;
mod meta;
mod probe;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use crate::jir::decline::Decline;
use mires_jir_ssa::repr::{PreAbi, VerifiedFunc};
use mires_object::index_vec::Idx;
use mires_object::jir::hash::{Hash128, Hasher128};
use mires_object::jir::summary::{ItemClass, ItemSummary};
use mires_object::object::{ItemKind, Object};

use crate::diag::Sink;
use crate::item::{JsName, LinkItem, LinkJir};
use crate::lower::bigint::BigIntNames;
use crate::opts::{EcmaTarget, Opts};

#[cfg(test)]
use self::baseline::Stage1ThinFlags;
use self::baseline::Stage1ThinScan;
use self::cache::CachedItem;

pub(crate) use self::baseline::{run_baseline_with_cgu, BaselineRunInput};
pub(crate) use self::cache::{ContentKey, FullKey};
pub(crate) use self::decode::{decode_name_set, ensure_core_and_location_decoded};
pub(crate) use self::keys::{
    backing_object, collect_zero_arg_callees, hash_item_types_and_origins, opts_hash_with_env,
    OriginHashMode,
};
pub(crate) use self::meta::{
    body_needs_box_sym_non_enum, compute_fn_body_meta_facts, compute_item_meta_facts,
    func_uses_type_id,
};

/// Dense index identifying one partition in Stage 1/2 partition tables.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(crate) struct PartIdx(u32);

impl Idx for PartIdx {
    #[inline]
    fn new(idx: usize) -> Self {
        Self(u32::try_from(idx).expect("partition count fits in u32"))
    }

    #[inline]
    fn index(self) -> usize {
        self.0 as usize
    }
}

/// Dense index identifying one reachable item entry in Stage 1 / probe tables.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(crate) struct EntryIdx(u32);

impl Idx for EntryIdx {
    #[inline]
    fn new(idx: usize) -> Self {
        Self(u32::try_from(idx).expect("reachable entry count fits in u32"))
    }

    #[inline]
    fn index(self) -> usize {
        self.0 as usize
    }
}

/// Dense index identifying one miss group in ThinLTO Stage 2 ABI/lowering tables.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(crate) struct GroupIdx(u32);

impl Idx for GroupIdx {
    #[inline]
    fn new(idx: usize) -> Self {
        Self(u32::try_from(idx).expect("miss group count fits in u32"))
    }

    #[inline]
    fn index(self) -> usize {
        self.0 as usize
    }
}

/// Number of edit-stable item-name hash buckets per crate for `dev` partition caching (`0..64`,
/// bit 31 clear).
pub(crate) const DEV_PARTITION_BUCKETS: u32 = 64;

/// Number of edit-stable item-name hash buckets per crate for `dev_esm` part files (`0..32`,
/// bit 31 clear).
pub(crate) const DEV_ESM_PARTITION_BUCKETS: u32 = 32;

/// Number of edit-stable item-name hash buckets per crate for `release-fast` ThinLTO partitions
/// (`0..32`, bit 31 clear).
pub(crate) const RELEASE_FAST_PARTITION_BUCKETS: u32 = 32;

/// Computes a deterministic, edit-stable partition bucket in `0..num_buckets` (bit 31 clear)
/// solely from `(crate_name, item_name)`, independent of rustc CGU numbering or total item count.
pub(crate) fn stable_item_bucket(crate_name: &str, item_name: &str, num_buckets: u32) -> u32 {
    debug_assert!(num_buckets > 0 && num_buckets <= 0x7fff_ffff);
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.partition.item_bucket.v1\0");
    hasher.write(crate_name.as_bytes());
    hasher.write(&[0xff]);
    hasher.write(item_name.as_bytes());
    let digest = hasher.finish();
    ((digest.lo % u64::from(num_buckets)) as u32) & 0x7fff_ffff
}

/// Maximum number of partitions stored in one monotonic `fat_str = true` witness entry.
const MAX_WITNESS_PARTITIONS: usize = 32;

/// Stable partition identity derived from `(crate_name, cgu_bucket)` when CGU provenance is
/// available (`bit 31` set), or `(crate_name, fallback_module_prefix)` (`0..64`, `bit 31` clear)
/// for synthesized and non-`.rcgu.o` items.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(crate) struct PartitionId {
    pub(crate) crate_name: String,
    pub(crate) bucket: u32,
}

/// Deterministic mapping from backing [`Object`] section fingerprints to stable CGU partition
/// buckets (`bit 31` set).
///
/// Keyed on section checksums ([`object_section_fingerprint`]) rather than raw `Arc` pointers so
/// allocator address reuse across `Arc` drops can never mis-assign a partition.
#[derive(Clone, Debug, Default)]
pub(crate) struct CguPartitionMap {
    by_obj_fp: BTreeMap<Hash128, u32>,
}

impl CguPartitionMap {
    pub(crate) fn is_empty(&self) -> bool {
        self.by_obj_fp.is_empty()
    }

    pub(crate) fn register_object(&mut self, label: &str, object: &Object) {
        let Some(tag) = extract_stable_cgu_tag(label) else {
            return;
        };
        let mut hasher = Hasher128::new();
        hasher.write(b"mires.cgu.bucket.v1\0");
        hasher.write(tag.as_bytes());
        let digest = hasher.finish();
        let bucket = 0x8000_0000 | ((digest.lo as u32) & 0x7fff_ffff);
        self.by_obj_fp
            .insert(object_section_fingerprint(object), bucket);
    }

    pub(crate) fn bucket_for_object(&self, object: &Object) -> Option<u32> {
        if self.by_obj_fp.is_empty() {
            return None;
        }
        self.by_obj_fp
            .get(&object_section_fingerprint(object))
            .copied()
    }

    pub(crate) fn extend_from(&mut self, other: &Self) {
        self.by_obj_fp
            .extend(other.by_obj_fp.iter().map(|(&k, &v)| (k, v)));
    }
}

/// Content-derived fingerprint of an [`Object`]'s section table (`(SectionId, checksum)` pairs).
pub(crate) fn object_section_fingerprint(object: &Object) -> Hash128 {
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.cgu.obj_fp.v1\0");
    hasher.write(&(object.sections.len() as u64).to_le_bytes());
    for entry in &object.sections {
        hasher.write(&entry.id.to_le_bytes());
        hasher.write(&entry.checksum.to_bytes());
    }
    hasher.finish()
}

/// Extracts an edit-stable CGU identifier from an object path or archive-member label
/// (`<rlib>(<member>)` or `<path>`), stripping volatile incremental session tags.
pub(crate) fn extract_stable_cgu_tag(label: &str) -> Option<&str> {
    let member = label
        .strip_suffix(')')
        .and_then(|s| s.rsplit_once('(').map(|(_, inner)| inner))
        .unwrap_or(label);
    let base = match member.rfind(['/', '\\']) {
        Some(pos) => &member[pos + 1..],
        None => member,
    };
    let stem = base.strip_suffix(".rcgu.o")?;
    let (prefix, last) = stem.rsplit_once('.')?;
    if last == "mires-sources" {
        return None;
    }
    if !last.is_empty()
        && last.bytes().all(|b| b.is_ascii_digit())
        && (prefix.ends_with("-cgu") || prefix.ends_with(".cgu") || prefix == "cgu")
    {
        let cgu_start = stem.len() - (3 + 1 + last.len());
        return Some(&stem[cgu_start..]);
    }
    let (_, cgu_hash) = prefix.rsplit_once('.')?;
    if cgu_hash.is_empty() || cgu_hash == "mires-sources" {
        return None;
    }
    Some(cgu_hash)
}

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
    pub(crate) content_key: ContentKey,
    pub(crate) full_key: FullKey,
}

/// Per-item lane outcome returned by [`run_baseline_with_cgu`] to `lane/driver.rs` for [`LaneRun`]
/// assembly.
#[derive(Clone, Debug)]
pub(crate) enum BaselineItemOutcome {
    Applied {
        class: ItemClass,
        bytes_jir: usize,
        refs_changed: bool,
    },
    Declined {
        class: ItemClass,
        decline: Decline,
        refs_equal: bool,
    },
}

/// Final Stage 3 result installed into `table` and converted to `LaneRun` by `lane/driver.rs`.
#[derive(Clone, Debug)]
pub(crate) struct BaselineRunResult {
    pub(crate) outcomes: BTreeMap<JsName, BaselineItemOutcome>,
    pub(crate) lex_facts: BTreeMap<JsName, cache::ItemLexFacts>,
    pub(crate) added_items: bool,
    pub(crate) fat_str: bool,
}

/// Output of full-program Stage 1 analysis when Stage 1 fast paths cannot resolve `fat_str`.
pub(crate) struct Stage1FullAnalysis {
    pub(crate) funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    pub(crate) fat_str: bool,
    pub(crate) trigger_funcs: BTreeSet<JsName>,
    pub(crate) str_prov_witnesses: Vec<BTreeSet<JsName>>,
    pub(crate) track_panic_unwind: bool,
}

/// Inputs to [`BaselineLowerer::probe_stage1_fat_str`] for small cold-build `fat_str = true`
/// proving without decoding or building SSA for the whole program.
pub(crate) struct Stage1ProbeInput<'a> {
    pub(crate) table: &'a BTreeMap<JsName, LinkItem>,
    pub(crate) probe_names: &'a [JsName],
    pub(crate) complete_candidates: &'a BTreeSet<JsName>,
    pub(crate) s2_core_and_alloc_ids: &'a BTreeSet<u64>,
    pub(crate) need_type_id_fold: bool,
    pub(crate) total_thin_type_id_fns: usize,
    pub(crate) probe_thin_type_id_fns: usize,
    pub(crate) opts: &'a Opts,
}

/// Per-item metadata facts collected from built [`Func`]s to populate [`PartitionMeta`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct ItemMetaFacts(u8);

impl ItemMetaFacts {
    pub(crate) const EMPTY: Self = Self(0);
    pub(crate) const USES_JS_PANIC_ERROR: Self = Self(1 << 0);
    pub(crate) const HAS_NON_STD_STR_PROV_SINK: Self = Self(1 << 1);
    pub(crate) const USES_TYPE_ID: Self = Self(1 << 2);
    pub(crate) const HAS_ZERO_ARG_BOOL_OR_TID: Self = Self(1 << 3);

    #[inline]
    pub(crate) const fn contains(self, flag: Self) -> bool {
        (self.0 & flag.0) == flag.0
    }

    #[inline]
    pub(crate) const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub(crate) fn set(&mut self, flag: Self, enabled: bool) {
        if enabled {
            self.0 |= flag.0;
        } else {
            self.0 &= !flag.0;
        }
    }

    #[inline]
    pub(crate) const fn uses_js_panic_error(self) -> bool {
        self.contains(Self::USES_JS_PANIC_ERROR)
    }

    #[inline]
    pub(crate) const fn has_non_std_str_prov_sink(self) -> bool {
        self.contains(Self::HAS_NON_STD_STR_PROV_SINK)
    }

    #[inline]
    pub(crate) const fn uses_type_id(self) -> bool {
        self.contains(Self::USES_TYPE_ID)
    }

    #[inline]
    pub(crate) const fn has_zero_arg_bool_or_tid(self) -> bool {
        self.contains(Self::HAS_ZERO_ARG_BOOL_OR_TID)
    }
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

/// Callback boundary implemented by `link/compile/driver.rs` so the partition runner reuses the
/// driver's exact Phase A / Phase C / Stage 6 / Stage 7 lowering without duplicating code.
pub(crate) trait BaselineLowerer {
    fn analyze_stage1_full(
        &self,
        table: &BTreeMap<JsName, LinkItem>,
        live: &BTreeSet<JsName>,
        offered_names: &[JsName],
        opts: &Opts,
    ) -> Stage1FullAnalysis;

    fn probe_stage1_fat_str(&self, _input: Stage1ProbeInput<'_>) -> Option<Vec<BTreeSet<JsName>>> {
        None
    }

    fn probe_item_meta_facts(
        &self,
        table: &BTreeMap<JsName, LinkItem>,
        names: &[JsName],
        opts: &Opts,
    ) -> BTreeMap<JsName, Option<ItemMetaFacts>>;

    fn lower_miss_batch(&self, input: MissBatchInput<'_>) -> MissBatchOutput;
}

fn cache_disabled_by_env() -> bool {
    crate::env::read_bool_knob(crate::env::EnvKnob::CacheDisable) == Some(true)
}

/// Reads the configured cache directory from `MIRES_CACHE_DIR` unless `MIRES_CACHE_DISABLE=1` is
/// set.
pub(crate) fn env_cache_dir() -> Option<PathBuf> {
    if cache_disabled_by_env() {
        return None;
    }
    crate::env::read_knob_os(crate::env::EnvKnob::CacheDir)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

fn disk_cache_bypassed(opts: &Opts) -> bool {
    if opts.needs_lane_telemetry() {
        return true;
    }
    crate::env::disk_cache_bypassed_by_env()
        || crate::opt::witness::strict_zero_failures()
        || crate::opt::witness::env_witness_fault().is_some()
        || crate::opt::dynamic_witness::enabled()
}

fn configured_cache_dir(opts: &Opts) -> Option<PathBuf> {
    if cache_disabled_by_env() {
        return None;
    }
    opts.cache_dir()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .or_else(env_cache_dir)
}

/// Whether the partitioned baseline (`dev`) cache path is eligible for `opts` and `cache_dir`.
///
/// Automatically bypassed for optimized builds, detailed lane telemetry reports, bisection/debug
/// hooks (`lane_only`, `MIRES_JIR_ABI_FAULT`, `MIRES_OPT_DEBUG_FUNC`, `MIRES_JIR_SELFCHECK=1`,
/// `MIRES_SUMMARY_REPORT=1`), strict witness assertions, or when caching is disabled/unconfigured.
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
    if !crate::link::thin_lto_enabled(opts) || disk_cache_bypassed(opts) {
        return None;
    }
    configured_cache_dir(opts)
}

/// Policy controlling which objects must decode and retain S4 origin tables (`OriginTable`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum OriginPolicy {
    /// No S4 origin tables are needed for any object.
    None,
    /// Every reachable object needs S4 origins (unminified output, source maps, or optimization
    /// reports).
    All,
}

impl OriginPolicy {
    /// Whether `object` needs its S4 `OriginTable` decoded or retained under this policy.
    pub(crate) fn needs_for_object(self, _object: &Object) -> bool {
        matches!(self, Self::All)
    }

    /// Whether `jir` needs its S4 `OriginTable` decoded under this policy.
    pub(crate) fn needs_for_jir(self, _jir: &LinkJir) -> bool {
        matches!(self, Self::All)
    }
}

/// Computes the S4 origin-table decoding policy for `opts`.
///
/// Unminified output uses `OriginTable::locals` for readable local names; minified builds only
/// need origins when emitting source maps or optimization reports.
pub(crate) fn origin_policy(opts: &Opts) -> OriginPolicy {
    if !opts.minify().is_enabled() || opts.source_map() || opts.needs_lane_telemetry() {
        OriginPolicy::All
    } else {
        OriginPolicy::None
    }
}

/// Whether JIR decoding for `opts` requires S4 origin tables (`OriginTable`) for any object.
pub(crate) fn needs_origins(opts: &Opts) -> bool {
    !matches!(origin_policy(opts), OriginPolicy::None)
}

/// Extracts up to the first two `::`-separated path segments of `debug_path` (e.g.
/// `"sqlparser::parser::Parser::parse_expr"` → `"sqlparser::parser"`).
#[cfg(test)]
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

/// Extracts a deep module prefix for fallback (non-CGU) partitioning, ignoring `::` inside `<...>`
/// generic brackets. Keeps up to 3 top-level segments while dropping the trailing item name on
/// 3-segment paths (`a::b::fn` -> `a::b`, `a::b::c::fn` -> `a::b::c`).
#[cfg(test)]
pub(crate) fn fallback_module_prefix(debug_path: &str) -> &str {
    let bytes = debug_path.as_bytes();
    let mut depth = 0u32;
    let mut second_colon = None;
    let mut colons_seen = 0u8;
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'<' => depth += 1,
            b'>' if i == 0 || bytes[i - 1] != b'-' => depth = depth.saturating_sub(1),
            b':' if depth == 0 && i + 1 < bytes.len() && bytes[i + 1] == b':' => {
                colons_seen += 1;
                if colons_seen == 2 {
                    second_colon = Some(i);
                } else if colons_seen == 3 {
                    return &debug_path[..i];
                }
                i += 2;
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    match second_colon {
        Some(pos) => &debug_path[..pos],
        None => debug_path,
    }
}

/// Derives an edit-stable [`PartitionId`], preferring the item's CGU bucket from `cgu_map`
/// (`bit 31` set) and falling back to [`partition_id_for`] (`0..64`, `bit 31` clear) for
/// synthesized or non-`.rcgu.o` items.
#[cfg(test)]
pub(crate) fn partition_id_for_with_cgu(item: &LinkItem, cgu_map: &CguPartitionMap) -> PartitionId {
    let cgu_bucket = if cgu_map.is_empty() {
        None
    } else {
        backing_object(&item.jir).and_then(|obj| cgu_map.bucket_for_object(obj))
    };
    if let Some(bucket) = cgu_bucket {
        return PartitionId {
            crate_name: item.crate_name.clone(),
            bucket,
        };
    }
    partition_id_for(item)
}

/// Derives an edit-stable `dev` [`PartitionId`] purely from `(item.crate_name, item.name)` using
/// [`stable_item_bucket`] (`0..64`, `bit 31` clear), independent of rustc CGU boundaries or total
/// item count.
pub(crate) fn partition_id_for(item: &LinkItem) -> PartitionId {
    PartitionId {
        crate_name: item.crate_name.clone(),
        bucket: stable_item_bucket(&item.crate_name, item.name.as_str(), DEV_PARTITION_BUCKETS),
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

/// Partitions `reachable` items deterministically by CGU-backed [`PartitionId`] using `cgu_map`.
#[cfg(test)]
pub(crate) fn partition_items_with_cgu(
    table: &BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    cgu_map: &CguPartitionMap,
) -> BTreeMap<PartitionId, Vec<JsName>> {
    let mut parts: BTreeMap<PartitionId, Vec<JsName>> = BTreeMap::new();
    for name in reachable {
        let Some(item) = table.get(name) else {
            continue;
        };
        let pid = partition_id_for_with_cgu(item, cgu_map);
        parts.entry(pid).or_default().push(name.clone());
    }
    for names in parts.values_mut() {
        names.sort();
        names.dedup();
    }
    parts
}

/// Partitions `reachable` items deterministically by edit-stable item-name [`PartitionId`]
/// (`0..64` per crate), sorting and deduplicating item names inside each partition.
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

pub(crate) fn is_offered_item(item: &LinkItem, _opts: &Opts) -> bool {
    item.jir.summary().is_some_and(ItemSummary::has_body)
}
