//! Stage 1 ThinLTO whole-program summary solver.
//!
//! Solves global lowering flags, closed-world CHA, summary-backed vtable/drop-glue indexes,
//! whole-program sole-caller / partition-local callee sets, cross-partition inline import lists,
//! and narrow per-partition cache keys solely from S2 [`ItemSummary`] + [`ThinSummary`] metadata
//! in `O(|reachable| + |edges|)` with **zero** S3 body decoding or S1 `Interns` inflation.

use std::collections::{BTreeMap, BTreeSet};

use rcgjs_object::item::AllocatorProvider;
use rcgjs_object::jir::hash::{Hash128, Hasher128};
use rcgjs_object::jir::semantic::DefinitionId;
use rcgjs_object::jir::types::TypeId;
use rcgjs_object::object::{ItemKind, Object, SectionId};

use crate::analysis::byte_views::ByteViewPlan;
use crate::analysis::heap::{HeapPlan, TypedHeapMode};
use crate::analysis::str_provenance::{self, StrProvenanceMode};
use crate::item::{JsName, LinkItem, LinkJir};
use crate::jir::summary::{ItemSummary, ThinFlags, ThinSummary, THIN_SUMMARY_FORMAT};
use crate::link::partition::{
    self, cache::exe_fingerprint, needs_origins, partition_items, PartitionId,
};
use crate::opts::Opts;

/// Domain-separation tag for Stage 2 ThinLTO partition cache keys.
pub(crate) const THIN_LTO_CACHE_TAG: &[u8] = b"mires.thin_lto.slice.v1\0";

/// Upper bound on cross-partition callee bodies imported read-only into any single partition.
const MAX_IMPORTS_PER_PARTITION: usize = 256;

const IMPORT_ALWAYS_MAX_BYTES: u64 = 640;
const IMPORT_PURE_LEAF_MAX_BYTES: u64 = 320;
const IMPORT_IN_LOOP_MAX_BYTES: u64 = 512;
const IMPORT_CONST_ARG_MAX_BYTES: u64 = 384;
const IMPORT_SOLE_CALLER_MAX_BYTES: u64 = 1_024;
const IMPORT_GENERAL_MAX_BYTES: u64 = 192;
const IMPORT_CLEANUP_SMALL_MAX_BYTES: u64 = 128;

/// Per-partition narrow slice of [`ThinLtoPlan`] whose `full_key` keys the Stage 2 disk cache.
///
/// Contains ONLY facts relevant to `partition` (its items, its selected cross-partition inline
/// imports, its external deps, its relevant CHA unique vtables, and compact global flags) so edits
/// to unrelated crates/partitions never invalidate this partition's cached optimized JS.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct ThinLtoPartitionSlice {
    pub(crate) partition: PartitionId,
    pub(crate) items: Vec<JsName>,
    /// Cross-partition callee names selected by Stage 1 for read-only import & inlining into this
    /// partition.
    pub(crate) inline_imports: BTreeSet<JsName>,
    /// Direct external dependency names referenced by items in this partition (excluding `items`
    /// itself).
    pub(crate) external_deps: BTreeSet<JsName>,
    /// Subset of Stage 1 CHA unique vtables relevant when this partition has virtual calls.
    pub(crate) relevant_cha: BTreeMap<DefinitionId, JsName>,
    /// Partition-local private callees whose EVERY live referrer lies inside `partition`
    /// (eligible for zero-retry partition-local sole-caller inlining / private ABI).
    pub(crate) local_only_callees: BTreeSet<JsName>,
    /// Deterministic narrow cache key covering
    /// `(exe_fp, opts_hash, global_flags, items, inline_imports, external_deps, relevant_cha)`.
    pub(crate) full_key: Hash128,
}

/// Whole-program Stage 1 ThinLTO plan solved solely over S2 summaries (zero body decoding).
#[derive(Clone, Debug)]
pub(crate) struct ThinLtoPlan {
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "whole-program partition map retained for Stage 1 diagnostics and tests"
        )
    )]
    pub(crate) partitions: BTreeMap<PartitionId, Vec<JsName>>,
    pub(crate) slices: BTreeMap<PartitionId, ThinLtoPartitionSlice>,
    pub(crate) fat_str: bool,
    pub(crate) track_panic_unwind: bool,
    pub(crate) byte_views: ByteViewPlan,
    pub(crate) heap: HeapPlan,
    /// Unique live vtable per principal trait (empty if open-world / disqualified).
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "global CHA map retained for Stage 1 diagnostics and tests; Stage 2 reads per-partition slices"
        )
    )]
    pub(crate) cha_unique_vtables: BTreeMap<DefinitionId, JsName>,
    /// `(concrete_ty, principal_trait) -> vtable JsName` built directly from S2 `ThinVtableFact`.
    pub(crate) vtables_from_summary: BTreeMap<(TypeId, Option<DefinitionId>), JsName>,
    /// `dropped_ty -> drop_glue JsName` built directly from S2 `ThinSummary::drop_glue_ty`.
    pub(crate) drop_glue_from_summary: BTreeMap<TypeId, JsName>,
    /// Callees with exactly one live caller across the whole program (`callee -> sole_caller`).
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "global sole-caller map retained for Stage 1 diagnostics and tests"
        )
    )]
    pub(crate) sole_callers: BTreeMap<JsName, JsName>,
    /// Whether any reachable item lacked a valid `ThinSummary` (forces conservative fallbacks).
    pub(crate) any_missing_summary: bool,
}

/// Stage 1 entry point: solves [`ThinLtoPlan`] solely from S2 summaries in
/// `O(|reachable| + |edges|)`.
pub(crate) fn solve_stage1(
    table: &BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    opts: &Opts,
    bigint_prefix: Option<&str>,
) -> ThinLtoPlan {
    solve_stage1_with_str_prov_mode(
        table,
        reachable,
        opts,
        bigint_prefix,
        str_provenance::env_mode(),
    )
}

/// Deterministic Stage 1 entry point with an explicit [`StrProvenanceMode`].
pub(crate) fn solve_stage1_with_str_prov_mode(
    table: &BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    opts: &Opts,
    bigint_prefix: Option<&str>,
    str_prov_mode: StrProvenanceMode,
) -> ThinLtoPlan {
    let _scope = crate::profile::scope("thin_lto.stage1");

    let partitions = partition_items(table, reachable);
    let mut reachable_set: BTreeSet<JsName> = BTreeSet::new();
    let mut item_partition: BTreeMap<JsName, PartitionId> = BTreeMap::new();
    for (pid, names) in &partitions {
        for name in names {
            reachable_set.insert(name.clone());
            item_partition.insert(name.clone(), pid.clone());
        }
    }
    let has_missing_table_item = reachable.iter().any(|name| !table.contains_key(name));

    let scan = scan_summaries(table, &reachable_set, has_missing_table_item);
    let globals = solve_globals(table, opts, &scan, str_prov_mode);
    let extra_roots: BTreeSet<&str> = opts.link.roots.iter().map(String::as_str).collect();
    let sole_callers = if has_missing_table_item {
        BTreeMap::new()
    } else {
        compute_sole_callers(table, &reachable_set, &extra_roots, &scan)
    };

    let opts_digest = thin_lto_opts_hash(opts);
    let slice_ctx = SliceBuildCtx {
        table,
        reachable_set: &reachable_set,
        opts,
        opts_digest,
        bigint_prefix,
        extra_roots: &extra_roots,
        item_partition: &item_partition,
        referrers: &scan.referrers,
        self_recursive: &scan.self_recursive,
        sole_callers: &sole_callers,
        has_missing_table_item,
        globals: &globals,
    };

    let part_entries: Vec<(&PartitionId, &Vec<JsName>)> = partitions.iter().collect();
    let built_slices: Vec<(PartitionId, ThinLtoPartitionSlice)> =
        if part_entries.len() > 4 && crate::par::num_threads() > 1 {
            crate::par::map(&part_entries, |&(pid, items)| {
                (pid.clone(), build_partition_slice(&slice_ctx, pid, items))
            })
        } else {
            part_entries
                .into_iter()
                .map(|(pid, items)| (pid.clone(), build_partition_slice(&slice_ctx, pid, items)))
                .collect()
        };
    let slices: BTreeMap<PartitionId, ThinLtoPartitionSlice> = built_slices.into_iter().collect();

    ThinLtoPlan {
        partitions,
        slices,
        fat_str: globals.fat_str,
        track_panic_unwind: globals.track_panic_unwind,
        byte_views: globals.byte_views,
        heap: globals.heap,
        cha_unique_vtables: globals.cha_unique_vtables,
        vtables_from_summary: scan.vtables_from_summary,
        drop_glue_from_summary: scan.drop_glue_from_summary,
        sole_callers,
        any_missing_summary: globals.any_missing_summary,
    }
}

/// Deterministic digest of all link/optimizer options that affect Stage 2 ThinLTO lowering.
pub(crate) fn thin_lto_opts_hash(opts: &Opts) -> Hash128 {
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.thin_lto.opts.v1\0");
    hasher.write(&partition::compute_opts_hash(opts).to_bytes());
    let opt_tuple = (
        opts.link.flat_abi,
        opts.link.thin_lto,
        crate::lower::bstr::enabled_for(opts),
    );
    let opt_bytes = postcard::to_allocvec(&opt_tuple)
        .expect("postcard serialization of ThinLTO opts is infallible");
    hash_bytes(&mut hasher, &opt_bytes);
    hasher.finish()
}

// -------------------------------------------------------------------------------------------
// Summary-only whole-program scan
// -------------------------------------------------------------------------------------------

enum ChaSlot {
    Unique(JsName),
    Disqualified,
}

#[derive(Default)]
struct SummaryScan {
    any_missing_summary: bool,
    any_uses_js_panic_error: bool,
    any_non_std_str_prov_sink: bool,
    any_raw_byte_deref: bool,
    any_host_or_zombie: bool,
    any_global_alloc: bool,
    any_non_rc_alloc: bool,
    any_box_or_unsize: bool,
    any_int_to_ptr: bool,
    any_touches_vec_internals: bool,
    any_touches_string_internals: bool,
    any_js_boundary_export: bool,
    any_vtable_missing_fact: bool,
    vtables_from_summary: BTreeMap<(TypeId, Option<DefinitionId>), JsName>,
    drop_glue_from_summary: BTreeMap<TypeId, JsName>,
    cha_slots: BTreeMap<DefinitionId, ChaSlot>,
    disqualified_traits: BTreeSet<DefinitionId>,
    referrers: BTreeMap<JsName, BTreeSet<JsName>>,
    direct_callees_by_caller: BTreeMap<JsName, BTreeSet<JsName>>,
    self_recursive: BTreeSet<JsName>,
}

struct GlobalDecisions {
    fat_str: bool,
    track_panic_unwind: bool,
    byte_views: ByteViewPlan,
    heap: HeapPlan,
    cha_unique_vtables: BTreeMap<DefinitionId, JsName>,
    any_missing_summary: bool,
}

fn valid_thin(item: &LinkItem) -> Option<&ThinSummary> {
    item.jir
        .summary()
        .and_then(ItemSummary::thin)
        .filter(|thin| thin.format == THIN_SUMMARY_FORMAT)
}

fn requires_thin_summary(item: &LinkItem) -> bool {
    item.jir.has_body()
        || matches!(
            item.kind,
            ItemKind::Fn | ItemKind::Static | ItemKind::Vtable
        )
}

fn scan_summaries(
    table: &BTreeMap<JsName, LinkItem>,
    reachable_set: &BTreeSet<JsName>,
    has_missing_table_item: bool,
) -> SummaryScan {
    let core_and_alloc_ids = partition::discover_core_and_alloc_crate_ids(table);
    let str_prov_debug =
        std::env::var_os("RCGJS_STR_PROV_DEBUG").is_some_and(|v| !v.is_empty() && v != "0");
    let mut str_prov_debug_shown = 0usize;
    if str_prov_debug {
        eprintln!(
            "[thin-str-prov] stage1 core_and_alloc_ids={core_and_alloc_ids:?} reachable={}",
            reachable_set.len()
        );
    }
    let mut scan = SummaryScan {
        any_missing_summary: has_missing_table_item,
        ..SummaryScan::default()
    };

    for name in reachable_set {
        let Some(item) = table.get(name) else {
            scan.any_missing_summary = true;
            continue;
        };

        if item.kind == ItemKind::Import && item.name.as_str() != crate::link::SHIM_NAMESPACE {
            scan.any_host_or_zombie = true;
        }
        if !item.zombies.is_empty() {
            scan.any_host_or_zombie = true;
        }
        if (item.linkage.is_exported() && item.dts.is_some())
            || (item.kind == ItemKind::Static
                && (item.linkage.is_exported() || item.linkage.is_root() || item.dts.is_some()))
        {
            scan.any_js_boundary_export = true;
        }

        for dep in &item.refs {
            if dep == name {
                scan.self_recursive.insert(name.clone());
            } else if reachable_set.contains(dep) {
                scan.referrers
                    .entry(dep.clone())
                    .or_default()
                    .insert(name.clone());
            }
        }

        let thin = valid_thin(item);
        if requires_thin_summary(item) && thin.is_none() {
            scan.any_missing_summary = true;
        }
        let Some(thin) = thin else {
            continue;
        };

        let flags = thin.flags;
        scan.any_uses_js_panic_error |= flags.contains(ThinFlags::USES_JS_PANIC_ERROR);
        if !partition::is_core_or_alloc_item(item, &core_and_alloc_ids) {
            let sink = flags.contains(ThinFlags::HAS_STR_PROV_SINK);
            if sink && str_prov_debug && str_prov_debug_shown < 25 {
                str_prov_debug_shown += 1;
                let cid = item
                    .jir
                    .summary()
                    .and_then(|s| s.key.item)
                    .map(|id| id.definition.crate_id);
                eprintln!(
                    "[thin-str-prov] sink #{str_prov_debug_shown}: crate={} cid={cid:?} name={} path={}",
                    item.crate_name,
                    name.as_str(),
                    item.debug_path
                );
            }
            scan.any_non_std_str_prov_sink |= sink;
        }
        scan.any_raw_byte_deref |= flags.contains(ThinFlags::HAS_RAW_BYTE_DEREF);
        scan.any_host_or_zombie |= flags.contains(ThinFlags::HAS_HOST_OR_ZOMBIE);
        scan.any_global_alloc |= flags.contains(ThinFlags::HAS_GLOBAL_ALLOC);
        scan.any_non_rc_alloc |= flags.contains(ThinFlags::HAS_NON_RC_ALLOC);
        scan.any_box_or_unsize |= flags.contains(ThinFlags::HAS_BOX_OR_UNSIZE);
        scan.any_int_to_ptr |= flags.contains(ThinFlags::HAS_INT_TO_PTR);
        scan.any_touches_vec_internals |= flags.contains(ThinFlags::TOUCHES_VEC_INTERNALS);
        scan.any_touches_string_internals |= flags.contains(ThinFlags::TOUCHES_STRING_INTERNALS);

        for edge in &thin.call_edges {
            if &edge.callee == name {
                scan.self_recursive.insert(name.clone());
            } else if reachable_set.contains(&edge.callee) {
                scan.referrers
                    .entry(edge.callee.clone())
                    .or_default()
                    .insert(name.clone());
                if item.kind == ItemKind::Fn && edge.call_count > 0 {
                    scan.direct_callees_by_caller
                        .entry(name.clone())
                        .or_default()
                        .insert(edge.callee.clone());
                }
            }
        }

        if let Some(dropped_ty) = thin.drop_glue_ty {
            scan.drop_glue_from_summary
                .entry(dropped_ty)
                .or_insert_with(|| name.clone());
        }

        scan.disqualified_traits
            .extend(thin.dyn_disqualified_traits.iter().copied());

        if let Some(vtable) = &thin.vtable_fact {
            scan.vtables_from_summary
                .entry((vtable.concrete, vtable.trait_ref))
                .or_insert_with(|| name.clone());
            if let Some(principal) = vtable.trait_ref {
                match scan.cha_slots.get_mut(&principal) {
                    None => {
                        scan.cha_slots
                            .insert(principal, ChaSlot::Unique(name.clone()));
                    }
                    Some(slot) => {
                        *slot = ChaSlot::Disqualified;
                    }
                }
            }
            for method in vtable.methods.iter().flatten() {
                if method != name && reachable_set.contains(method) {
                    scan.referrers
                        .entry(method.clone())
                        .or_default()
                        .insert(name.clone());
                }
            }
            // A `VtableMethod::TraitVPtr` supertrait upcast entry is recorded in `item.refs`
            // pointing at the supertrait vtable; disqualify that supertrait principal so CHA never
            // devirtualizes an upcast trait object to one subtrait implementor.
            for dep in &item.refs {
                if dep == name {
                    continue;
                }
                if let Some(sup_def) = table
                    .get(dep)
                    .filter(|dep_item| dep_item.kind == ItemKind::Vtable)
                    .and_then(valid_thin)
                    .and_then(|dep_thin| dep_thin.vtable_fact.as_ref())
                    .and_then(|vf| vf.trait_ref)
                {
                    scan.disqualified_traits.insert(sup_def);
                }
            }
        } else if item.kind == ItemKind::Vtable {
            scan.any_vtable_missing_fact = true;
        }
    }

    scan
}

fn solve_globals(
    table: &BTreeMap<JsName, LinkItem>,
    opts: &Opts,
    scan: &SummaryScan,
    str_prov_mode: StrProvenanceMode,
) -> GlobalDecisions {
    let missing = scan.any_missing_summary;

    let track_panic_unwind = missing || scan.any_uses_js_panic_error;
    let fat_str = match str_prov_mode {
        StrProvenanceMode::Fat => true,
        StrProvenanceMode::Off => false,
        StrProvenanceMode::Auto => missing || scan.any_non_std_str_prov_sink,
    };
    let byte_views = if missing || scan.any_raw_byte_deref || scan.any_host_or_zombie {
        ByteViewPlan::RawByteDerefs
    } else {
        ByteViewPlan::DirectInline
    };

    let allocator_provider = table
        .values()
        .fold(AllocatorProvider::Unknown, |acc, item| {
            acc.merge(item.allocator_provider)
        });
    let default_opt = opts.is_optimized() && allocator_provider == AllocatorProvider::Default;

    let non_rc_raw_alloc_reachable = missing || scan.any_non_rc_alloc;
    let raw_alloc_reachable = missing || scan.any_global_alloc || non_rc_raw_alloc_reachable;
    let any_boxed = missing || scan.any_box_or_unsize || scan.any_host_or_zombie;

    let typed_heap_enabled = default_opt
        && !missing
        && !scan.any_raw_byte_deref
        && !scan.any_host_or_zombie
        && !scan.any_int_to_ptr
        && !non_rc_raw_alloc_reachable;
    let native_vec_enabled = typed_heap_enabled && !scan.any_touches_vec_internals;
    let native_string_enabled = typed_heap_enabled
        && !fat_str
        && crate::lower::bstr::enabled_for(opts)
        && !scan.any_touches_string_internals;

    let heap = HeapPlan {
        typed_heap_enabled,
        typed_heap_mode: if typed_heap_enabled {
            TypedHeapMode::Unregistered
        } else {
            TypedHeapMode::Off
        },
        native_vec_enabled,
        native_string_enabled,
        raw_alloc_reachable,
        non_rc_raw_alloc_reachable,
        any_boxed,
        all_adts_boxed: any_boxed,
        all_non_adt_boxed: any_boxed,
        fat_str,
        ..HeapPlan::default()
    };

    let cha_unique_vtables = if missing
        || scan.any_host_or_zombie
        || scan.any_js_boundary_export
        || scan.any_vtable_missing_fact
    {
        BTreeMap::new()
    } else {
        scan.cha_slots
            .iter()
            .filter_map(|(&def, slot)| match slot {
                ChaSlot::Unique(vtable) if !scan.disqualified_traits.contains(&def) => {
                    Some((def, vtable.clone()))
                }
                _ => None,
            })
            .collect()
    };

    GlobalDecisions {
        fat_str,
        track_panic_unwind,
        byte_views,
        heap,
        cha_unique_vtables,
        any_missing_summary: missing,
    }
}

fn is_externally_pinned(name: &JsName, item: &LinkItem, extra_roots: &BTreeSet<&str>) -> bool {
    !item.linkage.is_internal() || item.dts.is_some() || extra_roots.contains(name.as_str())
}

fn compute_sole_callers(
    table: &BTreeMap<JsName, LinkItem>,
    reachable_set: &BTreeSet<JsName>,
    extra_roots: &BTreeSet<&str>,
    scan: &SummaryScan,
) -> BTreeMap<JsName, JsName> {
    let mut sole_callers: BTreeMap<JsName, JsName> = BTreeMap::new();
    for callee in reachable_set {
        let Some(callee_item) = table.get(callee) else {
            continue;
        };
        if callee_item.kind != ItemKind::Fn
            || is_externally_pinned(callee, callee_item, extra_roots)
            || scan.self_recursive.contains(callee)
        {
            continue;
        }
        let Some(refs) = scan.referrers.get(callee) else {
            continue;
        };
        if refs.len() != 1 {
            continue;
        }
        let caller = refs
            .iter()
            .next()
            .expect("invariant: referrer set length checked == 1");
        let caller_is_direct_fn = table
            .get(caller)
            .is_some_and(|caller_item| caller_item.kind == ItemKind::Fn)
            && scan
                .direct_callees_by_caller
                .get(caller)
                .is_some_and(|callees| callees.contains(callee));
        if caller_is_direct_fn {
            sole_callers.insert(callee.clone(), caller.clone());
        }
    }
    sole_callers
}

// -------------------------------------------------------------------------------------------
// Per-partition slice, cross-partition inline import selection, and narrow cache keying
// -------------------------------------------------------------------------------------------

struct SliceBuildCtx<'a> {
    table: &'a BTreeMap<JsName, LinkItem>,
    reachable_set: &'a BTreeSet<JsName>,
    opts: &'a Opts,
    opts_digest: Hash128,
    bigint_prefix: Option<&'a str>,
    extra_roots: &'a BTreeSet<&'a str>,
    item_partition: &'a BTreeMap<JsName, PartitionId>,
    referrers: &'a BTreeMap<JsName, BTreeSet<JsName>>,
    self_recursive: &'a BTreeSet<JsName>,
    sole_callers: &'a BTreeMap<JsName, JsName>,
    has_missing_table_item: bool,
    globals: &'a GlobalDecisions,
}

struct ImportCandidate {
    callee: JsName,
    in_loop: bool,
    inline_always: bool,
    est_bytes: u64,
}

fn is_offered_item(item: &LinkItem, opts: &Opts) -> bool {
    item.jir
        .summary()
        .is_some_and(|s| s.has_body() && opts.link.lane_classes.contains(s.class()))
}

fn build_partition_slice(
    ctx: &SliceBuildCtx<'_>,
    pid: &PartitionId,
    items: &[JsName],
) -> ThinLtoPartitionSlice {
    let own_set: BTreeSet<&JsName> = items.iter().collect();

    let mut external_deps: BTreeSet<JsName> = BTreeSet::new();
    let mut local_only_callees: BTreeSet<JsName> = BTreeSet::new();
    let mut import_candidates: BTreeMap<JsName, ImportCandidate> = BTreeMap::new();

    for name in items {
        let Some(item) = ctx.table.get(name) else {
            continue;
        };

        for dep in &item.refs {
            if !own_set.contains(dep) && ctx.table.contains_key(dep) {
                external_deps.insert(dep.clone());
            }
        }

        if !ctx.has_missing_table_item
            && item.kind == ItemKind::Fn
            && is_offered_item(item, ctx.opts)
            && !is_externally_pinned(name, item, ctx.extra_roots)
            && ctx.referrers.get(name).is_some_and(|refs| {
                !refs.is_empty()
                    && refs
                        .iter()
                        .all(|referrer| ctx.item_partition.get(referrer) == Some(pid))
            })
        {
            local_only_callees.insert(name.clone());
        }

        let Some(thin) = valid_thin(item) else {
            continue;
        };

        if let Some(vtable) = &thin.vtable_fact {
            for method in vtable.methods.iter().flatten() {
                if !own_set.contains(method) && ctx.table.contains_key(method) {
                    external_deps.insert(method.clone());
                }
            }
        }

        for edge in &thin.call_edges {
            if !own_set.contains(&edge.callee) && ctx.table.contains_key(&edge.callee) {
                external_deps.insert(edge.callee.clone());
            }
            consider_import_edge(ctx, pid, name, edge, &mut import_candidates);
        }
    }

    let inline_imports = cap_inline_imports(import_candidates);

    let has_virtual_calls = items.iter().chain(inline_imports.iter()).any(|name| {
        ctx.table
            .get(name)
            .and_then(valid_thin)
            .is_some_and(|thin| thin.flags.contains(ThinFlags::HAS_INDIRECT_OR_VIRTUAL_CALL))
    });
    let relevant_cha = if has_virtual_calls {
        ctx.globals.cha_unique_vtables.clone()
    } else {
        BTreeMap::new()
    };

    let full_key = compute_slice_full_key(
        ctx,
        pid,
        items,
        &own_set,
        &inline_imports,
        &external_deps,
        &relevant_cha,
        &local_only_callees,
    );

    ThinLtoPartitionSlice {
        partition: pid.clone(),
        items: items.to_vec(),
        inline_imports,
        external_deps,
        relevant_cha,
        local_only_callees,
        full_key,
    }
}

fn consider_import_edge(
    ctx: &SliceBuildCtx<'_>,
    caller_pid: &PartitionId,
    caller: &JsName,
    edge: &crate::jir::summary::ThinCallEdge,
    candidates: &mut BTreeMap<JsName, ImportCandidate>,
) {
    let callee = &edge.callee;
    if callee == caller || ctx.item_partition.get(callee) == Some(caller_pid) {
        return;
    }
    if !ctx.reachable_set.contains(callee) || ctx.self_recursive.contains(callee) {
        return;
    }
    let Some(callee_item) = ctx.table.get(callee) else {
        return;
    };
    if callee_item.kind != ItemKind::Fn
        || !is_offered_item(callee_item, ctx.opts)
        || !callee_item.zombies.is_empty()
    {
        return;
    }
    let Some(callee_thin) = valid_thin(callee_item) else {
        return;
    };
    if callee_thin.inline_hint.is_never()
        || callee_item
            .jir
            .summary()
            .and_then(ItemSummary::abi)
            .is_some_and(|abi| abi.inline.is_never())
    {
        return;
    }
    let flags = callee_thin.flags;
    let est_bytes = u64::from(callee_thin.est_bytes);
    if flags.contains(ThinFlags::HAS_HOST_OR_ZOMBIE) || flags.contains(ThinFlags::IS_DIVERGING) {
        return;
    }
    if flags.contains(ThinFlags::HAS_CLEANUP) && est_bytes > IMPORT_CLEANUP_SMALL_MAX_BYTES {
        return;
    }

    let inline_always = callee_thin.inline_hint.is_always();
    let is_sole_caller = ctx.sole_callers.get(callee) == Some(caller);
    let qualifies = (inline_always && est_bytes <= IMPORT_ALWAYS_MAX_BYTES)
        || (flags.contains(ThinFlags::IS_PURE_LEAF) && est_bytes <= IMPORT_PURE_LEAF_MAX_BYTES)
        || (edge.in_loop && est_bytes <= IMPORT_IN_LOOP_MAX_BYTES)
        || (edge.const_arg_mask != 0 && est_bytes <= IMPORT_CONST_ARG_MAX_BYTES)
        || (is_sole_caller && est_bytes <= IMPORT_SOLE_CALLER_MAX_BYTES)
        || est_bytes <= IMPORT_GENERAL_MAX_BYTES;

    if !qualifies {
        return;
    }

    candidates
        .entry(callee.clone())
        .and_modify(|existing| {
            existing.in_loop |= edge.in_loop;
        })
        .or_insert_with(|| ImportCandidate {
            callee: callee.clone(),
            in_loop: edge.in_loop,
            inline_always,
            est_bytes,
        });
}

fn cap_inline_imports(candidates: BTreeMap<JsName, ImportCandidate>) -> BTreeSet<JsName> {
    if candidates.len() <= MAX_IMPORTS_PER_PARTITION {
        return candidates.into_keys().collect();
    }
    let mut ranked: Vec<ImportCandidate> = candidates.into_values().collect();
    ranked.sort_by(|a, b| {
        b.in_loop
            .cmp(&a.in_loop)
            .then_with(|| b.inline_always.cmp(&a.inline_always))
            .then_with(|| a.est_bytes.cmp(&b.est_bytes))
            .then_with(|| a.callee.cmp(&b.callee))
    });
    ranked.truncate(MAX_IMPORTS_PER_PARTITION);
    ranked.into_iter().map(|c| c.callee).collect()
}

// -------------------------------------------------------------------------------------------
// Narrow per-partition cache key hashing (zero body decoding / zero S1 inflation)
// -------------------------------------------------------------------------------------------

#[expect(
    clippy::too_many_arguments,
    reason = "hashes the exact narrow partition slice components into full_key"
)]
fn compute_slice_full_key(
    ctx: &SliceBuildCtx<'_>,
    pid: &PartitionId,
    items: &[JsName],
    own_set: &BTreeSet<&JsName>,
    inline_imports: &BTreeSet<JsName>,
    external_deps: &BTreeSet<JsName>,
    relevant_cha: &BTreeMap<DefinitionId, JsName>,
    local_only_callees: &BTreeSet<JsName>,
) -> Hash128 {
    let mut hasher = Hasher128::new();
    hasher.write(THIN_LTO_CACHE_TAG);
    hasher.write(&exe_fingerprint().to_bytes());
    hasher.write(&ctx.opts_digest.to_bytes());

    match ctx.bigint_prefix {
        Some(prefix) => {
            hasher.write(&[1]);
            hash_str(&mut hasher, prefix);
        }
        None => hasher.write(&[0]),
    }

    hash_global_flags(&mut hasher, ctx.globals);

    hash_str(&mut hasher, &pid.crate_name);
    hasher.write(&[pid.bucket]);

    let load_origins = needs_origins(ctx.opts);

    // 1. Partition's own items.
    hasher.write(&(items.len() as u64).to_le_bytes());
    for name in items {
        let Some(item) = ctx.table.get(name) else {
            continue;
        };
        hash_own_item(&mut hasher, item, ctx.opts, load_origins);
    }

    // 2. Cross-partition inline imports (bodies decoded read-only into this partition).
    let mut dep_sigs: BTreeSet<&JsName> = external_deps
        .iter()
        .filter(|dep| !inline_imports.contains(*dep))
        .collect();
    hasher.write(&(inline_imports.len() as u64).to_le_bytes());
    for callee_name in inline_imports {
        hash_str(&mut hasher, callee_name.as_str());
        if let Some(callee) = ctx.table.get(callee_name) {
            hash_inline_import_item(&mut hasher, callee);
            for dep in &callee.refs {
                if !own_set.contains(dep)
                    && !inline_imports.contains(dep)
                    && ctx.table.contains_key(dep)
                {
                    dep_sigs.insert(dep);
                }
            }
        } else {
            hasher.write(&[0]);
        }
    }

    // 3. Direct external deps (and direct refs of inline imports) excluding own items & imports.
    hasher.write(&(dep_sigs.len() as u64).to_le_bytes());
    for dep_name in dep_sigs {
        hash_str(&mut hasher, dep_name.as_str());
        if let Some(dep) = ctx.table.get(dep_name) {
            hash_external_dep_item(&mut hasher, dep);
        } else {
            hasher.write(&[0]);
        }
    }

    // 4. Relevant CHA unique vtables (only populated when partition has virtual/indirect calls).
    hasher.write(&(relevant_cha.len() as u64).to_le_bytes());
    for (def_id, vtable_name) in relevant_cha {
        hasher.write(&def_id.crate_id.to_le_bytes());
        hasher.write(&def_id.local_hash.to_le_bytes());
        hash_str(&mut hasher, vtable_name.as_str());
        let vtable_sem_hash = ctx
            .table
            .get(vtable_name)
            .and_then(|it| it.jir.summary())
            .and_then(ItemSummary::semantic_hash);
        hash_opt_hash(&mut hasher, vtable_sem_hash);
    }

    // 5. Partition-local private callees.
    hasher.write(&(local_only_callees.len() as u64).to_le_bytes());
    for callee in local_only_callees {
        hash_str(&mut hasher, callee.as_str());
    }

    hasher.finish()
}

fn hash_global_flags(hasher: &mut Hasher128, globals: &GlobalDecisions) {
    let bv_tag = match globals.byte_views {
        ByteViewPlan::ProxyFreeElideScalar => 0u8,
        ByteViewPlan::DirectInline => 1u8,
        ByteViewPlan::RawByteDerefs => 2u8,
    };
    let heap = &globals.heap;
    let typed_mode_tag = match heap.typed_heap_mode {
        TypedHeapMode::Off => 0u8,
        TypedHeapMode::BlkRegistered => 1u8,
        TypedHeapMode::Unregistered => 2u8,
    };
    hasher.write(&[
        u8::from(globals.fat_str),
        u8::from(globals.track_panic_unwind),
        bv_tag,
        typed_mode_tag,
        u8::from(heap.typed_heap_enabled),
        u8::from(heap.native_vec_enabled),
        u8::from(heap.native_string_enabled),
        u8::from(heap.raw_alloc_reachable),
        u8::from(heap.non_rc_raw_alloc_reachable),
        u8::from(heap.any_boxed),
        u8::from(heap.all_adts_boxed),
        u8::from(heap.all_non_adt_boxed),
        u8::from(heap.all_zst_fields_observed),
        u8::from(heap.fat_str),
    ]);
}

fn hash_own_item(hasher: &mut Hasher128, item: &LinkItem, opts: &Opts, load_origins: bool) {
    hash_str(hasher, item.name.as_str());
    let kind_bytes =
        postcard::to_allocvec(&item.kind).expect("ItemKind serialization is infallible");
    hash_bytes(hasher, &kind_bytes);
    hash_str(hasher, &item.crate_name);
    hash_str(hasher, &item.debug_path);
    let linkage_bytes =
        postcard::to_allocvec(&item.linkage).expect("Linkage serialization is infallible");
    hash_bytes(hasher, &linkage_bytes);
    let dts_bytes = postcard::to_allocvec(&item.dts).expect("Dts serialization is infallible");
    hash_bytes(hasher, &dts_bytes);

    hasher.write(&(item.refs.len() as u64).to_le_bytes());
    for r in &item.refs {
        hash_str(hasher, r.as_str());
    }

    hasher.write(&(item.zombies.len() as u64).to_le_bytes());
    for z in &item.zombies {
        hash_str(hasher, &z.loc);
        hash_str(hasher, &z.message);
        let zkind_bytes =
            postcard::to_allocvec(&z.kind).expect("ZombieKind serialization is infallible");
        hash_bytes(hasher, &zkind_bytes);
    }

    let offered = is_offered_item(item, opts);
    hasher.write(&[u8::from(offered)]);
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
            let decline_bytes = postcard::to_allocvec(&summary.decline())
                .expect("Decline serialization is infallible");
            hash_bytes(hasher, &decline_bytes);
            if load_origins {
                let origin_bytes = postcard::to_allocvec(&summary.origin_blob())
                    .expect("BlobRef serialization is infallible");
                hash_bytes(hasher, &origin_bytes);
            }
            hash_opt_type_id(hasher, summary.thin().and_then(|thin| thin.drop_glue_ty));
        }
        None => hasher.write(&[0]),
    }

    let obj = backing_object(&item.jir);
    hash_opt_hash(
        hasher,
        obj.and_then(|o| section_checksum(o, SectionId::Interns)),
    );
    if load_origins {
        hash_opt_hash(
            hasher,
            obj.and_then(|o| section_checksum(o, SectionId::Origins)),
        );
    }
    if !offered || !item.jir.has_body() {
        hash_str(hasher, &item.js);
    }
}

fn hash_inline_import_item(hasher: &mut Hasher128, callee: &LinkItem) {
    hasher.write(&[1]);
    let kind_bytes =
        postcard::to_allocvec(&callee.kind).expect("ItemKind serialization is infallible");
    hash_bytes(hasher, &kind_bytes);
    let linkage_bytes =
        postcard::to_allocvec(&callee.linkage).expect("Linkage serialization is infallible");
    hash_bytes(hasher, &linkage_bytes);
    match callee.jir.summary() {
        Some(summary) => {
            hasher.write(&[1]);
            hash_opt_hash(hasher, summary.semantic_hash());
            let abi_bytes = postcard::to_allocvec(&summary.abi())
                .expect("AbiSignature serialization is infallible");
            hash_bytes(hasher, &abi_bytes);
            hash_opt_type_id(hasher, summary.thin().and_then(|thin| thin.drop_glue_ty));
        }
        None => hasher.write(&[0]),
    }
    let obj = backing_object(&callee.jir);
    hash_opt_hash(
        hasher,
        obj.and_then(|o| section_checksum(o, SectionId::Interns)),
    );
}

fn hash_external_dep_item(hasher: &mut Hasher128, dep: &LinkItem) {
    hasher.write(&[1]);
    let kind_bytes =
        postcard::to_allocvec(&dep.kind).expect("ItemKind serialization is infallible");
    hash_bytes(hasher, &kind_bytes);
    let linkage_bytes =
        postcard::to_allocvec(&dep.linkage).expect("Linkage serialization is infallible");
    hash_bytes(hasher, &linkage_bytes);
    match dep.jir.summary() {
        Some(summary) => {
            hasher.write(&[1]);
            hash_opt_hash(hasher, summary.semantic_hash());
            let abi_bytes = postcard::to_allocvec(&summary.abi())
                .expect("AbiSignature serialization is infallible");
            hash_bytes(hasher, &abi_bytes);
            hash_opt_type_id(hasher, summary.thin().and_then(|thin| thin.drop_glue_ty));
        }
        None => hasher.write(&[0]),
    }
    if dep.kind == ItemKind::Const || !dep.jir.has_body() {
        hash_str(hasher, &dep.js);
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

fn hash_opt_type_id(hasher: &mut Hasher128, ty: Option<TypeId>) {
    match ty {
        Some(id) => {
            hasher.write(&[1]);
            hasher.write(&id.0.to_le_bytes());
        }
        None => hasher.write(&[0]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::item::{read_object, ItemMap, Linkage};
    use crate::jir::interns::Interns;
    use crate::jir::origin::OriginTable;
    use crate::jir::semantic::{
        AbiSignature, BasicBlock, Body, BodySemantic, FnBody, InlineHint, ItemId, Local, LocalRole,
        Signature, Terminator,
    };
    use crate::jir::summary::{ItemClass, ThinCallEdge, ThinVtableFact};
    use crate::link::partition::partition_id_for;
    use crate::opts::{OptimizerConfig, Profile, ThinLtoMode};

    fn base_thin(est_bytes: u32) -> ThinSummary {
        ThinSummary {
            format: THIN_SUMMARY_FORMAT,
            flags: ThinFlags::empty(),
            inline_hint: InlineHint::None,
            block_count: 1,
            op_count: 4,
            est_bytes,
            param_count: 1,
            call_edges: Vec::new(),
            dyn_disqualified_traits: Vec::new(),
            vtable_fact: None,
            enum_escape_types: Vec::new(),
            drop_glue_ty: None,
        }
    }

    fn fn_item(
        name: &str,
        crate_name: &str,
        debug_path: &str,
        refs: &[&str],
        sem_tag: &[u8],
        thin: Option<ThinSummary>,
    ) -> LinkItem {
        let js_name = JsName::new(name.to_owned());
        let h = Hash128::of(sem_tag);
        let inline_hint = thin.as_ref().map_or(InlineHint::None, |t| t.inline_hint);
        let abi = AbiSignature {
            parameters: thin.as_ref().map_or(0, |t| u16::from(t.param_count)),
            spread: None,
            caller_location: false,
            inline: inline_hint,
        };
        let summary = ItemSummary::synthetic_available(js_name.clone(), None)
            .with_hashes(h, h)
            .with_abi(Some(abi))
            .with_class(ItemClass::SCALAR_LEAF)
            .with_thin(thin);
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
            allocator_provider: AllocatorProvider::Unknown,
            jir: LinkJir::from_summary(summary),
        }
    }

    fn vtable_item(
        name: &str,
        crate_name: &str,
        debug_path: &str,
        concrete: TypeId,
        trait_ref: Option<DefinitionId>,
        methods: &[&str],
        extra_refs: &[&str],
    ) -> LinkItem {
        let js_name = JsName::new(name.to_owned());
        let h = Hash128::of(name.as_bytes());
        let mut thin = base_thin(32);
        thin.flags = ThinFlags::HAS_BOX_OR_UNSIZE;
        thin.vtable_fact = Some(ThinVtableFact {
            concrete,
            trait_ref,
            methods: methods
                .iter()
                .map(|m| Some(JsName::new((*m).to_owned())))
                .collect(),
        });
        let summary = ItemSummary::synthetic_available(js_name.clone(), None)
            .with_kind(ItemKind::Vtable)
            .with_hashes(h, h)
            .with_class(ItemClass::VTABLE)
            .with_thin(Some(thin));
        let mut refs: BTreeSet<JsName> = methods
            .iter()
            .chain(extra_refs.iter())
            .map(|r| JsName::new((*r).to_owned()))
            .collect();
        refs.remove(&js_name);
        LinkItem {
            name: js_name,
            kind: ItemKind::Vtable,
            js: String::new(),
            refs,
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: debug_path.to_owned(),
            crate_name: crate_name.to_owned(),
            order: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: AllocatorProvider::Unknown,
            jir: LinkJir::from_summary(summary),
        }
    }

    fn distinct_module_in_crate(crate_name: &str, existing_mod: &str) -> String {
        let probe = fn_item(
            "probe_a",
            crate_name,
            &format!("{existing_mod}::f"),
            &[],
            b"a",
            Some(base_thin(32)),
        );
        let existing_pid = partition_id_for(&probe);
        (0..64)
            .map(|i| format!("{crate_name}::other_mod_{i}"))
            .find(|cand| {
                let other = fn_item(
                    "probe_b",
                    crate_name,
                    &format!("{cand}::g"),
                    &[],
                    b"b",
                    Some(base_thin(32)),
                );
                partition_id_for(&other) != existing_pid
            })
            .expect("distinct bucket exists within 64 candidates")
    }

    #[test]
    fn stage1_solves_without_decoding_any_jir_body() {
        // Build a real encoded JIR-S object so items start in `LinkJir::Encoded`.
        let mut interns = Interns::default();
        let unit_ty = TypeId(1);
        let main_path = interns.strings.intern("app::main".to_owned());
        let helper_path = interns.strings.intern("app::helper".to_owned());
        interns
            .types
            .insert(rcgjs_object::jir::types::TypeDescriptor {
                id: unit_ty,
                name: None,
                kind: rcgjs_object::jir::types::TypeKind::Tuple(Vec::new()),
                layout: rcgjs_object::jir::types::LayoutFacts::zst(),
                js: rcgjs_object::jir::types::JsFacts {
                    int: None,
                    is_indirect: false,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: unit_ty,
                    unsized_tail: None,
                    enum_repr: None,
                    pointer_form: None,
                    byte_element: false,
                    fields: Vec::new(),
                },
            });
        let make_fn_body = |local_hash: u64| {
            let mut locals = rcgjs_object::index_vec::IndexVec::new();
            locals.push(Local {
                ty: unit_ty,
                role: LocalRole::Return,
            });
            let mut blocks = rcgjs_object::index_vec::IndexVec::new();
            blocks.push(BasicBlock {
                statements: Vec::new(),
                terminator: Terminator::Return,
                cleanup: false,
            });
            Body::Function(FnBody {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 7,
                        local_hash,
                    },
                    instantiation: u128::from(local_hash),
                },
                semantic: BodySemantic::Ordinary,
                signature: Signature {
                    arguments: Vec::new(),
                    result: unit_ty,
                    abi: AbiSignature::default(),
                },
                locals,
                blocks,
            })
        };

        let main_name = JsName::new("main".to_owned());
        let helper_name = JsName::new("helper$h1".to_owned());
        let js_main = rcgjs_object::item::JsItem::new_jir(
            main_name.clone(),
            ItemKind::Fn,
            BTreeSet::from([helper_name.clone()]),
            Vec::new(),
            Linkage::exported(main_name),
            "app::main".to_owned(),
            rcgjs_object::item::JsItemPayload::encoded(rcgjs_object::item::JirItem {
                body: make_fn_body(1),
                origins: OriginTable::empty(main_path),
            }),
        );
        let js_helper = rcgjs_object::item::JsItem::new_jir(
            helper_name,
            ItemKind::Fn,
            BTreeSet::new(),
            Vec::new(),
            Linkage::internal(),
            "app::helper".to_owned(),
            rcgjs_object::item::JsItemPayload::encoded(rcgjs_object::item::JirItem {
                body: make_fn_body(2),
                origins: OriginTable::empty(helper_path),
            }),
        );
        let identity = rcgjs_object::item::ObjectIdentity::default();
        let bytes = rcgjs_object::item::write_object(
            "// app.0\n",
            &[js_main, js_helper],
            false,
            "app",
            &identity,
            interns,
            &BTreeMap::new(),
        );
        let read = read_object(&bytes)
            .expect("valid object")
            .expect("contains rcgjs object");

        let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
        for item in read.items {
            assert!(
                matches!(item.jir, LinkJir::Encoded { .. }),
                "fixture item must start in LinkJir::Encoded"
            );
            assert!(item.jir.body().is_none());
            table.insert(item.name.clone(), item);
        }
        let reachable: Vec<JsName> = table.keys().cloned().collect();
        let opts = Opts::for_profile(Profile::ReleaseFast);

        let plan = solve_stage1_with_str_prov_mode(
            &table,
            &reachable,
            &opts,
            None,
            StrProvenanceMode::Auto,
        );

        assert!(!plan.any_missing_summary);
        assert_eq!(plan.partitions.len(), plan.slices.len());
        assert!(!plan.fat_str);
        assert!(!plan.track_panic_unwind);
        assert_eq!(plan.byte_views, ByteViewPlan::DirectInline);
        assert!(!plan.heap.any_boxed);
        assert!(!plan.heap.all_adts_boxed);
        assert!(!plan.heap.all_non_adt_boxed);

        // Also exercise the top-level `solve_stage1` entry point and confirm zero body decoding.
        let plan_env = solve_stage1(&table, &reachable, &opts, None);
        assert!(!plan_env.any_missing_summary);
        assert_eq!(plan_env.partitions, plan.partitions);

        for item in table.values() {
            assert!(
                item.jir.body().is_none(),
                "Stage 1 must NEVER decode S3 body for `{}`",
                item.name.as_str()
            );
        }
    }

    #[test]
    fn cross_partition_inline_import_selection_criteria_skips_and_cap() {
        let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();

        // Caller in crate_a with edges to a matrix of callees in crate_b.
        let mut caller_thin = base_thin(200);
        let mut caller_refs: Vec<&str> = Vec::new();

        let add_edge = |thin: &mut ThinSummary,
                        refs: &mut Vec<&'static str>,
                        callee: &'static str,
                        in_loop: bool,
                        const_arg_mask: u16| {
            refs.push(callee);
            thin.call_edges.push(ThinCallEdge {
                callee: JsName::new(callee.to_owned()),
                in_loop,
                const_arg_mask,
                call_count: 1,
            });
        };

        // 1. Always-inline <= 640 (imported) vs > 640 (skipped).
        add_edge(&mut caller_thin, &mut caller_refs, "always_ok", false, 0);
        add_edge(&mut caller_thin, &mut caller_refs, "always_big", false, 0);
        // 2. Pure leaf <= 320 (imported) vs > 320 (skipped).
        add_edge(&mut caller_thin, &mut caller_refs, "leaf_ok", false, 0);
        add_edge(&mut caller_thin, &mut caller_refs, "leaf_big", false, 0);
        // 3. In-loop <= 512 (imported) vs > 512 (skipped).
        add_edge(&mut caller_thin, &mut caller_refs, "loop_ok", true, 0);
        add_edge(&mut caller_thin, &mut caller_refs, "loop_big", true, 0);
        // 4. Const-arg <= 384 (imported) vs > 384 (skipped).
        add_edge(&mut caller_thin, &mut caller_refs, "const_ok", false, 0b10);
        add_edge(&mut caller_thin, &mut caller_refs, "const_big", false, 0b01);
        // 5. Sole-caller <= 1024 (imported) vs > 1024 (skipped).
        add_edge(&mut caller_thin, &mut caller_refs, "sole_ok", false, 0);
        add_edge(&mut caller_thin, &mut caller_refs, "sole_big", false, 0);
        // 6. Small general helper <= 192 (imported) vs > 192 (skipped).
        add_edge(&mut caller_thin, &mut caller_refs, "small_ok", false, 0);
        add_edge(&mut caller_thin, &mut caller_refs, "medium_skip", false, 0);
        // 7. Skips: Never, Host, Cleanup (>128), Diverging, Self-recursive, Same-partition.
        add_edge(&mut caller_thin, &mut caller_refs, "never_tiny", true, 1);
        add_edge(&mut caller_thin, &mut caller_refs, "host_tiny", true, 1);
        add_edge(&mut caller_thin, &mut caller_refs, "cleanup_big", true, 1);
        add_edge(
            &mut caller_thin,
            &mut caller_refs,
            "diverging_tiny",
            false,
            0,
        );
        add_edge(
            &mut caller_thin,
            &mut caller_refs,
            "self_rec_tiny",
            false,
            0,
        );
        add_edge(&mut caller_thin, &mut caller_refs, "same_part_fn", false, 0);

        let mut caller = fn_item(
            "caller_a",
            "crate_a",
            "crate_a::entry::run",
            &caller_refs,
            b"caller_a",
            Some(caller_thin),
        );
        caller.linkage = Linkage::exported(caller.name.clone());
        let pid_a = partition_id_for(&caller);
        table.insert(caller.name.clone(), caller);

        // Second caller in crate_c so non-sole callees have 2 referrers.
        let shared_names = [
            "always_ok",
            "always_big",
            "leaf_ok",
            "leaf_big",
            "loop_ok",
            "loop_big",
            "const_ok",
            "const_big",
            "small_ok",
            "medium_skip",
        ];
        let mut other_caller_thin = base_thin(200);
        for &n in &shared_names {
            other_caller_thin.call_edges.push(ThinCallEdge {
                callee: JsName::new(n.to_owned()),
                in_loop: false,
                const_arg_mask: 0,
                call_count: 1,
            });
        }
        let mut other_caller = fn_item(
            "caller_c",
            "crate_c",
            "crate_c::other::run",
            &shared_names,
            b"caller_c",
            Some(other_caller_thin),
        );
        other_caller.linkage = Linkage::exported(other_caller.name.clone());
        table.insert(other_caller.name.clone(), other_caller);

        // Install crate_b callees.
        let mut insert_b = |name: &str, mut thin: ThinSummary, extra_refs: &[&str]| {
            if name == "self_rec_tiny" {
                thin.call_edges.push(ThinCallEdge {
                    callee: JsName::new(name.to_owned()),
                    in_loop: false,
                    const_arg_mask: 0,
                    call_count: 1,
                });
            }
            let item = fn_item(
                name,
                "crate_b",
                &format!("crate_b::lib::{name}"),
                extra_refs,
                name.as_bytes(),
                Some(thin),
            );
            table.insert(item.name.clone(), item);
        };

        let mut t = base_thin(640);
        t.inline_hint = InlineHint::Always;
        insert_b("always_ok", t, &[]);

        let mut t = base_thin(641);
        t.inline_hint = InlineHint::Always;
        insert_b("always_big", t, &[]);

        let mut t = base_thin(320);
        t.flags = ThinFlags::IS_PURE_LEAF;
        insert_b("leaf_ok", t, &[]);

        let mut t = base_thin(321);
        t.flags = ThinFlags::IS_PURE_LEAF;
        insert_b("leaf_big", t, &[]);

        insert_b("loop_ok", base_thin(512), &[]);
        insert_b("loop_big", base_thin(513), &[]);
        insert_b("const_ok", base_thin(384), &[]);
        insert_b("const_big", base_thin(385), &[]);
        insert_b("sole_ok", base_thin(1_024), &[]);
        insert_b("sole_big", base_thin(1_025), &[]);
        insert_b("small_ok", base_thin(192), &[]);
        insert_b("medium_skip", base_thin(250), &[]);

        let mut t = base_thin(40);
        t.inline_hint = InlineHint::Never;
        insert_b("never_tiny", t, &[]);

        let mut t = base_thin(40);
        t.flags = ThinFlags::HAS_HOST_OR_ZOMBIE;
        insert_b("host_tiny", t, &[]);

        let mut t = base_thin(200);
        t.flags = ThinFlags::HAS_CLEANUP;
        insert_b("cleanup_big", t, &[]);

        let mut t = base_thin(40);
        t.flags = ThinFlags::IS_DIVERGING;
        insert_b("diverging_tiny", t, &[]);

        insert_b("self_rec_tiny", base_thin(40), &[]);

        // Same-partition callee in crate_a::entry.
        let local_fn = fn_item(
            "same_part_fn",
            "crate_a",
            "crate_a::entry::helper",
            &[],
            b"same_part_fn",
            Some(base_thin(40)),
        );
        assert_eq!(partition_id_for(&local_fn), pid_a);
        table.insert(local_fn.name.clone(), local_fn);

        let reachable: Vec<JsName> = table.keys().cloned().collect();
        let opts = Opts::for_profile(Profile::ReleaseFast);
        let plan = solve_stage1_with_str_prov_mode(
            &table,
            &reachable,
            &opts,
            None,
            StrProvenanceMode::Auto,
        );

        let slice_a = &plan.slices[&pid_a];
        let expected_imports: BTreeSet<JsName> = [
            "always_ok",
            "leaf_ok",
            "loop_ok",
            "const_ok",
            "sole_ok",
            "small_ok",
        ]
        .into_iter()
        .map(|s| JsName::new(s.to_owned()))
        .collect();
        assert_eq!(slice_a.inline_imports, expected_imports);
        assert!(slice_a
            .local_only_callees
            .contains(&JsName::new("same_part_fn".to_owned())));
        assert_eq!(
            plan.sole_callers.get(&JsName::new("sole_ok".to_owned())),
            Some(&JsName::new("caller_a".to_owned()))
        );
        assert!(!plan
            .sole_callers
            .contains_key(&JsName::new("small_ok".to_owned())));
        assert!(!plan
            .sole_callers
            .contains_key(&JsName::new("self_rec_tiny".to_owned())));
    }

    #[test]
    fn cross_partition_inline_imports_respects_cap_and_priority() {
        let opts = Opts::for_profile(Profile::ReleaseFast);
        let mut cap_table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
        let mut cap_caller_thin = base_thin(200);
        let mut cap_refs = BTreeSet::new();
        for i in 0..300u32 {
            let callee_name = JsName::new(format!("h_{i:03}"));
            cap_refs.insert(callee_name.clone());
            let in_loop = i == 299;
            cap_caller_thin.call_edges.push(ThinCallEdge {
                callee: callee_name.clone(),
                in_loop,
                const_arg_mask: 0,
                call_count: 1,
            });
            let mut c_thin = base_thin(100 + (i % 50));
            if i == 298 {
                c_thin.inline_hint = InlineHint::Always;
            }
            let item = fn_item(
                callee_name.as_str(),
                "crate_b",
                &format!("crate_b::m::h_{i:03}"),
                &[],
                callee_name.as_str().as_bytes(),
                Some(c_thin),
            );
            cap_table.insert(callee_name, item);
        }
        let mut cap_caller = fn_item(
            "cap_root",
            "crate_a",
            "crate_a::m::root",
            &[],
            b"cap_root",
            Some(cap_caller_thin),
        );
        cap_caller.refs = cap_refs;
        cap_caller.linkage = Linkage::exported(cap_caller.name.clone());
        let cap_pid = partition_id_for(&cap_caller);
        cap_table.insert(cap_caller.name.clone(), cap_caller);

        let cap_reach: Vec<JsName> = cap_table.keys().cloned().collect();
        let cap_plan = solve_stage1_with_str_prov_mode(
            &cap_table,
            &cap_reach,
            &opts,
            None,
            StrProvenanceMode::Auto,
        );
        let cap_imports = &cap_plan.slices[&cap_pid].inline_imports;
        assert_eq!(cap_imports.len(), MAX_IMPORTS_PER_PARTITION);
        assert!(
            cap_imports.contains(&JsName::new("h_299".to_owned())),
            "in_loop callee must outrank non-loop callees under cap"
        );
        assert!(
            cap_imports.contains(&JsName::new("h_298".to_owned())),
            "inline(always) callee must outrank plain callees under cap"
        );
    }

    #[test]
    fn narrow_cache_key_ignores_unrelated_partitions_and_invalidates_on_relevant_edits() {
        let mod_p = "app::alpha";
        let mod_q = distinct_module_in_crate("app", mod_p);

        let mut p_thin = base_thin(120);
        p_thin.call_edges.push(ThinCallEdge {
            callee: JsName::new("shared_big".to_owned()),
            in_loop: false,
            const_arg_mask: 0,
            call_count: 1,
        });
        let mut p_item = fn_item(
            "p_entry",
            "app",
            &format!("{mod_p}::run"),
            &["shared_big"],
            b"p-v1",
            Some(p_thin),
        );
        p_item.linkage = Linkage::exported(p_item.name.clone());

        let mut q_item = fn_item(
            "q_entry",
            "app",
            &format!("{mod_q}::run"),
            &["shared_big"],
            b"q-v1",
            Some(base_thin(120)),
        );
        q_item.linkage = Linkage::exported(q_item.name.clone());

        // Large external dependency (> 192 bytes, 2 callers -> not imported, only external_dep).
        let dep_item = fn_item(
            "shared_big",
            "lib_dep",
            "lib_dep::util::big",
            &[],
            b"dep-v1",
            Some(base_thin(900)),
        );

        let pid_p = partition_id_for(&p_item);
        let pid_q = partition_id_for(&q_item);
        assert_ne!(pid_p, pid_q);

        let mut table_before = BTreeMap::new();
        for it in [p_item, q_item, dep_item] {
            table_before.insert(it.name.clone(), it);
        }
        let reach_before: Vec<JsName> = table_before.keys().cloned().collect();
        let opts = Opts::for_profile(Profile::ReleaseFast);

        let plan_before = solve_stage1_with_str_prov_mode(
            &table_before,
            &reach_before,
            &opts,
            None,
            StrProvenanceMode::Auto,
        );
        let key_p_before = plan_before.slices[&pid_p].full_key;
        let key_q_before = plan_before.slices[&pid_q].full_key;

        // 1. Edit unrelated partition Q AND add a brand-new item in Q: P's full_key MUST NOT move!
        let mut table_edit_q = table_before.clone();
        let mut q_edited = fn_item(
            "q_entry",
            "app",
            &format!("{mod_q}::run"),
            &["shared_big", "q_extra"],
            b"q-v2-edited",
            Some(base_thin(340)),
        );
        q_edited.linkage = Linkage::exported(q_edited.name.clone());
        let q_extra = fn_item(
            "q_extra",
            "app",
            &format!("{mod_q}::extra"),
            &[],
            b"q-extra",
            Some(base_thin(80)),
        );
        table_edit_q.insert(q_edited.name.clone(), q_edited);
        table_edit_q.insert(q_extra.name.clone(), q_extra);
        let reach_edit_q: Vec<JsName> = table_edit_q.keys().cloned().collect();
        let plan_edit_q = solve_stage1_with_str_prov_mode(
            &table_edit_q,
            &reach_edit_q,
            &opts,
            None,
            StrProvenanceMode::Auto,
        );
        assert_eq!(
            plan_edit_q.slices[&pid_p].full_key, key_p_before,
            "editing unrelated partition Q must leave partition P's full_key unchanged"
        );
        assert_ne!(
            plan_edit_q.slices[&pid_q].full_key, key_q_before,
            "editing partition Q must invalidate Q's own full_key"
        );

        // 2. Editing P's external_dep (`shared_big`) MUST invalidate P's full_key.
        let mut table_edit_dep = table_before.clone();
        table_edit_dep.insert(
            JsName::new("shared_big".to_owned()),
            fn_item(
                "shared_big",
                "lib_dep",
                "lib_dep::util::big",
                &[],
                b"dep-v2",
                Some(base_thin(900)),
            ),
        );
        let plan_edit_dep = solve_stage1_with_str_prov_mode(
            &table_edit_dep,
            &reach_before,
            &opts,
            None,
            StrProvenanceMode::Auto,
        );
        assert_ne!(plan_edit_dep.slices[&pid_p].full_key, key_p_before);

        // 3. Changing ThinLtoMode or global flags invalidates P's full_key.
        let mut opts_explicit = opts.clone();
        opts_explicit.link.thin_lto = ThinLtoMode::On;
        let plan_opts = solve_stage1_with_str_prov_mode(
            &table_before,
            &reach_before,
            &opts_explicit,
            None,
            StrProvenanceMode::Auto,
        );
        assert_ne!(plan_opts.slices[&pid_p].full_key, key_p_before);

        let plan_fat = solve_stage1_with_str_prov_mode(
            &table_before,
            &reach_before,
            &opts,
            None,
            StrProvenanceMode::Fat,
        );
        assert_ne!(plan_fat.slices[&pid_p].full_key, key_p_before);
    }

    #[test]
    fn fail_closed_when_any_reachable_item_lacks_valid_thin_summary() {
        let trait_def = DefinitionId {
            crate_id: 1,
            local_hash: 42,
        };
        let mut root_thin = base_thin(100);
        root_thin.flags = ThinFlags::HAS_INDIRECT_OR_VIRTUAL_CALL;
        let mut root = fn_item(
            "root",
            "app",
            "app::main",
            &["vt_1", "missing_fn"],
            b"root",
            Some(root_thin),
        );
        root.linkage = Linkage::exported(root.name.clone());
        root.allocator_provider = AllocatorProvider::Default;

        let vt = vtable_item(
            "vt_1",
            "app",
            "app::vt_1",
            TypeId(99),
            Some(trait_def),
            &[],
            &[],
        );

        // Missing ThinSummary on a reachable JIR-body Fn.
        let missing = fn_item("missing_fn", "dep", "dep::missing", &[], b"missing", None);

        let mut table = BTreeMap::new();
        for it in [root, vt, missing] {
            table.insert(it.name.clone(), it);
        }
        let reachable: Vec<JsName> = table.keys().cloned().collect();
        let mut opts = Opts::for_profile(Profile::ReleaseFast);
        opts.link.optimizer = OptimizerConfig::on();

        let plan = solve_stage1_with_str_prov_mode(
            &table,
            &reachable,
            &opts,
            None,
            StrProvenanceMode::Auto,
        );
        assert!(plan.any_missing_summary);
        assert!(plan.fat_str);
        assert!(plan.track_panic_unwind);
        assert_eq!(plan.byte_views, ByteViewPlan::RawByteDerefs);
        assert!(!plan.heap.typed_heap_enabled);
        assert_eq!(plan.heap.typed_heap_mode, TypedHeapMode::Off);
        assert!(!plan.heap.native_vec_enabled);
        assert!(!plan.heap.native_string_enabled);
        assert!(plan.heap.raw_alloc_reachable);
        assert!(plan.heap.non_rc_raw_alloc_reachable);
        assert!(plan.heap.any_boxed);
        assert!(plan.heap.all_adts_boxed);
        assert!(plan.heap.all_non_adt_boxed);
        assert!(plan.heap.all_zst_fields_observed);
        assert!(plan.cha_unique_vtables.is_empty());

        // Explicit `StrProvenanceMode::Off` still wins for `fat_str` while everything else stays fail-closed.
        let plan_off = solve_stage1_with_str_prov_mode(
            &table,
            &reachable,
            &opts,
            None,
            StrProvenanceMode::Off,
        );
        assert!(plan_off.any_missing_summary);
        assert!(!plan_off.fat_str);
        assert!(plan_off.track_panic_unwind);
        assert_eq!(plan_off.byte_views, ByteViewPlan::RawByteDerefs);

        // Stale format version also triggers fail-closed fallback.
        let mut bad_format_thin = base_thin(50);
        bad_format_thin.format = THIN_SUMMARY_FORMAT.wrapping_add(1);
        table.insert(
            JsName::new("missing_fn".to_owned()),
            fn_item(
                "missing_fn",
                "dep",
                "dep::missing",
                &[],
                b"missing-bad-fmt",
                Some(bad_format_thin),
            ),
        );
        let plan_bad_fmt = solve_stage1_with_str_prov_mode(
            &table,
            &reachable,
            &opts,
            None,
            StrProvenanceMode::Auto,
        );
        assert!(plan_bad_fmt.any_missing_summary);
        assert_eq!(plan_bad_fmt.byte_views, ByteViewPlan::RawByteDerefs);
        assert!(plan_bad_fmt.cha_unique_vtables.is_empty());
    }

    #[test]
    fn cha_relevant_slice_vtable_and_drop_glue_indexes_and_heap_fast_paths() {
        let trait_unique = DefinitionId {
            crate_id: 2,
            local_hash: 10,
        };
        let trait_multi = DefinitionId {
            crate_id: 2,
            local_hash: 20,
        };
        let trait_super = DefinitionId {
            crate_id: 2,
            local_hash: 30,
        };
        let trait_disq = DefinitionId {
            crate_id: 2,
            local_hash: 40,
        };

        let mut virtual_caller_thin = base_thin(80);
        virtual_caller_thin.flags = ThinFlags::HAS_INDIRECT_OR_VIRTUAL_CALL;
        virtual_caller_thin.dyn_disqualified_traits.push(trait_disq);
        let mut virtual_caller = fn_item(
            "virt_caller",
            "crate_v",
            "crate_v::dispatch::call",
            &[
                "vt_unique",
                "vt_multi_1",
                "vt_multi_2",
                "vt_super",
                "vt_disq",
                "dg_foo",
            ],
            b"virt_caller",
            Some(virtual_caller_thin),
        );
        virtual_caller.linkage = Linkage::exported(virtual_caller.name.clone());
        virtual_caller.allocator_provider = AllocatorProvider::Default;
        let pid_v = partition_id_for(&virtual_caller);

        let mut plain_caller = fn_item(
            "plain_caller",
            "crate_p",
            "crate_p::plain::run",
            &[],
            b"plain_caller",
            Some(base_thin(80)),
        );
        plain_caller.linkage = Linkage::exported(plain_caller.name.clone());
        let pid_p = partition_id_for(&plain_caller);

        let vt_unique = vtable_item(
            "vt_unique",
            "crate_t",
            "crate_t::vt_unique",
            TypeId(101),
            Some(trait_unique),
            &[],
            &["vt_super"],
        );
        let vt_multi_1 = vtable_item(
            "vt_multi_1",
            "crate_t",
            "crate_t::vt_multi_1",
            TypeId(102),
            Some(trait_multi),
            &[],
            &[],
        );
        let vt_multi_2 = vtable_item(
            "vt_multi_2",
            "crate_t",
            "crate_t::vt_multi_2",
            TypeId(103),
            Some(trait_multi),
            &[],
            &[],
        );
        let vt_super = vtable_item(
            "vt_super",
            "crate_t",
            "crate_t::vt_super",
            TypeId(101),
            Some(trait_super),
            &[],
            &[],
        );
        let vt_disq = vtable_item(
            "vt_disq",
            "crate_t",
            "crate_t::vt_disq",
            TypeId(104),
            Some(trait_disq),
            &[],
            &[],
        );

        let mut dg_thin = base_thin(40);
        dg_thin.drop_glue_ty = Some(TypeId(555));
        let dg_item = fn_item(
            "dg_foo",
            "crate_t",
            "core::ptr::drop_in_place::<Foo>",
            &[],
            b"dg_foo",
            Some(dg_thin),
        );

        let mut table = BTreeMap::new();
        for it in [
            virtual_caller,
            plain_caller,
            vt_unique,
            vt_multi_1,
            vt_multi_2,
            vt_super,
            vt_disq,
            dg_item,
        ] {
            table.insert(it.name.clone(), it);
        }
        let reachable: Vec<JsName> = table.keys().cloned().collect();
        let opts = Opts::for_profile(Profile::ReleaseFast);

        let plan = solve_stage1_with_str_prov_mode(
            &table,
            &reachable,
            &opts,
            None,
            StrProvenanceMode::Auto,
        );

        assert!(!plan.any_missing_summary);
        // Only `trait_unique` survives CHA; multi-impl, supertrait upcast, and disqualified are excluded.
        assert_eq!(plan.cha_unique_vtables.len(), 1);
        assert_eq!(
            plan.cha_unique_vtables.get(&trait_unique),
            Some(&JsName::new("vt_unique".to_owned()))
        );
        // Virtual partition gets `relevant_cha`, plain partition gets empty `relevant_cha`.
        assert_eq!(plan.slices[&pid_v].relevant_cha, plan.cha_unique_vtables);
        assert!(plan.slices[&pid_p].relevant_cha.is_empty());

        // Summary indexes populated directly from S2.
        assert_eq!(
            plan.vtables_from_summary
                .get(&(TypeId(101), Some(trait_unique))),
            Some(&JsName::new("vt_unique".to_owned()))
        );
        assert_eq!(
            plan.drop_glue_from_summary.get(&TypeId(555)),
            Some(&JsName::new("dg_foo".to_owned()))
        );

        // Default allocator + optimized + clean summaries enables Tier-A / native Vec / native String.
        assert!(plan.heap.typed_heap_enabled);
        assert_eq!(plan.heap.typed_heap_mode, TypedHeapMode::Unregistered);
        assert!(plan.heap.native_vec_enabled);
        assert!(plan.heap.native_string_enabled);
        assert!(plan.heap.any_boxed, "vtables set HAS_BOX_OR_UNSIZE");
    }

    #[test]
    fn defining_crate_id_ignores_core_alloc_monomorphizations_emitted_in_downstream_crates() {
        const CORE_CRATE_ID: u64 = 0x1111_2222_3333_4444;
        const ALLOC_CRATE_ID: u64 = 0x5555_6666_7777_8888;
        const SQLPARSER_CRATE_ID: u64 = 0x9999_aaaa_bbbb_cccc;

        let fn_with_crate_id = |name: &str,
                                emitting_crate: &str,
                                defining_crate_id: u64,
                                local_hash: u64,
                                debug_path: &str,
                                refs: &[&str],
                                flags: ThinFlags| {
            let mut item = fn_item(name, emitting_crate, debug_path, refs, name.as_bytes(), {
                let mut t = base_thin(80);
                t.flags = flags;
                Some(t)
            });
            let mut summary = item.jir.summary().expect("summary").clone();
            summary.key.item = Some(ItemId {
                definition: DefinitionId {
                    crate_id: defining_crate_id,
                    local_hash,
                },
                instantiation: u128::from(local_hash),
            });
            item.jir = LinkJir::from_summary(summary);
            item
        };

        let opts = Opts::for_profile(Profile::ReleaseFast);

        // 1. `core::str` & `alloc::string` monomorphizations (and a blanket impl) emitted inside
        // `libsqlparser.rlib` carry `HAS_STR_PROV_SINK`, while `sqlparser::parse` itself is clean.
        let mut table = BTreeMap::new();
        let core_anchor = fn_with_crate_id(
            "core_anchor",
            "core",
            CORE_CRATE_ID,
            1,
            "core::panicking::panic",
            &[],
            ThinFlags::EMPTY,
        );
        let alloc_anchor = fn_with_crate_id(
            "alloc_anchor",
            "alloc",
            ALLOC_CRATE_ID,
            2,
            "alloc::raw_vec::capacity_overflow",
            &[],
            ThinFlags::EMPTY,
        );
        let core_mono_in_sqlparser = fn_with_crate_id(
            "core_str_mono",
            "sqlparser",
            CORE_CRATE_ID,
            3,
            "core::str::<impl str>::as_ptr",
            &[],
            ThinFlags::HAS_STR_PROV_SINK,
        );
        let alloc_blanket_in_sqlparser = fn_with_crate_id(
            "alloc_to_string_mono",
            "sqlparser",
            ALLOC_CRATE_ID,
            4,
            "<T as alloc::string::ToString>::to_string",
            &[],
            ThinFlags::HAS_STR_PROV_SINK,
        );
        let mut sqlparser_user = fn_with_crate_id(
            "sqlparser_parse",
            "sqlparser",
            SQLPARSER_CRATE_ID,
            5,
            "sqlparser::parser::Parser::parse_sql",
            &["core_str_mono", "alloc_to_string_mono"],
            ThinFlags::EMPTY,
        );
        sqlparser_user.linkage = Linkage::exported(sqlparser_user.name.clone());

        for it in [
            core_anchor,
            alloc_anchor,
            core_mono_in_sqlparser,
            alloc_blanket_in_sqlparser,
            sqlparser_user,
        ] {
            table.insert(it.name.clone(), it);
        }
        let reachable: Vec<JsName> = table.keys().cloned().collect();
        let clean_plan = solve_stage1_with_str_prov_mode(
            &table,
            &reachable,
            &opts,
            None,
            StrProvenanceMode::Auto,
        );
        assert!(
            !clean_plan.fat_str,
            "core/alloc monomorphizations emitted in sqlparser must NOT trigger fat_str"
        );

        // 2. A genuine non-stdlib user function with `HAS_STR_PROV_SINK` MUST trigger `fat_str`.
        let user_sink = fn_with_crate_id(
            "sqlparser_user_sink",
            "sqlparser",
            SQLPARSER_CRATE_ID,
            6,
            "sqlparser::tokenizer::span_offset",
            &[],
            ThinFlags::HAS_STR_PROV_SINK,
        );
        table.insert(user_sink.name.clone(), user_sink);
        let reachable_sink: Vec<JsName> = table.keys().cloned().collect();
        let sink_plan = solve_stage1_with_str_prov_mode(
            &table,
            &reachable_sink,
            &opts,
            None,
            StrProvenanceMode::Auto,
        );
        assert!(
            sink_plan.fat_str,
            "non-stdlib user function with HAS_STR_PROV_SINK must trigger fat_str"
        );

        // 3. Synthetic tests where `core` and `app` share a colliding fake `crate_id` must still
        // fail closed and treat `app` as non-stdlib.
        let mut colliding_table = BTreeMap::new();
        let fake_core = fn_with_crate_id(
            "fake_core",
            "core",
            1,
            10,
            "core::str::len",
            &[],
            ThinFlags::EMPTY,
        );
        let mut fake_app = fn_with_crate_id(
            "fake_app",
            "app",
            1,
            11,
            "app::main",
            &["fake_core"],
            ThinFlags::HAS_STR_PROV_SINK,
        );
        fake_app.linkage = Linkage::exported(fake_app.name.clone());
        colliding_table.insert(fake_core.name.clone(), fake_core);
        colliding_table.insert(fake_app.name.clone(), fake_app);
        let colliding_reach: Vec<JsName> = colliding_table.keys().cloned().collect();
        let colliding_plan = solve_stage1_with_str_prov_mode(
            &colliding_table,
            &colliding_reach,
            &opts,
            None,
            StrProvenanceMode::Auto,
        );
        assert!(
            colliding_plan.fat_str,
            "colliding fake crate_id must not misclassify non-stdlib app as core/alloc"
        );
    }
}
