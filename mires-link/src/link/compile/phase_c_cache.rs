//! Daemon-RAM caches for Phase C whole-program analyses (`bounds`, `effects`, `ascii`, `post_dce`),
//! post-opt `Func` scan reuse (`OptFuncPostMeta`), and per-row `hoist_consts` / `prepare_apply`
//! CoW AST + scan reuse.
//!
//! All persisted keys are 128-bit content digests ([`Hash128`]) or [`OptFuncKey`] /
//! [`FnLowerKey`]. Every sub-cache is backed by [`BoundedLru`] with an explicit byte budget so
//! memory usage remains strictly bounded and deterministic across daemon runs.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use mires_jsast::jsast;
use mires_object::jir::hash::Hash128;
use mires_object::jir::semantic::{DefinitionId, ItemId};
use mires_object::jir::types::TypeId;

use crate::analysis::arena::{ArenaFuncLocalFacts, BoundsSnapshot};
use crate::analysis::ascii::{AsciiSnapshot, CachedAsciiFuncLocal};
use crate::analysis::effects::LocalEffectsSummary;
use crate::analysis::heap::partition_facts::{PartitionHeapFacts, PartitionHeapSolveResult};
use crate::analysis::heap::{NonAdtBoxKey, NonAdtElemKey, ZstKey};
use crate::daemon::{record_daemon_profile_hit, BoundedLru, CachedOptFunc, FnLowerKey, OptFuncKey};
use crate::item::JsName;
use crate::link::hoist_consts::{stmt_has_bigint_literal, HoistAstScan};
use crate::link::partition::cache::{ErasedCastFactsKey, HeapFactsKey, ReprFactsKey};
use crate::link::partition::PartitionId;
use crate::lower::js::ptr::cast_partition_facts::{
    ErasedCastSolveResult, PartitionErasedCastFacts,
};
use crate::opt::pipeline::OptStats;
use crate::opt::post_dce::{CachedPostDceFnScan, PostDceSnapshot};
use crate::plan::enum_repr::partition_facts::PartitionReprFacts;
use crate::plan::enum_repr::EnumReprPlan;
use crate::plan::physical_cost::LocalDelta;
use crate::plan::pod_flat::PodFlatPlan;
use mires_jir_ssa::repr::CarrierPolicy;

/// Default memory budget (32 MiB) for cached post-opt `Func` scan + type-closure metadata.
pub(crate) const DEFAULT_MAX_OPT_POST_META_BYTES: usize = 32 * 1024 * 1024;

/// Default memory budget (24 MiB) for cached per-function local effect summaries.
pub(crate) const DEFAULT_MAX_EFFECTS_LOCAL_BYTES: usize = 24 * 1024 * 1024;

/// Default memory budget (24 MiB) for cached per-function local bounds summaries.
pub(crate) const DEFAULT_MAX_BOUNDS_LOCAL_BYTES: usize = 24 * 1024 * 1024;

/// Default memory budget (16 MiB) for whole-program bounds snapshots (also capped at 1 entry).
pub(crate) const DEFAULT_MAX_BOUNDS_SNAPSHOT_BYTES: usize = 16 * 1024 * 1024;

/// Default memory budget (24 MiB) for cached per-function local ASCII provenance summaries.
pub(crate) const DEFAULT_MAX_ASCII_LOCAL_BYTES: usize = 24 * 1024 * 1024;

/// Default memory budget (16 MiB) for whole-program ASCII snapshots (also capped at 1 entry).
pub(crate) const DEFAULT_MAX_ASCII_SNAPSHOT_BYTES: usize = 16 * 1024 * 1024;

/// Default memory budget (24 MiB) for cached per-function `post_dce` scan summaries.
pub(crate) const DEFAULT_MAX_POST_DCE_LOCAL_BYTES: usize = 24 * 1024 * 1024;

/// Default memory budget (24 MiB) for whole-program `post_dce` snapshots (also capped at 1 entry).
pub(crate) const DEFAULT_MAX_POST_DCE_SNAPSHOT_BYTES: usize = 24 * 1024 * 1024;

/// Default memory budget (16 MiB across 16 shards) for per-function `PtrWorldPlan::resolve_func`
/// output digests in `compute_fn_lower_key`.
pub(crate) const DEFAULT_MAX_PTR_WORLD_RESOLVE_BYTES: usize = 16 * 1024 * 1024;

const PTR_WORLD_RESOLVE_SHARDS: usize = 16;

/// Default memory budget (64 MiB) for shared CoW retained ASTs and hoist pre-scans.
pub(crate) const DEFAULT_MAX_RETAINED_AST_BYTES: usize = 64 * 1024 * 1024;

/// Default memory budget (16 MiB) for Stage-1 whole-program `EnumReprPlan` + `PodFlatPlan` solve cache.
pub(crate) const DEFAULT_MAX_STAGE1_REPR_SOLVE_BYTES: usize = 16 * 1024 * 1024;

/// Default memory budget (24 MiB) for Stage-1 whole-program `PartitionHeapSolveResult` solve cache.
pub(crate) const DEFAULT_MAX_STAGE1_HEAP_SOLVE_BYTES: usize = 24 * 1024 * 1024;

/// Default memory budget (16 MiB) for Stage-1 whole-program `ErasedCastSolveResult` solve cache.
pub(crate) const DEFAULT_MAX_STAGE1_ECAST_SOLVE_BYTES: usize = 16 * 1024 * 1024;

/// Default memory budget (8 MiB each) for memoized Stage-1 `Key -> content_hash` tables.
pub(crate) const DEFAULT_MAX_STAGE1_CONTENT_HASH_BYTES: usize = 8 * 1024 * 1024;

/// Default memory budget (24 MiB) for edit-stable Stage-1b `PartitionReprFacts` micro-shards.
pub(crate) const DEFAULT_MAX_REPR_MICRO_SHARDS_BYTES: usize = 24 * 1024 * 1024;

/// Default memory budget (32 MiB) for cached post-DCE `CachedOptPostMeta` entries.
pub(crate) const DEFAULT_MAX_POST_DCE_POST_META_BYTES: usize = 32 * 1024 * 1024;

/// Default memory budget (24 MiB) for ABA-safe cached [`super::fn_cache::PrehashedInterns`] tables
/// retaining strong [`mires_object::item::InternsSnapshot`] provenance handles.
pub(crate) const DEFAULT_MAX_PREHASHED_INTERNS_BYTES: usize = 24 * 1024 * 1024;

/// Default memory budget (8 MiB) for cached `(enum_repr_digest, obj_content_key) -> enum_repr_hash`.
pub(crate) const DEFAULT_MAX_OBJECT_ENUM_REPR_HASH_BYTES: usize = 8 * 1024 * 1024;

/// Default memory budget (16 MiB) for edit-stable Stage-1c `PartitionErasedCastFacts` micro-shards.
pub(crate) const DEFAULT_MAX_ECAST_MICRO_SHARDS_BYTES: usize = 16 * 1024 * 1024;

/// Default memory budget (24 MiB) for cached pre-opt `Func` scan + type-closure summaries.
pub(crate) const DEFAULT_MAX_PRE_OPT_SCANS_BYTES: usize = 24 * 1024 * 1024;

/// Default memory budget (16 MiB) for ABA-safe per-`Interns` `hoist_consts` boundary walks.
pub(crate) const DEFAULT_MAX_BOUNDARY_EXCLUSIONS_BYTES: usize = 16 * 1024 * 1024;

/// Default memory budget (2 MiB) for incremental per-economic-group ABI cost screening cache.
pub(crate) const DEFAULT_MAX_ABI_SCREEN_GROUPS_BYTES: usize = 2 * 1024 * 1024;

/// Default memory budget (5 MiB) for canonical-keyed post-opt outcomes across renumbered CGU IDs.
pub(crate) const DEFAULT_MAX_CANON_OPT_OUTCOMES_BYTES: usize = 5 * 1024 * 1024;

/// Default memory budget (1 MiB) for per-static immutable `ConstTree` ASCII digest memoization.
pub(crate) const DEFAULT_MAX_ASCII_STATIC_DIGESTS_BYTES: usize = 1024 * 1024;

/// Default memory budget (2 MiB) for per-function `FnLowerKey` memoization.
pub(crate) const DEFAULT_MAX_FN_LOWER_KEY_MEMO_BYTES: usize = 2 * 1024 * 1024;

/// Default memory budget (5 MiB) for per-row `hoist_consts` AST rewrite reuse.
pub(crate) const DEFAULT_MAX_HOIST_REWRITES_BYTES: usize = 5 * 1024 * 1024;

/// Default memory budget (4 MiB) for previous-link `PartitionHeapFacts` equality fast paths.
pub(crate) const DEFAULT_MAX_STAGE1_PREV_HEAP_BYTES: usize = 4 * 1024 * 1024;

/// Per-function additive contribution inside [`CachedAbiGroupScreen`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct CachedAbiItemScreenContrib {
    pub(crate) item_digest: Hash128,
    pub(crate) delta: LocalDelta,
    pub(crate) cg_changed: bool,
}

/// Cached per-economic-group local ABI screening breakdown allowing O(|changed|) incremental
/// re-screening when only a small subset of non-clone callers in a large group changed.
#[derive(Clone, Debug)]
pub(crate) struct CachedAbiGroupScreen {
    pub(crate) total_delta: LocalDelta,
    pub(crate) cg_changed_count: u32,
    pub(crate) per_non_clone: BTreeMap<JsName, CachedAbiItemScreenContrib>,
    pub(crate) clone_source_digests: BTreeMap<JsName, Hash128>,
}

fn estimate_abi_group_screen_bytes(entry: &CachedAbiGroupScreen) -> usize {
    let mut total = std::mem::size_of::<CachedAbiGroupScreen>()
        .saturating_add(entry.per_non_clone.len().saturating_mul(112))
        .saturating_add(entry.clone_source_digests.len().saturating_mul(48));
    for name in entry
        .per_non_clone
        .keys()
        .chain(entry.clone_source_digests.keys())
    {
        total = total.saturating_add(name.as_str().len());
    }
    total.max(64)
}

/// Canonical-keyed post-opt outcome reused when a recompiled CGU renumbers raw `StrId`/`BytesId`/
/// `SourceFactId` tables without changing a function's canonical IR or types.
#[derive(Debug)]
pub(crate) struct CachedCanonOptOutcome {
    pub(crate) stats: OptStats,
    pub(crate) post_meta: Arc<CachedOptPostMeta>,
    pub(crate) post_opt_carrier_policy: Option<CarrierPolicy>,
    /// Retained source `InternsSnapshot` + post-opt [`CachedOptFunc`] when `!unchanged_by_opt`,
    /// enabling O(|ops|) raw-ID remap in `prepare_bstr_ascii_thin_lto` without re-running
    /// `prepare_opt_func`.
    pub(crate) old_interns: Option<mires_object::item::InternsSnapshot>,
    pub(crate) cached_opt: Option<Arc<CachedOptFunc>>,
}

fn estimate_canon_opt_outcome_bytes(entry: &CachedCanonOptOutcome) -> usize {
    // `post_meta` and `cached_opt` are `Arc`-shared with `opt_post_meta` / `opt_fns`; charge a
    // conservative fixed-plus-metadata footprint to bound cache growth without double-counting.
    std::mem::size_of::<CachedCanonOptOutcome>()
        .saturating_add(estimate_opt_post_meta_bytes(&entry.post_meta) / 2)
        .saturating_add(if entry.cached_opt.is_some() { 512 } else { 0 })
        .max(128)
}

/// Cached post-rewrite AST + optional updated `refs` for one retained row in `hoist_consts`
/// (`encode_internal_tags`, `split_bigint_props`, or `rewrite_pass2_items`).
#[derive(Debug)]
pub(crate) struct CachedHoistRewrite {
    pub(crate) ast: Arc<CachedRetainedAst>,
    pub(crate) refs: Option<Arc<BTreeSet<JsName>>>,
}

fn estimate_hoist_rewrite_bytes(entry: &CachedHoistRewrite) -> usize {
    let mut total = std::mem::size_of::<CachedHoistRewrite>()
        .saturating_add(estimate_retained_ast_bytes(&entry.ast));
    if let Some(refs) = &entry.refs {
        total = total.saturating_add(refs.len().saturating_mul(32));
        for r in refs.iter() {
            total = total.saturating_add(r.as_str().len());
        }
    }
    total.max(64)
}

/// Owned cached pre-opt `Func` scan and type-closure dependency summary stored in
/// [`PhaseCAnalysesMemCache`] so unchanged functions skip the full `TypeTable` BFS and `Vec`
/// sorts in `thin_lto.phase_c.pre_opt_scans`.
#[derive(Clone, Debug)]
pub(crate) struct CachedPreOptScan {
    pub(crate) carrier_policy: CarrierPolicy,
    pub(crate) canonical_func_hash: Hash128,
    pub(crate) raw_ids_func_hash: Hash128,
    pub(crate) canonical_with_types_digest: Hash128,
    pub(crate) prepare_opt_body_and_types_hash: Hash128,
    pub(crate) adt_defs: Vec<DefinitionId>,
    pub(crate) all_callees: Vec<ItemId>,
    pub(crate) all_fn_names: Vec<JsName>,
    pub(crate) referenced_static_defs: Vec<DefinitionId>,
}

fn estimate_pre_opt_scan_bytes(scan: &CachedPreOptScan) -> usize {
    let mut total = std::mem::size_of::<CachedPreOptScan>()
        .saturating_add(scan.adt_defs.len().saturating_mul(16))
        .saturating_add(
            scan.all_callees
                .len()
                .saturating_mul(std::mem::size_of::<ItemId>()),
        )
        .saturating_add(scan.referenced_static_defs.len().saturating_mul(16));
    for name in &scan.all_fn_names {
        total = total.saturating_add(name.as_str().len() + std::mem::size_of::<JsName>());
    }
    total.max(64)
}

/// Owned per-`Interns` intra-CGU boundary type-walk summary cached in [`PhaseCAnalysesMemCache`]
/// so `hoist.exclusions.boundary` skips scanning `interns.types` and transitive `TypeKind` BFS
/// for unchanged CGUs.
#[derive(Clone, Debug)]
pub(crate) struct CachedBoundaryGroupWalk {
    pub(crate) visited_types: Vec<TypeId>,
    pub(crate) fields: Vec<String>,
    pub(crate) variants: Vec<String>,
    pub(crate) pending_item_ids: Vec<ItemId>,
    pub(crate) pending_closure_exact: Vec<(DefinitionId, u128)>,
    pub(crate) pending_defs: Vec<DefinitionId>,
}

fn estimate_boundary_group_walk_bytes(walk: &CachedBoundaryGroupWalk) -> usize {
    let mut total = std::mem::size_of::<CachedBoundaryGroupWalk>()
        .saturating_add(walk.visited_types.len().saturating_mul(16))
        .saturating_add(
            walk.pending_item_ids
                .len()
                .saturating_mul(std::mem::size_of::<ItemId>()),
        )
        .saturating_add(walk.pending_closure_exact.len().saturating_mul(32))
        .saturating_add(walk.pending_defs.len().saturating_mul(16));
    for f in &walk.fields {
        total = total.saturating_add(f.len() + std::mem::size_of::<String>());
    }
    for v in &walk.variants {
        total = total.saturating_add(v.len() + std::mem::size_of::<String>());
    }
    total.max(64)
}

#[derive(Debug)]
struct CachedBoundaryGroupEntry {
    snapshot: mires_object::item::InternsSnapshot,
    walk: Arc<CachedBoundaryGroupWalk>,
    last_used_gen: AtomicU64,
}

/// Owned subset of [`super::fn_cache::FuncScanRefs`] allowing `compute_fn_lower_key` to skip
/// re-walking post-opt [`Func`](mires_jir_ssa::repr::Func) IR on `OptFuncMemCache` hits.
#[derive(Clone, Debug)]
pub(crate) struct OwnedFuncScanRefs {
    pub(crate) root_tys: Vec<TypeId>,
    pub(crate) direct_callees: Vec<ItemId>,
    pub(crate) referenced_fn_names: Vec<JsName>,
    pub(crate) referenced_static_defs: Vec<DefinitionId>,
    pub(crate) referenced_static_names: Vec<JsName>,
    /// Precomputed `const_slot_static_hash` digests (preserving `FuncScanRefs::const_slots` order)
    /// so functions containing `ConstTree::ConstSlot` literals also reuse `OwnedFuncScanRefs`.
    pub(crate) const_slot_static_hashes: Vec<u128>,
}

/// Owned finalized canonical type-closure summary cached inside [`CachedOptPostMeta`] so
/// `compute_fn_lower_key` skips the full type-table BFS and 11 `sort_unstable`/`dedup` passes
/// whenever `body_ref.fn_signature()` / `DropGlue` introduce no extra root types.
#[derive(Clone, Debug)]
pub(crate) struct OwnedTypeClosure {
    pub(crate) closure_canon_hash: Hash128,
    pub(crate) visited_tys: Vec<TypeId>,
    pub(crate) peeled_tys: Vec<TypeId>,
    pub(crate) adt_defs: Vec<DefinitionId>,
    pub(crate) dyn_principals: Vec<Option<mires_object::jir::semantic::TraitRefKey>>,
    pub(crate) closure_item_ids: Vec<ItemId>,
    pub(crate) non_adt_box_keys: Vec<NonAdtBoxKey>,
    pub(crate) non_adt_elem_keys: Vec<NonAdtElemKey>,
    pub(crate) zst_keys: Vec<ZstKey>,
    pub(crate) rc_arc_tys: Vec<TypeId>,
    pub(crate) extra_item_ids: Vec<ItemId>,
    pub(crate) extra_fn_names: Vec<JsName>,
}

/// Cached post-opt canonical digests and IR scan metadata keyed by [`OptFuncKey`].
///
/// Valid whenever `OptFuncMemCache` hits for the same `OptFuncKey` and `post_dce` did not mutate
/// the function.
#[derive(Clone, Debug)]
pub(crate) struct CachedOptPostMeta {
    /// Canonical body-only hash matching `hash_func_and_scan_with_mode(Canonical, origins=true)`.
    pub(crate) post_opt_canonical_func_hash: Hash128,
    /// Raw-ID-sensitive body hash covering every `StrId`/`BytesId`/`SourceFactId` embedded in
    /// the post-opt `Func`, used to validate cached `VerifiedFunc` reuse in `PostDceSnapshot`.
    pub(crate) post_opt_raw_ids_func_hash: Hash128,
    /// Canonical `(func + type_closure + carrier_policy)` digest for whole-program analysis caches
    /// (`ascii`, `post_dce`).
    pub(crate) post_opt_with_types_digest: Hash128,
    /// `true` iff `prepare_opt_func` left the function identical to its pre-opt input
    /// `(carrier_policy, canonical_func_hash, raw_ids_func_hash)`, allowing `OptFuncMemCache` hits
    /// to keep the caller's owned `VerifiedFunc` with zero `VerifiedFunc::clone()`.
    pub(crate) unchanged_by_opt: bool,
    /// `Some` when the function contains zero `ConstSlot`s (enabling zero-walk `compute_fn_lower_key`).
    pub(crate) owned_scan: Option<OwnedFuncScanRefs>,
    /// Finalized canonical type closure for `owned_scan.root_tys`.
    pub(crate) owned_closure: Option<OwnedTypeClosure>,
    /// Digest of `(DropGlue::ty, body_ref.fn_signature())` merged into `owned_scan.root_tys` and
    /// `owned_closure`, or `None` when computed without a `BodyRef`.
    pub(crate) body_ref_roots_hash: Option<Hash128>,
    /// Direct `Call` and `Drop` targets of the post-opt `Func`, allowing
    /// `compute_thin_lto_recursive_fns_jir` to skip re-walking `func.blocks`.
    pub(crate) direct_call_drop_targets: Vec<(ItemId, Option<JsName>)>,
}

fn estimate_opt_post_meta_bytes(meta: &CachedOptPostMeta) -> usize {
    let mut total = std::mem::size_of::<CachedOptPostMeta>();
    if let Some(scan) = &meta.owned_scan {
        total = total
            .saturating_add(scan.root_tys.len().saturating_mul(16))
            .saturating_add(
                scan.direct_callees
                    .len()
                    .saturating_mul(std::mem::size_of::<ItemId>()),
            )
            .saturating_add(
                scan.referenced_static_defs
                    .len()
                    .saturating_mul(std::mem::size_of::<DefinitionId>()),
            );
        for name in &scan.referenced_fn_names {
            total = total.saturating_add(name.as_str().len() + std::mem::size_of::<JsName>());
        }
        for name in &scan.referenced_static_names {
            total = total.saturating_add(name.as_str().len() + std::mem::size_of::<JsName>());
        }
        total = total.saturating_add(scan.const_slot_static_hashes.len().saturating_mul(16));
    }
    if let Some(closure) = &meta.owned_closure {
        total = total
            .saturating_add(closure.visited_tys.len().saturating_mul(16))
            .saturating_add(closure.peeled_tys.len().saturating_mul(16))
            .saturating_add(closure.adt_defs.len().saturating_mul(16))
            .saturating_add(closure.dyn_principals.len().saturating_mul(24))
            .saturating_add(
                closure
                    .closure_item_ids
                    .len()
                    .saturating_mul(std::mem::size_of::<ItemId>()),
            )
            .saturating_add(closure.non_adt_box_keys.len().saturating_mul(32))
            .saturating_add(closure.non_adt_elem_keys.len().saturating_mul(24))
            .saturating_add(closure.zst_keys.len().saturating_mul(24))
            .saturating_add(closure.rc_arc_tys.len().saturating_mul(16))
            .saturating_add(
                closure
                    .extra_item_ids
                    .len()
                    .saturating_mul(std::mem::size_of::<ItemId>()),
            );
        for name in &closure.extra_fn_names {
            total = total.saturating_add(name.as_str().len() + std::mem::size_of::<JsName>());
        }
    }
    for (_, opt_n) in &meta.direct_call_drop_targets {
        total = total
            .saturating_add(std::mem::size_of::<(ItemId, Option<JsName>)>())
            .saturating_add(opt_n.as_ref().map_or(0, |n| n.as_str().len()));
    }
    total.max(1)
}

fn estimate_effects_local_bytes(local: &LocalEffectsSummary) -> usize {
    let mut total = std::mem::size_of::<LocalEffectsSummary>()
        .saturating_add(local.indirect_sig_tys.len().saturating_mul(16))
        .saturating_add(local.extra_graph_indirect_sigs.len().saturating_mul(16))
        .saturating_add(local.reified_fn_ptrs.len().saturating_mul(48))
        .saturating_add(local.reified_cast_fn_ptr_tys.len().saturating_mul(16));
    for name in &local.direct_deps {
        total = total.saturating_add(name.as_str().len() + std::mem::size_of::<JsName>());
    }
    for name in &local.extra_graph_callees {
        total = total.saturating_add(name.as_str().len() + std::mem::size_of::<JsName>());
    }
    total.max(1)
}

/// Immutable retained declaration AST paired with its canonical digest and optional `hoist_consts`
/// pre-scan, held via [`Arc`] inside [`super::phase_c::Decl`] for zero-clone CoW reuse, O(1)
/// `PrepareApplyKey` computation, and cached Stage 6 pre-scans on untouched retained hits.
#[derive(Debug)]
pub(crate) struct CachedRetainedAst {
    pub(crate) stmt: Arc<jsast::Stmt>,
    pub(crate) stmt_canonical_hash: Hash128,
    pub(crate) has_bigint_literal: bool,
    pub(crate) hoist_scan: Option<HoistAstScan>,
}

impl CachedRetainedAst {
    pub(crate) fn build(
        stmt: Arc<jsast::Stmt>,
        allow_bigint: bool,
        bstr_strings: bool,
        with_hoist_scan: bool,
    ) -> Self {
        let stmt_canonical_hash = super::fn_cache::hash_stmt_to_digest(&stmt);
        let has_bigint_literal = !allow_bigint && stmt_has_bigint_literal(&stmt);
        let hoist_scan =
            with_hoist_scan.then(|| HoistAstScan::compute(&stmt, allow_bigint, bstr_strings));
        Self {
            stmt,
            stmt_canonical_hash,
            has_bigint_literal,
            hoist_scan,
        }
    }
}

fn estimate_retained_ast_bytes(entry: &CachedRetainedAst) -> usize {
    // Conservative fixed-plus-shallow estimate to stay O(1) on cache insert; exact deep AST size
    // is already bounded by `FnLowerMemCache`.
    let shallow = match entry.stmt.as_ref() {
        jsast::Stmt::FunctionDecl { body, params, .. } => {
            body.len().saturating_mul(256) + params.len().saturating_mul(32)
        }
        _ => 256,
    };
    let scan_bytes = entry
        .hoist_scan
        .as_ref()
        .map_or(0, HoistAstScan::estimate_bytes);
    std::mem::size_of::<CachedRetainedAst>()
        .saturating_add(shallow)
        .saturating_add(scan_bytes)
        .max(64)
}

fn estimate_partition_repr_facts_bytes(facts: &PartitionReprFacts) -> usize {
    std::mem::size_of::<PartitionReprFacts>()
        .saturating_add(facts.referenced_types.len().saturating_mul(16))
        .saturating_add(facts.descriptors.len().saturating_mul(192))
        .saturating_add(facts.direct_flags.len().saturating_mul(24))
        .saturating_add(facts.peeled_direct_flags.len().saturating_mul(24))
        .saturating_add(facts.closure_seeds.len().saturating_mul(24))
        .saturating_add(facts.fn_sig_edges.len().saturating_mul(48))
        .saturating_add(facts.item_signatures.len().saturating_mul(64))
        .saturating_add(facts.static_path_refs.len().saturating_mul(64))
        .saturating_add(facts.pod_flat_disqualified.len().saturating_mul(16))
        .saturating_add(facts.pod_flat_boundary_seeds.len().saturating_mul(16))
        .max(128)
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct PhaseCSubCacheStats {
    pub(crate) entries: usize,
    pub(crate) hits: u64,
    pub(crate) misses: u64,
    pub(crate) total_bytes: usize,
}

/// ABA-safe cached [`super::fn_cache::PrehashedInterns`] entry retaining a strong
/// [`mires_object::item::InternsSnapshot`] (`Arc<Object>` / `Arc<Interns>`) so the underlying
/// `&Interns` allocation can neither be freed nor mutated in-place while cached.
#[derive(Debug)]
struct CachedPrehashedInterns {
    snapshot: mires_object::item::InternsSnapshot,
    prehashed: Arc<super::fn_cache::PrehashedInterns>,
    last_used_gen: AtomicU64,
}

#[derive(Debug)]
struct CachedCanonOptEntry {
    outcome: Arc<CachedCanonOptOutcome>,
    last_used_gen: AtomicU64,
}

/// Daemon-RAM caches for Phase C whole-program analyses and per-row hoist/apply reuse.
#[derive(Debug)]
pub(crate) struct PhaseCAnalysesMemCache {
    link_gen: AtomicU64,
    opt_post_meta: Mutex<BoundedLru<OptFuncKey, Arc<CachedOptPostMeta>>>,
    effects_local: Mutex<BoundedLru<Hash128, Arc<LocalEffectsSummary>>>,
    bounds_local: Mutex<BoundedLru<Hash128, Arc<ArenaFuncLocalFacts>>>,
    bounds_snapshots: Mutex<BoundedLru<Hash128, Arc<BoundsSnapshot>>>,
    #[cfg(test)]
    bounds_snapshot_accepted: AtomicU64,
    ascii_local: Mutex<BoundedLru<Hash128, Arc<CachedAsciiFuncLocal>>>,
    ascii_snapshots: Mutex<BoundedLru<Hash128, Arc<AsciiSnapshot>>>,
    #[cfg(test)]
    ascii_snapshot_accepted: AtomicU64,
    post_dce_local: Mutex<BoundedLru<Hash128, Arc<CachedPostDceFnScan>>>,
    post_dce_snapshots: Mutex<BoundedLru<Hash128, Arc<PostDceSnapshot>>>,
    #[cfg(test)]
    post_dce_snapshot_accepted: AtomicU64,
    ptr_world_resolve: [Mutex<BoundedLru<Hash128, Hash128>>; PTR_WORLD_RESOLVE_SHARDS],
    retained_ast: Mutex<BoundedLru<FnLowerKey, Arc<CachedRetainedAst>>>,
    stage1_repr_solve: Mutex<BoundedLru<Hash128, Arc<(EnumReprPlan, PodFlatPlan)>>>,
    stage1_heap_solve: Mutex<BoundedLru<Hash128, Arc<PartitionHeapSolveResult>>>,
    stage1_ecast_solve: Mutex<BoundedLru<Hash128, Arc<Option<ErasedCastSolveResult>>>>,
    repr_content_hashes: Mutex<BoundedLru<ReprFactsKey, Hash128>>,
    heap_content_hashes: Mutex<BoundedLru<HeapFactsKey, Hash128>>,
    ecast_content_hashes: Mutex<BoundedLru<ErasedCastFactsKey, Hash128>>,
    repr_micro_shards: Mutex<BoundedLru<Hash128, Arc<PartitionReprFacts>>>,
    ecast_micro_shards: Mutex<BoundedLru<Hash128, (Arc<PartitionErasedCastFacts>, Hash128)>>,
    object_enum_repr_hashes: Mutex<BoundedLru<Hash128, Hash128>>,
    pre_opt_scans: Mutex<BoundedLru<Hash128, Arc<CachedPreOptScan>>>,
    boundary_exclusions: Mutex<BoundedLru<(usize, Hash128), CachedBoundaryGroupEntry>>,
    post_dce_post_meta: Mutex<BoundedLru<Hash128, Arc<CachedOptPostMeta>>>,
    prehashed_interns: Mutex<BoundedLru<usize, CachedPrehashedInterns>>,
    abi_screen_groups: Mutex<BoundedLru<Hash128, Arc<CachedAbiGroupScreen>>>,
    canon_opt_outcomes: Mutex<BoundedLru<Hash128, CachedCanonOptEntry>>,
    ascii_static_digests: Mutex<BoundedLru<Hash128, Hash128>>,
    fn_lower_key_memo: Mutex<BoundedLru<Hash128, FnLowerKey>>,
    hoist_rewrites: Mutex<BoundedLru<Hash128, Arc<CachedHoistRewrite>>>,
    stage1_prev_heap_facts: Mutex<BoundedLru<PartitionId, (Arc<PartitionHeapFacts>, Hash128)>>,
}

impl Default for PhaseCAnalysesMemCache {
    fn default() -> Self {
        Self::new()
    }
}

impl PhaseCAnalysesMemCache {
    pub(crate) fn new() -> Self {
        Self::with_budgets(
            DEFAULT_MAX_OPT_POST_META_BYTES,
            DEFAULT_MAX_EFFECTS_LOCAL_BYTES,
            DEFAULT_MAX_BOUNDS_LOCAL_BYTES,
            DEFAULT_MAX_BOUNDS_SNAPSHOT_BYTES,
            DEFAULT_MAX_ASCII_LOCAL_BYTES,
            DEFAULT_MAX_POST_DCE_LOCAL_BYTES,
            DEFAULT_MAX_RETAINED_AST_BYTES,
        )
    }

    pub(crate) fn with_budgets(
        opt_post_meta_bytes: usize,
        effects_local_bytes: usize,
        bounds_local_bytes: usize,
        bounds_snapshot_bytes: usize,
        ascii_local_bytes: usize,
        post_dce_local_bytes: usize,
        retained_ast_bytes: usize,
    ) -> Self {
        let per_shard_pw = (DEFAULT_MAX_PTR_WORLD_RESOLVE_BYTES / PTR_WORLD_RESOLVE_SHARDS).max(64);
        Self {
            link_gen: AtomicU64::new(1),
            opt_post_meta: Mutex::new(BoundedLru::new(opt_post_meta_bytes)),
            effects_local: Mutex::new(BoundedLru::new(effects_local_bytes)),
            bounds_local: Mutex::new(BoundedLru::new(bounds_local_bytes)),
            bounds_snapshots: Mutex::new(BoundedLru::new(bounds_snapshot_bytes)),
            #[cfg(test)]
            bounds_snapshot_accepted: AtomicU64::new(0),
            ascii_local: Mutex::new(BoundedLru::new(ascii_local_bytes)),
            ascii_snapshots: Mutex::new(BoundedLru::new(DEFAULT_MAX_ASCII_SNAPSHOT_BYTES)),
            #[cfg(test)]
            ascii_snapshot_accepted: AtomicU64::new(0),
            post_dce_local: Mutex::new(BoundedLru::new(post_dce_local_bytes)),
            post_dce_snapshots: Mutex::new(BoundedLru::new(DEFAULT_MAX_POST_DCE_SNAPSHOT_BYTES)),
            #[cfg(test)]
            post_dce_snapshot_accepted: AtomicU64::new(0),
            ptr_world_resolve: std::array::from_fn(|_| Mutex::new(BoundedLru::new(per_shard_pw))),
            retained_ast: Mutex::new(BoundedLru::new(retained_ast_bytes)),
            stage1_repr_solve: Mutex::new(BoundedLru::new(DEFAULT_MAX_STAGE1_REPR_SOLVE_BYTES)),
            stage1_heap_solve: Mutex::new(BoundedLru::new(DEFAULT_MAX_STAGE1_HEAP_SOLVE_BYTES)),
            stage1_ecast_solve: Mutex::new(BoundedLru::new(DEFAULT_MAX_STAGE1_ECAST_SOLVE_BYTES)),
            repr_content_hashes: Mutex::new(BoundedLru::new(DEFAULT_MAX_STAGE1_CONTENT_HASH_BYTES)),
            heap_content_hashes: Mutex::new(BoundedLru::new(DEFAULT_MAX_STAGE1_CONTENT_HASH_BYTES)),
            ecast_content_hashes: Mutex::new(BoundedLru::new(
                DEFAULT_MAX_STAGE1_CONTENT_HASH_BYTES,
            )),
            repr_micro_shards: Mutex::new(BoundedLru::new(DEFAULT_MAX_REPR_MICRO_SHARDS_BYTES)),
            ecast_micro_shards: Mutex::new(BoundedLru::new(DEFAULT_MAX_ECAST_MICRO_SHARDS_BYTES)),
            object_enum_repr_hashes: Mutex::new(BoundedLru::new(
                DEFAULT_MAX_OBJECT_ENUM_REPR_HASH_BYTES,
            )),
            pre_opt_scans: Mutex::new(BoundedLru::new(DEFAULT_MAX_PRE_OPT_SCANS_BYTES)),
            boundary_exclusions: Mutex::new(BoundedLru::new(DEFAULT_MAX_BOUNDARY_EXCLUSIONS_BYTES)),
            post_dce_post_meta: Mutex::new(BoundedLru::new(DEFAULT_MAX_POST_DCE_POST_META_BYTES)),
            prehashed_interns: Mutex::new(BoundedLru::new(DEFAULT_MAX_PREHASHED_INTERNS_BYTES)),
            abi_screen_groups: Mutex::new(BoundedLru::new(DEFAULT_MAX_ABI_SCREEN_GROUPS_BYTES)),
            canon_opt_outcomes: Mutex::new(BoundedLru::new(DEFAULT_MAX_CANON_OPT_OUTCOMES_BYTES)),
            ascii_static_digests: Mutex::new(BoundedLru::new(
                DEFAULT_MAX_ASCII_STATIC_DIGESTS_BYTES,
            )),
            fn_lower_key_memo: Mutex::new(BoundedLru::new(DEFAULT_MAX_FN_LOWER_KEY_MEMO_BYTES)),
            hoist_rewrites: Mutex::new(BoundedLru::new(DEFAULT_MAX_HOIST_REWRITES_BYTES)),
            stage1_prev_heap_facts: Mutex::new(BoundedLru::new(DEFAULT_MAX_STAGE1_PREV_HEAP_BYTES)),
        }
    }

    pub(crate) fn clear(&self) {
        self.opt_post_meta
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.effects_local
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.bounds_local
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.bounds_snapshots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        #[cfg(test)]
        self.bounds_snapshot_accepted.store(0, Ordering::Relaxed);
        self.ascii_local
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.ascii_snapshots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        #[cfg(test)]
        self.ascii_snapshot_accepted.store(0, Ordering::Relaxed);
        self.post_dce_local
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.post_dce_snapshots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        #[cfg(test)]
        self.post_dce_snapshot_accepted.store(0, Ordering::Relaxed);
        for shard in &self.ptr_world_resolve {
            shard
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clear();
        }
        self.retained_ast
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.stage1_repr_solve
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.stage1_heap_solve
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.stage1_ecast_solve
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.repr_content_hashes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.heap_content_hashes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.ecast_content_hashes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.repr_micro_shards
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.ecast_micro_shards
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.object_enum_repr_hashes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.pre_opt_scans
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.boundary_exclusions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.post_dce_post_meta
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.prehashed_interns
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.abi_screen_groups
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.canon_opt_outcomes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.ascii_static_digests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.fn_lower_key_memo
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.hoist_rewrites
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.stage1_prev_heap_facts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }

    /// Returns the total estimated resident byte footprint across all Phase C and Stage 1
    /// analysis sub-caches.
    pub(crate) fn estimated_bytes(&self) -> usize {
        let mut total = 0usize;
        let add = |acc: &mut usize, w: usize| {
            *acc = acc.saturating_add(w);
        };
        add(
            &mut total,
            self.opt_post_meta
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .total_weight(),
        );
        add(
            &mut total,
            self.effects_local
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .total_weight(),
        );
        add(
            &mut total,
            self.bounds_local
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .total_weight(),
        );
        add(
            &mut total,
            self.bounds_snapshots
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .total_weight(),
        );
        add(
            &mut total,
            self.ascii_local
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .total_weight(),
        );
        add(
            &mut total,
            self.ascii_snapshots
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .total_weight(),
        );
        add(
            &mut total,
            self.post_dce_local
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .total_weight(),
        );
        add(
            &mut total,
            self.post_dce_snapshots
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .total_weight(),
        );
        for shard in &self.ptr_world_resolve {
            add(
                &mut total,
                shard
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .total_weight(),
            );
        }
        add(
            &mut total,
            self.retained_ast
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .total_weight(),
        );
        add(
            &mut total,
            self.stage1_repr_solve
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .total_weight(),
        );
        add(
            &mut total,
            self.stage1_heap_solve
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .total_weight(),
        );
        add(
            &mut total,
            self.stage1_ecast_solve
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .total_weight(),
        );
        add(
            &mut total,
            self.repr_content_hashes
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .total_weight(),
        );
        add(
            &mut total,
            self.heap_content_hashes
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .total_weight(),
        );
        add(
            &mut total,
            self.ecast_content_hashes
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .total_weight(),
        );
        add(
            &mut total,
            self.repr_micro_shards
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .total_weight(),
        );
        add(
            &mut total,
            self.ecast_micro_shards
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .total_weight(),
        );
        add(
            &mut total,
            self.object_enum_repr_hashes
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .total_weight(),
        );
        add(
            &mut total,
            self.pre_opt_scans
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .total_weight(),
        );
        add(
            &mut total,
            self.boundary_exclusions
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .total_weight(),
        );
        add(
            &mut total,
            self.post_dce_post_meta
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .total_weight(),
        );
        add(
            &mut total,
            self.prehashed_interns
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .total_weight(),
        );
        add(
            &mut total,
            self.abi_screen_groups
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .total_weight(),
        );
        add(
            &mut total,
            self.canon_opt_outcomes
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .total_weight(),
        );
        add(
            &mut total,
            self.ascii_static_digests
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .total_weight(),
        );
        add(
            &mut total,
            self.fn_lower_key_memo
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .total_weight(),
        );
        add(
            &mut total,
            self.hoist_rewrites
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .total_weight(),
        );
        add(
            &mut total,
            self.stage1_prev_heap_facts
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .total_weight(),
        );
        total
    }

    /// Deterministically evicts least-recently-used entries across sub-caches in rebuildable
    /// priority order until [`Self::estimated_bytes`] is at most `target_bytes`, returning the
    /// total estimated bytes freed.
    pub(crate) fn trim_to_bytes(&self, target_bytes: usize) -> usize {
        let before = self.estimated_bytes();
        let mut excess = before.saturating_sub(target_bytes);
        if excess == 0 {
            return 0;
        }
        fn trim_lru<K: Ord + Clone, V>(
            lock: &Mutex<BoundedLru<K, V>>,
            excess: &mut usize,
            freed_total: &mut usize,
        ) {
            if *excess == 0 {
                return;
            }
            let mut guard = lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let cur = guard.total_weight();
            if cur > 0 {
                let freed = guard.evict_to_weight(cur.saturating_sub(*excess));
                *excess = excess.saturating_sub(freed);
                *freed_total = freed_total.saturating_add(freed);
            }
        }
        let mut freed_total = 0usize;
        // Evict downstream AST/hoist/metadata caches first, retaining small Stage-1 hash/solve
        // caches longest.
        trim_lru(&self.retained_ast, &mut excess, &mut freed_total);
        trim_lru(&self.hoist_rewrites, &mut excess, &mut freed_total);
        trim_lru(&self.canon_opt_outcomes, &mut excess, &mut freed_total);
        trim_lru(&self.post_dce_post_meta, &mut excess, &mut freed_total);
        trim_lru(&self.opt_post_meta, &mut excess, &mut freed_total);
        trim_lru(&self.pre_opt_scans, &mut excess, &mut freed_total);
        trim_lru(&self.prehashed_interns, &mut excess, &mut freed_total);
        trim_lru(&self.boundary_exclusions, &mut excess, &mut freed_total);
        trim_lru(&self.post_dce_snapshots, &mut excess, &mut freed_total);
        trim_lru(&self.post_dce_local, &mut excess, &mut freed_total);
        trim_lru(&self.bounds_snapshots, &mut excess, &mut freed_total);
        trim_lru(&self.bounds_local, &mut excess, &mut freed_total);
        trim_lru(&self.ascii_snapshots, &mut excess, &mut freed_total);
        trim_lru(&self.ascii_local, &mut excess, &mut freed_total);
        trim_lru(&self.effects_local, &mut excess, &mut freed_total);
        trim_lru(&self.abi_screen_groups, &mut excess, &mut freed_total);
        trim_lru(&self.fn_lower_key_memo, &mut excess, &mut freed_total);
        for shard in &self.ptr_world_resolve {
            trim_lru(shard, &mut excess, &mut freed_total);
        }
        trim_lru(&self.stage1_prev_heap_facts, &mut excess, &mut freed_total);
        trim_lru(&self.repr_micro_shards, &mut excess, &mut freed_total);
        trim_lru(&self.ecast_micro_shards, &mut excess, &mut freed_total);
        trim_lru(&self.stage1_heap_solve, &mut excess, &mut freed_total);
        trim_lru(&self.stage1_repr_solve, &mut excess, &mut freed_total);
        trim_lru(&self.stage1_ecast_solve, &mut excess, &mut freed_total);
        trim_lru(&self.repr_content_hashes, &mut excess, &mut freed_total);
        trim_lru(&self.heap_content_hashes, &mut excess, &mut freed_total);
        trim_lru(&self.ecast_content_hashes, &mut excess, &mut freed_total);
        trim_lru(&self.object_enum_repr_hashes, &mut excess, &mut freed_total);
        trim_lru(&self.ascii_static_digests, &mut excess, &mut freed_total);
        freed_total
    }

    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "single-key lookup retained for unit tests and fallbacks"
        )
    )]
    pub(crate) fn get_opt_post_meta(&self, key: OptFuncKey) -> Option<Arc<CachedOptPostMeta>> {
        let hit = self
            .opt_post_meta
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key)
            .map(Arc::clone);
        if hit.is_some() {
            record_daemon_profile_hit("daemon.phase_c_opt_post_meta_hit");
        }
        hit
    }

    pub(crate) fn get_opt_post_meta_batch(
        &self,
        keys: &[OptFuncKey],
    ) -> Vec<Option<Arc<CachedOptPostMeta>>> {
        let mut guard = self
            .opt_post_meta
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut hits = 0usize;
        let out: Vec<Option<Arc<CachedOptPostMeta>>> = keys
            .iter()
            .map(|k| {
                let hit = guard.get(k).map(Arc::clone);
                if hit.is_some() {
                    hits += 1;
                }
                hit
            })
            .collect();
        drop(guard);
        for _ in 0..hits {
            record_daemon_profile_hit("daemon.phase_c_opt_post_meta_hit");
        }
        out
    }

    #[cfg(test)]
    pub(crate) fn insert_opt_post_meta(&self, key: OptFuncKey, entry: Arc<CachedOptPostMeta>) {
        let bytes = estimate_opt_post_meta_bytes(&entry);
        self.opt_post_meta
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(key, entry, bytes);
    }

    pub(crate) fn insert_opt_post_meta_batch(
        &self,
        entries: impl IntoIterator<Item = (OptFuncKey, Arc<CachedOptPostMeta>)>,
    ) {
        let mut guard = self
            .opt_post_meta
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (key, entry) in entries {
            let bytes = estimate_opt_post_meta_bytes(&entry);
            guard.insert(key, entry, bytes);
        }
    }

    pub(crate) fn get_effects_local_batch(
        &self,
        keys: &[Hash128],
    ) -> Vec<Option<Arc<LocalEffectsSummary>>> {
        let mut guard = self
            .effects_local
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut hits = 0usize;
        let out: Vec<Option<Arc<LocalEffectsSummary>>> = keys
            .iter()
            .map(|k| {
                let hit = guard.get(k).map(Arc::clone);
                if hit.is_some() {
                    hits += 1;
                }
                hit
            })
            .collect();
        drop(guard);
        for _ in 0..hits {
            record_daemon_profile_hit("daemon.phase_c_effects_hit");
        }
        out
    }

    pub(crate) fn insert_effects_local_batch(
        &self,
        entries: impl IntoIterator<Item = (Hash128, Arc<LocalEffectsSummary>)>,
    ) {
        let mut guard = self
            .effects_local
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (key, entry) in entries {
            let bytes = estimate_effects_local_bytes(&entry);
            guard.insert(key, entry, bytes);
        }
    }

    pub(crate) fn get_bounds_snapshot(&self, env_digest: Hash128) -> Option<Arc<BoundsSnapshot>> {
        self.bounds_snapshots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&env_digest)
            .map(Arc::clone)
    }

    pub(crate) fn insert_bounds_snapshot(
        &self,
        env_digest: Hash128,
        snapshot: Arc<BoundsSnapshot>,
    ) {
        let bytes = snapshot.estimate_bytes();
        let mut guard = self
            .bounds_snapshots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // Keep only the latest whole-program snapshot to bound retained `ProgramBoundsFacts`.
        if guard.get(&env_digest).is_none() {
            guard.clear();
        }
        guard.insert(env_digest, snapshot, bytes);
    }

    pub(crate) fn get_bounds_local_batch(
        &self,
        keys: &[Hash128],
    ) -> Vec<Option<Arc<ArenaFuncLocalFacts>>> {
        let mut guard = self
            .bounds_local
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut hits = 0usize;
        let out: Vec<Option<Arc<ArenaFuncLocalFacts>>> = keys
            .iter()
            .map(|k| {
                let hit = guard.get(k).map(Arc::clone);
                if hit.is_some() {
                    hits += 1;
                }
                hit
            })
            .collect();
        drop(guard);
        for _ in 0..hits {
            record_daemon_profile_hit("daemon.phase_c_bounds_fn_hit");
        }
        out
    }

    pub(crate) fn insert_bounds_local_batch(
        &self,
        entries: impl IntoIterator<Item = (Hash128, Arc<ArenaFuncLocalFacts>)>,
    ) {
        let mut guard = self
            .bounds_local
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (key, entry) in entries {
            let bytes = entry.estimate_bytes();
            guard.insert(key, entry, bytes);
        }
    }

    pub(crate) fn get_ascii_local_batch(
        &self,
        keys: &[Hash128],
    ) -> Vec<Option<Arc<CachedAsciiFuncLocal>>> {
        let mut guard = self
            .ascii_local
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut hits = 0usize;
        let out: Vec<Option<Arc<CachedAsciiFuncLocal>>> = keys
            .iter()
            .map(|k| {
                let hit = guard.get(k).map(Arc::clone);
                if hit.is_some() {
                    hits += 1;
                }
                hit
            })
            .collect();
        drop(guard);
        for _ in 0..hits {
            record_daemon_profile_hit("daemon.phase_c_ascii_hit");
        }
        out
    }

    pub(crate) fn insert_ascii_local_batch(
        &self,
        entries: impl IntoIterator<Item = (Hash128, Arc<CachedAsciiFuncLocal>)>,
    ) {
        let mut guard = self
            .ascii_local
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (key, entry) in entries {
            let bytes = entry.estimate_bytes();
            guard.insert(key, entry, bytes);
        }
    }

    pub(crate) fn get_post_dce_local_batch(
        &self,
        keys: &[Hash128],
    ) -> Vec<Option<Arc<CachedPostDceFnScan>>> {
        let mut guard = self
            .post_dce_local
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut hits = 0usize;
        let out: Vec<Option<Arc<CachedPostDceFnScan>>> = keys
            .iter()
            .map(|k| {
                let hit = guard.get(k).map(Arc::clone);
                if hit.is_some() {
                    hits += 1;
                }
                hit
            })
            .collect();
        drop(guard);
        for _ in 0..hits {
            record_daemon_profile_hit("daemon.phase_c_post_dce_hit");
        }
        out
    }

    pub(crate) fn insert_post_dce_local_batch(
        &self,
        entries: impl IntoIterator<Item = (Hash128, Arc<CachedPostDceFnScan>)>,
    ) {
        let mut guard = self
            .post_dce_local
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (key, entry) in entries {
            let bytes = entry.estimate_bytes();
            guard.insert(key, entry, bytes);
        }
    }

    pub(crate) fn record_bounds_snapshot_hit(&self) {
        #[cfg(test)]
        self.bounds_snapshot_accepted
            .fetch_add(1, Ordering::Relaxed);
        record_daemon_profile_hit("daemon.phase_c_bounds_snapshot_hit");
    }

    pub(crate) fn record_ascii_snapshot_hit(&self) {
        #[cfg(test)]
        self.ascii_snapshot_accepted.fetch_add(1, Ordering::Relaxed);
        record_daemon_profile_hit("daemon.phase_c_ascii_snapshot_hit");
    }

    pub(crate) fn record_post_dce_snapshot_hit(&self) {
        #[cfg(test)]
        self.post_dce_snapshot_accepted
            .fetch_add(1, Ordering::Relaxed);
        record_daemon_profile_hit("daemon.phase_c_post_dce_snapshot_hit");
    }

    pub(crate) fn get_ascii_snapshot(&self, env_digest: Hash128) -> Option<Arc<AsciiSnapshot>> {
        self.ascii_snapshots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&env_digest)
            .map(Arc::clone)
    }

    pub(crate) fn insert_ascii_snapshot(&self, env_digest: Hash128, snapshot: Arc<AsciiSnapshot>) {
        let bytes = snapshot.estimate_bytes();
        let mut guard = self
            .ascii_snapshots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.get(&env_digest).is_none() {
            guard.clear();
        }
        guard.insert(env_digest, snapshot, bytes);
    }

    pub(crate) fn get_post_dce_snapshot(
        &self,
        env_digest: Hash128,
    ) -> Option<Arc<PostDceSnapshot>> {
        self.post_dce_snapshots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&env_digest)
            .map(Arc::clone)
    }

    pub(crate) fn insert_post_dce_snapshot(
        &self,
        env_digest: Hash128,
        snapshot: Arc<PostDceSnapshot>,
    ) {
        let bytes = snapshot.estimate_bytes();
        let mut guard = self
            .post_dce_snapshots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.get(&env_digest).is_none() {
            guard.clear();
        }
        guard.insert(env_digest, snapshot, bytes);
    }

    #[inline]
    pub(crate) fn get_ptr_world_resolve(&self, key: Hash128) -> Option<Hash128> {
        let shard = (key.lo as usize) & (PTR_WORLD_RESOLVE_SHARDS - 1);
        let hit = self.ptr_world_resolve[shard]
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key)
            .copied();
        if hit.is_some() {
            record_daemon_profile_hit("daemon.phase_c_ptr_world_resolve_hit");
        }
        hit
    }

    #[inline]
    pub(crate) fn insert_ptr_world_resolve(&self, key: Hash128, digest: Hash128) {
        let shard = (key.lo as usize) & (PTR_WORLD_RESOLVE_SHARDS - 1);
        self.ptr_world_resolve[shard]
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(key, digest, 48);
    }

    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "single-key lookup retained for unit tests")
    )]
    pub(crate) fn get_retained_ast(&self, key: FnLowerKey) -> Option<Arc<CachedRetainedAst>> {
        let hit = self
            .retained_ast
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key)
            .map(Arc::clone);
        if hit.is_some() {
            record_daemon_profile_hit("daemon.phase_c_retained_ast_hit");
        }
        hit
    }

    pub(crate) fn get_retained_ast_batch(
        &self,
        keys: &[FnLowerKey],
    ) -> Vec<Option<Arc<CachedRetainedAst>>> {
        let mut guard = self
            .retained_ast
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut hits = 0usize;
        let out: Vec<Option<Arc<CachedRetainedAst>>> = keys
            .iter()
            .map(|k| {
                let hit = guard.get(k).map(Arc::clone);
                if hit.is_some() {
                    hits += 1;
                }
                hit
            })
            .collect();
        drop(guard);
        for _ in 0..hits {
            record_daemon_profile_hit("daemon.phase_c_retained_ast_hit");
        }
        out
    }

    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "single-key insert retained for unit tests")
    )]
    pub(crate) fn insert_retained_ast(&self, key: FnLowerKey, entry: Arc<CachedRetainedAst>) {
        let bytes = estimate_retained_ast_bytes(&entry);
        self.retained_ast
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(key, entry, bytes);
    }

    pub(crate) fn insert_retained_ast_batch(
        &self,
        entries: impl IntoIterator<Item = (FnLowerKey, Arc<CachedRetainedAst>)>,
    ) {
        let mut guard = self
            .retained_ast
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (key, entry) in entries {
            let bytes = estimate_retained_ast_bytes(&entry);
            guard.insert(key, entry, bytes);
        }
    }

    pub(crate) fn get_stage1_repr_solve(
        &self,
        key: Hash128,
    ) -> Option<Arc<(EnumReprPlan, PodFlatPlan)>> {
        let hit = self
            .stage1_repr_solve
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key)
            .map(Arc::clone);
        if hit.is_some() {
            record_daemon_profile_hit("daemon.stage1_repr_solve_hit");
        }
        hit
    }

    pub(crate) fn insert_stage1_repr_solve(
        &self,
        key: Hash128,
        val: Arc<(EnumReprPlan, PodFlatPlan)>,
    ) {
        let bytes = std::mem::size_of::<(EnumReprPlan, PodFlatPlan)>()
            .saturating_add(val.0.decisions.len().saturating_mul(128))
            .saturating_add(val.1.layouts().len().saturating_mul(128))
            .max(256);
        let mut guard = self
            .stage1_repr_solve
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.len() >= 4 && guard.get(&key).is_none() {
            guard.clear();
        }
        guard.insert(key, val, bytes);
    }

    pub(crate) fn get_repr_content_hashes_batch(
        &self,
        keys: &[ReprFactsKey],
    ) -> Vec<Option<Hash128>> {
        let mut guard = self
            .repr_content_hashes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        keys.iter().map(|k| guard.get(k).copied()).collect()
    }

    pub(crate) fn insert_repr_content_hashes_batch(
        &self,
        entries: impl IntoIterator<Item = (ReprFactsKey, Hash128)>,
    ) {
        let mut guard = self
            .repr_content_hashes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (k, h) in entries {
            guard.insert(k, h, 48);
        }
    }

    pub(crate) fn get_heap_content_hashes_batch(
        &self,
        keys: &[HeapFactsKey],
    ) -> Vec<Option<Hash128>> {
        let mut guard = self
            .heap_content_hashes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        keys.iter().map(|k| guard.get(k).copied()).collect()
    }

    pub(crate) fn insert_heap_content_hashes_batch(
        &self,
        entries: impl IntoIterator<Item = (HeapFactsKey, Hash128)>,
    ) {
        let mut guard = self
            .heap_content_hashes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (k, h) in entries {
            guard.insert(k, h, 48);
        }
    }

    pub(crate) fn get_ecast_content_hashes_batch(
        &self,
        keys: &[ErasedCastFactsKey],
    ) -> Vec<Option<Hash128>> {
        let mut guard = self
            .ecast_content_hashes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        keys.iter().map(|k| guard.get(k).copied()).collect()
    }

    pub(crate) fn insert_ecast_content_hashes_batch(
        &self,
        entries: impl IntoIterator<Item = (ErasedCastFactsKey, Hash128)>,
    ) {
        let mut guard = self
            .ecast_content_hashes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (k, h) in entries {
            guard.insert(k, h, 48);
        }
    }

    pub(crate) fn get_repr_micro_shards_batch(
        &self,
        keys: &[Hash128],
    ) -> Vec<Option<Arc<PartitionReprFacts>>> {
        let mut guard = self
            .repr_micro_shards
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut hits = 0usize;
        let out: Vec<Option<Arc<PartitionReprFacts>>> = keys
            .iter()
            .map(|k| {
                let hit = guard.get(k).map(Arc::clone);
                if hit.is_some() {
                    hits += 1;
                }
                hit
            })
            .collect();
        drop(guard);
        for _ in 0..hits {
            record_daemon_profile_hit("daemon.stage1_repr_shard_hit");
        }
        out
    }

    pub(crate) fn insert_repr_micro_shards_batch(
        &self,
        entries: impl IntoIterator<Item = (Hash128, Arc<PartitionReprFacts>)>,
    ) {
        let mut guard = self
            .repr_micro_shards
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (k, entry) in entries {
            let bytes = estimate_partition_repr_facts_bytes(&entry);
            guard.insert(k, entry, bytes);
        }
    }

    pub(crate) fn get_ecast_micro_shards_batch(
        &self,
        keys: &[Hash128],
    ) -> Vec<Option<(Arc<PartitionErasedCastFacts>, Hash128)>> {
        let mut guard = self
            .ecast_micro_shards
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut hits = 0usize;
        let out: Vec<Option<(Arc<PartitionErasedCastFacts>, Hash128)>> = keys
            .iter()
            .map(|k| {
                let hit = guard.get(k).map(|(arc, h)| (Arc::clone(arc), *h));
                if hit.is_some() {
                    hits += 1;
                }
                hit
            })
            .collect();
        drop(guard);
        for _ in 0..hits {
            record_daemon_profile_hit("daemon.stage1_ecast_shard_hit");
        }
        out
    }

    pub(crate) fn insert_ecast_micro_shards_batch(
        &self,
        entries: impl IntoIterator<Item = (Hash128, Arc<PartitionErasedCastFacts>, Hash128, usize)>,
    ) {
        let mut guard = self
            .ecast_micro_shards
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (k, entry, content_hash, est_bytes) in entries {
            guard.insert(k, (entry, content_hash), est_bytes.max(128));
        }
    }

    pub(crate) fn get_object_enum_repr_hashes_batch(
        &self,
        keys: &[Hash128],
    ) -> Vec<Option<Hash128>> {
        let mut guard = self
            .object_enum_repr_hashes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        keys.iter().map(|k| guard.get(k).copied()).collect()
    }

    pub(crate) fn insert_object_enum_repr_hashes_batch(
        &self,
        entries: impl IntoIterator<Item = (Hash128, Hash128)>,
    ) {
        let mut guard = self
            .object_enum_repr_hashes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (k, h) in entries {
            guard.insert(k, h, 48);
        }
    }

    pub(crate) fn get_pre_opt_scans_batch(
        &self,
        keys: &[Hash128],
    ) -> Vec<Option<Arc<CachedPreOptScan>>> {
        let mut guard = self
            .pre_opt_scans
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut hits = 0usize;
        let out: Vec<Option<Arc<CachedPreOptScan>>> = keys
            .iter()
            .map(|k| {
                let hit = guard.get(k).map(Arc::clone);
                if hit.is_some() {
                    hits += 1;
                }
                hit
            })
            .collect();
        drop(guard);
        for _ in 0..hits {
            record_daemon_profile_hit("daemon.phase_c_pre_opt_scan_hit");
        }
        out
    }

    pub(crate) fn insert_pre_opt_scans_batch(
        &self,
        entries: impl IntoIterator<Item = (Hash128, Arc<CachedPreOptScan>)>,
    ) {
        let mut guard = self
            .pre_opt_scans
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (k, entry) in entries {
            let bytes = estimate_pre_opt_scan_bytes(&entry);
            guard.insert(k, entry, bytes);
        }
    }

    /// ABA-safe batch lookup for per-`Interns` `hoist_consts` boundary walks: every cached entry
    /// retains a strong [`mires_object::item::InternsSnapshot`] and verifies `std::ptr::eq` before
    /// returning a hit.
    pub(crate) fn get_boundary_exclusions_batch(
        &self,
        queries: &[(&mires_object::jir::interns::Interns, Hash128)],
    ) -> Vec<Option<Arc<CachedBoundaryGroupWalk>>> {
        let cur_gen = self.link_gen.load(Ordering::Relaxed);
        let mut guard = self
            .boundary_exclusions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut hits = 0usize;
        let out: Vec<Option<Arc<CachedBoundaryGroupWalk>>> = queries
            .iter()
            .map(|&(interns, seeds_digest)| {
                let addr = std::ptr::from_ref(interns) as usize;
                let hit = guard.get(&(addr, seeds_digest)).and_then(|entry| {
                    if entry
                        .snapshot
                        .interns()
                        .is_some_and(|cached_ref| std::ptr::eq(cached_ref, interns))
                    {
                        entry.last_used_gen.store(cur_gen, Ordering::Relaxed);
                        Some(Arc::clone(&entry.walk))
                    } else {
                        None
                    }
                });
                if hit.is_some() {
                    hits += 1;
                }
                hit
            })
            .collect();
        drop(guard);
        for _ in 0..hits {
            record_daemon_profile_hit("daemon.hoist_boundary_group_hit");
        }
        out
    }

    pub(crate) fn insert_boundary_exclusions_batch(
        &self,
        entries: impl IntoIterator<
            Item = (
                usize,
                Hash128,
                mires_object::item::InternsSnapshot,
                Arc<CachedBoundaryGroupWalk>,
            ),
        >,
    ) {
        let cur_gen = self.link_gen.load(Ordering::Relaxed);
        let mut guard = self
            .boundary_exclusions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (addr, seeds_digest, snapshot, walk) in entries {
            if snapshot
                .interns()
                .is_some_and(|sref| (std::ptr::from_ref(sref) as usize) == addr)
            {
                let bytes = estimate_boundary_group_walk_bytes(&walk);
                guard.insert(
                    (addr, seeds_digest),
                    CachedBoundaryGroupEntry {
                        snapshot,
                        walk,
                        last_used_gen: AtomicU64::new(cur_gen),
                    },
                    bytes,
                );
            }
        }
    }

    pub(crate) fn get_post_dce_post_meta_batch(
        &self,
        keys: &[Hash128],
    ) -> Vec<Option<Arc<CachedOptPostMeta>>> {
        let mut guard = self
            .post_dce_post_meta
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut hits = 0usize;
        let out: Vec<Option<Arc<CachedOptPostMeta>>> = keys
            .iter()
            .map(|k| {
                let hit = guard.get(k).map(Arc::clone);
                if hit.is_some() {
                    hits += 1;
                }
                hit
            })
            .collect();
        drop(guard);
        for _ in 0..hits {
            record_daemon_profile_hit("daemon.phase_c_post_dce_post_meta_hit");
        }
        out
    }

    pub(crate) fn insert_post_dce_post_meta_batch(
        &self,
        entries: impl IntoIterator<Item = (Hash128, Arc<CachedOptPostMeta>)>,
    ) {
        let mut guard = self
            .post_dce_post_meta
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (k, entry) in entries {
            let bytes = estimate_opt_post_meta_bytes(&entry);
            guard.insert(k, entry, bytes);
        }
    }

    /// Reuses cached [`super::fn_cache::PrehashedInterns`] entries for immutable `&Interns`
    /// instances backed by strong [`mires_object::item::InternsSnapshot`] handles, building any
    /// misses in parallel. Address-reuse ABA is impossible because every cached entry retains a
    /// strong `InternsSnapshot` (`Arc<Object>` / `Arc<Interns>`) keeping the allocation alive and
    /// verifying `std::ptr::eq` before reuse.
    pub(crate) fn get_or_build_prehashed_interns_batch<'a>(
        &self,
        entries: Vec<(
            &'a mires_object::jir::interns::Interns,
            Option<mires_object::item::InternsSnapshot>,
        )>,
    ) -> Vec<Arc<super::fn_cache::PrehashedInterns>> {
        let cur_gen = self.link_gen.load(Ordering::Relaxed);
        let mut out: Vec<Option<Arc<super::fn_cache::PrehashedInterns>>> =
            (0..entries.len()).map(|_| None).collect();
        let mut misses: Vec<(
            usize,
            &'a mires_object::jir::interns::Interns,
            Option<mires_object::item::InternsSnapshot>,
        )> = Vec::new();
        let mut hits = 0usize;
        {
            let mut guard = self
                .prehashed_interns
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for (idx, (interns, snapshot)) in entries.into_iter().enumerate() {
                let addr = std::ptr::from_ref(interns) as usize;
                let cached = guard.get(&addr).and_then(|entry| {
                    if entry
                        .snapshot
                        .interns()
                        .is_some_and(|cached_ref| std::ptr::eq(cached_ref, interns))
                    {
                        entry.last_used_gen.store(cur_gen, Ordering::Relaxed);
                        Some(Arc::clone(&entry.prehashed))
                    } else {
                        None
                    }
                });
                if let Some(hit) = cached {
                    out[idx] = Some(hit);
                    hits += 1;
                } else {
                    misses.push((idx, interns, snapshot));
                }
            }
        }
        for _ in 0..hits {
            record_daemon_profile_hit("daemon.phase_c_prehashed_interns_hit");
        }
        if !misses.is_empty() {
            let built: Vec<(
                usize,
                usize,
                Option<mires_object::item::InternsSnapshot>,
                Arc<super::fn_cache::PrehashedInterns>,
            )> = if misses.len() > 1 && crate::par::num_threads() > 1 {
                crate::par::map_owned(misses, |(idx, interns, snapshot)| {
                    let addr = std::ptr::from_ref(interns) as usize;
                    let pre = Arc::new(super::fn_cache::PrehashedInterns::new(interns));
                    (idx, addr, snapshot, pre)
                })
            } else {
                misses
                    .into_iter()
                    .map(|(idx, interns, snapshot)| {
                        let addr = std::ptr::from_ref(interns) as usize;
                        let pre = Arc::new(super::fn_cache::PrehashedInterns::new(interns));
                        (idx, addr, snapshot, pre)
                    })
                    .collect()
            };
            let mut guard = self
                .prehashed_interns
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for (idx, addr, snapshot, pre) in built {
                if let Some(snap) = snapshot {
                    if snap
                        .interns()
                        .is_some_and(|sref| (std::ptr::from_ref(sref) as usize) == addr)
                    {
                        let bytes = pre.estimate_bytes();
                        guard.insert(
                            addr,
                            CachedPrehashedInterns {
                                snapshot: snap,
                                prehashed: Arc::clone(&pre),
                                last_used_gen: AtomicU64::new(cur_gen),
                            },
                            bytes,
                        );
                    }
                }
                out[idx] = Some(pre);
            }
        }
        out.into_iter()
            .map(|slot| slot.expect("every interns slot populated"))
            .collect()
    }

    pub(crate) fn get_stage1_heap_solve(
        &self,
        key: Hash128,
    ) -> Option<Arc<PartitionHeapSolveResult>> {
        let hit = self
            .stage1_heap_solve
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key)
            .map(Arc::clone);
        if hit.is_some() {
            record_daemon_profile_hit("daemon.stage1_heap_solve_hit");
        }
        hit
    }

    pub(crate) fn insert_stage1_heap_solve(
        &self,
        key: Hash128,
        val: Arc<PartitionHeapSolveResult>,
    ) {
        let pw_bytes = val.analysis.plan.ptr_world().map_or(0, |pw| {
            pw.node_to_component
                .len()
                .saturating_mul(64)
                .saturating_add(pw.item_summaries.len().saturating_mul(48))
        });
        let bytes = std::mem::size_of::<PartitionHeapSolveResult>()
            .saturating_add(pw_bytes)
            .saturating_add(val.reachable_jir.len().saturating_mul(32))
            .max(512);
        let mut guard = self
            .stage1_heap_solve
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.len() >= 2 && guard.get(&key).is_none() {
            guard.clear();
        }
        guard.insert(key, val, bytes);
    }

    pub(crate) fn get_stage1_ecast_solve(
        &self,
        key: Hash128,
    ) -> Option<Arc<Option<ErasedCastSolveResult>>> {
        let hit = self
            .stage1_ecast_solve
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key)
            .map(Arc::clone);
        if hit.is_some() {
            record_daemon_profile_hit("daemon.stage1_ecast_solve_hit");
        }
        hit
    }

    pub(crate) fn insert_stage1_ecast_solve(
        &self,
        key: Hash128,
        val: Arc<Option<ErasedCastSolveResult>>,
    ) {
        let bytes = val
            .as_ref()
            .as_ref()
            .map_or(64, |r| {
                std::mem::size_of::<ErasedCastSolveResult>()
                    .saturating_add(r.facts.erased_cast_targets.len().saturating_mul(16))
                    .saturating_add(r.facts.safe_erased_adt_fields.len().saturating_mul(24))
                    .saturating_add(r.facts.safe_erased_adt_callees.len().saturating_mul(48))
            })
            .max(64);
        let mut guard = self
            .stage1_ecast_solve
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.len() >= 4 && guard.get(&key).is_none() {
            guard.clear();
        }
        guard.insert(key, val, bytes);
    }

    #[cfg(test)]
    pub(crate) fn opt_post_meta_stats(&self) -> PhaseCSubCacheStats {
        let g = self
            .opt_post_meta
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        PhaseCSubCacheStats {
            entries: g.len(),
            hits: g.hits(),
            misses: g.misses(),
            total_bytes: g.total_weight(),
        }
    }

    #[cfg(test)]
    pub(crate) fn effects_local_stats(&self) -> PhaseCSubCacheStats {
        let g = self
            .effects_local
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        PhaseCSubCacheStats {
            entries: g.len(),
            hits: g.hits(),
            misses: g.misses(),
            total_bytes: g.total_weight(),
        }
    }

    #[cfg(test)]
    pub(crate) fn bounds_snapshot_stats(&self) -> PhaseCSubCacheStats {
        let g = self
            .bounds_snapshots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        PhaseCSubCacheStats {
            entries: g.len(),
            hits: self.bounds_snapshot_accepted.load(Ordering::Relaxed),
            misses: g.misses(),
            total_bytes: g.total_weight(),
        }
    }

    #[cfg(test)]
    pub(crate) fn bounds_local_stats(&self) -> PhaseCSubCacheStats {
        let g = self
            .bounds_local
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        PhaseCSubCacheStats {
            entries: g.len(),
            hits: g.hits(),
            misses: g.misses(),
            total_bytes: g.total_weight(),
        }
    }

    #[cfg(test)]
    pub(crate) fn ascii_local_stats(&self) -> PhaseCSubCacheStats {
        let g = self
            .ascii_local
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        PhaseCSubCacheStats {
            entries: g.len(),
            hits: g.hits(),
            misses: g.misses(),
            total_bytes: g.total_weight(),
        }
    }

    #[cfg(test)]
    pub(crate) fn post_dce_local_stats(&self) -> PhaseCSubCacheStats {
        let g = self
            .post_dce_local
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        PhaseCSubCacheStats {
            entries: g.len(),
            hits: g.hits(),
            misses: g.misses(),
            total_bytes: g.total_weight(),
        }
    }

    #[cfg(test)]
    pub(crate) fn ascii_snapshot_stats(&self) -> PhaseCSubCacheStats {
        let g = self
            .ascii_snapshots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        PhaseCSubCacheStats {
            entries: g.len(),
            hits: self.ascii_snapshot_accepted.load(Ordering::Relaxed),
            misses: g.misses(),
            total_bytes: g.total_weight(),
        }
    }

    #[cfg(test)]
    pub(crate) fn ecast_micro_shards_stats(&self) -> PhaseCSubCacheStats {
        let g = self
            .ecast_micro_shards
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        PhaseCSubCacheStats {
            entries: g.len(),
            hits: g.hits(),
            misses: g.misses(),
            total_bytes: g.total_weight(),
        }
    }

    #[cfg(test)]
    pub(crate) fn pre_opt_scans_stats(&self) -> PhaseCSubCacheStats {
        let g = self
            .pre_opt_scans
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        PhaseCSubCacheStats {
            entries: g.len(),
            hits: g.hits(),
            misses: g.misses(),
            total_bytes: g.total_weight(),
        }
    }

    #[cfg(test)]
    pub(crate) fn boundary_exclusions_stats(&self) -> PhaseCSubCacheStats {
        let g = self
            .boundary_exclusions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        PhaseCSubCacheStats {
            entries: g.len(),
            hits: g.hits(),
            misses: g.misses(),
            total_bytes: g.total_weight(),
        }
    }

    #[cfg(test)]
    pub(crate) fn post_dce_snapshot_stats(&self) -> PhaseCSubCacheStats {
        let g = self
            .post_dce_snapshots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        PhaseCSubCacheStats {
            entries: g.len(),
            hits: self.post_dce_snapshot_accepted.load(Ordering::Relaxed),
            misses: g.misses(),
            total_bytes: g.total_weight(),
        }
    }

    #[cfg(test)]
    pub(crate) fn ptr_world_resolve_stats(&self) -> PhaseCSubCacheStats {
        let mut stats = PhaseCSubCacheStats::default();
        for shard in &self.ptr_world_resolve {
            let g = shard
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            stats.entries += g.len();
            stats.hits += g.hits();
            stats.misses += g.misses();
            stats.total_bytes += g.total_weight();
        }
        stats
    }

    #[cfg(test)]
    pub(crate) fn retained_ast_stats(&self) -> PhaseCSubCacheStats {
        let g = self
            .retained_ast
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        PhaseCSubCacheStats {
            entries: g.len(),
            hits: g.hits(),
            misses: g.misses(),
            total_bytes: g.total_weight(),
        }
    }

    #[cfg(test)]
    pub(crate) fn stage1_repr_solve_stats(&self) -> PhaseCSubCacheStats {
        let g = self
            .stage1_repr_solve
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        PhaseCSubCacheStats {
            entries: g.len(),
            hits: g.hits(),
            misses: g.misses(),
            total_bytes: g.total_weight(),
        }
    }

    #[cfg(test)]
    pub(crate) fn stage1_heap_solve_stats(&self) -> PhaseCSubCacheStats {
        let g = self
            .stage1_heap_solve
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        PhaseCSubCacheStats {
            entries: g.len(),
            hits: g.hits(),
            misses: g.misses(),
            total_bytes: g.total_weight(),
        }
    }

    #[cfg(test)]
    pub(crate) fn stage1_ecast_solve_stats(&self) -> PhaseCSubCacheStats {
        let g = self
            .stage1_ecast_solve
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        PhaseCSubCacheStats {
            entries: g.len(),
            hits: g.hits(),
            misses: g.misses(),
            total_bytes: g.total_weight(),
        }
    }

    #[cfg(test)]
    pub(crate) fn repr_micro_shards_stats(&self) -> PhaseCSubCacheStats {
        let g = self
            .repr_micro_shards
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        PhaseCSubCacheStats {
            entries: g.len(),
            hits: g.hits(),
            misses: g.misses(),
            total_bytes: g.total_weight(),
        }
    }

    pub(crate) fn get_abi_screen_group(&self, key: Hash128) -> Option<Arc<CachedAbiGroupScreen>> {
        let hit = self
            .abi_screen_groups
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key)
            .map(Arc::clone);
        if hit.is_some() {
            record_daemon_profile_hit("daemon.abi_screen_group_hit");
        }
        hit
    }

    pub(crate) fn insert_abi_screen_group(&self, key: Hash128, entry: Arc<CachedAbiGroupScreen>) {
        let bytes = estimate_abi_group_screen_bytes(&entry);
        self.abi_screen_groups
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(key, entry, bytes);
    }

    pub(crate) fn get_canon_opt_outcomes_batch(
        &self,
        keys: &[Hash128],
    ) -> Vec<Option<Arc<CachedCanonOptOutcome>>> {
        let cur_gen = self.link_gen.load(Ordering::Relaxed);
        let mut guard = self
            .canon_opt_outcomes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut hits = 0usize;
        let out: Vec<Option<Arc<CachedCanonOptOutcome>>> = keys
            .iter()
            .map(|k| {
                let hit = guard.get(k).map(|entry| {
                    entry.last_used_gen.store(cur_gen, Ordering::Relaxed);
                    Arc::clone(&entry.outcome)
                });
                if hit.is_some() {
                    hits += 1;
                }
                hit
            })
            .collect();
        drop(guard);
        for _ in 0..hits {
            record_daemon_profile_hit("daemon.canon_opt_outcome_hit");
        }
        out
    }

    pub(crate) fn insert_canon_opt_outcomes_batch(
        &self,
        entries: impl IntoIterator<Item = (Hash128, Arc<CachedCanonOptOutcome>)>,
    ) {
        let cur_gen = self.link_gen.load(Ordering::Relaxed);
        let mut guard = self
            .canon_opt_outcomes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (key, outcome) in entries {
            let bytes = estimate_canon_opt_outcome_bytes(&outcome);
            guard.insert(
                key,
                CachedCanonOptEntry {
                    outcome,
                    last_used_gen: AtomicU64::new(cur_gen),
                },
                bytes,
            );
        }
    }

    /// Advances the link generation counter before a daemon link so
    /// [`Self::prune_stale_interns_snapshots`] can distinguish entries used in the latest link
    /// from superseded previous-edit `InternsSnapshot` (`Arc<Object>` / `Arc<Interns>`) pins.
    pub(crate) fn begin_link(&self) {
        self.link_gen.fetch_add(1, Ordering::Relaxed);
    }

    /// Drops entries in `InternsSnapshot`-pinning caches (`prehashed_interns`,
    /// `boundary_exclusions`, `canon_opt_outcomes`) that were not touched during the most recent
    /// link, immediately releasing superseded `Arc<Object>` / `Arc<Interns>` allocations while
    /// keeping every active-link entry hot.
    pub(crate) fn prune_stale_interns_snapshots(&self) -> usize {
        let cur_gen = self.link_gen.load(Ordering::Relaxed);
        let mut freed = 0usize;
        freed = freed.saturating_add(
            self.prehashed_interns
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .retain(|_, entry| entry.last_used_gen.load(Ordering::Relaxed) >= cur_gen),
        );
        freed = freed.saturating_add(
            self.boundary_exclusions
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .retain(|_, entry| entry.last_used_gen.load(Ordering::Relaxed) >= cur_gen),
        );
        freed = freed.saturating_add(
            self.canon_opt_outcomes
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .retain(|_, entry| entry.last_used_gen.load(Ordering::Relaxed) >= cur_gen),
        );
        freed
    }

    /// Clears all `InternsSnapshot`-pinning caches (`prehashed_interns`, `boundary_exclusions`,
    /// `canon_opt_outcomes`) when the global memory budget must evict parsed `.o`/`.rlib` objects
    /// so strong `Arc<Object>` handles do not keep evicted objects resident in RAM.
    pub(crate) fn clear_interns_pinned_caches(&self) -> usize {
        let mut freed = 0usize;
        {
            let mut g = self
                .prehashed_interns
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            freed = freed.saturating_add(g.total_weight());
            g.clear();
        }
        {
            let mut g = self
                .boundary_exclusions
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            freed = freed.saturating_add(g.total_weight());
            g.clear();
        }
        {
            let mut g = self
                .canon_opt_outcomes
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            freed = freed.saturating_add(g.total_weight());
            g.clear();
        }
        freed
    }

    pub(crate) fn get_ascii_static_digests_batch(&self, keys: &[Hash128]) -> Vec<Option<Hash128>> {
        let mut guard = self
            .ascii_static_digests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        keys.iter().map(|k| guard.get(k).copied()).collect()
    }

    pub(crate) fn insert_ascii_static_digests_batch(
        &self,
        entries: impl IntoIterator<Item = (Hash128, Hash128)>,
    ) {
        let mut guard = self
            .ascii_static_digests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (key, digest) in entries {
            guard.insert(key, digest, 48);
        }
    }

    pub(crate) fn get_fn_lower_keys_batch(&self, keys: &[Hash128]) -> Vec<Option<FnLowerKey>> {
        let mut guard = self
            .fn_lower_key_memo
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut hits = 0usize;
        let out: Vec<Option<FnLowerKey>> = keys
            .iter()
            .map(|k| {
                let hit = guard.get(k).copied();
                if hit.is_some() {
                    hits += 1;
                }
                hit
            })
            .collect();
        drop(guard);
        for _ in 0..hits {
            record_daemon_profile_hit("daemon.fn_lower_key_memo_hit");
        }
        out
    }

    pub(crate) fn insert_fn_lower_keys_batch(
        &self,
        entries: impl IntoIterator<Item = (Hash128, FnLowerKey)>,
    ) {
        let mut guard = self
            .fn_lower_key_memo
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (key, lower_key) in entries {
            guard.insert(key, lower_key, 48);
        }
    }

    pub(crate) fn get_hoist_rewrites_batch(
        &self,
        keys: &[Hash128],
    ) -> Vec<Option<Arc<CachedHoistRewrite>>> {
        let mut guard = self
            .hoist_rewrites
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut hits = 0usize;
        let out: Vec<Option<Arc<CachedHoistRewrite>>> = keys
            .iter()
            .map(|k| {
                let hit = guard.get(k).map(Arc::clone);
                if hit.is_some() {
                    hits += 1;
                }
                hit
            })
            .collect();
        drop(guard);
        for _ in 0..hits {
            record_daemon_profile_hit("daemon.hoist_rewrite_hit");
        }
        out
    }

    pub(crate) fn insert_hoist_rewrites_batch(
        &self,
        entries: impl IntoIterator<Item = (Hash128, Arc<CachedHoistRewrite>)>,
    ) {
        let mut guard = self
            .hoist_rewrites
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (key, entry) in entries {
            let bytes = estimate_hoist_rewrite_bytes(&entry);
            guard.insert(key, entry, bytes);
        }
    }

    pub(crate) fn get_stage1_prev_heap_facts(
        &self,
        pid: &PartitionId,
    ) -> Option<(Arc<PartitionHeapFacts>, Hash128)> {
        self.stage1_prev_heap_facts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(pid)
            .map(|(arc, h)| (Arc::clone(arc), *h))
    }

    pub(crate) fn insert_stage1_prev_heap_facts_batch(
        &self,
        entries: impl IntoIterator<Item = (PartitionId, Arc<PartitionHeapFacts>, Hash128)>,
    ) {
        let mut guard = self
            .stage1_prev_heap_facts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (pid, facts, content_hash) in entries {
            let bytes = facts.estimated_bytes();
            guard.insert(pid, (facts, content_hash), bytes);
        }
    }

    #[cfg(test)]
    pub(crate) fn hoist_rewrites_stats(&self) -> PhaseCSubCacheStats {
        let g = self
            .hoist_rewrites
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        PhaseCSubCacheStats {
            entries: g.len(),
            hits: g.hits(),
            misses: g.misses(),
            total_bytes: g.total_weight(),
        }
    }

    #[cfg(test)]
    pub(crate) fn fn_lower_key_memo_stats(&self) -> PhaseCSubCacheStats {
        let g = self
            .fn_lower_key_memo
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        PhaseCSubCacheStats {
            entries: g.len(),
            hits: g.hits(),
            misses: g.misses(),
            total_bytes: g.total_weight(),
        }
    }

    #[cfg(test)]
    pub(crate) fn abi_screen_groups_stats(&self) -> PhaseCSubCacheStats {
        let g = self
            .abi_screen_groups
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        PhaseCSubCacheStats {
            entries: g.len(),
            hits: g.hits(),
            misses: g.misses(),
            total_bytes: g.total_weight(),
        }
    }

    #[cfg(test)]
    pub(crate) fn canon_opt_outcomes_stats(&self) -> PhaseCSubCacheStats {
        let g = self
            .canon_opt_outcomes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        PhaseCSubCacheStats {
            entries: g.len(),
            hits: g.hits(),
            misses: g.misses(),
            total_bytes: g.total_weight(),
        }
    }

    #[cfg(test)]
    pub(crate) fn post_dce_post_meta_stats(&self) -> PhaseCSubCacheStats {
        let g = self
            .post_dce_post_meta
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        PhaseCSubCacheStats {
            entries: g.len(),
            hits: g.hits(),
            misses: g.misses(),
            total_bytes: g.total_weight(),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::num::NonZeroU64;
    use std::sync::Arc;

    use mires_jir_ssa::repr::{
        AbiRewritten, FuncBuilder, OpKind, PreAbi, RBlockId, RCallee, RTerm, VerifiedFunc,
    };
    use mires_jsast::jsast::{self, Expr, Stmt};
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{ItemKind, LinkJir};
    use mires_object::jir::hash::Hash128;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::{CallerLocation, Origin, OriginId, OriginKind, OriginTable};
    use mires_object::jir::semantic::{
        AbiSignature, BasicBlock, Body, BodySemantic, CallSemantic, ConstTree, DefinitionId,
        FnBody, GlobalReference, InlineHint, ItemId, Local, LocalRole, Signature, StaticBody,
        StaticRef, Terminator, TypeId,
    };
    use mires_object::jir::summary::ItemSummary;
    use mires_object::jir::types::{
        IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, TypeDescriptor, TypeKind,
    };
    use mires_object::object::Linkage;

    use super::*;
    use crate::analysis::arena;
    use crate::analysis::ascii;
    use crate::analysis::byte_views::ByteViewPlan;
    use crate::analysis::effects::{self, EffectsOptions};
    use crate::analysis::heap::HeapPlan;
    use crate::item::LinkItem;
    use crate::jir::decline::Decline;
    use crate::link::compile::fn_cache::{
        self, ApplyKeyInput, FnLowerKeyInput, LinkPhaseEnvHash, TypeTableHashCache,
    };
    use crate::link::compile::phase_c::{
        Ctx, Decl, LowerAllCx, LoweredBody, LoweredRow, OptFuncCx, PhaseCRow,
    };
    use crate::link::compile::InstalledStrRegion;
    use crate::link::hoist_consts::{self, HoistSkippedSummary};
    use crate::link::thin_lto::stage1::thin_lto_opts_hash;
    use crate::lower::bstr::FatStrOptCtx;
    use crate::lower::js::host::{DropGlueIndex, ItemEntry, ItemIndex};
    use crate::lower::js::unsize::VtableIndex;
    use crate::opt::post_dce::{
        optimize_whole_program_post_dce, optimize_whole_program_post_dce_cached, PostDceInput,
    };
    use crate::opt::OptStats;
    use crate::opts::Opts;
    use crate::plan::abi_flat::AbiPlan;
    use crate::plan::native_types::ReprOutcome;

    const U32_TY: TypeId = TypeId(10);
    const STR_TY: TypeId = TypeId(11);
    const STR_REF_TY: TypeId = TypeId(12);
    const STR_SLICE_TY: TypeId = TypeId(13);
    const STR_SLICE_REF_TY: TypeId = TypeId(14);
    const UNIT_TY: TypeId = TypeId(15);

    fn base_interns() -> Interns {
        let mut interns = Interns::new();
        interns.intern_type(TypeDescriptor {
            id: U32_TY,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("non-zero")),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(U32_TY)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: STR_TY,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::default(),
            js: JsFacts::plain(STR_TY),
        });
        interns.intern_type(TypeDescriptor {
            id: STR_REF_TY,
            name: None,
            kind: TypeKind::Reference {
                mutable: false,
                pointee: STR_TY,
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).expect("non-zero")),
            js: JsFacts::plain(STR_REF_TY),
        });
        interns.intern_type(TypeDescriptor {
            id: STR_SLICE_TY,
            name: None,
            kind: TypeKind::Slice(STR_REF_TY),
            layout: LayoutFacts::default(),
            js: JsFacts::plain(STR_SLICE_TY),
        });
        interns.intern_type(TypeDescriptor {
            id: STR_SLICE_REF_TY,
            name: None,
            kind: TypeKind::Reference {
                mutable: false,
                pointee: STR_SLICE_TY,
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).expect("non-zero")),
            js: JsFacts::plain(STR_SLICE_REF_TY),
        });
        interns.intern_type(TypeDescriptor {
            id: UNIT_TY,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::sized(0, NonZeroU64::new(1).expect("non-zero")),
            js: JsFacts::plain(UNIT_TY),
        });
        interns
    }

    fn mk_item_id(local_hash: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 42,
                local_hash,
            },
            instantiation: u128::from(local_hash),
        }
    }

    fn mk_u32_const_fn(
        interns: &Arc<Interns>,
        name: &str,
        id: ItemId,
        val: u128,
        callee: Option<(ItemId, &str)>,
        is_root: bool,
    ) -> (JsName, LinkItem, VerifiedFunc<AbiRewritten>) {
        let mut interns_clone = (**interns).clone();
        let callee_link = callee.map(|(cid, cname)| (cid, interns_clone.intern_str(cname)));
        let path_id = interns_clone.intern_str(&format!("test_crate::{name}"));
        let interns_arc = Arc::new(interns_clone);

        let sig = Signature {
            arguments: vec![U32_TY],
            result: U32_TY,
            abi: AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
        };
        let mut fb = FuncBuilder::new(id, sig.clone());
        let p0 = fb.param(U32_TY, OriginId(0));
        let ret_val = if let Some((cid, link_name)) = callee_link {
            fb.op(
                RBlockId(0),
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: cid,
                        link_name,
                    },
                    args: vec![p0],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                U32_TY,
                OriginId(0),
            )
        } else {
            fb.op(
                RBlockId(0),
                OpKind::Const(ConstTree::Scalar {
                    bits: val,
                    width: IntWidth::W32,
                }),
                U32_TY,
                OriginId(0),
            )
        };
        fb.terminate(RBlockId(0), RTerm::Return(Some(ret_val)));
        let vf = fb
            .finish()
            .into_verified::<PreAbi>(&interns_arc.types)
            .expect("valid test func")
            .into_abi_rewritten_unchanged();

        let body = Body::Function(FnBody {
            item: id,
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: U32_TY,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: U32_TY,
                },
            ]),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: sig,
        });
        let origins = OriginTable {
            origins: IndexVec::from(vec![Origin {
                kind: OriginKind::Terminator,
                source: None,
                local_name: None,
                inline_stack: Vec::new(),
            }]),
            statements: Vec::new(),
            terminators: IndexVec::from(vec![OriginId(0)]),
            locals: IndexVec::from(vec![OriginId(0), OriginId(0)]),
            item_path: path_id,
            root: None,
        };
        let js_name = JsName::new(name.to_owned());
        let summary = ItemSummary::synthetic_available(js_name.clone(), Some(id));
        let item = LinkItem {
            name: js_name.clone(),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: callee
                .map(|(_, cname)| JsName::new(cname.to_owned()))
                .into_iter()
                .collect(),
            zombies: Vec::new(),
            linkage: if is_root {
                Linkage::rooted(js_name.clone())
            } else {
                Linkage::internal()
            },
            debug_path: format!("test_crate::{name}"),
            crate_name: "test_crate".to_owned(),
            synthesized: None,
            map: Default::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: LinkJir::from_decoded(summary, body, origins, interns_arc),
        };
        (js_name, item, vf)
    }

    #[test]
    fn phase_c_cache_lru_eviction_and_clear() {
        let mk_key = |b: u8| Hash128::from_bytes([b; 16]);
        let opt_k1 = OptFuncKey::from_hash(mk_key(1));
        let opt_k2 = OptFuncKey::from_hash(mk_key(2));
        let opt_k3 = OptFuncKey::from_hash(mk_key(3));
        let meta = Arc::new(CachedOptPostMeta {
            post_opt_canonical_func_hash: mk_key(9),
            post_opt_raw_ids_func_hash: mk_key(11),
            post_opt_with_types_digest: mk_key(10),
            unchanged_by_opt: false,
            owned_scan: None,
            owned_closure: None,
            body_ref_roots_hash: None,
            direct_call_drop_targets: Vec::new(),
        });
        let stmt = Arc::new(jsast::function(
            "f",
            vec!["x".to_owned()],
            vec![Stmt::Return(Some(Expr::Ident("x".to_owned())))],
        ));
        let ast_entry = Arc::new(CachedRetainedAst::build(stmt, true, true, true));

        // Exact 2-entry budget for opt_post_meta and 1-entry budget for retained_ast
        // force deterministic LRU eviction while preserving most-recently-used entries.
        let two_meta_bytes = estimate_opt_post_meta_bytes(&meta) * 2;
        let one_ast_bytes = estimate_retained_ast_bytes(&ast_entry);
        let cache = PhaseCAnalysesMemCache::with_budgets(
            two_meta_bytes,
            256,
            256,
            4096,
            256,
            256,
            one_ast_bytes,
        );
        cache.insert_opt_post_meta(opt_k1, Arc::clone(&meta));
        cache.insert_opt_post_meta(opt_k2, Arc::clone(&meta));
        // Touch k1 so k2 becomes LRU, then insert k3 to evict k2.
        assert!(cache.get_opt_post_meta(opt_k1).is_some());
        cache.insert_opt_post_meta(opt_k3, Arc::clone(&meta));
        assert!(cache.opt_post_meta_stats().total_bytes <= two_meta_bytes);
        assert!(cache.get_opt_post_meta(opt_k1).is_some());
        assert!(cache.get_opt_post_meta(opt_k2).is_none());
        assert!(cache.get_opt_post_meta(opt_k3).is_some());

        let fn_k1 = FnLowerKey::from_hash(mk_key(11));
        let fn_k2 = FnLowerKey::from_hash(mk_key(12));
        cache.insert_retained_ast(fn_k1, Arc::clone(&ast_entry));
        assert!(cache.get_retained_ast(fn_k1).is_some());
        assert_eq!(cache.retained_ast_stats().hits, 1);
        cache.insert_retained_ast(fn_k2, Arc::clone(&ast_entry));
        assert!(cache.retained_ast_stats().total_bytes <= one_ast_bytes);
        assert!(cache.get_retained_ast(fn_k1).is_none());
        assert!(cache.get_retained_ast(fn_k2).is_some());

        cache.clear();
        assert_eq!(cache.opt_post_meta_stats().entries, 0);
        assert_eq!(cache.effects_local_stats().entries, 0);
        assert_eq!(cache.bounds_local_stats().entries, 0);
        assert_eq!(cache.bounds_snapshot_stats().entries, 0);
        assert_eq!(cache.ascii_local_stats().entries, 0);
        assert_eq!(cache.ascii_snapshot_stats().entries, 0);
        assert_eq!(cache.post_dce_local_stats().entries, 0);
        assert_eq!(cache.post_dce_snapshot_stats().entries, 0);
        assert_eq!(cache.ptr_world_resolve_stats().entries, 0);
        assert_eq!(cache.retained_ast_stats().entries, 0);
        assert!(cache.get_opt_post_meta(opt_k3).is_none());
        assert!(cache.get_retained_ast(fn_k2).is_none());
    }

    #[test]
    fn precomputed_func_digest_and_post_opt_meta_keys_match_uncached() {
        let base = Arc::new(base_interns());
        let (name, item, vf) = mk_u32_const_fn(&base, "worker$h1", mk_item_id(1), 7, None, false);
        let interns = item.jir.interns().expect("interns");
        let type_cache = TypeTableHashCache::from_interns(std::iter::once(interns));
        let opts = Opts::default().with_optimized();
        let opts_digest = thin_lto_opts_hash(&opts);
        let opt_cx = OptFuncCx {
            opts: &opts,
            bounds_facts: None,
            effects: None,
        };

        let pre = fn_cache::precompute_pre_opt_func(&vf, interns, &type_cache);
        let k_fast = fn_cache::compute_prepare_opt_key_with_precomputed(
            &name,
            &vf,
            interns,
            opts_digest,
            &opt_cx,
            &type_cache,
            Some(&pre),
        );
        let k_slow = fn_cache::compute_prepare_opt_key_with_precomputed(
            &name,
            &vf,
            interns,
            opts_digest,
            &opt_cx,
            &type_cache,
            None,
        );
        assert_eq!(
            k_fast, k_slow,
            "precomputed pre-opt scan must produce bit-identical OptFuncKey"
        );

        let post_meta = fn_cache::compute_opt_post_meta(
            &vf,
            interns,
            &type_cache,
            Some(&pre),
            item.jir.body_ref(),
        );
        assert!(post_meta.unchanged_by_opt);
        assert!(post_meta.owned_scan.is_some());
        assert!(post_meta.owned_closure.is_some());
        let table = BTreeMap::from([(name.clone(), item.clone())]);
        let defined = BTreeSet::from([name.clone()]);
        let live = defined.clone();
        let items = ItemIndex::new();
        let drop_glue = DropGlueIndex::new();
        let repr = ReprOutcome::default();
        let str_region = InstalledStrRegion::uniform(false);
        let vtables = VtableIndex::new();
        let heap = HeapPlan::default();
        let env_hash = LinkPhaseEnvHash::build(&items, &repr, &str_region, &vtables, &heap);
        let phase_c_cache = PhaseCAnalysesMemCache::new();
        let abi = AbiPlan::default();
        let soa = crate::plan::soa_vec::SoaPlan::default();
        let pod_flat = crate::plan::pod_flat::PodFlatPlan::default();
        let flat_i64 = crate::plan::flat_i64_array::FlatI64ArrayPlan::default();
        let flat_fields = crate::plan::flat_fields::FlatFieldsPlan::default();
        let empty_windowed = BTreeMap::new();
        let names = vec![name.clone()];
        let sentinel_err = JsName::new("$err".to_owned());
        let ctx = Ctx {
            opts: &opts,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            items: &items,
            drop_glue: &drop_glue,
            vec_oob_asserts: crate::lower::js::host::EMPTY_VEC_OOB_ASSERTS,
            vtables: &vtables,
            byte_views: ByteViewPlan::default(),
            heap: &heap,
            fat_str: false,
            track_panic_unwind: false,
        };
        let lcx = LowerAllCx {
            table: &table,
            names: &names,
            ctx: &ctx,
            plan: &abi,
            repr: &repr,
            repr_body_overrides: None,
            soa: &soa,
            pod_flat: &pod_flat,
            flat_i64_array: &flat_i64,
            flat_fields: &flat_fields,
            str_region: &str_region,
            effects: None,
            windowed_chunk_slice_params: &empty_windowed,
            has_int_to_ptr: false,
            defined: &defined,
            live: &live,
            fault: None,
            bigints: None,
            vtable_pics: None,
        };

        let lk_fast = fn_cache::compute_fn_lower_key(&FnLowerKeyInput {
            name: &name,
            item: &item,
            func: &vf,
            interns,
            lcx: &lcx,
            opt_cx: &opt_cx,
            abi_plan: &abi,
            heap: &heap,
            windowed: &empty_windowed,
            ascii: None,
            readonly_callees: None,
            erased_cast_facts: None,
            spill_prefix: "$sp",
            sentinel_err: &sentinel_err,
            opts_digest,
            is_streaming: true,
            type_cache: &type_cache,
            env_hash: &env_hash,
            precomputed_post_opt: Some(&post_meta),
            phase_c_cache: Some(&phase_c_cache),
        });
        let lk_slow = fn_cache::compute_fn_lower_key(&FnLowerKeyInput {
            name: &name,
            item: &item,
            func: &vf,
            interns,
            lcx: &lcx,
            opt_cx: &opt_cx,
            abi_plan: &abi,
            heap: &heap,
            windowed: &empty_windowed,
            ascii: None,
            readonly_callees: None,
            erased_cast_facts: None,
            spill_prefix: "$sp",
            sentinel_err: &sentinel_err,
            opts_digest,
            is_streaming: true,
            type_cache: &type_cache,
            env_hash: &env_hash,
            precomputed_post_opt: None,
            phase_c_cache: None,
        });
        assert_eq!(
            lk_fast, lk_slow,
            "CachedOptPostMeta zero-walk FnLowerKey must match full scan bit-for-bit"
        );
    }

    #[test]
    fn effects_parallel_and_cached_local_summaries_match_uncached() {
        let base = Arc::new(base_interns());
        let (n_a, it_a, vf_a) = mk_u32_const_fn(
            &base,
            "a$h1",
            mk_item_id(1),
            1,
            Some((mk_item_id(2), "b$h2")),
            true,
        );
        let (n_b, it_b, vf_b) = mk_u32_const_fn(
            &base,
            "b$h2",
            mk_item_id(2),
            2,
            Some((mk_item_id(1), "a$h1")),
            false,
        );
        let (n_c, it_c, vf_c) = mk_u32_const_fn(&base, "c$h3", mk_item_id(3), 3, None, false);

        let funcs: BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>> =
            BTreeMap::from([
                (n_a.clone(), Ok(vf_a)),
                (n_b.clone(), Ok(vf_b)),
                (n_c.clone(), Ok(vf_c)),
            ]);
        let interns_map: BTreeMap<JsName, &Interns> = BTreeMap::from([
            (n_a, it_a.jir.interns().expect("interns")),
            (n_b, it_b.jir.interns().expect("interns")),
            (n_c, it_c.jir.interns().expect("interns")),
        ]);
        let options = EffectsOptions {
            has_custom_allocator: false,
            has_unwinding_panic: true,
        };

        let graph = crate::analysis::callgraph::build(&funcs, &interns_map);
        let seq = effects::compute_with_options(&funcs, &interns_map, &graph, options);
        let par = effects::compute_parallel_with_options(&funcs, &interns_map, options);
        assert_eq!(
            seq.iter().collect::<BTreeMap<_, _>>(),
            par.iter().collect::<BTreeMap<_, _>>()
        );

        let cache = PhaseCAnalysesMemCache::new();
        let keys: Vec<Hash128> = [1u8, 2, 3]
            .into_iter()
            .map(|b| Hash128::from_bytes([b; 16]))
            .collect();
        let locals: Vec<Arc<LocalEffectsSummary>> = funcs
            .iter()
            .map(|(n, res)| {
                Arc::new(effects::extract_local_effects(
                    res.as_ref().expect("ok").as_func(),
                    interns_map.get(n).copied(),
                    options,
                ))
            })
            .collect();
        cache.insert_effects_local_batch(keys.iter().copied().zip(locals.iter().cloned()));
        let hits = cache.get_effects_local_batch(&keys);
        assert!(hits.iter().all(Option::is_some));
        assert_eq!(cache.effects_local_stats().hits, 3);

        let ordered: Vec<(&JsName, &LocalEffectsSummary)> = funcs
            .keys()
            .zip(hits.iter())
            .map(|(n, s)| (n, s.as_deref().expect("hit")))
            .collect();
        let from_cached = effects::compute_from_local_summaries(&ordered, false);
        assert_eq!(
            seq.iter().collect::<BTreeMap<_, _>>(),
            from_cached.iter().collect::<BTreeMap<_, _>>()
        );
    }

    #[test]
    fn bounds_analyze_cached_hits_snapshot_delta_and_fails_closed() {
        let base = Arc::new(base_interns());
        let (n_main, it_main, vf_main) = mk_u32_const_fn(
            &base,
            "main$h1",
            mk_item_id(1),
            0,
            Some((mk_item_id(2), "leaf$h2")),
            true,
        );
        let (n_leaf, it_leaf, vf_leaf) =
            mk_u32_const_fn(&base, "leaf$h2", mk_item_id(2), 11, None, false);

        let mut table = BTreeMap::from([(n_main.clone(), it_main), (n_leaf.clone(), it_leaf)]);
        let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>> =
            BTreeMap::from([(n_main.clone(), Ok(vf_main)), (n_leaf.clone(), Ok(vf_leaf))]);
        let live = BTreeSet::from([n_main, n_leaf.clone()]);
        let native_bodies = BTreeMap::new();
        let opts = Opts::default().with_optimized();
        let heap = HeapPlan::default();
        let cache = PhaseCAnalysesMemCache::new();

        let compute_digests =
            |tbl: &BTreeMap<JsName, LinkItem>,
             fns: &BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>|
             -> BTreeMap<JsName, Hash128> {
                let tc = TypeTableHashCache::from_interns(
                    tbl.values().filter_map(|it| it.jir.interns()),
                );
                fns.iter()
                    .map(|(n, res)| {
                        let vf = res.as_ref().expect("ok");
                        let interns = tbl[n].jir.interns().expect("interns");
                        let pre = fn_cache::precompute_pre_opt_func(vf, interns, &tc);
                        (n.clone(), pre.canonical_with_types_digest)
                    })
                    .collect()
            };

        let d1 = compute_digests(&table, &funcs);
        let uncached1 = arena::analyze(&table, &funcs, &native_bodies, &live, &opts, &heap);
        let cached1 = arena::analyze_cached(
            &table,
            &funcs,
            &native_bodies,
            &live,
            &opts,
            &heap,
            |n| d1.get(n).copied(),
            &cache,
        );
        assert_eq!(uncached1, cached1);
        assert_eq!(cache.bounds_snapshot_stats().entries, 1);
        assert_eq!(cache.bounds_local_stats().entries, 2);

        // Warm 0-change build hits BoundsSnapshot directly without touching bounds_local.
        let cached_zero = arena::analyze_cached(
            &table,
            &funcs,
            &native_bodies,
            &live,
            &opts,
            &heap,
            |n| d1.get(n).copied(),
            &cache,
        );
        assert_eq!(uncached1, cached_zero);
        assert_eq!(cache.bounds_snapshot_stats().hits, 1);

        // 1-function edit to leaf constant: hits BoundsSnapshot delta path and matches uncached.
        let (_, it_leaf2, vf_leaf2) =
            mk_u32_const_fn(&base, "leaf$h2", mk_item_id(2), 99, None, false);
        table.insert(n_leaf.clone(), it_leaf2);
        funcs.insert(n_leaf.clone(), Ok(vf_leaf2));
        let d2 = compute_digests(&table, &funcs);
        assert_ne!(d1[&n_leaf], d2[&n_leaf]);
        let uncached2 = arena::analyze(&table, &funcs, &native_bodies, &live, &opts, &heap);
        let cached2 = arena::analyze_cached(
            &table,
            &funcs,
            &native_bodies,
            &live,
            &opts,
            &heap,
            |n| d2.get(n).copied(),
            &cache,
        );
        assert_eq!(uncached2, cached2);
        assert_eq!(cache.bounds_snapshot_stats().hits, 2);

        // Structural edit (leaf now calls main): reach_sig changes -> fails closed to full analyze.
        let (_, it_leaf3, vf_leaf3) = mk_u32_const_fn(
            &base,
            "leaf$h2",
            mk_item_id(2),
            99,
            Some((mk_item_id(1), "main$h1")),
            false,
        );
        table.insert(n_leaf.clone(), it_leaf3);
        funcs.insert(n_leaf, Ok(vf_leaf3));
        let d3 = compute_digests(&table, &funcs);
        let uncached3 = arena::analyze(&table, &funcs, &native_bodies, &live, &opts, &heap);
        let cached3 = arena::analyze_cached(
            &table,
            &funcs,
            &native_bodies,
            &live,
            &opts,
            &heap,
            |n| d3.get(n).copied(),
            &cache,
        );
        assert_eq!(uncached3, cached3);
    }

    #[test]
    fn ascii_compute_cached_matches_uncached_and_invalidates_on_static_edit() {
        let mut interns_raw = base_interns();
        let stat_link = interns_raw.intern_str("STAT_STR$h9");
        let ascii_str = interns_raw.intern_str("hello_ascii");
        let non_ascii_str = interns_raw.intern_str("héllo_utf8");
        let fn_path = interns_raw.intern_str("test_crate::read_static_str");
        let interns = Arc::new(interns_raw);

        let fn_id = mk_item_id(10);
        let stat_id = mk_item_id(11);
        let sig = Signature {
            arguments: Vec::new(),
            result: STR_SLICE_REF_TY,
            abi: AbiSignature {
                parameters: 0,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
        };
        let mut fb = FuncBuilder::new(fn_id, sig);
        let val = fb.op(
            RBlockId(0),
            OpKind::Const(ConstTree::Global {
                target: GlobalReference::Static(StaticRef {
                    definition: stat_id.definition,
                    link_name: stat_link,
                }),
                offset: 0,
            }),
            STR_SLICE_REF_TY,
            OriginId(0),
        );
        let elem = fb.op(
            RBlockId(0),
            OpKind::BorrowView {
                root: mires_jir_ssa::repr::Root::Value(val),
                path: vec![mires_jir_ssa::repr::Proj::ConstantIndex {
                    offset: 0,
                    min_length: 1,
                    from_end: false,
                }],
                mutable: false,
            },
            STR_REF_TY,
            OriginId(0),
        );
        let _ = elem;
        fb.terminate(RBlockId(0), RTerm::Return(Some(val)));
        let vf = fb
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("valid ascii test func")
            .into_abi_rewritten_unchanged();

        let fn_name = JsName::new("read_static_str$h1".to_owned());
        let stat_name = JsName::new("STAT_STR$h9".to_owned());
        let mk_static = |str_id| {
            let sbody = Body::Static(StaticBody {
                item: stat_id,
                ty: STR_SLICE_TY,
                mutable: false,
                init: ConstTree::Slice(vec![ConstTree::Str(str_id)]),
            });
            let origins = OriginTable {
                origins: IndexVec::new(),
                statements: Vec::new(),
                terminators: IndexVec::new(),
                locals: IndexVec::new(),
                item_path: fn_path,
                root: None,
            };
            LinkItem {
                name: stat_name.clone(),
                kind: ItemKind::Static,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: "test_crate::STAT_STR".to_owned(),
                crate_name: "test_crate".to_owned(),
                synthesized: None,
                map: Default::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir: LinkJir::from_decoded(
                    ItemSummary::synthetic_available(stat_name.clone(), Some(stat_id)),
                    sbody,
                    origins,
                    Arc::clone(&interns),
                ),
            }
        };
        let fn_item = LinkItem {
            name: fn_name.clone(),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::from([stat_name.clone()]),
            zombies: Vec::new(),
            linkage: Linkage::rooted(fn_name.clone()),
            debug_path: "test_crate::read_static_str".to_owned(),
            crate_name: "test_crate".to_owned(),
            synthesized: None,
            map: Default::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: LinkJir::from_summary_with_interns(
                ItemSummary::synthetic_available(fn_name.clone(), Some(fn_id)),
                Arc::clone(&interns),
            ),
        };

        let mut table = BTreeMap::from([
            (fn_name.clone(), fn_item),
            (stat_name.clone(), mk_static(ascii_str)),
        ]);
        let funcs = BTreeMap::from([(fn_name.clone(), vf.as_func())]);
        let repr = ReprOutcome::default();
        let abi = AbiPlan::default();
        let roots = BTreeSet::from([fn_name.clone()]);
        let defined = BTreeSet::from([fn_name, stat_name.clone()]);
        let live = defined.clone();
        let cache = PhaseCAnalysesMemCache::new();
        let fn_digest = Hash128::from_bytes([7; 16]);

        let uncached1 = ascii::compute(&funcs, &table, &repr, &abi, &roots, &defined, &live);
        let cached1 = ascii::compute_cached(
            &funcs,
            &table,
            &repr,
            &abi,
            &roots,
            &defined,
            &live,
            |_| Some(fn_digest),
            &cache,
        );
        assert_eq!(uncached1.funcs, cached1.funcs);
        assert!(
            !cached1.funcs.is_empty(),
            "ASCII static slice element should be proven ASCII"
        );

        // Warm 0-change hit on unchanged static hits Layer-1 AsciiSnapshot directly.
        let cached2 = ascii::compute_cached(
            &funcs,
            &table,
            &repr,
            &abi,
            &roots,
            &defined,
            &live,
            |_| Some(fn_digest),
            &cache,
        );
        assert_eq!(uncached1.funcs, cached2.funcs);
        assert_eq!(cache.ascii_snapshot_stats().hits, 1);

        // Edit immutable static to non-ASCII while keeping fn_digest identical: static_ascii_digest
        // mismatch must invalidate the cached entry and fail closed to non-ASCII!
        table.insert(stat_name.clone(), mk_static(non_ascii_str));
        let uncached3 = ascii::compute(&funcs, &table, &repr, &abi, &roots, &defined, &live);
        let cached3 = ascii::compute_cached(
            &funcs,
            &table,
            &repr,
            &abi,
            &roots,
            &defined,
            &live,
            |_| Some(fn_digest),
            &cache,
        );
        assert_eq!(uncached3.funcs, cached3.funcs);
        assert!(
            cached3.funcs.is_empty(),
            "non-ASCII static edit must invalidate cached ASCII provenance"
        );
    }

    #[test]
    fn post_dce_cached_matches_uncached_and_reports_exact_mutated_funcs() {
        let mut interns_raw = base_interns();
        let callee_link = interns_raw.intern_str("callee$h2");
        let interns = Arc::new(interns_raw);

        let caller_id = mk_item_id(20);
        let callee_id = mk_item_id(21);

        // Caller passes constant `7u32` to internal closed `callee(x) -> x`.
        let caller_sig = Signature {
            arguments: Vec::new(),
            result: U32_TY,
            abi: AbiSignature {
                parameters: 0,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
        };
        let mut fb_caller = FuncBuilder::new(caller_id, caller_sig);
        let c7 = fb_caller.op(
            RBlockId(0),
            OpKind::Const(ConstTree::Scalar {
                bits: 7,
                width: IntWidth::W32,
            }),
            U32_TY,
            OriginId(0),
        );
        let res = fb_caller.op(
            RBlockId(0),
            OpKind::Call {
                callee: RCallee::Direct {
                    item: callee_id,
                    link_name: callee_link,
                },
                args: vec![c7],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32_TY,
            OriginId(0),
        );
        fb_caller.terminate(RBlockId(0), RTerm::Return(Some(res)));
        let vf_caller = fb_caller
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("valid caller")
            .into_abi_rewritten_unchanged();

        let callee_sig = Signature {
            arguments: vec![U32_TY],
            result: U32_TY,
            abi: AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
        };
        let mut fb_callee = FuncBuilder::new(callee_id, callee_sig);
        let p0 = fb_callee.param(U32_TY, OriginId(0));
        fb_callee.terminate(RBlockId(0), RTerm::Return(Some(p0)));
        let vf_callee = fb_callee
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("valid callee")
            .into_abi_rewritten_unchanged();

        let n_caller = JsName::new("caller$h1".to_owned());
        let n_callee = JsName::new("callee$h2".to_owned());
        let mk_link = |name: &JsName, id: ItemId, is_root: bool, dep: Option<&JsName>| LinkItem {
            name: name.clone(),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: dep.cloned().into_iter().collect(),
            zombies: Vec::new(),
            linkage: if is_root {
                Linkage::rooted(name.clone())
            } else {
                Linkage::internal()
            },
            debug_path: format!("test_crate::{}", name.as_str()),
            crate_name: "test_crate".to_owned(),
            synthesized: None,
            map: Default::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: LinkJir::from_summary_with_interns(
                ItemSummary::synthetic_available(name.clone(), Some(id)),
                Arc::clone(&interns),
            ),
        };
        let table = BTreeMap::from([
            (
                n_caller.clone(),
                mk_link(&n_caller, caller_id, true, Some(&n_callee)),
            ),
            (n_callee.clone(), mk_link(&n_callee, callee_id, false, None)),
        ]);
        let live = BTreeSet::from([n_caller.clone(), n_callee.clone()]);
        let items = ItemIndex::from([
            (
                caller_id,
                ItemEntry {
                    name: n_caller.as_str().to_owned(),
                    params: Some(0),
                    result: Some(U32_TY),
                    arguments: Vec::new(),
                    caller_location: false,
                    caller_location_def: None,
                    is_core: false,
                    is_zst_closure_receiver: false,
                    standard: None,
                },
            ),
            (
                callee_id,
                ItemEntry {
                    name: n_callee.as_str().to_owned(),
                    params: Some(1),
                    result: Some(U32_TY),
                    arguments: vec![U32_TY],
                    caller_location: false,
                    caller_location_def: None,
                    is_core: false,
                    is_zst_closure_receiver: false,
                    standard: None,
                },
            ),
        ]);
        let repr = ReprOutcome::default();
        let str_region = InstalledStrRegion::uniform(false);
        let opts = Opts::default().with_optimized();
        let can_native = |_: &JsName| true;

        let base_funcs: BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>> =
            BTreeMap::from([
                (n_caller.clone(), Ok(vf_caller)),
                (n_callee.clone(), Ok(vf_callee)),
            ]);
        let tc = TypeTableHashCache::from_interns(std::iter::once(interns.as_ref()));
        let digests: BTreeMap<JsName, Hash128> = base_funcs
            .iter()
            .map(|(n, res)| {
                let vf = res.as_ref().expect("ok");
                (
                    n.clone(),
                    fn_cache::compute_opt_post_meta(vf, &interns, &tc, None, None)
                        .post_opt_with_types_digest,
                )
            })
            .collect();

        let mut funcs_uncached = base_funcs.clone();
        let out_uncached = optimize_whole_program_post_dce(
            &mut funcs_uncached,
            PostDceInput {
                table: &table,
                live: &live,
                items: &items,
                repr: &repr,
                str_region: &str_region,
                opts: &opts,
                can_use_native_string: &can_native,
                pinned_loc_items: None,
            },
        );
        assert!(
            out_uncached.mutated_funcs.contains(&n_callee),
            "uniform const scalar propagation must report mutated callee"
        );
        assert!(!out_uncached.mutated_funcs.contains(&n_caller));

        let cache = PhaseCAnalysesMemCache::new();
        let mut funcs_cached1 = base_funcs.clone();
        let out_cached1 = optimize_whole_program_post_dce_cached(
            &mut funcs_cached1,
            PostDceInput {
                table: &table,
                live: &live,
                items: &items,
                repr: &repr,
                str_region: &str_region,
                opts: &opts,
                can_use_native_string: &can_native,
                pinned_loc_items: None,
            },
            |n| digests.get(n).copied(),
            |n| digests.get(n).copied(),
            &cache,
        );
        assert_eq!(out_uncached.mutated_funcs, out_cached1.mutated_funcs);
        assert_eq!(cache.post_dce_local_stats().entries, 2);

        // Second run hits Layer-1 `PostDceSnapshot` and yields bit-identical IR.
        let mut funcs_cached2 = base_funcs;
        let out_cached2 = optimize_whole_program_post_dce_cached(
            &mut funcs_cached2,
            PostDceInput {
                table: &table,
                live: &live,
                items: &items,
                repr: &repr,
                str_region: &str_region,
                opts: &opts,
                can_use_native_string: &can_native,
                pinned_loc_items: None,
            },
            |n| digests.get(n).copied(),
            |n| digests.get(n).copied(),
            &cache,
        );
        assert_eq!(cache.post_dce_snapshot_stats().hits, 1);
        assert_eq!(out_uncached.mutated_funcs, out_cached2.mutated_funcs);
        for name in [&n_caller, &n_callee] {
            let f_u = funcs_uncached[name].as_ref().expect("ok").as_func();
            let f_c = funcs_cached2[name].as_ref().expect("ok").as_func();
            assert_eq!(format!("{f_u:?}"), format!("{f_c:?}"));
        }
    }

    #[test]
    fn decl_cow_and_hoist_consts_cached_scan_matches_uncached() {
        let mk_untouched_fn = |name: &str| {
            jsast::function(
                name,
                vec!["x".to_owned()],
                vec![Stmt::Return(Some(Expr::Binary(
                    jsast::BinOp::Add,
                    Box::new(Expr::Ident("x".to_owned())),
                    Box::new(Expr::Num(1.0)),
                )))],
            )
        };
        let mk_hoist_fn = |name: &str| {
            let loc = Expr::Object(vec![
                (
                    jsast::PropKey::from_raw("filename"),
                    Expr::Str("src/lib.rs".to_owned()),
                ),
                (jsast::PropKey::from_raw("line"), Expr::Num(10.0)),
                (jsast::PropKey::from_raw("col"), Expr::Num(4.0)),
            ]);
            jsast::function(name, Vec::new(), vec![Stmt::Return(Some(loc))])
        };

        let untouched_arc = Arc::new(mk_untouched_fn("untouched$h1"));
        let hoist_arc = Arc::new(mk_hoist_fn("hoister$h2"));
        let cached_untouched = Arc::new(CachedRetainedAst::build(
            Arc::clone(&untouched_arc),
            true,
            true,
            true,
        ));
        let cached_hoist = Arc::new(CachedRetainedAst::build(
            Arc::clone(&hoist_arc),
            true,
            true,
            true,
        ));

        // 1. Decl CoW self-invalidation + PrepareApplyKey bit-exact parity.
        let mut decl_cow = Decl::from_cached_arc(Arc::clone(&cached_untouched), true);
        assert!(Arc::ptr_eq(decl_cow.as_stmt_arc(), &untouched_arc));
        assert_eq!(
            decl_cow.cached_stmt_hash(),
            Some(cached_untouched.stmt_canonical_hash)
        );
        let opts = Opts::default().with_optimized();
        let opts_digest = thin_lto_opts_hash(&opts);
        let dummy_item = LinkItem {
            name: JsName::new("untouched$h1".to_owned()),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::rooted(JsName::new("untouched$h1".to_owned())),
            debug_path: "t::untouched".to_owned(),
            crate_name: "t".to_owned(),
            synthesized: None,
            map: Default::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        };
        let apply_key = fn_cache::compute_apply_key(&ApplyKeyInput {
            item: &dummy_item,
            pre_apply_refs: &BTreeSet::new(),
            opts: &opts,
            opts_digest,
            fat_str_opt: &FatStrOptCtx::default(),
            plain_box_only: false,
            fat_str: false,
            is_recursive: false,
        });
        let mk_body = |decl: Decl| LoweredBody {
            decl,
            refs: BTreeSet::new(),
            names: Vec::new(),
            loc: None,
            dts: None,
            zombies: Vec::new(),
            js_alloc_origins: Vec::new(),
            bigints: BTreeSet::new(),
            hoisted_consts: BTreeMap::new(),
        };
        let pk_cached = fn_cache::compute_prepare_apply_key(
            &dummy_item,
            &mk_body(Decl::from_cached_arc(Arc::clone(&cached_untouched), true)),
            apply_key,
        );
        let pk_plain = fn_cache::compute_prepare_apply_key(
            &dummy_item,
            &mk_body(Decl::from_stmt((*untouched_arc).clone(), true)),
            apply_key,
        );
        assert_eq!(
            pk_cached, pk_plain,
            "cached_stmt_hash PrepareApplyKey must match full AST hash bit-for-bit"
        );

        // Mutating Decl via edit_if_changed invalidates cached_ast and demotes Verified -> Unverified
        // while keeping the original shared Arc<Stmt> untouched.
        assert!(decl_cow.edit_if_changed(|s| {
            if let Stmt::FunctionDecl { body, .. } = s {
                body.push(Stmt::Return(None));
                true
            } else {
                false
            }
        }));
        assert!(!decl_cow.is_verified());
        assert!(decl_cow.cached_ast().is_none());
        assert!(decl_cow.cached_stmt_hash().is_none());
        assert!(!Arc::ptr_eq(decl_cow.as_stmt_arc(), &untouched_arc));
        assert_eq!(
            match untouched_arc.as_ref() {
                Stmt::FunctionDecl { body, .. } => body.len(),
                _ => 0,
            },
            1
        );

        // 2. hoist_consts::run_sparse with CachedRetainedAst vs uncached produces bit-identical
        //    output while preserving zero-clone Arc sharing on untouched retained rows.
        let n_u = JsName::new("untouched$h1".to_owned());
        let n_h = JsName::new("hoister$h2".to_owned());
        let mk_table = || {
            let mut it_h = dummy_item.clone();
            it_h.name = n_h.clone();
            BTreeMap::from([(n_u.clone(), dummy_item.clone()), (n_h.clone(), it_h)])
        };
        let mk_rows = |use_cache: bool| -> Vec<PhaseCRow<()>> {
            let d_u = if use_cache {
                Decl::from_cached_arc(Arc::clone(&cached_untouched), true)
            } else {
                Decl::from_stmt((*untouched_arc).clone(), true)
            };
            let d_h = if use_cache {
                Decl::from_cached_arc(Arc::clone(&cached_hoist), true)
            } else {
                Decl::from_stmt((*hoist_arc).clone(), true)
            };
            vec![
                PhaseCRow::Retained(Box::new(LoweredRow {
                    name: n_u.clone(),
                    result: Ok(mk_body(d_u)),
                    stats: OptStats::default(),
                    alloc: None,
                })),
                PhaseCRow::Retained(Box::new(LoweredRow {
                    name: n_h.clone(),
                    result: Ok(mk_body(d_h)),
                    stats: OptStats::default(),
                    alloc: None,
                })),
            ]
        };

        let skipped = HoistSkippedSummary::default();
        let mut table_plain = mk_table();
        let mut def_plain = BTreeSet::from([n_u.clone(), n_h.clone()]);
        let mut live_plain = def_plain.clone();
        let mut rows_plain = mk_rows(false);
        let added_plain = hoist_consts::run_sparse(
            &mut table_plain,
            &mut rows_plain,
            &skipped,
            &mut def_plain,
            &mut live_plain,
            &opts,
            false,
        );

        let mut table_cached = mk_table();
        let mut def_cached = BTreeSet::from([n_u.clone(), n_h.clone()]);
        let mut live_cached = def_cached.clone();
        let mut rows_cached = mk_rows(true);
        let added_cached = hoist_consts::run_sparse(
            &mut table_cached,
            &mut rows_cached,
            &skipped,
            &mut def_cached,
            &mut live_cached,
            &opts,
            false,
        );

        assert!(added_plain);
        assert_eq!(added_plain, added_cached);
        assert_eq!(def_plain, def_cached);
        assert_eq!(live_plain, live_cached);
        assert_eq!(
            table_plain.keys().collect::<Vec<_>>(),
            table_cached.keys().collect::<Vec<_>>()
        );
        for (k, v_plain) in &table_plain {
            assert_eq!(
                v_plain.js, table_cached[k].js,
                "synthesized JS mismatch for {k}"
            );
        }
        // Verify untouched row kept zero-clone Arc sharing & cached_ast, while mutated hoister
        // row cleared cached_ast and produced identical AST to uncached!
        match (&rows_plain[0], &rows_cached[0]) {
            (PhaseCRow::Retained(rp), PhaseCRow::Retained(rc)) => {
                let bp = rp.result.as_ref().expect("ok");
                let bc = rc.result.as_ref().expect("ok");
                assert_eq!(bp.decl.as_stmt(), bc.decl.as_stmt());
                assert!(
                    Arc::ptr_eq(bc.decl.as_stmt_arc(), &untouched_arc),
                    "untouched retained row must preserve zero-clone CoW Arc<Stmt>"
                );
                assert!(bc.decl.cached_ast().is_some());
            }
            _ => panic!("expected Retained rows"),
        }
        match (&rows_plain[1], &rows_cached[1]) {
            (PhaseCRow::Retained(rp), PhaseCRow::Retained(rc)) => {
                let bp = rp.result.as_ref().expect("ok");
                let bc = rc.result.as_ref().expect("ok");
                assert_eq!(bp.decl.as_stmt(), bc.decl.as_stmt());
                assert_eq!(bp.refs, bc.refs);
                assert!(
                    bc.decl.cached_ast().is_none(),
                    "mutated retained row must invalidate cached_ast"
                );
            }
            _ => panic!("expected Retained rows"),
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end fixture testing arena skeleton snapshot hit and fail-closed invalidation"
    )]
    fn bounds_skeleton_hash_hits_snapshot_on_non_sensitive_edit_inside_arena_touching_fn_and_fails_closed(
    ) {
        use mires_object::jir::semantic::{BinaryOp, StandardOperation};
        use mires_object::jir::types::{
            AdtKind, FieldDescriptor, FieldKey, HeapAllocator, NominalAbi, PinnedBoundary,
            StructCandidate, StructMeta,
        };

        const NODE_TY: TypeId = TypeId(40);
        const VEC_NODE_TY: TypeId = TypeId(41);
        const REF_MUT_VEC_NODE_TY: TypeId = TypeId(42);
        const NODE_DEF: DefinitionId = DefinitionId {
            crate_id: 77,
            local_hash: 1001,
        };
        const VEC_DEF: DefinitionId = DefinitionId {
            crate_id: 2,
            local_hash: 2002,
        };

        let mk_arena_func = |mul_rhs: u128, add_rhs: u128, msg: &str| {
            let mut interns = base_interns();
            let node_name = interns.intern_str("Node");
            let idx_name = interns.intern_str("idx");
            let vec_name = interns.intern_str("Vec");
            let len_name = interns.intern_str("len");
            let push_sym = interns.intern_str("vec_push$h9");
            let str_id = interns.intern_str(msg);
            interns.intern_type(TypeDescriptor {
                id: NODE_TY,
                name: None,
                kind: TypeKind::Adt {
                    def: NODE_DEF,
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: node_name,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(idx_name),
                            ty: U32_TY,
                            offset: 0,
                        }]),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("non-zero")),
                js: JsFacts {
                    is_indirect: true,
                    ..JsFacts::plain(NODE_TY)
                },
            });
            interns.intern_type(TypeDescriptor {
                id: VEC_NODE_TY,
                name: None,
                kind: TypeKind::Adt {
                    def: VEC_DEF,
                    args: vec![NODE_TY],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: vec_name,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(len_name),
                            ty: U32_TY,
                            offset: 0,
                        }]),
                        meta: StructMeta {
                            candidate: StructCandidate::Vec(HeapAllocator::Global),
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(12, NonZeroU64::new(4).expect("non-zero")),
                js: JsFacts {
                    is_indirect: true,
                    ..JsFacts::plain(VEC_NODE_TY)
                },
            });
            interns.intern_type(TypeDescriptor {
                id: REF_MUT_VEC_NODE_TY,
                name: None,
                kind: TypeKind::Reference {
                    mutable: true,
                    pointee: VEC_NODE_TY,
                },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("non-zero")),
                js: JsFacts::plain(REF_MUT_VEC_NODE_TY),
            });
            let interns_arc = Arc::new(interns);
            let fn_id = mk_item_id(50);
            let push_id = mk_item_id(51);
            let sig = Signature {
                arguments: vec![REF_MUT_VEC_NODE_TY, U32_TY],
                result: UNIT_TY,
                abi: AbiSignature {
                    parameters: 2,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
            };
            let mut fb = FuncBuilder::new(fn_id, sig);
            let p_vec = fb.param(REF_MUT_VEC_NODE_TY, OriginId(0));
            let p_x = fb.param(U32_TY, OriginId(0));
            // Non-sensitive string literal & non-sensitive Mul constant:
            let _msg_val = fb.op(
                RBlockId(0),
                OpKind::Const(ConstTree::Str(str_id)),
                STR_REF_TY,
                OriginId(0),
            );
            let c_mul = fb.op(
                RBlockId(0),
                OpKind::Const(ConstTree::Scalar {
                    bits: mul_rhs,
                    width: IntWidth::W32,
                }),
                U32_TY,
                OriginId(0),
            );
            let _prod = fb.op(
                RBlockId(0),
                OpKind::Binary {
                    op: BinaryOp::Mul,
                    l: p_x,
                    r: c_mul,
                    ty: U32_TY,
                },
                U32_TY,
                OriginId(0),
            );
            // Sensitive Add constant feeding Node { idx } pushed into Vec<Node>:
            let c_add = fb.op(
                RBlockId(0),
                OpKind::Const(ConstTree::Scalar {
                    bits: add_rhs,
                    width: IntWidth::W32,
                }),
                U32_TY,
                OriginId(0),
            );
            let sum = fb.op(
                RBlockId(0),
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: p_x,
                    r: c_add,
                    ty: U32_TY,
                },
                U32_TY,
                OriginId(0),
            );
            let node = fb.op(
                RBlockId(0),
                OpKind::Aggregate {
                    ty: NODE_TY,
                    variant: 0,
                    active_field: None,
                    fields: vec![sum],
                },
                NODE_TY,
                OriginId(0),
            );
            let _push = fb.op(
                RBlockId(0),
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: push_id,
                        link_name: push_sym,
                    },
                    args: vec![p_vec, node],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::VecPush),
                },
                UNIT_TY,
                OriginId(0),
            );
            fb.terminate(RBlockId(0), RTerm::Return(None));
            let vf = fb
                .finish()
                .into_verified::<PreAbi>(&interns_arc.types)
                .expect("valid arena fn")
                .into_abi_rewritten_unchanged();
            let name = JsName::new("run_once$h1".to_owned());
            let item = LinkItem {
                name: name.clone(),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::rooted(name.clone()),
                debug_path: "bench::run_once".to_owned(),
                crate_name: "bench".to_owned(),
                synthesized: None,
                map: Default::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir: LinkJir::from_summary_with_interns(
                    ItemSummary::synthetic_available(name.clone(), Some(fn_id)),
                    interns_arc,
                ),
            };
            (name, item, vf)
        };

        let compute_digest = |item: &LinkItem, vf: &VerifiedFunc<AbiRewritten>| {
            let interns = item.jir.interns().expect("interns");
            let tc = TypeTableHashCache::from_interns(std::iter::once(interns));
            fn_cache::precompute_pre_opt_func(vf, interns, &tc).canonical_with_types_digest
        };

        let (name, it1, vf1) = mk_arena_func(131, 0, "ESM");
        let d1 = compute_digest(&it1, &vf1);
        let mut table = BTreeMap::from([(name.clone(), it1)]);
        let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>> =
            BTreeMap::from([(name.clone(), Ok(vf1))]);
        let live = BTreeSet::from([name.clone()]);
        let native_bodies = BTreeMap::new();
        let opts = Opts::default().with_optimized();
        let heap = HeapPlan::default();
        let cache = PhaseCAnalysesMemCache::new();

        let uncached1 = arena::analyze(&table, &funcs, &native_bodies, &live, &opts, &heap);
        let cached1 = arena::analyze_cached(
            &table,
            &funcs,
            &native_bodies,
            &live,
            &opts,
            &heap,
            |_| Some(d1),
            &cache,
        );
        assert_eq!(uncached1, cached1);
        assert_eq!(cache.bounds_snapshot_stats().hits, 0);

        // Edit A: change non-sensitive Mul scalar (131 -> 137) and string literal ("ESM" -> "ESM (v2)")
        // inside a function that touches Vec<Node> / Node! Skeleton hash matches -> BoundsSnapshot HIT!
        let (_, it2, vf2) = mk_arena_func(137, 0, "ESM (v2)");
        let d2 = compute_digest(&it2, &vf2);
        assert_ne!(d1, d2);
        table.insert(name.clone(), it2);
        funcs.insert(name.clone(), Ok(vf2));
        let uncached2 = arena::analyze(&table, &funcs, &native_bodies, &live, &opts, &heap);
        let cached2 = arena::analyze_cached(
            &table,
            &funcs,
            &native_bodies,
            &live,
            &opts,
            &heap,
            |_| Some(d2),
            &cache,
        );
        assert_eq!(uncached2, cached2);
        assert_eq!(
            cache.bounds_snapshot_stats().hits,
            1,
            "non-sensitive scalar+string edit inside arena-touching fn must hit BoundsSnapshot via skeleton hash"
        );

        // Edit B: change sensitive Add constant feeding Node { idx } (0 -> 1) -> skeleton hash
        // MUST diverge and fail closed (no snapshot hit), matching uncached bit-for-bit!
        let (_, it3, vf3) = mk_arena_func(137, 1, "ESM (v2)");
        let d3 = compute_digest(&it3, &vf3);
        assert_ne!(d2, d3);
        table.insert(name.clone(), it3);
        funcs.insert(name, Ok(vf3));
        let uncached3 = arena::analyze(&table, &funcs, &native_bodies, &live, &opts, &heap);
        let cached3 = arena::analyze_cached(
            &table,
            &funcs,
            &native_bodies,
            &live,
            &opts,
            &heap,
            |_| Some(d3),
            &cache,
        );
        assert_eq!(uncached3, cached3);
        assert_eq!(
            cache.bounds_snapshot_stats().hits,
            1,
            "sensitive arena index edit must fail closed and NOT reuse previous BoundsSnapshot"
        );
    }

    #[test]
    fn ascii_snapshot_delta_hits_on_ascii_edit_and_invalidates_on_non_ascii_edit() {
        let mk_str_fn = |name: &str, id: ItemId, literal: &str| {
            let mut interns = base_interns();
            let s_id = interns.intern_str(literal);
            let interns_arc = Arc::new(interns);
            let sig = Signature {
                arguments: Vec::new(),
                result: STR_REF_TY,
                abi: AbiSignature {
                    parameters: 0,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
            };
            let mut fb = FuncBuilder::new(id, sig);
            let s = fb.op(
                RBlockId(0),
                OpKind::Const(ConstTree::Str(s_id)),
                STR_REF_TY,
                OriginId(0),
            );
            fb.terminate(RBlockId(0), RTerm::Return(Some(s)));
            let vf = fb
                .finish()
                .into_verified::<PreAbi>(&interns_arc.types)
                .expect("valid str fn")
                .into_abi_rewritten_unchanged();
            let js_name = JsName::new(name.to_owned());
            let item = LinkItem {
                name: js_name.clone(),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::rooted(js_name.clone()),
                debug_path: format!("test_crate::{name}"),
                crate_name: "test_crate".to_owned(),
                synthesized: None,
                map: Default::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir: LinkJir::from_summary_with_interns(
                    ItemSummary::synthetic_available(js_name.clone(), Some(id)),
                    interns_arc,
                ),
            };
            (js_name, item, vf)
        };

        let (n_a, it_a, vf_a) = mk_str_fn("helper$h1", mk_item_id(60), "ok");
        let (n_b, it_b1, vf_b1) = mk_str_fn("app$h2", mk_item_id(61), "ESM");
        let mut table = BTreeMap::from([(n_a.clone(), it_a), (n_b.clone(), it_b1)]);
        let repr = ReprOutcome::default();
        let abi = AbiPlan::default();
        let roots = BTreeSet::from([n_a.clone(), n_b.clone()]);
        let defined = roots.clone();
        let live = roots.clone();
        let cache = PhaseCAnalysesMemCache::new();
        let d_a = Hash128::from_bytes([1; 16]);
        let d_b1 = Hash128::from_bytes([2; 16]);
        let d_b2 = Hash128::from_bytes([3; 16]);
        let d_b3 = Hash128::from_bytes([4; 16]);

        let funcs1 = BTreeMap::from([
            (n_a.clone(), vf_a.as_func()),
            (n_b.clone(), vf_b1.as_func()),
        ]);
        let uncached1 = ascii::compute(&funcs1, &table, &repr, &abi, &roots, &defined, &live);
        let cached1 = ascii::compute_cached(
            &funcs1,
            &table,
            &repr,
            &abi,
            &roots,
            &defined,
            &live,
            |n| Some(if n == &n_a { d_a } else { d_b1 }),
            &cache,
        );
        assert_eq!(uncached1.funcs, cached1.funcs);
        assert!(cached1.funcs.contains_key(&n_b));

        // 1-function ASCII edit ("ESM" -> "ESM (v2)"): local_content_hash matches -> AsciiSnapshot HIT!
        let (_, it_b2, vf_b2) = mk_str_fn("app$h2", mk_item_id(61), "ESM (v2)");
        table.insert(n_b.clone(), it_b2);
        let funcs2 = BTreeMap::from([
            (n_a.clone(), vf_a.as_func()),
            (n_b.clone(), vf_b2.as_func()),
        ]);
        let uncached2 = ascii::compute(&funcs2, &table, &repr, &abi, &roots, &defined, &live);
        let cached2 = ascii::compute_cached(
            &funcs2,
            &table,
            &repr,
            &abi,
            &roots,
            &defined,
            &live,
            |n| Some(if n == &n_a { d_a } else { d_b2 }),
            &cache,
        );
        assert_eq!(uncached2.funcs, cached2.funcs);
        assert_eq!(
            cache.ascii_snapshot_stats().hits,
            1,
            "1-fn ASCII literal edit must hit Layer-1 AsciiSnapshot"
        );

        // Non-ASCII edit ("ESM (v2)" -> "ESM 🚀"): local_content_hash diverges -> fail closed!
        let (_, it_b3, vf_b3) = mk_str_fn("app$h2", mk_item_id(61), "ESM \u{1F680}");
        table.insert(n_b.clone(), it_b3);
        let funcs3 = BTreeMap::from([
            (n_a.clone(), vf_a.as_func()),
            (n_b.clone(), vf_b3.as_func()),
        ]);
        let uncached3 = ascii::compute(&funcs3, &table, &repr, &abi, &roots, &defined, &live);
        let cached3 = ascii::compute_cached(
            &funcs3,
            &table,
            &repr,
            &abi,
            &roots,
            &defined,
            &live,
            |n| Some(if n == &n_a { d_a } else { d_b3 }),
            &cache,
        );
        assert_eq!(uncached3.funcs, cached3.funcs);
        assert!(
            !cached3.funcs.contains_key(&n_b),
            "non-ASCII literal edit must invalidate AsciiSnapshot and remove ASCII fact"
        );
        assert_eq!(cache.ascii_snapshot_stats().hits, 1);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end fixture testing PostDceSnapshot delta hit with local $loc rewrite and invalidation"
    )]
    fn post_dce_snapshot_delta_hits_on_non_structural_edit_and_rewrites_changed_loc_caller() {
        let mut interns_raw = base_interns();
        let file_id = interns_raw.intern_str("src/lib.rs");
        let site_id = interns_raw.intern_source_fact(mires_object::jir::origin::SourceFact {
            file: file_id,
            line: 42,
            col: 5,
        });
        let loc_callee_link = interns_raw.intern_str("loc_callee$h2");
        let const_callee_link = interns_raw.intern_str("const_callee$h3");
        let interns = Arc::new(interns_raw);

        let caller_id = mk_item_id(70);
        let loc_callee_id = mk_item_id(71);
        let const_callee_id = mk_item_id(72);

        let build_caller = |local_const: u128, passed_const: u128| {
            let sig = Signature {
                arguments: Vec::new(),
                result: U32_TY,
                abi: AbiSignature {
                    parameters: 0,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
            };
            let mut fb = FuncBuilder::new(caller_id, sig);
            let _dead_local = fb.op(
                RBlockId(0),
                OpKind::Const(ConstTree::Scalar {
                    bits: local_const,
                    width: IntWidth::W32,
                }),
                U32_TY,
                OriginId(0),
            );
            let _loc_res = fb.op(
                RBlockId(0),
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: loc_callee_id,
                        link_name: loc_callee_link,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::Site(site_id),
                    semantic: CallSemantic::Ordinary,
                },
                U32_TY,
                OriginId(0),
            );
            let c_arg = fb.op(
                RBlockId(0),
                OpKind::Const(ConstTree::Scalar {
                    bits: passed_const,
                    width: IntWidth::W32,
                }),
                U32_TY,
                OriginId(0),
            );
            let res = fb.op(
                RBlockId(0),
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: const_callee_id,
                        link_name: const_callee_link,
                    },
                    args: vec![c_arg],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                U32_TY,
                OriginId(0),
            );
            fb.terminate(RBlockId(0), RTerm::Return(Some(res)));
            fb.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("valid caller")
                .into_abi_rewritten_unchanged()
        };

        // `loc_callee` declares `caller_location: true` but never forwards `$loc` -> stripped!
        let vf_loc_callee = {
            let sig = Signature {
                arguments: Vec::new(),
                result: U32_TY,
                abi: AbiSignature {
                    parameters: 0,
                    spread: None,
                    caller_location: true,
                    inline: InlineHint::None,
                },
            };
            let mut fb = FuncBuilder::new(loc_callee_id, sig);
            let c1 = fb.op(
                RBlockId(0),
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                U32_TY,
                OriginId(0),
            );
            fb.terminate(RBlockId(0), RTerm::Return(Some(c1)));
            fb.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("valid loc_callee")
                .into_abi_rewritten_unchanged()
        };

        // `const_callee(x) -> x` receives uniform const `7` -> mutated by const_params!
        let vf_const_callee = {
            let sig = Signature {
                arguments: vec![U32_TY],
                result: U32_TY,
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
            };
            let mut fb = FuncBuilder::new(const_callee_id, sig);
            let p0 = fb.param(U32_TY, OriginId(0));
            fb.terminate(RBlockId(0), RTerm::Return(Some(p0)));
            fb.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("valid const_callee")
                .into_abi_rewritten_unchanged()
        };

        let n_caller = JsName::new("caller$h1".to_owned());
        let n_loc = JsName::new("loc_callee$h2".to_owned());
        let n_const = JsName::new("const_callee$h3".to_owned());
        let mk_link = |name: &JsName, id: ItemId, is_root: bool, deps: &[&JsName]| LinkItem {
            name: name.clone(),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: deps.iter().map(|d| (*d).clone()).collect(),
            zombies: Vec::new(),
            linkage: if is_root {
                Linkage::rooted(name.clone())
            } else {
                Linkage::internal()
            },
            debug_path: format!("test_crate::{}", name.as_str()),
            crate_name: "test_crate".to_owned(),
            synthesized: None,
            map: Default::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: LinkJir::from_summary_with_interns(
                ItemSummary::synthetic_available(name.clone(), Some(id)),
                Arc::clone(&interns),
            ),
        };
        let table = BTreeMap::from([
            (
                n_caller.clone(),
                mk_link(&n_caller, caller_id, true, &[&n_loc, &n_const]),
            ),
            (n_loc.clone(), mk_link(&n_loc, loc_callee_id, false, &[])),
            (
                n_const.clone(),
                mk_link(&n_const, const_callee_id, false, &[]),
            ),
        ]);
        let live = BTreeSet::from([n_caller.clone(), n_loc.clone(), n_const.clone()]);
        let items = ItemIndex::from([
            (
                caller_id,
                ItemEntry {
                    name: n_caller.as_str().to_owned(),
                    params: Some(0),
                    result: Some(U32_TY),
                    arguments: Vec::new(),
                    caller_location: false,
                    caller_location_def: None,
                    is_core: false,
                    is_zst_closure_receiver: false,
                    standard: None,
                },
            ),
            (
                loc_callee_id,
                ItemEntry {
                    name: n_loc.as_str().to_owned(),
                    params: Some(1),
                    result: Some(U32_TY),
                    arguments: Vec::new(),
                    caller_location: true,
                    caller_location_def: None,
                    is_core: false,
                    is_zst_closure_receiver: false,
                    standard: None,
                },
            ),
            (
                const_callee_id,
                ItemEntry {
                    name: n_const.as_str().to_owned(),
                    params: Some(1),
                    result: Some(U32_TY),
                    arguments: vec![U32_TY],
                    caller_location: false,
                    caller_location_def: None,
                    is_core: false,
                    is_zst_closure_receiver: false,
                    standard: None,
                },
            ),
        ]);
        let repr = ReprOutcome::default();
        let str_region = InstalledStrRegion::uniform(false);
        let opts = Opts::default().with_optimized();
        let can_native = |_: &JsName| true;
        let cache = PhaseCAnalysesMemCache::new();
        let tc = TypeTableHashCache::from_interns(std::iter::once(interns.as_ref()));

        let run_pair = |local_c: u128, passed_c: u128| {
            let base: BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>> =
                BTreeMap::from([
                    (n_caller.clone(), Ok(build_caller(local_c, passed_c))),
                    (n_loc.clone(), Ok(vf_loc_callee.clone())),
                    (n_const.clone(), Ok(vf_const_callee.clone())),
                ]);
            let digests: BTreeMap<JsName, Hash128> = base
                .iter()
                .map(|(n, r)| {
                    (
                        n.clone(),
                        fn_cache::compute_opt_post_meta(
                            r.as_ref().expect("ok"),
                            &interns,
                            &tc,
                            None,
                            None,
                        )
                        .post_opt_with_types_digest,
                    )
                })
                .collect();
            let mut f_uncached = base.clone();
            let out_u = optimize_whole_program_post_dce(
                &mut f_uncached,
                PostDceInput {
                    table: &table,
                    live: &live,
                    items: &items,
                    repr: &repr,
                    str_region: &str_region,
                    opts: &opts,
                    can_use_native_string: &can_native,
                    pinned_loc_items: None,
                },
            );
            let mut f_cached = base;
            let out_c = optimize_whole_program_post_dce_cached(
                &mut f_cached,
                PostDceInput {
                    table: &table,
                    live: &live,
                    items: &items,
                    repr: &repr,
                    str_region: &str_region,
                    opts: &opts,
                    can_use_native_string: &can_native,
                    pinned_loc_items: None,
                },
                |n| digests.get(n).copied(),
                |n| digests.get(n).copied(),
                &cache,
            );
            assert_eq!(out_u.mutated_funcs, out_c.mutated_funcs);
            assert_eq!(out_u.stripped_loc_items, out_c.stripped_loc_items);
            for name in [&n_caller, &n_loc, &n_const] {
                let fu = f_uncached[name].as_ref().expect("ok").as_func();
                let fc = f_cached[name].as_ref().expect("ok").as_func();
                assert_eq!(
                    format!("{fu:?}"),
                    format!("{fc:?}"),
                    "post_dce IR mismatch for {name}"
                );
            }
        };

        // Run 1 (cold): populates PostDceSnapshot.
        run_pair(131, 7);
        assert_eq!(cache.post_dce_snapshot_stats().hits, 0);

        // Run 2 (1-fn non-structural edit 131 -> 137 in caller of `$loc`-stripped callee):
        // Hits Layer-1 PostDceSnapshot AND runs local `rewrite_stripped_caller_loc_sites`!
        run_pair(137, 7);
        assert_eq!(
            cache.post_dce_snapshot_stats().hits,
            1,
            "1-fn non-structural edit in caller must hit PostDceSnapshot and rewrite its $loc call site locally"
        );

        // Run 3 (change const argument 7 -> 9 passed to `const_callee`):
        // `scan_content_hash` changes -> fails closed (no snapshot hit) and propagates `9` bit-exact!
        run_pair(137, 9);
        assert_eq!(
            cache.post_dce_snapshot_stats().hits,
            1,
            "changing const arg passed to closed callee must invalidate PostDceSnapshot"
        );
    }

    #[test]
    fn ptr_world_resolve_cache_matches_uncached_and_invalidates_on_plan_change() {
        use crate::analysis::byte_views::ByteViewMode;
        use crate::analysis::heap::World2Mode;
        use crate::analysis::ptr_world::{
            ComponentSummary, PtrComponentId, PtrWorldPlan, PtrWorldSolveConfig,
        };

        let base = Arc::new(base_interns());
        let (name, item, vf) =
            mk_u32_const_fn(&base, "pw_worker$h1", mk_item_id(80), 5, None, true);
        let interns = item.jir.interns().expect("interns");
        let type_cache = TypeTableHashCache::from_interns(std::iter::once(interns));
        let opts = Opts::default().with_optimized();
        let opts_digest = thin_lto_opts_hash(&opts);
        let opt_cx = OptFuncCx {
            opts: &opts,
            bounds_facts: None,
            effects: None,
        };
        let pre = fn_cache::precompute_pre_opt_func(&vf, interns, &type_cache);
        let post_meta = fn_cache::compute_opt_post_meta(
            &vf,
            interns,
            &type_cache,
            Some(&pre),
            item.jir.body_ref(),
        );
        let table = BTreeMap::from([(name.clone(), item.clone())]);
        let defined = BTreeSet::from([name.clone()]);
        let live = defined.clone();
        let items = ItemIndex::new();
        let drop_glue = DropGlueIndex::new();
        let repr = ReprOutcome::default();
        let str_region = InstalledStrRegion::uniform(false);
        let vtables = VtableIndex::new();
        let abi = AbiPlan::default();
        let soa = crate::plan::soa_vec::SoaPlan::default();
        let pod_flat = crate::plan::pod_flat::PodFlatPlan::default();
        let flat_i64 = crate::plan::flat_i64_array::FlatI64ArrayPlan::default();
        let flat_fields = crate::plan::flat_fields::FlatFieldsPlan::default();
        let empty_windowed = BTreeMap::new();
        let names = vec![name.clone()];
        let sentinel_err = JsName::new("$err".to_owned());

        let mk_plan = |sum: ComponentSummary| PtrWorldPlan {
            components: IndexVec::from(vec![sum]),
            node_to_component: BTreeMap::new(),
            item_summaries: BTreeMap::from([(vf.item, (1, sum))]),
            escaped_raw_byte_structs: BTreeSet::new(),
            u16_pure_world1: true,
            any_world2_linear: false,
            opaque_component: PtrComponentId(0),
            config: PtrWorldSolveConfig::from_modes(
                true,
                true,
                World2Mode::Off,
                ByteViewMode::ProxyFreeElideScalar,
                false,
                false,
            ),
        };

        let mut heap1 = HeapPlan::default();
        heap1.set_ptr_world(mk_plan(ComponentSummary::pure_world1()));
        let env1 = LinkPhaseEnvHash::build(&items, &repr, &str_region, &vtables, &heap1);
        let cache = PhaseCAnalysesMemCache::new();

        let compute_key = |heap: &HeapPlan,
                           env_hash: &LinkPhaseEnvHash<'_>,
                           pc: Option<&PhaseCAnalysesMemCache>,
                           meta: Option<&CachedOptPostMeta>| {
            let ctx = Ctx {
                opts: &opts,
                devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
                items: &items,
                drop_glue: &drop_glue,
                vec_oob_asserts: crate::lower::js::host::EMPTY_VEC_OOB_ASSERTS,
                vtables: &vtables,
                byte_views: ByteViewPlan::default(),
                heap,
                fat_str: false,
                track_panic_unwind: false,
            };
            let lcx = LowerAllCx {
                table: &table,
                names: &names,
                ctx: &ctx,
                plan: &abi,
                repr: &repr,
                repr_body_overrides: None,
                soa: &soa,
                pod_flat: &pod_flat,
                flat_i64_array: &flat_i64,
                flat_fields: &flat_fields,
                str_region: &str_region,
                effects: None,
                windowed_chunk_slice_params: &empty_windowed,
                has_int_to_ptr: false,
                defined: &defined,
                live: &live,
                fault: None,
                bigints: None,
                vtable_pics: None,
            };
            fn_cache::compute_fn_lower_key(&FnLowerKeyInput {
                name: &name,
                item: &item,
                func: &vf,
                interns,
                lcx: &lcx,
                opt_cx: &opt_cx,
                abi_plan: &abi,
                heap,
                windowed: &empty_windowed,
                ascii: None,
                readonly_callees: None,
                erased_cast_facts: None,
                spill_prefix: "$sp",
                sentinel_err: &sentinel_err,
                opts_digest,
                is_streaming: true,
                type_cache: &type_cache,
                env_hash,
                precomputed_post_opt: meta,
                phase_c_cache: pc,
            })
            .expect("key")
        };

        let k_uncached1 = compute_key(&heap1, &env1, None, None);
        let k_cached1 = compute_key(&heap1, &env1, Some(&cache), Some(&post_meta));
        assert_eq!(k_uncached1, k_cached1);
        assert_eq!(cache.ptr_world_resolve_stats().entries, 1);
        assert_eq!(cache.ptr_world_resolve_stats().hits, 0);

        // Second call with identical PtrWorldPlan hits the 16-shard ptr_world_resolve cache!
        let k_cached1_hit = compute_key(&heap1, &env1, Some(&cache), Some(&post_meta));
        assert_eq!(k_uncached1, k_cached1_hit);
        assert_eq!(cache.ptr_world_resolve_stats().hits, 1);

        // Mutating PtrWorldPlan changes pw_plan_digest -> cache miss + new FnLowerKey matching uncached!
        let mut heap2 = HeapPlan::default();
        heap2.set_ptr_world(mk_plan(ComponentSummary::conservative(
            crate::analysis::ptr_world::ComponentByteView::RawByteDerefs,
            true,
            false,
            false,
        )));
        let env2 = LinkPhaseEnvHash::build(&items, &repr, &str_region, &vtables, &heap2);
        let k_uncached2 = compute_key(&heap2, &env2, None, None);
        let k_cached2 = compute_key(&heap2, &env2, Some(&cache), Some(&post_meta));
        assert_eq!(k_uncached2, k_cached2);
        assert_ne!(k_uncached1, k_uncached2);
        assert_eq!(cache.ptr_world_resolve_stats().hits, 1);
        assert_eq!(cache.ptr_world_resolve_stats().entries, 2);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end post_dce snapshot StrId renumbering regression fixture"
    )]
    fn post_dce_snapshot_renumbered_str_ids_reapplies_loc_callsite_locally_without_stale_ids() {
        use crate::item::LinkJir;
        use crate::link::compile::InstalledStrRegion;
        use crate::lower::js::host::{ItemEntry, ItemIndex};
        use crate::opt::post_dce::{
            optimize_whole_program_post_dce, optimize_whole_program_post_dce_cached, PostDceInput,
        };
        use crate::plan::native_types::ReprOutcome;
        use mires_jir_ssa::repr::{FuncBuilder, OpKind, PreAbi, RBlockId, RCallee, RTerm};
        use mires_object::jir::origin::{CallerLocation, OriginId, SourceFact};
        use mires_object::jir::semantic::{
            AbiSignature, CallSemantic, ConstTree, InlineHint, Signature,
        };
        use mires_object::jir::summary::ItemSummary;
        use mires_object::object::Linkage;

        let caller_id = mk_item_id(90);
        let loc_callee_id = mk_item_id(91);
        let const_callee_id = mk_item_id(92);

        let n_caller = JsName::new("caller_rn$h1".to_owned());
        let n_loc = JsName::new("loc_callee_rn$h2".to_owned());
        let n_const = JsName::new("const_callee_rn$h3".to_owned());

        let build_world = |pad_count: usize| {
            let mut ins = base_interns();
            for p in 0..pad_count {
                let pad_s = ins.intern_str(&format!("pad_str_{p}"));
                let _ = ins.intern_source_fact(SourceFact {
                    file: pad_s,
                    line: (p as u32) + 1,
                    col: 1,
                });
            }
            let file_s = ins.intern_str("src/caller.rs");
            let loc_link = ins.intern_str(n_loc.as_str());
            let const_link = ins.intern_str(n_const.as_str());
            let site_fact = ins.intern_source_fact(SourceFact {
                file: file_s,
                line: 42,
                col: 9,
            });
            let interns = Arc::new(ins);

            let vf_caller = {
                let sig = Signature {
                    arguments: Vec::new(),
                    result: U32_TY,
                    abi: AbiSignature {
                        parameters: 0,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::None,
                    },
                };
                let mut fb = FuncBuilder::new(caller_id, sig);
                let _ = fb.op(
                    RBlockId(0),
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: loc_callee_id,
                            link_name: loc_link,
                        },
                        args: Vec::new(),
                        track_caller: CallerLocation::Site(site_fact),
                        semantic: CallSemantic::Ordinary,
                    },
                    U32_TY,
                    OriginId(0),
                );
                let c7 = fb.op(
                    RBlockId(0),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 7,
                        width: IntWidth::W32,
                    }),
                    U32_TY,
                    OriginId(0),
                );
                let res = fb.op(
                    RBlockId(0),
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: const_callee_id,
                            link_name: const_link,
                        },
                        args: vec![c7],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    U32_TY,
                    OriginId(0),
                );
                fb.terminate(RBlockId(0), RTerm::Return(Some(res)));
                fb.finish()
                    .into_verified::<PreAbi>(&interns.types)
                    .expect("valid caller")
                    .into_abi_rewritten_unchanged()
            };

            let vf_loc = {
                let sig = Signature {
                    arguments: Vec::new(),
                    result: U32_TY,
                    abi: AbiSignature {
                        parameters: 1,
                        spread: None,
                        caller_location: true,
                        inline: InlineHint::None,
                    },
                };
                let mut fb = FuncBuilder::new(loc_callee_id, sig);
                let _unused_loc = fb.param(U32_TY, OriginId(0));
                let c1 = fb.op(
                    RBlockId(0),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 1,
                        width: IntWidth::W32,
                    }),
                    U32_TY,
                    OriginId(0),
                );
                fb.terminate(RBlockId(0), RTerm::Return(Some(c1)));
                fb.finish()
                    .into_verified::<PreAbi>(&interns.types)
                    .expect("valid loc_callee")
                    .into_abi_rewritten_unchanged()
            };

            let vf_const = {
                let sig = Signature {
                    arguments: vec![U32_TY],
                    result: U32_TY,
                    abi: AbiSignature {
                        parameters: 1,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::None,
                    },
                };
                let mut fb = FuncBuilder::new(const_callee_id, sig);
                let p0 = fb.param(U32_TY, OriginId(0));
                fb.terminate(RBlockId(0), RTerm::Return(Some(p0)));
                fb.finish()
                    .into_verified::<PreAbi>(&interns.types)
                    .expect("valid const_callee")
                    .into_abi_rewritten_unchanged()
            };

            let mk_link = |name: &JsName, id: ItemId, is_root: bool, deps: &[&JsName]| LinkItem {
                name: name.clone(),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: deps.iter().map(|d| (*d).clone()).collect(),
                zombies: Vec::new(),
                linkage: if is_root {
                    Linkage::rooted(name.clone())
                } else {
                    Linkage::internal()
                },
                debug_path: format!("test_crate::{}", name.as_str()),
                crate_name: "test_crate".to_owned(),
                synthesized: None,
                map: Default::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir: LinkJir::from_summary_with_interns(
                    ItemSummary::synthetic_available(name.clone(), Some(id)),
                    Arc::clone(&interns),
                ),
            };
            let table = BTreeMap::from([
                (
                    n_caller.clone(),
                    mk_link(&n_caller, caller_id, true, &[&n_loc, &n_const]),
                ),
                (n_loc.clone(), mk_link(&n_loc, loc_callee_id, false, &[])),
                (
                    n_const.clone(),
                    mk_link(&n_const, const_callee_id, false, &[]),
                ),
            ]);
            let funcs: BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>> =
                BTreeMap::from([
                    (n_caller.clone(), Ok(vf_caller)),
                    (n_loc.clone(), Ok(vf_loc)),
                    (n_const.clone(), Ok(vf_const)),
                ]);
            (interns, table, funcs, loc_link, const_link)
        };

        let live = BTreeSet::from([n_caller.clone(), n_loc.clone(), n_const.clone()]);
        let items = ItemIndex::from([
            (
                caller_id,
                ItemEntry {
                    name: n_caller.as_str().to_owned(),
                    params: Some(0),
                    result: Some(U32_TY),
                    arguments: Vec::new(),
                    caller_location: false,
                    caller_location_def: None,
                    is_core: false,
                    is_zst_closure_receiver: false,
                    standard: None,
                },
            ),
            (
                loc_callee_id,
                ItemEntry {
                    name: n_loc.as_str().to_owned(),
                    params: Some(1),
                    result: Some(U32_TY),
                    arguments: Vec::new(),
                    caller_location: true,
                    caller_location_def: None,
                    is_core: false,
                    is_zst_closure_receiver: false,
                    standard: None,
                },
            ),
            (
                const_callee_id,
                ItemEntry {
                    name: n_const.as_str().to_owned(),
                    params: Some(1),
                    result: Some(U32_TY),
                    arguments: vec![U32_TY],
                    caller_location: false,
                    caller_location_def: None,
                    is_core: false,
                    is_zst_closure_receiver: false,
                    standard: None,
                },
            ),
        ]);
        let repr = ReprOutcome::default();
        let str_region = InstalledStrRegion::uniform(false);
        let opts = Opts::default().with_optimized();
        let can_native = |_: &JsName| true;
        let cache = PhaseCAnalysesMemCache::new();

        // Run 1 (pad=0): populates PostDceSnapshot with Interns A raw StrIds.
        let (interns_a, table_a, funcs_a, loc_link_a, const_link_a) = build_world(0);
        let tc_a = TypeTableHashCache::from_interns(std::iter::once(interns_a.as_ref()));
        let meta_a: BTreeMap<JsName, CachedOptPostMeta> = funcs_a
            .iter()
            .map(|(n, r)| {
                (
                    n.clone(),
                    fn_cache::compute_opt_post_meta(
                        r.as_ref().expect("ok"),
                        &interns_a,
                        &tc_a,
                        None,
                        None,
                    ),
                )
            })
            .collect();
        let mut f_run1 = funcs_a;
        let out_1 = optimize_whole_program_post_dce_cached(
            &mut f_run1,
            PostDceInput {
                table: &table_a,
                live: &live,
                items: &items,
                repr: &repr,
                str_region: &str_region,
                opts: &opts,
                can_use_native_string: &can_native,
                pinned_loc_items: None,
            },
            |n| meta_a.get(n).map(|m| m.post_opt_with_types_digest),
            |n| meta_a.get(n).map(|m| m.post_opt_raw_ids_func_hash),
            &cache,
        );
        assert!(out_1.mutated_funcs.contains(&n_caller));
        assert!(out_1.stripped_loc_items.contains(&loc_callee_id));

        // Run 2 (pad=3): semantically identical functions with SHIFTED StrIds / SourceFactIds!
        let (interns_b, table_b, funcs_b, loc_link_b, const_link_b) = build_world(3);
        assert_ne!(
            loc_link_a, loc_link_b,
            "StrId must be renumbered across runs"
        );
        assert_ne!(const_link_a, const_link_b);
        let tc_b = TypeTableHashCache::from_interns(std::iter::once(interns_b.as_ref()));
        let meta_b: BTreeMap<JsName, CachedOptPostMeta> = funcs_b
            .iter()
            .map(|(n, r)| {
                (
                    n.clone(),
                    fn_cache::compute_opt_post_meta(
                        r.as_ref().expect("ok"),
                        &interns_b,
                        &tc_b,
                        None,
                        None,
                    ),
                )
            })
            .collect();
        // Canonical digests match while raw-ID digests diverge for `caller` (which embeds StrIds).
        assert_eq!(
            meta_a[&n_caller].post_opt_with_types_digest,
            meta_b[&n_caller].post_opt_with_types_digest
        );
        assert_ne!(
            meta_a[&n_caller].post_opt_raw_ids_func_hash,
            meta_b[&n_caller].post_opt_raw_ids_func_hash
        );

        let mut f_uncached = funcs_b.clone();
        let out_u = optimize_whole_program_post_dce(
            &mut f_uncached,
            PostDceInput {
                table: &table_b,
                live: &live,
                items: &items,
                repr: &repr,
                str_region: &str_region,
                opts: &opts,
                can_use_native_string: &can_native,
                pinned_loc_items: None,
            },
        );
        let mut f_cached = funcs_b;
        let out_c = optimize_whole_program_post_dce_cached(
            &mut f_cached,
            PostDceInput {
                table: &table_b,
                live: &live,
                items: &items,
                repr: &repr,
                str_region: &str_region,
                opts: &opts,
                can_use_native_string: &can_native,
                pinned_loc_items: None,
            },
            |n| meta_b.get(n).map(|m| m.post_opt_with_types_digest),
            |n| meta_b.get(n).map(|m| m.post_opt_raw_ids_func_hash),
            &cache,
        );

        assert_eq!(out_u.mutated_funcs, out_c.mutated_funcs);
        assert_eq!(out_u.stripped_loc_items, out_c.stripped_loc_items);
        for name in [&n_caller, &n_loc, &n_const] {
            let fu = f_uncached[name].as_ref().expect("ok").as_func();
            let fc = f_cached[name].as_ref().expect("ok").as_func();
            assert_eq!(
                format!("{fu:?}"),
                format!("{fc:?}"),
                "renumbered PostDceSnapshot output must match uncached bit-for-bit for {name}"
            );
        }
        // Explicitly verify no stale `interns_a` StrIds were installed into `caller` and `$loc`
        // call site was locally stripped!
        let caller_fn = f_cached[&n_caller].as_ref().expect("ok").as_func();
        let mut saw_loc_call = false;
        let mut saw_const_call = false;
        for blk in &caller_fn.blocks {
            for op in blk.all_ops() {
                if let OpKind::Call {
                    callee: RCallee::Direct { item, link_name },
                    track_caller,
                    ..
                } = &op.kind
                {
                    if *item == loc_callee_id {
                        assert_eq!(*link_name, loc_link_b);
                        assert_eq!(interns_b.str(*link_name), Some(n_loc.as_str()));
                        assert_eq!(*track_caller, CallerLocation::NotTracked);
                        saw_loc_call = true;
                    } else if *item == const_callee_id {
                        assert_eq!(*link_name, const_link_b);
                        assert_eq!(interns_b.str(*link_name), Some(n_const.as_str()));
                        saw_const_call = true;
                    }
                }
            }
        }
        assert!(saw_loc_call && saw_const_call);
    }

    #[test]
    fn post_dce_post_meta_key_hits_when_types_covered_and_fails_closed_on_uncovered_type() {
        const U32_TY: TypeId = TypeId(1);
        const U64_TY: TypeId = TypeId(2);
        let mut interns = Interns::new();
        interns.intern_type(TypeDescriptor {
            id: U32_TY,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).expect("non-zero align")),
            js: JsFacts {
                peeled: U32_TY,
                transparent: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                byte_element: false,
                is_freeze: true,
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
            },
        });
        interns.intern_type(TypeDescriptor {
            id: U64_TY,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W64,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).expect("non-zero align")),
            js: JsFacts {
                peeled: U64_TY,
                transparent: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                byte_element: false,
                is_freeze: true,
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W64,
                }),
            },
        });

        let make_const_fn = |ret_ty: TypeId, width: IntWidth, bits: u128| {
            let item = ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 99,
                },
                instantiation: 0,
            };
            let sig = Signature {
                arguments: vec![],
                result: ret_ty,
                abi: AbiSignature {
                    parameters: 0,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
            };
            let mut fb = FuncBuilder::new(item, sig);
            let c = fb.op(
                RBlockId(0),
                OpKind::Const(ConstTree::Scalar { bits, width }),
                ret_ty,
                OriginId(0),
            );
            fb.terminate(RBlockId(0), RTerm::Return(Some(c)));
            fb.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("valid fn")
                .into_abi_rewritten_unchanged()
        };

        let name = JsName::new("test_post_dce_fn".to_owned());
        let pre_vf = make_const_fn(U32_TY, IntWidth::W32, 10);
        let post_vf_a = make_const_fn(U32_TY, IntWidth::W32, 42);
        let post_vf_b = make_const_fn(U32_TY, IntWidth::W32, 43);
        let post_vf_uncovered = make_const_fn(U64_TY, IntWidth::W64, 42);

        let tc = TypeTableHashCache::from_interns(std::iter::once(&interns));
        let pre_meta = fn_cache::compute_opt_post_meta(&pre_vf, &interns, &tc, None, None);
        let prev_closure = pre_meta
            .owned_closure
            .as_ref()
            .expect("pre_meta must carry owned_closure");
        let mut scratch = fn_cache::TypeWalkScratch::new();

        // 1. Covered type (U32_TY is in prev_closure.visited_tys): deterministic key + cache HIT.
        let key_a1 = fn_cache::compute_post_dce_post_meta_key_with_scratch(
            &name,
            &post_vf_a,
            &interns,
            &tc,
            prev_closure,
            None,
            &mut scratch,
        )
        .expect("covered post-DCE func must produce key");
        let key_a2 = fn_cache::compute_post_dce_post_meta_key_with_scratch(
            &name,
            &post_vf_a,
            &interns,
            &tc,
            prev_closure,
            None,
            &mut scratch,
        )
        .expect("identical post-DCE func must produce identical key");
        assert_eq!(key_a1, key_a2);

        // 2. Changed post-DCE body MUST produce a distinct key!
        let key_b = fn_cache::compute_post_dce_post_meta_key_with_scratch(
            &name,
            &post_vf_b,
            &interns,
            &tc,
            prev_closure,
            None,
            &mut scratch,
        )
        .expect("covered edited post-DCE func must produce key");
        assert_ne!(key_a1, key_b);

        // 3. Round-trip through `PhaseCAnalysesMemCache::post_dce_post_meta`.
        let cache = PhaseCAnalysesMemCache::new();
        let meta_a = Arc::new(fn_cache::compute_opt_post_meta(
            &post_vf_a, &interns, &tc, None, None,
        ));
        assert!(cache.get_post_dce_post_meta_batch(&[key_a1])[0].is_none());
        cache.insert_post_dce_post_meta_batch([(key_a1, Arc::clone(&meta_a))]);
        let hit = cache.get_post_dce_post_meta_batch(&[key_a1])[0]
            .as_ref()
            .expect("inserted post_dce_post_meta must hit")
            .clone();
        assert_eq!(
            hit.post_opt_canonical_func_hash,
            meta_a.post_opt_canonical_func_hash
        );
        assert_eq!(cache.post_dce_post_meta_stats().hits, 1);

        // 4. Uncovered type (U64_TY absent from prev_closure.visited_tys): MUST fail closed (`None`)!
        assert!(
            fn_cache::compute_post_dce_post_meta_key_with_scratch(
                &name,
                &post_vf_uncovered,
                &interns,
                &tc,
                prev_closure,
                None,
                &mut scratch,
            )
            .is_none(),
            "uncovered TypeId introduced by post_dce must fail closed to None"
        );
    }

    #[test]
    fn prehashed_interns_cache_reuses_arc_pinned_entries_and_invalidates_on_replace() {
        let cache = PhaseCAnalysesMemCache::new();
        let interns_a = Arc::new(base_interns());
        let interns_b = Arc::new(base_interns());

        let mk_summary = |name: &str| {
            ItemSummary::synthetic_available(JsName::new(name.to_owned()), Some(mk_item_id(77)))
        };

        let jir_a = LinkJir::from_summary_with_interns(mk_summary("fn_a"), Arc::clone(&interns_a));
        let jir_b = LinkJir::from_summary_with_interns(mk_summary("fn_b"), Arc::clone(&interns_b));
        let snap_a = jir_a.snapshot_interns();
        let snap_b = jir_b.snapshot_interns();
        assert!(snap_a.is_some() && snap_b.is_some());

        // Cold build inserts `interns_a` and `interns_b`.
        let cold = cache.get_or_build_prehashed_interns_batch(vec![
            (interns_a.as_ref(), snap_a.clone()),
            (interns_b.as_ref(), snap_b.clone()),
        ]);
        assert_eq!(cold.len(), 2);

        // Warm lookup with identical `Arc<Interns>` MUST return the exact same `Arc<PrehashedInterns>`.
        let warm = cache.get_or_build_prehashed_interns_batch(vec![
            (interns_a.as_ref(), snap_a.clone()),
            (interns_b.as_ref(), snap_b),
        ]);
        assert!(Arc::ptr_eq(&cold[0], &warm[0]));
        assert!(Arc::ptr_eq(&cold[1], &warm[1]));

        // Even if the caller drops its own Arc, the cache holds a strong `InternsSnapshot` so
        // no new allocation can reuse `interns_b`'s address (no ABA). A fresh `Arc<Interns>`
        // gets a distinct `Arc<PrehashedInterns>`.
        let fresh = Arc::new(base_interns());
        let jir_fresh = LinkJir::from_summary_with_interns(mk_summary("fn_c"), Arc::clone(&fresh));
        let built_fresh = cache.get_or_build_prehashed_interns_batch(vec![(
            fresh.as_ref(),
            jir_fresh.snapshot_interns(),
        )]);
        assert!(!Arc::ptr_eq(&cold[0], &built_fresh[0]));
        assert!(!Arc::ptr_eq(&cold[1], &built_fresh[0]));

        // `clear()` drops all cached entries so the next lookup rebuilds cleanly.
        cache.clear();
        let after_clear =
            cache.get_or_build_prehashed_interns_batch(vec![(interns_a.as_ref(), snap_a)]);
        assert!(!Arc::ptr_eq(&cold[0], &after_clear[0]));
    }

    #[test]
    fn abi_screen_groups_and_canon_opt_outcomes_roundtrip_and_clear() {
        let cache = PhaseCAnalysesMemCache::new();
        let group_key = Hash128::of(b"abi_screen_group_1");
        let group_entry = Arc::new(CachedAbiGroupScreen {
            total_delta: LocalDelta::default(),
            cg_changed_count: 1,
            per_non_clone: BTreeMap::from([(
                JsName::new("f1".to_owned()),
                CachedAbiItemScreenContrib {
                    item_digest: Hash128::of(b"f1"),
                    delta: LocalDelta::default(),
                    cg_changed: true,
                },
            )]),
            clone_source_digests: BTreeMap::from([(
                JsName::new("c1".to_owned()),
                Hash128::of(b"c1"),
            )]),
        });
        assert!(cache.get_abi_screen_group(group_key).is_none());
        cache.insert_abi_screen_group(group_key, Arc::clone(&group_entry));
        let g_hit = cache
            .get_abi_screen_group(group_key)
            .expect("abi_screen_group hit");
        assert!(Arc::ptr_eq(&g_hit, &group_entry));
        assert_eq!(cache.abi_screen_groups_stats().hits, 1);

        let interns = Arc::new(base_interns());
        let item_id = mk_item_id(12);
        let sig = Signature {
            arguments: Vec::new(),
            result: U32_TY,
            abi: AbiSignature {
                parameters: 0,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
        };
        let mut fb = FuncBuilder::new(item_id, sig);
        let c = fb.op(
            RBlockId(0),
            OpKind::Const(ConstTree::Scalar {
                bits: 9,
                width: IntWidth::W32,
            }),
            U32_TY,
            OriginId(0),
        );
        fb.terminate(RBlockId(0), RTerm::Return(Some(c)));
        let vf = fb
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("valid")
            .into_abi_rewritten_unchanged();
        let tc = TypeTableHashCache::from_interns(std::iter::once(interns.as_ref()));
        let post_meta = Arc::new(fn_cache::compute_opt_post_meta(
            &vf,
            interns.as_ref(),
            &tc,
            None,
            None,
        ));
        let jir = LinkJir::from_summary_with_interns(
            ItemSummary::synthetic_available(JsName::new("f_opt".to_owned()), Some(item_id)),
            Arc::clone(&interns),
        );
        let snap = jir.snapshot_interns().expect("snapshot");
        let opt_key = Hash128::of(b"canon_opt_1");
        let outcome = Arc::new(CachedCanonOptOutcome {
            stats: OptStats::default(),
            post_meta,
            post_opt_carrier_policy: Some(vf.carrier_policy()),
            old_interns: Some(snap),
            cached_opt: None,
        });
        assert!(cache.get_canon_opt_outcomes_batch(&[opt_key])[0].is_none());
        cache.insert_canon_opt_outcomes_batch([(opt_key, Arc::clone(&outcome))]);
        let o_hit = cache.get_canon_opt_outcomes_batch(&[opt_key])[0]
            .as_ref()
            .expect("canon_opt_outcomes hit")
            .clone();
        assert!(Arc::ptr_eq(&o_hit, &outcome));
        assert_eq!(cache.canon_opt_outcomes_stats().hits, 1);

        cache.clear();
        assert!(cache.get_abi_screen_group(group_key).is_none());
        assert!(cache.get_canon_opt_outcomes_batch(&[opt_key])[0].is_none());
    }

    #[test]
    fn prune_stale_interns_snapshots_drops_superseded_arcs_and_keeps_active_link_entries() {
        let cache = PhaseCAnalysesMemCache::new();
        let interns_live = Arc::new(base_interns());
        let interns_stale = Arc::new(base_interns());
        let mk_summary = |name: &str| {
            ItemSummary::synthetic_available(JsName::new(name.to_owned()), Some(mk_item_id(88)))
        };
        let jir_live =
            LinkJir::from_summary_with_interns(mk_summary("live"), Arc::clone(&interns_live));
        let jir_stale =
            LinkJir::from_summary_with_interns(mk_summary("stale"), Arc::clone(&interns_stale));
        let snap_live = jir_live.snapshot_interns().expect("live snapshot");
        let snap_stale = jir_stale.snapshot_interns().expect("stale snapshot");

        // Link 1 populates both `interns_live` and `interns_stale`.
        cache.begin_link();
        let gen1 = cache.get_or_build_prehashed_interns_batch(vec![
            (interns_live.as_ref(), Some(snap_live.clone())),
            (interns_stale.as_ref(), Some(snap_stale)),
        ]);
        assert_eq!(gen1.len(), 2);
        drop(jir_stale);
        assert_eq!(
            Arc::strong_count(&interns_stale),
            2,
            "cache pins interns_stale while active in link 1"
        );

        // Link 2 touches only `interns_live`; pruning drops `interns_stale` immediately while
        // preserving `interns_live` with pointer identity intact.
        cache.begin_link();
        let gen2 = cache
            .get_or_build_prehashed_interns_batch(vec![(interns_live.as_ref(), Some(snap_live))]);
        assert!(Arc::ptr_eq(&gen1[0], &gen2[0]));
        let freed = cache.prune_stale_interns_snapshots();
        assert!(freed > 0, "pruning must drop untouched link-1 entry");
        assert_eq!(
            Arc::strong_count(&interns_stale),
            1,
            "superseded InternsSnapshot Arc must be released immediately after link 2"
        );
        assert_eq!(
            Arc::strong_count(&interns_live),
            3,
            "active link-2 InternsSnapshot Arc remains cached (local + jir_live + cache)"
        );
        drop(jir_live);
    }
}
